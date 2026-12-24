"""Normalisation: raw PDF / HTML / text -> page-mapped plain text with an honest extraction status.

    python -I -m bharat_law.ingest.normalize [--tier t3] [--workers N] [--refresh-citations]

``--refresh-citations`` reads the cited sections of judgments again from the stored text, after ``citations.py`` changed.

A page with (almost) no text is never passed off as ``ok``: it is OCR'd when Tesseract is available and
the flag allows it, and otherwise the document is ``partial`` or ``needs_ocr``. Documents inside tar
archives are read member by member in memory; nothing is extracted to disk.

Pages of another case in the PDF of a judgment, and wrong citations, are corrected here (``sources/corrections.py``); a new
correction reads its document again. A correction made for another file fails its document: somebody has to look at the new one.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import Executor, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Any

from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import INGEST_DOCUMENTS
from bharat_law.core.tracing import stage
from bharat_law.ingest.citations import sections_cited_in_judgment
from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry, ExtractionStatus, document_registry
from bharat_law.ingest.ledger import StageLedger, stage_ledger
from bharat_law.sources.corrections import correction_for
from bharat_law.sources.raw import RawStore, Tier

logger = get_logger(__name__)

_ZONE_LINES = 3
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")
_HTML_DROP = ("script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg")


class OcrUnavailable(RuntimeError):
    """Tesseract (or its Python bindings) is not installed."""


@dataclass
class NormalizedText:
    pages: list[str]
    status: ExtractionStatus
    ocr_pages: list[int] = field(default_factory=list)  # 1-based
    empty_pages: list[int] = field(default_factory=list)  # 1-based


# -- extraction ---------------------------------------------------------------------------------------
def read_pdf_pages(data: bytes) -> list[str]:
    """Text of each page (pypdfium2; one document per process: pdfium is not thread-safe)."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(data)
    try:
        pages = []
        for index in range(len(pdf)):
            page = pdf[index]
            textpage = page.get_textpage()
            try:
                pages.append(textpage.get_text_bounded().replace("\r\n", "\n").replace("\r", "\n"))
            finally:
                textpage.close()
                page.close()
        return pages
    finally:
        pdf.close()


def read_pdf_pages_from_path(path: Path) -> list[str]:
    return read_pdf_pages(path.read_bytes())


def _boilerplate_key(line: str) -> str:
    return _SPACES.sub(" ", _DIGITS.sub("#", line)).strip()


def _zones(lines: list[str]) -> list[int]:
    """Indexes of a page's header and footer lines. The zones never overlap, so short pages keep a body."""
    size = min(_ZONE_LINES, len(lines) // 2)
    return sorted(set(range(size)) | set(range(len(lines) - size, len(lines))))


def strip_boilerplate(pages: list[str]) -> list[str]:
    """Drop header/footer lines that repeat (digits ignored) on at least half of the pages."""
    if len(pages) < 3:
        return pages
    split = [page.split("\n") for page in pages]
    seen: Counter[str] = Counter()
    for lines in split:
        seen.update({_boilerplate_key(lines[i]) for i in _zones(lines)} - {""})
    frequent = {key for key, count in seen.items() if count >= len(pages) / 2}
    if not frequent:
        return pages
    result = []
    for lines in split:
        drop = {i for i in _zones(lines) if _boilerplate_key(lines[i]) in frequent}
        result.append("\n".join(line for i, line in enumerate(lines) if i not in drop))
    return result


# Printed on every page of a Delhi High Court order; the signer is an official of the registry, not the court.
_SIGNATURE = r"""(?:Signature\ Not\ Verified[ ]*\n)?(?:Digitally\ )?Signed\s*By:[^\n]*\n(?:[A-Z .]+\n)?
    Signing\ Date:[^\n]*\n[ ]*\d\d:\d\d:\d\d(?:[ ]*\n[ ]*Signature\ Not\ Verified)?"""
_NOTICE = r"""This\ is\ a\ digitally\ signed\ order\.|The\ authenticity\ of\ the\ order\ can\ be\ re-verified\ from[^\n]*|
    The\ Order\ is\ downloaded\ from\ the\ DHC\ Server\ on[^\n]*"""
_STAMP = re.compile(rf"(?:\n|\A)[ ]*(?:{_SIGNATURE}|{_NOTICE})[ ]*(?=\n|\Z)", re.VERBOSE)


def strip_stamps(pages: list[str]) -> list[str]:
    return [_STAMP.sub("", page) for page in pages]


def html_to_text(html: str) -> str:
    """Visible text of an HTML page, one block per line, without scripts, navigation or footers."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(list(_HTML_DROP)):
        tag.decompose()
    lines = (_SPACES.sub(" ", line).strip() for line in soup.get_text("\n").splitlines())
    return "\n".join(line for line in lines if line)


def _ocr_page(pdf_page: Any) -> str:
    """OCR one pdfium page at 300 dpi. Raises OcrUnavailable when Tesseract is not installed."""
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
    except Exception as exc:  # ImportError, or the binary missing from PATH
        raise OcrUnavailable(str(exc)) from exc
    image = pdf_page.render(scale=300 / 72).to_pil()
    return str(pytesseract.image_to_string(image))


def _visible_chars(text: str) -> int:
    return len(_SPACES.sub("", text))


def _ocr_empty_pages(data: bytes, pages: list[str], empty: list[int], min_chars: int) -> list[int]:
    import pypdfium2 as pdfium

    filled: list[int] = []
    pdf = pdfium.PdfDocument(data)
    try:
        for number in empty:
            page = pdf[number - 1]
            try:
                text = _ocr_page(page)
            except OcrUnavailable as exc:
                logger.warning("OCR unavailable, leaving %d pages flagged: %s", len(empty), exc)
                break
            finally:
                page.close()
            if _visible_chars(text) >= min_chars:
                pages[number - 1] = text
                filled.append(number)
    finally:
        pdf.close()
    return filled


def normalize_pdf(data: bytes, settings: Settings) -> NormalizedText:
    pages = read_pdf_pages(data)
    if not pages:
        raise ValueError("the PDF has no pages")
    if settings.flags.ingest.strip_boilerplate:
        pages = strip_boilerplate(pages)
    min_chars = settings.ingest.min_chars_per_page
    empty = [n for n, text in enumerate(pages, start=1) if _visible_chars(text) < min_chars]
    ocr_pages: list[int] = []
    if empty and settings.flags.ingest.ocr_fallback:
        ocr_pages = _ocr_empty_pages(data, pages, empty, min_chars)
        empty = [n for n in empty if n not in ocr_pages]
    status: ExtractionStatus
    if len(empty) == len(pages):
        status = "needs_ocr"
    elif empty:
        status = "partial"
    elif ocr_pages:
        status = "ocr"
    else:
        status = "ok"
    return NormalizedText(pages=pages, status=status, ocr_pages=ocr_pages, empty_pages=empty)


def keep_own_pages(text: NormalizedText, first: int, last: int) -> NormalizedText:
    """Empty the pages that belong to another case; the page numbers stay as they are in the PDF."""
    if not 1 <= first <= last <= len(text.pages):
        raise ValueError(f"the PDF has {len(text.pages)} pages, not {first} to {last}")
    empty = [n for n in text.empty_pages if first <= n <= last]
    ocr = [n for n in text.ocr_pages if first <= n <= last]
    status: ExtractionStatus = "needs_ocr" if len(empty) == last - first + 1 else "partial" if empty else "ocr" if ocr else "ok"
    pages = [page if first <= n <= last else "" for n, page in enumerate(text.pages, start=1)]
    return NormalizedText(pages=pages, status=status, ocr_pages=ocr, empty_pages=empty)


# -- output -------------------------------------------------------------------------------------------
def doc_filename(doc_id: str) -> str:
    """A filesystem-safe, collision-free name for a document's normalised files."""
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", doc_id)[:80]
    return f"{safe}-{hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:8]}"


def write_normalized(out_root: Path, record: DocumentRecord, text: NormalizedText) -> str:
    """Write ``<tier>/<name>.txt`` (pages joined by form feeds) and its ``.pages.json`` page map."""
    name = doc_filename(record.doc_id)
    folder = out_root / record.tier
    folder.mkdir(parents=True, exist_ok=True)
    offsets, cursor = [], 0
    for page in text.pages:
        offsets.append([cursor, cursor + len(page)])
        cursor += len(page) + 1  # the "\f" separator
    (folder / f"{name}.txt").write_text("\f".join(text.pages), encoding="utf-8", newline="")
    page_map = {"pages": offsets, "ocr_pages": text.ocr_pages, "empty_pages": text.empty_pages}
    (folder / f"{name}.pages.json").write_text(json.dumps(page_map), encoding="utf-8")
    return f"{record.tier}/{name}.txt"


# -- one document -------------------------------------------------------------------------------------
def _suffix(record: DocumentRecord) -> str:
    return PurePosixPath(record.raw_member or record.raw_path).suffix.lower()


def _extract(record: DocumentRecord, data: bytes, settings: Settings) -> NormalizedText:
    suffix = _suffix(record)
    if suffix == ".pdf":
        return normalize_pdf(data, settings)
    if suffix in (".html", ".htm"):
        text = html_to_text(data.decode("utf-8", errors="replace"))
    elif suffix == ".txt":
        text = data.decode("utf-8", errors="replace")
    else:
        raise ValueError(f"no extractor for {suffix or 'files without a suffix'}")
    status: ExtractionStatus = "ok" if _visible_chars(text) >= settings.ingest.min_chars_per_page else "needs_ocr"
    return NormalizedText(pages=[text], status=status, empty_pages=[] if status == "ok" else [1])


_FAILED = {"extraction_status": "failed", "text_path": None, "page_count": None}


def _finish(record: DocumentRecord, data: bytes, settings: Settings) -> tuple[DocumentRecord, str]:
    """Normalise one document's bytes; returns the updated record and a ledger detail.

    The bytes must still be the ones registered: a changed file or a swapped tar member fails here, so no text is
    ever attributed to a record whose provenance hash it does not match."""
    actual = hashlib.sha256(data).hexdigest()
    if actual != record.sha256:
        return record.model_copy(update=_FAILED), f"sha256 mismatch: registered {record.sha256[:12]}, read {actual[:12]}"
    correction = correction_for(record.doc_id)
    if correction and not actual.startswith(correction.sha256):
        return record.model_copy(update=_FAILED), f"its correction was made for another file ({correction.sha256}); look at this one"
    try:
        text = _extract(record, data, settings)
        if correction and correction.pages:
            text = keep_own_pages(text, *correction.pages)
    except Exception as exc:  # any parser error fails this document, loudly  # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"[:500]
        return record.model_copy(update=_FAILED), detail
    if record.tier == "t4" and settings.flags.ingest.strip_boilerplate:
        text.pages = strip_stamps(text.pages)
    text_path = write_normalized(settings.paths.normalized_dir, record, text)
    cited = cited_sections_for(record, text)
    updated = record.model_copy(
        update={"extraction_status": text.status, "text_path": text_path, "page_count": len(text.pages),
                "cited_sections": cited}
    )
    return updated, text.status


def _printed_citation(doc_id: str) -> str | None:
    """The citation printed on the judgment, if the published one is wrong."""
    correction = correction_for(doc_id)
    return correction.citation if correction else None


def _mark(record: DocumentRecord) -> str:
    """What the text was made from: the file, and the correction if there is one."""
    correction = correction_for(record.doc_id)
    if correction is None or not (correction.pages or correction.citation):
        return record.sha256
    return hashlib.sha256(f"{record.sha256} {correction.pages} {correction.citation}".encode()).hexdigest()


def cited_sections_for(record: DocumentRecord, text: NormalizedText) -> tuple[str, ...]:
    """Statute sections a judgment cites (``act:IPC:s302``); empty for every other kind of document."""
    if record.tier not in ("t3", "t4"):
        return ()
    return tuple(sections_cited_in_judgment("\n".join(text.pages), record.decision_date))


def _stored_citations(path: Path, decided: date | None) -> tuple[str, ...]:
    return tuple(sections_cited_in_judgment(path.read_bytes().decode("utf-8").replace("\f", "\n"), decided))


def refresh_citations(registry: DocumentRegistry, settings: Settings, *, tier: Tier, workers: int | None = None) -> dict[str, int]:
    """Read the cited sections of every normalised judgment of a tier again. A changed record is chunked and indexed again;
    its vectors are kept, because its text is the same."""
    records = [r for r in registry.iter(tier=tier) if r.text_path]
    paths = [settings.paths.normalized_dir / str(r.text_path) for r in records]
    days = [r.decision_date for r in records]
    counts: Counter[str] = Counter()
    workers = workers or settings.ingest.normalize_workers

    def store(results: Iterable[tuple[str, ...]]) -> None:
        for record, cited in zip(records, results, strict=True):
            if cited == record.cited_sections:
                counts["unchanged"] += 1
                continue
            registry.set_normalized(record.doc_id, text_path=record.text_path, status=record.extraction_status,
                                    page_count=record.page_count, cited_sections=cited, citation=_printed_citation(record.doc_id))
            counts["changed"] += 1

    with stage("ingest.refresh_citations", documents=len(records), workers=workers):
        if workers == 1:
            store(map(_stored_citations, paths, days))
        else:
            with ProcessPoolExecutor(workers) as pool:
                store(pool.map(_stored_citations, paths, days, chunksize=64))
    return dict(sorted(counts.items()))


def _read_member(tar: tarfile.TarFile, name: str) -> bytes:
    member = tar.getmember(name)
    handle = tar.extractfile(member)
    if handle is None:
        raise ValueError(f"{name} is not a regular file in the archive")
    with handle:
        return handle.read()


def normalize_document(record: DocumentRecord, raw: RawStore, settings: Settings) -> DocumentRecord:
    """Normalise one document (reading ``raw_member`` inside a tar without extracting it)."""
    return _normalize_group(raw.root, settings, [record])[0][0]


def _normalize_group(
    raw_root: Path, settings: Settings, records: list[DocumentRecord]
) -> list[tuple[DocumentRecord, str]]:
    """Normalise documents that share one raw file; an archive is opened once. Runs in a worker process."""
    raw = RawStore(raw_root)
    path = raw.resolve(records[0].raw_path)
    results: list[tuple[DocumentRecord, str]] = []
    failed = _FAILED
    if records[0].raw_member is None:
        try:
            data = path.read_bytes()
        except OSError as exc:
            return [(r.model_copy(update=failed), f"{type(exc).__name__}: {exc}") for r in records]
        return [_finish(r, data, settings) for r in records]
    try:
        with tarfile.open(path, "r:*") as tar:
            for record in records:
                try:
                    data = _read_member(tar, record.raw_member or "")
                except (KeyError, ValueError, tarfile.TarError) as exc:
                    results.append((record.model_copy(update=failed), f"{type(exc).__name__}: {exc}"))
                    continue
                results.append(_finish(record, data, settings))
    except (OSError, tarfile.TarError) as exc:  # unreadable or truncated archive: fail what is left
        done = {r.doc_id for r, _ in results}
        results += [(r.model_copy(update=failed), f"{type(exc).__name__}: {exc}") for r in records
                    if r.doc_id not in done]
    return results


# -- many documents -----------------------------------------------------------------------------------
_LEDGER_STATUS = {"ok": "ok", "ocr": "ok", "partial": "ok", "needs_ocr": "skipped", "failed": "failed"}


def normalize_all(
    registry: DocumentRegistry,
    ledger: StageLedger,
    raw: RawStore,
    settings: Settings,
    *,
    tier: Tier | None = None,
    workers: int | None = None,
    executor: Callable[[int], Executor] = ProcessPoolExecutor,
) -> dict[str, int]:
    """Normalise every registered document not yet done for its current content; returns status counts.

    ``needs_ocr`` documents are ledgered ``skipped``, so a later run (with Tesseract installed) retries them.
    """
    groups: dict[str, list[DocumentRecord]] = defaultdict(list)
    for record in registry.iter(tier=tier):
        if not ledger.done(record.doc_id, "normalize", _mark(record)):
            groups[record.raw_path].append(record)
    counts: Counter[str] = Counter()
    if not groups:
        return {}
    workers = workers or settings.ingest.normalize_workers
    with stage("ingest.normalize", documents=sum(map(len, groups.values())), workers=workers):
        if workers == 1:
            batches = (_normalize_group(raw.root, settings, group) for group in groups.values())
            for batch in batches:
                _store(batch, registry, ledger, counts)
        else:
            cut_short = _run_pool(executor, workers, raw.root, settings, list(groups.values()), registry, ledger, counts)
            # A worker that dies (e.g. pdfium crashing on one file) breaks the whole pool. Run each group it cut
            # short alone, so only the file that kills its worker fails, and the run still finishes.
            for group in cut_short:
                if _run_pool(executor, 1, raw.root, settings, [group], registry, ledger, counts):
                    _store([(r.model_copy(update=_FAILED), "worker process crashed while reading this file")
                            for r in group], registry, ledger, counts)
    return dict(sorted(counts.items()))


def _run_pool(
    executor: Callable[[int], Executor], workers: int, raw_root: Path, settings: Settings,
    groups: list[list[DocumentRecord]], registry: DocumentRegistry, ledger: StageLedger, counts: Counter[str],
) -> list[list[DocumentRecord]]:
    """Normalise groups in a worker pool and store each result; returns the groups a broken pool cut short."""
    cut_short: list[list[DocumentRecord]] = []
    with executor(workers) as pool:
        futures = [(group, pool.submit(_normalize_group, raw_root, settings, group)) for group in groups]
        for group, future in futures:
            try:
                batch = future.result()
            except BrokenProcessPool:
                cut_short.append(group)
                continue
            _store(batch, registry, ledger, counts)
    return cut_short


def _store(
    batch: list[tuple[DocumentRecord, str]], registry: DocumentRegistry, ledger: StageLedger, counts: Counter[str]
) -> None:
    for record, detail in batch:
        status = record.extraction_status
        registry.set_normalized(record.doc_id, text_path=record.text_path, status=status,
                                page_count=record.page_count, cited_sections=record.cited_sections,
                                citation=_printed_citation(record.doc_id))
        ledger.mark(record.doc_id, "normalize", _LEDGER_STATUS[status],  # type: ignore[arg-type]
                    sha256=_mark(record), detail=detail)
        counts[status] += 1
        INGEST_DOCUMENTS.labels(tier=record.tier, stage="normalize", status=status).inc()
        if status == "failed":
            logger.warning("normalisation failed for %s: %s", record.doc_id, detail)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.normalize")
    parser.add_argument("--tier", choices=["t0", "t1", "t2", "t3", "t4"], default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--refresh-citations", action="store_true", help="only read the cited sections again (t3 or t4)")
    args = parser.parse_args(argv)
    if args.refresh_citations and args.tier not in ("t3", "t4"):
        parser.error("--refresh-citations needs --tier t3 or --tier t4")
    configure_logging()
    settings = get_settings()
    registry = document_registry(settings)
    if args.refresh_citations:
        print(json.dumps(refresh_citations(registry, settings, tier=args.tier, workers=args.workers)))
        return 0
    ledger = stage_ledger(settings)
    counts = normalize_all(registry, ledger, RawStore(settings.paths.raw_dir), settings, tier=args.tier,
                           workers=args.workers)
    print(json.dumps(counts))
    for key, detail in ledger.failures("normalize"):
        print(f"FAILED {key}: {detail}")
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
