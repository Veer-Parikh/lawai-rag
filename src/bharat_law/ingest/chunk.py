"""Chunking stage: normalised text -> parents and chunks in the store of the current corpus version.

    python -I -m bharat_law.ingest.chunk [--tier t0] [--limit N] [--workers N]

High Court cases that are not criminal or cite no criminal Act are left out (``sources.t4_criminal_only``): mostly one-paragraph
orders such as "dismissed as withdrawn". So is the second copy of a judgment (``sources/corrections.py``). A document is done for its current record, text and chunking configuration; changing any of them chunks it again and
replaces its rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import INGEST_DOCUMENTS
from bharat_law.core.tracing import stage
from bharat_law.ingest.chunking import CountTokens, chunk_record
from bharat_law.ingest.chunking.statute import VERSION as STATUTE_VERSION
from bharat_law.ingest.chunking.statute import act_code_for
from bharat_law.ingest.chunking.windows import PROSE_VERSION
from bharat_law.ingest.citations import cites_criminal_act
from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry, document_registry
from bharat_law.ingest.hyphens import repair_hyphens
from bharat_law.ingest.ledger import StageLedger, stage_ledger
from bharat_law.ingest.models import Chunked
from bharat_law.ingest.parent_store import ParentStore, parent_store
from bharat_law.legal.acts import ACTS
from bharat_law.sources.corrections import correction_for
from bharat_law.sources.hc_aws import is_criminal_case
from bharat_law.sources.raw import Tier

logger = get_logger(__name__)

CHUNKABLE = ("ok", "ocr", "partial")
_CASE_HEADING = re.compile(r"^\s*\+\s*(\S.*)$", re.MULTILINE)  # "+ CRL.M.C. 8809/2025, CRL.M.A. 36749/2025"


class ChunkCapExceeded(RuntimeError):
    """The corpus would grow past ``index.max_chunks`` (rule R8)."""


def fingerprint(record: DocumentRecord, settings: Settings) -> str:
    """Changes when the document, its text, its Act's curated dates or the way it is chunked changes."""
    path = settings.paths.normalized_dir / str(record.text_path)
    text = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    act = repr(ACTS.get(act_code_for(record))) if record.tier == "t0" else None
    # "v2" was in the mark of every document when only Acts moved on to "v3"; changing it would chunk all judgments again
    statutes = STATUTE_VERSION if record.doc_type in ("act", "constitution") else "v2"
    config = [record.model_dump_json(), text, act, settings.flags.chunking.model_dump(), settings.chunking.model_dump(),
              settings.flags.embedder.model, statutes, PROSE_VERSION]
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode("utf-8")).hexdigest()


def versioned_key(doc_id: str, version: str) -> str:
    """Ledger key of a stage that runs once per corpus version, model or collection."""
    return f"{doc_id}@{version}"


def read_pages(record: DocumentRecord, settings: Settings) -> list[str]:
    path = settings.paths.normalized_dir / str(record.text_path)
    return repair_hyphens(path.read_bytes().decode("utf-8").split("\f"))


_count_tokens: CountTokens | None = None  # one tokenizer per worker process


def _init_worker(settings: Settings) -> None:
    global _count_tokens
    from bharat_law.ingest.embedder import token_counter

    _count_tokens = token_counter(settings)


def _chunk_one(record: DocumentRecord, settings: Settings, count_tokens: CountTokens | None = None) -> Chunked | str:
    """The document's chunks, or why it has none."""
    counter = count_tokens or _count_tokens
    if counter is None:
        raise RuntimeError("the worker has no tokenizer")
    try:
        chunked = chunk_record(record, read_pages(record, settings), settings=settings, count_tokens=counter,
                               corpus_version=settings.index.corpus_version)
    except (OSError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"[:500]
    return chunked if chunked.chunks else "no text to chunk"


def _results(
    records: list[DocumentRecord], settings: Settings, workers: int, count_tokens: CountTokens | None
) -> Iterator[tuple[DocumentRecord, Chunked | str]]:
    if workers == 1 or count_tokens is not None:
        if count_tokens is None:
            _init_worker(settings)
        yield from ((record, _chunk_one(record, settings, count_tokens)) for record in records)
        return
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(settings,)) as pool:
        yield from zip(records, pool.map(_chunk_one, records, [settings] * len(records), chunksize=16), strict=True)


def _left_out(record: DocumentRecord, registry: DocumentRegistry, settings: Settings) -> str | None:
    """Why a document gets no chunks, or None."""
    if record.extraction_status not in CHUNKABLE:
        return f"skipped_{record.extraction_status}"
    correction = correction_for(record.doc_id)
    if correction and correction.duplicate_of:
        original = registry.get(correction.duplicate_of)
        if original and original.extraction_status in CHUNKABLE:
            return "skipped_duplicate"
        logger.warning("%s is left out as a copy of %s, which has no text", record.doc_id, correction.duplicate_of)
        return "skipped_duplicate_without_original"
    if record.tier == "t4" and settings.sources.t4_criminal_only:
        if not cites_criminal_act(record.cited_sections):
            return "skipped_not_criminal"
        if record.extra.get("metadata") == "missing":  # no title to judge by
            heading = _CASE_HEADING.search(read_pages(record, settings)[0])
            if heading is None or not is_criminal_case(record.doc_id.split(":")[1], heading[1]):
                return "skipped_not_criminal"
    return None


def _pending(
    records: Iterable[DocumentRecord], registry: DocumentRegistry, ledger: StageLedger, store: ParentStore, settings: Settings, counts: Counter[str]
) -> Iterator[tuple[DocumentRecord, str]]:
    done = ledger.done_keys("chunk")
    for record in records:
        key = versioned_key(record.doc_id, settings.index.corpus_version)
        reason = _left_out(record, registry, settings)
        if reason is not None:
            counts[reason] += 1
            if key in done:  # a new version we cannot read, or no longer want, replaced the old one: its text must not stay searchable (R2)
                store.replace_document(record.doc_id, [], [])
                ledger.forget("chunk", key)
                counts["withdrawn"] += 1
            continue
        mark = fingerprint(record, settings)
        if done.get(key) == mark:
            counts["unchanged"] += 1
            continue
        yield record, mark


def chunk_all(
    registry: DocumentRegistry, ledger: StageLedger, store: ParentStore, settings: Settings, *, tier: Tier | None = None,
    limit: int | None = None, workers: int | None = None, count_tokens: CountTokens | None = None,
) -> dict[str, int]:
    """Chunk every document that is not done; returns counts of documents by outcome, plus ``chunks`` written."""
    counts: Counter[str] = Counter()
    pending = list(islice(_pending(registry.iter(tier=tier), registry, ledger, store, settings, counts), limit))
    marks = {record.doc_id: mark for record, mark in pending}
    total = store.counts()["chunks"]
    with stage("ingest.chunk", documents=len(pending)):
        for record, result in _results([r for r, _ in pending], settings, workers or settings.ingest.normalize_workers,
                                       count_tokens):
            key = versioned_key(record.doc_id, settings.index.corpus_version)
            if isinstance(result, str):
                counts["failed"] += 1
                store.replace_document(record.doc_id, [], [])  # never leave chunks of an older text behind
                ledger.mark(key, "chunk", "failed", sha256=marks[record.doc_id], detail=result)
                logger.warning("chunking failed for %s: %s", record.doc_id, result)
            else:
                total += len(result.chunks) - store.chunk_count(record.doc_id)
                if total > settings.index.max_chunks:
                    raise ChunkCapExceeded(f"{record.doc_id} would bring the corpus to {total} chunks "
                                           f"(cap {settings.index.max_chunks})")
                store.replace_document(record.doc_id, result.parents, result.chunks)
                ledger.mark(key, "chunk", "ok", sha256=marks[record.doc_id], detail=f"{len(result.chunks)} chunks")
                counts["ok"] += 1
                counts["chunks"] += len(result.chunks)
            INGEST_DOCUMENTS.labels(tier=record.tier, stage="chunk",
                                    status="failed" if isinstance(result, str) else "ok").inc()
    return dict(sorted(counts.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.chunk")
    parser.add_argument("--tier", choices=["t0", "t1", "t2", "t3", "t4"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="chunk at most N documents")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    configure_logging()
    settings = get_settings()
    from bharat_law.ingest.embedder import ensure_model

    ensure_model(settings)  # once, before the workers need the tokenizer
    store, ledger = parent_store(settings), stage_ledger(settings)
    try:
        counts = chunk_all(document_registry(settings), ledger, store, settings, tier=args.tier, limit=args.limit,
                           workers=args.workers)
        print(json.dumps({**counts, "store": store.counts()}))
    finally:
        store.close()
    if counts.get("failed"):
        for key, detail in ledger.failures("chunk"):
            print(f"FAILED {key}: {detail}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
