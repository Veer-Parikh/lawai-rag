"""Import files the owner downloaded by hand from manual-only sources (e.g. India Code).

    python -I -m bharat_law.ingest.inbox              # import what is in the inbox, then list what is missing
    python -I -m bharat_law.ingest.inbox --checklist  # only list what is missing

Each PDF in the inbox is matched to one manual manifest entry: by a file name equal to the entry's slug, by
the name the site gives the download, or by the entry's title on the first page (when a Gazette original and an
India Code consolidation both match, the Gazette masthead decides). A match is moved into the
immutable raw store as ``raw/<tier>/manual/<slug>.pdf``; ``acquire --source <tier>`` then registers it.
Anything unmatched, ambiguous or not a PDF stays in the inbox and is reported.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from bharat_law.core.config import get_settings
from bharat_law.sources.manifests import ManifestEntry, shipped_manifests
from bharat_law.sources.raw import RawStore

_TITLE_ZONE = 1500  # characters of page one searched for a title (a Gazette masthead takes ~500)
_GAZETTE_MASTHEAD = "GAZETTE OF INDIA"
_SPACES = re.compile(r"\s+")


@dataclass
class InboxReport:
    imported: dict[str, str] = field(default_factory=dict)  # file name -> doc_id
    unmatched: list[str] = field(default_factory=list)
    ambiguous: dict[str, list[str]] = field(default_factory=dict)
    rejected: dict[str, str] = field(default_factory=dict)  # file name -> reason


def _normal(text: str) -> str:
    return _SPACES.sub(" ", text).strip().upper()


def _first_page_text(path: Path) -> str:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        if len(pdf) == 0:
            return ""
        page = pdf[0]
        textpage = page.get_textpage()
        try:
            return str(textpage.get_text_bounded())
        finally:
            textpage.close()
            page.close()
    finally:
        pdf.close()


def _candidates(path: Path, entries: list[ManifestEntry]) -> list[ManifestEntry]:
    name = path.name.lower()
    by_name = [e for e in entries if e.slug.lower() == path.stem.lower()]
    by_name = by_name or [e for e in entries if e.expected_filename and e.expected_filename.lower() == name]
    if by_name:
        return by_name
    zone = _normal(_first_page_text(path))[:_TITLE_ZONE]
    found = [e for e in entries if e.match_title and _normal(e.match_title) in zone]
    if len(found) > 1:
        # A Gazette original and the India Code consolidation share a title; only the Gazette has the masthead.
        from_gazette = _GAZETTE_MASTHEAD in zone
        found = [e for e in found if (e.authority == "gazette") == from_gazette] or found
    return found


def import_inbox(inbox: Path, raw: RawStore, entries: list[ManifestEntry]) -> InboxReport:
    report = InboxReport()
    manual = [e for e in entries if e.manual]
    for path in sorted(p for p in inbox.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"):
        with path.open("rb") as handle:
            head = handle.read(1024)
        if b"%PDF-" not in head:
            report.rejected[path.name] = "not a PDF (perhaps an error page saved by the browser)"
            continue
        try:
            found = _candidates(path, manual)
        except Exception as exc:  # pdfium could not open it  # noqa: BLE001
            report.rejected[path.name] = f"unreadable PDF: {type(exc).__name__}"
            continue
        if not found:
            report.unmatched.append(path.name)
        elif len(found) > 1:
            report.ambiguous[path.name] = sorted(e.doc_id for e in found)
        else:
            entry = found[0]
            raw.adopt(entry.tier, entry.manual_relative(), path)
            report.imported[path.name] = entry.doc_id
    return report


def checklist(raw: RawStore, entries: list[ManifestEntry], inbox: Path | None = None) -> str:
    """A Markdown list of manual downloads not yet imported, with where to get each one."""
    missing = [e for e in entries if e.manual and not raw.resolve(f"{e.tier}/{e.manual_relative()}").exists()]
    if not missing:
        return "All manual downloads are imported."
    target = f" and save it in `{inbox}`" if inbox else ""
    lines = [f"# Manual downloads still needed ({len(missing)})", ""]
    for entry in missing:
        hint = f" (the site names it `{entry.expected_filename}`)" if entry.expected_filename else ""
        lines.append(f"- [ ] **{entry.title}** [{entry.tier}]: open {entry.url or 'the publisher site'}, download "
                     f"the English PDF{target}{hint}. Or name the file `{entry.slug}.pdf`.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.inbox")
    parser.add_argument("--checklist", action="store_true", help="only list the manual downloads still needed")
    args = parser.parse_args(argv)
    settings = get_settings()
    inbox = settings.paths.inbox_dir
    inbox.mkdir(parents=True, exist_ok=True)
    raw = RawStore(settings.paths.raw_dir)
    entries = shipped_manifests()
    code = 0
    if not args.checklist:
        report = import_inbox(inbox, raw, entries)
        for name, doc_id in report.imported.items():
            print(f"IMPORTED  {name} -> {doc_id}")
        for name in report.unmatched:
            print(f"UNMATCHED {name}: rename it to <slug>.pdf (see the checklist)")
        for name, doc_ids in report.ambiguous.items():
            print(f"AMBIGUOUS {name}: could be {', '.join(doc_ids)}; rename it to <slug>.pdf")
        for name, reason in report.rejected.items():
            print(f"REJECTED  {name}: {reason}")
        code = 1 if report.unmatched or report.ambiguous or report.rejected else 0
    text = checklist(raw, entries, inbox)
    (inbox / "CHECKLIST.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
