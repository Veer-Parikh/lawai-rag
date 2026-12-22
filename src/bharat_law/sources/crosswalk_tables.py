"""Build the old-law -> new-law crosswalk seed from a government correspondence table.

Source: the West Bengal Judicial Academy primer on the three new criminal laws, published as Calcutta High
Court general notice 11707. Its Parts I-III each carry a five-column table: new section | new heading |
old section | old heading | comment. This is a training publication, not a Gazette instrument, so every
row is recorded with ``authority: "explanatory"`` and starts unverified; an admin verifies rows in the app.

Usage::

    python -m bharat_law.sources.crosswalk_tables --out src/bharat_law/legal/data/crosswalk.json \
        --spot-check docs/audits/<date>-crosswalk-spot-check.md
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import itertools
import json
import random
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from bharat_law.core.config import get_settings
from bharat_law.core.logging import get_logger
from bharat_law.legal.crosswalk import row_id
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.registry import SourceRegistry

logger = get_logger(__name__)

SOURCE = {
    "url": "https://calcuttahighcourt.gov.in/Notice-Files/general-notice/11707",
    "publisher": "West Bengal Judicial Academy (Calcutta High Court general notice 11707)",
    "filename": "wbja_primer_calcutta_hc_11707.pdf",
}
# Words in a table's header cell that identify which Act pair the table maps: (new code, old code).
PAIRS: dict[str, tuple[str, str]] = {"Nyaya": ("BNS", "IPC"), "Nagarik": ("BNSS", "CrPC"), "Sakshya": ("BSA", "IEA")}


@dataclass(frozen=True)
class SeedRow:
    from_code: str | None
    from_section: str | None
    from_heading: str | None
    to_code: str | None
    to_section: str | None
    to_heading: str | None
    relation: str
    note: str


_PRIVATE_USE = re.compile(r"[\ue000-\uf8ff]")  # bullet glyphs from symbol fonts
_SECTION = re.compile(r"^\d{1,3}[A-Za-z]{0,4}(?:\([0-9A-Za-z]+\))*(?:/\([0-9A-Za-z]+\))*$")
_PREFIX = re.compile(r"^(?:sec(?:tion)?s?\.?|s\.)\s*", re.IGNORECASE)
_SEPARATORS = re.compile(r"\n|,|&|\band\b")
_UNCHANGED = ("no change", "same", "nil")


def clean_text(cell: str | None) -> str:
    """Flatten a table cell: drop symbol-font glyphs, re-join hyphenated line breaks, collapse whitespace."""
    text = _PRIVATE_USE.sub(" ", cell or "")
    text = re.sub(r"-\s*\n\s*", "-", text)
    return re.sub(r"\s+", " ", text).strip()


def section_labels(cell: str | None) -> list[str]:
    """Section numbers in a cell, e.g. '120(1)\\n120(2)' -> ['120(1)', '120(2)'], '376\\n(1)/(2)' -> ['376(1)/(2)']."""
    parts: list[str] = []
    for raw in _SEPARATORS.split(_PRIVATE_USE.sub(" ", cell or "")):
        part = _PREFIX.sub("", raw.strip()).rstrip(".").replace(" ", "")
        if not part:
            continue
        if part.startswith("(") and parts:
            parts[-1] += part  # a sub-section wrapped onto its own line
        else:
            parts.append(part)
    return [label for part in parts if _SECTION.match(part) for label in _split_slashes(part)]


def _split_slashes(label: str) -> list[str]:
    """'324(4)/(5)' -> ['324(4)', '324(5)']: one label per sub-section."""
    head, *rest = label.split("/")
    if not rest:
        return [label]
    base = head[: head.index("(")] if "(" in head else head
    return [head, *(base + tail for tail in rest)]


def relation_for(marker: str | None, *, has_old: bool, has_new: bool) -> str:
    if not has_old:
        return "new"
    if not has_new:
        return "omitted"
    text = (marker or "").strip().lower()
    if not text or text.startswith(_UNCHANGED):
        return "equivalent"
    return "modified"  # any substantive comment ("Minor change", "clubbed together", ...) records a change


def _pairs(old: list[str], new: list[str]) -> Iterable[tuple[str | None, str | None]]:
    if old and new:
        return zip(old, new, strict=True) if len(old) == len(new) else itertools.product(old, new)
    if new:
        return ((None, section) for section in new)
    return ((section, None) for section in old)


def parse_table_rows(rows: Sequence[Sequence[str | None]], *, new_code: str, old_code: str) -> list[SeedRow]:
    """Turn extracted table rows (new section, new heading, old section, old heading[, comment]) into seed rows."""
    seed: list[SeedRow] = []
    for row in rows:
        cells = [*(cell or "" for cell in row), "", "", "", "", ""][:5]
        new_cell, new_heading, old_cell, old_heading, marker = cells
        new, old = section_labels(new_cell), section_labels(old_cell)
        if not new and not old:
            continue  # header, chapter title or a page-break continuation
        note = clean_text(marker)
        relation = relation_for(note, has_old=bool(old), has_new=bool(new))
        if len(old) > 1 and len(new) > 1 and len(old) != len(new):
            # The table groups several sections on both sides; every pairing is kept for an admin to verify.
            note = f"Grouped in source: {len(old)} old / {len(new)} new sections. {note}".strip()
        for old_section, new_section in _pairs(old, new):
            seed.append(SeedRow(
                from_code=old_code if old_section else None,
                from_section=old_section,
                from_heading=(clean_text(old_heading) or None) if old_section else None,
                to_code=new_code if new_section else None,
                to_section=new_section,
                to_heading=(clean_text(new_heading) or None) if new_section else None,
                relation=relation,
                note=note,
            ))
    return seed


def is_mapping_table(table: Sequence[Sequence[str | None]]) -> bool:
    """Four or five columns, and not a numbered list ("Sl No. | Section | Description | Timeline")."""
    if not table or max(len(row) for row in table) < 4:
        return False
    return not re.match(r"s(?:l|r|erial)\b", clean_text(table[0][0] if table[0] else ""), re.IGNORECASE)


def fetch(raw_dir: Path, *, client: PoliteClient | None = None) -> Path:
    """Download the source PDF once into ``raw_dir``; later runs reuse the cached file.

    The request goes through ``PoliteClient``: the allowlist and access policy are checked on every redirect hop,
    and an HTML page served in place of the PDF is rejected."""
    path = raw_dir / SOURCE["filename"]
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        own = client is None
        http = client or PoliteClient(get_settings().sources, SourceRegistry())
        try:
            http.download(SOURCE["url"], path, kind="pdf")
        finally:
            if own:
                http.close()
    return path


def extract(pdf_path: Path) -> dict[tuple[str, str], list[tuple[int, SeedRow]]]:
    """Seed rows per (new code, old code) pair, each with the 1-based PDF page it came from."""
    import pdfplumber

    found: dict[tuple[str, str], list[tuple[int, SeedRow]]] = {pair: [] for pair in PAIRS.values()}
    current: tuple[str, str] | None = None
    with pdfplumber.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            for table in page.extract_tables():
                if not is_mapping_table(table):
                    continue
                header = clean_text(table[0][0] if table[0] else "")
                current = next((pair for word, pair in PAIRS.items() if word in header), current)
                if current is None:
                    continue
                new_code, old_code = current
                for seed_row in parse_table_rows(table, new_code=new_code, old_code=old_code):
                    found[current].append((page_number, seed_row))
    return found


def build_seed(pdf_path: Path) -> tuple[dict[str, object], list[tuple[str, int, SeedRow]]]:
    """The seed document plus (pair label, page, row) for every kept row (used for the spot-check sheet)."""
    digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    retrieved_at = datetime.fromtimestamp(pdf_path.stat().st_mtime, UTC).isoformat(timespec="seconds")
    seen: set[str] = set()
    rows: list[dict[str, object]] = []
    provenance: list[dict[str, object]] = []
    kept: list[tuple[str, int, SeedRow]] = []
    for (new_code, old_code), entries in extract(pdf_path).items():
        label = f"{old_code}->{new_code}"
        pages = [page for page, _ in entries]
        provenance.append({
            "url": SOURCE["url"], "publisher": SOURCE["publisher"], "retrieved_at": retrieved_at, "sha256": digest,
            "authority": "explanatory", "pair": label, "pages": f"{min(pages)}-{max(pages)}" if pages else "",
        })
        for page, seed_row in entries:
            record = dataclasses.asdict(seed_row)
            identifier = row_id(record)
            if identifier in seen:
                continue
            seen.add(identifier)
            rows.append(record)
            kept.append((label, page, seed_row))
    return {"provenance": provenance, "rows": rows}, kept


def spot_check_sheet(kept: list[tuple[str, int, SeedRow]], *, sample_size: int = 20, seed: int = 42) -> str:
    sample = random.Random(seed).sample(kept, min(sample_size, len(kept)))
    lines = [
        "# Crosswalk spot check",
        "",
        f"Source: [{SOURCE['publisher']}]({SOURCE['url']}). Open the PDF at the page given and tick each row",
        "whose mapping, headings and relation match the table. Wrong rows are fixed in the parser and re-run,",
        "never by editing the JSON.",
        "",
        "| OK | Pair | PDF page | Old section | New section | Relation |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for label, page, row in sample:
        old = f"{row.from_code} {row.from_section}" if row.from_section else "—"
        new = f"{row.to_code} {row.to_section}" if row.to_section else "—"
        lines.append(f"| [ ] | {label} | {page} | {old} | {new} | {row.relation} |")
    lines += ["", "Result: _owner to fill in (rows checked, rows wrong)._", ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the IPC/CrPC/IEA -> BNS/BNSS/BSA crosswalk seed")
    parser.add_argument("--out", type=Path, required=True, help="seed JSON to write")
    parser.add_argument("--spot-check", type=Path, help="Markdown checklist of 20 random rows to write")
    parser.add_argument("--raw-dir", type=Path, help="where the source PDF is cached (default: <data_dir>/raw/t0/crosswalk)")
    args = parser.parse_args(argv)

    raw_dir = args.raw_dir or get_settings().paths.data_dir / "raw" / "t0" / "crosswalk"
    seed, kept = build_seed(fetch(raw_dir))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(seed, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for label in sorted({entry[0] for entry in kept}):
        rows = [row for pair, _, row in kept if pair == label]
        counts = {relation: sum(r.relation == relation for r in rows) for relation in ("equivalent", "modified", "new", "omitted")}
        print(f"{label:12} {len(rows):5} rows  {counts}")
    if args.spot_check:
        args.spot_check.parent.mkdir(parents=True, exist_ok=True)
        args.spot_check.write_text(spot_check_sheet(kept), encoding="utf-8")


if __name__ == "__main__":
    main()
