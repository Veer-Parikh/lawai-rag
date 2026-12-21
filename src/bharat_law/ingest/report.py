"""Dataset report: what is in the registry, per tier, and whether every record's provenance holds.

    python -I -m bharat_law.ingest.report [--markdown] [--check-provenance]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date

from bharat_law.core.config import get_settings
from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry, document_registry
from bharat_law.sources.raw import RawStore, file_sha256


@dataclass
class TierSummary:
    tier: str
    documents: int
    by_status: dict[str, int]
    by_doc_type: dict[str, int]
    date_min: date | None
    date_max: date | None
    raw_bytes: int


def _record_date(record: DocumentRecord) -> date | None:
    return record.decision_date or record.enactment_date or record.publication_date


def summarize(registry: DocumentRegistry, raw: RawStore) -> list[TierSummary]:
    grouped: dict[str, list[DocumentRecord]] = {}
    for record in registry.iter():
        grouped.setdefault(record.tier, []).append(record)
    summaries = []
    for tier in sorted(grouped):
        records = grouped[tier]
        dates = [d for d in map(_record_date, records) if d is not None]
        raw_bytes = 0
        for raw_path in {r.raw_path for r in records}:
            path = raw.resolve(raw_path)
            if path.exists():
                raw_bytes += path.stat().st_size
        summaries.append(
            TierSummary(
                tier=tier,
                documents=len(records),
                by_status=dict(sorted(Counter(r.extraction_status for r in records).items())),
                by_doc_type=dict(sorted(Counter(r.doc_type for r in records).items())),
                date_min=min(dates, default=None),
                date_max=max(dates, default=None),
                raw_bytes=raw_bytes,
            )
        )
    return summaries


def check_provenance(registry: DocumentRegistry, raw: RawStore) -> list[str]:
    """One problem per document: a missing raw file, changed bytes, or a blank publisher or licence.

    Records inside an archive are checked for the archive's presence only (re-hashing members of a
    multi-GB tar is the normaliser's job).
    """
    problems: list[str] = []
    hashes: dict[str, str] = {}
    for record in registry.iter():
        path = raw.resolve(record.raw_path)
        if not path.exists():
            problems.append(f"{record.doc_id}: raw file missing ({record.raw_path})")
            continue
        if record.raw_member is None:
            if record.raw_path not in hashes:
                hashes[record.raw_path] = file_sha256(path)
            if hashes[record.raw_path] != record.sha256:
                problems.append(f"{record.doc_id}: sha256 of {record.raw_path} no longer matches the record")
                continue
        if not record.publisher.strip():
            problems.append(f"{record.doc_id}: publisher is blank")
        elif not record.licence.strip():
            problems.append(f"{record.doc_id}: licence is blank")
    return problems


def _markdown(summaries: list[TierSummary]) -> str:
    lines = ["| Tier | Documents | By status | By type | Dates | Raw MB |", "| --- | --- | --- | --- | --- | --- |"]
    for s in summaries:
        status = ", ".join(f"{k} {v}" for k, v in s.by_status.items())
        types = ", ".join(f"{k} {v}" for k, v in s.by_doc_type.items())
        dates = f"{s.date_min} to {s.date_max}" if s.date_min else "-"
        lines.append(f"| {s.tier} | {s.documents} | {status} | {types} | {dates} | {s.raw_bytes / 2**20:.1f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.report")
    parser.add_argument("--markdown", action="store_true", help="print a Markdown table")
    parser.add_argument("--check-provenance", action="store_true", help="exit 1 if any record's provenance fails")
    args = parser.parse_args(argv)
    settings = get_settings()
    registry = document_registry(settings)
    raw = RawStore(settings.paths.raw_dir)
    summaries = summarize(registry, raw)
    if args.markdown:
        print(_markdown(summaries))
    else:
        for summary in summaries:
            print(json.dumps(asdict(summary), default=str))
    if args.check_provenance:
        problems = check_provenance(registry, raw)
        for problem in problems:
            print(f"PROBLEM {problem}")
        return 1 if problems else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
