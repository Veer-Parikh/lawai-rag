"""T4: a bounded subset of High Court judgments from the AWS Open Data registry (CC-BY-4.0).

Driven by ``sources.t4_courts`` x ``sources.t4_years``; with no courts configured it discovers nothing. With
``sources.t4_criminal_only`` only criminal cases are registered. The case type comes from the title ("CRL.M.C./5833/2022 of
...") and is a court's own abbreviation, so every court needs its pattern in ``CRIMINAL_CASE_TYPES``. The stored archives stay
complete.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.sources.aws_open_data import (
    HC_METADATA_COLUMNS,
    basename,
    iter_pdf_members,
    list_objects,
    list_prefixes,
    newest_metadata,
    parse_decision_date,
    read_metadata,
    text_value,
)
from bharat_law.sources.base import AcquireContext, HttpAdapter, SourceItem, Unavailable
from bharat_law.sources.raw import RawFile, Tier

BUCKET = "https://indian-high-court-judgments.s3.amazonaws.com"
ATTRIBUTION = "Indian High Court Judgments (AWS Open Data Registry), CC-BY-4.0"
_SKIP_BENCHES = {"testcase"}
DELHI = "7_26"
COURT_NAMES = {DELHI: "High Court of Delhi"}  # for documents without metadata
CRIMINAL_CASE_TYPES = {DELHI: re.compile(r"CRL\b|\(CRL\b|BAIL\b|DEATH SENTENCE|\(PMLA\)", re.IGNORECASE)}
_CASE_TYPE = re.compile(r"[^/\d]*")  # "W.P.(CRL)/12/2024 of A VS B", "CRL.M.C. 8809/2025": all before the number
_DATE_IN_NAME = re.compile(r"_(\d{4}-\d{2}-\d{2})$")
_EXTRA = ("cnr", "disposal_nature", "judge", "petitioner", "respondent")


logger = get_logger(__name__)


def is_criminal_case(court: str, label: str) -> bool:
    """Whether a title or heading names a criminal case type of this court. Party names never count."""
    case_type = _CASE_TYPE.match(label.strip())
    return bool(case_type and CRIMINAL_CASE_TYPES[court].search(case_type[0]))


class HCAdapter(HttpAdapter):
    name = "t4"
    tier: Tier = "t4"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._metadata: dict[tuple[str, str, int], Path] = {}

    def discover(self, ctx: AcquireContext) -> Iterable[SourceItem | Unavailable]:
        sources = ctx.settings.sources
        unknown = [c for c in sources.t4_courts if c not in CRIMINAL_CASE_TYPES]
        if sources.t4_criminal_only and unknown:
            raise ValueError(f"no criminal case types are known for the courts {', '.join(unknown)}: add them to "
                             "CRIMINAL_CASE_TYPES, or set sources.t4_criminal_only=false")
        for court in sources.t4_courts:
            for year in sources.t4_years:
                for bench_prefix in list_prefixes(ctx.client, BUCKET, f"data/tar/year={year}/court={court}/"):
                    bench = bench_prefix.rstrip("/").rsplit("bench=", 1)[-1]
                    if bench in _SKIP_BENCHES:
                        continue
                    for key, size in list_objects(ctx.client, BUCKET, bench_prefix):
                        if not key.endswith(".tar"):
                            continue
                        part = key.rsplit("/", 1)[-1]
                        yield SourceItem(
                            key=f"hc:{court}:{bench}:{year}:{part}", url=f"{BUCKET}/{key}", tier="t4",
                            raw_relative=f"hc/{court}/{bench}/{year}/{part}", kind="tar",
                            meta={"court": court, "bench": bench, "year": year}, size_hint=size,
                        )

    def fetch(self, ctx: AcquireContext, item: SourceItem) -> RawFile:
        court, bench, year = str(item.meta["court"]), str(item.meta["bench"]), int(item.meta["year"])
        if (court, bench, year) not in self._metadata:
            partial = ctx.raw.partial_path(f"hc:{court}:{bench}:{year}:metadata")
            partial.parent.mkdir(parents=True, exist_ok=True)
            url = f"{BUCKET}/metadata/parquet/year={year}/court={court}/bench={bench}/metadata.parquet"
            ctx.client.download(url, partial, kind="parquet")
            stored = ctx.raw.adopt("t4", f"hc/{court}/{bench}/{year}/metadata.parquet", partial)
            self._metadata[(court, bench, year)] = stored.path
        return super().fetch(ctx, item)

    def records(self, item: SourceItem, raw: RawFile, retrieved_at: datetime) -> list[DocumentRecord]:
        court, bench, year = str(item.meta["court"]), str(item.meta["bench"]), int(item.meta["year"])
        path = self._metadata.get((court, bench, year)) or newest_metadata(raw.path.parent)
        rows: dict[str, dict[str, Any]] = {}
        if path is not None:
            for meta_row in read_metadata(path, columns=HC_METADATA_COLUMNS):
                if meta_row.get("pdf_link"):
                    rows.setdefault(basename(str(meta_row["pdf_link"])), meta_row)
        seen: set[tuple[str, str, str]] = set()
        records = []
        other = 0
        for member, sha256 in iter_pdf_members(raw.path):
            name = basename(member)
            found = rows.get(name)
            extra = {"attribution": ATTRIBUTION, "bench": bench}
            if found is None:
                extra["metadata"] = "missing"
            row: dict[str, Any] = found or {}
            stem = name[: -len(".pdf")] if name.lower().endswith(".pdf") else name
            title = text_value(row.get("title"))
            if title and self.settings.sources.t4_criminal_only and not is_criminal_case(court, title):
                other += 1
                continue
            in_name = _DATE_IN_NAME.search(stem)
            decided = parse_decision_date(row.get("decision_date") or (in_name[1] if in_name else None))
            cnr = text_value(row.get("cnr"))
            if cnr:
                key = (cnr, str(decided), text_value(row.get("order_number")) or "")
                if key in seen:
                    continue  # the same order published twice
                seen.add(key)
            extra.update({k: value for k in _EXTRA if (value := text_value(row.get(k)))})
            records.append(DocumentRecord(
                doc_id=f"hc:{court}:{stem}", tier="t4", authority="judgment", doc_type="judgment", domain="other",
                title=title or stem, source_url=item.url,
                publisher="High Courts of India (via the AWS Open Data registry)", licence="CC-BY-4.0",
                retrieved_at=retrieved_at, sha256=sha256, raw_path=raw.relative, raw_member=member,
                decision_date=decided, court=text_value(row.get("court")) or COURT_NAMES.get(court, f"High Court {court}"),
                case_id=" ".join(filter(None, (text_value(row.get("case_type")), text_value(row.get("case_no")))))
                or (title or stem).split(" of ")[0].strip(),
                extra=extra,
            ))
        if other:
            logger.info("%s: %d cases of other types left out, %d kept", item.key, other, len(records))
        return records


def make_t4(settings: Settings) -> HCAdapter:
    return HCAdapter(settings)
