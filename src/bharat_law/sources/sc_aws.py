"""T3: Supreme Court judgments from the AWS Open Data registry (CC-BY-4.0)."""
from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.sources.aws_open_data import (
    basename,
    iter_pdf_members,
    newest_metadata,
    parse_decision_date,
    read_metadata,
    text_value,
)
from bharat_law.sources.base import AcquireContext, HttpAdapter, SourceItem, SourceLayoutChanged, Unavailable
from bharat_law.sources.http import FetchError
from bharat_law.sources.raw import RawFile, Tier

logger = get_logger(__name__)

BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"
ATTRIBUTION = "Indian Supreme Court Judgments (AWS Open Data Registry), CC-BY-4.0"
_EXTRA = ("nc_display", "cnr", "disposal_nature", "judge", "author_judge", "petitioner", "respondent")


def parse_index(payload: dict[str, Any]) -> list[tuple[str, list[str], int | None]]:
    """(part name, file names, size in bytes) per tar part of a year's English index."""
    if isinstance(payload.get("parts"), list):
        return [(str(p["name"]), list(p.get("files", [])), p.get("size")) for p in payload["parts"]]
    if isinstance(payload.get("files"), list):
        return [("english.tar", list(payload["files"]), None)]
    raise SourceLayoutChanged(f"unknown index layout with keys {sorted(payload)}")


class SCAdapter(HttpAdapter):
    name = "t3"
    tier: Tier = "t3"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._metadata: dict[int, Path] = {}

    def discover(self, ctx: AcquireContext) -> Iterable[SourceItem | Unavailable]:
        sources = ctx.settings.sources
        year_to = sources.sc_year_to or datetime.now(UTC).year
        for year in range(sources.sc_year_from, year_to + 1):
            url = f"{BUCKET}/data/tar/year={year}/english/english.index.json"
            try:
                payload = ctx.client.get_json(url)
            except FetchError as exc:
                if exc.status in (403, 404):  # S3 answers 403 for a missing key in some buckets
                    logger.info("no Supreme Court index for %d", year)
                    continue
                raise
            for part, files, size in parse_index(payload):
                yield SourceItem(
                    key=f"sc:{year}:{part}", url=f"{BUCKET}/data/tar/year={year}/english/{part}", tier="t3",
                    raw_relative=f"sc/{year}/{part}", kind="tar", meta={"year": year, "files": files},
                    size_hint=size,
                )

    def fetch(self, ctx: AcquireContext, item: SourceItem) -> RawFile:
        year = int(item.meta["year"])
        if year not in self._metadata:
            partial = ctx.raw.partial_path(f"sc:{year}:metadata")
            partial.parent.mkdir(parents=True, exist_ok=True)
            ctx.client.download(f"{BUCKET}/metadata/parquet/year={year}/metadata.parquet", partial, kind="parquet")
            self._metadata[year] = ctx.raw.adopt("t3", f"sc/{year}/metadata.parquet", partial).path
        return super().fetch(ctx, item)

    def _metadata_rows(self, year: int, raw: RawFile) -> dict[str, dict[str, Any]]:
        path = self._metadata.get(year) or newest_metadata(raw.path.parent)
        if path is None:
            return {}
        return {str(row["path"]): row for row in read_metadata(path) if row.get("path")}

    def records(self, item: SourceItem, raw: RawFile, retrieved_at: datetime) -> list[DocumentRecord]:
        rows = self._metadata_rows(int(item.meta["year"]), raw)
        members = list(iter_pdf_members(raw.path, "_EN.pdf"))
        listed = set(item.meta.get("files") or [])
        missing = sorted(listed - {basename(m) for m, _ in members})
        if missing:  # a truncated or replaced archive: never register a partial year
            raise SourceLayoutChanged(f"{raw.relative} lacks {len(missing)} file(s) its index lists: {missing[:5]}")
        records = []
        for member, sha256 in members:
            stem = basename(member)[: -len("_EN.pdf")]
            row = rows.get(stem)
            extra = {"attribution": ATTRIBUTION}
            if row is None:
                extra["metadata"] = "missing"
                row = {}
            extra.update({key: value for key in _EXTRA if (value := text_value(row.get(key)))})
            records.append(DocumentRecord(
                doc_id=f"sc:{stem}", tier="t3", authority="judgment", doc_type="judgment", domain="other",
                title=text_value(row.get("title")) or stem, source_url=item.url,
                publisher="Supreme Court of India (via the AWS Open Data registry)", licence="CC-BY-4.0",
                retrieved_at=retrieved_at, sha256=sha256, raw_path=raw.relative, raw_member=member,
                decision_date=parse_decision_date(row.get("decision_date")), court="Supreme Court of India",
                case_id=text_value(row.get("case_id")) or stem,
                citation=text_value(row.get("citation")) or text_value(row.get("nc_display")), extra=extra,
            ))
        return records


def make_t3(settings: Settings) -> SCAdapter:
    return SCAdapter(settings)
