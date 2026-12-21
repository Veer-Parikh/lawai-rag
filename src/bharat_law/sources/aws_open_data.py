"""Shared helpers for the AWS Open Data judgment buckets (Supreme Court and High Courts, CC-BY-4.0).

The metadata parquet files carry columns that must never be read: ``raw_html`` holds advocates' phone numbers
and e-mail addresses, and the High Court files also name advocates and FIR / police-station numbers. Only the
whitelisted columns below are ever loaded.
"""
from __future__ import annotations

import hashlib
import tarfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote

from bharat_law.sources.base import CorruptSource
from bharat_law.sources.http import PoliteClient

METADATA_COLUMNS: tuple[str, ...] = (
    "title", "petitioner", "respondent", "judge", "author_judge", "citation", "case_id", "cnr", "decision_date",
    "disposal_nature", "court", "path", "nc_display", "year",
)
HC_METADATA_COLUMNS: tuple[str, ...] = (
    "title", "judge", "cnr", "decision_date", "disposal_nature", "court", "case_type", "case_no", "bench_name",
    "petitioner", "respondent", "order_number", "order_type", "pdf_link",
)
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_DATE_FORMATS = ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y")


def read_metadata(path: Path, *, columns: tuple[str, ...] = METADATA_COLUMNS) -> list[dict[str, Any]]:
    """Rows of a metadata parquet, reading only the whitelisted columns present in the file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    try:
        available = set(pq.read_schema(path).names)
        table = pq.read_table(path, columns=[c for c in columns if c in available])
    except pa.ArrowException as exc:
        raise CorruptSource(f"unreadable metadata {path.name}: {exc}") from exc
    return list(table.to_pylist())


def parse_decision_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(value.strip(), fmt).date()
            except ValueError:
                continue
    return None


def _list(client: PoliteClient, bucket_url: str, prefix: str) -> Iterator[ET.Element]:
    token: str | None = None
    while True:
        url = f"{bucket_url}/?list-type=2&prefix={quote(prefix)}&delimiter=/"
        if token:
            url += f"&continuation-token={quote(token)}"
        root = ET.fromstring(client.get(url).content)
        yield root
        token = root.findtext(f"{_NS}NextContinuationToken")
        if root.findtext(f"{_NS}IsTruncated") != "true" or not token:
            return


def list_objects(client: PoliteClient, bucket_url: str, prefix: str) -> list[tuple[str, int]]:
    """(key, size) of every object directly under ``prefix`` (S3 ListObjectsV2, all pages)."""
    found = []
    for page in _list(client, bucket_url, prefix):
        for item in page.iter(f"{_NS}Contents"):
            found.append((item.findtext(f"{_NS}Key") or "", int(item.findtext(f"{_NS}Size") or 0)))
    return found


def list_prefixes(client: PoliteClient, bucket_url: str, prefix: str) -> list[str]:
    """The "folders" directly under ``prefix``."""
    found = []
    for page in _list(client, bucket_url, prefix):
        for item in page.iter(f"{_NS}CommonPrefixes"):
            found.append(item.findtext(f"{_NS}Prefix") or "")
    return found


def iter_pdf_members(tar_path: Path, suffix: str = ".pdf") -> Iterator[tuple[str, str]]:
    """(member name, sha256 of its bytes) for each PDF in a tar, read in memory; nothing is extracted.

    A damaged archive raises ``CorruptSource``."""
    try:
        with tarfile.open(tar_path, "r:*") as tar:
            for member in tar:
                if not member.isfile() or not member.name.lower().endswith(suffix.lower()):
                    continue
                handle = tar.extractfile(member)
                if handle is None:
                    continue
                digest = hashlib.sha256()
                with handle:
                    while block := handle.read(1 << 20):
                        digest.update(block)
                yield member.name, digest.hexdigest()
    except tarfile.TarError as exc:
        raise CorruptSource(f"unreadable archive {tar_path.name}: {exc}") from exc


def basename(member: str) -> str:
    return PurePosixPath(member.replace("\\", "/")).name


def text_value(value: Any) -> str | None:
    """A metadata value as non-empty text, or None."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def newest_metadata(folder: Path) -> Path | None:
    """The most recent ``metadata*.parquet`` stored in a raw folder (refreshes are stored as ``@sha12``)."""
    candidates = [p for p in folder.glob("metadata*.parquet") if not p.name.startswith("metadata-mobile")]
    return max(candidates, key=lambda p: p.stat().st_mtime, default=None)
