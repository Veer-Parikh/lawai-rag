"""Document provenance records and the versioned registry that holds them.

Every acquired document gets one ``DocumentRecord``: where it came from, when, under which licence,
its hash, and where its raw bytes live. The registry keeps every content version (``document_versions``)
and resets normalisation when the content changes. (``legal/store.py:DocumentStore`` is a different
thing: the legal catalog of Acts and their versions.)
"""
from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from bharat_law.core.config import Settings
from bharat_law.sources.raw import Tier

Authority = Literal["gazette", "india_code", "explanatory", "judgment"]
DocType = Literal[
    "act", "constitution", "notification", "report", "handbook", "faq", "press_release", "judgment", "table"
]
ExtractionStatus = Literal["pending", "ok", "ocr", "needs_ocr", "partial", "failed"]

ALLOWED_EXTRA_KEYS: frozenset[str] = frozenset(
    {
        "item_uuid", "handle", "givenid", "act_number", "ministry", "department", "so_number",
        "report_number", "nc_display", "cnr", "disposal_nature", "judge", "author_judge", "petitioner",
        "respondent", "bench", "metadata", "attribution", "published_citation",
    }
)

_AUTHORITIES_BY_TIER: dict[str, frozenset[str]] = {
    "t0": frozenset({"gazette", "india_code"}),
    "t1": frozenset({"gazette", "india_code"}),
    "t2": frozenset({"explanatory"}),
    "t3": frozenset({"judgment"}),
    "t4": frozenset({"judgment"}),
}
_SHA256 = re.compile(r"[0-9a-f]{64}")


class DocumentRecord(BaseModel):
    model_config = ConfigDict(frozen=True)

    doc_id: str
    tier: Tier
    authority: Authority
    doc_type: DocType
    domain: str
    title: str
    source_url: str
    publisher: str
    licence: str
    retrieved_at: datetime
    sha256: str
    language: str = "en"
    raw_path: str
    raw_member: str | None = None  # the member name when the document sits inside a tar archive
    publication_date: date | None = None
    enactment_date: date | None = None
    decision_date: date | None = None
    consolidated_as_of: date | None = None
    court: str | None = None
    case_id: str | None = None
    citation: str | None = None
    text_path: str | None = None
    extraction_status: ExtractionStatus = "pending"
    page_count: int | None = None
    cited_sections: tuple[str, ...] = ()
    extra: dict[str, str] = {}

    @field_validator("source_url")
    @classmethod
    def _https_only(cls, value: str) -> str:
        if not value.startswith("https://"):
            raise ValueError("source_url must be an https URL")
        return value

    @field_validator("retrieved_at")
    @classmethod
    def _aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("retrieved_at must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        if not _SHA256.fullmatch(value):
            raise ValueError("sha256 must be 64 lowercase hex characters")
        return value

    @field_validator("extra")
    @classmethod
    def _whitelisted_extra(cls, value: dict[str, str]) -> dict[str, str]:
        unknown = sorted(set(value) - ALLOWED_EXTRA_KEYS)
        if unknown:
            raise ValueError(f"extra keys not allowed: {unknown}")
        return value

    @model_validator(mode="after")
    def _tier_matches_authority(self) -> DocumentRecord:
        if self.authority not in _AUTHORITIES_BY_TIER[self.tier]:
            raise ValueError(f"tier {self.tier} cannot have authority {self.authority!r}")
        return self


_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    extraction_status TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    record_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS documents_tier_status ON documents (tier, extraction_status);
CREATE TABLE IF NOT EXISTS document_versions (
    doc_id TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    raw_path TEXT NOT NULL,
    PRIMARY KEY (doc_id, sha256)
);
"""

_RESET = {"text_path": None, "extraction_status": "pending", "page_count": None, "cited_sections": ()}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class DocumentRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.executescript(_SCHEMA)
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path))

    def _write(self, connection: sqlite3.Connection, record: DocumentRecord) -> None:
        connection.execute(
            "INSERT INTO documents (doc_id, tier, extraction_status, sha256, record_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(doc_id) DO UPDATE SET tier = excluded.tier, "
            "extraction_status = excluded.extraction_status, sha256 = excluded.sha256, "
            "record_json = excluded.record_json, updated_at = excluded.updated_at",
            (record.doc_id, record.tier, record.extraction_status, record.sha256, record.model_dump_json(), _now()),
        )

    def upsert(self, record: DocumentRecord) -> Literal["new", "updated", "unchanged"]:
        """Register a document. New content for a known id is a new version and needs normalising again."""
        connection = self._connect()
        try:
            with connection:
                row = connection.execute("SELECT sha256 FROM documents WHERE doc_id = ?", (record.doc_id,)).fetchone()
                if row is not None and row[0] == record.sha256:
                    return "unchanged"
                outcome: Literal["new", "updated"] = "new" if row is None else "updated"
                if outcome == "updated":
                    record = record.model_copy(update=_RESET)
                self._write(connection, record)
                connection.execute(
                    "INSERT INTO document_versions (doc_id, sha256, retrieved_at, raw_path) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(doc_id, sha256) DO UPDATE SET retrieved_at = excluded.retrieved_at, "
                    "raw_path = excluded.raw_path",
                    (record.doc_id, record.sha256, record.retrieved_at.isoformat(), record.raw_path),
                )
                return outcome
        finally:
            connection.close()

    def get(self, doc_id: str) -> DocumentRecord | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT record_json FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        finally:
            connection.close()
        return None if row is None else DocumentRecord.model_validate_json(row[0])

    def get_many(self, doc_ids: Sequence[str]) -> dict[str, DocumentRecord]:
        """Records by id; unknown ids are left out."""
        connection = self._connect()
        try:
            rows = connection.execute(f"SELECT record_json FROM documents WHERE doc_id IN ({', '.join('?' * len(doc_ids))})", list(doc_ids)).fetchall()
        finally:
            connection.close()
        return {record.doc_id: record for (payload,) in rows if (record := DocumentRecord.model_validate_json(payload))}

    def iter(self, *, tier: Tier | None = None, status: ExtractionStatus | None = None) -> Iterator[DocumentRecord]:
        clauses: list[str] = []
        params: list[str] = []
        if tier is not None:
            clauses.append("tier = ?")
            params.append(tier)
        if status is not None:
            clauses.append("extraction_status = ?")
            params.append(status)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        connection = self._connect()
        try:
            rows = connection.execute(f"SELECT record_json FROM documents{where} ORDER BY doc_id", params).fetchall()
        finally:
            connection.close()
        for (payload,) in rows:
            yield DocumentRecord.model_validate_json(payload)

    def versions(self, doc_id: str) -> list[tuple[str, datetime]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT sha256, retrieved_at FROM document_versions WHERE doc_id = ? ORDER BY retrieved_at, rowid",
                (doc_id,),
            ).fetchall()
        finally:
            connection.close()
        return [(sha, datetime.fromisoformat(when)) for sha, when in rows]

    def counts(self) -> dict[str, dict[str, int]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT tier, extraction_status, COUNT(*) FROM documents GROUP BY tier, extraction_status "
                "ORDER BY tier, extraction_status"
            ).fetchall()
        finally:
            connection.close()
        result: dict[str, dict[str, int]] = {}
        for tier, status, count in rows:
            result.setdefault(tier, {})[status] = count
        return result

    def set_normalized(
        self,
        doc_id: str,
        *,
        text_path: str | None,
        status: ExtractionStatus,
        page_count: int | None,
        cited_sections: tuple[str, ...] = (),
        citation: str | None = None,
    ) -> DocumentRecord:
        """Store the result of normalising. ``citation`` corrects the published one, which is kept in ``extra``; without a correction it is back."""
        record = self.get(doc_id)
        if record is None:
            raise KeyError(doc_id)
        extra = dict(record.extra)
        published = extra.pop("published_citation", record.citation or "")
        if citation:
            extra["published_citation"] = published
        updated = record.model_copy(
            update={"text_path": text_path, "extraction_status": status, "page_count": page_count,
                    "cited_sections": tuple(cited_sections), "citation": citation or published or None, "extra": extra}
        )
        connection = self._connect()
        try:
            with connection:
                self._write(connection, updated)
        finally:
            connection.close()
        return updated


def document_registry(settings: Settings) -> DocumentRegistry:
    return DocumentRegistry(settings.paths.state_dir / "documents.sqlite3")
