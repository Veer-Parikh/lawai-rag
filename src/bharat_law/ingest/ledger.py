"""The per-stage ledger that makes every ingestion step resumable and their failures visible."""
from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from bharat_law.core.config import Settings

Stage = Literal["fetch", "normalize", "chunk", "embed", "upsert"]
StageStatus = Literal["ok", "failed", "skipped"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS stage_ledger (
    key TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    sha256 TEXT,
    detail TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (key, stage)
);
CREATE TABLE IF NOT EXISTS stage_changes (stage TEXT PRIMARY KEY, changes INTEGER NOT NULL);
"""


class StageLedger:
    def __init__(self, path: Path, *, wait_s: float = 60) -> None:
        """``wait_s``: how long to wait for another process that is writing. Several stages may run at once."""
        self.path, self._wait_s = path, wait_s
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.executescript(_SCHEMA)
        finally:
            connection.close()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.path), timeout=self._wait_s)

    def mark(self, key: str, stage: Stage, status: StageStatus, *, sha256: str | None = None, detail: str = "") -> None:
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    "INSERT INTO stage_ledger (key, stage, status, sha256, detail, updated_at) VALUES (?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(key, stage) DO UPDATE SET status = excluded.status, sha256 = excluded.sha256, "
                    "detail = excluded.detail, updated_at = excluded.updated_at",
                    (key, stage, status, sha256, detail, datetime.now(UTC).isoformat()),
                )
                self._changed(connection, stage)
        finally:
            connection.close()

    def _row(self, key: str, stage: Stage) -> tuple[str, str | None] | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT status, sha256 FROM stage_ledger WHERE key = ? AND stage = ?", (key, stage)
            ).fetchone()
        finally:
            connection.close()
        return None if row is None else (row[0], row[1])

    def status(self, key: str, stage: Stage) -> str | None:
        row = self._row(key, stage)
        return None if row is None else row[0]

    def done(self, key: str, stage: Stage, sha256: str | None = None) -> bool:
        row = self._row(key, stage)
        return row is not None and row[0] == "ok" and (sha256 is None or row[1] == sha256)

    def done_keys(self, stage: Stage) -> dict[str, str | None]:
        """Every finished key of a stage with its content hash; one query instead of one per document."""
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT key, sha256 FROM stage_ledger WHERE stage = ? AND status = 'ok'", (stage,)
            ).fetchall()
        finally:
            connection.close()
        return {key: sha for key, sha in rows}

    def _changed(self, connection: sqlite3.Connection, stage: Stage) -> None:
        connection.execute("INSERT INTO stage_changes VALUES (?, 1) ON CONFLICT(stage) DO UPDATE SET changes = changes + 1", (stage,))

    def state(self) -> str:
        """Changes whenever the chunks or points of a document were written or removed. The cache asks for it with every question, so it is a
        counter: to count tens of thousands of rows takes 30 ms."""
        connection = self._connect()
        try:
            rows = connection.execute("SELECT stage, changes FROM stage_changes WHERE stage IN ('chunk', 'upsert') ORDER BY stage").fetchall()
        finally:
            connection.close()
        return json.dumps(rows)

    def forget(self, stage: Stage, key_suffix: str) -> None:
        """Drop a stage's rows whose key ends with ``key_suffix`` (e.g. those of a deleted collection)."""
        connection = self._connect()
        try:
            with connection:
                connection.execute("DELETE FROM stage_ledger WHERE stage = ? AND substr(key, -length(?)) = ?",
                                   (stage, key_suffix, key_suffix))
                self._changed(connection, stage)
        finally:
            connection.close()

    def failures(self, stage: Stage) -> list[tuple[str, str]]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT key, detail FROM stage_ledger WHERE stage = ? AND status = 'failed' ORDER BY key", (stage,)
            ).fetchall()
        finally:
            connection.close()
        return [(key, detail) for key, detail in rows]


def stage_ledger(settings: Settings, *, wait_s: float = 60) -> StageLedger:
    return StageLedger(settings.paths.state_dir / "ingest_ledger.sqlite3", wait_s=wait_s)
