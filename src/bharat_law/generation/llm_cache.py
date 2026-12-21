"""On-disk prompt cache for batch LLM jobs (SQLite). Never used for user-facing requests."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from bharat_law.generation.llm import LLMResult


class PromptCache:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, result_json TEXT NOT NULL, created_at TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._path)

    def get(self, key: str) -> LLMResult | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT result_json FROM llm_cache WHERE key = ?", (key,)).fetchone()
        finally:
            connection.close()
        return LLMResult(**json.loads(row[0])) if row else None

    def put(self, key: str, result: LLMResult) -> None:
        connection = self._connect()
        try:
            with connection:
                connection.execute(
                    "INSERT OR REPLACE INTO llm_cache (key, result_json, created_at) VALUES (?, ?, ?)",
                    (key, json.dumps(dataclasses.asdict(result)), datetime.now(UTC).isoformat()),
                )
        finally:
            connection.close()
