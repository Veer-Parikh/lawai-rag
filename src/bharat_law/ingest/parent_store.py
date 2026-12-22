"""The SQLite parent/chunk store: one file per corpus version, looked up by id and by anchor."""
from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bharat_law.core.config import Settings
from bharat_law.ingest.models import Chunk, Parent

_SCHEMA = """
CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, anchor TEXT NOT NULL, title TEXT NOT NULL, text TEXT NOT NULL,
    token_count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS parents_doc ON parents (doc_id);
CREATE INDEX IF NOT EXISTS parents_anchor ON parents (anchor);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, parent_id TEXT NOT NULL, doc_id TEXT NOT NULL, anchor TEXT NOT NULL, kind TEXT NOT NULL,
    seq INTEGER NOT NULL, header TEXT NOT NULL, text TEXT NOT NULL, token_count INTEGER NOT NULL, chunker TEXT NOT NULL,
    corpus_version TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks (doc_id, seq);
CREATE INDEX IF NOT EXISTS chunks_anchor ON chunks (anchor);
"""
_PARENT_COLUMNS = "parent_id, doc_id, anchor, title, text, token_count"
_CHUNK_COLUMNS = ("chunk_id, parent_id, doc_id, anchor, kind, seq, header, text, token_count, chunker, corpus_version, "
                  "payload")
_MAX_PARAMS = 500


class ParentStore:
    """Holds one connection: the bulk stages write tens of thousands of documents.

    Retrieval opens the store ``read_only``: a missing file is then an error instead of a new, empty store. Threads may share
    a store: a lock covers every query until its rows are read, or two threads would mix up their results.
    """

    def __init__(self, path: Path, *, read_only: bool = False) -> None:
        self.path = path
        self._lock = threading.Lock()
        if read_only:
            if not path.exists():
                raise FileNotFoundError(f"no chunk store at {path}")
            self._db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, check_same_thread=False)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _read(self, sql: str, values: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._db.execute(sql, values).fetchall()

    def replace_document(self, doc_id: str, parents: list[Parent], chunks: list[Chunk]) -> None:
        """Swap a document's rows in one transaction, so a reader never sees half a document."""
        with self._lock, self._db:
            self._db.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            self._db.execute("DELETE FROM parents WHERE doc_id = ?", (doc_id,))
            self._db.executemany(
                f"INSERT INTO parents ({_PARENT_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?)",
                [(p.parent_id, p.doc_id, p.anchor, p.title, p.text, p.token_count) for p in parents],
            )
            self._db.executemany(
                f"INSERT INTO chunks ({_CHUNK_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [(c.chunk_id, c.parent_id, c.doc_id, c.anchor, c.kind, c.seq, c.header, c.text, c.token_count, c.chunker,
                  c.corpus_version, json.dumps(c.payload, sort_keys=True)) for c in chunks],
            )

    def get_parents(self, parent_ids: list[str]) -> list[Parent]:
        """Parents in the order asked for; unknown ids are left out."""
        found: dict[str, Parent] = {}
        for start in range(0, len(parent_ids), _MAX_PARAMS):
            batch = parent_ids[start:start + _MAX_PARAMS]
            rows = self._read(
                f"SELECT {_PARENT_COLUMNS} FROM parents WHERE parent_id IN ({', '.join('?' * len(batch))})", batch)
            found.update((row[0], Parent(*row)) for row in rows)
        return [found[i] for i in parent_ids if i in found]

    def parents_by_anchor(self, anchors: list[str]) -> dict[str, list[Parent]]:
        """Every source's copy of each anchor; unknown anchors are left out."""
        found: dict[str, list[Parent]] = {}
        for start in range(0, len(anchors), _MAX_PARAMS):
            batch = anchors[start:start + _MAX_PARAMS]
            rows = self._read(f"SELECT {_PARENT_COLUMNS} FROM parents WHERE anchor IN "
                              f"({', '.join('?' * len(batch))}) ORDER BY doc_id", batch)
            for row in rows:
                found.setdefault(row[2], []).append(Parent(*row))
        return found

    def parent_payload(self, parent: Parent) -> dict[str, Any]:
        """The filterable metadata of a parent, taken from its first chunk; {} if it has none."""
        rows = self._read("SELECT payload FROM chunks WHERE doc_id = ? AND parent_id = ? ORDER BY seq LIMIT 1",
                          (parent.doc_id, parent.parent_id))
        return json.loads(rows[0][0]) if rows else {}

    def chunks_of(self, parent: Parent) -> list[Chunk]:
        """A parent's own chunks, in document order."""
        return self._chunks("doc_id = ? AND parent_id = ? ORDER BY seq", parent.doc_id, parent.parent_id)

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]:
        """Chunks by id; unknown ids are left out."""
        found: dict[str, Chunk] = {}
        for start in range(0, len(chunk_ids), _MAX_PARAMS):
            batch = chunk_ids[start:start + _MAX_PARAMS]
            found.update((c.chunk_id, c) for c in self._chunks(f"chunk_id IN ({', '.join('?' * len(batch))})", *batch))
        return found

    def chunks_for(self, doc_id: str) -> list[Chunk]:
        return self._chunks("doc_id = ? ORDER BY seq", doc_id)

    def chunk_count(self, doc_id: str) -> int:
        return int(self._read("SELECT COUNT(*) FROM chunks WHERE doc_id = ?", (doc_id,))[0][0])

    def by_anchor(self, anchor: str) -> list[Chunk]:
        return self._chunks("anchor = ? ORDER BY doc_id, seq", anchor)

    def _chunks(self, where: str, *values: str) -> list[Chunk]:
        rows = self._read(f"SELECT {_CHUNK_COLUMNS} FROM chunks WHERE {where}", values)
        names = _CHUNK_COLUMNS.split(", ")
        return [Chunk(**{**dict(zip(names, row, strict=True)), "payload": json.loads(row[-1])}) for row in rows]

    def counts(self) -> dict[str, int]:
        row = self._read(
            "SELECT (SELECT COUNT(DISTINCT doc_id) FROM chunks), (SELECT COUNT(*) FROM parents), (SELECT COUNT(*) FROM chunks)"
        )[0]
        return {"documents": row[0], "parents": row[1], "chunks": row[2]}


def parent_store(settings: Settings, corpus_version: str | None = None, *, read_only: bool = False) -> ParentStore:
    return ParentStore(settings.paths.chunks_dir / f"{corpus_version or settings.index.corpus_version}.sqlite3",
                       read_only=read_only)
