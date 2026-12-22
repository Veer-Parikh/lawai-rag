"""Dense vectors on disk, keyed by the hash of the embedded text.

Embedding is the slow step, so its output outlives any one corpus version or Qdrant collection: re-chunking or rebuilding
an index embeds only text that was never embedded before. One file per model.
"""
from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bharat_law.core.config import Settings
from bharat_law.ingest.embedder import model_spec

_MAX_PARAMS = 500


class VectorStore:
    def __init__(self, path: Path, dim: int) -> None:
        self.dim = dim
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute("CREATE TABLE IF NOT EXISTS vectors (text_hash TEXT PRIMARY KEY, vector BLOB NOT NULL)")

    def close(self) -> None:
        self._db.close()

    def put(self, hashes: Sequence[str], vectors: np.ndarray) -> None:
        if vectors.shape != (len(hashes), self.dim):
            raise ValueError(f"expected {(len(hashes), self.dim)} vectors, got {vectors.shape}")
        rows = [(h, v.astype("<f4").tobytes()) for h, v in zip(hashes, vectors, strict=True)]
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO vectors (text_hash, vector) VALUES (?, ?)", rows)

    def get(self, hashes: Sequence[str]) -> dict[str, np.ndarray]:
        found: dict[str, np.ndarray] = {}
        for start in range(0, len(hashes), _MAX_PARAMS):
            batch = list(hashes[start:start + _MAX_PARAMS])
            rows = self._db.execute(
                f"SELECT text_hash, vector FROM vectors WHERE text_hash IN ({', '.join('?' * len(batch))})", batch)
            found.update((h, np.frombuffer(blob, dtype="<f4")) for h, blob in rows)
        return found

    def missing(self, hashes: Sequence[str]) -> list[str]:
        """The hashes without a vector, once each, in order."""
        known: set[str] = set()
        for start in range(0, len(hashes), _MAX_PARAMS):
            batch = list(hashes[start:start + _MAX_PARAMS])
            known.update(row[0] for row in self._db.execute(
                f"SELECT text_hash FROM vectors WHERE text_hash IN ({', '.join('?' * len(batch))})", batch))
        return [h for h in dict.fromkeys(hashes) if h not in known]

    def count(self) -> int:
        return int(self._db.execute("SELECT COUNT(*) FROM vectors").fetchone()[0])


def vector_store(settings: Settings) -> VectorStore:
    spec = model_spec(settings.flags.embedder.model)
    return VectorStore(settings.paths.vectors_dir / f"{spec.name}@{spec.revision[:12]}.sqlite3", spec.dim)
