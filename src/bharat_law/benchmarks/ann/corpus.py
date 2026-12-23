"""What the study searches: the vectors of the live collection as one matrix, read from the SQLite stores. Qdrant is not asked.

The rows have the order of the live index (:func:`bharat_law.ingest.embed.priority`): a graph depends on the order in which its points arrive, and passages of one
judgment arrive together.
"""
from __future__ import annotations

import functools
import hashlib
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from bharat_law.core.config import Settings
from bharat_law.ingest.documents import DocumentRecord, document_registry
from bharat_law.ingest.embed import priority
from bharat_law.ingest.ledger import stage_ledger
from bharat_law.ingest.models import Chunk
from bharat_law.ingest.parent_store import ParentStore, parent_store
from bharat_law.ingest.vector_store import vector_store
from bharat_law.retrieval.filters import matches
from bharat_law.retrieval.qdrant_store import collection_name, embedder_id
from bharat_law.retrieval.types import SearchFilters
from bharat_law.sources.raw import ensure_free_space

SEED = 7
_BATCH = 2_000  # chunks read at a time
_ABOUT = "about.json"  # written last: without it the export is not finished

# Real filters of the search, from rare to common; the shares are those of 2026-12-23.
FILTERS = {
    "act": SearchFilters(act_codes=("BNS",)),  # 0.12 %
    "statutes": SearchFilters(tiers=("t0", "t1")),  # 0.92 %; the search sends a second request with it, to find Acts among 98 % judgments
    "cites_302": SearchFilters(cited_sections=("act:IPC:s302",)),  # 10.6 %
    "judgments": SearchFilters(doc_types=("judgment",)),  # 97.8 %
    "in_force": SearchFilters(as_of=date(2025, 1, 1)),  # nearly all, but the filter with the most conditions
}
ACTS = "statutes"


def study_dir(settings: Settings) -> Path:
    return settings.paths.data_dir / "ann"


@dataclass(frozen=True)
class Corpus:
    vectors: np.ndarray  # (points, dim), unit length; read from the file when used
    ids: np.ndarray  # chunk ids, as in the live collection
    masks: dict[str, np.ndarray]  # for each of FILTERS, which points it keeps
    stamp: str  # changes with the points, their vectors and what the filters keep

    def __len__(self) -> int:
        return len(self.vectors)

    def part(self, points: int) -> Corpus:
        """A random part in the same order; always the same one."""
        if points >= len(self):
            return self
        rows = np.sort(np.random.default_rng(SEED).choice(len(self), points, replace=False))
        return Corpus(self.vectors[rows], self.ids[rows], {name: mask[rows] for name, mask in self.masks.items()}, self.stamp)

    @functools.cached_property
    def _row(self) -> dict[bytes, int]:
        return {chunk_id: row for row, chunk_id in enumerate(self.ids.tolist())}

    def rows_of(self, ids: Iterable[str]) -> list[int]:
        try:
            return [self._row[chunk_id.encode()] for chunk_id in ids]
        except KeyError as exc:
            raise LookupError(f"{exc.args[0].decode()} is not in the export: run `prepare` again") from exc


def _indexed(settings: Settings) -> list[DocumentRecord]:
    collection = collection_name(settings)
    suffix = f"@{collection}"
    wanted = {key.removesuffix(suffix) for key in stage_ledger(settings).done_keys("upsert") if key.endswith(suffix)}
    records = sorted((r for r in document_registry(settings).iter() if r.doc_id in wanted), key=priority)
    if len(records) != len(wanted) or not records:
        raise LookupError(f"{collection} has {len(wanted)} documents, {len(records)} of them are registered")
    return records


def _batches(store: ParentStore, records: Iterable[DocumentRecord]) -> Iterator[list[Chunk]]:
    batch: list[Chunk] = []
    for record in records:
        batch += store.chunks_for(record.doc_id)
        if len(batch) >= _BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def export(settings: Settings, folder: Path) -> Corpus:
    """Write the vectors, ids and filter masks of every point of the live collection."""
    records = _indexed(settings)
    store, vectors = parent_store(settings, read_only=True), vector_store(settings)
    try:
        points = sum(store.chunk_count(record.doc_id) for record in records)
        ensure_free_space(folder, min_free_gb=settings.sources.min_free_gb, needed_bytes=points * vectors.dim * 4)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / _ABOUT).unlink(missing_ok=True)
        matrix = np.lib.format.open_memmap(folder / "vectors.npy", mode="w+", dtype=np.float32, shape=(points, vectors.dim))
        ids = np.empty(points, dtype="S36")
        masks = {name: np.zeros(points, dtype=bool) for name in FILTERS}
        digest, row = hashlib.sha256(), 0
        for chunks in _batches(store, records):
            found = vectors.get([c.text_hash for c in chunks])
            if missing := sorted({c.doc_id for c in chunks if c.text_hash not in found}):
                raise LookupError(f"indexed, but without vectors: {', '.join(missing[:5])}")
            block = np.stack([found[c.text_hash] for c in chunks])
            if not np.allclose(np.linalg.norm(block, axis=1), 1, atol=1e-5):
                raise ValueError("the vectors are not of unit length: a dot product would not rank them as Qdrant does")
            here = slice(row, row + len(chunks))
            matrix[here], ids[here] = block, [c.chunk_id for c in chunks]
            for name, filters in FILTERS.items():
                masks[name][here] = [matches(c.payload, filters) for c in chunks]
            digest.update(block.tobytes())
            digest.update(ids[here].tobytes())
            row += len(chunks)
        matrix.flush()
        del matrix  # Windows does not let anyone replace a file that is still mapped
    finally:
        store.close()
        vectors.close()
    for mask in masks.values():
        digest.update(np.packbits(mask).tobytes())
    np.save(folder / "ids.npy", ids)
    np.savez_compressed(folder / "masks.npz", allow_pickle=False, **masks)
    about = {"stamp": digest.hexdigest()[:8], "points": points, "collection": collection_name(settings), "model": embedder_id(settings)}
    (folder / _ABOUT).write_text(json.dumps(about, indent=1), encoding="utf-8")
    return load(settings, folder)


def load(settings: Settings, folder: Path) -> Corpus:
    if not (folder / _ABOUT).exists():
        raise FileNotFoundError(f"no finished export in {folder}: run `prepare` first")
    about = json.loads((folder / _ABOUT).read_text(encoding="utf-8"))
    if about["model"] != embedder_id(settings):
        raise ValueError(f"the export holds vectors of {about['model']}, not of {embedder_id(settings)}: run `prepare` again")
    with np.load(folder / "masks.npz") as saved:
        masks = {name: saved[name] for name in saved.files}
    if set(masks) != set(FILTERS):
        raise ValueError("the export was made for other filters: run `prepare` again")
    return Corpus(np.load(folder / "vectors.npy", mmap_mode="r"), np.load(folder / "ids.npy"), masks, about["stamp"])
