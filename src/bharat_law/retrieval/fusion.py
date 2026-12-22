"""Combining the dense and the BM25 list into one ranking."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from bharat_law.retrieval.types import Candidate


def _ranked(scores: dict[str, float], found: dict[str, Candidate]) -> list[Candidate]:
    """Best first; equal scores keep the order in which they were found."""
    order = sorted(scores, key=lambda i: -scores[i])
    return [replace(found[i], score=scores[i], stage="fused") for i in order]


def rrf(lists: Sequence[Sequence[Candidate]], k: int) -> list[Candidate]:
    """Reciprocal rank fusion: only positions count, so scores on different scales can be combined."""
    scores: dict[str, float] = {}
    found: dict[str, Candidate] = {}
    for candidates in lists:
        for rank, candidate in enumerate(candidates, start=1):
            found.setdefault(candidate.chunk_id, candidate)
            scores[candidate.chunk_id] = scores.get(candidate.chunk_id, 0.0) + 1 / (k + rank)
    return _ranked(scores, found)


def weighted(dense: Sequence[Candidate], bm25: Sequence[Candidate], *, dense_weight: float) -> list[Candidate]:
    """Each list scaled to 0..1, then a weighted sum. Keeps score gaps that RRF ignores, but depends on the scaling."""
    scores: dict[str, float] = {}
    found: dict[str, Candidate] = {}
    for candidates, weight in ((dense, dense_weight), (bm25, 1 - dense_weight)):
        if not candidates:
            continue
        low = min(c.score for c in candidates)
        spread = max(c.score for c in candidates) - low
        for candidate in candidates:
            found.setdefault(candidate.chunk_id, candidate)
            scaled = (candidate.score - low) / spread if spread else 1.0
            scores[candidate.chunk_id] = scores.get(candidate.chunk_id, 0.0) + weight * scaled
    return _ranked(scores, found)


def drop_copies(candidates: Sequence[Candidate]) -> list[Candidate]:
    """The Gazette and India Code copies of a provision are the same evidence: keep the source that ranked first, with
    all its chunks, so the reranker does not spend half its budget reading text twice."""
    source: dict[str, str] = {}
    return [c for c in candidates if source.setdefault(c.anchor, c.doc_id) == c.doc_id]
