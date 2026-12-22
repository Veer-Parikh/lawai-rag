"""The Qdrant searches. Results leave as :class:`Candidate`; no Qdrant type goes further (rule R9)."""
from __future__ import annotations

from typing import Any

import numpy as np
from qdrant_client import AsyncQdrantClient, models

from bharat_law.core.config import Settings
from bharat_law.retrieval.filters import build_filter, matches
from bharat_law.retrieval.qdrant_store import BM25, DENSE, bm25_document
from bharat_law.retrieval.types import Candidate, SearchFilters


def _candidate(point: models.ScoredPoint, stage: str) -> Candidate:
    payload = point.payload or {}
    return Candidate(chunk_id=str(point.id), parent_id=payload["parent_id"], anchor=payload["anchor"], score=point.score,
                     stage=stage, payload=payload)


class Searcher:
    def __init__(self, client: AsyncQdrantClient, collection: str, settings: Settings) -> None:
        self._client = client
        self._collection = collection
        self._settings = settings.retrieval
        self._prefilter = settings.flags.retrieval.prefilter
        self._params = models.SearchParams(hnsw_ef=self._settings.hnsw_ef)

    async def dense(self, vector: np.ndarray, filters: SearchFilters) -> list[Candidate]:
        return await self._search("dense", filters, query=vector.tolist(), using=DENSE, search_params=self._params)

    async def bm25(self, text: str, filters: SearchFilters) -> list[Candidate]:
        return await self._search("bm25", filters, query=bm25_document(text), using=BM25)

    async def server_hybrid(self, vector: np.ndarray, text: str, filters: SearchFilters) -> list[Candidate]:
        """Both searches and their fusion in one request; the separate lists and scores are not returned."""
        limit = self._limit(filters)
        flt = build_filter(filters) if self._prefilter else None
        return await self._search(
            "fused", filters, query=models.RrfQuery(rrf=models.Rrf(k=self._settings.rrf_k)),
            prefetch=[models.Prefetch(query=vector.tolist(), using=DENSE, filter=flt, params=self._params, limit=limit),
                      models.Prefetch(query=bm25_document(text), using=BM25, filter=flt, limit=limit)])

    def _limit(self, filters: SearchFilters) -> int:
        """Filtering afterwards throws results away, so it has to start with more, and may still end with too few."""
        needs_more = not self._prefilter and build_filter(filters) is not None
        return self._settings.per_search * (self._settings.postfilter_factor if needs_more else 1)

    async def _search(self, stage: str, filters: SearchFilters, **query: Any) -> list[Candidate]:
        if self._prefilter and "prefetch" not in query:
            query["query_filter"] = build_filter(filters)
        response = await self._client.query_points(self._collection, limit=self._limit(filters), with_payload=True, **query)
        found = [_candidate(p, stage) for p in response.points]
        if not self._prefilter:
            found = [c for c in found if matches(c.payload, filters)]
        return found[:self._settings.per_search]
