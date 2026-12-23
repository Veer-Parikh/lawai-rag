"""From a question to a result: plan it, look for a stored result, and only then search.

    epoch -> plan -> same plan? -> similar question? -> widen -> search -> store

Planning takes a millisecond or two and is never skipped. So each question is checked and remembered in its conversation like any other, and
a follow-up is looked up as the complete question that it became.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, replace

import numpy as np
import redis.asyncio as aioredis

from bharat_law.cache.embedding import VectorCache
from bharat_law.cache.keys import guard_key, plan_key
from bharat_law.cache.results import ResultStore, Stored
from bharat_law.cache.semantic import SemanticIndex
from bharat_law.cache.store import RedisStore, keep, look
from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.core.metrics import CACHE_HIT_SECONDS
from bharat_law.core.tracing import stage
from bharat_law.query.plan import Planner
from bharat_law.query.types import QueryPlan, question_hash
from bharat_law.retrieval.orchestrator import RetrievalUnavailable, Retriever
from bharat_law.retrieval.types import RetrievalResult, SearchFilters

logger = get_logger(__name__)


@dataclass(frozen=True)
class Hit:
    """Where a stored result came from; the user is told."""

    layer: str  # "retrieval": the same plan; "semantic": the same question in slightly other words
    age_s: int
    similarity: float | None = None


@dataclass(frozen=True)
class Found:
    plan: QueryPlan
    result: RetrievalResult
    hit: Hit | None = None


class Caches:
    """All that is kept in Redis. One per process."""

    def __init__(self, client: aioredis.Redis, settings: Settings) -> None:
        store = RedisStore(client, pause_s=settings.cache.pause_s)
        self.vectors = VectorCache(store, settings)
        self.results = ResultStore(store, ttl_s=settings.cache.ttl_s)
        self.similar = SemanticIndex(store, settings)


class CachedSearch:
    def __init__(self, planner: Planner, retriever: Retriever, settings: Settings, *, results: ResultStore, similar: SemanticIndex) -> None:
        self._planner, self._retriever, self._flags = planner, retriever, settings.flags.cache
        self._results, self._similar = results, similar

    async def find(self, question: str, *, filters: SearchFilters | None = None, session: str | None = None, fresh: bool = False) -> Found:
        """``fresh``: search again, and replace what is stored."""
        started = time.perf_counter()
        with stage("search", query_hash=question_hash(question)) as span:
            epoch, outage = await self._epoch()  # before everything else: see Retriever.epoch
            plan = await self._planner.plan(question, filters=filters, session=session)
            if plan.route in ("clarify", "refuse"):  # nothing to look up; needs no index
                return Found(plan, await self._retriever.retrieve(plan))
            if outage is not None:
                raise outage
            if epoch is None:
                return await self._search(plan)
            key, guard, vector = plan_key(epoch, plan), "", None
            if self._flags.semantic and plan.route == "search":
                guard = guard_key(epoch, plan, self._flags.semantic_guard)
                vector = (await self._retriever.embed_queries([plan.text]))[0]
            found = None if fresh else await self._stored(plan, key, guard, vector)
            span.set_attribute("cache", found.hit.layer if found and found.hit else "miss")
            if found and found.hit:
                seconds = time.perf_counter() - started
                CACHE_HIT_SECONDS.labels(layer=found.hit.layer).observe(seconds)
                return replace(found, result=replace(found.result, timings_ms={"total": round(seconds * 1000, 2)}))
            found = await self._search(plan)
            if not (found.plan.partial or found.result.partial):
                await keep(self._results.put(key, found.result))
                if vector is not None:
                    await keep(self._similar.add(guard, vector, key))
            return found

    async def _epoch(self) -> tuple[str | None, RetrievalUnavailable | None]:
        """The epoch, or None when nothing may be cached. An outage of the index is raised later: some questions need no index."""
        if not (self._flags.retrieval or self._flags.semantic):
            return None, None
        try:
            return await self._retriever.epoch(), None
        except RetrievalUnavailable as exc:
            return None, exc
        except (sqlite3.Error, OSError) as exc:
            logger.warning("the state of the corpus could not be read (%s): this question is not cached", type(exc).__name__)
            return None, None

    async def _stored(self, plan: QueryPlan, key: str, guard: str, vector: np.ndarray | None) -> Found | None:
        if self._flags.retrieval and (same := await look("retrieval", self._results.get(key))):
            return Found(plan, same.result, Hit("retrieval", same.age_s))
        if vector is not None and (near := await look("semantic", self._near(guard, vector))):
            stored, similarity = near
            return Found(plan, stored.result, Hit("semantic", stored.age_s, round(similarity, 4)))
        return None

    async def _near(self, guard: str, vector: np.ndarray) -> tuple[Stored, float] | None:
        near = await self._similar.find(guard, vector)
        stored = await self._results.get(near.result_key) if near else None
        return (stored, near.similarity) if near and stored else None

    async def _search(self, plan: QueryPlan) -> Found:
        plan = await self._planner.widen(plan)
        return Found(plan, await self._retriever.retrieve(plan))
