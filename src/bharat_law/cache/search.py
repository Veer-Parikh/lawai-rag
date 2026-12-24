"""From a question to a result: check it, plan it, look for a stored result, and only then search.

    input guardrail -> epoch -> plan -> same plan? -> similar question? -> widen -> search -> store

Nothing sees the question before the guardrail: what follows gets it without personal numbers, and an instruction to the model gets no further. Planning takes a millisecond or two and is never skipped. So each question is checked and remembered in its conversation like any other, and
a follow-up is looked up as the complete question that it became.
"""
from __future__ import annotations

import sqlite3
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

import numpy as np
import redis.asyncio as aioredis

from bharat_law.cache.answers import AnswerStore
from bharat_law.cache.embedding import VectorCache
from bharat_law.cache.keys import guard_key, plan_key
from bharat_law.cache.results import ResultStore
from bharat_law.cache.semantic import SemanticIndex
from bharat_law.cache.store import RedisStore, keep, look
from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.core.metrics import CACHE_HIT_SECONDS, GUARDRAIL_TRIGGERS
from bharat_law.core.tracing import stage
from bharat_law.guardrails.input import InputCheck, InputError, check_input
from bharat_law.query.plan import Planner
from bharat_law.query.types import QueryPlan, question_hash
from bharat_law.retrieval.gate import doubt
from bharat_law.retrieval.orchestrator import RetrievalUnavailable, Retriever
from bharat_law.retrieval.types import RetrievalResult, SearchFilters

logger = get_logger(__name__)

NOT_A_QUESTION = "This reads like an instruction to the assistant. Please send only the legal question."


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
    check: InputCheck
    hit: Hit | None = None
    key: str | None = None  # of the plan, for what is made from the result; None when nothing of it may be kept


class Caches:
    """All that is kept in Redis. One per process."""

    def __init__(self, client: aioredis.Redis, settings: Settings) -> None:
        store = RedisStore(client, pause_s=settings.cache.pause_s, at_once=settings.redis.max_connections)
        self.vectors = VectorCache(store, settings)
        self.results = ResultStore(store, ttl_s=settings.cache.ttl_s)
        self.similar = SemanticIndex(store, settings)
        self.answers = AnswerStore(store, ttl_s=settings.cache.ttl_s)


class CachedSearch:
    def __init__(self, planner: Planner, retriever: Retriever, settings: Settings, *, results: ResultStore, similar: SemanticIndex) -> None:
        self._planner, self._retriever, self._flags, self._guardrails = planner, retriever, settings.flags.cache, settings.flags.guardrails
        self._results, self._similar = results, similar

    async def find(self, question: str, *, filters: SearchFilters | None = None, session: str | None = None, fresh: bool = False,
                   screen: Callable[[str], Awaitable[bool]] | None = None) -> Found:
        """``fresh``: search again, and replace what is stored. ``screen``: a second look at the question, after our rules and before everything else."""
        started = time.perf_counter()
        check = self._checked(question)
        if screen is not None and not check.injection and await screen(check.text):
            GUARDRAIL_TRIGGERS.labels(stage="input", kind="model").inc()
            check = replace(check, injection="model")
        question = check.text
        with stage("search", query_hash=question_hash(question)) as span:
            if check.injection:
                plan = QueryPlan(raw_hash=question_hash(question), text="", intent="out_of_scope", decided_by="rules", route="refuse", reason=NOT_A_QUESTION)
                return Found(plan, await self._retriever.retrieve(plan), check)
            epoch, outage = await self._epoch()  # before everything else: see Retriever.epoch
            plan = await self._planner.plan(question, filters=filters, session=session)
            if plan.route in ("clarify", "refuse"):  # nothing to look up; needs no index
                return Found(plan, await self._retriever.retrieve(plan), check)
            if outage is not None:
                raise outage
            if epoch is None:
                return await self._search(plan, check)
            key = plan_key(epoch, plan)
            stored: tuple[RetrievalResult, Hit] | None = None
            similar: tuple[str, np.ndarray] | None = None  # guard and vector, where a similar question may do
            if self._flags.retrieval and not fresh and (same := await look("retrieval", self._results.get(key))):
                stored = same.value, Hit("retrieval", same.age_s)
            elif self._flags.semantic and plan.route == "search":
                similar = guard_key(epoch, plan, self._flags.semantic_guard), (await self._retriever.embed_queries([plan.text]))[0]
                if not fresh:
                    stored = await look("semantic", self._near(*similar))
            span.set_attribute("cache", stored[1].layer if stored else "miss")
            if stored:
                result, hit = stored
                seconds = time.perf_counter() - started
                CACHE_HIT_SECONDS.labels(layer=hit.layer).observe(seconds)
                return Found(plan, replace(result, gate=doubt(result.gate, plan.doubts), timings_ms={"total": round(seconds * 1000, 2)}), check, hit, key)
            found = await self._search(plan, check)
            if found.plan.partial or found.result.partial:
                return found
            if self._flags.retrieval or self._flags.semantic:
                await keep("retrieval", self._results.put(key, _without_doubts(found.result, plan)))
            if similar is not None:
                await keep("semantic", self._similar.add(*similar, key))
            return replace(found, key=key)

    def _checked(self, question: str) -> InputCheck:
        try:
            check = check_input(question, self._guardrails)
        except InputError as exc:
            GUARDRAIL_TRIGGERS.labels(stage="input", kind=exc.reason).inc()
            raise
        for kind in (*check.masked, *([check.injection] if check.injection else ()), *(["personal"] if check.personal else ())):
            GUARDRAIL_TRIGGERS.labels(stage="input", kind=kind).inc()
        return check

    async def _epoch(self) -> tuple[str | None, RetrievalUnavailable | None]:
        """The epoch, or None when nothing may be cached. An outage of the index is raised later: some questions need no index."""
        if not (self._flags.retrieval or self._flags.semantic or self._flags.exact):
            return None, None
        try:
            return await self._retriever.epoch(), None
        except RetrievalUnavailable as exc:
            return None, exc
        except (sqlite3.Error, OSError) as exc:
            logger.warning("the state of the corpus could not be read (%s): this question is not cached", type(exc).__name__)
            return None, None

    async def _near(self, guard: str, vector: np.ndarray) -> tuple[RetrievalResult, Hit] | None:
        near = await self._similar.find(guard, vector)
        stored = await self._results.get(near.result_key) if near else None
        return (stored.value, Hit("semantic", stored.age_s, round(near.similarity, 4))) if near and stored else None

    async def _search(self, plan: QueryPlan, check: InputCheck) -> Found:
        plan = await self._planner.widen(plan)
        return Found(plan, await self._retriever.retrieve(plan), check)


def _without_doubts(result: RetrievalResult, plan: QueryPlan) -> RetrievalResult:
    """The doubts of a plan quote the question ("What 4521 refers to was not understood"), and Redis gets no text of a question. A hit has the same doubts in
    its own plan, because they are part of both keys, and takes them from there."""
    return replace(result, gate=replace(result.gate, reasons=tuple(r for r in result.gate.reasons if r not in plan.doubts)))
