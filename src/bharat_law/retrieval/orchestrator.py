"""The retrieval pipeline: question in, labelled evidence and a verdict out.

    index -> embed -> dense + bm25 -> fuse -> rerank -> expand -> trim -> gate

Every step is a ``stage("retrieve.<step>")`` and a number in ``timings_ms``. Models and SQLite run in worker threads, so
the event loop stays free. Any step can be switched off in ``Flags.retrieval``.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Protocol

import grpc
import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ApiException

from bharat_law.core.config import Settings, config_hash
from bharat_law.core.logging import get_logger
from bharat_law.core.tracing import stage
from bharat_law.ingest.embedder import CountTokens
from bharat_law.ingest.parent_store import ParentStore, parent_store
from bharat_law.legal.crosswalk import CrosswalkRow
from bharat_law.query.types import QueryPlan
from bharat_law.retrieval.evidence import build_evidence
from bharat_law.retrieval.fusion import drop_copies, rrf, weighted
from bharat_law.retrieval.gate import assess
from bharat_law.retrieval.qdrant_store import embedder_id
from bharat_law.retrieval.rerank import can_skip, make_reranker, reranker_spec
from bharat_law.retrieval.search import Searcher
from bharat_law.retrieval.trim import trim
from bharat_law.retrieval.types import Candidate, Evidence, RetrievalResult

logger = get_logger(__name__)

_INDEX_TTL_S = 30.0  # how long a moved alias may go unnoticed
_OUTAGES = (grpc.RpcError, ApiException, OSError)  # OSError covers refused connections and timeouts


class RetrievalUnavailable(RuntimeError):
    """Search cannot run now. The message names the missing part and never contains the question."""


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...


class PairScorer(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class _Index:
    collection: str
    corpus_version: str
    store: ParentStore
    checked_at: float


class Retriever:
    """One per process. Models load on the first search unless they are passed in."""

    def __init__(self, client: AsyncQdrantClient, settings: Settings, *, crosswalk: Callable[[], Sequence[CrosswalkRow]],
                 embedder: QueryEmbedder | None = None, reranker: PairScorer | None = None,
                 count_tokens: CountTokens | None = None, today: Callable[[], date] = date.today) -> None:
        self._client, self._settings = client, settings
        self._flags, self._limits = settings.flags.retrieval, settings.retrieval
        self._crosswalk, self._today = crosswalk, today
        self._embedder, self._reranker, self._count_tokens = embedder, reranker, count_tokens
        self._config_hash = config_hash(settings)
        self._spec = reranker_spec(settings)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval")
        self._lock = asyncio.Lock()
        self._index: _Index | None = None

    async def close(self) -> None:
        self._pool.shutdown(wait=True)
        if self._index is not None:
            self._index.store.close()

    async def retrieve(self, plan: QueryPlan) -> RetrievalResult:
        timings: dict[str, float] = {}
        warnings: list[str] = []

        @contextmanager
        def timed(name: str) -> Iterator[Any]:
            started = time.perf_counter()
            with stage(f"retrieve.{name}") as span:
                yield span
            timings[name] = round((time.perf_counter() - started) * 1000, 2)

        started = time.perf_counter()
        with stage("retrieve", query_hash=plan.raw_hash, config_hash=self._config_hash) as span:
            with timed("index"):
                index = await self._live_index()
                await self._load_models()
            lists, fused = await self._search(plan, index, timed)
            with timed("load"):
                chunks = await self._run(index.store.get_chunks, [c.chunk_id for c in fused])
            if missing := len(fused) - len(chunks):
                warnings.append(f"{missing} result{'s' if missing > 1 else ''} left out: the index and the chunk store are "
                                "out of step.")
                logger.warning("%d of %d results have no row in the %s chunk store", missing, len(fused), index.corpus_version)
            fused = [c for c in fused if c.chunk_id in chunks]

            skip = self._flags.rerank == "policy" and can_skip(lists.get("dense", []), lists.get("bm25", []),
                                                               margin=self._limits.skip_margin)
            candidates = fused[:self._limits.rerank_top]
            if self._flags.rerank != "never" and fused:
                pool = fused[:self._limits.skip_check] if skip else fused
                with timed("rerank") as inner:
                    inner.set_attribute("candidates", len(pool))
                    candidates = await self._rerank(plan.text, pool, [chunks[c.chunk_id].embed_text for c in pool])
            with timed("expand"):
                evidence = await self._run(self._expand, candidates, index.store, plan)
            with timed("trim"):
                if self._flags.trim:
                    evidence = await self._run(self._trim, evidence, plan.text)
            with timed("gate"):
                gate = assess(evidence, plan.cited, spec=self._spec, as_of=plan.filters.as_of)
            span.set_attribute("tier", gate.tier)
            span.set_attribute("evidence", len(evidence))
        timings["total"] = round((time.perf_counter() - started) * 1000, 2)
        logger.info("retrieved %d for %s: %s in %.0f ms", len(evidence), plan.raw_hash[:12], gate.tier, timings["total"])
        return RetrievalResult(candidates=candidates, evidence=evidence, gate=gate, timings_ms=timings,
                               config_hash=self._config_hash, corpus_version=index.corpus_version,
                               reranked=self._flags.rerank != "never" and not skip and bool(fused),
                               warnings=tuple(warnings), lists=lists)

    async def _run(self, function: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._pool, function, *args)

    async def _ask(self, request: Awaitable[Any]) -> Any:
        try:
            return await request
        except _OUTAGES as exc:
            logger.warning("Qdrant request failed: %s", type(exc).__name__)
            raise RetrievalUnavailable(f"Qdrant did not answer ({type(exc).__name__}).") from exc

    async def _live_index(self) -> _Index:
        """The collection behind the alias and the chunk store of the same corpus version."""
        async with self._lock:
            current = self._index
            if current is not None and time.monotonic() - current.checked_at < _INDEX_TTL_S:
                return current
            alias = self._settings.index.alias
            aliases = (await self._ask(self._client.get_aliases())).aliases
            collection = next((a.collection_name for a in aliases if a.alias_name == alias), None)
            if collection is None:
                raise RetrievalUnavailable("There is no published index yet (run bharat_law.ingest.index).")
            if current is not None and current.collection == collection:
                self._index = replace(current, checked_at=time.monotonic())
                return self._index
            metadata = (await self._ask(self._client.get_collection(collection))).config.metadata or {}
            if f"{metadata.get('embedder')}@{metadata.get('embedder_revision')}" != embedder_id(self._settings):
                raise RetrievalUnavailable(f"{collection} was built with another embedding model than the configured one.")
            version = collection.removeprefix(f"{alias}_")
            try:
                store = parent_store(self._settings, version, read_only=True)
            except FileNotFoundError as exc:
                raise RetrievalUnavailable(f"The chunk store {version} for {collection} is missing.") from exc
            # an older store stays open: searches that started before the switch still read from it
            self._index = _Index(collection, version, store, time.monotonic())
            return self._index

    async def _load_models(self) -> None:
        async with self._lock:
            if self._embedder is None and self._flags.mode != "bm25":
                from bharat_law.ingest.embedder import make_embedder

                self._embedder = await self._run(lambda: make_embedder(self._settings, threads=self._limits.threads))
            if self._reranker is None and self._flags.rerank != "never":
                self._reranker = await self._run(make_reranker, self._settings)
            if self._count_tokens is None and self._flags.trim:
                from bharat_law.ingest.embedder import token_counter

                self._count_tokens = await self._run(token_counter, self._settings)

    async def _search(self, plan: QueryPlan, index: _Index,
                      timed: Callable[[str], Any]) -> tuple[dict[str, list[Candidate]], list[Candidate]]:
        """The separate lists (when there are any) and the fused, de-duplicated top."""
        searcher = Searcher(self._client, index.collection, self._settings)
        mode = self._flags.mode
        vector: Any = None
        if mode != "bm25":
            assert self._embedder is not None
            with timed("embed"):
                vector = await self._run(self._embedder.embed_query, plan.text)

        async def dense() -> list[Candidate]:
            with timed("dense"):
                return await self._ask(searcher.dense(vector, plan.filters))

        async def bm25() -> list[Candidate]:
            with timed("bm25"):
                return await self._ask(searcher.bm25(plan.text, plan.filters))

        lists: dict[str, list[Candidate]] = {}
        if mode == "hybrid" and self._flags.fusion_location == "server":
            with timed("hybrid"):
                fused = await self._ask(searcher.server_hybrid(vector, plan.text, plan.filters))
        else:
            if mode == "hybrid":
                lists["dense"], lists["bm25"] = await asyncio.gather(dense(), bm25())
            else:
                lists[mode] = await (dense() if mode == "dense" else bm25())
            with timed("fuse"):
                if mode == "hybrid" and self._flags.fusion == "weighted":
                    fused = weighted(lists["dense"], lists["bm25"], dense_weight=self._limits.dense_weight)
                else:
                    fused = rrf(list(lists.values()), k=self._limits.rrf_k)
        return lists, drop_copies(fused)[:self._limits.candidates]

    async def _rerank(self, query: str, pool: list[Candidate], texts: list[str]) -> list[Candidate]:
        assert self._reranker is not None
        scores = await self._run(self._reranker.score, query, texts)
        scored = [replace(c, score=s, stage="reranked") for c, s in zip(pool, scores, strict=True)]
        return sorted(scored, key=lambda c: -c.score)[:self._limits.rerank_top]

    def _expand(self, candidates: list[Candidate], store: ParentStore, plan: QueryPlan) -> list[Evidence]:
        scored = self._flags.rerank != "never"
        evidence = build_evidence(candidates, store, self._crosswalk(), plan.filters, self._limits, cited=plan.cited,
                                  today=self._today(), min_score=self._spec.medium if scored else 0.0,
                                  small_to_big=self._flags.small_to_big, expand=self._flags.expansion)
        return evidence if scored else [replace(e, score=None) for e in evidence]  # a fused score is not a relevance

    def _trim(self, evidence: list[Evidence], query: str) -> list[Evidence]:
        assert self._count_tokens is not None
        return trim(evidence, query, self._count_tokens, budget=self._limits.context_tokens)
