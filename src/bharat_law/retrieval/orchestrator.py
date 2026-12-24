"""The retrieval pipeline: question in, labelled evidence and a verdict out.

    index -> embed -> dense + bm25 -> fuse -> rerank -> cited_law -> expand -> trim -> gate -> cite

The plan (``query.plan``) says which way to go. ``fast`` answers a lookup from our own records and falls back to the search when
that is not certain; ``clarify`` and ``refuse`` return their reason and look for nothing.

The searches run twice: over everything, and over the Acts alone, which keep some places among the candidates. Judgments
outnumber sections of Acts by far, and would push the law itself out (rule R1). For the same reason some places in the evidence
belong to sections of Acts; what the found judgments cite helps to choose them (``law_places``).

Every step is a ``stage("retrieve.<step>")`` and a number in ``timings_ms``. Models and SQLite run in worker threads, so
the event loop stays free. Any step can be switched off in ``Flags.retrieval``.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Protocol

import grpc
import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ApiException

from bharat_law.cache.embedding import VectorCache
from bharat_law.cache.keys import code_state, digest
from bharat_law.core.config import Settings, config_hash
from bharat_law.core.logging import get_logger
from bharat_law.core.tracing import stage
from bharat_law.ingest.embedder import CountTokens
from bharat_law.ingest.ledger import StageLedger, stage_ledger
from bharat_law.ingest.models import Chunk
from bharat_law.ingest.parent_store import ParentStore, parent_store
from bharat_law.legal.crosswalk import CrosswalkRow
from bharat_law.query.fastpath import Fast, fast_answer
from bharat_law.query.types import QueryPlan
from bharat_law.retrieval.evidence import Collected, CrosswalkIndex, build_evidence, cite
from bharat_law.retrieval.fusion import drop_copies, rrf, weighted
from bharat_law.retrieval.gate import assess, doubt, mapping_doubts
from bharat_law.retrieval.law_places import CitedLaw, LawSignals, cited_law, fused_sections, sections_of
from bharat_law.retrieval.qdrant_store import embedder_id, index_state
from bharat_law.retrieval.references import Cited, Citer
from bharat_law.retrieval.rerank import can_skip, make_reranker, place_of, reranker_spec
from bharat_law.retrieval.search import Searcher
from bharat_law.retrieval.trim import trim
from bharat_law.retrieval.types import Candidate, Evidence, Gate, RetrievalResult, SearchFilters, provision_of

logger = get_logger(__name__)

_TTL_S = 30.0  # how long a moved alias may go unnoticed
_LEDGER_WAIT_S = .5  # a question does not wait longer for a job that is writing
_ACT_TIERS = ("t0", "t1")
_OUTAGES = (grpc.RpcError, ApiException, OSError)  # OSError covers refused connections and timeouts


class RetrievalUnavailable(RuntimeError):
    """Search cannot run now. The message names the missing part and never contains the question."""


class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...
    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...


class PairScorer(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True)
class _Index:
    collection: str
    state: str  # which graph and copy answer, see `index_state`
    corpus_version: str
    store: ParentStore
    checked_at: float


def _acts_only(filters: SearchFilters) -> SearchFilters | None:
    """The filters narrowed to Acts; None if they already leave only Acts, or none at all."""
    acts = tuple(t for t in filters.tiers if t in _ACT_TIERS)
    if filters.tiers and len(acts) in (0, len(filters.tiers)):
        return None
    if filters.act_codes or filters.sections or filters.courts or filters.cited_sections:
        return None
    if filters.year_from is not None or filters.year_to is not None:  # judgments have years, sections do not
        return None
    return filters.model_copy(update={"tiers": acts or _ACT_TIERS})


def _best_of_sections(lists: Sequence[Sequence[Candidate]], *, k: int) -> list[Candidate]:
    """Sections of Acts in fused order, each with the best chunk that each search found in it. The searches often like different
    parts of a section, and the reranker should see the one that answers the question."""
    best: dict[str, dict[str, Candidate]] = {}
    for found in lists:
        seen: set[str] = set()
        for candidate in found:
            if (place := place_of(candidate)) not in seen:
                seen.add(place)
                best.setdefault(place, {}).setdefault(candidate.anchor, candidate)
    order = fused_sections([list(dict.fromkeys(place_of(c) for c in found)) for found in lists], k)
    return [replace(c, stage="fused", score=1 / (k + rank)) for rank, place in enumerate(order, start=1) for c in best[place].values()]


def _with_places(everything: Sequence[Candidate], statutes: Sequence[Candidate], *, places: int,
                 limit: int) -> list[Candidate]:
    """The best ``limit`` candidates, among them the best ``places`` sections of Acts."""
    merged = drop_copies([*everything, *(s for s in statutes if s.chunk_id not in {c.chunk_id for c in everything})])
    sections = list(dict.fromkeys(place_of(c) for c in statutes))[:places]
    kept = set(list(dict.fromkeys(c.anchor for c in statutes if place_of(c) in sections))[:limit])
    free = limit - sum(c.anchor in kept for c in merged)
    result = []
    for candidate in merged:
        if candidate.anchor in kept:
            result.append(candidate)
        elif free > 0:
            result.append(candidate)
            free -= 1
    return result


class Retriever:
    """One per process. Models load on the first search unless they are passed in."""

    def __init__(self, client: AsyncQdrantClient, settings: Settings, *, crosswalk: Callable[[], Sequence[CrosswalkRow]],
                 embedder: QueryEmbedder | None = None, reranker: PairScorer | None = None,
                 count_tokens: CountTokens | None = None, today: Callable[[], date] = date.today,
                 crosswalk_state: Callable[[], object] | None = None, vectors: VectorCache | None = None) -> None:
        """``crosswalk_state`` changes whenever ``crosswalk`` would return other rows; without it they are read again every 30 s."""
        self._client, self._settings = client, settings
        self._flags, self._limits = settings.flags.retrieval, settings.retrieval
        self._crosswalk, self._today = crosswalk, today
        self._crosswalk_state = crosswalk_state or (lambda: time.monotonic() // _TTL_S)
        self._embedder, self._reranker, self._count_tokens = embedder, reranker, count_tokens
        self._vectors = vectors or VectorCache(None, settings)
        self._citer = Citer(settings)
        self._config_hash = config_hash(settings)
        self._code = code_state()  # now, because the files may change while the program runs
        self._spec = reranker_spec(settings)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="retrieval")
        self._vector_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vectors")  # 10 ms of work must not wait behind seconds of reranking
        self._lock = asyncio.Lock()
        self._index: _Index | None = None
        self._ledger: StageLedger | None = None
        self._mapping: tuple[CrosswalkIndex, object] | None = None

    async def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._vector_pool.shutdown(wait=True)
        if self._index is not None:
            self._index.store.close()

    async def epoch(self) -> str:
        """Names all that a result depends on, except the question: the code, the settings, the index, the corpus, the crosswalk and the day. Ask for it before the
        search. What is searched may then be newer than the epoch, but never older, and no old result is found under a new epoch."""
        index = await self._live_index()
        records = await asyncio.to_thread(self._records)  # not in the pool of the models: a stored answer must not wait for a search
        return digest(self._code, self._config_hash, index.collection, index.state, *records, self._today())

    def _records(self) -> tuple[object, ...]:
        registry = self._settings.paths.state_dir / "documents.sqlite3"  # publishers, links and dates in the citations
        found = registry.stat() if registry.exists() else None
        if self._ledger is None:
            self._ledger = stage_ledger(self._settings, wait_s=_LEDGER_WAIT_S)
        return self._ledger.state(), found and (found.st_mtime_ns, found.st_size), self._crosswalk_state()

    async def embed_queries(self, texts: Sequence[str]) -> list[np.ndarray]:
        """For the planner too, which compares questions with examples: the same model and cache as the search."""
        async def compute(unknown: list[str]) -> list[np.ndarray]:
            await self._load_embedder()
            assert self._embedder is not None
            embed = self._embedder.embed_query  # one by one: together, the vector of a text would depend a little on the others
            return await asyncio.get_running_loop().run_in_executor(self._vector_pool, lambda: [embed(text) for text in unknown])
        return await self._vectors.get(texts, compute)

    async def retrieve(self, plan: QueryPlan) -> RetrievalResult:
        timings: dict[str, float] = {}
        warnings: list[str] = list(plan.warnings)

        @contextmanager
        def timed(name: str) -> Iterator[Any]:
            started = time.perf_counter()
            with stage(f"retrieve.{name}") as span:
                yield span
            timings[name] = round((time.perf_counter() - started) * 1000, 2)

        started = time.perf_counter()
        with stage("retrieve", query_hash=plan.raw_hash, config_hash=self._config_hash) as span:
            if plan.route in ("clarify", "refuse"):
                span.set_attribute("route", plan.route)
                return RetrievalResult([], [], Gate("LOW", (plan.reason or "Nothing was searched.",), None), {"total": 0.0}, self._config_hash,
                                       "", False, tuple(warnings), route=plan.route)
            with timed("index"):
                index = await self._live_index()
            if plan.route == "fast":
                with timed("fast"):
                    fast: Fast | None = await self._run(self._fast, plan, index.store)
                if fast is not None:
                    span.set_attribute("route", "fast")
                    with timed("cite"):
                        cited: Cited = await self._run(self._citer.cite, fast.evidence, plan.text, fast.answer, fast.proofs)
                    timings["total"] = round((time.perf_counter() - started) * 1000, 2)
                    logger.info("answered %s from the records: %s in %.0f ms", plan.raw_hash[:12], fast.gate.tier, timings["total"])
                    return RetrievalResult([], cited.evidence, doubt(fast.gate, plan.doubts), timings, self._config_hash, index.corpus_version, False,
                                           (*warnings, *cited.warnings), route="fast", answer=cited.answer, citations=cited.citations, partial=cited.partial)
            span.set_attribute("route", "search")
            with timed("models"):
                await self._load_models()
            lists, fused, searched = await self._search(plan, index, timed)
            if plan.search_filters and not any(found for name, found in lists.items() if name != "statutes"):
                warnings.append("No judgment matches the court or the years named in the question; only the law itself is shown.")
            with timed("load"):
                chunks = await self._run(index.store.get_chunks, [c.chunk_id for c in fused])
            if missing := len(fused) - len(chunks):
                warnings.append(f"{missing} result{'s' if missing > 1 else ''} left out: the index and the chunk store are "
                                "out of step.")
                logger.warning("%d of %d results have no row in the %s chunk store", missing, len(fused), index.corpus_version)
            fused = [c for c in fused if c.chunk_id in chunks]

            dense, bm25 = lists.get("dense", []), lists.get("bm25", [])
            skip = self._flags.rerank == "policy" and can_skip(dense, bm25, margin=self._limits.skip_margin) and (
                plan.intent == "case_law" or provision_of(dense[0].anchor) is not None)  # a judgment alone is not the law
            candidates = fused
            if self._flags.rerank != "never" and fused:
                pool = fused[:self._limits.skip_check] if skip else fused
                with timed("rerank") as inner:
                    inner.set_attribute("candidates", len(pool))
                    candidates = await self._rerank(plan.text, pool, [chunks[c.chunk_id].embed_text for c in pool])
            with timed("cited_law"):
                law = LawSignals(searched, await self._run(self._cited, candidates, chunks))
            with timed("expand"):
                collected: Collected = await self._run(self._expand, candidates, index.store, plan, law)
                evidence = collected.evidence
            with timed("trim"):
                if self._flags.trim:
                    kept = await self._run(self._trim, evidence, plan)
                    if len(kept) < len(evidence):
                        shown = {(e.anchor, e.doc_id) for e in kept}
                        left_out = dict.fromkeys(cite(e.anchor) if e.anchor.startswith("act:") else e.title or e.doc_id for e in evidence if (e.anchor, e.doc_id) not in shown)
                        warnings.append(f"Left out, because the size limit was reached: {'; '.join(left_out)}.")
                    evidence = kept
            with timed("gate"):
                doubts = [*plan.doubts, *(mapping_doubts(plan.cited, self._crosswalk_index()) if plan.intent == "crosswalk" else ())]
                gate = doubt(assess(evidence, plan.cited, spec=self._spec, as_of=plan.filters.as_of,
                                    absent=collected.absent, unknown_act=plan.unknown_act), doubts)
            with timed("cite"):
                cited = await self._run(self._citer.cite, evidence, plan.text)
            span.set_attribute("tier", gate.tier)
            span.set_attribute("evidence", len(evidence))
        timings["total"] = round((time.perf_counter() - started) * 1000, 2)
        logger.info("retrieved %d for %s: %s in %.0f ms", len(evidence), plan.raw_hash[:12], gate.tier, timings["total"])
        return RetrievalResult(candidates=candidates[:self._limits.rerank_top], evidence=cited.evidence, gate=gate, timings_ms=timings,
                               config_hash=self._config_hash, corpus_version=index.corpus_version,
                               reranked=self._flags.rerank != "never" and not skip and bool(fused),
                               warnings=(*warnings, *cited.warnings), lists=lists, citations=cited.citations, partial=bool(missing) or cited.partial)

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
            if current is not None and time.monotonic() - current.checked_at < _TTL_S:
                return current
            alias = self._settings.index.alias
            aliases = (await self._ask(self._client.get_aliases())).aliases
            collection = next((a.collection_name for a in aliases if a.alias_name == alias), None)
            if collection is None:
                raise RetrievalUnavailable("There is no published index yet (run bharat_law.ingest.index).")
            info = await self._ask(self._client.get_collection(collection))
            if current is not None and current.collection == collection:
                self._index = replace(current, state=index_state(info), checked_at=time.monotonic())
                return self._index
            metadata = info.config.metadata or {}
            if f"{metadata.get('embedder')}@{metadata.get('embedder_revision')}" != embedder_id(self._settings):
                raise RetrievalUnavailable(f"{collection} was built with another embedding model than the configured one.")
            version = collection.removeprefix(f"{alias}_")
            try:
                store = parent_store(self._settings, version, read_only=True)
            except FileNotFoundError as exc:
                raise RetrievalUnavailable(f"The chunk store {version} for {collection} is missing.") from exc
            # an older store stays open: searches that started before the switch still read from it
            self._index = _Index(collection, index_state(info), version, store, time.monotonic())
            return self._index

    async def _load(self, name: str, make: Callable[[], Any]) -> Any:
        """The first search may have to download a model; whatever goes wrong there is an outage, not a bug in the request."""
        try:
            return await self._run(make)
        except Exception as exc:
            logger.exception("loading the %s failed", name)
            raise RetrievalUnavailable(f"The {name} could not be loaded ({type(exc).__name__}).") from exc

    async def _load_embedder(self) -> None:
        async with self._lock:
            if self._embedder is None:
                from bharat_law.ingest.embedder import make_embedder

                self._embedder = await self._load("embedding model", lambda: make_embedder(self._settings, threads=self._limits.threads))

    async def _load_models(self) -> None:
        if self._flags.mode != "bm25":
            await self._load_embedder()
        async with self._lock:
            if self._reranker is None and self._flags.rerank != "never":
                self._reranker = await self._load("reranker", lambda: make_reranker(self._settings))
            if self._count_tokens is None and self._flags.trim:
                from bharat_law.ingest.embedder import token_counter

                self._count_tokens = await self._load("tokenizer", lambda: token_counter(self._settings))

    async def _search(self, plan: QueryPlan, index: _Index, timed: Callable[[str], Any],
                      ) -> tuple[dict[str, list[Candidate]], list[Candidate], tuple[tuple[str, ...], ...]]:
        """The separate lists (when there are any), the fused and de-duplicated top, and per search its sections of Acts."""
        searcher = Searcher(self._client, index.collection, self._settings)
        mode = self._flags.mode
        # what is searched: a label for the lists, the words for BM25 and the vector; the question itself comes first
        wordings: list[tuple[str, str | None, Any]] = [("", plan.text, None), *((f":{n}", v, None) for n, v in enumerate(plan.variants, 2))]
        if mode != "bm25":
            assert self._embedder is not None
            with timed("embed"):
                vectors = await self.embed_queries([text or "" for _, text, _ in wordings])
                wordings = [(label, text, vector) for (label, text, _), vector in zip(wordings, vectors, strict=True)]
                if plan.passage:  # it stands for a document, so it is embedded like one; its words are invented, so no BM25
                    wordings.append((":passage", None, (await self._run(self._embedder.embed_documents, [plan.passage]))[0]))

        async def one_wording(wording: tuple[str, str | None, Any], filters: SearchFilters,
                              found: dict[str, list[Candidate]]) -> list[Candidate]:
            """One fused list; the separate ones go into ``found``. Only the question itself in the main search is timed."""
            label, text, vector = wording
            clock = timed if found is lists and not label else lambda _name: nullcontext()
            if mode == "hybrid" and text is not None and self._flags.fusion_location == "server":
                with clock("hybrid"):
                    hits = await self._ask(searcher.server_hybrid(vector, text, filters))
                found["hybrid" + label] = hits
                return hits

            async def one(name: str) -> list[Candidate]:
                with clock(name):
                    return await self._ask(searcher.dense(vector, filters) if name == "dense" else searcher.bm25(text or "", filters))
            names = ["dense"] if text is None else ["dense", "bm25"] if mode == "hybrid" else [mode]
            own = dict(zip(names, await asyncio.gather(*(one(name) for name in names)), strict=True))
            found.update({name + label: hits for name, hits in own.items()})
            if len(own) == 2 and self._flags.fusion == "weighted":
                return weighted(own["dense"], own["bm25"], dense_weight=self._limits.dense_weight)
            return rrf(list(own.values()), k=self._limits.rrf_k)

        async def fused(filters: SearchFilters, found: dict[str, list[Candidate]]) -> list[Candidate]:
            results = await asyncio.gather(*(one_wording(w, filters, found) for w in wordings))
            return results[0] if len(results) == 1 else rrf(list(results), k=self._limits.rrf_k)

        async def among_acts(filters: SearchFilters) -> None:
            with timed("statutes"):
                await fused(filters, in_acts)

        lists: dict[str, list[Candidate]] = {}
        in_acts: dict[str, list[Candidate]] = {}
        main = plan.search_filters or plan.filters
        acts = _acts_only(plan.filters) if self._flags.statute_places and self._limits.statute_candidates else None
        if acts is None:
            everything = await fused(main, lists)
            in_acts = lists
        else:
            everything, _ = await asyncio.gather(fused(main, lists), among_acts(acts))
        with timed("fuse"):
            searched = tuple(s for hits in in_acts.values() if (s := sections_of(hits)))
            statutes = _best_of_sections(list(in_acts.values()), k=self._limits.rrf_k) if acts else []
            if acts:
                lists["statutes"] = statutes
            return lists, _with_places(everything, statutes, places=self._limits.statute_candidates,
                                       limit=self._limits.candidates), searched

    async def _rerank(self, query: str, pool: list[Candidate], texts: list[str]) -> list[Candidate]:
        assert self._reranker is not None
        scores = await self._run(self._reranker.score, query, texts)
        scored = [replace(c, score=s, stage="reranked") for c, s in zip(pool, scores, strict=True)]
        return sorted(scored, key=lambda c: -c.score)

    def _cited(self, candidates: list[Candidate], chunks: Mapping[str, Chunk]) -> dict[str, CitedLaw]:
        """The sections that the relevant judgments and reports among the candidates name."""
        if not self._flags.cited_law:
            return {}
        found = [c for c in candidates if not c.anchor.startswith("act:")]
        relevant = found[:self._limits.rerank_top] if self._flags.rerank == "never" else [c for c in found if c.score >= self._spec.medium]
        return cited_law([(c, chunks[c.chunk_id].text) for c in relevant], self._crosswalk_index())

    def _expand(self, candidates: list[Candidate], store: ParentStore, plan: QueryPlan, law: LawSignals) -> Collected:
        scored = self._flags.rerank != "never"
        places = 1 if plan.intent == "case_law" else self._limits.statute_evidence
        collected = build_evidence(candidates, store, self._crosswalk_index(), plan.filters, self._limits, cited=plan.cited,
                                  today=self._today(), min_score=self._spec.medium if scored else 0.0,
                                  small_to_big=self._flags.small_to_big, expand=self._flags.expansion,
                                  exact=self._flags.exact, statute_places=places if self._flags.statute_places else 0,
                                  law=law, law_first=plan.intent != "case_law")
        if scored:
            return collected
        return replace(collected, evidence=[replace(e, score=None) for e in collected.evidence])  # fused is not relevant

    def _fast(self, plan: QueryPlan, store: ParentStore) -> Fast | None:
        return fast_answer(plan, store, self._crosswalk_index(), self._limits, spec=self._spec, today=self._today())

    def _crosswalk_index(self) -> CrosswalkIndex:
        state, mapping = self._crosswalk_state(), self._mapping  # the state first: the rows may be newer than it, never older
        if mapping is None or mapping[1] != state:
            mapping = self._mapping = CrosswalkIndex(self._crosswalk()), state
        return mapping[0]

    def _trim(self, evidence: list[Evidence], plan: QueryPlan) -> list[Evidence]:
        assert self._count_tokens is not None
        return trim(evidence, plan.text, self._count_tokens, budget=self._limits.context_tokens, named={p for a in plan.cited if (p := provision_of(a))})
