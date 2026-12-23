# Phase 6: Caching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Answer a question that was asked before, in the same or in equivalent words, without searching again, and never with the answer to another question.

**Architecture:** `CachedSearch` stands between the API and the pipeline: plan, retrieval lookup, semantic lookup, and only then
`Retriever.retrieve`. Every key contains an *epoch*: a hash of the code, the configuration, the state of the corpus and the crosswalk, and the day.
Whatever changes one of them makes the old entries unreachable. Redis holds everything; without Redis the system works as before, only slower.

**Tech Stack:** `redis.asyncio` and the vector index of Redis 8 (`FT.CREATE`, `FT.SEARCH`), both already installed. pydantic `TypeAdapter` for the stored
results. No new dependency.

**Spec:** [revamp design](../specs/2026-12-21-rag-learning-revamp-design.md) §5.9, §5.13, §5.14; [roadmap](2026-12-21-revamp-roadmap.md), Phase 6.

**Branch:** `phase-6`, on top of `phase-5`. Execution: native, with an independent review at the end.

## Global Constraints

- Rules R1 to R13 of `AGENTS.md`. Most relevant: R2 (a status is true for a day), R5 (nothing derived from a question reaches a disk or a log),
  R6 (an outage is visible: metric and log line), R9 (Redis only behind `cache/`).
- Cache hit p95 ≤ 60 ms. Hit latency and hit rate are metrics: `bl_cache_requests_total{layer,result}`.
- Semantic hits need similarity ≥ 0.95 **and** identical entities. Similarity alone is never enough.
- Keys are SHA-256 hashes. TTL of results is 24 h.
- Each layer has its flag in `flags.cache`.
- Unit tests need no Redis; tests against the compose stack are marked `infra`.

## Decisions made while planning (ADR-0013)

1. **Similarity does not tell legal questions apart, so the guard also compares the wording.** Measured with our model: "can a son claim maintenance from
   his father" and "can a father claim maintenance from his son" score 0.991, above almost every real paraphrase; "admissible" and "not admissible" 0.967. These
   questions name no section, so the entity guard of the spec passes them. The guard adds: the same text, after an opening phrase ("what is",
   "please") and an article right after it are gone. `flags.cache.semantic_guard = "entities"` gives the guard of the spec, for Phase 11. (Changed after the reviews:
   the first version also dropped plural endings, "is", "do" and signs, the second all articles, the third openings such as "explain" and "give me", and all of them gave wrong answers.)
2. **`corpus_version` does not change when documents are added,** so it cannot be the only thing in the key. The epoch reads the ledger (chunk and
   upsert rows), the state of the record files and the collection behind the alias. The code is part of it too: a corrected rule must not be hidden by an old answer.
3. **The data may be newer than the epoch in the key, never older.** The epoch is read first. A result computed while the corpus changes is stored under the old
   epoch, which nobody asks for again.
4. **No lookup before planning** (changed while building). The first design kept question → plan. It would have saved 2 ms and put the user's words into Redis for a day.
   The key that the spec describes for exact hits (normalised question, entities, date, versions) is the plan key. The flag `exact` waits for the written answers of Phase 7.
   A semantic entry points to a stored result (30 kB compressed), so it is small itself.
5. **The vector index is in Redis,** not in the process: it survives a restart of the API, and Redis removes expired entries itself. The guard is a
   TAG filter, applied before the nearest neighbour is looked for. FLAT, because there are thousands of entries, not millions.
6. **Caches are off if Redis writes to disk** (`save` or `appendonly`): R5 is checked, not assumed. (Changed after the review: on every new connection, not once.)
7. **Not stored:** questions that were asked back or refused, and results of a run in which something was missing (an extra wording that failed, a chunk
   out of step, an unreadable source file).

## Review Focus

- A question about the same words with another meaning ("husband kills wife"): never a hit.
- An admin verifies a crosswalk row, or the index gets new documents: the next question sees it.
- Redis dies in the middle of a request, hangs, or comes back empty (no vector index): the answer still comes, without a long wait.
- A follow-up in a session: never answered from the entry of a question that only looks the same.
- A hit after midnight, when "in force" may have changed.

---

### Task 1: Settings, keys and the epoch

**Files:** Create `cache/keys.py`; modify `core/{config,flags,clients,metrics}.py`, `ingest/ledger.py`, `legal/crosswalk.py`, `retrieval/orchestrator.py`;
tests `tests/unit/cache/test_keys.py`, `tests/unit/ingest/test_ledger.py`, `tests/unit/retrieval/test_orchestrator.py`.

**Produces:**
- `CacheSettings(ttl_s=86400, vector_ttl_s=604800, pause_s=10.0)` as `Settings.cache`; `RedisSettings.timeout_s = 0.5`; `CacheFlags.semantic_guard: Literal["entities", "wording"] = "wording"`.
- `digest(*parts) -> str`; `code_state() -> str`; `wording(text) -> str`; `plan_key(epoch, plan)`; `guard_key(epoch, plan, mode)`.
- `StageLedger.state() -> str` (a counter of the changes of chunk and upsert rows; counting the rows took 35 ms); `CrosswalkStore.state() -> str`.
- `Retriever(..., crosswalk_state=...)`, `Retriever.epoch() -> str`.

- [x] Tests: every field of `QueryPlan`, `Entities` and `Dates` is in the plan key or in the list of exceptions; "u/s 302 I.P.C." and "section 302 IPC" share a plan key; 302/304,
  IPC/BNS, another `as_of`, another court do not; `wording` on the labelled pairs; the epoch changes with the day, the ledger, the crosswalk, the configuration; the retriever
  re-reads the crosswalk when its state changes.

### Task 2: Redis store

**Files:** Create `cache/store.py`; tests `tests/unit/cache/test_store.py` with a fake client.

**Produces:** `RedisStore(client, *, pause_s, clock)` with `get(key)`, `set(key, value, ttl_s=)`, `call(work)`; `CacheUnavailable`; `look(layer, lookup) -> T | None` (span, metric).

- [x] Tests: an outage raises `CacheUnavailable` once, then for `pause_s` without touching the client; Redis with persistence is refused, also when it takes the place of another one (the check is in
  `core/clients.py`); recovery; the error text has no key or value; `look` counts hit, miss, error, and `keep` counts what could not be stored.

### Task 3: Embedding cache

**Files:** Create `cache/embedding.py`; modify `ingest/embedder.py` (its own LRU goes), `retrieval/orchestrator.py`; tests `test_embedding.py`, `test_embedder.py`.

**Produces:** `VectorCache(store, settings)` with `async get(text, compute) -> np.ndarray`: process memory, then Redis, then `compute`. `Retriever(..., vectors=None)`.

- [x] Tests: second call computes nothing; a new process finds the vector in Redis; another model has other keys; a damaged value is computed again; flag off computes every time; the model is not loaded when all vectors are cached.

### Task 4: Stored results and the retrieval layer

**Files:** Create `cache/results.py`, `cache/search.py`; modify `query/plan.py` (`Planner.widen`), `query/types.py` and `retrieval/types.py` (`partial`), `benchmarks/smoke.py`; tests `test_results.py`, `test_search.py`, `test_plan.py`.

**Produces:** `ResultStore(store, ttl_s)` with `get(key) -> Stored | None`, `put(key, result)`; `Planner.widen(plan) -> QueryPlan` (multi-query and HyDE, after the lookups);
`CachedSearch(planner, retriever, settings, results=, similar=)` with `async find(question, *, filters, session, fresh) -> Found(plan, result, hit)`; `Hit(layer, age_s, similarity)`.

- [x] Tests: a stored result equals the computed one; each layer alone (flags); nothing partial, asked back or refused is stored; a follow-up is looked up as the complete question; a hit is remembered in the session; `fresh` searches and replaces; no `epoch` (Qdrant down) → the outage is reported once, "section 302" is still asked back.

### Task 5: Semantic layer

**Files:** Create `cache/semantic.py`; modify `cache/search.py`; tests `test_semantic.py` (fake), `tests/integration/test_cache_infra.py`.

**Produces:** `SemanticIndex(store, settings)` with `find(guard, vector) -> Near | None`, `add(guard, vector, result_key)`.

- [x] Tests: below the threshold no hit; the same vector under another guard no hit; index created on first use and again after Redis lost it; only searched questions; real Redis: expiry, guard, restart with an empty server.

### Task 6: API, metrics, infrastructure

**Files:** Modify `api/{app,deps}.py`, `api/routers/search.py`, `api/schemas/search.py`, `infra/docker-compose.yml` (`maxmemory 256mb`, `allkeys-lru`); tests `test_search_api.py`, `test_privacy.py`, `test_compose.py`.

**Produces:** request field `fresh: bool = false`; response field `cache: {layer, age_s, similarity} | null`.

### Task 7: Benchmark, review, documentation

**Files:** Create `benchmarks/cache.py`, `benchmarks/cache_pairs.yaml`, `docs/learn/caching.md`, `docs/decisions/0013-caching.md`, `docs/audits/2026-12-23-phase-6.md`; modify the reference docs, `AGENTS.md` §5, `memory/`.

- [x] `python -I -m bharat_law.benchmarks.cache`: hit latency per layer (p95 ≤ 60 ms), false hits on the labelled pairs for both guards, and answers with the cache equal to answers without it.
- [x] Independent review of the branch; each finding checked, fixed with a test.
