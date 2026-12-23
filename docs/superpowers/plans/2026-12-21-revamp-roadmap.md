# Bharat Law Revamp — Roadmap (all phases)

> **For agentic workers:** this is the phase-level roadmap. Each phase gets its own detailed, test-first plan,
> `docs/superpowers/plans/YYYY-MM-DD-phase-N-<name>.md`, written **at the start of that phase** from this roadmap,
> the spec, and the code as it then exists. Execute a detailed phase plan with
> superpowers:subagent-driven-development or superpowers:executing-plans. Phase 0 is already detailed:
> [2026-12-21-phase-0-foundations.md](2026-12-21-phase-0-foundations.md).

**Goal:** rebuild Bharat Law into a library-based, production-style Indian legal research assistant. It
combines hybrid search, HNSW with quantization at 1–3M chunks, pre-filtering, hierarchical chunking, query
understanding, multi-layer caching, streaming, guardrails and full observability. It ends with a golden-set
evaluation, ablations and a final report.

**Architecture:** one Python package, `src/bharat_law`, served by FastAPI. Qdrant holds dense and BM25 sparse
vectors, Redis the caches, and SQLite the legal catalog, parent/chunk store and ledgers. Gemini (free tier)
generates answers. OpenTelemetry sends traces to Jaeger, and Prometheus feeds Grafana. The Next.js app is in
`frontend-next/`. Every technique sits behind a feature flag so the final ablation can measure it.

**Tech stack:**

- Backend: Python 3.12, FastAPI, pydantic-settings, qdrant-client, redis-py (asyncio), google-genai.
- Models and search: ONNX Runtime (embedder + cross-encoder), FAISS (benchmarks only).
- Observability and load: OpenTelemetry, prometheus-client, Locust.
- Frontend: Next.js (current stable at Phase 8).
- Infra: Docker Compose.

**Spec:** [docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md](../specs/2026-12-21-rag-learning-revamp-design.md)

## Global Constraints

- Python `>=3.12`. Package `bharat_law` in a `src/` layout.
- Qdrant `>= v1.15.3`, needed for server-side BM25 sparse vectors with the IDF modifier.
- Laptop-only: i7-1165G7, 32 GB RAM, no NVIDIA GPU. No hosted deployment; Pinecone and Render are retired.
- Gemini `gemini-2.5-flash` on the **free tier**:
  - pinned model IDs, with the judge pinned separately;
  - every call goes through the rate-limited client;
  - load tests use the stub LLM.
- No raw user query text, or anything derived from it, is written to disk, logs or traces without opt-in.
  Redis runs with persistence disabled.
- Every technique has a config flag, and the effective config hash is recorded on every trace and eval run.
- Citations and eval labels use **anchors**, not chunk IDs:
  - `act:{CODE}:s{section}` (e.g. `act:BNS:s103(1)`);
  - `sc:{case_id}:p{para}`;
  - `hc:{court}:{case_id}:p{para}`;
  - `doc:{doc_id}:p{page}`.
- Source precedence: Gazette > India Code > explanatory (MHA/PIB/Law Commission/training material) >
  judgments. Judgments and explanatory text never answer "what does the section say" or "is it in force".
- Temporal model: full dated versions for the criminal transition (T0) only. T1 Acts are consolidated text as
  of their retrieval date, and "in force on date X" questions about them are refused.
- Semantic cache hits require identical extracted entities (act, section, as_of, intent). Similarity alone is
  never enough.
- ANN production config: the cheapest configuration with ANN recall@10 ≥ 0.95 vs exact search.
- Corpus cap: ≤ 3M chunks in total.
- Latency targets (p95 on this laptop):
  - fast path ≤ 50 ms;
  - cache hit ≤ 60 ms;
  - retrieval ≤ 250 ms;
  - time to first token ≤ 1.5 s;
  - full answer ≤ 6 s.
- The golden set is built only in Phase 10, and nothing is tuned on its frozen test split.
- Each phase ends with: tests green, `docs/learn/<topic>.md`, a changelog entry, an audit note, and an updated
  `memory/CURRENT_STATE.md`.

## Review Focus (whole project)

- A section number that differs by one digit ("302 IPC" vs "304 IPC") must never share a cached answer or a
  fast-path result. This is owned by Phase 5 (entity extraction) and Phase 6 (semantic-cache guard).
- A question about a repealed IPC/CrPC/IEA section asked "as of today" must say it was replaced and name the
  successor. It must not present the old text as current (Phases 5 and 7).
- If Qdrant or Redis is down, the API still starts and answers what it can (the legal catalog fast path), and
  `/health` reports the outage (Phases 0, 4, 6).
- When the Gemini free-tier quota is exhausted mid-answer, the stream ends with an explicit, user-visible
  error event, never a hang or a silently truncated answer (Phase 7).
- Filtered search never returns a point outside the filter, including at low selectivity where HNSW may fall
  back to brute force (Phases 3 and 4).

## Cross-phase contracts (names later phases rely on)

| Name | Defined in | Shape |
| --- | --- | --- |
| `Settings`, `Flags`, `get_settings()`, `config_hash()` | Phase 0 `core/config.py`, `core/flags.py` | pydantic-settings; env prefix `BL_`, nested delimiter `__` |
| `stage(name, **attrs)` | Phase 0 `core/tracing.py` | context manager: OTel span + `bl_stage_seconds{stage}` histogram |
| `Clients`, `open_clients()`, `check_health()` | Phase 0 `core/clients.py` | pooled `AsyncQdrantClient` + `redis.asyncio.Redis` |
| `LLM`, `LLMRequest`, `LLMResult`, `make_llm(settings, purpose)` | Phase 0 `generation/llm.py` | Gemini or stub; disk cache only for `purpose="batch"` |
| `SourceItem`, `SourceAdapter`, `DocumentRecord`, `DocumentRegistry` | Phase 1 `sources/base.py`, `ingest/documents.py` | Adapter: `discover(ctx) -> Iterable[SourceItem \| Unavailable]`, `fetch(ctx, item) -> RawFile`, `records(item, raw, retrieved_at) -> list[DocumentRecord]`. `DocumentRecord(doc_id, tier, authority, doc_type, domain, title, source_url, publisher, licence, retrieved_at, sha256, raw_path, raw_member, dates…, court, case_id, citation, cited_sections, text_path, extraction_status, page_count, extra)`; `DocumentRegistry.iter(tier=, status=)` feeds Phase 2 chunking (text at `normalized_dir / text_path`, pages split by `\f`) |
| `Parent`, `Chunk`, `ParentStore` | Phase 2 `ingest/models.py`, `ingest/parent_store.py` | `Chunk(chunk_id, parent_id, doc_id, anchor, kind, seq, header, text, token_count, chunker, corpus_version, payload)`, with `embed_text` and `text_hash` derived; `ParentStore.get_parents(ids)`, `chunks_for(doc_id)`, `by_anchor(anchor)` |
| `Embedder` | Phase 2 `ingest/embedder.py` | `embed_documents(texts) -> np.ndarray`, `embed_query(text) -> np.ndarray` |
| `Indexer` | Phase 2 `ingest/index.py` | `build(tier=, limit=)`, `verify()`, `swap_alias()`, `upsert_incremental(doc_ids)`; the corpus version comes from `Settings.index` |
| `bm25_document`, `DENSE`, `BM25` | Phase 2 `retrieval/qdrant_store.py` | The only way to build a sparse query or document; vector names in the collection |
| `Candidate`, `RetrievalResult` | Phase 4 `retrieval/types.py` | `Candidate(chunk_id, parent_id, anchor, score, stage, payload)` |
| `QueryPlan`, `Entities`, `Intent` | Phase 5 `query/types.py` | `QueryPlan(raw_hash, normalized, entities, intent, transforms, filters, as_of)` |
| `CachedSearch`, `Found`, `Hit`, `plan_key` | Phase 6 `cache/search.py`, `cache/keys.py` | `find(question, *, filters=, session=, fresh=) -> Found(plan, result, hit)`; every reader of results goes through it. `plan_key(epoch, plan)` is also the base of the key for answers |
| `AnswerEvent` | Phase 7 `generation/stream.py` | SSE events `meta`, `token`, `final`, `error` |

---

## Phase 0: Foundations (detailed plan written)

**Plan:** [2026-12-21-phase-0-foundations.md](2026-12-21-phase-0-foundations.md)

**Delivers:**

- the `src/bharat_law` package;
- legacy code moved to `legacy/`;
- settings and feature flags;
- logging, tracing and metrics;
- the Docker Compose stack (Qdrant, Redis, Jaeger, Prometheus, Grafana);
- pooled clients;
- the rate-limited, cached `google-genai` client and stub LLM;
- the ported legal layer;
- a rebuilt crosswalk seed;
- the API skeleton with ported legal, auth and matters routes;
- ADRs 0002–0004.

**Learn note:** `docs/learn/observability.md`

**Exit:** `docker compose up` works, a request trace is visible in Jaeger, `bl_stage_seconds` is visible in
Prometheus, and all tests are green.

## Phase 1: Data acquisition and normalisation (detailed plan written)

**Plan:** [2026-12-21-phase-1-data-acquisition.md](2026-12-21-phase-1-data-acquisition.md)

**Depends on:** Phase 0.

**Tasks:**

1. **Source framework:**
   - `sources/base.py` — `SourceAdapter` protocol (`discover() -> list[SourceItem]`, `fetch(item) -> RawFile`),
     polite HTTP with cache, retries and an identifying User-Agent;
   - `ingest/documents.py` — `DocumentRecord` + SQLite `DocumentStore`;
   - `data/raw/` stays immutable.
   - Port the source registry and change watch from `legacy/ingestion/`.
2. **Normalisation:**
   - `ingest/normalize.py`: PDF → text (pdfplumber, Tesseract fallback flagged in `extraction_status`) and
     HTML → text;
   - header/footer stripping;
   - page map for anchors;
   - normalised text stored in `data/normalized/`.
3. **T0 adapter:**
   - the six criminal Acts (India Code + Gazette PDFs);
   - a curated manifest of Gazette notifications from 2023 (`sources/manifests/t0_gazette.yaml`).
   - Feeds `legal/catalog_builder`.
4. **T1 adapter:** India Code central Acts plus the Constitution. Crawl Act handles politely and resume from the
   ledger. `domain` is assigned from the India Code ministry/subject metadata plus a keyword map.
5. **T2 adapter:** Law Commission reports, Standing Committee reports on the three Bills, MHA handbooks, PIB.
   All marked `authority="explanatory"`.
6. **T3 adapter:** the AWS SC dataset, read without credentials.
   - Parquet metadata gives court, date, bench, parties and citation.
   - Download English judgment text/PDFs in resumable batches.
   - Check the bucket layout against the dataset README at the start of the phase.
7. **T4 adapter:** HC subset (built and dry-run only; the run happens in Phase 3).
8. **Citation extraction:**
   - `ingest/citations.py`, `extract_cited_sections(text) -> list[str]` returning anchors such as
     `act:IPC:s302`, `u/s 302 IPC`, `Section 103(1) of BNS`, `S. 65-B Evidence Act`;
   - also case citations (AIR / SCC / INSC).
9. **Dataset cards** in `docs/data/t0.md` … `t4.md`: source, licence (CC-BY-4.0 attribution for T3/T4), counts,
   date range, gaps.

**Learn note:** `docs/learn/data-and-provenance.md`

**Exit:** T0–T3 are downloaded and normalised; counts are in the dataset cards; every `DocumentRecord` has
provenance; and the citation extractor reaches ≥ 0.95 precision on a 50-sentence fixture.

## Phase 2: Chunking and indexing

**Depends on:** Phase 1.

**Tasks:**

1. **`ingest/models.py` + `ingest/parent_store.py`:** `Parent`/`Chunk` types and the SQLite store
   (`parents`, `chunks`, indexed by `anchor` and `doc_id`).
2. **Statute chunker** (`ingest/chunking/statute.py`):
   - hierarchical: parent = section; children = sub-section / proviso / explanation / illustration;
   - anchors like `act:BNS:s103(1)`;
   - reuse `legal/provisions.parse_sections`;
   - `chunking.statute=baseline` reproduces the old one-chunk-per-section behaviour.
3. **Judgment chunker** (`ingest/chunking/judgment.py`):
   - parent = structural block or ~1,500 tokens;
   - children = paragraph-aligned rolling windows of ~300 tokens with ~20% overlap;
   - headnote/held children;
   - `sentence_window` and `baseline` (400/50) variants.
4. **Contextual header:** `embed_text = "{Act} › {Chapter} › {Section heading}\n{text}"`, or
   `"{Case} › {Court} › {Year}"` for judgments.
5. **Embedder** (`ingest/embedder.py`):
   - ONNX int8 export of `bge-small-en-v1.5`, loaded via ONNX Runtime;
   - batch + multiprocess document embedding;
   - query embedding with LRU;
   - model name/version stored on the collection.
   - At phase start, check whether FastEmbed already ships a suitable quantized ONNX model.
6. **Qdrant schema** (`retrieval/qdrant_store.py`):
   - collection `chunks_v{N}` with named vector `dense` (cosine) and sparse `bm25` (IDF modifier);
   - payload indexes on `tier`, `authority`, `doc_type`, `domain`, `act_code`, `court`, `year`,
     `effective_from`, `effective_to`, `cited_sections`.
7. **BM25 sparse encoding** with legal normalisation (`ingest/legal_text.py`: `u/s|s.|sec.` → `section`, Act
   aliases, keeping `302`, `65B`, `103(2)`). Acceptance test: query "Section 302 IPC" ranks `act:IPC:s302`
   first on the T0 index, comparing server-side and client-side encoding and recording which passes.
8. **Indexer** (`ingest/indexer.py`):
   - bulk build with HNSW construction deferred during upload, then re-enabled;
   - parallel batched upserts;
   - verification (counts, sample queries);
   - alias swap `chunks → chunks_v{N}`;
   - incremental upserts;
   - throughput, build-time and peak-memory metrics;
   - ledger rows per stage.
9. **Index T0–T2, then T3.** Record vectors per second and total time in the dataset cards.

**Learn notes:** `docs/learn/chunking.md`, `docs/learn/embeddings-and-indexing.md`

**Exit:** T0–T3 indexed behind alias `chunks`; the "302 IPC" acceptance test passes; build metrics recorded.

## Phase 3: ANN and quantization study (+ T4)

**Depends on:** Phase 2.

**Tasks:**

1. **Query sample and ground truth** (`benchmarks/ann/sample.py`): 500 queries (smoke-style questions plus
   held-out chunk sentences). Exact top-10 comes from a FAISS `IndexFlatIP` over the same vectors.
2. **Qdrant sweeps** (`benchmarks/ann/qdrant_sweep.py`): `m` ∈ {8, 16, 32}, `ef_construct` ∈ {64, 128, 256},
   `hnsw_ef` ∈ {32, 64, 128, 256}. Each run records recall@10, p50/p95, QPS, RAM, disk and build time.
3. **Quantization** (`benchmarks/ann/quantization.py`): none / scalar int8 / binary with oversampling
   ∈ {1, 2, 4} and rescore on/off, plus original vectors on disk.
4. **FAISS families** (`benchmarks/ann/faiss_families.py`): Flat, HNSW, IVF-Flat (`nlist`, `nprobe` sweep),
   IVF-PQ on the same vectors.
5. **Filter selectivity** (`benchmarks/ann/filters.py`):
   - latency and recall for filters matching ~0.1%, 1%, 10% and 100% of points;
   - pre-filter vs post-filter;
   - a test that no result ever falls outside the filter.
6. **T4 subset indexing** (Delhi 2023 to 2025, criminal cases: ADR-0009) up to the 3M-chunk cap, then re-run the key sweeps at full scale.
7. **Plots and ADR:** plots and CSV in `reports/ann/`. ADR for the production HNSW + quantization config, the
   cheapest one with recall@10 ≥ 0.95.

**Learn notes:** `docs/learn/ann.md` (exact vs ANN, graph/partition/compression families, the
recall–latency–memory triangle, measured curves) and `docs/learn/quantization.md`.

**Exit:** curves saved; production config applied to the live collection; filter-correctness test green.

## Phase 4: Hybrid retrieval

**Depends on:** Phase 2. Built before Phase 3, which needs all T3 vectors and an idle CPU
([ADR-0008](../../decisions/0008-retrieval-pipeline.md), which also changes the default reranker and makes `/search` a `POST`).

**Tasks:**

1. **`retrieval/types.py`:** `Candidate`, `RetrievalResult` (`candidates`, `parents`, `timings_ms`,
   `config_hash`).
2. **`retrieval/filters.py`:** `build_filter(filters: SearchFilters) -> models.Filter`, including the temporal
   interval for statutes.
3. **Dense and sparse search** (`retrieval/dense.py`, `retrieval/sparse.py`): async single-retriever search
   with a pre-filter, and a post-filter variant behind `flags.retrieval.prefilter`.
4. **Fusion and hybrid** (`retrieval/fusion.py`, `retrieval/hybrid.py`): RRF (`k=60` default) and weighted
   fusion. Hybrid runs either as client-side `asyncio.gather` + fusion, or as a single Qdrant `prefetch` + RRF
   call, chosen by `flags.retrieval.fusion_location`.
5. **Rerank policy** (`retrieval/rerank.py`):
   - ONNX cross-encoder (`bge-reranker-base` default, `ms-marco-MiniLM-L-6-v2` alternative);
   - top 30 → top 8;
   - skip rule: fast path, or dense and BM25 top-1 agree with margin ≥ a configurable value.
6. **`retrieval/expand.py`:** small-to-big (child → parent, de-duplicate per anchor) and crosswalk/graph
   expansion (cap 2). Old-law judgment labelling is applied here.
7. **`retrieval/trim.py`:** sentence-level extractive trimming to ≤ 2,500 tokens over 3–5 parents.
8. **`retrieval/gate.py`:** HIGH/MEDIUM/LOW tiers on reranker scores plus temporal and authority checks. LOW
   never calls the LLM.
9. **`retrieval/orchestrator.py`:** `async def retrieve(plan: QueryPlan, ctx: RequestContext) -> RetrievalResult`.
   Each stage is wrapped in `stage(...)`. Until Phase 5 it takes a minimal `QueryPlan` built from raw text.
10. **`GET /search`** returns candidates with per-stage timings and the config hash.
11. **Smoke tooling:** `benchmarks/smoke_queries.yaml` (~40 queries across all intents) and
    `python -m bharat_law.benchmarks.smoke`, which prints the top results per query.

**Learn notes:** `docs/learn/hybrid-search.md`, `docs/learn/reranking.md`

**Exit:** smoke queries behave sensibly; retrieval p95 is measured and compared with the 250 ms budget; flag
combinations covered by tests.

## Phase 5: Query understanding and transformation

**Depends on:** Phase 4.

**Tasks:**

1. **`query/normalize.py`:** Unicode/case/whitespace, abbreviations, Act alias table. Shared with
   `ingest/legal_text.py`.
2. **`query/entities.py`:** act, section, sub-section, as-of date (explicit dates, "on 1 July 2024", "before
   BNS"), court, year, case citation, domain. Precision/recall tests on a fixture list.
3. **`query/intent.py`:** rule-based classifier over the 9 intents, with an embedding nearest-centroid
   fallback (centroids from labelled example phrases in `query/intent_examples.yaml`).
4. **`query/fastpath.py`:** `exact_lookup`, `temporal_status` and `crosswalk` answered from the legal catalog,
   timeline and crosswalk. A template response, ≤ 50 ms.
5. **`query/transforms.py`:**
   - follow-up rewrite (LLM, session-scoped, in memory);
   - multi-query (3 rewrites) and HyDE behind flags, default off;
   - `compare` decomposition.
6. **`query/plan.py`:** `async def plan_query(text, *, as_of, session) -> QueryPlan`. The orchestrator now uses
   real plans, and the inspector data includes the plan.

**Learn note:** `docs/learn/query-understanding.md`

**Exit:** fast path p95 ≤ 50 ms; each intent routes correctly on the smoke queries; the "302 vs 304" entity
test passes.

## Phase 6: Caching

**Depends on:** Phase 5.

**Tasks:**

1. **`cache/keys.py`:** canonical keys built from normalised query + entities + as_of + `corpus_version` +
   prompt version + config hash, hashed with no raw text.
2. **Exact cache layers:** `cache/embedding.py` (query vectors, in-process LRU → Redis), `cache/results.py` (results).
   Both use Redis with TTLs. The layer for written answers moved to Phase 7, where the first ones exist (ADR-0013).
3. **`cache/semantic.py`:**
   - nearest recent query by embedding (≥ threshold 0.95);
   - **entity guard**: identical act, section, as_of and intent;
   - index store is the builder's call: Redis vector index, or in-process HNSW (via hnswlib/FAISS) over recent
     entries with Redis as the payload store;
   - 24 h TTL.
4. **Invalidation and metrics:** invalidate on `corpus_version` / prompt version bumps. Metrics:
   `bl_cache_requests_total{layer,result}` and hit latency.

**Learn note:** `docs/learn/caching.md`

**Exit:** hit p95 ≤ 60 ms; entity-guard tests pass (302/304, BNS/IPC, different as_of); with Redis down, the
system degrades to no cache instead of failing.

## Phase 7: Generation, streaming and guardrails

**Depends on:** Phases 4–6.

**Tasks:**

1. **`generation/prompts.py`:** versioned system/user prompts with citation rules. Port the prompt-security
   tests from `legacy/`.
2. **`generation/stream.py` + `POST /chat/stream`:**
   - SSE events: `meta` (intent, filters, cache layer, config hash) → `token`… → `final` (citations, evidence
     state, guardrail flags, timings) | `error`;
   - TTFT and total-time metrics;
   - quota exhaustion produces an `error` event.
   - Finished answers get the exact cache layer (flag `cache.exact`): key = `plan_key` + a hash of the question as typed + prompt version + model
     ([ADR-0013](../../decisions/0013-caching.md)).
   - Also `POST /chat` as a non-streaming wrapper.
3. **`guardrails/input.py`:** length/encoding, injection patterns (LLM check behind a flag), out-of-scope,
   advice-seeking, PII redaction (Aadhaar, PAN, phone, email) applied before logging, tracing and caching.
4. **`guardrails/output.py`:**
   - citation audit (port `legacy/llm/citation_audit.py`, anchor-based);
   - status check (never call repealed/superseded text current; T1 text is never current beyond its retrieval
     date);
   - judgment/explanatory-as-statute check;
   - disclaimer;
   - schema validation.
   - If the output fails, the `final` event carries the safe replacement text.
5. **Port the rest of `legacy/`:** feedback and review queue, then **delete `legacy/`** once everything still
   needed is ported.

**Learn notes:** `docs/learn/guardrails.md`, `docs/learn/streaming.md`

**Exit:** TTFT measured with real Gemini; all guardrail unit tests pass; `legacy/` removed.

## Phase 8: Next.js frontend rebuild

**Depends on:** Phase 7.

**Tasks:**

1. **Upgrade:** check the current stable Next.js release and upgrade `frontend-next/` to it (follow the
   migration guide, typecheck).
2. **`app/lib/api.ts`:** typed client mirroring the API schemas, plus an SSE reader for `/chat/stream`.
3. **Ask:** streaming answer, evidence state, citations with authority badges, feedback.
4. **Search** with filters (tier, domain, act, court, year, as-of).
5. **Views:** provision view (text, status, timeline, crosswalk), judgment view (paragraph anchors, cited
   sections), compare, crosswalk explorer.
6. **Retrieval inspector:** entities and intent, transforms, dense / BM25 / fused / reranked lists with scores,
   cache layer, per-stage timings, Jaeger trace link.
7. **Admin:** corpus and indexing jobs, cache stats, ANN study results; experiments page placeholder until
   Phase 10.
8. **Matters/workspace** pages ported. Keep the "Marked-up Bare Act" design system.

**Exit:** every screen works against the API; `npm run typecheck` and `npm run build` are clean;
keyboard/contrast checks pass.

## Phase 9: Performance hardening

**Depends on:** Phase 8.

**Tasks:**

1. **Async audit:** nothing CPU-bound on the event loop. Embedding and reranking run in a process/thread pool
   (`core/workers.py`).
2. **Micro-batching:** `ingest/embedder.py` `QueryBatcher`, a ≤ 5 ms window, max batch 32.
3. **Pooling check:** pooled clients and gRPC are confirmed in traces (no per-request connects).
4. **Load tests:** `benchmarks/load/locustfile.py` with 1, 5 and 20 users against the stub LLM. Report
   per-stage p50/p95 from Prometheus.
5. **Dashboards:** Grafana dashboards as code (`infra/grafana/dashboards/*.json`) for stage latency, cache,
   guardrails, LLM tokens and rate-limit waits, indexing.
6. **Report:** latency report `docs/reports/latency.md` against every budget.

**Learn note:** `docs/learn/latency.md`

**Exit:** budgets met, or each gap documented with its cause.

## Phase 10: Evaluation build

**Depends on:** Phase 9.

**Tasks:**

1. **`evals/schema.py`:** golden item model (`id`, `split`, `category`, `question`, `as_of`, `relevant` =
   anchors with grade 1/2, `expected_facts`, `must_abstain`, `expected_intent`, `review_status` ∈
   {construction, spot_checked, auto_validated, assistant_written}).
2. **Table-derived generators** (`evals/generators/tables.py`): crosswalk, Act registry and notifications →
   exact lookup, crosswalk, commencement and in-force-on-date items.
3. **Drafter** (`evals/generators/drafter.py`): Gemini batch drafts from sampled sections and judgment
   paragraphs. Resumable, cached, rate-limited. Includes the automated validity filter.
4. **Hand-written sets:** adversarial items (injection, out of scope, advice), follow-up pairs, and
   paraphrase/near-miss pairs for the cache.
5. **Spot-check sheet** (`docs/audits/<date>-golden-spot-check.md`): a random 10% of drafted items (≥ 20) for
   the owner to tick.
6. **Silver set:** 1,000–2,000 drafted items, auto-validated only.
7. **Harness:** `python -m bharat_law.evals run --suite retrieval|answer|cache|latency --split dev|test --config <yaml>`.
   It writes `reports/experiments/<run_id>/` and appends to `reports/experiments/index.csv`. `--strict` mode is
   available.
8. **Metrics** (`evals/metrics.py`): Recall@k, Precision@k, MRR, nDCG@10, Hit@1, intent accuracy, entity F1,
   citation precision/recall, abstention precision/recall, temporal correctness, cache false-hit rate.
9. **Judge** (`evals/judge.py`): pinned judge model and rubric. Calibrated against ~20 owner labels plus
   synthetic negatives (wrong section, wrong date, unsupported claim), which it must catch ≥ 90% of the time.
10. **Admin experiments page** wired up.

**Learn note:** `docs/learn/evaluation.md`

**Exit:** ≥ 300 golden items (~180 dev / ~120 frozen test, ≥ 60% of the test split table-derived), review
status recorded; every suite runs end to end.

## Phase 11: Tune, ablate, report

**Depends on:** Phase 10.

**Tasks:**

1. **Baseline:** the old-system flags (baseline chunking, `bge-base-en`, dense only, no rerank policy, no
   cache) on dev.
2. **Tuning on dev and silver:**
   - chunk sizes (re-chunk → new `corpus_version` → alias swap);
   - fusion type, `k` and weights;
   - rerank skip margin;
   - gate thresholds;
   - semantic-cache threshold (false-hit rate must stay 0 on near-miss pairs);
   - `hnsw_ef` and quantization against the recall floor;
   - embedder choice.
   Record each as an experiment.
3. **Ablations:** from the tuned system, switch off one at a time:
   - hybrid (→ dense, → BM25);
   - pre-filter;
   - reranker;
   - small-to-big;
   - context header;
   - trimming;
   - each cache layer;
   - fast path;
   - multi-query / HyDE (switched on);
   - quantization;
   - guardrails.
4. **Final run:** frozen test split, once, on the tuned config.
5. **Final report** `docs/reports/final.md`: each technique's measured contribution to quality and latency,
   with run IDs. README updated.

**Exit:** the final report is published; `memory/CURRENT_STATE.md` marks the revamp complete.

## Stretch (only after Phase 11)

- More High Courts.
- State laws.
- An overruled-judgment signal from the citation graph.
- Embedder fine-tuning.
- Hindi sources.
