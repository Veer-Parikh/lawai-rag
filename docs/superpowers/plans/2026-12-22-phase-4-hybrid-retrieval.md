# Phase 4: Hybrid Retrieval Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn a question into 3–5 labelled, trimmed pieces of evidence and a HIGH/MEDIUM/LOW verdict, with per-stage timings.

**Architecture:** `Retriever.retrieve(plan)` runs embed → dense + BM25 (Qdrant, pre-filtered) → fuse → rerank → expand →
trim → gate. Qdrant returns chunk ids; the text comes from `ParentStore`. Model work runs in a thread pool, so the event
loop stays free. Every technique has a flag.

**Tech Stack:** `AsyncQdrantClient`, ONNX Runtime, `tokenizers`, SQLite, FastAPI. No new dependency.

**Spec:** [revamp design](../specs/2026-12-21-rag-learning-revamp-design.md) §5.6, §5.8, §5.13; [roadmap](2026-12-21-revamp-roadmap.md), Phase 4.

**Order:** Phase 4 runs before Phase 3. Phase 3 measures speed, so it needs the finished T3 vectors and an idle CPU.
Phase 4 needs neither. Phase 3 later changes only `hnsw_ef` and quantization settings.

## Global Constraints

- Rules R1–R13 of `AGENTS.md`. Most relevant: R1 (Gazette before India Code before explanatory), R2 (never present a
  provision as current without checking), R3 (LOW never calls the LLM), R5 (no raw query in logs, spans or URLs),
  R6 (fail loudly).
- Fuse top 30, rerank to top 8, 3–5 parents, ≤ 2,500 tokens, expansion capped at 2, RRF `k=60`.
- Retrieval p95 target ≤ 250 ms on this laptop.
- Unit tests need no network, keys or infra.

## Decisions made while planning (ADR-0008)

1. **Default reranker `ms-marco-MiniLM-L-6-v2`,** not `bge-reranker-base`. Measured on 30 real candidates while the embedding
   run used the CPU: 1–2.4 s against 10–12 s. MiniLM ranked IPC 302 first for "Section 302 IPC"; bge did not.
2. **`POST /search`,** not `GET`: a query in a URL ends up in access logs and browser history (R5).
3. **`as_of` and undated insertions.** Sections such as IPC 498A or IEA 65B have no curated insertion date. A dated search
   returns them with the status `undated`, and the gate caps them at MEDIUM. Hiding them would lose the most-searched sections;
   calling them in force would break R2.
4. **Statute text is never cut inside a clause.** Trimming a proviso can reverse the meaning. A section too long for the budget is
   reduced to whole matched clauses and marked `trimmed`.
5. **Weighted fusion is client-side only.** The settings refuse `weighted` with `server`.

6. **Changed while building,** after the first smoke run (31 of 40): sections a question names are looked up, Acts keep reserved
   places, one document gives at most two passages, and a skipped reranking still scores the top three for the gate.
   Relations are `successor` only; the new section names its predecessor in a note.

## Review Focus

- "Section 999 IPC" (no such section): LOW with a reason, never a nearby section presented as the answer.
- A question citing "302 IPC" must not pass on evidence about 304 IPC only.
- `as_of=2020-01-01`: no BNS text, in either pre-filter or post-filter mode.
- BNS s. 106 asked today: evidence says sub-section (2) is not in force.
- Index and chunk store out of step (a point without a row): a visible warning, not a crash or silence.

---

### Task 1: Types, filters, settings

**Files:** Create `src/bharat_law/query/{__init__,types}.py`, `src/bharat_law/retrieval/{types,filters}.py`; modify `core/config.py`,
`core/flags.py`; test `tests/unit/retrieval/test_filters.py`.

**Produces:**
- `SearchFilters` (frozen pydantic, `extra="forbid"`): `tiers, authorities, doc_types, domains, act_codes, sections, courts, cited_sections: tuple[str, ...]`,
  `year_from, year_to: int | None`, `as_of: date | None`.
- `QueryPlan(text, filters)` with `raw_hash` (SHA-256) and `cited: tuple[str, ...]` (from `extract_cited_sections`); `plan_from_text(text, filters=None)`.
- `Candidate(chunk_id, parent_id, anchor, score, stage, payload)`; `Evidence(anchor, title, text, doc_id, status, authority, score, relation, notes, also_in, matched, trimmed, tokens)`;
  `RetrievalResult(candidates, evidence, gate, timings_ms, config_hash, corpus_version, reranked, warnings, lists)`.
- `build_filter(filters) -> models.Filter | None`; `matches(payload, filters) -> bool` (same meaning, for the post-filter variant).
- `RetrievalSettings`: `per_search=50, candidates=30, rerank_top=8, rrf_k=60, dense_weight=0.5, hnsw_ef=128, postfilter_factor=5, rerank_max_tokens=256, rerank_batch=8, skip_margin=0.2, max_expansions=2, max_evidence=5, context_tokens=2500`.
- `RerankerFlags.model`; `RetrievalFlags` refuses `weighted` + `server`.

- [x] Tests: `matches` for each field; `as_of` admits BNS 103 on 2024-07-01 and not on 2024-06-30; IPC 302 on 2024-06-30 and not on 2024-07-01; never `not_in_force`; admits `inserted_later`; leaves T1, reports and judgments alone; empty filters give `None`; the weighted/server combination raises.
- [x] See them fail, implement, see them pass, commit.

### Task 2: Search and fusion

**Files:** Create `retrieval/{search,fusion}.py`; modify `core/clients.py` (`cloud_inference=True`), `ingest/parent_store.py`; test
`tests/unit/retrieval/test_fusion.py`, `tests/unit/ingest/test_parent_store.py`.

**Produces:**
- `rrf(lists, k) -> list[Candidate]`; `weighted(dense, bm25, dense_weight)` (min-max per list); `drop_copies(candidates)`: one source per anchor.
- `Searcher(client, collection, settings)`: `async dense(vector, filters, limit)`, `async bm25(text, filters, limit)`, `async server_hybrid(vector, text, filters, limit)`.
- `ParentStore(path, read_only=False)` (missing file raises `FileNotFoundError`), `get_chunks(ids)`, `parents_by_anchor(anchors) -> dict[str, list[Parent]]`.

- [x] Tests: RRF by hand (`1/61 + 1/62`), ties keep a stable order; weighted with one empty list; two chunks of one anchor in one document both stay, the second document's copy goes; the read-only store refuses writes.
- [x] Fail, implement, pass, commit.

### Task 3: Reranker

**Files:** Create `retrieval/rerank.py`; test `tests/unit/retrieval/test_rerank.py`; extend the `network` test.

**Produces:** `RerankerSpec(name, repo, revision, onnx_file, high, medium)`, `RERANKERS`, `make_reranker(settings) -> Reranker`,
`Reranker.score(query, texts) -> list[float]` (sigmoid, input order), `can_skip(dense, bm25, margin) -> bool`.

- [x] Tests with a fake session: order restored after length sorting; only inputs the model declares are fed; empty input; `can_skip` needs the same top section and a BM25 lead of `margin`.
- [x] Fail, implement, pass, commit.

### Task 4: Expand, trim, gate

**Files:** Create `retrieval/{evidence,trim,gate}.py`; test one file each.

**Produces:**
- `legal_status(payload, anchor, as_of) -> (status, notes)`: `in_force | partly_in_force | not_in_force | not_yet_in_force | repealed | undated | consolidated_text | judgment | explanatory`.
- `build_evidence(candidates, store, crosswalk_rows, filters, settings) -> list[Evidence]`: child → parent, one per anchor, Gazette first, `also_in` names other copies; counterpart sections across the old/new laws (`relation="replaced_by" | "replaces"`, unverified rows say so); judgments citing repealed sections get a note with the successor.
- `trim(evidence, query, count_tokens, settings) -> list[Evidence]`.
- `assess(evidence, cited, *, reranked, spec) -> Gate(tier, reasons, top_score)`.

- [x] Gate tests: nothing → LOW; score bands; every cited section missing → LOW; one of two missing → at most MEDIUM; no score at all (`rerank=never`) → MEDIUM, a named section that is shown → HIGH; `undated`, `not_in_force`, or only explanatory text → at most MEDIUM.
- [x] Trim tests: total ≤ budget; statutes whole if they fit; judgment sentences keep their order and include the matched chunk's best sentences; cuts marked with "…".
- [x] Fail, implement, pass, commit.

### Task 5: Orchestrator and API

**Files:** Create `retrieval/orchestrator.py`, `api/routers/search.py`, `api/schemas/search.py`; modify `api/app.py`, `api/deps.py`; tests
`tests/unit/retrieval/test_orchestrator.py`, `tests/integration/test_search_api.py`, `tests/integration/test_search_infra.py`.

**Produces:** `Retriever(client, settings, *, embedder=None, reranker=None, count_tokens=None, crosswalk=None)`, `async retrieve(plan) -> RetrievalResult`,
`async close()`; `RetrievalUnavailable`; `POST /search {query, filters, debug}` → 503 with a reason when Qdrant, the index or the store is missing.

- [x] Unit tests with fakes: each flag changes the stages that run; timings for every stage; missing rows give a warning; embedder mismatch raises; the event loop is not blocked by the reranker; no query text in spans or logs.
- [x] Infra tests: filters never leak (pre- and post-filter agree with `matches`), client and server fusion agree on the top result, `as_of` excludes the other law.
- [x] Fail, implement, pass, commit.

### Task 6: Smoke queries, measurements, write-up

**Files:** Create `src/bharat_law/benchmarks/{__init__,smoke}.py`, `smoke_queries.yaml`; `docs/learn/{hybrid-search,reranking}.md`; ADR-0008; audit; update
API reference, data contracts, overview, development guide, `skills/rag.md`, `AGENTS.md` §5–6, roadmap order note, changelog, current state.

- [x] ~40 queries over all intents with an optional `expect` anchor; `python -I -m bharat_law.benchmarks.smoke` prints top results, tier, timings (p50/p95) and exits 1 when an expected anchor is missing.
- [x] Set gate bands from the smoke scores (they are provisional until Phase 11), measure latency, record that the embedding run was active.
- [ ] Full tests, fresh review of the branch diff, fixes, commit.
