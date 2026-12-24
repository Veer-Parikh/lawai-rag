# Architecture overview

Bharat Law is a Python 3.12 FastAPI service (`src/bharat_law`) plus a Next.js research workspace
(`frontend-next/`), backed by local Docker infrastructure. One service owns retrieval, legal status,
citation checks and storage. The frontend consumes typed JSON and holds no legal logic.

The system is mid-revamp ([ADR-0004](../decisions/0004-library-based-revamp-src-layout-eval-at-end.md),
[roadmap](../superpowers/plans/2026-12-21-revamp-roadmap.md)). This page describes what runs **today**
(`POST /search` returns evidence, `POST /chat/stream` writes an answer from it).

```text
 Browser (frontend-next, :3000) ──HTTP/JSON + Bearer token──► FastAPI  bharat_law.api.app:app (:8000)
                                                                │
      ┌──────────────┬──────────────────────┬───────────────────┼──────────────────┬──────────────────┐
      ▼              ▼                      ▼                   ▼                  ▼                  ▼
   /health        /acts /crosswalk       /documents          /matters           /auth/*           /admin/crosswalk
   /metrics       /provisions /timeline  (catalog versions,  /feedback          (HMAC tokens)     /admin/catalog/build
   /changes       (legal/)               compare)            (workspace,                          /admin/sources[/check]
   /search                                                    SQLite)                             /admin/review
   /chat[/stream] ─► Gemini
      │
      ├─► Qdrant :6333/:6334 (vector store; alias `chunks`)                ┐
      ├─► Redis :6379 (caches: results, similar questions, vectors)         │ infra/docker-compose.yml
      ├─► Jaeger :4317 OTLP / :16686 UI (traces)                            │
      └─◄ Prometheus :9090 scrapes /metrics → Grafana :3001                 ┘
```

## Packages

| Package | What it does |
| --- | --- |
| `core/` | `Settings` (pydantic-settings, `BL_` env, see [data contracts](data-contracts.md)); `Flags` (one switch per technique, for ablations); JSON logging with trace ids; `setup_tracing()` + `stage()`; Prometheus metrics; pooled Qdrant/Redis clients and their health probes. |
| `generation/` | The `LLM` protocol (`generate`, `stream`), `GeminiLLM` on `google-genai` with retries on 429/5xx, a free-tier `RateLimiter` (requests per minute + daily budget), a batch-only SQLite prompt cache, and `StubLLM` for tests and load tests. `prompts.py` (versioned, never changed) and `stream.py` (`Answerer`: from a question to the events of an answer). |
| `guardrails/` | `input.py`: unreadable input, masking of personal data, wordings of prompt injection; `injection.py`: the optional check by a model. `output.py`: what becomes of an answer; `facts.py` reads sections, cases, Acts, figures and dates from a text. |
| `legal/` | The reference layer that makes this a change monitor rather than a chatbot (below). |
| `sources/` | Where documents come from (Phase 1): `registry.py` (host allowlist + per-host access policy from `manifests/access.yaml`; manual-only hosts are refused before any request), `http.py` (`PoliteClient`: per-host spacing, retries with Retry-After, Range resume, redirect checks, magic-byte checks), `raw.py` (immutable `RawStore`, disk floor), `manifests.py` + `manifests/*.yaml` (curated T0–T2 lists), adapters `t0.py`, `t1.py`, `t2.py` (Law Commission crawler), `sc_aws.py` / `hc_aws.py` (AWS Open Data judgments), `domains.py`, `watch.py` (change watch), and `crosswalk_tables.py` (rebuilds the crosswalk seed). |
| `ingest/` | `documents.py` (`DocumentRecord`, versioned `DocumentRegistry`), `ledger.py` (resumable stages), `acquire.py` (runner CLI), `inbox.py` (imports the owner's manual downloads), `normalize.py` (pypdfium2/HTML → page-mapped text, boilerplate stripping, OCR flagging), `citations.py` (cited sections and case citations), `report.py` (counts, provenance check). Phase 2: `chunking/` (one strategy per kind of text), `chunk.py`, `embed.py`, `index.py` (the three stages), `parent_store.py`, `vector_store.py`, `embedder.py` (ONNX), `legal_text.py` (normalisation for BM25). |
| `query/` | `plan.py` (`Planner.plan`) turns a question into a `QueryPlan`: `normalize.py`, `citations.py`, `dates.py`, `entities.py` read it, `intent.py` classifies it, `transforms.py` rewrites follow-ups with Gemini, `sessions.py` holds earlier questions in memory, `scope.py` knows the law of other countries and States, `own_case.py` a question about somebody's own case. `fastpath.py` answers lookups from the records; `textdiff.py` compares two sections. |
| `retrieval/` | `qdrant_store.py`: collection schema, points, BM25 documents, alias. `orchestrator.py` (`Retriever.retrieve`) runs `search.py`, `fusion.py`, `rerank.py`, `law_places.py`, `evidence.py`, `trim.py`, `gate.py` and `references.py` (citations); `filters.py` holds the legal-date conditions. |
| `cache/` | `search.py` (`CachedSearch.find`: plan, look for a stored result, search, store) on top of `results.py`, `semantic.py` (vector index of Redis), `embedding.py` (vectors of questions) and `store.py` (the only code that talks to Redis); `keys.py` says what must be the same for a hit. `answers.py` keeps written answers. |
| `benchmarks/` | `cache.py` and `cache_pairs.yaml`: hit times and wrong hits. `smoke.py` and `smoke_queries.yaml`: 86 questions against the live index; `concept_queries.yaml`: 48 in everyday words, half of them held out. `answers.py`: the same questions answered by the real Gemini, with the time to the first word. |
| `benchmarks/ann/` | The index study (Phase 3): recall, speed and memory of Qdrant configurations and FAISS families on our own vectors, built in a second, throwaway Qdrant. |
| `workspace/` | Matters (saved answers per researcher), Markdown memo export, and `feedback.py`: reports about answers, the review queue and the reviewed cases. |
| `api/` | `create_app()` with a lifespan that sets up tracing and opens the clients; routers; HMAC auth; CORS, a slowapi default of 30/min on every route (health and metrics exempt) and a catch-all 500 middleware that logs the route, error type and stack frames but never the exception message (R5). |

## Legal reference layer (`legal/`)

- `acts.py`: hand-curated registry of the six Acts (BNS, BNSS, BSA, IPC, CrPC, IEA) with assent,
  commencement instrument, repeal and not-in-force provisions. Drives status and timelines.
- `catalog_builder.py` → `catalog.py` / `store.py`: one versioned document per Act built from the India Code
  copy in the document registry (`indiacode:<CODE>`, falling back to the file at `data_dir / act.pdf_path`), split into
  sections by `provisions.py`. Stored in `state_dir/catalog.sqlite3`.
- `crosswalk.py`: old↔new correspondences (`equivalent|modified|omitted|new`), seeded from
  `legal/data/crosswalk.json` (1,496 rows, built by `sources/crosswalk_tables.py`) into SQLite; admins
  mark rows verified.
- `timeline.py`, `graph.py`, `evidence.py`, `documents.py`: dated provision history, predecessor links, and
  the status and source-authority enums.

## Data acquisition (Phase 1)

```text
manifests / AWS indexes / LCI pages ─► adapter.discover ─► PoliteClient.download ─► RawStore (immutable)
owner's browser downloads ─► inbox ─► inbox importer ──────────────────────────────┘        │
                                                                                     DocumentRecord ─► DocumentRegistry
                                                                                            │
                                         normalize (page-mapped text, cited sections) ◄─────┘   StageLedger (resume)
```

Tiers: T0 the six criminal Acts and their Gazette instruments, T1 curated central Acts and the Constitution
(both manual: India Code forbids automated extraction), T2 explanatory (Law Commission reports, committee
reports), T3 Supreme Court judgments, T4 a configured High Court subset. Cards: [docs/data/](../data/README.md).

## Chunking and indexing (Phase 2)

```text
normalised text ─► chunk ─► ParentStore ─► embed ─► VectorStore ─► index ─► Qdrant chunks_v1 ─► verify ─► alias "chunks"
                   (by structure or window)  (int8 ONNX, CPU)       (dense + server-side BM25)
```

Each stage resumes from the ledger. Contracts: [ADR-0007](../decisions/0007-indexing-contracts.md). Walkthroughs:
[chunking](../learn/chunking.md), [embeddings and indexing](../learn/embeddings-and-indexing.md).

## Observability

Every route is a root span (FastAPI instrumentation). Pipeline steps open child spans with
`stage("<area>.<step>")`, which also feeds the `bl_stage_seconds` histogram and, on error,
`bl_stage_errors_total`. Log lines carry `trace_id`/`span_id`. `GET /health` returns `config_hash`, a
fingerprint of the effective settings, so runs with different flags can be told apart.
Walkthrough: [docs/learn/observability.md](../learn/observability.md).

## Query understanding (Phase 5)

```text
question ─► clean ─► entities ─► intent (rules, then nearest centroid) ─► route: fast | search | clarify | refuse
                                      ▲ follow-up in a session: rewritten by Gemini first
```

`fast` answers lookups, mappings, dates and comparisons from the chunk store and the crosswalk, without a search or a model, and falls back
to the search when it is not certain. Decisions: [ADR-0010](../decisions/0010-query-understanding.md). Background:
[query understanding](../learn/query-understanding.md).

## Retrieval (Phase 4)

```text
question ─► dense + BM25 over everything ──┐
        ├─► dense + BM25 over Acts only ───┴► fuse (30, at least 10 from Acts) ► rerank (8) ► places for sections of Acts
        └─► sections named in the question: looked up ────────────────────────► evidence (≤ 5) ► trim ► gate ► cite
```

Qdrant returns chunk ids; the text comes from the read-only `ParentStore` of the same corpus version. Models and SQLite run in worker
threads. `cite` gives every piece of evidence a numbered source with a quote, a page and a link. Decisions:
[ADR-0008](../decisions/0008-retrieval-pipeline.md), [ADR-0011](../decisions/0011-law-places-and-citations.md),
[ADR-0012](../decisions/0012-central-text-and-clause-names.md) (`clauses.py`: which clause some words belong to, without State amendments and footnotes). Background: [hybrid search](../learn/hybrid-search.md), [reranking](../learn/reranking.md).

## Caching (Phase 6)

```text
question ─► epoch ─► plan ─► same plan stored? ─► similar question with the same guard? ─► widen ─► search ─► store
             └ code, settings, corpus, crosswalk, day: part of every key, so old entries are never found
```

Only results, hashes and vectors are stored, never the text of a question. Decisions: [ADR-0013](../decisions/0013-caching.md). Background:
[caching](../learn/caching.md).

## Written answers (Phase 7)

```text
question ─► input guardrail ─► plan ─► cache or search ─► gate ─┬─ LOW, clarify, refuse: a sentence of ours, no model
            (mask, refuse)                                      ├─ records: a template over our own data
                                                                └─ stored answer? ─► Gemini ─► tokens (a draft) ─► output guardrail ─► final
                                                                                        ▲                          (code: sources, status, figures)
                                                                                        └─ declined: once more, with time to think
```

Events: `meta` (the sources), `token`, then `final` or `error`. `final` replaces the draft. Decisions: [ADR-0018](../decisions/0018-written-answers-and-guardrails.md). Background:
[streaming](../learn/streaming.md), [guardrails](../learn/guardrails.md).

## Failure behaviour

The API starts and serves the legal catalog with Qdrant, Redis or the Gemini key missing. Without Qdrant `/search` and `/chat` answer 503; without Gemini `/chat` sends the sources and then the event `error`; without Redis it searches every
time, and `bl_cache_requests_total{result="error"}` goes up. `/health`
always answers 200 and reports each dependency as `up`/`down` (or `configured`/`missing` for Gemini).
Admin login without `BL_AUTH__ADMIN_PASSWORD` is a 503 that names the variable.

## Frontend (`frontend-next/`)

Next.js 16 App Router, React 19, TypeScript. All HTTP goes through `app/api.ts` (base URL
`NEXT_PUBLIC_API_URL`, default `http://localhost:8000`). `/ask` is a conversation on `POST /chat/stream`; each section of the
six codes has a page of its own (`/law/IPC/302`), and so has each judgment (`/judgment/<id>`). What is still missing (`app/_lib/unserved.ts`) says "not available yet"
instead of failing. Contract: [`skills/frontend.md`](../../skills/frontend.md). Visual rules: [`design-system/lawai/MASTER.md`](../../design-system/lawai/MASTER.md).

The old implementation (Pinecone, BGE, Streamlit) was in `legacy/` until Phase 7 deleted it; it is in the git history before 2026-12-24.
