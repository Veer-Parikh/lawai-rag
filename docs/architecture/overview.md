# Architecture overview

Bharat Law is a Python 3.12 FastAPI service (`src/bharat_law`) plus a Next.js research workspace
(`frontend-next/`), backed by local Docker infrastructure. One service owns retrieval, legal status,
citation checks and storage. The frontend consumes typed JSON and holds no legal logic.

The system is mid-revamp ([ADR-0004](../decisions/0004-library-based-revamp-src-layout-eval-at-end.md),
[roadmap](../superpowers/plans/2026-12-21-revamp-roadmap.md)). This page describes what runs **today**
(end of Phase 0) and, at the end, the target pipeline the later phases build.

```text
 Browser (frontend-next, :3000) ──HTTP/JSON + Bearer token──► FastAPI  bharat_law.api.app:app (:8000)
                                                                │
      ┌──────────────┬──────────────────────┬───────────────────┼──────────────────┬──────────────────┐
      ▼              ▼                      ▼                   ▼                  ▼                  ▼
   /health        /acts /crosswalk       /documents          /matters           /auth/*           /admin/crosswalk
   /metrics       /provisions /timeline  (catalog versions,  (workspace,        (HMAC tokens)     /admin/catalog/build
                  (legal/)               compare)            SQLite)
      │
      ├─► Qdrant :6333/:6334 (vector store; no collection until Phase 2)   ┐
      ├─► Redis :6379 (caches; used from Phase 6)                           │ infra/docker-compose.yml
      ├─► Jaeger :4317 OTLP / :16686 UI (traces)                            │
      └─◄ Prometheus :9090 scrapes /metrics → Grafana :3001                 ┘
```

## Packages

| Package | What it does |
| --- | --- |
| `core/` | `Settings` (pydantic-settings, `BL_` env, see [data contracts](data-contracts.md)); `Flags` (one switch per technique, for ablations); JSON logging with trace ids; `setup_tracing()` + `stage()`; Prometheus metrics; pooled Qdrant/Redis clients and their health probes. |
| `generation/` | The `LLM` protocol (`generate`, `stream`), `GeminiLLM` on `google-genai` with retries on 429/5xx, a free-tier `RateLimiter` (requests per minute + daily budget), a batch-only SQLite prompt cache, and `StubLLM` for tests and load tests. Not called by any route yet. |
| `legal/` | The reference layer that makes this a change monitor rather than a chatbot (below). |
| `sources/` | `crosswalk_tables.py`: rebuilds the IPC/CrPC/IEA → BNS/BNSS/BSA seed from the government correspondence table, with provenance. |
| `ingest/` | `pdf.py`: the legacy PDF loader, used by the catalog builder. Phase 1–2 add source adapters, chunking, embedding and indexing. |
| `workspace/` | Matters (saved answers per researcher) and Markdown memo export. |
| `api/` | `create_app()` with a lifespan that sets up tracing and opens the clients; routers; HMAC auth; CORS, a slowapi default of 30/min on every route (health and metrics exempt) and a catch-all 500 middleware that logs the route, error type and stack frames but never the exception message (R5). |

## Legal reference layer (`legal/`)

- `acts.py`: hand-curated registry of the six Acts (BNS, BNSS, BSA, IPC, CrPC, IEA) with assent,
  commencement instrument, repeal and not-in-force provisions. Drives status and timelines.
- `catalog_builder.py` → `catalog.py` / `store.py`: one versioned document per Act built from the corpus
  PDFs, split into sections by `provisions.py`. Stored in `state_dir/catalog.sqlite3`.
- `crosswalk.py`: old↔new correspondences (`equivalent|modified|omitted|new`), seeded from
  `legal/data/crosswalk.json` (1,421 rows, built by `sources/crosswalk_tables.py`) into SQLite; admins
  mark rows verified.
- `timeline.py`, `graph.py`, `evidence.py`, `documents.py`: dated provision history, predecessor links, and
  the status and source-authority enums.

## Observability

Every route is a root span (FastAPI instrumentation). Pipeline steps open child spans with
`stage("<area>.<step>")`, which also feeds the `bl_stage_seconds` histogram and, on error,
`bl_stage_errors_total`. Log lines carry `trace_id`/`span_id`. `GET /health` returns `config_hash`, a
fingerprint of the effective settings, so runs with different flags can be told apart.
Walkthrough: [docs/learn/observability.md](../learn/observability.md).

## Failure behaviour

The API starts and serves the legal catalog with Qdrant, Redis or the Gemini key missing. `/health`
always answers 200 and reports each dependency as `up`/`down` (or `configured`/`missing` for Gemini).
Admin login without `BL_AUTH__ADMIN_PASSWORD` is a 503 that names the variable.

## Frontend (`frontend-next/`)

Next.js 15 App Router, React 19, TypeScript. All HTTP goes through `app/api.ts` (base URL
`NEXT_PUBLIC_API_URL`, default `http://localhost:8000`). It still calls legacy endpoints (`/chat`,
`/search`, `/changes`, `/feedback`, `/admin/*`) that the new API does not serve yet; those pages fail
until Phase 7–8. Visual rules: [`design-system/lawai/MASTER.md`](../../design-system/lawai/MASTER.md).

## Target pipeline (Phases 1–9)

```text
query → guardrails (injection, scope) → exact cache → query understanding (fast path for
"section 302 IPC", follow-up rewrite, pre-filters) → semantic cache → embed (cached) →
Qdrant dense + BM25 sparse in parallel, pre-filtered → RRF fusion → rerank (by policy) →
small-to-big expansion → evidence gate (LOW never calls the LLM) → streamed Gemini answer →
citation audit → answer cache
```

The legacy implementation of the `/chat` pipeline (Pinecone, BGE, cross-encoder, confidence gate,
citation audit) is in `legacy/` for reference until Phase 7 deletes it.
