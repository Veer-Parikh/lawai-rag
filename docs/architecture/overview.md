# Architecture overview

Bharat Law is a Python 3.12 FastAPI service plus a Next.js research workspace. One
service owns retrieval, legal status, citation checks and storage. The frontend
consumes typed JSON and holds no legal logic (skills/frontend.md).

```text
 Browser (frontend-next, :3000)  ──HTTP/JSON + Bearer token──►  FastAPI (api/main.py, :8000)
                                                                   │
        ┌──────────────────────┬──────────────────────┬────────────┼─────────────────┬──────────────────┐
        ▼                      ▼                      ▼            ▼                 ▼                  ▼
   /chat, /search         /acts /crosswalk       /changes    /matters          /feedback          /admin/*
   RAG pipeline           /provisions /timeline  change feed  workspace/        observability/     ingestion, corpus,
   (retrieval/, llm/)     /documents (legal/)    (ingestion/  matters.py        feedback +         analytics, catalog,
                                                 change_watch) (SQLite)          review_queue       sources, review
        │
        ├─► Pinecone Serverless (index `bharat-law`, 768-d, namespaces per domain)
        ├─► Gemini 2.5 Flash (router fallback, follow-up rewrite, answer generation)
        └─► Local models: BAAI/bge-base-en (embedder), BAAI/bge-reranker-base (cross-encoder)
```

## /chat request pipeline (`api/routers/chat.py`)

| # | Step | Module | Notes |
| --- | --- | --- | --- |
| 1 | Query rewrite | `retrieval/query_rewriter.py` | Only with `session_id` and prior turns; in-memory session store (`SESSION_MAX_TURNS=10`). |
| 2 | Domain routing | `retrieval/domain_router.py` | Stage 1 keywords (<1 ms); stage 2 Gemini, LRU-cached (512). `domain` in the request overrides it. Maps to namespaces via `config.DOMAIN_TO_NAMESPACES`. |
| 3 | Embed | `ingestion/embedder.py` | BGE-base-en, lazy singleton. |
| 4 | Dense retrieve | `retrieval/pinecone_retriever.py` | Parallel per-namespace queries, `RETRIEVAL_TOP_K_FETCH=5` each, de-duplicated by `chunk_id`. |
| 4b | Hybrid fusion + legal filter | `retrieval/service.py`, `retrieval/hybrid.py` | BM25 over the **Pinecone candidate set** fused with RRF, then jurisdiction/`as_of` temporal filtering. Provider score kept as `score`, fused score as `rrf_score`. |
| 5 | Rerank | `retrieval/reranker.py` | Cross-encoder over the top 10 only (CPU latency cap). |
| 6 | Confidence gate | `retrieval/retrieval_quality_assessor.py` | HIGH ≥0.80, MEDIUM 0.65–0.79 (conservative prompt), LOW <0.65 → **no LLM call**, structured abstention. Diversity re-fetch when context is single-source. |
| 7 | Context | `retrieval/context_builder.py` | XML context; auto-appends up to 2 `cross_references` chunks labelled `[CROSS-REFERENCE]`. |
| 8 | Prompt | `llm/prompt_builder.py` | System prompt + citation rules; MEDIUM tier injects a warning. Prompt-injection hardening is tested. |
| 9 | Generate | `llm/gemini_client.py` | JSON output, temperature 0.1, 2048 max tokens. |
| 10 | Citation audit | `llm/citation_audit.py` | Section/case citations mapped to retrieved chunk metadata; unmapped ones become warnings. |
| 11 | Log | `observability/eval_logger.py` | JSONL with query **hash**, tier, latency, tokens. Never raw text. |

## Legal reference layer (`legal/`)

Independent of the vector index, and the reason the product is a change monitor rather than a chatbot:

- `acts.py` — hand-curated registry of the six Acts (BNS, BNSS, BSA, IPC, CrPC, IEA) with assent,
  commencement instrument, repeal and not-in-force provisions. Drives status and timelines.
- `catalog_builder.py` → `catalog.py` / `store.py` — one versioned document per Act built from the
  corpus PDFs, split into sections by `provisions.py` (handles India Code and Gazette layouts).
- `crosswalk.py` — old↔new section correspondences (`equivalent|modified|omitted|new`), seeded from
  `legal/data/crosswalk.json` into SQLite; admins mark rows verified.
- `timeline.py`, `graph.py`, `evidence.py`, `documents.py` — dated provision history, amendment /
  predecessor links, and the status (`enacted|notified|in_force|superseded|repealed|unknown`) and
  source-authority (`gazette > india_code > mha/pib explanatory > curated_judgment`) enums.

## Ingestion (`ingestion/`)

`run_ingestion.py` walks `DATA_DIR`: `pdf_loader` (pdfplumber, Tesseract OCR fallback on empty
pages) → `statute_chunker` (section-aware, ≤512 tokens) / `judgment_chunker` (headnotes + paragraph
windows, 400 tokens, 50 overlap) / `mapping_parser` (IPC↔BNS tables) → `metadata_builder` →
`embedder` → `pinecone_uploader` (batches of 100). Chunk IDs are deterministic UUIDv5 of the
file's path inside `DATA_DIR` + chunk index, so re-ingesting overwrites. Every attempt is written
to the SQLite **ledger**. Provenance comes from `*.metadata.json` sidecars written by
`scripts/download_datasources.py` and admin uploads.

`source_registry.py` + `change_watch.py` fingerprint four allowlisted authorities and log
`new|changed|unchanged|failed|added` events; `CHANGE_WATCH_INTERVAL_HOURS>0` runs it periodically
from the API lifespan.

## Auth, workspace, observability

- `api/auth.py`: stdlib HMAC-SHA256 tokens, roles `researcher` (one-click demo) and `admin`
  (`ADMIN_PASSWORD`). Admin routes also accept the legacy `X-Admin-Key`. `/chat` and `/search` do
  not require a token. Demo-grade by decision — no user DB, no revocation.
- `workspace/`: matters (folders of saved answers, scoped to the token subject) and Markdown memo export.
- `observability/`: eval + feedback JSONL, admin analytics aggregation, a dependency-free
  Prometheus text registry (`GET /metrics`), OpenTelemetry-shaped local traces, and a review queue
  that turns researcher problem reports into eval cases.

## Frontend (`frontend-next/`)

Next.js 15 App Router, React 19, TypeScript, Phosphor icons, no UI kit. All HTTP goes through
`app/api.ts` (base URL `NEXT_PUBLIC_API_URL`, default `http://localhost:8000`); session handling in
`app/auth.tsx`. Pages: `/` and `/research` (research workspace), `/changes`, `/compare`,
`/crosswalk`, `/timeline`, `/matters`, `/matters/[id]`, `/login`, `/admin`, `/admin/corpus`.
Visual rules: [`design-system/lawai/MASTER.md`](../../design-system/lawai/MASTER.md).

## Known gaps versus the target architecture

Tracked in [`memory/CURRENT_STATE.md`](../../memory/CURRENT_STATE.md); the main ones:

- BM25 runs over Pinecone's candidates only, so it re-ranks but cannot recover a section Pinecone
  missed. A corpus-wide lexical index is the spec's target.
- HNSW adapter exists (`retrieval/hnsw.py`) but `hnswlib` is not in `requirements.txt` or wired in.
- Sessions, jobs and the document catalog API state are in-process memory; a restart loses them.
- Tracing is a local contract, not exported to an OpenTelemetry collector yet.
