# AGENTS.md — Bharat Law (lawai-rag)

This is the **single source of truth for any coding assistant** (Claude Code, Codex, Copilot,
Cursor, or a human). `CLAUDE.md` and `.github/copilot-instructions.md` only point here.
If an instruction elsewhere conflicts with this file, this file wins; fix the other file.

## 1. What Bharat Law is (30 seconds)

Bharat Law is an **evidence-first India Criminal-Law Change Monitor**. It tells a lawyer what
changed in the **BNS, BNSS and BSA**, when the change took effect, which official source proves
it, and how the provision relates to the old **IPC / CrPC / Indian Evidence Act**. A secondary
public mode explains a provision in plain language without giving legal advice.

It is a FastAPI RAG backend (BGE embeddings → Pinecone → BM25/RRF fusion → cross-encoder
rerank → confidence gate → Gemini 2.5 Flash with citation audit) plus a Next.js research
workspace. **Provenance, effective dates and visible abstention matter more than fluent answers.**

Full spec: [`docs/superpowers/specs/2026-10-19-india-criminal-law-change-monitor-design.md`](docs/superpowers/specs/2026-10-19-india-criminal-law-change-monitor-design.md).
Do not edit the spec to match code; if reality diverges, write an ADR and update derived docs.

## 2. Start-of-session protocol (do this every time)

1. Read [`memory/CURRENT_STATE.md`](memory/CURRENT_STATE.md) — what works, what's next, blockers.
2. Read the latest file in [`memory/changelog/`](memory/changelog/) — what changed most recently.
3. Skim [`docs/decisions/README.md`](docs/decisions/README.md) (ADR index) and the legacy
   decision log [`skills/decisions.md`](skills/decisions.md). Never contradict an accepted decision silently.
4. Read the subsystem skill for the area you will touch:
   [`skills/backend.md`](skills/backend.md), [`skills/rag.md`](skills/rag.md),
   [`skills/frontend.md`](skills/frontend.md) (+ [`design-system/lawai/MASTER.md`](design-system/lawai/MASTER.md) for UI).
5. Only then open code. [`docs/architecture/overview.md`](docs/architecture/overview.md) maps it.

## 3. End-of-session protocol (mandatory, even for small changes)

1. Append an entry to `memory/changelog/YYYY-MM-DD.md` (create today's file if absent; format in
   [`memory/README.md`](memory/README.md)). Include time (IST), agent name, what, why, files.
2. Update `memory/CURRENT_STATE.md` if status, next steps or blockers changed.
3. Architectural, product-scope, source-authority or data-contract choice → new ADR in
   `docs/decisions/` and a row in its README.
4. Systematic review or verification → a report in `docs/audits/`.
5. If you changed an endpoint, env var, store or command, update the matching doc
   ([api-reference](docs/architecture/api-reference.md), [data-contracts](docs/architecture/data-contracts.md),
   [development guide](docs/guides/development.md)) in the same change.

## 4. Non-negotiable rules

| # | Rule | Why |
| --- | --- | --- |
| R1 | **Source precedence:** Gazette / primary instrument controls legal effect → India Code controls consolidated text → MHA/PIB is explanatory → curated judgments interpret. Never cite explanatory material as authority when a primary source exists. | skills/decisions.md 2026-10-19 |
| R2 | **Never present a provision as current** without checking its effective status for the date asked. Never infer currency from similarity, ingestion order, file name or a single `current` flag. | Spec anti-goals |
| R3 | **Abstain, don't fill gaps.** Missing, conflicting, stale or out-of-scope evidence → explicit abstention / clarification. The LOW confidence tier never calls the LLM. Model memory never fills an evidence gap. | Evidence gate |
| R4 | **Citations must map to retrieved chunks** (`llm/citation_audit.py`). An unverifiable citation is flagged, not shown as evidence. Scores are retrieval signals, never "legal certainty". | ADR citation audit |
| R5 | **Privacy:** never log raw user queries or uploaded documents. Logs store SHA-256 hashes. Question text is kept only when the researcher opts in to share. | Spec observability |
| R6 | **Fail loudly.** Never swallow ingestion, retrieval, citation or telemetry failures; return explicit 4xx/5xx or abstention, never a success-shaped empty answer. | skills/backend.md |
| R7 | **Secrets stay server-side.** No keys in `frontend-next/`, no committed `.env`. Admin routes require `require_admin`. | Security |
| R8 | **Scope is bounded:** central criminal law (BNS/BNSS/BSA + IPC/CrPC/IEA crosswalk + related central instruments from 2023). State law, all-India coverage, case prediction and personalised advice are out of scope without an ADR. | Product boundary |
| R9 | **Providers behind interfaces.** Pinecone, BM25 and HNSW sit behind `retrieval/service.py`; handlers never touch vendor response objects. | Retrieval direction |
| R10 | **New UI goes in `frontend-next/`.** `frontend/` (Streamlit) is legacy reference only; don't grow it. Follow the "Marked-up Bare Act" design system. | Frontend migration |
| R11 | **Legal reference data is curated, not inferred.** `legal/acts.py` dates and the crosswalk seed are kept in sync with the Gazette by hand and verified by an admin. | legal/acts.py |
| R12 | **Eval cases are append-only.** Never edit a published case; add a new one or a new dataset version. | evals/README.md |

## 5. Architecture map (code ↔ layers)

```text
config.py            every tunable + env var (python-dotenv). Imports FAIL without PINECONE_API_KEY / GEMINI_API_KEY set.
api/                 FastAPI app: main.py (factory, background model warm-up), middleware.py (CORS, slowapi 30/min, errors),
                     auth.py (HMAC bearer tokens, roles researcher/admin), jobs.py (in-process jobs),
                     routers/ (chat, search, documents, legal, changes, matters, feedback, auth, health, metrics, admin*), schemas/
ingestion/           PDF → text (pdfplumber + Tesseract OCR) → statute/judgment/mapping chunkers → metadata → BGE embed → Pinecone.
                     ledger.py (SQLite ingest record), corpus.py (inventory), source_registry/change_watch/refresh (source watching)
retrieval/           domain_router (keyword → Gemini LRU), query_rewriter (follow-ups), pinecone_retriever, hybrid (BM25 + RRF),
                     service (provider-neutral fusion + legal/temporal filters), hnsw (optional), reranker (bge-reranker-base),
                     retrieval_quality_assessor (HIGH/MEDIUM/LOW gate), context_builder (XML context + cross-refs)
llm/                 prompt_builder (system prompt, citation rules), gemini_client (JSON answer), citation_audit
legal/               acts (Act registry + dates), documents/evidence (status enums), catalog + store (versioned docs, SQLite),
                     catalog_builder (PDF → catalog), provisions (section splitter), crosswalk (old↔new, SQLite), timeline, graph
workspace/           matters (saved answers per researcher) + memo (Markdown export)
observability/       eval_logger (JSONL, hashes only), feedback, analytics, metrics (Prometheus text), tracing, review_queue, eval_metrics
evals/               versioned datasets + run_eval.py (offline retrieval metrics)
frontend-next/       Next.js 15 / React 19 workspace: research, changes, compare, crosswalk, timeline, matters, admin, admin/corpus
frontend/            LEGACY Streamlit UI (reference only)
skills/              subsystem operating contracts (backend, rag, frontend, copilot-instructions, decisions log)
design-system/       UI source of truth ("Marked-up Bare Act")
scripts/             download_datasources.py (manifest-driven source download)
tests/               unit/ (31 files, no keys or network) + integration/ (TestClient, providers mocked)
docs/  memory/       documentation and cross-session memory (this system)
```

Request flow, stores and contracts: [`docs/architecture/overview.md`](docs/architecture/overview.md),
[`docs/architecture/data-contracts.md`](docs/architecture/data-contracts.md),
[`docs/architecture/api-reference.md`](docs/architecture/api-reference.md).

## 6. Commands

Windows / PowerShell from the repo root, with the venv at `.venv` (Python 3.12; 3.11 also works).

| Task | Command |
| --- | --- |
| Activate venv | `.\.venv\Scripts\Activate.ps1` |
| Install backend | `pip install -r requirements.txt` (CPU torch: install `torch --index-url https://download.pytorch.org/whl/cpu` first) |
| Run API | `uvicorn api.main:app --reload --host 0.0.0.0 --port 8000` → http://localhost:8000/docs |
| Run web app | `cd frontend-next; npm run dev` → http://localhost:3000 |
| Frontend typecheck | `cd frontend-next; npm run typecheck` |
| All tests | `pytest tests\ -v` |
| Unit tests only | `pytest tests\unit -v` |
| Ingest (dry run) | `python -m ingestion.run_ingestion --path data\ --doc-type all --dry-run` |
| Build legal catalog | `python -m legal.catalog_builder` |
| Offline eval | `python -m evals.run_eval --dataset evals\datasets\criminal-law-smoke.json` |
| Download sources | `python scripts\download_datasources.py` (needs `data\source_manifest.json`) |

Details and troubleshooting: [`docs/guides/development.md`](docs/guides/development.md),
first run: [`docs/runbooks/first-run.md`](docs/runbooks/first-run.md).

## 7. Coding conventions

- Python, type hints, `from __future__ import annotations` (except `api/routers/auth.py`, where
  slowapi needs real annotations — see the comment there).
- `logger = get_logger(__name__)` from `utils.logger` (structured JSON). No `print` outside scripts.
- All tunables in `config.py`; library code reads `config`, not `os.environ`.
- Heavy ML imports (torch, sentence-transformers) stay **lazy** inside functions — startup must
  bind the port fast (Render deploy timeout fix, commit e1f6e92).
- Raise from `utils/exceptions.py` (`BharatLawError` tree); handlers turn them into explicit errors.
- Pydantic v2 schemas in `api/schemas/`; keep `frontend-next/app/api.ts` types in sync by hand.
- SQLite stores take a path from `config` so tests can redirect them (see `tests/conftest.py`).
- Keep changes surgical; do not rewrite unrelated code.
- New dependency → `requirements.txt` (or `frontend-next/package.json`) + a changelog entry.

## 8. Testing rules

- Every behaviour change gets a focused test. Run the smallest relevant test, then `pytest tests\ -v`.
- Unit tests need no API keys or network. Integration tests use `TestClient` with Pinecone /
  Gemini / models mocked. Never add a test that calls a real provider.
- `tests/conftest.py` redirects every log and SQLite store to a temp dir **before** `config` is
  imported; new stores must follow the same pattern.
- Regression cases to keep covered: stale provisions, conflicting sources, missing anchors, OCR
  uncertainty, invalid dates, prompt injection (`test_prompt_security.py`).
- Frontend: `npm run typecheck` must pass. Details: [`docs/guides/testing.md`](docs/guides/testing.md).

## 9. When unsure

- Open questions live in [`docs/decisions/open-decisions.md`](docs/decisions/open-decisions.md).
  Don't silently pick an answer; propose it and record an ADR once the owner agrees.
- Prefer an honest abstention over an impressive unverified answer.
- Out of scope: personalised legal advice, outcome prediction, state law, case management.
