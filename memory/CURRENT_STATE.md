# Current state

_Last updated: 2026-12-21 07:30 IST by Claude Opus 5.5_

## Summary

Bharat Law is a working pilot: FastAPI RAG backend (Pinecone + BGE + reranker + Gemini 2.5 Flash
with a confidence gate and citation audit), a legal reference layer (Act registry, versioned
catalog, crosswalk, timelines, change watch), a researcher workspace (matters, memo export),
admin console (corpus, ingestion, analytics, review queue), and a Next.js 15 frontend. Last code
commit: `f546b5c Improve legal research security and frontend`. The Streamlit `frontend/` is
legacy.

## Local environment (this machine)

- `.venv` with Python 3.12.10, CPU torch 2.16.0. `requirements.txt` is installed.
- `frontend-next/node_modules` is installed (Node 26.13.1). `frontend-next/.env.local` points to `http://localhost:8000`.
- `.env` exists with a generated `AUTH_SECRET` and `CORS_ORIGINS=http://localhost:3000`.
  **`PINECONE_API_KEY`, `GEMINI_API_KEY`, `ADMIN_PASSWORD` and `ADMIN_API_KEY` are still placeholders.**
- No `data/` folder: no corpus PDFs, no SQLite stores yet. Models are not downloaded yet.

## Verified (2026-12-21)

- `pytest tests/`: **136 passed, 3 failed**. The failures are in `test_legal_api.py` and are caused by the missing
  `legal/data/crosswalk.json` (see Blockers). Audit: [`docs/audits/2026-12-21-onboarding-setup.md`](../docs/audits/2026-12-21-onboarding-setup.md).
- `npm run typecheck` is clean.

## Blockers

1. **Real API keys are needed** for `/chat`, `/search`, ingestion and the Gemini router fallback.
2. **`legal/data/crosswalk.json` is missing from git** because the unanchored `data` entry in `.gitignore` drops it.
   It breaks 3 tests and leaves the crosswalk page empty on a fresh clone. The owner must supply the file (O7).
3. **Corpus**: `data/` and `data/source_manifest.json` are not in the repo, so ingestion has nothing to work on.

## Next (toward the spec's target architecture)

1. Resolve O7: anchor `/data` in `.gitignore`, commit the crosswalk seed, and get the suite to green.
2. Fill in the keys, download sources, ingest, build the catalog, then smoke-test ([first-run runbook](../docs/runbooks/first-run.md)).
3. Migrate `google-generativeai` to `google-genai` (the old SDK is end-of-life).
4. Add a corpus-wide lexical (BM25) index. Today BM25 only re-ranks Pinecone's candidates.
5. Write an eval driver that runs the live retriever and emits `--results` for `evals/run_eval.py`. Grow the reviewed eval set beyond 2 smoke cases.
6. Decide on HNSW (O3) and the trace backend (O4).
7. Move sessions, jobs and in-memory catalog state to durable storage before multi-user use.
8. Retire Streamlit and its `.devcontainer` once the Next.js flows pass their checks (O9).

## Open decisions

See [`docs/decisions/open-decisions.md`](../docs/decisions/open-decisions.md) (O1–O9).
