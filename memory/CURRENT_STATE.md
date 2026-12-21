# Current state

_Last updated: 2026-12-21 16:10 IST by Claude Opus 5.5_

## Summary

Bharat Law is being rebuilt as a library-based RAG learning project
([revamp spec](../docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md),
[roadmap](../docs/superpowers/plans/2026-12-21-revamp-roadmap.md), ADRs 0002–0004).
**Phase 0 (foundations) is done on branch `revamp/phase-0`**, including the fixes from its final whole-branch
review. The branch is not merged or pushed yet:

- an installable `src/bharat_law` package with one `Settings` object (`BL_` env) and ablation flags;
- OpenTelemetry tracing to Jaeger, Prometheus metrics with Grafana, and JSON logs with trace ids, joined by `stage()`;
- pooled Qdrant and Redis clients with health probes, and local infra in `infra/docker-compose.yml`;
- a Gemini LLM interface (`google-genai`) with a free-tier rate limiter, a batch prompt cache and a stub;
- the legal reference layer and workspace, ported from the old code;
- a crosswalk seed rebuilt from the government correspondence table (1,421 rows, tracked in git);
- a FastAPI app serving `/health`, `/metrics`, auth, legal reference, documents, matters and admin crosswalk/catalog routes,
  with a 30/minute default rate limit and no user text in traces or logs (rule R5).

The old code is in `legacy/` for reference until Phase 7. The Next.js app still calls legacy
endpoints (`/chat`, `/search`, `/changes`, `/feedback`, most `/admin/*`), which the new API does
not serve yet.

## Local environment (this machine)

- `.venv` with Python 3.12.10, the package installed editable with dev extras (`pip install -e ".[dev]"`).
- Docker Desktop 29.9 is installed; the compose stack (Qdrant, Redis, Jaeger, Prometheus, Grafana) is running and
  listens on `127.0.0.1` only. Service URLs default to `127.0.0.1` (Windows `localhost` tries `::1` first and waits ~2 s).
- **Disk:** C: has about 7 GB free, D: about 190 GB. Phase 1 data goes to `D:/bharat-law/data`
  (`BL_PATHS__DATA_DIR`), set at the start of Phase 1.
- `.env` uses `BL_` names. It has `BL_AUTH__SECRET` and `BL_CORS_ORIGINS`.
  **`BL_GEMINI__API_KEY` and `BL_AUTH__ADMIN_PASSWORD` are not set.**
- `frontend-next/node_modules` is installed (Node 26.13.1).
- `data/raw/t0/crosswalk/` holds the crosswalk source PDF (gitignored). No corpus is downloaded yet.

## Verified (2026-12-21, end of Phase 0, after the final-review fixes)

- `pytest`: 104 passed, 6 deselected. `pytest -m infra`: 6 passed. `ruff check src tests` and `mypy` are clean.
- Final whole-branch review: "with fixes", no Critical findings. Seven findings were fixed test-first (commit
  `73b381f`); 9 minors are deferred. All are listed in the audit, with every build ruling.
- End-to-end against the live stack:
  - `/acts` and `/health` returned 200;
  - Jaeger listed `bharat-law-api` with `GET /acts`, `GET /health` and `health.check` spans;
  - Prometheus marked the target UP and returned a `health.check` series.
- Audit: [`docs/audits/2026-12-21-phase-0.md`](../docs/audits/2026-12-21-phase-0.md).

## Blockers

1. **Owner spot check of the crosswalk:** tick the 20 rows in
   [`docs/audits/2026-12-21-crosswalk-spot-check.md`](../docs/audits/2026-12-21-crosswalk-spot-check.md).
   Until then every crosswalk row stays unverified.
2. **Gemini free-tier key:** needed from Phase 5 (query understanding) onward.

## Next

1. Owner reviews and merges `revamp/phase-0` (nothing is pushed).
2. **Phase 1, data acquisition:** the detailed plan is written:
   [`2026-12-21-phase-1-data-acquisition.md`](../docs/superpowers/plans/2026-12-21-phase-1-data-acquisition.md),
   11 tasks covering T0–T3 downloads, T4 dry run, normalisation, citation extraction and the change watch.
   It waits for the owner's review, then runs inline (executing-plans) on branch `revamp/phase-1`.
3. Phases 2–11 follow the roadmap: chunking and indexing, ANN benchmarks, hybrid retrieval, query
   understanding, caching, guardrails and the `/chat` port, the frontend, latency, the golden eval,
   then ablations.

## Open decisions

See [`docs/decisions/open-decisions.md`](../docs/decisions/open-decisions.md).
- Still open: O1 (India Code / Gazette acquisition, which Phase 1 covers), O2 (storage), O5 (auth policy) and O6 (judgment curation).
- Closed today: O3, O4, O7, O8 and O9.
