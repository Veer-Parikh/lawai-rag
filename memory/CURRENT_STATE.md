# Current state

_Last updated: 2026-12-21 20:35 IST by Claude Opus 5.5_

## Summary

Bharat Law is being rebuilt as a library-based RAG learning project
([revamp spec](../docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md),
[roadmap](../docs/superpowers/plans/2026-12-21-revamp-roadmap.md), ADRs 0002–0005). All revamp work happens on
one long-lived branch, **`revamp`**, merged into `main` at the end of each phase (owner's instruction). Nothing is pushed.

- **Phase 0 (foundations)** is done and merged (`528fc3c`): package, settings, tracing/metrics/logging, pooled
  clients, Gemini interface, the ported legal layer and API.
- **Phase 1 (data acquisition and normalisation)** is done, including the fixes from its final whole-branch review:
  - source adapters for T0–T4 behind an allowlist and per-host access policy (`sources/manifests/access.yaml`):
    India Code, MHA and PIB are **manual-only** (their terms or bot refusals, ADR-0005, rule R13); the owner saves
    single copies into an inbox that `python -I -m bharat_law.ingest.inbox` identifies and imports;
  - a resumable acquire runner (ledger, disk floor, safe HTTP resume), normalisation to page-mapped text with a
    hash check, citation extraction for judgments, a dataset report, and the official-source change watch
    (`GET /changes`, `/admin/sources`);
  - **corpus on D:** T3 Supreme Court 1950–2026, 38,424 judgments (22.7 GB); T2 293 Law Commission reports plus
    the crosswalk primer (840 MB). T4 High Courts are dry-run only (Bombay + Delhi, 2023–25: 35.4 GB).
  - Audit: [`docs/audits/2026-12-21-phase-1.md`](../docs/audits/2026-12-21-phase-1.md); dataset cards in `docs/data/`.

The old code is in `legacy/` for reference until Phase 7. The Next.js app still calls legacy endpoints.

## Local environment (this machine)

- `.venv` with Python 3.12, the package installed editable with dev extras.
- Docker Desktop; the compose stack (Qdrant, Redis, Jaeger, Prometheus, Grafana) listens on `127.0.0.1` only.
- **Disk:** C: about 8 GB free, D: about 168 GB. `.env` sets `BL_PATHS__DATA_DIR=D:/bharat-law/data`; the SQLite
  stores stay in the repo's `data/state` (gitignored). Logs of the Phase 1 runs are in `D:/bharat-law/logs/`.
- `.env` has `BL_AUTH__SECRET` and `BL_CORS_ORIGINS`. **`BL_GEMINI__API_KEY` and `BL_AUTH__ADMIN_PASSWORD` are not set.**
- Tesseract is not installed, so 172 Law Commission reports and 356 judgments wait for OCR (`pip install -e ".[ocr]"`).

## Verified (2026-12-21, end of Phase 1)

- `pytest`: 306 passed, 6 deselected. `pytest -m infra`: 6 passed. `ruff check src tests` and `mypy` are clean.
- `report --check-provenance` exit 0 over 38,718 documents; no hash mismatch during normalisation.
- Final whole-branch review: "with fixes", no Critical; seven Important findings plus one re-graded minor fixed
  test-first (`0284041`); the rest are deferred minors listed in the audit.

## Blockers

1. **Owner manual downloads (36):** 12 T0 (BNS, BNSS, BSA, IPC, CrPC, IEA from India Code; six Gazette
   instruments), 21 T1 Acts, 3 Standing Committee reports. Run `python -I -m bharat_law.ingest.inbox --checklist`,
   save the PDFs into `D:/bharat-law/data/inbox/`, run `python -I -m bharat_law.ingest.inbox`, then
   `acquire --source t0` / `t1` / `t2` and `normalize`. Until then the corpus has no statute text.
2. **Owner spot check of the crosswalk:** tick the 20 rows in
   [`docs/audits/2026-12-21-crosswalk-spot-check.md`](../docs/audits/2026-12-21-crosswalk-spot-check.md).
3. **Gemini free-tier key:** needed from Phase 5 onward.

## Next

1. **Phase 2, chunking, embedding and indexing**: write its detailed plan from the roadmap. It can start on
   T2/T3 text now and pick up the statutes once the inbox is filled.
2. Phases 3–11 follow the roadmap.

## Open decisions

See [`docs/decisions/open-decisions.md`](../docs/decisions/open-decisions.md).
- O1 and O2 closed by ADR-0005. Still open: O5 (auth policy) and O6 (judgment curation).
- Closed today: O3, O4, O7, O8 and O9.
