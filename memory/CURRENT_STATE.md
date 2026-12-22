# Current state

_Last updated: 2026-12-23 01:58 IST by Claude Opus 5.6_

## Summary

Bharat Law is being rebuilt as a library-based RAG learning project
([revamp spec](../docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md),
[roadmap](../docs/superpowers/plans/2026-12-21-revamp-roadmap.md), ADRs 0002–0012). All revamp work happens on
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
  - **corpus on D:** T3 Supreme Court 1950–2026, 38,424 judgments (22.7 GB); T2 293 Law Commission reports, three
    Standing Committee reports and the crosswalk primer (898 MB); T0 11 of 12 and T1 11 of 21 (since 2026-12-22). T4 High Courts are dry-run only (Bombay + Delhi, 2023–25: 35.4 GB).
  - Audit: [`docs/audits/2026-12-21-phase-1.md`](../docs/audits/2026-12-21-phase-1.md); dataset cards in `docs/data/`.

- **Phase 2 (chunking and indexing)** is built, reviewed and running for T0 to T2; the Supreme Court corpus is chunked, and
  being embedded:
  - 1.42M chunks from 38,568 documents (cap 3M) in `D:/bharat-law/data/chunks/v1.sqlite3`;
  - Qdrant collection `chunks_v1` behind the alias `chunks`: all of T0, T1 and T2 with text, plus the first few hundred judgments;
  - 2,363 of 2,365 sections of the six criminal Acts come first in BM25 for their own citation;
  - Audit: [`docs/audits/2026-12-22-phase-2.md`](../docs/audits/2026-12-22-phase-2.md); learn notes `docs/learn/chunking.md`,
    `docs/learn/embeddings-and-indexing.md`.

- **Phase 4 (hybrid retrieval)** is built and reviewed, before Phase 3 (ADR-0008):
  - `POST /search` returns up to five pieces of evidence with their legal status, and HIGH, MEDIUM or LOW. No LLM yet;
  - 46 of 51 smoke questions as expected;
  - p95 is about 2.4 s against a budget of 250 ms, measured while the embedding run used the CPU; almost all of it is reranking.
  - Audit: [`docs/audits/2026-12-22-phase-4.md`](../docs/audits/2026-12-22-phase-4.md); learn notes `docs/learn/hybrid-search.md`,
    `docs/learn/reranking.md`.

- **Phase 5 (query understanding)** is complete on the branch **`phase-5`**, after three reviews (on top of `t4-delhi`; not merged yet):
  - `POST /search` first decides what a question wants (nine intents) and takes one of four routes: `fast` (answered from our records in
    milliseconds, no search, no LLM), `search`, `clarify` (asks back) or `refuse`;
  - dates, courts and years in the question become filters; follow-ups in a session are rewritten by Gemini;
  - multi-query and HyDE are built but off until Phase 11 measures them;
  - an instant answer only if every word, number, date and Act of the question is accounted for; what was not understood caps the verdict at MEDIUM;
  - **lookups of old sections are MEDIUM** until an admin verifies the mapping rows they name;
  - the crosswalk seed was wrong in three ways. Our parser: 34 rows from a table of time limits, and 57 false "new" or "omitted" rows
    ("436-A" and "383-389" were not read). The source table: three misprints, corrected in
    `sources/crosswalk_tables.py`. It now has 1,496 rows; the owner's 20 sample rows did not change;
  - **sections of Acts are chosen by three signals** (reranker, what the found judgments name, agreement of the searches), because judgments use the
    words people use and Acts often do not (ADR-0011). 85 of 86 smoke questions as expected. Of 48 further questions in everyday words, 40 show an
    expected section (22 before); of the 24 set aside among them, 18 (11 before);
  - **every piece of evidence and every instant answer has numbered citations:** label, full reference, verbatim quote, PDF page, publisher, link;
  - **only the central text is the law** (ADR-0012, third review): State amendments and footnotes are not quoted, and the text decides the name of a clause;
  - instant answers p95 31 to 78 ms, always on a busy machine (budget 50 ms);
  - Audit: [`docs/audits/2026-12-22-phase-5.md`](../docs/audits/2026-12-22-phase-5.md); learn note `docs/learn/query-understanding.md`.

The old code is in `legacy/` for reference until Phase 7. The Next.js app still calls legacy endpoints.

## Local environment (this machine)

- `.venv` with Python 3.12, the package installed editable with dev extras.
- Docker Desktop; the compose stack (Qdrant, Redis, Jaeger, Prometheus, Grafana) listens on `127.0.0.1` only.
- **Disk:** C: about 73 GB free, D: about 98 GB. Docker's disk image (Qdrant's data) is in `D:/DockerDesktop` since
  2026-12-22 (Docker Desktop setting "Disk image location"); the owner has no administrator rights to compact it. `.env` sets `BL_PATHS__DATA_DIR=D:/bharat-law/data`; the SQLite
  stores stay in the repo's `data/state` (gitignored). Logs of the Phase 1 runs are in `D:/bharat-law/logs/`.
- `.env` has `BL_AUTH__SECRET`, `BL_CORS_ORIGINS` and, since 2026-12-22, `BL_GEMINI__API_KEY`. **`BL_AUTH__ADMIN_PASSWORD` is not set.**
- Gemini, free tier: `gemini-2.5-flash` works; `gemini-2.5-flash-lite` is not offered to new keys; `gemini-3.5-flash` did not answer within 20 s.
- Tesseract is not installed, so 172 Law Commission reports and 356 judgments wait for OCR (`pip install -e ".[ocr]"`).

## Verified (2026-12-22)

- `revamp` (Phase 4): `pytest` 619 passed, `pytest -m infra` 31 passed.
- `phase-5` (2026-12-23): 1,341 unit, 41 integration, 31 infra and 4 network tests pass; `ruff` and `mypy` clean.
- Fresh reviews of Phases 2, 4 and 5 found serious defects; all fixed test-first except the limitations listed in the audits. The last fixes of Phase 5,
  the choice of sections and the citations were reviewed on 2026-12-23: 4 critical and 4 important findings, all fixed. Those last fixes were checked with the reviewer's own scripts, not by another agent.

## Blockers

1. **The Supreme Court embedding run is not finished** (started 2026-12-22 about 11:50 IST, 776,211 of 1,387,139 vectors on 2026-12-23 at 01:48. **Plugged in** 18 to 27 chunks/s, under 10 on battery: about 9 h more). Log:
   `D:/bharat-law/logs/phase2-embed-t3-full.log`. If it stopped: `bash scripts/embed_t3.sh`. The index needs about 5 GB on D:
   (98 GB free). The script's free-space check still looks at C:; point it at D: once the run has ended.
2. **Owner spot check of the crosswalk:** tick the 20 rows in
   [`docs/audits/2026-12-21-crosswalk-spot-check.md`](../docs/audits/2026-12-21-crosswalk-spot-check.md).

## Next

1. When the T3 run says "all judgments are embedded": check the last `index` line has no `problems`, note the final counts in
   the audit and `docs/data/t3.md`, then merge `revamp` (Phases 2 and 4) into `main`. Then time the search on the idle CPU:
   `python -I -m bharat_law.benchmarks.smoke --repeat 3`.
2. **Merge order after the run:** `t4-delhi` into `revamp` (step 3), then `phase-5`. Start the API once after that: the corrected crosswalk
   replaces the old rows in `data/state/crosswalk.sqlite3` by itself.
3. **High Courts (T4, ADR-0009):** Delhi 2023 to 2025, criminal cases only. The code is on the branch **`t4-delhi`**, together with the
   fixed citation reader (Phase 4 audit, finding 16). **Do not merge it into `revamp` before the embedding run has ended:** the
   hourly index step loads `ingest/legal_text.py`, and its new version writes every point again. After the run:
   1. merge `t4-delhi` into `revamp`;
   2. `python -I -m bharat_law.ingest.normalize --tier t3 --refresh-citations`, then `chunk --tier t3` and `index`. No vector is
      computed again;
   3. set `BL_SOURCES__T4_COURTS=["7_26"]` and `BL_SOURCES__T4_YEARS=[2023,2024,2025]` in `.env`;
   4. `acquire --source t4` (10.6 GB), then `normalize`, `chunk` and `embed` with `--tier t4`, then `index`.
4. **Phase 3** (Qdrant benchmarks: HNSW, quantization, filters): write its detailed plan from the roadmap. It needs a few hundred
   thousand judgment vectors to be meaningful.
5. When the owner picks them up: the 11 parked downloads, [`docs/data/deferred-downloads.md`](../docs/data/deferred-downloads.md)
   (S.O. 848(E) and ten T1 Acts, including UAPA, NDPS and Arms). Nothing waits for them.
6. **Right after `phase-5` is merged:** `chunk --tier t0`, `chunk --tier t1`, `embed` for both, `index`. The live store still has the old split: CrPC 156 and 357 hold a State's amendment, and CrPC
   105-I and 265-I, IPC 171-I and Articles 239A and 371-I are hidden. Then ask for these sections. The statute mark `v3` applies to Acts only (`ingest/chunk.py::fingerprint`), so no judgment is chunked again.
   Later: read the "As on" day the official copies print (`text_as_of` is the download day today).
7. After the merge, ask the 134 questions again (`benchmarks.smoke`, `--set concept-dev`, `--set concept-held-out`): the choice of sections depends on the judgments in the index.
   Never change code because of a held-out question.
8. Phase 7: decide on multi-query. It found 22 of the 24 held-out questions instead of 19 (measured before the third review), for one Gemini call and 4 to 10 s per question.
9. Ten documents have only a home page as link (seven T1 Acts: POCSO, PMLA, IT, JJ, Dowry Prohibition, NI, CPC; committee reports 246 to 248). The owner can supply the exact links.
10. Owner: compare BNSS ss. 33(1) and 215(2) to (4) in a fresh India Code PDF; our copy lacks text the Gazette has.

## Open decisions

See [`docs/decisions/open-decisions.md`](../docs/decisions/open-decisions.md).
- O1 and O2 closed by ADR-0005. Still open: O5 (auth policy) and O6 (judgment curation).
- Closed today: O3, O4, O7, O8 and O9.
