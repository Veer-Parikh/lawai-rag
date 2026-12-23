# Current state

_Last updated: 2026-12-23 22:59 IST by Claude Opus 5.6_

## Summary

Bharat Law is being rebuilt as a library-based RAG learning project
([revamp spec](../docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md),
[roadmap](../docs/superpowers/plans/2026-12-21-revamp-roadmap.md), ADRs 0002–0015). All revamp work happens on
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
    Standing Committee reports and the crosswalk primer (898 MB); T0 11 of 12 and T1 11 of 21 (since 2026-12-22); T4 Delhi High Court 2023 to 2025, 49,730 documents (10.6 GB, since
    2026-12-23, not normalised yet).
  - Audit: [`docs/audits/2026-12-21-phase-1.md`](../docs/audits/2026-12-21-phase-1.md); dataset cards in `docs/data/`.

- **Phase 2 (chunking and indexing)** is done and merged (`2b6c4c3`, together with Phase 4). The Supreme Court run ended on 2026-12-23 at 12:23 without problems:
  - 1,418,535 chunks from 38,568 documents (cap 3M) in `D:/bharat-law/data/chunks/v1.sqlite3`, 1,387,139 of them from judgments;
  - all of them are in the Qdrant collection `chunks_v1` behind the alias `chunks`;
  - 2,364 of 2,365 sections of the six criminal Acts come first in BM25 for their own citation if only Acts are searched, 2,343 among everything;
  - Audit: [`docs/audits/2026-12-22-phase-2.md`](../docs/audits/2026-12-22-phase-2.md); learn notes `docs/learn/chunking.md`,
    `docs/learn/embeddings-and-indexing.md`.

- **Phase 4 (hybrid retrieval)** is done and merged, before Phase 3 (ADR-0008):
  - `POST /search` returns up to five pieces of evidence with their legal status, and HIGH, MEDIUM or LOW. No LLM yet;
  - 46 of 51 smoke questions as expected;
  - **too slow:** p50 0.9 s and p95 1.4 s against a budget of 250 ms (2026-12-23, mains power, other programs running; p95 2.7 s on battery). 0.8 s of it is reranking. Phase 9;
  - Audit: [`docs/audits/2026-12-22-phase-4.md`](../docs/audits/2026-12-22-phase-4.md); learn notes `docs/learn/hybrid-search.md`,
    `docs/learn/reranking.md`.

- **Phase 5 (query understanding)** is done and merged, after three reviews:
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
  - instant answers p95 31 to 96 ms, always on a busy machine (budget 50 ms);
  - Audit: [`docs/audits/2026-12-22-phase-5.md`](../docs/audits/2026-12-22-phase-5.md); learn note `docs/learn/query-understanding.md`.

- **Phase 6 (caching)** is done and merged, after two reviews and a third round on the rule for equal questions:
  - a question that was asked before is answered from Redis in 7 ms (p95) instead of about 1 s; one in slightly other words in 21 ms (budget 60 ms; on battery 57 ms);
  - what counts as the same question is strict on purpose: 0 wrong answers on 187 labelled pairs, 10 of 66 right hits. The rule of the spec gives 115 wrong ones and 51 right ones;
  - every key contains the state of the code, the settings, the corpus, the crosswalk and the day (ADR-0013). Nothing is deleted by hand;
  - no text of a question is in Redis, and a Redis that writes to a disk is refused on every connection;
  - without Redis every question is searched, as before;
  - the reply says when a result was stored (`cache`), and `fresh: true` searches again. The flag `cache.exact` waits for the written answers of Phase 7;
  - Audit: [`docs/audits/2026-12-23-phase-6.md`](../docs/audits/2026-12-23-phase-6.md); learn note `docs/learn/caching.md`.

- **Phase 8 (web app)** is ahead of its turn on the branch `phase-8-frontend-upgrade` (contains `main` up to `c93aefd`; not merged, not pushed):
  - Next.js 16.5.3, a typed client for the served API, and a new design, "Chandigarh" (ADR-0015, owner's request);
  - `/ask` is a conversation on `POST /search` with numbered sources, follow-ups and saving to a matter. Written answers wait for `/chat`;
  - every section of the six codes has a page of its own; Crosswalk, Timeline and Compare are gone, their addresses are redirected;
  - feedback, corpus, review, usage figures and evaluations say "not available yet";
  - tried in the browser only against an API with its own state folder.

The old code is in `legacy/` for reference until Phase 7.

## Local environment (this machine)

- `.venv` with Python 3.12, the package installed editable with dev extras.
- Docker Desktop; the compose stack (Qdrant, Redis, Jaeger, Prometheus, Grafana) listens on `127.0.0.1` only.
- **After a restart of the laptop** nothing starts by itself: `docker desktop start`, and a long run if one was going (they continue where they stopped). The containers come up with Docker.
- **Disk:** C: about 65 GB free, D: about 80 GB. Docker's disk image (Qdrant's data) is in `D:/DockerDesktop` since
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
- `phase-6` (2026-12-23): 1,801 unit, 44 integration, 37 infra and 4 network tests pass; `ruff` and `mypy` clean. Nobody but the author has reviewed its last changes: the final rule for equal questions
  (stricter than the one that was attacked) and the joint lookup of vectors.

## Blockers

1. **Owner spot check of the crosswalk:** tick the 20 rows in
   [`docs/audits/2026-12-21-crosswalk-spot-check.md`](../docs/audits/2026-12-21-crosswalk-spot-check.md).

## Next

1. **Chunk the Acts again:** `chunk --tier t0`, `chunk --tier t1`, `embed` for both, `index`. The live store still has the old split: CrPC 156 and 357 hold a State's amendment, and CrPC
   105-I and 265-I, IPC 171-I and Articles 239A and 371-I are hidden. Then ask for these sections. The statute mark `v3` applies to Acts only (`ingest/chunk.py::fingerprint`), so no judgment is
   chunked again by that. Later: read the "As on" day the official copies print (`text_as_of` is the download day today).
2. **Judgments with the corrected citation reader** (Phase 4 audit, finding 16): `normalize --tier t3 --refresh-citations`, `chunk --tier t3`, `index`. No vector is computed again.
3. **High Court (T4, ADR-0009):** the archives are on D: ([`docs/data/t4.md`](../docs/data/t4.md)). Set `BL_SOURCES__T4_COURTS=["7_26"]` and `BL_SOURCES__T4_YEARS=[2023,2024,2025]` in `.env`, then
   `normalize`, `chunk` and `embed` with `--tier t4` (some 250,000 chunks, about 4 hours), then `index`.
4. Ask the 134 questions again (`benchmarks.smoke`, `--set concept-dev`, `--set concept-held-out`): the choice of sections depends on the judgments in the index.
   Never change code because of a held-out question.
5. **Three other sessions** work in worktrees under `.claude/worktrees/`, on branches that start at `0eac521` (Phase 6, before its last fixes): `phase-3-ann-study` (Qdrant benchmarks),
   `phase-7-input-guardrails` and `phase-8-frontend-upgrade` (finished, has Phase 6). Merge `main` into them before they are merged.
   **Before the web app shows texts of the Acts:** `data/state/catalog.sqlite3` of the live store is empty; run `python -I -m bharat_law.legal.catalog_builder` (some 20 s).
   The button for it in the web app skips every Act, because `POST /admin/catalog/build` does not pass the documents to `build_catalog`.
6. From now on never run `chunk` or `index` from a checkout older than Phase 6: it would not tell the caches.
7. When the owner picks them up: the 11 parked downloads, [`docs/data/deferred-downloads.md`](../docs/data/deferred-downloads.md)
   (S.O. 848(E) and ten T1 Acts, including UAPA, NDPS and Arms). Nothing waits for them.
8. Phase 7: store finished answers under the plan key plus a hash of the question as typed, the prompt version and the model (flag `cache.exact`; why the typed text: ADR-0013, decision 6). Decide on multi-query. It found 22 of the 24 held-out questions instead of 19 (measured before the third review), for one Gemini call and 4 to 10 s per question.
9. Ten documents have only a home page as link (seven T1 Acts: POCSO, PMLA, IT, JJ, Dowry Prohibition, NI, CPC; committee reports 246 to 248). The owner can supply the exact links.
10. Owner: compare BNSS ss. 33(1) and 215(2) to (4) in a fresh India Code PDF; our copy lacks text the Gazette has.

## Open decisions

See [`docs/decisions/open-decisions.md`](../docs/decisions/open-decisions.md).
- O1 and O2 closed by ADR-0005. Still open: O5 (auth policy) and O6 (judgment curation).
- Closed today: O3, O4, O7, O8 and O9.
