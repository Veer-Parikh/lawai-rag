# Current state

_Last updated: 2026-12-24 23:05 IST by Claude Opus 5.6_

## Summary

Bharat Law is being rebuilt as a library-based RAG learning project
([revamp spec](../docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md),
[roadmap](../docs/superpowers/plans/2026-12-21-revamp-roadmap.md), ADRs 0002–0021). All revamp work happens on
one long-lived branch, **`revamp`**, merged into `main` at the end of each phase (owner's instruction). `main` was pushed to GitHub on 2026-12-24 with Phases 1, 2, 4, 5, 6 and 8 (owner's request). The data refresh and Phase 3 were also pushed to main on 2026-12-24. Phases 7 and 8 are finished on their own branches and wait for the owner; what GitHub has of these two branches is older.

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
    2026-12-23).
  - Audit: [`docs/audits/2026-12-21-phase-1.md`](../docs/audits/2026-12-21-phase-1.md); dataset cards in `docs/data/`.

- **Phase 2 (chunking and indexing)** is done and merged (`2b6c4c3`, together with Phase 4). The Supreme Court run ended on 2026-12-23 at 12:23 without problems:
  - **since the data refresh of 2026-12-24:** 1,727,743 chunks from 70,575 documents (cap 3M) in `D:/bharat-law/data/chunks/v1.sqlite3`: the Acts and reports, 38,405 judgments of the
    Supreme Court and 32,023 criminal ones of the Delhi High Court (2023 to 2025). All of them are in the Qdrant collection `chunks_v1` behind the alias `chunks`.
    Audit: [`docs/audits/2026-12-24-data-refresh.md`](../docs/audits/2026-12-24-data-refresh.md);
  - 2,364 of 2,365 sections of the six criminal Acts come first in BM25 for their own citation if only Acts are searched, 2,343 among everything;
  - Audit: [`docs/audits/2026-12-22-phase-2.md`](../docs/audits/2026-12-22-phase-2.md); learn notes `docs/learn/chunking.md`,
    `docs/learn/embeddings-and-indexing.md`.

- **Phase 3 (vector index study)** is done and merged (2026-12-24, ADR-0016):
  - the index in use had never been measured. It found 88.8 of 100 true neighbours; the target is 95;
  - 9 graphs, 5 kinds of copies and 8 FAISS indexes were compared with 300,000 vectors, the two best with all of them;
  - `chunks_v1` now has a denser graph (`m` 32, `ef_construct` 256), 4-bit copies of the vectors in memory (TurboQuant) and `hnsw_ef` 256: **97.2 of 100** in the live collection, with 720 MB instead of 2.9 GB read by a search;
  - a run of `ingest.index` applies the index settings to a live collection, builds the graph once after a bulk write, and leaves a collection alone that belongs to another data folder;
  - **code older than 7ec656b must not search the live index:** it uses the copies without rescoring and finds about 87 of 100, without an error;
  - Audit: [`docs/audits/2026-12-24-phase-3.md`](../docs/audits/2026-12-24-phase-3.md); learn notes `docs/learn/ann.md`, `docs/learn/quantization.md`.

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
    expected section (22 before); of the 24 set aside among them, 18 (11 before). **With all judgments in the index it is less: 38 of 48, 17 of the 24 set aside.** More judgments
    use the same words, and take the places of those that name the section (audit of the data refresh). For Phase 7 (multi-query) and Phase 10 (a larger set of questions);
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
  - the reply says when a result was stored (`cache`), and `fresh: true` searches again. Written answers are stored since Phase 7 (`cache.exact`);
  - Audit: [`docs/audits/2026-12-23-phase-6.md`](../docs/audits/2026-12-23-phase-6.md); learn note `docs/learn/caching.md`.

- **Phase 7 (written answers, streaming, guardrails)** is done on the branch `phase-7-input-guardrails`, **not merged yet** (2026-12-24):
  - `POST /chat/stream` sends the sources, then a draft while Gemini writes it, and at the end one checked answer or one error. `POST /chat` gives the same as one JSON body;
  - nobody is answered from the model's memory: LOW never reaches it, a section, case or figure that no source has withholds the answer, and our records say what is in force (ADR-0018);
  - the input guardrail stands in front of `/search` and `/chat`: personal numbers are masked before anything copies the question, wordings of prompt injection are refused;
  - a model that declines is asked once more with time to think;
  - **first word after 3.5 s at the median, 6.8 s at p95** on a quiet laptop (budget 1.5 s; 20 answers, evening of 2026-12-24); 2.7 and 17 s in the afternoon. The search is 0.7 s of it, the rest is Google's free tier. Questions
    about what changed mostly need the second look and 5 to 8 s;
  - multi-query stays off: 42 instead of 37 of 48 questions show an expected section, for 1.3 s more (p95 9.7 s) and twice the requests. Phase 11 can try it only after a weak first search;
  - feedback and the review queue (`POST /feedback`, `/admin/review`) are ported; confirmed reports become lines of `reviewed_cases.jsonl` for Phase 10;
  - `legacy/` is deleted. It is in the git history before 2026-12-24;
  - three rounds of independent reviews. The last one found that the fixes of the second withheld right answers; those are fixed (597 sentences: 140 withheld, now 22), but only the author has looked at these last fixes;
  - **limits:** the check of the answer compares words, not meanings, and more expressions will not help (ADR-0018); every question to `/chat` goes to Google's free tier (personal numbers masked, names not);
  - Audit: [`docs/audits/2026-12-24-phase-7.md`](../docs/audits/2026-12-24-phase-7.md); learn notes `docs/learn/streaming.md`, `docs/learn/guardrails.md`.

- **Phase 8 (web app)** is done on the branch `phase-8-frontend-upgrade`, **not merged yet** (2026-12-24). Its first part, the design and the pages of the codes, is in `main`:
  - Next.js 16.5.3, a typed client for the served API, and a design of its own, "Chandigarh" (ADR-0015, owner's request);
  - `/ask` is a conversation on `POST /chat/stream`: the sources first, then a draft that says that it is one, then the checked text (ADR-0020). Filters, "How this was found", feedback,
    saving to a matter;
  - a page for every section of the six codes and for every judgment (ADR-0019), old and new law side by side, two versions of one Act;
  - for administrators: the state of the service, the caches, the crosswalk, the review queue, the study of the index (ADR-0021), what the corpus has and how a document gets in;
  - **not there:** usage figures (Phase 9, Grafana), evaluations (Phase 10), and starting corpus jobs from the browser (open decision O10);
  - **not tried:** Firefox, Safari, a screen reader, a real printer;
  - Audit: [`docs/audits/2026-12-24-phase-8.md`](../docs/audits/2026-12-24-phase-8.md).

## Local environment (this machine)

- `.venv` with Python 3.12, the package installed editable with dev extras.
- Docker Desktop; the compose stack (Qdrant, Redis, Jaeger, Prometheus, Grafana) listens on `127.0.0.1` only.
- **After a restart of the laptop** nothing starts by itself: `docker desktop start`, and a long run if one was going (they continue where they stopped). The containers come up with Docker.
- **Disk:** C: about 50 GB free, D: about 75 GB. Docker's disk image (Qdrant's data) is in `D:/DockerDesktop` since
  2026-12-22 (Docker Desktop setting "Disk image location"); the owner has no administrator rights to compact it. `.env` sets `BL_PATHS__DATA_DIR=D:/bharat-law/data`; the SQLite
  stores stay in the repo's `data/state` (gitignored). Logs of the Phase 1 runs are in `D:/bharat-law/logs/`.
- `.env` has `BL_AUTH__SECRET`, `BL_CORS_ORIGINS` and, since 2026-12-22, `BL_GEMINI__API_KEY`. **`BL_AUTH__ADMIN_PASSWORD` is not set.**
- Gemini, free tier: `gemini-2.5-flash` works; `gemini-2.5-flash-lite` is not offered to new keys; `gemini-3.5-flash` did not answer within 20 s.
- Tesseract is not installed, so 172 Law Commission reports and 356 judgments wait for OCR (`pip install -e ".[ocr]"`).

## Verified

- `revamp` (Phase 4): `pytest` 619 passed, `pytest -m infra` 31 passed.
- `phase-5` (2026-12-23): 1,341 unit, 41 integration, 31 infra and 4 network tests pass; `ruff` and `mypy` clean.
- Fresh reviews of Phases 2, 4 and 5 found serious defects; all fixed test-first except the limitations listed in the audits. The last fixes of Phase 5,
  the choice of sections and the citations were reviewed on 2026-12-23: 4 critical and 4 important findings, all fixed. Those last fixes were checked with the reviewer's own scripts, not by another agent.
- `phase-6` (2026-12-23): 1,801 unit, 44 integration, 37 infra and 4 network tests pass; `ruff` and `mypy` clean. Nobody but the author has reviewed its last changes: the final rule for equal questions
  (stricter than the one that was attacked) and the joint lookup of vectors.
- `phase-3-ann-study` (2026-12-24): 2,215 unit and integration tests pass, and 56 infra tests. Two of the cache tests among those fail now and then while the laptop is busy (Redis gets 0.5 s to answer; seen three times, passed when repeated); `ruff` and `mypy` clean. Three independent reviews; the live index measured after the switch.
- `phase-7-input-guardrails` (2026-12-24, with `main` at b5836a4): 3,950 unit and integration tests pass, and 44 infra tests (12 skipped: the Qdrant of the index study was not running); `ruff` and `mypy` clean. The network tests were not run. Smoke sets on the live index: 85 of 86 and 19 of 24, as before. Three rounds of reviews; the fixes of the last one were checked with the reviewers' scripts, not by another agent.
- `data-refresh` (2026-12-24): 2,010 unit and integration, 42 infra and 4 network tests pass; `ruff` and `mypy` clean. The live index was checked by `index` itself, by questions through the API and with the 134 trial questions.

- `phase-8-frontend-upgrade` (2026-12-24, with `main` and Phase 7 in it): 3,719 unit, 121 integration and 44 infra tests pass (12 of the index study skipped, they need a second Qdrant); `ruff` and `mypy` clean; 198 tests of the web app,
  types, lint and build clean. Every page tried in the production build. One independent review; the corrected legal statuses and the print came after it.

## Blockers

1. **Owner spot check of the crosswalk:** tick the 20 rows in
   [`docs/audits/2026-12-21-crosswalk-spot-check.md`](../docs/audits/2026-12-21-crosswalk-spot-check.md).

## Next

1. **Merge Phase 7** (`phase-7-input-guardrails`; the owner decides). It contains `main`. What GitHub has of this branch (`f2c223e`) is older than its second review.
   **Then merge Phase 8** (`phase-8-frontend-upgrade`), which contains both `main` and Phase 7 and needs its routes. Or merge Phase 8 alone: it brings Phase 7 with it.
   Before the web app is used with `main`: set `BL_AUTH__ADMIN_PASSWORD` in `.env` if the administration is wanted.
2. The choice of sections with the full corpus, once there is a larger set of questions (Phase 10). A limit of 2 to 4 chunks per judgment in the reranker's pool was tried: better on one set, worse on
   the other, not adopted. Never change code because of a held-out question.
3. **30 or more Supreme Court judgments are missing:** they are the second case in the PDF of another one ([`docs/data/t3.md`](../docs/data/t3.md), ADR-0017). Give them records of their own.
4. Never run `normalize`, `chunk` or `index` from a checkout older than the data refresh: it would undo the corrections, cut headnotes by the old rule or not tell the caches.
5. When the owner picks them up: the 11 parked downloads, [`docs/data/deferred-downloads.md`](../docs/data/deferred-downloads.md)
   (S.O. 848(E) and ten T1 Acts, including UAPA, NDPS and Arms). Nothing waits for them.
6. Ten documents have only a home page as link (seven T1 Acts: POCSO, PMLA, IT, JJ, Dowry Prohibition, NI, CPC; committee reports 246 to 248). The owner can supply the exact links.
7. Owner: compare BNSS ss. 33(1) and 215(2) to (4) in a fresh India Code PDF; our copy lacks text the Gazette has.
8. Stay on Qdrant 1.20.4, or repeat the index study after an upgrade: 1.21 builds large graphs with another algorithm (ADR-0016).
9. Later: read the "As on" day the official copies print (`text_as_of` is the download day today). OCR, once Tesseract is installed: 172 reports, 356 Supreme Court and 50 Delhi judgments.

## Open decisions

See [`docs/decisions/open-decisions.md`](../docs/decisions/open-decisions.md).
- O1 and O2 closed by ADR-0005. Still open: O5 (auth policy), O6 (judgment curation) and O10 (are corpus jobs ever started from the browser? Proposal: no).
- Closed today: O3, O4, O7, O8 and O9.
