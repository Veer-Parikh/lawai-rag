# Open decisions

These questions are not yet decided. Don't pick an answer silently. Propose one, and once the owner
agrees, record it as an ADR and move it out of this list.

| # | Question | Source | Notes |
| --- | --- | --- | --- |
| O1 | How do we acquire India Code and e-Gazette documents, and on what refresh schedule? | Spec "Open implementation questions" | **Closed 2026-12-21 by [ADR-0005](0005-acquisition-contracts.md):** India Code (and MHA, PIB) are manual-only: the owner downloads single copies into the inbox; eGazette instruments too (postback search, TLS chain). The change watch polls automated hosts only, on demand or every `BL_SOURCES__WATCH_INTERVAL_HOURS`. |
| O2 | Where should original files, normalised documents, metadata and eval artifacts be stored? | Spec | **Closed 2026-12-21 by [ADR-0005](0005-acquisition-contracts.md):** immutable raw files and normalised text under `BL_PATHS__DATA_DIR` (D: on this laptop), the document registry, ledger and change log in `state_dir` SQLite. Eval artifacts: Phase 10. |
| O3 | Which HNSW engine and deployment topology? | Spec, `retrieval/hnsw.py` | **Closed 2026-12-21 by [ADR-0003](0003-qdrant-replaces-pinecone.md):** Qdrant in Docker; FAISS for benchmarks only. |
| O4 | Which trace and metrics backend, locally and in production? | Spec | **Closed 2026-12-21 by [ADR-0003](0003-qdrant-replaces-pinecone.md):** OpenTelemetry → Jaeger, Prometheus → Grafana, all local. |
| O5 | What authentication, tenancy, retention and upload policy? | Spec, skills/decisions.md 2026-10-21 | Auth is demo-grade. `/chat` needs no token. |
| O6 | Which Supreme Court judgments go in the first curated set, and what is the legal-review process? | Spec | See `datasources.md` §5. |
| O7 | Should `legal/data/` (crosswalk seed) be tracked in git? | Found 2026-12-21 | **Closed 2026-12-21 by [ADR-0004](0004-library-based-revamp-src-layout-eval-at-end.md):** `.gitignore` anchors `/data`; the seed is rebuilt and tracked at `src/bharat_law/legal/data/crosswalk.json`. |
| O8 | Should `.github/` be tracked? | Found 2026-12-21 | **Closed 2026-12-21 by [ADR-0004](0004-library-based-revamp-src-layout-eval-at-end.md):** `.github/` is tracked. |
| O9 | When should the Streamlit `frontend/` and its `.devcontainer` (which launches Streamlit) be retired? | skills/frontend.md migration rule | **Closed 2026-12-21 by [ADR-0004](0004-library-based-revamp-src-layout-eval-at-end.md):** Streamlit moved to `legacy/frontend/`, `.devcontainer` deleted. |
| O10 | Which phase builds the routes for managing the corpus from the admin pages (list, upload, ingest, jobs), or do the commands stay the only way? | Found 2026-12-24, Phase 8 | The roadmap asks Phase 8 for a page with "corpus and indexing jobs", but no phase has a task for its backend. `/admin/corpus` says what is searched and shows the commands, which is right either way. Proposal: the commands stay the only way. A run takes minutes to hours of the whole laptop, half of the sources are saved by hand anyway (R13), and an upload would need rules for who may add a source (R1). |
