# Open decisions

These questions are not yet decided. Don't pick an answer silently. Propose one, and once the owner
agrees, record it as an ADR and move it out of this list.

| # | Question | Source | Notes |
| --- | --- | --- | --- |
| O1 | How do we acquire India Code and e-Gazette documents, and on what refresh schedule? | Spec "Open implementation questions" | `change_watch.py` fingerprints 4 sources; there is no automated parse-and-publish step yet. Terms and rate limits must be checked first. |
| O2 | Where should original files, normalised documents, metadata and eval artifacts be stored? | Spec | Today everything is local SQLite and files under `data/` (gitignored). |
| O3 | Which HNSW engine and deployment topology? | Spec, `retrieval/hnsw.py` | The adapter exists, but `hnswlib` is not a dependency and nothing calls the adapter. |
| O4 | Which trace and metrics backend, locally and in production? | Spec | Tracing is a local OTel-shaped contract. `/metrics` serves Prometheus text. |
| O5 | What authentication, tenancy, retention and upload policy? | Spec, skills/decisions.md 2026-10-21 | Auth is demo-grade. `/chat` needs no token. |
| O6 | Which Supreme Court judgments go in the first curated set, and what is the legal-review process? | Spec | See `datasources.md` §5. |
| O7 | Should `legal/data/` (crosswalk seed) be tracked in git? | Found 2026-12-21 | The unanchored `data` entry in `.gitignore` also excludes `legal/data/`, so a fresh clone has no crosswalk seed. The likely fix is to anchor it as `/data`. |
| O8 | Should `.github/` be tracked? | Found 2026-12-21 | It is gitignored, so `copilot-instructions.md` and any CI workflow stay local. |
| O9 | When should the Streamlit `frontend/` and its `.devcontainer` (which launches Streamlit) be retired? | skills/frontend.md migration rule | Only after the Next.js flows pass the accessibility, contract and citation-display checks. |
