# API reference

The live OpenAPI schema is at `http://localhost:8000/docs` (Swagger) and `/redoc`. This table is
the map for agents. Keep it in sync when you add or change a route (AGENTS.md §3).

Auth column: **public** = no token; **signed in** = any bearer token (`require_principal`);
**admin** = admin bearer token or `X-Admin-Key` (`require_admin`). The rate limit is 30 requests a minute per client IP (slowapi).

| Method | Path | Auth | Router | Purpose |
| --- | --- | --- | --- | --- |
| GET | `/health` | public | health | Liveness + dependency check |
| POST | `/auth/demo` | public | auth | One-click researcher session (if `DEMO_LOGIN_ENABLED`) |
| POST | `/auth/admin` | public | auth | Admin session from `ADMIN_PASSWORD` |
| GET | `/auth/me` | signed in | auth | Current session |
| POST | `/chat` | public | chat | Full RAG answer with sources, citations, tier (body: `query`, `domain?`, `top_k`, `session_id?`, `as_of?`) |
| GET | `/search` | public | search | Retrieval only, no LLM (`q`, `domain`, `top_k`) |
| POST | `/feedback` | signed in | feedback | Rate an answer; problem reports enter the review queue |
| GET | `/documents` | public | documents | Document versions in the legal catalog |
| GET | `/documents/{document_id}` | public | documents | One document summary |
| GET | `/documents/{from_id}/compare/{to_id}` | public | documents | Provision-level diff between versions |
| GET | `/acts` | public | legal | Acts in scope with status and dates |
| GET | `/crosswalk` | public | legal | Old↔new section correspondences (search/filter) |
| GET | `/provisions/{code}/{section}` | public | legal | Provision text from the catalog |
| GET | `/timeline/{code}/{section}` | public | legal | Dated history of one provision |
| GET | `/changes` | public | changes | Researcher change feed |
| GET/POST | `/matters` | signed in | matters | List / create matters |
| GET/PATCH/DELETE | `/matters/{id}` | signed in | matters | One matter (scoped to the token subject) |
| POST | `/matters/{id}/entries` | signed in | matters | Save an answer or note |
| PATCH/DELETE | `/matters/{id}/entries/{entry_id}` | signed in | matters | Edit / remove an entry |
| GET | `/matters/{id}/memo.md` | signed in | matters | Markdown research memo |
| GET | `/metrics` | public (hidden from schema) | metrics | Prometheus text |
| POST | `/admin/ingest` | admin | admin | Ingest a file/folder inside `DATA_DIR` (background job) |
| GET | `/admin/ingest/status/{job_id}` | admin | admin | Job progress |
| GET | `/admin/ingest/jobs` | admin | admin | Jobs since API start |
| GET | `/admin/corpus` | admin | admin | Files, provenance, ingest status, history |
| POST | `/admin/corpus/upload` | admin | admin | Upload a PDF into a corpus folder |
| GET | `/admin/analytics?days=14` | admin | admin | Usage, quality, latency, feedback |
| GET | `/admin/index` | admin | admin | Pinecone vector counts per namespace |
| PATCH | `/admin/crosswalk/{row_id}` | admin | admin_legal | Mark a crosswalk row verified / edit |
| POST/GET | `/admin/catalog/build` | admin | admin_legal | Start / poll a catalog build from corpus PDFs |
| GET | `/admin/sources` | admin | changes | Watched sources and their last outcome |
| POST | `/admin/sources/check` | admin | changes | Run a source check now |
| GET | `/admin/review` | admin | admin_review | Review queue |
| PATCH | `/admin/review/{item_id}` | admin | admin_review | Triage an item |
| POST | `/admin/review/{item_id}/promote` | admin | admin_review | Promote to a reviewed eval case |
| GET | `/admin/evals` | admin | admin_review | Eval datasets the queue feeds |

The frontend client for all of these is `frontend-next/app/api.ts`. Its TypeScript types mirror
`api/schemas/*.py` by hand, so update both together.
