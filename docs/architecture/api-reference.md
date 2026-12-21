# API reference

The live OpenAPI schema is at `http://localhost:8000/docs` (Swagger) and `/redoc`. This table is the
map for agents and lists only the routes the new API (`bharat_law.api.app`) serves. Keep it in sync
when you add or change a route (AGENTS.md §3).

Auth column: **public** = no token; **signed in** = any bearer token (`require_principal`);
**admin** = admin bearer token or `X-Admin-Key` (`require_admin`). Default rate limit: 30 requests a
minute per client IP on every route (slowapi, applied by the app-wide `enforce_default_limit` dependency; a
429 past it). `POST /auth/admin` is limited to 5 a minute. `/health` and `/metrics` are exempt, so health
checks and Prometheus scrapes never use up a client's budget.

| Method | Path | Auth | Router | Purpose |
| --- | --- | --- | --- | --- |
| GET | `/health` | public | health | `{status, version, config_hash, dependencies: {qdrant, redis, gemini}}`. Always 200 while the process is up. |
| GET | `/metrics` | public (hidden from schema) | metrics | Prometheus text (`bl_stage_seconds`, `bl_stage_errors_total`) |
| POST | `/auth/demo` | public | auth | One-click researcher session (403 if `BL_AUTH__DEMO_LOGIN_ENABLED=false`) |
| POST | `/auth/admin` | public | auth | Admin session from `BL_AUTH__ADMIN_PASSWORD` (503 if unset, 401 if wrong) |
| GET | `/auth/me` | signed in | auth | Current session |
| GET | `/acts` | public | legal | Acts in scope with status, dates and catalog build time |
| GET | `/crosswalk` | public | legal | Old↔new section correspondences (`q`, `code`, `relation`), with a source note |
| GET | `/provisions/{code}/{section}` | public | legal | Provision text from the catalog |
| GET | `/timeline/{code}/{section}` | public | legal | Dated history of one provision (`on` = status on that date) |
| GET | `/documents` | public | documents | Document versions in the legal catalog |
| GET | `/documents/{document_id}` | public | documents | One document summary |
| GET | `/documents/{from_document_id}/compare/{to_document_id}` | public | documents | Provision-level diff between versions |
| GET / POST | `/matters` | signed in | matters | List / create matters |
| GET / PATCH / DELETE | `/matters/{matter_id}` | signed in | matters | One matter (scoped to the token subject) |
| POST | `/matters/{matter_id}/entries` | signed in | matters | Save an answer or note |
| PATCH / DELETE | `/matters/{matter_id}/entries/{entry_id}` | signed in | matters | Edit / remove an entry |
| GET | `/matters/{matter_id}/memo.md` | signed in | matters | Markdown research memo |
| PATCH | `/admin/crosswalk/{row_id}` | admin | admin_legal | Mark a crosswalk row verified |
| POST / GET | `/admin/catalog/build` | admin | admin_legal | Start / poll a catalog build (prefers the registry's India Code copies) |
| GET | `/changes?limit=` | public | changes | New and changed official sources, newest first (`limit` 1–200, default 50) |
| GET | `/admin/sources` | admin | changes | Watched sources (from `sources/manifests/watch.yaml`) with last check and last change, the sources not watched and why, `interval_hours` (`BL_SOURCES__WATCH_INTERVAL_HOURS`, 0 = admin-triggered only) and the latest check job |
| POST | `/admin/sources/check` | admin | changes | Start a source check job (`{"source_ids": [...]}` optional; 400 for an unwatched id, 409 while one runs) |

**Not served yet** (legacy routes the frontend still calls): `/chat` and `/search` (Phase 7),
`/feedback`, `/admin/ingest*`, `/admin/corpus*`, `/admin/analytics`, `/admin/index`,
`/admin/review*`, `/admin/evals` (ported or replaced in Phases 7 and 10).

The frontend client is `frontend-next/app/api.ts`. Its TypeScript types mirror
`src/bharat_law/api/schemas/*.py` by hand, so update both together.
