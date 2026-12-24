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
| GET | `/metrics` | public (hidden from schema) | metrics | Prometheus text (`bl_stage_seconds`, `bl_stage_errors_total`, `bl_cache_requests_total`, `bl_cache_hit_seconds`) |
| POST | `/auth/demo` | public | auth | One-click researcher session (403 if `BL_AUTH__DEMO_LOGIN_ENABLED=false`) |
| POST | `/auth/admin` | public | auth | Admin session from `BL_AUTH__ADMIN_PASSWORD` (503 if unset, 401 if wrong) |
| GET | `/auth/me` | signed in | auth | Current session |
| GET | `/acts` | public | legal | Acts in scope with status, dates and catalog build time |
| GET | `/crosswalk` | public | legal | Old↔new section correspondences (`q`, `code`, `relation`), with a source note |
| GET | `/provisions/{code}/{section}` | public | legal | Provision text from the catalog |
| GET | `/timeline/{code}/{section}` | public | legal | Dated history of one provision (`on` = status on that date; below) |
| POST | `/search` | public | search | Understands a question, then answers it from the records or returns evidence (below). An LLM is used only to rewrite follow-ups. 422 for an empty, broken or over-long (2,000 characters) question, an unknown filter or a future `as_of`; 503 with the reason when Qdrant, the index or the chunk store is missing |
| GET | `/documents` | public | documents | Document versions in the legal catalog |
| GET | `/documents/{document_id}` | public | documents | One document summary |
| GET | `/documents/{from_document_id}/compare/{to_document_id}` | public | documents | Provision-level diff between versions |
| GET | `/judgments/{doc_id}` | public | judgments | One judgment to read, in numbered paragraphs (below). 404 for what a search cannot find either (a second copy, a case outside the scope), 422 for a name that is no judgment, 503 when the corpus or this text cannot be read |
| GET / POST | `/matters` | signed in | matters | List / create matters |
| GET / PATCH / DELETE | `/matters/{matter_id}` | signed in | matters | One matter (scoped to the token subject) |
| POST | `/matters/{matter_id}/entries` | signed in | matters | Save an answer or note |
| PATCH / DELETE | `/matters/{matter_id}/entries/{entry_id}` | signed in | matters | Edit / remove an entry |
| GET | `/matters/{matter_id}/memo.md` | signed in | matters | Markdown research memo |
| PATCH | `/admin/crosswalk/{row_id}` | admin | admin_legal | Mark a crosswalk row verified |
| GET | `/admin/cache` | admin | admin_cache | What the caches did since the service started: `since`, `ttl_s`, `vector_ttl_s`, `layers` (`layer`: `retrieval`, `semantic`, `exact` for written answers, `embedding`; `on`, `hits`, `misses`, `errors`, `not_stored`, `mean_hit_ms`: null without a hit, and always for `exact` and `embedding`) |
| POST / GET | `/admin/catalog/build` | admin | admin_legal | Start / poll a catalog build (prefers the registry's India Code copies) |
| GET | `/changes?limit=` | public | changes | New and changed official sources, newest first (`limit` 1–200, default 50) |
| GET | `/admin/sources` | admin | changes | Watched sources (from `sources/manifests/watch.yaml`) with last check and last change, the sources not watched and why, `interval_hours` (`BL_SOURCES__WATCH_INTERVAL_HOURS`, 0 = admin-triggered only) and the latest check job |
| POST | `/admin/sources/check` | admin | changes | Start a source check job (`{"source_ids": [...]}` optional; 400 for an unwatched id, 409 while one runs) |

### `POST /search`

`POST`, so that no question ends up in a URL (rule R5). Body: `query`; `filters` (all optional: `tiers`, `authorities`, `doc_types`,
`domains`, `act_codes`, `sections`, `courts`, `cited_sections`, `year_from`, `year_to`, `as_of`); `session_id` (optional, 16 to 64 letters,
digits, `-` or `_`; a new random UUID for each conversation, needed for follow-ups); `debug` (adds `lists`: what each search returned);
`fresh` (search again instead of using a stored result, and replace it).

```json
{"query": "punishment for murder", "filters": {"as_of": "2020-01-01"}}
```

| Field | Meaning |
| --- | --- |
| `route` | `fast` (answered from the records), `search`, `clarify` (ask the user; the question is in `gate.reasons`) or `refuse` (not about law) |
| `plan` | How the question was read: `intent`, `decided_by` (`rules`, `model`, `default`), `text` (what was searched), `provisions`, `acts`, `court`, `cases`, `domain`, `as_of`, `filters` (of the main search), `steps` (`name`, `detail`). Show it, so that the user can correct it |
| `answer` | Only for `fast`, else null: `kind`, `statements` (`text`, `sources`, `citations`: numbers), `diff` (`op`: `same`, `added`, `removed`; `text`). Written from templates, not by an LLM |
| `gate` | `tier` (`HIGH`, `MEDIUM`, `LOW`), `reasons`, `top_score`. `LOW` means: do not answer from this |
| `evidence` | 5 items as a rule. The section that replaced a repealed one is added, so it can be 8 or more. Each has: `anchor`, `title`, `text`, `doc_id`, `authority`, `status`, `score` (null if no search found it), `tokens`, `matched`, `notes`, `relation` (`successor` or null), `successor_of`, `wording_known`, `court_note`, `also_in`, `trimmed`, `cited_by` (found documents that name the section), `citation` (a number) |
| `citations` | The numbered sources, first those of the evidence; if the question names several clauses of a section, the further ones have a citation of their own: `number`, `kind`, `label`, `text`, `anchor`, `quote`, `page`, `source`, `url`, `file`, `issued_on`, `retrieved_on`, `licence`; see [data contracts](data-contracts.md) |
| `candidates` | The 8 best chunks after reranking: `anchor`, `doc_id`, `score`, `stage` |
| `cache` | Null if this question was searched. Else `layer` (`retrieval`: read the same way; `semantic`: the same question in slightly other words), `age_s`, `similarity` (only `semantic`). `timings_ms` then has only `total` |
| `reranked`, `warnings`, `timings_ms`, `config_hash`, `corpus_version` | How the result was made. Show `warnings`: something was left out (a section for which there was no room, a source without a record, a page that could not be read) |

`status` is one of `in_force`, `partly_in_force`, `not_in_force`, `not_yet_in_force`, `repealed`, `undated`, `struck_down`, `consolidated_text`,
`notification`, `judgment`, `explanatory`; see [data contracts](data-contracts.md).

**Traces:** a request may bring a `traceparent` header (W3C Trace Context); the service then records its steps under that name. The web app sends one with each
search, so that an administrator can open the trace of a question in Jaeger.

### `GET /timeline/{code}/{section}` and `GET /provisions/{code}/{section}`

`status` follows the rule that gives the evidence of a search its status (`retrieval/evidence.py`, `legal_status`), so the page of a section and an answer cannot disagree:
`in_force`, `partly_in_force`, `not_in_force`, `not_yet_in_force`, `repealed`, `struck_down`, or `undated` when a section was inserted or taken out on a day that is not recorded.
`gone` is what the official copy says of a section that was repealed before its Act ("Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31."), else null.

The timeline also has `status_notes` (the reasons, with dates as `YYYY-MM-DD`) and `events`. A ruling of the Supreme Court is an event of the kind `struck_down` or `narrowed`, and its
`document_id` can be read with `/judgments/{doc_id}`. The rulings are curated by hand in `legal/acts.py` (R11) and are **not a complete list**. `/provisions` gives the status of today only.

### `GET /judgments/{doc_id}`

`doc_id` is that of the evidence, `sc:2024_1_114_139` or `hc:7_26:DLHC010863282025_1_2025-11-06`. Fields: `doc_id`, `title`, `court`, `citation`, `case_id`, `decided_on`,
`judge`, `cited_sections` (anchors such as `act:IPC:s302`), `source`, `url`, `file` (the PDF where `url` is an archive), `licence`, `retrieved_on`,
`unmarked_headnote` (true for a judgment from the law report in which the end of the editors' summary was not recognised, about 90: its beginning may not be the
words of the court) and `passages`:

| Field | Meaning |
| --- | --- |
| `anchor` | `p12` for paragraph 12, `pg3` for page 3 before the first number. `{doc_id}:{anchor}` is the `anchor` of the evidence. A page can have two: the end of the headnote and the beginning of the judgment |
| `paragraph` | As printed; null in the headnote, before the first number, and in judgments without numbers |
| `page` | Of the PDF, where the passage begins |
| `headnote` | Written by the editors of the law report, not by the court. Never quote it as the judgment |
| `text` | With the line breaks of the PDF, without margin letters and running heads |

**Not served yet** (the frontend shows them as "not available yet" and does not call them): `/chat` (Phase 7),
`/feedback` and `/admin/review*` (Phase 7), `/admin/analytics` and `/admin/evals` (Phases 9 and 10), and
`/admin/ingest*` and `/admin/corpus*`, which no phase of the roadmap builds yet.

The frontend client is `frontend-next/app/api.ts`. Its TypeScript types mirror
`src/bharat_law/api/schemas/*.py` by hand, so update both together.
