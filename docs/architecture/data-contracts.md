# Data contracts

What is stored where, and the fields that must survive from ingestion to the answer.
Changing any of these is an ADR-level change (AGENTS.md §3).

## Settings and environment variables (`core/config.py`, template `.env.example`)

One `Settings` object holds every tunable. Environment variables use the prefix `BL_` and `__` for
nesting (`BL_QDRANT__URL` → `settings.qdrant.url`); `.env` in the working directory is read too.
Library code receives `Settings` and never reads `os.environ`. Secrets are `SecretStr`, blank values
count as unset, and secrets are excluded from `effective_config()` and `config_hash()`.
**Nothing is required to start the API.**

| Variable | Default | Purpose |
| --- | --- | --- |
| `BL_APP__ENV` | `dev` | Environment label |
| `BL_PATHS__DATA_DIR` | `data` | Corpus root (gitignored); on the owner's laptop `D:/bharat-law/data` (raw, normalized, inbox, cache below it) |
| `BL_PATHS__STATE_DIR` | `data/state` | SQLite stores below |
| `BL_GEMINI__API_KEY` | unset | Gemini key (secret). Unset → LLM features raise `LLMNotConfigured`; `/health` says `missing` |
| `BL_GEMINI__MODEL` / `BL_GEMINI__JUDGE_MODEL` | `gemini-2.5-flash` | Answer model / eval judge model |
| `BL_GEMINI__RPM` / `BL_GEMINI__RPD` | `10` / `200` | Free-tier request spacing and daily budget |
| `BL_GEMINI__TIMEOUT_S` | `60` | Per-request timeout; a timeout is retried like a 429 |
| `BL_GEMINI__API_ATTEMPTS` / `BL_GEMINI__API_WAIT_S` | `2` / `5` | While a user waits: attempts per request, and the longest wait for a free place within the requests a minute (then `busy`) |
| `BL_ANSWER__PROMPT` / `__MODEL` / `__TEMPERATURE` / `__MAX_TOKENS` | `v1` / Gemini's / `0.1` / `1024` | Writing the answer. A published prompt version never changes |
| `BL_ANSWER__THINKING_TOKENS` / `__SECOND_LOOK_TOKENS` | `0` / `512` | Thinking before an answer: none, and some if the model declined without it (flag `llm.second_look`) |
| `BL_ANSWER__FIRST_TOKEN_S` / `__TOTAL_S` | `15` / `45` | Longest wait for the first word, and for the whole answer, of each request to the model; then `timeout` |
| `BL_GEMINI__CACHE_PATH` | `data/state/llm_cache.sqlite3` | Prompt cache, batch jobs only |
| `BL_QDRANT__URL` / `BL_QDRANT__GRPC_PORT` / `BL_QDRANT__PREFER_GRPC` / `BL_QDRANT__TIMEOUT_S` | `http://127.0.0.1:6333` / `6334` / `true` / `2.0` | Vector store |
| `BL_REDIS__URL` / `BL_REDIS__MAX_CONNECTIONS` | `redis://127.0.0.1:6379/0` / `20` | Cache store and pool size |
| `BL_TRACING__ENABLED` / `BL_TRACING__OTLP_ENDPOINT` / `BL_TRACING__SERVICE_NAME` | `true` / `http://127.0.0.1:4317` / `bharat-law-api` | OTLP export to Jaeger |
| `BL_AUTH__SECRET` | unset → per-process random (restart signs everyone out) | Signs bearer tokens (secret, 64 hex chars) |
| `BL_AUTH__ADMIN_PASSWORD` | unset → admin login returns 503 | `POST /auth/admin` (secret) |
| `BL_AUTH__ADMIN_API_KEY` | unset → header auth off | Legacy `X-Admin-Key` for `/admin/*` (secret) |
| `BL_AUTH__TOKEN_TTL_HOURS` / `BL_AUTH__DEMO_LOGIN_ENABLED` | `12` / `true` | Token lifetime / one-click researcher login |
| `BL_SOURCES__USER_AGENT` | `research-crawler/1.0 (non-commercial legal research)` | Sent to every source; never a project or personal identifier |
| `BL_SOURCES__MIN_INTERVAL_S` / `BL_SOURCES__TIMEOUT_S` / `BL_SOURCES__MAX_RETRIES` | `1.0` / `60` / `3` | Per-host spacing, request timeout, retries on 429/5xx/transport errors |
| `BL_SOURCES__MIN_FREE_GB` | `10` | An acquire run stops before the data disk drops below this |
| `BL_SOURCES__HTTP_CACHE_TTL_HOURS` | `24` | JSON responses (indexes) cached in `data_dir/cache/http` |
| `BL_SOURCES__SC_YEAR_FROM` / `BL_SOURCES__SC_YEAR_TO` | `1950` / unset (this year) | Supreme Court years for T3 |
| `BL_SOURCES__T4_COURTS` / `BL_SOURCES__T4_YEARS` | `[]` / `[]` | High Court subset for T4 (court codes like `27_1`); empty = nothing |
| `BL_SOURCES__WATCH_INTERVAL_HOURS` | `0` | Scheduled change-watch checks; 0 = admin-triggered only |
| `BL_INGEST__NORMALIZE_WORKERS` / `BL_INGEST__MIN_CHARS_PER_PAGE` | `6` / `25` | Normalisation processes; a page with fewer characters counts as empty (OCR candidate) |
| `BL_CHUNKING__CHILD_TOKENS` / `__OVERLAP_TOKENS` / `__PARENT_TOKENS` | `300` / `60` / `1500` | Windows and parents for judgments and reports, in embedder tokens |
| `BL_CHUNKING__STATUTE_CHILD_TOKENS` | `400` | Longest child of a section |
| `BL_CHUNKING__BASELINE_TOKENS` / `__BASELINE_OVERLAP` | `400` / `50` | Fixed windows of the `baseline` strategy |
| `BL_EMBED__WORKERS` / `BL_EMBED__BATCH_SIZE` / `BL_EMBED__QUERY_CACHE_SIZE` | `4` / `8` / `2048` | Embedding processes, texts per batch, cached query vectors |
| `BL_INDEX__CORPUS_VERSION` / `BL_INDEX__ALIAS` / `BL_INDEX__MAX_CHUNKS` | `v1` / `chunks` / `3000000` | Collection `<alias>_<version>`, read through the alias; corpus cap (R8) |
| `BL_INDEX__UPSERT_BATCH` / `BL_INDEX__UPSERT_WORKERS` / `BL_INDEX__TIMEOUT_S` | `256` / `2` / `120` | Bulk upload |
| `BL_INDEX__HNSW_M` / `BL_INDEX__HNSW_EF_CONSTRUCT` | `32` / `256` | HNSW graph density and build effort. The next run of `ingest.index` applies a change, also to a collection that exists: Qdrant then rebuilds the whole index and answers from the old one meanwhile |
| `BL_FLAGS__INDEX__QUANTIZATION` | `turbo4` | Small copy of the vectors in memory (`none`, `int8`, `turbo4`, `binary`; [ADR-0016](../decisions/0016-vector-index-configuration.md)), the originals on the disk; applied like the graph. The search follows it too: with `none` it does not use a copy that is there |
| `BL_RETRIEVAL__PER_SEARCH` / `__CANDIDATES` / `__RERANK_TOP` | `50` / `30` / `8` | Results per search, kept after fusion, returned after reranking |
| `BL_RETRIEVAL__STATUTE_CANDIDATES` | `10` | Places among the candidates kept for Acts |
| `BL_RETRIEVAL__RRF_K` / `__DENSE_WEIGHT` / `__HNSW_EF` / `__POSTFILTER_FACTOR` | `60` / `0.5` / `256` / `5` | Fusion and search effort |
| `BL_RETRIEVAL__RESCORE` / `__OVERSAMPLING` | `true` / `2.0` | With a small copy: read the best results again from the originals, this many times as many as are asked for |
| `BL_RETRIEVAL__RERANK_MAX_TOKENS` / `__RERANK_BATCH` / `__SKIP_MARGIN` / `__SKIP_CHECK` | `256` / `8` / `0.2` / `3` | Reranking, and when to skip it |
| `BL_RETRIEVAL__MAX_EVIDENCE` / `__MAX_EXPANSIONS` / `__MAX_PER_DOCUMENT` / `__CONTEXT_TOKENS` | `5` / `3` / `2` / `2500` | Size of the evidence; expansions are successors of repealed sections, shown in addition |
| `BL_RETRIEVAL__STATUTE_EVIDENCE` | `3` | Places in the evidence kept for sections of Acts; 1 when judgments are asked for |
| `BL_RETRIEVAL__CITED_MIN` / `__LAW_AGREEMENT` | `2` / `3` | Found documents that must name a section for it to get their place; how high both searches must rank a section to agree on it |
| `BL_RETRIEVAL__THREADS` | `4` | Threads per model call |
| `BL_QUERY__MODEL` / `__LLM_TIMEOUT_S` / `__REWRITES` | Gemini's / `15` / `3` | Model and time limit for rewriting; wordings per multi-query |
| `BL_QUERY__THINKING_TOKENS` | `0` | Thinking of the model that rewrites a follow-up |
| `BL_QUERY__INTENT_LEAD` / `__SCOPE_LEAD` | `0.03` / `0.05` | How clearly an intent, or a refusal, must lead |
| `BL_QUERY__SESSION_TURNS` / `__SESSION_TTL_S` / `__MAX_SESSIONS` | `3` / `1800` / `1000` | Earlier questions kept in memory |
| `BL_REDIS__TIMEOUT_S` | `0.5` | Longest wait for Redis |
| `BL_CACHE__TTL_S` / `__VECTOR_TTL_S` / `__PAUSE_S` | `86400` / `604800` / `10` | How long results and vectors are kept; how long Redis is left alone after an outage |
| `BL_FLAGS__CACHE__SEMANTIC_THRESHOLD` / `__SEMANTIC_GUARD` | `0.95` / `wording` | When a similar question counts as the same one; `entities` is the weaker guard of the spec |
| `BL_CORS_ORIGINS` | `["http://localhost:3000"]` | JSON list of allowed origins |
| `BL_FLAGS__<AREA>__<FLAG>` | see `core/flags.py` | One switch per technique for ablations, e.g. `BL_FLAGS__RETRIEVAL__RERANK=never`, `BL_FLAGS__LLM__PROVIDER=stub` |
| `NEXT_PUBLIC_API_URL` (frontend, `.env.local`) | `http://localhost:8000` | API base URL |
| `NEXT_PUBLIC_JAEGER_URL` (frontend, `.env.local`) | `http://localhost:16686` | Where an administrator opens the trace of a question |

## Stores

| Store | Location | Owner module | Contents |
| --- | --- | --- | --- |
| Catalog | `state_dir/catalog.sqlite3` | `legal/store.py` | Versioned legal documents and provisions |
| Crosswalk | `state_dir/crosswalk.sqlite3` | `legal/crosswalk.py` | Old↔new correspondences and verification state, seeded from the committed `src/bharat_law/legal/data/crosswalk.json` |
| Workspace | `state_dir/workspace.sqlite3` | `workspace/matters.py` | Matters and saved answers per subject |
| Feedback | `state_dir/feedback.sqlite3` | `workspace/feedback.py` | Reports about answers and the review queue (below) |
| Reviewed cases | `state_dir/reviewed_cases.jsonl` | `workspace/feedback.py` | Confirmed problems as evaluation cases, append-only (below) |
| LLM prompt cache | `BL_GEMINI__CACHE_PATH` | `generation/llm_cache.py` | Batch-job responses keyed by a hash of model + prompt |
| Document registry | `state_dir/documents.sqlite3` | `ingest/documents.py` | One `DocumentRecord` per document (below) plus every version seen (`document_versions`: doc_id, sha256, raw_path, retrieved_at) |
| Stage ledger | `state_dir/ingest_ledger.sqlite3` | `ingest/ledger.py` | Per item and stage (`fetch`, `normalize`, `chunk`, `embed`, `upsert`): status, sha256 of the input, detail; makes runs resumable. `stage_changes` counts the changes per stage, for the cache. Keys: `doc_id@v1` (chunk), `doc_id@v1@<model>` (embed), `doc_id@chunks_v1` (upsert) |
| Change log | `state_dir/change_log.sqlite3` | `sources/watch.py` | One row per source check (`new`, `changed`, `unchanged`, `failed`) |
| Raw sources | `data_dir/raw/<tier>/...` | `sources/raw.py` | Downloads byte for byte, never overwritten (`name@<sha12>.ext` for new content); manual imports in `raw/<tier>/manual/<slug>.pdf`; the crosswalk PDF in `raw/t0/crosswalk/` |
| Normalised text | `data_dir/normalized/<tier>/<name>-<sha8>.txt` + `.pages.json` | `ingest/normalize.py` | UTF-8 text, pages separated by form feeds; page map with character offsets. Pages of another case in the PDF of a judgment are empty (`sources/manifests/sc_corrections.yaml`) |
| Inbox | `data_dir/inbox/` | `ingest/inbox.py` | Owner's manual downloads awaiting import; `CHECKLIST.md` lists what is missing |
| Chunks | `data_dir/chunks/<version>.sqlite3` | `ingest/parent_store.py` | Parents and chunks with their text (below) |
| Vectors | `data_dir/vectors/<model>@<revision>.sqlite3` | `ingest/vector_store.py` | Dense vectors (float32) keyed by the hash of the embedded text; reused by every collection |
| Models | `data_dir/models/` | `ingest/embedder.py` | ONNX model and tokenizer files at a pinned revision |
| Index study | `data_dir/ann/` | `benchmarks/ann/corpus.py`, `sample.py` | A copy of the vectors in the order of the index, chunk ids, filter masks and queries (Phase 3). Can be deleted; `prepare` makes it again. The results are `reports/ann/*.csv`; the page `/admin/study` reads them when the web app is built, so their columns are a contract (ADR-0021) |
| Qdrant | Docker volume `qdrant_storage` | `retrieval/qdrant_store.py`, `ingest/index.py` | Vectors and payloads, no text (below) |
| Redis | in memory, no persistence (the API checks that on every new connection), at most 256 MB | `cache/` | Caches (below) |

### Redis keys

| Key | Value | Time to live |
| --- | --- | --- |
| `bl:result:<plan key>` | `RetrievalResult` with the time it was stored, JSON, zlib | 24 h |
| `bl:answer:<key>` | a written and checked answer: `state`, `text`, `cited`, `flags`, `notices`, with the time it was stored | 24 h |
| `bl:similar:<model>:<plan key>` | hash: `guard`, `vector` (384 × float32), `result` (a plan key); indexed by `bl:similar:<model>` | 24 h |
| `bl:vector:<hash of model and text>` | float32 vector of a question | 7 days |

All names are SHA-256 hashes. The plan key covers the epoch (code, settings, state of the index, corpus, crosswalk, day) and all of the `QueryPlan` except `keys.NOT_IN_KEY`. **No text of a question is
stored,** also not in a result: reasons that quote the question are taken out before storing. New fields of the plan are part of the key by themselves.

The key of an answer covers the plan key, everything that the model reads (question as typed, sources in their order, prompt, settings) and the thinking of a second look. Not stored: answers to
personal questions, withheld answers, those from an incomplete result, those that repeat a name or a number that only the question has, and an abstention whose second look failed.

`bl_cache_requests_total{layer, result}`: `layer` is `exact` (answers), `embedding`, `retrieval` or `semantic`; `result` is `hit`, `miss`, `error` (Redis could not be used) or `not_stored` (it refused a write, or
was gone by then). The embedding layer counts texts, not calls. `bl_cache_hit_seconds{layer}` is the time from the question to a stored answer.

`/data` is gitignored (anchored), so `src/bharat_law/legal/data/` is tracked.

## Document record (`ingest/documents.py`, Phase 1)

Every acquired document has one `DocumentRecord` (frozen, validated on creation):

- Identity: `doc_id` (`indiacode:<CODE or slug>`, `gazette:<slug>`, `lci:report-<n>`, `t2:<slug>`, `sc:<stem>`,
  `hc:<court>:<stem>`), `tier` (`t0`–`t4`), `authority` (`gazette`, `india_code`, `explanatory`, `judgment`;
  must fit the tier), `doc_type`, `domain` (see `sources/domains.py`), `title`, `language`.
- Provenance (required, R1): `source_url` (https), `publisher`, `licence`, `retrieved_at` (UTC), `sha256` of the
  document's own bytes, `raw_path` (relative to `raw/`) and `raw_member` (the member name inside a tar).
- Legal time: `publication_date`, `enactment_date`, `decision_date`, `consolidated_as_of` (India Code; set only from the manifest, never inferred).
- Judgments: `court`, `case_id` (neutral citation when known), `citation`, `cited_sections`
  (`act:<CODE>:s<n>` / `act:COI:a<n>`, T3/T4 only). `act:CrPC` is the Code of 1973: sections of the Code of 1898 are left out
  ([ADR-0014](../decisions/0014-code-of-1898.md)), so a judgment decided before 1 April 1974 never has one.
- Normalisation: `text_path`, `extraction_status` (`pending`, `ok`, `ocr`, `needs_ocr`, `partial`, `failed`),
  `page_count`.
- `extra`: a whitelist (`ALLOWED_EXTRA_KEYS`) such as `attribution`, `report_number`, `item_uuid`, `cnr`,
  `judge`, `bench`. Never advocates, FIR or police-station fields, never `raw_html` (personal data).

## Source access policies (`sources/manifests/access.yaml`)

Every allowlisted host has `access` (`automated` or `manual`), `terms_url`, `terms_read`, `attribution` and a
note. A `manual` host is refused by `SourceRegistry.validate_url` before any request (India Code, MHA, PIB);
its documents come only through the inbox. Changing a host's access is an ADR-level change (ADR-0005).

## Crosswalk seed (`src/bharat_law/legal/data/crosswalk.json`)

Generated by `python -m bharat_law.sources.crosswalk_tables`; never hand-edited (R11). Top level:
`provenance` (one entry per Act pair: `pair`, `url`, `publisher`, `authority` (`explanatory`), `sha256`,
`pages`, `retrieved_at`) and `rows`. Each row: `from_code`, `from_section`, `from_heading`, `to_code`,
`to_section`, `to_heading`, `relation` (`equivalent|modified|omitted|new`), `note`. The SQLite store
adds a stable `row_id` and the admin `verified` state. Rows from a many-to-many group in the source carry
the note prefix "Grouped in source: N old / M new sections."

## Chunks and parents (`ingest/models.py`, Phase 2)

Search matches a **chunk**; an answer reads its **parent**. Ids are UUIDv5 of document, position and chunker, so a re-run
overwrites. Text lives only in the `ParentStore` (`chunks/<version>.sqlite3`), never in Qdrant.

- `Parent`: `parent_id`, `doc_id`, `anchor`, `title`, `text`, `token_count`.
- `Chunk`: `chunk_id`, `parent_id`, `doc_id`, `anchor`, `kind` (`section`, `subsection`, `proviso`, `explanation`,
  `exception`, `illustration`, `preamble`, `schedule`, `reasons`, `headnote`, `body`), `seq`, `header` (contextual header, not legal text), `text`,
  `token_count`, `chunker` (for example `statute-hierarchical-v3`), `corpus_version`, `payload`.

Anchors ([ADR-0007](../decisions/0007-indexing-contracts.md)):

| Text | Anchor |
| --- | --- |
| Section, Article | `act:BNS:s103`, `act:COI:a21`; an Act outside the T0 six uses its manifest slug as code |
| Sub-section and clauses | `act:BNS:s103(1)`, then `:prov1`, `:expl1`, `:exc1`, `:ill1` |
| Preamble, schedule | `act:<CODE>:preamble`, `act:<CODE>:sch:pg<page>` |
| Statement of Objects and Reasons (not law) | `act:<CODE>:sor:pg<page>` |
| Judgment | `<doc_id>:p<paragraph>`; `<doc_id>:pg<page>` before paragraph 1 or without numbering |
| Report | `doc:<doc_id>:p<n>` |

## Qdrant collection (`retrieval/qdrant_store.py`, Phase 2)

Collection `chunks_<corpus version>`, read through the alias `chunks`. Its metadata holds `embedder` and
`embedder_revision`. Named vectors: `dense` (384, cosine) and `bm25` (sparse, computed by Qdrant with the IDF modifier from
`bm25_text(header + text, anchor)`). The point id is the `chunk_id`. A field that does not apply is absent, not null.

| Payload field | Index | Meaning |
| --- | --- | --- |
| `tier`, `authority`, `doc_type`, `domain` | keyword | From the `DocumentRecord` |
| `act_code`, `section` | keyword | Statutes; `section` is absent for schedules |
| `effective_from`, `effective_to` | datetime | T0 Acts only, from `legal/acts.py`: the dates of the provision, not of its wording |
| `inserted_later` | none | `true` for a lettered T0 section (`65B`): added by an amendment of unknown date, so no `effective_from`. A date filter must treat it as "unknown", never as "in force" |
| `not_in_force` | none | `true` for an enacted provision that was never commenced; it then has no effective dates |
| `text_as_of` | none | Consolidated copies: the date of the copy. Not a statement that the text is in force |
| `court`, `cited_sections` | keyword | Judgments; from the record, so without sections of the Code of 1898. `act:BNS:s103(1)` is also listed as `act:BNS:s103` |
| `year` | integer | Year of the decision (judgments) or publication (reports, when known) |
| `decision_date` | none | Judgments |
| `kind` | keyword | As above |
| `doc_id` | keyword, no HNSW links | Used to replace a document's points |
| `parent_id`, `anchor`, `chunker` | none | Lead back to the `ParentStore` |

## Query plan (`query/types.py`, Phase 5)

`Planner.plan(question)` returns a `QueryPlan`; the search and the API read nothing else. `repr` and logs show only `raw_hash`.

| Field | Meaning |
| --- | --- |
| `intent`, `decided_by` | One of nine intents; decided by `rules`, by the `model` (nearest centroid) or by `default` |
| `route`, `reason` | `fast`, `search`, `clarify`, `refuse`; the reason is for the user |
| `text` | What is searched: cleaned, rewritten if it was a follow-up, without a date that became a filter |
| `entities`, `cited`, `unknown_act` | Acts, sections, dates, court, cases, legal domain |
| `filters` | For everything shown, including the legal status of the evidence |
| `search_filters` | Narrower filters (court, years) for the main search of a question about judgments |
| `variants`, `passage` | Multi-query and HyDE; search keys, never evidence |
| `steps`, `warnings` | What was changed or read, and what the user must know |
| `doubts` | What the question says and the answer does not take into account: an unclear date, a number that was not understood, how a range was read, words in another script, a follow-up that was not linked. They become the first reasons of the verdict, which is then at most `MEDIUM` |

Earlier questions of a session (`query/sessions.py`) are held in memory only and end with the process.

## Evidence (`retrieval/types.py`, Phase 4)

What an answer may cite. `status` is worked out for the day asked about (`as_of`, or today) from `legal/acts.py`:

| Status | Meaning |
| --- | --- |
| `in_force`, `partly_in_force`, `repealed`, `not_yet_in_force` | A section of one of the six dated Acts (T0) |
| `not_in_force` | The matched clauses were never commenced (BNS s. 106(2)) |
| `undated` | Inserted by an amendment whose date is not curated (IPC 498A); shown, but never as certain |
| `struck_down` | Declared void by the Supreme Court before that day (`legal.acts.RULINGS`, not complete) |
| `consolidated_text` | An Act without dated versions (T1); the note gives the date of the copy |
| `notification` | A Gazette notification, such as a commencement order |
| `judgment`, `explanatory` | Not legislation |

`wording_known` is false when the text is a copy newer than the date asked about: later amendments are not marked in it.
`court_note` is true when a note in a T1 copy says that a court struck something down. It may be about this text or about an amendment, so the verdict is
at most `MEDIUM` and the note is quoted in `notes`.

`notes` hold what a reader must know: repeal date, clauses not in force, corresponding sections and whether that mapping was
verified, that a section was shortened, that the copy also prints what some States changed for themselves, and that a clause the question names is not in the
central text. `cited_by` counts the found documents that name the section. `citation` is the number of its source.

## Citation (`retrieval/references.py`, ADR-0011, ADR-0012)

One for each piece of evidence, in its order, then further clauses the question names, then the other sources of an instant answer.

| Field | Meaning |
| --- | --- |
| `number`, `kind` | `statute`, `notification`, `judgment`, `explanatory`, `instrument` (a whole Act) or `mapping_table` |
| `label`, `text` | Short ("BNS s. 101, Exception 4"; only "BNS s. 101" if the text leaves a doubt about the clause) and in full (Act and number; or case, S.C.R., INSC, court, date). A High Court case has its number and its court in both |
| `anchor`, `quote` | What is quoted: copied from the evidence, at most 300 letters, central text only, no editors' notes. `…` at the beginning or end: the sentence goes on there. Empty if a whole document is meant, or if there is no central text to quote |
| `page` | Page of the PDF, not the printed one. Null if the quote was not found on a page with certainty |
| `source`, `url`, `file` | Publisher; where the copy was downloaded; for judgments, the PDF in that archive |
| `issued_on`, `retrieved_on`, `licence` | Published or decided; downloaded; terms |

A paragraph number is only in the label if the numbering around it is unambiguous and the same numbers do not occur again in the judgment. ", headnote" means that only the reporter's
summary has the words (Supreme Court only). The Statement of Objects and Reasons of a Bill has the kind `explanatory`. If a source record is missing, or its text cannot be read, a warning says so.

## Enumerations (`legal/evidence.py`, `legal/documents.py`)

- Status: `enacted`, `notified`, `in_force`, `superseded`, `repealed`, `unknown`.
- Source authority, highest first: `gazette`, `india_code`, `mha_explanatory`, `pib_explanatory`,
  `curated_judgment` (catalog, `legal/`). The Phase 1 document registry uses the coarser `gazette`,
  `india_code`, `explanatory`, `judgment`, with `publisher` telling MHA, PIB and the Law Commission apart.
- Crosswalk relation: `equivalent`, `modified`, `omitted`, `new`.
- Confidence tier: `HIGH`, `MEDIUM`, `LOW`.
- Feedback: `wrong_source`, `stale_status`, `missing_authority`, `poor_explanation`, `helpful`.

- State of an answer: `answered`, `abstained`, `clarify`, `refused`, `withheld`. Error kinds: see the [API reference](api-reference.md).

## Findings of the output guardrail (`guardrails/output.py`, Phase 7)

| Kind | Severe | When |
| --- | --- | --- |
| `no_citation` | yes | No valid `[n]` in the whole text |
| `unsupported_reference` | yes | A section, clause, reported case or party that is in no source and not in the question; the number of the old code under the name of the new one |
| `unsupported_figure` | yes | A term, amount, share, count or date that neither a source nor the question has |
| `wrong_status` | yes | Something repealed, struck down or never commenced is called the law, or something in force is called repealed; a wrong day of commencement or repeal; a rule that never commenced is given without saying so |
| `personal_conclusion` | yes | Advice, or what will happen to the person who asks |
| `leak` | yes | Eight words in a row from our instructions, except those that they ask the answer to say |
| `only_in_question` | no | It repeats a section, a case or a figure of the question that no source has |
| `wrong_source` | no | The source cited beside it does not have the section or figure, another one does |
| `unsupported_act`, `uncited`, `misquote`, `not_the_law`, `unknown_currency`, `unknown_citation`, `markup` | no | An Act that no source names; a paragraph without a source; quotation marks around other words (removed); "the Act provides" with a judgment as the source; "in force" for a text without dates; `[9]` of 5 sources (removed); links and HTML (removed) |

## Feedback and reviewed cases (`workspace/feedback.py`, Phase 7)

One table `feedback`: the report as JSON (`kind`, `query_hash`, `sources`, `tier`, `state`, `model`, `prompt_version`, `config_hash`, and only if shared `question`, `answer`, `comment`), `status`
(null for praise), the decision (`reviewer_note`, expected anchors, `must_abstain`, who, when) and `case_id`, `case_json` once it is a case.

A line of `reviewed_cases.jsonl` is one JSON object: `id` (`review-<12 hex>`), `category` (`source-priority`, `temporal`, `citation`, `explanation`), `question`, `expected_anchors`, `must_abstain`
(never both), `provenance` (how and when it was reported, who reviewed it, the note). The database decides which cases there are; a line that is missing in the file is added with the next one, a last
line that was cut off is written again, and a file that cannot be read, or in which a case was changed, stops every promotion (500). Append-only (R12). Phase 10 reads them into a versioned dataset.
