# Data contracts

What is stored where, and the fields that must survive from ingestion to the answer.
Changing any of these is an ADR-level change (AGENTS.md §3).

## Environment variables (`config.py`, template `.env.example`)

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `PINECONE_API_KEY` | **yes** — `config` import raises `KeyError` without it | — | Pinecone Serverless |
| `GEMINI_API_KEY` | **yes** — same | — | Gemini 2.5 Flash |
| `PINECONE_INDEX` / `PINECONE_CLOUD` / `PINECONE_REGION` | no | `bharat-law` / `aws` / `us-east-1` | Index location |
| `ADMIN_API_KEY` | no | empty (header auth disabled) | Legacy `X-Admin-Key` for `/admin/*` |
| `AUTH_SECRET` | recommended | per-process random (restart signs everyone out) | Signs bearer tokens; 64 hex chars |
| `ADMIN_PASSWORD` | for admin UI | empty (admin login disabled) | `POST /auth/admin` |
| `AUTH_TOKEN_TTL_HOURS` | no | `12` | Token lifetime |
| `DEMO_LOGIN_ENABLED` | no | `true` | One-click researcher login |
| `CORS_ORIGINS` | no | `*` | Comma-separated origins |
| `DATA_DIR` | no | `data` | Corpus root (gitignored) |
| `EVAL_LOG_PATH` / `FEEDBACK_LOG_PATH` | no | `observability/eval.jsonl` / `observability/feedback.jsonl` | JSONL logs |
| `CATALOG_PATH`, `CROSSWALK_PATH`, `CHANGE_LOG_PATH`, `SOURCE_SNAPSHOT_PATH`, `WORKSPACE_PATH`, `REVIEW_QUEUE_PATH`, `INGESTION_LEDGER_PATH` | no | `data/*.sqlite3` | SQLite stores below |
| `REVIEWED_EVAL_DATASET` | no | `evals/datasets/reviewed-cases.json` | Promoted review-queue cases |
| `CHANGE_WATCH_INTERVAL_HOURS` | no | `0` (off) | Periodic source watch |
| `NEXT_PUBLIC_API_URL` (frontend, `.env.local`) | no | `http://localhost:8000` | API base URL |

## Stores

| Store | Default path | Owner module | Contents |
| --- | --- | --- | --- |
| Pinecone index | `bharat-law` | `ingestion/pinecone_uploader.py`, `retrieval/pinecone_retriever.py` | 768-d BGE vectors + chunk metadata, one namespace per domain |
| Catalog | `data/catalog.sqlite3` | `legal/store.py` | Versioned legal documents and provisions |
| Crosswalk | `data/crosswalk.sqlite3` | `legal/crosswalk.py` | Old↔new correspondences, verification state; seeded from `legal/data/crosswalk.json` |
| Change log | `data/change_log.sqlite3` | `ingestion/change_watch.py` | Source watch outcomes and corpus uploads |
| Source snapshots | `data/source_refresh.sqlite3` | `ingestion/refresh.py` | Fingerprints of fetched sources |
| Ingestion ledger | `data/ingestion_ledger.sqlite3` | `ingestion/ledger.py` | Every file ingestion attempt and result |
| Workspace | `data/workspace.sqlite3` | `workspace/matters.py` | Matters and saved answers per subject |
| Review queue | `data/review_queue.sqlite3` | `observability/review_queue.py` | Problem reports and triage state |
| Eval log | `observability/eval.jsonl` | `observability/eval_logger.py` | Per-request metrics, **query hash only** |
| Feedback log | `observability/feedback.jsonl` | `observability/feedback.py` | Feedback category keyed by query hash |
| Source manifest | `data/source_manifest.json` | `scripts/download_datasources.py` | Download list; each file gets a `<file>.metadata.json` provenance sidecar |

`data/` is gitignored and so are **all directories named `data`** (the `.gitignore` entry is
unanchored), which includes `legal/data/`. See the gap note in `memory/CURRENT_STATE.md`.

## Pinecone namespaces (`config.py`)

`statutes-criminal`, `statutes-civil`, `statutes-economic`, `statutes-family`,
`statutes-constitutional`, `judgments-all`, `mappings`, `misc`. Domain → namespaces is
`DOMAIN_TO_NAMESPACES`; `general` searches all of them.

## Chunk metadata (`ingestion/metadata_builder.py`)

Identity and position: `chunk_id` (UUIDv5 of DATA_DIR-relative path + index), `chunk_index`,
`total_chunks`, `namespace`, `domain`, `doc_type`, `source_file`.

Provenance (must survive to `/chat` `sources[]`): `document_id`, `document_hash`, `source_url`,
`publisher`, `source_authority`, `retrieved_at`, `language`, `extraction_status`, `page_anchor`.

Legal time and status: `publication_date`, `effective_date`, `effective_until`, `legal_status`,
`conflict_state`, `year`, `amendment_year`.

Statute fields: `act_name`, `chapter`, `section_number`, `section_heading`, `cross_references`.
Judgment fields: `case_name`, `citation`, `bench`, `is_headnote`, `subject_tags`.
Mapping fields: `mapping_description`.

## Enumerations (`legal/evidence.py`, `legal/documents.py`)

- Status: `enacted`, `notified`, `in_force`, `superseded`, `repealed`, `unknown`.
- Source authority, highest first: `gazette`, `india_code`, `mha_explanatory`, `pib_explanatory`,
  `curated_judgment`.
- Crosswalk relation: `equivalent`, `modified`, `omitted`, `new`.
- Confidence tier: `HIGH`, `MEDIUM`, `LOW`.
- Feedback: `wrong_source`, `stale_status`, `missing_authority`, `poor_explanation`, `helpful`.

## Eval case (`evals/datasets/*.json`)

`id`, `category`, `question`, `jurisdiction`, optional `as_of`, `expected_source_ids`,
`expected_anchors`, `must_abstain`. Append-only (R12).
