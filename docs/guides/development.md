# Development guide

## Environment

| Tool | Version used | Notes |
| --- | --- | --- |
| Python | 3.12 (`.python-version`) | venv at `.venv`; the package is installed editable from `src/` |
| Docker Desktop | 29+ with Compose v2 | Runs Qdrant, Redis, Jaeger, Prometheus, Grafana (`infra/docker-compose.yml`) |
| Node.js / npm | 22.18+ / 10+ | `frontend-next/` |
| Tesseract | optional | OCR of scanned PDFs: `pip install -e ".[ocr]"` plus the binary on PATH; without it scanned pages are marked `needs_ocr`/`partial` and retried on a later run |

The embedding model (about 34 MB, pinned revision) is downloaded from Hugging Face into `data_dir/models` on the first
`embed` run, and the reranker (about 25 MB) with the first search.

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
.\scripts\dev.ps1 install            # pip install -e ".[dev]"
Copy-Item .env.example .env          # optional: every setting has a default
cd frontend-next; npm ci; cd ..
```

Settings are described in [data contracts](../architecture/data-contracts.md#settings-and-environment-variables-coreconfigpy-template-envexample).
Nothing is required to start the API. For a stable login across restarts set `BL_AUTH__SECRET`
(`python -c "import secrets; print(secrets.token_hex(32))"`); for the admin UI set
`BL_AUTH__ADMIN_PASSWORD`; for LLM features set `BL_GEMINI__API_KEY` (free tier, see the
[revamp spec](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md) for its limits).
The frontend reads `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_JAEGER_URL` from `frontend-next/.env.local`; both have a default for this machine.

## Run

```powershell
.\scripts\dev.ps1 up       # infra: Qdrant :6333, Redis :6379, Jaeger :16686, Prometheus :9090, Grafana :3001
.\scripts\dev.ps1 api      # uvicorn bharat_law.api.app:app --reload --port 8000 → /docs
cd frontend-next; npm run dev   # web app at http://localhost:3000
.\scripts\dev.ps1 down     # stop infra (the Qdrant volume is kept)
```

## Data acquisition (Phase 1)

Set `BL_PATHS__DATA_DIR` to a disk with room (the full Supreme Court set is ~22 GB). Run the pipeline with
`python -I` (isolated mode: downloaded files never shadow modules). Details: [data sources](../data/README.md).

```powershell
python -I -m bharat_law.ingest.inbox --checklist          # what to download by hand (India Code, Gazette, ...)
python -I -m bharat_law.ingest.inbox                      # import the owner's downloads from the inbox
python -I -m bharat_law.ingest.acquire --source t0        # t0..t4; --dry-run, --limit N; resumes where it stopped
python -I -m bharat_law.ingest.normalize --tier t3        # PDF/HTML -> page-mapped text
python -I -m bharat_law.ingest.normalize --tier t3 --refresh-citations  # after a change to ingest/citations.py
python -I -m bharat_law.ingest.report --check-provenance  # exit 1 if a record's raw file or hash is wrong
python -I -m bharat_law.ingest.report --markdown          # counts per tier for the dataset cards
```

`acquire` exits 0 when everything was fetched, 2 when only manual downloads are missing, 1 on failures
(`FAILED key: reason` lines). A source answering 403 to automated clients, or whose terms forbid scraping, is
`manual` in `sources/manifests/access.yaml`; never work around it.

## Chunking and indexing (Phase 2)

Needs the compose stack for `index` only. Every command resumes where it stopped; `--tier` and `--limit N` narrow it. `index --tier` changes nothing in the
other tiers. `index --limit` withdraws a document whose text has changed and that does not get its turn, until the next run (R2).

```powershell
python -I -m bharat_law.ingest.chunk --tier t0 [--workers N]        # normalised text -> parents and chunks
python -I -m bharat_law.ingest.embed --tier t3 --max-minutes 60     # slow on a CPU; stops cleanly after about an hour
python -I -m bharat_law.ingest.index [--no-publish]                 # upsert, build HNSW, verify, move the alias
```

`bash scripts/embed_t3.sh [minutes per round] [GB free on D:]` alternates `embed` and `index` for the Supreme Court corpus (took 24 h);
stop it with Ctrl-C at any time.

`index` exits 1 and leaves the alias alone when verification fails; the problems are in the JSON it prints. Background:
[embeddings and indexing](../learn/embeddings-and-indexing.md).

## Searching (Phases 4 and 5)

```powershell
python -I -m bharat_law.benchmarks.smoke [--only ID ...] [--repeat N] [--out report.json]   # needs the compose stack
python -I -m bharat_law.benchmarks.smoke --set concept-dev                                 # 24 questions in everyday words
```

It prints the intent, the route, the evidence with its citations, the verdict and the timings for 86 questions, and exits 1 when one is not as expected. Two
of them (`talk-*`) are follow-ups and call Gemini. Run it before and after a change in `query/` or `retrieval/`. The questions are for looking at results, not for tuning (that is Phase 10 and 11).
`--set concept-held-out` asks the other 24. Look only at its totals, and never change code because of one of its questions (R12).

## Written answers (Phase 7)

```powershell
python -I -m bharat_law.benchmarks.answers [--set concept-dev] [--only ID ...] [--limit 20] [--out report.json]   # compose stack and BL_GEMINI__API_KEY
curl.exe -N -X POST http://localhost:8000/chat/stream -H "Content-Type: application/json" -d '{\"query\": \"what is anticipatory bail\"}'
```

The first command asks the real Gemini, without any cache, and prints each answer, what the check found, and the time to the search result, the first word and the end. It exits 1 if an answer failed or
was withheld, or if the p95 is above the budget. An answer costs one request of the day, a declined one two. Keep the laptop idle for figures that you want to compare.
Questions to `/chat` go to Google. What is stored, and how to switch parts off: [data contracts](../architecture/data-contracts.md), [ADR-0018](../decisions/0018-written-answers-and-guardrails.md).

## Index study (Phase 3)

How much recall, speed and memory each configuration of the vector index gives, measured on our own vectors. Plan, costs and order of the runs:
[Phase 3 plan](../superpowers/plans/2026-12-23-phase-3-ann-study.md). The full runs take hours, on an idle laptop.

```powershell
python -I -m bharat_law.benchmarks.ann prepare                 # vectors, filters and 500 queries from the SQLite stores into data_dir/ann (2.3 GB)
python -I -m bharat_law.benchmarks.ann live [--filters]        # the collection in use; it is only searched
docker compose -f infra/docker-compose.yml --profile bench up -d qdrant-bench    # a second Qdrant on :6343 for the builds
python -I -m bharat_law.benchmarks.ann qdrant --points 300000 --m 8 16 32 --ef-construct 64 128 256
pip install -e ".[bench]"                                      # faiss-cpu, only for the next line
python -I -m bharat_law.benchmarks.ann faiss --points 300000
python -I -m bharat_law.benchmarks.ann best                    # what reaches 0.95 with all vectors, cheapest first
```

Results are lines in `reports/ann/*.csv`, which the page `/admin/study` shows after the next build of the web app. A command that was stopped goes on where it was when it is started again. Close the tables in Excel first: a run that cannot write
them stops before it builds anything. Collections of the study start with `ann_` and are deleted after their last measurement. `dev.ps1 down` does not know the second Qdrant; remove it with
`docker compose -f infra/docker-compose.yml --profile bench rm -sf qdrant-bench`.

## Caching (Phase 6)

```powershell
python -I -m bharat_law.benchmarks.cache [--questions 30] [--repeat 5] [--out report.json]   # needs the compose stack; about a minute
```

It exits 1 when a question would get the answer of another one, when a stored result differs from the original, or when p95 of a hit is above 60 ms. Run it after a change in `cache/keys.py`,
and add pairs to `cache_pairs.yaml` (never change one, R12). Every change of the code, the settings or the corpus makes the stored results unreachable, so there is nothing to clear by hand.
`docker compose -f infra/docker-compose.yml restart redis` empties everything.

Two things the API cannot notice, so do not do them while it is running: `chunk` or `index` from an older checkout on the same `data/state` (it does not raise the change counter), and replacing
`data/chunks/*.sqlite3` by hand. If it happened, restart Redis.

## Everyday workflow

1. Follow the start-of-session protocol (AGENTS.md §2) and read the current phase plan.
2. Read the code and tests for the area before changing behaviour.
3. Write the failing test, make the change, run that test, then `.\scripts\dev.ps1 test`.
4. `.\scripts\dev.ps1 lint` and `.\scripts\dev.ps1 typecheck` must be clean.
5. Touching infra clients? Also run `.\scripts\dev.ps1 test-infra` with the stack up.
6. Contract change: update `src/bharat_law/api/schemas/`, `frontend-next/app/api.ts`, and
   [api-reference](../architecture/api-reference.md) together.
7. End-of-session protocol (AGENTS.md §3).

## Adding things

| To add | Touch | Don't forget |
| --- | --- | --- |
| An endpoint | `api/routers/<x>.py`, `api/schemas/`, include in `api/app.py` | `Depends(get_app_settings)`, auth dependency, explicit errors, api-reference row, integration test |
| A setting | a field on a section model in `core/config.py` | `.env.example`, data-contracts table; secrets as `SecretStr` |
| A technique | its code + a flag in `core/flags.py` | Default matches the spec; Phase 11 ablates it |
| A pipeline step | wrap it in `with stage("<area>.<step>")` | Keep vendor objects behind the package interface (R9) |
| A SQLite store | path under `settings.paths.state_dir` | Tests get `tmp_path` through the `settings` fixture |
| An Act or date | `legal/acts.py` | Cite the instrument that proves it; never infer |
| A dependency | `pyproject.toml` | Changelog entry; heavy imports stay lazy |
| A data source | a manifest in `sources/manifests/` or an adapter in `sources/`, registered in `ingest/acquire.py` | Read and record its terms in `access.yaml` first; a dataset card in `docs/data/` |
| A UI screen | `frontend-next/app/<route>/page.tsx` | design-system MASTER, evidence state visible |

## Troubleshooting

- **`ModuleNotFoundError: bharat_law`**: the package is not installed in the active venv. Run
  `.\scripts\dev.ps1 install`.
- **`/health` shows `qdrant: down` / `redis: down`**: the infra is not running (`.\scripts\dev.ps1 up`)
  or Docker Desktop is stopped. The API keeps working without them.
- **No traces in Jaeger**: check that Jaeger is up and `BL_TRACING__ENABLED` is not `false`. Spans are
  exported in batches, so wait a few seconds.
- **Prometheus target is DOWN**: the API must listen on port 8000 on the host; Prometheus reaches it
  through `host.docker.internal`.
- **Everyone was signed out after a restart**: `BL_AUTH__SECRET` is unset.
- **Admin login says 503**: `BL_AUTH__ADMIN_PASSWORD` is unset.
- **"OCR unavailable" warnings**: `pytesseract`/Pillow are not installed or the Tesseract binary is not on PATH.
- **`ManualOnlySource: indiacode.gov.in allows only single copies downloaded by hand`**: by design. Download
  the file in a browser into the inbox and run the inbox importer.
- **`index` reports `waiting_for_vectors`**: those documents are chunked but not embedded yet. Run `embed`.
- **`chunks_v1 holds <model> vectors, not <model>`**: the embedding model changed. Set a new `BL_INDEX__CORPUS_VERSION`.
- **`InsufficientDiskSpace`**: the data disk is below `BL_SOURCES__MIN_FREE_GB`; free space or move
  `BL_PATHS__DATA_DIR`. Re-running resumes.
- **A source fails with `CERTIFICATE_VERIFY_FAILED`**: the site sends an incomplete certificate chain
  (eGazette, 2026-12-21). Verification is never turned off; download that document by hand.
