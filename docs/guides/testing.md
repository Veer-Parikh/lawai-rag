# Testing guide

## Commands

```powershell
.\scripts\dev.ps1 test                       # pytest: unit + integration, no infra, no network
.\scripts\dev.ps1 test-infra                 # pytest -m infra: needs .\scripts\dev.ps1 up
pytest tests\unit -v                         # fast, no keys, no network
pytest tests\integration -v                  # FastAPI TestClient against create_app(settings)
pytest tests\unit\generation -v -k stream    # one area
.\scripts\dev.ps1 lint; .\scripts\dev.ps1 typecheck
cd frontend-next; npm run typecheck; npm run lint; npm test; npm run build
```

Markers: `infra` (needs the compose stack), `network` (needs the internet), `slow`. The default
`addopts` deselect `infra` and `network`.

## How the suite is isolated

[`tests/conftest.py`](../../tests/conftest.py):

- removes every `BL_*` environment variable before each test, so the owner's shell never leaks in;
- builds `Settings(_env_file=None, ...)`, so `.env` is never read;
- the `settings` fixture puts every SQLite store under `tmp_path`, points Qdrant and Redis at a dead
  port (`127.0.0.1:1`), sets an admin password and token secret, and has no Gemini key;
- the `client` fixture runs `create_app(settings)` in a `TestClient` (lifespan included) with the
  slowapi limiter turned off;
- a session `span_exporter` (in-memory) collects spans so tests can assert on traces.

## Rules

- Never call Gemini or any real provider in a test. Use `StubLLM` or a fake client object.
- Each behaviour change gets a focused test next to similar ones, written first.
- Legal-safety regressions to keep covered: stale or superseded provision, conflicting sources, missing
  anchor, OCR uncertainty, invalid date, unverifiable citation, prompt injection, abstention on LOW tier.
- Never write into the real `data/`: take paths from the `settings` fixture.
- Record the actual outcome (counts, failures) in the changelog entry, never "should pass".

## Map of the suite

| Area | Tests |
| --- | --- |
| Package | `unit/test_package` |
| Core | `unit/core/test_config`, `test_observability` (tracing, metrics, logging), `test_clients` |
| Generation | `unit/generation/test_llm` (stub, rate limiter, prompt cache, Gemini retries, timeouts and streaming with a fake client that fails on first iteration like google-genai), `test_gemini_http` (the real library against a small local server: quotas, wrong keys, cut replies, does a request really end), `test_prompts` (escaping; the hash of each published prompt), `test_stream` (who may write, drafts, the second look, failures, what is stored) |
| Guardrails | `unit/guardrails/test_input` (labelled questions in `fixtures/questions/guardrails.jsonl`), `test_facts` (what is read out of a text), `test_output` and `test_output_changes` (**true sentences that must pass**, and false ones; the second about what changed and since when), `unit/query/test_scope` (foreign and State law) |
| Feedback | `unit/test_feedback`, `integration/test_review_api` |
| Legal model | `unit/legal/test_legal_evidence`, `test_legal_documents`, `test_document_catalog`, `test_document_store`, `test_provisions`, `test_crosswalk_timeline`, `test_crosswalk_reseed`, `test_amendment_graph` |
| Sources | `unit/sources/test_crosswalk_tables` |
| Auth | `unit/test_auth`, `integration/test_auth_admin` |
| API | `integration/test_app_boot` (boots without infra, metrics, traces), `test_legal_api`, `test_matters_api`, `test_rate_limit`, `test_search_api`, `test_chat_api` (events, status codes, what a failure looks like), `test_privacy` (no query text in spans, access logs or error logs) |
| Index study | `unit/ann` (exact neighbours, recall, export, builds against a fake Qdrant, filters, FAISS, choice, commands). The FAISS tests are skipped without `pip install -e ".[bench]"` |
| Docs and infra config | `unit/test_readme` (README commands and links exist; no retired setup), `unit/test_compose` (ports bound to 127.0.0.1; default URLs use IPv4 loopback) |
| Caching | `unit/cache/test_keys` (labelled pairs: what may share an answer), `test_store` (outages; with a small server behind a real socket: a silent Redis, one that writes to disk, one that takes the place of another), `test_embedding`, `test_results`, `test_semantic`, `test_search` (when a stored result is used) |
| Infra (`-m infra`) | `integration/test_cache_infra` (the vector index, expiry, a lost index, more questions than connections), `integration/test_infra` (each service answers), `test_clients_infra` (health against live Qdrant and Redis), `test_ann_infra` (only against the second Qdrant, skipped while it is down) |

## Known state

The counts of the last complete run are under "Verified" in [`memory/CURRENT_STATE.md`](../../memory/CURRENT_STATE.md). The golden set and its runner are Phase 10.

A new API test takes 2 to 3 s to set up, because the Qdrant client reads the certificates of Windows at each start. The whole suite takes minutes: run its folders at the same time.
