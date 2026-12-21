# Testing guide

## Commands

```powershell
pytest tests\ -v                    # everything (CI parity)
pytest tests\unit -v                # fast, no keys, no network
pytest tests\integration -v         # FastAPI TestClient, providers mocked
pytest tests\unit\test_hybrid_retrieval.py -v -k rrf   # one area
python -m evals.run_eval --dataset evals\datasets\criminal-law-smoke.json
cd frontend-next; npm run typecheck
```

## How the suite is isolated

`tests/conftest.py` runs **before** `config` is imported. It points every JSONL log and SQLite
store at a fresh temp directory and disables the slowapi limiter. A session-scoped `client`
fixture wraps `api.main.app`. Fixtures `sample_statute_pages` and `sample_judgment_pages` provide
small inline PDF-page dicts.

`config.py` still requires `PINECONE_API_KEY` and `GEMINI_API_KEY` to **exist**. Placeholders from
`.env.example` are fine because tests never call the real providers.

## Rules

- Never call Pinecone, Gemini, or download models in a test. Mock at the module boundary the
  router imports (for example `api.routers.chat.retrieve`, `api.routers.chat.generate_answer`).
- Each behaviour change gets a focused test next to similar ones (`tests/unit/test_<module>.py`).
- Legal-safety regressions to keep covered: stale or superseded provision, conflicting sources,
  missing anchor, OCR uncertainty, invalid date, unverifiable citation, prompt injection,
  abstention on LOW tier.
- A new store must be redirected in `conftest.py`, or tests will write into the real `data/`.
- Record the actual test outcome (counts, failures) in the changelog entry, never "should pass".

## Map of the suite

| Area | Tests |
| --- | --- |
| Ingestion | `test_statute_chunker`, `test_judgment_chunker`, `test_metadata_builder`, `test_ingestion_ledger`, `test_run_ingestion_ledger`, `test_corpus`, `test_source_registry`, `test_change_watch`, `test_refresh` |
| Retrieval | `test_bm25`, `test_hybrid_retrieval`, `test_hnsw`, `test_retrieval_service`, `test_retrieval_quality_assessor`, `test_domain_router` |
| LLM safety | `test_citation_audit`, `test_citation_validation`, `test_prompt_security` |
| Legal model | `test_legal_evidence`, `test_legal_documents`, `test_document_catalog`, `test_document_store`, `test_provisions`, `test_crosswalk_timeline`, `test_amendment_graph` |
| Observability / evals | `test_tracing`, `test_metrics`, `test_analytics`, `test_eval_metrics`, `test_eval_runner` |
| Auth | `test_auth`, integration `test_auth_admin` |
| API | integration `test_chat_endpoint`, `test_legal_api`, `test_changes_api`, `test_matters_api`, `test_review_api` |

## Known state (2026-12-21)

- `pytest tests\ -v`: 136 passed, 3 failed. All 3 failures are in `tests/integration/test_legal_api.py`
  (crosswalk search, timeline predecessor, admin verify). They need `legal/data/crosswalk.json`, which is
  not in git (open decision O7). They are not a code regression.
- `python -m evals.run_eval` scores each case against a `--results` JSON
  (`{case_id: {retrieved_ids: [...], abstained: bool}}`). Without that file every case reports
  recall 0 and fails, by design. No script yet produces `--results` from the live retriever.

`test.py` at the repo root is a manual import-timing probe, not part of the suite.
