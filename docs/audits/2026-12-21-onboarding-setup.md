# Audit: onboarding setup and documentation baseline

- **Date:** 2026-12-21
- **Auditor:** Claude Opus 5.5 (Claude Code)
- **Scope:** fresh clone of `Veer-Parikh/lawai-rag`, dependency install, env setup, test suite, frontend typecheck, eval runner
- **Commit / request_id:** f546b5c / none

## Questions asked

1. Do the backend and frontend dependencies install cleanly on this Windows machine?
2. Does the test suite pass on a fresh clone with placeholder keys?
3. Does the frontend typecheck?
4. Does anything the code needs fail to arrive with a clone?

## Method

- Created `.venv` with Python 3.12.10 (3.11 is not installed; `.python-version` says 3.11.9).
  Installed `torch` from the PyTorch CPU index, then `pip install -r requirements.txt`.
- `npm ci` in `frontend-next/` with Node 26.13.1 / npm 11.20.0.
- Created `.env` from `.env.example` with a generated `AUTH_SECRET` and `CORS_ORIGINS=http://localhost:3000`.
  Provider keys left as placeholders. Created `frontend-next/.env.local` with `NEXT_PUBLIC_API_URL`.
- Ran `pytest tests/ -q`, `npm run typecheck`, and `python -m evals.run_eval --dataset evals/datasets/criminal-law-smoke.json`.

## Findings

| # | Severity | Finding | Evidence |
| --- | --- | --- | --- |
| 1 | med | The `.gitignore` entry `data` is unanchored, so it also excludes `legal/data/`. `legal/data/crosswalk.json` (crosswalk seed) is missing from the repo. | `FileNotFoundError ... legal\data\crosswalk.json`. Three failures in `tests/integration/test_legal_api.py`: 136 passed, 3 failed. |
| 2 | low | `.github` is gitignored, so Copilot instructions and any CI workflow are never committed. | `.gitignore` line 2 |
| 3 | low | `google-generativeai` is end-of-life; the SDK emits a FutureWarning recommending `google-genai`. | pytest warning from `llm/gemini_client.py:15` |
| 4 | low | `config.py` uses `os.environ[...]` for both provider keys, so any import fails without `.env`, even for keyless tools. | `config.py` lines 11–12 |
| 5 | info | The eval runner needs a `--results` file. Without it, every case scores 0, and no script produces results from the live retriever. | `evals/run_eval.py` |
| 6 | info | Installed versions are well past the minimum pins: fastapi 0.168.3, pinecone 11.1.0, torch 2.16.0+cpu, numpy 1.26.4, pytest 9.2.0. | `pip freeze` |
| 7 | info | Frontend typecheck passes. | `tsc --noEmit` exit 0 |

## Actions

| Finding | Action | Status | Link |
| --- | --- | --- | --- |
| 1 | Recorded as open decision O7. Fix by anchoring `/data` in `.gitignore` and committing the seed, which the owner must supply. | open | [open-decisions](../decisions/open-decisions.md) |
| 2 | Recorded as O8 | open | same |
| 3 | Listed under "Next" in current state | open | [CURRENT_STATE](../../memory/CURRENT_STATE.md) |
| 4–5 | Documented in the development and testing guides | done | [development](../guides/development.md), [testing](../guides/testing.md) |

## Verdict

**Pass with follow-ups.** The environment installs and the code is healthy: 136 tests pass and the
frontend typechecks. The only failures come from a data file that the `.gitignore` drops, not from
a code defect. `/chat`, `/search` and ingestion were not exercised because real Pinecone and
Gemini keys are not configured.
