# AGENTS.md — Bharat Law (lawai-rag)

This is the **single source of truth for any coding assistant** (Claude Code, Codex, Copilot,
Cursor, or a human). `CLAUDE.md` and `.github/copilot-instructions.md` only point here.
If an instruction elsewhere conflicts with this file, this file wins; fix the other file.

## 1. What Bharat Law is (30 seconds)

Bharat Law is an **evidence-first India Criminal-Law Change Monitor**. It tells a lawyer what
changed in the **BNS, BNSS and BSA**, when the change took effect, which official source proves
it, and how the provision relates to the old **IPC / CrPC / Indian Evidence Act**. A secondary
public mode explains a provision in plain language without giving legal advice.

It is being rebuilt as a **library-based learning project** (ADR-0004): a FastAPI RAG backend in
`src/bharat_law` with Qdrant (dense + BM25 sparse, HNSW, quantization, pre-filters), Redis caches,
query understanding, reranking, streaming Gemini answers with guardrails and citation audit, full
OpenTelemetry/Prometheus observability, and a Next.js research workspace. The corpus grows in tiers
beyond the criminal core (ADR-0002). Phase status: [`memory/CURRENT_STATE.md`](memory/CURRENT_STATE.md);
plan: [revamp roadmap](docs/superpowers/plans/2026-12-21-revamp-roadmap.md).
**Provenance, effective dates and visible abstention matter more than fluent answers.**

Product spec: [`docs/superpowers/specs/2026-10-19-india-criminal-law-change-monitor-design.md`](docs/superpowers/specs/2026-10-19-india-criminal-law-change-monitor-design.md).
Revamp spec (how it is being rebuilt): [`docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md`](docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md).
Do not edit the spec to match code; if reality diverges, write an ADR and update derived docs.

## 2. Start-of-session protocol (do this every time)

1. Read [`memory/CURRENT_STATE.md`](memory/CURRENT_STATE.md) — what works, what's next, blockers.
2. Read the latest file in [`memory/changelog/`](memory/changelog/) — what changed most recently.
3. Skim [`docs/decisions/README.md`](docs/decisions/README.md) (ADR index) and the legacy
   decision log [`skills/decisions.md`](skills/decisions.md). Never contradict an accepted decision silently.
4. Read the current phase plan in [`docs/superpowers/plans/`](docs/superpowers/plans/) and, for the area you will
   touch, its subsystem skill: [`skills/backend.md`](skills/backend.md), [`skills/rag.md`](skills/rag.md),
   [`skills/frontend.md`](skills/frontend.md) (+ [`design-system/lawai/MASTER.md`](design-system/lawai/MASTER.md) for UI).
   They are contracts, not maps of the code; the map is §5.
5. Only then open code. [`docs/architecture/overview.md`](docs/architecture/overview.md) maps it.

## 3. End-of-session protocol (mandatory, even for small changes)

1. Append an entry to `memory/changelog/YYYY-MM-DD.md` (create today's file if absent; format in
   [`memory/README.md`](memory/README.md)). Include time (IST), agent name, what, why, files.
2. Update `memory/CURRENT_STATE.md` if status, next steps or blockers changed.
3. Architectural, product-scope, source-authority or data-contract choice → new ADR in
   `docs/decisions/` and a row in its README.
4. Systematic review or verification → a report in `docs/audits/`.
5. If you changed an endpoint, env var, store or command, update the matching doc
   ([api-reference](docs/architecture/api-reference.md), [data-contracts](docs/architecture/data-contracts.md),
   [development guide](docs/guides/development.md)) in the same change.

## 4. Non-negotiable rules

| # | Rule | Why |
| --- | --- | --- |
| R1 | **Source precedence:** Gazette / primary instrument controls legal effect → India Code controls consolidated text → MHA/PIB is explanatory → curated judgments interpret. Never cite explanatory material as authority when a primary source exists. | skills/decisions.md 2026-10-19 |
| R2 | **Never present a provision as current** without checking its effective status for the date asked. Never infer currency from similarity, ingestion order, file name or a single `current` flag. | Spec anti-goals |
| R3 | **Abstain, don't fill gaps.** Missing, conflicting, stale or out-of-scope evidence → explicit abstention / clarification. The LOW confidence tier never calls the LLM. Model memory never fills an evidence gap. | Evidence gate |
| R4 | **Citations must map to retrieved chunks** (`guardrails/output.py`). An answer that names a source, section or figure without support is withheld, not shown. Scores are retrieval signals, never "legal certainty". | ADR citation audit |
| R5 | **Privacy:** never log raw user queries or uploaded documents. Logs store SHA-256 hashes. Question text is kept only when the researcher opts in to share. | Spec observability |
| R6 | **Fail loudly.** Never swallow ingestion, retrieval, citation or telemetry failures; return explicit 4xx/5xx or abstention, never a success-shaped empty answer. | skills/backend.md |
| R7 | **Secrets stay server-side.** No keys in `frontend-next/`, no committed `.env`. Admin routes require `require_admin`. | Security |
| R8 | **Scope is bounded:** central law in tiers T0–T4 (criminal core with full temporal model; other central Acts without "in force on date" answers; explanatory material; Supreme Court; a bounded High Court subset), ≤ 3M chunks. State law, case prediction and personalised advice are out of scope without an ADR. | [ADR-0002](docs/decisions/0002-corpus-and-scope-expansion.md) |
| R9 | **Providers behind interfaces.** Qdrant (dense + BM25 sparse), Redis and Gemini sit behind `bharat_law` interfaces (`retrieval/`, `cache/`, `generation/llm.py`); handlers never touch vendor response objects. | [ADR-0003](docs/decisions/0003-qdrant-replaces-pinecone.md) |
| R10 | **UI lives only in `frontend-next/`** (Next.js). Follow the "Chandigarh" design system ([MASTER](design-system/lawai/MASTER.md)): colour says what a law is about, status is a shape with words. | [ADR-0004](docs/decisions/0004-library-based-revamp-src-layout-eval-at-end.md), [ADR-0015](docs/decisions/0015-chandigarh-design-and-ask.md) |
| R11 | **Legal reference data is curated, not inferred.** `legal/acts.py` dates and court rulings are kept in sync with the Gazette by hand; the crosswalk seed is regenerated from its source table (`python -m bharat_law.sources.crosswalk_tables`), never hand-edited, and each row is verified by an admin. | `src/bharat_law/legal/` |
| R12 | **Eval cases are append-only.** Never edit a published case; add a new one or a new dataset version. Never tune on the frozen test split. | Revamp spec §5.12 |
| R13 | **Respect source terms.** A host whose terms forbid automated extraction, or that refuses automated clients (403, bot checks), is `manual` in `sources/manifests/access.yaml`: no request ever reaches it; the owner downloads single copies by hand. Never work around a refusal, a CAPTCHA or a TLS error. User-Agent carries no project or personal identifier. | [ADR-0005](docs/decisions/0005-acquisition-contracts.md) |

## 5. Architecture map (code ↔ layers)

```text
src/bharat_law/
  core/         config.py (pydantic-settings Settings, BL_ env, get_settings, effective_config, config_hash),
                flags.py (one ablation flag per technique), logging.py (JSON + trace ids), tracing.py (setup_tracing,
                stage()), metrics.py (bl_stage_seconds, bl_stage_errors_total), clients.py (pooled Qdrant/Redis, health; refuses a Redis that writes to disk)
  generation/   llm.py (LLM protocol, LLMRequest/LLMResult, make_llm), gemini.py (google-genai, retries),
                rate_limit.py (free-tier spacing + daily budget), llm_cache.py (batch-only disk cache), stub.py,
                prompts.py (versioned; a published one never changes), stream.py (Answerer: question -> events meta, token, final or error)
  guardrails/   input.py (unreadable, personal data masked, injection wordings), injection.py (optional check by a model), output.py (what
                becomes of an answer: severe findings replace it; status notes), facts.py (sections, cases, figures, dates in a text)
  legal/        acts (Act registry + dates), documents/evidence (enums), catalog + store (versioned docs, SQLite),
                catalog_builder (PDF -> catalog), provisions (section splitter), crosswalk (old<->new, SQLite,
                seed in legal/data/crosswalk.json), timeline, graph
  sources/      registry (allowlist + access.yaml: manual-only hosts refused), http (PoliteClient), raw (immutable
                RawStore), base (adapter protocol), manifests (+ manifests/*.yaml: T0-T2 lists, watch list), t0/t1/t2,
                sc_aws/hc_aws (AWS Open Data judgments), corrections (hand-checked: pages, citations, second copies), domains, watch (change watch), crosswalk_tables (crosswalk seed)
  ingest/       documents (DocumentRecord + versioned DocumentRegistry), ledger (resumable stages), acquire (CLI),
                inbox (imports manual downloads), normalize (page-mapped text), citations, report (counts, provenance),
                chunking/ (statute hierarchy, judgment and report windows), models + parent_store (chunks and parents, SQLite),
                legal_text (BM25 normalisation), embedder (ONNX int8), vector_store (vectors by text hash), and the
                resumable stages chunk, embed, index (CLIs; index verifies, then moves the alias)
  query/        plan.py (Planner: question -> QueryPlan with a route), normalize, citations, dates, entities (what a question names), intent
                (rules, then centroids of intent_examples.yaml), transforms (follow-up rewriting, multi-query, HyDE), sessions (in memory),
                scope (law of other countries and States), own_case (is it about somebody's own case), fastpath + textdiff (answers from records, no search), types.py
  retrieval/    qdrant_store.py (collection schema, points, BM25 documents, alias), orchestrator.py (Retriever: search,
                fusion, rerank, evidence with legal status, trim, gate, cite), law_places.py (which sections are shown),
                clauses.py (sub-section, exception or explanation of some words; central text only), judgment_text.py (one judgment in
                paragraphs, for reading), references.py (numbered citations), filters.py (as_of dates), types.py
  cache/        search.py (CachedSearch: plan, stored result or search), keys.py (what must be the same for a hit), results, semantic (Redis vector
                index + guard), embedding (vectors of questions), answers (written answers), store.py (the only code that talks to Redis; outages)
  benchmarks/   cache.py (hit times, wrong hits on labelled pairs), smoke.py (86 questions against the live index; --set concept-dev: 24 in everyday words, 24 more held out),
                answers.py (the same questions answered by the real Gemini: time to the first word, what becomes of each answer),
                ann/ (study of the vector index: recall against exact search; builds only in a second, throwaway Qdrant, results in reports/ann)
  workspace/    matters (saved answers per researcher) + memo (Markdown export), feedback (reports, review queue, reviewed cases)
  api/          app.py (create_app, lifespan: tracing + clients), deps.py (settings, clients, stores), auth.py (HMAC
                tokens, researcher/admin), middleware.py (CORS, slowapi, 500 handler), jobs.py, routers/, schemas/
infra/          docker-compose.yml (Qdrant, Redis, Jaeger, Prometheus, Grafana) + their config
frontend-next/  Next.js 16 workspace: app/api.ts (typed client), _lib/ (rules without React, with tests), _components/, (workspace)/ (pages: ask,
                codes, law/[code]/[section], judgment/[id], changes, matters, admin). What is still missing is in _lib/unserved.ts
tests/          unit/ (no keys, no network, no infra) + integration/ (TestClient; `infra`-marked tests need compose)
docs/ memory/ skills/ design-system/   documentation, cross-session memory, subsystem contracts, UI system
```

Planned package (roadmap): `evals/` (Phase 10).
Request flow and stores: [`docs/architecture/overview.md`](docs/architecture/overview.md),
[`docs/architecture/data-contracts.md`](docs/architecture/data-contracts.md),
[`docs/architecture/api-reference.md`](docs/architecture/api-reference.md).

## 6. Commands

Windows / PowerShell from the repo root, with the venv at `.venv` (Python 3.12) activated
(`.\.venv\Scripts\Activate.ps1`). [`scripts/dev.ps1`](scripts/dev.ps1) wraps the common ones.

| Task | Command |
| --- | --- |
| Install (editable + dev tools) | `.\scripts\dev.ps1 install` (`pip install -e ".[dev]"`) |
| Start / stop local infra | `.\scripts\dev.ps1 up` / `.\scripts\dev.ps1 down` |
| Run API | `.\scripts\dev.ps1 api` → http://localhost:8000/docs |
| Tests (no infra) | `.\scripts\dev.ps1 test` (`pytest`) |
| Tests that need the compose stack | `.\scripts\dev.ps1 test-infra` (`pytest -m infra`) |
| Lint / types | `.\scripts\dev.ps1 lint` (`ruff check src tests`) / `.\scripts\dev.ps1 typecheck` (`mypy`) |
| Manual downloads (India Code, Gazette, …) | `python -I -m bharat_law.ingest.inbox --checklist`, then save PDFs in the inbox and run `python -I -m bharat_law.ingest.inbox` |
| Acquire / normalise / report | `python -I -m bharat_law.ingest.acquire --source t0` (`t0`–`t4`, `--dry-run`, `--limit N`) · `python -I -m bharat_law.ingest.normalize [--tier t3] [--refresh-citations]` · `python -I -m bharat_law.ingest.report --check-provenance` |
| Chunk / embed / index | `python -I -m bharat_law.ingest.chunk [--tier t0]` · `python -I -m bharat_law.ingest.embed [--tier t3] [--max-minutes M]` · `python -I -m bharat_law.ingest.index [--no-publish]` (needs the compose stack) |
| Try the search | `python -I -m bharat_law.benchmarks.smoke [--set concept-dev] [--only ID ...]` (needs the compose stack) · `POST /search` |
| Try written answers | `python -I -m bharat_law.benchmarks.answers [--set concept-dev] [--only ID ...] [--limit N]` (compose stack and Gemini key; one or two of the 200 free requests a day per answer) · `POST /chat/stream` |
| Check the caches | `python -I -m bharat_law.benchmarks.cache` (needs the compose stack) |
| Recall of the vector index | `python -I -m bharat_law.benchmarks.ann prepare`, then `… ann live --filters` (only searches; needs an idle laptop). Builds: [development guide](docs/guides/development.md#index-study-phase-3) |
| Build legal catalog | `python -I -m bharat_law.legal.catalog_builder [CODES...]` |
| Rebuild crosswalk seed | `python -m bharat_law.sources.crosswalk_tables --out src/bharat_law/legal/data/crosswalk.json` |
| Web app | `cd frontend-next; npm run dev` → http://localhost:3000 |
| Web app checks | `cd frontend-next`, then `npm run typecheck`, `npm run lint`, `npm test`, `npm run build` |
| UIs | Jaeger http://localhost:16686 · Prometheus http://localhost:9090 · Grafana http://localhost:3001 · Qdrant http://localhost:6333/dashboard |

Details and troubleshooting: [`docs/guides/development.md`](docs/guides/development.md),
first run: [`docs/runbooks/first-run.md`](docs/runbooks/first-run.md).

## 7. Coding conventions

- Python 3.12, type hints, `from __future__ import annotations` (except `api/routers/auth.py`, where
  slowapi needs real annotations). `ruff check` and `mypy` must be clean.
- All tunables are fields of `bharat_law.core.config.Settings`; library code receives a `Settings` (or a section
  of it) and never reads `os.environ`. Secrets are `SecretStr` and never appear in `effective_config()`.
- Every new technique gets a flag in `core/flags.py`, so Phase 11 can switch it off.
- Wrap every pipeline step in `with stage("<area>.<step>", **attrs):` (span + latency histogram).
- `logger = get_logger(__name__)` from `bharat_law.core.logging`. No `print` outside CLIs and scripts.
- Heavy imports (torch, onnxruntime, pdfplumber, google-genai) stay **lazy** inside functions so the API
  binds its port fast.
- Nothing CPU-bound on the event loop (embedding, reranking): use a worker pool (Phase 9 audits this).
- Pydantic v2 schemas in `api/schemas/`; keep `frontend-next/app/api.ts` types in sync by hand.
- SQLite stores take their path from `Settings` (`paths.state_dir`), so tests can redirect them.
- Read and write files as UTF-8 explicitly.
- Keep changes surgical. New dependency → `pyproject.toml` (or `frontend-next/package.json`) + a changelog entry.

## 8. Testing rules

- Every behaviour change gets a focused test, written first. Run the smallest relevant test, then `pytest`.
- Unit tests need no API keys, network or infra. Integration tests use the `client` / `settings` fixtures in
  [`tests/conftest.py`](tests/conftest.py) (stores under `tmp_path`, Qdrant/Redis pointed at a dead port, no
  Gemini key). Tests that need the compose stack are marked `@pytest.mark.infra`; tests that need the internet
  are marked `network`. Both are skipped by default.
- Never add a test that calls a real LLM provider; use `StubLLM` or a fake client.
- `tests/conftest.py` removes every `BL_*` variable before each test, and builds `Settings(_env_file=None, ...)`, so
  the owner's shell and `.env` never leak in.
- Regression cases to keep covered: stale provisions, conflicting sources, missing anchors, OCR uncertainty,
  invalid dates, prompt injection, and "302 vs 304" near-miss queries for caches.
- Frontend: `npm run typecheck`, `npm run lint`, `npm test` and `npm run build` must pass. Details: [`docs/guides/testing.md`](docs/guides/testing.md).

## 9. When unsure

- Open questions live in [`docs/decisions/open-decisions.md`](docs/decisions/open-decisions.md).
  Don't silently pick an answer; propose it and record an ADR once the owner agrees.
- Prefer an honest abstention over an impressive unverified answer.
- Out of scope: personalised legal advice, outcome prediction, state law, case management.
