# Phase 5: Query Understanding Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read what a question names and wants, answer pure lookups at once without search or LLM, and rewrite follow-ups.

**Architecture:** `Planner.plan(text)` cleans the question, reads dates, provisions, courts and case citations, decides the
intent (rules, then nearest centroid) and returns a `QueryPlan` with a route: `fast`, `search`, `clarify` or `refuse`.
`Retriever.retrieve(plan)` follows the route. The fast path falls back to the search whenever it is not sure.

**Tech Stack:** regular expressions, `difflib`, the ONNX embedder already in use, `google-genai` through `generation/llm.py`. No new
dependency.

**Spec:** [revamp design](../specs/2026-12-21-rag-learning-revamp-design.md) §5.7; [roadmap](2026-12-21-revamp-roadmap.md), Phase 5.

**Branch:** `phase-5`, on top of `t4-delhi`. It reaches `revamp` after the T3 embedding run ends.

## Global Constraints

- Rules R1–R13 of `AGENTS.md`. Most relevant: R2 (status is checked for the date asked), R3 (abstain; model memory never fills a gap),
  R5 (no question text in logs, spans, `repr` or on disk), R6 (a failed rewrite is visible), R9 (LLM behind `generation/llm.py`).
- Fast path p95 ≤ 50 ms, no vector search, no LLM. Multi-query makes 3 rewrites. Multi-query and HyDE default to off.
- Text an LLM wrote is used only to search. It is never evidence, and never adds a section number or an Act.
- Unit tests need no network, keys or infra.

## Decisions made while planning (ADR-0010)

1. **The fast path reads the chunk store,** not the legal catalog. The catalog in `state_dir` is empty until an admin builds it; the
   chunk store has the Gazette and India Code copies with dates, and `build_evidence` already labels them.
2. **A lookup is fast only if every other word of the question occurs in the section shown.** "s. 438 CrPC anticipatory bail"
   searches, because the section never says "anticipatory".
3. **Mapping answers are at most MEDIUM** until an admin has verified the crosswalk rows: the table is explanatory (R1, R11).
4. **Dates become a filter only if they name one legal position.** "In 2024" spans 1 July 2024: no filter, and a warning.
5. **Courts and years narrow only the main search of a `case_law` question.** The extra search among the Acts stays, so the law is
   still shown.
6. **Out of scope needs two signs:** the centroid says so, and no legal word occurs. A wrong refusal is worse than a useless search,
   which the gate stops anyway.
7. **Advice questions are searched,** with a notice that this is general information.

## Review Focus

- A follow-up without a session, or with Gemini down: ask back, never guess what "that" is.
- A rewrite that names a section nobody typed ("and under the BNS?" → "BNS 103"): rejected.
- "Was IPC 302 in force in 2024": both answers are true; the date is asked for.
- "IPC 302 vs 304": two sections of one Act; no word diff that suggests one replaced the other.
- A question with a section and a real question around it ("is bail possible for a woman under section 437 CrPC"): search, not a template.

---

### Task 1: Clean text, dates, entities

**Files:** Create `query/normalize.py`, `query/dates.py`, `query/entities.py`; modify `query/citations.py`; tests
`tests/unit/query/test_{normalize,dates,entities}.py`, fixture `tests/fixtures/questions/entities.jsonl`.

**Produces:** `clean(text) -> str` (NFKC, quotes, dashes, digits, spaces); `standard(text) -> str` (also `u/s` → `section`, `I.P.C.` → `IPC`);
`read_dates(text, today) -> Dates(start, end, phrases, problem, rest)` with `as_of(today)`; `Citations` gains `acts` and `rest`;
`read_entities(text, today) -> Entities(provisions, unknown_act, acts, dates, court, cases, domain, words, bare_section)`.

- [ ] Tests: every alias of `ingest.citations.ACT_ALIASES` is read by the query reader too; day-first dates; "before the BNS"; "31 June 2024";
  "in 2024"; future dates; several dates; "302 vs 304" stay apart; precision and recall 1.0 on the fixture list.

### Task 2: Intent

**Files:** Create `query/intent.py`, `query/intent_examples.yaml`; tests `test_intent.py`, `tests/integration/test_intent_model.py`,
fixture `tests/fixtures/questions/intents.jsonl` (not the examples).

**Produces:** `Intent` (nine values); `by_rules(entities, text, filters, has_history) -> Intent | None`;
`IntentModel(embed).classify(vector) -> (Intent, margin)`.

### Task 3: Fast path

**Files:** Create `query/fastpath.py`, `query/textdiff.py`; modify `retrieval/{evidence,types}.py`, `legal/acts.py`; tests `test_fastpath.py`,
`test_textdiff.py`.

**Produces:** `Statement(text, sources)`, `DiffPart(op, text)`, `Answer(kind, statements, diff)` in `retrieval/types.py`;
`fast_answer(plan, store, crosswalk, settings, spec, today) -> Fast | None`.

- [ ] Tests: lookup, repealed with successor, dated lookup, clause that never commenced, struck down, inserted later; mapping both ways, omitted,
  new, unverified → MEDIUM; compare with and without a mapping; Act-level dates; unsure → `None`.

### Task 4: LLM transforms and sessions

**Files:** Create `query/transforms.py`, `query/sessions.py`; tests `test_transforms.py`, `test_sessions.py`.

**Produces:** `rewrite_followup(llm, model, history, text)`, `multi_query(...)`, `hypothetical_passage(...)`; `Sessions.history(id)`, `.add(id, question)`.

- [ ] Tests: a rewrite that adds a number or an Act is refused; empty, overlong and non-JSON replies; time-out; sessions expire, are capped and never
  written to disk.

### Task 5: Planner, orchestrator, API

**Files:** Create `query/plan.py`; modify `query/types.py`, `retrieval/orchestrator.py`, `api/{app,deps}.py`, `api/routers/search.py`,
`api/schemas/search.py`, `core/{config,flags}.py`, `benchmarks/smoke.py`, `smoke_queries.yaml`; tests `test_plan.py`, `test_orchestrator.py`,
`test_search_api.py`, `test_privacy.py`.

**Produces:** `Planner.plan(text, *, filters, session) -> QueryPlan`; `RetrievalResult.route` and `.answer`; `POST /search` takes `session_id` and
returns `plan`, `route`, `answer`.

### Task 6: Verify and document

- [ ] Smoke run with intents, routes and fast-path p95; a few real Gemini calls; independent review; ADR-0010, `docs/learn/query-understanding.md`,
  API reference, data contracts, audit, changelog, `CURRENT_STATE.md`.
