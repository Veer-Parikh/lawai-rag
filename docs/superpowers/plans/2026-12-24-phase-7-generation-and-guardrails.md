# Phase 7: Generation, Streaming and Guardrails Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Write an answer from the evidence, stream it, check it before it counts, and never let model memory, a repealed section or a foreign instruction pass as Indian law.

**Architecture:** `Answerer` (`generation/stream.py`) stands on top of `CachedSearch`: input guardrail, search, then a written answer from the numbered sources, or none. It yields
typed events; the API turns them into Server-Sent Events (`POST /chat/stream`) or one JSON body (`POST /chat`). Tokens are a draft. The output guardrail reads the whole text, and only the
`final` event is the answer.

**Tech Stack:** `google-genai`, FastAPI's own `EventSourceResponse`, Redis through `cache/store.py`. No new dependency.

**Spec:** [revamp design](../specs/2026-12-21-rag-learning-revamp-design.md) §5.10, §5.11, §5.13, §5.14; [roadmap](2026-12-21-revamp-roadmap.md), Phase 7; [ADR-0013](../../decisions/0013-caching.md), decision 6.

**Branch:** `phase-7-input-guardrails` (its first commit is the input guardrail, task 3 of the roadmap). Execution: native, with an independent review at the end.

## Global Constraints

- R3: the tier LOW never calls the LLM. Model memory never fills a gap. R4: every citation maps to a source that was retrieved. R2: nothing repealed is called current.
- R5: no question, answer or part of one in a log, a trace or a file. R6: an outage is an `error` event or a 503, never an empty or cut answer that looks complete.
- SSE events: `meta`, `token`, `final`, `error`. Time to first token ≤ 1.5 s and full answer ≤ 6 s (p95, targets).
- Tunables are fields of `Settings`; no test calls a real LLM; unit tests need no network, key or infra.
- The Phase 3 benchmark runs on this laptop: only single test files at low priority until it is finished.

## Decisions made while planning (ADR-0018)

1. **Plain text with `[n]`, not JSON.** The legacy prompt asked for JSON, which cannot be shown while it is being written. The numbers are those of `RetrievalResult.citations`, so a citation is
   checked by looking it up.
2. **Two kinds of findings.** *Severe* ones replace the text: no citation at all, a section or case that is in no source, a repealed section called current, a conclusion about the person who asks,
   a leaked instruction. *Others* are repaired or shown beside the answer.
3. **A fixed sentence for "not in the sources".** The model writes it alone; it is held back while it streams, and becomes an abstention.
4. **What the law's status is, code says.** The `notices` of the final event come from the evidence, whatever the model wrote.
5. **Answers are stored under** the plan key, a hash of the question as typed (masked), prompt version and model. Not stored: answers to personal questions, withheld ones, and those from partial results.
6. **One LLM client per process**, so one rate limiter counts all calls.
7. **`personal` replaces the advice rules of Phase 5** (`_ADVICE`, `_POLITE`): one list instead of two.
8. **Foreign and State law** are refused by the planner when nothing of the central law is named, and are a doubt otherwise.
9. **Multi-query stays off:** 4 to 10 s per question do not fit into 1.5 s to the first token. Phase 11 measures it.
10. **Not ported from `legacy/`:** usage analytics (Prometheus has the figures), ingestion and uploads over HTTP (the CLIs replaced them), the dataset list (Phase 10).

**What came out differently** (2026-12-24; reasons in [ADR-0018](../../decisions/0018-written-answers-and-guardrails.md) and the [audit](../../audits/2026-12-24-phase-7.md)):

- Decision 5: the key also has every word that the model reads (sources, notices, doubts), not only the question.
- Decision 9 was a guess from old times. Multi-query was measured in this phase, see the audit.
- New: a model that declines is asked once more with time to think (`llm.second_look`).
- Task 1: more kinds of failure than planned (`quota`, `busy`, `unavailable`, `not_configured`, `incomplete`, `timeout`, `internal`).
- Task 3: `OutputGuard` reads the sources once, while the model writes; `check_output` stays as a short form. The kinds of findings are more than in the table below; the list that counts is in the
  [data contracts](../../architecture/data-contracts.md).
- Task 4: the rules for somebody's own case have a file of their own (`query/own_case.py`).

## Review Focus

- The provider stops in the middle (token limit, safety filter, dropped connection): an `error` event, never half an answer as `final`.
- The user closes the page while the answer is written: the request to Gemini ends too.
- The question asks about a day in the past: "is in force" must not be taken from that day for today, nor the other way round.
- A judgment in the sources contains an instruction or a tag: it stays data.
- Two questions with the same plan and different words, or with another conversation before them: never each other's written answer.

---

### Task 1: The LLM client tells the whole truth

**Files:** Modify `generation/{llm,gemini,stub}.py`, `core/{config,metrics}.py`; test `tests/unit/generation/test_llm.py`.

**Interfaces — produces:**
- `LLMRequest.thinking_tokens: int | None = None` (not in `prompt_key` when None); `class LLMIncomplete(LLMError)` with `.reason`; `class LazyLLM(make: Callable[[], LLM])` implementing `LLM`.
- `GeminiLLM(..., attempts: int = 5)`; `GeminiSettings.api_attempts = 2` used by `make_llm(purpose="api")`; metric `LLM_TOKENS{kind}` (`input`, `output`, `thinking`).

- [x] Tests: a stream whose last chunk says `MAX_TOKENS`, `SAFETY`, or that ends without any finish reason, raises `LLMIncomplete` after the text; a blocked prompt (no chunk with text, `block_reason`) raises it too;
  `STOP` does not. `LazyLLM` makes one client for ten calls at once and passes `LLMNotConfigured` on. Two attempts for the API. Tokens are counted.
- [x] See them fail, implement, see them pass, commit.

### Task 2: Prompts

**Files:** Create `generation/prompts.py`; test `tests/unit/generation/test_prompts.py` (ports `legacy/tests/unit/test_prompt_security.py`).

**Interfaces — produces:** `PROMPTS: dict[str, str]`, `NO_ANSWER: str`, `build_prompt(result, *, question, understood, personal, as_of, today) -> str`, `sources(result) -> dict[int, Evidence]`;
`AnswerSettings` in `core/config.py` (`prompt`, `model`, `max_tokens`, `temperature`, `thinking_tokens`, `first_token_s`, `total_s`).

- [x] Tests: the system prompt calls sources and question untrusted and forbids revealing itself; `</question><system>` in a question, a title, a note, a doubt or a judgment comes out escaped; each source has its citation
  number, kind, status and notes; a rewritten follow-up is given next to the question as typed; the hash of every published prompt is pinned.
- [x] See them fail, implement, see them pass, commit.

### Task 3: The output guardrail

**Files:** Create `guardrails/output.py`; test `tests/unit/guardrails/test_output.py` (ports `test_citation_audit.py` and `test_citation_validation.py`).

**Interfaces — produces:** `Flag(kind, message, severe)`, `OutputCheck(text, flags, cited)` with `.ok`, `check_output(text, result, *, question, cited_in_question, personal, system, as_of, today) -> OutputCheck`,
`status_notes(result, cited, *, as_of) -> tuple[str, ...]`, `DISCLAIMER`.

| kind | severe | rule |
| --- | --- | --- |
| `no_citation` | yes | no valid `[n]` in the text |
| `unsupported_reference` | yes | a section, a reported case or a case name that is in no source and not in the question |
| `wrong_status` | yes | "in force", "currently" … about something repealed, struck down or never commenced |
| `personal_conclusion` | yes | "you will get bail", only if the question was personal |
| `leak` | yes | eight words in a row from the system prompt |
| `unknown_citation` | no | `[9]` of 5 sources: the number is removed |
| `misquote` | no | quoted words that are in no source: the quotation marks are removed |
| `uncited` | no | a paragraph without a source |
| `not_the_law` | no | "the Act provides" with only a judgment or a report as source |
| `unknown_currency` | no | a claim that a copy without dated versions is current |
| `markup` | no | links, images and HTML are removed |

- [x] Tests: for every row at least three texts that trigger it and three that look alike and must not. See them fail, implement, see them pass, commit.

### Task 4: Scope and personal questions in the planner

**Files:** Create `query/scope.py`; modify `query/{plan,intent,normalize}.py`; tests `tests/unit/query/test_scope.py`, `test_intent.py`, `test_plan.py`, `test_normalize.py`.

**Interfaces — produces:** `other_law(text) -> Literal["foreign", "state"] | None`; `Planner.plan(question, *, filters, session, personal: bool = False)`; `by_rules(..., personal: bool = False)`.

- [x] Tests: "punishment for murder in Texas", "rape under UK law", "Maharashtra Control of Organised Crime Act bail conditions" are refused with a reason that names what is covered; "murder of an Indian citizen in Dubai, which Indian
  court", "extradition from the UK", "State of Maharashtra v. X", "how does UK law differ from section 300 IPC" are not. "section 103² BNS" names section 103. No question of the smoke, concept and intent sets changes its route.
- [x] See them fail, implement, see them pass, commit.

### Task 5: The input guardrail in front of everything

**Files:** Modify `cache/search.py`, `core/metrics.py`; tests `tests/unit/cache/test_search.py`, `tests/integration/{test_search_api,test_privacy}.py`.

**Interfaces — produces:** `Found(plan, result, hit, check: InputCheck, key: str | None)`; metric `GUARDRAIL_TRIGGERS{stage, kind}`.

- [x] Tests: the planner, the hash, the session and the retriever see the masked text only; an injection is refused without planning or searching and leaves no trace of its words; an unreadable question is a 422; `key` is None for partial results and without an epoch.
- [x] See them fail, implement, see them pass, commit.

### Task 6: Answers as events

**Files:** Create `generation/stream.py`, `cache/answers.py`, `guardrails/injection.py` (the check by a model); modify `cache/results.py`, `cache/search.py` (`Caches.answers`); tests `tests/unit/generation/test_stream.py`, `tests/unit/cache/test_results.py`, `tests/unit/guardrails/test_injection.py`.

**Interfaces — produces:** `Meta`, `Token`, `Final`, `Failed`, `AnswerEvent`; `Answerer(search, settings, *, llm, answers)` with `prepare(question, *, filters, session, fresh) -> Prepared` (raises `QuestionError`, `RetrievalUnavailable`) and
`events(prepared) -> AsyncIterator[AnswerEvent]`; `Final.state` is one of `answered`, `abstained`, `clarify`, `refused`, `withheld`; metrics `ANSWERS{state, source}`, `ANSWER_SECONDS{part, source}`.

- [x] Tests: LOW, clarify, refuse and the fast path never call the LLM; the fixed sentence is never shown as a token; severe findings replace the text and nothing of it is in `final`; each kind of failure gives one `error` event and no `final`;
  a slow first token ends after `first_token_s`; closing the events closes the LLM stream; the cache rules of decision 5; a bug inside gives an `error` event without its message.
- [x] See them fail, implement, see them pass, commit.

### Task 7: `POST /chat/stream` and `POST /chat`

**Files:** Create `api/routers/chat.py`, `api/schemas/chat.py`; modify `api/{app,deps}.py`; test `tests/integration/test_chat_api.py`.

- [x] Tests: the order and names of the events; `meta` is the body of `POST /search`; 422 and 503 before the stream starts; `error` inside it; `POST /chat` gives the same final answer, and 503 for an `error`; no part of a question or answer in logs, traces and files.
- [x] See them fail, implement, see them pass, commit.

### Task 8: Feedback and the review queue

**Files:** Create `workspace/feedback.py`, `api/routers/{feedback,admin_review}.py`; tests `tests/unit/test_feedback.py`, `tests/integration/test_review_api.py` (ports the legacy one).

- [x] Tests: the four legacy tests; text is kept only with `share_question`, and then masked; a promoted case is appended to `state_dir/reviewed_cases.jsonl` once and never rewritten (R12); `query_hash` equals the one of `/chat` for the same question.
- [x] See them fail, implement, see them pass, commit.

### Task 9: Delete `legacy/`

- [x] For every legacy test: name the test that replaces it, or why nothing does (table in the audit). Then `git rm -r legacy`, and correct every document that points there.
- [x] `git grep -n legacy/` finds only the changelog, old plans, audits and ADRs. Commit.

### Task 10: Measure, review, document

- [x] `benchmarks/answers.py`: questions through the whole pipeline with real Gemini: time to first token, total, state, flags.
- [x] An independent reviewer attacks the branch; findings are reproduced, then fixed test-first.
- [x] `docs/learn/{guardrails,streaming}.md`, ADR-0018, audit, API reference, data contracts, overview, development guide, `AGENTS.md`, `CURRENT_STATE.md`, changelog.
- [x] Full `pytest`, `pytest -m infra`, `ruff`, `mypy`, smoke questions against the live index.
