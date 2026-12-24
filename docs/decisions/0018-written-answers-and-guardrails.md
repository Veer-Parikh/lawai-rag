# ADR-0018: Written answers: a draft that is streamed, a check that decides, and an abstention that may look twice

- **Status:** Accepted
- **Date:** 2026-12-24
- **Deciders:** Claude Opus 5.6 (Phase 7; the owner delegated the design in the revamp spec)
- **Related:** [revamp spec](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md) §5.10, §5.11, §5.13, [ADR-0013](0013-caching.md) decision 6, `src/bharat_law/generation/`,
  `src/bharat_law/guardrails/`, [Phase 7 audit](../audits/2026-12-24-phase-7.md), notes on [streaming](../learn/streaming.md) and [guardrails](../learn/guardrails.md)

## Context

Until now `POST /search` returned evidence and nobody wrote an answer. A written answer is what users want and where a legal tool does the most harm: it can cite a section that does not exist,
call a repealed law current, or tell somebody that they will get bail. The spec wants the first word within 1.5 s. A check can only read what is finished. Both cannot be had at once.

## Decision

1. **Tokens are a draft, the event `final` is the answer.** The draft is shown while it is written. Then code reads the whole text, and `final` replaces the draft: with the checked text, or with a
   sentence that says why there is none. A stream without `final` or `error` was cut.
2. **Plain text with `[n]`, not JSON.** The old prompt asked for JSON, which cannot be shown while it is written. The numbers are those of `RetrievalResult.citations`, so a citation is checked by
   looking it up.
3. **Severe findings replace the answer, others are shown beside it.** Severe: no source at all; a section, case, clause or figure that no source has; a wrong legal status; a conclusion about the
   person who asks; our own instructions. The list is in the [data contracts](../architecture/data-contracts.md). All of it is code, no model.
4. **Our records say what is in force.** `notices` come from the evidence and stand beside every answer, whatever the model wrote. What was never brought into force is marked inside the text that
   the model reads, and an answer that gives it as the law, or names it without this remark, is withheld.
5. **A fixed sentence means "not in the sources".** The model writes it alone, it is held back while it streams, and it becomes an abstention.
6. **A model that declines is asked once more, with time to think** (`llm.second_look`). Without thinking Gemini 2.5 Flash is fast and misses what stands in other words in a source. Only a declined
   question pays the extra request and seconds. Both looks share the time of one answer. Once a word was shown there is no second look: two drafts must not run into each other, so refusals in the model's own words are
   held back as well. If the second look fails, for whatever reason, the first one counts, and is not stored.
7. **Who may write.** LOW, `clarify` and `refuse` never reach the model (R3). An answer from the records stays as it is, unless the question asks about the content of a section ("what is the
   punishment under section 302"), and then the model writes it from the section's text.
8. **The input guardrail stands in front of everything,** also of `POST /search`: personal data is masked before the hash, the cache, the planner or a model sees the question. The check by a model is
   off by default and runs before planning. If it gives no verdict, the question gets a 503 and not an answer.
9. **Whether a question is personal is decided in one place** (`query/own_case.py`), used by the guardrail and the planner.
10. **Foreign and State law** (`query/scope.py`) is refused if nothing of the central law is named, and is a doubt otherwise. A place among the facts ("fake jobs in Canada") refuses nothing.
11. **The key of a stored answer** is the plan key plus every word that the model reads. Not stored: answers to personal questions, withheld answers, those from an incomplete search, those that
    repeat a name or number that only the question has, and an abstention without its second look.
12. **One client for Gemini per process,** loaded in the background at the start, so that one limiter counts all calls. While a user waits: two attempts, and at most 5 s for a place in the minute.
13. **Feedback is one table and one file.** The report keeps the question and the answer only if the researcher shares them. A confirmed report becomes a line in `reviewed_cases.jsonl`, append-only; the
    database decides which cases there are. A last line that was cut off by a crash is written again; a line that was changed, or cannot be read, stops every promotion.
14. **Multi-query stays off.** It showed an expected section for 42 instead of 37 of 48 questions, but the first word comes 1.3 s later (p95 9.7 s), and every question costs a second request.
15. **Not ported from `legacy/`,** which is deleted: ingestion, uploads and index building over HTTP (command lines and the inbox replaced them), usage analytics (Prometheus), and the list of
    evaluation datasets (Phase 10).

## Consequences

- A user can see a draft for some seconds that is then withdrawn. That is the price of the first word after a second. The web app has to mark the draft as one.
- **The output guardrail compares words, not meanings.** It finds an invented section, figure or case. It does not find a true section with a wrong summary, or an old and a new section that are paired
  wrongly in a sentence that names both Acts. That needs a second model; Phase 10 measures how often it happens.
- **Its rules are at their limit.** The fixes after the second review found more wrong wordings and withheld more right ones, among them "The BNS replaced the IPC and came into force on 1 July 2024". What is still missed is written down in the
  audit. The next step is a second model that reads the sentences (Phase 10), and not one more expression.
- It also withholds some correct answers: those with a figure that the model worked out itself ("a third of six years, that is two years") and with "one month" where the source says "thirty days".
- Every question to `/chat` goes to Google, with personal numbers masked and names as they are. On the free tier Google may use it. `/search` sends nothing.
- The limiter counts the requests of the day in memory. After a restart it begins at zero, and Gemini's own limit answers.

## Alternatives considered

- **Hold the answer back until it is checked:** the first word would come after 2 to 4 s instead of about 1 s after the search, and nothing would be gained that `final` does not give.
- **Check sentence by sentence while streaming:** many findings need the whole text (no source anywhere, a status said later), and a sentence that vanishes in the middle confuses more than a draft that is replaced.
- **Let a second model judge every answer:** another request of a budget of 200 a day and another second, and it can be wrong too. Phase 10 uses one for the evaluation.
- **Let the model always think:** 842 to 1,218 tokens and about 2 to 3 s before each first word, for the few questions that need it.
- **Better wording instead of a second look:** "What is the marital rape exception?" was answered and "What is marital rape exception?" declined, with the same sources. Wording is no control.
