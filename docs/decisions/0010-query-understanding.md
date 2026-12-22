# ADR-0010: Query understanding: rules first, answers from records, an LLM only for follow-ups

- **Status:** Accepted; point 11 is replaced by [ADR-0011](0011-law-places-and-citations.md)
- **Date:** 2026-12-22
- **Deciders:** Claude Opus 5.6 (Phase 5 implementation, inside the approved revamp spec)
- **Supersedes:** none. Differs from the revamp spec in where the fast path reads (point 1) and adds two routes (point 6).
- **Related:** revamp spec §5.7, [Phase 5 plan](../superpowers/plans/2026-12-22-phase-5-query-understanding.md),
  `src/bharat_law/query/`, `src/bharat_law/retrieval/orchestrator.py`, [ADR-0008](0008-retrieval-pipeline.md)

## Context

Until now every question went through the same search. "Is IPC 302 still in force?" is not a search problem: our records hold the
answer. "And under the BNS?" cannot be searched at all without the question before it. Gemini's free tier allows few requests, so
an LLM cannot read every question.

## Decision

1. **The fast path reads the chunk store,** not the legal catalog. The catalog is empty until an admin builds it; the chunk store has
   the Gazette and India Code copies with their dates. Its sentences are templates filled from records. No LLM and no vector
   search takes part.
2. **When it is not sure, the fast path steps aside.** It answers only if every part of the question is accounted for. Every other word has to occur in
   the section shown. A number that was not read, or an Act the answer does not speak of, stops it. If a number can belong to two Acts
   ("BNS section 354 IPC equivalent"), the user is asked.
   "s. 438 CrPC anticipatory bail" is searched, because the section never says "anticipatory". The same holds for a missing clause
   ("BNS 103(7)"), for old offences ("does IPC 302 still apply to…", where the savings clause matters) and for whole Acts: "is adultery still
   an offence under the BNS?" is not about the BNS as a whole.
3. **An answer that rests on a mapping is at most MEDIUM** until an admin has verified the crosswalk rows: the table is explanatory (R1, R11). This holds for
   a lookup of an old section that also names the new one, and for a mapping question that goes to the search. Misprints of the source table are
   corrected in code (`MISPRINTS`), each with its reason, never in the seed. A row
   that says "new" or "deleted" is never an instant answer, because the drafters rearranged much. Where the table puts several old and new
   sections in one row, the answer names the group and does not pick a pair.
4. **A date in the question becomes a filter only if it names one legal position.** "In 2024" spans 1 July 2024, and "amended in 2018" is
   when something happened: neither is used. A date that did become a filter is taken out of the search text, where it only misleads the ranking. A filter the
   user set is never changed. **Whatever was read and not used is a doubt** (`QueryPlan.doubts`): it is the first reason of the verdict,
   which is then at most MEDIUM. A warning beside a HIGH verdict is easy to miss.
5. **Courts and years narrow only the main search of a question about judgments.** The extra search among the Acts stays, so the law
   is still shown.
6. **Two more routes: `clarify` and `refuse`.** "Section 302" without an Act, or a follow-up nobody can resolve, is asked back. Both
   return LOW with a reason and search nothing. Refusing as off topic needs two signs: the nearest example group says so, and no
   legal word occurs. A wrong refusal is worse than a useless search.
7. **Intent: rules, then the nearest centroid** of example questions (`query/intent_examples.yaml`), with the embedding model already
   loaded for the search. No LLM.
8. **A rewrite may not add or lose facts.** Follow-ups are rewritten by Gemini. If the result has a number, an Act, a case or a name that
   nobody typed, another date, or lacks a number the follow-up had, it is refused and the user is asked back. Sections are checked as pairs of number and
   Act: "302 IPC, and under the BNS?" must not become "section 302 BNS", which is not about murder. The Act that replaced a named Act is
   allowed if the wording asks for it ("and under the new law?").
   A rewrite that lost the subject ("What does the corresponding section say?") is refused as well: a search would find something,
   and it would look like an answer.
9. **Sessions are kept in memory only:** the last three questions, for 30 minutes. The client chooses the id; it must be long and
   random, because whoever knows it can ask about those questions. Nothing reaches the disk or the logs (R5). Redis in Phase 6
   must not change that without a new decision.
10. **Advice questions are searched,** with a notice that this is general information.
11. **Two places in the evidence are kept for sections of Acts,** not one (`retrieval.statute_evidence`), except when judgments are asked
    for. With more judgments in the index, one place showed only half of the relevant law. This changes point 4 of ADR-0008.
12. **Multi-query and HyDE are built but off** (`flags.query`). Each costs a Gemini call per question. Phase 11 measures them.

## Consequences

- Lookups take milliseconds and work without Gemini, and without a model in memory.
- The free tier spaces requests 6 s apart. A follow-up right after another one waits that long.
- **Rewriting sends the follow-up and up to three earlier questions to Google.** Free-tier prompts may be used to improve Google's
  products. Do not type client details. `BL_FLAGS__QUERY__REWRITE_FOLLOWUPS=false` turns it off; follow-ups are then asked back.
- Sessions live in one process. More than one API worker needs a shared store.
