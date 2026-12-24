# ADR-0015: A new design ("Chandigarh"), and a conversation built on `/search`

- **Status:** Accepted
- **Date:** 2026-12-23
- **Deciders:** the owner (asked for a new design with a theme of our choice, and for a chat section); Claude Opus 5.6 (the design)
- **Supersedes:** the "Marked-up Bare Act" design system named in rule R10, ADR-0004 and the revamp spec
- **Amended by:** [ADR-0020](0020-written-answers-on-the-page.md) (decision 1: the conversation is built on `/chat/stream` now)
- **Related:** [`design-system/lawai/MASTER.md`](../../design-system/lawai/MASTER.md), [`skills/frontend.md`](../../skills/frontend.md), rules R3 to R6 and R10

## Context

The first version of the Phase 8 upgrade kept the old look and the old pages. The owner rejected that: the website should be designed anew, and it had
no chat. `/chat` is not served before Phase 7. `/search` is, with sessions, instant answers, numbered citations and an evidence verdict.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Wait for `/chat` | Written answers from the start | No conversation for weeks; the most important screen stays empty |
| A chat screen with invented or partial prose | Looks finished | Breaks R3 and R4 |
| A conversation on `/search` | Real answers now, each with its sources | Conceptual questions get quotes and sources, not prose |

## Decision

1. **`/ask` is a conversation on `POST /search`** with a `session_id`. What the service answers from its records is shown as an answer; for the rest the
   quoted passages are. A note on the page says that prose is not available yet.
2. **Follow-ups are completed in the browser if they are plain** ("What replaced it?"), because the service needs a Gemini key for that. The
   completed question is always shown, and can be undone. Where "it" can mean several sections, the reader chooses.
3. **Nothing builds on an abstention.** After LOW there are no suggested questions, and a later "it" does not refer to it.
4. **The pages follow what a reader wants, not the endpoints:** Timeline and Compare became one page per section, Crosswalk became Codes, Research
   became Ask. Old addresses are redirected.
5. **Colour belongs to the three codes.** Status and change are told by shape and words.
6. **The conversation is kept in memory only.** Saving a result to a matter is the opt-in of R5.

## Consequences

- When Phase 7 serves `/chat`, prose gets its place above the passages in `Answer.tsx`, and `answers` leaves `_lib/unserved.ts`.
- `_lib/follow-up.ts` is a second, small reader of questions. It names only sections that are in the last result. If the service completes
  follow-ups without a key one day, delete it.
- A reload ends the conversation. That is the price of rule R5.
- Three saturated colours leave none for success or error, so every new status needs a shape in `Sign.tsx`.
