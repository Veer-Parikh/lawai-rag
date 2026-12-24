# ADR-0020: Written answers on the page: a draft is not an answer, and the records come first

- **Status:** Accepted
- **Date:** 2026-12-24
- **Deciders:** the owner (asked to finish Phase 8); Claude Opus 5.6 (the rules)
- **Amends:** [ADR-0015](0015-chandigarh-design-and-ask.md), decision 1
- **Related:** ADR-0018 (the contract of `/chat` and `/feedback`, Phase 7), [ADR-0019](0019-judgments-to-read.md), rules R3, R4, R5 and R6, [`skills/frontend.md`](../../skills/frontend.md)

## Context

ADR-0015 built the conversation on `/search`, because nothing could write an answer yet. Phase 7 serves `POST /chat/stream`: first the search with its sources, then the words of a
language model as they come, then one last event with the checked text and its state. The check comes last, so for some seconds a reader has words in front of them that nobody has
checked, and that may be withheld a moment later. Other products hide this. Here it decides whether rules R3 and R4 hold on the screen.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Show the text only when it is checked | Nothing unchecked is ever seen | Ten seconds of an empty page, although the sources are there after two |
| Show it as it comes, as the answer | What everybody knows | An invented sentence is read as the answer, and vanishes or stays wrong |
| Show it as it comes, as a draft | The wait is short, and its state is plain | One more state to design and to explain |

## Decision

1. **`/ask` asks by `POST /chat/stream`.** `/search` is called for one thing only: the list of each single search, when the reader opens "How this was found".
2. **A draft looks like one and counts for nothing.** It is quieter than an answer, stands above a running bar and says "This is a draft". It cannot be copied, saved or rated. The checked text
   takes its place. A draft that was stopped or cut off is thrown away. A screen reader hears that an answer is being written, not each piece of it.
3. **What the records say comes first and stands,** whatever becomes of the text of the model. The state of each law that the text cites is shown from the records as well.
4. **A withheld text is never shown.** The page says that something was withheld and why, and quotes the passages.
5. **If the model fails, the search has not failed.** Sources and records stay, with the reason beside them and a way to try again. When the free quota of the day is used up there is no such button.
6. **A written text says so,** on the page, in a matter, in the memo and in what is copied: by which model, from which sources, and that it is not legal advice.
7. **The question and the answer of a report are kept only if the researcher ticks that box** (R5). The question is sent in any case, because the service finds its stored answer by it, and is
   forgotten otherwise. Sources, evidence, model, version of the prompt and settings always go along.
8. **A report becomes a test case only by hand:** an administrator confirms it, names the places that must be found (or that there must be no answer), and says so again. A bare "section 103" takes the Act
   named before it; without one it is not guessed.

## Consequences

- The page needs a service with Phase 7. There is no way back to `/search` for older ones: page and service are one repository, and a second path would be tested by nobody.
- `_lib/follow-up.ts` stays: it completes plain follow-ups when the service has no language model.
- A new state of an answer needs a sign, a sentence for the screen, one for the matter and one for the memo (`_lib/status.ts`, `_lib/saved-answer.ts`).
- The memo of the service (`workspace/memo.py`, Phase 7) reads `found.written.state` of a saved result to say why an answer was withheld, unclear or refused. A saved result keeps that field.
- The question of a shared report is the full one, also for a follow-up: "Is it bailable?" alone would tell a reviewer nothing. The words that were typed stand above the answer.
