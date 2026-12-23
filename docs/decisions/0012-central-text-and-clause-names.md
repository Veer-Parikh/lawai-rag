# ADR-0012: Only the central text counts as the law, and the text decides the name of a clause

- **Status:** Accepted
- **Date:** 2026-12-23
- **Deciders:** Claude Opus 5.6 (after the third independent review of Phase 5)
- **Amends:** points 1 and 5 of [ADR-0011](0011-law-places-and-citations.md)
- **Related:** [ADR-0007](0007-indexing-contracts.md), `src/bharat_law/retrieval/{clauses,references,trim}.py`, `src/bharat_law/legal/provisions.py`,
  `src/bharat_law/ingest/chunk.py`, [Phase 5 audit](../audits/2026-12-22-phase-5.md)

## Context

The India Code copies print, after a section, what single States changed in it for themselves, and between the lines the editors' footnotes. Our parser took
some of that for the section itself: section 156 of the CrPC held a State's amendment, not the central rule. A citation was then a correct quote
from the right page, and still not the law.

The name of a clause came from the anchor of the chunk. A long section is cut by length, so a chunk can end in the next sub-section. Of 2,570
lookups of a named sub-section, 554 were answered with another one.

## Decision

1. **The central text is the section.** What a State changed for itself never replaces a central section, never decides whether a clause exists, and is not
   quoted. The evidence says that the copy also prints State changes. State law stays out of scope (R8).
2. **Footnotes are not law and are not quoted.** One kind stays in the text: a note that a court struck something down.
3. **The text decides the name.** `clauses.py` finds the numbers that open a sub-section, exception or explanation. In doubt only the section is named.
4. **A clause that the question names is the one that is quoted.** If the central text has no such clause, the answer says so.
5. **Judgments:** a paragraph number is also left out if the same number stands next to its neighbour elsewhere, because a quoted judgment may have it too. Words that are only
   in the reporter's summary are cited as "headnote".
6. **The Statement of Objects and Reasons of a Bill is explanatory,** not part of the Act (R1).
7. **If the size limit is reached, the section in force gets room before the repealed one,** unless the question names the old one. What was left out is a warning.
8. **A section that only one found document names needs a search that found it too.** Before, being the first result of one search was enough.
9. **The chunker mark of statutes is now `v3`, for Acts only.** Judgments and reports keep `v2`, so none of them is chunked or embedded again.

## Consequences

- Points 1 and 2 are complete only after `chunk --tier t0` and `--tier t1` with the merged branch. Until then the live store holds the old split. The citation code does not quote
  State text from it, so CrPC 156 has no quote until then.
- IPC 586 sections become 575 and the Evidence Act 186 become 185: the ones that are gone were State sections or footnotes. CrPC 105-I and 265-I and Articles 239A and 371-I are found.
- About 11% of the paragraph numbers in judgments are given up. Those citations have a page.
- 18 of 2,570 lookups name only the section, because the copy is not clear there.
- One of the 24 held-out questions no longer shows its section (18 instead of 19). On the other 110 questions point 8 removed 44 sections, none of them expected. The rule was kept, and not
  changed for the held-out question (R12).

## Alternatives considered

- **Correct the chunk anchors only:** the chunk would still end in the middle of the next sub-section.
- **Drop State text from the store altogether:** a reader who looks at the official copy sees it, so the evidence should say that it is there.
- **Raise the chunker mark for everything:** simpler, but it would chunk all 38,424 judgments again.
