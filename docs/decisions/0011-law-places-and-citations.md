# ADR-0011: Which sections of Acts are shown, and a citation for every piece of evidence

- **Status:** Accepted; points 1 and 5 amended by [ADR-0012](0012-central-text-and-clause-names.md)
- **Date:** 2026-12-22
- **Deciders:** Claude Opus 5.6 (Phase 5, after the owner asked why five trial questions still failed and whether answers are cited)
- **Supersedes:** point 11 of [ADR-0010](0010-query-understanding.md) (two places for sections of Acts)
- **Related:** [ADR-0008](0008-retrieval-pipeline.md), `src/bharat_law/retrieval/{law_places,references}.py`,
  [Phase 5 audit](../audits/2026-12-22-phase-5.md)

## Context

Five of 86 smoke questions did not show the section that answers them. The sections were all in the index. 48 further questions in everyday words
showed that the gap was wider: only 22 of them got an expected section. Judgments use the words people use, and Acts often do not. "Dying
declaration" is not in the Evidence Act. The reranker therefore scores the judgments high and the section low.

`POST /search` also returned anchors and titles, but nothing a lawyer could put in a memo or check: no page, no link, no quote.

## Decision

1. **Sections of Acts get their places from three signals,** not from the reranker's score alone: the section the reranker is sure about, the section
   that at least two found judgments or reports name, and the sections on which both searches and those documents agree. No LLM and no hand-made list of
   synonyms.
2. **Three places** (`retrieval.statute_evidence`), one when judgments are asked for. An old section and the new one that replaced it share one place.
3. **A section competes with its best chunk of each search,** so that the clause that answers is not hidden behind an illustration. The clauses that were
   found are kept when a text is shortened, also in a section that is shown as the successor of an old one.
4. **Every piece of evidence has a numbered citation,** and every sentence of an instant answer names the citations it rests on. A citation has a label, the
   full reference, a verbatim quote, the page of the PDF, the publisher, the link, the dates and the licence.
5. **What is not certain is left out.** The quote is copied from the text that is shown. A page is given only if the quote is found on it. A paragraph number is
   given only if the numbering around it leaves no doubt; otherwise the page is given. A missing source record is a warning.
6. **The link is the place we downloaded from.** For judgments that is an archive of a whole year, so the name of the PDF in it is given too.

## Consequences

- An expected section is shown for 41 of the 48 questions, and for 71 of the 72 smoke questions that expect one.
- 24 of the 48 were set aside and not used to build the rule: 11 before, 19 after. Phase 10 has to measure it with more questions.
- The rule depends on judgments in the index, and only part of them is embedded. It has to be checked again when the run has ended.
- Citing takes about 60 ms at the median and up to 360 ms at p95 on a busy machine.
- Phase 7 takes these citations for the LLM's answers and checks its quotes against them (R4).
- Ten sources have only the home page of the site as a link, because they were downloaded by hand.
- Flag `retrieval.cited_law` switches point 1's second signal off for Phase 11.

## Alternatives considered

- **A list of synonyms** ("dying declaration" = section 32): works for the questions one thinks of, and has to be curated for ever.
- **Multi-query with Gemini** (built, off): finds more, 22 of the 24 held-out questions instead of 19. It costs a Gemini call and 4 to 10 s per question.
  To be decided in Phase 7, when an answer calls Gemini anyway.
- **A lower threshold for the reranker:** would have helped with one of the five questions (sedition).
