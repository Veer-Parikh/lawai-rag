# ADR-0019: A judgment can be read in the app, in the passages that are cited

- **Status:** Accepted
- **Date:** 2026-12-24
- **Deciders:** the owner (asked to finish Phase 8, and named the missing judgment page, cache figures and trace link); Claude Opus 5.6 (the contracts)
- **Related:** [ADR-0011](0011-law-places-and-citations.md), [ADR-0015](0015-chandigarh-design-and-ask.md), [ADR-0017](0017-corrections-of-judgments.md), rules R4 and R5,
  [API reference](../architecture/api-reference.md)

## Context

A judgment is cited by paragraph, but the link of the citation leads to an archive with many judgments. So nobody could check a quote in its place without downloading a
large file and looking for the PDF in it. The roadmap asks for a page with "paragraph anchors, cited sections", and for a link from a question to its trace.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Only the link to the archive | Nothing to build | A quote is not checked if that takes ten minutes |
| Show the chunks of the index | They are there | Long paragraphs are in pieces that repeat each other |
| Show the PDF | The original | It is inside an archive; no address for a paragraph, no marked quote |
| The normalised text, cut into paragraphs as the index does it | Every name that a citation uses leads to its place; nothing is lost | The text has the errors of the scan |

## Decision

1. **`GET /judgments/{doc_id}` returns the whole judgment in passages,** cut by the functions of the chunker itself (`clean_pages`, `paragraph_heads`, `body_start`). A passage
   has the same name as in a citation (`p12`, `pg3`).
2. **Only what a search can find is served.** A second copy and a case outside the scope are 404.
3. **The headnote is marked as what it is.** Editors wrote it. On the page it is closed, and its citation says "headnote".
4. **The text is shown as it was read,** with its errors, and the page says that the PDF has to be checked before anything is quoted.
5. **An address names the paragraph and nothing else.** The words to mark travel in the memory of the page, because they show what was asked (R5).
6. **The browser names the trace.** It sends `traceparent` (W3C Trace Context) with a search. The response and the stored results stay as they are, and a search that failed
   can be looked up too. Only administrators see the link.
7. **`GET /admin/cache` reads the counters of the running service.** They begin at zero when it starts; the history is in Prometheus.

## Consequences

- If the rules for paragraphs change, judgments have to be chunked and indexed again before the new code serves them. Otherwise a citation can name a paragraph that the page
  does not have.
- Whether a later judgment overruled this one is not known, and the page says so.
- The page can show the wrong words of a bad scan next to a correct citation. That is the reason for point 4.
