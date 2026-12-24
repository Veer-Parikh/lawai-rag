# ADR-0017: Errors in the published judgments are corrected by hand, in one file

- **Status:** Accepted
- **Date:** 2026-12-24
- **Deciders:** Claude Opus 5.6
- **Related:** [ADR-0005](0005-acquisition-contracts.md), [ADR-0011](0011-law-places-and-citations.md), rules R4, R6 and R11,
  [T3 card](../data/t3.md), [audit](../audits/2026-12-24-data-refresh.md)

## Context

The Supreme Court judgments come from an open data set that was cut out of the printed law reports. In some PDFs the cut is in the wrong place: they contain a second judgment, one even the
whole volume. Everything we quote from the second case would carry the name and the citation of the first. Some records name a wrong page or volume, and some judgments are there twice.

A lawyer who looks up such a citation finds another case. That is the error this project must not make.

## Decision

1. **One file, `sources/manifests/sc_corrections.yaml`, lists each wrong record with its correction and the reason:** the pages that belong to the case, the printed citation, or the
   record of which it is a copy. Each entry is made by a person or an assistant who has looked at the pages. A program may propose entries, never write them.
2. **The raw files and the published metadata are not changed.** `normalize` applies the corrections. A new or changed entry reads its document again, the next `chunk`, `embed` and `index`
   do the rest.
3. **Foreign pages become empty pages.** So the page in a citation is still the page of the PDF that the link opens.
4. **A second copy gets no chunks,** but its record stays and says so (`skipped_duplicate`).
5. **An entry belongs to one file** (`sha256`). If the source publishes another file for the document, `normalize` fails it until somebody has looked at the new one. The old page numbers could
   empty good pages.
6. **An entry that cannot be right is an error:** unknown keys, a document corrected twice, a page the PDF does not have. A copy whose original has no text is counted apart and logged.

## Alternatives

- **Finding the borders by program at each run.** The headings are often spoilt by the scan, and a judgment that quotes the heading of another one would be cut off. A wrong cut loses law
  without anybody noticing.
- **Leaving such judgments out.** It would lose some sixty good judgments.

## Consequences

- The second cases have no record of their own yet and are missing from the search ([T3 card](../data/t3.md)).
- The list is not complete. It has what page counts, page ranges, equal texts and printed page numbers show.
- The published citation is kept in the record (`extra.published_citation`). Without the entry it is back.
