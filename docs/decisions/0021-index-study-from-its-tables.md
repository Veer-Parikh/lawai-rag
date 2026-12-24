# ADR-0021: The page about the index study reads the committed tables when the site is built

- **Status:** Accepted
- **Date:** 2026-12-24
- **Deciders:** the owner (asked to finish Phase 8); Claude Opus 5.6 (how)
- **Related:** [ADR-0016](0016-vector-index-configuration.md) (the study and what it chose), [data contracts](../architecture/data-contracts.md), rule R6, [`skills/frontend.md`](../../skills/frontend.md)

## Context

The roadmap wants the results of the index study among the pages for administrators. They are three tables in `reports/ann/`, written by the commands of the study and committed with it. They change when
somebody repeats the study, perhaps twice a year, and never while the service runs. The service does not know them.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| A route, `GET /admin/index-study` | Like every other page | The service would have to find files of the repository at runtime, to serve what never changes |
| Copy the numbers into the page | Nothing to read | A second copy, wrong after the next study (and the reader could not tell) |
| **Read the tables when the site is built** | One source, a static page, works without the service | A new study shows after the next build; the names of the columns become a contract |

## Decision

1. **`/admin/study` is built from `reports/ann/{qdrant,faiss,filters}.csv`.** Every measured number on it comes from them, also those in the sentences. The settings themselves are written in the page, as in ADR-0016.
2. **A setting that the page shows and the tables do not have is an error** (`_lib/study.ts`), never a gap in a chart. If the tables cannot be read, the page says so in the place of the charts.
3. **The page says whose figures it shows.** Until the index in use has been measured with the chosen settings, they are those of an index built for the study, and the page says that. When rows for the
   index in use are in the table, the next build shows them.
4. **The figures are no secret.** They are in the repository, so it does not matter that a static page can be read without signing in. Nothing that is a secret may be built into a page this way.

## Consequences

- The site has to be built in a checkout of the repository. Without `reports/ann/` everything else works, and this page shows the failure.
- Whoever renames a column or a collection of the study breaks `npm test`, which reads the real tables, and not the page in front of a reader.
- Blue, grey and black with different marks are enough for charts. The colours of the three laws stay free ([MASTER](../../design-system/lawai/MASTER.md)).
