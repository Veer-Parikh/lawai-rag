# Frontend skill: the Next.js workspace

The contract of `frontend-next/`. How it looks: [`design-system/lawai/MASTER.md`](../design-system/lawai/MASTER.md).
Why it is built this way: [ADR-0015](../docs/decisions/0015-chandigarh-design-and-ask.md).

## Map

| Place | What it does | Served by |
| --- | --- | --- |
| `/` | Composer, façade of the three new codes, latest changes, own matters | `/crosswalk`, `/changes`, `/matters`, `/acts` |
| `/ask` | The conversation. Each turn is one search, its answer and its sources. Filters, and "How this was found" with the list of each search | `/search` |
| `/judgment/[id]` | One judgment in numbered paragraphs, opened at the words that a source quotes; the sections it names | `/judgments` |
| `/codes` | Old and new code side by side; filter, compare, check rows (admin) | `/crosswalk` |
| `/law/[code]/[section]` | One section: its state on a date, text, counterparts, history | `/timeline`, `/provisions`, `/crosswalk` |
| `/changes` | What the watched sources published; two versions of one Act | `/changes`, `/documents` |
| `/matters`, `/matters/[id]` | Saved answers with notes; print and Markdown memo | `/matters` |
| `/login`, `/admin/*` | Sign-in; state of the service, cache, texts, sources | `/auth/*`, `/health`, `/admin/*` |

Addresses of the old pages (`/research`, `/crosswalk`, `/timeline`, `/compare`) are redirected in `next.config.ts`.

- `app/api.ts`: the only place that calls the service. Its types mirror `api/schemas/` by hand.
- `app/_lib/`: rules without React, with a test beside each (`npm test`). Imports between tested files end in `.ts`.
- `app/_components/`: parts used by more than one page. A part of one page lives beside that page.
- `app/_lib/unserved.ts`: every feature that waits for a route. Remove its entry when the route is served.

## Rules

1. **No answer without its evidence state:** supported, supported with points to check, or not enough found. LOW shows what was found as material
   to judge, never as an answer, and offers no question that builds on it.
2. **A score is a retrieval signal.** Show it only under "How this was found".
3. **In force, repealed, not in force yet, unknown and struck down look different** without the help of colour.
4. **Failures are loud.** An error never looks like an empty result. Name what failed and what to do (R6).
5. **Questions are private (R5).** Never in an address, a page title, a log or browser storage. The conversation lives in memory and ends with the
   tab. Saving to a matter is the opt-in. A link to a judgment names the paragraph; the quoted words travel in memory (`_lib/judgment.ts`).
6. **No second legal pipeline here.** The service decides state, evidence and citations. The browser may arrange texts and complete a follow-up
   (`_lib/follow-up.ts`), and then shows the question as it was read, with a way back to the words that were typed.
7. **No secrets in the browser** (R7). Only `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_JAEGER_URL` are configurable.
8. **Quotes are verbatim.** Only the watermark "IndiaCode" and the heading of the next chapter are left out of a text (`_lib/bare-act.ts`).
9. **A filter that a source cannot have is not offered** (`_lib/filters.ts`): an Act has no year, a judgment no subject, and most reports no year in the index. A
   limit that finds nothing would read as "there is nothing".
10. **A headnote is not the judgment.** It is closed until it is opened, and its citation says "headnote".

## Checks

`npm run typecheck`, `npm run lint`, `npm test` and `npm run build` must be clean. Then open the page against a running API: every state of it, by
keyboard, in both themes, at 375 and 1440px. To leave the live stores alone, give that API its own `BL_PATHS__STATE_DIR`.

Next.js 16 differs from what many assistants remember: `params` and `searchParams` are promises, `useSearchParams` needs a `Suspense` boundary, and
error pages get `retry`. After adding or removing a route run `npx next typegen` before `tsc`.
