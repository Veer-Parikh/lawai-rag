# Frontend skill: the Next.js workspace

The contract of `frontend-next/`. How it looks: [`design-system/lawai/MASTER.md`](../design-system/lawai/MASTER.md).
Why it is built this way: [ADR-0015](../docs/decisions/0015-chandigarh-design-and-ask.md), for written answers [ADR-0020](../docs/decisions/0020-written-answers-on-the-page.md),
for the page about the index study [ADR-0021](../docs/decisions/0021-index-study-from-its-tables.md).

## Map

| Place | What it does | Served by |
| --- | --- | --- |
| `/` | Composer, façade of the three new codes, latest changes, own matters | `/crosswalk`, `/changes`, `/matters`, `/acts` |
| `/ask` | The conversation. Each turn is one question, its answer and its sources: what the records say, then what was written, which is a draft until it is checked. Filters, and feedback on an answer | `/chat/stream`, `/feedback` |
| "How this was found" on `/ask` | Closed until asked for. The list of each single search is fetched then | `/search` |
| `/judgment/[id]` | One judgment in numbered paragraphs, opened at the words that a source quotes; the sections it names | `/judgments` |
| `/codes` | Old and new code side by side; filter, compare, check rows (admin) | `/crosswalk` |
| `/law/[code]/[section]` | One section: its state on a date, text, counterparts, history | `/timeline`, `/provisions`, `/crosswalk` |
| `/changes` | What the watched sources published; two versions of one Act | `/changes`, `/documents` |
| `/matters`, `/matters/[id]` | Saved answers with notes; print and Markdown memo | `/matters` |
| `/admin/review` | Reports of researchers: what they said, the answer, a decision, a test case | `/admin/review` |
| `/admin/study` | How the settings of the search index were chosen, with charts | No route: `reports/ann/*.csv`, read when the site is built |
| `/admin/corpus` | What is searched, and the commands that add a document, step by step | No route. The Acts and courts come from `_lib/filters.ts`; change the rest by hand when the corpus or a command changes |
| `/login`, `/admin/*` | Sign-in; state of the service, cache, texts, sources | `/auth/*`, `/health`, `/admin/*` |

Addresses of the old pages (`/research`, `/crosswalk`, `/timeline`, `/compare`) are redirected in `next.config.ts`.

- `app/api.ts`: the only place that calls the service. Its types mirror `api/schemas/` by hand.
- `app/_lib/`: rules without React, with a test beside each (`npm test`). Imports between tested files end in `.ts`.
- `app/_components/`: parts used by more than one page. A part of one page lives beside that page.
- `app/_lib/unserved.ts`: every feature that is still missing, and what it waits for. Remove its entry when it is there.

## Rules

1. **No answer without its evidence state:** supported, supported with points to check, withheld, or not enough found. LOW shows what was found as
   material to judge, never as an answer, and offers no question that builds on it. A withheld text is never shown, only the reasons and the passages.
2. **A score is a retrieval signal.** Show it only under "How this was found".
3. **In force, repealed, not in force yet, unknown and struck down look different** without the help of colour.
4. **Failures are loud.** An error never looks like an empty result. Name what failed and what to do (R6).
5. **Questions are private (R5).** Never in an address, a page title, a log or browser storage. The conversation lives in memory and ends with the
   tab. Saving to a matter is the opt-in. A link to a judgment names the paragraph; the quoted words travel in memory (`_lib/judgment.ts`).
6. **No second legal pipeline here.** The service decides state, evidence and citations. The browser may arrange texts and complete a follow-up
   (`_lib/follow-up.ts`), and then shows the question as it was read, with a way back to the words that were typed. Asked again after later questions, a follow-up goes out in full, because the
   conversation behind it is no longer the same.
7. **No secrets in the browser** (R7). Only `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_JAEGER_URL` are configurable.
8. **Quotes are verbatim.** Only the watermark "IndiaCode" and the heading of the next chapter are left out of a text (`_lib/bare-act.ts`). Headings and notes of the official
   table of correspondences are no quotes of the law: words that its print broke at the end of a line are joined (`_lib/broken-words.ts`), and only those.
9. **A filter that a source cannot have is not offered** (`_lib/filters.ts`): an Act has no year, a judgment no subject, and most reports no year in the index. A
   limit that finds nothing would read as "there is nothing".
10. **A headnote is not the judgment.** It is closed until it is opened, and its citation says "headnote".
    In about 90 old reports its end was not recognised (`unmarked_headnote`): the page says that the beginning may not be the words of the court.
11. **A draft is not an answer.** Until the service has checked it, a text is quieter, says that it is a draft, and cannot be copied, saved or rated. The checked
    text takes its place. A draft that was cut off or stopped is thrown away.
12. **The model can fail while the search works.** Then the sources and what the records say stay, with the reason beside them.
13. **Whoever uses the keyboard keeps the place.** A control that goes away when it is used says where the focus goes: to what takes its place, to the next one in the list, or to
    the heading above. A wrong field gets it as soon as it is wrong. A bar at the top that stays in view has the class `stays`, or reaching it would move the page.
14. **The question and the answer of a report are kept only if the researcher allows it** (`_lib/feedback.ts`). Sources, evidence, model and settings always go along.
15. **What is being typed outlives the session.** A report, a review and the form for saving are kept in the memory of the page while somebody signs in again (`_lib/unsent.ts`), and forgotten when they
    are sent or when somebody signs out.

## Checks

`npm run typecheck`, `npm run lint`, `npm test` and `npm run build` must be clean. Then open the page against a running API: every state of it, by
keyboard, in both themes, at 375 and 1440px. To leave the live stores alone, give that API its own `BL_PATHS__STATE_DIR`.

Next.js 16 differs from what many assistants remember: `params` and `searchParams` are promises, `useSearchParams` needs a `Suspense` boundary, and
error pages get `retry`. After adding or removing a route run `npx next typegen` before `tsc`.
