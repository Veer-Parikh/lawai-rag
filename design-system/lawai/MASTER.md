# Bharat Law design system: "Chandigarh"

Source of truth for every screen of `frontend-next/`. [`pages/admin.md`](pages/admin.md) adds what is special to
administration. Decision: [ADR-0015](../../docs/decisions/0015-chandigarh-design-and-ask.md). It replaces the
"Marked-up Bare Act" system of October 2026. The values live in `frontend-next/app/globals.css`; if this file and the
stylesheet differ, fix one of them in the same change.

## The idea

The High Court at Chandigarh is raw concrete with three painted pillars, behind a façade of openings. The criminal law of
India has three codes, made of numbered sections. So:

- **Three pillars, three codes.** Offences are red (IPC, BNS), procedure is green (CrPC, BNSS), evidence is yellow (Evidence Act, BSA).
- **The façade is the code.** Each section is one opening. The whole law is on one wall, and a question lights up the sections it touches.
- **The old law is bare concrete.** A repealed section loses its paint and keeps the lines that the boards left in it. On a date before
  1 July 2024 it is painted, and its successor is not there yet.
- **Planes, not cards.** A page is a set of square planes with a 12px rib of concrete between them.

## Rules

1. **Colour says what a law is about.** Never a status, never a change, never decoration. Blue is the voice of the tool (focus,
   numbers of citations, selection) and every law outside the three codes.
2. **Status is a shape with words beside it** (`Sign`): full disc = in force or supported, half = supported with points to check, ring with a
   bar = repealed or withheld, dashed = not known, crossed = struck down or refused. Colour is never needed to read it.
3. **A changed word is tinted, a dropped word is struck.** The tint is that of the code, not green and red.
4. **A failure is printed in reverse** (`.note-problem`): ink on the ground, paper for the words. It names what failed and offers the next step.
5. **The serif is the law.** Tiro Devanagari Hindi sets quoted words of an Act or a judgment, and nothing else.
6. **Say less.** Sentence case, plain verbs, one job per sentence. A button says what happens.

## Colour

| Token | Light | Dark | Use |
| --- | --- | --- | --- |
| `--ground` | `#dcdedb` | `#1d2021` | Concrete: the page |
| `--ground-2` | `#cfd2ce` | `#323739` | Darker concrete: old law, the reader's question, what is not available |
| `--surface` | `#ffffff` | `#2a2e30` | Planes |
| `--ink`, `--ink-2` | `#17191a`, `#404546` | `#f0f1ee`, `#c9cdcb` | Text |
| `--muted`, `--muted-2` | `#5b6162`, `#4d5354` | `#9fa5a5`, `#adb3b2` | Quiet text; the second one on `--ground-2` |
| `--rule`, `--control` | `#d5d8d4`, `#7d8483` | `#3d4345`, `#7f8787` | Hairlines; borders of controls |
| `--red`, `--red-tint` | `#ec5f3e`, `#ffd0c2` | `#d9573a`, `#7a2f1b` | Offences |
| `--green`, `--green-tint` | `#52a871`, `#c4e8cf` | `#48965f`, `#1f5a36` | Procedure |
| `--yellow`, `--yellow-tint` | `#f6c71e`, `#ffe684` | `#dcb118`, `#5f4d00` | Evidence |
| `--blue`, `--blue-tint` | `#2743c4`, `#d3dbff` | `#8fa2ff`, `#33429a` | The tool, and other law |

Set `data-domain="offences|procedure|evidence|other"` on an element and use `--plane`, `--tint` and `--on` inside it. Do not name a pillar in a
component. Text on a painted plane is `--on` in both themes. The dark values stand twice in the stylesheet; keep the two lists equal.

## Type

| Role | Family | Settings |
| --- | --- | --- |
| Everything | **Anek Latin**, variable weight and width | 16px/1.5. Titles 800 at `font-stretch: 125%`, tracking −0.03 to −0.05em |
| Hindi names of the Acts | **Anek Devanagari** | As the text around it |
| Words of the law | **Tiro Devanagari Hindi** | 18 to 19px, line height 1.55 to 1.75, 60 to 72 characters |
| Hashes, routes, commands | System monospace | 13px, administration only |

Numbers in tables and plates are tabular. The width of the headline on the home page follows its plane (`cqi`), not the window.

## Layout

- **Rail** on the left (248px) from 961px on: new question, find a section, four places, questions of this visit, state of the service, theme.
  Below that a bar with a menu.
- **Ask** is a conversation in the middle and the sources beside it. On narrower screens the sources stand under their answer.
- **Planes** have radius 0, controls are fully round. Shadows only under what floats (dialog, menu, tooltip).
- **A long text** has a bar that stays at the top, with the name of the case and a way to a paragraph.
- The composer is docked at the bottom of the window. A new question goes to the top of it, so that its answer is read from the start.
  Where it is narrow, on a phone or beside the façade of a laptop, it has two rows: the question with its button, and what limits the search.
- **A part that stands in places of different width follows its own width** (`container`), not that of the window: the composer, the headline of the home page.
- **The number of a source stays on the line of the word before it.** It is never alone at the start of a line.

## Parts

| Part | File | Use |
| --- | --- | --- |
| Plate | `Plate.tsx` | A section as a sign: number, Act, state. Small in lists, large beside an answer |
| Façade | `Facade.tsx` | All sections of an Act. Pointer and arrow keys find an opening. The table under it says the same in words |
| Composer | `Composer.tsx` | The question, where to search, and on which day. What limits the search stands under it as chips that can be taken off |
| Answer | `Answer.tsx` | What the records say, what was written, the state of the cited law, then how far it all goes. Words quoted from a source are in the letters of the law. A draft is quieter and stands above a running bar |
| Feedback | `ask/Rate.tsx` | "It helped" and "Report a problem", as links at the end of an answer: they are not the next step |
| Filters | `Filters.tsx` | A dialog with the limits that fit the place that is searched, and no others |
| How this was found | `ask/HowFound.tsx` | Closed until asked for: how the question was read, times, and the place of each passage in each search |
| Judgment | `judgment/[id]/JudgmentView.tsx` | The case on a blue wall, its particulars beside it, the text with its numbers in the margin. The paragraph that was meant has a blue edge |
| Sources | `Sources.tsx` | Numbered as in the answer: quote, state, reference, link to the page |
| Spread, Redline | `Spread.tsx`, `Redline.tsx` | Two texts side by side, or as one with the changes in it |
| Curves | `admin/study/Curves.tsx` | A chart. The line it is about is blue, the others are ink and grey, each with a mark of its own. Pointer and arrow keys name a point; a table under it has every figure |
| NotAvailable | `basics.tsx` | What is planned and cannot be shown yet, what works meanwhile, and what it waits for |

## Motion

Only as the answer to an action: 120ms on colour, a turning chevron, the bar while the service reads. Nothing enters by itself.
`prefers-reduced-motion` switches everything off.

## Avoid

- Rounded cards with a soft shadow, gradients, glass, cream paper, navy and gold.
- Small labels above headings, capitals for labels, `A · B · C`, an arrow after a link, emoji.
- A pillar colour for success, warning or error. A score shown as a degree of certainty.

## Before a screen is done

- [ ] Text at 4.5:1 or more, borders of controls at 3:1, in both themes; `axe-core` reports nothing
- [ ] 375, 768, 1024 and 1440px without sideways scrolling
- [ ] Usable by keyboard alone; focus is visible, and goes somewhere sensible after a dialog, a deletion, and whatever else takes the control away
- [ ] Loading, empty, failed, abstained and "not available yet" all look different, and each says what to do next
- [ ] Prints as a memo: white paper from the dark theme too, no controls, links written out, the day on every page, and every number followed by the source it stands for (`usePrinting`)
