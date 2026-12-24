# Audit: the corpus read, chunked and indexed again, with the Delhi High Court

- **Date:** 2026-12-24 (runs from 2026-12-23, 23:25 to 2026-12-24, 07:20 IST)
- **Auditor:** Claude Opus 5.6 (ran the steps); fresh agents reviewed the changes of the code and the corrections
- **Scope:** the live chunk store, vectors and Qdrant collection `chunks_v1`; `ingest/chunking/judgment.py`, `ingest/normalize.py`, `sources/corrections.py`, `retrieval/references.py`
- **Branch:** `data-refresh`

## Questions asked

1. Are the sections that the old chunks had wrong or hidden there now?
2. Is the index complete, and is every judgment in the graph?
3. Do the 134 trial questions still find what they should, first with the corrected Supreme Court judgments, then with the Delhi ones?
4. Are the judgments cut and cited correctly?

## What was run

| Step | Documents | Chunks | Time |
| --- | --- | --- | --- |
| Citations of all judgments read again (`normalize --refresh-citations`) | 38,421 and 49,421 | | |
| Acts chunked again, statute splitter `v3` | 22 | 13,096, of which 466 needed a new vector | under a minute |
| Supreme Court judgments with other citations chunked again | 6,400 | 322,760, no new vector | 3 minutes |
| Index, every point written again (BM25 text `v4`) | 38,568 | 1,418,595 | 1 h 47 min, and 17 min for the graph |
| Delhi chunked | 32,023 | 313,416 (9.8 per judgment) | 8 minutes |
| Delhi embedded | 32,023 | 313,387 new vectors | 3 h 54 min, 22 per second |
| Delhi added to the index | 32,023 | 313,416 | 1 h 4 min, and 8 min for the graph |
| Judgments with another headnote (1,090) or a correction chunked, embedded and indexed again | 1,180 | 53,221, of which 22,041 needed a new vector | 20 min for the vectors, 5 min for the index, 4 min for the graph |

`index` reported no problems each time: every document is there, the number of points is the expected one, and sampled chunks are found by their own vector.

**One setting was changed by hand on the live collection.** Qdrant kept building the graph anew while points were still coming in, and the first run fell to 120 points per second.
With `indexing_threshold` at 0 during the writing it was 300 to 500. It is back at 10,000 (checked). The code does not do this by itself yet: this part belongs to Phase 3.

## Sections that were wrong or missing

Asked through the API with `fresh: true`: CrPC 156, 357, 105-I and 265-I, IPC 171-I and 498A, Articles 239A and 371-I. All eight show the central text, the right page and the right
official copy.

## The 134 questions

| Set | 2026-12-23, before | Supreme Court corrected | With Delhi |
| --- | --- | --- | --- |
| Smoke, as expected (of 86) | 83 | 83 | 83 |
| Everyday words, `concept-dev`: as expected (of 24) | 20 | 19 | 19 |
| the same: expected section shown | 22 | 21 | 21 |
| the same: MRR | 0.760 | 0.718 | 0.669 |
| Everyday words, `concept-held-out`: as expected (of 24) | 17 | 15 | 16 |
| the same: expected section shown | 18 | 16 | 17 |
| the same: MRR | 0.571 | 0.540 | 0.550 |
| Time per searched question, p50 and p95 | | 0.78 and 1.07 s | 0.80 and 0.98 s |

The three smoke questions that fail are the known ones: `concept-electronic`, and two follow-ups that need Gemini, which this checkout has no key for.

### Why the everyday-word questions lost

The old numbers were measured when only some 17,000 of the 38,421 judgments were in the index. Checked by hiding things from the search, one at a time:

| Variant | dev: as expected / shown | held out: as expected / shown |
| --- | --- | --- |
| Index as it is (without Delhi) | 19 / 21 | 15 / 16 |
| Without the judgments indexed since the old measurement | 19 / 21 | 17 / 18 |
| Judgments may vote for any section their text names, not only the ones their record cites | 19 / 21 | 15 / 16 |
| At most 2, or at most 3, chunks per judgment in the reranker's pool | 20 / 22 | 14 / 15 |
| At most 4 | 19 / 21 | 14 / 15 |

- With more judgments, those that merely use the same words take more of the 30 places the reranker reads, and one long judgment can take a dozen of them. A section needs two different judgments that name it.
- The corrected citation reader is not the cause.
- The Delhi judgments changed little: one question more in one set, a lower rank in the other.
- A limit per judgment helps one set and hurts the other. **Not adopted.** With 24 questions per set, a difference of one or two says little. Phase 10 has the larger set to decide it.

## Headnotes

The law report prints the reporter's summary before the judgment. Its chunks are marked `headnote`, because they are not the words of the Court. The rule that looks for the end was wrong in
two ways:

- It took running text such as "a Magistrate having such jurisdiction:" for the heading "CRIMINAL APPELLATE JURISDICTION:". 40 Delhi judgments, which have no headnote at all, had 1,042 chunks
  marked as one.
- It missed headings that the scan has spoilt ("JuR1so1cnoN"). In 1,085 of 38,421 Supreme Court judgments the summary therefore counted as the words of the Court.

Now a heading needs capital letters. If there is none, a word that resembles JURISDICTION before a case number counts, and at last the sentence "The Judgment of X and Y, JJ. was delivered by".
Nothing outside the Supreme Court Reports is a headnote. The old and the new rule were compared on all 38,421 judgments: 1,050 change (998 got a mark, 52 moved, none lost one). 87 still
have no mark.

The citation of a Delhi judgment now names the court: "..., High Court of Delhi, para 2".

## Judgments with a second case, a wrong page, or a second copy

The second review found a PDF that is a whole volume, and some with two cases. We then searched the whole collection in five ways: page counts against page ranges (112 differ),
overlapping page ranges (83), title pages inside a PDF (64), headings after a headnote (58), and pairs of almost equal texts (181). We went through the hits and looked at the pages of every record that is corrected. Result: 107 records in
`sources/manifests/sc_corrections.yaml`. 64 hold pages of another case, 28 have a wrong citation, 16 are second copies ([ADR-0017](../decisions/0017-corrections-of-judgments.md)).

At least 30 judgments exist only as the second case in the PDF of another one. They have no record and are not searched ([T3 card](../data/t3.md)).

## Reviews

Three rounds by fresh agents, each on one change:

1. The first headnote rule. Finding: headings spoilt by the scan. Now there is a second look for them.
2. That second look, on all judgments it changed: no wrong mark. Findings: the PDFs with two cases, counsel's arguments (see Limits), other forms of "was delivered".
3. The corrections: all 107 entries read against the texts, none wrong. Three defects in the code, all fixed test-first: a citation stayed corrected after its entry was taken out; an entry
   would have been applied to a repaired PDF; a copy was left out without a word if its original has no text. The fixes themselves were not reviewed again.

## Found on the way

- `POST /admin/catalog/build`, the button in the web app, skipped every Act: it looked in the folders of the old code. Fixed, with a test. The live catalog is built now: 2,353 sections of the six codes.
- The state of the crosswalk in the cache keys did not change if a second write came within one tick of the Windows clock. It now uses the change counter of SQLite.

## Limits

- What counsel argued is printed between the headnote and the judgment in old reports. It is not told apart from the words of the Court (`sc:1952_1_89_109`, `sc:1975_1_327_332` and
  others). The mark comes first there.
- The list of corrections has what these five searches show. A PDF with a second case that also has the right number of pages would not be found.
- Ten Delhi labels are shared by two orders of the same case.
- 50 Delhi judgments have pages without text and wait for OCR, like 356 of the Supreme Court. 309 Delhi files cannot be opened.
- 696 indexed Delhi judgments have no metadata: no case name, only the file name.
- An exact search over all vectors in one request exceeds the client's time limit, so the recall of the graph was not measured here. Phase 3 does that.

## Tests

2,010 unit and integration, 42 infra and 4 network tests pass; `ruff` and `mypy` are clean.

## Verdict

1. Yes. All eight sections show the central text.
2. Yes: 1,727,743 points for as many chunks, from 70,575 documents, all in the graph, no problems.
3. The 86 smoke questions: as before. Everyday words: 38 of 48 show an expected section, 40 did with half the judgments in the index, and in one set it stands lower in the
   list. This is accepted for now and goes to Phase 10.
4. Yes for what was checked: no Delhi chunk is a headnote, the 16 second copies have no points, and every corrected judgment has as many points as chunks. 30 or more judgments are missing.
