# Learn: chunking legal text

A search index does not hold documents, it holds **chunks**. The chunk decides what can be found, what the model reads
and what a citation points at. Phase 2 cuts each kind of document in its own way. Code: `src/bharat_law/ingest/chunking/`.

## Why not one chunk per document, or one per paragraph?

- **Too large.** An embedding is one vector of fixed size. Squeeze ten pages into it and the one sentence that matters
  is averaged away. Our model also stops reading at 512 tokens; anything after that is not in the vector at all.
- **Too small.** "Provided that nothing in this section shall apply…" means nothing alone. It matches vaguely, and the
  model cannot tell which section it qualifies.

## Small to search, large to read: parents and children

The way out is to use two sizes:

```text
parent  act:BNS:s103            the whole section                 ──► what the LLM reads (SQLite)
 ├─ child act:BNS:s103(1)       "Whoever commits murder shall…"   ──► what search matches (Qdrant)
 └─ child act:BNS:s103(2)       "When a group of five or more…"
```

A child is precise enough to match. Its `parent_id` leads to the whole provision, so the model sees the punishment, the
proviso and the exceptions together. [`models.py`](../../src/bharat_law/ingest/models.py) defines both and
[`parent_store.py`](../../src/bharat_law/ingest/parent_store.py) keeps them. Both have deterministic ids (UUIDv5 of
document, position and strategy), so running a stage twice overwrites rows instead of duplicating them.

## Three strategies

| Text | Strategy | Why |
| --- | --- | --- |
| Acts ([`statute.py`](../../src/bharat_law/ingest/chunking/statute.py)) | **Structure**: section → sub-section, proviso, explanation, exception, illustration | The drafter already split the text into units that are cited and amended one by one. No overlap: a clause ends where it ends |
| Judgments ([`judgment.py`](../../src/bharat_law/ingest/chunking/judgment.py)) | **Rolling windows** of about 300 tokens with 60 of overlap, inside parents of about 1,500 | An argument flows over paragraphs. Overlap keeps a sentence at a border whole in at least one window |
| Reports ([`document.py`](../../src/bharat_law/ingest/chunking/document.py)) | The same windows | Prose without a reliable structure |

Windows are built from whole sentences where possible ([`windows.py`](../../src/bharat_law/ingest/chunking/windows.py)),
and sizes are counted with the embedding model's own tokenizer. Counting words would be wrong exactly where it hurts:
legal citations break into many tokens.

### The hard part of statutes is knowing where things start

"(2)" opens a sub-section in one place and is a cross-reference in another ("sub-section (2) of section 330"). The
splitter accepts a number only if it is **next in sequence** and **follows the end of a clause**. Finding the sections
themselves is harder still, because the text comes from PDFs with footnote marks, page headers and amendment brackets.
The first version found every section number of every Act, and was still badly wrong. "Explanation 2.—" inside BNS s. 1 was
read as section 2, so the definitions were filed under section 1. In the CPC, the rules listed on the contents pages chained
into the body, and "section 9" held a rule about indigent persons. A complete list of numbers proves nothing. What does:

- **Start at the enacting formula.** Nothing before "BE it enacted by Parliament" is a section.
- **Compare headings, not numbers.** The Act's own arrangement of sections says what each section is called. `heading_mismatches`
  compares them, and `chunk_statute` refuses an Act when more than 10% differ.
- **Compare two copies.** The Gazette and India Code texts of the BNS, BNSS and BSA should agree almost word for word. Where they
  did not, the cause was marginal notes: in a Gazette PDF the notes of a whole page come after its text, so ten headings ended up
  inside the last section.
- **Read the first words of each section.** For a while the parser had every number and every heading of the CrPC right, and section 156 was still not the law: the India
  Code prints what a State changed for itself after the section, with the same number, and that text had replaced the central one. Only an independent reviewer who read
  the quotes noticed ([ADR-0012](../decisions/0012-central-text-and-clause-names.md)).

### Broken words

Printed columns break words at the line end, and the PDF reader marks the break with an invisible character: `Govern\x02ment`. About
a quarter of the judgment chunks had at least one. BM25 cannot match such a word and the embedder sees fragments.
[`hyphens.py`](../../src/bharat_law/ingest/hyphens.py) mends them the way the same document writes the word elsewhere.

### Judgments need cleaning first

Law reports print margin letters (A–H), page numbers and running heads on every page. Left in, "SUPREME COURT REPORTS"
would be in a hundred thousand chunks. `clean_pages` removes lines that repeat at page edges. The **headnote** is written
by the reporter, not the court, so its chunks are marked `kind="headnote"` and can be filtered or ranked differently.
It ends at a heading such as "CRIMINAL APPELLATE JURISDICTION:". Running text can look the same: "a Magistrate having such jurisdiction:
Provided that" once made the first 40 passages of a judgment a "headnote". Only the Supreme Court's law report has headnotes, so High Court
copies are never searched for one.

In one report of forty the scan has spoilt the heading: "JuR1so1cnoN", "WRISDICTION". If nothing clean is found, a second look takes the first word in capitals that
resembles JURISDICTION (more than 60 % of its letters, `difflib`) and stands before a case number. A mark in the last tenth of a text does not count: it is the heading of the next case
on the same page. The last resort is the sentence "The Judgment of X and Y, JJ. was delivered by" in the first half of the text. 87 of 38,421 judgments
still have no mark. Their headnote, if they have one, counts as the words of the Court.

About sixty PDFs of the collection hold two judgments, and the second would have been cited under the name of the first. Which pages belong to a case is
written down by hand in [`sc_corrections.yaml`](../../src/bharat_law/sources/manifests/sc_corrections.yaml), with wrong citations and second copies;
`normalize` empties the other pages, so page numbers stay right.

## The contextual header

Each chunk is embedded with a line saying where it is from:

```text
Bharatiya Nyaya Sanhita, 2023 (BNS) › CHAPTER VI OF OFFENCES AFFECTING THE HUMAN BODY › Section 103. Punishment for murder
(1) Whoever commits murder shall be punished with death or imprisonment for life, …
```

Without it, sub-section (1) never says "BNS" or "103", and a search for "BNS 103" cannot find it. The header is stored
apart from the text (`Chunk.header`), so it is never quoted as if it were law.

## Law has dates

Similar text is not current text. A T0 chunk carries `effective_from` and, for the repealed Acts, `effective_to`, so a
later phase can ask for the law on a given day. BNS s. 106(2) was enacted but never commenced: it is marked `not_in_force`
and has no dates, so a date filter cannot return it. IEA
s. 65B was inserted long after 1872, on a date we have not curated: it is marked `inserted_later` and gets no start date, because a
wrong date is worse than a missing one. For other Acts we know only the date of the copy (`text_as_of`), and
that is all the chunk claims.

## Settings

| Setting | Default | Effect |
| --- | --- | --- |
| `BL_CHUNKING__CHILD_TOKENS` / `OVERLAP_TOKENS` | 300 / 60 | Window size for judgments and reports |
| `BL_CHUNKING__PARENT_TOKENS` | 1500 | How much the model reads around a match |
| `BL_CHUNKING__STATUTE_CHILD_TOKENS` | 400 | A longer clause is split further |
| `BL_FLAGS__CHUNKING__STATUTE`, `…__JUDGMENT` | `hierarchical`, `rolling` | `baseline` (one chunk per section; fixed 400/50 windows) is the comparison for the Phase 11 ablation |
| `BL_FLAGS__CHUNKING__CONTEXT_HEADER` | `true` | Leave the header out |
| `BL_FLAGS__CHUNKING__HEADNOTES` | `true` | Tell headnotes and body apart |

## What we saw

- 1.42 million chunks from 38,568 documents, against a cap of 3 million. The Acts give 13,036, the reports 18,360, the judgments the rest.
- Chunks average 244 tokens in judgments and 111 in the Acts: most sub-sections are short, so their parent matters.
- The whole Supreme Court corpus takes about 15 minutes to chunk. Embedding it takes 14 hours. Get the text right first.

## Try it

```powershell
python -I -m bharat_law.ingest.chunk --tier t0     # nothing to do the second time: the ledger knows
```

Look at a section and its children (`.venv` active, from the repo root):

```powershell
python -c "from bharat_law.core.config import get_settings as g; from bharat_law.ingest.parent_store import parent_store as p; [print(c.anchor, c.kind, c.token_count, c.text[:90]) for c in p(g()).chunks_for('indiacode:BNS') if c.anchor.startswith('act:BNS:s103(')]"
```

Then try `act:IPC:s300` in `indiacode:IPC` (exceptions and illustrations), and `act:BNS:s106(`, printing `c.payload` to compare `(1)` and `(2)`.

Questions to think about: what would happen to recall if `CHILD_TOKENS` were 100? What would the overlap cost in disk at 200?
Why is a section with no sub-sections both the parent and its only child?
