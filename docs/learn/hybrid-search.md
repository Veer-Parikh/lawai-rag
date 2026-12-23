# Learn: hybrid search

Phase 2 put every chunk into two indexes: one by meaning (dense vectors), one by exact words (BM25). This note explains how a
question uses both, and why the best match is not always the right evidence. Code:
[`orchestrator.py`](../../src/bharat_law/retrieval/orchestrator.py), [`search.py`](../../src/bharat_law/retrieval/search.py),
[`fusion.py`](../../src/bharat_law/retrieval/fusion.py), [`evidence.py`](../../src/bharat_law/retrieval/evidence.py).

```text
question ─► embed ─► dense ─┐
        └─────────► BM25 ──┴─► fuse ─► rerank ─► expand ─► trim ─► gate ─► HIGH / MEDIUM / LOW
        └─► the same two searches over Acts only ─► reserved places
        └─► sections the question names ─► looked up directly
```

## Why two searches

They fail in different ways. Dense search understands "killing someone in a sudden fight" but places sections 302 and 304 close
together. BM25 finds "section 302" exactly but knows nothing about synonyms. A result both like is usually good.

## Joining two lists: RRF

Cosine similarities (0 to 1) and BM25 scores (0 to 30 or more) cannot be added. **Reciprocal rank fusion** ignores the scores and
uses only the ranks: a result at rank `r` in a list earns `1 / (60 + r)`, and the sums decide. The 60 keeps rank 1 from
overwhelming everything else. **Weighted fusion** scales both lists to 0..1 and adds them. It keeps the size of the gaps, but one
extreme score can squeeze all the others together. RRF is the default because it needs no tuning.

RRF can run here or inside Qdrant (`fusion_location`). Inside saves a round trip; here we also see each list on its own, which the
skip rule and the search inspector need.

## Filters: before, not after

Asking for 50 results and then throwing away those of the wrong date can leave none. A **pre-filter** makes Qdrant search only among
the points that qualify. The post-filter variant exists for comparison; it has to fetch five times as many. Tests check that both
return the same points.

Dates need care. `as_of=2020-01-01` means: took effect on or before that day, and not repealed by then. IPC 498A was inserted later
than the rest of its Act, on a date we have not curated. It is still found, but labelled `undated`.

## Two things ranking cannot do

- **Guarantee a named section.** For "u/s 304 I.P.C." the section was found, but the reranker could not read the abbreviation and scored it
  0.003. If the question names a section, looking it up is certain and costs a few milliseconds.
- **Protect a minority.** With 1.4 million judgment passages and a few thousand sections, the top 30 for "dying declaration" were
  all commentary. Acts now have their own small search and keep 10 of the 30 places.

## Which sections are shown

Being among the 30 is not enough. "Dying declaration" is not in the Evidence Act; section 32 speaks of a statement "as to the cause of his death".
The reranker compares words and meaning, so it prefers the judgments. Three signals now share three places (`retrieval/law_places.py`):

1. the section the reranker is sure about;
2. the section the found judgments name most often: courts say which section a doctrine belongs to;
3. the sections on which both searches and those judgments agree.

Of 24 questions that were set aside, 19 now show the right section instead of 11. Setting questions aside matters: on the 24 used while building, it is 22,
which is too good to believe.

## From a chunk to evidence

- **Small to big.** Small chunks match precisely; answers need the whole section, with its provisos. We search chunks and return parents.
- **Expansion.** A repealed section brings the section that replaced it. The mapping is marked "not verified" until an admin has checked
  the row.
- **Trimming.** Judgments are cut sentence by sentence, keeping those that share words with the question. Acts are cut only between
  whole clauses.

## Things to try

```powershell
python -I -m bharat_law.benchmarks.smoke --only exact-ipc-304 concept-dying
$env:BL_FLAGS__RETRIEVAL__MODE = "dense"             # then "bm25"; compare the failures
$env:BL_FLAGS__RETRIEVAL__STATUTE_PLACES = "false"   # watch the Acts disappear
```
