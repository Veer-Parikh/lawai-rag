# Learn: reranking and the evidence gate

Search has to look at everything, so it must be cheap. Reranking looks at 30 results, so it can be careful. Code:
[`rerank.py`](../../src/bharat_law/retrieval/rerank.py), [`gate.py`](../../src/bharat_law/retrieval/gate.py).

## Bi-encoder and cross-encoder

The embedding model is a **bi-encoder**: it reads question and passage separately, so passages can be encoded in advance. It never sees
the two together. A **cross-encoder** reads them as one text and can notice that the question asks about *attempt* and the
passage is about the *completed* offence. Nothing can be prepared, so every pair costs a full model run at question time.

## What it costs here

30 pairs on the laptop, measured while the embedding run was using the CPU:

| Model | Tokens per pair | Time |
| --- | --- | --- |
| `ms-marco-MiniLM-L-6-v2` (default) | 512 | 1 to 2.4 s |
| | 256 (default) | 1.3 to 1.5 s |
| | 192 | 0.8 to 1.1 s |
| `bge-reranker-base` | 512 | 10 to 12 s |

These numbers are upper bounds; an idle CPU will be faster. The knobs: fewer candidates, shorter texts, a smaller model, or not
reranking at all.

**The skip rule.** If dense and BM25 agree on the first result, and BM25's first is clearly ahead of its second, reranking would
rarely change the order. We then score only the top three, because the gate still needs to know whether they are any good.

## Scores are not certainty

The model's output goes through a sigmoid to a number between 0 and 1. It was trained on web search, and it is often very sure of itself.
A score of 0.99 means "looks like an answer to this", not "is the law". So the **gate** also asks questions the model cannot:

| Verdict | When |
| --- | --- |
| HIGH | The best match scores at least 0.95, or every section the question names is shown |
| MEDIUM | 0.5 to 0.95; or something named in the question is missing or only mentioned; or the best match or a named section is undated, never commenced, struck down, only explanatory, or worded later than the date asked about |
| LOW | Below 0.5; nothing found; or no named section was found. No LLM call: the system abstains |

"Section 999 IPC" shows why the second check matters. The best match scores 0.96, because it talks about sections of the IPC. The
section does not exist, so the verdict is LOW.

The bands are provisional. Phase 11 sets them from labelled questions.

## Known limits

- "and what is the punishment for that?" gets HIGH: the text matches, but nobody knows what "that" is. The planner now rewrites follow-ups or asks back ([query understanding](query-understanding.md)).
- "Can a six year old be guilty of an offence" prefers an illustration that mentions a child over IPC 82, which says "under seven
  years of age". The score alone therefore no longer decides which sections are shown ([hybrid search](hybrid-search.md)).
