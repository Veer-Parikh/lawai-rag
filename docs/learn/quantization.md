# Learn: smaller vectors (quantization)

Our 1,727,743 vectors have 384 numbers of 4 bytes each: 2.7 GB. A search compares the question with some thousands of them, spread all over that space, so
all of it should be in memory. Quantization stores a rough copy that is 4 to 32 times smaller, searches the copy, and looks at a few originals at the end. Code:
[`quantization_config` and `search_params`](../../src/bharat_law/retrieval/qdrant_store.py). Measurements: [`reports/ann/`](../../reports/ann/). First read
[how an index finds neighbours](ann.md); the decision is in [ADR-0016](../decisions/0016-vector-index-configuration.md).

(The int8 *model* in [embeddings and indexing](embeddings-and-indexing.md) is something else: there the weights of the network are rounded, here its results.)

## The kinds

| Kind | Bits per number | One vector | How |
| --- | --- | --- | --- |
| original | 32 | 1,536 bytes | a float |
| `int8` | 8 | 384 bytes | 256 steps between the smallest and the largest value |
| `turbo4` (TurboQuant) | 4 | 192 bytes | first rotates the vector, so that all numbers carry about the same amount of information, then 16 steps |
| `binary2` | 2 | 96 bytes | very low, low, high or very high |
| `binary` | 1 | 48 bytes | above or below zero |

## Rescoring and oversampling

A rough copy finds the right neighbourhood but mixes up the order. The cure has two parts:

1. **Oversampling:** ask the copy for more than you need. With 50 results and a factor of 2 it gives 100.
2. **Rescoring:** read the originals of these 100, compute the exact scores and keep the best 50.

The originals can stay on disk, since only a few are read for each question. This is why compression costs so little here:

| 300,000 vectors, `m` 32, `ef_construct` 256, `hnsw_ef` 256 | Memory | Copy only | Rescored |
| --- | --- | --- | --- |
| originals | 484 MB | | 0.956 |
| `int8` | 139 MB | 0.893 | 0.962 |
| **`turbo4`** | **82 MB** | 0.891 | **0.964** |
| `binary2` | 60 MB | 0.451 | 0.854, with a factor of 4: 0.904 |
| `binary` | 45 MB | 0.276 | 0.619, with a factor of 4: 0.704 |

![Copies of 300,000 vectors](../../reports/ann/quantization_300000.png)

"Memory" is what a search reads at every step: the links of the graph and the vectors it compares.

Two things surprised us:

- **Half the bits of int8, and no loss.** Four bits after a rotation find as much as eight without one.
- **The copy finds as much as the originals,** or a little more. It is not more precise. The copy only decides which way to walk through the graph, and the exact scores at the end are the same.
  Differences of 0.01 are within the accuracy of 500 questions.

## Why one bit is not enough here

Binary quantization works well for models with 1,000 to 3,000 numbers per text: so many yes/no answers still describe a direction. We have 384. Many different passages get
almost the same 384 bits, the right one is not among the 200 candidates, and rescoring cannot find what was never fetched. The curve shows it: more effort in the graph does not help (0.700 at `hnsw_ef` 32, 0.710 at 512).
When a curve is flat like that, the copy is the limit and not the graph.

## What it costs at full size

All 1,727,743 vectors, `m` 32, `hnsw_ef` 256, rescored with a factor of 2:

| Kind | Memory | Disk | Recall@10 | Building |
| --- | --- | --- | --- | --- |
| originals, the old graph (`m` 16) | 2,909 MB | 2.9 GB | 0.942 | |
| `int8` | 1,078 MB | 3.7 GB | 0.954 | 33 min |
| **`turbo4`** | **738 MB** | 3.4 GB | **0.955** | 24 min |

![Copies of all vectors](../../reports/ann/quantization_1727743.png)

Disk space goes up, not down: the originals stay, and the copy comes on top.

## Traps

- **Defaults differ.** Qdrant rescores by default for some kinds and not for others: for `int8` and `turbo4` it does not. `search_params` therefore always says what we want. Without it, recall would have
  fallen from 0.96 to 0.88 without any message.
- **Old code, new index.** A program that knows nothing of the copy uses it without rescoring. That is why the code goes live before the index.
- **`hnsw_ef` hides oversampling.** Qdrant looks at the larger of `hnsw_ef` and `limit` × factor. With 50 results and `hnsw_ef` 256, factors of 1, 2 and 4 find the same best ten. A larger factor
  helps only the places behind them: with 2 instead of 1, 94 instead of 89 of 100 for the whole list of fifty.
- **The memory setting counts too.** The copy takes over where the originals are kept. If they are on disk (`cold`) and nothing else is said, the copy is there as well, and nothing is won. We ask for the copy to be `pinned`.

## Settings

| Setting | Default | Effect |
| --- | --- | --- |
| `BL_FLAGS__INDEX__QUANTIZATION` | `turbo4` | Copy in the collection and in the search: `none`, `int8`, `turbo4` or `binary`. `none` ignores a copy that is there, without a rebuild |
| `BL_RETRIEVAL__RESCORE` | `true` | Read the originals of the candidates again |
| `BL_RETRIEVAL__OVERSAMPLING` | 2.0 | Candidates per wanted result |

A change of the first one takes effect in the collection with the next `ingest.index`. Qdrant then builds the copy and the graph again, and answers from the old ones until they are ready.

## Try it

What does rescoring bring? The same question with and without, on the live collection:

```powershell
@'
from bharat_law.core.config import get_settings
from bharat_law.ingest.embedder import make_embedder
from bharat_law.retrieval.qdrant_store import make_sync_client, search_params
s = get_settings(); client = make_sync_client(s)
vector = make_embedder(s).embed_query("punishment for killing someone in a sudden fight").tolist()
best = {}
for rescore in (False, True):
    s.retrieval.rescore = rescore
    hits = client.query_points("chunks", query=vector, using="dense", limit=10, search_params=search_params(s)).points
    best[rescore] = [hit.id for hit in hits]
print(len(set(best[False]) & set(best[True])), "of 10 are the same")
'@ | python -
```
