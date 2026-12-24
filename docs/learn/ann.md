# Learn: finding near neighbours without comparing everything

Search by meaning asks: which of 1.73 million vectors are nearest to the vector of this question? This note explains how an index answers
that without looking at all of them, what it misses, and what we measured on our own texts. Code:
[`benchmarks/ann/`](../../src/bharat_law/benchmarks/ann/__main__.py), [`qdrant_store.py`](../../src/bharat_law/retrieval/qdrant_store.py).
Decision: [ADR-0016](../decisions/0016-vector-index-configuration.md). Smaller vectors have a [note of their own](quantization.md).

## Exact and approximate

**Exact search** multiplies the question with every vector and keeps the best ten. It is never wrong, and its cost grows with the corpus: 41 ms
for 300,000 vectors on this laptop, so about six times that for all of ours, for one search.

**Approximate search** (ANN) looks at a small part and accepts that it sometimes misses one. The share it finds is the **recall**:

> recall@10 = how many of the ten true nearest neighbours are among the first ten results

A missed neighbour makes no noise. The search still returns fifty results with good scores, and nobody sees that the best section is not one of them. So recall has to
be measured, against exact search, on our own vectors. Until this study nobody had done that here, and the index in use found **88.8%**, not the 95% we want.

## Three ideas

| Idea | How it works | Knob while building | Knob while searching |
| --- | --- | --- | --- |
| **Graph** (HNSW) | Each point is linked to some near ones. A search walks along the links towards the question | `m`: links per point. `ef_construct`: how carefully they are chosen | `hnsw_ef`: how many candidates are kept in view |
| **Cells** (IVF) | The space is divided into cells. A search looks only into the cells nearest to the question | `nlist`: number of cells | `nprobe`: cells to look into |
| **Compression** | Each vector is replaced by a short code. Comparing codes is faster and needs less memory, but is less precise | bytes per vector | how many originals are read again to repair the order |

Compression is not a rival of the other two; it is added to one of them. IVF-PQ is cells with codes, and our index is a graph with codes.

## The triangle

Recall, time and memory pull against each other. You can have any two:

- **more recall, same memory:** look at more candidates (`hnsw_ef`), and pay with time;
- **more recall, same time:** build a better graph (`m`, `ef_construct`), and pay with memory and building time;
- **less memory, same time:** compress, and pay with recall, unless you read some originals again.

## What we saw

500 queries, half of them questions people ask and half sentences from the corpus. "p95" is the time that 95 of 100 searches stay below.

**Families** (FAISS, 300,000 vectors, one thread, ten results):

| Index | Best recall@10 | p95 | Memory |
| --- | --- | --- | --- |
| Compare all | 1.000 | 41 ms | 461 MB |
| Graph, `m` 32 | 0.943 | 2.2 ms | 542 MB |
| Cells, 1,024 of them, looking into 64 | 0.893 | 2.9 ms | 465 MB |
| Cells with codes of 96 bytes, originals read again | 0.876 | 3.0 ms | 33 MB, and the originals somewhere |

![Recall against time for the three families](../../reports/ann/families.png)

The graph wins on our texts at every speed. Cells are the choice when the memory must be tiny or the index must be built in seconds. FAISS and Qdrant agree: with the
same settings their graphs find 0.873 and 0.870.

**A better graph** (Qdrant, 300,000 vectors, `hnsw_ef` 128):

| `m` / `ef_construct` | 64 | 128 | 256 |
| --- | --- | --- | --- |
| 8 | 0.777 in 22 s | 0.811 in 42 s | 0.820 in 78 s |
| 16 | 0.841 in 30 s | 0.870 in 62 s | 0.900 in 122 s |
| 32 | 0.867 in 35 s | 0.906 in 78 s | **0.923 in 163 s** |

![What a better graph costs](../../reports/ann/graph.png)

The links hardly count here: 472 MB with the poorest graph and 484 MB with the best, because the vectors themselves are 460 MB. So the best graph costs mostly building time, and that is
paid once. This changes when the vectors are compressed and the points have payload indexes, for which Qdrant adds links: in the index we chose, more than half of the 738 MB are links.

**Size matters.** With the same settings recall falls when the corpus grows: 0.964 with 300,000 vectors, 0.955 with all 1,727,743. Never choose a configuration from a small sample alone.

**So does the number of graphs.** The live collection has two large ones, because Qdrant fills several segments side by side. Each is searched with 256 candidates, so it finds more (0.972) and takes longer. Compare only builds
with the same number.

## Filters

"Only the IPC" or "only judgments since 2015" can be applied at three moments:

- **afterwards:** search first, throw away what does not fit. If the filter keeps 1 of 1,000 points, almost nothing is left: we got 5 results instead of 50, and a recall of 0.18;
- **before:** make a list of all matching points and compare them all. Exact, but slow for a filter that keeps much;
- **while searching:** walk along the graph, but keep only matching points. The danger is a dead end, when the neighbours are all outside the filter. Qdrant adds extra links for every field with a payload
  index, and compares all points when the filter keeps few of them.

Qdrant chooses between the last two by itself. Our numbers for all vectors, with the graph we chose:

| Filter | Keeps | Recall@10 | p95 |
| --- | --- | --- | --- |
| One Act | 0.1% | 1.000 | 2.8 ms |
| Acts only | 0.8% | 0.999 | 3.5 ms |
| Judgments that cite IPC 302 | 10.6% | 0.942 | 20 ms |
| Judgments only | 98% | 0.957 | 6.8 ms |
| In force | 99.8% | 0.956 | 8.1 ms |

![Searching inside a filter](../../reports/ann/filters_build_m32_turbo4_256.png)

The narrowest filters are the easiest, because Qdrant compares all of their points or nearly all. The one in the middle takes the most time, and in this build it finds the least. **ACORN** also looks at the neighbours of
the neighbours that were filtered out. It lifts that row to 0.998, and needs 278 ms for it. We leave it off.

## Traps we met

- **An index that is not there is perfect.** Without a graph Qdrant compares everything: recall 1.0. The study refuses to measure before the graph is ready.
- **Twins.** The corpus has many passages with the same text. If the index returns the other twin, it has not missed anything. We count a result as right when its *score* is as good as the true one.
- **Several graphs find more than one,** because each is searched on its own. Compare only collections with the same number.
- **Easy queries.** A sentence from the corpus and a question do not have the same recall, and Acts are 1 of 100 chunks but the most important ones. The floor has to hold for each of them.

## Try it

The collection in use, at three efforts (searches only, about a minute after `prepare`):

```powershell
python -I -m bharat_law.benchmarks.ann prepare
python -I -m bharat_law.benchmarks.ann live --hnsw-ef 64 256 512 --limit 50 --out reports/mine
```

Then compare one question at two efforts, without building anything:

```powershell
$env:BL_RETRIEVAL__HNSW_EF = 32; python -I -m bharat_law.benchmarks.smoke --set concept-dev
$env:BL_RETRIEVAL__HNSW_EF = 512; python -I -m bharat_law.benchmarks.smoke --set concept-dev
```

On 2026-12-24 the two runs differed in 1 of 24 questions, although the first one searches far less carefully. BM25, the reranker and the look-up of named sections catch much of what the dense search misses. That is why low recall went unnoticed.
