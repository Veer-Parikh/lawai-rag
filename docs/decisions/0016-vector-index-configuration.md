# ADR-0016: The vector index: a denser graph, 4-bit copies in memory, and how it was measured

- **Status:** Accepted
- **Date:** 2026-12-24
- **Deciders:** Claude Opus 5.6 (Phase 3; the owner delegated the choice, and asked on 2026-12-24 to finish the phase)
- **Related:** [revamp spec](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md) §5.6, [plan](../superpowers/plans/2026-12-23-phase-3-ann-study.md), [ADR-0003](0003-qdrant-replaces-pinecone.md),
  [ADR-0007](0007-indexing-contracts.md), [Phase 3 audit](../audits/2026-12-24-phase-3.md), [`reports/ann/`](../../reports/ann/), learn notes [ANN](../learn/ann.md) and [quantization](../learn/quantization.md)

## Context

The spec asks for the cheapest configuration that finds at least 95 of 100 true neighbours (recall@10 ≥ 0.95 against exact search). The collection was built with Qdrant's usual values (`m` 16, `ef_construct` 128,
`hnsw_ef` 128, no quantization), and nobody had measured it. **It finds 88.8.** Every dense search reads original vectors, 2.9 GB with the links, through the file cache.

## Decision

The configuration, now the default in `Settings` and `Flags` and applied to `chunks_v1`:

| | Before | Now |
| --- | --- | --- |
| Links per point (`m`) | 16 | **32** |
| Care while building (`ef_construct`) | 128 | **256** |
| Candidates while searching (`hnsw_ef`) | 128 | **256** |
| Copy of the vectors in memory | none | **TurboQuant, 4 bits** (`flags.index.quantization = "turbo4"`) |
| Originals | on disk, read by every search | on disk, read for the 100 best candidates (`rescore`, `oversampling` 2) |

What decided it, all 1,727,743 points, 50 results asked for, 500 queries:

| Index | Memory | `hnsw_ef` | Recall@10 | Questions | Sentences | Among the Acts | p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| as it was: `m` 16, no copy | 2,909 MB | 128 | 0.888 | 0.892 | 0.884 | 0.979 | 5.8 ms |
| | | 256 | 0.942 | 0.944 | 0.940 | 0.993 | 8.2 ms |
| | | 512 | 0.967 | 0.963 | 0.971 | 1.000 | 12.1 ms |
| `m` 32, `int8`, rescored | 1,078 MB | 256 | 0.954 | 0.951 | 0.958 | 0.997 | 8.2 ms |
| | | 512 | 0.980 | 0.982 | 0.978 | 0.999 | 11.4 ms |
| **`m` 32, `turbo4`, rescored** | **738 MB** | **256** | **0.955** | 0.957 | 0.954 | 0.999 | 5.6 ms |
| | | 512 | 0.977 | 0.973 | 0.980 | 1.000 | 7.6 ms |

**Live since 2026-12-24, 12:35 IST: 0.972** (0.970 / 0.973 / 0.997), and 0.988 with `hnsw_ef` 512. That is more than in the test, because the live collection has two large graphs, and each is searched with 256 candidates.
The test builds had one, which is the harder case.

Two other sessions were editing and testing while `int8` was measured, so its times are too high. The choice does not depend on them: both kinds pass, and `turbo4` needs a third less memory.

How it was measured, and why the numbers can be trusted:

1. **A result counts if its exact score is as good as the true one** (within 1e-5), not if its id is the same. The corpus has passages with identical text, and which twin comes first says nothing about an
   index. A result that is better than the truth is an error of the study and stops it.
2. **The exact neighbours are computed with numpy,** not with FAISS as in the roadmap: the study must not depend on an optional package. After each build 20 exact searches in Qdrant have to agree.
3. **"Cheapest" means the least memory, then the lowest p95.** Memory is what a search reads at every step (links, and the copy or the originals), from the server's own size report. Sizes within 2% count as equal.
4. **The floor holds for questions and for sentences, and among the Acts.** For most questions the search sends a second request that looks only for Acts, which are 1 of 100 points. With 500 queries a recall is good to about ±0.01.
5. **The grid runs on 300,000 vectors, the finalists on all.** Recall falls as an index grows, so the small runs only rank.
6. **One graph, filled in the order of the live index.** More graphs find more for the same `hnsw_ef`.
7. **Times are measured from Python, one search after the other.** A Qdrant time contains the request; a FAISS time does not. Compare each only with its own kind.
8. **The index first, then the study.** Rows carry a stamp of the corpus and the queries, and rows with different stamps are never compared. The study waited for the Delhi High Court and the corrected judgments.

And for the code:

9. **A search always says what to do with a copy** (`search_params`): use it with rescoring, or ignore it. Qdrant's own defaults differ from kind to kind.
10. **`ingest.index` brings the collection into line with the settings** (`apply_index_config`), and its checks fail while the dense vectors are not in a graph. That keeps a new collection from being published. For one
    that is live already the checks are a report, since it goes on serving. If the ledger knows fewer than half of the points of a large collection, the run stops before it changes anything: it has the wrong data folder.
11. **A run that writes more than 50,000 points switches graph building off and on again,** also after an error or Ctrl+C. If Qdrant itself is gone at that moment, the next run does it. On 2026-12-24 this was done by hand;
    without it Qdrant built graphs over and over (120 instead of 300 to 500 points/s).
12. **The state of the index is part of the epoch** in the cache keys (graph, copy, and whether Qdrant is still building; ADR-0013). Otherwise results of the old graph would be served until midnight.
13. **The builds of a study go to a second, throwaway Qdrant** (compose profile `bench`), and only collections named `ann_…` are ever created or deleted there.

## Consequences

- A dense search reads 0.74 GB instead of 2.9 GB, finds more, and takes about as long. Disk use of the vectors rises, because the copy comes on top of the originals.
- **The margin over the floor is 0.02,** and it depends on the number of graphs: if Qdrant ever merges the two large ones, expect 0.955. `BL_RETRIEVAL__HNSW_EF=512` gives more (0.988) and takes about half as long again. It needs no rebuild.
- **Inside a filter of medium width recall is lower:** 0.961 live, and 0.942 with one graph, for the judgments that cite IPC 302 (10.6% of the points). See the audit.
- Building the graph for all points takes about 25 minutes on an idle laptop, and took 90 while others used it. Before it was 17. A small update costs more too.
- A program older than this decision searches the copy without rescoring and finds 87 instead of 97 of 100. The code has to be on `main`, and a running API restarted, before the index changes.
- **To go back:** `BL_FLAGS__INDEX__QUANTIZATION=none` ignores the copy at once, without a rebuild. With the old values of all settings, `ingest.index` builds the old graph again (with the originals `cached` instead of `cold`).
- **If Qdrant is restarted during a rebuild, it waits** (`grey`) and answers from the old segments. `ingest.index` wakes it; if that command has ended too, start it again. The same helps after a full disk (`red`):
  Qdrant needs about twice the size of the largest segment for a rebuild, and `ingest.index` does not check that.
- Another embedding model, or a corpus of twice the size, needs the study again: `prepare`, `live`, and the winner at full size, about an hour.

## Alternatives considered

- **`int8`:** as good without a filter, better inside the medium one (0.976 instead of 0.942 for the judgments that cite IPC 302), with half as much memory again. It is the older and better known method. If TurboQuant should turn out to be unreliable, this is the replacement: one setting and a rebuild.
- **1 bit and 2 bits:** 0.71 and 0.91 at best on 300,000 vectors, with four times as many candidates. 384 dimensions are too few for that.
- **Only a larger `hnsw_ef` on the old graph:** 512 would reach 0.967, in 12 ms and with 2.9 GB. It needs no rebuild, and it is what we would do if the index could not be changed.
- **Cells instead of a graph (IVF, IVF-PQ in FAISS):** 0.893 and 0.876 at best on 300,000 vectors with ten results asked for, where graphs reach 0.943. They need less time to build, which is not our problem.
- **ACORN** for filters: lifts the medium filter from 0.942 to 0.998, but needs 278 ms.
- **Qdrant 1.21,** which builds large segments with another algorithm that ignores `ef_construct`: after an upgrade the study has to be repeated.
