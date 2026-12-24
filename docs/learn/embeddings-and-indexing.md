# Learn: embeddings and indexing

After chunking we have text. This note explains how it becomes searchable in two ways at once, by **meaning** and by
**exact words**, and how the index is built without ever serving a half-finished one. Code:
[`embedder.py`](../../src/bharat_law/ingest/embedder.py), [`embed.py`](../../src/bharat_law/ingest/embed.py),
[`index.py`](../../src/bharat_law/ingest/index.py), [`qdrant_store.py`](../../src/bharat_law/retrieval/qdrant_store.py).

```text
chunks (SQLite) ──► embed ──► vectors (SQLite, by text hash) ──┐
      │                                                        ├──► Qdrant chunks_v1 ──► verify ──► alias "chunks"
      └────────────► normalize_legal ──► BM25 (in Qdrant) ─────┘
```

## Dense vectors: search by meaning

An embedding model maps a text to a point in space so that texts with similar meaning lie close together. We use
`bge-small-en-v1.5`: 384 numbers per text. Three details matter more than they seem to:

- **Pooling.** The model gives one vector per token. BGE was trained to put the meaning of the whole text into the first
  one (`[CLS]`), so we take that. Averaging them instead would work badly without any error message.
- **The query prefix.** BGE expects an instruction before a *query* and nothing before a *passage*. `embed_query` and
  `embed_documents` are two methods so nobody can forget it.
- **Normalisation.** Vectors are scaled to length 1, so cosine similarity is a plain dot product.

### Making it fast enough on a laptop

- **int8 quantization** stores the model's weights in 8 bits instead of 32. It ran about 2–3 times faster than fp32 here,
  and its vectors had a mean cosine of 0.997 with the fp32 ones (minimum 0.993).
- **Processes, not threads.** Four processes with one thread each beat one process with four threads (26.6 against 20
  chunks/s): there is less waiting for each other inside one small matrix product.
- **Sort by length.** A batch is padded to its longest text. Batches of similar length waste less work.

### Never compute a vector twice

The vector store's key is the **hash of the embedded text**, and there is one file per model revision. The same text gives
the same vector, so repeated text is embedded once, and changing HNSW settings costs no embedding time. The hash covers the
contextual header too, because the header changes the vector.

## Sparse vectors: search by exact words

Dense search puts "section 302" and "section 304" close together: both are about homicide. For a lawyer they are different
offences. **BM25** scores exact words: a rare word counts more (IDF), repeating it helps less and less, and long texts get no
unfair advantage. Qdrant computes it itself (`qdrant/bm25`): we send text, it stores term weights and applies IDF at query time.

A general tokenizer splits at punctuation, which breaks legal references. So
[`normalize_legal`](../../src/bharat_law/ingest/legal_text.py) rewrites them first, for documents **and** queries:

| Written | Indexed as | Reason |
| --- | --- | --- |
| `u/s 302 I.P.C.` | `section 302 ipc` | One name per Act, one word for "section" |
| `65-B` | `65B` | Otherwise it becomes `65` and `b` |
| `103(2)` | `103 103x2` | Finds the section, and prefers the sub-section |

One more step was needed. To BM25, "304" and "ipc" are two unrelated words, so the CrPC's table of offences, full of both,
outranked section 304 itself. `bm25_text` therefore adds one token per provision that is named with its Act (`ipcx304`), and
a section repeats its own token, because it is *about* the reference while other texts only mention it. A bare "section 65B"
gets no token: guessing the Act would be worse than missing it.

Phase 4 joins the two result lists. Phase 2 only makes sure both exist on every point.

## HNSW: finding neighbours without looking at everything

Comparing a query with every vector is exact and slow. **HNSW** is a graph in which each point links to some near neighbours
(`m`, here 32). A search walks along the links towards the query. `ef_construct` (256) is how carefully links are chosen
while building; `ef` (256) is how widely a search looks. More of each means better recall and more time or memory. We measured how
much: [near neighbours](ann.md). What a search compares are not the vectors themselves but [small copies](quantization.md).

Two choices in `create_collection`:

- **Defer the graph.** `indexing_threshold=0` turns building off during the bulk load, and `enable_indexing` turns it on
  once at the end. Otherwise Qdrant builds graphs for small segments, then throws them away when it merges them.
  The same happens when a run writes more than 50,000 points into the live collection. Before that rule, on 2026-12-23, every point was written again (a new BM25 text): Qdrant kept
  seven of eight processor threads busy with such graphs and the run fell to 120 points/s. With the threshold set to 0 by hand it did 300 to 500, and one
  build at the end took 17 minutes. During that time a search finds everything, but compares more vectors one by one.
- **Create payload indexes first.** Qdrant adds extra links for indexed fields, so a filtered search ("only the IPC")
  does not run into a dead end. It can do so only for fields that are indexed when the graph is built.

## Building safely

- **Resume.** Every stage writes a row to the ledger after its data is stored. If a run is killed between the two, the work
  is done again onto the same ids, which changes nothing.
- **Replace, don't add.** When a document's text changes, all its old points are deleted first. A stale provision must not
  stay searchable (rule R2). The same goes for a document whose new version is an unreadable scan: its old points are withdrawn.
- **Verify, then publish.** Readers use the *alias* `chunks`. It moves to the new collection in one atomic step, and only
  after the checks pass: every Act present, number of points, payload indexes, vectors that find themselves, and exact references such as
  "Section 302 IPC". If a check fails, the old collection keeps serving.
- **Suspect silence.** The first real upload crashed inside the Qdrant client: two upload threads shared a buffer that is not
  thread-safe. The crash was luck, since the same race could give a point another section's words without any error. The
  tests had passed because their documents fitted in one batch. `test_parallel_uploads_keep_each_text_with_its_own_point`
  now checks 400 sections one by one.
- **Order by usefulness.** Statutes first, then judgments citing the criminal Acts from newest to oldest, then the rest. A run
  stopped after three hours leaves the most useful part done.

## Settings

| Setting | Default | Effect |
| --- | --- | --- |
| `BL_FLAGS__EMBEDDER__MODEL` | `bge-small-en-v1.5` | Another model needs a new corpus version |
| `BL_EMBED__WORKERS` / `BL_EMBED__BATCH_SIZE` | 4 / 8 | Processes and texts per batch. Lower the workers to keep the laptop free |
| `BL_INDEX__CORPUS_VERSION` | `v1` | Name of the collection: `chunks_v1` |
| `BL_INDEX__HNSW_M` / `BL_INDEX__HNSW_EF_CONSTRUCT` | 32 / 256 | Graph density and build effort |
| `BL_INDEX__MAX_CHUNKS` | 3,000,000 | Hard cap on the corpus (rule R8) |

## What we saw

- Embedding: 27.4 chunks/s, so 14 hours for 1.39 million judgment chunks. The order matters: the judgments citing the criminal Acts
  are done after 4.6 hours.
- Upload: 800 to 1,100 points/s. Qdrant used less than 250 MB of memory for 39,000 points.
- Disk: 3.5 KB per point in Qdrant. The dense vector is 1.5 KB of that; the BM25 weights and payload indexes are most of the rest.
- Asking BM25 for "s. N <Act>" for all 2,365 sections of the six criminal Acts puts the right section first 2,363 times. Dense search
  finds almost none of the references we tried by hand, but answers "killing someone in a sudden fight" without a section number.

## Try it

```powershell
python -I -m bharat_law.ingest.embed --tier t3 --max-minutes 10
python -I -m bharat_law.ingest.index --tier t3
```

Search the live index both ways and compare:

```powershell
@'
from bharat_law.core.config import get_settings
from bharat_law.ingest.embedder import make_embedder
from bharat_law.retrieval.qdrant_store import bm25_document, make_sync_client
s = get_settings(); q = "Section 302 IPC"; client = make_sync_client(s)
for using, query in (("bm25", bm25_document(q)), ("dense", make_embedder(s).embed_query(q).tolist())):
    print(using)
    for hit in client.query_points("chunks", query=query, using=using, limit=5, with_payload=["anchor"]).points:
        print(f"  {hit.score:.3f}  {hit.payload['anchor']}")
'@ | python -
```

Then ask something without a section number ("punishment for killing someone in a sudden fight") and compare again. Open
http://localhost:6333/dashboard to see the collection, its segments and its payload.
