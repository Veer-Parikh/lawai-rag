# ADR-0007: Indexing contracts: server-side BM25, ONNX Runtime directly, a reusable vector store

- **Status:** Accepted
- **Date:** 2026-12-22
- **Deciders:** Claude Opus 5.6 (Phase 2 implementation, inside the approved revamp spec)
- **Supersedes:** none (fills in ADR-0003)
- **Related:** revamp spec §5.2–5.4, [Phase 2 plan](../superpowers/plans/2026-12-22-phase-2-chunking-and-indexing.md),
  `src/bharat_law/ingest/{embedder,vector_store,parent_store,index,legal_text}.py`,
  `src/bharat_law/retrieval/qdrant_store.py`

## Context

Phase 2 turns normalised text into a searchable index on a 4-core laptop without a GPU. Embedding the Supreme Court
corpus takes most of a day, so work must never be repeated. Exact legal references ("s. 302 IPC", "65B", "103(2)") must
match exactly, and BM25 has to treat documents and queries alike. The spec left several contracts open.

## Options considered

| Question | Chosen | Not chosen, and why |
| --- | --- | --- |
| Sparse vectors | Qdrant's own `qdrant/bm25` inference (server side), after our `normalize_legal` | FastEmbed BM25 in the client: a second tokenizer to keep in step, and sparse vectors to compute and send |
| Dense runtime | `onnxruntime` + `tokenizers` on a pinned int8 export of `bge-small-en-v1.5` | FastEmbed: does not let us pin the file and revision; `sentence-transformers`: pulls in torch, and fp32 ran at about a third of the speed |
| Where vectors live | A SQLite store keyed by the hash of the embedded text, one file per model revision | Only in Qdrant: rebuilding the collection (new HNSW or quantization settings, Phase 3) would mean embedding again |
| Text in Qdrant payloads | None; `ParentStore` (SQLite) holds the text | Text in payloads: more RAM and disk, and a second copy that can disagree |
| Going live | Build `chunks_v1`, verify it, then move the alias `chunks` | Writing to a fixed name: a half-built or broken index would serve answers |

## Decision

1. Documents and queries both pass through `bm25_document()`: `bm25_text`, then `qdrant/bm25` with the same options.
   `bm25_text` is `normalize_legal` plus one joined token per provision named with its Act (`ipcx304`, `bnsx103x2`). A
   chunk repeats its own provision's token three times, so the provision outranks texts that mention it.
   The dense side embeds the original text; only queries get the BGE instruction prefix.
2. The embedding model is a file with a pinned Hugging Face revision. The collection's metadata names the model, and the
   indexer refuses to add vectors from another model.
3. Anchors extend the `act:<CODE>:s<n>` form used since Phase 1:
   - clauses: `act:BNS:s103(1)`, then `:prov1`, `:expl1`, `:exc1`, `:ill1`; Articles: `act:COI:a21`;
   - outside the sections: `act:<CODE>:preamble`, schedules `act:<CODE>:sch:pg<n>`, and `act:<CODE>:sor:pg<n>` for the
     Bill's Statement of Objects and Reasons (`kind="reasons"`, which is not law and has no dates);
   - judgments: `<doc_id>:p<paragraph>`, or `:pg<page>` where paragraphs are not numbered; reports: `doc:<doc_id>:p<n>`.
4. Legal time in the payload follows R2. T0 provisions carry `effective_from` / `effective_to` from `legal/acts.py`. A
   provision that was never commenced (BNS s. 106(2)) carries `not_in_force` and no dates. A section with
   a letter (IEA 65B) was inserted by an amendment whose date is not curated: it carries `inserted_later` instead of
   `effective_from`. Every consolidated copy carries `text_as_of`; for Acts outside T0 that is the only date.
5. Every stage is idempotent and resumable. The ledger key names what the result depends on (`doc_id@v1`,
   `doc_id@v1@<model>`, `doc_id@chunks_v1`) and the row's hash changes when any input changes: the record, the
   text file, the Act's curated dates, the chunking code and settings, the model, `BM25_VERSION`. A document whose new version
   has no readable text is withdrawn from the store and the collection. Between stale law and no law, we choose no law (R2, R3).
6. The alias moves only after `Indexer.verify()` passes: every T0 and T1 Act present, point count, payload indexes, dense
   self-search, and the exact references in `ACCEPTANCE`. The first of them is "Section 302 IPC". A collection that lacks documents
   never takes over from another live one.
7. A statute whose headings differ from its own arrangement of sections in more than 10% of cases is refused, not indexed.

## Consequences

- The sync client is created with `cloud_inference=True` ("the server does the inference"). Without it, `qdrant-client`
  passes texts through a buffer that is not thread-safe, and parallel uploads crash or swap texts between points.
- Phase 3 can rebuild collections with other settings from the stored vectors in minutes instead of hours.
- Changing chunking code after a run needs a new version constant (`VERSION`, `PROSE_VERSION`), or finished documents are
  skipped. Changing the embedding model needs a new `corpus_version`.
  - Exception, used once on 2026-12-24: the rule for the end of a headnote changed the chunks of 1,031 of 70,444 judgments. The new and the old rule were compared on every text, and
    only those judgments were done again, by removing their rows for `chunk`, `embed` and `upsert` from the ledger. A new version would have written all 1.7 million points again.
    This is safe only with such a full comparison; the marks in the ledger do not show which rule was used.
- After re-chunking, run `embed` before `index`: `index` withdraws points whose chunks changed and have no vectors yet.
- BM25 depends on Qdrant ≥ 1.15.2 (server-side inference). Moving to another store would need a client-side BM25.
- The first verification of an incremental update happens after the write: `index` adds to the live collection. A change
  that touches many documents should build a new `corpus_version` instead.
- Text normalisation is part of the index. Changing `bm25_text` means upserting every point again.
