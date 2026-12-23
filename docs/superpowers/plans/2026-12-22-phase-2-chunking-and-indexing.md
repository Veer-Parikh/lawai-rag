# Phase 2: Chunking and Indexing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the normalised T0–T3 text into anchored parent/child chunks, embed them, and serve them from one Qdrant
collection behind the alias `chunks`, with dense and BM25 vectors on every point.

**Architecture:** three resumable CLIs, `ingest.chunk → ingest.embed → ingest.index`, each skipping documents the stage
ledger already marks done for their current content. Chunks live in SQLite, one file per corpus version. Dense vectors
live in a second SQLite file keyed by a hash of the embedded text, so a re-chunk or a new collection never re-embeds
unchanged text. Qdrant holds vectors and filterable payload only, never chunk text.

**Tech Stack:** onnxruntime, tokenizers, huggingface-hub (model download), qdrant-client, SQLite.

**Spec:** [revamp design](../specs/2026-12-21-rag-learning-revamp-design.md) §5.2–5.5, §5.14.
**Roadmap:** [Phase 2](2026-12-21-revamp-roadmap.md#phase-2-chunking-and-indexing). **Branch:** `revamp`.
**Execution:** Native (the owner delegated the choice). Every task depends on the types of the one before it.

## Facts this plan relies on (measured 2026-12-22)

| Fact | Consequence |
| --- | --- |
| Qdrant 1.20.4 server-side `qdrant/bm25` ranks IPC 302 first for "section 302 IPC"; `65B` stays one token; `103x2` (a joined `103(2)`) stays one token. Options must be a plain dict over gRPC. | Server-side BM25, with our own normalisation before it. No client-side encoder is built unless the acceptance test fails. |
| `bge-small-en-v1.5` int8 (Xenova export) vs the official fp32: mean cosine 0.997, twice the speed. FastEmbed ships fp16 only. | onnxruntime directly, int8, no FastEmbed dependency. |
| 4 processes × 1 thread: ~7,000 tokens/s; 1 process × 4 threads: ~5,300. | Process pool, 4 workers. |
| T3 is 1,378 MB of text, about 17 hours of embedding. 10,205 judgments (447 MB) cite a criminal Act. | `embed` works in priority order (criminal-citing first, newest first) and takes `--max-minutes`. |
| C: has 8 GB free and holds Docker's disk image. D: has 169 GB. | Chunk store, vectors and model on D: (`data_dir`). The T3 index needs the owner to make room on C:. |
| `parse_sections` puts whole schedules into the last section (BNSS s. 531: 190k characters) and misses sections that start `[4. Penalty`. | Task 4 fixes both. |

## Global Constraints

- Anchors: `act:{CODE}:s{section}`, `act:COI:a{article}`, `sc:{id}:p{para}`, `doc:{doc_id}:p{page}`. Additions in this phase:
  - statute parts: `act:BNS:s103(1)`, `…:expl1`, `…:prov1`, `…:ill1`; schedules `act:BNSS:sch:pg{page}`;
  - a judgment without numbered paragraphs uses `sc:{id}:pg{page}`. `{id}` is the part of `doc_id` after `sc:`.
- Chunk IDs are `uuid5` of `doc_id | anchor | ordinal | chunker` and never depend on the corpus version.
- Statute children: one per sub-section, proviso, explanation or illustration; longer than 400 tokens is split again. Judgment
  children: ~300 tokens, ~20% overlap; parents ~1,500 tokens. Baseline: 400/50 tokens, or one chunk per section.
- `effective_from` / `effective_to` are set for T0 Acts only (from `legal/acts.py`). A provision excluded from commencement
  (BNS 106(2)) has **no** `effective_from`, so a temporal filter never returns it. T1 carries neither.
- Corpus cap ≤ 3M chunks. Every new technique has a flag; every step runs inside `stage(...)`.
- No chunk text in logs, traces or Qdrant payloads. Unit tests need no model, network or infra.

## Review Focus

- **A run is killed half way.** Re-running continues; nothing is embedded or upserted twice, no document is half-indexed and
  marked done. (Tasks 6–8: `test_rerun_*`)
- **A document's text changes.** Its old chunks and points disappear; no stale provision stays searchable.
  (Task 6 `test_changed_document_replaces_its_chunks`, Task 8 `test_reindexing_a_changed_document_removes_stale_points`)
- **A build fails verification.** The alias keeps pointing at the old collection.
  (Task 8 `test_alias_is_not_swapped_when_verification_fails`)
- **Near-miss sections.** "302" vs "304", "65" vs "65B", "103(1)" vs "103(2)" stay distinct tokens and distinct anchors.
  (Tasks 2, 4)
- **A cross-reference inside a section** ("sub-section (2) of section 330") is not mistaken for a sub-section start.
  (Task 4 `test_cross_references_do_not_split`)

---

### Task 1: Settings, types and the chunk store

**Files:** Modify `pyproject.toml`, `core/config.py`, `.env.example`, `ingest/ledger.py`. Create `ingest/models.py`,
`ingest/parent_store.py`. Test `tests/unit/ingest/test_parent_store.py`, `tests/unit/core/test_config.py`.

**Produces:**

- `PathSettings.chunks_dir`, `.vectors_dir`, `.models_dir` (under `data_dir`).
- `IndexSettings(corpus_version="v1", alias="chunks", upsert_batch=256, upsert_workers=2, hnsw_m=16, hnsw_ef_construct=128,
  timeout_s=120)` as `Settings.index`; `EmbedSettings(workers=4, batch_size=8, query_cache_size=2048)` as `Settings.embed`;
  `ChunkingSettings(child_tokens=300, overlap_tokens=60, parent_tokens=1500, statute_child_tokens=400, baseline_tokens=400,
  baseline_overlap=50)` as `Settings.chunking`.
- `Parent(parent_id, doc_id, anchor, title, text, token_count)`.
- `Chunk(chunk_id, parent_id, doc_id, anchor, kind, seq, header, text, token_count, chunker, corpus_version, payload)`, with
  properties `embed_text` (`header + "\n" + text`, or `text`) and `text_hash` (sha256 of `embed_text`).
- `ParentStore(path)`: `replace_document(doc_id, parents, chunks)` (atomic), `get_parents(ids)`, `chunks_for(doc_id)`,
  `by_anchor(anchor)`, `counts() -> dict[str, int]`, `close()`. `parent_store(settings, corpus_version=None)`.
- Ledger stages `chunk`, `embed`, `upsert`, and `StageLedger.done_keys(stage) -> dict[str, str | None]` for bulk skips.

- [ ] Tests: `test_replace_document_removes_the_old_chunks`, `test_get_parents_keeps_the_requested_order`,
  `test_by_anchor_returns_every_document_with_that_anchor`, `test_embed_text_has_the_header_when_present`,
  `test_failed_replace_leaves_the_old_rows`. Fail → implement → pass → commit.

### Task 2: Legal text normalisation

**Files:** Create `ingest/legal_text.py`. Test `tests/unit/ingest/test_legal_text.py`.

**Produces:** `normalize_legal(text: str) -> str`, applied to documents and queries alike.

- [ ] Test table (input → tokens present):

| Input | Output contains | Not |
| --- | --- | --- |
| `u/s 302 I.P.C.` | `section 302 ipc` | `u/s` |
| `Sec. 65-B of the Indian Evidence Act, 1872` | `section 65B`, `iea` | `65-B` |
| `s. 103(2) BNS` | `section 103 103x2 bns` | |
| `ss. 138, 141` | `section 138, 141` | |
| `A.I.R. 1965 S.C. 1` and `John S. Smith` | unchanged | `section` |
| `Constitution Bench` / `Constitution of India` | `Constitution Bench` / `coi` | |

  Also `test_near_miss_sections_stay_distinct` (302/304, 65/65B, 103(1)/103(2)). Commit.

### Task 3: Tokenizer and embedder

**Files:** Create `ingest/embedder.py`. Test `tests/unit/ingest/test_embedder.py`, `tests/integration/test_embedder_model.py`
(marked `network`).

**Produces:** `ModelSpec(name, repo, revision, onnx_file, dim, query_prefix)`; `MODELS["bge-small-en-v1.5"]` pinned to revision
`ea104dacec62c0de699686887e3f920caeb4f3e3`, 384 dimensions; `ensure_model(settings) -> Path`;
`count_tokens(texts) -> list[int]` via `TokenCounter(path)`; `class Embedder: embed_documents(texts) -> np.ndarray`,
`embed_query(text) -> np.ndarray` (LRU, bge query prefix). Rows are CLS-pooled, L2-normalised float32.

- [ ] Unit tests with a fake session: `test_rows_come_back_in_input_order` (batches are sorted by length inside),
  `test_vectors_are_unit_length`, `test_query_prefix_only_on_queries`, `test_query_cache_hits`,
  `test_unknown_model_name_is_rejected`. Network test: similar sentences score above dissimilar ones. Commit.

### Task 4: Statute chunker

**Files:** Modify `legal/provisions.py`. Create `ingest/chunking/{__init__,windows,statute}.py`.
Test `tests/unit/legal/test_provisions.py`, `tests/unit/ingest/chunking/test_statute.py`.

**Produces:** `split_schedules(pages) -> tuple[list[str], list[tuple[int, str]]]` in `provisions.py`;
`CountTokens = Callable[[list[str]], list[int]]`; `pack(units, max_tokens, overlap_tokens)` in `windows.py`;
`act_code_for(record) -> str`; `chunk_statute(record, pages, *, settings, count_tokens, corpus_version) -> Chunked` where
`Chunked(parents, chunks)`.

Sub-sections are found in sequence: `(1)` opens a section or follows a dash, then `(n+1)` must follow sentence punctuation. A
trailing `CHAPTER …` heading is cut from the section text and names the chapter of the sections after it.

- [ ] Tests: `test_bracketed_section_start_is_found` (`[4. Penalty…`), `test_schedule_is_not_part_of_the_last_section`,
  `test_subsections_become_children_with_anchors`, `test_cross_references_do_not_split`,
  `test_provisos_explanations_and_illustrations_are_children`, `test_chapter_heading_moves_to_the_next_section`,
  `test_repealed_act_has_effective_to`, `test_bns_106_2_has_no_effective_from`, `test_t1_has_no_effective_dates`,
  `test_constitution_uses_article_anchors`, `test_baseline_is_one_chunk_per_section`,
  `test_context_header_flag`, `test_no_text_is_lost`. Commit.

### Task 5: Judgment and document chunker

**Files:** Create `ingest/chunking/judgment.py`, `ingest/chunking/document.py`. Test alongside.

**Produces:** `chunk_judgment(...)` and `chunk_document(...)` (T2 reports, notifications), same signature and return type as
`chunk_statute`; `chunk_record(...)` in `chunking/__init__.py` dispatches on `doc_type`.

The headnote is everything before "JURISDICTION:" or "Judgment of the Court was delivered by". Margin letters, bare page
numbers and "SUPREME COURT REPORTS" running heads are dropped. A paragraph number counts only if it advances by 1–3.

- [ ] Tests: `test_margin_letters_and_running_heads_are_dropped`, `test_headnote_children_are_marked`,
  `test_headnotes_flag_off_marks_nothing`, `test_paragraph_anchors_follow_the_numbering`,
  `test_unnumbered_judgment_uses_page_anchors`, `test_windows_respect_the_token_limit_and_overlap`,
  `test_sentence_window_variant`, `test_baseline_variant`, `test_payload_has_court_year_and_cited_sections`
  (`act:BNS:s103(1)` also yields `act:BNS:s103`), `test_report_uses_page_anchors`. Commit.

### Task 6: Chunk runner

**Files:** Create `ingest/chunk.py`. Test `tests/unit/ingest/test_chunk_runner.py`.

**Produces:** `chunk_all(registry, ledger, store, settings, *, tier=None, limit=None, workers=None) -> dict[str, int]`, and the CLI
`python -I -m bharat_law.ingest.chunk [--tier] [--limit] [--workers]`. Ledger fingerprint = hash of content sha + chunker
version + chunking flags and settings. A document that yields no chunks is `failed`, not `ok`. The run stops above 3M chunks.

- [ ] Tests: `test_rerun_skips_done_documents`, `test_changed_document_replaces_its_chunks`,
  `test_changed_chunking_flags_rechunk`, `test_needs_ocr_documents_are_skipped_visibly`, `test_zero_chunks_is_a_failure`,
  `test_chunk_cap_stops_the_run`. Commit.

### Task 7: Embedding runner

**Files:** Create `ingest/vector_store.py`, `ingest/embed.py`. Test `tests/unit/ingest/test_embed_runner.py`.

**Produces:** `VectorStore(path, dim)`: `put(hashes, vectors)`, `get(hashes) -> dict[str, np.ndarray]`, `missing(hashes)`, `count()`;
`priority(record)`; `embed_all(..., max_minutes=None) -> EmbedReport(documents, embedded, reused, seconds, vectors_per_s, stopped)`;
CLI `python -I -m bharat_law.ingest.embed [--tier] [--limit] [--max-minutes]`.

- [ ] Tests: `test_rerun_embeds_nothing`, `test_unchanged_text_is_reused_across_corpus_versions`,
  `test_priority_puts_criminal_judgments_first`, `test_time_budget_stops_between_groups`,
  `test_document_is_done_only_when_all_vectors_exist`. Commit.

### Task 8: Qdrant schema and indexer

**Files:** Create `retrieval/__init__.py`, `retrieval/qdrant_store.py`, `ingest/index.py` (class `Indexer`; the roadmap's
`indexer.py`, named like the other CLIs). Modify `core/metrics.py`. Test `tests/unit/ingest/test_indexer.py`,
`tests/integration/test_index_infra.py` (`infra`).

**Produces:** `collection_name(settings, corpus_version)`; `create_collection`, `bm25_document(text)`; `Indexer`:
`build(corpus_version)` (HNSW deferred with `indexing_threshold=0`, then restored), `verify(corpus_version) -> list[str]`,
`swap_alias(corpus_version)` (refuses unless `verify` is empty), `upsert_incremental(doc_ids)`; CLI
`python -I -m bharat_law.ingest.index [--tier] [--no-publish]`. Metrics `bl_index_points_total`, `bl_index_seconds{step}`.

- [ ] Infra tests on throwaway collections: `test_section_302_ipc_ranks_first`, `test_dense_and_sparse_on_the_same_point`,
  `test_payload_indexes_exist`, `test_temporal_filter_excludes_106_2`, `test_rerun_upserts_nothing`,
  `test_reindexing_a_changed_document_removes_stale_points`, `test_alias_is_not_swapped_when_verification_fails`,
  `test_incremental_document_is_searchable`. Commit.

### Task 9: Run it, measure it, write it down

- [ ] Chunk, embed and index T0–T2. Run the "Section 302 IPC" acceptance test on the live index.
- [ ] Chunk T3. Embed a timed T3 pilot and index it; record vectors/s, bytes per point, build time and peak memory; project the
  full run and its disk need. The full T3 run waits for the owner's go-ahead (hours of CPU, disk on C:).
- [ ] Docs: `docs/learn/chunking.md`, `docs/learn/embeddings-and-indexing.md`, ADR-0007 (server-side BM25, vector store,
  anchors), data contracts, overview, development guide, dataset cards, AGENTS.md §5–6, audit, changelog, CURRENT_STATE.
- [ ] Whole-branch review by a fresh reviewer; fix findings test-first. Commit.

**Exit (roadmap):** T0–T3 indexed behind alias `chunks`; the "302 IPC" test passes; build metrics recorded.
