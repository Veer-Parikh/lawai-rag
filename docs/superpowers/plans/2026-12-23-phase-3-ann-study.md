# Phase 3: ANN and Quantization Study Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Find the cheapest vector index that still finds at least 95 of 100 true neighbours, show with our own numbers how the index families
differ, and give the live collection that index.

**Architecture:** `benchmarks/ann/` exports the vectors of the live collection once, as one matrix, together with 500 queries. Every index under
test (Qdrant, FAISS) gets the same matrix, the same queries and the same measuring code, and adds rows to a CSV in `reports/ann/`. The Qdrant builds
are throwaway collections in a second, throwaway Qdrant. The winner becomes the default in `Settings` and `Flags`, and is then applied to the live collection.

**Tech Stack:** Qdrant 1.20.4 (scalar and binary quantization, memory placement, ACORN), numpy for the exact neighbours, `faiss-cpu` in a new
optional extra `bench`. The API needs none of this.

**Spec:** [revamp design](../specs/2026-12-21-rag-learning-revamp-design.md) §5.6, §5.13; [roadmap](2026-12-21-revamp-roadmap.md), Phase 3; order of the
phases: [ADR-0008](../../decisions/0008-retrieval-pipeline.md).

**Branch:** `phase-3-ann-study`, on top of `phase-6`. **Execution:** native (the owner delegated the choice), with an independent review at the end.
**Tasks 1 to 6 are code and need no index. Tasks 7 to 12 use the laptop for hours or change the live collection: they start only when Phase 6 is merged,
nothing else runs, and the owner agrees.**

## Facts this plan relies on (measured or read on 2026-12-23)

| Fact | Consequence |
| --- | --- |
| `chunks_v1` has 1,418,535 points, the same number as the chunk store. The 384-d vectors take 2.20 GB, the graph links 168 MB (`GET /collections/chunks_v1/memory`). | The vectors are larger than everything else a dense search reads. Quantization saves more than a smaller `m`. |
| Qdrant's own history of the last builds (`GET …/optimizations`): 2,900 to 4,000 points/s added to graphs of 74,000 to 132,000 points (`m` 16, `ef_construct` 128), while the embedding run used the CPU. | Basis of the time estimates below. A graph of 1.4 million points takes longer per point; the estimates assume half that speed. |
| Turning vectors into requests takes one core: 6,200 points/s (gRPC), measured on synthetic vectors. | An upload cannot be faster. The estimates assume 4,000 points/s, or 2,500 with payload. |
| The docs of today describe Qdrant **1.21**. It builds segments above 30,000 points with another algorithm (PiPNN), which ignores `ef_construct`. | Stay on 1.20.4 until the study is done. Every row records the server version. |
| In 1.20.4 each segment is searched, and rescored, on its own. `chunks_v1` has four, with 1,272,564, 132,725, 6,684 and 6,562 points. | More segments mean higher recall for the same `hnsw_ef`, and more work. Four equal ones would promise too much, so the study builds a single graph and records the number of segments. |
| `chunks_v1` keeps its original vectors `cold` and has no quantized copy: every search reads them through the file cache. | The row of the live collection depends on what is cached. The builds without a copy use `cached`. |
| Qdrant answers from a segment without a graph by comparing everything. `indexed_vectors_count` also counts the BM25 vectors, which always have their index. | Recall is then 1.0 and says nothing. Nothing is measured before the graph holds the dense vectors. |
| After a change of the graph, the quantization or only the placement, Qdrant says `yellow` at once and until the last graph is ready (checked on 1.20.4, with one graph and with four). Until then it answers from the old index, while the settings already name the new one. | `live` refuses everything but `green`. |
| The Python client alone manages 600 to 1,400 searches per second with eight threads, depending on what else runs (measured against a stand-in that answers at once). | `qps` is a lower bound. Near these numbers it is the speed of the client, not of Qdrant. |
| int8 does **not** rescore by default; binary does. The quantized copy follows the originals: cold originals, cold copy. | `rescore` and `memory` are always given explicitly. |
| The size report of 1.20.4 lists a quantized copy as `quantized`. The documentation does not name the field. | Read strictly: a report without it stops the run. Found with the tests against a real server; the size of the originals would have been taken for that of the copy. |
| The search asks for 50 results (`per_search`), not 10. Qdrant searches with the larger of `hnsw_ef` and `limit` × oversampling (checked on 1.20.4 with made-up vectors). | Recall@10 with `limit` 10 gives the textbook curve; the decision uses `limit` 50. There, with oversampling 4, `hnsw_ef` 32, 64 and 128 are the same search: their recall must be equal, and the difference between their times is noise. |
| Own questions without follow-ups and duplicates (smoke, concept-dev, first halves of the cache pairs): 214 on this branch, 342 with the cache pairs that `phase-6` has added since. | At most half of the 500 queries are our own, so after the merge 250, spread over the whole list; the rest are sentences from random chunks. The held-out questions stay out (R12). |
| The five filters of the study keep 1,740; 13,036; 150,940; 1,387,139 and 1,415,594 points, in `chunks_v1` and in the chunk store alike. | The export may say which points a filter keeps. The counts are compared again before every run with payload. |
| `faiss-cpu` 1.16.1 has a wheel for Windows and Python 3.12 (17 MB); it also needs `packaging`. | An optional extra, imported lazily. Not installed in the shared venv yet. |
| Docker's VM has 8 CPUs and 15.5 GB. Its disk image on D: is 70.6 GB, with about 45 GB of free blocks inside. D: has 80 GB free. The image never shrinks. | One sweep collection at a time, deleted right after its last row. |

## What it costs on this laptop

Estimates for 1.42M points; with T4 (about 250,000 more) add a fifth to the full-size rows. Uncertain by about a factor of 1.5, mostly because the
processor slows down when it is hot. "VM" is the throwaway Qdrant, "host" the Python process.

| Step | Work | Time | RAM | Disk (peak) |
| --- | --- | --- | --- | --- |
| `prepare` | read all chunks and vectors, embed 500 queries | 3–6 min | host 1 GB + file cache | 2.3 GB, stays |
| `live` | 8 settings, and 5 filters in 3 ways, on `chunks`; only searches | 7 min | none extra | none |
| Graph grid, 300,000 vectors | 9 builds × 4 `hnsw_ef`, with `limit` 10 and 50 | 35 min | VM 1 GB, host 1 GB | 1.5 GB |
| Quantization, 300,000 vectors | int8 and binary × 32 settings | 12 min | VM 1 GB | 1.5 GB |
| FAISS, 300,000 vectors | 8 indexes × 2 to 20 settings | 15 min | host 2 GB | none |
| Full size, with payload and filters | 2 builds × (32 settings + 5 filters in 3 ways) | 70 min | VM 1.5 GB (int8), 3.3 GB (none) | 9 GB |
| Full size again after T4, if T4 comes later | `prepare`, `live`, 1 build | 45 min | as above | 9 GB |
| Winner applied to the live collection | every segment is rebuilt while it serves | 15–25 min | VM +1 GB | +3 to 6 GB |

Together about 2.5 hours before the live collection is touched. The laptop must be plugged in.

**If time is short, cut in this order:** (1) the extras: 2-bit binary, 4-bit TurboQuant, ACORN, other segment numbers; (2) FAISS down to Flat, one HNSW and
one IVF-PQ (`--families flat hnsw_16 ivf_pq_1024_48`): it answers a learning question, not the production question; (3) the grid from 9 builds to 5 (`m` 8, 16, 32 at `ef_construct` 128, and 64, 256 at
`m` 16); (4) binary at full size, if it is below the floor on 300,000 vectors. **Never cut:** the live baseline, int8 at full size, the filter check, the
second look at the winner when T4 comes later.

## How the live collection stays untouched

1. The builds go to a second Qdrant (`qdrant-bench`, compose profile `bench`): same image, its own volume, ports 6343 and 6344, at most 8 GB of memory. If it runs out of
   memory or crashes, the live one keeps serving.
2. The code creates, fills and deletes only collections whose name starts with `ann_`, on any server. `chunks` and `chunks_v1` are refused.
3. The vectors come from the SQLite stores, not from Qdrant. `live` sends only searches.
4. Before each build the free space on the data disk is checked against the peak of that build plus the floor `BL_SOURCES__MIN_FREE_GB`. Docker's image is on the same disk.
5. CPU is still shared: searches of the app are slow during a build. Nobody measures response times at the same time.

## Global Constraints

- Rules R1 to R13 of `AGENTS.md`. Most relevant: R6 (a run that cannot be trusted stops), R9 (Qdrant objects do not leave `retrieval/` and `benchmarks/ann/`), R12.
- The chosen configuration is the cheapest one with **recall@10 ≥ 0.95** against exact search, measured on all vectors.
- Swept values: `m` 8, 16, 32; `ef_construct` 64, 128, 256; `hnsw_ef` 32, 64, 128, 256; quantization none, int8, binary; oversampling 1, 2, 4; rescoring on and off;
  originals on disk when there is a quantized copy.
- Each row records recall@10, p50, p95, queries per second, memory, disk and build time. FAISS rows have no disk size: those indexes exist only in memory.
- Filters that keep about 0.1%, 1%, 10% and 100% of the points. No result ever falls outside a filter.
- Unit tests need no Docker, no model and no FAISS (its tests are skipped without the extra).

## Decisions made while planning (become ADR-0016 with the results)

1. **A result counts if its exact score is as good as the true one** (within 1e-5), not if its id is the same. The corpus has passages with identical text, and which twin
   comes first says nothing about an index. Results are matched one by one, so extra twins do not hide a missed neighbour. A result that is better than the truth is an
   error of the study.
2. **The exact neighbours are computed with numpy,** not with FAISS as in the roadmap: the study of Qdrant must not depend on an optional package. FAISS Flat is one of the
   families and has to reach recall 1.0; after each build, 20 queries with `exact=True` have to agree too. If not, the run stops.
3. **"Cheapest" means the least memory, then the lowest p95.** Memory is what a search reads at every step: the links plus the vectors it compares (the quantized copy, or the
   originals if there is none). It comes from the server's own size report and does not depend on what happens to be cached. Sizes that differ by less than 2% count as equal: two builds of the same graph
   do not have exactly the same links, and that must not outweigh the time.
4. **The floor holds for both kinds of queries, and among the Acts.** Sentences come from the corpus itself and are easier. A configuration that reaches 0.95 only because of them does not pass. And for most
   questions the search sends a second request that looks only for Acts, which are 0.92% of the points: a graph can be good for one of the two requests and poor for the other. Every row with payload
   therefore has `recall10_acts`. With 500 queries a recall is good to about ±0.01.
5. **The grid runs on 300,000 vectors, the finalists on all.** Recall falls as an index grows, so the small runs only rank; `choose` looks at rows of the full size only.
6. **One graph, and the rows in the order of the live index** (Acts first, then judgments that cite a criminal Act). Nine of ten points of the live collection are in one graph, and a graph depends on the
   order in which its points arrive. Other segment numbers are an extra.
7. **What the times mean.** They are measured from Python, one search after the other, and `qps` with eight at a time. A Qdrant time contains the request and the client, a FAISS time does not:
   compare FAISS families with each other, and Qdrant builds with each other. `qps` is a lower bound (see the facts); the choice does not use it. `first_p95_ms` is the first pass of each row. Only in the
   first row of a collection are the queries new to the server, and even that is no cold start: the self-check has read all vectors before.
8. **The index first, then the study.** The state file plans three changes: the Acts are chunked again, the citations in the judgments are read again, and T4 comes in. Each gives the export a new stamp, and
   rows with different stamps are never compared, so what was measured before would have to be measured again. Only T4 may come later: Task 12 repeats the key rows.

## Review Focus

- **Nothing was indexed yet, or Qdrant is still rebuilding.** A search is then exact, or comes from the old graph: the run must stop, not report recall 1.0 or the old numbers. (Task 3
  `test_a_graph_that_was_not_built_is_an_error`, `test_a_live_collection_without_a_graph_is_refused`, `test_a_live_collection_that_is_being_rebuilt_is_refused`)
- **A run is killed half way, or its table is open in Excel.** The next run drops the leftover collection and measures only the missing rows; a table that cannot be written is noticed before the build. (Task 3
  `test_a_second_run_measures_only_what_is_missing`, `test_a_locked_table_is_noticed_before_the_build`)
- **Twins at the edge of the top ten.** Recall neither falls nor rises because of them. (Task 1 `test_a_twin_of_the_last_neighbour_counts`, `test_extra_twins_do_not_hide_a_missed_neighbour`)
- **A filter that keeps fewer than ten points, or none.** Recall is defined and nothing outside the filter appears. (Tasks 1 and 4)
- **Documents were added, or citations read again, after `prepare`.** The numbers would be compared with the wrong truth: it refuses. (Task 3 `test_the_live_collection_must_be_the_exported_one`,
  `test_other_citations_than_in_the_export_are_noticed`)

---

### Task 1: Exact neighbours, recall, timing and tables

**Files:** Create `benchmarks/ann/__init__.py`, `benchmarks/ann/measure.py`; test `tests/unit/ann/test_measure.py`.

**Produces:**
- `exact(matrix, queries, k, *, rows=None, block=65_536) -> Truth(rows, scores)`: best first, −1 and −inf where there are fewer points. `rows`: search only these.
- `recall(matrix, query, found, truth_scores, k) -> float`.
- `Search = Callable[[np.ndarray, int], Sequence[int]]`: a query vector and a limit → row numbers, best first. `Questions(texts, groups, vectors)`.
- `measure(search, matrix, questions, truth, limit, *, clients=8, passes=3) -> dict[str, float]` with `recall10`, `recall10_question`, `recall10_passage`, `recall_limit`, `returned`, `first_p95_ms`, `p50_ms`,
  `p95_ms`, `qps`. The first pass is timed on its own, because the index may still have to be read from the disk.
- `recalls(matrix, questions, found, truth, k) -> np.ndarray`: one value for each query. `RESULTS`: the columns that `measure` fills.
- `ready(path, columns)` fails if a row could not be written: another program has locked the table, or it has other columns. `append(path, row)`: one line at once; `finished(path, columns) -> set[tuple[str, ...]]`, to compare with `written(values)`.
- `run_stamp(corpus_stamp, questions) -> str`: rows with the same stamp have the same points, vectors, filters and queries.

- [x] Tests: `test_exact_equals_a_full_sort_whatever_the_block_size`, `test_exact_on_a_part_ignores_other_rows`, `test_exact_with_fewer_points_than_k_leaves_the_rest_empty`,
  `test_a_twin_of_the_last_neighbour_counts`, `test_extra_twins_do_not_hide_a_missed_neighbour` (0.8 missed, three results at 0.5 → 2/3), `test_recall_with_fewer_points_than_k`,
  `test_nothing_to_find_is_recall_one`, `test_the_same_row_twice_counts_once`, `test_a_result_better_than_the_truth_is_an_error`, `test_recall_is_reported_for_each_kind_of_query`,
  `test_throughput_is_measured_with_every_client_at_once`, `test_other_columns_are_refused`.

### Task 2: Vectors, filters as masks, queries

**Files:** Create `benchmarks/ann/corpus.py`, `benchmarks/ann/sample.py`; tests `tests/unit/ann/test_corpus.py`, `test_sample.py`.

**Produces:**
- `export(settings, folder) -> Corpus`: every document with points in the live collection (ledger, stage `upsert`), in the order of `ingest.embed.priority`. Files `vectors.npy`
  (float32, unit length), `ids.npy`, `masks.npz`, and `about.json` last, so a killed export is not taken for a finished one.
- `Corpus(vectors, ids, masks, stamp)`; the stamp changes with the points, their vectors and what the filters keep. `len()`, `part(points) -> Corpus` (a random part, in the same order), `rows_of(ids) -> list[int]`; `load(settings, folder)`; `study_dir(settings) -> Path` (`data_dir/ann`).
- `FILTERS: dict[str, SearchFilters]`: `act` (BNS, 0.12%), `statutes` (T0 and T1, 0.92%), `cites_302` (judgments that cite IPC 302, 10.6%), `judgments` (97.8%), `in_force` (`as_of`, 99.8%). `ACTS = "statutes"`: the
  filter of the second request that the search sends.
- `own_questions() -> list[str]`; `sentences(store, ids, count)`; `sample(store, ids, embed_query, *, count=500, seed=SEED) -> Questions`: at most half are our own questions; `save_questions`, `load_questions`.

- [x] Tests: `test_the_points_of_the_live_collection_are_exported_in_its_order` (a document that is not indexed stays out), `test_a_missing_vector_stops_the_export`,
  `test_a_killed_export_is_not_loaded`, `test_vectors_of_another_model_are_refused`, `test_the_stamp_changes_with_the_points_and_the_vectors`, `test_the_stamp_changes_with_what_the_filters_keep`, `test_a_part_keeps_the_order_and_the_masks`, `test_a_full_disk_stops_the_export`;
  `test_the_held_out_questions_stay_out`, `test_follow_ups_are_left_out`, `test_the_same_seed_gives_the_same_queries`, `test_sentences_have_8_to_40_words`, `test_a_corpus_without_enough_sentences_is_an_error`,
  `test_a_small_sample_still_has_both_kinds`.

### Task 3: Qdrant builds and quantization

**Files:** Create `benchmarks/ann/quantization.py`, `benchmarks/ann/qdrant_sweep.py`; modify `infra/docker-compose.yml` (service `qdrant-bench`, profile `bench`), `retrieval/qdrant_store.py`
(`point_payload(chunk) -> dict`, taken out of `to_point`); tests `tests/unit/ann/test_quantization.py`, `test_qdrant_sweep.py`, `tests/unit/test_compose.py`.

**Produces:**
- `Kind = Literal["none", "int8", "binary", "binary2", "turbo4"]` (the last two are extras); `quantization_config(kind)`, `kind_of(config)`, `originals_memory(kind)`: a quantized copy is `pinned` and its originals
  are `cold`; without one the originals are `cached`.
- `Knobs(hnsw_ef, rescore=None, oversampling=None)` with `params(*, acorn=False) -> models.SearchParams`; `knobs_for(kind, hnsw_efs) -> list[Knobs]`: oversampling is varied only with rescoring; `usual(kind, hnsw_ef)`.
- `Build(points, m=16, ef_construct=128, quantization="none", segments=1, payload=False)` with `collection` (`ann_…`); `bench_client(settings)`; `create`, `fill`, `wait_until_built`, `drop`.
- `footprint(http, name, kind) -> dict` with `ram_mb`, `disk_mb` from `GET /collections/{name}/memory`; `searcher(client, name, params, *, query_filter=None, live=None) -> Search`.
- `sweep(client, http, settings, corpus, questions, builds, *, store, hnsw_efs, limits, out, filters=False)`; `live(client, http, settings, corpus, questions, *, hnsw_efs, limits, out, filters=False)`.
- A row is the same measurement only if the graph, the quantization and the placement of the originals (`originals`) are the same too: the live collection keeps its name when they change.

- [x] Tests: `test_only_collections_of_the_study_are_deleted` (refused: `chunks`, `chunks_v1`, `test_09fcde26_v1`, `annual`), `test_the_graph_is_built_after_the_upload`,
  `test_a_graph_that_was_not_built_is_an_error`, `test_the_build_is_over_when_it_stays_green`, `test_a_red_collection_is_an_error`, `test_lost_points_are_an_error`,
  `test_wrong_ids_are_noticed_before_anything_is_measured`, `test_a_collection_is_deleted_also_after_an_error`, `test_a_second_run_measures_only_what_is_missing`,
  `test_other_queries_are_another_measurement`, `test_a_leftover_of_a_killed_run_is_replaced`, `test_a_full_disk_stops_the_run_before_the_build`, `test_the_live_collection_must_be_the_exported_one`,
  `test_other_citations_than_in_the_export_are_noticed`, `test_a_live_collection_with_another_index_is_measured_again`, `test_a_live_collection_that_is_being_rebuilt_is_refused`,
  `test_a_live_collection_without_a_graph_is_refused`, `test_a_locked_table_is_noticed_before_the_build`, `test_a_table_with_other_columns_is_noticed_before_the_build`,
  `test_a_run_with_nothing_left_to_measure_says_so`, `test_recall_among_the_acts_is_measured_with_every_setting`,
  `test_all_points_are_in_one_graph_unless_told_otherwise`, `test_live_only_searches`, `test_memory_is_what_a_search_reads`, `test_a_report_without_the_size_of_the_copy_is_an_error`, `test_rescoring_is_always_said`, `test_the_second_qdrant_is_the_same_version_with_nothing_shared`.

### Task 4: Filters

**Files:** Create `benchmarks/ann/filters.py`; test `tests/unit/ann/test_filters.py`.

**Produces:** `inside(search_with, corpus, params, name) -> Search`, a search inside one filter; `filter_rows(search_with, corpus, questions, knobs, *, limit, factor, base, out)`: for each filter the exact neighbours inside it, then `before` (filter in the search), `acorn`, and `after`
(`limit × postfilter_factor` results, filtered by us). Every single search is checked: a result outside the filter raises `FilterLeak`. Uses the largest `limit` and `retrieval.hnsw_ef`.
Two things to know when reading the table: ACORN is off when a filter keeps more than 40% of the points, so for `judgments` and `in_force` it repeats `before` and only shows how much two equal measurements differ; and
the 1,740 points of `act` are so few that Qdrant compares them all, so recall is 1.0 there whatever the graph is like.

- [x] Tests: `test_masks_and_query_filters_keep_the_same_points` (each filter, in-memory Qdrant), `test_no_result_falls_outside_the_filter`, `test_a_leak_stops_the_run`, `test_filtering_afterwards_comes_back_short`,
  `test_a_filter_that_keeps_nothing`, `test_a_run_that_was_killed_before_the_filters_goes_on_with_them`.

### Task 5: FAISS families

**Files:** Create `benchmarks/ann/faiss_families.py`; modify `pyproject.toml` (`bench = ["faiss-cpu>=1.16"]`); test `tests/unit/ann/test_faiss_families.py` (the tests that build an index are skipped without the extra).

**Produces:** `Family(kind, m, ef_construct, nlist, code_bytes)` with `name` and `efforts`; `GRID`: Flat; HNSW (`m` 8, 16, 32); IVF-Flat (`nlist` 1024, 4096); IVF-PQ (48 and 96 bytes per vector). `efSearch` 32 to 256, `nprobe` 4
to 64, IVF-PQ with and without rescoring on the originals. `build_index`, `searcher`, `sweep`. One thread per search, as in Qdrant: by default FAISS spreads a single search over all cores.

- [x] Tests: `test_flat_is_exact`, `test_more_effort_finds_more`, `test_all_cells_of_ivf_are_exact`, `test_codes_are_smaller_and_rescoring_repairs_them`, `test_too_few_vectors_for_the_cells`,
  `test_a_cell_with_fewer_vectors_than_asked_for`, `test_a_build_uses_all_cores_and_a_search_one`, `test_flat_that_is_not_exact_stops_the_run`, `test_a_second_run_measures_only_what_is_missing`,
  `test_without_faiss_the_message_says_what_to_install`.

### Task 6: Command line, choice, tests against a real server

**Files:** Create `benchmarks/ann/__main__.py`, `benchmarks/ann/report.py`; tests `tests/unit/ann/test_cli.py`, `test_report.py`, `tests/integration/test_ann_infra.py`; modify `docs/guides/development.md`, `docs/guides/testing.md`.

**Produces:** `python -I -m bharat_law.benchmarks.ann {prepare,live,qdrant,faiss,best}`; `choose(rows, *, stamp, points, floor=0.95, limit=50) -> list[row]`: above the floor for both kinds of queries and among the Acts, cheapest first. Only rows
with this stamp, all points, payload and the limit of the search count.

- [x] Tests: `test_the_cheapest_row_above_the_floor_wins`, `test_the_decision_is_made_for_what_the_search_asks`, `test_the_floor_itself_is_enough`, `test_what_does_not_decide` (seven cases), `test_memory_that_differs_by_a_few_links_does_not_decide`, `test_from_the_export_to_the_decision`, `test_the_grid_is_every_combination`,
  `test_more_points_than_there_are_means_all`, `test_a_limit_below_ten_is_refused_before_anything_is_built`, `test_without_an_export_every_command_says_what_to_do`.
- [x] Infra tests against `qdrant-bench` (8,000 made-up vectors, about a minute; skipped while it is down): `test_the_server_builds_a_graph_for_every_kind`, `test_no_result_ever_falls_outside_the_filter`,
  `test_the_collection_in_use_is_measured_as_it_is`, `test_a_collection_that_is_being_rebuilt_is_not_measured` (both with a collection that plays the live one).

---

**From here on: only with the owner's agreement, on an idle laptop, plugged in.** Start the second Qdrant with
`docker compose -f infra/docker-compose.yml --profile bench up -d qdrant-bench` and install the extra with `pip install -e ".[bench]"`.

### Task 7: Baseline

- [x] Check: the planned changes to the index are done (decision 8), no `bharat_law.ingest` process, no benchmark of another session, Qdrant 1.20.4, at least 25 GB free on D:.
- [x] `python -I -m bharat_law.benchmarks.ann prepare`, then `… live --filters`. Expected: as many points as `chunks` has; recall rises with `hnsw_ef`. This answers a question nobody has asked yet: does the index
  in use (`m` 16, `ef_construct` 128, `hnsw_ef` 128) reach the floor? Copy the rows into the audit.

### Task 8: The small runs

- [x] `… qdrant --points 300000 --m 8 16 32 --ef-construct 64 128 256`
- [x] `… qdrant --points 300000 --quantization int8 binary` with the best `m` and `ef_construct` of the grid. Extras if there is time: `binary2 turbo4`; at 384 dimensions one bit is known to lose much.
- [x] `… faiss --points 300000`. Check that Flat has recall 1.0.
- [x] Pick two finalists: the cheapest that reaches 0.96 here (recall falls with size) and the next one. Write down why. → `turbo4` and `int8` on the graph 32/256.

### Task 9: The finalists at full size

- [x] `… qdrant --m M --ef-construct E --quantization K --payload --filters --limit 10 50`, once per finalist. With payload, because the indexes on it add links to the graph.
- [ ] Not done, optional: what does each one do when the originals do not fit into memory? A build needs more than 1 GB, so the sweep first has to learn to wait between build and measurement (`--pause`, not written yet).
  Then `docker update --memory 1g --memory-swap 1g bharat-law-qdrant-bench-1`, and `--out reports/ann/1gb`: rows that are in a table already are skipped.
- [x] `… best`. Compare only builds with the same `segments_built`: more graphs find more. If nothing reaches the floor, the study says so: measure a larger `--hnsw-ef` (512), or more oversampling (`OVERSAMPLING` in `quantization.py`). Every try builds the collection again, about 20 minutes:
  if the small runs were close, put the larger values into the first run.

### Task 10: Plots, notes, decision

**Files:** Create `benchmarks/ann/plots.py` (`matplotlib` joins the extra `bench`), `reports/ann/*.png`, `docs/learn/ann.md`, `docs/learn/quantization.md`, `docs/decisions/0016-vector-index-configuration.md`, `docs/audits/<day>-phase-3.md`.

- [x] Plots from the CSV files: recall against p95 (one line per family), recall against memory, build time against recall, recall and p95 by share of the filter.
- [x] `ann.md`: exact and approximate search; graphs, partitions, compression; the triangle of recall, latency and memory; our curves. `quantization.md`: int8, binary, oversampling, rescoring; why 384 dimensions are hard for one bit.
- [x] ADR-0016: the eight decisions above, the configuration, the rows that decided it.

### Task 11: The live collection (the owner agreed on 2026-12-24)

**Files:** Modify `core/flags.py` (default of `IndexFlags.quantization`; a new literal if an extra won), `core/config.py` (`IndexSettings`, `RetrievalSettings.{hnsw_ef, oversampling, rescore}`), `retrieval/qdrant_store.py`, `retrieval/search.py`, `ingest/index.py`,
`docs/architecture/data-contracts.md`, `.env.example`; tests `tests/unit/retrieval/test_qdrant_store.py` (new), `tests/integration/test_index_infra.py`.

**Produces:** `apply_index_config(client, name, settings) -> bool`: changes graph, quantization and placement of an existing collection to what the settings say, and does nothing if they already agree. `create_collection` uses the same values;
`Searcher` sends `rescore` and `oversampling`. `ingest.index` calls it before `verify`.

- [x] Tests: `test_a_collection_is_brought_into_line_with_the_settings`, `test_an_unchanged_configuration_rebuilds_nothing`, `test_the_search_sends_oversampling_and_rescoring`, `test_a_search_during_the_rebuild_still_answers` (infra).
- [x] Apply. Qdrant rebuilds one segment after the other and serves from the old one until the new one is ready. To go back, set the old values and apply again; if the collection is damaged, `ingest.index` builds it from the SQLite stores in about an hour.
- [x] Wait until the collection is `green` again (also after a change of the placement only), then `… live --filters`, the smoke questions, and the p95 of the pipeline. Before that, `usual` in `quantization.py` has to take
  rescoring and oversampling from the settings, so that the filters are measured the way the search uses them. Before and after go into the audit. The cache needs nothing: the configuration is part of its keys.

### Task 12: T4 and the end

- [x] Not needed, T4 was indexed before the study. If T4 was indexed after Task 9: `prepare`, `live --filters` and the winner at full size again. Below the floor: next candidate, and a note in ADR-0016.
- [x] Remove the throwaway Qdrant and its volume (`docker compose -f infra/docker-compose.yml --profile bench rm -sf qdrant-bench`, `docker volume rm bharat-law_qdrant_bench`): they hold only copies. Delete `data_dir/ann`.
- [x] Whole-branch review by a fresh reviewer; findings fixed test-first. `pytest`, `ruff`, `mypy`; audit, changelog, `CURRENT_STATE.md`, roadmap status.

**Exit:** curves saved in `reports/ann/`; the chosen configuration is live and at or above the floor there; the filter check is green.
