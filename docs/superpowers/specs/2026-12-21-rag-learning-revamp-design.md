# Bharat Law revamp: a production-style, multi-technique RAG system

- **Date:** 2026-12-21
- **Status:** Revision 2, draft for owner approval
- **Builds on:** [2026-10-19 product spec](2026-10-19-india-criminal-law-change-monitor-design.md). Evidence-first
  principles are kept; scope is widened (§5.1).
- **Supersedes:** the corpus boundary in `datasources.md` and `skills/decisions.md` (ADR-0002), Pinecone
  (ADR-0003), and the Streamlit UI.

## 1. Intent and why

The owner wants to rebuild Bharat Law into a project for **learning the major RAG techniques together, by
seeing them work in one real system**:

- hybrid semantic + BM25 search;
- ANN/HNSW at scale;
- indexing and low latency;
- guardrails;
- chunking strategies;
- query understanding and transformation;
- caching;
- the latency techniques in the owner's list;
- a golden evaluation set with metrics;
- observability.

Indian law gives each technique a demanding job: exact section numbers ("302 IPC"), legal dates, superseded
law, and a large judgment corpus.

**How the owner learns:** the assistant writes all the code, phase by phase, using established libraries.
Nothing is reimplemented from scratch. Every phase ships a short explainer, `docs/learn/<topic>.md`, covering:

- the concept;
- how this codebase uses it (with file links);
- which settings matter;
- what was observed;
- "things to try", with exact commands.

**Success:** a working end-to-end system, and a final report that states with numbers what each technique
contributed. The numbers come from a golden set built after the system is complete, plus ablations that switch
each technique off.

### Owner decisions (2026-12-21)

| Question | Decision | Effect |
| --- | --- | --- |
| Build core algorithms from scratch? | **No.** Libraries everywhere; the assistant writes all the code phase by phase. | No `lab/` package. ANN and quantization are learned by configuring and benchmarking library index types (§5.6). |
| When is the golden eval built? | **At the end**, after the full RAG system is implemented | Every technique must be switchable by config so the final ablation can measure it (§5.12). Build-time checks are tests, label-free metrics and smoke queries. |
| Frontend | **Next.js** | `frontend-next/` is rebuilt as the main UI; Streamlit is removed (§5.15). |
| Scope | **Extend as needed**; no need to stay within the previous build | Corpus widens to central law + Supreme Court + a High Court subset. The codebase is restructured (§5.1, §5.16). |
| Golden-set human review | **Spot checks only** | Table-derived items anchor the test split; drafted items are marked indicative (§5.12). |
| Gemini access | **Free tier only** | Rate-limited cached client; a stub LLM for load tests; answer-level evals on samples (§3). |
| Hosted deployment | **None; laptop-only** | Pinecone and the Render setup are retired. |

## 2. Goals, non-goals, anti-goals

### Goals

1. A working Indian legal research assistant using:
   - hybrid search (dense + BM25);
   - HNSW with quantization at million-vector scale;
   - metadata pre-filtering;
   - hierarchical parent–child, small-to-big and rolling-window chunking;
   - query understanding and transformation with an exact-lookup fast path;
   - a reranking policy;
   - multi-layer caching, including a semantic cache;
   - streaming;
   - guardrails;
   - parallel, async and batched retrieval;
   - connection pooling;
   - a self-hosted quantized embedder.
2. Scale the corpus to **~1–3 million chunks**, so ANN, quantization and indexing choices actually matter.
3. Observability from the first phase: per-stage traces, latency histograms, dashboards.
4. Meet explicit latency budgets (§5.13) on this laptop.
5. Finish with a golden set, an evaluation harness, tuning on a dev split, ablations, and a final report on a
   frozen test split.
6. Keep the legal-safety rules: source precedence, temporal honesty, abstention, citation audit, privacy.

### Non-goals

- Reimplementing algorithms (BM25, HNSW, PQ…) by hand.
- Personalised legal advice or outcome prediction.
- Every state's laws and every High Court judgment. A bounded HC subset is in scope; state law is a stretch item.
- GPU training or fine-tuning.
- Multi-tenant or hosted production.

### Anti-goals (the revamp fails if…)

- a technique cannot be switched off, so its contribution can't be measured at the end;
- anything is tuned on the frozen test split;
- the semantic cache returns the answer for **a different section**. "302 IPC" and "304 IPC" queries are
  > 0.95 similar but legally different;
- a judgment or explanatory source is presented as the text of the law;
- a provision is called "current" without the system knowing its status for the date asked;
- raw user queries, or anything derived from them, are written to disk without opt-in.

## 3. Constraints

| Constraint | Consequence |
| --- | --- |
| Laptop: i7-1165G7 (4 cores, 8 threads), 32 GB RAM, **no NVIDIA GPU**, Docker 29, Windows 11 | CPU-only embedding: a small ONNX int8 embedder plus resumable, multiprocess batch embedding. Index memory matters: 3M × 384-d is ~4.6 GB as float32, ~1.15 GB int8, ~145 MB binary. |
| Gemini 2.5 Flash on the **free tier** | One rate-limited client with retry/backoff and a permanent prompt-hash disk cache. Bulk LLM work runs as resumable batches. Load tests use a **stub LLM** that streams canned tokens at measured latencies. Docs warn not to send sensitive real queries, because Google may use free-tier prompts. |
| Laptop-only | Everything runs from `infra/docker-compose.yml` plus the local API and web app. |
| Licences | SC and HC judgment datasets are CC-BY-4.0 ([SC](https://registry.opendata.aws/indian-supreme-court-judgments/), [HC](https://registry.opendata.aws/indian-high-court-judgments/)), so attribution is shown in the UI and dataset cards. India Code, Gazette and MHA terms are checked before bulk download. |
| HC dataset is ~17.8M judgments / ~1.25 TiB | Only a bounded subset fits (§5.1). |

## 4. Approaches

### 4.1 Overall approach (owner chose **library-based**)

| Approach | Trade-off |
| --- | --- |
| From-scratch core, then a production engine | Deepest mechanics, about two more phases. **Rejected by owner.** |
| **Library-based production system, with techniques learned through configuration, benchmarks and explainers** | Faster to a working system; ANN and quantization are learned by comparing index types and settings on real data |
| Thin prototype (minimal libraries, no infra) | Too little to learn about latency, indexing and observability |

### 4.2 Vector engine (builder's call)

| Option | Verdict |
| --- | --- |
| Pinecone (current) | Hides HNSW parameters, filtering strategy and quantization, so the ANN lessons are impossible. Network hop per query. **Retired.** |
| **Qdrant (Docker)** | **Chosen.** It offers:<br>• tunable HNSW (`m`, `ef_construct`, `hnsw_ef`);<br>• payload indexes with filter-aware HNSW, for pre-filtering;<br>• named dense and sparse vectors on the same points;<br>• server-side BM25 sparse vectors with the IDF modifier;<br>• Query API `prefetch` with RRF fusion;<br>• scalar int8, binary and product quantization with oversampling and rescoring;<br>• collection aliases for zero-downtime reindexing. |
| pgvector | Weaker sparse and quantization story. |
| FAISS | **Used only as a benchmarking library** (§5.6). It gives Flat, HNSW, IVF and IVF-PQ index types to compare the ANN families side by side. |

## 5. Design

### 5.0 Target architecture

```text
Next.js web app (streaming answers, provision/judgment views, compare, crosswalk, timeline, retrieval inspector, admin)
        │ SSE / JSON
        ▼
FastAPI ─► input guardrails ─► query understanding ─► cache lookup ──hit──► stream cached answer
                                (normalize, entities,      │ miss
                                 intent, transforms)       ▼
                                                 retrieval orchestrator
                       ┌──────────────────────────────┼──────────────────────────────┐
              exact-lookup fast path            dense ANN (Qdrant HNSW,        BM25 sparse (Qdrant)
              (legal catalog / timeline)        quantized, pre-filtered)       pre-filtered
                                                       └──── run in parallel, fused (RRF) ────┘
                                       rerank policy ─► small-to-big (child → parent) ─► crosswalk/graph expansion ─► trim
                                                                 ▼
                                evidence gate ─► prompt ─► Gemini (streamed) ─► output guardrails ─► answer + citations

Supporting services: indexer (staged, versioned collections, alias swap) · Redis (caches) · Qdrant (vectors)
                     · SQLite (legal catalog, chunk/parent store, ledgers) · OpenTelemetry → Jaeger · Prometheus → Grafana
```

### 5.1 Scope and data plan

**Product (widened):** Bharat Law becomes an **Indian legal research assistant over central law and appellate
judgments**. The **criminal-law change monitor stays its flagship, deepest-modelled area**: versions, dates,
crosswalk, timelines and comparisons.

| Tier | Content | Authority | Rough size |
| --- | --- | --- | --- |
| T0 Criminal core | BNS, BNSS, BSA, IPC, CrPC, IEA (all available versions); Gazette commencement, amendment and repeal notifications from 2023; MHA correspondence tables | primary / consolidated | ~10k chunks |
| T1 Central law | Constitution of India + all central Acts available on India Code (criminal special laws, civil, family, commercial, tax, labour, …), consolidated current text | consolidated | ~150–400k chunks |
| T2 Explanatory | Law Commission reports, Parliamentary Standing Committee reports on the three new codes, MHA handbooks/FAQs, PIB releases | explanatory | ~30–80k chunks |
| T3 Supreme Court | [AWS SC dataset](https://registry.opendata.aws/indian-supreme-court-judgments/): all English judgments, 1950 to date (~35k), with parquet metadata | interpretation | ~0.5–2M chunks |
| T4 High Courts (bounded) | [AWS HC dataset](https://registry.opendata.aws/indian-high-court-judgments/): a few High Courts, recent years. Exact courts and years are picked so the total stays ≤ 3M chunks. | interpretation | fills up to the cap |

**Rules:**

- **Legal effect vs interpretation.** Judgments (T3/T4) and explanatory material (T2) never answer "what does
  the section say" or "is it in force". Statute chunks do.
- **Temporal depth.** Full dated versions are modelled only for the criminal transition (T0). T1 Acts are
  "consolidated text as published by India Code on <retrieval date>". The system **abstains** on "was X in force
  on date Y" for T1, and never calls T1 text current beyond that retrieval date.
- **Old-law judgments.** Judgments carry `decision_date`, `court` and `cited_sections`, but no effective
  intervals; the temporal pre-filter applies only to statutes. A case-law question on a new section (for example
  BNS 103) also retrieves judgments on its predecessor (IPC 302) through the crosswalk. Those are labelled
  "decided under IPC 302 (relation: equivalent/modified)".
- **Judgment validity.** Results are labelled "subsequent validity not checked". An overruled-judgment signal is
  a stretch item.
- **Citations inside judgments.** Citations like "u/s 302 IPC" are extracted and normalised into
  `cited_sections`. They become graph edges from judgments to provisions.
- **Storage.** Raw downloads are immutable in `data/raw/<tier>/` and normalised text goes in `data/normalized/`.
  Chunk corpora are versioned (`corpus_version`), and each tier has a dataset card in `docs/data/`.
- **Crosswalk.** `legal/data/crosswalk.json` was never committed and isn't on this machine. It is rebuilt from the
  official MHA correspondence tables, with parser tests and a 20-row owner spot check.

### 5.2 Documents, parents and children

Citations and (later) eval labels point at **anchors**, not chunk IDs:

- statutes: `act:BNS:s103(1)`;
- judgments: `sc:<case_id>:para14`.

This lets chunking change without breaking anything.

```text
Document (act version | notification | judgment | report)
  └─ Parent  — statute: section (with chapter context)      judgment: structural block (facts / issues / reasoning / held) or ~1,500 tokens
       └─ Child — statute: sub-section / proviso / explanation / illustration     judgment: paragraph-aligned rolling window
```

The chunk and parent store is SQLite (`parents`, `chunks` tables keyed by ID and anchor). Qdrant holds child
vectors plus the filterable payload. Parents are fetched by ID (< 1 ms) for small-to-big expansion.

### 5.3 Chunking

| Strategy | Used for | Default (tuned at the end) | Config flag |
| --- | --- | --- | --- |
| Hierarchical parent–child | statutes | child = sub-section/proviso/illustration; parent = section | `chunking.statute=hierarchical` |
| Paragraph-aligned rolling window | judgments | ~300-token children rolling by whole paragraphs, ~20% overlap; parent = structural block | `chunking.judgment=rolling` |
| Headnote / held chunks | judgments | separate high-signal children when present | `chunking.headnotes=true` |
| Contextual header | all | each child is prefixed with `Act › Chapter › Section` or `Case › Court › Year` before embedding and BM25 | `chunking.context_header=true` |
| Sentence window | judgments (alternative) | sentence children, ±2 sentences expanded at answer time | `chunking.judgment=sentence_window` |
| Fixed-size baseline | all | the old system's settings (one chunk per section; 400/50 tokens) | `chunking.*=baseline` |

Chunker and version are stored on every chunk. A full re-chunk means a new `corpus_version`, a re-index into a
new collection, and an alias swap.

### 5.4 Indexing pipeline and freshness

- **Stages.** `fetch → normalize → chunk → embed → upsert → verify → publish`. Each stage is idempotent and
  resumable, with a ledger row per document per stage.
- **Change detection and IDs.** A content hash skips unchanged documents. Chunk IDs are deterministic
  (UUIDv5 of anchor + chunker version).
- **Bulk build.** Create `chunks_v{N}`, defer HNSW construction during bulk upload, upload in parallel batches,
  then let the index build. Build time, peak memory and vectors per second are recorded as metrics.
- **Blue/green.** The alias `chunks` points at the live collection. A rebuild swaps it only after verification.
- **Incremental updates.** New notifications and judgments upsert into the live collection. Freshness is
  measured from download time to the moment the document is searchable.
- **Embedding throughput.** This is the bottleneck on this CPU, so it uses multiprocess workers with ONNX int8
  and batching. Throughput is measured in the indexing phase and recorded in the dataset card.

### 5.5 Lexical search (BM25)

Qdrant sparse vectors named `bm25` use the IDF modifier, with server-side BM25 document and query encoding
(Qdrant ≥ 1.15.3). They sit on the same points as the dense vectors.

Legal text is normalised before BM25 so that exact references survive:

- `302`, `65B` and `103(2)` stay tokens;
- `u/s`, `s.` and `sec.` all become `section`;
- Act aliases are unified (`I.P.C.` → `ipc`).

If the server-side tokenizer splits these badly, the builder switches to client-side sparse encoding with the
same normalisation. The test is that "Section 302 IPC" ranks IPC 302 first. BM25 covers the **whole corpus**,
which fixes today's limitation of re-sorting only the vector results.

### 5.6 Dense retrieval, ANN and quantization

**Embedder.** Self-hosted and served as **ONNX int8** on CPU. Candidates: `bge-small-en-v1.5` (default),
`bge-base-en-v1.5` and `all-MiniLM-L6-v2`. The winner is decided in the final tuning phase. Until then the
default is used, and a switch means a re-index (supported by the alias swap). Query embeddings go through an LRU
and a Redis cache.

**ANN in Qdrant.** HNSW with `m`, `ef_construct` and query-time `hnsw_ef`. Quantization configurations:

- none;
- scalar int8;
- binary with oversampling and rescoring;
- original vectors kept on disk.

**ANN study (label-free, so it runs during the build):**

- 500 sampled queries, with brute-force exact top-10 as ground truth.
- Measured: ANN recall@10, latency p50/p95, QPS, memory and build time.
- Compared across:
  - Qdrant HNSW parameter sweeps;
  - the quantization configurations above;
  - FAISS Flat / HNSW / IVF-Flat / IVF-PQ on the same vectors, to see the ANN families side by side.
- Pre-filter cost: latency and recall with filters of different selectivity (one Act vs all statutes vs all
  judgments).

The output is plots and CSV in `reports/ann/`, plus `docs/learn/ann.md`, which explains exact vs approximate
search, the graph, partition and compression families, and the recall/latency/memory triangle. Production
settings are the cheapest configuration above a **recall floor** of ANN recall@10 ≥ 0.95 vs exact.

### 5.7 Query understanding and transformation

1. **Normalize.** Case, Unicode and whitespace; abbreviations (`u/s`, `r/w`, `sec.`); Act aliases.
2. **Extract entities.** Act, section, sub-section, date or "as of", court, year, case citation (AIR / SCC /
   INSC), legal domain. Rule-based, with tests.
3. **Classify intent.** `exact_lookup`, `crosswalk`, `temporal_status`, `compare`, `conceptual`, `case_law`,
   `follow_up`, `out_of_scope`, `advice_seeking`. Rules first, then an embedding nearest-centroid fallback.
4. **Route and transform by intent:**
   - `exact_lookup` / `temporal_status` / `crosswalk` → **fast path** through the legal catalog, timeline and
     crosswalk, with no vector search.
   - `compare` → decomposed into two lookups plus a diff.
   - `conceptual` / `case_law` → hybrid retrieval with entity-derived pre-filters. **Multi-query** (3 rewrites)
     and **HyDE** sit behind flags, default off for free-tier rate reasons, and are measured in the final ablation.
   - `follow_up` → rewritten into a standalone question.
   - `out_of_scope` / `advice_seeking` → guardrail response.
5. **Visibility.** Every transformation is recorded in the trace and shown in the retrieval inspector.

### 5.8 Retrieval orchestration

- **Pre-filter before search.** Qdrant filters on `tier`, `authority`, `doc_type`, `domain`, `act_code`,
  `court`, `year`, and `effective_from ≤ as_of < effective_to` (statutes), each with a payload index. A test
  proves filtered-out points never reach top-k.
- **Parallel hybrid.** Dense and BM25 run concurrently. Two variants sit behind a flag:
  - client-side `asyncio.gather` + RRF;
  - Qdrant's single-call `prefetch` + RRF.
  Multi-collection or multi-query searches use batch queries.
- **Fusion.** RRF by default. Weighted fusion and intent-dependent weights are behind flags.
- **Reranking policy.**
  - Fuse the top 30, rerank to the top 8 with a cross-encoder served as ONNX (`bge-reranker-base` default;
    `ms-marco-MiniLM-L-6-v2` as the fast alternative).
  - **Skip reranking** for fast-path answers, or when the dense and BM25 top-1 agree with a confident margin.
- **Small-to-big.** Map children to parents, de-duplicate, keep the best parent per anchor.
- **Expansion.** Crosswalk and amendment links, capped at 2.
- **Fewer, better chunks.** Sentence-level extractive trimming to a context budget (default ≤ 2,500 tokens,
  3–5 parents).
- **Evidence gate.** HIGH/MEDIUM/LOW on reranker scores, plus temporal and authority checks. LOW never calls the
  LLM. Thresholds are recalibrated in the tuning phase.

### 5.9 Caching

| Layer | Key | Store | Invalidation |
| --- | --- | --- | --- |
| Exact response | hash(normalized query + entities + as_of + corpus_version + prompt_version) | Redis | version change; TTL |
| Query embedding | hash(normalized query + embedder version) | in-process LRU → Redis | embedder version |
| Retrieval result | hash(query + filters + retrieval config) | Redis | corpus_version |
| **Semantic** | embedding similarity ≥ threshold (default 0.95) **and identical extracted entities** (act, section, as_of, intent) | Redis vector index or in-process ANN over recent queries (builder's call) | version change; 24 h TTL |
| LLM outputs (dev/eval only) | hash(prompt + model) | disk | never (reproducible runs, free-tier friendly) |

- The **entity guard** stops near-identical queries about different sections from sharing answers.
- Query-derived data (embeddings, answers) stays in memory or in Redis with persistence disabled.
- Cache keys store hashes, not raw text.
- Hit rate and hit latency are tracked live. False-hit rate is measured at the end with labelled
  paraphrase/near-miss pairs.

### 5.10 Generation and streaming

- **SDK.** `google-genai`, with one pooled client. The model ID is pinned in config.
- **Streaming.** `POST /chat/stream` over SSE: metadata event (intent, filters, cache layer) → token events →
  final event (structured citations, evidence state, guardrail flags). Output guardrails run on the full text
  before the final event. If they fail, the UI replaces the streamed text with the safe version.
- **Metrics and versions.** Time to first token and total time are recorded separately. Prompt and model versions
  are recorded on every response.

### 5.11 Guardrails

| Stage | Check | Action |
| --- | --- | --- |
| Input | length, encoding, rate limit | 4xx |
| Input | prompt injection (rule patterns; LLM check behind a flag) | refuse, record category |
| Input | out of scope (non-Indian law, state law, unrelated) | scoped refusal saying what is covered |
| Input | advice-seeking / personal case facts | general information + "consult a lawyer"; no personal conclusion |
| Input | PII (Aadhaar, PAN, phone, email) | redact before logging, tracing or caching |
| Retrieval | evidence gate, temporal consistency, source authority | abstain or clarify |
| Output | citation audit: every cited anchor maps to retrieved evidence | strip or flag unverified |
| Output | status check: repealed/superseded provisions never called current; T1 text never claimed current beyond its retrieval date | rewrite or flag |
| Output | judgment-or-explanatory-as-statute check | flag |
| Output | disclaimer present; schema valid | enforce |

Each guardrail is unit-tested during the build and gets adversarial golden items at the end.

### 5.12 Evaluation (built at the end)

**During the build (no golden set yet):**

- unit and integration tests for every component;
- label-free metrics: ANN recall vs exact, latency per stage, cache hit rate, index size and build time;
- a fixed list of ~40 **smoke queries** covering every intent, checked by eye in the retrieval inspector. These
  are not scored.

**Ablation-ready requirement:** every technique has a config flag, and the full effective config is recorded on
every trace and eval run. Flags include hybrid on/off, BM25 only, dense only, fusion type, reranker on/off/skip
rule, small-to-big, context header, trimming, each cache layer, multi-query, HyDE, pre-filter vs post-filter,
quantization type, and the embedder.

**Final phases:**

1. **Golden set**, versioned and append-only:
   - Target ~300 items: ~180 in a **dev** split and ~120 in a **frozen test** split.
   - Categories: exact lookup, crosswalk, commencement/effective date, in-force-on-date, compare, conceptual
     (statute), case law, T1 central-law questions, follow-up pairs, paraphrase and near-miss pairs, out of scope,
     advice-seeking, prompt injection, conflicting sources.
   - Labels: graded relevant anchors, expected facts, `must_abstain`, `expected_intent`, `as_of`.
   - Review policy (spot checks only):
     - **Table-derived** items (crosswalk, Act registry, notifications) make up ≥ 60% of the test split and
       count as `reviewed_by: construction`.
     - **AI-drafted** items pass an automated validity filter (anchor exists, answer is in the anchor text, the
       question isn't answerable from itself). The owner spot-checks a random 10% (≥ 20). These items are marked
       *indicative*.
     - **Adversarial** items are written by the assistant.
   - A larger AI-generated **silver set** (~1,000–2,000 items) supports tuning, where small differences need
     more samples.
2. **Harness:** `python -m bharat_law.evals run --suite retrieval|answer|cache|latency --split dev|test --config <yaml>`.
   - Each run writes `reports/experiments/<run_id>/` (config, corpus version, metrics JSON, Markdown summary)
     and adds a row to `reports/experiments/index.csv`.
   - A `--strict` regression mode is available.
3. **Metrics:**

   | Level | Metrics |
   | --- | --- |
   | Retrieval | Recall@k, Precision@k, MRR, nDCG@10, Hit@1 for exact lookups, filter correctness |
   | Query understanding | intent accuracy, entity F1 |
   | Answer | faithfulness/groundedness, citation precision and recall, temporal correctness, abstention precision and recall, fact coverage |
   | Cache | hit rate, **false-hit rate** |
   | System | per-stage and end-to-end p50/p95/p99, time to first token, tokens |

   The **answer judge** is Gemini with a fixed rubric and a pinned model ID. It is calibrated with ~20 owner
   spot-check labels, plus synthetic negatives (answers corrupted with a wrong section, wrong date or
   unsupported claim) that it must catch ≥ 90% of the time. Answer-level runs use a fixed 40-item sample per
   configuration, with every LLM output cached.
4. **Tuning on dev:** chunk sizes, fusion weights and k, rerank skip rule, gate thresholds, semantic-cache
   threshold, `hnsw_ef`/quantization against the recall floor, and the embedder choice.
5. **Ablations:** switch each technique off, one at a time, from the tuned system. The report gives each
   technique's contribution to quality and latency.
6. **Final test-split run** and the release report (`docs/reports/final.md`).

### 5.13 Latency budgets (targets; measured from traces during the build, confirmed at the end)

| Path | Target p95 on this laptop |
| --- | --- |
| Exact-lookup fast path | ≤ 50 ms |
| Cache hit | ≤ 60 ms |
| Retrieval only (understand → hybrid → rerank → expand → trim) | ≤ 250 ms |
| Time to first token (full RAG, real Gemini, single user) | ≤ 1.5 s |
| Full answer | ≤ 6 s |

**Engineering:**

- Async end to end. CPU-bound embedding and reranking run in a worker pool, so they never block the event loop
  (today's `/chat` does block it).
- **Connection pooling:** one Qdrant client (gRPC), one Redis pool and one Gemini client, all created in the
  app lifespan.
- **Micro-batching:** concurrent query embeddings are batched in a window of ≤ 5 ms.
- **Load tests:** Locust at 1, 5 and 20 users against the stub LLM, reporting p50/p95 per stage.

### 5.14 Observability (from Phase 0)

- **Tracing:** the OpenTelemetry SDK auto-instruments FastAPI and httpx. There are manual spans for each
  pipeline stage (input guardrails, understand, cache, dense, BM25, fuse, rerank, expand, trim, gate, LLM with
  time to first token and tokens, output guardrails) and for indexing stages.
- **Span attributes:** intent, cache layer, candidate counts, corpus/index/config versions, the effective flag
  set, and the query **hash**. No raw text by default.
- **Backends:** traces go over OTLP to **Jaeger**. Metrics use `prometheus-client` and are scraped into
  **Grafana**, with dashboards provisioned as code: stage latency, cache hit rate, abstentions, guardrail
  triggers, LLM tokens and rate-limit waits, index size, and indexing throughput.
- **Logs:** structured JSON with trace IDs.

### 5.15 Frontend (Next.js)

`frontend-next/` is rebuilt on the current stable Next.js (version checked at the start of that phase). It keeps
the "Marked-up Bare Act" design system unless the owner wants a new look. Screens:

- **Ask:** streaming answer, evidence state, citations with authority badges, feedback.
- **Search:** filters for tier, domain, act, court, year and as-of date.
- **Views:** provision view (text, status, timeline, crosswalk), judgment view (paragraph anchors, cited
  sections), compare, crosswalk explorer.
- **Retrieval inspector:** parsed entities and intent, transformations, dense vs BM25 vs fused vs reranked lists
  with scores, cache layer, per-stage timings, trace link.
- **Admin:** corpus and indexing jobs, cache stats, ANN study results, eval and experiment results.
- **Matters / workspace:** ported from the current app.

The Streamlit `frontend/` and its `.devcontainer` are deleted.

### 5.16 Codebase structure

The repo is restructured into one installable package, matching the owner's other projects:
`pyproject.toml`, `src/` layout, `ruff`, `mypy`, pytest markers. Valuable existing logic is ported with its tests:

- legal catalog, crosswalk, timelines and act registry;
- citation audit;
- auth;
- matters/memo;
- source registry and change watch.

The old top-level packages are deleted once ported.

```text
src/bharat_law/
  core/          config (pydantic-settings), logging, tracing, metrics, clients (pooled), flags
  sources/       tier adapters: india_code, gazette, mha, law_commission, sc_aws, hc_aws
  ingest/        normalize, chunking/, parent_store, embedder (ONNX), indexer (bulk, alias, incremental)
  legal/         acts, catalog, crosswalk, timeline, graph, evidence (ported)
  query/         normalize, entities, intent, transforms
  retrieval/     qdrant_store, dense, sparse, hybrid, fusion, rerank, expand, trim, gate, orchestrator
  cache/         exact, embedding, retrieval, semantic
  generation/    llm client (rate-limited, cached, stub), prompts, streaming
  guardrails/    input, output, policies
  workspace/     matters, memo (ported)
  api/           app, routers, schemas, auth
  evals/         golden/, silver/, suites, judge, run
frontend-next/   Next.js app
infra/           docker-compose.yml, prometheus/, grafana/
benchmarks/      ann study, load tests (Locust)
reports/         ann/, experiments/ (generated; summaries committed)
docs/learn/      one explainer per topic
```

## 6. Phases

Each phase ends with green tests, its explainer in `docs/learn/`, a changelog entry and a short audit note. No
golden-set scoring happens before Phase 11.

| # | Phase | Exit criteria |
| --- | --- | --- |
| 0 | **Foundations:** restructure to `src/bharat_law`; pydantic-settings config + feature flags; infra compose (Qdrant, Redis, Jaeger, Prometheus, Grafana); tracing + metrics; rate-limited cached `google-genai` client + stub LLM; port the legal layer; rebuild the crosswalk seed; remove Pinecone, Streamlit and Render config | `docker compose up` works; a request trace is visible in Jaeger; ported tests green |
| 1 | **Data acquisition:** source adapters for T0–T3 (T4 adapter built, run later); normalisation; citation extraction; dataset cards; ADR-0002 | Dataset cards with counts and licences; provenance on every document |
| 2 | **Chunking + indexing:** hierarchical, rolling and sentence-window chunkers; parent store; ONNX embedder; Qdrant collection with dense + BM25 sparse vectors, payload indexes, bulk build + alias swap, incremental upserts; index T0–T2 then T3 | Full T0–T3 indexed; throughput, build time and memory recorded |
| 3 | **ANN + quantization study:** HNSW sweeps, int8/binary/oversampling, on-disk, pre-filter selectivity, FAISS family comparison; T4 subset indexed to reach scale | `reports/ann/` plots; recall-floor production config chosen (ADR); `docs/learn/ann.md` |
| 4 | **Hybrid retrieval:** parallel dense + BM25, both fusion variants, pre-filters, small-to-big, expansion, trimming, reranking policy, evidence gate | Smoke queries behave; retrieval p95 measured vs budget |
| 5 | **Query understanding + transformation:** normalisation, entities, intent, routes, fast path, follow-up rewrite, multi-query/HyDE behind flags | Fast path ≤ 50 ms; each intent routes correctly on smoke queries |
| 6 | **Caching:** exact, embedding, retrieval, semantic with entity guard | Hit latency ≤ 60 ms; entity guard tests pass (no cross-section hits) |
| 7 | **Generation + guardrails:** streaming SSE, prompts, citation audit, all input/output guardrails | TTFT measured; guardrail tests pass |
| 8 | **Frontend:** Next.js rebuild with streaming, inspector, views, admin | All screens work against the API; typecheck and build clean |
| 9 | **Performance hardening:** pooling, micro-batching, async audit, Locust load tests, Grafana dashboards | Budgets in §5.13 met or gaps documented |
| 10 | **Evaluation build:** golden set, silver set, harness, judge + calibration, experiment registry | ≥ 300 golden items with review status; harness runs every suite |
| 11 | **Tune, ablate, report:** dev-split tuning, one-at-a-time ablations, frozen test run, final report | `docs/reports/final.md` with each technique's measured contribution |

## 7. Decided here vs left to the builder

**Decided:**

- library-based approach;
- Qdrant, with FAISS for benchmarks only;
- wider scope and tiers;
- anchor-based citations and labels;
- evaluation at the end with ablation-ready flags;
- the semantic-cache entity guard;
- Next.js frontend;
- `src/` restructure;
- phase order.

**Builder's calls:**

- exact library versions, checked against current docs when each is added;
- the Redis vs in-process semantic-cache index;
- which High Courts and years go into T4 (within the 3M cap);
- Grafana panel details;
- whether server-side or client-side BM25 encoding is used (by the "302 IPC" test);
- UI details within the design system.

## 8. Risks

| Risk | Mitigation |
| --- | --- |
| No golden set until the end, so poor defaults surface late | Proven defaults; label-free metrics and smoke queries throughout; every choice is a flag, so tuning is a config change, not a rewrite |
| CPU embedding of 1–3M chunks takes many hours | ONNX int8 small model, multiprocess, resumable, tiers indexed in order |
| Free-tier Gemini limits | Prompt-hash cache, resumable batches, stub LLM for load tests, multi-query/HyDE off by default, retrieval work mostly LLM-free |
| Gemini model changes mid-project | Pinned model IDs; judge pinned separately; cached outputs keep runs reproducible |
| Spot-check-only labels | Test split anchored on official tables; drafted items marked indicative; set disclaimed as not legal authority |
| India Code / Gazette scraping limits or terms | Polite, resumable adapters with caching; terms checked before bulk runs; manual-download fallback documented |
| Restructure breaks working features | Port with tests first; delete old code only when the ported tests pass |
| 12 phases is a lot | Each phase leaves a working system; T4 and state law are explicit stretch items |
