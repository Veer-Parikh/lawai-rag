# Architecture decisions

Two decision records exist:

1. **[`skills/decisions.md`](../../skills/decisions.md)**: the original append-only log from
   2026-10-19 to 2026-10-21. It stays authoritative for those decisions and is not migrated.
2. **Numbered ADRs in this folder**: use these for every decision from 2026-12-21 onward. Copy
   [`0000-template.md`](0000-template.md) and add a row below.

## Decisions in `skills/decisions.md` (accepted)

| Date | Decision |
| --- | --- |
| 2026-10-19 | Product boundary: India Criminal-Law Change Monitor (BNS/BNSS/BSA + IPC/CrPC/IEA crosswalk) |
| 2026-10-19 | Source authority: Gazette > India Code > MHA/PIB explanatory |
| 2026-10-19 | Provision-level effective intervals instead of a `current` flag |
| 2026-10-19 | Replace Streamlit with Next.js; keep the FastAPI boundary |
| 2026-10-19 | Hybrid BM25 + HNSW retrieval with RRF, then rerank and legal expansion |
| 2026-10-19 | Versioned offline evals and correlated traces are release requirements |
| 2026-10-21 | Document comparison as a first-class typed workflow |
| 2026-10-21 | Python 3.12 build compatibility (setuptools/wheel, NumPy `>=1.26.4,<2.0`) |
| 2026-10-21 | Evidence-backed citation audit in `/chat` |
| 2026-10-21 | Demo-grade auth with `researcher` and `admin` roles (HMAC tokens) |
| 2026-10-21 | Ingestion ledger and deterministic UUIDv5 chunk IDs |
| 2026-10-21 | Research feedback log keyed by query hash |

## Numbered ADRs

| ADR | Status | Title |
| --- | --- | --- |
| [0001](0001-agent-agnostic-docs-memory.md) | Accepted | Agent-agnostic instructions, docs and memory |
| [0002](0002-corpus-and-scope-expansion.md) | Accepted | Expand the corpus beyond the criminal-law core, in tiers (≤ 3M chunks) |
| [0003](0003-qdrant-replaces-pinecone.md) | Accepted | Qdrant (local, Docker) replaces Pinecone; laptop-only infrastructure |
| [0004](0004-library-based-revamp-src-layout-eval-at-end.md) | Accepted | Library-based revamp in `src/bharat_law`, old code in `legacy/`, golden eval at the end |
| [0005](0005-acquisition-contracts.md) | Accepted | Acquisition contracts; India Code, MHA and PIB are manual-only (inbox importer), T1 is curated |
| [0006](0006-official-copies-from-other-government-sites.md) | Accepted | Accept five Act copies from other government sites, cited as such |
| [0007](0007-indexing-contracts.md) | Accepted | Indexing contracts: server-side BM25, ONNX Runtime directly, a reusable vector store, verified alias |
| [0008](0008-retrieval-pipeline.md) | Accepted | Retrieval pipeline: a small reranker, looked-up sections, reserved places for Acts, `POST /search` |
| [0009](0009-high-court-subset.md) | Accepted | The High Court subset is Delhi, 2023 to 2025, criminal cases only |
| [0010](0010-query-understanding.md) | Accepted | Query understanding: rules first, answers from records, an LLM only for follow-ups |
| [0011](0011-law-places-and-citations.md) | Accepted | Which sections of Acts are shown, and a citation for every piece of evidence (replaces point 11 of 0010) |
| [0012](0012-central-text-and-clause-names.md) | Accepted | Only the central text counts as the law; the text decides the name of a clause (amends points 1 and 5 of 0011) |
| [0013](0013-caching.md) | Accepted | Cached results: a strict guard for similar questions, an epoch in every key, no question text in Redis |
| [0014](0014-code-of-1898.md) | Accepted | A judgment on the Code of Criminal Procedure of 1898 does not cite the Code of 1973; only certain readings of a citation count |
| [0015](0015-chandigarh-design-and-ask.md) | Accepted | A new design ("Chandigarh"), one page per section, and a conversation built on `/search` |
| [0016](0016-vector-index-configuration.md) | Accepted | The vector index: a denser graph and 4-bit copies in memory, chosen by measuring recall on our own vectors |
| [0017](0017-corrections-of-judgments.md) | Accepted | Errors in the published judgments (pages of another case, wrong citations, second copies) are corrected by hand, in one file |
| [0018](0018-written-answers-and-guardrails.md) | Accepted | Written answers: a draft that is streamed, a check that decides, and an abstention that may look twice |
| [0019](0019-judgments-to-read.md) | Accepted | A judgment can be read in the app, in the passages that are cited; the browser names the trace of a search |
| [0020](0020-written-answers-on-the-page.md) | Accepted | Written answers on the page: a draft is not an answer, what the records say comes first, a withheld text is never shown |
| [0021](0021-index-study-from-its-tables.md) | Accepted | The page about the index study is built from the committed tables; no route, no second copy of the numbers |

Open questions that still need the owner: [`open-decisions.md`](open-decisions.md).
