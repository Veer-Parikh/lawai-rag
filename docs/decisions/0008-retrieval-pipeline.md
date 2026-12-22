# ADR-0008: Retrieval pipeline: a small reranker, looked-up sections, reserved places for Acts

- **Status:** Accepted
- **Date:** 2026-12-22
- **Deciders:** Claude Opus 5.6 (Phase 4 implementation, inside the approved revamp spec)
- **Supersedes:** none. Differs from the revamp spec in the default reranker and in the method of `/search`.
- **Related:** revamp spec §5.6, §5.8, §5.13, [Phase 4 plan](../superpowers/plans/2026-12-22-phase-4-hybrid-retrieval.md),
  `src/bharat_law/retrieval/`, `src/bharat_law/query/types.py`, `src/bharat_law/api/routers/search.py`

## Context

Phase 4 turns a question into a few labelled pieces of evidence and a verdict (HIGH, MEDIUM, LOW). The laptop has 4 cores and
no GPU. Soon more than 97% of the index will be judgments. A wrong section, or a repealed one shown as current, is worse
than no answer.

## Decision

1. **Default reranker: `ms-marco-MiniLM-L-6-v2`,** not `bge-reranker-base` as in the spec. For 30 candidates, measured while the
   embedding run used the CPU, it took 1 to 2.4 s; bge took 10 to 12 s. MiniLM put IPC 302 first for "Section 302 IPC"; bge
   did not. bge stays available (`BL_FLAGS__RERANKER__MODEL=bge-reranker-base`); Phase 11 compares them on the golden set.
2. **`POST /search`,** not `GET`. A question in a URL ends up in access logs and browser history (R5).
3. **Sections a question names are looked up** in the chunk store, whatever the searches find (`flags.retrieval.exact`). The reranker
   scores "u/s 304 I.P.C." against section 304 at 0.003. A named section that does not exist, or is excluded by the filters,
   makes the verdict LOW, or MEDIUM when its successor or a text about it is shown, always with the reason. `query/citations.py` reads
   "498a ipc", "BNS 103 (2)" and the names of the T1 Acts; the stricter extractor for judgments is unchanged.
4. **Acts keep places** (`flags.retrieval.statute_places`): a second search over T0 and T1 gives them 10 of the 30 candidates, and the
   best relevant section gets one of the five places in the evidence. Judgments outnumber sections by far and would otherwise
   push the law out (R1). At most two passages come from one judgment or report.
5. **Undated insertions.** Sections such as IPC 498A have no curated insertion date. A dated search returns them as `undated`,
   and the gate caps them at MEDIUM. Hiding them would lose the most-searched sections; calling them in force would break R2.
   The same cap holds for any dated question answered from a consolidated copy newer than that date: amendments in
   between are not marked in the text.
6. **Sections are never cut inside a clause.** A lost proviso can reverse a rule. A section too long for the budget is reduced to whole
   clauses, with a note. Evidence that does not fit at all is reported as a warning.
7. **Even when reranking is skipped, the top three are scored.** Dense and BM25 can agree on something irrelevant, and the gate
   needs a relevance score to notice.
8. **Weighted fusion runs in the client only;** the settings refuse it with `fusion_location=server`.
9. **Court rulings are curated data** (`legal.acts.RULINGS`): sections the Supreme Court struck down or narrowed, each checked against
   the judgment in our corpus. The list is short and not complete.
10. **Phase 4 before Phase 3.** Phase 3 measures speed and needs the finished T3 vectors and an idle CPU.

## Consequences

- A search makes four Qdrant requests instead of two. They run in parallel.
- The gate's bands (0.95 and 0.5 for MiniLM) are provisional until Phase 11 calibrates them.
- The reranker dominates latency. The 250 ms budget is not met while the embedding run is active; Phase 9 owns the fix
  (fewer candidates, shorter texts, more skipping), after a measurement on an idle CPU.
- Questions in everyday words that the Acts do not use ("dying declaration") can still miss their section. Phase 5 adds
  query rewriting.
