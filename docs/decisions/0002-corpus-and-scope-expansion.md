# ADR-0002: Expand the corpus beyond the criminal-law core, in tiers

- **Status:** Accepted; T1 amended by [ADR-0005](0005-acquisition-contracts.md) (a curated list, not every central Act)
- **Date:** 2026-12-21
- **Deciders:** Project owner, with Claude Opus 5.5 as builder
- **Supersedes:** none. Extends the product boundary in `skills/decisions.md` (2026-10-19) and rule R8.
- **Related:** [Revamp spec §5.1](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md), [roadmap Phase 1](../superpowers/plans/2026-12-21-revamp-roadmap.md)

## Context

The revamp is a learning project for retrieval at scale: HNSW, quantization, pre-filtering and caching only
show their trade-offs on a corpus of millions of chunks. The criminal-law core (six Acts plus notifications)
is about 10k chunks. The owner asked to "extend the project scope if required".

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Stay with the criminal core | Small, every row curated, full temporal model | Too small to learn ANN, quantization or filtering |
| Add all central Acts + Supreme Court + a bounded High Court subset, in tiers | Realistic 1–3M chunks; open CC-BY-4.0 datasets exist | Temporal accuracy cannot be curated for every Act |
| Everything, including all High Courts and state law | Largest | ~1.25 TiB of HC data; state law is out of reach to curate; laptop-only |

## Decision

The corpus grows in tiers, capped at **3M chunks** in total:

- **T0** criminal core: the six Acts in every version, Gazette notifications from 2023, the MHA tables. Full
  temporal model (dated versions, "in force on date").
- **T1** the Constitution and all central Acts from India Code, as consolidated text on their retrieval date.
  "In force on date X" questions about T1 are **refused**, not guessed.
- **T2** explanatory material (Law Commission, Standing Committee, MHA, PIB), always `authority: explanatory`.
- **T3** all Supreme Court judgments (AWS open data). Judgments decided under the old codes are labelled with
  the old section and its crosswalk relation, and every judgment carries "subsequent validity not checked".
- **T4** a High Court subset, only to fill the 3M cap.

Source precedence (R1) is unchanged. State law, outcome prediction and personalised advice stay out of scope.

## Consequences

- Rule R8 now reads: central law in tiers T0–T4 per this ADR.
- Phase 1 builds one source adapter per tier and a dataset card per tier (licence, counts, gaps).
- Answers must say which tier the evidence came from, so a T1 answer never sounds as current as a T0 one.
