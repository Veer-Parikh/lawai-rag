# ADR-0004: Library-based revamp in a `src/bharat_law` package, old code quarantined, golden eval at the end

- **Status:** Accepted
- **Date:** 2026-12-21
- **Deciders:** Project owner, with Claude Opus 5.5 as builder
- **Supersedes:** the flat package layout and `config.py`; the Gemini SDK choice (`google-generativeai`)
- **Related:** [Revamp spec §1, §5.16](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md), [Phase 0 plan](../superpowers/plans/2026-12-21-phase-0-foundations.md), closes O7, O8, O9

## Context

The revamp rebuilds retrieval, chunking, caching and generation. The owner decided: no from-scratch core
algorithms (use libraries), the assistant writes all code phase by phase, the golden evaluation is built
after the system is complete, Next.js stays the only UI, and Gemini is used on the free tier only.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Refactor the flat layout in place | Smaller diffs | Old and new code interleave for months; `config.py` fails to import without keys |
| New `src/bharat_law` package; old code moved to `legacy/` and ported piece by piece | Clean boundaries, installable package, tests isolated from legacy | Two trees until Phase 7 |

## Decision

- Code lives in `src/bharat_law/` (installable, `pip install -e ".[dev]"`), configured by one pydantic-settings
  `Settings` object (`BL_` env prefix, `__` nesting). Library code never reads `os.environ`.
- Every technique has a flag in `bharat_law.core.flags.Flags`, and every trace and eval run records the
  effective `config_hash`, so Phase 11 can ablate each technique.
- The old code is in `legacy/` (excluded from pytest, ruff and mypy) and is deleted in Phase 7 once ported.
  The Streamlit UI and `.devcontainer` are removed now (closes O9).
- Gemini is called through `google-genai`, rate-limited for the free tier, with a disk cache only for batch jobs
  and a stub LLM for load tests.
- The golden set is built in Phase 10; during the build, quality is watched with tests, label-free metrics and
  ~40 smoke queries.
- `.gitignore` anchors `/data` (so `src/bharat_law/legal/data/crosswalk.json` is tracked, closes O7) and no
  longer ignores `.github/` (closes O8).

## Consequences

- `skills/backend.md`, `skills/rag.md` describe the legacy code until their phases rewrite them.
- The Next.js app targets legacy endpoints and partly breaks until Phase 8.
- Without an early golden set, a regression in retrieval quality can go unnoticed until Phase 10; ablation
  flags and smoke queries limit that risk.
