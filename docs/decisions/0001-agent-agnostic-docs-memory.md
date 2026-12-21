# ADR-0001: Agent-agnostic instructions, docs and memory

- **Status:** Accepted
- **Date:** 2026-12-21
- **Deciders:** project owner
- **Supersedes:** none (extends `skills/` and `skills/decisions.md`)
- **Related:** AGENTS.md, CLAUDE.md, .github/copilot-instructions.md, memory/, docs/

## Context

Different assistants read different entry files (CLAUDE.md, AGENTS.md, copilot-instructions.md)
and remember nothing between sessions. The repo had good subsystem contracts in `skills/` and a
decision log, but no single entry point, no record of current state, and no change history
beyond git. The owner's other projects (Tremor, FloodSight, MicroTorch, TyreCliff) share one
documentation layout. This project should follow it.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Keep `skills/` only | No churn | No session protocol, state or changelog; each assistant needs its own entry file |
| Move everything into `docs/` and delete `skills/` | One place | Breaks the approved 2026-10-19 plan and links that point to `skills/` |
| **AGENTS.md + memory/ + docs/, with `skills/` kept as subsystem contracts** | Matches the owner's other repos; no history lost | Two decision records until the old log is frozen |

## Decision

`AGENTS.md` is the canonical rulebook. `CLAUDE.md` and `.github/copilot-instructions.md` point to
it. `memory/CURRENT_STATE.md` is the live snapshot, and `memory/changelog/YYYY-MM-DD.md` is an
append-only, timestamped log of every change. `docs/` holds architecture, decisions (numbered ADRs
from now on), guides, runbooks, plans and audits. `skills/*.md` remain the subsystem contracts,
and `skills/decisions.md` is frozen as the legacy log for decisions made before 2026-12-21.

## Consequences

- Every session ends by updating the changelog and, when status changes, the current state.
- New decisions go in `docs/decisions/NNNN-*.md`, not `skills/decisions.md`.
- `.github/` is currently gitignored, so the Copilot pointer only exists locally until the
  owner removes `.github` from `.gitignore`.
