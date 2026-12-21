# memory/

Project memory that survives between sessions and between assistants. Two kinds of file:

| File | What it is | How it changes |
| --- | --- | --- |
| [`CURRENT_STATE.md`](CURRENT_STATE.md) | Live snapshot: what works, environment, next steps, blockers, open decisions | **Overwritten** to stay current |
| `changelog/YYYY-MM-DD.md` | Every change made on that date, with time, author, why, files | **Append-only**; never edit past entries |

Read `CURRENT_STATE.md` + the latest changelog at the start of every session.
Write to both at the end of every session (AGENTS.md §2–3).

## Changelog entry format

One file per calendar day (IST). Newest entry at the **bottom** of the file.

```markdown
## HH:MM IST — <short title>

- **Author:** <human name | Claude Opus 5.5 | Codex | Copilot | …>
- **Area:** api | ingestion | retrieval | llm | legal | workspace | observability | evals | frontend | docs | infra
- **Type:** feat | fix | test | docs | infra | refactor | decision | data | eval
- **What:** what changed, in one to three bullets
- **Why:** the reason, or the spec section / skill rule / ADR it serves
- **Files:** paths touched (globs fine)
- **Verification:** commands run and their actual result (e.g. `pytest tests\ -v` → 180 passed)
- **Follow-ups:** anything left open
```

## Rules

- Record *every* change, including config tweaks, dependency additions, corpus changes and failed attempts.
- Use absolute dates (`2026-12-21`), never "yesterday".
- Eval numbers must cite the dataset version and the command that produced them.
- Decisions are summarised here but justified in an ADR (`docs/decisions/`); link it.
- Never paste raw user queries, uploaded documents, API keys or `.env` contents here.
- Don't paste large logs; link an audit report instead.
