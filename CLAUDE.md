# CLAUDE.md

All project instructions live in `AGENTS.md` so every assistant follows the same rules.

@AGENTS.md

Claude-specific notes:
- Follow the start- and end-of-session protocols in AGENTS.md §2–3 (read `memory/CURRENT_STATE.md`
  first; append to `memory/changelog/` last).
- Before touching a subsystem, read its contract in `skills/` (backend, rag, frontend).
- Use the PowerShell commands in AGENTS.md §6; the venv is `.venv` at the repo root.
