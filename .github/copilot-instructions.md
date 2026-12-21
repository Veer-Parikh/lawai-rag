# Copilot instructions

The canonical instructions for this repository are in [`AGENTS.md`](../AGENTS.md) at the repo root.
Read it before suggesting changes. Key points, in case only this file is loaded:

- Bharat Law is an evidence-first India Criminal-Law Change Monitor (BNS/BNSS/BSA vs IPC/CrPC/IEA).
- Source precedence: Gazette > India Code > MHA/PIB > curated judgments. Never cite explanatory material as authority.
- Never present a provision as current without checking its effective status for the requested date.
- Missing/conflicting/stale evidence → abstain. LOW confidence never calls the LLM. Citations must map to retrieved chunks.
- Never log raw queries or documents (hashes only). No secrets in `frontend-next/`.
- Heavy ML imports stay lazy; tunables live in `config.py`; log with `utils.logger.get_logger`.
- New UI goes in `frontend-next/` (Streamlit `frontend/` is legacy) and follows `design-system/lawai/MASTER.md`.
- Tests: `pytest tests\ -v`, no real provider calls. Subsystem rules: `skills/backend.md`, `skills/rag.md`, `skills/frontend.md`.
- After a change: add an entry to `memory/changelog/YYYY-MM-DD.md` and update `memory/CURRENT_STATE.md`.
