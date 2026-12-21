# Development guide

## Environment

| Tool | Version used | Notes |
| --- | --- | --- |
| Python | 3.12 (`.python-version` pins 3.11.9 for Render; both work) | venv at `.venv` |
| PyTorch | CPU wheel | Install from `https://download.pytorch.org/whl/cpu` before `requirements.txt` to skip about 2 GB of CUDA libraries |
| Node.js / npm | 22+ / 10+ | `frontend-next/` |
| Tesseract | optional | Only for OCR of scanned PDFs (`pytesseract` needs the binary on PATH) |

Models download on first use into the Hugging Face cache: `BAAI/bge-base-en` (about 440 MB) and
`BAAI/bge-reranker-base` (about 1.1 GB). The API warms them up in a background thread, so the
port binds immediately while the first `/chat` request waits for them.

## Setup (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
Copy-Item .env.example .env          # then fill in the keys (see below)
cd frontend-next; npm ci; cd ..
```

`.env` must contain real `PINECONE_API_KEY` and `GEMINI_API_KEY` values for `/chat`, `/search` and
ingestion. Placeholder values are enough to import the app and run the tests, but `config.py`
raises `KeyError` at import if either variable is **missing**. Generate `AUTH_SECRET` with
`python -c "import secrets; print(secrets.token_hex(32))"`. For local work, set `CORS_ORIGINS` to
`http://localhost:3000`. The frontend reads `NEXT_PUBLIC_API_URL` from `frontend-next/.env.local`.

## Run

```powershell
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000     # API + Swagger at /docs
cd frontend-next; npm run dev                                # web app at http://localhost:3000
streamlit run frontend/app.py                                # legacy UI (reference only)
```

## Everyday workflow

1. Follow the start-of-session protocol (AGENTS.md §2).
2. Read the code and tests for the area before changing behaviour.
3. Write or adjust a focused test, make the change, run that test, then run `pytest tests\ -v`.
4. Frontend changes: `npm run typecheck` (and `npm run build` before a release).
5. Contract change: update `api/schemas`, `frontend-next/app/api.ts`, and
   [api-reference](../architecture/api-reference.md) together.
6. End-of-session protocol (AGENTS.md §3).

## Adding things

| To add | Touch | Don't forget |
| --- | --- | --- |
| An endpoint | `api/routers/<x>.py`, `api/schemas/`, `api/main.py` include | Auth dependency, explicit errors, api-reference row, integration test |
| A config value | `config.py`, `.env.example` if it is an env var | data-contracts env table |
| A SQLite store | module + `config.py` path | Redirect it in `tests/conftest.py` |
| A retrieval stage | behind `retrieval/service.py` | Keep vendor objects out of handlers; record settings for evals |
| An Act or date | `legal/acts.py` | Cite the instrument that proves it; never infer |
| An eval case | new entry or new dataset file | Never edit published cases |
| A UI screen | `frontend-next/app/<route>/page.tsx` | design-system MASTER, evidence state visible, feedback controls |

## Troubleshooting

- **`KeyError: 'PINECONE_API_KEY'` on import**: `.env` is missing or not in the working
  directory. Run commands from the repo root.
- **NumPy builds from source / `distutils` error**: Python 3.12 needs `numpy>=1.26.4,<2.0`. Upgrade
  `setuptools wheel` first.
- **First `/chat` is slow**: the models are still downloading or warming up. Check the logs for
  "Embedding model loaded ✓".
- **Everyone was signed out after a restart**: `AUTH_SECRET` is unset.
- **Crosswalk page is empty on a fresh clone**: `legal/data/crosswalk.json` is not in git (open decision O7).
- **OCR silently does nothing**: the Tesseract binary is not on PATH.
