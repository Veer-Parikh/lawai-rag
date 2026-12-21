# Runbook: first run on a new machine

Goal: go from a fresh clone to a working API and web app with searchable documents.

1. **Install**: follow [development guide → Setup](../guides/development.md#setup-powershell).
2. **Keys**: in `.env`, set `PINECONE_API_KEY`, `GEMINI_API_KEY`, `ADMIN_PASSWORD`,
   `AUTH_SECRET`, and `ADMIN_API_KEY` if you use the `X-Admin-Key` header.
3. **Check without keys**: `pytest tests\ -v` should pass with placeholder keys.
4. **Get documents**: put PDFs under `data\` using the layout ingestion expects
   (for example `data\statutes\criminal\`, `data\supreme_court_judgments\<year>\`), or
   run `python scripts\download_datasources.py` if you have `data\source_manifest.json`.
   [`datasources.md`](../../datasources.md) lists what to collect and from which official source.
5. **Ingest**: do a dry run first, then the real run (it creates the Pinecone index if needed).
   ```powershell
   python -m ingestion.run_ingestion --path data\ --doc-type all --dry-run
   python -m ingestion.run_ingestion --path data\ --doc-type all
   ```
   You can also use the admin UI: `/admin/corpus` → upload / ingest, with live progress.
6. **Build the legal catalog** (provision text, timelines, compare):
   `python -m legal.catalog_builder` or admin `POST /admin/catalog/build`.
7. **Run**: `uvicorn api.main:app --reload --port 8000`, then `cd frontend-next; npm run dev`.
8. **Smoke test**: `GET /health`, sign in as the demo researcher at `http://localhost:3000/login`,
   ask "What replaced Section 302 IPC?", and confirm the answer shows sources, status badges and
   an evidence state. Then sign in as admin and open `/admin/corpus`.

If step 8 abstains on everything, check `/admin/index` for vector counts. An empty namespace
means step 5 did not upload.
