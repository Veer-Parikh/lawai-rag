# Runbook: first run on a new machine

Goal: go from a fresh clone to the web app with the texts of the Acts, a search and written answers.
Without steps 5 to 7 the web app still shows which old section became which new one, and says what is missing elsewhere.

1. **Install**: follow [development guide → Setup](../guides/development.md#setup-powershell).
2. **Check without infra or keys**: `.\scripts\dev.ps1 test` should report all passed.
3. **Start the infra**: `.\scripts\dev.ps1 up` (Docker Desktop must be running), then
   `.\scripts\dev.ps1 test-infra`: all passed.
4. **Settings**: in `.env`, set `BL_AUTH__SECRET` (otherwise everybody is signed out when the API restarts),
   `BL_AUTH__ADMIN_PASSWORD` for the pages of the administration, and `BL_GEMINI__API_KEY` for written answers.
   Each is optional.
5. **Get the data** ([data sources](../data/README.md)): set `BL_PATHS__DATA_DIR` to a disk with ~30 GB free.
   - `python -I -m bharat_law.ingest.inbox --checklist`, download each listed PDF by hand into the inbox
     (India Code and the Gazette allow no automated download), then `python -I -m bharat_law.ingest.inbox`.
   - `python -I -m bharat_law.ingest.acquire --source t0` (then `t1`, `t2`, `t3`), and
     `python -I -m bharat_law.ingest.normalize`. Runs resume where they stopped.
6. **Build the legal catalog** (provision text, timelines, compare): `python -I -m bharat_law.legal.catalog_builder`,
   or admin `POST /admin/catalog/build`. It reads the India Code copies from step 5. The crosswalk needs no
   build: its seed is in git.
7. **Fill the search index**: `python -I -m bharat_law.ingest.chunk --tier t0`, then `… embed --tier t0` and
   `… index --tier t0`. For the six codes this takes some ten minutes; for all judgments it takes more than a day
   ([development guide](../guides/development.md#chunking-and-indexing-phase-2)).
8. **Run**: `.\scripts\dev.ps1 api`, and in a second window `cd frontend-next; npm run dev`.
9. **Smoke test**:
   - `curl http://localhost:8000/health`: `qdrant` and `redis` are `up`.
   - `curl "http://localhost:8000/crosswalk?q=IPC%20302"`: one row, IPC 302 → BNS 103(1).
   - Jaeger http://localhost:16686 lists service `bharat-law-api`.
   - Prometheus http://localhost:9090/targets shows the API target `UP`.
   - http://localhost:3000: "What replaced section 302 of the IPC?" is answered at once (needs step 6 for the text beside it).
     "What is the punishment for murder?" shows sources (step 7) and a written answer (the Gemini key).
   - http://localhost:3000/admin, signed in as an administrator: under "Service" every part says "Running", and Gemini "Key is set".

If `/health` reports `down` for a dependency, check `docker compose -f infra/docker-compose.yml ps`.
