# Runbook: first run on a new machine

Goal: go from a fresh clone to a running API with the legal catalog, traces and metrics.
(Indexing and `/chat` return in Phases 2–7; see the [roadmap](../superpowers/plans/2026-12-21-revamp-roadmap.md).)

1. **Install**: follow [development guide → Setup](../guides/development.md#setup-powershell).
2. **Check without infra or keys**: `.\scripts\dev.ps1 test` should report all passed.
3. **Start the infra**: `.\scripts\dev.ps1 up` (Docker Desktop must be running), then
   `.\scripts\dev.ps1 test-infra`: all passed.
4. **Settings** (optional): in `.env`, set `BL_AUTH__SECRET`, `BL_AUTH__ADMIN_PASSWORD`, and
   `BL_GEMINI__API_KEY` when you reach the LLM phases.
5. **Get the data** ([data sources](../data/README.md)): set `BL_PATHS__DATA_DIR` to a disk with ~30 GB free.
   - `python -I -m bharat_law.ingest.inbox --checklist`, download each listed PDF by hand into the inbox
     (India Code and the Gazette allow no automated download), then `python -I -m bharat_law.ingest.inbox`.
   - `python -I -m bharat_law.ingest.acquire --source t0` (then `t1`, `t2`, `t3`), and
     `python -I -m bharat_law.ingest.normalize`. Runs resume where they stopped.
6. **Build the legal catalog** (provision text, timelines, compare): `python -I -m bharat_law.legal.catalog_builder`,
   or admin `POST /admin/catalog/build`. It reads the India Code copies from step 5. The crosswalk needs no
   build: its seed is in git.
7. **Run**: `.\scripts\dev.ps1 api`.
8. **Smoke test**:
   - `curl http://localhost:8000/health`: `qdrant` and `redis` are `up`.
   - `curl "http://localhost:8000/crosswalk?q=IPC%20302"`: one row, IPC 302 → BNS 103(1).
   - Jaeger http://localhost:16686 lists service `bharat-law-api`.
   - Prometheus http://localhost:9090/targets shows the API target `UP`.

If `/health` reports `down` for a dependency, check `docker compose -f infra/docker-compose.yml ps`.
