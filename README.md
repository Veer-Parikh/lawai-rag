# Bharat Law

Evidence-first India Criminal-Law Change Monitor.

Bharat Law tells a lawyer what changed in the **BNS, BNSS and BSA**, when the change took effect, which
official source proves it, and how each provision relates to the old **IPC, CrPC and Indian Evidence Act**.
A secondary public mode explains a provision in plain language without giving legal advice. Provenance,
effective dates and visible abstention matter more than fluent answers.

The project is being rebuilt, phase by phase, as a library-based RAG learning project: a FastAPI backend in
`src/bharat_law` with Qdrant (dense + BM25 sparse), Redis caches, query understanding, reranking, streaming
Gemini answers with guardrails and a citation audit, OpenTelemetry/Prometheus observability, and a Next.js
research workspace. See [ADR-0004](docs/decisions/0004-library-based-revamp-src-layout-eval-at-end.md).

- **Status and next steps:** [memory/CURRENT_STATE.md](memory/CURRENT_STATE.md)
- **Rules for anyone changing the code (people and coding assistants):** [AGENTS.md](AGENTS.md)
- **Roadmap:** [docs/superpowers/plans/2026-12-21-revamp-roadmap.md](docs/superpowers/plans/2026-12-21-revamp-roadmap.md)
- **Documentation index:** [docs/README.md](docs/README.md)

## Quick start (Windows, PowerShell)

Needs Python 3.12 and Docker Desktop. Full walkthrough: [docs/runbooks/first-run.md](docs/runbooks/first-run.md).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
.\scripts\dev.ps1 install      # pip install -e ".[dev]"
Copy-Item .env.example .env    # then fill in what you need; every setting is optional
.\scripts\dev.ps1 up           # Qdrant, Redis, Jaeger, Prometheus, Grafana
.\scripts\dev.ps1 api          # http://localhost:8000/docs
```

Settings use the `BL_` prefix with `__` for nesting, for example `BL_GEMINI__API_KEY` and
`BL_AUTH__ADMIN_PASSWORD`; [.env.example](.env.example) lists them all. The pre-revamp names
(`GEMINI_API_KEY`, `PINECONE_API_KEY`, `ADMIN_PASSWORD`, ...) are ignored.

| Task | Command |
| --- | --- |
| Tests (no keys, no network, no infra) | `.\scripts\dev.ps1 test` |
| Tests that need the compose stack | `.\scripts\dev.ps1 test-infra` |
| Lint / types | `.\scripts\dev.ps1 lint` / `.\scripts\dev.ps1 typecheck` |
| Stop the stack | `.\scripts\dev.ps1 down` |
| Web app | `cd frontend-next; npm install; npm run dev` (http://localhost:3000) |

The served routes are listed in [docs/architecture/api-reference.md](docs/architecture/api-reference.md).
The web app still calls some pre-revamp endpoints until it is rebuilt in Phase 8.

## Where things are

| Path | What |
| --- | --- |
| `src/bharat_law/` | the package: `core/` (settings, flags, logging, tracing, metrics, clients), `generation/` (Gemini behind an interface), `legal/` (Acts, catalog, crosswalk, timeline), `workspace/`, `api/` |
| `infra/` | Docker Compose for Qdrant, Redis, Jaeger, Prometheus, Grafana |
| `tests/` | `unit/` and `integration/` |
| `frontend-next/` | Next.js research workspace |
| `legacy/` | pre-revamp code, ported phase by phase and deleted in Phase 7 |
| `docs/`, `memory/`, `skills/` | documentation, cross-session memory, subsystem contracts |

Observability UIs: Jaeger http://localhost:16686 · Prometheus http://localhost:9090 ·
Grafana http://localhost:3001 · Qdrant http://localhost:6333/dashboard.

## Disclaimer

Bharat Law is for informational purposes only and does not constitute legal advice.
Always consult a qualified lawyer for your specific legal situation.
