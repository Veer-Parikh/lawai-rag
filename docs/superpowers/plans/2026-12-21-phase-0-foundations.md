# Phase 0: Foundations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the old flat layout with an installable `bharat_law` package. Phase 0 adds:

- settings and feature flags;
- logging, tracing and metrics;
- a local Docker infra stack;
- pooled clients;
- a rate-limited, cached Gemini client with a stub;
- the ported legal layer;
- a rebuilt crosswalk seed;
- an API skeleton that boots with or without infra or keys.

**Architecture:** new code lives in `src/bharat_law/`. All old code moves untouched into `legacy/`, which pytest,
ruff and mypy ignore, and later phases port from it. Configuration is a single pydantic-settings `Settings`
object passed explicitly; nothing reads `os.environ` directly. Every pipeline stage will be timed through
`core.tracing.stage()`, which emits an OpenTelemetry span and a Prometheus histogram.

**Tech Stack:**

- Python 3.12, FastAPI, pydantic-settings, slowapi.
- opentelemetry-sdk + OTLP gRPC exporter + FastAPI instrumentation, prometheus-client.
- qdrant-client (async, gRPC), redis-py asyncio, google-genai, pdfplumber.
- pytest + pytest-asyncio, ruff, mypy.
- Docker Compose: Qdrant, Redis, Jaeger, Prometheus, Grafana.

**Spec:** [docs/superpowers/specs/2026-12-21-rag-learning-revamp-design.md](../specs/2026-12-21-rag-learning-revamp-design.md)
(§3, §5.14, §5.16, §6 Phase 0). **Roadmap:** [2026-12-21-revamp-roadmap.md](2026-12-21-revamp-roadmap.md)

**Branch:** create `revamp/phase-0` from `main` before Task 1. All commits in this plan go on that branch.

## Global Constraints

- `requires-python = ">=3.12"`. Package name `bharat-law`, import name `bharat_law`, `src/` layout.
- Environment variables use prefix `BL_` and nested delimiter `__` (e.g. `BL_GEMINI__API_KEY`,
  `BL_FLAGS__RETRIEVAL__MODE`). `.env` is read from the working directory.
- Gemini model default `gemini-2.5-flash`. The judge model is a separate setting with the same default.
- Qdrant image tag pinned at `>= v1.15.3`. Redis runs with `--save "" --appendonly no` (no persistence).
- Grafana on host port **3001**, because 3000 is the Next.js dev server. API on 8000. Jaeger UI on 16686, OTLP
  gRPC on 4317. Prometheus on 9090. Qdrant on 6333 (HTTP) and 6334 (gRPC). Redis on 6379.
- No raw prompt or query text is written to disk unless the LLM was built with `purpose="batch"`.
  `effective_config()` never contains secrets.
- The app must start and serve legal routes when Qdrant, Redis or the Gemini key is missing.
- Files are read and written as UTF-8 explicitly (Windows default encodings differ).
- `legacy/` is excluded from pytest collection, ruff and mypy.
- The Next.js app in `frontend-next/` is **not** touched in Phase 0. It targets the old endpoints and will
  partly break until it is rebuilt in Phase 8. That is accepted.

## Review Focus

- **Infra down at startup.** With Qdrant and Redis unreachable, the app starts, `/acts` returns 200 and
  `/health` reports `"down"`. Test: Task 9, `test_app_boots_without_infra_or_keys`.
- **No Gemini key.** The app starts and `/health` reports `"gemini": "missing"`. Building a Gemini LLM raises
  `LLMNotConfigured` naming `BL_GEMINI__API_KEY`. Tests: Task 6, `test_missing_key_raises_clear_error`;
  Task 9, `test_app_boots_without_infra_or_keys`.
- **Free-tier exhaustion.** Repeated 429s end in `LLMUnavailable` after exactly 5 attempts, and the daily cap
  raises `DailyBudgetExceeded`. Neither ever hangs. Tests: Task 6, `test_gives_up_after_five_attempts` and
  `test_daily_budget_is_enforced`.
- **Secrets or raw prompts on disk.** Secrets never appear in `effective_config()`, and the API-purpose LLM has
  no disk cache. Tests: Task 2, `test_effective_config_never_contains_secrets`; Task 6,
  `test_api_llm_never_writes_prompt_cache`.
- **Non-ASCII legal text on Windows.** Headings with an en-dash or curly quotes survive the seed write →
  SQLite → API path. Test: Task 8, `test_seed_roundtrips_non_ascii`.

---

### Task 1: Package skeleton, legacy quarantine, tooling

**Files:**

- Create: `pyproject.toml`, `src/bharat_law/__init__.py`, `tests/__init__.py`, `tests/conftest.py`,
  `tests/unit/test_package.py`, `scripts/dev.ps1`
- Move with `git mv` into `legacy/`: `api/`, `ingestion/`, `retrieval/`, `llm/`, `legal/`, `observability/`,
  `workspace/`, `utils/`, `evals/`, `frontend/`, `scripts/download_datasources.py`, `config.py`, `test.py`,
  `requirements.txt`, and the old `tests/` (it becomes `legacy/tests/`)
- Delete: `.devcontainer/` (it launches the Streamlit UI)
- Modify: `.gitignore` (change `data` to `/data`; remove the `.github` line so the Copilot pointer is tracked),
  `.python-version` (→ `3.12`)

**Interfaces:**

- Produces: `bharat_law.__version__ == "2.0.0.dev0"`.
- `pyproject.toml` extras:
  - `dev`: pytest, pytest-asyncio, ruff, mypy, httpx.
  - `[project.dependencies]`:
    - web: fastapi, uvicorn[standard], pydantic>=2, pydantic-settings, python-multipart, slowapi;
    - tracing and metrics: opentelemetry-api, opentelemetry-sdk, opentelemetry-exporter-otlp-proto-grpc,
      opentelemetry-instrumentation-fastapi, prometheus-client;
    - clients: qdrant-client, redis, google-genai, httpx;
    - documents: pdfplumber.
- pytest config:
  - `testpaths = ["tests"]`;
  - `asyncio_mode = "auto"`;
  - markers `infra` (needs `docker compose` services), `network`, `slow`;
  - `addopts = "-m 'not infra and not network'"`.
- ruff: `line-length = 110`, `target-version = "py312"`, `extend-exclude = ["legacy", "frontend-next"]`.
- mypy: `python_version = "3.12"`, `files = ["src"]`, `ignore_missing_imports = true`.
- `scripts/dev.ps1 <command>`: `install` (`pip install -e ".[dev]"`), `test`, `test-infra`
  (`pytest -m infra`), `lint` (`ruff check src tests`), `typecheck` (`mypy`), `up`/`down`
  (`docker compose -f infra/docker-compose.yml up -d` / `down`), `api` (`uvicorn bharat_law.api.app:app --reload --port 8000`).

- [ ] **Step 1: Create the branch and move legacy code**

Run: `git switch -c revamp/phase-0`, then `git mv` each path listed above into `legacy/`, then
`git rm -r .devcontainer`.
Expected: `git status` shows renames only (plus the `.devcontainer` deletion).

- [ ] **Step 2: Write the failing test**

```python
# tests/unit/test_package.py
def test_package_exposes_version():
    import bharat_law
    assert bharat_law.__version__ == "2.0.0.dev0"
```

- [ ] **Step 3: Run it to verify it fails**

Run: `pytest tests/unit/test_package.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bharat_law'`

- [ ] **Step 4: Create the files above, then install**

`tests/conftest.py` starts empty apart from a module docstring. Run: `.\scripts\dev.ps1 install`.

- [ ] **Step 5: Verify**

Run: `pytest -v`, then `ruff check src tests`.
Expected: `1 passed` (nothing from `legacy/` collected); ruff clean.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "chore: src-layout bharat_law package; quarantine old code in legacy/"
```

---

### Task 2: Settings and feature flags

**Files:**

- Create: `src/bharat_law/core/__init__.py`, `src/bharat_law/core/config.py`, `src/bharat_law/core/flags.py`,
  `tests/unit/core/__init__.py`, `tests/unit/core/test_config.py`
- Modify: `.env.example` (rewrite with `BL_` names); local `.env` (carry the existing `AUTH_SECRET` value over as
  `BL_AUTH__SECRET`; never commit it); `tests/conftest.py` (add an autouse fixture `_isolate_bl_env` that
  deletes every `BL_*` environment variable through `monkeypatch`, so the owner's shell never leaks into tests.
  Tests that build `Settings` directly either `chdir` to `tmp_path` or pass `_env_file=None`, so the repo's
  `.env` is never read.)

**Interfaces:**

- Produces `Flags(BaseModel)`, with these sub-models and defaults:

  | Sub-model | Fields and defaults |
  | --- | --- |
  | `retrieval` | `mode: Literal["hybrid","dense","bm25"]="hybrid"`, `fusion: Literal["rrf","weighted"]="rrf"`, `fusion_location: Literal["client","server"]="client"`, `prefilter: bool=True`, `rerank: Literal["policy","always","never"]="policy"`, `small_to_big: bool=True`, `expansion: bool=True`, `trim: bool=True` |
  | `chunking` | `statute: Literal["hierarchical","baseline"]="hierarchical"`, `judgment: Literal["rolling","sentence_window","baseline"]="rolling"`, `headnotes: bool=True`, `context_header: bool=True` |
  | `query` | `fast_path: bool=True`, `rewrite_followups: bool=True`, `multi_query: bool=False`, `hyde: bool=False` |
  | `cache` | `exact: bool=True`, `embedding: bool=True`, `retrieval: bool=True`, `semantic: bool=True`, `semantic_threshold: float=0.95` (0 < x ≤ 1) |
  | `index` | `quantization: Literal["none","int8","binary"]="none"` |
  | `embedder` | `model: str="bge-small-en-v1.5"` |
  | `llm` | `provider: Literal["gemini","stub"]="gemini"` |
  | `guardrails` | `injection_llm_check: bool=False` |

- Produces `Settings(BaseSettings)`. `model_config = SettingsConfigDict(env_prefix="BL_",
  env_nested_delimiter="__", env_file=".env", env_file_encoding="utf-8", extra="ignore")`. Sections:

  | Section | Fields and defaults |
  | --- | --- |
  | `app` | `env: str="dev"` |
  | `paths` | `data_dir: Path=Path("data")`, `state_dir: Path=Path("data/state")` |
  | `gemini` | `api_key: SecretStr \| None=None`, `model: str="gemini-2.5-flash"`, `judge_model: str="gemini-2.5-flash"`, `rpm: int=10`, `rpd: int=200`, `cache_path: Path=Path("data/state/llm_cache.sqlite3")` |
  | `qdrant` | `url: str="http://localhost:6333"`, `grpc_port: int=6334`, `prefer_grpc: bool=True`, `timeout_s: float=2.0` |
  | `redis` | `url: str="redis://localhost:6379/0"`, `max_connections: int=20` |
  | `tracing` | `enabled: bool=True`, `otlp_endpoint: str="http://localhost:4317"`, `service_name: str="bharat-law-api"` |
  | `auth` | `secret: SecretStr \| None=None`, `admin_password: SecretStr \| None=None`, `admin_api_key: SecretStr \| None=None`, `token_ttl_hours: int=12`, `demo_login_enabled: bool=True` |
  | top level | `cors_origins: list[str]=["http://localhost:3000"]`, `flags: Flags=Flags()` |

  The `rpm`/`rpd` defaults are deliberately conservative; the owner sets them from their AI Studio quota page.

- Produces `get_settings() -> Settings` (`functools.cache`).
- Produces `effective_config(s: Settings) -> dict[str, Any]`: `s.model_dump(mode="json")` with every
  `SecretStr` field removed.
- Produces `config_hash(s: Settings) -> str`: the first 12 hex characters of the sha256 of
  `json.dumps(effective_config(s), sort_keys=True)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/core/test_config.py
import json
import pytest
from pydantic import ValidationError
from bharat_law.core.config import Settings, config_hash, effective_config

@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env in cwd
    for key in [k for k in __import__("os").environ if k.startswith("BL_")]:
        monkeypatch.delenv(key)

def test_defaults_load_without_any_env():
    s = Settings()
    assert s.gemini.model == "gemini-2.5-flash" and s.gemini.api_key is None
    assert s.flags.retrieval.mode == "hybrid"
    assert s.flags.cache.semantic_threshold == 0.95
    assert s.flags.query.multi_query is False and s.flags.query.hyde is False

def test_nested_env_overrides_flags(monkeypatch):
    monkeypatch.setenv("BL_FLAGS__RETRIEVAL__MODE", "dense")
    monkeypatch.setenv("BL_FLAGS__CACHE__SEMANTIC", "false")
    s = Settings()
    assert s.flags.retrieval.mode == "dense" and s.flags.cache.semantic is False

def test_invalid_flag_value_is_rejected(monkeypatch):
    monkeypatch.setenv("BL_FLAGS__RETRIEVAL__MODE", "fuzzy")
    with pytest.raises(ValidationError):
        Settings()

def test_effective_config_never_contains_secrets(monkeypatch):
    monkeypatch.setenv("BL_GEMINI__API_KEY", "sk-secret-123")
    monkeypatch.setenv("BL_AUTH__ADMIN_PASSWORD", "pw-456")
    dumped = json.dumps(effective_config(Settings()))
    assert "sk-secret-123" not in dumped and "pw-456" not in dumped
    assert "flags" in effective_config(Settings())

def test_config_hash_changes_with_flags(monkeypatch):
    h1 = config_hash(Settings())
    monkeypatch.setenv("BL_FLAGS__RETRIEVAL__RERANK", "never")
    h2 = config_hash(Settings())
    assert len(h1) == 12 and h1 != h2
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/core/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bharat_law.core'`

- [ ] **Step 3: Implement `flags.py` and `config.py` with the interfaces above**

Rewrite `.env.example` with every `BL_` variable, using placeholder values. Update the local `.env` the same
way, keeping the generated auth secret.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/core/test_config.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/core tests/unit/core .env.example
git commit -m "feat(core): pydantic settings with BL_ env and ablation feature flags"
```

---

### Task 3: Observability core (logging, tracing, metrics)

**Files:**

- Create: `src/bharat_law/core/logging.py`, `src/bharat_law/core/tracing.py`, `src/bharat_law/core/metrics.py`,
  `tests/unit/core/test_observability.py`
- Modify: `tests/conftest.py` (session fixture `span_exporter`)

**Interfaces:**

- Consumes: `Settings` (Task 2).
- `core/metrics.py` produces:
  - `REGISTRY: CollectorRegistry`;
  - `STAGE_SECONDS = Histogram("bl_stage_seconds", "Pipeline stage latency", ["stage"], buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10), registry=REGISTRY)`;
  - `STAGE_ERRORS = Counter("bl_stage_errors_total", "Pipeline stage errors", ["stage"], registry=REGISTRY)`;
  - `render_metrics() -> tuple[bytes, str]` (`generate_latest(REGISTRY)`, `CONTENT_TYPE_LATEST`).
- `core/tracing.py` produces:
  - `setup_tracing(settings: Settings, *, exporter: SpanExporter | None = None) -> TracerProvider`. It sets the
    global provider only if none is set yet. With `exporter` it uses `SimpleSpanProcessor(exporter)`;
    otherwise, when tracing is enabled, `BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.tracing.otlp_endpoint, insecure=True))`.
    The resource sets `service.name`.
  - `stage(name: str, **attributes: str | int | float | bool) -> Iterator[Span]` (`contextlib.contextmanager`).
    It starts span `name` on tracer `"bharat_law"`, sets the attributes, and observes
    `STAGE_SECONDS.labels(stage=name)` with the elapsed `perf_counter` time. On an exception it sets status
    `ERROR`, records the exception, increments `STAGE_ERRORS.labels(stage=name)`, and re-raises.
- `core/logging.py` produces:
  - `configure_logging(level: str = "INFO") -> None`: one stderr handler with a JSON formatter. Keys: `ts`,
    `level`, `logger`, `msg`, plus `trace_id`/`span_id` (hex, 32/16 chars) when a span is active.
  - `get_logger(name: str) -> logging.Logger`.
- The `tests/conftest.py` fixture `span_exporter` is session-scoped. It calls `setup_tracing(Settings(), exporter=InMemorySpanExporter())`
  once, yields the exporter, and is cleared with `exporter.clear()` by a function-scoped autouse wrapper.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/core/test_observability.py
import json
import pytest
from opentelemetry.trace import StatusCode
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import REGISTRY
from bharat_law.core.tracing import stage

def test_stage_records_span_with_attributes(span_exporter):
    with stage("retrieve.dense", candidates=30):
        pass
    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "retrieve.dense" and span.attributes["candidates"] == 30

def test_stage_observes_latency_histogram(span_exporter):
    labels = {"stage": "unit.test"}
    before = REGISTRY.get_sample_value("bl_stage_seconds_count", labels) or 0
    with stage("unit.test"):
        pass
    assert REGISTRY.get_sample_value("bl_stage_seconds_count", labels) == before + 1

def test_stage_marks_error_and_reraises(span_exporter):
    with pytest.raises(ValueError):
        with stage("unit.fail"):
            raise ValueError("boom")
    assert span_exporter.get_finished_spans()[-1].status.status_code is StatusCode.ERROR
    assert REGISTRY.get_sample_value("bl_stage_errors_total", {"stage": "unit.fail"}) >= 1

def test_log_lines_are_json_with_trace_id(span_exporter, capsys):
    configure_logging()
    with stage("unit.log"):
        get_logger("t").info("hello")
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["msg"] == "hello" and len(record["trace_id"]) == 32
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/core/test_observability.py -v`
Expected: FAIL with `ModuleNotFoundError` (or a missing `span_exporter` fixture)

- [ ] **Step 3: Implement the three modules and the conftest fixture as specified**

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/core -v`
Expected: 9 passed

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/core tests
git commit -m "feat(core): JSON logging with trace ids, OTel stage spans, Prometheus stage histogram"
```

---

### Task 4: Local infrastructure (Docker Compose)

**Files:**

- Create: `infra/docker-compose.yml`, `infra/prometheus/prometheus.yml`,
  `infra/grafana/provisioning/datasources/datasources.yml`, `tests/integration/__init__.py`,
  `tests/integration/test_infra.py`

**Interfaces:**

- Produces: running services on the ports in Global Constraints.

| Service | Image | Configuration |
| --- | --- | --- |
| `qdrant` | `qdrant/qdrant`, tag pinned to the current stable release (≥ v1.15.3; check the Qdrant releases page) | volume `qdrant_storage:/qdrant/storage` |
| `redis` | `redis`, pinned to the current stable major | command `redis-server --save "" --appendonly no` |
| `jaeger` | Jaeger all-in-one, current stable, pinned | OTLP gRPC 4317 enabled, UI 16686 |
| `prometheus` | `prom/prometheus`, pinned | scrapes `host.docker.internal:8000` at `/metrics` every 5 s; `extra_hosts: ["host.docker.internal:host-gateway"]` |
| `grafana` | `grafana/grafana`, pinned | host port 3001 → 3000; anonymous viewer enabled; datasources Prometheus `http://prometheus:9090` and Jaeger `http://jaeger:16686` provisioned from the file above |

- [ ] **Step 1: Write the failing tests**

```python
# tests/integration/test_infra.py
import httpx
import pytest
import redis

pytestmark = pytest.mark.infra

@pytest.mark.parametrize("url", [
    "http://localhost:6333/readyz",
    "http://localhost:16686/",
    "http://localhost:9090/-/ready",
    "http://localhost:3001/api/health",
])
def test_service_is_up(url):
    assert httpx.get(url, timeout=5).status_code == 200

def test_redis_has_persistence_disabled():
    r = redis.Redis.from_url("redis://localhost:6379/0")
    assert r.ping()
    assert r.config_get("save")["save"] == ""
    assert r.config_get("appendonly")["appendonly"] == "no"
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest -m infra tests/integration/test_infra.py -v`
Expected: FAIL with connection errors (nothing running)

- [ ] **Step 3: Write the compose and provisioning files; start the stack**

Run: `.\scripts\dev.ps1 up`
Expected: `docker compose ps` shows 5 services `running`.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest -m infra tests/integration/test_infra.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add infra tests/integration
git commit -m "feat(infra): compose stack - qdrant, redis (no persistence), jaeger, prometheus, grafana"
```

---

### Task 5: Pooled clients and dependency health

**Files:**

- Create: `src/bharat_law/core/clients.py`, `tests/unit/core/test_clients.py`,
  `tests/integration/test_clients_infra.py`

**Interfaces:**

- Consumes: `Settings`.
- Produces:
  - `@dataclass class Clients: qdrant: AsyncQdrantClient; redis: redis.asyncio.Redis`;
  - `async def open_clients(settings: Settings) -> Clients`: one `AsyncQdrantClient(url=..., grpc_port=..., prefer_grpc=..., timeout=...)`
    and one `redis.asyncio.Redis.from_url(url, max_connections=...)`. It does **not** connect eagerly;
  - `async def close_clients(clients: Clients) -> None`;
  - `async def check_health(clients: Clients, *, timeout_s: float = 1.0) -> dict[str, str]`: returns
    `{"qdrant": "up"|"down", "redis": "up"|"down"}`. Each probe is wrapped in `asyncio.wait_for`. It never
    raises.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/core/test_clients.py
import time
from bharat_law.core.clients import check_health, close_clients, open_clients
from bharat_law.core.config import Settings

async def test_health_reports_down_quickly_when_unreachable():
    s = Settings(qdrant={"url": "http://127.0.0.1:1", "grpc_port": 2, "prefer_grpc": False},
                 redis={"url": "redis://127.0.0.1:1/0"})
    clients = await open_clients(s)
    t0 = time.perf_counter()
    status = await check_health(clients, timeout_s=0.5)
    await close_clients(clients)
    assert status == {"qdrant": "down", "redis": "down"}
    assert time.perf_counter() - t0 < 3
```

```python
# tests/integration/test_clients_infra.py
import pytest
from bharat_law.core.clients import check_health, close_clients, open_clients
from bharat_law.core.config import Settings

@pytest.mark.infra
async def test_health_reports_up_with_compose_running():
    clients = await open_clients(Settings())
    assert await check_health(clients) == {"qdrant": "up", "redis": "up"}
    await close_clients(clients)
```

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/core/test_clients.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `core/clients.py` as specified**

Qdrant probe: `await client.get_collections()`. Redis probe: `await redis.ping()`.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/core/test_clients.py -v`, then `pytest -m infra tests/integration/test_clients_infra.py -v`
Expected: 1 passed; 1 passed

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/core/clients.py tests
git commit -m "feat(core): pooled async qdrant/redis clients with non-raising health probes"
```

---

### Task 6: LLM client (rate limit, batch disk cache, retries, stub)

**Files:**

- Create: `src/bharat_law/generation/__init__.py`, `src/bharat_law/generation/llm.py` (types, protocol,
  errors, factory), `src/bharat_law/generation/gemini.py`, `src/bharat_law/generation/stub.py`,
  `src/bharat_law/generation/llm_cache.py`, `src/bharat_law/generation/rate_limit.py`,
  `tests/unit/generation/__init__.py`, `tests/unit/generation/test_llm.py`

**Interfaces:**

- Consumes: `Settings`, `stage()`.
- `generation/llm.py` produces:
  - `@dataclass(frozen=True) class LLMRequest: system: str; prompt: str; model: str; temperature: float = 0.1; max_output_tokens: int = 2048; response_json_schema: dict[str, Any] | None = None`;
  - `@dataclass class LLMResult: text: str; model: str; prompt_tokens: int; output_tokens: int; cached: bool; latency_ms: int`;
  - `class LLM(Protocol): async def generate(self, req: LLMRequest) -> LLMResult` and
    `def stream(self, req: LLMRequest) -> AsyncIterator[str]`;
  - errors `LLMNotConfigured`, `LLMUnavailable`, and `DailyBudgetExceeded` (subclass of `LLMUnavailable`);
  - `prompt_key(req: LLMRequest) -> str`: sha256 hex of `json.dumps(dataclasses.asdict(req), sort_keys=True)`;
  - `make_llm(settings: Settings, *, purpose: Literal["api", "batch"]) -> LLM`. It returns `StubLLM()` when
    `settings.flags.llm.provider == "stub"`. Otherwise it returns a `GeminiLLM`, with
    `cache=PromptCache(settings.gemini.cache_path)` only for `purpose="batch"` and `cache=None` for `"api"`.
    It raises `LLMNotConfigured("set BL_GEMINI__API_KEY …")` when the key is missing.
- `generation/llm_cache.py` produces `class PromptCache: __init__(self, path: Path)` (creates parent directories; SQLite, WAL, table
  `llm_cache(key TEXT PRIMARY KEY, result_json TEXT, created_at TEXT)`), `get(key: str) -> LLMResult | None`,
  `put(key: str, result: LLMResult) -> None`.
- `generation/rate_limit.py` produces `class RateLimiter: __init__(self, rpm: int, rpd: int, *, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, today: Callable[[], date] = lambda: datetime.now(timezone.utc).date())`
  and `async acquire(self) -> None`. Requests are spaced at least `60/rpm` seconds apart. It raises
  `DailyBudgetExceeded` once `rpd` acquisitions have happened on the current UTC date. The daily count is in
  memory, which is acceptable for Phase 0.
- `generation/gemini.py` produces `class GeminiLLM: __init__(self, settings: GeminiSettings, *, limiter: RateLimiter, cache: PromptCache | None, client: Any | None = None, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep)`.
  - **generate:** cache get → `limiter.acquire()` → `client.aio.models.generate_content(model=req.model, contents=req.prompt, config=GenerateContentConfig(system_instruction=req.system, temperature=req.temperature, max_output_tokens=req.max_output_tokens, response_mime_type="application/json" if schema, response_json_schema=schema))`.
    Token counts come from `usage_metadata.prompt_token_count` / `candidates_token_count`. Then cache put.
  - **stream:** `limiter.acquire()` → `client.aio.models.generate_content_stream(...)`, yielding `chunk.text`
    for non-empty chunks. Streams are never cached.
  - **Retry:** applies to exceptions whose `getattr(exc, "code", None)` is 429, 500 or 503. Up to 5 attempts in
    total, sleeping 2, 4, 8, 16 s between them. After the last attempt it raises `LLMUnavailable`.
  - **Tracing:** each call is wrapped in `stage("llm.generate" | "llm.stream", model=req.model)`.
  - Verify the `GenerateContentConfig` field names against the installed google-genai version.
- `generation/stub.py` produces `class StubLLM: __init__(self, reply: str = "Stub answer.", ttft_ms: int = 300, token_ms: int = 15)`.
  `generate` returns `LLMResult(cached=False, …)` after `ttft_ms + token_ms * n_tokens`. `stream` sleeps
  `ttft_ms`, then yields whitespace-split tokens (each with its trailing space) every `token_ms`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/generation/test_llm.py
import time
from datetime import date
import pytest
from bharat_law.core.config import Settings
from bharat_law.generation.gemini import GeminiLLM
from bharat_law.generation.llm import (DailyBudgetExceeded, LLMNotConfigured, LLMRequest,
                                       LLMUnavailable, make_llm)
from bharat_law.generation.llm_cache import PromptCache
from bharat_law.generation.rate_limit import RateLimiter
from bharat_law.generation.stub import StubLLM

REQ = LLMRequest(system="sys", prompt="What replaced IPC 302?", model="gemini-2.5-flash")

class Quota(Exception):
    def __init__(self, code): self.code = code

class FakeGenAI:
    """Mimics client.aio.models.generate_content; `script` items are reply strings or exceptions."""
    def __init__(self, script): self.script, self.calls = list(script), 0
    @property
    def aio(self): return self
    @property
    def models(self): return self
    async def generate_content(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception): raise item
        return type("R", (), {"text": item, "usage_metadata": type("U", (), {
            "prompt_token_count": 5, "candidates_token_count": 2})()})()

def _llm(script, tmp_path=None, sleeps=None):
    async def fake_sleep(s): (sleeps if sleeps is not None else []).append(s)
    return GeminiLLM(Settings().gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000),
                     cache=PromptCache(tmp_path / "c.sqlite3") if tmp_path else None,
                     client=FakeGenAI(script), sleep=fake_sleep)

async def test_cache_hit_skips_model_call(tmp_path):
    llm = _llm(["one"], tmp_path)
    r1, r2 = await llm.generate(REQ), await llm.generate(REQ)
    assert r1.text == r2.text == "one" and r2.cached is True and llm._client.calls == 1

async def test_retries_on_429_then_succeeds():
    sleeps = []
    llm = _llm([Quota(429), Quota(429), "ok"], sleeps=sleeps)
    assert (await llm.generate(REQ)).text == "ok" and sleeps == [2, 4]

async def test_gives_up_after_five_attempts():
    llm = _llm([Quota(429)] * 5)
    with pytest.raises(LLMUnavailable):
        await llm.generate(REQ)
    assert llm._client.calls == 5

async def test_rate_limiter_spaces_requests():
    now, slept = [0.0], []
    async def sleep(s): slept.append(s); now[0] += s
    limiter = RateLimiter(rpm=60, rpd=100, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        await limiter.acquire()
    assert sum(slept) == pytest.approx(2.0)

async def test_daily_budget_is_enforced():
    limiter = RateLimiter(rpm=10_000, rpd=2, today=lambda: date(2026, 12, 21))
    await limiter.acquire(); await limiter.acquire()
    with pytest.raises(DailyBudgetExceeded):
        await limiter.acquire()

async def test_stub_streams_tokens_after_ttft():
    t0 = time.perf_counter()
    tokens = [t async for t in StubLLM(reply="a b c", ttft_ms=50, token_ms=1).stream(REQ)]
    assert "".join(tokens).split() == ["a", "b", "c"] and time.perf_counter() - t0 >= 0.045

def test_api_llm_never_writes_prompt_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BL_GEMINI__API_KEY", "k")
    assert make_llm(Settings(), purpose="api")._cache is None
    assert make_llm(Settings(), purpose="batch")._cache is not None

def test_missing_key_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BL_GEMINI__API_KEY", raising=False)
    with pytest.raises(LLMNotConfigured, match="BL_GEMINI__API_KEY"):
        make_llm(Settings(), purpose="api")
```

(`_client` and `_cache` are the attribute names `GeminiLLM` uses for its injected client and cache.)

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/generation -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bharat_law.generation'`

- [ ] **Step 3: Implement the five modules with the interfaces above**

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/generation -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/generation tests/unit/generation
git commit -m "feat(generation): free-tier-safe Gemini client (rate limit, retries, batch-only disk cache) + stub LLM"
```

---

### Task 7: Port the legal layer

**Files:**

- Create, copied from `legacy/legal/` with imports rewritten: `src/bharat_law/legal/__init__.py`, `acts.py`,
  `catalog.py`, `catalog_builder.py`, `crosswalk.py`, `documents.py`, `evidence.py`, `graph.py`,
  `provisions.py`, `store.py`, `timeline.py`
- Create, copied from `legacy/tests/unit/`: `tests/unit/legal/__init__.py`, `test_legal_documents.py`,
  `test_legal_evidence.py`, `test_document_catalog.py`, `test_document_store.py`, `test_provisions.py`,
  `test_crosswalk_timeline.py`, `test_amendment_graph.py`

**Interfaces:**

- Produces the same public names as the legacy modules, under `bharat_law.legal.*`.
- Changes:
  - `legal.` imports become `bharat_law.legal.`;
  - `utils.logger.get_logger` becomes `bharat_law.core.logging.get_logger`;
  - nothing imports the old `config` module.
- `CrosswalkStore(path: str | Path, *, seed_path: Path = SEED_PATH)`. The path is now required, and
  `SEED_PATH = Path(__file__).parent / "data" / "crosswalk.json"`.
- `catalog_builder` CLI: `python -m bharat_law.legal.catalog_builder [CODES…]` reads `get_settings().paths.data_dir`
  and writes `get_settings().paths.state_dir / "catalog.sqlite3"`. `build_catalog(data_dir, store, *, codes=None, on_progress=None)`
  keeps its signature.

- [ ] **Step 1: Copy the tests and rewrite their imports to `bharat_law.legal`**

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/legal -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bharat_law.legal'`

- [ ] **Step 3: Copy the modules, rewrite imports, and replace `config.*` reads as described**

Create an empty `src/bharat_law/legal/data/` directory with a `.gitkeep` file. The seed arrives in Task 8.

- [ ] **Step 4: Run to verify they pass**

Run: `pytest tests/unit/legal -v`
Expected: all ported tests pass, with the same count as the corresponding legacy files.

- [ ] **Step 5: Commit**

```bash
git add src/bharat_law/legal tests/unit/legal
git commit -m "refactor(legal): port legal reference layer into bharat_law.legal"
```

---

### Task 8: Rebuild the crosswalk seed from government correspondence tables

**Files:**

- Create:
  - `src/bharat_law/sources/__init__.py`, `src/bharat_law/sources/crosswalk_tables.py`;
  - `src/bharat_law/legal/data/crosswalk.json` (generated, committed);
  - `tests/unit/sources/__init__.py`, `tests/unit/sources/test_crosswalk_tables.py`;
  - `docs/audits/<date>-crosswalk-spot-check.md` (generated).

**Sources:**

- The government "Correspondence Table and Comparison Summary" PDFs (Director, CAPT Bhopal) for BNS↔IPC and
  BNSS↔CrPC, hosted on keralaprisons.gov.in:
  - `https://www.keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNS_to_IPC.pdf`;
  - `https://keralaprisons.gov.in/userfiles/act-and-rules/comparison_summary_BNSS_to_CrPC.pdf`.
- The BSA↔IEA table from the same series. Find it on the same host; if it is not there, use the West Bengal
  Judicial Academy primer on the Calcutta High Court site, and record which one was used.
- These are government training publications, not Gazette instruments. The provenance block records
  `authority: "explanatory"`, and every row is seeded with `verified: false`.

**Interfaces:**

- Consumes: `CrosswalkStore`, `RELATIONS` (Task 7).
- Produces:
  - `@dataclass(frozen=True) class SeedRow: from_code: str | None; from_section: str | None; from_heading: str | None; to_code: str | None; to_section: str | None; to_heading: str | None; relation: str; note: str`.
  - `relation_for(marker: str | None, *, has_old: bool, has_new: bool) -> str`:
    - no old section → `"new"`;
    - no new section → `"omitted"`;
    - a marker containing "modif", "chang" or "amend" (case-insensitive) → `"modified"`;
    - otherwise `"equivalent"`.
  - `parse_table_rows(rows: list[list[str | None]], *, new_code: str, old_code: str) -> list[SeedRow]`:
    - `rows` are `pdfplumber` `page.extract_tables()` rows in the order new section, new heading, old section,
      old heading, then optional marker/remarks;
    - header and blank rows are skipped;
    - section text is normalised (strip, collapse spaces, `Sec.`/`Section` prefixes removed);
    - output is oriented old → new (`from_code=old_code`).
  - CLI `python -m bharat_law.sources.crosswalk_tables --out src/bharat_law/legal/data/crosswalk.json [--spot-check docs/audits/<date>-crosswalk-spot-check.md]`.
    It downloads the three PDFs into `data/raw/t0/crosswalk/` (cached), parses them, and writes
    `{"provenance": [{"url", "publisher", "retrieved_at", "sha256", "authority": "explanatory", "pair": "IPC->BNS"}…], "rows": [...]}`
    with `ensure_ascii=False` and UTF-8. With `--spot-check` it also writes 20 random rows (`random.Random(42)`)
    as a Markdown checklist.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/sources/test_crosswalk_tables.py
import json
from pathlib import Path
from bharat_law.legal.crosswalk import CrosswalkStore, SEED_PATH
from bharat_law.sources.crosswalk_tables import SeedRow, parse_table_rows, relation_for

def test_parses_equivalent_row():
    rows = parse_table_rows([["103(1)", "Punishment for murder", "302", "Punishment for murder"]],
                            new_code="BNS", old_code="IPC")
    assert rows == [SeedRow("IPC", "302", "Punishment for murder", "BNS", "103(1)",
                            "Punishment for murder", "equivalent", "")]

def test_new_section_without_predecessor():
    [row] = parse_table_rows([["111", "Organised crime", "", ""]], new_code="BNS", old_code="IPC")
    assert row.from_code is None and row.to_section == "111" and row.relation == "new"

def test_header_and_blank_rows_are_skipped():
    rows = parse_table_rows([["BNS Section", "Heading", "IPC Section", "Heading"], [None, None, None, None],
                             ["Sec. 4", "Punishments", "Section 53", "Punishments"]], new_code="BNS", old_code="IPC")
    assert [(r.from_section, r.to_section) for r in rows] == [("53", "4")]

def test_relation_markers():
    assert relation_for("Modified", has_old=True, has_new=True) == "modified"
    assert relation_for(None, has_old=True, has_new=False) == "omitted"
    assert relation_for("", has_old=True, has_new=True) == "equivalent"

def test_generated_seed_covers_all_three_codes():
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    rows = data["rows"]
    assert any(r["from_code"] == "IPC" and r["from_section"] == "302" and r["to_code"] == "BNS"
               and r["to_section"] == "103(1)" for r in rows)
    for code in ("IPC", "CrPC", "IEA"):
        assert sum(r["from_code"] == code for r in rows) > 100
    assert all(p["sha256"] and p["url"] and p["authority"] == "explanatory" for p in data["provenance"])

def test_seed_roundtrips_non_ascii(tmp_path):
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"rows": [{"from_code": "IPC", "from_section": "1", "from_heading": "Title – “extent”",
        "to_code": "BNS", "to_section": "1", "to_heading": "Short title – extent", "relation": "equivalent",
        "note": ""}]}, ensure_ascii=False), encoding="utf-8")
    store = CrosswalkStore(tmp_path / "cw.sqlite3", seed_path=seed)
    assert store.search("IPC 1")[0].from_heading == "Title – “extent”"
```

`store.search(...)` is the legacy `CrosswalkStore` search method; keep its name and return type when porting.

- [ ] **Step 2: Run to verify they fail**

Run: `pytest tests/unit/sources -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bharat_law.sources'`

- [ ] **Step 3: Implement `crosswalk_tables.py`**

Inspect one page of each PDF with `pdfplumber` first to confirm the column order. If a table's columns differ,
add a per-pair column map, keeping `parse_table_rows`' contract.

- [ ] **Step 4: Generate the seed and the spot-check sheet**

Run: `python -m bharat_law.sources.crosswalk_tables --out src/bharat_law/legal/data/crosswalk.json --spot-check docs/audits/<today>-crosswalk-spot-check.md`
Expected: the summary printed per pair shows row counts above 100 each.

- [ ] **Step 5: Run to verify they pass**

Run: `pytest tests/unit/sources tests/unit/legal -v`
Expected: all pass

- [ ] **Step 6: Commit**

```bash
git add src/bharat_law/sources src/bharat_law/legal/data/crosswalk.json tests/unit/sources docs/audits
git commit -m "feat(sources): rebuild IPC/CrPC/IEA -> BNS/BNSS/BSA crosswalk seed from government tables"
```

- [ ] **Step 7: Owner spot check (human step)**

Ask the owner to tick the 20 rows in `docs/audits/<today>-crosswalk-spot-check.md` against the PDFs. Record
the result in that file. Wrong rows become fixes and a re-run, not manual JSON edits.

---

### Task 9: API app with lifespan, health, metrics and ported routes

**Files:**

- Create:
  - `src/bharat_law/api/__init__.py`, `app.py`, `deps.py`, `auth.py` (ported from `legacy/api/auth.py`);
  - `src/bharat_law/api/routers/__init__.py`, `health.py`, `metrics.py`, plus `auth.py`, `legal.py`,
    `admin_legal.py`, `documents.py`, `matters.py` (ported from `legacy/api/routers/`);
  - `src/bharat_law/api/schemas/__init__.py`, plus `auth.py`, `legal.py`, `documents.py` (ported);
  - `src/bharat_law/workspace/__init__.py`, `matters.py`, `memo.py` (ported);
  - `tests/integration/test_app_boot.py`;
  - `tests/integration/test_legal_api.py`, `test_auth_admin.py`, `test_matters_api.py` (ported from
    `legacy/tests/integration/`);
  - `tests/unit/test_auth.py` (ported).
- Modify: `tests/conftest.py` (fixtures `settings` and `client`)

**Interfaces:**

- Consumes: `Settings`, `get_settings`, `config_hash`, `setup_tracing`, `stage`, `render_metrics`,
  `open_clients`/`close_clients`/`check_health`, and the legal layer.
- Produces:
  - `create_app(settings: Settings | None = None) -> FastAPI`. The settings are stored on `app.state.settings`.
    The lifespan runs `setup_tracing`, then `app.state.clients = await open_clients(settings)`, then
    `close_clients` on shutdown. `FastAPIInstrumentor.instrument_app(app)`, CORS from
    `settings.cors_origins`, and slowapi with a default limit of `30/minute`.
  - `app = create_app()` at module level, used by `uvicorn bharat_law.api.app:app`.
  - `deps.py`: `get_app_settings(request) -> Settings`, `get_clients(request) -> Clients`,
    `catalog_store(settings) -> DocumentStore` (`state_dir/"catalog.sqlite3"`), `crosswalk_store(settings) -> CrosswalkStore`
    (`state_dir/"crosswalk.sqlite3"`, cached per path), `matter_store(settings) -> MatterStore`
    (`state_dir/"workspace.sqlite3"`).
  - `api/auth.py`: same functions as legacy, but the secret, admin password, admin key, TTL and demo flag come
    from `settings.auth`. With no `auth.secret`, a per-process random secret is used and a warning is logged.
  - `GET /health` returns `{"status": "ok", "version": __version__, "config_hash": str, "dependencies": {"qdrant": "up"|"down", "redis": "up"|"down", "gemini": "configured"|"missing"}}`.
    The dependency check runs inside `stage("health.check")`.
  - `GET /metrics` returns `render_metrics()`, excluded from the schema.
  - Ported routes keep their legacy paths and response models: `/auth/demo`, `/auth/admin`, `/auth/me`,
    `/acts`, `/crosswalk`, `/provisions/{code}/{section}`, `/timeline/{code}/{section}`,
    `/admin/crosswalk/{row_id}`, `/admin/catalog/build` (GET/POST), `/documents…`, `/matters…`.
  - `tests/conftest.py` fixtures:
    - `settings(tmp_path)` — `Settings(_env_file=None, …)` with `paths.state_dir=tmp_path/"state"`,
      `paths.data_dir=tmp_path/"data"`, `auth.admin_password="correct horse"`, `gemini.api_key=None`,
      `tracing.enabled=False`, Qdrant/Redis pointed at `127.0.0.1:1` with `prefer_grpc=False`;
    - `client(settings)` — `TestClient(create_app(settings))` used as a context manager.

- [ ] **Step 1: Port the legacy integration tests**

Port `test_legal_api.py`, `test_auth_admin.py`, `test_matters_api.py` and `tests/unit/test_auth.py` to the
`client`/`settings` fixtures. Replace `monkeypatch.setattr(config, …)` with fixture settings. Pre-seed the
catalog through `catalog_store(settings)` exactly as the legacy `isolated` fixture did.

- [ ] **Step 2: Write the new failing tests**

```python
# tests/integration/test_app_boot.py
def test_app_boots_without_infra_or_keys(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["dependencies"] == {"qdrant": "down", "redis": "down", "gemini": "missing"}
    assert len(body["config_hash"]) == 12
    assert client.get("/acts").status_code == 200

def test_metrics_endpoint_exposes_stage_histogram(client):
    client.get("/health")
    text = client.get("/metrics").text
    assert 'bl_stage_seconds_count{stage="health.check"}' in text

def test_request_creates_trace(span_exporter, settings):
    from fastapi.testclient import TestClient
    from bharat_law.api.app import create_app
    with TestClient(create_app(settings)) as c:
        c.get("/acts")
    assert any(s.attributes.get("http.route") == "/acts" for s in span_exporter.get_finished_spans())
```

- [ ] **Step 3: Run to verify they fail**

Run: `pytest tests/integration tests/unit/test_auth.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'bharat_law.api'`

- [ ] **Step 4: Implement the app, deps, routes and workspace port as specified**

- [ ] **Step 5: Run to verify they pass**

Run: `pytest -v`
Expected: all pass, including the three legacy failures (`test_crosswalk_search_finds_seeded_rows`,
`test_timeline_includes_text_and_predecessor`, `test_only_admins_can_verify_crosswalk_rows`), now backed by the
Task 8 seed.

- [ ] **Step 6: Commit**

```bash
git add src/bharat_law/api src/bharat_law/workspace tests
git commit -m "feat(api): app factory with lifespan clients, health, metrics, tracing; port legal/auth/matters routes"
```

---

### Task 10: Phase exit (end-to-end check, ADRs, docs, learn note)

**Files:**

- Create:
  - `docs/decisions/0002-corpus-and-scope-expansion.md`;
  - `docs/decisions/0003-qdrant-replaces-pinecone.md`;
  - `docs/decisions/0004-library-based-revamp-src-layout-eval-at-end.md`;
  - `docs/learn/observability.md`;
  - `docs/audits/<date>-phase-0.md`.
- Modify:
  - `docs/decisions/README.md` (rows for 0002–0004; close O7, O8, O9 in `open-decisions.md`);
  - `AGENTS.md` (§5 architecture map, §6 commands → `scripts/dev.ps1`, R9/R10 wording: Qdrant + library-based,
    Next.js only);
  - `docs/architecture/overview.md` (target architecture + "current state: Phase 0");
  - `docs/architecture/data-contracts.md` (the `BL_` env table, stores under `data/state/`);
  - `docs/architecture/api-reference.md` (only Phase 0 routes are live);
  - `docs/guides/development.md` and `docs/guides/testing.md` (new commands, `infra` marker);
  - `docs/runbooks/first-run.md`;
  - `memory/CURRENT_STATE.md`, `memory/changelog/<date>.md`;
  - `datasources.md` (add a "superseded by spec 2026-12-21 §5.1" note at the top).

**Interfaces:**

- Consumes: everything above.
- `docs/learn/observability.md` covers:
  - what a span, trace and histogram are;
  - how `stage()` ties them together;
  - how to find a request in Jaeger (service `bharat-law-api`);
  - the PromQL for p95 per stage: `histogram_quantile(0.95, sum by (le, stage) (rate(bl_stage_seconds_bucket[5m])))`;
  - "things to try": switch a flag and compare `config_hash` on traces.

- [ ] **Step 1: End-to-end check**

Run: `.\scripts\dev.ps1 up`, then `.\scripts\dev.ps1 api`. In another terminal, run
`curl http://localhost:8000/acts` five times and `curl http://localhost:8000/health`.

Expected:

- Jaeger (http://localhost:16686) lists service `bharat-law-api` with `GET /acts` traces.
- Prometheus (http://localhost:9090/targets) shows the API target `UP`.
- The query `bl_stage_seconds_count` returns a `health.check` series.

- [ ] **Step 2: Full verification**

Run: `pytest -v`, then `pytest -m infra -v`, then `ruff check src tests`, then `mypy`.
Expected: all green; ruff and mypy report no errors.

- [ ] **Step 3: Write the ADRs, learn note, audit and doc updates listed above**

The audit records the commands from Steps 1–2 and their actual output.

- [ ] **Step 4: Commit**

```bash
git add docs AGENTS.md memory datasources.md
git commit -m "docs: phase 0 ADRs 0002-0004, observability learn note, audit, updated agent docs"
```
