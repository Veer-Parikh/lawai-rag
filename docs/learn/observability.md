# Learn: observability (traces, metrics, logs)

Phase 0 wires three signals into every request. This note explains what each one is, how Bharat Law
produces them, and how to look at them on this laptop.

## The three signals

| Signal | What it answers | Where it goes |
| --- | --- | --- |
| **Trace** | "What happened inside *this one* request, step by step, and how long did each step take?" | OpenTelemetry → Jaeger UI, http://localhost:16686 |
| **Metric** (histogram) | "Across *all* requests, how is latency distributed? What is the p95?" | Prometheus (`GET /metrics`, scraped every 5 s) → Grafana, http://localhost:3001 |
| **Log** | "What did the code say, and in which request?" | stderr, one JSON object per line |

- A **trace** is a tree of **spans**. A span is one timed operation with a name, a start, an end and
  attributes (for example `candidates=30`). The FastAPI instrumentation opens the root span (`GET /acts`);
  our code adds child spans for each pipeline stage.
- A **histogram** counts observations into buckets (≤ 1 ms, ≤ 2.5 ms, … ≤ 10 s). Prometheus can estimate any
  percentile from the bucket counts, across many requests, without storing each request.
- A **log line** carries `trace_id` and `span_id` whenever a span is active, so a log line can be matched
  to its trace in Jaeger.

## One helper ties them together: `stage()`

```python
from bharat_law.core.tracing import stage

with stage("retrieve.dense", candidates=30):
    ...  # the work
```

[`core/tracing.py`](../../src/bharat_law/core/tracing.py) `stage()` does three things at once:

1. opens a span named `retrieve.dense` (a child of the current request's span) with the attributes;
2. on exit, records the elapsed time in the `bl_stage_seconds{stage="retrieve.dense"}` histogram;
3. on an exception, marks the span as an error with the exception's **type** only, increments
   `bl_stage_errors_total{stage=...}`, and re-raises (rule R6: fail loudly).

Every pipeline step in later phases (embed, dense search, BM25, fusion, rerank, LLM) is wrapped in `stage()`,
so the latency budget in the spec can be checked per stage.

The one exception is `GeminiLLM.stream()`: an async generator cannot keep a span "current" across its
`yield`s, so it times its `llm.stream` span by hand with the same name and histogram.

### Privacy: what never goes into a span or a log line

An exception message, a URL's query string and a request body can all carry a user's question, and rule R5
says that text never leaves the process. Three places used to leak it, and each is now pinned by
`tests/integration/test_privacy.py`:

| Leak | Fix |
| --- | --- |
| FastAPI instrumentation writes the full URL, query included, into `http.url` | `redact_url_attributes` runs as the instrumentation's `server_request_hook` and strips the query |
| uvicorn's access log prints `GET /crosswalk?q=...` | `configure_logging()` adds a `StripQueryStrings` filter to the `uvicorn.access` logger |
| A failed stage or a 500 recorded `str(exc)` | `record_error()` stores the exception type only; the 500 middleware logs type, route and stack frames |

When you add an attribute to a span, ask whether it could hold user text. If it could, store a hash or a
length instead.

## Try it

```powershell
.\scripts\dev.ps1 up      # Qdrant, Redis, Jaeger, Prometheus, Grafana
.\scripts\dev.ps1 api     # the API on http://localhost:8000
curl http://localhost:8000/acts
curl http://localhost:8000/health
```

**Find a request in Jaeger.** Open http://localhost:16686, choose service **`bharat-law-api`**, then
**Find Traces**. A `GET /health` trace has a `health.check` child span: that is `stage()` at work.

**p95 per stage in Prometheus** (http://localhost:9090, or a Grafana panel):

```promql
histogram_quantile(0.95, sum by (le, stage) (rate(bl_stage_seconds_bucket[5m])))
```

Check that Prometheus can reach the API at http://localhost:9090/targets (the `bharat-law-api` target
should be `UP`).

## Things to try

- **Switch a flag and compare fingerprints.** `GET /health` returns `config_hash`, a fingerprint of the
  effective settings (secrets excluded). Restart the API with `$env:BL_FLAGS__RETRIEVAL__RERANK = "never"`
  and call `/health` again: the hash changes. Later phases put this hash on every trace and eval run, so
  two runs are only compared when their configs are known.
- **Break a dependency.** `docker compose -f infra/docker-compose.yml stop redis`, then `GET /health`: the
  API still answers, with `"redis": "down"`.
- **Watch an error.** Wrap a deliberate `raise` in `stage("demo.fail")` in a Python shell after
  `setup_tracing(...)`, and see `bl_stage_errors_total{stage="demo.fail"}` rise on `/metrics`.

## Where the code is

| File | Role |
| --- | --- |
| [`core/tracing.py`](../../src/bharat_law/core/tracing.py) | `setup_tracing()` (OTLP exporter to Jaeger) and `stage()` |
| [`core/metrics.py`](../../src/bharat_law/core/metrics.py) | Prometheus registry, `bl_stage_seconds`, `bl_stage_errors_total`, the cache metrics, `render_metrics()` |
| [`core/logging.py`](../../src/bharat_law/core/logging.py) | JSON log formatter with `trace_id` / `span_id` |
| [`api/app.py`](../../src/bharat_law/api/app.py) | FastAPI instrumentation (every route becomes a root span; `/metrics` is excluded) |
| [`infra/`](../../infra/) | Jaeger, Prometheus scrape config, Grafana datasources |
