"""OpenTelemetry tracing plus the ``stage()`` helper that times every pipeline step.

``stage("retrieve.dense")`` opens a span (exported to Jaeger over OTLP) and records the same duration in
the ``bl_stage_seconds`` Prometheus histogram, so one call gives both a trace and a latency metric.

Privacy (rule R5): spans never carry a user's text. Query strings are stripped from URL attributes before
any exporter sees them, and a failed stage records only the exception's type, never its message.
"""
from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import Span as SdkSpan
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, Status, StatusCode

from bharat_law.core.config import Settings
from bharat_law.core.metrics import STAGE_ERRORS, STAGE_SECONDS

_TRACER_NAME = "bharat_law"
_URL_ATTRIBUTES = ("http.url", "http.target", "url.full")
_QUERY_ATTRIBUTES = ("url.query", "http.query")


def redact_url_attributes(span: Span, scope: object = None) -> None:
    """Strip query strings from a span's URL attributes. Also the FastAPI ``server_request_hook``, which runs
    after the instrumentation has (re)written the request attributes."""
    attributes = getattr(span, "attributes", None) or {}
    for key in _URL_ATTRIBUTES:
        value = attributes.get(key)
        if isinstance(value, str) and "?" in value:
            span.set_attribute(key, value.split("?", 1)[0])
    for key in _QUERY_ATTRIBUTES:
        if key in attributes:
            span.set_attribute(key, "[redacted]")


class RedactQueryStrings(SpanProcessor):
    """Strip query strings from URL attributes of spans that are created with them."""

    def on_start(self, span: SdkSpan, parent_context: Context | None = None) -> None:
        redact_url_attributes(span)


def record_error(span: Span, exc: BaseException) -> None:
    """Mark a span failed with the exception's type only; messages may contain a user's text."""
    name = type(exc).__name__
    span.set_status(Status(StatusCode.ERROR, name))
    span.add_event("exception", {"exception.type": name})


def setup_tracing(settings: Settings, *, exporter: SpanExporter | None = None) -> TracerProvider:
    """Install the global tracer provider once; later calls return the provider already installed."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current

    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: settings.tracing.service_name}))
    provider.add_span_processor(RedactQueryStrings())  # first, so exporters only ever see redacted spans
    if exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(exporter))
    elif settings.tracing.enabled:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

        otlp = OTLPSpanExporter(endpoint=settings.tracing.otlp_endpoint, insecure=True)
        provider.add_span_processor(BatchSpanProcessor(otlp))
    trace.set_tracer_provider(provider)
    return provider


@contextlib.contextmanager
def stage(name: str, **attributes: str | float | bool) -> Iterator[Span]:
    """Time one pipeline stage as a span and a ``bl_stage_seconds{stage=name}`` observation."""
    tracer = trace.get_tracer(_TRACER_NAME)
    started = time.perf_counter()
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as span:
        for key, value in attributes.items():
            span.set_attribute(key, value)
        try:
            yield span
        except BaseException as exc:
            record_error(span, exc)
            STAGE_ERRORS.labels(stage=name).inc()
            raise
        finally:
            STAGE_SECONDS.labels(stage=name).observe(time.perf_counter() - started)
