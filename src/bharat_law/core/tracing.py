"""OpenTelemetry tracing plus the ``stage()`` helper that times every pipeline step.

``stage("retrieve.dense")`` opens a span (exported to Jaeger over OTLP) and records the same duration in
the ``bl_stage_seconds`` Prometheus histogram, so one call gives both a trace and a latency metric.
"""
from __future__ import annotations

import contextlib
import time
from collections.abc import Iterator

from opentelemetry import trace
from opentelemetry.sdk.resources import SERVICE_NAME, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExporter
from opentelemetry.trace import Span, Status, StatusCode

from bharat_law.core.config import Settings
from bharat_law.core.metrics import STAGE_ERRORS, STAGE_SECONDS

_TRACER_NAME = "bharat_law"


def setup_tracing(settings: Settings, *, exporter: SpanExporter | None = None) -> TracerProvider:
    """Install the global tracer provider once; later calls return the provider already installed."""
    current = trace.get_tracer_provider()
    if isinstance(current, TracerProvider):
        return current

    provider = TracerProvider(resource=Resource.create({SERVICE_NAME: settings.tracing.service_name}))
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
            span.set_status(Status(StatusCode.ERROR, str(exc)))
            span.record_exception(exc)
            STAGE_ERRORS.labels(stage=name).inc()
            raise
        finally:
            STAGE_SECONDS.labels(stage=name).observe(time.perf_counter() - started)
