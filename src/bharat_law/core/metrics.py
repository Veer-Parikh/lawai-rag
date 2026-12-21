"""Prometheus metrics shared by every pipeline stage (scraped from GET /metrics)."""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry()

STAGE_SECONDS = Histogram(
    "bl_stage_seconds",
    "Pipeline stage latency",
    ["stage"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    registry=REGISTRY,
)

STAGE_ERRORS = Counter("bl_stage_errors_total", "Pipeline stage errors", ["stage"], registry=REGISTRY)

INGEST_DOCUMENTS = Counter(
    "bl_ingest_documents_total",
    "Documents handled by the acquisition and normalisation stages",
    ["tier", "stage", "status"],
    registry=REGISTRY,
)


def render_metrics() -> tuple[bytes, str]:
    """Body and content type for the Prometheus scrape endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
