"""Shared pytest fixtures for the bharat_law test suite."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_bl_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop every BL_* variable so the owner's shell never leaks into a test."""
    for key in [k for k in os.environ if k.startswith("BL_")]:
        monkeypatch.delenv(key)


@pytest.fixture(scope="session")
def span_exporter():
    """One in-memory span exporter for the whole session, installed as the global tracer provider."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from bharat_law.core.config import Settings
    from bharat_law.core.tracing import setup_tracing

    exporter = InMemorySpanExporter()
    setup_tracing(Settings(_env_file=None), exporter=exporter)
    yield exporter


@pytest.fixture(autouse=True)
def _clear_spans(span_exporter):
    """Each test starts with no finished spans."""
    span_exporter.clear()
