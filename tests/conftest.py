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


@pytest.fixture
def settings(tmp_path):
    """Settings for one test: stores under tmp_path, no Gemini key, unreachable infra, tracing off."""
    from bharat_law.core.config import Settings

    return Settings(
        _env_file=None,
        paths={"state_dir": tmp_path / "state", "data_dir": tmp_path / "data"},
        auth={"admin_password": "correct horse", "secret": "t" * 64},
        gemini={"api_key": None},
        tracing={"enabled": False},
        qdrant={"url": "http://127.0.0.1:1", "grpc_port": 2, "prefer_grpc": False, "timeout_s": 1},
        redis={"url": "redis://127.0.0.1:1/0", "timeout_s": 0.05},
    )


@pytest.fixture
def client(settings):
    from fastapi.testclient import TestClient

    from bharat_law.api.app import create_app
    from bharat_law.api.middleware import limiter

    limiter.enabled = False  # rate limits are per client IP, and every test shares one fake IP
    with TestClient(create_app(settings)) as test_client:
        yield test_client
    limiter.enabled = True
