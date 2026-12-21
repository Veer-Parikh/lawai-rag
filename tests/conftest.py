"""Shared pytest fixtures for the bharat_law test suite."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_bl_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop every BL_* variable so the owner's shell never leaks into a test."""
    for key in [k for k in os.environ if k.startswith("BL_")]:
        monkeypatch.delenv(key)
