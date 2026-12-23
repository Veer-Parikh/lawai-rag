"""Request dependencies and the stores behind them. Every store path comes from Settings."""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi import Request

from bharat_law.core.clients import Clients
from bharat_law.core.config import Settings
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.legal.store import DocumentStore
from bharat_law.query.plan import Planner
from bharat_law.retrieval.orchestrator import Retriever
from bharat_law.workspace.matters import MatterStore

_lock = threading.Lock()
_crosswalks: dict[str, CrosswalkStore] = {}


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_clients(request: Request) -> Clients:
    clients: Clients = request.app.state.clients
    return clients


def get_retriever(request: Request) -> Retriever:
    retriever: Retriever = request.app.state.retriever
    return retriever


def get_planner(request: Request) -> Planner:
    planner: Planner = request.app.state.planner
    return planner


def catalog_path(settings: Settings) -> Path:
    return settings.paths.state_dir / "catalog.sqlite3"


def catalog_store(settings: Settings) -> DocumentStore:
    return DocumentStore(catalog_path(settings))


def crosswalk_store(settings: Settings) -> CrosswalkStore:
    """One store per database path; the first use seeds it from the committed crosswalk JSON."""
    path = settings.paths.state_dir / "crosswalk.sqlite3"
    with _lock:
        store = _crosswalks.get(str(path))
        if store is None:
            store = _crosswalks[str(path)] = CrosswalkStore(path)
        return store


def matter_store(settings: Settings) -> MatterStore:
    return MatterStore(settings.paths.state_dir / "workspace.sqlite3")
