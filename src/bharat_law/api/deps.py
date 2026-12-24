"""Request dependencies and the stores behind them. Every store path comes from Settings."""
from __future__ import annotations

import threading
from pathlib import Path

from fastapi import FastAPI, Request

from bharat_law.cache.search import CachedSearch
from bharat_law.core.clients import Clients
from bharat_law.core.config import Settings
from bharat_law.generation.stream import Answerer
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.legal.store import DocumentStore
from bharat_law.workspace.feedback import FeedbackStore
from bharat_law.workspace.matters import MatterStore

_lock = threading.Lock()
_crosswalks: dict[str, CrosswalkStore] = {}


def get_app_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_clients(request: Request) -> Clients:
    clients: Clients = request.app.state.clients
    return clients


def get_search(request: Request) -> CachedSearch:
    return make_search(request.app)


def get_answerer(request: Request) -> Answerer:
    return make_answerer(request.app)


def make_answerer(app: FastAPI) -> Answerer:
    return Answerer(make_search(app), app.state.settings, llm=app.state.llm, answers=app.state.caches.answers)


def make_search(app: FastAPI) -> CachedSearch:
    """Put together for each request; what lasts is in the parts."""
    state = app.state
    return CachedSearch(state.planner, state.retriever, state.settings, results=state.caches.results, similar=state.caches.similar)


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


def feedback_store(settings: Settings) -> FeedbackStore:
    state = settings.paths.state_dir
    return FeedbackStore(state / "feedback.sqlite3", cases=state / "reviewed_cases.jsonl")


def matter_store(settings: Settings) -> MatterStore:
    return MatterStore(settings.paths.state_dir / "workspace.sqlite3")
