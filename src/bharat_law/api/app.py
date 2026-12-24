"""FastAPI application factory.

Run with: ``uvicorn bharat_law.api.app:app --reload --port 8000``. The app starts even when Qdrant, Redis
or the Gemini key is missing; ``GET /health`` reports what is down.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from bharat_law import __version__
from bharat_law.api.deps import crosswalk_store, make_answerer
from bharat_law.api.middleware import enforce_default_limit, register_middleware
from bharat_law.api.routers import (
    admin_cache,
    admin_legal,
    admin_review,
    auth,
    changes,
    chat,
    documents,
    feedback,
    health,
    judgments,
    legal,
    matters,
    metrics,
    search,
)
from bharat_law.cache.search import Caches
from bharat_law.core.clients import close_clients, open_clients
from bharat_law.core.config import Settings, config_hash, get_settings
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.tracing import redact_url_attributes, setup_tracing
from bharat_law.generation.llm import LazyLLM, make_llm
from bharat_law.query.plan import Planner
from bharat_law.retrieval.orchestrator import Retriever

logger = get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging()
        setup_tracing(settings)
        app.state.clients = await open_clients(settings)
        caches = app.state.caches = Caches(app.state.clients.redis, settings)
        retriever = app.state.retriever = Retriever(app.state.clients.qdrant, settings, vectors=caches.vectors,
                                                    crosswalk=lambda: crosswalk_store(settings).all(),
                                                    crosswalk_state=lambda: crosswalk_store(settings).state())
        llm = app.state.llm = LazyLLM(lambda: make_llm(settings, purpose="api"))  # one for rewriting and answering: it counts the calls
        app.state.planner = Planner(settings, embed=retriever.embed_queries, make_llm=lambda: llm)
        make_answerer(app)  # a wrong setting stops the start, not the first question
        warm_up = asyncio.create_task(llm.warm_up())  # the port is open meanwhile
        watch = (asyncio.create_task(changes.periodic_watch(settings))
                 if settings.sources.watch_interval_hours > 0 else None)
        logger.info("Bharat Law API %s ready (config %s)", __version__, config_hash(settings))
        try:
            yield
        finally:
            warm_up.cancel()
            if watch is not None:
                watch.cancel()
            await retriever.close()
            await close_clients(app.state.clients)
            logger.info("Bharat Law API stopped")

    app = FastAPI(
        title="Bharat Law",
        description="Evidence-first Indian legal research (RAG learning revamp).",
        version=__version__,
        lifespan=lifespan,
        dependencies=[Depends(enforce_default_limit)],
    )
    app.state.settings = settings
    register_middleware(app, settings)

    app.include_router(health.router, tags=["Health"])
    app.include_router(metrics.router, tags=["Observability"])
    app.include_router(auth.router, tags=["Auth"])
    app.include_router(search.router, tags=["Search"])
    app.include_router(chat.router, tags=["Answers"])
    app.include_router(legal.router, tags=["Legal reference"])
    app.include_router(documents.router, tags=["Documents"])
    app.include_router(judgments.router, tags=["Documents"])
    app.include_router(matters.router, tags=["Matters"])
    app.include_router(feedback.router, tags=["Feedback"])
    app.include_router(admin_legal.router, tags=["Admin"])
    app.include_router(admin_cache.router, tags=["Admin"])
    app.include_router(admin_review.router, tags=["Admin"])
    app.include_router(changes.router, tags=["Changes"])
    app.include_router(changes.admin_router, tags=["Admin"])

    FastAPIInstrumentor.instrument_app(app, excluded_urls="metrics", server_request_hook=redact_url_attributes)
    return app


app = create_app()
