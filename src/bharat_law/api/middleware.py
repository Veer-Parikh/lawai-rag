"""Rate limiting, CORS and the catch-all error handler."""
from __future__ import annotations

import traceback
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger

logger = get_logger(__name__)

# Keyed by client IP. enforce_default_limit applies the default to every route; @limiter.limit(...) overrides
# it for one route and @limiter.exempt removes it (health checks and Prometheus scrapes).
limiter = Limiter(key_func=get_remote_address, default_limits=["30/minute"])


def enforce_default_limit(request: Request) -> None:
    """App-wide dependency that applies the default limit (raises ``RateLimitExceeded`` → 429).

    slowapi's own SlowAPIMiddleware cannot be used: it looks for the route in ``app.routes`` before routing,
    and FastAPI ≥ 0.16x keeps included routers there as lazy wrappers, so it never finds a handler and limits
    nothing. A dependency runs after routing, when ``scope["endpoint"]`` is known. This calls slowapi's
    internal check (the one its middleware uses); tests/integration/test_rate_limit.py pins the behaviour.
    """
    endpoint = request.scope.get("endpoint")
    if not limiter.enabled or endpoint is None:
        return
    name = f"{endpoint.__module__}.{endpoint.__name__}"
    if name in limiter._exempt_routes or name in limiter._route_limits:
        return
    limiter._check_request_limit(request, endpoint, True)


async def _invalid_request(_request: Request, exc: Exception) -> JSONResponse:
    """What is wrong and where, without FastAPI's copy of the input: it may hold a question, or text that is not valid Unicode."""
    assert isinstance(exc, RequestValidationError)
    return JSONResponse(status_code=422, content={"detail": [{key: e[key] for key in ("type", "loc", "msg")} for e in exc.errors()]})


def register_middleware(app: FastAPI, settings: Settings) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]
    app.add_exception_handler(RequestValidationError, _invalid_request)

    @app.middleware("http")
    async def catch_unhandled(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        # Caught here, inside the tracing middleware, so the exception (and its message, which may hold a
        # user's question: rule R5) never reaches the span or uvicorn's error log. The log line keeps the
        # route, the error type and the stack frames, but not the message.
        try:
            return await call_next(request)
        except Exception as exc:  # noqa: BLE001 - the catch-all 500 handler; logged without the message (R5)
            frames = "".join(traceback.format_tb(exc.__traceback__))
            logger.error("unhandled %s on %s %s\n%s", type(exc).__name__, request.method, request.url.path, frames)
            return JSONResponse(
                status_code=500,
                content={"error": "internal_server_error", "detail": "An unexpected error occurred. Please try again."},
            )
