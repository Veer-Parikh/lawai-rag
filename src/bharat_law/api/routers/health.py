"""GET /health: version, effective-config fingerprint and the state of each dependency."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from bharat_law import __version__
from bharat_law.api.deps import get_app_settings, get_clients
from bharat_law.api.middleware import limiter
from bharat_law.core.clients import Clients, check_health
from bharat_law.core.config import Settings, config_hash
from bharat_law.core.tracing import stage

router = APIRouter()


class HealthResponse(BaseModel):
    status: str
    version: str
    config_hash: str
    dependencies: dict[str, str]


@router.get("/health", response_model=HealthResponse)
@limiter.exempt
async def health(
    settings: Settings = Depends(get_app_settings), clients: Clients = Depends(get_clients)
) -> HealthResponse:
    """Always 200 while the process is up; an outage shows as "down"/"missing" in ``dependencies``."""
    with stage("health.check"):
        dependencies = await check_health(clients)
    dependencies["gemini"] = "configured" if settings.gemini.api_key is not None else "missing"
    return HealthResponse(status="ok", version=__version__, config_hash=config_hash(settings), dependencies=dependencies)
