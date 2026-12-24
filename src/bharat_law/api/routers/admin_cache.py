"""GET /admin/cache: the counters of the caches, for a person. Prometheus reads the same ones from /metrics."""
from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Depends

from bharat_law.api.auth import require_admin
from bharat_law.api.deps import get_app_settings
from bharat_law.api.schemas.admin_cache import CacheLayerOut, CacheOut
from bharat_law.core.config import Settings
from bharat_law.core.metrics import REGISTRY

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])

_SINCE = datetime.now(UTC)  # the counters start at zero when the process does
_LAYERS = ("retrieval", "semantic", "exact", "embedding")  # what was found, the answer written from it ("exact"), and what saves one step only


def _count(layer: str, result: str) -> int:
    return int(REGISTRY.get_sample_value("bl_cache_requests_total", {"layer": layer, "result": result}) or 0)


def _mean_hit_ms(layer: str) -> float | None:
    count = REGISTRY.get_sample_value("bl_cache_hit_seconds_count", {"layer": layer})
    seconds = REGISTRY.get_sample_value("bl_cache_hit_seconds_sum", {"layer": layer})
    return round(seconds / count * 1000, 1) if count and seconds is not None else None


@router.get("/cache", response_model=CacheOut)
async def cache_counters(settings: Settings = Depends(get_app_settings)) -> CacheOut:
    return CacheOut(since=_SINCE, ttl_s=settings.cache.ttl_s, vector_ttl_s=settings.cache.vector_ttl_s, layers=[
        CacheLayerOut(layer=layer, on=getattr(settings.flags.cache, layer), hits=_count(layer, "hit"), misses=_count(layer, "miss"),
                      errors=_count(layer, "error"), not_stored=_count(layer, "not_stored"), mean_hit_ms=_mean_hit_ms(layer)) for layer in _LAYERS])
