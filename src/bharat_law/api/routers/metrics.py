"""GET /metrics: Prometheus scrape endpoint."""
from __future__ import annotations

from fastapi import APIRouter, Response

from bharat_law.api.middleware import limiter
from bharat_law.core.metrics import render_metrics

router = APIRouter()


@router.get("/metrics", include_in_schema=False)
@limiter.exempt
async def metrics() -> Response:
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)
