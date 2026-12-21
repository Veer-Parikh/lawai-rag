"""Change feed for researchers, source watch for administrators (ported from legacy/api/routers/changes.py)."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from bharat_law.api.auth import Principal, require_admin
from bharat_law.api.deps import get_app_settings
from bharat_law.api.jobs import ProgressFn, jobs
from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.registry import SourceRegistry
from bharat_law.sources.watch import WATCH_FILE, change_log, check_sources, watched_sources

logger = get_logger(__name__)
router = APIRouter()
admin_router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class CheckRequest(BaseModel):
    source_ids: list[str] | None = None


def run_check(settings: Settings, source_ids: list[str] | None = None,
              progress: ProgressFn | None = None) -> dict[str, int]:
    registry = SourceRegistry()
    sources, _ = watched_sources(WATCH_FILE, registry)
    if source_ids:
        sources = [source for source in sources if source.source_id in source_ids]
    with PoliteClient(settings.sources, registry) as client:
        return check_sources(sources, client=client, log=change_log(settings), on_progress=progress)


@router.get("/changes")
async def change_feed(limit: int = Query(50, ge=1, le=200),
                      settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    """New and changed official sources, newest first."""
    return {"events": [event.to_dict() for event in change_log(settings).feed(limit)]}


@admin_router.get("/sources")
async def list_sources(settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    sources, skipped = watched_sources(WATCH_FILE, SourceRegistry())
    latest = change_log(settings).latest_by_source()
    job = jobs.latest("source_check")
    return {
        "sources": [
            {"source_id": s.source_id, "title": s.title, "url": s.url, "authority": s.authority,
             "document_type": s.document_type,
             "last_check": latest.get(s.source_id, {}).get("last_check"),
             "last_change": latest.get(s.source_id, {}).get("last_change")}
            for s in sources
        ],
        "not_watched": [
            {"source_id": row["source_id"], "title": row["title"], "authority": row.get("authority"),
             "reason": row["reason"]}
            for row in skipped
        ],
        "interval_hours": settings.sources.watch_interval_hours,
        "job": job.to_dict() if job else None,
    }


@admin_router.post("/sources/check")
async def start_source_check(body: CheckRequest, principal: Principal = Depends(require_admin),
                             settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    if body.source_ids:
        known = {s.source_id for s in watched_sources(WATCH_FILE, SourceRegistry())[0]}
        unknown = sorted(set(body.source_ids) - known)
        if unknown:
            raise HTTPException(status_code=400, detail=f"Not watched: {', '.join(unknown)}")
    try:
        job = jobs.start("source_check", lambda progress: run_check(settings, body.source_ids, progress),
                         requested_by=principal.name)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.to_dict()


async def periodic_watch(settings: Settings, *, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                         start: Callable[..., Any] = jobs.start) -> None:
    """Start a source check every ``sources.watch_interval_hours`` (the lifespan runs this only when > 0)."""
    seconds = settings.sources.watch_interval_hours * 3600
    while True:
        await sleep(seconds)
        try:
            start("source_check", lambda progress: run_check(settings, None, progress), requested_by="Scheduled check")
        except RuntimeError:
            logger.info("scheduled source check skipped: a check is already running")
