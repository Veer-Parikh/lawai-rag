"""Pooled clients for Qdrant and Redis, created once per process in the API lifespan.

Creating a client does not connect: the first request does. ``check_health`` probes both services with a
short timeout and never raises, so the API starts and reports an outage instead of crashing.
"""
from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Literal

import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger

logger = get_logger(__name__)

Status = Literal["up", "down"]


@dataclass
class Clients:
    qdrant: AsyncQdrantClient
    redis: aioredis.Redis


async def open_clients(settings: Settings) -> Clients:
    qdrant = AsyncQdrantClient(
        url=settings.qdrant.url,
        grpc_port=settings.qdrant.grpc_port,
        prefer_grpc=settings.qdrant.prefer_grpc,
        timeout=math.ceil(settings.qdrant.timeout_s),
        check_compatibility=False,  # the version check is a network call; keep construction offline
        cloud_inference=True,  # Qdrant itself turns BM25 texts into vectors (see retrieval/qdrant_store.py)
    )
    redis = aioredis.Redis.from_url(settings.redis.url, max_connections=settings.redis.max_connections,
                                    socket_timeout=settings.redis.timeout_s, socket_connect_timeout=settings.redis.timeout_s)
    return Clients(qdrant=qdrant, redis=redis)


async def close_clients(clients: Clients) -> None:
    await clients.qdrant.close()
    await clients.redis.aclose()


async def _probe(name: str, check: Awaitable[object], timeout_s: float) -> Status:
    try:
        await asyncio.wait_for(check, timeout=timeout_s)
        return "up"
    except Exception as exc:  # noqa: BLE001 - any failure (refused, timeout, protocol) means "down"
        logger.warning("dependency %s is down: %s", name, type(exc).__name__)
        return "down"


async def check_health(clients: Clients, *, timeout_s: float = 1.0) -> dict[str, str]:
    qdrant, redis = await asyncio.gather(
        _probe("qdrant", clients.qdrant.get_collections(), timeout_s),
        _probe("redis", clients.redis.ping(), timeout_s),
    )
    return {"qdrant": qdrant, "redis": redis}
