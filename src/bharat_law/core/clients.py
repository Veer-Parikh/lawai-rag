"""Pooled clients for Qdrant and Redis, created once per process in the API lifespan.

Creating a client does not connect: the first request does. ``check_health`` probes both services with a
short timeout and never raises, so the API starts and reports an outage instead of crashing.
"""
from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Any, Literal

import redis.asyncio as aioredis
from qdrant_client import AsyncQdrantClient
from redis.exceptions import RedisError, ResponseError

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger

logger = get_logger(__name__)

Status = Literal["up", "down"]


@dataclass
class Clients:
    qdrant: AsyncQdrantClient
    redis: aioredis.Redis


class WritesToDisk(RedisError):
    """This Redis would put on a disk what it is given, or does not say whether it does. It gets nothing: what we keep there comes from questions (rule R5)."""


async def _only_in_memory(connection: Any) -> None:
    """Runs on every new connection, so a Redis that takes the place of another one is checked too, also when nobody noticed the change."""
    await connection.on_connect()
    await connection.send_command("CONFIG", "GET", "save", "appendonly")
    try:
        reply = await connection.read_response()
    except ResponseError as exc:
        raise WritesToDisk("Redis does not say whether it writes to a disk") from exc
    pairs = reply.items() if isinstance(reply, dict) else zip(reply[::2], reply[1::2], strict=True)  # depends on the version of the protocol
    if {bytes(name): bytes(value) for name, value in pairs} != {b"save": b"", b"appendonly": b"no"}:
        raise WritesToDisk("Redis is set up to write to a disk (save, appendonly)")


async def open_clients(settings: Settings) -> Clients:
    qdrant = AsyncQdrantClient(
        url=settings.qdrant.url,
        grpc_port=settings.qdrant.grpc_port,
        prefer_grpc=settings.qdrant.prefer_grpc,
        timeout=math.ceil(settings.qdrant.timeout_s),
        check_compatibility=False,  # the version check is a network call; keep construction offline
        cloud_inference=True,  # Qdrant itself turns BM25 texts into vectors (see retrieval/qdrant_store.py)
    )
    # When all connections are in use, this pool waits for one (up to 20 s). The default pool raises an error, and that looks like an outage.
    pool = aioredis.BlockingConnectionPool.from_url(
        settings.redis.url, max_connections=settings.redis.max_connections, redis_connect_func=_only_in_memory,
        socket_timeout=settings.redis.timeout_s, socket_connect_timeout=settings.redis.timeout_s)
    return Clients(qdrant=qdrant, redis=aioredis.Redis.from_pool(pool))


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
