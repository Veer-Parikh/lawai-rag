"""Redis behind one small class (rule R9). A cache may fail at any time, and then only costs its benefit.

An outage is raised as ``CacheUnavailable`` and seen in the metric and the log (rule R6); ``/health`` only says whether Redis answers. After an outage Redis
is left alone for a while, so that not every question waits for the same timeout. A Redis that writes to a disk counts as an outage: see ``core.clients``.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import RedisError, ResponseError

from bharat_law.core.clients import WritesToDisk
from bharat_law.core.logging import get_logger
from bharat_law.core.metrics import CACHE_REQUESTS
from bharat_law.core.tracing import stage

logger = get_logger(__name__)

_SAY_AGAIN_S = 60  # a problem that lasts is logged once a minute


class CacheUnavailable(RuntimeError):
    """Redis cannot be used now. The message never contains a key or a value."""


class RedisStore:
    """One per process; every layer uses it."""

    def __init__(self, client: aioredis.Redis, *, pause_s: float, at_once: int = 20, clock: Callable[[], float] = time.monotonic) -> None:
        """``at_once``: as many as there are connections."""
        self._client, self._pause_s, self._clock = client, pause_s, clock
        self._turn = asyncio.Semaphore(at_once)
        self._paused_until = float("-inf")
        self._problem = ""  # why it is paused
        self._said: dict[str, float] = {}  # problem -> when it was logged last

    async def call[T](self, work: Callable[[Any], Awaitable[T]]) -> T:
        """``work`` gets the client; its commands must not contain any text of a question. Only this class turns errors of Redis into
        ``CacheUnavailable``."""
        async with self._turn:  # here and not in the pool, because those who had to wait must ask again whether Redis is there
            if self._clock() < self._paused_until:
                raise CacheUnavailable(self._problem)
            return await self._call(work)

    async def _call[T](self, work: Callable[[Any], Awaitable[T]]) -> T:
        try:
            result = await work(self._client)
        except WritesToDisk as exc:
            self._pause(str(exc), error=True)
            raise CacheUnavailable(self._problem) from None
        except ResponseError as exc:  # it is there, but refuses this command: the others may still work
            problem = f"Redis refused a command ({str(exc).partition(',')[0]})"
            self._say(problem)
            raise CacheUnavailable(problem) from None
        except (RedisError, OSError, TimeoutError) as exc:
            self._pause(f"Redis did not answer ({type(exc).__name__})")
            raise CacheUnavailable(self._problem) from None
        if self._problem and self._clock() >= self._paused_until:
            logger.info("Redis is used again")
            self._problem = ""
            self._said.clear()
        return result

    def _pause(self, problem: str, *, error: bool = False) -> None:
        self._paused_until, self._problem = self._clock() + self._pause_s, problem
        self._say(f"{problem}: the cache is off, and tried again every {self._pause_s:g} s", error=error)

    def _say(self, problem: str, *, error: bool = False) -> None:
        now = self._clock()
        if now - self._said.get(problem, float("-inf")) >= _SAY_AGAIN_S:
            (logger.error if error else logger.warning)(problem)
            self._said[problem] = now

    async def get(self, key: str) -> bytes | None:
        async def read(client: Any) -> bytes | None:
            value: bytes | None = await client.get(key)
            return value
        return await self.call(read)

    async def set(self, key: str, value: bytes, *, ttl_s: int) -> None:
        await self.call(lambda client: client.set(key, value, ex=ttl_s))

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]:
        """In the order of the keys."""
        async def read(client: Any) -> list[bytes | None]:
            values: list[bytes | None] = await client.mget(keys)
            return values
        return await self.call(read)

    async def set_many(self, values: Mapping[str, bytes], *, ttl_s: int) -> None:
        async def write(client: Any) -> None:
            async with client.pipeline(transaction=False) as pipe:
                for key, value in values.items():
                    pipe.set(key, value, ex=ttl_s)
                await pipe.execute()
        await self.call(write)


async def look[F](layer: str, lookup: Awaitable[F | None]) -> F | None:
    """One lookup as a stage and in the metric. An outage counts as "error" and gives nothing, like a miss."""
    found: F | None = None
    with stage(f"cache.{layer}") as span:
        try:
            found = await lookup
            result = "miss" if found is None else "hit"
        except CacheUnavailable:
            result = "error"
        span.set_attribute("result", result)
    CACHE_REQUESTS.labels(layer=layer, result=result).inc()
    return found


async def keep(layer: str, write: Awaitable[None], *, entries: int = 1) -> None:
    """Store something if Redis takes it. The answer does not depend on it, but what was not stored is counted."""
    try:
        await write
    except CacheUnavailable:
        CACHE_REQUESTS.labels(layer=layer, result="not_stored").inc(entries)
