"""Redis behind one small class (rule R9). A cache may fail at any time, and then only costs its benefit.

An outage is raised as ``CacheUnavailable`` and seen in the metric, the log and ``/health`` (rule R6). After one, Redis is left alone for a while, so
that not every question waits for the same timeout. A Redis that writes to a disk is not used: what is cached comes from questions (rule R5).
"""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import RedisError, ResponseError

from bharat_law.core.logging import get_logger
from bharat_law.core.metrics import CACHE_REQUESTS
from bharat_law.core.tracing import stage

logger = get_logger(__name__)

class CacheUnavailable(RuntimeError):
    """Redis cannot be used now. The message never contains a key or a value."""


class RedisStore:
    """One per process; every layer uses it."""

    def __init__(self, client: aioredis.Redis, *, pause_s: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._client, self._pause_s, self._clock = client, pause_s, clock
        self._paused_until = float("-inf")
        self._checked = False  # that it keeps nothing on disk
        self._problem = ""  # what was logged last

    async def call[T](self, work: Callable[[Any], Awaitable[T]]) -> T:
        """``work`` gets the client; its commands must not contain any text of a question. Only this class turns errors of Redis into
        ``CacheUnavailable``."""
        if self._clock() < self._paused_until:
            raise CacheUnavailable(self._problem)
        try:
            if not self._checked:
                await self._check_memory_only()
            return await work(self._client)
        except ResponseError as exc:  # it is there, but refuses this command: the others may still work
            self._complain(f"Redis refused a command ({str(exc).partition(',')[0]})")
            raise CacheUnavailable(self._problem) from None
        except (RedisError, OSError, TimeoutError) as exc:
            self._pause(f"Redis did not answer ({type(exc).__name__})")
            raise CacheUnavailable(self._problem) from None

    async def _check_memory_only(self) -> None:
        found = {str(_text(k)): str(_text(v)) for k, v in (await self._client.config_get("save", "appendonly")).items()}
        if found.get("save") != "" or found.get("appendonly") != "no":
            self._pause("Redis is set up to write to a disk (save, appendonly)", error=True)
            raise CacheUnavailable(self._problem)
        self._checked = True
        if self._problem:
            logger.info("Redis is used again")
            self._problem = ""

    def _pause(self, problem: str, *, error: bool = False) -> None:
        self._paused_until, self._checked = self._clock() + self._pause_s, False  # another server may answer next time
        self._complain(problem, error=error)

    def _complain(self, problem: str, *, error: bool = False) -> None:
        if problem != self._problem:
            (logger.error if error else logger.warning)("%s: the cache is not used until that changes", problem)
            self._problem = problem

    async def get(self, key: str) -> bytes | None:
        async def read(client: Any) -> bytes | None:
            value: bytes | None = await client.get(key)
            return value
        return await self.call(read)

    async def set(self, key: str, value: bytes, *, ttl_s: int) -> None:
        await self.call(lambda client: client.set(key, value, ex=ttl_s))


def _text(value: object) -> object:
    return value.decode() if isinstance(value, bytes) else value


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


async def keep(write: Awaitable[None]) -> None:
    """Store something if Redis is there. The store has already logged an outage, and the answer does not depend on it."""
    with suppress(CacheUnavailable):
        await write
