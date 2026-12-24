"""Entries in Redis with the time they were stored, and the results of the search as the first kind of them.

The key of a result comes from the plan (``keys.plan_key``). The question itself is not stored, only what was found."""
from __future__ import annotations

import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import TypeAdapter, ValidationError

from bharat_law.cache.store import RedisStore
from bharat_law.core.logging import get_logger
from bharat_law.retrieval.types import RetrievalResult

logger = get_logger(__name__)


@dataclass(frozen=True)
class Stored[T]:
    value: T = field(repr=False)
    age_s: int


class EntryStore[T]:
    """One kind of entry: compressed JSON of a dataclass. A damaged entry counts as none."""

    def __init__(self, store: RedisStore, prefix: str, kind: type[T], *, ttl_s: int, clock: Callable[[], float]) -> None:
        self._store, self._prefix, self._ttl_s, self._clock = store, prefix, ttl_s, clock
        self._entry: TypeAdapter[tuple[float, T]] = TypeAdapter(tuple[float, kind])  # type: ignore[valid-type]

    async def get(self, key: str) -> Stored[T] | None:
        raw = await self._store.get(f"bl:{self._prefix}:{key}")
        if raw is None:
            return None
        try:
            stored_at, value = self._entry.validate_json(zlib.decompress(raw))
        except (zlib.error, ValidationError) as exc:
            logger.warning("a damaged cache entry was ignored (%s)", type(exc).__name__)
            return None
        return Stored(value, max(0, round(self._clock() - stored_at)))

    async def put(self, key: str, value: T) -> None:
        raw = zlib.compress(self._entry.dump_json((self._clock(), value)), 1)  # 150 kB of JSON become 30
        await self._store.set(f"bl:{self._prefix}:{key}", raw, ttl_s=self._ttl_s)


class ResultStore(EntryStore[RetrievalResult]):
    def __init__(self, store: RedisStore, *, ttl_s: int, clock: Callable[[], float] = time.time) -> None:
        super().__init__(store, "result", RetrievalResult, ttl_s=ttl_s, clock=clock)
