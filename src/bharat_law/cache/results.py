"""Results of the search in Redis. The key comes from the plan (``keys.plan_key``). The question itself is not stored, only what was found."""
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
class _Entry:
    stored_at: float
    result: RetrievalResult = field(repr=False)


@dataclass(frozen=True)
class Stored:
    result: RetrievalResult = field(repr=False)
    age_s: int


_ENTRY = TypeAdapter(_Entry)


class ResultStore:
    def __init__(self, store: RedisStore, *, ttl_s: int, clock: Callable[[], float] = time.time) -> None:
        self._store, self._ttl_s, self._clock = store, ttl_s, clock

    async def get(self, key: str) -> Stored | None:
        raw = await self._store.get(f"bl:result:{key}")
        if raw is None:
            return None
        try:
            entry = _ENTRY.validate_json(zlib.decompress(raw))
        except (zlib.error, ValidationError) as exc:
            logger.warning("a damaged cache entry was ignored (%s)", type(exc).__name__)
            return None
        return Stored(entry.result, max(0, round(self._clock() - entry.stored_at)))

    async def put(self, key: str, result: RetrievalResult) -> None:
        raw = zlib.compress(_ENTRY.dump_json(_Entry(self._clock(), result)), 1)  # 150 kB of JSON become 30
        await self._store.set(f"bl:result:{key}", raw, ttl_s=self._ttl_s)
