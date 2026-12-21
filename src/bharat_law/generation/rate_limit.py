"""Client-side rate limiter for the Gemini free tier: spaces requests and enforces a daily budget."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime

from bharat_law.generation.llm import DailyBudgetExceeded


def _utc_today() -> date:
    return datetime.now(UTC).date()


class RateLimiter:
    def __init__(
        self,
        rpm: int,
        rpd: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        today: Callable[[], date] = _utc_today,
    ) -> None:
        self._interval = 60.0 / rpm
        self._rpd = rpd
        self._clock = clock
        self._sleep = sleep
        self._today = today
        self._lock = asyncio.Lock()
        self._next_at: float | None = None
        self._day: date | None = None
        self._count = 0

    async def acquire(self) -> None:
        """Wait for the next free request slot; raise DailyBudgetExceeded once today's budget is spent."""
        async with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._count = day, 0
            if self._count >= self._rpd:
                raise DailyBudgetExceeded(f"daily budget of {self._rpd} requests used up for {day.isoformat()} (UTC)")
            now = self._clock()
            if self._next_at is not None and now < self._next_at:
                await self._sleep(self._next_at - now)
                now = self._clock()
            self._next_at = now + self._interval
            self._count += 1
