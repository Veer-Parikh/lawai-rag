"""Client-side rate limiter for the Gemini free tier: so many requests a minute, and a daily budget.

A batch spreads its requests evenly. For a user, an even spread would mean six seconds of waiting for the second question, so there only the number in
any sixty seconds counts.
"""
from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime

from bharat_law.generation.llm import DailyBudgetExceeded, LLMBusy


def _utc_today() -> date:
    return datetime.now(UTC).date()


class RateLimiter:
    def __init__(
        self,
        rpm: int,
        rpd: int,
        *,
        spread: bool = True,
        max_wait_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        today: Callable[[], date] = _utc_today,
    ) -> None:
        self._interval, self._slots = (60.0 / rpm, 1) if spread else (60.0, rpm)
        self._rpd, self._max_wait_s = rpd, max_wait_s
        self._clock = clock
        self._sleep = sleep
        self._today = today
        self._lock = asyncio.Lock()
        self._taken: deque[float] = deque(maxlen=self._slots)  # when the last requests started
        self._day: date | None = None
        self._count = 0

    async def acquire(self) -> None:
        """Wait for the next free request slot; raise DailyBudgetExceeded once today's budget is spent, and LLMBusy if the wait is longer than ``max_wait_s``."""
        async with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._count = day, 0
            if self._count >= self._rpd:
                raise DailyBudgetExceeded(f"daily budget of {self._rpd} requests used up for {day.isoformat()} (UTC)")
            now = self._clock()
            wait = self._taken[0] + self._interval - now if len(self._taken) == self._slots else 0
            if self._max_wait_s is not None and wait > self._max_wait_s:
                raise LLMBusy(f"more than {self._slots} requests a minute: the next one is possible in {wait:.0f} s")
            if wait > 0:
                await self._sleep(wait)
                now = self._clock()
            self._taken.append(now)
            self._count += 1
