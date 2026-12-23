"""The last few questions of a conversation, so that "and for a second offence?" can be understood.

Only in memory, never on disk or in a log (rule R5), and forgotten after ``ttl_s``. The client chooses the session id;
whoever knows it can ask follow-ups to these questions, so the API demands one that cannot be guessed.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from collections.abc import Callable


class Sessions:
    def __init__(self, *, turns: int, ttl_s: float, limit: int, clock: Callable[[], float] = time.monotonic) -> None:
        self._turns, self._ttl_s, self._limit, self._clock = turns, ttl_s, limit, clock
        self._questions: OrderedDict[str, tuple[float, tuple[str, ...]]] = OrderedDict()  # least recently used first
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._questions)

    def history(self, session: str) -> tuple[str, ...]:
        """Oldest first."""
        with self._lock:
            self._forget()
            return self._questions.get(session, (0.0, ()))[1]

    def add(self, session: str, question: str) -> None:
        with self._lock:
            self._forget()
            _, earlier = self._questions.pop(session, (0.0, ()))
            self._questions[session] = self._clock(), (*earlier, question)[-self._turns:]
            if len(self._questions) > self._limit:
                self._questions.popitem(last=False)

    def _forget(self) -> None:
        oldest = self._clock() - self._ttl_s
        while self._questions and next(iter(self._questions.values()))[0] < oldest:
            self._questions.popitem(last=False)
