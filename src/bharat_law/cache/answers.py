"""Written answers in Redis (ADR-0013, decision 6). ``generation.stream`` makes the key: the plan, and every word that the model reads.

Never stored: answers to questions about somebody's own case, withheld ones, and those from an incomplete search. The words of the question are only in the
key, as a hash. Redis keeps nothing on a disk (``core.clients``).
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from bharat_law.cache.results import EntryStore
from bharat_law.cache.store import RedisStore
from bharat_law.guardrails.output import Flag


@dataclass(frozen=True)
class Written:
    """What came out of the output guardrail."""

    state: Literal["answered", "abstained", "withheld"]
    text: str = field(repr=False)
    cited: tuple[int, ...] = ()
    flags: tuple[Flag, ...] = ()
    notices: tuple[str, ...] = field(default=(), repr=False)


class AnswerStore(EntryStore[Written]):
    def __init__(self, store: RedisStore, *, ttl_s: int, clock: Callable[[], float] = time.time) -> None:
        super().__init__(store, "answer", Written, ttl_s=ttl_s, clock=clock)
