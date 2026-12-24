"""LLM request/result types, the ``LLM`` protocol, errors and the factory.

Use ``make_llm(settings, purpose="api")`` for user-facing calls (never cached to disk) and
``purpose="batch"`` for offline jobs such as eval drafting (cached on disk by prompt hash, resumable).
"""
from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from bharat_law.core.config import Settings


@dataclass(frozen=True)
class LLMRequest:
    system: str
    prompt: str
    model: str
    temperature: float = 0.1
    max_output_tokens: int = 2048
    response_json_schema: dict[str, Any] | None = None
    thinking_tokens: int | None = None  # a reasoning model may spend so many before it answers; 0: none; None: the model decides


@dataclass
class LLMResult:
    text: str
    model: str
    prompt_tokens: int
    output_tokens: int
    cached: bool
    latency_ms: int


class LLM(Protocol):
    async def generate(self, req: LLMRequest) -> LLMResult: ...

    def stream(self, req: LLMRequest) -> AsyncIterator[str]:
        """The text piece by piece. A stream that ends without an error is whole; any other ends in an ``LLMError``."""
        ...


class LLMError(Exception):
    """Base class for LLM failures."""


class LLMNotConfigured(LLMError):
    """The provider cannot be used: a required setting (such as the API key) is missing."""


class LLMUnavailable(LLMError):
    """The provider did not answer after retries (quota, overload or outage)."""


class LLMBusy(LLMUnavailable):
    """Our own limit of requests per minute: nothing was sent, and a user should not wait that long."""


class LLMIncomplete(LLMError):
    """The reply ended before it was finished, or was withheld by the provider. What came until then is not an answer."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"the reply is not whole ({reason})")
        self.reason = reason


class DailyBudgetExceeded(LLMUnavailable):
    """The requests of a day are used up: those of our own budget (UTC), or Gemini says so."""


def prompt_key(req: LLMRequest) -> str:
    """Stable cache key: sha256 of every request field."""
    values = dataclasses.asdict(req)
    if req.thinking_tokens is None:  # younger than the first cached replies
        del values["thinking_tokens"]
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()


class LazyLLM:
    """Makes the client at its first use, because the library is slow to import. One per process: the rate limiter in it has to see every call."""

    def __init__(self, make: Callable[[], LLM]) -> None:
        self._make = make
        self._llm: LLM | None = None
        self._making = asyncio.Lock()

    async def _made(self) -> LLM:
        async with self._making:
            if self._llm is None:
                self._llm = await asyncio.to_thread(self._make)
            return self._llm

    async def warm_up(self) -> None:
        """Before the first question: loading the library takes one to four seconds. A missing key is no reason not to start (``/health`` tells it)."""
        with suppress(LLMNotConfigured):
            await self._made()

    async def generate(self, req: LLMRequest) -> LLMResult:
        return await (await self._made()).generate(req)

    async def stream(self, req: LLMRequest) -> AsyncGenerator[str]:
        async with aclosing(closable((await self._made()).stream(req))) as pieces:
            async for piece in pieces:
                yield piece


def closable(pieces: AsyncIterator[str]) -> AsyncGenerator[str]:
    """Every stream here is a generator. Who stops reading has to close it, or the request goes on until the garbage collector comes."""
    assert isinstance(pieces, AsyncGenerator)
    return pieces


def make_llm(settings: Settings, *, purpose: Literal["api", "batch"]) -> LLM:
    from bharat_law.generation.gemini import GeminiLLM
    from bharat_law.generation.llm_cache import PromptCache
    from bharat_law.generation.rate_limit import RateLimiter
    from bharat_law.generation.stub import StubLLM

    if settings.flags.llm.provider == "stub":
        return StubLLM()
    if settings.gemini.api_key is None:
        raise LLMNotConfigured("set BL_GEMINI__API_KEY to use Gemini (or BL_FLAGS__LLM__PROVIDER=stub for a fake LLM)")
    if purpose == "batch":
        return GeminiLLM(settings.gemini, limiter=RateLimiter(rpm=settings.gemini.rpm, rpd=settings.gemini.rpd),
                         cache=PromptCache(settings.gemini.cache_path))
    limiter = RateLimiter(rpm=settings.gemini.rpm, rpd=settings.gemini.rpd, spread=False, max_wait_s=settings.gemini.api_wait_s)
    return GeminiLLM(settings.gemini, limiter=limiter, cache=None, attempts=settings.gemini.api_attempts)
