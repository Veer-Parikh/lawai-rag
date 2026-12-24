"""Gemini client (google-genai) made safe for the free tier.

Every request waits for the rate limiter; 429/500/503 answers, timeouts and dropped connections are retried
with exponential backoff (2, 4, 8, 16 s; five attempts, or two while a user waits) and then surface as ``LLMUnavailable``.
Every request has a timeout (``BL_GEMINI__TIMEOUT_S``). A stream is retried until its first chunk arrives,
because google-genai sends the request on the first iteration, not when the stream is created. A reply counts only if Gemini
says that it is finished: at a token limit or a safety filter it just stops, and half an answer would look like a whole one
(``LLMIncomplete``). Batch callers may pass a
``PromptCache`` so a re-run never pays for the same prompt twice; streams are never cached.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import replace
from typing import Any, TypeVar

from opentelemetry import trace

from bharat_law.core.config import GeminiSettings
from bharat_law.core.metrics import LLM_TOKENS, STAGE_ERRORS, STAGE_SECONDS
from bharat_law.core.tracing import record_error, stage
from bharat_law.generation.llm import (
    LLMIncomplete,
    LLMNotConfigured,
    LLMRequest,
    LLMResult,
    LLMUnavailable,
    prompt_key,
)
from bharat_law.generation.llm_cache import PromptCache
from bharat_law.generation.rate_limit import RateLimiter

T = TypeVar("T")

_RETRYABLE = frozenset({429, 500, 503})
_BACKOFF_S = (2, 4, 8, 16)
_MAX_ATTEMPTS = len(_BACKOFF_S) + 1
_TOKENS = {"input": "prompt_token_count", "output": "candidates_token_count", "thinking": "thoughts_token_count"}


def _transient_errors() -> tuple[type[BaseException], ...]:
    """Timeouts and connection drops from whichever HTTP stack google-genai uses (httpx or httpx2)."""
    found: list[type[BaseException]] = [TimeoutError]
    for module_name in ("httpx", "httpx2"):
        try:
            module = __import__(module_name)
        except ImportError:
            continue
        found += [getattr(module, name) for name in ("TimeoutException", "NetworkError", "RemoteProtocolError") if hasattr(module, name)]
    return tuple(found)


_TRANSIENT = _transient_errors()


def _describe(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    return str(code) if code in _RETRYABLE else type(exc).__name__


def _check_whole(last: Any, *, text: bool) -> None:
    """Gemini names a reason at the end of every reply. Only ``STOP`` means that the model was done."""
    feedback = getattr(last, "prompt_feedback", None)
    if feedback is not None and feedback.block_reason:
        raise LLMIncomplete(feedback.block_reason.name)
    reason = last.candidates[0].finish_reason if last is not None and last.candidates else None
    if reason is None or reason.name != "STOP":
        raise LLMIncomplete(reason.name if reason else "no finish reason")
    if not text:
        raise LLMIncomplete("no text")


def _count_tokens(span: trace.Span, usage: Any) -> dict[str, int]:
    counts = {kind: getattr(usage, name, None) or 0 for kind, name in _TOKENS.items()}
    for kind, count in counts.items():
        span.set_attribute(f"{kind}_tokens", count)
        LLM_TOKENS.labels(kind=kind).inc(count)
    return counts


class GeminiLLM:
    def __init__(
        self,
        settings: GeminiSettings,
        *,
        limiter: RateLimiter,
        cache: PromptCache | None,
        attempts: int = _MAX_ATTEMPTS,
        client: Any | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if client is None:
            if settings.api_key is None:
                raise LLMNotConfigured("set BL_GEMINI__API_KEY to use Gemini")
            from google import genai
            from google.genai import types

            client = genai.Client(
                api_key=settings.api_key.get_secret_value(),
                http_options=types.HttpOptions(timeout=int(settings.timeout_s * 1000)),
            )
        self._client = client
        self._limiter = limiter
        self._cache = cache
        self._attempts = attempts
        self._sleep = sleep

    @staticmethod
    def _config(req: LLMRequest) -> Any:
        from google.genai import types

        schema = req.response_json_schema
        return types.GenerateContentConfig(
            system_instruction=req.system,
            temperature=req.temperature,
            max_output_tokens=req.max_output_tokens,
            response_mime_type="application/json" if schema else None,
            response_json_schema=schema,
            thinking_config=None if req.thinking_tokens is None else types.ThinkingConfig(thinking_budget=req.thinking_tokens),
        )

    async def _with_retries(self, call: Callable[[], Awaitable[T]]) -> T:
        for attempt in range(self._attempts):
            await self._limiter.acquire()
            try:
                return await call()
            except Exception as exc:
                if getattr(exc, "code", None) not in _RETRYABLE and not isinstance(exc, _TRANSIENT):
                    raise
                if attempt == self._attempts - 1:
                    raise LLMUnavailable(
                        f"Gemini still failing ({_describe(exc)}) after {self._attempts} attempts"
                    ) from exc
                await self._sleep(_BACKOFF_S[attempt])
        raise AssertionError("unreachable")

    async def generate(self, req: LLMRequest) -> LLMResult:
        key = prompt_key(req)
        if self._cache is not None and (hit := self._cache.get(key)) is not None:
            return replace(hit, cached=True)
        with stage("llm.generate", model=req.model) as span:
            started = time.perf_counter()
            response = await self._with_retries(
                lambda: self._client.aio.models.generate_content(
                    model=req.model, contents=req.prompt, config=self._config(req)
                )
            )
            tokens = _count_tokens(span, response.usage_metadata)
            _check_whole(response, text=bool(response.text))
            result = LLMResult(
                text=response.text or "",
                model=req.model,
                prompt_tokens=tokens["input"],
                output_tokens=tokens["output"],
                cached=False,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        if self._cache is not None:
            self._cache.put(key, result)
        return result

    async def stream(self, req: LLMRequest) -> AsyncGenerator[str]:
        # A generator cannot safely hold a "current" span across yields, so this span is timed by hand
        # (same span name and histogram as stage()) without being attached to the caller's context.
        span = trace.get_tracer("bharat_law").start_span("llm.stream", attributes={"model": req.model})
        started = time.perf_counter()
        last, usage, text = None, None, False
        try:

            async def open_stream() -> tuple[Any, Any]:
                # The SDK sends the request on the first iteration, so a 429 only shows up here.
                chunks = await self._client.aio.models.generate_content_stream(
                    model=req.model, contents=req.prompt, config=self._config(req)
                )
                iterator = aiter(chunks)
                try:
                    first = await anext(iterator)
                except StopAsyncIteration:
                    first = None
                return iterator, first

            iterator, first = await self._with_retries(open_stream)
            async with aclosing(iterator):
                chunk = first
                while chunk is not None:
                    last, usage = chunk, chunk.usage_metadata or usage
                    if chunk.text:
                        if not text:
                            span.set_attribute("first_token_s", round(time.perf_counter() - started, 3))
                        text = True
                        yield chunk.text
                    chunk = await anext(iterator, None)
            _check_whole(last, text=text)
        except GeneratorExit:
            raise
        except _TRANSIENT as exc:  # after the first chunk: what the user has read cannot be taken back, so nothing is tried again
            record_error(span, exc)
            STAGE_ERRORS.labels(stage="llm.stream").inc()
            raise LLMUnavailable(f"Gemini stopped in the middle ({_describe(exc)})") from exc
        except BaseException as exc:
            record_error(span, exc)
            STAGE_ERRORS.labels(stage="llm.stream").inc()
            raise
        finally:
            _count_tokens(span, usage)
            STAGE_SECONDS.labels(stage="llm.stream").observe(time.perf_counter() - started)
            span.end()
