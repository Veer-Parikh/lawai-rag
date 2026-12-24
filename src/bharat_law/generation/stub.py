"""A fake LLM with realistic timing, for load tests and offline development (no API calls)."""
from __future__ import annotations

import asyncio
import re
import time
from collections.abc import AsyncGenerator

from bharat_law.generation.llm import LLMRequest, LLMResult


class StubLLM:
    def __init__(self, reply: str = "Stub answer.", ttft_ms: int = 300, token_ms: int = 15) -> None:
        self._reply = reply
        self._ttft_ms = ttft_ms
        self._token_ms = token_ms
        self._tokens = re.findall(r"\S+\s*", reply)

    async def generate(self, req: LLMRequest) -> LLMResult:
        started = time.perf_counter()
        await asyncio.sleep((self._ttft_ms + self._token_ms * len(self._tokens)) / 1000)
        return LLMResult(
            text=self._reply,
            model="stub",
            prompt_tokens=len(req.prompt.split()),
            output_tokens=len(self._tokens),
            cached=False,
            latency_ms=int((time.perf_counter() - started) * 1000),
        )

    async def stream(self, req: LLMRequest) -> AsyncGenerator[str]:
        await asyncio.sleep(self._ttft_ms / 1000)
        for index, token in enumerate(self._tokens):
            if index:
                await asyncio.sleep(self._token_ms / 1000)
            yield token
