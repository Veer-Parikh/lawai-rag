"""The real client library against a small server that speaks like Gemini: what an outage looks like, and whether a request really ends.

A fake client hides both: the library has several generators inside each other, and errors of its own.
"""
from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager

import pytest

from bharat_law.core.config import Settings
from bharat_law.generation.gemini import GeminiLLM
from bharat_law.generation.llm import (
    DailyBudgetExceeded,
    LLMError,
    LLMIncomplete,
    LLMNotConfigured,
    LLMRequest,
    LLMUnavailable,
)
from bharat_law.generation.rate_limit import RateLimiter

REQ = LLMRequest(system="s", prompt="p", model="gemini-2.5-flash", max_output_tokens=100, thinking_tokens=0)
DROP = object()
PER_DAY = {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}
PER_MINUTE = {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]}
BAD_KEY = {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID", "domain": "googleapis.com"}


def piece(text: str, finish: str | None = None) -> str:
    candidate = {"index": 0, "content": {"role": "model", "parts": [{"text": text}]}} | ({"finishReason": finish} if finish else {})
    return json.dumps({"candidates": [candidate]})


def error(code: int, status: str, *details, message: str = "secret words of the question") -> dict:
    return {"error": {"code": code, "message": message, "status": status, "details": list(details)}}


class Gemini:
    """``plan``: for each request an error (a dict) or a list of pieces, pauses in seconds, and DROP."""

    def __init__(self, plan) -> None:
        self.plan, self.requests, self.sent, self.hung_up = plan, 0, 0, asyncio.Event()

    async def talk(self, reader, writer):
        try:
            while True:
                head = (await reader.readuntil(b"\r\n\r\n")).lower()
                await reader.readexactly(next((int(line.split(b":")[1]) for line in head.split(b"\r\n") if line.startswith(b"content-length")), 0))
                step = self.plan[min(self.requests, len(self.plan) - 1)]
                self.requests += 1
                if isinstance(step, dict):
                    body = json.dumps(step).encode()
                    writer.write(f"HTTP/1.1 {step['error']['code']} X\r\ncontent-type: application/json\r\ncontent-length: {len(body)}\r\n\r\n".encode() + body)
                    continue
                writer.write(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n")
                for item in step:
                    if item is DROP:
                        return
                    if isinstance(item, float):
                        try:
                            if await asyncio.wait_for(reader.read(1), item) == b"":
                                return
                        except TimeoutError:
                            continue
                    data = f"data: {item}\r\n\r\n".encode()
                    writer.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    await writer.drain()
                    self.sent += 1
                writer.write(b"0\r\n\r\n")
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self.hung_up.set()
            writer.close()


@asynccontextmanager
async def gemini(*plan):
    from google import genai
    from google.genai import types

    async def no_sleep(_):
        return None

    fake = Gemini(plan)
    server = await asyncio.start_server(fake.talk, "127.0.0.1", 0)
    options = types.HttpOptions(timeout=10_000, client_args={"verify": False}, async_client_args={"verify": False},  # loading certificates takes a second
                                base_url=f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}")
    yield GeminiLLM(Settings(_env_file=None).gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000), cache=None, attempts=2,
                    client=genai.Client(api_key="k", http_options=options), sleep=no_sleep), fake
    server.close()


async def read(llm) -> tuple[str, LLMError | None]:
    got = ""
    try:
        async for text in llm.stream(REQ):
            got += text
    except LLMError as exc:
        return got, exc
    return got, None


async def test_a_whole_reply():
    async with gemini([piece("Section "), piece("103", "STOP")]) as (llm, fake):
        assert await read(llm) == ("Section 103", None) and fake.requests == 1


@pytest.mark.parametrize(("failure", "kind", "requests"), [
    (error(429, "RESOURCE_EXHAUSTED", PER_MINUTE), LLMUnavailable, 2), (error(503, "UNAVAILABLE"), LLMUnavailable, 2), (error(504, "DEADLINE_EXCEEDED"), LLMUnavailable, 2),
    (error(502, "BAD_GATEWAY"), LLMUnavailable, 2), (error(500, "INTERNAL"), LLMUnavailable, 2),
    (error(429, "RESOURCE_EXHAUSTED", PER_DAY), DailyBudgetExceeded, 1),  # tomorrow, not in two seconds
    (error(400, "INVALID_ARGUMENT", BAD_KEY), LLMNotConfigured, 1), (error(401, "UNAUTHENTICATED"), LLMNotConfigured, 1), (error(403, "PERMISSION_DENIED"), LLMNotConfigured, 1),
    (error(404, "NOT_FOUND"), LLMNotConfigured, 1),  # there is no such model
])
async def test_an_error_of_gemini_has_its_own_name(failure, kind, requests):
    async with gemini(failure) as (llm, fake):
        _, exc = await read(llm)
        assert type(exc) is kind and fake.requests == requests and "secret" not in str(exc)
        with pytest.raises(kind) as raised:
            await llm.generate(REQ)
        assert "secret" not in str(raised.value)


async def test_a_request_that_we_built_wrongly_is_our_own_fault():
    async with gemini(error(400, "INVALID_ARGUMENT")) as (llm, fake):
        with pytest.raises(Exception, match="400") as raised:
            await llm.generate(REQ)
        assert not isinstance(raised.value, LLMError) and fake.requests == 1


@pytest.mark.parametrize("last", [json.dumps(error(503, "UNAVAILABLE")), json.dumps(error(429, "RESOURCE_EXHAUSTED", PER_MINUTE)), DROP])
async def test_an_outage_in_the_middle_is_not_tried_again(last):
    async with gemini([piece("Section "), last]) as (llm, fake):
        got, exc = await read(llm)
        assert got == "Section " and type(exc) in (LLMUnavailable, LLMIncomplete) and fake.requests == 1 and "secret" not in str(exc)


async def test_half_a_character_does_not_reach_the_user():
    async with gemini([r'{"candidates":[{"index":0,"content":{"role":"model","parts":[{"text":"a\ud83d"}]},"finishReason":"STOP"}]}']) as (llm, _):
        assert await read(llm) == ("a?", None)


@pytest.mark.parametrize("ready", [0, 5])
async def test_who_stops_reading_ends_the_request(ready):
    """``aclose`` alone ends only the outer generator of the library, and Gemini writes on until the garbage collector comes."""
    pieces = [piece(f"{n} ") for n in range(ready + 1)] + [x for n in range(100) for x in (0.05, piece(f"{n} "))]
    async with gemini(pieces) as (llm, fake):
        stream = llm.stream(REQ)
        await anext(stream)
        await asyncio.sleep(0.02)
        started = time.perf_counter()
        await stream.aclose()
        await asyncio.wait_for(fake.hung_up.wait(), 2)
        assert time.perf_counter() - started < 1 and fake.sent < ready + 10
