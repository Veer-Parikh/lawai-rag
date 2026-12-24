import asyncio
import time
from datetime import date

import pytest

from bharat_law.core.config import Settings
from bharat_law.core.metrics import REGISTRY
from bharat_law.generation.gemini import GeminiLLM
from bharat_law.generation.llm import (
    DailyBudgetExceeded,
    LazyLLM,
    LLMBusy,
    LLMIncomplete,
    LLMNotConfigured,
    LLMRequest,
    LLMUnavailable,
    make_llm,
    prompt_key,
)
from bharat_law.generation.llm_cache import PromptCache
from bharat_law.generation.rate_limit import RateLimiter
from bharat_law.generation.stub import StubLLM

REQ = LLMRequest(system="sys", prompt="What replaced IPC 302?", model="gemini-2.5-flash")

class Quota(Exception):
    def __init__(self, code): self.code = code

def reply(text, finish="STOP", *, block=None, thinking=None):
    """One response or chunk, as the SDK builds it."""
    from google.genai import types

    parts = [types.Part(text=text)] if text else []
    return types.GenerateContentResponse(
        candidates=[] if block else [types.Candidate(content=types.Content(parts=parts), finish_reason=finish)],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block) if block else None,
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=5, candidates_token_count=2, thoughts_token_count=thinking))

def chunks(*texts, finish="STOP", **last):
    """A stream: only the last chunk says why it ends."""
    return [reply(text, finish if i == len(texts) - 1 else None, **(last if i == len(texts) - 1 else {})) for i, text in enumerate(texts)]

class FakeGenAI:
    """Mimics client.aio.models.generate_content; `script` items are reply strings, responses or exceptions."""
    def __init__(self, script): self.script, self.calls = list(script), 0
    @property
    def aio(self): return self
    @property
    def models(self): return self
    async def generate_content(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception): raise item
        return reply(item) if isinstance(item, str) else item

def _llm(script, tmp_path=None, sleeps=None):
    async def fake_sleep(s): (sleeps if sleeps is not None else []).append(s)
    return GeminiLLM(Settings().gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000),
                     cache=PromptCache(tmp_path / "c.sqlite3") if tmp_path else None,
                     client=FakeGenAI(script), sleep=fake_sleep)

async def test_cache_hit_skips_model_call(tmp_path):
    llm = _llm(["one"], tmp_path)
    r1, r2 = await llm.generate(REQ), await llm.generate(REQ)
    assert r1.text == r2.text == "one" and r2.cached is True and llm._client.calls == 1

async def test_retries_on_429_then_succeeds():
    sleeps = []
    llm = _llm([Quota(429), Quota(429), "ok"], sleeps=sleeps)
    assert (await llm.generate(REQ)).text == "ok" and sleeps == [2, 4]

async def test_gives_up_after_five_attempts():
    llm = _llm([Quota(429)] * 5)
    with pytest.raises(LLMUnavailable):
        await llm.generate(REQ)
    assert llm._client.calls == 5

async def test_rate_limiter_spaces_requests():
    now, slept = [0.0], []
    async def sleep(s): slept.append(s); now[0] += s
    limiter = RateLimiter(rpm=60, rpd=100, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        await limiter.acquire()
    assert sum(slept) == pytest.approx(2.0)

async def test_daily_budget_is_enforced():
    limiter = RateLimiter(rpm=10_000, rpd=2, today=lambda: date(2026, 12, 21))
    await limiter.acquire(); await limiter.acquire()
    with pytest.raises(DailyBudgetExceeded):
        await limiter.acquire()

async def test_stub_streams_tokens_after_ttft():
    t0 = time.perf_counter()
    tokens = [t async for t in StubLLM(reply="a b c", ttft_ms=50, token_ms=1).stream(REQ)]
    assert "".join(tokens).split() == ["a", "b", "c"] and time.perf_counter() - t0 >= 0.045

def test_api_llm_never_writes_prompt_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BL_GEMINI__API_KEY", "k")
    assert make_llm(Settings(), purpose="api")._cache is None
    assert make_llm(Settings(), purpose="batch")._cache is not None

def test_missing_key_raises_clear_error(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BL_GEMINI__API_KEY", raising=False)
    with pytest.raises(LLMNotConfigured, match="BL_GEMINI__API_KEY"):
        make_llm(Settings(), purpose="api")


class FakeStreamGenAI:
    """Mimics client.aio.models.generate_content_stream: an awaitable that returns an async iterator."""

    def __init__(self, pieces):
        self.pieces = pieces

    @property
    def aio(self):
        return self

    @property
    def models(self):
        return self

    async def generate_content_stream(self, **kwargs):
        async def stream():
            for piece in self.pieces:
                if isinstance(piece, BaseException):
                    raise piece
                yield piece

        return stream()


async def test_gemini_stream_yields_text_chunks_and_skips_empty(span_exporter):
    llm = GeminiLLM(Settings().gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000), cache=None,
                    client=FakeStreamGenAI(chunks("Sec", "", "tion 103")))
    assert [t async for t in llm.stream(REQ)] == ["Sec", "tion 103"]
    assert span_exporter.get_finished_spans()[-1].name == "llm.stream"


class LazyStreamGenAI:
    """Like google-genai: awaiting generate_content_stream sends nothing; the request (and any 429)
    happens on the first iteration. `script` holds one entry per call: an exception or a list of pieces."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0

    @property
    def aio(self):
        return self

    @property
    def models(self):
        return self

    async def generate_content_stream(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)

        async def stream():
            if isinstance(item, BaseException):
                raise item
            for piece in item:
                if isinstance(piece, BaseException):
                    raise piece
                yield piece

        return stream()


def _stream_llm(script, sleeps):
    async def fake_sleep(s):
        sleeps.append(s)

    return GeminiLLM(Settings(_env_file=None).gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000), cache=None,
                     client=LazyStreamGenAI(script), sleep=fake_sleep)


async def test_stream_retries_429_raised_on_first_iteration():
    sleeps = []
    llm = _stream_llm([Quota(429), Quota(429), chunks("Sec", "tion 103")], sleeps)
    assert [t async for t in llm.stream(REQ)] == ["Sec", "tion 103"]
    assert sleeps == [2, 4] and llm._client.calls == 3


async def test_stream_gives_up_after_five_attempts_with_llm_unavailable():
    llm = _stream_llm([Quota(429)] * 5, [])
    with pytest.raises(LLMUnavailable):
        _ = [t async for t in llm.stream(REQ)]
    assert llm._client.calls == 5


async def test_timeouts_are_retried_like_quota_errors():
    import httpx

    sleeps = []
    llm = _llm([httpx.ReadTimeout("slow"), httpx.ReadTimeout("slow"), "ok"], sleeps=sleeps)
    assert (await llm.generate(REQ)).text == "ok" and sleeps == [2, 4]


def test_client_is_built_with_a_request_timeout(monkeypatch):
    captured = {}

    class FakeClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("google.genai.Client", FakeClient)
    settings = Settings(_env_file=None, gemini={"api_key": "k", "timeout_s": 30})
    GeminiLLM(settings.gemini, limiter=RateLimiter(rpm=10, rpd=10), cache=None)
    assert captured["http_options"].timeout == 30_000


# -- an answer that is not whole must not look like one ------------------------------------------------------------------------


async def _read(llm, req=REQ):
    """The text that came, and what ended the stream."""
    got = []
    try:
        async for piece in llm.stream(req):
            got.append(piece)
    except Exception as exc:  # noqa: BLE001
        return "".join(got), exc
    return "".join(got), None


@pytest.mark.parametrize(("pieces", "text", "reason"), [
    (chunks("Section 103", finish="MAX_TOKENS"), "Section 103", "MAX_TOKENS"),
    (chunks("Section 103", " says", finish="SAFETY"), "Section 103 says", "SAFETY"),
    (chunks("Section 103", finish="RECITATION"), "Section 103", "RECITATION"),
    (chunks("Section 103", finish=None), "Section 103", "no finish reason"),  # the connection ended without a word
    ([reply("", block="PROHIBITED_CONTENT")], "", "PROHIBITED_CONTENT"),
    ([], "", "no finish reason"),
    (chunks("", finish="STOP"), "", "no text"),
])
async def test_a_stream_that_is_not_whole_says_so(pieces, text, reason):
    got, error = await _read(_stream_llm([pieces], []))
    assert got == text and isinstance(error, LLMIncomplete) and error.reason == reason


async def test_a_whole_stream_ends_quietly():
    assert await _read(_stream_llm([chunks("Section", " 103")], [])) == ("Section 103", None)


async def test_a_dropped_connection_in_the_middle_is_an_outage():
    import httpx

    got, error = await _read(_stream_llm([[*chunks("Section 103", finish=None), httpx.RemoteProtocolError("peer closed connection")]], []))
    assert got == "Section 103" and isinstance(error, LLMUnavailable) and "RemoteProtocolError" in str(error)


async def test_a_dropped_connection_before_the_first_word_is_tried_again():
    import httpx

    sleeps = []
    assert await _read(_stream_llm([httpx.RemoteProtocolError("closed"), chunks("ok")], sleeps)) == ("ok", None) and sleeps == [2]


@pytest.mark.parametrize("finish", ["MAX_TOKENS", "SAFETY"])
async def test_a_reply_that_is_not_whole_is_not_kept_for_a_batch(tmp_path, finish):
    llm = _llm([reply("Section", finish), "whole"], tmp_path)
    with pytest.raises(LLMIncomplete):
        await llm.generate(REQ)
    assert (await llm.generate(REQ)).text == "whole"


async def test_closing_a_stream_closes_the_request():
    closed = []

    class Client(FakeStreamGenAI):
        async def generate_content_stream(self, **kwargs):
            async def stream():
                try:
                    for piece in self.pieces:
                        yield piece
                finally:
                    closed.append(True)
            return stream()

    llm = GeminiLLM(Settings(_env_file=None).gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000), cache=None, client=Client(chunks("a", "b", "c")))
    stream = llm.stream(REQ)
    assert await anext(stream) == "a" and not closed
    await stream.aclose()
    assert closed


# -- tokens, thinking and attempts -----------------------------------------------------------------------------------------------


def _tokens():
    return {kind: REGISTRY.get_sample_value("bl_llm_tokens_total", {"kind": kind}) or 0 for kind in ("input", "output", "thinking")}


async def test_tokens_are_counted(span_exporter):
    before = _tokens()
    await _read(_stream_llm([chunks("Section", " 103", thinking=40)], []))
    await _llm(["ok"]).generate(REQ)
    after = _tokens()
    assert {k: after[k] - before[k] for k in after} == {"input": 10, "output": 4, "thinking": 40}
    attributes = next(s.attributes for s in span_exporter.get_finished_spans() if s.name == "llm.stream")
    assert attributes["output_tokens"] == 2 and attributes["thinking_tokens"] == 40 and attributes["first_token_s"] >= 0


def test_the_thinking_budget_reaches_gemini():
    import dataclasses

    assert GeminiLLM._config(REQ).thinking_config is None
    assert GeminiLLM._config(dataclasses.replace(REQ, thinking_tokens=0)).thinking_config.thinking_budget == 0


def test_a_request_without_a_thinking_budget_keeps_its_old_cache_key():
    import dataclasses

    assert prompt_key(REQ) == "8db92e98d9fafb33368f2c861c9881906f3d135de21d62eeeab902257d549f67"
    assert prompt_key(dataclasses.replace(REQ, thinking_tokens=0)) != prompt_key(REQ)


async def test_a_waiting_user_gets_fewer_attempts(monkeypatch):
    monkeypatch.setenv("BL_GEMINI__API_KEY", "k")
    settings = Settings(_env_file=None)
    assert make_llm(settings, purpose="api")._attempts == settings.gemini.api_attempts == 2
    assert make_llm(settings, purpose="batch")._attempts == 5


async def test_questions_of_users_are_not_spaced_out():
    """Ten questions a minute are allowed. Two in one second are fine, as long as an eleventh waits."""
    now, slept = [0.0], []
    async def sleep(s): slept.append(s); now[0] += s
    limiter = RateLimiter(rpm=10, rpd=100, spread=False, clock=lambda: now[0], sleep=sleep)
    for _ in range(10):
        await limiter.acquire()
    now[0] = 20.0
    assert not slept
    await limiter.acquire()
    assert slept == [40.0] and now[0] == 60.0


# -- one client for the whole process --------------------------------------------------------------------------------------------


async def test_a_lazy_llm_makes_one_client_at_its_first_use():


    made = []

    def make():
        made.append(True)
        return StubLLM("a b", ttft_ms=0, token_ms=0)

    llm = LazyLLM(make)
    assert not made
    texts = await asyncio.gather(*(_read(llm) for _ in range(10)), llm.generate(REQ))
    assert len(made) == 1 and texts[0] == ("a b", None) and texts[-1].text == "a b"


async def test_a_lazy_llm_says_that_the_key_is_missing():
    def make():
        raise LLMNotConfigured("set BL_GEMINI__API_KEY")

    llm = LazyLLM(make)
    with pytest.raises(LLMNotConfigured):
        await llm.generate(REQ)
    assert isinstance((await _read(llm))[1], LLMNotConfigured)


async def test_closing_a_lazy_stream_closes_the_one_inside():
    closed = []

    class Inner(StubLLM):
        async def stream(self, req):
            try:
                yield "a"
                yield "b"
            finally:
                closed.append(True)

    stream = LazyLLM(Inner).stream(REQ)
    assert await anext(stream) == "a"
    await stream.aclose()
    assert closed


async def test_a_user_does_not_wait_a_minute_for_a_free_place():
    now = [0.0]
    limiter = RateLimiter(rpm=2, rpd=100, spread=False, max_wait_s=5, clock=lambda: now[0])
    await limiter.acquire()
    await limiter.acquire()
    now[0] = 50.0
    with pytest.raises(LLMBusy):
        await limiter.acquire()
    now[0] = 61.0
    await limiter.acquire()
    assert limiter._count == 3  # what was not sent costs nothing
    assert make_llm(Settings(_env_file=None, gemini={"api_key": "k"}), purpose="api")._limiter._max_wait_s == 5


async def test_the_client_can_be_made_before_the_first_question():
    made = []

    def make():
        made.append(StubLLM())
        return made[-1]
    llm = LazyLLM(make)
    await asyncio.gather(llm.warm_up(), llm.generate(REQ))
    assert len(made) == 1


async def test_without_a_key_the_start_goes_on_and_the_question_fails():
    def make():
        raise LLMNotConfigured("no key")
    llm = LazyLLM(make)
    await llm.warm_up()
    with pytest.raises(LLMNotConfigured):
        await llm.generate(REQ)
