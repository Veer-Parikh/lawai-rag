import time
from datetime import date

import pytest

from bharat_law.core.config import Settings
from bharat_law.generation.gemini import GeminiLLM
from bharat_law.generation.llm import (
    DailyBudgetExceeded,
    LLMNotConfigured,
    LLMRequest,
    LLMUnavailable,
    make_llm,
)
from bharat_law.generation.llm_cache import PromptCache
from bharat_law.generation.rate_limit import RateLimiter
from bharat_law.generation.stub import StubLLM

REQ = LLMRequest(system="sys", prompt="What replaced IPC 302?", model="gemini-2.5-flash")

class Quota(Exception):
    def __init__(self, code): self.code = code

class FakeGenAI:
    """Mimics client.aio.models.generate_content; `script` items are reply strings or exceptions."""
    def __init__(self, script): self.script, self.calls = list(script), 0
    @property
    def aio(self): return self
    @property
    def models(self): return self
    async def generate_content(self, **kwargs):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception): raise item
        return type("R", (), {"text": item, "usage_metadata": type("U", (), {
            "prompt_token_count": 5, "candidates_token_count": 2})()})()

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
        async def chunks():
            for piece in self.pieces:
                yield type("C", (), {"text": piece})()

        return chunks()


async def test_gemini_stream_yields_text_chunks_and_skips_empty(span_exporter):
    llm = GeminiLLM(Settings().gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000), cache=None,
                    client=FakeStreamGenAI(["Sec", "", "tion 103"]))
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

        async def chunks():
            if isinstance(item, BaseException):
                raise item
            for piece in item:
                yield type("C", (), {"text": piece})()

        return chunks()


def _stream_llm(script, sleeps):
    async def fake_sleep(s):
        sleeps.append(s)

    return GeminiLLM(Settings(_env_file=None).gemini, limiter=RateLimiter(rpm=10_000, rpd=10_000), cache=None,
                     client=LazyStreamGenAI(script), sleep=fake_sleep)


async def test_stream_retries_429_raised_on_first_iteration():
    sleeps = []
    llm = _stream_llm([Quota(429), Quota(429), ["Sec", "tion 103"]], sleeps)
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
