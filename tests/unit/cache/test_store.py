"""Redis may be missing at any time. A question must still be answered, and soon."""
from __future__ import annotations

import asyncio
import logging
import time

import pytest
from redis.exceptions import ResponseError

from bharat_law.cache.store import CacheUnavailable, keep, look
from bharat_law.core.metrics import REGISTRY
from tests.unit.cache.conftest import RedisServer


def counted(layer, result):
    return REGISTRY.get_sample_value("bl_cache_requests_total", {"layer": layer, "result": result}) or 0


async def test_values_come_back_and_expire(store, redis):
    assert await store.get("k") is None
    await store.set("k", b"v", ttl_s=60)
    assert await store.get("k") == b"v" and redis.ttl["k"] == 60


async def test_after_an_outage_redis_is_left_alone_for_a_while(store, redis, clock, caplog):
    redis.down = True
    with pytest.raises(CacheUnavailable):
        await store.get("secret-key")
    asked = redis.calls
    for _ in range(5):
        with pytest.raises(CacheUnavailable):
            await store.set("secret-key", b"secret value", ttl_s=60)
    assert redis.calls == asked  # nobody waits for a timeout again
    assert len(caplog.records) == 1 and "ConnectionError" in caplog.text and "secret" not in caplog.text
    redis.down, clock.now = False, clock.now + 10
    await store.set("k", b"v", ttl_s=60)
    assert await store.get("k") == b"v"


@pytest.mark.parametrize("settings", [{"save": "3600 1 300 100"}, {"appendonly": "yes"}, {"tells": False}])
async def test_a_redis_that_writes_to_disk_gets_nothing(connect, clock, caplog, settings):
    """Rule R5: nothing derived from a question may reach a disk. A Redis that does not say what it does is not trusted either."""
    server = await RedisServer(**settings).start()
    store = await connect(server, pause_s=10, clock=clock)
    for _ in range(3):
        with pytest.raises(CacheUnavailable, match="disk"):
            await store.set("k", b"v", ttl_s=60)
        clock.now += 10
    assert "SET" not in server.commands and "disk" in caplog.text
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1  # said once, not every ten seconds
    await server.stop()
    better = await RedisServer().start(server.port)
    await store.set("k", b"v", ttl_s=60)
    assert "SET" in better.commands


async def test_a_redis_in_the_place_of_another_is_checked_too(connect):
    """A restart takes a second. If nobody asks anything in that second, no error shows that another server answers now."""
    first = await RedisServer().start()
    store = await connect(first)
    await store.set("k", b"v", ttl_s=60)
    await first.stop()
    second = await RedisServer(save="3600 1").start(first.port)
    with pytest.raises(CacheUnavailable, match="disk"):
        await store.set("k", b"v", ttl_s=60)
    assert "SET" in first.commands and "SET" not in second.commands


async def test_a_restarted_redis_is_used_at_once(connect):
    first = await RedisServer().start()
    store = await connect(first)
    await asyncio.gather(*(store.set(f"k{n}", b"v", ttl_s=60) for n in range(5)))  # several connections
    await first.stop()
    second = await RedisServer().start(first.port)
    await store.set("k", b"v", ttl_s=60)
    assert "SET" in second.commands


async def test_a_silent_redis_costs_one_short_wait(connect):
    store, started = await connect(await RedisServer(silent=True).start(), timeout_s=.1), time.perf_counter()
    for _ in range(5):
        with pytest.raises(CacheUnavailable):
            await asyncio.wait_for(store.get("k"), 5)
    assert time.perf_counter() - started < 3


async def test_a_full_redis_is_seen_in_the_metric_and_in_the_log(store, redis, clock, caplog):
    """It still answers, so nothing is paused; but nothing new is stored either."""
    async def refuse(*_args, **_options):
        raise ResponseError("OOM command not allowed when used memory > 'maxmemory'.")
    redis.set, before = refuse, counted("retrieval", "not_stored")
    for _ in range(3):
        await keep("retrieval", store.set("k", b"v", ttl_s=60))
    assert counted("retrieval", "not_stored") == before + 3
    assert await store.get("k") is None  # lookups go on
    assert len(caplog.records) == 1 and "OOM" in caplog.text and "off" not in caplog.text
    clock.now += 60
    await keep("retrieval", store.set("k", b"v", ttl_s=60))
    assert len(caplog.records) == 2  # it is still so, or so again


async def test_a_bug_is_not_an_outage(store):
    async def broken(_client):
        raise ValueError("a bug")
    with pytest.raises(ValueError, match="a bug"):
        await store.call(broken)


async def test_every_lookup_is_counted_and_traced(store, redis, span_exporter):
    before = {r: counted("retrieval", r) for r in ("hit", "miss", "error")}
    assert await look("retrieval", store.get("k")) is None
    redis.data["k"] = b"v"
    assert await look("retrieval", store.get("k")) == b"v"
    redis.down = True
    assert await look("retrieval", store.get("k")) is None
    assert {r: counted("retrieval", r) - n for r, n in before.items()} == {"hit": 1, "miss": 1, "error": 1}
    spans = [s for s in span_exporter.get_finished_spans() if s.name == "cache.retrieval"]
    assert [s.attributes["result"] for s in spans] == ["miss", "hit", "error"]
