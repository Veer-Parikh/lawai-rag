"""Redis may be missing at any time. A question must still be answered, and soon."""
from __future__ import annotations

import logging

import pytest
from redis.exceptions import ResponseError

from bharat_law.cache.store import CacheUnavailable, look
from bharat_law.core.metrics import REGISTRY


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


@pytest.mark.parametrize("config", [{"save": "3600 1 300 100", "appendonly": "no"}, {"save": "", "appendonly": "yes"}])
async def test_a_redis_that_writes_to_disk_is_not_used(store, redis, clock, caplog, config):
    """Rule R5: nothing derived from a question may reach a disk."""
    redis.config = config
    for _ in range(3):
        with pytest.raises(CacheUnavailable):
            await store.set("k", b"v", ttl_s=60)
        clock.now += 10
    assert redis.data == {} and "disk" in caplog.text
    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 1  # said once, not every ten seconds
    redis.config = {"save": "", "appendonly": "no"}
    await store.set("k", b"v", ttl_s=60)
    assert redis.data


async def test_a_redis_that_will_not_say_is_not_used_either(store, redis):
    async def refuse(*_names):
        raise ResponseError("unknown command 'CONFIG'")
    redis.config_get = refuse
    with pytest.raises(CacheUnavailable):
        await store.set("k", b"v", ttl_s=60)
    assert redis.data == {}


async def test_after_an_outage_the_settings_are_checked_again(store, redis, clock):
    await store.set("k", b"v", ttl_s=60)
    redis.down = True
    with pytest.raises(CacheUnavailable):
        await store.get("k")
    redis.down, redis.config, clock.now = False, {"save": "60 1", "appendonly": "no"}, clock.now + 10  # another server answers now
    with pytest.raises(CacheUnavailable):
        await store.get("k")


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
