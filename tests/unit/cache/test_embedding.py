"""The vectors of questions: from memory, from Redis, or from the model."""
from __future__ import annotations

import numpy as np
import pytest

from bharat_law.cache.embedding import VectorCache
from bharat_law.core.config import Settings
from bharat_law.core.metrics import CACHE_REQUESTS


def settings(**changes):
    return Settings(_env_file=None, **changes)


class Model:
    """Each text gets another vector every time, so a test sees which one it got."""

    def __init__(self):
        self.asked: list[list[str]] = []
        self.runs = 0

    async def __call__(self, texts):
        self.asked.append(list(texts))
        return [self._vector() for _ in texts]

    def _vector(self):
        self.runs += 1
        vector = np.arange(384, dtype=np.float32) + self.runs
        return vector / np.linalg.norm(vector)


@pytest.fixture
def model():
    return Model()


async def one(cache, text, model):
    return (await cache.get([text], model))[0]


async def test_a_vector_is_computed_once(store, model):
    cache = VectorCache(store, settings())
    first = await one(cache, "murder", model)
    assert np.array_equal(await one(cache, "murder", model), first) and model.runs == 1
    await one(cache, "theft", model)
    assert model.runs == 2


async def test_a_new_process_finds_it_in_redis(store, redis, model):
    first = await one(VectorCache(store, settings()), "murder", model)
    again = await one(VectorCache(store, settings()), "murder", model)
    assert np.array_equal(again, first) and again.dtype == np.float32 and model.runs == 1
    assert list(redis.ttl.values()) == [604_800] and "murder" not in str(redis.data)


async def test_many_texts_cost_one_lookup_and_one_write(store, redis, model):
    """The first question that no rule can sort needs the vectors of 58 examples. One after the other they waited for Redis 116 times. All at the same moment
    they took all of its connections, and while the model was loaded, their lookups ran into the timeout, which switched the cache off."""
    texts = [f"example {n}" for n in range(58)]
    first = await VectorCache(store, settings()).get(texts, model)
    assert redis.calls == 2 and model.asked == [texts]
    again = await VectorCache(store, settings()).get(texts, model)
    assert redis.calls == 3 and model.runs == 58
    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
    assert set(redis.ttl.values()) == {604_800} and len(redis.data) == 58


async def test_only_what_is_unknown_is_computed_and_each_text_once(store, redis, model):
    known = await one(VectorCache(store, settings()), "murder", model)
    cache = VectorCache(store, settings())
    theft, murder, again, hurt = await cache.get(["theft", "murder", "theft", "hurt"], model)
    assert model.asked == [["murder"], ["theft", "hurt"]]
    assert np.array_equal(murder, known) and np.array_equal(theft, again) and not np.array_equal(theft, hurt)
    calls = redis.calls
    assert np.array_equal((await cache.get(["hurt", "theft"], model))[1], theft) and redis.calls == calls  # in memory: Redis is not asked


async def test_each_text_counts_in_the_metric(store, redis, model):
    def counted():
        return {result: CACHE_REQUESTS.labels(layer="embedding", result=result)._value.get() for result in ("hit", "miss", "error", "not_stored")}

    async def change(texts):
        before = counted()
        await VectorCache(store, settings()).get(texts, model)
        return {name: value - before[name] for name, value in counted().items() if value != before[name]}

    assert await change(["murder", "theft"]) == {"miss": 2}
    assert await change(["murder", "theft", "hurt"]) == {"hit": 2, "miss": 1}
    redis.down = True
    assert await change(["murder", "theft"]) == {"error": 2, "not_stored": 2}


async def test_without_redis_the_memory_still_works(store, redis, model):
    redis.down = True
    for cache in (VectorCache(store, settings()), VectorCache(None, settings())):
        await one(cache, "murder", model)
        await one(cache, "murder", model)
    assert model.runs == 2


async def test_the_memory_is_bounded(store, redis, model):
    cache = VectorCache(None, settings(embed={"query_cache_size": 2}))
    for text in ("a", "b", "a", "c", "a", "b"):  # "b" was used longest ago when "c" came
        await one(cache, text, model)
    assert model.runs == 4


async def test_more_texts_than_the_memory_holds(model):
    cache = VectorCache(None, settings(embed={"query_cache_size": 2}))
    vectors = await cache.get(["a", "b", "c", "d"], model)
    assert model.runs == 4 and len({v.tobytes() for v in vectors}) == 4
    await one(cache, "b", model)  # the memory kept the last two only
    assert model.runs == 5
    assert np.array_equal(await one(cache, "d", model), vectors[3]) and model.runs == 5


async def test_a_vector_of_another_model_is_never_used(store, redis, model, monkeypatch):
    from bharat_law.ingest import embedder

    await one(VectorCache(store, settings()), "murder", model)
    spec = embedder.MODELS["bge-small-en-v1.5"]
    monkeypatch.setitem(embedder.MODELS, spec.name, embedder.ModelSpec(**{**vars(spec), "revision": "another"}))
    await one(VectorCache(store, settings()), "murder", model)
    assert model.runs == 2 and len(redis.data) == 2


async def test_a_damaged_value_is_computed_again(store, redis, model):
    await one(VectorCache(store, settings()), "murder", model)
    for damaged in (b"", b"xyz", np.full(384, np.nan, dtype=np.float32).tobytes(), np.zeros(10, dtype=np.float32).tobytes()):
        redis.data = dict.fromkeys(redis.data, damaged)
        found = await one(VectorCache(store, settings()), "murder", model)
        assert found.shape == (384,) and np.isfinite(found).all()
    assert model.runs == 5


async def test_the_flag_switches_all_of_it_off(store, redis, model):
    cache = VectorCache(store, settings(flags={"cache": {"embedding": False}}))
    await one(cache, "murder", model)
    await one(cache, "murder", model)
    assert model.runs == 2 and redis.data == {}
