"""The vector of a question: from memory, from Redis, or from the model."""
from __future__ import annotations

import numpy as np
import pytest

from bharat_law.cache.embedding import VectorCache
from bharat_law.core.config import Settings


def settings(**changes):
    return Settings(_env_file=None, **changes)


class Model:
    def __init__(self):
        self.runs = 0

    async def __call__(self):
        self.runs += 1
        vector = np.arange(384, dtype=np.float32) + self.runs
        return vector / np.linalg.norm(vector)


@pytest.fixture
def model():
    return Model()


async def test_a_vector_is_computed_once(store, model):
    cache = VectorCache(store, settings())
    first = await cache.get("murder", model)
    assert np.array_equal(await cache.get("murder", model), first) and model.runs == 1
    await cache.get("theft", model)
    assert model.runs == 2


async def test_a_new_process_finds_it_in_redis(store, redis, model):
    first = await VectorCache(store, settings()).get("murder", model)
    again = await VectorCache(store, settings()).get("murder", model)
    assert np.array_equal(again, first) and again.dtype == np.float32 and model.runs == 1
    assert list(redis.ttl.values()) == [604_800] and "murder" not in str(redis.data)


async def test_without_redis_the_memory_still_works(store, redis, model):
    redis.down = True
    for cache in (VectorCache(store, settings()), VectorCache(None, settings())):
        await cache.get("murder", model)
        await cache.get("murder", model)
    assert model.runs == 2


async def test_the_memory_is_bounded(store, redis, model):
    cache = VectorCache(None, settings(embed={"query_cache_size": 2}))
    for text in ("a", "b", "a", "c", "a", "b"):  # "b" was used longest ago when "c" came
        await cache.get(text, model)
    assert model.runs == 4


async def test_a_vector_of_another_model_is_never_used(store, redis, model, monkeypatch):
    from bharat_law.ingest import embedder

    await VectorCache(store, settings()).get("murder", model)
    spec = embedder.MODELS["bge-small-en-v1.5"]
    monkeypatch.setitem(embedder.MODELS, spec.name, embedder.ModelSpec(**{**vars(spec), "revision": "another"}))
    await VectorCache(store, settings()).get("murder", model)
    assert model.runs == 2 and len(redis.data) == 2


async def test_a_damaged_value_is_computed_again(store, redis, model):
    await VectorCache(store, settings()).get("murder", model)
    for damaged in (b"", b"xyz", np.full(384, np.nan, dtype=np.float32).tobytes(), np.zeros(10, dtype=np.float32).tobytes()):
        redis.data = dict.fromkeys(redis.data, damaged)
        found = await VectorCache(store, settings()).get("murder", model)
        assert found.shape == (384,) and np.isfinite(found).all()
    assert model.runs == 5


async def test_the_flag_switches_all_of_it_off(store, redis, model):
    cache = VectorCache(store, settings(flags={"cache": {"embedding": False}}))
    await cache.get("murder", model)
    await cache.get("murder", model)
    assert model.runs == 2 and redis.data == {}
