"""The caches against the Redis of the compose stack. Every key of a test is random, and nothing else is touched."""
from __future__ import annotations

import asyncio
import uuid

import numpy as np
import pytest

from bharat_law.cache.embedding import VectorCache
from bharat_law.cache.semantic import SemanticIndex
from bharat_law.cache.store import RedisStore
from bharat_law.core.clients import close_clients, open_clients
from bharat_law.core.config import Settings
from bharat_law.ingest import embedder

pytestmark = pytest.mark.infra


def unit(*values):
    vector = np.zeros(384, dtype=np.float32)
    vector[:len(values)] = values
    return vector / np.linalg.norm(vector)


@pytest.fixture
async def redis():
    clients = await open_clients(Settings(_env_file=None))
    yield clients.redis
    await close_clients(clients)


@pytest.fixture
async def index(redis, monkeypatch, request):
    """An index of its own: the name comes from the model, and nobody else has this one. The parameter is the life of an entry in seconds."""
    spec = embedder.MODELS["bge-small-en-v1.5"]
    monkeypatch.setitem(embedder.MODELS, spec.name, embedder.ModelSpec(**{**vars(spec), "revision": uuid.uuid4().hex}))
    index = SemanticIndex(RedisStore(redis, pause_s=0), Settings(_env_file=None, cache={"ttl_s": getattr(request, "param", 60)}))
    yield index
    await redis.ft(index.name).dropindex(delete_documents=True)


async def until(check):
    for _ in range(40):
        if found := await check():
            return found
        await asyncio.sleep(.05)
    return None


async def test_the_store_works_with_the_stack_as_it_is_set_up(redis):
    store, key = RedisStore(redis, pause_s=0), f"bl:test:{uuid.uuid4().hex}"
    await store.set(key, b"\x00\xff", ttl_s=1)
    assert await store.get(key) == b"\x00\xff"
    await asyncio.sleep(1.2)
    assert await store.get(key) is None


async def test_many_vectors_are_stored_and_found_together(redis, monkeypatch):
    spec = embedder.MODELS["bge-small-en-v1.5"]
    monkeypatch.setitem(embedder.MODELS, spec.name, embedder.ModelSpec(**{**vars(spec), "revision": uuid.uuid4().hex}))  # keys of its own
    settings = Settings(_env_file=None, cache={"vector_ttl_s": 1})
    texts, runs = [f"example {n}" for n in range(58)], []

    async def model(missing):
        runs.append(len(missing))
        return [unit(*np.random.default_rng(len(text)).random(384)) for text in missing]

    first = await VectorCache(RedisStore(redis, pause_s=0), settings).get(texts, model)
    again = await VectorCache(RedisStore(redis, pause_s=0), settings).get([*texts, "a new one"], model)
    assert runs == [58, 1] and all(np.array_equal(a, b) for a, b in zip(first, again, strict=False))
    await asyncio.sleep(1.2)  # they end
    await VectorCache(RedisStore(redis, pause_s=0), settings).get(texts, model)
    assert runs == [58, 1, 58]


async def test_many_questions_at_once_wait_for_a_connection():
    """More lookups than connections are a busy moment. Taken for an outage, they would switch the cache off just when it is needed."""
    clients = await open_clients(Settings(_env_file=None, redis={"max_connections": 1, "timeout_s": .2}))
    try:
        store, keys = RedisStore(clients.redis, pause_s=60), [f"bl:test:{uuid.uuid4().hex}" for _ in range(500)]
        await asyncio.gather(*(store.set(key, b"v", ttl_s=30) for key in keys))  # takes longer than one answer may take
        assert await asyncio.gather(*(store.get(key) for key in keys)) == [b"v"] * 500
    finally:
        await close_clients(clients)


async def test_a_similar_question_is_found_only_under_its_guard(index):
    one, two = "a" * 64, "b" * 64
    assert await index.find(one, unit(1)) is None  # makes the index
    await index.add(one, unit(1), "r1")
    await index.add(two, unit(1, .01), "r2")
    found = await until(lambda: index.find(one, unit(1, .1)))
    assert found.result_key == "r1" and found.similarity == pytest.approx(float(unit(1) @ unit(1, .1)), abs=1e-5)
    assert (await index.find(two, unit(1, .1))).result_key == "r2"
    assert await index.find("c" * 64, unit(1)) is None and await index.find(one, unit(1, 1)) is None
    assert await index.find(one, unit(1, .3286)) is not None and await index.find(one, unit(1, .3288)) is None  # 0.95 is the border


@pytest.mark.parametrize("index", [2], indirect=True)
async def test_entries_expire(index):
    await index.find("a" * 64, unit(1))
    await index.add("a" * 64, unit(1), "r1")
    assert await until(lambda: index.find("a" * 64, unit(1)))
    await asyncio.sleep(2.2)
    assert await index.find("a" * 64, unit(1)) is None


async def test_a_lost_index_comes_back_with_the_entries_that_are_there(index, redis):
    await index.find("a" * 64, unit(1))
    await index.add("a" * 64, unit(1), "r1")
    await redis.ft(index.name).dropindex(delete_documents=False)
    assert await index.find("a" * 64, unit(1)) is None
    assert await until(lambda: index.find("a" * 64, unit(1)))
