"""The index of similar questions; tests/integration/test_cache_infra.py runs it against a real Redis."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from redis.exceptions import ResponseError

from bharat_law.cache.semantic import SemanticIndex
from bharat_law.cache.store import CacheUnavailable
from bharat_law.core.config import Settings

VECTOR = np.eye(1, 384, dtype=np.float32)[0]


class FakeSearch:
    """What ``client.ft(name)`` returns."""

    def __init__(self, docs=(), error=None):
        self.docs, self.error, self.created, self.asked = docs, error, 0, []

    async def search(self, query, query_params):
        self.asked.append((query.query_string(), query_params))
        if self.error:
            raise self.error
        return SimpleNamespace(docs=self.docs)

    async def create_index(self, _fields, definition):
        self.created += 1
        self.error = None


def near(distance, key="r1"):
    return SimpleNamespace(result=key, distance=str(distance))


@pytest.fixture
def index(store, redis):
    def build(search, **cache):
        redis.ft = lambda name: search
        return SemanticIndex(store, Settings(_env_file=None, flags={"cache": cache}))
    return build


@pytest.mark.parametrize(("distance", "found"), [(0.0, True), (.05, True), (.0501, False), (.3, False)])
async def test_only_what_is_similar_enough(index, distance, found):
    hit = await index(FakeSearch([near(distance)])).find("a" * 64, VECTOR)
    assert (hit is not None) == found
    if hit:
        assert hit.result_key == "r1" and hit.similarity == pytest.approx(1 - distance)


async def test_an_entry_that_expires_during_the_search_is_a_miss(index):
    """Redis then still names it, but without its fields."""
    assert await index(FakeSearch([SimpleNamespace(id="bl:similar:1:r1", payload=None)])).find("a" * 64, VECTOR) is None


async def test_the_threshold_is_a_setting(index):
    assert await index(FakeSearch([near(.2)]), semantic_threshold=.75).find("a" * 64, VECTOR)


async def test_the_guard_is_a_filter_of_the_search_not_a_check_afterwards(index):
    """Otherwise the nearest question, about another section, would hide the right one behind it."""
    search = FakeSearch()
    assert await index(search).find("a" * 64, VECTOR) is None
    query, params = search.asked[0]
    assert query.startswith("(@guard:{" + "a" * 64 + "})=>[KNN 1 ") and params["vector"] == VECTOR.tobytes()


@pytest.mark.parametrize("message", ["No such index bl:similar:1", "bl:similar:1: no such index", "SEARCH_INDEX_NOT_FOUND Index not found: bl:similar:1"])
async def test_a_missing_index_is_made(index, message):
    search = FakeSearch(error=ResponseError(message))
    found = index(search)
    assert await found.find("a" * 64, VECTOR) is None and search.created == 1
    assert await found.find("a" * 64, VECTOR) is None and search.created == 1


async def test_a_redis_without_a_search_engine_costs_only_this_layer(index, store, caplog):
    found = index(FakeSearch(error=ResponseError("unknown command 'FT.SEARCH', with args beginning with: 'secret'")))
    for _ in range(3):
        with pytest.raises(CacheUnavailable):
            await found.find("a" * 64, VECTOR)
    await store.set("k", b"v", ttl_s=60)
    assert await store.get("k") == b"v"  # the other layers go on
    assert len(caplog.records) == 1 and "FT.SEARCH" in caplog.text and "secret" not in caplog.text
