"""A Redis in a dict: just what the caches use."""
from __future__ import annotations

import pytest
from redis.exceptions import ConnectionError as RedisDown


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}
        self.ttl: dict[str, int] = {}
        self.calls = 0
        self.down = False
        self.config = {"save": "", "appendonly": "no"}

    def _called(self) -> None:
        self.calls += 1
        if self.down:
            raise RedisDown("Error 10061 connecting to 127.0.0.1")

    async def config_get(self, *names):
        self._called()
        return {n: self.config[n] for n in names}

    async def get(self, key):
        self._called()
        return self.data.get(key)

    async def set(self, key, value, *, ex):
        self._called()
        self.data[key], self.ttl[key] = value, ex


@pytest.fixture
def redis():
    return FakeRedis()


@pytest.fixture
def clock():
    class Clock:
        now = 1000.0

        def __call__(self):
            return self.now
    return Clock()


@pytest.fixture
def store(redis, clock):
    from bharat_law.cache.store import RedisStore

    return RedisStore(redis, pause_s=10, clock=clock)
