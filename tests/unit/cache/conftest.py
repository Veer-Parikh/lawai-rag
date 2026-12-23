"""A Redis in a dict: just what the caches use. And one behind a socket, for the real client."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Self

import pytest
from redis.exceptions import ConnectionError as RedisDown


class FakeRedis:
    def __init__(self) -> None:
        self.data: dict[str, object] = {}
        self.ttl: dict[str, int] = {}
        self.calls = 0
        self.down = False

    def _called(self) -> None:
        self.calls += 1
        if self.down:
            raise RedisDown("Error 10061 connecting to 127.0.0.1")

    async def get(self, key):
        self._called()
        return self.data.get(key)

    async def set(self, key, value, *, ex):
        self._called()
        self.data[key], self.ttl[key] = value, ex

    async def mget(self, keys):
        self._called()
        return [self.data.get(key) for key in keys]

    def pipeline(self, *, transaction):
        return FakePipeline(self)


class FakePipeline:
    """Sends its commands together: one call."""

    def __init__(self, redis: FakeRedis) -> None:
        self._redis, self._values = redis, {}

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc) -> None:
        pass

    def set(self, key, value, *, ex):
        self._values[key] = value, ex

    async def execute(self):
        self._redis._called()
        for key, (value, ex) in self._values.items():
            self._redis.data[key], self._redis.ttl[key] = value, ex


class RedisServer:
    """Speaks enough of the protocol for the real client. Another one can take its place, at the same port."""

    def __init__(self, *, save: str = "", appendonly: str = "no", tells: bool = True, silent: bool = False, delay_s: float = 0) -> None:
        self.config, self.tells, self.silent, self.delay_s = {"save": save, "appendonly": appendonly}, tells, silent, delay_s
        self.commands: list[str] = []
        self._open: list[asyncio.StreamWriter] = []

    async def start(self, port: int = 0) -> RedisServer:
        self._server = await asyncio.start_server(self._talk, "127.0.0.1", port)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def stop(self) -> None:
        self._server.close()
        for writer in self._open:
            writer.close()
        await asyncio.sleep(.05)  # the clients see that

    async def _talk(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self._open.append(writer)
        with suppress(ConnectionError, asyncio.IncompleteReadError):
            while line := await reader.readline():
                words = []
                for _ in range(int(line[1:])):
                    size = int((await reader.readline())[1:])
                    words.append((await reader.readexactly(size + 2))[:-2].decode())
                self.commands.append(words[0].upper())
                await asyncio.sleep(self.delay_s)
                if not self.silent:
                    writer.write(self._answer(words[0].upper(), words[-1]))
                    await writer.drain()

    def _answer(self, command: str, last: str) -> bytes:
        if command == "GET":  # each key has its own name as value
            return f"${len(last)}\r\n{last}\r\n".encode()
        if command == "HELLO":
            return b"%2\r\n+server\r\n+redis\r\n+proto\r\n:3\r\n"
        if command == "CONFIG" and not self.tells:
            return b"-ERR unknown command 'CONFIG', with args beginning with: 'GET'\r\n"
        if command == "CONFIG":
            return f"%{len(self.config)}\r\n{''.join(f'${len(w)}\r\n{w}\r\n' for pair in self.config.items() for w in pair)}".encode()
        return b"+OK\r\n"


@pytest.fixture
async def connect():
    """The store with the real client, connected to a ``RedisServer``."""
    from bharat_law.cache.store import RedisStore
    from bharat_law.core.clients import close_clients, open_clients
    from bharat_law.core.config import Settings

    opened = []

    async def build(server, *, timeout_s=.5, connections=20, **options):
        clients = await open_clients(Settings(_env_file=None, redis={"url": f"redis://127.0.0.1:{server.port}/0", "timeout_s": timeout_s, "max_connections": connections}))
        opened.append(clients)
        return RedisStore(clients.redis, **{"pause_s": 60, "at_once": connections, **options})
    yield build
    for clients in opened:
        await close_clients(clients)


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
