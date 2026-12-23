"""The vectors of questions: first in the memory of the process, then in Redis, and only then from the model.

They depend on the model alone, so new documents do not make them old. The model need not even be loaded when all vectors are known.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Awaitable, Callable

import numpy as np

from bharat_law.cache.keys import digest
from bharat_law.cache.store import RedisStore, keep, look
from bharat_law.core.config import Settings
from bharat_law.ingest.embedder import model_spec


class VectorCache:
    def __init__(self, store: RedisStore | None, settings: Settings) -> None:
        self._store, self._on = store, settings.flags.cache.embedding
        self._size, self._ttl_s = settings.embed.query_cache_size, settings.cache.vector_ttl_s
        self._spec = model_spec(settings.flags.embedder.model)
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()  # only touched from the event loop

    async def get(self, text: str, compute: Callable[[], Awaitable[np.ndarray]]) -> np.ndarray:
        if not self._on:
            return await compute()
        key = "bl:vector:" + digest(self._spec.name, self._spec.revision, self._spec.onnx_file, self._spec.query_prefix, text)
        vector = await look("embedding", self._find(key))
        if vector is None:
            vector = await compute()
            if self._store is not None:
                await keep("embedding", self._store.set(key, vector.astype(np.float32).tobytes(), ttl_s=self._ttl_s))
        self._memory[key] = vector
        self._memory.move_to_end(key)
        if len(self._memory) > self._size:
            self._memory.popitem(last=False)
        return vector

    async def _find(self, key: str) -> np.ndarray | None:
        if key in self._memory:
            return self._memory[key]
        raw = await self._store.get(key) if self._store is not None else None
        if raw is None or len(raw) != self._spec.dim * 4:
            return None
        vector = np.frombuffer(raw, dtype=np.float32)
        return vector if np.isfinite(vector).all() else None
