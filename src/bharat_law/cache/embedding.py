"""The vectors of questions: first in the memory of the process, then in Redis, and only then from the model.

They depend on the model alone, so new documents do not make them old. The model need not even be loaded when all vectors are known.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence

import numpy as np

from bharat_law.cache.keys import digest
from bharat_law.cache.store import CacheUnavailable, RedisStore, keep
from bharat_law.core.config import Settings
from bharat_law.core.metrics import CACHE_REQUESTS
from bharat_law.core.tracing import stage
from bharat_law.ingest.embedder import model_spec


class VectorCache:
    def __init__(self, store: RedisStore | None, settings: Settings) -> None:
        self._store, self._on = store, settings.flags.cache.embedding
        self._size, self._ttl_s = settings.embed.query_cache_size, settings.cache.vector_ttl_s
        self._spec = model_spec(settings.flags.embedder.model)
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()  # only touched from the event loop

    async def get(self, texts: Sequence[str], compute: Callable[[list[str]], Awaitable[Sequence[np.ndarray]]]) -> list[np.ndarray]:
        """One vector per text. ``compute`` gets the texts that are not known, each once.

        Redis is asked once and told once, however many texts there are, and nothing waits for it while the model works: loading the model keeps the
        whole process busy, and a lookup that has to wait for that looks like an outage."""
        if not self._on:
            return list(await compute(list(texts)))
        keys = {text: self._key(text) for text in texts}
        vectors = {text: self._memory[key] for text, key in keys.items() if key in self._memory}
        unknown = [text for text in keys if text not in vectors]
        with stage("cache.embedding", texts=len(keys)) as span:
            result = "miss"
            if unknown and self._store is not None:
                try:
                    stored = await self._store.get_many([keys[text] for text in unknown])
                    vectors |= {text: vector for text, raw in zip(unknown, stored, strict=True) if (vector := self._read(raw)) is not None}
                except CacheUnavailable:
                    result = "error"
            unknown = [text for text in keys if text not in vectors]
            span.set_attribute("result", result if unknown else "hit")
        CACHE_REQUESTS.labels(layer="embedding", result="hit").inc(len(vectors))
        CACHE_REQUESTS.labels(layer="embedding", result=result).inc(len(unknown))
        if unknown:
            made = dict(zip(unknown, await compute(unknown), strict=True))
            vectors |= made
            if self._store is not None:
                values = {keys[text]: vector.astype(np.float32).tobytes() for text, vector in made.items()}
                await keep("embedding", self._store.set_many(values, ttl_s=self._ttl_s), entries=len(values))
        for text, key in keys.items():
            self._memory[key] = vectors[text]
            self._memory.move_to_end(key)
        while len(self._memory) > self._size:
            self._memory.popitem(last=False)
        return [vectors[text] for text in texts]

    def _key(self, text: str) -> str:
        return "bl:vector:" + digest(self._spec.name, self._spec.revision, self._spec.onnx_file, self._spec.query_prefix, text)

    def _read(self, raw: bytes | None) -> np.ndarray | None:
        if raw is None or len(raw) != self._spec.dim * 4:
            return None
        vector = np.frombuffer(raw, dtype=np.float32)
        return vector if np.isfinite(vector).all() else None
