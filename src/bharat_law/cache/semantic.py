"""Recent questions by their vectors, in the vector index of Redis 8.

Similarity finds the question, the guard (``keys.guard_key``) decides whether it may be used. The guard is a filter *inside* the search: were it
checked afterwards, the nearest question, about another section, would hide a usable one. FLAT compares with every entry, which is exact and
takes well under a millisecond for the questions of a day.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from redis.commands.search.field import TagField, VectorField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query
from redis.exceptions import ResponseError

from bharat_law.cache.keys import digest
from bharat_law.cache.store import RedisStore
from bharat_law.core.config import Settings
from bharat_law.ingest.embedder import model_spec


@dataclass(frozen=True)
class Near:
    result_key: str  # in the ResultStore
    similarity: float  # cosine; a retrieval signal, not a certainty


class SemanticIndex:
    def __init__(self, store: RedisStore, settings: Settings) -> None:
        self._store, self._ttl_s, self._threshold = store, settings.cache.ttl_s, settings.flags.cache.semantic_threshold
        spec = model_spec(settings.flags.embedder.model)
        self._dim = spec.dim
        self.name = "bl:similar:" + digest(spec.name, spec.revision, spec.onnx_file, spec.query_prefix)[:16]  # vectors of two models never meet

    async def find(self, guard: str, vector: np.ndarray) -> Near | None:
        """The most similar question with the same guard, if it is similar enough."""
        query = Query(f"(@guard:{{{guard}}})=>[KNN 1 @vector $vector AS distance]").sort_by("distance").return_fields("result", "distance").paging(0, 1).dialect(2)

        async def ask(client: Any) -> list[Any]:
            index = client.ft(self.name)
            try:
                found: list[Any] = (await index.search(query, query_params={"vector": vector.astype(np.float32).tobytes()})).docs
                return found
            except ResponseError as exc:
                if "no such index" not in str(exc).lower() and "index not found" not in str(exc).lower():
                    raise
            await self._create(index)  # the first question, or Redis was restarted
            return []

        docs = await self._store.call(ask)
        if not docs or not hasattr(docs[0], "result"):  # the second: it expired while Redis was searching, and has no fields any more
            return None
        near = Near(docs[0].result, 1 - float(docs[0].distance))
        return near if near.similarity >= self._threshold - 1e-6 else None  # distances are 32-bit numbers

    async def _create(self, index: Any) -> None:
        """Redis then also indexes the entries that are there already."""
        fields = [TagField("guard"), VectorField("vector", "FLAT", {"TYPE": "FLOAT32", "DIM": self._dim, "DISTANCE_METRIC": "COSINE"})]
        try:
            await index.create_index(fields, definition=IndexDefinition(prefix=[self.name + ":"], index_type=IndexType.HASH))
        except ResponseError as exc:
            if "already exists" not in str(exc).lower():  # two questions at the same time
                raise

    async def add(self, guard: str, vector: np.ndarray, result_key: str) -> None:
        key = f"{self.name}:{result_key}"

        async def write(client: Any) -> None:
            async with client.pipeline(transaction=True) as pipe:  # never an entry without an end
                pipe.hset(key, mapping={"guard": guard, "vector": vector.astype(np.float32).tobytes(), "result": result_key})
                pipe.expire(key, self._ttl_s)
                await pipe.execute()
        await self._store.call(write)
