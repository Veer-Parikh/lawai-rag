"""The configuration of the dense index: what a collection is built with, what the search asks for, and how an existing collection is changed."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from qdrant_client import models

from bharat_law.core.config import RetrievalSettings, Settings
from bharat_law.retrieval.qdrant_store import DENSE, apply_index_config, create_collection, search_params
from bharat_law.retrieval.search import Searcher
from bharat_law.retrieval.types import SearchFilters


def settings_with(kind: str = "none", *, m: int = 16, **retrieval: Any) -> Settings:
    return Settings(_env_file=None, flags={"index": {"quantization": kind}}, index={"hnsw_m": m}, retrieval=retrieval)


def stored(config: Any) -> Any:
    """Qdrant keeps numbers with 32 bits: 0.99 comes back as 0.9900000095367432."""
    if isinstance(config, models.ScalarQuantization):
        return models.ScalarQuantization(scalar=config.scalar.model_copy(update={"quantile": float(np.float32(config.scalar.quantile))}))
    return config


class Server:
    """Keeps the configuration of one collection, as Qdrant does, and what it was asked to change."""

    def __init__(self) -> None:
        self.hnsw: Any = None
        self.quantization: Any = None
        self.memory: Any = None
        self.changes: list[dict[str, Any]] = []

    def create_collection(self, name: str, *, vectors_config: dict[str, models.VectorParams], hnsw_config: models.HnswConfigDiff,
                          quantization_config: Any = None, **_: Any) -> None:
        self.hnsw, self.quantization, self.memory = hnsw_config, stored(quantization_config), vectors_config[DENSE].memory

    def create_payload_index(self, *_: Any, **__: Any) -> None: ...

    def update_collection(self, name: str, **change: Any) -> None:
        self.changes.append(change)
        self.hnsw = change["hnsw_config"]
        self.quantization = None if change["quantization_config"] == models.Disabled.DISABLED else stored(change["quantization_config"])
        self.memory = change["vectors_config"][DENSE].memory

    def get_collection(self, name: str) -> Any:
        vectors = {DENSE: models.VectorParams(size=384, distance=models.Distance.COSINE, memory=self.memory)}
        return SimpleNamespace(config=SimpleNamespace(hnsw_config=self.hnsw, quantization_config=self.quantization, params=SimpleNamespace(vectors=vectors)))


def made(settings: Settings) -> Server:
    server = Server()
    create_collection(server, "chunks_v1", settings)  # type: ignore[arg-type]
    return server


def test_a_collection_without_a_copy_keeps_its_vectors_at_hand() -> None:
    server = made(settings_with("none"))
    assert server.quantization is None and server.memory == models.Memory.CACHED


def test_a_small_copy_stays_in_memory_and_the_originals_on_the_disk() -> None:
    for kind, part in (("int8", "scalar"), ("binary", "binary")):
        server = made(settings_with(kind))
        assert getattr(server.quantization, part).memory == models.Memory.PINNED
        assert server.memory == models.Memory.COLD


def test_a_collection_is_brought_into_line_with_the_settings() -> None:
    server = made(settings_with("none"))
    assert apply_index_config(server, "chunks_v1", settings_with("int8", m=8))  # type: ignore[arg-type]
    assert (server.hnsw.m, server.hnsw.ef_construct, server.memory) == (8, 128, models.Memory.COLD)
    assert server.quantization.scalar.type == models.ScalarType.INT8


@pytest.mark.parametrize("kind", ["none", "int8", "binary"])
def test_an_unchanged_configuration_rebuilds_nothing(kind: str) -> None:
    server = made(settings_with(kind))
    assert not apply_index_config(server, "chunks_v1", settings_with(kind))  # type: ignore[arg-type]
    assert server.changes == []


@pytest.mark.parametrize("other", [settings_with("int8", m=32), settings_with("binary"), settings_with("none")])
def test_every_part_of_the_configuration_counts(other: Settings) -> None:
    server = made(settings_with("int8"))
    assert apply_index_config(server, "chunks_v1", other)  # type: ignore[arg-type]
    assert not apply_index_config(server, "chunks_v1", other)  # type: ignore[arg-type]


def test_the_way_back_removes_the_copy() -> None:
    """Qdrant keeps the copy when the field is only left out."""
    server = made(settings_with("int8"))
    apply_index_config(server, "chunks_v1", settings_with("none"))  # type: ignore[arg-type]
    assert server.changes[0]["quantization_config"] == models.Disabled.DISABLED


def test_a_collection_with_other_originals_is_changed_too() -> None:
    """The collection of Phase 2 has no copy, and its vectors were left on the disk."""
    server = made(settings_with("none"))
    server.memory = models.Memory.COLD
    assert apply_index_config(server, "chunks_v1", settings_with("none"))  # type: ignore[arg-type]
    assert server.memory == models.Memory.CACHED


# -- the search -------------------------------------------------------------------------------------------------------------
def test_the_search_sends_oversampling_and_rescoring() -> None:
    sent = search_params(settings_with("int8", hnsw_ef=64, oversampling=4.0))
    assert sent.hnsw_ef == 64
    assert (sent.quantization.rescore, sent.quantization.oversampling) == (True, 4.0)


def test_rescoring_that_is_off_is_said() -> None:
    """Binary does it by default, int8 does not."""
    sent = search_params(settings_with("binary", rescore=False))
    assert (sent.quantization.rescore, sent.quantization.oversampling) == (False, None)


def test_without_a_copy_there_is_nothing_to_rescore() -> None:
    assert search_params(settings_with("none")).quantization is None


async def test_both_ways_to_search_send_them() -> None:
    sent = []

    class Client:
        async def query_points(self, collection: str, **query: Any) -> Any:
            sent.append(query)
            return SimpleNamespace(points=[])

    settings = settings_with("int8", hnsw_ef=64, oversampling=4.0)
    searcher = Searcher(Client(), "chunks_v1", settings)  # type: ignore[arg-type]
    await searcher.dense(np.ones(384), SearchFilters())
    await searcher.server_hybrid(np.ones(384), "murder", SearchFilters())
    assert sent[0]["search_params"] == sent[1]["prefetch"][0].params == search_params(settings)


def test_less_than_no_oversampling_is_refused() -> None:
    with pytest.raises(ValidationError):
        RetrievalSettings(oversampling=0.5)
