"""The searches against a real Qdrant: filters must never leak, whichever way they are applied."""
from __future__ import annotations

import asyncio
from datetime import date

import pytest

from bharat_law.core.clients import close_clients, open_clients
from bharat_law.query.types import plan_from_text
from bharat_law.retrieval.filters import matches
from bharat_law.retrieval.orchestrator import Retriever
from bharat_law.retrieval.search import Searcher
from bharat_law.retrieval.types import SearchFilters
from tests.integration.test_index_infra import BNS, IPC, Pipeline, _settings, fake_vector

pytestmark = pytest.mark.infra

FILTERS = [
    SearchFilters(as_of=date(2024, 6, 30)),
    SearchFilters(as_of=date(2024, 7, 1)),
    SearchFilters(act_codes=("BNS",)),
    SearchFilters(act_codes=("IPC",), sections=("302", "304")),
    SearchFilters(act_codes=("IPC",), as_of=date(2025, 1, 1)),  # nothing can match
    SearchFilters(tiers=("t3",)),
]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    p = Pipeline(_settings(tmp_path_factory.mktemp("search")))
    p.add("indiacode:IPC", IPC + "\n498A. Cruelty by husband.—Whoever is cruel shall be punished under this section.")
    p.add("indiacode:BNS", BNS)
    p.indexer.poll_s = 0.1
    p.indexer.build()
    assert p.indexer.swap_alias() == []
    yield p
    p.close()


def run(index, work, **flags):
    """``work(client, settings)`` with a fresh async client: each call has its own event loop."""
    settings = index.settings.model_copy(update={
        "flags": index.settings.flags.model_validate({"retrieval": {"rerank": "never", **flags}})})

    async def go():
        clients = await open_clients(settings)
        try:
            return await work(clients.qdrant, settings)
        finally:
            await close_clients(clients)
    return asyncio.run(go())


@pytest.mark.parametrize("filters", FILTERS, ids=lambda f: str(f.model_dump(exclude_defaults=True)))
def test_filtering_before_and_after_give_the_same_points(index, filters):
    expected = {c.chunk_id for doc in ("indiacode:IPC", "indiacode:BNS") for c in index.store.chunks_for(doc)
                if matches(c.payload, filters)}
    vector = fake_vector("murder")

    async def dense(client, settings):
        return await Searcher(client, index.indexer.collection, settings).dense(vector, filters)

    async def bm25(client, settings):
        return await Searcher(client, index.indexer.collection, settings).bm25("whoever punished section act", filters)

    async def server(client, settings):
        return await Searcher(client, index.indexer.collection, settings).server_hybrid(vector, "whoever act", filters)
    for prefilter in (True, False):
        assert {c.chunk_id for c in run(index, dense, prefilter=prefilter)} == expected  # fewer points than the limit
        assert {c.chunk_id for c in run(index, bm25, prefilter=prefilter)} <= expected
        assert {c.chunk_id for c in run(index, server, prefilter=prefilter)} == expected


class Embedder:
    def embed_query(self, text):
        return fake_vector(text)


def test_the_pipeline_end_to_end(index):
    async def work(client, settings):
        retriever = Retriever(client, settings, crosswalk=list, embedder=Embedder(),
                              count_tokens=lambda texts: [len(t.split()) for t in texts])
        try:
            return [await retriever.retrieve(plan_from_text("Section 302 IPC", f)) for f in
                    (SearchFilters(), SearchFilters(as_of=date(2025, 1, 1)))]
        finally:
            await retriever.close()
    for location in ("client", "server"):
        today, later = run(index, work, fusion_location=location)
        assert "act:IPC:s302" in [e.anchor for e in today.evidence]
        assert {e.anchor.split(":")[1] for e in later.evidence} == {"BNS"}
        assert later.gate.tier == "LOW"  # the section asked about was not found for that date
