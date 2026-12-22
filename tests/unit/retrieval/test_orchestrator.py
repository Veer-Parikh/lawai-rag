from __future__ import annotations

import asyncio
import time
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from bharat_law.core.config import Settings
from bharat_law.query.types import plan_from_text
from bharat_law.retrieval.orchestrator import RetrievalUnavailable, Retriever
from bharat_law.retrieval.qdrant_store import embedder_id
from bharat_law.retrieval.rerank import RERANKERS
from tests.unit.retrieval.conftest import Library, words

IPC302 = "indiacode:IPC|act:IPC:s302"
IPC304 = "indiacode:IPC|act:IPC:s304"
BNS103 = "gazette:bns|act:BNS:s103(1)"
BNS103_COPY = "indiacode:BNS|act:BNS:s103(1)"
CASE = "sc:1|sc:1:p4"


class FakeQdrant:
    """Answers each search with fixed (chunk id, score) lists."""

    def __init__(self, library: Library, settings: Settings) -> None:
        self.library, self.calls = library, []
        self.results = {"dense": [], "bm25": [], None: []}
        name, revision = embedder_id(settings).split("@")
        self.metadata = {"embedder": name, "embedder_revision": revision}
        self.aliases = [SimpleNamespace(alias_name="chunks", collection_name="chunks_v1")]
        self.error: Exception | None = None

    async def get_aliases(self):
        if self.error:
            raise self.error
        return SimpleNamespace(aliases=self.aliases)

    async def get_collection(self, _name):
        return SimpleNamespace(config=SimpleNamespace(metadata=self.metadata))

    async def query_points(self, collection, *, using=None, **query):
        self.calls.append((collection, using, query))
        points = []
        for chunk_id, score in self.results[using]:
            chunk = self.library.store.get_chunks([chunk_id]).get(chunk_id)
            payload = {**chunk.payload, "anchor": chunk.anchor, "parent_id": chunk.parent_id} if chunk else {
                "anchor": "act:IPC:s1", "parent_id": "gone", "doc_id": "gone"}
            points.append(SimpleNamespace(id=chunk_id, score=score, payload=payload))
        return SimpleNamespace(points=points)


class FakeEmbedder:
    def embed_query(self, _text):
        return np.zeros(384, dtype=np.float32)


class FakeReranker:
    """Scores texts by a word they contain."""

    spec = RERANKERS["ms-marco-MiniLM-L-6-v2"]

    def __init__(self, scores=None, *, delay=0.0):
        self.scores, self.delay, self.seen = scores or {"murder": .99}, delay, []

    def score(self, _query, texts):
        time.sleep(self.delay)
        self.seen.append(len(texts))
        return [next((s for word, s in self.scores.items() if word in t), .01) for t in texts]


@pytest.fixture
def make(settings, library, crosswalk):
    settings.paths.chunks_dir.mkdir(parents=True)
    copy = Library(settings.paths.chunks_dir / "v1.sqlite3")  # where the retriever looks for it
    library.store._db.backup(copy.store._db)
    copy.store.close()
    opened = []

    def build(*, reranker=None, flags=None, retrieval=None, dense=(), bm25=(), fused=()):
        s = settings.model_copy(update={
            "flags": settings.flags.model_validate({"retrieval": flags or {}}),
            "retrieval": settings.retrieval.model_validate(retrieval or {})})
        client = FakeQdrant(library, s)
        client.results = {"dense": list(dense), "bm25": list(bm25), None: list(fused)}
        retriever = Retriever(client, s, embedder=FakeEmbedder(), reranker=reranker or FakeReranker(), count_tokens=words,
                              crosswalk=lambda: crosswalk, today=lambda: date(2026, 12, 22))
        opened.append(retriever)
        return retriever, client
    yield build
    for retriever in opened:
        asyncio.run(retriever.close())


async def test_a_question_becomes_labelled_evidence(make):
    retriever, client = make(dense=[(IPC304, .8), (IPC302, .7)], bm25=[(IPC302, 20.0), (IPC304, 18.0)])
    result = await retriever.retrieve(plan_from_text("punishment for murder s. 302 IPC"))
    assert [(e.anchor, e.status, e.relation) for e in result.evidence] == [
        ("act:IPC:s302", "repealed", None), ("act:BNS:s103", "in_force", "successor")]
    assert result.gate.tier == "HIGH" and result.reranked and result.corpus_version == "v1"
    assert [c.stage for c in result.candidates] == ["reranked"] * 2
    assert [c.anchor for c in result.lists["dense"]] == ["act:IPC:s304", "act:IPC:s302"]
    assert {"index", "embed", "dense", "bm25", "fuse", "rerank", "expand", "trim", "gate", "total"} <= set(result.timings_ms)
    assert {c[0] for c in client.calls} == {"chunks_v1"}


async def test_two_copies_of_a_section_are_reranked_once(make):
    reranker = FakeReranker()
    retriever, _ = make(reranker=reranker, dense=[(BNS103_COPY, .8), (IPC304, .7)], bm25=[(IPC304, 9.0), (BNS103, 8.9)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert reranker.seen == [2]
    assert [e.anchor for e in result.evidence] == ["act:BNS:s103"]


async def test_when_the_searches_agree_only_the_top_is_scored(make):
    reranker = FakeReranker()
    retriever, _ = make(reranker=reranker, dense=[(IPC302, .8), (IPC304, .7)], bm25=[(IPC302, 20.0), (CASE, 5.0)],
                        retrieval={"skip_check": 1})
    result = await retriever.retrieve(plan_from_text("s. 302 IPC"))
    assert reranker.seen == [1] and not result.reranked
    assert result.gate.tier == "HIGH" and result.evidence[0].anchor == "act:IPC:s302"


async def test_agreement_on_something_irrelevant_is_still_low(make):
    retriever, _ = make(reranker=FakeReranker({"nothing": 1.0}), dense=[(IPC302, .8)], bm25=[(IPC302, 20.0)])
    assert (await retriever.retrieve(plan_from_text("best pizza recipe"))).gate.tier == "LOW"


@pytest.mark.parametrize(("mode", "searched"), [("dense", {"dense"}), ("bm25", {"bm25"}), ("hybrid", {"dense", "bm25"})])
async def test_the_mode_decides_which_searches_run(make, mode, searched):
    retriever, client = make(flags={"mode": mode}, dense=[(IPC302, .8)], bm25=[(IPC302, 20.0)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert {using for _, using, _ in client.calls} == searched == set(result.lists)
    assert result.evidence[0].anchor == "act:IPC:s302"


async def test_server_fusion_is_one_request(make):
    retriever, client = make(flags={"fusion_location": "server"}, fused=[(IPC302, .03), (IPC304, .02)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert len(client.calls) == 1 and isinstance(client.calls[0][2]["query"], models.RrfQuery)
    assert result.reranked and result.evidence[0].anchor == "act:IPC:s302"


async def test_without_reranking_evidence_has_no_relevance_score(make):
    reranker = FakeReranker()
    retriever, _ = make(reranker=reranker, flags={"rerank": "never"}, dense=[(IPC302, .8)], bm25=[(IPC302, 20.0)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert reranker.seen == [] and result.evidence[0].score is None and result.gate.tier == "MEDIUM"


async def test_filters_go_into_both_searches_and_also_hold_afterwards(make):
    from bharat_law.retrieval.types import SearchFilters

    plan = plan_from_text("murder", SearchFilters(act_codes=("BNS",)))
    hits = {"dense": [(IPC302, .9), (BNS103, .8)], "bm25": [(IPC302, 20.0), (BNS103, 9.0)]}
    before, client = make(**hits)
    await before.retrieve(plan)
    assert all(q["query_filter"] is not None for _, _, q in client.calls)
    after, client = make(flags={"prefilter": False}, **hits)
    result = await after.retrieve(plan)
    assert all("query_filter" not in q and q["limit"] == 250 for _, _, q in client.calls)
    assert {e.anchor for e in result.evidence} == {"act:BNS:s103"}


async def test_a_point_without_text_is_reported_not_hidden(make):
    retriever, _ = make(dense=[("unknown", .9), (IPC302, .8)], bm25=[("unknown", 20.0), (IPC302, 19.0)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert result.evidence[0].anchor == "act:IPC:s302"
    assert "1 result" in result.warnings[0]


async def test_nothing_found(make):
    retriever, _ = make()
    result = await retriever.retrieve(plan_from_text("murder"))
    assert result.evidence == [] and result.gate.tier == "LOW"


async def test_an_index_built_with_another_model_is_refused(make):
    retriever, client = make()
    client.metadata = {"embedder": "other", "embedder_revision": "x"}
    with pytest.raises(RetrievalUnavailable, match="embedding model"):
        await retriever.retrieve(plan_from_text("murder"))


async def test_a_missing_index_store_or_server_is_unavailable(make, settings):
    retriever, client = make()
    client.aliases = []
    with pytest.raises(RetrievalUnavailable, match="no published index"):
        await retriever.retrieve(plan_from_text("murder"))
    client.error = ConnectionError("refused")
    with pytest.raises(RetrievalUnavailable, match="Qdrant"):
        await retriever.retrieve(plan_from_text("murder"))
    client.error, client.aliases = None, [SimpleNamespace(alias_name="chunks", collection_name="chunks_v7")]
    with pytest.raises(RetrievalUnavailable, match="chunk store"):
        await retriever.retrieve(plan_from_text("murder"))


async def test_the_event_loop_stays_free_while_the_model_works(make):
    retriever, _ = make(reranker=FakeReranker(delay=0.3), dense=[(IPC302, .8), (IPC304, .7)], bm25=[(IPC304, 9.0)])
    ticks = 0

    async def tick():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1
    ticker = asyncio.create_task(tick())
    await retriever.retrieve(plan_from_text("murder"))
    ticker.cancel()
    assert ticks >= 5


async def test_the_question_never_reaches_spans_or_logs(make, span_exporter, caplog):
    caplog.set_level("DEBUG")
    retriever, _ = make(dense=[(IPC302, .8)], bm25=[(IPC302, 20.0)])
    await retriever.retrieve(plan_from_text("did zanzibar commit murder"))
    spans = span_exporter.get_finished_spans()
    assert {"retrieve", "retrieve.dense", "retrieve.rerank"} <= {s.name for s in spans}
    assert "zanzibar" not in " ".join(str(dict(s.attributes or {})) for s in spans) + caplog.text
