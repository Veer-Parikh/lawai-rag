from __future__ import annotations

import asyncio
import shutil
import sqlite3
import threading
import time
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from bharat_law.core.config import Settings
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.entities import read_entities
from bharat_law.query.types import QueryPlan, plan_from_text
from bharat_law.retrieval.orchestrator import RetrievalUnavailable, Retriever
from bharat_law.retrieval.qdrant_store import embedder_id, quantization_config
from bharat_law.retrieval.rerank import RERANKERS
from bharat_law.retrieval.types import SearchFilters
from tests.unit.retrieval.conftest import OLD, Library, words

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
        self.statutes = None  # results of the extra search among Acts; None: the same as the main search
        name, revision = embedder_id(settings).split("@")
        self.metadata = {"embedder": name, "embedder_revision": revision}
        self.aliases = [SimpleNamespace(alias_name="chunks", collection_name="chunks_v1")]
        self.error: Exception | None = None
        self.status, self.hnsw, self.copy = models.CollectionStatus.GREEN, models.HnswConfig(m=16, ef_construct=128, full_scan_threshold=1), None

    async def get_aliases(self):
        if self.error:
            raise self.error
        return SimpleNamespace(aliases=self.aliases)

    async def get_collection(self, _name):
        return SimpleNamespace(status=self.status, config=SimpleNamespace(metadata=self.metadata, hnsw_config=self.hnsw, quantization_config=self.copy))

    async def query_points(self, collection, *, using=None, **query):
        self.calls.append((collection, using, query))
        points = []
        found = self.statutes if self.statutes is not None and "'t0', 't1'" in str(query) else self.results
        for chunk_id, score in found[using]:
            chunk = self.library.store.get_chunks([chunk_id]).get(chunk_id)
            payload = {**chunk.payload, "anchor": chunk.anchor, "parent_id": chunk.parent_id} if chunk else {
                "anchor": "act:IPC:s1", "parent_id": "gone", "doc_id": "gone"}
            points.append(SimpleNamespace(id=chunk_id, score=score, payload=payload))
        return SimpleNamespace(points=points)


class FakeEmbedder:
    def embed_query(self, _text):
        return np.zeros(384, dtype=np.float32)

    def embed_documents(self, texts):
        return np.zeros((len(texts), 384), dtype=np.float32)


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
def make(settings, library):
    settings.paths.chunks_dir.mkdir(parents=True)
    opened = []

    def build(*, reranker=None, flags=None, retrieval=None, dense=(), bm25=(), fused=(), count=words):
        copy = Library(settings.paths.chunks_dir / "v1.sqlite3")  # where the retriever looks for it
        library.store._db.backup(copy.store._db)
        copy.store.close()
        s = settings.model_copy(update={
            "flags": settings.flags.model_validate({"retrieval": flags or {}}),
            "retrieval": settings.retrieval.model_validate(retrieval or {})})
        client = FakeQdrant(library, s)
        client.results = {"dense": list(dense), "bm25": list(bm25), None: list(fused)}
        retriever = Retriever(client, s, embedder=FakeEmbedder(), reranker=reranker or FakeReranker(), count_tokens=count,
                              crosswalk=CrosswalkStore(":memory:").all, today=lambda: date(2026, 12, 22))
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


async def test_acts_keep_reserved_places_among_the_candidates(make, library):
    for n in range(2, 12):
        library.add(f"sc:{n}", f"sc:{n}:p1", f"murder judgment {n}", {"tier": "t3", "authority": "judgment"})
    cases = [(f"sc:{n}|sc:{n}:p1", 1 - n / 100) for n in range(2, 12)]
    retriever, client = make(dense=cases, retrieval={"candidates": 6, "statute_candidates": 2})
    client.statutes = {"dense": [(IPC302, .3), (IPC304, .2), (BNS103, .1)], "bm25": []}
    result = await retriever.retrieve(plan_from_text("dying declaration"))
    assert [c.anchor for c in result.lists["statutes"]] == ["act:IPC:s302", "act:IPC:s304", "act:BNS:s103(1)"]
    pool = {c.anchor for c in result.candidates}
    assert {"act:IPC:s302", "act:IPC:s304"} < pool and len(pool) == 6 and "act:BNS:s103(1)" not in pool


async def test_a_section_is_judged_by_the_best_chunk_of_each_search(make, library):
    """BM25 found the exception that answers the question, the vectors only an illustration of the same section."""
    for n in range(2, 12):
        library.add(f"sc:{n}", f"sc:{n}:p1", f"judgment {n}", {"tier": "t3", "authority": "judgment"})
    library.add("indiacode:IPC", "act:IPC:s300", {":ill2": "A, on provocation, kills Z.", ":exc4": "sudden fight"},
                {**OLD, "act_code": "IPC", "section": "300"})
    cases = [(f"sc:{n}|sc:{n}:p1", 1 - n / 100) for n in range(2, 12)]
    retriever, client = make(dense=cases, retrieval={"candidates": 6, "statute_candidates": 1}, reranker=FakeReranker({"sudden": .99}))
    client.statutes = {"dense": [("indiacode:IPC|act:IPC:s300:ill2", .3), (IPC304, .2)],
                       "bm25": [("indiacode:IPC|act:IPC:s300:exc4", 9.0), (IPC302, 8.0)]}
    result = await retriever.retrieve(planned("killed in a sudden fight", intent="conceptual"))
    assert (result.evidence[0].anchor, result.evidence[0].score) == ("act:IPC:s300", .99)


async def test_the_law_that_relevant_judgments_name_is_shown(make, library):
    for n in (2, 3):
        library.add(f"sc:{n}", f"sc:{n}:p1", f"A dying declaration {n} is relevant under Section 304 IPC.", {"tier": "t3", "authority": "judgment"})
    cases = [(f"sc:{n}|sc:{n}:p1", .9) for n in (2, 3)]
    for score, flags, shown in ((.99, {}, True), (.1, {}, False), (.99, {"cited_law": False}, False), (.99, {"statute_places": False}, False)):
        retriever, _ = make(dense=cases, reranker=FakeReranker({"dying": score}), flags=flags)
        evidence = (await retriever.retrieve(planned("dying declaration", intent="conceptual"))).evidence
        assert ("act:IPC:s304" in [e.anchor for e in evidence]) is shown, (score, flags)


async def test_agreement_on_a_judgment_does_not_skip_the_law(make):
    dense, bm25 = [(CASE, .9), (IPC304, .5)], [(CASE, 20.0), (IPC304, 5.0)]
    for intent, reranked in (("conceptual", True), ("case_law", False)):
        retriever, _ = make(dense=dense, bm25=bm25, reranker=FakeReranker({"accused": .99}), retrieval={"skip_check": 1})
        assert (await retriever.retrieve(planned("charged with murder", intent=intent))).reranked is reranked


async def test_no_second_search_when_the_filters_leave_only_one_kind(make):
    for filters in (SearchFilters(tiers=("t3",)), SearchFilters(act_codes=("IPC",)), SearchFilters(tiers=("t0",)),
                    SearchFilters(cited_sections=("act:IPC:s302",)), SearchFilters(year_from=2020)):
        retriever, client = make(dense=[(IPC302, .8)])
        await retriever.retrieve(plan_from_text("murder", filters))
        assert len(client.calls) == 2, filters
    retriever, client = make(flags={"statute_places": False}, dense=[(IPC302, .8)])
    await retriever.retrieve(plan_from_text("murder"))
    assert len(client.calls) == 2


async def test_a_named_section_is_looked_up_when_no_search_finds_it(make):
    retriever, _ = make()
    result = await retriever.retrieve(plan_from_text("what was 304 IPC"))
    assert result.evidence[0].anchor == "act:IPC:s304" and result.gate.tier == "HIGH"
    retriever, _ = make(flags={"exact": False})
    assert (await retriever.retrieve(plan_from_text("what was 304 IPC"))).gate.tier == "LOW"


async def test_evidence_that_does_not_fit_is_reported(make, library):
    library.add("sc:9", "sc:9:p1", "murder " * 300, {"tier": "t3", "authority": "judgment"})  # one endless sentence
    retriever, _ = make(dense=[("sc:9|sc:9:p1", .9), (CASE, .8)], reranker=FakeReranker({"murder": .99, "accused": .9}),
                        retrieval={"context_tokens": 100}, flags={"cited_law": False})
    result = await retriever.retrieve(plan_from_text("murder"))
    assert [e.anchor for e in result.evidence] == ["sc:1:p4"]
    assert result.warnings[0] == "Left out, because the size limit was reached: sc:9:p1."


async def test_two_copies_of_a_section_are_reranked_once(make):
    reranker = FakeReranker()
    retriever, _ = make(reranker=reranker, dense=[(BNS103_COPY, .8), (IPC304, .7)], bm25=[(IPC304, 9.0), (BNS103, 8.9)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert reranker.seen == [2]
    assert [e.anchor for e in result.evidence if e.score == .99] == ["act:BNS:s103"]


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
    assert {using for _, using, _ in client.calls} == searched
    assert set(result.lists) == searched | {"statutes"}
    assert result.evidence[0].anchor == "act:IPC:s302"


async def test_server_fusion_is_one_request_per_list(make):
    retriever, client = make(flags={"fusion_location": "server"}, fused=[(IPC302, .03), (IPC304, .02)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert all(isinstance(q["query"], models.RrfQuery) for _, _, q in client.calls) and len(client.calls) == 2  # + Acts
    assert result.reranked and result.evidence[0].anchor == "act:IPC:s302"


async def test_without_reranking_evidence_has_no_relevance_score(make):
    reranker = FakeReranker()
    retriever, _ = make(reranker=reranker, flags={"rerank": "never"}, dense=[(IPC302, .8)], bm25=[(IPC302, 20.0)])
    result = await retriever.retrieve(plan_from_text("murder"))
    assert reranker.seen == [] and result.evidence[0].score is None and result.gate.tier == "MEDIUM"


async def test_filters_go_into_both_searches_and_also_hold_afterwards(make):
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


async def test_a_model_that_cannot_be_loaded_is_an_outage(make, monkeypatch):
    def broken(*_args, **_kwargs):
        raise ConnectionError("https://example.org/model")
    monkeypatch.setattr("bharat_law.retrieval.orchestrator.make_reranker", broken)
    retriever, _ = make(dense=[(IPC302, .8)])
    retriever._reranker = None
    with pytest.raises(RetrievalUnavailable, match="reranker could not be loaded"):
        await retriever.retrieve(plan_from_text("murder"))


async def test_a_question_for_a_later_date_gets_the_new_section(make):
    retriever, _ = make()
    result = await retriever.retrieve(plan_from_text("section 302 ipc", SearchFilters(as_of=date(2025, 1, 1))))
    assert [e.anchor for e in result.evidence] == ["act:BNS:s103"]
    assert result.gate.tier == "MEDIUM" and "repealed" in result.gate.reasons[0]


# -- routes (Phase 5) --------------------------------------------------------------------------------------------------------------

def planned(text, **values):
    entities = read_entities(text, date(2026, 12, 22))
    return QueryPlan(raw_hash="x", text=text, cited=entities.provisions, entities=entities, **values)


async def test_a_lookup_needs_no_search_and_no_model(make):
    retriever, client = make(dense=[(IPC304, .9)], bm25=[(IPC304, .9)])
    result = await retriever.retrieve(planned("Section 302 IPC", intent="exact_lookup", route="fast"))
    assert result.route == "fast" and result.answer.kind == "exact_lookup"
    assert [e.anchor for e in result.evidence] == ["act:IPC:s302", "act:BNS:s103"]
    assert client.calls == [] and set(result.timings_ms) == {"index", "fast", "cite", "total"}


async def test_an_unsure_lookup_is_searched(make):
    retriever, client = make(dense=[(IPC302, .9)], bm25=[(IPC302, .9)])
    result = await retriever.retrieve(planned("section 302 IPC parole", intent="exact_lookup", route="fast"))
    assert result.route == "search" and result.answer is None and client.calls


@pytest.mark.parametrize("route", ["refuse", "clarify"])
async def test_nothing_is_searched_when_the_plan_says_why(make, route):
    retriever, client = make()
    client.error = ConnectionError("Qdrant is not even needed")
    result = await retriever.retrieve(planned("section 302", route=route, reason="Which Act?"))
    assert result.route == route and result.gate.tier == "LOW" and result.gate.reasons == ("Which Act?",)
    assert result.evidence == [] and client.calls == []


async def test_warnings_of_the_plan_reach_the_user(make):
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, .9)])
    assert (await retriever.retrieve(planned("murder", warnings=("Not legal advice.",)))).warnings[0] == "Not legal advice."


async def test_narrower_filters_apply_only_to_the_main_search(make):
    retriever, client = make(dense=[(CASE, .9)], bm25=[(CASE, .9)], reranker=FakeReranker({"murder": .99, "accused": .98}))
    client.statutes = {"dense": [(IPC302, .9)], "bm25": [(IPC302, .9)]}
    narrow = SearchFilters(tiers=("t3", "t4"), courts=("Supreme Court of India",))
    result = await retriever.retrieve(planned("murder", intent="case_law", search_filters=narrow))
    courts = ["Supreme Court" in str(query) for _, _, query in client.calls]
    assert courts.count(True) == 2 and courts.count(False) == 2  # dense and bm25: once for judgments, once for the Acts
    assert {"sc:1:p4", "act:IPC:s302"} <= {e.anchor for e in result.evidence}


async def test_no_judgment_of_that_court_is_said(make):
    retriever, client = make()
    client.statutes = {"dense": [(IPC302, .9)], "bm25": [(IPC302, .9)]}
    narrow = SearchFilters(tiers=("t3", "t4"), courts=("High Court of Bombay",))
    result = await retriever.retrieve(planned("murder", intent="case_law", search_filters=narrow))
    assert "No judgment" in " ".join(result.warnings)


async def test_a_judgment_found_by_the_server_side_search_counts(make):
    retriever, _ = make(fused=[(CASE, .9)], flags={"fusion_location": "server"}, reranker=FakeReranker({"accused": .98}))
    result = await retriever.retrieve(planned("murder", intent="case_law", search_filters=SearchFilters(tiers=("t3",))))
    assert not any("No judgment matches" in w for w in result.warnings)


async def test_other_wordings_and_the_invented_passage_are_searched_too(make):
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, .9)])
    result = await retriever.retrieve(planned("murder", variants=("killing", "homicide"), passage="Whoever kills."))
    assert {"dense", "bm25", "dense:2", "bm25:2", "dense:3", "bm25:3", "dense:passage"} <= set(result.lists)
    assert "bm25:passage" not in result.lists  # an invented text has no exact words worth matching
    assert result.evidence[0].anchor == "act:IPC:s302"


async def test_extra_wordings_work_in_every_mode(make):
    for flags in ({"mode": "bm25"}, {"mode": "dense"}, {"fusion_location": "server"}):
        retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, .9)], fused=[(IPC302, .9)], flags=flags)
        result = await retriever.retrieve(planned("murder", variants=("killing",), passage="Whoever kills."))
        assert result.evidence[0].anchor == "act:IPC:s302"


async def test_texts_can_be_embedded_for_the_planner(make):
    retriever, _ = make()
    assert [len(v) for v in await retriever.embed_queries(["murder", "theft"])] == [384, 384]


async def test_many_texts_are_looked_up_together(make):
    """The first question that no rule can sort needs the vectors of 58 examples, and the wordings of multi-query are several texts too."""
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, 9.0)])
    retriever._embedder.embed_query = lambda text: np.full(384, len(text), dtype=np.float32)
    lookups, get = [], retriever._vectors.get
    retriever._vectors.get = lambda texts, compute: lookups.append(list(texts)) or get(texts, compute)
    vectors = await retriever.embed_queries(["one", "three", "eleven"])
    assert [int(v[0]) for v in vectors] == [3, 5, 6]  # in the order of the texts
    await retriever.retrieve(replace(plan_from_text("murder"), variants=("killing", "homicide")))
    assert lookups == [["one", "three", "eleven"], ["murder", "killing", "homicide"]]


async def test_a_question_about_the_law_shows_more_of_it_than_one_about_judgments(make, library):
    for n in range(2, 8):
        library.add(f"sc:{n}", f"sc:{n}:p1", f"murder judgment {n}", {"tier": "t3", "authority": "judgment"})
    cases = [(f"sc:{n}|sc:{n}:p1", 1 - n / 100) for n in range(2, 8)]
    for intent, count in (("conceptual", 2), ("case_law", 1)):  # only two sections are found
        retriever, client = make(dense=cases, reranker=FakeReranker({"judgment": .99, "murder": .9, "Culpable": .8}))
        client.statutes = {"dense": [(BNS103, .3), (IPC304, .2)], "bm25": []}
        result = await retriever.retrieve(planned("when is killing murder", intent=intent))
        assert sum(e.anchor.startswith("act:") and e.relation is None for e in result.evidence) == count


async def test_a_doubt_of_the_plan_caps_the_verdict(make):
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, .9)])
    for route in ("search", "fast"):
        result = await retriever.retrieve(planned("Section 302 IPC", intent="exact_lookup", route=route, doubts=("The date was not used.",)))
        assert result.route == route and result.gate.tier == "MEDIUM" and result.gate.reasons[0] == "The date was not used."


@pytest.mark.parametrize("question, reason", [("BNS equivalent of 302 IPC", "has not been verified"), ("BNS equivalent of 497 IPC", "no counterpart of IPC s. 497")])
async def test_a_searched_mapping_is_no_more_certain_than_an_instant_one(make, question, reason):
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, .9)])
    result = await retriever.retrieve(planned(question, intent="crosswalk", route="search"))
    assert result.route == "search" and result.gate.tier != "HIGH" and reason in " ".join(result.gate.reasons)


async def test_every_piece_of_evidence_has_its_citation(make):
    retriever, _ = make(dense=[(IPC302, .9), (CASE, .8)], bm25=[(IPC302, 9.)], reranker=FakeReranker({"murder": .99, "accused": .9}))
    result = await retriever.retrieve(planned("punishment for murder"))
    assert result.evidence and [e.citation for e in result.evidence] == [c.number for c in result.citations] == list(range(1, len(result.evidence) + 1))
    assert all(c.anchor == e.anchor and c.quote and c.quote.removesuffix(" \u2026") in e.text for c, e in zip(result.citations, result.evidence, strict=True))
    assert "cite" in result.timings_ms and "No source record for IPC s. 302" in " ".join(result.warnings)  # this test has no registry


async def test_an_instant_answer_is_cited_too(make):
    retriever, _ = make()
    result = await retriever.retrieve(planned("s. 302 IPC", route="fast", intent="exact_lookup"))
    assert result.route == "fast" and all(s.citations for s in result.answer.statements if s.sources)
    assert {n for s in result.answer.statements for n in s.citations} <= {c.number for c in result.citations}


# -- the epoch: what cached results depend on (Phase 6) -----------------------------------------------------------------------------

async def test_the_epoch_names_all_that_a_result_depends_on(make, settings):
    from bharat_law.ingest.ledger import stage_ledger

    retriever, client = make()
    crosswalk = CrosswalkStore(":memory:")
    retriever._crosswalk_state = crosswalk.state
    epochs = [await retriever.epoch()]
    assert await retriever.epoch() == epochs[0]
    stage_ledger(settings).mark("a@chunks_v1", "upsert", "ok")
    epochs.append(await retriever.epoch())
    crosswalk.set_verified(crosswalk.all()[0].id, verified=True, by="admin")
    epochs.append(await retriever.epoch())
    registry = settings.paths.state_dir / "documents.sqlite3"
    registry.write_bytes(b"new records")
    epochs.append(await retriever.epoch())
    retriever._today = lambda: date(2026, 12, 23)
    epochs.append(await retriever.epoch())
    assert len(set(epochs)) == len(epochs) and all(len(e) == 64 for e in epochs)
    other, _ = make(retrieval={"max_evidence": 4})
    other._crosswalk_state, other._today = retriever._crosswalk_state, retriever._today
    assert await other.epoch() not in epochs
    client.error = ConnectionError("gone")
    retriever._index = None
    with pytest.raises(RetrievalUnavailable):
        await retriever.epoch()


async def test_the_epoch_names_the_code_that_is_running(make, monkeypatch):
    """Files that change under a running program (a git pull) do not change what it computes. Its results must not pass for those of the new code."""
    monkeypatch.setattr("bharat_law.retrieval.orchestrator.code_state", lambda: "started with this")
    retriever, _ = make()
    before = await retriever.epoch()
    monkeypatch.setattr("bharat_law.retrieval.orchestrator.code_state", lambda: "pulled later")
    assert await retriever.epoch() == before
    restarted, _ = make()
    assert await restarted.epoch() != before


async def test_the_epoch_names_the_collection_behind_the_alias(make, settings):
    retriever, client = make()
    before = await retriever.epoch()
    client.aliases = [SimpleNamespace(alias_name="chunks", collection_name="chunks_v1b")]
    shutil.copy(settings.paths.chunks_dir / "v1.sqlite3", settings.paths.chunks_dir / "v1b.sqlite3")
    retriever._index = replace(retriever._index, checked_at=float("-inf"))
    assert await retriever.epoch() != before


async def test_the_epoch_names_the_index_that_is_searched(make):
    """A new graph or copy finds other neighbours, although no document changed. While Qdrant builds it, the old one still answers, and the settings already name the new one."""
    retriever, client = make()

    async def epoch() -> str:
        retriever._index = retriever._index and replace(retriever._index, checked_at=float("-inf"))
        return await retriever.epoch()

    old = await epoch()
    assert await epoch() == old
    client.status, client.hnsw = models.CollectionStatus.YELLOW, client.hnsw.model_copy(update={"m": 32})
    client.copy = quantization_config("turbo4")
    building = await epoch()
    client.status = models.CollectionStatus.GREEN
    ready = await epoch()
    client.copy = quantization_config("int8")
    assert len({old, building, ready, await epoch()}) == 4


async def test_the_epoch_does_not_wait_for_a_job_that_holds_the_ledger(make, settings):
    from bharat_law.ingest.ledger import stage_ledger

    retriever, _ = make()
    job = sqlite3.connect(stage_ledger(settings).path, isolation_level=None)
    job.execute("BEGIN EXCLUSIVE")
    with pytest.raises(sqlite3.OperationalError):
        await asyncio.wait_for(retriever.epoch(), 5)
    job.execute("ROLLBACK")
    job.close()
    assert await retriever.epoch()


async def test_a_vector_does_not_wait_behind_searches(make):
    """A reworded question needs a vector before its stored answer can be found."""
    retriever, _ = make()
    searches_end = threading.Event()
    busy = [asyncio.create_task(retriever._run(searches_end.wait)) for _ in range(4)]
    await asyncio.sleep(0)
    try:
        assert len(await asyncio.wait_for(retriever.embed_queries(["a reworded question"]), 5)) == 1
    finally:
        searches_end.set()
        await asyncio.gather(*busy)


async def test_a_result_with_something_missing_says_so(make):
    retriever, _ = make(dense=[(IPC302, .9), ("gone", .8)], bm25=[(IPC302, 9.0)])
    assert (await retriever.retrieve(plan_from_text("murder"))).partial
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, 9.0)])
    assert not (await retriever.retrieve(plan_from_text("murder"))).partial


async def test_a_question_is_embedded_once(make):
    retriever, _ = make(dense=[(IPC302, .9)], bm25=[(IPC302, 9.0)])
    asked = []
    retriever._embedder.embed_query = lambda text: asked.append(text) or np.zeros(384, dtype=np.float32)
    await retriever.embed_queries(["murder"])  # the planner, to see what the question is about
    await retriever.retrieve(plan_from_text("murder"))
    assert asked == ["murder"]


async def test_a_verified_mapping_counts_at_once(make):
    """The epoch changes at once, so the rows must be read again at once: or an answer from the old rows is kept under the new epoch."""
    crosswalk = CrosswalkStore(":memory:")
    retriever, _ = make()
    retriever._crosswalk, retriever._crosswalk_state = crosswalk.all, crosswalk.state
    question = planned("Which BNS section replaced section 302 IPC?", intent="crosswalk", route="fast")
    assert (await retriever.retrieve(question)).gate.tier == "MEDIUM"
    for row in crosswalk.for_section("IPC", "302"):
        crosswalk.set_verified(row.id, verified=True, by="admin")
    assert (await retriever.retrieve(question)).gate.tier == "HIGH"
