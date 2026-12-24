from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from qdrant_client import models

from bharat_law.core.config import Settings
from bharat_law.ingest import index
from bharat_law.ingest.documents import document_registry
from bharat_law.ingest.index import Indexer, is_part_of
from bharat_law.ingest.ledger import stage_ledger
from bharat_law.retrieval.qdrant_store import payload_schema
from tests.unit.ingest.conftest import make_record


@pytest.fixture
def indexer(tmp_path, monkeypatch) -> Indexer:
    """Three documents of 10 points each, written with an older BM25 text: nothing else changed in "same", "text" was chunked again, "gone" has no text any more."""
    settings = Settings(_env_file=None, paths={"state_dir": tmp_path, "data_dir": tmp_path})
    indexer = Indexer(None, document_registry(settings), stage_ledger(settings), None, None, settings)
    indexer.store = SimpleNamespace(chunk_count=lambda doc_id: 10)
    version, model = settings.index.corpus_version, settings.flags.embedder.model
    for doc_id in ("same", "text", "gone"):
        indexer.registry.upsert(make_record(doc_id, tier="t1" if doc_id == "gone" else "t0"))
        indexer.ledger.mark(f"{doc_id}@{indexer.collection}", "upsert", "ok", sha256=indexer._mark(doc_id, "v3"))
    for doc_id, mark in (("same", "same"), ("text", "new text")):
        indexer.ledger.mark(f"{doc_id}@{version}", "chunk", "ok", sha256=mark)
        indexer.ledger.mark(f"{doc_id}@{version}@{model}", "embed", "ok", sha256=mark)
    monkeypatch.setattr(index, "BM25_VERSION", "v5")
    return indexer


@pytest.mark.parametrize(("written", "within", "stale"), [
    (set(), None, ["gone", "text"]), ({"text"}, None, ["gone"]), ({"same"}, {"same", "text"}, ["text"]), (set(), {"gone"}, ["gone"]),
])
def test_only_points_of_a_text_that_changed_are_withdrawn(indexer, written, within, stale):
    """Another BM25 text is a reason to write points again. Another text of the document is a reason to delete them, if this run does not write them (R2)."""
    assert sorted(indexer._stale(written, within)) == stale


def test_what_a_limit_leaves_over_is_not_taken_for_written(indexer, monkeypatch):
    gone, wrote = [], []
    indexer.client = SimpleNamespace(count=lambda *_, **__: SimpleNamespace(count=30))
    monkeypatch.setattr(indexer, "_ensure_collection", lambda: False)
    monkeypatch.setattr(indexer, "_wait_until_indexed", lambda: None)
    monkeypatch.setattr(index, "enable_indexing", lambda *_: None)
    monkeypatch.setattr(index, "apply_index_config", lambda *_: False)
    monkeypatch.setattr(index, "delete_documents", lambda client, collection, doc_ids: gone.extend(doc_ids))
    monkeypatch.setattr(indexer, "_upsert", lambda pending, report, *, replace: wrote.extend(r.doc_id for r, _ in pending))
    assert indexer.build(limit=1).withdrawn == 2 and wrote == ["same"] and sorted(gone) == ["gone", "text"]


@pytest.fixture
def writing(indexer, monkeypatch) -> list[str]:
    """What a run does to building graphs, in order."""
    calls: list[str] = []
    indexer.client = SimpleNamespace(count=lambda *_, **__: SimpleNamespace(count=30))
    monkeypatch.setattr(indexer, "_ensure_collection", lambda: False)
    monkeypatch.setattr(indexer, "_wait_until_indexed", lambda: calls.append("wait"))
    monkeypatch.setattr(indexer, "_upsert", lambda *_, **__: calls.append("upsert"))
    monkeypatch.setattr(index, "delete_documents", lambda *_: None)
    monkeypatch.setattr(index, "apply_index_config", lambda *_: False)
    monkeypatch.setattr(index, "enable_indexing", lambda *_: calls.append("on"))
    monkeypatch.setattr(index, "defer_indexing", lambda *_: calls.append("off"))
    return calls


@pytest.mark.parametrize(("bulk", "calls"), [(20, ["upsert", "on", "wait"]), (19, ["off", "upsert", "on", "wait"])])
def test_graphs_are_built_once_after_many_points(indexer, writing, monkeypatch, bulk, calls):
    """Else Qdrant builds them again and again while the points arrive: the rewrite of the corpus fell to 120 points/s."""
    monkeypatch.setattr(index, "_BULK_POINTS", bulk)  # the two documents with vectors have 20
    indexer.build()
    assert writing == calls


@pytest.mark.parametrize("error", [ConnectionError, KeyboardInterrupt])
def test_a_run_that_stops_leaves_building_switched_on(indexer, writing, monkeypatch, error):
    def stops(*_, **__):
        raise error

    monkeypatch.setattr(index, "_BULK_POINTS", 0)
    monkeypatch.setattr(indexer, "_upsert", stops)
    with pytest.raises(error):
        indexer.build()
    assert writing == ["off", "on"]


def test_every_run_brings_the_index_into_line_with_the_settings(indexer, monkeypatch):
    """Before the wait: Qdrant says `green` until it is told what changed, and what is checked afterwards has to be the new index."""
    order = []
    indexer.client = SimpleNamespace(count=lambda *_, **__: SimpleNamespace(count=30))
    monkeypatch.setattr(indexer, "_ensure_collection", lambda: False)
    monkeypatch.setattr(indexer, "_upsert", lambda *_, **__: order.append("upsert"))
    monkeypatch.setattr(index, "delete_documents", lambda *_: None)
    monkeypatch.setattr(index, "apply_index_config", lambda client, name, settings: order.append((name, settings is indexer.settings)))
    monkeypatch.setattr(index, "enable_indexing", lambda *_: None)
    monkeypatch.setattr(indexer, "_wait_until_indexed", lambda: order.append("wait"))
    indexer.build()
    assert order == ["upsert", ("chunks_v1", True), "wait"]


@pytest.mark.parametrize("known", [0, 3])
def test_the_index_is_left_alone_if_the_ledger_does_not_know_it(indexer, writing, monkeypatch, known):
    """A checkout without `.env` has an empty ledger, or that of a small sample, but finds the live collection. It would rebuild that for half an hour, or mix the sample in."""
    monkeypatch.setattr(index, "apply_index_config", lambda *_: writing.append("index"))
    monkeypatch.setattr(index, "delete_documents", lambda *_: writing.append("delete"))
    if not known:
        indexer.ledger.forget("upsert", f"@{indexer.collection}")
    indexer.client = SimpleNamespace(count=lambda *_, **__: SimpleNamespace(count=1_700_000))
    with pytest.raises(ValueError, match=f"knows {10 * known} of the 1700000 points"):
        indexer.build()
    assert writing == []


def test_a_first_run_that_was_killed_early_goes_on(indexer, writing):
    """Its first points are there, but the ledger does not know them yet."""
    indexer.ledger.forget("upsert", f"@{indexer.collection}")
    indexer.client = SimpleNamespace(count=lambda *_, **__: SimpleNamespace(count=2_000))
    indexer.build()
    assert writing == ["upsert", "on", "wait"]


def test_a_rebuild_that_a_restart_stopped_goes_on(indexer, monkeypatch):
    """After a restart Qdrant is `grey`: it waits for any change before it goes on, so that a crash does not repeat itself."""
    states = [models.CollectionStatus.YELLOW, models.CollectionStatus.GREY]
    monkeypatch.setattr(index, "enable_indexing", lambda *_: states.extend([models.CollectionStatus.YELLOW, *[models.CollectionStatus.GREEN] * 3]))
    indexer.client = SimpleNamespace(get_collection=lambda _: SimpleNamespace(status=states.pop(0)))
    indexer.poll_s = 0
    indexer._wait_until_indexed()
    assert states == []


@pytest.mark.parametrize(("graph", "problems"), [(True, []), (False, ["vectors without a graph: only 7 are indexed, BM25 included, of 30 points"])])
def test_a_collection_without_a_graph_is_not_published(indexer, monkeypatch, graph, problems):
    """Qdrant says `green` when there is nothing left to do, also when it was told to build no graph."""
    for doc_id, mark in (("same", "same"), ("text", "new text")):
        indexer.ledger.mark(f"{doc_id}@{indexer.collection}", "upsert", "ok", sha256=indexer._mark(mark))
    indexer.registry.set_normalized("gone", text_path=None, status="failed", page_count=0)
    info = SimpleNamespace(payload_schema=payload_schema(), indexed_vectors_count=7)
    indexer.client = SimpleNamespace(count=lambda *_, **__: SimpleNamespace(count=30), get_collection=lambda _: info,
                                     get_aliases=lambda: SimpleNamespace(aliases=[]))
    monkeypatch.setattr(indexer, "_check_dense", lambda _: [])
    monkeypatch.setattr(indexer, "_check_reference", lambda *_: [])
    monkeypatch.setattr(index, "has_graph", lambda seen, points: graph and (seen, points) == (info, 30))
    assert indexer.verify() == problems


def test_a_vector_is_looked_for_as_the_product_searches(indexer):
    """With int8 and no rescoring the scores are approximate, and a good index fails by chance."""
    sent = []

    def query_points(collection, **query):
        sent.append(query)
        return SimpleNamespace(points=[SimpleNamespace(id="c1", score=1.0)])

    indexer.settings = indexer.settings.model_copy(update={"flags": indexer.settings.flags.model_validate({"index": {"quantization": "int8"}})})
    indexer.client = SimpleNamespace(query_points=query_points)
    indexer.store = SimpleNamespace(chunks_for=lambda doc_id: [SimpleNamespace(chunk_id="c1", text_hash="h", token_count=9)])
    indexer.vectors = SimpleNamespace(get=lambda hashes: {"h": np.ones(384)})
    assert indexer._check_dense("same") == []
    assert sent[0]["search_params"].quantization.rescore is True


@pytest.mark.parametrize(("found", "wanted", "expected"), [
    ("act:IEA:s65B", "act:IEA:s65B", True),
    ("act:IEA:s65B(5):expl1", "act:IEA:s65B", True),
    ("act:BNS:s103(2):prov1", "act:BNS:s103(2)", True),
    ("act:IPC:s300:exc1", "act:IPC:s300", True),
    ("act:IEA:s65A", "act:IEA:s65B", False),
    ("act:IEA:s65B", "act:IEA:s65", False),
    ("act:IPC:s304A", "act:IPC:s304", False),
    ("act:BNS:s103(1)", "act:BNS:s103(2)", False),
    ("act:BNS:s103(2)", "act:IPC:s103(2)", False),
    ("nothing", "act:IPC:s302", False),
])
def test_a_reference_is_met_by_the_provision_or_a_part_of_it(found, wanted, expected):
    assert is_part_of(found, wanted) is expected
