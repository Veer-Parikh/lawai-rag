from __future__ import annotations

import pytest

from bharat_law.core.config import Settings
from bharat_law.ingest import index
from bharat_law.ingest.documents import document_registry
from bharat_law.ingest.index import Indexer, is_part_of
from bharat_law.ingest.ledger import stage_ledger
from tests.unit.ingest.conftest import make_record


@pytest.fixture
def indexer(tmp_path, monkeypatch) -> Indexer:
    """Three documents whose points were written with an older BM25 text: nothing else changed in "same", "text" was chunked again, "gone" has no text any more."""
    settings = Settings(_env_file=None, paths={"state_dir": tmp_path, "data_dir": tmp_path})
    indexer = Indexer(None, document_registry(settings), stage_ledger(settings), None, None, settings)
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
    monkeypatch.setattr(indexer, "_ensure_collection", lambda: False)
    monkeypatch.setattr(indexer, "_wait_until_indexed", lambda: None)
    monkeypatch.setattr(index, "enable_indexing", lambda *_: None)
    monkeypatch.setattr(index, "apply_index_config", lambda *_: False)
    monkeypatch.setattr(index, "delete_documents", lambda client, collection, doc_ids: gone.extend(doc_ids))
    monkeypatch.setattr(indexer, "_upsert", lambda pending, report, *, replace: wrote.extend(r.doc_id for r, _ in pending))
    assert indexer.build(limit=1).withdrawn == 2 and wrote == ["same"] and sorted(gone) == ["gone", "text"]


def test_every_run_brings_the_index_into_line_with_the_settings(indexer, monkeypatch):
    """Before the wait: Qdrant says `green` until it is told what changed, and what is checked afterwards has to be the new index."""
    order = []
    monkeypatch.setattr(indexer, "_ensure_collection", lambda: False)
    monkeypatch.setattr(indexer, "_upsert", lambda *_, **__: order.append("upsert"))
    monkeypatch.setattr(index, "delete_documents", lambda *_: None)
    monkeypatch.setattr(index, "apply_index_config", lambda client, name, settings: order.append((name, settings is indexer.settings)))
    monkeypatch.setattr(index, "enable_indexing", lambda *_: None)
    monkeypatch.setattr(indexer, "_wait_until_indexed", lambda: order.append("wait"))
    indexer.build()
    assert order == ["upsert", ("chunks_v1", True), "wait"]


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
