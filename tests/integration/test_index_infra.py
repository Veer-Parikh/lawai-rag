"""The indexer against a real Qdrant, on throwaway collections and aliases."""
from __future__ import annotations

import hashlib
import uuid

import numpy as np
import pytest
from qdrant_client import models

from bharat_law.core.config import Settings
from bharat_law.ingest import index
from bharat_law.ingest.chunk import chunk_all
from bharat_law.ingest.documents import document_registry
from bharat_law.ingest.embed import embed_all
from bharat_law.ingest.index import Indexer, VerificationFailed
from bharat_law.ingest.ledger import stage_ledger
from bharat_law.ingest.parent_store import parent_store
from bharat_law.ingest.vector_store import vector_store
from bharat_law.retrieval.qdrant_store import BM25, DENSE, bm25_document, make_sync_client, payload_schema
from tests.unit.ingest.conftest import make_record

pytestmark = pytest.mark.infra

IPC = "\n".join(["CHAPTER XVI\nOF OFFENCES AFFECTING THE HUMAN BODY", *(
    f"{n}. {heading}.—Whoever {act} shall be punished under this section." for n, heading, act in [
        (299, "Culpable homicide", "causes death"), (300, "Murder", "commits murder"),
        (301, "Culpable homicide of another", "causes the death of another"), (302, "Punishment for murder", "commits murder"),
        (303, "Murder by life-convict", "being under sentence commits murder"),
        (304, "Punishment for culpable homicide", "commits culpable homicide")])])
BNS = "\n".join(f"{n}. Doing an act.—(1) Whoever does the act.\n(2) Whoever in a group does it." for n in range(101, 108))


def fake_vector(text: str) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
    v = np.random.default_rng(seed).normal(size=384).astype(np.float32)
    return v / np.linalg.norm(v)


class Pipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry, self.ledger = document_registry(settings), stage_ledger(settings)
        self.store, self.vectors = parent_store(settings), vector_store(settings)
        self.client = make_sync_client(settings)
        self.indexer = Indexer(self.client, self.registry, self.ledger, self.store, self.vectors, settings)

    def add(self, doc_id: str, text: str, sha: str = "a", **extra) -> None:
        name = f"{doc_id.replace(':', '_')}.txt"
        folder = self.settings.paths.normalized_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8", newline="")
        self.registry.upsert(make_record(doc_id, sha256=sha * 64, **extra))
        self.registry.set_normalized(doc_id, text_path=name, status="ok", page_count=1)
        chunk_all(self.registry, self.ledger, self.store, self.settings, count_tokens=lambda ts: [len(t.split()) for t in ts])
        embed_all(self.registry, self.ledger, self.store, self.vectors, self.settings,
                  run=lambda batches: (np.stack([fake_vector(t) for t in b]) for b in batches))

    def bm25(self, query: str, flt: models.Filter | None = None) -> list[str]:
        hits = self.client.query_points(self.indexer.collection, query=bm25_document(query), using=BM25, limit=20,
                                        query_filter=flt).points
        return [h.payload["anchor"] for h in hits]

    def close(self) -> None:
        self.client.delete_collection(self.indexer.collection)
        self.client.close()
        self.store.close()
        self.vectors.close()


def _settings(tmp_path, **index) -> Settings:
    return Settings(_env_file=None, paths={"state_dir": tmp_path / "state", "data_dir": tmp_path / "data"},
                    tracing={"enabled": False}, index={"alias": f"test_{uuid.uuid4().hex[:8]}", **index})


def _build(tmp_path) -> Pipeline:
    settings = _settings(tmp_path)
    p = Pipeline(settings)
    p.add("indiacode:IPC", IPC)
    p.add("indiacode:BNS", BNS)
    p.indexer.poll_s = 0.1
    p.report = p.indexer.build()
    return p


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    """One index for the tests that only read it."""
    p = _build(tmp_path_factory.mktemp("shared"))
    yield p
    p.close()


@pytest.fixture
def built(tmp_path):
    """A fresh index for a test that changes it."""
    p = _build(tmp_path)
    yield p
    p.close()


def test_section_302_ipc_ranks_first(shared):
    for query in ("Section 302 IPC", "u/s 302 I.P.C.", "302 Indian Penal Code"):
        assert shared.bm25(query)[0] == "act:IPC:s302"
    assert shared.bm25("section 304 IPC")[0] == "act:IPC:s304"
    assert shared.bm25("BNS 103(2)")[0] == "act:BNS:s103(2)"


def test_dense_and_sparse_on_the_same_point(shared):
    chunk = shared.store.by_anchor("act:IPC:s302")[0]
    point = shared.client.retrieve(shared.indexer.collection, [chunk.chunk_id], with_vectors=True)[0]
    assert np.allclose(point.vector[DENSE], fake_vector(chunk.embed_text), atol=1e-5) and point.vector[BM25].indices
    assert point.payload["act_code"] == "IPC" and not any("murder" in str(v) for v in point.payload.values())


def test_payload_indexes_exist_and_hnsw_is_enabled(shared):
    info = shared.client.get_collection(shared.indexer.collection)
    assert set(payload_schema()) <= set(info.payload_schema)
    assert info.config.optimizer_config.indexing_threshold == 10_000
    assert info.config.metadata["embedder"] == "bge-small-en-v1.5"


def test_temporal_filter_excludes_106_2(shared):
    def in_force(day):
        return models.Filter(
            must=[models.FieldCondition(key="effective_from", range=models.DatetimeRange(lte=day)),
                  models.Filter(should=[models.IsEmptyCondition(is_empty=models.PayloadField(key="effective_to")),
                                        models.FieldCondition(key="effective_to", range=models.DatetimeRange(gt=day))])])

    today = set(shared.bm25("whoever", in_force("2026-01-01")))
    assert "act:BNS:s106(1)" in today and "act:BNS:s106(2)" not in today
    assert not any(a.startswith("act:IPC") for a in today)
    assert all(a.startswith("act:IPC") for a in shared.bm25("whoever", in_force("2024-06-30")))


def test_verified_collection_is_published(shared):
    assert shared.indexer.swap_alias() == []
    assert shared.client.count(shared.settings.index.alias).count == shared.report.points


def test_rerun_upserts_nothing(shared):
    again = shared.indexer.build()
    assert (again.documents, again.points, again.unchanged) == (0, 0, 2)


def test_reindexing_a_changed_document_removes_stale_points(built):
    before = built.store.chunk_count("indiacode:IPC")
    built.add("indiacode:IPC", IPC.replace("303. Murder by life-convict.—Whoever being under sentence commits murder shall be "
                                           "punished under this section.\n", ""), sha="b")
    report = built.indexer.build()
    assert report.documents == 1 and built.store.chunk_count("indiacode:IPC") == before - 1
    assert "act:IPC:s303" not in built.bm25("section 303 IPC") and built.indexer.verify() == []


def test_points_of_an_interrupted_upload_are_replaced(built):
    # A run that died after upserting but before the ledger row was written, then the text changed.
    built.ledger.forget("upsert", f"indiacode:IPC@{built.indexer.collection}")
    built.add("indiacode:IPC", IPC.replace("302. Punishment for murder", "302. Penalty for murder"), sha="b")
    built.indexer.build()
    assert built.indexer.verify() == []


def test_a_bulk_write_leaves_building_switched_on(built, monkeypatch):
    """Above `_BULK_POINTS` the graph waits for the end of the upload."""
    def threshold() -> int:
        return built.client.get_collection(built.indexer.collection).config.optimizer_config.indexing_threshold

    monkeypatch.setattr(index, "_BULK_POINTS", 0)
    upsert, during = built.indexer._upsert_group, []
    monkeypatch.setattr(built.indexer, "_upsert_group", lambda *args, **options: (during.append(threshold()), upsert(*args, **options)))
    built.add("indiacode:IPC", IPC.replace("302. Punishment for murder", "302. Penalty for murder"), sha="b")
    assert built.indexer.build().documents == 1 and built.indexer.verify() == []
    assert during == [0] and threshold() == 10_000


def test_new_settings_reach_the_collection_with_the_next_run(built):
    """Nothing has to be written for it. The alias stays where it is, and every check passes with the new index."""
    assert built.indexer.swap_alias() == []
    before = built.client.get_collection(built.indexer.collection).config
    assert (before.hnsw_config.m, before.quantization_config.turbo.bits) == (32, models.TurboQuantBitSize.BITS4)
    built.indexer.settings = built.settings.model_copy(update={"index": built.settings.index.model_copy(update={"hnsw_m": 8}),
                                                               "flags": built.settings.flags.model_validate({"index": {"quantization": "int8"}})})
    report = built.indexer.build()
    assert (report.points, report.withdrawn, built.indexer.swap_alias()) == (0, 0, [])
    after = built.client.get_collection(built.indexer.collection).config
    assert (after.hnsw_config.m, after.quantization_config.scalar.type) == (8, models.ScalarType.INT8)
    assert built.bm25("section 302 ipc")[0] == "act:IPC:s302"


def test_alias_is_not_swapped_when_verification_fails(built):
    built.client.delete(built.indexer.collection, points_selector=[built.store.by_anchor("act:IPC:s302")[0].chunk_id])
    problems = built.indexer.swap_alias()
    assert any("expected" in p for p in problems) and any("302" in p for p in problems)
    assert not any(a.alias_name == built.settings.index.alias for a in built.client.get_aliases().aliases)


def test_incremental_document_is_searchable(built):
    built.add("indiacode:pocso-act-2012", "\n".join(f"{n}. Assault {n}.—Whoever commits it." for n in range(1, 8)), tier="t1")
    report = built.indexer.upsert_incremental(["indiacode:pocso-act-2012"])
    assert report.documents == 1 and "act:pocso-act-2012:s4" in built.bm25("assault 4")


def test_documents_without_vectors_wait(built):
    built.ledger.mark("lci:report-1@v1", "chunk", "ok", sha256="x")
    built.registry.upsert(make_record("lci:report-1"))
    assert built.indexer.build().waiting_for_vectors == 1


def test_another_embedding_model_is_refused(shared, monkeypatch):
    monkeypatch.setattr("bharat_law.ingest.index.collection_embedder", lambda *a: "other-model")
    with pytest.raises(ValueError, match="other-model"):
        shared.indexer.build()


def test_a_deleted_collection_is_rebuilt_in_full(built):
    built.client.delete_collection(built.indexer.collection)
    assert built.indexer.build().documents == 2 and built.indexer.verify() == []


def test_parallel_uploads_keep_each_text_with_its_own_point(tmp_path):
    # The client's local inference step shares one buffer between threads: it swapped texts between points, or crashed.
    p = Pipeline(_settings(tmp_path, upsert_batch=8, upsert_workers=4))
    try:
        numbers = range(1, 401)
        p.add("indiacode:IPC", "\n".join(f"{n}. Heading.—Whoever does zq{n}zq shall be punished." for n in numbers))
        p.indexer.build()
        found = p.client.query_batch_points(p.indexer.collection, requests=[
            models.QueryRequest(query=bm25_document(f"zq{n}zq"), using=BM25, limit=2, with_payload=True) for n in numbers])
        assert [[h.payload["anchor"] for h in r.points] for r in found] == [[f"act:IPC:s{n}"] for n in numbers]
    finally:
        p.close()


def test_a_document_that_lost_its_text_leaves_the_index(built):
    built.registry.upsert(make_record("indiacode:BNS", sha256="b" * 64))
    built.registry.set_normalized("indiacode:BNS", text_path=None, status="needs_ocr", page_count=1)
    chunk_all(built.registry, built.ledger, built.store, built.settings, count_tokens=lambda ts: [len(t.split()) for t in ts])
    assert built.indexer.build().withdrawn == 1
    assert not any(a.startswith("act:BNS") for a in built.bm25("whoever")) and built.indexer.verify() == []


@pytest.mark.parametrize("part,documents", [({"tier": "t1"}, 0), ({"tier": "t0", "limit": 1}, 1), ({"limit": 1}, 1)])
def test_a_run_for_a_part_leaves_the_others_in_the_index(built, monkeypatch, part, documents):
    """Every mark is another one after a change of the BM25 text: that is a reason to write points again, not to delete them."""
    points = built.client.count(built.indexer.collection).count
    monkeypatch.setattr(index, "BM25_VERSION", "v5")
    report = built.indexer.build(**part)
    assert (report.documents, report.withdrawn) == (documents, 0) and built.client.count(built.indexer.collection).count == points
    assert built.indexer.build().documents == 2 - documents and built.indexer.verify() == []


def test_a_changed_text_that_a_limit_leaves_over_is_withdrawn(built):
    built.add("indiacode:IPC", IPC.replace("commits murder", "commits a murder"), sha="b")
    built.ledger.forget("upsert", f"indiacode:BNS@{built.indexer.collection}")  # comes first, and takes the only place
    assert built.indexer.build(limit=1).withdrawn == 1
    assert not any(a.startswith("act:IPC") for a in built.bm25("whoever commits murder"))
    assert built.indexer.build().documents == 1 and built.indexer.verify() == []


def test_a_run_for_one_tier_withdraws_what_changed_there(built):
    built.registry.upsert(make_record("indiacode:BNS", sha256="b" * 64))
    built.registry.set_normalized("indiacode:BNS", text_path=None, status="needs_ocr", page_count=1)
    chunk_all(built.registry, built.ledger, built.store, built.settings, count_tokens=lambda ts: [len(t.split()) for t in ts])
    assert built.indexer.build(tier="t1").withdrawn == 0
    assert built.indexer.build(tier="t0").withdrawn == 1


def test_missing_vectors_stop_the_upload_before_anything_is_deleted(built, monkeypatch):
    points = built.client.count(built.indexer.collection).count
    built.ledger.forget("upsert", f"indiacode:IPC@{built.indexer.collection}")
    monkeypatch.setattr(built.vectors, "get", lambda hashes: {})
    with pytest.raises(VerificationFailed, match="indiacode:IPC"):
        built.indexer.build()
    assert built.client.count(built.indexer.collection).count == points


def test_an_act_that_failed_to_chunk_blocks_publishing(built):
    built.registry.upsert(make_record("indiacode:IEA"))
    built.registry.set_normalized("indiacode:IEA", text_path="gone.txt", status="ok", page_count=1)
    assert any("indiacode:IEA" in p for p in built.indexer.swap_alias())


def test_an_incomplete_collection_does_not_replace_the_live_one(built):
    assert built.indexer.swap_alias() == []
    built.indexer.collection = f"{built.settings.index.alias}_v2"
    try:
        built.indexer.build(limit=1)
        assert any("keeps serving" in p for p in built.indexer.swap_alias())
    finally:
        built.client.delete_collection(built.indexer.collection)
        built.indexer.collection = f"{built.settings.index.alias}_v1"
