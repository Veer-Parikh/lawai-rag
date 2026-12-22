from __future__ import annotations

import numpy as np
import pytest

from bharat_law.ingest.embed import embed_all, priority
from bharat_law.ingest.models import Chunk, Parent
from bharat_law.ingest.parent_store import parent_store
from bharat_law.ingest.vector_store import VectorStore, vector_store
from tests.unit.ingest.conftest import make_record


class FakeModel:
    def __init__(self):
        self.texts: list[str] = []

    def __call__(self, batches):
        for texts in batches:
            self.texts += texts
            yield np.full((len(texts), 384), len(self.texts), dtype=np.float32)


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def add(settings, registry, ledger):
    def _add(doc_id, texts, version="v1", mark="m1", **extra):
        registry.upsert(make_record(doc_id, **extra))
        store = parent_store(settings, version)
        store.replace_document(doc_id, [Parent(f"{doc_id}-p", doc_id, "a", "t", "x", 1)], [
            Chunk(f"{doc_id}-{i}", f"{doc_id}-p", doc_id, "a", "body", i, "", t, len(t.split()), "test-v1", version)
            for i, t in enumerate(texts)])
        store.close()
        ledger.mark(f"{doc_id}@{version}", "chunk", "ok", sha256=mark)
    return _add


@pytest.fixture
def run(settings, registry, ledger, model):
    def _run(version="v1", **kwargs):
        config = settings.model_copy(update={"index": settings.index.model_copy(update={"corpus_version": version})})
        store, vectors = parent_store(config), vector_store(config)
        try:
            return embed_all(registry, ledger, store, vectors, config, **{"run": model, **kwargs})
        finally:
            store.close()
            vectors.close()
    return _run


def test_rerun_embeds_nothing(add, run, model):
    add("d1", ["murder", "theft"])
    first = run()
    assert (first.documents, first.embedded, first.reused) == (1, 2, 0)
    assert run().documents == 0 and len(model.texts) == 2


def test_rechunked_document_embeds_only_new_text(add, run, model):
    add("d1", ["murder", "theft"])
    run()
    add("d1", ["murder", "arson"], mark="m2")
    report = run()
    assert (report.embedded, report.reused) == (1, 1) and model.texts[-1] == "arson"


def test_unchanged_text_is_reused_across_corpus_versions(add, run, model):
    add("d1", ["murder"])
    run()
    add("d1", ["murder"], version="v2")
    assert run("v2").reused == 1 and len(model.texts) == 1


def test_priority_puts_criminal_judgments_first():
    judgment = {"tier": "t3", "authority": "judgment", "doc_type": "judgment"}
    old = make_record("sc:old", decision_date="1965-01-01", cited_sections=("act:IPC:s302",), **judgment)
    new = make_record("sc:new", decision_date="2020-01-01", cited_sections=("act:BNS:s103(1)",), **judgment)
    tax = make_record("sc:tax", decision_date="2024-01-01", cited_sections=("act:COI:a14",), **judgment)
    act = make_record("indiacode:IPC")
    assert sorted([tax, old, act, new], key=priority) == [act, new, old, tax]


def test_time_budget_stops_between_groups(add, run, monkeypatch):
    monkeypatch.setattr("bharat_law.ingest.embed._GROUP_CHUNKS", 1)
    for n in range(3):
        add(f"d{n}", [f"text {n}"])
    ticks = iter([0, 0, 30, 61, 61])  # start, group 1, after it, group 2 (over budget), end
    report = run(max_minutes=1, clock=lambda: next(ticks))
    assert (report.documents, report.remaining_documents, report.stopped) == (1, 2, "time")
    assert run().documents == 2


def test_document_is_done_only_when_all_vectors_exist(add, run, ledger, model):
    add("d1", ["murder"])

    def crash(batches):
        raise RuntimeError("worker died")
        yield

    with pytest.raises(RuntimeError):
        run(run=crash)
    assert ledger.done_keys("embed") == {}
    assert run().embedded == 1


def test_wrong_shape_is_rejected(tmp_path):
    store = VectorStore(tmp_path / "v.sqlite3", 3)
    with pytest.raises(ValueError, match="expected"):
        store.put(["a"], np.zeros((1, 4), dtype=np.float32))
    store.put(["a", "b"], np.eye(3, dtype=np.float32)[:2])
    assert np.array_equal(store.get(["b"])["b"], [0, 1, 0]) and store.missing(["c", "a", "c"]) == ["c"]
    store.close()
