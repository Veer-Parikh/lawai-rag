from __future__ import annotations

import sqlite3

import pytest

from bharat_law.ingest.models import Chunk, Parent
from bharat_law.ingest.parent_store import ParentStore


def _parent(n: int, doc: str = "d1") -> Parent:
    return Parent(parent_id=f"{doc}-p{n}", doc_id=doc, anchor=f"act:X:s{n}", title=f"Section {n}", text=f"body {n}",
                  token_count=2)


def _chunk(n: int, doc: str = "d1", header: str = "X Act") -> Chunk:
    return Chunk(chunk_id=f"{doc}-c{n}", parent_id=f"{doc}-p{n}", doc_id=doc, anchor=f"act:X:s{n}", kind="section", seq=n,
                 header=header, text=f"body {n}", token_count=2, chunker="test-v1", corpus_version="v1",
                 payload={"tier": "t0", "cited_sections": ["act:IPC:s302"]})


@pytest.fixture
def store(tmp_path):
    s = ParentStore(tmp_path / "chunks" / "v1.sqlite3")
    yield s
    s.close()


def test_round_trip(store):
    store.replace_document("d1", [_parent(1)], [_chunk(1)])
    assert store.chunks_for("d1") == [_chunk(1)]
    assert store.get_parents(["d1-p1"]) == [_parent(1)]
    assert store.counts() == {"documents": 1, "parents": 1, "chunks": 1}


def test_replace_document_removes_the_old_chunks(store):
    store.replace_document("d1", [_parent(1), _parent(2)], [_chunk(1), _chunk(2)])
    store.replace_document("d2", [_parent(1, "d2")], [_chunk(1, "d2")])
    store.replace_document("d1", [_parent(3)], [_chunk(3)])
    assert [c.anchor for c in store.chunks_for("d1")] == ["act:X:s3"]
    assert store.counts() == {"documents": 2, "parents": 2, "chunks": 2}


def test_get_parents_keeps_the_requested_order(store):
    store.replace_document("d1", [_parent(1), _parent(2), _parent(3)], [_chunk(1)])
    assert [p.parent_id for p in store.get_parents(["d1-p3", "missing", "d1-p1"])] == ["d1-p3", "d1-p1"]


def test_by_anchor_returns_every_document_with_that_anchor(store):
    store.replace_document("d1", [_parent(1)], [_chunk(1)])
    store.replace_document("d2", [_parent(1, "d2")], [_chunk(1, "d2")])
    assert {p.doc_id for p in store.by_anchor("act:X:s1")} == {"d1", "d2"}


def test_failed_replace_leaves_the_old_rows(store):
    store.replace_document("d1", [_parent(1)], [_chunk(1)])
    with pytest.raises(sqlite3.IntegrityError):
        store.replace_document("d1", [_parent(2)], [_chunk(2), _chunk(2)])  # duplicate chunk id
    assert [c.anchor for c in store.chunks_for("d1")] == ["act:X:s1"]


def test_embed_text_has_the_header_when_present():
    assert _chunk(1).embed_text == "X Act\nbody 1"
    assert _chunk(1, header="").embed_text == "body 1"
    assert _chunk(1).text_hash != _chunk(1, header="").text_hash


def test_chunks_and_parents_by_id_and_anchor(tmp_path):
    from bharat_law.ingest.models import Chunk, Parent

    path = tmp_path / "v1.sqlite3"
    store = ParentStore(path)
    for doc in ("gazette:x", "indiacode:X"):
        parent = Parent(f"p-{doc}", doc, "act:X:s1", "Section 1", "text", 1)
        chunk = Chunk(f"c-{doc}", f"p-{doc}", doc, "act:X:s1(1)", "subsection", 0, "", doc, 1, "t", "v1", {"tier": "t0"})
        store.replace_document(doc, [parent], [chunk])
    store.close()

    reader = ParentStore(path, read_only=True)
    found = reader.get_chunks(["c-indiacode:X", "unknown"])
    assert [c.text for c in found.values()] == ["indiacode:X"]
    assert found["c-indiacode:X"].payload == {"tier": "t0"}
    by_anchor = reader.parents_by_anchor(["act:X:s1", "act:X:s2"])
    assert sorted(p.doc_id for p in by_anchor["act:X:s1"]) == ["gazette:x", "indiacode:X"]
    assert "act:X:s2" not in by_anchor
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.replace_document("gazette:x", [], [])
    reader.close()


def test_read_only_never_creates_an_empty_store(tmp_path):
    with pytest.raises(FileNotFoundError):
        ParentStore(tmp_path / "missing.sqlite3", read_only=True)
    assert not (tmp_path / "missing.sqlite3").exists()


def test_threads_can_read_at_the_same_time(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from bharat_law.ingest.models import Chunk, Parent

    writer = ParentStore(tmp_path / "many.sqlite3")
    parents = [Parent(f"p{n}", "d", f"act:X:s{n}", "t", f"text {n}", 1) for n in range(20)]
    writer.replace_document("d", parents, [Chunk(f"c{n}", f"p{n}", "d", f"act:X:s{n}", "x", n, "", f"text {n}", 1, "t", "v1",
                                                 {"n": n}) for n in range(20)])
    writer.close()
    store = ParentStore(tmp_path / "many.sqlite3", read_only=True)

    def read(turn: int) -> bool:
        n = turn % 20
        parent, = store.get_parents([f"p{n}"])
        return (parent.text, store.parent_payload(parent), [c.text for c in store.chunks_of(parent)]) == (
            f"text {n}", {"n": n}, [f"text {n}"])
    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(read, range(4000)))
    store.close()
