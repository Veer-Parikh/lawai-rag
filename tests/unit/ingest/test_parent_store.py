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
