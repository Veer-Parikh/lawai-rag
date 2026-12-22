from __future__ import annotations

import pytest

from bharat_law.retrieval.fusion import drop_copies, rrf, weighted
from bharat_law.retrieval.types import Candidate


def cand(name: str, score: float = 1.0, *, anchor: str | None = None, doc: str = "d") -> Candidate:
    return Candidate(chunk_id=name, parent_id=f"p-{name}", anchor=anchor or name, score=score, stage="dense",
                     payload={"doc_id": doc})


def ids(candidates):
    return [c.chunk_id for c in candidates]


def test_rrf_adds_the_reciprocal_ranks():
    fused = rrf([[cand("a"), cand("b")], [cand("b"), cand("c")]], k=60)
    assert ids(fused) == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert {c.stage for c in fused} == {"fused"}


def test_rrf_ties_keep_the_order_of_the_lists():
    assert ids(rrf([[cand("a")], [cand("b")]], k=60)) == ["a", "b"]
    assert ids(rrf([[cand("b")], [cand("a")]], k=60)) == ["b", "a"]


def test_rrf_of_nothing():
    assert rrf([[], []], k=60) == []


def test_weighted_scales_each_list_before_adding():
    dense = [cand("a", 0.9), cand("b", 0.7), cand("c", 0.5)]
    bm25 = [cand("c", 30.0), cand("b", 20.0), cand("d", 10.0)]
    fused = weighted(dense, bm25, dense_weight=0.4)
    assert ids(fused) == ["c", "b", "a", "d"]
    assert [round(c.score, 3) for c in fused] == [0.6, 0.5, 0.4, 0.0]


def test_weighted_with_an_empty_or_flat_list():
    assert [round(c.score, 3) for c in weighted([cand("a", 0.8), cand("b", 0.8)], [], dense_weight=0.5)] == [0.5, 0.5]
    assert weighted([], [], dense_weight=0.5) == []


def test_only_one_source_of_the_same_provision_is_kept():
    found = [cand("ic1", anchor="act:BNS:s101", doc="indiacode:BNS"), cand("gz1", anchor="act:BNS:s101", doc="gazette:bns"),
             cand("ic2", anchor="act:BNS:s101", doc="indiacode:BNS"), cand("x", anchor="act:BNS:s103", doc="gazette:bns")]
    assert ids(drop_copies(found)) == ["ic1", "ic2", "x"]
