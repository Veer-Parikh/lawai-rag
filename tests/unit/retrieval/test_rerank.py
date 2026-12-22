from __future__ import annotations

import math

import numpy as np
import pytest

from bharat_law.core.config import Settings
from bharat_law.retrieval.rerank import RERANKERS, Reranker, can_skip, reranker_spec
from bharat_law.retrieval.types import Candidate

SPEC = RERANKERS["ms-marco-MiniLM-L-6-v2"]


class FakeTokenizer:
    def encode_pairs(self, query, texts):
        width = max(len(t) for t in texts)
        ids = np.array([[len(t)] * width for t in texts], dtype=np.int64)
        return {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}


class FakeSession:
    """The logit is the text's length, so every score is known."""

    def __init__(self, inputs=("input_ids", "attention_mask", "token_type_ids")):
        self.inputs, self.batches = inputs, []

    def get_inputs(self):
        return [type("Input", (), {"name": n})() for n in self.inputs]

    def run(self, _outputs, feed):
        assert set(feed) == set(self.inputs)
        self.batches.append(len(feed["input_ids"]))
        return [feed["input_ids"][:, :1].astype(np.float32)]


def test_scores_come_back_in_the_order_of_the_texts():
    session = FakeSession()
    scores = Reranker(SPEC, session, FakeTokenizer(), batch_size=2).score("q", ["aaa", "a", "aa"])
    assert scores == pytest.approx([1 / (1 + math.exp(-n)) for n in (3, 1, 2)])
    assert session.batches == [2, 1]


def test_a_model_without_token_types_gets_none():
    session = FakeSession(inputs=("input_ids", "attention_mask"))
    assert len(Reranker(SPEC, session, FakeTokenizer(), batch_size=8).score("q", ["a"])) == 1


def test_nothing_to_score():
    assert Reranker(SPEC, FakeSession(), FakeTokenizer(), batch_size=8).score("q", []) == []


def test_unknown_reranker_is_refused():
    with pytest.raises(ValueError, match="unknown reranker"):
        reranker_spec(Settings(_env_file=None, flags={"reranker": {"model": "nope"}}))


def cand(parent: str, score: float) -> Candidate:
    return Candidate(chunk_id=f"{parent}{score}", parent_id=parent, anchor=f"act:IPC:s{parent}(1)", score=score, stage="x",
                     payload={"act_code": "IPC", "section": parent})


@pytest.mark.parametrize(("dense", "bm25", "expected"), [
    ([cand("302", .9)], [cand("302", 20.0), cand("304", 10.0)], True),
    ([cand("302", .9)], [cand("302", 20.0), cand("302", 19.0), cand("304", 10.0)], True),  # the rival is another section
    ([cand("302", .9)], [cand("302", 20.0), cand("304", 19.0)], False),  # too close
    ([cand("304", .9)], [cand("302", 20.0), cand("304", 10.0)], False),  # they disagree
    ([cand("302", .9)], [cand("302", 20.0)], True),
    ([], [cand("302", 20.0)], False),
    ([cand("302", .9)], [], False),
])
def test_reranking_is_skipped_only_when_both_searches_agree_clearly(dense, bm25, expected):
    assert can_skip(dense, bm25, margin=0.2) is expected
