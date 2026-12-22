from __future__ import annotations

import numpy as np
import pytest

from bharat_law.ingest.embedder import MODELS, Embedder, model_spec


class FakeTokenizer:
    """Encodes a text as one id per word (the word's length), padded per batch."""

    def encode(self, texts):
        width = max(len(t.split()) for t in texts)
        ids = np.zeros((len(texts), width), dtype=np.int64)
        for row, text in enumerate(texts):
            words = text.split()
            ids[row, : len(words)] = [len(w) for w in words]
        return ids, (ids > 0).astype(np.int64)


class FakeSession:
    """Token embedding = [first id, 3, 0...]; records what it was fed."""

    def __init__(self):
        self.batches: list[np.ndarray] = []

    def run(self, _outputs, feed):
        ids = feed["input_ids"]
        self.batches.append(ids)
        out = np.zeros((*ids.shape, 4), dtype=np.float32)
        out[:, :, 0] = ids[:, :1]
        out[:, :, 1] = 3
        return [out]


@pytest.fixture
def session():
    return FakeSession()


@pytest.fixture
def embedder(session):
    return Embedder(MODELS["bge-small-en-v1.5"], session, FakeTokenizer(), batch_size=2, query_cache_size=2)


def test_rows_come_back_in_input_order(embedder, session):
    texts = ["aaaa b c d e", "a", "aaa b c", "aa b"]
    rows = embedder.embed_documents(texts)
    assert np.allclose(rows[:, 0] / rows[:, 1] * 3, [4, 1, 3, 2])
    assert [b.shape for b in session.batches] == [(2, 2), (2, 5)]  # batched by length, so little padding


def test_vectors_are_unit_length_float32(embedder):
    rows = embedder.embed_documents(["aaaa b", "a"])
    assert rows.dtype == np.float32 and np.allclose(np.linalg.norm(rows, axis=1), 1)


def test_no_texts_give_an_empty_matrix(embedder):
    assert embedder.embed_documents([]).shape == (0, 384)


def test_query_prefix_only_on_queries(embedder, session):
    embedder.embed_documents(["murder"])
    embedder.embed_query("murder")
    assert session.batches[0].shape[1] == 1 and session.batches[1].shape[1] > 1


def test_query_cache_hits(embedder, session):
    first = embedder.embed_query("murder")
    assert np.array_equal(embedder.embed_query("murder"), first) and len(session.batches) == 1
    embedder.embed_query("theft")
    embedder.embed_query("arson")  # evicts "murder"
    embedder.embed_query("murder")
    assert len(session.batches) == 4


def test_unknown_model_name_is_rejected():
    with pytest.raises(ValueError, match="unknown embedding model"):
        model_spec("bge-huge")
