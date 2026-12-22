"""The real model file. Needs the internet the first time (the pinned model is then kept in ``models_dir``)."""
from __future__ import annotations

import numpy as np
import pytest

from bharat_law.ingest.embedder import make_embedder, token_counter


@pytest.mark.network
def test_similar_text_scores_higher(settings):
    embedder = make_embedder(settings)
    docs = embedder.embed_documents(["Whoever commits murder shall be punished with death.",
                                     "Admissibility of electronic records."])
    scores = docs @ embedder.embed_query("what is the punishment for murder?")
    assert docs.shape == (2, 384) and np.allclose(np.linalg.norm(docs, axis=1), 1, atol=1e-5)
    assert scores[0] > scores[1] + 0.1
    assert token_counter(settings)(["murder", ""]) == [1, 0]
