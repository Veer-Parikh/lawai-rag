"""The cross-encoder: reads question and text together, so it judges relevance better than either search, but slowly.

That is why it sees only the fused top candidates, and why :func:`can_skip` avoids it when the searches agree.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from bharat_law.core.config import Settings
from bharat_law.ingest.embedder import fetch_model
from bharat_law.retrieval.types import Candidate, provision_of


@dataclass(frozen=True)
class RerankerSpec:
    name: str
    repo: str
    revision: str  # pinned commit
    onnx_file: str
    high: float  # evidence gate bands on this model's 0..1 score; provisional until Phase 11
    medium: float


RERANKERS: dict[str, RerankerSpec] = {
    spec.name: spec
    for spec in (
        RerankerSpec(
            name="ms-marco-MiniLM-L-6-v2",
            repo="Xenova/ms-marco-MiniLM-L-6-v2",  # int8 ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2
            revision="a09144355adeed5f58c8ed011d209bf8ee5a1fec",
            onnx_file="onnx/model_quantized.onnx",
            high=0.95,
            medium=0.5,
        ),
        RerankerSpec(  # about six times slower on this CPU
            name="bge-reranker-base",
            repo="Xenova/bge-reranker-base",  # int8 ONNX export of BAAI/bge-reranker-base (MIT)
            revision="280bcc27a84e0b898c251e06fddb25171bd9b101",
            onnx_file="onnx/model_quantized.onnx",
            high=0.9,
            medium=0.5,
        ),
    )
}


def reranker_spec(settings: Settings) -> RerankerSpec:
    name = settings.flags.reranker.model
    if name not in RERANKERS:
        raise ValueError(f"unknown reranker {name!r}; known: {', '.join(sorted(RERANKERS))}")
    return RERANKERS[name]


class PairTokenizer(Protocol):
    def encode_pairs(self, query: str, texts: list[str]) -> dict[str, np.ndarray]:
        """Model inputs for (query, text) pairs, padded to the longest pair."""
        ...


class HfPairTokenizer:
    def __init__(self, path: Path, max_tokens: int) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(path))
        self._tokenizer.enable_truncation(max_tokens, strategy="longest_first")
        self._tokenizer.enable_padding()

    def encode_pairs(self, query: str, texts: list[str]) -> dict[str, np.ndarray]:
        encoded = self._tokenizer.encode_batch([(query, text) for text in texts])
        return {"input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64)}


class Reranker:
    def __init__(self, spec: RerankerSpec, session: Any, tokenizer: PairTokenizer, *, batch_size: int) -> None:
        self.spec = spec
        self._session = session
        self._tokenizer = tokenizer
        self._batch_size = batch_size
        self._inputs = {i.name for i in session.get_inputs()}

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """Relevance of each text, 0..1. A ranking signal, never a legal certainty (rule R4)."""
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        scores = [0.0] * len(texts)
        for start in range(0, len(order), self._batch_size):
            batch = order[start:start + self._batch_size]
            feed = self._tokenizer.encode_pairs(query, [texts[i] for i in batch])
            logits = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0][:, 0]
            for i, logit in zip(batch, logits, strict=True):
                scores[i] = 1 / (1 + math.exp(-float(logit)))
        return scores


def make_reranker(settings: Settings) -> Reranker:
    """Load the configured model. Slow (hundreds of ms): do it once per process."""
    import onnxruntime as ort

    spec = reranker_spec(settings)
    folder = fetch_model(settings, spec)
    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.retrieval.threads
    session = ort.InferenceSession(str(folder / spec.onnx_file), options, providers=["CPUExecutionProvider"])
    return Reranker(spec, session, HfPairTokenizer(folder / "tokenizer.json", settings.retrieval.rerank_max_tokens),
                    batch_size=settings.retrieval.rerank_batch)


def place_of(candidate: Candidate) -> str:
    """The section, or else the page or passage, a chunk belongs to."""
    return provision_of(candidate.anchor) or candidate.parent_id


def can_skip(dense: Sequence[Candidate], bm25: Sequence[Candidate], *, margin: float) -> bool:
    """Both searches put the same section (or passage) first, and BM25's first is ``margin`` ahead of the next section.

    Only BM25's lead counts: cosine scores of this embedder lie so close together that their gaps say little.
    """
    if not dense or not bm25 or place_of(dense[0]) != place_of(bm25[0]):
        return False
    rival = next((c.score for c in bm25 if place_of(c) != place_of(bm25[0])), 0.0)
    return bm25[0].score > 0 and (bm25[0].score - rival) / bm25[0].score >= margin
