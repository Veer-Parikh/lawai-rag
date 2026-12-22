"""The self-hosted embedder: a small ONNX int8 model on CPU, through ONNX Runtime.

``embed_documents`` and ``embed_query`` differ on purpose: bge models expect an instruction in front of a query, not in
front of a document. Vectors are unit length, so cosine similarity is a dot product.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger

logger = get_logger(__name__)

CountTokens = Callable[[Sequence[str]], list[int]]

_MAX_TOKENS = 512


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo: str
    revision: str  # pinned commit: a moved branch must not change the vectors under an index
    onnx_file: str
    dim: int
    query_prefix: str


MODELS: dict[str, ModelSpec] = {
    "bge-small-en-v1.5": ModelSpec(
        name="bge-small-en-v1.5",
        repo="Xenova/bge-small-en-v1.5",  # int8 ONNX export of BAAI/bge-small-en-v1.5 (MIT)
        revision="ea104dacec62c0de699686887e3f920caeb4f3e3",
        onnx_file="onnx/model_quantized.onnx",
        dim=384,
        query_prefix="Represent this sentence for searching relevant passages: ",
    ),
}


def model_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError:
        raise ValueError(f"unknown embedding model {name!r}; known: {', '.join(sorted(MODELS))}") from None


class ModelFiles(Protocol):
    """A model on Hugging Face, pinned to a commit."""

    @property
    def name(self) -> str: ...
    @property
    def repo(self) -> str: ...
    @property
    def revision(self) -> str: ...
    @property
    def onnx_file(self) -> str: ...


def fetch_model(settings: Settings, spec: ModelFiles) -> Path:
    """The local folder of a model, downloading the pinned files once."""
    folder = settings.paths.models_dir / f"{spec.name}@{spec.revision[:12]}"
    missing = [name for name in (spec.onnx_file, "tokenizer.json") if not (folder / name).exists()]
    if missing:
        from huggingface_hub import hf_hub_download

        logger.info("downloading %s (%s)", spec.repo, ", ".join(missing))
        for name in missing:
            hf_hub_download(spec.repo, name, revision=spec.revision, local_dir=folder)
    return folder


def ensure_model(settings: Settings) -> Path:
    return fetch_model(settings, model_spec(settings.flags.embedder.model))


class BatchTokenizer(Protocol):
    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Input ids and attention mask, padded to the longest text of the batch."""
        ...


class HfTokenizer:
    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        self._tokenizer = Tokenizer.from_file(str(path))
        self._tokenizer.enable_truncation(_MAX_TOKENS)
        self._tokenizer.enable_padding()

    def encode(self, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        encoded = self._tokenizer.encode_batch(texts)
        return (np.array([e.ids for e in encoded], dtype=np.int64),
                np.array([e.attention_mask for e in encoded], dtype=np.int64))


def token_counter(settings: Settings) -> CountTokens:
    """Counts tokens as the embedder sees them, without the two special tokens."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(ensure_model(settings) / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count(texts: Sequence[str]) -> list[int]:
        return [len(e.ids) for e in tokenizer.encode_batch(list(texts), add_special_tokens=False)]

    return count


class Embedder:
    def __init__(self, spec: ModelSpec, session: Any, tokenizer: BatchTokenizer, *, batch_size: int = 8,
                 query_cache_size: int = 2048) -> None:
        self.spec = spec
        self._session = session
        self._tokenizer = tokenizer
        self._batch_size = batch_size
        self._cache_size = query_cache_size
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()  # in memory only (rule R5)

    def _run(self, texts: list[str]) -> np.ndarray:
        ids, mask = self._tokenizer.encode(texts)
        feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
        cls = self._session.run(None, feed)[0][:, 0]
        return (cls / np.linalg.norm(cls, axis=1, keepdims=True)).astype(np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.spec.dim), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        rows: list[np.ndarray] = []
        for start in range(0, len(order), self._batch_size):
            rows.append(self._run([texts[i] for i in order[start:start + self._batch_size]]))
        result = np.empty((len(texts), rows[0].shape[1]), dtype=np.float32)
        result[order] = np.vstack(rows)
        return result

    def embed_query(self, text: str) -> np.ndarray:
        cached = self._cache.get(text)
        if cached is not None:
            self._cache.move_to_end(text)
            return cached
        vector = self._run([self.spec.query_prefix + text])[0]
        self._cache[text] = vector
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vector


def make_embedder(settings: Settings, *, threads: int = 4) -> Embedder:
    """Load the configured model. Slow (hundreds of ms): do it once per process."""
    import onnxruntime as ort

    folder = ensure_model(settings)
    spec = model_spec(settings.flags.embedder.model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(str(folder / spec.onnx_file), options, providers=["CPUExecutionProvider"])
    return Embedder(spec, session, HfTokenizer(folder / "tokenizer.json"), batch_size=settings.embed.batch_size,
                    query_cache_size=settings.embed.query_cache_size)
