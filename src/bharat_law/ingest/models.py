"""Parents and chunks: what retrieval searches (children) and what an answer reads (parents)."""
from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any

_NAMESPACE = uuid.UUID("6f1c1c52-3a3e-5d0b-9a55-0d6a3c1f7b10")  # fixed: ids must be the same on every machine and run


@dataclass(frozen=True)
class Parent:
    parent_id: str
    doc_id: str
    anchor: str  # "act:BNS:s103", "sc:1965_1_14_19:p4"
    title: str
    text: str
    token_count: int


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    anchor: str
    kind: str  # "section", "subsection", "proviso", "explanation", "illustration", "schedule", "headnote", "body"
    seq: int  # position in the document
    header: str  # contextual header; "" when the flag is off
    text: str
    token_count: int
    chunker: str
    corpus_version: str
    payload: dict[str, Any] = field(default_factory=dict)  # filterable metadata for Qdrant; never text

    @property
    def embed_text(self) -> str:
        """What is embedded and BM25-encoded."""
        return f"{self.header}\n{self.text}" if self.header else self.text

    @property
    def text_hash(self) -> str:
        return hashlib.sha256(self.embed_text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Chunked:
    parents: list[Parent]
    chunks: list[Chunk]


def stable_id(*parts: str | int) -> str:
    """A deterministic UUID, so re-running a stage overwrites rows and points instead of duplicating them."""
    return str(uuid.uuid5(_NAMESPACE, "|".join(map(str, parts))))
