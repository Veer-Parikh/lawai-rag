"""Feature flags: one switch per technique, so every technique can be ablated in Phase 11.

Override any flag from the environment, e.g. ``BL_FLAGS__RETRIEVAL__MODE=dense``.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RetrievalFlags(BaseModel):
    mode: Literal["hybrid", "dense", "bm25"] = "hybrid"
    fusion: Literal["rrf", "weighted"] = "rrf"
    fusion_location: Literal["client", "server"] = "client"
    prefilter: bool = True
    exact: bool = True  # look up the sections a question names, whatever the searches find
    statute_places: bool = True  # keep places for Acts among the candidates and the evidence
    cited_law: bool = True  # one of them for the section that the found judgments name most often
    rerank: Literal["policy", "always", "never"] = "policy"
    small_to_big: bool = True
    expansion: bool = True
    trim: bool = True

    @model_validator(mode="after")
    def _server_fusion_is_rrf(self) -> RetrievalFlags:
        if self.fusion == "weighted" and self.fusion_location == "server":
            raise ValueError("weighted fusion runs in the client only: set fusion_location=client")
        return self


class ChunkingFlags(BaseModel):
    statute: Literal["hierarchical", "baseline"] = "hierarchical"
    judgment: Literal["rolling", "sentence_window", "baseline"] = "rolling"
    headnotes: bool = True
    context_header: bool = True


class QueryFlags(BaseModel):
    fast_path: bool = True  # lookups, mappings, dates and comparisons answered without a search
    intent_model: bool = True  # nearest centroid where the rules are silent; off: "conceptual"
    read_filters: bool = True  # dates, courts and years named in the question narrow the search
    rewrite_followups: bool = True
    multi_query: bool = False
    hyde: bool = False


class CacheFlags(BaseModel):
    exact: bool = True
    embedding: bool = True
    retrieval: bool = True
    semantic: bool = True
    semantic_threshold: float = Field(default=0.95, gt=0, le=1)
    # what similar questions must share: only what they name (sections, Acts, dates), or also their wording (cache.keys.wording)
    semantic_guard: Literal["entities", "wording"] = "wording"


class IndexFlags(BaseModel):
    quantization: Literal["none", "int8", "turbo4", "binary"] = "turbo4"  # the small copy of the vectors that a search compares: 8, 4 or 1 bit per number


class EmbedderFlags(BaseModel):
    model: str = "bge-small-en-v1.5"


class RerankerFlags(BaseModel):
    model: str = "ms-marco-MiniLM-L-6-v2"


class LLMFlags(BaseModel):
    provider: Literal["gemini", "stub"] = "gemini"
    second_look: bool = True  # a model that declines is asked once more, with time to think (AnswerSettings.second_look_tokens)


class GuardrailFlags(BaseModel):
    injection_rules: bool = True  # wordings of prompt injection (guardrails.input); masking and the length check have no switch
    injection_llm_check: bool = False


class IngestFlags(BaseModel):
    strip_boilerplate: bool = True
    ocr_fallback: bool = True


class Flags(BaseModel):
    retrieval: RetrievalFlags = RetrievalFlags()
    chunking: ChunkingFlags = ChunkingFlags()
    query: QueryFlags = QueryFlags()
    cache: CacheFlags = CacheFlags()
    index: IndexFlags = IndexFlags()
    embedder: EmbedderFlags = EmbedderFlags()
    reranker: RerankerFlags = RerankerFlags()
    llm: LLMFlags = LLMFlags()
    guardrails: GuardrailFlags = GuardrailFlags()
    ingest: IngestFlags = IngestFlags()
