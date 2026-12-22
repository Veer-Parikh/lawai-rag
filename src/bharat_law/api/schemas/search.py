"""Request and response of POST /search."""
from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, StringConstraints

from bharat_law.retrieval.types import Candidate, Evidence, RetrievalResult, SearchFilters


class SearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    filters: SearchFilters = SearchFilters()
    debug: bool = False  # also return the separate dense and BM25 lists


class GateModel(BaseModel):
    tier: str
    reasons: list[str]
    top_score: float | None


class EvidenceModel(BaseModel):
    anchor: str
    title: str
    text: str
    doc_id: str
    authority: str
    status: str
    score: float | None
    tokens: int
    matched: list[str]
    notes: list[str]
    relation: str | None
    successor_of: str | None
    wording_known: bool
    also_in: list[str]
    trimmed: bool

    @classmethod
    def of(cls, evidence: Evidence) -> EvidenceModel:
        return cls(**{name: getattr(evidence, name) for name in cls.model_fields})


class CandidateModel(BaseModel):
    anchor: str
    doc_id: str
    score: float
    stage: str

    @classmethod
    def of(cls, candidate: Candidate) -> CandidateModel:
        return cls(anchor=candidate.anchor, doc_id=candidate.doc_id, score=candidate.score, stage=candidate.stage)


class SearchResponse(BaseModel):
    gate: GateModel
    evidence: list[EvidenceModel]
    candidates: list[CandidateModel]
    lists: dict[str, list[CandidateModel]] | None
    reranked: bool
    warnings: list[str]
    timings_ms: dict[str, float]
    config_hash: str
    corpus_version: str

    @classmethod
    def of(cls, result: RetrievalResult, *, debug: bool) -> SearchResponse:
        return cls(
            gate=GateModel(tier=result.gate.tier, reasons=list(result.gate.reasons), top_score=result.gate.top_score),
            evidence=[EvidenceModel.of(e) for e in result.evidence],
            candidates=[CandidateModel.of(c) for c in result.candidates],
            lists={name: [CandidateModel.of(c) for c in found] for name, found in result.lists.items()} if debug else None,
            reranked=result.reranked, warnings=list(result.warnings), timings_ms=result.timings_ms,
            config_hash=result.config_hash, corpus_version=result.corpus_version)
