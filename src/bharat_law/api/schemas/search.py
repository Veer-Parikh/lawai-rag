"""Request and response of POST /search. The chat uses both (schemas/chat.py)."""
from __future__ import annotations

from datetime import date
from typing import Annotated

from pydantic import BaseModel, StringConstraints

from bharat_law.cache.search import Found
from bharat_law.query.types import MAX_QUESTION, QueryPlan
from bharat_law.retrieval.types import Answer, Candidate, Citation, Evidence, SearchFilters


class Question(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)]
    filters: SearchFilters = SearchFilters()
    # Chosen by the client, new for each conversation. Random and long, because whoever knows it can ask about its questions.
    session_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{16,64}$")] | None = None
    fresh: bool = False  # search and write again instead of using what is stored, and replace it


class SearchRequest(Question):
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
    court_note: bool
    also_in: list[str]
    cited_by: int  # documents found for this question that name this section
    trimmed: bool
    citation: int | None  # its number in ``citations``

    @classmethod
    def of(cls, evidence: Evidence) -> EvidenceModel:
        return cls(**{name: getattr(evidence, name) for name in cls.model_fields})


class CitationModel(BaseModel):
    """A numbered source. ``quote`` is copied word for word from the evidence; ``page`` is the page of the PDF it is on."""

    number: int
    kind: str  # "statute", "judgment", "notification", "explanatory", "instrument" or "mapping_table"
    label: str
    text: str
    anchor: str | None
    quote: str
    page: int | None
    source: str
    url: str | None
    file: str | None  # the PDF inside the archive at ``url``
    issued_on: date | None
    retrieved_on: date | None
    licence: str

    @classmethod
    def of(cls, citation: Citation) -> CitationModel:
        return cls(**{name: getattr(citation, name) for name in cls.model_fields})


class CandidateModel(BaseModel):
    anchor: str
    doc_id: str
    score: float
    stage: str

    @classmethod
    def of(cls, candidate: Candidate) -> CandidateModel:
        return cls(anchor=candidate.anchor, doc_id=candidate.doc_id, score=candidate.score, stage=candidate.stage)


class StatementModel(BaseModel):
    text: str
    sources: list[str]
    citations: list[int]  # the same sources as numbers in ``citations``


class DiffPartModel(BaseModel):
    op: str
    text: str


class AnswerModel(BaseModel):
    """A template answer from our own records (route "fast"). No LLM wrote it."""

    kind: str
    statements: list[StatementModel]
    diff: list[DiffPartModel]

    @classmethod
    def of(cls, answer: Answer) -> AnswerModel:
        return cls(kind=answer.kind, statements=[StatementModel(text=s.text, sources=list(s.sources), citations=list(s.citations)) for s in answer.statements],
                   diff=[DiffPartModel(op=p.op, text=p.text) for p in answer.diff])


class StepModel(BaseModel):
    name: str
    detail: str


class PlanModel(BaseModel):
    """How the question was understood, so the user can see and correct it."""

    intent: str
    decided_by: str
    text: str  # what was searched
    provisions: list[str]
    acts: list[str]
    court: str | None
    cases: list[str]
    domain: str | None
    as_of: date | None
    filters: SearchFilters  # of the main search
    steps: list[StepModel]

    @classmethod
    def of(cls, plan: QueryPlan) -> PlanModel:
        e = plan.entities
        return cls(intent=plan.intent, decided_by=plan.decided_by, text=plan.text, provisions=list(plan.cited), acts=list(e.acts), court=e.court,
                   cases=list(e.cases), domain=e.domain, as_of=plan.filters.as_of, filters=plan.search_filters or plan.filters,
                   steps=[StepModel(name=s.name, detail=s.detail) for s in plan.steps])


class CacheModel(BaseModel):
    """The result was stored earlier today for the same question. ``similarity`` is given when the words were slightly different."""

    layer: str  # "retrieval" (read the same way) or "semantic" (the same question in slightly other words)
    age_s: int
    similarity: float | None


class GuardrailModel(BaseModel):
    """What was noticed in the question before it was used."""

    masked: list[str]  # personal data that was taken out: "phone", "email", "aadhaar", "pan"
    injection: str | None  # it was refused as an instruction to the model: "override", "leak", "persona", "markup", "hidden_text"
    personal: bool  # it is about somebody's own case: general information only


class SearchResponse(BaseModel):
    route: str  # "fast", "search", "clarify" or "refuse"
    plan: PlanModel
    answer: AnswerModel | None
    gate: GateModel
    evidence: list[EvidenceModel]
    citations: list[CitationModel]
    candidates: list[CandidateModel]
    lists: dict[str, list[CandidateModel]] | None
    reranked: bool
    warnings: list[str]
    timings_ms: dict[str, float]  # of this request; only "total" if the result was stored
    cache: CacheModel | None
    guardrails: GuardrailModel
    config_hash: str
    corpus_version: str

    @classmethod
    def of(cls, answered: Found, *, debug: bool) -> SearchResponse:
        plan, result, hit, check = answered.plan, answered.result, answered.hit, answered.check
        return cls(
            route=result.route, plan=PlanModel.of(plan), answer=AnswerModel.of(result.answer) if result.answer else None,
            gate=GateModel(tier=result.gate.tier, reasons=list(result.gate.reasons), top_score=result.gate.top_score),
            evidence=[EvidenceModel.of(e) for e in result.evidence],
            citations=[CitationModel.of(c) for c in result.citations],
            candidates=[CandidateModel.of(c) for c in result.candidates],
            lists={name: [CandidateModel.of(c) for c in found] for name, found in result.lists.items()} if debug else None,
            cache=CacheModel(layer=hit.layer, age_s=hit.age_s, similarity=hit.similarity) if hit else None,
            guardrails=GuardrailModel(masked=list(check.masked), injection=check.injection, personal=check.personal),
            reranked=result.reranked, warnings=list(result.warnings), timings_ms=result.timings_ms,
            config_hash=result.config_hash, corpus_version=result.corpus_version)
