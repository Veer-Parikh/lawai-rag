"""Requests of the chat, the data of its events, and the body of POST /chat."""
from __future__ import annotations

from pydantic import BaseModel

from bharat_law.api.schemas.search import Question, SearchResponse
from bharat_law.generation.stream import Failed, Final, Meta


class ChatRequest(Question):
    pass


class MetaModel(SearchResponse):
    """Event ``meta``: the body of POST /search, and who will write the answer."""

    query_hash: str  # to be sent with feedback
    model: str
    prompt_version: str

    @classmethod
    def of_event(cls, meta: Meta) -> MetaModel:
        found = SearchResponse.of(meta.found, debug=False)
        return cls(**{name: getattr(found, name) for name in SearchResponse.model_fields}, query_hash=meta.found.plan.raw_hash, model=meta.model,
                   prompt_version=meta.prompt)


class TokenModel(BaseModel):
    """Event ``token``: a piece of the draft. Nobody has checked it yet."""

    text: str


class FlagModel(BaseModel):
    kind: str
    message: str
    severe: bool  # a severe one replaced the answer


class FinalModel(BaseModel):
    """Event ``final``: replaces the draft. ``text`` names its sources as ``[1]``, the numbers in ``citations`` of ``meta``."""

    state: str  # "answered", "abstained", "clarify", "refused" or "withheld"
    source: str  # "llm", "cache", "records" (our own data, no language model) or "none"
    text: str
    tier: str
    cited: list[int]
    flags: list[FlagModel]
    notices: list[str]  # the legal status of cited sources that are not simply in force
    disclaimer: str
    age_s: int | None  # of a stored answer
    timings_ms: dict[str, float]

    @classmethod
    def of(cls, final: Final) -> FinalModel:
        return cls(state=final.state, source=final.source, text=final.text, tier=final.tier, cited=list(final.cited),
                   flags=[FlagModel(kind=f.kind, message=f.message, severe=f.severe) for f in final.flags], notices=list(final.notices),
                   disclaimer=final.disclaimer, age_s=final.age_s, timings_ms=final.timings_ms)


class ErrorModel(BaseModel):
    """Event ``error``: there is no answer, and the draft does not count."""

    kind: str  # "quota", "busy", "unavailable", "not_configured", "incomplete", "timeout" or "internal"
    message: str

    @classmethod
    def of(cls, failed: Failed) -> ErrorModel:
        return cls(kind=failed.kind, message=failed.message)


class ChatResponse(BaseModel):
    meta: MetaModel
    final: FinalModel
