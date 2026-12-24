"""POST /feedback: what a signed-in researcher says about an answer. Problems enter the review queue.

The question comes along so that its hash can be made as POST /chat makes it. It is thrown away unless the researcher shares it (rule R5).
"""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from bharat_law.api.auth import require_principal
from bharat_law.api.deps import feedback_store, get_app_settings
from bharat_law.core.config import Settings
from bharat_law.core.metrics import FEEDBACK
from bharat_law.guardrails.input import InputError, check_input, masked
from bharat_law.query.types import MAX_QUESTION, question_hash
from bharat_law.workspace.feedback import Kind, Report

router = APIRouter()

_Name = Annotated[str, StringConstraints(max_length=80)]


class SourceRef(BaseModel):
    """A source as it was shown."""

    label: str = Field(max_length=300)
    anchor: str | None = Field(None, max_length=200)
    status: str | None = Field(None, max_length=40)


class FeedbackRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION)]
    kind: Kind
    comment: str | None = Field(None, max_length=500)
    share_question: bool = False  # keep the question and the answer for the reviewers
    answer: str | None = Field(None, max_length=12_000)
    sources: list[SourceRef] = Field(default_factory=list, max_length=30)
    # from the events ``meta`` and ``final``
    tier: _Name | None = None
    state: _Name | None = None
    model: _Name | None = None
    prompt_version: _Name | None = None
    config_hash: _Name | None = None


class FeedbackResponse(BaseModel):
    recorded: bool
    kind: str
    queued_for_review: bool


@router.post("/feedback", response_model=FeedbackResponse, dependencies=[Depends(require_principal)])
def give_feedback(body: FeedbackRequest, settings: Settings = Depends(get_app_settings)) -> FeedbackResponse:
    try:
        question = check_input(body.query, settings.flags.guardrails).text
    except InputError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    shared = body.share_question
    item = feedback_store(settings).add(Report(
        kind=body.kind, query_hash=question_hash(question), question=question if shared else None, answer=masked(body.answer) if shared and body.answer else None,
        comment=masked(body.comment.strip()) or None if body.comment else None, sources=[s.model_dump() for s in body.sources], tier=body.tier, state=body.state,
        model=body.model, prompt_version=body.prompt_version, config_hash=body.config_hash))
    FEEDBACK.labels(kind=body.kind).inc()
    return FeedbackResponse(recorded=True, kind=body.kind, queued_for_review=item.status is not None)
