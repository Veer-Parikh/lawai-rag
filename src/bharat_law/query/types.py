"""The plan retrieval works from: what the question names, what it wants, and how to go about it."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from bharat_law.query.citations import read_citations
from bharat_law.query.entities import Entities
from bharat_law.query.intent import Intent
from bharat_law.retrieval.types import Route, SearchFilters

MAX_QUESTION = 2000  # characters, before and after cleaning


class QuestionError(ValueError):
    """The question or its filters cannot be used. The message goes to the user and never quotes the question."""


@dataclass(frozen=True)
class Step:
    """One transformation, for the inspector: what was done and what came out."""

    name: str  # "normalize", "date", "court", "rewrite", "multi_query", "hyde"
    detail: str = field(repr=False)


@dataclass(frozen=True)
class QueryPlan:
    """The question and anything derived from it are kept out of ``repr``, so a log line cannot leak them (rule R5)."""

    raw_hash: str
    text: str = field(repr=False)  # the question that is searched: cleaned, and rewritten if it was a follow-up
    cited: tuple[str, ...] = field(default=(), repr=False)  # anchors of the provisions the question names
    unknown_act: bool = field(default=False, repr=False)  # it names a section of an Act we do not know
    filters: SearchFilters = field(default_factory=SearchFilters, repr=False)
    search_filters: SearchFilters | None = field(default=None, repr=False)  # narrower ones for the main search only
    intent: Intent = "conceptual"
    decided_by: str = "default"  # "rules", "model" or "default"
    route: Route = "search"
    entities: Entities = field(default_factory=Entities, repr=False)
    variants: tuple[str, ...] = field(default=(), repr=False)  # other wordings, searched as well (multi-query)
    passage: str | None = field(default=None, repr=False)  # an invented passage, only for the dense search (HyDE)
    steps: tuple[Step, ...] = field(default=(), repr=False)
    warnings: tuple[str, ...] = field(default=(), repr=False)
    doubts: tuple[str, ...] = field(default=(), repr=False)  # what was not taken into account: the verdict cannot be HIGH
    reason: str | None = field(default=None, repr=False)  # why nothing is searched ("clarify" and "refuse")
    partial: bool = False  # something that was asked for failed this time (an LLM call): do not keep the result


def question_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8", "replace")).hexdigest()


def plan_from_text(text: str, filters: SearchFilters | None = None) -> QueryPlan:
    """A plan without any understanding: search for these words. ``query.plan.Planner`` makes the real ones."""
    text = text.strip()
    if not text:
        raise QuestionError("the question is empty")
    citations = read_citations(text)
    return QueryPlan(raw_hash=question_hash(text), text=text, cited=citations.anchors, unknown_act=citations.unknown_act,
                     filters=filters or SearchFilters())
