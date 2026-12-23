"""The plan retrieval works from. Phase 5 adds intent, entities and transforms; until then it is built from raw text."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from bharat_law.query.citations import read_citations
from bharat_law.retrieval.types import SearchFilters


@dataclass(frozen=True)
class QueryPlan:
    """The question and anything derived from it are kept out of ``repr``, so a log line cannot leak them (rule R5)."""

    raw_hash: str
    text: str = field(repr=False)
    cited: tuple[str, ...] = field(default=(), repr=False)  # anchors of the provisions the question names
    unknown_act: bool = field(default=False, repr=False)  # it names a section of an Act we do not know
    filters: SearchFilters = field(default_factory=SearchFilters, repr=False)


def plan_from_text(text: str, filters: SearchFilters | None = None) -> QueryPlan:
    text = text.strip()
    if not text:
        raise ValueError("the question is empty")
    citations = read_citations(text)
    return QueryPlan(raw_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(), text=text,
                     cited=citations.anchors, unknown_act=citations.unknown_act, filters=filters or SearchFilters())
