"""Filters as a Qdrant query (:func:`build_filter`) and as a plain check (:func:`matches`).

Both say the same thing. The second one serves the post-filter variant and the tests that prove nothing leaks.

A date applies only to the criminal Acts (T0), the only ones with dated versions:

- a provision counts from ``effective_from`` up to, not including, ``effective_to``;
- a section inserted later (IPC 498A) has no known start, so it is found while its Act was in force and labelled ``undated``;
- a provision that never commenced (BNS 106(2)) and text without dates are not found for any date.
"""
from __future__ import annotations

from datetime import date
from typing import Any

from qdrant_client import models

from bharat_law.retrieval.types import SearchFilters

_KEYWORDS = {"tiers": "tier", "authorities": "authority", "doc_types": "doc_type", "domains": "domain",
             "act_codes": "act_code", "sections": "section", "courts": "court", "cited_sections": "cited_sections"}
_DATED_TIER = "t0"


def _is(key: str, value: str | bool) -> models.FieldCondition:
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def _in_force(as_of: date) -> models.Filter:
    dated = _is("tier", _DATED_TIER)
    ended = models.FieldCondition(key="effective_to", range=models.DatetimeRange(lte=as_of))
    started = models.FieldCondition(key="effective_from", range=models.DatetimeRange(lte=as_of))
    return models.Filter(should=[
        models.Filter(must_not=[dated]),
        models.Filter(must=[dated, started], must_not=[ended]),
        models.Filter(must=[dated, _is("inserted_later", True)], must_not=[ended]),
    ])


def build_filter(filters: SearchFilters) -> models.Filter | None:
    must: list[Any] = [models.FieldCondition(key=key, match=models.MatchAny(any=list(getattr(filters, name))))
                       for name, key in _KEYWORDS.items() if getattr(filters, name)]
    if filters.year_from is not None or filters.year_to is not None:
        must.append(models.FieldCondition(key="year", range=models.Range(gte=filters.year_from, lte=filters.year_to)))
    if filters.as_of is not None:
        must.append(_in_force(filters.as_of))
    return models.Filter(must=must) if must else None


def _applies_on(payload: dict[str, Any], as_of: date) -> bool:
    if payload.get("tier") != _DATED_TIER:
        return True
    starts, ends = payload.get("effective_from"), payload.get("effective_to")
    if ends is not None and date.fromisoformat(ends) <= as_of:
        return False
    return date.fromisoformat(starts) <= as_of if starts is not None else payload.get("inserted_later") is True


def matches(payload: dict[str, Any], filters: SearchFilters) -> bool:
    for name, key in _KEYWORDS.items():
        wanted = getattr(filters, name)
        value = payload.get(key)
        values = value if isinstance(value, list) else [value]
        if wanted and not set(wanted) & set(values):
            return False
    year = payload.get("year")
    if filters.year_from is not None and (year is None or year < filters.year_from):
        return False
    if filters.year_to is not None and (year is None or year > filters.year_to):
        return False
    return filters.as_of is None or _applies_on(payload, filters.as_of)
