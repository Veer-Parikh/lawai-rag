"""Cache keys: what has to be the same before one question may get the answer of another.

Every key starts with the *epoch* (``Retriever.epoch``): the code, the settings, the state of the corpus and the crosswalk, and the day. When one
of them changes, nobody asks for the old entries any more, and Redis drops them when their time is up. Keys are hashes, never text (rule R5).
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import fields, is_dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from bharat_law.ingest.legal_text import bm25_text
from bharat_law.query.dates import Dates
from bharat_law.query.normalize import standard
from bharat_law.query.types import QueryPlan

# All other fields are in the key, also those that somebody adds later. These are left out, because they say how the question was typed or read
# but do not change what the search does, or because they follow from the text and the settings (``variants``, ``passage``).
NOT_IN_KEY = frozenset({
    "QueryPlan.raw_hash", "QueryPlan.decided_by", "QueryPlan.steps", "QueryPlan.reason", "QueryPlan.variants", "QueryPlan.passage", "QueryPlan.partial",
    "Entities.domain", "Entities.notes",  # the notes are among the doubts of the plan
    "Dates.phrases", "Dates.rest", "Dates.topic"})

_CODES = "ipc|crpc|iea|bnss|bns|bsa"
_OPENING = re.compile(r"^(?:(?:please|kindly|explain|describe|define|tell me|give me|show me|what(?:'s| is| are)|(?:the )?(?:meaning|definition) of|the|an?)\s+)+")
_OF_THE_ACT = re.compile(rf"\bof (?:the )?(?=(?:{_CODES})\b)")
_WORD = re.compile(r"[^\s.,;:?!'\"()\[\]{}/-]+")  # signs like "<" stay, and so do the vowel signs of Hindi
_NO_MEANING = {"a", "an", "the", "is", "are", "do", "does", "please"}
_NOT_PLURAL = {"damages", "customs", "arms", "goods", "news"}  # another meaning than without the "s"


def _plain(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Dates):
        return [bool(value.phrases), *_fields(value)]
    if is_dataclass(value) and not isinstance(value, type):
        return _fields(value)
    if isinstance(value, date):
        return f"date:{value.isoformat()}"
    raise TypeError(f"{type(value).__name__} cannot be part of a cache key")


def _fields(value: Any, *, without: frozenset[str] = frozenset()) -> list[Any]:
    name = type(value).__name__
    return [[f.name, getattr(value, f.name)] for f in fields(value) if f"{name}.{f.name}" not in NOT_IN_KEY | without]


def digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, default=_plain, ensure_ascii=True).encode("ascii")).hexdigest()


@functools.cache
def code_state() -> str:
    """The program itself. After a corrected rule no answer of the old one is shown, also when nobody thought of the cache."""
    root = Path(__file__).resolve().parents[1]
    whole = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.suffix in (".py", ".yaml", ".json")):
        whole.update(f"{path.relative_to(root).as_posix()}\0".encode())
        whole.update(hashlib.sha256(path.read_bytes()).digest())
    return whole.hexdigest()


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")) and word not in _NOT_PLURAL else word


def wording(text: str) -> tuple[str, ...]:
    """The words that carry the meaning of a question, in their order. Two questions with the same words in another order can be opposites: "can a son
    claim maintenance from his father". When in doubt a word stays: a search too many costs a second, a wrong answer more."""
    text = standard(text).lower()
    short = _OF_THE_ACT.sub("", _OPENING.sub("", text))
    words = tuple(_singular(w) for w in _WORD.findall(short) if w not in _NO_MEANING)
    return words or tuple(_WORD.findall(text))


def plan_key(epoch: str, plan: QueryPlan) -> str:
    """For everything the retriever takes from a plan. "u/s 302 I.P.C." and "Section 302 IPC" are one plan.

    The text counts as the search sees it: both models ignore capital letters, and for BM25 "304 B" is a section but "304 b" is not."""
    return digest("plan", epoch, bm25_text(plan.text).lower(), _fields(plan, without=frozenset({"QueryPlan.text"})))


def guard_key(epoch: str, plan: QueryPlan, mode: Literal["entities", "wording"]) -> str:
    """What two *similar* questions must have in common. "entities": provisions, Acts, dates, courts, numbers, intent, filters and doubts.
    "wording": the meaningful words as well."""
    own = _fields(plan, without=frozenset({"QueryPlan.text", "QueryPlan.entities"}))
    entities = _fields(plan.entities, without=frozenset({"Entities.words"}))
    return digest("guard", epoch, own, entities, wording(plan.text) if mode == "wording" else None)
