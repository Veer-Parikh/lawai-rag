"""What goes into retrieval and what comes out. No Qdrant types here (rule R9)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator

from bharat_law.legal.acts import ACTS

Tier = Literal["HIGH", "MEDIUM", "LOW"]

_PROVISION = re.compile(r"act:[\w-]+:[as]\d+[A-Z]*")


def provision_of(anchor: str) -> str | None:
    """The whole section or article: "act:BNS:s103(2):prov1" -> "act:BNS:s103"; None for anything else."""
    match = _PROVISION.match(anchor)
    return match[0] if match else None


class SearchFilters(BaseModel):
    """Every field narrows the search; several values in one field mean "any of them"."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tiers: tuple[str, ...] = ()
    authorities: tuple[str, ...] = ()
    doc_types: tuple[str, ...] = ()
    domains: tuple[str, ...] = ()
    act_codes: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()
    courts: tuple[str, ...] = ()
    cited_sections: tuple[str, ...] = ()  # anchors: judgments that cite "act:IPC:s302"
    year_from: int | None = None
    year_to: int | None = None
    as_of: date | None = None  # only the criminal Acts (T0) have dated versions

    @field_validator("act_codes")
    @classmethod
    def _known_codes_in_any_case(cls, codes: tuple[str, ...]) -> tuple[str, ...]:
        known = {code.lower(): code for code in (*ACTS, "COI")}
        return tuple(known.get(code.lower(), code) for code in codes)


@dataclass(frozen=True)
class Candidate:
    """A chunk some stage found. ``score`` is comparable only within one ``stage``."""

    chunk_id: str
    parent_id: str
    anchor: str
    score: float
    stage: str  # "dense", "bm25", "fused", "reranked"
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return str(self.payload.get("doc_id", ""))


@dataclass(frozen=True)
class Evidence:
    """One provision, page or passage an answer may cite, with what is known about its legal status."""

    anchor: str
    title: str
    text: str
    doc_id: str
    authority: str
    status: str  # see retrieval/evidence.py: "in_force", "repealed", "undated", "judgment", ...
    score: float | None  # None for text added by expansion
    tokens: int
    matched: tuple[str, ...] = ()  # anchors of the chunks that were found
    notes: tuple[str, ...] = ()
    passages: tuple[str, ...] = field(default=(), repr=False)  # the text of those chunks, best first
    places: tuple[str, ...] = field(default=(), repr=False)  # the anchor of each passage
    clauses: tuple[str, ...] = field(default=(), repr=False)  # a section's text in whole clauses, in order
    section: str = field(default="", repr=False)  # the text of the whole section, also when ``text`` was shortened
    about: tuple[str, ...] = field(default=(), repr=False)  # the clauses of it that the question means, or that replaced what it means
    relation: str | None = None  # "successor" for the section that replaced a repealed one
    successor_of: str | None = None  # anchor of that repealed section
    wording_known: bool = True  # False: the text is newer than the date asked about and may have been amended since
    court_note: bool = False  # a note in the copy says that a court struck something down; it may be this very text
    also_in: tuple[str, ...] = ()  # other sources of the same provision
    cited_by: int = 0  # found documents that name this section (retrieval/law_places.py)
    citation: int | None = None  # the number of its entry in ``RetrievalResult.citations``
    trimmed: bool = False


@dataclass(frozen=True)
class Gate:
    """LOW means: do not call the LLM (rule R3)."""

    tier: Tier
    reasons: tuple[str, ...]
    top_score: float | None


@dataclass(frozen=True)
class Statement:
    """One sentence of a template answer, with what proves it: anchors, an instrument, or a row of the crosswalk (rule R4)."""

    text: str
    sources: tuple[str, ...]
    citations: tuple[int, ...] = ()  # the same sources as numbers in ``RetrievalResult.citations``


@dataclass(frozen=True)
class DiffPart:
    op: Literal["same", "removed", "added"]
    text: str


@dataclass(frozen=True)
class Answer:
    """What the fast path says without an LLM. The full text of the provisions is in the evidence."""

    kind: str  # the intent it answers
    statements: tuple[Statement, ...]
    diff: tuple[DiffPart, ...] = ()  # old wording against new, only for sections that correspond


CitationKind = Literal["statute", "notification", "judgment", "explanatory", "instrument", "mapping_table"]


@dataclass(frozen=True)
class Citation:
    """One numbered source, ready to print and to check (retrieval/references.py)."""

    number: int
    kind: CitationKind
    label: str  # short: "BNS s. 101, Exception 4"
    text: str  # in full: "Bharatiya Nyaya Sanhita, 2023 (Act No. 45 of 2023), s. 101, Exception 4"
    anchor: str | None = None
    quote: str = field(default="", repr=False)  # copied from the evidence, with "…" where it was cut
    page: int | None = None  # page of the PDF with the quoted words
    source: str = ""  # who published it
    url: str | None = None  # where it was downloaded; for judgments an archive with ``file`` in it
    file: str | None = None
    issued_on: date | None = None  # published, or decided
    retrieved_on: date | None = None
    licence: str = ""


Route = Literal["fast", "search", "clarify", "refuse"]


@dataclass(frozen=True)
class RetrievalResult:
    candidates: list[Candidate]
    evidence: list[Evidence]
    gate: Gate
    timings_ms: dict[str, float]
    config_hash: str
    corpus_version: str
    reranked: bool
    warnings: tuple[str, ...] = ()
    lists: dict[str, list[Candidate]] = field(default_factory=dict)  # per search, for the inspector
    route: Route = "search"  # what was done; the plan's route is what was intended
    answer: Answer | None = None
    citations: tuple[Citation, ...] = ()  # one for each piece of evidence, in its order, then the other sources of the answer
    partial: bool = False  # something could not be read this time, and a warning says what: do not keep the result
