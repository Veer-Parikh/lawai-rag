"""What a question names: provisions, Acts, dates, a court, cases. Rules only; what is unclear is left out."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from bharat_law.ingest.citations import find_case_citations
from bharat_law.legal.acts import ACTS
from bharat_law.query.citations import Citations, act_names, read_citations
from bharat_law.query.dates import Dates, read_dates
from bharat_law.sources.domains import assign_domain

SUPREME_COURT = "Supreme Court of India"  # as in the payload of the judgments
_SUPREME = re.compile(r"\b(?:supreme|apex)\s+court\b", re.IGNORECASE)
_SC = re.compile(r"\bSC\b(?!\s*(?:/|&|and)?\s*ST\b)")
# Only names of High Courts: "can High Court quash an FIR" is about none in particular
_PLACES = {re.sub(r"\W", "", place.lower()): place for place in (
    "Allahabad", "Andhra Pradesh", "Bombay", "Calcutta", "Chhattisgarh", "Delhi", "Gauhati", "Gujarat", "Himachal Pradesh", "Jammu and Kashmir",
    "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Madras", "Manipur", "Meghalaya", "Orissa", "Patna", "Punjab and Haryana", "Rajasthan",
    "Sikkim", "Telangana", "Tripura", "Uttarakhand")}
_PLACE = "|".join(place.replace(" and ", r"\s*(?:and|&)\s*").replace(" ", r"\s*") for place in _PLACES.values())
_HIGH = re.compile(rf"\bhigh\s+court\s+(?:of\s+)?(?:judicature\s+)?(?:at|of|in|for)\s+(?P<after>{_PLACE})\b|\b(?P<before>{_PLACE})\s+(?:high\s+court|HC)\b",
                   re.IGNORECASE)
_WORD = re.compile(r"[\u0900-\u0dff]{2,}|[^\W\d_]{3,}")  # the scripts of India have vowel signs that are not letters to a regex
_YEARS = re.compile(r"(?<![\w/-])(?:18|19|20)\d\d(?:'?s)?(?![\w/-])(?!\s*(?:rupees|rs\b|people|persons|women|men|cases))", re.IGNORECASE)
_OF_AN_ACT = re.compile(r"\b(?:act|code|rules|bill|ordinance|order|amendment|sanhita|adhiniyam|no\.?\s*\d+)\)?\s*(?:,|of|\()?\s*$", re.IGNORECASE)
_BARE_SECTION = re.compile(r"(?<!\w)(?:sections?|secs?\.?|ss?\.|u/ss?\.?|dhara)\s*\d{1,3}[a-z]{0,2}\b", re.IGNORECASE)

# Words that say nothing about the topic. The rest has to occur in a section before it counts as the answer.
_EMPTY_WORDS = """
a an the this that these those it its they them their he she his her him i we you your me my our us who whom whose which what when where why how
is are was were be been being am do does did done has have had having can could may might shall should will would must need
of in on at to for from by with without under over into upon about as per between among against within during after before since until till
and or but not no nor so if then than also too only just any all some each every such same other another there here now today currently still
tell say says said explain describe define definition defines give show state states mean means meaning meant require requires required
provide provides provided deal deals dealt cover covers covered contain contains read reads please kindly want know find get see
section sections article articles act acts law laws legal provision provisions code sanhita adhiniyam clause clauses sub subsection rule text full exact
bare wording punishment punishments punishable penalty offence offences offense crime india indian new old number numbers no nos fir case
force valid effect effective applicable apply applies happen happened committed commit called did ask question answer details detail information summary
"""
_EMPTY = frozenset(_EMPTY_WORDS.split())


@dataclass(frozen=True)
class Entities:
    """Kept out of ``repr``, so a log line cannot leak the question (rule R5)."""

    provisions: tuple[str, ...] = field(default=(), repr=False)  # anchors, in the order named
    unknown_act: bool = field(default=False, repr=False)
    acts: tuple[str, ...] = field(default=(), repr=False)  # codes, with or without a section
    dates: Dates = field(default_factory=Dates, repr=False)
    court: str | None = field(default=None, repr=False)
    cases: tuple[str, ...] = field(default=(), repr=False)  # "AIR 1983 SC 473"
    domain: str | None = field(default=None, repr=False)
    words: tuple[str, ...] = field(default=(), repr=False)  # what is left to look for
    bare_section: bool = field(default=False, repr=False)  # "section 302", and no Act anywhere
    unsure: bool = field(default=False, repr=False)  # a section could be read in two ways
    either: tuple[str, ...] = field(default=(), repr=False)  # the sections of two Acts that one number can mean
    numbers: tuple[str, ...] = field(default=(), repr=False)  # everything with a digit that was not read
    notes: tuple[str, ...] = field(default=(), repr=False)  # what was not understood, or how it was read, for the user


def _court(text: str) -> str | None:
    if _SUPREME.search(text) or _SC.search(text):
        return SUPREME_COURT
    for match in _HIGH.finditer(text):
        place = re.sub(r"\W", "", (match["after"] or match["before"]).lower().replace("&", "and"))
        return f"High Court of {_PLACES[place]}"
    return None


def _not_understood(cited: Citations, bare: bool) -> list[str]:
    """Numbers can change the answer, so none is passed over: a year in no form we read, a section we could not place."""
    years = [m[0] for m in _YEARS.finditer(cited.rest) if not _OF_AN_ACT.search(cited.rest[max(0, m.start() - 24):m.start()])]
    notes = [f"“{year}” was not understood as a date, and not used. Write, for example, “on 1 June 2020”." for year in dict.fromkeys(years)]
    others = [n for n in dict.fromkeys(cited.stray) if not _YEARS.fullmatch(n)]
    if others and cited.acts and not cited.unknown_act and not bare:
        notes.append(f"What {', '.join(others)} refers to was not understood.")
    return notes


def read_entities(text: str, today: date) -> Entities:
    """``text`` is cleaned already (``normalize.clean``)."""
    cases = find_case_citations(text)
    for start, end, _ in cases:  # their years and numbers are not dates or sections
        text = text[:start] + " " * (end - start) + text[end:]
    dates = read_dates(text, today)
    cited = read_citations(dates.rest)
    rest = cited.rest
    domain = "criminal" if any(code in ACTS for *_, code in act_names(text)) else assign_domain(title=" ".join((text, *cited.acts)), ministry=None,
                                                                                       department=None)
    bare = not cited.anchors and not cited.unknown_act and not cited.acts and bool(_BARE_SECTION.search(rest))
    return Entities(
        provisions=cited.anchors, unknown_act=cited.unknown_act, acts=cited.acts, dates=dates, court=_court(text), cases=tuple(dict.fromkeys(c for *_, c in cases)),
        domain=None if domain == "other" else domain,
        words=tuple(dict.fromkeys(w for w in _WORD.findall(rest.lower()) if w not in _EMPTY)),
        bare_section=bare, unsure=cited.unsure, either=cited.either, numbers=cited.numbers, notes=(*cited.notes, *_not_understood(cited, bare)))
