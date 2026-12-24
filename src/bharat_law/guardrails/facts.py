"""What a text names that can be looked up: sections, Acts, cases, amounts, dates. The same reader is used for an answer and for its sources, so both can be compared."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

from bharat_law.ingest.citations import extract_cited_sections
from bharat_law.query.citations import act_names, read_citations
from bharat_law.retrieval.types import provision_of


def _split(text: str) -> list[str]:
    return text.split()


_UNITS = {"year": ("month", 12), "yr": ("month", 12), "month": ("month", 1), "week": ("day", 7), "day": ("day", 1), "hour": ("hour", 1), "rupee": ("rupee", 1),
          "per": ("percent", 1), "%": ("percent", 1)}
_UNIT = r"(?:(?:years?|yrs?|months?|weeks?|days?|hours?|rupees?|per\s?cent|percent)\b|%)"
_WORDS = {word: n for n, word in enumerate(_split(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"))}
_WORDS |= {word: 10 * n for n, word in enumerate(_split("twenty thirty forty fifty sixty seventy eighty ninety"), 2)}
_TIMES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000, "crores": 10_000_000}
_DIGITS = r"\d{1,3}(?:,\d{2,3}){1,3}|\d{1,9}(?:\.\d{1,2})?"
_PIECE = rf"(?:{_DIGITS}|(?:{'|'.join((*_WORDS, *_TIMES))})\b)"
_COUNT = rf"{_PIECE}(?:(?:\s+(?:and\s+)?|-){_PIECE}){{0,7}}"
_AMOUNT = re.compile(rf"(?<![\w.,]){_COUNT}(?=(?:\s*(?:to|or|-|\u2013)\s*{_COUNT})?\s*-?\s*(?P<unit>{_UNIT}))", re.IGNORECASE)
_MONEY = re.compile(rf"(?:\bRs\.?|\bINR|\u20b9)\s*(?P<count>{_COUNT})", re.IGNORECASE)
_ONE = re.compile(rf"\ban?\s+(?P<unit>{_UNIT})", re.IGNORECASE)

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
_MONTH = r"(?P<month>" + "|".join(f"{m[:3]}(?:{m[3:]})?" if len(m) > 3 else m for m in _MONTHS) + r"|sept)\.?"
_DATES = (re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTH},?\s+(?P<year>\d{{4}})\b", re.IGNORECASE),
          re.compile(rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}})\b", re.IGNORECASE),
          re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\b"),
          re.compile(r"\b(?P<day>\d{1,2})[./-](?P<month>\d{1,2})[./-](?P<year>\d{4})\b"))
_YEAR = re.compile(r"(?<![\w.,/])(?:1[89]|20)\d\d(?![\w/]|,\d)")

_CLAUSE = r"(?:\s?\((?:\d{1,3}[A-Z]?|[a-z]{1,4})\))"
_LABEL = rf"\d{{1,3}}(?!\d)(?:-?[A-Z]{{1,2}}(?![A-Za-z]))?{_CLAUSE}*"
_FIRST_LABEL = _LABEL.replace("{1,3}", "{1,6}", 1)  # no Act has so many sections, which is the point: such a number has to be noticed
_KEYWORD = r"(?:sections?|secs?\.|ss?\.|§+|articles?|arts?\.|u/ss?\.?)"
_LISTED = rf"(?:\s*(?:,|/|&|-|\u2013|\band\b|\bor\b|\bto\b|\bread\s+with\b|\br/w\b)){{1,2}}\s*(?:{_KEYWORD}\s*)?{_LABEL}(?!\s*-?\s*{_UNIT})"
_SECTIONS = re.compile(rf"(?<![\w.]){_KEYWORD}\s*{_FIRST_LABEL}(?:{_LISTED})*", re.IGNORECASE)
_ONE_LABEL = re.compile(_FIRST_LABEL, re.IGNORECASE)

_REPORTER = r"(?:AIR|SCC(?:\s+OnLine)?|SCR|INSC|Cri\.?\s?L\.?\s?J\.?|CrLJ|JT|SCALE|ILR|RCR|Crimes|DLT|MANU)"
_REPORTED = re.compile(rf"(?:[\[(]?\b\d{{4}}[\])]?\s*)?(?:\(?\d{{1,3}}\)?\s+)?\b{_REPORTER}(?:\s*\([A-Za-z.]{{1,8}}\)|\s+[A-Z][A-Za-z.]{{1,8}})?\s*(?:\(?\d{{4}}\)?\s*)?(?:\(\d{{1,2}}\)\s*)?"
                       rf"(?:[A-Z.]{{2,5}}\s+)?\d{{1,6}}\b|\b(?:Appeal|Petition|Application)\s*(?:\([A-Za-z]{{1,8}}\)\s*)?Nos?\.?\s*\d{{1,6}}\s+of\s+\d{{4}}")
_NAME = r"(?:[A-Z][\w.'\u2019-]*|&|of|the|and)"
_PARTIES = re.compile(rf"(?<!\w)((?:{_NAME}\s+){{1,8}})[Vv](?:s|ersus|ERSUS|S)?\b\.?\s+({_NAME}(?:\s+{_NAME}){{0,7}})")
_NO_PARTY = frozenset(_split("the state union india of and others another ors anr see also in however following unlike per relying citing applying thus court supreme high "
                             "this section act code for but as under"))
_NAMED_ACT = re.compile(r"((?:(?:[A-Z][\w-]*|and|of|\([A-Z][\w ]{2,40}\)),?\s+){1,8})(?:Act|Code|Sanhita|Adhiniyam|Rules|Ordinance)\b")


@dataclass(frozen=True)
class Facts:
    """Kept out of ``repr``: they may come from a question (rule R5)."""

    provisions: frozenset[str] = field(default=frozenset(), repr=False)  # "act:BNS:s103(1)": the number stands beside its Act
    sections: frozenset[str] = field(default=frozenset(), repr=False)  # "103(1)": every section or article, of whatever Act
    acts: frozenset[str] = field(default=frozenset(), repr=False)  # codes of the Acts we know
    other_acts: tuple[frozenset[str], ...] = field(default=(), repr=False)  # the words in the names of others
    cases: frozenset[str] = field(default=frozenset(), repr=False)  # "19802scc684"
    parties: tuple[frozenset[str], ...] = field(default=(), repr=False)  # the words that tell one case from others
    amounts: frozenset[tuple[float, str]] = field(default=frozenset(), repr=False)
    dates: frozenset[date] = field(default=frozenset(), repr=False)
    years: frozenset[int] = field(default=frozenset(), repr=False)

    def __or__(self, other: Facts) -> Facts:
        return Facts(self.provisions | other.provisions, self.sections | other.sections, self.acts | other.acts, (*self.other_acts, *other.other_acts),
                     self.cases | other.cases, (*self.parties, *other.parties), self.amounts | other.amounts, self.dates | other.dates, self.years | other.years)


def letters(text: str) -> str:
    """Letters and digits only, without the numbers of footnotes: "2[imprisonment for life]"."""
    return re.sub(r"[\W_]+", "", re.sub(r"(?<!\w)\d{1,2}\s*\[", "", text)).lower()


def words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[^\W\d_]{3,}", text.lower()))


def section_labels(text: str) -> list[str]:
    """ "sections 103(1) and 109" -> ["103(1)", "109"]."""
    return [_normal(label) for group in _SECTIONS.finditer(text) for label in _ONE_LABEL.findall(group[0])]


def _normal(label: str) -> str:
    number, bracket, clauses = re.sub(r"\s", "", label).partition("(")
    return number.replace("-", "").upper() + bracket + clauses


def _value(count: str) -> float:
    total = part = 0.0
    for piece in re.findall(rf"{_DIGITS}|[a-z]+", count.lower()):
        if piece == "and":
            continue
        if piece in _TIMES:
            times = _TIMES[piece]
            if times == 100:
                part = (part or 1) * 100
            else:
                total, part = total + (part or 1) * times, 0.0
        else:
            part += _WORDS[piece] if piece in _WORDS else float(piece.replace(",", ""))
    return total + part


def _unit(count: float, unit: str) -> tuple[float, str]:
    name, times = next(value for key, value in _UNITS.items() if unit.lower().startswith(key))
    return count * times, name


def _dates(text: str) -> tuple[set[date], str]:
    """The days named, and the text without them."""
    found = set()
    for pattern in _DATES:
        for match in pattern.finditer(text):
            month = match["month"].lower()
            number = int(month) if month.isdigit() else next(n for n, name in enumerate(_MONTHS, 1) if name.startswith(month[:3]))
            try:
                found.add(date(int(match["year"]), number, int(match["day"])))
            except ValueError:
                continue
        text = pattern.sub(" ", text)
    return found, text


def read_facts(text: str, *, source: bool = False, code: str | None = None) -> Facts:
    """``source``: a text of the law. It supports more than it says in so many words: "a year" is one year, "section 142" in the ``code`` of an Act is one of its own."""
    cases = {letters(m[0]) for m in _REPORTED.finditer(text)}
    parties = tuple(names for m in _PARTIES.finditer(text) if (names := _distinctive(m[1], m[2])))
    rest = _REPORTED.sub(" ", text)
    amounts = {_unit(_value(m[0]), m["unit"]) for m in _AMOUNT.finditer(rest)} | {(_value(m["count"]), "rupee") for m in _MONEY.finditer(rest)}
    if source:
        amounts |= {_unit(1, m["unit"]) for m in _ONE.finditer(rest)}
    dates, rest = _dates(_MONEY.sub(" ", rest))
    read = read_citations(rest, adjacent_only=True)
    provisions, labels = set(read.anchors), set(section_labels(rest)) | {a.rpartition(":")[2][1:] for a in read.anchors}
    if source:
        provisions |= set(extract_cited_sections(text))
        labels |= {a.rpartition(":")[2][1:] for a in provisions}
        if code:
            provisions |= {f"act:{code}:{'a' if code == 'COI' else 's'}{label}" for label in labels}
    acts = {c for start, end, c in act_names(rest) if c != "COI" or rest[start:end][:1].isupper()} | {p.split(":")[1] for p in provisions}
    others = tuple(names for m in _NAMED_ACT.finditer(read.rest) if (names := words(m[1]) - {"the", "and", "this", "that", "said", "section", "under"}))
    return Facts(frozenset(provisions), frozenset(labels), frozenset(acts), others, frozenset(cases), parties, frozenset(amounts), frozenset(dates),
                 frozenset(int(m[0]) for m in _YEAR.finditer(text if source else read.rest)) | {d.year for d in dates})


def _distinctive(first: str, second: str) -> frozenset[str]:
    """Of the first party the words just before the "v.", of the second the first one: "Bachan Singh v. State of Punjab" -> bachan, singh, punjab."""
    def kept(text: str) -> list[str]:
        return [w for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in _NO_PARTY]
    return frozenset((*kept(first)[-2:], *kept(second)[:1]))


def names_section(label: str, known: Iterable[str]) -> bool:
    """Whether "103(1)" is among the known ones, by itself or as a part: "103" and "103(1)(a)" name it too, "103(2)" does not."""
    return any(k == label or label.startswith(f"{k}(") or k.startswith(f"{label}(") for k in known)


def names_provision(anchor: str, known: Iterable[str]) -> bool:
    provision, label = provision_of(anchor), anchor.rpartition(":")[2]
    return names_section(label, (k.rpartition(":")[2] for k in known if provision_of(k) == provision))
