"""What a text names that can be looked up: sections, Acts, cases, amounts, dates. The same reader is used for an answer and for its sources, so both can be compared."""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

from bharat_law.ingest.citations import extract_cited_sections
from bharat_law.query.citations import FIGURE, act_names, read_citations
from bharat_law.retrieval.types import provision_of


def _split(text: str) -> list[str]:
    return text.split()


_UNITS = {"year": ("month", 12), "yr": ("month", 12), "month": ("month", 1), "week": ("day", 7), "day": ("day", 1), "hour": ("hour", 1), "rupee": ("rupee", 1),
          "per": ("percent", 1), "%": ("percent", 1), "fortnight": ("day", 14), "decade": ("month", 120)}
_UNIT = r"(?:(?:years?|yrs?|months?|weeks?|days?|hours?|rupees?|per\s?cent|percent|fortnights?|decades?)\b|%)"
_WORDS = {word: n for n, word in enumerate(_split(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen"))}
_WORDS |= {word: 10 * n for n, word in enumerate(_split("twenty thirty forty fifty sixty seventy eighty ninety"), 2)}
_TIMES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lac": 100_000, "million": 1_000_000, "crore": 10_000_000, "billion": 1_000_000_000}
_DIGITS = r"\d{1,3}(?:,\d{2,3}){1,3}|\d{1,9}(?:\.\d{1,2})?"
# "twenty-four" and "one hundred and twenty" are one number, "five and ten" and "5-10" are two
_LOW = rf"(?:(?:{'|'.join(w for w, n in _WORDS.items() if n >= 20)})(?:[-\s]+(?:{'|'.join(w for w, n in _WORDS.items() if 0 < n < 10)}))?|{'|'.join(w for w, n in _WORDS.items() if n < 20)})\b"
_NUMBER = rf"(?:(?:{_DIGITS})(?:\s+hundred\b)?|(?:{_LOW}\s+)?hundred\b(?:\s+(?:and\s+)?{_LOW})?|{_LOW})"
_RUPEES = r"(?:lakhs?|lacs?|crores?)\b"  # of what is seldom said
_BIG = rf"(?:(?:thousand|millions?|billions?)\b|{_RUPEES})"
_COUNT = rf"(?:{_NUMBER}\s*{_BIG}(?:\s+(?:and\s+)?{_NUMBER}(?:\s*{_BIG})?){{0,3}}|{_NUMBER})"
_JOINED = r"\s*(?:to|or|and|-|\u2013|/)\s*"
_AMOUNT = re.compile(rf"(?<![\w.,])(?!(?:1[89]|20)\d\d\b(?!\s*-?\s*{_UNIT}))(?P<count>{_COUNT})(?P<half>\s+and\s+a\s+half\b|\s?\u00bd)?"
                     rf"(?=(?:(?:\s*,\s*{_NUMBER}){{0,3}}{_JOINED}{_COUNT})?(?:\s*[(\[]\s*{_COUNT}\s*[)\]])?\s*[)\]]?(?:\s+or\s+(?:more|less))?"
                     rf"(?:\s+(?:full|whole|complete|calendar|more|further|additional))?\s*-?\s*(?P<unit>{_UNIT}))", re.IGNORECASE)
_MONEY = re.compile(rf"(?:\bRs\.?|\bINR|\u20b9|\brupees?)\s*(?P<a>{_COUNT})|(?<![\w.,])(?P<b>{_COUNT})(?=\s*/-)|(?<![\w.,])(?P<c>{_NUMBER}\s*{_RUPEES}(?:\s+(?:and\s+)?{_NUMBER}\s*{_BIG})*)"
                    r"|\bfine\s+(?:of|up\s+to|of\s+up\s+to)\s+(?P<d>\d{1,3}(?:,\d{2,3})+|\d{3,9})\b(?!\s*rupees)", re.IGNORECASE)
_ONE = re.compile(rf"\ban?\s+(?P<unit>{_UNIT})", re.IGNORECASE)
_LONG = re.compile(r"\ban?\s+(?P<unit>decade|fortnight)\b", re.IGNORECASE)
_PEOPLE = r"(?:persons?|people|members?|offenders?)\b"
_GROUP = re.compile(rf"(?<![\w.,])(?P<a>{_COUNT})\s+or\s+more\s+{_PEOPLE}|\b(?:group|mob|gang|crowd)\s+of\s+(?:at\s+least\s+)?(?P<b>{_COUNT})|\bat\s+least\s+(?P<c>{_COUNT})\s+{_PEOPLE}", re.IGNORECASE)
_PERSONS = re.compile(rf"(?<![\w.,])(?P<a>{_COUNT})\s+{_PEOPLE}", re.IGNORECASE)
_MULTIPLE = re.compile(rf"(?:(?<![\w.,])(?P<count>{_COUNT})\s+times|\b(?P<word>twice|double|thrice|triple))(?=\s+(?:the|that|this|its)\b)", re.IGNORECASE)
_PARTS_OF = {"half": 2, "halves": 2, "third": 3, "thirds": 3, "fourth": 4, "fourths": 4, "quarter": 4, "quarters": 4, "fifth": 5, "fifths": 5}
_PART = re.compile(r"\b(?P<top>one|two|three|four)[-\s]+(?P<name>half|halves|thirds?|fourths?|quarters?|fifths?)\b(?!\s+(?:part(?:y|ies)|persons?|time)\b)|\ba\s+(?P<alone>third|fourth|quarter|fifth)\s+of\b"
                   r"|\b(?P<half>half)\s+(?:of|the)\b|(?<![\w/.,])(?P<n>[1-9])/(?P<m>[2-9])\b(?=(?:\s*(?:or|and)\s*\d/\d)?\s+of\b)", re.IGNORECASE)

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")
_MONTH = r"(?P<month>" + "|".join(f"{m[:3]}(?:{m[3:]})?" if len(m) > 3 else m for m in _MONTHS) + r"|sept)\.?"
_DATES = (re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?{_MONTH},?\s+(?P<year>\d{{4}})\b", re.IGNORECASE),
          re.compile(rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+(?P<year>\d{{4}})\b", re.IGNORECASE),
          re.compile(r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\b"),
          re.compile(r"\b(?P<day>\d{1,2})[./-](?P<month>\d{1,2})[./-](?P<year>\d{4})\b"))
_MONTH_ONLY = re.compile(rf"\b{_MONTH},?\s+(?:of\s+)?(?P<year>(?:1[89]|20)\d\d)\b", re.IGNORECASE)
_YEAR = re.compile(r"(?<![\w.,/])(?:1[89]|20)\d\d(?![\w/]|,\d)")

_CLAUSE = r"(?:\s?\((?:\d{1,3}[A-Z]?|[a-z]{1,4})\))"
_LABEL = rf"\d{{1,3}}(?!\d)(?:-?[A-Z]{{1,2}}(?![A-Za-z]))?{_CLAUSE}*"
_FIRST_LABEL = _LABEL.replace("{1,3}", "{1,6}", 1)  # no Act has so many sections, which is the point: such a number has to be noticed
_KEYWORD = r"(?:sections?|secs?\.?|ss?(?:\.|(?=\s?\d))|§+|articles?|arts?\.?|u/ss?\.?)(?:\s*(?:nos?\.?|numbers?)(?=\s*\d))?(?:[\s:\u2013-]*|\s*\((?=\d{2,3}[A-Z]?\)))"
# not "section 187(3), 60, 90 or more days"
_LISTED = rf"(?:\s*(?:,|/|&|-|\u2013|\band\b|\bor\b|\bto\b|\bread\s+with\b|\br/w\b)){{1,2}}\s*(?!{FIGURE})(?:{_KEYWORD})?{_LABEL}(?!(?:\s*(?:,|or|and|/)\s*(?:\d{{1,3}}|more)){{0,3}}\s*-?\s*{_UNIT})"
_SECTIONS = re.compile(rf"(?<![\w.'\u2019])(?<!sub-)(?<!sub )(?:{_KEYWORD})(?!{FIGURE}){_FIRST_LABEL}(?:{_LISTED})*", re.IGNORECASE)
_SPAN = re.compile(rf"((?<![\w.'\u2019])(?:sections?|ss?\.|articles?)\s*\d{{1,3}}[A-Z]{{0,2}})\s*(?:to|-|\u2013)\s*(?=\d{{1,3}}\b(?!\s*-?\s*{_UNIT}))", re.IGNORECASE)  # "sections 101 to 106"
_ONE_LABEL = re.compile(_FIRST_LABEL, re.IGNORECASE)

_REPORTER = r"(?:AIR|SCC(?:\s+OnLine)?|SCR|INSC|Cri\.?\s?L\.?\s?J\.?|CrLJ|JT|SCALE|ILR|RCR|Crimes|DLT|MANU)"
_REPORTED = re.compile(rf"(?:[\[(]?\b\d{{4}}[\])]?\s*)?(?:\(?\d{{1,3}}\)?\s+)?\b{_REPORTER}(?:\s*\([A-Za-z.]{{1,8}}\)|\s+[A-Z][A-Za-z.]{{1,8}})?\s*(?:\(?\d{{4}}\)?\s*)?(?:\(\d{{1,2}}\)\s*)?"
                       rf"(?:[A-Z.]{{2,5}}\s+)?\d{{1,6}}\b|\b(?:Appeal|Petition|Application)\s*(?:\([A-Za-z]{{1,8}}\)\s*)?Nos?\.?\s*\d{{1,6}}\s+of\s+\d{{4}}")
_NAME = r"(?:[A-Z][\w.'\u2019-]*|&|of|the|and)"
_PARTIES = re.compile(rf"(?<!\w)((?:{_NAME}\s+){{1,8}})(?:[-\u2013]\s?)?[Vv](?:s|ersus|ERSUS|S|/s|/S)?\b\.?(?:\s?[-\u2013])?\s+({_NAME}(?:\s+{_NAME}){{0,7}})")
_NO_PARTY = frozenset(_split("the state union india of and others another ors anr see also in however following unlike per relying citing applying thus court supreme high "
                             "this section act code for but as under government govt smt shri mrs private pvt limited ltd company"))
_WHOSE = re.compile(r"\b(?:the\s+)?(?:state|union|government|govt\.?|republic)\s+of\b.*|\(.*", re.IGNORECASE)  # "State of U.P." is also "State of Uttar Pradesh"
_CAPITAL = r"[A-Z][\w.-]+(?:\s+[A-Z][\w.-]+)"
_HOLDS = r"held|ruled|decided|observed|said|stated|found|explained|clarified|laid\s+down|upheld|struck"
_SHORT = re.compile(rf"\b[Ii]n\s+(?P<a>{_CAPITAL}{{1,3}})\s*,?\s+(?:the\s+)?(?:(?:Supreme|High|Apex)\s+)?(?:[Cc]ourt|[Bb]ench|it\s+was\s+held)\b"
                    rf"|\b(?P<b>{_CAPITAL}{{0,3}})['\u2019]s\s+case\b|\b[Tt]he\s+(?P<c>{_CAPITAL}{{0,3}})\s+(?:case|judge?ment|ruling|decision|verdict)\b"
                    rf"|\b[Ii]n\s+[Rr]e:?\s+(?P<d>{_CAPITAL}{{0,3}})|\b[Cc]ourt\s+in\s+(?P<e>{_CAPITAL}{{1,3}})\s*,?\s+(?:has\s+)?(?:{_HOLDS})\b|\b(?:{_HOLDS})\s+in\s+(?P<f>{_CAPITAL}{{1,3}})")
_NO_CASE = _NO_PARTY | frozenset(_split("apex bench constitution constitutional indian penal evidence criminal procedure sanhita adhiniyam law commission parliament article chapter part "
                                        "schedule new delhi pradesh nadu bengal jammu kashmir january february march april may june july august september october november "
                                        "december magistrate sessions division full trial landmark"))
_NAMED_ACT = re.compile(r"((?:(?:[A-Z][\w-]*|and|of|\([A-Z][\w ]{2,40}\)),?\s+){1,8})(?:Act|Code|Sanhita|Adhiniyam|Rules|Ordinance)\b")


@dataclass(frozen=True)
class Facts:
    """Kept out of ``repr``: they may come from a question (rule R5)."""

    provisions: frozenset[str] = field(default=frozenset(), repr=False)  # "act:BNS:s103(1)": the number stands beside its Act
    sections: frozenset[str] = field(default=frozenset(), repr=False)  # "103(1)": every section or article, of whatever Act
    acts: frozenset[str] = field(default=frozenset(), repr=False)  # codes of the Acts we know
    other_acts: tuple[frozenset[str], ...] = field(default=(), repr=False)  # the words in the names of others
    cases: frozenset[str] = field(default=frozenset(), repr=False)  # "19802scc684"
    parties: tuple[tuple[str, ...], ...] = field(default=(), repr=False)  # of each case the last words of the first party, and the first word of the second or ""
    amounts: frozenset[tuple[float, str]] = field(default=frozenset(), repr=False)
    dates: frozenset[date] = field(default=frozenset(), repr=False)
    months: frozenset[tuple[int, int]] = field(default=frozenset(), repr=False)  # "in January 2024"
    years: frozenset[int] = field(default=frozenset(), repr=False)

    def __or__(self, other: Facts) -> Facts:
        return Facts(self.provisions | other.provisions, self.sections | other.sections, self.acts | other.acts, (*self.other_acts, *other.other_acts),
                     self.cases | other.cases, (*self.parties, *other.parties), self.amounts | other.amounts, self.dates | other.dates,
                     self.months | other.months, self.years | other.years)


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
        piece = piece.removesuffix("s") if piece not in _WORDS else piece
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


def _amounts(text: str, *, source: bool) -> set[tuple[float, str]]:
    found = {_unit(_value(m["count"]) + (.5 if m["half"] else 0), m["unit"]) for m in _AMOUNT.finditer(text)}
    found |= {(_value(next(filter(None, m.groups()))), "rupee") for m in _MONEY.finditer(text)}
    found |= {_unit(1, m["unit"]) for m in (_ONE if source else _LONG).finditer(text)}
    people = {(_value(next(filter(None, m.groups()))), "person") for pattern in ((_GROUP, _PERSONS) if source else (_GROUP,)) for m in pattern.finditer(text)}
    found |= {(count, unit) for count, unit in people if source or count > 1}  # "one or more persons" says nothing
    for m in _MULTIPLE.finditer(text):
        found.add((_value(m["count"]) if m["count"] else 3.0 if m["word"].lower() in ("thrice", "triple") else 2.0, "times"))
    for m in _PART.finditer(text):
        top = _WORDS[m["top"].lower()] if m["top"] else int(m["n"] or 1)
        bottom = int(m["m"]) if m["m"] else _PARTS_OF[(m["name"] or m["alone"] or m["half"]).lower()]
        found.add((round(top / bottom, 4), "part"))
    return found


def _dates(text: str) -> tuple[set[date], str]:
    """The days named, and the text without them."""
    found = set()
    for pattern in _DATES:
        for match in pattern.finditer(text):
            try:
                found.add(date(int(match["year"]), _month(match["month"]), int(match["day"])))
            except ValueError:
                continue
        text = pattern.sub(" ", text)
    return found, text


def first_day(text: str) -> tuple[int, ...] | None:
    """The day, the month or the year with which a text begins: (2024, 7, 1), (2024, 7) or (2024,)."""
    for pattern in (*_DATES, _MONTH_ONLY):
        if m := pattern.match(text):
            return (int(m["year"]), _month(m["month"]), *([int(m["day"])] if "day" in m.groupdict() else []))
    return (int(m[0]),) if (m := _YEAR.match(text)) else None


def read_facts(text: str, *, source: bool = False, code: str | None = None) -> Facts:
    """``source``: a text of the law. It supports more than it says in so many words: "a year" is one year, "section 142" in the ``code`` of an Act is one of its own."""
    cases = {letters(m[0]) for m in _REPORTED.finditer(text)}
    rest = _REPORTED.sub(" ", text)
    dates, rest = _dates(rest)
    amounts = _amounts(_SECTIONS.sub(" ", rest), source=source)
    rest = _MONEY.sub(" ", rest)
    if not source:
        rest = _SPAN.sub(r"\1 and ", rest)
    read = read_citations(rest, adjacent_only=True)
    provisions, labels = set(read.anchors), set(section_labels(rest)) | {a.rpartition(":")[2][1:] for a in read.anchors}
    if source:
        provisions |= set(extract_cited_sections(read.rest))  # what the strict reader left: "IPC s. 302, now BNS s. 103" is no section 302 of the BNS
        labels |= {a.rpartition(":")[2][1:] for a in provisions}
        if code:  # not "replaces IPC s. 302"
            provisions |= {f"act:{code}:{'a' if code == 'COI' else 's'}{label}" for label in section_labels(read.rest)}
    acts = {c for start, end, c in act_names(rest) if c != "COI" or rest[start:end][:1].isupper()} | {p.split(":")[1] for p in provisions}
    others = tuple(names for m in _NAMED_ACT.finditer(read.rest) if (names := words(m[1]) - {"the", "and", "this", "that", "said", "section", "under"}))
    return Facts(frozenset(provisions), frozenset(labels), frozenset(acts), others, frozenset(cases), () if source else _parties(text), frozenset(amounts), frozenset(dates),
                 frozenset((int(m["year"]), _month(m["month"])) for m in _MONTH_ONLY.finditer(rest)),
                 frozenset(int(m[0]) for m in _YEAR.finditer(text if source else read.rest)) | {d.year for d in dates})


def _month(name: str) -> int:
    return int(name) if name.isdigit() else next(n for n, month in enumerate(_MONTHS, 1) if month.startswith(name.lower()[:3]))


def _parties(text: str) -> tuple[tuple[str, ...], ...]:
    """ "Bachan Singh v. State of Punjab" -> (bachan, singh, ""), "Kehar Singh v. Delhi Administration" -> (kehar, singh, delhi)."""
    def kept(name: str) -> list[str]:
        return [w for w in re.findall(r"[^\W\d_]{3,}", _WHOSE.sub(" ", name).lower()) if w not in _NO_PARTY]

    found = []
    for m in _PARTIES.finditer(text):
        first, second = kept(m[1])[-2:], kept(m[2])[:1]
        if first or second:
            found.append((*first, *(second or [""])))
    for m in _SHORT.finditer(_PARTIES.sub(" ", text)):
        name = next(filter(None, m.groups()))
        names = [w for w in re.findall(r"[^\W\d_]{3,}", name.lower()) if w not in _NO_PARTY]
        if names and not name.isupper() and not _NO_CASE & set(re.findall(r"[^\W\d_]+", name.lower())) and not act_names(name):
            found.append((*names[-2:], ""))
    return tuple(found)


def names_section(label: str, known: Iterable[str]) -> bool:
    """Whether "103(1)" is among the known ones, by itself or as a part: "103" and "103(1)(a)" name it too, "103(2)" does not."""
    return any(k == label or label.startswith(f"{k}(") or k.startswith(f"{label}(") for k in known)


def names_provision(anchor: str, known: Iterable[str]) -> bool:
    provision, label = provision_of(anchor), anchor.rpartition(":")[2]
    return names_section(label, (k.rpartition(":")[2] for k in known if provision_of(k) == provision))
