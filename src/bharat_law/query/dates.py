"""Which day is a question about? "on 1 July 2024", "in 2020", "before the BNS".

A day decides which law applies, so nothing is guessed (rule R2): a period in which the law changed, several dates, an
impossible or a future date give a problem to show instead of a day.
"""
from __future__ import annotations

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from bharat_law.legal.acts import ACTS
from bharat_law.query.citations import act_names

_NAMES = {name.lower(): n for n, name in enumerate(calendar.month_name) if name}
_NAMES |= {name.lower(): n for n, name in enumerate(calendar.month_abbr) if name} | {"sept": 9}
_MONTH = "(" + "|".join(sorted(_NAMES, key=len, reverse=True)) + r")\b\.?"
_DAY, _YEAR, _TH = r"(\d{1,2})", r"((?:18|19|20)\d\d)(?!\d)", "(?:st|nd|rd|th)?"
_LEAD = (r"(?:\b(?P<lead>before|prior\s+to|until|till|upto|up\s+to|after|since|from|on|in|during|as\s+of|as\s+on|dated|by|between|"
         r"to|and|year)\s+(?:the\s+)?(?:year\s+)?)")
_DATE = re.compile(
    rf"{_LEAD}?(?<![\w./-])(?:"
    rf"(?P<iso>{_YEAR}(?P<sep>[/.-])(\d\d?)(?P=sep)(\d\d?)(?![\d/-]))"
    rf"|(?P<numeric>{_DAY}[./-]{_DAY}[./-]{_YEAR})"
    r"|(?P<short>\d{1,2}(?P<mark>[./-])\d{1,2}(?P=mark)\d\d(?![\w./-]))"
    r"|(?P<compact>(?:19|20)\d\d(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\w))"
    rf"|(?P<numbers>(?:0?[1-9]|1[0-2])[./-]{_YEAR}(?![\w./-]))"
    rf"|(?P<dmy>{_DAY}{_TH}\s+(?:of\s+)?{_MONTH},?\s+{_YEAR})"
    rf"|(?P<mdy>{_MONTH}\s+{_DAY}{_TH},?\s+{_YEAR})"
    rf"|(?P<month>{_MONTH},?\s+{_YEAR})"
    rf"|(?P<decade>{_YEAR}'?s\b)"
    rf"|(?P<year>{_YEAR}(?!\w)(?!\s*(?:rupees|rs\b|people|persons|INSC|SCC|\()))"
    rf"|(?P<partial>(?:0?[1-9]|[12]\d|3[01])[./](?:0?[1-9]|1[0-2])(?![\w./-])|{_DAY}{_TH}\s+(?:of\s+)?{_MONTH}|{_MONTH}\s+{_DAY}{_TH}(?!\w)))",
    re.IGNORECASE)
_DAYS = {"on", "before", "prior to", "after", "since", "until", "till", "upto", "up to", "as of", "as on", "dated"}  # "on 30 June", without a year
# "enacted in 2023", "changed in 2018": when something happened, not the day whose law is asked about
_EVENT = re.compile(r"\b(?:enacted|passed|introduced|published|notified|assented|amend(?:ed|ments?)|inserted|added|substituted|changed?|replaced|"
                    r"modified|repealed|decided|delivered|came\s+into\s+(?:force|effect))\b(?:\s+\w+){0,3}?\s*$", re.IGNORECASE)
# A day of birth is not a day whose law is asked about either, and it must not hide the day of the offence
_BIRTH = re.compile(r"\b(?:born|birth|d\.?o\.?b)\b[\s.:,-]*(?:(?:is|was)\s+)?$", re.IGNORECASE)
_COMMENCED = re.compile(r"\s+(?:(?:came|comes?|coming|went|was\s+brought)\s+in(?:to)?\s+(?:force|effect)|(?:was|were)\s+(?:enforced|enacted|notified)|"
                        r"commenced|started|took\s+effect)\b", re.IGNORECASE)
_BEFORE = re.compile(r"\b(?:before|prior\s+to)\s+(?:the\s+)?$", re.IGNORECASE)
_NEW_LAWS = re.compile(r"\b(?:before|prior\s+to)\s+(?:the\s+)?(?:three\s+)?new\s+(?:criminal\s+)?(?:laws?|codes?|acts?)\b", re.IGNORECASE)
_NEW_LAWS_FROM = ACTS["BNS"].in_force_from
_CHANGES = sorted({d for act in ACTS.values() for d in (act.in_force_from, act.repealed_on) if d})
_BACK, _FORWARD = {"before", "prior to"}, {"after", "since", "from"}


def spell(day: date) -> str:
    return f"{day.day} {day:%B %Y}"


@dataclass(frozen=True)
class Dates:
    """The period named, both ends included; None is open. Kept out of ``repr`` like the question (rule R5)."""

    start: date | None = field(default=None, repr=False)
    end: date | None = field(default=None, repr=False)
    phrases: tuple[str, ...] = field(default=(), repr=False)
    problem: str | None = field(default=None, repr=False)
    event: bool = field(default=False, repr=False)  # the date says when something happened: "enacted in 2023"
    rest: str = field(default="", repr=False)  # the question without its dates, nor the Act of "before the BNS"
    topic: str = field(default="", repr=False)  # the same as running text: what to search for once the date is a filter

    @property
    def year_from(self) -> int | None:
        return self.start.year if self.start else None

    @property
    def year_to(self) -> int | None:
        return self.end.year if self.end else None

    def as_of(self, today: date) -> tuple[date | None, str | None]:
        """The day whose law is asked about, or why it is not clear. (None, None): the question names no day."""
        if self.problem:
            return None, self.problem
        first = self.start or self.end
        if first is None or self.event:
            return None, None
        if first > today:
            return None, f"{spell(first)} is in the future: what the law will be is not known."
        end = min(self.end or today, today)
        if self.start is not None:
            change = next((c for c in _CHANGES if self.start < c <= end), None)
            if change:
                return None, f"The criminal law changed on {spell(change)}, within the period named. Give the exact day."
        return (end if self.end else None), None  # "after 1 July 2024": the law of today


def _period(match: re.Match[str]) -> tuple[date, date]:
    """First and last day of what was written. ValueError for a day that does not exist."""
    if match["short"]:
        day, month, short = (int(p) for p in re.split(r"[./-]", match["short"]))
        return date(2000 + short, month, day), date(2000 + short, month, day)
    if match["compact"]:
        whole = date(int(match["compact"][:4]), int(match["compact"][4:6]), int(match["compact"][6:]))
        return whole, whole
    kind = next(k for k in ("iso", "numeric", "dmy", "mdy", "month", "numbers", "decade", "year") if match[k])
    parts = [p for p in re.split(r"[\s,./-]+", re.sub(r"\bof\b", " ", match[kind], flags=re.IGNORECASE)) if p]
    if kind == "year":
        return date(int(parts[0]), 1, 1), date(int(parts[0]), 12, 31)
    if kind == "decade":
        year = int(parts[0][:4])
        return date(year, 1, 1), date(year + (9 if year % 10 == 0 else 0), 12, 31)
    if kind in ("month", "numbers"):
        year, month = int(parts[1]), int(parts[0]) if kind == "numbers" else _NAMES[parts[0].lower()]
        return date(year, month, 1), date(year, month, calendar.monthrange(year, month)[1])
    if kind == "iso":
        year, month, day = (int(p) for p in parts)
    elif kind == "numeric":
        day, month, year = (int(p) for p in parts)
    else:
        named, number = (parts[1], parts[0]) if kind == "dmy" else (parts[0], parts[1])
        day, month, year = int(re.sub(r"\D", "", number)), _NAMES[named.lower()], int(parts[2])
    return date(year, month, day), date(year, month, day)


def read_dates(text: str, today: date) -> Dates:
    """``today`` only bounds what is read; the caller asks for the day with ``as_of``."""
    names = act_names(text)
    spans: list[tuple[int, int]] = []
    phrases: list[str] = []
    periods: dict[tuple[date | None, date | None], str] = {}
    leads: list[str] = []
    event = born = False
    bounds: list[tuple[int, int]] = []  # Acts that only stand for a date
    for match in _DATE.finditer(text):
        lead = " ".join((match["lead"] or "").lower().split())
        if match["year"] and not lead:
            continue  # a bare number, or "Indian Penal Code, 1860"
        if match["partial"] and lead not in _DAYS:
            continue  # "34/9", or "section 1 may apply"
        spans.append(match.span())
        if _BIRTH.search(text[max(0, match.start() - 60):match.start()]):
            born = True
            continue
        phrases.append(match[0].strip())
        event = event or lead not in _BACK and bool(_EVENT.search(text[max(0, match.start() - 60):match.start()]))
        if match["short"] and 2000 + int(match["short"][-2:]) > today.year:
            return Dates(phrases=tuple(phrases), problem=f"{match['short']} is not clear: write the year in full.", rest=_cut(text, spans))
        if match["partial"]:
            return Dates(phrases=tuple(phrases), problem=f"{match['partial']} is not clear: write the date with its year.", rest=_cut(text, spans))
        try:
            first, last = _period(match)
        except ValueError:
            written = match[0][len(match["lead"] or ""):].strip()
            return Dates(phrases=tuple(phrases), problem=f"{written} is not a date.", rest=_cut(text, spans))
        if lead in _BACK:
            period: tuple[date | None, date | None] = (None, first - timedelta(days=1))
        elif lead in ("until", "till", "upto", "up to") and first == last:
            period = (None, first - timedelta(days=1))  # "until 1 July 2024" is about what that day ended
        elif lead in ("until", "till", "upto", "up to", "by"):
            period = (None, last)
        elif lead == "after":
            period = (last + timedelta(days=1), None)
        elif lead in _FORWARD:
            period = (first, None)
        else:
            period = (first, last)
        periods.setdefault(period, match[0])
        leads.append(lead)
    for start, end, code in names:  # "before the BNS", but not "before BNS 103"
        before = _BEFORE.search(text, 0, start)
        if before and code in ACTS and not re.match(r"[\s,]*(?:(?:section|sec|s)\b\.?)?\s*\d", text[end:]):
            periods.setdefault((None, ACTS[code].in_force_from - timedelta(days=1)), text[before.start():end])
            spans.append((before.start(), start))
            bounds.append((start, after.end() if (after := _COMMENCED.match(text, end)) else end))
    if new := _NEW_LAWS.search(text):
        periods.setdefault((None, _NEW_LAWS_FROM - timedelta(days=1)), new[0])
        spans.append(new.span())
    rest = _cut(text, [*spans, *bounds])
    topic = re.sub(r"\s+([?.,;:!])", r"\1", " ".join(rest.split())).lstrip(" ,;:")
    if not periods:
        return Dates(rest=rest, topic=topic, event=born)
    if len(periods) == 1:
        start_day, end_day = next(iter(periods))
        return Dates(start_day, end_day, tuple(phrases) or tuple(periods.values()), event=event, rest=rest, topic=topic)
    if len(periods) == 2 and len(leads) == 2 and (leads[0], leads[1]) in {("between", "and"), ("from", "to"), ("from", "till"), ("from", "until")}:
        (first_day, _), (_, last_day) = periods
        return Dates(first_day, last_day, tuple(phrases), event=event, rest=rest, topic=topic)
    return Dates(phrases=tuple(phrases), rest=rest,
                 problem="The question names several dates. Give the one whose law you want to know.")


def _cut(text: str, spans: list[tuple[int, int]]) -> str:
    kept = list(text)
    for start, end in spans:
        kept[start:end] = " " * (end - start)
    return "".join(kept)
