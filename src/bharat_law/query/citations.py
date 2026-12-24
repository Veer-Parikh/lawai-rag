"""Which sections does a question name? Looser than ``ingest.citations``, which reads judgments.

People type "498A IPC", "section 65b evidence act" and "BNS 103 (2)". A number counts as a section when it stands next to
the name of an Act, or follows the word "section" while the question names exactly one Act. What is unclear is not guessed:
it is reported in ``either``, ``notes`` and ``numbers``, so that no answer passes over it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from bharat_law.legal.acts import ACTS


@dataclass(frozen=True)
class Citations:
    anchors: tuple[str, ...]  # "act:IPC:s302", "act:BNS:s103(2)", "act:COI:a21", in the order named
    unknown_act: bool  # a section of an Act that is not in our list
    acts: tuple[str, ...] = ()  # codes of the Acts named, with or without a section
    rest: str = field(default="", repr=False)  # the question without the citations and the names of Acts
    unsure: bool = False  # "ipc 498 a punishment": section 498, or 498A?
    either: tuple[str, ...] = field(default=(), repr=False)  # "BNS section 354 IPC": the two sections it can mean
    notes: tuple[str, ...] = field(default=(), repr=False)  # how something that is not clear was read
    numbers: tuple[str, ...] = field(default=(), repr=False)  # everything with a digit that was not read
    stray: tuple[str, ...] = field(default=(), repr=False)  # those that are no amount ("10 years") and no label ("FIR No. 123")


def _abbreviation(letters: str) -> str:
    """"ipc" -> "ipc", "i.p.c.", "i. p. c."; not "i p c": "BNS s. 103" must not become the BNSS."""
    return r"(?:" + r"\.?".join(letters) + r"\.?|" + r"\. ".join(letters) + r"\.?)"


_BHARATIYA = "bh?arati?ya"  # also "Bhartiya", as many courts write it

# Codes are those of the anchors: the criminal Acts, then the central Acts of sources/manifests/t1_central_acts.yaml,
# whether or not we hold their text: naming a missing Act must not look like naming none.
_ACTS: dict[str, tuple[str, ...]] = {
    "IPC": (_abbreviation("ipc"), "(?:indian )?penal code"),
    "CrPC": (r"cr\.? ?p\.? ?c\.?", "code of criminal procedure", "criminal procedure code"),
    "IEA": ("iea", "(?:indian )?evidence act"),
    "BNSS": (_abbreviation("bnss"), rf"(?:{_BHARATIYA} ?)?nagarika? suraksha sanhita"),
    "BNS": (_abbreviation("bns"), f"(?:{_BHARATIYA} )?nyaya? sanhita"),
    "BSA": (_abbreviation("bsa"), f"(?:{_BHARATIYA} )?sakshya adhiniyam"),
    "COI": ("(?:indian )?constitution(?: of india)?",),
    "ndps-act-1985": (_abbreviation("ndps") + "(?: act)?", "narcotic drugs(?: and psychotropic substances)? act"),
    "arms-act-1959": ("arms act",),
    "pc-act-1988": (r"p\.? ?c\.? act", "prevention of corruption act"),
    "pocso-act-2012": ("pocso(?: act)?", "protection of children from sexual offences act"),
    "uapa-1967": (_abbreviation("uapa"), r"unlawful activities \(?prevention\)? act"),
    "pmla-2002": (_abbreviation("pmla"), "prevention of money[ -]laundering act"),
    "it-act-2000": (r"i\.? ?t\.? act", "information technology act"),
    "jj-act-2015": (r"j\.? ?j\.? act", r"juvenile justice(?: \(care and protection of children\))? act"),
    "dowry-prohibition-act-1961": ("dowry prohibition act",),
    "pwdva-2005": ("pwdva", "(?:protection of women from )?domestic violence act"),
    "sc-st-poa-1989": (r"sc ?/? ?st(?: \(?(?:poa|prevention of atrocities)\)?)? act",
                       r"scheduled castes and (?:the )?scheduled tribes \(prevention of atrocities\) act"),
    "probation-of-offenders-act-1958": ("probation of offenders act",),
    "ni-act-1881": (r"n\.? ?i\.? act", "negotiable instruments act"),
    "mv-act-1988": (r"m\.? ?v\.? act", "motor vehicles act"),
    "explosive-substances-act-1908": ("explosive substances act",),
    "itpa-1956": ("itpa", r"immoral traffic \(?prevention\)? act"),
    "official-secrets-act-1923": ("official secrets act",),
    "crpc-identification-act-2022": (r"criminal procedure \(identification\) act",),
    "extradition-act-1962": ("extradition act",),
    "cpc-1908": (_abbreviation("cpc"), "code of civil procedure", "civil procedure code"),
}
_NAMES = sorted(((pattern, code) for code, patterns in _ACTS.items() for pattern in patterns), key=lambda p: -len(p[0]))
_ACT = r"(?<![A-Za-z])(?:" + "|".join(p for p, _ in _NAMES) + r")(?![A-Za-z])"
_ACT_RE = re.compile(_ACT, re.IGNORECASE)
_ACT_YEAR_RE = re.compile(r"(?:,?\s*\(?|\s+of\s+)((?:18|19|20)\d\d)\)?(?!\d)")  # "Indian Penal Code, 1860"
_YEAR_BEFORE_RE = re.compile(r"(?<!\d)((?:18|19|20)\d\d)\s+$")  # "the 1898 CrPC"
_YEARS = {"IPC": {1860}, "CrPC": {1973, 1974}, "IEA": {1872}, "BNS": {2023}, "BNSS": {2023}, "BSA": {2023}, "COI": {1949, 1950}}
_CODES = [(re.compile(pattern, re.IGNORECASE), code) for pattern, code in _NAMES]

_SECTION = r"(?:u/ss?\.?|sections?|secs?\.?|(?<!\w')ss?(?:\.|(?=\s?\d))|§+)\s*(?:nos?\.?\s*|numbers?\s*)?"  # "she's 16" is no section
_ARTICLE = r"(?:articles?|arts?\.?)\s*(?:nos?\.?\s*)?"
_YEAR = r"(?:18|19|20)\d\d(?!\d)"
_CLAUSE = r"(?:\s?\((?:\d{1,3}[a-z]?|[a-z]|[ivxl]{2,6})\))"
_NUM = rf"(?!{_YEAR})\d{{1,4}}(?!\d)(?:-?[a-z]{{1,2}}(?![a-z]))?{_CLAUSE}*"
_UNIT = (r"(?:%|(?:years?|yrs?|months?|weeks?|days?|hours?|lakhs?|crores?|rupees|per\s*cent|percent|people|persons?|men|women|accused|times|"
         r"judges?|offences?|sections?|cases?|(?:new|old)(?!\s+(?:section|number|law|code|provision)\b)|kinds?|types?|ways|points?)\b)")
# A figure that follows a section: "section 187(3), 60 or 90 days", "section 103(2), 5 or more persons", "section 479, 1/2 of the maximum"
FIGURE = (r"(?:(?:\d{1,2}\s*(?:to|or|and|-|\u2013|/)\s*)?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?\s*(?:\(\w+\)\s*)?(?:or\s+(?:more|less|fewer)\b|/-|-?\s*(?:%|(?:years?|yrs?|months?|weeks?|"
          r"days?|hours?|lakhs?|lacs?|crores?|thousand|rupees|per\s*cent|percent|times)\b))|\d{1,2}\s+(?:persons?|people|conditions?|kinds?|types?|punishments?|situations?|exceptions?|"
          r"things|elements?|requirements?|ways|categories|grounds|steps|stages|forms|witnesses|reasons|rules|factors|points|circumstances|ingredients|main|different)\b"
          r"|[1-9]/[2-9]\b(?=(?:\s*(?:or|and)\s*\d/\d)?\s+of\s+(?:the\s+)?(?:maximum|longest|total|sentence|term|period|punishment|amount)\b))")
_RANGE = r"\s*(?:-|\bto\b|\btill\b|\bthrough\b|\bup\s?to\b)\s*"
_LONGEST_RANGE = 10
_JOIN = (rf"(?:{_RANGE}(?=(?:{_SECTION}|{_ARTICLE})?\d)"
         r"|\s*(?:/|,|&|\+|\band\b|\bor\b|\bread\s+with\b|\br/w\b|\bvs?\b\.?|\bversus\b|\bv/s\b)\s*"
         rf"(?!{FIGURE})"
         rf"|\s+(?=\d{{2,3}}[a-z]{{0,2}}(?:[\s,.?]|$)(?!\s*{_UNIT})))")  # "498A 406 506 34"
_GROUP_RE = re.compile(
    rf"(?<![\w./])(?<!\d-)(?:(?P<article>{_ARTICLE}){_NUM}(?:{_JOIN}(?:{_ARTICLE})?{_NUM})*"
    rf"|(?P<section>{_SECTION})?{_NUM}(?:{_JOIN}(?:{_SECTION})?{_NUM})*)(?!\w|[/.-]\d)", re.IGNORECASE)
_VERSUS_RE = re.compile(r"\bv(?:s|ersus|/s)?\b", re.IGNORECASE)
_NUM_RE = re.compile(rf"(\d{{1,4}})(?:-?([a-z]{{1,2}})(?![a-z]))?({_CLAUSE}*)", re.IGNORECASE)
_RANGE_RE = re.compile(rf"{_RANGE}(?:{_SECTION}|{_ARTICLE})?", re.IGNORECASE)
_NOT_A_SUFFIX = {"st", "nd", "rd", "th", "am", "pm", "kg", "km", "cr", "yr", "rs", "mg", "gm"}

_TO_ACT_RE = re.compile(r"\s*,?\s*\(?(?:(?:of|in|under)\s+)?(?:the\s+)?", re.IGNORECASE)
_FROM_ACT_RE = re.compile(rf"[\s,:()-]*(?:act\b[\s,:()-]*)?(?:{_YEAR}[\s,:()-]*)?(?:nos?\.?\s*|numbers?\s*|#\s*)?", re.IGNORECASE)
_OWN_NUMBER_RE = re.compile(rf"[\s,:()-]*(?:{_YEAR}[\s,:()-]*)?(?:{_SECTION})?(?!{_YEAR})\d", re.IGNORECASE)  # "302 IPC 103 BNS"
_TOWARDS_RE = re.compile(r"\b(?:in|under|by|to|into)\s+(?:the\s+)?$", re.IGNORECASE)
_LABEL_BEFORE_RE = re.compile(
    r"(?:\b(?:nos?|number|fir|case|crime|rs|inr|aged?|chapter|part|schedule|order|rule|para|page|appeal|clauses?|top)\b\.?|₹|#)\s*:?\s*$",
    re.IGNORECASE)
_PART_OF_RE = re.compile(r"\bsub[\s-]*$", re.IGNORECASE)  # "sub-section 3" is not section 3
_UNIT_AFTER_RE = re.compile(rf"\s*-?\s*(?:or\s+(?:more|less)\s+)?{_UNIT}", re.IGNORECASE)
_ACT_NUMBER_AFTER_RE = re.compile(rf"\s+of\s+{_YEAR}")  # "Act 45 of 1860"
_LABEL_WINDOW = 24  # characters before a number that can hold its label
_OTHER_ACT_RE = re.compile(r"\s*,?\s*(?:of\s+)?(?:the\s+)?((?:[\w()/&.-]+\s+){1,8}?)(?:act|code|rules|sanhita|adhiniyam)\b",
                           re.IGNORECASE)
_PROSE = {"the", "this", "that", "said", "an", "a", "is", "are", "was", "does", "do", "you", "must", "if", "when", "what",
          "which", "say", "says", "under", "should", "can", "i", "it", "he", "she", "they"}


def act_names(text: str) -> list[tuple[int, int, str]]:
    """Start, end and code of every Act named in ``text``."""
    return [(m.start(), m.end(), _code_of(m[0])) for m in _ACT_RE.finditer(text)]


def is_anchor(text: str) -> bool:
    """ "act:BNS:s103(2)" of an Act in our list, or a document: "sc:1983_2_690_713"."""
    kind, _, rest = text.partition(":")
    if kind != "act":
        return re.fullmatch(r"[a-z]+:\S+", text) is not None
    code, _, place = rest.partition(":")
    return code in _ACTS and re.fullmatch(r"[as]\d\S*", place) is not None


def _code_of(name: str) -> str:
    return next(code for pattern, code in _CODES if pattern.fullmatch(name))


_SUB = r"(?:sub[\s-]*(?:sections?|clauses?|secs?\.?)|sub-?ss?\.|\bclauses?|\bcl\.)\s*\(?\s*(\d{1,2}[a-z]?|[a-z]|[ivx]{2,4})\s*\)?(?!\w)"
_SUB_BEFORE_RE = re.compile(rf"{_SUB}\s+(?:of|to|in|under)\s+(?:the\s+)?((?:{_SECTION}|{_ARTICLE})?{_NUM})", re.IGNORECASE)
_SUB_AFTER_RE = re.compile(rf"((?<![\w./]){_NUM})((?:\s*,?\s*(?:of\s+)?(?:the\s+)?{_ACT})?)\s*,?\s*{_SUB}", re.IGNORECASE)


def _clauses_in_words(question: str) -> str:
    """ "sub-section (2) of section 103" and "section 103, sub-section 2" -> "section 103(2)"."""
    for pattern, order in ((_SUB_BEFORE_RE, r"\2(\1)"), (_SUB_AFTER_RE, r"\1(\3)\2")):
        changed = 1
        while changed:  # "clause (a) of sub-section (2) of section 106"
            question, changed = pattern.subn(order, question)
    return question


def _close_up(question: str) -> str:
    """ "304 B IPC" -> "304B IPC": a letter alone before the Act, or a capital after "section 304", is a suffix."""
    question = re.sub(rf"({_ACT})(?=\d)", r"\1 ", question, flags=re.IGNORECASE)  # "ipc302"
    question = re.sub(rf"(?<=\d)(?={_ACT})", " ", question, flags=re.IGNORECASE)
    question = re.sub(rf"({_ACT}\s*(?:{_SECTION})?\d{{1,3}}) (?:([b-hj-z])(?![\w.'])|(a)(?=\s*(?:$|[,;:?)]|and\b|or\b)))",
                      lambda m: m[1] + (m[2] or m[3]), question, flags=re.IGNORECASE)  # "ipc 498 a"
    question = re.sub(rf"(?<!\w)(\d{{1,3}}) ([a-z])(?=\s*,?\s*(?:of\s+)?(?:the\s+)?{_ACT})", r"\1\2", question,
                      flags=re.IGNORECASE)
    question = re.sub(rf"(?<!\w)((?i:{_SECTION})\d{{1,3}}) ([B-HJ-Z])(?![\w.'])", r"\1\2", question)
    return _clauses_in_words(question)


# A lone "a" after a section: its letter, as many people type it, or an article. Without an Act or "section", only a number of three digits counts.
_LONE_A_RE = re.compile(rf"(?:{_ACT}\s*(?:{_SECTION})?|(?<!\w){_SECTION}|(?P<bare>(?<![\w./₹-])(?=\d{{3}}\b)))(?P<number>\d{{1,3}}) a\b(?:\s+(?P<next>\w+))?",
                        re.IGNORECASE)
# "bribe of 5 cr pc act": five crore rupees and the Prevention of Corruption Act, or section 5 of the CrPC?
_CRORE_RE = re.compile(rf"(?P<section>(?<!\w){_SECTION})?(?<![\w.])(?P<number>\d{{1,3}}) cr\.? p\.? ?c\.? act\b", re.IGNORECASE)
_ARTICLE_A_RE = re.compile(r"(?<!\bwhat )\b(?:is|was|as)\b", re.IGNORECASE)  # "is IPC 302 a bailable offence?", but not "what is IPC 498 a"
_NO_NOUN_RE = re.compile(r"\s+(?:non-?\s?)?\w+able\b(?!\s+(?:offen[cs]e|crime|section|case|one)\b)", re.IGNORECASE)  # "is 304 a bailable?": an article needs a noun
_NEEDS_NO_ARTICLE = {"in", "of", "under", "for", "on"}
_NEEDS_ARTICLE = {"day", "week", "month", "year", "hour", "night", "while", "few", "long", "person", "head", "piece", "kg", "kilo", "gram"}  # "500 a day", "a year ago"


@dataclass(frozen=True)
class _Group:
    labels: list[str]
    unsure: bool = False
    note: str | None = None


def _read_group(group: str) -> _Group:
    """The sections of "302, 304 and 306" or "107 to 109". People also write lists with hyphens: "406-420-120B"."""
    found: list[tuple[int, str, str]] = []  # number, label, what stands before it
    end = 0
    group = re.sub(_YEAR, lambda m: " " * len(m[0]), group)
    for match in _NUM_RE.finditer(group):
        number, suffix, clauses = match[1], match[2] or "", match[3]
        link, end = group[end:match.start()], match.end()
        if suffix.lower() in _NOT_A_SUFFIX:
            continue
        inner = [c.upper() if c[0].isdigit() else c.lower() for c in re.findall(r"\((\w+)\)", clauses)]
        found.append((int(number), number + suffix.upper() + "".join(f"({c})" for c in inner), link))
    labels = [label for _, label, _ in found]
    links = [n for n in range(1, len(found)) if _RANGE_RE.fullmatch(found[n][2])]
    if len(links) != 1:
        return _Group(labels)
    at = links[0]
    (first, start, _), (last, stop, link) = found[at - 1], found[at]
    if last < first and "-" in link:
        if last < 10 and stop.isdigit():
            return _Group([*labels[:at], *labels[at + 1:]], True, f"“{start}-{stop}” is not clear: for the sub-section, write {start}({stop}).")
        return _Group(labels)  # "302-34": read with
    if start.isdigit() and stop.isdigit() and first < last <= first + _LONGEST_RANGE:
        spelled = [str(n) for n in range(first, last + 1)]
        note = None if last == first + 1 and "-" in link else (
            f"The range was read as sections {', '.join(spelled)}. Sections with a letter, such as 304A, are not included.")
        return _Group([*labels[:at - 1], *spelled, *labels[at + 1:]], note=note or f"“{start}-{stop}” was read as both sections.")
    return _Group(labels, True, f"Of the range “{start} to {stop}”, only the first and the last section were looked up.")


def _own_years(code: str) -> set[int]:
    return _YEARS.get(code) or {int(code[-4:])}


def _namings(text: str) -> tuple[list[tuple[int, int, str]], list[tuple[int, int]], list[str]]:
    """The Acts named, what of the text names any, and a note for each earlier Act of the same name: "CrPC 1898"."""
    acts, spans, earlier = [], [], []
    for start, end, code in act_names(text):
        own = _own_years(code)
        after, before = _ACT_YEAR_RE.match(text, end), _YEAR_BEFORE_RE.search(text, max(0, start - 6), start)
        years = [int(m[1]) for m in (after, before) if m]
        if old := [year for year in years if year < min(own)]:
            earlier.append(f"The {text[start:end]} covered here is of {min(own)}, not of {old[0]}.")
            spans.append((before.start(1) if before else start, after.end() if after else end))
            continue
        acts.append((start, end, code))
        spans.append((before.start(1) if before and int(before[1]) in own else start, after.end() if after and int(after[1]) in own else end))
    return acts, spans, earlier


def _owner(text: str, group: re.Match[str], before: tuple[int, int, str], after: tuple[int, int, str]) -> tuple[int, int, str] | None:
    """Which of the two Acts around a number does it belong to? None: it can be either."""
    gap, link = text[before[1]:group.start()], text[group.end():after[0]].lower()
    keyword = bool(group["section"])
    if _OWN_NUMBER_RE.match(text, after[1]):
        return before  # "IPC 302 BNS 103"
    if re.search(r"\bof\b", link):
        return after
    apart = re.search(r"[,:]", gap) is not None
    if re.search(r"\b(?:in|under)\b", link):
        return None if apart else before  # "IPC 302 in the BNS"
    if apart:
        return after  # "In the BNS, section 302 IPC"
    towards = _TOWARDS_RE.search(text, 0, before[0]) is not None
    if before[2] in ACTS and ACTS[before[2]].predecessor == after[2]:
        return after if towards and keyword else None  # "BNS section 354 IPC equivalent": people ask from the old law, but not only
    if before[2] in ACTS and ACTS[before[2]].successor == after[2]:
        return None if towards and keyword else before
    return None if keyword else before


def _without(text: str, spans: list[tuple[int, int]]) -> str:
    kept = list(text)
    for start, end in spans:
        kept[start:end] = " " * (end - start)
    return "".join(kept)


def read_citations(text: str, *, adjacent_only: bool = False) -> Citations:
    """``adjacent_only`` accepts only a number directly beside its Act: for longer texts, where numbers abound."""
    text = _close_up(" ".join(text.split()))
    acts, cut, earlier = _namings(text)
    unknown = bool(earlier)
    named = {code for *_, code in acts if code != "COI"}
    used: set[int] = set()  # each naming of an Act belongs to one group of numbers
    found: dict[str, None] = {}
    either: dict[str, None] = {}
    notes = list(earlier)
    unsure = False
    for group in _GROUP_RE.finditer(text):
        read = _read_group(group[0])
        labels, article, keyword = read.labels, group["article"], group["section"]
        before_it = text[max(0, group.start() - _LABEL_WINDOW):group.start()]
        before = next((i for i, (_, end, _c) in enumerate(acts)
                       if i not in used and _FROM_ACT_RE.fullmatch(text, end, group.start())), None)
        if not labels or _ACT_NUMBER_AFTER_RE.match(text, group.end()) or _PART_OF_RE.search(before_it) or not (article or keyword) and (
                before is None and _LABEL_BEFORE_RE.search(before_it) or _UNIT_AFTER_RE.match(text, group.end())):
            continue
        after = next((i for i, (start, _, _c) in enumerate(acts) if _TO_ACT_RE.fullmatch(text, group.end(), start)), None)
        if before is not None and after is not None and not article:
            if len(labels) > 1 and not text[group.end():acts[after][0]].strip() and not _OWN_NUMBER_RE.match(text, acts[after][1]):
                used.update((before, after))
                if len(labels) == 2 and _VERSUS_RE.search(group[0]):  # "IPC 302 vs 103 BNS", not "IPC 302 or 103 BNS"
                    found.update((f"act:{acts[i][2]}:s{label}", None) for i, label in zip((before, after), labels, strict=True))
                    cut.append(group.span())
                continue
            owner = _owner(text, group, acts[before], acts[after])
            if owner is None:
                used.add(before)
                either.update((f"act:{acts[i][2]}:s{label}", None) for i in (before, after) for label in labels)
                continue
            before = before if owner is acts[before] else None
        act = before if before is not None else after
        code: str | None = None
        if act is not None:
            used.add(act)
            code = acts[act][2]
        elif article:
            code = "COI"
        elif keyword and not adjacent_only:
            other = _OTHER_ACT_RE.match(text, group.end())
            if other and not _PROSE & set(other[1].lower().split()) and not _ACT_RE.search(other[0]):
                unknown = True
            elif len(named) == 1:
                code = next(iter(named))
        if code is None or (code == "COI" and keyword) or (code != "COI" and article):
            continue
        found.update((f"act:{code}:{'a' if code == 'COI' else 's'}{label}", None) for label in labels)
        unsure = unsure or read.unsure
        notes += [read.note] if read.note else []
        cut.append(group.span())
    for letter in _LONE_A_RE.finditer(text):
        word, number = (letter["next"] or "").lower(), letter["number"]
        if word in _NEEDS_ARTICLE or letter["bare"] is not None and _LABEL_BEFORE_RE.search(text[max(0, letter.start() - _LABEL_WINDOW):letter.start()]):
            continue
        unsure = True
        if word in _NEEDS_NO_ARTICLE or _NO_NOUN_RE.match(text, letter.end("number") + len(" a")) or not _ARTICLE_A_RE.search(text, 0, letter.start()):
            notes.append(f"It is not clear whether section {number} or {number}A is meant.")
    for amount in _CRORE_RE.finditer(text):
        if not amount["section"]:
            unsure = True
            notes.append(f"It is not clear whether {amount['number']} crore or section {amount['number']} of the CrPC is meant.")
    rest = _without(text, cut)
    left = list(re.finditer(r"\w*\d\w*", rest))
    stray = tuple(m[0] for m in left if not _LABEL_BEFORE_RE.search(rest[max(0, m.start() - _LABEL_WINDOW):m.start()])
                  and not _UNIT_AFTER_RE.match(rest, m.end()))
    return Citations(tuple(found), unknown, tuple(dict.fromkeys(code for *_, code in acts)), rest, unsure, tuple(either), tuple(notes),
                     tuple(m[0] for m in left), stray)
