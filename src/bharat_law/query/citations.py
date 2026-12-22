"""Which sections does a question name? Looser than ``ingest.citations``, which reads judgments.

People type "498A IPC", "section 65b evidence act" and "BNS 103 (2)". A number counts as a section when it stands next to
the name of an Act, or follows the word "section" while the question names exactly one Act. Everything unclear is skipped.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Citations:
    anchors: tuple[str, ...]  # "act:IPC:s302", "act:BNS:s103(2)", "act:COI:a21", in the order named
    unknown_act: bool  # a section of an Act that is not in our list
    acts: tuple[str, ...] = ()  # codes of the Acts named, with or without a section
    rest: str = field(default="", repr=False)  # the question without the citations and the names of Acts
    unsure: bool = False  # "ipc 498 a punishment": section 498, or 498A?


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
_ACT_YEAR_RE = re.compile(r",?\s*\(?(?:18|19|20)\d\d\)?(?!\d)")  # "Indian Penal Code, 1860"
_CODES = [(re.compile(pattern, re.IGNORECASE), code) for pattern, code in _NAMES]

_SECTION = r"(?:u/ss?\.?|sections?|secs?\.?|ss?\.|ss?(?=\s?\d)|§+)\s*(?:nos?\.?\s*|numbers?\s*)?"
_ARTICLE = r"(?:articles?|arts?\.?)\s*(?:nos?\.?\s*)?"
_YEAR = r"(?:18|19|20)\d\d(?!\d)"
_CLAUSE = r"(?:\s?\((?:\d{1,3}[a-z]?|[a-z]|[ivxl]{2,6})\))"
_NUM = rf"(?!{_YEAR})\d{{1,4}}(?!\d)(?:-?[a-z]{{1,2}}(?![a-z]))?{_CLAUSE}*"
_UNIT = (r"(?:%|(?:years?|yrs?|months?|weeks?|days?|hours?|lakhs?|crores?|rupees|per\s*cent|percent|people|persons?|men|women|accused|times|"
         r"judges?|offences?|sections?|cases?|(?:new|old)(?!\s+(?:section|number|law|code|provision)\b)|kinds?|types?|ways|points?)\b)")
_JOIN = (r"(?:\s*(?:/|,|&|\+|\band\b|\bor\b|\bread\s+with\b|\br/w\b|\bvs?\b\.?|\bversus\b|\bv/s\b)\s*"
         rf"|\s+(?=\d{{2,3}}[a-z]{{0,2}}(?:[\s,.?]|$)(?!\s*{_UNIT})))")  # "498A 406 506 34"
_GROUP_RE = re.compile(
    rf"(?<![\w./])(?:(?P<article>{_ARTICLE}){_NUM}(?:{_JOIN}(?:{_ARTICLE})?{_NUM})*"
    rf"|(?P<section>{_SECTION})?{_NUM}(?:{_JOIN}(?:{_SECTION})?{_NUM})*)(?!\w|[/.-]\d)", re.IGNORECASE)
_VERSUS_RE = re.compile(r"\bv(?:s|ersus|/s)?\b", re.IGNORECASE)
_NUM_RE = re.compile(rf"(\d{{1,4}})-?([a-z]{{0,2}})({_CLAUSE}*)", re.IGNORECASE)
_NOT_A_SUFFIX = {"st", "nd", "rd", "th", "am", "pm", "kg", "km", "cr", "yr", "rs", "mg", "gm"}

_TO_ACT_RE = re.compile(r"\s*,?\s*\(?(?:(?:of|in|under)\s+)?(?:the\s+)?", re.IGNORECASE)
_FROM_ACT_RE = re.compile(rf"[\s,:()-]*(?:{_YEAR}[\s,:()-]*)?")
_LABEL_BEFORE_RE = re.compile(
    r"(?:\b(?:nos?|number|fir|case|crime|rs|inr|aged?|chapter|part|schedule|order|rule|para|page|appeal)\b\.?|₹|#)\s*:?\s*$",
    re.IGNORECASE)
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


def _code_of(name: str) -> str:
    return next(code for pattern, code in _CODES if pattern.fullmatch(name))


def _close_up(question: str) -> str:
    """ "304 B IPC" -> "304B IPC": a letter alone before the Act, or a capital after "section 304", is a suffix."""
    question = re.sub(rf"({_ACT}\s*(?:{_SECTION})?\d{{1,3}}) (?:([b-hj-z])(?![\w.'])|(a)(?=\s*(?:$|[,;:?)]|and\b|or\b)))",
                      lambda m: m[1] + (m[2] or m[3]), question, flags=re.IGNORECASE)  # "ipc 498 a"
    question = re.sub(rf"(?<!\w)(\d{{1,3}}) ([a-z])(?=\s*,?\s*(?:of\s+)?(?:the\s+)?{_ACT})", r"\1\2", question,
                      flags=re.IGNORECASE)
    return re.sub(rf"(?<!\w)((?i:{_SECTION})\d{{1,3}}) ([B-HJ-Z])(?![\w.'])", r"\1\2", question)


_UNSURE_RE = re.compile(rf"{_ACT}\s*(?:{_SECTION})?\d{{1,3}} a\s+\w", re.IGNORECASE)


def _labels(group: str) -> list[str]:
    labels = []
    for number, suffix, clauses in _NUM_RE.findall(re.sub(_YEAR, "", group)):
        if suffix.lower() in _NOT_A_SUFFIX:
            continue
        inner = [c.upper() if c[0].isdigit() else c.lower() for c in re.findall(r"\((\w+)\)", clauses)]
        labels.append(number + suffix.upper() + "".join(f"({c})" for c in inner))
    return labels


def _without(text: str, spans: list[tuple[int, int]]) -> str:
    kept = list(text)
    for start, end in spans:
        kept[start:end] = " " * (end - start)
    return "".join(kept)


def read_citations(text: str, *, adjacent_only: bool = False) -> Citations:
    """``adjacent_only`` accepts only a number directly beside its Act: for longer texts, where numbers abound."""
    text = _close_up(" ".join(text.split()))
    acts = act_names(text)
    cut = [(start, year.end() if (year := _ACT_YEAR_RE.match(text, end)) else end) for start, end, _ in acts]
    named = {code for *_, code in acts if code != "COI"}
    used: set[int] = set()  # each naming of an Act belongs to one group of numbers
    found: dict[str, None] = {}
    unknown = False
    for group in _GROUP_RE.finditer(text):
        labels = _labels(group[0])
        article, keyword = group["article"], group["section"]
        before_it = text[max(0, group.start() - _LABEL_WINDOW):group.start()]
        if not labels or _ACT_NUMBER_AFTER_RE.match(text, group.end()) or not (article or keyword) and (
                _LABEL_BEFORE_RE.search(before_it) or _UNIT_AFTER_RE.match(text, group.end())):
            continue
        before = next((i for i, (_, end, _c) in enumerate(acts)
                       if i not in used and _FROM_ACT_RE.fullmatch(text, end, group.start())), None)
        after = next((i for i, (start, _, _c) in enumerate(acts) if _TO_ACT_RE.fullmatch(text, group.end(), start)), None)
        if before is not None and after is not None and len(labels) > 1:
            used.update((before, after))
            if len(labels) == 2 and not article and _VERSUS_RE.search(group[0]):  # "IPC 302 vs 103 BNS", not "IPC 302 or 103 BNS"
                found.update((f"act:{acts[i][2]}:s{label}", None) for i, label in zip((before, after), labels, strict=True))
                cut.append(group.span())
            continue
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
        cut.append(group.span())
    return Citations(tuple(found), unknown, tuple(dict.fromkeys(code for *_, code in acts)), _without(text, cut),
                     bool(_UNSURE_RE.search(text)))
