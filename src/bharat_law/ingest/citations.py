"""Citation extraction for judgments: statute sections ("u/s 302 IPC" -> ``act:IPC:s302``) and case citations.

Precision beats recall here. A section is bound to an Act only when the Act is named next to it; a section
"of the Act", "of this Code", or of an Act this project does not know is skipped, never guessed.
"""
from __future__ import annotations

import re

# Surface form (lower-case; "." and " " are matched loosely) -> Act code.
ACT_ALIASES: dict[str, str] = {
    "ipc": "IPC", "i.p.c.": "IPC", "indian penal code": "IPC", "penal code": "IPC",
    "crpc": "CrPC", "cr.p.c.": "CrPC", "code of criminal procedure": "CrPC",
    "evidence act": "IEA", "indian evidence act": "IEA", "iea": "IEA",
    "bns": "BNS", "bharatiya nyaya sanhita": "BNS",
    "bnss": "BNSS", "bharatiya nagarik suraksha sanhita": "BNSS",
    "bsa": "BSA", "bharatiya sakshya adhiniyam": "BSA",
    "constitution": "COI", "constitution of india": "COI",
}

_AFTER_WINDOW = 80
_BEFORE_WINDOW = 40


def _loose(alias: str) -> str:
    """A regex for one alias. Abbreviations take optional dots and spaces ('cr.p.c.' matches 'CrPC', 'Cr. P.C.')
    and must start with a capital letter, so prose such as "i.e. a" is never read as I.E.A."""
    if " " in alias:
        return r"\s+".join(re.escape(word) for word in alias.split())
    letters = alias.replace(".", "")
    first = f"(?-i:{re.escape(letters[0].upper())})"
    return first + "".join(r"\.?\s?" + re.escape(c) for c in letters[1:]) + r"\.?"


_ALIASES_BY_LENGTH = sorted(ACT_ALIASES, key=len, reverse=True)
_ALIAS_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(f"(?P<a{i}>{_loose(a)})" for i, a in enumerate(_ALIASES_BY_LENGTH)) + r")(?![A-Za-z])",
    re.IGNORECASE,
)
# Any capitalised Act-like name ("Negotiable Instruments Act", "SC/ST Act"): if one comes first, don't guess.
_GENERIC_ACT_RE = re.compile(r"(?:[A-Z][\w/&.-]*\s+){1,7}(?:Act|Code|Rules|Ordinance|Sanhita|Adhiniyam)\b")
_BOUNDARY_RE = re.compile(r";|\.\s+(?=[A-Z][a-z])|\n\s*\n")

_NUM = r"\d{1,4}(?:-?[A-Z](?![A-Za-z]))?(?:\(\d{1,3}[A-Za-z]?\))*(?:\([a-z]{1,4}\))*"
_SEC_KEYWORD = r"(?:u/ss?\.?|sections?|secs?\.?|ss\.|s\.)"
_JOIN = r"\s*(?:/|,|&|\band\b|\bor\b|\bread\s+with\b|\br/w\b)\s*(?:" + _SEC_KEYWORD + r"\s*)?"
_SECTION_GROUP_RE = re.compile(r"(?<![A-Za-z])" + _SEC_KEYWORD + r"\s*" + _NUM + r"(?:" + _JOIN + _NUM + r")*",
                               re.IGNORECASE)
_ARTICLE_GROUP_RE = re.compile(
    r"\barticles?\s+" + _NUM + r"(?:" + r"\s*(?:/|,|&|\band\b|\bor\b|\bread\s+with\b|\br/w\b)\s*(?:articles?\s*)?"
    + _NUM + r")*",
    re.IGNORECASE,
)
_NUM_RE = re.compile(_NUM)
_OF_PHRASE_RE = re.compile(r"\s*,?\s*of\s+(?:the\s+|this\s+|that\s+|said\s+)*", re.IGNORECASE)

_CASE_PATTERNS = [
    (re.compile(r"\bAIR\s+(\d{4})\s+([A-Z][A-Za-z]{1,8})\s+(\d{1,5})\b"), "AIR {0} {1} {2}"),
    (re.compile(r"\((\d{4})\)\s*(\d{1,3})\s+SCC\s+(\d{1,5})\b"), "({0}) {1} SCC {2}"),
    (re.compile(r"\b(\d{4})\s+INSC\s+(\d{1,5})\b"), "{0} INSC {1}"),
    (re.compile(r"\[(\d{4})\]\s*(\d{1,3})\s+SCR\s+(\d{1,5})\b"), "[{0}] {1} SCR {2}"),
]


def _alias_code(match: re.Match[str]) -> str:
    name = next(key for key, value in match.groupdict().items() if value is not None)
    return ACT_ALIASES[_ALIASES_BY_LENGTH[int(name[1:])]]


def _sentence_slice_after(text: str, start: int) -> str:
    window = text[start:start + _AFTER_WINDOW]
    boundary = _BOUNDARY_RE.search(window)
    return window[: boundary.start()] if boundary else window


_UNKNOWN_ACT = ""  # an Act is named after the reference, but not one we know: never fall back to an earlier one


def _code_after(text: str, start: int) -> str | None:
    """The Act named after a reference; ``_UNKNOWN_ACT`` if an unknown Act is named there first; None if none."""
    window = _sentence_slice_after(text, start)
    of_phrase = _OF_PHRASE_RE.match(window)
    if of_phrase:  # "of the X": X must be a known Act, right there
        alias = _ALIAS_RE.match(window, of_phrase.end())
        if alias:
            return _alias_code(alias)
        return _UNKNOWN_ACT if _GENERIC_ACT_RE.match(window, of_phrase.end()) else None
    alias = _ALIAS_RE.search(window)
    generic = _GENERIC_ACT_RE.search(window)
    if generic and not _ALIAS_RE.search(generic.group(0)) and (alias is None or generic.start() < alias.start()):
        return _UNKNOWN_ACT  # another, unknown Act is named first
    return _alias_code(alias) if alias else None


def _act_for(text: str, start: int, end: int) -> str | None:
    after = _code_after(text, end)
    if after is not None:
        return after or None
    return _code_before(text, start)


def _code_before(text: str, start: int) -> str | None:
    """The Act named directly before a reference ("IPC Section 302"), within the same sentence."""
    window = text[max(0, start - _BEFORE_WINDOW):start]
    # look two characters past the window, so ". Section" counts as a sentence boundary
    boundaries = [b for b in _BOUNDARY_RE.finditer(text[max(0, start - _BEFORE_WINDOW):start + 2])
                  if b.start() < len(window)]
    if boundaries:
        window = window[boundaries[-1].end():]
    matches = list(_ALIAS_RE.finditer(window))
    if not matches or window[matches[-1].end():].strip(" ,\n"):
        return None
    return _alias_code(matches[-1])


def _numbers(group: str) -> list[str]:
    return [n.replace("-", "") for n in _NUM_RE.findall(group)]


def extract_cited_sections(text: str) -> list[str]:
    """Anchors such as ``act:IPC:s302``, ``act:BNS:s103(1)``, ``act:COI:a21``, unique, in first-seen order."""
    found: list[tuple[int, str]] = []
    for match in _SECTION_GROUP_RE.finditer(text):
        code = _act_for(text, match.start(), match.end())
        if code is None or code == "COI":
            continue
        found += [(match.start(), f"act:{code}:s{n}") for n in _numbers(match.group(0))]
    for match in _ARTICLE_GROUP_RE.finditer(text):
        code = _act_for(text, match.start(), match.end())
        if code != "COI":
            continue
        found += [(match.start(), f"act:COI:a{n}") for n in _numbers(match.group(0))]
    seen: dict[str, None] = {}
    for _, anchor in sorted(found, key=lambda pair: pair[0]):
        seen.setdefault(anchor, None)
    return list(seen)


_YEAR = r"(?:18|19|20)\d\d(?!\d)"
_ARTICLE_KEYWORD = r"articles?\s+|arts?\.\s*"
_BARE_GROUP = _NUM + r"(?:\s*(?:/|,|&|\band\b|\bor\b|\br/w\b)\s*" + _NUM + r")*(?![\w(])"
_QUERY_GROUP_RE = re.compile(
    rf"(?<![\w.])(?P<keyword>{_ARTICLE_KEYWORD}|{_SEC_KEYWORD}\s*)?(?!{_YEAR})(?P<group>{_BARE_GROUP})", re.IGNORECASE)
_GAP_TO_ACT_RE = re.compile(r"\s*,?\s*(?:of\s+)?(?:the\s+)?", re.IGNORECASE)
_GAP_FROM_ACT_RE = re.compile(rf"[\s,]*(?:{_YEAR}[\s,]*)?")


def extract_query_sections(question: str) -> list[str]:
    """Like ``extract_cited_sections``, for questions: people type "498A IPC" and "BNS 103(2)" without "section".

    Too loose for judgments, whose text is full of numbers. A number between two Acts is ambiguous and skipped.
    """
    found: list[tuple[int, str]] = []
    acts = list(_ALIAS_RE.finditer(question))
    used: set[int] = set()  # each naming of an Act belongs to one group of numbers
    unclear: list[tuple[int, int]] = []
    for match in _QUERY_GROUP_RE.finditer(question):
        after = next((i for i, a in enumerate(acts) if _GAP_TO_ACT_RE.fullmatch(question, match.end(), a.start())), None)
        before = next((i for i, a in enumerate(acts) if i not in used
                       and _GAP_FROM_ACT_RE.fullmatch(question, a.end(), match.start())), None)
        if after is not None and before is not None and len(_numbers(match["group"])) > 1:
            unclear.append(match.span())
            continue
        act = before if before is not None else after
        if act is None:
            continue
        used.add(act)
        unclear.append(match.span())  # settled here: not read a second time below
        code = _alias_code(acts[act])
        if (code == "COI") != bool(re.match(_ARTICLE_KEYWORD, match["keyword"] or "", re.IGNORECASE)) and match["keyword"]:
            continue
        kind = "a" if code == "COI" else "s"
        found += [(match.start(), f"act:{code}:{kind}{n}") for n in _numbers(match["group"])]
    rest = list(question)
    for start, end in unclear:
        rest[start:end] = " " * (end - start)
    anchors = [anchor for _, anchor in sorted(found, key=lambda pair: pair[0])]
    return list(dict.fromkeys([*anchors, *extract_cited_sections("".join(rest))]))


def extract_case_citations(text: str) -> list[str]:
    """Reported-case citations (AIR, SCC, INSC neutral citations, SCR), normalised, in first-seen order."""
    found: list[tuple[int, str]] = []
    for pattern, template in _CASE_PATTERNS:
        found += [(m.start(), template.format(*m.groups())) for m in pattern.finditer(text)]
    seen: dict[str, None] = {}
    for _, citation in sorted(found):
        seen.setdefault(citation, None)
    return list(seen)
