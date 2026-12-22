"""Citation extraction for judgments: statute sections ("u/s 302 IPC" -> ``act:IPC:s302``) and case citations.

Precision beats recall here. A section is bound to an Act only when the Act is named next to it; a section
"of the Act", "of this Code", or of an Act this project does not know is skipped, never guessed.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

# Surface form (lower-case; "." and " " are matched loosely) -> Act code.
ACT_ALIASES: dict[str, str] = {
    "ipc": "IPC", "i.p.c.": "IPC", "indian penal code": "IPC", "penal code": "IPC",
    "crpc": "CrPC", "cr.p.c.": "CrPC", "code of criminal procedure": "CrPC",
    "evidence act": "IEA", "indian evidence act": "IEA", "iea": "IEA",
    "bns": "BNS", "bharatiya nyaya sanhita": "BNS",
    "bnss": "BNSS", "bharatiya nagarik suraksha sanhita": "BNSS",
    "bsa": "BSA", "bharatiya sakshya adhiniyam": "BSA",
    "constitution": "COI", "constitution of india": "COI",
    "criminal procedure code": "CrPC",
    # spellings courts use, and one the PDF reader makes by dropping a space
    "bhartiya nyaya sanhita": "BNS", "bhartiya nyay sanhita": "BNS", "bharatiya nyay sanhita": "BNS",
    "bhartiya nagarik suraksha sanhita": "BNSS", "bhartiya nagarika suraksha sanhita": "BNSS",
    "bharatiya nagarika suraksha sanhita": "BNSS", "bharatiyanagarik suraksha sanhita": "BNSS",
    "bhartiya sakshya adhiniyam": "BSA",
}
# Old scans often have "8" for "B": "Section 1208 IPC" is section 120B. These sections have a B, and with an 8 instead no section
# of the Act has that number; not of the Code of Criminal Procedure of 1898 either, which old judgments cite.
B_SECTIONS: dict[str, frozenset[str]] = {
    "IPC": frozenset(["120", "153", "166", "171", "216", "225", "304", "326", "354", "366", "376", "379", "382", "489", "509"]),
    "CrPC": frozenset(["105", "166", "198", "265", "357"]),
    "IEA": frozenset(["65", "85", "113", "114"]),
    "COI": frozenset(["124", "239", "243", "323", "338", "350", "361", "371"]),
}
_CRIMINAL_ACT_RE = re.compile(r"act:(?:IPC|CrPC|IEA|BNS|BNSS|BSA):")

_AFTER_WINDOW = 80
_BEFORE_WINDOW = 40


def _loose(alias: str) -> str:
    """A regex for one alias. Abbreviations take optional dots and spaces ('cr.p.c.' matches 'CrPC', 'Cr. P.C.')
    and must start with a capital letter, so prose such as "i.e. a" is never read as I.E.A."""
    if " " in alias:
        return r"\s+".join(re.escape(word) for word in alias.split())
    letters = alias.replace(".", "")
    if letters == "bnss":  # the last S must be a letter of the name, not the "s." of "BNS s. 103"
        return r"(?-i:B)\.?\s?N\.?\s?S\.?(?:(?-i:S)|(?-i:(?<=S)s)|\s(?-i:S)(?!s?\.?\s*\d))\.?"
    first = f"(?-i:{re.escape(letters[0].upper())})"
    return first + "".join(r"\.?\s?" + re.escape(c) for c in letters[1:]) + r"\.?"


_ALIASES_BY_LENGTH = sorted(ACT_ALIASES, key=len, reverse=True)
_ALIAS_RE = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(f"(?P<a{i}>{_loose(a)})" for i, a in enumerate(_ALIASES_BY_LENGTH)) + r")(?![A-Za-z])",
    re.IGNORECASE,
)
# Any capitalised Act-like name ("Negotiable Instruments Act", "SC/ST Act"): if one comes first, don't guess.
_GENERIC_ACT_RE = re.compile(r"(?:[A-Z][\w/&.-]*\s+){1,7}(?:Act|Code|Rules|Ordinance|Sanhita|Adhiniyam)\b")
# Short names of Acts this module does not read. Their sections must not go to the next Act in the sentence.
_OTHER_SHORT_NAME_RE = re.compile(
    r"\b(?:N\.?D\.?P\.?S|P\.?O\.?C\.?S\.?O|P\.?M\.?L\.?A|U\.?A\.?P\.?A|C\.\s?P\.\s?C|CPC|MCOCA|TADA|POTA|FEMA|FERA|SARFAESI|COFEPOSA|"
    r"CGST|PCMA|PWDVA|ITPA)\b")
# "of the POCSO", "of N.D.P.S. Act": a name, unlike "of the Act" and "of this Code"
_OTHER_NAME_RE = re.compile(r"(?!(?:Act|Code|Constitution|Sanhita|Adhiniyam|Ordinance|Rules|Regulations?)\b)[A-Z]")
_BOUNDARY_RE = re.compile(r";|\.\s+(?!(?:Act|Code)\b)(?=[A-Z][a-z])|\n\s*\n")
# Headnotes name the Act first: "Penal Code, 1860 – s.302"
_HEADNOTE_RE = re.compile(r"(?:,?\s*\d{4})?\s*[–—-]\s*$")

_NUM = r"\d{1,4}(?:-?(?-i:[A-Z]{1,2}|[a-e])(?![A-Za-z]))?(?:\(\d{1,3}[A-Za-z]?\))*(?:\([a-z]{1,4}\))*"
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
        return _UNKNOWN_ACT if _OTHER_NAME_RE.match(window, of_phrase.end()) else None
    alias = _ALIAS_RE.search(window)
    other = _OTHER_SHORT_NAME_RE.search(window)
    if other and (alias is None or other.start() < alias.start()):
        return _UNKNOWN_ACT
    generic = _GENERIC_ACT_RE.search(window)
    if generic and not _ALIAS_RE.search(generic.group(0)) and (alias is None or generic.start() < alias.start()):
        return _UNKNOWN_ACT  # another, unknown Act is named first
    return _alias_code(alias) if alias else None


def _act_of_headnote(text: str, start: int) -> str | None:
    """The Act of "Penal Code, 1860 – s.302"; ``_UNKNOWN_ACT`` for "Arms Act, 1959 – s.25"; None outside a headnote."""
    window = text[max(0, start - _AFTER_WINDOW):start]
    dash = _HEADNOTE_RE.search(window)
    if dash is None:
        return None
    name = re.split(r"[–—;]|\s-\s", window[: dash.start()])[-1]
    alias = next((m for m in _ALIAS_RE.finditer(name) if m.end() == len(name)), None)
    if alias:
        return _alias_code(alias)
    return _UNKNOWN_ACT if re.search(r"(?:Act|Code|Rules|Ordinance)$", name) else None


def _act_for(text: str, start: int, end: int) -> str | None:
    headnote = _act_of_headnote(text, start)
    if headnote is not None:
        return headnote or None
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
    numbers = (n.replace("-", "").partition("(") for n in _NUM_RE.findall(group))
    return [section.upper() + bracket + clauses for section, bracket, clauses in numbers]


def _repaired(code: str, number: str) -> str:
    digits, bracket, clauses = number.partition("(")
    return f"{digits[:-1]}B{bracket}{clauses}" if digits.endswith("8") and digits[:-1] in B_SECTIONS.get(code, ()) else number


def extract_cited_sections(text: str) -> list[str]:
    """Anchors such as ``act:IPC:s302``, ``act:BNS:s103(1)``, ``act:COI:a21``, unique, in first-seen order."""
    found: list[tuple[int, str]] = []
    for match in _SECTION_GROUP_RE.finditer(text):
        code = _act_for(text, match.start(), match.end())
        if code is None or code == "COI":
            continue
        found += [(match.start(), f"act:{code}:s{_repaired(code, n)}") for n in _numbers(match.group(0))]
    for match in _ARTICLE_GROUP_RE.finditer(text):
        code = _act_for(text, match.start(), match.end())
        if code != "COI":
            continue
        found += [(match.start(), f"act:COI:a{_repaired(code, n)}") for n in _numbers(match.group(0))]
    seen: dict[str, None] = {}
    for _, anchor in sorted(found, key=lambda pair: pair[0]):
        seen.setdefault(anchor, None)
    return list(seen)


def cites_criminal_act(anchors: Iterable[str]) -> bool:
    """Whether one of the six criminal Acts (IPC, CrPC, IEA, BNS, BNSS, BSA) is among the cited sections."""
    return any(_CRIMINAL_ACT_RE.match(anchor) for anchor in anchors)


def find_case_citations(text: str) -> list[tuple[int, int, str]]:
    """Start, end and normalised form of every reported-case citation (AIR, SCC, INSC neutral citations, SCR), in order."""
    return sorted((m.start(), m.end(), template.format(*m.groups()))
                  for pattern, template in _CASE_PATTERNS for m in pattern.finditer(text))


def extract_case_citations(text: str) -> list[str]:
    """The normalised citations, in first-seen order."""
    return list(dict.fromkeys(citation for *_, citation in find_case_citations(text)))
