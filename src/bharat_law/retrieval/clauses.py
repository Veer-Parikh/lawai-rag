"""Where in a section some words stand: the sub-section, exception or explanation that a citation names (rule R4).

A wrong name is worse than none, so the text decides, not the anchor of the chunk that the words were found in: a long section is cut into
several chunks, and in a PDF with page headings and footnotes between the lines a chunk may hold the beginning of the next sub-section.
Wherever the text leaves a doubt, only the section is named.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

from bharat_law.ingest.chunking.statute import PARTS, ends_clause, subsection_starts

_STATES = re.compile(r"\bSTATE\s+AMENDMENTS?\b")
# "[Vide Haryana Act 38 of 1976, s. 3]" ends what a State changed for itself; one of these begins it if the heading is missing
_VIDE = re.compile(r"\[\s*Vide\b[^\]]{0,120}\bAct\b")
_EDIT = re.compile(r"(?:[A-Z][a-z]+\s+){0,3}(?:Amendment|Insertion|Substitution)\s+of\s+(?:new\s+)?section\b|\b(?:In|After|For)\s+section\s+\d+[A-Z]*\s+of\s+the\b")
_NOTE = re.compile(
    r"^\W*(?:\d{1,2}\.\s+)?(?:(?:Cf|Vide|Ibid)\b|(?:This|The)\s+(?:Act|Code|Indian\s+Penal\s+Code)\s+has\s+been\s+(?:extended|amended|declared)\b)|\bw\.\s?e\.\s?f\b|\bibid\b"
    r"|\b(?:[Ii]ns|[Ss]ubs?|[Rr]ep|[Aa]dded|[Oo]mitted|[Ii]nserted|[Ss]ubstituted|[Rr]e-?numbered|[Nn]umbered)\b\.?(?:\s+(?:and|as)\s[^.]{0,60})?\s+by\s+(?:the\s+)?(?:Act|A\.\s?O|s\.|section|Constitution|Adaptation|\w+\s+(?:and\s+\w+\s+)?Act)\b"
)
_NUMBER = re.compile(r"\((\d{1,3}[A-Z]{0,2})\)(?=\s*(?:[A-Z\[“\"‘'(]|\d{1,2}\[|or\s+[a-z]))")
_REFERENCE = re.compile(r"(?:\b(?:sections?|clauses?|articles?|rules?|paragraphs?|items?|and|or|to|of|under|in|by|with|nos?\.|ss?\.|cls?\.|arts?\.)|[,\d)])\s*$", re.IGNORECASE)
_LISTED = re.compile(r"\(a\)|\bFirst(?:ly)?\b\W")  # before "(1)": the numbers are items of a clause, as in BNS s. 4(c), not sub-sections
_ITEM = re.compile(r"(?:[.;:—–-]|[;,]\s*(?:and|or))\s*\(([a-z]{1,4})\)")
_PART_NUMBER = re.compile(r"\W*(?:\d{0,2}\[)?(?:Exception|Explanation)\s*(\d{1,2}|[IVX]{1,4}\b)?")


@dataclass(frozen=True)
class _Opening:
    at: int
    label: str
    sure: bool  # whether the text up to the next opening belongs to this number


def central_text(text: str) -> str:
    """A section without what some States changed for themselves, which the India Code prints after it; "" if there is nothing else."""
    marked, changed = _STATES.search(text), _VIDE.search(text)
    if changed and (marked is None or changed.start() < marked.start()):
        begins = _EDIT.search(text, 0, changed.start())
        return text[:begins.start()].rstrip() if begins else ""
    return text[:marked.start()].rstrip() if marked else text


def is_note(sentence: str) -> bool:
    """An editor's note on an amendment, which a PDF prints between the lines of the law: "Subs. by Act 26 of 1955, s. 117"."""
    return _NOTE.search(sentence) is not None


@lru_cache(maxsize=128)
def _openings(text: str) -> tuple[_Opening, ...]:
    """The numbers that open a sub-section, and those of which that is not certain."""
    starts = subsection_starts(text)
    if not starts or _LISTED.search(text[:starts[0][0]]):
        return ()
    known = {label for _, label in starts}
    result = [_Opening(at, label, True) for at, label in starts]
    taken = [at for at, _ in starts]
    for match in _NUMBER.finditer(text):
        before = text[:match.start()].rstrip().removesuffix("[").rstrip("0123456789*").rstrip()
        if _REFERENCE.search(before) and not ends_clause(before) or any(at <= match.start() < at + 12 for at in taken):
            continue
        label = f"({match[1]})"
        result.append(_Opening(match.start(), label, label not in known and ends_clause(before)))
    return tuple(sorted(result, key=lambda o: o.at))


def numbers_in(text: str) -> tuple[int, ...]:
    """Where a new number may begin, certain or not: words before and after such a place are not quoted as one sentence."""
    return tuple(o.at for o in _openings(text))


def name_at(text: str, at: int) -> str:
    """What to add to the name of the section for the words at this place: "(2)", ", Exception 4", "(1), proviso"; "" where there is a doubt."""
    begin, label = 0, ""
    for opening in _openings(text):
        if opening.at > at:
            break
        begin, label = opening.at, opening.label if opening.sure else "?"
    if label == "?":
        return ""
    part = inner = ""
    since = begin
    for match in PARTS.finditer(text):
        if match.start() < begin or match.start() > at:
            continue
        kind = match.lastgroup
        if kind == "proviso":  # what follows its first sentence may be the rule again
            here = not re.search(r"\w{3}", text[match.start():at].replace("Provided", ""))
            inner = ", proviso" if here else ""
            continue
        number = _PART_NUMBER.match(match[0]) if kind != "illustration" else None
        part = ", Illustrations" if kind == "illustration" else f", {str(kind).capitalize()}{f' {number[1]}' if number and number[1] else ''}"
        inner, since = "", match.end()
    items = _ITEM.findall(text[since - 1:at + 4]) if part and part != ", Illustrations" else []
    if items and items[0] not in ("a", "i"):  # "(b)" without an "(a)": the list of the section goes on after the explanation
        part = inner = ""
    return label + part + inner


def clause_span(text: str, clause: str) -> tuple[int, int] | None:
    """Beginning and end of "(2)", "(a)" or "(2)(a)" in the text of a section; None if that is not certain."""
    labels = re.findall(r"\(\w+\)", clause)
    text = central_text(text)
    begin, end = 0, len(text)
    if labels and labels[0][1].isdigit():
        openings = _openings(text)
        found = [i for i, o in enumerate(openings) if o.label == labels[0]]
        found = [i for i in found if openings[i].sure] or found
        if len(found) != 1:
            return None
        begin = openings[found[0]].at
        end = openings[found[0] + 1].at if found[0] + 1 < len(openings) else end
        labels = labels[1:]
    elif openings := _openings(text):
        end = openings[0].at
    for label in labels:
        item = next((m for m in re.finditer(re.escape(label), text[begin:end]) if not _REFERENCE.search(text[begin:begin + m.start()]) or ends_clause(text[begin:begin + m.start()])), None)
        if item is None:
            return None
        begin += item.start()
        later = [m.start() for sibling in _next(label[1:-1]) for m in re.finditer(rf"\({sibling}\)", text[begin + 1:end]) if ends_clause(text[begin:begin + 1 + m.start()])]
        parts = [m.start() for m in PARTS.finditer(text) if begin < m.start() < end]
        end = min([end, *(begin + 1 + at for at in later), *parts])
    return begin + len(text[begin:end]) - len(text[begin:end].lstrip()), end


_ROMAN = ("i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx")


def _next(label: str) -> list[str]:
    """What may follow an item of a list: "(b)" after "(a)", "(ii)" or "(j)" after "(i)"."""
    after = [_ROMAN[_ROMAN.index(label) + 1]] if label in _ROMAN[:-1] else []
    if len(label) == 1 and "a" <= label < "z":
        after.append(chr(ord(label) + 1))
    return after
