"""Legal text normalisation for BM25, applied to documents and queries alike.

Qdrant's word tokenizer splits on punctuation, which would break the references lawyers search for. This rewrites them
into forms that survive as tokens: ``u/s 302 I.P.C.`` -> ``section 302 ipc``, ``65-B`` -> ``65B``, and ``103(2)`` ->
``103 103x2`` (the section, plus one joined token for the sub-section). Dense embedding uses the original text.

:func:`bm25_text` also adds one token per provision named with its Act (``ipcx304``). To BM25, "304" and "ipc" are two
unrelated words, so a long table of offences could outrank section 304 itself.
"""
from __future__ import annotations

import re

from bharat_law.ingest.citations import ACT_ALIASES, _loose, extract_cited_sections

# "constitution" alone also means a bench or the forming of a body; only the full name is the document.
_NAMES = sorted((a for a in ACT_ALIASES if a != "constitution"), key=len, reverse=True)
_ACT = re.compile(r"(?<![A-Za-z])(?:" + "|".join(f"(?P<a{i}>{_loose(a)})" for i, a in enumerate(_NAMES)) + r")(?![A-Za-z])",
                  re.IGNORECASE)
_LETTER_SUFFIX = re.compile(r"(?<![\w-])(\d{1,4})-([A-Z]{1,2})(?![\w-])")
# "section 65 B" but not "section 65 A person": A is also an article, so it is never joined.
_SPACED_SUFFIX = re.compile(r"(?i:\b(section|article))\s+(\d{1,4})\s+([B-Z])(?![\w.'’/]|\s[A-Z]\b)")
_KEYWORD = re.compile(r"(?<![\w./])(?i:u/ss?\.?|sections?|secs?\.?|ss?\.)\s*(?=\d)")
_SUBSECTION = re.compile(r"(?<!\w)(\d{1,4}[A-Z]{0,3})\s?\((\d{1,3}[A-Z]?)\)")


def _act(match: re.Match[str]) -> str:
    name = next(key for key, value in match.groupdict().items() if value is not None)
    return ACT_ALIASES[_NAMES[int(name[1:])]].lower()


def normalize_legal(text: str) -> str:
    text = _ACT.sub(_act, text)
    text = _KEYWORD.sub("section ", text)
    text = _LETTER_SUFFIX.sub(r"\1\2", text)
    text = _SPACED_SUFFIX.sub(r"\1 \2\3", text)
    return _SUBSECTION.sub(r"\1 \1x\2", text)


BM25_VERSION = "v4"  # count it up with anything that changes bm25_text: every point is then written again

_CODES = {code.lower(): code for code in ACT_ALIASES.values()}
_CODE = "|".join(sorted(_CODES, key=len, reverse=True))
_NUMBER = r"(\d{1,3}[A-Z]{0,3})(?:\s\d{1,3}[A-Z]{0,3}x(\w+))?"
# In normalised text, without the word "section": "ipc 302", "302 ipc". Three digits at most, so "bns 2023" is a year.
_ACT_FIRST = re.compile(rf"(?<!\w)({_CODE})\s{_NUMBER}(?![\w/])")
_NUMBER_FIRST = re.compile(rf"(?<![\w/]){_NUMBER}\s({_CODE})(?!\w)")
_ANCHOR = re.compile(r"act:([\w-]+):[as](\d+[A-Z]*)(?:\((\w+)\))?")
_OWN_WEIGHT = 3  # times a provision's own token is repeated: it is about the reference, others only mention it


def _tokens(code: str, section: str, subsection: str | None) -> list[str]:
    token = f"{code.lower()}x{section}"
    return [token, f"{token}x{subsection}"] if subsection else [token]


def _anchor_tokens(anchor: str) -> list[str]:
    match = _ANCHOR.match(anchor)
    if match is None:
        return []
    code, section, subsection = match.groups()
    if code in _CODES.values():
        return _tokens(code, section, subsection)
    return [f"{section}x{subsection}"] if subsection else []  # an Act without a short name: "pocso 4(2)" -> "4x2"


def bm25_text(text: str, anchor: str | None = None) -> str:
    """What BM25 indexes and searches. ``anchor`` is the provision a chunk belongs to; queries have none."""
    normalized = normalize_legal(text)
    found = [token for cited in extract_cited_sections(text) for token in _anchor_tokens(cited)]
    found += [token for m in _ACT_FIRST.finditer(normalized) for token in _tokens(m[1], m[2], m[3])]
    found += [token for m in _NUMBER_FIRST.finditer(normalized) for token in _tokens(m[3], m[1], m[2])]
    own = _anchor_tokens(anchor) if anchor else []
    mentioned = [token for token in dict.fromkeys(found) if token not in own]
    return " ".join([normalized, *own * _OWN_WEIGHT, *mentioned])
