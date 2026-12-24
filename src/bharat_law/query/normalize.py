"""The question as typed, cleaned; and in standard wording, for the searches.

``clean`` changes only how characters are written, never words. ``standard`` also spells out what lawyers abbreviate. BM25
normalises further, and documents the same way: see ``ingest.legal_text``.
"""
from __future__ import annotations

import re
import unicodedata

from bharat_law.query.citations import act_names

_SAME = str.maketrans({**dict.fromkeys("\u2018\u2019\u201a\u2032", "'"), **dict.fromkeys("\u201c\u201d\u201e\u2033", '"'),
                       **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
                       "\u2044": "/", **dict.fromkeys("\u200b\u2060\ufeff\u00ad")})  # the last ones are invisible: removed
_FOOTNOTE = re.compile(r"(?<=\w)[\u00b9\u00b2\u00b3\u2070\u2074-\u2079]+(?!\w)")  # "section 103\u00b2 BNS", copied from a book: not section 1032
_AND_A_HALF = re.compile(r"(?<=\d)(?=[\u00bc-\u00be\u2150-\u215e])")  # "1½" is "1 1/2", not "11/2"
_CODES = ("IPC", "CrPC", "IEA", "BNS", "BNSS", "BSA")
_SECTION = re.compile(r"(?<![\w./])(?<!\w')(?:u/ss?\.?|secs?\.?|ss?\.|ss?(?=\s?\d)|§+)\s*(?=\d)", re.IGNORECASE)  # not in "he's 17"
_READ_WITH = re.compile(r"(?<!\w)r/w(?!\w)", re.IGNORECASE)


def clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", _AND_A_HALF.sub(" ", _FOOTNOTE.sub(" ", text))).translate(_SAME)
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text)
    return " ".join("".join(" " if unicodedata.category(c) in ("Cc", "Cs") else c for c in text).split())


def standard(text: str) -> str:
    """"u/s 304 I.P.C." -> "section 304 IPC"."""
    text = clean(text)
    for start, end, code in reversed(act_names(text)):
        letters = re.sub(r"[^a-z]", "", text[start:end].lower())
        if code in _CODES and letters == code.lower():
            text = text[:start] + code + text[end:]
    return _READ_WITH.sub("read with", _SECTION.sub("section ", text))
