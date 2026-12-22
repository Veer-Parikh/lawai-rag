"""Legal text normalisation for BM25, applied to documents and queries alike.

Qdrant's word tokenizer splits on punctuation, which would break the references lawyers search for. This rewrites them
into forms that survive as tokens: ``u/s 302 I.P.C.`` -> ``section 302 ipc``, ``65-B`` -> ``65B``, and ``103(2)`` ->
``103 103x2`` (the section, plus one joined token for the sub-section). Dense embedding uses the original text.
"""
from __future__ import annotations

import re

from bharat_law.ingest.citations import ACT_ALIASES, _loose

# "constitution" alone also means a bench or the forming of a body; only the full name is the document.
_NAMES = sorted((a for a in ACT_ALIASES if a != "constitution"), key=len, reverse=True)
_ACT = re.compile(r"(?<![A-Za-z])(?:" + "|".join(f"(?P<a{i}>{_loose(a)})" for i, a in enumerate(_NAMES)) + r")(?![A-Za-z])",
                  re.IGNORECASE)
_LETTER_SUFFIX = re.compile(r"(?<![\w-])(\d{1,4})-([A-Z]{1,2})(?![\w-])")
# "section 65 B" but not "section 65 A person": A is also an article, so it is never joined.
_SPACED_SUFFIX = re.compile(r"(?i:\b(section|article))\s+(\d{1,4})\s+([B-Z])(?![\w.'’])")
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
