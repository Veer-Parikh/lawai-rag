"""Repair words broken at the end of a printed line.

PDFium marks such a break with U+0002: ``Govern\\x02ment``. Most are one word, but "sub-section" and "cross-examination" keep
their hyphen. Left alone, neither BM25 nor the embedder recognises the word.
"""
from __future__ import annotations

import re

BREAK = "\x02"
_BROKEN = re.compile(rf"([A-Za-z]+)[ \t]*{BREAK}\s*([A-Za-z]+)(-?)")
_WORD = re.compile(r"[a-z]+(?:-[a-z]+)?")
_PREFIXES = frozenset(["sub", "non", "cross", "post", "pre", "co", "self", "vice", "ex", "quasi", "semi", "anti", "counter", "multi", "so", "well", "above"])


def repair_hyphens(pages: list[str]) -> list[str]:
    """Join or hyphenate each broken word: as the document itself writes it elsewhere, else by its first part."""
    if not any(BREAK in page for page in pages):
        return pages
    seen = {word for page in pages for word in _WORD.findall(page.lower())}

    def mend(match: re.Match[str]) -> str:
        left, right, more = match.groups()
        joined, hyphenated = f"{left}{right}{more}", f"{left}-{right}{more}"
        if hyphenated.rstrip("-").lower() in seen:
            return hyphenated
        if joined.rstrip("-").lower() in seen:
            return joined
        keeps = left.lower() in _PREFIXES or bool(more) or (right[0].isupper() and not left.isupper())
        return hyphenated if keeps else joined

    return [re.sub(rf"\s*{BREAK}\s*", "-", _BROKEN.sub(mend, page)) for page in pages]
