"""What changed between the wording of two provisions, word by word."""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from bharat_law.retrieval.types import DiffPart

MAX_WORDS = 3000  # both texts together; beyond this a word diff is neither fast nor readable


def _key(word: str) -> str:
    """Brackets with a footnote number ("12[India]") and punctuation come from the printed copy, not from the law."""
    return re.sub(r"[^\w]", "", re.sub(r"^\d+(?=\[)", "", word)).lower() or word


def diff(old: str, new: str) -> tuple[DiffPart, ...]:
    """Empty when the texts are too long. Unchanged words are shown as the new text has them."""
    before, after = old.split(), new.split()
    if len(before) + len(after) > MAX_WORDS:
        return ()
    parts: list[DiffPart] = []
    matcher = SequenceMatcher(None, [_key(w) for w in before], [_key(w) for w in after], autojunk=False)
    for op, a, b, c, d in matcher.get_opcodes():
        if op == "equal":
            parts.append(DiffPart("same", " ".join(after[c:d])))
            continue
        if b > a:
            parts.append(DiffPart("removed", " ".join(before[a:b])))
        if d > c:
            parts.append(DiffPart("added", " ".join(after[c:d])))
    return tuple(parts)
