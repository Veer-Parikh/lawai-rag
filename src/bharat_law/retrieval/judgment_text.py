"""One judgment to read: its text in numbered paragraphs, under the names that the sources of a result carry.

Chunks are named after the paragraph they begin in ("sc:2022_10_1_9:p12"), or after the page where there is no number yet (":pg3"). The same functions
decide it here, so that a source opens the judgment at its own paragraph.
"""
from __future__ import annotations

from dataclasses import dataclass

from bharat_law.ingest.chunking.judgment import body_start, clean_pages, paragraph_heads


@dataclass(frozen=True)
class Passage:
    anchor: str  # within the judgment: "p12" or "pg3"
    paragraph: int | None  # as printed; None in the headnote, and before the first number
    page: int  # of the PDF, where the passage begins
    headnote: bool  # written by the editors of the law report, not by the court
    text: str  # with the lines of the PDF


def passages_of(pages: list[str], *, reported: bool) -> list[Passage]:
    """``reported``: from the law report, whose editors put a headnote before the judgment."""
    pages = clean_pages(pages)
    lines, begins = paragraph_heads(pages, reported=reported)
    starts = [0]
    for words in pages:
        starts.append(starts[-1] + len(words) + 1)
    text = "\n".join(pages)
    heads = {starts[page] + at: number for page, at, number in (lines[i] for i in begins)}
    first = min(heads, default=len(text))
    # a line that the judgment begins in belongs to it as a whole
    body = text.rfind("\n", 0, body_start(pages, reported=reported)) + 1
    cuts = sorted({*(s for s in starts[:-1] if s < first), *([body] if body < first else []), *heads})
    passages: list[Passage] = []
    page = 0
    for start, end in zip(cuts, [*cuts[1:], len(text)], strict=True):
        while page + 1 < len(pages) and starts[page + 1] <= start:
            page += 1
        if words := text[start:end].strip():
            number = heads.get(start)
            passages.append(Passage(f"p{number}" if number else f"pg{page + 1}", number, page + 1, start < body, words))
    return passages
