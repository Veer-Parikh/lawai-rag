"""Chunking of judgments: paragraph-aware rolling windows, with the reporter's headnote kept apart."""
from __future__ import annotations

import re
from collections import Counter
from difflib import SequenceMatcher

from bharat_law.core.config import Settings
from bharat_law.ingest.chunking.windows import (
    PROSE_VERSION,
    ChunkBuilder,
    CountTokens,
    Segment,
    add_prose,
    base_payload,
)
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.ingest.models import Chunked

# Law-report furniture (a longer line has text of the judgment run into the head, and is kept): margin letters A-H, page numbers, "102 SUPREME COURT REPORTS [2022] 10 S.C.R."
_NOISE = re.compile(
    r"^\s*(?:[A-H]|\d{1,4}\s?[A-H]?|.{0,60}SUPREME\s+COURT\s+REPORTS.{0,60}|\[\d{4}\][\s\dA-Za-z.()]{0,20}S\.?\s?C\.?\s?R\.?[\s\dA-H]*)\s*$"
)
# "APPELLATl,l JURISDICTION:" and "APPELLATE JuRISDICTION:" are headings in a scan; "a Magistrate having such jurisdiction:" and "Review Jurisdiction: Scope" are not
_BODY_START = re.compile(r"\b[A-Z]+\s+(?-i:JURISDICTION)\s*:|\b(?!(?-i:[a-z]+\s))[A-Z]+\s+(?!(?-i:[Jj]urisdiction))JURISDICTION\s*:"
                         r"|\b(?:APPELLATE|ORIGINAL|INHERENT)\s+(?-i:J)URISDICTION\s*:|\bJudge?ments?\s+of\s+the\s+Court\s+was\s+delivered", re.IGNORECASE)
_BEFORE_CASE_NUMBER = re.compile(r"(?<!\S)\S{7,40}(?=\s.{0,80}?\b(?:N[o0]s?|Appeals?|Petitions?)\b)", re.DOTALL)  # the last word of a heading
# "The following Judgments were delivered", "The Judgment of SHELAT and DUA, JJ. was delivered by", "The Judgment of the Cou~t was delivered by"
_DELIVERED = re.compile(r"\b(?:Court|Judge?ments?|Orders?|JJ?\.?,?)\s.{0,25}?\b(?:was|were)\s+delivered\b", re.IGNORECASE | re.DOTALL)
_NEXT_CASE = 0.9  # a mark in the last tenth of the text is the heading of the next case in the report, or a quotation
_PARAGRAPH = re.compile(r"^\s*(\d{1,3})\s*\.\s+(?=[A-Z\"“‘(\[])")
_NUMBERED_LINE = re.compile(_PARAGRAPH.pattern, re.MULTILINE)
_MAX_TITLE = 160
_EDGE_LINES = 2


def _running_head_key(line: str) -> str:
    return re.sub(r"[\s\d]+", " ", line).strip().rstrip("ABCDEFGH ").strip()


def clean_pages(pages: list[str]) -> list[str]:
    """Drop margin letters, page numbers and running heads (first or last lines that repeat on three or more pages)."""
    split = [[line for line in page.split("\n") if line.strip() and not _NOISE.match(line)] for page in pages]
    seen: Counter[str] = Counter()
    for lines in split:
        seen.update({_running_head_key(line) for line in lines[:_EDGE_LINES] + lines[-_EDGE_LINES:]})
    heads = {key for key, count in seen.items() if count >= 3 and len(key) >= 6}
    result = []
    for lines in split:
        edges = {*range(min(_EDGE_LINES, len(lines))), *range(max(0, len(lines) - _EDGE_LINES), len(lines))}
        result.append("\n".join(line for i, line in enumerate(lines)
                                if not (i in edges and _running_head_key(line) in heads)))
    return result


def is_reported(record: DocumentRecord) -> bool:
    """Whether the text is from the law report, whose editors put a headnote before the judgment. High Court copies have none."""
    return record.tier == "t3"


def _is_spoilt_heading(word: str) -> bool:
    """Whether a word is what a scan made of JURISDICTION: "JuR1so1cnoN", "WRISDICTION", "CIVILAPPELLATEJURISDICTION"."""
    if sum(letter.isupper() for letter in word) < 3 or "urisdiction" in word:
        return False
    letters = re.sub(r"[^A-Z]", "", word.upper().replace("1", "I"))[-12:]
    return not re.search("JUDIC|JURIDIC", letters) and SequenceMatcher(None, letters, "JURISDICTION").ratio() > 0.6


def body_start(pages: list[str], *, reported: bool = True) -> int:
    """Where the judgment begins after the reporter's headnote, as an offset in the pages joined by line breaks; 0 if that is not marked.
    One judgment in forty has a heading that only the slower look at single words finds."""
    if not reported:
        return 0
    text = "\n".join(pages)
    end = int(len(text) * _NEXT_CASE)
    marked = _BODY_START.search(text)
    if marked and marked.start() < end:
        return marked.start()
    spoilt = next((word.start() for word in _BEFORE_CASE_NUMBER.finditer(text) if word.start() < end and _is_spoilt_heading(word[0])), 0)
    delivered = None if spoilt else _DELIVERED.search(text, 0, len(text) // 2)
    return delivered.start() if delivered else spoilt


def _begins(number: int, paragraph: int) -> bool:
    """Whether a line with this number begins the next paragraph. One or two heads may be lost in a scan."""
    return 1 <= number - paragraph <= 3


def paragraph_heads(pages: list[str], *, reported: bool = True) -> tuple[list[tuple[int, int, int]], list[int]]:
    """Every line of the body that starts with a number, as (page index, offset in the page, number), and which of them begin a
    paragraph; the others belong to lists and to quotations from other judgments."""
    body_from, offset, paragraph = body_start(pages, reported=reported), 0, 0
    lines: list[tuple[int, int, int]] = []
    begins: list[int] = []
    for index, page in enumerate(pages):
        for head in _NUMBERED_LINE.finditer(page):
            if offset + head.end() < body_from:
                continue
            if _begins(number := int(head[1]), paragraph):
                paragraph = number
                begins.append(len(lines))
            lines.append((index, head.start(1), number))
        offset += len(page) + 1
    return lines, begins


def _segments(judgment_id: str, pages: list[str], *, headnotes: bool, reported: bool) -> list[Segment]:
    """Lines grouped by anchor: the page in the headnote and before paragraph 1, then the paragraph."""
    body_from = body_start(pages, reported=reported)
    segments: list[tuple[str, str, list[str]]] = []
    offset = paragraph = 0
    for page_number, page in enumerate(pages, start=1):
        for line in page.split("\n"):
            in_body = offset + len(line) >= body_from
            offset += len(line) + 1
            numbered = _PARAGRAPH.match(line) if in_body else None
            if numbered and _begins(int(numbered.group(1)), paragraph):
                paragraph = int(numbered.group(1))
            anchor = f"{judgment_id}:p{paragraph}" if paragraph else f"{judgment_id}:pg{page_number}"
            kind = "body" if in_body or not headnotes else "headnote"
            if not segments or segments[-1][:2] != (anchor, kind):
                segments.append((anchor, kind, []))
            segments[-1][2].append(line)
    return [Segment("\n".join(lines), anchor, kind) for anchor, kind, lines in segments]


def _with_base_sections(cited: tuple[str, ...]) -> list[str]:
    """``act:BNS:s103(1)`` also counts as a citation of ``act:BNS:s103``."""
    result: dict[str, None] = {}
    for anchor in cited:
        result.setdefault(anchor, None)
        result.setdefault(anchor.split("(")[0], None)
    return list(result)


def chunk_judgment(record: DocumentRecord, pages: list[str], *, settings: Settings, count_tokens: CountTokens,
                   corpus_version: str) -> Chunked:
    year = record.decision_date.year if record.decision_date else None
    title = record.title[:_MAX_TITLE]
    payload = {**base_payload(record), "court": record.court, "year": year,
               "decision_date": record.decision_date.isoformat() if record.decision_date else None,
               "cited_sections": _with_base_sections(record.cited_sections)}
    builder = ChunkBuilder(record, chunker=f"judgment-{settings.flags.chunking.judgment}-{PROSE_VERSION}",
                           corpus_version=corpus_version, context_header=settings.flags.chunking.context_header)
    add_prose(builder, _segments(record.doc_id, clean_pages(pages), headnotes=settings.flags.chunking.headnotes, reported=is_reported(record)),
              header=" › ".join(str(part) for part in (title, record.court, year) if part), title=title,
              payload={k: v for k, v in payload.items() if v is not None}, settings=settings, count_tokens=count_tokens)
    return builder.result()
