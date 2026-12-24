"""Token-limited windows over sentences, shared by every chunker."""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

from bharat_law.core.config import Settings
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.ingest.models import Chunk, Chunked, Parent, stable_id

CountTokens = Callable[[Sequence[str]], list[int]]

_SENTENCE_END = re.compile(r"(?<=[.;:?!])\s+(?=[A-Z\"“‘'(\[\d])")
# A full stop after these does not end a sentence ("A v. B", "s. 302", "Mr. Rao", "J. Krishna").
_ABBREVIATION = re.compile(
    r"(?:^|[\s(])(?:v|vs|ss?|secs?|nos?|mr|mrs|ms|dr|sh|smt|ltd|co|arts?|cls?|pp?|paras?|jj|cj|hon|[A-Z])\.$",
    re.IGNORECASE)
_SENTENCE_WINDOW_TOKENS = 80  # the "sentence_window" variant: one or a few whole sentences per child
PROSE_VERSION = "v2"


@dataclass(frozen=True)
class Unit:
    """The smallest piece a window is built from: a sentence, or part of an over-long one."""

    text: str
    tokens: int
    anchor: str
    kind: str


@dataclass(frozen=True)
class Segment:
    """A stretch of text that shares one anchor (a paragraph, or a page)."""

    text: str
    anchor: str
    kind: str = "body"


@dataclass(frozen=True)
class Window:
    units: tuple[Unit, ...]
    fresh: int  # index of the first unit that is not overlap from the window before

    @property
    def text(self) -> str:
        return " ".join(u.text for u in self.units)

    @property
    def tokens(self) -> int:
        return sum(u.tokens for u in self.units)

    @property
    def first(self) -> Unit:
        return self.units[self.fresh]


def split_sentences(text: str) -> list[str]:
    sentences: list[str] = []
    for piece in _SENTENCE_END.split(re.sub(r"\s+", " ", text).strip()):
        if sentences and _ABBREVIATION.search(sentences[-1][-10:]):  # the longest is "paras."; from the start, a page of "A v. B" takes seconds
            sentences[-1] = f"{sentences[-1]} {piece}"
        elif piece:
            sentences.append(piece)
    return sentences


def _halve(text: str) -> list[str]:
    words = text.split(" ")
    if len(words) > 1:
        middle = len(words) // 2
        return [" ".join(words[:middle]), " ".join(words[middle:])]
    middle = len(text) // 2  # one endless "word": OCR noise or a ruled line
    return [text[:middle], text[middle:]]


def make_units(segments: Sequence[Segment], limit: int, count_tokens: CountTokens) -> list[Unit]:
    """Sentences with their token counts; a sentence longer than ``limit`` is halved until every part fits."""
    pending = [Unit(s, 0, seg.anchor, seg.kind) for seg in segments for s in split_sentences(seg.text)]
    counts = count_tokens([u.text for u in pending]) if pending else []
    units = [replace(u, tokens=n) for u, n in zip(pending, counts, strict=True)]
    while any(u.tokens > limit and len(u.text) > 1 for u in units):
        split: list[Unit] = []
        for unit in units:
            if unit.tokens > limit and len(unit.text) > 1:
                halves = _halve(unit.text)
                split += [replace(unit, text=h, tokens=n) for h, n in zip(halves, count_tokens(halves), strict=True)]
            else:
                split.append(unit)
        units = split
    return units


def pack(units: Sequence[Unit], max_tokens: int, overlap_tokens: int, *, align: bool = False) -> list[Window]:
    """Greedy windows of at most ``max_tokens``. Each starts with up to ``overlap_tokens`` of whole units from the end of
    the one before. With ``align``, a window that is at least 60% full closes at an anchor (paragraph) boundary."""
    windows: list[Window] = []
    current: list[Unit] = []
    fresh = total = 0
    for unit in units:
        new_anchor = align and len(current) > fresh and unit.anchor != current[-1].anchor
        full = total + unit.tokens > max_tokens
        if len(current) > fresh and (full or (new_anchor and total >= 0.6 * max_tokens)):
            windows.append(Window(tuple(current), fresh))
            tail: list[Unit] = []
            kept = 0
            for previous in reversed(current):
                if kept + previous.tokens > overlap_tokens or kept + previous.tokens + unit.tokens > max_tokens:
                    break
                tail.insert(0, previous)
                kept += previous.tokens
            current, fresh, total = tail, len(tail), kept
        current.append(unit)
        total += unit.tokens
    if len(current) > fresh:
        windows.append(Window(tuple(current), fresh))
    return windows


class ChunkBuilder:
    """Collects one document's parents and chunks and gives them stable ids."""

    def __init__(self, record: DocumentRecord, *, chunker: str, corpus_version: str, context_header: bool) -> None:
        self._record = record
        self._chunker = chunker
        self._version = corpus_version
        self._context_header = context_header
        self._seen: dict[tuple[str, str], int] = {}
        self.parents: list[Parent] = []
        self.chunks: list[Chunk] = []

    def _id(self, role: str, anchor: str) -> str:
        ordinal = self._seen.get((role, anchor), 0)
        self._seen[(role, anchor)] = ordinal + 1
        return stable_id(role, self._record.doc_id, anchor, ordinal, self._chunker)

    def parent(self, anchor: str, title: str, text: str, tokens: int) -> str:
        parent_id = self._id("parent", anchor)
        self.parents.append(Parent(parent_id, self._record.doc_id, anchor, title, text, tokens))
        return parent_id

    def chunk(self, parent_id: str, anchor: str, kind: str, header: str, text: str, tokens: int, payload: dict) -> None:
        self.chunks.append(Chunk(
            chunk_id=self._id("chunk", anchor), parent_id=parent_id, doc_id=self._record.doc_id, anchor=anchor, kind=kind,
            seq=len(self.chunks), header=header if self._context_header else "", text=text, token_count=tokens,
            chunker=self._chunker, corpus_version=self._version, payload=payload,
        ))

    def result(self) -> Chunked:
        return Chunked(self.parents, self.chunks)


def add_prose(builder: ChunkBuilder, segments: Sequence[Segment], *, header: str, title: str, payload: dict,
              settings: Settings, count_tokens: CountTokens) -> None:
    """Chunk running text with the strategy of ``flags.chunking.judgment``. Parents never mix two kinds of text, and
    overlap never crosses a parent."""
    sizes, strategy = settings.chunking, settings.flags.chunking.judgment
    if strategy == "baseline":
        units = make_units(segments, sizes.baseline_tokens, count_tokens)
        for window in pack(units, sizes.baseline_tokens, sizes.baseline_overlap):
            parent_id = builder.parent(window.first.anchor, title, window.text, window.tokens)
            builder.chunk(parent_id, window.first.anchor, window.first.kind, header, window.text, window.tokens, payload)
        return
    limit, overlap = ((_SENTENCE_WINDOW_TOKENS, 0) if strategy == "sentence_window"
                      else (sizes.child_tokens, sizes.overlap_tokens))
    limit = min(limit, sizes.child_tokens)
    for kind in dict.fromkeys(s.kind for s in segments):
        units = make_units([s for s in segments if s.kind == kind], limit, count_tokens)
        for block in pack(units, sizes.parent_tokens, 0, align=True):
            parent_id = builder.parent(block.first.anchor, title, block.text, block.tokens)
            for window in pack(block.units, limit, overlap, align=True):
                builder.chunk(parent_id, window.first.anchor, kind, header, window.text, window.tokens, payload)


def base_payload(record: DocumentRecord) -> dict:
    return {"tier": record.tier, "authority": record.authority, "doc_type": record.doc_type, "domain": record.domain}
