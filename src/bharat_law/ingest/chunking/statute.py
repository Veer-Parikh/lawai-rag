"""Hierarchical chunking of Acts: a section is the parent; its sub-sections, provisos, explanations, exceptions and
illustrations are the children that search finds."""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass, replace

from bharat_law.core.config import Settings
from bharat_law.ingest.chunking.windows import (
    ChunkBuilder,
    CountTokens,
    Segment,
    base_payload,
    make_units,
    pack,
)
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.ingest.models import Chunked
from bharat_law.legal.acts import ACTS, provision_status
from bharat_law.legal.provisions import ParsedSection, heading_mismatches, split_act

VERSION = "v3"  # also of the section splitter, legal/provisions.py
_MAX_WRONG_HEADINGS = 0.1  # share of headings that may differ from the contents list before the parse is rejected

_SUBSECTION = re.compile(r"\((\d{1,3})([A-Z]{0,2})\)")
_BRACKET_BEFORE = re.compile(r"\s*\d{0,2}\s*\[?$")
_DASHES = "—–―⎯-"
# What may stand before a new sub-section: the end of a sentence or clause, the stars of an omitted clause, a page heading of the Constitution.
_CLAUSE_END = re.compile(rf"(?:[.;:\]*{_DASHES}]|[.;:]\s*[”\"’]|[;,]\s+(?:and|or)|\(Part\s+[IVXLC]+[A-Z]{{0,2}}\.[^()]{{0,90}}\))$")
PARTS = re.compile(
    r"(?P<proviso>(?<=[.:;—–\]])\s*(?:\d{0,2}\[)?Provided\s+(?:further\s+|also\s+)?that\b)"
    r"|(?P<explanation>(?<=[.:;—–\])])\s*(?:\d{0,2}\[)?Explanation\s*(?:\d{1,2}|[IVX]{1,4})?\s*\.?\s*[—–―-])"
    r"|(?P<exception>(?<=[.:;—–\])])\s*(?:\d{0,2}\[)?Exception\s*(?:\d{1,2}|[IVX]{1,4})?\s*\.?\s*[—–―-])"
    r"|(?P<illustration>(?<=[.:;—–\])])\s*Illustrations?\b\.?\s*(?=[(A-Z]))"
)
_SHORT = {"proviso": "prov", "explanation": "expl", "exception": "exc", "illustration": "ill"}
# "CHAPTER XVII OF OFFENCES AGAINST PROPERTY": capitals only, so "under Chapter XVII" in running text never matches.
_CHAPTER = re.compile(r"\b(?:CHAPTER|PART)\s+[IVXLC]+[A-Z]{0,2}\b[\s.:—–―⎯-]*[A-Z][A-Z,’'()\s-]{3,}(?![a-z])")
_CHAPTER_TAIL = 300  # a heading this close to the end of a section belongs to the next one, with any cross-heading


@dataclass(frozen=True)
class Part:
    label: str  # "" for the section itself, "(1)", "(1):prov1", ":expl2"
    kind: str
    text: str


def act_code_for(record: DocumentRecord) -> str:
    """The Act's code in anchors: "BNS" for a T0 Act, "COI" for the Constitution, else the manifest slug."""
    slug = record.doc_id.split(":", 1)[1]
    if slug == "constitution":
        return "COI"
    if slug in ACTS:
        return slug
    prefix = slug.split("-act-")[0]
    return next((code for code in ACTS if code.lower() == prefix), slug)


def ends_clause(before: str) -> bool:
    """Whether a new sub-section may begin after this text."""
    return _CLAUSE_END.search(before[-120:].rstrip()) is not None


def subsection_starts(text: str) -> list[tuple[int, str]]:
    """Offsets of "(1)", "(2)", "(2A)" that open a sub-section: they come in sequence and follow the end of a sentence or
    clause, unlike a cross-reference ("sub-sections (2), (3) and (4) of section 5")."""
    starts: list[tuple[int, str]] = []
    number, suffix = 0, ""
    for match in _SUBSECTION.finditer(text):
        opening = _BRACKET_BEFORE.search(text, 0, match.start())
        begin = opening.start() if opening else match.start()
        before = text[:begin].rstrip()
        after = text[match.end():match.end() + 12].lstrip()
        n, letter = int(match.group(1)), match.group(2)
        if not starts:
            if n != 1 or letter or (before and before[-1] not in _DASHES):
                continue
        else:
            in_sequence = (n in (number + 1, number + 2) and not letter) or (n == number and letter > suffix)
            if not in_sequence or not ends_clause(before) or re.match(r"(?:of|or|and|to|above|below)\b|[,;.]", after):
                continue
        starts.append((begin, f"({n}{letter})"))
        number, suffix = n, letter
    return starts


def _split_clauses(label: str, kind: str, text: str) -> Iterator[Part]:
    matches = list(PARTS.finditer(text))
    first = matches[0].start() if matches else len(text)
    if text[:first].strip():
        yield Part(label, kind, text[:first].strip())
    counts: dict[str, int] = {}
    ends = [*(m.start() for m in matches[1:]), len(text)]
    for match, end in zip(matches, ends, strict=False):
        name = match.lastgroup or ""
        counts[name] = counts.get(name, 0) + 1
        yield Part(f"{label}:{_SHORT[name]}{counts[name]}", name, text[match.start():end].strip())


def split_provision(text: str) -> list[Part]:
    """A section's text as its sub-sections and clauses, in order; nothing is dropped."""
    starts = subsection_starts(text)
    parts: list[Part] = []
    cuts = [*(begin for begin, _ in starts), len(text)]
    parts += _split_clauses("", "section", text[: cuts[0]])
    for (begin, label), end in zip(starts, cuts[1:], strict=True):
        parts += _split_clauses(label, "subsection", text[begin:end])
    return parts


def _assign_chapters(sections: list[ParsedSection], pages: list[str]) -> Iterator[tuple[ParsedSection, str]]:
    """Each section with its chapter heading. The parser leaves a chapter heading at the end of the section before it."""
    opening = _CHAPTER.search(re.sub(r"\s+", " ", pages[sections[0].page - 1]))
    chapter = _tidy(opening.group(0)) if opening and re.match(r"(?:CHAPTER|PART)\s+I\b", opening.group(0)) else ""
    for section in sections:
        headings = list(_CHAPTER.finditer(section.text))
        current = chapter
        if headings:
            chapter = _tidy(headings[-1].group(0))
            tail = next((h.start() for h in headings if len(section.text) - h.start() <= _CHAPTER_TAIL), None)
            if tail is not None:
                section = replace(section, text=section.text[:tail].strip())
        yield section, current


def _tidy(heading: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[.:—–―⎯]+", " ", heading)).strip(" -,(")
    return re.sub(r"\s+[A-Z]$", "", text)  # the letter of a cross-heading: "... PRODUCTION OF THINGS A.—Summons"


def _payload(record: DocumentRecord, code: str, section: str | None, label: str) -> dict:
    payload = {**base_payload(record), "act_code": code}
    if section is not None:
        payload["section"] = section
    act = ACTS.get(code)
    if act is None or record.authority == "india_code":  # a consolidated text: amended up to some day, not as enacted
        payload["text_as_of"] = (record.consolidated_as_of or record.retrieved_at.date()).isoformat()
    if act is None:  # no claim about any date but the one the copy was published or fetched on
        return payload
    subsection = label.split(":")[0]
    if section is not None and provision_status(code, section + subsection, on=act.in_force_from) == "not_in_force":
        payload["not_in_force"] = True  # no effective_from, so a filter by date never returns it
        return payload
    if section is not None and section[-1].isalpha():
        payload["inserted_later"] = True  # "65B" was added by an amendment whose date is not curated: do not guess it
    else:
        payload["effective_from"] = act.in_force_from.isoformat()
    if act.repealed_on:
        payload["effective_to"] = act.repealed_on.isoformat()
    return payload


def chunk_statute(record: DocumentRecord, pages: list[str], *, settings: Settings, count_tokens: CountTokens,
                  corpus_version: str) -> Chunked:
    code = act_code_for(record)
    act = ACTS.get(code)
    name = f"{act.title} ({act.code})" if act else record.title
    parts = split_act(pages)
    if not parts.sections:
        raise ValueError("no numbered sections could be recognised in the text")
    compared, different = heading_mismatches(pages, parts.sections)
    if len(different) > _MAX_WRONG_HEADINGS * compared:  # text under the wrong section number is worse than none (R3)
        raise ValueError(f"{len(different)} of {compared} headings differ from the contents list: {', '.join(different[:10])}")
    strategy = settings.flags.chunking.statute
    builder = ChunkBuilder(record, chunker=f"statute-{strategy}-{VERSION}", corpus_version=corpus_version,
                           context_header=settings.flags.chunking.context_header)
    word, letter = ("Article", "a") if code == "COI" else ("Section", "s")
    limit = settings.chunking.statute_child_tokens

    def add_pages(kind: str, anchor: str, title: str, texts: list[tuple[int, str]], payload: dict) -> None:
        """Text without sections: page anchors, blocks as parents."""
        header = f"{name} › {title}"
        segments = [Segment(text, f"act:{code}:{anchor}" + (f":pg{page}" if anchor != kind else ""), kind)
                    for page, text in texts]
        for block in pack(make_units(segments, limit, count_tokens), settings.chunking.parent_tokens, 0, align=True):
            parent_id = builder.parent(block.first.anchor, header, block.text, block.tokens)
            for window in pack(block.units, limit, 0, align=True):
                builder.chunk(parent_id, window.first.anchor, kind, header, window.text, window.tokens, payload)

    if parts.preamble:
        add_pages("preamble", "preamble", "Preamble", [parts.preamble], _payload(record, code, None, ""))
    for section, chapter in _assign_chapters(parts.sections, pages):
        title = f"{word} {section.number}" + (f". {section.heading}" if section.heading else "")
        text = section.text or section.heading or ""
        if not text:
            continue
        anchor = f"act:{code}:{letter}{section.number}"
        header = " › ".join(filter(None, [name, chapter, title]))
        tokens = count_tokens([text])[0]
        parent_id = builder.parent(anchor, f"{name} › {title}", text, tokens)
        if strategy == "baseline":
            builder.chunk(parent_id, anchor, "section", header, text, tokens, _payload(record, code, section.number, ""))
            continue
        for part in split_provision(text):
            payload = _payload(record, code, section.number, part.label)
            units = make_units([Segment(part.text, anchor + part.label, part.kind)], limit, count_tokens)
            for window in pack(units, limit, 0):
                builder.chunk(parent_id, anchor + part.label, part.kind, header, window.text, window.tokens, payload)

    if parts.schedules:
        add_pages("schedule", "sch", "Schedules", parts.schedules, _payload(record, code, None, ""))
    if parts.reasons:  # explains the Bill; not law, so it has no dates of force
        add_pages("reasons", "sor", "Statement of Objects and Reasons", parts.reasons,
                  {**base_payload(record), "act_code": code})
    return builder.result()
