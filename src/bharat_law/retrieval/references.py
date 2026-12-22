"""Citations: for every piece of evidence, what it is, who published it, where to check it, and the words it rests on.

Everything comes from records, nothing from a language model: the provenance record of the document, the Act registry and the
page-mapped text of the PDF. The quote is copied from the evidence that is shown (rule R4), and the page is the one those very words
are on; if that is not certain, no page is given.
"""
from __future__ import annotations

import re
import string
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import Any

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.ingest.chunking.judgment import clean_pages, paragraph_heads
from bharat_law.ingest.chunking.windows import split_sentences
from bharat_law.ingest.documents import DocumentRecord, document_registry
from bharat_law.legal.acts import ACTS
from bharat_law.legal.crosswalk import seed_source
from bharat_law.query.dates import spell
from bharat_law.retrieval.evidence import cite
from bharat_law.retrieval.trim import content_words
from bharat_law.retrieval.types import Answer, Citation, CitationKind, Evidence, provision_of

logger = get_logger(__name__)

_QUOTE_CHARS = 300
_MIN_LETTERS = 20  # shorter quotes are on too many pages
_PIECE = 60  # letters at either end that find a quote with a footnote or a page header inside it
_NEAR = 5  # paragraph numbers
_LONGEST = 10_000  # letters, four or five pages: further from its head than this, a sentence is hardly in the same paragraph
_FOOTNOTE = re.compile(r"\d{1,2}\s*\[")
_PART = re.compile(r"\W*(?:\d{0,2}\[)?(Exception|Explanation|Illustrations?|Provided)\b\s*(\d{1,2}|[IVX]{1,4})?")
_NOT_LETTERS = bytes(b for b in range(128) if not chr(b).isalnum())
_LOWER = bytes.maketrans(string.ascii_uppercase.encode(), string.ascii_lowercase.encode())
_VERSUS = re.compile(r"\s+(?:versus|vs\.?)\s+", re.IGNORECASE)
_PAGE_ANCHOR = re.compile(r":(?:sch:)?pg(\d+)$")
_KINDS: dict[str, CitationKind] = {"judgment": "judgment", "explanatory": "explanatory", "notification": "notification"}


@dataclass(frozen=True)
class Cited:
    """The same evidence and answer, now with the numbers of their citations."""

    evidence: list[Evidence]
    answer: Answer | None
    citations: tuple[Citation, ...]
    warnings: tuple[str, ...]


def _letters(text: str) -> str:
    """ASCII letters and digits only, without the numbers of footnotes: "2[imprisonment for life]". Line breaks, hyphens and spaces
    differ between the PDF and our chunks; the letters do not."""
    return _FOOTNOTE.sub("", text).encode("ascii", "ignore").translate(_LOWER, _NOT_LETTERS).decode("ascii")


@dataclass(frozen=True)
class _Text:
    """A document as one string of letters, with the places in it where pages end and where numbered lines start."""

    letters: str
    ends: list[int]
    heads: list[tuple[int, int]]  # (place, number); judgments only
    begins: list[int]  # indexes of the heads that begin a paragraph

    def pages(self, words: str) -> set[int]:
        return {bisect_right(self.ends, m.start()) + 1 for m in re.finditer(re.escape(words), self.letters)}

    def paragraph(self, words: str) -> int | None:
        """The number of the paragraph with these words, if there is no doubt: the next paragraph has the next number, and no line in
        between has this number or one just before it. Otherwise a head was lost in the scan, a quoted judgment was taken for this one,
        or another judge's opinion begins in between and counts from 1 again."""
        if self.letters.count(words) != 1:
            return None
        place = self.letters.index(words)
        at = bisect_right([self.heads[i][0] for i in self.begins], place) - 1
        if at < 0 or at + 1 >= len(self.begins):
            return None
        first, after = self.begins[at], self.begins[at + 1]
        start, number = self.heads[first]
        if place - start > _LONGEST:
            return None
        sure = self.heads[after][1] == number + 1 and not any(number - _NEAR <= n <= number for _, n in self.heads[first + 1:after])
        return number if sure else None


@lru_cache(maxsize=64)
def _read(path: Path, _size: int, judgment: bool) -> _Text:
    pages = path.read_bytes().decode("utf-8").split("\f")
    lines: list[tuple[int, int, int]] = []
    begins: list[int] = []
    if judgment:
        pages = clean_pages(pages)  # without running heads, like the chunks
        lines, begins = paragraph_heads(pages)
    letters = [_letters(page) for page in pages]
    ends = list(accumulate(map(len, letters)))
    heads = [((ends[page - 1] if page else 0) + len(_letters(pages[page][:offset])), number) for page, offset, number in lines]
    return _Text("".join(letters), ends, heads, begins)


def quote_of(item: Evidence, wanted: set[str]) -> tuple[str, str | None]:
    """The sentence of the evidence that says most about the question, and the anchor of the passage it is in (None if it
    is not in a passage a search found)."""
    passages = [" ".join(p.split()) for p in item.passages]
    best: tuple[float, str, str | None] | None = None
    for sentence in (s for piece in item.text.split("\u2026") for s in split_sentences(piece)):
        at = next((n for n, p in enumerate(passages) if sentence in p), None)
        score = len(content_words(sentence) & wanted) + (0 if at is None else 1.5 if at == 0 else .5) - (len(sentence.split()) < 4)
        if best is None or score > best[0]:
            best = score, sentence, item.places[at] if at is not None and at < len(item.places) else None
    if best is None:
        return "", None
    _, sentence, place = best
    if len(sentence) > _QUOTE_CHARS:
        sentence = sentence[:_QUOTE_CHARS].rsplit(" ", 1)[0] + " \u2026"
    return sentence, place


class Citer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _records(self, doc_ids: Sequence[str]) -> Mapping[str, DocumentRecord]:
        if not (self._settings.paths.state_dir / "documents.sqlite3").exists():
            return {}
        return document_registry(self._settings).get_many(doc_ids)

    def _locate(self, record: DocumentRecord | None, anchor: str, quote: str) -> tuple[int | None, int | None]:
        """The PDF page with the quoted words (a quote may run over into another one) and, in a judgment, the numbered paragraph.
        None where that is not certain."""
        if record is None or not record.text_path or len(words := _letters(quote.removesuffix(" \u2026"))) < _MIN_LETTERS:
            return None, None
        path = self._settings.paths.normalized_dir / record.text_path
        try:
            text = _read(path, path.stat().st_size, record.authority == "judgment")
        except OSError as exc:
            logger.warning("no text of %s to find a page in: %s", record.doc_id, type(exc).__name__)
            return None, None
        # the beginning or the end alone, for a quote with a footnote or a page header inside it
        words, pages = next(((part, found) for part in (words, words[:_PIECE], words[-_PIECE:]) if (found := text.pages(part))), ("", set[int]()))
        named = _PAGE_ANCHOR.search(anchor)
        page = int(named[1]) if named and int(named[1]) in pages else pages.pop() if len(pages) == 1 else None
        return page, text.paragraph(words) if words else None

    def cite(self, evidence: Sequence[Evidence], question: str, answer: Answer | None = None,
             proofs: Mapping[str, Evidence] | None = None) -> Cited:
        """Numbers follow the order of the evidence; what else an instant answer rests on comes after it. ``proofs`` has the text of
        such sources, as far as we have it."""
        proofs = proofs or {}
        sources = [s for statement in answer.statements for s in statement.sources] if answer else []
        ids = list(dict.fromkeys([*(e.doc_id for e in (*evidence, *proofs.values())), *(s for s in sources if s and not s.startswith(("act:", "crosswalk:")))]))
        records = self._records(ids)
        wanted, missing = content_words(question), list[str]()
        citations = []
        for number, item in enumerate(evidence, start=1):
            record = records.get(item.doc_id)
            citations.append(self._of(item, number, record, wanted))
            if record is None:
                missing.append(citations[-1].label)
        numbers = {c.anchor: c.number for c in reversed(citations) if c.anchor}

        def number_of(source: str, statement: str) -> int:
            table, proof = source.startswith("crosswalk:"), proofs.get(source)
            key = "crosswalk" if table else source
            at = numbers.get(key) or numbers.get(provision_of(source) or "") or numbers.get(proof.anchor if proof else "")
            if at is None:
                at = len(citations) + 1
                if proof:
                    says = "is hereby repealed" if source.startswith("act:") else statement  # a section that is only a proof repeals an Act
                    citation = self._of(proof, at, records.get(proof.doc_id), content_words(says))
                    citations.append(citation if source.startswith("act:") else replace(citation, label=source))
                    numbers[proof.anchor] = at
                else:
                    citations.append(_mapping_table(at) if table else _other(source, at, records.get(source)))
                numbers[key] = at
            return at

        if answer:
            answer = replace(answer, statements=tuple(
                replace(s, citations=tuple(dict.fromkeys(number_of(source, s.text) for source in s.sources if source))) for s in answer.statements))
        warnings = (f"No source record for {'; '.join(missing)}: publisher and link are not shown.",) if missing else ()
        return Cited([replace(e, citation=n) for n, e in enumerate(evidence, start=1)], answer, tuple(citations), warnings)

    def _of(self, item: Evidence, number: int, record: DocumentRecord | None, wanted: set[str]) -> Citation:
        quote, place = quote_of(item, wanted)
        page, paragraph = self._locate(record, place or item.anchor, quote)
        passage = next((p for p, a in zip(item.passages, item.places, strict=False) if a == place and quote.removesuffix(" \u2026") in " ".join(p.split())), "")
        if item.anchor.startswith("act:"):
            kind: CitationKind = "statute"
            label, text = _statute(item, place, passage, page)
        else:
            kind = _KINDS.get(item.status, "explanatory")
            label, text = _document(record, item, paragraph, page)
        return Citation(number, kind, label, text, anchor=item.anchor, quote=quote, page=page, **_origin(record))


def _origin(record: DocumentRecord | None) -> dict[str, Any]:
    if record is None:
        return {}
    return {"source": record.publisher, "url": record.source_url, "file": record.raw_member, "licence": record.licence,
            "issued_on": record.decision_date or record.publication_date, "retrieved_on": record.retrieved_at.date()}


def _statute(item: Evidence, place: str | None, passage: str, page: int | None) -> tuple[str, str]:
    code = item.anchor.split(":")[1]
    act = ACTS.get(code)
    name = f"{act.title} ({act.act_number})" if act else item.title.split(" \u203a ")[0] or code
    if provision_of(item.anchor) is None:
        where = "Preamble" if ":preamble" in item.anchor else "Schedules" + _on_page(page)
        return f"{code}, {where}", f"{name}, {where}"
    label = cite(place or item.anchor)
    if part := _PART.match(passage) if place and re.search(r":(?:exc|expl|ill|prov)\d*$", place) else None:
        label += ", proviso" if part[1] == "Provided" else f", {part[1]}{f' {part[2]}' if part[2] else ''}"
    kind = "art. " if " art. " in label else "s. "
    section = label[label.index(kind):]
    return label, f"{name}, {section.replace('art. ', 'Article ', 1) if kind == 'art. ' else section}"


def _on_page(page: int | None) -> str:
    """Pages are counted from the first page of the PDF; the numbers printed on them often differ."""
    return f", p. {page} of the PDF" if page else ""


def _document(record: DocumentRecord | None, item: Evidence, paragraph: int | None, page: int | None) -> tuple[str, str]:
    name = _VERSUS.sub(" v. ", (record.title if record else item.title) or item.doc_id)
    if item.status == "judgment":
        return _case(record, name, f", para {paragraph}" if paragraph else _on_page(page))
    issued = spell(record.publication_date) if record and record.publication_date else ""
    return f"{name}{_on_page(page)}", f"{name}{f' ({issued})' if issued and issued not in name else ''}{_on_page(page)}"


def _case(record: DocumentRecord | None, name: str, where: str = "") -> tuple[str, str]:
    if record is None:
        return f"{name}{where}", f"{name}{where}"
    reported = [c for c in (record.citation, record.case_id) if c]
    decided = ", ".join(filter(None, (record.court, spell(record.decision_date) if record.decision_date else None)))
    return ", ".join([name, *reported[:1]]) + where, ", ".join([name, *reported]) + (f" ({decided})" if decided else "") + where


def _mapping_table(number: int) -> Citation:
    table = seed_source()
    text = "Comparison table of the old and the new criminal laws. It is explanatory; the Gazette text decides."
    return Citation(number, "mapping_table", "Comparison table of the old and new criminal laws", text, source=table["publisher"], url=table["url"])


def _other(source: str, number: int, record: DocumentRecord | None) -> Citation:
    """What an instant answer names beyond its evidence: a notification, an Act, a judgment, or a section that is not shown."""
    if record is not None:
        name = _VERSUS.sub(" v. ", record.title)
        label, text = _case(record, name) if record.authority == "judgment" else (name, name)
        kind: CitationKind = "judgment" if record.authority == "judgment" else "explanatory" if record.authority == "explanatory" else "notification"
        return Citation(number, kind, label, text, **_origin(record))
    if source.startswith("act:"):
        act = ACTS.get(source.split(":")[1])
        section = cite(source)
        return Citation(number, "statute", section, f"{act.title} ({act.act_number}), {section.split(' ', 1)[1]}" if act else section, anchor=source,
                        source=act.publisher if act else "", url=act.source_url if act else None)
    for act in ACTS.values():
        if act.commencement and source == f"{act.commencement.label}, {spell(act.commencement.issued_on)}":
            return Citation(number, "instrument", source, f"{source}, bringing the {act.title} into force", source=act.commencement.publisher,
                            url=act.commencement.url, issued_on=act.commencement.issued_on)
        if source == f"{act.title} ({act.act_number})":
            return Citation(number, "instrument", source, source, source=act.publisher, url=act.source_url)
    return Citation(number, "instrument", source, source)
