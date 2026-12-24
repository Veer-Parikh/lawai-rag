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
from itertools import accumulate, pairwise
from pathlib import Path
from typing import Any

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.ingest.chunking.judgment import body_start, clean_pages, is_reported, paragraph_heads
from bharat_law.ingest.chunking.windows import split_sentences
from bharat_law.ingest.documents import DocumentRecord, document_registry
from bharat_law.legal.acts import ACTS
from bharat_law.legal.crosswalk import seed_source
from bharat_law.query.dates import spell
from bharat_law.retrieval.clauses import central_text, clause_span, is_note, name_at, numbers_in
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
_APPOINTS = re.compile(r"hereby\s+appoints\b")  # what a commencement notification is quoted for
_STEM = 5  # "declaration" and "declared" are one word when a sentence is chosen
# Words of the citation, not of the topic: "What does section 125(3) of the CrPC say?"
_CITING = {"section", "sections", "article", "articles", "clause", "sub", "act", "code", "say", "says", "about", "mean", "means", "not", *(code.lower() for code in (*ACTS, "COI"))}
_RUNNING_HEAD = re.compile(r"^\(Part\s+[IVXLC]+[A-Z]{0,2}\.[^()]{0,90}\)\s*")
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
    partial: bool = False  # a text could not be read; it may be there next time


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
    body: int  # where the judgment begins after the headnote

    def places(self, words: str) -> list[int]:
        """Where the words are: in the judgment itself, or else in the headnote."""
        places = [m.start() for m in re.finditer(re.escape(words), self.letters)]
        return [p for p in places if p >= self.body] or places

    def paragraph(self, place: int) -> int | None:
        """The number of the paragraph at this place, if there is no doubt: the next paragraph has the next number, and no line in
        between has this number or one just before it. Otherwise a head was lost in the scan, a quoted judgment was taken for this one,
        or another judge's opinion begins in between and counts from 1 again. Nor may the same number stand next to its neighbour anywhere
        else: then a judgment that is quoted at length has such paragraphs too, and either could be meant."""
        at = bisect_right([self.heads[i][0] for i in self.begins], place) - 1
        if at < 0 or at + 1 >= len(self.begins):
            return None
        first, after = self.begins[at], self.begins[at + 1]
        start, number = self.heads[first]
        if place - start > _LONGEST:
            return None
        numbers = [n for _, n in self.heads]
        sure = numbers[after] == number + 1 and not any(number - _NEAR <= n <= number for n in numbers[first + 1:after])
        again = any(n == number and k != first and (number + 1 in numbers[k + 1:k + 4] or number - 1 in numbers[max(0, k - 3):k]) for k, n in enumerate(numbers))
        return number if sure and not again else None


@lru_cache(maxsize=64)
def _read(path: Path, _state: tuple[int, int], judgment: bool, reported: bool) -> _Text:
    pages = path.read_bytes().decode("utf-8").split("\f")
    lines: list[tuple[int, int, int]] = []
    begins: list[int] = []
    body = 0
    if judgment:
        pages = clean_pages(pages)  # without running heads, like the chunks
        lines, begins = paragraph_heads(pages, reported=reported)
        body = len(_letters("\n".join(pages)[:body_start(pages, reported=reported)]))
    letters = [_letters(page) for page in pages]
    ends = list(accumulate(map(len, letters)))
    heads = [((ends[page - 1] if page else 0) + len(_letters(pages[page][:offset])), number) for page, offset, number in lines]
    return _Text("".join(letters), ends, heads, begins, body)


@dataclass(frozen=True)
class Quote:
    words: str = ""
    where: str = ""  # in a section: "(2)", ", Exception 4"; "" if there is a doubt
    place: str | None = None  # the anchor of the found passage with these words


def quote_of(item: Evidence, wanted: set[str], clauses: Sequence[str] = ()) -> Quote:
    """The sentence of the evidence that says most about the question. In a section it is one of the central law, not of an editor's note
    or of what a State changed for itself, and of one of the ``clauses`` if they are given and shown."""
    provision = provision_of(item.anchor)
    whole = " ".join((item.section or item.text).split())
    law = central_text(whole) if provision else ""
    numbers = numbers_in(law)
    stems = {w[:_STEM] for w in wanted if not provision or w not in _CITING and not re.search(r"\d", w)}
    spans = {c.removeprefix(provision): span for c in clauses if (span := clause_span(whole, c.removeprefix(provision)))} if provision else {}
    passages = [" ".join(p.split()) for p in item.passages]
    found: list[tuple[str, float, int, str, str | None]] = []
    after = 0
    openings = {0} if not spans else {begin for begin, _ in spans.values()}  # with no topic to look for, a rule is quoted from its beginning
    for sentence in (s for piece in item.text.split("\u2026") for s in split_sentences(piece)):
        parts = [("", 0, sentence)]
        if provision:
            sentence = _RUNNING_HEAD.sub("", sentence)
            at = law.find(sentence, after)
            at = at if at >= 0 else law.find(sentence)
            if at < 0 or not sentence:
                continue
            after, end = at + 1, at + len(sentence)
            cuts = [*pairwise((at, *(n for n in numbers if at < n < end), end))]
            # "(a) in his presence; or (b) on a complaint" is one sentence and two clauses
            clipped = [(label, max(a, first), min(b, last)) for label, (first, last) in spans.items() for a, b in cuts]
            parts = [(label, a, law[a:b].strip()) for label, a, b in (*(("", a, b) for a, b in cuts), *clipped) if a < b]
        for label, at, words in parts:
            if not words or provision and is_note(words):
                continue
            passage = next((n for n, p in enumerate(passages) if words in p), None)
            score = len({w[:_STEM] for w in content_words(words)} & stems) + (0 if passage is None else 1.5 if passage == 0 else .5) - (len(words.split()) < 4)
            score += 3 * (not stems and provision is not None and at in openings)
            found.append((label, score, at, words, item.places[passage] if passage is not None and passage < len(item.places) else None))
    if not found:
        return Quote()
    meant, _, at, sentence, place = max(found, key=lambda f: (bool(f[0]), f[1]))  # the first of the best
    where = ""
    if provision:
        names = {name_at(law, m.start()) for m in re.finditer(re.escape(sentence), law)} if law.count(sentence) > 1 else {name_at(law, at)}
        where = names.pop() if len(names) == 1 else ""
        if meant:
            where = where if where.startswith(meant) else meant
        elif clauses:  # another clause than the one that was asked about: only the section is named
            where = ""
    if item.status == "notification" and (appoints := _APPOINTS.search(sentence)):
        sentence = f"\u2026 {sentence[appoints.start():]}"
    if len(sentence) > _QUOTE_CHARS:
        sentence = sentence[:_QUOTE_CHARS].rsplit(" ", 1)[0] + " \u2026"
    return Quote(sentence, where, place)


@dataclass(frozen=True)
class _Place:
    """The PDF page with the quoted words (a quote may run over into another one) and, in a judgment, the numbered paragraph. None where
    that is not certain."""

    page: int | None = None
    paragraph: int | None = None
    headnote: bool = False  # only the reporter's summary has these words


def _locate(text: _Text, anchor: str, quote: str) -> _Place:
    if len(words := _letters(quote.removeprefix("\u2026 ").removesuffix(" \u2026"))) < _MIN_LETTERS:
        return _Place()
    # the beginning or the end alone, for a quote with a footnote or a page header inside it
    places = next((found for part in (words, words[:_PIECE], words[-_PIECE:]) if (found := text.places(part))), [])
    pages = {bisect_right(text.ends, p) + 1 for p in places}
    named = _PAGE_ANCHOR.search(anchor)
    page = int(named[1]) if named and int(named[1]) in pages else pages.pop() if len(pages) == 1 else None
    return _Place(page, text.paragraph(places[0]) if len(places) == 1 else None, bool(places) and places[0] < text.body)


class Citer:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _records(self, doc_ids: Sequence[str]) -> Mapping[str, DocumentRecord]:
        if not (self._settings.paths.state_dir / "documents.sqlite3").exists():
            return {}
        return document_registry(self._settings).get_many(doc_ids)

    def _text(self, record: DocumentRecord | None) -> _Text | None:
        if record is None or not record.text_path:
            return None
        path = self._settings.paths.normalized_dir / record.text_path
        try:
            stat = path.stat()
            return _read(path, (stat.st_size, stat.st_mtime_ns), record.authority == "judgment", is_reported(record))
        except OSError as exc:
            logger.warning("no text of %s to find a page in: %s", record.doc_id, type(exc).__name__)
            return None

    def cite(self, evidence: Sequence[Evidence], question: str, answer: Answer | None = None,
             proofs: Mapping[str, Evidence] | None = None) -> Cited:
        """Numbers follow the order of the evidence; then come further clauses of a section that the question names, and what else an instant
        answer rests on. ``proofs`` has the text of such sources, as far as we have it."""
        proofs = proofs or {}
        sources = [s for statement in answer.statements for s in statement.sources] if answer else []
        ids = list(dict.fromkeys([*(e.doc_id for e in (*evidence, *proofs.values())), *(s for s in sources if s and not s.startswith(("act:", "crosswalk:")))]))
        records = self._records(ids)
        wanted, missing = content_words(question), list[str]()
        unread: dict[str, None] = {}
        citations: list[Citation] = []
        numbers: dict[str, int] = {}

        def add(item: Evidence, words: set[str], clauses: Sequence[str] = (), names: Sequence[str] = ()) -> Citation:
            record = records.get(item.doc_id)
            citation, read = self._of(item, len(citations) + 1, record, words, clauses)
            citations.append(citation)
            for name in (*names, *clauses):
                numbers.setdefault(name, citation.number)
            if not read:
                unread[citation.label] = None
            return citation

        named = [[c for c in e.about if clause_span(e.section, c.removeprefix(e.anchor))] if e.relation is None else [] for e in evidence]
        for item, clauses in zip(evidence, named, strict=True):
            old = next((c.quote for c in citations if item.relation and c.anchor == item.successor_of), "")  # the same rule in the new Act
            citation = add(item, wanted | content_words(old), clauses[:1] or item.about, [item.anchor])
            if item.doc_id not in records:
                missing.append(citation.label)
        for item, clauses in zip(evidence, named, strict=True):
            for clause in clauses[1:]:
                add(item, wanted, [clause])

        def number_of(source: str, statement: str) -> int:
            table, proof = source.startswith("crosswalk:"), proofs.get(source)
            key = "crosswalk" if table else source
            at = numbers.get(key) or numbers.get(provision_of(source) or "") or numbers.get(proof.anchor if proof else "")
            if at is None:
                if proof:
                    law = source.startswith("act:")  # a section that is only a proof repeals an Act
                    says = "is hereby repealed" if law else "hereby appoints the date on which the provisions shall come into force"
                    at = add(proof, content_words(says), names=[proof.anchor]).number
                    if not law:
                        citations[-1] = replace(citations[-1], label=source)
                else:
                    at = len(citations) + 1
                    citations.append(_mapping_table(at) if table else _other(source, at, records.get(source)))
                    if not citations[-1].source:
                        missing.append(citations[-1].label)
                numbers[key] = at
            return at

        if answer:
            answer = replace(answer, statements=tuple(
                replace(s, citations=tuple(dict.fromkeys(number_of(source, s.text) for source in s.sources if source))) for s in answer.statements))
        warnings = [f"No source record for {'; '.join(missing)}: publisher and link are not shown."] if missing else []
        if unread:
            warnings.append(f"The text of {'; '.join(unread)} could not be read again: its page is not shown.")
        return Cited([replace(e, citation=n) for n, e in enumerate(evidence, start=1)], answer, tuple(citations), tuple(warnings), partial=bool(unread))

    def _of(self, item: Evidence, number: int, record: DocumentRecord | None, wanted: set[str], clauses: Sequence[str]) -> tuple[Citation, bool]:
        """The citation, and whether the document's text could be read to find the page."""
        quote = quote_of(item, wanted, clauses)
        text = self._text(record)
        at = _locate(text, quote.place or item.anchor, quote.words) if text else _Place()
        if item.anchor.startswith("act:"):
            reasons = ":sor:" in item.anchor  # of the Bill
            kind: CitationKind = "explanatory" if reasons else "statute"
            label, words = _statute(item, quote.where, at.page)
        else:
            kind = _KINDS.get(item.status, "explanatory")
            label, words = _document(record, item, at)
        citation = Citation(number, kind, label, words, anchor=item.anchor, quote=quote.words, page=at.page, **_origin(record))
        return citation, text is not None or record is None or not record.text_path


def _origin(record: DocumentRecord | None) -> dict[str, Any]:
    if record is None:
        return {}
    return {"source": record.publisher, "url": record.source_url, "file": record.raw_member, "licence": record.licence,
            "issued_on": record.decision_date or record.publication_date, "retrieved_on": record.retrieved_at.date()}


def _statute(item: Evidence, where: str, page: int | None) -> tuple[str, str]:
    code = item.anchor.split(":")[1]
    act = ACTS.get(code)
    name = f"{act.title} ({act.act_number})" if act else item.title.split(" \u203a ")[0] or code
    provision = provision_of(item.anchor)
    if provision is None:
        if ":sor:" in item.anchor:
            reasons = "Statement of Objects and Reasons"
            return f"{code}, {reasons}{_on_page(page)}", f"{name}, {reasons} of the Bill{_on_page(page)}: not part of the Act"
        part = "Preamble" if ":preamble" in item.anchor else "Schedules" + _on_page(page)
        return f"{code}, {part}", f"{name}, {part}"
    label = cite(provision) + where
    kind = "art. " if " art. " in label else "s. "
    section = label[label.index(kind):]
    return label, f"{name}, {section.replace('art. ', 'Article ', 1) if kind == 'art. ' else section}"


def _on_page(page: int | None) -> str:
    """Pages are counted from the first page of the PDF; the numbers printed on them often differ."""
    return f", p. {page} of the PDF" if page else ""


def _document(record: DocumentRecord | None, item: Evidence, at: _Place) -> tuple[str, str]:
    name = _VERSUS.sub(" v. ", (record.title if record else item.title) or item.doc_id)
    if item.status == "judgment":
        return _case(record, name, f", para {at.paragraph}" if at.paragraph else f"{', headnote' if at.headnote else ''}{_on_page(at.page)}")
    issued = spell(record.publication_date) if record and record.publication_date else ""
    return f"{name}{_on_page(at.page)}", f"{name}{f' ({issued})' if issued and issued not in name else ''}{_on_page(at.page)}"


def _case(record: DocumentRecord | None, name: str, where: str = "") -> tuple[str, str]:
    if record is None:
        return f"{name}{where}", f"{name}{where}"
    reported = [c for c in (record.citation, record.case_id) if c and c != name]
    decided = ", ".join(filter(None, (record.court, spell(record.decision_date) if record.decision_date else None)))
    court = [record.court] if record.court and not is_reported(record) else []  # "[2012] 6 S.C.R. 592" says which court it was, a case number does not
    if record.case_id:  # High Court titles begin with the number: "BAIL APPLN./223/2024 of N. KHAN v. THE STATE"
        name = name.removeprefix(f"{record.case_id} of ")
    return ", ".join([name, *reported[:1], *court]) + where, ", ".join([name, *reported]) + (f" ({decided})" if decided else "") + where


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
