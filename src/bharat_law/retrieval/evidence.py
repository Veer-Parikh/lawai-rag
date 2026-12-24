"""From found chunks to evidence: whole sections, their legal status on the day asked about, and their successors.

Search finds small chunks because they match precisely; an answer needs the whole section, or it may miss a proviso
("small to big"). Every piece of evidence carries a ``status``:

- ``in_force``, ``partly_in_force``, ``not_in_force`` (never commenced), ``not_yet_in_force``, ``repealed``;
- ``undated``: inserted by an amendment whose date is not curated, so its status on the day asked about is unknown;
- ``struck_down``: declared void by the Supreme Court (``legal.acts.RULINGS``);
- ``consolidated_text``: an Act without dated versions (T1); ``notification`` (Gazette); ``judgment``; ``explanatory``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from bharat_law.core.config import RetrievalSettings
from bharat_law.ingest.citations import extract_cited_sections
from bharat_law.ingest.models import Parent
from bharat_law.ingest.parent_store import ParentStore
from bharat_law.legal.acts import ACTS, provision_status, ruling_on
from bharat_law.legal.crosswalk import CrosswalkRow, base_section
from bharat_law.retrieval.clauses import central_text, clause_span
from bharat_law.retrieval.filters import matches
from bharat_law.retrieval.law_places import CitedLaw, LawSignals, law_order
from bharat_law.retrieval.types import Candidate, Evidence, SearchFilters, provision_of

_ACT_ANCHOR = re.compile(r"act:([\w-]+):([as])(\d+[A-Z]*(?:\(\w+\))*)")
# How the official copies mark a section that is gone: "Heading.] Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31."
_SPENT = re.compile(r"^(?:[^\]]{0,300}\]\s*[.\u2013\u2014-]*\s*)?\[?((?:Rep\.|Repealed|Omitted)\s*,?\s*(?:by|ibid)\b.*)", re.DOTALL)
_SPENT_END = re.compile(r"(?<!\bs\.)(?<!\bss\.)\s+(?:STATE AMENDMENT|\d{1,2}\.\s+[A-Z\u201c]|\[[A-Z]).*", re.DOTALL)
_COURT_NOTE = re.compile(r"(?<!\S)(?:[^\s.;\u201d][^.;\u201d]{0,80})?\b(?:struck\s+down|unconstitutional|ultra\s+vires)\b[^;]{0,120}(?!\S)", re.IGNORECASE)
_AUTHORITY_RANK = {"gazette": 0, "india_code": 1}  # rule R1; anything else is ranked behind
_MAX_CASE_NOTES = 3
_NEW_CODES = ("BNS", "BNSS", "BSA")
CODE_OF_1898 = ("Decided before 1 April 1974: the sections of the Code of Criminal Procedure named in it are those of the Code of 1898. "
                 "The Code of 1973 numbers them differently.")


def cite(anchor: str) -> str:
    """'act:BNS:s103(1):prov1' -> 'BNS s. 103(1)'; other anchors are returned as they are."""
    match = _ACT_ANCHOR.match(anchor)
    if not match:
        return anchor
    act = match[1].replace("-", " ").upper() if "-" in match[1] else match[1]  # "ni-act-1881" -> "NI ACT 1881"
    return f"{act} {'art.' if match[2] == 'a' else 's.'} {match[3]}"


def _section(anchor: str) -> tuple[str, str]:
    """Act code and section label of an ``act:`` anchor; the label is "" outside the sections (schedules, preamble)."""
    match = _ACT_ANCHOR.match(anchor)
    return (match[1], match[3]) if match else (anchor.split(":")[1], "")


def never_in_force(item: Evidence, text: str) -> list[tuple[int, int]]:
    """Where in the text of a source the parts stand that were never brought into force (BNS s. 106(2))."""
    if item.status not in ("partly_in_force", "not_in_force"):
        return []
    code, section = _section(item.anchor)
    base = base_section(section)
    dead = ACTS[code].not_in_force if code in ACTS else ()
    spans = [span for label in dead if base_section(label) == base and (span := clause_span(text, label.removeprefix(base)))]
    return sorted(spans) or ([(0, len(text))] if item.status == "not_in_force" else [])


def spent(text: str) -> str | None:
    """What the copy says of a section that was repealed or omitted before the Act itself: "Rep. by the A. O. 1937."."""
    match = _SPENT.match(" ".join(text.split()))
    return _SPENT_END.sub("", match[1])[:200].strip() if match else None


def legal_status(payload: dict[str, Any], anchor: str, matched: Sequence[str], *, as_of: date | None,
                 today: date, text: str = "") -> tuple[str, list[str]]:
    tier = payload.get("tier")
    if payload.get("authority") == "judgment" or tier in ("t3", "t4"):
        return "judgment", []
    if not anchor.startswith("act:") and payload.get("authority") == "gazette":
        return "notification", []
    if tier == "t2" or not anchor.startswith("act:"):
        return "explanatory", []
    if ":sor:" in anchor:
        return "explanatory", ["Statement of Objects and Reasons of the Bill: not part of the law."]
    code, section = _section(anchor)
    gone = spent(text) if section else None
    if gone:
        gone = f"The official copy says: \u201c{gone}\u201d"
    if code not in ACTS:
        copied = f"Our copy was downloaded on {payload.get('text_as_of', 'an unknown date')}"
        if gone and as_of is None:
            return "repealed", [gone]
        if gone:
            return "consolidated_text", [gone, f"{copied}."]
        return "consolidated_text", [f"{copied}. Up to which day it is amended, and what was in force on another date, is not recorded here."]
    act, day = ACTS[code], as_of or today
    clauses = {provision_status(code, _section(a)[1], on=day) for a in matched}
    status = "not_in_force" if clauses == {"not_in_force"} else provision_status(code, section, on=day)
    ruling = ruling_on(code, section, on=day)
    ruled = [f"{'Struck down' if ruling.effect == 'struck_down' else 'Narrowed'} by the Supreme Court on "
             f"{ruling.decided_on} ({ruling.case}). {ruling.note}".strip()] if ruling else []
    if status == "in_force" and ruling and ruling.effect == "struck_down":
        return "struck_down", ruled
    if gone and status in ("in_force", "repealed"):  # long before the whole Act; the copy rarely gives the day
        if status == "repealed":
            return "repealed", [gone, *ruled]
        return "undated", [f"{gone} From which day is not recorded here: its status on {day} is unknown."]
    if status == "in_force" and payload.get("inserted_later"):
        return "undated", [f"Inserted into the {code} later, on a date not recorded here: its status on {day} is unknown."]
    notes: list[str] = []
    if status in ("partly_in_force", "not_in_force"):
        notes = [f"{code} s. {item} has not been brought into force." for item in act.not_in_force
                 if base_section(item) == base_section(section)]
    elif status == "repealed":
        notes = [f"Repealed on {act.repealed_on} by {act.repealed_by}."]
    elif status == "not_yet_in_force":
        notes = [f"The {code} came into force on {act.in_force_from}."]
    return status, [*notes, *ruled]


def _within(text: str, anchor: str) -> tuple[str, list[str]]:
    """The text of the sub-section an anchor names, and the clauses to look for in it; the whole text if it has no such part."""
    text = central_text(text.replace("\uf02a", " "))  # a footnote mark of the Constitution's copy
    labels = re.findall(r"\(\w+\)", anchor)
    span = clause_span(text, labels[0]) if labels and labels[0][1].isdigit() else None
    if span is None:
        return text, labels
    return text[span[0]:span[1]].partition(labels[0])[2], labels[1:]


def _omitted(text: str, anchor: str) -> bool:
    """ "(f)* * * * *": how the official copies print a clause that is gone."""
    text, labels = _within(text, anchor)
    return bool(labels) and re.search(rf"{re.escape(labels[-1])}\s*\*(?:\s*\*)+", text) is not None


def _wording_known(payload: dict[str, Any], anchor: str, as_of: date | None) -> bool:
    """A consolidated copy has the wording of its own date: amendments made after ``as_of`` are in it, unmarked."""
    published = str(payload.get("text_as_of", ""))
    return as_of is None or _section(anchor)[0] not in ACTS or not published or published <= as_of.isoformat()


class CrosswalkIndex:
    """The crosswalk rows by old and by new section."""

    def __init__(self, rows: Iterable[CrosswalkRow]) -> None:
        self._old: dict[tuple[str, str], list[CrosswalkRow]] = {}
        self._new: dict[tuple[str, str], list[CrosswalkRow]] = {}
        for row in rows:
            if row.from_code and row.from_section:
                self._old.setdefault((row.from_code, base_section(row.from_section)), []).append(row)
            if row.to_code and row.to_section:
                self._new.setdefault((row.to_code, base_section(row.to_section)), []).append(row)

    def _after(self, anchor: str) -> list[CrosswalkRow]:
        code, section = _section(anchor)
        return self._old.get((code, base_section(section)), []) if section else []

    def rows(self, anchor: str) -> list[CrosswalkRow]:
        """Rows that name this provision, on either side. For a clause: the rows for that clause, or else those for the whole
        section; a row for another clause says nothing about this one."""
        code, section = _section(anchor)
        if not section:
            return []
        asked = section.lower()
        old = [(r, r.from_section) for r in self._after(anchor)]
        new = [(r, r.to_section) for r in self._new.get((code, base_section(section)), [])]
        rows = [(r, "".join((label or "").split()).lower()) for r, label in (*old, *new)]
        if "(" not in asked:
            return [r for r, _ in rows]
        clause = [r for r, label in rows if "(" in label and (asked.startswith(label) or label.startswith(asked))]
        return clause or [r for r, label in rows if "(" not in label]

    def successors(self, anchor: str, *, certain: bool = False) -> list[str]:
        """Anchors of the whole sections that took over a repealed one; ``certain`` leaves out rows that only name a group."""
        return list(dict.fromkeys(f"act:{r.to_code}:s{base_section(r.to_section)}" for r in self._after(anchor)
                                  if r.to_code and r.to_section and not (certain and r.grouped)))

    def clauses(self, anchor: str, provision: str) -> list[str]:
        """The clauses of ``provision`` that took over ``anchor``, or were it before; none if the table names the whole section."""
        found = []
        for row in self.rows(anchor):
            for code, section in ((row.from_code, row.from_section), (row.to_code, row.to_section)):
                if section and not row.grouped and f"act:{code}:s{base_section(section)}" == provision != provision_of(anchor):
                    found.append(f"act:{code}:s{''.join(section.split())}")
        return [] if provision in found else list(dict.fromkeys(found))

    def replaced(self, old: str, new: str, chunks: Sequence[str]) -> bool:
        """Whether ``new`` took over ``old``. If only a clause of it did, one of the ``chunks`` found in it must be of that clause:
        BNS s. 3 replaced both IPC s. 6 (now s. 3(1)) and IPC s. 34 (now s. 3(5))."""
        for row in self._after(old):
            if row.grouped or not row.to_section or f"act:{row.to_code}:s{base_section(row.to_section)}" != new:
                continue
            clause = f"act:{row.to_code}:s{row.to_section}"
            if clause == new or not chunks or any(c.startswith(clause) or clause.startswith(c) for c in chunks):
                return True
        return False

    def notes(self, anchor: str) -> list[str]:
        code, section = _section(anchor)
        if not section:
            return []
        notes = []
        after, before = self._after(anchor), [r for r in self._new.get((code, base_section(section)), []) if r.from_code and r.from_section]
        notes += [text for text, _ in group_notes(anchor, [r for r in (*after, *before) if r.grouped])]
        for row in after:
            if row.grouped:
                continue
            if row.to_code and row.to_section:
                notes.append(f"Corresponds to {row.to_code} s. {row.to_section} ({_quality(row)}).")
            elif row.relation == "omitted":
                notes.append(f"The mapping table names no corresponding section in the new law ({_quality(row)}).")
        for row in before:
            if not row.grouped:
                notes.append(f"Corresponds to {row.from_code} s. {row.from_section} ({_quality(row)}).")
        return list(dict.fromkeys(notes))

    def case_note(self, anchor: str) -> str | None:
        """For a judgment on a section that has been replaced since."""
        rows = [r for r in self._after(anchor) if r.to_code and r.to_section]
        if not rows:
            return None
        now = ", ".join(dict.fromkeys(f"{r.to_code} s. {r.to_section} ({_quality(r)})" for r in rows if not r.grouped))
        if together := list(dict.fromkeys(str(r.to_section) for r in rows if r.grouped)):
            now += f"{', ' if now else ''}one of {rows[0].to_code} s. {', '.join(together)} (mapping not verified)"
        return f"Cites {cite(anchor)}, now {now}."


def group_notes(anchor: str, rows: Sequence[CrosswalkRow]) -> list[tuple[str, list[CrosswalkRow]]]:
    """For rows of the table that put several old and several new sections together: what they say, and the rows it is from."""
    code = _section(anchor)[0]
    others = list(dict.fromkeys(str(r.to_section if r.from_code == code else r.from_section) for r in rows))
    if not rows:
        return []
    other = rows[0].to_code if rows[0].from_code == code else rows[0].from_code
    checked = "" if all(r.verified for r in rows) else " The mapping has not been verified."
    text = f"The mapping table puts {cite(anchor)} in one group with {other} s. {', '.join(others)} and does not say which of them took its place.{checked}"
    return [(text, list(rows))]


def _quality(row: CrosswalkRow) -> str:
    return f"{row.relation}, {'verified' if row.verified else 'mapping not verified'}"


@dataclass
class _Group:
    """The candidates that belong to one section or passage."""

    best: Candidate
    members: list[Candidate] = field(default_factory=list)


def _groups(candidates: Sequence[Candidate], *, small_to_big: bool) -> list[_Group]:
    groups: dict[str, _Group] = {}
    for candidate in candidates:  # best first
        place = (provision_of(candidate.anchor) or candidate.parent_id) if small_to_big else candidate.chunk_id
        groups.setdefault(place, _Group(candidate)).members.append(candidate)
    return list(groups.values())


class _Builder:
    def __init__(self, store: ParentStore, crosswalk: CrosswalkIndex, filters: SearchFilters, *, cited: Sequence[str],
                 today: date) -> None:
        self._store, self._crosswalk, self._filters = store, crosswalk, filters
        self._cited, self._today = cited, today
        self.absent: dict[str, str] = {}  # why a named section, or a clause of it, is not shown

    def _choose(self, parents: Sequence[Parent]) -> tuple[Parent, dict[str, Any], tuple[str, ...]] | None:
        """The most authoritative copy that passes the user's filters, its payload, and the other copies' documents."""
        allowed = [(p, payload) for p in parents if matches(payload := self._store.parent_payload(p), self._filters)]
        if not allowed:
            return None
        allowed.sort(key=lambda item: _AUTHORITY_RANK.get(str(item[1].get("authority")), len(_AUTHORITY_RANK)))
        parent, payload = allowed[0]
        return parent, payload, tuple(dict.fromkeys(p.doc_id for p, _ in allowed if p.doc_id != parent.doc_id))

    def _notes(self, anchor: str, payload: dict[str, Any], status: str, text: str) -> list[str]:
        if status == "judgment":
            decided = payload.get("decision_date")
            old = decided and date.fromisoformat(decided) < ACTS["CrPC"].in_force_from and any(
                a.startswith("act:CrPC:") for a in extract_cited_sections(text))
            cited = [a for a in payload.get("cited_sections", []) if isinstance(a, str)]
            asked = {provision_of(a) for a in self._cited}
            ordered = sorted(cited, key=lambda a: provision_of(a) not in asked)
            notes = list(dict.fromkeys(n for a in ordered if (n := self._crosswalk.case_note(a))))[:_MAX_CASE_NOTES]
            return [CODE_OF_1898, *notes] if old else notes
        return self._crosswalk.notes(anchor) if anchor.startswith("act:") else []

    def _evidence(self, parent: Parent, payload: dict[str, Any], **values: Any) -> Evidence:
        clauses = values.pop("clauses", values.get("matched", ()))
        status, notes = legal_status(payload, parent.anchor, clauses, as_of=self._filters.as_of, today=self._today, text=parent.text)
        wording_known = _wording_known(payload, parent.anchor, self._filters.as_of)
        if not wording_known:
            notes.append(f"This is the wording of {payload['text_as_of']}. The wording on {self._filters.as_of} is not "
                         "established: later amendments are not marked.")
        court = _COURT_NOTE.search(" ".join(parent.text.split())) if status == "consolidated_text" else None
        if court:
            notes.append(f"A note in the copy says: \u201c{court[0].strip()}\u201d. It may be about this very text.")
        if provision := provision_of(parent.anchor):
            values["clauses"] = tuple(c.text for c in self._store.chunks_of(parent))
            values.setdefault("section", parent.text)
            if central_text(parent.text) != parent.text:
                notes.append(f"This copy of {cite(provision)} also prints what some States changed for themselves: that applies only in that State.")
        return Evidence(anchor=parent.anchor, title=parent.title, text=parent.text, doc_id=parent.doc_id,
                        authority=str(payload.get("authority", "")), status=status, tokens=parent.token_count, wording_known=wording_known, court_note=court is not None,
                        notes=(*notes, *self._notes(parent.anchor, payload, status, parent.text)), **values)

    def section(self, group: _Group) -> Evidence | None:
        """The whole parent of the found chunks; None if the store no longer has it."""
        parents = self._store.get_parents([group.best.parent_id])
        if not parents:
            return None
        if provision_of(parents[0].anchor):
            parents = self._store.parents_by_anchor([parents[0].anchor]).get(parents[0].anchor, parents)
        chosen = self._choose(parents)
        if chosen is None:
            return None
        parent, payload, also_in = chosen
        matched = tuple(dict.fromkeys(c.anchor for c in group.members))
        return self._evidence(parent, payload, score=group.best.score, also_in=also_in, matched=matched,
                              **self._passages(parent, matched, others=False))

    def unfound(self, provision: str, law: CitedLaw | None) -> Evidence | None:
        """A section that other signals than a match put forward; None if we do not have it or the filters exclude it."""
        chosen = self._choose(self._store.parents_by_anchor([provision]).get(provision, []))
        if chosen is None:
            return None
        parent, payload, also_in = chosen
        return self._evidence(parent, payload, score=None, also_in=also_in,
                              **self._passages(parent, law.clauses if law else (), others=True))

    def named(self, provision: str, group: _Group | None) -> Evidence | None:
        """A section the question names, whether or not a search found it. If the user's filters exclude it, ``absent``
        gets the reason; if we do not have it at all, ``absent`` stays empty."""
        parents = self._store.parents_by_anchor([provision]).get(provision, [])
        if not parents:
            return None
        chosen = self._choose(parents)
        if chosen is None:
            self.absent[provision] = self._why_excluded(provision, parents)
            return None
        parent, payload, also_in = chosen
        asked = self._asked(provision)
        for anchor in [a for a in asked if not self._has_clause(parent, a)]:
            asked.remove(anchor)
            clause = cite(anchor).removeprefix(cite(provision))
            self.absent[anchor] = f"{cite(provision)}: clause {clause} is omitted in the copy." if _omitted(parent.text, anchor) else \
                f"{cite(provision)} has no clause {clause}{' in the central text' if central_text(parent.text) != parent.text else ''}."
        matched = tuple(dict.fromkeys([*asked, *(c.anchor for c in group.members)] if group else asked))
        about = tuple(asked) or tuple(dict.fromkeys(c for a in self._cited for c in self._crosswalk.clauses(a, provision)))
        # the status is that of the clauses asked about, not of those a search happened to find
        return self._evidence(parent, payload, score=group.best.score if group else None, also_in=also_in,
                              matched=matched, clauses=asked, about=about, **self._passages(parent, matched, others=True, about=about))

    def _asked(self, provision: str) -> list[str]:
        """The clauses of a section that the question names."""
        return [a for a in self._cited if provision_of(a) == provision and a != provision]

    def _has_clause(self, parent: Parent, anchor: str) -> bool:
        """Short sections are one chunk, so a clause without a chunk of its own may still be in the text."""
        if _omitted(parent.text, anchor):
            return False
        central = " ".join(central_text(parent.text).split())
        if any(c.anchor.startswith(anchor) and " ".join(c.text.split()) in central for c in self._store.chunks_of(parent)):
            return True
        text, labels = _within(parent.text, anchor)
        at, above = 0, anchor.count("(") - len(labels)
        for n, label in enumerate(labels):  # in their order: "(2)(a)" is not "(a) ... (2)"
            nested = n + above > 0
            found = re.compile(rf"(?<!clause )(?<!clauses )(?<!section )(?<!sections ){re.escape(label)}").search(text, at)
            if not found or nested and label[1].isdigit():  # a sub-section has no sub-sections, only clauses
                return False
            at = found.end()
        return True

    def _why_excluded(self, provision: str, parents: Sequence[Parent]) -> str:
        code, section = _section(provision)
        undated = self._filters.model_copy(update={"as_of": None})
        if code in ACTS and any(matches(self._store.parent_payload(p), undated) for p in parents):
            act, status = ACTS[code], provision_status(code, section, on=self._filters.as_of or self._today)
            if status == "repealed":
                return f"{cite(provision)} was repealed on {act.repealed_on} by {act.repealed_by}."
            if status == "not_yet_in_force":
                return f"{cite(provision)} was not in force before {act.in_force_from}."
        return f"{cite(provision)} is excluded by the search filters."

    def _passages(self, parent: Parent, anchors: Sequence[str], *, others: bool, about: Sequence[str] = ()) -> dict[str, tuple[str, ...]]:
        """Texts and anchors of the parent's chunks: those with the clauses it is ``about``, those at ``anchors``, in that order; then, if
        asked for, the others, those with what a State changed last."""
        chunks = self._store.chunks_of(parent)
        whole = " ".join(parent.text.split())
        at = {c.chunk_id: whole.find(" ".join(c.text.split())) for c in chunks} if about or others else {}
        meant = [span for a in about if (span := clause_span(whole, a.removeprefix(parent.anchor)))]
        wanted = [c for begin, end in meant for c in chunks if begin - len(c.text) < at[c.chunk_id] < end and at[c.chunk_id] >= 0]
        wanted += [c for a in (*about, *anchors) for c in chunks if c.anchor == a or c.anchor.startswith((f"{a}(", f"{a}:"))]
        central = len(central_text(whole)) if others else 0
        rest = sorted(chunks, key=lambda c: at[c.chunk_id] >= central) if others else []
        found = {c.text: c.anchor for c in reversed((*wanted, *rest))}
        ordered = tuple(dict.fromkeys(c.text for c in (*wanted, *rest)))
        return {"passages": ordered, "places": tuple(found[text] for text in ordered)}

    def chunk(self, candidate: Candidate) -> Evidence | None:
        """The found chunk alone (``small_to_big`` off)."""
        chunk = self._store.get_chunks([candidate.chunk_id]).get(candidate.chunk_id)
        if chunk is None:
            return None
        alone = Parent(chunk.parent_id, chunk.doc_id, chunk.anchor, chunk.header, chunk.text, chunk.token_count)
        whole = self._store.get_parents([chunk.parent_id])
        return self._evidence(alone, candidate.payload, score=candidate.score, matched=(chunk.anchor,), section=whole[0].text if whole else chunk.text,
                              passages=(chunk.text,), places=(chunk.anchor,))

    def successors(self, anchor: str, known: set[str], groups: Mapping[str, _Group]) -> list[Evidence]:
        """The sections that replaced a repealed one, as far as the filters allow. If the search found one of them itself (``groups``),
        the clauses it found come first, so that shortening the section does not lose them."""
        wanted = sorted((a for a in self._crosswalk.successors(anchor) if a not in known), key=lambda a: a not in groups)
        found = self._store.parents_by_anchor(wanted)
        chosen = [c for a in wanted if a in found and (c := self._choose(found[a]))]
        result = []
        for parent, payload, also_in in chosen:
            group = groups.get(parent.anchor)
            matched = tuple(dict.fromkeys(c.anchor for c in group.members)) if group else ()
            about = tuple(dict.fromkeys(c for a in self._asked(anchor) or [anchor] for c in self._crosswalk.clauses(a, parent.anchor)))
            result.append(self._evidence(parent, payload, score=group.best.score if group else None, also_in=also_in, relation="successor",
                                         successor_of=anchor, matched=matched, clauses=(), about=about,
                                         **self._passages(parent, matched, others=True, about=about)))
        return result


def _select(groups: Sequence[_Group], *, places: int, per_document: int, statutes: int) -> list[_Group]:
    """The best groups, not too many from one judgment or report. The ``statutes`` best sections of Acts keep their places:
    judgments outnumber them by far, and explanations alone are not the law (rule R1)."""
    owed = min(sum(_is_act(g) for g in groups), statutes, places)
    chosen: list[_Group] = []
    taken: dict[str, int] = {}
    for group in groups:
        if len(chosen) >= places:
            break
        if _is_act(group):
            owed = max(0, owed - 1)
        else:
            doc_id = group.best.doc_id
            if len(chosen) + owed >= places or taken.get(doc_id, 0) == per_document:
                continue
            taken[doc_id] = taken.get(doc_id, 0) + 1
        chosen.append(group)
    return chosen


def _is_act(group: _Group) -> bool:
    return provision_of(group.best.anchor) is not None


@dataclass(frozen=True)
class Collected:
    evidence: list[Evidence]
    absent: dict[str, str]  # anchor of a section or clause the question names -> why it is not shown


def document_evidence(doc_id: str, store: ParentStore, crosswalk: CrosswalkIndex, *, today: date) -> list[Evidence]:
    """The pages of a short document, such as a notification; empty if we do not have it."""
    builder = _Builder(store, crosswalk, SearchFilters(), cited=(), today=today)
    parents = store.get_parents(list(dict.fromkeys(c.parent_id for c in store.chunks_for(doc_id))))
    return [builder._evidence(p, store.parent_payload(p), score=None) for p in parents]


def build_evidence(candidates: Sequence[Candidate], store: ParentStore, crosswalk: CrosswalkIndex,
                   filters: SearchFilters, settings: RetrievalSettings, *, cited: Sequence[str], today: date,
                   min_score: float, small_to_big: bool = True, expand: bool = True, exact: bool = True,
                   statute_places: int = 1, law: LawSignals | None = None, law_first: bool = True) -> Collected:
    """At most ``max_evidence`` matches: first the sections the question names, then sections of Acts, then the rest by score.
    The successor of a repealed section stands right after it and takes nobody's place.

    ``statute_places`` are kept for sections of Acts (``retrieval/law_places.py`` says which), unless the question names a section
    that is shown anyway. Other matches below ``min_score`` are left out when something better exists: weak context distracts
    more than it helps. ``law_first=False`` puts judgments before the law, for questions about judgments.
    """
    builder, law = _Builder(store, crosswalk, filters, cited=cited, today=today), law or LawSignals()
    groups = _groups(candidates, small_to_big=small_to_big)
    known: set[str] = set()
    expansions = settings.max_expansions if expand else 0

    def with_successors(item: Evidence | None, provision: str, *, gone: bool) -> list[Evidence]:
        nonlocal expansions
        room = max(1, expansions) if expand and settings.max_expansions else 0  # every repealed section brings one, whatever came before
        extra = builder.successors(provision, known, by_provision)[:room] if gone else []
        known.update(e.anchor for e in extra)
        expansions -= len(extra)
        return [*([item] if item else []), *extra]

    by_provision = {p: g for g in reversed(groups) if (p := provision_of(g.best.anchor))}
    provisions = list(dict.fromkeys(p for a in cited if (p := provision_of(a)))) if exact else []
    for provision in provisions[settings.max_evidence:]:
        builder.absent[provision] = f"{cite(provision)} was left out: at most {settings.max_evidence} sections at a time."
    provisions = provisions[:settings.max_evidence]
    named = {p: builder.named(p, by_provision.get(p)) for p in provisions}
    known.update(p for p, item in named.items() if item)
    free = settings.max_evidence - len(known)
    result: list[Evidence] = []
    for provision, item in named.items():
        gone = item.status == "repealed" if item else "was repealed" in builder.absent.get(provision, "")
        result += with_successors(item, provision, gone=gone)

    rest = [g for g in groups if provision_of(g.best.anchor) not in known]
    strong = [g for g in rest if g.best.score >= min_score]
    pool = strong if strong or result else rest
    places = 0 if any(provision_of(e.anchor) for e in result) else min(statute_places, free)
    acts: list[Evidence] = []
    if places and small_to_big:
        scores = {p: g.best.score for g in rest if (p := provision_of(g.best.anchor))}
        shown: dict[str, tuple[str, ...]] = {}
        for provision in law_order(scores, law, strong=min_score if strong else 0.0, cited_min=settings.cited_min,
                                   agreement=settings.law_agreement, k=settings.rrf_k):
            if len(shown) == places:
                break
            group = by_provision.get(provision)
            matched = tuple(c.anchor for c in group.members) if group else ()
            if provision in known or _same_rule(provision, matched, shown, crosswalk):
                continue
            match = builder.section(group) if group else builder.unfound(provision, law.cited.get(provision))
            if match is None:
                continue
            known.add(provision)
            shown[provision] = matched
            acts += with_successors(_explained(match, law.cited.get(provision), min_score), provision, gone=match.status == "repealed")
        pool = [g for g in pool if (p := provision_of(g.best.anchor)) is None
                or p not in known and not _same_rule(p, tuple(c.anchor for c in g.members), shown, crosswalk)]
        free -= len(shown)

    others: list[Evidence] = []
    for group in _select(pool, places=free, per_document=settings.max_per_document, statutes=0 if small_to_big else places):
        provision = provision_of(group.best.anchor) or group.best.anchor
        if provision in known:  # it came in as a successor meanwhile
            continue
        match = builder.section(group) if small_to_big else builder.chunk(group.best)
        if match is not None:
            known.add(provision)
            others += with_successors(match, provision, gone=match.status == "repealed")
    if law_first:
        others.sort(key=lambda e: provision_of(e.anchor) is None)  # stable: otherwise by score
    return Collected([*result, *acts, *others] if law_first else [*result, *others, *acts], builder.absent)


def _same_rule(provision: str, matched: Sequence[str], shown: Mapping[str, Sequence[str]], crosswalk: CrosswalkIndex) -> bool:
    """Whether one of the shown sections is this one under its old or its new number: both would say the same twice."""
    return any(crosswalk.replaced(provision, other, chunks) or crosswalk.replaced(other, provision, matched)
               for other, chunks in shown.items())


def _explained(item: Evidence, law: CitedLaw | None, min_score: float) -> Evidence:
    """Says why a section is shown, if not for its score."""
    if law is None:
        if item.score is None or item.score >= min_score:
            return item
        return replace(item, notes=(*item.notes, "The searches put this section forward; its relevance to the question was rated low."))
    verb, old = "names" if law.documents == 1 else "name", " or the one it replaced" if item.status == "in_force" and _section(item.anchor)[0] in _NEW_CODES else ""
    return replace(item, cited_by=law.documents,
                   notes=(*item.notes, f"{law.documents} of the documents found for this question {verb} this section{old}."))
