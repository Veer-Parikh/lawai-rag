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
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from bharat_law.core.config import RetrievalSettings
from bharat_law.ingest.chunking.statute import subsection_starts
from bharat_law.ingest.models import Parent
from bharat_law.ingest.parent_store import ParentStore
from bharat_law.legal.acts import ACTS, provision_status, ruling_on
from bharat_law.legal.crosswalk import CrosswalkRow, base_section
from bharat_law.retrieval.filters import matches
from bharat_law.retrieval.types import Candidate, Evidence, SearchFilters, provision_of

_ACT_ANCHOR = re.compile(r"act:([\w-]+):([as])(\d+[A-Z]*(?:\(\w+\))*)")
# How the official copies mark a section that is gone: "Heading.] Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31."
_SPENT = re.compile(r"^(?:[^\]]{0,300}\]\s*[.\u2013\u2014-]*\s*)?\[?((?:Rep\.|Repealed|Omitted)\s*,?\s*(?:by|ibid)\b.*)", re.DOTALL)
_SPENT_END = re.compile(r"(?<!\bs\.)(?<!\bss\.)\s+(?:STATE AMENDMENT|\d{1,2}\.\s+[A-Z\u201c]|\[[A-Z]).*", re.DOTALL)
_COURT_NOTE = re.compile(r"(?<!\S)(?:[^\s.;\u201d][^.;\u201d]{0,80})?\b(?:struck\s+down|unconstitutional|ultra\s+vires)\b[^;]{0,120}(?!\S)", re.IGNORECASE)
_AUTHORITY_RANK = {"gazette": 0, "india_code": 1}  # rule R1; anything else is ranked behind
_MAX_CASE_NOTES = 3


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
    text = text.replace("\uf02a", " ")  # a footnote mark of the Constitution's copy
    labels = re.findall(r"\(\w+\)", anchor)
    starts = subsection_starts(text)
    ends = [*(begin for begin, _ in starts[1:]), len(text)]
    for (begin, label), end in zip(starts, ends, strict=False):
        if labels and label == labels[0]:
            return text[begin + len(label):end], labels[1:]
    return text, labels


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

    def successors(self, anchor: str) -> list[str]:
        """Anchors of the whole sections that took over a repealed one."""
        return list(dict.fromkeys(f"act:{r.to_code}:s{base_section(r.to_section)}" for r in self._after(anchor)
                                  if r.to_code and r.to_section))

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

    def _notes(self, anchor: str, payload: dict[str, Any], status: str) -> list[str]:
        if status == "judgment":
            cited = [a for a in payload.get("cited_sections", []) if isinstance(a, str)]
            asked = {provision_of(a) for a in self._cited}
            ordered = sorted(cited, key=lambda a: provision_of(a) not in asked)
            return list(dict.fromkeys(n for a in ordered if (n := self._crosswalk.case_note(a))))[:_MAX_CASE_NOTES]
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
        if parent.anchor.startswith("act:"):
            values["clauses"] = tuple(c.text for c in self._store.chunks_of(parent))
        return Evidence(anchor=parent.anchor, title=parent.title, text=parent.text, doc_id=parent.doc_id,
                        authority=str(payload.get("authority", "")), status=status, tokens=parent.token_count, wording_known=wording_known, court_note=court is not None,
                        notes=(*notes, *self._notes(parent.anchor, payload, status)), **values)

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
                              passages=self._passages(parent, matched, others=False))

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
        asked = [a for a in self._cited if provision_of(a) == provision and a != provision]
        for anchor in [a for a in asked if not self._has_clause(parent, a)]:
            asked.remove(anchor)
            clause = cite(anchor).removeprefix(cite(provision))
            self.absent[anchor] = f"{cite(provision)}: clause {clause} is omitted in the copy." if _omitted(parent.text, anchor) else \
                f"{cite(provision)} has no clause {clause}."
        matched = tuple(dict.fromkeys([*asked, *(c.anchor for c in group.members)] if group else asked))
        # the status is that of the clauses asked about, not of those a search happened to find
        return self._evidence(parent, payload, score=group.best.score if group else None, also_in=also_in,
                              matched=matched, clauses=asked, passages=self._passages(parent, matched, others=True))

    def _has_clause(self, parent: Parent, anchor: str) -> bool:
        """Short sections are one chunk, so a clause without a chunk of its own may still be in the text."""
        if _omitted(parent.text, anchor):
            return False
        if any(c.anchor.startswith(anchor) for c in self._store.chunks_of(parent)):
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

    def _passages(self, parent: Parent, anchors: Sequence[str], *, others: bool) -> tuple[str, ...]:
        """Texts of the parent's chunks at ``anchors``, in that order; then, if asked for, the other chunks."""
        chunks = self._store.chunks_of(parent)
        wanted = [c.text for a in anchors for c in chunks if c.anchor == a or c.anchor.startswith((f"{a}(", f"{a}:"))]
        return tuple(dict.fromkeys([*wanted, *(c.text for c in chunks if others)]))

    def chunk(self, candidate: Candidate) -> Evidence | None:
        """The found chunk alone (``small_to_big`` off)."""
        chunk = self._store.get_chunks([candidate.chunk_id]).get(candidate.chunk_id)
        if chunk is None:
            return None
        alone = Parent(chunk.parent_id, chunk.doc_id, chunk.anchor, chunk.header, chunk.text, chunk.token_count)
        return self._evidence(alone, candidate.payload, score=candidate.score, matched=(chunk.anchor,),
                              passages=(chunk.text,))

    def successors(self, anchor: str, known: set[str]) -> list[Evidence]:
        """The sections that replaced a repealed one, as far as the filters allow."""
        wanted = [a for a in self._crosswalk.successors(anchor) if a not in known]
        found = self._store.parents_by_anchor(wanted)
        chosen = [c for a in wanted if a in found and (c := self._choose(found[a]))]
        return [self._evidence(parent, payload, score=None, also_in=also_in, relation="successor", successor_of=anchor,
                               passages=self._passages(parent, (), others=True))
                for parent, payload, also_in in chosen]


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
                   statute_places: int = 1) -> Collected:
    """At most ``max_evidence`` items. Sections the question names get their places first, then the successors of repealed
    ones, then the best matches with theirs. A successor stands right after the section it replaced.

    ``statute_places`` of them are kept for sections of Acts, unless the question names a section that is shown anyway.
    Matches below ``min_score`` are left out when something better exists: weak context distracts more than it helps.
    """
    builder = _Builder(store, crosswalk, filters, cited=cited, today=today)
    groups = _groups(candidates, small_to_big=small_to_big)
    known: set[str] = set()
    result: list[Evidence] = []
    free, expansions = settings.max_evidence, settings.max_expansions if expand else 0

    provisions = list(dict.fromkeys(p for a in cited if (p := provision_of(a)))) if exact else []
    for provision in provisions[settings.max_evidence:]:
        builder.absent[provision] = f"{cite(provision)} was left out: at most {settings.max_evidence} sections at a time."
    provisions = provisions[:settings.max_evidence]
    by_provision = {provision_of(g.best.anchor): g for g in reversed(groups)}
    named = {p: builder.named(p, by_provision.get(p)) for p in provisions}
    known.update(p for p, item in named.items() if item)
    free -= len(known)
    for provision, item in named.items():
        if item is not None:
            result.append(item)
        gone = item.status == "repealed" if item else "was repealed" in builder.absent.get(provision, "")
        for extra in builder.successors(provision, known)[:min(expansions, free)] if gone else ():
            result.append(extra)
            known.add(extra.anchor)
            free, expansions = free - 1, expansions - 1

    rest = [g for g in groups if provision_of(g.best.anchor) not in known]
    strong = [g for g in rest if g.best.score >= min_score]
    has_law = any(provision_of(e.anchor) for e in result)
    found: list[Evidence] = []
    for group in _select(strong if strong or result else rest, places=free, per_document=settings.max_per_document,
                         statutes=0 if has_law else statute_places):
        match = builder.section(group) if small_to_big else builder.chunk(group.best)
        if match is not None:
            found.append(match)
    known.update(provision_of(e.anchor) or e.anchor for e in found)
    ordered: list[Evidence] = []
    for match in found:
        ordered.append(match)
        for extra in builder.successors(match.anchor, known)[:expansions] if match.status == "repealed" else ():
            ordered.append(extra)
            known.add(extra.anchor)
            expansions -= 1
    return Collected([*result, *ordered[:free]], builder.absent)
