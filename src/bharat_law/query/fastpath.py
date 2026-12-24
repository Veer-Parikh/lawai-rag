"""Lookups, mappings, dates and comparisons answered from our own records: no search, no model, no LLM.

Everything said comes from a template, the curated facts in ``legal.acts``, the crosswalk or the provision's text, and names
its source. ``fast_answer`` returns None whenever it is not sure that this is the whole answer; the search then decides. So
every part of the question has to be accounted for: each word, each number, each Act.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

from bharat_law.core.config import RetrievalSettings
from bharat_law.ingest.parent_store import ParentStore
from bharat_law.legal.acts import ACTS, Act, provision_status, ruling_on
from bharat_law.legal.crosswalk import CrosswalkRow
from bharat_law.query.dates import spell
from bharat_law.query.textdiff import diff
from bharat_law.query.types import QueryPlan
from bharat_law.retrieval.clauses import central_text, clause_span
from bharat_law.retrieval.evidence import (
    CrosswalkIndex,
    build_evidence,
    cite,
    document_evidence,
    group_notes,
    spent,
)
from bharat_law.retrieval.gate import UNVERIFIED_MAPPING, assess, doubt
from bharat_law.retrieval.rerank import RerankerSpec
from bharat_law.retrieval.types import (
    Answer,
    DiffPart,
    Evidence,
    Gate,
    SearchFilters,
    Statement,
    provision_of,
)

FAST_INTENTS = ("exact_lookup", "temporal_status", "crosswalk", "compare")
_NO_ROW = "Whether the two sections correspond is not established: the mapping table has no row for them."
_RULINGS = "The list of court rulings kept here is not complete: it has none on {}."
_BEFORE = "What applied before the {} is not covered here: an earlier law may have."
_ONE_STATE = "The mapping table has no row for {}: it may be a section that one State added for itself."
_STEM = 5


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


# Words that belong to the kind of question, not to its topic. A topic must occur in the sections shown.
_ASKED: dict[str, frozenset[str]] = {
    "exact_lookup": frozenset(),
    "temporal_status": _words("come came comes coming into force enforced enforcement commence commenced commencement start started starts begin began "
                                 "date day notified notification repealed repeal struck down strike abolished scrapped deleted omitted officially "
                                 "take took since exactly replaced"),
    "crosswalk": _words("replace replaced replaces replacing replacement correspond corresponds corresponding equivalent equivalents counterpart "
                           "counterparts successor predecessor renumbered map mapped mapping became become earlier previous previously former formerly "
                           "known instead"),
    "compare": _words("difference differences different differentiate differ differs compare compared comparison comparing distinguish distinguished "
                         "distinction versus change changed changes modified modify same similar identical between main key"),
}
_STATUS = _ASKED["temporal_status"] | _words("valid validity effect effective apply applies applicable still exist exists")
_CONTENT = re.compile(r"\b(?:what(?:'s| is| are| was| does| do| did)|punish\w*|penalt\w+|expl\w+|describ\w+|defin\w+|mean\w*|says?|tell|provid\w+|requir\w+|deals?|covers?|"
                      r"contains?|summar\w+|details?|about)\b", re.IGNORECASE)
_FOOTNOTES = re.compile(r"\b(?:Ins|Subs|Rep|Added|Omitted)\.? by\b|\bw\.e\.f\.|\bibid\b", re.IGNORECASE)
_ISO = re.compile(r"\b\d{4}-\d\d-\d\d\b")


@dataclass(frozen=True)
class Fast:
    answer: Answer
    evidence: list[Evidence]
    gate: Gate
    proofs: dict[str, Evidence] = field(default_factory=dict)  # by source: what a statement rests on and the evidence does not show


def fast_answer(plan: QueryPlan, store: ParentStore, crosswalk: CrosswalkIndex, settings: RetrievalSettings, *,
                spec: RerankerSpec, today: date) -> Fast | None:
    if plan.intent not in FAST_INTENTS or plan.unknown_act:
        return None
    if plan.filters != SearchFilters(as_of=plan.filters.as_of):  # the user narrowed the search
        return None
    if plan.entities.unsure or plan.entities.either or plan.entities.numbers:  # something with a digit was not understood
        return None
    dates = plan.entities.dates
    if plan.intent in ("crosswalk", "compare") and (plan.filters.as_of or dates.phrases or dates.problem):
        return None  # the mapping table and the comparison know one day only: 1 July 2024
    path = _FastPath(plan, store, crosswalk, settings, spec, today)
    if not plan.cited:
        return path.acts() if plan.intent == "temporal_status" else None
    fast = path.mapping() if plan.intent == "crosswalk" else path.comparison() if plan.intent == "compare" else path.sections()
    spoken_of = {a.split(":")[1] for a in (*plan.cited, *(e.anchor for e in fast.evidence)) if a.startswith("act:")} if fast else set()
    if not set(plan.entities.acts) <= spoken_of:
        return None  # "section 34 of IPC and CrPC", "IPC 302 equivalent in POCSO": an Act the answer does not speak of
    return fast


def asks_for_more(plan: QueryPlan, answer: Answer) -> bool:
    """Whether the question wants to know what the sections say ("section 302 IPC punishment"). Our records know their status, what took their place and which
    words changed; the rest has to be read in the text, which is in the evidence."""
    if plan.intent == "compare":
        return not answer.diff
    if plan.intent not in ("exact_lookup", "temporal_status") or set(re.findall(r"[a-z]+", plan.text.lower())) & _STATUS:
        return False
    return bool(plan.entities.words) or _CONTENT.search(plan.text) is not None


class _FastPath:
    def __init__(self, plan: QueryPlan, store: ParentStore, crosswalk: CrosswalkIndex, settings: RetrievalSettings,
                 spec: RerankerSpec, today: date) -> None:
        self._plan, self._store, self._crosswalk, self._settings = plan, store, crosswalk, settings
        self._spec, self._today = spec, today

    # -- the four kinds ----------------------------------------------------------------------------------------------------------

    def sections(self) -> Fast | None:
        """What a section says, and its status today or on the day asked about."""
        plan, as_of = self._plan, self._plan.filters.as_of
        evidence, absent, gate = self._look_up(plan.cited, plan.filters, expand=True)
        shown = {provision_of(e.anchor): e for e in evidence if e.relation is None}
        statements: list[Statement] = []
        mapped: list[CrosswalkRow] = []
        for anchor in plan.cited:
            provision = provision_of(anchor) or anchor
            if anchor != provision and anchor in absent:  # "BNS s. 103 has no clause (7)"
                return None
            if provision in shown:
                statements += self._status(anchor, shown[provision], as_of)
            elif as_of is not None and _dated(absent.get(provision, "")):
                proof = _proof(act := _act(anchor), repealed="repealed" in absent[provision])
                statements.append(Statement(_spell_dates(absent[provision]), (proof,)))
                if act and provision_status(act.code, anchor.rsplit(":s", 1)[-1], on=self._today) == "not_in_force":
                    statements.append(Statement(f"{cite(anchor)} has not been brought into force since.", (proof,)))
            else:
                return None
            if provision in {e.successor_of for e in evidence} or provision in shown and shown[provision].status == "repealed":
                known = self._crosswalk.rows(anchor)
                rows = [r for r in known if r.from_section and r.to_section]
                if not known and provision[-1].isalpha() and not spent(shown[provision].text if provision in shown else ""):
                    gate = doubt(gate, [_ONE_STATE.format(cite(provision))])
                statements += self._mapping_lines(rows, anchor)
                mapped += rows
        if not self._words_occur(evidence):
            return None
        apart = self._no_row()
        if {"struck", "strike"} & set(plan.entities.words):
            gate = doubt(gate, [_RULINGS.format(cite(a)) for a in plan.cited if not _ruled(a, self._today)])
        return self._result([*statements, *apart], evidence, doubt(_doubt_mapping(gate, mapped), [_NO_ROW] if apart else []))

    def acts(self) -> Fast | None:
        """When whole Acts came into force or were repealed."""
        codes = self._plan.entities.acts
        if not codes or any(code not in ACTS for code in codes) or not set(self._plan.entities.words) <= _ASKED["temporal_status"]:
            return None  # "is adultery still an offence under the BNS?" is not about the BNS as a whole
        statements: list[Statement] = []
        evidence: list[Evidence] = []
        reasons: list[str] = []
        for act in (ACTS[code] for code in codes):
            proof = _proof(act, repealed=act.repealed_on is not None)
            if act.repealed_on is None:
                pages = document_evidence(act.commencement.document_id, self._store, self._crosswalk, today=self._today) \
                    if act.commencement and act.commencement.document_id else []
                if not pages:
                    reasons.append(f"The notification that brought the {act.code} into force is not in the collection.")
                    pages = self._look_up([f"act:{act.code}:s1"], SearchFilters(), expand=False)[0]
                but = ", ".join([*(f"{act.code} s. {item}" for item in act.not_in_force), *filter(None, [act.commencement_exception])])
                text = f"The {act.code} came into force on {spell(act.in_force_from)}" + (
                    f", except {but}, which has not been brought into force." if but else ".")
            else:
                pages = self._look_up([_repeal_anchor(act)], SearchFilters(), expand=False)[0]
                text = (f"The {act.code} came into force on {spell(act.in_force_from)} and was repealed on {spell(act.repealed_on)} by "
                        f"{act.repealed_by}. The repeal has savings for things done before it.")
            if not pages:
                return None
            evidence += pages
            statements.append(Statement(text, tuple(dict.fromkeys((_proof(act, repealed=False), proof, *(p.anchor for p in pages))))))
            if day := self._plan.filters.as_of:
                if day < act.in_force_from and act.predecessor is None:
                    reasons.append(_BEFORE.format(act.code))
                statements.append(Statement(f"On {spell(day)} the {act.code} was {'' if _in_force(act, day) else 'not '}in force. Territories "
                                            "and matters it did not extend to are not covered here.", (proof,)))
        return self._result(statements, evidence, Gate("MEDIUM" if reasons else "HIGH", tuple(reasons), None))

    def mapping(self) -> Fast | None:
        """Which section of the new law corresponds to one of the old law, or the other way round."""
        statements: list[Statement] = []
        anchors: dict[str, None] = {}
        rows: list[CrosswalkRow] = []
        for anchor in self._plan.cited:
            found = self._crosswalk.rows(anchor)
            if not any(row.from_section and row.to_section for row in found):
                return None  # the table says "new" or "deleted", but it is a training document: BNS 152 is "new" there, not a form of IPC 124A
            found = [row for row in found if row.from_section and row.to_section]
            rows += found
            statements += self._mapping_lines(found, anchor)
            anchors[anchor] = None
            anchors.update((other, None) for row in found if (other := _other_side(row, anchor)))
        evidence, _, gate = self._look_up(list(anchors), SearchFilters(), expand=False)
        if not {provision_of(a) for a in self._plan.cited} <= {provision_of(e.anchor) for e in evidence} or not self._words_occur(evidence):
            return None
        apart = self._no_row()
        return self._result([*statements, *apart], evidence, doubt(_doubt_mapping(gate, rows), [_NO_ROW] if apart else []))

    def comparison(self) -> Fast | None:
        """Two sections side by side; word by word if the one took over from the other."""
        cited = list({provision_of(a) or a: a for a in reversed(self._plan.cited)}.values())[::-1]
        if len(cited) != len(set(self._plan.cited)):
            return None  # two clauses of one section
        if len(cited) == 1:
            others = list(dict.fromkeys(o for r in self._crosswalk.rows(cited[0]) if (o := _other_side(r, cited[0]))))
            if len(others) != 1:
                return None
            cited.append(others[0])
        if len(cited) != 2:
            return None
        old, new = sorted(cited, key=lambda a: (act := _act(a)) is not None and act.repealed_on is None)
        evidence, absent, gate = self._look_up([old, new], SearchFilters(), expand=False)
        shown = {provision_of(e.anchor): e for e in evidence}
        first, second = shown.get(provision_of(old)), shown.get(provision_of(new))
        if first is None or second is None or absent or not self._words_occur(evidence):
            return None
        statements = [*self._status(old, first, None), *self._status(new, second, None)]
        rows = [r for r in self._crosswalk.rows(old) if r in self._crosswalk.rows(new)]
        if not rows:
            if _act(old) != _act(new):
                statements.append(_no_row_for(old, new))
                gate = doubt(gate, [_NO_ROW])
            return self._result(statements, evidence, gate)
        if any(row.grouped for row in rows):
            group = [r for r in self._crosswalk.rows(old) if r.grouped]
            return self._result([*statements, *self._mapping_lines(group, old)], evidence, _doubt_mapping(gate, group))
        statements += self._mapping_lines(rows, old)
        if len(rows) == 1:  # the table may name the very clause
            old = old if "(" in old else f"act:{rows[0].from_code}:s{rows[0].from_section}"
            new = new if "(" in new else f"act:{rows[0].to_code}:s{rows[0].to_section}"
        before, after = _text(first, old), _text(second, new)
        if not before or not after or _FOOTNOTES.search(before) or _FOOTNOTES.search(after):
            statements.append(Statement("The texts are not compared word by word: a copy has footnotes between the lines, or the clause cannot be told apart in it.",
                                        (first.anchor, second.anchor)))
            return self._result(statements, evidence, _doubt_mapping(gate, rows))
        parts = diff(before, after)
        if not parts:
            statements.append(Statement("The texts are too long for a word-by-word comparison.", (first.anchor, second.anchor)))
        elif all(p.op == "same" for p in parts):
            statements.append(Statement(f"{cite(old)} and {cite(new)} have the same wording.", (first.anchor, second.anchor)))
        return self._result(statements, evidence, _doubt_mapping(gate, rows), parts)

    # -- pieces ------------------------------------------------------------------------------------------------------------------

    def _result(self, statements: Sequence[Statement], evidence: list[Evidence], gate: Gate, parts: tuple[DiffPart, ...] = ()) -> Fast:
        answer = Answer(self._plan.intent, tuple(dict.fromkeys(statements)), parts)
        return Fast(answer, evidence, gate, self._proofs(answer, {provision_of(e.anchor) for e in evidence}))

    def _proofs(self, answer: Answer, shown: set[str | None]) -> dict[str, Evidence]:
        """The repealing section, the notification: the text of every source that we have, so that it can be quoted."""
        proofs: dict[str, Evidence] = {}
        notifications = {_proof(act, repealed=False): act.commencement.document_id for act in ACTS.values() if act.commencement}
        for source in dict.fromkeys(s for statement in answer.statements for s in statement.sources):
            if source.startswith("act:") and provision_of(source) not in shown:
                found = self._look_up([source], SearchFilters(), expand=False)[0]
            elif document_id := notifications.get(source):
                found = document_evidence(document_id, self._store, self._crosswalk, today=self._today)
            else:
                continue
            if found:
                proofs[source] = found[0]
        return proofs

    def _look_up(self, anchors: Sequence[str], filters: SearchFilters, *, expand: bool) -> tuple[list[Evidence], dict[str, str], Gate]:
        found = build_evidence([], self._store, self._crosswalk, filters, self._settings, cited=anchors, today=self._today,
                               min_score=0, expand=expand)
        # "is it in force?" is about today: an Act without dated versions cannot answer that
        as_of = filters.as_of or (self._today if self._plan.intent == "temporal_status" else None)
        return found.evidence, found.absent, assess(found.evidence, anchors, spec=self._spec, as_of=as_of, absent=found.absent)

    def _status(self, anchor: str, item: Evidence, as_of: date | None) -> list[Statement]:
        name, act = cite(anchor), _act(anchor)
        provision, gone = provision_of(anchor) or anchor, spent(item.text)
        if gone and item.status in ("repealed", "undated", "consolidated_text"):
            when = f"on {spell(as_of)}" if as_of else f"today ({spell(self._today)})"
            text = f"{name} is not in force {when}." if item.status == "repealed" else f"Whether {name} was in force {when} is not established."
            return [Statement(f"{text} The official copy says: \u201c{gone}\u201d", (anchor,))]
        if act is None:
            return [Statement(f"{name}: {_spell_dates(note)}", (anchor,)) for note in item.notes[:1 + item.court_note]]
        day = as_of or self._today
        on = f"on {spell(day)}" if as_of else f"today ({spell(day)})"
        verb = "was" if as_of else "is"
        section = anchor.rsplit(":s", 1)[-1]
        status = item.status
        if status == "partly_in_force" and "(" in section:
            status = provision_status(act.code, section, on=day)
        ruling = ruling_on(act.code, section, on=day)
        statements = []
        if status == "in_force" and anchor != provision and not item.wording_known:
            statements.append(Statement(f"{cite(provision)} {verb} in force {on}. Whether it had clause {anchor.removeprefix(provision)} then is not "
                                        "established: our copy is newer, and later amendments are not marked in it.",
                                        (anchor, _proof(act, repealed=False))))
        elif status == "in_force":
            statements.append(Statement(f"{name} {verb} in force {on}.", (anchor, _proof(act, repealed=False))))
        elif status == "partly_in_force":
            but = ", ".join(f"{act.code} s. {i}" for i in act.not_in_force if i.split("(")[0] == section.split("(")[0])
            statements.append(Statement(f"{name} {verb} in force {on}, except {but}, which has not been brought into force.",
                                        (anchor, _proof(act, repealed=False))))
        elif status == "not_in_force":
            statements.append(Statement(f"{name} has not been brought into force.", (anchor, _proof(act, repealed=False))))
        elif status == "not_yet_in_force":
            never = provision_status(act.code, section, on=self._today) == "not_in_force"
            since = f"{name} has not been brought into force." if never else f"The {act.code} came into force on {spell(act.in_force_from)}."
            statements.append(Statement(f"{name} {verb} not in force {on}. {since}", (anchor, _proof(act, repealed=False))))
        elif status == "repealed" and act.repealed_on:
            statements.append(Statement(f"{name} {verb} not in force {on}: it was repealed on {spell(act.repealed_on)} by {act.repealed_by}. "
                                        "The repeal has savings for things done before it.",
                                        (anchor, _proof(act, repealed=True))))
        elif status == "undated":
            statements.append(Statement(f"Whether {name} was in force {on} is not established: it was inserted into the {act.code} "
                                        "later, on a date not recorded here.", (anchor,)))
        if ruling:
            verb = "struck down" if ruling.effect == "struck_down" else "narrowed"
            statements.append(Statement(f"{name} was {verb} by the Supreme Court on {spell(ruling.decided_on)} ({ruling.case}). {ruling.note}".strip(),
                                        (ruling.document_id,)))
        return statements

    def _mapping_lines(self, rows: Sequence[CrosswalkRow], anchor: str) -> list[Statement]:
        lines = []
        if together := [row for row in rows if row.grouped]:
            lines += [Statement(text, tuple(f"crosswalk:{row.id}" for row in part)) for text, part in group_notes(anchor, together)]
        for row in rows:
            if row.grouped:
                continue
            source = (f"crosswalk:{row.id}",)
            checked = "" if row.verified else "; the mapping has not been verified"
            old, new = f"{row.from_code} s. {row.from_section}", f"{row.to_code} s. {row.to_section}"
            this, other = (old, new) if (act := _act(anchor)) and act.code == row.from_code else (new, old)
            lines.append(Statement(f"{this} corresponds to {other} ({row.relation}{checked}).", source))
        return lines

    def _no_row(self) -> list[Statement]:
        """ "is BNS 152 the new IPC 124A?": an old and a new section, and the table does not say that they correspond."""
        if len(self._plan.cited) != 2:
            return []
        old, new = sorted(self._plan.cited, key=lambda a: (act := _act(a)) is not None and act.repealed_on is None)
        before, after = _act(old), _act(new)
        if before is None or after is None or before.successor != after.code or set(self._crosswalk.rows(old)) & set(self._crosswalk.rows(new)):
            return []
        return [_no_row_for(old, new)]

    def _words_occur(self, evidence: Sequence[Evidence]) -> bool:
        """Whether the sections shown speak of everything else in the question. If not, there is more to it than a lookup."""
        text = " ".join(re.findall(r"[^\W\d_]+", " ".join(f"{e.title} {e.text}" for e in evidence).lower()))
        return all(f" {word[:_STEM]}" in f" {text}" for word in self._plan.entities.words
                   if word not in _ASKED[self._plan.intent])


def _text(item: Evidence, anchor: str) -> str:
    """The central text of the clause that the anchor names, without its number, or of the whole section if it names none; "" if the clause
    cannot be told apart in the copy."""
    clause = anchor.removeprefix(item.anchor)
    if not clause:
        return central_text(item.section)
    span = clause_span(item.section, clause)
    return re.sub(r"^[\d*\s]*\[?\(\w+\)\s*", "", item.section[span[0]:span[1]]) if span else ""


def _act(anchor: str) -> Act | None:
    return ACTS.get(anchor.split(":")[1]) if anchor.startswith("act:") else None


def _ruled(anchor: str, today: date) -> bool:
    act = _act(anchor)
    return act is not None and ruling_on(act.code, anchor.rsplit(":s", 1)[-1], on=today) is not None


def _no_row_for(old: str, new: str) -> Statement:
    return Statement(f"The mapping table has no row for {cite(old)} and {cite(new)}. It is not complete, so they may still correspond.",
                     (provision_of(old) or old, provision_of(new) or new))


def _in_force(act: Act, day: date) -> bool:
    return act.in_force_from <= day and (act.repealed_on is None or day < act.repealed_on)


def _repeal_anchor(act: Act) -> str:
    """ "BNS, section 358" -> "act:BNS:s358"."""
    code, _, section = (act.repealed_by or "").partition(", section ")
    return f"act:{code}:s{section}"


def _proof(act: Act | None, *, repealed: bool) -> str:
    """What an entry in ``legal.acts`` rests on."""
    if act is None:
        return ""
    if repealed:
        return _repeal_anchor(act)
    if act.commencement:
        return f"{act.commencement.label}, {spell(act.commencement.issued_on)}"
    return f"{act.title} ({act.act_number})"


def _other_side(row: CrosswalkRow, anchor: str) -> str | None:
    """The whole section on the other side of a row."""
    code = anchor.split(":")[1]
    other, section = (row.to_code, row.to_section) if row.from_code == code else (row.from_code, row.from_section)
    return f"act:{other}:s{section.split('(')[0]}" if other and section else None


def _doubt_mapping(gate: Gate, rows: Sequence[CrosswalkRow]) -> Gate:
    """The mapping table is explanatory (rule R1): until an admin has checked a row, an answer built on it is not certain."""
    if gate.tier == "LOW" or all(r.verified for r in rows):
        return gate
    return Gate("MEDIUM", (*gate.reasons, UNVERIFIED_MAPPING), gate.top_score)


def _dated(reason: str) -> bool:
    """The date is why the section is not shown, not a filter or the size limit."""
    return "was repealed" in reason or "was not in force before" in reason


def _spell_dates(text: str) -> str:
    return _ISO.sub(lambda m: spell(date.fromisoformat(m[0])), text)
