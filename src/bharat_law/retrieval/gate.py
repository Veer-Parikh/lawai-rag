"""The evidence gate: is what was found good enough to answer from? (rule R3)

HIGH: answer. MEDIUM: answer carefully and show the reasons. LOW: abstain, no LLM call. Scores are retrieval signals; the
other checks are about law: the section the user named must be there, and its status on the day must be known.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date

from bharat_law.ingest.citations import extract_cited_sections
from bharat_law.query.citations import read_citations
from bharat_law.retrieval.evidence import CODE_OF_1898, CrosswalkIndex, cite
from bharat_law.retrieval.rerank import RerankerSpec
from bharat_law.retrieval.types import Evidence, Gate, Tier, provision_of

UNVERIFIED_MAPPING = "The mapping between the old and the new law has not been verified against the Gazette."
_DOUBTS = {
    "undated": "Since when, or until when, {} was in force is not established.",
    "not_in_force": "{} has not been brought into force.",
    "struck_down": "{} was struck down by the Supreme Court.",
    "explanatory": "The best match is explanatory material, not the law itself.",
}


def _doubt(item: Evidence, as_of: date | None) -> str | None:
    if item.status in _DOUBTS:
        clause = item.status == "not_in_force" and item.matched  # it is the clause that never commenced, not the section
        return _DOUBTS[item.status].format(cite(item.matched[0] if clause else item.anchor))
    if as_of is not None and item.status == "consolidated_text":
        return f"Whether {cite(item.anchor)} was in force on {as_of} is not known: the Act has no dated versions here."
    if item.court_note:
        return f"A note in the copy of {cite(item.anchor)} says that something was struck down by a court."
    if not item.wording_known:
        return f"The wording of {cite(item.anchor)} on {as_of} is not established."
    return None


def _mentioned(evidence: Sequence[Evidence]) -> set[str | None]:
    """Provisions that judgments and reports in the evidence name. "Section 342 Cr.P.C." in a judgment of 1965 is not section 342 of the Code of 1973."""
    return {provision_of(a) for e in evidence if not e.anchor.startswith("act:")
            for a in (*extract_cited_sections(e.text), *read_citations(e.text, adjacent_only=True).anchors)
            if not (CODE_OF_1898 in e.notes and a.startswith("act:CrPC:"))}


def doubt(gate: Gate, reasons: Sequence[str]) -> Gate:
    """The verdict when something in the question could not be taken into account: HIGH would promise too much."""
    if not reasons:
        return gate
    return Gate("LOW" if gate.tier == "LOW" else "MEDIUM", tuple(dict.fromkeys((*reasons, *gate.reasons))), gate.top_score)


def mapping_doubts(cited: Sequence[str], crosswalk: CrosswalkIndex) -> list[str]:
    """For a question about counterparts: the mapping table is explanatory (rule R1), and what it does not name was not found."""
    reasons = []
    for anchor in cited:
        rows = [r for r in crosswalk.rows(anchor) if r.from_section and r.to_section]
        if not rows:
            reasons.append(f"The mapping table names no counterpart of {cite(anchor)}.")
        elif not all(r.verified for r in rows):
            reasons.append(UNVERIFIED_MAPPING)
    return reasons


def assess(evidence: Sequence[Evidence], cited: Sequence[str], *, spec: RerankerSpec, as_of: date | None,
           absent: Mapping[str, str] | None = None, unknown_act: bool = False) -> Gate:
    """``absent`` explains why a named section or clause is not shown; ``unknown_act``: the question names a section of an
    Act that is not covered here."""
    absent = absent or {}
    wanted = list(dict.fromkeys(p for a in cited if (p := provision_of(a))))
    shown = {provision_of(e.anchor) for e in evidence}
    replaced = {e.successor_of for e in evidence}
    missing = [p for p in wanted if p not in shown]
    reasons = [absent.get(p, f"No text was found for {cite(p)}.") for p in missing]
    scores = [e.score for e in evidence if e.score is not None]
    top = max(scores) if scores else None

    if missing and len(missing) == len(wanted) and not set(missing) & (replaced | _mentioned(evidence)):
        return Gate("LOW", tuple(reasons), top)  # nothing here is about what was asked
    if not evidence:
        return Gate("LOW", ("Nothing relevant was found.",), None)
    if not (wanted and all(p in shown or p in replaced for p in wanted)):  # else the lookup found the right sections
        if top is not None and top < spec.medium:
            return Gate("LOW", (*reasons, "Nothing found is relevant enough to the question."), top)
        if top is None:
            reasons.append("The matches were not checked for relevance.")
        elif top < spec.high:
            reasons.append("The best match is only partly relevant.")

    reasons += [absent[a] for a in dict.fromkeys(cited) if a in absent and a not in missing]
    if unknown_act:
        reasons.append("The question names a section of an Act that is not covered here.")
    best = max(evidence, key=lambda e: -1.0 if e.score is None else e.score)  # the first one if nothing was scored
    laws = [e for e in evidence if provision_of(e.anchor) and e.relation is None]
    # the law that is shown first is what an answer rests on, and on a day in the past every section shown must be right for that day
    judged = [e for e in evidence if e is best or provision_of(e.anchor) in wanted or e in (laws if as_of else laws[:1])]
    reasons += [d for e in judged if (d := _doubt(e, as_of))]
    tier: Tier = "MEDIUM" if reasons else "HIGH"
    return Gate(tier, tuple(dict.fromkeys(reasons)), top)
