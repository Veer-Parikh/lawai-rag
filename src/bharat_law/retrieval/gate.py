"""The evidence gate: is what was found good enough to answer from? (rule R3)

HIGH: answer. MEDIUM: answer carefully and show the reasons. LOW: abstain, no LLM call. Scores are retrieval signals; the
other checks are about law: the section the user named must be there, and its status on the day must be known.
"""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date

from bharat_law.ingest.citations import extract_cited_sections
from bharat_law.retrieval.evidence import cite
from bharat_law.retrieval.rerank import RerankerSpec
from bharat_law.retrieval.types import Evidence, Gate, Tier, provision_of

_DOUBTS = {
    "undated": "When the best match took effect is not established.",
    "not_in_force": "The best match has not been brought into force.",
    "explanatory": "The best match is explanatory material, not the law itself.",
}


def _covered(evidence: Sequence[Evidence]) -> set[str | None]:
    """Provisions the evidence shows, or names in a passage."""
    covered = {provision_of(e.anchor) for e in evidence}
    for item in evidence:
        if not item.anchor.startswith("act:"):
            covered |= {provision_of(a) for a in extract_cited_sections(item.text)}
    return covered


def assess(evidence: Sequence[Evidence], cited: Sequence[str], *, spec: RerankerSpec, as_of: date | None) -> Gate:
    found = [e for e in evidence if e.relation is None]
    if not found:
        return Gate("LOW", ("Nothing relevant was found.",), None)
    named = {p for a in cited if (p := provision_of(a))}
    shown = {provision_of(e.anchor) for e in found}
    looked_up = bool(named) and named <= shown  # the right sections for sure: no relevance score is needed
    scores = [e.score for e in found if e.score is not None]
    top = max(scores) if scores else None
    tier: Tier = "MEDIUM" if top is None or spec.medium <= top < spec.high else "HIGH" if top >= spec.high else "LOW"
    if looked_up:
        tier = "HIGH"
    if tier == "LOW":
        return Gate("LOW", ("Nothing found is relevant enough to the question.",), top)
    reasons = [] if tier == "HIGH" else ["The best match is only partly relevant." if top is not None else
                                         "The matches were not checked for relevance."]

    wanted = {p: a for a in cited if (p := provision_of(a))}
    covered = _covered(evidence)
    missing = [cite(p) for p in wanted if p not in covered]
    if missing and len(missing) == len(wanted):
        return Gate("LOW", (f"No text was found for {', '.join(missing)}.",), top)
    if missing:
        reasons.append(f"No text was found for {', '.join(missing)}.")
    if doubt := _DOUBTS.get(found[0].status):
        reasons.append(doubt)
    if as_of is not None and found[0].status == "consolidated_text":
        reasons.append(f"Whether this text was in force on {as_of} is not known: the Act has no dated versions here.")
    return Gate("MEDIUM" if reasons else "HIGH", tuple(reasons), top)
