"""Which sections of Acts get a place in the evidence of a question that names none (rule R1).

Judgments use the words people use; Acts often do not. "Dying declaration" is not in the Evidence Act, which speaks of a
statement "by a person as to the cause of his death". So the reranker scores the judgments high and the section low, and
sorting by score alone would show no law at all. Three signals share the places instead:

1. the section the reranker is sure about;
2. the section most of the found judgments and reports name: courts say which section a doctrine belongs to;
3. the section that both searches, and those documents, put forward together.

None of them needs an LLM or a hand-made list of synonyms.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from bharat_law.ingest.citations import extract_cited_sections
from bharat_law.retrieval.types import Candidate, provision_of

if TYPE_CHECKING:
    from bharat_law.retrieval.evidence import CrosswalkIndex


@dataclass(frozen=True)
class CitedLaw:
    documents: int  # found documents whose matched passage names the section
    clauses: tuple[str, ...] = ()  # the clauses they name, most often named first


@dataclass(frozen=True)
class LawSignals:
    searched: tuple[tuple[str, ...], ...] = ()  # per search, its sections of Acts, best first
    cited: Mapping[str, CitedLaw] = field(default_factory=dict)  # most often named first


def sections_of(candidates: Iterable[Candidate]) -> tuple[str, ...]:
    """The sections a ranked list of chunks belongs to, each at its best position."""
    return tuple(dict.fromkeys(p for c in candidates if (p := provision_of(c.anchor))))


def cited_law(passages: Iterable[tuple[Candidate, str]], crosswalk: CrosswalkIndex) -> dict[str, CitedLaw]:
    """What the found passages name. A judgment counts only for sections that its record cites: the record knows which Code of Criminal
    Procedure is meant. A new section also counts for the documents that name the one it replaced, because most judgments were
    written under the old Acts."""
    documents: dict[str, set[str]] = {}
    clauses: Counter[str] = Counter()
    for candidate, text in passages:
        record = candidate.payload.get("cited_sections")  # only judgments have it
        for anchor in extract_cited_sections(text):
            provision = provision_of(anchor)
            if provision is None or record is not None and provision not in record:
                continue
            documents.setdefault(provision, set()).add(candidate.doc_id)
            if anchor != provision:
                clauses[anchor] += 1
    for provision, named_in in list(documents.items()):
        for successor in crosswalk.successors(provision, certain=True):
            documents[successor] = documents.get(successor, set()) | named_in
    ranked = sorted(documents, key=lambda p: -len(documents[p]))
    return {p: CitedLaw(len(documents[p]), tuple(a for a, _ in clauses.most_common() if provision_of(a) == p)) for p in ranked}


def fused_sections(lists: Iterable[Sequence[str]], k: int) -> list[str]:
    """Reciprocal rank fusion of ranked sections. Fusing chunks instead would favour a section whose same chunk is in both
    lists over one that is first in both with different chunks."""
    scores: dict[str, float] = {}
    for ranked in lists:
        for rank, provision in enumerate(ranked, start=1):
            scores[provision] = scores.get(provision, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda p: -scores[p])


def law_order(scores: Mapping[str, float], signals: LawSignals, *, strong: float, cited_min: int, agreement: int,
              k: int = 60) -> list[str]:
    """Sections in the order in which they get places. ``scores`` are the reranker's, best first; ``strong`` is what it takes
    to be sure. Sections that only one search found, or only one document names, are not in the result."""
    sure = [p for p, score in scores.items() if score >= strong]
    often = [p for p, law in signals.cited.items() if law.documents >= cited_min]
    searches = min(2, len(signals.searched))

    def supported(provision: str) -> bool:
        if provision in signals.cited and any(provision in ranked for ranked in signals.searched):
            return True  # one document that names a section is a coincidence until a search finds it too
        return provision in often or sum(provision in ranked[:agreement] for ranked in signals.searched) >= searches

    together = [p for p in fused_sections((*signals.searched, tuple(signals.cited)), k) if supported(p)]
    return list(dict.fromkeys([*sure[:1], *often[:1], *together, *sure[1:]]))
