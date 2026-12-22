"""Fitting the evidence into a token budget.

Judgments and reports are cut sentence by sentence, keeping what matches the question. A section of an Act is not: a missing
proviso can turn a rule into its opposite. It stays whole if it can, and is otherwise reduced to whole matched clauses.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import replace

from bharat_law.ingest.chunking.windows import split_sentences
from bharat_law.ingest.legal_text import normalize_legal
from bharat_law.retrieval.types import Evidence, provision_of

CountTokens = Callable[[Sequence[str]], list[int]]

_GAP = " … "
_RESERVE = 150  # tokens kept for each later item when a long section asks for more than its share
_WORD = re.compile(r"\w+")
_COMMON = frozenset((
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "do", "does", "for", "from", "has", "have",
    "how", "in", "is", "it", "its", "may", "of", "on", "or", "shall", "should", "such", "that", "the", "there",
    "this", "to", "under", "was", "were", "what", "when", "where", "which", "who", "will", "with",
))
_SHORTENED = "Shortened: the matched clauses come first, other parts of the section are missing."


def content_words(text: str) -> set[str]:
    """The words that carry meaning, normalised like the BM25 index."""
    return set(_WORD.findall(normalize_legal(text).lower())) - _COMMON


def _select(pieces: Sequence[str], ranking: Sequence[int], budget: int, count_tokens: CountTokens) -> tuple[str, int]:
    """The best pieces that fit, in their original order, with "…" where something is missing."""
    gap = count_tokens([_GAP.strip()])[0]
    sizes = count_tokens(list(pieces)) if pieces else []
    chosen: set[int] = set()
    used = 0
    for i in ranking:
        if used + sizes[i] + 2 * gap <= budget:
            chosen.add(i)
            used += sizes[i] + 2 * gap
    parts: list[str] = []
    for i in sorted(chosen):
        separator = "" if not parts and i == 0 else (" " if parts and i - 1 in chosen else _GAP if parts else "… ")
        parts.append(separator + pieces[i])
    if chosen and max(chosen) < len(pieces) - 1:
        parts.append(" …")
    text = "".join(parts)
    return text, count_tokens([text])[0] if text else 0


def _prose(evidence: Evidence, wanted: set[str], budget: int, count_tokens: CountTokens) -> tuple[str, int]:
    sentences = split_sentences(evidence.text)
    found = " ".join(split_sentences(" ".join(evidence.passages)))
    # a shared word counts once; being part of the passage the search found is worth one and a half
    scores = [len(content_words(s) & wanted) + 1.5 * (s in found) for s in sentences]
    ranking = sorted(range(len(sentences)), key=lambda i: -scores[i])
    return _select(sentences, [i for i in ranking if scores[i] > 0] or ranking, budget, count_tokens)


def _statute(evidence: Evidence, budget: int, count_tokens: CountTokens) -> tuple[str, int]:
    if evidence.passages:
        clauses = evidence.clauses or sorted(evidence.passages, key=evidence.text.find)
        return _select(clauses, [clauses.index(p) for p in evidence.passages if p in clauses], budget, count_tokens)
    lines = [line for line in evidence.text.splitlines() if line.strip()]
    return _select(lines, range(len(lines)), budget, count_tokens)


def trim(evidence: Sequence[Evidence], query: str, count_tokens: CountTokens, *, budget: int) -> list[Evidence]:
    """Best evidence first: what one item does not use passes on to the next. An item with no room at all is left out."""
    wanted = content_words(query)
    result: list[Evidence] = []
    left = budget
    for position, item in enumerate(evidence):
        later = len(evidence) - position - 1
        share = left // (later + 1)
        statute = item.anchor.startswith("act:")
        if item.tokens <= share or (statute and provision_of(item.anchor) and item.tokens <= left - later * _RESERVE):
            result.append(item)
            left -= item.tokens
            continue
        text, tokens = (_statute(item, share, count_tokens) if statute else _prose(item, wanted, share, count_tokens))
        if text:
            notes = (*item.notes, _SHORTENED) if statute else item.notes
            result.append(replace(item, text=text, tokens=tokens, trimmed=True, notes=notes))
            left -= tokens
    return result
