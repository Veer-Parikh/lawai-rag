from __future__ import annotations

from bharat_law.retrieval.trim import trim
from bharat_law.retrieval.types import Evidence
from tests.unit.retrieval.conftest import words


def item(text: str, *, anchor: str = "sc:1:p1", passages: tuple[str, ...] = (), **extra) -> Evidence:
    values = {"title": "t", "doc_id": "d", "authority": "judgment", "status": "judgment", "score": .9} | extra
    return Evidence(anchor=anchor, text=text, tokens=words([text])[0], passages=passages, **values)


FILLER = " ".join(f"Filler sentence number {n} says nothing useful." for n in range(40))


def test_short_evidence_is_untouched():
    evidence = [item("A short passage."), item("Another one.")]
    assert trim(evidence, "q", words, budget=100) == evidence


def test_long_passages_keep_the_sentences_that_matter_in_their_order():
    text = f"{FILLER} Bail was refused by the court. {FILLER} The dowry death was proved. {FILLER}"
    result = trim([item(text, passages=("The dowry death was proved.",))], "was bail refused", words, budget=60)[0]
    assert result.trimmed and result.tokens <= 60 and result.tokens == words([result.text])[0]
    assert result.text.index("Bail was refused") < result.text.index("dowry death")
    assert "…" in result.text


def test_a_section_that_fits_the_budget_is_never_cut():
    section = "Whoever does it shall be punished. Provided that no child shall be punished."
    result = trim([item(FILLER), item(section, anchor="act:BNS:s1"), item(FILLER)], "child", words, budget=60)
    assert next(e for e in result if e.anchor == "act:BNS:s1").text == section


def test_a_section_too_long_for_the_budget_is_cut_only_between_clauses():
    clauses = [f"({n}) Clause {n} has a rule. Provided that rule {n} has an exception." for n in range(1, 30)]
    evidence = item("\n".join(clauses), anchor="act:BNSS:s2", passages=(clauses[6], clauses[2]))
    result = trim([evidence], "rule", words, budget=40)[0]
    assert result.trimmed and result.tokens <= 40
    assert [c for c in clauses if c in result.text] == [clauses[2], clauses[6]]
    assert any("matched clauses" in n for n in result.notes)


def test_the_total_never_exceeds_the_budget():
    evidence = [item(FILLER, passages=("Filler sentence number 3 says nothing useful.",)) for _ in range(5)]
    result = trim(evidence, "filler", words, budget=200)
    assert sum(e.tokens for e in result) <= 200 and len(result) == 5


def test_a_gap_between_clauses_is_marked():
    clauses = tuple(f"({n}) Clause {n} has a rule about something." for n in range(1, 30))
    evidence = item("\n".join(clauses), anchor="act:BNSS:s2", passages=(clauses[2], clauses[4]), clauses=clauses)
    text = trim([evidence], "rule", words, budget=40)[0].text
    assert text == f"… {clauses[2]} … {clauses[4]} …"
