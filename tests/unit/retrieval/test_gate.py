from __future__ import annotations

from datetime import date

import pytest

from bharat_law.retrieval.gate import assess
from bharat_law.retrieval.rerank import RERANKERS
from bharat_law.retrieval.types import Evidence

SPEC = RERANKERS["ms-marco-MiniLM-L-6-v2"]


def item(anchor="act:BNS:s103", score: float | None = .99, status="in_force", text="text", **extra) -> Evidence:
    return Evidence(anchor=anchor, title="", text=text, doc_id="d", authority="gazette", status=status, score=score, tokens=1,
                    **extra)


def tier(evidence, cited=(), as_of=None):
    return assess(evidence, cited, spec=SPEC, as_of=as_of).tier


def test_nothing_found_is_low():
    gate = assess([], (), spec=SPEC, as_of=None)
    assert gate.tier == "LOW" and gate.reasons and gate.top_score is None


@pytest.mark.parametrize(("score", "expected"), [(.99, "HIGH"), (.7, "MEDIUM"), (.2, "LOW")])
def test_score_bands(score, expected):
    assert tier([item(score=score)]) == expected


def test_without_any_score_the_best_is_medium():
    assert tier([item(score=None)]) == "MEDIUM"


def test_a_cited_section_that_was_not_found_is_low_however_good_the_rest_looks():
    gate = assess([item("act:IPC:s304")], ("act:IPC:s302",), spec=SPEC, as_of=None)
    assert gate.tier == "LOW" and "IPC s. 302" in gate.reasons[0]


def test_one_of_two_cited_sections_missing_is_medium_at_most():
    assert tier([item("act:IPC:s302")], ("act:IPC:s302", "act:IPC:s304")) == "MEDIUM"


def test_a_clause_or_a_passage_about_the_section_counts():
    assert tier([item("act:BNS:s103")], ("act:BNS:s103(2)",)) == "HIGH"
    assert tier([item("sc:1:p4", status="judgment", text="convicted under Section 302 IPC")], ("act:IPC:s302",)) == "HIGH"
    assert tier([item("sc:1:p4", status="judgment", text="convicted under Section 304 IPC")], ("act:IPC:s302",)) == "LOW"


@pytest.mark.parametrize("status", ["undated", "not_in_force", "explanatory"])
def test_doubtful_status_is_medium_at_most(status):
    assert tier([item(status=status)]) == "MEDIUM"


def test_a_date_question_about_an_act_without_history_is_medium_at_most():
    coi = item("act:COI:a21", status="consolidated_text")
    assert tier([coi]) == "HIGH"
    assert tier([coi], as_of=date(2020, 1, 1)) == "MEDIUM"


def test_a_named_section_that_is_shown_needs_no_relevance_score():
    # the reranker cannot read "u/s 304 I.P.C."; the lookup already answered whether this is the right section
    for score in (None, .003):
        assert tier([item("act:IPC:s304", score=score, status="repealed")], ("act:IPC:s304",)) == "HIGH"
    assert tier([item("act:IPC:s498A", score=None, status="undated")], ("act:IPC:s498A",)) == "MEDIUM"
    assert tier([item("sc:1:p4", score=.003, status="judgment", text="Section 304 IPC")], ("act:IPC:s304",)) == "LOW"
