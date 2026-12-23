from __future__ import annotations

from datetime import date

import pytest

from bharat_law.retrieval.evidence import CODE_OF_1898
from bharat_law.retrieval.gate import assess
from bharat_law.retrieval.rerank import RERANKERS
from bharat_law.retrieval.types import Evidence

SPEC = RERANKERS["ms-marco-MiniLM-L-6-v2"]


def item(anchor="act:BNS:s103", score: float | None = .99, status="in_force", text="text", **extra) -> Evidence:
    return Evidence(anchor=anchor, title="", text=text, doc_id="d", authority="gazette", status=status, score=score, tokens=1,
                    **extra)


def tier(evidence, cited=(), as_of=None, **options):
    return assess(evidence, cited, spec=SPEC, as_of=as_of, **options).tier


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
    assert tier([item("sc:1:p4", status="judgment", text="convicted under Section 302 IPC")], ("act:IPC:s302",)) == "MEDIUM"
    assert tier([item("sc:1:p4", status="judgment", text="convicted under Section 304 IPC")], ("act:IPC:s302",)) == "LOW"


def test_a_judgment_on_the_code_of_1898_says_nothing_about_a_section_of_1973():
    passage = {"status": "judgment", "text": "examined under Section 342 Cr.P.C. and convicted under Section 302 IPC"}
    old = item("sc:1:p4", notes=(CODE_OF_1898,), **passage)
    assert tier([item("sc:1:p4", **passage)], ("act:CrPC:s342",)) == "MEDIUM"
    assert tier([old], ("act:CrPC:s342",)) == "LOW" and tier([old], ("act:IPC:s302",)) == "MEDIUM"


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


def test_the_status_of_every_named_section_counts():
    good, undated = item("act:IPC:s302"), item("act:IPC:s498A", status="undated")
    assert tier([good, undated], ("act:IPC:s302", "act:IPC:s498A")) == "MEDIUM"
    assert tier([good, undated]) == "HIGH"  # nobody asked about the second one
    assert tier([good, item("act:BNS:s106", status="not_in_force")], ("act:IPC:s302", "act:BNS:s106(2)")) == "MEDIUM"


def test_a_successor_stands_in_for_a_section_repealed_by_then():
    new = item("act:BNS:s103", score=None, relation="successor", successor_of="act:IPC:s302")
    gate = assess([new], ("act:IPC:s302",), spec=SPEC, as_of=date(2025, 1, 1), absent={"act:IPC:s302": "It was repealed."})
    assert gate.tier == "MEDIUM" and gate.reasons == ("It was repealed.",)


def test_an_explained_absence_is_low_with_the_explanation():
    gate = assess([item()], ("act:BNS:s1",), spec=SPEC, as_of=None, absent={"act:BNS:s1": "Not in force before 2024."})
    assert gate.tier == "LOW" and gate.reasons == ("Not in force before 2024.",)


def test_doubts_from_the_question_cap_the_verdict():
    assert tier([item()], ("act:BNS:s103(9)",), absent={"act:BNS:s103(9)": "no such clause"}) == "MEDIUM"
    assert tier([item()], unknown_act=True) == "MEDIUM"
    assert tier([item(wording_known=False)]) == "MEDIUM"
    assert tier([item(status="struck_down")]) == "MEDIUM"


def test_a_passage_about_a_section_of_another_act_counts_as_a_mention():
    case = item("sc:1:p4", status="judgment", text="Bail under Section 37 of the NDPS Act is restricted.")
    assert tier([case], ("act:ndps-act-1985:s37",)) == "MEDIUM"
    gate = assess([case], ("act:ndps-act-1985:s20",), spec=SPEC, as_of=None)
    assert gate.tier == "LOW" and gate.reasons == ("No text was found for NDPS ACT 1985 s. 20.",)


def test_a_note_about_a_court_in_the_copy_is_a_doubt():
    gate = assess([item("act:COI:a124A", status="consolidated_text", court_note=True)], ("act:COI:a124A",), spec=SPEC, as_of=None)
    assert gate.tier == "MEDIUM" and "court" in " ".join(gate.reasons)


def test_the_best_match_is_judged_wherever_it_stands():
    law, report = item("act:IPC:s309", .6, status="undated"), item("doc:lci:1:p1", .99, status="explanatory")
    reasons = assess([law, report], (), spec=SPEC, as_of=None).reasons
    assert reasons[-1] == "The best match is explanatory material, not the law itself."


@pytest.mark.parametrize("doubtful", [{"status": "undated"}, {"wording_known": False}])
def test_on_a_day_in_the_past_the_law_shown_is_judged_even_beside_a_better_judgment(doubtful):
    """ "Punishment for a rash act on 1 May 2010": a judgment matched best, and IPC 304A was shown without a date."""
    case, law = item("sc:1:p4", status="judgment"), item("act:IPC:s304A", score=.7, **doubtful)
    gate = assess([law, case], (), spec=SPEC, as_of=date(2010, 5, 1))
    assert gate.tier == "MEDIUM" and "IPC s. 304A" in gate.reasons[0]


def test_the_first_section_shown_is_judged_without_a_date_too():
    case, law = item("sc:1:p4", status="judgment"), item("act:BNS:s106", score=.7, status="not_in_force")
    assert assess([law, case], (), spec=SPEC, as_of=None).tier == "MEDIUM"
    other = item("act:BNS:s103", score=.8)
    assert assess([other, law, case], (), spec=SPEC, as_of=None).tier == "HIGH"  # further sections only accompany the answer


def test_a_replacement_shown_for_context_is_not_judged():
    case, new = item("sc:1:p4", status="judgment"), item("act:BNS:s106", score=None, status="undated", relation="successor")
    assert assess([case, new], (), spec=SPEC, as_of=date(2025, 1, 1)).tier == "HIGH"
