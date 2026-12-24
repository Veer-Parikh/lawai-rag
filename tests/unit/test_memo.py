"""What a memo says about an answer that is none."""
from __future__ import annotations

import pytest

from bharat_law.workspace.memo import evidence_state

SOURCES = [{"act_name": "Bharatiya Nyaya Sanhita, 2023", "section": "103"}]


@pytest.mark.parametrize("state, reason", [("withheld", "withheld"), ("clarify", "more than one thing"), ("refused", "outside"), ("abstained", "not contain enough evidence")])
def test_the_memo_says_why_there_is_no_answer(state, reason):
    for tier in ("LOW", "MEDIUM", "HIGH"):  # the sources can be good and still not answer the question
        said = evidence_state({"confidence_tier": tier, "sources": SOURCES, "found": {"written": {"state": state}}})
        assert said.startswith("Not answered: ") and reason in said


@pytest.mark.parametrize("found", [None, {}, {"written": None}, {"written": {"state": "answered"}}, {"written": {"state": ["x"]}}, {"written": {"state": 1}}, "?"])
def test_answers_from_before_and_odd_ones(found):
    assert "not contain enough evidence" in evidence_state({"confidence_tier": "LOW", "sources": SOURCES, "found": found})
    assert evidence_state({"confidence_tier": "HIGH", "sources": SOURCES, "found": found}) == "Supported by sources"
