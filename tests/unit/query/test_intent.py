from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from bharat_law.query.entities import read_entities
from bharat_law.query.intent import INTENTS, IntentModel, by_rules, examples, has_legal_word, settle
from bharat_law.query.normalize import clean
from bharat_law.retrieval.types import SearchFilters

TODAY = date(2026, 12, 22)
CASES = [json.loads(line) for line in Path("tests/fixtures/questions/intents.jsonl").read_text(encoding="utf-8").splitlines()]
RULED = ("exact_lookup", "crosswalk", "temporal_status", "compare", "follow_up")


def rules(question: str, filters: SearchFilters | None = None, *, history: bool = False) -> str | None:
    text = clean(question)
    return by_rules(read_entities(text, TODAY), text, filters or SearchFilters(), has_history=history)


@pytest.mark.parametrize("case", CASES, ids=[c["q"][:50] for c in CASES])
def test_rules_are_right_or_silent(case):
    allowed = (case["intent"],) if case["intent"] in RULED else (case["intent"], None)
    assert rules(case["q"]) in allowed


@pytest.mark.parametrize(("filters", "question", "intent"), [
    ({"as_of": "2010-01-01"}, "Section 376 IPC punishment", "temporal_status"),
    ({"tiers": ["t3"]}, "benefit of doubt in a murder trial", "case_law"),
    ({"cited_sections": ["act:IPC:s302"]}, "benefit of doubt in a murder trial", "case_law"),
    ({"courts": ["Supreme Court of India"]}, "benefit of doubt in a murder trial", "case_law"),
    ({"as_of": "2010-01-01"}, "punishment for murder", None),
])
def test_filters_say_something_too(filters, question, intent):
    assert rules(question, SearchFilters.model_validate(filters)) == intent


@pytest.mark.parametrize("question", ["what about theft?", "and for a second offence?", "does it apply to minors?", "section 304?"])
def test_with_an_earlier_question_more_can_be_a_follow_up(question):
    assert rules(question, history=True) == "follow_up"
    assert rules(question) != "follow_up"


def test_a_complete_question_is_no_follow_up_despite_the_history():
    assert rules("Section 302 IPC", history=True) == "exact_lookup"
    assert rules("what is the punishment for theft of a vehicle at night", history=True) is None


def test_personal_words_that_are_not_about_the_asker():
    assert rules("tell me about section 302 IPC") == "exact_lookup"
    assert rules("can you show me the BNS equivalent of 420 IPC") == "crosswalk"


def test_the_examples_do_not_contain_the_questions_they_are_checked_with():
    known = {e.lower() for group in examples().values() for e in group}
    assert not known & {c["q"].lower().rstrip("?") for c in CASES}
    assert set(examples()) <= set(INTENTS)


def test_nearest_centroid():
    vectors = {"theft": [1, 0, 0], "ruling": [0, 1, 0], "pizza": [0, 0, 1]}
    model = IntentModel({"conceptual": ["theft"], "case_law": ["ruling"], "out_of_scope": ["pizza"]},
                        lambda text: np.array(vectors[text], dtype=np.float32))
    assert model.classify(np.array([.9, .1, 0], dtype=np.float32))[0] == "conceptual"
    intent, margin = model.classify(np.array([0, .1, .9], dtype=np.float32))
    assert intent == "out_of_scope" and margin == pytest.approx(.8, abs=.01)


def test_legal_words():
    assert has_legal_word("can the police keep my phone")
    assert not has_legal_word("best pizza recipe in Mumbai")
    assert not has_legal_word("is this suitcase cheap")


@pytest.mark.parametrize(("intent", "lead", "text", "settled"), [
    ("out_of_scope", .10, "best pizza recipe", "out_of_scope"),
    ("out_of_scope", .04, "best pizza recipe", "conceptual"),
    ("out_of_scope", .10, "best way to answer a police summons", "conceptual"),
    ("case_law", .05, "benefit of doubt", "case_law"),
    ("case_law", .01, "equality before the law", "conceptual"),
    ("conceptual", .0, "theft", "conceptual"),
])
def test_only_a_clear_lead_narrows_or_refuses(intent, lead, text, settled):
    assert settle(intent, lead, text, min_lead=.03, scope_lead=.05) == settled


@pytest.mark.parametrize("question", [
    "how is that different from 304 IPC?", "is that still an offence under the BNS?", "and section 304 IPC?", "what about section 304 IPC?",
    "what was held in it?", "should I do that?",
])
def test_with_an_earlier_question_a_reference_back_is_resolved_first(question):
    assert by_rules(read_entities(question, TODAY), question, SearchFilters(), has_history=True) == "follow_up"


@pytest.mark.parametrize(("question", "intent"), [
    ("how is that different from 304 IPC?", "follow_up"),
    ("is that still an offence under the BNS?", "follow_up"),
    ("What is the IT Act?", None),  # not "it"
    ("Is it true that IPC 302 is repealed?", "temporal_status"),
    ("Is it true that the BNS is in force?", "temporal_status"),
    ("Is the BNS in force and when did it start?", "temporal_status"),
    ("how does IPC 302 differ from its successor?", "compare"),
    ("is it a crime to steal a car", None),
    ("is IPC 420 same as BNS 318", "compare"),
    ("Is an FIR under IPC 420 valid now?", "conceptual"),
    ("Does IPC 302 still apply to old offences?", "conceptual"),
    ("Is section 66A IT Act in force?", "temporal_status"),
    ("Section 302 IPC", "exact_lookup"),
    ("FIR No. 123 IPC 420 cheating", "exact_lookup"),  # a file number, not a question about an old case
])
def test_without_an_earlier_question(question, intent):
    assert by_rules(read_entities(question, TODAY), question, SearchFilters(), has_history=False) == intent


@pytest.mark.parametrize("question", ["does the IPC still apply to acts before 1 July 2024", "is IPC still in force for offences before the BNS"])
def test_what_was_done_under_the_old_law_is_more_than_a_look_at_the_calendar(question):
    entities = read_entities(question, date(2026, 12, 22))
    assert by_rules(entities, question, SearchFilters(), has_history=False) not in ("temporal_status", "exact_lookup")


@pytest.mark.parametrize(("question", "personal"), [
    ("I was arrested yesterday under section 420 IPC, is it bailable", True), ("my FIR says 420 IPC", True),
    ("theft in a coal mine", False), ("what does our constitution say on arrest", False), ("Me Too cases and section 354A IPC", False), ("explain me section 302 IPC", False),
])
def test_somebodys_own_case(question, personal):
    assert (rules(question) == "advice_seeking") == personal
