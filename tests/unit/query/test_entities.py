from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bharat_law.ingest.citations import ACT_ALIASES
from bharat_law.query.citations import read_citations
from bharat_law.query.entities import read_entities

TODAY = date(2026, 12, 22)
CASES = [json.loads(line) for line in Path("tests/fixtures/questions/entities.jsonl").read_text(encoding="utf-8").splitlines()]


def found(question: str) -> dict:
    e = read_entities(question, TODAY)
    as_of, _ = e.dates.as_of(TODAY)
    return {"provisions": list(e.provisions), "acts": list(e.acts), "unknown_act": e.unknown_act, "court": e.court,
            "cases": list(e.cases), "as_of": as_of.isoformat() if as_of else None, "bare_section": e.bare_section}


@pytest.mark.parametrize("case", CASES, ids=[c["q"] for c in CASES])
def test_entities_of_the_fixture_questions(case):
    wanted = {"unknown_act": False, "court": None, "cases": [], "as_of": None, "bare_section": False,
              **{k: v for k, v in case.items() if k != "q"}}
    assert found(case["q"]) == wanted


@pytest.mark.parametrize("alias", sorted(ACT_ALIASES))
def test_questions_and_documents_know_the_same_act_names(alias):
    name, code = alias.title() if " " in alias else alias.upper(), ACT_ALIASES[alias]
    question = f"Article 21 of the {name}" if code == "COI" else f"section 302 of the {name}"
    assert read_citations(question).acts == (code,)


def test_302_and_304_are_never_mixed_up():
    one, other = read_entities("section 302 IPC", TODAY), read_entities("section 304 IPC", TODAY)
    assert one.provisions == ("act:IPC:s302",) and other.provisions == ("act:IPC:s304",)
    assert read_entities("section 304B IPC", TODAY).provisions == ("act:IPC:s304B",)


def test_words_are_what_is_left_to_look_for():
    assert read_entities("What does section 65b evidence act require?", TODAY).words == ()
    assert read_entities("FIR No. 123 IPC 420 cheating", TODAY).words == ("cheating",)
    assert read_entities("Was theft u/s 378 IPC an offence on 1 June 2020?", TODAY).words == ("theft",)
    assert read_entities("and what is the punishment for that?", TODAY).words == ()


def test_domain():
    assert read_entities("section 302 IPC", TODAY).domain == "criminal"
    assert read_entities("income-tax on gifts", TODAY).domain == "tax"
    assert read_entities("best pizza", TODAY).domain is None


def test_the_question_does_not_leak_through_repr():
    assert "498" not in repr(read_entities("my wife filed 498A IPC on 1 June 2023", TODAY))
    assert "2023" not in repr(read_entities("my wife filed 498A IPC on 1 June 2023", TODAY))


@pytest.mark.parametrize(("question", "court"), [
    ("When can High Court quash an FIR", None), ("can the high court grant bail", None), ("judgments under the SC and ST Act", None),
    ("rulings of the High Court of Judicature at Bombay", "High Court of Bombay"), ("punjab & haryana high court on bail", "High Court of Punjab and Haryana"),
    ("Delhi HC on bail", "High Court of Delhi"), ("SC on bail", "Supreme Court of India"),
])
def test_only_real_courts_are_read(question, court):
    assert read_entities(question, TODAY).court == court


def test_words_in_the_scripts_of_india_are_words():
    assert len(read_entities("BNS 103 में क्या हत्या के प्रयास की सजा भी है", TODAY).words) >= 5
