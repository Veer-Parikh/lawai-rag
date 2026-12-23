"""What may share an answer, and what never may."""
from __future__ import annotations

import asyncio
from dataclasses import fields, replace
from datetime import date
from importlib.resources import files

import numpy as np
import pytest
import yaml

from bharat_law.cache.keys import NOT_IN_KEY, code_state, digest, guard_key, plan_key, wording
from bharat_law.core.config import Settings
from bharat_law.query.dates import Dates
from bharat_law.query.entities import Entities
from bharat_law.query.intent import INTENTS
from bharat_law.query.plan import Planner
from bharat_law.query.types import QueryPlan
from bharat_law.retrieval.types import SearchFilters

TODAY = date(2026, 12, 23)
PAIRS = yaml.safe_load(files("bharat_law.benchmarks").joinpath("cache_pairs.yaml").read_text(encoding="utf-8"))


def plan(question: str, filters: SearchFilters | None = None) -> QueryPlan:
    async def embed(texts):
        return [np.eye(len(INTENTS), dtype=np.float32)[4]] * len(texts)  # nothing stands out: "conceptual"
    made = Planner(Settings(_env_file=None), embed=embed, make_llm=lambda: pytest.fail("no LLM here"), today=lambda: TODAY)
    return asyncio.run(made.plan(question, filters=filters))


def test_a_digest_depends_on_every_part_and_on_where_it_ends():
    assert digest("a", "b") == digest("a", "b") and len(digest("a")) == 64
    assert len({digest("a", "b"), digest("ab"), digest("b", "a"), digest("a", "b", None), digest(("a", "b")), digest("a", ("b",))}) == 6
    assert digest(date(2020, 1, 1)) != digest(None) and digest(1) != digest("1")


@pytest.mark.parametrize(("one", "other"), [
    ("section 302 IPC", "u/s 302 I.P.C."), ("s. 302 ipc", "Sec 302 IPC"), ("Is theft bailable", "is Theft bailable"), ("is theft  bailable", "is theft\u200b bailable")])
def test_the_same_plan_has_the_same_key_however_it_was_typed(one, other):
    assert plan_key("e", plan(one)) == plan_key("e", plan(other))


def test_capital_letters_count_where_the_search_sees_a_difference():
    for one, other in (("section 304 B IPC", "section 304 b IPC"), ("Article 21 of the Constitution", "article 21 of the constitution")):
        assert plan_key("e", plan(one)) != plan_key("e", plan(other))


@pytest.mark.parametrize(("one", "other"), [
    ("section 302 IPC", "section 304 IPC"), ("section 103 IPC", "section 103 BNS"), ("section 103(1) BNS", "section 103(2) BNS"),
    ("bail on 1 June 2020", "bail on 1 July 2024"), ("Bombay High Court on bail", "Delhi High Court on bail"),
    ("is theft bailable", "is theft non-bailable"), ("Supreme Court on bail in 2019", "Supreme Court on bail in 2020")])
def test_what_differs_has_another_key_and_another_guard(one, other):
    first, second = plan(one), plan(other)
    assert plan_key("e", first) != plan_key("e", second)
    assert guard_key("e", first, "wording") != guard_key("e", second, "wording")


@pytest.mark.parametrize(("one", "other"), [
    ("punishment under section 302 IPC", "punishment under section 304 IPC"), ("bail under section 437 CrPC", "bail under section 437 BNSS"),
    ("bail on 1 June 2020", "bail on 1 July 2024"), ("Bombay High Court on bail", "Delhi High Court on bail"),
    ("Supreme Court on bail in 2019", "Supreme Court on bail in 2020"), ("what is the limit of 7 years", "what is the limit of 10 years")])
def test_the_guard_of_the_spec_already_separates_entities(one, other):
    assert guard_key("e", plan(one), "entities") != guard_key("e", plan(other), "entities")


def test_filters_and_epoch_are_part_of_every_key():
    question, day = "is theft bailable", SearchFilters(as_of=date(2020, 1, 1))
    for key in (lambda e, f: plan_key(e, plan(question, f)), lambda e, f: guard_key(e, plan(question, f), "wording"),
                lambda e, f: guard_key(e, plan(question, f), "entities")):
        assert len({key("e", SearchFilters()), key("f", SearchFilters()), key("e", day), key("e", SearchFilters(tiers=("t3",)))}) == 4


def test_every_field_is_in_the_key_or_a_known_exception():
    """A field that somebody adds later is in the key by itself. This test says which are not, and that they exist."""
    names = {f"{cls.__name__}.{f.name}" for cls in (QueryPlan, Entities, Dates) for f in fields(cls)}
    assert NOT_IN_KEY <= names
    assert NOT_IN_KEY == {"QueryPlan.raw_hash", "QueryPlan.decided_by", "QueryPlan.steps", "QueryPlan.reason", "QueryPlan.variants", "QueryPlan.passage",
                          "QueryPlan.partial", "Entities.domain", "Entities.notes", "Dates.phrases", "Dates.rest", "Dates.topic"}
    base = plan("section 302 IPC")
    assert plan_key("e", base) != plan_key("e", replace(base, doubts=("a doubt",)))
    assert plan_key("e", base) != plan_key("e", replace(base, entities=replace(base.entities, unsure=True)))


def test_no_key_shows_the_question():
    question = "is theft bailable"
    for key in (plan_key("e", plan(question)), guard_key("e", plan(question), "wording")):
        assert len(key) == 64 and int(key, 16)


@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: f"{p['a']} | {p['b']}")
def test_questions_with_another_meaning_never_share_a_guard(pair):
    same = guard_key("e", plan(pair["a"]), "wording") == guard_key("e", plan(pair["b"]), "wording")
    assert not same or pair["same"]


def test_enough_equal_questions_do_share_one():
    shared = [p for p in PAIRS if p["same"] and wording(p["a"]) == wording(p["b"])]
    assert len(shared) >= 11


@pytest.mark.parametrize(("one", "other"), [
    ("What is the punishment for theft?", "punishment for theft"), ("Please explain anticipatory bail", "explain anticipatory bail"),
    ("meaning of dying declaration", "Define a dying declaration."), ("punishment under section 302 of the IPC", "punishment under section 302 IPC"),
    ("what's theft", "what is theft"), ("What is the meaning of wrongful gain?", "definition of wrongful gain"), ("cheating under the I.P.C.", "cheating under IPC"),
    ("punishment for theft please", "punishment for theft"), ("A woman is arrested at night", "a woman is arrested at night"),
    ("\u0938\u091c\u093e \u0915\u094d\u092f\u093e \u0939\u0948\u0964", "\u0938\u091c\u093e \u0915\u094d\u092f\u093e \u0939\u0948")])
def test_wording_ignores_what_carries_no_meaning(one, other):
    assert wording(one) == wording(other) != ""


@pytest.mark.parametrize(("one", "other"), [
    ("wife kills", "kills wife"), ("bailable", "non-bailable"), ("damages for hurt", "damage for hurt"), ("what if a wife kills", "wife kills"),
    ("offences with < 7 years", "offences with > 7 years"), ("\u0915\u093f", "\u0915\u0940"), ("can police arrest", "can't police arrest"),
    ("consent of a minor", "consent for a minor"), ("who can arrest", "can arrest"), ("A few offences are bailable", "few offences are bailable"),
    ("a hospital charges for a test", "hospital charge for a test"), ("explain", "define"),
    ("if b kills a while asleep is it murder", "if b kills while asleep is it murder"),  # "a" is a person here
    ("a guard in the charge of prisoners is killed", "a guard in charge of prisoners is killed"),
    ("does a number of witnesses matter", "does number of witnesses matter"),
    ("is 304 a bailable", "is 304 bailable"), ("section 498 a bail", "section 498 bail"),  # 304A and 498A, as many people type them
    ("warrant a gaya hai", "warrant gaya hai"), ("ghar me log the", "ghar me log"),  # Hindi: "has come", "were"
    ("can a journalist go to the jail", "can a journalist go to jail"), ("showing a child pornography", "showing child pornography"),
    ("a beating father punishment", "beating father punishment"), ("the accused husband of cruelty", "accused husband of cruelty"),  # who does it to whom
    ("a minor hurt by a teacher", "minor hurt by a teacher"), ("an open case against a judge", "open case against a judge"),
    ("what is A summary report", "what is summary report"), ("define A summary", "define the summary"),  # police reports are of class A, B or C
    ("give me copy of fir free of cost", "copy of fir free of cost"), ("explain the charge to the accused", "what is the charge to the accused"),  # found other sections
    ("definition of assault on a public servant", "assault on a public servant"), ("tell me the reason of my arrest", "reason of my arrest")])
def test_wording_keeps_what_does(one, other):
    """An article may only be missing right after "what is" or "define". The labelled pairs of the benchmark have many more."""
    assert wording(one) != wording(other)


def test_the_code_is_part_of_the_epoch():
    assert len(code_state()) == 64 and code_state() == code_state()
