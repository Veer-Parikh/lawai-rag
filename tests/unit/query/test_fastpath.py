from __future__ import annotations

from datetime import date

import pytest

from bharat_law.core.config import RetrievalSettings
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.entities import read_entities
from bharat_law.query.fastpath import fast_answer
from bharat_law.query.intent import by_rules
from bharat_law.query.types import QueryPlan
from bharat_law.retrieval.evidence import CrosswalkIndex
from bharat_law.retrieval.rerank import RERANKERS
from bharat_law.retrieval.types import SearchFilters
from tests.unit.retrieval.conftest import ACT, NEW, OLD, Library

TODAY = date(2026, 12, 22)
SPEC = RERANKERS["ms-marco-MiniLM-L-6-v2"]
GAZETTE = {**NEW, "authority": "gazette"}


@pytest.fixture
def laws(tmp_path):
    lib = Library(tmp_path / "v1.sqlite3")

    def add(code: str, number: str, clauses, title: str, **extra):
        payload = {**(GAZETTE if code in ("BNS", "BNSS", "BSA") else {**OLD, "text_as_of": "2024-06-30"}), "act_code": code, "section": number}
        lib.add(f"copy:{code}", f"act:{code}:s{number}", clauses, {**payload, **extra}, f"Section {number}. {title}")

    add("IPC", "302", "Whoever commits murder shall be punished with death, or [imprisonment for life].", "Punishment for murder")
    add("IPC", "304", "Whoever commits culpable homicide not amounting to murder shall be punished.", "Culpable homicide")
    add("IPC", "420", "Whoever cheats and thereby dishonestly induces delivery of property.", "Cheating")
    add("IPC", "376", {"(1)": "Whoever commits rape.", "(3)": "Of a woman under sixteen."}, "Rape")
    add("IPC", "497", "Whoever has sexual intercourse with the wife of another man commits adultery.", "Adultery")
    add("IPC", "124A", "Whoever excites disaffection.", "Sedition", inserted_later=True, effective_from=None)
    add("BNS", "103", {"(1)": "(1) Whoever commits murder shall be punished with death or imprisonment for life and fine.",
                       "(2)": "(2) When a group of five or more persons commits murder."}, "Punishment for murder")
    add("BNS", "105", "Whoever commits culpable homicide not amounting to murder shall be punished.", "Culpable homicide")
    add("BNS", "106", {"(1)": "(1) Rash act.", "(2)": "(2) Escapes without reporting it."}, "Negligence")
    add("BNS", "111", "Organised crime means any continuing unlawful activity.", "Organised crime")
    add("BNS", "318", "Whoever cheats shall be punished.", "Cheating")
    add("BNS", "64", "Whoever commits rape.", "Rape")
    add("BNS", "65", {"(1)": "Woman under sixteen.", "(2)": "Woman under twelve."}, "Rape, certain cases")
    add("BNS", "70", "Gang rape.", "Gang rape")
    add("BNS", "358", "The Indian Penal Code is hereby repealed.", "Repeal and savings")
    add("BNS", "400", "No row in the table.", "Invented")
    add("BNS", "1", "Short title, commencement.", "Short title")
    lib.add("gazette:so-850e-bns-commencement", "doc:gazette:so-850e-bns-commencement:p1", "appoints the 1st day of July, 2024",
            {**ACT, "authority": "gazette", "doc_type": "notification"})
    lib.add("indiacode:constitution", "act:COI:a21", "No person shall be deprived of his life.",
            {"tier": "t1", "authority": "india_code", "act_code": "COI", "section": "21", "text_as_of": "2026-12-22"}, "Article 21")
    yield lib
    lib.store.close()


@pytest.fixture(scope="module")
def mapping():
    return CrosswalkIndex(CrosswalkStore(":memory:").all())


@pytest.fixture
def ask(laws, mapping):
    def _ask(question: str, as_of: str | None = None, **filters):
        entities = read_entities(question, TODAY)
        given = SearchFilters(as_of=as_of or entities.dates.as_of(TODAY)[0], **filters)
        intent = by_rules(entities, question, given, has_history=False)
        plan = QueryPlan(raw_hash="x", text=question, cited=entities.provisions, unknown_act=entities.unknown_act, filters=given,
                         intent=intent, entities=entities)
        return fast_answer(plan, laws.store, mapping, RetrievalSettings(), spec=SPEC, today=TODAY)
    return _ask


def said(fast) -> str:
    return " ".join(s.text for s in fast.answer.statements)


def shown(fast) -> list[str]:
    return [e.anchor for e in fast.evidence]


# -- one section ---------------------------------------------------------------------------------------------------------------

def test_a_section_in_force(ask):
    fast = ask("What does BNS 103 say?")
    assert fast.answer.kind == "exact_lookup" and fast.gate.tier == "HIGH"
    assert shown(fast) == ["act:BNS:s103"]
    assert "BNS s. 103 is in force today (22 December 2026)" in said(fast)
    assert all(s.sources for s in fast.answer.statements)


def test_a_repealed_section_comes_with_its_successor(ask):
    fast = ask("Section 302 IPC")
    assert shown(fast) == ["act:IPC:s302", "act:BNS:s103"]
    assert "repealed on 1 July 2024 by BNS, section 358" in said(fast)
    assert "BNS s. 103(1)" in said(fast) and "not been verified" in said(fast)


def test_an_act_without_dated_versions_is_not_called_in_force(ask):
    fast = ask("Article 21 of the Constitution")
    assert "in force" not in said(fast).replace("in force on another date", "")
    assert "as published on 22 December 2026" in said(fast)


@pytest.mark.parametrize("question", [
    "Section 999 IPC",  # no such section
    "section 302 IPC parole",  # the section never mentions parole
    "Section 37 NDPS Act",  # an Act without text here
    "section 302",  # which Act?
])
def test_when_unsure_the_search_decides(ask, question):
    assert ask(question) is None


def test_filters_other_than_the_date_belong_to_the_search(ask):
    assert ask("Section 302 IPC", tiers=("t3",)) is None


def test_words_are_compared_by_their_stem(ask):
    assert ask("section 420 cheating ipc") is not None
    assert ask("BNS 103 murders") is not None


# -- on a date ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("question", "as_of", "phrase", "tier"), [
    ("Was IPC 302 in force on 1 June 2024?", None, "IPC s. 302 was in force on 1 June 2024", "MEDIUM"),  # the wording is that of 30 June
    ("Is IPC 302 still in force?", None, "IPC s. 302 is not in force today (22 December 2026): it was repealed on 1 July 2024", "HIGH"),
    ("section 302 IPC", "2025-01-01", "IPC s. 302 was repealed on 1 July 2024", "MEDIUM"),
    ("BNS 103", "2020-01-01", "BNS s. 103 was not in force before 1 July 2024", "LOW"),
    ("Is BNS 106(2) in force?", None, "BNS s. 106(2) has not been brought into force", "MEDIUM"),
    ("Is BNS 106 in force?", None, "except BNS s. 106(2)", "HIGH"),
    ("Is BNS 106(1) in force?", None, "BNS s. 106(1) is in force today", "HIGH"),
    ("Is section 497 IPC still valid on 1 January 2020?", None, "struck down by the Supreme Court on 27 September 2018", "MEDIUM"),
    ("section 124A IPC on 1 June 2020", None, "not established", "MEDIUM"),
])
def test_status_on_a_day(ask, question, as_of, phrase, tier):
    fast = ask(question, as_of)
    assert fast.answer.kind == "temporal_status"
    assert phrase in said(fast)
    assert fast.gate.tier == tier


def test_before_the_bns_nothing_of_the_bns_is_shown(ask):
    assert shown(ask("BNS 103", "2020-01-01")) == []


def test_whole_acts(ask):
    old = ask("Is the IPC still in force?")
    assert "IPC was repealed on 1 July 2024 by BNS, section 358" in said(old) and "act:BNS:s358" in shown(old)
    assert "things done before the repeal" in said(old)
    new = ask("When did the BNS come into force?")
    assert "BNS came into force on 1 July 2024, except BNS s. 106(2)" in said(new)
    assert "doc:gazette:so-850e-bns-commencement:p1" in shown(new) and new.gate.tier == "HIGH"
    assert any("S.O. 850(E)" in source for s in new.answer.statements for source in s.sources)


# -- old and new ------------------------------------------------------------------------------------------------------------------

def test_from_old_to_new(ask):
    fast = ask("Which BNS section replaced section 420 IPC?")
    assert fast.answer.kind == "crosswalk"
    assert "IPC s. 420 corresponds to BNS s. 318" in said(fast)
    assert shown(fast) == ["act:IPC:s420", "act:BNS:s318"]
    assert fast.gate.tier == "MEDIUM" and "not been verified" in " ".join(fast.gate.reasons)


def test_from_new_to_old(ask):
    fast = ask("what was BNS 103(1) called in the IPC")
    assert "BNS s. 103(1) corresponds to IPC s. 302" in said(fast) and "act:IPC:s302" in shown(fast)
    assert "new" not in said(fast)  # that is sub-section (2)


def test_one_section_with_several_successors(ask):
    fast = ask("BNS equivalent of 376 IPC")
    assert {"act:BNS:s64", "act:BNS:s65", "act:BNS:s70"} <= set(shown(fast))
    only = ask("BNS equivalent of 376(3) IPC")
    assert "act:BNS:s65" in shown(only) and "act:BNS:s70" not in shown(only)


def test_sections_without_a_counterpart(ask):
    assert "no corresponding section in the new law" in said(ask("BNS equivalent of 497 IPC"))
    assert "has no predecessor" in said(ask("old section for BNS 111"))


def test_no_row_in_the_table_is_not_an_answer(ask):
    assert ask("old section for BNS 400") is None


def test_a_section_with_a_predecessor_is_not_called_new(ask):
    fast = ask("old section for BNS 1")  # the table also has a row "BNS 1: new"
    assert "BNS s. 1(1) corresponds to IPC s. 1" in said(fast) and "no predecessor" not in said(fast)


# -- side by side --------------------------------------------------------------------------------------------------------------------

def test_compare_a_section_with_its_successor(ask):
    fast = ask("IPC 302 vs BNS 103")
    assert fast.answer.kind == "compare" and shown(fast) == ["act:IPC:s302", "act:BNS:s103"]
    added = " ".join(p.text for p in fast.answer.diff if p.op == "added")
    assert "fine" in added and "group" not in added  # compared with 103(1), the part that corresponds
    assert "IPC s. 302 corresponds to BNS s. 103(1)" in said(fast)


def test_one_section_is_enough_when_the_table_has_the_other(ask):
    assert shown(ask("what changed in section 420 IPC")) == ["act:IPC:s420", "act:BNS:s318"]


def test_unrelated_sections_are_shown_without_a_diff(ask):
    fast = ask("difference between 302 and 304 IPC")
    assert shown(fast) == ["act:IPC:s302", "act:IPC:s304"] and fast.answer.diff == ()
    assert "does not relate" in said(fast)


def test_comparing_ideas_needs_the_search(ask):
    assert ask("difference between murder and culpable homicide") is None


def test_same_wording(ask):
    assert "same wording" in said(ask("compare IPC 304 and BNS 105"))
