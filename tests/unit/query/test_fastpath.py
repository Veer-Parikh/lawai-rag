from __future__ import annotations

from datetime import date

import pytest

from bharat_law.core.config import RetrievalSettings
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.entities import read_entities
from bharat_law.query.fastpath import asks_for_more, fast_answer
from bharat_law.query.intent import by_rules
from bharat_law.query.types import QueryPlan
from bharat_law.retrieval.evidence import CrosswalkIndex
from bharat_law.retrieval.rerank import RERANKERS
from bharat_law.retrieval.types import SearchFilters
from tests.unit.retrieval.conftest import ACT, NEW, OLD, Library

TODAY = date(2026, 12, 22)
SPEC = RERANKERS["ms-marco-MiniLM-L-6-v2"]
GAZETTE = {**NEW, "authority": "gazette"}


@pytest.fixture(scope="module")
def laws(tmp_path_factory):
    lib = Library(tmp_path_factory.mktemp("laws") / "v1.sqlite3")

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
    add("BNS", "106", {"(1)": "(1) Rash act.", "(2)": "(2) Escapes (a) without reporting it or (b) by force."}, "Negligence")
    add("BNS", "111", "Organised crime means any continuing unlawful activity.", "Organised crime")
    add("BNS", "318", "Whoever cheats shall be punished.", "Cheating")
    add("BNS", "64", "Whoever commits rape.", "Rape")
    add("BNS", "65", {"(1)": "Woman under sixteen.", "(2)": "Woman under twelve."}, "Rape, certain cases")
    add("BNS", "70", "Gang rape.", "Gang rape")
    add("IPC", "161", "Public servant taking gratification.] Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31. STATE AMENDMENT Kerala.",
        "Omitted")
    add("IPC", "489B", "Whoever sells or uses as genuine any forged currency-note.", "Using forged notes")
    add("IPC", "160", "Whoever commits an affray. 1. Subs. by Act 26 of 1955, s. 117. STATE AMENDMENT Assam.", "Affray")
    add("IPC", "467", "Whoever forges a valuable security.", "Forgery of valuable security")
    add("IPC", "384", "Whoever commits extortion shall be punished.", "Punishment for extortion")
    for number in ("337", "338", "339", "340", "341"):
        add("BNS", number, f"Whoever forges a document of kind {number}.", "Forgery")
    add("BNS", "194", {"(1)": "(1) When two persons fight.", "(2)": "(2) Whoever commits an affray."}, "Affray")
    add("BNS", "308", {"(1)": "(1) Whoever puts any person in fear commits extortion.", "(2)": "(2) Punishment."}, "Extortion")
    lib.add("indiacode:it", "act:it-act-2000:s66A", "Offensive messages, etc.]– Omitted by the Jan Vishwas Act, 2023 (18 of 2023), s. 2 (w.e.f. 30-11-2023).",
            {"tier": "t1", "authority": "india_code", "act_code": "it-act-2000", "section": "66A", "text_as_of": "2026-12-22"}, "Section 66A")
    lib.add("indiacode:it", "act:it-act-2000:s66", "Computer related offences.",
            {"tier": "t1", "authority": "india_code", "act_code": "it-act-2000", "section": "66", "text_as_of": "2026-12-22"}, "Section 66")
    add("BNS", "358", "The Indian Penal Code is hereby repealed.", "Repeal and savings")
    add("BNS", "400", "No row in the table.", "Invented")
    add("BNS", "1", "Short title, commencement.", "Short title")
    add("IPC", "379A", "Whoever forcibly seizes any property commits snatching.", "Snatching", inserted_later=True, effective_from=None)
    add("BNS", "152", "Whoever excites secession or armed rebellion.", "Acts endangering sovereignty")
    add("BNSS", "1", "Short title, extent and commencement.", "Short title")
    add("BNSS", "35", "When police may arrest without warrant.", "Arrest without warrant")
    add("CrPC", "41A", "Notice of appearance before police officer.", "Notice of appearance")
    add("IPC", "498", "Enticing or taking away a married woman.", "Enticing")
    add("IPC", "34", "Acts done by several persons in furtherance of common intention.", "Common intention")
    lib.add("indiacode:constitution", "act:COI:a19", {"(1)": "(1) All citizens shall have the right (e) to reside and settle; and [(f)* * * * *] (g) to practise."},
            {"tier": "t1", "authority": "india_code", "act_code": "COI", "section": "19", "text_as_of": "2026-12-22"}, "Article 19")
    lib.add("indiacode:constitution", "act:COI:a124A", "There shall be a Commission. This amendment has been struck down by the Supreme Court in a case of 2015.",
            {"tier": "t1", "authority": "india_code", "act_code": "COI", "section": "124A", "text_as_of": "2026-12-22"}, "Article 124A")
    lib.add("gazette:so-850e-bns-commencement", "doc:gazette:so-850e-bns-commencement:p1", "appoints the 1st day of July, 2024",
            {**ACT, "authority": "gazette", "doc_type": "notification"})
    lib.add("indiacode:constitution", "act:COI:a21", "No person shall be deprived of his life.",
            {"tier": "t1", "authority": "india_code", "act_code": "COI", "section": "21", "text_as_of": "2026-12-22"}, "Article 21")
    add("BNS", "3", "(1) Definitions bind throughout. (5) When a criminal act is done by several persons in furtherance of common intention, each is liable.",
        "General explanations")
    add("IPC", "39", "A person causes an effect voluntarily. STATE AMENDMENT Assam In section 39 of the Code add snatching.", "Voluntarily")
    add("BNS", "2", "(1) Act means a series of acts. (33) Voluntarily means intending to cause it.", "Definitions")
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
        _ask.plan = plan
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


@pytest.mark.parametrize(("question", "as_of", "more"), [
    ("Section 302 IPC", None, False), ("302 ipc full text", None, False), ("Section 302 IPC", "2010-01-01", False),
    ("what is section 302 ipc", None, True), ("section 302 ipc punishment", None, True), ("Section 302 IPC punishment", "2010-01-01", True),
    ("explain section 302 ipc", None, True), ("section 302 ipc murder", None, True), ("is section 302 ipc still valid", None, False),
    ("is section 302 ipc in force", None, False), ("is murder under section 302 ipc repealed", None, False), ("was adultery under section 497 ipc struck down", None, False),
    ("which section replaced 302 ipc", None, False), ("BNS equivalent of section 302 IPC murder", None, False),
    ("compare section 302 ipc and section 103 bns", None, False), ("difference between section 302 ipc and section 304 ipc", None, True),
])
def test_whether_the_records_answer_the_whole_question(ask, question, as_of, more):
    """The records know the status of a section, what took its place and which words changed. What it says has to be read."""
    fast = ask(question, as_of)
    assert fast is not None and asks_for_more(ask.plan, fast.answer) == more


def test_the_proofs_that_are_not_shown_come_along(ask):
    fast = ask("Section 302 IPC")
    assert "The Indian Penal Code is hereby repealed." in fast.proofs["act:BNS:s358"].text and "act:BNS:s358" not in shown(fast)
    assert "act:IPC:s302" not in fast.proofs  # it is shown
    notice = ask("What does BNS 103 say?").proofs["Notification S.O. 850(E), 23 February 2024"]
    assert notice.doc_id == "gazette:so-850e-bns-commencement" and "1st day of July, 2024" in notice.text


def test_a_repealed_section_comes_with_its_successor(ask):
    fast = ask("Section 302 IPC")
    assert shown(fast) == ["act:IPC:s302", "act:BNS:s103"]
    assert "repealed on 1 July 2024 by BNS, section 358" in said(fast)
    assert "BNS s. 103(1)" in said(fast) and "not been verified" in said(fast)


def test_an_act_without_dated_versions_is_not_called_in_force(ask):
    fast = ask("Article 21 of the Constitution")
    assert "in force" not in said(fast).replace("in force on another date", "")
    assert "copy was downloaded on 22 December 2026" in said(fast)  # not: as published on that day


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
    ("Is IPC 302 still in force?", None, "IPC s. 302 is not in force today (22 December 2026): it was repealed on 1 July 2024", "MEDIUM"),  # names the new section, from the unverified table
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
    assert "was repealed on 1 July 2024 by BNS, section 358" in said(old) and "act:BNS:s358" in shown(old)
    assert "things done before it" in said(old)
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
    assert {"act:BNS:s64", "act:BNS:s65"} <= set(shown(fast)) and "act:BNS:s70" not in shown(fast)  # 70 is gang rape: IPC 376D
    only = ask("BNS equivalent of 376(3) IPC")
    assert "act:BNS:s65" in shown(only) and "act:BNS:s70" not in shown(only)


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
    assert "mapping" not in said(fast)


def test_comparing_ideas_needs_the_search(ask):
    assert ask("difference between murder and culpable homicide") is None


def test_same_wording(ask):
    assert "same wording" in said(ask("compare IPC 304 and BNS 105"))


# -- found by the review: never say more than the records do ----------------------------------------------------------------------

@pytest.mark.parametrize("question", ["old section for BNS 111", "BNS equivalent of 124A IPC", "new section for 497 IPC"])
def test_a_gap_in_the_mapping_table_is_not_presented_as_a_gap_in_the_law(ask, question):
    assert ask(question) is None  # the table is a training document: BNS 152 is "new" there, and many call it the new section 124A


def test_a_section_repealed_long_ago_is_not_said_to_be_repealed_in_2024(ask):
    fast = ask("Section 161 IPC")
    assert "2024" not in said(fast).replace("22 December 2026", "") and "Prevention of Corruption Act, 1988" in said(fast)
    assert "STATE AMENDMENT" not in said(fast) and "not in force today" in said(fast)
    dated = ask("Was IPC 161 in force on 1 January 2010?")
    assert "was in force" not in said(dated).replace("Whether IPC s. 161 was in force", "") and "not established" in said(dated)
    assert dated.gate.tier == "MEDIUM"


def test_a_clause_may_be_younger_than_its_section(ask):
    fast = ask("Was IPC 376(3) in force on 1 January 2015?")
    assert "IPC s. 376(3) was in force" not in said(fast) and "IPC s. 376 was in force on 1 January 2015" in said(fast)
    assert "clause (3)" in said(fast) and fast.gate.tier == "MEDIUM"


def test_a_clause_that_does_not_exist_has_no_status(ask):
    assert ask("BNS 103(7)") is None


def test_a_part_of_a_clause_that_never_commenced(ask):
    fast = ask("BNS 106(2)(b)")
    assert "has not been brought into force" in said(fast) and "is in force" not in said(fast)
    assert any("106(2)" in reason for reason in fast.gate.reasons)  # not "BNS s. 106 has not been brought into force"


def test_a_clause_that_never_commenced_is_said_for_earlier_days_too(ask):
    assert "has not been brought into force" in said(ask("Was BNS 106(2) in force on 1 January 2024?"))


@pytest.mark.parametrize("question", [
    "Is adultery still an offence under the BNS?", "Is sedition still a crime under the BNS?", "Is the BNS constitutional?",
    "punishment for theft before the BNS came into force", "Was the IPC in force in Kashmir on 1 January 2015?",
    "Is attempted suicide abolished in the BNS?",
])
def test_a_topic_is_not_answered_with_the_status_of_the_whole_act(ask, question):
    assert ask(question) is None


def test_both_ends_of_a_repealed_act(ask):
    text = said(ask("When did the IPC come into force?"))
    assert "came into force on 1 January 1862" in text and "repealed on 1 July 2024" in text


def test_a_repealed_section_still_matters_for_old_offences(ask):
    assert "savings for things done before" in said(ask("Section 302 IPC"))
    assert ask("Does IPC 302 still apply to old offences?") is None
    assert ask("Is an FIR under IPC 420 valid now?") is None


@pytest.mark.parametrize("question", [
    "difference between BNS 103(1) and 103(2)",  # two clauses of one section
    "difference between IPC 302 and 304 bail conditions for women",
    "how did section 302 IPC change in 2018",  # an amendment, not the new law
    "compare IPC 302 and BNS 103 on 1 June 2020",
])
def test_comparisons_that_ask_for_something_else(ask, question):
    assert ask(question) is None


def test_a_comparison_filtered_by_a_date_is_searched(ask):
    assert ask("IPC 302 vs BNS 103", as_of="2020-01-01") is None


def test_same_as_is_a_comparison(ask):
    assert ask("is IPC 420 same as BNS 318").answer.kind == "compare"


def test_footnotes_are_not_shown_as_changed_law(ask):
    fast = ask("IPC 160 vs BNS 194(2)")
    assert fast.answer.diff == () and "footnotes" in said(fast)


def test_the_status_of_an_act_without_dated_versions(ask):
    omitted = ask("Is section 66A IT Act in force?")
    assert "not in force" in said(omitted) and "Jan Vishwas Act, 2023" in said(omitted) and "30-11-2023" in said(omitted)
    other = ask("Is section 66 IT Act in force?")
    assert other.gate.tier == "MEDIUM" and "is in force" not in said(other)


def test_every_repealed_section_gets_its_mapping(ask):
    text = said(ask("section 302, 304, 376 and 420 IPC"))
    for section in ("302", "304", "376(1)", "420"):
        assert f"IPC s. {section} corresponds to" in text


def test_words_in_another_script_are_not_ignored(ask):
    assert ask("BNS 103 में क्या हत्या के प्रयास की सजा भी है") is None


def test_a_reference_that_is_not_clear_is_searched(ask):
    assert ask("ipc 498 a punishment") is None


def test_a_group_of_sections_in_the_table_is_not_split_into_pairs(ask):
    """The table maps "466-467, 474, 470-473" to "337-341": it does not say that 467 became 338."""
    fast = ask("BNS equivalent of 467 IPC")
    [statement] = fast.answer.statements
    assert "does not say which" in statement.text and "BNS s. 337, 338, 339, 340, 341" in statement.text and "corresponds to" not in statement.text
    assert fast.gate.tier == "MEDIUM" and len(statement.sources) == 7
    side_by_side = ask("IPC 467 vs BNS 338")
    assert side_by_side.answer.diff == () and "BNS s. 337, 338" in said(side_by_side)
    assert "mapping table" not in said(ask("difference between IPC 302 and IPC 304"))  # it is not about two sections of one Act


def test_sections_clubbed_into_one(ask):
    assert "BNS s. 308 corresponds to IPC s. 384" in said(ask("old section for BNS 308"))


# -- the second review: an instant answer accounts for every part of the question ---------------------------------------------------------

@pytest.mark.parametrize("question", [
    "was BNS 103 in force in Q1 2024",
    "was BNS 103 in force 2023",
    "is section 498aIPC in force, IPC",
    "is IPC 302 or 103 BNS in force",
    "section 34 of IPC and CrPC",  # the CrPC has one too
    "IPC 302 equivalent in POCSO",
    "is the CrPC 1898 in force",
    "is section 302 IPC 1850 in force",
    "BNS section 302 IPC equivalent",
    "article 19(1)(f)",  # omitted in the copy
    "is BNS 106(2)(2)(2) in force",
])
def test_what_is_not_accounted_for_goes_to_the_search(ask, question):
    assert ask(question) is None


def test_a_number_in_another_form_is_the_section_not_the_act(ask):
    for question in ("was IPC no. 497 in force on 1 January 2020", "was ipc497 in force on 1 January 2020"):
        assert "struck down" in said(ask(question)), question
    both = said(ask("were IPC 497-498 in force on 1 January 2020"))
    assert "IPC s. 497 was struck down" in both and "IPC s. 498 was in force" in both


def test_a_sub_section_in_words_is_not_a_section(ask):
    assert "BNS s. 65(1)" in said(ask("which BNS section corresponds to section 376 sub-section 3 IPC"))
    fast = ask("is BNS 106 sub-section 2 in force")
    assert "BNS s. 106(2) has not been brought into force" in said(fast) and shown(fast) == ["act:BNS:s106"]


def test_the_new_act_named_first(ask):
    assert "IPC s. 302 corresponds to BNS s. 103(1)" in said(ask("In the BNS, section 302 IPC is replaced by which section?"))


def test_the_bnss_commencement_has_its_exception(ask):
    text = said(ask("when did the BNSS come into force"))
    assert "1 July 2024, except" in text and "First Schedule" in text and "106(2)" in text
    assert "First Schedule" not in said(ask("when did the BNS come into force"))


def test_a_line_from_the_unverified_table_caps_the_verdict(ask):
    for question in ("IPC 302", "is IPC 420 now BNS 318"):
        fast = ask(question)
        assert fast.gate.tier == "MEDIUM" and "not been verified" in " ".join(fast.gate.reasons), question
    assert ask("BNS 103").gate.tier == "HIGH"


def test_no_row_in_the_table_is_not_a_finding(ask):
    fast = ask("CrPC 41A vs BNSS 35")
    assert fast.gate.tier == "MEDIUM" and "no row" in said(fast) and "does not relate" not in said(fast)


def test_the_corrected_rows_of_the_table(ask):
    assert "BNS s. 70" not in said(ask("IPC 376"))


def test_a_footnote_about_a_court_is_not_passed_over(ask):
    fast = ask("article 124A")
    assert fast.gate.tier == "MEDIUM" and "struck down" in said(fast) + " ".join(fast.gate.reasons)


# -- found by replaying the questions of both reviews ---------------------------------------------------------------------------------------

def test_an_old_and_a_new_section_together_are_a_question_about_their_relation(ask):
    fast = ask("is BNS 152 the new IPC 124A")
    assert fast.gate.tier == "MEDIUM" and "no row" in said(fast)
    other = said(ask("is IPC 420 now BNS 105"))
    assert "no row for IPC s. 420 and BNS s. 105" in other and "IPC s. 420 corresponds to BNS s. 318" in other


@pytest.mark.parametrize("question", ["is section 124A IPC still a crime", "is IPC 302 still an offence", "is section 497 IPC still punishable"])
def test_whether_something_is_a_crime_is_more_than_the_status_of_an_old_section(ask, question):
    assert ask(question) is None


def test_the_list_of_rulings_is_not_complete(ask):
    fast = ask("was IPC 124A struck down")
    assert fast.gate.tier == "MEDIUM" and "ruling" in " ".join(fast.gate.reasons)
    assert "ruling" not in " ".join(ask("was IPC 497 struck down").gate.reasons)


def test_an_earlier_act_may_have_applied_before_ours(ask):
    fast = ask("was the IPC in force in 1850")
    assert fast.gate.tier == "MEDIUM" and "earlier" in " ".join(fast.gate.reasons)
    assert ask("was the BNS in force on 25 December 2023").gate.tier == "HIGH"  # its predecessor is known


def test_a_section_with_a_letter_that_the_table_does_not_know_may_be_of_one_state(ask):
    fast = ask("IPC 379A")
    assert fast.gate.tier == "MEDIUM" and "one State" in " ".join(fast.gate.reasons)
    assert "one State" not in " ".join(ask("IPC 302").gate.reasons)


def test_a_statement_about_a_clause_points_to_the_clause(ask):
    fast = ask("Is BNS 106(1) in force?")
    assert fast.answer.statements[0].sources[0] == "act:BNS:s106(1)" and fast.evidence[0].about == ("act:BNS:s106(1)",)


def test_a_clause_is_compared_even_if_it_has_no_chunk_of_its_own(ask):
    fast = ask("IPC 34 vs BNS 3(5)")
    assert "criminal act" in " ".join(p.text for p in fast.answer.diff) and "Definitions" not in " ".join(p.text for p in fast.answer.diff)


def test_a_clause_that_cannot_be_told_apart_is_not_compared(ask):
    fast = ask("IPC 376(3) vs BNS 65(1)")  # neither copy prints the numbers
    assert not fast.answer.diff and "not compared word by word" in said(fast)
