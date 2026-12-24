from __future__ import annotations

from datetime import date

import pytest

from bharat_law.core.config import RetrievalSettings
from bharat_law.retrieval.evidence import build_evidence
from bharat_law.retrieval.law_places import CitedLaw, LawSignals
from bharat_law.retrieval.types import SearchFilters
from tests.unit.retrieval.conftest import NEW, OLD

TODAY = date(2026, 12, 22)


@pytest.fixture
def build(library, crosswalk):
    def run(*candidates, whole=False, **options):
        collected = collect(*candidates, **options)
        return collected if whole else collected.evidence

    def collect(*candidates, filters=None, cited=(), min_score=0.0, **options):
        return build_evidence(list(candidates), library.store, crosswalk, filters or SearchFilters(), RetrievalSettings(),
                              cited=cited, today=TODAY, min_score=min_score, **options)
    return run


def test_children_become_their_section_once(build, library):
    evidence = build(library.found("gazette:bns|act:BNS:s103(2)", .9), library.found("gazette:bns|act:BNS:s103(1)", .8))
    assert [e.anchor for e in evidence] == ["act:BNS:s103"]
    assert evidence[0].text.startswith("Whoever commits murder") and "group" in evidence[0].text
    assert evidence[0].score == .9
    assert evidence[0].matched == ("act:BNS:s103(2)", "act:BNS:s103(1)")


def test_the_gazette_copy_is_preferred_and_the_other_named(build, library):
    evidence = build(library.found("indiacode:BNS|act:BNS:s103(1)"))
    assert (evidence[0].doc_id, evidence[0].authority) == ("gazette:bns", "gazette")
    assert evidence[0].also_in == ("indiacode:BNS",)


def test_the_preferred_copy_must_pass_the_users_filter(build, library):
    only = SearchFilters(authorities=("india_code",))
    assert build(library.found("indiacode:BNS|act:BNS:s103(1)"), filters=only)[0].doc_id == "indiacode:BNS"


def test_a_repealed_section_is_labelled_and_brings_its_successor(build, library):
    old, new = build(library.found("indiacode:IPC|act:IPC:s302"))
    assert (old.anchor, old.status) == ("act:IPC:s302", "repealed")
    assert any("2024-07-01" in n for n in old.notes)
    assert any("BNS s. 103(1)" in n and "not verified" in n for n in old.notes)
    assert (new.anchor, new.status, new.relation, new.score) == ("act:BNS:s103", "in_force", "successor", None)


def test_a_filter_keeps_the_successors_text_out_but_not_its_name(build, library):
    evidence = build(library.found("indiacode:IPC|act:IPC:s302"), filters=SearchFilters(act_codes=("IPC",)))
    assert [e.anchor for e in evidence] == ["act:IPC:s302"]
    assert any("BNS s. 103(1)" in n for n in evidence[0].notes)


def test_on_an_earlier_date_the_old_section_is_in_force(build, library):
    evidence = build(library.found("indiacode:IPC|act:IPC:s302"), filters=SearchFilters(as_of=date(2020, 1, 1)))
    assert [(e.anchor, e.status) for e in evidence] == [("act:IPC:s302", "in_force")]


def test_a_later_insertion_is_undated_while_its_act_was_in_force(build, library):
    found = library.found("indiacode:IPC|act:IPC:s498A")
    evidence = build(found, filters=SearchFilters(as_of=date(2020, 1, 1)))
    assert evidence[0].status == "undated" and any("date" in n for n in evidence[0].notes)
    assert build(found)[0].status == "repealed"  # today that is certain


def test_a_clause_that_never_commenced(build, library):
    whole = build(library.found("gazette:bns|act:BNS:s106(1)"))[0]
    assert whole.status == "partly_in_force" and any("106(2)" in n for n in whole.notes)
    assert build(library.found("gazette:bns|act:BNS:s106(2)"))[0].status == "not_in_force"


def test_text_without_a_dated_history_says_so(build, library):
    coi = build(library.found("indiacode:constitution|act:COI:a21"))[0]
    assert coi.status == "consolidated_text" and any("2026-12-22" in n for n in coi.notes)
    assert build(library.found("lci:1|doc:lci:1:p1"))[0].status == "explanatory"


def test_a_judgment_on_the_old_law_names_the_new_section(build, library):
    case = build(library.found("sc:1|sc:1:p4"), cited=("act:IPC:s302",))[-1]  # after the section itself
    assert case.status == "judgment"
    assert case.notes[0].startswith("Cites IPC s. 302, now BNS s. 103(1)")


def test_a_judgment_on_the_code_of_1898_says_so(build, library):
    code = "He was examined under Section 342 of the Code of Criminal Procedure."
    for name, decided, text in (("old", "1974-03-31", code), ("new", "1974-04-01", code), ("other", "1965-03-04", "Section 302 IPC"), ("undated", None, code)):
        library.add(f"sc:{name}", f"sc:{name}:p1", text, {"tier": "t3", "authority": "judgment", "decision_date": decided})
    noted = {name: any("Code of 1898" in n for n in build(library.found(f"sc:{name}|sc:{name}:p1"))[0].notes) for name in ("old", "new", "other", "undated")}
    assert noted == {"old": True, "new": False, "other": False, "undated": False}


def test_weak_matches_are_left_out_when_there_is_a_strong_one(build, library):
    strong, weak = library.found("gazette:bns|act:BNS:s103(1)", .97), library.found("lci:1|doc:lci:1:p1", .01)
    assert [e.anchor for e in build(strong, weak, min_score=.5)] == ["act:BNS:s103"]
    assert [e.anchor for e in build(weak, min_score=.5)] == ["doc:lci:1:p1"]  # the gate decides about this one


def test_successors_do_not_push_out_other_matches(library, crosswalk):
    candidates = [library.found(f"indiacode:IPC|act:IPC:s{n}", s) for n, s in (("302", .9), ("304", .8), ("498A", .7), ("497", .6))]
    evidence = build_evidence(candidates, library.store, crosswalk, SearchFilters(), RetrievalSettings(max_evidence=3, max_expansions=1),
                              cited=(), today=TODAY, min_score=0).evidence
    assert [e.anchor for e in evidence if e.relation is None] == ["act:IPC:s302", "act:IPC:s304", "act:IPC:s498A"]


def test_switches(build, library):
    found = library.found("indiacode:IPC|act:IPC:s302")
    assert [e.relation for e in build(found, expand=False)] == [None]
    child = build(library.found("gazette:bns|act:BNS:s103(2)"), small_to_big=False)[0]
    assert (child.anchor, child.text) == ("act:BNS:s103(2)", "When a group acts!")


def test_a_named_section_comes_first_even_if_no_search_found_it(build, library):
    first, successor, case = build(library.found("sc:1|sc:1:p4"), cited=("act:IPC:s302",))
    assert (first.anchor, first.score, first.status) == ("act:IPC:s302", None, "repealed")
    assert successor.anchor == "act:BNS:s103" and case.anchor == "sc:1:p4"
    assert build(cited=("act:IPC:s999",)) == []
    assert build(cited=("act:IPC:s302",), exact=False) == []


def test_a_named_section_keeps_the_score_of_the_match(build, library):
    items = build(library.found("indiacode:IPC|act:IPC:s304", .003), cited=("act:IPC:s304",), min_score=.5)
    assert [(e.anchor, e.score) for e in items if e.relation is None] == [("act:IPC:s304", .003)]


def test_weak_matches_do_not_accompany_a_named_section(build, library):
    items = build(library.found("lci:1|doc:lci:1:p1", .01), cited=("act:IPC:s304",), min_score=.5)
    assert "doc:lci:1:p1" not in [e.anchor for e in items]


def test_a_named_section_repealed_by_then_is_explained_and_its_successor_shown(build):
    found = build(filters=SearchFilters(as_of=date(2025, 1, 1)), cited=("act:IPC:s302",), whole=True)
    assert [(e.anchor, e.relation, e.successor_of) for e in found.evidence] == [
        ("act:BNS:s103", "successor", "act:IPC:s302")]
    assert "repealed on 2024-07-01" in found.absent["act:IPC:s302"]


def test_a_named_section_that_other_filters_exclude_is_explained(build):
    found = build(filters=SearchFilters(as_of=date(2020, 1, 1)), cited=("act:BNS:s103",), whole=True)
    assert found.evidence == [] and "not in force before 2024-07-01" in found.absent["act:BNS:s103"]
    found = build(filters=SearchFilters(tiers=("t3",)), cited=("act:BNS:s103",), whole=True)
    assert "filters" in found.absent["act:BNS:s103"]
    assert build(cited=("act:IPC:s999",), whole=True).absent == {}


def test_every_named_section_comes_before_any_successor(build):
    cited = ("act:IPC:s302", "act:IPC:s304", "act:IPC:s497", "act:BNS:s103", "act:BNS:s106")
    assert [e.anchor for e in build(cited=cited)] == list(cited)
    more = build(cited=(*cited, "act:COI:a21"), whole=True)
    assert len(more.evidence) == 5 and "at most 5" in more.absent["act:COI:a21"]


def test_a_clause_that_does_not_exist_is_reported(build):
    found = build(cited=("act:BNS:s103(9)",), whole=True)
    assert found.evidence[0].anchor == "act:BNS:s103" and found.evidence[0].matched == ()
    assert found.absent["act:BNS:s103(9)"] == "BNS s. 103 has no clause (9)."
    assert build(cited=("act:BNS:s103(2)",), whole=True).absent == {}


def test_old_wording_is_not_vouched_for(build, library):
    hit = library.found("indiacode:IPC|act:IPC:s497")
    then = build(hit, filters=SearchFilters(as_of=date(2010, 1, 1)))[0]
    assert then.status == "in_force" and not then.wording_known and any("wording" in n for n in then.notes)
    assert build(hit)[0].wording_known  # the last wording of a repealed Act


def test_a_section_struck_down_by_the_supreme_court(build, library):
    hit = library.found("indiacode:IPC|act:IPC:s497")
    status = {year: build(hit, filters=SearchFilters(as_of=date(year, 1, 1)))[0] for year in (2018, 2020)}
    assert status[2018].status == "in_force" and status[2020].status == "struck_down"
    assert any("Joseph Shine" in n and "2018-09-27" in n for n in status[2020].notes)
    assert any("Joseph Shine" in n for n in build(hit)[0].notes)  # repealed since, still worth knowing


def test_a_gazette_notification_is_not_called_explanatory(build, library):
    assert build(library.found("gazette:so-850e|doc:gazette:so-850e:p1"))[0].status == "notification"


def test_each_mapping_carries_its_own_verification():
    from dataclasses import replace

    from bharat_law.legal.crosswalk import CrosswalkStore
    from bharat_law.retrieval.evidence import CrosswalkIndex

    rows = [r for r in CrosswalkStore(":memory:").all() if (r.from_code, r.from_section) == ("IPC", "498A")]
    note = CrosswalkIndex([replace(rows[0], verified=True), *rows[1:]]).case_note("act:IPC:s498A")
    assert note.count("mapping not verified") == 1 and note.index(", verified") < note.index("not verified")


def test_the_status_of_a_named_clause_is_its_own(build, library):
    hit = library.found("gazette:bns|act:BNS:s106(2)")
    assert build(hit, cited=("act:BNS:s106(2)",))[0].status == "not_in_force"
    assert build(hit, cited=("act:BNS:s106",))[0].status == "partly_in_force"


def test_one_document_cannot_fill_the_evidence(build, library):
    for n in range(2, 7):
        library.add("sc:1", f"sc:1:p{n * 10}", f"Paragraph {n}.", {"tier": "t3", "authority": "judgment"})
    assert len(build(*[library.found(f"sc:1|sc:1:p{n * 10}") for n in range(2, 7)])) == 2


def test_the_law_keeps_a_place_among_many_judgments(build, library):
    for n in range(2, 9):
        library.add(f"sc:{n}", f"sc:{n}:p1", f"Judgment {n}.", {"tier": "t3", "authority": "judgment"})
    hits = [library.found(f"sc:{n}|sc:{n}:p1", .99) for n in range(2, 9)]
    law, weak = (library.found("gazette:bns|act:BNS:s103(1)", score) for score in (.8, .1))
    with_law = [e.anchor for e in build(*hits, law, min_score=.5)]
    assert len(with_law) == 5 and with_law[0] == "act:BNS:s103"  # the law stands before what interprets it
    assert "act:BNS:s103" not in [e.anchor for e in build(*hits, weak, min_score=.5)]
    assert "act:BNS:s103" not in [e.anchor for e in build(*hits, law, min_score=.5, statute_places=0)]


def test_two_sections_keep_their_places_among_many_judgments(build, library):
    for n in range(2, 8):
        library.add(f"sc:{n}", f"sc:{n}:p1", f"judgment {n}", {"tier": "t3", "authority": "judgment"})
    cases = [library.found(f"sc:{n}|sc:{n}:p1", 1 - n / 100) for n in range(2, 8)]
    laws = [library.found("indiacode:COI|act:COI:a21".replace("COI|", "constitution|"), .9), library.found("gazette:bns|act:BNS:s106(1)", .8),
            library.found("gazette:bns|act:BNS:s103(1)", .7)]
    shown = [e.anchor for e in build(*cases, *laws, min_score=.5, statute_places=2)]
    assert shown == ["act:COI:a21", "act:BNS:s106", "sc:2:p1", "sc:3:p1", "sc:4:p1"]
    assert [e.anchor for e in build(*laws, *cases, min_score=.5, statute_places=2)][:3] == ["act:COI:a21", "act:BNS:s106", "act:BNS:s103"]


def test_text_added_without_a_match_can_still_be_cut_by_clause(build, library):
    _, successor = build(library.found("indiacode:IPC|act:IPC:s302"))
    assert successor.passages == ("Whoever commits murder shall be punished!", "When a group acts!")


def test_passages_come_from_the_copy_that_is_shown(build, library):
    item, = build(library.found("indiacode:BNS|act:BNS:s103(2)"))
    assert item.doc_id == "gazette:bns" and item.passages == ("When a group acts!",)


def test_notes_of_a_group_do_not_pick_one(crosswalk):
    [note] = crosswalk.notes("act:IPC:s467")
    assert "BNS s. 337, 338" in note and "does not say which" in note
    assert "one of BNS s. 337, 338" in crosswalk.case_note("act:IPC:s467")
    assert crosswalk.notes("act:CrPC:s436A") == ["Corresponds to BNSS s. 479 (modified, mapping not verified)."]


def _constitution(library, article: str, text: str) -> None:
    library.add("indiacode:constitution", f"act:COI:a{article}", text,
                {"tier": "t1", "authority": "india_code", "act_code": "COI", "section": article, "text_as_of": "2026-12-22"})


def test_the_day_of_a_download_is_not_called_a_publication(build, library):
    [note] = build(library.found("indiacode:constitution|act:COI:a21"))[0].notes
    assert "downloaded on 2026-12-22" in note and "published" not in note


def test_a_clause_the_copy_shows_as_omitted(build, library):
    _constitution(library, "19", "(1) All citizens shall have the right (e) to reside; and [(f)* * * * *] (g) to practise any profession.")
    found = build(cited=("act:COI:a19(1)(f)",), whole=True)
    assert "omitted" in found.absent["act:COI:a19(1)(f)"]
    assert build(cited=("act:COI:a19(1)(g)",), whole=True).absent == {}


def test_clauses_are_looked_for_in_their_order(build, library):
    _constitution(library, "22", "(1) No person shall be detained. (2) Every person who is arrested (a) shall be produced.")
    assert build(cited=("act:COI:a22(2)(a)",), whole=True).absent == {}
    for clause in ("(2)(2)(2)", "(a)(1)"):
        assert f"act:COI:a22{clause}" in build(cited=(f"act:COI:a22{clause}",), whole=True).absent


def test_a_note_in_the_copy_about_a_court_is_shown(build, library):
    _constitution(library, "124A", "There shall be a National Judicial Appointments Commission consisting of the following persons namely "
                  "this amendment has been struck down by the Supreme Court in a case of 2015.")
    item = build(cited=("act:COI:a124A",))[0]
    [quoted] = [n.split("\u201c")[1] for n in item.notes if "struck down by the Supreme Court in a case" in n]
    assert item.court_note and quoted.split()[0] in item.text.split()  # not from the middle of a word
    assert not build(library.found("indiacode:constitution|act:COI:a21"))[0].court_note


def test_a_clause_is_looked_for_in_its_own_sub_section(build, library):
    library.add("gazette:bns", "act:BNS:s64", "(1) Whoever, except in the cases provided for in sub-section (2), commits rape, shall be punished.\n"
                "(2) Whoever,\u2014\n(a) being a police officer, commits rape; or\n(b) being a public servant, commits rape,\nshall be punished.",
                {**NEW, "authority": "gazette", "act_code": "BNS", "section": "64"})
    for clause, there in {"(2)(a)": True, "(2)": True, "(1)": True, "(1)(a)": False, "(1)(2)": False, "(2)(c)": False}.items():
        assert (build(cited=(f"act:BNS:s64{clause}",), whole=True).absent == {}) is there, clause


def test_a_footnote_mark_does_not_hide_a_sub_section(build, library):
    library.add("indiacode:constitution", "act:COI:a22", "(1) No person shall be detained. (2) Nothing in clause (1) shall apply\u2014 (a) to an enemy alien; or (b) "
                "to others. \uf02a (3) No law shall authorise detention unless\u2014 (a) a Board has reported: \uf02a Cl. (3) shall stand substituted.",
                {"tier": "t1", "authority": "india_code", "act_code": "COI", "article": "22", "text_as_of": "2026-12-22"})
    for clause, there in {"(3)(a)": True, "(2)(b)": True, "(3)(b)": False, "(1)(a)": False}.items():
        assert (build(cited=(f"act:COI:a22{clause}",), whole=True).absent == {}) is there, clause


def law(*searched, **named):
    return LawSignals(tuple(tuple(s) for s in searched), {f"act:{k.replace('_', ':s')}": CitedLaw(n) for k, n in named.items()})


def test_a_section_the_found_judgments_name_gets_a_place(build, library):
    items = build(library.found("sc:1|sc:1:p4"), min_score=.5, statute_places=2, law=law(IPC_302=3))
    assert [(e.anchor, e.relation) for e in items] == [("act:IPC:s302", None), ("act:BNS:s103", "successor"), ("sc:1:p4", None)]
    assert items[0].score is None and items[0].cited_by == 3
    assert "3 of the documents found for this question name this section." in items[0].notes


def test_both_searches_together_outweigh_a_low_score(build, library):
    both = ("act:IPC:s302",)
    weak = library.found("indiacode:IPC|act:IPC:s302", .45)
    assert build(library.found("sc:1|sc:1:p4"), weak, min_score=.5, statute_places=2)[0].anchor == "sc:1:p4"
    first = build(library.found("sc:1|sc:1:p4"), weak, min_score=.5, statute_places=2, law=law(both, both))[0]
    assert (first.anchor, first.score) == ("act:IPC:s302", .45)
    assert any("rated low" in n for n in first.notes)
    sure = library.found("indiacode:IPC|act:IPC:s302", .95)
    assert not any("rated low" in n for n in build(sure, min_score=.5, statute_places=2, law=law(both, both))[0].notes)


def test_the_old_and_the_new_section_share_one_place(build, library):
    old, new = library.found("indiacode:IPC|act:IPC:s302", .98), library.found("gazette:bns|act:BNS:s103(1)", .97)
    other = library.found("gazette:bns|act:BNS:s106(1)", .8)
    for first, second in ((old, new), (new, old)):
        shown = [e.anchor for e in build(first, second, other, min_score=.5, statute_places=2)]
        assert shown[-1] == "act:BNS:s106" and shown.count("act:BNS:s103") == 1
    assert "act:IPC:s302" not in shown  # the new section names the old one in its notes


def test_a_section_outside_the_filters_gets_no_place(build, library):
    items = build(library.found("sc:1|sc:1:p4"), min_score=.5, filters=SearchFilters(tiers=("t3",)), law=law(IPC_302=3))
    assert [e.anchor for e in items] == ["sc:1:p4"]
    assert build(library.found("sc:1|sc:1:p4"), min_score=.5, law=law(IPC_999=3))[0].anchor == "sc:1:p4"  # misread number


def test_for_a_question_about_judgments_they_come_first(build, library):
    items = build(library.found("sc:1|sc:1:p4"), min_score=.5, statute_places=1, law=law(IPC_302=3), law_first=False)
    assert [e.anchor for e in items] == ["sc:1:p4", "act:IPC:s302", "act:BNS:s103"]


def test_a_successor_that_was_found_itself_shows_the_part_the_search_liked(build, library):
    """Otherwise a long section is shortened from its beginning, and the exception that answers the question is lost."""
    _old, new = build(library.found("indiacode:IPC|act:IPC:s302"), library.found("gazette:bns|act:BNS:s103(2)", .97))
    assert (new.anchor, new.relation, new.matched, new.score) == ("act:BNS:s103", "successor", ("act:BNS:s103(2)",), .97)
    assert set(new.passages) == {"When a group acts!", "Whoever commits murder shall be punished!"}


# -- clauses, and what a State changed ---------------------------------------------------------------------------------------------------------

GENERAL = {"(1)": "(1) Every definition is subject to the exceptions.", "(4)": "(4) Words which refer to acts done extend also to illegal omissions.",
           "(5)": "(5) When a criminal act is done by several persons in furtherance of the common intention of all, each of them is liable."}


@pytest.fixture
def general(library):
    library.add("gazette:bns", "act:BNS:s3", GENERAL, {**NEW, "authority": "gazette", "act_code": "BNS", "section": "3"})
    library.add("indiacode:IPC", "act:IPC:s34", "When a criminal act is done by several persons, each is liable.", {**OLD, "act_code": "IPC", "section": "34"})
    library.add("indiacode:IPC", "act:IPC:s32", "Words which refer to acts done extend also to illegal omissions.", {**OLD, "act_code": "IPC", "section": "32"})


def test_the_clauses_a_question_names_are_kept_with_the_section(build, general):
    item, = build(cited=("act:BNS:s3(5)", "act:BNS:s3(1)"), expand=False)
    assert item.about == ("act:BNS:s3(5)", "act:BNS:s3(1)") and item.section == item.text
    assert item.passages[0] == GENERAL["(5)"]


def test_a_replacement_knows_the_clause_that_took_over(build, general):
    old, new = build(cited=("act:IPC:s34",))
    assert old.about == () and new.anchor == "act:BNS:s3" and new.about == ("act:BNS:s3(5)",) and new.passages[0] == GENERAL["(5)"]


def test_two_named_sections_point_to_each_others_clause(build, general):
    _old, new = build(cited=("act:IPC:s32", "act:BNS:s3"))
    assert new.about == ("act:BNS:s3(4)",) and new.relation is None


POWER = {"(1)": "(1) Any officer may investigate a case.", "(3)": "(3) Any Magistrate may order such an investigation. STATE AMENDMENT Maharashtra After sub-section (3), add:—",
         "(4)": "“(4) No Magistrate shall order it without sanction.” [Vide Maharashtra Act 33 of 2016, s. 2.]"}


def test_what_a_state_changed_is_marked_and_is_no_clause_of_the_section(build, library):
    library.add("indiacode:CrPC", "act:CrPC:s156", POWER, {**OLD, "act_code": "CrPC", "section": "156"})
    whole = build(cited=("act:CrPC:s156(3)",), whole=True, expand=False)
    assert whole.evidence[0].about == ("act:CrPC:s156(3)",) and any("only in that State" in n for n in whole.evidence[0].notes)
    missing = build(cited=("act:CrPC:s156(4)",), whole=True, expand=False)
    assert missing.evidence[0].about == () and missing.absent["act:CrPC:s156(4)"] == "CrPC s. 156 has no clause (4) in the central text."
    assert not any("only in that State" in n for n in build(library.found("indiacode:IPC|act:IPC:s304"))[0].notes)


def test_what_a_state_changed_comes_last_when_a_section_is_shortened(build, library):
    library.add("indiacode:CrPC", "act:CrPC:s156", POWER, {**OLD, "act_code": "CrPC", "section": "156"})
    item = build(cited=("act:CrPC:s156",), expand=False)[0]
    assert item.passages[-1] == POWER["(4)"]


def test_every_repealed_section_brings_a_replacement(library, crosswalk):
    """IPC 471 came third, after two others had used up the places for replacements."""
    for old in ("304A", "471"):
        library.add("indiacode:IPC", f"act:IPC:s{old}", f"Old rule {old}.", {**OLD, "act_code": "IPC", "section": old})
    for new in ("337", "340"):
        library.add("gazette:bns", f"act:BNS:s{new}", f"New rule {new}.", {**NEW, "authority": "gazette", "act_code": "BNS", "section": new})
    found = [library.found(f"indiacode:IPC|act:IPC:s{n}", s) for n, s in (("302", .9), ("304A", .8), ("471", .7))]

    def shown(*more):
        return [e.anchor for e in build_evidence([*found, *more], library.store, crosswalk, SearchFilters(), RetrievalSettings(max_expansions=1), cited=(),
                                                 today=TODAY, min_score=0).evidence]
    assert shown() == ["act:IPC:s302", "act:BNS:s103", "act:IPC:s304A", "act:BNS:s106", "act:IPC:s471", "act:BNS:s337"]
    assert shown(library.found("gazette:bns|act:BNS:s340", .5))[-1] == "act:BNS:s340"  # of five possible ones, the one that the search found
