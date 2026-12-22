from __future__ import annotations

from datetime import date

import pytest

from bharat_law.core.config import RetrievalSettings
from bharat_law.retrieval.evidence import build_evidence
from bharat_law.retrieval.types import SearchFilters

TODAY = date(2026, 12, 22)


@pytest.fixture
def build(library, crosswalk):
    def run(*candidates, filters=None, cited=(), min_score=0.0, **options):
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
    case = build(library.found("sc:1|sc:1:p4"), cited=("act:IPC:s302",))[0]
    assert case.status == "judgment"
    assert case.notes[0].startswith("Cites IPC s. 302, now BNS s. 103(1)")


def test_weak_matches_are_left_out_when_there_is_a_strong_one(build, library):
    strong, weak = library.found("gazette:bns|act:BNS:s103(1)", .97), library.found("lci:1|doc:lci:1:p1", .01)
    assert [e.anchor for e in build(strong, weak, min_score=.5)] == ["act:BNS:s103"]
    assert [e.anchor for e in build(weak, min_score=.5)] == ["doc:lci:1:p1"]  # the gate decides about this one


def test_expansion_stays_within_the_evidence_limit(library, crosswalk):
    candidates = [library.found(f"indiacode:IPC|act:IPC:s{n}", s) for n, s in (("302", .9), ("304", .8), ("498A", .7))]
    evidence = build_evidence(candidates, library.store, crosswalk, SearchFilters(), RetrievalSettings(max_evidence=3),
                              cited=(), today=TODAY, min_score=0)
    assert len(evidence) == 3 and evidence[0].anchor == "act:IPC:s302"


def test_switches(build, library):
    found = library.found("indiacode:IPC|act:IPC:s302")
    assert [e.relation for e in build(found, expand=False)] == [None]
    child = build(library.found("gazette:bns|act:BNS:s103(2)"), small_to_big=False)[0]
    assert (child.anchor, child.text) == ("act:BNS:s103(2)", "When a group acts!")
