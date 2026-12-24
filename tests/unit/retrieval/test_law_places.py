from __future__ import annotations

from bharat_law.retrieval.law_places import CitedLaw, LawSignals, cited_law, law_order, sections_of
from bharat_law.retrieval.types import Candidate

SEARCHED = (("act:BNS:s1", "act:BNS:s2", "act:BNS:s3"), ("act:BNS:s2", "act:BNS:s4"))


def passage(doc_id, text, **payload):
    return Candidate("c", "p", f"{doc_id}:p1", .9, "reranked", {"doc_id": doc_id, **payload}), text


def signals(searched=(), **named):
    return LawSignals(tuple(searched), {f"act:IPC:s{n[1:]}": CitedLaw(count) for n, count in named.items()})


def test_what_the_found_documents_name_is_counted_once_per_document(crosswalk):
    found = cited_law([passage("sc:1", "Section 302 IPC. Again: section 302 of the Indian Penal Code."), passage("sc:1", "s. 302 IPC"),
                       passage("sc:2", "Section 302 IPC and Section 34 IPC")], crosswalk)
    assert found["act:IPC:s302"].documents == 2 and found["act:IPC:s34"].documents == 1
    assert next(iter(found)) == "act:IPC:s302"  # most often named first


def test_a_new_section_inherits_what_its_predecessor_is_named_for(crosswalk):
    found = cited_law([passage("sc:1", "Section 302 IPC"), passage("sc:2", "Section 103 of the Bharatiya Nyaya Sanhita")], crosswalk)
    assert found["act:BNS:s103"].documents == 2 and found["act:IPC:s302"].documents == 1


def test_the_clause_that_was_named_is_remembered(crosswalk):
    found = cited_law([passage("sc:1", "Section 32(1) of the Evidence Act"), passage("sc:2", "Section 32 of the Evidence Act")], crosswalk)
    assert found["act:IEA:s32"] == CitedLaw(2, ("act:IEA:s32(1)",))


def test_a_judgment_does_not_count_for_what_its_record_does_not_cite(crosswalk):
    """The record of a judgment of 1965 has no section of the Code of 1973, whatever "Section 342 Cr.P.C." in it looks like."""
    text = "Section 342 Cr.P.C. and Section 302(1) IPC"
    old = passage("sc:1", text, cited_sections=["act:IPC:s302", "act:IPC:s302(1)"])
    assert list(cited_law([old], crosswalk)) == ["act:IPC:s302", "act:BNS:s103"]
    assert cited_law([passage("sc:1", text, cited_sections=[])], crosswalk) == {}
    assert "act:CrPC:s342" in cited_law([passage("lci:1", text)], crosswalk)  # a report has no such list


def test_the_first_place_is_the_rerankers_the_second_the_courts_the_third_the_searches():
    order = law_order({"act:BNS:s9": .97, "act:BNS:s8": .96}, signals(SEARCHED, s302=4, s34=2), strong=.5, cited_min=2, agreement=10)
    assert order[:3] == ["act:BNS:s9", "act:IPC:s302", "act:BNS:s2"]
    assert order.index("act:IPC:s34") < order.index("act:BNS:s8")


def test_a_low_score_alone_earns_no_place():
    assert law_order({"act:BNS:s9": .3}, signals(), strong=.5, cited_min=2, agreement=10) == []


def test_what_only_one_search_found_earns_no_place():
    order = law_order({}, signals(SEARCHED), strong=.5, cited_min=2, agreement=10)
    assert order == ["act:BNS:s2"]
    assert law_order({}, signals(SEARCHED), strong=.5, cited_min=2, agreement=1) == []
    assert law_order({}, signals(SEARCHED[:1]), strong=.5, cited_min=2, agreement=2) == ["act:BNS:s1", "act:BNS:s2"]  # only one search ran


def test_one_mention_does_not_count_as_often_named():
    order = law_order({"act:BNS:s9": .9}, signals(SEARCHED, s302=1), strong=.5, cited_min=2, agreement=10)
    assert order == ["act:BNS:s9", "act:BNS:s2"]


def test_one_mention_needs_a_search_that_found_the_section_too():
    """One judgment on arrest named sections 129 and 130 of the Evidence Act in passing; no search had found them."""
    order = law_order({}, signals((("act:BNS:s1", "act:IPC:s302"), ("act:BNS:s4",)), s302=1), strong=.5, cited_min=2, agreement=1)
    assert order == ["act:IPC:s302"]


def test_sections_are_listed_once(library):
    hits = [library.found(i) for i in ("gazette:bns|act:BNS:s103(1)", "sc:1|sc:1:p4", "indiacode:BNS|act:BNS:s103(2)", "indiacode:IPC|act:IPC:s302")]
    assert sections_of(hits) == ("act:BNS:s103", "act:IPC:s302")
