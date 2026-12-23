from __future__ import annotations

import re

import pytest

from bharat_law.ingest.chunking.statute import act_code_for, chunk_statute, split_provision, subsection_starts
from tests.unit.ingest.conftest import make_record

PAGES = [
    ("CHAPTER I\nPRELIMINARY\n1. Short title.—(1) This Act may be called the Example Sanhita.\n(2) It shall come into force "
    "on such date as the Government may appoint.\n"
    "2. Fine.—(1) Where no sum is expressed the fine is unlimited, subject to sub-section (2) of section 4, and to\n"
    "sub-sections (2),\n(3) and (4) of section 5.\n(2) In every case of an offence—\n(a) punishable with fine; or\n(b) with "
    "imprisonment,\nthe Court may direct.\n(2A) An inserted rule applies.\n(3) The term shall not exceed one year.\n"
    "CHAPTER II\nOF OFFENCES AGAINST THE BODY\nOf murder\n"),
    ("3. Murder.—Except in the cases hereinafter excepted, culpable homicide is murder.\nException 1.—Culpable homicide is "
    "not murder if provoked:\nProvided that the provocation is not sought.\nExplanation.—Whether it was grave is a question "
    "of fact.\nIllustrations.\n(a) A shoots Z. A commits murder.\n(b) B hits Y.\n"
    "103. Not reached.—Ignored, out of sequence.\n4. Theft.—Whoever takes property commits theft.\n"
    "5. Robbery.—In all robbery there is theft.\n6. Extortion.—Whoever puts any person in fear commits extortion.\n"),
]


def _chunk(record, settings, count_tokens, pages=PAGES):
    return chunk_statute(record, pages, settings=settings, count_tokens=count_tokens, corpus_version="v1")


@pytest.fixture
def result(bns, make_settings, count_tokens):
    return _chunk(bns, make_settings(), count_tokens)


def test_subsections_become_children_with_anchors(result):
    anchors = [c.anchor for c in result.chunks if c.anchor.startswith(("act:BNS:s1(", "act:BNS:s2("))]
    assert anchors == ["act:BNS:s1(1)", "act:BNS:s1(2)", "act:BNS:s2(1)", "act:BNS:s2(2)", "act:BNS:s2(2A)", "act:BNS:s2(3)"]
    assert [p.anchor for p in result.parents][:4] == ["act:BNS:s1", "act:BNS:s2", "act:BNS:s3", "act:BNS:s4"]
    child = next(c for c in result.chunks if c.anchor == "act:BNS:s2(3)")
    parent = next(p for p in result.parents if p.parent_id == child.parent_id)
    assert child.kind == "subsection" and child.text in parent.text


def test_cross_references_do_not_split(result):
    first = next(c for c in result.chunks if c.anchor == "act:BNS:s2(1)")
    assert first.text.endswith("(3) and (4) of section 5.")


def test_provisos_explanations_and_illustrations_are_children(result):
    kinds = {c.anchor: c.kind for c in result.chunks if c.anchor.startswith("act:BNS:s3")}
    assert kinds == {"act:BNS:s3": "section", "act:BNS:s3:exc1": "exception", "act:BNS:s3:prov1": "proviso",
                     "act:BNS:s3:expl1": "explanation", "act:BNS:s3:ill1": "illustration"}


def test_chapter_heading_moves_to_the_next_section(result):
    by_anchor = {c.anchor: c for c in result.chunks}
    assert "CHAPTER II" not in by_anchor["act:BNS:s2(3)"].text
    assert "CHAPTER II OF OFFENCES AGAINST THE BODY" in by_anchor["act:BNS:s3"].header
    assert "CHAPTER I PRELIMINARY" in by_anchor["act:BNS:s1(1)"].header


def test_header_names_act_and_section(result):
    header = next(c.header for c in result.chunks if c.anchor == "act:BNS:s4")
    assert header == ("Bharatiya Nyaya Sanhita, 2023 (BNS) › CHAPTER II OF OFFENCES AGAINST THE BODY › Section 4. Theft")


def test_context_header_flag(bns, make_settings, count_tokens):
    result = _chunk(bns, make_settings(context_header=False), count_tokens)
    assert all(c.header == "" for c in result.chunks)


def test_no_text_is_lost(result):
    def squash(s):
        return re.sub(r"\W+", "", s)

    for parent in result.parents:
        joined = "".join(c.text for c in result.chunks if c.parent_id == parent.parent_id)
        assert squash(joined) == squash(parent.text)


def test_long_parts_are_split_with_the_same_anchor(bns, make_settings, count_tokens):
    result = _chunk(bns, make_settings({"statute_child_tokens": 20}), count_tokens)
    parts = [c for c in result.chunks if c.anchor == "act:BNS:s2(1)"]
    assert len(parts) == 2 and all(c.token_count <= 20 for c in parts)
    assert len({c.chunk_id for c in result.chunks}) == len(result.chunks)


def test_ids_do_not_depend_on_the_corpus_version(bns, make_settings, count_tokens):
    a = chunk_statute(bns, PAGES, settings=make_settings(), count_tokens=count_tokens, corpus_version="v1")
    b = chunk_statute(bns, PAGES, settings=make_settings(), count_tokens=count_tokens, corpus_version="v2")
    assert [c.chunk_id for c in a.chunks] == [c.chunk_id for c in b.chunks]


def test_baseline_is_one_chunk_per_section(bns, make_settings, count_tokens):
    result = _chunk(bns, make_settings(statute="baseline"), count_tokens)
    assert [c.anchor for c in result.chunks] == [f"act:BNS:s{n}" for n in range(1, 7)]
    assert {c.kind for c in result.chunks} == {"section"}


def test_schedules_become_page_anchored_chunks(bns, make_settings, count_tokens):
    result = _chunk(bns, make_settings(), count_tokens, [*PAGES, "THE FIRST SCHEDULE\nForm of bond. I hereby bind myself."])
    schedule = [c for c in result.chunks if c.kind == "schedule"]
    assert [c.anchor for c in schedule] == ["act:BNS:sch:pg3"] and "FIRST SCHEDULE" in schedule[0].text


def test_repealed_act_has_effective_to(make_settings, count_tokens):
    chunk = _chunk(make_record("indiacode:IPC"), make_settings(), count_tokens).chunks[0]
    assert chunk.payload["effective_from"] == "1862-01-01" and chunk.payload["effective_to"] == "2024-07-01"
    assert chunk.payload["act_code"] == "IPC" and chunk.payload["section"] == "1"


def test_bns_106_2_has_no_effective_from(bns, make_settings, count_tokens):
    pages = ["\n".join(f"{n}. Heading {n}.—(1) Whoever does act {n}.\n(2) Whoever escapes." for n in range(100, 108))]
    payloads = {c.anchor: c.payload for c in _chunk(bns, make_settings(), count_tokens, pages).chunks}
    assert payloads["act:BNS:s106(1)"]["effective_from"] == "2024-07-01"
    assert "effective_to" not in payloads["act:BNS:s106(1)"]
    assert "effective_from" not in payloads["act:BNS:s106(2)"] and payloads["act:BNS:s106(2)"]["not_in_force"] is True


def test_t1_has_no_effective_dates(make_settings, count_tokens):
    record = make_record("indiacode:pocso-act-2012", tier="t1", title="POCSO Act, 2012")
    chunk = _chunk(record, make_settings(), count_tokens).chunks[0]
    assert not {"effective_from", "effective_to"} & set(chunk.payload)
    assert chunk.payload["text_as_of"] == "2026-12-21" and chunk.anchor == "act:pocso-act-2012:s1(1)"


def test_constitution_uses_article_anchors(make_settings, count_tokens):
    record = make_record("indiacode:constitution", tier="t1", doc_type="constitution", title="The Constitution of India")
    result = _chunk(record, make_settings(), count_tokens)
    assert result.parents[0].anchor == "act:COI:a1" and "Article 1. Short title" in result.chunks[0].header


def test_act_code_for():
    assert act_code_for(make_record("gazette:bnss-act-46-of-2023")) == "BNSS"
    assert act_code_for(make_record("indiacode:CrPC")) == "CrPC"


def test_a_section_without_parts_is_one_part():
    assert [(p.label, p.kind) for p in split_provision("Whoever commits theft shall be punished.")] == [("", "section")]


def test_text_that_is_not_a_statute_raises(bns, make_settings, count_tokens):
    with pytest.raises(ValueError, match="no numbered sections"):
        _chunk(bns, make_settings(), count_tokens, ["A press release."])


def test_preamble_and_reasons_are_not_provisions(bns, make_settings, count_tokens):
    pages = ["THE EXAMPLE SANHITA, 2023\nAn Act to give an example.\nBE it enacted by Parliament as follows:—\n" + PAGES[0], PAGES[1],
             "STATEMENT OF OBJECTS AND REASONS\nThe old law was made in 1860."]
    chunks = _chunk(bns, make_settings(), count_tokens, pages).chunks
    preamble, reasons = chunks[0], chunks[-1]
    assert (preamble.anchor, preamble.kind) == ("act:BNS:preamble", "preamble") and "An Act to give" in preamble.text
    assert (reasons.anchor, reasons.kind) == ("act:BNS:sor:pg3", "reasons")
    assert "effective_from" not in reasons.payload and "1860" not in chunks[-2].text


def test_a_section_added_later_is_not_dated_back_to_the_original_act(make_settings, count_tokens):
    pages = ["\n".join(f"{n}. Heading.—Text of the section." for n in ("1", "2", "3", "4", "5", "5A", "6"))]
    payloads = {c.anchor: c.payload for c in _chunk(make_record("indiacode:IEA"), make_settings(), count_tokens, pages).chunks}
    assert payloads["act:IEA:s5"]["effective_from"] == "1872-09-01"
    added = payloads["act:IEA:s5A"]
    assert added["inserted_later"] is True and "effective_from" not in added and added["effective_to"] == "2024-07-01"
    assert added["text_as_of"] == "2026-12-21"  # a consolidated copy: as amended up to then


def test_sections_under_the_wrong_headings_are_refused(bns, make_settings, count_tokens):
    contents = "ARRANGEMENT OF SECTIONS\n" + "\n".join(f"{n}. Something else altogether." for n in range(1, 7))
    enacted = "BE it enacted by Parliament as follows:—\n"
    with pytest.raises(ValueError, match="headings differ"):
        _chunk(bns, make_settings(), count_tokens, [contents, enacted + PAGES[0], PAGES[1]])


@pytest.mark.parametrize("before", ["(w.e.f. 18-6-1951). (Part III.—Fundamental Rights) ", "under this Act: 4* * * * * ", "Magistrate.” "])
def test_a_sub_section_is_found_after_page_furniture(before):
    """A page heading, the stars of an omitted proviso, the end of a quotation."""
    text = f"(1) No person shall be detained {before}(2) Every person shall be produced before a magistrate. (3) Nothing in clauses (1) and (2) shall apply."
    assert [label for _, label in subsection_starts(text)] == ["(1)", "(2)", "(3)"]
