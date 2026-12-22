import json
from pathlib import Path

import pytest

from bharat_law.ingest.citations import extract_case_citations, extract_cited_sections, extract_query_sections

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "citations" / "sentences.jsonl"


@pytest.mark.parametrize("text,expected", [
    ("convicted u/s 302 IPC", ["act:IPC:s302"]),
    ("charged under Sections 302/34 of the Indian Penal Code", ["act:IPC:s302", "act:IPC:s34"]),
    ("Section 302 read with Section 34 IPC", ["act:IPC:s302", "act:IPC:s34"]),
    ("the certificate under S. 65-B of the Evidence Act", ["act:IEA:s65B"]),
    ("punishable under Section 103(1) of the Bharatiya Nyaya Sanhita, 2023", ["act:BNS:s103(1)"]),
    ("bail under Section 438 Cr.P.C.", ["act:CrPC:s438"]),
    ("Article 21 of the Constitution", ["act:COI:a21"]),
    ("IPC Section 302 was invoked", ["act:IPC:s302"]),
])
def test_extracts_section_anchors(text, expected):
    assert extract_cited_sections(text) == expected


def test_near_miss_sections_stay_distinct():
    assert extract_cited_sections("Sections 302 and 304 IPC") == ["act:IPC:s302", "act:IPC:s304"]


@pytest.mark.parametrize("text", ["Section 34 of the Act applies", "under Section 138 of the Negotiable Instruments Act",
                                  "a section of society", "paragraph 302 of the report"])
def test_unnamed_or_unknown_acts_are_skipped(text):
    assert extract_cited_sections(text) == []


def test_lower_case_abbreviation_lookalikes_are_not_acts():
    assert extract_cited_sections("convicted under Section 302, i.e. a charge of murder") == []
    assert extract_cited_sections("u/s 65B I.E.A. and s. 438 Cr. P.C.") == ["act:IEA:s65B", "act:CrPC:s438"]


def test_an_unknown_act_after_the_reference_blocks_an_act_named_before():
    text = "under Sections 302 and 34 IPC, section 25 of the Arms Act"
    assert extract_cited_sections(text) == ["act:IPC:s302", "act:IPC:s34"]
    assert extract_cited_sections("IPC; Section 7 Prevention of Corruption Act applies") == []


def test_a_reference_does_not_bind_across_sentences():
    assert extract_cited_sections("convicted under Section 302 IPC. Section 34 applies too") == ["act:IPC:s302"]


def test_case_citations_are_normalised():
    assert extract_case_citations("see AIR 1980 SC 898 and (2014) 8 SCC 273; also 2023 INSC 600") == [
        "AIR 1980 SC 898", "(2014) 8 SCC 273", "2023 INSC 600"]
    assert extract_case_citations("reported in [1973]  1 SCR 1") == ["[1973] 1 SCR 1"]


def _load_fixture() -> list[dict]:
    with FIXTURE.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _scores() -> tuple[float, float]:
    tp = fp = fn = 0
    for case in _load_fixture():
        got, want = set(extract_cited_sections(case["text"])), set(case["expected"])
        tp += len(got & want)
        fp += len(got - want)
        fn += len(want - got)
    return tp / (tp + fp), tp / (tp + fn)


def test_fixture_has_at_least_fifty_sentences():
    assert len(_load_fixture()) >= 50  # append-only: review cases follow the original fifty


def test_fixture_precision_is_at_least_095():
    precision, recall = _scores()
    assert precision >= 0.95 and recall >= 0.85, (precision, recall)   # recall floor; both go in the T3 card


@pytest.mark.parametrize(("question", "anchors"), [
    ("new law equivalent of 498A IPC", ["act:IPC:s498A"]),
    ("What does BNS 103(2) say?", ["act:BNS:s103(2)"]),
    ("difference between theft in IPC 378 and BNS 303", ["act:IPC:s378", "act:BNS:s303"]),
    ("IPC section 378 and BNS section 303", ["act:IPC:s378", "act:BNS:s303"]),
    ("302 IPC 103 BNS", ["act:IPC:s302", "act:BNS:s103"]),
    ("302 and 304 of the IPC", ["act:IPC:s302", "act:IPC:s304"]),
    ("corresponds to 65B Evidence Act?", ["act:IEA:s65B"]),
    ("u/s 304 I.P.C.", ["act:IPC:s304"]),
    ("BNS 2023 section 103", ["act:BNS:s103"]),
    ("Article 21 of the Constitution", ["act:COI:a21"]),
    ("what changed in the BNS 2023", []),
    ("Evidence Act 1872", []),
    ("IPC 302 or 103 BNS", []),  # 302 or 103 of which Act? never guessed
    ("7 years under the IPC", []),
    ("section 138 Negotiable Instruments Act", []),
])
def test_sections_named_in_a_question(question, anchors):
    assert extract_query_sections(question) == anchors
