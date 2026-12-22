import json
from pathlib import Path

import pytest

from bharat_law.ingest.citations import (
    B_SECTIONS,
    cites_criminal_act,
    extract_case_citations,
    extract_cited_sections,
)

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


@pytest.mark.parametrize("text,expected", [
    ("Sections 363/366/376 of IPC, Section 6 of the POCSO", ["act:IPC:s363", "act:IPC:s366", "act:IPC:s376"]),
    ("u/s 4 PMLA and s. 420 IPC", ["act:IPC:s420"]),
    ("Section 151 C.P.C. and Section 302 IPC", ["act:IPC:s302"]),
    ("under Section 302 IPC and Section 20(b)(ii)(C) of the N.D.P.S. Act", ["act:IPC:s302"]),
])
def test_an_act_we_do_not_read_never_lends_its_sections_to_another(text, expected):
    assert extract_cited_sections(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Section 439 of the Criminal Procedure Code, 1973", ["act:CrPC:s439"]),
    ("Section 528 of the Bhartiya Nagarik Suraksha Sanhita, 2023", ["act:BNSS:s528"]),
    ("Section 393(5) of the Bhartiya Nagarika Suraksha Sanhita", ["act:BNSS:s393(5)"]),
    ("Section 69 of the Bhartiya Nyay Sanhita", ["act:BNS:s69"]),
    ("Section 63 of the Bhartiya Sakshya Adhiniyam", ["act:BSA:s63"]),
])
def test_other_names_courts_use(text, expected):
    assert extract_cited_sections(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("BNS s. 103", ["act:BNS:s103"]), ("B.N.S. S. 103", ["act:BNS:s103"]), ("BNS ss. 103 and 109", ["act:BNS:s103", "act:BNS:s109"]),
    ("s. 483 B.N.S.S.", ["act:BNSS:s483"]), ("s. 483 B. N. S. S.", ["act:BNSS:s483"]), ("Section 483 BNSS", ["act:BNSS:s483"]),
])
def test_bns_before_a_section_sign_is_not_the_bnss(text, expected):
    assert extract_cited_sections(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Section 376AB IPC", ["act:IPC:s376AB"]), ("Section 376-DA IPC", ["act:IPC:s376DA"]), ("Section 302IPC", ["act:IPC:s302"]),
    ("Section 498a IPC", ["act:IPC:s498A"]),
])
def test_letters_after_a_section_number(text, expected):
    assert extract_cited_sections(text) == expected


def test_a_misread_digit_is_not_a_letter_of_the_section():
    assert extract_cited_sections("an offence under s. 30i Indian Penal Code") != ["act:IPC:s30I"]


@pytest.mark.parametrize("text,expected", [
    ("punishable under Section 3048 IPC", ["act:IPC:s304B"]), ("Sections 1208 and 420 IPC", ["act:IPC:s120B", "act:IPC:s420"]),
    ("presumption under Section 1138 of the Evidence Act", ["act:IEA:s113B"]), ("Section 658 of the Evidence Act", ["act:IEA:s65B"]),
    ("Section 3768(1) IPC", ["act:IPC:s376B(1)"]), ("Article 3238 of the Constitution", ["act:COI:a323B"]),
    ("Section 498 IPC", ["act:IPC:s498"]), ("Section 418 Cr.P.C.", ["act:CrPC:s418"]),  # these exist
    ("Section 548 Cr.P.C.", ["act:CrPC:s548"]),  # of the Code of 1898
    ("Section 3028 IPC", ["act:IPC:s3028"]), ("Section 3760 IPC", ["act:IPC:s3760"]),  # no 302B; 0 may be D or O
])
def test_a_scanned_b_that_was_read_as_8(text, expected):
    """No Act here has a section 1208, and "B" is often read as "8" in old scans. Only what cannot be another section is repaired."""
    assert extract_cited_sections(text) == expected


def test_only_numbers_that_no_section_has_are_repaired():
    last = {"IPC": 511, "CrPC": 565, "IEA": 167, "COI": 395}  # the Code of 1898 went up to 565
    assert set(B_SECTIONS) == set(last)
    assert all(int(f"{number}8") > last[code] for code, numbers in B_SECTIONS.items() for number in numbers)


def test_in_a_headnote_the_act_comes_first():
    text = "Code of Criminal Procedure, 1973 – s.439 – Penal Code, 1860 – ss.302, 34 – Arms Act, 1959 – s.25 – Evidence Act"
    assert extract_cited_sections(text) == ["act:CrPC:s439", "act:IPC:s302", "act:IPC:s34"]


def test_which_judgments_cite_a_criminal_act():
    assert cites_criminal_act(["act:COI:a21", "act:BNSS:s528"])
    assert not cites_criminal_act(["act:COI:a226"]) and not cites_criminal_act([])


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
