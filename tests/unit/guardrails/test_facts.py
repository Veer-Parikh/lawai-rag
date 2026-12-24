"""How sections, figures and cases are read from a text. The same reader is used for the answer and for the sources."""
from __future__ import annotations

import pytest

from bharat_law.guardrails.facts import read_facts, section_labels

YEARS = "month"


def amounts(text, **options):
    return sorted(read_facts(text, **options).amounts)


@pytest.mark.parametrize(("text", "months"), [
    ("5-10 years", (60, 120)), ("5\u201310 years in prison", (60, 120)), ("between five and ten years", (60, 120)), ("between 5 and 10 years", (60, 120)),
    ("not less than one year but up to five years", (12, 60)), ("two to seven years", (24, 84)), ("5, 10 or 14 years", (60, 120, 168)), ("seven or more years", (84,)),
    ("twenty-four months", (24,)), ("twenty four months", (24,)), ("three (3) years", (36,)), ("10 (ten) years", (120,)), ("twenty (20) years", (240,)),
    ("a 7-year term", (84,)), ("fifteen-years imprisonment", (180,)), ("one and a half years", (18,)), ("seven full years", (84,)),
    ("a decade in prison", (120,)), ("two decades", (240,)), ("7 yrs.", (84,)),
])
def test_a_range_is_two_figures_and_a_compound_is_one(text, months):
    assert amounts(text) == [(m, YEARS) for m in months]


@pytest.mark.parametrize(("text", "found"), [
    ("90 and 60 days", [(60, "day"), (90, "day")]), ("60/90 days", [(60, "day"), (90, "day")]), ("sixty or ninety days", [(60, "day"), (90, "day")]), ("a fortnight", [(14, "day")]),
    ("one hundred and twenty days", [(120, "day")]), ("three hundred and sixty five days", [(365, "day")]),
    ("rupees fifty thousand", [(50_000, "rupee")]), ("Rupees 50,000", [(50_000, "rupee")]), ("fifty thousand rupees", [(50_000, "rupee")]), ("rupees one lakh", [(100_000, "rupee")]),
    ("Rs 1 lakh", [(100_000, "rupee")]), ("Rs. 8 lacs", [(800_000, "rupee")]), ("a fine of 5 lacs", [(500_000, "rupee")]), ("10,000/-", [(10_000, "rupee")]),
    ("Rs.5,00,000/-", [(500_000, "rupee")]), ("\u20b91 million", [(1_000_000, "rupee")]), ("Rs. 1.5 crore", [(15_000_000, "rupee")]),
    ("one lakh and fifty thousand rupees", [(150_000, "rupee")]), ("five thousand rupees or two years", [(24, "month"), (5_000, "rupee")]),
    ("twice the amount", [(2, "times")]), ("five times the amount of the cheque", [(5, "times")]), ("double the amount", [(2, "times")]),
    ("three-fourths of the maximum", [(.75, "part")]), ("one-half of the maximum", [(.5, "part")]), ("half the maximum", [(.5, "part")]), ("1/3 of the maximum", [(.3333, "part")]),
    ("one-quarter of the term", [(.25, "part")]), ("two thirds", [(.6667, "part")]),
    ("a group of five or more persons", [(5, "person")]), ("a mob of 5 or more people", [(5, "person")]), ("a group of three", [(3, "person")]), ("two persons quarrel", []),
])
def test_other_figures(text, found):
    assert amounts(text) == found


def test_a_month_of_a_year():
    assert read_facts("It came into force in January 2024.").months == {(2024, 1)} and not read_facts("on 1 July 2024").months


@pytest.mark.parametrize(("text", "labels"), [
    ("Under section 187(3), 60 or 90 days is the limit", ["187(3)"]), ("Under section 187(3), 60 to 90 days", ["187(3)"]), ("Under Section 303(2), 1 to 5 years", ["303(2)"]),
    ("Under BNSS section 187(3), 90 days is the limit", ["187(3)"]), ("Under BNS s. 105, 5 to 10 years may be imposed", ["105"]), ("section 105, 5-10 years", ["105"]),
    ("Under section 103(2), 5 or more persons are each liable", ["103(2)"]), ("Section 103(2) and 5 or more persons", ["103(2)"]), ("Under section 303(2), 5,000 rupees", ["303(2)"]),
    ("Under article 22(2), 24 hours is the limit", ["22(2)"]), ("In section 479, 1/2 or 1/3 of the maximum", ["479"]), ("Under section 138, 30 and 15 days are the periods", ["138"]),
    ("Under section 138, 2 conditions matter", ["138"]), ("Under Section 479, 2 kinds of accused", ["479"]), ("Section 187(3)(i)-(ii) sets 90 and 60 days", ["187(3)(i)"]),
    ("Sections 103, 105 and 106 punish homicide", ["103", "105", "106"]), ("sections 34/120B", ["34", "120B"]), ("section 101 r/w section 103", ["101", "103"]),
])
def test_a_figure_after_a_section_is_no_section(text, labels):
    assert section_labels(text) == labels
    assert {a.rpartition(":")[2][1:] for a in read_facts(text).provisions} <= set(labels)


@pytest.mark.parametrize("text", ["Sec 109", "Sec. 109", "S 109 of the BNS", "Section No. 109", "section number 109", "Section-109", "Section: 109", "Section (109)", "u/s 109", "\u00a7109",
                                  "Sections\n- 109"])
def test_the_ways_to_write_a_section(text):
    assert section_labels(f"Attempts fall under {text}.") == ["109"]


def test_a_range_names_its_ends():
    assert read_facts("Sections 101 to 106 of the BNS deal with homicide").sections == {"101", "106"}


@pytest.mark.parametrize(("text", "names"), [
    ("in Lalita Kumari v. Government of Uttar Pradesh", ("lalita", "kumari", "")), ("in Lalita Kumari v. Govt. of U.P.", ("lalita", "kumari", "")),
    ("In Kehar Singh v/s Delhi Administration", ("kehar", "singh", "delhi")), ("In Kehar Singh -v- State", ("kehar", "singh", "")), ("In Kehar Singh, the Supreme Court held", ("kehar", "singh", "")),
    ("Kehar Singh's case", ("kehar", "singh", "")), ("the Nirbhaya judgment", ("nirbhaya", "")), ("In re Kehar Singh", ("kehar", "singh", "")), ("In State v. Nathuram", ("nathuram",)),
])
def test_the_ways_to_name_a_case(text, names):
    assert read_facts(text).parties == (names,)


@pytest.mark.parametrize("text", ["the Supreme Court judgment", "In India, the Supreme Court held", "This case is about theft", "the High Court's decision", "In New Delhi, the High Court held",
                                  "the Constitution Bench ruling", "In March 2011, the Supreme Court held", "In the Indian Penal Code, the court has a choice", "the FIR case", "In such a case the court"])
def test_what_names_no_case(text):
    assert read_facts(text).parties == ()


def test_only_a_section_without_an_act_is_one_of_the_act_it_stands_in():
    found = read_facts("Whoever commits an offence under section 104 of this Sanhita ... Replaces IPC s. 302.", source=True, code="BNS").provisions
    assert "act:BNS:s104" in found and "act:IPC:s302" in found and "act:BNS:s302" not in found
