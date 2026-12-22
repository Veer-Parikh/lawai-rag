"""Where in a section some words stand. The texts are shortened from the official copies."""
from __future__ import annotations

import pytest

from bharat_law.retrieval.clauses import central_text, clause_span, is_note, name_at

ARREST = ("(1) No person who is arrested shall be denied the right to consult a legal practitioner. 1. Subs. by the Constitution (First Amendment) Act, 1951, s. 2 "
          "(w.e.f. 18-6-1951). (Part III.—Fundamental Rights) (2) Every person who is arrested shall be produced before the nearest magistrate. (3) Nothing in clauses (1) and "
          "(2) shall apply to an enemy alien.")
DEATH = ("Statements by a person who is dead are relevant in the following cases:–– (1) When it relates to cause of death.––When the statement is made as to the cause of his death. "
         "(2) or is made in course of business.––When the statement was made in the ordinary course of business. (5) or relates to existence of relationship;––When the statement relates to it. "
         "(3) or against interest of maker.––When it is against his interest.")
MURDER = ("Culpable homicide is murder,–– (a) if the act is done with the intention of causing death; or (b) if the injury is likely to cause death. Illustrations. (a) A shoots Z. "
          "Exception 1.—Culpable homicide is not murder if the offender lost control by sudden provocation: Provided that the provocation is not,–– (a) sought by the offender. "
          "Explanation.—Whether the provocation was grave is a question of fact. Exception 4.—It is not murder if it is done in a sudden fight.")
PUNISHMENTS = "The punishments are— (a) Death; (b) Imprisonment for life; (c) Imprisonment, which is of two descriptions, namely:— (1) Rigorous; (2) Simple; (d) Fine."
POWER = ("(1) Any officer may investigate a case. (3) Any Magistrate may order such an investigation. STATE AMENDMENT Maharashtra Amendment of section 156.—In section 156, after "
         "sub-section (3), add:— “(4) No Magistrate shall order it without sanction.” [Vide Maharashtra Act 33 of 2016, s. 2.]")


@pytest.mark.parametrize(("text", "words", "name"), [
    (ARREST, "Every person", "(2)"),  # a page heading stands before the number
    (ARREST, "No person", "(1)"),
    (ARREST, "Nothing in clauses", "(3)"),
    (DEATH, "When the statement was made in the ordinary", "(2)"),
    (DEATH, "When the statement relates to it", "(5)"),
    (DEATH, "Statements by a person", ""),
    (MURDER, "(a) if the act", ""),
    (MURDER, "(a) A shoots Z", ", Illustrations"),
    (MURDER, "Culpable homicide is not murder if", ", Exception 1"),
    (MURDER, "Provided that the provocation", ", Exception 1, proviso"),
    (MURDER, "Whether the provocation", ", Explanation"),
    (MURDER, "It is not murder", ", Exception 4"),
    (PUNISHMENTS, "(1) Rigorous", ""),  # items of clause (c), not sub-sections
    (POWER, "Any Magistrate", "(3)"),
])
def test_words_are_named_by_what_stands_before_them(text, words, name):
    assert name_at(text, text.index(words)) == name


def test_a_number_that_may_or_may_not_open_a_sub_section_leaves_the_name_out():
    scrambled = "(1) Bail may be granted. (2) The Court may refuse the relief sought in the (6) If a trial is not concluded within sixty days, he shall be released. (3) Rules may be made."
    assert name_at(scrambled, scrambled.index("If a trial")) == ""
    assert name_at(scrambled, scrambled.index("Rules")) == "(3)"


def test_a_clause_that_goes_on_after_an_explanation_does_not_belong_to_it():
    text = "“Sexual harassment” means— (a) physical contact. Explanation.—Contact includes touching. (b) a demand for sexual favours. (c) showing pornography."
    assert name_at(text, text.index("a demand")) == "" and name_at(text, text.index("Contact includes")) == ", Explanation"


@pytest.mark.parametrize(("text", "label", "begins", "ends"), [
    (ARREST, "(2)", "(2) Every person", "nearest magistrate."),
    (DEATH, "(1)", "(1) When it relates", "cause of his death."),
    (DEATH, "(5)", "(5) or relates", "relates to it."),
    (MURDER, "(a)", "(a) if the act", "causing death; or"),
    (MURDER, "(b)", "(b) if the injury", "cause death."),
    (POWER, "(3)", "(3) Any Magistrate", "such an investigation."),
    ("(1) In this Act,— (a) court means a judge; (b) officer means any person. (2) Other words have their meaning.", "(1)(b)", "(b) officer", "any person."),
])
def test_the_text_of_one_clause(text, label, begins, ends):
    begin, end = clause_span(text, label)
    assert text[begin:end].startswith(begins) and text[begin:end].rstrip().endswith(ends)


@pytest.mark.parametrize(("text", "label"), [(POWER, "(4)"), (PUNISHMENTS, "(1)"), (ARREST, "(9)"), (MURDER, "(2)")])
def test_a_clause_that_is_not_certain_has_no_text(text, label):
    assert clause_span(text, label) is None


def test_what_a_state_changed_for_itself_is_not_the_central_text():
    assert central_text(POWER).endswith("order such an investigation.")
    unmarked = "(1) Dowry shall be transferred to the woman. Haryana Amendment of section 6 of parliament Act 28 of 1961.—In sub-section (2) the words shall be [Vide Haryana Act 38 of 1976, s. 3]"
    assert central_text(unmarked).startswith("(1) Dowry shall be transferred") and "sub-section (2)" not in central_text(unmarked)
    assert central_text("In section 156 of the Code in its application to the State of Maharashtra, add a proviso. [Vide Maharashtra Act 33 of 2016, s. 2.]") == ""
    assert central_text(ARREST) == ARREST


@pytest.mark.parametrize(("sentence", "note"), [
    ("Cf. the Indian Penal Code (45 of 1860), Explanation 4 to s. 108.", True),
    ("Art. 38 renumbered as cl. (1) by the Constitution (Forty-fourth Amendment) Act, 1978, s. 9 (w.e.f.", True),
    ("Subs. by Act 26 of 1955, s. 117 and the Sch., for “transportation for life”.", True),
    ("The word “or” omitted by Act 25 of 2005, s. 2.", True),
    ("[Vide West Bengal Act, 25 of 1992, s. 4.]", True),
    ("The Indian Penal Code has been extended to Berar by the Berar Laws Act, 1941 (4 of 1941) and has been declared in force in", True),
    ("(1) The Indian Penal Code is hereby repealed.", False),
    ("Whoever commits theft shall be punished with 2[imprisonment for life].", False),
    ("References to any section repealed by this Act shall be read as references to this Act.", False),
])
def test_editors_notes(sentence, note):
    assert is_note(sentence) is note
