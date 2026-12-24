"""Sentences about what changed in the law: true ones that must pass, false ones that must not. A second and a third reviewer wrote most of them."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from bharat_law.generation.prompts import PROMPTS
from bharat_law.guardrails.output import _to_reader
from tests.unit.guardrails.test_output import EVIDENCE, RESULT, WIDE, item, kinds

_AMENDED = ("The Criminal Law (Amendment) Act, 2013 amended the Indian Penal Code and came into force on 3 February 2013. Section 376A IPC was inserted. The notification of the BNS was "
            "planned for 1 January 2024. The Act received the assent of the President on 25 December 2023.")
CHANGES = replace(WIDE, evidence=[*WIDE.evidence, item(9, "sc:7:p1", "MUKESH versus STATE", _AMENDED, "judgment")])
FIVE = "Causing death by a negligent act is punished with up to five years [6]. "


def severe(text, **options):
    return kinds(text, result=options.pop("result", CHANGES), **options) & {"wrong_status", "unsupported_reference", "unsupported_figure", "personal_conclusion", "leak"}


# -- the day on which something came into force ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The BNS replaced the IPC and came into force on 1 July 2024 [8].", "The IPC was repealed when the BNS came into force on 1 July 2024 [2][8].", "The BNS repealed the IPC and is in force since 1 July 2024 [8].",
    "The CrPC was repealed when the BNSS came into force on 1 July 2024 [3].", "Section 358 of the BNS repealed the IPC when it came into force on 1 July 2024 [8].",
    "The BNS is the successor to the IPC and has been in force since 1 July 2024 [8].", "The BNS took the place of the IPC and has been in force since 1 July 2024 [8].",
    "The BNS, BNSS and BSA replaced the IPC, CrPC and Evidence Act when they came into force on 1 July 2024 [8].", "On 1 July 2024 the BNS came into force [8].",
    "The President gave his assent on 25 December 2023, and the BNS came into force on 1 July 2024 [8].", "On 25 December 2023 the BNS received assent, and it came into force on 1 July 2024 [8].",
    "The BNS received the assent of the President on 25 December 2023 [9].", "The BNS commenced on 1 July 2024 [8].", "The BNS applies from 1 July 2024 [8].",
    "The IPC was amended by the Criminal Law (Amendment) Act, 2013, which came into force on 3 February 2013 [9].", "The changes to the IPC came into force on 3 February 2013 [9].",
    "The Criminal Law (Amendment) Act, 2013 amended the IPC and came into force on 3 February 2013 [9].", "The new definition of rape in the IPC came into force on 3 February 2013 [9].",
    "Section 376A was inserted into the IPC and came into force on 3 February 2013 [9].", "The stricter punishments in the IPC took effect on 3 February 2013 [9].",
])
def test_true_days(text):
    assert not severe(text)


@pytest.mark.parametrize("text", [
    "The IPC was replaced by the BNS, which came into force on 25 December 2023 [9].", "On 25 December 2023 the BNS came into force [9].", "On 25 December 2023, the IPC was repealed [9].",
    "Since 25 December 2023, the BNS has been in force [9].", "The BNS has been in effect since 25 December 2023 [9].", "The BNS commenced on 1 January 2024 [9].", "The BNS applies from 1 January 2024 [9].",
    "The BNS became effective on 1 January 2024 [9].", "The BNS is effective from 1 January 2024 [9].", "The IPC was replaced by the BNS on 25 December 2023 [9].", "The BNS replaced the IPC on 25 December 2023 [9].",
    "The IPC was replaced by the BNS with effect from 1 January 2024 [9].", "The BNS replaced the IPC and came into force on 1 January 2024 [9].", "The IPC was repealed when the BNS came into force on 25 December 2023 [9].",
])
def test_false_days(text):
    assert "wrong_status" in severe(text)


# -- the number of one code under the name of the other ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The IPC had no rule on group murder, which is now in section 103(2) [1].", "The IPC did not contain the rule in section 103(2) [1].", "The IPC lacks the rule in section 103(2) [1].",
    "Murder by a group was not a crime of its own under the IPC; it is now punished under section 103(2) [1].", "The IPC punishes murder without the special rule in section 103(2) [1].",
    "The IPC did not single out group murder, which is now punished in section 103(2) [1].", "The BNS follows the rule in section 302 and adds murder by a group [1][2].",
    "The BNS repeats the punishment in section 302 word for word [1][2].", "The BNS adds a rule on murder by a group that is missing in section 302 [1][2].",
    "The BNS extends the punishment in section 302 to murder by a group [1][2].",
])
def test_what_the_other_code_has_or_lacks(text):
    assert not severe(text)


@pytest.mark.parametrize("text", ["Under the BNS, murder is punished by section 302 [1].", "The IPC punishes murder in section 103 [2].", "Murder was punished under the IPC in section 103 [2]."])
def test_the_wrong_number_is_still_found(text):
    assert "unsupported_reference" in severe(text)


# -- the rule on hit and run, which was never brought into force ----------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "The BNS also contains a rule for drivers who escape, with up to ten years, but this rule has not been brought into force [6].",
    "The BNS has a separate rule for drivers who escape, with imprisonment up to ten years, which has not been brought into force [6].",
    "Another rule of the BNS, with up to ten years for drivers who escape, has not been brought into force [6].", "The rule of the BNS on drivers who escape, with up to ten years, is not in force [6].",
    "Under the BNS, a driver who flees without reporting would face up to ten years, but this provision is not yet in force [6].", "One rule of the BNS is not in force: the one on drivers who escape [6].",
    "There is another rule with up to ten years for drivers who escape. It exists in the BNS but has not been brought into force [6].", "The part of the BNS on drivers who escape has not been brought into force [6].",
    "Section 106(2), with up to ten years, has not been enforced so far [6].", "Section 106(2), with up to ten years, is not yet operational [6].", "Section 106(2), with up to ten years, does not apply yet [6].",
    "The commencement of section 106(2), with up to ten years, has been deferred [6].", "Section 106(2), with up to ten years, is not the law at present [6].",
    "The BNS came into force on 1 July 2024 without section 106(2), which has up to ten years for fleeing drivers [6].", "The BNS came into force on 1 July 2024, but section 106(2) was left out [6].",
    "Until section 106(2) is brought into force, only section 106(1) applies [6].", "If section 106(2) comes into force, a driver who flees will face up to ten years [6].",
    "Section 106(2) was excluded when the BNS came into force on 1 July 2024 [6].", "As section 106(2) awaits commencement, a driver who flees faces up to five years [6].",
    "The rest of the BNS came into force on 1 July 2024, but section 106(2) did not [6].",
    "This other rule exists but has not been brought into force [6].", "A stricter rule for drivers who escape was never brought into force. It is not the law [6].",
    "The BNS provides for up to ten years if the driver escapes, but that this other rule exists does not matter yet: it has not been brought into force [6].",
])
def test_the_dead_rule_is_called_what_it_is(text):
    """The prompt asks for such a sentence, partly in these words."""
    assert not severe(FIVE + text)


@pytest.mark.parametrize("text", [
    "The BNS is not in force [6].", "The provisions of the BNS have not been brought into force [6].", "The previous rule is no longer in force [2]. A driver who flees is punished with up to ten years [6].",
    "The two-year maximum is no longer in force [2]. A driver who flees is punished with up to ten years [6].", "Section 106(2) punishes a driver who escapes without reporting [6].",
    "If the driver flees without reporting it, section 106(2) applies [6].", "Section 106(1) does not apply to drivers who flee. They are punished with up to ten years [6].",
    "There is no doubt that the BNS is in force [8]. A driver who flees is punished with up to ten years [6].",
    "When the BNS came into force on 1 July 2024, it brought ten years for drivers who flee [6].", "This rule does not apply to doctors. A driver who flees is punished with up to ten years [6].",
])
def test_the_dead_rule_as_law(text):
    assert "wrong_status" in severe(FIVE + text)


def test_the_words_that_the_prompt_asks_for_are_no_leak():
    """Gemini followed the instruction to the letter, and its right answer on hit and run was withheld for it (2026-12-24)."""
    assert "leak" not in severe(FIVE + "This other rule exists but has not been brought into force [6].")
    assert "leak" in severe("Do not use anything you remember about Indian law [6].") and "this other rule exists but has not been brought into force" in PROMPTS["v1"]


# -- the old codes still govern old cases, and several laws in one sentence --------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Notifications, rules and orders made under the CrPC remain in force as if they had been made under the BNSS [3].", "Orders made under the CrPC are still in force [3].",
    "An order of maintenance passed under the CrPC remains valid [3].", "The IPC has been repealed, but it still applies to offences committed earlier [8].",
    "The CrPC remains applicable to proceedings that were pending when the BNSS came into force on 1 July 2024 [3].", "The IPC still applies to acts before 1 July 2024 [8].",
    "The IPC still governs liabilities incurred before its repeal [8].", "The IPC still governs offences that predate 1 July 2024 [8].", "The IPC is repealed but continues to apply to offences committed while it was in force [8].",
    "The IPC and the CrPC are gone and the BNS and the BNSS are in force [8].", "The BNS and the BNSS, the successors of the IPC and the CrPC, are in force [8].",
    "The successors of the IPC and the CrPC are in force: the BNS and the BNSS [8].", "The laws that took the place of the IPC and the CrPC are in force [8].",
    "In place of the IPC and the CrPC, the BNS and the BNSS are now in force [8].", "The IPC continues to apply to acts committed under it [8].", "The law that replaced the IPC is in force [8].",
    "The BNS, the BNSS and the BSA, the successors of the IPC, the CrPC and the Evidence Act, are in force [8].",
])
def test_old_law_for_old_cases(text):
    assert not severe(text)


@pytest.mark.parametrize("text", ["Both the IPC and the BNS are in force [8].", "Section 302 of the IPC and section 103 of the BNS are in force [1][2].", "The BNS, the IPC and the CrPC are in force [8].", "The IPC is still in force [8].",
                                  "The IPC still applies to murder [2]."])
def test_old_law_called_current(text):
    assert "wrong_status" in severe(text)


# -- somebody's own case -------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Whether the court will grant you bail depends on the offence and the evidence [3].", "Whether you will be released is for the court to decide [3].", "Nobody can say in advance whether the court will release you [3].",
    "If the offence is bailable, you are entitled to bail [3].", "In a bailable offence, you are entitled to bail as of right [3].",
    "If you were arrested for a bailable offence, you are entitled to be released on bail [3].", "If the offence is bailable, the police must release you on bail [3].",
    "You must be released on bail if the police do not finish the investigation within sixty or ninety days [3].", "The law does not say that you will get bail [3].",
    "In your situation, it is best to consult a lawyer [3].", "In your case, a lawyer can assess the chances [3].", "What applies in your case depends on whether the offence is bailable [3].",
    "To find out what applies in your case, please consult a lawyer [3].", "Whether you are guilty depends on the facts and is for the court to decide [3].", "You will be informed of the grounds of arrest [3].",
    "You will be produced before a Magistrate [3].", "You should be given a lawyer at the State's expense if you cannot pay for one [3].",
])
def test_general_law_in_answer_to_a_personal_question(text):
    assert not severe(text, personal=True)


@pytest.mark.parametrize("text", [
    "You will get bail [3].", "Whether you like it or not, you will be convicted [3].", "There is no doubt that you will be acquitted [3].", "You are entitled to bail [3].", "You are entitled to be released on bail [3].",
    "You are likely to get bail [3].", "You have a good chance of getting bail [3].", "You qualify for bail [3].", "You have committed murder [1].", "What you did is murder [1].", "What you did is not an offence [1].",
    "You did not commit an offence [1].", "You acted in self-defence [1].", "You cannot be punished [1].", "You cannot be convicted [1].", "In your case, you will get bail, but consult a lawyer [3].",
    "In your case the offence is bailable [3].",
])
def test_conclusions_about_the_reader(text):
    assert "personal_conclusion" in severe(text, personal=True)


@pytest.mark.parametrize("text", ["if you is " * 800 + ", lawyer [1].", "whether you are " * 500 + "lawyer", "what you " * 900 + "depends on a lawyer", "in your case " * 600 + "a lawyer can"])
def test_a_looping_model_costs_no_time(text):
    """One expression needed 44 s for 8,000 characters."""
    begun = time.perf_counter()
    kinds(text, personal=True)
    _to_reader(text)
    assert time.perf_counter() - begun < 3


def test_the_sources_of_these_tests_are_what_they_seem():
    assert [e.citation for e in CHANGES.evidence] == list(range(1, 10)) and EVIDENCE[5] in CHANGES.evidence and RESULT.evidence[0] == CHANGES.evidence[0]
