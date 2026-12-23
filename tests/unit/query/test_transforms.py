from __future__ import annotations

import asyncio
import json
import logging
import time

import pytest

from bharat_law.generation.llm import LLMResult, LLMUnavailable
from bharat_law.query.transforms import TransformFailed, Transforms


class FakeLLM:
    def __init__(self, *replies, delay: float = 0) -> None:
        self.replies, self.requests, self.delay = list(replies), [], delay

    async def generate(self, req):
        self.requests.append(req)
        await asyncio.sleep(self.delay)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply if isinstance(reply, str) else json.dumps(reply), req.model, 1, 1, False, 1)


def rewrite(reply, question="and for a second offence?", history=("What is the punishment under section 379 IPC?",), **options):
    llm = FakeLLM(reply, **options)
    transforms = Transforms(lambda: llm, model="m", timeout_s=.2)
    return asyncio.run(transforms.standalone(question, history)), llm


def test_a_follow_up_becomes_a_complete_question():
    text, llm = rewrite({"question": "What is the punishment for a second offence under section 379 IPC?"})
    assert text == "What is the punishment for a second offence under section 379 IPC?"
    request = llm.requests[0]
    assert "section 379 IPC" in request.prompt and "second offence" in request.prompt
    assert request.temperature == 0 and request.response_json_schema["required"] == ["question"]


@pytest.mark.parametrize("reply", [
    {"question": "What is the punishment under BNS section 303?"},  # nobody typed 303: the model remembered it
    {"question": "What is the punishment for a second offence under section 379 of the NDPS Act?"},
    {"question": "What did the Supreme Court hold in AIR 1983 SC 473?"},
    {"question": ""},
    {"question": "x" * 600},
    {"answer": "Three years."},
    "not json",
])
def test_a_rewrite_that_adds_facts_or_is_broken_is_refused(reply):
    with pytest.raises(TransformFailed):
        rewrite(reply)


def test_what_the_conversation_named_may_be_combined():
    history = ("What does section 302 IPC say?",)
    assert "304" in rewrite({"question": "What does section 304 IPC say?"}, "and 304?", history)[0]
    question = "Which BNS section corresponds to section 302 IPC?"
    assert rewrite({"question": question}, "and under the BNS?", history)[0] == question


@pytest.mark.parametrize("problem", [LLMUnavailable("quota"), RuntimeError("bug in the client, with my question in it")])
def test_an_outage_is_reported_without_the_question(problem, caplog):
    with caplog.at_level(logging.DEBUG), pytest.raises(TransformFailed) as failed:
        rewrite(problem)
    assert "second offence" not in caplog.text + str(failed.value) and "in it" not in caplog.text + str(failed.value)


def test_a_waiting_user_is_not_left_waiting():
    with pytest.raises(TransformFailed, match="did not answer in time"):
        rewrite({"question": "late"}, delay=1)


def test_no_key_is_reported():
    def no_llm():
        from bharat_law.generation.llm import LLMNotConfigured
        raise LLMNotConfigured("set BL_GEMINI__API_KEY")
    with pytest.raises(TransformFailed, match="not configured"):
        asyncio.run(Transforms(no_llm, model="m", timeout_s=1).standalone("and that?", ("one",)))


def test_other_wordings_of_a_question():
    llm = FakeLLM({"questions": ["Is a dying statement admissible?", "is a dying statement admissible?", "dying declaration", " ", "a", "b"]})
    transforms = Transforms(lambda: llm, model="m", timeout_s=1)
    found = asyncio.run(transforms.other_wordings("dying declaration", 3))
    assert found == ("Is a dying statement admissible?", "a", "b")  # no copies, not the question itself


def test_an_invented_passage():
    llm = FakeLLM({"passage": "Whoever commits theft shall be punished."})
    assert asyncio.run(Transforms(lambda: llm, model="m", timeout_s=1).invented_passage("theft")).startswith("Whoever")


@pytest.mark.parametrize(("history", "question", "reply"), [
    ("Section 302 IPC", "and under the BNS?", "What does section 302 BNS say?"),  # the number moved to another Act: not murder
    ("What does section 41 CrPC say?", "and in the new code?", "What does section 41 BNSS say?"),
    ("punishment for hoarding", "which Act is that?", "Is hoarding punishable under the Essential Commodities Act?"),
    ("death penalty for murder", "what is the leading case on that?", "What did Bachan Singh say on the death penalty for murder?"),
    ("arrest without a warrant", "any guidelines on that?", "What are the Arnesh Kumar guidelines on arrest without a warrant?"),
    ("Section 302 IPC", "and on 1 June 2020?", "What does section 302 IPC say?"),  # the day is lost
])
def test_a_rewrite_that_adds_or_loses_a_fact_is_refused(history, question, reply):
    with pytest.raises(TransformFailed, match="refused"):
        rewrite({"question": reply}, question, (history,))


@pytest.mark.parametrize(("history", "question", "reply"), [
    ("Section 302 IPC", "and 304?", "What does section 304 IPC say?"),
    ("Section 302 IPC", "and under the new law?", "Which section of the Bharatiya Nyaya Sanhita corresponds to section 302 of the Indian Penal Code?"),
    ("Section 302 IPC", "any Supreme Court judgment on that?", "Are there any Supreme Court judgments on Section 302 IPC?"),
    ("Section 302 IPC", "and on 1 June 2020?", "Was section 302 IPC in force on 1st June 2020?"),
    ("Can an FIR be quashed?", "by which court?", "Which High Court or other Court in India can quash an FIR?"),
    ("what did lalita kumari decide", "and what about delay?", "What did Lalita Kumari decide about delay?"),
])
def test_a_rewrite_with_what_was_typed_is_accepted(history, question, reply):
    assert rewrite({"question": reply}, question, (history,))[0] == reply


def test_search_texts_that_name_a_section_nobody_typed_are_dropped():
    llm = FakeLLM({"questions": ["killing a person", "murder under section 302 IPC", "homicide"]}, {"passage": "Punished under section 302 IPC."})
    transforms = Transforms(lambda: llm, model="m", timeout_s=.2)
    assert asyncio.run(transforms.other_wordings("murder", 3)) == ("killing a person", "homicide")
    with pytest.raises(TransformFailed):
        asyncio.run(transforms.invented_passage("murder"))


def test_two_questions_at_once_share_one_client():
    made = []

    def make():
        time.sleep(.05)
        made.append(FakeLLM({"passage": "a"}, {"passage": "b"}))
        return made[-1]

    async def both():
        transforms = Transforms(make, model="m", timeout_s=2)
        await asyncio.gather(transforms.invented_passage("x"), transforms.invented_passage("y"))
    asyncio.run(both())
    assert len(made) == 1


@pytest.mark.parametrize(("history", "question", "reply"), [
    ("Was the IPC in force on 1 June 2024?", "and on 1 July 2024?", "Was the IPC in force on 1 June 2024?"),  # the earlier day again
    ("Is BNS 103 in force?", "and before 1 July 2024?", "Was BNS 103 in force on 1 July 2024?"),
    ("Is BNS 103 in force?", "and the IPC?", "Was the IPC in force on 1 June 2020?"),  # nobody named a day
    ("Is IPC 302 in force?", "what about 304?", "Is BNS 304 in force?"),
    ("Which new section replaced IPC 302?", "what about 304?", "Is BNS 304 in force?"),
    ("Is IPC 302 in force?", "what about cheating?", "Is cheating an offence under the BNS?"),
])
def test_a_rewrite_that_changes_the_day_or_the_act_is_refused(history, question, reply):
    with pytest.raises(TransformFailed, match="refused"):
        rewrite({"question": reply}, question, (history,))


@pytest.mark.parametrize(("history", "question", "reply"), [
    ("article 21", "does it cover privacy?", "Does Article 21 of the Constitution cover privacy?"),
    ("Section 302 IPC", "and 498 A?", "What does section 498A IPC say?"),
    ("Section 302 IPC", "and 304?", "What does section 304 of the Indian Penal Code, 1860 say?"),
    ("Is the IPC in force?", "and on 01/07/2024?", "Was the IPC in force on 1 July 2024?"),
    ("What does BNS 103(1) say?", "and (2)?", "What does BNS 103(2) say?"),
    ("Was the IPC in force on 1 June 2024?", "and the CrPC?", "Was the CrPC in force on 1 June 2024?"),
    ("Section 302 IPC", "what is the new section?", "Which BNS section replaced section 302 IPC?"),
])
def test_a_correct_rewrite_is_not_refused(history, question, reply):
    assert rewrite({"question": reply}, question, (history,))[0] == reply
