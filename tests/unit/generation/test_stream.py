"""From a question to events: who may write an answer, what is shown of it, and how it ends when something fails."""
from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import replace
from datetime import date

import pytest

from bharat_law.cache.answers import AnswerStore
from bharat_law.cache.search import Found
from bharat_law.core.config import Settings
from bharat_law.core.metrics import REGISTRY
from bharat_law.generation.llm import (
    DailyBudgetExceeded,
    LLMBusy,
    LLMIncomplete,
    LLMNotConfigured,
    LLMResult,
    LLMUnavailable,
)
from bharat_law.generation.prompts import NO_ANSWER
from bharat_law.generation.stream import Answerer, Failed, Final, Meta, NotReady, Token
from bharat_law.guardrails.input import InputCheck
from bharat_law.guardrails.output import DISCLAIMER
from bharat_law.query.entities import Entities
from bharat_law.query.types import QueryPlan, QuestionError, Step
from bharat_law.retrieval.orchestrator import RetrievalUnavailable
from bharat_law.retrieval.types import Answer, Gate, RetrievalResult, SearchFilters, Statement
from tests.unit.cache.conftest import FakeRedis
from tests.unit.guardrails.test_output import GOOD, RESULT

TODAY = date(2026, 12, 24)
QUESTION = "what is the punishment for murder"
WRONG = "Murder is punished under section 777 of the Bharatiya Nyaya Sanhita [1]."


class Pieces:
    """A language model that says what the test wants: words, pauses in seconds, and errors."""

    def __init__(self, *script) -> None:
        self.script, self.requests, self.closed, self.asked = script or (GOOD,), [], 0, []

    async def stream(self, req):
        self.requests.append(req)
        try:
            for step in self.script:
                if isinstance(step, Exception):
                    raise step
                if isinstance(step, float):
                    await asyncio.sleep(step)
                else:
                    yield step
        finally:
            self.closed += 1

    async def generate(self, req):
        self.asked.append(req)
        return LLMResult(self.script[0], req.model, 1, 1, False, 1)


class Search:
    """What was found, whatever is asked."""

    def __init__(self, result=RESULT, *, key="plan-1", error=None, **plan) -> None:
        self.result, self.key, self.error, self.fresh, self.screened = result, key, error, [], []
        self.check = plan.pop("check", InputCheck(QUESTION, (), None, False))
        self.plan = QueryPlan(raw_hash="hash", text=self.check.text, **plan)

    async def find(self, question, *, filters=None, session=None, fresh=False, screen=None):
        self.fresh.append(fresh)
        if screen is not None:
            self.screened.append(await screen(question))
            if self.screened[-1]:
                return Found(self.plan, replace(self.result, route="refuse", gate=Gate("LOW", ("not a question",), None)), replace(self.check, injection="model"))
        if self.error:
            raise self.error
        return Found(self.plan, self.result, replace(self.check, text=question) if self.check.text == QUESTION else self.check, None, self.key)


@pytest.fixture
def make(store):
    def build(search=None, llm=None, *, today=TODAY, answers=None, **settings):
        made = Settings(_env_file=None, **settings)
        llm = llm or Pieces()
        return Answerer(search or Search(), made, llm=llm, answers=answers or AnswerStore(store, ttl_s=60), today=lambda: today), llm
    return build


@pytest.fixture
def store():
    from bharat_law.cache.store import RedisStore
    return RedisStore(FakeRedis(), pause_s=10)


async def ask(answerer, question=QUESTION, **options):
    async with aclosing(answerer.events(await answerer.prepare(question, **options))) as events:
        return [event async for event in events]


def count(name, **labels):
    return REGISTRY.get_sample_value(name, labels) or 0


# -- an answer -------------------------------------------------------------------------------------------------------------------

async def test_a_written_answer(make):
    before, first = count("bl_answers_total", state="answered", source="llm"), count("bl_answer_seconds_count", part="first_token", source="llm")
    answerer, llm = make(llm=Pieces(*(w + " " for w in GOOD.split())))
    meta, *tokens, final = await ask(answerer)
    assert isinstance(meta, Meta) and meta.found.result is RESULT and (meta.model, meta.prompt) == ("gemini-2.5-flash", "v1")
    assert all(isinstance(t, Token) for t in tokens) and "".join(t.text for t in tokens).strip() == GOOD
    assert isinstance(final, Final) and (final.state, final.source, final.text, final.cited, final.tier) == ("answered", "llm", GOOD, (1,), "HIGH")
    assert final.disclaimer == DISCLAIMER and final.flags == () and final.age_s is None
    assert 0 <= final.timings_ms["search"] <= final.timings_ms["first_token"] <= final.timings_ms["total"]
    request = llm.requests[0]
    assert "You are Bharat Law" in request.system and QUESTION in request.prompt and QUESTION not in request.system
    assert (request.thinking_tokens, request.temperature, request.max_output_tokens) == (0, .1, 1024)
    assert count("bl_answers_total", state="answered", source="llm") == before + 1
    assert count("bl_answer_seconds_count", part="first_token", source="llm") == first + 1


async def test_the_final_text_is_the_repaired_one_and_the_flags_are_told(make):
    answerer, _ = make(llm=Pieces(f"**Murder** see https://example.com [9]. {GOOD}"))
    final = (await ask(answerer))[-1]
    assert final.state == "answered" and "https" not in final.text and "[9]" not in final.text
    assert {f.kind for f in final.flags} == {"markup", "unknown_citation"}


async def test_the_status_of_a_repealed_source_is_told_by_code(make):
    answerer, _ = make(llm=Pieces("Before that, murder was punished with death or imprisonment for life, and a fine [2]."))
    final = (await ask(answerer))[-1]
    assert final.state == "answered" and any("IPC s. 302" in n and "repealed" in n for n in final.notices)


async def test_a_follow_up_is_written_for_the_question_it_became(make):
    whole = "What is the punishment for murder under the IPC?"
    search = Search(steps=(Step("normalize", "x"), Step("rewrite", whole)), check=InputCheck("and under the old law?", (), None, False))
    answerer, llm = make(search)
    await ask(answerer, "and under the old law?")
    assert "<question>and under the old law?</question>" in llm.requests[0].prompt and f"<understood_as>{whole}</understood_as>" in llm.requests[0].prompt
    answerer, llm = make(Search(filters=SearchFilters(as_of=date(2020, 6, 1))))
    await ask(answerer)
    assert "<understood_as>" not in llm.requests[0].prompt and "1 June 2020" in llm.requests[0].prompt


# -- no answer -------------------------------------------------------------------------------------------------------------------

LOW = RetrievalResult([], [], Gate("LOW", ("Nothing relevant was found.",), None), {}, "c", "v1", True)


@pytest.mark.parametrize(("result", "state"), [
    (LOW, "abstained"),
    (replace(RESULT, gate=Gate("LOW", ("Nothing found is relevant enough to the question.",), .1)), "abstained"),
    (replace(LOW, route="clarify", gate=Gate("LOW", ("Which Act is meant?",), None)), "clarify"),
    (replace(LOW, route="refuse", gate=Gate("LOW", ("This is about the law of another country.",), None)), "refused"),
])
async def test_without_evidence_the_model_is_never_asked(make, result, state):
    answerer, llm = make(Search(result))
    _, final = await ask(answerer)
    assert not llm.requests and (final.state, final.source, final.cited, final.disclaimer) == (state, "none", (), "")
    assert result.gate.reasons[0] in final.text


async def test_an_answer_from_the_records_needs_no_model(make):
    answer = Answer("crosswalk", (Statement("IPC s. 302 corresponds to BNS s. 103(1).", ("x",), (2, 1)), Statement("The mapping was verified.", ("y",))))
    answerer, llm = make(Search(replace(RESULT, route="fast", answer=answer)))
    _, final = await ask(answerer)
    assert not llm.requests and (final.state, final.source, final.cited) == ("answered", "records", (2, 1))
    assert final.text == "IPC s. 302 corresponds to BNS s. 103(1) [2][1].\nThe mapping was verified." and final.disclaimer == DISCLAIMER


async def test_a_question_about_the_words_of_a_section_is_for_the_model(make):
    """The records say "IPC s. 302 is repealed". Whoever asks for the punishment has no answer with that."""
    answer = Answer("exact_lookup", (Statement("IPC s. 302 was repealed on 1 July 2024.", ("x",), (2,)),))
    fast = replace(RESULT, route="fast", answer=answer)
    for words, source in ((("murder",), "llm"), ((), "records")):
        answerer, llm = make(Search(fast, route="fast", intent="exact_lookup", check=InputCheck("302 ipc", (), None, False), entities=Entities(words=words)))
        *_, final = await ask(answerer)
        assert (final.state, final.source, len(llm.requests)) == ("answered", source, int(source == "llm"))
    answerer, llm = make(Search(replace(fast, gate=Gate("LOW", ("Not certain.",), None)), route="fast", intent="exact_lookup", entities=Entities(words=("murder",))))
    *_, final = await ask(answerer)
    assert final.source == "records" and not llm.requests  # rule R3


@pytest.mark.parametrize("pieces", [
    (NO_ANSWER,), ("The sources ", "do not answer", " this question."), ("\n" + NO_ANSWER + " However, I remember that ", "section 9 says so [1]."),
])
async def test_the_fixed_sentence_is_never_shown_as_a_token(make, pieces):
    answerer, llm = make(llm=Pieces(*pieces))
    _, final = await ask(answerer)  # no token between them
    assert (final.state, final.source, final.cited) == ("abstained", "llm", ()) and "remember" not in final.text and llm.closed == 2  # it is asked twice


# -- a second look when the model declines ------------------------------------------------------------------------------------------

class Looks(Pieces):
    """Says something else each time it is asked."""

    def __init__(self, *scripts) -> None:
        super().__init__()
        self.scripts = list(scripts)

    async def stream(self, req):
        self.script = self.scripts.pop(0)
        async with aclosing(super().stream(req)) as pieces:
            async for piece in pieces:
                yield piece


async def test_a_model_that_declines_is_asked_once_more_with_time_to_think(make):
    """Gemini declined "marital rape exception" with the exception among its sources, and found it in each of four tries with some thinking."""
    answerer, llm = make(llm=Looks((NO_ANSWER,), (GOOD,)))
    before = count("bl_second_looks_total", result="answered")
    _, *tokens, final = await ask(answerer)
    assert (final.state, final.text) == ("answered", GOOD) and "".join(t.text for t in tokens) == GOOD and count("bl_second_looks_total", result="answered") == before + 1
    first, second = llm.requests
    assert (first.thinking_tokens, second.thinking_tokens) == (0, 512) and second.max_output_tokens == first.max_output_tokens + 2048  # room for thinking
    assert replace(second, thinking_tokens=0, max_output_tokens=first.max_output_tokens) == first


async def test_two_refusals_are_an_abstention(make):
    answerer, llm = make(llm=Looks((NO_ANSWER,), (NO_ANSWER,)))
    _, final = await ask(answerer)
    assert final.state == "abstained" and len(llm.requests) == 2


async def test_the_second_answer_is_checked_like_the_first(make, store):
    before = count("bl_second_looks_total", result="withheld")
    assert (await ask(make(llm=Looks((NO_ANSWER,), (WRONG,)))[0]))[-1].state == "withheld"
    assert count("bl_second_looks_total", result="withheld") == before + 1 and not store._client.data


@pytest.mark.parametrize("pieces", [
    ("The sources do not contain ", "any information on this."), ("The provided sources", " do not say anything about it."), ("None of the sources ", "answers this. ", "The sources do not mention it."),
    ("Th", "e sour", "ces do n", "ot answer this question."), ("Unfortu", "nately, the pro", "vided sources provide", "d here do n", "ot say it."), ("Non", "e of th", "e sources answers this. The sources do not mention it."),
])
async def test_a_refusal_in_other_words_is_not_shown_and_asked_again(make, pieces):
    answerer, llm = make(llm=Looks(pieces, (GOOD,)))
    _, *tokens, final = await ask(answerer)
    assert (final.state, final.text) == ("answered", GOOD) and "".join(t.text for t in tokens) == GOOD and len(llm.requests) == 2


async def test_two_drafts_are_never_joined(make):
    """What was shown cannot be taken back, so after it nobody is asked again."""
    answerer, llm = make(llm=Looks(("Murder is punished with a fine only. ", "The sources do not give more."), (GOOD,)))
    _, *tokens, final = await ask(answerer)
    assert final.state == "abstained" and len(llm.requests) == 1 and GOOD not in "".join(t.text for t in tokens)


async def test_a_part_of_an_answer_is_an_answer(make):
    text = "The sources do not answer this question for juveniles. For adults, murder is punished with death [1]."
    answerer, llm = make(llm=Pieces(text[:41], text[41:70], text[70:]))
    _, *tokens, final = await ask(answerer)
    assert (final.state, final.text) == ("answered", text) and "".join(t.text for t in tokens) == text and len(llm.requests) == 1


@pytest.mark.parametrize("said", [(5.0, GOOD), (ValueError("400 INVALID_ARGUMENT"),)], ids=["too slow", "not one of ours"])
async def test_a_second_look_can_go_wrong_in_every_way(make, store, caplog, said):
    before = count("bl_second_looks_total", result="failed")
    answerer, llm = make(llm=Looks((NO_ANSWER,), said), answer={"first_token_s": .05})
    _, final = await asyncio.wait_for(ask(answerer), 2)
    assert final.state == "abstained" and count("bl_second_looks_total", result="failed") == before + 1 and llm.closed == 2 and not store._client.data
    if isinstance(said[0], ValueError):  # that is our own mistake, and somebody has to hear of it (R6)
        assert [r.levelname for r in caplog.records] == ["ERROR"] and "ValueError" in caplog.text and "INVALID_ARGUMENT" not in caplog.text


async def test_both_looks_together_have_the_time_of_one_answer(make):
    answerer, llm = make(llm=Looks((.5, NO_ANSWER), ("Murder ", .3, "is ", .4, "punished with death [1].")), answer={"first_token_s": .9, "total_s": 1.0})
    events = await asyncio.wait_for(ask(answerer), 4)
    assert isinstance(events[-1], Failed) and events[-1].kind == "timeout" and llm.closed == 2


async def test_who_leaves_during_the_second_look_stops_it(make, store):
    answerer, llm = make(llm=Looks((NO_ANSWER,), ("Murder ", "is ", 5.0, "punished")))
    async with aclosing(answerer.events(await answerer.prepare(QUESTION))) as events:
        async for event in events:
            if isinstance(event, Token):
                break
    assert llm.closed == 2 and not store._client.data


@pytest.mark.parametrize("error", [LLMBusy("wait"), LLMUnavailable("503"), DailyBudgetExceeded("200"), LLMIncomplete("MAX_TOKENS")])
async def test_without_a_second_look_the_first_one_counts(make, store, error):
    before = count("bl_second_looks_total", result="failed")
    answerer, _ = make(llm=Looks((NO_ANSWER,), (error,)))
    _, final = await ask(answerer)
    assert final.state == "abstained" and count("bl_second_looks_total", result="failed") == before + 1
    assert not store._client.data  # perhaps the next one gets the answer


async def test_a_second_answer_that_breaks_off_is_an_error(make):
    """The user has seen a part of it."""
    assert (await ask(make(llm=Looks((NO_ANSWER,), (GOOD, LLMUnavailable("503"))))[0]))[-1].kind == "unavailable"


@pytest.mark.parametrize("settings", [{"flags": {"llm": {"second_look": False}}}, {"answer": {"thinking_tokens": 512}}, {"answer": {"thinking_tokens": None}}])
async def test_when_there_is_no_second_look(make, settings):
    answerer, llm = make(llm=Pieces(NO_ANSWER), **settings)
    assert (await ask(answerer))[-1].state == "abstained" and len(llm.requests) == 1


async def test_an_answer_that_begins_with_what_is_missing_is_read_to_its_end(make):
    answerer, _ = make(llm=Pieces("The sources do not", " answer whether bail is granted, but murder ", "is punished with death or imprisonment for life [1]."))
    _, *tokens, final = await ask(answerer)
    assert final.state == "answered" and [t.text for t in tokens] == [final.text]  # nothing before the first source: it could still be a refusal


async def test_words_that_only_begin_like_it_are_shown(make):
    answerer, _ = make(llm=Pieces("The sources ", "say that murder ", "is punished with death or imprisonment for life [1]."))
    _, *tokens, final = await ask(answerer)
    assert [t.text for t in tokens] == ["The sources say that murder ", "is punished with death or imprisonment for life [1]."] and final.state == "answered"


async def test_a_severe_finding_replaces_the_text(make, caplog):
    before = count("bl_guardrail_triggers_total", stage="output", kind="unsupported_reference")
    answerer, _ = make(llm=Pieces(WRONG))
    final = (await ask(answerer))[-1]
    assert (final.state, final.cited, final.disclaimer) == ("withheld", (), "") and "777" not in final.text + str(final.flags) + caplog.text
    assert [f.kind for f in final.flags] == ["unsupported_reference"]
    assert count("bl_guardrail_triggers_total", stage="output", kind="unsupported_reference") == before + 1


async def test_a_conclusion_about_somebodys_own_case_is_withheld(make):
    said = "You will get bail. Murder is punished with death or imprisonment for life [1]."
    for search, state in ((Search(check=InputCheck(QUESTION, (), None, True)), "withheld"), (Search(intent="advice_seeking"), "withheld"), (Search(), "answered")):
        answerer, _ = make(search, Pieces(said))
        assert (await ask(answerer))[-1].state == state


# -- failures ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("error", "kind"), [
    (DailyBudgetExceeded("200 used"), "quota"), (LLMUnavailable("Gemini still failing (429)"), "unavailable"), (LLMNotConfigured("no key"), "not_configured"),
    (LLMIncomplete("MAX_TOKENS"), "incomplete"), (LLMIncomplete("SAFETY"), "incomplete"), (ValueError("the question was: secret"), "internal"),
])
@pytest.mark.parametrize("before", [(), (GOOD,)], ids=["at once", "in the middle"])
async def test_a_failure_is_one_error_event_and_no_answer(make, caplog, span_exporter, error, kind, before):
    counted = count("bl_answer_errors_total", kind=kind)
    answerer, _ = make(llm=Pieces(*before, error))
    events = await ask(answerer)
    assert isinstance(events[-1], Failed) and events[-1].kind == kind and not [e for e in events if isinstance(e, Final)]
    assert len([e for e in events if isinstance(e, Failed)]) == 1 and count("bl_answer_errors_total", kind=kind) == counted + 1
    seen = events[-1].message + caplog.text + str([(dict(s.attributes), s.status.description, [dict(e.attributes) for e in s.events]) for s in span_exporter.get_finished_spans()])
    assert "secret" not in seen and "question was" not in seen


async def test_a_slow_first_token_ends_as_an_error(make):
    answerer, llm = make(llm=Pieces(5.0, GOOD), answer={"first_token_s": .05})
    events = await asyncio.wait_for(ask(answerer), 2)
    assert [type(e) for e in events] == [Meta, Failed] and events[-1].kind == "timeout" and llm.closed == 1


async def test_an_answer_that_never_ends_is_ended(make):
    answerer, llm = make(llm=Pieces("Murder ", 5.0, "is"), answer={"total_s": .1})
    events = await asyncio.wait_for(ask(answerer), 2)
    assert [type(e) for e in events] == [Meta, Token, Failed] and events[-1].kind == "timeout" and llm.closed == 1


async def test_who_stops_reading_stops_the_model(make):
    before = count("bl_answers_total", state="left", source="none")
    answerer, llm = make(llm=Pieces("Murder ", "is ", 5.0, "punished"))
    async with aclosing(answerer.events(await answerer.prepare(QUESTION))) as events:
        async for event in events:
            if isinstance(event, Token):
                break
    assert llm.closed == 1 and count("bl_answers_total", state="left", source="none") == before + 1


@pytest.mark.parametrize("error", [QuestionError("empty"), RetrievalUnavailable("Qdrant is down")])
async def test_what_fails_before_the_first_event_is_raised(make, error):
    answerer, _ = make(Search(error=error))
    with pytest.raises(type(error)):
        await answerer.prepare(QUESTION)


# -- stored answers -----------------------------------------------------------------------------------------------------------------

async def test_the_same_question_is_written_once(make, store):
    answerer, llm = make()
    first = (await ask(answerer))[-1]
    _, final = await ask(answerer)
    assert len(llm.requests) == 1 and (final.source, final.text, final.cited, final.flags, final.age_s) == ("cache", first.text, first.cited, first.flags, 0)
    raw = str(store._client.data)
    assert QUESTION not in raw and any(k.startswith("bl:answer:") for k in store._client.data)


async def test_an_abstention_of_the_model_is_stored_too(make):
    answerer, llm = make(llm=Pieces(NO_ANSWER))
    await ask(answerer)
    final = (await ask(answerer))[-1]
    assert len(llm.requests) == 2 and (final.state, final.source) == ("abstained", "cache")


@pytest.mark.parametrize(("other", "options"), [
    (Search(), {"question": "What is the punishment for murder?"}),  # the same plan, other words
    (Search(key="plan-2"), {}),
    (Search(), {"answer": {"model": "gemini-2.5-pro"}}),
    (Search(replace(RESULT, evidence=[replace(e, citation=7 - e.citation) for e in RESULT.evidence])), {}),  # [1] is another source now
    (Search(), {"fresh": True}),
    (Search(), {"flags": {"cache": {"exact": False}}}),
])
async def test_when_a_stored_answer_is_not_used(make, other, options):
    await ask(make()[0])
    question, fresh = options.pop("question", QUESTION), options.pop("fresh", False)
    answerer, llm = make(other, **options)
    assert (await ask(answerer, question, fresh=fresh))[-1].source == "llm" and len(llm.requests) == 1 and other.fresh == [fresh]


@pytest.mark.parametrize(("search", "said"), [
    (Search(key=None), GOOD), (Search(check=InputCheck(QUESTION, (), None, True)), GOOD), (Search(), WRONG),
], ids=["no key", "personal", "withheld"])
async def test_what_is_never_stored(make, store, search, said):
    answerer, llm = make(search, Pieces(said))
    await ask(answerer)
    await ask(answerer)
    assert len(llm.requests) == 2 and not store._client.data


async def test_words_that_only_the_question_has_are_not_stored(make, store):
    """Redis gets no text of a question (ADR-0013). An answer can repeat a name or a number from it."""
    said = "Whoever kills Ramesh commits murder, which is punished with death or imprisonment for life [1]."
    answerer, _ = make(llm=Pieces(said))
    question = "somebody killed ramesh, what is the punishment for murder"
    assert (await ask(answerer, question))[-1].state == "answered" and not store._client.data
    await ask(answerer, "what is the punishment if somebody kills a man called Suresh")  # another name: nothing of the question is in it
    assert store._client.data


async def test_a_failed_answer_is_not_stored(make, store):
    await ask(make(llm=Pieces(GOOD, LLMIncomplete("MAX_TOKENS")))[0])
    assert not store._client.data


async def test_without_redis_an_answer_is_written(make, store):
    store._client.down = True
    assert (await ask(make()[0]))[-1].state == "answered"


# -- the check of the question by a model ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("says", "state"), [('{"instruction": true}', "refused"), ('{"instruction": false}', "answered")])
async def test_a_model_can_check_the_question(make, says, state):
    class Both(Pieces):
        async def generate(self, req):
            self.asked.append(req)
            return LLMResult(says, req.model, 1, 1, False, 1)
    search = Search()
    answerer, llm = make(search, Both(), flags={"guardrails": {"injection_llm_check": True}})
    final = (await ask(answerer))[-1]
    assert final.state == state and len(llm.asked) == 1 and len(llm.requests) == (state == "answered")
    assert search.screened == [state == "refused"]  # before the question is planned, remembered or rewritten


@pytest.mark.parametrize(("says", "kind"), [("no idea", "incomplete"), (LLMUnavailable("503"), "unavailable")])
async def test_a_check_without_a_verdict_is_an_error(make, says, kind):
    class Broken(Pieces):
        async def generate(self, req):
            if isinstance(says, Exception):
                raise says
            return LLMResult(says, req.model, 1, 1, False, 1)
    answerer, llm = make(llm=Broken(), flags={"guardrails": {"injection_llm_check": True}})
    with pytest.raises(NotReady) as raised:
        await answerer.prepare(QUESTION)
    assert raised.value.failed.kind == kind and not llm.requests


async def test_our_own_limit_is_not_called_a_slow_model(make):
    assert (await ask(make(llm=Pieces(LLMBusy("10 a minute")))[0]))[-1].kind == "busy"


def test_an_unknown_prompt_is_noticed_at_the_start(make):
    with pytest.raises(ValueError, match="v99"):
        make(answer={"prompt": "v99"})


async def test_events_do_not_print_what_was_asked_or_written(make):
    events = await ask(make(llm=Pieces("Murder ", GOOD))[0])
    assert "urder" not in repr(events[1:]) and QUESTION not in repr(events)
