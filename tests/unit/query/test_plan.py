from __future__ import annotations

import asyncio
import json
from datetime import date

import numpy as np
import pytest

from bharat_law.core.config import Settings
from bharat_law.generation.llm import LLMResult, LLMUnavailable
from bharat_law.query.intent import examples
from bharat_law.query.plan import Planner
from bharat_law.query.types import QuestionError
from bharat_law.retrieval.types import SearchFilters

TODAY = date(2026, 12, 22)
SESSION = "3f2b8c1e-session"
GROUPS = list(examples())


class FakeLLM:
    def __init__(self, *replies) -> None:
        self.replies, self.requests = list(replies), []

    async def generate(self, req):
        self.requests.append(req)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(json.dumps(reply), req.model, 1, 1, False, 1)


def planner(*replies, looks_like: str = "conceptual", embeds=None, **flags) -> tuple[Planner, FakeLLM]:
    """``looks_like``: the group of examples every question of the test is nearest to."""
    llm = FakeLLM(*replies)
    settings = Settings(_env_file=None, flags={"query": flags})
    where = {text: n for n, group in enumerate(GROUPS) for text in examples()[group]}

    async def embed(texts):
        if embeds is not None:
            embeds.extend(texts)
        return [np.eye(len(GROUPS), dtype=np.float32)[where.get(t, GROUPS.index(looks_like))] for t in texts]

    return Planner(settings, embed=embed, make_llm=lambda: llm, today=lambda: TODAY), llm


def widened(made, question):
    async def both():
        return await made.widen(await made.plan(question))
    return asyncio.run(both())


def plan(question, *, filters=None, **options):
    made, _ = planner(**options)
    return asyncio.run(made.plan(question, filters=filters))


@pytest.mark.parametrize(("question", "intent", "route"), [
    ("Section 302 IPC", "exact_lookup", "fast"),
    ("Which BNS section replaced 420 IPC?", "crosswalk", "fast"),
    ("Is IPC 302 still in force?", "temporal_status", "fast"),
    ("IPC 302 vs BNS 103", "compare", "fast"),
    ("when can police arrest", "conceptual", "search"),
    ("Supreme Court on bail", "case_law", "search"),
    ("should I plead guilty", "advice_seeking", "search"),
    ("and what is the punishment for that?", "follow_up", "clarify"),
    ("what was held in it?", "follow_up", "clarify"),
    ("should I do that?", "follow_up", "clarify"),
    ("what is the difference between them?", "follow_up", "clarify"),
    ("any Supreme Court judgment on that?", "follow_up", "clarify"),
    ("section 302", "exact_lookup", "clarify"),
])
def test_every_intent_has_its_route(question, intent, route):
    made = plan(question)
    assert (made.intent, made.route) == (intent, route)
    assert bool(made.reason) == (route in ("clarify", "refuse"))


def test_out_of_scope_is_refused_without_a_search():
    made = plan("best pizza in Mumbai", looks_like="out_of_scope")
    assert (made.intent, made.route, made.decided_by) == ("out_of_scope", "refuse", "model")


@pytest.mark.parametrize(("question", "says"), [
    ("punishment for murder in Texas", "another country"), ("bail under MCOCA", "Act of a State"), ("Pakistan Penal Code section 302", "another country"),
])
def test_other_law_is_refused_and_the_reason_says_what_is_covered(question, says):
    embeds = []
    made, _ = planner(embeds=embeds)
    found = asyncio.run(made.plan(question))
    assert (found.intent, found.route, found.decided_by) == ("out_of_scope", "refuse", "rules") and embeds == []
    assert says in found.reason and "Bharatiya Nyaya Sanhita" in found.reason


@pytest.mark.parametrize("question", ["how does UK law differ from section 300 IPC", "bail under MCOCA and section 302 IPC", "is the exclusionary rule of American law followed in India",
                                      "is a judgment of the UK Supreme Court binding on Indian courts"])
def test_beside_our_own_law_other_law_is_a_doubt(question):
    made = plan(question)
    assert made.route != "refuse" and any("not covered" in d for d in made.doubts)


def test_a_follow_up_about_other_law_needs_no_model():
    async def ask():
        made, llm = planner()
        await made.plan("punishment for murder", session=SESSION)
        return await made.plan("what about under UK law?", session=SESSION), llm
    found, llm = asyncio.run(ask())
    assert found.route == "refuse" and not llm.requests


def test_a_follow_up_that_becomes_a_question_about_other_law():
    async def ask():
        made, _ = planner({"question": "What is the punishment for murder in Texas?"})
        await made.plan("punishment for murder", session=SESSION)
        found = await made.plan("and in Texas?", session=SESSION)
        return found, made.sessions.history(SESSION)
    found, history = asyncio.run(ask())
    assert (found.intent, found.route) == ("out_of_scope", "refuse") and "another country" in found.reason
    assert len(history) == 1  # what was refused is no context for the next question


def test_references_need_no_model():
    embeds = []
    made, _ = planner(embeds=embeds)
    for question in ("Section 302 IPC", "IPC 302 vs BNS 103", "should I plead guilty"):
        asyncio.run(made.plan(question))
    assert embeds == []


async def test_a_question_needs_one_vector_only():
    """The same text decides the intent and is searched, so the model runs once. As typed, "I.P.C." would be another text than "IPC"."""
    embeds = []
    made, _ = planner(embeds=embeds)
    plan = await made.plan("What must be proved for cheating under the I.P.C.?")
    assert plan.decided_by == "model" and embeds[-1] == plan.text == "What must be proved for cheating under the IPC?"


def test_the_model_can_be_switched_off():
    made = plan("best pizza in Mumbai", looks_like="out_of_scope", intent_model=False)
    assert (made.intent, made.decided_by, made.route) == ("conceptual", "default", "search")


def test_the_question_is_cleaned_for_the_searches():
    made = plan("  u/s 304\u00a0I.P.C. ")
    assert made.text == "section 304 IPC" and made.cited == ("act:IPC:s304",)
    assert [s.name for s in made.steps] == ["normalize"]


# -- filters ---------------------------------------------------------------------------------------------------------------------

def test_a_date_in_the_question_becomes_the_date_filter():
    made = plan("what was the punishment for theft on 1 June 2020?")
    assert made.filters.as_of == date(2020, 6, 1) and made.search_filters is None
    assert ("date", "1 June 2020") in [(s.name, s.detail) for s in made.steps]


@pytest.mark.parametrize(("question", "searched"), [
    ("punishment for murder on 1 June 2020", "punishment for murder"),
    ("On 1 June 2020, what was the punishment for murder?", "what was the punishment for murder?"),
    ("punishment for theft before the BNS", "punishment for theft"),
    ("Supreme Court rulings on bail since 2018", "Supreme Court rulings on bail"),
    ("punishment for theft in 2024", "punishment for theft in 2024"),  # not understood, so not taken out
    ("rulings after 2015 like (2014) 10 SCC 473", "rulings after 2015 like (2014) 10 SCC 473"),
    ("1 June 2020", "1 June 2020"),
])
def test_a_date_that_became_a_filter_is_not_searched_for(question, searched):
    assert plan(question).text == searched


def test_the_date_the_user_set_wins():
    given = SearchFilters(as_of=date(2025, 1, 1))
    assert plan("punishment for theft on 1 June 2020", filters=given).filters == given


@pytest.mark.parametrize(("question", "why"), [
    ("punishment for theft in 2024", "changed on 1 July 2024"),
    ("punishment for theft on 31 June 2024", "not a date"),
    ("punishment for theft on 1 July 2030", "future"),
])
def test_an_unclear_date_is_said_and_not_used(question, why):
    made = plan(question)
    assert made.filters.as_of is None and why in " ".join(made.doubts)  # so the verdict is not HIGH


def test_courts_and_years_narrow_only_the_search_for_judgments():
    made = plan("Supreme Court rulings on bail since 2018")
    assert made.filters == SearchFilters()
    assert made.search_filters == SearchFilters(tiers=("t3", "t4"), courts=("Supreme Court of India",), year_from=2018)
    assert plan("can a person appeal to the Supreme Court").search_filters is None


def test_filters_of_the_user_are_kept_in_the_narrower_search():
    given = SearchFilters(tiers=("t3",), year_from=2000)
    made = plan("rulings on bail in 2019", filters=given)
    assert made.filters == given
    assert made.search_filters == SearchFilters(tiers=("t3",), year_from=2000, year_to=2019)


def test_reading_filters_can_be_switched_off():
    made = plan("Supreme Court rulings on bail since 2018", read_filters=False)
    assert made.search_filters is None
    assert plan("punishment for theft on 1 June 2020", read_filters=False).filters.as_of is None


def test_advice_comes_with_a_notice():
    assert "not legal advice" in " ".join(plan("should I plead guilty").warnings)


# -- conversations ------------------------------------------------------------------------------------------------------------------

def converse(made: Planner, *questions):
    async def run():
        return [await made.plan(q, session=SESSION) for q in questions]
    return asyncio.run(run())


def test_a_follow_up_is_rewritten_and_planned_like_any_question():
    made, llm = planner({"question": "Which BNS section corresponds to section 302 IPC?"})
    first, second = converse(made, "Section 302 IPC", "and under the BNS?")
    assert (second.intent, second.route) == ("crosswalk", "fast")
    assert second.cited == ("act:IPC:s302",)
    assert ("rewrite", second.text) in [(s.name, s.detail) for s in second.steps]
    assert len(llm.requests) == 1 and first.raw_hash != second.raw_hash


@pytest.mark.parametrize(("first", "follow_up", "rewritten"), [
    ("What does section 420 IPC say?", "and under the new law?", "What does the corresponding section under the new law say?"),
    ("Section 302 IPC", "and under the BNS?", "What does the corresponding section of the BNS say?"),
    ("Section 302 IPC", "and what is the punishment for that?", "What is the punishment for that offence?"),
    ("when can police arrest without a warrant", "does that apply to women?", "Does that apply to women?"),
])
def test_a_rewrite_that_lost_the_subject_is_not_searched_as_if_it_were_complete(first, follow_up, rewritten):
    made, _ = planner({"question": rewritten})
    second = converse(made, first, follow_up)[1]
    assert second.route == "clarify" or "as typed" in " ".join(second.doubts)
    assert all(s.name != "rewrite" for s in second.steps)


@pytest.mark.parametrize(("first", "follow_up", "rewritten"), [
    ("Is the BNS in force?", "and the BNSS?", "Is the BNSS in force?"),
    ("What is the punishment for murder?", "what about theft?", "What is the punishment for theft?"),
    ("Section 302 IPC", "and 304?", "What does section 304 IPC say?"),
    ("when can police arrest without a warrant", "and at night?", "Can police arrest without a warrant at night?"),
    ("Lalita Kumari v. Government of Uttar Pradesh", "what was held in it?", "What was held in Lalita Kumari v. Government of Uttar Pradesh?"),
])
def test_a_rewrite_with_a_subject_is_used(first, follow_up, rewritten):
    made, _ = planner({"question": rewritten})
    second = converse(made, first, follow_up)[1]
    assert ("rewrite", rewritten) in [(s.name, s.detail) for s in second.steps] and second.route != "clarify"


def test_the_rewritten_question_is_remembered():
    made, llm = planner({"question": "Which BNS section corresponds to section 302 IPC?"}, {"question": "What is the punishment under it?"})
    converse(made, "Section 302 IPC", "and under the BNS?", "and the punishment for that?")
    assert "Which BNS section corresponds" in llm.requests[1].prompt


def test_without_an_llm_the_user_is_asked_back():
    made, _ = planner(LLMUnavailable("quota"))
    second = converse(made, "Section 302 IPC", "and what is the punishment for that?")[1]
    assert second.route == "clarify" and "in full" in second.reason and "not available" in second.reason


def test_without_an_llm_a_question_that_makes_sense_alone_is_searched():
    made, _ = planner(LLMUnavailable("quota"))
    second = converse(made, "Section 302 IPC", "what about theft?")[1]
    assert second.route == "search" and second.text == "what about theft?" and "as typed" in " ".join(second.doubts)


def test_rewriting_can_be_switched_off():
    made, llm = planner(rewrite_followups=False)
    assert converse(made, "Section 302 IPC", "and what is the punishment for that?")[1].route == "clarify"
    assert llm.requests == []


def test_a_complete_question_costs_no_llm_call():
    made, llm = planner()
    converse(made, "Section 302 IPC", "Section 304 IPC", "what is the punishment for theft of a car at night")
    assert llm.requests == []


def test_questions_that_were_not_answered_are_not_remembered():
    made, llm = planner({"question": "What is the punishment under section 302 IPC?"})
    asyncio.run(made.plan("section 302", session=SESSION))  # which Act? asked back
    assert len(made.sessions) == 0 and llm.requests == []


# -- more searches ---------------------------------------------------------------------------------------------------------------------

def test_multi_query_and_hyde_are_off_by_default():
    made, llm = planner()
    widened(made, "when can police arrest")
    assert llm.requests == []


def test_other_wordings_and_an_invented_passage():
    made, _ = planner({"questions": ["arrest without warrant", "powers of arrest", "being arrested"]}, {"passage": "Any police officer may arrest."},
                      multi_query=True, hyde=True)
    found = widened(made, "when can police arrest")
    assert len(found.variants) == 3 and found.passage.startswith("Any police officer") and not found.partial
    assert {s.name for s in found.steps} == {"multi_query", "hyde"}


def test_a_failed_extra_is_a_warning_not_an_error():
    made, _ = planner(LLMUnavailable("quota"), multi_query=True)
    found = widened(made, "when can police arrest")
    assert found.route == "search" and found.variants == () and "not available" in " ".join(found.warnings)
    assert found.partial  # the next one may work: this result must not be kept for a day


def test_a_plan_alone_asks_for_no_extras():
    """A stored result needs none, so they come after the cache."""
    made, llm = planner(multi_query=True, hyde=True)
    asyncio.run(made.plan("when can police arrest"))
    assert llm.requests == []


def test_lookups_get_no_extras():
    made, llm = planner(multi_query=True, hyde=True)
    assert widened(made, "Section 302 IPC").route == "fast"
    assert llm.requests == []


def test_nothing_of_the_question_is_in_the_repr():
    made, _ = planner({"question": "Which BNS section corresponds to section 302 IPC?"})
    for found in converse(made, "Section 302 IPC on 1 June 2020", "and under the BNS?"):
        assert not {"302", "2020", "BNS", "under"} & set(repr(found).replace("'", " ").split()) and "corresponds" not in repr(found)


def test_an_empty_question_is_an_error():
    for question in (" \u200b ", "...", "\u0964", "?!", "\ud800"):
        with pytest.raises(QuestionError, match="empty"):
            plan(question)


def test_a_question_that_is_too_long_once_it_is_cleaned_is_an_error():
    with pytest.raises(QuestionError, match="long"):
        plan("\ufdfa" * 1000)  # one character that becomes 18


def test_a_filter_for_a_future_day_is_an_error():
    with pytest.raises(QuestionError, match="future"):
        plan("BNS 103", filters=SearchFilters(as_of=date(2030, 1, 1)))


@pytest.mark.parametrize("question", ["\u0939\u0924\u094d\u092f\u093e \u0915\u0940 \u0938\u091c\u093e \u0915\u094d\u092f\u093e \u0939\u0948", "\u0c39\u0c24\u0c4d\u0c2f"])
def test_a_question_in_another_script_is_never_refused(question):
    made = plan(question, looks_like="out_of_scope")
    assert made.route == "search" and "English" in " ".join(made.doubts)


def test_a_date_that_is_read_but_not_used_is_said():
    assert "not used" in " ".join(plan("Was section 302 IPC in force on 1 June 2020?", read_filters=False).doubts)
    assert "not used" in " ".join(plan("laws enacted in December 2023").doubts)
    changed = plan("how did section 438 CrPC change in 2018")
    assert changed.filters.as_of is None and "not used" in " ".join(changed.doubts)
    assert plan("compare IPC 302 and BNS 103 on 1 June 2020").filters.as_of == date(2020, 6, 1)  # then the BNS was not in force


def test_the_day_of_the_earlier_question_is_not_silently_lost():
    made, _ = planner({"question": "What does section 304 IPC say?"}, {"question": "What did section 304 IPC say on 1 June 2020?"})
    first = "Was section 302 IPC in force on 1 June 2020?"
    assert "earlier question" in " ".join(converse(made, first, "and section 304 IPC?")[1].doubts)
    made, _ = planner({"question": "What did section 304 IPC say on 1 June 2020?"})
    kept = converse(made, first, "and section 304 IPC?")[1]
    assert not kept.doubts and kept.filters.as_of == date(2020, 6, 1)


def test_a_reference_back_beside_a_named_section_is_not_ignored():
    made, _ = planner({"question": "How is section 302 IPC different from section 304 IPC?"})
    second = converse(made, "Section 302 IPC", "how is that different from 304 IPC?")[1]
    assert second.cited == ("act:IPC:s302", "act:IPC:s304") and second.intent == "compare"
    made, _ = planner({"question": "how is that different from 304 IPC?"})  # returned as it was
    assert converse(made, "Section 302 IPC", "how is that different from 304 IPC?")[1].route == "clarify"


# -- the second review -----------------------------------------------------------------------------------------------------------------------

def test_a_date_that_differs_from_the_filter_is_said():
    filters = SearchFilters(as_of=date(2025, 1, 1))
    assert "1 January 2025" in " ".join(plan("was the IPC in force on 1 June 2020", filters=filters).doubts)
    assert "1 January 2025" in " ".join(plan("was the IPC in force in 2024", filters=filters).doubts)
    assert plan("was the IPC in force on 1 January 2025", filters=filters).doubts == ()
    assert plan("was the IPC in force", filters=filters).doubts == ()


@pytest.mark.parametrize("question", ["was BNS 103 in force 2023", "was BNS 103 in force from 2020", "was BNS 103 in force in Q1 2024", "was BNS 103 in force on 30/6",
                                      "IPC 302 or 103 BNS", "sections 304-306 IPC"])
def test_what_was_not_taken_into_account_is_a_doubt(question):
    assert plan(question).doubts


def test_a_number_between_two_acts_is_asked_back():
    made = plan("BNS section 354 IPC equivalent")
    assert made.route == "clarify" and "BNS s. 354 or IPC s. 354" in made.reason
