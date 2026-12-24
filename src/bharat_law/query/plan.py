"""From a question to a plan: clean it, read what it names, decide what it wants and which way to go.

    clean -> entities -> intent (rules, then the nearest centroid) -> follow-up rewrite -> filters -> route
    widen: other wordings and an invented passage to search for as well; only for questions that no cache can answer

Most questions need rules only. The embedding model is asked about wording, the LLM about follow-ups in a session.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.core.tracing import stage
from bharat_law.generation.llm import LLM
from bharat_law.query.dates import read_dates, spell
from bharat_law.query.entities import Entities, read_entities
from bharat_law.query.fastpath import FAST_INTENTS
from bharat_law.query.intent import Intent, IntentModel, by_rules, examples, settle
from bharat_law.query.normalize import clean, standard
from bharat_law.query.scope import other_law
from bharat_law.query.sessions import Sessions
from bharat_law.query.transforms import TransformFailed, Transforms
from bharat_law.query.types import MAX_QUESTION, QueryPlan, QuestionError, Step, question_hash
from bharat_law.retrieval.evidence import cite
from bharat_law.retrieval.types import Route, SearchFilters

logger = get_logger(__name__)

Embed = Callable[[Sequence[str]], Awaitable[Sequence[np.ndarray]]]

_JUDGMENTS = ("t3", "t4")
_POINTS_BACK = re.compile(r"\b(?:that|this|it|its|those|these|they|them|the same|such)\b", re.IGNORECASE)
_INDIC = re.compile(r"[\u0900-\u0dff\u0600-\u06ff]")  # Hindi, Bengali, Tamil and the others; Urdu
_NO_TOPIC = "This looks like a follow-up to an earlier question. Please ask it in full."
_WHICH_ACT = "Which Act is meant? Please name it with the section, for example “section 302 IPC” or “section 302 BNS”."
_WHICH_OF_TWO = "Is {} meant? Please write the section next to its Act, for example “section 354 of the IPC”."
_COVERED = ("Covered are the Indian criminal laws (the Bharatiya Nyaya Sanhita, the BNSS, the BSA and the laws before them), other central Acts, reports of the Law "
            "Commission, and judgments of the Supreme Court and the Delhi High Court.")
_OUT_OF_SCOPE = f"This does not look like a question about Indian law. {_COVERED}"
_OTHER_LAW = {"foreign": f"This is about the law of another country. {_COVERED}", "state": f"This is about an Act of a State. {_COVERED}"}
_NOT_COVERED = {"foreign": "The law of other countries is not covered: this is about Indian law only.",
                "state": "Acts of a State are not covered: this is about central law only."}
_INDIA = re.compile(r"\bindian?s?\b|\blaw\s+commission\b", re.IGNORECASE)
_ADVICE = "This is general information about the law, not legal advice on your case. For that, please ask a lawyer."


@dataclass
class _Draft:
    text: str
    entities: Entities
    steps: list[Step] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    doubts: list[str] = field(default_factory=list)


class Planner:
    """One per process: it holds the sessions and the centroids of the example questions."""

    def __init__(self, settings: Settings, *, embed: Embed, make_llm: Callable[[], LLM], today: Callable[[], date] = date.today) -> None:
        self._flags, self._limits, self._embed, self._today = settings.flags.query, settings.query, embed, today
        self._transforms = Transforms(make_llm, model=settings.query.model or settings.gemini.model, timeout_s=settings.query.llm_timeout_s,
                                      thinking_tokens=settings.query.thinking_tokens)
        self.sessions = Sessions(turns=settings.query.session_turns, ttl_s=settings.query.session_ttl_s, limit=settings.query.max_sessions)
        self._model: IntentModel | None = None
        self._lock = asyncio.Lock()

    async def plan(self, question: str, *, filters: SearchFilters | None = None, session: str | None = None) -> QueryPlan:
        given = filters or SearchFilters()
        text = clean(question)
        if not any(c.isalnum() for c in text):
            raise QuestionError("the question is empty")
        if len(text) > MAX_QUESTION:
            raise QuestionError("the question is too long")
        if given.as_of and given.as_of > self._today():
            raise QuestionError("as_of is in the future: what the law will be is not known")
        with stage("query.plan", query_hash=question_hash(question)) as span:
            draft = _Draft(text, read_entities(text, self._today()))
            history = self.sessions.history(session) if session else ()
            intent: Intent | None
            reason: str | None = None
            other = other_law(text)
            if other and not self._names_ours(other.rest):
                intent, reason = "out_of_scope", _OTHER_LAW[other.kind]
            else:
                intent = by_rules(draft.entities, text, given, has_history=bool(history))
                draft.doubts += [_NOT_COVERED[other.kind]] if other else []
            if intent == "follow_up":
                intent, reason = await self._complete(draft, given, history)
                other = other_law(draft.text)  # "and in Texas?"
                if other and not self._names_ours(other.rest):
                    intent, reason = "out_of_scope", _OTHER_LAW[other.kind]
            decided_by = "rules"
            if intent is None:
                intent, decided_by = await self._by_wording(standard(draft.text))  # the text that is searched, so the model runs once
            if reason is None and intent == "exact_lookup" and draft.entities.bare_section:
                reason = _WHICH_ACT
            if reason is None and draft.entities.either:
                reason = _WHICH_OF_TWO.format(" or ".join(cite(a) for a in draft.entities.either))

            route: Route = "refuse" if intent == "out_of_scope" else "clarify" if reason else (
                "fast" if intent in FAST_INTENTS and self._flags.fast_path else "search")
            if route == "refuse":
                reason = reason or _OUT_OF_SCOPE
            if intent == "advice_seeking":
                draft.warnings.append(_ADVICE)
            law, judgments = (given, None) if reason else self._filters(draft, intent, given)
            draft.doubts += draft.entities.notes
            if _INDIC.search(draft.text):
                draft.doubts.append("Only the English parts of the question were understood. Please ask in English.")
            wording = standard(draft.text)
            if wording != " ".join(question.split()) and not any(s.name == "rewrite" for s in draft.steps):
                draft.steps.insert(0, Step("normalize", wording))
            dated = any(s.name in ("date", "years") for s in draft.steps)
            if dated and draft.entities.words and not draft.entities.cases:  # the filter has the date; as words it only misleads the ranking
                wording = standard(draft.entities.dates.topic)
            if session and not reason:
                self.sessions.add(session, standard(draft.text))
            for key, value in {"intent": intent, "route": route, "decided_by": decided_by}.items():
                span.set_attribute(key, value)
        return QueryPlan(raw_hash=question_hash(question), text=wording, cited=draft.entities.provisions, unknown_act=draft.entities.unknown_act,
                         filters=law, search_filters=judgments, intent=intent, decided_by=decided_by, route=route, entities=draft.entities,
                         steps=tuple(draft.steps), warnings=tuple(draft.warnings), doubts=tuple(draft.doubts), reason=reason)

    def _names_ours(self, text: str) -> bool:
        found = read_entities(text, self._today())
        return bool(found.provisions or found.acts or _INDIA.search(text))

    async def _complete(self, draft: _Draft, filters: SearchFilters, history: Sequence[str]) -> tuple[Intent | None, str | None]:
        """Make a follow-up complete. Returns its intent, and a reason when the user has to do it."""
        alone = by_rules(draft.entities, draft.text, filters, has_history=False)
        problem = ""
        if history and self._flags.rewrite_followups:
            try:
                text = await self._transforms.standalone(draft.text, history)
                entities = read_entities(text, self._today())
                intent = by_rules(entities, text, filters, has_history=False)
                if not self._has_subject(text, entities, intent, draft.text if alone != "follow_up" else None, history):
                    raise TransformFailed("The rewritten question did not say what it is about.")
            except TransformFailed as exc:
                problem = f" ({exc})"
            else:
                if text != draft.text:
                    draft.steps.append(Step("rewrite", text))
                if read_dates(history[-1], self._today()).phrases and not entities.dates.phrases:
                    draft.doubts.append("The earlier question named a date. This answer does not take it into account; name it again if it matters.")
                draft.text, draft.entities = text, entities
                return intent, None
        if alone == "follow_up":  # nothing in it says what it is about: never guess
            return alone, _NO_TOPIC + problem
        draft.doubts.append(f"The question was not linked to the earlier ones, and is searched as typed.{problem}")
        return alone, None

    def _has_subject(self, text: str, entities: Entities, intent: Intent | None, typed: str | None, history: Sequence[str]) -> bool:
        """Does a rewritten follow-up say what it is about? "What does the corresponding section say?" does not: a search would find
        something, and it would look like an answer. ``typed`` is the follow-up if it has a subject of its own ("what about theft?")."""
        if intent == "follow_up" or intent == "compare" and len(entities.provisions) == 1 and _POINTS_BACK.search(text):
            return False
        if entities.provisions or entities.cases or intent == "temporal_status" or intent == "compare" and len(entities.acts) > 1:
            return True
        if typed is not None and (text == typed or not _POINTS_BACK.search(text)):
            return True
        earlier = {word for question in history for word in read_entities(question, self._today()).words}
        return not earlier.isdisjoint(entities.words)

    async def _by_wording(self, text: str) -> tuple[Intent, str]:
        if not self._flags.intent_model:
            return "conceptual", "default"
        async with self._lock:
            if self._model is None:
                groups = examples()
                texts = [t for group in groups.values() for t in group]
                self._model = IntentModel(groups, dict(zip(texts, await self._embed(texts), strict=True)).__getitem__)
        nearest, lead = self._model.classify((await self._embed([text]))[0])
        intent = settle(nearest, lead, text, min_lead=self._limits.intent_lead, scope_lead=self._limits.scope_lead)
        if intent == "out_of_scope" and _INDIC.search(text):
            return "conceptual", "default"  # the model reads English only
        return intent, "model"

    def _filters(self, draft: _Draft, intent: Intent, given: SearchFilters) -> tuple[SearchFilters, SearchFilters | None]:
        """The filters for everything, and narrower ones for the main search of a question about judgments.

        A day says which law applies; for judgments, a year says when they were given. What the user set is never changed."""
        dates, court = draft.entities.dates, draft.entities.court
        if not self._flags.read_filters:
            if dates.phrases or dates.problem:
                draft.doubts.append("The date in the question was not used.")
            return given, None
        if intent == "case_law":
            if dates.problem:
                draft.doubts.append(f"{dates.problem} The date was not used.")
            found = {"tiers": given.tiers or _JUDGMENTS, "courts": given.courts or ((court,) if court else ()),
                     "year_from": given.year_from if given.year_from is not None else dates.year_from,
                     "year_to": given.year_to if given.year_to is not None else dates.year_to}
            if court and not given.courts:
                draft.steps.append(Step("court", court))
            if dates.phrases and not dates.problem:
                draft.steps.append(Step("years", ", ".join(dates.phrases)))
            narrower = given.model_copy(update=found)
            return given, narrower if narrower != given else None
        if given.as_of is not None:
            if (dates.phrases or dates.end) and dates.as_of(self._today()) != (given.as_of, None):
                draft.doubts.append(f"The question names another date than the date filter, {spell(given.as_of)}. The filter was used.")
            return given, None
        if dates.event:
            draft.doubts.append("The date in the question says when something happened. It was not used: the law of today is shown.")
            return given, None
        day, problem = dates.as_of(self._today())
        if problem:
            draft.doubts.append(f"{problem} The law of today is shown.")
        if day is None:
            return given, None
        draft.steps.append(Step("date", spell(day)))
        return given.model_copy(update={"as_of": day}), None

    async def widen(self, plan: QueryPlan) -> QueryPlan:
        """Add what multi-query and HyDE find to search for. This costs LLM calls, so it comes after the caches."""
        if plan.route != "search" or not (self._flags.multi_query or self._flags.hyde):
            return plan
        steps, warnings = list(plan.steps), list(plan.warnings)

        async def attempt(name: str, wanted: bool, call: Callable[[], Awaitable[tuple[str, ...]]]) -> tuple[str, ...]:
            if not wanted:
                return ()
            try:
                found = await call()
            except TransformFailed as exc:
                warnings.append(f"Searched without the extra wording: {exc}")
                return ()
            steps.extend(Step(name, text) for text in found)
            return found

        async def passage() -> tuple[str, ...]:
            return (await self._transforms.invented_passage(plan.text),)

        with stage("query.widen"):
            variants, invented = await asyncio.gather(
                attempt("multi_query", self._flags.multi_query, lambda: self._transforms.other_wordings(plan.text, self._limits.rewrites)),
                attempt("hyde", self._flags.hyde, passage))
        return replace(plan, variants=variants, passage=invented[0] if invented else None, steps=tuple(steps), warnings=tuple(warnings),
                       partial=len(warnings) > len(plan.warnings))


