"""From a question to an answer, as events: ``Meta``, tokens, and then exactly one ``Final`` or one ``Failed``.

    input guardrail + search -> nothing found, or all of it in our records? -> stored answer? -> language model -> output guardrail

``Meta`` comes as soon as the search is done, so the sources can be read while the answer is written. Tokens are a draft: the output guardrail reads the
whole text, and only ``Final`` is the answer (rule R4). The model is asked only when the evidence gate allows it (rule R3). Whatever fails after ``Meta`` is
an event, because the HTTP status is sent by then: a cut answer never looks like a whole one (rule R6).
"""
from __future__ import annotations

import asyncio
import re
import time
import traceback
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Literal

from opentelemetry import trace

from bharat_law.cache.answers import AnswerStore, Written
from bharat_law.cache.keys import digest
from bharat_law.cache.search import CachedSearch, Found
from bharat_law.cache.store import keep, look
from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.core.metrics import ANSWER_ERRORS, ANSWER_SECONDS, ANSWERS, GUARDRAIL_TRIGGERS, SECOND_LOOKS
from bharat_law.core.tracing import record_error, stage
from bharat_law.generation.llm import (
    LLM,
    DailyBudgetExceeded,
    LLMBusy,
    LLMError,
    LLMIncomplete,
    LLMNotConfigured,
    LLMRequest,
    LLMUnavailable,
    closable,
    prompt_key,
)
from bharat_law.generation.prompts import PROMPTS, build_prompt
from bharat_law.guardrails.injection import is_instruction
from bharat_law.guardrails.output import DISCLAIMER, FIXED, Flag, OutputGuard, declines, status_notes
from bharat_law.query.fastpath import asks_for_more
from bharat_law.retrieval.types import Answer, SearchFilters

logger = get_logger(__name__)

State = Literal["answered", "abstained", "clarify", "refused", "withheld"]
Source = Literal["llm", "cache", "records", "none"]
Failure = Literal["quota", "busy", "unavailable", "not_configured", "incomplete", "timeout", "internal"]

_ABSTAINED = "The sources that were found do not answer this question."
_TOO_WEAK = "There is not enough evidence to answer this question."
_WITHHELD = "The answer was withheld: it could not be confirmed from the sources. Please read the sources themselves."
_FAILED: dict[Failure, str] = {
    "quota": "The daily limit of the language model is reached. The sources that were found can still be read.",
    "busy": "Too many questions at this moment. Please try again in a minute. The sources that were found can still be read.",
    "unavailable": "The language model is not available now. The sources that were found can still be read.",
    "not_configured": "No language model is configured, so no answer can be written. The sources that were found can still be read.",
    "incomplete": "The language model stopped before the answer was finished, so nothing of it counts. Please try again.",
    "timeout": "The language model did not answer in time. Please try again.",
    "internal": "Something went wrong while the answer was written, so nothing of it counts.",
}


def internal_failure() -> Failed:
    return Failed("internal", _FAILED["internal"])


_ENDS: dict[str, State] = {"clarify": "clarify", "refuse": "refused"}
# The beginning of a refusal, or of what can still become one: "The provided sources do ..."
_OPENING = re.compile(r"(?:unfortunately,?\s*)?(?:(?:the|these|none(?:\s+of(?:\s+the)?)?)(?:\s+(?:provided|given|available|listed|numbered))?(?:\s+sources?(?:\s+(?!(?:that|how|which|why)\b)\S+){0,4})?)?", re.IGNORECASE)
_OPENING_WORDS = ("unfortunately", "the", "these", "none", "of", "provided", "given", "available", "listed", "numbered", "sources")


def _can_become_a_refusal(begun: str) -> bool:
    """A piece of the model ends anywhere, also inside a word: "The sour"."""
    head, _, last = begun.rpartition(" ")
    return _OPENING.fullmatch(begun) is not None or any(word.startswith(last.lower()) for word in _OPENING_WORDS) and _OPENING.fullmatch(head) is not None


@dataclass(frozen=True)
class Meta:
    """How the question was understood and what was found."""

    found: Found
    model: str
    prompt: str


@dataclass(frozen=True)
class Token:
    text: str = field(repr=False)


@dataclass(frozen=True)
class Final:
    """The answer, or why there is none. It replaces the tokens."""

    state: State
    source: Source  # who wrote it; "none": nobody
    text: str = field(repr=False)
    tier: str
    cited: tuple[int, ...] = ()  # numbers of the sources that the text names
    flags: tuple[Flag, ...] = ()  # what the output guardrail found
    notices: tuple[str, ...] = field(default=(), repr=False)  # the status of the cited law, from our records
    disclaimer: str = ""
    age_s: int | None = None  # of a stored answer
    timings_ms: dict[str, float] = field(default_factory=dict)  # from the question: "search", "first_token", "total"


@dataclass(frozen=True)
class Failed:
    kind: Failure
    message: str


AnswerEvent = Meta | Token | Final | Failed


class NotReady(Exception):
    """The question could not even be searched."""

    def __init__(self, failed: Failed) -> None:
        super().__init__(failed.message)
        self.failed = failed


@dataclass(frozen=True)
class Prepared:
    found: Found
    fresh: bool
    started: float
    searched: float  # when the search was done

    @property
    def personal(self) -> bool:
        return self.found.check.personal or self.found.plan.intent == "advice_seeking"


class Answerer:
    """Put together for each request; what lasts is in the parts."""

    def __init__(self, search: CachedSearch, settings: Settings, *, llm: LLM, answers: AnswerStore, today: Callable[[], date] = date.today) -> None:
        self._search, self._limits, self._flags, self._llm, self._answers, self._today = search, settings.answer, settings.flags, llm, answers, today
        self.model = settings.answer.model or settings.gemini.model
        if settings.answer.prompt not in PROMPTS:
            raise ValueError(f"BL_ANSWER__PROMPT: there is no prompt {settings.answer.prompt} (there are {', '.join(PROMPTS)})")

    async def prepare(self, question: str, *, filters: SearchFilters | None = None, session: str | None = None, fresh: bool = False) -> Prepared:
        """Raises ``QuestionError``, ``RetrievalUnavailable`` and ``NotReady``: here an HTTP status can still say so."""
        started = time.perf_counter()
        found = await self._search.find(question, filters=filters, session=session, fresh=fresh,
                                        screen=self._is_instruction if self._flags.guardrails.injection_llm_check else None)
        return Prepared(found, fresh, started, time.perf_counter())

    async def events(self, asked: Prepared) -> AsyncGenerator[AnswerEvent]:
        """Close it when nobody reads any more: that ends the request to the model."""
        def since(moment: float) -> float:
            return round((moment - asked.started) * 1000, 2)

        # like in ``generation.gemini``: a generator cannot hold a current span
        span = trace.get_tracer("bharat_law").start_span("answer", attributes={"query_hash": asked.found.plan.raw_hash, "model": self.model,
                                                                               "prompt": self._limits.prompt})
        timings = {"search": since(asked.searched)}
        state, source = "left", "none"
        try:
            yield Meta(asked.found, self.model, self._limits.prompt)
            async with aclosing(self._answer(asked)) as events:
                async for event in events:
                    if isinstance(event, Final):
                        now = time.perf_counter()
                        timings.setdefault("first_token", since(now))
                        timings["total"] = since(now)
                        state, source = event.state, event.source
                        for part in ("first_token", "total"):
                            ANSWER_SECONDS.labels(part=part, source=source).observe(timings[part] / 1000)
                        event = replace(event, timings_ms=dict(timings))
                    else:
                        timings.setdefault("first_token", since(time.perf_counter()))
                    yield event
        except Exception as exc:  # noqa: BLE001  the user must see an error; messages can quote the question, so only the type is kept (R5)
            state, source = "error", "llm"
            record_error(span, exc)
            kind = _logged(exc, f"no answer for {asked.found.plan.raw_hash[:12]}")
            ANSWER_ERRORS.labels(kind=kind).inc()
            yield Failed(kind, _FAILED[kind])
        finally:
            ANSWERS.labels(state=state, source=source).inc()
            span.set_attributes({"state": state, "source": source, **{f"{name}_ms": ms for name, ms in timings.items()}})
            span.end()

    async def _answer(self, asked: Prepared) -> AsyncGenerator[Token | Final]:
        result = asked.found.result
        tier = result.gate.tier
        if result.answer is not None and (tier == "LOW" or not asks_for_more(asked.found.plan, result.answer)):
            yield _from_records(result.answer, tier)
            return
        if tier == "LOW":
            state = _ENDS.get(result.route, "abstained")
            reasons = " ".join(result.gate.reasons)
            yield Final(state, "none", f"{_TOO_WEAK} {reasons}" if state == "abstained" else reasons, tier)
            return

        request = self._request(asked)
        second = self._second_look(request)
        # The plan, and every word that the model reads: with another conversation, order of the sources or prompt it is another answer
        key = digest("answer", asked.found.key, prompt_key(request), second and second.thinking_tokens) if asked.found.key and self._flags.cache.exact and not asked.personal else None
        if key and not asked.fresh and (stored := await look("exact", self._answers.get(key))):
            yield self._final(stored.value, tier, "cache", age_s=stored.age_s)
            return

        written, certain, shown, begun = None, True, False, time.perf_counter()
        async with aclosing(self._write(request, asked, begun)) as events:
            async for event in events:
                if isinstance(event, Written):
                    written = event
                else:
                    yield event
                    shown = True
        if written is not None and written.state == "abstained" and second is not None and not shown:  # what was shown cannot be taken back
            first = written
            try:
                async with aclosing(self._write(second, asked, begun)) as events:
                    async for event in events:
                        if isinstance(event, Written):
                            written = event
                        else:
                            yield event
                            shown = True
                SECOND_LOOKS.labels(result=written.state).inc()
            except Exception as exc:
                SECOND_LOOKS.labels(result="failed").inc()
                if shown:
                    raise
                _logged(exc, f"no second look at {asked.found.plan.raw_hash[:12]}")
                written, certain = first, False
        assert written is not None  # it is the last event
        for flag in written.flags:
            GUARDRAIL_TRIGGERS.labels(stage="output", kind=flag.kind).inc()
        if key and certain and written.state != "withheld" and not _repeats(written.text, asked.found):
            await keep("exact", self._answers.put(key, written))
        yield self._final(written, tier, "llm")

    def _second_look(self, request: LLMRequest) -> LLMRequest | None:
        """Without thinking the model misses what stands in other words in a source. Thinking always would cost every answer two seconds."""
        more = self._limits.second_look_tokens
        if not self._flags.llm.second_look or request.thinking_tokens is None or request.thinking_tokens >= more:
            return None
        # Thinking counts as output, and Gemini takes the number as a wish: for 512 it used 842 to 1,218
        return replace(request, thinking_tokens=more, max_output_tokens=request.max_output_tokens + 4 * more)

    async def _write(self, request: LLMRequest, asked: Prepared, begun: float) -> AsyncGenerator[Token | Written]:
        """What the model says, and at the end what is left of it after the check."""
        text, shown = "", False
        reading: asyncio.Task[OutputGuard] | None = None
        try:
            async with aclosing(self._pieces(request, begun)) as pieces:
                async for piece in pieces:
                    text += piece
                    plain = " ".join(text.split())
                    if not shown and (fixed := FIXED.match(plain)) and fixed[0][-1:] in ".!":
                        break  # whatever follows that sentence is not from the sources
                    if not shown and (_can_become_a_refusal(plain) or declines(plain)):
                        continue  # a refusal is not shown, so the model can be asked once more
                    yield Token(piece if shown else text)
                    shown = True
                    # The check reads the sources while the model writes the rest. Not sooner: the first word must not wait for that
                    reading = reading or asyncio.create_task(asyncio.to_thread(self._guard, asked))
            yield await asyncio.to_thread(self._checked, text, asked, await reading if reading else None)
        finally:
            if reading:
                reading.cancel()

    def _request(self, asked: Prepared) -> LLMRequest:
        found, limits = asked.found, self._limits
        typed = found.check.text
        whole = next((s.detail for s in found.plan.steps if s.name == "rewrite"), typed)
        prompt = build_prompt(found.result, question=typed, understood=whole, personal=asked.personal, as_of=found.plan.filters.as_of, today=self._today())
        return LLMRequest(system=PROMPTS[limits.prompt], prompt=prompt, model=self.model, temperature=limits.temperature, max_output_tokens=limits.max_tokens,
                          thinking_tokens=limits.thinking_tokens)

    async def _is_instruction(self, text: str) -> bool:
        try:
            async with asyncio.timeout(self._limits.first_token_s):
                return await is_instruction(text, self._llm, model=self.model)
        except (LLMError, TimeoutError) as exc:
            kind = _kind(exc)
            ANSWER_ERRORS.labels(kind=kind).inc()
            logger.warning("a question could not be checked: %s", kind)
            raise NotReady(Failed(kind, _FAILED[kind])) from None

    async def _pieces(self, request: LLMRequest, begun: float) -> AsyncGenerator[str]:
        """The reply, as long as it comes in time. ``begun``: the answer, which can take more than one request; the provider's own timeout is for each of them."""
        end = begun + self._limits.total_s
        until = min(end, time.perf_counter() + self._limits.first_token_s)
        async with aclosing(closable(self._llm.stream(request))) as pieces:
            while True:
                async with asyncio.timeout(until - time.perf_counter()):
                    piece = await anext(pieces, None)
                if piece is None:
                    return
                until = end
                yield piece

    def _guard(self, asked: Prepared) -> OutputGuard:
        found = asked.found
        with stage("guardrails.read_sources"):
            return OutputGuard(found.result, f"{found.check.text}\n{found.plan.text}", found.plan.cited, found.plan.filters.as_of, self._today())

    def _checked(self, text: str, asked: Prepared, guard: OutputGuard | None) -> Written:
        found = asked.found
        if declines(text):
            return Written("abstained", _ABSTAINED)
        as_of, today = found.plan.filters.as_of, self._today()
        check = (guard or self._guard(asked)).check(text, personal=asked.personal, system=PROMPTS[self._limits.prompt])
        if not check.ok:
            return Written("withheld", _WITHHELD, flags=check.flags)
        return Written("answered", check.text, check.cited, check.flags, status_notes(found.result, check.cited, as_of=as_of, today=today))

    @staticmethod
    def _final(written: Written, tier: str, source: Source, *, age_s: int | None = None) -> Final:
        return Final(written.state, source, written.text, tier, written.cited, written.flags, written.notices,
                     DISCLAIMER if written.state == "answered" else "", age_s)


def _from_records(answer: Answer, tier: str) -> Final:
    lines = []
    for statement in answer.statements:
        numbers = "".join(f"[{n}]" for n in statement.citations)
        lines.append(f"{statement.text.removesuffix('.')} {numbers}." if numbers else statement.text)
    cited = tuple(dict.fromkeys(n for s in answer.statements for n in s.citations))
    return Final("answered", "records", "\n".join(lines), tier, cited, disclaimer=DISCLAIMER)


_NAME_OR_NUMBER = re.compile(r"\b(?:[^\W\d_a-z]\w+|\w*\d\w*)")


def _repeats(text: str, found: Found) -> bool:
    """Whether an answer has a name or a number that only the question has: Redis gets no words of a question (ADR-0013, decision 4)."""
    known = " ".join([DISCLAIMER, *(f"{e.title} {e.text} {' '.join(e.notes)}" for e in found.result.evidence), *(c.label for c in found.result.citations)])
    asked, sources = (set(re.findall(r"\w+", t.lower())) for t in (found.check.text, known))
    return any(word in asked and word not in sources for word in (m[0].lower() for m in _NAME_OR_NUMBER.finditer(text)))


def _logged(exc: Exception, what: str) -> Failure:
    """Messages of others can quote the question, so only the type is kept (R5)."""
    kind = _kind(exc)
    if kind == "internal":
        logger.error("%s: %s (code %s)\n%s", what, type(exc).__name__, getattr(exc, "code", None), "".join(traceback.format_tb(exc.__traceback__)))
    else:
        logger.warning("%s: %s", what, exc if isinstance(exc, LLMError) else kind)
    return kind


def _kind(exc: Exception) -> Failure:
    match exc:
        case DailyBudgetExceeded():
            return "quota"
        case LLMBusy():
            return "busy"
        case LLMNotConfigured():
            return "not_configured"
        case LLMIncomplete():
            return "incomplete"
        case LLMUnavailable():
            return "unavailable"
        case TimeoutError():
            return "timeout"
    return "internal"
