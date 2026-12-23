"""What does the question want? Rules first, then the nearest centroid of example questions.

The rules are certain about references: a section, a comparison, a mapping, a date. What is left is a matter of wording:
``IntentModel`` compares the question's embedding with the mean of the examples in ``intent_examples.yaml``.
"""
from __future__ import annotations

import functools
import re
from collections.abc import Callable, Mapping, Sequence
from importlib.resources import files
from typing import Literal, get_args

import numpy as np
import yaml

from bharat_law.legal.acts import ACTS
from bharat_law.query.citations import act_names
from bharat_law.query.entities import Entities
from bharat_law.retrieval.types import SearchFilters

Intent = Literal["exact_lookup", "crosswalk", "temporal_status", "compare", "conceptual", "case_law", "follow_up",
                 "out_of_scope", "advice_seeking"]
INTENTS: tuple[Intent, ...] = get_args(Intent)

_MAX_LOOKUP_WORDS = 3  # "section 420 cheating ipc" is a lookup; more words are a question of their own
_JUDGMENT_TIERS = {"t3", "t4"}


def _any(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(patterns), re.IGNORECASE)


_POLITE = _any(r"\b(?:tell|give|show|help|remind|let) me\b", r"\bexplain to me\b", r"\bcan (?:you|i (?:see|read|know))\b")
_ADVICE = _any(r"\b(?:should|must|shall) (?:i|we)\b", r"\bwhat (?:can|do|should|must) (?:i|we)\b", r"\bdo (?:i|we) (?:need|have)\b",
               r"\b(?:will|am|are) (?:i|we)\b", r"\b(?:my|our|me|mine)\b")
_COMPARE = _any(r"\bdifferen(?:ce|t|tiate)\b", r"\bdiffers?\b", r"\bcompar(?:e|ed|ison|ing)\b", r"\bdistinguish(?:ed)?\b", r"\bvs\b\.?",
                r"\bversus\b", r"\bv/s\b", r"\b(?:same as|similar to|identical)\b")
_CHANGED = _any(r"\bchang(?:e|ed|es)\b", r"\bdid .* alter\b", r"\bmodif(?:y|ied)\b")
_CROSSWALK = _any(r"\breplac(?:e|ed|es|ing|ement)\b", r"\bcorrespond(?:s|ing)?\b", r"\bequivalents?\b", r"\bcounterparts?\b",
                  r"\b(?:succe|prede)c?essors?\b", r"\brenumber(?:ed)?\b", r"\b(?:now|earlier|previously|formerly) (?:called|known|numbered)\b",
                  r"\bcalled in\b", r"\b(?:new|old|earlier|previous|former) (?:section|number|provision|law|code|act)\b", r"\bmapp(?:ed|ing)\b",
                  r"\b(?:became|become)\b")
_STATUS = _any(r"\bin force\b", r"\binto (?:force|effect)\b", r"\bstill (?:valid|appl\w+|the law|law|exists?|good law|a crime|an offence)\b",
               r"\brepeal(?:ed)?\b", r"\bstr(?:ike|uck|ikes|iking) down\b", r"\bcommence(?:d|ment)?\b", r"\babolished\b", r"\bscrapped\b",
               r"\bnotified\b", r"\b(?:un)?constitutional(?:ity)?\b", r"\bdeleted\b", r"\bomitted\b", r"\bvalid (?:on|in|now|today)\b",
               r"\bapplicable (?:on|in|now|today)\b", r"\beffective (?:date|from)\b")
# Which law governs a pending case is a legal question, not a look at the calendar.
_REASONING = _any(r"\bpending\b", r"\btri(?:al|als|ed)\b", r"\bretrospective(?:ly)?\b", r"\bsavings?\b", r"\bongoing\b", r"\btransition\w*\b",
                  r"\b(?:non-?)?(?:bail|cogni[sz]|compound|tri)able\b", r"\bwhy\b", r"\bhow (?:do|does|can|should|to)\b", r"\bprocedure\b",
                  r"\bingredients?\b", r"\bif\b", r"\bfiled\b", r"\bregistered\b")
# The old law can still govern what was done under it, so "is it in force?" is not the whole question.
_OLD_CASES = _any(r"\bfirs?\b(?!\s+(?:no|number)\b)", r"\bcommitted\b", r"\b(?:old|past|earlier|previous|existing) (?:offen[cs]es?|cases?|crimes?|complaints?|acts done)\b",
                  r"\bcharges?(?:d|heet)?\b", r"\barrested\b",
                  r"\b(?:acts|offen[cs]es?|crimes?|incidents?|cases?|conduct|things)\s+(?:done\s+|from\s+)?(?:before|prior\s+to|until|till)\b")
# What was a crime under a repealed section may be one under a new section: its status does not answer this.
_STILL_A_CRIME = _any(r"\bstill (?:(?:a )?(?:crime|criminal|illegal|punishable)|an offen[cs]e)\b")
_ASKS_MORE = re.compile(r"^(?:is|are|can|could|does|do|may|who|when|how|why|whether)\b", re.IGNORECASE)
_CASE = _any(r"\bjudg(?:e)?ments?\b", r"\bcase[- ]laws?\b", r"\brulings?\b", r"\bprecedents?\b", r"\bverdicts?\b", r"\blandmark\b", r"\bleading cases?\b",
             r"\bheld in\b", r"\bquash(?:ed|ing)?\b", r"\bratio decidendi\b", r"\boverruled\b")
_COURT_SAYS = _any(r"\bcourts?(?: of [A-Z]\w+)? (?:on|about|held|hold|holds|said|says|ruled|rules|decided|observed|view|views|guidelines|decisions?|"
                   r"directions?|interpret\w*)\b", r"\bSC (?:on|held|said|ruled|guidelines|decisions?)\b",
                   r"\b(?:held|decided|ruled|laid down|guidelines|decisions?) (?:by|of) the (?:supreme|high|apex)\b",
                   r"\bdid the (?:supreme|high|apex) court\b")
_PARTIES = re.compile(r"\b[A-Z][\w.]*(?: [A-Z&][\w.]*)* (?:[vV]\.?|[vV]ersus|[vV]s\.?) (?=[A-Z])")
_PARTY = _any(r"\b(?:state|union|government|govt|commissioner|republic|anr|ors|others|another|ltd|director|cbi)\b")
_GOES_ON = _any(r"^(?:and|but|also|so|then|what about|how about|what if)\b")
_PRONOUN = _any(r"\b(?:that|this|it|its|those|these|they|them|the same(?! as\b)|such|above)\b")
_EXPLETIVE = _any(r"\bis it (?:true|correct|right|a crime|an offence|illegal|legal|lawful|possible|necessary|allowed|punishable|mandatory|compulsory)\b(?: that\b)?",
                  r"\bit is (?:true|said|correct)\b(?: that\b)?", r"\b(?:say|says|said|mean|means|so|such|held|provides?) that\b")
_NO_TOPIC = _any(r"(?:non)?(?:bail|cogni[sz]|compound)able", r"more|further|again|else|held|differen(?:ce|t)|differs?|compared?|corresponding",
                 r"(?:judg(?:e)?ment|ruling|decision)s?|cases|court|supreme|high")
_LEGAL = _any(r"\b(?:law|laws|legal(?:ly)?|illegal|lawful|court|courts|judge|judges|police|crimes?|criminal|offen[cs]es?|punish\w*|penalt\w*|arrest\w*|"
              r"bail|fir|trial|accused|convict\w*|acquit\w*|evidence|witness\w*|murder\w*|theft|rape\w*|assault\w*|fraud|cheat\w*|dowry|custody|"
              r"warrant\w*|magistrate|appeal\w*|complaint\w*|sentence\w*|imprison\w*|jail|prison\w*|rights?|constitution\w*|act|section|statute\w*|"
              r"divorce|contract|property|tax|marriage|will|suicide|kidnap\w*|abduct\w*|robbery|extort\w*|defam\w*|sedition|terroris\w*|homicide|"
              r"confession\w*|summons|lawyer|advocate|amendment\w*|bill|gazette|repeal\w*|liable|liability|sue|steal\w*|stolen|kill\w*|hurt|weapon\w*|"
              r"harass\w*|stalk\w*|violence|victim\w*|parole|probation|juvenile|minor|consent|tenant|landlord|employ\w*|consumer|cheque)\b")


def has_legal_word(text: str) -> bool:
    return _LEGAL.search(text) is not None


def by_rules(entities: Entities, text: str, filters: SearchFilters, *, has_history: bool) -> Intent | None:
    """The intent, or None when the wording has to decide. ``text`` is the cleaned question."""
    e = entities
    named = bool(e.provisions)
    laws = [a for a in e.acts if a in ACTS]
    reasoning = _REASONING.search(text) is not None

    # "should I do that", "is that still an offence under the BNS?": what is meant has to be known before anything else is decided
    if _points_back(text, e, has_history=has_history):
        return "follow_up"
    if _ADVICE.search(_POLITE.sub(" ", text)):
        return "advice_seeking"
    if e.cases or _is_case_name(text, e):
        return "case_law"
    if _COMPARE.search(text) or _CHANGED.search(text) and (named or len(laws) > 1):
        return "compare"
    if named and laws and not reasoning and _CROSSWALK.search(text):
        return "crosswalk"
    reasoning = reasoning or _OLD_CASES.search(text) is not None or named and _STILL_A_CRIME.search(text) is not None
    if (laws or named) and not reasoning and _STATUS.search(text):
        return "temporal_status"
    if laws and not reasoning:
        old_and_new = any(ACTS[a].repealed_on for a in laws) and any(not ACTS[a].repealed_on for a in laws)
        if named and old_and_new and len(e.provisions) == 1:
            return "crosswalk"  # "302 IPC in BNS"
    if e.court and _COURT_SAYS.search(text) or _CASE.search(text):
        return "case_law"
    if named and not reasoning and len(e.words) <= (0 if _ASKS_MORE.search(text) else _MAX_LOOKUP_WORDS):
        dated = filters.as_of or e.dates.end or e.dates.problem
        return "temporal_status" if dated and laws else "exact_lookup"
    if has_history and not named and not e.unknown_act and (e.bare_section or not e.words):
        return "follow_up"
    if e.bare_section and not reasoning and len(e.words) <= _MAX_LOOKUP_WORDS:
        return "exact_lookup"
    if filters.courts or filters.cited_sections or filters.tiers and set(filters.tiers) <= _JUDGMENT_TIERS:
        return "case_law"
    return "conceptual" if named else None


def _is_case_name(text: str, entities: Entities) -> bool:
    """ "Lalita Kumari v. Government of Uttar Pradesh", not "Murder vs Culpable Homicide"."""
    match = _PARTIES.search(text)
    return bool(match and not entities.acts and (_PARTY.search(text) or re.search(r" [vV]\.? $", match[0])))


def _points_back(text: str, entities: Entities, *, has_history: bool) -> bool:
    """Whether the question means something said before. Without an earlier question, only what makes no sense alone counts."""
    names = act_names(text)
    before_names = _EXPLETIVE.sub(" ", text[:names[0][0]] if names else text)  # "is the BNS in force and when did it start"
    pronoun = _PRONOUN.search(before_names) is not None
    if has_history:
        return (pronoun or _GOES_ON.search(text) is not None) and len(entities.words) <= _MAX_LOOKUP_WORDS
    alone = not (entities.provisions or entities.acts or entities.cases or entities.unknown_act or entities.bare_section)
    no_topic = all(_NO_TOPIC.fullmatch(w) for w in entities.words)
    if alone or entities.acts and not entities.provisions:  # "and under the BNS?", "is that an offence under the BNS?"
        return no_topic and (pronoun or _GOES_ON.search(text) is not None)
    return pronoun and no_topic and len(entities.provisions) == 1 and _COMPARE.search(text) is not None  # "how is that different from 304 IPC?"


@functools.cache
def examples() -> dict[Intent, tuple[str, ...]]:
    text = files("bharat_law.query").joinpath("intent_examples.yaml").read_text(encoding="utf-8")
    return {intent: tuple(group) for intent, group in yaml.safe_load(text).items()}


class IntentModel:
    """Embeds the examples once; after that a question costs one matrix product."""

    def __init__(self, groups: Mapping[Intent, Sequence[str]], embed: Callable[[str], np.ndarray]) -> None:
        self._intents = tuple(groups)
        centroids = np.stack([np.mean([embed(text) for text in groups[i]], axis=0) for i in self._intents])
        self._centroids = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)

    def classify(self, vector: np.ndarray) -> tuple[Intent, float]:
        """The nearest intent, and its lead over the second."""
        scores = self._centroids @ vector
        order = np.argsort(-scores)
        return self._intents[order[0]], float(scores[order[0]] - scores[order[1]])


def settle(intent: Intent, lead: float, text: str, *, min_lead: float, scope_lead: float) -> Intent:
    """What to believe of the model. "conceptual" is the safe answer: it searches everything. The others narrow the search
    or refuse, so they need a clear lead, and a question with a legal word is never out of scope."""
    if intent == "out_of_scope":
        return intent if lead >= scope_lead and not has_legal_word(text) else "conceptual"
    return intent if lead >= min_lead else "conceptual"
