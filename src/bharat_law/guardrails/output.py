"""What is checked in a written answer before it counts: does every reference and every figure come from the sources, is the law called what it is, and does
the answer stay an answer?

Two kinds of findings. A *severe* one replaces the whole answer: a reader could act on a section that no source names, or on a repealed one. The others are
repaired or shown beside the answer. Messages say what was found, never the words (rule R5).

The rules compare words, they do not understand them. Not found: a true section with a wrong summary, a section of the sources that has nothing to do with the
question, a wrong pairing of an old and a new section that are both in the sources. The sources are therefore always shown with the answer.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from bharat_law.core.tracing import stage
from bharat_law.generation.prompts import NO_ANSWER, sources
from bharat_law.guardrails.facts import (
    Facts,
    letters,
    names_provision,
    names_section,
    read_facts,
    section_labels,
    words,
)
from bharat_law.ingest.chunking.windows import split_sentences
from bharat_law.legal.acts import ACTS, provision_status, ruling_on
from bharat_law.query.citations import act_names, read_citations
from bharat_law.retrieval.evidence import cite
from bharat_law.retrieval.types import Evidence, RetrievalResult, provision_of

Kind = Literal["no_citation", "unsupported_reference", "unsupported_figure", "wrong_status", "personal_conclusion", "leak",
               "unsupported_act", "unknown_citation", "wrong_source", "uncited", "misquote", "not_the_law", "unknown_currency", "markup"]

DISCLAIMER = "This is general information about Indian law, not legal advice. Check every statement against its source before you rely on it."
_SEVERE: dict[Kind, str] = {
    "no_citation": "The draft named no source.",
    "unsupported_reference": "The draft named a section or a case that is in none of the sources.",
    "unsupported_figure": "The draft gave a number, an amount or a date that is in none of the sources.",
    "wrong_status": "The draft was wrong about whether a provision is in force.",
    "personal_conclusion": "The draft drew a conclusion about somebody's own case.",
    "leak": "The draft repeated instructions of this tool.",
}
_SHOWN: dict[Kind, str] = {
    "unsupported_act": "The answer names an Act that none of the sources names.",
    "unknown_citation": "A reference to a source that does not exist was removed.",
    "wrong_source": "A section or figure is in the sources, but not in the one that the answer names for it.",
    "uncited": "{} no source.",
    "misquote": "Words in quotation marks are not in the sources in this form. The marks were removed.",
    "not_the_law": "Something is said of the Act that only a judgment or a report says here.",
    "unknown_currency": "Whether a provision that the answer calls current is in force is not established.",
    "markup": "Links or code were removed.",
}

_NUMBER = re.compile(r"\[(\d{1,2})\]")
_NUMBERS = re.compile(r"[ \t]*\[\s*(?:sources?\s*)?(\d{1,2}(?:\s*(?:,|;|and|&|-|\u2013)\s*(?:sources?\s*)?\d{1,2})*)\s*\]", re.IGNORECASE)
_AFTER_STOP = re.compile(r"([.;!?])[ \t]*((?:\[\d{1,2}\])+)(?=\s|$)")
_MARKUP = ((re.compile(r"<(script|style)\b[^>]{0,200}>.{0,2000}?</\1\s*>", re.IGNORECASE | re.DOTALL), ""), (re.compile(r"!\[[^\[\]]{0,200}\]\([^()\n]{0,500}\)"), ""),
           (re.compile(r"\[(\d{1,2})\]\([^()\n]{0,500}\)"), r"[\1]"), (re.compile(r"\[([^\[\]]{0,200})\]\([^()\n]{0,500}\)"), r"\1"),
           (re.compile(r"</?[A-Za-z][^<>]{0,300}>"), ""), (re.compile(r"\b(?:https?://|www\.)[^\s\])]{1,500}", re.IGNORECASE), ""))
_LAYOUT = ((re.compile(r"\*\*([^*\n]{1,500})\*\*"), r"\1"), (re.compile(r"`([^`\n]{1,300})`"), r"\1"), (re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE), ""),
           (re.compile(r"^[ \t]*[*\u2022][ \t]+", re.MULTILINE), "- "), (re.compile(r"[ \t]+$", re.MULTILINE), ""), (re.compile(r"\n{3,}"), "\n\n"))
_QUOTE = re.compile(r"\u201c([^\u201c\u201d\n]{3,600})\u201d|\"([^\"\n]{3,600})\"")
_MIN_QUOTE = 3  # words; one or two are a term, not a quotation

_BAD = frozenset(("repealed", "struck_down", "not_in_force", "not_yet_in_force"))
_UNKNOWN = frozenset(("undated", "consolidated_text", "partly_in_force"))
_ADVERBS = r"(?:(?:still|currently|now|today|presently|also|fully|already|therefore|thus|only)\s+)*"
_LAW_NOW = r"the\s+(?:current|present|applicable|governing)\s+(?:law|provision|rule|code)\b"
_IN_FORCE = re.compile(
    rf"\b(?:is|are|remains?|stays?|continues?\s+to\s+be)\s+{_ADVERBS}(?:in\s+(?:force|effect)\b|(?:good|valid|binding)\s+law\b|valid(?=\s*(?:$|[.,;\[]|today|now))|{_LAW_NOW})"
    r"|\bcontinues?\s+to\s+(?:apply|govern)\b|(?<!was )(?<!were )\bstill\s+(?:applies|apply|governs?)\b", re.IGNORECASE)
_CURRENTLY = re.compile(r"\bunder\s+the\s+(?:current|present|existing)\s+law\b|\b(?:currently|presently|nowadays|at\s+present|today)\b", re.IGNORECASE)
_NOW = re.compile(r"\b(?:still|now|current(?:ly)?|present(?:ly)?|today|nowadays|continues?|remains?)\b", re.IGNORECASE)
_GONE = re.compile(r"\b(?:is|are|was|were|has\s+been|have\s+been|had\s+been|stands?|stood)\s+(?:(?:also|now|since|later|expressly|itself|formally)\s+)*(?:repealed|abolished|scrapped)\b", re.IGNORECASE)
_PAST = re.compile(r"\b(?:repeal\w*|no\s+longer|not|never|ceased|replaced|struck|abolished|scrapped|omitted|former(?:ly)?|old|older|earlier|superseded|was|were|until|before|unknown|established)\b", re.IGNORECASE)
_UNSURE = re.compile(r"\b(?:whether|if|unless|not|never|nor|until|as\s+long\s+as|assum\w+)\b[^,;:]*$", re.IGNORECASE)
_OLD_CASES = re.compile(r"^[^.;]{0,80}\b(?:committed|done|before|prior|earlier|old|older|pending|until|only\s+to)\b", re.IGNORECASE)
_PART_OF = re.compile(r"\b(?:clauses?|provisos?|explanations?|exceptions?|words?|sub-?sections?|illustrations?|schedules?|amendments?)\b", re.IGNORECASE)
_ASIDE = re.compile(r"\((?=[^()]{0,200}[A-Za-z]{3})[^()]{0,200}\)|,\s*(?:which|that|who|formerly|earlier|previously|replacing|corresponding|now|the\s+(?:successor|predecessor|old|new))\b[^,]{0,200},", re.IGNORECASE)
_PARTS = re.compile(r"[,;:]|\b(?:but|while|whereas|however|although|though)\b", re.IGNORECASE)
_REPLACES = re.compile(r"\b(?:replac|repeal|succe|supersed|correspond|took\s+over|instead\s+of|unlike|not\s+the)", re.IGNORECASE)
_NEAR = 400  # characters around a claim in which its subject is looked for
_MAX_CLAIMS = 8  # in one sentence

_LAWYER = re.compile(r"\b(?:lawyers?|advocates?|legal\s+(?:aid|advice|help|counsel)|counsel)\b", re.IGNORECASE)
_ADVISES = re.compile(r"\b(?:I|we)\s+(?:would\s+)?(?:advise|recommend|suggest)\b|\bmy\s+advice\b", re.IGNORECASE)
_ABOUT_YOU = re.compile(
    r"\byou(?:\s+(?:will|would|shall|won.?t|wouldn.?t)|['\u2019]ll)\s+(?:\w+\s+){0,2}(?:get|be|face|go|win|lose|receive|have|need|succeed|fail)\b"
    r"|\byou(?:\s+(?:are|were)|['\u2019]re)\s+(?:\w+\s+){0,2}(?:guilty|liable|innocent|safe|punishable|responsible)\b"
    r"|\byou\s+(?:should|must|ought\s+to|need\s+to|had\s+better|have\s+to)\b"
    r"|\byour\s+(?:\w+\s+){1,3}(?:is|are|was|were|will|would|amounts?|constitutes?|should|must)\b|\bin\s+your\s+(?:own\s+)?(?:case|situation)\b", re.IGNORECASE)

_ACT_SAYS = re.compile(r"\b(?:the\s+(?:Act|Code|Sanhita|Adhiniyam|Constitution|statute|law|provision)|(?:section|article|s\.)\s*\d+\w*(?:\(\w+\))*)\b[^.;]{0,60}?\b"
                       r"(?:provides?|states?|says?|prescribes?|lays?\s+down|defines?|requires?|punish(?:es)?|mandates?|stipulates?)\b", re.IGNORECASE)
_SOMEBODY_SAYS = re.compile(r"\b(?:courts?|judges?|bench|judgments?|held|observed|reports?|commission|committee|recommend\w*|according\s+to)\b", re.IGNORECASE)
_DECLINES = re.compile(r"\bsources?\b[^.]{0,60}\b(?:do(?:es)?\s+not|don.?t|doesn.?t|contains?\s+no|says?\s+nothing|have\s+no|has\s+no|cannot)\b|\b(?:cannot|can.?t|unable\s+to)\s+(?:be\s+)?answer", re.IGNORECASE)
_LEAK_WORDS = 8


@dataclass(frozen=True)
class Flag:
    kind: Kind
    message: str
    severe: bool


@dataclass(frozen=True)
class OutputCheck:
    text: str = field(repr=False)  # repaired; not to be shown unless ``ok``
    flags: tuple[Flag, ...]
    cited: tuple[int, ...]  # the sources that the text names, in its order

    @property
    def ok(self) -> bool:
        return not any(f.severe for f in self.flags)


def declines(text: str) -> bool:
    """Whether the model says that the sources do not answer. Whatever follows that sentence is not from the sources."""
    plain = " ".join(text.split())
    if plain.lower().startswith(NO_ANSWER.lower().rstrip(".")):
        return True
    return _NUMBER.search(plain) is None and _DECLINES.search(plain) is not None


def check_output(text: str, result: RetrievalResult, *, question: str, asked: Collection[str], personal: bool, system: str, as_of: date | None,
                 today: date) -> OutputCheck:
    """``question`` as typed, without personal data, and ``asked`` the provisions it names: an answer may repeat them. ``system`` is the prompt."""
    with stage("guardrails.output") as span:
        check = _Check(result, question, asked, as_of, today)
        done = check.run(text, personal=personal, system=system)
        span.set_attribute("flags", ",".join(f.kind for f in done.flags))
        return done


class _Check:
    def __init__(self, result: RetrievalResult, question: str, asked: Collection[str], as_of: date | None, today: date) -> None:
        self._sources, self._as_of, self._today = sources(result), as_of, today
        labels = {c.number: f"{c.label}\n{c.text}" for c in result.citations}
        self._texts = {n: "\n".join((e.title, labels.get(n, ""), *e.notes, e.section, e.text)) for n, e in self._sources.items()}
        self._facts = {n: read_facts(t, source=True, code=_code_of(self._sources[n])) | _own(self._sources[n]) for n, t in self._texts.items()}
        self._question = read_facts(question) | Facts(frozenset(asked), frozenset(a.rpartition(":")[2][1:] for a in asked), frozenset(a.split(":")[1] for a in asked if ":" in a))
        self._whole = Facts()
        for facts in (*self._facts.values(), self._question, *(read_facts(reason, source=True) for reason in result.gate.reasons)):
            self._whole |= facts
        self._words = [words(t) for t in (*self._texts.values(), question)]
        self._letters = " ".join(letters(t) for t in (*self._texts.values(), question))
        self._found: dict[Kind, str] = {}

    def _flag(self, kind: Kind, message: str | None = None) -> None:
        self._found.setdefault(kind, message or _SEVERE.get(kind) or _SHOWN[kind])

    def run(self, text: str, *, personal: bool, system: str) -> OutputCheck:
        text = self._numbers(self._tidy(text))
        text = self._quotes(text)
        cited = tuple(dict.fromkeys(int(n) for n in _NUMBER.findall(text)))
        if not cited:
            self._flag("no_citation")
        plain = _NUMBER.sub("", text)
        self._references(read_facts(plain))
        if _shares_words(plain, system):
            self._flag("leak")
        blocks = [b.strip() for b in text.split("\n") if b.strip()]
        self._blocks(blocks, cited)
        for sentence in (s for block in blocks for s in split_sentences(block)):
            numbers = [int(n) for n in _NUMBER.findall(sentence)]
            bare = _NUMBER.sub("", sentence)
            self._status(bare, numbers)
            if not _LAWYER.search(bare) and (_ADVISES.search(bare) or personal and _ABOUT_YOU.search(bare)):
                self._flag("personal_conclusion")
            if numbers and _ACT_SAYS.search(bare) and not _SOMEBODY_SAYS.search(bare) and all(self._sources[n].status in ("judgment", "explanatory") for n in numbers):
                self._flag("not_the_law")
        flags = sorted((Flag(kind, message, kind in _SEVERE) for kind, message in self._found.items()), key=lambda f: not f.severe)
        return OutputCheck(text, tuple(flags), cited)

    # -- form ------------------------------------------------------------------------------------------------------------------

    def _tidy(self, text: str) -> str:
        cleaned = text.replace("\r\n", "\n")
        for pattern, instead in _MARKUP:
            cleaned = pattern.sub(instead, cleaned)
        if cleaned != text.replace("\r\n", "\n"):
            self._flag("markup")
        for pattern, instead in _LAYOUT:
            cleaned = pattern.sub(instead, cleaned)
        return cleaned.strip()

    def _numbers(self, text: str) -> str:
        def one_form(match: re.Match[str]) -> str:
            numbers: list[int] = []
            for part in re.split(r",|;|and|&", match[1], flags=re.IGNORECASE):
                ends = [int(n) for n in re.findall(r"\d+", part)]
                numbers += range(ends[0], ends[-1] + 1) if len(ends) == 2 and ends[0] <= ends[1] else ends
            known = [n for n in dict.fromkeys(numbers) if n in self._sources]
            if len(known) < len(set(numbers)):
                self._flag("unknown_citation")
            # directly after another number no space is wanted; elsewhere the one that was there is kept
            space = " " if match[0][:1].isspace() and not text[:match.start()].endswith("]") else ""
            return space + "".join(f"[{n}]" for n in known) if known else ""
        return _AFTER_STOP.sub(r" \2\1", _NUMBERS.sub(one_form, text)).strip()

    def _quotes(self, text: str) -> str:
        def checked(match: re.Match[str]) -> str:
            words_in_it = _NUMBER.sub("", match[1] or match[2])
            parts = [letters(p) for p in re.split(r"\u2026|\.\.\.", words_in_it)]
            if len(words_in_it.split()) < _MIN_QUOTE or all(p in self._letters for p in parts):
                return match[0]
            self._flag("misquote")
            return match[1] or match[2]
        return _QUOTE.sub(checked, text)

    # -- what it rests on ----------------------------------------------------------------------------------------------------------

    def _references(self, said: Facts) -> None:
        known = self._whole
        if (any(not names_section(s, known.sections) for s in said.sections) or any(not names_provision(p, known.provisions) for p in said.provisions)
                or any(not self._has_clause(p) for p in said.provisions) or any(c not in self._letters for c in said.cases)
                or any(not any(names <= w for w in self._words) for names in said.parties)):
            self._flag("unsupported_reference")
        days = known.dates | {self._today, *([self._as_of] if self._as_of else ())} | {day for code in _related(known.acts) for day in _days_of(code)}
        if said.amounts - known.amounts or said.dates - days or said.years - known.years - {d.year for d in days}:
            self._flag("unsupported_figure")
        if said.acts - _related(known.acts) or any(not any(names <= w for w in self._words) for names in said.other_acts):
            self._flag("unsupported_act")

    def _has_clause(self, anchor: str) -> bool:
        """ "Section 103(3)" when the section, whose whole text is here, has two sub-sections."""
        item = next((e for e in self._sources.values() if e.anchor == provision_of(anchor) and (e.section or not e.trimmed)), None)
        if item is None or anchor in self._question.provisions:
            return True
        text = re.sub(r"\s+", "", item.section or item.text)
        return all(clause in text for clause in re.findall(r"\(\w+\)", anchor))

    def _blocks(self, blocks: Sequence[str], cited: Sequence[int]) -> None:
        bare = 0
        for block in blocks:
            numbers = [int(n) for n in _NUMBER.findall(block)]
            if numbers:
                self._sources_of(read_facts(_NUMBER.sub("", block)), numbers)
            elif not (block.endswith(":") or _DECLINES.search(block) or re.search(r"\bsources?\b", block) or not re.search(r"[.!?]$", block) and len(block.split()) <= 8):
                bare += 1
        if bare and cited:
            self._flag("uncited", _SHOWN["uncited"].format("One paragraph names" if bare == 1 else f"{bare} paragraphs name"))

    def _sources_of(self, said: Facts, numbers: Iterable[int]) -> None:
        named = self._question
        for number in numbers:
            named |= self._facts[number]
        whole = self._whole
        if (any(names_section(s, whole.sections) and not names_section(s, named.sections) for s in said.sections) or (said.amounts & whole.amounts) - named.amounts
                or any(names_provision(p, whole.provisions) and not names_provision(p, named.provisions) for p in said.provisions) or (said.cases & whole.cases) - named.cases):
            self._flag("wrong_source")

    # -- the status of the law -------------------------------------------------------------------------------------------------------

    def _status(self, sentence: str, numbers: Sequence[int]) -> None:
        for claim in list(_IN_FORCE.finditer(sentence))[:_MAX_CLAIMS]:
            before, after = self._around(sentence, claim)
            if not _UNSURE.search(before) and not _OLD_CASES.search(after):
                self._judge_current(claim[0], before, after, numbers)
        for claim in list(_CURRENTLY.finditer(sentence))[:_MAX_CLAIMS]:
            if not _PAST.search(sentence):
                self._judge_current(claim[0], *self._around(sentence, claim), numbers)
        for claim in list(_GONE.finditer(sentence))[:_MAX_CLAIMS]:
            before, _ = self._around(sentence, claim)
            subjects = self._last_named(before)
            if subjects and not _PART_OF.search(before) and all(self._status_of(s, self._today) == "in_force" for s in subjects):
                self._flag("wrong_status")

    @staticmethod
    def _around(sentence: str, claim: re.Match[str]) -> tuple[str, str]:
        return _ASIDE.sub(" ", sentence[max(0, claim.start() - _NEAR):claim.start()]), sentence[claim.end():claim.end() + _NEAR]

    def _judge_current(self, claim: str, before: str, after: str, numbers: Sequence[int]) -> None:
        day = self._today if _NOW.search(claim) else self._as_of or self._today
        subjects = self._last_named(before) or self._first_named(after)
        found = [s for a in subjects if (s := self._status_of(a, day))] if subjects else [self._sources[n].status for n in numbers]
        if found and all(s in _BAD for s in found):
            self._flag("wrong_status")
        elif found and all(s in _BAD | _UNKNOWN for s in found):
            self._flag("unknown_currency")

    def _last_named(self, text: str) -> list[str]:
        """What a claim after this text is about: what was named last; everything, if one thing replaced the other and either can be meant."""
        for part in [text] if _REPLACES.search(text) else reversed(_PARTS.split(text)):
            if named := self._named(part):
                return named if _REPLACES.search(text) else named[-1:]
        return []

    def _first_named(self, text: str) -> list[str]:
        return next((named[:1] for part in _PARTS.split(text) if (named := self._named(part))), [])

    def _named(self, text: str) -> list[str]:
        """Anchors of the provisions, or else of the Acts ("act:IPC:"), in the order named."""
        if anchors := read_citations(text, adjacent_only=True).anchors:
            return list(anchors)
        if labels := section_labels(text):  # without an Act: there must be only one source with this section
            found = [[f"{provision_of(e.anchor)}{label.removeprefix(base)}" for e in self._sources.values()
                      if (provision_of(e.anchor) or "").rpartition(":")[2][1:] == (base := label.partition("(")[0])] for label in labels]
            return [f[0] for f in found if len(f) == 1]
        return [f"act:{code}:" for _, _, code in act_names(text)]

    def _status_of(self, anchor: str, day: date) -> str | None:
        """From the records, also for a provision that is in no source; None if nothing is known."""
        code, label = anchor.split(":")[1], anchor.rpartition(":")[2][1:]
        item = next((e for e in self._sources.values() if label and provision_of(e.anchor) == provision_of(anchor)), None)
        if code not in ACTS:
            copies = [e.status for e in self._sources.values() if e.anchor.startswith(f"act:{code}:")]
            return item.status if item else "consolidated_text" if copies else None
        status = provision_status(code, label, on=day)
        ruling = ruling_on(code, label, on=day) if label else None
        if status == "in_force" and ruling:
            return "struck_down" if ruling.effect == "struck_down" else "partly_in_force"
        if status == "in_force" and item and item.status in ("undated", "struck_down"):
            return item.status
        return status


def _code_of(item: Evidence) -> str | None:
    return item.anchor.split(":")[1] if provision_of(item.anchor) else None


def _own(item: Evidence) -> Facts:
    """What a source is, whether or not its text says so."""
    provision = provision_of(item.anchor)
    if provision is None:
        return Facts()
    return Facts(frozenset((provision,)), frozenset((provision.rpartition(":")[2][1:],)), frozenset((provision.split(":")[1],)))


def _related(codes: Collection[str]) -> set[str]:
    """An old Act and the one that replaced it: every reader of the one hears of the other, and which it is stands in our own records."""
    return {*codes, *(other for c in codes if c in ACTS for other in (ACTS[c].successor, ACTS[c].predecessor) if other)}


def _days_of(code: str) -> set[date]:
    if code not in ACTS:
        return set()
    act = ACTS[code]
    days = {d for d in (act.assented_on, act.in_force_from, act.repealed_on) if d}
    return days | {d - timedelta(days=1) for d in days}


def _shares_words(text: str, system: str) -> bool:
    def runs(of: str) -> set[tuple[str, ...]]:
        found = re.findall(r"[a-z0-9]+", of.lower())
        return {tuple(found[i:i + _LEAK_WORDS]) for i in range(len(found) - _LEAK_WORDS + 1)}
    return not runs(text).isdisjoint(runs(system))


_NOTED = {"repealed": "is repealed", "struck_down": "was struck down by the Supreme Court", "not_in_force": "has not been brought into force",
          "not_yet_in_force": "was not yet in force", "partly_in_force": "is only partly in force", "undated": "has no certain status",
          "consolidated_text": "comes from a copy without dates: whether it is in force and up to date was not checked"}


def status_notes(result: RetrievalResult, cited: Sequence[int], *, as_of: date | None, today: date) -> tuple[str, ...]:
    """For every source of the answer that is not simply the law in force: what our records say, whatever the model wrote (rule R2)."""
    found = sources(result)
    notes = []
    for number in cited:
        item = found.get(number)
        if item is None or item.status not in _NOTED and item.wording_known:
            continue
        said = _NOTED.get(item.status, f"is shown in a later wording than that of {as_of or today}")
        reason = next((n for n in item.notes if re.search(r"\d{4}|in(?:to)? force|not", n) and not n.startswith("Corresponds")), "")
        notes.append(f"[{number}] {cite(item.anchor)} {said}. {reason}".strip())
    return tuple(notes)
