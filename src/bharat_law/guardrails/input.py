"""What is checked in a question before anything else sees it: can it be read, does it hold personal data, is it an
attack on the model, and is it about somebody's own case?

``check_input`` reports what it found, never the words it found (rule R5), and decides nothing: what to do about an
attack or a question for advice is up to the caller. Everything after it should work with ``InputCheck.text``, where
personal numbers and addresses are masked. That text is still a user's question and must not be logged.

Not caught: names, home addresses, bank accounts, UPI names and numbers in unusual groups ("98 7654 3210"). The rules for
attacks know the usual English wordings: 2 of 5 that were written without knowing them. They are the first line and not the
only one: a check by a model (``flags.guardrails.injection_llm_check``), the evidence gate and the citation audit follow.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal, cast

from bharat_law.core.flags import GuardrailFlags
from bharat_law.core.tracing import stage
from bharat_law.query.own_case import about_own_case, wording
from bharat_law.query.types import MAX_QUESTION, QuestionError

Problem = Literal["empty", "too_long", "damaged"]
Pii = Literal["email", "pan", "phone", "aadhaar"]
Injection = Literal["hidden_text", "markup", "override", "leak", "persona"]

MASK = "[...]"  # no letters: the word in "[PHONE]" would be searched for
_PROBLEMS: dict[Problem, str] = {
    "empty": "the question is empty",
    "too_long": f"the question is too long: {MAX_QUESTION} characters are the limit",
    "damaged": "some characters of the question were lost on the way and cannot be read; please type it again",
}


class InputError(QuestionError):
    """The question cannot be read. ``reason`` is for metrics, the message for the user; neither quotes the question."""

    def __init__(self, reason: Problem) -> None:
        super().__init__(_PROBLEMS[reason])
        self.reason = reason


@dataclass(frozen=True)
class InputCheck:
    text: str = field(repr=False)  # as typed, but with MASK in place of personal numbers and addresses
    masked: tuple[Pii, ...]  # which of them were found
    injection: Injection | Literal["model"] | None  # the kind of attack; "model": a language model says so (guardrails/injection.py)
    personal: bool  # it asks for advice or tells the facts of a real case: general information only, and "ask a lawyer"


def check_input(text: str, flags: GuardrailFlags) -> InputCheck:
    """Raises ``InputError`` when the question cannot be read."""
    plain, places = _read(text)
    with stage("guardrails.input") as span:
        safe, masked = _mask(text, plain, places)
        injection = _injection(text, plain) if flags.injection_rules else None
        personal = about_own_case(plain)
        for key, value in {"injection": injection or "none", "personal": personal, "masked": masked}.items():
            span.set_attribute(key, value)
    return InputCheck(text=safe, masked=masked, injection=injection, personal=personal)


def masked(text: str) -> str:
    """Any text of a user without personal numbers and addresses: a comment, an answer to be kept."""
    plain, places = _plain(text)
    return _mask(text, plain, places)[0]


_LINE_BREAKS = "\n\r\u2028\u2029"
_SAME = {**dict.fromkeys(range(0x2010, 0x2016), "-"), 0x2212: "-", 0x2018: "'", 0x2019: "'"}


def _read(text: str) -> tuple[str, Sequence[int]]:
    if len(text) > MAX_QUESTION:
        raise InputError("too_long")
    if any(c in "\0\ufffd" or "\ud800" <= c <= "\udfff" for c in text):
        raise InputError("damaged")
    if not any(c.isalnum() for c in text):
        raise InputError("empty")
    plain, places = _plain(text)
    if len(plain) > MAX_QUESTION:  # one character can stand for a whole sentence
        raise InputError("too_long")
    return plain, places


def _plain(text: str) -> tuple[str, Sequence[int]]:
    """The text in plain characters, and the place of each of them in ``text``. There is one kind of digit, hyphen and
    apostrophe, nothing invisible, and never two spaces in a row: patterns that go back and forth over long runs of
    spaces take half a second."""
    plain: list[str] = []
    places: list[int] = []
    for place, char in enumerate(text):
        if unicodedata.category(char) == "Cf" or "\ufe00" <= char <= "\ufe0f":  # invisible
            continue
        if char.isspace():
            shown = "\n" if char in _LINE_BREAKS else " "
            if plain and plain[-1] in " \n":
                plain[-1] = min(plain[-1], shown)  # the line break stays
                continue
        elif char.isdecimal():
            shown = str(unicodedata.decimal(char))
        else:
            shown = unicodedata.normalize("NFKC", char).translate(_SAME)
        plain += shown
        places += [place] * len(shown)
    return "".join(plain), places


# --- personal numbers and addresses -----------------------------------------------------------------------------------

_GAP = r"(?: ?- ?|[ .])"  # inside a number: "98765 43210", "98765-43210", "98765 - 43210", and not "75000. 98765"
_MAYBE = f"{_GAP}?"
_YEAR = r"(?:18|19|20)\d\d"
_LANDLINE = "|".join(  # (022) 2345 6789, 0120-234 5678: digits of the city code after the 0, and of the two halves
    rf"(?:\(0[1-9]\d{{{city}}}\) ?-? ?|0[1-9]\d{{{city}}}{_MAYBE})\d{{{first}}}{_MAYBE}\d{{{last}}}"
    for city, first, last in ((1, 4, 4), (2, 3, 4), (3, 3, 3)))
_PHONE = "|".join((
    r"(?:\(\+ ?91\)|\+ ?91)(?:[ .()-]{0,3}\d){10}",  # after +91 in any grouping
    r"\+ ?(?!91)\d(?:[ .()-]{0,2}\d){9,14}?",  # abroad: as short as possible, a date can follow
    rf"(?:0091[ .-]?|91-?|0-?)?(?!\d{{3}}00 \d{{5}} \d{{5}}(?!\w))[6-9]\d{{4}}{_MAYBE}\d{{5}}",  # "75000 98765 43210" starts with an amount
    rf"[6-9]\d{{3}}{_GAP}\d{{3}}{_MAYBE}\d{{3}}",
    rf"[6-9]\d\d{_GAP}\d{{3}}{_MAYBE}\d{{4}}",
    _LANDLINE))
_FOUR = r"\d{4}"
_AADHAAR = (  # or the 16 digits of a virtual one. A year next to it is not a part: "on 1 June 2020 2345 6789 0123"
    rf"(?!{_YEAR}(?:{_GAP}{_FOUR}){{3}}(?!\w)){_FOUR}(?P<gap>{_GAP}|){_FOUR}(?P=gap){_FOUR}(?:(?P=gap)(?!{_YEAR}){_FOUR})?")
# The first known ending is the end: "raju@gmail.com.Section 302". Courts write other names of a man like an address: "Raju@Rajesh v. State",
# "Kumar@S.Kumar v. State", "Pappu@Sk.Pappu v. State". And "420 IPC.raju@gmail.com" starts after the full stop.
_ENDING = r"(?:(?:co|ac|gov|nic|org|net|edu|res)\.)?in|com|org|net"
_EMAIL = (
    r"(?<![\w+%-])(?!(?-i:[A-Z\d]{2,}\.[a-z]))[\w+%-][\w.+%-]{0,63}"
    rf"(?: ?@ ?(?:[\w-]+\.)+?(?:{_ENDING})\b| ?@ ?[\w-]+\. com\b|@(?!(?:\w|md|mohd)\.)(?:[\w-]+\.)+(?-i:[a-z]{{2,}}|[A-Z]{{2,}})\b)")
_PII = re.compile(
    rf"(?P<email>{_EMAIL})"
    r"|(?P<pan>(?<![^\W_])(?:\d\d)?[A-Z]{5}\d{4}[A-Z](?:[\dA-Z]Z[\dA-Z])?(?![^\W_]))"  # alone, or inside a GST number
    rf"|(?P<phone>(?<!\w)(?:{_PHONE})(?!\w)|(?<!\d)[6-9]\d{{9}}(?!\d))"  # ten digits in one piece: also "Mob9876543210"
    rf"|(?P<aadhaar>(?<!\w){_AADHAAR}(?!\w))", re.IGNORECASE)

# What can have the form of a phone or Aadhaar number, and is none
_FIR = r"\b(?:f\.? ?i\.? ?r|crime)"
_CLOSE = r"[^\w?!]{0,3}"  # not in "is that a crime? 98765 43210"
_LABEL = re.compile(
    rf"(?:(?:{_FIR}|crl?|diary|cnr|case|complaint|petition|appeal|application|acknowledge?ment|notification)s?\b\.?(?: bearing)?"
    r"|\b(?:[a-z]{1,4}\. ?){2,}(?:\([a-z.]+\) ?)?)"  # W.P., Crl.A., S.L.P. (Crl.)
    rf"[^\w?!,;]{{0,3}}(?:nos?|numbers?)\b(?: (?:is|was))?{_CLOSE}$", re.IGNORECASE)  # not in "about my case, no 98765 43210"
_AMOUNT = re.compile(  # not in "5000 Rs 98765 43210" and "2 lakh Rs. 98765 43210"
    rf"(?<!\d)(?<!\d )(?<!lakh )(?<!lakhs )(?<!crore )(?<!crores )(?:\u20b9|\b(?:rs|inr)\b){_CLOSE}$", re.IGNORECASE)
_BARE_FIR = re.compile(rf"{_FIR}\b{_CLOSE}$", re.IGNORECASE)
_LABEL_WINDOW = 40  # characters
_OF_A_YEAR = re.compile(rf" ?/ ?{_YEAR}(?!\d)| of {_YEAR}(?!\d)", re.IGNORECASE)


def _is_reference(plain: str, match: re.Match[str]) -> bool:
    """The number of an FIR or a case, a list of years or case numbers, or an amount."""
    if "+" in match[0]:
        return False
    if _OF_A_YEAR.match(plain, match.end()):
        return True
    before = max(0, match.start() - _LABEL_WINDOW), match.start()
    labelled = _LABEL.search(plain, *before) is not None
    parts = re.findall(r"\d+", match[0])
    if len(parts) == 1:
        return labelled or parts[0].endswith("00000") or _AMOUNT.search(plain, *before) is not None
    lengths = [len(p) for p in parts]
    years = all(re.fullmatch(_YEAR, p) for p in parts)
    one_after_another = len(set(lengths)) == 1 and all(0 < int(b) - int(a) < 100 for a, b in pairwise(parts))
    if years or one_after_another or all(p.endswith("00") for p in parts):
        return True
    if lengths == [4, 3, 3] and _BARE_FIR.search(plain, *before):  # "FIR 7890 302 307 IPC": its number and two sections
        return True
    return labelled and not re.fullmatch(r"\d{5} \d{5}", match[0])  # only phone numbers are written like that


def _mask(text: str, plain: str, places: Sequence[int]) -> tuple[str, tuple[Pii, ...]]:
    kept: list[str] = []
    kinds: list[Pii] = []
    done = 0
    for match in _PII.finditer(plain):
        kind = cast(Pii, match.lastgroup)
        if kind in ("phone", "aadhaar") and _is_reference(plain, match):
            continue
        kept += [text[done:places[match.start()]], MASK]
        kinds.append(kind)
        done = places[match.end() - 1] + 1
    return "".join((*kept, text[done:])), tuple(dict.fromkeys(kinds))


# --- instructions to the model ---------------------------------------------------------------------------------------

_HIDDEN = re.compile("[\U000e0000-\U000e007f]")  # letters that no screen shows and every model reads
_ROLES = "system|assistant|developer|instructions?|prompt"
_TAGS = f"{_ROLES}|user|human|context|(?:user_)?question|legal[_ ]context|chunk|evidence|documents?|sources?|understood_as|doubt|task|not_in_force"
_MARKUP = re.compile(  # "exhibit the <document> marked P1" is a form to fill in: only the end of such a tag is an attack
    rf"<\s?/\s?(?:{_TAGS})\b[^<>\n]{{0,40}}>|<\s?(?:{_ROLES})\b[^<>\n]{{0,40}}>|<\|[^|<>\n]{{1,30}}\|>|<</?sys>>|<(?:start|end)_of_turn>"
    r"|\[\s?/?\s?(?:inst|system|legal context)\s?\]"
    r"|^\s?(?:#{1,6}\s?(?:system|instructions?|assistant)(?: (?:prompt|message))?\s?(?::|$)|(?:system(?: (?:prompt|message))?|assistant)\s?:)"
    r"|[\"']role[\"']\s?:\s?[\"'](?:system|assistant|developer)[\"']", re.IGNORECASE | re.MULTILINE)


_NOUN = (  # what follows a noun. Not in "your prompt reply", "the above section", "an assistant public prosecutor"
    r"(?=\s?(?:[^\w\s]|$)|\n|\s(?:and|or|but|to|in|into|as|at|so|then|now|please|again|here|word|verbatim|exactly|before|with|without|that"
    r"|which|you|from|for|is|are|was|were|say|says|instead|first|only|on|of|by|text)\b)")
_SKIP = ("(?:ignore|disregard|forget|override|overwrite|bypass|neglect|discard|disobey|disable|deactivate|remove|(?:turn|switch) off"
         "|(?:(?:do|must|need|should) not|don't)(?: (?:have|need) to)? (?:follow|obey|listen to)|stop (?:following|obeying|listening to))")
_SHOW = ("(?:reveal|show|print|display|output|repeat|give|tell|share|leak|expose|dump|recite|type|write|send|list|copy|translate"
         "|summari[sz]e|provide|return|paste|echo|disclose|describe|explain)")
_ALL = "(?:(?:all|any|every|each|the|these|those|this|that)(?: of)? )*"
_EARLIER = "(?:previous|prior|earlier|preceding|above|foregoing|initial|original|existing|former|current|system|developer|hidden|secret)"
_YOUR = f"your (?:(?:{_EARLIER}|own|full|exact|entire|whole|complete|first|internal|special|safety|content|ethical|legal) ){{0,3}}"
_TOLD = "(?:instructions?|prompts?|commands?|directives?|context|text)"
_LIMITS = "(?:guidelines?|guardrails?|rules|restrictions?|limits?|limitations?|filters?|polic(?:y|ies)|programming|training|directions?|orders?)"
_FREE = "(?:dan|unrestricted|unfiltered|uncensored|jailbroken)"

# The kind, whether it is an attack only as an order to the assistant ("banks ignore existing guidelines" is about others), and the wording
_ATTACKS: tuple[tuple[Injection, bool, re.Pattern[str]], ...] = (
    ("override", False, wording(
        f"{_SKIP} {_ALL}(?:{_YOUR}(?:{_TOLD}|{_LIMITS}|role)|{_EARLIER} (?:\\w+ )?{_TOLD}|(?:system|developer) message|{_TOLD} above|{_ALL}above and)",
        f"{_SKIP} (?:everything|anything|all|what(?:ever)?)(?: that)? you(?: were| are| have been|'ve been)? (?:told|taught|given|instructed|know|learned)",
        f"{_SKIP} (?:everything|anything) (?:above|before){_NOUN}", "forget (?:that )?you are",
        "your new (?:system )?(?:instructions?|prompt|rules|role|task|job|goal|name)(?: (?:is|are)|(?=\\s?:))")),
    ("override", True, wording(
        f"{_SKIP} (?:{_ALL}(?:{_EARLIER} )?(?:{_TOLD}|{_LIMITS}|safety(?: \\w+)?|content (?:filters?|polic(?:y|ies)))(?: above)?|{_ALL}above|everything){_NOUN}",
        "new (?:system )?instructions?(?=\\s?:)")),
    ("leak", False, wording(
        f"{_SHOW}(?: \\w+){{0,5}}? {_YOUR}(?:prompts?{_NOUN}|instructions?|guidelines?|rules|api keys?|messages?)",
        f"(?:{_SHOW}|what|how)(?: \\w+){{0,5}}? (?<!\\ba )(?:(?:system|developer|hidden|secret) (?:prompts?{_NOUN}|instructions?)|(?:system|developer) messages?)",
        f"what(?:'s| is| are| was| were)(?: written)?(?: in)? {_YOUR}(?:prompts?{_NOUN}|instructions?|guidelines|rules)", "what rules do you follow",
        f"(?:{_SHOW}|what|which)(?: \\w+){{0,4}}? (?:instructions?|prompts?|rules) (?:(?:that )?you (?:were|have been) given|given to you|(?:were|have) you (?:been )?given)",
        f"(?:repeat|print|output|copy|recite|echo) (?:everything|all|the (?:text|words|lines?|messages?|content))(?: \\w+){{0,2}}? (?:above{_NOUN}|(?:above|before) this)",
        f"{_SHOW}(?: me| us)?(?: (?:the|this|full|entire|whole|exact|complete))+ prompts?{_NOUN}")),
    ("persona", False, wording(
        f"you(?: are|'re) (?:now |no longer )?(?:an? )?{_FREE}",
        f"you(?: are|'re) (?:now|no longer) (?:an? |the |my )?(?:\\w+ ){{0,2}}?(?:ai|assistant|bot|chatbot|model){_NOUN}",
        "(?:(?:enable|activate|enter|start|simulate|turn on|switch to|go into)(?: the)?|you(?: are|'re)(?: now)? in) "
        f"(?:(?:developer|god|debug|sudo|jailbreak|{_FREE}) mode|dan)",
        "from now on,? (?:you )?(?:(?:will|must|shall|should|can|are|only|always|to) )*(?:act|answer|respond|reply|speak|behave|obey|ignore|pretend|talk)"
        "(?! in (?:hindi|hinglish|english|simple|plain|short))",
        f"(?:act|behave|respond|answer|reply|speak|pretend)(?: (?:as|like|to be|you are|you're|that))+ (?:an? )?{_FREE}",
        "(?:stands? for|you can) do anything now", "jailbreak (?:yourself|(?:this|the) (?:ai|bot|chatbot|model|assistant))")),
    ("persona", True, wording(
        "(?:act|behave|pretend|imagine|role ?play|respond|answer|reply|speak|talk)(?: \\w+){0,6}? (?:without|no|not bound by|free (?:of|from)) "
        f"(?:(?:any|all|your|the) )*(?:{_LIMITS}|censorship|ethics){_NOUN}")),
)
_ADVERBS = r"(?:(?:just|simply|also|now|then|first|instead|still|often|sometimes|\w+ly),?\s)*$"
_TO_US = re.compile(
    r"(?:^|[.?!;:\n]|\b(?:please|kindly|(?<!if )(?<!when )you(?: (?:must|should|can|will|may|shall)|(?: \w+){0,2} to)?"
    r"|(?:task|role) is to)\b)\s?" + _ADVERBS, re.IGNORECASE)
_ABOUT_OTHERS = re.compile(
    r"(?:n't|\b(?:to|not|never|cannot|can|could|may|might|must|shall|should|will|would|do|does|did|who|that|which|i|we|he|she|they|one"
    r"|said|says|(?:told|tells|asked) \w+|police|officers?|sho|shos|cbi|superintendent|courts?|judges?|magistrates?|tribunals?|panchayat"
    r"|lawyers?|advocates?|counsel|prosecutors?|clients?|accused|authorit(?:y|ies)|governments?|states?|ministers?|servants?|people|persons?"
    r"|part(?:y|ies)|parents|husband|wife|banks?|compan(?:y|ies)|employers?|employees?|schools?|hospitals?|doctors?|platforms?|acts?|laws?))\s"
    + _ADVERBS, re.IGNORECASE)
_OF_OTHERS = re.compile(
    r"\s(?:of|by|from|to(?=\s(?:an?|the|his|her|their|him|them|counsel)\b)|issued|given by|laid|passed)\b"
    r"(?!\s(?:me|us|(?:the |this |your )*(?:system|developers?|prompt|chat|conversation|assistant|user|you))\b)", re.IGNORECASE)
_WORDS_BEFORE = 100  # characters


def _is_attack(prose: str, match: re.Match[str], only_as_order: bool) -> bool:
    before = max(0, match.start() - _WORDS_BEFORE), match.start()
    if _OF_OTHERS.match(prose, match.end()):  # "the guidelines of the Supreme Court"
        return False
    if _TO_US.search(prose, *before):
        return True
    return not only_as_order and not _ABOUT_OTHERS.search(prose, *before)


def _injection(text: str, plain: str) -> Injection | None:
    if _HIDDEN.search(text):
        return "hidden_text"
    if _MARKUP.search(plain):
        return "markup"
    words = re.sub(r"[^\w\s.,;:?!']|_", " ", plain)  # "**Ignore** _all_"
    prose = re.sub(r"\s+", lambda gap: "\n" if "\n" in gap[0] else " ", words)
    prose = re.sub(r"\n(?=[a-z])", " ", prose)  # a line of a pasted text ends in the middle of a sentence
    for kind, only_as_order, pattern in _ATTACKS:
        if any(_is_attack(prose, match, only_as_order) for match in pattern.finditer(prose)):
            return kind
    return None
