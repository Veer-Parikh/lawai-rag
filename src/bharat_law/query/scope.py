"""Does a question ask about the law of another country, or about an Act of one State? Neither is covered (rule R8).

Without this check the search finds the nearest Indian section, and "punishment for murder in Texas" gets an answer with good sources that is wrong. A place
alone says nothing: "murder of an Indian in Dubai" is a question for our own law. So only a law that is named by its place counts, or a question whether
something is a crime *there*.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from bharat_law.query.citations import act_names

_COUNTRY = (
    r"(?:pakistan|bangladesh|nepal|bhutan|sri\s+lanka|maldives|myanmar|afghanistan|china|hong\s+kong|taiwan|japan|(?:south|north)\s+korea|singapore|malaysia|thailand|indonesia"
    r"|philippines|vietnam|u\.?\s?k\b\.?|united\s+kingdom|(?:great\s+)?britain|england|scotland|wales|ireland|(?-i:U\.?\s?S\b\.?)|u\.?\s?s\.?\s?a\b\.?|united\s+states(?:\s+of\s+america)?"
    r"|america|canada|mexico|brazil|argentina|australia|new\s+zealand|dubai|abu\s+dhabi|u\.?a\.?e\b\.?|united\s+arab\s+emirates|saudi(?:\s+arabia)?|qatar|kuwait|oman|bahrain|iran|iraq"
    r"|israel|turkey|egypt|russia|ukraine|germany|france|spain|italy|netherlands|switzerland|sweden|norway|denmark|europe(?:an\s+union)?|south\s+africa|nigeria|kenya"
    r"|texas|california|florida|new\s+york|london)")
_OF_A_COUNTRY = (r"(?:pakistani|bangladeshi|nepal(?:i|ese)|sri\s+lankan|chinese|japanese|korean|singaporean|malaysian|british|(?<!in\s)english|scottish|irish|american|canadian|australian"
                 r"|saudi|israeli|turkish|russian|german|french|spanish|italian|dutch|swiss|swedish|european|south\s+african)")
_KIND = r"(?:(?:criminal|penal|federal|civil|common|family|divorce|labou?r|drug|gun|evidence|murder|rape|theft|state|case|anti-?\w{3,12})\s+){0,2}"
_THEIR_LAW = re.compile(
    rf"\b(?:{_COUNTRY}|{_OF_A_COUNTRY})(?:['\u2019]s)?\s+{_KIND}(?:laws?|(?:penal|criminal)\s+code|code\s+of\s+criminal\s+procedure|constitution|statutes?|legislation|legal\s+system|(?:supreme|high|federal)\s+court)\b",
    re.IGNORECASE)
_THERE = re.compile(
    r"\b(?:punish\w*|penalt(?:y|ies)|sentenced?|legal(?!\s+notice)|illegal|laws?|crimes?|offen[cs]es?|bail|allowed|jail|prison|(?:criminal|penal)\s+code|constitution)\b"
    rf"(?:\s+[\w'-]+){{0,6}}?\s+(?:in|of)\s+(?:the\s+)?{_COUNTRY}(?!\w)", re.IGNORECASE)
# The place is part of the facts, and the question may be what our own law says about them
_FACTS = re.compile(r"\b(?:india\w*|extradit\w*|treat(?:y|ies)|abroad|foreign\w*|passports?|visas?|smuggl\w*|import\w*|export\w*|decrees?|nri|extra-?territorial\w*|outside"
                    r"|(?:committed|done|happened|occurred|killed|arrested|living|lives|working|works)\s+in)\b", re.IGNORECASE)

_STATE = (r"(?:maharashtra|gujarat|karnataka|kerala|tamil\s+nadu|telangana|andhra(?:\s+pradesh)?|uttar\s+pradesh|(?-i:U\.?\s?P\b\.?)|madhya\s+pradesh|(?-i:M\.?\s?P\b\.?)|himachal(?:\s+pradesh)?"
          r"|arunachal(?:\s+pradesh)?|bihar|jharkhand|(?:west\s+)?bengal|odisha|orissa|assam|rajasthan|haryana|punjab|uttarakhand|chhattisgarh|goa|manipur|meghalaya|mizoram|nagaland"
          r"|sikkim|tripura|bombay|madras|calcutta|mysore)")
_STATE_ACT = re.compile(rf"\b{_STATE}\s+(?P<name>(?:[\w&(),'-]+\s+){{1,12}}?)(?:act|rules|ordinance|regulations?|adhiniyam)\b", re.IGNORECASE)
_NO_NAME = re.compile(r"\b(?:the|under|is|are|was|for|v|vs|versus|in|on|courts?|cases?|what|does|a|an|by|with|which|who|how|appl\w+|section|police\s+(?:arrest\w*|officers?)|reorgani[sz]ation)\b",
                      re.IGNORECASE)
_KNOWN_STATE_ACT = re.compile(r"\b(?:mcoca|kcoca|upcoca|gujctoc|gujcoca|mpda|(?:goondas?|gangsters?)\s+act)\b", re.IGNORECASE)


@dataclass(frozen=True)
class OtherLaw:
    kind: Literal["foreign", "state"]
    rest: str = field(repr=False)  # the question without the words that name that law: does it name ours as well?


def other_law(text: str) -> OtherLaw | None:
    """``text`` is the cleaned question."""
    if theirs := _THEIR_LAW.search(text):
        return OtherLaw("foreign", _without(text, theirs))
    if (there := _THERE.search(text)) and not _FACTS.search(text):
        return OtherLaw("foreign", _without(text, there))
    if known := _KNOWN_STATE_ACT.search(text):
        return OtherLaw("state", _without(text, known))
    ours = {end for _, end, _ in act_names(text)}  # "Kerala Arms Act cases": the Arms Act
    for act in _STATE_ACT.finditer(text):
        if not _NO_NAME.search(act["name"]) and act.end() not in ours:
            return OtherLaw("state", _without(text, act))
    return None


def _without(text: str, match: re.Match[str]) -> str:
    return f"{text[:match.start()]} {text[match.end():]}"
