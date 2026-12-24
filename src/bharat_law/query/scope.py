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

# Not those that are common names here or words of English: Jordan, Chad, Georgia, Victoria
_COUNTRY = (
    r"(?:afghanistan|albania|algeria|angola|argentina|armenia|australia|austria|azerbaijan|bahamas|bahrain|bangladesh|barbados|belarus|belgium|bhutan|bolivia|botswana|brazil|(?:great\s+)?britain|brunei"
    r"|bulgaria|cambodia|cameroon|canada|chile|china|colombia|congo|costa\s+rica|croatia|cuba|cyprus|czech(?:ia|\s+republic)|denmark|egypt|england|estonia|ethiopia|europe(?:an\s+union)?|fiji|finland"
    r"|france|germany|ghana|greece|hong\s+kong|hungary|iceland|indonesia|iran|iraq|ireland|israel|italy|jamaica|japan|kazakhstan|kenya|(?:north|south)\s+korea|kuwait|laos|latvia|lebanon|libya"
    r"|lithuania|luxembourg|malaysia|maldives|malta|mauritius|mexico|mongolia|morocco|mozambique|myanmar|namibia|nepal|netherlands|new\s+zealand|nigeria|norway|oman|pakistan|palestine|panama|peru"
    r"|philippines|poland|portugal|qatar|romania|russia|rwanda|saudi(?:\s+arabia)?|scotland|senegal|serbia|singapore|slovakia|slovenia|somalia|south\s+africa|spain|sri\s+lanka|sudan|sweden"
    r"|switzerland|syria|taiwan|tanzania|thailand|tunisia|turkey|u\.?\s?k\b\.?|united\s+kingdom|uganda|ukraine|u\.?a\.?e\b\.?|united\s+arab\s+emirates|dubai|abu\s+dhabi|uruguay|uzbekistan"
    r"|venezuela|vietnam|wales|yemen|zambia|zimbabwe|(?-i:U\.?\s?S\b\.?)|u\.?\s?s\.?\s?a\b\.?|united\s+states(?:\s+of\s+america)?|america"
    r"|alabama|alaska|arizona|california|colorado|connecticut|florida|hawaii|illinois|louisiana|massachusetts|michigan|minnesota|nevada|new\s+(?:jersey|york)|ohio|oregon|pennsylvania|texas|utah"
    r"|virginia|wisconsin|london)")
_OF_A_COUNTRY = (r"(?:pakistani|bangladeshi|nepal(?:i|ese)|sri\s+lankan|chinese|japanese|korean|singaporean|malaysian|indonesian|thai|british|(?<!in\s)english|scottish|scots|irish|american|canadian"
                 r"|australian|new\s+zealand|saudi|iranian|israeli|turkish|russian|ukrainian|german|austrian|french|belgian|spanish|portuguese|italian|greek|dutch|swiss|swedish|norwegian|danish"
                 r"|polish|hungarian|european|(?:south\s+)?african|nigerian|kenyan|egyptian|brazilian|mexican)")
_KIND = r"(?:(?:criminal|penal|federal|civil|common|family|divorce|labou?r|drug|gun|evidence|murder|rape|theft|state|case|anti-?\w{3,12})\s+){0,2}"
_LAW = r"(?:laws?(?!\s+(?:degrees?|colleges?|schools?|firms?|students?|universit\w+|graduates?))|(?:penal|criminal)\s+code|code\s+of\s+criminal\s+procedure|constitution|statutes?|legislation|legal\s+system)"
_CRIME = (r"(?:murders?|manslaughter|homicides?|killing|rape|theft|stealing|thieves|robbery|burglary|kidnapping|abduction|assault|battery|cheating|fraud|forgery|bribery|corruption|perjury|arson|stalking"
          r"|harassment|defamation|blasphemy|sedition|treason|terrorism|espionage|piracy|adultery|bigamy|incest|abortion|euthanasia|suicide|prostitution|gambling|betting|dowry|divorce|surrogacy"
          r"|drugs?|weed|marijuana|cannabis|ganja|alcohol|guns?|weapons?|drunk\s+driving|hit[- ]and[- ]run|self[- ]defen[cs]e|(?:gay|same-sex|child)\s+marriages?|minors?|juveniles?|children"
          r"|first|second|life|death|capital|imprisonment|sentence|penalty|punishment|crimes?|offen[cs]es?)")
_LINK = r"(?:for|of|on|about|against|to|and|or|a|an|the|is|are|as)"
# Between the word for the law and the place stand only such words: "punishment for joining ISIS in Iraq" is a question for our own law
_THEIR_LAW = re.compile(
    rf"\b(?:{_COUNTRY}|{_OF_A_COUNTRY})(?:['\u2019]s)?\s+{_KIND}(?:{_LAW}|(?:supreme|high|federal)\s+court)\b"
    rf"|\b{_KIND}{_LAW}\s+{_COUNTRY}\W*$", re.IGNORECASE)
_THERE = re.compile(
    rf"\b(?:punish\w*|penalt(?:y|ies)|sentenced?|legal(?!\s+notice)|illegal|bail|jail|prison|allowed|banned|manslaughter|{_LAW})(?:\s+(?:{_LINK}|{_CRIME}))*\s+(?:in|of)\s+(?:the\s+)?{_COUNTRY}(?!\w)"
    rf"|\b(?:is|are|was)\s[^?.;]{{1,60}}?\b(?:crimes?|offen[cs]es?)\s+in\s+(?:the\s+)?{_COUNTRY}(?!\w)"
    rf"|^\W*in\s+(?:the\s+)?{_COUNTRY}\s*,?\s+(?:what|which|how|is|are|can|does|do)\b"
    rf"|\b(?:does|do|did)\s+(?:the\s+)?{_COUNTRY}\s+(?:have|allow|permit|punish|ban)\b"
    rf"|(?:^|\b(?:and|so)\s+)(?:can|may)\s+(?:you|one|people)\s+(?:[\w-]+\s+){{1,5}}in\s+(?:the\s+)?{_COUNTRY}\W*$|\bwhat\s+happens\s+to\s+(?:[\w-]+\s+){{1,3}}in\s+(?:the\s+)?{_COUNTRY}\W*$",
    re.IGNORECASE)
_KNOWN_FOREIGN = re.compile(r"\bppc\b|\bstgb\b|\b\d+\s+u\.?\s?s\.?\s?c\b|\b(?:first|second)[- ]degree\s+murder\b|\bfelony\s+murder\b|\btheft\s+act,?\s+19\d\d\b|\bhomicide\s+act\b"
                            r"|\bpolice\s+and\s+criminal\s+evidence\s+act\b|\bqisas\b", re.IGNORECASE)
_THEIR_ACT = re.compile(rf"\b{_OF_A_COUNTRY}\s+(?:\w+\s+){{1,5}}?act(?=,?\s+(?:1[6-9]|20)\d\d\b)", re.IGNORECASE)
# The place is part of the facts, and the question may be what our own law says about them
_FACTS = re.compile(r"\b(?:here|498-?\s?a|delhi|mumbai|kolkata|chennai|bengaluru|bangalore|hyderabad|pune|ahmedabad|lucknow|india\w*|extradit\w*|treat(?:y|ies)|abroad|foreign\w*|passports?|visas?|smuggl\w*|import\w*|export\w*|decrees?|nri|extra-?territorial\w*|outside"
                    r"|(?:committed|done|happened|occurred|killed|arrested|living|lives|working|works)\s+in)\b", re.IGNORECASE)

_STATE = (r"(?:maharashtra|gujarat|karnataka|kerala|tamil\s+nadu|telangana|andhra(?:\s+pradesh)?|uttar\s+pradesh|(?-i:U\.?\s?P\b\.?)|madhya\s+pradesh|(?-i:M\.?\s?P\b\.?)|himachal(?:\s+pradesh)?"
          r"|arunachal(?:\s+pradesh)?|bihar|jharkhand|(?:west\s+)?bengal|odisha|orissa|assam|rajasthan|haryana|punjab|uttarakhand|chhattisgarh|goa|manipur|meghalaya|mizoram|nagaland"
          r"|sikkim|tripura|bombay|mumbai|madras|calcutta|mysore)")
_STATE_ACT = re.compile(rf"\b{_STATE}\s+(?P<name>(?:[\w&(),'-]+\s+){{1,12}}?)(?:act|rules|ordinance|regulations?|adhiniyam|bill)\b", re.IGNORECASE)
_NO_NAME = re.compile(r"\b(?:the|under|is|are|was|for|v|vs|versus|in|on|courts?|cases?|what|does|a|an|by|with|which|who|how|appl\w+|section|fir|police\s+(?:arrest\w*|officers?)|reorgani[sz]ation)\b",
                      re.IGNORECASE)
# Central Acts that people name after a place: "Goa casino Public Gambling Act". Those of our own list are read by ``act_names``
_CENTRAL = re.compile(r"\b(?:special\s+marriage|hindu\s+(?:marriage|succession|adoptions?\s+and\s+maintenance)|child\s+marriage(?:\s+restraint)?|essential\s+commodities|(?:protection\s+of\s+)?human\s+rights"
                      r"|public\s+gambling|foreigners|citizenship|forest\s+(?:rights|conservation)|indian\s+forest|special\s+powers|explosives|representation\s+of\s+the\s+people|passports?"
                      r"|wild\s*life(?:\s+\(?protection\)?)?|environment(?:\s+\(?protection\)?)?|contempt\s+of\s+courts|companies|income[- ]tax|customs|prisons?|police|right\s+to\s+information|rti|consumer\s+protection"
                      r"|registration\s+of\s+births\s+and\s+deaths|transfer\s+of\s+property|land\s+acquisition|national\s+security|nia|national\s+investigation\s+agency|epidemic\s+diseases|disaster\s+management"
                      r"|cruelty\s+to\s+animals|drugs\s+and\s+cosmetics|food\s+safety(?:\s+and\s+standards)?|copyright|cinematograph|telegraph|railways?|limitation|specific\s+relief|contract"
                      r"|medical\s+termination\s+of\s+pregnancy|mtp|human\s+organs(?:\s+and\s+tissues)?|bonded\s+labou?r(?:\s+system)?(?:\s+\(?abolition\)?)?|child\s+labou?r|air\s+pollution|(?:control\s+of\s+)?pollution\)?"
                      r"|rera|real\s+estate|pc-?pndt|pndt|manual\s+scavengers?|maternity\s+benefit|minimum\s+wages|motor\s+vehicles)\s+$", re.IGNORECASE)
_KNOWN_STATE_ACT = re.compile(
    r"\b(?:mcoca|kcoca|upcoca|gujctoc|gujcoca|mpda|kaapa|mpid|(?:goondas?|gangsters?)\s+act|abkari\s+act|delhi\s+excise\s+act|ranbir\s+penal\s+code|state\s+amendments?"
    r"|(?:jammu\s+(?:and|&)\s+kashmir|j\s?&\s?k)\s+(?:public\s+safety\s+act|psa)|uttarakhand\s+(?:uniform\s+civil\s+code|ucc))\b", re.IGNORECASE)
_STATE_SUBJECT = r"(?:liquor|prohibition|excise|(?:anti[- ]?)?conversion|(?:cow|cattle)\s+slaughter|beef|(?:anti[- ]?)?superstition|black\s+magic|rent(?:\s+control)?|tenancy)(?:\s+ban)?\s+laws?"
_STATE_LAW = re.compile(rf"\b{_STATE}(?:['\u2019]s)?\s+{_STATE_SUBJECT}\b|\b{_STATE_SUBJECT}\s+(?:in|of)\s+{_STATE}(?!\w)", re.IGNORECASE)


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
    ours = {end for _, end, _ in act_names(text)}  # "Kerala Arms Act cases": the Arms Act
    if known := _KNOWN_FOREIGN.search(text):
        return OtherLaw("foreign", _without(text, known))
    if (known := _THEIR_ACT.search(text)) and known.end() not in ours:
        return OtherLaw("foreign", _without(text, known))
    if known := _KNOWN_STATE_ACT.search(text) or _STATE_LAW.search(text):
        return OtherLaw("state", _without(text, known))
    for act in _STATE_ACT.finditer(text):
        if not _NO_NAME.search(act["name"]) and act.end() not in ours and not _is_central(act):
            return OtherLaw("state", _without(text, act))
    return None


def _is_central(act: re.Match[str]) -> bool:
    """ "Goa casino Public Gambling Act". "Kerala Police Act" and "Bombay Prisons Act" are of the State: nothing stands between."""
    if act[0].lower().startswith("assam rifles"):
        return True
    named = _CENTRAL.search(act["name"])
    return named is not None and (named.start() > 0 or re.match(r"(?:police|prisons?|forest|land|registration|contract|limitation|environment|public\s+gambling|(?:indian\s+)?forest)\b", named[0], re.IGNORECASE) is None)


def _without(text: str, match: re.Match[str]) -> str:
    return f"{text[:match.start()]} {text[match.end():]}"
