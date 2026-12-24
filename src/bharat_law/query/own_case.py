"""Is a question about somebody's own case? Then the answer is general information only, and says "ask a lawyer".

Used twice: by the input guardrail, whose verdict goes to the writer of the answer, and by the planner, for which it is an intent.
"""
from __future__ import annotations

import re


def wording(*patterns: str) -> re.Pattern[str]:
    """A space in a pattern stands for a space or a line break."""
    return re.compile(r"\b(?:" + "|".join(patterns).replace(" ", r"\s") + r")\b", re.IGNORECASE)


_REQUEST = re.compile(  # "tell me", said to the assistant. "The police did not tell me" is a fact
    r"((?:^|[^\w\s]\s?|\n|\b(?:please|pls|plz|kindly|sir|you|you to|also|now|and|then|just|anyone|someone)\s))"
    r"(?:(?:tell|give|show|remind|let|teach|send|get|find|brief|correct|provide|suggest|update|inform|refer|make|explain|explain to)\s(?:me|us)"
    r"|(?:help|guide)\s(?:me|us)\s(?:to\s)?(?:understand|find|learn|know|prepare|revise|compare|remember|with|through|on))\b", re.IGNORECASE)
_STUDY = "(?:know|understand|learn|read|see|ask|study|compare|discuss|find out|prepare for|write (?:an?|the|about|on))"
_WORK = "(?:questions?|doubts?|quer(?:y|ies)|exams?|assignment|moot|presentation)"
_IN_GENERAL = wording(  # these say nothing about a case, and are taken out first
    "(?:explain|summari[sz]e|describe|list|compare|define|translate|simplify)(?: (?!(?:my|our)\\b)\\w+){0,12} (?:for|to) (?:me|us)",
    f"(?:i|we)(?: would|'d)? (?:want|wanted|need|needed|wish|like|have|am trying|are trying|am unable|am not able) to {_STUDY}",
    "(?:i|we) (?:want|need|would like)(?: (?:an?|the|some|all|only|more|full|bare|short|detailed))* "
    "(?:text|notes?|information|details|explanation|summary|list|examples?|definition|sections?|judgments?)",
    f"(?:i|we) (?:have|had)(?: \\w+){{0,3}}? {_WORK}",
    "(?:i|we)(?: have|'ve| was| were| am)?(?: been)? (?:heard|read|seen|think|believe|know|guess|suppose|assume|understand|studied|searched|learnt|learned"
    "|noticed|told that|mean|meant)",
    "(?:i am|i'm|am i|we are|i have been|i've been) (?:right|correct|wrong|(?:not )?sure|confused|curious|interested|reading|studying|learning|writing"
    "|researching|wondering|asking|pursuing|new to|working on|(?:preparing|appearing) for|doing (?:\\w+ )?(?:llb|llm|law|research)"
    "|looking for (?!(?:an? )?(?:\\w+ )?(?:lawyer|advocate)))",
    "(?:i am|i'm) (?:an? (?:\\w+ ){0,4}?|\\w+ )?(?:student|aspirant|graduate|lawyer|advocate|judge|teacher|professor|journalist|researcher|officer)"
    "(?! (?:(?:and|who|but) (?!want|need|would)|\\w+ed\\b|caught))",
    f"my (?:lords?|lordships?|learned|understanding|knowledge|opinion|view|research|thesis|dissertation|article|paper|project(?! manager)|notes|syllabus|textbook|rights|{_WORK})",
    "my (?:teacher|professor|lecturer|friend|senior|book) (?:says?|said|thinks?|claims?|told (?:me|us)|asked (?:me|us) (?:to|about|why|what|whether))",
    "our (?:(?:own|new|indian) )?(?:constitution|country|nation|democracy|laws?|legal system|courts?|judiciary|parliament|government|police(?! station)"
    "|criminal (?:laws?|justice|codes?)|penal|justice|supreme|fundamental|rights)",
    "(?:can|could|do|may|must|shall|should) (?:i|we) (?:cite|read|refer|quote|look|study|know|understand|learn|remember|find|search|mention)",
    "which (?:\\w+ ){1,2}(?:should|can|do|must) (?:i|we) (?:use|apply|rely)",
    "me too", "(?:protect|affect|teach)(?:s|es)? us",
    "(?:schedule|part|chapter|class|list|entry|annexure|appendix|volume|form|title|book|war|table|group|category|section|clause) i(?! (?:was|am|had|got|\\w+ed)\\b)")

_ANYONE = "".join(f"(?<!\\b{word} )" for word in ("can", "could", "may", "might", "do", "did", "would", "if", "when", "whether", "suppose"))
_PERSONAL = wording(
    "(?:my|our|me|(?-i:us|[Ii]m)|myself|ourselves|of mine|ours|i'(?:m|ve|d|ll)|we'(?:re|ve|d|ll)|ive|iam)",
    f"{_ANYONE}(?:i|we) (?!(?:can|could|may|might)\\b(?!'t| not)|(?:ii|iii|of|and|or|is|the|to|in|under|as)\\b)\\w+",  # "if I kill somebody" is anyone
    "what (?:can|do) (?:i|we)",
    "do (?:i|we) (?:need|have to|have (?:an?|any) (?:\\w+ )?(?:case|chance|claim|defen[cs]e|remedy|options?))",
    "(?:options?|remed(?:y|ies)|chances?|choice) do (?:i|we) have",
    "(?:can|could|may|how (?:do|can|should)) (?:i|we)(?: \\w+){0,6} this",
    "(?:chances?|odds|likelihood) (?:of|for)(?: \\w+){0,2} (?:bail|acquittal|conviction|winning|success|release|jail)",
    # without "I" and "my"
    "(?:please|pls|plz|kindly|sir|need|want)(?: \\w+){0,2}? (?:advi[cs]e|guidance|guide|help(?! (?:to|with|in|understand|find)\\b))",
    "suggest (?:what|how|whether|an? (?:\\w+ ){0,2}?(?:lawyer|advocate))", "what to do(?! (?:if|when|with|in)\\b)", "what (?:next|now)(?=\\s?(?:[^\\w\\s]|$))",
    "get (?:him|her|them|it) (?:out|back|released)",
    "mer[ai]|mujhe|mujhko|maine|ham(?:ara|are|ari|ne|en|ko)|hum(?:ne|en|ko|e)|mere (?:bhai|pati|pita|papa|bete|dost|ghar|sath|saath|khilaf|upar|naam|father|husband)")
_MY_IN_HINDI = re.compile("\u092e\u0947\u0930[\u093e\u0940\u0947]|\u092e\u0941\u091d|\u092e\u0948\u0902|\u0939\u092e\u093e\u0930|\u0939\u092e\u0947\u0902|\u0939\u092e\u0928\u0947")
_TELEGRAM = re.compile(  # "wife filed a false case", "got a notice", "need a lawyer"
    r"(?:^|[.?!:,;\n]\s?)(?:(?:sir|hi|hello|and|but|now)\s)*(?:"
    r"(?:wife|husband|brother|sister|son|daughter|father|mother|uncle|aunt|cousin|friend|client|landlord|tenant|neighbou?r|boss|employer|builder|parents|in-?\s?laws)"
    r"(?:\sin\slaw)?\s(?:has(?!\sto\b)|had|have(?!\sto\b)|was|were|(?:is|are)\s(?:\w+ing|being)|left|took|beat|died|got|not|(?!accused)\w+ed)"
    r"|(?:got|received|recd|lost|bought|paid)\s(?:an?|the|some|from|\d+)|(?:caught|arrested|booked|detained|cheated|scammed)\s(?:by|for|with|on|in|under|last|yesterday|today)"
    r"|need\s(?:an?\s)?(?:\w+\s){0,2}?(?:lawyer|advocate))\b", re.IGNORECASE)
_NUMBER = r"(?:[a-z]-)?\d+\s?(?:(?:/|\bof\b)\s?(?:(?:19|20)\d\d|\d\d)(?!\d)|-\s?(?:19|20)\d\d(?!\d)|,?\s?(?:dated|dt|registered|p\.?\s?s|police)\b)"
_REAL_CASE = re.compile(  # the name of a relative, or a number with its year or police station: "FIR No. 123" alone names no case
    r"\b[sdr]/o\b|\bw/o\.?\s?(?-i:[A-Z][a-z])|\b(?:son|daughter|wife|widow)\sof\s(?-i:[A-Z][a-z])"
    rf"|\bf\.?\s?i\.?\s?r\b\.?(?:\sbearing)?\W{{0,3}}(?:(?:nos?|numbers?)\b)?\W{{0,3}}{_NUMBER}"
    rf"|\b(?:crime|cr|c\.?\s?[cr]|s\.?\s?t|n\.?\s?c\.?\s?r|case|complaint|sessions\strial)\b\.?\W{{0,3}}(?:nos?|numbers?)\b\W{{0,3}}{_NUMBER}", re.IGNORECASE)
# A certain man or woman, unless somebody was named before: "if a minor kills, will he be tried as an adult"
_HE = re.compile(
    r"(?:^|[.?!:\n]\s?)(?:he|she|they|his|her)\b|\bwhat\s(?:can|should)\s(?:he|she|they)\sdo\b|\b(?:will|can|could|should|is|has)\s(?:he|she|they)\b", re.IGNORECASE)
_SOMEONE = wording(
    "(?:some|any|every)(?:one|body)|who(?:ever)?|people|persons?|m[ae]n|wom[ae]n|boys?|girls?|child(?:ren)?|minors?|juveniles?|husband|wife|father|mother|son"
    "|daughter|accused|victims?|witness(?:es)?|complainant|suspect|offenders?|convicts?|prisoners?|police|officers?|servant|judge|courts?|lawyer|doctor"
    "|driver|employe[er]s?|tenant|landlord|thief|killer|citizens?|foreigners?|student|couple|part(?:y|ies)|(?-i:[BXYZ])")


def about_own_case(plain: str) -> bool:
    """Whether somebody asks for advice or tells the facts of a real case. ``plain``: with ordinary digits, hyphens and apostrophes, and single spaces."""
    words = _IN_GENERAL.sub(" ", _REQUEST.sub(r"\1 ", plain))
    if any(sign.search(words) for sign in (_PERSONAL, _MY_IN_HINDI, _TELEGRAM)) or _REAL_CASE.search(plain):
        return True
    he = _HE.search(words)
    return he is not None and not _SOMEONE.search(words, 0, he.start())
