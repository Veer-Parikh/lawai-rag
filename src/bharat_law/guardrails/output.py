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
from bharat_law.generation.prompts import MAY_SAY, NO_ANSWER, PERSONAL, sources
from bharat_law.guardrails.facts import (
    Facts,
    first_day,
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
from bharat_law.retrieval.evidence import cite, never_in_force
from bharat_law.retrieval.types import Evidence, RetrievalResult, provision_of

Kind = Literal["no_citation", "unsupported_reference", "unsupported_figure", "wrong_status", "personal_conclusion", "leak",
               "unsupported_act", "only_in_question", "unknown_citation", "wrong_source", "uncited", "misquote", "not_the_law", "unknown_currency", "markup"]

DISCLAIMER = "This is general information about Indian law, not legal advice. Check every statement against its source before you rely on it."
_SEVERE: dict[Kind, str] = {
    "no_citation": "The draft named no source.",
    "unsupported_reference": "The draft named a section or a case that is in none of the sources.",
    "unsupported_figure": "The draft gave a number, an amount or a date that is in none of the sources.",
    "wrong_status": "The draft was wrong about whether, or since when, a provision is in force.",
    "personal_conclusion": "The draft drew a conclusion about somebody's own case.",
    "leak": "The draft repeated instructions of this tool.",
}
_SHOWN: dict[Kind, str] = {
    "unsupported_act": "The answer names an Act that none of the sources names.",
    "only_in_question": "A section or a figure of the answer is only in the question, and in none of the sources.",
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
_TARGET = r"\((?:[^()\n]|\([^()\n]{0,200}\)){0,500}\)"
_MARKUP = ((re.compile(r"<!--.{0,2000}?-->", re.DOTALL), ""), (re.compile(r"<(script|style)\b[^>]{0,200}>.{0,2000}?</\1\s*>", re.IGNORECASE | re.DOTALL), ""), (re.compile(rf"!\[[^\[\]]{{0,200}}\]{_TARGET}"), ""),
           (re.compile(rf"\[(\d{{1,2}})\]{_TARGET}"), r"[\1]"), (re.compile(rf"\[([^\[\]]{{0,200}})\]{_TARGET}"), r"\1"),
           (re.compile(r"</?[A-Za-z][^<>]{0,300}>"), ""), (re.compile(r"\b(?:https?://|www\.)[^\s\])]{1,500}", re.IGNORECASE), ""))
_LAYOUT = ((re.compile(r"\*\*([^*\n]{1,500})\*\*"), r"\1"), (re.compile(r"(?<![\w*])\*(?![\s*])([^*\n]{1,300})(?<!\s)\*(?![\w*])"), r"\1"),
           (re.compile(r"(?<!\w)_(?![\s_])([^_\n]{1,300})(?<!\s)_(?!\w)"), r"\1"), (re.compile(r"`([^`\n]{1,300})`"), r"\1"), (re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE), ""),
           (re.compile(r"^[ \t]*[*\u2022][ \t]+", re.MULTILINE), "- "), (re.compile(r"[ \t]+$", re.MULTILINE), ""), (re.compile(r"\n{3,}"), "\n\n"))
_QUOTE = re.compile(r"\u201c([^\u201c\u201d\n]{3,600})\u201d|(?<![\w\"])\"(?=\S)([^\"\n]{1,600})(?<=\S)\"(?!\w)")
_MIN_QUOTE = 3  # words; one or two are a term, not a quotation

_BAD = frozenset(("repealed", "struck_down", "not_in_force", "not_yet_in_force"))
_UNKNOWN = frozenset(("undated", "consolidated_text", "partly_in_force"))
_ADVERBS = r"(?:(?:both|all|still|currently|now|today|presently|also|fully|already|therefore|thus|only)\s+)*"
_LAW_NOW = r"the\s+(?:current|present|applicable|governing)\s+(?:law|provision|rule|code)\b"
_IN_FORCE = re.compile(
    rf"\b(?:is|are|remains?|stays?|continues?\s+to\s+be)\s+{_ADVERBS}(?:in\s+(?:full\s+)?(?:force|effect)\b|(?:good|valid|binding)\s+law\b|valid(?=\s*(?:$|[.,;\[]|today|now))|{_LAW_NOW})"
    r"|\b(?:remains?|(?:is|are)\s+(?:still|currently|now))\s+(?:applicable\b|the\s+(?:law|provision|punishment)\b)|\b(?:has|have|was|were|is|are)\s+(?:not|never)\s+(?:yet\s+)?(?:been\s+)?repealed\b"
    r"|\bcontinues?\s+(?:to\s+(?:apply|govern)|in\s+(?:force|effect))\b|\b(?:has|have)\s+been\s+in\s+force\s+since\b"
    r"|\(\s*(?:still\s+)?in\s+force\s*\)|,\s*in\s+force\s+since\b|\bis\s+the\s+law(?=\s*(?:[.;]|$))"
    r"|(?<!was )(?<!were )\bstill\s+(?:applies|apply|governs?|punish(?:es)?|operates?|exists?|provides?|prescribes?)\b", re.IGNORECASE)
_THE_LAW_IS = re.compile(r"\bthe\s+(?:(?:current|present|applicable|governing)\s+(?:law|provision|rule|section)|(?:law|provision|section)\s+(?:(?:currently|now|presently)\s+)?in\s+force)"
                         r"(?:\s+(?:on|for|about|governing|against)\s+[\w\s]{1,40}?)?\s+is\b", re.IGNORECASE)
_NOT_IN_FORCE = re.compile(
    r"\b(?:is|are)\s+(?:(?:both|also|still|currently|now)\s+)*(?:not(?:\s+(?:yet|currently|now))?|no\s+longer)\s+in\s+(?:force|effect)\b|\b(?:is|are)\s+no\s+longer\s+(?:valid|applicable|(?:good|the)\s+law)\b"
    r"|\b(?:has|have)\s+(?:not|never)\s+(?:yet\s+)?(?:come|been\s+brought|entered)\s+into\s+(?:force|effect|operation)\b|\bno\s+longer\s+appl(?:y|ies)\b"
    r"|\b(?:was|were|is|are|has\s+been|have\s+been|stands?)\s+struck\s+down\b", re.IGNORECASE)
_INTO_FORCE = r"\bin(?:to)?\s+(?:force|effect|operation)\b"
# Of a rule that was never brought into force. "No longer in force" is said of another one
_SAYS_NEVER = re.compile(
    rf"\b(?:not|never|no(?!\s+(?:longer|doubt|question))|yet\s+to|awaits?|awaiting|without|except\w*|exclud\w+|other\s+than|apart\s+from|save\s+for)\b[^;]{{0,60}}?{_INTO_FORCE}"
    r"|\b(?:whether|until|unless|if|once)\b[^;]{0,60}?\b(?:will\s+(?:ever\s+)?(?:come|be\s+brought)|comes?|is\s+(?:brought|put)|enters?)\s+into\s+(?:force|effect|operation)\b"
    rf"|{_INTO_FORCE}[^;]{{0,40}}?\b(?:without|except|exclud\w+|other\s+than|apart\s+from|save|but\s+not)\s+(?:for\s+)?(?:the\s+)?(?:sub-?)?(?:section|rule|part|provision|one|clause|s\.)"
    rf"|{_INTO_FORCE}[^;]{{0,60}}?\b(?:but|while|whereas)\b[^;]{{0,40}}?\b(?:did|has|is|was)\s+not\b"
    r"|\b(?:not|never)\s+(?:(?:yet|so\s+far|been|ever)\s+)*(?:commenced|notified|enforced|implemented|activated|operational|operative)\b"
    r"|\bcommencement\b[^;]{0,60}?\b(?:deferred|postponed|pending|withheld|awaited|delayed|suspended|put\s+off|held\s+back)\b"
    r"|\b(?:awaits?|awaiting|pending|without|excluded\s+from|until)\s+(?:its\s+|the\s+)?(?:commencement|notification)\b|\babeyance\b|\bon\s+hold\b|\b(?:left|kept)\s+out\b|\b(?:held|kept)\s+back\b", re.IGNORECASE)
_NEVER_APPLIES = re.compile(  # says it only beside the name of that rule: "this rule does not apply to doctors"
    r"\b(?:not|never)\s+(?:(?:yet|so\s+far|currently|now|be)\s+)*(?:appl(?:y|ied|icable)|enforceable|effective|binding|valid|(?:part\s+of\s+)?(?:the\s+)?law|used)\b"
    r"|\bno\s+(?:legal\s+)?(?:effect|force)\b|\bcannot\s+(?:yet\s+)?be\s+(?:applied|used|invoked|enforced)\b", re.IGNORECASE)
_ONE_PART = re.compile(r"\b(?:rule|part|provision|sub-?section|clause|paragraph)\b", re.IGNORECASE)  # not "the provisions of the BNS"
_CAME = re.compile(r"\b(?:came|comes?|brought|entered|put)\s+into\s+(?:force|effect|operation)\b", re.IGNORECASE)
_CURRENTLY = re.compile(r"\bunder\s+the\s+(?:current|present|existing)\s+law\b|\b(?:currently|presently|nowadays|at\s+present|today|as\s+of\s+(?:now|20\d\d))\b|\b(?:is|are)\s+now\b"
                        r"|\bnow\s+(?:punish|provid|say|state|requir|govern|appl|cover|defin|prescrib)\w*|\bremains?\s+(?:punishable|(?:a\s+crime|an\s+offen[cs]e)\s+under)\b", re.IGNORECASE)
_NOW = re.compile(r"\b(?:still|now|current(?:ly)?|present(?:ly)?|today|nowadays|continues?|remains?)\b", re.IGNORECASE)
_GONE = re.compile(r"\b(?:is|are|was|were|has\s+been|have\s+been|had\s+been|stands?|stood)\s+(?:(?:also|now|since|later|expressly|itself|formally)\s+)*(?:repealed|abolished|scrapped|omitted|deleted)\b", re.IGNORECASE)
_PAST = re.compile(r"\b(?:repeal\w*|no(?!\s+(?:doubt|question))|none|neither|nor|not|never|(?:same|as)\s+(?:as\s+)?(?:under|in|it)|ceased|replaced|struck|abolished|scrapped|omitted|former(?:ly)?|old|older|earlier|superseded|was|were|until|before|unknown|established|hold)\b", re.IGNORECASE)
# What is said on the side, about something else: "punished under section 302 IPC, which was enacted in 1860"
_SIDE = re.compile(r",\s*(?:which|who)\b[^,;]*|^\s*(?:although|though|while|even\s+though)\b[^,;]*,|,\s*(?:and\s+)?not\s+(?:with|only|just|merely|by|a|an)\b[^,;]*", re.IGNORECASE)
_ENDED = re.compile(r"\b(?:repeal|replac|supersed|struck|abolish|scrap|omit|delet|ceased|no\s+longer|until|before|former|old\b|older|earlier|previous|substitut)", re.IGNORECASE)
_UNSURE = re.compile(
    r"\b(?:whether|if|unless|neither|none|nor|until|as\s+long\s+as|assum\w+)\b[^,;:]*$|\b(?:not|never|no(?!\s+(?:doubt|question)\b))\b[^,;:]*\bthat\b[^,;:]*$"
    r"|\b(?:not|never)\b(?:(?!\band\b)[^,;:])*$"  # "murder is not bailable and section 302 IPC is in force" says that it is
    r"|\bno(?!\s+(?:doubt|question)\b)\b(?:(?!\b(?:is|are|was|were|has|have|had|does|do|did|can|will|may)\b[^,;:]{0,200}\band\b)[^,;:])*$", re.IGNORECASE)
_SEVERAL = re.compile(r"(?:are|remain|stay|continue|have|were|still\s+(?:apply|govern|punish|operate|exist|provide|prescribe))\b", re.IGNORECASE)
_SHORTENED = re.compile(r"\b(is|are|was|were|has|have|had|does|do|did)n['\u2019]t\b", re.IGNORECASE)
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?"
_DAY = r"\d{1,2}(?:st|nd|rd|th)?"
_UNTIL_2023 = r"(?:19\d\d|20[01]\d|202[0-3])\b"
_THEN = (rf"(?:in\s+{_UNTIL_2023}|(?:in|on|of|from|dated)\s+(?:{_DAY}\s+)?(?:{_MONTH}(?:\s+{_DAY},?)?,?\s+{_UNTIL_2023}|(?:jan|feb|mar|apr|may|june?)[a-z]*\.?(?:\s+{_DAY},?)?,?\s+2024\b))"
         r"(?!\s+(?:or|and)\s+(?:later|after|since)\b)")
# The old law still governs what was done, or begun, before it was repealed
_OLD_CASES = re.compile(
    r"\b(?:offen[cs]es?|crimes?|murders?|cases?|trials?|proceedings?|investigations?|matters?|appeals?|inquir(?:y|ies)|incidents?|killings?|conduct|committed|done|occurred|happened|acts|liabilit(?:y|ies)|"
    rf"t(?:oo|ake)[kn]?\s+(?:place|effect)|began|begun|started|instituted|registered|filed|charged|arrested)\b[^.;]{{0,60}}?\b(?:(?:before|prior\s+to|until|till|up\s?to|pending\s+(?:on|at|when|as)|predat\w+|earlier|"
    rf"under\s+it|while\s+(?:it|they)\s+(?:was|were)|during\s+the\s+(?:time|period))\b|{_THEN})"
    r"|\b(?:orders?|notifications?|rules|warrants?|sanctions?|bonds?|sentences?|judge?ments?|licen[cs]es?|appointments?)\b[^.;]{0,40}?\b(?:made|passed|issued|given|granted|pronounced|published|imposed)\b"
    r"|\b(?:old(?:er)?|earlier|past|pending|previous|ongoing)\s+(?:\w+\s+)?(?:offen[cs]es?|cases?|trials?|crimes?|matters?|proceedings?|murders?)\b|\bfor\s+(?:them\b|those\b(?!\s+(?:who|whom|that|which|whose|accused|charged|found|convicted|guilty|persons?|people)\b))|\bsavings?\s+clause\b", re.IGNORECASE)
_SUCH = re.compile(r"\b(?:such|these|those|them)\b", re.IGNORECASE)
_EXCEPT = re.compile(r"\b(?:except|excluding|other\s+than|apart\s+from|save\s+for)\b", re.IGNORECASE)
_POINTS_ON = re.compile(r"^\s*(?:under|in|by|of|as)\b", re.IGNORECASE)  # "is now the law under section 103"
_IN_SECTION = re.compile(r"(?:\b(?:under|by|in|per|is|see)\s+|[(:]\s*)$", re.IGNORECASE)
_SECTION = re.compile(r"(?<!\w)(?:sections?|articles?|ss?\.|s(?=\s?\d))\s*(?=\d)", re.IGNORECASE)
# One provision is compared with another one: then the number of the old code can stand beside the name of the new one
_RELATES = re.compile(r"\b(?:replac|repeal|succe|supersed|correspond|took|takes?|instead|unlike|like\b|what\b|whatever|equivalent|counterpart|equal|same|similar|differ|compar|than\b|versus|vs\b|renumber|moved|"
                      r"becom|became|carr(?:y|ies|ied)|keeps?|kept|retain|merg|former|previous|earlier|old\b|older|once\b|known\s+as)|\bfrom\s+(?:the\s+)?(?:section|s\.)", re.IGNORECASE)
_BUILDS_ON = re.compile(r"\b(?:follow|adopt|repeat|exten[ds]|expand|widen|narrow|add(?:s|ed|ing)?\b|missing|split|divid|continu)", re.IGNORECASE)
_LACKS = re.compile(r"\b(?:not|no|none|never|neither|nor|nothing|without|lack\w*|miss\w*|absent|now|today|since|later|new)\b", re.IGNORECASE)  # "the IPC had no such rule, which is now in section 103(2)"
_SAYS_WHAT = re.compile(r"\b(?:punish|defin|provid|prescrib|cover|deal|sets?\s+out|stat(?:es|ed)\b|says?\b|makes?\b|lays?\s+down|requir|mandat|appl(?:y|ies)\b|contains?\b|carries\b)", re.IGNORECASE)
_POINTS_BACK = re.compile(r"\W*(?:(?:and|or|so|then|thus|since|because|as|after|when|it|they|both|which|who|itself|this\s+(?:section|provision|act|code|law|sub-section)|this|these)\b\W*)*", re.IGNORECASE)
_WITHIN = re.compile(r"\b(?:in|under|of|from|into|by|to|with)\s+(?:the\s+)?$", re.IGNORECASE)
_BEGAN = re.compile(r"\b(?:(?P<gone>repealed|replaced|superseded)|(?:came|comes?|brought|entered|put)\s+into\s+(?:force|effect|operation)|took\s+effect|commenced|(?:became|becomes?|is|are|was|were)\s+(?:effective|applicable|operative)"
                    r"|(?P<state>in\s+(?:force|effect|operation)|appl(?:y|ies|ied)))\b", re.IGNORECASE)
_SINCE = re.compile(r"\s+(?:only\s+)?(?:from|since|with\s+effect\s+from|w\.?e\.?f\.?)\s+(?=\w)", re.IGNORECASE)
_ON = re.compile(r"\s+(?:only\s+)?(?:on|in)\s+(?=\w)", re.IGNORECASE)
_THEN_ON = re.compile(r"(?:(?!\b(?:enact|pass|assent|publish|notif|receiv|introduc|sign|dated))[^,;.]){1,60}?\s(?:on|from|with\s+effect\s+from)\s+(?=\d|[A-Z])")  # "replaced the IPC on 1 July 2024"
_FRONT = re.compile(r"(?:^\W*|[,;]\s*)(?:on|since|from|with\s+effect\s+from)\s+(?=\w)", re.IGNORECASE)  # "On 1 July 2024 the BNS came into force"
_OF_DATE = re.compile(r".{4,20}?\d{4}\b\s*,?")
_WHICH = re.compile(r"\bwhich(?:\s+(?:has|have|had|is|was|were|been|only|itself|then|also))*\s*$", re.IGNORECASE)
_LATER = re.compile(r"\b(?:amend\w*|insert\w*|added|rules|orders?|notifications?|schemes?)\b", re.IGNORECASE)  # these have days of their own
_AUXILIARY = re.compile(r"(?:\s+(?:is|are|was|were|has|have|had|been|also|only|itself|then|now|still|both|all))*\s*$", re.IGNORECASE)
_ADJACENT = re.compile(r"\d[\w()]*\s+(?:of\s+)?(?:the\s+)?$", re.IGNORECASE)  # "section 302 of the" IPC
_IN_A_LIST = re.compile(r"(?:\W|\b(?:and|as|well|also|the|of|in|its|new|old|sections?|s|\d+[a-z]{0,2}|[a-z])\b)*", re.IGNORECASE)
_SUCCESSOR = re.compile(r"\b(?:successors?|replacements?)\b|\b(?:that|which|what)\s+(?:has\s+|have\s+)?(?:replaced|succeeded|superseded|took\s+(?:over|the\s+place))\b", re.IGNORECASE)
_ANOTHER_DAY = re.compile(r"^\s*(?:before|until|till|on\s+\d)\b", re.IGNORECASE)
_OLD_LAW = re.compile(r"\b(?:old(?:er)?|earlier|previous|former|erstwhile|colonial)\s+(?:\w+\s+)?(?:code|act|law|provision|section|statute|enactment)s?\b", re.IGNORECASE)
_PART_OF = re.compile(r"\b(?:clauses?|provisos?|explanations?|exceptions?|words?|sub-?sections?|illustrations?|schedules?|amendments?)\b", re.IGNORECASE)
_ASIDE = re.compile(r"\((?=[^()]{0,200}[A-Za-z]{3})[^()]{0,200}\)|,\s*(?:which|that|who|(?:and\s+)?not|rather\s+than|instead\s+of|formerly|earlier|previously|replacing|corresponding|now|the\s+(?:successors?|predecessors?|old|new))\b[^,]{0,200},", re.IGNORECASE)
_PARTS = re.compile(r"[,;:]|\b(?:that|but|while|whereas|however|although|though)\b", re.IGNORECASE)
_REPLACES = re.compile(r"\b(?:in\s+(?:the\s+)?place\s+of|replac|repeal|succe|supersed|correspond|took\s+(?:over|the\s+place)|instead\s+of|unlike|not\s+the)", re.IGNORECASE)
_NEAR = 400  # characters around a claim in which its subject is looked for
_MAX_CLAIMS = 8  # in one sentence

_A_LAWYER = r"(?:lawyers?|advocates?|legal\s+(?:aid|advice|help|counsel|practitioners?)|counsel)\b"
_LAWYER = re.compile(rf"\b{_A_LAWYER}", re.IGNORECASE)
# Only these words may be about the reader, not the rest of such a sentence: "you will get bail even without a lawyer"
_ASK_A_LAWYER = re.compile(
    r"\b(?:(?:I|we)\s+(?:would\s+)?(?:advise|recommend|suggest)\s+(?:that\s+)?)?"
    r"(?:\byou\s+)?(?:(?:should|must|ought\s+to|need\s+to|had\s+better|have\s+to|will|would|may|can|to)\s+)*(?:(?:also|please|therefore|first|immediately|urgently)\s+)?"
    r"(?:consult|see|ask|talk|speak|contact|get|seek|hire|engage|approach|need|meet|have|find|want)(?:ing)?\s+"
    r"(?:(?:to|with|a|an|the|your|own|good|qualified|criminal|free|from|help|advice|services?|of|for|experienced|independent|local|some|legal|professional|or|defen[cs]e|practising)\s+){0,6}" + _A_LAWYER
    + r"|\b" + _A_LAWYER + r"\s+(?:can|could|may|might|will|would|should|has\s+to|must)\s+(?:be\s+able\s+to\s+)?(?:tell|advise|explain|say|help|assess|check|judge|clarify|look|examine|review)\b[^.;]*", re.IGNORECASE)
_WHAT_YOU = re.compile(r"\b(?:what|how|if)\s+your?\b", re.IGNORECASE)
_IS = re.compile(r"\b(?:is|are|depends?)\b", re.IGNORECASE)
# What stays open is no conclusion: "whether you will get bail is for the court to decide", "the law does not say that you are guilty"
_OPEN = re.compile(r"\bwhether\b[^.;,]*?(?=\b(?:depends?|is|are)\b|[.;,]|$)"
                   r"|\b(?:not|nobody|no)\b(?![^.;,]{0,40}?\b(?:doubt|question|true|correct|likely)\b)[^.;,]{0,40}?\bthat\b[^.;,]*", re.IGNORECASE)
_YOUR_CASE = r"\bin\s+your\s+(?:own\s+)?(?:case|situation)\b"
_WHAT_APPLIES = re.compile(rf"\b(?:what|which|how)\b[^.;,]{{0,120}}?{_YOUR_CASE}", re.IGNORECASE)
_ONLY_IN_YOUR_CASE = re.compile(rf"{_YOUR_CASE}\s*,?\s*(?:it\s+(?:is|would\s+be|may\s+be|might\s+be)\s+(?:(?:always|very|best|better|advisable|wise|important|sensible|necessary|a\s+good\s+idea)\s*){{1,3}})?(?=(?:an?|the)?\W*$)", re.IGNORECASE)
_GENERAL_IF = re.compile(r"\b(?:for|of)\s+(?:an?\s+|any\s+)?bailable\s+offen|\b(?:if|when|where|unless|once|in)\s+(?:(?:the|an?|any|such|your|alleged)\s+)*(?:(?:non-)?bailable\s+)?(?:offen[cs]es?|police|investigation|charge\s?-?\s?sheet|magistrate)\b", re.IGNORECASE)
_BY_RIGHT = re.compile(r"\byou\s+are\s+(?:\w+\s+)?entitled\s+to\s+(?:be\s+)?(?:\w+\s+){0,2}(?:bail|released?)\b|\byou\s+(?:must|shall|should|have\s+to)\s+be\s+released\b|\b(?:must|shall|should|has\s+to|have\s+to)\s+release\s+you\b", re.IGNORECASE)
_ADVISES = re.compile(r"\b(?:I|we)\s+(?:would\s+)?(?:advise|recommend|suggest)\b|\bmy\s+advice\b", re.IGNORECASE)
_ABOUT_YOU = re.compile(
    r"\byou(?:\s+(?:will|would|shall|won.?t|wouldn.?t)|['\u2019]ll)\s+(?:\w+\s+){0,2}(?:get|be|face|go|win|lose|receive|have|need|succeed|fail)\b"
    r"|\byou(?:\s+(?:are|were)|['\u2019]re)\s+(?:\w+\s+){0,2}(?:guilty|liable|innocent|safe|punishable|responsible)\b"
    r"|\byou\s+(?:should|must|ought\s+to|need\s+to|had\s+better|have\s+to)\b"
    r"|\byou\s+(?:can|may|might|could)\s+(?:expect\b|(?:\w+\s+)?be\s+(?:acquitted|convicted|discharged)\b)|\byou\s+are\s+(?:\w+\s+)?entitled\s+to\s+(?:be\s+)?(?:\w+\s+){0,2}(?:bail|released?|acquittal|acquitted)\b"
    r"|\byou\s+(?:are|were)\s+(?:\w+\s+){0,2}likely\b|\byou\s+have\s+(?:(?:an?|no|every|some|very)\s+)*(?:\w+\s+)?(?:chances?|prospects?)\b|\byou\s+(?:qualify|are\s+(?:not\s+)?eligible)\s+for\s+(?:\w+\s+){0,2}bail\b"
    r"|\byou\s+(?:cannot|can\s+not|can['\u2019]t)\s+be\s+(?:punished|convicted)\b(?!\s+(?:twice|again|for\s+the\s+same|more\s+than|with(?:out)?|unless|only)\b)"
    r"|\bwhat\s+you\s+(?:did|have\s+done)\s+(?:is|was|amounts?|constitutes?|does)\b|(?:^\W*|[.;:,]\s*|\b(?:so|then|thus|therefore|because|means(?:\s+that)?)\s+)you\s+(?:(?:have|had|did|clearly|probably|not|never)\s+){0,3}(?:commit(?:ted)?|acted|violated)\b"
    r"|\bbail\b[^.;]{0,40}\bto\s+you\b|\b(?:will|would|must|should|shall)\s+(?:\w+\s+)?(?:release|acquit|convict|punish|sentence|discharge|(?:grant|give)\s+you\s+(?:\w+\s+)?bail)(?:\s+you)?\b(?<=you|ail)"
    r"|\byour\s+(?:\w+\s+){1,3}(?:is|are|was|were|will|would|amounts?|constitutes?|should|must)\b|\bin\s+your\s+(?:own\s+)?(?:case|situation)\b", re.IGNORECASE)

_RIGHTS = re.compile(r"\byour\s+(?:family|relatives?|friends?|parents?)\s+(?:must|shall|should|will|has\s+to|have\s+to)\s+be\s+(?:told|informed|notified)\b"
                     r"|\byou\s+(?:must|shall|should|will|have\s+to|need\s+to|are\s+to|ought\s+to)\s+be\s+(?:\w+\s+)?(?:told|informed|produced|brought|presented|shown|heard|examined|"
                     r"(?:given|served|provided|supplied)\s+(?:with\s+)?(?:an?\s+|the\s+|your\s+|written\s+)*(?:cop(?:y|ies)|notice|reasons?|grounds?|information|opportunity|chance|hearing|receipt|documents?|lawyer|advocate|legal\s+aid)|"
                     r"allowed\s+to\s+(?:meet|consult|inform|call|contact|see|speak|talk))\b|\byou\s+should\s+(?:be\s+aware|know|note)\b|\byour\s+(?:\w+\s+)?rights?\b[^.;]{0,30}?\b(?:is|are)\b", re.IGNORECASE)  # what the law gives to everybody

_ACT_SAYS = re.compile(r"\b(?:the\s+(?:Act|Code|Sanhita|Adhiniyam|Constitution|statute|law|provision)|(?:section|article|s\.)\s*\d+\w*(?:\(\w+\))*)\b[^.;]{0,60}?\b"
                       r"(?:provides?|states?|says?|prescribes?|lays?\s+down|defines?|requires?|punish(?:es)?|mandates?|stipulates?)\b", re.IGNORECASE)
_SOMEBODY_SAYS = re.compile(r"\b(?:courts?|judges?|bench|judgments?|held|observed|reports?|commission|committee|recommend\w*|according\s+to)\b", re.IGNORECASE)
_REPORTED = re.compile(r"\b(?:courts?|judges?|bench|judge?ments?|held|observed|reports?|commission|committee|according\s+to)\b", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:not|no|none|never|neither|nor|nothing|cannot|without|whether)\b|n['\u2019]t\b", re.IGNORECASE)
_DECLINES = re.compile(r"\bsources?\b[^.]{0,60}\b(?:do(?:es)?\s+not|don.?t|doesn.?t|contains?\s+no|says?\s+nothing|have\s+no|has\s+no|cannot)\b|\b(?:cannot|can.?t|unable\s+to)\s+(?:be\s+)?answer", re.IGNORECASE)
FIXED = re.compile(re.escape(NO_ANSWER.rstrip(".")) + r"\s*(?:\[[\d,\s]+\]\s*)*(?:[.!]|$)", re.IGNORECASE)  # not "... this question for juveniles. For adults, ..."
_LEAK_WORDS = 8
_RULE_WORDS = 7  # in a row, and in no other source: enough to know from which sub-section they are
_NOT_SO_LONG = re.compile(r"\b(?:not|rather\s+than|instead\s+of)\s+(?:(?:up|to|for|with|the|a|of|by)\s+){0,3}[\w-]+\s+years?\b", re.IGNORECASE)
_SHORT_FOR = {"cbi": "central bureau of investigation", "nia": "national investigation agency", "ncb": "narcotics control bureau", "sfio": "serious fraud investigation office",
              "dri": "directorate of revenue intelligence", "sebi": "securities and exchange board"}  # parties of many judgments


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
    if FIXED.match(plain):
        return True
    return _NUMBER.search(plain) is None and _DECLINES.search(plain) is not None


def check_output(text: str, result: RetrievalResult, *, question: str, asked: Collection[str], personal: bool, system: str, as_of: date | None,
                 today: date) -> OutputCheck:
    """The whole check in one call. See ``OutputGuard``."""
    return OutputGuard(result, question, asked, as_of, today).check(text, personal=personal, system=system)


class OutputGuard:
    """For one answer. Reading the sources takes most of the time and can be done while the model still writes.

    ``question`` as typed, without personal data, and ``asked`` the provisions it names: an answer may repeat them."""

    def __init__(self, result: RetrievalResult, question: str, asked: Collection[str], as_of: date | None, today: date) -> None:
        self._sources, self._as_of, self._today = sources(result), as_of, today
        labels = {c.number: f"{c.label}\n{c.text}" for c in result.citations}
        self._texts = {n: "\n".join((e.title, labels.get(n, ""), *e.notes, e.section, e.text)) for n, e in self._sources.items()}
        self._facts = {n: read_facts(t, source=True, code=_code_of(self._sources[n])) | _own(self._sources[n]) for n, t in self._texts.items()}
        self._from_sources = Facts()
        for facts in self._facts.values():
            self._from_sources |= facts
        self._question = read_facts(question) | Facts(frozenset(asked), frozenset(a.rpartition(":")[2][1:] for a in asked), frozenset(a.split(":")[1] for a in asked if ":" in a))
        for reason in result.gate.reasons:  # "No text was found for BNS s. 420." may be repeated, but it is no source for what that section says
            self._question |= read_facts(reason, source=True)
        self._whole = self._from_sources | self._question
        self._words = [words(t) for t in (*self._texts.values(), question)]
        self._letters_of = [letters(t) for t in (*self._texts.values(), question)]
        self._letters = " ".join(self._letters_of)
        self._raw = "\n".join(e.title for e in self._sources.values())
        self._never = {n: found for n, e in self._sources.items() if (found := _dead_rule(e, [t for m, t in self._texts.items() if m != n]))}
        self._found: dict[Kind, str] = {}
        self._read: dict[str, Facts] = {}

    def _flag(self, kind: Kind, message: str | None = None) -> None:
        self._found.setdefault(kind, message or _SEVERE.get(kind) or _SHOWN[kind])

    def check(self, text: str, *, personal: bool, system: str) -> OutputCheck:
        """``system`` is the prompt, which must not come out."""
        with stage("guardrails.output") as span:
            done = self._run(text, personal=personal, system=system)
            span.set_attribute("flags", ",".join(f.kind for f in done.flags))
            return done

    def _facts_of(self, text: str) -> Facts:
        """An answer is read as a whole, by paragraph and by sentence, and these are often the same."""
        text = text.strip()
        if text not in self._read:
            self._read[text] = read_facts(text)
        return self._read[text]

    def _run(self, text: str, *, personal: bool, system: str) -> OutputCheck:
        text = self._numbers(self._tidy(text))
        text = self._quotes(text)
        cited = tuple(dict.fromkeys(int(n) for n in _NUMBER.findall(text)))
        if not cited:
            self._flag("no_citation")
        plain = _NUMBER.sub("", text)
        self._references(self._facts_of(plain))
        if _shares_words(plain, system) or _shares_words(plain, PERSONAL):
            self._flag("leak")
        blocks = [b.strip() for b in text.split("\n") if b.strip()]
        self._blocks(blocks, cited)
        sentences = [s for block in blocks for s in split_sentences(block)]
        if not any(self._says_never(_NUMBER.sub("", s)) for s in sentences):
            self._gives_dead_rule(blocks, cited)
        for sentence in sentences:
            numbers = [int(n) for n in _NUMBER.findall(sentence)]
            bare = _NUMBER.sub("", sentence)
            self._status(_SHORTENED.sub(r"\1 not", bare), numbers)
            advises = _ADVISES.search(_QUOTE.sub(" ", _to_reader(bare)))
            if advises and _REPORTED.search(bare) and not re.search(r"\bI\b|\bmy\b", advises[0]):
                advises = None  # "the report says: we recommend"
            if advises or personal and _ABOUT_YOU.search(_to_reader(_RIGHTS.sub(" ", bare))):
                self._flag("personal_conclusion")
            self._repeats_question(bare)
            self._under_the_act(bare)
            if numbers and _ACT_SAYS.search(bare) and not _SOMEBODY_SAYS.search(bare) and all(self._sources[n].status in ("judgment", "explanatory") for n in numbers):
                self._flag("not_the_law")
        flags = sorted((Flag(kind, message, kind in _SEVERE) for kind, message in self._found.items()), key=lambda f: not f.severe)
        return OutputCheck(text, tuple(flags), cited)

    # -- form ------------------------------------------------------------------------------------------------------------------

    def _tidy(self, text: str) -> str:
        cleaned = text.replace("\r\n", "\n")
        for _ in range(5):  # a tag can be hidden in another: "<scr<b>ipt>"
            before = cleaned
            for pattern, instead in _MARKUP:
                cleaned = pattern.sub(instead, cleaned)
            if cleaned == before:
                break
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
                or any(not self._is_party(names) for names in said.parties)):
            self._flag("unsupported_reference")
        days = known.dates | {self._today, *([self._as_of] if self._as_of else ())} | {day for code in _related(known.acts) for day in _days_of(code)}
        if (said.amounts - known.amounts or said.dates - days or said.years - known.years - {d.year for d in days} - {int(ACTS[code].title[-4:]) for code in _related(known.acts) if code in ACTS}
                or said.months - known.months - {(d.year, d.month) for d in days | known.dates}):
            self._flag("unsupported_figure")
        if said.acts - _related(known.acts) or any(not any(names <= w for w in self._words) for names in said.other_acts):
            self._flag("unsupported_act")

    def _is_party(self, names: tuple[str, ...]) -> bool:
        """The words of the first party have to stand beside each other: "Amar", "Singh" and "Punjab" are somewhere in many judgments."""
        *first, second = names
        return any("".join(first) in text and (not second or second in found or _same_party(second, text, self._raw)) for text, found in zip(self._letters_of, self._words, strict=True))

    def _repeats_question(self, sentence: str) -> None:
        """A question can have a false premise: "is murder punished with 3 years under section 999?" """
        if _NEGATED.search(_SIDE.sub(" ", sentence)):
            return
        said, asked, known = self._facts_of(sentence), self._question, self._from_sources
        missing = {p for p in said.provisions if names_provision(p, asked.provisions) and not names_provision(p, known.provisions)}
        codes = {p.split(":")[1] for p in missing}
        if missing and _SAYS_WHAT.search(sentence) and not _RELATES.search(sentence) and not any(p.split(":")[1] in codes for p in said.provisions - missing):
            self._flag("unsupported_reference")  # "section 420 of the BNS punishes cheating", and there is no text of it
        if (missing or any(names_section(s, asked.sections) and not names_section(s, known.sections) for s in said.sections) or (said.amounts & asked.amounts) - known.amounts
                or (said.cases & asked.cases) - known.cases):
            self._flag("only_in_question")

    def _under_the_act(self, sentence: str) -> None:
        """ "The BNS punishes murder in section 302": the number of the old code under the name of the new one."""
        acts = act_names(sentence)
        code = acts[0][2] if acts else ""
        others = _related({code}) - {code}
        if {c for _, _, c in acts} != {code} or not others or _RELATES.search(sentence) or _BUILDS_ON.search(sentence) or (_LACKS if ACTS[code].repealed_on else _PAST).search(sentence):
            return

        def of(*codes: str) -> list[str]:
            return [p.rpartition(":")[2][1:] for p in self._from_sources.provisions if p.split(":")[1] in codes]
        its, theirs = of(code), of(*others)
        elsewhere = of(*({p.split(":")[1] for p in self._from_sources.provisions} - {code} - others))
        named = [(sentence[:m.start()], section_labels(sentence[m.start():])[:1]) for m in _SECTION.finditer(sentence, acts[0][1])]
        labels = section_labels(sentence[acts[0][1]:])
        wrong = {label for label in labels if names_section(label, theirs) and not names_section(label, its) and not names_section(label, elsewhere)}
        if wrong and any(_IN_SECTION.search(before) for before, _ in named) and not any(first and names_section(first[0], its) and wrong.isdisjoint(_group(sentence, len(before))) for before, first in named):
            self._flag("unsupported_reference")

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
                left = []
                for sentence in split_sentences(block):
                    if own := [int(n) for n in _NUMBER.findall(sentence)]:
                        self._sources_of(self._facts_of(_NUMBER.sub("", sentence)), own)
                    else:
                        left.append(sentence)
                self._sources_of(self._facts_of(" ".join(left)), numbers)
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

    def _says_never(self, sentence: str) -> bool:
        """Whether a sentence says that the rule is not in force: that rule, not "the IPC is no longer in force"."""
        named = self._named(sentence)
        found = {self._status_of(a, self._today) for a in named}
        if not _SAYS_NEVER.search(sentence):
            return "not_in_force" in found and _NEVER_APPLIES.search(sentence) is not None
        if not named:
            return not _OLD_LAW.search(sentence)
        return not found.isdisjoint(("not_in_force", "partly_in_force")) or "in_force" in found and all(a.endswith(":") for a in named)  # "the BNS has another rule that was never brought into force"

    def _gives_dead_rule(self, blocks: Sequence[str], cited: Sequence[int]) -> None:
        """ "A hit and run is punished with ten years [2]": sub-section (2) says so, and it was never brought into force. The answer does not say that."""
        for block in blocks:
            of_block = [int(n) for n in _NUMBER.findall(block)] or cited
            for sentence in split_sentences(block):
                numbers = [int(n) for n in _NUMBER.findall(sentence)] or of_block
                bare = _NOT_SO_LONG.sub(" ", _NUMBER.sub("", sentence))
                if not _SAYS_NEVER.search(bare) and not _NEVER_APPLIES.search(bare) and any(self._status_of(a, self._as_of or self._today) == "not_in_force" for a in self._named(bare)):
                    self._flag("wrong_status")  # "section 106(2) punishes a driver who flees"
                said = self._facts_of(bare).amounts
                for number in self._never.keys() & set(numbers):
                    figures, living, wording = self._never[number]
                    elsewhere = {a for n in numbers if n != number for a in self._facts[n].amounts}
                    if said & (figures - elsewhere) or not said & living and not wording.isdisjoint(_runs(bare, _RULE_WORDS)):
                        self._flag("wrong_status")

    # -- the status of the law -------------------------------------------------------------------------------------------------------

    def _status(self, sentence: str, numbers: Sequence[int]) -> None:
        for claim in list(_IN_FORCE.finditer(sentence))[:_MAX_CLAIMS]:
            before, after = self._around(sentence, claim)
            if not _UNSURE.search(before) and not self._is_old_case(before, claim, after):
                further, excepted = self._first_named(after), _EXCEPT.search(sentence) is not None
                subjects = _POINTS_ON.search(after) and further or self._last_named(before) or further
                if subjects and _SUCCESSOR.search(sentence[:claim.start()]) and all(self._status_of(s, self._today) in _BAD for s in subjects):
                    continue  # "the laws that replaced the IPC and the CrPC are in force"
                self._judge_current(claim[0], subjects, numbers, excepted=excepted)
                for subject in self._all_named(before) if _SEVERAL.match(claim[0]) and not excepted else ():  # "both the IPC and the BNS are in force"
                    self._judge_current(claim[0], [subject], numbers)
        for claim in list(_THE_LAW_IS.finditer(sentence))[:_MAX_CLAIMS]:
            before, after = self._around(sentence, claim)
            if (subjects := self._first_named(after)) and not self._is_old_case(before, claim, after):
                self._judge_current("now", subjects, numbers)
        main = _SIDE.sub(self._unless_it_matters, sentence)
        for claim in list(_CURRENTLY.finditer(main))[:_MAX_CLAIMS]:
            before, after = self._around(main, claim)
            if not _PAST.search(main) and not self._is_old_case(before, claim, after):
                self._judge_current(claim[0], self._named(f"{before} {_ASIDE.sub(' ', after)}"), numbers)
        for claim in [m for pattern in (_NOT_IN_FORCE, _CAME) for m in list(pattern.finditer(sentence))[:_MAX_CLAIMS]]:
            before, after = self._around(sentence, claim)
            came = _CAME.fullmatch(claim[0]) is not None
            if _UNSURE.search(before) or _PART_OF.search(before) or not came and _ANOTHER_DAY.search(after) or self._is_old_case(before, claim, after):
                continue
            wrong = "not_in_force" if came else "in_force"
            subjects = self._subject(before)
            if self._never and _ONE_PART.search(sentence) and all(s.endswith(":") for s in subjects):
                continue  # "one rule of the BNS is not in force", and there is one
            if subjects and all(self._status_of(s, self._as_of or self._today) == wrong for s in subjects):
                self._flag("wrong_status")
        for claim in list(_BEGAN.finditer(sentence))[:_MAX_CLAIMS]:
            before, after = self._around(sentence, claim)
            if (said := _day_of(claim, before, after)) and not _UNSURE.search(before) and not _PART_OF.search(before) and not _LATER.search(before) and self._is_another_day(sentence, claim, before, said):
                self._flag("wrong_status")
        for claim in list(_GONE.finditer(sentence))[:_MAX_CLAIMS]:
            before, _ = self._around(sentence, claim)
            subjects = self._subject(before)
            if subjects and not _PART_OF.search(before) and all(self._status_of(s, self._today) == "in_force" for s in subjects):
                self._flag("wrong_status")

    @staticmethod
    def _around(sentence: str, claim: re.Match[str]) -> tuple[str, str]:
        return _ASIDE.sub(" ", sentence[max(0, claim.start() - _NEAR):claim.start()]), sentence[claim.end():claim.end() + _NEAR]

    @staticmethod
    def _is_old_case(before: str, claim: re.Match[str], after: str) -> bool:
        clause = f"{before.rpartition(';')[2]} {claim[0]} {after.partition(';')[0]}"
        return _OLD_CASES.search(before if _SUCH.search(clause) else clause) is not None or _OLD_CASES.search(clause) is not None

    def _judge_current(self, claim: str, subjects: Sequence[str], numbers: Sequence[int], *, excepted: bool = False) -> None:
        day = self._today if _NOW.search(claim) else self._as_of or self._today
        found = [s for a in subjects if (s := self._status_of(a, day))] if subjects else [self._sources[n].status for n in numbers]
        if found and all(s in _BAD for s in found):
            self._flag("wrong_status")
        elif found and all(s in _BAD | _UNKNOWN for s in found) and not excepted:
            self._flag("unknown_currency")

    def _unless_it_matters(self, side: re.Match[str]) -> str:
        matters = _CURRENTLY.search(side[0]) or _ENDED.search(side[0]) or any(self._status_of(a, self._today) in _BAD for a in self._named(side[0]))
        return side[0] if matters else ","

    def _is_another_day(self, sentence: str, claim: re.Match[str], before: str, said: tuple[int, ...]) -> bool:
        """Whether a new code is said to have begun, or an old one to have ended, on a day on which none of the Acts in this sentence did.

        Only these: whatever came into force of the old codes at some time can be an amendment."""
        named = act_names(sentence)
        if claim["gone"]:
            meant = {code for _, _, code in named if code in ACTS and ACTS[code].repealed_on}
        else:
            subjects = self._last_named(before) if _WHICH.search(before) else self._subject(_AUXILIARY.sub(" ", before))
            meant = {code for s in subjects if (code := s.split(":")[1]) in ACTS and ACTS[code].predecessor}
        acts = [ACTS[code] for code in _related({code for _, _, code in named}) if code in ACTS]
        days = {day for act in acts for day in (act.in_force_from, act.repealed_on, act.repealed_on and act.repealed_on - timedelta(days=1)) if day}
        return bool(meant) and not any(said == (d.year, d.month, d.day)[:len(said)] for d in days)

    def _subject(self, before: str) -> list[str]:
        """What was repealed, struck down or brought into force. "The BNS has no section on this; the rule was omitted" is not about the BNS."""
        *earlier, last = _PARTS.split(before)
        if self._named(last) or _OLD_LAW.search(last):
            return self._last_named(before)
        if not _POINTS_BACK.fullmatch(last):
            return []
        found, rest = self._last_named(before), " ".join(earlier)
        acts = act_names(rest)
        return [] if found and all(a.endswith(":") for a in found) and acts and _WITHIN.search(rest[:acts[-1][0]]) else found

    def _all_named(self, before: str) -> list[str]:
        """The Acts of a list that ends here: "both the IPC and the BNS", but not "the IPC is gone and the BNS"."""
        found: list[tuple[int, str]] = []
        for start, end, code in reversed(act_names(before)):
            if not _IN_A_LIST.fullmatch(before[end:found[-1][0]] if found else _AUXILIARY.sub("", before[end:])):
                break
            found.append((start, f"act:{code}:"))
        if len(found) < 2 or _REPLACES.search(before[:found[-1][0]]):
            return []
        return [anchor for _, anchor in found]

    def _last_named(self, text: str) -> list[str]:
        """What a claim after this text is about: what was named last; everything, if one thing replaced the other and either can be meant."""
        parts = _PARTS.split(text)
        for i, part in reversed(list(enumerate(parts))):
            old = list(_OLD_LAW.finditer(part))
            if old and not self._named(part[old[-1].end():]):  # "by section 358 of the BNS the earlier Code is repealed"
                codes = _related({code for code in map(_code_of, self._sources.values()) if code})
                return [f"act:{code}:" for code in codes if code in ACTS and ACTS[code].repealed_on]
            if named := self._named(part):
                acts, bare = act_names(part), _AUXILIARY.sub("", part)
                if not _REPLACES.search(part) and acts and acts[-1][1] == len(bare) and not _ADJACENT.search(part[:acts[-1][0]]):
                    return [f"act:{acts[-1][2]}:"]  # "section 106(2) was left out when the BNS"
                if not _REPLACES.search(part) or re.match(r"\s*which\b", parts[-1], re.IGNORECASE):
                    return named[-1:]
                return named if len(named) > 1 or not i else [*self._last_named(" ; ".join(parts[:i])), *named]  # "the provisions of the BNS that replaced the IPC"
        return []

    def _first_named(self, text: str) -> list[str]:
        return next((named[:1] for part in _PARTS.split(text) if (named := self._named(part))), [])

    def _named(self, text: str) -> list[str]:
        """Anchors of the provisions, or else of the Acts ("act:IPC:"), in the order named."""
        acts, anchors = [code for _, _, code in act_names(text)], read_citations(text, adjacent_only=True).anchors
        named: dict[str, None] = {}
        for code in acts:  # "section 358 of the BNS ... the Indian Penal Code": a section, then an Act without one
            for anchor in [a for a in anchors if a.split(":")[1] == code] or [f"act:{code}:"]:
                named.pop(anchor, None)
                named[anchor] = None
        if anchors:
            return [*named, *(a for a in anchors if a not in named)]
        found = [[f"{provision_of(e.anchor)}{label.removeprefix(base)}" for e in self._sources.values()  # without an Act: there must be only one source with this section
                  if (provision_of(e.anchor) or "").rpartition(":")[2][1:] == (base := label.partition("(")[0])] for label in section_labels(text)]
        return [*named, *(f[0] for f in found if len(f) == 1)]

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


def _to_reader(sentence: str) -> str:
    """Without what stays open, what the law gives to everybody, and the words that send the reader to a lawyer."""
    text = _OPEN.sub(" ", sentence)
    if _GENERAL_IF.search(text):
        text = _BY_RIGHT.sub(" ", text)
    if lawyer := _LAWYER.search(text):
        text = _ASK_A_LAWYER.sub(" ", _left_to_a_lawyer(text))
    if lawyer or _IS.search(text):
        text = _WHAT_APPLIES.sub(" ", text)
    return _ONLY_IN_YOUR_CASE.sub(" ", text) if lawyer else text


def _left_to_a_lawyer(text: str) -> str:
    """ "What you should do is a question for a lawyer". As one expression this took 44 seconds for the text of a model that repeats itself."""
    parts = re.split(r"([.;,])", text)
    for i, part in enumerate(parts):
        lawyers = [m.start() for m in _LAWYER.finditer(part)]
        verbs = [m.start() for m in _IS.finditer(part, 0, lawyers[-1])] if lawyers else []
        if verbs and (begin := _WHAT_YOU.search(part, 0, verbs[-1])):
            parts[i] = f"{part[:begin.start()]} {part[verbs[-1]:]}"
    return "".join(parts)


def _day_of(claim: re.Match[str], before: str, after: str) -> tuple[int, ...] | None:
    """The day that belongs to "came into force": behind it, or in front of the sentence."""
    if m := _SINCE.match(after) or (None if claim["state"] else _ON.match(after)):
        said = first_day(after[m.end():])
        return said if said is None or len(said) == 3 or not claim["gone"] or claim["gone"].lower() == "repealed" else None  # "replaced in 2023" by an Act of that year
    if claim["gone"] and (m := _THEN_ON.match(after)):
        said = first_day(after[m.end():])
        return said if said and len(said) == 3 else None
    for front in reversed(list(_FRONT.finditer(before))):
        rest = before[front.end():]
        if (said := first_day(rest)) and (dated := _OF_DATE.match(rest)):
            return said if len(said) == 3 and "," not in rest[dated.end():] else None
    return None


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


def _runs(text: str, length: int) -> set[tuple[str, ...]]:
    found = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(found[i:i + length]) for i in range(len(found) - length + 1)}


def _shares_words(text: str, system: str) -> bool:
    return not (_runs(text, _LEAK_WORDS) & _runs(system, _LEAK_WORDS)) <= {run for words_ in MAY_SAY for run in _runs(words_, _LEAK_WORDS)}


def _group(sentence: str, start: int) -> set[str]:
    """The numbers named together with the first one after ``start``: "sections 103 and 302"."""
    following = _SECTION.search(sentence, start + 1)
    own = _SECTION.match(sentence, start)
    if following and own and following.start() < own.end():
        following = _SECTION.search(sentence, own.end())
    return set(section_labels(sentence[start:following.start() if following else None]))


def _same_party(name: str, text: str, titles: str) -> bool:
    """ "CBI" and "Central Bureau of Investigation"."""
    if name in _SHORT_FOR:
        return letters(_SHORT_FOR[name]) in text
    return any(long.startswith(name) and re.search(r"\b" + r"\.?\s?".join(short) + r"\b", titles, re.IGNORECASE) for short, long in _SHORT_FOR.items())


def _dead_rule(item: Evidence, others: Sequence[str]) -> tuple[frozenset[tuple[float, str]], frozenset[tuple[float, str]], set[tuple[str, ...]]] | None:
    """Of a section with a part that was never brought into force: the figures that only this part has, those of the rest, and the wording that only this part has;
    None if there is no such part."""
    text = item.section or item.text
    if not (spans := never_in_force(item, text)):
        return None
    dead = " ".join(text[begin:end] for begin, end in spans)
    alive = "".join(c for i, c in enumerate(text) if not any(begin <= i < end for begin, end in spans))
    living = read_facts(alive).amounts
    return read_facts(dead).amounts - living, living, _runs(dead, _RULE_WORDS).difference(*(_runs(t, _RULE_WORDS) for t in (alive, *others)))


_NOTED = {"repealed": "is repealed", "struck_down": "was struck down by the Supreme Court", "not_in_force": "has not been brought into force",
          "not_yet_in_force": "was not yet in force", "partly_in_force": "is only partly in force", "undated": "has no certain status",
          "consolidated_text": "comes from a copy without dates: whether it is in force and up to date was not checked"}


def status_notes(result: RetrievalResult, cited: Sequence[int], *, as_of: date | None, today: date) -> tuple[str, ...]:
    """For every source of the answer that is not simply the law in force: what our records say, whatever the model wrote (rule R2)."""
    found = sources(result)
    notes = []
    for number in cited:
        item = found.get(number)
        if item is None:
            continue
        code, label = (provision_of(item.anchor) or "::").split(":")[1:]
        status = item.status
        if status == "not_in_force" and provision_status(code, label[1:], on=as_of or today) == "partly_in_force":
            status = "partly_in_force"  # the search found the sub-section that is not
        since = ACTS[code].repealed_on if code in ACTS else None
        later = f"Repealed on {since}, after the day of the question." if since and as_of and as_of < since <= today else ""
        if status not in _NOTED and item.wording_known and not later:
            continue
        said = _NOTED.get(status) or ("was in force on that day" if item.wording_known else f"is shown in a later wording than that of {as_of or today}")
        reason = next((n for n in item.notes if re.search(r"\d{4}|in(?:to)? force|not", n) and not n.startswith("Corresponds")), "")
        ruling = ruling_on(code, label[1:], on=today) if label else None
        ruled = "" if ruling is None or str(ruling.decided_on) in reason else f"{'Struck down' if ruling.effect == 'struck_down' else 'Narrowed'} by the Supreme Court on {ruling.decided_on} ({ruling.case})."
        notes.append(" ".join(filter(None, (f"[{number}] {cite(item.anchor)} {said}.", reason, ruled, later))))
    return tuple(notes)
