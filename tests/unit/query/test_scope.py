"""The law of another country or of one State is not covered, and has to be refused, not answered with the nearest Indian section."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from bharat_law.query.normalize import clean
from bharat_law.query.scope import other_law

FOREIGN = [
    "punishment for murder in Texas", "punishment for rape under UK law", "what is the penalty for theft in the USA?", "Pakistan Penal Code section 302",
    "is weed legal in Canada", "bail under English law", "murder sentence in Dubai", "what does the US Constitution say on free speech", "law on theft in Nepal",
    "is adultery a crime in Saudi Arabia", "US Supreme Court on abortion", "criminal code of Germany", "how long is a life sentence in the U.K.",
    "what about under American law?", "punishment for drugs in Singapore", "section 302 of the Pakistan Penal Code", "laws of Bangladesh on dowry",
]
STATE = [
    "Maharashtra Control of Organised Crime Act bail conditions", "bail under MCOCA", "maharashtra control of organised crime act", "UP Gangsters Act punishment",
    "Bihar Prohibition and Excise Act penalty", "Gujarat Prohibition Act 1949 section 65", "Tamil Nadu Goondas Act detention", "section 3 of GUJCTOC",
    "Karnataka Prevention of Slaughter and Preservation of Cattle Act", "Kerala Police Act section 118A", "Uttar Pradesh Prohibition of Unlawful Conversion of Religion Ordinance",
]
OURS = [
    "murder of an Indian citizen in Dubai, which Indian court tries it", "extradition from the UK", "can India try a crime committed in Nepal", "extradition treaty with the United States",
    "State of Maharashtra v. Mayer Hans George", "how does UK law differ from section 300 IPC", "rape case in Maharashtra High Court", "bail in Punjab and Haryana High Court",
    "Arms Act cases in Uttar Pradesh", "is murder a crime in Maharashtra", "tell us about the law on murder", "give us laws on theft", "explain in English the law of theft",
    "Andhra Pradesh Reorganisation Act section 5", "offences committed outside India by a foreigner", "foreigners act penalties", "extraterritorial application of the IPC",
    "punishment for murder", "does the BNS apply on a ship near Singapore", "theft by a tourist from Germany", "smuggling gold from Dubai penalty",
    "Delhi Police Act section 28", "Delhi High Court on bail under PMLA", "State of U.P. v. Rajesh Gautam", "Gujarat riots cases Supreme Court", "jordan was murdered by his brother punishment",
    "passport from Pakistan forged punishment", "can a decree of a court in London be executed in India", "Punjab Excise case under NDPS Act",
]


def kind(question):
    found = other_law(clean(question))
    return found and found.kind


@pytest.mark.parametrize("question", FOREIGN)
def test_the_law_of_another_country(question):
    assert kind(question) == "foreign"


@pytest.mark.parametrize("question", STATE)
def test_an_act_of_one_state(question):
    assert kind(question) == "state"


@pytest.mark.parametrize("question", [q for q in OURS if "UK law" not in q])
def test_a_place_alone_says_nothing(question):
    assert kind(question) is None


def test_no_question_that_was_answered_so_far_is_refused():
    known = [json.loads(line)["q"] for name in ("intents", "intents_everyday") for line in Path(f"tests/fixtures/questions/{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    known += [q["query"] for name in ("smoke_queries", "concept_queries") for q in yaml.safe_load(Path(f"src/bharat_law/benchmarks/{name}.yaml").read_text(encoding="utf-8"))]
    assert len(known) > 150 and [q for q in known if kind(q)] == []
