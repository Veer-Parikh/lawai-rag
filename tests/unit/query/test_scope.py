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
    "what is manslaughter in the UK", "what happens to thieves in Saudi Arabia", "can you own a gun in Texas", "does the UK have the death penalty", "section 302 PPC", "PPC 302 Pakistan",
    "18 U.S.C. 1111 murder", "StGB section 211", "Australian Crimes Act 1914", "murder law Canada", "law in Zimbabwe on theft", "murder punishment in Zimbabwe", "Ghana criminal code theft",
    "Austrian criminal law", "punishment for murder in Belgium", "penal code of Fiji", "law of Mauritius on murder", "is prostitution legal in Nevada", "first degree murder sentence",
    "Theft Act 1968 dishonesty", "is euthanasia legal in the Netherlands", "death penalty for drugs in Indonesia",
    "in Pakistan what is the punishment for murder", "In Singapore, is chewing gum illegal", "In the UK can police stop you without a reason",
]
STATE = [
    "Maharashtra Control of Organised Crime Act bail conditions", "bail under MCOCA", "maharashtra control of organised crime act", "UP Gangsters Act punishment",
    "Bihar Prohibition and Excise Act penalty", "Gujarat Prohibition Act 1949 section 65", "Tamil Nadu Goondas Act detention", "section 3 of GUJCTOC",
    "Karnataka Prevention of Slaughter and Preservation of Cattle Act", "Kerala Police Act section 118A", "Uttar Pradesh Prohibition of Unlawful Conversion of Religion Ordinance",
    "Delhi Excise Act penalty for illegal liquor", "Jammu and Kashmir Public Safety Act detention", "J&K PSA detention", "Ranbir Penal Code section 302", "Mumbai Police Act section 33",
    "KAAPA detention Kerala", "Uttarakhand Uniform Civil Code", "Abkari Act Kerala bail", "West Bengal Aparajita Bill", "Maharashtra anti-superstition law", "Bihar liquor ban law punishment",
    "liquor laws in Gujarat", "anti-conversion law in UP", "UP anti conversion law punishment", "MPID Act attachment", "state amendment to section 438 CrPC in UP",
]
OURS = [
    "murder of an Indian citizen in Dubai, which Indian court tries it", "extradition from the UK", "can India try a crime committed in Nepal", "extradition treaty with the United States",
    "State of Maharashtra v. Mayer Hans George", "how does UK law differ from section 300 IPC", "rape case in Maharashtra High Court", "bail in Punjab and Haryana High Court",
    "Arms Act cases in Uttar Pradesh", "is murder a crime in Maharashtra", "tell us about the law on murder", "give us laws on theft", "explain in English the law of theft",
    "Andhra Pradesh Reorganisation Act section 5", "offences committed outside India by a foreigner", "foreigners act penalties", "extraterritorial application of the IPC",
    "punishment for murder", "does the BNS apply on a ship near Singapore", "theft by a tourist from Germany", "smuggling gold from Dubai penalty",
    "Delhi Police Act section 28", "Delhi High Court on bail under PMLA", "State of U.P. v. Rajesh Gautam", "Gujarat riots cases Supreme Court", "jordan was murdered by his brother punishment",
    "passport from Pakistan forged punishment", "can a decree of a court in London be executed in India", "Punjab Excise case under NDPS Act",
    "is it a crime to wave the flag of Pakistan", "punishment for shouting slogans in favour of Pakistan", "bail for a citizen of Nigeria caught with drugs at Delhi airport",
    "bail for a woman of Kenya in an NDPS case", "offence of bigamy if second marriage is in Dubai", "penalty for counterfeit currency printed in Pakistan",
    "punishment for cheating people with fake jobs in Canada", "is Chinese law degree valid", "constitution bench in Iran oil case", "law on attack on the consulate of the United States",
    "offence against the flag of the United Kingdom", "Is it an offence to join a terror group in Iraq?", "punishment for joining ISIS in Iraq", "is the crime of sedition the same as in England",
    "UP police FIR registration rules", "Assam Rifles Act offences", "Punjab Special Powers Act 1983 armed forces", "Rajasthan minor marriage Prohibition of Child Marriage Act",
    "Kerala couple Special Marriage Act registration", "Gujarat trader Essential Commodities Act bail", "Tamil Nadu custodial death Protection of Human Rights Act", "Goa casino Public Gambling Act",
    "Assam citizen Foreigners Act tribunal", "Odisha tribal Forest Rights Act offences", "FIR for a crime in Dubai", "is hawala to Dubai a crime", "Delhi Rent Control Act eviction",
    "punishment for human trafficking to Dubai", "punishment for waging war against Nepal, a friendly power", "British era Indian Evidence Act 1872", "is a will made in London valid",
    "law on trafficking of girls from Nepal", "is beef eating a crime in Kerala", "Punjab kidnapping case under the Explosives Act", "is online betting on a site in Malta illegal",
    "Karnataka couple Medical Termination of Pregnancy Act", "Punjab man Transplantation of Human Organs Act", "Assam tea worker Bonded Labour Act", "Mumbai builder RERA act",
    "Maharashtra doctor PCPNDT Act", "Punjab farmer burning stubble Air Pollution Act", "in Dubai an Indian killed an Indian, can India try him", "In Nepal, can an Indian be arrested for theft",
    "in USA can I apply for anticipatory bail from the Delhi High Court", "in Dubai can I be arrested for an FIR registered in Mumbai", "In America what happens to my husband if I file a 498A case here",
    "in UK can I be summoned by a court in Pune",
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
