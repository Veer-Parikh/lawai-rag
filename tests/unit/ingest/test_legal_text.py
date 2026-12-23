from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from bharat_law.ingest.legal_text import BM25_VERSION, bm25_text, normalize_legal

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "citations" / "sentences.jsonl"


@pytest.mark.parametrize(("raw", "expected"), [
    ("u/s 302 I.P.C.", "section 302 ipc"),
    ("Section 302 of the Indian Penal Code, 1860", "section 302 of the ipc, 1860"),
    ("Sec. 65-B of the Indian Evidence Act, 1872", "section 65B of the iea, 1872"),
    ("s. 103(2) BNS", "section 103 103x2 bns"),
    ("ss. 138, 141", "section 138, 141"),
    ("section 65 B", "section 65B"),
    ("Cr.P.C. s. 41A", "crpc section 41A"),
    ("Article 21 of the Constitution of India", "Article 21 of the coi"),
])
def test_references_are_unified(raw, expected):
    assert normalize_legal(raw) == expected


@pytest.mark.parametrize("raw", ["A.I.R. 1965 S.C. 1", "John S. Smith", "Constitution Bench", "section 65 A person", "i.e. a man",
                                 "section 302 R/W 34", "section 138 N I Act"])
def test_other_text_is_left_alone(raw):
    assert normalize_legal(raw) == raw


def test_near_miss_sections_stay_distinct():
    for a, b in [("302 IPC", "304 IPC"), ("s. 65", "s. 65B"), ("103(1) BNS", "103(2) BNS"), ("302 IPC", "302 BNS")]:
        assert set(normalize_legal(a).split()) != set(normalize_legal(b).split())


def test_normalizing_twice_changes_nothing():
    once = normalize_legal("u/s 103(2) of the Bharatiya Nyaya Sanhita r/w Sec. 65-B Evidence Act")
    assert normalize_legal(once) == once


@pytest.mark.parametrize(("text", "tokens"), [
    ("u/s 304 I.P.C.", ["ipcx304"]),
    ("Section 302 IPC", ["ipcx302"]),
    ("section 65-B of the Evidence Act", ["ieax65B"]),
    ("sections 302, 304 and 307 of the Indian Penal Code", ["ipcx302", "ipcx304", "ipcx307"]),
    ("BNS 103(2)", ["bnsx103", "bnsx103x2"]),
    ("302 Indian Penal Code", ["ipcx302"]),
    ("section 173 BNSS", ["bnssx173"]),
    ("Article 21 of the Constitution", ["coix21"]),
])
def test_references_become_one_token_per_provision(text, tokens):
    assert bm25_text(text).split()[-len(tokens):] == tokens


@pytest.mark.parametrize("text", [
    "in accordance with the provisions of section 65B.",  # which Act? never guessed
    "the Bharatiya Nyaya Sanhita 2023", "IPC 1860", "section 25 of the Arms Act", "exhibit 302 and 304",
])
def test_no_token_without_a_section_and_its_act(text):
    assert bm25_text(text) == normalize_legal(text)


def test_another_text_needs_another_version():
    """If this fails, count BM25_VERSION up and put the new pair here. Otherwise the index keeps points with the old text."""
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()[:65]  # sentences are only ever added
    digest = hashlib.sha256("\n".join(bm25_text(json.loads(line)["text"]) for line in lines).encode()).hexdigest()[:16]
    assert (BM25_VERSION, digest) == ("v4", "a59cc1c8606fbe51")


def test_a_provision_outweighs_a_mention_of_it():
    own = bm25_text("Whoever commits murder", anchor="act:BNS:s103(2):prov1").split()
    assert own.count("bnsx103") > bm25_text("section 103 BNS, and again section 103 BNS").split().count("bnsx103")
    assert own.count("bnsx103x2") == own.count("bnsx103")


@pytest.mark.parametrize("anchor", ["act:CrPC:sch:pg244", "sc:1965_1_14_19:p4", "doc:lci:report-1:p3", "act:pocso-act-2012:s4"])
def test_other_anchors_add_nothing(anchor):
    assert bm25_text("some words", anchor=anchor) == "some words"


def test_a_subsection_of_an_act_without_a_short_name_is_still_told_apart():
    assert bm25_text("some words", anchor="act:pocso-act-2012:s4(2)").split()[-1] == "4x2"
    assert "4x2" in bm25_text("POCSO 4(2)").split()
