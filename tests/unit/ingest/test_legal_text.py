from __future__ import annotations

import pytest

from bharat_law.ingest.legal_text import normalize_legal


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


@pytest.mark.parametrize("raw", ["A.I.R. 1965 S.C. 1", "John S. Smith", "Constitution Bench", "section 65 A person", "i.e. a man"])
def test_other_text_is_left_alone(raw):
    assert normalize_legal(raw) == raw


def test_near_miss_sections_stay_distinct():
    for a, b in [("302 IPC", "304 IPC"), ("s. 65", "s. 65B"), ("103(1) BNS", "103(2) BNS"), ("302 IPC", "302 BNS")]:
        assert set(normalize_legal(a).split()) != set(normalize_legal(b).split())


def test_normalizing_twice_changes_nothing():
    once = normalize_legal("u/s 103(2) of the Bharatiya Nyaya Sanhita r/w Sec. 65-B Evidence Act")
    assert normalize_legal(once) == once
