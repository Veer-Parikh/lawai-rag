"""500 queries: our own questions, and sentences from the corpus."""
from __future__ import annotations

import re

import numpy as np
import pytest

from bharat_law.benchmarks.ann import sample as sample_module
from bharat_law.benchmarks.ann.sample import load_questions, own_questions, sample, save_questions, sentences
from bharat_law.benchmarks.smoke import load_queries
from tests.unit.ann.conftest import vector_of


def ids_of(library, *docs: str) -> np.ndarray:
    return np.array([c.chunk_id for doc in docs for c in library.store.chunks_for(doc)], dtype="S36")


ALL = ("gazette:BNS", "indiacode:IPC", "sc:criminal", "sc:old")


def test_the_held_out_questions_stay_out() -> None:
    """They judge the finished search. A setting must never be chosen with them (rule R12)."""
    assert not set(own_questions()) & {q.query for q in load_queries("concept-held-out")}


def test_follow_ups_are_left_out() -> None:
    """Also where the smoke questions ask one on its own, to see that the search asks back."""
    follow_ups = {q.query for q in load_queries("smoke") if q.after}
    assert follow_ups
    assert not set(own_questions()) & follow_ups


def test_every_question_is_asked_once() -> None:
    questions = own_questions()
    assert len(questions) == len(set(questions)) > 200


def test_the_sample_is_our_questions_filled_up_with_sentences(library, monkeypatch) -> None:
    own = [f"What does the law say about case {n}?" for n in range(8)]
    monkeypatch.setattr(sample_module, "own_questions", lambda: own)
    asked = sample(library.store, ids_of(library, *ALL), vector_of, count=30)
    assert asked.texts[:8] == own
    assert asked.groups.tolist() == ["question"] * 8 + ["passage"] * 22
    assert len(set(asked.texts)) == 30
    assert np.array_equal(asked.vectors, np.stack([vector_of(text) for text in asked.texts]))


def test_a_small_sample_still_has_both_kinds(library) -> None:
    """For a quick try of the commands: half and half, and not only the first questions of the list."""
    asked = sample(library.store, ids_of(library, *ALL), vector_of, count=10)
    assert asked.groups.tolist() == ["question"] * 5 + ["passage"] * 5
    own = own_questions()
    assert (asked.texts[0], asked.texts[4]) == (own[0], own[-1])


def test_the_same_seed_gives_the_same_queries(library) -> None:
    ids = ids_of(library, *ALL)
    assert sentences(library.store, ids, 15) == sentences(library.store, ids, 15)


def test_sentences_have_8_to_40_words(library) -> None:
    library.add("sc:short", ["Held. No.", "Page 4", "word " * 200], {"tier": "t3", "authority": "judgment", "doc_type": "judgment"})
    ids = ids_of(library, "sc:short", "sc:old")
    found = sentences(library.store, ids, 30)
    assert all(8 <= len(re.findall(r"\S+", text)) <= 40 for text in found)
    assert len(found) == len(set(found)) == 30


def test_a_corpus_without_enough_sentences_is_an_error(library) -> None:
    with pytest.raises(ValueError, match="only"):
        sentences(library.store, ids_of(library, "gazette:BNS"), 50)


def test_queries_survive_a_restart(library, tmp_path) -> None:
    asked = sample(library.store, ids_of(library, *ALL), vector_of, count=12)
    save_questions(tmp_path, asked)
    again = load_questions(tmp_path)
    assert (again.texts, again.groups.tolist()) == (asked.texts, asked.groups.tolist())
    assert np.array_equal(again.vectors, asked.vectors)


def test_without_queries_the_message_says_what_to_run(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="prepare"):
        load_questions(tmp_path)
