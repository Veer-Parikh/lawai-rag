"""Reports about answers, their triage, and the cases that come out of them."""
from __future__ import annotations

import json

import pytest

from bharat_law.workspace.feedback import CasesDamaged, FeedbackStore, Report

SOURCES = [{"anchor": "act:IPC:s302", "label": "IPC s. 302", "status": "repealed"}]


@pytest.fixture
def store(tmp_path):
    return FeedbackStore(tmp_path / "state" / "feedback.sqlite3", cases=tmp_path / "state" / "reviewed_cases.jsonl")


def report(kind="stale_status", **options):
    return Report(**({"kind": kind, "query_hash": "h" * 64, "question": "Is IPC 302 still in force?", "answer": "It is in force.", "sources": SOURCES} | options))


def confirmed(store, **options):
    item = store.add(report(**options))
    return store.resolve(item.id, status="confirmed", by="Admin", expected_anchors=["act:BNS:s103"])


def test_a_problem_waits_for_review_and_praise_does_not(store):
    problem, praise = store.add(report()), store.add(report("helpful"))
    assert problem.status == "open" and praise.status is None
    assert store.counts() == {"open": 1, "confirmed": 0, "dismissed": 0, "promoted": 0}
    assert [i.id for i in store.items()] == [problem.id] and store.items()[0].sources == SOURCES


def test_items_by_status_newest_first(store):
    first, second, third = (store.add(report()).id for _ in range(3))
    store.resolve(second, status="dismissed", by="Admin", note="It is right.")
    assert [i.id for i in store.items("open")] == [third, first] and [i.id for i in store.items(limit=2)] == [third, second]
    assert store.get(second).reviewer_note == "It is right." and store.get(second).resolved_by == "Admin"


def test_a_decision_can_be_taken_back_and_keeps_what_was_not_given_again(store):
    item = confirmed(store)
    again = store.resolve(item.id, status="open", by="Admin")
    assert (again.status, again.resolved_by, again.resolved_at, again.expected_anchors) == ("open", None, None, ["act:BNS:s103"])


def test_a_confirmed_report_becomes_one_line_that_never_changes(store, tmp_path):
    path = tmp_path / "state" / "reviewed_cases.jsonl"
    one = store.promote(confirmed(store).id, by="Admin")
    before = path.read_bytes()
    two = store.promote(confirmed(store, kind="wrong_source", question="Theft?").id, by="Admin")
    assert path.read_bytes().startswith(before) and [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [one, two]
    assert (one["question"], one["category"], one["expected_anchors"], one["must_abstain"]) == ("Is IPC 302 still in force?", "temporal", ["act:BNS:s103"], False)
    assert store.get(1).status == "promoted" and store.get(1).case_id == one["id"] != two["id"]
    for change in (lambda: store.promote(1, by="Admin"), lambda: store.resolve(1, status="open", by="Admin")):
        with pytest.raises(ValueError, match="already"):
            change()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2


def test_what_cannot_become_a_case(store):
    for item, why in ((store.add(report()), "confirm"), (confirmed(store, question=None, answer=None), "share")):
        with pytest.raises(ValueError, match=why):
            store.promote(item.id, by="Admin")
    nothing_expected = store.resolve(store.add(report()).id, status="confirmed", by="Admin")
    with pytest.raises(ValueError, match="expected"):
        store.promote(nothing_expected.id, by="Admin")
    assert store.promote(store.resolve(nothing_expected.id, status="confirmed", by="Admin", must_abstain=True).id, by="Admin")["must_abstain"]


def cases(tmp_path):
    return [json.loads(line) for line in (tmp_path / "state" / "reviewed_cases.jsonl").read_text(encoding="utf-8").split("\n") if line]


def test_a_case_that_did_not_get_into_the_file_gets_there_later(store, tmp_path, monkeypatch):
    """The program stops, or the disk is full, between the decision and the file: the decision counts, and the file follows."""
    with monkeypatch.context() as patch:
        patch.setattr(FeedbackStore, "_append", lambda self, lines: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            store.promote(confirmed(store).id, by="Admin")
    assert store.get(1).status == "promoted" and not (tmp_path / "state" / "reviewed_cases.jsonl").exists()
    with pytest.raises(ValueError, match="already"):
        store.resolve(1, status="dismissed", by="Admin")
    second = store.promote(confirmed(store, question="Theft?").id, by="Admin")
    assert [c["question"] for c in cases(tmp_path)] == ["Is IPC 302 still in force?", "Theft?"] and cases(tmp_path)[1] == second


def test_the_reports_of_a_new_database_are_not_taken_for_old_ones(store, tmp_path):
    first = store.promote(confirmed(store).id, by="Admin")
    again = FeedbackStore(tmp_path / "state" / "new.sqlite3", cases=tmp_path / "state" / "reviewed_cases.jsonl")
    second = again.promote(confirmed(again, question="Theft?").id, by="Admin")
    assert first["id"] != second["id"] and [c["question"] for c in cases(tmp_path)] == ["Is IPC 302 still in force?", "Theft?"]


def test_unusual_line_ends_in_a_question(store, tmp_path):
    odd = "What is\u2028theft\u0085or\u2029robbery?\r\n"
    for _ in range(2):
        store.promote(confirmed(store, question=odd).id, by="Admin")
    assert [c["question"] for c in cases(tmp_path)] == [odd, odd]


@pytest.mark.parametrize("broken", ['{"id": "review-x", "question": "Is it', '["no case"]\n', '{"question": "no id"}\n'])
def test_a_damaged_file_is_not_a_decision_of_the_reviewer(store, tmp_path, broken):
    path = tmp_path / "state" / "reviewed_cases.jsonl"
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(CasesDamaged, match="line 1"):
        store.promote(confirmed(store).id, by="Admin")
    assert path.read_text(encoding="utf-8") == broken.replace("\n", "\n") and store.get(1).status == "confirmed"


def test_a_question_without_an_answer_expects_no_anchor(store):
    item = store.resolve(store.add(report()).id, status="confirmed", by="Admin", expected_anchors=["act:BNS:s103"], must_abstain=True)
    with pytest.raises(ValueError, match="not both"):
        store.promote(item.id, by="Admin")


def test_praise_is_not_reviewed_and_unknown_items_are_told(store):
    praise = store.add(report("helpful"))
    for item in (praise.id, 99):
        with pytest.raises(KeyError):
            store.resolve(item, status="confirmed", by="Admin")
    with pytest.raises(ValueError):
        store.add(report("rude"))
