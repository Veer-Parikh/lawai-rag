"""Feedback -> review queue -> evaluation case, over HTTP. The first four tests come from the old service."""
from __future__ import annotations

import json

import pytest

from bharat_law.query.types import question_hash
from tests.integration.test_chat_api import chat  # noqa: F401
from tests.unit.guardrails.test_output import GOOD

QUESTION = "Is IPC 302 still in force?"


def _researcher(client) -> dict:
    return {"Authorization": f"Bearer {client.post('/auth/demo').json()['token']}"}


def _admin(client) -> dict:
    return {"Authorization": f"Bearer {client.post('/auth/admin', json={'password': 'correct horse'}).json()['token']}"}


def _report(client, *, share: bool, **changes) -> dict:
    body = {"query": QUESTION, "kind": "stale_status", "share_question": share, "answer": "IPC section 302 is in force.", "tier": "MEDIUM", "state": "answered",
            "model": "gemini-2.5-flash", "prompt_version": "v1", "sources": [{"anchor": "act:IPC:s302", "label": "IPC s. 302", "status": "in_force"}]} | changes
    response = client.post("/feedback", headers=_researcher(client), json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _items(client, **params) -> dict:
    return client.get("/admin/review", params=params, headers=_admin(client)).json()


def test_helpful_feedback_does_not_enter_queue(client):
    body = client.post("/feedback", headers=_researcher(client), json={"query": "theft", "kind": "helpful"}).json()
    assert body == {"recorded": True, "kind": "helpful", "queued_for_review": False}
    assert _items(client)["counts"]["open"] == 0 and 'bl_feedback_total{kind="helpful"}' in client.get("/metrics").text


def test_unshared_report_keeps_no_question_text(client, tmp_path):
    assert _report(client, share=False)["queued_for_review"] is True
    item = _items(client)["items"][0]
    assert item["question"] is None and item["answer"] is None
    assert item["sources"][0]["label"] == "IPC s. 302" and (item["model"], item["prompt_version"], item["tier"]) == ("gemini-2.5-flash", "v1", "MEDIUM")
    stored = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    assert QUESTION.encode() not in stored and b"is in force." not in stored


def test_confirmed_shared_report_becomes_eval_case(client, settings):
    _report(client, share=True)
    headers, item_id = _admin(client), _items(client)["items"][0]["id"]
    assert client.post(f"/admin/review/{item_id}/promote", headers=headers).status_code == 409
    changed = client.patch(f"/admin/review/{item_id}", headers=headers, json={
        "status": "confirmed", "reviewer_note": "IPC was repealed on 1 July 2024.", "expected_anchors": ["act:BNS:s103"]})
    assert changed.json()["status"] == "confirmed"
    promoted = client.post(f"/admin/review/{item_id}/promote", headers=headers)
    assert promoted.status_code == 200
    case = json.loads((settings.paths.state_dir / "reviewed_cases.jsonl").read_text(encoding="utf-8"))
    assert case == promoted.json()["case"] and (case["id"], case["category"], case["expected_anchors"]) == (_items(client)["items"][0]["case_id"], "temporal", ["act:BNS:s103"])
    assert _items(client, status="promoted")["counts"]["promoted"] == 1


def test_review_queue_requires_admin(client):
    headers = _researcher(client)
    assert client.get("/admin/review", headers=headers).status_code == 403
    assert client.patch("/admin/review/1", headers=headers, json={"status": "open"}).status_code == 403
    assert client.post("/admin/review/1/promote", headers=headers).status_code == 403
    assert client.get("/admin/review").status_code == client.post("/feedback", json={"query": "theft", "kind": "helpful"}).status_code == 401


def test_personal_numbers_are_taken_out_of_everything_that_is_kept(client, tmp_path):
    _report(client, share=True, query="theft, call 98765 43210", answer="Call 98765 43210. " * 300, comment="write to raju@example.com",
            sources=[{"label": "Raju, 98765 43210"}])
    item = _items(client)["items"][0]
    assert "[...]" in item["question"] and "[...]" in item["answer"] and "[...]" in item["comment"]
    stored = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    assert b"98765" not in stored and b"raju@" not in stored


def test_a_report_can_be_matched_with_the_answer_it_is_about(chat):  # noqa: F811
    chat(GOOD)
    question = "punishment for murder, call 98765 43210"
    meta = chat.client.post("/chat", json={"query": question}).json()["meta"]
    _report(chat.client, share=False, query=question)
    assert _items(chat.client)["items"][0]["query_hash"] == meta["query_hash"] == question_hash("punishment for murder, call [...]")


@pytest.mark.parametrize("change", [{"kind": "rude"}, {"query": " "}, {"comment": "x" * 501}, {"answer": "x" * 12001}, {"sources": [{"label": "x"}] * 31}, {"query": "x" * 2001},
                                    {"comment": "\ud800"}, {"sources": [{"label": "\ud800"}]},
                                    {"tier": "raju@example.com"}, {"state": "98765 43210"}, {"model": "call Raju"}, {"prompt_version": "Raju"}, {"config_hash": "Raju"},
                                    {"sources": [{"label": "x", "anchor": "call Raju"}]}, {"sources": [{"label": "x", "status": "call Raju"}]}])
def test_bad_reports(client, change):
    body = {"query": QUESTION, "kind": "wrong_source"} | change
    sent = {"headers": {**_researcher(client), "content-type": "application/json"}, "content": json.dumps(body)}  # broken Unicode would block the whole queue
    assert client.post("/feedback", **sent).status_code == 422


def test_bad_decisions(client):
    headers = _admin(client)
    assert client.patch("/admin/review/9", headers=headers, json={"status": "open"}).status_code == 404
    assert client.post("/admin/review/9/promote", headers=headers).status_code == 404
    assert client.patch(f"/admin/review/{2**63}", headers=headers, json={"status": "open"}).status_code == 422
    _report(client, share=True)
    for body in ({"status": "promoted"}, {"status": "confirmed", "expected_anchors": ["BNS section 103"]}, {"status": "confirmed", "expected_anchors": ["act:XYZ:s1"]}):
        assert client.patch("/admin/review/1", headers=headers, json=body).status_code == 422
