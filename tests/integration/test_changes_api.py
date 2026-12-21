"""The public change feed and the admin source-watch routes."""
from __future__ import annotations


def _admin(client) -> dict:
    token = client.post("/auth/admin", json={"password": "correct horse"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_changes_feed_is_public_and_bounded(client):
    assert client.get("/changes").json() == {"events": []}
    assert client.get("/changes?limit=500").status_code == 422
    assert client.get("/changes?limit=0").status_code == 422


def test_source_admin_routes_need_admin(client):
    researcher = {"Authorization": f"Bearer {client.post('/auth/demo').json()['token']}"}
    assert client.get("/admin/sources").status_code == 401
    assert client.get("/admin/sources", headers=researcher).status_code == 403
    assert client.post("/admin/sources/check", json={}, headers=researcher).status_code == 403


def test_admin_sources_lists_watched_and_not_watched(client):
    body = client.get("/admin/sources", headers=_admin(client)).json()
    assert body["sources"] and body["not_watched"] and body["interval_hours"] == 0 and body["job"] is None
    assert {"source_id", "title", "url", "authority", "document_type", "last_check", "last_change"} <= set(
        body["sources"][0])


def test_unknown_source_ids_are_rejected(client):
    response = client.post("/admin/sources/check", json={"source_ids": ["nope"]}, headers=_admin(client))
    assert response.status_code == 400
