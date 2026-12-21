"""Auth flow and admin role gating."""
from __future__ import annotations


def _bearer(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_demo_login_returns_researcher_session(client):
    session = client.post("/auth/demo").json()

    assert session["role"] == "researcher"
    me = client.get("/auth/me", headers=_bearer(session["token"])).json()
    assert me["name"] == "Demo researcher"


def test_admin_login_rejects_wrong_password(client):
    assert client.post("/auth/admin", json={"password": "nope"}).status_code == 401


def test_researcher_cannot_reach_admin_routes(client):
    token = client.post("/auth/demo").json()["token"]

    assert client.get("/admin/catalog/build").status_code == 401
    assert client.get("/admin/catalog/build", headers=_bearer(token)).status_code == 403


def test_admin_login_without_configured_password_is_unavailable(client, settings):
    settings.auth.admin_password = None
    response = client.post("/auth/admin", json={"password": "anything"})
    assert response.status_code == 503 and "BL_AUTH__ADMIN_PASSWORD" in response.json()["detail"]
