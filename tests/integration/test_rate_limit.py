from fastapi.testclient import TestClient

from bharat_law.api.app import create_app
from bharat_law.api.middleware import limiter


def _statuses(settings, path, count):
    limiter.reset()
    limiter.enabled = True
    try:
        with TestClient(create_app(settings)) as test_client:
            return [test_client.get(path).status_code for _ in range(count)]
    finally:
        limiter.reset()


def test_default_limit_of_30_per_minute_applies_to_plain_routes(settings):
    statuses = _statuses(settings, "/acts", 31)
    assert statuses[:30] == [200] * 30 and statuses[30] == 429


def test_health_and_metrics_are_not_rate_limited(settings, monkeypatch):
    async def instant_health(clients):
        return {"qdrant": "down", "redis": "down"}

    monkeypatch.setattr("bharat_law.api.routers.health.check_health", instant_health)
    assert set(_statuses(settings, "/health", 35)) == {200}
    assert set(_statuses(settings, "/metrics", 35)) == {200}


def test_admin_login_keeps_its_stricter_limit_of_5_per_minute(settings):
    limiter.reset()
    limiter.enabled = True
    try:
        with TestClient(create_app(settings)) as test_client:
            statuses = [test_client.post("/auth/admin", json={"password": "wrong"}).status_code for _ in range(6)]
    finally:
        limiter.reset()
    assert statuses == [401] * 5 + [429]
