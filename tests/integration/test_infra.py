import httpx
import pytest
import redis

pytestmark = pytest.mark.infra

@pytest.mark.parametrize("url", [
    "http://127.0.0.1:6333/readyz",
    "http://127.0.0.1:16686/",
    "http://127.0.0.1:9090/-/ready",
    "http://127.0.0.1:3001/api/health",
])
def test_service_is_up(url):
    assert httpx.get(url, timeout=5).status_code == 200

def test_redis_has_persistence_disabled():
    r = redis.Redis.from_url("redis://127.0.0.1:6379/0")
    assert r.ping()
    assert r.config_get("save")["save"] == ""
    assert r.config_get("appendonly")["appendonly"] == "no"
