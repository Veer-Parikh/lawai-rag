import httpx
import pytest
import redis

pytestmark = pytest.mark.infra

@pytest.mark.parametrize("url", [
    "http://localhost:6333/readyz",
    "http://localhost:16686/",
    "http://localhost:9090/-/ready",
    "http://localhost:3001/api/health",
])
def test_service_is_up(url):
    assert httpx.get(url, timeout=5).status_code == 200

def test_redis_has_persistence_disabled():
    r = redis.Redis.from_url("redis://localhost:6379/0")
    assert r.ping()
    assert r.config_get("save")["save"] == ""
    assert r.config_get("appendonly")["appendonly"] == "no"
