"""GET /admin/cache: what the caches did since the service started."""
from __future__ import annotations

from bharat_law.core.metrics import CACHE_HIT_SECONDS, CACHE_REQUESTS


def _bearer(client, path: str, **body) -> dict:
    return {"Authorization": f"Bearer {client.post(path, json=body or None).json()['token']}"}


def _layers(reply) -> dict:
    return {layer["layer"]: layer for layer in reply.json()["layers"]}


def test_only_an_admin_sees_the_caches(client):
    assert client.get("/admin/cache").status_code == 401
    assert client.get("/admin/cache", headers=_bearer(client, "/auth/demo")).status_code == 403


def test_the_counters_are_shown_by_layer(client):
    admin = _bearer(client, "/auth/admin", password="correct horse")
    before = _layers(client.get("/admin/cache", headers=admin))
    CACHE_REQUESTS.labels(layer="retrieval", result="hit").inc(3)
    CACHE_REQUESTS.labels(layer="retrieval", result="miss").inc()
    CACHE_REQUESTS.labels(layer="semantic", result="error").inc(2)
    CACHE_REQUESTS.labels(layer="exact", result="hit").inc(4)
    CACHE_REQUESTS.labels(layer="embedding", result="not_stored").inc()
    for seconds in (0.004, 0.006):
        CACHE_HIT_SECONDS.labels(layer="retrieval").observe(seconds)
    after = _layers(client.get("/admin/cache", headers=admin))

    def more(layer: str, count: str) -> int:
        return after[layer][count] - before[layer][count]
    assert [more("retrieval", c) for c in ("hits", "misses", "errors", "not_stored")] == [3, 1, 0, 0]
    assert more("semantic", "errors") == 2 and more("exact", "hits") == 4 and more("embedding", "not_stored") == 1
    assert after["retrieval"]["mean_hit_ms"] > 0


def test_a_layer_that_was_never_asked_says_so_and_a_flag_is_shown(client, settings):
    settings.flags.cache.semantic = False
    reply = client.get("/admin/cache", headers=_bearer(client, "/auth/admin", password="correct horse")).json()
    layers = {layer["layer"]: layer for layer in reply["layers"]}
    assert list(layers) == ["retrieval", "semantic", "exact", "embedding"]
    assert layers["semantic"]["on"] is False and layers["retrieval"]["on"] is True
    assert layers["embedding"]["mean_hit_ms"] is None  # its hits save a step, not a whole answer: they are not timed
    assert reply["ttl_s"] == settings.cache.ttl_s and reply["vector_ttl_s"] == settings.cache.vector_ttl_s and reply["since"]
