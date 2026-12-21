def test_app_boots_without_infra_or_keys(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["dependencies"] == {"qdrant": "down", "redis": "down", "gemini": "missing"}
    assert len(body["config_hash"]) == 12
    assert client.get("/acts").status_code == 200

def test_metrics_endpoint_exposes_stage_histogram(client):
    client.get("/health")
    text = client.get("/metrics").text
    assert 'bl_stage_seconds_count{stage="health.check"}' in text

def test_request_creates_trace(span_exporter, settings):
    from fastapi.testclient import TestClient

    from bharat_law.api.app import create_app
    with TestClient(create_app(settings)) as c:
        c.get("/acts")
    assert any(s.attributes.get("http.route") == "/acts" for s in span_exporter.get_finished_spans())
