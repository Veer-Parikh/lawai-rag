"""The web app names the trace of a search, and opens it in Jaeger under that name."""
from __future__ import annotations

TRACE = "0af7651916cd43dd8448eb211c80319c"


def test_a_search_is_recorded_under_the_name_that_the_page_sent(client, span_exporter):
    reply = client.post("/search", json={"query": "What replaced IPC 302?"}, headers={"traceparent": f"00-{TRACE}-8448eb211c80319c-01"})
    assert reply.status_code in (200, 503)  # without an index the records may not be enough
    spans = {span.name: format(span.context.trace_id, "032x") for span in span_exporter.get_finished_spans()}
    assert "search" in spans and set(spans.values()) == {TRACE}


def test_a_browser_may_send_the_name(client, settings):
    asks = {"Origin": settings.cors_origins[0], "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type,traceparent"}
    allowed = client.options("/search", headers=asks)
    assert allowed.status_code == 200 and "traceparent" in allowed.headers["access-control-allow-headers"]
