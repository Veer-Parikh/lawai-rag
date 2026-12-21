"""Rule R5: a user's question never leaves the process in traces or logs (spec §5.14)."""
import logging

from fastapi.testclient import TestClient
from opentelemetry.trace import StatusCode

from bharat_law.api.app import create_app
from bharat_law.core.logging import configure_logging
from bharat_law.core.tracing import stage

SECRET = "my client stabbed his neighbour"


def _all_attribute_values(spans):
    for span in spans:
        yield from (str(v) for v in span.attributes.values())
        for event in span.events:
            yield from (str(v) for v in event.attributes.values())
        yield str(span.status.description or "")


def test_query_strings_never_reach_trace_attributes(client, span_exporter):
    assert client.get("/crosswalk", params={"q": SECRET}).status_code == 200
    values = list(_all_attribute_values(span_exporter.get_finished_spans()))
    assert values, "the request should have produced spans"
    assert not [v for v in values if "stabbed" in v]


def test_access_log_lines_drop_query_strings():
    configure_logging()
    record = logging.LogRecord(
        "uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
        ("127.0.0.1:5000", "GET", "/crosswalk?q=my+client+stabbed", "1.1", 200), None,
    )
    for log_filter in logging.getLogger("uvicorn.access").filters:
        log_filter.filter(record)
    message = record.getMessage()
    assert "/crosswalk" in message and "stabbed" not in message


def test_unhandled_error_logs_type_and_route_but_not_message(settings, caplog, span_exporter):
    app = create_app(settings)

    @app.get("/boom")
    def boom():
        raise ValueError(SECRET)

    with caplog.at_level(logging.DEBUG), TestClient(app, raise_server_exceptions=False) as test_client:
        response = test_client.get("/boom")
    assert response.status_code == 500
    assert "ValueError" in caplog.text and "/boom" in caplog.text
    assert "stabbed" not in caplog.text
    assert not [v for v in _all_attribute_values(span_exporter.get_finished_spans()) if "stabbed" in v]


def test_stage_errors_record_the_type_not_the_message(span_exporter):
    try:
        with stage("demo.fail"):
            raise ValueError(SECRET)
    except ValueError:
        pass
    span = span_exporter.get_finished_spans()[-1]
    assert span.status.status_code == StatusCode.ERROR and span.status.description == "ValueError"
    assert not [v for v in _all_attribute_values([span]) if "stabbed" in v]
