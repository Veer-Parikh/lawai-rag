"""Rule R5: a user's question never leaves the process in traces or logs (spec §5.14)."""
import logging
import re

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


def test_a_question_and_its_session_stay_out_of_logs_traces_and_files(settings, caplog, span_exporter, tmp_path):
    session = "0f8fad5b-d9cb-469f-a165-70867728950e"
    with caplog.at_level(logging.DEBUG), TestClient(create_app(settings)) as test_client:
        for question in (f"{SECRET} on 1 June 2020 u/s 324 IPC", "and what is the punishment for that?"):
            test_client.post("/search", json={"query": question, "session_id": session})  # 503: there is no Qdrant here
        assert test_client.app.state.planner.sessions.history(session)
    values = list(_all_attribute_values(span_exporter.get_finished_spans()))
    assert any(v == "advice_seeking" for v in values), "the plan should have a span"
    stored = b"".join(f.read_bytes() for f in tmp_path.rglob("*") if f.is_file())
    for secret in ("stabbed", "(?<![0-9a-f])324(?![0-9a-f])", session):  # the log names the hash of the settings, and that was 70324f667c6f once
        assert not re.search(secret, caplog.text) and not [v for v in values if re.search(secret, v)] and not re.search(secret.encode(), stored)


def test_a_phone_number_is_nowhere_not_even_in_the_conversation(settings, caplog, span_exporter):
    session = "0f8fad5b-d9cb-469f-a165-70867728950e"
    with caplog.at_level(logging.DEBUG), TestClient(create_app(settings)) as test_client:
        test_client.post("/search", json={"query": f"{SECRET}, call 98765 43210", "session_id": session})
        remembered = test_client.app.state.planner.sessions.history(session)
    assert remembered and "98765" not in str(remembered) + caplog.text + str(list(_all_attribute_values(span_exporter.get_finished_spans())))
