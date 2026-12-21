import json

import pytest
from opentelemetry.trace import StatusCode

from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import REGISTRY
from bharat_law.core.tracing import stage


def test_stage_records_span_with_attributes(span_exporter):
    with stage("retrieve.dense", candidates=30):
        pass
    span = span_exporter.get_finished_spans()[-1]
    assert span.name == "retrieve.dense" and span.attributes["candidates"] == 30

def test_stage_observes_latency_histogram(span_exporter):
    labels = {"stage": "unit.test"}
    before = REGISTRY.get_sample_value("bl_stage_seconds_count", labels) or 0
    with stage("unit.test"):
        pass
    assert REGISTRY.get_sample_value("bl_stage_seconds_count", labels) == before + 1

def test_stage_marks_error_and_reraises(span_exporter):
    with pytest.raises(ValueError), stage("unit.fail"):
        raise ValueError("boom")
    assert span_exporter.get_finished_spans()[-1].status.status_code is StatusCode.ERROR
    assert REGISTRY.get_sample_value("bl_stage_errors_total", {"stage": "unit.fail"}) >= 1

def test_log_lines_are_json_with_trace_id(span_exporter, capsys):
    configure_logging()
    with stage("unit.log"):
        get_logger("t").info("hello")
    record = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert record["msg"] == "hello" and len(record["trace_id"]) == 32
