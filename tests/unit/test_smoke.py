from __future__ import annotations

import io
import sys
from types import SimpleNamespace

import pytest

from bharat_law.benchmarks import smoke
from bharat_law.benchmarks.smoke import failures, first_hit, load_queries, percentile


def result(anchors, tier="HIGH", route="search"):
    return SimpleNamespace(evidence=[SimpleNamespace(anchor=a) for a in anchors], gate=SimpleNamespace(tier=tier), route=route)


def test_the_queries_are_valid_and_cover_every_intent():
    queries = load_queries()
    assert len(queries) >= 40 and len({q.id for q in queries}) == len(queries)
    assert {q.intent for q in queries} == {"exact_lookup", "crosswalk", "temporal_status", "compare", "conceptual", "case_law",
                                          "follow_up", "out_of_scope", "advice_seeking"}
    assert next(q for q in queries if q.id == "time-ipc-302-2020").filters.as_of.year == 2020


def test_failures_name_what_is_missing():
    query = SimpleNamespace(expect=("act:IPC:s302", "sc:"), tier=("HIGH",), route=None, intent="exact_lookup")
    assert failures(query, result(["act:IPC:s302"])) == []
    assert failures(query, result(["sc:1:p4"])) == []
    assert len(failures(query, result(["act:IPC:s3020"], "LOW"))) == 2
    query.route = "fast"
    assert failures(query, result(["act:IPC:s302"], route="fast"), SimpleNamespace(intent="exact_lookup")) == []
    assert len(failures(query, result(["act:IPC:s302"]), SimpleNamespace(intent="compare"))) == 2
    assert failures(SimpleNamespace(expect=(), tier=(), route=None), result([], "LOW")) == []


def test_the_concept_questions_come_in_two_halves():
    dev, held_out = load_queries("concept-dev"), load_queries("concept-held-out")
    assert len(dev) == len(held_out) == 24 and not {q.id for q in dev} & {q.id for q in held_out}
    assert all(q.expect and q.intent == "conceptual" for q in (*dev, *held_out))
    with pytest.raises(ValueError, match="no such set"):
        load_queries("concept")


def test_the_place_of_the_first_expected_section():
    query = SimpleNamespace(expect=("act:BNS:s101", "act:IPC:s300"))
    assert first_hit(query, result(["act:BNS:s1", "act:IPC:s300", "act:BNS:s101"])) == 2
    assert first_hit(query, result(["sc:1:p4"])) is None and first_hit(SimpleNamespace(expect=()), result(["sc:1:p4"])) is None


def test_percentile():
    assert percentile([5.0, 1.0, 3.0], 50) == 3.0
    assert percentile([1.0, 2.0], 95) == 2.0


def test_a_console_that_cannot_print_hindi_does_not_stop_the_run(monkeypatch):
    """The title of Report No. 262 has its name in Hindi; the Windows console often knows only cp1252."""
    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252", write_through=True)
    monkeypatch.setattr(sys, "stdout", console)

    async def fake_run(settings, queries, *, repeat):
        print("The Death Penalty (\u092e\u0943\u0924\u094d\u092f\u0941)")
        return [], {}
    monkeypatch.setattr(smoke, "run", fake_run)
    monkeypatch.setattr(smoke, "get_settings", lambda: None)
    assert smoke.main(["--only", "none"]) == 0
    assert b"The Death Penalty (" in console.buffer.getvalue()
