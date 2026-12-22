from __future__ import annotations

from types import SimpleNamespace

from bharat_law.benchmarks.smoke import failures, load_queries, percentile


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


def test_percentile():
    assert percentile([5.0, 1.0, 3.0], 50) == 3.0
    assert percentile([1.0, 2.0], 95) == 2.0
