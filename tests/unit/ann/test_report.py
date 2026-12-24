"""Which configuration wins. Only rows that were measured as the search would use them may decide."""
from __future__ import annotations

import pytest

from bharat_law.benchmarks.ann.corpus import ACTS, FILTERS
from bharat_law.benchmarks.ann.report import LIMIT, choose
from bharat_law.core.config import Settings
from bharat_law.retrieval.orchestrator import _acts_only
from bharat_law.retrieval.types import SearchFilters


def row(**changed) -> dict[str, str]:
    """A line of qdrant.csv, as it is read from the file."""
    values = {"stamp": "new", "collection": "ann_x", "points": 1000, "payload": True, "limit": 50, "recall10": 0.97, "recall10_question": 0.96,
              "recall10_passage": 0.98, "recall10_acts": 0.97, "ram_mb": 500.0, "p95_ms": 5.0, **changed}
    return {column: str(value) for column, value in values.items()}


def names(*rows: dict[str, str]) -> list[str]:
    return [r["collection"] for r in choose(rows, stamp="new", points=1000)]


def test_the_cheapest_row_above_the_floor_wins() -> None:
    """The least memory first, and the faster one of two with the same memory. The file holds text: "10.0" would come before "9.0"."""
    rows = [row(collection="large", ram_mb=2400.0, p95_ms=1.0), row(collection="slow", ram_mb=720.5, p95_ms=10.0), row(collection="fast", ram_mb=720.5, p95_ms=9.0),
            row(collection="poor", ram_mb=230.0, recall10=0.93)]
    assert names(*rows) == ["fast", "slow", "large"]


def test_memory_that_differs_by_a_few_links_does_not_decide() -> None:
    """No two builds of a graph have exactly the same links. Then the faster one wins; a graph with half the links is really smaller."""
    rows = [row(collection="slow", ram_mb=713.1, p95_ms=9.0), row(collection="fast", ram_mb=713.2, p95_ms=3.0), row(collection="half the links", ram_mb=629.0, p95_ms=20.0)]
    assert names(*rows) == ["half the links", "fast", "slow"]


def test_the_decision_is_made_for_what_the_search_asks() -> None:
    """50 results, once from everything and once from the Acts only."""
    assert LIMIT == Settings(_env_file=None).retrieval.per_search
    assert FILTERS[ACTS] == _acts_only(SearchFilters())


def test_the_floor_itself_is_enough() -> None:
    assert names(row(recall10=0.95, recall10_question=0.95, recall10_passage=0.95)) == ["ann_x"]


@pytest.mark.parametrize("changed", [
    pytest.param({"recall10": 0.96, "recall10_question": 0.93}, id="passes only because of the sentences"),
    pytest.param({"recall10": 0.96, "recall10_passage": 0.94}, id="passes only because of our questions"),
    pytest.param({"recall10_acts": 0.94}, id="too poor when the search looks only for Acts"),
    pytest.param({"points": 300}, id="a part of the corpus, where recall is higher"),
    pytest.param({"stamp": "old"}, id="measured before the corpus or the queries changed"),
    pytest.param({"payload": False}, id="without the payload indexes, which add links"),
    pytest.param({"limit": 10}, id="another number of results than the search asks for"),
])
def test_what_does_not_decide(changed) -> None:
    assert names(row(**changed), row(collection="good")) == ["good"]
