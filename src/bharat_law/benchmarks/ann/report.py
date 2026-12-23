"""Which configuration wins, from the rows of the study."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

FLOOR = 0.95  # recall@10 against exact search, the target of the revamp spec
LIMIT = 50  # results the search asks for (retrieval.per_search)


def choose(rows: Iterable[Mapping[str, str]], *, stamp: str, points: int, floor: float = FLOOR, limit: int = LIMIT) -> list[Mapping[str, str]]:
    """What reaches the floor for both kinds of queries, cheapest first: least memory, then the lowest p95.

    Only rows that were measured the way the search would use them: this corpus and these queries, all points, with payload, and with its limit.
    """
    wanted = {"stamp": stamp, "points": str(points), "payload": "True", "limit": str(limit)}
    recalls = ("recall10", "recall10_question", "recall10_passage")
    good = [row for row in rows if all(row[column] == value for column, value in wanted.items()) and all(float(row[column]) >= floor for column in recalls)]
    return sorted(good, key=lambda row: (float(row["ram_mb"]), float(row["p95_ms"])))
