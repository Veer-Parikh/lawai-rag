"""Which configuration wins, from the rows of the study."""
from __future__ import annotations

from collections.abc import Iterable, Mapping

FLOOR = 0.95  # recall@10 against exact search, the target of the revamp spec
LIMIT = 50  # results the search asks for (retrieval.per_search)
_ALIKE = 1.02  # memory that differs by less is the same: no two builds of a graph have exactly the same links


def choose(rows: Iterable[Mapping[str, str]], *, stamp: str, points: int, floor: float = FLOOR, limit: int = LIMIT) -> list[Mapping[str, str]]:
    """What reaches the floor for both kinds of queries and among the Acts, cheapest first: least memory, then the lowest p95.

    Only rows that were measured the way the search would use them: this corpus and these queries, all points, with payload, and with its limit.
    """
    wanted = {"stamp": stamp, "points": str(points), "payload": "True", "limit": str(limit)}
    recalls = ("recall10", "recall10_question", "recall10_passage", "recall10_acts")
    good = [row for row in rows if all(row[column] == value for column, value in wanted.items()) and all(float(row[column]) >= floor for column in recalls)]
    rest, ranked = sorted(good, key=lambda row: float(row["ram_mb"])), []
    while rest:
        alike = [row for row in rest if float(row["ram_mb"]) <= _ALIKE * float(rest[0]["ram_mb"])]
        ranked += sorted(alike, key=lambda row: float(row["p95_ms"]))
        rest = rest[len(alike):]
    return ranked
