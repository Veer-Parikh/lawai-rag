"""What a filter costs: searching inside it, against searching everywhere and filtering the results.

``before`` is what our search does: Qdrant follows only points that fit. ``acorn`` also looks at the neighbours of neighbours when many of them do not fit; Qdrant leaves that out when a
filter keeps more than 40 % of the points. ``after`` asks for more results and throws the others away. Every single result is checked against the filter.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import models

from bharat_law.benchmarks.ann.corpus import FILTERS, Corpus
from bharat_law.benchmarks.ann.measure import (
    RESULTS,
    Questions,
    Search,
    append,
    exact,
    finished,
    measure,
    written,
)
from bharat_law.benchmarks.ann.quantization import Knobs
from bharat_law.core.logging import get_logger
from bharat_law.retrieval.filters import build_filter

logger = get_logger(__name__)

INDEX = ("stamp", "server", "collection", "points", "m", "ef_construct", "quantization", "segments", "payload", "originals")  # what is searched
KNOBS = ("hnsw_ef", "rescore", "oversampling", "limit")

TABLE = "filters.csv"
COLUMNS = (*INDEX, "filter", "kept", "share", "way", *KNOBS, *RESULTS)
SAME = ("stamp", "server", "collection", "m", "ef_construct", "quantization", "originals")  # not the name alone: the live collection keeps it when its index changes
KEY = (*SAME, "filter", "way", *KNOBS)  # what makes a row a different measurement
WAYS = ("before", "acorn", "after")
SearchWith = Callable[[models.SearchParams, models.Filter | None], Search]


class FilterLeak(RuntimeError):
    """A result does not fit the filter. In the product that would be a wrong Act, or a repealed one."""


def inside(search_with: SearchWith, corpus: Corpus, params: models.SearchParams, name: str) -> Search:
    """A search inside one of FILTERS."""
    search, mask = search_with(params, build_filter(FILTERS[name])), corpus.masks[name]

    def checked(query: np.ndarray, limit: int) -> list[int]:
        rows = list(search(query, limit))
        if not mask[rows].all():
            raise FilterLeak(f"a result does not fit the filter {name!r}")
        return rows

    return checked


def _afterwards(search: Search, mask: np.ndarray, factor: int) -> Search:
    def filtered(query: np.ndarray, limit: int) -> list[int]:
        return [row for row in search(query, limit * factor) if mask[row]][:limit]

    return filtered


def missing(base: dict[str, Any], knobs: Knobs, limit: int, out: Path) -> list[tuple[str, str]]:
    """The filters and ways that were not measured yet."""
    done, same = finished(out / TABLE, KEY), {**base, **asdict(knobs), "limit": limit}
    return [(name, way) for name in FILTERS for way in WAYS if written({**same, "filter": name, "way": way}[column] for column in KEY) not in done]


def filter_rows(search_with: SearchWith, corpus: Corpus, questions: Questions, knobs: Knobs, *, limit: int,
                factor: int, base: dict[str, Any], out: Path) -> None:
    """``factor``: how many times ``limit`` results are asked for when the filter comes afterwards."""
    truth, truth_of = None, ""
    for name, way in missing(base, knobs, limit, out):
        mask = corpus.masks[name]
        if truth is None or truth_of != name:
            truth, truth_of = exact(corpus.vectors, questions.vectors, limit, rows=np.flatnonzero(mask)), name
        params = knobs.params(acorn=way == "acorn")
        if way == "after":
            search = _afterwards(search_with(params, None), mask, factor)
        else:
            search = inside(search_with, corpus, params, name)
        kept = int(mask.sum())
        result = measure(search, corpus.vectors, questions, truth, limit)
        append(out / TABLE, {**base, "filter": name, "kept": kept, "share": round(kept / len(corpus), 4), "way": way, **asdict(knobs), "limit": limit, **result})
        logger.info("filter %s, %s: recall@10 %.3f, p95 %.1f ms", name, way, result["recall10"], result["p95_ms"])
