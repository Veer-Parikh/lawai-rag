"""Recall, latency and throughput, measured the same way for every index.

An index gets a vector and returns row numbers of the matrix. Its own scores are not used: a quantized index reports approximate ones. Recall compares the
exact scores of what it returned with those of the true neighbours, so of two passages with the same text either one is right.
"""
from __future__ import annotations

import csv
import hashlib
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bharat_law.benchmarks.smoke import percentile

GROUPS = ("question", "passage")  # our own questions, and sentences from the corpus: those are easier to find
RESULTS = ("recall10", *(f"recall10_{group}" for group in GROUPS), "recall_limit", "returned", "first_p95_ms", "p50_ms", "p95_ms", "qps")  # of `measure`
TOLERANCE = 1e-5  # float32 sums differ in the last digits, depending on the order of the additions
Search = Callable[[np.ndarray, int], Sequence[int]]


@dataclass(frozen=True)
class Questions:
    texts: list[str]
    groups: np.ndarray  # one of GROUPS for each query
    vectors: np.ndarray  # (queries, dim), unit length


def run_stamp(corpus: str, questions: Questions) -> str:
    """Only rows with the same stamp can be compared: the same points, vectors and filters (the stamp of the corpus), and the same queries."""
    return f"{corpus}-{hashlib.sha256(repr(questions.texts).encode()).hexdigest()[:4]}"


@dataclass(frozen=True)
class Truth:
    rows: np.ndarray  # (queries, k), best first; -1 where there are fewer points
    scores: np.ndarray  # the same shape; -inf there


def exact(matrix: np.ndarray, queries: np.ndarray, k: int, *, rows: np.ndarray | None = None, block: int = 65_536) -> Truth:
    """The ``k`` best rows for every query, by comparing it with all of them (or with ``rows`` only)."""
    total = len(matrix) if rows is None else len(rows)
    best = np.full((len(queries), k), -np.inf, dtype=np.float32)
    where = np.full((len(queries), k), -1, dtype=np.int64)
    for start in range(0, total, block):
        numbers = np.arange(start, min(start + block, total)) if rows is None else rows[start:start + block]
        scores = queries @ (matrix[start:start + block] if rows is None else matrix[numbers]).T
        top = np.argpartition(scores, -min(k, len(numbers)), axis=1)[:, -k:]
        best = np.concatenate([best, np.take_along_axis(scores, top, axis=1)], axis=1)
        where = np.concatenate([where, numbers[top]], axis=1)
        order = np.argsort(-best, axis=1, kind="stable")[:, :k]
        best, where = np.take_along_axis(best, order, axis=1), np.take_along_axis(where, order, axis=1)
    return Truth(where, best)


def recall(matrix: np.ndarray, query: np.ndarray, found: Sequence[int], truth_scores: np.ndarray, k: int) -> float:
    """The share of the ``k`` best scores that ``found`` reaches, each one used once."""
    wanted = truth_scores[:k][np.isfinite(truth_scores[:k])]
    if not len(wanted):
        return 1.0
    rows = list(dict.fromkeys(int(row) for row in found[:k]))
    hits = position = 0
    for score in sorted((matrix[rows] @ query).tolist(), reverse=True) if rows else ():
        while position < len(wanted) and wanted[position] > score + TOLERANCE:
            position += 1  # this neighbour was missed
        if position == len(wanted):
            break
        if score > wanted[position] + TOLERANCE:
            raise ValueError("a result is better than the exact neighbours: it lies outside the filter, or the truth is of other vectors")
        hits, position = hits + 1, position + 1
    return hits / len(wanted)


def recalls(matrix: np.ndarray, questions: Questions, found: Sequence[Sequence[int]], truth: Truth, k: int) -> np.ndarray:
    """``recall`` for every query."""
    return np.array([recall(matrix, query, rows, scores, k) for query, rows, scores in zip(questions.vectors, found, truth.scores, strict=True)])


def measure(search: Search, matrix: np.ndarray, questions: Questions, truth: Truth, limit: int, *, clients: int = 8, passes: int = 3) -> dict[str, float]:
    """One row of results: recall, the time of single searches one after the other, and the throughput with ``clients`` at the same time."""

    def timed(query: np.ndarray) -> tuple[float, Sequence[int]]:
        started = time.perf_counter()
        found = search(query, limit)
        return (time.perf_counter() - started) * 1000, found

    first = [timed(query) for query in questions.vectors]
    found = [rows for _, rows in first]
    at_10, at_limit = (recalls(matrix, questions, found, truth, k) for k in (10, limit))
    by_group = {group: at_10[questions.groups == group] for group in GROUPS}
    again = [query for _ in range(passes) for query in questions.vectors]
    times = [timed(query)[0] for query in again]
    with ThreadPoolExecutor(clients) as pool:
        started = time.perf_counter()
        list(pool.map(timed, again))
        elapsed = time.perf_counter() - started
    return {
        "recall10": round(float(at_10.mean()), 4),
        **{f"recall10_{group}": round(float(values.mean()), 4) if len(values) else float("nan") for group, values in by_group.items()},
        "recall_limit": round(float(at_limit.mean()), 4),
        "returned": round(float(np.mean([len(rows) for rows in found])), 1),
        "first_p95_ms": round(percentile([ms for ms, _ in first], 95), 2),
        "p50_ms": round(percentile(times, 50), 2),
        "p95_ms": round(percentile(times, 95), 2),
        "qps": round(len(again) / elapsed, 1),
    }


def written(values: Iterable[Any]) -> tuple[str, ...]:
    """The values as they stand in the CSV file."""
    return tuple("" if value is None else str(value) for value in values)


def ready(path: Path, columns: Iterable[str]) -> None:
    """Fails if a row with these columns could not be written, for example because another program shows the table. To be called before a long build."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with path.open("r+", encoding="utf-8", newline="") as file:
            there = next(csv.reader(file))
        if there != list(columns):
            raise ValueError(f"{path} has the columns {there}, not {list(columns)}: choose another folder with --out")


def append(path: Path, row: Mapping[str, Any]) -> None:
    """One finished measurement per line, written at once, so that a study that was cut short can go on."""
    ready(path, row)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        if new:
            writer.writerow(row)
        writer.writerow(written(row.values()))


def finished(path: Path, columns: Sequence[str]) -> set[tuple[str, ...]]:
    """The values of ``columns`` in every line that is already there, to compare with :func:`written`."""
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as file:
        return {tuple(line[c] for c in columns) for line in csv.DictReader(file)}
