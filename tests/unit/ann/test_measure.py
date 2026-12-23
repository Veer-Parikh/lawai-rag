"""Every index of the study is judged by these functions, so they are tested on cases small enough to check by hand."""
from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from bharat_law.benchmarks.ann.measure import RESULTS, Questions, append, exact, finished, measure, recall

RNG = np.random.default_rng(3)
QUERY = np.array([1.0, 0.0], dtype=np.float32)


def unit(rows: int, dim: int = 8) -> np.ndarray:
    vectors = RNG.normal(size=(rows, dim)).astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def on_a_line(*scores: float) -> np.ndarray:
    """Vectors whose score with the query (1, 0) is the number given."""
    return np.array([[s, np.sqrt(1 - s * s)] for s in scores], dtype=np.float32)


# -- exact neighbours -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("block", [7, 50, 1000])
def test_exact_equals_a_full_sort_whatever_the_block_size(block: int) -> None:
    matrix, queries = unit(300), unit(5)
    truth = exact(matrix, queries, 10, block=block)
    for q, rows, scores in zip(queries, truth.rows, truth.scores, strict=True):
        everything = matrix @ q
        assert rows.tolist() == np.argsort(-everything)[:10].tolist()
        assert np.allclose(scores, np.sort(everything)[::-1][:10])


@pytest.mark.parametrize("block", [1, 3, 100])
def test_exact_on_a_part_ignores_other_rows(block: int) -> None:
    matrix = on_a_line(0.9, 0.8, 0.7, 0.6, 0.5)
    truth = exact(matrix, QUERY[None], 2, rows=np.array([1, 3, 4]), block=block)
    assert truth.rows.tolist() == [[1, 3]]


def test_exact_with_fewer_points_than_k_leaves_the_rest_empty() -> None:
    truth = exact(on_a_line(0.9, 0.8), QUERY[None], 4)
    assert truth.rows.tolist() == [[0, 1, -1, -1]]
    assert np.isneginf(truth.scores[0, 2:]).all()


# -- recall -----------------------------------------------------------------------------------------------------------
def score(matrix: np.ndarray, found: list[int], k: int, rows: np.ndarray | None = None) -> float:
    return recall(matrix, QUERY, found, exact(matrix, QUERY[None], k, rows=rows).scores[0], k)


def test_recall_is_the_share_of_true_neighbours_found() -> None:
    matrix = on_a_line(0.9, 0.8, 0.7, 0.6, 0.5)
    assert score(matrix, [0, 1, 2, 3], 4) == 1.0
    assert score(matrix, [3, 0, 2, 1], 4) == 1.0  # the order does not matter
    assert score(matrix, [0, 1, 2, 4], 4) == 0.75
    assert score(matrix, [], 4) == 0.0


def test_a_twin_of_the_last_neighbour_counts() -> None:
    assert score(on_a_line(0.9, 0.8, 0.8, 0.8), [0, 3], 2) == 1.0


def test_extra_twins_do_not_hide_a_missed_neighbour() -> None:
    matrix = on_a_line(0.9, 0.8, 0.5, 0.5, 0.5)
    assert score(matrix, [0, 2, 3], 3) == pytest.approx(2 / 3)  # 0.8 is missing, although three results score 0.5 or more


def test_recall_with_fewer_points_than_k() -> None:
    matrix = on_a_line(0.9, 0.8, 0.7)
    assert score(matrix, [0, 1, 2], 10) == 1.0
    assert score(matrix, [0, 2], 10) == pytest.approx(2 / 3)


def test_nothing_to_find_is_recall_one() -> None:
    assert score(on_a_line(0.9), [], 10, rows=np.array([], dtype=np.int64)) == 1.0


def test_the_same_row_twice_counts_once() -> None:
    assert score(on_a_line(0.9, 0.9, 0.8), [0, 0, 2], 3) == pytest.approx(2 / 3)


def test_only_the_first_k_results_count() -> None:
    assert score(on_a_line(0.9, 0.8, 0.7), [2, 1, 0], 2) == 0.5  # rows 2 and 1


def test_a_result_better_than_the_truth_is_an_error() -> None:
    """It lies outside the filter, or the truth belongs to other vectors. Recall would look perfect."""
    with pytest.raises(ValueError, match="better than the exact"):
        score(on_a_line(0.9, 0.8), [0], 1, rows=np.array([1]))


# -- one measured row -------------------------------------------------------------------------------------------------
def questions(count: int, passages: int = 0) -> Questions:
    groups = np.array(["question"] * (count - passages) + ["passage"] * passages)
    return Questions([f"q{n}" for n in range(count)], groups, unit(count))


def test_recall_is_reported_for_each_kind_of_query() -> None:
    matrix, asked = unit(80), questions(12, passages=4)
    truth = exact(matrix, asked.vectors, 20)
    known = {q.tobytes(): (rows, group) for q, rows, group in zip(asked.vectors, truth.rows, asked.groups, strict=True)}

    def search(query: np.ndarray, limit: int) -> list[int]:
        rows, group = known[query.tobytes()]
        return (rows[:limit] if group == "passage" else rows[5:limit]).tolist()  # a question misses the first five

    row = measure(search, matrix, asked, truth, 20, clients=2, passes=1)
    assert tuple(row) == RESULTS
    assert row["recall10"] == pytest.approx((4 * 1.0 + 8 * 0.5) / 12, abs=1e-4)
    assert (row["recall10_question"], row["recall10_passage"]) == (0.5, 1.0)
    assert row["recall_limit"] == pytest.approx((4 * 1.0 + 8 * 0.75) / 12, abs=1e-4)  # 15 of 20
    assert row["returned"] == pytest.approx((4 * 20 + 8 * 15) / 12, abs=0.1)


def test_a_kind_without_queries_has_no_recall() -> None:
    matrix, asked = unit(30), questions(3)
    truth = exact(matrix, asked.vectors, 10)
    row = measure(lambda q, limit: truth.rows[0].tolist(), matrix, asked, truth, 10, clients=1, passes=1)
    assert math.isnan(row["recall10_passage"])


def test_throughput_is_measured_with_every_client_at_once() -> None:
    matrix, asked = unit(50), questions(12)
    truth = exact(matrix, asked.vectors, 10)
    together = threading.Barrier(3, timeout=5)  # passes only when three searches run at the same moment
    main, others = threading.get_ident(), []

    def search(query: np.ndarray, limit: int) -> list[int]:
        if threading.get_ident() != main:
            together.wait()
            others.append(query)
        return []

    row = measure(search, matrix, asked, truth, 10, clients=3, passes=2)
    assert len(others) == 2 * 12  # every pass: once through the queries takes only a fraction of a second
    assert row["recall10"] == 0.0
    assert 0 <= row["p50_ms"] <= row["p95_ms"]
    assert row["qps"] > 0


def test_the_first_pass_has_its_own_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The index may still have to come from the disk. That is worth knowing, but it is not the usual speed."""
    matrix, asked = unit(20), questions(4)
    truth, now, seen = exact(matrix, asked.vectors, 10), [0.0], set()
    monkeypatch.setattr(time, "perf_counter", lambda: now[0])

    def search(query: np.ndarray, limit: int) -> list[int]:
        now[0] += 0.002 if query.tobytes() in seen else 0.030
        seen.add(query.tobytes())
        return []

    row = measure(search, matrix, asked, truth, 10, clients=1, passes=2)
    assert (row["first_p95_ms"], row["p50_ms"], row["p95_ms"], row["qps"]) == (30.0, 2.0, 2.0, 500.0)


def test_an_error_in_a_search_is_not_hidden() -> None:
    matrix, asked = unit(20), questions(4)

    def search(query: np.ndarray, limit: int) -> list[int]:
        raise ConnectionError("gone")

    with pytest.raises(ConnectionError):
        measure(search, matrix, asked, exact(matrix, asked.vectors, 10), 10)


# -- the table ----------------------------------------------------------------------------------------------------------
def test_rows_are_appended_and_a_second_run_sees_them(tmp_path: Path) -> None:
    path = tmp_path / "reports" / "grid.csv"
    assert finished(path, ("m", "rescore")) == set()
    append(path, {"m": 8, "rescore": None, "recall": 0.91})
    append(path, {"m": 16, "rescore": True, "recall": 0.95})
    assert path.read_text(encoding="utf-8").splitlines() == ["m,rescore,recall", "8,,0.91", "16,True,0.95"]
    assert finished(path, ("m", "rescore")) == {("8", ""), ("16", "True")}


def test_other_columns_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "grid.csv"
    append(path, {"m": 8, "recall": 0.91})
    with pytest.raises(ValueError, match="columns"):
        append(path, {"m": 8, "recall": 0.91, "p95_ms": 3})
