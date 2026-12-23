"""The pictures: what is drawn, from which rows. How they look has to be judged by eye."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from bharat_law.benchmarks.ann import filters, plots, qdrant_sweep
from bharat_law.benchmarks.ann.measure import append


def table(folder: Path, module: Any, *rows: dict[str, Any]) -> None:
    empty = {"stamp": "now", "recall10": 0.96, "p95_ms": 3.0, "limit": 10, "points": 300_000}
    for row in rows:
        append(folder / module.TABLE, {column: {**empty, **row}.get(column) for column in module.COLUMNS})


@pytest.fixture
def plt() -> Any:
    pytest.importorskip("matplotlib")
    return plots._pyplot()


def lines(axis: Any) -> dict[str, list[float]]:
    """label -> recall of its points, from left to right. Without the line of the floor."""
    return {line.get_label(): list(line.get_ydata()) for line in axis.lines if not line.get_label().startswith("_")}


def test_only_rows_of_this_corpus_are_read(tmp_path) -> None:
    table(tmp_path, qdrant_sweep, {"m": 8}, {"m": 16, "stamp": "before T4"})
    assert [row["m"] for row in plots.read(tmp_path / "qdrant.csv", "now")] == ["8"]
    assert plots.read(tmp_path / "none.csv", "now") == []


def test_a_curve_runs_from_fast_to_slow(plt) -> None:
    rows = [{"kind": "hnsw", "m": "16", "nlist": "", "code_bytes": "", "rescore": "", "limit": limit, "points": "300000", "recall10": recall, "p95_ms": ms}
            for limit, recall, ms in (("10", "0.99", "2.5"), ("10", "0.90", "0.4"), ("50", "0.5", "9"))]
    graph, cells, codes = plots.families(plt, rows).axes
    assert lines(graph) == {"m 16": [0.90, 0.99]}
    assert lines(cells) == lines(codes) == {}


def test_every_kind_of_copy_has_its_panel(plt) -> None:
    row = {"points": "300000", "limit": "50", "build_s": "90", "p95_ms": "3", "rescore": "", "oversampling": ""}
    rows = [{**row, "quantization": "none", "ram_mb": "480", "recall10": "0.99"},
            {**row, "quantization": "int8", "ram_mb": "140", "recall10": "0.93", "rescore": "False"},
            {**row, "quantization": "int8", "ram_mb": "140", "recall10": "0.98", "rescore": "True", "oversampling": "2.0"},
            {**row, "quantization": "int8", "ram_mb": "140", "recall10": "0.10", "build_s": ""}]  # the live collection was not built here
    first, second = plots.quantization(plt, rows, "300000").axes
    assert (first.get_title(loc="left"), second.get_title(loc="left")) == ("originals, 480 MB", "int8, 140 MB")
    assert lines(second) == {"copy only": [0.93], "rescored, × 2": [0.98]}


def test_only_pictures_with_rows_are_made(plt, tmp_path) -> None:
    table(tmp_path, qdrant_sweep, *({"m": m, "ef_construct": 128, "quantization": "none", "hnsw_ef": 128, "payload": False, "build_s": 60 + m, "ram_mb": 480 + m} for m in (8, 16)))
    table(tmp_path, filters, *({"collection": "chunks_v1", "way": way, "share": share} for way in filters.WAYS for share in (0.001, 0.1, 1)))
    assert [path.name for path in plots.draw(tmp_path, "now")] == ["graph.png", "filters_chunks_v1.png"]
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in tmp_path.glob("*.png"))
    assert plots.draw(tmp_path, "another corpus") == []


def test_without_matplotlib_it_says_what_to_install(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "matplotlib", None)
    with pytest.raises(RuntimeError, match=r"\[bench\]"):
        plots._pyplot()
