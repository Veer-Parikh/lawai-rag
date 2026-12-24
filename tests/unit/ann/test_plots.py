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
    return {line.get_label(): list(line.get_ydata()) for line in axis.lines if not line.get_label().startswith(("_", "floor"))}


def test_only_rows_of_this_corpus_are_read(tmp_path) -> None:
    table(tmp_path, qdrant_sweep, {"m": 8}, {"m": 16, "stamp": "before T4"})
    assert [row["m"] for row in plots.read(tmp_path / "qdrant.csv", "now")] == ["8"]
    assert plots.read(tmp_path / "none.csv", "now") == []


def test_a_curve_follows_the_effort(plt) -> None:
    """Not the time: two efforts can take the same time, and noise would tie the curve in knots."""
    rows = [{"kind": "hnsw", "m": "16", "nlist": "", "code_bytes": "", "rescore": "", "limit": limit, "points": "300000", "effort": effort, "recall10": recall, "p95_ms": ms}
            for limit, effort, recall, ms in (("10", "128", "0.99", "2.5"), ("10", "32", "0.80", "0.5"), ("10", "64", "0.90", "0.4"), ("50", "32", "0.5", "9"))]
    graph, cells, codes = plots.families(plt, rows).axes
    assert lines(graph) == {"m 16": [0.80, 0.90, 0.99]}
    assert lines(cells) == lines(codes) == {}


COPIES = {"points": "300000", "limit": "50", "build_s": "90", "hnsw_ef": "128", "rescore": "", "oversampling": "", "m": "32", "ef_construct": "256"}


def test_every_kind_of_copy_has_its_panel(plt) -> None:
    rows = [{**COPIES, "quantization": "none", "ram_mb": "480", "recall10": "0.99"},
            {**COPIES, "quantization": "none", "ram_mb": "470", "recall10": "0.20", "m": "8"},  # another graph
            {**COPIES, "quantization": "turbo4", "ram_mb": "80", "recall10": "0.97", "rescore": "True", "oversampling": "1.0"},
            {**COPIES, "quantization": "int8", "ram_mb": "140", "recall10": "0.93", "rescore": "False"},
            {**COPIES, "quantization": "int8", "ram_mb": "140", "recall10": "0.98", "rescore": "True", "oversampling": "2.0"},
            {**COPIES, "quantization": "int8", "ram_mb": "140", "recall10": "0.10", "build_s": ""}]  # the live collection was not built here
    first, second = plots.quantization(plt, rows, "300000").axes
    assert (first.get_title(loc="left"), second.get_title(loc="left")) == ("int8, 140 MB", "turbo4, 80 MB")
    assert lines(first) == {"originals, m 32": [0.99], "copy only": [0.93], "rescored, × 2": [0.98]}


def test_without_originals_on_the_same_graph_the_index_in_use_is_shown(plt) -> None:
    rows = [{**COPIES, "quantization": "none", "ram_mb": "2900", "recall10": "0.89", "m": "16", "ef_construct": "128", "build_s": ""},
            {**COPIES, "quantization": "turbo4", "ram_mb": "480", "recall10": "0.96", "rescore": "True", "oversampling": "2.0"}]
    [only] = plots.quantization(plt, rows, "300000").axes
    assert lines(only) == {"originals, m 16": [0.89], "rescored, × 2": [0.96]}


def test_only_pictures_with_rows_are_made(plt, tmp_path) -> None:
    table(tmp_path, qdrant_sweep, *({"m": m, "ef_construct": 128, "quantization": "none", "hnsw_ef": 128, "payload": False, "build_s": 60 + m, "ram_mb": 480 + m} for m in (8, 16)))
    index = {"collection": "chunks_v1", "m": 16, "quantization": "none", "hnsw_ef": 128}
    table(tmp_path, filters, *({**index, "way": way, "share": share} for way in filters.WAYS for share in (0.001, 0.1, 1)))
    assert [path.name for path in plots.draw(tmp_path, "now")] == ["graph.png", "filters_live_m16_none_128.png"]
    assert all(path.read_bytes().startswith(b"\x89PNG") for path in tmp_path.glob("*.png"))
    assert plots.draw(tmp_path, "another corpus") == []


def test_the_collection_in_use_has_a_picture_for_each_configuration(plt, tmp_path) -> None:
    """Its name stays the same when its graph is changed. One line through both would show nothing."""
    before, after = {"m": 16, "quantization": "none", "hnsw_ef": 128}, {"m": 32, "quantization": "turbo4", "hnsw_ef": 256}
    table(tmp_path, filters, *({"collection": "chunks_v1", **index, "way": "before", "share": share} for index in (before, after) for share in (0.1, 1)))
    table(tmp_path, filters, *({"collection": "ann_9_m32_turbo4", **after, "way": "before", "share": share} for share in (0.1, 1)))
    assert [path.name for path in plots.draw(tmp_path, "now")] == ["filters_build_m32_turbo4_256.png", "filters_live_m16_none_128.png", "filters_live_m32_turbo4_256.png"]


def test_without_matplotlib_it_says_what_to_install(monkeypatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "matplotlib", None)
    with pytest.raises(RuntimeError, match=r"\[bench\]"):
        plots._pyplot()
