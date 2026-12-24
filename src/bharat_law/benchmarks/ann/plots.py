"""Pictures of the study, drawn from the tables in reports/ann: how recall is paid for with time, memory and building.

matplotlib is part of the optional extra: ``pip install -e ".[bench]"``.
"""
from __future__ import annotations

import csv
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from bharat_law.benchmarks.ann import faiss_families, filters, qdrant_sweep
from bharat_law.benchmarks.ann.report import FLOOR, LIMIT

Row = dict[str, str]
_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600")  # in this order: neighbours stay apart for colour-blind readers too
_INK, _MUTED, _GRID, _PAPER = "#191919", "#666666", "#e6e6e6", "#ffffff"
_EFFORT = "128"  # hnsw_ef of the search, where a picture shows one row per build
_WAYS = {"before": "while searching", "acorn": "while searching, ACORN", "after": "afterwards"}


def _pyplot() -> Any:
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError('matplotlib is not installed: pip install -e ".[bench]"') from exc
    matplotlib.use("Agg")  # no window
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "text.color": _INK, "axes.labelcolor": _MUTED, "xtick.color": _MUTED, "ytick.color": _MUTED, "axes.edgecolor": _GRID,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": _GRID, "grid.linewidth": 0.8,
                         "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6.5, "savefig.dpi": 150})
    return plt


def read(path: Path, stamp: str) -> list[Row]:
    """Only rows of this corpus and these queries: others cannot be compared."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return [row for row in csv.DictReader(file) if row["stamp"] == stamp]


def _line(axis: Any, rows: Iterable[Row], label: str, colour: str, *, x: str, by: str, y: str = "recall10", dashed: bool = False) -> None:
    """Joined in the order of what was varied (``by``). Two efforts can take the same time, and noise would tie the curve in knots."""
    points = [(float(row[x]), float(row[y])) for row in sorted(rows, key=lambda row: float(row[by] or 0))]
    if points:
        axis.plot(*zip(*points, strict=True), label=label, color=colour, marker="o", markeredgecolor=_PAPER, markeredgewidth=1, linestyle="--" if dashed else "-")


def _floor(axis: Any, *, in_legend: bool = False) -> None:
    text = f"floor {FLOOR}"
    axis.axhline(FLOOR, color=_MUTED, linewidth=1.2, linestyle=(0, (6, 4)), zorder=1, label=text if in_legend else None)
    if not in_legend:
        axis.annotate(text, (0.01, FLOOR), xycoords=("axes fraction", "data"), xytext=(0, -10), textcoords="offset points", ha="left", color=_MUTED, fontsize=8)


def _panels(plt: Any, titles: Sequence[str], headline: str, *, xlabel: str, share_y: bool = True) -> tuple[Any, list[Any]]:
    figure, axes = plt.subplots(1, len(titles), figsize=(3.6 * len(titles) + 0.6, 3.9), sharey=share_y, squeeze=False, layout="constrained")
    figure.suptitle(headline, x=0.01, ha="left", fontsize=11, fontweight="bold")
    for axis, title in zip(axes[0], titles, strict=True):
        axis.set_title(title, loc="left", fontsize=9, color=_MUTED)
        axis.set_xlabel(xlabel)
    return figure, list(axes[0])


def _log(axis: Any, *, percent: bool = False) -> None:
    axis.set_xscale("log")
    axis.xaxis.set_major_formatter(lambda value, _: f"{100 * value:g}%" if percent else f"{value:g}")


def _legends(axes: Iterable[Any]) -> None:
    for axis in axes:
        if len(axis.get_legend_handles_labels()[0]) > 1:
            axis.legend(loc="lower right", fontsize=8)


def families(plt: Any, rows: list[Row]) -> Any | None:
    """FAISS: the graph, the cells, and the cells with shortened vectors."""
    rows = [row for row in rows if row["limit"] == "10"]
    if not rows:
        return None
    figure, axes = _panels(plt, ["Graph (HNSW)", "Cells (IVF)", "Cells, short codes (IVF-PQ)"], f"Recall against time, {int(rows[0]['points']):,} vectors, FAISS",
                           xlabel="p95 of one search, ms (log)")
    for axis in axes:
        _log(axis)
        _floor(axis)
        _line(axis, [row for row in rows if row["kind"] == "flat"], "compare all", _MUTED, x="p95_ms", by="effort")
    for kind, axis, column, unit in (("hnsw", axes[0], "m", "m {}"), ("ivf_flat", axes[1], "nlist", "{} cells"), ("ivf_pq", axes[2], "code_bytes", "{} bytes")):
        mine = [row for row in rows if row["kind"] == kind]
        for colour, value in zip(_COLOURS, sorted({row[column] for row in mine}, key=int), strict=False):
            same = [row for row in mine if row[column] == value]
            for rescored in sorted({row["rescore"] for row in same}):
                text = unit.format(value) + (", rescored" if rescored == "True" else "")
                _line(axis, [row for row in same if row["rescore"] == rescored], text, colour, x="p95_ms", by="effort", dashed=rescored == "False")
    axes[0].set_ylabel("recall@10")
    _legends(axes)
    return figure


def graphs(plt: Any, rows: list[Row]) -> Any | None:
    """Qdrant without a quantized copy: what a better graph costs when it is built, and what it takes in memory."""
    rows = [row for row in rows if (row["quantization"], row["hnsw_ef"], row["limit"], row["payload"]) == ("none", _EFFORT, "10", "False") and row["build_s"]]
    if not rows:
        return None
    figure, axes = _panels(plt, ["Time to build the graph, s", "Memory a search reads, MB"], f"What a better graph costs, {int(rows[0]['points']):,} vectors, hnsw_ef {_EFFORT}", xlabel="")
    for axis, column in zip(axes, ("build_s", "ram_mb"), strict=True):
        for colour, m in zip(_COLOURS, sorted({row["m"] for row in rows}, key=int), strict=False):
            same = [row for row in rows if row["m"] == m]
            _line(axis, same, f"m {m}", colour, x=column, by="ef_construct")
            for row in same if column == "build_s" else ():
                axis.annotate(row["ef_construct"], (float(row[column]), float(row["recall10"])), xytext=(7, -10), textcoords="offset points", ha="left", color=_MUTED, fontsize=7.5)
        _floor(axis)
    axes[0].set_ylabel("recall@10")
    axes[0].set_xlabel("the numbers are ef_construct")
    _legends(axes)
    return figure


def quantization(plt: Any, rows: list[Row], points: str) -> Any | None:
    """Qdrant, one panel for each kind of copy: how much of the loss reading the originals again brings back."""
    rows = [row for row in rows if (row["points"], row["limit"]) == (points, str(LIMIT))]
    copies = [row for row in rows if row["quantization"] != "none" and row["build_s"]]
    size = {row["quantization"]: float(row["ram_mb"]) for row in copies}
    if not size:
        return None
    kinds = sorted(size, key=lambda kind: -size[kind])
    originals = [row for row in rows if row["quantization"] == "none"]
    graph = {(row["m"], row["ef_construct"]) for row in copies}
    originals = [row for row in originals if (row["m"], row["ef_construct"]) in graph] or originals  # else the index in use, from before the study
    figure, axes = _panels(plt, [f"{kind}, {size[kind]:,.0f} MB" for kind in kinds], f"Small copies of the vectors, {int(points):,} points, {LIMIT} results asked for", xlabel="hnsw_ef (log)")
    for kind, axis in zip(kinds, axes, strict=True):
        _log(axis)
        axis.set_xticks(sorted({int(row["hnsw_ef"]) for row in rows}))
        axis.minorticks_off()
        _floor(axis, in_legend=True)
        for m in sorted({row["m"] for row in originals}):
            _line(axis, [row for row in originals if row["m"] == m], f"originals, m {m}", _MUTED, x="hnsw_ef", by="hnsw_ef")
        mine = [row for row in copies if row["quantization"] == kind]
        for colour, (rescore, times) in zip(_COLOURS, (("False", ""), ("True", "1.0"), ("True", "2.0"), ("True", "4.0")), strict=True):
            label = "copy only" if rescore == "False" else f"rescored, × {times[:1]}"
            _line(axis, [row for row in mine if (row["rescore"], row["oversampling"]) == (rescore, times)], label, colour, x="hnsw_ef", by="hnsw_ef")
    axes[0].set_ylabel("recall@10")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6, fontsize=8)  # below: the curves leave no corner free
    return figure


def _index(row: Row) -> tuple[str, ...]:
    """The name of the collection in use does not say which graph it had."""
    return "build" if row["collection"].startswith("ann_") else "live", f"m{row['m']}", row["quantization"], row["hnsw_ef"]


def selectivity(plt: Any, rows: list[Row], index: tuple[str, ...]) -> Any | None:
    """What a filter does to recall and time, from rare to common."""
    rows = [row for row in rows if _index(row) == index]
    if not rows:
        return None
    where, graph, copy, effort = index
    figure, axes = _panels(plt, ["recall@10", "p95, ms"], f"Searching inside a filter, {'index in use' if where == 'live' else 'build of the study'}: {graph}, copy {copy}, hnsw_ef {effort}", xlabel="share of the points that the filter keeps (log)", share_y=False)
    for axis, column in zip(axes, ("recall10", "p95_ms"), strict=True):
        _log(axis, percent=True)
        for colour, (way, label) in zip(_COLOURS, _WAYS.items(), strict=False):
            _line(axis, [row for row in rows if row["way"] == way], label, colour, x="share", by="share", y=column)
    _floor(axes[0])
    axes[1].set_ylim(bottom=0)
    _legends(axes[:1])
    return figure


def draw(folder: Path, stamp: str) -> list[Path]:
    """All pictures there are rows for."""
    plt = _pyplot()
    builds, inside = read(folder / qdrant_sweep.TABLE, stamp), read(folder / filters.TABLE, stamp)
    wanted: list[tuple[str, Callable[[], Any | None]]] = [
        ("families", lambda: families(plt, read(folder / faiss_families.TABLE, stamp))),
        ("graph", lambda: graphs(plt, builds)),
        *((f"quantization_{points}", lambda points=points: quantization(plt, builds, points)) for points in sorted({row["points"] for row in builds}, key=int)),
        *((f"filters_{'_'.join(index)}", lambda index=index: selectivity(plt, inside, index)) for index in sorted({_index(row) for row in inside})),
    ]
    made = []
    for name, picture in wanted:
        figure = picture()
        if figure is not None:
            figure.savefig(folder / f"{name}.png", facecolor=_PAPER)
            plt.close(figure)
            made.append(folder / f"{name}.png")
    return made
