"""The commands, from the export to the decision, with an in-memory Qdrant."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from bharat_law.benchmarks.ann import __main__ as command
from bharat_law.benchmarks.ann.corpus import load, study_dir
from bharat_law.benchmarks.ann.faiss_families import GRID
from bharat_law.benchmarks.ann.sample import load_questions
from tests.unit.ann.conftest import Server, memory_report, read, vector_of

pytestmark = [pytest.mark.filterwarnings(f"ignore:{text}") for text in ("Payload indexes have no effect", "Local mode performs exact")]
GRAPHS = ("--m", "8", "16", "32", "--ef-construct", "64", "128", "256")


@pytest.fixture
def servers(monkeypatch) -> dict[str, Server]:
    """The live Qdrant and the second one."""
    made = {"live": Server(), "bench": Server()}
    monkeypatch.setattr(command, "make_sync_client", lambda settings: made["live"])
    monkeypatch.setattr(command, "bench_client", lambda settings: made["bench"])
    monkeypatch.setattr(command, "http_client", lambda url: memory_report())
    monkeypatch.setattr(command, "POLL_S", 0)
    return made


@pytest.fixture
def run(library, settings, servers, monkeypatch, tmp_path):
    monkeypatch.setattr(command, "get_settings", lambda: settings)
    monkeypatch.setattr(command, "make_embedder", lambda settings: SimpleNamespace(embed_query=vector_of))
    return lambda *argv: command.main([*argv, "--out", str(tmp_path / "reports")])


def test_prepare_writes_points_and_queries_and_asks_no_server(run, servers, settings) -> None:
    assert run("prepare", "--queries", "40") == 0
    folder = study_dir(settings)
    assert (len(load(settings, folder)), len(load_questions(folder).texts)) == (142, 40)
    assert servers["live"].calls == servers["bench"].calls == []


def test_from_the_export_to_the_decision(run, servers, tmp_path, capsys) -> None:
    run("prepare", "--queries", "4")
    assert run("qdrant", "--quantization", "none", "int8", "--payload", "--filters", "--hnsw-ef", "64") == 0
    assert servers["live"].calls == []
    capsys.readouterr()
    assert run("best") == 0
    [header, *rows] = capsys.readouterr().out.splitlines()
    assert header.split()[0] == "collection"
    assert len(rows) == 1 + 4  # with the limit of the search: once without a copy, four ways to use one
    assert all(row.startswith("ann_142_m16_ef128_") for row in rows)
    assert {r["limit"] for r in read(tmp_path / "reports" / "qdrant.csv")} == {"10", "50"}
    assert len(read(tmp_path / "reports" / "filters.csv")) == 2 * 5 * 3


def test_nothing_at_full_size_is_no_decision(run, capsys) -> None:
    run("prepare", "--queries", "10")
    run("qdrant", "--points", "100", "--hnsw-ef", "64")
    assert run("best") == 1
    assert "nothing" in capsys.readouterr().out


def test_live_asks_the_live_server(run, servers) -> None:
    run("prepare", "--queries", "10")
    with pytest.raises(LookupError, match="alias"):  # this one is empty
        run("live")
    assert servers["bench"].calls == []


def test_without_an_export_every_command_says_what_to_do(run) -> None:
    for name in ("live", "qdrant", "faiss", "best", "plots"):
        with pytest.raises(FileNotFoundError, match="prepare"):
            run(name)


def test_the_grid_is_every_combination(run, monkeypatch) -> None:
    asked = {}
    monkeypatch.setattr(command, "sweep", lambda *args, **kwargs: asked.update(builds=args[5], **kwargs))
    run("prepare", "--queries", "10")
    run("qdrant", "--points", "100", *GRAPHS)
    assert len({b.collection for b in asked["builds"]}) == 9
    assert {(b.points, b.segments) for b in asked["builds"]} == {(100, 1)}
    assert (asked["hnsw_efs"], asked["limits"], asked["filters"]) == ([32, 64, 128, 256], [10, 50], False)


def test_more_points_than_there_are_means_all(run, monkeypatch) -> None:
    """The name of a collection and the column `points` must not promise more than was built."""
    asked = []
    monkeypatch.setattr(command, "sweep", lambda *args, **kwargs: asked.extend(args[5]))
    run("prepare", "--queries", "10")
    run("qdrant", "--points", "300000")
    run("qdrant")
    assert [b.points for b in asked] == [142, 142]


@pytest.mark.parametrize("name", ["live", "qdrant", "faiss"])
def test_a_limit_below_ten_is_refused_before_anything_is_built(run, capsys, name) -> None:
    """With five results the column `recall10` would hold something else."""
    with pytest.raises(SystemExit):
        run(name, "--limit", "5", "50")
    assert "at least 10" in capsys.readouterr().err


def test_some_families_can_be_chosen(run, monkeypatch) -> None:
    asked = []
    monkeypatch.setattr(command, "faiss_sweep", lambda corpus, questions, families, **kwargs: asked.append((len(corpus), [f.name for f in families])))
    run("prepare", "--queries", "10")
    run("faiss", "--points", "100")
    run("faiss", "--families", "flat", "ivf_pq_1024_48")
    assert asked == [(100, [f.name for f in GRID]), (142, ["flat", "ivf_pq_1024_48"])]
