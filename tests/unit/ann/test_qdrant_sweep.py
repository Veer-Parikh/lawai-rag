"""The builds of the study: they must not touch anything that is not theirs, and must not report numbers that mean nothing."""
from __future__ import annotations

import shutil
import stat
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from qdrant_client import models

from bharat_law.benchmarks.ann import qdrant_sweep
from bharat_law.benchmarks.ann.corpus import FILTERS, export, study_dir
from bharat_law.benchmarks.ann.measure import Questions
from bharat_law.benchmarks.ann.qdrant_sweep import (
    Build,
    SweepFailed,
    bench_client,
    create,
    drop,
    footprint,
    live,
    sweep,
    wait_until_built,
)
from bharat_law.retrieval.qdrant_store import BM25, DENSE, payload_schema
from bharat_law.sources.raw import InsufficientDiskSpace
from tests.unit.ann.conftest import GREEN, JUDGMENT, RED, YELLOW, Server, memory_report, read, vector_of

pytestmark = [pytest.mark.filterwarnings(f"ignore:{text}") for text in ("Payload indexes have no effect", "Local mode performs exact")]


@pytest.fixture
def corpus(library, settings):
    return export(settings, study_dir(settings))


@pytest.fixture
def questions() -> Questions:
    texts = [f"question number {n}" for n in range(6)]
    return Questions(texts, np.array(["question", "passage"] * 3), np.stack([vector_of(t) for t in texts]))


@pytest.fixture
def run(library, settings, corpus, questions, tmp_path):
    """Runs a sweep and returns its rows."""
    def start(server: Server, *builds: Build, **options) -> list[dict[str, str]]:
        options = {"hnsw_efs": (32, 64), "limits": (10,), **options}
        sweep(server, memory_report(), settings, corpus, questions, builds, store=library.store, out=tmp_path / "reports", poll_s=0, **options)
        return read(tmp_path / "reports" / "qdrant.csv")
    return start


# -- nothing but its own collections ----------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["chunks", "chunks_v1", "test_09fcde26_v1", "annual", ""])
def test_only_collections_of_the_study_are_deleted(name: str) -> None:
    server = Server()
    with pytest.raises(ValueError, match="not a collection of the study"):
        drop(server, name)
    assert server.calls == []


def test_every_build_has_its_own_name() -> None:
    builds = [Build(10), Build(20), Build(10, m=8), Build(10, ef_construct=64), Build(10, quantization="int8"), Build(10, segments=2), Build(10, payload=True)]
    names = {b.collection for b in builds}
    assert len(names) == len(builds)
    assert all(name.startswith("ann_") for name in names)


def test_the_builds_go_to_the_second_server(settings, monkeypatch) -> None:
    monkeypatch.setattr(qdrant_sweep, "make_sync_client", lambda used: used.qdrant)
    used = bench_client(settings)
    assert (used.url, used.grpc_port) == ("http://127.0.0.1:6343", 6344)
    assert used.prefer_grpc == settings.qdrant.prefer_grpc
    assert settings.qdrant.url == "http://127.0.0.1:1"  # the settings themselves are not changed


# -- one build ----------------------------------------------------------------------------------------------------------
def test_the_settings_of_a_build_reach_the_server() -> None:
    server = Server()
    create(server, Build(142, m=32, ef_construct=256, quantization="int8", segments=2), dim=384)
    [(_, _, sent)] = [call for call in server.calls if call[0] == "create_collection"]
    assert (sent["hnsw_config"].m, sent["hnsw_config"].ef_construct) == (32, 256)
    assert sent["quantization_config"].scalar.memory == models.Memory.PINNED
    assert sent["vectors_config"][DENSE].memory == models.Memory.COLD
    assert sent["vectors_config"][DENSE].distance == models.Distance.COSINE
    assert sent["payload"].memory == models.Memory.COLD  # as in the live collection
    assert sent["optimizers_config"].default_segment_number == 2
    assert sent["optimizers_config"].indexing_threshold == 0  # no graph before all points are there
    assert "create_payload_index" not in server.names()


def test_a_build_with_payload_has_the_indexes_of_the_live_collection_before_its_graph(run) -> None:
    server = Server()
    run(server, Build(142, payload=True))
    names = server.names()
    fields = {args[1] for method, args, _ in server.calls if method == "create_payload_index"}
    assert fields == set(payload_schema())
    assert max(n for n, name in enumerate(names) if name == "create_payload_index") < names.index("update_collection")


def test_the_graph_is_built_after_the_upload(run) -> None:
    server = Server()
    run(server, Build(142))
    order = [name for name in server.names() if name in ("create_collection", "upload_collection", "update_collection", "query_points", "delete_collection")]
    assert list(dict.fromkeys(order)) == ["create_collection", "upload_collection", "update_collection", "query_points", "delete_collection"]


def test_a_graph_that_was_not_built_is_an_error() -> None:
    """Qdrant then compares everything, and recall is 1.0."""
    server, name = Server(built=0.5), Build(4).collection
    create(server, Build(4), dim=2)
    server.upsert(name, [models.PointStruct(id=n, vector={DENSE: [1.0, n]}) for n in range(4)])
    server.update_collection(name)
    with pytest.raises(SweepFailed, match="2 of 4"):
        wait_until_built(server, name, 4, poll_s=0)


def test_all_points_are_in_one_graph_unless_told_otherwise() -> None:
    """As nearly all points of the live collection are. More segments find more neighbours, and the study would promise too much."""
    assert Build(4).segments == 1


def test_a_red_collection_is_an_error(run) -> None:
    with pytest.raises(SweepFailed, match="red"):
        run(Server(states=(YELLOW, RED)), Build(142))


def test_the_build_is_over_when_it_stays_green(run) -> None:
    """The optimizer starts a moment after the last upload, and pauses between two segments."""
    server = Server(states=(GREEN, YELLOW, GREEN, GREEN, YELLOW))
    assert len(run(server, Build(142))) == 2
    assert server.states == []


def test_lost_points_are_an_error(run, monkeypatch) -> None:
    server = Server()
    monkeypatch.setattr(server.real, "count", lambda *args, **kwargs: models.CountResult(count=141))
    with pytest.raises(SweepFailed, match="141 of 142"):
        run(server, Build(142))


def test_wrong_ids_are_noticed_before_anything_is_measured(run, monkeypatch, tmp_path) -> None:
    server = Server()
    upload = server.real.upload_collection
    monkeypatch.setattr(server.real, "upload_collection", lambda *args, ids, **kwargs: upload(*args, ids=reversed(ids), **kwargs))
    with pytest.raises(SweepFailed, match="exact"):
        run(server, Build(142))
    assert not (tmp_path / "reports" / "qdrant.csv").exists()


# -- a whole run --------------------------------------------------------------------------------------------------------
def test_every_setting_gives_one_row(run) -> None:
    rows = run(Server(), Build(142), Build(100, quantization="int8"), limits=(10, 20))
    assert len(rows) == 2 * 2 + 2 * 2 * 4  # efs × limits, and for int8 four ways to rescore
    assert {row["points"] for row in rows} == {"142", "100"}
    first = rows[0]
    assert (first["m"], first["ef_construct"], first["quantization"], first["hnsw_ef"], first["limit"]) == ("16", "128", "none", "32", "10")
    assert (first["recall10"], first["ram_mb"], first["disk_mb"]) == ("1.0", "2.3", "2.3")
    assert float(first["build_s"]) >= 0
    assert first["server"]
    assert {(row["ram_mb"], row["disk_mb"]) for row in rows if row["quantization"] == "int8"} == {("0.8", "2.8")}


@pytest.mark.parametrize("broken", ["upload_collection", "query_points"])
def test_a_collection_is_deleted_also_after_an_error(run, monkeypatch, broken) -> None:
    server = Server()

    def fails(*args, **kwargs):
        raise ConnectionError("gone")

    monkeypatch.setattr(server.real, broken, fails)
    with pytest.raises(ConnectionError):
        run(server, Build(142))
    assert server.real.get_collections().collections == []


def test_a_second_run_measures_only_what_is_missing(run) -> None:
    run(Server(), Build(142), hnsw_efs=(32,))
    again = Server()
    rows = run(again, Build(142), Build(142, m=8), hnsw_efs=(32, 64))
    assert [(row["m"], row["hnsw_ef"]) for row in rows] == [("16", "32"), ("16", "64"), ("8", "32"), ("8", "64")]
    done = Server()
    assert run(done, Build(142), Build(142, m=8), hnsw_efs=(32, 64)) == rows
    assert "create_collection" not in done.names()


@pytest.fixture
def table(run, tmp_path, request):
    """One of the two tables, with the rows of an earlier run."""
    run(Server(), Build(142, payload=True), filters=True, hnsw_efs=(32,))
    path = tmp_path / "reports" / request.param
    yield path
    path.chmod(stat.S_IREAD | stat.S_IWRITE)


@pytest.mark.parametrize("table", ["qdrant.csv", "filters.csv"], indirect=True)
def test_a_locked_table_is_noticed_before_the_build(run, table) -> None:
    """Excel locks a file that it shows. After the build it would be too late: its rows could not be written, and the collection would be deleted."""
    table.chmod(stat.S_IREAD)
    server = Server()
    with pytest.raises(PermissionError):
        run(server, Build(142, m=8, payload=True), filters=True)
    assert "create_collection" not in server.names()


@pytest.mark.parametrize("table", ["qdrant.csv", "filters.csv"], indirect=True)
def test_a_table_with_other_columns_is_noticed_before_the_build(run, table) -> None:
    """Somebody has added a measurement to the code since the earlier runs."""
    table.write_text("".join(f"{line},more\n" for line in table.read_text(encoding="utf-8").splitlines()), encoding="utf-8")
    server = Server()
    with pytest.raises(ValueError, match="columns"):
        run(server, Build(142, m=8, payload=True), filters=True)
    assert "create_collection" not in server.names()


def test_a_run_with_nothing_left_to_measure_says_so(run, caplog) -> None:
    caplog.set_level("INFO")
    run(Server(), Build(142))
    assert "nothing left" not in caplog.text
    run(Server(), Build(142))
    assert f"{Build(142).collection}: nothing left to measure" in caplog.text


def test_recall_among_the_acts_is_measured_with_every_setting(run, monkeypatch) -> None:
    """The search sends a second request that only looks for Acts. A graph can be good for one of the two and poor for the other."""
    server = Server()
    everywhere = server.real.query_points

    def nothing_inside_a_filter(*args, query_filter=None, **kwargs):
        return SimpleNamespace(points=[]) if query_filter else everywhere(*args, **kwargs)

    monkeypatch.setattr(server.real, "query_points", nothing_inside_a_filter)
    rows = run(server, Build(142, payload=True), Build(142))
    assert [(row["payload"], row["recall10"], row["recall10_acts"]) for row in rows] == [("True", "1.0", "0.0")] * 2 + [("False", "1.0", "")] * 2


def test_the_filters_are_measured_on_the_same_build(run, tmp_path) -> None:
    server = Server()
    run(server, Build(142, payload=True), filters=True, limits=(10, 20))
    rows = read(tmp_path / "reports" / "filters.csv")
    assert {row["filter"] for row in rows} == set(FILTERS)
    assert {(row["collection"], row["hnsw_ef"], row["limit"]) for row in rows} == {(Build(142, payload=True).collection, "128", "20")}
    assert server.names().count("create_collection") == 1


def test_a_run_that_was_killed_before_the_filters_goes_on_with_them(run, tmp_path) -> None:
    rows = run(Server(), Build(142, payload=True))
    assert not (tmp_path / "reports" / "filters.csv").exists()
    assert run(Server(), Build(142, payload=True), filters=True) == rows
    assert len(read(tmp_path / "reports" / "filters.csv")) == 3 * len(FILTERS)
    done = Server()
    run(done, Build(142, payload=True), filters=True)
    assert "create_collection" not in done.names()


def test_filters_need_the_payload(run) -> None:
    server = Server()
    with pytest.raises(ValueError, match="payload"):
        run(server, Build(142), filters=True)
    assert "create_collection" not in server.names()


def test_other_queries_are_another_measurement(run, library, settings, corpus, questions, tmp_path) -> None:
    """Somebody adds a smoke question and runs `prepare` again: the old rows answer another question."""
    rows = run(Server(), Build(142), hnsw_efs=(32,))
    changed = Questions(["a new question", *questions.texts[1:]], questions.groups, questions.vectors)
    sweep(Server(), memory_report(), settings, corpus, changed, [Build(142)], store=library.store, out=tmp_path / "reports", poll_s=0, hnsw_efs=(32,), limits=(10,))
    old, new = read(tmp_path / "reports" / "qdrant.csv")
    assert [old] == rows
    assert old["stamp"] != new["stamp"]
    assert old["stamp"].startswith(corpus.stamp)


def test_a_leftover_of_a_killed_run_is_replaced(run) -> None:
    server = Server()
    server.real.create_collection(Build(142).collection, vectors_config={DENSE: models.VectorParams(size=2, distance=models.Distance.DOT)})
    assert len(run(server, Build(142))) == 2


def test_a_full_disk_stops_the_run_before_the_build(run, corpus, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: (500 * 2**30, 490 * 2**30, 10 * 2**30))
    server = Server()
    with pytest.raises(InsufficientDiskSpace):
        run(server, Build(142))
    assert "create_collection" not in server.names()


# -- memory and disk ----------------------------------------------------------------------------------------------------
def test_memory_is_what_a_search_reads() -> None:
    """The links, and the vectors it compares: the small copy, or the originals if there is none."""
    assert footprint(memory_report(), "ann_none", "none") == {"ram_mb": 2.3, "disk_mb": 2.3}
    assert footprint(memory_report(), "ann_int8", "int8") == {"ram_mb": 0.8, "disk_mb": 2.8}


def test_a_report_without_the_size_of_the_copy_is_an_error() -> None:
    """The size of the originals in its place would let the wrong configuration win. Another version of Qdrant may call it something else."""
    with pytest.raises(SweepFailed, match="quantized"):
        footprint(memory_report(), "ann_none", "int8")


def test_a_server_without_a_size_report_is_an_error() -> None:
    http = httpx.Client(base_url="http://bench", transport=httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(httpx.HTTPStatusError):
        footprint(http, "ann_x", "none")


# -- the live collection ------------------------------------------------------------------------------------------------
def serve(library, corpus, *, m: int = 16, memory: models.Memory = models.Memory.COLD) -> Server:
    """The live collection: ids are chunk ids, and the alias leads to it."""
    server = Server(m=m)
    server.real.create_collection("chunks_v1", vectors_config={DENSE: models.VectorParams(size=384, distance=models.Distance.COSINE, memory=memory)},
                                  sparse_vectors_config={BM25: models.SparseVectorParams()})
    server.indexing.add("chunks_v1")
    payloads = [library.store.get_chunks([i])[i].payload for i in corpus.ids.astype(str).tolist()]
    server.real.upload_collection("chunks_v1", vectors={DENSE: corpus.vectors}, ids=corpus.ids.astype(str).tolist(), payload=payloads)
    server.real.update_collection_aliases([models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name="chunks_v1", alias_name="chunks"))])
    return server


@pytest.fixture
def serving(library, corpus) -> Server:
    return serve(library, corpus)


def test_live_only_searches(serving, settings, corpus, questions, tmp_path) -> None:
    live(serving, memory_report(), settings, corpus, questions, hnsw_efs=(64, 128), limits=(10,), out=tmp_path)
    rows = read(tmp_path / "qdrant.csv")
    assert [(row["collection"], row["hnsw_ef"], row["recall10"]) for row in rows] == [("chunks_v1", "64", "1.0"), ("chunks_v1", "128", "1.0")]
    assert set(serving.names()) <= {"info", "get_aliases", "count", "query_points"}


def test_live_and_builds_stand_in_one_table(serving, run, settings, corpus, questions, tmp_path) -> None:
    """They are compared with each other, so they have the same columns."""
    live(serving, memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path / "reports", filters=True)
    rows = run(Server(), Build(142, payload=True), filters=True, hnsw_efs=(64,))
    assert [row["collection"] for row in rows] == ["chunks_v1", Build(142, payload=True).collection]
    assert {row["stamp"] for row in rows} == {rows[0]["stamp"]}


def test_live_measures_the_filters_too(serving, settings, corpus, questions, tmp_path) -> None:
    live(serving, memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path, filters=True)
    rows = read(tmp_path / "filters.csv")
    assert len(rows) == 3 * len(FILTERS)
    assert {(row["collection"], row["hnsw_ef"]) for row in rows} == {("chunks_v1", str(settings.retrieval.hnsw_ef))}
    assert {row["recall10"] for row in rows if row["way"] != "after"} == {"1.0"}


def test_a_live_collection_with_another_index_is_measured_again(library, settings, corpus, questions, tmp_path, caplog) -> None:
    """When the winner is applied to it, its name stays the same. The old rows must not pass for the new ones."""
    caplog.set_level("INFO")
    for changed in ({}, {"m": 32}, {"memory": models.Memory.CACHED}):
        live(serve(library, corpus, **changed), memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path, filters=True)
    assert "nothing left" not in caplog.text
    live(serve(library, corpus), memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path, filters=True)
    assert "chunks_v1: nothing left to measure" in caplog.text
    assert [(row["m"], row["originals"]) for row in read(tmp_path / "qdrant.csv")] == [("16", "cold"), ("32", "cold"), ("16", "cached")]
    assert len(read(tmp_path / "filters.csv")) == 3 * 3 * len(FILTERS)


def test_a_live_collection_without_a_graph_is_refused(serving, settings, corpus, questions, tmp_path) -> None:
    """`ingest.index` was stopped before it switched the graph on. Qdrant says green, and counts the BM25 vectors as indexed."""
    serving.built = 0.0
    assert serving.get_collection("chunks_v1").indexed_vectors_count == len(corpus)
    with pytest.raises(SweepFailed, match="0 of 142"):
        live(serving, memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path)
    assert "query_points" not in serving.names()


def test_a_live_collection_that_is_being_rebuilt_is_refused(serving, settings, corpus, questions, tmp_path) -> None:
    """Qdrant answers from the old graph until the new one is ready, but the settings already name the new one."""
    serving.states = [YELLOW]
    with pytest.raises(SweepFailed, match="yellow"):
        live(serving, memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path)
    assert "query_points" not in serving.names()


def test_the_live_collection_must_be_the_exported_one(serving, library, settings, corpus, questions, tmp_path) -> None:
    serving.real.upsert("chunks_v1", [models.PointStruct(id=1, vector={DENSE: vector_of("new").tolist()}, payload=JUDGMENT)])
    with pytest.raises(SweepFailed, match="143 points, the export 142"):
        live(serving, memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path)


def test_other_citations_than_in_the_export_are_noticed(serving, run, library, settings, questions, tmp_path) -> None:
    """The exact neighbours inside a filter come from the export. If the server keeps other points, recall means nothing."""
    library.cite_302_everywhere()
    with pytest.raises(SweepFailed, match="'cites_302' keeps 120 points"):  # the store is newer than the export
        run(Server(), Build(142, payload=True), filters=True)
    newer = export(settings, tmp_path / "newer")
    with pytest.raises(SweepFailed, match="'cites_302' keeps 60 points"):  # the export is newer than the collection
        live(serving, memory_report(), settings, newer, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path / "live", filters=True)
    assert not (tmp_path / "live").exists()


def test_without_a_live_collection_there_is_no_baseline(settings, corpus, questions, tmp_path) -> None:
    with pytest.raises(LookupError, match="chunks"):
        live(Server(), memory_report(), settings, corpus, questions, hnsw_efs=(64,), limits=(10,), out=tmp_path)
