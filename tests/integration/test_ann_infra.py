"""The index study against a real Qdrant, with made-up vectors. Only the second, throwaway server is used, and the tests are skipped while it is down:

    docker compose -f infra/docker-compose.yml --profile bench up -d qdrant-bench
"""
from __future__ import annotations

import httpx
import numpy as np
import pytest
from qdrant_client import models

from bharat_law.benchmarks.ann.corpus import FILTERS, Corpus
from bharat_law.benchmarks.ann.measure import Questions
from bharat_law.benchmarks.ann.qdrant_sweep import (
    URL,
    Build,
    SweepFailed,
    bench_client,
    drop,
    live,
    sweep,
    wait_until_built,
)
from bharat_law.benchmarks.ann.quantization import KINDS
from bharat_law.core.config import Settings
from bharat_law.ingest.models import Chunk, stable_id
from bharat_law.retrieval.filters import matches
from bharat_law.retrieval.qdrant_store import (
    DENSE,
    apply_index_config,
    create_collection,
    has_graph,
    search_params,
    to_point,
)
from tests.unit.ann.conftest import ACT, JUDGMENT, read

pytestmark = pytest.mark.infra

POINTS = 8_000  # 12 MB in one segment: below 10 MB Qdrant builds no graph
BNS = {**ACT, "act_code": "BNS", "effective_from": "2024-07-01"}
IN_USE = "ann_in_use_v1"  # plays the live collection
IPC = {**ACT, "act_code": "IPC", "effective_from": "1862-01-01", "effective_to": "2024-07-01"}
CITES = {**JUDGMENT, "year": 2023, "cited_sections": ["act:IPC:s302"]}


def unit(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


def payload_of(n: int) -> dict:
    """About the shares of the real corpus: 8 points of the BNS, 1% other Acts, 10% judgments that cite IPC 302."""
    return BNS if n % 1000 == 0 else IPC if n % 100 == 1 else CITES if n % 10 == 2 else {**JUDGMENT, "year": 1962}


class Chunks:
    """The chunk store, as far as the study needs it."""

    def __init__(self) -> None:
        self.ids = [stable_id("made-up", n) for n in range(POINTS)]
        self.chunks = {i: Chunk(i, "parent", "made-up", f"made-up:p{n}", "body", n, "Header", f"Text {n}.", 50, "test", "v1", payload_of(n))
                       for n, i in enumerate(self.ids)}

    def get_chunks(self, ids: list[str]) -> dict[str, Chunk]:
        return {i: self.chunks[i] for i in ids}


@pytest.fixture(scope="module")
def settings(tmp_path_factory) -> Settings:
    folder = tmp_path_factory.mktemp("ann")
    return Settings(_env_file=None, paths={"state_dir": folder / "state", "data_dir": folder / "data"}, tracing={"enabled": False}, sources={"min_free_gb": 0})


@pytest.fixture(scope="module")
def client(settings):
    try:
        httpx.get(f"{URL}/healthz", timeout=2)
    except httpx.TransportError:
        pytest.skip("the second Qdrant is not running: docker compose -f infra/docker-compose.yml --profile bench up -d qdrant-bench")
    made = bench_client(settings)
    yield made
    left = [c.name for c in made.get_collections().collections if c.name.startswith("ann_")]
    made.close()
    assert left == []


@pytest.fixture(scope="module")
def store() -> Chunks:
    return Chunks()


@pytest.fixture(scope="module")
def corpus(store) -> Corpus:
    rng = np.random.default_rng(1)
    vectors = unit(rng.normal(size=(80, 384))[rng.integers(80, size=POINTS)] + 0.8 * rng.normal(size=(POINTS, 384)))
    masks = {name: np.array([matches(store.chunks[i].payload, filters) for i in store.ids]) for name, filters in FILTERS.items()}
    return Corpus(vectors, np.array(store.ids, dtype="S36"), masks, "made-up")


@pytest.fixture(scope="module")
def questions(corpus) -> Questions:
    rng = np.random.default_rng(2)
    near = unit(corpus.vectors[rng.choice(POINTS, 20, replace=False)] + 0.02 * rng.normal(size=(20, 384)))
    return Questions([f"q{n}" for n in range(20)], np.array(["question", "passage"] * 10), near)


@pytest.fixture
def run(client, settings, corpus, questions, store, tmp_path):
    def start(build: Build, **options) -> list[dict[str, str]]:
        with httpx.Client(base_url=URL, timeout=30) as http:
            sweep(client, http, settings, corpus, questions, [build], store=store, out=tmp_path, limits=(10,), poll_s=0.2, **options)
        return read(tmp_path / "qdrant.csv")
    return start


@pytest.mark.parametrize("kind", KINDS)
def test_the_server_builds_a_graph_for_every_kind(run, kind) -> None:
    """`sweep` itself stops if vectors are missing from the graph. Here: the sizes are those of the kind, and more effort finds more."""
    rows = run(Build(POINTS, quantization=kind), hnsw_efs=(10, 256))
    originals = POINTS * 384 * 4 / 1e6
    compared = {"none": originals, "int8": originals / 4, "binary": originals / 32, "binary2": originals / 16, "turbo4": originals / 8}[kind]
    for row in rows:
        assert compared <= float(row["ram_mb"]) < 1.1 * compared + 1  # and the links
        assert float(row["disk_mb"]) >= originals
        assert float(row["build_s"]) > 0
    least, most = float(rows[0]["recall10"]), float(rows[-1]["recall10"])
    assert least < most  # nothing was compared with everything
    assert most >= (0.6 if "binary" in kind else 0.95)  # one or two bits lose much of 384 made-up dimensions, also with rescoring


def test_no_result_ever_falls_outside_the_filter(run, tmp_path) -> None:
    """`filter_rows` stops at the first one that does. BNS has only 8 points here: fewer than were asked for."""
    run(Build(POINTS, payload=True), hnsw_efs=(128,), filters=True)
    rows = {(row["filter"], row["way"]): row for row in read(tmp_path / "filters.csv")}
    assert len(rows) == 3 * len(FILTERS)
    assert (rows["act", "before"]["kept"], rows["act", "before"]["returned"], rows["act", "before"]["recall10"]) == ("8", "8.0", "1.0")
    assert all(float(rows[name, "before"]["recall10"]) >= 0.9 for name in FILTERS)
    assert float(rows["act", "after"]["returned"]) < 8  # filtering afterwards loses most of them


@pytest.fixture
def in_use(client, settings, corpus, store):
    """A collection made by the code that makes the live one: chunk ids, an alias, a second vector, no copy. Its graph is not the default one, so that a test can ask for another."""
    used = settings.model_copy(update={"index": settings.index.model_copy(update={"alias": "ann_in_use", "hnsw_m": 16, "hnsw_ef_construct": 128}),
                                       "flags": settings.flags.model_validate({"index": {"quantization": "none"}})})
    try:
        create_collection(client, IN_USE, used)
        client.upload_points(IN_USE, (to_point(store.chunks[i], vector) for i, vector in zip(store.ids, corpus.vectors, strict=True)), batch_size=256, wait=True)
        # `enable_indexing` says 10 MB, more than a segment has here; and Qdrant compares segments below 10 MB completely, so all points have to be in one
        client.update_collection(IN_USE, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=1_000, default_segment_number=1))
        wait_until_built(client, IN_USE, POINTS, poll_s=0.2)
        client.update_collection_aliases([models.CreateAliasOperation(create_alias=models.CreateAlias(collection_name=IN_USE, alias_name=used.index.alias))])
        yield used
    finally:
        drop(client, IN_USE)


def test_the_collection_in_use_is_measured_as_it_is(client, in_use, corpus, questions, tmp_path) -> None:
    with httpx.Client(base_url=URL, timeout=30) as http:
        live(client, http, in_use, corpus, questions, hnsw_efs=(10, 256), limits=(10,), out=tmp_path)
    least, most = read(tmp_path / "qdrant.csv")
    assert (most["collection"], most["points"], most["m"], most["quantization"], most["originals"]) == (IN_USE, str(POINTS), "16", "none", "cached")
    assert float(least["recall10"]) < float(most["recall10"])  # nothing was compared with everything
    assert min(float(most["recall10"]), float(most["recall10_acts"])) >= 0.95


def test_a_collection_that_is_being_rebuilt_is_not_measured(client, in_use, corpus, questions, tmp_path) -> None:
    client.update_collection(IN_USE, hnsw_config=models.HnswConfigDiff(m=32))
    with httpx.Client(base_url=URL, timeout=30) as http, pytest.raises(SweepFailed, match="yellow"):
        live(client, http, in_use, corpus, questions, hnsw_efs=(10,), limits=(10,), out=tmp_path)


def chosen(used: Settings, kind: str, m: int = 16) -> Settings:
    return used.model_copy(update={"flags": used.flags.model_validate({"index": {"quantization": kind}}), "index": used.index.model_copy(update={"hnsw_m": m})})


def test_the_collection_in_use_gets_another_configuration(client, in_use, corpus, questions, tmp_path) -> None:
    """As `ingest.index` does it. The server has to give the settings back as they were sent, or every run would build the index again."""
    for number, (kind, m) in enumerate((("int8", 8), ("binary", 8), ("turbo4", 16), ("none", 16))):
        wanted = chosen(in_use, kind, m)
        assert apply_index_config(client, IN_USE, wanted)
        wait_until_built(client, IN_USE, POINTS, poll_s=0.2)
        assert not apply_index_config(client, IN_USE, wanted)
        with httpx.Client(base_url=URL, timeout=30) as http:
            live(client, http, wanted, corpus, questions, hnsw_efs=(256,), limits=(10,), out=tmp_path / str(number))
        row = read(tmp_path / str(number) / "qdrant.csv")[-1]
        assert (row["quantization"], row["m"], row["originals"]) == (kind, str(m), "cached" if kind == "none" else "cold")


def test_the_graph_survives_when_building_was_switched_off(client, in_use) -> None:
    """A bulk load switches it off and may be cut short. Qdrant would then make the new segments without a graph, and say `green`."""
    client.update_collection(IN_USE, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0))
    apply_index_config(client, IN_USE, chosen(in_use, "int8"))
    wait_until_built(client, IN_USE, POINTS, poll_s=0.2)
    assert has_graph(client.get_collection(IN_USE), POINTS)


def test_the_flag_decides_whether_the_copy_is_used(client, in_use, corpus, questions) -> None:
    """With the flag `none` an int8 collection gives exactly what a collection without a copy gives."""
    def scores(used: Settings) -> list[float]:
        return [hit.score for query in questions.vectors for hit in client.query_points(IN_USE, query=query.tolist(), using=DENSE, limit=10, search_params=search_params(used)).points]

    before = scores(in_use)
    apply_index_config(client, IN_USE, chosen(in_use, "int8"))
    wait_until_built(client, IN_USE, POINTS, poll_s=0.2)
    assert np.allclose(scores(in_use), before, atol=1e-6)


def test_a_search_during_the_rebuild_still_answers(client, in_use, corpus) -> None:
    wanted = chosen(in_use, "int8", 32)
    apply_index_config(client, IN_USE, wanted)
    answers, states = 0, set()
    while True:
        states.add(state := client.get_collection(IN_USE).status)
        row = 37 * answers % POINTS
        [hit] = client.query_points(IN_USE, query=corpus.vectors[row].tolist(), using=DENSE, limit=1, search_params=search_params(wanted)).points
        assert str(hit.id) == corpus.ids[row].decode()
        answers += 1
        if state == models.CollectionStatus.GREEN:
            break
    assert states == {models.CollectionStatus.YELLOW, models.CollectionStatus.GREEN} and answers > 5
