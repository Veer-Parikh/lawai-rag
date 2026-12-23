"""What a filter costs, and the proof that it holds: no result ever falls outside it."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from bharat_law.benchmarks.ann.corpus import FILTERS, Corpus, export, study_dir
from bharat_law.benchmarks.ann.filters import WAYS, FilterLeak, filter_rows
from bharat_law.benchmarks.ann.measure import Questions
from bharat_law.benchmarks.ann.quantization import Knobs
from bharat_law.retrieval.filters import build_filter
from bharat_law.retrieval.qdrant_store import DENSE, point_payload
from tests.unit.ann.conftest import read, vector_of

pytestmark = pytest.mark.filterwarnings("ignore:Local mode performs exact")


@pytest.fixture
def corpus(library, settings) -> Corpus:
    return export(settings, study_dir(settings))


@pytest.fixture
def client(library, corpus) -> QdrantClient:
    """Points numbered as the rows of the corpus, with the payload of the live collection."""
    made = QdrantClient(":memory:")
    made.create_collection("ann_x", vectors_config={DENSE: models.VectorParams(size=384, distance=models.Distance.COSINE)})
    chunks = [library.store.get_chunks([i])[i] for i in corpus.ids.astype(str).tolist()]
    made.upload_collection("ann_x", vectors={DENSE: corpus.vectors}, ids=range(len(corpus)), payload=[point_payload(c) for c in chunks])
    return made


@pytest.fixture
def questions() -> Questions:
    texts = [f"question number {n}" for n in range(4)]
    return Questions(texts, np.array(["question", "passage"] * 2), np.stack([vector_of(t) for t in texts]))


BASE = {"stamp": "s", "server": "1", "collection": "ann_x", "points": 142, "m": 16, "ef_construct": 128, "quantization": "none", "segments": 1, "payload": True,
        "originals": "cached"}


@pytest.fixture
def run(client, corpus, questions, tmp_path):
    def start(*, limit: int = 10, factor: int = 5, search_with=None, over: Corpus = corpus) -> list[dict[str, str]]:
        def real(params, query_filter):
            return lambda query, n: [p.id for p in client.query_points("ann_x", query=query.tolist(), using=DENSE, limit=n, search_params=params,
                                                                       query_filter=query_filter).points]
        filter_rows(search_with or real, over, questions, Knobs(64), limit=limit, factor=factor, base=BASE, out=tmp_path)
        return read(tmp_path / "filters.csv")
    return start


@pytest.mark.parametrize("name", FILTERS)
def test_masks_and_query_filters_keep_the_same_points(client, corpus, name) -> None:
    """The truth comes from the masks, the results from Qdrant's filter: they have to mean the same."""
    found = client.scroll("ann_x", scroll_filter=build_filter(FILTERS[name]), limit=1000)[0]
    assert sorted(p.id for p in found) == np.flatnonzero(corpus.masks[name]).tolist()


def test_every_filter_is_measured_in_three_ways(run) -> None:
    rows = run()
    assert [(row["filter"], row["way"]) for row in rows] == [(name, way) for name in FILTERS for way in WAYS]
    act = rows[0]
    assert (act["filter"], act["kept"], act["share"]) == ("act", "12", "0.0845")
    assert (act["hnsw_ef"], act["limit"], act["recall10"]) == ("64", "10", "1.0")


def test_no_result_falls_outside_the_filter(run, client, corpus) -> None:
    seen = []

    def spying(params, query_filter):
        def search(query, limit):
            rows = [p.id for p in client.query_points("ann_x", query=query.tolist(), using=DENSE, limit=limit, query_filter=query_filter).points]
            seen.append((query_filter, rows))
            return rows
        return search

    run(search_with=spying)
    filters = {str(build_filter(f)): corpus.masks[name] for name, f in FILTERS.items()}
    inside = [rows for query_filter, rows in seen if query_filter is not None and filters[str(query_filter)][rows].all()]
    assert len(inside) == len([1 for query_filter, _ in seen if query_filter is not None]) > 0


def test_a_leak_stops_the_run(run, client) -> None:
    def without_filter(params, query_filter):
        return lambda query, limit: [p.id for p in client.query_points("ann_x", query=query.tolist(), using=DENSE, limit=limit).points]

    with pytest.raises(FilterLeak, match="act"):
        run(search_with=without_filter)


def test_filtering_afterwards_comes_back_short(run) -> None:
    """10 results from the best 10 of all points: few of them belong to one Act. That is why the search filters first."""
    rows = {(row["filter"], row["way"]): row for row in run(factor=1)}
    short, full = rows["act", "after"], rows["act", "before"]
    assert float(short["returned"]) < 10 == float(full["returned"])
    assert float(short["recall10"]) < 1 == float(full["recall10"])


def test_filtering_afterwards_starts_with_more_results(run) -> None:
    rows = {(row["filter"], row["way"]): row for row in run(factor=100)}
    assert rows["act", "after"]["recall10"] == "1.0"


def test_only_acorn_asks_for_acorn_and_only_searches_before_have_a_filter(run) -> None:
    asked = []

    def recording(params, query_filter):
        asked.append((params.acorn is not None, query_filter is not None))
        return lambda query, limit: []

    run(search_with=recording)
    assert asked == [(False, True), (True, True), (False, False)] * len(FILTERS)


def test_a_filter_that_keeps_nothing(run, corpus) -> None:
    nothing = {**corpus.masks, "act": np.zeros(len(corpus), dtype=bool)}
    rows = run(over=Corpus(corpus.vectors, corpus.ids, nothing, corpus.stamp), search_with=lambda params, query_filter: lambda query, limit: [])
    assert (rows[0]["kept"], rows[0]["recall10"], rows[0]["returned"]) == ("0", "1.0", "0.0")


def test_a_second_run_measures_only_what_is_missing(run, tmp_path: Path) -> None:
    rows = run()
    path = tmp_path / "filters.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-2]) + "\n", encoding="utf-8")  # killed before the last two
    made = []

    def counting(params, query_filter):
        made.append(params)
        return lambda query, limit: []

    assert len(run(search_with=counting)) == len(rows)
    assert len(made) == 2
