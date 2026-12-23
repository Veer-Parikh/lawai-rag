"""Builds Qdrant collections with different settings, measures them, and deletes them again.

The builds go to a second Qdrant (``qdrant-bench`` in infra/docker-compose.yml). Only collections whose name starts with ``ann_`` are ever created or deleted, on any server.
The live collection is only searched (:func:`live`).
"""
from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from qdrant_client import QdrantClient, models

from bharat_law.benchmarks.ann.corpus import FILTERS, Corpus
from bharat_law.benchmarks.ann.filters import filter_rows
from bharat_law.benchmarks.ann.filters import missing as missing_filters
from bharat_law.benchmarks.ann.measure import (
    Questions,
    Search,
    Truth,
    append,
    exact,
    finished,
    measure,
    recall,
    run_stamp,
    written,
)
from bharat_law.benchmarks.ann.quantization import (
    Kind,
    Knobs,
    kind_of,
    knobs_for,
    originals_memory,
    quantization_config,
    usual,
)
from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.ingest.parent_store import ParentStore
from bharat_law.retrieval.filters import build_filter
from bharat_law.retrieval.qdrant_store import (
    DENSE,
    alias_target,
    enable_indexing,
    ensure_payload_indexes,
    make_sync_client,
    point_payload,
)
from bharat_law.sources.raw import ensure_free_space

logger = get_logger(__name__)

URL, GRPC_PORT = "http://127.0.0.1:6343", 6344  # of qdrant-bench
TABLE = "qdrant.csv"
KEY = ("stamp", "server", "collection", "hnsw_ef", "rescore", "oversampling", "limit")  # what makes a row a different measurement

_PREFIX = "ann_"
_UPLOAD = 256  # points per request
_PAYLOADS = 2_000  # chunks read at a time
_SURE = 3  # polls in a row that say "ready": the optimizer pauses between segments
_IDLE = 30  # polls in a row in which nothing happens although vectors are missing from the graph
_BUILT = 0.95  # share of the vectors in the graph: Qdrant leaves segments below 10 MB without one
_CHECKED = 20  # queries compared with Qdrant's own exact search
_MAX_SEGMENT_KB = 8_000_000  # larger than all vectors together, so that only ``segments`` decides
_PEAK = {False: 3, True: 5}  # disk needed while the graph is built, in sizes of the vectors; with payload and its indexes more


class SweepFailed(RuntimeError):
    """The numbers of this run would mean nothing."""


@dataclass(frozen=True)
class Build:
    points: int
    m: int = 16
    ef_construct: int = 128
    quantization: Kind = "none"
    segments: int = 1  # of the live collection's 1.42 million points, 1.27 million are in one. More segments find more, and take longer
    payload: bool = False  # with the payload and the payload indexes of the live collection: they add links to the graph

    @property
    def collection(self) -> str:
        return f"{_PREFIX}{self.points}_m{self.m}_ef{self.ef_construct}_{self.quantization}_s{self.segments}{'_payload' if self.payload else ''}"


def bench_client(settings: Settings) -> QdrantClient:
    other = settings.qdrant.model_copy(update={"url": URL, "grpc_port": GRPC_PORT})
    return make_sync_client(settings.model_copy(update={"qdrant": other}))


# -- one collection -------------------------------------------------------------------------------------------------------
def drop(client: QdrantClient, name: str) -> None:
    if not name.startswith(_PREFIX):
        raise ValueError(f"{name!r} is not a collection of the study")
    client.delete_collection(name)


def create(client: QdrantClient, spec: Build, *, dim: int) -> None:
    """An empty collection that builds no graph yet."""
    name = spec.collection
    if client.collection_exists(name):
        drop(client, name)  # left behind by a run that was killed; nobody knows how much of it is there
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE, memory=originals_memory(spec.quantization))},
        hnsw_config=models.HnswConfigDiff(m=spec.m, ef_construct=spec.ef_construct),
        quantization_config=quantization_config(spec.quantization),
        payload=models.PayloadStorageParams(memory=models.Memory.COLD),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0, default_segment_number=spec.segments, max_segment_size=_MAX_SEGMENT_KB),
    )
    if spec.payload:
        ensure_payload_indexes(client, name)


def _payloads(store: ParentStore, corpus: Corpus) -> Iterator[dict[str, Any]]:
    for start in range(0, len(corpus), _PAYLOADS):
        ids = corpus.ids[start:start + _PAYLOADS].astype(str).tolist()
        chunks = store.get_chunks(ids)
        if len(chunks) != len(ids):
            raise LookupError("the chunk store has changed since the export: run `prepare` again")
        yield from (point_payload(chunks[chunk_id]) for chunk_id in ids)


def _same_payload(client: QdrantClient, name: str, corpus: Corpus) -> None:
    """The exact neighbours inside a filter come from the export, so every filter has to keep as many points there as on the server."""
    for key, filters in FILTERS.items():
        kept, expected = client.count(name, count_filter=build_filter(filters), exact=True).count, int(corpus.masks[key].sum())
        if kept != expected:
            raise SweepFailed(f"the filter {key!r} keeps {kept} points of {name}, but {expected} of the export: the payload has changed since one of them was made")


def fill(client: QdrantClient, spec: Build, corpus: Corpus, store: ParentStore) -> None:
    """The point ids are the row numbers of the corpus."""
    client.upload_collection(spec.collection, vectors={DENSE: corpus.vectors}, ids=range(len(corpus)),
                             payload=_payloads(store, corpus) if spec.payload else None, batch_size=_UPLOAD, wait=True)
    stored = client.count(spec.collection, exact=True).count
    if stored != len(corpus):
        raise SweepFailed(f"{spec.collection} holds {stored} of {len(corpus)} points")
    if spec.payload:
        _same_payload(client, spec.collection, corpus)


def wait_until_built(client: QdrantClient, name: str, points: int, *, poll_s: float = 1.0) -> float:
    """Wait until the vectors are in the graph; returns the seconds until then. Without a graph Qdrant compares everything, and recall is always 1.0."""
    started = ready_at = time.perf_counter()
    ready = idle = 0  # polls in a row
    while ready < _SURE:
        info = client.get_collection(name)
        if info.status == models.CollectionStatus.RED:
            raise SweepFailed(f"{name} is red: {info.optimizer_status}")
        built = info.indexed_vectors_count or 0
        if info.status == models.CollectionStatus.GREEN and built >= _BUILT * points:
            ready_at = ready_at if ready else time.perf_counter()
            ready, idle = ready + 1, 0
        else:
            ready, idle = 0, 0 if info.status == models.CollectionStatus.YELLOW else idle + 1
        if idle == _IDLE:
            raise SweepFailed(f"the graph of {name} has only {built} of {points} vectors")
        time.sleep(poll_s)
    return ready_at - started


def footprint(http: httpx.Client, name: str, kind: Kind) -> dict[str, float]:
    """Sizes of the dense vectors. ``ram_mb`` is what a search reads at every step: the links, and the quantized copy or, without one, the originals."""
    response = http.get(f"/collections/{name}/memory")
    response.raise_for_status()
    dense = next(vector for vector in response.json()["result"]["vectors"] if vector["name"] == DENSE)
    sizes = {part: size["disk_bytes"] for part, size in dense.items() if isinstance(size, dict)}
    compared = "storage" if kind == "none" else "quantized"
    if missing := {"storage", "index", compared} - sizes.keys():
        raise SweepFailed(f"the size report of {name} has no {' and no '.join(sorted(missing))}")
    return {"ram_mb": round((sizes[compared] + sizes["index"]) / 1e6, 1), "disk_mb": round(sum(sizes.values()) / 1e6, 1)}


# -- measuring ----------------------------------------------------------------------------------------------------------------
def searcher(client: QdrantClient, name: str, params: models.SearchParams, *, query_filter: models.Filter | None = None, live: Corpus | None = None) -> Search:
    """``live``: the points have chunk ids, and this corpus knows their rows."""

    def search(query: Any, limit: int) -> list[int]:
        points = client.query_points(name, query=query.tolist(), using=DENSE, limit=limit, search_params=params, query_filter=query_filter,
                                     with_payload=False).points
        return live.rows_of(str(p.id) for p in points) if live else [int(p.id) for p in points]

    return search


def _check(search: Search, name: str, corpus: Corpus, questions: Questions, truth: Truth) -> None:
    """Qdrant's own exact search must find the same neighbours. If not, ids or vectors were mixed up on the way."""
    for n in range(0, len(questions.vectors), max(1, len(questions.vectors) // _CHECKED)):
        query = questions.vectors[n]
        if recall(corpus.vectors, query, search(query, 10), truth.scores[n], 10) < 1:
            raise SweepFailed(f"the exact search of {name} does not find the exact neighbours")


_EXACTLY = models.SearchParams(exact=True, quantization=models.QuantizationSearchParams(ignore=True))


def _missing(base: dict[str, Any], kind: Kind, hnsw_efs: Sequence[int], limits: Sequence[int], out: Path) -> list[tuple[Knobs, int]]:
    done = finished(out / TABLE, KEY)
    wanted = [(knobs, limit) for limit in limits for knobs in knobs_for(kind, hnsw_efs)]
    return [(knobs, limit) for knobs, limit in wanted if written({**base, **asdict(knobs), "limit": limit}[column] for column in KEY) not in done]


@dataclass(frozen=True)
class _Work:
    """What is still to be measured on one collection."""

    base: dict[str, Any]  # the first columns of its rows
    rows: list[tuple[Knobs, int]]
    filters: Knobs | None  # None: the filters are not asked for, or all there
    limit: int


def _work(base: dict[str, Any], settings: Settings, hnsw_efs: Sequence[int], limits: Sequence[int], out: Path, filters: bool) -> _Work | None:
    kind, limit = base["quantization"], max(limits)
    knobs = usual(kind, settings.retrieval.hnsw_ef)
    work = _Work(base, _missing(base, kind, hnsw_efs, limits, out), knobs if filters and missing_filters(base, knobs, limit, out) else None, limit)
    return work if work.rows or work.filters else None


def _measure(client: QdrantClient, settings: Settings, corpus: Corpus, questions: Questions, work: _Work, costs: dict[str, Any], out: Path, *, live: bool = False) -> None:
    name, rows = work.base["collection"], corpus if live else None
    truth = exact(corpus.vectors, questions.vectors, work.limit)
    _check(searcher(client, name, _EXACTLY, live=rows), name, corpus, questions, truth)
    for knobs, limit in work.rows:
        result = measure(searcher(client, name, knobs.params(), live=rows), corpus.vectors, questions, truth, limit)
        append(out / TABLE, {**work.base, **asdict(knobs), "limit": limit, **result, **costs})
        logger.info("%s %s limit %d: recall@10 %.3f, p95 %.1f ms", name, knobs, limit, result["recall10"], result["p95_ms"])
    if work.filters:
        filter_rows(lambda params, query_filter: searcher(client, name, params, query_filter=query_filter, live=rows), corpus, questions, work.filters,
                    limit=work.limit, factor=settings.retrieval.postfilter_factor, base=work.base, out=out)


def sweep(client: QdrantClient, http: httpx.Client, settings: Settings, corpus: Corpus, questions: Questions, builds: Sequence[Build], *, store: ParentStore,
          hnsw_efs: Sequence[int], limits: Sequence[int], out: Path, filters: bool = False, poll_s: float = 1.0) -> None:
    """Build, measure and delete one collection after the other. A build whose rows are all there is skipped."""
    if filters and not all(spec.payload for spec in builds):
        raise ValueError("filters need builds with payload")
    server = client.info().version
    for spec in builds:
        name = spec.collection
        work = _work({"stamp": run_stamp(corpus.stamp, questions), "server": server, "collection": name, **asdict(spec)}, settings, hnsw_efs, limits, out, filters)
        if work is None:
            continue
        part = corpus.part(spec.points)
        # Docker keeps its disk image on the same disk as our data
        ensure_free_space(settings.paths.data_dir, min_free_gb=settings.sources.min_free_gb, needed_bytes=_PEAK[spec.payload] * part.vectors.nbytes)
        try:
            create(client, spec, dim=part.vectors.shape[1])
            started = time.perf_counter()
            fill(client, spec, part, store)
            uploaded = time.perf_counter() - started
            enable_indexing(client, name)
            built = wait_until_built(client, name, len(part), poll_s=poll_s)
            logger.info("%s: uploaded in %.0f s, graph built in %.0f s", name, uploaded, built)
            segments = client.get_collection(name).segments_count  # with an empty one for new points
            costs = {**footprint(http, name, spec.quantization), "segments_built": segments, "upload_s": round(uploaded, 1), "build_s": round(built, 1)}
            _measure(client, settings, part, questions, work, costs, out)
        finally:
            drop(client, name)


def live(client: QdrantClient, http: httpx.Client, settings: Settings, corpus: Corpus, questions: Questions, *, hnsw_efs: Sequence[int], limits: Sequence[int],
         out: Path, filters: bool = False) -> None:
    """The same rows for the collection the search uses now. Nothing is written to it."""
    name = alias_target(client, settings.index.alias)
    if name is None:
        raise LookupError(f"there is no collection behind the alias {settings.index.alias}")
    points = client.count(name, exact=True).count
    if points != len(corpus):
        raise SweepFailed(f"{name} has {points} points, the export {len(corpus)}: run `prepare` again")
    _same_payload(client, name, corpus)
    info = client.get_collection(name)
    graph = info.config.hnsw_config
    spec = Build(points, graph.m, graph.ef_construct, kind_of(info.config.quantization_config), info.segments_count, payload=True)
    work = _work({"stamp": run_stamp(corpus.stamp, questions), "server": client.info().version, "collection": name, **asdict(spec)}, settings, hnsw_efs, limits, out, filters)
    if work is not None:
        costs = {**footprint(http, name, spec.quantization), "segments_built": info.segments_count, "upload_s": None, "build_s": None}
        _measure(client, settings, corpus, questions, work, costs, out, live=True)
