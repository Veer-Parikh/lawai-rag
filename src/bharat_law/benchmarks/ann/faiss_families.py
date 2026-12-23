"""The index families of FAISS on the same vectors. Qdrant has only one of them, the graph (HNSW); this shows what the others would give.

Flat compares everything. IVF sorts the vectors into cells and looks into the nearest few. IVF-PQ also shortens each vector to a few bytes.
FAISS is an optional extra: ``pip install -e ".[bench]"``.
"""
from __future__ import annotations

import os
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from bharat_law.benchmarks.ann.corpus import Corpus
from bharat_law.benchmarks.ann.measure import (
    RESULTS,
    Questions,
    Search,
    append,
    exact,
    finished,
    measure,
    ready,
    run_stamp,
    written,
)
from bharat_law.core.logging import get_logger

logger = get_logger(__name__)

TABLE = "faiss.csv"
COLUMNS = ("stamp", "faiss", "points", "kind", "m", "ef_construct", "nlist", "code_bytes", "effort", "rescore", "limit", *RESULTS, "ram_mb", "build_s")
KEY = ("stamp", "faiss", "points", "kind", "m", "ef_construct", "nlist", "code_bytes", "effort", "rescore", "limit")

_RESCORED = 4  # times ``limit`` results are put in the right order with the original vectors
_CODE_BITS = 8  # 256 codes for each piece of a vector
_PER_CELL = 39  # training vectors per cell or code; with fewer FAISS warns that they are poor


@dataclass(frozen=True)
class Family:
    kind: Literal["flat", "hnsw", "ivf_flat", "ivf_pq"]
    m: int | None = None  # links per vector
    ef_construct: int | None = None
    nlist: int | None = None  # cells
    code_bytes: int | None = None  # per vector

    @property
    def name(self) -> str:
        return "_".join(str(part) for part in (self.kind, self.m, self.nlist, self.code_bytes) if part)

    @property
    def efforts(self) -> tuple[int | None, ...]:
        """What can change from one search to the next: the candidates kept in the graph, or the cells looked into."""
        return {"flat": (None,), "hnsw": (32, 64, 128, 256)}.get(self.kind, (4, 8, 16, 32, 64))


GRID = (
    Family("flat"),
    *(Family("hnsw", m=m, ef_construct=128) for m in (8, 16, 32)),
    *(Family("ivf_flat", nlist=cells) for cells in (1024, 4096)),
    *(Family("ivf_pq", nlist=1024, code_bytes=size) for size in (48, 96)),
)


def _faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError('FAISS is not installed: pip install -e ".[bench]"') from exc
    return faiss


def build_index(family: Family, vectors: np.ndarray) -> Any:
    needed = _PER_CELL * max(family.nlist or 0, 2**_CODE_BITS if family.code_bytes else 0)
    if len(vectors) < needed:
        raise ValueError(f"{family.name} needs {needed:,} vectors to learn from, there are {len(vectors):,}")
    faiss = _faiss()
    faiss.omp_set_num_threads(os.cpu_count())
    dim, metric = vectors.shape[1], faiss.METRIC_INNER_PRODUCT  # of unit vectors: their cosine
    match family.kind:
        case "flat":
            index = faiss.IndexFlatIP(dim)
        case "hnsw":
            index = faiss.IndexHNSWFlat(dim, family.m, metric)
            index.hnsw.efConstruction = family.ef_construct
        case "ivf_flat":
            index = faiss.IndexIVFFlat(faiss.IndexFlatIP(dim), dim, family.nlist, metric)
        case "ivf_pq":
            index = faiss.IndexIVFPQ(faiss.IndexFlatIP(dim), dim, family.nlist, family.code_bytes, _CODE_BITS, metric)
    index.train(vectors)  # finds the cells and codes; the others have nothing to learn
    index.add(vectors)
    return index


def index_mb(index: Any) -> float:
    return round(len(_faiss().serialize_index(index)) / 1e6, 1)


def searcher(index: Any, family: Family, effort: int | None, *, originals: np.ndarray | None = None) -> Search:
    """``originals``: ask for more results and put them in the right order with these vectors."""
    faiss = _faiss()
    if family.kind == "hnsw":
        index.hnsw.efSearch = effort
    elif family.nlist:
        index.nprobe = effort

    def search(query: np.ndarray, limit: int) -> list[int]:
        faiss.omp_set_num_threads(1)  # as in Qdrant; by default FAISS spreads one search over all cores. On Linux the setting belongs to the calling thread
        rows = index.search(query[None], limit if originals is None else _RESCORED * limit)[1][0]
        rows = rows[rows >= 0]  # short answers are filled up with -1
        if originals is not None:
            rows = rows[np.argsort(-(originals[rows] @ query), kind="stable")[:limit]]
        return rows.tolist()

    return search


def sweep(corpus: Corpus, questions: Questions, families: Iterable[Family], *, limits: Sequence[int], out: Path) -> None:
    """Build and measure one index after the other. A family whose rows are all there is skipped."""
    version, truth = _faiss().__version__, None
    ready(out / TABLE, COLUMNS)
    for family in families:
        base = {"stamp": run_stamp(corpus.stamp, questions), "faiss": version, "points": len(corpus), **asdict(family)}
        ways = (False, True) if family.code_bytes else (None,)
        settings = [{**base, "effort": effort, "rescore": rescore, "limit": limit} for limit in limits for effort in family.efforts for rescore in ways]
        done = finished(out / TABLE, KEY)
        wanted = [row for row in settings if written(row[column] for column in KEY) not in done]
        if not wanted:
            logger.info("%s: nothing left to measure", family.name)
            continue
        started = time.perf_counter()
        index = build_index(family, corpus.vectors)
        built = time.perf_counter() - started
        costs = {"ram_mb": index_mb(index), "build_s": round(built, 1)}
        truth = truth or exact(corpus.vectors, questions.vectors, max(limits))
        for row in wanted:
            search = searcher(index, family, row["effort"], originals=corpus.vectors if row["rescore"] else None)
            result = measure(search, corpus.vectors, questions, truth, row["limit"])
            if family.kind == "flat" and result["recall_limit"] < 1:
                raise RuntimeError("FAISS compared everything and did not find the exact neighbours: the study cannot be trusted")
            append(out / TABLE, {**row, **result, **costs})
            logger.info("%s effort %s: recall@10 %.3f, p95 %.1f ms", family.name, row["effort"], result["recall10"], result["p95_ms"])
