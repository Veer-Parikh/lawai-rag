"""The FAISS families on small vectors. Without the extra (pip install -e ".[bench]") the tests that build an index are skipped."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from bharat_law.benchmarks.ann import faiss_families
from bharat_law.benchmarks.ann.corpus import Corpus
from bharat_law.benchmarks.ann.faiss_families import GRID, Family, build_index, index_mb, searcher, sweep
from bharat_law.benchmarks.ann.measure import Questions, exact, recall
from tests.unit.ann.conftest import read

needs_faiss = pytest.mark.skipif(importlib.util.find_spec("faiss") is None, reason='needs pip install -e ".[bench]"')
DIM, POINTS = 32, 10_000
FLAT, CELLS, CODES = Family("flat"), Family("ivf_flat", nlist=64), Family("ivf_pq", nlist=64, code_bytes=8)


def unit(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def vectors() -> np.ndarray:
    """In groups, as texts are."""
    rng = np.random.default_rng(1)
    return unit(rng.normal(size=(100, DIM))[rng.integers(100, size=POINTS)] + 0.7 * rng.normal(size=(POINTS, DIM)))


@pytest.fixture(scope="module")
def queries(vectors) -> np.ndarray:
    rng = np.random.default_rng(2)
    return unit(vectors[rng.choice(POINTS, 40, replace=False)] + 0.05 * rng.normal(size=(40, DIM)))


@pytest.fixture
def recall_of(vectors, queries):
    truth = exact(vectors, queries, 10)

    def mean(search) -> float:
        return float(np.mean([recall(vectors, q, search(q, 10), scores, 10) for q, scores in zip(queries, truth.scores, strict=True)]))

    return mean


# -- without FAISS --------------------------------------------------------------------------------------------------------
def test_without_faiss_the_message_says_what_to_install(monkeypatch, vectors) -> None:
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(RuntimeError, match=r'pip install -e "\.\[bench\]"'):
        build_index(FLAT, vectors)


@pytest.mark.parametrize(("family", "needed"), [(Family("ivf_flat", nlist=1024), "39,936"), (Family("ivf_pq", nlist=16, code_bytes=8), "9,984")])
def test_too_few_vectors_for_the_cells(vectors, family, needed) -> None:
    """FAISS only prints a warning, and the cells are then poor."""
    with pytest.raises(ValueError, match=needed):
        build_index(family, vectors[:9_000])


def test_every_family_of_the_grid_has_a_name() -> None:
    """To choose some of them on the command line."""
    assert [family.name for family in GRID] == ["flat", "hnsw_8", "hnsw_16", "hnsw_32", "ivf_flat_1024", "ivf_flat_4096", "ivf_pq_1024_48", "ivf_pq_1024_96"]


def test_the_grid_fits_our_vectors() -> None:
    """384 dimensions, and 300,000 vectors in the small runs."""
    assert {family.kind for family in GRID} == {"flat", "hnsw", "ivf_flat", "ivf_pq"}
    assert [f for f in GRID if f.code_bytes and 384 % f.code_bytes] == []
    assert [f for f in GRID if f.nlist and f.nlist * 39 > 300_000] == []


# -- with FAISS -------------------------------------------------------------------------------------------------------------
@needs_faiss
def test_flat_is_exact(vectors, recall_of) -> None:
    assert recall_of(searcher(build_index(FLAT, vectors), FLAT, None)) == 1.0


@needs_faiss
@pytest.mark.parametrize(("family", "little", "much"), [(Family("hnsw", m=4, ef_construct=40), 10, 200), (CELLS, 1, 32)])
def test_more_effort_finds_more(vectors, recall_of, family, little, much) -> None:
    index = build_index(family, vectors)
    assert recall_of(searcher(index, family, little)) < recall_of(searcher(index, family, much))
    assert recall_of(searcher(index, family, much)) > 0.95


@needs_faiss
def test_all_cells_of_ivf_are_exact(vectors, recall_of) -> None:
    assert recall_of(searcher(build_index(CELLS, vectors), CELLS, 64)) == 1.0


@needs_faiss
def test_codes_are_smaller_and_rescoring_repairs_them(vectors, recall_of) -> None:
    index = build_index(CODES, vectors)
    assert index_mb(index) < index_mb(build_index(FLAT, vectors)) / 4
    assert recall_of(searcher(index, CODES, 64)) < 0.9 < recall_of(searcher(index, CODES, 64, originals=vectors))


@needs_faiss
def test_a_cell_with_fewer_vectors_than_asked_for(vectors) -> None:
    """FAISS fills the answer up with -1, which numpy would read as the last row."""
    found = searcher(build_index(CELLS, vectors), CELLS, 1)(vectors[0], 5_000)
    assert 0 < len(found) < 5_000
    assert min(found) >= 0


@needs_faiss
def test_the_settings_reach_the_index(vectors) -> None:
    index = build_index(Family("hnsw", m=8, ef_construct=60), vectors[:500])
    assert (index.hnsw.efConstruction, index.hnsw.nb_neighbors(1)) == (60, 8)
    searcher(index, Family("hnsw", m=8, ef_construct=60), 77)
    assert index.hnsw.efSearch == 77


@needs_faiss
def test_a_build_uses_all_cores_and_a_search_one(vectors) -> None:
    """As in Qdrant, where one search gets one thread. By default FAISS spreads a single search over all of them."""
    import faiss

    index = build_index(FLAT, vectors[:500])
    assert faiss.omp_get_max_threads() == os.cpu_count()
    searcher(index, FLAT, None)(vectors[0], 10)
    assert faiss.omp_get_max_threads() == 1


# -- the study ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def run(vectors, queries, tmp_path):
    corpus = Corpus(vectors, np.array([str(n) for n in range(POINTS)], dtype="S36"), {}, "abcd1234")
    questions = Questions([f"q{n}" for n in range(len(queries))], np.array(["question", "passage"] * (len(queries) // 2)), queries)

    def start(*families: Family, limits=(10,)) -> list[dict[str, str]]:
        sweep(corpus, questions, families, limits=limits, out=tmp_path)
        return read(tmp_path / "faiss.csv")

    return start


@needs_faiss
def test_every_setting_gives_one_row(run) -> None:
    rows = run(FLAT, CODES, limits=(10, 20))
    flat, codes = [r for r in rows if r["kind"] == "flat"], [r for r in rows if r["kind"] == "ivf_pq"]
    assert [(r["limit"], r["recall10"], r["effort"], r["rescore"]) for r in flat] == [("10", "1.0", "", ""), ("20", "1.0", "", "")]
    assert len(codes) == 2 * len(CODES.efforts) * 2  # limits × efforts × with and without rescoring
    assert {r["rescore"] for r in codes} == {"False", "True"}
    assert flat[0]["stamp"].startswith("abcd1234-")
    assert flat[0]["points"] == str(POINTS)
    assert float(codes[0]["ram_mb"]) < float(flat[0]["ram_mb"]) / 4
    assert float(flat[0]["build_s"]) >= 0


@needs_faiss
def test_flat_that_is_not_exact_stops_the_run(run, tmp_path, monkeypatch) -> None:
    """Then the truth, or the measuring, is wrong."""
    monkeypatch.setattr(faiss_families, "searcher", lambda *args, **kwargs: lambda query, limit: list(range(limit)))
    with pytest.raises(RuntimeError, match="cannot be trusted"):
        run(FLAT)
    assert not (tmp_path / "faiss.csv").exists()


@needs_faiss
def test_a_second_run_measures_only_what_is_missing(run, tmp_path: Path, monkeypatch, caplog) -> None:
    caplog.set_level("INFO")
    rows = run(FLAT, CELLS)
    table = tmp_path / "faiss.csv"
    table.write_text("\n".join(table.read_text(encoding="utf-8").splitlines()[:-1]) + "\n", encoding="utf-8")
    built = []
    monkeypatch.setattr(faiss_families, "build_index", lambda family, vectors: built.append(family) or build_index(family, vectors))
    again = run(FLAT, CELLS)
    assert built == [CELLS]
    assert "flat: nothing left to measure" in caplog.text
    assert [(r["kind"], r["effort"]) for r in again] == [(r["kind"], r["effort"]) for r in rows]
