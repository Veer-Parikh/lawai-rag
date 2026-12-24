"""The study measures the vectors of the live collection, all of them and in the same order."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from bharat_law.benchmarks.ann import corpus as corpus_module
from bharat_law.benchmarks.ann.corpus import FILTERS, export, load, study_dir
from bharat_law.retrieval.filters import matches
from bharat_law.sources.raw import InsufficientDiskSpace
from tests.unit.ann.conftest import JUDGMENT, vector_of


@pytest.fixture
def folder(settings):
    return study_dir(settings)


def test_the_points_of_the_live_collection_are_exported_in_its_order(library, settings, folder) -> None:
    """Acts first, then judgments that cite a criminal Act, then the others."""
    export(settings, folder)
    corpus = load(settings, folder)
    docs = ["gazette:BNS", "indiacode:IPC", "sc:criminal", "sc:old"]
    chunks = [c for doc in docs for c in library.store.chunks_for(doc)]
    assert corpus.ids.astype(str).tolist() == [c.chunk_id for c in chunks]
    assert np.array_equal(corpus.vectors, np.stack([vector_of(c.embed_text) for c in chunks]))
    assert len(corpus) == 142


def test_masks_say_which_points_a_filter_keeps(library, settings, folder) -> None:
    corpus = export(settings, folder)
    payloads = [c.payload for i in corpus.ids.astype(str) for c in library.store.get_chunks([i]).values()]
    assert set(corpus.masks) == set(FILTERS)
    for name, filters in FILTERS.items():
        assert corpus.masks[name].tolist() == [matches(p, filters) for p in payloads], name
    assert corpus.masks["act"].sum() == 12
    assert corpus.masks["cites_302"].sum() == 60
    assert corpus.masks["in_force"].sum() == 132  # everything but the IPC


def test_a_missing_vector_stops_the_export(library, settings, folder) -> None:
    library.add("sc:broken", ["No vector was made for this passage."], {**JUDGMENT, "year": 2020}, embedded=False)
    with pytest.raises(LookupError, match="sc:broken"):
        export(settings, folder)


def test_an_index_without_documents_is_an_error(settings, folder) -> None:
    from tests.unit.ann.conftest import Library

    Library(settings).close()
    with pytest.raises(LookupError, match="chunks_v1"):
        export(settings, folder)


def test_vectors_that_are_not_of_unit_length_stop_the_export(library, settings, folder) -> None:
    """The scores of the study are dot products; Qdrant compares by angle. Even 0.01% is more than two neighbours often differ."""
    chunk = library.store.chunks_for("sc:old")[5]
    library.vectors.put([chunk.text_hash], 1.0001 * vector_of(chunk.embed_text)[None])
    with pytest.raises(ValueError, match="unit length"):
        export(settings, folder)


def test_a_killed_export_is_not_loaded(library, settings, folder, monkeypatch) -> None:
    export(settings, folder)

    def killed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(np, "savez_compressed", killed)
    with pytest.raises(KeyboardInterrupt):
        export(settings, folder)
    with pytest.raises(FileNotFoundError, match="prepare"):
        load(settings, folder)


def test_vectors_of_another_model_are_refused(library, settings, folder) -> None:
    export(settings, folder)
    about = json.loads((folder / "about.json").read_text(encoding="utf-8"))
    (folder / "about.json").write_text(json.dumps({**about, "model": "another@1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="another@1"):
        load(settings, folder)


def test_an_export_for_other_filters_is_refused(library, settings, folder, monkeypatch) -> None:
    export(settings, folder)
    monkeypatch.setitem(corpus_module.FILTERS, "new", FILTERS["act"])
    with pytest.raises(ValueError, match="other filters"):
        load(settings, folder)


def test_the_stamp_changes_with_the_points_and_the_vectors(library, settings, folder) -> None:
    stamps = [export(settings, folder).stamp, load(settings, folder).stamp, export(settings, folder).stamp]
    [new] = library.add("sc:new", ["One more passage, decided later."], {**JUDGMENT, "year": 2026})
    stamps.append(export(settings, folder).stamp)
    library.vectors.put([new.text_hash], vector_of("the same text, read by another model")[None])
    stamps.append(export(settings, folder).stamp)
    assert stamps[0] == stamps[1] == stamps[2]
    assert len(set(stamps[2:])) == 3


def test_the_stamp_changes_with_what_the_filters_keep(library, settings, folder) -> None:
    """Otherwise the rows measured with the old citations would be taken for finished."""
    def exported() -> tuple[str, list[bytes], int]:
        corpus = export(settings, folder)
        return corpus.stamp, corpus.ids.tolist(), int(corpus.masks["cites_302"].sum())

    stamp, ids, cited = exported()
    library.cite_302_everywhere()
    new_stamp, same_ids, cited_now = exported()
    assert same_ids == ids
    assert (cited, cited_now) == (60, 120)
    assert new_stamp != stamp


def test_a_part_keeps_the_order_and_the_masks(library, settings, folder) -> None:
    corpus = export(settings, folder)
    part = corpus.part(50)
    places = corpus.rows_of(part.ids.astype(str).tolist())
    assert len(part) == 50
    assert places == sorted(set(places))
    assert np.array_equal(part.vectors, corpus.vectors[places])
    assert part.masks["act"].tolist() == corpus.masks["act"][places].tolist()
    assert part.ids.tolist() == corpus.part(50).ids.tolist()  # the same part every time
    assert part.stamp == corpus.stamp


def test_a_part_that_is_not_smaller_is_the_whole(library, settings, folder) -> None:
    corpus = export(settings, folder)
    assert corpus.part(142) is corpus
    assert corpus.part(10_000) is corpus


def test_an_unknown_id_is_an_error(library, settings, folder) -> None:
    with pytest.raises(LookupError, match="not in the export"):
        export(settings, folder).rows_of(["5ce009d9-3256-50d2-a42d-b3564e0bd2f1"])


def test_a_full_disk_stops_the_export(library, settings, folder, monkeypatch) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: (500 * 2**30, 499 * 2**30, 1 * 2**30))
    with pytest.raises(InsufficientDiskSpace):
        export(settings, folder)
    assert not (folder / "vectors.npy").exists()
