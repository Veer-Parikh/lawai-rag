"""What is sent to Qdrant for each kind of quantization. Its own defaults differ from kind to kind, so nothing is left to them."""
from __future__ import annotations

import pytest
from qdrant_client import models

from bharat_law.benchmarks.ann.quantization import (
    KINDS,
    Knobs,
    kind_of,
    knobs_for,
    quantization_config,
    usual,
)
from bharat_law.core.config import RetrievalSettings
from bharat_law.retrieval.qdrant_store import originals_memory


@pytest.mark.parametrize("kind", KINDS[1:])
def test_the_quantized_copy_is_in_memory_and_the_originals_are_on_the_disk(kind) -> None:
    [inner] = quantization_config(kind).model_dump(exclude_none=True).values()
    assert inner["memory"] == models.Memory.PINNED
    assert originals_memory(kind) == models.Memory.COLD


def test_without_a_quantized_copy_the_originals_are_in_memory() -> None:
    assert quantization_config("none") is None
    assert originals_memory("none") == models.Memory.CACHED


def test_the_kinds_are_what_their_names_say() -> None:
    assert quantization_config("int8").scalar.type == models.ScalarType.INT8
    assert quantization_config("binary").binary.encoding == models.BinaryQuantizationEncoding.ONE_BIT
    assert quantization_config("binary2").binary.encoding == models.BinaryQuantizationEncoding.TWO_BITS
    assert quantization_config("turbo4").turbo.bits == models.TurboQuantBitSize.BITS4
    assert KINDS == ("none", "int8", "binary", "binary2", "turbo4")


@pytest.mark.parametrize("kind", KINDS)
def test_the_kind_is_read_back_from_a_collection(kind) -> None:
    assert kind_of(quantization_config(kind)) == kind


def test_a_quantization_the_study_does_not_know_is_an_error() -> None:
    product = models.ProductQuantization(product=models.ProductQuantizationConfig(compression=models.CompressionRatio.X16))
    with pytest.raises(ValueError, match="ProductQuantization"):
        kind_of(product)


def test_oversampling_is_only_tried_with_rescoring() -> None:
    """Without rescoring the extra results are thrown away again."""
    assert knobs_for("none", [64, 128]) == [Knobs(64), Knobs(128)]
    assert knobs_for("int8", [64]) == [Knobs(64, False, None), Knobs(64, True, 1.0), Knobs(64, True, 2.0), Knobs(64, True, 4.0)]


def test_rescoring_is_always_said() -> None:
    """int8 does not rescore unless it is asked to; binary does unless it is asked not to."""
    off, on = Knobs(64, False).params(), Knobs(64, True, 2.0).params()
    assert (off.hnsw_ef, off.quantization.rescore, off.quantization.oversampling) == (64, False, None)
    assert (on.hnsw_ef, on.quantization.rescore, on.quantization.oversampling) == (64, True, 2.0)
    assert Knobs(64).params().quantization is None


def test_acorn_is_only_on_when_asked_for() -> None:
    assert Knobs(64).params().acorn is None
    assert Knobs(64).params(acorn=True).acorn.enable is True


def test_the_usual_setting_is_the_one_of_the_search() -> None:
    assert usual("none", RetrievalSettings()) == Knobs(128)
    assert usual("int8", RetrievalSettings(hnsw_ef=64, oversampling=4.0)) == Knobs(64, True, 4.0)
    assert usual("binary", RetrievalSettings(rescore=False)) == Knobs(128, False, None)
