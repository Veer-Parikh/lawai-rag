"""Smaller copies of the vectors: what Qdrant is told to build, and which query settings make sense with each kind.

A search compares the small copies, which stay in memory. The originals stay on the disk and are read only to put the best results in the right order (rescoring).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from qdrant_client import models

Kind = Literal["none", "int8", "binary", "binary2", "turbo4"]
KINDS: tuple[Kind, ...] = get_args(Kind)  # the first three are the spec's; binary with 2 bits and TurboQuant with 4 bits are extras
OVERSAMPLING = (1.0, 2.0, 4.0)  # how many times ``limit`` results are read again from the originals


def quantization_config(kind: Kind) -> Any | None:
    memory = models.Memory.PINNED  # said every time: by default the copy lies where the originals lie, on the disk
    encoding, bits = models.BinaryQuantizationEncoding, models.TurboQuantBitSize
    match kind:
        case "none":
            return None
        case "int8":
            return models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, memory=memory))
        case "binary":
            return models.BinaryQuantization(binary=models.BinaryQuantizationConfig(encoding=encoding.ONE_BIT, memory=memory))
        case "binary2":
            return models.BinaryQuantization(binary=models.BinaryQuantizationConfig(encoding=encoding.TWO_BITS, memory=memory))
        case "turbo4":
            return models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig(bits=bits.BITS4, memory=memory))


def kind_of(config: Any | None) -> Kind:
    """The kind a collection was built with."""
    match config:
        case None:
            return "none"
        case models.ScalarQuantization():
            return "int8"
        case models.BinaryQuantization() if config.binary.encoding in (None, models.BinaryQuantizationEncoding.ONE_BIT):
            return "binary"
        case models.BinaryQuantization() if config.binary.encoding == models.BinaryQuantizationEncoding.TWO_BITS:
            return "binary2"
        case models.TurboQuantization() if config.turbo.bits == models.TurboQuantBitSize.BITS4:
            return "turbo4"
    raise ValueError(f"the study does not know this kind of {type(config).__name__}")


def originals_memory(kind: Kind) -> models.Memory:
    return models.Memory.CACHED if kind == "none" else models.Memory.COLD


@dataclass(frozen=True)
class Knobs:
    """What can change from one query to the next."""

    hnsw_ef: int
    rescore: bool | None = None  # None: there is no quantized copy
    oversampling: float | None = None

    def params(self, *, acorn: bool = False) -> models.SearchParams:
        """Rescoring is always said: int8 does not do it by default, binary does."""
        quantized = None if self.rescore is None else models.QuantizationSearchParams(rescore=self.rescore, oversampling=self.oversampling)
        return models.SearchParams(hnsw_ef=self.hnsw_ef, quantization=quantized, acorn=models.AcornSearchParams(enable=True) if acorn else None)


def knobs_for(kind: Kind, hnsw_efs: Sequence[int]) -> list[Knobs]:
    if kind == "none":
        return [Knobs(ef) for ef in hnsw_efs]
    return [Knobs(ef, *how) for ef in hnsw_efs for how in ((False, None), *((True, times) for times in OVERSAMPLING))]


def usual(kind: Kind, hnsw_ef: int) -> Knobs:
    """One reasonable setting, for a study of something else."""
    return Knobs(hnsw_ef) if kind == "none" else Knobs(hnsw_ef, True, 2.0)
