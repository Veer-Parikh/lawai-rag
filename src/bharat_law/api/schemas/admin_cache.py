from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class CacheLayerOut(BaseModel):
    layer: str
    on: bool  # the flag; a layer that is switched off is never asked
    hits: int
    misses: int
    errors: int  # Redis did not answer: the question was searched as if nothing were stored
    not_stored: int
    mean_hit_ms: float | None  # from the question to the stored result; None without a hit, and for vectors, which save one step only


class CacheOut(BaseModel):
    since: datetime  # the counters start again with the service
    ttl_s: int
    vector_ttl_s: int
    layers: list[CacheLayerOut]
