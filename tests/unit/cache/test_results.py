"""What is stored has to come back exactly as it was."""
from __future__ import annotations

import zlib
from dataclasses import replace
from datetime import date

import pytest

from bharat_law.cache.results import ResultStore
from bharat_law.retrieval.types import (
    Answer,
    Candidate,
    Citation,
    DiffPart,
    Evidence,
    Gate,
    RetrievalResult,
    Statement,
)

RESULT = RetrievalResult(
    candidates=[Candidate("c1", "p1", "act:IPC:s302", .99, "reranked", {"doc_id": "indiacode:IPC", "year": 1860, "cited_sections": ["act:IPC:s34"]})],
    evidence=[Evidence("act:IPC:s302", "Section 302", "Whoever commits murder…", "indiacode:IPC", "india_code", "repealed", None, 3, matched=("a", "b"),
                       notes=("Repealed.",), passages=("p",), section="whole", relation="successor", successor_of="act:IPC:s1", citation=1, trimmed=True)],
    gate=Gate("HIGH", ("because",), .99), timings_ms={"total": 12.5}, config_hash="abc", corpus_version="v1", reranked=True, warnings=("w",),
    lists={"dense": [Candidate("c1", "p1", "act:IPC:s302", .8, "dense", {"doc_id": "indiacode:IPC"})]}, route="fast",
    answer=Answer("compare", (Statement("text", ("crosswalk:x",), (2,)),), (DiffPart("added", "fine"),)),
    citations=(Citation(1, "statute", "IPC s. 302", "in full", quote="Whoever", page=71, issued_on=date(1860, 10, 6), retrieved_on=date(2026, 12, 22)),))


@pytest.fixture
def results(store, clock):
    return ResultStore(store, ttl_s=86_400, clock=clock)


async def test_a_result_comes_back_as_it_was_with_its_age(results, redis, clock):
    await results.put("k", RESULT)
    clock.now += 90
    found = await results.get("k")
    assert found.result == RESULT and found.age_s == 90 and redis.ttl["bl:result:k"] == 86_400
    assert await results.get("other") is None


async def test_every_kind_of_value_survives(results):
    for result in (replace(RESULT, evidence=[], answer=None, citations=()), replace(RESULT, gate=Gate("LOW", (), None), route="search")):
        await results.put("k", result)
        assert (await results.get("k")).result == result


async def test_a_damaged_entry_is_a_miss_and_is_said(results, redis, caplog):
    await results.put("k", RESULT)
    for damaged in (b"", b"no zlib", redis.data["bl:result:k"][:40], zlib.compress(b'{"another": "format"}')):
        redis.data["bl:result:k"] = damaged
        assert await results.get("k") is None
    assert "damaged" in caplog.text and "302" not in caplog.text
