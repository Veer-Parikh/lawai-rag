"""The measurement of written answers: what counts, and what is reported as a problem."""
from __future__ import annotations

from bharat_law.benchmarks.answers import measure, problems, summary, uncached
from bharat_law.benchmarks.smoke import SmokeQuery
from bharat_law.core.config import Settings
from bharat_law.generation.llm import LLMUnavailable
from bharat_law.query.types import QuestionError
from tests.unit.generation.test_stream import RESULT, WRONG, Gate, Pieces, Search, make, replace, store  # noqa: F401

QUERIES = [SmokeQuery(id=str(n), intent="conceptual", query="what is murder") for n in range(3)]


async def test_every_question_is_asked_anew_and_at_a_pace_that_nobody_has_to_wait_for(make):  # noqa: F811
    waits = []

    async def sleep(seconds):
        waits.append(seconds)
    search = Search()
    rows = await measure(make(search)[0], QUERIES, pace_s=100, sleep=sleep)
    assert [(r["id"], r["state"], r["source"]) for r in rows] == [(q.id, "answered", "llm") for q in QUERIES] and search.fresh == [True] * 3
    assert len(waits) == 2 and all(99 < w <= 100 for w in waits)  # not before the first
    assert rows[0]["words"] > 5 and rows[0]["first_token"] <= rows[0]["total"]


async def test_only_what_the_model_wrote_is_in_the_times(make):  # noqa: F811
    waits = []

    async def sleep(seconds):
        waits.append(seconds)
    low = Search(replace(RESULT, gate=Gate("LOW", (), None)))
    rows = await measure(make(low)[0], QUERIES, pace_s=100, sleep=sleep) + await measure(make()[0], QUERIES[:1], pace_s=100, sleep=sleep)
    assert [r["state"] for r in rows] == ["abstained"] * 3 + ["answered"] and waits == []  # the model was not asked, so nobody has to wait
    assert {name: stats["n"] for name, stats in summary(rows).items()} == {"search": 1, "model": 1, "first_token": 1, "total": 1}


async def test_problems(make):  # noqa: F811
    failed = await measure(make(llm=Pieces(LLMUnavailable("no")))[0], QUERIES[:1], pace_s=0)
    withheld = await measure(make(llm=Pieces(WRONG))[0], QUERIES[:1], pace_s=0)
    refused = await measure(make(Search(error=QuestionError("empty")))[0], QUERIES[:1], pace_s=0)
    assert problems(failed) == ["0: unavailable"] and "unsupported_reference" in problems(withheld)[0] and problems(refused) == ["0: QuestionError"]
    slow = [{"id": str(n), "state": "answered", "source": "llm", "flags": [], "search": 1, "model": 1, "first_token": 1600, "total": 7000} for n in range(3)]
    assert len(problems(slow)) == 2 and problems([{**r, "first_token": 1500, "total": 6000} for r in slow]) == []


def test_no_cache_is_asked_and_the_rest_stays_as_it_is():
    """A client for a Redis that was not there tried for 26 seconds, and the benchmark counted them as the time of the answer."""
    settings = Settings(_env_file=None, flags={"query": {"multi_query": True}})
    flags = uncached(settings).flags
    assert not any((flags.cache.exact, flags.cache.embedding, flags.cache.retrieval, flags.cache.semantic))
    assert flags.model_copy(update={"cache": settings.flags.cache}) == settings.flags and settings.flags.cache.exact
