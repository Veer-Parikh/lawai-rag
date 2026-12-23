"""How fast is a stored result, is it the right one, and does it equal a new one?

    python -I -m bharat_law.benchmarks.cache [--questions 30] [--repeat 5] [--out report.json]

1. Labelled pairs (cache_pairs.yaml): how many questions would get the answer of another question, for both guards. Needs the model only.
2. Live index and Redis: each question is searched once and then asked again. Then the reworded questions of the pairs that count as similar.

Exits 1 if a wrong answer would be given, if a stored result differs from the original, or if the p95 of a layer is above 60 ms.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from importlib.resources import files
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from bharat_law.benchmarks.smoke import load_queries, percentile
from bharat_law.cache.embedding import VectorCache
from bharat_law.cache.keys import guard_key
from bharat_law.cache.search import CachedSearch, Caches
from bharat_law.core.clients import close_clients, open_clients
from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging
from bharat_law.generation.llm import make_llm
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.plan import Planner
from bharat_law.retrieval.orchestrator import Retriever

LIMIT_MS = 60.0  # spec §5.13
GUARDS: tuple[Literal["entities", "wording"], ...] = ("entities", "wording")


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid")

    same: bool
    kind: str
    a: str
    b: str


def load_pairs() -> list[Pair]:
    text = files("bharat_law.benchmarks").joinpath("cache_pairs.yaml").read_text(encoding="utf-8")
    return [Pair.model_validate(item) for item in yaml.safe_load(text)]


async def judge(planner: Planner, retriever: Retriever, pairs: Sequence[Pair], threshold: float) -> list[dict[str, Any]]:
    """For each pair the similarity, and per guard whether the second question would get the answer of the first."""
    rows = []
    for pair in pairs:
        plans = [await planner.plan(text) for text in (pair.a, pair.b)]
        one, other = await retriever.embed_queries([p.text for p in plans])
        similarity = float(one @ other)
        searched = all(p.route == "search" for p in plans)
        verdicts: dict[str, Any] = {g: searched and similarity >= threshold and guard_key("", plans[0], g) == guard_key("", plans[1], g) for g in GUARDS}
        rows.append({**pair.model_dump(), "similarity": round(similarity, 4), **verdicts})
    return rows


async def run(settings: Settings, *, questions: int, repeat: int) -> dict[str, Any]:
    clients = await open_clients(settings)
    crosswalk = CrosswalkStore(settings.paths.state_dir / "crosswalk.sqlite3")
    caches = Caches(clients.redis, settings)
    # remembers only the last vector: a user's new wording has to be embedded, and so has every question here
    last_only = VectorCache(None, settings.model_copy(update={"embed": settings.embed.model_copy(update={"query_cache_size": 1})}))
    retriever = Retriever(clients.qdrant, settings, crosswalk=crosswalk.all, crosswalk_state=crosswalk.state, vectors=last_only)
    planner = Planner(settings, embed=retriever.embed_queries, make_llm=lambda: make_llm(settings, purpose="api"))
    search = CachedSearch(planner, retriever, settings, results=caches.results, similar=caches.similar)
    times: dict[str, list[float]] = {}
    problems: list[str] = []

    async def ask(question: str, *, fresh: bool = False, **options: Any) -> Any:
        started = time.perf_counter()
        found = await search.find(question, fresh=fresh, **options)
        layer = found.hit.layer if found.hit else "searched" if found.result.route == "search" else found.result.route
        times.setdefault(layer, []).append((time.perf_counter() - started) * 1000)
        return found

    try:
        await search.find("warm up the models", fresh=True)
        await caches.similar.find("0" * 64, (await retriever.embed_queries(["warm up"]))[0])  # makes the index if Redis has none yet
        chosen = [q for q in load_queries() if not q.after]
        for query in chosen[::max(1, len(chosen) // questions)]:
            first = await ask(query.query, filters=query.filters, fresh=True)
            if first.result.route in ("clarify", "refuse"):
                continue
            for _ in range(repeat):
                again = await ask(query.query, filters=query.filters)
                if again.hit is None:
                    problems.append(f"{query.id}: was not found again")
                elif replace(again.result, timings_ms={}) != replace(first.result, timings_ms={}):
                    problems.append(f"{query.id}: the stored result differs")
        pairs = await judge(planner, retriever, load_pairs(), settings.flags.cache.semantic_threshold)
        guard = settings.flags.cache.semantic_guard
        similar = [p for p in pairs if p[guard]]
        for pair in similar:
            await ask(pair["a"], fresh=True)
        for _ in range(repeat):
            for pair in similar:
                if (await ask(pair["b"])).hit is None:
                    problems.append(f"{pair['b']!r} did not get the answer of {pair['a']!r}")
    finally:
        await retriever.close()
        await close_clients(clients)
    problems += [f"{p['b']!r} would get the answer of {p['a']!r}" for p in pairs if p[guard] and not p["same"]]
    timings = {name: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)} for name, v in times.items()}
    problems += [f"{layer}: p95 is {timings[layer]['p95']:.0f} ms" for layer in ("retrieval", "semantic") if layer in timings and timings[layer]["p95"] > LIMIT_MS]
    return {"pairs": pairs, "timings_ms": timings, "problems": problems}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.benchmarks.cache")
    parser.add_argument("--questions", type=int, default=30, help="how many of the smoke questions to ask")
    parser.add_argument("--repeat", type=int, default=5, help="how often each is asked again")
    parser.add_argument("--out", default=None, help="also write the results as JSON")
    args = parser.parse_args(argv)
    configure_logging()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    report = asyncio.run(run(get_settings(), questions=args.questions, repeat=args.repeat))
    counts = Counter(p["same"] for p in report["pairs"])
    for guard in GUARDS:
        hit = Counter(p["same"] for p in report["pairs"] if p[guard])
        print(f"guard {guard:8}  wrong answers {hit[False]:2} of {counts[False]}   right hits {hit[True]:2} of {counts[True]}")
        for p in report["pairs"]:
            if p[guard] and not p["same"]:
                print(f"    {p['similarity']:.3f}  {p['a']}  |  {p['b']}")
    for name, stats in report["timings_ms"].items():
        print(f"  {name:12} p50 {stats['p50']:7.1f} ms   p95 {stats['p95']:7.1f} ms   n={stats['n']}")
    for problem in report["problems"]:
        print(f"  ! {problem}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=1, ensure_ascii=False)
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
