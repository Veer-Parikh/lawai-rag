"""How long does a user wait for a written answer, and what becomes of it? Asks the real language model.

    python -I -m bharat_law.benchmarks.answers [--set smoke] [--only ID ...] [--limit 20] [--out report.json]

Each question goes the whole way: input guardrail, search, evidence gate, model, output guardrail. Nothing comes from a cache. Questions are asked one after
the other, at a pace at which the free tier lets nobody wait. An answer costs one request of the daily budget; what needs no model costs none.

Exits 1 if an answer failed or was withheld, or if the p95 is above the budget of the spec (first token 1.5 s, whole answer 6 s). The questions are our own, so
printing them and the answers does not break rule R5.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import sys
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import aclosing
from typing import Any

from bharat_law.benchmarks.smoke import SETS, SmokeQuery, load_queries, percentile
from bharat_law.cache.search import CachedSearch, Caches
from bharat_law.core.clients import close_clients, open_clients
from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging
from bharat_law.generation.llm import LazyLLM, LLMRequest, make_llm
from bharat_law.generation.stream import Answerer, Failed, Final
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.plan import Planner
from bharat_law.query.types import QuestionError
from bharat_law.retrieval.orchestrator import Retriever

BUDGET_MS = {"first_token": 1500.0, "total": 6000.0}  # spec §5.13, p95 for a single user


async def measure(answerer: Answerer, queries: Sequence[SmokeQuery], *, pace_s: float, sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                  show: Callable[[dict[str, Any]], None] = lambda row: None) -> list[dict[str, Any]]:
    """``pace_s``: at least so long between two requests to the model."""
    rows: list[dict[str, Any]] = []
    asked = None
    for query in queries:
        if asked is not None and (rest := asked + pace_s - time.perf_counter()) > 0:
            await sleep(rest)
        started = time.perf_counter()
        row: dict[str, Any] = {"id": query.id, "query": query.query}
        try:
            prepared = await answerer.prepare(query.query, filters=query.filters, fresh=True)
            async with aclosing(answerer.events(prepared)) as events:
                async for event in events:
                    if isinstance(event, Failed):
                        row |= {"state": "error", "source": "llm", "failure": event.kind, "flags": []}
                    elif isinstance(event, Final):
                        row |= {"state": event.state, "source": event.source, "tier": event.tier, "flags": [(f.kind, f.severe, f.message) for f in event.flags],
                                "cited": event.cited, "notices": event.notices, "words": len(event.text.split()), "text": event.text, **event.timings_ms}
                        row["model"] = row["first_token"] - row["search"]
        except QuestionError as exc:
            row |= {"state": "error", "source": "none", "failure": type(exc).__name__, "flags": []}
        if row["source"] == "llm":
            asked = started
        rows.append(row)
        show(row)
    return rows


def _written(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in rows if r["source"] == "llm" and r["state"] != "error"]


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Milliseconds from the question. "model": from the end of the search to the first word."""
    written = _written(rows)
    times = {name: [r[name] for r in written] for name in ("search", "model", "first_token", "total")} if written else {}
    return {name: {"p50": percentile(v, 50), "p95": percentile(v, 95), "max": max(v), "n": len(v)} for name, v in times.items()}


def problems(rows: Sequence[dict[str, Any]]) -> list[str]:
    found = [f"{r['id']}: {r['failure']}" for r in rows if r["state"] == "error"]
    found += [f"{r['id']}: withheld ({'; '.join(f'{kind}: {message}' for kind, severe, message in r['flags'] if severe)})" for r in rows if r["state"] == "withheld"]
    times = summary(rows)
    return found + [f"{name}: p95 is {times[name]['p95']:.0f} ms, the budget is {limit:.0f}" for name, limit in BUDGET_MS.items()
                    if name in times and times[name]["p95"] > limit]


def _show(row: dict[str, Any]) -> None:
    print(f"{row['state']:9} {row['source']:7} {row.get('tier', ''):6} search {row.get('search', 0):5.0f}  first {row.get('first_token', 0):5.0f}  total {row.get('total', 0):5.0f} ms"
          f"  {row['id']:24} {row['query']}")
    for line in (row.get("text") or "").splitlines():
        print(f"      | {line}")
    for line in (*(f"{'!!' if severe else '!'} {kind}: {message}" for kind, severe, message in row["flags"]), *row.get("notices", ())):
        print(f"      {line}")


def uncached(settings: Settings) -> Settings:
    """Every question is a new one. A Redis that is not there would do the same, but looking for it takes time, and that time would be measured."""
    off = settings.flags.cache.model_copy(update={"exact": False, "embedding": False, "retrieval": False, "semantic": False})
    return settings.model_copy(update={"flags": settings.flags.model_copy(update={"cache": off})})


async def run(settings: Settings, queries: Sequence[SmokeQuery]) -> list[dict[str, Any]]:
    settings = uncached(settings)
    clients = await open_clients(settings)
    crosswalk = CrosswalkStore(settings.paths.state_dir / "crosswalk.sqlite3")
    caches = Caches(clients.redis, settings)
    llm = LazyLLM(lambda: make_llm(settings, purpose="api"))
    retriever = Retriever(clients.qdrant, settings, crosswalk=crosswalk.all, crosswalk_state=crosswalk.state, vectors=caches.vectors)
    planner = Planner(settings, embed=retriever.embed_queries, make_llm=lambda: llm)
    search = CachedSearch(planner, retriever, settings, results=caches.results, similar=caches.similar)
    answerer = Answerer(search, settings, llm=llm, answers=caches.answers)
    try:
        await search.find("warm up the models", fresh=True)
        started = time.perf_counter()
        await llm.generate(LLMRequest(system="", prompt="Say yes.", model=answerer.model, max_output_tokens=8, thinking_tokens=0))
        print(f"first request of the process: {(time.perf_counter() - started) * 1000:.0f} ms (loads the client library and connects)")
        return await measure(answerer, queries, pace_s=60 / settings.gemini.rpm + 0.5, show=_show)
    finally:
        await retriever.close()
        await close_clients(clients)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.benchmarks.answers")
    parser.add_argument("--set", choices=sorted(SETS), default="smoke")
    parser.add_argument("--only", nargs="*", default=None, help="ids of questions")
    parser.add_argument("--limit", type=int, default=20, help="how many questions, spread over the set")
    parser.add_argument("--out", default=None, help="also write the results as JSON")
    args = parser.parse_args(argv)
    configure_logging()
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    queries = [q for q in load_queries(args.set) if not q.after and (q.id in args.only if args.only else q.route in (None, "search") and "LOW" not in q.tier)]
    if not args.only:
        queries = queries[::max(1, len(queries) // args.limit)][:args.limit]
    rows = asyncio.run(run(get_settings(), queries))
    for name, stats in summary(rows).items():
        print(f"  {name:12} p50 {stats['p50']:6.0f} ms   p95 {stats['p95']:6.0f} ms   max {stats['max']:6.0f} ms   n={stats['n']}")
    found = problems(rows)
    for problem in found:
        print(f"  ! {problem}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump({"rows": rows, "timings_ms": summary(rows), "problems": found}, file, indent=1, ensure_ascii=False)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
