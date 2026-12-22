"""Run the smoke queries against the live index and show what comes back.

    python -I -m bharat_law.benchmarks.smoke [--only exact-ipc-302 ...] [--repeat N] [--out report.json]

Exits 1 when an expected provision is missing or the gate's verdict is not an acceptable one. The questions are our own, so
printing them does not break rule R5.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from collections.abc import Sequence
from importlib.resources import files
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from bharat_law.core.clients import close_clients, open_clients
from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.types import plan_from_text
from bharat_law.retrieval.orchestrator import Retriever
from bharat_law.retrieval.types import RetrievalResult, SearchFilters


class SmokeQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    intent: str
    query: str
    expect: tuple[str, ...] = ()
    tier: tuple[str, ...] = ()
    filters: SearchFilters = SearchFilters()


def load_queries() -> list[SmokeQuery]:
    text = files("bharat_law.benchmarks").joinpath("smoke_queries.yaml").read_text(encoding="utf-8")
    return [SmokeQuery.model_validate(item) for item in yaml.safe_load(text)]


def percentile(values: Sequence[float], percent: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]


def _shows(anchor: str, expected: str) -> bool:
    """``expected`` ending in ":" is a prefix ("sc:" = any judgment)."""
    return anchor.startswith(expected) if expected.endswith(":") else anchor == expected


def failures(query: Any, result: Any) -> list[str]:
    problems = []
    anchors = [e.anchor for e in result.evidence]
    if query.expect and not any(_shows(a, e) for a in anchors for e in query.expect):
        problems.append(f"none of {', '.join(query.expect)} in the evidence")
    if query.tier and result.gate.tier not in query.tier:
        problems.append(f"gate says {result.gate.tier}, not {' or '.join(query.tier)}")
    return problems


def _show(query: SmokeQuery, result: RetrievalResult, problems: list[str]) -> str:
    top = "-" if result.gate.top_score is None else f"{result.gate.top_score:.3f}"
    how = "reranked" if result.reranked else "agreed"
    verdict, took = "FAIL" if problems else "ok  ", result.timings_ms["total"]
    lines = [f"{verdict} {query.id:24} {result.gate.tier:6} {top:>5} {how:8} {took:6.0f} ms  {query.query}"]
    lines += [f"       {'+' if e.relation else ' '} {e.anchor:34} {e.status:17} "
              f"{'' if e.score is None else f'{e.score:.3f}'}{' (trimmed)' if e.trimmed else ''}" for e in result.evidence]
    lines += [f"       ! {text}" for text in (*problems, *result.gate.reasons, *result.warnings)]
    return "\n".join(lines)


async def run(settings: Settings, queries: Sequence[SmokeQuery], *, repeat: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    crosswalk = CrosswalkStore(settings.paths.state_dir / "crosswalk.sqlite3")
    clients = await open_clients(settings)
    retriever = Retriever(clients.qdrant, settings, crosswalk=crosswalk.all)
    rows: list[dict[str, Any]] = []
    timings: dict[str, list[float]] = {}
    try:
        await retriever.retrieve(plan_from_text("warm up"))  # loads the models
        for query in queries:
            for turn in range(repeat):
                result = await retriever.retrieve(plan_from_text(query.query, query.filters))
                for name, value in result.timings_ms.items():
                    timings.setdefault(name, []).append(value)
                if turn == 0:
                    problems = failures(query, result)
                    print(_show(query, result, problems))
                    rows.append({"id": query.id, "tier": result.gate.tier, "score": result.gate.top_score,
                                 "evidence": [e.anchor for e in result.evidence], "problems": problems,
                                 "tokens": sum(e.tokens for e in result.evidence), "reranked": result.reranked})
    finally:
        await retriever.close()
        await close_clients(clients)
    summary = {name: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)} for name, v in timings.items()}
    return rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.benchmarks.smoke")
    parser.add_argument("--only", nargs="*", default=None, metavar="ID")
    parser.add_argument("--repeat", type=int, default=1, help="runs per question, for steadier timings")
    parser.add_argument("--out", default=None, help="also write the results as JSON")
    args = parser.parse_args(argv)
    configure_logging()
    queries = [q for q in load_queries() if args.only is None or q.id in args.only]
    rows, summary = asyncio.run(run(get_settings(), queries, repeat=args.repeat))
    failed = [row["id"] for row in rows if row["problems"]]
    print(f"\n{len(rows) - len(failed)} of {len(rows)} as expected" + (f"; failed: {', '.join(failed)}" if failed else ""))
    for name, stats in summary.items():
        print(f"  {name:8} p50 {stats['p50']:7.1f} ms   p95 {stats['p95']:7.1f} ms   n={stats['n']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump({"queries": rows, "timings_ms": summary}, file, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
