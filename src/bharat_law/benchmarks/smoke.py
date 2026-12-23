"""Run the smoke queries against the live index and show what comes back.

    python -I -m bharat_law.benchmarks.smoke [--set concept-dev] [--only exact-ipc-302 ...] [--repeat N] [--out report.json]

``--set concept-dev`` and ``concept-held-out`` ask concept questions in everyday words (concept_queries.yaml). The held-out half says
whether a change of the search works in general; never tune on it.

Exits 1 when an expected provision is missing, the gate's verdict is not an acceptable one, or the question was read as another intent. The questions are our own, so
printing them does not break rule R5.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import sys
import time
from collections.abc import Sequence
from importlib.resources import files
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from bharat_law.core.clients import close_clients, open_clients
from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging
from bharat_law.generation.llm import make_llm
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.query.plan import Planner
from bharat_law.query.types import QueryPlan, plan_from_text
from bharat_law.retrieval.orchestrator import Retriever
from bharat_law.retrieval.types import RetrievalResult, SearchFilters


class SmokeQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: str | None = None  # of the concept questions: "dev" or "held_out"
    intent: str
    query: str
    expect: tuple[str, ...] = ()
    tier: tuple[str, ...] = ()
    route: str | None = None  # what must have been done: "fast", "search", "clarify" or "refuse"
    after: str | None = None  # an earlier question of the same conversation: needs an LLM
    filters: SearchFilters = SearchFilters()


SETS = {"smoke": ("smoke_queries.yaml", None), "concept-dev": ("concept_queries.yaml", "dev"),
        "concept-held-out": ("concept_queries.yaml", "held_out")}


def load_queries(name: str = "smoke") -> list[SmokeQuery]:
    if name not in SETS:
        raise ValueError(f"no such set: {name} (there are {', '.join(SETS)})")
    filename, split = SETS[name]
    text = files("bharat_law.benchmarks").joinpath(filename).read_text(encoding="utf-8")
    return [q for item in yaml.safe_load(text) if (q := SmokeQuery.model_validate(item)).split == split]


def percentile(values: Sequence[float], percent: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * percent / 100) - 1)]


def _shows(anchor: str, expected: str) -> bool:
    """``expected`` ending in ":" is a prefix ("sc:" = any judgment)."""
    return anchor.startswith(expected) if expected.endswith(":") else anchor == expected


def first_hit(query: Any, result: Any) -> int | None:
    """The place of the first expected provision in the evidence, from 1."""
    return next((n for n, e in enumerate(result.evidence, 1) if any(_shows(e.anchor, wanted) for wanted in query.expect)), None)


def failures(query: Any, result: Any, plan: QueryPlan | None = None) -> list[str]:
    problems = []
    if plan is not None and plan.intent != query.intent:
        problems.append(f"read as {plan.intent}, not {query.intent}")
    if query.route and result.route != query.route:
        problems.append(f"went the way of {result.route}, not {query.route}")
    if query.expect and first_hit(query, result) is None:
        problems.append(f"none of {', '.join(query.expect)} in the evidence")
    if query.tier and result.gate.tier not in query.tier:
        problems.append(f"gate says {result.gate.tier}, not {' or '.join(query.tier)}")
    return problems


def _show(query: SmokeQuery, plan: QueryPlan, result: RetrievalResult, problems: list[str]) -> str:
    top = "-" if result.gate.top_score is None else f"{result.gate.top_score:.3f}"
    how = result.route if result.route != "search" else "reranked" if result.reranked else "agreed"
    verdict, took = "FAIL" if problems else "ok  ", result.timings_ms["total"]
    lines = [f"{verdict} {query.id:24} {result.gate.tier:6} {top:>5} {how:8} {took:6.0f} ms  {plan.intent:15} {query.query}"]
    lines += [f"       {step.name}: {step.detail}" for step in plan.steps if step.name != "normalize"]
    lines += [f"       > {s.text}" for s in result.answer.statements] if result.answer else []
    labels = {c.number: c.label for c in result.citations}
    lines += [f"       {'+' if e.relation else ' '} {e.anchor:34} {e.status:17} {'-' if e.score is None else f'{e.score:.3f}':5} "
              f"[{e.citation}] {labels.get(e.citation or 0, '')}{' (trimmed)' if e.trimmed else ''}" for e in result.evidence]
    lines += [f"       ! {text}" for text in (*problems, *result.gate.reasons, *result.warnings)]
    return "\n".join(lines)


async def run(settings: Settings, queries: Sequence[SmokeQuery], *, repeat: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    crosswalk = CrosswalkStore(settings.paths.state_dir / "crosswalk.sqlite3")
    clients = await open_clients(settings)
    retriever = Retriever(clients.qdrant, settings, crosswalk=crosswalk.all, crosswalk_state=crosswalk.state)
    planner = Planner(settings, embed=retriever.embed_queries, make_llm=lambda: make_llm(settings, purpose="api"))
    rows: list[dict[str, Any]] = []
    timings: dict[str, list[float]] = {}
    try:
        await retriever.retrieve(plan_from_text("warm up"))  # loads the models
        for query in queries:
            session = f"smoke-{query.id}"
            if query.after:
                await planner.plan(query.after, session=session)
            for turn in range(repeat):
                started = time.perf_counter()
                plan = await planner.plan(query.query, filters=query.filters, session=session if query.after else None)
                plan = await planner.widen(plan)
                planned = (time.perf_counter() - started) * 1000
                result = await retriever.retrieve(plan)
                spent = {"plan (LLM)" if query.after else "plan": planned, **result.timings_ms}
                if result.route != "search":
                    spent = {f"{result.route}: plan + answer": planned + result.timings_ms["total"]} if not query.after else {}
                for name, value in spent.items():
                    timings.setdefault(name, []).append(value)
                if turn == 0:
                    problems = failures(query, result, plan)
                    print(_show(query, plan, result, problems))
                    rows.append({"id": query.id, "intent": plan.intent, "decided_by": plan.decided_by, "route": result.route, "tier": result.gate.tier, "score": result.gate.top_score,
                                 "evidence": [e.anchor for e in result.evidence], "citations": [c.label for c in result.citations],
                                 "first_hit": first_hit(query, result) if query.expect else 0, "problems": problems,
                                 "tokens": sum(e.tokens for e in result.evidence), "reranked": result.reranked})
    finally:
        await retriever.close()
        await close_clients(clients)
    summary = {name: {"p50": percentile(v, 50), "p95": percentile(v, 95), "n": len(v)} for name, v in timings.items()}
    return rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.benchmarks.smoke")
    parser.add_argument("--set", choices=list(SETS), default="smoke", dest="name")
    parser.add_argument("--only", nargs="*", default=None, metavar="ID")
    parser.add_argument("--repeat", type=int, default=1, help="runs per question, for steadier timings")
    parser.add_argument("--out", default=None, help="also write the results as JSON")
    args = parser.parse_args(argv)
    configure_logging()
    if isinstance(sys.stdout, io.TextIOWrapper):  # names in Hindi, and letters the Windows console does not have
        sys.stdout.reconfigure(errors="replace")
    queries = [q for q in load_queries(args.name) if args.only is None or q.id in args.only]
    rows, summary = asyncio.run(run(get_settings(), queries, repeat=args.repeat))
    failed = [row["id"] for row in rows if row["problems"]]
    print(f"\n{len(rows) - len(failed)} of {len(rows)} as expected" + (f"; failed: {', '.join(failed)}" if failed else ""))
    if hits := [row["first_hit"] for row in rows if row["first_hit"] != 0]:  # 0: nothing was expected
        found = [n for n in hits if n]
        print(f"an expected provision was shown for {len(found)} of {len(hits)}, mean reciprocal rank {sum(1 / n for n in found) / len(hits):.3f}")
    for name, stats in summary.items():
        print(f"  {name:22} p50 {stats['p50']:7.1f} ms   p95 {stats['p95']:7.1f} ms   n={stats['n']}")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as file:
            json.dump({"queries": rows, "timings_ms": summary}, file, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
