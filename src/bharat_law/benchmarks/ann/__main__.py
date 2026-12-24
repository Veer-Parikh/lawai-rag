"""The study of vector indexes (roadmap Phase 3): recall, speed and memory of Qdrant configurations and FAISS families, on our own vectors.

    python -I -m bharat_law.benchmarks.ann prepare                              vectors, filters and queries, read from the SQLite stores
    python -I -m bharat_law.benchmarks.ann live [--filters]                     the collection in use; it is only searched
    python -I -m bharat_law.benchmarks.ann qdrant [--points 300000] [--m 8 16]  build, measure and delete, in the second Qdrant
    python -I -m bharat_law.benchmarks.ann faiss [--points 300000]              the index families of FAISS (pip install -e ".[bench]")
    python -I -m bharat_law.benchmarks.ann best                                 what is good enough at full size, cheapest first
    python -I -m bharat_law.benchmarks.ann plots                                pictures of the tables (pip install -e ".[bench]")

The second Qdrant: docker compose -f infra/docker-compose.yml --profile bench up -d qdrant-bench
Every finished measurement is a line in reports/ann/*.csv. A command that was stopped can be started again and measures only what is missing. The laptop has to be idle.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from pathlib import Path

import httpx

from bharat_law.benchmarks.ann.corpus import Corpus, export, load, study_dir
from bharat_law.benchmarks.ann.faiss_families import GRID
from bharat_law.benchmarks.ann.faiss_families import sweep as faiss_sweep
from bharat_law.benchmarks.ann.measure import Questions, run_stamp
from bharat_law.benchmarks.ann.plots import draw
from bharat_law.benchmarks.ann.qdrant_sweep import TABLE, URL, Build, bench_client, live, sweep
from bharat_law.benchmarks.ann.quantization import KINDS
from bharat_law.benchmarks.ann.report import FLOOR, choose
from bharat_law.benchmarks.ann.sample import load_questions, sample, save_questions
from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging
from bharat_law.ingest.embedder import make_embedder
from bharat_law.ingest.parent_store import parent_store
from bharat_law.retrieval.qdrant_store import make_sync_client

POLL_S = 1.0  # how often the server is asked whether the graph is ready
_SHOWN = ("collection", "segments_built", "hnsw_ef", "rescore", "oversampling", "recall10_question", "recall10_passage", "recall10_acts", "p95_ms", "ram_mb", "disk_mb")


def http_client(url: str) -> httpx.Client:
    return httpx.Client(base_url=url, timeout=60)


def _limit(text: str) -> int:
    if int(text) < 10:
        raise argparse.ArgumentTypeError("recall@10 needs at least 10 results")
    return int(text)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.benchmarks.ann")
    commands = parser.add_subparsers(dest="command", required=True)
    table = argparse.ArgumentParser(add_help=False)
    table.add_argument("--out", type=Path, default=Path("reports/ann"), help="folder of the result tables")
    limits = argparse.ArgumentParser(add_help=False)
    limits.add_argument("--limit", type=_limit, nargs="+", default=[10, 50], help="results asked for; the search uses 50")
    part = argparse.ArgumentParser(add_help=False)
    part.add_argument("--points", type=int, default=None, help="a random part of the vectors; default: all")
    graph = argparse.ArgumentParser(add_help=False)
    graph.add_argument("--hnsw-ef", type=int, nargs="+", default=[32, 64, 128, 256])
    graph.add_argument("--filters", action="store_true", help="also search inside filters that keep 0.1%% to 100%% of the points")

    commands.add_parser("prepare", parents=[table]).add_argument("--queries", type=int, default=500)
    commands.add_parser("live", parents=[table, limits, graph])
    builds = commands.add_parser("qdrant", parents=[table, limits, graph, part])
    builds.add_argument("--m", type=int, nargs="+", default=[16])
    builds.add_argument("--ef-construct", type=int, nargs="+", default=[128])
    builds.add_argument("--quantization", choices=KINDS, nargs="+", default=["none"])
    builds.add_argument("--segments", type=int, default=1, help="graphs per collection; one is the hardest case, the live collection has two large ones")
    builds.add_argument("--payload", action="store_true", help="with payload and payload indexes, as in the live collection")
    commands.add_parser("faiss", parents=[table, limits, part]).add_argument("--families", choices=[f.name for f in GRID], nargs="+", default=None)
    commands.add_parser("best", parents=[table])
    commands.add_parser("plots", parents=[table])
    return parser


def _prepare(settings: Settings, folder: Path, queries: int) -> None:
    corpus = export(settings, folder)
    store = parent_store(settings, read_only=True)
    try:
        save_questions(folder, sample(store, corpus.ids, make_embedder(settings).embed_query, count=queries))
    finally:
        store.close()
    print(f"{len(corpus):,} vectors and {queries} queries in {folder}")


def _live(settings: Settings, corpus: Corpus, questions: Questions, args: argparse.Namespace) -> None:
    client = make_sync_client(settings)
    try:
        with http_client(settings.qdrant.url) as http:
            live(client, http, settings, corpus, questions, hnsw_efs=args.hnsw_ef, limits=args.limit, out=args.out, filters=args.filters)
    finally:
        client.close()


def _qdrant(settings: Settings, corpus: Corpus, questions: Questions, args: argparse.Namespace) -> None:
    points = min(args.points or len(corpus), len(corpus))
    builds = [Build(points, m, ef, kind, args.segments, args.payload) for m, ef, kind in itertools.product(args.m, args.ef_construct, args.quantization)]
    client, store = bench_client(settings), parent_store(settings, read_only=True)
    try:
        with http_client(URL) as http:
            sweep(client, http, settings, corpus, questions, builds, store=store, hnsw_efs=args.hnsw_ef, limits=args.limit, out=args.out, filters=args.filters, poll_s=POLL_S)
    finally:
        client.close()
        store.close()


def _best(corpus: Corpus, questions: Questions, table: Path) -> int:
    if not table.exists():
        raise FileNotFoundError(f"no {table}: measure something first")
    with table.open(encoding="utf-8", newline="") as file:
        good = choose(csv.DictReader(file), stamp=run_stamp(corpus.stamp, questions), points=len(corpus))
    if not good:
        print(f"nothing that was measured with all {len(corpus):,} points and with payload reaches a recall@10 of {FLOOR}")
        return 1
    lines = [_SHOWN, *(tuple(row[column] or "-" for column in _SHOWN) for row in good)]
    widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
    for line in lines:
        print("  ".join(value.ljust(width) for value, width in zip(line, widths, strict=True)))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging()
    settings = get_settings()
    folder = study_dir(settings)
    if args.command == "prepare":
        _prepare(settings, folder, args.queries)
        return 0
    corpus, questions = load(settings, folder), load_questions(folder)
    match args.command:
        case "live":
            _live(settings, corpus, questions, args)
        case "qdrant":
            _qdrant(settings, corpus, questions, args)
        case "faiss":
            families = [family for family in GRID if args.families is None or family.name in args.families]
            faiss_sweep(corpus.part(args.points or len(corpus)), questions, families, limits=args.limit, out=args.out)
        case "best":
            return _best(corpus, questions, args.out / TABLE)
        case "plots":
            print("\n".join(map(str, draw(args.out, run_stamp(corpus.stamp, questions)))) or "no rows of this corpus and these queries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
