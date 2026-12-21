"""The resumable acquisition runner and its CLI.

    python -I -m bharat_law.ingest.acquire --source NAME [--limit N] [--dry-run]

Exit codes: 0 clean, 1 any failure or a stopped run, 2 only manual downloads missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime

from pydantic import ValidationError

from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import INGEST_DOCUMENTS
from bharat_law.core.tracing import stage
from bharat_law.ingest.documents import DocumentRegistry, document_registry
from bharat_law.ingest.ledger import StageLedger, stage_ledger
from bharat_law.sources.base import (
    AcquireContext,
    CorruptSource,
    SourceAdapter,
    SourceItem,
    SourceLayoutChanged,
    Unavailable,
)
from bharat_law.sources.http import FetchError, PoliteClient
from bharat_law.sources.raw import InsufficientDiskSpace, RawStore
from bharat_law.sources.registry import DisallowedSource, SourceRegistry

logger = get_logger(__name__)

# Errors that fail one item; the run goes on. Anything else is a bug and stops the run loudly.
_ITEM_ERRORS = (FetchError, SourceLayoutChanged, CorruptSource, DisallowedSource, ValidationError)


@dataclass
class AcquireReport:
    source: str
    discovered: int = 0
    fetched: int = 0
    skipped: int = 0
    failed: int = 0
    manual_missing: int = 0
    registered: int = 0
    bytes: int = 0
    stopped: str | None = None


ADAPTERS: dict[str, Callable[[Settings], SourceAdapter]] = {}


def _register_default_adapters() -> None:
    from bharat_law.sources.hc_aws import make_t4
    from bharat_law.sources.sc_aws import make_t3
    from bharat_law.sources.t0 import make_t0
    from bharat_law.sources.t1 import make_t1
    from bharat_law.sources.t2 import make_t2

    ADAPTERS.setdefault("t0", make_t0)
    ADAPTERS.setdefault("t1", make_t1)
    ADAPTERS.setdefault("t2", make_t2)
    ADAPTERS.setdefault("t3", make_t3)
    ADAPTERS.setdefault("t4", make_t4)


_register_default_adapters()


def _handle_unavailable(entry: Unavailable, ledger: StageLedger, report: AcquireReport) -> None:
    if entry.manual:
        ledger.mark(entry.key, "fetch", "skipped", detail=f"manual download needed: {entry.reason}")
        report.manual_missing += 1
        INGEST_DOCUMENTS.labels(tier=entry.tier, stage="fetch", status="manual_missing").inc()
    else:
        ledger.mark(entry.key, "fetch", "failed", detail=entry.reason)
        report.failed += 1
        INGEST_DOCUMENTS.labels(tier=entry.tier, stage="fetch", status="failed").inc()


def _fetch_item(
    adapter: SourceAdapter, item: SourceItem, ctx: AcquireContext, registry: DocumentRegistry,
    ledger: StageLedger, report: AcquireReport,
) -> None:
    try:
        with stage("source.fetch", source=adapter.name, tier=item.tier):
            raw = adapter.fetch(ctx, item)
            records = adapter.records(item, raw, datetime.now(UTC))
    except _ITEM_ERRORS as exc:
        detail = f"{type(exc).__name__}: {exc}"
        logger.warning("fetch failed for %s: %s", item.key, detail)
        ledger.mark(item.key, "fetch", "failed", detail=detail)
        report.failed += 1
        INGEST_DOCUMENTS.labels(tier=item.tier, stage="fetch", status="failed").inc()
        return
    for record in records:
        if registry.upsert(record) != "unchanged":
            report.registered += 1
    ledger.mark(item.key, "fetch", "ok", sha256=raw.sha256, detail=f"{len(records)} records")
    report.fetched += 1
    report.bytes += raw.size
    INGEST_DOCUMENTS.labels(tier=item.tier, stage="fetch", status="ok").inc(len(records))


def acquire(
    adapter: SourceAdapter,
    ctx: AcquireContext,
    registry: DocumentRegistry,
    ledger: StageLedger,
    *,
    limit: int | None = None,
    dry_run: bool = False,
) -> AcquireReport:
    """Fetch every discovered item not already fetched; register its records. Resumable and idempotent."""
    report = AcquireReport(source=adapter.name)
    attempted = 0
    try:
        for entry in adapter.discover(ctx):
            if limit is not None and attempted >= limit:
                break
            report.discovered += 1
            if dry_run:
                attempted += 1
                continue
            if isinstance(entry, Unavailable):
                if ledger.done(entry.key, "fetch"):
                    report.skipped += 1
                    continue
                attempted += 1
                _handle_unavailable(entry, ledger, report)
                continue
            if ledger.done(entry.key, "fetch", entry.sha256):
                report.skipped += 1
                continue
            attempted += 1
            _fetch_item(adapter, entry, ctx, registry, ledger, report)
    except InsufficientDiskSpace as exc:
        logger.error("acquisition of %s stopped: %s", adapter.name, exc)
        report.stopped = "disk"
    except _ITEM_ERRORS as exc:  # raised by discover itself: the listing could not be read
        detail = f"{type(exc).__name__}: {exc}"
        logger.error("discovery for %s failed: %s", adapter.name, detail)
        ledger.mark(f"{adapter.name}:discover", "fetch", "failed", detail=detail)
        report.stopped = "discover"
    return report


def _exit_code(report: AcquireReport) -> int:
    if report.failed or report.stopped:
        return 1
    return 2 if report.manual_missing else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.acquire")
    parser.add_argument("--source", required=True, help=f"one of: {', '.join(sorted(ADAPTERS)) or '(none yet)'}")
    parser.add_argument("--limit", type=int, default=None, help="fetch at most N new items")
    parser.add_argument("--dry-run", action="store_true", help="discover and count, download nothing")
    args = parser.parse_args(argv)
    if args.source not in ADAPTERS:
        parser.error(f"unknown source {args.source!r}; known: {', '.join(sorted(ADAPTERS))}")
    configure_logging()
    settings = get_settings()
    adapter = ADAPTERS[args.source](settings)
    registry = document_registry(settings)
    ledger = stage_ledger(settings)
    with PoliteClient(settings.sources, SourceRegistry(), json_cache_dir=settings.paths.cache_dir / "http") as client:
        ctx = AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))
        report = acquire(adapter, ctx, registry, ledger, limit=args.limit, dry_run=args.dry_run)
    print(json.dumps(asdict(report)))
    for key, detail in ledger.failures("fetch"):
        print(f"FAILED {key}: {detail}")
    return _exit_code(report)


if __name__ == "__main__":
    sys.exit(main())
