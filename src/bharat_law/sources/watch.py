"""Watch official sources for changes and keep a change log (ported from legacy/ingestion/change_watch.py).

A check fetches each watched page with the polite client, fingerprints its meaningful text and records an
outcome: ``new`` (first successful fetch), ``changed``, ``unchanged`` or ``failed``. The log feeds the public
change feed and the admin sources page.

Only authorities that can change the law's text or effect are watched, and only on hosts that allow automated
access: India Code, MHA and PIB are listed in ``watch.yaml`` but reported as not watched (they are manual-only).
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.core.tracing import stage
from bharat_law.sources.http import FetchError, PoliteClient
from bharat_law.sources.registry import DisallowedSource, ManualOnlySource, SourceRegistry

logger = get_logger(__name__)

WATCH_FILE = Path(__file__).parent / "manifests" / "watch.yaml"
WATCHED_AUTHORITIES = frozenset({"gazette", "india_code", "judgment"})
NOTEWORTHY = ("new", "changed", "added")
ProgressFn = Callable[[int, int, str], None]


@dataclass(frozen=True)
class WatchedSource:
    source_id: str
    title: str
    url: str
    authority: str
    document_type: str = ""


@dataclass(frozen=True)
class ChangeEvent:
    id: int
    source_id: str
    title: str
    url: str | None
    authority: str | None
    outcome: str
    checked_at: str
    content_hash: str | None
    previous_hash: str | None
    error: str | None
    detail: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fingerprint(content: bytes) -> str:
    """Hash of the meaningful text, so markup churn and session tokens don't read as changes."""
    text = content.decode("utf-8", errors="ignore")
    if "<" in text[:2000]:
        text = re.sub(r"(?is)<(script|style|noscript)\b.*?</\1>", " ", text)
        text = re.sub(r"(?is)<input[^>]+type=[\"']?hidden[^>]*>", " ", text)
        text = re.sub(r"\(S\([a-z0-9]+\)\)", "", text)  # ASP.NET cookieless session ids, also inside hrefs
        text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return hashlib.sha256(text.encode("utf-8") if text else content).hexdigest()


def watched_sources(
    path: Path, registry: SourceRegistry, *, today: date | None = None
) -> tuple[list[WatchedSource], list[dict[str, Any]]]:
    """The sources to watch, plus the entries deliberately not watched, each with its reason.

    ``{year}`` in a title or URL is the current year (for per-year indexes such as the Supreme Court's).
    """
    import yaml

    year = str((today or datetime.now(UTC).date()).year)
    rows: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    ids = [str(row["source_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path.name}: duplicate source_id")
    watched: list[WatchedSource] = []
    skipped: list[dict[str, Any]] = []
    for row in rows:
        source = WatchedSource(
            source_id=str(row["source_id"]), title=str(row["title"]).replace("{year}", year),
            url=str(row["url"]).replace("{year}", year), authority=str(row["authority"]),
            document_type=str(row.get("document_type", "")),
        )
        if source.authority not in WATCHED_AUTHORITIES:
            skipped.append({**asdict(source), "reason": "Explanatory or secondary source"})
            continue
        try:
            registry.validate_url(source.url)
        except ManualOnlySource:
            skipped.append({**asdict(source), "reason": "Manual-only source: its terms allow copies saved by hand"})
            continue
        except DisallowedSource as exc:
            skipped.append({**asdict(source), "reason": str(exc)})
            continue
        watched.append(source)
    return watched, skipped


class ChangeLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        try:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS change_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    url TEXT,
                    authority TEXT,
                    outcome TEXT NOT NULL,
                    checked_at TEXT NOT NULL,
                    content_hash TEXT,
                    previous_hash TEXT,
                    error TEXT,
                    detail TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_change_events_source ON change_events(source_id);
                """
            )
            connection.commit()
        finally:
            connection.close()

    def record(self, *, source_id: str, title: str, url: str | None, authority: str | None, outcome: str,
               content_hash: str | None = None, previous_hash: str | None = None, error: str | None = None,
               detail: str | None = None, now: datetime | None = None) -> None:
        connection = sqlite3.connect(self.path)
        try:
            connection.execute(
                "INSERT INTO change_events (source_id, title, url, authority, outcome, checked_at, content_hash,"
                " previous_hash, error, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (source_id, title, url, authority, outcome, (now or datetime.now(UTC)).isoformat(), content_hash,
                 previous_hash, error, detail),
            )
            connection.commit()
        finally:
            connection.close()

    def _events(self, where: str = "", params: tuple[Any, ...] = (), limit: int = 100) -> list[ChangeEvent]:
        connection = sqlite3.connect(self.path)
        try:
            rows = connection.execute(
                "SELECT id, source_id, title, url, authority, outcome, checked_at, content_hash, previous_hash,"
                f" error, detail FROM change_events {where} ORDER BY id DESC LIMIT ?",
                (*params, limit),
            ).fetchall()
        finally:
            connection.close()
        return [ChangeEvent(*row) for row in rows]

    def feed(self, limit: int = 50) -> list[ChangeEvent]:
        placeholders = ",".join("?" for _ in NOTEWORTHY)
        return self._events(f"WHERE outcome IN ({placeholders})", NOTEWORTHY, limit)

    def latest_hash(self, source_id: str) -> str | None:
        """The fingerprint of the last successful check (a failed check leaves it alone)."""
        events = self._events("WHERE source_id = ? AND content_hash IS NOT NULL", (source_id,), 1)
        return events[0].content_hash if events else None

    def latest_by_source(self) -> dict[str, dict[str, Any]]:
        """Last check and last noteworthy change per source."""
        summary: dict[str, dict[str, Any]] = {}
        for event in reversed(self._events(limit=5000)):
            entry = summary.setdefault(event.source_id, {"last_check": None, "last_change": None})
            if event.outcome != "added":
                entry["last_check"] = event.to_dict()
            if event.outcome in NOTEWORTHY:
                entry["last_change"] = event.to_dict()
        return summary


def check_sources(sources: list[WatchedSource], *, client: PoliteClient, log: ChangeLog,
                  on_progress: ProgressFn | None = None) -> dict[str, int]:
    counts = {"new": 0, "changed": 0, "unchanged": 0, "failed": 0}
    for position, source in enumerate(sources):
        if on_progress:
            on_progress(position, len(sources), source.title)
        with stage("watch.check", source_id=source.source_id):
            try:
                content = client.get(source.url).content
            except (FetchError, DisallowedSource) as exc:
                logger.warning("source check failed for %s: %s", source.source_id, exc)
                log.record(source_id=source.source_id, title=source.title, url=source.url,
                           authority=source.authority, outcome="failed", error=str(exc)[:300])
                counts["failed"] += 1
                continue
        digest = fingerprint(content)
        previous = log.latest_hash(source.source_id)
        outcome = "new" if previous is None else ("unchanged" if previous == digest else "changed")
        log.record(source_id=source.source_id, title=source.title, url=source.url, authority=source.authority,
                   outcome=outcome, content_hash=digest, previous_hash=previous,
                   detail=f"{len(content):,} bytes fetched")
        counts[outcome] += 1
    if on_progress:
        on_progress(len(sources), len(sources), "")
    return counts


def change_log(settings: Settings) -> ChangeLog:
    return ChangeLog(settings.paths.state_dir / "change_log.sqlite3")
