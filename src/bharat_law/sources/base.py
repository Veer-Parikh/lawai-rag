"""The source adapter protocol: ``discover`` what exists, ``fetch`` it, turn it into ``records``."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol

from bharat_law.sources.http import Kind, PoliteClient
from bharat_law.sources.raw import RawFile, RawStore, Tier, ensure_free_space

if TYPE_CHECKING:
    from bharat_law.core.config import Settings
    from bharat_law.ingest.documents import DocumentRecord


@dataclass(frozen=True)
class SourceItem:
    """One file to fetch. ``key`` is stable across runs; it is the ledger key."""

    key: str
    url: str
    tier: Tier
    raw_relative: str  # path inside the tier folder of the raw store
    kind: Kind
    meta: Mapping[str, Any] = field(default_factory=dict)
    size_hint: int | None = None


@dataclass(frozen=True)
class Unavailable:
    """A document discovery found but cannot fetch (no English PDF, or a manual download not yet on disk)."""

    key: str
    tier: Tier
    reason: str
    manual: bool = False


@dataclass
class AcquireContext:
    settings: Settings
    client: PoliteClient
    raw: RawStore


class SourceLayoutChanged(RuntimeError):
    """A source no longer looks the way the adapter expects (an API field or page structure moved)."""


class SourceAdapter(Protocol):
    name: str
    tier: Tier

    def discover(self, ctx: AcquireContext) -> Iterable[SourceItem | Unavailable]: ...

    def fetch(self, ctx: AcquireContext, item: SourceItem) -> RawFile: ...

    def records(self, item: SourceItem, raw: RawFile, retrieved_at: datetime) -> list[DocumentRecord]: ...


class HttpAdapter:
    """Base class for adapters whose items are plain HTTPS downloads."""

    name: str
    tier: Tier

    def fetch(self, ctx: AcquireContext, item: SourceItem) -> RawFile:
        ensure_free_space(
            ctx.raw.root, min_free_gb=ctx.settings.sources.min_free_gb, needed_bytes=item.size_hint or 0
        )
        partial = ctx.raw.partial_path(item.key)
        partial.parent.mkdir(parents=True, exist_ok=True)
        ctx.client.download(item.url, partial, kind=item.kind)
        return ctx.raw.adopt(item.tier, item.raw_relative, partial)
