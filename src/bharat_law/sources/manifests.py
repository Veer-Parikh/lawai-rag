"""Hand-curated source manifests (YAML) and the adapter that acquires them.

A manifest file sets ``tier``, ``doc_id_prefix`` and ``defaults`` (publisher, authority, doc_type, domain,
licence, attribution), then lists ``entries``. An entry without a domain gets one from ``assign_domain``. An entry with ``manual: true`` is downloaded by the owner in a
browser and imported into ``raw/<tier>/manual/<slug>.pdf``; every other entry is fetched from its ``url``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from bharat_law.ingest.documents import Authority, DocType, DocumentRecord
from bharat_law.sources.base import AcquireContext, HttpAdapter, SourceItem, SourceLayoutChanged, Unavailable
from bharat_law.sources.domains import assign_domain
from bharat_law.sources.http import Kind
from bharat_law.sources.raw import RawFile, RawStore, Tier, file_sha256
from bharat_law.sources.registry import SourceRegistry

MANIFEST_DIR = Path(__file__).parent / "manifests"
_SUFFIX = {"pdf": ".pdf", "html": ".html", "json": ".json", "tar": ".tar", "parquet": ".parquet", "any": ""}


@dataclass(frozen=True)
class ManifestEntry:
    slug: str
    title: str
    publisher: str
    doc_type: DocType
    authority: Authority
    url: str | None = None
    publication_date: date | None = None
    kind: Kind = "pdf"
    manual: bool = False
    extra: dict[str, str] = field(default_factory=dict)
    tier: Tier = "t0"
    doc_id_prefix: str = ""
    domain: str = "criminal"
    licence: str = ""
    expected_filename: str | None = None  # the name the site gives the download (for the inbox importer)
    match_title: str | None = None  # text on the document's first page that identifies it
    consolidated_as_of: date | None = None  # India Code's "updated up to" date, recorded by the owner; never guessed

    @property
    def doc_id(self) -> str:
        return f"{self.doc_id_prefix}:{self.slug}"

    def manual_relative(self) -> str:
        return f"manual/{self.slug}.pdf"


_ENTRY_KEYS = {"slug", "title", "url", "publisher", "doc_type", "authority", "publication_date", "kind", "manual",
               "extra", "domain", "licence", "expected_filename", "match_title", "attribution",
               "consolidated_as_of"}


def load_manifest(path: Path, registry: SourceRegistry) -> list[ManifestEntry]:
    """Load and validate one manifest. Automated URLs must be fetchable; manual ones only citable."""
    import yaml

    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults: dict[str, Any] = data.get("defaults", {})
    entries = []
    for raw_entry in data.get("entries", []):
        unknown = set(raw_entry) - _ENTRY_KEYS
        if unknown:
            raise ValueError(f"{path.name}: unknown keys {sorted(unknown)} in entry {raw_entry.get('slug')}")
        merged = {**defaults, **raw_entry}
        extra = {str(k): str(v) for k, v in (merged.pop("extra", None) or {}).items()}
        attribution = merged.pop("attribution", None)
        if attribution:
            extra.setdefault("attribution", str(attribution))
        if "domain" not in merged:
            merged["domain"] = assign_domain(title=str(merged["title"]), ministry=extra.get("ministry"),
                                             department=extra.get("department"))
        fields: dict[str, Any] = {
            k: (str(v) if k in ("slug", "title", "url", "expected_filename", "match_title") and v is not None else v)
            for k, v in merged.items()
        }
        entry = ManifestEntry(tier=data["tier"], doc_id_prefix=data["doc_id_prefix"], extra=extra, **fields)
        if entry.url is not None:
            if entry.manual:
                registry.validate_reference_url(entry.url)
            else:
                registry.validate_url(entry.url)
        elif not entry.manual:
            raise ValueError(f"{path.name}: entry {entry.slug} needs a url or manual: true")
        entries.append(entry)
    slugs = [e.slug for e in entries]
    if len(slugs) != len(set(slugs)):
        raise ValueError(f"{path.name}: duplicate slugs")
    return entries


def _folder(url: str) -> str:
    host = (urlsplit(url).hostname or "web").lower().removeprefix("www.")
    return host.split(".")[0]


def _newest_manual_copy(raw: RawStore, entry: ManifestEntry) -> tuple[str, str] | None:
    """The most recently saved copy of a manual download (``<slug>.pdf`` or a later ``<slug>@<sha>.pdf``)."""
    stem = PurePosixPath(entry.manual_relative())
    folder = raw.resolve(f"{entry.tier}/{stem.parent}")
    if not folder.is_dir():
        return None
    copies = [p for p in folder.iterdir()
              if p.is_file() and (p.name == stem.name or (p.stem.startswith(f"{stem.stem}@") and p.suffix == stem.suffix))]
    if not copies:
        return None
    newest = max(copies, key=lambda p: (p.stat().st_mtime, p.name))
    return f"{entry.tier}/{stem.parent}/{newest.name}", file_sha256(newest)


class ManifestAdapter(HttpAdapter):
    def __init__(self, name: str, tier: Tier, entries: list[ManifestEntry]) -> None:
        self.name = name
        self.tier = tier
        self.entries = {entry.doc_id: entry for entry in entries}

    def discover(self, ctx: AcquireContext) -> Iterable[SourceItem | Unavailable]:
        for entry in self.entries.values():
            if entry.manual:
                newest = _newest_manual_copy(ctx.raw, entry)
                if newest is None:
                    yield Unavailable(entry.doc_id, entry.tier, f"manual download needed: {entry.title}", manual=True)
                    continue
                relative, sha256 = newest
                yield SourceItem(key=entry.doc_id, url=entry.url or "", tier=entry.tier, raw_relative=relative,
                                 kind=entry.kind, meta={"manual": True}, sha256=sha256)
            else:
                assert entry.url is not None
                yield SourceItem(key=entry.doc_id, url=entry.url, tier=entry.tier,
                                 raw_relative=f"{_folder(entry.url)}/{entry.slug}{_SUFFIX[entry.kind]}",
                                 kind=entry.kind)

    def fetch(self, ctx: AcquireContext, item: SourceItem) -> RawFile:
        if item.meta.get("manual"):
            return ctx.raw.existing(item.raw_relative)  # imported by hand; no request
        return super().fetch(ctx, item)

    def records(self, item: SourceItem, raw: RawFile, retrieved_at: datetime) -> list[DocumentRecord]:
        entry = self.entries[item.key]
        if not entry.url:
            raise SourceLayoutChanged(f"manifest entry {entry.doc_id} has no source URL to cite")
        return [
            DocumentRecord(
                doc_id=entry.doc_id, tier=entry.tier, authority=entry.authority, doc_type=entry.doc_type,
                domain=entry.domain, title=entry.title, source_url=entry.url, publisher=entry.publisher,
                licence=entry.licence, retrieved_at=retrieved_at, sha256=raw.sha256, raw_path=raw.relative,
                publication_date=entry.publication_date,
                consolidated_as_of=entry.consolidated_as_of,
                extra=entry.extra,
            )
        ]


def shipped_manifests(registry: SourceRegistry | None = None) -> list[ManifestEntry]:
    """Every entry of every shipped tier manifest (``t*_*.yaml``)."""
    registry = registry or SourceRegistry()
    entries: list[ManifestEntry] = []
    for path in sorted(MANIFEST_DIR.glob("t[0-4]_*.yaml")):
        entries += load_manifest(path, registry)
    return entries
