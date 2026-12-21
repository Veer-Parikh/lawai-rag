"""T0: the six criminal-law Acts (India Code) and their Gazette instruments, all downloaded by hand."""
from __future__ import annotations

from bharat_law.core.config import Settings
from bharat_law.sources.manifests import MANIFEST_DIR, ManifestAdapter, load_manifest
from bharat_law.sources.registry import SourceRegistry

T0_MANIFESTS = ("t0_india_code.yaml", "t0_gazette.yaml")


class T0Adapter(ManifestAdapter):
    def __init__(self, registry: SourceRegistry | None = None) -> None:
        registry = registry or SourceRegistry()
        entries = [e for name in T0_MANIFESTS for e in load_manifest(MANIFEST_DIR / name, registry)]
        super().__init__("t0", "t0", entries)


def t0_item_uuids() -> frozenset[str]:
    """India Code item UUIDs of the T0 Acts (so a curated T1 list never repeats them)."""
    entries = load_manifest(MANIFEST_DIR / "t0_india_code.yaml", SourceRegistry())
    return frozenset(e.extra["item_uuid"] for e in entries)


def make_t0(settings: Settings) -> T0Adapter:
    return T0Adapter()
