"""T1: a curated list of central Acts and the Constitution (India Code, downloaded by hand)."""
from __future__ import annotations

from bharat_law.core.config import Settings
from bharat_law.sources.manifests import MANIFEST_DIR, ManifestAdapter, load_manifest
from bharat_law.sources.registry import SourceRegistry

T1_MANIFEST = "t1_central_acts.yaml"


class T1Adapter(ManifestAdapter):
    def __init__(self, registry: SourceRegistry | None = None) -> None:
        entries = load_manifest(MANIFEST_DIR / T1_MANIFEST, registry or SourceRegistry())
        super().__init__("t1", "t1", entries)


def make_t1(settings: Settings) -> T1Adapter:
    return T1Adapter()
