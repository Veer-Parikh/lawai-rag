"""The source allowlist and access policies: every URL is checked here before any request is made.

A host's access policy (``sources/manifests/access.yaml``) says whether the polite client may fetch from it
(``automated``) or whether only the owner may download single copies by hand (``manual``). A manual host is
refused before any request, so no code path can scrape it by accident.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

ACCESS_FILE = Path(__file__).parent / "manifests" / "access.yaml"

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "indiacode.gov.in",
        "egazette.gov.in",
        "mha.gov.in",
        "pib.gov.in",
        "lawcommissionofindia.nic.in",
        "cdnbbsr.s3waas.gov.in",
        "sansad.in",
        "wbja.nic.in",
        "calcuttahighcourt.gov.in",
        "legislative.gov.in",
        "documents.doptcirculars.nic.in",
        "licensing.delhipolice.gov.in",
        "indian-supreme-court-judgments.s3.amazonaws.com",
        "indian-high-court-judgments.s3.amazonaws.com",
    }
)


class DisallowedSource(ValueError):
    """A URL that is not HTTPS or whose host is not on the allowlist."""


class ManualOnlySource(DisallowedSource):
    """A host whose terms allow only single copies downloaded by a person, never automated requests."""


@dataclass(frozen=True)
class AccessPolicy:
    host: str
    access: Literal["automated", "manual"]
    terms_url: str
    terms_read: date | None  # None: not read, so the host stays manual
    attribution: str
    note: str = ""


@functools.cache
def load_access_policies(path: Path = ACCESS_FILE) -> dict[str, AccessPolicy]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    policies = {}
    for host, fields in data.items():
        if fields.get("access") not in ("automated", "manual"):
            raise ValueError(f"{path}: {host} needs access: automated or manual")
        policies[host] = AccessPolicy(host=host, **fields)
    return policies


def _matches(host: str, allowed: str) -> bool:
    return host == allowed or host.endswith("." + allowed)


class SourceRegistry:
    def __init__(
        self,
        allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
        policies: dict[str, AccessPolicy] | None = None,
    ) -> None:
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)
        self.policies = load_access_policies() if policies is None else policies

    def _host(self, url: str) -> str:
        parts = urlsplit(url)
        if parts.scheme != "https":
            raise DisallowedSource(f"only https URLs are used: {url}")
        host = (parts.hostname or "").lower()
        if not any(_matches(host, allowed) for allowed in self.allowed_hosts):
            raise DisallowedSource(f"host {host!r} is not on the source allowlist")
        return host

    def policy_for(self, url: str) -> AccessPolicy | None:
        host = self._host(url)
        return next((p for h, p in self.policies.items() if _matches(host, h)), None)

    def validate_reference_url(self, url: str) -> None:
        """A URL that may be cited as provenance (manual hosts included); nothing is fetched."""
        self._host(url)

    def validate_url(self, url: str) -> None:
        """A URL the client may fetch automatically. Manual-only hosts are refused."""
        policy = self.policy_for(url)
        if policy is not None and policy.access == "manual":
            raise ManualOnlySource(
                f"{policy.host} allows only single copies downloaded by hand ({policy.terms_url}); "
                "save the file in the inbox and run `python -I -m bharat_law.ingest.inbox`"
            )
