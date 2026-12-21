"""The source allowlist: every URL is checked here before any request is made."""
from __future__ import annotations

from urllib.parse import urlsplit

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
        "indian-supreme-court-judgments.s3.amazonaws.com",
        "indian-high-court-judgments.s3.amazonaws.com",
    }
)


class DisallowedSource(ValueError):
    """A URL that is not HTTPS or whose host is not on the allowlist."""


class SourceRegistry:
    def __init__(self, allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS) -> None:
        self.allowed_hosts = frozenset(h.lower() for h in allowed_hosts)

    def validate_url(self, url: str) -> None:
        parts = urlsplit(url)
        if parts.scheme != "https":
            raise DisallowedSource(f"only https URLs are fetched: {url}")
        host = (parts.hostname or "").lower()
        if not any(host == allowed or host.endswith("." + allowed) for allowed in self.allowed_hosts):
            raise DisallowedSource(f"host {host!r} is not on the source allowlist")
