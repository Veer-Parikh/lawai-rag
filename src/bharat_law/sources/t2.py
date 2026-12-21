"""T2: explanatory material. Law Commission of India reports (crawled from its report pages) plus a curated
manifest (Standing Committee reports, the crosswalk primer). All of it is explanatory (rule R1): it never
controls legal effect.

Law Commission use is private and laptop-only (owner decision 2026-12-21, see access.yaml): credit the
Commission, never republish, ask its permission before any public deployment.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import date, datetime
from urllib.parse import urljoin, urlsplit

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.sources.base import AcquireContext, SourceItem, SourceLayoutChanged, Unavailable
from bharat_law.sources.domains import assign_domain
from bharat_law.sources.manifests import MANIFEST_DIR, ManifestAdapter, ManifestEntry, load_manifest
from bharat_law.sources.registry import DisallowedSource, SourceRegistry

logger = get_logger(__name__)

LCI_HOST = "lawcommissionofindia.nic.in"
LCI_INDEX = f"https://{LCI_HOST}/law-commission-reports/"
LCI_PUBLISHER = "Law Commission of India"
LCI_ATTRIBUTION = "Law Commission of India"
LCI_LICENCE = (
    "Law Commission of India website policy (2022-10-07): reproduction after permission by email, source "
    "acknowledged. Private, laptop-only research copy; not republished (owner decision 2026-12-21)"
)
T2_MANIFEST = "t2_explanatory.yaml"
_REPORT_PAGE = re.compile(rf"^https://{re.escape(LCI_HOST)}/report_[a-z]+/?$")
_PART = re.compile(r"\bpart\s*(\d+)\b", re.IGNORECASE)
_DAY_MONTH_YEAR = re.compile(r"(\d{1,2})\s*(?:st|nd|rd|th)?\s+([A-Za-z]+),?\s+(\d{4})")


def _submission_date(text: str) -> date | None:
    """A full submission date ("17 th March 2023"); a bare year gives None rather than an invented day."""
    match = _DAY_MONTH_YEAR.search(text)
    if not match:
        return None
    try:
        return datetime.strptime(f"{match[1]} {match[2][:3]} {match[3]}", "%d %b %Y").date()
    except ValueError:
        return None


def _entry(slug: str, title: str, url: str, *, report_number: str | None, published: date | None) -> ManifestEntry:
    extra = {"attribution": LCI_ATTRIBUTION}
    if report_number:
        extra["report_number"] = report_number
    return ManifestEntry(
        slug=slug, title=title, url=url, publisher=LCI_PUBLISHER, doc_type="report", authority="explanatory",
        publication_date=published, tier="t2", doc_id_prefix="lci", extra=extra, licence=LCI_LICENCE,
        domain=assign_domain(title=title, ministry=None, department=None),
    )


def parse_lci_page(html: str, base_url: str, registry: SourceRegistry | None = None) -> list[ManifestEntry]:
    """Every PDF link on a Law Commission report page that points at an allowlisted, fetchable host.

    In a report row (number | subject | date | links) the number and subject come from the row; a row with
    several links ("Part 1, Part 2") gives one entry per part. A PDF outside a row is titled by its link text.
    """
    from bs4 import BeautifulSoup

    registry = registry or SourceRegistry()
    soup = BeautifulSoup(html, "html.parser")
    entries: dict[str, ManifestEntry] = {}
    for link in soup.find_all("a", href=True):
        url = urljoin(base_url, str(link["href"]))
        if not urlsplit(url).path.lower().endswith(".pdf"):
            continue
        try:
            registry.validate_url(url)
        except DisallowedSource:
            continue
        row = link.find_parent("tr")
        cells = [c.get_text(" ", strip=True) for c in row.find_all("td")] if row is not None else []
        number = cells[0] if cells and cells[0].isdigit() else None
        if row is not None and number is not None and len(cells) >= 2:
            row_links = [a for a in row.find_all("a", href=True) if ".pdf" in str(a["href"]).lower()]
            part_match = _PART.search(link.get_text(" ", strip=True))
            part = part_match[1] if part_match and len(row_links) > 1 else None
            slug = f"report-{number}" + (f"-part-{part}" if part else "")
            title = f"Law Commission of India, Report No. {number}: {cells[1]}" + (f" (Part {part})" if part else "")
            published = _submission_date(cells[2]) if len(cells) > 2 else None
        else:
            slug = "pdf-" + hashlib.sha256(url.encode()).hexdigest()[:12]
            title = f"Law Commission of India: {link.get_text(' ', strip=True) or urlsplit(url).path.rsplit('/', 1)[-1]}"
            published = None
        entries.setdefault(slug, _entry(slug, title, url, report_number=number, published=published))
    return list(entries.values())


class T2Adapter(ManifestAdapter):
    def __init__(self, registry: SourceRegistry | None = None) -> None:
        self.registry = registry or SourceRegistry()
        super().__init__("t2", "t2", load_manifest(MANIFEST_DIR / T2_MANIFEST, self.registry))

    def _report_pages(self, ctx: AcquireContext) -> list[str]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(ctx.client.get(LCI_INDEX).text, "html.parser")
        links = {urljoin(LCI_INDEX, str(a["href"])) for a in soup.find_all("a", href=True)}
        pages = sorted(u for u in links if _REPORT_PAGE.match(u))
        if not pages:
            raise SourceLayoutChanged(f"no report_* pages linked from {LCI_INDEX}")
        return pages

    def discover(self, ctx: AcquireContext) -> Iterable[SourceItem | Unavailable]:
        yield from super().discover(ctx)
        seen_urls: set[str] = set()
        for page in self._report_pages(ctx):
            found = parse_lci_page(ctx.client.get(page).text, page, self.registry)
            if not found:
                logger.warning("no report PDFs on %s", page)
            for entry in found:
                if entry.url in seen_urls or entry.doc_id in self.entries:
                    continue
                assert entry.url is not None
                seen_urls.add(entry.url)
                self.entries[entry.doc_id] = entry
                yield SourceItem(key=entry.doc_id, url=entry.url, tier="t2", raw_relative=f"lci/{entry.slug}.pdf",
                                 kind="pdf")


def make_t2(settings: Settings) -> T2Adapter:
    return T2Adapter()
