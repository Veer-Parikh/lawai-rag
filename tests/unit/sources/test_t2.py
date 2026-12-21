from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from bharat_law.core.config import Settings
from bharat_law.sources.base import AcquireContext, SourceLayoutChanged, Unavailable
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.raw import RawFile, RawStore
from bharat_law.sources.registry import SourceRegistry
from bharat_law.sources.t2 import LCI_INDEX, T2Adapter, parse_lci_page

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "lci" / "report_page.html"
PAGE = "https://lawcommissionofindia.nic.in/report_twentysecond/"


def _entries():
    return parse_lci_page(FIXTURE.read_text(encoding="utf-8"), PAGE)


def test_lci_parser_extracts_report_pdfs_with_numbers():
    entries = _entries()
    assert [e.slug for e in entries] == ["report-278", "report-279", "report-289-part-1", "report-289-part-2",
                                         "report-289-part-3"]
    first = entries[0]
    assert first.extra["report_number"] == "278" and first.doc_id == "lci:report-278"
    assert first.title == ("Law Commission of India, Report No. 278: Urgent Need to Amend Rule 14(4) of Order VII "
                           "of the Code of Civil Procedure, 1908")
    assert first.publication_date == date(2023, 3, 17) and first.domain == "civil_procedure"
    assert entries[2].title.endswith("Trade Secrets and Economic Espionage (Part 1)")
    assert all(e.url.startswith("https://cdnbbsr.s3waas.gov.in/") and e.url.endswith(".pdf") for e in entries)
    assert all(e.authority == "explanatory" and e.doc_type == "report" and e.tier == "t2" for e in entries)
    assert all(e.publisher == "Law Commission of India" and e.extra["attribution"] for e in entries)


def test_lci_parser_ignores_offsite_and_non_pdf_links():
    urls = {e.url for e in _entries()}
    assert not any("example.com" in u or "facebook" in u for u in urls)


def test_year_only_submission_has_no_invented_day():
    html = ('<table><tr><th>Report No.</th></tr><tr><td>39</td><td>Punishment of imprisonment for life.</td>'
            '<td>1968</td><td><a href="https://cdnbbsr.s3waas.gov.in/x/2022080523.pdf">Accessible_(PDF 734KB)'
            '</a></td></tr></table>')
    (entry,) = parse_lci_page(html, PAGE)
    assert entry.slug == "report-39" and entry.publication_date is None


def test_pdf_outside_a_report_row_gets_a_hashed_slug():
    html = '<p><a href="https://cdnbbsr.s3waas.gov.in/x/annex.pdf">Annexure to the report</a></p>'
    (entry,) = parse_lci_page(html, PAGE)
    assert entry.slug.startswith("pdf-") and len(entry.slug) == 16 and entry.title.endswith("Annexure to the report")


def test_shipped_t2_manifest_loads():
    adapter = T2Adapter()
    primer = adapter.entries["t2:wbja-crosswalk-primer"]
    assert primer.doc_type == "table" and primer.manual and primer.authority == "explanatory"
    assert {"t2:sc-home-affairs-246-bns", "t2:sc-home-affairs-247-bnss", "t2:sc-home-affairs-248-bsa"} <= set(
        adapter.entries)


def _ctx(tmp_path, index):
    def handler(request):
        url = str(request.url)
        if url == LCI_INDEX:
            return httpx.Response(200, text=index)
        if url == PAGE:
            return httpx.Response(200, text=FIXTURE.read_text(encoding="utf-8"))
        return httpx.Response(404)

    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "d", "state_dir": tmp_path / "s"})
    client = PoliteClient(settings.sources, SourceRegistry(), transport=httpx.MockTransport(handler),
                          sleep=lambda s: None)
    return AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))


@pytest.fixture
def ctx(tmp_path):
    return _ctx(tmp_path, f'<a href="{PAGE}">Click Here</a> <a href="https://lawcommissionofindia.nic.in/about/">About</a>')


def test_t2_discovers_manifest_entries_and_lci_reports(ctx):
    items = list(T2Adapter().discover(ctx))
    lci = [i for i in items if not isinstance(i, Unavailable) and i.key.startswith("lci:")]
    assert [i.key for i in lci][:2] == ["lci:report-278", "lci:report-279"] and len(lci) == 5
    assert lci[0].raw_relative == "lci/report-278.pdf" and lci[0].tier == "t2"
    manual = [i for i in items if isinstance(i, Unavailable)]
    assert manual and all(u.manual for u in manual)


def test_t2_records_are_explanatory(ctx, tmp_path):
    adapter = T2Adapter()
    item = next(i for i in adapter.discover(ctx) if i.key == "lci:report-279")
    raw = RawFile(relative="t2/lci/report-279.pdf", path=tmp_path / "x.pdf", sha256="a" * 64, size=3)
    (record,) = adapter.records(item, raw, datetime(2026, 12, 21, tzinfo=UTC))
    assert record.authority == "explanatory" and record.tier == "t2" and record.doc_id == "lci:report-279"
    assert record.extra["report_number"] == "279" and record.consolidated_as_of is None


def test_index_without_report_pages_is_a_layout_change(tmp_path):
    with pytest.raises(SourceLayoutChanged):
        list(T2Adapter().discover(_ctx(tmp_path, "<p>Site under maintenance</p>")))
