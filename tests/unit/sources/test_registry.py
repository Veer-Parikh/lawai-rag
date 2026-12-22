import pytest

from bharat_law.sources.registry import DisallowedSource, ManualOnlySource, SourceRegistry


@pytest.mark.parametrize("url", ["http://indiacode.gov.in/a.pdf", "https://example.com/a.pdf",
                                 "https://indiacode.gov.in.evil.com/a.pdf", "file:///etc/passwd",
                                 "https://evilindiacode.gov.in/a.pdf"])
def test_rejects_plain_http_and_unlisted_hosts(url):
    with pytest.raises(DisallowedSource):
        SourceRegistry().validate_url(url)


def test_accepts_listed_hosts_and_subdomains():
    SourceRegistry().validate_url("https://egazette.gov.in/WriteReadData/x.pdf")
    SourceRegistry().validate_url("https://sansad.in/en/x.pdf")


@pytest.mark.parametrize("url", ["https://www.legislative.gov.in/static/uploads/a.pdf",
                                 "https://documents.doptcirculars.nic.in/D2/a.pdf",
                                 "https://licensing.delhipolice.gov.in/V2/a"])
def test_owner_approved_hosts_are_citable_but_never_fetched(url):
    """ADR-0006: the owner saves single copies by hand; terms not read are recorded as such, not dated."""
    registry = SourceRegistry()
    registry.validate_reference_url(url)
    with pytest.raises(ManualOnlySource):
        registry.validate_url(url)
    assert registry.policy_for(url).terms_read is None
