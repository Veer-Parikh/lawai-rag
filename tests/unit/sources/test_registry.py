import pytest

from bharat_law.sources.registry import DisallowedSource, SourceRegistry


@pytest.mark.parametrize("url", ["http://indiacode.gov.in/a.pdf", "https://example.com/a.pdf",
                                 "https://indiacode.gov.in.evil.com/a.pdf", "file:///etc/passwd",
                                 "https://evilindiacode.gov.in/a.pdf"])
def test_rejects_plain_http_and_unlisted_hosts(url):
    with pytest.raises(DisallowedSource):
        SourceRegistry().validate_url(url)


def test_accepts_listed_hosts_and_subdomains():
    SourceRegistry().validate_url("https://egazette.gov.in/WriteReadData/x.pdf")
    SourceRegistry().validate_url("https://www.mha.gov.in/en/x.pdf")
