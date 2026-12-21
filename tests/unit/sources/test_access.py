import httpx
import pytest

from bharat_law.core.config import SourcesSettings
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.registry import (
    DisallowedSource,
    ManualOnlySource,
    SourceRegistry,
    load_access_policies,
)


def test_india_code_is_manual_only_by_default():
    with pytest.raises(ManualOnlySource) as info:
        SourceRegistry().validate_url("https://indiacode.gov.in/server/api/core/items/x")
    assert isinstance(info.value, DisallowedSource)
    assert "copyright-policy" in str(info.value)


def test_client_never_sends_a_request_to_a_manual_host():
    calls = []
    client = PoliteClient(SourcesSettings(), SourceRegistry(),
                          transport=httpx.MockTransport(lambda r: calls.append(r) or httpx.Response(200)))
    with pytest.raises(ManualOnlySource):
        client.get("https://www.indiacode.gov.in/items/abc")
    assert calls == []


def test_manual_hosts_can_still_be_cited_as_provenance():
    registry = SourceRegistry()
    registry.validate_reference_url("https://indiacode.gov.in/items/4bb3e636")
    with pytest.raises(DisallowedSource):
        registry.validate_reference_url("http://indiacode.gov.in/items/4bb3e636")
    with pytest.raises(DisallowedSource):
        registry.validate_reference_url("https://example.com/x")


def test_shipped_access_policies_record_terms_and_attribution():
    policies = load_access_policies()
    india_code = policies["indiacode.gov.in"]
    assert india_code.access == "manual"
    assert india_code.terms_url == "https://indiacode.gov.in/info/copyright-policy"
    assert "Legislative Department" in india_code.attribution
    assert policies["indian-supreme-court-judgments.s3.amazonaws.com"].access == "automated"
    assert set(policies) <= SourceRegistry().allowed_hosts
