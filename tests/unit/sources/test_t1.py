from urllib.parse import urlsplit

from bharat_law.sources.domains import DOMAINS
from bharat_law.sources.registry import SourceRegistry
from bharat_law.sources.t0 import T0Adapter
from bharat_law.sources.t1 import T1Adapter

OTHER_OFFICIAL_SITES = {
    "indiacode:CrPC": "cdnbbsr.s3waas.gov.in",
    "indiacode:constitution": "www.legislative.gov.in",
    "indiacode:pc-act-1988": "documents.doptcirculars.nic.in",
    "indiacode:explosive-substances-act-1908": "licensing.delhipolice.gov.in",
    "indiacode:crpc-identification-act-2022": "www.mha.gov.in",
}


def test_t1_is_manual_india_code_and_never_repeats_t0():
    adapter = T1Adapter()
    entries = list(adapter.entries.values())
    assert 15 <= len(entries) <= 30
    assert all(e.manual and e.tier == "t1" and e.authority == "india_code" for e in entries)
    t0_titles = {e.match_title for e in T0Adapter().entries.values()}
    assert not t0_titles & {e.match_title for e in entries}
    assert not set(T0Adapter().entries) & set(adapter.entries)


def test_constitution_is_constitutional_and_domains_are_assigned():
    entries = {e.slug: e for e in T1Adapter().entries.values()}
    assert entries["constitution"].doc_type == "constitution" and entries["constitution"].domain == "constitutional"
    assert entries["ndps-act-1985"].domain == "criminal"
    assert all(e.domain in DOMAINS for e in entries.values())


def test_t1_urls_are_citable_but_never_fetched():
    registry = SourceRegistry()
    for entry in T1Adapter().entries.values():
        assert entry.url and registry.policy_for(entry.url).access == "manual"
        assert entry.match_title
        if entry.doc_id not in OTHER_OFFICIAL_SITES:
            assert entry.extra["attribution"].startswith("IndiaCode Portal")


def test_acts_saved_from_other_official_sites_never_claim_india_code():
    """ADR-0006: a copy from another government site cites that site as URL, publisher, licence and attribution."""
    entries = {**T0Adapter().entries, **T1Adapter().entries}
    for doc_id, host in OTHER_OFFICIAL_SITES.items():
        entry = entries[doc_id]
        assert entry.manual and urlsplit(entry.url).hostname == host
        for text in (entry.publisher, entry.licence, entry.extra["attribution"]):
            assert "india code" not in text.lower() and "indiacode" not in text.lower()


def test_match_titles_cannot_match_each_other():
    """No entry's title text may contain another's, or the inbox would call every such file ambiguous."""
    from bharat_law.sources.manifests import shipped_manifests

    titles = [e.match_title.upper() for e in shipped_manifests() if e.match_title]
    clashes = [(a, b) for a in titles for b in titles if a != b and a in b]
    assert clashes == []
