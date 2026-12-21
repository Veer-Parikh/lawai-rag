from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry, document_registry


def _record(**overrides):
    base = {
        "doc_id": "indiacode:BNS", "tier": "t0", "authority": "india_code", "doc_type": "act", "domain": "criminal",
        "title": "Bharatiya Nyaya Sanhita, 2023", "source_url": "https://indiacode.gov.in/bitstream/x.pdf",
        "publisher": "Legislative Department, Ministry of Law and Justice", "licence": "Government of India terms",
        "retrieved_at": datetime(2026, 12, 21, 10, 0, tzinfo=UTC), "sha256": "a" * 64,
        "raw_path": "t0/india_code/BNS/a2023-45.pdf",
    }
    base.update(overrides)
    return DocumentRecord(**base)


def test_rejects_plain_http_source_and_naive_time():
    with pytest.raises(ValidationError):
        _record(source_url="http://indiacode.gov.in/x.pdf")
    with pytest.raises(ValidationError):
        _record(retrieved_at=datetime(2026, 12, 21, 10, 0))


def test_retrieved_at_is_normalised_to_utc():
    ist = timezone(timedelta(hours=5, minutes=30))
    assert _record(retrieved_at=datetime(2026, 12, 21, 15, 30, tzinfo=ist)).retrieved_at == datetime(
        2026, 12, 21, 10, 0, tzinfo=UTC)


def test_rejects_a_bad_sha256():
    with pytest.raises(ValidationError):
        _record(sha256="A" * 64)
    with pytest.raises(ValidationError):
        _record(sha256="a" * 63)


@pytest.mark.parametrize("tier,authority", [("t3", "india_code"), ("t2", "gazette"), ("t0", "judgment"),
                                            ("t1", "explanatory")])
def test_tier_and_authority_must_agree(tier, authority):
    with pytest.raises(ValidationError):
        _record(tier=tier, authority=authority)


def test_extra_rejects_unlisted_keys_including_raw_html():
    with pytest.raises(ValidationError):
        _record(extra={"raw_html": "<p>advocate +91 98...</p>"})
    assert _record(extra={"cnr": "X"}).extra == {"cnr": "X"}


def test_registry_roundtrips_non_ascii_title(tmp_path):
    reg = DocumentRegistry(tmp_path / "d.sqlite3")
    reg.upsert(_record(title="Bharatiya Nyaya Sanhita, 2023 — consolidated"))
    assert reg.get("indiacode:BNS").title.endswith("— consolidated")
    assert reg.get("missing") is None


def test_new_content_adds_a_version_and_resets_normalisation(tmp_path):
    reg = DocumentRegistry(tmp_path / "d.sqlite3")
    assert reg.upsert(_record(sha256="a" * 64)) == "new"
    reg.set_normalized("indiacode:BNS", text_path="t0/x.txt", status="ok", page_count=3)
    assert reg.get("indiacode:BNS").extraction_status == "ok"
    assert reg.upsert(_record(sha256="b" * 64)) == "updated"
    assert [v[0] for v in reg.versions("indiacode:BNS")] == ["a" * 64, "b" * 64]
    record = reg.get("indiacode:BNS")
    assert record.extraction_status == "pending" and record.text_path is None and record.sha256 == "b" * 64


def test_same_content_is_unchanged(tmp_path):
    reg = DocumentRegistry(tmp_path / "d.sqlite3")
    reg.upsert(_record())
    reg.set_normalized("indiacode:BNS", text_path="t0/x.txt", status="ok", page_count=3,
                       cited_sections=("act:IPC:s302",))
    assert reg.upsert(_record(retrieved_at=datetime(2027, 1, 1, tzinfo=UTC))) == "unchanged"
    record = reg.get("indiacode:BNS")
    assert record.extraction_status == "ok" and record.cited_sections == ("act:IPC:s302",)


def test_counts_by_tier_and_status(tmp_path):
    reg = DocumentRegistry(tmp_path / "d.sqlite3")
    reg.upsert(_record())
    for n in range(2):
        doc_id = f"sc:{n}"
        reg.upsert(_record(doc_id=doc_id, tier="t3", authority="judgment", doc_type="judgment",
                           source_url="https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar"))
        reg.set_normalized(doc_id, text_path=f"t3/{n}.txt", status="ok", page_count=1)
    assert reg.counts() == {"t0": {"pending": 1}, "t3": {"ok": 2}}
    assert [r.doc_id for r in reg.iter(tier="t3", status="ok")] == ["sc:0", "sc:1"]
    assert [r.doc_id for r in reg.iter(status="pending")] == ["indiacode:BNS"]


def test_set_normalized_unknown_doc_raises(tmp_path):
    with pytest.raises(KeyError):
        DocumentRegistry(tmp_path / "d.sqlite3").set_normalized("nope", text_path=None, status="failed",
                                                                 page_count=None)


def test_document_registry_lives_in_state_dir(settings):
    assert document_registry(settings).path == settings.paths.state_dir / "documents.sqlite3"
