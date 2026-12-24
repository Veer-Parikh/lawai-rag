"""Crosswalk, provision text, timelines and admin catalog actions over HTTP."""
from __future__ import annotations

import time
from datetime import UTC, date, datetime

import pytest

from bharat_law.api.deps import catalog_store
from bharat_law.ingest.documents import DocumentRecord, document_registry
from bharat_law.legal.documents import DocumentStatus, LegalDocument, ProvisionVersion
from bharat_law.sources.raw import RawStore
from tests.helpers.pdf import make_pdf


@pytest.fixture
def isolated(settings):
    catalog_store(settings).upsert(LegalDocument(
        document_id="bns-2023", title="Bharatiya Nyaya Sanhita, 2023", act_code="BNS",
        source_url="https://www.indiacode.nic.in/", publisher="Legislative Department",
        status=DocumentStatus.IN_FORCE,
        provisions=[ProvisionVersion("bns-2023-s103", "103", "Punishment for murder",
                                     "(1) Whoever commits murder shall be punished with death.", date(2024, 7, 1),
                                     page_anchor="page 34")],
        source_authority="gazette",
    ))
    return settings


def _admin(client) -> dict:
    token = client.post("/auth/admin", json={"password": "correct horse"}).json()["token"]
    return {"Authorization": f"Bearer {token}"}


def test_acts_report_catalog_coverage(isolated, client):
    acts = {act["code"]: act for act in client.get("/acts").json()}

    assert acts["BNS"]["sections_in_catalog"] == 1
    assert acts["IPC"]["status"] == "repealed" and acts["IPC"]["repealed_by"] == "BNS, section 358"


def test_crosswalk_search_finds_seeded_rows(isolated, client):
    body = client.get("/crosswalk", params={"q": "IPC 302"}).json()

    assert body["total"] > 50 and body["verified"] == 0
    assert [(r["to_code"], r["to_section"]) for r in body["rows"]] == [("BNS", "103(1)")]


def test_provision_text_and_missing_catalog_message(isolated, client):
    found = client.get("/provisions/BNS/103(1)")
    missing = client.get("/provisions/BSA/23")

    assert found.status_code == 200
    assert found.json()["text"].startswith("(1) Whoever commits murder")
    assert found.json()["extracted_from"] == "Gazette of India PDF"
    assert missing.status_code == 404 and "not in the catalog" in missing.json()["detail"]


def test_timeline_includes_text_and_predecessor(isolated, client):
    body = client.get("/timeline/BNS/103").json()

    assert body["text"].startswith("(1) Whoever")
    assert any(e["kind"] == "predecessor" and e["code"] == "IPC" for e in body["events"])
    assert client.get("/timeline/XYZ/1").status_code == 404


def test_only_admins_can_verify_crosswalk_rows(isolated, client):
    row_id = client.get("/crosswalk", params={"q": "IPC 302"}).json()["rows"][0]["id"]
    demo = {"Authorization": f"Bearer {client.post('/auth/demo').json()['token']}"}

    assert client.patch(f"/admin/crosswalk/{row_id}", json={"verified": True}, headers=demo).status_code == 403
    verified = client.patch(f"/admin/crosswalk/{row_id}", json={"verified": True}, headers=_admin(client))
    assert verified.status_code == 200
    assert verified.json()["verified_by"] == "Administrator"


def _built(client, codes: list[str]) -> dict:
    headers = _admin(client)
    assert client.post("/admin/catalog/build", json={"codes": codes}, headers=headers).status_code == 200
    for _ in range(100):
        job = client.get("/admin/catalog/build", headers=headers).json()["job"]
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "completed", job
    return job["result"][0]


def test_catalog_build_job_reports_skipped_acts(isolated, client):
    assert client.post("/admin/catalog/build", json={"codes": ["NOPE"]}, headers=_admin(client)).status_code == 400
    assert _built(client, ["IPC"])["status"] == "skipped"


def test_catalog_build_reads_the_official_copy_of_the_corpus(isolated, client):
    """The documents the owner downloaded are known to the registry only, not to the folders of the old code."""
    pdf = RawStore(isolated.paths.raw_dir).put_bytes("t0", "manual/IPC.pdf", make_pdf(
        ["\n".join(f"{n}. Offence {n}.- Whoever commits offence {n} shall be punished." for n in range(1, 8))]))
    document_registry(isolated).upsert(DocumentRecord(
        doc_id="indiacode:IPC", tier="t0", authority="india_code", doc_type="act", domain="criminal", title="IPC",
        source_url="https://indiacode.gov.in/items/x", publisher="LD", licence="personal research",
        retrieved_at=datetime(2026, 12, 21, tzinfo=UTC), sha256=pdf.sha256, raw_path=pdf.relative))

    result = _built(client, ["IPC"])

    assert result["status"] == "built", result
    assert client.get("/provisions/IPC/3").json()["extracted_from"] == "Official consolidated PDF"


def test_consolidated_text_is_not_labelled_india_code(isolated, client):
    """The CrPC copy comes from another government site (ADR-0006), so the label may not name India Code."""
    catalog_store(isolated).upsert(LegalDocument(
        document_id="crpc-1973", title="Code of Criminal Procedure, 1973", act_code="CrPC",
        source_url="https://www.indiacode.nic.in/", publisher="Legislative Department",
        status=DocumentStatus.REPEALED,
        provisions=[ProvisionVersion("crpc-1973-s154", "154", "Information in cognizable cases",
                                     "(1) Every information.", date(1974, 4, 1), page_anchor="page 70")],
        source_authority="india_code",
    ))
    assert client.get("/provisions/CrPC/154").json()["extracted_from"] == "Official consolidated PDF"


def test_two_versions_of_an_act_are_compared(isolated, client):
    catalog_store(isolated).upsert(LegalDocument(
        document_id="bns-later", title="Bharatiya Nyaya Sanhita, 2023", act_code="BNS", source_url="https://www.indiacode.nic.in/", publisher="Legislative Department",
        status=DocumentStatus.IN_FORCE, provisions=[ProvisionVersion("bns-later-s103", "103", "Punishment for murder", "Another text.", date(2026, 1, 1))]))
    assert client.get("/documents/bns-2023/compare/bns-later").json()["changed_sections"] == ["103"]
    assert client.get("/documents/bns-2023/compare/unknown").status_code == 404
