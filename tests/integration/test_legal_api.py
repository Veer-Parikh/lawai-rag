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


@pytest.fixture
def old_code(isolated):
    """What the official copy of the Indian Penal Code prints for some sections that were gone, narrowed or inserted before 2024."""
    texts = {
        "161": "Public servant taking gratification.] Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31.",
        "302": "Whoever commits murder shall be punished with death.", "303": "Whoever, being under sentence of imprisonment for life, commits murder.",
        "377": "Whoever voluntarily has carnal intercourse against the order of nature.", "497": "Whoever has sexual intercourse with the wife of another man.",
        "498A": "Whoever subjects a woman to cruelty.",
    }
    catalog_store(isolated).upsert(LegalDocument(
        document_id="ipc-1860", title="Indian Penal Code, 1860", act_code="IPC", source_url="https://www.indiacode.nic.in/", publisher="Legislative Department",
        status=DocumentStatus.REPEALED, provisions=[ProvisionVersion(f"ipc-1860-s{n}", n, "", text, date(1862, 1, 1), page_anchor="page 1") for n, text in texts.items()],
        source_authority="india_code",
    ))
    return isolated


@pytest.mark.parametrize(("section", "on", "status", "note"), [
    ("302", "2024-06-30", "in_force", None),
    ("302", "2024-07-01", "repealed", "Repealed on 2024-07-01 by BNS, section 358."),
    ("303", "1983-04-06", "in_force", None),
    ("303", "1983-04-07", "struck_down", "Struck down by the Supreme Court on 1983-04-07 (Mithu v. State of Punjab)."),
    ("497", "2018-09-26", "in_force", None),
    ("497", "2018-09-27", "struck_down", "Struck down by the Supreme Court on 2018-09-27 (Joseph Shine v. Union of India)."),
    ("497", "2024-06-30", "struck_down", "Struck down by the Supreme Court on 2018-09-27 (Joseph Shine v. Union of India)."),
    ("497", "2024-07-01", "repealed", "Struck down by the Supreme Court on 2018-09-27 (Joseph Shine v. Union of India)."),
    ("377", "2018-09-05", "in_force", None),
    ("377", "2018-09-06", "in_force", "Narrowed by the Supreme Court on 2018-09-06 (Navtej Singh Johar v. Union of India). It no longer covers consensual sexual acts of adults in private."),
    ("161", "2020-01-01", "undated", "The official copy says: \u201cRep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31.\u201d From which day is not recorded here: its status on 2020-01-01 is unknown."),
    ("161", None, "repealed", "The official copy says: \u201cRep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31.\u201d"),
    ("498A", "2020-01-01", "undated", "Inserted into the IPC later, on a date not recorded here: its status on 2020-01-01 is unknown."),
])
def test_the_status_of_a_section_is_the_one_that_a_search_gives(old_code, client, section, on, status, note):
    body = client.get(f"/timeline/IPC/{section}", params={"on": on} if on else {}).json()

    assert body["status"] == status and body["status_label"]
    assert body["status_notes"][-1:] == ([note] if note else [])


def test_a_section_that_was_gone_before_its_act_says_what_the_copy_says(old_code, client):
    copy = "Rep. by the Prevention of Corruption Act, 1988 (49 of 1988), s. 31."
    for path in ("/provisions/IPC/161", "/timeline/IPC/161"):
        body = client.get(path).json()
        assert (body["status"], body["gone"]) == ("repealed", copy), path
    assert client.get("/provisions/IPC/302").json()["gone"] is None
    assert "IPC section 161 repealed" not in [event["title"] for event in client.get("/timeline/IPC/161").json()["events"]]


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
