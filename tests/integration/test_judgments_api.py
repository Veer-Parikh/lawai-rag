"""GET /judgments/{doc_id}: one judgment to read, and only one that can be found by a search."""
from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from bharat_law.core.metrics import REGISTRY
from bharat_law.ingest.documents import DocumentRecord, document_registry
from bharat_law.ingest.models import Chunk, Parent
from bharat_law.ingest.parent_store import parent_store

DOC = "sc:2022_10_1_9"


def record(doc_id: str = DOC, **extra) -> DocumentRecord:
    fields = {
        "doc_id": doc_id, "tier": "t3", "authority": "judgment", "doc_type": "judgment", "domain": "other", "title": "A versus B",
        "source_url": "https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar", "publisher": "Supreme Court of India (via the AWS Open Data registry)",
        "licence": "CC-BY-4.0", "retrieved_at": datetime(2026, 12, 21, tzinfo=UTC), "sha256": "a" * 64, "raw_path": "t3/x.tar", "raw_member": "x.pdf",
        "decision_date": date(2022, 5, 4), "court": "Supreme Court of India", "case_id": "2022 INSC 9", "citation": "[2022] 10 S.C.R. 1",
        "text_path": "t3/x.txt", "extraction_status": "ok", "cited_sections": ("act:IPC:s302", "act:CrPC:s313"), "extra": {"judge": "KRISHNA"},
    }
    return DocumentRecord(**{**fields, **extra})


@pytest.fixture
def corpus(settings):
    """One judgment with its text, its record and one chunk."""
    def add(entry: DocumentRecord, *, searchable: bool = True) -> None:
        document_registry(settings).upsert(entry)
        path = settings.paths.normalized_dir / str(entry.text_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("1. Leave granted.\n2. The appeal\nis dismissed.\f3. Order accordingly.", encoding="utf-8", newline="\n")
        store = parent_store(settings)
        if searchable:
            anchor = f"{entry.doc_id}:p1"
            store.replace_document(entry.doc_id, [Parent("p", entry.doc_id, anchor, "A versus B", "1. Leave granted.", 3)],
                                   [Chunk("c", "p", entry.doc_id, anchor, "body", 0, "", "1. Leave granted.", 3, "judgment", "v1", {})])
        store.close()
    return add


def test_a_judgment_is_read_in_paragraphs(client, corpus):
    corpus(record())
    body = client.get(f"/judgments/{DOC}").json()
    assert [(p["anchor"], p["paragraph"], p["page"], p["headnote"], p["text"]) for p in body.pop("passages")] == [
        ("p1", 1, 1, False, "1. Leave granted."), ("p2", 2, 1, False, "2. The appeal\nis dismissed."), ("p3", 3, 2, False, "3. Order accordingly."),
    ]
    assert body == {
        "doc_id": DOC, "title": "A versus B", "court": "Supreme Court of India", "citation": "[2022] 10 S.C.R. 1", "case_id": "2022 INSC 9",
        "decided_on": "2022-05-04", "judge": "KRISHNA", "cited_sections": ["act:IPC:s302", "act:CrPC:s313"],
        "source": "Supreme Court of India (via the AWS Open Data registry)", "url": "https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar",
        "file": "x.pdf", "licence": "CC-BY-4.0", "retrieved_on": "2026-12-21", "unmarked_headnote": True,
    }


def test_what_a_search_cannot_find_cannot_be_read_either(client, corpus):
    """A second copy, a case that is not criminal or a withdrawn text has a record, but no chunks."""
    corpus(record(), searchable=False)
    assert client.get(f"/judgments/{DOC}").status_code == 404


def test_an_unknown_judgment_is_not_found(client, corpus):
    corpus(record())
    assert client.get("/judgments/sc:1999_1_1_2").status_code == 404
    before = REGISTRY.get_sample_value("bl_stage_errors_total", {"stage": "judgment.read"})
    assert "corpus" in client.get("/judgments/sc:1999_1_1_2").json()["detail"]
    assert REGISTRY.get_sample_value("bl_stage_errors_total", {"stage": "judgment.read"}) == before, "a wrong address is no failure of the service"


@pytest.mark.parametrize("doc_id", ["indiacode:IPC", "sc:..%5C..%5Cx", "sc:" + "9" * 200, "x"])
def test_only_judgments_have_such_a_page(client, corpus, doc_id):
    corpus(record())
    assert client.get(f"/judgments/{doc_id}").status_code == 422


def test_without_the_corpus_the_service_says_so(client):
    reply = client.get(f"/judgments/{DOC}")
    assert reply.status_code == 503 and "corpus" in reply.json()["detail"]


def test_a_text_that_is_gone_is_a_failure_not_an_empty_page(client, corpus, settings):
    corpus(record())
    (settings.paths.normalized_dir / "t3/x.txt").unlink()
    reply = client.get(f"/judgments/{DOC}")
    assert reply.status_code == 503 and "text" in reply.json()["detail"]


@pytest.mark.parametrize(("doc_id", "text", "unmarked"), [
    (DOC, "HEADNOTE\nThe facts in short.\nThe Judgment of the Court was delivered by KRISHNA, J.\n1. Leave granted.", False),
    (DOC, "1. Leave granted.", True),
    ("hc:7_26:DLHC010000012025_1_2025-01-02", "1. Leave granted.", False),
])
def test_a_report_says_when_the_end_of_its_headnote_was_not_recognised(client, corpus, settings, doc_id, text, unmarked):
    """Or a summary by the editors could pass for the words of the court. The High Court's own files have no such summary."""
    corpus(record(doc_id, tier="t3" if doc_id == DOC else "t4"))
    (settings.paths.normalized_dir / "t3/x.txt").write_text(text, encoding="utf-8", newline="\n")
    assert client.get(f"/judgments/{doc_id}").json()["unmarked_headnote"] is unmarked
