from __future__ import annotations

from dataclasses import replace

import pytest

from bharat_law.core.config import Settings
from bharat_law.ingest import chunk as chunk_module
from bharat_law.ingest.chunk import ChunkCapExceeded, chunk_all, fingerprint
from bharat_law.ingest.parent_store import parent_store
from bharat_law.legal.acts import ACTS
from bharat_law.sources.corrections import Correction
from tests.unit.ingest.conftest import make_record


def count_words(texts):
    return [len(t.split()) for t in texts]


@pytest.fixture
def store(settings):
    s = parent_store(settings)
    yield s
    s.close()


@pytest.fixture
def add(settings, registry):
    def _add(doc_id="lci:report-1", text="The Commission recommends reform.", sha="a", status="ok", **extra):
        name = f"t2/{doc_id.replace(':', '_')}.txt"
        path = settings.paths.normalized_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
        registry.upsert(make_record(doc_id, sha256=sha * 64, tier="t2", authority="explanatory", doc_type="report", **extra))
        registry.set_normalized(doc_id, text_path=name, status=status, page_count=1)
    return _add


@pytest.fixture
def run(settings, registry, ledger, store):
    def _run(config: Settings = settings, **kwargs):
        return chunk_all(registry, ledger, store, config, count_tokens=count_words, **kwargs)
    return _run


def test_rerun_skips_done_documents(add, run, store):
    add()
    assert run() == {"chunks": 1, "ok": 1}
    assert run() == {"unchanged": 1}
    assert store.counts()["chunks"] == 1


def test_changed_document_replaces_its_chunks(add, run, store):
    add(text="Old text about theft.")
    run()
    add(text="New text about murder.", sha="b")
    assert run()["ok"] == 1
    assert [c.text for c in store.chunks_for("lci:report-1")] == ["New text about murder."]


def test_changed_chunking_flags_rechunk(add, run, settings):
    add()
    run()
    flags = settings.flags.model_copy(update={"chunking": settings.flags.chunking.model_copy(update={"context_header": False})})
    assert run(settings.model_copy(update={"flags": flags}))["ok"] == 1


def test_needs_ocr_documents_are_skipped_visibly(add, run, store):
    add(status="needs_ocr")
    assert run() == {"skipped_needs_ocr": 1} and store.counts()["chunks"] == 0


def test_zero_chunks_is_a_failure(add, run, ledger):
    add(text=" \n ")
    assert run() == {"failed": 1}
    assert ledger.failures("chunk") == [("lci:report-1@v1", "no text to chunk")]


def test_failure_removes_the_old_chunks(add, run, store):
    add()
    run()
    add(text=" ", sha="b")
    assert run() == {"failed": 1} and store.counts()["chunks"] == 0


def test_chunk_cap_stops_the_run(add, run, settings):
    add("lci:report-1")
    add("lci:report-2")
    capped = settings.model_copy(update={"index": settings.index.model_copy(update={"max_chunks": 1})})
    with pytest.raises(ChunkCapExceeded):
        run(capped)


def test_limit(add, run):
    add("lci:report-1")
    add("lci:report-2")
    assert run(limit=1)["ok"] == 1 and run() == {"chunks": 1, "ok": 1, "unchanged": 1}


def test_a_new_version_without_text_withdraws_the_old_one(add, run, store, ledger):
    add()
    run()
    add(sha="b", status="needs_ocr")
    assert run() == {"skipped_needs_ocr": 1, "withdrawn": 1}
    assert store.counts()["chunks"] == 0 and not ledger.done_keys("chunk")


def test_a_rewritten_text_file_is_chunked_again(add, run, settings, store):
    add(text="Old text.")
    run()
    (settings.paths.normalized_dir / "t2/lci_report-1.txt").write_text("Text after OCR.", encoding="utf-8")
    assert run()["ok"] == 1 and store.chunks_for("lci:report-1")[0].text == "Text after OCR."


def test_curated_act_dates_are_part_of_the_fingerprint(settings, monkeypatch):
    record = make_record("indiacode:BNS", text_path="x.txt")
    before = fingerprint(record, settings)
    monkeypatch.setitem(ACTS, "BNS", replace(ACTS["BNS"], not_in_force=()))
    assert fingerprint(record, settings) != before


def test_only_acts_are_chunked_again_when_the_statute_chunker_changes(settings, monkeypatch):
    act, judgment = make_record("indiacode:BNS", text_path="x.txt"), make_record("sc:1", tier="t3", authority="judgment", doc_type="judgment", text_path="x.txt")
    before = [fingerprint(r, settings) for r in (act, judgment)]
    monkeypatch.setattr("bharat_law.ingest.chunk.STATUTE_VERSION", "v99")
    after = [fingerprint(r, settings) for r in (act, judgment)]
    assert after[0] != before[0] and after[1] == before[1]


@pytest.fixture
def add_case(settings, registry):
    def _add(cited=(), text="+ CRL.M.C. 1/2025\nThe petition is allowed.", sha="a", **extra):
        name = "t4/case.txt"
        path = settings.paths.normalized_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="")
        registry.upsert(make_record("hc:7_26:case", sha256=sha * 64, tier="t4", authority="judgment", doc_type="judgment",
                                    domain="other", court="High Court of Delhi", **extra))
        registry.set_normalized("hc:7_26:case", text_path=name, status="ok", page_count=1, cited_sections=cited)
    return _add


def test_high_court_cases_that_cite_no_criminal_act_are_left_out(add_case, run, store):
    add_case(cited=("act:COI:a226",))
    assert run() == {"skipped_not_criminal": 1} and store.counts()["chunks"] == 0


def test_a_case_that_no_longer_qualifies_leaves_the_store(add_case, run, store):
    add_case(cited=("act:BNSS:s528",))
    assert run()["ok"] == 1
    add_case(sha="b")
    assert run() == {"skipped_not_criminal": 1, "withdrawn": 1} and store.counts()["chunks"] == 0


def test_without_metadata_the_first_page_tells_the_case_type(add_case, run):
    missing = {"extra": {"metadata": "missing"}, "cited": ("act:IEA:s65B",)}
    add_case(text="* IN THE HIGH COURT\n+ W.P.(C) 12/2025 & CM APPL. 3/2025\nEvidence.", **missing)
    assert run() == {"skipped_not_criminal": 1}
    add_case(text="* IN THE HIGH COURT\n+ BAIL APPLN. 12/2025\nEvidence.", sha="b", **missing)
    assert run()["ok"] == 1


def test_every_case_is_chunked_when_the_filter_is_off(add_case, run, settings):
    add_case()
    everything = settings.model_copy(update={"sources": settings.sources.model_copy(update={"t4_criminal_only": False})})
    assert run(everything)["ok"] == 1


def test_the_second_copy_of_a_judgment_leaves_the_store(add, run, store, ledger, monkeypatch):
    add("sc:1")
    add("sc:2")
    assert run()["ok"] == 2
    copies = {"sc:2": Correction("0a1b2c3d4e5f", "the same PDF under a wrong page", duplicate_of="sc:1")}
    monkeypatch.setattr(chunk_module, "correction_for", copies.get)
    assert run() == {"skipped_duplicate": 1, "unchanged": 1, "withdrawn": 1}
    assert store.chunks_for("sc:2") == [] and store.chunks_for("sc:1")
    assert not ledger.done("sc:2@v1", "chunk")


def test_a_copy_whose_original_is_missing_is_reported(add, run, monkeypatch, caplog):
    add("sc:2")
    copies = {"sc:2": Correction("0a1b2c3d4e5f", "the same PDF under a wrong page", duplicate_of="sc:1")}
    monkeypatch.setattr(chunk_module, "correction_for", copies.get)
    assert run() == {"skipped_duplicate_without_original": 1}
    assert "sc:1" in caplog.text
