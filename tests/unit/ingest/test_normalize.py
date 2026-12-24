import io
import json
import re
import tarfile
from dataclasses import replace
from datetime import date
from types import SimpleNamespace

import pytest

from bharat_law.core.config import Settings
from bharat_law.ingest import normalize as normalize_module
from bharat_law.ingest.normalize import (
    NormalizedText,
    cited_sections_for,
    doc_filename,
    html_to_text,
    keep_own_pages,
    normalize_all,
    normalize_document,
    normalize_pdf,
    read_pdf_pages,
    refresh_citations,
    strip_boilerplate,
    strip_stamps,
    write_normalized,
)
from bharat_law.sources.corrections import Correction
from bharat_law.sources.raw import RawStore
from tests.helpers.pdf import make_pdf

from .conftest import make_record


@pytest.fixture
def settings_no_ocr(settings):
    return Settings(**{**settings.model_dump(), "flags": {"ingest": {"ocr_fallback": False}}}, _env_file=None)


def test_reads_text_per_page():
    assert [p.strip() for p in read_pdf_pages(make_pdf(["Section 103", "Section 104"]))] == ["Section 103", "Section 104"]


def test_strips_repeated_headers_and_page_numbers():
    pages = [f"THE GAZETTE OF INDIA EXTRAORDINARY\nBody {n}\nPage {n} of 5" for n in range(1, 6)]
    assert strip_boilerplate(pages) == [f"Body {n}" for n in range(1, 6)]


def test_keeps_lines_that_repeat_on_few_pages():
    pages = ["Punishment for murder\nA", "B", "C", "Punishment for murder\nD", "E"]   # 2 of 5 pages = 40%
    assert strip_boilerplate(pages) == pages


def test_short_documents_are_left_alone():
    pages = ["Header\nBody one", "Header\nBody two"]
    assert strip_boilerplate(pages) == pages


def test_boilerplate_flag_off_keeps_headers(settings_no_ocr):
    off = Settings(**{**settings_no_ocr.model_dump(), "flags": {"ingest": {"strip_boilerplate": False,
                                                                           "ocr_fallback": False}}},
                   _env_file=None)
    pdf = make_pdf([f"HEADER LINE\nBody text number {n} with enough characters\nPage {n}" for n in range(1, 4)])
    assert "HEADER LINE" in normalize_pdf(pdf, off).pages[0]
    assert "HEADER LINE" not in normalize_pdf(pdf, settings_no_ocr).pages[0]


def test_image_only_pdf_is_needs_ocr_not_ok(settings_no_ocr):
    result = normalize_pdf(make_pdf(["", ""]), settings_no_ocr)
    assert result.status == "needs_ocr" and result.empty_pages == [1, 2]


def test_needs_ocr_when_tesseract_is_missing(settings, monkeypatch):
    def unavailable(page):
        raise normalize_module.OcrUnavailable("tesseract not installed")

    monkeypatch.setattr(normalize_module, "_ocr_page", unavailable)
    result = normalize_pdf(make_pdf(["", ""]), settings)
    assert result.status == "needs_ocr" and result.ocr_pages == []


def test_some_empty_pages_mark_partial(settings_no_ocr):
    result = normalize_pdf(make_pdf(["text " * 10, ""]), settings_no_ocr)
    assert result.status == "partial" and result.empty_pages == [2]


def test_ocr_fills_empty_pages_when_enabled(monkeypatch, settings):
    monkeypatch.setattr(normalize_module, "_ocr_page", lambda page: "OCR TEXT " * 5)
    result = normalize_pdf(make_pdf(["text " * 10, ""]), settings)
    assert result.status == "ocr" and result.ocr_pages == [2] and "OCR TEXT" in result.pages[1]
    assert result.empty_pages == []


def test_html_to_text_drops_scripts_navigation_and_footer():
    html = ("<html><head><style>p{}</style><script>var tracking=1</script></head><body>"
            "<nav>Home | About</nav><h1>Press note</h1><p>First   paragraph.</p><p>Second paragraph.</p>"
            "<footer>Copyright notice</footer></body></html>")
    text = html_to_text(html)
    assert "tracking" not in text and "Home" not in text and "Copyright" not in text and "p{}" not in text
    assert text.splitlines() == ["Press note", "First paragraph.", "Second paragraph."]


def test_page_map_offsets_point_at_each_page(tmp_path, settings_no_ocr):
    result = normalize_pdf(make_pdf(["Page one text, ok", "Page two text", "Third"]), settings_no_ocr)
    record = make_record("indiacode:BNS")
    rel = write_normalized(tmp_path, record, result)
    with (tmp_path / rel).open(encoding="utf-8", newline="") as handle:
        text = handle.read()
    page_map = json.loads((tmp_path / rel).with_suffix("").with_suffix(".pages.json").read_text(encoding="utf-8"))
    assert [text[s:e] for s, e in page_map["pages"]] == result.pages
    assert rel.startswith("t0/") and text.count("\f") == 2


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _tar_with(member_name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        info = tarfile.TarInfo(member_name)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_reads_a_pdf_inside_a_tar_without_extracting(tmp_path, settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    pdf = make_pdf(["Judgment text long enough to count as a page"])
    tar = raw.put_bytes("t3", "sc/year=2023/english.tar", _tar_with("../../escape_EN.pdf", pdf))
    record = make_record("sc:x", tier="t3", authority="judgment", doc_type="judgment", raw_path=tar.relative,
                         raw_member="../../escape_EN.pdf", sha256=_sha(pdf),
                         source_url="https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar")
    result = normalize_document(record, raw, settings_no_ocr)
    assert result.extraction_status == "ok" and result.page_count == 1
    assert not list(tmp_path.rglob("escape_EN.pdf"))
    assert "Judgment text" in (settings_no_ocr.paths.normalized_dir / result.text_path).read_text(encoding="utf-8")


def test_html_and_text_documents_are_one_page(settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    html = raw.put_bytes("t2", "pib/note.html", "<p>Press release — BNS commencement</p>".encode())
    record = make_record("pib:1", tier="t2", authority="explanatory", doc_type="press_release",
                         raw_path=html.relative, source_url="https://pib.gov.in/x", sha256=html.sha256)
    result = normalize_document(record, raw, settings_no_ocr)
    assert result.extraction_status == "ok" and result.page_count == 1


def test_unreadable_pdf_is_failed_not_empty(settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    bad = raw.put_bytes("t0", "x/broken.pdf", b"%PDF-1.4 this is not really a pdf")
    result = normalize_document(make_record("bad", raw_path=bad.relative, sha256=bad.sha256), raw, settings_no_ocr)
    assert result.extraction_status == "failed" and result.text_path is None


def _register_pdfs(registry, raw, n=3):
    for i in range(n):
        f = raw.put_bytes("t0", f"x/{i}.pdf", make_pdf([f"Document {i} has plenty of text on its page"]))
        registry.upsert(make_record(f"doc:{i}", sha256=f.sha256, raw_path=f.relative))


def test_normalize_all_resumes_and_skips_done(settings_no_ocr, registry, ledger):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    _register_pdfs(registry, raw)
    assert normalize_all(registry, ledger, raw, settings_no_ocr, workers=1) == {"ok": 3}
    assert registry.get("doc:1").extraction_status == "ok"
    assert normalize_all(registry, ledger, raw, settings_no_ocr, workers=1) == {}
    changed = raw.put_bytes("t0", "x/1.pdf", make_pdf(["Document 1, second edition, with enough text"]))
    registry.upsert(make_record("doc:1", sha256=changed.sha256, raw_path=changed.relative))
    assert normalize_all(registry, ledger, raw, settings_no_ocr, workers=1) == {"ok": 1}


def test_normalize_all_in_worker_processes(settings_no_ocr, registry, ledger):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    _register_pdfs(registry, raw, n=2)
    assert normalize_all(registry, ledger, raw, settings_no_ocr, workers=2) == {"ok": 2}


def test_normalize_all_records_failures_in_the_ledger(settings_no_ocr, registry, ledger):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    bad = raw.put_bytes("t0", "x/broken.pdf", b"%PDF-1.4 broken")
    registry.upsert(make_record("bad", sha256=bad.sha256, raw_path=bad.relative))
    assert normalize_all(registry, ledger, raw, settings_no_ocr, workers=1) == {"failed": 1}
    (key, detail), = ledger.failures("normalize")
    assert key == "bad" and detail


def test_doc_filename_is_safe_and_distinct():
    assert doc_filename("a:b") != doc_filename("a_b")
    assert re.fullmatch(r"[A-Za-z0-9._-]+", doc_filename("sc:2023/10:x"))
    assert doc_filename("indiacode:BNS").startswith("indiacode_BNS-")


def test_judgments_get_cited_sections_and_statutes_do_not(settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    text = "The appellant was convicted under Section 302 IPC by the Sessions Court."
    tar = raw.put_bytes("t3", "sc/2020.tar", _tar_with("j_EN.pdf", make_pdf([text])))
    judgment = make_record("sc:j", tier="t3", authority="judgment", doc_type="judgment", raw_path=tar.relative,
                           raw_member="j_EN.pdf", sha256=_sha(make_pdf([text])),
                           source_url="https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar")
    assert normalize_document(judgment, raw, settings_no_ocr).cited_sections == ("act:IPC:s302",)
    act = raw.put_bytes("t0", "x/act.pdf", make_pdf([text]))
    statute = normalize_document(make_record("act", raw_path=act.relative, sha256=act.sha256), raw, settings_no_ocr)
    assert statute.extraction_status == "ok" and statute.cited_sections == ()


def test_a_file_whose_bytes_changed_since_registration_fails(settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    f = raw.put_bytes("t0", "x/act.pdf", make_pdf(["A statute with enough text on its page"]))
    result = normalize_document(make_record("act", raw_path=f.relative, sha256="b" * 64), raw, settings_no_ocr)
    assert result.extraction_status == "failed" and result.text_path is None


def test_a_swapped_tar_member_fails_and_its_neighbours_do_not(settings_no_ocr):
    import hashlib

    raw = RawStore(settings_no_ocr.paths.raw_dir)
    good = make_pdf(["Judgment one has plenty of text on this page"])
    other = make_pdf(["Judgment two has plenty of text on this page"])
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in (("a_EN.pdf", good), ("b_EN.pdf", other)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    stored = raw.put_bytes("t3", "sc/2023/english.tar", buffer.getvalue())
    common = {"tier": "t3", "authority": "judgment", "doc_type": "judgment", "raw_path": stored.relative,
              "source_url": "https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar"}
    records = [make_record("sc:a", raw_member="a_EN.pdf", sha256=hashlib.sha256(good).hexdigest(), **common),
               make_record("sc:b", raw_member="b_EN.pdf", sha256=hashlib.sha256(good).hexdigest(), **common)]
    results = normalize_module._normalize_group(raw.root, settings_no_ocr, records)
    assert [r.extraction_status for r, _ in results] == ["ok", "failed"]
    assert "sha256 mismatch" in results[1][1]


class _CrashingPool:
    """Stands in for ProcessPoolExecutor: a worker dies on any group containing doc:1, breaking the whole pool."""

    def __init__(self, max_workers):
        self.broken = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, root, settings, group):
        from concurrent.futures import Future
        from concurrent.futures.process import BrokenProcessPool

        future = Future()
        if self.broken or any(r.doc_id == "doc:1" for r in group):
            self.broken = True
            future.set_exception(BrokenProcessPool("a worker process died"))
        else:
            future.set_result(fn(root, settings, group))
        return future


def test_a_crashing_worker_fails_only_its_own_document(settings_no_ocr, registry, ledger):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    _register_pdfs(registry, raw, n=4)
    counts = normalize_all(registry, ledger, raw, settings_no_ocr, workers=2, executor=_CrashingPool)
    assert counts == {"failed": 1, "ok": 3}
    assert ledger.status("doc:1", "normalize") == "failed"
    assert "worker" in dict(ledger.failures("normalize"))["doc:1"]
    # failed documents are retried on the next run; the crash is contained again, the run still finishes
    assert normalize_all(registry, ledger, raw, settings_no_ocr, workers=2, executor=_CrashingPool) == {"failed": 1}


def test_refreshing_citations_reads_the_stored_text(settings_no_ocr, registry):
    for name, cited in (("a", ("act:IPC:s1",)), ("b", ("act:BNS:s103",))):
        doc_id = f"sc:{name}"
        registry.upsert(make_record(doc_id, tier="t3", authority="judgment", doc_type="judgment"))
        path = settings_no_ocr.paths.normalized_dir / f"t3/{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("under Section 103\fof the BNS", encoding="utf-8", newline="")
        registry.set_normalized(doc_id, text_path=f"t3/{name}.txt", status="ok", page_count=2, cited_sections=cited)
    assert refresh_citations(registry, settings_no_ocr, tier="t3", workers=1) == {"changed": 1, "unchanged": 1}
    record = registry.get("sc:a")
    assert record.cited_sections == ("act:BNS:s103",) and record.page_count == 2 and record.extraction_status == "ok"


@pytest.mark.parametrize("workers", [1, 2])
def test_the_day_of_a_judgment_decides_which_code_it_cites(settings_no_ocr, registry, workers):
    for name, decided in (("old", date(1965, 3, 4)), ("new", date(1998, 3, 4))):
        registry.upsert(make_record(f"sc:{name}", tier="t3", authority="judgment", doc_type="judgment", decision_date=decided))
        path = settings_no_ocr.paths.normalized_dir / f"t3/{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Section 342 Cr.P.C. and Section 302 IPC", encoding="utf-8", newline="")
        registry.set_normalized(f"sc:{name}", text_path=f"t3/{name}.txt", status="ok", page_count=1)
    refresh_citations(registry, settings_no_ocr, tier="t3", workers=workers)
    assert registry.get("sc:old").cited_sections == ("act:IPC:s302",)
    assert registry.get("sc:new").cited_sections == ("act:CrPC:s342", "act:IPC:s302")
    text = NormalizedText(pages=["Section 342 Cr.P.C."], status="ok", empty_pages=[])
    assert cited_sections_for(registry.get("sc:old"), text) == () and cited_sections_for(registry.get("sc:new"), text) == ("act:CrPC:s342",)


def test_refreshing_citations_fails_loudly_when_a_text_is_gone(settings_no_ocr, registry):
    registry.upsert(make_record("sc:a", tier="t3", authority="judgment", doc_type="judgment"))
    registry.set_normalized("sc:a", text_path="t3/gone.txt", status="ok", page_count=1)
    with pytest.raises(FileNotFoundError):
        refresh_citations(registry, settings_no_ocr, tier="t3", workers=1)


def test_court_stamps_are_not_text():
    page = ("1. The petition is allowed.\nSignature Not Verified\nDigitally Signed\nBy:ZEENAT PRAVEEN\nSigning Date:09.12.2025\n"
            "17:41:22\nThis is a digitally signed order.\nThe authenticity of the order can be re-verified from Delhi High Court "
            "Order Portal by scanning the QR code shown above.\nThe Order is downloaded from the DHC Server on 31/05/2025 at 15:00:21")
    assert strip_stamps([page]) == ["1. The petition is allowed."]
    kept = "2. The document was digitally signed by the accused.\nThe hearing began at 15:00:21"
    assert strip_stamps([kept]) == [kept]


def test_pages_of_another_case_are_emptied_and_the_page_numbers_stay():
    text = NormalizedText(pages=["Case A", "", "Case A ends", "Case B", ""], status="partial", empty_pages=[2, 5])
    own = keep_own_pages(text, 1, 3)
    assert (own.pages, own.status, own.empty_pages) == (["Case A", "", "Case A ends", "", ""], "partial", [2])
    assert keep_own_pages(text, 3, 4).status == "ok"
    assert keep_own_pages(text, 5, 5).status == "needs_ocr"
    scanned = NormalizedText(pages=["A", "B"], status="ocr", ocr_pages=[2])
    assert (keep_own_pages(scanned, 1, 1).status, keep_own_pages(scanned, 1, 1).ocr_pages) == ("ok", [])
    assert keep_own_pages(scanned, 2, 2).status == "ocr"


def test_a_page_the_pdf_does_not_have_is_an_error():
    with pytest.raises(ValueError, match="3 to 4"):
        keep_own_pages(NormalizedText(pages=["A", "B", "C"], status="ok"), 3, 4)


TWO_CASES = ["He was convicted under section 302 of the Indian Penal Code.",
             "The other case is about section 420 of the Indian Penal Code."]


@pytest.fixture
def judgment(settings_no_ocr, registry, ledger, monkeypatch):
    """A judgment whose PDF has a second case, the corrections, and a function that normalises."""
    corrections = {}
    monkeypatch.setattr(normalize_module, "correction_for", corrections.get)
    raw = RawStore(settings_no_ocr.paths.raw_dir)

    def publish(pages, name="a"):
        stored = raw.put_bytes("t3", f"sc/{name}.pdf", make_pdf(pages))
        registry.upsert(make_record("sc:1", tier="t3", authority="judgment", doc_type="judgment", sha256=stored.sha256,
                                    raw_path=stored.relative, citation="[1972] 3 S.C.R. 848"))
        return stored.sha256[:12]

    def run():
        return normalize_all(registry, ledger, raw, settings_no_ocr, workers=1)

    return SimpleNamespace(sha=publish(TWO_CASES), corrections=corrections, publish=publish, run=run)


def test_a_correction_is_applied_and_a_new_one_reads_the_document_again(judgment, registry, settings_no_ocr):
    assert judgment.run() == {"ok": 1} and judgment.run() == {}
    assert registry.get("sc:1").cited_sections == ("act:IPC:s302", "act:IPC:s420")

    correction = Correction(judgment.sha, "page 2 is another case", pages=(1, 1), citation="[1972] 3 S.C.R. 948")
    judgment.corrections["sc:1"] = correction
    assert judgment.run() == {"ok": 1} and judgment.run() == {}
    record = registry.get("sc:1")
    assert (record.cited_sections, record.citation, record.page_count) == (("act:IPC:s302",), "[1972] 3 S.C.R. 948", 2)
    stored = (settings_no_ocr.paths.normalized_dir / record.text_path).read_text(encoding="utf-8")
    assert "302" in stored and "420" not in stored and stored.count("\f") == 1

    judgment.corrections["sc:1"] = replace(correction, reason="said better")
    assert judgment.run() == {}, "the wording of the reason changes nothing"


def test_without_its_correction_a_judgment_has_the_published_citation_again(judgment, registry):
    for citation in ("[1972] 3 S.C.R. 948", "[1972] 3 S.C.R. 949"):
        judgment.corrections["sc:1"] = Correction(judgment.sha, "r", citation=citation)
        assert judgment.run() == {"ok": 1} and registry.get("sc:1").citation == citation
    judgment.corrections["sc:1"] = Correction(judgment.sha, "r", pages=(1, 1))
    assert judgment.run() == {"ok": 1} and registry.get("sc:1").citation == "[1972] 3 S.C.R. 848"
    del judgment.corrections["sc:1"]
    assert judgment.run() == {"ok": 1}
    assert registry.get("sc:1").cited_sections == ("act:IPC:s302", "act:IPC:s420")
    assert registry.get("sc:1").extra == {}


def test_reading_the_citations_again_keeps_the_correction(judgment, registry, settings_no_ocr):
    judgment.corrections["sc:1"] = Correction(judgment.sha, "r", citation="[1972] 3 S.C.R. 948")
    judgment.run()
    record = registry.get("sc:1")
    registry.set_normalized("sc:1", text_path=record.text_path, status="ok", page_count=2, citation=record.citation)  # no sections
    assert refresh_citations(registry, settings_no_ocr, tier="t3", workers=1) == {"changed": 1}
    assert registry.get("sc:1").citation == "[1972] 3 S.C.R. 948" and registry.get("sc:1").cited_sections


@pytest.mark.parametrize("kind", [{"pages": (1, 1)}, {"citation": "[1972] 3 S.C.R. 948"}, {"duplicate_of": "sc:2"}])
def test_a_correction_is_not_applied_to_another_file(judgment, registry, ledger, kind):
    judgment.corrections["sc:1"] = Correction(judgment.sha, "r", **kind)
    judgment.publish(["The repaired copy of the judgment.", "Its second page."], name="b")
    assert judgment.run() == {"failed": 1}
    assert registry.get("sc:1").text_path is None
    assert "another file" in dict(ledger.failures("normalize"))["sc:1"]
