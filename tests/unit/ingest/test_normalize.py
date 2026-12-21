import io
import json
import re
import tarfile

import pytest

from bharat_law.core.config import Settings
from bharat_law.ingest import normalize as normalize_module
from bharat_law.ingest.normalize import (
    doc_filename,
    html_to_text,
    normalize_all,
    normalize_document,
    normalize_pdf,
    read_pdf_pages,
    strip_boilerplate,
    write_normalized,
)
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
                         raw_member="../../escape_EN.pdf",
                         source_url="https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar")
    result = normalize_document(record, raw, settings_no_ocr)
    assert result.extraction_status == "ok" and result.page_count == 1
    assert not list(tmp_path.rglob("escape_EN.pdf"))
    assert "Judgment text" in (settings_no_ocr.paths.normalized_dir / result.text_path).read_text(encoding="utf-8")


def test_html_and_text_documents_are_one_page(settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    html = raw.put_bytes("t2", "pib/note.html", "<p>Press release — BNS commencement</p>".encode())
    record = make_record("pib:1", tier="t2", authority="explanatory", doc_type="press_release",
                         raw_path=html.relative, source_url="https://pib.gov.in/x")
    result = normalize_document(record, raw, settings_no_ocr)
    assert result.extraction_status == "ok" and result.page_count == 1


def test_unreadable_pdf_is_failed_not_empty(settings_no_ocr):
    raw = RawStore(settings_no_ocr.paths.raw_dir)
    bad = raw.put_bytes("t0", "x/broken.pdf", b"%PDF-1.4 this is not really a pdf")
    result = normalize_document(make_record("bad", raw_path=bad.relative), raw, settings_no_ocr)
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
                           raw_member="j_EN.pdf",
                           source_url="https://indian-supreme-court-judgments.s3.amazonaws.com/x.tar")
    assert normalize_document(judgment, raw, settings_no_ocr).cited_sections == ("act:IPC:s302",)
    act = raw.put_bytes("t0", "x/act.pdf", make_pdf([text]))
    assert normalize_document(make_record("act", raw_path=act.relative), raw, settings_no_ocr).cited_sections == ()
