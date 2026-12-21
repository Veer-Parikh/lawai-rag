import pytest

from bharat_law.ingest.inbox import checklist, import_inbox
from bharat_law.sources.manifests import ManifestEntry
from bharat_law.sources.raw import RawStore
from tests.helpers.pdf import make_pdf


def _entry(slug, title, *, expected_filename=None, match_title=None):
    return ManifestEntry(slug=slug, title=title, url=f"https://indiacode.gov.in/items/{slug}", publisher="LD",
                         doc_type="act", authority="india_code", publication_date=None, manual=True, tier="t0",
                         doc_id_prefix="indiacode", domain="criminal", licence="personal research",
                         expected_filename=expected_filename, match_title=match_title)


ENTRIES = [
    _entry("BNS", "The Bharatiya Nyaya Sanhita, 2023", expected_filename="a2023-45.pdf",
           match_title="BHARATIYA NYAYA SANHITA"),
    _entry("IPC", "The Indian Penal Code", expected_filename="A1860-45.pdf", match_title="INDIAN PENAL CODE"),
]


@pytest.fixture
def inbox(tmp_path):
    folder = tmp_path / "inbox"
    folder.mkdir()
    return folder


@pytest.fixture
def raw(tmp_path):
    return RawStore(tmp_path / "raw")


def test_imports_by_expected_filename_ignoring_case(inbox, raw):
    (inbox / "A2023-45.PDF").write_bytes(make_pdf(["anything"]))
    report = import_inbox(inbox, raw, ENTRIES)
    assert report.imported == {"A2023-45.PDF": "indiacode:BNS"}
    assert (raw.root / "t0" / "manual" / "BNS.pdf").exists() and not (inbox / "A2023-45.PDF").exists()


def test_imports_a_file_named_after_its_slug(inbox, raw):
    (inbox / "IPC.pdf").write_bytes(make_pdf(["x"]))
    assert import_inbox(inbox, raw, ENTRIES).imported == {"IPC.pdf": "indiacode:IPC"}


def test_identifies_by_the_title_on_the_first_page(inbox, raw):
    (inbox / "download (3).pdf").write_bytes(make_pdf(["THE INDIAN PENAL CODE\nACT NO. 45 OF 1860", "body"]))
    assert import_inbox(inbox, raw, ENTRIES).imported == {"download (3).pdf": "indiacode:IPC"}


def test_unknown_file_stays_in_the_inbox(inbox, raw):
    (inbox / "notes.pdf").write_bytes(make_pdf(["Some other Act altogether"]))
    report = import_inbox(inbox, raw, ENTRIES)
    assert report.imported == {} and report.unmatched == ["notes.pdf"] and (inbox / "notes.pdf").exists()


def test_two_titles_on_page_one_is_ambiguous(inbox, raw):
    entries = [*ENTRIES, _entry("X", "Other", match_title="NYAYA SANHITA")]
    (inbox / "both.pdf").write_bytes(make_pdf(["BHARATIYA NYAYA SANHITA"]))
    report = import_inbox(inbox, raw, entries)
    assert report.imported == {} and report.ambiguous == {"both.pdf": ["indiacode:BNS", "indiacode:X"]}


def test_an_html_page_saved_as_pdf_is_rejected(inbox, raw):
    (inbox / "a2023-45.pdf").write_bytes(b"<html>Session expired</html>")
    report = import_inbox(inbox, raw, ENTRIES)
    assert report.imported == {} and "a2023-45.pdf" in report.rejected
    assert (inbox / "a2023-45.pdf").exists()


def test_checklist_lists_what_is_still_missing(inbox, raw):
    (inbox / "IPC.pdf").write_bytes(make_pdf(["x"]))
    import_inbox(inbox, raw, ENTRIES)
    text = checklist(raw, ENTRIES)
    assert "The Bharatiya Nyaya Sanhita, 2023" in text and "https://indiacode.gov.in/items/BNS" in text
    assert "The Indian Penal Code" not in text


GAZETTE_BNS = ManifestEntry(slug="bns-act-45-of-2023", title="BNS (Gazette)", url="https://egazette.gov.in/",
                            publisher="Gazette", doc_type="act", authority="gazette", manual=True, tier="t0",
                            doc_id_prefix="gazette", match_title="(No. 45 of 2023)")


def test_gazette_masthead_decides_between_the_gazette_and_india_code_copies(inbox, raw):
    masthead = ("REGISTERED NO. DL-(N)04/0007/2003-23 " * 8 + "\nThe Gazette of India\nEXTRAORDINARY\n"
                "PART II - Section 1\nMINISTRY OF LAW AND JUSTICE\nNew Delhi, the 25th December, 2023\n"
                "THE BHARATIYA NYAYA SANHITA, 2023\n(No. 45 of 2023)")
    (inbox / "gazette.pdf").write_bytes(make_pdf([masthead]))
    (inbox / "consolidated.pdf").write_bytes(make_pdf([("THE BHARATIYA NYAYA SANHITA, 2023\n(No. 45 of 2023)\n"
                                                       "ARRANGEMENT OF SECTIONS")]))
    report = import_inbox(inbox, raw, [*ENTRIES, GAZETTE_BNS])
    assert report.imported == {"consolidated.pdf": "indiacode:BNS", "gazette.pdf": "gazette:bns-act-45-of-2023"}
