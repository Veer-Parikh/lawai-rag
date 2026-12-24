"""A judgment cut into the numbered paragraphs that its chunks, and so the sources of a result, are named after."""
from __future__ import annotations

from bharat_law.retrieval.judgment_text import Passage, passages_of

REPORT = [
    ("102 SUPREME COURT REPORTS [2022] 10 S.C.R.\nA\nv.\nB\nMurder - Whether proved - Held: The appeal fails.\n"
     "HELD: 1. The charge is proved.\n102D"),
    ("The sentence stands.\nCRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1 of 2022.\nKRISHNA, J. Leave granted.\n"
     "1. This appeal arises from a judg-\nment of the High Court.\n2. The facts are short.\n2005. That year the deceased left home."),
    "She did not come back.\n3. The appeal is dismissed.",
]


def test_the_headnote_is_kept_apart_and_paragraphs_run_over_pages():
    """Lines stay as printed: the title page is only readable that way."""
    assert passages_of(REPORT, reported=True) == [
        Passage("pg1", None, 1, True, "v.\nMurder - Whether proved - Held: The appeal fails.\nHELD: 1. The charge is proved."),
        Passage("pg2", None, 2, True, "The sentence stands."),
        Passage("pg2", None, 2, False, "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1 of 2022.\nKRISHNA, J. Leave granted."),
        Passage("p1", 1, 2, False, "1. This appeal arises from a judg-\nment of the High Court."),
        Passage("p2", 2, 2, False, "2. The facts are short.\n2005. That year the deceased left home.\nShe did not come back."),
        Passage("p3", 3, 3, False, "3. The appeal is dismissed."),
    ]


def test_a_copy_of_the_court_has_no_headnote():
    found = passages_of(["IN THE HIGH COURT OF DELHI\nCORAM: X\n1. Bail is sought.", "2. Granted."], reported=False)
    assert [(p.anchor, p.page, p.headnote) for p in found] == [("pg1", 1, False), ("p1", 1, False), ("p2", 2, False)]


def test_a_judgment_without_numbers_is_cut_at_its_pages():
    found = passages_of(["The rule was made absolute.", "", "The petition fails."], reported=False)
    assert [(p.anchor, p.text) for p in found] == [("pg1", "The rule was made absolute."), ("pg3", "The petition fails.")]


def test_no_word_is_lost_or_moved():
    words = " ".join(p.text for p in passages_of(REPORT, reported=True)).split()
    furniture = {"A", "B", "102D"}  # margin letters and page numbers
    assert words == [w for w in " ".join(REPORT).replace("102 SUPREME COURT REPORTS [2022] 10 S.C.R.", "").split() if w not in furniture]


def test_every_chunk_is_named_after_a_passage(settings):
    """The page of a judgment is opened at the anchor of a source."""
    from bharat_law.ingest.chunking.judgment import chunk_judgment
    from tests.unit.ingest.conftest import make_record

    record = make_record("sc:2022_10_1_9", tier="t3", authority="judgment", doc_type="judgment", title="A versus B")
    chunked = chunk_judgment(record, REPORT, settings=settings, count_tokens=lambda texts: [len(t.split()) for t in texts], corpus_version="v1")
    assert chunked.chunks
    assert {c.anchor.rsplit(":", 1)[1] for c in chunked.chunks} <= {p.anchor for p in passages_of(REPORT, reported=True)}
