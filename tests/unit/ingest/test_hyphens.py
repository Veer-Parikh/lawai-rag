from __future__ import annotations

import pytest

from bharat_law.ingest.hyphens import repair_hyphens


@pytest.mark.parametrize(("raw", "expected"), [
    ("the Govern\x02ment of India", "the Government of India"),
    ("GOVERN\x02MENT", "GOVERNMENT"),
    ("under sub\x02section (2)", "under sub-section (2)"),
    ("cross\x02examination", "cross-examination"),
    ("powers\x02of-attorney", "powers-of-attorney"),
    ("Indo\x02Pakistan", "Indo-Pakistan"),
    ("section 65\x02B", "section 65-B"),
    ("respon\x02\ndent", "respondent"),
])
def test_a_broken_word_is_mended(raw, expected):
    assert repair_hyphens([raw]) == [expected]


def test_the_document_decides_when_it_can():
    assert repair_hyphens(["a postmortem report", "post\x02mortem"])[1] == "postmortem"
    assert repair_hyphens(["the co-operative society", "co\x02operative"])[1] == "co-operative"


def test_text_without_breaks_is_untouched():
    pages = ["well-known", "text"]
    assert repair_hyphens(pages) is pages
