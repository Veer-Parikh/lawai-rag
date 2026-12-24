import re

import pytest

from bharat_law.sources.corrections import CORRECTIONS_FILE, Correction, correction_for, load_corrections


def _write(tmp_path, text):
    path = tmp_path / "corrections.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_the_three_kinds_of_correction(tmp_path):
    path = _write(tmp_path, """
corrections:
  - {doc_id: "sc:1", sha256: 0a1b2c3d4e5f, pages: [1, 7], reason: "page 8 begins another case"}
  - {doc_id: "sc:2", sha256: 0a1b2c3d4e5f, citation: "[1972] 3 S.C.R. 948", reason: "the page printed on the judgment"}
  - {doc_id: "sc:3", sha256: 0a1b2c3d4e5f, duplicate_of: "sc:2", reason: "the same PDF"}
""")
    assert load_corrections(path) == {
        "sc:1": Correction(sha256="0a1b2c3d4e5f", reason="page 8 begins another case", pages=(1, 7)),
        "sc:2": Correction(sha256="0a1b2c3d4e5f", reason="the page printed on the judgment", citation="[1972] 3 S.C.R. 948"),
        "sc:3": Correction(sha256="0a1b2c3d4e5f", reason="the same PDF", duplicate_of="sc:2"),
    }


@pytest.mark.parametrize("entry", [
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, pages: [7, 1], reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, pages: [0, 1], reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, pages: [1], reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, pages: [1, 2]}',
    '{doc_id: "sc:1", pages: [1, 2], reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b, pages: [1, 2], reason: "r"}',
    '{doc_id: "sc:1", sha256: 123456789012, pages: [1, 2], reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, reason: "nothing to correct"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, page: [1, 2], reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, duplicate_of: "sc:1", reason: "r"}',
    '{doc_id: "sc:1", sha256: 0a1b2c3d4e5f, pages: [1, 2], reason: "r"}\n  - {doc_id: "sc:1", sha256: 0a1b2c3d4e5f, citation: "c", reason: "r"}',
])
def test_a_wrong_entry_is_refused(tmp_path, entry):
    with pytest.raises(ValueError):
        load_corrections(_write(tmp_path, f"corrections:\n  - {entry}\n"))


def test_the_list_of_the_project_is_valid():
    corrections = load_corrections(CORRECTIONS_FILE)
    assert corrections["sc:S_1996_6_106_109"].pages == (106, 109)
    assert correction_for("sc:S_1996_6_106_109") == corrections["sc:S_1996_6_106_109"]
    assert correction_for("sc:2020_1_1_10") is None
    for doc_id, correction in corrections.items():
        assert re.fullmatch(r"sc:(S_)?\d{4}_\d+_\d+_\d+", doc_id)
        if correction.duplicate_of:  # the one that stays is not left out as well
            assert not (kept := corrections.get(correction.duplicate_of)) or kept.duplicate_of is None
        if correction.citation:
            assert re.fullmatch(r"\[\d{4}\] (SUPP\. )?\d+ S\.C\.R\. \d+", correction.citation)
