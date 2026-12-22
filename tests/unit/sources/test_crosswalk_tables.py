import json
import re

import pytest

from bharat_law.legal.crosswalk import SEED_PATH, CrosswalkStore
from bharat_law.sources.crosswalk_tables import (
    SeedRow,
    correct,
    is_mapping_table,
    parse_table_rows,
    relation_for,
)


def test_parses_equivalent_row():
    rows = parse_table_rows([["103(1)", "Punishment for murder", "302", "Punishment for murder"]],
                            new_code="BNS", old_code="IPC")
    assert rows == [SeedRow("IPC", "302", "Punishment for murder", "BNS", "103(1)",
                            "Punishment for murder", "equivalent", "")]

def test_new_section_without_predecessor():
    [row] = parse_table_rows([["111", "Organised crime", "____", "____", "New Provision"]], new_code="BNS", old_code="IPC")
    assert row.from_code is None and row.to_section == "111" and row.relation == "new"

def test_header_and_blank_rows_are_skipped():
    rows = parse_table_rows([["BNS Section", "Heading", "IPC Section", "Heading"], [None, None, None, None],
                             ["Sec. 4", "Punishments", "Section 53", "Punishments"]], new_code="BNS", old_code="IPC")
    assert [(r.from_section, r.to_section) for r in rows] == [("53", "4")]

def test_relation_markers():
    assert relation_for("Modified", has_old=True, has_new=True) == "modified"
    assert relation_for(None, has_old=True, has_new=False) == "omitted"
    assert relation_for("", has_old=True, has_new=True) == "equivalent"

def test_generated_seed_covers_all_three_codes():
    data = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    rows = data["rows"]
    assert any(r["from_code"] == "IPC" and r["from_section"] == "302" and r["to_code"] == "BNS"
               and r["to_section"] == "103(1)" for r in rows)
    for code in ("IPC", "CrPC", "IEA"):
        assert sum(r["from_code"] == code for r in rows) > 100
    assert all(p["sha256"] and p["url"] and p["authority"] == "explanatory" for p in data["provenance"])

def test_seed_roundtrips_non_ascii(tmp_path):
    seed = tmp_path / "seed.json"
    seed.write_text(json.dumps({"rows": [{"from_code": "IPC", "from_section": "1", "from_heading": "Title – “extent”",
        "to_code": "BNS", "to_section": "1", "to_heading": "Short title – extent", "relation": "equivalent",
        "note": ""}]}, ensure_ascii=False), encoding="utf-8")
    store = CrosswalkStore(tmp_path / "cw.sqlite3", seed_path=seed)
    assert store.search("IPC 1")[0].from_heading == "Title – “extent”"


def test_slash_joined_subsections_are_split():
    rows = parse_table_rows([["324(4)/(5)", "Mischief", "426\n427", "Punishment for mischief", "Clubbed"]],
                            new_code="BNS", old_code="IPC")
    assert [(r.from_section, r.to_section) for r in rows] == [("426", "324(4)"), ("427", "324(5)")]
    [wrapped] = parse_table_rows([["64", "Punishment for rape", "376\n(1)/(2)", "Punishment for rape", "Minor change"]],
                                 new_code="BNS", old_code="IPC")[:1]
    assert wrapped.from_section == "376(1)" and wrapped.relation == "modified"


def test_uneven_grouped_rows_are_flagged_in_the_note():
    rows = parse_table_rows([["324(1)/(2)/(3)", "Mischief", "425\n426", "Mischief", "Clubbed"]],
                            new_code="BNS", old_code="IPC")
    assert len(rows) == 6
    assert all(r.note.startswith("Grouped in source: 2 old / 3 new sections.") for r in rows)


def test_fetch_goes_through_the_guarded_client(tmp_path):
    import httpx
    import pytest

    from bharat_law.core.config import SourcesSettings
    from bharat_law.sources import crosswalk_tables
    from bharat_law.sources.http import PoliteClient
    from bharat_law.sources.registry import ManualOnlySource, SourceRegistry

    def redirect_to_india_code(request):
        return httpx.Response(302, headers={"location": "https://www.indiacode.gov.in/primer.pdf"})

    client = PoliteClient(SourcesSettings(), SourceRegistry(), transport=httpx.MockTransport(redirect_to_india_code),
                          sleep=lambda s: None)
    with pytest.raises(ManualOnlySource):
        crosswalk_tables.fetch(tmp_path, client=client)
    assert not list(tmp_path.iterdir())

    pdf = PoliteClient(SourcesSettings(), SourceRegistry(), sleep=lambda s: None,
                       transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"%PDF-1.7 primer")))
    path = crosswalk_tables.fetch(tmp_path, client=pdf)
    assert path.read_bytes() == b"%PDF-1.7 primer" and crosswalk_tables.fetch(tmp_path, client=pdf) == path


def test_a_numbered_table_of_time_limits_is_not_a_mapping():
    """Pages 87-89 of the source list new BNSS time limits: "1. | 19(3) | ..." was read as "BNS section 1 is new"."""
    assert not is_mapping_table([["Sl No.", "Section", "Description", "Timeline"], ["1.", "19(3)", "Appointment", "14 days"]])
    assert is_mapping_table([["The Bharatiya Nagarik\nSuraksha Sanhita", "", "Code of Criminal\nProcedure, 1973", "", "Changes"]])
    assert is_mapping_table([["103(1)", "Punishment for murder", "302", "Punishment for murder", "No change"]])  # continued page


def test_no_heading_of_the_seed_is_a_section_number():
    rows = json.loads(SEED_PATH.read_text(encoding="utf-8"))["rows"]
    assert not [r for r in rows if re.fullmatch(r"\d+(\(\w+\))*", (r["from_heading"] or r["to_heading"] or "").strip())]


def pairs(rows, new_code="BNS", old_code="IPC", **options):
    return [(r.from_section, r.to_section, r.relation) for r in parse_table_rows(rows, new_code=new_code, old_code=old_code, **options)]


def test_letters_after_a_hyphen_belong_to_the_section():
    """The CrPC table writes "436-A": the row was read as "BNSS 479 is new"."""
    assert pairs([["479", "Maximum period", "436-A", "Maximum period", "Bail may be granted"]], "BNSS", "CrPC") == [("436A", "479", "modified")]


def test_ranges_are_spelled_out():
    assert pairs([["308", "Extortion", "383-389", "Extortion", "Clubbed"]]) == [(str(n), "308", "modified") for n in range(383, 390)]
    assert pairs([["320-323", "Of fraudulent deeds", "421-424", "Of fraudulent deeds", "Minor change"]]) == [
        ("421", "320", "modified"), ("422", "321", "modified"), ("423", "322", "modified"), ("424", "323", "modified")]
    assert {old for old, _, _ in pairs([["329", "Trespass", "441-442,\n447-448", "Trespass", "Clubbed"]])} == {"441", "442", "447", "448"}


def test_ranges_mixed_with_other_sections_are_a_group_even_if_the_numbers_match():
    rows = parse_table_rows([["337-\n341\n341\n(3)/(4)", "Forgery", "466-467,\n474,\n470-473\n______", "Forgery", "Two new sub-sections"]],
                            new_code="BNS", old_code="IPC")
    assert len(rows) == 49 and all(r.note.startswith("Grouped in source: 7 old / 7 new sections.") for r in rows)


def test_a_slash_at_the_end_of_a_line_joins_two_labels():
    assert {new for _, new, _ in pairs([["8(4)/\n8(5)\n8(6)", "", "66\n67", "Imprisonment", ""]])} == {"8(4)", "8(5)", "8(6)"}


def test_a_blank_cell_continues_the_row_above():
    """Page 51 starts with the rest of the last row of page 50: "489B" was read as omitted from the new law."""
    above = ["179", "Using as genuine", "239\n240", "Delivery of coin", "Clubbed"]
    assert pairs([["", "", "260\n489B", "Using as genuine", ""]], above=above) == [("260", "179", "modified"), ("489B", "179", "modified")]
    assert pairs([["72", "Disclosure of identity", "228A", "Disclosure of identity", "No change"], ["73", "Printing", "", "", ""]]) == [
        ("228A", "72", "equivalent"), ("228A", "73", "equivalent")]
    assert pairs([["", "", "497", "Adultery", "Deleted"]], above=above) == [("497", None, "omitted")]


def test_what_cannot_be_read_stops_the_build():
    with pytest.raises(ValueError, match="383-9999"):
        pairs([["308", "Extortion", "383-9999", "Extortion", ""]])
    with pytest.raises(ValueError, match="no section"):
        pairs([["308", "Extortion", "", "", ""]])


def test_the_seed_says_new_or_omitted_only_where_the_table_does():
    rows = json.loads(SEED_PATH.read_text(encoding="utf-8"))["rows"]
    new = {f"{r['to_code']} {r['to_section']}" for r in rows if r["relation"] == "new"}
    omitted = {f"{r['from_code']} {r['from_section']}" for r in rows if r["relation"] == "omitted"}
    assert not new & {"BNS 73", "BNS 308", "BNS 316", "BNS 329", "BNSS 479", "BNSS 38", "BNSS 290"} and {"BNS 111", "BNS 304", "BNSS 172"} <= new
    assert not omitted & {"IPC 489B", "IPC 489C", "IPC 462"} and {"IPC 497", "IPC 124A", "IPC 377"} <= omitted
    found = {(r["from_code"], r["from_section"], r["to_section"]) for r in rows}
    assert {("IPC", "383", "308"), ("CrPC", "436A", "479"), ("CrPC", "41D", "38"), ("IPC", "423", "322")} <= found


def test_misprints_of_the_table_are_corrected_and_marked():
    rows = json.loads(SEED_PATH.read_text(encoding="utf-8"))["rows"]
    found = {(r["from_section"], r["to_section"]): r for r in rows if r["from_code"] == "IPC"}
    assert ("376", "70") not in found and ("288", "267") not in found and ("6", "1(6)") not in found
    assert "376D" in found["376D", "70"]["note"] and "288" in found["228", "267"]["note"]  # what is printed stays visible
    assert found["5", "1(6)"]["relation"] == "equivalent" and ("6", "3(1)") in found and ("288", "290") in found


def test_a_correction_that_no_longer_applies_stops_the_build():
    row = SeedRow("IPC", "302", "Punishment for murder", "BNS", "103(1)", "Punishment for murder", "equivalent", "")
    with pytest.raises(ValueError, match="misprint"):
        correct([(1, row)], "IPC")
