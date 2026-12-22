import json
import re

from bharat_law.legal.crosswalk import SEED_PATH, CrosswalkStore
from bharat_law.sources.crosswalk_tables import SeedRow, is_mapping_table, parse_table_rows, relation_for


def test_parses_equivalent_row():
    rows = parse_table_rows([["103(1)", "Punishment for murder", "302", "Punishment for murder"]],
                            new_code="BNS", old_code="IPC")
    assert rows == [SeedRow("IPC", "302", "Punishment for murder", "BNS", "103(1)",
                            "Punishment for murder", "equivalent", "")]

def test_new_section_without_predecessor():
    [row] = parse_table_rows([["111", "Organised crime", "", ""]], new_code="BNS", old_code="IPC")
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
