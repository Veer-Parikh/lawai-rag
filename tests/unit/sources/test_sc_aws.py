import io
import json
import tarfile
from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from bharat_law.core.config import Settings
from bharat_law.sources.aws_open_data import METADATA_COLUMNS, parse_decision_date, read_metadata
from bharat_law.sources.base import AcquireContext, SourceLayoutChanged
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.raw import RawStore
from bharat_law.sources.registry import SourceRegistry
from bharat_law.sources.sc_aws import ATTRIBUTION, BUCKET, SCAdapter, parse_index

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures" / "aws"
PII = "Adv. X, +91 98765 43210, x@example.com"


def _parquet(rows: list[dict]) -> bytes:
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)
    return buffer.getvalue()


def _row(path, decided="05-09-2023", **extra):
    row = {"title": f"A versus B ({path})", "petitioner": "A", "respondent": "B", "description": "long text",
           "judge": "J1", "author_judge": "J1", "citation": "[2023] 10 S.C.R. 1001", "case_id": "2023 INSC 800",
           "cnr": "ESCR01", "decision_date": decided, "disposal_nature": "Dismissed", "court": "Supreme Court",
           "available_languages": "english", "raw_html": PII, "path": path, "nc_display": "2023INSC800",
           "scraped_at": "x", "year": "2023"}
    row.update(extra)
    return row


def _tar(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def test_parse_index_v2_and_v1():
    v2 = parse_index(json.loads((FIXTURES / "english.index.v2.json").read_text(encoding="utf-8")))
    assert [(name, len(files), size) for name, files, size in v2] == [
        ("english.tar", 2, 20480), ("part-20260301T000000Z.tar", 1, 10240)]
    v1 = parse_index(json.loads((FIXTURES / "english.index.v1.json").read_text(encoding="utf-8")))
    assert v1 == [("english.tar", ["1990_1_1_10_EN.pdf"], None)]


def test_parse_index_rejects_unknown_layout():
    with pytest.raises(SourceLayoutChanged):
        parse_index({"year": 2023, "archives": []})


@pytest.mark.parametrize("value,expected", [("05-09-2023", date(2023, 9, 5)), ("2023-09-05", date(2023, 9, 5)),
                                            ("05/09/2023", date(2023, 9, 5)), ("not a date", None), (None, None),
                                            (datetime(2023, 9, 5, 0, 0), date(2023, 9, 5)),
                                            (date(2023, 9, 5), date(2023, 9, 5)), ("31-02-2023", None)])
def test_parse_decision_date(value, expected):
    assert parse_decision_date(value) == expected


def test_read_metadata_never_loads_raw_html(tmp_path):
    path = tmp_path / "m.parquet"
    path.write_bytes(_parquet([_row("2023_10_1001_1009")]))
    (row,) = read_metadata(path)
    assert "raw_html" not in row and "description" not in row and row["path"] == "2023_10_1001_1009"
    assert "raw_html" not in METADATA_COLUMNS and "description" not in METADATA_COLUMNS


@pytest.fixture
def world(tmp_path):
    """A fake bucket for 2023: index, metadata and one tar with two judgments (one without metadata)."""
    tar = _tar({"2023_10_1001_1009_EN.pdf": b"%PDF-1.7 one", "2023_7_322_346_EN.pdf": b"%PDF-1.7 two",
                "README.txt": b"not a judgment"})
    index = {"year": 2023, "parts": [{"name": "english.tar", "size": len(tar),
                                      "files": ["2023_10_1001_1009_EN.pdf", "2023_7_322_346_EN.pdf"]}]}
    parquet = _parquet([_row("2023_10_1001_1009")])
    calls = []

    def handler(request):
        calls.append(request.url.path)
        path = request.url.path
        if path == "/data/tar/year=2023/english/english.index.json":
            return httpx.Response(200, json=index)
        if path.endswith("/english.index.json"):
            return httpx.Response(404)
        if path == "/metadata/parquet/year=2023/metadata.parquet":
            return httpx.Response(200, content=parquet)
        if path == "/data/tar/year=2023/english/english.tar":
            return httpx.Response(200, content=tar)
        return httpx.Response(404)

    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "data", "state_dir": tmp_path / "state"},
                        sources={"sc_year_from": 2022, "sc_year_to": 2023})
    client = PoliteClient(settings.sources, SourceRegistry(), transport=httpx.MockTransport(handler),
                          sleep=lambda s: None)
    ctx = AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))
    return ctx, calls


def test_discover_reads_only_indexes_and_skips_missing_years(world):
    ctx, calls = world
    (item,) = SCAdapter(ctx.settings).discover(ctx)
    assert item.key == "sc:2023:english.tar" and item.raw_relative == "sc/2023/english.tar"
    assert item.url == f"{BUCKET}/data/tar/year=2023/english/english.tar" and item.kind == "tar"
    assert item.size_hint and item.meta["year"] == 2023
    assert all(p.endswith("index.json") for p in calls)


def _records(world):
    ctx, _ = world
    adapter = SCAdapter(ctx.settings)
    (item,) = adapter.discover(ctx)
    raw = adapter.fetch(ctx, item)
    return adapter.records(item, raw, datetime(2026, 12, 21, tzinfo=UTC)), raw, ctx


def test_records_join_tar_members_to_metadata(world):
    records, raw, ctx = _records(world)
    assert [r.doc_id for r in records] == ["sc:2023_10_1001_1009", "sc:2023_7_322_346"]
    first = records[0]
    assert first.decision_date == date(2023, 9, 5) and first.case_id == "2023 INSC 800"
    assert first.citation == "[2023] 10 S.C.R. 1001" and first.raw_member == "2023_10_1001_1009_EN.pdf"
    assert first.raw_path == raw.relative and first.court == "Supreme Court of India"
    assert ctx.raw.resolve("t3/sc/2023/metadata.parquet").exists()


def test_member_without_metadata_is_kept_and_marked(world):
    records, _, _ = _records(world)
    assert records[1].extra["metadata"] == "missing" and records[1].case_id == "2023_7_322_346"


def test_raw_html_never_leaves_the_parquet(world):
    records, _, _ = _records(world)
    dumped = "".join(r.model_dump_json() for r in records)
    assert "98765" not in dumped and "example.com" not in dumped


def test_sc_records_carry_cc_by_attribution(world):
    records, _, _ = _records(world)
    assert all(r.licence == "CC-BY-4.0" and r.extra["attribution"] == ATTRIBUTION for r in records)
    assert all(r.tier == "t3" and r.authority == "judgment" for r in records)


def test_member_hash_is_its_own_content(world):
    import hashlib

    records, _, _ = _records(world)
    assert records[0].sha256 == hashlib.sha256(b"%PDF-1.7 one").hexdigest()


def test_item_from_another_run_reads_metadata_from_the_store(world):
    ctx, _ = world
    first = SCAdapter(ctx.settings)
    (item,) = first.discover(ctx)
    raw = first.fetch(ctx, item)
    fresh = SCAdapter(ctx.settings)  # e.g. records re-built after a restart
    assert len(fresh.records(item, raw, datetime(2026, 12, 21, tzinfo=UTC))) == 2


def test_a_part_smaller_than_the_index_says_is_not_stored(world):
    from bharat_law.sources.http import FetchError

    ctx, _ = world
    adapter = SCAdapter(ctx.settings)
    (item,) = adapter.discover(ctx)
    import dataclasses

    short = dataclasses.replace(item, size_hint=item.size_hint + 512)
    with pytest.raises(FetchError, match="size"):
        adapter.fetch(ctx, short)
    assert not ctx.raw.resolve("t3/sc/2023/english.tar").exists()


def test_a_tar_missing_files_the_index_lists_is_a_layout_change(world):
    import dataclasses

    ctx, _ = world
    adapter = SCAdapter(ctx.settings)
    (item,) = adapter.discover(ctx)
    raw = adapter.fetch(ctx, item)
    listed = dataclasses.replace(item, meta={**item.meta, "files": [*item.meta["files"], "2023_99_1_2_EN.pdf"]})
    with pytest.raises(SourceLayoutChanged, match="2023_99_1_2_EN.pdf"):
        adapter.records(listed, raw, datetime(2026, 12, 21, tzinfo=UTC))


def _bucket(tmp_path, tar: bytes, parquet: bytes):
    index = {"year": 2023, "parts": [{"name": "english.tar", "size": len(tar), "files": ["2023_1_1_1_EN.pdf"]}]}
    answers = {"/data/tar/year=2023/english/english.index.json": httpx.Response(200, json=index),
               "/metadata/parquet/year=2023/metadata.parquet": httpx.Response(200, content=parquet),
               "/data/tar/year=2023/english/english.tar": httpx.Response(200, content=tar)}
    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "data", "state_dir": tmp_path / "state"},
                        sources={"sc_year_from": 2023, "sc_year_to": 2023})
    client = PoliteClient(settings.sources, SourceRegistry(),
                          transport=httpx.MockTransport(lambda r: answers.get(r.url.path, httpx.Response(404))),
                          sleep=lambda s: None)
    return AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))


@pytest.mark.parametrize("damage", ["tar", "parquet"])
def test_a_corrupt_archive_or_metadata_file_fails_its_item_not_the_run(tmp_path, damage):
    from bharat_law.ingest.acquire import acquire
    from bharat_law.ingest.documents import DocumentRegistry
    from bharat_law.ingest.ledger import StageLedger

    whole = _tar({"2023_1_1_1_EN.pdf": b"%PDF-1.7 " + b"x" * 2000})
    tar = whole[:1536] if damage == "tar" else whole  # cut inside the member's data
    parquet = b"PAR1 not really parquet PAR1" if damage == "parquet" else _parquet([_row("2023_1_1_1")])
    ctx = _bucket(tmp_path, tar, parquet)
    ledger = StageLedger(tmp_path / "ledger.sqlite3")
    report = acquire(SCAdapter(ctx.settings), ctx, DocumentRegistry(tmp_path / "docs.sqlite3"), ledger)
    assert report.failed == 1 and report.registered == 0 and report.stopped is None
    assert not ledger.done("sc:2023:english.tar", "fetch")
