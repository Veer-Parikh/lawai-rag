from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from bharat_law.core.config import Settings
from bharat_law.sources.base import AcquireContext, SourceItem, Unavailable
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.manifests import MANIFEST_DIR, ManifestAdapter, load_manifest
from bharat_law.sources.raw import RawStore
from bharat_law.sources.registry import DisallowedSource, ManualOnlySource, SourceRegistry

HEADER = """tier: t2
doc_id_prefix: t2
defaults:
  publisher: Ministry of Home Affairs
  authority: explanatory
  doc_type: handbook
  domain: criminal
  licence: GoI website terms
entries:
"""


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "m.yaml"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


@pytest.fixture
def ctx(tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, content=b"%PDF-1.7 handbook")

    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "data", "state_dir": tmp_path / "state"})
    client = PoliteClient(settings.sources, SourceRegistry(), transport=httpx.MockTransport(handler),
                          sleep=lambda s: None)
    context = AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))
    context.calls = calls  # type: ignore[attr-defined]
    return context


def test_manifest_rejects_unlisted_hosts(tmp_path):
    path = _write(tmp_path, "  - {slug: a, title: A, url: 'https://example.com/a.pdf'}\n")
    with pytest.raises(DisallowedSource):
        load_manifest(path, SourceRegistry())


def test_automated_entry_on_a_manual_host_is_rejected(tmp_path):
    path = _write(tmp_path, "  - {slug: a, title: A, url: 'https://indiacode.gov.in/items/x'}\n")
    with pytest.raises(ManualOnlySource):
        load_manifest(path, SourceRegistry())


def test_manual_entry_may_cite_a_manual_host(tmp_path):
    path = _write(tmp_path, "  - {slug: a, title: A, url: 'https://indiacode.gov.in/items/x', manual: true}\n")
    (entry,) = load_manifest(path, SourceRegistry())
    assert entry.manual and entry.doc_id == "t2:a" and entry.publisher == "Ministry of Home Affairs"


def test_manual_entry_without_file_is_unavailable(tmp_path, ctx):
    path = _write(tmp_path, "  - {slug: hb, title: MHA handbook, manual: true}\n")
    adapter = ManifestAdapter("t2", "t2", load_manifest(path, SourceRegistry()))
    (entry,) = adapter.discover(ctx)
    assert isinstance(entry, Unavailable) and entry.manual and entry.key == "t2:hb"
    assert entry.reason.startswith("manual download needed")


def test_manual_entry_with_file_is_adopted_without_a_request(tmp_path, ctx):
    path = _write(tmp_path, "  - {slug: hb, title: MHA handbook, manual: true, url: 'https://www.mha.gov.in/hb',"
                            " publication_date: 2024-06-01}\n")
    adapter = ManifestAdapter("t2", "t2", load_manifest(path, SourceRegistry()))
    manual = ctx.raw.root / "t2" / "manual" / "hb.pdf"
    manual.parent.mkdir(parents=True)
    manual.write_bytes(b"%PDF-1.7 by hand")
    (item,) = adapter.discover(ctx)
    assert isinstance(item, SourceItem)
    raw = adapter.fetch(ctx, item)
    assert raw.relative == "t2/manual/hb.pdf" and ctx.calls == []
    (record,) = adapter.records(item, raw, datetime(2026, 12, 21, tzinfo=UTC))
    assert record.doc_id == "t2:hb" and record.tier == "t2" and record.authority == "explanatory"
    assert record.publication_date == date(2024, 6, 1) and record.source_url == "https://www.mha.gov.in/hb"


def test_consolidated_as_of_comes_only_from_the_manifest(tmp_path, ctx):
    body = ("  - {slug: a, title: A, manual: true, url: 'https://indiacode.gov.in/'}\n"
            "  - {slug: b, title: B, manual: true, url: 'https://indiacode.gov.in/', consolidated_as_of: 2026-11-30}\n")
    path = tmp_path / "t1.yaml"
    path.write_text("tier: t1\ndoc_id_prefix: indiacode\ndefaults:\n  publisher: Legislative Department\n"
                    "  authority: india_code\n  doc_type: act\n  licence: India Code terms\nentries:\n" + body,
                    encoding="utf-8")
    adapter = ManifestAdapter("t1", "t1", load_manifest(path, SourceRegistry()))
    (ctx.raw.root / "t1" / "manual").mkdir(parents=True)
    for slug in ("a", "b"):
        (ctx.raw.root / "t1" / "manual" / f"{slug}.pdf").write_bytes(b"%PDF-1.7 " + slug.encode())
    dates = {}
    for item in adapter.discover(ctx):
        (record,) = adapter.records(item, adapter.fetch(ctx, item), datetime(2026, 12, 21, tzinfo=UTC))
        dates[record.doc_id] = record.consolidated_as_of
    assert dates == {"indiacode:a": None, "indiacode:b": date(2026, 11, 30)}


def test_a_newer_manual_copy_is_registered_on_the_next_run(tmp_path, ctx):
    import os

    from bharat_law.ingest.acquire import acquire
    from bharat_law.ingest.documents import DocumentRegistry
    from bharat_law.ingest.ledger import StageLedger

    path = _write(tmp_path, "  - {slug: hb, title: MHA handbook, manual: true, url: 'https://www.mha.gov.in/hb'}\n")
    adapter = ManifestAdapter("t2", "t2", load_manifest(path, SourceRegistry()))
    registry, ledger = DocumentRegistry(tmp_path / "docs.sqlite3"), StageLedger(tmp_path / "ledger.sqlite3")
    first = tmp_path / "first.pdf"
    first.write_bytes(b"%PDF-1.7 first edition")
    ctx.raw.adopt("t2", "manual/hb.pdf", first)
    assert acquire(adapter, ctx, registry, ledger).registered == 1
    assert acquire(adapter, ctx, registry, ledger).skipped == 1
    second = tmp_path / "second.pdf"
    second.write_bytes(b"%PDF-1.7 second edition")
    newer = ctx.raw.adopt("t2", "manual/hb.pdf", second)
    assert newer.relative != "t2/manual/hb.pdf"  # the store never overwrites the first copy
    old = (ctx.raw.root / "t2" / "manual" / "hb.pdf").stat().st_mtime
    os.utime(newer.path, (old + 60, old + 60))
    report = acquire(adapter, ctx, registry, ledger)
    assert report.registered == 1 and report.skipped == 0
    current = registry.get("t2:hb")
    assert current is not None and current.sha256 == newer.sha256 and current.raw_path == newer.relative


def test_automated_entry_is_downloaded(tmp_path, ctx):
    path = _write(tmp_path, "  - {slug: faq, title: FAQ, url: 'https://sansad.in/faq.pdf'}\n")
    adapter = ManifestAdapter("t2", "t2", load_manifest(path, SourceRegistry()))
    (item,) = adapter.discover(ctx)
    raw = adapter.fetch(ctx, item)
    assert raw.relative == "t2/sansad/faq.pdf" and len(ctx.calls) == 1


def test_shipped_t0_manifests_load():
    registry = SourceRegistry()
    acts = load_manifest(MANIFEST_DIR / "t0_india_code.yaml", registry)
    assert {e.slug for e in acts} == {"BNS", "BNSS", "BSA", "IPC", "CrPC", "IEA"}
    assert all(e.manual and e.extra["item_uuid"] for e in acts)
    assert all(e.url.startswith("https://indiacode.gov.in/items/") for e in acts if e.slug != "CrPC")  # ADR-0006
    gazette = load_manifest(MANIFEST_DIR / "t0_gazette.yaml", registry)
    sos = " ".join(e.match_title or "" for e in gazette)
    assert all(so in sos for so in ("S.O. 848(E)", "S.O. 849(E)", "S.O. 850(E)"))
    assert all(e.authority == "gazette" for e in gazette)
