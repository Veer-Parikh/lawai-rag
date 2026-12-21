import json
import shutil

import httpx
import pytest

from bharat_law.core.metrics import REGISTRY as METRICS
from bharat_law.ingest import acquire as acquire_module
from bharat_law.ingest.acquire import acquire
from bharat_law.sources.base import Unavailable
from bharat_law.sources.http import FetchError

from .conftest import FakeAdapter, make_record


def test_acquire_fetches_and_registers_records(ctx, registry, ledger):
    report = acquire(FakeAdapter(), ctx, registry, ledger)
    assert (report.discovered, report.fetched, report.registered, report.failed) == (3, 3, 3, 0)
    assert all(ledger.done(f"fake:{n}", "fetch") for n in range(3))
    assert registry.get("fake:1").raw_path == "t0/fake/1.pdf"
    assert ctx.raw.resolve("t0/fake/1.pdf").read_bytes() == b"%PDF-1.7 1"
    assert report.bytes == 3 * len(b"%PDF-1.7 1")


def test_rerun_skips_fetched_items(ctx, registry, ledger, calls):
    acquire(FakeAdapter(), ctx, registry, ledger)
    before = calls.count
    report = acquire(FakeAdapter(), ctx, registry, ledger)
    assert (report.fetched, report.skipped, calls.count) == (0, 3, before)


def test_failed_item_is_recorded_and_others_continue(ctx, registry, ledger, handler_box):
    ok = handler_box["handler"]
    handler_box["handler"] = lambda r: httpx.Response(404) if r.url.path.endswith("/1.pdf") else ok(r)
    report = acquire(FakeAdapter(), ctx, registry, ledger)
    assert (report.failed, report.registered) == (1, 2)
    key, detail = ledger.failures("fetch")[0]
    assert key == "fake:1" and detail.startswith("FetchError")


def test_unavailable_manual_items_count_separately(ctx, registry, ledger):
    adapter = FakeAdapter(unavailable=Unavailable(key="fake:manual", tier="t0", reason="not on disk", manual=True))
    report = acquire(adapter, ctx, registry, ledger)
    assert (report.manual_missing, report.failed) == (0 + 1, 0)
    assert ledger.status("fake:manual", "fetch") == "skipped"


def test_unavailable_automatic_items_are_failures(ctx, registry, ledger):
    adapter = FakeAdapter(unavailable=Unavailable(key="fake:nopdf", tier="t0", reason="no English PDF"))
    report = acquire(adapter, ctx, registry, ledger)
    assert report.failed == 1 and ledger.failures("fetch") == [("fake:nopdf", "no English PDF")]


def test_dry_run_downloads_nothing(ctx, registry, ledger, calls):
    report = acquire(FakeAdapter(), ctx, registry, ledger, dry_run=True)
    assert report.discovered == 3 and calls.count == 0 and list(registry.iter()) == []


def test_limit_stops_after_n_items(ctx, registry, ledger):
    assert acquire(FakeAdapter(), ctx, registry, ledger, limit=2).fetched == 2
    # the next limited run picks up where the last one stopped
    report = acquire(FakeAdapter(), ctx, registry, ledger, limit=2)
    assert (report.fetched, report.skipped) == (1, 2)


def test_disk_floor_stops_the_run_before_fetching(ctx, registry, ledger, calls, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda p: (100 * 2**30, 99 * 2**30, 1 * 2**30))
    report = acquire(FakeAdapter(), ctx, registry, ledger)
    assert report.stopped == "disk" and calls.count == 0 and report.fetched == 0


class _CutStream(httpx.SyncByteStream):
    def __iter__(self):
        yield b"%PDF-"
        raise httpx.ReadError("connection reset")


def test_partial_download_is_never_registered(ctx, registry, ledger, handler_box):
    handler_box["handler"] = lambda r: httpx.Response(200, stream=_CutStream())
    report = acquire(FakeAdapter(n=1), ctx, registry, ledger)
    assert report.failed == 1 and list(registry.iter()) == []
    assert list((ctx.raw.root / ".partial").glob("*.part"))
    assert not (ctx.raw.root / "t0").exists()


def _metric(tier, stage, status):
    return METRICS.get_sample_value("bl_ingest_documents_total", {"tier": tier, "stage": stage, "status": status}) or 0


def test_acquire_counts_documents_in_prometheus(ctx, registry, ledger):
    before = _metric("t0", "fetch", "ok")
    acquire(FakeAdapter(), ctx, registry, ledger)
    assert _metric("t0", "fetch", "ok") - before == 3


class _OfflineAdapter(FakeAdapter):
    """Fetches without HTTP, so the CLI test needs no transport."""

    def __init__(self, fail: bool = False, manual: bool = False) -> None:
        super().__init__(n=0 if manual else 2,
                         unavailable=Unavailable("off:m", "t0", "manual", manual=True) if manual else None)
        self.fail = fail

    def fetch(self, ctx, item):
        if self.fail and item.key.endswith("1"):
            raise FetchError("HTTP 503", url=item.url, status=503)
        return ctx.raw.put_bytes("t0", item.raw_relative, b"%PDF-" + item.key.encode())


@pytest.mark.parametrize("adapter,code", [(_OfflineAdapter(), 0), (_OfflineAdapter(fail=True), 1),
                                          (_OfflineAdapter(manual=True), 2)])
def test_cli_exit_codes(monkeypatch, settings, capsys, adapter, code):
    monkeypatch.setattr(acquire_module, "get_settings", lambda: settings)
    monkeypatch.setitem(acquire_module.ADAPTERS, "offline", lambda s: adapter)
    assert acquire_module.main(["--source", "offline"]) == code
    out = capsys.readouterr().out.splitlines()
    assert json.loads(out[0])["source"] == "fake"


def test_cli_rejects_unknown_source(monkeypatch, settings):
    monkeypatch.setattr(acquire_module, "get_settings", lambda: settings)
    with pytest.raises(SystemExit):
        acquire_module.main(["--source", "nope"])


def test_bad_record_metadata_is_a_failed_item(ctx, registry, ledger):
    class BadRecords(FakeAdapter):
        def records(self, item, raw, retrieved_at):
            return [make_record(item.key, source_url="http://insecure")]

    report = acquire(BadRecords(n=1), ctx, registry, ledger)
    assert report.failed == 1 and ledger.failures("fetch")[0][1].startswith("ValidationError")
