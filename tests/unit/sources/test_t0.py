from datetime import UTC, datetime

import pytest

from bharat_law.core.config import Settings
from bharat_law.sources.base import AcquireContext, SourceItem, Unavailable
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.raw import RawStore
from bharat_law.sources.registry import SourceRegistry
from bharat_law.sources.t0 import T0Adapter


@pytest.fixture
def ctx(tmp_path):
    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "data", "state_dir": tmp_path / "state"})
    return AcquireContext(settings=settings, client=PoliteClient(settings.sources, SourceRegistry()),
                          raw=RawStore(settings.paths.raw_dir))


def test_everything_is_a_manual_download_until_imported(ctx):
    entries = list(T0Adapter().discover(ctx))
    assert entries and all(isinstance(e, Unavailable) and e.manual for e in entries)
    keys = {e.key for e in entries}
    assert {"indiacode:BNS", "indiacode:IPC"} <= keys and any(k.startswith("gazette:") for k in keys)


def test_t0_act_records_are_india_code_criminal_acts(ctx):
    manual = ctx.raw.root / "t0" / "manual" / "IPC.pdf"
    manual.parent.mkdir(parents=True)
    manual.write_bytes(b"%PDF-1.7 ipc")
    adapter = T0Adapter()
    item = next(e for e in adapter.discover(ctx) if isinstance(e, SourceItem))
    (record,) = adapter.records(item, adapter.fetch(ctx, item), datetime(2026, 12, 21, 9, tzinfo=UTC))
    assert record.doc_id == "indiacode:IPC" and record.authority == "india_code" and record.domain == "criminal"
    assert record.doc_type == "act"
    assert record.consolidated_as_of is None  # unknown until the owner records it; never the run date (R2)
    assert "IndiaCode Portal" in record.extra["attribution"] and record.extra["item_uuid"]
    assert "personal" in record.licence.lower()


def test_gazette_records_have_gazette_authority(ctx):
    adapter = T0Adapter()
    slug = next(e.key for e in adapter.discover(ctx) if e.key.startswith("gazette:so-")).split(":", 1)[1]
    manual = ctx.raw.root / "t0" / "manual" / f"{slug}.pdf"
    manual.parent.mkdir(parents=True)
    manual.write_bytes(b"%PDF-1.7 gazette")
    item = next(e for e in adapter.discover(ctx) if isinstance(e, SourceItem))
    (record,) = adapter.records(item, adapter.fetch(ctx, item), datetime(2026, 12, 21, tzinfo=UTC))
    assert record.authority == "gazette" and record.doc_type == "notification" and record.tier == "t0"
    assert record.consolidated_as_of is None
