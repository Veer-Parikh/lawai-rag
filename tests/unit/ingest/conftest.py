"""Shared fixtures for acquisition tests: a polite client on a mock transport with fake time."""
from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest

from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry
from bharat_law.ingest.ledger import StageLedger
from bharat_law.sources.base import AcquireContext, HttpAdapter, SourceItem, Unavailable
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.raw import RawStore
from bharat_law.sources.registry import SourceRegistry


class Calls:
    def __init__(self) -> None:
        self.count = 0


def make_record(doc_id: str, *, sha256: str = "a" * 64, raw_path: str = "t0/fake/x.pdf", **extra) -> DocumentRecord:
    fields = {
        "doc_id": doc_id, "tier": "t0", "authority": "india_code", "doc_type": "act", "domain": "criminal", "title": f"Doc {doc_id}",
        "source_url": "https://indiacode.gov.in/f/x.pdf", "publisher": "Legislative Department", "licence": "GoI terms",
        "retrieved_at": datetime(2026, 12, 21, tzinfo=UTC), "sha256": sha256, "raw_path": raw_path,
    }
    fields.update(extra)
    return DocumentRecord(**fields)


class FakeAdapter(HttpAdapter):
    name = "fake"
    tier = "t0"

    def __init__(self, n: int = 3, unavailable: Unavailable | None = None) -> None:
        self.n = n
        self.unavailable = unavailable

    def discover(self, ctx):
        for n in range(self.n):
            yield SourceItem(key=f"fake:{n}", url=f"https://indiacode.gov.in/f/{n}.pdf", tier="t0",
                             raw_relative=f"fake/{n}.pdf", kind="pdf")
        if self.unavailable is not None:
            yield self.unavailable

    def records(self, item, raw, retrieved_at):
        return [make_record(item.key, sha256=raw.sha256, raw_path=raw.relative, retrieved_at=retrieved_at,
                            source_url=item.url)]


@pytest.fixture
def handler_box():
    """Tests may replace box["handler"] to change what the fake server answers."""
    def default(request):
        n = request.url.path.rsplit("/", 1)[-1].split(".")[0]
        return httpx.Response(200, content=f"%PDF-1.7 {n}".encode())
    return {"handler": default}


@pytest.fixture
def calls():
    return Calls()


@pytest.fixture
def ctx(settings, handler_box, calls):
    def transport(request):
        calls.count += 1
        return handler_box["handler"](request)

    client = PoliteClient(settings.sources, SourceRegistry(), transport=httpx.MockTransport(transport),
                          sleep=lambda s: None)
    yield AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))
    client.close()


@pytest.fixture
def registry(settings):
    return DocumentRegistry(settings.paths.state_dir / "documents.sqlite3")


@pytest.fixture
def ledger(settings):
    return StageLedger(settings.paths.state_dir / "ingest_ledger.sqlite3")


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """tmp_path may sit on a nearly full C: drive; the floor is tested explicitly where it matters."""
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda p: (500 * 2**30, 100 * 2**30, 400 * 2**30))
