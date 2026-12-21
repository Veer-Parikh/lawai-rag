import io
from datetime import UTC, date, datetime

import httpx
import pyarrow as pa
import pyarrow.parquet as pq

from bharat_law.core.config import Settings
from bharat_law.sources.aws_open_data import HC_METADATA_COLUMNS, list_objects, list_prefixes
from bharat_law.sources.base import AcquireContext
from bharat_law.sources.hc_aws import BUCKET, HCAdapter
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.raw import RawStore
from bharat_law.sources.registry import SourceRegistry
from tests.unit.sources.test_sc_aws import _tar

NS = 'xmlns="http://s3.amazonaws.com/doc/2006-03-01/"'


def _listing(keys=(), prefixes=(), token=None):
    contents = "".join(f"<Contents><Key>{k}</Key><Size>{s}</Size></Contents>" for k, s in keys)
    common = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    more = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>" if token else \
        "<IsTruncated>false</IsTruncated>"
    return f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult {NS}>{more}{contents}{common}</ListBucketResult>'


def _client(handler, settings=None):
    settings = settings or Settings(_env_file=None)
    return PoliteClient(settings.sources, SourceRegistry(), transport=httpx.MockTransport(handler), sleep=lambda s: None)


def test_list_objects_follows_continuation_tokens():
    def handler(request):
        if request.url.params.get("continuation-token") == "tok":
            return httpx.Response(200, text=_listing([("p/b.tar", "20")]))
        return httpx.Response(200, text=_listing([("p/a.tar", "10")], token="tok"))

    assert list_objects(_client(handler), BUCKET, "p/") == [("p/a.tar", 10), ("p/b.tar", 20)]


def test_list_prefixes_reads_common_prefixes():
    handler = lambda r: httpx.Response(200, text=_listing(prefixes=["d/court=27_1/bench=a/", "d/court=27_1/bench=b/"]))
    assert list_prefixes(_client(handler), BUCKET, "d/court=27_1/") == ["d/court=27_1/bench=a/", "d/court=27_1/bench=b/"]


def test_hc_discovers_nothing_without_configured_courts(tmp_path):
    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "d", "state_dir": tmp_path / "s"})
    calls = []
    client = _client(lambda r: calls.append(r) or httpx.Response(500), settings)
    ctx = AcquireContext(settings=settings, client=client, raw=RawStore(settings.paths.raw_dir))
    assert list(HCAdapter(settings).discover(ctx)) == [] and calls == []


def _hc_row(pdf, cnr, decided, order):
    return {"title": f"WP/{order} of A VS B", "judge": "J", "pdf_link": pdf, "cnr": cnr, "decision_date": decided,
            "disposal_nature": "Disposed", "court": "Bombay High Court", "case_type": "WP", "case_no": "1",
            "bench_name": "Single", "petitioner": "A", "respondent": "B", "pet_advocate": "Adv. P 98765 43210",
            "res_advocate": "Adv. R", "raw_html": "x@example.com", "fir_no": "12", "police_station_code": "77",
            "order_number": order, "order_type": "Final"}


def test_hc_discovery_and_records_deduplicate_on_cnr_date_order(tmp_path):
    prefix = "data/tar/year=2023/court=27_1/"
    tar = _tar({"o1.pdf": b"%PDF-1.7 a", "o1_copy.pdf": b"%PDF-1.7 a2", "o2.pdf": b"%PDF-1.7 b"})
    rows = [_hc_row("o1.pdf", "HCBM1", datetime(2023, 12, 18), "1"),
            _hc_row("o1_copy.pdf", "HCBM1", datetime(2023, 12, 18), "1"),
            _hc_row("o2.pdf", "HCBM1", datetime(2023, 12, 19), "2")]
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows), buffer)

    def handler(request):
        path, prefix_param = request.url.path, request.url.params.get("prefix")
        if path == "/" and prefix_param == prefix:
            return httpx.Response(200, text=_listing(prefixes=[prefix + "bench=newas/", prefix + "bench=testcase/"]))
        if path == "/" and prefix_param == prefix + "bench=newas/":
            return httpx.Response(200, text=_listing([(prefix + "bench=newas/data.index.json", "5"),
                                                      (prefix + "bench=newas/data.tar", str(len(tar)))]))
        if path == "/" + prefix + "bench=newas/data.tar":
            return httpx.Response(200, content=tar)
        if path == "/metadata/parquet/year=2023/court=27_1/bench=newas/metadata.parquet":
            return httpx.Response(200, content=buffer.getvalue())
        return httpx.Response(404)

    settings = Settings(_env_file=None, paths={"data_dir": tmp_path / "d", "state_dir": tmp_path / "s"},
                        sources={"t4_courts": ["27_1"], "t4_years": [2023]})
    ctx = AcquireContext(settings=settings, client=_client(handler, settings), raw=RawStore(settings.paths.raw_dir))
    adapter = HCAdapter(settings)
    (item,) = adapter.discover(ctx)
    assert item.key == "hc:27_1:newas:2023:data.tar" and item.tier == "t4" and item.size_hint == len(tar)
    records = adapter.records(item, adapter.fetch(ctx, item), datetime(2026, 12, 21, tzinfo=UTC))
    assert [r.doc_id for r in records] == ["hc:27_1:o1", "hc:27_1:o2"]
    assert records[0].decision_date == date(2023, 12, 18) and records[0].court == "Bombay High Court"
    dumped = "".join(r.model_dump_json() for r in records)
    assert "98765" not in dumped and "example.com" not in dumped and "Adv." not in dumped
    assert "pet_advocate" not in HC_METADATA_COLUMNS and "fir_no" not in HC_METADATA_COLUMNS
