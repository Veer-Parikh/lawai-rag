import json

import httpx
import pytest

from bharat_law.core.config import SourcesSettings
from bharat_law.sources.http import FetchError, PoliteClient, UnexpectedContent
from bharat_law.sources.registry import DisallowedSource, SourceRegistry


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.sleeps: list[float] = []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.sleeps.append(s)
        self.now += s


def make(handler, tmp_path=None, **kw):
    t = FakeTime()
    calls = []

    def counted(request):
        calls.append(request)
        return handler(request)

    client = PoliteClient(SourcesSettings(**kw), SourceRegistry(), transport=httpx.MockTransport(counted),
                          sleep=t.sleep, clock=t.clock, json_cache_dir=tmp_path)
    return client, t, calls


def test_sends_configured_user_agent():
    settings = SourcesSettings()

    def handler(request):
        assert request.headers["user-agent"] == settings.user_agent
        return httpx.Response(200, text="ok")

    client, _, calls = make(handler)
    assert client.get("https://egazette.gov.in/x").status_code == 200 and len(calls) == 1


def test_spaces_requests_to_the_same_host():
    client, t, _ = make(lambda r: httpx.Response(200))
    client.get("https://egazette.gov.in/a")
    client.get("https://egazette.gov.in/b")
    assert t.sleeps == [1.0]
    client.get("https://sansad.in/c")
    assert t.sleeps == [1.0]


def test_retries_429_honouring_retry_after():
    answers = iter([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, text="ok")])
    client, t, calls = make(lambda r: next(answers))
    assert client.get("https://egazette.gov.in/a").status_code == 200
    assert 7 in t.sleeps and len(calls) == 2


def test_gives_up_after_max_retries():
    client, t, calls = make(lambda r: httpx.Response(503))
    with pytest.raises(FetchError) as info:
        client.get("https://egazette.gov.in/a")
    assert info.value.status == 503 and len(calls) == 4
    assert [s for s in t.sleeps if s > 1.0] == [2, 4, 8]


def test_transport_errors_are_retried():
    state = {"n": 0}

    def handler(request):
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200)

    client, _, calls = make(handler)
    assert client.get("https://egazette.gov.in/a").status_code == 200 and len(calls) == 2


def test_404_is_not_retried():
    client, _, calls = make(lambda r: httpx.Response(404))
    with pytest.raises(FetchError) as info:
        client.get("https://egazette.gov.in/a")
    assert info.value.status == 404 and info.value.url == "https://egazette.gov.in/a" and len(calls) == 1


def test_html_error_page_served_as_pdf_is_rejected(tmp_path):
    body = b"<html><body>Service Unavailable</body></html>"
    client, _, _ = make(lambda r: httpx.Response(200, content=body))
    dest = tmp_path / "x.pdf"
    with pytest.raises(UnexpectedContent):
        client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf")
    assert not dest.exists() and not dest.with_suffix(dest.suffix + ".part").exists()


def test_download_checks_tar_and_parquet_magic(tmp_path):
    tar_body = b"\0" * 257 + b"ustar" + b"\0" * 250
    client, _, _ = make(lambda r: httpx.Response(200, content=tar_body))
    assert client.download("https://egazette.gov.in/x.tar", tmp_path / "x.tar", kind="tar") == len(tar_body)
    client, _, _ = make(lambda r: httpx.Response(200, content=b"PAR1....PAR1"))
    assert client.download("https://egazette.gov.in/m.parquet", tmp_path / "m.parquet", kind="parquet") == 12
    client, _, _ = make(lambda r: httpx.Response(200, content=b"not a tar"))
    with pytest.raises(UnexpectedContent):
        client.download("https://egazette.gov.in/y.tar", tmp_path / "y.tar", kind="tar")


def _part_with(dest, data, etag='"v1"'):
    dest.with_suffix(dest.suffix + ".part").write_bytes(data)
    if etag:
        dest.with_suffix(dest.suffix + ".part.etag").write_text(etag, encoding="utf-8")


def test_range_resume_appends_to_part_file(tmp_path):
    dest = tmp_path / "x.pdf"
    _part_with(dest, b"%PDF-")

    def handler(request):
        assert request.headers["range"] == "bytes=5-" and request.headers["if-range"] == '"v1"'
        return httpx.Response(206, content=b"1.7 rest", headers={"content-range": "bytes 5-12/13"})

    client, _, _ = make(handler)
    assert client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf") == 13
    assert dest.read_bytes() == b"%PDF-1.7 rest"
    assert not dest.with_suffix(".pdf.part.etag").exists()


def test_a_part_without_a_validator_is_downloaded_again_from_zero(tmp_path):
    dest = tmp_path / "x.pdf"
    _part_with(dest, b"%PDF-", etag=None)

    def handler(request):
        assert "range" not in request.headers
        return httpx.Response(200, content=b"%PDF-1.7 full")

    client, _, _ = make(handler)
    client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf")
    assert dest.read_bytes() == b"%PDF-1.7 full"


def test_a_206_at_the_wrong_offset_restarts_instead_of_splicing(tmp_path):
    dest = tmp_path / "x.pdf"
    _part_with(dest, b"%PDF-")
    answers = iter([httpx.Response(206, content=b"%PDF-1.7 rest", headers={"content-range": "bytes 0-12/13"}),
                    httpx.Response(200, content=b"%PDF-1.7 rest")])
    client, _, calls = make(lambda r: next(answers))
    assert client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf") == 13
    assert dest.read_bytes() == b"%PDF-1.7 rest" and "range" not in calls[1].headers


def test_416_on_a_complete_part_file_finishes_it(tmp_path):
    dest = tmp_path / "x.pdf"
    _part_with(dest, b"%PDF-1.7 rest")
    client, _, _ = make(lambda r: httpx.Response(416, headers={"content-range": "bytes */13"}))
    assert client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf") == 13


def test_416_on_a_part_of_the_wrong_size_restarts(tmp_path):
    dest = tmp_path / "x.pdf"
    _part_with(dest, b"%PDF-")
    answers = iter([httpx.Response(416, headers={"content-range": "bytes */13"}),
                    httpx.Response(200, content=b"%PDF-1.7 rest")])
    client, _, _ = make(lambda r: next(answers))
    assert client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf") == 13


def test_a_body_shorter_than_its_content_length_is_an_error_and_resumable(tmp_path):
    dest = tmp_path / "x.pdf"
    short = httpx.Response(200, content=b"%PDF-1.7", headers={"etag": '"v2"'})
    short.headers["content-length"] = "13"
    client, _, _ = make(lambda r: short)
    with pytest.raises(FetchError, match="incomplete"):
        client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf")
    assert not dest.exists() and dest.with_suffix(".pdf.part").read_bytes() == b"%PDF-1.7"
    assert dest.with_suffix(".pdf.part.etag").read_text(encoding="utf-8") == '"v2"'


def test_server_ignoring_range_restarts_the_file(tmp_path):
    dest = tmp_path / "x.pdf"
    dest.with_suffix(".pdf.part").write_bytes(b"%PDF-")
    client, _, _ = make(lambda r: httpx.Response(200, content=b"%PDF-1.7 full"))
    client.download("https://egazette.gov.in/x.pdf", dest, kind="pdf")
    assert dest.read_bytes() == b"%PDF-1.7 full"


def test_get_json_uses_the_disk_cache_within_ttl(tmp_path):
    client, _, calls = make(lambda r: httpx.Response(200, json={"a": 1}), tmp_path / "cache")
    assert client.get_json("https://egazette.gov.in/api") == {"a": 1}
    assert client.get_json("https://egazette.gov.in/api") == {"a": 1}
    assert len(calls) == 1
    cached = next((tmp_path / "cache").iterdir())
    data = json.loads(cached.read_text(encoding="utf-8"))
    data["stored_at"] -= 25 * 3600  # older than the 24 h TTL
    cached.write_text(json.dumps(data), encoding="utf-8")
    client.get_json("https://egazette.gov.in/api")
    assert len(calls) == 2


def test_disallowed_url_makes_no_request():
    client, _, calls = make(lambda r: httpx.Response(200))
    with pytest.raises(DisallowedSource):
        client.get("https://example.com/x")
    assert calls == []


def test_redirect_to_unlisted_host_is_refused():
    def handler(request):
        if request.url.host == "egazette.gov.in":
            return httpx.Response(302, headers={"Location": "https://example.com/x"})
        return httpx.Response(200)

    client, _, calls = make(handler)
    with pytest.raises(DisallowedSource):
        client.get("https://egazette.gov.in/a")
    assert [c.url.host for c in calls] == ["egazette.gov.in"]
