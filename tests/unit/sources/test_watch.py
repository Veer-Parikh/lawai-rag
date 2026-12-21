"""Ported from legacy/tests/unit/test_change_watch.py, test_refresh.py and test_source_registry.py."""
from datetime import date

import httpx
import pytest

from bharat_law.core.config import Settings
from bharat_law.sources.http import PoliteClient
from bharat_law.sources.registry import SourceRegistry
from bharat_law.sources.watch import (
    WATCH_FILE,
    ChangeLog,
    WatchedSource,
    change_log,
    check_sources,
    fingerprint,
    watched_sources,
)

SOURCE = WatchedSource("bns-gazette", "BNS Gazette", "https://egazette.gov.in/bns", "gazette")


def test_fingerprint_ignores_markup_churn_but_not_text_changes():
    first = b"<html><script>var t=1;</script><body>Notification S.O. 850(E)</body></html>"
    churned = b"<html><script>var t=2;</script><body>  Notification   S.O. 850(E) </body></html>"
    amended = b"<html><body>Notification S.O. 851(E)</body></html>"
    assert fingerprint(first) == fingerprint(churned)
    assert fingerprint(first) != fingerprint(amended)


def test_fingerprint_drops_hidden_inputs_and_aspnet_session_ids():
    one = b'<html><input type="hidden" name="__VIEWSTATE" value="abc"><a href="/(S(ab12cd))/x">Act</a></html>'
    two = b'<html><input type="hidden" name="__VIEWSTATE" value="xyz"><a href="/(S(zz99yy))/x">Act</a></html>'
    assert fingerprint(one) == fingerprint(two)


def _client(handler):
    return PoliteClient(Settings(_env_file=None).sources, SourceRegistry(), transport=httpx.MockTransport(handler),
                        sleep=lambda s: None)


def test_check_sources_reports_new_unchanged_changed_and_failed(tmp_path):
    log = ChangeLog(tmp_path / "log.sqlite3")
    bodies = iter([b"version one", b"version one", b"version two"])
    ok = _client(lambda r: httpx.Response(200, content=next(bodies)))
    outcomes = [check_sources([SOURCE], client=ok, log=log) for _ in range(3)]
    failed = check_sources([SOURCE], client=_client(lambda r: httpx.Response(403)), log=log)

    assert [next(k for k, v in o.items() if v) for o in outcomes] == ["new", "unchanged", "changed"]
    assert failed["failed"] == 1
    assert [event.outcome for event in log.feed()] == ["changed", "new"]
    latest = log.latest_by_source()["bns-gazette"]
    assert latest["last_check"]["outcome"] == "failed" and "403" in latest["last_check"]["error"]
    assert latest["last_change"]["outcome"] == "changed"


def test_a_failed_check_does_not_reset_the_previous_hash(tmp_path):
    """Ported from test_refresh: the stored hash survives, so content seen before is not 'new' again."""
    log = ChangeLog(tmp_path / "log.sqlite3")
    check_sources([SOURCE], client=_client(lambda r: httpx.Response(200, content=b"same")), log=log)
    check_sources([SOURCE], client=_client(lambda r: httpx.Response(500)), log=log)
    assert log.latest_hash("bns-gazette") == fingerprint(b"same")
    again = check_sources([SOURCE], client=_client(lambda r: httpx.Response(200, content=b"same")), log=log)
    assert again["unchanged"] == 1


def test_progress_is_reported(tmp_path):
    seen = []
    check_sources([SOURCE], client=_client(lambda r: httpx.Response(200)), log=ChangeLog(tmp_path / "l.sqlite3"),
                  on_progress=lambda done, total, current: seen.append((done, total, current)))
    assert seen == [(0, 1, "BNS Gazette"), (1, 1, "")]


def _write(tmp_path, body):
    path = tmp_path / "watch.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_watched_sources_keeps_authoritative_fetchable_hosts_only(tmp_path):
    path = _write(tmp_path, """
- {source_id: a, title: Gazette, url: "https://egazette.gov.in/", authority: gazette}
- {source_id: b, title: LCI, url: "https://lawcommissionofindia.nic.in/x/", authority: explanatory}
- {source_id: c, title: Fake, url: "https://evil.example/", authority: gazette}
- {source_id: d, title: BNS, url: "https://indiacode.gov.in/items/x", authority: india_code}
""")
    watched, skipped = watched_sources(path, SourceRegistry())
    assert [s.source_id for s in watched] == ["a"]
    reasons = {row["source_id"]: row["reason"] for row in skipped}
    assert set(reasons) == {"b", "c", "d"}
    assert reasons["b"].startswith("Explanatory") and "by hand" in reasons["d"]


def test_year_placeholder_is_the_current_year(tmp_path):
    path = _write(tmp_path, '- {source_id: sc, title: "SC {year}", authority: judgment, url: '
                            '"https://indian-supreme-court-judgments.s3.amazonaws.com/data/tar/year={year}/i.json"}\n')
    (source,), _ = watched_sources(path, SourceRegistry(), today=date(2027, 1, 5))
    assert source.url.endswith("year=2027/i.json") and source.title == "SC 2027"


def test_shipped_watch_list_loads_and_never_polls_manual_hosts():
    watched, skipped = watched_sources(WATCH_FILE, SourceRegistry())
    assert watched and all("indiacode" not in s.url and "pib.gov.in" not in s.url for s in watched)
    assert any(row["authority"] == "india_code" for row in skipped)


def test_duplicate_source_ids_are_rejected(tmp_path):
    path = _write(tmp_path, "- {source_id: a, title: A, url: 'https://egazette.gov.in/', authority: gazette}\n" * 2)
    with pytest.raises(ValueError, match="duplicate"):
        watched_sources(path, SourceRegistry())


def test_change_log_lives_in_the_state_dir(tmp_path):
    settings = Settings(_env_file=None, paths={"state_dir": tmp_path / "state", "data_dir": tmp_path / "d"})
    assert change_log(settings).path == tmp_path / "state" / "change_log.sqlite3"


def test_periodic_watch_starts_a_check_every_interval(tmp_path):
    import asyncio

    from bharat_law.api.routers.changes import periodic_watch

    settings = Settings(_env_file=None, paths={"state_dir": tmp_path / "s", "data_dir": tmp_path / "d"},
                        sources={"watch_interval_hours": 2})
    slept, started = [], []

    async def fake_sleep(seconds):
        slept.append(seconds)
        if len(slept) == 3:
            raise asyncio.CancelledError

    def start(kind, work, *, requested_by):
        started.append((kind, requested_by))
        if len(started) == 2:
            raise RuntimeError("A source check job is already running")  # skipped, loop goes on

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(periodic_watch(settings, sleep=fake_sleep, start=start))
    assert slept == [7200, 7200, 7200] and started == [("source_check", "Scheduled check")] * 2
