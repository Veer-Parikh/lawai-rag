from bharat_law.ingest.ledger import StageLedger, stage_ledger


def test_done_needs_ok_status_and_matching_sha(tmp_path):
    led = StageLedger(tmp_path / "l.sqlite3")
    led.mark("indiacode:BNS", "normalize", "ok", sha256="a" * 64)
    assert led.done("indiacode:BNS", "normalize", "a" * 64)
    assert led.done("indiacode:BNS", "normalize")
    assert not led.done("indiacode:BNS", "normalize", "b" * 64)
    assert not led.done("indiacode:BNS", "fetch")
    assert led.status("indiacode:BNS", "normalize") == "ok" and led.status("x", "fetch") is None


def test_latest_mark_wins_and_failures_are_listed(tmp_path):
    led = StageLedger(tmp_path / "l.sqlite3")
    led.mark("sc:2023:english.tar", "fetch", "failed", detail="FetchError 503")
    assert led.failures("fetch") == [("sc:2023:english.tar", "FetchError 503")]
    led.mark("sc:2023:english.tar", "fetch", "ok", sha256="c" * 64)
    assert led.failures("fetch") == []


def test_stage_ledger_lives_in_state_dir(settings):
    assert stage_ledger(settings).path == settings.paths.state_dir / "ingest_ledger.sqlite3"


def test_done_keys_and_forget(ledger):
    ledger.mark("a@chunks_v1", "upsert", "ok", sha256="1")
    ledger.mark("a@chunks_v2", "upsert", "ok", sha256="2")
    ledger.mark("b@chunks_v1", "upsert", "failed")
    ledger.mark("a@chunks_v1", "embed", "ok", sha256="3")
    assert ledger.done_keys("upsert") == {"a@chunks_v1": "1", "a@chunks_v2": "2"}
    ledger.forget("upsert", "@chunks_v1")
    assert ledger.done_keys("upsert") == {"a@chunks_v2": "2"} and ledger.done_keys("embed") == {"a@chunks_v1": "3"}


def test_the_state_changes_with_chunks_and_points_and_nothing_else(ledger):
    states = [ledger.state()]
    for stage in ("chunk", "upsert"):
        ledger.mark("a", stage, "ok", sha256="1")
        states.append(ledger.state())
        ledger.mark("a", stage, "ok", sha256="1")  # done again: the text may be another
        states.append(ledger.state())
    assert len(set(states)) == len(states)
    ledger.forget("upsert", "a")
    assert ledger.state() == states[2]  # the same documents as before they were added: the same state
    for stage in ("fetch", "normalize", "embed"):  # these change nothing that a search reads
        ledger.mark("a", stage, "ok")
    assert ledger.state() == states[2]


def test_the_state_is_read_through_an_index(ledger):
    import sqlite3

    plan = sqlite3.connect(ledger.path).execute("EXPLAIN QUERY PLAN SELECT count(*), max(updated_at) FROM stage_ledger WHERE stage = 'chunk'").fetchall()
    assert "COVERING INDEX" in str(plan)  # it is asked for every question; a scan of all rows takes 240 ms
