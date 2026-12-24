"""Regenerating the seed (R11) must correct the stored crosswalk, not pile new rows next to stale ones."""
import json
import os

import pytest

from bharat_law.legal.crosswalk import CrosswalkStore


def _row(to_section, *, from_section="120A", to_heading="Criminal conspiracy", note=""):
    return {"from_code": "IPC", "from_section": from_section, "from_heading": "Definition of criminal conspiracy",
            "to_code": "BNS", "to_section": to_section, "to_heading": to_heading,
            "relation": "equivalent", "note": note}


MURDER = {"from_code": "IPC", "from_section": "302", "from_heading": "Punishment for murder",
          "to_code": "BNS", "to_section": "103(1)", "to_heading": "Punishment for murder",
          "relation": "equivalent", "note": ""}


def _seed(tmp_path, name, rows):
    path = tmp_path / name
    path.write_text(json.dumps({"rows": rows}, ensure_ascii=False), encoding="utf-8")
    return path


def test_regenerated_seed_replaces_stale_unverified_rows(tmp_path):
    db = tmp_path / "crosswalk.sqlite3"
    CrosswalkStore(db, seed_path=_seed(tmp_path, "v1.json", [_row("61(2)"), MURDER]))

    store = CrosswalkStore(db, seed_path=_seed(tmp_path, "v2.json", [_row("61(1)"), MURDER]))

    ids = {row.id for row in store.all()}
    assert ids == {"ipc-120a-to-bns-61-1", "ipc-302-to-bns-103-1"}


def test_changed_unverified_row_takes_the_new_content(tmp_path):
    db = tmp_path / "crosswalk.sqlite3"
    CrosswalkStore(db, seed_path=_seed(tmp_path, "v1.json", [_row("61(2)", to_heading="Conspiracy")]))

    store = CrosswalkStore(db, seed_path=_seed(tmp_path, "v2.json", [_row("61(2)", to_heading="Criminal conspiracy")]))

    assert store.get("ipc-120a-to-bns-61-2").to_heading == "Criminal conspiracy"


def test_changed_verified_row_is_updated_and_needs_reverification(tmp_path):
    db = tmp_path / "crosswalk.sqlite3"
    first = CrosswalkStore(db, seed_path=_seed(tmp_path, "v1.json", [_row("61(2)", to_heading="Conspiracy")]))
    first.set_verified("ipc-120a-to-bns-61-2", verified=True, by="admin", note="checked against MHA table")

    store = CrosswalkStore(db, seed_path=_seed(tmp_path, "v2.json", [_row("61(2)", to_heading="Criminal conspiracy")]))

    row = store.get("ipc-120a-to-bns-61-2")
    assert row.to_heading == "Criminal conspiracy"
    assert row.verified is False and row.verified_by is None
    assert row.note == "checked against MHA table"  # the admin's note is kept


def test_unchanged_verified_row_keeps_its_verification(tmp_path):
    db = tmp_path / "crosswalk.sqlite3"
    first = CrosswalkStore(db, seed_path=_seed(tmp_path, "v1.json", [MURDER, _row("61(2)")]))
    first.set_verified("ipc-302-to-bns-103-1", verified=True, by="admin", note="ok")

    store = CrosswalkStore(db, seed_path=_seed(tmp_path, "v2.json", [MURDER, _row("61(1)")]))

    assert store.get("ipc-302-to-bns-103-1").verified is True


def test_verified_row_dropped_from_the_seed_is_kept(tmp_path):
    db = tmp_path / "crosswalk.sqlite3"
    first = CrosswalkStore(db, seed_path=_seed(tmp_path, "v1.json", [_row("61(2)"), MURDER]))
    first.set_verified("ipc-120a-to-bns-61-2", verified=True, by="admin")

    store = CrosswalkStore(db, seed_path=_seed(tmp_path, "v2.json", [MURDER]))

    assert store.get("ipc-120a-to-bns-61-2").verified is True


@pytest.mark.parametrize("where", ["file", ":memory:"])
def test_the_state_changes_with_the_rows(tmp_path, where):
    store = CrosswalkStore(tmp_path / "crosswalk.sqlite3" if where == "file" else where, seed_path=_seed(tmp_path, "v1.json", [MURDER]))
    before = store.state()
    store.all()
    assert store.state() == before
    store.set_verified("ipc-302-to-bns-103-1", verified=True, by="admin")
    assert store.state() != before


def test_two_changes_at_the_same_moment_give_two_states(tmp_path):
    """The clock of the file system stands still for up to 16 ms on Windows."""
    db = tmp_path / "crosswalk.sqlite3"
    store = CrosswalkStore(db, seed_path=_seed(tmp_path, "v1.json", [MURDER]))
    seen = set()
    for verified in (True, False, True):
        store.set_verified("ipc-302-to-bns-103-1", verified=verified, by="admin")
        os.utime(db, ns=(0, 0))
        seen.add(store.state())
    assert len(seen) == 3


def test_same_seed_again_changes_nothing(tmp_path):
    db = tmp_path / "crosswalk.sqlite3"
    seed = _seed(tmp_path, "v1.json", [_row("61(2)"), MURDER])
    CrosswalkStore(db, seed_path=seed)

    assert CrosswalkStore(db, seed_path=seed).seed(seed) == 0
