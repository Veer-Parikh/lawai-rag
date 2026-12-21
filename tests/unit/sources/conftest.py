import shutil

import pytest


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch):
    """tmp_path may sit on a nearly full C: drive; the disk floor is tested explicitly in test_raw."""
    monkeypatch.setattr(shutil, "disk_usage", lambda p: (500 * 2**30, 100 * 2**30, 400 * 2**30))
