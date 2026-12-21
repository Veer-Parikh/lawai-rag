import hashlib

import pytest

from bharat_law.sources.raw import InsufficientDiskSpace, RawStore, ensure_free_space


def test_adopt_moves_file_in_and_hashes_it(tmp_path):
    store = RawStore(tmp_path / "raw")
    src = store.partial_path("k")
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"%PDF-data")
    raw = store.adopt("t0", "a/b.pdf", src)
    assert raw.relative == "t0/a/b.pdf"
    assert raw.sha256 == hashlib.sha256(b"%PDF-data").hexdigest() and raw.size == 9
    assert raw.path.read_bytes() == b"%PDF-data" and not src.exists()
    assert store.resolve(raw.relative) == raw.path


def test_same_content_twice_is_one_file(tmp_path):
    store = RawStore(tmp_path / "raw")
    first = store.put_bytes("t0", "a/b.pdf", b"%PDF-one")
    second = store.put_bytes("t0", "a/b.pdf", b"%PDF-one")
    assert second == first
    assert not [p for p in (tmp_path / "raw" / "t0" / "a").iterdir() if "@" in p.name]


def test_different_content_never_overwrites(tmp_path):
    store = RawStore(tmp_path / "raw")
    first = store.put_bytes("t0", "a/b.pdf", b"%PDF-one")
    second = store.put_bytes("t0", "a/b.pdf", b"%PDF-two")
    assert first.path.read_bytes() == b"%PDF-one"
    assert second.relative == f"t0/a/b@{hashlib.sha256(b'%PDF-two').hexdigest()[:12]}.pdf"
    assert second.path.read_bytes() == b"%PDF-two"


@pytest.mark.parametrize("relative", ["../x.pdf", "/abs.pdf", "a/../../x.pdf", "C:/x.pdf", "a\\..\\..\\x.pdf"])
def test_relative_paths_must_stay_inside_the_store(tmp_path, relative):
    with pytest.raises(ValueError):
        RawStore(tmp_path / "raw").put_bytes("t0", relative, b"x")


def test_free_space_floor_raises(tmp_path):
    def usage(p):
        return (100 * 2**30, 95 * 2**30, 5 * 2**30)

    with pytest.raises(InsufficientDiskSpace, match="5.0 GB free"):
        ensure_free_space(tmp_path, min_free_gb=10, disk_usage=usage)
    ensure_free_space(tmp_path, min_free_gb=4, disk_usage=usage)
    with pytest.raises(InsufficientDiskSpace):
        ensure_free_space(tmp_path, min_free_gb=4, needed_bytes=2 * 2**30, disk_usage=usage)
