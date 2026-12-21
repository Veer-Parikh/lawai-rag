"""The immutable raw store: downloads are kept byte for byte and never overwritten."""
from __future__ import annotations

import hashlib
import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

Tier = Literal["t0", "t1", "t2", "t3", "t4"]
_TIERS = ("t0", "t1", "t2", "t3", "t4")
_CHUNK = 1 << 20


class InsufficientDiskSpace(RuntimeError):
    """The data disk is below the configured floor; the run stops rather than fill it."""


@dataclass(frozen=True)
class RawFile:
    relative: str  # POSIX, starts with the tier, e.g. "t0/india_code/BNS/a2023-45.pdf"
    path: Path
    sha256: str
    size: int


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_CHUNK):
            digest.update(block)
    return digest.hexdigest()


def ensure_free_space(
    path: Path,
    *,
    min_free_gb: float,
    needed_bytes: int = 0,
    disk_usage: Callable[[Path], Any] | None = None,
) -> None:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    free = (disk_usage or shutil.disk_usage)(probe)[2]
    if free - needed_bytes < min_free_gb * 2**30:
        raise InsufficientDiskSpace(
            f"{free / 2**30:.1f} GB free on the data disk; the floor is {min_free_gb} GB"
            + (f" plus {needed_bytes / 2**30:.1f} GB for this download" if needed_bytes else "")
        )


class RawStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def partial_path(self, key: str) -> Path:
        """Where an unfinished download of ``key`` lives; never registered."""
        return self.root / ".partial" / hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]

    def _checked(self, tier: Tier, relative: str) -> PurePosixPath:
        if tier not in _TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        cleaned = relative.replace("\\", "/")
        rel = PurePosixPath(cleaned)
        if rel.is_absolute() or ":" in cleaned or not rel.parts or any(p in ("..", ".", "") for p in rel.parts):
            raise ValueError(f"raw path must stay inside the store: {relative!r}")
        return PurePosixPath(tier) / rel

    def resolve(self, relative: str) -> Path:
        rel = PurePosixPath(relative.replace("\\", "/"))
        if rel.is_absolute() or ".." in rel.parts or ":" in relative:
            raise ValueError(f"raw path must stay inside the store: {relative!r}")
        return self.root.joinpath(*rel.parts)

    def _place(self, target: PurePosixPath, sha: str) -> tuple[PurePosixPath, bool]:
        """Where content with this hash belongs, and whether that file already holds it."""
        existing = self.root.joinpath(*target.parts)
        if not existing.exists() or file_sha256(existing) == sha:
            return target, existing.exists()
        versioned = target.with_name(f"{target.stem}@{sha[:12]}{target.suffix}")
        return versioned, self.root.joinpath(*versioned.parts).exists()

    def adopt(self, tier: Tier, relative: str, source: Path) -> RawFile:
        """Move a finished download into the store (hashing it first). Existing files are never replaced."""
        target = self._checked(tier, relative)
        sha = file_sha256(source)
        size = source.stat().st_size
        placed, already_there = self._place(target, sha)
        dest = self.root.joinpath(*placed.parts)
        if already_there:
            source.unlink()
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, dest)
        return RawFile(placed.as_posix(), dest, sha, size)

    def existing(self, relative: str) -> RawFile:
        """A file already inside the store (e.g. a manual download imported from the inbox)."""
        path = self.resolve(relative)
        return RawFile(relative.replace("\\", "/"), path, file_sha256(path), path.stat().st_size)

    def put_bytes(self, tier: Tier, relative: str, data: bytes) -> RawFile:
        key = f"{tier}/{relative}:{hashlib.sha256(data).hexdigest()}"
        partial = self.partial_path(key)
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(data)
        return self.adopt(tier, relative, partial)
