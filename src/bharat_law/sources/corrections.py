"""What the published copy of a judgment gets wrong, corrected by hand: pages of another case in its PDF, a wrong page or volume in
its citation, a second copy of the same judgment. A case must never be cited under the name or the page of another one (rule R4).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from bharat_law.sources.manifests import MANIFEST_DIR

CORRECTIONS_FILE = MANIFEST_DIR / "sc_corrections.yaml"
_KEYS = {"doc_id", "sha256", "reason", "pages", "citation", "duplicate_of"}


@dataclass(frozen=True)
class Correction:
    sha256: str  # the first 12 digits for the file that was looked at; another file needs another look
    reason: str
    pages: tuple[int, int] | None = None  # first and last page of the PDF, counted from 1, that belong to the case
    citation: str | None = None  # as printed on the judgment
    duplicate_of: str | None = None  # the record with the right citation; this one gets no chunks


def _read(entry: dict[str, Any]) -> tuple[str, Correction]:
    doc_id, sha256, reason = entry.get("doc_id"), entry.get("sha256"), entry.get("reason")
    if set(entry) - _KEYS or not doc_id or not reason or len(entry) < 4:
        raise ValueError(f"a correction needs doc_id, sha256, reason and one of pages, citation, duplicate_of: {entry}")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{12}", sha256):
        raise ValueError(f"{doc_id}: sha256 must be the first 12 digits, in quotation marks: {sha256}")
    pages = entry.get("pages")
    if pages is not None and not (len(pages) == 2 and 1 <= pages[0] <= pages[1]):
        raise ValueError(f"{doc_id}: pages must be the first and the last page, counted from 1: {pages}")
    if entry.get("duplicate_of") == doc_id:
        raise ValueError(f"{doc_id} cannot be a copy of itself")
    return doc_id, Correction(sha256, reason, (pages[0], pages[1]) if pages else None, entry.get("citation"), entry.get("duplicate_of"))


def load_corrections(path: Path) -> dict[str, Correction]:
    import yaml

    entries = [_read(entry) for entry in yaml.safe_load(path.read_text(encoding="utf-8"))["corrections"]]
    corrections = dict(entries)
    if len(corrections) != len(entries):
        raise ValueError(f"{path.name} corrects a document twice")
    return corrections


@lru_cache(maxsize=1)
def _corrections() -> dict[str, Correction]:
    return load_corrections(CORRECTIONS_FILE)


def correction_for(doc_id: str) -> Correction | None:
    return _corrections().get(doc_id)
