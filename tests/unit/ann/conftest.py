"""A small legal library in real stores: two Acts, some judgments, and one document that is not in the index. And a Qdrant without a server."""
from __future__ import annotations

import csv
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from bharat_law.core.config import Settings
from bharat_law.ingest.documents import document_registry
from bharat_law.ingest.ledger import stage_ledger
from bharat_law.ingest.models import Chunk, Parent, stable_id
from bharat_law.ingest.parent_store import parent_store
from bharat_law.ingest.vector_store import vector_store
from tests.unit.ingest.conftest import make_record

ACT = {"tier": "t0", "authority": "india_code", "doc_type": "act", "domain": "criminal"}
JUDGMENT = {"tier": "t3", "authority": "judgment", "doc_type": "judgment", "domain": "other", "court": "Supreme Court of India"}


def passage(n: int, court: str = "Court") -> str:
    """A long sentence that is different in every passage, and a short one."""
    return f"In paragraph {n} the {court} held that the appellant struck the deceased with an axe and ran away. Appeal dismissed."


def vector_of(text: str) -> np.ndarray:
    """Always the same vector for the same text. The first number is large, so that all texts are a little similar, as real ones are."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")
    v = np.random.default_rng(seed).normal(size=384).astype(np.float32)
    v[0] += 10
    return v / np.linalg.norm(v)


@dataclass
class Library:
    settings: Settings

    def __post_init__(self) -> None:
        self.registry, self.ledger = document_registry(self.settings), stage_ledger(self.settings)
        self.store, self.vectors = parent_store(self.settings), vector_store(self.settings)

    def add(self, doc_id: str, texts: list[str], payload: dict, *, indexed: bool = True, embedded: bool = True, **record) -> list[Chunk]:
        self.registry.upsert(make_record(doc_id, tier=payload["tier"], authority=payload["authority"], doc_type=payload["doc_type"], **record))
        parent = Parent(stable_id(doc_id, "p"), doc_id, f"{doc_id}:p1", doc_id, " ".join(texts), 100)
        chunks = [Chunk(stable_id(doc_id, n), parent.parent_id, doc_id, f"{doc_id}:p{n}", "body", n, "Header", text, 50, "test", "v1", payload)
                  for n, text in enumerate(texts)]
        self.store.replace_document(doc_id, [parent], chunks)
        if embedded:
            self.vectors.put([c.text_hash for c in chunks], np.stack([vector_of(c.embed_text) for c in chunks]))
        if indexed:
            self.ledger.mark(f"{doc_id}@chunks_v1", "upsert", "ok", sha256="a" * 64)
        return chunks

    def fill(self) -> None:
        """142 points in the index: 12 of the BNS, 10 of the IPC, 120 of judgments; every third judgment cites IPC 302."""
        self.add("sc:old", [passage(n) for n in range(60)], {**JUDGMENT, "year": 1962}, decision_date="1962-05-04")
        self.add("sc:criminal", [passage(n, "Bench") for n in range(60)], {**JUDGMENT, "year": 2023, "cited_sections": ["act:IPC:s302", "act:IPC:s34"]},
                 decision_date="2023-02-01", cited_sections=["act:IPC:s302"])
        self.add("indiacode:IPC", [f"Whoever does the forbidden act number {n} shall be punished." for n in range(10)],
                 {**ACT, "act_code": "IPC", "effective_from": "1862-01-01", "effective_to": "2024-07-01"})
        self.add("gazette:BNS", [f"Whoever does the forbidden act number {n} shall be punished under the Sanhita." for n in range(12)],
                 {**ACT, "act_code": "BNS", "effective_from": "2024-07-01"})
        self.add("sc:waiting", [passage(n, "Full Bench") for n in range(7)], {**JUDGMENT, "year": 2024}, indexed=False)

    def cite_302_everywhere(self) -> None:
        """What `normalize --refresh-citations` does: the payload changes, the ids, texts and vectors do not."""
        self.add("sc:old", [passage(n) for n in range(60)], {**JUDGMENT, "year": 1962, "cited_sections": ["act:IPC:s302"]}, decision_date="1962-05-04")

    def close(self) -> None:
        self.store.close()
        self.vectors.close()


GREEN, YELLOW, RED = models.CollectionStatus.GREEN, models.CollectionStatus.YELLOW, models.CollectionStatus.RED


class Server:
    """The in-memory Qdrant with a memory of what it was asked to do. It has no graph and compares everything; the graph and its state are played here."""

    def __init__(self, *, built: float = 1.0, states: tuple = (), m: int = 16) -> None:
        self.real, self.m = QdrantClient(":memory:"), m
        self.calls: list[tuple[str, tuple, dict]] = []
        self.built, self.states, self.indexing = built, list(states), set()

    def __getattr__(self, method: str):
        def call(*args, **kwargs):
            self.calls.append((method, args, kwargs))
            return getattr(self.real, method)(*args, **kwargs)
        return call

    def update_collection(self, name: str, **kwargs) -> None:
        self.calls.append(("update_collection", (name,), kwargs))
        self.indexing.add(name)

    def get_collection(self, name: str):
        info = self.real.get_collection(name)
        status = self.states.pop(0) if self.states else GREEN
        done = len(info.config.params.sparse_vectors or ()) * info.points_count  # Qdrant counts these too, and they always have their index
        done += int(info.points_count * self.built) if name in self.indexing and status == GREEN else 0
        config = info.config.model_copy(update={"hnsw_config": info.config.hnsw_config.model_copy(update={"m": self.m})})
        return info.model_copy(update={"status": status, "indexed_vectors_count": done, "config": config})

    def names(self) -> list[str]:
        return [method for method, _, _ in self.calls]


def usage(disk: int) -> dict:
    return {"disk_bytes": disk, "ram_bytes": 0, "cached_bytes": 0, "expected_cache_bytes": 0}


def memory_report() -> httpx.Client:
    """What Qdrant 1.20.4 answers. A quantized copy is only listed if there is one, and as ``quantized``."""
    def answer(request: httpx.Request) -> httpx.Response:
        dense = {"name": "dense", "storage": usage(2_000_000), "index": usage(300_000)}
        if any(kind in request.url.path for kind in ("int8", "binary", "turbo4")):
            dense["quantized"] = usage(500_000)
        return httpx.Response(200, json={"result": {"total": usage(9_000_000), "vectors": [{"name": "other", "storage": usage(1), "index": usage(1)}, dense]}})

    return httpx.Client(base_url="http://bench", transport=httpx.MockTransport(answer))


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture(autouse=True)
def _plenty_of_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tests must not depend on the free space of this machine; the floor is tested where it matters."""
    monkeypatch.setattr(shutil, "disk_usage", lambda path: (500 * 2**30, 100 * 2**30, 400 * 2**30))


@pytest.fixture(scope="session")
def filled(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The stores on disk, made once: every test gets its own copy."""
    folder = tmp_path_factory.mktemp("library")
    made = Library(Settings(_env_file=None, paths={"state_dir": folder / "state", "data_dir": folder / "data"}))
    made.fill()
    made.close()
    return folder


@pytest.fixture
def library(settings, tmp_path: Path, filled: Path):
    shutil.copytree(filled, tmp_path, dirs_exist_ok=True)
    made = Library(settings)
    yield made
    made.close()
