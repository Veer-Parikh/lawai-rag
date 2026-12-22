from __future__ import annotations

import pytest

from bharat_law.ingest.models import Chunk, Parent
from bharat_law.ingest.parent_store import ParentStore
from bharat_law.legal.crosswalk import CrosswalkStore
from bharat_law.retrieval.evidence import CrosswalkIndex
from bharat_law.retrieval.types import Candidate

ACT = {"tier": "t0", "doc_type": "act", "domain": "criminal"}
NEW = {**ACT, "effective_from": "2024-07-01"}
OLD = {**ACT, "authority": "india_code", "effective_from": "1862-01-01", "effective_to": "2024-07-01"}


def words(texts):
    return [len(t.split()) for t in texts]


class Library:
    """A real chunk store with a few provisions and passages, and candidates pointing into it."""

    def __init__(self, path) -> None:
        self.store = ParentStore(path)

    def add(self, doc_id: str, anchor: str, clauses: dict[str, str] | str, payload: dict, title: str = "") -> None:
        clauses = {"": clauses} if isinstance(clauses, str) else clauses
        text = "\n".join(clauses.values())
        parent = Parent(f"{doc_id}|{anchor}", doc_id, anchor, title or anchor, text, words([text])[0])
        chunks = [Chunk(f"{parent.parent_id}{label}", parent.parent_id, doc_id, anchor + label, "x", n, title, clause,
                        words([clause])[0], "t", "v1", {"doc_id": doc_id, **payload})
                  for n, (label, clause) in enumerate(clauses.items())]
        existing = self.store.chunks_for(doc_id)
        parents = self.store.get_parents(list(dict.fromkeys(c.parent_id for c in existing)))
        self.store.replace_document(doc_id, [*parents, parent], [*existing, *chunks])

    def found(self, chunk_id: str, score: float = 0.99) -> Candidate:
        chunk = self.store.get_chunks([chunk_id])[chunk_id]
        return Candidate(chunk_id, chunk.parent_id, chunk.anchor, score, "reranked", chunk.payload)


@pytest.fixture
def library(tmp_path):
    lib = Library(tmp_path / "v1.sqlite3")
    lib.add("indiacode:BNS", "act:BNS:s103", {"(1)": "Whoever commits murder shall be punished.", "(2)": "When a group acts."},
            {**NEW, "authority": "india_code", "act_code": "BNS", "section": "103"}, "Section 103. Punishment for murder")
    lib.add("gazette:bns", "act:BNS:s103", {"(1)": "Whoever commits murder shall be punished!", "(2)": "When a group acts!"},
            {**NEW, "authority": "gazette", "act_code": "BNS", "section": "103"}, "Section 103")
    lib.add("gazette:bns", "act:BNS:s106", {"(1)": "Rash act.", "(2)": "Hit and run."},
            {**NEW, "authority": "gazette", "act_code": "BNS", "section": "106"})
    lib.add("indiacode:IPC", "act:IPC:s302", "Whoever commits murder shall be punished with death.",
            {**OLD, "act_code": "IPC", "section": "302"})
    lib.add("indiacode:IPC", "act:IPC:s304", "Culpable homicide.", {**OLD, "act_code": "IPC", "section": "304"})
    lib.add("indiacode:IPC", "act:IPC:s498A", "Cruelty by husband.",
            {**ACT, "authority": "india_code", "effective_to": "2024-07-01", "inserted_later": True, "act_code": "IPC",
             "section": "498A"})
    lib.add("indiacode:IPC", "act:IPC:s497", "Adultery.",
            {**OLD, "act_code": "IPC", "section": "497", "text_as_of": "2026-12-22"})
    lib.add("gazette:so-850e", "doc:gazette:so-850e:p1", "Commencement on the 1st July, 2024.",
            {"tier": "t0", "authority": "gazette", "doc_type": "notification"})
    lib.add("indiacode:constitution", "act:COI:a21", "No person shall be deprived of his life.",
            {"tier": "t1", "authority": "india_code", "act_code": "COI", "section": "21", "text_as_of": "2026-12-22"})
    lib.add("sc:1", "sc:1:p4", "The accused was charged under Section 302 IPC. The appeal is allowed.",
            {"tier": "t3", "authority": "judgment", "year": 1998, "cited_sections": ["act:IPC:s302", "act:IPC:s34"]})
    lib.add("lci:1", "doc:lci:1:p1", "The Commission recommends a change.", {"tier": "t2", "authority": "explanatory"})
    yield lib
    lib.store.close()


@pytest.fixture(scope="session")
def crosswalk():
    return CrosswalkIndex(CrosswalkStore(":memory:").all())
