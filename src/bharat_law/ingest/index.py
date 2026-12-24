"""Indexing stage: chunks and vectors -> a Qdrant collection, verified, then published behind the alias ``chunks``.

    python -I -m bharat_law.ingest.index [--tier t0] [--limit N] [--no-publish]

The first run creates ``chunks_<corpus version>`` with HNSW construction deferred, uploads, and builds the graph once at
the end. Later runs upsert only what is new or changed into the live collection; if that is much, the graph waits for the
end there too.

Every run also brings graph, quantization and placement of the collection into line with the settings, whatever ``--tier``
or ``--no-publish`` say. After a change of those settings Qdrant rebuilds the whole index and answers from the old one
meanwhile. For a collection that is live already the checks at the end are a report: it serves whatever they say.
If the run or Qdrant is stopped, start the run again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field

from qdrant_client import QdrantClient, models

from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import INDEX_POINTS, INDEX_SECONDS, INGEST_DOCUMENTS
from bharat_law.core.tracing import stage
from bharat_law.ingest.chunk import CHUNKABLE, versioned_key
from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry, document_registry
from bharat_law.ingest.embed import priority
from bharat_law.ingest.ledger import StageLedger, stage_ledger
from bharat_law.ingest.legal_text import BM25_VERSION
from bharat_law.ingest.models import Chunk
from bharat_law.ingest.parent_store import ParentStore, parent_store
from bharat_law.ingest.vector_store import VectorStore, vector_store
from bharat_law.retrieval.qdrant_store import (
    BM25,
    DENSE,
    alias_target,
    apply_index_config,
    bm25_document,
    collection_embedder,
    collection_name,
    create_collection,
    defer_indexing,
    delete_documents,
    embedder_id,
    enable_indexing,
    ensure_payload_indexes,
    has_graph,
    make_sync_client,
    payload_schema,
    point_alias,
    search_params,
    to_point,
)
from bharat_law.sources.raw import Tier

logger = get_logger(__name__)

_GROUP_POINTS = 2048
_DELETE_DOCUMENTS = 200
_BULK_POINTS = 50_000  # from here on, the graph is built once at the end; below, a search stays as fast as it was
_REPORT_S = 60  # how often a long wait says that it is still waiting
_SAMPLE = 5  # documents whose own vector must find them again
# Exact references that must come back first when their section is in the index: (query, expected anchor).
ACCEPTANCE = (
    ("Section 302 IPC", "act:IPC:s302"),
    ("u/s 304 I.P.C.", "act:IPC:s304"),
    ("section 65B Evidence Act", "act:IEA:s65B"),
    ("BNS 103(2)", "act:BNS:s103(2)"),
)


def is_part_of(found: str, wanted: str) -> bool:
    """Whether an anchor is the wanted provision or a clause of it (``act:IEA:s65B(5)`` for ``act:IEA:s65B``)."""
    return found == wanted or found.startswith((f"{wanted}(", f"{wanted}:"))


class VerificationFailed(RuntimeError):
    """The collection is not fit to serve; the alias was left alone."""


@dataclass
class IndexReport:
    collection: str
    documents: int = 0
    points: int = 0
    unchanged: int = 0
    withdrawn: int = 0
    waiting_for_vectors: int = 0
    seconds: dict[str, float] = field(default_factory=dict)
    points_per_s: float = 0.0
    problems: list[str] = field(default_factory=list)
    published: bool = False


@contextmanager
def _timed(report: IndexReport, step: str) -> Iterator[None]:
    started = time.perf_counter()
    with stage(f"index.{step}", collection=report.collection):
        yield
    elapsed = time.perf_counter() - started
    report.seconds[step] = round(report.seconds.get(step, 0.0) + elapsed, 1)
    INDEX_SECONDS.labels(step=step).observe(elapsed)


class Indexer:
    def __init__(self, client: QdrantClient, registry: DocumentRegistry, ledger: StageLedger, store: ParentStore,
                 vectors: VectorStore, settings: Settings) -> None:
        self.client = client
        self.registry = registry
        self.ledger = ledger
        self.store = store
        self.vectors = vectors
        self.settings = settings
        self.collection = collection_name(settings)
        self.poll_s = 1.0  # between checks of the optimizer

    # -- which documents ----------------------------------------------------------------------------------
    def _mark(self, chunk_mark: str | None, bm25: str | None = None) -> str:
        """What a document's points depend on: its chunks, the model behind its vectors and the BM25 text."""
        return hashlib.sha256(f"{chunk_mark}|{embedder_id(self.settings)}|{bm25 or BM25_VERSION}".encode()).hexdigest()

    def _upserted(self) -> dict[str, str | None]:
        """doc_id -> mark of every document with points in this collection."""
        suffix = f"@{self.collection}"
        return {k.removesuffix(suffix): mark for k, mark in self.ledger.done_keys("upsert").items() if k.endswith(suffix)}

    def _wanted(self, bm25: str | None = None) -> dict[str, str]:
        """doc_id -> mark of every chunked document, as its points should be (or were, with an older BM25 text)."""
        suffix = f"@{self.settings.index.corpus_version}"
        return {k.removesuffix(suffix): self._mark(mark, bm25) for k, mark in self.ledger.done_keys("chunk").items()
                if k.endswith(suffix)}

    def _stale(self, written: set[str], within: set[str] | None) -> list[str]:
        """Documents whose points hold a text that changed or is gone, and that this run does not write again. Points that only lack the newest
        BM25 text still tell the truth, so they stay until their turn."""
        versions = [self._wanted(f"v{n}") for n in range(1, int(BM25_VERSION[1:]) + 1)]
        return [d for d, mark in self._upserted().items() if d not in written and (within is None or d in within)
                and not any(marks.get(d) == mark for marks in versions)]

    def _pending(self, records: Iterable[DocumentRecord], report: IndexReport) -> list[tuple[DocumentRecord, str]]:
        version, model = self.settings.index.corpus_version, self.settings.flags.embedder.model
        chunked, embedded = self.ledger.done_keys("chunk"), self.ledger.done_keys("embed")
        upserted = self.ledger.done_keys("upsert")
        pending: list[tuple[DocumentRecord, str]] = []
        for record in records:
            key = versioned_key(record.doc_id, version)
            if key not in chunked:
                continue
            if embedded.get(versioned_key(key, model), "") != chunked[key]:
                report.waiting_for_vectors += 1
                continue
            mark = self._mark(chunked[key])
            if upserted.get(versioned_key(record.doc_id, self.collection)) == mark:
                report.unchanged += 1
                continue
            pending.append((record, mark))
        return sorted(pending, key=lambda item: priority(item[0]))

    # -- steps ----------------------------------------------------------------------------------------------
    def _ensure_collection(self) -> bool:
        """Create the collection if needed; returns whether it is new. Refuses to mix embedding models."""
        if not self.client.collection_exists(self.collection):
            self.ledger.forget("upsert", f"@{self.collection}")  # rows about a collection that no longer exists
            create_collection(self.client, self.collection, self.settings)
            return True
        model = collection_embedder(self.client, self.collection)
        if model != embedder_id(self.settings):
            raise ValueError(f"{self.collection} holds {model} vectors, not {embedder_id(self.settings)}; "
                             "use a new corpus version")
        ensure_payload_indexes(self.client, self.collection)
        return False

    def _check_ledger(self) -> None:
        """Refuses to touch a large collection that was filled from another data folder, such as the live one from a checkout without `.env`."""
        there = self.client.count(self.collection, exact=True).count
        if there > _BULK_POINTS and 2 * (known := sum(map(self.store.chunk_count, self._upserted()))) < there:  # a run that was killed leaves far fewer unknown
            raise ValueError(f"the ledger in {self.settings.paths.state_dir} knows {known} of the {there} points in {self.collection}, so it was filled from another "
                             "folder. Nothing was changed")

    def _upsert_group(self, group: list[tuple[DocumentRecord, str]], chunks: list[Chunk], *, replace: bool) -> None:
        found = self.vectors.get([c.text_hash for c in chunks])
        lost = {c.doc_id for c in chunks if c.text_hash not in found}
        if lost:  # checked before anything is deleted
            raise VerificationFailed(f"marked as embedded, but vectors are missing: {', '.join(sorted(lost)[:5])}")
        if replace:  # the documents may have points from an older text, or from a run that was cut short
            for record, _ in group:  # first, so that a run killed after the delete is not taken for done
                self.ledger.forget("upsert", versioned_key(record.doc_id, self.collection))
            delete_documents(self.client, self.collection, [record.doc_id for record, _ in group])
        size = self.settings.index.upsert_batch
        batches = [chunks[i:i + size] for i in range(0, len(chunks), size)]

        def send(batch: list[Chunk]) -> None:
            self.client.upsert(self.collection, [to_point(c, found[c.text_hash]) for c in batch], wait=True)

        with ThreadPoolExecutor(self.settings.index.upsert_workers) as pool:
            list(pool.map(send, batches))
        for record, mark in group:
            self.ledger.mark(versioned_key(record.doc_id, self.collection), "upsert", "ok", sha256=mark)
            INGEST_DOCUMENTS.labels(tier=record.tier, stage="upsert", status="ok").inc()

    def _upsert(self, pending: list[tuple[DocumentRecord, str]], report: IndexReport, *, replace: bool) -> None:
        group: list[tuple[DocumentRecord, str]] = []
        chunks: list[Chunk] = []
        for position, (record, mark) in enumerate(pending, start=1):
            group.append((record, mark))
            own = self.store.chunks_for(record.doc_id)
            chunks += own
            INDEX_POINTS.labels(tier=record.tier).inc(len(own))
            if len(chunks) >= _GROUP_POINTS or position == len(pending):
                self._upsert_group(group, chunks, replace=replace)
                report.documents += len(group)
                report.points += len(chunks)
                logger.info("%s: %d points from %d of %d documents", self.collection, report.points, position, len(pending))
                group, chunks = [], []

    def _withdraw(self, report: IndexReport, *, written: set[str], within: set[str] | None) -> None:
        """Remove points whose document changed, or has no readable text any more. Better nothing than stale law (R2).
        A run for one tier looks only ``within`` its documents."""
        stale = self._stale(written, within)
        for start in range(0, len(stale), _DELETE_DOCUMENTS):
            batch = stale[start:start + _DELETE_DOCUMENTS]
            delete_documents(self.client, self.collection, batch)
            for doc_id in batch:
                self.ledger.forget("upsert", versioned_key(doc_id, self.collection))
        report.withdrawn = len(stale)

    def _wait_until_indexed(self) -> None:
        """Wait for the optimizer: green on several polls in a row, because it starts a moment after the config change."""
        green, started, reported = 0, time.monotonic(), time.monotonic()
        while green < 3:
            info = self.client.get_collection(self.collection)
            if info.status == models.CollectionStatus.RED:
                raise VerificationFailed(f"{self.collection} is red: {info.optimizer_status}")
            if info.status == models.CollectionStatus.GREY:  # it was restarted and waits, so that a crash does not repeat itself
                logger.warning("%s: Qdrant was restarted; building the graph goes on", self.collection)
                enable_indexing(self.client, self.collection)
            if time.monotonic() - reported >= _REPORT_S:
                reported = time.monotonic()
                logger.info("%s: Qdrant has been building the index for %d minutes", self.collection, (reported - started) // 60)
            green = green + 1 if info.status == models.CollectionStatus.GREEN else 0
            time.sleep(self.poll_s)

    def build(self, *, tier: Tier | None = None, limit: int | None = None) -> IndexReport:
        """Bring the collection up to date with every document that has vectors."""
        report = IndexReport(self.collection)
        new = self._ensure_collection()
        if not new:
            self._check_ledger()
        records = list(self.registry.iter(tier=tier))
        pending = self._pending(records, report)[:limit]
        self._withdraw(report, written={record.doc_id for record, _ in pending},
                       within=None if tier is None else {record.doc_id for record in records})
        bulk = not new and sum(self.store.chunk_count(record.doc_id) for record, _ in pending) > _BULK_POINTS
        if bulk:
            defer_indexing(self.client, self.collection)
        try:
            with _timed(report, "upsert"):
                self._upsert(pending, report, replace=not new)
        except BaseException:  # Ctrl+C as well. After a kill the next run switches it on
            if bulk:
                enable_indexing(self.client, self.collection)
            raise
        if report.seconds["upsert"]:
            report.points_per_s = round(report.points / report.seconds["upsert"], 1)
        with _timed(report, "hnsw"):
            apply_index_config(self.client, self.collection, self.settings)
            enable_indexing(self.client, self.collection)  # also after a run that was killed before this line
            self._wait_until_indexed()
        return report

    def upsert_incremental(self, doc_ids: Iterable[str]) -> IndexReport:
        """Add or replace a few documents in the live collection."""
        report = IndexReport(self.collection)
        records = [r for r in map(self.registry.get, doc_ids) if r is not None]
        with _timed(report, "upsert"):
            self._upsert(self._pending(records, report), report, replace=True)
        return report

    # -- verify and publish -----------------------------------------------------------------------------------
    def verify(self) -> list[str]:
        """Reasons this collection must not be published; empty when it is fit to serve."""
        documents = self._upserted()
        if not documents:
            return ["no documents were indexed"]
        problems = self._check_complete(documents)
        expected = sum(map(self.store.chunk_count, documents))
        actual = self.client.count(self.collection, exact=True).count
        if actual != expected:
            problems.append(f"{actual} points, expected {expected}")
        info = self.client.get_collection(self.collection)
        missing = set(payload_schema()) - set(info.payload_schema)
        if missing:
            problems.append(f"payload indexes missing: {', '.join(sorted(missing))}")
        problems += self._check_graph(info, actual)
        for doc_id in sorted(documents)[:: max(1, len(documents) // _SAMPLE)]:
            problems += self._check_dense(doc_id)
        for query, anchor in ACCEPTANCE:
            problems += self._check_reference(query, anchor)
        return problems

    def _check_complete(self, documents: dict[str, str | None]) -> list[str]:
        """Judgments may still be waiting for vectors on the first build, but every Act must be there; and a collection
        never takes over from another one with fewer documents than the corpus has."""
        wanted = self._wanted()
        missing = {doc_id for doc_id, mark in wanted.items() if documents.get(doc_id) != mark}
        acts = [r.doc_id for tier in ("t0", "t1") for r in self.registry.iter(tier=tier)  # also those that failed to chunk
                if r.extraction_status in CHUNKABLE and (r.doc_id in missing or r.doc_id not in wanted)]
        problems = [f"Acts not indexed: {', '.join(acts[:10])}"] if acts else []
        live = alias_target(self.client, self.settings.index.alias)
        if missing and live not in (None, self.collection):
            problems.append(f"{len(missing)} documents are not indexed yet; {live} keeps serving")
        return problems

    def _check_graph(self, info: models.CollectionInfo, points: int) -> list[str]:
        return [] if has_graph(info, points) else [f"vectors without a graph: only {info.indexed_vectors_count} are indexed, BM25 included, of {points} points"]

    def _check_dense(self, doc_id: str) -> list[str]:
        chunk = max(self.store.chunks_for(doc_id), key=lambda c: c.token_count, default=None)
        if chunk is None:
            return [f"{doc_id}: indexed, but has no chunks"]
        vector = self.vectors.get([chunk.text_hash])[chunk.text_hash]
        hits = self.client.query_points(self.collection, query=vector.tolist(), using=DENSE, limit=10, search_params=search_params(self.settings)).points
        found = any(str(hit.id) == chunk.chunk_id and hit.score > 0.99 for hit in hits)
        return [] if found else [f"{doc_id}: its own vector does not find it"]

    def _check_reference(self, query: str, anchor: str) -> list[str]:
        """BM25 over the statutes must put an exact reference first (only when that provision is indexed)."""
        here = models.Filter(must=[models.FieldCondition(key="act_code", match=models.MatchValue(value=anchor.split(":")[1]))])
        if not self.client.count(self.collection, count_filter=here).count:
            return []
        statutes = models.Filter(must=[models.FieldCondition(key="tier", match=models.MatchAny(any=["t0", "t1"]))])
        hits = self.client.query_points(self.collection, query=bm25_document(query), using=BM25, limit=1,
                                        query_filter=statutes, with_payload=["anchor"]).points
        found = str((hits[0].payload or {}).get("anchor")) if hits else "nothing"
        return [] if is_part_of(found, anchor) else [f"{query!r} finds {found}, not {anchor}"]

    def swap_alias(self) -> list[str]:
        """Publish the collection behind the alias. Returns the problems (and changes nothing) if it fails verification."""
        problems = self.verify()
        if not problems:
            point_alias(self.client, self.settings.index.alias, self.collection)
        return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.index")
    parser.add_argument("--tier", choices=["t0", "t1", "t2", "t3", "t4"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="index at most N documents")
    parser.add_argument("--no-publish", action="store_true", help="build and verify, but leave the alias alone")
    args = parser.parse_args(argv)
    configure_logging()
    settings = get_settings()
    store, vectors, client = parent_store(settings), vector_store(settings), make_sync_client(settings)
    try:
        indexer = Indexer(client, document_registry(settings), stage_ledger(settings), store, vectors, settings)
        report = indexer.build(tier=args.tier, limit=args.limit)
        with _timed(report, "verify"):
            report.problems = indexer.verify() if args.no_publish else indexer.swap_alias()
        report.published = not args.no_publish and not report.problems
    finally:
        client.close()
        store.close()
        vectors.close()
    print(json.dumps(asdict(report)))
    return 1 if report.problems else 0


if __name__ == "__main__":
    sys.exit(main())
