"""Embedding stage: one dense vector per chunk text, computed once and kept in the vector store.

    python -I -m bharat_law.ingest.embed [--tier t3] [--limit N] [--max-minutes M]

This is the slow stage (hours for the Supreme Court corpus on a laptop CPU), so it works in order of usefulness and can
stop at any time: statutes and reports first, then judgments that cite the criminal Acts, newest first, then the rest.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass

import numpy as np

from bharat_law.core.config import Settings, get_settings
from bharat_law.core.logging import configure_logging, get_logger
from bharat_law.core.metrics import INGEST_DOCUMENTS, INGEST_VECTORS
from bharat_law.core.tracing import stage
from bharat_law.ingest.chunk import versioned_key
from bharat_law.ingest.documents import DocumentRecord, DocumentRegistry, document_registry
from bharat_law.ingest.embedder import Embedder, ensure_model, make_embedder
from bharat_law.ingest.ledger import StageLedger, stage_ledger
from bharat_law.ingest.models import Chunk
from bharat_law.ingest.parent_store import ParentStore, parent_store
from bharat_law.ingest.vector_store import VectorStore, vector_store
from bharat_law.sources.raw import Tier

logger = get_logger(__name__)

EmbedBatches = Callable[[list[list[str]]], Iterator[np.ndarray]]

_CRIMINAL = re.compile(r"act:(?:IPC|CrPC|IEA|BNS|BNSS|BSA):")
_GROUP_CHUNKS = 1024  # work between two commits: about 40 s here, so a stopped run loses little
_TASK_CHUNKS = 32


@dataclass
class EmbedReport:
    documents: int = 0
    embedded: int = 0
    reused: int = 0
    tokens: int = 0
    seconds: float = 0.0
    vectors_per_s: float = 0.0
    remaining_documents: int = 0
    stopped: str | None = None


def priority(record: DocumentRecord) -> tuple[int, int, str]:
    """Sort key: T0, T1, T2, then judgments citing a criminal Act, then other judgments; newest judgment first."""
    if record.tier in ("t0", "t1", "t2"):
        return (int(record.tier[1]), 0, record.doc_id)
    criminal = any(_CRIMINAL.match(anchor) for anchor in record.cited_sections)
    newest_first = -record.decision_date.toordinal() if record.decision_date else 0
    return (3 if criminal else 4, newest_first, record.doc_id)


_embedder: Embedder | None = None


def lower_priority() -> None:
    """Hours of embedding must not make the laptop unusable: give way to anything interactive."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.SetPriorityClass(ctypes.c_void_p(kernel32.GetCurrentProcess()), 0x00004000)  # BELOW_NORMAL
    else:
        os.nice(10)


def _init_worker(settings: Settings) -> None:
    global _embedder
    lower_priority()
    _embedder = make_embedder(settings, threads=1)


def _embed_batch(texts: list[str]) -> np.ndarray:
    if _embedder is None:
        raise RuntimeError("the worker has no model")
    return _embedder.embed_documents(texts)


def _groups(records: Sequence[DocumentRecord], store: ParentStore) -> Iterator[list[tuple[DocumentRecord, list[Chunk]]]]:
    group: list[tuple[DocumentRecord, list[Chunk]]] = []
    size = 0
    for record in records:
        chunks = store.chunks_for(record.doc_id)
        group.append((record, chunks))
        size += len(chunks)
        if size >= _GROUP_CHUNKS:
            yield group
            group, size = [], 0
    if group:
        yield group


def _embed_group(chunks: list[Chunk], vectors: VectorStore, run: EmbedBatches, report: EmbedReport) -> None:
    by_hash = {c.text_hash: c for c in chunks}
    missing = vectors.missing(list(by_hash))
    missing.sort(key=lambda h: by_hash[h].token_count)  # similar lengths together: less padding, faster batches
    tasks = [missing[i:i + _TASK_CHUNKS] for i in range(0, len(missing), _TASK_CHUNKS)]
    texts = [[by_hash[h].embed_text for h in task] for task in tasks]
    for task, rows in zip(tasks, run(texts), strict=True):
        vectors.put(task, rows)
    report.embedded += len(missing)
    report.reused += len(chunks) - len(missing)
    report.tokens += sum(by_hash[h].token_count for h in missing)
    INGEST_VECTORS.labels(result="embedded").inc(len(missing))
    INGEST_VECTORS.labels(result="reused").inc(len(chunks) - len(missing))


def embed_all(
    registry: DocumentRegistry, ledger: StageLedger, store: ParentStore, vectors: VectorStore, settings: Settings, *,
    run: EmbedBatches, tier: Tier | None = None, limit: int | None = None, max_minutes: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> EmbedReport:
    """Embed the chunks of every chunked document that is not done, in ``priority`` order."""
    version, model = settings.index.corpus_version, settings.flags.embedder.model
    chunked, done = ledger.done_keys("chunk"), ledger.done_keys("embed")
    marks: dict[str, str | None] = {}
    pending: list[DocumentRecord] = []
    for record in registry.iter(tier=tier):
        key = versioned_key(record.doc_id, version)
        if key in chunked and done.get(versioned_key(key, model), "") != chunked[key]:
            pending.append(record)
            marks[record.doc_id] = chunked[key]
    pending.sort(key=priority)
    pending = pending[:limit]
    report = EmbedReport(remaining_documents=len(pending))
    started = clock()
    with stage("ingest.embed", documents=len(pending), model=model):
        for group in _groups(pending, store):
            if max_minutes is not None and clock() - started >= max_minutes * 60:
                report.stopped = "time"
                break
            _embed_group([c for _, chunks in group for c in chunks], vectors, run, report)
            for record, chunks in group:
                ledger.mark(versioned_key(versioned_key(record.doc_id, version), model), "embed", "ok",
                            sha256=marks[record.doc_id], detail=f"{len(chunks)} vectors")
                INGEST_DOCUMENTS.labels(tier=record.tier, stage="embed", status="ok").inc()
            report.documents += len(group)
            report.remaining_documents -= len(group)
            elapsed = clock() - started
            logger.info("embedded %d vectors, %d documents left, %.1f vectors/s", report.embedded,
                        report.remaining_documents, report.embedded / elapsed if elapsed else 0)
    report.seconds = round(clock() - started, 1)
    report.vectors_per_s = round(report.embedded / report.seconds, 1) if report.seconds else 0.0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m bharat_law.ingest.embed")
    parser.add_argument("--tier", choices=["t0", "t1", "t2", "t3", "t4"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="embed at most N documents")
    parser.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after about M minutes")
    args = parser.parse_args(argv)
    configure_logging()
    settings = get_settings()
    ensure_model(settings)
    store, vectors = parent_store(settings), vector_store(settings)
    try:
        with ProcessPoolExecutor(settings.embed.workers, initializer=_init_worker, initargs=(settings,)) as pool:
            report = embed_all(document_registry(settings), stage_ledger(settings), store, vectors, settings,
                               run=lambda batches: pool.map(_embed_batch, batches), tier=args.tier, limit=args.limit,
                               max_minutes=args.max_minutes)
        print(json.dumps({**asdict(report), "stored_vectors": vectors.count()}))
    finally:
        store.close()
        vectors.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
