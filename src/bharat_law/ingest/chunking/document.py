"""Chunking of everything that is neither an Act nor a judgment: reports, notifications, handbooks, press releases."""
from __future__ import annotations

from bharat_law.core.config import Settings
from bharat_law.ingest.chunking.windows import (
    PROSE_VERSION,
    ChunkBuilder,
    CountTokens,
    Segment,
    add_prose,
    base_payload,
)
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.ingest.models import Chunked


def chunk_document(record: DocumentRecord, pages: list[str], *, settings: Settings, count_tokens: CountTokens,
                   corpus_version: str) -> Chunked:
    builder = ChunkBuilder(record, chunker=f"document-{settings.flags.chunking.judgment}-{PROSE_VERSION}",
                           corpus_version=corpus_version, context_header=settings.flags.chunking.context_header)
    payload = base_payload(record)
    if record.publication_date:
        payload["year"] = record.publication_date.year
    segments = [Segment(page, f"doc:{record.doc_id}:p{number}") for number, page in enumerate(pages, start=1)]
    add_prose(builder, segments, header=f"{record.title} › {record.publisher}", title=record.title, payload=payload,
              settings=settings, count_tokens=count_tokens)
    return builder.result()
