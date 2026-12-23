"""Chunking: one strategy per kind of document, chosen by ``Flags.chunking``."""
from __future__ import annotations

from bharat_law.core.config import Settings
from bharat_law.ingest.chunking.document import chunk_document
from bharat_law.ingest.chunking.judgment import chunk_judgment
from bharat_law.ingest.chunking.statute import chunk_statute
from bharat_law.ingest.chunking.windows import CountTokens
from bharat_law.ingest.documents import DocumentRecord
from bharat_law.ingest.models import Chunked


def chunk_record(record: DocumentRecord, pages: list[str], *, settings: Settings, count_tokens: CountTokens,
                 corpus_version: str) -> Chunked:
    if record.doc_type in ("act", "constitution"):
        chunker = chunk_statute
    elif record.doc_type == "judgment":
        chunker = chunk_judgment
    else:
        chunker = chunk_document
    return chunker(record, pages, settings=settings, count_tokens=count_tokens, corpus_version=corpus_version)
