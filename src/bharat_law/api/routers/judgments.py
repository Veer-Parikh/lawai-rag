"""GET /judgments/{doc_id}: one judgment to read. Only what a search can find: second copies and cases outside the scope have a record, but no text here."""
from __future__ import annotations

import sqlite3
from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path

from bharat_law.api.deps import get_app_settings
from bharat_law.api.schemas.judgments import JudgmentOut, PassageOut
from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.core.tracing import stage
from bharat_law.ingest.chunk import read_pages
from bharat_law.ingest.chunking.judgment import is_reported
from bharat_law.ingest.documents import document_registry
from bharat_law.ingest.parent_store import parent_store
from bharat_law.retrieval.judgment_text import passages_of

logger = get_logger(__name__)
router = APIRouter()

JudgmentId = Annotated[str, Path(pattern=r"^(sc|hc):[A-Za-z0-9_:.-]{1,120}$")]


def _is_searchable(doc_id: str, settings: Settings) -> bool:
    store = parent_store(settings, read_only=True)
    try:
        return store.chunk_count(doc_id) > 0
    finally:
        store.close()


@router.get("/judgments/{doc_id}", response_model=JudgmentOut)
def judgment(doc_id: JudgmentId, settings: Settings = Depends(get_app_settings)) -> JudgmentOut:
    """Not ``async``: it reads files, and cuts a text of up to several hundred pages."""
    with stage("judgment.read"):
        try:
            # asked first: opening the registry would create an empty one
            record = document_registry(settings).get(doc_id) if _is_searchable(doc_id, settings) else None
        except (OSError, sqlite3.Error) as exc:
            logger.warning("the corpus could not be read (%s)", type(exc).__name__)
            raise HTTPException(status_code=503, detail="The corpus of judgments is not available on this machine") from exc
        try:
            passages = passages_of(read_pages(record, settings), reported=is_reported(record)) if record else []
        except (OSError, UnicodeDecodeError) as exc:
            logger.warning("no text of %s: %s", doc_id, type(exc).__name__)
            raise HTTPException(status_code=503, detail="The text of this judgment could not be read") from exc
    if record is None:
        raise HTTPException(status_code=404, detail="No judgment with this name is in the corpus")
    return JudgmentOut(
        doc_id=doc_id, title=record.title, court=record.court, citation=record.citation, case_id=record.case_id, decided_on=record.decision_date,
        judge=record.extra.get("judge"), cited_sections=list(record.cited_sections), source=record.publisher, url=record.source_url,
        file=record.raw_member, licence=record.licence, retrieved_on=record.retrieved_at.date(), passages=[PassageOut(**asdict(p)) for p in passages],
        unmarked_headnote=is_reported(record) and not any(p.headnote for p in passages),
    )
