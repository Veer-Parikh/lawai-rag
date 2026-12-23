"""POST /search: understand the question, then answer it from a stored result, from our records, or with evidence and the gate's verdict.

POST, not GET: a question in a URL would end up in access logs and browser histories (rule R5).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from bharat_law.api.deps import get_search
from bharat_law.api.schemas.search import SearchRequest, SearchResponse
from bharat_law.cache.search import CachedSearch
from bharat_law.query.types import QuestionError
from bharat_law.retrieval.orchestrator import RetrievalUnavailable

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, cached: CachedSearch = Depends(get_search)) -> SearchResponse:
    try:
        found = await cached.find(body.query, filters=body.filters, session=body.session_id, fresh=body.fresh)
    except QuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Search is unavailable: {exc}") from None
    return SearchResponse.of(found, debug=body.debug)
