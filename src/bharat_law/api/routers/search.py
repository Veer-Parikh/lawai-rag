"""POST /search: understand the question, then answer it from our records or return evidence with the gate's verdict.

POST, not GET: a question in a URL would end up in access logs and browser histories (rule R5).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from bharat_law.api.deps import get_planner, get_retriever
from bharat_law.api.schemas.search import SearchRequest, SearchResponse
from bharat_law.query.plan import Planner
from bharat_law.query.types import EmptyQuestion
from bharat_law.retrieval.orchestrator import RetrievalUnavailable, Retriever

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, planner: Planner = Depends(get_planner),
                 retriever: Retriever = Depends(get_retriever)) -> SearchResponse:
    try:
        plan = await planner.plan(body.query, filters=body.filters, session=body.session_id)
        result = await retriever.retrieve(plan)
    except EmptyQuestion as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Search is unavailable: {exc}") from None
    return SearchResponse.of(plan, result, debug=body.debug)
