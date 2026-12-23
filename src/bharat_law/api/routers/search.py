"""POST /search: evidence for a question, with the gate's verdict. No LLM is involved.

POST, not GET: a question in a URL would end up in access logs and browser histories (rule R5).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from bharat_law.api.deps import get_retriever
from bharat_law.api.schemas.search import SearchRequest, SearchResponse
from bharat_law.query.types import plan_from_text
from bharat_law.retrieval.orchestrator import RetrievalUnavailable, Retriever

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest, retriever: Retriever = Depends(get_retriever)) -> SearchResponse:
    try:
        result = await retriever.retrieve(plan_from_text(body.query, body.filters))
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Search is unavailable: {exc}") from None
    return SearchResponse.of(result, debug=body.debug)
