"""POST /chat/stream: the sources, the answer while it is written, and the checked answer, as Server-Sent Events. POST /chat: the same in one body.

Everything that can go wrong before the first event has an HTTP status: 422 for a question that cannot be used, 429 for too many, 503 for a search that is
down. Afterwards the status is sent, and a failure is the event ``error``. POST, not GET: see ``routers/search.py``.
"""
from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing

from fastapi import APIRouter, Depends, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel

from bharat_law.api.deps import get_answerer
from bharat_law.api.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ErrorModel,
    FinalModel,
    MetaModel,
    TokenModel,
)
from bharat_law.core.logging import get_logger
from bharat_law.generation.stream import (
    Answerer,
    AnswerEvent,
    Failed,
    Final,
    Meta,
    NotReady,
    Prepared,
    Token,
    internal_failure,
)
from bharat_law.query.types import QuestionError
from bharat_law.retrieval.orchestrator import RetrievalUnavailable

logger = get_logger(__name__)
router = APIRouter()


async def prepared(body: ChatRequest, answerer: Answerer = Depends(get_answerer)) -> Prepared:
    """A dependency, because it runs before the response begins."""
    try:
        return await answerer.prepare(body.query, filters=body.filters, session=body.session_id, fresh=body.fresh)
    except QuestionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except RetrievalUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Search is unavailable: {exc}") from None
    except NotReady as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None


def _sse(event: AnswerEvent) -> ServerSentEvent:
    """Written out here and not by the library: if that fails, it ends the stream without a word."""
    def sent(name: str, model: BaseModel) -> ServerSentEvent:
        return ServerSentEvent(event=name, raw_data=model.model_dump_json())

    match event:
        case Meta():
            return sent("meta", MetaModel.of_event(event))
        case Token():
            return sent("token", TokenModel(text=event.text))
        case Final():
            return sent("final", FinalModel.of(event))
        case Failed():
            return sent("error", ErrorModel.of(event))


@router.post("/chat/stream", response_class=EventSourceResponse)
async def chat_stream(asked: Prepared = Depends(prepared), answerer: Answerer = Depends(get_answerer)) -> AsyncIterator[ServerSentEvent]:
    """Events: one ``meta``, then ``token`` as often as needed, then exactly one ``final`` or ``error``. A stream that ends without one of these two was cut."""
    async with aclosing(answerer.events(asked)) as events:
        async for event in events:
            try:
                out = _sse(event)
            except ValueError as exc:  # the message can quote the text
                logger.error("an event could not be written out: %s in %s", type(exc).__name__, type(event).__name__)
                yield _sse(internal_failure())
                return
            yield out


@router.post("/chat", response_model=ChatResponse)
async def chat(asked: Prepared = Depends(prepared), answerer: Answerer = Depends(get_answerer)) -> ChatResponse:
    """The answer is written to its end, even if the client has left: only the stream notices that."""
    meta: MetaModel | None = None
    async with aclosing(answerer.events(asked)) as events:
        async for event in events:
            match event:
                case Meta():
                    meta = MetaModel.of_event(event)
                case Final() if meta is not None:
                    return ChatResponse(meta=meta, final=FinalModel.of(event))
                case Failed():
                    raise HTTPException(status_code=500 if event.kind == "internal" else 503, detail=event.message)
    raise AssertionError("an answer without an end")
