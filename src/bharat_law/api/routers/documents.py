from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from bharat_law.api.deps import catalog_store, get_app_settings
from bharat_law.api.schemas.documents import DocumentChangeResponse, DocumentSummary
from bharat_law.core.config import Settings
from bharat_law.legal.catalog import DocumentCatalog

router = APIRouter(prefix="/documents")
catalog = DocumentCatalog()


def _summary(document) -> DocumentSummary:
    return DocumentSummary(
        document_id=document.document_id,
        title=document.title,
        act_code=document.act_code,
        publisher=document.publisher,
        source_url=document.source_url,
        status=document.status.value,
        publication_date=document.publication_date,
        effective_date=document.effective_date,
        source_authority=document.source_authority,
    )


@router.get("", response_model=list[DocumentSummary])
async def list_documents(settings: Settings = Depends(get_app_settings)) -> list[DocumentSummary]:
    return [_summary(document) for document in catalog_store(settings).list()]


@router.get("/{document_id}", response_model=DocumentSummary)
async def get_document(document_id: str, settings: Settings = Depends(get_app_settings)) -> DocumentSummary:
    try:
        document = catalog_store(settings).get(document_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="document version not found") from None
    return _summary(document)


@router.get(
    "/{from_document_id}/compare/{to_document_id}",
    response_model=DocumentChangeResponse,
)
async def compare_documents(
    from_document_id: str, to_document_id: str, settings: Settings = Depends(get_app_settings)
) -> DocumentChangeResponse:
    store = catalog_store(settings)
    try:
        before = store.get(from_document_id)
        after = store.get(to_document_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="document version not found") from None
    return DocumentChangeResponse(**catalog.compare(before, after).__dict__)
