"""
Admin actions on legal reference data:
verify crosswalk rows and build the provision catalog from corpus PDFs.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from bharat_law.api.auth import Principal, require_admin
from bharat_law.api.deps import catalog_store, crosswalk_store, get_app_settings
from bharat_law.api.jobs import jobs
from bharat_law.api.routers.legal import invalidate_catalog_cache
from bharat_law.api.schemas.legal import CatalogBuildRequest, CrosswalkRowModel, CrosswalkVerifyRequest
from bharat_law.core.config import Settings
from bharat_law.ingest.documents import document_registry
from bharat_law.legal.acts import ACTS
from bharat_law.legal.catalog_builder import build_catalog
from bharat_law.sources.raw import RawStore

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


@router.patch("/crosswalk/{row_id}", response_model=CrosswalkRowModel)
async def verify_crosswalk_row(
    row_id: str,
    body: CrosswalkVerifyRequest,
    principal: Principal = Depends(require_admin),
    settings: Settings = Depends(get_app_settings),
) -> CrosswalkRowModel:
    try:
        row = crosswalk_store(settings).set_verified(row_id, verified=body.verified, by=principal.name, note=body.note)
    except KeyError:
        raise HTTPException(status_code=404, detail="Crosswalk row not found") from None
    return CrosswalkRowModel(**row.to_dict())


@router.post("/catalog/build")
async def start_catalog_build(
    body: CatalogBuildRequest,
    principal: Principal = Depends(require_admin),
    settings: Settings = Depends(get_app_settings),
) -> dict:
    unknown = [code for code in body.codes or [] if code not in ACTS]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown Act codes: {', '.join(unknown)}")

    def work(progress):
        results = build_catalog(settings.paths.data_dir, catalog_store(settings), codes=body.codes, on_progress=progress,
                                documents=document_registry(settings), raw=RawStore(settings.paths.raw_dir))
        invalidate_catalog_cache()
        return [result.to_dict() for result in results]

    try:
        job = jobs.start("catalog_build", work, requested_by=principal.name)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return job.to_dict()


@router.get("/catalog/build")
async def catalog_build_status() -> dict:
    job = jobs.latest("catalog_build")
    return {"job": job.to_dict() if job else None}
