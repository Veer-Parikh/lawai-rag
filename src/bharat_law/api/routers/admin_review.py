"""The review queue: reports of researchers, confirmed or dismissed by an administrator, and turned into evaluation cases."""
from __future__ import annotations

from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import AfterValidator, BaseModel, Field

from bharat_law.api.auth import Principal, require_admin
from bharat_law.api.deps import feedback_store, get_app_settings
from bharat_law.core.config import Settings
from bharat_law.query.citations import is_anchor
from bharat_law.workspace.feedback import Status

router = APIRouter(prefix="/admin/review", dependencies=[Depends(require_admin)])


_Id = Annotated[int, Path(ge=1, lt=2**63)]


def _anchor(value: str) -> str:
    if len(value) > 200 or not is_anchor(value):
        raise ValueError("not an anchor like act:BNS:s103, act:COI:a21 or sc:1983_2_690_713")
    return value


class Decision(BaseModel):
    """What is left out stays as it is."""

    status: Literal["open", "confirmed", "dismissed"]
    reviewer_note: str | None = Field(None, max_length=1000)
    expected_anchors: list[Annotated[str, AfterValidator(_anchor)]] | None = Field(None, max_length=20)
    must_abstain: bool | None = None  # there must be no answer to this question


@router.get("")
def review_items(status: Status | None = None, limit: int = Query(100, ge=1, le=500), settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    store = feedback_store(settings)
    return {"counts": store.counts(), "items": [asdict(item) for item in store.items(status, limit=limit)]}


@router.patch("/{item_id}")
def decide(item_id: _Id, body: Decision, principal: Principal = Depends(require_admin), settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    try:
        return asdict(feedback_store(settings).resolve(item_id, status=body.status, by=principal.name, note=body.reviewer_note,
                                                       expected_anchors=body.expected_anchors, must_abstain=body.must_abstain))
    except KeyError:
        raise HTTPException(status_code=404, detail="Report not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.post("/{item_id}/promote")
def promote(item_id: _Id, principal: Principal = Depends(require_admin), settings: Settings = Depends(get_app_settings)) -> dict[str, Any]:
    try:
        return {"case": feedback_store(settings).promote(item_id, by=principal.name)}
    except KeyError:
        raise HTTPException(status_code=404, detail="Report not found") from None
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
