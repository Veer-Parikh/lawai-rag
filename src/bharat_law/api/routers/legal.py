"""Crosswalk explorer, provision text and provision timelines.

Read-only and public, like /documents. Writes (verification, catalog builds) live under /admin.
"""
from __future__ import annotations

import functools
import json
import sqlite3
import threading
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query

from bharat_law.api.deps import catalog_path, catalog_store, crosswalk_store, get_app_settings
from bharat_law.api.schemas.legal import (
    ActSummary,
    CrosswalkResponse,
    CrosswalkRowModel,
    ProvisionResponse,
    TimelineResponse,
)
from bharat_law.core.config import Settings
from bharat_law.legal.acts import ACTS, Act, get_act
from bharat_law.legal.crosswalk import SEED_PATH, base_section
from bharat_law.legal.documents import LegalDocument, ProvisionVersion
from bharat_law.legal.timeline import STATUS_LABELS, Standing, build_timeline
from bharat_law.retrieval.evidence import legal_status, spent

router = APIRouter()

_lock = threading.Lock()
# Parsed catalog documents, keyed by (catalog database path, document id).
_catalog_cache: dict[tuple[str, str], LegalDocument | None] = {}


def invalidate_catalog_cache() -> None:
    with _lock:
        _catalog_cache.clear()


@functools.cache
def _seed_note() -> str:
    """One line naming the crosswalk's source, read once from the committed seed."""
    seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    if seed.get("note"):
        return str(seed["note"])
    sources = {(p["publisher"], p["url"]) for p in seed.get("provenance", [])}
    named = "; ".join(f"{publisher} ({url})" for publisher, url in sorted(sources))
    return f"Built from {named}. Explanatory source: rows stay unverified until an administrator checks them."


def _catalog_document(settings: Settings, document_id: str) -> LegalDocument | None:
    key = (str(catalog_path(settings)), document_id)
    with _lock:
        if key in _catalog_cache:
            return _catalog_cache[key]
    try:
        document: LegalDocument | None = catalog_store(settings).get(document_id)
    except KeyError:
        document = None
    with _lock:
        _catalog_cache[key] = document
    return document


def _catalog_built_at(settings: Settings, document_id: str) -> str | None:
    connection = sqlite3.connect(catalog_path(settings))
    try:
        row = connection.execute(
            "SELECT updated_at FROM legal_documents WHERE document_id = ?", (document_id,)
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    finally:
        connection.close()
    return row[0] if row else None


class _CachedCatalog:
    """Catalog reader backed by the in-process document cache."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def get(self, document_id: str) -> LegalDocument:
        document = _catalog_document(self._settings, document_id)
        if document is None:
            raise KeyError(document_id)
        return document


def _act_or_404(code: str) -> Act:
    try:
        return get_act(code)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Unknown Act code '{code}'. Use one of: {', '.join(ACTS)}") from None


def _find(document: LegalDocument | None, section: str) -> ProvisionVersion | None:
    return next((p for p in document.provisions if p.section_number.upper() == base_section(section)), None) if document else None


def _standing(act: Act, section: str, text: str, on: date | None) -> Standing:
    """By the rule that gives the evidence of a search its status, so that the page of a section and Ask cannot disagree."""
    section = section.strip().upper().replace(" ", "")
    payload = {"tier": "t0", "authority": "india_code", "inserted_later": base_section(section)[-1:].isalpha()}
    status, notes = legal_status(payload, f"act:{act.code}:s{section}", [], as_of=on, today=date.today(), text=text)
    return Standing(status, tuple(notes), spent(text))


@router.get("/acts", response_model=list[ActSummary])
async def list_acts(settings: Settings = Depends(get_app_settings)) -> list[ActSummary]:
    summaries = []
    for act in ACTS.values():
        document = _catalog_document(settings, act.document_id)
        summaries.append(ActSummary(
            code=act.code,
            title=act.title,
            act_number=act.act_number,
            status=act.status,
            in_force_from=act.in_force_from.isoformat(),
            repealed_on=act.repealed_on.isoformat() if act.repealed_on else None,
            repealed_by=act.repealed_by,
            successor=act.successor,
            predecessor=act.predecessor,
            commencement=act.commencement.label if act.commencement else None,
            not_in_force=list(act.not_in_force),
            sections_in_catalog=len(document.provisions) if document else 0,
            catalog_built_at=_catalog_built_at(settings, act.document_id) if document else None,
        ))
    return summaries


@router.get("/crosswalk", response_model=CrosswalkResponse)
async def crosswalk(
    q: str = Query("", max_length=120, description="Section ('IPC 302', '302') or words from a heading"),
    code: str | None = Query(None, description="Limit to rows touching this Act code"),
    relation: str | None = Query(None, description="equivalent, modified, omitted or new"),
    settings: Settings = Depends(get_app_settings),
) -> CrosswalkResponse:
    store = crosswalk_store(settings)
    rows = store.search(q, code=code, relation=relation)
    everything = store.all()
    note = _seed_note()
    return CrosswalkResponse(
        note=note,
        total=len(everything),
        verified=sum(1 for row in everything if row.verified),
        rows=[CrosswalkRowModel(**row.to_dict()) for row in rows],
    )


@router.get("/provisions/{code}/{section}", response_model=ProvisionResponse)
async def provision(code: str, section: str, settings: Settings = Depends(get_app_settings)) -> ProvisionResponse:
    act = _act_or_404(code)
    document = _catalog_document(settings, act.document_id)
    if document is None:
        raise HTTPException(
            status_code=404,
            detail=f"The {act.code} text is not in the catalog yet. An administrator can build it from Corpus and ingestion.",
        )
    match = _find(document, section)
    if match is None:
        raise HTTPException(status_code=404, detail=f"Section {base_section(section)} was not found in the {act.code} text.")
    standing = _standing(act, section, match.text, None)
    return ProvisionResponse(
        code=act.code,
        section=match.section_number,
        act_title=act.title,
        heading=match.heading or None,
        text=match.text,
        page_anchor=match.page_anchor,
        status=standing.status,
        status_label=STATUS_LABELS[standing.status],
        gone=standing.gone,
        source_url=act.source_url,
        extracted_from="Gazette of India PDF" if document.source_authority == "gazette" else "Official consolidated PDF",
    )


@router.get("/timeline/{code}/{section}", response_model=TimelineResponse)
async def timeline(
    code: str,
    section: str,
    on: date | None = Query(None, description="Status as on this date"),
    settings: Settings = Depends(get_app_settings),
) -> TimelineResponse:
    act = _act_or_404(code)
    found = _find(_catalog_document(settings, act.document_id), section)
    standing = _standing(act, section, found.text if found else "", on)
    result = build_timeline(act.code, section, crosswalk=crosswalk_store(settings), catalog=_CachedCatalog(settings), on=on, standing=standing)
    return TimelineResponse(**result)
