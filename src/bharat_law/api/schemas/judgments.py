from __future__ import annotations

from datetime import date

from pydantic import BaseModel


class PassageOut(BaseModel):
    anchor: str  # after the id of the judgment: "p12", or "pg3" where the text has no number
    paragraph: int | None
    page: int
    headnote: bool
    text: str


class JudgmentOut(BaseModel):
    doc_id: str
    title: str
    court: str | None
    citation: str | None
    case_id: str | None
    decided_on: date | None
    judge: str | None
    cited_sections: list[str]
    source: str
    url: str
    file: str | None  # the name of the PDF where ``url`` is an archive of many
    licence: str
    retrieved_on: date
    unmarked_headnote: bool  # from the law report, but where the summary of its editors ends was not recognised
    passages: list[PassageOut]
