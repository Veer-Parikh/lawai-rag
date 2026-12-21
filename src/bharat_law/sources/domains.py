"""Assign a coarse legal domain to an Act, for metadata pre-filtering (Phase 4).

A keyword map over the title is checked first (in the order below, so "criminal procedure" wins over
"procedure"), then the administering ministry or department, then ``other``.
"""
from __future__ import annotations

import re

DOMAINS: tuple[str, ...] = (
    "criminal", "constitutional", "civil_procedure", "family", "property", "commercial", "corporate", "tax",
    "labour", "banking_finance", "environment", "intellectual_property", "administrative", "other",
)

_TITLE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("criminal", ("penal", "criminal", "narcotic", "psychotropic", "arms", "explosive", "explosives", "corruption",
                  "terrorism", "terrorist", "unlawful activities", "money-laundering", "money laundering",
                  "offences", "atrocities", "dowry", "immoral traffic", "official secrets", "probation of offenders",
                  "prisoners", "prisons", "extradition", "juvenile justice", "nyaya", "nagarik suraksha", "sakshya")),
    ("constitutional", ("constitution",)),
    ("civil_procedure", ("civil procedure", "limitation", "specific relief", "court fees", "suits valuation")),
    ("family", ("marriage", "divorce", "adoption", "adoptions", "guardian", "guardians", "guardianship", "succession",
                "domestic violence", "maintenance and welfare")),
    ("property", ("transfer of property", "registration", "easements", "land acquisition", "real estate", "rent")),
    ("corporate", ("companies", "limited liability partnership", "insolvency", "bankruptcy")),
    ("banking_finance", ("banking", "bank", "reserve bank", "securities", "insurance", "negotiable instruments",
                         "securitisation", "recovery of debts", "chit funds")),
    ("commercial", ("contract", "sale of goods", "partnership", "arbitration", "consumer protection",
                    "competition", "carriage")),
    ("tax", ("tax", "income-tax", "customs", "excise", "goods and services", "stamp")),
    ("labour", ("industrial disputes", "wages", "factories", "workmen", "employees", "labour", "gratuity",
                "bonus", "trade unions", "maternity benefit")),
    ("environment", ("environment", "forest", "wild life", "wildlife", "pollution", "biological diversity")),
    ("intellectual_property", ("patents", "trade marks", "copyright", "designs", "geographical indications")),
    ("administrative", ("right to information", "administrative tribunals", "lokpal", "commissions of inquiry",
                        "official languages", "public servants")),
)

_MINISTRY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("banking_finance", ("financial services",)),
    ("tax", ("revenue", "ministry of finance")),
    ("labour", ("labour",)),
    ("corporate", ("corporate affairs",)),
    ("criminal", ("home affairs",)),
    ("environment", ("environment",)),
    ("commercial", ("commerce", "consumer affairs")),
    ("administrative", ("personnel", "public grievances")),
    ("family", ("women and child",)),
)


def _compile(table: tuple[tuple[str, tuple[str, ...]], ...]) -> list[tuple[str, re.Pattern[str]]]:
    return [(domain, re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b")) for domain, words in table]


_TITLE_RE = _compile(_TITLE_KEYWORDS)
_MINISTRY_RE = _compile(_MINISTRY_KEYWORDS)


def assign_domain(*, title: str, ministry: str | None, department: str | None) -> str:
    text = title.lower()
    for domain, pattern in _TITLE_RE:
        if pattern.search(text):
            return domain
    administering = " ".join(filter(None, (department, ministry))).lower()
    for domain, pattern in _MINISTRY_RE:
        if administering and pattern.search(administering):
            return domain
    return "other"
