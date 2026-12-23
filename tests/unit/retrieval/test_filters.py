from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from bharat_law.core.config import Settings
from bharat_law.query.types import plan_from_text
from bharat_law.retrieval.filters import build_filter, matches
from bharat_law.retrieval.types import SearchFilters, provision_of

BNS = {"tier": "t0", "act_code": "BNS", "section": "103", "authority": "gazette", "doc_type": "act",
       "domain": "criminal", "effective_from": "2024-07-01"}
IPC = {**BNS, "act_code": "IPC", "section": "302", "effective_from": "1862-01-01", "effective_to": "2024-07-01"}
IPC_498A = {"tier": "t0", "act_code": "IPC", "section": "498A", "inserted_later": True, "effective_to": "2024-07-01"}
BNS_106_2 = {"tier": "t0", "act_code": "BNS", "section": "106", "not_in_force": True}
REASONS = {"tier": "t0", "act_code": "BNS"}
JUDGMENT = {"tier": "t3", "authority": "judgment", "court": "Supreme Court of India", "year": 1998,
            "cited_sections": ["act:IPC:s302", "act:IPC:s34"]}
CONSTITUTION = {"tier": "t1", "act_code": "COI", "section": "21", "text_as_of": "2026-12-22"}


def on(day: str) -> SearchFilters:
    return SearchFilters(as_of=date.fromisoformat(day))


def test_no_filters_means_no_qdrant_filter():
    assert build_filter(SearchFilters()) is None
    assert matches(BNS, SearchFilters())


@pytest.mark.parametrize(("payload", "field", "value", "other"), [
    (BNS, "tiers", "t0", "t3"),
    (BNS, "authorities", "gazette", "india_code"),
    (BNS, "doc_types", "act", "judgment"),
    (BNS, "domains", "criminal", "tax"),
    (BNS, "act_codes", "BNS", "IPC"),
    (BNS, "sections", "103", "104"),
    (JUDGMENT, "courts", "Supreme Court of India", "High Court of Delhi"),
    (JUDGMENT, "cited_sections", "act:IPC:s34", "act:IPC:s304"),
])
def test_keyword_fields(payload, field, value, other):
    assert matches(payload, SearchFilters(**{field: (value,)}))
    assert matches(payload, SearchFilters(**{field: (other, value)}))  # any of them
    assert not matches(payload, SearchFilters(**{field: (other,)}))
    assert not matches({}, SearchFilters(**{field: (value,)}))  # a missing field never matches
    assert build_filter(SearchFilters(**{field: (value,)})) is not None


def test_year_range_is_inclusive():
    assert matches(JUDGMENT, SearchFilters(year_from=1998, year_to=1998))
    assert not matches(JUDGMENT, SearchFilters(year_from=1999))
    assert not matches(JUDGMENT, SearchFilters(year_to=1997))
    assert not matches(BNS, SearchFilters(year_from=1950))


def test_the_new_law_starts_on_the_day_the_old_law_ends():
    assert matches(BNS, on("2024-07-01")) and not matches(BNS, on("2024-06-30"))
    assert matches(IPC, on("2024-06-30")) and not matches(IPC, on("2024-07-01"))


def test_a_provision_that_never_commenced_is_not_found_for_any_date():
    assert not matches(BNS_106_2, on("2025-01-01"))
    assert matches(BNS_106_2, SearchFilters())  # without a date it is found, and labelled later


def test_a_later_insertion_is_found_while_its_act_was_in_force():
    assert matches(IPC_498A, on("2020-01-01"))
    assert not matches(IPC_498A, on("2024-07-01"))


def test_undated_text_of_a_dated_act_is_not_found_for_a_date():
    assert not matches(REASONS, on("2025-01-01"))


def test_a_date_does_not_hide_judgments_or_acts_without_a_history():
    assert matches(JUDGMENT, on("2020-01-01"))
    assert matches(CONSTITUTION, on("2020-01-01"))


def test_unknown_filter_names_are_refused():
    with pytest.raises(ValidationError):
        SearchFilters(act="IPC")


def test_weighted_fusion_cannot_run_on_the_server():
    with pytest.raises(ValidationError, match="weighted"):
        Settings(_env_file=None, flags={"retrieval": {"fusion": "weighted", "fusion_location": "server"}})


def test_plan_from_text_finds_the_cited_provisions_and_hides_the_question():
    plan = plan_from_text("  Is s. 302 IPC bailable? ")
    assert plan.text == "Is s. 302 IPC bailable?"
    assert plan.cited == ("act:IPC:s302",)
    assert len(plan.raw_hash) == 64
    assert "bailable" not in repr(plan) and "IPC" not in repr(plan)
    with pytest.raises(ValueError):
        plan_from_text("   ")


@pytest.mark.parametrize(("anchor", "provision"), [
    ("act:BNS:s103(2):prov1", "act:BNS:s103"), ("act:IEA:s65B(4)", "act:IEA:s65B"), ("act:COI:a21", "act:COI:a21"),
    ("act:CrPC:sch:pg244", None), ("sc:2025_9_1239_1254:p9", None), ("act:BNS:preamble", None),
])
def test_provision_of(anchor, provision):
    assert provision_of(anchor) == provision


def test_act_codes_are_read_in_any_case():
    assert SearchFilters(act_codes=("ipc", "crpc", "coi", "it-act-2000")).act_codes == ("IPC", "CrPC", "COI", "it-act-2000")
