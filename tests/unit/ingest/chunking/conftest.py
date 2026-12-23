from __future__ import annotations

import pytest

from bharat_law.core.config import Settings
from tests.unit.ingest.conftest import make_record


def words(texts):
    """Token counter for tests: one token per word."""
    return [len(t.split()) for t in texts]


@pytest.fixture
def count_tokens():
    return words


@pytest.fixture
def make_settings(tmp_path):
    def make(chunking=None, **flags) -> Settings:
        sizes = {"child_tokens": 30, "overlap_tokens": 6, "parent_tokens": 100, "statute_child_tokens": 40,
                 "baseline_tokens": 40, "baseline_overlap": 5, **(chunking or {})}
        return Settings(_env_file=None, paths={"data_dir": tmp_path, "state_dir": tmp_path / "state"},
                        chunking=sizes, flags={"chunking": flags})
    return make


@pytest.fixture
def bns():
    return make_record("indiacode:BNS", title="The Bharatiya Nyaya Sanhita, 2023")


@pytest.fixture
def judgment():
    return make_record("sc:2022_10_1_9", tier="t3", authority="judgment", doc_type="judgment", domain="other",
                       title="A versus B", court="Supreme Court of India", case_id="2022 INSC 1",
                       decision_date="2022-11-17", cited_sections=("act:BNS:s103(1)", "act:IPC:s302"))
