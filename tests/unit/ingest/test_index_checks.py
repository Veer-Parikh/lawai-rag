from __future__ import annotations

import pytest

from bharat_law.ingest.index import is_part_of


@pytest.mark.parametrize(("found", "wanted", "expected"), [
    ("act:IEA:s65B", "act:IEA:s65B", True),
    ("act:IEA:s65B(5):expl1", "act:IEA:s65B", True),
    ("act:BNS:s103(2):prov1", "act:BNS:s103(2)", True),
    ("act:IPC:s300:exc1", "act:IPC:s300", True),
    ("act:IEA:s65A", "act:IEA:s65B", False),
    ("act:IEA:s65B", "act:IEA:s65", False),
    ("act:IPC:s304A", "act:IPC:s304", False),
    ("act:BNS:s103(1)", "act:BNS:s103(2)", False),
    ("act:BNS:s103(2)", "act:IPC:s103(2)", False),
    ("nothing", "act:IPC:s302", False),
])
def test_a_reference_is_met_by_the_provision_or_a_part_of_it(found, wanted, expected):
    assert is_part_of(found, wanted) is expected
