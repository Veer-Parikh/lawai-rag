"""The intent of everyday questions, with the real embedding model (downloaded the first time)."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from bharat_law.ingest.embedder import make_embedder
from bharat_law.query.entities import read_entities
from bharat_law.query.intent import IntentModel, by_rules, examples, settle
from bharat_law.query.normalize import clean
from bharat_law.retrieval.types import SearchFilters


@pytest.mark.network
@pytest.mark.parametrize(("name", "accuracy"), [("intents", .95), ("intents_everyday", .85)])
def test_intents(settings, name, accuracy):
    embedder = make_embedder(settings)
    model = IntentModel(examples(), embedder.embed_query)
    wrong = []
    cases = [json.loads(line) for line in Path(f"tests/fixtures/questions/{name}.jsonl").read_text(encoding="utf-8").splitlines()]
    for case in cases:
        text = clean(case["q"])
        intent = by_rules(read_entities(text, date(2026, 12, 22)), text, SearchFilters(), has_history=False)
        if intent is None:
            intent = settle(*model.classify(embedder.embed_query(text)), text, min_lead=settings.query.intent_lead,
                            scope_lead=settings.query.scope_lead)
        if intent != case["intent"]:
            wrong.append((case["q"], case["intent"], intent))
    assert not [w for w in wrong if w[2] == "out_of_scope"], "a legal question was refused"
    assert 1 - len(wrong) / len(cases) >= accuracy, wrong
