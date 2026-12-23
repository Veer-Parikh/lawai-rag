"""POST /search through the app; the pipeline itself is tested in tests/unit/retrieval."""
from __future__ import annotations

from bharat_law.retrieval.types import Candidate, Evidence, Gate, RetrievalResult

RESULT = RetrievalResult(
    candidates=[Candidate("c1", "p1", "act:IPC:s302", .99, "reranked", {"doc_id": "indiacode:IPC", "tier": "t0"})],
    evidence=[Evidence("act:IPC:s302", "Section 302", "Whoever commits murder", "indiacode:IPC", "india_code", "repealed",
                       .99, 3, notes=("Repealed on 2024-07-01 by BNS, section 358.",), passages=("internal",))],
    gate=Gate("HIGH", (), .99), timings_ms={"total": 12.5}, config_hash="abc", corpus_version="v1", reranked=True,
    lists={"dense": [Candidate("c1", "p1", "act:IPC:s302", .8, "dense", {"doc_id": "indiacode:IPC"})]})


class FakeRetriever:
    def __init__(self):
        self.plans = []

    async def retrieve(self, plan):
        self.plans.append(plan)
        return RESULT


def test_search_returns_evidence_verdict_and_timings(client):
    client.app.state.retriever = fake = FakeRetriever()
    body = client.post("/search", json={"query": "s. 302 IPC", "filters": {"act_codes": ["IPC"], "as_of": "2020-01-01"}})
    assert body.status_code == 200
    data = body.json()
    assert data["gate"] == {"tier": "HIGH", "reasons": [], "top_score": .99}
    assert data["evidence"][0]["anchor"] == "act:IPC:s302" and data["evidence"][0]["status"] == "repealed"
    assert "passages" not in data["evidence"][0]
    assert data["candidates"][0] == {"anchor": "act:IPC:s302", "doc_id": "indiacode:IPC", "score": .99, "stage": "reranked"}
    assert data["timings_ms"] == {"total": 12.5} and data["config_hash"] == "abc" and data["lists"] is None
    assert fake.plans[0].filters.act_codes == ("IPC",) and str(fake.plans[0].filters.as_of) == "2020-01-01"


def test_debug_adds_the_list_of_each_search(client):
    client.app.state.retriever = FakeRetriever()
    data = client.post("/search", json={"query": "murder", "debug": True}).json()
    assert data["lists"]["dense"][0]["score"] == .8


def test_bad_requests(client):
    for body in ({"query": "  "}, {"query": "x" * 2001}, {"query": "a", "filters": {"act": "IPC"}}, {}):
        assert client.post("/search", json=body).status_code == 422


def test_an_outage_is_a_503_with_a_reason(client):
    response = client.post("/search", json={"query": "murder"})  # the test settings point Qdrant at a dead port
    assert response.status_code == 503
    assert "Qdrant" in response.json()["detail"]
