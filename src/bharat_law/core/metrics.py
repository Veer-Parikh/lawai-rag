"""Prometheus metrics shared by every pipeline stage (scraped from GET /metrics)."""
from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest

REGISTRY = CollectorRegistry()

STAGE_SECONDS = Histogram(
    "bl_stage_seconds",
    "Pipeline stage latency",
    ["stage"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
    registry=REGISTRY,
)

STAGE_ERRORS = Counter("bl_stage_errors_total", "Pipeline stage errors", ["stage"], registry=REGISTRY)

INGEST_DOCUMENTS = Counter(
    "bl_ingest_documents_total",
    "Documents handled by the ingestion stages",
    ["tier", "stage", "status"],
    registry=REGISTRY,
)


INGEST_VECTORS = Counter("bl_ingest_vectors_total", "Dense vectors computed or reused", ["result"], registry=REGISTRY)
INDEX_POINTS = Counter("bl_index_points_total", "Points upserted into Qdrant", ["tier"], registry=REGISTRY)
INDEX_SECONDS = Histogram(
    "bl_index_seconds",
    "Duration of the indexing steps",
    ["step"],
    buckets=(1, 5, 15, 60, 300, 900, 3600, 14400),
    registry=REGISTRY,
)


CACHE_REQUESTS = Counter("bl_cache_requests_total", "Cache lookups (hit, miss, error) and failed writes (not_stored)", ["layer", "result"], registry=REGISTRY)
CACHE_HIT_SECONDS = Histogram(
    "bl_cache_hit_seconds",
    "From the question to a stored answer",
    ["layer"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1),
    registry=REGISTRY,
)


GUARDRAIL_TRIGGERS = Counter("bl_guardrail_triggers_total", "What a guardrail found, in the question (input) or in the answer (output)", ["stage", "kind"],
                             registry=REGISTRY)

ANSWERS = Counter("bl_answers_total", "Questions to /chat: how they ended (answered, abstained, clarify, refused, withheld, error, left) and who wrote the answer",
                  ["state", "source"], registry=REGISTRY)
SECOND_LOOKS = Counter("bl_second_looks_total", "Questions that the model declined and was asked once more: how that ended (answered, abstained, withheld, failed)",
                       ["result"], registry=REGISTRY)
ANSWER_ERRORS = Counter("bl_answer_errors_total", "Answers that ended in an error event", ["kind"], registry=REGISTRY)
ANSWER_SECONDS = Histogram(
    "bl_answer_seconds",
    "From the question to the first word (first_token) and to the checked answer (total)",
    ["part", "source"],
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 20, 45),
    registry=REGISTRY,
)
FEEDBACK = Counter("bl_feedback_total", "What researchers say about answers", ["kind"], registry=REGISTRY)
LLM_TOKENS = Counter("bl_llm_tokens_total", "Tokens sent to the language model and received from it", ["kind"], registry=REGISTRY)  # input, output, thinking


def render_metrics() -> tuple[bytes, str]:
    """Body and content type for the Prometheus scrape endpoint."""
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
