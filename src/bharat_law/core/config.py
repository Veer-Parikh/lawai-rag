"""Application settings.

Every tunable lives here. Values come from ``BL_``-prefixed environment variables (nested with ``__``,
e.g. ``BL_GEMINI__API_KEY``) or a ``.env`` file in the working directory. Library code receives a
``Settings`` object; it never reads ``os.environ`` itself.
"""
from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
from typing import Any, get_args

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from bharat_law.core.flags import Flags


def _blank_to_none(value: Any) -> Any:
    """Treat an empty or whitespace-only secret (``BL_X=`` in .env) as not configured."""
    if isinstance(value, str) and not value.strip():
        return None
    return value


class AppSettings(BaseModel):
    env: str = "dev"


class PathSettings(BaseModel):
    data_dir: Path = Path("data")
    state_dir: Path = Path("data/state")

    @property
    def raw_dir(self) -> Path:
        """Immutable downloads, one folder per tier (never overwritten)."""
        return self.data_dir / "raw"

    @property
    def normalized_dir(self) -> Path:
        """Page-mapped plain text written by the normaliser."""
        return self.data_dir / "normalized"

    @property
    def inbox_dir(self) -> Path:
        """Where the owner saves files downloaded by hand from manual-only sources."""
        return self.data_dir / "inbox"

    @property
    def chunks_dir(self) -> Path:
        """Parent/chunk stores, one SQLite file per corpus version."""
        return self.data_dir / "chunks"

    @property
    def vectors_dir(self) -> Path:
        """Dense vectors keyed by the hash of the embedded text, one SQLite file per model."""
        return self.data_dir / "vectors"

    @property
    def models_dir(self) -> Path:
        """Downloaded model files (pinned revisions)."""
        return self.data_dir / "models"

    @property
    def cache_dir(self) -> Path:
        """Short-lived caches (e.g. API listings); safe to delete."""
        return self.data_dir / "cache"


class SourcesSettings(BaseModel):
    """How the acquisition layer talks to outside sources (Phase 1)."""

    # Generic on purpose: no project name or anything that identifies the owner.
    user_agent: str = "research-crawler/1.0 (non-commercial legal research)"
    min_interval_s: float = Field(default=1.0, ge=0)  # between requests to one host
    timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    min_free_gb: float = Field(default=10.0, ge=0)  # a run stops before the disk drops below this
    http_cache_ttl_hours: float = Field(default=24.0, ge=0)
    sc_year_from: int = 1950
    sc_year_to: int | None = None
    t4_courts: list[str] = []
    t4_years: list[int] = []
    t4_criminal_only: bool = True  # criminal case types, and of those the judgments that cite a criminal Act
    watch_interval_hours: float = Field(default=0.0, ge=0)  # scheduled change-watch checks; 0 = admin-triggered only


class IngestSettings(BaseModel):
    normalize_workers: int = Field(default=6, ge=1)
    min_chars_per_page: int = Field(default=25, ge=0)  # fewer non-space characters = an empty page


class ChunkingSettings(BaseModel):
    """Chunk sizes in embedder tokens (Phase 2). Which strategy runs is a flag: ``Flags.chunking``."""

    child_tokens: int = Field(default=300, ge=1, le=480)
    overlap_tokens: int = Field(default=60, ge=0)
    parent_tokens: int = Field(default=1500, ge=100)
    statute_child_tokens: int = Field(default=400, ge=1, le=480)
    baseline_tokens: int = Field(default=400, ge=1, le=480)
    baseline_overlap: int = Field(default=50, ge=0)

    @model_validator(mode="after")
    def _overlap_below_size(self) -> ChunkingSettings:
        if self.overlap_tokens >= self.child_tokens or self.baseline_overlap >= self.baseline_tokens:
            raise ValueError("an overlap must be smaller than its chunk size")
        return self


class EmbedSettings(BaseModel):
    workers: int = Field(default=4, ge=1)  # processes with one ONNX thread each: fastest on a 4-core CPU
    batch_size: int = Field(default=8, ge=1)
    query_cache_size: int = Field(default=2048, ge=0)


class IndexSettings(BaseModel):
    corpus_version: str = Field(default="v1", pattern=r"^v\d+$")
    alias: str = "chunks"
    max_chunks: int = Field(default=3_000_000, ge=1)  # corpus cap (rule R8)
    upsert_batch: int = Field(default=256, ge=1)
    upsert_workers: int = Field(default=2, ge=1)
    hnsw_m: int = Field(default=32, ge=4)
    hnsw_ef_construct: int = Field(default=256, ge=4)
    timeout_s: int = Field(default=120, ge=1)  # bulk writes and index builds, not queries


class RetrievalSettings(BaseModel):
    """Sizes and limits of the search pipeline (Phase 4). Which techniques run is a flag: ``Flags.retrieval``."""

    per_search: int = Field(default=50, ge=1)  # results asked from each of dense and BM25
    candidates: int = Field(default=30, ge=1)  # kept after fusion and given to the reranker
    statute_candidates: int = Field(default=10, ge=0)  # sections of Acts with a place among them, each with its best chunk per search
    rerank_top: int = Field(default=8, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    dense_weight: float = Field(default=0.5, ge=0, le=1)  # weighted fusion only
    hnsw_ef: int = Field(default=256, ge=1)
    rescore: bool = True  # with a quantized index: put the best results in the right order with the original vectors
    oversampling: float = Field(default=2.0, ge=1)  # how many times ``per_search`` results are read again for that
    postfilter_factor: int = Field(default=5, ge=1)  # extra results fetched when filtering afterwards
    rerank_max_tokens: int = Field(default=256, ge=16, le=512)
    rerank_batch: int = Field(default=8, ge=1)
    skip_margin: float = Field(default=0.2, ge=0, le=1)  # lead of BM25's first result over its second
    skip_check: int = Field(default=3, ge=1)  # scored for the evidence gate even when reranking is skipped
    max_expansions: int = Field(default=3, ge=0)  # successors of repealed sections, in addition to ``max_evidence``; each brings at least one
    max_evidence: int = Field(default=5, ge=1)
    statute_evidence: int = Field(default=3, ge=0)  # of those, kept for sections of Acts; 1 when judgments are asked for
    cited_min: int = Field(default=2, ge=1)  # found documents that must name a section before it gets the place for it
    law_agreement: int = Field(default=3, ge=1)  # both searches agree on a section if it is among the first three of each
    max_per_document: int = Field(default=2, ge=1)  # passages of one judgment or report
    context_tokens: int = Field(default=2500, ge=100)
    threads: int = Field(default=4, ge=1)  # per model call


class QuerySettings(BaseModel):
    """Query understanding (Phase 5). Which techniques run is a flag: ``Flags.query``."""

    intent_lead: float = Field(default=0.03, ge=0, le=1)  # over the second intent, before the search is narrowed
    scope_lead: float = Field(default=0.05, ge=0, le=1)  # ... before a question is refused as out of scope
    model: str | None = None  # for rewriting; None: ``gemini.model``
    thinking_tokens: int | None = Field(default=0, ge=0)  # see AnswerSettings
    llm_timeout_s: float = Field(default=15.0, gt=0)  # a user is waiting: far below the timeout of a batch call
    rewrites: int = Field(default=3, ge=1, le=5)  # multi-query
    session_turns: int = Field(default=3, ge=1)  # earlier questions a follow-up may refer to
    session_ttl_s: float = Field(default=1800.0, gt=0)
    max_sessions: int = Field(default=1000, ge=1)


class AnswerSettings(BaseModel):
    """Writing the answer (Phase 7)."""

    prompt: str = "v1"  # a version of generation/prompts.py
    model: str | None = None  # None: ``gemini.model``
    temperature: float = Field(default=0.1, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=64)  # an answer has up to 250 words; at this limit it counts as unfinished
    thinking_tokens: int | None = Field(default=0, ge=0)  # 0: the model does not think first, which took seconds; None: it decides (needed for 2.5 Pro)
    second_look_tokens: int = Field(default=512, ge=1)  # for thinking, when the model said without it that the sources do not answer
    first_token_s: float = Field(default=15.0, gt=0)  # the user has the sources by then; after that an error is better than waiting
    total_s: float = Field(default=45.0, gt=0)


class GeminiSettings(BaseModel):
    api_key: SecretStr | None = None
    model: str = "gemini-2.5-flash"
    judge_model: str = "gemini-2.5-flash"
    rpm: int = 10
    rpd: int = 200
    cache_path: Path = Path("data/state/llm_cache.sqlite3")
    timeout_s: float = Field(default=60.0, gt=0)  # per request; a timeout is retried like a 429
    api_attempts: int = Field(default=2, ge=1, le=5)  # while a user waits; a batch makes five
    api_wait_s: float = Field(default=5.0, ge=0)  # a user waits at most so long for a free place within ``rpm``

    _blank_key = field_validator("api_key", mode="before")(_blank_to_none)


class QdrantSettings(BaseModel):
    url: str = "http://127.0.0.1:6333"
    grpc_port: int = 6334
    prefer_grpc: bool = True
    timeout_s: float = 2.0


class RedisSettings(BaseModel):
    url: str = "redis://127.0.0.1:6379/0"
    max_connections: int = 20
    timeout_s: float = Field(default=0.5, gt=0)  # a cache that takes longer than this does not help


class CacheSettings(BaseModel):
    """How long answers are kept (Phase 6). Which layers run is a flag: ``Flags.cache``."""

    ttl_s: int = Field(default=86_400, ge=1)  # results, and the questions that lead to them
    vector_ttl_s: int = Field(default=604_800, ge=1)  # vectors of questions depend on the model only
    pause_s: float = Field(default=10.0, ge=0)  # after an outage Redis is left alone for so long


class TracingSettings(BaseModel):
    enabled: bool = True
    otlp_endpoint: str = "http://127.0.0.1:4317"
    service_name: str = "bharat-law-api"


class AuthSettings(BaseModel):
    secret: SecretStr | None = None
    admin_password: SecretStr | None = None
    admin_api_key: SecretStr | None = None
    token_ttl_hours: int = 12
    demo_login_enabled: bool = True

    _blank_secrets = field_validator("secret", "admin_password", "admin_api_key", mode="before")(_blank_to_none)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BL_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app: AppSettings = AppSettings()
    paths: PathSettings = PathSettings()
    gemini: GeminiSettings = GeminiSettings()
    qdrant: QdrantSettings = QdrantSettings()
    redis: RedisSettings = RedisSettings()
    tracing: TracingSettings = TracingSettings()
    auth: AuthSettings = AuthSettings()
    sources: SourcesSettings = SourcesSettings()
    ingest: IngestSettings = IngestSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    embed: EmbedSettings = EmbedSettings()
    index: IndexSettings = IndexSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    query: QuerySettings = QuerySettings()
    answer: AnswerSettings = AnswerSettings()
    cache: CacheSettings = CacheSettings()
    cors_origins: list[str] = ["http://localhost:3000"]
    flags: Flags = Flags()


@functools.cache
def get_settings() -> Settings:
    return Settings()


def _is_secret(annotation: Any) -> bool:
    return annotation is SecretStr or SecretStr in get_args(annotation)


def _secret_exclusions(model: BaseModel) -> dict[str, Any]:
    exclude: dict[str, Any] = {}
    for name, field in type(model).model_fields.items():
        if _is_secret(field.annotation):
            exclude[name] = True
            continue
        value = getattr(model, name)
        if isinstance(value, BaseModel):
            nested = _secret_exclusions(value)
            if nested:
                exclude[name] = nested
    return exclude


def effective_config(s: Settings) -> dict[str, Any]:
    """The settings as plain JSON data, with every secret field removed (safe for traces and reports)."""
    return s.model_dump(mode="json", exclude=_secret_exclusions(s))


def config_hash(s: Settings) -> str:
    """Short, stable fingerprint of the effective (secret-free) configuration."""
    payload = json.dumps(effective_config(s), sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
