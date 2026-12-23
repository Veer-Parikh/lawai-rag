import json

import pytest
from pydantic import ValidationError

from bharat_law.core.config import Settings, config_hash, effective_config


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # no .env in cwd
    for key in [k for k in __import__("os").environ if k.startswith("BL_")]:
        monkeypatch.delenv(key)


def test_defaults_load_without_any_env():
    s = Settings()
    assert s.gemini.model == "gemini-2.5-flash" and s.gemini.api_key is None
    assert s.flags.retrieval.mode == "hybrid"
    assert s.flags.cache.semantic_threshold == 0.95
    assert s.flags.query.multi_query is False and s.flags.query.hyde is False


def test_nested_env_overrides_flags(monkeypatch):
    monkeypatch.setenv("BL_FLAGS__RETRIEVAL__MODE", "dense")
    monkeypatch.setenv("BL_FLAGS__CACHE__SEMANTIC", "false")
    s = Settings()
    assert s.flags.retrieval.mode == "dense" and s.flags.cache.semantic is False


def test_invalid_flag_value_is_rejected(monkeypatch):
    monkeypatch.setenv("BL_FLAGS__RETRIEVAL__MODE", "fuzzy")
    with pytest.raises(ValidationError):
        Settings()


def test_effective_config_never_contains_secrets(monkeypatch):
    monkeypatch.setenv("BL_GEMINI__API_KEY", "sk-secret-123")
    monkeypatch.setenv("BL_AUTH__ADMIN_PASSWORD", "pw-456")
    dumped = json.dumps(effective_config(Settings()))
    assert "sk-secret-123" not in dumped and "pw-456" not in dumped
    assert "flags" in effective_config(Settings())


def test_config_hash_changes_with_flags(monkeypatch):
    h1 = config_hash(Settings())
    monkeypatch.setenv("BL_FLAGS__RETRIEVAL__RERANK", "never")
    h2 = config_hash(Settings())
    assert len(h1) == 12 and h1 != h2


def test_blank_secret_counts_as_missing(monkeypatch):
    # A blank line such as `BL_GEMINI__API_KEY=` in .env must not count as a configured key.
    monkeypatch.setenv("BL_GEMINI__API_KEY", "")
    monkeypatch.setenv("BL_AUTH__ADMIN_PASSWORD", "   ")
    s = Settings()
    assert s.gemini.api_key is None and s.auth.admin_password is None


def test_config_hash_ignores_secrets(monkeypatch):
    h1 = config_hash(Settings())
    monkeypatch.setenv("BL_GEMINI__API_KEY", "sk-other")
    assert config_hash(Settings()) == h1


def test_sources_and_ingest_defaults():
    s = Settings(_env_file=None)
    assert s.sources.min_interval_s == 1.0 and s.sources.max_retries == 3
    assert "bharat" not in s.sources.user_agent.lower()
    assert s.paths.raw_dir == s.paths.data_dir / "raw"
    assert s.paths.normalized_dir == s.paths.data_dir / "normalized"
    assert s.paths.cache_dir == s.paths.data_dir / "cache"
    assert s.flags.ingest.ocr_fallback is True and s.flags.ingest.strip_boilerplate is True
    assert s.ingest.min_chars_per_page == 25


def test_chunking_and_index_defaults():
    s = Settings(_env_file=None)
    assert s.paths.chunks_dir == s.paths.data_dir / "chunks"
    assert s.paths.vectors_dir == s.paths.data_dir / "vectors"
    assert s.index.alias == "chunks" and s.index.max_chunks == 3_000_000
    assert s.chunking.child_tokens == 300 and s.chunking.overlap_tokens == 60


def test_overlap_must_be_smaller_than_the_chunk(monkeypatch):
    monkeypatch.setenv("BL_CHUNKING__CHILD_TOKENS", "50")
    with pytest.raises(ValidationError):
        Settings()
