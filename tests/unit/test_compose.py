"""The local stack has no auth (Redis) and default logins (Grafana): it must only listen on this machine."""
from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "infra" / "docker-compose.yml"


def test_every_published_port_binds_to_localhost_only():
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    published = [(name, str(port)) for name, service in services.items() for port in service.get("ports", [])]
    assert published, "expected the stack to publish ports"
    assert [p for p in published if not p[1].startswith("127.0.0.1:")] == []


def test_redis_keeps_nothing_on_disk_and_forgets_the_oldest_when_it_is_full():
    command = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]["redis"]["command"]
    options = dict(zip(command[1::2], command[2::2], strict=True))
    assert options == {"--save": "", "--appendonly": "no", "--maxmemory": "256mb", "--maxmemory-policy": "allkeys-lru"}


def test_the_second_qdrant_is_the_same_version_with_nothing_shared():
    """The index study builds its collections there (`benchmarks/ann`). It only starts when it is asked for."""
    from bharat_law.benchmarks.ann.qdrant_sweep import GRPC_PORT, URL

    stack = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))
    live, bench = stack["services"]["qdrant"], stack["services"]["qdrant-bench"]
    assert bench["image"] == live["image"]
    assert bench["profiles"] == ["bench"]
    assert "profiles" not in live
    assert bench["ports"] == [f"{URL.removeprefix('http://')}:6333", f"127.0.0.1:{GRPC_PORT}:6334"]
    assert bench["volumes"] == ["qdrant_bench:/qdrant/storage"]
    assert "qdrant_bench" in stack["volumes"]
    assert (bench["mem_limit"], bench["restart"]) == ("8g", "no")


def test_default_service_urls_use_ipv4_loopback():
    # The stack listens on 127.0.0.1 only. "localhost" resolves to ::1 first on Windows, which is refused
    # after ~2 s, longer than the health probe waits.
    from urllib.parse import urlparse

    from bharat_law.core.config import Settings

    settings = Settings(_env_file=None)
    hosts = {urlparse(u).hostname for u in (settings.qdrant.url, settings.redis.url, settings.tracing.otlp_endpoint)}
    assert hosts == {"127.0.0.1"}
