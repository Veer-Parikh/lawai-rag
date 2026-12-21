# ADR-0003: Qdrant (local, Docker) replaces Pinecone; laptop-only infrastructure

- **Status:** Accepted
- **Date:** 2026-12-21
- **Deciders:** Project owner, with Claude Opus 5.5 as builder
- **Supersedes:** the Pinecone parts of `skills/decisions.md` 2026-10-19 "Hybrid BM25 + HNSW retrieval"
- **Related:** [Revamp spec §4–§5.6](../superpowers/specs/2026-12-21-rag-learning-revamp-design.md), closes O3 and O4 in [open-decisions.md](open-decisions.md)

## Context

The owner chose laptop-only operation (no hosted deployment) and wants to learn HNSW parameters,
quantization, pre-filtering and hybrid search hands-on. Pinecone Serverless hides HNSW, quantization and
the sparse index behind a managed API, and needs a network round trip per query.

## Options considered

| Option | Pros | Cons |
| --- | --- | --- |
| Keep Pinecone | Already wired | Hidden index internals; network latency; paid tiers for scale |
| Qdrant in Docker | Exposes `m`, `ef_construct`, `hnsw_ef`; int8/binary/product quantization; payload indexes with pre-filtering; dense + sparse (BM25 with IDF) named vectors; RRF fusion; collection aliases | One more container to run |
| FAISS only | Fastest library; every ANN family | No filtering, payloads, sparse vectors or server; good for benchmarks only |

## Decision

- **Qdrant** (pinned image, ≥ v1.15.3 for server-side BM25) is the vector store. FAISS is used only in the
  Phase 3 ANN benchmarks.
- **Redis** (persistence disabled) holds caches.
- **OpenTelemetry → Jaeger** for traces; **Prometheus → Grafana** for metrics (closes O4).
- All of it runs from [`infra/docker-compose.yml`](../../infra/docker-compose.yml); Render and Pinecone are retired.
- Retrieval stays behind an interface (rule R9): handlers never touch Qdrant response objects.

## Consequences

- `PINECONE_*` settings are gone; the new settings are `BL_QDRANT__*` and `BL_REDIS__*`.
- The API must start and serve the legal catalog when Qdrant or Redis is down (`/health` reports it).
- Phase 2 builds the Qdrant collection schema; Phase 3 measures HNSW and quantization settings.
