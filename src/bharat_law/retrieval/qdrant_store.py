"""The Qdrant side of the index: collection schema, points, and the two vector fields every point carries.

``dense`` is the embedding (cosine, HNSW). ``bm25`` is a sparse vector that Qdrant computes itself from the text we send
(term frequencies on write, IDF at query time). Documents and queries must go through :func:`bm25_document`, so both get
the same normalisation and options.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from bharat_law.core.config import Settings
from bharat_law.ingest.embedder import model_spec
from bharat_law.ingest.legal_text import bm25_text
from bharat_law.ingest.models import Chunk

DENSE = "dense"
BM25 = "bm25"
_BM25_MODEL = "qdrant/bm25"
_BM25_OPTIONS: dict[str, Any] = {"language": "english", "avg_len": 200.0}  # avg_len: words per chunk, roughly

_KEYWORD_FIELDS = ("tier", "authority", "doc_type", "domain", "act_code", "section", "court", "kind", "cited_sections")
_DEFERRED = 0  # indexing_threshold 0 = never build HNSW
_INDEXING_THRESHOLD_KB = 10_000


def make_sync_client(settings: Settings) -> QdrantClient:
    """A blocking client with a long timeout for bulk work; the API uses the pooled async one.

    ``cloud_inference`` means "the server does the inference", which is where BM25 runs in our own container too. Without
    it the client passes every text through one buffer that is not thread-safe, and parallel uploads swap texts.
    """
    return QdrantClient(url=settings.qdrant.url, grpc_port=settings.qdrant.grpc_port,
                        prefer_grpc=settings.qdrant.prefer_grpc, timeout=settings.index.timeout_s,
                        check_compatibility=False, cloud_inference=True)


def collection_name(settings: Settings, corpus_version: str | None = None) -> str:
    return f"{settings.index.alias}_{corpus_version or settings.index.corpus_version}"


def bm25_document(text: str, anchor: str | None = None) -> models.Document:
    """``anchor`` only for a stored chunk, never for a query."""
    return models.Document(text=bm25_text(text, anchor), model=_BM25_MODEL, options=dict(_BM25_OPTIONS))


def payload_schema() -> dict[str, Any]:
    keyword = models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD)
    return {
        **{name: keyword for name in _KEYWORD_FIELDS},
        # only used to replace a document's points: no graph links needed
        "doc_id": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, enable_hnsw=False),
        "year": models.PayloadSchemaType.INTEGER,
        "effective_from": models.PayloadSchemaType.DATETIME,
        "effective_to": models.PayloadSchemaType.DATETIME,
    }


def create_collection(client: QdrantClient, name: str, settings: Settings) -> None:
    """Create an empty collection with HNSW construction deferred.

    The payload indexes come first: Qdrant adds filter-aware links to the HNSW graph only for fields that are indexed
    when the graph is built.
    """
    spec = model_spec(settings.flags.embedder.model)
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=spec.dim, distance=models.Distance.COSINE,
                                                   memory=models.Memory.COLD)},
        sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        hnsw_config=models.HnswConfigDiff(m=settings.index.hnsw_m, ef_construct=settings.index.hnsw_ef_construct),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=_DEFERRED),
        payload=models.PayloadStorageParams(memory=models.Memory.COLD),
        metadata={"embedder": spec.name, "embedder_revision": spec.revision},
    )
    ensure_payload_indexes(client, name)


def ensure_payload_indexes(client: QdrantClient, name: str) -> None:
    """Also completes a collection whose creation was cut short; an index that exists is left alone."""
    fields = list(payload_schema().items())
    for position, (field, schema) in enumerate(fields, start=1):  # applied in order, so waiting for the last is enough
        client.create_payload_index(name, field, field_schema=schema, wait=position == len(fields))


def enable_indexing(client: QdrantClient, name: str) -> None:
    client.update_collection(
        name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=_INDEXING_THRESHOLD_KB))


def embedder_id(settings: Settings) -> str:
    spec = model_spec(settings.flags.embedder.model)
    return f"{spec.name}@{spec.revision}"


def collection_embedder(client: QdrantClient, name: str) -> str:
    metadata = client.get_collection(name).config.metadata or {}
    return f"{metadata.get('embedder')}@{metadata.get('embedder_revision')}"


def alias_target(client: QdrantClient, alias: str) -> str | None:
    return next((a.collection_name for a in client.get_aliases().aliases if a.alias_name == alias), None)


def point_payload(chunk: Chunk) -> dict[str, Any]:
    """No text: Qdrant finds chunk ids, SQLite holds what they say."""
    return {**chunk.payload, "doc_id": chunk.doc_id, "parent_id": chunk.parent_id, "anchor": chunk.anchor,
            "kind": chunk.kind, "chunker": chunk.chunker}


def to_point(chunk: Chunk, vector: np.ndarray) -> models.PointStruct:
    return models.PointStruct(id=chunk.chunk_id, payload=point_payload(chunk),
                              vector={DENSE: vector.tolist(), BM25: bm25_document(chunk.embed_text, chunk.anchor)})


def delete_documents(client: QdrantClient, name: str, doc_ids: Sequence[str]) -> None:
    client.delete(name, points_selector=models.FilterSelector(filter=models.Filter(
        must=[models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(doc_ids)))])), wait=True)


def point_alias(client: QdrantClient, alias: str, name: str) -> None:
    """Point the alias at a collection in one atomic step, so searches never see a gap."""
    operations: list[Any] = []
    if alias_target(client, alias):
        operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
    operations.append(models.CreateAliasOperation(
        create_alias=models.CreateAlias(collection_name=name, alias_name=alias)))
    client.update_collection_aliases(change_aliases_operations=operations)
