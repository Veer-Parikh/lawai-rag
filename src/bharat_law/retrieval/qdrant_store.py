"""The Qdrant side of the index: collection schema, points, and the two vector fields every point carries.

``dense`` is the embedding (cosine, HNSW). ``bm25`` is a sparse vector that Qdrant computes itself from the text we send
(term frequencies on write, IDF at query time). Documents and queries must go through :func:`bm25_document`, so both get
the same normalisation and options.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from bharat_law.core.config import Settings
from bharat_law.core.logging import get_logger
from bharat_law.ingest.embedder import model_spec
from bharat_law.ingest.legal_text import bm25_text
from bharat_law.ingest.models import Chunk

logger = get_logger(__name__)

DENSE = "dense"
BM25 = "bm25"
_BM25_MODEL = "qdrant/bm25"
_BM25_OPTIONS: dict[str, Any] = {"language": "english", "avg_len": 200.0}  # avg_len: words per chunk, roughly

_KEYWORD_FIELDS = ("tier", "authority", "doc_type", "domain", "act_code", "section", "court", "kind", "cited_sections")
_DEFERRED = 0  # indexing_threshold 0 = never build HNSW
_INDEXING_THRESHOLD_KB = 10_000
_BUILD_GRAPHS = models.OptimizersConfigDiff(indexing_threshold=_INDEXING_THRESHOLD_KB)
_FLOAT_BYTES = 4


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


def quantization_config(kind: str) -> Any | None:
    """The small copy of the vectors that a search compares. It stays in memory; that is said, because by default it lies where the originals lie."""
    memory = models.Memory.PINNED
    match kind:
        case "none":
            return None
        case "int8":
            return models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, quantile=0.99, memory=memory))
        case "turbo4":
            return models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig(bits=models.TurboQuantBitSize.BITS4, memory=memory))
        case "binary":
            return models.BinaryQuantization(binary=models.BinaryQuantizationConfig(encoding=models.BinaryQuantizationEncoding.ONE_BIT, memory=memory))
    raise ValueError(f"unknown quantization {kind!r}")


def originals_memory(kind: str) -> models.Memory:
    """With a small copy the originals are read only to put the best results in order; without one every search compares them."""
    return models.Memory.CACHED if kind == "none" else models.Memory.COLD


def search_params(settings: Settings) -> models.SearchParams:
    """What to do with a quantized copy is always said: by default Qdrant uses one that is there, and rescores binary ones only."""
    wanted = settings.retrieval
    if settings.flags.index.quantization == "none":
        quantized = models.QuantizationSearchParams(ignore=True)
    else:
        quantized = models.QuantizationSearchParams(rescore=wanted.rescore, oversampling=wanted.oversampling if wanted.rescore else None)
    return models.SearchParams(hnsw_ef=wanted.hnsw_ef, quantization=quantized)


def create_collection(client: QdrantClient, name: str, settings: Settings) -> None:
    """Create an empty collection with HNSW construction deferred.

    The payload indexes come first: Qdrant adds filter-aware links to the HNSW graph only for fields that are indexed
    when the graph is built.
    """
    spec = model_spec(settings.flags.embedder.model)
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=spec.dim, distance=models.Distance.COSINE,
                                                   memory=originals_memory(settings.flags.index.quantization))},
        sparse_vectors_config={BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        hnsw_config=models.HnswConfigDiff(m=settings.index.hnsw_m, ef_construct=settings.index.hnsw_ef_construct),
        quantization_config=quantization_config(settings.flags.index.quantization),
        optimizers_config=models.OptimizersConfigDiff(indexing_threshold=_DEFERRED),
        payload=models.PayloadStorageParams(memory=models.Memory.COLD),
        metadata={"embedder": spec.name, "embedder_revision": spec.revision},
    )
    ensure_payload_indexes(client, name)


def _plain(config: Any | None) -> Any:
    """To compare what was sent with what comes back: Qdrant keeps numbers with 32 bits, and gRPC shows it (0.9900000095367432)."""
    return config and json.loads(config.model_dump_json(exclude_none=True), parse_float=lambda text: float(np.float32(text)))


def apply_index_config(client: QdrantClient, name: str, settings: Settings) -> bool:
    """Bring graph, quantization and placement of an existing collection into line with the settings. Returns whether anything had to change.

    Qdrant then rebuilds one segment after the other, is ``yellow`` until the last one is ready, and answers from the old ones meanwhile.
    """
    kind = settings.flags.index.quantization
    graph, copy, originals = (settings.index.hnsw_m, settings.index.hnsw_ef_construct), quantization_config(kind), originals_memory(kind)
    config = client.get_collection(name).config
    vectors, there = config.params.vectors, config.quantization_config
    assert isinstance(vectors, dict)  # ours have names
    now = ((config.hnsw_config.m, config.hnsw_config.ef_construct), _plain(there), vectors[DENSE].memory)
    if now == (graph, _plain(copy), originals):
        return False
    logger.warning("%s follows the settings now: graph %s, copy %s, originals %s; it was %s, %s, %s. Qdrant rebuilds its segments", name, graph, _plain(copy), originals, *now)
    client.update_collection(name, hnsw_config=models.HnswConfigDiff(m=graph[0], ef_construct=graph[1]),
                             quantization_config=copy or models.Disabled.DISABLED,  # left out, the old copy would stay
                             vectors_config={DENSE: models.VectorParamsDiff(memory=originals)},
                             optimizers_config=_BUILD_GRAPHS)  # in the same call: if building is off, the new segments get no graph
    return True


def index_state(info: models.CollectionInfo) -> str:
    """Names the index that answers now. Another graph or copy finds other neighbours, and while Qdrant builds it (``yellow``) the old one still answers."""
    config = info.config
    return json.dumps([info.status.value, config.hnsw_config.m, config.hnsw_config.ef_construct, _plain(config.quantization_config)])


def dense_in_graph(info: models.CollectionInfo, points: int) -> int:
    """How many dense vectors are in a graph. Qdrant also counts the sparse ones (BM25), and those always have their index."""
    return (info.indexed_vectors_count or 0) - points * len(info.config.params.sparse_vectors or ())


def has_graph(info: models.CollectionInfo, points: int) -> bool:
    """Whether only small segments are without one; Qdrant compares those completely. The status does not say it: ``green`` means that nothing is left to do."""
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)  # ours have names
    small = _INDEXING_THRESHOLD_KB * 1024 // (vectors[DENSE].size * _FLOAT_BYTES)
    return points - dense_in_graph(info, points) <= info.segments_count * small


def ensure_payload_indexes(client: QdrantClient, name: str) -> None:
    """Also completes a collection whose creation was cut short; an index that exists is left alone."""
    fields = list(payload_schema().items())
    for position, (field, schema) in enumerate(fields, start=1):  # applied in order, so waiting for the last is enough
        client.create_payload_index(name, field, field_schema=schema, wait=position == len(fields))


def defer_indexing(client: QdrantClient, name: str) -> None:
    """Until `enable_indexing`: what arrives gets no graph, and a search compares all of it."""
    client.update_collection(name, optimizers_config=models.OptimizersConfigDiff(indexing_threshold=_DEFERRED))


def enable_indexing(client: QdrantClient, name: str) -> None:
    """Any change, also one that changes nothing, wakes a Qdrant that waits after a restart."""
    client.update_collection(name, optimizers_config=_BUILD_GRAPHS)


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
