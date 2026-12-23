from __future__ import annotations

import threading
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app.config import settings
from app.models import RetrievedChunk





_memory_client: QdrantClient | None = None
_memory_lock = threading.Lock()


def get_client() -> QdrantClient:
    """Qdrant server, or one shared in-process store when QDRANT_URL=":memory:"."""
    global _memory_client
    if settings.qdrant_url != ":memory:":
        return QdrantClient(url=settings.qdrant_url, timeout=30)
    with _memory_lock:
        if _memory_client is None:
            _memory_client = QdrantClient(location=":memory:")
    return _memory_client

def ensure_collection() -> None:
    client = get_client()
    existing = {c.name for c in client.get_collections().collections}

    if settings.qdrant_collection not in existing:
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=settings.embedding_dim, distance=Distance.COSINE),
        )
        return

    info = client.get_collection(settings.qdrant_collection)
    size = getattr(info.config.params.vectors, "size", None)
    if size is not None and size != settings.embedding_dim:
        raise RuntimeError(
            f"Qdrant collection '{settings.qdrant_collection}' has {size}-dim vectors but "
            f"EMBEDDING_DIM={settings.embedding_dim}. You changed embedding models: delete the "
            "collection (or set a new QDRANT_COLLECTION) and re-run the seed."
        )

def upsert_chunks(chunks: list[RetrievedChunk], embeddings: list[list[float]]) -> None:
    ensure_collection()
    client  = get_client()
    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=embedding,
            payload={"text": chunk.text, "source": chunk.source},
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]
    client.upsert(collection_name=settings.qdrant_collection, points=points)

def search(query_embedding: list[float], top_k: int = 5) -> list[RetrievedChunk]:
    client = get_client()
    results = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_embedding,
        limit=top_k,
        with_payload=True,
    ).points

    return [
        RetrievedChunk(
            text=p.payload.get("text", ""),
            source=p.payload.get("source", ""),
            score=float(p.score),
        )
        for p in results
    ]


_sparse_lock = threading.Lock()
_sparse_cache: dict = {"count": -1, "index": None}


def _build_sparse_index():
    """Return the TF-IDF index, rebuilding only when the number of chunks changes.

    The old version re-scrolled and re-fitted the whole corpus on *every* query
    and silently stopped after the first 10,000 points.
    """
    from app.services.sparse_vector_service import SparseVectorIndex

    client = get_client()
    current = client.count(collection_name=settings.qdrant_collection, exact=True).count
    with _sparse_lock:
        if _sparse_cache["index"] is not None and _sparse_cache["count"] == current:
            return _sparse_cache["index"]

        documents: list[dict] = []
        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=settings.qdrant_collection,
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            documents.extend(
                {
                    "text": (p.payload or {}).get("text", ""),
                    "source": (p.payload or {}).get("source", ""),
                    "id": str(p.id),
                }
                for p in points
            )
            if offset is None:
                break

        sparse_index = SparseVectorIndex()
        sparse_index.fit(documents)
        _sparse_cache.update(count=current, index=sparse_index)
        return sparse_index


def sparse_search(query_text: str, top_k: int = 5) -> list[RetrievedChunk]:
    """Pure sparse search using TF-IDF (no dense embeddings, no fusion)."""
    sparse_index = _build_sparse_index()
    return sparse_index.search(query_text, top_k=top_k)


def hybrid_search(
    query_embedding: list[float],
    query_text: str,
    top_k: int = 5,
    rrf_k: int | None = None,
    sparse_top_k: int = 20,
) -> list[RetrievedChunk]:

    from app.services.sparse_vector_service import fuse_rrf
    dense_results = search(query_embedding, top_k=sparse_top_k)
    sparse_index = _build_sparse_index()
    sparse_results = sparse_index.search(query_text, top_k=sparse_top_k)
    fused = fuse_rrf([dense_results, sparse_results], rrf_k=rrf_k or settings.rrf_k)
    return fused[:top_k]
