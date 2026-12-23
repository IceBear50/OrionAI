import threading

from app.config import settings
from app.services.query_cache_service import query_cache

_local_model = None
_local_lock = threading.Lock()


def _get_local_model():
    global _local_model
    if _local_model is None:
        with _local_lock:
            if _local_model is None:
                from sentence_transformers import SentenceTransformer

                _local_model = SentenceTransformer(settings.embedding_model)
    return _local_model


def _embed_remote(texts: list[str], model: str) -> list[list[float]]:
    from app.services.llm_service import openai_client

    response = openai_client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]


def _embed_local(texts: list[str]) -> list[list[float]]:
    vectors = _get_local_model().encode(
        texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False
    )
    return [v.tolist() for v in vectors]


_onnx_model = None


def _embed_onnx(texts: list[str]) -> list[list[float]]:
    """Same model as "local", run with ONNX Runtime (no PyTorch, far less RAM)."""
    global _onnx_model
    if _onnx_model is None:
        with _local_lock:
            if _onnx_model is None:
                from fastembed import TextEmbedding

                _onnx_model = TextEmbedding(settings.embedding_model)
    return [v.tolist() for v in _onnx_model.embed(texts, batch_size=32)]


def embed_texts(texts: list[str], model: str | None = None) -> list[list[float]]:
    if not texts:
        return []
    model = model or settings.embedding_model
    backend = settings.embedding_backend.strip().lower()

    # Cache key includes backend + model so switching models never returns
    # stale vectors of the wrong dimension.
    namespace = backend if backend in ("local", "fastembed") else "remote"
    ns = f"{namespace}:{model}::"

    results: list[list[float] | None] = [None] * len(texts)
    miss_indices: list[int] = []
    miss_texts: list[str] = []
    for i, text in enumerate(texts):
        cached = query_cache.get_embedding(ns + text)
        if cached is not None:
            results[i] = cached
        else:
            miss_indices.append(i)
            miss_texts.append(text)

    if miss_texts:
        if backend == "local":
            vectors = _embed_local(miss_texts)
        elif backend == "fastembed":
            vectors = _embed_onnx(miss_texts)
        else:
            vectors = _embed_remote(miss_texts, model)
        for original_idx, text, vector in zip(miss_indices, miss_texts, vectors, strict=True):
            results[original_idx] = vector
            query_cache.set_embedding(ns + text, vector)

    return [r for r in results if r is not None]
