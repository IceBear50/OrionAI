import logging
import threading
from typing import cast

from app.config import settings
from app.models import RetrievedChunk

logger = logging.getLogger(__name__)

# Loading a cross-encoder takes seconds; the old code reloaded it on every query.
_LOCAL_MODELS: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()


class Reranker:
    def __init__(self) -> None:
        self.backend = settings.reranker_backend
        self._voyage_client: object | None = None
        # True only when the returned scores really are reranker scores. CRAG uses
        # this to decide whether it can grade from scores instead of calling an LLM.
        self.last_ok = False

    @property
    def score_kind(self) -> str | None:
        if not self.last_ok:
            return None
        return "voyage" if self.backend == "voyage" else "cross_encoder"

    def _load_local_model(self) -> object:
        name = settings.reranker_model
        if name not in _LOCAL_MODELS:
            with _MODEL_LOCK:
                if name not in _LOCAL_MODELS:
                    from sentence_transformers import CrossEncoder

                    _LOCAL_MODELS[name] = CrossEncoder(name)
        return _LOCAL_MODELS[name]

    def _load_voyage_client(self) -> object:
        if self._voyage_client is None:
            import voyageai

            if not settings.voyage_api_key:
                raise ValueError("Voyage API key is required for voyage reranker backend")
            self._voyage_client = voyageai.Client(api_key=settings.voyage_api_key)
        return self._voyage_client

    
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        
        top_k = top_k or settings.reranker_initial_top_k
        top_k = min(top_k, len(chunks))

        self.last_ok = False
        try:
            if self.backend == "voyage":
                result = self._rerank_voyage(query, chunks, top_k)
            elif self.backend == "fastembed":
                result = self._rerank_onnx(query, chunks, top_k)
            else:
                result = self._rerank_local(query, chunks, top_k)
            self.last_ok = True
            return result
        except Exception:
            logger.exception("Reranking failed, returning original order")
            return chunks[:top_k]


    def _rerank_local(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        model = self._load_local_model()
        pairs = [[query, chunk.text] for chunk in chunks]
        scores = cast("list[float]", model.predict(pairs))

        scored = [
            RetrievedChunk(text=chunk.text, source=chunk.source, score=float(score))
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


    def _rerank_onnx(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Cross-encoder on ONNX Runtime. Returns raw logits, like the local backend."""
        name = settings.reranker_model
        if name not in _LOCAL_MODELS:
            with _MODEL_LOCK:
                if name not in _LOCAL_MODELS:
                    from fastembed.rerank.cross_encoder import TextCrossEncoder

                    _LOCAL_MODELS[name] = TextCrossEncoder(name)
        scores = _LOCAL_MODELS[name].rerank(query, [c.text for c in chunks], batch_size=8)
        scored = [
            RetrievedChunk(text=c.text, source=c.source, score=float(s))
            for c, s in zip(chunks, scores, strict=True)
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


    def _rerank_voyage(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        client = self._load_voyage_client()
        documents = [chunk.text for chunk in chunks]
        result = client.rerank(
            query=query,
            documents=documents,
            model=settings.voyage_model,
            top_k=top_k,
        )

        # Map results back to RetrievedChunk
        reranked: list[RetrievedChunk] = []
        for item in result.results:
            idx = item.index
            chunk = chunks[idx]
            reranked.append(
                RetrievedChunk(
                    text=chunk.text,
                    source=chunk.source,
                    score=float(item.relevance_score),
                )
            )
        return reranked
