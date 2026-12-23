import json
import re

from loguru import logger

from app.config import settings
from app.models import RetrievedChunk
from app.services.embedding_service import embed_texts
from app.services.llm_service import generate_with_json
from app.services.vector_store import search

_HYDE_SYSTEM_PROMPT = (
    "You help a Kubernetes documentation search engine. Given a user question, write "
    "{n} different short, plausible answers (2-3 sentences each) phrased the way "
    "official Kubernetes documentation would phrase them. They are used only to find "
    'similar documents. Respond ONLY with JSON: {{"hypotheses": ["...", "..."]}}'
)


def _normalize_text(text: str) -> str:
    """Normalize whitespace for deduplication."""
    return re.sub(r"\s+", " ", text.strip())


class HyDERetriever:
    """Hypothetical Document Embeddings.

    All hypotheses come from ONE LLM call (was one call per hypothesis), so HyDE
    costs a single slot of the per-query LLM budget. If the budget is exhausted the
    retriever silently degrades to plain dense search on the question.
    """

    def __init__(self, num_hypotheses: int | None = None) -> None:
        self.num_hypotheses = num_hypotheses or settings.hyde_num_hypotheses

    def generate_hypotheses(self, question: str) -> list[str]:
        try:
            response = generate_with_json(
                system_prompt=_HYDE_SYSTEM_PROMPT.format(n=self.num_hypotheses),
                user_message=question,
                model=settings.llm_model_grader,
                temperature=0.7,
                purpose="hyde",
                priority="optional",
                max_tokens=settings.llm_max_tokens_answer,
            )
            items = json.loads(response.get("text", "{}")).get("hypotheses", [])
            return [h.strip() for h in items if isinstance(h, str) and h.strip()][
                : self.num_hypotheses
            ]
        except Exception as exc:  # noqa: BLE001 — includes LLMBudgetExceeded
            logger.info("HyDE hypotheses unavailable ({}); using the raw question", exc)
            return []

    def retrieve(self, question: str, top_k: int = 5) -> list[RetrievedChunk]:
        if not question or not question.strip():
            return []

        all_texts = self.generate_hypotheses(question) + [question]
        all_results: list[RetrievedChunk] = []
        for embedding in embed_texts(all_texts):
            try:
                all_results.extend(search(embedding, top_k=top_k))
            except Exception:  # noqa: BLE001
                continue

        deduped: dict[str, RetrievedChunk] = {}
        for chunk in all_results:
            key = _normalize_text(chunk.text)
            if key not in deduped or chunk.score > deduped[key].score:
                deduped[key] = chunk
        return sorted(deduped.values(), key=lambda c: c.score, reverse=True)[:top_k]
