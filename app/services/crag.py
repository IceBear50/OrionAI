"""Corrective RAG (CRAG): evaluate retrieval quality, then correct it.

Retrieval evaluator — two interchangeable implementations:
* **Cross-encoder evaluator (default when reranking is on): zero LLM calls.** The
  reranker already scored every (question, chunk) pair; those scores are mapped to
  [0, 1] relevance. This mirrors the CRAG paper, which uses a small fine-tuned
  evaluator (T5-large) rather than an LLM.
* **LLM grader** (when reranking is off): one optional LLM call on the grader model.

Actions (paper's three-way decision):
* CORRECT   (score >= CRAG_RELEVANCE_THRESHOLD): keep the relevant chunks.
* AMBIGUOUS (between the two thresholds):        chunks + web results.
* INCORRECT (score <  CRAG_AMBIGUOUS_THRESHOLD): web results replace the chunks.
If web search is unavailable (no Tavily key / error) the chunks are kept rather
than answering from nothing.
"""

from __future__ import annotations

import json
import math

from loguru import logger

from app.config import settings
from app.models import CRAGEvaluation, RetrievedChunk
from app.services.llm_budget import current_trace
from app.services.llm_service import generate_with_json
from app.services.web_search import search_web

_GRADING_PROMPT = """You are evaluating whether retrieved documents are relevant to answering a user question.

User Question: {question}

Retrieved Documents:
{documents}

Rate the overall relevance on a scale of 0.0 to 1.0, where:
- 0.0-0.3: Irrelevant — documents do not help answer the question
- 0.3-0.5: Ambiguous — documents partially help but are unclear or insufficient
- 0.5-0.7: Somewhat relevant — documents contain useful information but may need more
- 0.7-1.0: Highly relevant — documents directly answer the question

Respond ONLY with a JSON object:
{{"relevance_score": float, "relevance_label": "irrelevant"|"ambiguous"|"somewhat_relevant"|"highly_relevant", "confidence": float, "reasoning": str}}
"""

_MAX_CHARS_PER_CHUNK = 600  # keeps the grader prompt small (Groq tokens-per-minute)


def _label(score: float) -> str:
    if score >= settings.crag_relevance_threshold:
        return "correct"
    if score >= settings.crag_ambiguous_threshold:
        return "ambiguous"
    return "incorrect"


def _to_probability(score: float, score_kind: str) -> float:
    if score_kind == "cross_encoder":  # ms-marco cross-encoders emit raw logits
        return 1.0 / (1.0 + math.exp(-score))
    return min(max(score, 0.0), 1.0)  # Voyage relevance scores are already 0..1


def evaluate_with_scores(
    chunks: list[RetrievedChunk], score_kind: str
) -> tuple[CRAGEvaluation, list[float]]:
    probs = [_to_probability(c.score, score_kind) for c in chunks]
    best = max(probs) if probs else 0.0
    return (
        CRAGEvaluation(
            relevance_score=round(best, 4),
            relevance_label=_label(best),
            confidence=1.0,
            reasoning=f"{score_kind} evaluator (no LLM call); best chunk p={best:.2f}",
        ),
        probs,
    )


def grade_chunks(question: str, chunks: list[RetrievedChunk]) -> CRAGEvaluation | None:
    """LLM grader. Returns None when the call is skipped (budget) or fails."""
    documents = "\n\n".join(
        f"{i + 1}. {chunk.text[:_MAX_CHARS_PER_CHUNK]}" for i, chunk in enumerate(chunks)
    )
    try:
        result = generate_with_json(
            system_prompt="You are a document relevance grader.",
            user_message=_GRADING_PROMPT.format(question=question, documents=documents),
            model=settings.llm_model_grader,
            temperature=0.0,
            purpose="crag_grade",
            priority="optional",
        )
        parsed = json.loads(result.get("text", "{}"))
        score = float(parsed.get("relevance_score", 0.0))
        return CRAGEvaluation(
            relevance_score=score,
            relevance_label=_label(score),
            confidence=float(parsed.get("confidence", 0.0)),
            reasoning=parsed.get("reasoning", ""),
        )
    except Exception as exc:  # noqa: BLE001 — includes LLMBudgetExceeded
        logger.info("CRAG LLM grading skipped: {}", exc)
        return None


def should_trigger_web_search(evaluation: CRAGEvaluation) -> bool:
    """True for AMBIGUOUS and INCORRECT retrievals."""
    return evaluation.relevance_score < settings.crag_relevance_threshold


def _web(question: str) -> list[RetrievedChunk]:
    try:
        return search_web(question)
    except ValueError:  # Tavily key not configured
        logger.warning("CRAG wanted web search but TAVILY_API_KEY is not set")
        return []


def _record(evaluation: CRAGEvaluation, action: str, used_web: bool) -> None:
    trace = current_trace()
    if trace is not None:
        trace.crag = {
            "score": evaluation.relevance_score,
            "label": evaluation.relevance_label,
            "action": action,
            "used_web": used_web,
            "evaluator": evaluation.reasoning.split(";")[0],
        }


def crag_pipeline(
    question: str,
    chunks: list[RetrievedChunk],
    enable_crag: bool = True,
    score_kind: str | None = None,
) -> tuple[list[RetrievedChunk], CRAGEvaluation, bool]:
    """Return (chunks_to_use, evaluation, used_web).

    ``score_kind`` = "cross_encoder" | "voyage" when the chunks carry reranker
    scores (enables the zero-LLM evaluator); None means use the LLM grader.
    """
    if not enable_crag:
        evaluation = CRAGEvaluation(
            relevance_score=1.0, relevance_label="skipped", confidence=1.0, reasoning="CRAG disabled"
        )
        return chunks, evaluation, False

    if not chunks:
        evaluation = CRAGEvaluation(
            relevance_score=0.0, relevance_label="incorrect", confidence=1.0,
            reasoning="no chunks retrieved",
        )
        web = _web(question)
        _record(evaluation, "web_only", bool(web))
        return web, evaluation, bool(web)

    probs: list[float] | None = None
    if score_kind:
        evaluation, probs = evaluate_with_scores(chunks, score_kind)
    else:
        graded = grade_chunks(question, chunks)
        if graded is None:  # budget exhausted / grader failed: don't punish retrieval
            evaluation = CRAGEvaluation(
                relevance_score=1.0, relevance_label="ungraded", confidence=0.0,
                reasoning="LLM grader skipped; kept retrieved chunks",
            )
            _record(evaluation, "keep", False)
            return chunks, evaluation, False
        evaluation = graded

    label = evaluation.relevance_label
    if label == "correct":
        # Knowledge refinement: drop chunks the evaluator considers irrelevant.
        kept = chunks
        if probs is not None:
            kept = [c for c, p in zip(chunks, probs, strict=True)
                    if p >= settings.crag_ambiguous_threshold] or chunks[:1]
        _record(evaluation, "keep", False)
        return kept, evaluation, False

    web = _web(question)
    if not web:  # can't correct: better to answer from the docs we have
        _record(evaluation, "keep_no_web", False)
        return chunks, evaluation, False
    if label == "ambiguous":
        _record(evaluation, "docs_plus_web", True)
        return chunks + web, evaluation, True
    _record(evaluation, "web_only", True)
    return web, evaluation, True
