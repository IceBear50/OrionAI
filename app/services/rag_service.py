from __future__ import annotations

from loguru import logger

from app.config import settings
from app.models import (
    ChatResponse,
    ResponseMetadata,
    RetrievedChunk,
    RetrievedChunkPreview,
)
from app.security.spotlighting import build_spotlighted_context
from app.security.output_validator import validate_with_retry
from app.security.system_prompt import build_system_prompt
from app.services.crag import crag_pipeline
from app.services.embedding_service import embed_texts
from app.services.reranking import Reranker
from app.services.llm_budget import LLMBudgetExceeded
from app.services.llm_service import generate
from app.services.vector_store import search, hybrid_search, sparse_search
from app.services.self_reflective import reflect_on_answer, should_regenerate
from app.services.hyde import HyDERetriever
from app.services.router_service import classify_intent
from app.services.sql_service import SQLService
from app.services.query_cache_service import query_cache




def _flag(flags: dict | None, key: str, default):
    if not isinstance(flags, dict):
        return default
    return flags.get(key, default)








def _retrieve(question: str, flags: dict | None = None) -> list[RetrievedChunk]:
    final_top_k = int(_flag(flags, "top_k", 5))
    mode = _flag(flags, "search_mode", "dense")
    rerank = bool(_flag(flags, "enable_rerank", False))
    hyde = bool(_flag(flags, "enable_hyde", False))
    enable_crag = bool(_flag(flags, "enable_crag", settings.crag_enabled_by_default))

    retrieve_k = settings.reranker_initial_top_k if rerank else final_top_k


    if hyde:
        chunks = HyDERetriever().retrieve(question, top_k=retrieve_k)
    elif mode == "sparse":
        chunks = sparse_search(question, top_k=retrieve_k)
    elif mode == "hybrid":
        query_embedding = embed_texts([question])[0]
        chunks = hybrid_search(query_embedding, question, top_k=retrieve_k)
    else:
        query_embedding = embed_texts([question])[0]
        chunks = search(query_embedding, top_k=retrieve_k)

    score_kind: str | None = None
    if rerank and chunks:
        reranker = Reranker()
        chunks = reranker.rerank(question, chunks, top_k=final_top_k)
        score_kind = reranker.score_kind  # None if reranking fell back
    else:
        chunks = chunks[:final_top_k]

    # CRAG: evaluate retrieval (cross-encoder scores when available -> no LLM call),
    # then keep / augment / replace with web results.
    chunks, evaluation, used_web = crag_pipeline(
        question=question,
        chunks=chunks,
        enable_crag=enable_crag,
        score_kind=score_kind,
    )
    logger.info(
        "CRAG | enabled={} score={} label={} used_web={}",
        enable_crag,
        evaluation.relevance_score,
        evaluation.relevance_label,
        used_web,
    )

    return chunks


def _lenient_parse(raw: str) -> tuple[str, list[str], float] | None:
    """Accept the model's JSON even with fences/chatter around it (no LLM call)."""
    import json as _json
    import re as _re

    match = _re.search(r"\{.*\}", raw, flags=_re.S)
    if not match:
        return None
    try:
        data = _json.loads(match.group(0))
    except _json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
        return None
    sources = [str(x) for x in data.get("sources", []) if isinstance(x, str | int)]
    try:
        confidence = float(data.get("confidence", 0.7))
    except (TypeError, ValueError):
        confidence = 0.7
    return data["answer"], sources, confidence


def _structured_answer(raw: str, system: str) -> tuple[str, list[str], float]:
    """L9 output validation: parse {"answer","sources","confidence"}.

    1. Lenient local parse (free). 2. Otherwise one LLM repair attempt, but only if
    the per-query budget still has a slot. 3. Otherwise return the raw text.
    """
    parsed = _lenient_parse(raw)
    if parsed is not None:
        return parsed

    def _retry(prompt: str, _error: str) -> str:
        return generate(
            system, prompt, purpose="l9_repair", priority="optional",
            model=settings.llm_model_grader,
        )["text"]

    try:
        result = validate_with_retry(raw, _retry, max_retries=1)
        return result.answer, list(result.sources), float(result.confidence)
    except Exception:  # noqa: BLE001 — includes LLMBudgetExceeded
        logger.warning("L9 output validation failed; returning raw text")
        return raw, [], 0.5


def _generate(
    question: str,
    chunks: list[RetrievedChunk],
    flags: dict | None = None,
) -> ChatResponse:
    enable_self_reflective = bool(_flag(flags, "enable_self_reflective", False))

    spotlighted = build_spotlighted_context(chunks)
    system = build_system_prompt()

    def _raw(q: str, priority: str = "essential") -> tuple[str, list[str], float]:
        purpose = "answer" if priority == "essential" else "self_rag_regenerate"
        text = generate(
            system, f"{spotlighted}\n\nQuestion: {q}", purpose=purpose, priority=priority
        )["text"]
        return _structured_answer(text, system)

    working_q = question
    answer, llm_sources, confidence = _raw(working_q)

    # Self-RAG: reflect on the answer; refine the question and retry if weak.
    iterations = 0
    last_score: float | None = None
    final_refined: str | None = None
    if enable_self_reflective:
        while True:
            reflection = reflect_on_answer(
                question=working_q,
                answer=answer,
                context=spotlighted,
            )
            if reflection.reasoning.startswith("Skipped"):
                break  # no budget left to reflect; keep the answer we have
            last_score = float(reflection.reflection_score)
            if not should_regenerate(reflection, iterations):
                break
            try:
                candidate = _raw(reflection.refined_question or working_q, "optional")
            except LLMBudgetExceeded:
                break  # can't afford a regeneration; keep the current answer
            final_refined = reflection.refined_question or working_q
            working_q = final_refined
            answer, llm_sources, confidence = candidate
            iterations += 1

    chunk_previews = [
        RetrievedChunkPreview(text=c.text, source=c.source, score=c.score) for c in chunks
    ]
    chunk_sources = sorted({c.source for c in chunks})
    return ChatResponse(
        answer=answer,
        sources=llm_sources or chunk_sources,
        confidence=min(max(confidence, 0.0), 1.0),
        metadata=ResponseMetadata(
            route="rag",
            retrieved_chunks=chunk_previews,
            reflection_iterations=iterations,
            reflection_score=last_score,
            refined_question=final_refined,
        ),
    )


def _run_sql_inline(question: str) -> ChatResponse:
    import json as _json

    svc = SQLService()
    try:
        gen = svc.generate_sql(question)
        sql = gen["sql"]
        rows = svc.execute_sql(sql)
        if not rows:
            answer = "No results."
            row_chunks: list[RetrievedChunkPreview] = []
        else:
            answer = f"Query results:\n```\n{_json.dumps(rows, indent=2, default=str)}\n```"
            row_chunks = [
                RetrievedChunkPreview(
                    text=_json.dumps(row, default=str),
                    source="query_results",
                    score=1.0,
                )
                for row in rows
            ]
        return ChatResponse(
            answer=answer,
            sources=["query_results"],
            confidence=0.9,
            metadata=ResponseMetadata(route="sql", retrieved_chunks=row_chunks),
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("SQL path failed: {}", exc)
        return ChatResponse(
            answer=f"SQL generation/execution failed: {exc}",
            sources=[],
            confidence=0.0,
            metadata=ResponseMetadata(route="sql", retrieved_chunks=[]),
        )

def _run_hybrid_inline(
    question: str, flags: dict | None
) -> tuple[ChatResponse, list[RetrievedChunk]]:
    chunks = _retrieve(question, flags=flags)
    svc = SQLService()
    rows: list[dict] = []
    sql_text = ""

    try:
        gen = svc.generate_sql(question)
        sql_text = gen.get("sql", "")
        rows = svc.execute_sql(sql_text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Hybrid SQL leg failed: {}", exc)

    spotlighted = build_spotlighted_context(chunks)
    system = (
        "You are an SRE assistant. Synthesize the database query results "
        "AND the retrieved documents into a single coherent answer. "
        "Cite [database query] for SQL results and [filename] for documents."
    )

    sql_section = ""

    if rows:
        import json as _json
        sql_section = f"\n=== Database Results ===\n```\n{_json.dumps(rows, indent=2, default=str)}\n```\n"
    user_msg = f"{sql_section}{spotlighted}\n\nQuestion: {question}"
    raw = generate(system, user_msg, purpose="hybrid_answer")["text"]

    response = ChatResponse(
        answer=raw,
        sources=["database query"] + list({c.source for c in chunks}),
        confidence=0.8,
        metadata=ResponseMetadata(
            route="hybrid",
            retrieved_chunks=[
                RetrievedChunkPreview(text=c.text, source=c.source, score=c.score)
                for c in chunks
            ],
        ),
    )
    return response, chunks




def retrieve_chunks(question: str, flags: dict | None = None) -> list[RetrievedChunk]:
    """Public retrieval-only entry point (hybrid/HyDE -> rerank -> CRAG).

    Never touches SQL, so the LangGraph can use it for the hybrid path without
    bypassing the human-in-the-loop SQL approval step.
    """
    return _retrieve(question, flags=flags if isinstance(flags, dict) else None)


def run_rag(
    question: str,
    flags: dict | int | None = None,
    intent: str | None = None,
) -> ChatResponse:
    """Answer a question. Pass ``intent="rag"`` to force the document path.

    The LangGraph passes ``intent="rag"`` because it already routed the question
    and handles SQL itself (with approval); without it this function would
    re-classify and could run SQL inline, skipping approval.
    """
    cache_ctx = (
        _cache_context(flags) if isinstance(flags, dict) else _cache_context(None)
    )
    if intent:
        cache_ctx = {**cache_ctx, "forced_intent": intent}
    cached = query_cache.get_rag_answer(question, cache_ctx)
    if cached is not None:
        resp = ChatResponse(**cached)
        resp.cache_hit = True  # set on the schema (added in L8)
        resp.metadata.cache_hit = True
        return resp

    intent = intent or classify_intent(question)
    logger.info(
        "L8 query | intent={} mode={} rerank={} hyde={} crag={} self_rag={} top_k={}",
        intent,
        _flag(flags, "search_mode", "dense"),
        _flag(flags, "enable_rerank", False),
        _flag(flags, "enable_hyde", False),
        _flag(flags, "enable_crag", settings.crag_enabled_by_default),
        _flag(flags, "enable_self_reflective", False),
        int(_flag(flags, "top_k", 5)),
    )
    if intent == "sql":
        response = _run_sql_inline(question)
    elif intent == "hybrid":
        response, _ = _run_hybrid_inline(
            question, flags if isinstance(flags, dict) else None
        )
    else:
        chunks = _retrieve(question, flags=flags if isinstance(flags, dict) else None)
        response = _generate(question, chunks, flags=flags if isinstance(flags, dict) else None)

    query_cache.set_rag_answer(question, response.model_dump(), cache_ctx)
    return response


def _cache_context(flags: dict | None) -> dict:
    return {
        "search_mode": _flag(flags, "search_mode", "dense"),
        "enable_hyde": bool(_flag(flags, "enable_hyde", False)),
        "enable_rerank": bool(_flag(flags, "enable_rerank", False)),
        "enable_crag": bool(_flag(flags, "enable_crag", settings.crag_enabled_by_default)),
        "enable_self_reflective": bool(_flag(flags, "enable_self_reflective", False)),
        "top_k": int(_flag(flags, "top_k", 5)),
    }





def run_rag_with_trace(
    question: str, flags: dict | int | None = None
) -> tuple[ChatResponse, list[RetrievedChunk]]:
    intent = classify_intent(question)
    if intent == "sql":
        response = _run_sql_inline(question)
        # Expose SQL rows as RetrievedChunks so eval can score them
        chunks = [
            RetrievedChunk(text=cp.text, source=cp.source, score=cp.score)
            for cp in response.metadata.retrieved_chunks
        ]
        return response, chunks
    if intent == "hybrid":
        return _run_hybrid_inline(question, flags if isinstance(flags, dict) else None)
    chunks = _retrieve(question, flags=flags if isinstance(flags, dict) else None)
    response = _generate(question, chunks, flags=flags if isinstance(flags, dict) else None)
    return response, chunks



run_rag_with_trace_no_cache = run_rag_with_trace
