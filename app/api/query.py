import uuid

from fastapi import APIRouter, Depends, HTTPException
from langgraph.types import Command
from pydantic import BaseModel

from app.config import settings
from app.core.graph import get_graph
from app.middleware.auth import User, get_current_user
from app.middleware.rate_limiter import is_allowed_user
from app.models import ChatResponse, PendingSQLBlock, QueryRequest
from app.security.content_moderation import moderate_and_redact
from app.security.input_guard import check_input_safe
from app.security.input_restructuring import count_tokens, restructure_input
from app.security.token_budget import check_budget, consume_budget
from app.services.llm_budget import LLMBudgetExceeded, RequestTrace, llm_budget

router = APIRouter(tags=["query"])


def _estimate_tokens(question: str) -> int:
    return count_tokens(question) + settings.reserved_output_tokens


class SqlExecuteRequest(BaseModel):
    query_id: str
    approved: bool


def _run_graph(graph_input, config: dict) -> tuple[dict, RequestTrace]:
    """Invoke the graph inside a per-request LLM budget."""
    with llm_budget(settings.llm_max_calls_per_query) as trace:
        try:
            result = get_graph().invoke(graph_input, config=config)
        except LLMBudgetExceeded as exc:  # provider RPM throttle couldn't get a slot
            raise HTTPException(status_code=429, detail=str(exc)) from exc
    return result, trace


def _build_response(result: dict, trace: RequestTrace) -> ChatResponse:
    """Turn a final graph state into a ChatResponse with output moderation (L7b)."""
    # This request's real LLM usage overrides anything stored in a cached answer.
    metadata = {**(result.get("metadata") or {}), **trace.as_metadata()}
    response = ChatResponse(
        answer=result.get("final_answer") or "",
        sources=result.get("sources") or [],
        confidence=result.get("confidence") or 0.0,
        cache_hit=bool(result.get("cache_hit", False)),
        metadata=metadata,
    )
    out_allowed, redacted, _ = moderate_and_redact(response.answer)
    if not out_allowed:
        raise HTTPException(status_code=500, detail="output_blocked")
    response.answer = redacted
    return response


# NOTE: these endpoints are plain `def` on purpose. The graph, OpenAI, Qdrant and
# Postgres calls are all blocking; FastAPI runs `def` endpoints in a threadpool
# instead of freezing the event loop like `async def` would.
@router.post("/query", response_model=ChatResponse)
def query(
    body: QueryRequest,
    user: User = Depends(get_current_user),
) -> ChatResponse:
    # L4b: per-user sliding-window rate limit
    allowed, _, _ = is_allowed_user(
        user.username,
        limit=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    if not allowed:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    # L6: per-user per-day token budget
    estimated = _estimate_tokens(body.question)
    ok, remaining = check_budget(user.username, estimated)
    if not ok:
        raise HTTPException(
            status_code=429,
            detail=(
                f"You have {remaining} tokens remaining today; "
                f"this request estimated to use {estimated}."
            ),
        )

    # L5: input restructuring (truncate / summarize long input)
    restructured, _method = restructure_input(body.question)

    # L2: llm-guard input scan (injection / ban-topic / toxicity)
    guard_allowed, guard_reason = check_input_safe(restructured)
    if not guard_allowed:
        raise HTTPException(status_code=400, detail=f"injection_blocked: {guard_reason}")

    # L7a: content moderation + PII redaction
    mod_allowed, moderated_in, mod_reason = moderate_and_redact(restructured)
    if not mod_allowed:
        raise HTTPException(status_code=400, detail=f"content_blocked: {mod_reason}")

    flags = {
        "top_k": body.top_k,
        "search_mode": body.search_mode,
        "enable_rerank": body.enable_rerank,
        "enable_hyde": body.enable_hyde,
        "enable_crag": body.enable_crag,
        "enable_self_reflective": body.enable_self_reflective,
    }
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result, trace = _run_graph(
        {"question": moderated_in, "user_id": user.username, "flags": flags}, config
    )

    if "__interrupt__" in result:
        intr = result["__interrupt__"][0].value
        # Budget is charged for the work done so far; approval is a separate step.
        consume_budget(user.username, estimated)
        return ChatResponse(
            answer="",
            sources=[],
            confidence=0.0,
            pending_sql=PendingSQLBlock(
                sql=intr.get("sql", ""),
                query_id=thread_id,
                explanation=intr.get("explanation", ""),
            ),
            metadata={"route": result.get("intent") or "sql", **trace.as_metadata()},
        )

    response = _build_response(result, trace)
    consume_budget(user.username, estimated)
    return response


@router.post("/query/sql/execute", response_model=ChatResponse)
def execute_sql(
    body: SqlExecuteRequest,
    user: User = Depends(get_current_user),
) -> ChatResponse:
    graph = get_graph()
    config = {"configurable": {"thread_id": body.query_id}}

    snapshot = graph.get_state(config)
    # Same 404 for "doesn't exist" and "belongs to someone else" -> no thread-id probing.
    if not snapshot.values or snapshot.values.get("user_id") != user.username:
        raise HTTPException(status_code=404, detail="Unknown query_id")
    if "request_sql_approval" not in snapshot.next:
        raise HTTPException(status_code=409, detail="No SQL approval pending for this query_id")

    result, trace = _run_graph(Command(resume={"approved": body.approved}), config)
    return _build_response(result, trace)
