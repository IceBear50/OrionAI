import datetime
import decimal
import json
import threading
import uuid
from typing import Any

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from loguru import logger
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import settings
from app.core.state import GraphState
from app.security.spotlighting import build_spotlighted_context
from app.security.system_prompt import build_system_prompt
from app.models import RetrievedChunk
from app.services.llm_service import generate
from app.services.rag_service import retrieve_chunks, run_rag
from app.services.router_service import classify_intent
from app.services.sql_service import SQLService, is_select_only


sql_service = SQLService()


def _safe_json_default(obj: Any) -> Any:
    """Fallback serializer for non-JSON-native types."""
    if isinstance(obj, datetime.datetime | datetime.date | datetime.time):
        return obj.isoformat()
    if isinstance(obj, datetime.timedelta):
        return str(obj)
    if isinstance(obj, decimal.Decimal):
        return float(obj)
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _safe_json_dumps(obj: Any, **kwargs: Any) -> str:
    """json.dumps with a safe fallback for exotic types."""
    return json.dumps(obj, default=_safe_json_default, **kwargs)


# --------------------------------------------------------------------------- nodes


def route_intent(state: GraphState) -> dict:
    """LLM-based intent router for sql/rag/hybrid."""
    return {"intent": classify_intent(state["question"])}


def retrieve_rag(state: GraphState) -> dict:
    """Hybrid path, step 1: retrieval ONLY (no SQL here — SQL needs approval)."""
    chunks = retrieve_chunks(state["question"], flags=state.get("flags", {}))
    return {
        "retrieved_chunks": [c.model_dump() for c in chunks],
        "spotlighted_context": build_spotlighted_context(chunks),
    }


def generate_sql_node(state: GraphState) -> dict:
    try:
        result = sql_service.generate_sql(state["question"])
    except Exception as exc:  # noqa: BLE001
        logger.warning("SQL generation failed: {}", exc)
        return {
            "generated_sql": "",
            "sql_explanation": "",
            "final_answer": f"Could not generate a SQL query for this question: {exc}",
        }

    sql = (result.get("sql") or "").strip()
    if not sql or not is_select_only(sql):
        # Never even offer an unsafe / empty statement for approval.
        return {
            "generated_sql": "",
            "sql_explanation": result.get("explanation", ""),
            "final_answer": "The generated SQL was empty or not a read-only SELECT, so it was blocked.",
        }
    return {"generated_sql": sql, "sql_explanation": result.get("explanation", "")}


def request_sql_approval(state: GraphState) -> dict:
    approval = interrupt(
        {
            "type": "sql_approval_required",
            "sql": state["generated_sql"],
            "explanation": state["sql_explanation"],
        }
    )
    return {"sql_approved": bool(approval.get("approved", False))}


def execute_sql(state: GraphState) -> dict:
    """Execute approved SQL and store results."""
    if not state.get("sql_approved"):
        return {"sql_rows": [], "final_answer": "SQL query was not approved."}

    try:
        return {"sql_rows": sql_service.execute_sql(state.get("generated_sql", ""))}
    except Exception as exc:  # noqa: BLE001
        return {"sql_rows": [], "final_answer": f"SQL execution failed: {exc}"}


def generate_answer(state: GraphState) -> dict:
    intent = state.get("intent", "rag")

    if intent == "sql":
        rows = state.get("sql_rows") or []
        metadata = {"route": "sql"}
        if not rows:
            return {
                "final_answer": state.get("final_answer") or "No results.",
                "sources": ["database query"],
                "confidence": 0.9,
                "metadata": metadata,
            }
        return {
            "final_answer": f"Query results:\n```\n{_safe_json_dumps(rows, indent=2)}\n```",
            "sources": ["database query"],
            "confidence": 0.9,
            "metadata": metadata,
        }

    if intent == "hybrid":
        return _generate_hybrid_answer(state)

    # intent="rag" is forced: the graph already routed, and SQL must only ever
    # run through the approval nodes above.
    response = run_rag(state["question"], flags=state.get("flags", {}), intent="rag")
    return {
        "final_answer": response.answer,
        "sources": response.sources,
        "confidence": response.confidence,
        "cache_hit": response.cache_hit,
        "chunk_previews": [c.model_dump() for c in response.metadata.retrieved_chunks],
        "metadata": response.metadata.model_dump(),
        "reflection_iterations": response.metadata.reflection_iterations,
        "refined_question": response.metadata.refined_question,
    }


def _generate_hybrid_answer(state: GraphState) -> dict:
    rows = state.get("sql_rows") or []
    rag_context = state.get("spotlighted_context") or ""
    chunks = state.get("retrieved_chunks") or []

    sql_section = ""
    if rows:
        sql_section = f"=== Database Query Results ===\n```\n{_safe_json_dumps(rows, indent=2)}\n```\n"
    rag_section = f"=== Retrieved Documents ===\n{rag_context}\n" if rag_context else ""

    system = (
        build_system_prompt().split("RESPONSE FORMAT:")[0]
        + "\nSynthesize the database query results and retrieved documents into a single "
        "coherent plain-text answer. Cite [database query] for SQL results and "
        "[source_name] for documents."
    )
    user_msg = f"{sql_section}{rag_section}\n\nQuestion: {state['question']}"
    text = generate(system, user_msg, purpose="hybrid_answer", priority="essential")["text"]

    sources = (["database query"] if rows else []) + sorted({c["source"] for c in chunks})
    previews = [
        RetrievedChunk(**c).model_dump() for c in chunks
    ]
    return {
        "final_answer": text,
        "sources": sources,
        "confidence": 0.85,
        "chunk_previews": previews,
        "metadata": {"route": "hybrid", "retrieved_chunks": previews},
    }


def finalize(state: GraphState) -> dict:
    return {}


# --------------------------------------------------------------------------- graph


def _after_sql_generation(state: GraphState) -> str:
    return "approve" if state.get("generated_sql") else "answer"


_graph = None
_graph_lock = threading.Lock()


def _build_checkpointer() -> PostgresSaver:
    # PostgresSaver requires autocommit + dict rows + no prepared statements.
    pool = ConnectionPool(
        conninfo=settings.database_url,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
        # Hosted Postgres (e.g. Neon) drops idle connections; test before reuse.
        check=ConnectionPool.check_connection,
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("route_intent", route_intent)
    builder.add_node("retrieve_rag", retrieve_rag)
    builder.add_node("generate_sql_node", generate_sql_node)
    builder.add_node("request_sql_approval", request_sql_approval)
    builder.add_node("execute_sql", execute_sql)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "route_intent")
    builder.add_conditional_edges(
        "route_intent",
        lambda s: s.get("intent", "rag"),
        {"sql": "generate_sql_node", "rag": "generate_answer", "hybrid": "retrieve_rag"},
    )
    builder.add_edge("retrieve_rag", "generate_sql_node")
    builder.add_conditional_edges(
        "generate_sql_node",
        _after_sql_generation,
        {"approve": "request_sql_approval", "answer": "generate_answer"},
    )
    builder.add_edge("request_sql_approval", "execute_sql")
    builder.add_edge("execute_sql", "generate_answer")
    builder.add_edge("generate_answer", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=_build_checkpointer())


def get_graph():
    """Lazily build the compiled graph so the API can boot before Postgres is up."""
    global _graph
    if _graph is None:
        with _graph_lock:
            if _graph is None:
                _graph = build_graph()
    return _graph
