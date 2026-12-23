"""Public demo of the Kubernetes Ops Copilot (Streamlit Community Cloud).

Runs the real LangGraph pipeline in-process by calling the same functions the
FastAPI endpoints use, so there is no separate API server to host.
"""

import json
import os
import re
import sys
import uuid
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="Kubernetes Ops Copilot", page_icon="☸️", layout="centered")

# Settings must be in the environment before anything under app/ is imported.
os.environ.update(
    QDRANT_URL=":memory:",
    EMBEDDING_BACKEND="fastembed",
    EMBEDDING_MODEL="BAAI/bge-small-en-v1.5",
    EMBEDDING_DIM="384",
    RERANKER_BACKEND="fastembed",
    RERANKER_MODEL="Xenova/ms-marco-MiniLM-L-6-v2",
)
try:
    os.environ.update({k: str(v) for k, v in st.secrets.items() if isinstance(v, str)})
except FileNotFoundError:
    pass  # running locally: values come from .env
# Neon's pooled address rejects the statement_timeout option that execute_sql sets.
if "DATABASE_URL" in os.environ:
    os.environ["DATABASE_URL"] = os.environ["DATABASE_URL"].replace("-pooler.", ".")

import psycopg2  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from app.api.query import SqlExecuteRequest, execute_sql, query  # noqa: E402
from app.config import settings  # noqa: E402
from app.middleware.auth import User  # noqa: E402
from app.models import QueryRequest  # noqa: E402
from demo.bootstrap import load_index, prepare_database, warm_up  # noqa: E402

REPO_URL = "https://github.com/IceBear50/OrionAI"
EXAMPLES = {
    "📘 Docs": "How does a Deployment handle rolling updates?",
    "🗄️ Database": "Which cluster had the most P1 incidents in the last 90 days?",
    "🔀 Both": "How many pods are in CrashLoopBackOff, and how do liveness probes restart containers?",
}


class MissingSecrets(RuntimeError):
    pass


def startup_hint(exc: Exception) -> str:
    """Name the likely cause without repeating the error, which can contain credentials."""
    if isinstance(exc, MissingSecrets):
        return f"Missing secrets: {exc}. Add them in the app settings, then reboot the app."
    if isinstance(exc, psycopg2.OperationalError):
        if "password authentication failed" in str(exc):
            return "The database rejected the password in DATABASE_URL."
        if "could not translate host name" in str(exc):
            return "The database address in DATABASE_URL was not found."
        return "Could not connect to the database in DATABASE_URL."
    if isinstance(exc, psycopg2.ProgrammingError) and "dsn" in str(exc):
        return "DATABASE_URL is not a valid connection string (it should start with postgresql://)."
    return f"Unexpected error: {type(exc).__name__}. Details are in the app logs."


@st.cache_resource(show_spinner="Starting up: loading documents and database (about a minute)…")
def start_up() -> None:
    # database_url has a localhost default, so check that it was really provided.
    needed = {"openai_api_key": "GROQ_API_KEY", "database_url": "DATABASE_URL"}
    missing = [
        secret
        for field, secret in needed.items()
        if field not in settings.model_fields_set or not getattr(settings, field)
    ]
    if missing:
        raise MissingSecrets(", ".join(missing))
    prepare_database()
    load_index()
    warm_up()


def ask(question: str, flags: dict) -> None:
    st.session_state.pop("response", None)
    st.session_state.pop("error", None)
    try:
        body = QueryRequest(question=question, **flags)
        response = query(body, User(username=st.session_state.visitor))
        st.session_state.response = response
    except ValidationError as exc:
        st.session_state.error = f"Blocked by input validation: {exc.errors()[0]['msg']}"
    except HTTPException as exc:
        st.session_state.error = f"Request refused ({exc.status_code}): {exc.detail}"
    except Exception as exc:  # noqa: BLE001 — show visitors a message, log the details
        st.session_state.error = failure_message(exc)


def decide(query_id: str, approved: bool) -> None:
    try:
        body = SqlExecuteRequest(query_id=query_id, approved=approved)
        response = execute_sql(body, User(username=st.session_state.visitor))
        st.session_state.response = response
    except HTTPException as exc:
        st.session_state.error = f"Request refused ({exc.status_code}): {exc.detail}"
    except Exception as exc:  # noqa: BLE001
        st.session_state.error = failure_message(exc)


def failure_message(exc: Exception) -> str:
    print(f"demo request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    if type(exc).__name__ == "RateLimitError":
        return "The free LLM quota is used up for the moment. Please try again in a minute."
    return "Something went wrong while answering. Please try again."


def show_answer(response) -> None:
    rows = re.fullmatch(r"Query results:\n```\n(.*)\n```", response.answer, flags=re.S)
    try:
        table = json.loads(rows.group(1)) if rows else None
    except json.JSONDecodeError:  # PII redaction can alter the JSON
        table = None
    if table:
        st.dataframe(table, use_container_width=True, hide_index=True)
    else:
        st.markdown(response.answer)
    if response.sources:
        st.caption("Sources: " + " · ".join(response.sources))


def show_trace(response) -> None:
    meta = response.metadata
    cols = st.columns(3)
    cols[0].metric("Route", meta.route.upper())
    cols[1].metric("LLM calls", f"{meta.llm_calls} / {meta.llm_budget}" if meta.llm_budget else "0")
    cols[2].metric("Tokens", meta.llm_tokens)
    if meta.crag:
        st.caption(
            f"Retrieval check (CRAG): {meta.crag['label']}, score {meta.crag['score']:.2f}, "
            f"web search {'used' if meta.crag['used_web'] else 'not needed'}"
        )
    if meta.skipped_steps:
        st.caption("Skipped to stay within budget: " + ", ".join(meta.skipped_steps))
    if meta.retrieved_chunks:
        with st.expander(f"Retrieved passages ({len(meta.retrieved_chunks)})"):
            for chunk in meta.retrieved_chunks:
                st.markdown(f"**{chunk.source}** · score {chunk.score:.2f}")
                st.text(chunk.text[:700])


st.session_state.setdefault("visitor", f"visitor-{uuid.uuid4().hex[:8]}")

st.title("☸️ Kubernetes Ops Copilot")
st.markdown(
    "Ask a question in plain English. It decides whether to search the **Kubernetes docs** "
    "(RAG), query an **operations database** (text-to-SQL, which waits for your approval), "
    f"or both. [Source code and architecture]({REPO_URL})"
)

try:
    start_up()
except Exception as exc:  # noqa: BLE001
    print(f"demo startup failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    st.error("The demo could not start. Please check back shortly.")
    st.caption(startup_hint(exc))
    st.stop()

with st.sidebar:
    st.header("Pipeline settings")
    flags = {
        "search_mode": st.selectbox("Search mode", ["hybrid", "dense", "sparse"]),
        "enable_rerank": st.toggle("Cross-encoder rerank", True),
        "enable_crag": st.toggle("Corrective RAG", True),
        "enable_hyde": st.toggle("HyDE", False),
        "enable_self_reflective": st.toggle("Self-RAG", False),
    }
    st.caption(
        "Hosted on free tiers: the database is synthetic, and the llm-guard scanners "
        "from the full version are replaced here by pattern checks."
    )

picked = None
for column, (label, text) in zip(st.columns(3), EXAMPLES.items()):
    if column.button(label, help=text, use_container_width=True):
        picked = text
if picked:
    st.session_state.question = picked

with st.form("ask"):
    question = st.text_area("Your question", key="question", max_chars=500)
    submitted = st.form_submit_button("Ask", type="primary")

if (submitted or picked) and question.strip():
    with st.spinner("Running the pipeline…"):
        ask(question, flags)

if error := st.session_state.get("error"):
    st.error(error)

if response := st.session_state.get("response"):
    if pending := response.pending_sql:
        st.subheader("Approve this query?")
        st.code(pending.sql, language="sql")
        if pending.explanation:
            st.caption(pending.explanation)
        left, right = st.columns(2)
        left.button("✅ Approve and run", type="primary", use_container_width=True,
                    on_click=decide, args=(pending.query_id, True))
        right.button("❌ Reject", use_container_width=True,
                     on_click=decide, args=(pending.query_id, False))
    else:
        show_answer(response)
    st.divider()
    show_trace(response)
