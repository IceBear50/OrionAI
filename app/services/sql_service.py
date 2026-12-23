import datetime
import decimal
import json
import re
import uuid
from typing import Any

import psycopg2

from app.config import settings
from app.services.llm_service import generate
from app.services.query_cache_service import query_cache

def _serialize_value(value: Any) -> Any:
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, datetime.time):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return str(value)
    if isinstance(value, decimal.Decimal):
        return float(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize all values in a row dict for JSON compatibility."""
    return {k: _serialize_value(v) for k, v in row.items()}


_FORBIDDEN = (
    "insert", "update", "delete", "drop", "alter", "create", "truncate", "grant", "revoke",
    "copy", "call", "execute", "merge", "vacuum", "pg_sleep", "pg_read_file", "lo_import",
    "lo_export", "dblink", "set", "into",
)


# Only the K8s ops tables are visible to Text2SQL. `users` (password hashes) and the
# LangGraph checkpoint tables live in the same database and must never be queryable.
ALLOWED_TABLES = (
    "clusters", "nodes", "deployments", "pods", "incidents", "alerts", "oncall_logs",
)
_RESTRICTED = re.compile(
    r"\b(users|checkpoint\w*|pg_\w+|information_schema|current_setting|version)\b"
)


def is_select_only(sql: str) -> bool:
    """Return True only for a single read-only SELECT (or WITH ... SELECT) statement."""
    # Strip comments so keywords can't hide in them, then normalise.
    cleaned = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    cleaned = re.sub(r"--[^\n]*", " ", cleaned).strip().rstrip(";").strip().lower()
    if not cleaned or ";" in cleaned:  # empty, or stacked statements
        return False
    if not (cleaned.startswith("select") or cleaned.startswith("with")):
        return False
    if _RESTRICTED.search(cleaned):
        return False
    return not any(re.search(rf"\b{kw}\b", cleaned) for kw in _FORBIDDEN)


def _parse_json_payload(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (handles ``` fences / chatter)."""
    text = text.strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError("LLM did not return JSON for SQL generation") from None
        data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("LLM SQL payload was not a JSON object")
    return data


class SQLService:
    def __init__(self):
        self._schema_context: str | None = None

    def _build_schema_context(self) -> str:
        if self._schema_context is not None:
            return self._schema_context

        conn = psycopg2.connect(settings.database_url)
        cur = conn.cursor()
        cur.execute("""
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = ANY(%s)
            ORDER BY table_name, ordinal_position;
        """, (list(ALLOWED_TABLES),))
        rows = cur.fetchall()
        cur.close()
        conn.close()


        tables: dict[str, list[str]] = {}
        for table, col, dtype in rows:
            tables.setdefault(table, []).append(f"{col} ({dtype})")

        lines = ["Database schema:"]
        for table, cols in tables.items():
            lines.append(f"  {table}: {', '.join(cols)}")

        self._schema_context = "\n".join(lines)
        return self._schema_context

    
    def generate_sql(self, question: str) -> dict:
        cached = query_cache.get_sql_generation(question)
        if cached is not None:
            return {"sql": cached, "explanation": "Loaded from SQL generation cache."}

        schema = self._build_schema_context()
        system = (
            "You are a SQL expert. Given a database schema and a question, "
            "generate ONE valid PostgreSQL SELECT query using only the tables listed. "
            "Add LIMIT 100 unless the question asks for an aggregate. "
            "Return JSON with keys: sql, explanation."
        )
        user = f"{schema}\n\nQuestion: {question}\n\nReturn only the JSON."
        result = generate(
            system,
            user,
            model=settings.vanna_model or settings.llm_model_answer,
            temperature=settings.vanna_temperature,
            purpose="sql_generate",
            priority="essential",
        )
        data = _parse_json_payload(result["text"])
        payload = {
            "sql": data.get("sql", ""),
            "explanation": data.get("explanation", ""),
        }

        query_cache.set_sql_generation(question, payload["sql"])
        return payload

    
    def execute_sql(self, sql: str) -> list[dict]:
        if not is_select_only(sql):
            raise ValueError("Only SELECT statements are allowed")
        
        cached = query_cache.get_sql_result(sql)
        if cached is not None:
            return cached

        conn = psycopg2.connect(settings.database_url, options="-c statement_timeout=15000")
        try:
            # Defence in depth: even if the SELECT-only check missed something,
            # Postgres itself refuses to write in a read-only transaction.
            conn.set_session(readonly=True, autocommit=False)
            cur = conn.cursor()
            cur.execute(sql)
            columns = [desc[0] for desc in cur.description] if cur.description else []
            rows = cur.fetchmany(500)
            cur.close()
        finally:
            conn.close()

        result = [_serialize_row(dict(zip(columns, row, strict=True))) for row in rows]
        query_cache.set_sql_result(sql, result)
        return result

