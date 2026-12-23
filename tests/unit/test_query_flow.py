"""Offline end-to-end: real FastAPI endpoints + real LangGraph + fake LLM provider.

Proves the per-query LLM cap (3) holds on every route, including inside LangGraph's
worker threads, by counting the calls that actually reach the provider client.
"""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

import app.core.graph as graph_mod
from app.middleware.auth import create_access_token
from app.models import RetrievedChunk
from app.services import crag, llm_service, rag_service
from app.services.query_cache_service import query_cache
from app.services.reranking import Reranker
from app.services.sql_service import SQLService


class FakeLLM:
    def __init__(self):
        self.calls: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, *, messages, **kwargs):
        system, user = messages[0]["content"], messages[1]["content"]
        if "intent classifier" in system:
            kind, out = "intent", {"intent": "hybrid" if "remediation" in user else "sql"}
        elif "documentation search engine" in system:
            kind, out = "hyde", {"hypotheses": ["h1", "h2", "h3"]}
        elif "relevance grader" in system:
            kind, out = "grade", {"relevance_score": 0.9, "confidence": 0.9, "reasoning": ""}
        elif "strict reviewer" in system:
            kind, out = "reflect", {"reflection_score": 0.4, "needs_regeneration": True,
                                    "refined_question": "What is a Kubernetes StatefulSet?"}
        elif "SQL expert" in system:
            kind, out = "sql", {"sql": "select count(*) from incidents", "explanation": "count"}
        elif "Synthesize" in system:
            kind, out = "hybrid", "Hybrid answer [database query] [deploy.pdf]"
        else:
            kind, out = "answer", {"answer": "A StatefulSet manages stateful pods.",
                                   "sources": ["statefulset.docx"], "confidence": 0.8}
        self.calls.append(kind)
        content = out if isinstance(out, str) else json.dumps(out)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


@pytest.fixture
def env(monkeypatch):
    query_cache.clear()
    fake = FakeLLM()
    monkeypatch.setattr(llm_service, "openai_client", fake)

    docs = [RetrievedChunk(text="StatefulSet doc", source="statefulset.docx", score=0.1)]
    monkeypatch.setattr(rag_service, "embed_texts", lambda texts: [[0.0]] * len(texts))
    monkeypatch.setattr(rag_service, "hybrid_search", lambda e, q, top_k=5: list(docs))
    monkeypatch.setattr(rag_service, "search", lambda e, top_k=5: list(docs))
    import app.services.hyde as hyde_mod
    monkeypatch.setattr(hyde_mod, "embed_texts", lambda texts: [[0.0]] * len(texts))
    monkeypatch.setattr(hyde_mod, "search", lambda e, top_k=5: list(docs))

    def fake_rerank(self, query, chunks, top_k=None):
        self.last_ok = True
        return [RetrievedChunk(text=c.text, source=c.source, score=3.0) for c in chunks]

    monkeypatch.setattr(Reranker, "rerank", fake_rerank)
    monkeypatch.setattr(crag, "search_web", lambda q: [])
    monkeypatch.setattr(SQLService, "_build_schema_context", lambda self: "incidents: id, severity")
    executed = []
    monkeypatch.setattr(
        graph_mod.sql_service, "execute_sql", lambda sql: executed.append(sql) or [{"count": 7}]
    )

    monkeypatch.setattr(graph_mod, "_build_checkpointer", lambda: MemorySaver())
    monkeypatch.setattr(graph_mod, "_graph", None)

    from app.main import app

    client = TestClient(app)
    headers = {"Authorization": f"Bearer {create_access_token('alice')}"}
    return SimpleNamespace(client=client, headers=headers, fake=fake, executed=executed)


def _ask(env, question, **flags):
    r = env.client.post("/query", json={"question": question, **flags}, headers=env.headers)
    assert r.status_code == 200, r.text
    return r.json()


def test_rag_with_self_rag_stays_within_3_calls(env):
    body = _ask(env, "What is a StatefulSet?", enable_self_reflective=True)
    meta = body["metadata"]
    # intent: rule-based (0) | CRAG: cross-encoder scores (0) | answer + reflect + regenerate
    assert env.fake.calls == ["answer", "reflect", "answer"]
    assert meta["llm_calls"] == 3 == len(env.fake.calls)
    assert meta["llm_call_log"] == ["answer", "self_rag_reflect", "self_rag_regenerate"]
    assert "self_rag_reflect" in meta["skipped_steps"]  # 2nd reflection didn't fit
    assert meta["crag"]["evaluator"].startswith("cross_encoder")
    assert meta["reflection_iterations"] == 1
    assert body["answer"] == "A StatefulSet manages stateful pods."  # JSON parsed (L9)


def test_sql_needs_approval_and_uses_2_calls(env):
    body = _ask(env, "How many P1 incidents last month?")
    assert body["pending_sql"]["sql"] == "select count(*) from incidents"
    assert env.executed == [] and env.fake.calls == ["intent", "sql"]

    other = {"Authorization": f"Bearer {create_access_token('mallory')}"}
    payload = {"query_id": body["pending_sql"]["query_id"], "approved": True}
    assert env.client.post("/query/sql/execute", json=payload, headers=other).status_code == 404

    r = env.client.post("/query/sql/execute", json=payload, headers=env.headers)
    assert r.status_code == 200 and env.executed == ["select count(*) from incidents"]
    assert r.json()["metadata"]["llm_calls"] == 0
    assert env.client.post("/query/sql/execute", json=payload, headers=env.headers).status_code == 409


def test_worst_case_hybrid_with_hyde_and_llm_grader_capped_at_3(env):
    body = _ask(
        env, "Show P1 incidents on prod-us-east and the remediation steps",
        enable_hyde=True, enable_rerank=False,
    )
    meta = body["metadata"]
    assert body["pending_sql"] is not None and env.executed == []
    assert env.fake.calls == ["intent", "hyde", "sql"]
    assert meta["llm_calls"] == 3 and meta["skipped_steps"] == ["crag_grade"]

    r = env.client.post(
        "/query/sql/execute",
        json={"query_id": body["pending_sql"]["query_id"], "approved": True},
        headers=env.headers,
    )
    assert r.status_code == 200
    assert r.json()["answer"].startswith("Hybrid answer")
    assert r.json()["metadata"]["llm_calls"] == 1
