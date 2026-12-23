from app.models import RetrievedChunk
from app.services import crag
from app.services.router_service import rule_based_intent
from app.services.sql_service import is_select_only


def _chunks(*scores):
    return [RetrievedChunk(text=f"c{i}", source=f"s{i}", score=s) for i, s in enumerate(scores)]


def test_cross_encoder_evaluator_correct_keeps_only_relevant(monkeypatch):
    monkeypatch.setattr(crag, "search_web", lambda q: (_ for _ in ()).throw(AssertionError))
    out, ev, used_web = crag.crag_pipeline("q", _chunks(4.0, -6.0), score_kind="cross_encoder")
    assert ev.relevance_label == "correct" and not used_web
    assert [c.text for c in out] == ["c0"]  # irrelevant chunk refined away


def test_incorrect_uses_web_and_ambiguous_merges(monkeypatch):
    web = [RetrievedChunk(text="web", source="https://k8s.io", score=1.0)]
    monkeypatch.setattr(crag, "search_web", lambda q: web)
    out, ev, used = crag.crag_pipeline("q", _chunks(-5.0), score_kind="cross_encoder")
    assert ev.relevance_label == "incorrect" and used and out == web
    out, ev, used = crag.crag_pipeline("q", _chunks(0.3), score_kind="cross_encoder")  # p~0.57
    assert ev.relevance_label == "ambiguous" and [c.text for c in out] == ["c0", "web"]


def test_no_tavily_key_keeps_docs_instead_of_empty_context(monkeypatch):
    def no_key(q):
        raise ValueError("Tavily API key not configured")

    monkeypatch.setattr(crag, "search_web", no_key)
    out, _, used = crag.crag_pipeline("q", _chunks(-5.0), score_kind="cross_encoder")
    assert out and not used


def test_router_fast_path_only_for_clear_concept_questions():
    assert rule_based_intent("What is a StatefulSet?") == "rag"
    assert rule_based_intent("How does a Deployment handle rolling updates?") == "rag"
    assert rule_based_intent("How many P1 incidents last month?") is None
    assert rule_based_intent("What is the MTTR for prod-us-east?") is None
    assert rule_based_intent("pods restarting a lot") is None


def test_text2sql_cannot_touch_users_or_checkpoints():
    assert not is_select_only("select username, password_hash from users")
    assert not is_select_only("select * from checkpoint_blobs")
    assert not is_select_only("select * from pg_catalog.pg_tables")
    assert is_select_only("select name, k8s_version from clusters")
