from app.config import settings
from app.services import embedding_service


def test_local_backend_used_and_cache_namespaced_by_model(monkeypatch):
    calls = []

    def fake_local(texts):
        calls.append(list(texts))
        return [[float(len(t)), float(settings.embedding_dim)] for t in texts]

    monkeypatch.setattr(settings, "embedding_backend", "local")
    monkeypatch.setattr(settings, "embedding_model", "model-a")
    monkeypatch.setattr(embedding_service, "_embed_local", fake_local)
    monkeypatch.setattr(
        embedding_service, "_embed_remote",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("remote must not be called")),
    )

    first = embedding_service.embed_texts(["pod", "node"])
    again = embedding_service.embed_texts(["pod"])  # served from cache
    assert again == [first[0]] and len(calls) == 1

    # Switching models must NOT reuse vectors cached for the old model.
    monkeypatch.setattr(settings, "embedding_model", "model-b")
    embedding_service.embed_texts(["pod"])
    assert len(calls) == 2


def test_client_targets_configured_base_url(monkeypatch):
    from app.services import llm_service

    monkeypatch.setattr(settings, "openai_base_url", "http://localhost:11434/v1")
    monkeypatch.setattr(settings, "openai_api_key", "")
    client = llm_service.make_client()
    assert str(client.base_url).startswith("http://localhost:11434/v1")
    assert client.api_key == "not-needed"
