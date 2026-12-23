from fastapi import FastAPI

from app.api import admin, auth, documents, query
from app.config import settings

app = FastAPI(title="ADV RAG", version="0.1.0")


@app.on_event("startup")
def _check_required_settings() -> None:
    # Fail fast with a clear message instead of cryptic JWT / OpenAI errors later.
    required = [("JWT_SECRET", settings.jwt_secret)]
    local_llm = any(h in settings.openai_base_url for h in ("localhost", "127.0.0.1", "host.docker.internal"))
    if not local_llm:  # hosted providers (Groq/OpenAI/Gemini) need a key; Ollama doesn't
        required.append(("GROQ_API_KEY (or OPENAI_API_KEY)", settings.openai_api_key))
    missing = [
        name for name, value in required
        if not value or value.startswith(("change-me", "sk-your", "gsk_your"))
    ]
    if missing:
        raise RuntimeError(f"Set these in .env before starting the API: {', '.join(missing)}")


app.include_router(admin.router)
app.include_router(auth.router)
app.include_router(query.router)
app.include_router(documents.router)
