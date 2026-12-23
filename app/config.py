from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # LLM provider: any OpenAI-compatible API. Defaults target Groq's free tier.
    # (Groq retired the Llama 3.x models on 2026-08-16; gpt-oss is their replacement.)
    openai_api_key: str = Field(
        "", validation_alias=AliasChoices("GROQ_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY")
    )
    openai_base_url: str = Field(
        "https://api.groq.com/openai/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "OPENAI_BASE_URL"),
    )
    llm_model_answer: str = "openai/gpt-oss-120b"   # answers, SQL, hybrid synthesis
    llm_model_grader: str = "openai/gpt-oss-20b"    # routing, grading, reflection
    llm_reasoning_effort: str = "low"               # gpt-oss only: low | medium | high

    # Rate limiting of LLM usage
    llm_max_calls_per_query: int = 3     # hard cap per API request (answer slot reserved)
    llm_requests_per_minute: int = 25    # provider-wide throttle (Groq free: 30 RPM)
    llm_max_tokens_answer: int = 1500    # incl. gpt-oss reasoning tokens
    llm_max_tokens_small: int = 500

    # Embeddings: "local" (sentence-transformers on CPU, free) or "openai"
    # (the provider above). EMBEDDING_DIM must match the model's output size.
    embedding_backend: str = "local"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "documents"

    database_url: str = "postgresql://postgres:postgres@localhost:5432/adv_rag"

    upstash_redis_url: str = ""
    upstash_redis_token: str = ""
    cache_ttl_embeddings: int = 604_800
    cache_ttl_rag: int = 3_600
    cache_ttl_sql_gen: int = 86_400
    cache_ttl_sql_result: int = 900
    cache_ttl_intent: int = 86_400

    storage_backend: str = "local"
    s3_cache_bucket: str = "adv-rag-cache"
    aws_region: str = "us-east-1"

    tavily_api_key: str = ""


    jwt_secret: str = ""
    jwt_expiration_minutes: int = 60

    rate_limit_requests: int = 20
    rate_limit_window_seconds: int = 60
    max_tokens_per_user_daily: int = 100_000
    auth_login_rate_limit_per_min: int = 5
    auth_register_rate_limit_per_hour: int = 3

    max_input_tokens: int = 3_000
    reserved_context_tokens: int = 1_000
    reserved_output_tokens: int = 1_000

    prompt_injection_threshold: float = 0.75
    toxicity_threshold: float = 0.75
    output_toxicity_threshold: float = 0.5
    max_validation_retries: int = 2

    hyde_num_hypotheses: int = 3
    hyde_enabled_by_default: bool = False
    hybrid_search_enabled: bool = True
    rrf_k: int = 60
    reranker_backend: str = "local"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    voyage_api_key: str = ""
    voyage_model: str = "rerank-2.5"
    reranker_initial_top_k: int = 20
    reranking_enabled_by_default: bool = True
    crag_relevance_threshold: float = 0.7
    crag_ambiguous_threshold: float = 0.5
    crag_enabled_by_default: bool = True
    reflection_min_score: float = 0.85
    max_reflection_retries: int = 2
    self_reflective_enabled_by_default: bool = False


    vanna_model: str = ""  # SQL-generation model; empty = use LLM_MODEL_ANSWER
    vanna_temperature: float = 0.0
    vanna_seed: int = 42

    log_json: bool = False
    log_level: str = "INFO"



settings = Settings()




    



    


