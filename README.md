# Kubernetes Ops Copilot: Advanced RAG + Text2SQL on LangGraph

[![Open the live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://orionai-k8s-copilot.streamlit.app)

**[▶ Try the live demo](https://orionai-k8s-copilot.streamlit.app)**: no install or login. Click an example or type your own question. If the app is asleep, click the wake-up button and give it a minute or two.

[![Screenshot of the demo](demo/screenshot.png)](https://orionai-k8s-copilot.streamlit.app)

A question-answering service for SREs and platform engineers. Ask in plain English and it decides whether the answer lives in **Kubernetes documentation** (RAG), in an **operational database** (Text2SQL, with human approval before any query runs), or in **both**. Every request passes through layered guardrails and runs under a hard **3-LLM-call budget**, so it works on a free-tier LLM provider.

```
"How does a Deployment handle rolling updates?"          → docs (RAG)
"Which cluster had the most P1 incidents last month?"     → database (SQL, after approval)
"Show P1 incidents on prod-us-east and how to fix them"   → both (hybrid)
```

**Stack:** FastAPI · LangGraph (Postgres checkpointer, `interrupt()` for approvals) · Qdrant · PostgreSQL 16 · Groq (`openai/gpt-oss-120b` / `gpt-oss-20b`) through the OpenAI SDK · local BGE embeddings · cross-encoder reranker · Upstash Redis · Tavily · llm-guard · Docling · Streamlit

---

## Contents

- [Architecture](#architecture)
- [How a request flows](#how-a-request-flows)
- [The 3-call LLM budget](#the-3-call-llm-budget)
- [Retrieval pipeline](#retrieval-pipeline)
- [Text2SQL with human approval](#text2sql-with-human-approval)
- [Guardrails](#guardrails)
- [Caching](#caching)
- [Quick start](#quick-start)
- [Using the API](#using-the-api)
- [Configuration](#configuration)
- [Hosted demo](#hosted-demo)
- [Tests](#tests)
- [Project layout](#project-layout)
- [Limitations](#limitations)

---

## Architecture

```mermaid
flowchart LR
    U([SRE]) -->|JWT| API[FastAPI /query]
    API --> SEC[Input guardrails<br/>validation · auth · rate limit<br/>token budget · llm-guard · PII]
    SEC --> G

    subgraph G[LangGraph state machine]
        R{route_intent}
        RR[retrieve_rag]
        SG[generate_sql_node]
        AP[[request_sql_approval<br/>interrupt]]
        EX[execute_sql]
        GA[generate_answer]
        R -->|rag| GA
        R -->|sql| SG
        R -->|hybrid| RR --> SG
        SG -->|safe SELECT| AP --> EX --> GA
        SG -->|blocked / failed| GA
    end

    GA --> OUT[Output guardrails<br/>JSON validation · moderation · PII]
    OUT --> U

    RR & GA <--> QD[(Qdrant)]
    EX <--> PG[(Postgres<br/>ops data + checkpoints)]
    G <--> RD[(Redis cache)]
    GA -.CRAG fallback.-> TV([Tavily web search])
```

The graph is compiled with a **Postgres checkpointer**. When a question needs SQL, the graph pauses at `request_sql_approval`, saves its state, and returns the generated SQL to the caller. A second request (`/query/sql/execute`) resumes the same thread with `Command(resume={"approved": ...})`. The approval can come minutes later, or after a server restart.

---

## How a request flows

1. **Validate and protect:** Pydantic and regex injection patterns, then JWT, per-user rate limit, daily token budget, input restructuring, llm-guard scan, and PII redaction ([guardrails](#guardrails)).
2. **Route:** clear concept questions ("What is…", "How does…") go straight to RAG with no LLM call. Everything else is classified by the grader model as `rag`, `sql` or `hybrid`, and the result is cached.
3. **Answer:**
   - **rag:** hybrid retrieval → rerank → CRAG → spotlighted context → answer → optional Self-RAG.
   - **sql:** generate SQL → validate it is a read-only SELECT on allowed tables → **pause for approval** → execute → format rows.
   - **hybrid:** retrieve docs, then the SQL path, then one call that combines rows and documents.
4. **Validate the output:** parse the model's `{answer, sources, confidence}` JSON, moderate it, redact PII.
5. **Report:** every response's `metadata` shows the route, retrieved chunks, the CRAG decision, `llm_calls`, `llm_tokens`, and any steps skipped because of the budget.

---

## The 3-call LLM budget

Free tiers limit requests and tokens per minute and per day, so each API request gets a hard cap of **`LLM_MAX_CALLS_PER_QUERY=3`** calls ([`app/services/llm_budget.py`](app/services/llm_budget.py)). Every LLM call in the codebase goes through one gateway ([`llm_service.py`](app/services/llm_service.py)), so no code path can bypass the cap.

- **The answer always has a slot.** *Essential* calls (final answer, SQL generation, hybrid synthesis) may use any remaining slot. *Optional* calls (routing, HyDE, CRAG grading, Self-RAG reflection, output repair) only run while two slots remain, or after the answer has been produced.
- **Steps degrade instead of failing.** If an optional step doesn't fit, it is skipped, the pipeline continues, and the step is listed in `metadata.skipped_steps`.
- **App-wide throttle.** A sliding-window limiter (`LLM_REQUESTS_PER_MINUTE`, default 25) sits under the provider's 30 RPM. The SDK also retries 429s and honours `Retry-After`.
- **Fewer calls by design.** Several steps were redesigned so the budget is rarely the limit:

| Step | Before | Now |
|---|---|---|
| CRAG relevance grading | 1 LLM call | **0** when reranking is on (cross-encoder scores are the evaluator) |
| HyDE | 1 call per hypothesis (3) | **1** call for all hypotheses |
| Intent routing | 1 call | **0** for clear concept questions, cached after the first time |
| Output JSON repair | up to 2 retries | parsed locally; 1 repair call only if needed and affordable |

**Calls per route:**

| Route | Calls |
|---|---|
| RAG, defaults (hybrid + rerank + CRAG) | 1–2 (answer, plus routing if needed) |
| RAG + Self-RAG | answer + reflection + one regeneration = 3 |
| RAG + HyDE | +1 |
| SQL | 2 (routing + SQL generation); approval step: 0 |
| Hybrid | ≤ 3 before approval; 1 after (synthesis) |
| Cache hit | 0 |

---

## Retrieval pipeline

```mermaid
flowchart LR
    Q[Question] --> H{HyDE?}
    H -->|yes| HY[1 LLM call → 3 hypothetical<br/>doc-style answers] --> E
    H -->|no| E[Embed<br/>BGE-small, local]
    E --> D[Dense search<br/>Qdrant cosine]
    Q --> S[Sparse search<br/>TF-IDF]
    D & S --> F[Reciprocal Rank Fusion]
    F --> RK[Cross-encoder rerank<br/>top 20 → top k]
    RK --> C{CRAG evaluator}
    C -->|correct| K[keep relevant chunks]
    C -->|ambiguous| M[chunks + web]
    C -->|incorrect| W[web results]
    K & M & W --> SP[Spotlighting] --> A[Answer] --> SR{Self-RAG?}
    SR -->|weak| A
```

| Technique | Problem it solves | Implementation |
|---|---|---|
| **Hybrid search** | Dense vectors miss exact tokens like `CrashLoopBackOff` or `kubectl`; keyword search misses paraphrases | Qdrant dense search plus an in-process TF-IDF index, fused with RRF (`k=60`). The sparse index is built once and rebuilt only when the chunk count changes. [`vector_store.py`](app/services/vector_store.py) |
| **Reranking** | Bi-encoders are fast but shallow | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local, model cached in process) or Voyage AI. [`reranking.py`](app/services/reranking.py) |
| **HyDE** | Short questions share few words with long docs | Generate doc-style hypothetical answers, search with each, merge and deduplicate. [`hyde.py`](app/services/hyde.py) |
| **CRAG** | Retrieval sometimes returns nothing useful, and the LLM would invent an answer | Three-way correct / ambiguous / incorrect decision. Evaluator is the reranker's scores (sigmoid of the logits), close to the paper's small evaluator, or an LLM grader when reranking is off. Low relevance triggers Tavily. Without a Tavily key it keeps the docs instead of answering from nothing. [`crag.py`](app/services/crag.py) |
| **Self-RAG** | First drafts can hedge or miss parts of the question | A grader scores the answer; if weak, it rewrites the question and regenerates, within the budget. [`self_reflective.py`](app/services/self_reflective.py) |

**Knowledge base:** 47 Kubernetes documentation pages in `seed/docs/true_data/`, in four formats (PDF, DOCX, HTML, TXT) to exercise the Docling parsers. They are chunked with Docling's `HybridChunker`.

---

## Text2SQL with human approval

```mermaid
sequenceDiagram
    actor U as User
    participant API
    participant G as LangGraph
    participant DB as Postgres
    U->>API: POST /query "Which cluster had the most P1s?"
    API->>G: invoke(thread_id)
    G->>G: route → generate SQL → validate
    G-->>API: interrupt(sql, explanation)
    API-->>U: pending_sql {sql, query_id}
    U->>API: POST /query/sql/execute {query_id, approved: true}
    API->>G: Command(resume=approved)
    G->>DB: SELECT (read-only transaction)
    DB-->>G: rows
    G-->>U: answer
```

**Safeguards**, all in [`sql_service.py`](app/services/sql_service.py) and [`graph.py`](app/core/graph.py):

- **Schema:** the LLM only sees the 7 operational tables (`clusters, nodes, deployments, pods, incidents, alerts, oncall_logs`). The `users` and checkpoint tables in the same database are hidden and blocked.
- **SELECT-only check:** a single statement, comments stripped, no DDL/DML, no `pg_*` functions, no `INTO`. Unsafe SQL is never shown for approval.
- **Execution:** runs in a **read-only transaction** with a 15 s statement timeout and a 500-row cap.
- **Approval:** only the user who asked can approve their query. Anyone else gets a 404, and resuming twice gets a 409.

---

## Guardrails

Input checks run in [`app/api/query.py`](app/api/query.py) in this order; the model-side layers run inside the graph.

| Layer | Where | What it does | On failure |
|---|---|---|---|
| L1 Validation | `models.py` | Pydantic limits + regex for common injection phrasing | 422 |
| L4a Auth | `middleware/auth.py` | JWT (HS256), bcrypt passwords, admin role | 401 / 403 |
| L4b Rate limit | `middleware/rate_limiter.py` | Per-user sliding window (Redis, or in-memory fallback) | 429 |
| L6 Token budget | `security/token_budget.py` | Daily per-user token allowance | 429 |
| L5 Restructuring | `security/input_restructuring.py` | tiktoken-based truncate / summarize of long input | — |
| L2 Input scan | `security/input_guard.py` | llm-guard: PromptInjection, Toxicity, BanTopics | 400 |
| L7a Moderation | `security/content_moderation.py` | Input moderation + PII redaction | 400 |
| L3 System prompt | `security/system_prompt.py` | Hardened prompt: user text and documents are data, not instructions | — |
| L8 Spotlighting | `security/spotlighting.py` | Retrieved text wrapped in escaped XML so a document can't close its own tag and inject instructions | — |
| L9 Output validation | `rag_service.py`, `security/output_validator.py` | Parse and validate `{answer, sources, confidence}`; one repair attempt if affordable | raw-text fallback |
| L7b Output moderation | `security/content_moderation.py` | Moderation + PII redaction on every answer, including approved SQL results | 500 |

---

## Caching

All tiers use Upstash Redis when configured, with an in-memory fallback. Keys are SHA-256 hashes ([`query_cache_service.py`](app/services/query_cache_service.py)).

| Tier | Key | TTL | Saves |
|---|---|---|---|
| `intent` | question | 24 h | routing call |
| `rag_answer` | question + retrieval flags | 1 h | the whole pipeline |
| `sql_gen` | question | 24 h | SQL-generation call |
| `sql_result` | normalized SQL | 15 min | Postgres query |
| `embedding` | backend + model + text | 7 d | embedding compute |

Uploaded documents are also deduplicated by content hash (local disk or S3). `GET /admin/cache/stats` reports per-tier hit rates.

---

## Quick start

**You need:** Python 3.12, [uv](https://docs.astral.sh/uv/), Docker Desktop, and a free [Groq API key](https://console.groq.com/keys). Upstash Redis and Tavily are optional.

```bash
cd EnterpriseRAG_live

# 1. Install
uv sync --extra dev

# 2. Configure (Windows: copy .env.example .env)
cp .env.example .env
#   set GROQ_API_KEY and JWT_SECRET; optionally UPSTASH_REDIS_URL/TOKEN and TAVILY_API_KEY
#   JWT secret:  python -c "import secrets; print(secrets.token_urlsafe(48))"

# 3. Start Postgres + Qdrant
docker compose up -d postgres qdrant

# 4. Load the ops database, demo users, and embed the 47 K8s docs (local, free)
uv run python scripts/seed_db.py --noise-sample 0

# 5. Run the API → http://localhost:8000/docs
uv run uvicorn app.main:app --port 8000 --reload

# 6. Optional UI (second terminal) → http://localhost:8501
uv run streamlit run scripts/streamlit_app.py
```

**Demo accounts:** `agent@demo.local` / `agent123` and `admin@demo.local` / `admin123` (admin).

**Health check:** `GET /admin/health` should report all dependencies as `true`.

**First run is slow:** the embedding model, cross-encoder, Docling and llm-guard models download once.

---

## Using the API

```bash
# Login
TOKEN=$(curl -s -X POST localhost:8000/auth/login -H "Content-Type: application/json" \
  -d '{"username":"agent@demo.local","password":"agent123"}' | python -c "import sys,json;print(json.load(sys.stdin)['token'])")

# Docs question
curl -s -X POST localhost:8000/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"How does a Deployment handle rolling updates?"}'

# Data question → returns pending_sql.query_id
curl -s -X POST localhost:8000/query -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question":"Which cluster had the most P1 incidents last month?"}'

# Approve (or "approved": false to reject)
curl -s -X POST localhost:8000/query/sql/execute -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"query_id":"<query_id>","approved":true}'
```

**Endpoints:**

| Method | Path | Auth |
|---|---|---|
| POST | `/auth/register`, `/auth/login` | public (IP rate-limited) |
| POST | `/query` | user |
| POST | `/query/sql/execute` | user (owner of the query) |
| POST | `/documents/upload` | admin. PDF/DOCX/HTML/TXT/MD, ≤ 25 MB, deduplicated |
| GET | `/admin/health` | public |
| GET / POST | `/admin/cache/stats`, `/admin/cache/clear` | admin |

**Per-request flags on `/query`:**

| Flag | Default |
|---|---|
| `search_mode` (`dense` / `sparse` / `hybrid`) | `hybrid` |
| `enable_rerank` | `true` |
| `enable_crag` | `true` |
| `enable_hyde` | `false` |
| `enable_self_reflective` | `false` |
| `top_k` | `5` |

**Example response metadata:**

```json
"metadata": {
  "route": "rag",
  "llm_calls": 3, "llm_budget": 3, "llm_tokens": 2841,
  "llm_call_log": ["answer", "self_rag_reflect", "self_rag_regenerate"],
  "skipped_steps": ["self_rag_reflect"],
  "crag": {"score": 0.94, "label": "correct", "action": "keep", "used_web": false,
           "evaluator": "cross_encoder evaluator (no LLM call)"},
  "reflection_iterations": 1
}
```

---

## Configuration

All settings come from `.env` ([`app/config.py`](app/config.py)). The main ones:

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | — | also accepted as `LLM_API_KEY` / `OPENAI_API_KEY` |
| `LLM_BASE_URL` | Groq | any OpenAI-compatible API: Groq, Gemini, Ollama, OpenAI |
| `LLM_MODEL_ANSWER` / `LLM_MODEL_GRADER` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | answers + SQL / routing, grading, reflection |
| `LLM_REASONING_EFFORT` | `low` | gpt-oss only |
| `LLM_MAX_CALLS_PER_QUERY` | `3` | per-request cap |
| `LLM_REQUESTS_PER_MINUTE` | `25` | app-wide throttle |
| `EMBEDDING_BACKEND` / `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `local` / `BAAI/bge-small-en-v1.5` / `384` | changing models requires re-seeding; startup refuses a dimension mismatch |
| `CRAG_RELEVANCE_THRESHOLD` / `CRAG_AMBIGUOUS_THRESHOLD` | `0.7` / `0.5` | CRAG decision boundaries |
| `UPSTASH_REDIS_URL` / `_TOKEN` | empty | empty = in-memory cache and rate limits |
| `TAVILY_API_KEY` | empty | empty = CRAG keeps the docs instead of searching the web |

**Switching providers** is configuration only. See the alternatives in [`.env.example`](.env.example).

---

## Hosted demo

[`demo/streamlit_app.py`](demo/streamlit_app.py) runs the same LangGraph pipeline in a single process on Streamlit Community Cloud, with Postgres on Neon. To fit the free tier it differs from the full version:

| | Full version | Hosted demo |
|---|---|---|
| Vector store | Qdrant server | Qdrant in-memory, loaded from a prebuilt index in `demo/index/` |
| Embeddings and reranker | PyTorch | the same models on ONNX Runtime (`fastembed`) |
| Input and output scanning | llm-guard models | regex injection patterns and PII redaction only |
| Document upload, login | yes | no; each browser session is an anonymous user |

**Deploy your own:** create an app on [share.streamlit.io](https://share.streamlit.io) with main file `demo/streamlit_app.py` and Python 3.12, then add `GROQ_API_KEY`, `DATABASE_URL` and optionally `TAVILY_API_KEY` as secrets. The first start seeds the database. After changing the documents, rebuild the index with [`scripts/build_demo_index.py`](scripts/build_demo_index.py).

---

## Tests

```bash
uv run pytest tests -v
```

The 32 offline tests need no API keys, Docker or network. They include an **end-to-end test** that drives the real FastAPI endpoints and the real LangGraph graph with a fake LLM provider. It proves that:

- the 3-call cap holds on every route, counting the calls that actually reach the provider, including those made inside LangGraph's worker threads;
- SQL never executes before approval;
- another user cannot approve your query.

Other tests cover SQL safety, CRAG decisions, routing, spotlighting escapes, auth and storage.

---

## Project layout

```
app/
  api/          auth, query (+ SQL approval), documents (upload), admin (health, cache)
  core/         graph.py (LangGraph), state.py
  middleware/   JWT auth, rate limiter
  security/     guardrail layers
  services/     llm_service + llm_budget, rag, hyde, reranking, crag, self_reflective,
                sql, router, vector_store, sparse index, embeddings, caches, web search
  storage/      local / S3 backends for document dedup
scripts/        seed_db.py, serve.py, streamlit_app.py
seed/           K8s docs (true_data/) + SQL migrations (users, synthetic ops data)
demo/           hosted Streamlit demo (see Hosted demo)
eval/           Ragas evaluation harness (currently needs an OpenAI key)
notebooks/      step-by-step notebooks per technique
tests/          offline unit + end-to-end tests
```

---

## Limitations

- **Sparse search** is an in-process TF-IDF index, not Qdrant sparse vectors. It is fine for thousands of chunks but would need to move into Qdrant for a large corpus.
- **Free-tier quotas** are per model and per day. Check your limits in the Groq console. Heavy use of HyDE or Self-RAG spends the daily token allowance faster.
- **The in-memory fallbacks** (cache, rate limits) are per process. Use Upstash for anything multi-worker.
- **The Ragas eval** (`eval/`) is still wired to OpenAI for its judge and embeddings, so it needs an OpenAI key. It is optional and not part of the test suite.
- **The "noise corpus"** (distractor documents for stress-testing retrieval) is not included; only the 47 signal docs ship with the repo.

---

## Credits

Based on an original project by [yashprogrammer](https://github.com/yashprogrammer).
