"""Test env: never touch real services, regardless of what's in a local .env."""

import os

os.environ.update(
    {
        "JWT_SECRET": "test-secret-" + "x" * 32,
        "GROQ_API_KEY": "gsk_test",
        "UPSTASH_REDIS_URL": "",
        "UPSTASH_REDIS_TOKEN": "",
        "TAVILY_API_KEY": "",
        "LLM_REQUESTS_PER_MINUTE": "0",  # no throttling in tests
    }
)
