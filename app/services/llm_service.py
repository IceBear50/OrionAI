"""Single gateway for every chat-completion call.

Works with any OpenAI-compatible provider (Groq by default). Every call goes
through the per-request budget and the requests-per-minute throttle in
``llm_budget``, so no code path can exceed the configured limits.
"""

from __future__ import annotations

import re

from loguru import logger
from openai import BadRequestError, OpenAI

from app.config import settings
from app.services.llm_budget import Priority, current_trace, throttle

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S)


def make_client() -> OpenAI:
    """OpenAI SDK client pointed at whichever OpenAI-compatible provider is configured."""
    return OpenAI(
        # Local servers like Ollama ignore the key, but the SDK requires a non-empty one.
        api_key=settings.openai_api_key or "not-needed",
        base_url=settings.openai_base_url or None,
        max_retries=3,  # SDK backs off on 429/5xx and honours Retry-After
        timeout=60,
    )


openai_client = make_client()


def _extra_body(model: str) -> dict | None:
    # gpt-oss models reason before answering; "low" keeps latency and token use
    # (which counts toward Groq's per-minute/day token limits) small.
    if "gpt-oss" in model and settings.llm_reasoning_effort:
        return {"reasoning_effort": settings.llm_reasoning_effort}
    return None


def _call(
    *,
    system_prompt: str,
    user_message: str,
    model: str,
    temperature: float,
    max_tokens: int,
    purpose: str,
    priority: Priority,
    json_mode: bool,
) -> dict:
    trace = current_trace()
    if trace is not None:
        trace.acquire(purpose, priority)  # raises LLMBudgetExceeded when over budget
    throttle.wait(settings.llm_requests_per_minute)

    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message or "(see instructions above)"},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    extra = _extra_body(model)
    if extra:
        kwargs["extra_body"] = extra

    if json_mode:
        try:
            response = openai_client.chat.completions.create(
                **kwargs, response_format={"type": "json_object"}
            )
        except BadRequestError:
            # Some providers/models lack JSON mode; prompts already ask for JSON
            # and every caller parses defensively. Not charged a second budget slot.
            logger.warning("Provider rejected JSON mode for {}; retrying without it", model)
            response = openai_client.chat.completions.create(**kwargs)
    else:
        response = openai_client.chat.completions.create(**kwargs)

    text = _THINK_RE.sub("", response.choices[0].message.content or "").strip()
    usage = {
        "prompt_tokens": response.usage.prompt_tokens if response.usage else 0,
        "completion_tokens": response.usage.completion_tokens if response.usage else 0,
        "total_tokens": response.usage.total_tokens if response.usage else 0,
    }
    if trace is not None:
        trace.record_tokens(usage["total_tokens"])
    logger.debug("LLM {} [{}] {} tokens", purpose, model, usage["total_tokens"])
    return {"text": text, "usage": usage}


def generate(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    temperature: float = 0.0,
    *,
    purpose: str = "answer",
    priority: Priority = "essential",
    max_tokens: int | None = None,
) -> dict:
    """Free-text completion (answers, SQL, HyDE). Defaults to the answer model."""
    return _call(
        system_prompt=system_prompt,
        user_message=user_message,
        model=model or settings.llm_model_answer,
        temperature=temperature,
        max_tokens=max_tokens or settings.llm_max_tokens_answer,
        purpose=purpose,
        priority=priority,
        json_mode=False,
    )


def generate_with_json(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    temperature: float = 0.0,
    *,
    purpose: str = "grader",
    priority: Priority = "optional",
    max_tokens: int | None = None,
) -> dict:
    """JSON-mode completion for small control decisions. Defaults to the grader model."""
    return _call(
        system_prompt=system_prompt,
        user_message=user_message,
        model=model or settings.llm_model_grader,
        temperature=temperature,
        max_tokens=max_tokens or settings.llm_max_tokens_small,
        purpose=purpose,
        priority=priority,
        json_mode=True,
    )
