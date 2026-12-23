"""Per-request LLM call budget + a provider-wide requests-per-minute throttle.

Why: free-tier providers (Groq) cap requests/tokens per minute and per day. Every
/query request gets a hard budget of ``LLM_MAX_CALLS_PER_QUERY`` (default 3) calls.

Priority rule — one call is always held back for the answer:
* ``essential`` calls (final answer, SQL generation, hybrid synthesis) may use any
  remaining slot.
* ``optional`` calls (intent routing, HyDE, CRAG grading, Self-RAG reflection,
  output-repair retries) may only run while at least 2 slots remain, or after the
  essential call has already happened. Otherwise they raise ``LLMBudgetExceeded``
  and the caller degrades gracefully (and records the skipped step).

Outside a request (eval scripts, notebooks) there is no budget: calls are unlimited
but still throttled.
"""

from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal

Priority = Literal["essential", "optional"]


class LLMBudgetExceeded(RuntimeError):
    """Raised instead of making an LLM call the request can no longer afford."""


@dataclass
class RequestTrace:
    max_calls: int
    calls: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    essential_done: bool = False
    crag: dict | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def remaining(self) -> int:
        return self.max_calls - len(self.calls)

    def acquire(self, purpose: str, priority: Priority) -> None:
        with self._lock:
            if priority == "essential":
                allowed = self.remaining >= 1
            else:
                allowed = self.remaining >= 2 or (self.essential_done and self.remaining >= 1)
            if not allowed:
                self.skipped.append(purpose)
                raise LLMBudgetExceeded(f"LLM budget exhausted; skipped '{purpose}'")
            self.calls.append({"purpose": purpose, "tokens": 0})
            if priority == "essential":
                self.essential_done = True

    def record_tokens(self, tokens: int) -> None:
        with self._lock:
            if self.calls:
                self.calls[-1]["tokens"] = tokens

    def skip(self, step: str) -> None:
        with self._lock:
            self.skipped.append(step)

    def as_metadata(self) -> dict:
        return {
            "llm_calls": len(self.calls),
            "llm_budget": self.max_calls,
            "llm_tokens": sum(c["tokens"] for c in self.calls),
            "llm_call_log": [c["purpose"] for c in self.calls],
            "skipped_steps": list(self.skipped),
            "crag": self.crag,
        }


# Holds a *mutable* RequestTrace, so updates made inside LangGraph worker threads
# (which run on a copy of the context) are still visible to the endpoint.
_current: contextvars.ContextVar[RequestTrace | None] = contextvars.ContextVar(
    "llm_request_trace", default=None
)


def current_trace() -> RequestTrace | None:
    return _current.get()


@contextmanager
def llm_budget(max_calls: int):
    trace = RequestTrace(max_calls=max_calls)
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


def record_skip(step: str) -> None:
    trace = current_trace()
    if trace is not None:
        trace.skip(step)


# --------------------------------------------------------------------------- throttle


class _RpmThrottle:
    """Process-wide sliding-window limiter: blocks until a request slot is free."""

    def __init__(self) -> None:
        self._hits: deque[float] = deque()
        self._lock = threading.Lock()

    def wait(self, rpm: int, max_wait: float = 60.0) -> None:
        if rpm <= 0:
            return
        deadline = time.monotonic() + max_wait
        while True:
            with self._lock:
                now = time.monotonic()
                while self._hits and self._hits[0] <= now - 60:
                    self._hits.popleft()
                if len(self._hits) < rpm:
                    self._hits.append(now)
                    return
                sleep_for = 60 - (now - self._hits[0]) + 0.05
            if time.monotonic() + sleep_for > deadline:
                raise LLMBudgetExceeded("Provider requests-per-minute limit reached; try again shortly")
            time.sleep(sleep_for)


throttle = _RpmThrottle()
