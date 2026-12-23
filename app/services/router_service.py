import json
import logging
import re
from typing import Literal

from app.config import settings
from app.services.llm_service import generate_with_json
from app.services.query_cache_service import query_cache

Intent = Literal["sql", "rag", "hybrid"]

_INTENT_SYSTEM_PROMPT = """You are an intent classifier for a Kubernetes IT-Operations and SRE AI assistant.
Classify the user question into exactly one of these categories:
- "sql": Questions about numerical data, counts, totals, sums, averages, or specific operational facts stored in a database (e.g., "how many P1 incidents last quarter", "average MTTR for network incidents", "which cluster has the most CrashLoopBackOff pods", "pods in the production namespace")
- "rag": Questions about concepts, procedures, troubleshooting steps, or general Kubernetes knowledge found in documentation or runbooks (e.g., "how to scale a deployment", "what is a StatefulSet", "kubectl rollback procedure", "P1 incident escalation process")
- "hybrid": Questions that require both operational data from the database AND conceptual knowledge from documentation (e.g., "how many image pull failure incidents occurred last month and what are the remediation steps")

Respond ONLY with a JSON object in this exact format:
{"intent": "sql"} or {"intent": "rag"} or {"intent": "hybrid"}
"""

logger = logging.getLogger(__name__)


# Rule-based fast path: saves one LLM call (of the 3-call budget) for questions
# that are clearly conceptual. Anything that smells like operational data still
# goes to the LLM classifier, because misrouting a data question is worse.
_DATA_CUES = re.compile(
    r"\b(how many|count|number of|total|sum|average|avg|mean|median|mttr|top \d+|"
    r"most|least|highest|lowest|last (week|month|quarter|year)|this (week|month)|"
    r"yesterday|today|since|between|trend|per (cluster|node|namespace)|which (cluster|node|pod|"
    r"engineer|namespace|deployment)s?|list (all|the)|show (all|me)|incidents?|alerts?|"
    r"on-?call|p[0-4]\b|prod-[\w-]+)",
    re.I,
)
_DOC_CUES = re.compile(
    r"^\s*(what is|what are|what's|how (do|does|can|should|to)|why (do|does|is|are)|"
    r"explain|describe|difference between|when should|walk me through|define)\b",
    re.I,
)


def rule_based_intent(question: str) -> Intent | None:
    """Return "rag" for unambiguous concept questions, else None (ask the LLM)."""
    if _DOC_CUES.search(question) and not _DATA_CUES.search(question):
        return "rag"
    return None


def classify_intent(question: str) -> Intent:
    cached = query_cache.get_intent(question)
    if cached in ("sql", "rag", "hybrid"):
        return cached  # type: ignore[return-value]

    fast = rule_based_intent(question)
    if fast is not None:
        query_cache.set_intent(question, fast)
        return fast

    try:
        response = generate_with_json(
            system_prompt=_INTENT_SYSTEM_PROMPT,
            user_message=question,
            model=settings.llm_model_grader,
            temperature=0.0,
            purpose="intent",
            priority="optional",  # gpt-oss reasoning needs headroom; uses LLM_MAX_TOKENS_SMALL
        )
        intent = json.loads(response.get("text", "")).get("intent", "")
        if intent in ("sql", "rag", "hybrid"):
            query_cache.set_intent(question, intent)
            return intent  # type: ignore[return-value]

        logger.error("Invalid intent returned by LLM: %s", intent)
        return "rag"
    except Exception:
        logger.exception("Intent classification failed, falling back to rag")
        return "rag"
