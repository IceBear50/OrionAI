import pytest

from app.services.llm_budget import LLMBudgetExceeded, RequestTrace, llm_budget, current_trace


def test_optional_calls_leave_a_slot_for_the_answer():
    t = RequestTrace(max_calls=3)
    t.acquire("intent", "optional")
    t.acquire("hyde", "optional")
    with pytest.raises(LLMBudgetExceeded):
        t.acquire("crag_grade", "optional")  # would eat the answer's slot
    t.acquire("answer", "essential")
    assert t.remaining == 0 and t.skipped == ["crag_grade"]


def test_optional_may_use_last_slot_after_answer():
    t = RequestTrace(max_calls=3)
    t.acquire("answer", "essential")
    t.acquire("reflect", "optional")
    t.acquire("regenerate", "optional")
    with pytest.raises(LLMBudgetExceeded):
        t.acquire("reflect", "optional")
    with pytest.raises(LLMBudgetExceeded):
        t.acquire("anything", "essential")
    assert len(t.calls) == 3


def test_context_scoping():
    assert current_trace() is None
    with llm_budget(3) as t:
        assert current_trace() is t
    assert current_trace() is None
