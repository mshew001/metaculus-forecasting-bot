"""Unit tests for LLM cost estimation and budget guard."""

from metaculus_bot.config import DEFAULT_FORECASTER_MODELS, DEFAULT_PARSER_MODEL
from metaculus_bot.cost_guard import CostGuard, estimate_question_cost


def test_estimate_default_ensemble_cost_is_budget_friendly():
    cost = estimate_question_cost(DEFAULT_FORECASTER_MODELS, DEFAULT_PARSER_MODEL)
    # 3 frontier models + 3 haiku parses should stay well under $0.10/question
    assert 0.04 < cost < 0.10
    # Full 60-question MiniBench round should be well under $15
    assert cost * 60 < 10.0


def test_cost_guard_enforces_per_question_and_per_run_caps():
    guard = CostGuard(max_cost_per_run=0.20, max_cost_per_question=0.10)
    assert guard.can_start_question(0.15) is False  # exceeds per-question cap
    assert guard.can_start_question(0.08) is True

    guard.record_question_cost("q1", actual_cost=0.08)
    guard.record_question_cost("q2", actual_cost=0.08)
    assert guard.total_spent == 0.16
    assert guard.can_start_question(0.08) is False  # 0.16 + 0.08 > 0.20
