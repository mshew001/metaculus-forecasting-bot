"""Cost tracking and budget enforcement for LLM forecasting runs."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Conservative estimated cost per model call (4k prompt + 1.5k completion tokens, USD)
# Verified against OpenRouter pricing (Dec 2026).
ESTIMATED_CALL_COST_USD: dict[str, float] = {
    "openrouter/anthropic/claude-sonnet-5.6": 0.023,
    "openrouter/openai/gpt-5.6-terra": 0.026,
    "openrouter/google/gemini-3.1-pro-preview": 0.026,
    "openrouter/anthropic/claude-haiku-5.5": 0.0005,
    "openrouter/openai/gpt-5.4-mini": 0.010,
    "openrouter/deepseek/deepseek-r1-0528": 0.008,
}
DEFAULT_FALLBACK_CALL_COST_USD: float = 0.030


class BudgetExceededError(RuntimeError):
    """Raised when a forecasting run would exceed its configured USD budget."""


def estimate_question_cost(
    forecaster_models: tuple[str, ...],
    parser_model: str,
) -> float:
    """Return conservative estimated USD cost for forecasting one question."""
    total = 0.0
    for model in forecaster_models:
        total += ESTIMATED_CALL_COST_USD.get(model, DEFAULT_FALLBACK_CALL_COST_USD)
        total += ESTIMATED_CALL_COST_USD.get(parser_model, 0.001)
    return round(total, 5)


@dataclass
class CostGuard:
    """Tracks run-level and question-level LLM spend against hard USD caps."""

    max_cost_per_run: float = 5.00
    max_cost_per_question: float = 0.50
    total_spent: float = 0.0
    question_costs: dict[str, float] = field(default_factory=dict)

    @property
    def remaining_budget(self) -> float:
        return max(0.0, self.max_cost_per_run - self.total_spent)

    def can_start_question(self, estimated_cost: float = 0.08) -> bool:
        """Return True if starting another question fits within run & question caps."""
        if estimated_cost > self.max_cost_per_question:
            logger.warning(
                "Estimated question cost ($%.4f) exceeds per-question cap ($%.4f)",
                estimated_cost,
                self.max_cost_per_question,
            )
            return False
        if self.total_spent + estimated_cost > self.max_cost_per_run:
            logger.warning(
                "Run budget guard triggered: spent=$%.4f, est=$%.4f, cap=$%.4f",
                self.total_spent,
                estimated_cost,
                self.max_cost_per_run,
            )
            return False
        return True

    def record_question_cost(
        self,
        question_key: str,
        actual_cost: float,
        fallback_estimate: float = 0.08,
    ) -> float:
        """Record cost for a completed question (uses estimate if tracker returned 0)."""
        cost = actual_cost if actual_cost > 0 else fallback_estimate
        self.question_costs[question_key] = cost
        self.total_spent += cost
        if cost > self.max_cost_per_question:
            logger.warning(
                "Question %s cost ($%.4f) exceeded per-question cap ($%.4f)",
                question_key,
                cost,
                self.max_cost_per_question,
            )
        return cost
