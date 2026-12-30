"""Bounded, serialized LLM calls with retries for temporary credit reservations."""

from __future__ import annotations

import asyncio
import logging
import random
import time
import weakref
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from forecasting_tools import GeneralLlm
from forecasting_tools.ai_models.resource_managers.hard_limit_manager import HardLimitExceededError

from metaculus_bot.config import DEFAULT_FORECASTER_MODELS, DEFAULT_PARSER_MODEL
from metaculus_bot.cost_guard import (
    DEFAULT_FALLBACK_CALL_COST_USD,
    ESTIMATED_CALL_COST_USD,
    BudgetExceededError,
    CostGuard,
)
from metaculus_bot.credits import is_inflight_credit_error, is_insufficient_credit_error

logger = logging.getLogger(__name__)

CREDIT_RETRY_DELAYS = (5.0, 10.0, 20.0, 40.0)
_locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _call_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _locks.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _locks[loop] = lock
    return lock


@dataclass
class QuestionMeter:
    guard: CostGuard
    spent: float = 0.0
    calls: int = 0
    credit_blocked: bool = False


active_meter: ContextVar[QuestionMeter | None] = ContextVar("active_meter", default=None)


def reasoning_options(model: str, *, auxiliary: bool = False) -> dict[str, Any]:
    """Use bounded reasoning effort without a separate thinking-token budget."""
    if auxiliary and model == DEFAULT_PARSER_MODEL:
        return {"extra_body": {"reasoning": {"enabled": False}}}
    if model in DEFAULT_FORECASTER_MODELS:
        return {"extra_body": {"reasoning": {"effort": "low" if auxiliary else "medium"}}}
    return {}


class BoundedLlm(GeneralLlm):
    async def _invoke_with_request_cost_time_and_token_limits_and_retry(
        self, prompt: Any
    ) -> Any:
        """Keep normal retries, but don't multiply credit or budget failures."""
        for attempt in range(self.allowed_tries):
            try:
                return await self._mockable_direct_call_to_model(prompt)
            except (BudgetExceededError, HardLimitExceededError):
                raise
            except Exception as exc:
                meter = active_meter.get()
                if (
                    is_inflight_credit_error(exc)
                    or is_insufficient_credit_error(exc)
                    or (meter is not None and meter.credit_blocked)
                    or attempt + 1 >= self.allowed_tries
                ):
                    raise
                delay = random.uniform(5, min(60, (2 ** (attempt + 1)) * 10))
                logger.warning(
                    "LLM call to %s failed (%s); retrying in %.0fs.",
                    self.model, type(exc).__name__, delay,
                )
                await asyncio.sleep(delay)
        raise RuntimeError("LLM retry loop ended unexpectedly")

    async def _call_litellm(self, prompt: Any) -> Any:
        async with _call_lock():
            meter = active_meter.get()
            for attempt in range(len(CREDIT_RETRY_DELAYS) + 1):
                if meter is not None:
                    if meter.credit_blocked:
                        raise RuntimeError(
                            "Skipping LLM call because OpenRouter credit requests failed."
                        )
                    guard = meter.guard
                    if meter.calls and (
                        meter.spent >= guard.max_cost_per_question
                        or guard.total_spent + meter.spent >= guard.max_cost_per_run
                    ):
                        raise BudgetExceededError(
                            "Cost guard stopped an additional LLM call: "
                            f"question={meter.spent:.4f}/{guard.max_cost_per_question:.2f} USD, "
                            f"run={guard.total_spent + meter.spent:.4f}/{guard.max_cost_per_run:.2f} USD"
                        )
                try:
                    started = time.monotonic()
                    response = await super()._call_litellm(prompt)
                except Exception as exc:
                    if is_inflight_credit_error(exc):
                        if attempt < len(CREDIT_RETRY_DELAYS):
                            delay = CREDIT_RETRY_DELAYS[attempt]
                            logger.warning(
                                "OpenRouter credit is held by in-flight requests; "
                                "retrying %s in %.0fs (%d/%d).",
                                self.model, delay, attempt + 1, len(CREDIT_RETRY_DELAYS),
                            )
                            await asyncio.sleep(delay)
                            continue
                        logger.warning(
                            "OpenRouter in-flight credit retries exhausted for %s.", self.model
                        )
                        if meter is not None:
                            meter.credit_blocked = True
                        raise
                    if is_insufficient_credit_error(exc) and meter is not None:
                        meter.credit_blocked = True
                    raise

                usage = getattr(response, "usage", None)
                cost = float(
                    (getattr(response, "_hidden_params", {}) or {}).get("response_cost") or 0
                )
                if cost <= 0 and usage is not None:
                    try:
                        cost = float(getattr(usage, "cost", 0) or 0)
                    except (TypeError, ValueError):
                        cost = 0.0
                tracked = cost if cost > 0 else ESTIMATED_CALL_COST_USD.get(
                    self.model, DEFAULT_FALLBACK_CALL_COST_USD
                )
                if meter is not None:
                    meter.calls += 1
                    meter.spent += tracked

                choices = getattr(response, "choices", None) or []
                finish = getattr(choices[0], "finish_reason", None) if choices else None
                logger.info(
                    "LLM %s completed in %.1fs: prompt_tokens=%s completion_tokens=%s "
                    "max_tokens=%s finish_reason=%s cost=%.5f USD",
                    self.model,
                    time.monotonic() - started,
                    getattr(usage, "prompt_tokens", None),
                    getattr(usage, "completion_tokens", None),
                    self.litellm_kwargs.get("max_tokens"),
                    finish,
                    tracked,
                )
                return response
        raise RuntimeError("LLM retry loop ended unexpectedly")
