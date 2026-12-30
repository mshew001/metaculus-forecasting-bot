"""OpenRouter credit checks and recognition of credit-related errors."""

from __future__ import annotations

import logging
import math
from typing import Any

import requests

logger = logging.getLogger(__name__)


def _walk(exc: BaseException):
    seen: set[int] = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if isinstance(current, BaseExceptionGroup):
            stack.extend(current.exceptions)
        for linked in (current.__cause__, current.__context__):
            if linked is not None:
                stack.append(linked)


def is_inflight_credit_error(exc: BaseException) -> bool:
    for current in _walk(exc):
        text = str(current).lower()
        if ("in-flight" in text or "in flight" in text or "inflight" in text) and (
            "credit" in text or "available" in text or "exceed" in text
        ):
            return True
    return False


def is_insufficient_credit_error(exc: BaseException) -> bool:
    if is_inflight_credit_error(exc):
        return False
    for current in _walk(exc):
        text = str(current).lower()
        if getattr(current, "status_code", None) == 402 or (
            "insufficient credits" in text
            or "requires more credits" in text
            or "exceed your available credits" in text
        ):
            return True
    return False


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def get_remaining_credit(api_key: str | None) -> float | None:
    """Return the lower of account credit and the key's remaining limit.

    Returns None if neither endpoint can be read. Never logs credentials.
    """
    if not api_key:
        return None
    values: list[float] = []
    headers = {"Authorization": f"Bearer {api_key}"}
    for endpoint in ("credits", "key"):
        try:
            response = requests.get(
                f"https://openrouter.ai/api/v1/{endpoint}",
                headers=headers,
                timeout=15,
            )
            response.raise_for_status()
            data = response.json().get("data") or {}
            if endpoint == "credits":
                total = _number(data.get("total_credits"))
                usage = _number(data.get("total_usage"))
                if total is not None and usage is not None:
                    values.append(total - usage)
            else:
                remaining = _number(data.get("limit_remaining"))
                if remaining is not None:
                    values.append(remaining)
        except Exception as exc:
            logger.warning(
                "Could not read OpenRouter /%s (%s).", endpoint, type(exc).__name__
            )
    return min(values) if values else None


class CreditMonitor:
    def __init__(self, api_key: str | None, minimum: float = 0.75) -> None:
        self.api_key = api_key
        self.minimum = minimum
        self.remaining: float | None = None
        self.blocked = False

    def check(self) -> bool:
        self.remaining = get_remaining_credit(self.api_key)
        self.blocked = False
        if self.remaining is None:
            logger.warning(
                "OpenRouter credit balance is unavailable; continuing only with "
                "sequential, token-limited requests and the existing cost guards."
            )
            return True
        logger.info(
            "OpenRouter remaining credit: $%.4f (minimum $%.2f)",
            self.remaining,
            self.minimum,
        )
        return self.available()

    def record_spend(self, cost: float) -> None:
        if self.remaining is not None:
            self.remaining -= cost

    def available(self) -> bool:
        if self.blocked:
            return False
        if self.remaining is not None and self.remaining < self.minimum:
            logger.warning(
                "OpenRouter remaining credit $%.4f is below the minimum $%.2f. "
                "Skipping LLM forecasting without publishing; the next cycle will check again.",
                self.remaining,
                self.minimum,
            )
            self.blocked = True
            return False
        return True
