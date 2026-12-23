"""Calibration, bounds enforcement, ensemble aggregation, and comment formatting."""

from __future__ import annotations

import math
import statistics
from datetime import datetime, timedelta, timezone
from typing import Sequence

DEFAULT_MIN_BINARY_PROB = 0.01
DEFAULT_MAX_BINARY_PROB = 0.99
DEFAULT_MIN_OPTION_PROB = 0.005


def clamp_binary_probability(
    prob: float,
    min_prob: float = DEFAULT_MIN_BINARY_PROB,
    max_prob: float = DEFAULT_MAX_BINARY_PROB,
) -> float:
    """Clamp a binary probability to [min_prob, max_prob] to avoid log-score blowups."""
    if math.isnan(prob) or math.isinf(prob):
        raise ValueError(f"Invalid binary probability: {prob}")
    if prob > 1.0 and prob <= 100.0:
        prob = prob / 100.0
    return max(min_prob, min(max_prob, float(prob)))


def aggregate_binary_probabilities(
    probs: Sequence[float],
    *,
    min_prob: float = DEFAULT_MIN_BINARY_PROB,
    max_prob: float = DEFAULT_MAX_BINARY_PROB,
) -> float:
    """Aggregate ensemble binary probabilities using median (or trimmed mean for >=5)."""
    if not probs:
        raise ValueError("Cannot aggregate an empty list of binary probabilities")
    clamped = [clamp_binary_probability(p, min_prob, max_prob) for p in probs]
    if len(clamped) >= 5:
        trimmed = sorted(clamped)[1:-1]
        agg = sum(trimmed) / len(trimmed)
    else:
        agg = statistics.median(clamped)
    return round(clamp_binary_probability(agg, min_prob, max_prob), 4)


def normalize_option_probabilities(
    option_probs: dict[str, float],
    options: Sequence[str],
    min_prob: float = DEFAULT_MIN_OPTION_PROB,
) -> dict[str, float]:
    """Ensure every option has a positive probability and the distribution sums to 1.0."""
    if not options:
        raise ValueError("Options list cannot be empty")
    raw: dict[str, float] = {}
    for opt in options:
        val = float(option_probs.get(opt, 0.0))
        if math.isnan(val) or math.isinf(val) or val < 0.0:
            val = 0.0
        raw[opt] = val

    total = sum(raw.values())
    if total <= 0.0:
        uniform = 1.0 / len(options)
        return {opt: uniform for opt in options}

    normalized = {opt: max(min_prob, raw[opt] / total) for opt in options}
    norm_total = sum(normalized.values())
    return {opt: normalized[opt] / norm_total for opt in options}


def aggregate_multiple_choice(
    predictions: Sequence[dict[str, float]],
    options: Sequence[str],
    min_prob: float = DEFAULT_MIN_OPTION_PROB,
) -> dict[str, float]:
    """Aggregate multiple-choice probability dicts via per-option median + renormalization."""
    if not predictions:
        raise ValueError("Cannot aggregate an empty list of multiple-choice predictions")
    normalized_runs = [
        normalize_option_probabilities(pred, options, min_prob=min_prob)
        for pred in predictions
    ]
    medians = {
        opt: statistics.median(run[opt] for run in normalized_runs)
        for opt in options
    }
    return normalize_option_probabilities(medians, options, min_prob=min_prob)


def sanitize_numeric_percentiles(
    percentile_pairs: Sequence[tuple[float, float]],
    *,
    lower_bound: float,
    upper_bound: float,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> list[tuple[float, float]]:
    """Enforce closed bounds and strict monotonicity on (percentile, value) pairs."""
    if not percentile_pairs:
        raise ValueError("Percentile list cannot be empty")

    span = max(abs(upper_bound - lower_bound), 1e-6)
    eps = max(span * 1e-6, 1e-9)

    sorted_pairs = sorted(percentile_pairs, key=lambda kv: kv[0])
    sanitized: list[tuple[float, float]] = []

    for p, val in sorted_pairs:
        v = float(val)
        if not open_lower_bound:
            v = max(lower_bound + eps, v)
        if not open_upper_bound:
            v = min(upper_bound - eps, v)
        sanitized.append((float(p), v))

    for i in range(1, len(sanitized)):
        prev_p, prev_v = sanitized[i - 1]
        cur_p, cur_v = sanitized[i]
        if cur_v <= prev_v:
            cur_v = prev_v + eps
            if not open_upper_bound and cur_v >= upper_bound:
                cur_v = upper_bound - eps * (len(sanitized) - i)
            sanitized[i] = (cur_p, cur_v)

    if not open_upper_bound:
        for i in range(len(sanitized) - 2, -1, -1):
            cur_p, cur_v = sanitized[i]
            next_p, next_v = sanitized[i + 1]
            if cur_v >= next_v:
                cur_v = max(lower_bound + eps * (i + 1), next_v - eps)
                sanitized[i] = (cur_p, cur_v)

    return sanitized


def sanitize_date_percentiles(
    date_pairs: Sequence[tuple[float, datetime]],
    *,
    lower_bound: datetime | None = None,
    upper_bound: datetime | None = None,
    open_lower_bound: bool = True,
    open_upper_bound: bool = True,
) -> list[tuple[float, datetime]]:
    """Enforce closed date bounds and strict monotonicity on (percentile, datetime) pairs."""
    if not date_pairs:
        raise ValueError("Date percentile list cannot be empty")

    def _ensure_utc(dt: datetime) -> datetime:
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    lb = _ensure_utc(lower_bound) if lower_bound is not None else None
    ub = _ensure_utc(upper_bound) if upper_bound is not None else None
    min_step = timedelta(hours=1)

    sorted_pairs = sorted(date_pairs, key=lambda kv: kv[0])
    sanitized: list[tuple[float, datetime]] = []

    for p, dt in sorted_pairs:
        d = _ensure_utc(dt)
        if not open_lower_bound and lb is not None and d <= lb:
            d = lb + min_step
        if not open_upper_bound and ub is not None and d >= ub:
            d = ub - min_step
        sanitized.append((float(p), d))

    for i in range(1, len(sanitized)):
        prev_p, prev_d = sanitized[i - 1]
        cur_p, cur_d = sanitized[i]
        if cur_d <= prev_d:
            cur_d = prev_d + min_step
            sanitized[i] = (cur_p, cur_d)

    return sanitized


def format_reasoning_comment(
    *,
    question_text: str,
    final_prediction_str: str,
    model_forecasts: Sequence[tuple[str, str, str]],
    research_summary: str,
    cost_usd: float,
    minutes_taken: float,
    bot_name: str = "AutonomousForecastBot",
) -> str:
    """
    Format a clean, structured, FutureEval-compliant Metaculus reasoning comment.

    model_forecasts: sequence of (model_name, readable_prediction, rationale_text)
    """
    lines: list[str] = [
        "## Forecast Summary",
        f"- **Final Forecast:** {final_prediction_str}",
        f"- **Ensemble Size:** {len(model_forecasts)} model(s)",
        f"- **Estimated Cost:** ${cost_usd:.4f} | **Runtime:** {minutes_taken:.2f} min",
        "",
        "### Ensemble Breakdown",
    ]
    for model_name, pred_str, _ in model_forecasts:
        lines.append(f"- `{model_name}`: **{pred_str}**")

    research_block = research_summary.strip() if research_summary else "No external news retrieved."
    if len(research_block) > 4000:
        research_block = research_block[:4000] + "\n...[research truncated]..."

    lines.extend(
        [
            "",
            "## Key Evidence & Research",
            research_block,
            "",
            "## Detailed Model Reasoning",
        ]
    )

    for idx, (model_name, pred_str, rationale) in enumerate(model_forecasts, start=1):
        clean_rationale = rationale.strip()
        if len(clean_rationale) > 8000:
            clean_rationale = clean_rationale[:8000] + "\n...[rationale truncated]..."
        lines.extend(
            [
                f"### Forecaster {idx}: `{model_name}` ({pred_str})",
                clean_rationale,
                "",
            ]
        )

    lines.append(
        f"---\n*Generated autonomously by `{bot_name}` (no human in the loop; "
        "community prediction not consulted).*"
    )

    full = "\n".join(lines)
    max_len = 140_000
    if len(full) > max_len:
        full = full[:max_len] + "\n\n---\n*[Comment truncated to fit Metaculus size limit.]*"
    return full
