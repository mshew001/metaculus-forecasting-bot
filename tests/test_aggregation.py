"""Unit tests for calibration, bounds enforcement, aggregation, and comment formatting."""

from datetime import datetime, timezone

import pytest

from metaculus_bot.aggregation import (
    aggregate_binary_probabilities,
    aggregate_multiple_choice,
    clamp_binary_probability,
    format_reasoning_comment,
    normalize_option_probabilities,
    sanitize_date_percentiles,
    sanitize_numeric_percentiles,
)


def test_clamp_binary_probability():
    assert clamp_binary_probability(0.0) == 0.01
    assert clamp_binary_probability(1.0) == 0.99
    assert clamp_binary_probability(65.0) == 0.65
    assert clamp_binary_probability(0.42) == 0.42
    with pytest.raises(ValueError):
        clamp_binary_probability(float("nan"))


def test_aggregate_binary_median_and_trimmed_mean():
    assert aggregate_binary_probabilities([0.20, 0.55, 0.95]) == 0.55
    # 5 values: drop 0.05 and 0.95 -> mean(0.40, 0.50, 0.60) = 0.50
    assert aggregate_binary_probabilities([0.05, 0.40, 0.50, 0.60, 0.95]) == 0.50


def test_multiple_choice_normalization_and_aggregation():
    opts = ["A", "B", "C"]
    norm = normalize_option_probabilities({"A": 80, "B": 20, "C": 0}, opts)
    assert pytest.approx(sum(norm.values()), abs=1e-9) == 1.0
    assert norm["C"] > 0.0

    agg = aggregate_multiple_choice(
        [
            {"A": 0.6, "B": 0.3, "C": 0.1},
            {"A": 0.5, "B": 0.35, "C": 0.15},
            {"A": 0.55, "B": 0.25, "C": 0.20},
        ],
        opts,
    )
    assert pytest.approx(sum(agg.values()), abs=1e-9) == 1.0
    assert agg["A"] > agg["B"] > agg["C"] > 0.0


def test_sanitize_numeric_percentiles_closed_bounds_and_monotonicity():
    raw = [(0.1, -5.0), (0.2, 10.0), (0.4, 10.0), (0.6, 50.0), (0.8, 99.999999), (0.9, 150.0)]
    clean = sanitize_numeric_percentiles(
        raw,
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
    )
    vals = [v for _, v in clean]
    assert all(0.0 < v < 100.0 for v in vals)
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))


def test_sanitize_date_percentiles_monotonic():
    d1 = datetime(2027, 2, 1, tzinfo=timezone.utc)
    d2 = datetime(2027, 2, 1, tzinfo=timezone.utc)
    d3 = datetime(2027, 4, 15, tzinfo=timezone.utc)
    clean = sanitize_date_percentiles([(0.1, d1), (0.5, d2), (0.9, d3)])
    dates = [d for _, d in clean]
    assert dates[0] < dates[1] < dates[2]


def test_format_reasoning_comment_contains_required_sections():
    comment = format_reasoning_comment(
        question_text="Will X happen in 2027?",
        final_prediction_str="62.0%",
        model_forecasts=[
            ("openrouter/anthropic/claude-sonnet-5.6", "62.0%", "Base rate analysis..."),
            ("openrouter/openai/gpt-5.6-terra", "60.0%", "Trend analysis..."),
        ],
        research_summary="Headline 1 (Reuters)",
        cost_usd=0.075,
        minutes_taken=0.25,
    )
    assert "## Forecast Summary" in comment
    assert "**Final Forecast:** 62.0%" in comment
    assert "## Key Evidence & Research" in comment
    assert "## Detailed Model Reasoning" in comment
    assert "no human in the loop" in comment
