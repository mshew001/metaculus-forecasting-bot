"""Structured superforecasting prompts for all Metaculus question types."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _conditional_disclaimer(question: Any) -> str:
    if getattr(question, "conditional_type", None) not in ("yes", "no"):
        return ""
    return (
        "IMPORTANT (Conditional Question): Only forecast the CHILD question assuming the "
        "PARENT condition holds. Never re-forecast the parent question."
    )


def build_bound_messages(question: Any) -> tuple[str, str]:
    """Build clear human-readable lower and upper bound instructions."""
    unit = getattr(question, "unit_of_measure", None) or ""
    unit_suffix = f" {unit}" if unit else ""

    if getattr(question, "open_upper_bound", True):
        upper_msg = (
            f"Upper bound (open): the outcome is likely not higher than "
            f"{question.upper_bound}{unit_suffix}, though higher values are possible."
        )
    else:
        upper_msg = (
            f"Upper bound (HARD CLOSED): the outcome CANNOT be higher than "
            f"{question.upper_bound}{unit_suffix}."
        )

    if getattr(question, "open_lower_bound", True):
        lower_msg = (
            f"Lower bound (open): the outcome is likely not lower than "
            f"{question.lower_bound}{unit_suffix}, though lower values are possible."
        )
    else:
        lower_msg = (
            f"Lower bound (HARD CLOSED): the outcome CANNOT be lower than "
            f"{question.lower_bound}{unit_suffix}."
        )
    return lower_msg, upper_msg


def build_binary_prompt(question: Any, research: str) -> str:
    """Superforecasting prompt for binary (Yes/No) questions."""
    return f"""You are a calibrated superforecaster competing in an autonomous forecasting tournament.
Do NOT guess or copy any community prediction. Reason strictly from base rates, evidence, and resolution criteria.

Today's date (UTC): {_today_utc()}

Question:
{question.question_text}

Background:
{question.background_info or "None provided."}

Resolution Criteria:
{question.resolution_criteria or "None provided."}

Fine Print:
{question.fine_print or "None provided."}

Recent Research & News:
{research}

{_conditional_disclaimer(question)}

Provide a concise, disciplined analysis covering:
1. **Time Remaining & Resolution Path**: How much time remains and what exact event triggers Yes vs. No.
2. **Outside View (Base Rate)**: Historical base rate for similar events and the status-quo outcome if nothing changes.
3. **Inside View (Key Evidence)**: Specific recent facts from research that move the probability up or down.
4. **Scenarios**: Brief concrete scenario for No and brief concrete scenario for Yes.
5. **Calibration Check**: Avoid extreme overconfidence (stay within 1%-99% unless resolution is virtually certain).

End with a single final line in this exact format:
Probability: ZZ%
"""


def build_multiple_choice_prompt(question: Any, research: str) -> str:
    """Superforecasting prompt for multiple-choice questions."""
    options_str = ", ".join(str(opt) for opt in question.options)
    return f"""You are a calibrated superforecaster competing in an autonomous forecasting tournament.
Do NOT guess or copy any community prediction. Reason strictly from base rates, evidence, and resolution criteria.

Today's date (UTC): {_today_utc()}

Question:
{question.question_text}

Options:
{options_str}

Background:
{question.background_info or "None provided."}

Resolution Criteria:
{question.resolution_criteria or "None provided."}

Fine Print:
{question.fine_print or "None provided."}

Recent Research & News:
{research}

{_conditional_disclaimer(question)}

Provide a concise, disciplined analysis covering:
1. **Time Remaining & Resolution Criteria**: Key dates and tie-breaking rules.
2. **Outside View (Base Rates)**: Prior probability for each option before recent news.
3. **Inside View (Key Evidence)**: How recent evidence shifts probability across options.
4. **Calibration Check**: Keep probabilities strictly positive (>0%), well-calibrated, and summing to 100%.

End with probabilities for EVERY option using the exact option names, summing to 100%:
Option_Name: XX%
"""


def build_numeric_prompt(question: Any, research: str) -> str:
    """Superforecasting prompt for continuous and discrete numeric questions."""
    lower_msg, upper_msg = build_bound_messages(question)
    unit = getattr(question, "unit_of_measure", None) or "Not stated (infer from question)"
    return f"""You are a calibrated superforecaster competing in an autonomous forecasting tournament.
Do NOT guess or copy any community prediction. Reason strictly from base rates, trends, and resolution criteria.

Today's date (UTC): {_today_utc()}

Question:
{question.question_text}

Background:
{question.background_info or "None provided."}

Resolution Criteria:
{question.resolution_criteria or "None provided."}

Fine Print:
{question.fine_print or "None provided."}

Units: {unit}
{lower_msg}
{upper_msg}

Recent Research & News:
{research}

{_conditional_disclaimer(question)}

Formatting Rules:
- Express all values in the exact requested units.
- Never use scientific notation.
- Percentiles MUST be strictly increasing (Percentile 10 < 20 < 40 < 60 < 80 < 90).
- Set realistic, humble 10th-90th intervals to account for unknown unknowns.

Provide a concise analysis covering:
1. **Time Remaining & Measurement Definition**
2. **Status Quo & Current Trend**
3. **Key Evidence & Market/Expert Signals**
4. **Low-Tail Scenario (10th percentile) & High-Tail Scenario (90th percentile)**

End with your percentiles in this exact format:
Percentile 10: XX
Percentile 20: XX
Percentile 40: XX
Percentile 60: XX
Percentile 80: XX
Percentile 90: XX
"""


def build_date_prompt(question: Any, research: str) -> str:
    """Superforecasting prompt for date questions."""
    lower_msg, upper_msg = build_bound_messages(question)
    return f"""You are a calibrated superforecaster competing in an autonomous forecasting tournament.
Do NOT guess or copy any community prediction. Reason strictly from base rates, timelines, and resolution criteria.

Today's date (UTC): {_today_utc()}

Question:
{question.question_text}

Background:
{question.background_info or "None provided."}

Resolution Criteria:
{question.resolution_criteria or "None provided."}

Fine Print:
{question.fine_print or "None provided."}

{lower_msg}
{upper_msg}

Recent Research & News:
{research}

{_conditional_disclaimer(question)}

Formatting Rules:
- Use ISO date format YYYY-MM-DD for every percentile.
- Dates MUST be strictly increasing (Percentile 10 < 20 < 40 < 60 < 80 < 90).
- Keep your 10th-90th interval wide enough to account for delays and surprises.

Provide a concise analysis covering:
1. **Current Timeline & Milestones**
2. **Historical Base Rate for Delays/Acceleration**
3. **Early Scenario (10th percentile) & Late Scenario (90th percentile)**

End with your percentiles in this exact format:
Percentile 10: YYYY-MM-DD
Percentile 20: YYYY-MM-DD
Percentile 40: YYYY-MM-DD
Percentile 60: YYYY-MM-DD
Percentile 80: YYYY-MM-DD
Percentile 90: YYYY-MM-DD
"""
