"""End-to-end offline tests for AutonomousForecastBot and CLI dry-run."""

from datetime import datetime, timezone

import pytest
from forecasting_tools import (
    BinaryQuestion,
    MultipleChoiceQuestion,
    NumericQuestion,
    Percentile,
    NumericDistribution,
    PredictedOptionList,
    ReasonedPrediction,
)
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

from main import main as cli_main
from metaculus_bot.bot import AutonomousForecastBot, _extract_binary_prob_fallback
from metaculus_bot.config import load_config
from metaculus_bot.research import ResearchPipeline


def test_binary_regex_fallback():
    assert _extract_binary_prob_fallback("Analysis...\nProbability: 67.5%") == 0.675
    assert _extract_binary_prob_fallback("Probability: 100%") == 0.99
    assert _extract_binary_prob_fallback("No probability here") is None


def test_cli_offline_dry_run_exits_zero(capsys):
    rc = cli_main(["--mode", "all", "--dry-run", "--offline"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OFFLINE DRY RUN PASSED" in out
    assert "33232" in out
    assert "minibench" in out


@pytest.mark.asyncio
async def test_bot_end_to_end_binary_and_mc_mocked(monkeypatch):
    cfg = load_config(
        dry_run=True,
        env={
            "FORECASTER_MODELS": "openrouter/anthropic/claude-sonnet-5.6,openrouter/openai/gpt-5.6-terra",
            "ENABLE_RSS_FALLBACK": "false",
        },
    )
    bot = AutonomousForecastBot(
        cfg,
        research_pipeline=ResearchPipeline(enable_rss_fallback=False),
    )
    assert bot.publish_reports_to_metaculus is False

    # Mock binary forecast per ensemble member
    probs = iter([0.62, 0.70])

    async def fake_binary(self, question, research, llm):
        p = next(probs)
        return ReasonedPrediction(prediction_value=p, reasoning=f"Base rate & evidence -> {p*100:.0f}%")

    monkeypatch.setattr(AutonomousForecastBot, "_forecast_binary", fake_binary)

    q = BinaryQuestion(
        question_text="Will synthetic test event occur before July 2027?",
        page_url="https://www.metaculus.com/questions/99999/",
        id_of_post=99999,
        id_of_question=99999,
        background_info="Synthetic background.",
        resolution_criteria="Resolves Yes if event happens.",
        fine_print="",
    )
    report = await bot.forecast_question(q)
    assert report.prediction == 0.66  # median of [0.62, 0.70]
    assert "## Forecast Summary" in report.explanation
    assert "claude-sonnet-5.6" in report.explanation
    assert "gpt-5.6-terra" in report.explanation
    assert bot.cost_guard.total_spent > 0.0

    # Mock multiple-choice forecast
    mc_runs = iter(
        [
            PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name="Low", probability=0.2),
                    PredictedOption(option_name="Med", probability=0.5),
                    PredictedOption(option_name="High", probability=0.3),
                ]
            ),
            PredictedOptionList(
                predicted_options=[
                    PredictedOption(option_name="Low", probability=0.3),
                    PredictedOption(option_name="Med", probability=0.4),
                    PredictedOption(option_name="High", probability=0.3),
                ]
            ),
        ]
    )

    async def fake_mc(self, question, research, llm):
        return ReasonedPrediction(prediction_value=next(mc_runs), reasoning="MC reasoning.")

    monkeypatch.setattr(AutonomousForecastBot, "_forecast_multiple_choice", fake_mc)
    q_mc = MultipleChoiceQuestion(
        question_text="Which band will metric fall into?",
        options=["Low", "Med", "High"],
        page_url="https://www.metaculus.com/questions/99998/",
        id_of_post=99998,
        id_of_question=99998,
        background_info="Synthetic background.",
        resolution_criteria="Resolves to matching band.",
        fine_print="",
    )
    mc_report = await bot.forecast_question(q_mc)
    total_p = sum(o.probability for o in mc_report.prediction.predicted_options)
    assert pytest.approx(total_p, abs=1e-6) == 1.0
    assert "## Forecast Summary" in mc_report.explanation
