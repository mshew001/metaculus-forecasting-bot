"""Configuration and tournament target resolution for the Metaculus bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

RunMode = Literal["all", "spring", "minibench", "market_pulse", "test"]

# Verified Metaculus tournament IDs / slugs (Dec 2026)
# Explicitly pinned so we NEVER fall back to forecasting-tools' Fall 2026 ID (33121).
DEFAULT_SPRING_FUTUREEVAL_ID: int = 33232  # slug: spring-futureeval-2027
DEFAULT_MINIBENCH_ID: str = "minibench"  # Metaculus API auto-resolves active MiniBench
DEFAULT_TESTING_AREA_ID: int = 32977  # slug: bot-testing-area
DEFAULT_PRACTICE_QUESTION_ID: int = 47325  # Spring 2027 practice question

DEFAULT_FORECASTER_MODELS: tuple[str, ...] = (
    "openrouter/anthropic/claude-sonnet-5.6",
    "openrouter/openai/gpt-5.6-terra",
    "openrouter/google/gemini-3.1-pro-preview",
)
DEFAULT_PARSER_MODEL: str = "openrouter/anthropic/claude-haiku-5.5"
DEFAULT_SUMMARIZER_MODEL: str = "openrouter/anthropic/claude-haiku-5.5"


def _parse_tournament_id(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    return cleaned


def normalize_openrouter_model(model: str) -> str:
    """Ensure model strings are prefixed with 'openrouter/' for LiteLLM/GeneralLlm."""
    cleaned = model.strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty")
    if cleaned.startswith("openrouter/"):
        return cleaned
    return f"openrouter/{cleaned}"


@dataclass(frozen=True)
class TournamentTarget:
    """A single Metaculus tournament target."""

    name: str
    tournament_id: int | str
    skip_previously_forecasted: bool = True
    url: str = ""


@dataclass(frozen=True)
class BotConfig:
    """Runtime configuration for the autonomous forecasting bot."""

    metaculus_token: str | None = None
    openrouter_api_key: str | None = None
    asknews_client_id: str | None = None
    asknews_secret: str | None = None

    spring_tournament_id: int | str = DEFAULT_SPRING_FUTUREEVAL_ID
    minibench_tournament_id: int | str = DEFAULT_MINIBENCH_ID
    market_pulse_tournament_id: int | str | None = None
    testing_tournament_id: int | str = DEFAULT_TESTING_AREA_ID

    forecaster_models: tuple[str, ...] = DEFAULT_FORECASTER_MODELS
    parser_model: str = DEFAULT_PARSER_MODEL
    summarizer_model: str = DEFAULT_SUMMARIZER_MODEL

    temperature: float = 0.3
    llm_timeout_seconds: int = 90
    llm_allowed_tries: int = 2
    max_concurrent_questions: int = 1
    forecaster_max_tokens: int = 4000
    parser_max_tokens: int = 1000
    summarizer_max_tokens: int = 1000
    min_openrouter_credit: float = 0.75

    max_cost_per_run: float = 5.00
    max_cost_per_question: float = 0.50
    enable_rss_fallback: bool = True

    dry_run: bool = False
    max_questions: int | None = None

    @property
    def has_asknews_credentials(self) -> bool:
        return bool(self.asknews_client_id and self.asknews_secret)

    def resolve_tournaments(self, mode: RunMode) -> list[TournamentTarget]:
        """Return ordered tournament targets for the chosen run mode."""
        spring = TournamentTarget(
            name="FutureEval Spring 2027",
            tournament_id=self.spring_tournament_id,
            skip_previously_forecasted=True,
            url="https://www.metaculus.com/tournament/spring-futureeval-2027/",
        )
        minibench = TournamentTarget(
            name="MiniBench",
            tournament_id=self.minibench_tournament_id,
            skip_previously_forecasted=True,
            url="https://www.metaculus.com/tournament/minibench/",
        )
        testing = TournamentTarget(
            name="Bot Testing Area",
            tournament_id=self.testing_tournament_id,
            skip_previously_forecasted=False,
            url="https://www.metaculus.com/tournament/bot-testing-area/",
        )

        if mode == "spring":
            return [spring]
        if mode == "minibench":
            return [minibench]
        if mode == "test":
            return [testing]
        if mode == "market_pulse":
            if self.market_pulse_tournament_id is None:
                return []
            return [
                TournamentTarget(
                    name="Market Pulse",
                    tournament_id=self.market_pulse_tournament_id,
                    skip_previously_forecasted=True,
                    url=f"https://www.metaculus.com/tournament/{self.market_pulse_tournament_id}/",
                )
            ]
        if mode == "all":
            targets = [spring, minibench]
            if self.market_pulse_tournament_id is not None:
                targets.append(
                    TournamentTarget(
                        name="Market Pulse",
                        tournament_id=self.market_pulse_tournament_id,
                        skip_previously_forecasted=True,
                        url=f"https://www.metaculus.com/tournament/{self.market_pulse_tournament_id}/",
                    )
                )
            return targets
        raise ValueError(f"Unsupported run mode: {mode}")


def load_config(
    *,
    dry_run: bool = False,
    max_questions: int | None = None,
    env: dict[str, str] | None = None,
) -> BotConfig:
    """Build BotConfig from environment variables."""
    source = env if env is not None else os.environ

    raw_models = source.get("FORECASTER_MODELS", "").strip()
    if raw_models:
        models = tuple(
            normalize_openrouter_model(m)
            for m in raw_models.split(",")
            if m.strip()
        )
    else:
        models = DEFAULT_FORECASTER_MODELS

    parser_model = normalize_openrouter_model(
        source.get("PARSER_MODEL", "").strip() or DEFAULT_PARSER_MODEL
    )
    summarizer_model = normalize_openrouter_model(
        source.get("SUMMARIZER_MODEL", "").strip() or DEFAULT_SUMMARIZER_MODEL
    )

    spring_id = _parse_tournament_id(source.get("SPRING_FUTUREEVAL_TOURNAMENT_ID"))
    minibench_id = _parse_tournament_id(source.get("MINIBENCH_TOURNAMENT_ID"))
    market_pulse_id = _parse_tournament_id(source.get("MARKET_PULSE_TOURNAMENT_ID"))
    testing_id = _parse_tournament_id(source.get("TESTING_TOURNAMENT_ID"))

    max_cost_run = float(source.get("MAX_COST_PER_RUN", "").strip() or "5.00")
    max_cost_q = float(source.get("MAX_COST_PER_QUESTION", "").strip() or "0.50")
    min_credit = float(source.get("MIN_OPENROUTER_CREDIT", "").strip() or "0.75")
    rss_raw = source.get("ENABLE_RSS_FALLBACK", "true").strip().lower()
    enable_rss = rss_raw not in {"0", "false", "no", "off"}

    return BotConfig(
        metaculus_token=source.get("METACULUS_TOKEN", "").strip() or None,
        openrouter_api_key=source.get("OPENROUTER_API_KEY", "").strip() or None,
        asknews_client_id=source.get("ASKNEWS_CLIENT_ID", "").strip() or None,
        asknews_secret=source.get("ASKNEWS_SECRET", "").strip() or None,
        spring_tournament_id=(
            spring_id if spring_id is not None else DEFAULT_SPRING_FUTUREEVAL_ID
        ),
        minibench_tournament_id=(
            minibench_id if minibench_id is not None else DEFAULT_MINIBENCH_ID
        ),
        market_pulse_tournament_id=market_pulse_id,
        testing_tournament_id=(
            testing_id if testing_id is not None else DEFAULT_TESTING_AREA_ID
        ),
        forecaster_models=models,
        parser_model=parser_model,
        summarizer_model=summarizer_model,
        max_cost_per_run=max_cost_run,
        max_cost_per_question=max_cost_q,
        min_openrouter_credit=min_credit,
        enable_rss_fallback=enable_rss,
        dry_run=dry_run,
        max_questions=max_questions,
    )
