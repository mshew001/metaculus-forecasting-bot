"""Unit tests for configuration and tournament target resolution."""

from metaculus_bot.config import (
    DEFAULT_MINIBENCH_ID,
    DEFAULT_SPRING_FUTUREEVAL_ID,
    DEFAULT_TESTING_AREA_ID,
    load_config,
    normalize_openrouter_model,
)


def test_default_tournament_ids_avoid_fall_2026():
    cfg = load_config(env={})
    assert cfg.spring_tournament_id == 33232
    assert cfg.spring_tournament_id != 33121  # Never Fall 2026 default
    assert cfg.minibench_tournament_id == DEFAULT_MINIBENCH_ID == "minibench"
    assert cfg.testing_tournament_id == DEFAULT_TESTING_AREA_ID == 32977
    assert cfg.market_pulse_tournament_id is None


def test_resolve_tournaments_all_with_and_without_market_pulse():
    cfg_no_mp = load_config(env={})
    targets = cfg_no_mp.resolve_tournaments("all")
    assert [t.tournament_id for t in targets] == [33232, "minibench"]
    assert all(t.skip_previously_forecasted for t in targets)

    cfg_mp = load_config(env={"MARKET_PULSE_TOURNAMENT_ID": "market-pulse-27q1"})
    targets_mp = cfg_mp.resolve_tournaments("all")
    assert [t.tournament_id for t in targets_mp] == [33232, "minibench", "market-pulse-27q1"]
    assert all(t.skip_previously_forecasted for t in targets_mp)


def test_resolve_test_mode_does_not_skip():
    cfg = load_config(env={})
    targets = cfg.resolve_tournaments("test")
    assert len(targets) == 1
    assert targets[0].tournament_id == 32977
    assert targets[0].skip_previously_forecasted is False


def test_env_overrides_models_and_numeric_ids():
    cfg = load_config(
        env={
            "SPRING_FUTUREEVAL_TOURNAMENT_ID": "33232",
            "MINIBENCH_TOURNAMENT_ID": "99999",
            "FORECASTER_MODELS": "anthropic/claude-sonnet-5.6, openrouter/openai/gpt-5.4-mini",
            "PARSER_MODEL": "anthropic/claude-haiku-5.5",
            "MAX_COST_PER_RUN": "12.50",
            "MAX_COST_PER_QUESTION": "0.35",
        }
    )
    assert cfg.minibench_tournament_id == 99999
    assert cfg.forecaster_models == (
        "openrouter/anthropic/claude-sonnet-5.6",
        "openrouter/openai/gpt-5.4-mini",
    )
    assert cfg.parser_model == "openrouter/anthropic/claude-haiku-5.5"
    assert cfg.max_cost_per_run == 12.50
    assert cfg.max_cost_per_question == 0.35


def test_normalize_openrouter_model():
    assert normalize_openrouter_model("openai/gpt-5.4") == "openrouter/openai/gpt-5.4"
    assert normalize_openrouter_model("openrouter/openai/gpt-5.4") == "openrouter/openai/gpt-5.4"
