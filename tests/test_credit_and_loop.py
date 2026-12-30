"""Tests for sequential execution, credit handling, budgets, and repeated cycles."""

import asyncio

import pytest
from forecasting_tools import BinaryQuestion, GeneralLlm, MetaculusClient, ReasonedPrediction
from litellm.types.utils import ModelResponse

import main
from metaculus_bot import credits, llm as llm_module
from metaculus_bot.bot import AutonomousForecastBot
from metaculus_bot.config import load_config
from metaculus_bot.credits import CreditMonitor
from metaculus_bot.research import ResearchPipeline

INFLIGHT = (
    "This request would exceed your available credits given your current in-flight requests. "
    "Retry after in-flight requests settle, or add credits."
)


def question(i, already=False):
    return BinaryQuestion(
        question_text=f"Will synthetic event {i} occur?",
        page_url=f"https://www.metaculus.com/questions/{i}/",
        id_of_post=i,
        id_of_question=i,
        already_forecasted=already,
    )


def make_bot(**kwargs):
    return AutonomousForecastBot(
        load_config(dry_run=True, env={"ENABLE_RSS_FALLBACK": "false"}),
        metaculus_client=MetaculusClient(token="dummy"),
        research_pipeline=ResearchPipeline(enable_rss_fallback=False),
        **kwargs,
    )


def response(content="Probability: 60%", cost=0.01):
    r = ModelResponse(
        id="test",
        model="test",
        choices=[{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        usage={"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    )
    r._hidden_params["response_cost"] = cost
    return r


def test_all_models_have_explicit_token_and_reasoning_limits():
    bot = make_bot()
    for _, model in bot._ensemble_llms:
        assert model.litellm_kwargs["max_tokens"] == 4000
        assert model.litellm_kwargs["extra_body"] == {"reasoning": {"effort": "medium"}}
        assert "thinking" not in model.litellm_kwargs
    for model in (bot._parser_llm, bot._summarizer_llm):
        assert model.litellm_kwargs["max_tokens"] == 1000
        assert model.litellm_kwargs["extra_body"] == {"reasoning": {"enabled": False}}
    assert bot.config.max_concurrent_questions == 1


@pytest.mark.parametrize("good_count", [1, 2, 3])
async def test_partial_ensembles_succeed_and_questions_are_sequential(monkeypatch, good_count):
    bot = make_bot()
    active = 0
    maximum = 0
    calls = []

    async def fake(self, q, research, model):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        index = [m for _, m in self._ensemble_llms].index(model)
        calls.append((q.id_of_question, index))
        await asyncio.sleep(0)
        active -= 1
        if index >= good_count:
            raise RuntimeError("model failed")
        return ReasonedPrediction(prediction_value=0.6, reasoning="Probability: 60%")

    monkeypatch.setattr(AutonomousForecastBot, "_forecast_binary", fake)
    reports = await bot.forecast_questions(
        [question(1), question(2, already=True), question(1), question(3)],
        return_exceptions=True,
    )
    assert maximum == 1
    assert [r.question.id_of_question for r in reports] == [1, 3]
    assert calls == [(q, i) for q in (1, 3) for i in range(3)]


async def test_no_successful_predictions_fails(monkeypatch):
    bot = make_bot()

    async def fake(self, q, research, model):
        raise RuntimeError("failed")

    monkeypatch.setattr(AutonomousForecastBot, "_forecast_binary", fake)
    reports = await bot.forecast_questions([question(1)], return_exceptions=True)
    assert isinstance(reports[0], Exception)


async def test_inflight_credit_error_retries_with_backoff(monkeypatch):
    bot = make_bot()
    attempts = 0
    delays = []

    async def fake(self, prompt):
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise RuntimeError(INFLIGHT)
        return response()

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(GeneralLlm, "_call_litellm", fake)
    monkeypatch.setattr(llm_module.asyncio, "sleep", sleep)
    assert await bot._ensemble_llms[0][1].invoke("test") == "Probability: 60%"
    assert attempts == 3
    assert delays == [5.0, 10.0]


async def test_permanent_credit_error_is_not_retried(monkeypatch):
    bot = make_bot()
    attempts = 0

    async def fake(self, prompt):
        nonlocal attempts
        attempts += 1
        raise RuntimeError("Insufficient credits")

    monkeypatch.setattr(GeneralLlm, "_call_litellm", fake)
    with pytest.raises(RuntimeError, match="Insufficient credits"):
        await bot._ensemble_llms[0][1].invoke("test")
    assert attempts == 1


async def test_actual_llm_path_keeps_partial_forecast_and_failed_costs(monkeypatch):
    bot = make_bot()
    calls = []
    delays = []

    async def fake(self, prompt):
        calls.append(self.model)
        if self is bot._ensemble_llms[0][1]:
            return response("Probability: 62%", cost=0.02)
        if self is bot._parser_llm:
            return response('{"prediction_in_decimal": 0.62}', cost=0.001)
        raise RuntimeError(INFLIGHT)

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr(GeneralLlm, "_call_litellm", fake)
    monkeypatch.setattr(llm_module.asyncio, "sleep", sleep)
    reports = await bot.forecast_questions([question(1)], return_exceptions=True)
    assert not isinstance(reports[0], Exception), reports
    assert reports[0].prediction == pytest.approx(0.62)
    assert delays == list(llm_module.CREDIT_RETRY_DELAYS)
    assert bot.stop_for_credit
    assert bot.cost_guard.total_spent == pytest.approx(0.021)

    failed = make_bot()

    async def bad_forecast(self, prompt):
        return response("No usable answer", cost=0.01)

    async def bad_parse(*args, **kwargs):
        raise ValueError("cannot parse")

    import metaculus_bot.bot as bot_module
    monkeypatch.setattr(GeneralLlm, "_call_litellm", bad_forecast)
    monkeypatch.setattr(bot_module, "structure_output", bad_parse)
    reports = await failed.forecast_questions([question(2)], return_exceptions=True)
    assert isinstance(reports[0], Exception)
    assert failed.cost_guard.total_spent == pytest.approx(0.03)


async def test_mid_question_cost_guard_preserves_partial_result(monkeypatch):
    bot = make_bot()
    bot.cost_guard.max_cost_per_question = 0.10
    bot.cost_guard.max_cost_per_run = 0.15

    import metaculus_bot.bot as bot_module

    calls = []

    async def fake(self, prompt):
        calls.append(self.model)
        return response("Probability: 55%", cost=0.11)

    async def parse(*args, **kwargs):
        raise ValueError("parser unavailable")

    monkeypatch.setattr(GeneralLlm, "_call_litellm", fake)
    monkeypatch.setattr(bot_module, "structure_output", parse)
    reports = await bot.forecast_questions(
        [question(1), question(2)], return_exceptions=True
    )
    assert len(calls) == 1
    assert reports[0].prediction == pytest.approx(0.55)
    assert bot.cost_guard.total_spent == pytest.approx(0.11)
    assert isinstance(reports[1], Exception)


def fake_response(data):
    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"data": data}
    return R()


def test_credit_check_uses_account_and_key_limits(monkeypatch):
    def get(url, **kwargs):
        if url.endswith("/credits"):
            return fake_response({"total_credits": 10, "total_usage": 3.7})
        return fake_response({"limit_remaining": 2.0})

    monkeypatch.setattr(credits.requests, "get", get)
    assert credits.get_remaining_credit("dummy") == pytest.approx(2.0)

    def partial(url, **kwargs):
        if url.endswith("/credits"):
            raise RuntimeError("unavailable")
        return fake_response({"limit_remaining": None})

    monkeypatch.setattr(credits.requests, "get", partial)
    assert credits.get_remaining_credit("dummy") is None


async def test_low_credit_skips_all_forecasting(monkeypatch, caplog):
    import forecasting_tools

    class Client:
        def __init__(self, **kwargs):
            pass

        def get_all_open_questions_from_tournament(self, tournament):
            raise AssertionError("No work should start with low credit")

    monkeypatch.setattr(forecasting_tools, "MetaculusClient", Client)
    monkeypatch.setattr(credits, "get_remaining_credit", lambda key: 0.50)
    cfg = load_config(dry_run=True, env={"METACULUS_TOKEN": "dummy", "OPENROUTER_API_KEY": "dummy"})
    with caplog.at_level("WARNING"):
        assert await main._run_live(cfg, "all", None) == 0
    assert "Skipping LLM forecasting" in caplog.text


async def test_published_questions_and_budget_persist_across_cycles(monkeypatch, tmp_path):
    import forecasting_tools

    published = []
    current = [question(1), question(2, already=True)]

    class Client:
        def __init__(self, **kwargs):
            pass

        def get_all_open_questions_from_tournament(self, tournament):
            return list(current)

    async def publish(self, metaculus_client=None):
        published.append(self.question.id_of_question)

    async def fake(self, q, research, model):
        return ReasonedPrediction(prediction_value=0.7, reasoning="Probability: 70%")

    monkeypatch.setattr(forecasting_tools, "MetaculusClient", Client)
    monkeypatch.setattr(forecasting_tools.BinaryReport if hasattr(forecasting_tools, "BinaryReport") else __import__(
        "forecasting_tools.data_models.binary_report", fromlist=["BinaryReport"]
    ).BinaryReport, "publish_report_to_metaculus", publish)
    monkeypatch.setattr(AutonomousForecastBot, "_forecast_binary", fake)
    monkeypatch.setattr(credits, "get_remaining_credit", lambda key: 6.0)

    cfg = load_config(
        env={
            "METACULUS_TOKEN": "dummy",
            "OPENROUTER_API_KEY": "dummy",
            "ENABLE_RSS_FALLBACK": "false",
            "MAX_COST_PER_RUN": "0.12",
        }
    )
    path = str(tmp_path / "state.json")
    monkeypatch.setenv("METACULUS_LOOP_STATE", path)

    # The same question appears in two tournaments; publish only once.
    assert await main._run_live(cfg, "all", None) == 0
    assert published == [1]
    first_spent = main.LoopState(path).spent
    assert first_spent > 0

    # Even if Metaculus has not yet reflected the forecast, the saved state prevents duplicates.
    assert await main._run_live(cfg, "all", None) == 0
    assert published == [1]

    current.append(question(3))
    assert await main._run_live(cfg, "all", None) == 1
    assert published == [1]
    assert main.LoopState(path).spent == pytest.approx(first_spent)


def test_cli_loop_repeats_and_survives_cycle_error(monkeypatch):
    clock = [1000.0]
    calls = []

    monkeypatch.setattr(main.time, "time", lambda: clock[0])
    monkeypatch.setattr(main.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))

    async def cycle(config, mode, question_id, *, state=None, deadline=None):
        calls.append(clock[0])
        if len(calls) == 1:
            raise RuntimeError("temporary failure")
        return 0

    monkeypatch.setattr(main, "_run_live", cycle)
    cfg = load_config(dry_run=True, env={})
    assert main._run_loop(cfg, "all", 60, 15) == 0
    assert calls == [1000.0, 1900.0, 2800.0, 3700.0]


def test_credit_monitor_blocks_after_spending(monkeypatch):
    monkeypatch.setattr(credits, "get_remaining_credit", lambda key: 0.80)
    monitor = CreditMonitor("dummy", 0.75)
    assert monitor.check()
    monitor.record_spend(0.06)
    assert not monitor.available()
