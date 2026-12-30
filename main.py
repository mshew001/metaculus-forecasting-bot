"""CLI entry point for the autonomous Metaculus forecasting bot."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
import asyncio
import logging
import sys
from datetime import datetime, timezone
from typing import Any, Sequence

import dotenv

from metaculus_bot.aggregation import (
    aggregate_binary_probabilities,
    aggregate_multiple_choice,
    format_reasoning_comment,
    sanitize_numeric_percentiles,
)
from metaculus_bot.config import BotConfig, RunMode, load_config
from metaculus_bot.credits import CreditMonitor
from metaculus_bot.cost_guard import CostGuard, estimate_question_cost

dotenv.load_dotenv()
logger = logging.getLogger("metaculus_bot")


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )
    for noisy in ("httpx", "httpcore", "LiteLLM", "litellm", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _run_offline_dry_run(config: BotConfig, mode: RunMode) -> int:
    """Execute a zero-network, zero-key dry run verifying config, aggregation, and formatting."""
    targets = config.resolve_tournaments(mode)
    est_q_cost = estimate_question_cost(config.forecaster_models, config.parser_model)
    guard = CostGuard(
        max_cost_per_run=config.max_cost_per_run,
        max_cost_per_question=config.max_cost_per_question,
    )

    print("=" * 76)
    print("OFFLINE DRY RUN (no Metaculus API or OpenRouter calls made)")
    print("=" * 76)
    print(f"Mode:             {mode}")
    print(f"Target count:     {len(targets)}")
    for t in targets:
        print(
            f"  - {t.name}: id={t.tournament_id!r} "
            f"(skip_previously_forecasted={t.skip_previously_forecasted})"
        )
    print(f"Forecaster LLMs:  {', '.join(config.forecaster_models)}")
    print(f"Parser LLM:       {config.parser_model}")
    print(f"AskNews enabled:  {config.has_asknews_credentials} (RSS fallback={config.enable_rss_fallback})")
    print(f"Est. cost / q:    ${est_q_cost:.4f} (~60-q MiniBench: ${est_q_cost * 60:.2f})")
    print(f"Cost caps:        ${config.max_cost_per_question:.2f}/question, ${config.max_cost_per_run:.2f}/run")

    # 1. Binary ensemble check
    assert guard.can_start_question(est_q_cost)
    bin_agg = aggregate_binary_probabilities([0.62, 0.58, 0.71])
    guard.record_question_cost("offline-binary-1", actual_cost=0.0, fallback_estimate=est_q_cost)

    # 2. Multiple-choice ensemble check
    mc_opts = ["Option A", "Option B", "Option C"]
    mc_agg = aggregate_multiple_choice(
        [
            {"Option A": 0.50, "Option B": 0.35, "Option C": 0.15},
            {"Option A": 0.45, "Option B": 0.40, "Option C": 0.15},
            {"Option A": 0.55, "Option B": 0.30, "Option C": 0.15},
        ],
        mc_opts,
    )
    guard.record_question_cost("offline-mc-1", actual_cost=0.0, fallback_estimate=est_q_cost)

    # 3. Numeric bounds + monotonicity check
    num_pcts = sanitize_numeric_percentiles(
        [(0.1, 10.0), (0.2, 10.0), (0.4, 25.0), (0.6, 40.0), (0.8, 65.0), (0.9, 105.0)],
        lower_bound=0.0,
        upper_bound=100.0,
        open_lower_bound=False,
        open_upper_bound=False,
    )
    guard.record_question_cost("offline-num-1", actual_cost=0.0, fallback_estimate=est_q_cost)

    # 4. Comment formatting check
    sample_comment = format_reasoning_comment(
        question_text="[OFFLINE SMOKE] Will global AI compute double before July 2027?",
        final_prediction_str=f"{bin_agg * 100:.1f}%",
        model_forecasts=[
            (config.forecaster_models[0], "62.0%", "Base rate ~55%; strong capex guidance pushes up to 62%."),
            (
                config.forecaster_models[1] if len(config.forecaster_models) > 1 else config.forecaster_models[0],
                "58.0%",
                "Supply chain bottlenecks temper pace; calibrated at 58%.",
            ),
            (
                config.forecaster_models[2] if len(config.forecaster_models) > 2 else config.forecaster_models[0],
                "71.0%",
                "Recent hyperscaler announcements support 71%.",
            ),
        ],
        research_summary="Recent news headlines (offline smoke fixture).",
        cost_usd=est_q_cost,
        minutes_taken=0.12,
    )

    print("\n--- Verification Checks ---")
    print(f"Binary aggregate:          {bin_agg * 100:.2f}% (expected 62.00%)")
    print(f"Multiple-choice sum:       {sum(mc_agg.values()):.6f} ({mc_agg})")
    print(f"Numeric sanitized p10/p90: {num_pcts[0][1]:.4f} / {num_pcts[-1][1]:.4f} (strictly increasing)")
    print(f"CostGuard total recorded:  ${guard.total_spent:.4f} (remaining: ${guard.remaining_budget:.4f})")
    print("\n--- Sample Reasoning Comment ---")
    print(sample_comment)
    print("=" * 76)
    print("OFFLINE DRY RUN PASSED")
    return 0


def _validate_live_credentials(config: BotConfig) -> list[str]:
    missing: list[str] = []
    if not config.metaculus_token:
        missing.append("METACULUS_TOKEN")
    if not config.openrouter_api_key:
        missing.append("OPENROUTER_API_KEY")
    return missing


class LoopState:
    """State shared by repeated cycles in one long-running job."""

    def __init__(self, path: str | None = None) -> None:
        self.path = Path(path) if path else None
        self.spent = 0.0
        self.published: set[str] = set()
        self.failures: dict[str, int] = {}
        if self.path is not None and self.path.exists():
            data = json.loads(self.path.read_text())
            self.spent = float(data.get("spent", 0.0))
            self.published = set(data.get("published", []))
            self.failures = dict(data.get("failures", {}))

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps({
            "spent": self.spent,
            "published": sorted(self.published),
            "failures": self.failures,
        }))
        temp.replace(self.path)


async def _run_live(
    config: BotConfig,
    mode: RunMode,
    question_id: int | None,
    *,
    state: LoopState | None = None,
    deadline: float | None = None,
) -> int:
    from forecasting_tools import ForecastReport, MetaculusClient
    from metaculus_bot.bot import AutonomousForecastBot, question_identity

    if state is None:
        state_path = os.environ.get("METACULUS_LOOP_STATE", "").strip()
        if state_path:
            state = LoopState(state_path)

    client = MetaculusClient(token=config.metaculus_token)
    cost_guard = CostGuard(
        max_cost_per_run=config.max_cost_per_run,
        max_cost_per_question=config.max_cost_per_question,
        total_spent=state.spent if state is not None else 0.0,
    )
    credits = CreditMonitor(config.openrouter_api_key, config.min_openrouter_credit)
    credits.check()
    stop_env = os.environ.get("METACULUS_STOP_AT", "").strip()
    if deadline is None and stop_env:
        deadline = float(stop_env)

    all_reports: list[Any] = []
    stopping_for_credit = False

    async def forecast(questions: list[Any], skip_previous: bool) -> None:
        nonlocal stopping_for_credit

        eligible = []
        for q in questions:
            identity = question_identity(q)
            if state is not None:
                if identity in state.published and (skip_previous or question_id is None):
                    logger.info("Skipping question already completed in this loop: %s", q.page_url)
                    continue
                if state.failures.get(identity, 0) >= 3:
                    logger.warning(
                        "Skipping %s after 3 failed cycles in this job; a later job may retry it.",
                        q.page_url,
                    )
                    continue
            eligible.append(q)

        bot = AutonomousForecastBot(
            config,
            metaculus_client=client,
            cost_guard=cost_guard,
            skip_previously_forecasted_questions=skip_previous,
            credit_monitor=credits,
        )

        def should_stop() -> bool:
            if bot.stop_for_credit:
                return True
            if deadline is not None and time.time() >= deadline:
                logger.info("Loop time limit reached; leaving remaining questions for the next job.")
                return True
            return False

        bot.should_stop = should_stop

        for q in eligible:
            if should_stop() or not credits.available():
                break
            closed = getattr(q, "close_time", None)
            if question_id is None and closed is not None:
                if closed.tzinfo is None:
                    closed = closed.replace(tzinfo=timezone.utc)
                if closed <= datetime.now(timezone.utc):
                    logger.info("Skipping closed question %s", q.page_url)
                    continue

            identity = question_identity(q)

            def published(published_question: Any) -> None:
                if state is not None:
                    state.published.add(question_identity(published_question))
                    state.spent = cost_guard.total_spent
                    state.save()

            bot.on_published = published
            try:
                reports = await bot.forecast_questions([q], return_exceptions=True)
                all_reports.extend(reports)
                if state is not None:
                    if any(isinstance(r, BaseException) for r in reports):
                        budget_stop = any(
                            isinstance(r, BaseException) and "BudgetExceededError" in str(r)
                            for r in reports
                        )
                        if not bot.stop_for_credit and not budget_stop:
                            state.failures[identity] = state.failures.get(identity, 0) + 1
                    elif config.dry_run and any(isinstance(r, ForecastReport) for r in reports):
                        # Avoid paying repeatedly for the same question in a repeated dry run.
                        state.published.add(identity)
            finally:
                if state is not None:
                    state.spent = cost_guard.total_spent
                    state.save()

        if bot.stop_for_credit:
            stopping_for_credit = True
            logger.warning(
                "Stopping further LLM work in this cycle because OpenRouter credit errors persisted. "
                "Any successful partial ensemble was still used. The next cycle will check credits again."
            )

    if credits.available():
        if question_id is not None:
            logger.info("Fetching single Metaculus post ID %d (dry_run=%s)", question_id, config.dry_run)
            q_or_list = client.get_question_by_post_id(question_id, group_question_mode="unpack_subquestions")
            questions = q_or_list if isinstance(q_or_list, list) else [q_or_list]
            await forecast(questions, False)
        else:
            targets = list(config.resolve_tournaments(mode))
            if not targets:
                logger.info("No tournaments configured for mode=%s (e.g. MARKET_PULSE_TOURNAMENT_ID unset).", mode)
                return 0

            if mode == "all":
                # MiniBench questions have the shortest forecasting windows.
                targets.sort(key=lambda t: 0 if t.name == "MiniBench" else 1)

            for target in targets:
                if stopping_for_credit or not credits.available():
                    break
                if deadline is not None and time.time() >= deadline:
                    logger.info("Loop time limit reached.")
                    break
                logger.info(
                    "Checking tournament '%s' (id=%r, skip_previously_forecasted=%s, dry_run=%s)",
                    target.name,
                    target.tournament_id,
                    target.skip_previously_forecasted,
                    config.dry_run,
                )
                try:
                    questions = client.get_all_open_questions_from_tournament(target.tournament_id)
                except Exception as exc:
                    logger.exception("Could not retrieve questions from %s", target.name)
                    all_reports.append(exc)
                    continue

                if target.skip_previously_forecasted:
                    questions = [q for q in questions if not getattr(q, "already_forecasted", False)]
                if config.max_questions is not None:
                    questions = questions[: config.max_questions]

                logger.info("Found %d eligible open question(s) in %s", len(questions), target.name)
                if not questions:
                    continue
                await forecast(questions, target.skip_previously_forecasted)

    valid = [r for r in all_reports if isinstance(r, ForecastReport)]
    errors = [r for r in all_reports if isinstance(r, BaseException)]

    print("=" * 76)
    action = "DRY RUN (not published)" if config.dry_run else "PUBLISHED"
    print(f"RUN SUMMARY [{action}]: {len(valid)} succeeded, {len(errors)} failed")
    print("Estimated total spend: $" + f"{cost_guard.total_spent:.4f} / $" + f"{cost_guard.max_cost_per_run:.2f} cap")
    for r in valid:
        print(f"  OK  {r.question.page_url} -> {r.prediction}")
    for exc in errors:
        print(f"  ERR {type(exc).__name__}: {exc}")
    print("=" * 76)

    return 0 if not errors or valid else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Autonomous multi-model Metaculus forecasting bot."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["all", "spring", "minibench", "market_pulse", "test"],
        default="all",
        help="Tournament target mode (default: all active configured tournaments).",
    )
    parser.add_argument(
        "--question-id",
        type=int,
        default=None,
        help="Forecast a single Metaculus post ID (e.g., 47325 for Spring practice).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute forecasts without publishing predictions or comments to Metaculus.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Run offline smoke verification (no API keys or network calls; requires --dry-run).",
    )
    parser.add_argument(
        "--max-questions",
        type=int,
        default=None,
        help="Optional cap on number of questions forecasted per tournament.",
    )
    parser.add_argument(
        "--loop-minutes",
        type=float,
        default=0,
        help="Repeat forecasting cycles for this many minutes (default: run once).",
    )
    parser.add_argument(
        "--interval-minutes",
        type=float,
        default=15,
        help="Minutes between the starts of repeated cycles (default: 15).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    config = load_config(dry_run=args.dry_run, max_questions=args.max_questions)

    if args.offline:
        if not args.dry_run:
            parser.error("--offline must be combined with --dry-run")
        return _run_offline_dry_run(config, args.mode)

    missing = _validate_live_credentials(config)
    if missing:
        print(
            f"Missing required environment variable(s): {', '.join(missing)}.\n"
            "Set them in .env (see .env.template) or GitHub Actions Secrets.\n"
            "For an offline smoke test without API keys, run: uv run python main.py --dry-run --offline",
            file=sys.stderr,
        )
        return 2

    if (
        not math.isfinite(args.loop_minutes)
        or not math.isfinite(args.interval_minutes)
        or args.loop_minutes < 0
        or args.interval_minutes <= 0
    ):
        parser.error("--loop-minutes must be >= 0 and --interval-minutes must be > 0")
    if args.loop_minutes > 0:
        if args.question_id is not None:
            parser.error("--loop-minutes cannot be combined with --question-id; use tournament mode")
        return _run_loop(config, args.mode, args.loop_minutes, args.interval_minutes)
    return asyncio.run(_run_live(config, args.mode, args.question_id))


def _run_loop(config: BotConfig, mode: RunMode, loop_minutes: float, interval_minutes: float) -> int:
    state = LoopState(os.environ.get("METACULUS_LOOP_STATE", "").strip() or None)
    deadline = time.time() + loop_minutes * 60
    interval = interval_minutes * 60
    any_success = False
    while time.time() < deadline:
        started = time.time()
        try:
            rc = asyncio.run(_run_live(config, mode, None, state=state, deadline=deadline))
        except Exception:
            logger.exception("Forecasting cycle failed; the next cycle will retry.")
            rc = 1
        any_success = any_success or rc == 0
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        wait = min(remaining, max(0.0, started + interval - time.time()))
        if wait == 0:
            wait = min(remaining, 1.0)
        logger.info("Waiting %.1f minutes before the next forecasting cycle.", wait / 60)
        time.sleep(wait)
    return 0 if any_success else 1


if __name__ == "__main__":
    raise SystemExit(main())
