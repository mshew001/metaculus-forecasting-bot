# Metaculus Autonomous Forecasting Bot

**Author:** Minda Shewangizaw ([`mshew001`](https://github.com/mshew001))

An open-source, fully autonomous forecasting bot built for Metaculus cash-prize bot tournaments:
- **FutureEval Spring 2027** (Project ID `33232`, slug `spring-futureeval-2027`)
- **MiniBench** (auto-resolves the active biweekly `minibench` tournament; submits exactly one forecast per question)
- **Market Pulse** (enabled via `MARKET_PULSE_TOURNAMENT_ID` env var as soon as 27Q1 opens)

## Architecture

1. **Research Pipeline (`src/metaculus_bot/research.py`)**
   - **Primary:** AskNews (`ASKNEWS_CLIENT_ID` / `ASKNEWS_SECRET`) for fresh news retrieval.
   - **Fallback:** Zero-auth Google News RSS parser (no extra API keys required), degrading cleanly to base-rate reasoning if offline.
2. **Multi-Model OpenRouter Ensemble (`src/metaculus_bot/bot.py`)**
   - Queries 3 diverse frontier models via OpenRouter (`OPENROUTER_API_KEY`):
     - `openrouter/anthropic/claude-sonnet-5.6`
     - `openrouter/openai/gpt-5.6-terra`
     - `openrouter/google/gemini-3.1-pro-preview`
   - Structured extraction uses `openrouter/anthropic/claude-haiku-5.5`.
   - Estimated cost: **~$0.076 per question** (~$4.56 per 60-question MiniBench round; ~$26.60 for a 350-question FutureEval season).
3. **Calibration, Bounds & Aggregation (`src/metaculus_bot/aggregation.py`)**
   - Handles **Binary**, **Multiple Choice**, **Numeric (continuous & discrete)**, **Date**, and **Conditional** questions.
   - Binary probabilities are clamped to `[0.01, 0.99]` and aggregated via median (or trimmed mean for >=5 runs).
   - Multiple-choice distributions are median-aggregated and re-normalized with a positive floor.
   - Numeric and date percentiles enforce closed bounds and strict monotonicity.
4. **Hard Cost Guard (`src/metaculus_bot/cost_guard.py`)**
   - Enforces `MAX_COST_PER_QUESTION` (default `$0.50`) and `MAX_COST_PER_RUN` (default `$5.00`) so automated runs never overrun budget.
5. **Mandatory Reasoning Comments**
   - Every forecast posts a structured comment detailing the final prediction, ensemble breakdown, key research evidence, and per-model rationale.

## FutureEval & Tournament Rules Compliance

- **Strictly autonomous:** Runs unattended with no human in the loop. The updated GitHub Actions workflow runs a continuous job that checks every 15 minutes for up to 5.5 hours, then starts its successor. The cron schedule remains a backstop.
- **No community prediction copying:** Prompts and code never fetch or condition on Metaculus community predictions.
- **Single forecast per MiniBench question:** Skips already-forecasted questions on all live tournaments.
- **Transparent & inspectable:** Public, modular codebase with unit tests and structured reasoning comments on every forecast.

## Local Setup & Commands

```bash
# Install dependencies with uv
uv sync

# Run unit tests (offline)
uv run pytest -v

# Run offline smoke dry-run (no API keys required)
uv run python main.py --dry-run --offline

# Live dry-run on Spring 2027 practice question (post 47325)
uv run python main.py --question-id 47325 --dry-run

# Live dry-run on bot-testing-area (32977)
uv run python main.py --mode test --max-questions 3 --dry-run

# Live production run (all configured tournaments)
uv run python main.py --mode all
```

## GitHub Actions Secrets & Variables

Add under **Settings -> Secrets and variables -> Actions**:
- **Secrets (required):** `METACULUS_TOKEN`, `OPENROUTER_API_KEY`
- **Secrets (optional, recommended):** `ASKNEWS_CLIENT_ID`, `ASKNEWS_SECRET`
- **Repository Variables (optional):** `SPRING_FUTUREEVAL_TOURNAMENT_ID` (default `33232`), `MINIBENCH_TOURNAMENT_ID` (default `minibench`), `MARKET_PULSE_TOURNAMENT_ID`, `FORECASTER_MODELS`, `MAX_COST_PER_RUN`, `MAX_COST_PER_QUESTION`

## Continuous execution and low credits

With the updated .github/workflows/run_bot.yml, start the continuous loop from
GitHub Actions by running **Run Metaculus Forecasting Bot** with continuous=true
and dry_run=false. Scheduled runs also start it automatically. A manual run
with the default inputs still runs once.

To stop the continuous loop, disable the workflow in GitHub Actions and cancel
its active run.

Questions and model calls run sequentially. Each forecaster is limited to 4,000
output tokens and the parser and summarizer to 1,000. One successful ensemble
prediction is enough to publish a forecast. If OpenRouter remaining credit is
below MIN_OPENROUTER_CREDIT (default 0.75 USD), the bot skips forecasting for
that cycle and returns normally.

Local loop option:

    uv run python main.py --mode all --loop-minutes 330 --interval-minutes 15

The 5.00 USD default MAX_COST_PER_RUN applies to the entire continuous job,
across all of its cycles. MAX_COST_PER_QUESTION remains 0.50 USD by default.
