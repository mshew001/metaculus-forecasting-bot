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

- **Strictly autonomous:** Runs unattended on GitHub Actions every 20 minutes (`*/20 * * * *`) with no human in the loop.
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
