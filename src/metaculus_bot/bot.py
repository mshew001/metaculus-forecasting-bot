"""Autonomous multi-model Metaculus forecasting bot built on forecasting-tools."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Sequence

from forecasting_tools import (
    BinaryPrediction,
    BinaryQuestion,
    ConditionalPrediction,
    ConditionalQuestion,
    DatePercentile,
    DateQuestion,
    ForecastBot,
    ForecastReport,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    Percentile,
    PredictedOptionList,
    PredictionTypes,
    ReasonedPrediction,
    structure_output,
)
from forecasting_tools.data_models.data_organizer import DataOrganizer
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions
from forecasting_tools.data_models.multiple_choice_report import PredictedOption

from metaculus_bot.aggregation import (
    aggregate_binary_probabilities,
    aggregate_multiple_choice,
    clamp_binary_probability,
    format_reasoning_comment,
    normalize_option_probabilities,
    sanitize_date_percentiles,
    sanitize_numeric_percentiles,
)
from metaculus_bot.config import BotConfig
from metaculus_bot.credits import CreditMonitor
from metaculus_bot.llm import BoundedLlm, QuestionMeter, active_meter, reasoning_options
from metaculus_bot.cost_guard import BudgetExceededError, CostGuard, estimate_question_cost
from metaculus_bot.prompts import (
    build_binary_prompt,
    build_date_prompt,
    build_multiple_choice_prompt,
    build_numeric_prompt,
)
from metaculus_bot.research import ResearchPipeline

logger = logging.getLogger(__name__)


def _extract_binary_prob_fallback(text: str) -> float | None:
    """Regex fallback if structured parser fails on a binary response."""
    matches = re.findall(
        r"Probability\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        return None
    val = float(matches[-1]) / 100.0
    return clamp_binary_probability(val)


def question_identity(question: MetaculusQuestion) -> str:
    qid = getattr(question, "id_of_question", None)
    if qid is not None:
        return f"question:{qid}"
    pid = getattr(question, "id_of_post", None)
    if pid is not None:
        return f"post:{pid}"
    return str(getattr(question, "page_url", None) or question.question_text)


class AutonomousForecastBot(ForecastBot):
    """
    Autonomous multi-model OpenRouter forecasting bot for FutureEval, MiniBench, and Market Pulse.

    Key design properties:
    - Strictly autonomous (no human in the loop, never reads or copies community predictions).
    - Multi-model OpenRouter ensemble (diverse frontier models aggregated via median/trimmed mean).
    - AskNews primary news retrieval with zero-auth Google News RSS fallback.
    - Hard per-question and per-run USD cost guards.
    - Mandatory structured reasoning comment posted with every forecast.
    """

    def __init__(
        self,
        config: BotConfig,
        *,
        metaculus_client: MetaculusClient | None = None,
        research_pipeline: ResearchPipeline | None = None,
        cost_guard: CostGuard | None = None,
        skip_previously_forecasted_questions: bool = True,
        credit_monitor: CreditMonitor | None = None,
    ) -> None:
        self.config = config
        self.credit_monitor = credit_monitor
        self._completed_questions: set[str] = set()
        self.should_stop: Any = None
        self.on_published: Any = None
        self.stop_for_credit = False
        self.research_pipeline = research_pipeline or ResearchPipeline(
            asknews_client_id=config.asknews_client_id,
            asknews_secret=config.asknews_secret,
            enable_rss_fallback=config.enable_rss_fallback,
        )
        self.cost_guard = cost_guard or CostGuard(
            max_cost_per_run=config.max_cost_per_run,
            max_cost_per_question=config.max_cost_per_question,
        )
        self._ensemble_llms: list[tuple[str, GeneralLlm]] = [
            (
                model_name,
                BoundedLlm(
                    model=model_name,
                    temperature=config.temperature,
                    timeout=config.llm_timeout_seconds,
                    allowed_tries=config.llm_allowed_tries,
                    max_tokens=config.forecaster_max_tokens,
                    num_retries=0,
                    **reasoning_options(model_name),
                ),
            )
            for model_name in config.forecaster_models
        ]
        self._parser_llm = BoundedLlm(
            model=config.parser_model,
            temperature=0.0,
            timeout=60,
            allowed_tries=2,
            max_tokens=config.parser_max_tokens,
            num_retries=0,
            **reasoning_options(config.parser_model, auxiliary=True),
        )
        self._summarizer_llm = BoundedLlm(
            model=config.summarizer_model,
            temperature=0.1,
            timeout=60,
            allowed_tries=2,
            max_tokens=config.summarizer_max_tokens,
            num_retries=0,
            **reasoning_options(config.summarizer_model, auxiliary=True),
        )

        llms: dict[str, str | GeneralLlm | None] = {
            "default": self._ensemble_llms[0][1],
            "parser": self._parser_llm,
            "summarizer": self._summarizer_llm,
            "researcher": None,
        }
        super().__init__(
            research_reports_per_question=1,
            predictions_per_research_report=len(self._ensemble_llms),
            use_research_summary_to_forecast=False,
            publish_reports_to_metaculus=not config.dry_run,
            folder_to_save_reports_to=None,
            skip_previously_forecasted_questions=skip_previously_forecasted_questions,
            llms=llms,
            enable_summarize_research=False,
            extra_metadata_in_explanation=True,
            required_successful_predictions=1 / len(self._ensemble_llms),
            metaculus_client=metaculus_client,
        )
        self._last_model_outputs: dict[str, list[tuple[str, str, str]]] = {}

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Fetch timely news context via AskNews (or Google News RSS fallback)."""
        research = await self.research_pipeline.fetch_research(question.question_text)
        logger.info(
            "Retrieved research (%d chars) for question %s",
            len(research),
            question.page_url,
        )
        return research

    async def forecast_questions(
        self,
        questions: Sequence[MetaculusQuestion],
        return_exceptions: bool = False,
    ) -> list[ForecastReport] | list[ForecastReport | BaseException]:
        """Forecast one question at a time, skipping questions already completed."""
        reports: list[Any] = []
        seen: set[str] = set()
        for question in questions:
            identity = question_identity(question)
            if identity in seen:
                logger.info("Skipping duplicate question %s", question.page_url)
                continue
            seen.add(identity)
            if self.skip_previously_forecasted_questions and (
                question.already_forecasted or identity in self._completed_questions
            ):
                logger.info("Skipping previously forecasted question %s", question.page_url)
                continue
            if self.should_stop is not None and self.should_stop():
                logger.info("Stopping before another question: cycle time or credit limit reached.")
                break
            if self.credit_monitor is not None and not self.credit_monitor.available():
                break
            try:
                report = await self._run_individual_question_with_error_propagation(question)
            except Exception as exc:
                if not return_exceptions:
                    raise
                reports.append(exc)
            else:
                reports.append(report)
        return reports

    async def _run_individual_question(
        self, question: MetaculusQuestion
    ) -> ForecastReport:
        """Run one question with pre-flight budget check and cost recording."""
        est_cost = estimate_question_cost(
            self.config.forecaster_models, self.config.parser_model
        )
        if not self.cost_guard.can_start_question(est_cost):
            raise BudgetExceededError(
                f"Budget guard stopped before {question.page_url}: "
                f"spent={self.cost_guard.total_spent:.4f} USD, "
                f"cap={self.cost_guard.max_cost_per_run:.2f} USD"
            )

        q_key = str(question.id_of_post or question.page_url or question.question_text)
        self._last_model_outputs[q_key] = []
        meter = QuestionMeter(guard=self.cost_guard)
        token = active_meter.set(meter)
        try:
            report = await super()._run_individual_question(question)
        except BaseException:
            if meter.spent > 0:
                self.cost_guard.record_question_cost(
                    q_key, actual_cost=meter.spent, fallback_estimate=est_cost
                )
                if self.credit_monitor is not None:
                    self.credit_monitor.record_spend(meter.spent)
            if meter.credit_blocked:
                self.stop_for_credit = True
            raise
        finally:
            active_meter.reset(token)

        recorded = self.cost_guard.record_question_cost(
            q_key,
            actual_cost=max(report.price_estimate or 0.0, meter.spent),
            fallback_estimate=est_cost,
        )
        if self.credit_monitor is not None:
            self.credit_monitor.record_spend(recorded)
        if meter.credit_blocked:
            self.stop_for_credit = True
        if self.publish_reports_to_metaculus:
            self._completed_questions.add(question_identity(question))
            if self.on_published is not None:
                self.on_published(question)
        return report

    async def _research_and_make_predictions(
        self, question: MetaculusQuestion
    ) -> ResearchWithPredictions[PredictionTypes]:
        """Run research once, then invoke each ensemble model sequentially."""
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)
        summary_report = research

        valid_predictions: list[Any] = []
        errors: list[str] = []
        exceptions: list[BaseException] = []
        for model_name, llm in self._ensemble_llms:
            try:
                prediction = await self._make_prediction_with_llm(
                    question, research, model_name, llm
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                errors.append(f"{exc.__class__.__name__}: {exc}")
                exceptions.append(exc)
                continue
            valid_predictions.append(prediction)

        if errors:
            logger.warning("Ensemble member errors on %s: %s", question.page_url, errors)
        if not valid_predictions:
            exception_group = ExceptionGroup(f"Errors: {errors}", exceptions)  # type: ignore[arg-type]
            self._reraise_exception_with_prepended_message(
                exception_group,
                "All ensemble models failed while forecasting",
            )
        elif len(valid_predictions) < len(self._ensemble_llms):
            logger.warning(
                "Using partial ensemble for %s: %d of %d model predictions succeeded.",
                question.page_url,
                len(valid_predictions),
                len(self._ensemble_llms),
            )

        return ResearchWithPredictions(
            research_report=research,
            summary_report=summary_report,
            errors=errors,
            predictions=valid_predictions,
        )

    async def _make_prediction_with_llm(
        self,
        question: MetaculusQuestion,
        research: str,
        model_name: str,
        llm: GeneralLlm,
    ) -> ReasonedPrediction[Any]:
        """Dispatch forecasting to the appropriate question-type handler using a specific LLM."""
        if isinstance(question, BinaryQuestion):
            pred = await self._forecast_binary(question, research, llm)
        elif isinstance(question, MultipleChoiceQuestion):
            pred = await self._forecast_multiple_choice(question, research, llm)
        elif isinstance(question, NumericQuestion):
            pred = await self._forecast_numeric(question, research, llm)
        elif isinstance(question, DateQuestion):
            pred = await self._forecast_date(question, research, llm)
        elif isinstance(question, ConditionalQuestion):
            pred = await self._run_forecast_on_conditional(question, research)
        else:
            raise ValueError(f"Unsupported Metaculus question type: {type(question)}")

        q_key = str(question.id_of_post or question.page_url or question.question_text)
        readable = DataOrganizer.get_readable_prediction(pred.prediction_value)
        self._last_model_outputs.setdefault(q_key, []).append(
            (model_name, str(readable), pred.reasoning)
        )
        return pred

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        return await self._forecast_binary(question, research, self._ensemble_llms[0][1])

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        return await self._forecast_multiple_choice(
            question, research, self._ensemble_llms[0][1]
        )

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        return await self._forecast_numeric(question, research, self._ensemble_llms[0][1])

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        return await self._forecast_date(question, research, self._ensemble_llms[0][1])

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_pred = await self._make_prediction(question.parent, research)
        child_pred = await self._make_prediction(question.child, research)
        yes_pred = await self._make_prediction(question.question_yes, research)
        no_pred = await self._make_prediction(question.question_no, research)
        reasoning = (
            f"## Parent\n{parent_pred.reasoning}\n\n"
            f"## Child\n{child_pred.reasoning}\n\n"
            f"## If Yes\n{yes_pred.reasoning}\n\n"
            f"## If No\n{no_pred.reasoning}"
        )
        return ReasonedPrediction(
            prediction_value=ConditionalPrediction(
                parent=parent_pred.prediction_value,  # type: ignore[arg-type]
                child=child_pred.prediction_value,  # type: ignore[arg-type]
                prediction_yes=yes_pred.prediction_value,  # type: ignore[arg-type]
                prediction_no=no_pred.prediction_value,  # type: ignore[arg-type]
            ),
            reasoning=reasoning,
        )

    async def _forecast_binary(
        self, question: BinaryQuestion, research: str, llm: GeneralLlm
    ) -> ReasonedPrediction[float]:
        prompt = build_binary_prompt(question, research)
        reasoning = await llm.invoke(prompt)
        try:
            parsed: BinaryPrediction = await structure_output(
                reasoning,
                BinaryPrediction,
                model=self._parser_llm,
                additional_instructions=(
                    "Extract the final probability as a decimal between 0.01 and 0.99 "
                    "(e.g., 65% -> 0.65)."
                ),
            )
            prob = clamp_binary_probability(parsed.prediction_in_decimal)
        except Exception as exc:
            logger.warning("Structured binary parse failed, trying regex fallback: %s", exc)
            fallback = _extract_binary_prob_fallback(reasoning)
            if fallback is None:
                raise
            prob = fallback
        return ReasonedPrediction(prediction_value=prob, reasoning=reasoning)

    async def _forecast_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str, llm: GeneralLlm
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = build_multiple_choice_prompt(question, research)
        reasoning = await llm.invoke(prompt)
        parsed: PredictedOptionList = await structure_output(
            reasoning,
            PredictedOptionList,
            model=self._parser_llm,
            additional_instructions=(
                f"Extract probabilities for these exact options: {question.options}. "
                "Convert percentages to decimals summing to 1.0."
            ),
        )
        raw_map = {
            opt.option_name: float(opt.probability)
            for opt in parsed.predicted_options
        }
        norm_map = normalize_option_probabilities(raw_map, question.options)
        cleaned = PredictedOptionList(
            predicted_options=[
                PredictedOption(option_name=opt, probability=norm_map[opt])
                for opt in question.options
            ]
        )
        return ReasonedPrediction(prediction_value=cleaned, reasoning=reasoning)

    async def _forecast_numeric(
        self, question: NumericQuestion, research: str, llm: GeneralLlm
    ) -> ReasonedPrediction[NumericDistribution]:
        prompt = build_numeric_prompt(question, research)
        reasoning = await llm.invoke(prompt)
        raw_percentiles: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self._parser_llm,
            additional_instructions=(
                "Extract the 10, 20, 40, 60, 80, and 90 percentiles as decimals "
                "(0.1, 0.2, 0.4, 0.6, 0.8, 0.9) with strictly increasing numeric values."
            ),
        )
        sanitized_pairs = sanitize_numeric_percentiles(
            [(p.percentile, p.value) for p in raw_percentiles],
            lower_bound=question.lower_bound,
            upper_bound=question.upper_bound,
            open_lower_bound=question.open_lower_bound,
            open_upper_bound=question.open_upper_bound,
        )
        percentiles = [Percentile(percentile=p, value=v) for p, v in sanitized_pairs]
        dist = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=dist, reasoning=reasoning)

    async def _forecast_date(
        self, question: DateQuestion, research: str, llm: GeneralLlm
    ) -> ReasonedPrediction[NumericDistribution]:
        prompt = build_date_prompt(question, research)
        reasoning = await llm.invoke(prompt)
        raw_dates: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self._parser_llm,
            additional_instructions=(
                "Extract the 10, 20, 40, 60, 80, and 90 percentiles as decimals "
                "(0.1, 0.2, 0.4, 0.6, 0.8, 0.9) with strictly increasing ISO dates."
            ),
        )
        sanitized_pairs = sanitize_date_percentiles(
            [(dp.percentile, dp.value) for dp in raw_dates],
            lower_bound=question.lower_bound,
            upper_bound=question.upper_bound,
            open_lower_bound=question.open_lower_bound,
            open_upper_bound=question.open_upper_bound,
        )
        percentiles = [
            Percentile(percentile=p, value=dt.timestamp())
            for p, dt in sanitized_pairs
        ]
        dist = NumericDistribution.from_question(percentiles, question)
        return ReasonedPrediction(prediction_value=dist, reasoning=reasoning)

    async def _aggregate_predictions(
        self,
        predictions: list[PredictionTypes],
        question: MetaculusQuestion,
    ) -> PredictionTypes:
        """Use calibrated median/trimmed aggregation for binary & MC, SDK aggregation for CDFs."""
        if not predictions:
            raise ValueError("Cannot aggregate empty list of predictions")

        if isinstance(question, BinaryQuestion):
            probs = [float(p) for p in predictions]  # type: ignore[arg-type]
            return aggregate_binary_probabilities(probs)  # type: ignore[return-value]

        if isinstance(question, MultipleChoiceQuestion):
            option_maps = [
                {opt.option_name: float(opt.probability) for opt in pred.predicted_options}  # type: ignore[union-attr]
                for pred in predictions
            ]
            agg_map = aggregate_multiple_choice(option_maps, question.options)
            return PredictedOptionList(  # type: ignore[return-value]
                predicted_options=[
                    PredictedOption(option_name=opt, probability=agg_map[opt])
                    for opt in question.options
                ]
            )

        return await super()._aggregate_predictions(predictions, question)

    def _create_comment(
        self,
        question: MetaculusQuestion,
        research_prediction_collections: list[ResearchWithPredictions],
        aggregated_prediction: PredictionTypes,
        final_cost: float,
        time_spent_in_minutes: float,
    ) -> str:
        """Format a clear, FutureEval-compliant reasoning comment."""
        report_type = DataOrganizer.get_report_type_for_question_type(type(question))
        readable_final = str(report_type.make_readable_prediction(aggregated_prediction))
        q_key = str(question.id_of_post or question.page_url or question.question_text)
        model_outputs = self._last_model_outputs.get(q_key, [])

        if not model_outputs:
            for col in research_prediction_collections:
                for idx, rp in enumerate(col.predictions, start=1):
                    model_outputs.append(
                        (
                            f"forecaster-{idx}",
                            str(report_type.make_readable_prediction(rp.prediction_value)),
                            rp.reasoning,
                        )
                    )

        research_summary = "\n\n".join(
            col.research_report for col in research_prediction_collections if col.research_report
        )
        return format_reasoning_comment(
            question_text=question.question_text,
            final_prediction_str=readable_final,
            model_forecasts=model_outputs,
            research_summary=research_summary,
            cost_usd=final_cost,
            minutes_taken=time_spent_in_minutes,
            bot_name=self.__class__.__name__,
        )
