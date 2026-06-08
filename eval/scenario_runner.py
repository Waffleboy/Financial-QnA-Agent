"""Mode B: Scenario simulation runner with pass^k.

Runs conversation scenarios via UserSimulator, judges transcripts
with LLM judge, aggregates reliability metrics.
"""

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from eval.config import EvalConfig
from eval.scenarios import (
    ConversationScenario,
    UserSimulator,
    get_scenarios_by_tag,
    judge_conversation,
)
from src.core.logger import get_logger

logger = get_logger(__name__)


class ScenarioRunner:
    """Run Mode B scenario evaluation with pass^k."""

    def __init__(
        self,
        agent: Any,
        loader: Any,
        simulator: UserSimulator,
        judge_fn: Callable[[str], str],
        config: EvalConfig | None = None,
    ) -> None:
        self._agent = agent
        self._loader = loader
        self._simulator = simulator
        self._judge_fn = judge_fn
        self._config = config or EvalConfig()

    def run(
        self,
        scenarios: list[ConversationScenario] | None = None,
        tag: str = "all",
    ) -> list[dict[str, Any]]:
        """Run scenarios with pass^k repetitions. Returns list of summary dicts."""
        if scenarios is None:
            scenarios = get_scenarios_by_tag(tag)
        if self._config.max_scenarios is not None:
            scenarios = scenarios[: self._config.max_scenarios]

        # Budget guard: prevent accidental cost blowups
        if self._config.max_total_judgements is not None:
            expected = sum(len(s.metrics) for s in scenarios) * self._config.pass_k
            if expected > self._config.max_total_judgements:
                raise ValueError(
                    f"Eval budget exceeded: {expected} judge calls > max_total_judgements={self._config.max_total_judgements}"
                )

        k = self._config.pass_k
        summaries: list[dict[str, Any]] = []

        for scenario in scenarios:
            logger.info("Running scenario: %s (k=%d)", scenario.name, k)
            runs: list[dict[str, Any]] = []

            for run_idx in range(k):
                logger.info("  Run %d/%d", run_idx + 1, k)
                run_result = self._run_single(scenario, run_idx)
                runs.append(run_result)

            # Aggregate pass rates per metric
            metric_pass_counts: dict[str, int] = defaultdict(int)
            for run in runs:
                for metric, passed in run["metric_results"].items():
                    if passed:
                        metric_pass_counts[metric] += 1

            metric_pass_rates = {m: metric_pass_counts[m] / k for m in scenario.metrics}
            pass_at_k = any(r["all_passed"] for r in runs)
            pass_hat_k = all(r["all_passed"] for r in runs)

            summaries.append(
                {
                    "scenario_id": scenario.id,
                    "scenario_name": scenario.name,
                    "record_id": scenario.record_id,
                    "tags": scenario.tags,
                    "expected_failure_modes": scenario.expected_failure_modes,
                    "k": k,
                    "runs": runs,
                    "metric_pass_rates": metric_pass_rates,
                    "pass_at_k": pass_at_k,
                    "pass_hat_k": pass_hat_k,
                }
            )

        return summaries

    def _run_single(
        self, scenario: ConversationScenario, run_index: int
    ) -> dict[str, Any]:
        """Run one scenario once: simulate conversation, then judge it."""
        self._agent.reset()
        self._agent.load_record(scenario.record_id)

        transcript = self._simulator.run_conversation(
            scenario=scenario,
            agent_chat_fn=self._agent.chat,
        )

        metric_results: dict[str, bool] = {}
        metric_reasons: dict[str, str] = {}

        for metric_name in scenario.metrics:
            try:
                verdict = judge_conversation(
                    transcript=transcript,
                    criterion=metric_name,
                    judge_fn=self._judge_fn,
                    judge_window=self._config.judge_window,
                )
                metric_results[metric_name] = verdict["passed"]
                metric_reasons[metric_name] = verdict["reason"]
            except Exception as e:
                logger.error("Judge error on %s/%s: %s", scenario.id, metric_name, e)
                metric_results[metric_name] = False
                metric_reasons[metric_name] = f"Judge error: {e}"

        return {
            "run_index": run_index,
            "transcript": transcript,
            "metric_results": metric_results,
            "metric_reasons": metric_reasons,
            "all_passed": all(metric_results.values()),
        }
