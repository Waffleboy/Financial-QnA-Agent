"""Tests for scenario runner and pass^k aggregation."""

from unittest.mock import MagicMock

import pytest

from eval.config import EvalConfig
from eval.scenario_runner import ScenarioRunner
from eval.scenarios import ConversationScenario, UserSimulator


def _make_scenario(metrics: list[str] | None = None) -> ConversationScenario:
    return ConversationScenario(
        id="test",
        name="Test Scenario",
        record_id="record-0",
        user_goal="Test",
        persona="tester",
        constraints=["Be polite"],
        expected_failure_modes=[],
        max_turns=2,
        metrics=metrics or ["task_completion", "conversation_relevancy"],
    )


def _make_runner(
    judge_responses: list[str],
    simulator_responses: list[str] | None = None,
    config: EvalConfig | None = None,
) -> ScenarioRunner:
    """Build a ScenarioRunner with mocked agent, simulator, and judge."""
    agent = MagicMock()
    agent.reset = MagicMock()
    agent.load_record = MagicMock()
    agent.chat = MagicMock(return_value="Agent response.")
    loader = MagicMock()

    sim_responses = simulator_responses or ["User question?", "[GOAL_COMPLETE]"]
    sim_fn = MagicMock(side_effect=sim_responses * 10)  # repeat to avoid exhaustion
    simulator = UserSimulator(model_fn=sim_fn)

    judge_fn = MagicMock(side_effect=judge_responses)

    return ScenarioRunner(
        agent=agent,
        loader=loader,
        simulator=simulator,
        judge_fn=judge_fn,
        config=config or EvalConfig(),
    )


class TestScenarioRunnerSingle:
    def test_all_metrics_pass(self):
        runner = _make_runner(judge_responses=["PASS: Good.", "PASS: Good."])
        summaries = runner.run(scenarios=[_make_scenario()])
        assert len(summaries) == 1
        assert summaries[0]["pass_hat_k"] is True
        assert summaries[0]["pass_at_k"] is True

    def test_one_metric_fails(self):
        runner = _make_runner(judge_responses=["PASS: Good.", "FAIL: Drifted."])
        summaries = runner.run(scenarios=[_make_scenario()])
        assert summaries[0]["pass_hat_k"] is False

    def test_judge_error_defaults_to_fail(self):
        def exploding_judge(prompt: str) -> str:
            raise RuntimeError("LLM unavailable")

        agent = MagicMock()
        agent.reset = MagicMock()
        agent.load_record = MagicMock()
        agent.chat = MagicMock(return_value="Answer.")
        sim_fn = MagicMock(side_effect=["Question?", "[GOAL_COMPLETE]"] * 10)
        simulator = UserSimulator(model_fn=sim_fn)

        runner = ScenarioRunner(
            agent=agent,
            loader=MagicMock(),
            simulator=simulator,
            judge_fn=exploding_judge,
            config=EvalConfig(),
        )
        summaries = runner.run(scenarios=[_make_scenario()])
        assert summaries[0]["pass_hat_k"] is False
        assert (
            "Judge error"
            in summaries[0]["runs"][0]["metric_reasons"]["task_completion"]
        )


class TestPassK:
    def test_pass_hat_k_requires_all_runs_pass(self):
        """pass^k = True only when ALL k runs pass ALL metrics."""
        # k=3, first two runs pass, third fails one metric
        judge_responses = [
            "PASS: ok",
            "PASS: ok",  # run 1: both pass
            "PASS: ok",
            "PASS: ok",  # run 2: both pass
            "PASS: ok",
            "FAIL: bad",  # run 3: second metric fails
        ]
        config = EvalConfig(pass_k=3)
        runner = _make_runner(judge_responses=judge_responses, config=config)
        summaries = runner.run(scenarios=[_make_scenario()])
        assert summaries[0]["pass_hat_k"] is False
        assert summaries[0]["pass_at_k"] is True

    def test_pass_at_k_true_if_any_run_passes(self):
        """pass@k = True if at least one run passes all metrics."""
        judge_responses = [
            "FAIL: bad",
            "FAIL: bad",  # run 1: both fail
            "PASS: ok",
            "PASS: ok",  # run 2: both pass
        ]
        config = EvalConfig(pass_k=2)
        runner = _make_runner(judge_responses=judge_responses, config=config)
        summaries = runner.run(scenarios=[_make_scenario()])
        assert summaries[0]["pass_at_k"] is True
        assert summaries[0]["pass_hat_k"] is False

    def test_pass_hat_k_true_when_all_pass(self):
        judge_responses = ["PASS: ok", "PASS: ok"] * 3
        config = EvalConfig(pass_k=3)
        runner = _make_runner(judge_responses=judge_responses, config=config)
        summaries = runner.run(scenarios=[_make_scenario()])
        assert summaries[0]["pass_hat_k"] is True

    def test_metric_pass_rates(self):
        """Metric pass rates should be fraction of runs that pass each metric."""
        judge_responses = [
            "PASS: ok",
            "FAIL: bad",  # run 1: first passes, second fails
            "PASS: ok",
            "PASS: ok",  # run 2: both pass
        ]
        config = EvalConfig(pass_k=2)
        runner = _make_runner(judge_responses=judge_responses, config=config)
        summaries = runner.run(scenarios=[_make_scenario()])
        rates = summaries[0]["metric_pass_rates"]
        assert rates["task_completion"] == pytest.approx(1.0)
        assert rates["conversation_relevancy"] == pytest.approx(0.5)

    def test_budget_guard_raises(self):
        config = EvalConfig(pass_k=3, max_total_judgements=2)
        runner = _make_runner(judge_responses=["PASS: ok"] * 10, config=config)
        with pytest.raises(ValueError):
            runner.run(scenarios=[_make_scenario()])


class TestMultipleScenarios:
    def test_independent_results(self):
        s1 = _make_scenario(metrics=["task_completion"])
        s2 = _make_scenario(metrics=["task_completion"])
        s2.id = "test2"
        s2.name = "Test 2"
        runner = _make_runner(judge_responses=["PASS: ok", "FAIL: bad"])
        summaries = runner.run(scenarios=[s1, s2])
        assert len(summaries) == 2
        assert summaries[0]["pass_hat_k"] is True
        assert summaries[1]["pass_hat_k"] is False
