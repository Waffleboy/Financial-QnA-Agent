"""Tests for report generation."""

import json

import pytest

from eval.metrics import TurnResult
from eval.report import generate_report, generate_scenario_report, results_to_json


def _make_results() -> list[TurnResult]:
    return [
        TurnResult(
            "r1", 0, "What was revenue?", 100.0, 100.0, "100", True, "value_lookup"
        ),
        TurnResult(
            "r1", 1, "What was the change?", 20.0, 20.0, "20", True, "difference"
        ),
        TurnResult("r1", 2, "What percentage?", 0.25, 0.30, "30%", False, "percentage"),
        TurnResult("r2", 0, "What was total?", 50.0, 50.0, "50", True, "total"),
        TurnResult("r2", 1, "And in 2022?", 40.0, 40.0, "40", True, "follow_up"),
    ]


class TestResultsToJson:
    def test_serializes_all_fields(self):
        data = results_to_json(_make_results())
        assert data["execution_accuracy"] == pytest.approx(0.8)
        assert data["conversation_accuracy"] == pytest.approx(0.5)
        assert data["total_questions"] == 5
        assert data["total_records"] == 2
        assert "by_question_type" in data
        assert "by_turn_index" in data
        assert "avg_first_error_turn" in data
        assert "survival_rate_by_turn" in data
        assert len(data["turn_results"]) == 5

    def test_json_is_serializable(self):
        json.dumps(results_to_json(_make_results()))

    def test_first_error_turn_included(self):
        data = results_to_json(_make_results())
        # r1 first error at turn 2, r2 has no error
        # Only records with errors: [2]. Average = 2.0
        assert data["avg_first_error_turn"] == 2.0


class TestGenerateReport:
    def test_produces_output(self, capsys):
        generate_report(_make_results())
        captured = capsys.readouterr()
        assert "Execution Accuracy" in captured.out
        assert "Conversation Accuracy" in captured.out
        assert "Survival" in captured.out
        assert "Dropped" in captured.out
        assert "At Risk" in captured.out

    def test_saves_json(self, tmp_path):
        out = tmp_path / "results.json"
        generate_report(_make_results(), json_path=out)
        assert out.exists()
        assert "execution_accuracy" in json.loads(out.read_text())


class TestGenerateScenarioReport:
    def test_empty_summaries_does_not_crash(self, capsys):
        generate_scenario_report([])
        captured = capsys.readouterr()
        assert "No scenarios matched" in captured.out
