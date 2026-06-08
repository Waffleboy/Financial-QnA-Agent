"""Tests for evaluation metrics computation."""

import pytest

from eval.metrics import (
    TurnResult,
    classify_program_complexity,
    classify_program_type,
    compute_conversation_accuracy,
    compute_error_cascade_rate,
    compute_execution_accuracy,
    compute_first_error_position,
    compute_stratified_accuracy,
    compute_survival_rate,
    program_produces_percentage,
)


class TestClassifyProgramType:
    def test_pure_lookup(self):
        assert classify_program_type("206588") == "pure_lookup"

    def test_pure_lookup_float(self):
        assert classify_program_type("0.14136") == "pure_lookup"

    def test_difference(self):
        assert classify_program_type("subtract(206588, 181001)") == "difference"

    def test_addition(self):
        assert classify_program_type("add(100, 200)") == "addition"

    def test_division(self):
        assert classify_program_type("divide(100, 200)") == "division"

    def test_multiplication(self):
        assert classify_program_type("multiply(100, 200)") == "multiplication"

    def test_percentage_ratio_subtract_divide(self):
        assert (
            classify_program_type("subtract(206588, 181001), divide(#0, 181001)")
            == "percentage/ratio"
        )

    def test_percentage_ratio_chained_divide(self):
        assert classify_program_type("divide(#0, 181001)") == "percentage/ratio"

    def test_comparison(self):
        assert classify_program_type("greater(100, 200)") == "comparison"

    def test_multi_op(self):
        assert classify_program_type("add(100, 200), multiply(#0, 3)") == "multi_op"

    def test_other_unknown_op(self):
        assert classify_program_type("exp(2, 3)") == "other"


class TestProgramProducesPercentage:
    def test_multiply_const_100_chained(self):
        assert (
            program_produces_percentage("divide(36, 45), multiply(#0, const_100)")
            is True
        )

    def test_multiply_const_100_standalone(self):
        assert program_produces_percentage("multiply(const_100, #0)") is True

    def test_subtract_const_100_not_percentage(self):
        assert program_produces_percentage("subtract(75.95, const_100)") is False

    def test_no_const_100(self):
        assert program_produces_percentage("divide(100, 200)") is False

    def test_const_1000_not_percentage(self):
        assert program_produces_percentage("multiply(1.5, const_1000)") is False


class TestClassifyProgramComplexity:
    def test_simple_lookup(self):
        assert classify_program_complexity("206588") == "simple_lookup"

    def test_single_op(self):
        assert classify_program_complexity("subtract(206588, 181001)") == "single_op"

    def test_multi_op(self):
        assert (
            classify_program_complexity("subtract(206588, 181001), divide(#0, 181001)")
            == "multi_op"
        )


class TestComputeExecutionAccuracy:
    def test_all_correct(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 2.0, "2", True, "difference"),
        ]
        assert compute_execution_accuracy(results) == 1.0

    def test_half_correct(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 9.0, "9", False, "difference"),
        ]
        assert compute_execution_accuracy(results) == 0.5

    def test_empty(self):
        assert compute_execution_accuracy([]) == 0.0


class TestComputeConversationAccuracy:
    def test_all_records_perfect(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 2.0, "2", True, "difference"),
            TurnResult("r2", 0, "q", 3.0, 3.0, "3", True, "value_lookup"),
        ]
        assert compute_conversation_accuracy(results) == 1.0

    def test_one_record_has_error(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 9.0, "9", False, "difference"),
            TurnResult("r2", 0, "q", 3.0, 3.0, "3", True, "value_lookup"),
        ]
        assert compute_conversation_accuracy(results) == 0.5


class TestComputeStratifiedAccuracy:
    def test_by_question_type(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 9.0, "9", False, "value_lookup"),
            TurnResult("r1", 2, "q", 3.0, 3.0, "3", True, "percentage"),
        ]
        strat = compute_stratified_accuracy(results, key="question_type")
        assert strat["value_lookup"]["accuracy"] == pytest.approx(0.5)
        assert strat["value_lookup"]["count"] == 2
        assert strat["percentage"]["accuracy"] == pytest.approx(1.0)

    def test_by_turn_index(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r2", 0, "q", 2.0, 2.0, "2", True, "value_lookup"),
            TurnResult("r1", 1, "q", 3.0, 9.0, "9", False, "difference"),
        ]
        strat = compute_stratified_accuracy(results, key="turn_index")
        assert strat[0]["accuracy"] == pytest.approx(1.0)
        assert strat[1]["accuracy"] == pytest.approx(0.0)


class TestComputeFirstErrorPosition:
    def test_no_errors(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 2.0, "2", True, "difference"),
        ]
        assert compute_first_error_position(results) == {"r1": None}

    def test_error_at_turn_1(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 9.0, "9", False, "difference"),
        ]
        assert compute_first_error_position(results) == {"r1": 1}


class TestComputeSurvivalRate:
    def test_all_correct(self):
        """All conversations survive every turn."""
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 2.0, "2", True, "difference"),
            TurnResult("r2", 0, "q", 3.0, 3.0, "3", True, "value_lookup"),
            TurnResult("r2", 1, "q", 4.0, 4.0, "4", True, "difference"),
        ]
        survival = compute_survival_rate(results)
        assert survival[0]["survival"] == pytest.approx(1.0)
        assert survival[0]["dropped"] == pytest.approx(0.0)
        assert survival[1]["survival"] == pytest.approx(1.0)
        assert survival[1]["dropped"] == pytest.approx(0.0)

    def test_error_at_turn_0(self):
        """One of two conversations fails immediately."""
        results = [
            TurnResult("r1", 0, "q", 1.0, 9.0, "9", False, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 9.0, "9", False, "difference"),
            TurnResult("r2", 0, "q", 3.0, 3.0, "3", True, "value_lookup"),
            TurnResult("r2", 1, "q", 4.0, 4.0, "4", True, "difference"),
        ]
        survival = compute_survival_rate(results)
        assert survival[0]["survival"] == pytest.approx(0.5)
        assert survival[0]["dropped"] == pytest.approx(0.5)
        assert survival[0]["at_risk"] == 2

    def test_progressive_dropout(self):
        """Three conversations, one drops at each turn."""
        results = [
            # r1: fails at turn 0
            TurnResult("r1", 0, "q", 1.0, 9.0, "9", False, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 2.0, "2", True, "difference"),
            TurnResult("r1", 2, "q", 3.0, 3.0, "3", True, "percentage"),
            # r2: fails at turn 1
            TurnResult("r2", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r2", 1, "q", 2.0, 9.0, "9", False, "difference"),
            TurnResult("r2", 2, "q", 3.0, 3.0, "3", True, "percentage"),
            # r3: all correct
            TurnResult("r3", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            TurnResult("r3", 1, "q", 2.0, 2.0, "2", True, "difference"),
            TurnResult("r3", 2, "q", 3.0, 3.0, "3", True, "percentage"),
        ]
        survival = compute_survival_rate(results)
        # Turn 0: 2/3 survived, 1/3 dropped
        assert survival[0]["survival"] == pytest.approx(2 / 3)
        assert survival[0]["dropped"] == pytest.approx(1 / 3)
        # Turn 1: 1/3 survived, 1/3 dropped
        assert survival[1]["survival"] == pytest.approx(1 / 3)
        assert survival[1]["dropped"] == pytest.approx(1 / 3)
        # Turn 2: 1/3 survived, 0 dropped
        assert survival[2]["survival"] == pytest.approx(1 / 3)
        assert survival[2]["dropped"] == pytest.approx(0.0)

    def test_uneven_conversation_lengths(self):
        """Conversations of different lengths - at_risk decreases."""
        results = [
            # r1: 1 turn, correct
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
            # r2: 2 turns, both correct
            TurnResult("r2", 0, "q", 2.0, 2.0, "2", True, "value_lookup"),
            TurnResult("r2", 1, "q", 3.0, 3.0, "3", True, "difference"),
        ]
        survival = compute_survival_rate(results)
        assert survival[0]["at_risk"] == 2
        assert survival[0]["survival"] == pytest.approx(1.0)
        assert survival[1]["at_risk"] == 1
        assert survival[1]["survival"] == pytest.approx(1.0)


class TestComputeErrorCascadeRate:
    def test_full_cascade(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 9.0, "9", False, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 9.0, "9", False, "difference"),
            TurnResult("r1", 2, "q", 3.0, 9.0, "9", False, "percentage"),
        ]
        assert compute_error_cascade_rate(results) == 1.0

    def test_no_cascade(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 9.0, "9", False, "value_lookup"),
            TurnResult("r1", 1, "q", 2.0, 2.0, "2", True, "difference"),
        ]
        assert compute_error_cascade_rate(results) == 0.0

    def test_no_errors(self):
        results = [
            TurnResult("r1", 0, "q", 1.0, 1.0, "1", True, "value_lookup"),
        ]
        assert compute_error_cascade_rate(results) == 0.0
