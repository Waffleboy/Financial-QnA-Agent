"""Tests for numeric answer extraction and comparison."""

import pytest

from eval.extractors import extract_number, numbers_match, parse_gold_answer


class TestExtractNumber:
    """Extract a numeric value from free-text agent response."""

    def test_plain_integer(self):
        assert extract_number("The revenue was 100000.") == 100000.0

    def test_plain_float(self):
        assert extract_number("The answer is 25.14.") == 25.14

    def test_negative(self):
        assert extract_number("The change was -10.") == -10.0

    def test_percentage_symbol(self):
        # "25%" should be extracted as 0.25 (normalized to decimal)
        assert extract_number("The increase was 25%.") == 0.25

    def test_percentage_word(self):
        assert extract_number("The increase was 25 percent.") == 0.25

    def test_negative_percentage(self):
        assert extract_number("The change was -21.1%.") == pytest.approx(-0.211)

    def test_comma_separated(self):
        assert extract_number("Revenue is 1,200,000.") == 1200000.0

    def test_dollar_sign(self):
        assert extract_number("Revenue is $206,588.") == 206588.0

    def test_text_answer_yes(self):
        assert extract_number("Yes, it did outperform.") == "yes"

    def test_text_answer_no(self):
        assert extract_number("No, it did not.") == "no"

    def test_yes_word_boundary(self):
        # Should not treat "yesterday" as "yes"
        assert extract_number("Yesterday.") is None

    def test_no_number_found(self):
        assert extract_number("I cannot determine this.") is None

    def test_no_with_number_prefers_number(self):
        # "No, the revenue was 95000" should extract 95000, not "no"
        assert (
            extract_number("No, the revenue was not 100000, it was 95000.") == 95000.0
        )

    def test_yes_with_number_prefers_number(self):
        assert extract_number("Yes, the value was 42000.") == 42000.0

    def test_multiple_numbers_takes_last(self):
        assert (
            extract_number("Revenue was 100000 and expenses 60000, so profit is 40000.")
            == 40000.0
        )

    def test_scientific_notation(self):
        assert extract_number("The value is 1.5e6.") == 1500000.0

    def test_percentage_with_decimal(self):
        assert extract_number("That represents 14.1%.") == 0.141

    def test_zero(self):
        assert extract_number("The difference is 0.") == 0.0

    def test_small_decimal_percentage(self):
        assert extract_number("The rate was 0.5%.") == 0.005

    def test_ignores_year_when_value_present(self):
        # Should return 100000, not 2023
        assert extract_number("The revenue was 100000 in 2023.") == 100000.0

    def test_final_answer_tag_wins(self):
        # Prefer value after FINAL_ANSWER even if later numbers appear
        text = "Computed 100000 for 2023. FINAL_ANSWER: 95000. See 2024 report."
        assert extract_number(text) == 95000.0


class TestParseGoldAnswer:
    """Parse gold executed_answer which can be float, int, or string."""

    def test_float_passthrough(self):
        assert parse_gold_answer(100000.0) == 100000.0

    def test_int_passthrough(self):
        assert parse_gold_answer(100000) == 100000.0

    def test_string_number(self):
        assert parse_gold_answer("100000") == 100000.0

    def test_string_float(self):
        assert parse_gold_answer("0.25") == 0.25

    def test_string_text(self):
        assert parse_gold_answer("yes") == "yes"

    def test_string_no(self):
        assert parse_gold_answer("no") == "no"

    def test_string_with_commas(self):
        assert parse_gold_answer("1,200,000") == 1200000.0

    def test_string_percent(self):
        assert parse_gold_answer("25%") == 0.25

    def test_string_dollar(self):
        assert parse_gold_answer("$1,200") == 1200.0


class TestNumbersMatch:
    """Compare extracted answer to gold executed_answer with tolerance."""

    def test_exact_match(self):
        assert numbers_match(100000.0, 100000.0) is True

    def test_within_relative_tolerance(self):
        assert numbers_match(100500.0, 100000.0) is True

    def test_outside_relative_tolerance(self):
        assert numbers_match(105000.0, 100000.0) is False

    def test_near_zero_absolute_tolerance(self):
        assert numbers_match(0.001, 0.0) is True

    def test_near_zero_outside_tolerance(self):
        assert numbers_match(0.1, 0.0) is False

    def test_negative_match(self):
        assert numbers_match(-10.0, -10.0) is True

    def test_percentage_scale_mismatch(self):
        # Agent says 25 (meaning 25%), gold is 0.25
        assert numbers_match(25.0, 0.25, is_percentage=True) is True

    def test_percentage_scale_no_flag(self):
        # Without is_percentage flag, 25.0 vs 0.25 should NOT match
        assert numbers_match(25.0, 0.25) is False

    def test_percentage_scale_mismatch_negative(self):
        assert numbers_match(-21.1, -0.211, is_percentage=True) is True

    def test_text_match(self):
        assert numbers_match("yes", "yes") is True

    def test_text_mismatch(self):
        assert numbers_match("yes", "no") is False

    def test_none_pred(self):
        assert numbers_match(None, 100.0) is False

    def test_rounding_difference(self):
        assert numbers_match(0.141, 0.14136) is True

    def test_large_rounding(self):
        assert numbers_match(1877.0, 18770.0) is False

    def test_exact_boundary_relative(self):
        # Exactly 1% off should still match (<=, not <)
        assert numbers_match(101.0, 100.0, relative_tolerance=0.01) is True

    def test_exact_boundary_absolute(self):
        # Exactly at absolute tolerance should match
        assert numbers_match(0.005, 0.0, absolute_tolerance=0.005) is True

    def test_percentage_scale_up_matches(self):
        # Agent says 0.8 (extracted from "80.0%"), gold is 80.0
        assert numbers_match(0.8, 80.0, is_percentage=True) is True

    def test_percentage_small_scale_up(self):
        # Agent says 0.017 (extracted from "1.7%"), gold is 1.697
        assert numbers_match(0.017, 1.697, is_percentage=True) is True

    def test_3dp_rounding(self):
        # 0.01697 rounds to 0.017, gold 0.01697 rounds to 0.017 - should match
        assert numbers_match(0.017, 0.01697) is True
