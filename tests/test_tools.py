"""Tests for src/agent/tools.py - safe_eval and calculator."""

import pytest

from src.agent.tools import calculator, safe_eval


class TestSafeEval:
    """Tests for the AST-based safe math evaluator."""

    @pytest.mark.parametrize(
        "expr, expected",
        [
            ("2 + 3", 5),
            ("10 - 4", 6),
            ("6 * 7", 42),
            ("10 / 4", 2.5),
            ("2 ** 10", 1024),
            ("-5", -5),
            ("-5 + 10", 5),
            ("2 + 3 * 4", 14),
            ("(2 + 3) * 4", 20),
            ("((1 + 2) * (3 + 4))", 21),
        ],
    )
    def test_arithmetic(self, expr, expected):
        assert safe_eval(expr) == expected

    # --- allowed built-in functions ---

    def test_abs_positive(self):
        assert safe_eval("abs(-42)") == 42

    def test_abs_already_positive(self):
        assert safe_eval("abs(7)") == 7

    def test_round_default(self):
        assert safe_eval("round(3.7)") == 4

    def test_round_with_ndigits(self):
        assert safe_eval("round(3.14159, 2)") == 3.14

    def test_min(self):
        assert safe_eval("min(5, 3, 8)") == 3

    def test_max(self):
        assert safe_eval("max(5, 3, 8)") == 8

    def test_function_in_expression(self):
        assert safe_eval("abs(-10) + max(1, 2)") == 12

    # --- integer vs float ---

    def test_integer_result(self):
        result = safe_eval("4 + 6")
        assert result == 10
        assert isinstance(result, int)

    def test_float_result(self):
        result = safe_eval("1 / 3")
        assert isinstance(result, float)

    def test_float_literal(self):
        assert safe_eval("3.14") == 3.14

    # --- error cases ---

    def test_division_by_zero(self):
        with pytest.raises(ZeroDivisionError):
            safe_eval("1 / 0")

    def test_unsupported_function(self):
        with pytest.raises(ValueError, match="Unsupported function"):
            safe_eval("eval('1+1')")

    def test_unsupported_string_constant(self):
        with pytest.raises(ValueError, match="Unsupported constant"):
            safe_eval("'hello'")

    def test_syntax_error(self):
        with pytest.raises(SyntaxError):
            safe_eval("2 +")

    def test_empty_expression(self):
        with pytest.raises(SyntaxError):
            safe_eval("")

    def test_import_blocked(self):
        with pytest.raises(ValueError, match="Unsupported function"):
            safe_eval("__import__('os')")

    def test_attribute_access_blocked(self):
        with pytest.raises(ValueError):
            safe_eval("(1).__class__")

    # --- financial-style expressions ---

    def test_percentage_change(self):
        result = safe_eval("(206588 - 181001) / 181001")
        assert round(result, 6) == round(25587 / 181001, 6)

    def test_complex_financial_calc(self):
        result = safe_eval("(100000 - 80000) / 80000 * 100")
        assert result == 25.0


class TestCalculator:
    """Tests for the calculator wrapper that returns strings."""

    def test_valid_expression(self):
        assert calculator("2 + 3") == "5"

    def test_float_result(self):
        assert calculator("10 / 3") == str(10 / 3)

    def test_error_returns_message(self):
        result = calculator("1 / 0")
        assert result == "Error evaluating '1 / 0': division by zero"

    def test_syntax_error_returns_message(self):
        result = calculator("2 ++")
        assert result.startswith("Error evaluating '2 ++':")

    def test_unsupported_func_returns_message(self):
        result = calculator("exec('hi')")
        assert result.startswith("Error evaluating 'exec('hi')': Unsupported function")
        assert "exec" in result
