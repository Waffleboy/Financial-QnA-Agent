"""Tool definitions for the ConvFinQA agent.
Extend this file with more tools if needed
"""

import ast
import operator
from typing import Any, cast

# These dont really change often so I think its fine to hardcode them here instead of making them configurable.
# allowed operators for safe_eval
OPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

# allowed built-in functions
ALLOWED_FUNCS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
}


def safe_eval(expr: str) -> float | int:
    """Safely evaluate a math expression using AST parsing.

    Supports arithmetic operators (+, -, *, /, **) and
    built-in functions: abs, round, min, max.
    """

    def _eval(node: ast.expr) -> float | int:
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float)):
                raise ValueError(f"Unsupported constant: {node.value!r}")
            return node.value
        elif isinstance(node, ast.BinOp):
            op_func = OPS.get(type(node.op))
            if op_func is None:
                raise ValueError(
                    f"Unsupported binary operator: {type(node.op).__name__}"
                )
            return cast(float | int, op_func(_eval(node.left), _eval(node.right)))
        elif isinstance(node, ast.UnaryOp):
            op_func = OPS.get(type(node.op))
            if op_func is None:
                raise ValueError(
                    f"Unsupported unary operator: {type(node.op).__name__}"
                )
            return cast(float | int, op_func(_eval(node.operand)))
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                raise ValueError(f"Unsupported function: {ast.dump(node.func)}")
            func = ALLOWED_FUNCS[node.func.id]
            args = [_eval(arg) for arg in node.args]
            return cast(float | int, func(*args))
        else:
            raise ValueError(f"Unsupported expression: {ast.dump(node)}")

    tree = ast.parse(expr, mode="eval")
    return _eval(tree.body)


def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Use this for ALL arithmetic.

    Args:
        expression: A Python math expression, e.g. '(206588 - 181001) / 181001'
    """
    try:
        return str(safe_eval(expression))

    # can split out for individual error messages if we want, but for now just catch all eval errors and return a generic message.
    except (
        ValueError,
        SyntaxError,
        TypeError,
        ZeroDivisionError,
        ArithmeticError,
    ) as e:
        return f"Error evaluating '{expression}': {e}"
