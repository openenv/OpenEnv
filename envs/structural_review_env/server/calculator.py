# SPDX-License-Identifier: BSD-3-Clause

"""Arithmetic for the ``calculate`` tool.

The expression is parsed with ``ast`` and only numbers, arithmetic
operators, a few constants and functions from ``math`` are evaluated. No
names, attributes, calls or code outside that list are reached, so nothing
the agent writes is executed as Python.
"""

from __future__ import annotations

import ast
import math
import operator
from typing import Any, Callable, Dict

MAX_EXPRESSION_LENGTH = 500
MAX_POWER_EXPONENT = 64
MAX_MAGNITUDE = 1e100

_BINARY: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}
_FUNCTIONS: Dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "min": min,
    "max": max,
    "round": round,
    "exp": math.exp,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "radians": math.radians,
    "degrees": math.degrees,
    "hypot": math.hypot,
    "floor": math.floor,
    "ceil": math.ceil,
}


class CalculatorError(ValueError):
    """The expression is not allowed or cannot be evaluated."""


def _check(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalculatorError("only numbers are allowed")
    if not math.isfinite(value) or abs(value) > MAX_MAGNITUDE:
        raise CalculatorError("result is not finite or is too large")
    return value


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant):
        return _check(node.value)
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalculatorError(f"unknown name {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _check(_UNARY[type(node.op)](_eval(node.operand)))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_POWER_EXPONENT:
            raise CalculatorError(
                f"exponents above {MAX_POWER_EXPONENT} are not allowed"
            )
        try:
            return _check(_BINARY[type(node.op)](left, right))
        except (ZeroDivisionError, OverflowError) as exc:
            raise CalculatorError(str(exc)) from exc
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalculatorError("unknown function")
        if node.keywords:
            raise CalculatorError("keyword arguments are not allowed")
        args = [_eval(arg) for arg in node.args]
        try:
            return _check(_FUNCTIONS[node.func.id](*args))
        except (TypeError, ValueError, OverflowError) as exc:
            raise CalculatorError(f"{node.func.id}: {exc}") from exc
    raise CalculatorError(f"{type(node).__name__} is not allowed")


def evaluate(expression: str) -> float:
    """
    Evaluate an arithmetic expression such as `0.33 * sqrt(30)`.

    Args:
        expression (`str`):
            The expression. `^` is read as a power.

    Returns:
        `float`: The result.

    Raises:
        CalculatorError: If the expression is too long, is not arithmetic, or
            gives a result that is not a finite number.
    """
    if not isinstance(expression, str):
        raise CalculatorError("the expression must be a string")
    text = expression.replace("^", "**").strip()
    if not text:
        raise CalculatorError("the expression is empty")
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise CalculatorError(
            f"expressions are limited to {MAX_EXPRESSION_LENGTH} characters"
        )
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculatorError(f"syntax error: {exc.msg}") from exc
    return _eval(tree)
