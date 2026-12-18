"""Restricted symbolic differentiation.

Expressions are structured nodes, not strings. There is no eval, no
unrestricted sympify, and no parse_expr. SymPy differentiates only after the
node has been checked. A correct Jacobian does not prove that the physical
model is the right one.
"""

from __future__ import annotations

import math
import re
from typing import Any

import sympy as sp

from robotutor.math.util import matrix_latex

MAX_DEPTH = 12
MAX_NODES = 64
MAX_POWER = 6
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}")
_OPS = {
    "add": "n",
    "sub": 2,
    "mul": "n",
    "div": 2,
    "pow": 2,
    "neg": 1,
    "sin": 1,
    "cos": 1,
    "atan2": 2,
    "sqrt": 1,
}


class ExpressionError(ValueError):
    pass


def _symbol(name: str, allowed: dict[str, sp.Symbol]) -> sp.Symbol:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ExpressionError(f"invalid symbol name {name!r}")
    if name not in allowed:
        raise ExpressionError(f"symbol {name} was not declared")
    return allowed[name]


def node_to_sympy(node: Any, allowed: dict[str, sp.Symbol], counter: list[int] | None = None, depth: int = 0):
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_NODES:
        raise ExpressionError(f"expression exceeds {MAX_NODES} nodes")
    if depth > MAX_DEPTH:
        raise ExpressionError(f"expression exceeds depth {MAX_DEPTH}")
    if not isinstance(node, dict):
        raise ExpressionError("expression nodes must be objects, not strings or code")
    keys = set(node)
    if keys == {"symbol"}:
        return _symbol(node["symbol"], allowed)
    if keys == {"const"}:
        value = node["const"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ExpressionError("constants must be real numbers")
        if not math.isfinite(float(value)) or abs(float(value)) > 1e6:
            raise ExpressionError("constant is outside the allowed numeric range")
        if isinstance(value, int):
            return sp.Integer(value)
        return sp.Float(value)
    if keys == {"constant"}:
        if node["constant"] == "pi":
            return sp.pi
        if node["constant"] == "e":
            return sp.E
        raise ExpressionError("only the named constants pi and e are allowed")
    if "op" not in node or "args" not in node or not keys <= {"op", "args"}:
        raise ExpressionError("unsupported expression node")
    op = node["op"]
    args = node["args"]
    if op not in _OPS:
        raise ExpressionError(f"operation {op!r} is not allowed")
    if not isinstance(args, list):
        raise ExpressionError("operation arguments must be a list")
    arity = _OPS[op]
    if arity != "n" and len(args) != arity:
        raise ExpressionError(f"{op} expects {arity} arguments")
    if arity == "n" and len(args) < 2:
        raise ExpressionError(f"{op} expects at least two arguments")
    parsed = [node_to_sympy(arg, allowed, counter, depth + 1) for arg in args]
    if op == "add":
        return sp.Add(*parsed)
    if op == "sub":
        return parsed[0] - parsed[1]
    if op == "mul":
        return sp.Mul(*parsed)
    if op == "div":
        return parsed[0] / parsed[1]
    if op == "neg":
        return -parsed[0]
    if op == "sin":
        return sp.sin(parsed[0])
    if op == "cos":
        return sp.cos(parsed[0])
    if op == "sqrt":
        return sp.sqrt(parsed[0])
    if op == "atan2":
        return sp.atan2(parsed[0], parsed[1])
    exponent = node["args"][1]
    if not isinstance(exponent, dict) or set(exponent) != {"const"}:
        raise ExpressionError("powers must use a numeric constant exponent")
    power = exponent["const"]
    if isinstance(power, bool) or not isinstance(power, int) or isinstance(power, bool):
        raise ExpressionError("power exponents must be integers")
    if power < 0 or power > MAX_POWER:
        raise ExpressionError(f"power exponents must be integers from 0 through {MAX_POWER}")
    return parsed[0] ** sp.Integer(power)


def _symbols(names: list[str]) -> dict[str, sp.Symbol]:
    if not isinstance(names, list) or not names:
        raise ExpressionError("symbols must be a non-empty list")
    allowed = {}
    for name in names:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ExpressionError(f"invalid symbol name {name!r}")
        if name in allowed:
            raise ExpressionError(f"duplicate symbol {name}")
        allowed[name] = sp.Symbol(name, real=True)
    return allowed


def differentiate(expressions, symbols, variables, values=None) -> dict:
    if isinstance(expressions, str):
        raise ExpressionError("string expressions are rejected; use structured nodes")
    if isinstance(expressions, dict):
        expressions = [expressions]
    if not isinstance(expressions, list) or not expressions:
        raise ExpressionError("expressions must be a non-empty list of nodes")
    if len(expressions) > 16:
        raise ExpressionError("too many expressions")
    allowed = _symbols(list(symbols))
    if not isinstance(variables, list) or not variables:
        raise ExpressionError("variables must list the differentiation order")
    missing = [name for name in variables if name not in allowed]
    if missing:
        raise ExpressionError(f"differentiation variables were not declared: {missing}")
    parsed = [node_to_sympy(node, allowed) for node in expressions]
    ordered = [allowed[name] for name in variables]
    jacobian = sp.Matrix(parsed).jacobian(sp.Matrix(ordered))
    numeric = None
    if values is not None:
        if not isinstance(values, dict):
            raise ExpressionError("values must be an object of symbol names to numbers")
        substitution = {}
        for key, raw in values.items():
            if key not in allowed:
                raise ExpressionError(f"value given for undeclared symbol {key}")
            if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
                raise ExpressionError(f"value for {key} must be a finite number")
            substitution[allowed[key]] = raw
        try:
            numeric = jacobian.subs(substitution).evalf()
            numeric_rows = [[float(numeric[i, j]) for j in range(numeric.cols)] for i in range(numeric.rows)]
        except Exception as exc:
            raise ExpressionError(f"numerical evaluation failed: {exc}") from exc
        numeric = numeric_rows
    expression_text = [sp.sstr(item) for item in parsed]
    return {
        "expressions": expression_text,
        "variables": list(variables),
        "jacobian": _matrix_to_text(jacobian),
        "jacobian_rows": jacobian.rows,
        "jacobian_columns": jacobian.cols,
        "dimensions": [jacobian.rows, jacobian.cols],
        "numeric_jacobian": numeric,
        "latex": sp.latex(sp.Matrix(parsed)),
        "jacobian_latex": sp.latex(jacobian),
        "limitation": "The Jacobian differentiates the supplied expression. It does not establish that the expression is the correct physical model.",
    }


def _matrix_to_text(matrix: sp.Matrix) -> list[list[str]]:
    return [[sp.sstr(matrix[i, j]) for j in range(matrix.cols)] for i in range(matrix.rows)]


def _sym(name: str) -> dict:
    return {"symbol": name}


def _mul(*args: dict) -> dict:
    return {"op": "mul", "args": list(args)}


def _add(*args: dict) -> dict:
    return {"op": "add", "args": list(args)}


def _sub(left: dict, right: dict) -> dict:
    return {"op": "sub", "args": [left, right]}


def motion_model(name: str) -> dict:
    """Return a verified symbolic template. The caller still has to decide if it fits the problem."""

    catalog = {
        "scalar_angle_integration": {
            "symbols": ["theta", "omega", "dt"],
            "variables": ["theta", "omega", "dt"],
            "expressions": [_add(_sym("theta"), _mul(_sym("omega"), _sym("dt")))],
            "assumption": "Angle is the state. Angular velocity is an external input, not an estimated state, and dt is known.",
        },
        "translation_2d": {
            "symbols": ["x", "y", "vx", "vy", "dt"],
            "variables": ["x", "y", "vx", "vy", "dt"],
            "expressions": [
                _add(_sym("x"), _mul(_sym("vx"), _sym("dt"))),
                _add(_sym("y"), _mul(_sym("vy"), _sym("dt"))),
            ],
            "assumption": "Planar position is the state. Measured velocities are controls.",
        },
        "unicycle": {
            "symbols": ["x", "y", "theta", "v", "omega", "dt"],
            "variables": ["x", "y", "theta", "v", "omega", "dt"],
            "expressions": [
                _add(_sym("x"), _mul(_sym("v"), _sym("dt"), {"op": "cos", "args": [_sym("theta")]})),
                _add(_sym("y"), _mul(_sym("v"), _sym("dt"), {"op": "sin", "args": [_sym("theta")]})),
                _add(_sym("theta"), _mul(_sym("omega"), _sym("dt"))),
            ],
            "assumption": "Unicycle pose (x, y, theta). v and omega are controls for this template.",
        },
        "bicycle": {
            "symbols": ["x", "y", "theta", "v", "delta", "dt", "L"],
            "variables": ["x", "y", "theta", "v", "delta", "dt"],
            "expressions": [
                _add(_sym("x"), _mul(_sym("v"), _sym("dt"), {"op": "cos", "args": [_sym("theta")]})),
                _add(_sym("y"), _mul(_sym("v"), _sym("dt"), {"op": "sin", "args": [_sym("theta")]})),
                _add(
                    _sym("theta"),
                    _mul(
                        _sym("v"),
                        _sym("dt"),
                        {
                            "op": "div",
                            "args": [
                                {"op": "sin", "args": [_sym("delta")]},
                                _mul({"op": "cos", "args": [_sym("delta")]}, _sym("L")),
                            ],
                        },
                    ),
                ),
            ],
            "assumption": "Bicycle model with wheelbase L and steering angle delta. tan(delta) is written as sin/cos so the restricted node set can represent it. Invalid at delta = pi/2.",
        },
        "range": {
            "symbols": ["x", "y", "lx", "ly"],
            "variables": ["x", "y", "lx", "ly"],
            "expressions": [
                {
                    "op": "sqrt",
                    "args": [
                        _add(
                            {"op": "pow", "args": [_sub(_sym("lx"), _sym("x")), {"const": 2}]},
                            {"op": "pow", "args": [_sub(_sym("ly"), _sym("y")), {"const": 2}]},
                        )
                    ],
                }
            ],
            "assumption": "Planar range to a landmark. Undefined when the landmark coincides with the robot.",
        },
        "bearing": {
            "symbols": ["x", "y", "theta", "lx", "ly"],
            "variables": ["x", "y", "theta", "lx", "ly"],
            "expressions": [
                _sub(
                    {"op": "atan2", "args": [_sub(_sym("ly"), _sym("y")), _sub(_sym("lx"), _sym("x"))]},
                    _sym("theta"),
                )
            ],
            "assumption": "Bearing equals atan2(ly - y, lx - x) - theta, with theta the robot heading.",
        },
        "gravity_projection": {
            "symbols": ["theta", "g"],
            "variables": ["theta"],
            "expressions": [_mul(_sym("g"), {"op": "sin", "args": [_sym("theta")]})],
            "assumption": "A scalar specific-force projection g*sin(theta). Do not use this for an arbitrary pendulum unless the problem states it.",
        },
        "static_landmark": {
            "symbols": ["lx", "ly"],
            "variables": ["lx", "ly"],
            "expressions": [_sym("lx"), _sym("ly")],
            "assumption": "A static landmark stays where it is. The motion Jacobian with respect to its own coordinates is the identity.",
        },
        "dynamic_landmark": {
            "symbols": ["lx", "ly", "vx", "vy", "dt"],
            "variables": ["lx", "ly", "vx", "vy"],
            "expressions": [
                _add(_sym("lx"), _mul(_sym("vx"), _sym("dt"))),
                _add(_sym("ly"), _mul(_sym("vy"), _sym("dt"))),
            ],
            "assumption": "Landmark position is integrated from a velocity. Use this only when the landmark is not static.",
        },
    }
    if name not in catalog:
        raise ExpressionError(f"unknown symbolic template {name}")
    spec = catalog[name]
    result = differentiate(spec["expressions"], spec["symbols"], spec["variables"])
    result["template"] = name
    result["assumption"] = spec["assumption"]
    result["matrix_latex"] = result["jacobian_latex"]
    result["example_latex"] = matrix_latex([[0]]) if False else result["latex"]
    return result
