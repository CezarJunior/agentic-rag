"""Safe mathematical expression evaluator.

Uses numexpr when available (fast, safe) and falls back to a restricted
ast.literal_eval approach. Never calls eval() on arbitrary Python code.
"""
from __future__ import annotations

import ast
import math
import operator
import re


# ── AST-based safe evaluator ──────────────────────────────────────────────────

_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_ALLOWED_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
    "pi": math.pi,
    "e": math.e,
}


def _ast_eval(node):
    """Recursively evaluate a safe subset of Python AST."""
    if isinstance(node, ast.Num):  # Python < 3.8
        return node.n
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"Unsupported constant: {node.value!r}")
    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
        return op_fn(_ast_eval(node.left), _ast_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        op_fn = _ALLOWED_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_ast_eval(node.operand))
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
            fn = _ALLOWED_FUNCS[node.func.id]
            args = [_ast_eval(a) for a in node.args]
            return fn(*args)
        raise ValueError(f"Function not allowed: {getattr(node.func, 'id', '?')}")
    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_FUNCS:
            return _ALLOWED_FUNCS[node.id]
        raise ValueError(f"Name not allowed: {node.id!r}")
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def _extract_expression(text: str) -> str:
    """Try to pull a math expression out of a natural-language string.

    Examples
    --------
    "what is 3 * 7 + 2?" → "3 * 7 + 2"
    "calculate sqrt(144)" → "sqrt(144)"
    """
    # Strip common prefixes
    text = re.sub(
        r"(?i)^(what\s+is|calculate|compute|evaluate|solve|find|=)\s*", "", text.strip()
    )
    text = text.rstrip("?. ").strip()
    return text


def safe_calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely.

    Tries numexpr first (if installed) then falls back to an AST evaluator.
    Never uses Python's ``eval()`` on arbitrary code.

    Parameters
    ----------
    expression:
        A mathematical expression string, optionally wrapped in natural
        language (e.g., "What is 3 * (2 + 5)?").

    Returns
    -------
    str
        The numeric result as a string, or an error message.
    """
    expr = _extract_expression(expression)

    # ── attempt numexpr ───────────────────────────────────────────────────
    try:
        import numexpr

        result = numexpr.evaluate(expr).item()
        return f"{result:g}"
    except Exception:  # noqa: BLE001
        pass

    # ── AST fallback ──────────────────────────────────────────────────────
    try:
        tree = ast.parse(expr, mode="eval")
        result = _ast_eval(tree.body)
        if isinstance(result, float) and result == int(result):
            result = int(result)
        return str(result)
    except ZeroDivisionError:
        return "Error: Division by zero."
    except (ValueError, TypeError, SyntaxError) as exc:
        return f"Error evaluating expression '{expr}': {exc}"
    except Exception as exc:  # noqa: BLE001
        return f"Unexpected error: {exc}"
