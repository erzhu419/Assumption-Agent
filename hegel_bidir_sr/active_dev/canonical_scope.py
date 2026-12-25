"""Canonical structural features and training-box geometry for offline policies."""

import ast
from functools import lru_cache
import math
import operator
import re

import numpy as np
import sympy as sp


_FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs, "tanh": sp.tanh, "sinh": sp.sinh,
    "cosh": sp.cosh, "arctan": sp.atan,
}
_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
}
_CLASSES = {
    sp.sin: "trig", sp.cos: "trig", sp.tan: "trig", sp.tanh: "sigmoidal",
    sp.atan: "sigmoidal", sp.log: "log", sp.Abs: "abs",
    sp.sinh: "hyperbolic", sp.cosh: "hyperbolic",
}
# Follow the evaluator's family precedence, with axes resolving ties.
_PRIORITY = (
    "sigmoidal", "trig", "exp_decay", "exp", "hyperbolic", "log",
    "rational_denom", "reciprocal", "power_frac", "poly_deg>=3",
    "cross_prod", "quadratic", "abs", "linear", "constant",
)


def _parse(source, n_vars):
    """Construct SymPy objects directly. No source text reaches an evaluator.

    The source AST also provides a fallback for domain restrictions erased by
    algebraic cancellation, for example the missing point in x0 / x0.
    """
    if not isinstance(source, str) or len(source) > 2048 or not source.isascii():
        raise ValueError("Invalid expression text")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("Invalid expression syntax") from error
    if sum(1 for _ in ast.walk(tree)) > 150:
        raise ValueError("Too many AST nodes")
    symbols = _FUNCTIONS.copy()
    singular = set()

    def build(node):
        if isinstance(node, ast.Name):
            name = node.id
            if re.fullmatch(r"x(0|[1-9][0-9]*)", name) and int(name[1:]) < n_vars:
                axes = {name}
            elif re.fullmatch(r"c[0-9]+|[ab]", name):
                axes = set()
            else:
                raise ValueError(f"Unknown symbol {name}")
            if name not in symbols:
                symbols[name] = sp.Symbol(name)
            return symbols[name], axes
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not math.isfinite(node.value):
                raise ValueError("Nonfinite numeric literal")
            # Strict sympification only receives native numbers. Use exact
            # decimals so 0.5, 1/2 and the exponent in sqrt coincide.
            value = sp.sympify(node.value, locals=symbols, strict=True)
            return (sp.Rational(str(node.value)) if value.is_Float else value), set()
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            child, axes = build(node.operand)
            return (-child if isinstance(node.op, ast.USub) else child), axes
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords):
            name = node.func.id
            child, axes = build(node.args[0])
            if name in {"sqrt", "log", "tan"}:
                singular.update(axes)
            return symbols[name](child, evaluate=False), axes
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, a = build(node.left)
            right, b = build(node.right)
            if isinstance(node.op, ast.Div):
                singular.update(b)
            elif isinstance(node.op, ast.Pow):
                if right.is_Rational and abs(right) > 64 and not left.is_Symbol:
                    raise ValueError("Power outside the structural analysis range")
                if right.could_extract_minus_sign() or (right.is_Rational and right.q != 1):
                    singular.update(a)
            value = _BINARY[type(node.op)](left, right)
            if value.is_Rational and max(int(value.p).bit_length(), int(value.q).bit_length()) > 4096:
                raise ValueError("Numeric expression too large")
            return value, a | b
        raise ValueError("Unsupported expression syntax")

    try:
        expr, _ = build(tree.body)
    except ArithmeticError as error:
        raise ValueError("Invalid arithmetic") from error
    return expr, tuple(sorted(singular))


def _expansion_size(expr):
    """Bound distributive expansion, including inside function arguments."""
    children = [_expansion_size(arg) for arg in expr.args]
    if any(n > 256 for n in children):
        return 257
    if expr.is_Add:
        return sum(children)
    if expr.is_Mul:
        return math.prod(children)
    if expr.is_Pow and expr.exp.is_Integer and expr.exp > 0 and children[0] > 1:
        return children[0] ** min(9, int(expr.exp))
    return 1


@lru_cache(maxsize=8192)
def _features(expr):
    """Count canonical operators and literals, and pair operators with axes."""
    if expr.is_Symbol:
        axes = (expr.name,) if expr.name.startswith("x") else ()
        return axes, frozenset(), 0
    if not expr.args:
        return (), frozenset(), 1
    children = [_features(child) for child in expr.args]
    axes = tuple(sorted({x for variables, _, _ in children for x in variables}))
    pairs = set().union(*(features for _, features, _ in children))
    count = sum(size for _, _, size in children)
    count += len(children) - 1 if expr.is_Add or expr.is_Mul else 1
    if axes:
        if expr.func in _CLASSES:
            pairs.add((_CLASSES[expr.func], axes))
        elif expr.func == sp.exp:
            pairs.add(("exp_decay" if expr.args[0].could_extract_minus_sign() else "exp", axes))
        elif expr.is_Pow:
            base, power = expr.args
            if power.could_extract_minus_sign() and children[0][0]:
                pairs.add(("reciprocal", children[0][0]))
                if base.is_Add:
                    pairs.add(("rational_denom", children[0][0]))
                    if base.has(sp.exp):
                        pairs.add(("sigmoidal", children[0][0]))
            if not power.is_Integer:
                pairs.add(("power_frac", axes))
            elif power >= 3:
                pairs.add(("poly_deg>=3", axes))
            elif power == 2:
                pairs.add(("quadratic", axes))
        elif expr.is_Mul and len(axes) > 1 and sum(bool(c[0]) for c in children) >= 2:
            pairs.add(("cross_prod", axes))
            powers = [(base, exponent) for base, exponent in expr.as_powers_dict().items()
                      if base.is_Symbol and base.name.startswith("x")
                      and exponent.is_Integer and exponent > 0]
            if len(powers) > 1 and sum(degree for _, degree in powers) >= 3:
                pairs.add(("poly_deg>=3", tuple(sorted(var.name for var, _ in powers))))
    return axes, frozenset(pairs), count


def _tag(pair):
    op, variables = pair
    return f"{op}({','.join(variables)})"


@lru_cache(maxsize=2048)
def _scopes(source, n_vars):
    expr, singular = _parse(source, n_vars)
    if _expansion_size(expr) <= 256:
        # Distribute products and integer powers only. Expanding logarithms
        # or noninteger powers would require assumptions about the domain.
        expr = sp.expand(expr, basic=False, log=False, power_base=False, power_exp=False)
    axes, pairs, count = _features(expr)
    if not pairs:
        pairs = frozenset({("linear" if axes else "constant", axes)})
    motif = _tag(min(pairs, key=lambda pair: (_PRIORITY.index(pair[0]), pair[1])))
    n_params = len(expr.free_symbols) - len(axes)
    return pairs, motif, axes, singular, count + n_params


def extract_canonical_scopes(expr_str, n_vars) -> dict:
    """Return immutable feature values, with a fresh dictionary per call."""
    pairs, motif, active, singular, mdl = _scopes(expr_str, n_vars)
    return dict(operator_axis_pairs=pairs, primary_motif=motif, active_vars=active,
                singular_vars=singular, complexity_mdl=mdl)


def extract_edit_scope(cand_scopes, ref_scopes) -> tuple[str, str]:
    """Label a structural edit relative to the current feedback incumbent."""
    diff = cand_scopes["operator_axis_pairs"] ^ ref_scopes["operator_axis_pairs"]
    motif = "|".join(map(_tag, sorted(diff))) or cand_scopes["primary_motif"]
    singular = tuple(sorted(set(cand_scopes["singular_vars"]) ^ set(ref_scopes["singular_vars"])))
    return motif, repr((motif, singular, cand_scopes["primary_motif"]))


def assign_region(X, X_train) -> np.ndarray:
    """Use the training box, with radial distance in units of its half-diagonal.

    Each coordinate is scaled by its training half-width. One-dimensional
    shifts retain their direction even at large distances.
    """
    train, points = np.asarray(X_train, dtype=float), np.asarray(X, dtype=float)
    if train.ndim == 1:
        train = train[:, None]
    if points.ndim == 1:
        points = points.reshape(-1, train.shape[1])
    if train.ndim != 2 or points.ndim != 2 or points.shape[1] != train.shape[1]:
        raise ValueError("Expected coordinate matrices of the same dimension")
    lo, hi = train.min(axis=0), train.max(axis=0)
    below, above = points < lo, points > hi
    region = np.full(len(points), "interior", dtype="<U11")
    region[below.any(axis=1)] = "low_edge"
    region[above.any(axis=1)] = "high_edge"
    if train.shape[1] > 1:
        width = (hi - lo) / 2
        scaled = (points - (lo + width)) / np.where(width > 0, width, 1.0)
        extreme = np.mean(scaled ** 2, axis=1) > 1.5 ** 2
        region[((below | above).sum(axis=1) >= 2) | extreme] = "outer_multi"
    return region
