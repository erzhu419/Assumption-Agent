"""Restricted equation language, training-only parameter fitting and certification."""
from __future__ import annotations

import ast
from itertools import combinations
import math
import re
from sys import float_info
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from ..core.types import EvalFeedback
from .scidiscovery_data import Problem, _corr, residual_signals

MAX_AST_NODES = 80
MAX_EXPRESSION_CHARS = 8192
_FUNCTIONS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log,
    "sqrt": np.sqrt, "abs": np.abs, "tanh": np.tanh, "sinh": np.sinh,
    "cosh": np.cosh, "arctan": np.arctan,
}
_BINARY = {
    ast.Add: ("+", np.add), ast.Sub: ("-", np.subtract), ast.Mult: ("*", np.multiply),
    ast.Div: ("/", np.divide), ast.Pow: ("**", np.power),
}
_UNARY = {ast.UAdd: ("+", np.positive), ast.USub: ("-", np.negative)}


def _parse_expression(expr: str, n_vars: int) -> tuple[dict, ast.expr | None]:
    """Validate the entire tree and retain only a safe expression for compilation."""
    variables = {f"x{i}" for i in range(n_vars)}
    parameters = {f"c{i}" for i in range(10)}
    info = dict(
        valid=False, syntax_error="", has_caret="^" in expr, ast_nodes=0,
        n_params=0, has_trig=False, has_exp=False, has_log=False, has_div=False,
        has_cross_term=False, has_saturation=False, is_pure_poly=False,
        max_poly_degree=None, redundant_const_product=False, exp_high_degree=False,
        definite_zero_divisor=False, div_zero_risk=False, has_unguarded_denom=False,
    )
    sets = {key: set() for key in (
        "param_names", "vars_used", "ops_used", "disallowed_names", "oob_vars",
        "oob_params", "unguarded_log_vars", "unguarded_sqrt_vars",
        "unguarded_div_vars", "unused_params",
    )}
    info.update({key: [] for key in sets})
    if len(expr) > MAX_EXPRESSION_CHARS or not expr.isascii() or re.search(r"#|\\|\b0[xob]", expr, re.I):
        info["syntax_error"] = "Use decimal numbers and ordinary arithmetic only."
        return info, None
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, OverflowError, SyntaxWarning):
        info["syntax_error"] = "Expected one arithmetic expression."
        return info, None
    info["ast_nodes"] = sum(1 for _ in ast.walk(tree))
    if info["ast_nodes"] > MAX_AST_NODES:
        info["syntax_error"] = f"Reduce the expression to {MAX_AST_NODES} AST nodes."
        return info, None

    def direct_arg(node, kind):
        if isinstance(node, ast.Name) and node.id in variables:
            sets[f"unguarded_{kind}_vars"].add(int(node.id[1:]))

    def unguarded_input(node):
        """Stop at guards on each path, checking other denominator terms separately."""
        if isinstance(node, ast.Name):
            return node.id in variables
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in {"abs", "exp", "cosh"}):
            return False
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            power = node.right
            if isinstance(power, ast.UnaryOp) and isinstance(power.op, ast.UAdd):
                power = power.operand
            if (isinstance(power, ast.Constant) and type(power.value) in (int, float)
                    and power.value > 0 and power.value % 2 == 0):
                return False
        return any(unguarded_input(child) for child in ast.iter_child_nodes(node))

    def visit(node):
        """Return the variable support and degree, with None for non-polynomials."""
        if isinstance(node, ast.Name):
            name = node.id
            if name in variables:
                sets["vars_used"].add(name)
                return {name}, 1
            if name in parameters:
                sets["param_names"].add(name)
            elif re.fullmatch(r"x\d+", name):
                sets["oob_vars"].add(name)
            elif re.fullmatch(r"c\d+", name):
                sets["oob_params"].add(name)
            else:
                sets["disallowed_names"].add(name)
            return set(), 0
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if abs(node.value) <= float_info.max:
                return set(), 0
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            func = node.func.id
            if func not in _FUNCTIONS:
                sets["disallowed_names"].add(func)
            if len(node.args) != 1 or node.keywords:
                info["syntax_error"] = "Functions require one positional argument."
                return set(), None
            sets["ops_used"].add(func)
            support, degree = visit(node.args[0])
            if func in {"log", "sqrt"}:
                direct_arg(node.args[0], func)
            if func == "exp" and degree is not None and degree >= 2:
                info["exp_high_degree"] = True
            if len(support) > 1:
                info["has_cross_term"] = True
            return support, None
        elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            sets["ops_used"].add(_UNARY[type(node.op)][0])
            return visit(node.operand)
        elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op = _BINARY[type(node.op)][0]
            sets["ops_used"].add(op)
            left, a = visit(node.left)
            right, b = visit(node.right)
            support = left | right
            degree = None
            if op == "/":
                direct_arg(node.right, "div")
                if isinstance(node.right, ast.Constant) and node.right.value == 0:
                    info["definite_zero_divisor"] = True
                if right:
                    info["has_saturation"] = True
                    info["has_unguarded_denom"] |= unguarded_input(node.right)
                elif b == 0:
                    degree = a
            elif op == "*":
                if all(isinstance(arg, ast.Name) and arg.id in parameters
                       for arg in (node.left, node.right)):
                    info["redundant_const_product"] = True
                if a is not None and b is not None:
                    degree = a + b
            elif op == "**":
                if isinstance(node.right, ast.Constant) and a is not None and b == 0:
                    exponent = node.right.value
                    if exponent >= 0 and exponent == int(exponent):
                        degree = a * int(exponent)
            elif a is not None and b is not None:
                degree = max(a, b)
            if len(support) > 1 and (op == "**" or (op in {"*", "/"} and left and right)):
                info["has_cross_term"] = True
            return support, degree
        info["syntax_error"] = "Unsupported operator, literal or function call."
        return set(), None

    _, degree = visit(tree.body)
    ops = sets["ops_used"]
    params = sets["param_names"]
    if params:
        sets["unused_params"] = {f"c{i}" for i in range(int(max(params)[1:]))} - params
    info.update({key: sorted(values) for key, values in sets.items()})
    info.update(
        valid=not (info["syntax_error"] or sets["oob_vars"] or sets["oob_params"]
                   or sets["disallowed_names"]),
        has_trig=bool(ops & {"sin", "cos", "tan"}), has_exp="exp" in ops,
        has_log="log" in ops, has_div="/" in ops, n_params=len(params),
        has_saturation=info["has_saturation"] or bool(ops & {"tanh", "arctan"}),
        div_zero_risk=bool(sets["unguarded_div_vars"]) or info["definite_zero_divisor"],
        is_pure_poly=degree is not None, max_poly_degree=degree,
    )
    return info, tree.body if info["valid"] else None


def analyze_expression(expr: str, n_vars: int) -> dict:
    """Expose structural features to the linter and reusable failure rules."""
    return _parse_expression(expr, n_vars)[0]


_DOMAIN_ERRORS = {
    "log": "unguarded_log_nonpositive", "sqrt": "unguarded_sqrt_negative",
    "/": "unguarded_div_zero", "exp": "unguarded_exp_overflow",
}


def compile_expression(expr: str, n_vars: int):
    """Compile to NumPy operations with no Python name resolution or code execution."""
    info, body = _parse_expression(expr, n_vars)
    if body is None:
        raise ValueError(info["syntax_error"] or "Unsupported name or index.")
    return _predictor(body, info["param_names"])


def _predictor(body: ast.expr, params: list[str]):
    def compile_node(node):
        if isinstance(node, ast.Constant):
            value = float(node.value)
            return lambda X, p, errors: value
        if isinstance(node, ast.Name):
            if node.id in params:
                index = params.index(node.id)
                return lambda X, p, errors: p[index]
            index = int(node.id[1:])
            return lambda X, p, errors: X[:, index]
        if isinstance(node, ast.Call):
            op = node.func.id
            fn = _FUNCTIONS[op]
            args = node.args
        elif isinstance(node, ast.UnaryOp):
            op, fn = _UNARY[type(node.op)]
            args = [node.operand]
        else:
            op, fn = _BINARY[type(node.op)]
            args = [node.left, node.right]
        children = [compile_node(arg) for arg in args]

        def compute(X, p, errors):
            values = [child(X, p, errors) for child in children]
            result = fn(*values)
            # NumPy can otherwise mask an invalid child, e.g. NaN ** 0 or 1 ** NaN.
            if op == "**":
                result = np.where(np.isfinite(values[0]) & np.isfinite(values[1]), result, np.nan)
            finite = np.isfinite(result)
            if not finite.all():
                if errors is not None:
                    culprit = _DOMAIN_ERRORS.get(op, "nonfinite_arithmetic")
                    if op == "**":
                        if np.any((values[0] < 0) & (values[1] != np.floor(values[1]))):
                            culprit = "fractional_power_negative"
                        elif np.any((values[0] == 0) & (values[1] < 0)):
                            culprit = "unguarded_div_zero"
                    errors.append(culprit)
                result = np.where(finite, result, np.nan)
            return result
        return compute

    evaluate = compile_node(body)

    def predict(X, params=(), errors=None):
        with np.errstate(all="ignore"):
            X = np.asarray(X, dtype=float)
            p = np.asarray(params, dtype=float)
            if not np.isfinite(X).all():
                X = np.where(np.isfinite(X), X, np.nan)
            if not np.isfinite(p).all():
                p = np.where(np.isfinite(p), p, np.nan)
            return np.broadcast_to(evaluate(X, p, errors), (len(X),))
    return predict


def _std(y):
    """Avoid overflow from squaring unscaled residuals at extreme magnitudes."""
    amplitude = float(np.max(np.abs(y))) or 1.0
    return amplitude * float(np.std(y / amplitude))


def _fit(predict, X, y, n_params, deadline):
    """Keep the best finite training iterate, including an interrupted restart."""
    if not n_params:
        return np.empty(0)
    scale = _std(y) or 1.0
    starts = [
        np.ones(n_params),
        np.random.default_rng(2026).normal(0, 0.2, n_params),
        (-1.0) ** np.arange(n_params),
        -(-1.0) ** np.arange(n_params),
        np.full(n_params, scale),
    ]
    best, lowest = starts[0], math.inf

    def objective(p):
        nonlocal best, lowest
        if perf_counter() >= deadline:
            raise TimeoutError
        loss = float(np.mean(np.square((predict(X, p) - y) / scale)))
        if not math.isfinite(loss):
            return 1e100
        if loss < lowest:
            best, lowest = p.copy(), loss
        return loss

    with np.errstate(all="ignore"):
        try:
            for start in starts:
                initial = objective(start)
                if initial == 1e100:
                    continue
                result = minimize(objective, start, method="L-BFGS-B",
                                  options={"maxiter": 200, "ftol": 1e-13, "gtol": 1e-8})
                if not result.success or (result.fun >= initial and initial > 1e-16):
                    minimize(objective, start, method="Nelder-Mead", options={"maxiter": 200})
        except TimeoutError:
            pass
    return best


def _nrmse(y, pred):
    if not len(y) or not np.isfinite(y).all() or not np.isfinite(pred).all():
        return None
    # Scale both sides before subtraction to keep opposite-signed extremes finite.
    scale = max(float(np.max(np.abs(pred))), float(np.max(np.abs(y))), 1e-12)
    rms = float(np.sqrt(np.mean(np.square(pred / scale - y / scale))))
    return min(float_info.max, rms / ((_std(y) + 1e-12) / scale))


def _edge_checks(predict, problem, params, base, errors):
    probe = predict(problem.X_probe, params, errors)
    y = problem.y_train
    amplitude = float(np.max(np.abs(y)))
    mean = amplitude * float(np.mean(y / (amplitude or 1.0)))
    limit = max(50 * amplitude, 100 * _std(y) + abs(mean))
    stable = base is not None
    if stable:
        for i, value in enumerate(params):
            value = float(value)
            delta = abs(value) * 0.01 if abs(value) > 1e-15 else 1e-6
            for direction in (-1, 1):
                perturbed = params.copy()
                perturbed[i] = value + direction * delta
                val = _nrmse(problem.y_val, predict(problem.X_val, perturbed))
                if val is None or val > max(5 * base, base + 0.25):
                    stable = False
                    break
            if not stable:
                break
    return {
        "probe_finite": bool(np.isfinite(probe).all()),
        "bounded_extrapolation": bool(np.max(np.abs(probe)) <= limit),
        "parameter_stability": stable,
    }


def _underfit(info, X, y, pred, train_nrmse):
    if info["redundant_const_product"]:
        return "parameter_degeneracy"
    signals = residual_signals(X, y, pred)
    if not info["has_cross_term"] and signals["has_interaction_signal"]:
        return "underfit_interaction_residual"
    if info["is_pure_poly"] and signals["has_saturation_signal"]:
        return "underfit_saturation_residual"
    if not info["has_trig"] and signals["has_periodic_signal"]:
        return "underfit_periodic_residual"
    if train_nrmse > 0.35 and info["is_pure_poly"] and info["max_poly_degree"] <= 1:
        return "underfit_linear_on_nonlinear"
    return "underfit_general"


def empty_details() -> dict:
    """Log a skipped or invalid proposal without inventing numerical scores."""
    return {
        "train_nrmse": None, "val_nrmse": None, "penalized_loss": None, "bic_loss": None,
        "n_params": None, "ast_nodes": None, "fitted_params": {}, "edge_checks": {},
        "test_id_nrmse": None, "test_ood_nrmse": None, "ood_recovered_005": False,
    }


def _complexity_penalty(n_params: int, ast_nodes: int) -> float:
    return 1 + 0.03 * n_params + 0.005 * ast_nodes


def fit_and_evaluate(expr: str, problem: Problem, wall_budget_s: float = 4.0) -> tuple[EvalFeedback, dict]:
    """Fit on training rows, certify on validation and probes, then score held-out rows."""
    start = perf_counter()
    info, body = _parse_expression(expr, problem.n_vars)
    details = empty_details()
    details.update(n_params=info["n_params"], ast_nodes=info["ast_nodes"])
    if body is None:
        oob = info["oob_vars"] or info["oob_params"]
        category = "oob_variable_or_param" if oob else "invalid_syntax_or_operator"
        signature = "caret_power" if info["has_caret"] else category
        return EvalFeedback(False, category, signature, signature, edge_shape_ok=False,
                            wall_eval_s=perf_counter() - start), details

    predict = _predictor(body, info["param_names"])
    X, y = problem.X_train, problem.y_train
    params = _fit(predict, X, y, info["n_params"], start + wall_budget_s)
    errors = []
    pred = predict(X, params, errors)
    train = _nrmse(y, pred)
    val = _nrmse(problem.y_val, predict(problem.X_val, params, errors))
    edge = _edge_checks(predict, problem, params, val, errors)
    loss = None
    if train is not None and val is not None:
        penalty = _complexity_penalty(info["n_params"], info["ast_nodes"])
        loss = min(float_info.max, max(1e-9, val * penalty))
    passed = loss is not None and val <= 0.35
    category = signature = ""
    if loss is None:
        category = "domain_nan_or_inf"
        signature = errors[0] if errors else "nonfinite_arithmetic"
    elif not edge["probe_finite"] and errors and errors[0] in {
        "unguarded_log_nonpositive", "unguarded_sqrt_negative", "unguarded_div_zero",
        "fractional_power_negative",
    }:
        category, signature = "domain_nan_or_inf", errors[0]
    elif not edge["bounded_extrapolation"]:
        category = "extrapolation_blowup"
    elif not edge["parameter_stability"]:
        category = "param_instability"
    elif not passed:
        category = _underfit(info, X, y, pred, train)

    signature = signature or category
    message = signature
    if category and loss is not None:
        message += f" train_nrmse={train:.4g} val_nrmse={val:.4g} penalized_loss={loss:.4g}"
    feedback = EvalFeedback(
        passed, category, message, signature, median_ms=loss, edge_shape_ok=all(edge.values()),
        wall_eval_s=perf_counter() - start,
    )
    # The feedback object is complete before either held-out split is accessed.
    details.update(
        train_nrmse=train, val_nrmse=val, penalized_loss=loss, bic_loss=loss,
        fitted_params=dict(zip(info["param_names"], params.tolist())), edge_checks=edge,
        test_id_nrmse=_nrmse(problem.y_test_id, predict(problem.X_test_id, params)),
        test_ood_nrmse=_nrmse(problem.y_test_ood, predict(problem.X_test_ood, params)),
    )
    ood = details["test_ood_nrmse"]
    details["ood_recovered_005"] = ood is not None and ood < 0.05
    return feedback, details


def _sparse_basis(X: np.ndarray, y: np.ndarray) -> tuple[tuple[str, ...], np.ndarray]:
    """Keep the intercept and up to eleven atoms ranked by training correlation."""
    variables = [f"x{i}" for i in range(X.shape[1])]
    atoms = []
    for x in variables:
        atoms.extend((x, f"{x}**2", f"{x}**3", f"sin({x})", f"cos({x})", f"tanh({x})",
                      f"log(abs({x})+1e-6)", f"1/(1+abs({x}))"))
    atoms.extend(f"{x}*{z}" for x, z in combinations(variables, 2))

    columns = []
    for atom in atoms:
        values = compile_expression(atom, len(variables))(X)
        if np.isfinite(values).all():
            columns.append((atom, values))
    columns.sort(key=lambda item: abs(_corr(item[1], y)), reverse=True)
    names, values = zip(("1", np.ones(len(y))), *columns[:11], strict=True)
    return names, np.column_stack(values)


def fit_classical_sparse_baseline(problem: Problem, wall_budget_s: float = 10.0) -> dict:
    """Select a sparse equation by training OLS, then certify only the winner."""
    y = problem.y_train
    atoms, basis = _sparse_basis(problem.X_train, y)
    # Count roundoff-level fits as exact so redundant terms cannot win on OLS noise.
    roundoff = 8 * float_info.epsilon * float(np.max(np.abs(y))) / (_std(y) + 1e-12)
    indices = range(len(atoms))
    best_expr, best_score = "c0", math.inf
    subsets_evaluated = 0
    previous = ()
    # Up to 12 + 66 + 220 exhaustive fits, then 9 + 8 + 7 forward extensions.
    for size in range(1, min(6, len(atoms)) + 1):
        if size <= 3:
            candidates = combinations(indices, size)
        else:
            candidates = [previous + (i,) for i in indices if i not in previous]
        round_winner, round_score = None, math.inf
        for subset in candidates:
            expr = " + ".join(f"c{k}" if atoms[i] == "1" else f"c{k}*({atoms[i]})"
                              for k, i in enumerate(subset))
            info = analyze_expression(expr, problem.n_vars)
            if not info["valid"]:
                continue
            design = basis[:, subset]
            subsets_evaluated += 1
            try:
                coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
            except np.linalg.LinAlgError:
                continue
            train = _nrmse(y, design @ coefficients)
            if train is None:
                continue
            if train <= roundoff:
                train = 0.0
            score = train * _complexity_penalty(size, info["ast_nodes"])
            if score < round_score:
                round_winner, round_score = subset, score
            if score < best_score:
                best_expr, best_score = expr, score
        if round_winner is None:
            break
        previous = round_winner

    feedback, details = fit_and_evaluate(best_expr, problem, wall_budget_s=wall_budget_s)
    return {
        "problem_id": problem.problem_id, "expr": best_expr, "subsets_evaluated": subsets_evaluated,
        "feedback": feedback, "details": details,
    }
