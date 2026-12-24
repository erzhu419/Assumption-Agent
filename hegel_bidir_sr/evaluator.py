"""Restricted expression interpreter, train-only fitting and executable diagnostics."""

import ast
import re
from functools import lru_cache
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from .prior_alignment import profile_train_data


CLIFFS = (
    "CLIFF_1_BOUNDARY_EXPLOSION",
    "CLIFF_2_DOMAIN_SIGN_VIOLATION",
    "CLIFF_3_SATURATION_MISS",
    "CLIFF_4_OSCILLATION_PARITY_MISS",
    "CLIFF_5_REGIME_COLLAPSE",
    "CLIFF_6_PARAM_FRAGILITY",
)
PENALTY = 1e300
MAX_AST_NODES = 150
_FUNCTIONS = {key: getattr(np, key) for key in (
    "sin", "cos", "tan", "exp", "log", "sqrt", "abs", "tanh", "sinh", "cosh", "arctan"
)}
_BINARY = {
    ast.Add: ("+", np.add), ast.Sub: ("-", np.subtract),
    ast.Mult: ("*", np.multiply), ast.Div: ("/", np.divide), ast.Pow: ("**", np.power),
}


def _literal(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _literal(node.operand)
        if value is not None:
            return -value if isinstance(node.op, ast.USub) else value
    return None


def _peak_term(node):
    """Return (explicit sign, contains a variable square) for a scale or scaled square.

    Free coefficients have positive nominal sign before fitting. A minus inside
    the base of a square does not make the square negative.
    """
    if isinstance(node, ast.Name):
        return int(node.id.startswith("c")), False
    if isinstance(node, ast.Constant):
        return int(node.value > 0), False
    if isinstance(node, ast.UnaryOp):
        sign, square = _peak_term(node.operand)
        return (-sign if isinstance(node.op, ast.USub) else sign), square
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow) and _literal(node.right) == 2:
            return 1, any(isinstance(t, ast.Name) and t.id.startswith("x")
                          for t in ast.walk(node.left))
        if isinstance(node.op, (ast.Mult, ast.Div)):
            left, left_square = _peak_term(node.left)
            right, right_square = _peak_term(node.right)
            if not right_square or (isinstance(node.op, ast.Mult) and not left_square):
                return left * right, left_square or right_square
    return 0, False


def _guard(value):
    # Propagate invalid intermediates even through expressions such as 1 / exp(x).
    return np.where(np.isfinite(value), value, np.nan)


def _power(base, exponent):
    # NumPy otherwise treats NaN ** 0 and 1 ** NaN as valid results.
    value = np.power(base, exponent)
    return np.where(np.isfinite(base) & np.isfinite(exponent) & np.isfinite(value),
                    value, np.nan)


class _Expression:
    """Compile the whitelist to a tree of NumPy operations on float data."""

    def __init__(self, source, n_vars):
        if (not isinstance(source, str) or len(source) > 2048
                or not re.fullmatch(r"[A-Za-z0-9.+*/() -]+", source)
                or re.search(r"\b0[xXbBoO]", source)):
            raise ValueError("Invalid expression text")
        try:
            tree = ast.parse(source.strip(), mode="eval")
        except (SyntaxError, RecursionError, ValueError) as exc:
            raise ValueError("Invalid expression syntax") from exc
        names = set()
        self._polynomial_only = True
        for i, node in enumerate(ast.walk(tree)):
            if i >= MAX_AST_NODES:
                raise ValueError(f"Expression exceeds {MAX_AST_NODES} AST nodes")
            if isinstance(node, ast.Name) and re.fullmatch("c[0-7]", node.id):
                names.add(node.id)
            if isinstance(node, (ast.Call, ast.Div)):
                self._polynomial_only = False
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if not (isinstance(node.right, ast.Constant)
                        and type(node.right.value) is int and node.right.value > 0):
                    self._polynomial_only = False
        self.n_vars = n_vars
        self.param_names = tuple(sorted(names))
        self.n_params = len(names)
        self.frequencies = {}
        self._ops = set()
        self.signature = sig = dict.fromkeys((
            "has_cross_term", "has_reciprocal", "has_even_power",
            "has_odd_power", "has_fractional_power", "has_localized_peak",
        ), False)
        sig["max_poly_degree"] = 0
        self.forward, variables, _ = self._visit(tree.body)
        sig.update({f"has_{name}": name in self._ops for name in _FUNCTIONS})
        sig.update(ops_used=sorted(self._ops), has_div="/" in self._ops,
                   has_trig=bool(self._ops & {"sin", "cos", "tan"}), has_power="**" in self._ops)
        families = (
            ("sigmoidal", sig["has_tanh"] or sig["has_arctan"]),
            ("trig_coupled", sig["has_trig"]),
            ("exp_form", sig["has_exp"] or sig["has_sinh"] or sig["has_cosh"]),
            ("log_form", sig["has_log"]),
            ("rational", sig["has_div"] or sig["has_reciprocal"]),
            ("power_law", sig["has_fractional_power"] or sig["has_sqrt"]),
            ("poly_high_deg", sig["max_poly_degree"] >= 3),
            ("multiplicative_cross", sig["has_cross_term"]),
            ("additive_only", len(variables) > 1),
            ("poly_low_deg", True),
        )
        sig["family_tag"] = next(tag for tag, match in families if match)

    def _visit(self, node):
        """Return an operation, its variable dependencies and polynomial degree."""
        sig = self.signature
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = np.float64(node.value)
            if np.isfinite(value):
                return (lambda x, c: value), set(), 0
        if isinstance(node, ast.Name):
            if node.id in self.param_names:
                i = self.param_names.index(node.id)
                return (lambda x, c: c[i]), set(), 0
            if re.fullmatch(r"x(0|[1-9][0-9]*)", node.id):
                i = int(node.id[1:])
                if self.n_vars is None or i < self.n_vars:
                    sig["max_poly_degree"] = max(sig["max_poly_degree"], 1)
                    return (lambda x, c: x[i]), {i}, 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            child, deps, degree = self._visit(node.operand)
            if isinstance(node.op, ast.USub):
                self._ops.add("-")
                return (lambda x, c: -child(x, c)), deps, degree
            self._ops.add("+")
            return child, deps, degree
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and len(node.args) == 1 and not node.keywords):
            name = node.func.id
            self._ops.add(name)
            fn = _FUNCTIONS[name]
            child, deps, _ = self._visit(node.args[0])
            if name == "exp":
                sig["has_localized_peak"] |= _peak_term(node.args[0]) == (-1, True)
            if name in {"sin", "cos"}:
                # Recognize an explicit frequency multiplying a single coordinate.
                for term in ast.walk(node.args[0]):
                    if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult):
                        a, b = term.left, term.right
                        if isinstance(a, ast.Name) and isinstance(b, ast.Name):
                            c, x = sorted((a.id, b.id))
                            if c in self.param_names and x.startswith("x"):
                                self.frequencies[self.param_names.index(c)] = int(x[1:])
            if name in {"exp", "log", "sinh", "cosh"}:
                return (lambda x, c: _guard(fn(child(x, c)))), deps, 0
            return (lambda x, c: fn(child(x, c))), deps, 0
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            op, fn = _BINARY[type(node.op)]
            self._ops.add(op)
            left, a, da = self._visit(node.left)
            right, b, db = self._visit(node.right)
            degree = max(da, db)
            if op in {"*", "/", "**"} and a and b and len(a | b) > 1:
                sig["has_cross_term"] = True
            if op == "*":
                degree = da + db
            elif op == "/":
                sig["has_reciprocal"] |= not a and bool(b)
                denominator = node.right
                if not a and isinstance(denominator, ast.BinOp) and isinstance(denominator.op, ast.Add):
                    terms = {_peak_term(denominator.left), _peak_term(denominator.right)}
                    sig["has_localized_peak"] |= terms == {(1, False), (1, True)}
            elif op == "**" and a:
                power = _literal(node.right)
                if power is None or not power.is_integer():
                    sig["has_fractional_power"] = True
                elif power < 0:
                    sig["has_reciprocal"] = True
                else:
                    degree = da * int(power)
                    if power > 1:
                        sig["has_odd_power" if power % 2 else "has_even_power"] = True
            sig["max_poly_degree"] = max(sig["max_poly_degree"], degree)
            # Addition, subtraction, multiplication and positive integer powers
            # preserve nonfinite inputs. Check their result once in the loss.
            if self._polynomial_only:
                return (lambda x, c: fn(left(x, c), right(x, c))), a | b, degree
            if op == "**":
                return (lambda x, c: _power(left(x, c), right(x, c))), a | b, degree
            return (lambda x, c: _guard(fn(left(x, c), right(x, c)))), a | b, degree
        raise ValueError("Unsupported syntax, literal, variable or function")

    def __call__(self, X, theta=()):
        X = np.asarray(X, dtype=float)
        theta = np.asarray(theta, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_vars or theta.shape != (self.n_params,):
            raise ValueError("Input or parameter dimensions do not match the expression")
        with np.errstate(all="ignore"):
            return np.broadcast_to(self.forward(X.T, theta), len(X))


@lru_cache(maxsize=512)
def compile_expression(expr_str, n_vars):
    """Return a safe callable accepting X and compact, sorted free parameters."""
    try:
        return _Expression(expr_str, n_vars)
    except OverflowError as exc:
        raise ValueError("Numeric literal out of range") from exc


def extract_structural_signature(expr_str):
    sig = compile_expression(expr_str, None).signature
    return {**sig, "ops_used": list(sig["ops_used"])}


def nmse(y, prediction):
    """Use a finite sentinel only if the exact normalized loss is nonfinite."""
    with np.errstate(all="ignore"):
        value = np.mean(np.square(np.subtract(y, prediction))) / (np.var(y) + 1e-12)
        return float(value) if np.isfinite(value) else PENALTY


def _fit(model, X, y, turn_idx, cand_idx, start, n_restarts):
    """Batch finite-difference probes in one expression traversal per optimizer step."""
    n = model.n_params
    x = np.ascontiguousarray(X.T)
    scale = max(1.0, float(np.abs(X).max()))
    denominator = y.size * (np.var(y) + 1e-12)
    offsets = np.vstack((np.zeros(n), np.eye(n))).T[:, :, None]

    # A unit change in a cubic coefficient can outweigh the intercept by
    # many orders of magnitude. Balance polynomial coordinates in output units.
    units = np.ones(n)
    if model.signature["family_tag"] in {
        "poly_high_deg", "poly_low_deg", "multiplicative_cross", "additive_only"
    }:
        with np.errstate(all="ignore"):
            values = model.forward(x, 1.0 + offsets)
            changes = np.linalg.norm(values[1:] - values[0], axis=1)
            if (np.isfinite(changes).all() and changes.min() > 0
                    and changes.max() > 100 * changes.min()):
                units = np.clip(np.sqrt(denominator) / changes, 1e-12, 1e12)

    def objective(coordinates):
        theta = coordinates * units
        step = 1e-7 * np.maximum(1.0 / scale, np.abs(theta))
        batch = theta[:, None, None] + offsets * step[:, None, None]
        residual = model.forward(x, batch) - y
        loss = residual[0] @ residual[0] / denominator
        gradient = (residual[1:] - residual[0]) @ residual[0] * (2 / denominator) / step
        gradient *= units
        if not np.isfinite(loss) or not np.isfinite(gradient).all():
            return PENALTY, np.zeros(n)
        return loss, gradient

    params = []
    with np.errstate(all="ignore"):
        for restart in range(start, start + n_restarts):
            if restart == 0:
                initial = np.ones(n)
            elif restart == 1:
                initial = np.full(n, min(0.05, 1.0 / scale))
            else:
                rng = np.random.default_rng([2026, turn_idx, cand_idx, restart])
                initial = np.exp(rng.uniform(-np.log(scale) - 1, 1, n)) * rng.normal(size=n)
                for i, j in model.frequencies.items():
                    order = np.argsort(x[j], kind="stable")
                    axis = x[j, order]
                    if len(axis) >= 4 and axis[-1] > axis[0]:
                        values = np.interp(np.linspace(axis[0], axis[-1], len(y)), axis, y[order])
                        peak = 1 + np.argmax(np.abs(np.fft.rfft(values - values.mean()))[1:])
                        initial[i] = 2 * np.pi * peak / np.ptp(axis) * rng.normal(1, 0.03)
            result = minimize(objective, initial / units, jac=True, method="L-BFGS-B",
                              options={"maxiter": 60, "maxcor": 5, "ftol": 1e-12, "gtol": 1e-8})
            fitted = result.x * units
            params.append((fitted if np.isfinite(fitted).all() else initial).tolist())
    return params


def _slope(x, y):
    dx = x - x.mean()
    return float(dx @ (y - y.mean()) / (dx @ dx + 1e-20))


def _structured_residual(x_sorted, r_sorted):
    """Require repeated sign changes and a distinct peak above the first harmonic."""
    if r_sorted.size < 5:
        return False
    r = r_sorted - r_sorted.mean()
    # Average tied coordinates so interpolation is independent of their row order.
    if np.any(x_sorted[1:] == x_sorted[:-1]):
        x_sorted, starts, counts = np.unique(x_sorted, return_index=True, return_counts=True)
        if x_sorted.size < 5:
            return False
        r = np.add.reduceat(r, starts) / counts
    grid = np.linspace(x_sorted[0], x_sorted[-1], x_sorted.size)
    r_grid = np.interp(grid, x_sorted, r)
    signs = np.signbit(r_grid[np.abs(r_grid) >= 1e-10 * r_grid.std()])
    if np.count_nonzero(np.diff(signs)) < 4:
        return False
    amp = np.abs(np.fft.rfft(r_grid))[2:]
    return bool(amp.max() / (amp.mean() + 1e-12) > 4.0)


@np.errstate(all="ignore")
def detect_cliffs(X_train, y_train, X_val, y_val, X_probe, pred_train, pred_val,
                  pred_probe, theta=(), *, profile=None, unstable=False, pred_mirror=None):
    """Diagnose one fitted candidate using only the search splits and unlabeled probes."""
    if profile is None:
        profile = profile_train_data(X_train, y_train)
    train_error, val_error = nmse(y_train, pred_train), nmse(y_val, pred_val)
    hits = {}
    peak = np.abs(y_train).max()
    std = np.std(y_train)
    limit = max(6.0 * peak, 15.0 * std + abs(np.median(y_train)))
    finite_probe = np.isfinite(pred_probe).all()
    if not finite_probe or np.abs(pred_probe).max() > limit:
        hits[CLIFFS[0]] = "Nonfinite or blowup on extrapolated box (avoid poles/unbounded growth)"

    finite = np.isfinite(pred_train).all() and np.isfinite(pred_val).all()
    margin = 1e-12 * max(1, peak)
    if not finite:
        hits[CLIFFS[1]] = "Invalid training or validation domain"
    elif ((y_train.min() > margin and any((p < -0.1 * std).any() for p in (pred_val, pred_probe)))
          or (y_train.max() < -margin and any((p > 0.1 * std).any() for p in (pred_val, pred_probe)))):
        hits[CLIFFS[1]] = "Strong reversal of the observed sign"

    j = profile["dominant_var"]
    if finite_probe and profile["outer_saturation_ratio"] < 0.35:
        x = X_probe[:, j]
        outer = np.array_split(np.argsort(x), 4)[0 if profile["outer_edge"] == "low" else -1]
        if len(outer) >= 2 and abs(_slope(x[outer], pred_probe[outer])) > (
            0.7 * abs(profile["inner_slope"]) + 1e-8
        ):
            hits[CLIFFS[2]] = f"Steep {profile['outer_edge']} edge along x{j} despite flattening"

    if finite and val_error > 1e-3:
        residual = y_val - pred_val
        order = np.argsort(X_val[:, j])
        if _structured_residual(X_val[order, j], residual[order]):
            hits[CLIFFS[3]] = f"Periodic residuals along x{j}"
        if len(residual) >= 4:
            order = np.argsort(np.linalg.norm(X_val, axis=1), kind="stable")
            losses = [np.mean(r * r) for r in np.array_split(residual[order], 4)]
            if max(losses[0], losses[-1]) > 4.5 * np.median(losses):
                hits[CLIFFS[4]] = "low_mag" if losses[0] > losses[-1] else "high_mag"

    if pred_mirror is not None and finite_probe:
        odd, even = profile["odd_parity_score"], profile["even_parity_score"]
        if max(odd, even) > 0.85:
            sign = -1 if odd > even else 1
            delta = np.linalg.norm(pred_probe - sign * pred_mirror)
            if not np.isfinite(delta) or delta > 0.35 * np.linalg.norm(pred_probe) + 1e-10:
                hits[CLIFFS[3]] = "Odd parity violated" if sign < 0 else "Even parity violated"

    if np.max(np.abs(theta), initial=0.0) > 1e4:
        hits[CLIFFS[5]] = "Excessive coefficient magnitude"
    elif val_error > max(2.5 * train_error, train_error + 0.05):
        hits[CLIFFS[5]] = "Excessive validation gap"
    elif unstable and val_error > 0.1:
        hits[CLIFFS[5]] = "Unstable coefficients across starts and poor validation fit"
    return hits


def evaluate_candidate(expr_str, X_train, y_train, X_val, y_val, X_probe, *,
                       turn_idx=0, cand_idx=0, n_restarts=3, previous=None, profile=None):
    """Run additional starts and select parameters strictly by training NMSE."""
    begun = perf_counter()
    model = compile_expression(expr_str, X_train.shape[1])
    previous = previous or {}
    if previous.get("expr", expr_str) != expr_str:
        raise ValueError("Cannot continue a different expression")
    start = previous.get("bfgs_restarts_used", 0)
    if not 1 <= n_restarts <= 9 - start:
        raise ValueError("Invalid restart allocation")
    trials = list(previous.get("restart_thetas", []))
    if model.n_params:
        trials.extend(_fit(model, X_train, y_train, turn_idx, cand_idx, start, n_restarts))
    theta = min(trials or [[]], key=lambda t: nmse(y_train, model(X_train, t)))
    pred_train, pred_val, pred_probe = (model(X, theta) for X in (X_train, X_val, X_probe))
    if profile is None:
        profile = profile_train_data(X_train, y_train)
    mirror = None
    if max(profile["odd_parity_score"], profile["even_parity_score"]) > 0.85:
        symmetric = X_probe.copy()
        symmetric[:, profile["dominant_var"]] *= -1
        mirror = model(symmetric, theta)
    with np.errstate(all="ignore"):
        unstable = len(trials) > 1 and np.any(np.ptp(trials, axis=0) > 3 * (1 + np.abs(theta)))
    hits = detect_cliffs(X_train, y_train, X_val, y_val, X_probe, pred_train, pred_val,
                         pred_probe, theta, profile=profile, unstable=unstable, pred_mirror=mirror)
    return {
        "expr": expr_str, "theta": theta, "restart_thetas": trials,
        "train_nmse": nmse(y_train, pred_train), "val_nmse": nmse(y_val, pred_val),
        "cliffs": [c for c in CLIFFS if c in hits], "diagnoses": hits,
        "bfgs_restarts_used": len(trials),
        "eval_ms": previous.get("eval_ms", 0.0) + 1000 * (perf_counter() - begun),
    }


def holdout_metrics(result, X_test_id, y_test_id, X_test_ood, y_test_ood):
    """Score a frozen candidate for logging only."""
    model = compile_expression(result["expr"], X_test_id.shape[1])
    return {
        "test_id_nmse": nmse(y_test_id, model(X_test_id, result["theta"])),
        "test_ood_nmse": nmse(y_test_ood, model(X_test_ood, result["theta"])),
    }
