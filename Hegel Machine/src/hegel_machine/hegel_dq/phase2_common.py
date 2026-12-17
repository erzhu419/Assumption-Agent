"""Locked numerical and scoring contracts for the Phase 2 replay adapters.

No data discovery, release permissions or outcome-dependent tuning live here.
All fees passed to the scoring functions are in decision-loss units.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby, product

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_softmax, softmax
from threadpoolctl import threadpool_limits

STUDY_SEED = 20261218
MENU_SCALE = 24
DEFER = "defer"
_BOOTSTRAP_DRAWS = 10_000
_LOG = logging.getLogger(__name__)


def decide(p, *, forced=False):
    """A missing channel always defers, including at a forced decision."""
    if p is None or not math.isfinite(p):
        return DEFER
    if not 0 <= p <= 1:
        raise ValueError("Probability outside [0, 1]")
    if forced:
        return int(p >= 0.5)
    return 1 if p > 0.75 else 0 if p < 0.25 else DEFER


def loss(action, y):
    """Missing adjudications stay identifiable for paired bounds."""
    if y is None or not math.isfinite(y):
        return math.nan
    if action not in (0, 1, DEFER) or y not in (0, 1):
        raise ValueError("Expected binary label and binary or deferred action")
    ticks = 6 if action == DEFER else 24 * int(action != y)
    return Fraction(ticks, MENU_SCALE)


def hierarchical_weights(settings, families=None):
    """Exact equal mass per family, then per setting, then per scheduled row."""
    if families is None:
        families = [None] * len(settings)
    keys = [(_key(f), _key(s)) for f, s in zip(families, settings, strict=True)]
    counts = Counter(keys)
    sizes = Counter(f for f, _ in counts)
    weights = {k: Fraction(1, len(sizes) * sizes[k[0]] * n) for k, n in counts.items()}
    return [weights[k] for k in keys]


def _rate(mask, weights):
    if not len(mask):
        return None
    return sum((w for active, w in zip(mask, weights, strict=True) if active), Fraction())


def _probability_scores(p, y, weights):
    """Interpolate cumulative weighted errors within each confidence tie."""
    bins = np.minimum((10 * p).astype(int), 9)
    numeric_weights = np.asarray(weights, float)
    curve = []
    for b in np.unique(bins):
        mask = bins == b
        mass = _rate(mask, weights)
        curve.append(
            dict(
                bin=int(b),
                n=int(mask.sum()),
                mass=mass,
                p=float(np.average(p[mask], weights=numeric_weights[mask])),
                rate=_rate(mask & (y == 1), weights) / mass,
            )
        )
    wrong = (p >= 0.5) != y
    confidence = np.abs(p - 0.5)
    order = np.argsort(-confidence)
    risk = []
    if len(y):
        mass = errors = Fraction()
        # An entire confidence tie enters at the same rate, irrespective of
        # setting sizes, row order and labels.
        for _, group in groupby(order, key=confidence.__getitem__):
            members = list(group)
            width = sum(weights[i] for i in members)
            delta = sum((weights[i] for i in members if wrong[i]), Fraction())
            while len(risk) < 10 and (target := Fraction(len(risk) + 1, 10)) <= mass + width:
                expected = errors + delta * (target - mass) / width
                risk.append(dict(coverage=float(target), risk=expected / target))
            mass += width
            errors += delta
    return dict(
        brier=float(np.average((p - y) ** 2, weights=numeric_weights)) if len(y) else None,
        forced_error=_rate(wrong, weights),
        calibration_curve=curve,
        risk_coverage=risk,
    )


def score_predictions(probabilities, targets, *, actions=None, settings=None, families=None):
    """Summarize one arm. Explicit actions also support nonprobabilistic rules.

    Coverage and directional errors use the full scheduled denominator.
    Success, decision loss, Brier and sensitivity report adjudicable rows.
    Fees are accounted for separately at their actual acquisition scope.
    """
    y = np.asarray(targets, dtype=np.float64)
    if y.ndim != 1 or (probabilities is None and actions is None):
        raise ValueError("Expected a target vector and predictions")
    valid = np.isfinite(y)
    if not np.isin(y[valid], [0, 1]).all():
        raise ValueError("Nonbinary target")
    settings = [None] * len(y) if settings is None else settings
    families = [None] * len(y) if families is None else families
    if len(settings) != len(y) or len(families) != len(y):
        raise ValueError("Expected one setting and family per target")
    weights = hierarchical_weights(settings, families)
    observed = np.flatnonzero(valid)
    valid_weights = weights
    if len(observed) != len(y):
        valid_weights = hierarchical_weights(
            [settings[i] for i in observed], [families[i] for i in observed]
        )
    if probabilities is not None:
        p = np.asarray(probabilities, dtype=np.float64)
        if p.shape != y.shape:
            raise ValueError("Prediction/target length mismatch")
        p = np.where(np.isfinite(p), p, 0.5)
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Probability outside [0, 1]")
        if actions is None:
            actions = [decide(v) for v in p]
        scores = _probability_scores(p[valid], y[valid], valid_weights)
    else:
        scores = dict(brier=None, forced_error=None, calibration_curve=[], risk_coverage=[])
    a = np.asarray(actions, dtype=object)
    if a.shape != y.shape or any(v not in (0, 1, DEFER) for v in a):
        raise ValueError("Expected one valid action per target")
    covered = a != DEFER
    fp, fn = (a == 1) & (y == 0), (a == 0) & (y == 1)
    errors = fp | fn
    return dict(
        n=len(y),
        adjudicated=int(valid.sum()),
        missing=int((~valid).sum()),
        coverage=_rate(covered, weights),
        success=_rate((covered & ~errors)[valid], valid_weights),
        error=_rate(errors, weights),
        false_positive=_rate(fp, weights),
        false_negative=_rate(fn, weights),
        false_positives=int(fp.sum()),
        false_negatives=int(fn.sum()),
        loss=(
            _rate(errors[valid], valid_weights) + _rate(~covered[valid], valid_weights) / 4
            if len(observed)
            else None
        ),
        **scores,
    )


def _weights(weights, n):
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Expected finite nonnegative weights of positive total mass")
    return w / w.sum()


def worst_case_paired_bounds(
    diffs, missing_mask, worst_if_missing_pos, worst_if_missing_neg, *, weights=None
):
    """Sharp bounds on a paired mean, with the same label in both arms.

    The last two arguments supply the paired differences under the two
    possible target assignments. Each can be scalar, full or missing-only.
    Include the incurred fee in *both* assignments. Never bound the two arms
    separately, which would allow inconsistent targets on the same request.
    """
    d = np.asarray(diffs, dtype=object)
    missing = np.asarray(missing_mask, dtype=bool)
    if d.ndim != 1 or d.shape != missing.shape:
        raise ValueError("Expected a paired vector and explicit mask of missing targets")
    if not len(d):
        return dict(lower=None, upper=None, inconclusive=True, missing=0)
    weights = [1] * len(d) if weights is None else weights
    w = [_fraction(v) for v in weights]
    mass = sum(w)
    if len(w) != len(d) or min(w) < 0 or mass <= 0:
        raise ValueError("Expected nonnegative weights of positive total mass")

    def alternatives(values):
        v = np.asarray(values, dtype=object)
        v = v[missing] if v.shape == d.shape else np.broadcast_to(v, (int(missing.sum()),))
        return iter(map(_fraction, v))

    x, y = alternatives(worst_if_missing_pos), alternatives(worst_if_missing_neg)
    lo = hi = Fraction()
    for weight, value, unknown in zip(w, d, missing, strict=True):
        if unknown:
            a, b = next(x), next(y)
            lo += weight * min(a, b)
            hi += weight * max(a, b)
        else:
            observed = weight * _fraction(value)
            lo += observed
            hi += observed
    lo, hi = lo / mass, hi / mass
    return dict(
        lower=lo, upper=hi, missing=int(missing.sum()), inconclusive=lo != hi and lo <= 0 <= hi
    )


def _fraction(value):
    # Convert NumPy scalars first to avoid fixed-width integer arithmetic inside Fraction.
    if isinstance(value, np.generic):
        value = value.item()
    return value if isinstance(value, Fraction) else Fraction(str(value))


def _key(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(_key(v) for v in value)
    return value


def equal_setting_weights(settings):
    """Give every represented setting equal total mass, irrespective of repeats."""
    keys = [_key(s) for s in settings]
    counts = Counter(keys)
    return np.array([1 / (len(counts) * counts[s]) for s in keys], dtype=np.float64)


def _frozen(values):
    arr = np.asarray(values)
    arr.flags.writeable = False
    return arr


@dataclass(frozen=True)
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    keep: np.ndarray

    @classmethod
    def fit(cls, X, *, continuous=None):
        x = np.asarray(X, dtype=np.float64)
        if x.ndim != 2 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Standardization requires a nonempty finite fit matrix")
        # A repeated decimal can have a nonzero floating-point sample std.
        keep = np.any(x != x[0], axis=0)
        mean = x.mean(axis=0)
        scale = np.where(keep, x.std(axis=0), 1.0)
        scale[scale == 0] = 1.0
        if continuous is not None:
            mask = np.asarray(continuous, dtype=bool)
            if mask.shape != keep.shape:
                raise ValueError("Expected one continuous-feature flag per column")
            mean[~mask], scale[~mask] = 0.0, 1.0
        return cls(_frozen(mean), _frozen(scale), _frozen(keep))

    def transform(self, X):
        x = np.asarray(X, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.keep):
            raise ValueError("Feature dimensions differ from the fit design")
        return (x[:, self.keep] - self.mean[self.keep]) / self.scale[self.keep]


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Fraction):
        return str(value)
    raise TypeError(f"Unsupported commitment type {type(value)}")


def _canonical(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False, default=_json_default
    ).encode("utf-8")


def _hash(obj):
    return hashlib.sha256(_canonical(obj)).hexdigest()


@dataclass(frozen=True)
class RidgeModel:
    kind: str
    standardizer: Standardizer
    coef_: np.ndarray
    intercept_: float | np.ndarray
    classes_: np.ndarray | None
    report: dict
    digest: str

    def predict(self, X):
        """Return P(Y=1), a row of setting probabilities, or a continuous fit."""
        x = np.asarray(X, dtype=np.float64)
        design = self.standardizer.transform(x)
        missing = ~np.isfinite(x).all(axis=1)
        design[missing] = 0
        z = design @ self.coef_ + self.intercept_
        if self.kind == "multinomial":
            z[missing] = 0
            return softmax(z, axis=1)
        if self.kind == "binary":
            z[missing] = 0
            return expit(z)
        z[missing] = np.nan
        return z


def _fit(X, targets, weights, penalty, kind, continuous):
    scaler = Standardizer.fit(X, continuous=continuous)
    x = scaler.transform(X)
    n, d = x.shape
    y = np.asarray(targets)
    if y.shape != (n,) or not np.isfinite(penalty) or penalty < 0:
        raise ValueError("Invalid target dimensions or ridge penalty")
    w = _weights(weights, n)
    classes = None
    counts = []
    if kind == "multinomial":
        if any(
            label is None or (isinstance(label, (float, np.floating)) and not math.isfinite(label))
            for label in y
        ):
            raise ValueError("Missing setting in fit set")
        classes, labels, counts = np.unique(y, return_inverse=True, return_counts=True)
        if len(classes) == 1:
            # Keep the smoothed complement even for a single observed class.
            # With an arbitrary label, None denotes unobserved alternatives,
            # never a new apparatus setting. W requires actual crossed support.
            if classes[0] in (0, 1):
                classes = np.arange(2)
                labels = y.astype(int)
            else:
                classes = np.asarray([classes[0], None], dtype=object)
            counts = np.bincount(labels, minlength=2)
        response = np.eye(len(classes))[labels]
    else:
        y = np.asarray(y, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite fit target")
        if kind == "binary":
            if not np.isin(y, [0, 1]).all():
                raise ValueError("Nonbinary fit target")
            classes = np.arange(2)
            counts = np.bincount(y.astype(int), minlength=2)
        response = y[:, None]

    columns = response.shape[1]

    def objective(flat):
        theta = flat.reshape(d + 1, columns)
        beta = theta[1:]
        z = x @ beta + theta[0]
        if kind == "multinomial":
            logp = log_softmax(z, axis=1)
            losses = -(response * logp).sum(axis=1)
            residual = np.exp(logp) - response
        elif kind == "binary":
            losses = (np.logaddexp(0, z) - response * z).ravel()
            residual = expit(z) - response
        else:
            losses = ((z - response) ** 2).ravel()
            residual = 2 * (z - response)
        residual *= w[:, None]
        grad = np.vstack((residual.sum(axis=0), x.T @ residual + penalty * beta))
        return float(w @ losses + 0.5 * penalty * np.sum(beta**2)), grad.ravel()

    single = kind != "linear" and np.count_nonzero(counts) == 1
    fallback = "single_class" if single else None
    iterations = 0
    solver_message = None
    if not single:
        with threadpool_limits(limits=1, user_api="blas"):
            result = minimize(
                objective,
                np.zeros((d + 1) * columns, dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                options=dict(gtol=1e-7, maxiter=2000, ftol=0.0),
            )
        iterations = int(getattr(result, "nit", 0))
        solver_message = str(getattr(result, "message", ""))
        if not result.success or not np.isfinite(result.x).all():
            fallback = "nonconvergence"
            _LOG.warning(
                "%s fit did not converge, using constant fallback (%s)", kind, solver_message
            )
        else:
            theta = result.x.reshape(d + 1, columns)
    if fallback:
        theta = np.zeros((d + 1, columns))
        if kind == "binary":
            theta[0] = math.log((counts[1] + 1) / (counts[0] + 1))
        elif kind == "multinomial":
            theta[0] = np.log((counts + 1) / (n + columns))
        else:
            theta[0] = w @ y

    if kind == "multinomial":
        intercept, beta = _frozen(theta[0]), _frozen(theta[1:])
    else:
        intercept, beta = float(theta[0, 0]), _frozen(theta[1:, 0])
    if classes is not None:
        classes = _frozen(classes)
    report = dict(
        n=n,
        class_counts=list(map(int, counts)),
        features=d,
        solver_message=solver_message,
        penalty=float(penalty),
        dropped=int((~scaler.keep).sum()),
        iterations=iterations,
        converged=fallback is None,
        fallback=fallback,
    )
    digest = _hash([kind, scaler.mean, scaler.scale, scaler.keep, beta, intercept, classes])
    return RidgeModel(kind, scaler, beta, intercept, classes, report, digest)


def fit_ridge_logistic(X, y, weights=None, penalty=1e-3, *, continuous=None):
    return _fit(X, y, weights, penalty, "binary", continuous)


def fit_multinomial_logistic(X, classes, weights=None, penalty=1e-3, *, continuous=None):
    return _fit(X, classes, weights, penalty, "multinomial", continuous)


def fit_ridge_linear(X, y, weights=None, penalty=1e-3, *, continuous=None):
    """Mean squared residual plus penalty / 2 times squared slope norm."""
    return _fit(X, y, weights, penalty, "linear", continuous)


class CommitmentLedger:
    """Append-only canonical SHA-256 chain. Retain the head separately at custody.

    The serialized snapshots own their bytes. Neither a later change to the
    policy's inputs nor a modification to exported entries changes the chain.
    """

    _GENESIS = "0" * 64
    _FIELDS = frozenset(
        (
            "index",
            "previous",
            "action",
            "p",
            "explanation_dist",
            "predicted_future_benefit",
            "diagnostic_request",
            "scope",
            "expiry",
            "decision_fn_id",
        )
    )

    def __init__(self):
        self.__records = []
        self.__head = self._GENESIS

    def __len__(self):
        return len(self.__records)

    @property
    def head(self):
        return self.__head

    @property
    def entries(self):
        return tuple(json.loads(record) for record in self.__records)

    def append(
        self,
        action,
        p,
        explanation_dist,
        predicted_future_benefit,
        diagnostic_request,
        scope,
        expiry,
        decision_fn_id,
    ):
        record = dict(
            index=len(self.__records),
            previous=self.head,
            action=action,
            p=p,
            explanation_dist=explanation_dist,
            predicted_future_benefit=predicted_future_benefit,
            diagnostic_request=diagnostic_request,
            scope=scope,
            expiry=expiry,
            decision_fn_id=decision_fn_id,
        )
        record["hash"] = _hash(record)
        self.__records.append(_canonical(record))
        self.__head = record["hash"]
        return self.head

    @classmethod
    def verify_entries(cls, entries, head):
        previous = cls._GENESIS
        try:
            for index, record in enumerate(entries):
                body = dict(record)
                claimed = body.pop("hash")
                if (
                    body.keys() != cls._FIELDS
                    or body["previous"] != previous
                    or body["index"] != index
                    or _hash(body) != claimed
                ):
                    return False
                previous = claimed
        except (KeyError, TypeError, ValueError):
            return False
        return previous == head

    def verify(self):
        return self.verify_entries(self.entries, self.head)


def _amount(x):
    value = x if isinstance(x, Fraction) else Fraction(str(x))
    if value < 0:
        raise ValueError("Negative loss or tariff")
    return value


def _cost(route):
    if isinstance(route, (tuple, list)):
        fee, risk = route
        return _amount(fee) + _amount(risk)
    return _amount(route)


def enumerate_two_routes(skip, via, price):
    """Independent exhaustive verifier. Ties prefer skip, then local service.

    For W supply two scalar four-request losses. For L supply vectors of
    per-dwell costs, optionally as (acquisition, risk). The grounded route
    may keep any subset of the original local alternatives.
    """
    price = _amount(price)
    if np.isscalar(skip) and np.isscalar(via):
        a, b = _amount(skip), _amount(via)
        total, buy = min((a, False), (price + b, True))
        return dict(buy=buy, use_via=(buy,), objective=float(total))
    local, grounded = tuple(map(_cost, skip)), tuple(map(_cost, via))
    if not local or len(local) != len(grounded):
        raise ValueError("Expected equally sized nonempty branches")
    # Exact integer arithmetic in the inner loop avoids rounding tariff ties.
    unit = math.lcm(*(v.denominator for v in (*local, *grounded, price)))
    costs = [(int(a * unit), int(b * unit)) for a, b in zip(local, grounded)]
    best = (sum(a for a, _ in costs), False, (False,) * len(costs))
    setup = int(price * unit)
    for mask in product((False, True), repeat=len(costs)):
        paid = setup + sum(cost[choice] for cost, choice in zip(costs, mask))
        best = min(best, (paid, True, mask))
    total, buy, path = best
    return dict(buy=buy, use_via=path, objective=total / unit)


def stratified_paired_cluster_bootstrap(diffs, sessions, families, settings, *, independent=False):
    """Bootstrap paired block contrasts with a single draw per physical session.

    Rows are blocks, columns are paired contrasts. A session's complete set
    of families defines its sampling stratum. Thus a multi-family session has
    the same multiplicity in every arm, setting and family. Recompute means
    over blocks within setting, then settings within family, then families.
    A missing setting for *any* contrast invalidates the entire draw.
    """
    values = np.asarray(diffs, dtype=object)
    scalar = values.ndim == 1
    if scalar:
        values = values[:, None]
    if values.ndim != 2 or not values.shape[1]:
        raise ValueError("Expected a vector or a matrix of paired contrasts")
    cluster_ids, cells, membership = {}, {}, {}
    row_ids, cell_ids = [], []
    for s, f, t in zip(sessions, families, settings, strict=True):
        s, f, t = _key(s), _key(f), _key(t)
        if any(k is None or isinstance(k, float) and not math.isfinite(k) for k in (s, f, t)):
            raise ValueError("Incomplete session provenance")
        row_ids.append(cluster_ids.setdefault(s, len(cluster_ids)))
        cell_ids.append(cells.setdefault((f, t), len(cells)))
        membership.setdefault(s, {})[f] = None
    if len(row_ids) != len(values):
        raise ValueError("Expected session, family and setting per block")

    strata = {}
    by_family = Counter()
    for s, group in membership.items():
        by_family.update(group.keys())
        strata.setdefault(frozenset(group), []).append(cluster_ids[s])
    n = len(cluster_ids)
    report = dict(
        status="withheld",
        clusters=n,
        family_clusters=dict(by_family),
        draws=0,
        failures=0,
        lower=None,
        upper=None,
        seed=STUDY_SEED,
    )
    if not independent:
        return dict(report, reason="independence_not_established")
    if n < 20 or min(by_family.values()) < 5:
        return dict(report, reason="insufficient_clusters")

    # Aggregate once within session x setting. Missing adjudication for one
    # contrast cannot be used to silently change another contrast's weights.
    valid = np.isfinite(values.astype(float))
    exact = [_fraction(v) if ok else Fraction() for v, ok in zip(values.flat, valid.flat)]
    unit = math.lcm(*(v.denominator for v in exact))
    ticks = [int(v * unit) for v in exact]
    # Integer matrix products are exact within this bound. Keep Python integers
    # for larger inputs rather than overflowing a fixed-width accumulator.
    bound = n * len(values) * max(map(abs, ticks))
    dtype = np.int64 if bound <= np.iinfo(np.int64).max else object
    shape = (n, len(cells), values.shape[1])
    sums, counts = np.zeros(shape, dtype=dtype), np.zeros(shape, dtype=np.int64)
    np.add.at(sums, (row_ids, cell_ids), np.array(ticks, dtype=dtype).reshape(values.shape))
    np.add.at(counts, (row_ids, cell_ids), valid)
    sizes = Counter(f for f, _ in cells)
    factors = [unit * len(sizes) * sizes[f] for f, _ in cells]
    rng = np.random.default_rng(STUDY_SEED)
    draws = [[] for _ in range(values.shape[1])]
    for start in range(0, _BOOTSTRAP_DRAWS, 250):
        size = min(250, _BOOTSTRAP_DRAWS - start)
        multiplicity = np.empty((size, n), dtype=np.int64)
        for ids in strata.values():
            m = len(ids)
            multiplicity[:, ids] = rng.multinomial(m, np.full(m, 1 / m), size)
        numerator = multiplicity @ sums.reshape(n, -1)
        denominator = multiplicity @ counts.reshape(n, -1)
        good = np.all(denominator > 0, axis=1)
        for totals, sizes_drawn in zip(numerator[good], denominator[good], strict=True):
            for j, column in enumerate(draws):
                column.append(
                    sum(
                        Fraction(int(totals[i]), int(sizes_drawn[i]) * factor)
                        for i, factor in zip(
                            range(j, len(totals), len(draws)), factors, strict=True
                        )
                    )
                )
    complete = len(draws[0])
    failures = _BOOTSTRAP_DRAWS - complete
    report.update(draws=_BOOTSTRAP_DRAWS, failures=failures, complete=complete)
    if failures > _BOOTSTRAP_DRAWS / 100:
        return dict(report, reason="missing_strata")

    # Linear percentiles, including interpolation, stay rational through every gate.
    def percentile(column, percent):
        index, remainder = divmod((complete - 1) * percent, 100)
        left = column[index]
        return left + (column[index + 1] - left) * Fraction(remainder, 100) if remainder else left

    for column in draws:
        column.sort()
    report["status"] = "ok"
    for name, percent in (("lower", 5), ("upper", 95)):
        bounds = [percentile(column, percent) for column in draws]
        report[name + "_exact"] = bounds[0] if scalar else bounds
        report[name] = float(bounds[0]) if scalar else list(map(float, bounds))
    return report
