"""Deterministic public-evidence diagnostics, experimental value and support checks."""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from heapq import nlargest
from inspect import signature
from itertools import combinations
import math
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import LinearConstraint, brentq, minimize
from scipy.spatial.distance import pdist
from scipy.special import log_ndtr, logsumexp, ndtr

from .m13_contracts import IndependentTrialLedger


def _array(data, ndim):
    x = np.asarray(data, dtype=float)
    if x.ndim != ndim or not x.size or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite nonempty {ndim}-dimensional array")
    return x


def _nonnegative(*numbers):
    if any(not math.isfinite(x) or x < 0 for x in numbers):
        raise ValueError("Expected finite nonnegative quantities")


def within_explore_budget(spent: float, amount: float, budget: float) -> bool:
    """Compare published decimal tariffs without binary addition at the cutoff."""
    _nonnegative(spent, amount, budget)
    return amount > 0 and Decimal(str(spent)) + Decimal(str(amount)) <= Decimal(str(budget))


def _rows(x, y):
    x, y = _array(x, 2), _array(y, 1)
    if len(y) != len(x):
        raise ValueError("Observation counts disagree")
    return x, y


def _trajectories(n, ids):
    if ids is None:
        return [list(range(n))]
    if len(ids) != n:
        raise ValueError("Missing trajectory IDs")
    groups = {}
    for i, key in enumerate(ids):
        groups.setdefault(key, []).append(i)
    return list(groups.values())


@dataclass(frozen=True)
class PassiveScreen:
    passive_sufficient: bool
    challenger: str
    rmse: dict[str, float]
    explained_excess: float
    residuals: tuple[float, ...]


def screen_passive_misspecification(
    x, y, *, tolerance: float, trajectory_ids=None, noise_variance: float = 0,
    baseline_predictions=None, folds: int = 5,
) -> PassiveScreen:
    """Cross-fit whole trajectories, or contiguous blocks of one ordered trajectory.

    Input is acquisition ordered. Lags use only earlier public covariates within
    the same trajectory. Centering, scaling and spline knots use training rows.
    The reference is OOF linear regression unless prior predictions are supplied.
    """
    _nonnegative(tolerance, noise_variance)
    x, y = _rows(x, y)
    n, p = x.shape
    if folds < 2 or n < 2:
        raise ValueError("Cross-fitting requires at least two rows and folds")
    groups = _trajectories(n, trajectory_ids)
    lag = np.zeros_like(x)
    has_lag = np.zeros(n)
    for group in groups:
        lag[group[1:]] = x[group[:-1]]
        has_lag[group[1:]] = 1
    blocks = groups if len(groups) > 1 else [[i] for i in range(n)]
    predictions = {}
    for chunk in np.array_split(np.arange(len(blocks)), min(folds, len(blocks))):
        test = np.concatenate([blocks[i] for i in chunk])
        train = np.ones(n, dtype=bool)
        train[test] = False
        scale = x[train].std(axis=0)
        z = (x - x[train].mean(axis=0)) / np.where(scale > 0, scale, 1)
        linear = np.column_stack((np.ones(n), z))
        knots = np.quantile(z[train], [0.25, 0.5, 0.75], axis=0)
        designs = {
            "linear": linear,
            "quadratic": np.column_stack((linear, z**2)),
            "cubic": np.column_stack((linear, z**2, z**3)),
            "spline": np.column_stack([linear] + [np.maximum(0, z - k) for k in knots]),
            "interaction": np.column_stack([linear] + [z[:, i] * z[:, j]
                                                       for i, j in combinations(range(p), 2)]),
            "lag": np.column_stack((linear, lag, has_lag)),
        }
        for name, design in designs.items():
            weights = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            predictions.setdefault(name, np.empty(n))[test] = design[test] @ weights

    if baseline_predictions is not None:
        _, baseline = _rows(x, baseline_predictions)
        predictions["incumbent"] = baseline
    mse = {k: float(np.mean((y - pred)**2)) for k, pred in predictions.items()}
    best = min(mse, key=mse.get)
    excess = mse.get("incumbent", mse["linear"]) - noise_variance
    explained = 1 - max(0.0, mse[best] - noise_variance) / excess if excess > 0 else 0.0
    return PassiveScreen(
        mse[best] <= tolerance**2 or explained >= 0.9, best,
        {k: math.sqrt(v) for k, v in mse.items()}, explained,
        tuple(map(float, y - predictions[best])),
    )


def _key(view):
    if isinstance(view, tuple):
        return tuple(map(_key, view))
    if hasattr(view, "items"):
        return frozenset((k, _key(v)) for k, v in view.items())
    return (type(view) is bool, view)


def compute_exact_collision_bound(ledger: IndependentTrialLedger) -> float:
    """Empirical MSE floor for deterministic functions of the declared public view."""
    groups = {}
    rows = ledger.targets
    if not rows:
        raise ValueError("No independent target observations")
    for r in rows:
        groups.setdefault(_key(r.public_view), []).append(r.target_value)
    return math.fsum(len(g) * float(np.var(g)) for g in groups.values()) / len(rows)


@dataclass(frozen=True)
class LipschitzBound:
    lower_bound: float
    pairs: tuple[tuple[int, int], ...]
    optimum: float | None


def compute_lipschitz_collision_bound(x, y, lipschitz: float, *, solve_qp=False) -> LipschitzBound:
    """Greedy disjoint witness and optional constrained least squares for small n."""
    _nonnegative(lipschitz)
    x, y = _rows(x, y)
    i, j = np.triu_indices(len(y), 1)
    gaps = np.abs(y[i] - y[j]) - lipschitz * pdist(x)
    pairs, used, terms = [], set(), []
    for k in np.argsort(-gaps, kind="stable"):
        if gaps[k] <= 0:
            break
        a, b = int(i[k]), int(j[k])
        if a not in used and b not in used:
            pairs.append((a, b))
            used.update((a, b))
            terms.append(float(gaps[k])**2)
    lower = math.fsum(terms) / (2 * len(y))
    if not solve_qp:
        return LipschitzBound(lower, tuple(pairs), None)

    # One variable per unique coordinate avoids redundant equality constraints.
    points, index = np.unique(x, axis=0, return_inverse=True)
    index = index.reshape(-1)
    if len(points) == 1 or lipschitz == 0:
        optimum = float(np.var(y))
    else:
        if len(points) > 128:
            raise ValueError("Dense SLSQP limited to 128 distinct points")
        i, j = np.triu_indices(len(points), 1)
        basis = np.eye(len(points))
        differences = basis[i] - basis[j]
        radii = lipschitz * pdist(points)
        # Scale both axes of the objective together for stable line searches.
        scale = max(1.0, float(np.std(y)))
        centered = (y - y.mean()) / scale

        def objective(v):
            residual = v[index] - centered
            return np.mean(residual**2), 2 * np.bincount(index, residual) / len(y)

        fit = minimize(objective, np.zeros(len(points)), method="SLSQP", jac=True,
                       constraints=LinearConstraint(differences, -radii / scale, radii / scale),
                       options={"ftol": 1e-13, "maxiter": 1000})
        optimum = float(fit.fun * scale**2)
        if (not fit.success or np.any(abs(differences @ fit.x) * scale > radii + 1e-8)
                or optimum + 1e-8 < lower):
            raise ArithmeticError(f"Unverified Lipschitz QP solution: {fit.message}")
    return LipschitzBound(lower, tuple(pairs), optimum)


def lag_one_correlation(residuals, trajectory_ids=None) -> float:
    """Pool adjacent pairs without splicing independent trajectories together."""
    r = _array(residuals, 1)
    pairs = [(i, j) for g in _trajectories(len(r), trajectory_ids) for i, j in zip(g, g[1:])]
    if len(pairs) < 3:
        return 0.0
    i, j = np.asarray(pairs).T
    a, b = r[i] - r[i].mean(), r[j] - r[j].mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm else 0.0


@dataclass(frozen=True)
class LocalWitness:
    identifiable: bool
    rank: int
    nullity: int
    decision_residual: float


def check_decision_relevant_identifiability(
    jacobian, decision_jacobian, *, noise_scales=None, parameter_scales=None,
    decision_scales=None, tol: float = 1e-9, rcond: float | None = None,
) -> LocalWitness:
    """Test ker(J) subset ker(D) directly, using public model sensitivities.

    Unit scales default to one for already whitened dimensionless inputs.
    Scale parameter columns of BOTH Jacobians before taking the full right basis.
    """
    _nonnegative(tol)
    j, d = _array(jacobian, 2), _array(decision_jacobian, 2)
    if j.shape[1] != d.shape[1]:
        raise ValueError("Parameter spaces disagree")

    def scales(values, n):
        a = np.ones(n) if values is None else _array(values, 1)
        if len(a) != n or np.any(a <= 0):
            raise ValueError("Scale dimensions or signs invalid")
        return a

    columns = scales(parameter_scales, j.shape[1])
    j = j * columns / scales(noise_scales, len(j))[:, None]
    d = d * columns / scales(decision_scales, len(d))[:, None]
    _, singular, vh = np.linalg.svd(j, full_matrices=len(j) < j.shape[1])
    cutoff = np.finfo(float).eps * max(j.shape) if rcond is None else rcond
    _nonnegative(cutoff)
    rank = int(np.sum(singular > singular[0] * cutoff))
    residual = float(np.linalg.norm(d @ vh[rank:].T, "fro"))
    return LocalWitness(residual <= tol, rank, j.shape[1] - rank, residual)


@dataclass(frozen=True)
class GlobalWitness:
    ambiguous: bool
    action_sets: tuple[frozenset[int], ...]
    common_actions: frozenset[int]


def check_global_decision_ambiguity(action_utilities, epsilon: float = 0) -> GlobalWitness:
    """Each row indexes a plausible model. Columns share the same action order."""
    _nonnegative(epsilon)
    u = _array(action_utilities, 2)
    sets = tuple(frozenset(map(int, np.flatnonzero(row >= row.max() - epsilon))) for row in u)
    common = frozenset.intersection(*sets)
    return GlobalWitness(not common, sets, common)


@dataclass(frozen=True)
class Experiment:
    """Finite belief, current utilities and outcome likelihoods by model.

    Probe cost covers all reads in this option. Future value is the discounted
    incremental continuation payoff, e.g. from M13CreditLedger.future_value,
    excluding the current acquisition costs and the current action's payoff.
    """

    prior: Sequence[float]
    utilities: Sequence[Sequence[float]]
    likelihood: Sequence[Sequence[float]]
    probe_cost: float
    validation_cost: float = 0
    synthesis_cost: float = 0
    delay_cost: float = 0
    option: str = "measure"
    future_value: float = 0

    def __post_init__(self):
        if self.option not in ("measure", "calibrate_only", "calibrate_and_measure"):
            raise ValueError("Unknown acquisition option")
        if not math.isfinite(self.future_value):
            raise ValueError("Nonfinite continuation value")

    @property
    def cost(self) -> float:
        costs = (self.probe_cost, self.validation_cost, self.synthesis_cost, self.delay_cost)
        _nonnegative(*costs)
        return float(sum(Decimal(str(x)) for x in costs))


def compute_experimental_nvoi(experiment: Experiment) -> float:
    """Dynamic ENVOI equals current decision gain plus future value less cost.

    Reference readings alone reveal no current state. For channel measurements
    weight posterior utility by outcome mass before maximizing, including zero mass.
    """
    p = _array(experiment.prior, 1)
    u, likelihood = _array(experiment.utilities, 2), _array(experiment.likelihood, 2)
    if (len(p) != len(u) or len(p) != len(likelihood) or np.any(p < 0)
            or np.any(likelihood < 0) or not math.isclose(p.sum(), 1)
            or not np.allclose(likelihood.sum(axis=1), 1, rtol=1e-10, atol=1e-12)):
        raise ValueError("Invalid experiment probabilities or model count")
    current = 0.0
    if experiment.option != "calibrate_only":
        after = (likelihood.T @ (p[:, None] * u)).max(axis=1).sum()
        current = after - (p @ u).max()
    return math.fsum((current, experiment.future_value, -experiment.cost))


@dataclass(frozen=True)
class VerticalTriggerDecision:
    should_trigger: bool
    stage_reached: int
    reason: str
    nvoi: float | None = None
    ambiguity_witness: GlobalWitness | None = None


def evaluate_vertical_trigger(
    experiment: Experiment, *, explore_budget: float, explore_spent: float = 0,
    passive: PassiveScreen | None = None, collision_bound: float | None = None,
    noise_variance: float = 0, residuals=None, trajectory_ids=None,
    correlation_limit: float = 0.6, local: LocalWitness | None = None,
    epsilon: float = 0, risk: ProspectiveRisk | None = None,
) -> VerticalTriggerDecision:
    """Gate a proposed experiment. Collision evidence alone never certifies a cause.

    A decision-only investigation may lack regression targets or collision data.
    Actual acquisition must also reserve costs against the cumulative ledger.
    """
    _nonnegative(explore_budget, explore_spent, noise_variance, correlation_limit)
    if risk is not None and not risk.may_acquire:
        return VerticalTriggerDecision(False, 0, "unsafe acquisition")

    def bounded(nvoi, witness=None):
        if not within_explore_budget(explore_spent, experiment.cost, explore_budget):
            return VerticalTriggerDecision(False, 4, "exploration budget", nvoi, witness)
        if nvoi <= 0:
            return VerticalTriggerDecision(False, 4, "nonpositive NVOI", nvoi, witness)
        return VerticalTriggerDecision(True, 4, "valuable bounded experiment", nvoi, witness)

    # Current-state ambiguity is unnecessary when the continuation alone
    # pays for calibration. A reference-only experiment never uses it.
    if experiment.option == "calibrate_only" or experiment.future_value > experiment.cost:
        return bounded(compute_experimental_nvoi(experiment))
    if passive is not None and passive.passive_sufficient:
        return VerticalTriggerDecision(False, 1, "passive sufficient")
    if residuals is None and passive is not None:
        residuals = passive.residuals
    if collision_bound is not None:
        _nonnegative(collision_bound)
        if collision_bound <= noise_variance:
            return VerticalTriggerDecision(False, 2, "no excess over calibrated noise")
    if residuals is not None and abs(lag_one_correlation(residuals, trajectory_ids)) > correlation_limit:
        return VerticalTriggerDecision(False, 2, "correlated residuals need noise calibration")
    prior = _array(experiment.prior, 1)
    utilities = _array(experiment.utilities, 2)
    if len(prior) != len(utilities):
        raise ValueError("Model count mismatch")
    witness = check_global_decision_ambiguity(utilities[prior > 0], epsilon)
    if not witness.ambiguous and (local is None or local.identifiable):
        return VerticalTriggerDecision(False, 3, "common decision", ambiguity_witness=witness)
    return bounded(compute_experimental_nvoi(experiment), witness)


@dataclass(frozen=True)
class RiskSnapshot:
    """Public covariates and model predictions available at one decision time."""

    support: Sequence[Sequence[float]]
    point: Sequence[float]
    design: Sequence[Sequence[float]]
    features: Sequence[float]
    predictions: Sequence[float]  # candidate first, then ensemble or ancestor
    action_scores: Sequence[Sequence[float]]  # models by actions
    weights: Sequence[float] | None = None
    denominators: Sequence[float] = ()
    log_arguments: Sequence[float] = ()
    fractional_bases: Sequence[float] = ()
    calibration_age: float = 0
    saturated: bool = False
    measurement_valid: bool = True


@dataclass(frozen=True)
class RiskLimits:
    max_distance: float
    max_leverage: float
    max_disagreement: float
    max_age: float
    ridge: float = 1e-6
    denominator_floor: float = 1e-9


@dataclass(frozen=True)
class RiskAssessment:
    distance: float
    leverage: float
    disagreement: float
    failed_factors: frozenset[str]
    prediction: float | None

    @property
    def safe(self) -> bool:
        return not self.failed_factors


@dataclass(frozen=True)
class ProspectiveRisk:
    pre: RiskAssessment
    post: RiskAssessment | None
    may_acquire: bool = True

    @property
    def may_deploy_passive(self) -> bool:
        return self.pre.safe

    @property
    def may_deploy_after_measurement(self) -> bool:
        return self.may_acquire and self.post is not None and self.post.safe

    @property
    def can_deploy(self) -> bool:
        """Legacy joint check for callers requiring both predictions to be safe."""
        return self.may_deploy_passive and self.may_deploy_after_measurement


def evaluate_prospective_risk_guard(
    pre: RiskSnapshot, post: RiskSnapshot | None = None, *, limits: RiskLimits,
    physical_interval: tuple[float, float] | None = None, acquisition_safe: bool = True,
) -> ProspectiveRisk:
    """Evaluate pre-acquisition and post-acquisition risks without future targets.

    Acquisition safety describes physical and procedural feasibility separately
    from the passive prediction. Budget and value are checked by the trigger.
    Projection is pointwise non-worsening for absolute and squared loss only
    conditional on the true value being in an independently declared interval.
    Clipping never clears a failed guard.
    """
    if type(acquisition_safe) is not bool:
        raise ValueError("Expected a boolean acquisition safety decision")
    _nonnegative(limits.max_distance, limits.max_leverage, limits.max_disagreement,
                 limits.max_age, limits.ridge, limits.denominator_floor)
    if limits.ridge == 0:
        raise ValueError("A positive ridge is required")
    if physical_interval is not None:
        lower, upper = _array(physical_interval, 1)
        if lower > upper:
            raise ValueError("Inverted physical interval")

    def assess(s: RiskSnapshot) -> RiskAssessment:
        support, point = _array(s.support, 2), _array(s.point, 1)
        design, phi = _array(s.design, 2), _array(s.features, 1)
        if (support.shape != (len(design), len(point)) or design.shape[1] != len(phi)):
            raise ValueError("Incompatible support and feature dimensions")
        weights = np.ones(len(design)) if s.weights is None else _array(s.weights, 1)
        if len(weights) != len(design) or np.any(weights < 0) or not np.any(weights):
            raise ValueError("Invalid support weights")
        centered = support - np.average(support, axis=0, weights=weights)
        cov = (centered.T * weights) @ centered / weights.sum()
        delta = support[weights > 0] - point
        solved = np.linalg.solve(cov + limits.ridge * np.eye(len(point)), delta.T)
        distance = float(np.sqrt(np.maximum(0, np.sum(delta * solved.T, axis=1))).min())
        gram = (design.T * weights) @ design + limits.ridge * np.eye(len(phi))
        leverage = float(phi @ np.linalg.solve(gram, phi))
        preds = np.asarray(s.predictions, dtype=float)
        if preds.ndim != 1 or not preds.size:
            raise ValueError("Missing predictions")
        numeric_ok = (
            np.isfinite(preds).all()
            and all(math.isfinite(x) and abs(x) > limits.denominator_floor for x in s.denominators)
            and all(math.isfinite(x) and x > 0 for x in s.log_arguments)
            and all(math.isfinite(x) and x >= 0 for x in s.fractional_bases)
        )
        disagreement = float(np.ptp(preds)) if np.isfinite(preds).all() else math.inf
        checks = {
            "geometry": distance <= limits.max_distance,
            "leverage": leverage <= limits.max_leverage,
            "domain": numeric_ok,
            "disagreement": disagreement <= limits.max_disagreement,
            "measurement": s.measurement_valid and not s.saturated and 0 <= s.calibration_age <= limits.max_age,
            "decision": not check_global_decision_ambiguity(s.action_scores).ambiguous,
        }
        prediction = float(preds[0]) if numeric_ok else None
        if prediction is not None and physical_interval is not None:
            prediction = float(np.clip(prediction, lower, upper))
        return RiskAssessment(distance, leverage, disagreement,
                              frozenset(k for k, ok in checks.items() if not ok), prediction)

    return ProspectiveRisk(assess(pre), assess(post) if post is not None else None, acquisition_safe)


def compute_continuation_option_value(
    forecast: Sequence[tuple[float, float]], *, current_cal_cost: float,
    can_calibrate_later: bool = True, future_cal_cost: float | None = None,
    window_restricted_prob: float = 0, spillover: float = 0,
) -> float:
    """Compare ready and deferred use over independent future opportunities.

    Each forecast entry gives arrival probability and payoff net of use costs.
    Return the gross difference in value between being ready and waiting.
    Waiting incurs the full future price if the option is exercised. ENVOI
    charges the current price once when comparing those alternatives.
    After one later calibration all subsequent windows are usable. Spillover
    is the incremental regret reduction on other cells, excluding these uses.
    """
    if future_cal_cost is None:
        future_cal_cost = current_cal_cost
    _nonnegative(current_cal_cost, future_cal_cost, spillover)
    if type(can_calibrate_later) is not bool or not 0 <= window_restricted_prob <= 1:
        raise ValueError("Invalid future calibration opportunity")
    access = 1 - window_restricted_prob if can_calibrate_later else 0
    gap = 0.0
    for probability, net in reversed(forecast):
        if not 0 <= probability <= 1 or not math.isfinite(net):
            raise ValueError("Invalid future use forecast")
        ready = max(0.0, net) + gap
        # ready - max(0, ready - future_cal_cost) equals the smaller
        # operand. Avoid subtracting two large payoffs to recover a tariff.
        arrival_gap = (1 - access) * ready + access * min(ready, future_cal_cost)
        gap = (1 - probability) * gap + probability * arrival_gap
    return gap + spillover


def _gain_sd(mean, variance):
    if not math.isfinite(mean) or not math.isfinite(variance) or variance < 0:
        raise ValueError("Invalid Gaussian gain distribution")
    return math.sqrt(variance)


def threshold_split_expected_value(
    mean: float, variance: float, *, thresholds: Sequence[float],
    interval_payoffs: Sequence[float], gain_floor: float = .05,
) -> float:
    """Integrate constant payoffs on successive gain intervals by normal CDF.

    A threshold belongs to the interval on its right. Extra splits at zero
    and the two gain floors preserve the payoff of the containing interval.
    """
    sd = _gain_sd(mean, variance)
    cuts, payoffs = tuple(thresholds), tuple(interval_payoffs)
    if (not math.isfinite(gain_floor) or gain_floor <= 0 or len(payoffs) != len(cuts) + 1
            or not all(map(math.isfinite, (*cuts, *payoffs)))
            or any(a >= b for a, b in zip(cuts, cuts[1:]))):
        raise ValueError("Invalid gain thresholds or interval payoffs")
    if not sd:
        return float(payoffs[bisect_right(cuts, mean)])

    def mass(lo, hi):
        a, b = (lo - mean) / sd, (hi - mean) / sd
        # Reflect the positive tail before subtracting nearly equal CDFs.
        return ndtr(-a) - ndtr(-b) if a > 0 else ndtr(b) - ndtr(a)

    edges = sorted({-math.inf, -gain_floor, 0., gain_floor, math.inf, *cuts})
    return math.fsum(payoffs[bisect_right(cuts, lo)] * mass(lo, hi)
                     for lo, hi in zip(edges, edges[1:]))


@lru_cache(maxsize=2)
def _legendre_rule(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return tuple(zip(nodes.tolist(), weights.tolist()))


def expected_payoff_over_gaussian_gain(
    mean: float, variance: float, value_fn: Callable[[float], float], *,
    split_points: Sequence[float] = (), tol: float = 1e-7, max_depth: int = 8,
) -> float:
    """Integrate a piecewise smooth decoder payoff over the entire Gaussian.

    Supply any additional action or stopping thresholds in gain units.
    Compare adjacent Legendre orders on each piece, sharing the absolute
    tolerance across pieces and returning the finer rule at the depth limit.
    """
    sd = _gain_sd(mean, variance)
    if not math.isfinite(tol) or tol <= 0 or type(max_depth) is not int or max_depth < 0:
        raise ValueError("Invalid quadrature tolerance or depth")

    def payoff(gain):
        value = float(value_fn(gain))
        if not math.isfinite(value):
            raise ValueError("Expected finite decoder payoff")
        return value

    if not sd:
        return payoff(mean)
    # z = 6 tan(t) puts the mean and both six-sigma cuts at quarter turns
    # of the integration interval, retaining the two infinite tails.
    edges = {-math.pi / 2, -math.pi / 4, 0., math.pi / 4, math.pi / 2}
    edges.update(math.atan((x - mean) / (6 * sd)) for x in (-.05, 0., .05, *split_points)
                 if math.isfinite(x))
    edges = sorted(edges)
    normalizer = math.sqrt(2 * math.pi)

    def integrand(t):
        z = 6 * math.tan(t)
        density = math.exp(-.5 * z * z) / normalizer
        return density * (6 + z * z / 6) * payoff(mean + sd * z) if density else 0.

    def integrate(lo, hi, tolerance, depth):
        mid, half = (lo + hi) / 2, (hi - lo) / 2

        def rule(order):
            return half * math.fsum(w * integrand(mid + half * x) for x, w in _legendre_rule(order))

        coarse, fine = rule(15), rule(16)
        if depth == 0 or abs(fine - coarse) <= tolerance:
            return fine
        return (integrate(lo, mid, tolerance / 2, depth - 1)
                + integrate(mid, hi, tolerance / 2, depth - 1))

    budget = tol / (len(edges) - 1)
    return math.fsum(integrate(a, b, budget, max_depth) for a, b in zip(edges, edges[1:]))


def _gaussian_state(mu, P):
    mu, P = _array(mu, 1), _array(P, 2)
    if (P.shape != (len(mu), len(mu)) or not np.allclose(P, P.T, atol=1e-12, rtol=1e-12)
            or np.linalg.eigvalsh(P)[0] < -1e-12 * max(1., abs(P).max())):
        raise ValueError("Expected a symmetric PSD covariance matching the mean")
    return mu.copy(), (P + P.T) / 2


@dataclass(frozen=True)
class CalibrationExperiment:
    """One offer to observe b @ theta with independent Gaussian error."""

    b: tuple[float, ...]
    variance: float
    cost: float

    def __post_init__(self):
        object.__setattr__(self, "b", tuple(map(float, _array(self.b, 1))))
        _nonnegative(self.variance, self.cost)


def _payoff_moments(value_fn):
    """Adapt a point payoff Q(theta) or use exact model-supplied moments."""
    try:
        signature(value_fn).bind(None)
    except TypeError:
        # A two-argument function provides E[Q] and E[max Q] directly.
        return value_fn

    def moments(mu, P):
        def values(theta):
            q = _array(value_fn(theta), 1)
            return np.r_[q, q.max()]

        # Adaptive integration resolves action switches that a fixed Hermite
        # rule over theta can miss. Keep this convenience path low-dimensional.
        variances, basis = np.linalg.eigh(P)
        active = variances > np.finfo(float).eps * len(mu) * max(0., variances[-1])
        if active.sum() > 2:
            raise ValueError("Supply payoff moments (mu, P) for Gaussian rank above two")
        axes = (basis[:, active] * np.sqrt(variances[active])).T

        def integrate(theta, i):
            if i == len(axes):
                return values(theta)

            def integrand(x):
                return (math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
                        * integrate(theta + x * axes[i], i + 1))

            result, error = quad_vec(integrand, -np.inf, np.inf, epsabs=1e-11, epsrel=1e-11)
            if error > 1e-9 * max(1., abs(result).max()):
                raise ArithmeticError("Gaussian payoff integral failed to converge")
            return result

        integrated = integrate(mu, 0)
        return integrated[:-1], integrated[-1]

    return moments


def _decision_values(mu, P, moments):
    expected, oracle = moments(mu, P)
    best = float(_array(expected, 1).max())
    if not math.isfinite(oracle) or oracle < best - 1e-10 * max(1., abs(best)):
        raise ValueError("Invalid perfect-information payoff")
    return best, float(oracle)


def bayes_risk(mu, P, value_fn) -> float:
    """Expected perfect-information payoff minus the best fixed action payoff.

    Supply exact moments via value_fn(mu, P) -> (E[Q by action], E[max Q]).
    For Gaussian rank <= 2, value_fn(theta) -> Q by action is also supported
    through adaptive integration. Prefer exact moments for multidimensional
    tasks. Nested adaptive integrals can be very slow near decision boundaries
    and are repeated at every branch of a rollout.
    """
    best, oracle = _decision_values(*_gaussian_state(mu, P), _payoff_moments(value_fn))
    return max(0., oracle - best)


class TwoStageBayesianExperimentPlanner:
    """Price a purchase now against the best contingent purchase one step later.

    Tasks are (arrival weight, payoff function) pairs using the bayes_risk
    interface. P can include a proper diffuse prior on disconnected directions.
    Only the scalar predictive readings require Hermite quadrature when payoff
    moments are supplied. Hypothetical updates leave the prior unchanged.
    """

    bayes_risk = staticmethod(bayes_risk)

    def __init__(self, mu, P, tasks=(), *, n_quad: int = 9, k: int = 3):
        self.mu, self.P = _gaussian_state(mu, P)
        if type(n_quad) is not int or not 1 <= n_quad <= 256 or type(k) is not int or k < 0:
            raise ValueError("Invalid quadrature order or shortlist size")
        self.k = k
        self.tasks = tuple((w, _payoff_moments(fn)) for w, fn in tasks)
        _nonnegative(*(w for w, _ in self.tasks))
        nodes, weights = np.polynomial.hermite.hermgauss(n_quad)
        self.nodes = nodes * math.sqrt(2)
        self.weights = weights / math.sqrt(math.pi)

    @staticmethod
    def _innovation(P, edge):
        projected = P @ edge.b
        variance = max(0., float(edge.b @ projected)) + edge.variance
        return projected, variance

    @staticmethod
    def _condition(P, edge, projected, variance):
        # Rank-one Joseph form of P - (Pb)(Pb)' / s². The residual noise
        # survives even if it rounds away in the sum b'Pb + r.
        gain = projected / variance
        left = P - np.outer(gain, projected)
        updated = left - np.outer(left @ edge.b, gain) + edge.variance * np.outer(gain, gain)
        return (updated + updated.T) / 2

    def kalman_update(self, edge: CalibrationExperiment, y: float):
        """Posterior mean and covariance after a given observation."""
        if not math.isfinite(y):
            raise ValueError("Expected a finite observation")
        projected, variance = self._innovation(self.P, edge)
        residual = y - edge.b @ self.mu
        if not variance:
            if not math.isclose(y, edge.b @ self.mu, abs_tol=1e-12, rel_tol=1e-12):
                raise ValueError("Observation contradicts a deterministic prediction")
            return self.mu.copy(), self.P.copy()
        return (self.mu + projected * (residual / variance),
                self._condition(self.P, edge, projected, variance))

    def variance_reduction(self, contrast, edge: CalibrationExperiment) -> float:
        projected, variance = self._innovation(self.P, edge)
        return float((_array(contrast, 1) @ projected)**2 / variance) if variance else 0.

    def shortlist(self, candidates, contrast, *, local=None):
        """Screen by target variance reduction, retaining local and abstain."""
        selected = nlargest(self.k, candidates, key=lambda e: self.variance_reduction(contrast, e))
        if local is not None and local not in selected:
            selected.append(local)
        return (*selected, None)

    def _after(self, mu, P, edge, value):
        projected, variance = self._innovation(P, edge)
        if not variance:
            return value(mu, P)
        # Standardize Y once. The covariance is common to every branch.
        shift = projected / math.sqrt(variance)
        updated = self._condition(P, edge, projected, variance)
        return math.fsum(w * value(mu + x * shift, updated)
                         for x, w in zip(self.nodes, self.weights))

    def v0(self, mu, P) -> float:
        """Optimal expected task payoff with no further experiments."""
        mu, P = np.asarray(mu, dtype=float), np.asarray(P, dtype=float)
        return math.fsum(w * _decision_values(mu, P, moments)[0]
                         for w, moments in self.tasks if w)

    def v1(self, mu, P, next_candidates) -> float:
        """Optimal value with at most one more experiment."""
        mu, P = np.asarray(mu, dtype=float), np.asarray(P, dtype=float)
        best = self.v0(mu, P)
        for edge in next_candidates:
            if edge is not None:
                best = max(best, self._after(mu, P, edge, self.v0) - edge.cost)
        return best

    def envoi(self, edge: CalibrationExperiment | None, next_candidates=(), *,
              current_reward_delta: float = 0.) -> float:
        """Net value over waiting, including any current-step payoff change."""
        if edge is None:
            return 0.
        if not math.isfinite(current_reward_delta):
            raise ValueError("Invalid current reward difference")
        offers = tuple(next_candidates)

        def continuation(mu, P):
            return self.v1(mu, P, offers)

        waiting = continuation(self.mu, self.P)
        ready = self._after(self.mu, self.P, edge, continuation)
        net = math.fsum((current_reward_delta, -edge.cost, ready, -waiting))
        # Either branch can round by an ulp before subtraction.
        tolerance = max(map(math.ulp, (edge.cost, ready, waiting)))
        return 0. if abs(net) <= tolerance else net


@dataclass(frozen=True)
class ExperimentalOption:
    """One priced intervention, optionally identified by a specific target."""

    option: str
    current_value: float = 0
    continuation_value: float = 0
    cost: float = 0
    option_id: str | None = None
    risk: ProspectiveRisk | None = None

    def __post_init__(self):
        if self.option not in ("abstain", "measure", "measure_adaptive", "calibrate_only",
                               "calibrate_and_measure", "verify", "resynthesize"):
            raise ValueError("Unknown experimental option")
        if self.option_id is not None and (not isinstance(self.option_id, str) or not self.option_id):
            raise ValueError("Invalid experimental option identifier")
        _nonnegative(self.cost)
        if not all(map(math.isfinite, (self.current_value, self.continuation_value))):
            raise ValueError("Invalid experimental value")
        if self.option == "calibrate_only" and self.current_value:
            raise ValueError("References alone reveal no current state")
        if self.option == "abstain" and (self.current_value or self.continuation_value
                                         or self.cost or self.option_id is not None):
            raise ValueError("Abstention is the zero baseline")

    @property
    def envoi(self) -> float:
        net = math.fsum((self.current_value, self.continuation_value, -self.cost))
        # Products of rounded probabilities can miss an exact tie by one ulp.
        return 0.0 if abs(net) <= math.ulp(float(self.cost)) else net


@dataclass(frozen=True)
class ExperimentalDecision:
    chosen_option: str
    envoi: float
    all_scores: dict[str, float]
    reason: str


def select_experimental_option(
    options: Sequence[ExperimentalOption], *, explore_budget: float, explore_spent: float = 0,
    current_decision_need: bool = False, future_reusable_need: bool = False,
    passive: PassiveScreen | None = None, risk: ProspectiveRisk | None = None,
) -> ExperimentalDecision:
    """Rank feasible options, retaining even blocked ENVOI scores for audit."""
    _nonnegative(explore_spent, explore_budget)
    current = current_decision_need and (passive is None or not passive.passive_sufficient)
    scores = {"abstain": 0.0}
    chosen = "abstain"
    reason = "no decision or reuse need"
    for candidate in options:
        if candidate.option == "abstain":
            continue
        key = candidate.option_id or candidate.option
        if key in scores:
            raise ValueError("Duplicate experimental option identifier")
        scores[key] = candidate.envoi
        if not (current or future_reusable_need):
            continue
        if any(r is not None and not r.may_acquire for r in (risk, candidate.risk)):
            reason = "unsafe acquisition"
        elif not within_explore_budget(explore_spent, candidate.cost, explore_budget):
            reason = "exploration budget"
        elif candidate.envoi > scores[chosen]:
            chosen = key
        else:
            reason = "nonpositive ENVOI"
    if chosen != "abstain":
        reason = "highest positive feasible ENVOI"
    return ExperimentalDecision(chosen, scores[chosen], scores, reason)


@dataclass(frozen=True)
class AdaptiveRead:
    raw_0: float
    raw_1: float | None
    posterior: tuple[float, ...]
    action: int
    remaining_voi: float
    z: float | None

    @property
    def read_count(self) -> int:
        return 1 if self.raw_1 is None else 2


@dataclass(frozen=True)
class AdaptiveProtocolValue:
    early_stop_probability: float
    expected_cost: float
    current_value: float
    net_value: float


def _log_offset_density(x, sd, lower, upper):
    """Log density of a uniform offset convolved with independent normal noise."""
    half = (upper - lower) / 2
    distance = np.abs(x - (upper + lower) / 2)
    scale = np.where(sd > 0, sd, 1.0)
    # Reflect into the left tail to avoid subtracting two CDFs rounded to one.
    high = log_ndtr((half - distance) / scale)
    low = log_ndtr((-half - distance) / scale)
    with np.errstate(divide="ignore"):
        log_mass = high + np.log(-np.expm1(low - high))
    inside = distance <= half + 4 * math.ulp(half)
    return np.where(sd > 0, log_mass, np.where(inside, 0., -np.inf)) - math.log(2 * half)


_LEGENDRE_X, _LEGENDRE_W = np.polynomial.legendre.leggauss(16)


def _normal_knots(mean, sd):
    return (mean + sd * np.array([-9., -4., 0., 4., 9.])[:, None]).ravel()


def _quadrature(knots):
    """Partition at density transitions, then integrate on each interval."""
    points = np.unique(knots)
    radius = np.diff(points)[:, None] / 2
    x = points[:-1, None] + radius * (1 + _LEGENDRE_X)
    return x.ravel(), (radius * _LEGENDRE_W).ravel()


def _posterior(log_weights):
    log_total = logsumexp(log_weights)
    if not math.isfinite(log_total):
        raise ValueError("Reading outside the declared support")
    return np.exp(log_weights - log_total)


MECHANISM_HYPOTHESES = ("stable", "measurement_change", "decision_change",
                        "structural_discrepancy")


def _by_mechanism(values: Mapping):
    if values.keys() != set(MECHANISM_HYPOTHESES):
        raise ValueError("Expected one entry per mechanism")
    return [values[m] for m in MECHANISM_HYPOTHESES]


def _probabilities(values, ndim):
    p = _array(values, ndim)
    if np.any(p < 0) or not np.allclose(p.sum(axis=-1), 1., atol=1e-12, rtol=1e-12):
        raise ValueError("Expected probability vectors summing to one")
    return p


class MechanismUncertaintyFilter:
    """Hidden Markov belief over mechanisms, each with a Gaussian parameter state.

    Transition rows give the next mechanism conditional on the current one,
    in MECHANISM_HYPOTHESES order. With no initial state supplied, each
    mechanism starts with an independent scalar standard normal.
    """

    def __init__(self, pi: Mapping[str, float] | None = None, transition_matrix=None,
                 states: Mapping[str, tuple] | None = None):
        names = MECHANISM_HYPOTHESES
        n = len(names)
        weights = np.full(n, 1 / n) if pi is None else _probabilities(_by_mechanism(pi), 1)
        with np.errstate(divide="ignore"):
            self._log_pi = np.log(weights)
        if transition_matrix is None:
            transition_matrix = np.eye(n)
        self.transition_matrix = _probabilities(transition_matrix, 2).copy()
        if self.transition_matrix.shape != (n, n):
            raise ValueError("Expected a square mechanism transition matrix")
        if states is None:
            states = dict.fromkeys(names, ([0.], [[1.]]))
        self.states = {m: _gaussian_state(*state)
                       for m, state in zip(names, _by_mechanism(states))}

    @property
    def pi(self) -> dict[str, float]:
        return dict(zip(MECHANISM_HYPOTHESES, map(float, np.exp(self._log_pi))))

    def update(self, log_likelihoods: Mapping[str, float]) -> dict[str, float]:
        """Advance one time step and condition on new evidence in log space."""
        ll = np.asarray(_by_mechanism(log_likelihoods), dtype=float)
        if ll.shape != self._log_pi.shape or np.isnan(ll).any() or np.isposinf(ll).any():
            raise ValueError("Invalid mechanism log likelihood")
        # Retain log weights between updates so that future evidence can
        # restore a hypothesis whose displayed probability underflowed.
        with np.errstate(divide="ignore"):
            prior = logsumexp(self._log_pi[:, None] + np.log(self.transition_matrix), axis=0)
        reachable = np.isfinite(prior) & np.isfinite(ll)
        if not reachable.any():
            raise ValueError("Observation impossible under all reachable mechanisms")
        scores = np.full_like(prior, -np.inf)
        with np.errstate(over="ignore"):
            scores[reachable] = prior[reachable] + (ll[reachable] - ll[reachable].max())
        scores -= scores.max()
        self._log_pi = scores - logsumexp(scores)
        return self.pi

    def decision_risk(self, expected_losses_by_mechanism: Mapping[str, Sequence[float]]) -> float:
        """Minimize posterior expected loss using a common action order."""
        losses = _array(_by_mechanism(expected_losses_by_mechanism), 2)
        return float((np.exp(self._log_pi) @ losses).min())

    def diagnostic_evsi(self, candidate_obs_distributions: Mapping[str, Sequence[float]],
                        expected_losses_fn: Callable, cost: float, *, state_update=None) -> float:
        """Exact same-period EVSI for a finite set of diagnostic outcomes.

        Each likelihood row is P(outcome | mechanism). expected_losses_fn(belief)
        returns the loss rows for decision_risk. Optional state_update(m, (mu, P),
        outcome_index) supplies conditional Gaussian moments for that outcome.
        No Markov transition or physical update occurs during hypothetical reads.
        """
        _nonnegative(cost)
        likelihood = _probabilities(_by_mechanism(candidate_obs_distributions), 2)
        before = self.decision_risk(expected_losses_fn(self))
        joint = np.exp(self._log_pi)[:, None] * likelihood
        risks = []
        for index, column in enumerate(joint.T):
            mass = float(column.sum())
            if not mass:
                continue
            posterior = dict(zip(MECHANISM_HYPOTHESES, column / mass))
            states = self.states.copy()
            if state_update is not None:
                for m, p in posterior.items():
                    if p:
                        mu, P = states[m]
                        states[m] = state_update(m, (mu.copy(), P.copy()), index)
            updated = MechanismUncertaintyFilter(posterior, self.transition_matrix, states)
            risks.append(mass * updated.decision_risk(expected_losses_fn(updated)))
        return math.fsum((before, -math.fsum(risks), -cost))


class AdaptiveChannelReader:
    """Bayes action and one-step value for complementary scalar channels.

    Utility rows follow the share support. Both reads share one uniform offset
    and one signed gain, optionally Gaussian with the supplied mean and variance.
    Each read has its own independent Gaussian measurement error.
    """

    def __init__(self, share_support, gain: float, utilities, *, prior=None,
                 offset_bounds=(-1., 1.), sigma: float = 0, read_cost: float = .03,
                 gain_variance: float = 0):
        _nonnegative(sigma, read_cost, gain_variance)
        s = _array(share_support, 1)
        self.utilities = _array(utilities, 2)
        self.prior = np.full(len(s), 1 / len(s)) if prior is None else _array(prior, 1)
        self.lower, self.upper = _array(offset_bounds, 1)
        if (not math.isfinite(gain) or gain == 0 or self.lower >= self.upper
                or len(s) != len(self.utilities) or len(np.unique(s)) != len(s)
                or np.any((s < 0) | (s > 1)) or len(self.prior) != len(s)
                or np.any(self.prior < 0) or not math.isclose(sum(self.prior), 1)):
            raise ValueError("Invalid share, prior, gain or offset specification")
        self.gain, self.read_cost, self.sigma = float(gain), float(read_cost), float(sigma)
        with np.errstate(divide="ignore"):
            self._log_prior = np.log(self.prior)
        z = 2 * s - 1
        self._mean = gain * s
        self._sd = np.sqrt(sigma**2 + gain_variance * s**2)
        self._difference = gain * z
        variance = 2 * sigma**2 + gain_variance * z**2
        self._diff_sd = np.sqrt(variance)
        # Condition Y0 - b on D = Y0 - Y1 before integrating out the offset.
        # This retains the covariance due to the first read and uncertain gain.
        cov = sigma**2 + gain_variance * s * z
        self._beta = np.divide(cov, variance, out=np.zeros_like(s), where=variance > 0)
        determinant = sigma**2 * (sigma**2 + gain_variance * (s**2 + (1 - s)**2))
        residual = np.divide(determinant, variance, out=self._sd**2, where=variance > 0)
        self._conditional_sd = np.sqrt(residual)

    def _first(self, raw_0):
        if not math.isfinite(raw_0):
            raise ValueError("Expected a finite channel reading")
        return self._log_prior + _log_offset_density(
            raw_0 - self._mean, self._sd, self.lower, self.upper,
        )

    def posterior_after_first(self, raw_0: float) -> np.ndarray:
        return _posterior(self._first(raw_0))

    def _joint(self, raw_0, difference):
        """Continuous joint log density in (Y0, D), excluding point masses."""
        residual = difference - self._difference
        scale = np.where(self._diff_sd > 0, self._diff_sd, 1.0)
        offset = raw_0 - self._mean - self._beta * residual
        joint = (_log_offset_density(offset, self._conditional_sd, self.lower, self.upper)
                 - .5 * (residual / scale)**2 - np.log(scale * math.sqrt(2 * math.pi)))
        return np.where(self._diff_sd > 0, joint, -np.inf)

    def posterior_after_pair(self, raw_0: float, raw_1: float) -> np.ndarray:
        if not all(map(math.isfinite, (raw_0, raw_1))):
            raise ValueError("Expected finite channel readings")
        d = raw_0 - raw_1
        tol = 8 * math.ulp(max(abs(raw_0), abs(raw_1), abs(self.gain)))
        atom = (self._diff_sd == 0) & (abs(d - self._difference) <= tol)
        if np.any(atom):
            return _posterior(np.where(atom, self._first(raw_0), -np.inf))
        return _posterior(self._log_prior + self._joint(raw_0, d))

    def remaining_voi(self, raw_0: float) -> float:
        """Integrate the improvement over the best action given the first read."""
        p = self.posterior_after_first(raw_0)
        best = int(np.argmax(p @ self.utilities))
        improvements = self.utilities - self.utilities[:, [best]]
        perfect = float(p @ improvements.max(axis=1))
        continuous = (self._diff_sd > 0) & (p > 0)
        if not perfect or not np.any(continuous):
            return perfect

        # Split the difference integral at both Gaussian and offset transitions.
        knots = [_normal_knots(self._difference, self._diff_sd)]
        varying = self._beta != 0
        for bound in (self.lower, self.upper):
            delta = (raw_0 - self._mean[varying] - bound) / self._beta[varying]
            sd = self._conditional_sd[varying] / abs(self._beta[varying])
            knots.append(_normal_knots(self._difference[varying] + delta, sd))
        if self.sigma:
            # The maximum has kinks where the best action changes. Locate
            # these switches before applying smooth quadrature on each piece.
            def scores(x):
                logits = self._log_prior + self._joint(raw_0, x)
                return np.exp(logits - logits.max(axis=-1, keepdims=True)) @ improvements

            points = np.unique(np.concatenate(knots))
            actions = scores(points[:, None]).argmax(axis=1)
            for i in np.flatnonzero(np.diff(actions)):
                a, b = actions[i:i + 2]

                def gap(x):
                    u = scores(x)
                    return u[a] - u[b]

                knots.append([brentq(gap, points[i], points[i + 1])])
        d, weights = _quadrature(np.concatenate(knots))
        joint = self._joint(raw_0, d[:, None])[:, continuous] + np.log(weights[:, None])
        conditional = np.exp(joint - logsumexp(joint, axis=0))
        gain = (conditional * p[continuous]) @ improvements[continuous]
        # A deterministic difference uniquely identifies its share.
        atoms = p[~continuous] @ improvements[~continuous].max(axis=1)
        return min(perfect, float(atoms + gain.max(axis=1).sum()))

    def read(self, read_channel: Callable[[int], float]) -> AdaptiveRead:
        raw_0 = read_channel(0)
        value = self.remaining_voi(raw_0)
        if value > self.read_cost:
            raw_1 = read_channel(1)
            p = self.posterior_after_pair(raw_0, raw_1)
            z = (raw_0 - raw_1) / self.gain
        else:
            raw_1 = z = None
            p = self.posterior_after_first(raw_0)
        return AdaptiveRead(raw_0, raw_1, tuple(map(float, p)),
                            int(np.argmax(p @ self.utilities)), value, z)


def evaluate_adaptive_channel_protocol(reader: AdaptiveChannelReader) -> AdaptiveProtocolValue:
    """Integrate the stopping policy over first readings before spending.

    With deterministic gain and zero noise the posterior is constant between
    consecutive translated offset endpoints, so midpoint integration is exact.
    With noise, use deterministic quadrature around the smoothed endpoints.
    """
    endpoints = [reader._mean + b for b in (reader.lower, reader.upper)]
    if np.any(reader._sd):
        knots = np.unique([_normal_knots(x, reader._sd) for x in endpoints])

        def net(y):
            return reader.remaining_voi(y) - reader.read_cost

        # Split at stopping boundaries as well as density transitions.
        signs = np.array([net(y) > 0 for y in knots])
        cuts = [brentq(net, knots[i], knots[i + 1]) for i in np.flatnonzero(np.diff(signs))]
        observations, widths = _quadrature(np.concatenate((knots, cuts)))
    else:
        knots = np.unique(endpoints)
        widths = np.diff(knots)
        observations = knots[:-1] + widths / 2
    passive = int(np.argmax(reader.prior @ reader.utilities))
    increments = reader.utilities - reader.utilities[:, [passive]]
    stops, gains = [], []
    for y, width in zip(observations, widths):
        mass = width * np.exp(reader._first(y))
        probability = float(mass.sum())
        if probability == 0:
            continue
        extra = reader.remaining_voi(y)
        stop = extra <= reader.read_cost
        if stop:
            stops.append(probability)
        gains.append(float((mass @ increments).max()) + (0 if stop else probability * extra))
    early = min(1., math.fsum(stops))
    cost = float(reader.read_cost * (2 - early))
    gain = math.fsum(gains)
    net = ExperimentalOption("measure_adaptive", gain, cost=cost).envoi
    return AdaptiveProtocolValue(early, cost, gain, net)
