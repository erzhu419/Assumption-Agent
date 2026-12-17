"""Verified slope observations, crossed GLS and decision-directed calibration."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
import heapq
import math
from types import MappingProxyType

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import chi2

from .m11_contracts import canonical_json_hash
from .m13_contracts import EvidenceVerdict
from .m13_observation_design import ExperimentalOption, within_explore_budget
from .m13_transport import M13DependencyBlanket


Cell = tuple[str, str]


class SensorModelFamily(str, Enum):
    SHARED_GAIN = "Inst_A"
    ADDITIVE_CROSSED = "Inst_B"
    NONLINEAR_DRIFTING = "Inst_C"


@dataclass(frozen=True)
class CalibrationCellObservation:
    """One unit identifies one independent reference pair.

    trial_variance is the variance of a slope, 2 sigma² / (level span)².
    Only the mean variance divides that quantity by the number of pairs.
    """

    instrument_id: str
    family_id: str
    slope_estimate: float
    trial_variance: float
    n_trials: int
    version: int
    measurement_unit_ids: tuple[str, ...]
    verdict: EvidenceVerdict = EvidenceVerdict.VERIFIED
    is_local_override: bool = False

    def __post_init__(self):
        ids = self.measurement_unit_ids
        if (not isinstance(ids, tuple) or type(self.n_trials) is not int or self.n_trials < 1
                or len(ids) != self.n_trials or len(set(ids)) != len(ids)
                or not all(type(k) is str and k for k in (*self.cell, *ids))
                or type(self.version) is not int or self.version < 0
                or not math.isfinite(self.slope_estimate)
                or not math.isfinite(self.trial_variance) or self.trial_variance < 0
                or type(self.is_local_override) is not bool):
            raise ValueError("Invalid calibration observation or independent unit count")
        object.__setattr__(self, "verdict", EvidenceVerdict(self.verdict))

    @property
    def cell(self) -> Cell:
        return self.instrument_id, self.family_id

    @property
    def variance(self) -> float:
        return self.trial_variance / self.n_trials

    @property
    def node(self) -> str:
        return "cell/" + canonical_json_hash([*self.cell, self.version], length=64)


@dataclass(frozen=True)
class CellPosterior:
    instrument_id: str
    family_id: str
    mean: float
    variance: float
    identifiable: bool
    source: str
    cycle_z_score: float | None = None
    cycle_p_value: float | None = None
    negative_transfer_flagged: bool = False
    posterior_id: str = ""


@dataclass(frozen=True)
class CycleDiagnostic:
    chi2_stat: float
    dof: int
    p_value: float
    max_abs_z: float
    additivity_consistent: bool
    residual_vector: tuple[float, ...]


@dataclass(frozen=True)
class DecisionMarginCertificate:
    """One action's margin and its sensitivity to a versioned set of premises."""

    cert_id: str
    action_id: str
    margin: float
    dependencies: tuple[str, ...]
    uncertainty_bound: float
    sensitivity_by_dep: Mapping[str, float]
    second_order_coeff: float
    expected_regret: float
    revalidation_cost: float
    posterior_ids: Mapping[str, str]
    status: str = "CERTIFIED"
    change_prob: float = 1.
    version: int = 1
    rival_margins: Mapping[str, float] | None = None
    rival_sensitivities: Mapping[str, Mapping[str, float]] | None = None
    rival_curvatures: Mapping[str, float] | None = None
    rival_uncertainty_bounds: Mapping[str, float] | None = None
    guarantee: str = "posterior_sign"
    eligibility_gain: float | None = None

    def __post_init__(self):
        deps = tuple(self.dependencies)
        if self.status == "CERTIFIED" and self.posterior_ids.keys() != set(deps):
            raise ValueError("Incomplete posterior provenance")
        bounds = (self.margin, self.uncertainty_bound, self.second_order_coeff,
                  self.expected_regret, self.revalidation_cost, *self.sensitivity_by_dep.values())
        if self.eligibility_gain is not None:
            bounds += (self.eligibility_gain,)
        if (not self.cert_id or not self.action_id or len(set(deps)) != len(deps)
                or set(deps) != self.sensitivity_by_dep.keys()
                or not self.posterior_ids.keys() <= set(deps)
                or any(not isinstance(p, str) or not p for p in self.posterior_ids.values())
                or any(not math.isfinite(v) or v < 0 for v in bounds)
                or not 0 <= self.change_prob <= 1
                or type(self.version) is not int or self.version < 1
                or self.guarantee not in ("posterior_sign", "robust_bounded")
                or self.status not in ("CERTIFIED", "NEEDS_RECERTIFICATION", "REVOKED")):
            raise ValueError("Invalid decision margin certificate")
        object.__setattr__(self, "dependencies", deps)
        self._validate_rivals()
        if (self.status == "CERTIFIED" and self.guarantee == "robust_bounded"
                and not self._clears_bounds(self.margin, self.rival_margins, self.uncertainty_bound)):
            raise ValueError("Insufficient robust decision margin")
        for name in ("sensitivity_by_dep", "posterior_ids", "rival_margins",
                     "rival_curvatures", "rival_uncertainty_bounds"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, MappingProxyType(dict(values)))

    def _validate_rivals(self):
        margins, slopes = self.rival_margins, self.rival_sensitivities
        curves, bounds = self.rival_curvatures, self.rival_uncertainty_bounds
        if margins is None:
            if any(x is not None for x in (slopes, curves, bounds)):
                raise ValueError("Missing rival margins")
            return
        if (not margins or self.action_id in margins or slopes is None or curves is None
                or slopes.keys() != margins.keys() or curves.keys() != margins.keys()
                or (bounds is not None and bounds.keys() != margins.keys())
                or any(row.keys() != set(self.dependencies) or not all(map(math.isfinite, row.values()))
                       for row in slopes.values())
                or any(not math.isfinite(m) or (m < 0 and self.status == "CERTIFIED")
                       for m in margins.values())
                or any(not math.isfinite(v) or v < 0 for v in curves.values())
                or (bounds is not None and any(not math.isfinite(v) or v < 0 for v in bounds.values()))):
            raise ValueError("Invalid rival certificate")
        object.__setattr__(self, "rival_sensitivities", MappingProxyType({
            rival: MappingProxyType(dict(row)) for rival, row in slopes.items()
        }))

    def _clears_bounds(self, margin, rivals, bound):
        """The selected action and each rival can both move adversely."""
        if (rivals is None or self.guarantee == "robust_bounded") and margin <= 2 * bound:
            return False
        if rivals is None:
            return True
        bounds = self.rival_uncertainty_bounds
        return all(gap > bound + (bounds[r] if bounds is not None else bound)
                   for r, gap in rivals.items())

    def _drifted_margins(self, dep_id, delta_theta):
        def drift(sensitivity, curvature):
            return abs(sensitivity[dep_id] * delta_theta) + curvature * delta_theta**2

        if self.rival_margins is None:
            return max(0., self.margin - drift(self.sensitivity_by_dep, self.second_order_coeff)), None
        gaps = {
            r: gap - drift(self.rival_sensitivities[r], self.rival_curvatures[r])
            for r, gap in self.rival_margins.items()
        }
        return max(0., min(gaps.values())), gaps

    @property
    def priority(self) -> float:
        gain = self.eligibility_gain
        if gain is None:
            gain = self.change_prob * self.expected_regret
        return gain / max(self.revalidation_cost, 1e-9)


class IncrementalRecertificationIndex:
    """Visit only adjacent decisions. Unchecked decisions lose eligibility immediately."""

    def __init__(self):
        self._certificates: dict[str, DecisionMarginCertificate] = {}
        self._by_dep: dict[str, set[str]] = {}
        self._current_posteriors: dict[str, str] = {}
        self._pending: list[tuple[float, str]] = []
        self.scalar_margin_checks = self.renewals_saved = self.full_recertifications = 0

    @property
    def certificates(self) -> Mapping[str, DecisionMarginCertificate]:
        return MappingProxyType(self._certificates)

    @property
    def pending_queue_len(self) -> int:
        return len(self._pending)

    def register(self, certificate: DecisionMarginCertificate) -> None:
        key = certificate.cert_id
        if key in self._certificates:
            raise ValueError("Duplicate decision certificate")
        for dep in certificate.dependencies:
            if (dep in self._current_posteriors
                    and certificate.posterior_ids.get(dep) != self._current_posteriors[dep]):
                raise ValueError("Stale posterior on registration")
        self._certificates[key] = certificate
        for dep in certificate.dependencies:
            self._by_dep.setdefault(dep, set()).add(key)
        if certificate.status == "NEEDS_RECERTIFICATION":
            heapq.heappush(self._pending, (-certificate.priority, key))

    def propagate_update(self, dep_id: str, delta_theta: float, new_uncertainty_bound: float,
                         new_posterior_id: str, *, max_checks: int | None = None) -> None:
        """Renew provably safe margins and enqueue crossings or unexamined decisions."""
        if (not math.isfinite(delta_theta) or not math.isfinite(new_uncertainty_bound)
                or new_uncertainty_bound < 0
                or not isinstance(new_posterior_id, str) or not new_posterior_id
                or (max_checks is not None and (type(max_checks) is not int or max_checks < 0))):
            raise ValueError("Invalid premise update or check budget")
        self._current_posteriors[dep_id] = new_posterior_id
        checks = 0
        for key in sorted(self._by_dep.get(dep_id, ())):
            cert = self._certificates[key]
            if cert.status == "REVOKED":
                continue
            # Pending records describe the latest inputs to the full check.
            # A further update cannot promote them by a scalar check alone.
            ids = dict(cert.posterior_ids)
            ids[dep_id] = new_posterior_id
            margin, rivals = cert.margin, cert.rival_margins
            status = "NEEDS_RECERTIFICATION"
            if cert.status == "CERTIFIED":
                if max_checks is None or checks < max_checks:
                    checks += 1
                    self.scalar_margin_checks += 1
                    margin, rivals = cert._drifted_margins(dep_id, delta_theta)
                    if cert._clears_bounds(margin, rivals, new_uncertainty_bound):
                        status = "CERTIFIED"
                        self.renewals_saved += 1
                if status == "NEEDS_RECERTIFICATION":
                    heapq.heappush(self._pending, (-cert.priority, key))
            self._certificates[key] = replace(
                cert, margin=margin, rival_margins=rivals, uncertainty_bound=new_uncertainty_bound,
                posterior_ids=ids, status=status, version=cert.version + 1,
            )

    def drain_priority_queue(self, revalidator_fn: Callable, *,
                             budget_ops: int | None = None,
                             current_posterior_ids: Mapping[str, str] | None = None) -> tuple[str, ...]:
        """Charge one operation per reconstruction, retaining the head on exceptions.

        A revalidator accepts the pending record and returns a new certificate
        or a boolean verdict on that record's current inputs.
        """
        if budget_ops is not None and (type(budget_ops) is not int or budget_ops < 0):
            raise ValueError("Invalid recertification budget")
        completed = []
        while self._pending and (budget_ops is None or len(completed) < budget_ops):
            _, key = self._pending[0]
            cert = self._certificates[key]
            self.full_recertifications += 1
            result = revalidator_fn(cert)
            if isinstance(result, bool):
                # A verdict on the current action supplies no reusable positive margin.
                rivals = None if cert.rival_margins is None else dict.fromkeys(cert.rival_margins, 0.)
                result = replace(cert, margin=0., rival_margins=rivals,
                                 status="CERTIFIED" if result else "REVOKED")
            if (not isinstance(result, DecisionMarginCertificate) or result.cert_id != key
                    or result.status == "NEEDS_RECERTIFICATION"):
                raise ValueError("Expected a final verdict on the pending certificate")
            if set(result.dependencies) != set(cert.dependencies):
                raise ValueError("Changed dependencies require fresh registration")
            if result.status == "CERTIFIED":
                if result.posterior_ids.keys() != set(result.dependencies):
                    raise ValueError("Incomplete posterior provenance")
                for dep in result.dependencies:
                    known = self._current_posteriors.get(dep, cert.posterior_ids.get(dep))
                    expected = (current_posterior_ids.get(dep)
                                if current_posterior_ids is not None else known)
                    if (expected is None or result.posterior_ids[dep] != expected
                            or (known is not None and known != expected)):
                        raise ValueError("Stale or unknown posterior")
            # The unchanged dependency set keeps the reverse index valid.
            self._certificates[key] = replace(result, version=cert.version + 1)
            heapq.heappop(self._pending)
            completed.append(key)
        return tuple(completed)


@dataclass(frozen=True)
class AcquisitionCandidate:
    edge: Cell | None
    trial_variance: float
    cost: float
    value: float
    variance_reductions: dict[Cell, float]

    @property
    def option(self) -> str:
        return "abstain" if self.edge is None else "calibrate_only"

    def as_experimental_option(self, *, option_id: str | None = None) -> ExperimentalOption:
        """Expose gross spillover to ENVOI, which subtracts the price itself."""
        return ExperimentalOption(self.option, continuation_value=self.value + self.cost,
                                  cost=self.cost, option_id=option_id)


def _combine(a, b):
    """Combine independent batches within an epoch by precision."""
    if not a.variance and not b.variance:
        if not math.isclose(a.slope_estimate, b.slope_estimate, abs_tol=1e-12):
            raise ValueError("Conflicting exact calibrations")
        weight = 0.5
    else:
        weight = a.variance / (a.variance + b.variance)
    n = a.n_trials + b.n_trials
    return replace(b, n_trials=n, trial_variance=n * weight * b.variance,
                   slope_estimate=a.slope_estimate + weight * (b.slope_estimate - a.slope_estimate),
                   measurement_unit_ids=a.measurement_unit_ids + b.measurement_unit_ids,
                   is_local_override=a.is_local_override or b.is_local_override)


def _pinv(matrix):
    return np.linalg.pinv(matrix, hermitian=True, rcond=1e-12)


def _covariance(matrix, n):
    cov = np.asarray(matrix, dtype=float)
    if (cov.shape != (n, n) or not np.isfinite(cov).all()
            or not np.allclose(cov, cov.T, rtol=1e-12, atol=0)):
        raise ValueError("Expected a finite symmetric covariance in cell order")
    cov = (cov + cov.T) / 2
    if n and (np.any(cov.diagonal() < 0)
              or np.linalg.eigvalsh(cov)[0] < -1e-12 * np.max(abs(cov))):
        raise ValueError("Covariance must be positive semidefinite")
    return cov


def _contrast_basis(x):
    """Left nullspace of the design, with numerical zeros on leaf edges."""
    u, singular, _ = np.linalg.svd(x, full_matrices=True)
    cutoff = np.finfo(float).eps * max(x.shape) * singular.max(initial=0.)
    cycles = u[:, np.count_nonzero(singular > cutoff):].T
    cycles[abs(cycles) < 1e-12 * np.max(abs(cycles), initial=0.)] = 0.
    return cycles


def _contrast_test(x, y, covariance):
    """Test all contrasts orthogonal to the design, including exact constraints."""
    cycles = _contrast_basis(x)
    if not len(cycles):
        return 0., 0, 1.
    residual = cycles @ y
    if covariance.ndim == 1:
        weighted = cycles * covariance
        sigma_norm = float(covariance.max())
        exact = covariance == 0
    else:
        weighted = cycles @ covariance
        sigma_norm = float(np.linalg.norm(covariance, ord=2))
        exact = np.all(covariance == 0, axis=1)
        # If all noise lies in the design (e.g. a common offset), the entire
        # projection is zero up to dot-product roundoff at the input scale.
        roundoff = len(y) * np.finfo(float).eps * (abs(cycles) @ abs(covariance))
        if np.all(abs(weighted) <= roundoff):
            weighted.fill(0.)
    s = weighted @ cycles.T
    eigenvalues, directions = np.linalg.eigh((s + s.T) / 2)
    lambda_max = max(0., float(eigenvalues[-1]))
    # A projection consisting only of roundoff has no reliable relative scale.
    noisy = eigenvalues > max(1e-10 * lambda_max, 1e-18 * sigma_norm)
    dof = int(noisy.sum())
    projected = directions.T @ residual
    if np.linalg.norm(projected[~noisy]) > 1e-10 * max(np.linalg.norm(y), 1e-300):
        return math.inf, dof, 0.
    # An unrelated large reading must not set the tolerance for exact rows.
    if 1 < np.count_nonzero(exact) < len(y):
        y_exact = y[exact]
        residual_exact = _contrast_basis(x[exact]) @ y_exact
        if np.linalg.norm(residual_exact) > 1e-10 * max(np.linalg.norm(y_exact), 1e-300):
            return math.inf, dof, 0.
    statistic = float(np.sum(projected[noisy]**2 / eigenvalues[noisy]))
    return statistic, dof, float(chi2.sf(statistic, dof)) if dof else 1.


class _Fit:
    """The information matrix and sufficient statistics for the active graph."""

    def __init__(self, rows, covariance):
        self.rows = rows
        self.covariance = covariance
        self.left = {k: j for j, k in enumerate(sorted({i for i, _ in rows}))}
        self.right = {k: len(self.left) + j for j, k in enumerate(sorted({s for _, s in rows}))}
        self.size = len(self.left) + len(self.right)
        self.component = list(range(self.size))
        for i, j in rows:
            a, b = self.component[self.left[i]], self.component[self.right[j]]
            if a != b:
                self.component = [a if c == b else c for c in self.component]
        x, y = self.incidence(), self.means()
        self.precision = self.null = self.free = None
        if covariance is None and all(r.variance for r in rows.values()):
            self.precision = np.array([1 / r.variance for r in rows.values()])
            weighted = x.T * self.precision
        else:
            cov = self.sigma()
            self.precision = _pinv(cov)
            weighted = x.T @ self.precision
            values, directions = np.linalg.eigh(cov)
            self.null = directions[:, values <= 1e-12 * values.max(initial=0)].T
        self.laplacian = weighted @ x
        components = set(self.component)
        if len(components) > 1 and self.precision.ndim == 1:
            # Give unrelated blocks their own relative rank cutoff.
            self.inverse = np.zeros_like(self.laplacian)
            for label in components:
                indices = np.flatnonzero(np.asarray(self.component) == label)
                block = np.ix_(indices, indices)
                self.inverse[block] = _pinv(self.laplacian[block])
        else:
            self.inverse = _pinv(self.laplacian)
        self.theta = self.inverse @ (weighted @ y)
        if self.null is not None and len(self.null):
            # Zero noise in a linear combination is an equality constraint.
            # Pseudoinverting Sigma alone would throw that information away.
            u, s, vt = np.linalg.svd(self.null @ x, full_matrices=True)
            rank = int(np.sum(s > 1e-12))
            self.exact_map = (vt[:rank].T / s[:rank]) @ (u[:, :rank].T @ self.null)
            particular = self.exact_map @ y
            self.free = vt[rank:].T
            reduced = self.free.T @ self.laplacian @ self.free
            # Reject numerical remnants of the component gauges.
            w, basis = np.linalg.eigh(reduced)
            keep = w > 1e-12 * np.max(abs(self.laplacian), initial=0)
            modes = self.free @ basis[:, keep]
            self.inverse = (modes / w[keep]) @ modes.T
            self.theta = particular + self.inverse @ (weighted @ (y - x @ particular))

    def incidence(self):
        x = np.zeros((len(self.rows), self.size))
        for row, (i, j) in enumerate(self.rows):
            x[row, self.left[i]], x[row, self.right[j]] = 1, -1
        return x

    def means(self):
        return np.array([r.slope_estimate for r in self.rows.values()])

    def sigma(self):
        if self.covariance is not None:
            return self.covariance
        return np.diag([r.variance for r in self.rows.values()])

    def connected(self, cell):
        i, j = cell
        return (i in self.left and j in self.right
                and self.component[self.left[i]] == self.component[self.right[j]])

    def contrast(self, cell):
        b = np.zeros(self.size)
        b[self.left[cell[0]]], b[self.right[cell[1]]] = 1, -1
        return b

    def variance(self, cell):
        if not self.connected(cell):
            return math.inf
        b = self.contrast(cell)
        return max(0., float(b @ self.inverse @ b))

    def dependencies(self, contrast, repeats):
        """Current estimate sources and cells whose first repeat could change it."""
        x = self.incidence()
        scores = x @ (self.inverse @ contrast)
        weights = scores * self.precision if self.precision.ndim == 1 else scores @ self.precision
        if self.free is not None:
            weights += (contrast - weights @ x) @ self.exact_map
        sources = {cell for cell, w in zip(self.rows, weights) if abs(w) > 1e-12}
        # Under correlated noise, an independent repeat can inform another
        # cell even when the original observation had zero GLS weight.
        innovations = {cell for cell, s in zip(self.rows, scores)
                       if self.covariance is not None and abs(s) > 1e-12}
        return sources | (innovations & repeats.keys()), innovations

    def update(self, batch, aggregate):
        """Add an independent batch in the existing estimable subspace."""
        b = self.contrast(batch.cell)
        u = self.inverse @ b
        denominator = batch.variance + b @ u
        self.theta += u * ((batch.slope_estimate - b @ self.theta) / denominator)
        self.inverse -= np.outer(u, u) / denominator
        self.laplacian += np.outer(b, b) / batch.variance
        self.rows[batch.cell] = aggregate
        self.precision = np.array([1 / r.variance for r in self.rows.values()])

    def diagnose(self, alpha):
        y = self.means()
        covariance = 1 / self.precision if self.precision.ndim == 1 else self.sigma()
        statistic, dof, p = _contrast_test(self.incidence(), y, covariance)
        # Retain the original observation-space residuals for localization.
        left = [self.left[i] for i, _ in self.rows]
        right = [self.right[j] for _, j in self.rows]
        r = y - (self.theta[left] - self.theta[right])
        variances = covariance if covariance.ndim == 1 else covariance.diagonal()
        # Residuals have covariance Sigma - X Cov(theta) X.T.
        residual_var = variances - (self.inverse[left, left] + self.inverse[right, right]
                                    - 2 * self.inverse[left, right])
        estimable = residual_var > 1e-12 * variances
        z = np.divide(abs(r), np.sqrt(np.maximum(0, residual_var)),
                      out=np.zeros_like(r), where=estimable)
        max_z = math.inf if math.isinf(statistic) else float(z.max(initial=0))
        return CycleDiagnostic(statistic, dof, p, max_z, p >= alpha, tuple(map(float, r)))


class BipartiteCalibrationGraph:
    """One active mean per cell, with versioned instrument and cell dependencies.

    Covariance rows follow first admission order. An aggregate overlapping an
    earlier unit is rejected whole because its novel trials cannot be separated.
    A full scan and the incremental index feed the same numerical estimator.
    Each observation checked at admission or rechecked for eligibility costs
    one verification operation. Exhaustion fails closed before the next check.
    """

    def __init__(self, observations: Iterable[CalibrationCellObservation] = (), *,
                 covariance=None, blanket: M13DependencyBlanket | None = None,
                 alpha: float = 0.01, incremental: bool = True,
                 verification_budget: int | None = None):
        if not 0 < alpha < 1 or (verification_budget is not None and
                                (type(verification_budget) is not int or verification_budget < 0)):
            raise ValueError("Invalid diagnostic threshold or verification budget")
        self.alpha = alpha
        self.blanket = blanket
        self.incremental = incremental
        self.verification_budget = verification_budget
        self.verification_ops = self.matrix_rebuilds = 0
        self._cells: dict[Cell, CalibrationCellObservation] = {}
        self._units: set[str] = set()
        self._archive: list[CalibrationCellObservation] = []
        self._covariance = None
        self._repeats = {}
        self._fit: _Fit | None = None
        self._checks = {}
        self._predictions = {}
        self._pooled_predictions: dict[Cell, set[str]] = {}
        # A missing coordinate denotes an entire instrument or family. A new
        # cell can change a pooled posterior before it has a cell node.
        self._posterior_dependents: dict[tuple[str | None, str | None], set[tuple[str, str]]] = {}
        self._superseded_posteriors: set[str] = set()
        for obs in observations:
            self._admit(obs, initial=True)
        if covariance is not None:
            self._covariance = _covariance(covariance, len(self._cells))

    def _verify(self, obs):
        if self.verification_budget is not None and self.verification_ops >= self.verification_budget:
            raise RuntimeError("Calibration verification budget exhausted")
        self.verification_ops += 1
        return (obs.verdict is EvidenceVerdict.VERIFIED and
                (self.blanket is None or self.blanket.is_eligible(obs.node, {obs.node: True})))

    @staticmethod
    def instrument_node(instrument_id: str, version: int) -> str:
        return f"fit/{instrument_id}/{version}"

    def _revoke(self, node):
        if self.blanket is not None:
            self.blanket.quarantine(node, {})

    def quarantine_cell(self, cell: Cell) -> None:
        """Retire the current measurement and every estimate indexed under it."""
        row = self._cells[cell]
        if self.blanket is None:
            self.blanket = M13DependencyBlanket()
        self._revoke(row.node)
        for prediction, posterior_id in self._posterior_dependents.pop(cell, ()):
            self._revoke(prediction)
            self._revoke(posterior_id)

    def _active(self):
        if self.incremental:
            if self.blanket is None:
                return self._cells
            return {c: r for c, r in self._cells.items() if self._verify(r)}
        rows = {}
        for r in self._archive:
            if self._verify(r) and r.version == self._cells[r.cell].version:
                rows[r.cell] = _combine(rows[r.cell], r) if r.cell in rows else r
        return {c: rows[c] for c in self._cells if c in rows}

    @property
    def observations(self) -> tuple[CalibrationCellObservation, ...]:
        return tuple(self._active().values())

    def _inputs(self, rows):
        """Condition on independent repeats after removing revoked sources.

        The innovation of a repeated cell is correlated with the errors in
        other means. Combining only that cell loses information. Conditioning
        before filtering could leak a revoked measurement into another cell.
        """
        if self._covariance is None:
            return rows, None
        order = {c: i for i, c in enumerate(self._cells)}
        idx = [order[c] for c in rows]
        cov = self._covariance[np.ix_(idx, idx)]
        y = np.array([self._repeats[c][0].slope_estimate if c in self._repeats
                      else r.slope_estimate for c, r in rows.items()], dtype=float)
        for k, c in enumerate(rows):
            if c in self._repeats:
                repeat = self._repeats[c][1]
                variance = cov[k, k] + repeat.variance
                if variance > 0:
                    column = cov[:, k]
                    y += column * ((repeat.slope_estimate - y[k]) / variance)
                    cov -= np.outer(column, column) / variance
        means = {c: replace(r, slope_estimate=float(y[k]),
                            trial_variance=max(0., float(cov[k, k])) * r.n_trials)
                 for k, (c, r) in enumerate(rows.items())}
        return means, cov

    def _snapshot(self):
        active = self._active()
        rows = {c: r for c, r in active.items() if not r.is_local_override}
        if not self.incremental or self._fit is None or rows.keys() != self._fit.rows.keys():
            self._fit = _Fit(*self._inputs(rows))
            self.matrix_rebuilds += 1
        return self._fit, active

    def add_observation(self, obs: CalibrationCellObservation) -> bool:
        """Admit a fresh verified batch, testing a new cell against prior cycles.

        A fault confined to an unseen cell is invisible to all earlier cycles.
        A disagreeing local check can isolate that cell once the rest of its
        component has independent cycle support. Initial evidence is fitted
        jointly to avoid assigning a cycle fault to the last row by ordering.
        """
        return self._admit(obs, initial=False)

    def _admit(self, obs, *, initial):
        cell = obs.cell
        old = self._cells.get(cell)
        if (not self._verify(obs) or self._units.intersection(obs.measurement_unit_ids)
                or (old is not None and obs.version < old.version)):
            return False
        if self.blanket is not None:
            node = self.instrument_node(obs.instrument_id, obs.version)
            if not all(self.blanket.is_eligible(k, {k: True}) for k in (obs.instrument_id, node)):
                return False
            self.blanket.add_dependency(obs.instrument_id, node)
            self.blanket.add_dependency(node, obs.node)
        replacing = old is not None and obs.version > old.version
        if not initial and old is None and not obs.is_local_override:
            fit, _ = self._snapshot()
            if fit.connected(cell):
                diagnostic = self._diagnostic(fit, cell)
                if diagnostic.dof and diagnostic.additivity_consistent:
                    error = obs.slope_estimate - fit.contrast(cell) @ fit.theta
                    variance = obs.variance + fit.variance(cell)
                    z = abs(error) / math.sqrt(variance) if variance else (
                        math.inf if abs(error) > 1e-12 else 0.)
                    p = float(chi2.sf(z * z, 1))
                    if p < self.alpha:
                        obs = replace(obs, is_local_override=True)
                        self._checks[cell] = (z, p)
        aggregate = obs if old is None or replacing else _combine(old, obs)
        # A repeat or a new pool member supersedes prior decisions. Preserve
        # independent uses of the original measurement itself.
        affected = self._posterior_dependents.pop(cell, set())
        # Repeats are covered by the precise cell scopes. Wildcards catch
        # additions and new epochs that can change the component topology.
        if (old is None or replacing) and not aggregate.is_local_override:
            for scope in ((cell[0], None), (None, cell[1])):
                affected.update(self._posterior_dependents.pop(scope, ()))
        # An unchanged isolated override still supports the old point estimate.
        # Its uncertainty certificate expires even on a same-value repeat.
        unchanged_override = (old is not None and old.is_local_override and not replacing
                              and old.slope_estimate == aggregate.slope_estimate)
        if unchanged_override:
            self._posterior_dependents[cell] = affected
        retiring = self._pooled_predictions.pop(cell, set()) if aggregate.is_local_override else set()
        for prediction, posterior_id in sorted(affected):
            if self.blanket is not None and self.blanket.is_eligible(posterior_id, {posterior_id: True}):
                self._superseded_posteriors.add(posterior_id)
            self._revoke(posterior_id)
            if not unchanged_override:
                retiring.add(prediction)
        for prediction in sorted(retiring):
            self._revoke(prediction)
        if replacing:
            self._revoke(old.node)
            self._checks.pop(cell, None)
        if self._covariance is not None:
            # A newly purchased batch is independent of the existing means.
            if old is None:
                self._covariance = np.pad(self._covariance, ((0, 1), (0, 1)))
                self._covariance[-1, -1] = obs.variance
            elif replacing:
                k = list(self._cells).index(cell)
                self._covariance[k, :] = self._covariance[:, k] = 0.
                self._covariance[k, k] = obs.variance
                self._repeats.pop(cell, None)
            elif cell in self._repeats:
                base, repeat = self._repeats[cell]
                self._repeats[cell] = base, _combine(repeat, obs)
            else:
                self._repeats[cell] = old, obs
        self._cells[cell] = aggregate
        self._units.update(obs.measurement_unit_ids)
        self._archive.append(obs)
        if (self.incremental and self._fit is not None and self._fit.connected(cell)
                and not replacing and not aggregate.is_local_override and obs.variance > 0
                and self._fit.precision.ndim == 1):
            self._fit.update(obs, aggregate)
        else:
            self._fit = None
        return True

    @property
    def incidence_matrix(self):
        return self._snapshot()[0].incidence()

    @property
    def laplacian(self):
        return self._snapshot()[0].laplacian.copy()

    @property
    def laplacian_pinv(self):
        """GLS covariance in parameter space, constrained for noiseless modes."""
        return self._snapshot()[0].inverse.copy()

    @property
    def theta_hat(self):
        return self._snapshot()[0].theta.copy()

    def contrast(self, instrument_id, family_id):
        return self._snapshot()[0].contrast((instrument_id, family_id))

    def variance(self, instrument_id, family_id):
        """Unregularized resistance, infinite across connected components."""
        return self._snapshot()[0].variance((instrument_id, family_id))

    def diagnose_cycles(self, *, alpha: float | None = None) -> CycleDiagnostic:
        level = self.alpha if alpha is None else alpha
        if not 0 < level < 1:
            raise ValueError("Invalid significance level")
        return self._snapshot()[0].diagnose(level)

    def _diagnostic(self, fit, cell):
        # A defective disconnected component must not disable clean predictions.
        if len(set(fit.component)) == 1:
            return fit.diagnose(self.alpha)
        rows = {c: self._cells[c] for c in fit.rows if fit.connected((cell[0], c[1]))}
        self.matrix_rebuilds += 1
        return _Fit(*self._inputs(rows)).diagnose(self.alpha)

    def _conditioning_cells(self, fit, sources):
        """Recover dependencies that exact repeats can erase from the fitted covariance."""
        if not self._repeats:
            return set()
        # Follow the original covariance, including links across components.
        # Only active rows participated in conditioning.
        order = {cell: k for k, cell in enumerate(self._cells)}
        coupled = set(sources)
        pending = list(coupled)
        while pending:
            row = self._covariance[order[pending.pop()]]
            for cell in fit.rows.keys() - coupled:
                if row[order[cell]] != 0:
                    coupled.add(cell)
                    pending.append(cell)
        return coupled if not coupled.isdisjoint(self._repeats) else set()

    def _track(self, posterior, model_family, rows, covariance=None, *, component=None):
        """Bind an immutable posterior to its evidence, including same-epoch repeats."""
        cell = posterior.instrument_id, posterior.family_id
        order = sorted(range(len(rows)), key=lambda k: rows[k].cell)
        evidence = [rows[k] for k in order]
        revisions = [(r.cell, r.version, r.n_trials, float(r.slope_estimate).hex(),
                      float(r.variance).hex(), sorted(r.measurement_unit_ids), r.is_local_override)
                     for r in evidence]
        # Distinguish a newly connected tree from a previously superseded
        # tree even when the contributing estimates happen to be identical.
        topology = {r.cell for r in evidence}
        if component is not None:
            topology.update(component)
        epochs = [(c, self._cells[c].version) for c in sorted(topology)]
        sigma = ([r.variance for r in evidence] if covariance is None
                 else covariance[np.ix_(order, order)].tolist())
        posterior_id = "posterior/" + canonical_json_hash([
            model_family.value, cell, posterior.source, epochs, revisions,
            canonical_json_hash(sigma, length=64), not posterior.negative_transfer_flagged, "v2",
        ], length=64)
        # Removing a pool member can restore an earlier evidence set. A new
        # fit gets a fresh revision only after graph-driven supersession,
        # never to bypass a direct quarantine of the estimate.
        while posterior_id in self._superseded_posteriors:
            posterior_id = "posterior/" + canonical_json_hash([posterior_id, "reissue"], length=64)
        posterior = replace(posterior, posterior_id=posterior_id)
        if not posterior.identifiable:
            self._predictions.pop(cell, None)
            return posterior
        key = "prediction/" + canonical_json_hash([cell, posterior_id], length=64)
        self._predictions[cell] = key
        if self.blanket is not None:
            if posterior.source != "local_only":
                self._pooled_predictions.setdefault(cell, set()).add(key)
            for r in evidence:
                self.blanket.add_dependency(r.node, key)
            self.blanket.add_dependency(key, posterior_id)
        # Standalone graphs can also quarantine a cell after issuing estimates.
        scopes = {cell, *topology}
        if posterior.source == "direct_pool":
            scopes.add((cell[0], None))
        elif component is not None:
            # New members can close a first cycle even in a tree.
            for i, j in topology:
                scopes.update(((i, None), (None, j)))
        for scope in scopes:
            self._posterior_dependents.setdefault(scope, set()).add((key, posterior_id))
        return posterior

    def prediction_node(self, instrument_id, family_id):
        """Dependency ID for the last issued estimate, for binding a decoder."""
        return self._predictions[instrument_id, family_id]

    def posterior(self, instrument_id: str, family_id: str, *,
                  model_family=SensorModelFamily.ADDITIVE_CROSSED,
                  partial_pool: bool = False) -> CellPosterior:
        cell = instrument_id, family_id
        model_family = SensorModelFamily(model_family)
        fit, active = self._snapshot()
        local = active.get(cell)
        unknown = CellPosterior(*cell, 0., math.inf, False, "unidentified")
        if local is None and cell in self._cells:
            return self._track(replace(unknown, negative_transfer_flagged=True), model_family, [])
        if local is not None and self._covariance is not None:
            local = self._inputs({cell: local})[0][cell]
        if local and (local.is_local_override or model_family == SensorModelFamily.NONLINEAR_DRIFTING):
            z, p = self._checks.get(cell, (None, None))
            result = CellPosterior(*cell, local.slope_estimate, local.variance, True,
                                   "local_only", z, p, local.is_local_override)
            return self._track(result, model_family, [local])
        if model_family == SensorModelFamily.NONLINEAR_DRIFTING:
            return self._track(unknown, model_family, [])
        if model_family == SensorModelFamily.SHARED_GAIN:
            rows, cov = self._inputs({c: active[c] for c in fit.rows if c[0] == instrument_id})
            pool = list(rows.values())
            if not pool:
                return self._track(unknown, model_family, [])
            if cov is None:
                cov = np.diag([r.variance for r in pool])
            # Minimum-variance constant fit, including exact linear constraints.
            ones = np.ones(len(pool))
            y = np.array([r.slope_estimate for r in pool])
            q, _, p = _contrast_test(ones[:, None], y, cov)
            if p < self.alpha:
                conflict = CellPosterior(*cell, 0., math.inf, False, "conflicting_shared_gain",
                                         math.sqrt(q), float(p), True)
                return self._track(conflict, model_family, pool, cov)
            precision = _pinv(cov)
            weights = ones - cov @ (precision @ ones)
            if np.linalg.norm(weights) < 1e-10:
                weights = precision @ ones
            weights /= weights.sum()
            result = CellPosterior(*cell, float(weights @ y), max(0., float(weights @ cov @ weights)),
                                   True, "direct_pool")
            return self._track(result, model_family, pool, cov)
        if not fit.connected(cell):
            return self._track(unknown, model_family, [])
        diag = self._diagnostic(fit, cell)
        bad = not diag.additivity_consistent
        c = fit.contrast(cell)
        mean, var = float(c @ fit.theta), fit.variance(cell)
        source = "gls_crossed"
        if local and (partial_pool or bad):
            local_var = local.variance
            if partial_pool:
                # GLS already used the local datum. Its residual is orthogonal
                # to the fit, so shrink only the excess residual variance.
                delta = local.slope_estimate - mean
                noise = max(0., local_var - var)
                weight = max(0., 1 - noise / delta**2) if delta else 0.
                mean, var, source = mean + weight * delta, var + weight**2 * noise, "partial_pool"
            else:
                mean, var, source = local.slope_estimate, local_var, "local_only"
        elif bad:
            # No local estimate exists. Report the flagged overdispersed
            # prediction for planning a check, never as a certified calibration.
            var = var * max(1., diag.chi2_stat / diag.dof) if math.isfinite(diag.chi2_stat) else math.inf
            source = "partial_pool"
        result = CellPosterior(*cell, float(mean), float(var), True, source,
                               diag.max_abs_z, diag.p_value, bad)
        # Every cell in a cyclic component supplies the diagnostic, even with
        # zero GLS weight. A tree keeps independent edges separate until a
        # repeat conditions the component.
        participating, innovations = (({cell}, set()) if source == "local_only"
                                      else fit.dependencies(c, self._repeats))
        component = {c for c in fit.rows if fit.connected((instrument_id, c[1]))}
        vertices = fit.component.count(fit.component[fit.left[instrument_id]])
        if len(component) >= vertices:
            participating.update(component)
        participating.update(self._conditioning_cells(fit, component | participating))
        rows = list(fit.rows.values())
        idx = [k for k, r in enumerate(rows) if r.cell in participating]
        covariance = None if fit.covariance is None else fit.covariance[np.ix_(idx, idx)]
        return self._track(result, model_family, [rows[k] for k in idx], covariance,
                           component=component | innovations)

    def partial_pool_cell(self, instrument_id, family_id):
        return self.posterior(instrument_id, family_id, partial_pool=True)


def expected_binary_regret(gap: float, variance: float) -> float:
    """Gaussian probability of reversing a contrast times the loss of reversing it."""
    if not math.isfinite(gap) or not math.isfinite(variance) or variance < 0:
        raise ValueError("Invalid action contrast or variance")
    return abs(gap) * float(ndtr(-abs(gap) / math.sqrt(variance))) if variance else 0.0


def expected_multi_action_regret(gaps, standard_errors) -> float:
    """Pairwise upper bound against the optimal action, allowing correlated errors."""
    terms = []
    for gap, error in zip(gaps, standard_errors, strict=True):
        if gap < 0 or error < 0 or not math.isfinite(gap) or not math.isfinite(error):
            raise ValueError("Expected nonnegative finite gaps and standard errors")
        if error:
            terms.append(gap * float(ndtr(-gap / error)))
    return math.fsum(terms)


@dataclass(frozen=True)
class PredictiveRegret:
    regret: float
    near_zero_mass: float
    high_uncertainty: bool


@lru_cache(maxsize=16)
def _normal_quadrature(nodes):
    points, weights = np.polynomial.hermite.hermgauss(nodes)
    return ndtr(points * math.sqrt(2)), weights / math.sqrt(math.pi)


def _bounded_gains(mean, sd, floor, nodes):
    """Split at both floors so the quadrature never straddles a sign jump."""
    if not sd:
        return np.array([math.copysign(max(abs(mean), floor), mean)]), np.ones(1)
    # Transform the Hermite normal nodes through the conditional CDF on each
    # tail. The remaining probability on either side sits exactly at its floor.
    quantiles, weights = _normal_quadrature(nodes)
    signs = np.array([[-1.0], [1.0]])
    tails = ndtr((signs * mean - floor) / sd)
    centers = ndtr(signs * mean / sd) - tails
    p = np.clip(tails * quantiles, np.finfo(float).tiny, np.nextafter(1.0, 0.0))
    gains = signs * np.maximum(floor, signs * mean - sd * ndtri(p))
    return (np.r_[gains.ravel(), (-floor, floor)],
            np.r_[(tails * weights).ravel(), centers.ravel()])


def _fixed_signal_regret(mean, sd, floor, signal, thresholds, losses):
    """Integrate the piecewise constant loss of a fixed numerator exactly."""
    crossings = {signal / float(t) for t in thresholds if t != 0}
    cuts = sorted({-math.inf, -floor, 0., floor, math.inf}
                  | {d for d in crossings if math.isfinite(d) and abs(d) > floor})
    terms = []
    for lo, hi in zip(cuts, cuts[1:]):
        if hi == 0. or lo == 0.:
            gain = -floor if hi == 0. else floor
        elif math.isinf(lo):
            gain = 2 * hi
        elif math.isinf(hi):
            gain = 2 * lo
        else:
            gain = lo / 2 + hi / 2
        loss = losses[np.searchsorted(thresholds, signal / gain, side="right")]
        a, b = (lo - mean) / sd, (hi - mean) / sd
        # Reflect right tails to avoid subtracting two numbers close to one.
        mass = ndtr(-a) - ndtr(-b) if a > 0 else ndtr(b) - ndtr(a)
        terms.append(loss * mass)
    return math.fsum(terms)


def posterior_predictive_regret_from_slope(
    mean: float, variance: float, *, signal: float, thresholds, utilities,
    noise_variance: float = 0.0, gain_floor: float = 0.05, mass_limit: float = 0.05,
    nodes: int = 64,
) -> PredictiveRegret:
    """Integrate decision loss for a threshold policy on (Y0 - Y1) / d.

    Utilities are for successive intervals of the decoded contrast, left to right.
    A fixed observed difference uses signal=Y0-Y1 and zero noise variance. For
    planning, pass its mean and independent difference variance (2 sigma squared).
    Integrate the numerator analytically conditional on each signed, bounded
    gain. The warning includes sign reversals as well as mass inside the floor.
    """
    t, u = np.asarray(thresholds, dtype=float), np.asarray(utilities, dtype=float)
    if (not all(map(math.isfinite, (mean, variance, signal, noise_variance, gain_floor)))
            or variance < 0 or noise_variance < 0 or gain_floor <= 0
            or not 0 <= mass_limit <= 1 or type(nodes) is not int or not 1 <= nodes <= 256
            or t.ndim != 1 or u.shape != (len(t) + 1,) or not np.isfinite(t).all()
            or not np.isfinite(u).all() or np.any(t[1:] <= t[:-1])):
        raise ValueError("Invalid slope distribution, decision intervals or quadrature")
    if variance:
        sd = math.sqrt(variance)
        unsafe = float(ndtr((gain_floor - abs(mean)) / sd))
        near_zero = unsafe - float(ndtr((-gain_floor - abs(mean)) / sd))
    else:
        unsafe = near_zero = float(abs(mean) < gain_floor)

    losses = u.max() - u
    if not noise_variance and variance:
        regret = _fixed_signal_regret(mean, sd, gain_floor, signal, t, losses)
        return PredictiveRegret(regret, near_zero, unsafe > mass_limit)
    d, weights = _bounded_gains(mean, math.sqrt(variance), gain_floor, nodes)
    if noise_variance:
        # Multiplying by |d| avoids ever forming an unbounded Gaussian ratio.
        margins = abs(d[:, None]) * t - np.sign(d[:, None]) * signal
        cdf = ndtr(margins / math.sqrt(noise_variance))
        probabilities = np.diff(cdf, axis=1, prepend=0.0, append=1.0)
        conditional = probabilities @ losses
    else:
        conditional = losses[np.searchsorted(t, signal / d, side="right")]
    return PredictiveRegret(float(weights @ conditional), near_zero, unsafe > mass_limit)


expected_decision_regret = expected_multi_action_regret
posterior_predictive_decision_regret = posterior_predictive_regret_from_slope


class LaplacianExperimentPlanner:
    """Price independent slope trials using the same active GLS fit as inference.

    The prior is the fallback risk scale for an unidentifiable contrast. A
    bridging experiment can be ignored if even its new resistance is larger.
    Hypothetical experiments never admit evidence or charge physical reads.
    """

    def __init__(self, graph: BipartiteCalibrationGraph, *, prior_variance: float = 1.):
        if not math.isfinite(prior_variance) or prior_variance < 0:
            raise ValueError("Invalid prior variance")
        self.graph = graph
        self.prior_variance = prior_variance
        self._bridge_rebuilds = 0

    @property
    def verification_ops(self):
        return self.graph.verification_ops

    @property
    def matrix_rebuilds(self):
        return self.graph.matrix_rebuilds + self._bridge_rebuilds

    def _reductions(self, fit, local, targets, edge, trial_variance):
        if not math.isfinite(trial_variance) or trial_variance <= 0:
            raise ValueError("Expected positive experimental slope variance")
        # A local override neither lends nor borrows crossed precision.
        if edge in local:
            v = local[edge]
            return {t: v * v / (v + trial_variance) if t == edge else 0. for t in targets}
        changes = self._crossed_reductions(fit, targets, edge, trial_variance)
        for t in local.keys() & changes.keys():
            changes[t] = 0.
        return changes

    def _crossed_reductions(self, fit, targets, edge, trial_variance):
        if fit.connected(edge):
            b = fit.contrast(edge)
            u = fit.inverse @ b
            denominator = trial_variance + b @ u
            return {t: float((fit.contrast(t) @ u)**2 / denominator)
                    if fit.connected(t) else 0. for t in targets}

        # Append unseen vertices as isolated components, then join exactly
        # two components. Old within-component resistances cannot change.
        left, right = fit.left.copy(), fit.right.copy()
        components = fit.component.copy()
        for vertices, key in zip((left, right), edge):
            if key not in vertices:
                vertices[key] = len(components)
                components.append(len(components))
        n = len(components)
        added = n - fit.size
        b = np.zeros(n)
        b[left[edge[0]]], b[right[edge[1]]] = 1, -1
        joined = {components[left[edge[0]]], components[right[edge[1]]]}
        updated = np.pad(fit.laplacian, ((0, added), (0, added))) + np.outer(b, b) / trial_variance
        if fit.free is None:
            inverse = _pinv(updated)
        else:
            free = np.pad(fit.free, ((0, added), (0, added)))
            if added:
                free[-added:, -added:] = np.eye(added)
            inverse = free @ _pinv(free.T @ updated @ free) @ free.T
        self._bridge_rebuilds += 1
        reductions = dict.fromkeys(targets, 0.)
        for i, j in targets:
            if i in left and j in right and {components[left[i]], components[right[j]]} == joined:
                c = np.zeros(n)
                c[left[i]], c[right[j]] = 1, -1
                reductions[i, j] = max(0., self.prior_variance - float(c @ inverse @ c))
        return reductions

    def variance_reduction(self, target: Cell, edge: Cell, trial_variance: float) -> float:
        fit, active = self.graph._snapshot()
        local = {c: r.variance for c, r in active.items() if r.is_local_override}
        return self._reductions(fit, local, [target], edge, trial_variance)[target]

    def rank(self, candidates: Mapping[Cell, tuple[float, float]],
             future_weights: Mapping[Cell, float], regret: Callable[[Cell, float], float],
             *, explore_budget: float, explore_spent: float = 0) -> tuple[AcquisitionCandidate, ...]:
        """Rank feasible (trial variance, price) offers, preserving the null action."""
        fit, active = self.graph._snapshot()
        local = {c: r.variance for c, r in active.items() if r.is_local_override}
        revoked = self.graph._cells.keys() - active.keys()
        before = {}
        for cell, weight in future_weights.items():
            if not math.isfinite(weight) or weight < 0:
                raise ValueError("Invalid future task weight")
            if cell in revoked:
                continue
            v = local.get(cell, fit.variance(cell) if fit.connected(cell) else self.prior_variance)
            before[cell] = v, regret(cell, v)
        ranked = [AcquisitionCandidate(None, 0., 0., 0., {})]
        for edge, (variance, cost) in candidates.items():
            if edge in revoked or not within_explore_budget(explore_spent, cost, explore_budget):
                continue
            changes = self._reductions(fit, local, before, edge, variance)
            benefit = math.fsum(future_weights[c] * (risk - regret(c, max(0., v - changes[c])))
                                for c, (v, risk) in before.items())
            if not math.isfinite(benefit):
                raise ValueError("Nonfinite expected regret reduction")
            ranked.append(AcquisitionCandidate(edge, variance, cost, benefit - cost, changes))
        return tuple(sorted(ranked, key=lambda offer: -offer.value))

    def select(self, *args, **kwargs) -> AcquisitionCandidate:
        return self.rank(*args, **kwargs)[0]
