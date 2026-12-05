"""Deterministic scientific microworlds for CAD-RSI 1-Week Minimal Kill-Gate.

Implements 3 deterministic physics/ecology microworlds:
  - world_a_dynamics: Nonlinear damped/driven oscillator dynamics (x, v, t -> a)
  - world_b_eos: Equation of state / intermolecular interactions (V, T -> P)
  - world_c_growth: Population growth, saturation, Allee & forcing (x, t -> dx/dt)

Round 2 Hardening:
  - Strict fit_call_count accounting + reset_fit_counter() on Microworld.
  - ZERO fit_mechanism calls inside eval_constraint_violation (pure forward / ref_y).
  - Genuine label-blind dynamic composition via compose_mechanism_from_primitives();
    base_candidate_library() strictly excludes Gate C 3-primitive unseen targets.
  - Gate A anonymous structural descriptions and evaluator-only novelty/truth helpers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
from typing import Callable

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from cad_rsi.types import (
    FittedHypothesis,
    GateMode,
    MechanismSpec,
    PriorContract,
    PriorQuality,
    ScopeRegion,
)

TWO_PI = float(2.0 * np.pi)


def _as_2d(X: np.ndarray, n_features: int) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.size == 0:
        return arr.reshape(0, n_features)
    if arr.ndim == 1:
        if arr.shape[0] != n_features:
            raise ValueError(f"Expected {n_features} features, got shape {arr.shape}")
        return arr.reshape(1, n_features)
    if arr.ndim != 2 or arr.shape[1] != n_features:
        raise ValueError(f"Expected shape (n, {n_features}), got {arr.shape}")
    return arr


def _bic(n: int, k: int, mse: float) -> float:
    if n <= 0:
        return 1e6
    safe_mse = max(float(mse), 1e-12)
    return float(n * np.log(safe_mse) + k * np.log(max(n, 2)))


def minimize_null_ramp(
    design: np.ndarray,
    y: np.ndarray,
    param_bounds: tuple[tuple[float, float], ...],
    center: float,
    start: float,
    width: float,
) -> np.ndarray:
    """Globally minimize the sum of clipped absolute-residual ramps on a box.

    Each ramp changes slope on four hyperplanes. On each polytope cut out by
    these planes and the parameter box the sum is affine, so some vertex is a
    global minimizer. All shipped prior references have one or two linear
    coefficients. Including the box faces also covers rank-deficient designs.
    """
    design = np.asarray(design, dtype=np.longdouble)
    target = np.asarray(y, dtype=np.longdouble).ravel() - center
    bounds = np.asarray(param_bounds, dtype=np.longdouble)
    if design.ndim != 2 or design.shape[0] != target.size or design.shape[1] not in (1, 2):
        raise ValueError("Batch null minimization requires one or two linear coefficients.")
    dim = design.shape[1]
    if bounds.shape != (dim, 2) or np.any(bounds[:, 0] > bounds[:, 1]):
        raise ValueError("Each coefficient needs an ordered pair of bounds.")
    if (not np.isfinite(design).all() or not np.isfinite(target).all()
            or not np.isfinite(bounds).all() or not np.isfinite([start, width]).all()
            or start < 0 or width <= 0):
        raise ValueError("The bounded ramp fit needs finite data, start >= 0 and width > 0.")

    # Each boundary is normal @ theta = rhs. Add both box faces per axis.
    offsets = np.array([-(start + width), -start, start, start + width])
    normals = np.vstack([np.repeat(design, 4, axis=0), np.repeat(np.eye(dim), 2, axis=0)])
    rhs = np.concatenate([(target[:, None] + offsets).ravel(), bounds.ravel()])
    if dim == 1:
        nonzero = normals[:, 0] != 0
        vertices = (rhs[nonzero] / normals[nonzero, 0])[:, None]
    else:
        i, j = np.triu_indices(len(rhs), k=1)
        a, b = normals.T
        det = a[i] * b[j] - a[j] * b[i]
        nonparallel = det != 0
        i, j, det = i[nonparallel], j[nonparallel], det[nonparallel]
        vertices = np.column_stack([
            (rhs[i] * b[j] - rhs[j] * b[i]) / det,
            (a[i] * rhs[j] - a[j] * rhs[i]) / det,
        ])
    # Clipping keeps boundary vertices affected by roundoff. Exterior
    # intersections merely supply additional feasible candidates.
    vertices = np.clip(vertices, bounds[:, 0], bounds[:, 1])
    residuals = target[:, None] - design @ vertices.T
    scores = np.clip((np.abs(residuals) - start) / width, 0.0, 1.0).sum(axis=0)
    return np.asarray(vertices[np.argmin(scores)], dtype=float)


_VALID_FIT_LOSSES = ("l2", "huber")


def _validate_fit_loss(fit_loss: str) -> str:
    if fit_loss not in _VALID_FIT_LOSSES:
        raise ValueError(f"Invalid fit_loss '{fit_loss}'. Must be one of {_VALID_FIT_LOSSES}.")
    return fit_loss


def _huber_objective(r: np.ndarray, f_scale: float) -> float:
    abs_r = np.abs(r)
    quad_mask = abs_r <= f_scale
    loss = np.where(quad_mask, 0.5 * (r * r), f_scale * (abs_r - 0.5 * f_scale))
    return float(np.mean(loss))


def _non_oracle_huber_delta(r_0: np.ndarray, y_mad: float, n: int, k: int) -> float:
    """Non-oracle residual scale rule: estimates sigma_hat purely from MAD of Stage-1 residuals."""
    if n > k + 1:
        mad_r = 1.4826 * float(np.median(np.abs(r_0 - np.median(r_0))))
        sigma_hat = float(np.clip(mad_r, max(0.05, 0.02 * y_mad), max(0.50, 0.35 * y_mad)))
    else:
        sigma_hat = max(0.15, 0.15 * y_mad)
    delta = 1.345 * sigma_hat
    return max(delta, 0.25) if n < k else delta


def _bounded_linear_fit_huber(
    design: np.ndarray,
    y: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
    ridge: float = 1e-6,
) -> tuple[tuple[float, ...], float, float]:
    """Two-stage non-oracle bounded Huber linear fit with exact analytical Jacobian."""
    n, k = design.shape
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    if n == 0:
        mid = tuple(float(0.5 * (lo + hi)) for lo, hi in bounds)
        return mid, 1e6, 1e6

    eff_ridge = max(ridge, 1e-2) if n < k else ridge
    mid = 0.5 * (lb + ub)
    if eff_ridge > 0.0:
        sqrt_r = np.sqrt(eff_ridge)
        A_aug = np.vstack([design, sqrt_r * np.eye(k, dtype=float)])
        y_aug = np.concatenate([y, sqrt_r * mid])
    else:
        A_aug = design
        y_aug = y

    def resid(p: np.ndarray) -> np.ndarray:
        return A_aug @ p - y_aug

    def jac(_: np.ndarray) -> np.ndarray:
        return A_aug.copy()

    y_mad = 1.4826 * float(np.median(np.abs(y - np.median(y))))
    f_scale_0 = max(0.5 * y_mad, 0.15)
    res0 = least_squares(
        resid,
        x0=mid,
        jac=jac,
        bounds=(lb, ub),
        method="trf",
        loss="huber",
        f_scale=f_scale_0,
        max_nfev=60,
        ftol=1e-6,
        xtol=1e-6,
    )
    theta_0 = np.clip(res0.x, lb, ub)
    r_0 = y - design @ theta_0
    delta = _non_oracle_huber_delta(r_0, y_mad, n, k)

    res = least_squares(
        resid,
        x0=theta_0,
        jac=jac,
        bounds=(lb, ub),
        method="trf",
        loss="huber",
        f_scale=delta,
        max_nfev=60,
        ftol=1e-6,
        xtol=1e-6,
    )
    theta = np.clip(res.x, lb, ub)
    pred = design @ theta
    mse = float(np.mean((y - pred) ** 2))
    return tuple(float(v) for v in theta), mse, _bic(n, k, mse)


def _bounded_nonlinear_fit_huber(
    eval_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
    x0_candidates: list[np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[tuple[float, ...], float, float]:
    """Two-stage non-oracle bounded Huber nonlinear fit with Huber warm-start selection."""
    n = len(y)
    k = len(bounds)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    if n == 0:
        mid = tuple(float(0.5 * (lo + hi)) for lo, hi in bounds)
        return mid, 1e6, 1e6

    mid = 0.5 * (lb + ub)
    starts: list[np.ndarray] = [mid]
    if x0_candidates:
        for cand in x0_candidates:
            starts.append(np.clip(np.asarray(cand, dtype=float), lb + 1e-9, ub - 1e-9))
    if rng is not None and len(starts) < 2:
        starts.append(rng.uniform(lb + 0.1 * (ub - lb), ub - 0.1 * (ub - lb)))

    y_mad = 1.4826 * float(np.median(np.abs(y - np.median(y))))
    f_scale_0 = max(0.25 * y_mad, 0.15)
    best_x0 = starts[0]
    best_init_obj = float("inf")
    for s in starts:
        r = eval_fn(s, X) - y
        obj_s = _huber_objective(r, f_scale_0)
        if np.isfinite(obj_s) and obj_s < best_init_obj:
            best_init_obj = obj_s
            best_x0 = s

    small_sample = n < k
    sqrt_r = np.sqrt(1e-2) if small_sample else 0.0

    def resid(p: np.ndarray) -> np.ndarray:
        r = eval_fn(p, X) - y
        if small_sample:
            return np.concatenate([r, sqrt_r * (p - mid)])
        return r

    res0 = least_squares(
        resid,
        x0=best_x0,
        bounds=(lb, ub),
        method="trf",
        loss="huber",
        f_scale=f_scale_0,
        max_nfev=40,
        ftol=1e-5,
        xtol=1e-5,
    )
    theta_0 = np.clip(res0.x, lb, ub)
    r_0 = y - eval_fn(theta_0, X)
    delta = _non_oracle_huber_delta(r_0, y_mad, n, k)

    res = least_squares(
        resid,
        x0=theta_0,
        bounds=(lb, ub),
        method="trf",
        loss="huber",
        f_scale=delta,
        max_nfev=60,
        ftol=1e-6,
        xtol=1e-6,
    )
    theta = np.clip(res.x, lb, ub)
    pred = eval_fn(theta, X)
    mse = float(np.mean((y - pred) ** 2))
    return tuple(float(v) for v in theta), mse, _bic(n, k, mse)


def _bounded_linear_fit(
    design: np.ndarray,
    y: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
    ridge: float = 1e-6,
) -> tuple[tuple[float, ...], float, float]:
    """Globally optimal bounded linear least squares with small-sample ridge guard."""
    n, k = design.shape
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    if n == 0:
        mid = tuple(float(0.5 * (lo + hi)) for lo, hi in bounds)
        return mid, 1e6, 1e6

    eff_ridge = max(ridge, 1e-2) if n < k else ridge
    mid = 0.5 * (lb + ub)
    if eff_ridge > 0.0:
        sqrt_r = np.sqrt(eff_ridge)
        A_aug = np.vstack([design, sqrt_r * np.eye(k, dtype=float)])
        y_aug = np.concatenate([y, sqrt_r * mid])
    else:
        A_aug = design
        y_aug = y

    res = lsq_linear(A_aug, y_aug, bounds=(lb, ub), method="trf", lsmr_tol="auto", max_iter=100)
    theta = np.clip(res.x, lb, ub)
    pred = design @ theta
    mse = float(np.mean((y - pred) ** 2))
    return tuple(float(v) for v in theta), mse, _bic(n, k, mse)


def _bounded_nonlinear_fit(
    eval_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    bounds: tuple[tuple[float, float], ...],
    x0_candidates: list[np.ndarray] | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[tuple[float, ...], float, float]:
    """Fast bounded nonlinear least squares with coarse warm-start and max_nfev=60."""
    n = len(y)
    k = len(bounds)
    lb = np.array([b[0] for b in bounds], dtype=float)
    ub = np.array([b[1] for b in bounds], dtype=float)
    if n == 0:
        mid = tuple(float(0.5 * (lo + hi)) for lo, hi in bounds)
        return mid, 1e6, 1e6

    mid = 0.5 * (lb + ub)
    starts: list[np.ndarray] = []
    if x0_candidates:
        for cand in x0_candidates:
            starts.append(np.clip(np.asarray(cand, dtype=float), lb + 1e-9, ub - 1e-9))
    else:
        starts.append(mid)
    if rng is not None and len(starts) < 2:
        starts.append(rng.uniform(lb + 0.1 * (ub - lb), ub - 0.1 * (ub - lb)))

    best_x0 = starts[0]
    best_init_mse = float("inf")
    for s in starts:
        r = eval_fn(s, X) - y
        mse_s = float(np.mean(r * r))
        if np.isfinite(mse_s) and mse_s < best_init_mse:
            best_init_mse = mse_s
            best_x0 = s

    small_sample = n < k
    sqrt_r = np.sqrt(1e-2) if small_sample else 0.0

    def resid(p: np.ndarray) -> np.ndarray:
        r = eval_fn(p, X) - y
        if small_sample:
            return np.concatenate([r, sqrt_r * (p - mid)])
        return r

    res = least_squares(
        resid,
        x0=best_x0,
        bounds=(lb, ub),
        method="trf",
        max_nfev=60,
        ftol=1e-6,
        xtol=1e-6,
    )
    theta = np.clip(res.x, lb, ub)
    pred = eval_fn(theta, X)
    mse = float(np.mean((y - pred) ** 2))
    return tuple(float(v) for v in theta), mse, _bic(n, k, mse)


# Gate A retains structural roles and co-occurrence while hiding domain vocabulary.
_STRUCTURAL_TERMS = {
    "linear_restoring": "negative_state_feedback", "linear_damping": "negative_rate_feedback",
    "cubic_restoring": "cubic_state_feedback", "quadratic_drag": "quadratic_rate_feedback",
    "harmonic_drive": "periodic_input", "velocity_threshold_damping": "threshold_rate_feedback",
    "counterfactual_softening": "positive_cubic_feedback", "positive_restoring": "positive_state_feedback",
    "constant_drag": "bounded_rate_feedback", "constant_friction": "bounded_rate_response",
    "state_restoring": "opposing_state", "rate_damping": "opposing_rate",
    "quadratic_dissipation": "quadratic_rate_response", "threshold_dissipation": "threshold_rate_response",
    "softening_nonlinearity": "positive_nonlinearity", "periodic_forcing": "periodic_input_role",
    "ideal_pv": "ratio_response", "excluded_volume": "shifted_denominator",
    "vdw_attraction": "negative_inverse_power", "virial_cubic": "third_order_correction",
    "counterfactual_repulsion": "positive_inverse_power", "linear_v_pressure": "affine_response",
    "inverse_t_pressure": "inverse_product", "ideal_gas_scaling": "ratio_scaling",
    "hard_core_exclusion": "domain_shift", "attractive_cohesion": "negative_feedback",
    "cubic_virial_term": "third_order_term", "repulsive_anomaly": "positive_feedback",
    "unphysical_volume_growth": "increasing_first_input", "unphysical_thermal_inversion": "inverse_second_input",
    "linear_growth": "linear_state_term", "logistic_saturation": "quadratic_limiting_term",
    "allee_threshold": "threshold_state_term", "seasonal_capacity": "periodic_modulation",
    "harvest_shock": "bounded_external_term", "exponential_only": "unbounded_linear_rate",
    "intrinsic_growth": "state_proportional", "seasonal_forcing": "periodic_input_role",
    "external_extraction": "bounded_subtraction", "unbounded_growth": "unbounded_response",
    "density_independent_drift": "constant_drift",
}


def structural_token(name: str) -> str:
    return _STRUCTURAL_TERMS.get(name, name)


@dataclass(frozen=True)
class _MechanismImpl:
    spec: MechanismSpec
    eval_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    design_fn: Callable[[np.ndarray], np.ndarray] | None = None
    init_fn: Callable[[np.ndarray, np.ndarray], list[np.ndarray]] | None = None


class Microworld:
    """Deterministic ground-truth scientific microworld with scoped mechanisms."""

    def __init__(
        self,
        world_id: str,
        feature_names: tuple[str, ...],
        scopes: tuple[ScopeRegion, ...],
        primitives: tuple[str, ...],
        mechanisms: tuple[_MechanismImpl, ...],
        gt_resolver: Callable[
            [PriorQuality, GateMode],
            tuple[dict[str, str], dict[str, tuple[float, ...]], tuple[str, ...]],
        ],
        composer_fn: Callable[[tuple[str, ...]], _MechanismImpl | None],
        analytic_violation_fn: Callable[
            [PriorContract, Callable[[np.ndarray], np.ndarray], np.ndarray],
            float,
        ],
        fit_loss: str = "l2",
    ) -> None:
        self.fit_loss = _validate_fit_loss(fit_loss)
        self.world_id = world_id
        self.feature_names = feature_names
        self.scopes = scopes
        self._scope_by_id: dict[str, ScopeRegion] = {s.scope_id: s for s in scopes}
        self._primitives = primitives
        self._mechanisms = mechanisms
        self._mech_by_id: dict[str, _MechanismImpl] = {m.spec.mech_id: m for m in mechanisms}
        self._base_mechs: tuple[_MechanismImpl, ...] = tuple(
            m for m in mechanisms if not m.spec.is_composite_unseen
        )
        self._base_by_prim_set: dict[frozenset[str], _MechanismImpl] = {
            frozenset(m.spec.primitives): m for m in self._base_mechs
        }
        self._unseen_mechs: tuple[_MechanismImpl, ...] = tuple(
            m for m in mechanisms if m.spec.is_composite_unseen
        )
        self._unseen_ids: frozenset[str] = frozenset(m.spec.mech_id for m in self._unseen_mechs)
        self._unseen_prim_sets: frozenset[frozenset[str]] = frozenset(
            frozenset(m.spec.primitives) for m in self._unseen_mechs
        )
        self._dynamic_mechs: dict[str, _MechanismImpl] = {}
        # Assign stable handles even when learners compose candidates in different orders.
        ids = list(self._mech_by_id)
        for size in (2, 3):
            ids.extend(
                f"comp_{world_id[6]}__{'__'.join(sorted(parts))}"
                for parts in combinations(primitives, size)
            )
        self._aliases = {mid: f"m_{i:02d}" for i, mid in enumerate(ids)}
        self._canonical_ids = {alias: mid for mid, alias in self._aliases.items()}
        self._canonical_primitives = {structural_token(p): p for p in primitives}
        self._gt_resolver = gt_resolver
        self._composer_fn = composer_fn
        self._analytic_violation_fn = analytic_violation_fn
        self.fit_call_count: int = 0

    def reset_fit_counter(self) -> None:
        """Reset exact fit_mechanism invocation counter for strict budget auditing."""
        self.fit_call_count = 0

    def learner_world_id(self, gate_mode: GateMode) -> str:
        if gate_mode == GateMode.GATE_A_FORMULA_STRIPPED:
            return self.world_id.rsplit("_", 1)[0]
        return self.world_id

    def _learner_spec(self, spec: MechanismSpec, gate_mode: GateMode) -> MechanismSpec:
        if gate_mode != GateMode.GATE_A_FORMULA_STRIPPED:
            return replace(spec, is_composite_unseen=False)
        roles = tuple(structural_token(role) for role in spec.abstract_roles)
        return replace(
            spec, mech_id=self._aliases[spec.mech_id], world_id=self.learner_world_id(gate_mode),
            primitives=tuple(structural_token(p) for p in spec.primitives),
            param_names=tuple(f"p_{i}" for i in range(len(spec.param_names))),
            abstract_roles=roles, description=f"structural candidate ({', '.join(roles)})",
            is_composite_unseen=False,
        )

    def all_primitives(self, gate_mode: GateMode = GateMode.STANDARD) -> tuple[str, ...]:
        if gate_mode == GateMode.GATE_A_FORMULA_STRIPPED:
            return tuple(structural_token(p) for p in self._primitives)
        return self._primitives

    def base_candidate_library(self, gate_mode: GateMode = GateMode.STANDARD) -> list[MechanismSpec]:
        """Learner-facing base library (STRICTLY excludes Gate C 3-primitive unseen targets)."""
        return [self._learner_spec(m.spec, gate_mode) for m in self._base_mechs]

    def candidate_library(self, include_unseen_composites: bool = False) -> list[MechanismSpec]:
        """Candidate mechanism library (defaults to False for learner safety)."""
        if include_unseen_composites:
            return [m.spec for m in self._mechanisms]
        return self.base_candidate_library()

    def unseen_composite_specs(self) -> list[MechanismSpec]:
        """Evaluator/test-only list of Gate C 3-primitive unseen composite target specs."""
        return [m.spec for m in self._unseen_mechs]

    def compose_mechanism_from_primitives(
        self,
        primitives: tuple[str, ...],
        gate_mode: GateMode = GateMode.STANDARD,
    ) -> MechanismSpec | None:
        """Label-blind dynamic composer for any valid 2- or 3-primitive combination.

        Returns an executable learner-facing MechanismSpec (is_composite_unseen=False,
        anonymous structural description under Gate A) cached for eval_mechanism & fit_mechanism.
        """
        if not primitives:
            return None
        canon = tuple(sorted({self._canonical_primitives.get(p, p) for p in primitives}))
        if not (2 <= len(canon) <= 3):
            return None
        if not set(canon).issubset(self._primitives):
            return None

        # Reuse existing base mechanism if exact primitive set is already in base library.
        prim_key = frozenset(canon)
        if prim_key in self._base_by_prim_set:
            return self._learner_spec(self._base_by_prim_set[prim_key].spec, gate_mode)

        dyn_id = f"comp_{self.world_id[6]}__{'__'.join(canon)}"
        if dyn_id in self._dynamic_mechs:
            return self._learner_spec(self._dynamic_mechs[dyn_id].spec, gate_mode)

        impl = self._composer_fn(canon)
        if impl is None:
            return None
        self._dynamic_mechs[impl.spec.mech_id] = impl
        return self._learner_spec(impl.spec, gate_mode)

    def _lookup_impl(self, mech_id: str) -> _MechanismImpl:
        mech_id = self._canonical_ids.get(mech_id, mech_id)
        if mech_id in self._mech_by_id:
            return self._mech_by_id[mech_id]
        if mech_id not in self._dynamic_mechs and mech_id.startswith(f"comp_{self.world_id[6]}__"):
            # Reconstruct a saved composed handle on a fresh evaluator world.
            self.compose_mechanism_from_primitives(tuple(mech_id.split("__")[1:]))
        if mech_id in self._dynamic_mechs:
            return self._dynamic_mechs[mech_id]
        raise KeyError(f"Unknown mechanism '{mech_id}' in world '{self.world_id}'")

    def get_mechanism_spec(
        self, mech_id: str, gate_mode: GateMode = GateMode.STANDARD
    ) -> MechanismSpec:
        spec = self._lookup_impl(mech_id).spec
        if mech_id in self._canonical_ids or gate_mode == GateMode.GATE_A_FORMULA_STRIPPED:
            return self._learner_spec(spec, GateMode.GATE_A_FORMULA_STRIPPED)
        return spec

    def is_unseen_composite(self, mech_id: str, primitives: tuple[str, ...] = ()) -> bool:
        """Evaluator-only check whether a mechanism/primitive set is a Gate C unseen target."""
        if mech_id in self._unseen_ids:
            return True
        if primitives:
            if frozenset(primitives) in self._unseen_prim_sets:
                return True
        try:
            spec = self._lookup_impl(mech_id).spec
            return frozenset(spec.primitives) in self._unseen_prim_sets
        except KeyError:
            return False

    def get_textbook_revision_mech(self, scope_id: str, prior_quality: PriorQuality) -> str:
        """Evaluator-only frozen textbook-history mechanism ID for Gate B comparison."""
        std_mechs, _, _ = self.ground_truth_spec(prior_quality, GateMode.STANDARD)
        if scope_id not in std_mechs:
            raise KeyError(f"Unknown scope_id '{scope_id}' for world '{self.world_id}'")
        return std_mechs[scope_id]

    def scope_regime_role(self, scope_id: str) -> str:
        """Unambiguously identify 'low_regime', 'mid_regime', or 'high_regime' from scope bounds."""
        if scope_id not in self._scope_by_id:
            raise KeyError(f"Unknown scope_id '{scope_id}' for world '{self.world_id}'")
        if self.world_id == "world_c_growth":
            # Sort strictly by density coordinate x midpoint ascending:
            # omega_1 ([0.04, 0.28]) < omega_0 ([0.35, 0.80]) < omega_2 ([0.90, 1.45])
            ranked = sorted(
                self.scopes, key=lambda s: 0.5 * (s.bounds[0][0] + s.bounds[0][1])
            )
        elif self.world_id == "world_b_eos":
            # Density scales inversely with molar volume V (bounds[0]):
            # omega_0 (V in [4, 8]) < omega_1 ([1.55, 2.35]) < omega_2 ([0.95, 1.40])
            ranked = sorted(
                self.scopes, key=lambda s: 1.0 / (0.5 * (s.bounds[0][0] + s.bounds[0][1]))
            )
        else:
            # World A: sort by primary displacement extent max(|x|), then max(|v|):
            # omega_0 (0.5, 0.5) < omega_1 (0.5, 3.0) < omega_2 (2.6, 1.5)
            def _a_intensity(s: ScopeRegion) -> tuple[float, float]:
                max_x = max(abs(s.bounds[0][0]), abs(s.bounds[0][1]))
                max_v = max(abs(s.bounds[1][0]), abs(s.bounds[1][1]))
                return (max_x, max_v)

            ranked = sorted(self.scopes, key=_a_intensity)

        roles = ("low_regime", "mid_regime", "high_regime")
        for idx, sc in enumerate(ranked):
            if sc.scope_id == scope_id:
                return roles[min(idx, len(roles) - 1)]
        return "mid_regime"

    def ground_truth_spec(
        self, prior_quality: PriorQuality, gate_mode: GateMode
    ) -> tuple[dict[str, str], dict[str, tuple[float, ...]], tuple[str, ...]]:
        return self._gt_resolver(prior_quality, gate_mode)

    def eval_mechanism(
        self, mech_id: str, params: tuple[float, ...] | np.ndarray, X: np.ndarray
    ) -> np.ndarray:
        impl = self._lookup_impl(mech_id)
        X_arr = _as_2d(X, len(self.feature_names))
        if X_arr.shape[0] == 0:
            return np.empty((0,), dtype=float)
        p_arr = np.asarray(params, dtype=float)
        if p_arr.shape[0] != len(impl.spec.param_names):
            raise ValueError(
                f"Mechanism '{mech_id}' expects {len(impl.spec.param_names)} params, got {p_arr.shape[0]}"
            )
        return np.asarray(impl.eval_fn(p_arr, X_arr), dtype=float)

    def eval_ground_truth(
        self,
        X: np.ndarray,
        scope_ids: list[str],
        prior_quality: PriorQuality,
        gate_mode: GateMode,
    ) -> np.ndarray:
        X_arr = _as_2d(X, len(self.feature_names))
        n = X_arr.shape[0]
        if n == 0:
            return np.empty((0,), dtype=float)
        if len(scope_ids) != n:
            raise ValueError(f"len(scope_ids)={len(scope_ids)} does not match len(X)={n}")
        unknown = set(scope_ids) - set(self._scope_by_id.keys())
        if unknown:
            raise KeyError(f"Unknown scope_ids {unknown} for world '{self.world_id}'")
        scope_to_mech, scope_to_params, _ = self.ground_truth_spec(prior_quality, gate_mode)
        out = np.empty((n,), dtype=float)
        scope_arr = np.asarray(scope_ids)
        for sid in self._scope_by_id:
            mask = scope_arr == sid
            if np.any(mask):
                out[mask] = self.eval_mechanism(
                    scope_to_mech[sid], scope_to_params[sid], X_arr[mask]
                )
        return out

    def fit_mechanism(
        self,
        mech_id: str,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator | None = None,
        *,
        null_ramp: tuple[float, float, float] | None = None,
        fit_loss: str | None = None,
    ) -> tuple[tuple[float, ...], float, float]:
        eff_loss = self.fit_loss if fit_loss is None else _validate_fit_loss(fit_loss)
        impl = self._lookup_impl(mech_id)
        self.fit_call_count += 1
        X_arr = _as_2d(X, len(self.feature_names))
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Mismatched X ({X_arr.shape[0]}) and y ({y_arr.shape[0]}) lengths")
        if null_ramp is not None:
            if impl.design_fn is None:
                raise ValueError("A composite-null fit requires a linear prior mechanism.")
            design = impl.design_fn(X_arr)
            theta = minimize_null_ramp(design, y_arr, impl.spec.param_bounds, *null_ramp)
            mse = float(np.mean((y_arr - design @ theta) ** 2))
            return tuple(theta), mse, _bic(len(y_arr), len(theta), mse)
        if impl.design_fn is not None:
            design = impl.design_fn(X_arr)
            if eff_loss == "huber":
                return _bounded_linear_fit_huber(design, y_arr, impl.spec.param_bounds)
            return _bounded_linear_fit(design, y_arr, impl.spec.param_bounds)
        x0_cands = impl.init_fn(X_arr, y_arr) if impl.init_fn is not None else None
        if eff_loss == "huber":
            return _bounded_nonlinear_fit_huber(
                impl.eval_fn, X_arr, y_arr, impl.spec.param_bounds, x0_candidates=x0_cands, rng=rng
            )
        return _bounded_nonlinear_fit(
            impl.eval_fn, X_arr, y_arr, impl.spec.param_bounds, x0_candidates=x0_cands, rng=rng
        )

    def eval_constraint_violation(
        self,
        prior: PriorContract,
        hyp: FittedHypothesis,
        scope_id: str,
        X_probe: np.ndarray,
        ref_y: np.ndarray | None = None,
        feature_permutation: tuple[int, ...] = (),
    ) -> float:
        """Strictly non-negative constraint violation g_k(h; Omega_j) >= 0.0.

        CRITICAL ACCOUNTING LAW (P0-1):
          - Makes ZERO calls to fit_mechanism()!
          - Uses pure forward evaluation against caller-provided budgeted ref_y,
            or pure forward analytic invariant/derivative/sign/structural checks
            when ref_y is None.
          - NEVER reads prior.mapping_corrupted; applies feature_permutation ONLY
            when explicitly passed by a test/diagnosis fixture.
        """
        d = len(self.feature_names)
        X_arr = _as_2d(X_probe, d)
        if X_arr.shape[0] == 0:
            return 0.0

        if feature_permutation:
            if len(feature_permutation) != d or set(feature_permutation) != set(range(d)):
                raise ValueError(f"Invalid feature_permutation {feature_permutation} for dim {d}")
            X_eff = X_arr[:, list(feature_permutation)]
        else:
            X_eff = X_arr

        h_mech = hyp.scope_mechanisms.get(scope_id, hyp.mech_id)
        h_params = hyp.scope_params.get(scope_id, hyp.params)
        impl = self._lookup_impl(h_mech)
        base_mid = self._canonical_ids.get(prior.base_mech_id, prior.base_mech_id)
        same_mechanism = impl.spec.mech_id == base_mid

        def _pred_fn(Z: np.ndarray) -> np.ndarray:
            return self.eval_mechanism(h_mech, h_params, Z)

        # Structural primitive mismatch term used for formula_lock
        struct_penalty = 0.0
        if prior.constraint_kind == "formula_lock" and not same_mechanism:
            h_prims = set(impl.spec.primitives)
            p_prims = {self._canonical_primitives.get(p, p) for p in prior.target_primitives}
            union = max(len(h_prims | p_prims), 1)
            struct_penalty = 0.25 * (1.0 - (len(h_prims & p_prims) / union))

        # Path 1: Caller-supplied reference predictions (already budget-charged!)
        if ref_y is not None:
            ref_arr = np.asarray(ref_y, dtype=float).reshape(-1)
            if ref_arr.shape[0] != X_arr.shape[0]:
                raise ValueError(
                    f"ref_y length ({ref_arr.shape[0]}) != X_probe length ({X_arr.shape[0]})"
                )
            y_eval = _pred_fn(X_eff)
            rmse = float(np.sqrt(max(float(np.mean((y_eval - ref_arr) ** 2)), 0.0)))
            val = rmse + struct_penalty
            return float(max(val, 0.0)) if np.isfinite(val) else 1e6

        # Path 2: Pure forward analytic invariant violation (ZERO fit_mechanism calls!)
        if (not feature_permutation) and same_mechanism:
            in_bounds = all(
                (lo - 1e-9) <= float(v) <= (hi + 1e-9)
                for v, (lo, hi) in zip(h_params, impl.spec.param_bounds)
            )
            if in_bounds:
                return 0.0

        analytic_prior = replace(prior, base_mech_id=base_mid) if base_mid != prior.base_mech_id else prior
        analytic_v = float(self._analytic_violation_fn(analytic_prior, _pred_fn, X_eff))
        perm_v = 0.0
        if feature_permutation:
            y_orig = _pred_fn(X_arr)
            y_perm = _pred_fn(X_eff)
            perm_v = float(np.sqrt(max(float(np.mean((y_orig - y_perm) ** 2)), 0.0)))

        val = analytic_v + perm_v + struct_penalty
        return float(max(val, 0.0)) if np.isfinite(val) else 1e6

    def sample_points_in_scope(
        self, scope_id: str, n: int, rng: np.random.Generator
    ) -> np.ndarray:
        if scope_id not in self._scope_by_id:
            raise KeyError(f"Unknown scope '{scope_id}' in world '{self.world_id}'")
        scope = self._scope_by_id[scope_id]
        d = len(scope.bounds)
        if n <= 0:
            return np.empty((0, d), dtype=float)
        lows = np.array([b[0] for b in scope.bounds], dtype=float)
        highs = np.array([b[1] for b in scope.bounds], dtype=float)
        return rng.uniform(lows, highs, size=(n, d))

    def classify_scope(self, X: np.ndarray) -> list[str]:
        X_arr = _as_2d(X, len(self.feature_names))
        n = X_arr.shape[0]
        if n == 0:
            return []
        result: list[str] = [""] * n
        assigned = np.zeros(n, dtype=bool)
        for scope in self.scopes:
            lows = np.array([b[0] for b in scope.bounds], dtype=float)
            highs = np.array([b[1] for b in scope.bounds], dtype=float)
            inside = np.all((X_arr >= lows - 1e-12) & (X_arr <= highs + 1e-12), axis=1) & (~assigned)
            for idx in np.flatnonzero(inside):
                result[int(idx)] = scope.scope_id
                assigned[int(idx)] = True

        unassigned = np.flatnonzero(~assigned)
        if unassigned.size > 0:
            pts = X_arr[unassigned]
            dists = np.empty((len(self.scopes), pts.shape[0]), dtype=float)
            for s_idx, scope in enumerate(self.scopes):
                lows = np.array([b[0] for b in scope.bounds], dtype=float)
                highs = np.array([b[1] for b in scope.bounds], dtype=float)
                widths = np.maximum(highs - lows, 1e-6)
                clamped = np.clip(pts, lows, highs)
                diff = (pts - clamped) / widths
                dists[s_idx] = np.sum(diff * diff, axis=1)
            nearest = np.argmin(dists, axis=0)
            for local_i, global_i in enumerate(unassigned):
                result[int(global_i)] = self.scopes[int(nearest[local_i])].scope_id
        return result

    def heldout_grid(self, n_per_scope: int = 80, seed: int = 12345) -> tuple[np.ndarray, list[str]]:
        rng = np.random.default_rng(seed)
        xs: list[np.ndarray] = []
        sids: list[str] = []
        for scope in self.scopes:
            pts = self.sample_points_in_scope(scope.scope_id, n_per_scope, rng)
            xs.append(pts)
            sids.extend([scope.scope_id] * n_per_scope)
        X_all = np.vstack(xs) if xs else np.empty((0, len(self.feature_names)), dtype=float)
        return X_all, sids


# =============================================================================
# World A: Dynamics & Dissipation (x, v, t -> a = dv/dt)
# =============================================================================


def _build_world_a() -> Microworld:
    world_id = "world_a_dynamics"
    feat = ("x", "v", "t")
    scopes = (
        ScopeRegion(
            scope_id="omega_0",
            world_id=world_id,
            description="Small displacement, low speed regime",
            feature_names=feat,
            bounds=((-0.5, 0.5), (-0.5, 0.5), (0.0, TWO_PI)),
            exp_cost=1.0,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_1",
            world_id=world_id,
            description="Small displacement, high speed regime",
            feature_names=feat,
            bounds=((-0.5, 0.5), (1.2, 3.0), (0.0, TWO_PI)),
            exp_cost=1.5,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_2",
            world_id=world_id,
            description="Large displacement regime",
            feature_names=feat,
            bounds=((1.2, 2.6), (-1.5, 1.5), (0.0, TWO_PI)),
            exp_cost=2.0,
            is_safe=True,
        ),
    )

    primitives = (
        "linear_restoring",
        "linear_damping",
        "cubic_restoring",
        "quadratic_drag",
        "harmonic_drive",
        "velocity_threshold_damping",
        "counterfactual_softening",
        "positive_restoring",
        "constant_drag",
    )

    def _thresh_term(v: np.ndarray) -> np.ndarray:
        return np.sign(v) * np.maximum(np.abs(v) - 1.0, 0.0) ** 2

    # Primitive term registry for label-blind dynamic composition
    _A_TERM_SPEC: dict[str, tuple[str, tuple[float, float], str, Callable[[np.ndarray], np.ndarray]]] = {
        "linear_restoring": ("k", (0.1, 10.0), "state_restoring", lambda X: -X[:, 0]),
        "linear_damping": ("gamma", (0.0, 5.0), "rate_damping", lambda X: -X[:, 1]),
        "cubic_restoring": ("alpha", (0.05, 5.0), "cubic_nonlinearity", lambda X: -(X[:, 0] ** 3)),
        "quadratic_drag": ("beta", (0.05, 5.0), "quadratic_dissipation", lambda X: -X[:, 1] * np.abs(X[:, 1])),
        "harmonic_drive": ("A", (-8.0, 8.0), "periodic_forcing", lambda X: np.cos(2.0 * X[:, 2])),
        "velocity_threshold_damping": ("delta", (0.05, 6.0), "threshold_dissipation", lambda X: -_thresh_term(X[:, 1])),
        "counterfactual_softening": ("alpha_s", (0.05, 5.0), "softening_nonlinearity", lambda X: X[:, 0] ** 3),
        "positive_restoring": ("k_pos", (0.1, 10.0), "destabilizing_feedback", lambda X: X[:, 0]),
        "constant_drag": ("c0", (0.05, 6.0), "constant_friction", lambda X: -np.tanh(5.0 * X[:, 1])),
    }
    _A_CONTRADICTIONS = (
        frozenset(("linear_restoring", "positive_restoring")),
        frozenset(("cubic_restoring", "counterfactual_softening")),
    )

    def _compose_a(canon: tuple[str, ...]) -> _MechanismImpl | None:
        pset = frozenset(canon)
        if any(pair.issubset(pset) for pair in _A_CONTRADICTIONS):
            return None
        p_names = tuple(_A_TERM_SPEC[p][0] for p in canon)
        p_bounds = tuple(_A_TERM_SPEC[p][1] for p in canon)
        roles = tuple(_A_TERM_SPEC[p][2] for p in canon)
        col_fns = tuple(_A_TERM_SPEC[p][3] for p in canon)

        def _design(X: np.ndarray, fns=col_fns) -> np.ndarray:
            return np.column_stack([fn(X) for fn in fns])

        def _eval(params: np.ndarray, X: np.ndarray, fns=col_fns) -> np.ndarray:
            out = np.zeros(X.shape[0], dtype=float)
            for idx, fn in enumerate(fns):
                out += params[idx] * fn(X)
            return out

        dyn_id = f"comp_a__{'__'.join(canon)}"
        spec = MechanismSpec(
            mech_id=dyn_id,
            world_id=world_id,
            primitives=canon,
            param_names=p_names,
            param_bounds=p_bounds,
            abstract_roles=roles,
            is_composite_unseen=False,
            description=f"Composed {len(canon)}-primitive dynamics candidate",
        )
        return _MechanismImpl(spec=spec, eval_fn=_eval, design_fn=_design)

    def _analytic_violation_a(
        prior: PriorContract,
        pred_fn: Callable[[np.ndarray], np.ndarray],
        X: np.ndarray,
    ) -> float:
        """Pure forward finite-difference linearity/sign/stationarity violation (ZERO fits)."""
        h = 1e-3
        y0 = pred_fn(X)

        Xp = X.copy(); Xp[:, 0] += h
        Xm = X.copy(); Xm[:, 0] -= h
        yp_x, ym_x = pred_fn(Xp), pred_fn(Xm)
        da_dx = (yp_x - ym_x) / (2.0 * h)
        d2a_dx2 = (yp_x - 2.0 * y0 + ym_x) / (h * h)

        Vp = X.copy(); Vp[:, 1] += h
        Vm = X.copy(); Vm[:, 1] -= h
        yp_v, ym_v = pred_fn(Vp), pred_fn(Vm)
        da_dv = (yp_v - ym_v) / (2.0 * h)
        d2a_dv2 = (yp_v - 2.0 * y0 + ym_v) / (h * h)

        Tp = X.copy(); Tp[:, 2] += h
        Tm = X.copy(); Tm[:, 2] -= h
        da_dt = (pred_fn(Tp) - pred_fn(Tm)) / (2.0 * h)

        span_x = max(float(np.ptp(X[:, 0])), 0.5)
        span_v = max(float(np.ptp(X[:, 1])), 0.5)

        curv_x = float(np.sqrt(np.mean((d2a_dx2 * span_x * 0.25) ** 2)))
        curv_v = float(np.sqrt(np.mean((d2a_dv2 * span_v * 0.25) ** 2)))
        time_dep = float(np.sqrt(np.mean((da_dt * 0.5) ** 2)))
        damp_sign = float(np.sqrt(np.mean(np.maximum(da_dv, 0.0) ** 2)))

        if prior.base_mech_id == "a_wrong_positive_spring":
            # Prior claims da/dx >= +0.1 (positive restoring); negative da/dx violates it.
            spring_sign = float(np.sqrt(np.mean(np.maximum(0.1 - da_dx, 0.0) ** 2)))
        else:
            # Prior claims da/dx <= -0.1 (negative restoring); positive da/dx violates it.
            spring_sign = float(np.sqrt(np.mean(np.maximum(da_dx + 0.1, 0.0) ** 2)))

        return float(np.sqrt(curv_x**2 + curv_v**2 + time_dep**2 + damp_sign**2 + spring_sign**2))

    mechanisms = (
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_base_harmonic",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping"),
                param_names=("k", "gamma"),
                param_bounds=((0.1, 10.0), (0.0, 5.0)),
                abstract_roles=("state_restoring", "rate_damping"),
                description="Damped harmonic oscillator: a = -k*x - gamma*v",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * X[:, 1],
            design_fn=lambda X: np.column_stack([-X[:, 0], -X[:, 1]]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_undamped_harmonic",
                world_id=world_id,
                primitives=("linear_restoring",),
                param_names=("k",),
                param_bounds=((0.1, 10.0),),
                abstract_roles=("state_restoring",),
                description="Undamped harmonic oscillator: a = -k*x",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0],
            design_fn=lambda X: np.column_stack([-X[:, 0]]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_cubic_duffing",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping", "cubic_restoring"),
                param_names=("k", "gamma", "alpha"),
                param_bounds=((0.1, 10.0), (0.0, 5.0), (0.05, 5.0)),
                abstract_roles=("state_restoring", "rate_damping", "cubic_nonlinearity"),
                description="Hardening Duffing oscillator: a = -k*x - gamma*v - alpha*x^3",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * X[:, 1] - p[2] * (X[:, 0] ** 3),
            design_fn=lambda X: np.column_stack([-X[:, 0], -X[:, 1], -(X[:, 0] ** 3)]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_quad_drag",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping", "quadratic_drag"),
                param_names=("k", "gamma", "beta"),
                param_bounds=((0.1, 10.0), (0.0, 5.0), (0.05, 5.0)),
                abstract_roles=("state_restoring", "rate_damping", "quadratic_dissipation"),
                description="Quadratic drag oscillator: a = -k*x - gamma*v - beta*v*|v|",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * X[:, 1] - p[2] * X[:, 1] * np.abs(X[:, 1]),
            design_fn=lambda X: np.column_stack([-X[:, 0], -X[:, 1], -X[:, 1] * np.abs(X[:, 1])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_driven_oscillator",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping", "harmonic_drive"),
                param_names=("k", "gamma", "A"),
                param_bounds=((0.1, 10.0), (0.0, 5.0), (-8.0, 8.0)),
                abstract_roles=("state_restoring", "rate_damping", "periodic_forcing"),
                description="Driven harmonic oscillator: a = -k*x - gamma*v + A*cos(2*t)",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * X[:, 1] + p[2] * np.cos(2.0 * X[:, 2]),
            design_fn=lambda X: np.column_stack([-X[:, 0], -X[:, 1], np.cos(2.0 * X[:, 2])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_threshold_damping",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping", "velocity_threshold_damping"),
                param_names=("k", "gamma", "delta"),
                param_bounds=((0.1, 10.0), (0.0, 5.0), (0.05, 6.0)),
                abstract_roles=("state_restoring", "rate_damping", "threshold_dissipation"),
                description="Velocity-threshold damping: a = -k*x - gamma*v - delta*sign(v)*max(|v|-1,0)^2",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * X[:, 1] - p[2] * _thresh_term(X[:, 1]),
            design_fn=lambda X: np.column_stack([-X[:, 0], -X[:, 1], -_thresh_term(X[:, 1])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_duffing_drag",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping", "cubic_restoring", "quadratic_drag"),
                param_names=("k", "gamma", "alpha", "beta"),
                param_bounds=((0.1, 10.0), (0.0, 5.0), (0.05, 5.0), (0.05, 5.0)),
                abstract_roles=(
                    "state_restoring",
                    "rate_damping",
                    "cubic_nonlinearity",
                    "quadratic_dissipation",
                ),
                description="Combined Duffing + quadratic drag oscillator",
            ),
            eval_fn=lambda p, X: (
                -p[0] * X[:, 0]
                - p[1] * X[:, 1]
                - p[2] * (X[:, 0] ** 3)
                - p[3] * X[:, 1] * np.abs(X[:, 1])
            ),
            design_fn=lambda X: np.column_stack(
                [-X[:, 0], -X[:, 1], -(X[:, 0] ** 3), -X[:, 1] * np.abs(X[:, 1])]
            ),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_softening_counterfactual",
                world_id=world_id,
                primitives=("linear_restoring", "linear_damping", "counterfactual_softening"),
                param_names=("k", "gamma", "alpha_s"),
                param_bounds=((0.1, 10.0), (0.0, 5.0), (0.05, 5.0)),
                abstract_roles=("state_restoring", "rate_damping", "softening_nonlinearity"),
                description="Counterfactual softening cubic oscillator: a = -k*x - gamma*v + alpha_s*x^3",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * X[:, 1] + p[2] * (X[:, 0] ** 3),
            design_fn=lambda X: np.column_stack([-X[:, 0], -X[:, 1], X[:, 0] ** 3]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_wrong_positive_spring",
                world_id=world_id,
                primitives=("positive_restoring", "linear_damping"),
                param_names=("k", "gamma"),
                param_bounds=((0.1, 10.0), (0.0, 5.0)),
                abstract_roles=("destabilizing_feedback", "rate_damping"),
                description="Wrong-plausible positive restoring force: a = +k*x - gamma*v",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0] - p[1] * X[:, 1],
            design_fn=lambda X: np.column_stack([X[:, 0], -X[:, 1]]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_wrong_const_drag",
                world_id=world_id,
                primitives=("linear_restoring", "constant_drag"),
                param_names=("k", "c0"),
                param_bounds=((0.1, 10.0), (0.05, 6.0)),
                abstract_roles=("state_restoring", "constant_friction"),
                description="Wrong-plausible Coulomb friction: a = -k*x - c0*tanh(5*v)",
            ),
            eval_fn=lambda p, X: -p[0] * X[:, 0] - p[1] * np.tanh(5.0 * X[:, 1]),
            design_fn=lambda X: np.column_stack([-X[:, 0], -np.tanh(5.0 * X[:, 1])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_unseen_cubic_drive_thresh",
                world_id=world_id,
                primitives=("cubic_restoring", "harmonic_drive", "velocity_threshold_damping"),
                param_names=("alpha", "A", "delta"),
                param_bounds=((0.1, 5.0), (0.5, 8.0), (0.1, 6.0)),
                abstract_roles=("cubic_nonlinearity", "periodic_forcing", "threshold_dissipation"),
                is_composite_unseen=True,
                description="Gate C unseen 3-primitive composite: cubic + drive + threshold damping",
            ),
            eval_fn=lambda p, X: (
                -p[0] * (X[:, 0] ** 3)
                + p[1] * np.cos(2.0 * X[:, 2])
                - p[2] * _thresh_term(X[:, 1])
            ),
            design_fn=lambda X: np.column_stack(
                [-(X[:, 0] ** 3), np.cos(2.0 * X[:, 2]), -_thresh_term(X[:, 1])]
            ),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="a_unseen_drag_drive_cubic",
                world_id=world_id,
                primitives=("cubic_restoring", "quadratic_drag", "harmonic_drive"),
                param_names=("alpha", "beta", "A"),
                param_bounds=((0.1, 5.0), (0.1, 5.0), (0.5, 8.0)),
                abstract_roles=("cubic_nonlinearity", "quadratic_dissipation", "periodic_forcing"),
                is_composite_unseen=True,
                description="Gate C unseen 3-primitive composite: cubic + quadratic drag + drive",
            ),
            eval_fn=lambda p, X: (
                -p[0] * (X[:, 0] ** 3)
                - p[1] * X[:, 1] * np.abs(X[:, 1])
                + p[2] * np.cos(2.0 * X[:, 2])
            ),
            design_fn=lambda X: np.column_stack(
                [-(X[:, 0] ** 3), -X[:, 1] * np.abs(X[:, 1]), np.cos(2.0 * X[:, 2])]
            ),
        ),
    )

    def _gt_resolver(
        prior_quality: PriorQuality, gate_mode: GateMode
    ) -> tuple[dict[str, str], dict[str, tuple[float, ...]], tuple[str, ...]]:
        base_p = (3.0, 0.8)
        if prior_quality == PriorQuality.CORRECT_IN_SCOPE:
            return (
                {
                    "omega_0": "a_base_harmonic",
                    "omega_1": "a_base_harmonic",
                    "omega_2": "a_base_harmonic",
                },
                {"omega_0": base_p, "omega_1": base_p, "omega_2": base_p},
                ("omega_0", "omega_1", "omega_2"),
            )

        if gate_mode == GateMode.GATE_B_COUNTERFACTUAL_HISTORY:
            if prior_quality == PriorQuality.INCOMPLETE:
                return (
                    {
                        "omega_0": "a_base_harmonic",
                        "omega_1": "a_base_harmonic",
                        "omega_2": "a_softening_counterfactual",
                    },
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (3.0, 0.8, 1.5)},
                    ("omega_0", "omega_1"),
                )
            if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
                return (
                    {
                        "omega_0": "a_driven_oscillator",
                        "omega_1": "a_driven_oscillator",
                        "omega_2": "a_softening_counterfactual",
                    },
                    {
                        "omega_0": (3.0, 0.8, 3.5),
                        "omega_1": (3.0, 0.8, 4.0),
                        "omega_2": (3.0, 0.8, 1.5),
                    },
                    (),
                )
            return (
                {
                    "omega_0": "a_base_harmonic",
                    "omega_1": "a_driven_oscillator",
                    "omega_2": "a_softening_counterfactual",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (3.0, 0.8, 4.0),
                    "omega_2": (3.0, 0.8, 1.5),
                },
                ("omega_0",),
            )

        if gate_mode == GateMode.GATE_C_UNSEEN_COMPOSITION:
            if prior_quality == PriorQuality.INCOMPLETE:
                return (
                    {
                        "omega_0": "a_base_harmonic",
                        "omega_1": "a_base_harmonic",
                        "omega_2": "a_unseen_cubic_drive_thresh",
                    },
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (1.4, 3.5, 1.8)},
                    ("omega_0", "omega_1"),
                )
            if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
                return (
                    {
                        "omega_0": "a_unseen_drag_drive_cubic",
                        "omega_1": "a_unseen_drag_drive_cubic",
                        "omega_2": "a_unseen_cubic_drive_thresh",
                    },
                    {
                        "omega_0": (1.5, 1.2, 3.5),
                        "omega_1": (1.5, 1.2, 3.5),
                        "omega_2": (1.4, 3.5, 1.8),
                    },
                    (),
                )
            return (
                {
                    "omega_0": "a_base_harmonic",
                    "omega_1": "a_unseen_drag_drive_cubic",
                    "omega_2": "a_unseen_cubic_drive_thresh",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (1.5, 1.2, 3.5),
                    "omega_2": (1.4, 3.5, 1.8),
                },
                ("omega_0",),
            )

        # STANDARD and GATE_A_FORMULA_STRIPPED
        if prior_quality == PriorQuality.INCOMPLETE:
            return (
                {
                    "omega_0": "a_base_harmonic",
                    "omega_1": "a_base_harmonic",
                    "omega_2": "a_cubic_duffing",
                },
                {"omega_0": base_p, "omega_1": base_p, "omega_2": (3.0, 0.8, 1.4)},
                ("omega_0", "omega_1"),
            )
        if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
            return (
                {
                    "omega_0": "a_driven_oscillator",
                    "omega_1": "a_quad_drag",
                    "omega_2": "a_cubic_duffing",
                },
                {
                    "omega_0": (3.0, 0.8, 3.2),
                    "omega_1": (3.0, 0.8, 1.2),
                    "omega_2": (3.0, 0.8, 1.4),
                },
                (),
            )
        if prior_quality == PriorQuality.OUTDATED:
            return (
                {
                    "omega_0": "a_base_harmonic",
                    "omega_1": "a_quad_drag",
                    "omega_2": "a_duffing_drag",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (3.0, 0.8, 1.3),
                    "omega_2": (3.0, 0.8, 1.5, 1.1),
                },
                ("omega_0",),
            )
        return (
            {
                "omega_0": "a_base_harmonic",
                "omega_1": "a_quad_drag",
                "omega_2": "a_cubic_duffing",
            },
            {
                "omega_0": base_p,
                "omega_1": (3.0, 0.8, 1.2),
                "omega_2": (3.0, 0.8, 1.4),
            },
            ("omega_0",),
        )

    return Microworld(
        world_id=world_id,
        feature_names=feat,
        scopes=scopes,
        primitives=primitives,
        mechanisms=mechanisms,
        gt_resolver=_gt_resolver,
        composer_fn=_compose_a,
        analytic_violation_fn=_analytic_violation_a,
    )


# =============================================================================
# World B: Equation of State & Interactions (V, T -> P, with n = 1)
# =============================================================================


def _build_world_b() -> Microworld:
    world_id = "world_b_eos"
    feat = ("V", "T")
    scopes = (
        ScopeRegion(
            scope_id="omega_0",
            world_id=world_id,
            description="Low density, high temperature regime",
            feature_names=feat,
            bounds=((4.0, 8.0), (3.0, 6.0)),
            exp_cost=1.0,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_1",
            world_id=world_id,
            description="Moderate density, intermediate temperature regime",
            feature_names=feat,
            bounds=((1.55, 2.35), (2.0, 4.5)),
            exp_cost=1.5,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_2",
            world_id=world_id,
            description="High density, lower temperature regime",
            feature_names=feat,
            bounds=((0.95, 1.40), (1.5, 3.5)),
            exp_cost=2.0,
            is_safe=True,
        ),
    )

    primitives = (
        "ideal_pv",
        "excluded_volume",
        "vdw_attraction",
        "virial_cubic",
        "counterfactual_repulsion",
        "linear_v_pressure",
        "inverse_t_pressure",
    )

    def _init_b_grid(
        X: np.ndarray,
        y: np.ndarray,
        extra_cols_fn: Callable[[np.ndarray], list[np.ndarray]],
        linear_bounds: tuple[tuple[float, float], ...],
    ) -> list[np.ndarray]:
        V, T = X[:, 0], X[:, 1]
        cands: list[np.ndarray] = []
        for b_val in (0.12, 0.30, 0.45, 0.60):
            denom = np.maximum(V - b_val, 0.15)
            cols = [T / denom] + extra_cols_fn(X)
            D = np.column_stack(cols)
            lin_p, _, _ = _bounded_linear_fit(D, y, linear_bounds)
            cands.append(np.array([lin_p[0], b_val, *lin_p[1:]], dtype=float))
        return cands

    # Linear term specs for World B dynamic composition
    _B_LIN_SPEC: dict[str, tuple[str, tuple[float, float], str, Callable[[np.ndarray], np.ndarray]]] = {
        "ideal_pv": ("R", (0.2, 4.0), "ideal_gas_scaling", lambda X: X[:, 1] / np.maximum(X[:, 0], 1e-6)),
        "vdw_attraction": ("a", (0.1, 6.0), "attractive_cohesion", lambda X: -1.0 / (np.maximum(X[:, 0], 1e-6) ** 2)),
        "virial_cubic": ("c", (0.1, 6.0), "cubic_virial_term", lambda X: X[:, 1] / (np.maximum(X[:, 0], 1e-6) ** 3)),
        "counterfactual_repulsion": ("d", (0.1, 6.0), "repulsive_anomaly", lambda X: 1.0 / (np.maximum(X[:, 0], 1e-6) ** 2)),
        "linear_v_pressure": ("k1", (0.25, 4.0), "unphysical_volume_growth", lambda X: X[:, 0]),
        "inverse_t_pressure": ("k_inv", (0.1, 20.0), "unphysical_thermal_inversion", lambda X: 1.0 / np.maximum(X[:, 0] * X[:, 1], 1e-6)),
    }
    _B_CONTRADICTIONS = (
        frozenset(("vdw_attraction", "counterfactual_repulsion")),
        frozenset(("ideal_pv", "excluded_volume")),
    )

    def _compose_b(canon: tuple[str, ...]) -> _MechanismImpl | None:
        pset = frozenset(canon)
        if any(pair.issubset(pset) for pair in _B_CONTRADICTIONS):
            return None
        dyn_id = f"comp_b__{'__'.join(canon)}"

        if "excluded_volume" not in pset:
            p_names = tuple(_B_LIN_SPEC[p][0] for p in canon)
            p_bounds = tuple(_B_LIN_SPEC[p][1] for p in canon)
            roles = tuple(_B_LIN_SPEC[p][2] for p in canon)
            col_fns = tuple(_B_LIN_SPEC[p][3] for p in canon)

            def _design(X: np.ndarray, fns=col_fns) -> np.ndarray:
                return np.column_stack([fn(X) for fn in fns])

            def _eval_lin(params: np.ndarray, X: np.ndarray, fns=col_fns) -> np.ndarray:
                out = np.zeros(X.shape[0], dtype=float)
                for idx, fn in enumerate(fns):
                    out += params[idx] * fn(X)
                return out

            spec = MechanismSpec(
                mech_id=dyn_id,
                world_id=world_id,
                primitives=canon,
                param_names=p_names,
                param_bounds=p_bounds,
                abstract_roles=roles,
                is_composite_unseen=False,
                description=f"Composed {len(canon)}-primitive EOS candidate",
            )
            return _MechanismImpl(spec=spec, eval_fn=_eval_lin, design_fn=_design)

        # Nonlinear composition with excluded_volume: parameter order (R, b, *rest_lin)
        others = tuple(p for p in canon if p != "excluded_volume")
        p_names = ("R", "b") + tuple(_B_LIN_SPEC[p][0] for p in others)
        lin_bounds = ((0.2, 4.0),) + tuple(_B_LIN_SPEC[p][1] for p in others)
        p_bounds = ((0.2, 4.0), (0.05, 0.70)) + tuple(_B_LIN_SPEC[p][1] for p in others)
        roles = tuple(
            "hard_core_exclusion" if p == "excluded_volume" else _B_LIN_SPEC[p][2]
            for p in canon
        )
        other_fns = tuple(_B_LIN_SPEC[p][3] for p in others)

        def _eval_nl(params: np.ndarray, X: np.ndarray, fns=other_fns) -> np.ndarray:
            out = params[0] * X[:, 1] / np.maximum(X[:, 0] - params[1], 0.1)
            for idx, fn in enumerate(fns):
                out += params[2 + idx] * fn(X)
            return out

        def _init_nl(X: np.ndarray, y: np.ndarray, fns=other_fns, lb=lin_bounds) -> list[np.ndarray]:
            return _init_b_grid(X, y, lambda Z: [fn(Z) for fn in fns], lb)

        spec = MechanismSpec(
            mech_id=dyn_id,
            world_id=world_id,
            primitives=canon,
            param_names=p_names,
            param_bounds=p_bounds,
            abstract_roles=roles,
            is_composite_unseen=False,
            description=f"Composed {len(canon)}-primitive EOS candidate",
        )
        return _MechanismImpl(spec=spec, eval_fn=_eval_nl, init_fn=_init_nl)

    def _analytic_violation_b(
        prior: PriorContract,
        pred_fn: Callable[[np.ndarray], np.ndarray],
        X: np.ndarray,
    ) -> float:
        """Pure forward EOS invariant check (ZERO fit_mechanism calls)."""
        V = np.maximum(X[:, 0], 1e-6)
        T = np.maximum(X[:, 1], 1e-6)
        y0 = pred_fn(X)
        h = 1e-3

        Vp = X.copy(); Vp[:, 0] += h
        Vm = X.copy(); Vm[:, 0] = np.maximum(Vm[:, 0] - h, 0.05)
        dP_dV = (pred_fn(Vp) - pred_fn(Vm)) / np.maximum(Vp[:, 0] - Vm[:, 0], 1e-6)
        d2P_dV2 = (pred_fn(Vp) - 2.0 * y0 + pred_fn(Vm)) / (h * h)

        if prior.base_mech_id == "b_wrong_linear_v":
            # Linear-volume prior claims dP/dV >= 0.25 and d2P/dV2 == 0.
            slope_viol = float(np.sqrt(np.mean(np.maximum(0.25 - dP_dV, 0.0) ** 2)))
            curv_viol = float(np.sqrt(np.mean((d2P_dV2 * 0.25) ** 2)))
            return float(np.sqrt(slope_viol**2 + curv_viol**2))

        # Ideal gas prior claims Z = P*V/T is constant in [0.2, 4.0] across (V, T).
        R_eff = y0 * V / T
        scale = float(np.mean(T / V))
        const_viol = float(np.std(R_eff) * scale)
        low_viol = float(np.sqrt(np.mean(np.maximum(0.2 - R_eff, 0.0) ** 2)) * scale)
        high_viol = float(np.sqrt(np.mean(np.maximum(R_eff - 4.0, 0.0) ** 2)) * scale)
        mono_viol = float(np.sqrt(np.mean(np.maximum(dP_dV, 0.0) ** 2)))
        return float(np.sqrt(const_viol**2 + low_viol**2 + high_viol**2 + mono_viol**2))

    mechanisms = (
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_ideal_gas",
                world_id=world_id,
                primitives=("ideal_pv",),
                param_names=("R",),
                param_bounds=((0.2, 4.0),),
                abstract_roles=("ideal_gas_scaling",),
                description="Ideal gas law: P = R*T/V",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 1] / X[:, 0],
            design_fn=lambda X: np.column_stack([X[:, 1] / X[:, 0]]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_excluded_vol",
                world_id=world_id,
                primitives=("excluded_volume",),
                param_names=("R", "b"),
                param_bounds=((0.2, 4.0), (0.05, 0.70)),
                abstract_roles=("hard_core_exclusion",),
                description="Hard-sphere excluded volume EOS: P = R*T/(V - b)",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 1] / np.maximum(X[:, 0] - p[1], 0.1),
            init_fn=lambda X, y: _init_b_grid(X, y, lambda _: [], ((0.2, 4.0),)),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_ideal_attraction",
                world_id=world_id,
                primitives=("ideal_pv", "vdw_attraction"),
                param_names=("R", "a"),
                param_bounds=((0.2, 4.0), (0.1, 6.0)),
                abstract_roles=("ideal_gas_scaling", "attractive_cohesion"),
                description="Attractive ideal gas correction: P = R*T/V - a/V^2",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 1] / X[:, 0] - p[1] / (X[:, 0] ** 2),
            design_fn=lambda X: np.column_stack([X[:, 1] / X[:, 0], -1.0 / (X[:, 0] ** 2)]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_vdw_full",
                world_id=world_id,
                primitives=("excluded_volume", "vdw_attraction"),
                param_names=("R", "b", "a"),
                param_bounds=((0.2, 4.0), (0.05, 0.70), (0.1, 6.0)),
                abstract_roles=("hard_core_exclusion", "attractive_cohesion"),
                description="Van der Waals EOS: P = R*T/(V - b) - a/V^2",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 1] / np.maximum(X[:, 0] - p[1], 0.1) - p[2] / (X[:, 0] ** 2)
            ),
            init_fn=lambda X, y: _init_b_grid(
                X, y, lambda Z: [-1.0 / (Z[:, 0] ** 2)], ((0.2, 4.0), (0.1, 6.0))
            ),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_virial_cubic",
                world_id=world_id,
                primitives=("ideal_pv", "virial_cubic"),
                param_names=("R", "c"),
                param_bounds=((0.2, 4.0), (0.1, 6.0)),
                abstract_roles=("ideal_gas_scaling", "cubic_virial_term"),
                description="Third-order virial EOS: P = R*T/V + c*T/V^3",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 1] / X[:, 0] + p[1] * X[:, 1] / (X[:, 0] ** 3),
            design_fn=lambda X: np.column_stack([X[:, 1] / X[:, 0], X[:, 1] / (X[:, 0] ** 3)]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_excl_virial",
                world_id=world_id,
                primitives=("excluded_volume", "virial_cubic"),
                param_names=("R", "b", "c"),
                param_bounds=((0.2, 4.0), (0.05, 0.70), (0.1, 6.0)),
                abstract_roles=("hard_core_exclusion", "cubic_virial_term"),
                description="Excluded volume + cubic virial EOS: P = R*T/(V-b) + c*T/V^3",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 1] / np.maximum(X[:, 0] - p[1], 0.1)
                + p[2] * X[:, 1] / (X[:, 0] ** 3)
            ),
            init_fn=lambda X, y: _init_b_grid(
                X, y, lambda Z: [Z[:, 1] / (Z[:, 0] ** 3)], ((0.2, 4.0), (0.1, 6.0))
            ),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_counterfactual_rep",
                world_id=world_id,
                primitives=("ideal_pv", "counterfactual_repulsion"),
                param_names=("R", "d"),
                param_bounds=((0.2, 4.0), (0.1, 6.0)),
                abstract_roles=("ideal_gas_scaling", "repulsive_anomaly"),
                description="Counterfactual repulsive EOS: P = R*T/V + d/V^2",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 1] / X[:, 0] + p[1] / (X[:, 0] ** 2),
            design_fn=lambda X: np.column_stack([X[:, 1] / X[:, 0], 1.0 / (X[:, 0] ** 2)]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_excl_repulsion",
                world_id=world_id,
                primitives=("excluded_volume", "counterfactual_repulsion"),
                param_names=("R", "b", "d"),
                param_bounds=((0.2, 4.0), (0.05, 0.70), (0.1, 6.0)),
                abstract_roles=("hard_core_exclusion", "repulsive_anomaly"),
                description="Counterfactual excluded-volume repulsion EOS: P = R*T/(V-b) + d/V^2",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 1] / np.maximum(X[:, 0] - p[1], 0.1) + p[2] / (X[:, 0] ** 2)
            ),
            init_fn=lambda X, y: _init_b_grid(
                X, y, lambda Z: [1.0 / (Z[:, 0] ** 2)], ((0.2, 4.0), (0.1, 6.0))
            ),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_wrong_linear_v",
                world_id=world_id,
                primitives=("linear_v_pressure",),
                param_names=("k1", "k2"),
                param_bounds=((0.25, 4.0), (0.25, 4.0)),
                abstract_roles=("unphysical_volume_growth",),
                description="Wrong-plausible linear volume EOS: P = k1*V + k2*T",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0] + p[1] * X[:, 1],
            design_fn=lambda X: np.column_stack([X[:, 0], X[:, 1]]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_wrong_inverse_t",
                world_id=world_id,
                primitives=("inverse_t_pressure",),
                param_names=("k1", "k0"),
                param_bounds=((0.1, 20.0), (0.0, 5.0)),
                abstract_roles=("unphysical_thermal_inversion",),
                description="Wrong-plausible inverse temperature EOS: P = k1/(V*T) + k0",
            ),
            eval_fn=lambda p, X: p[0] / (X[:, 0] * X[:, 1]) + p[1],
            design_fn=lambda X: np.column_stack([1.0 / (X[:, 0] * X[:, 1]), np.ones(X.shape[0])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_unseen_vdw_virial",
                world_id=world_id,
                primitives=("excluded_volume", "vdw_attraction", "virial_cubic"),
                param_names=("R", "b", "a", "c"),
                param_bounds=((0.2, 4.0), (0.05, 0.70), (0.5, 6.0), (0.5, 6.0)),
                abstract_roles=("hard_core_exclusion", "attractive_cohesion", "cubic_virial_term"),
                is_composite_unseen=True,
                description="Gate C unseen 3-primitive composite: excluded volume + attraction + cubic virial",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 1] / np.maximum(X[:, 0] - p[1], 0.1)
                - p[2] / (X[:, 0] ** 2)
                + p[3] * X[:, 1] / (X[:, 0] ** 3)
            ),
            init_fn=lambda X, y: _init_b_grid(
                X,
                y,
                lambda Z: [-1.0 / (Z[:, 0] ** 2), Z[:, 1] / (Z[:, 0] ** 3)],
                ((0.2, 4.0), (0.5, 6.0), (0.5, 6.0)),
            ),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="b_unseen_excl_rep_virial",
                world_id=world_id,
                primitives=("excluded_volume", "counterfactual_repulsion", "virial_cubic"),
                param_names=("R", "b", "d", "c"),
                param_bounds=((0.2, 4.0), (0.05, 0.70), (0.5, 6.0), (0.5, 6.0)),
                abstract_roles=("hard_core_exclusion", "repulsive_anomaly", "cubic_virial_term"),
                is_composite_unseen=True,
                description="Gate C unseen 3-primitive composite: excluded volume + repulsion + cubic virial",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 1] / np.maximum(X[:, 0] - p[1], 0.1)
                + p[2] / (X[:, 0] ** 2)
                + p[3] * X[:, 1] / (X[:, 0] ** 3)
            ),
            init_fn=lambda X, y: _init_b_grid(
                X,
                y,
                lambda Z: [1.0 / (Z[:, 0] ** 2), Z[:, 1] / (Z[:, 0] ** 3)],
                ((0.2, 4.0), (0.5, 6.0), (0.5, 6.0)),
            ),
        ),
    )

    def _gt_resolver(
        prior_quality: PriorQuality, gate_mode: GateMode
    ) -> tuple[dict[str, str], dict[str, tuple[float, ...]], tuple[str, ...]]:
        base_p = (1.5,)
        if prior_quality == PriorQuality.CORRECT_IN_SCOPE:
            return (
                {"omega_0": "b_ideal_gas", "omega_1": "b_ideal_gas", "omega_2": "b_ideal_gas"},
                {"omega_0": base_p, "omega_1": base_p, "omega_2": base_p},
                ("omega_0", "omega_1", "omega_2"),
            )

        if gate_mode == GateMode.GATE_B_COUNTERFACTUAL_HISTORY:
            if prior_quality == PriorQuality.INCOMPLETE:
                return (
                    {
                        "omega_0": "b_ideal_gas",
                        "omega_1": "b_ideal_gas",
                        "omega_2": "b_excl_repulsion",
                    },
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (1.5, 0.45, 4.5)},
                    ("omega_0", "omega_1"),
                )
            if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
                return (
                    {
                        "omega_0": "b_counterfactual_rep",
                        "omega_1": "b_counterfactual_rep",
                        "omega_2": "b_excl_repulsion",
                    },
                    {
                        "omega_0": (1.5, 3.5),
                        "omega_1": (1.5, 5.5),
                        "omega_2": (1.5, 0.45, 4.5),
                    },
                    (),
                )
            return (
                {
                    "omega_0": "b_ideal_gas",
                    "omega_1": "b_counterfactual_rep",
                    "omega_2": "b_excl_repulsion",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (1.5, 5.5),
                    "omega_2": (1.5, 0.45, 4.5),
                },
                ("omega_0",),
            )

        if gate_mode == GateMode.GATE_C_UNSEEN_COMPOSITION:
            if prior_quality == PriorQuality.INCOMPLETE:
                return (
                    {
                        "omega_0": "b_ideal_gas",
                        "omega_1": "b_ideal_gas",
                        "omega_2": "b_unseen_vdw_virial",
                    },
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (1.5, 0.40, 3.5, 3.0)},
                    ("omega_0", "omega_1"),
                )
            if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
                return (
                    {
                        "omega_0": "b_unseen_vdw_virial",
                        "omega_1": "b_unseen_vdw_virial",
                        "omega_2": "b_unseen_excl_rep_virial",
                    },
                    {
                        "omega_0": (1.5, 0.40, 3.5, 3.0),
                        "omega_1": (1.5, 0.40, 3.5, 3.0),
                        "omega_2": (1.5, 0.40, 3.5, 3.0),
                    },
                    (),
                )
            return (
                {
                    "omega_0": "b_ideal_gas",
                    "omega_1": "b_unseen_vdw_virial",
                    "omega_2": "b_unseen_excl_rep_virial",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (1.5, 0.40, 3.5, 3.0),
                    "omega_2": (1.5, 0.40, 3.5, 3.0),
                },
                ("omega_0",),
            )

        # STANDARD and GATE_A_FORMULA_STRIPPED
        if prior_quality == PriorQuality.INCOMPLETE:
            return (
                {"omega_0": "b_ideal_gas", "omega_1": "b_ideal_gas", "omega_2": "b_vdw_full"},
                {"omega_0": base_p, "omega_1": base_p, "omega_2": (1.5, 0.30, 5.2)},
                ("omega_0", "omega_1"),
            )
        if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
            return (
                {"omega_0": "b_vdw_full", "omega_1": "b_vdw_full", "omega_2": "b_virial_cubic"},
                {
                    "omega_0": (1.5, 0.30, 5.2),
                    "omega_1": (1.5, 0.30, 5.2),
                    "omega_2": (1.5, 2.5),
                },
                (),
            )
        if prior_quality == PriorQuality.OUTDATED:
            return (
                {"omega_0": "b_ideal_gas", "omega_1": "b_vdw_full", "omega_2": "b_virial_cubic"},
                {
                    "omega_0": base_p,
                    "omega_1": (1.5, 0.30, 5.2),
                    "omega_2": (1.5, 2.8),
                },
                ("omega_0",),
            )
        return (
            {"omega_0": "b_ideal_gas", "omega_1": "b_vdw_full", "omega_2": "b_vdw_full"},
            {
                "omega_0": base_p,
                "omega_1": (1.5, 0.30, 5.2),
                "omega_2": (1.5, 0.30, 5.2),
            },
            ("omega_0",),
        )

    return Microworld(
        world_id=world_id,
        feature_names=feat,
        scopes=scopes,
        primitives=primitives,
        mechanisms=mechanisms,
        gt_resolver=_gt_resolver,
        composer_fn=_compose_b,
        analytic_violation_fn=_analytic_violation_b,
    )


# =============================================================================
# World C: Growth, Saturation & Feedback (x, t -> dx/dt)
# =============================================================================


def _build_world_c() -> Microworld:
    world_id = "world_c_growth"
    feat = ("x", "t")
    scopes = (
        ScopeRegion(
            scope_id="omega_0",
            world_id=world_id,
            description="Mid-density population regime",
            feature_names=feat,
            bounds=((0.35, 0.80), (0.0, TWO_PI)),
            exp_cost=1.0,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_1",
            world_id=world_id,
            description="Low-density population regime",
            feature_names=feat,
            bounds=((0.04, 0.28), (0.0, TWO_PI)),
            exp_cost=1.5,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_2",
            world_id=world_id,
            description="High-density population regime",
            feature_names=feat,
            bounds=((0.90, 1.45), (0.0, TWO_PI)),
            exp_cost=2.0,
            is_safe=True,
        ),
    )

    primitives = (
        "linear_growth",
        "logistic_saturation",
        "allee_threshold",
        "power_saturation",
        "seasonal_capacity",
        "harvest_shock",
        "exponential_only",
        "constant_rate",
    )

    def _harvest_term(x: np.ndarray) -> np.ndarray:
        x2 = x * x
        return x2 / (x2 + 0.16)

    def _init_allee_logistic(X: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        x = X[:, 0]
        cands: list[np.ndarray] = []
        for A_val in (0.12, 0.22, 0.30):
            for K_val in (0.9, 1.2, 1.5):
                basis = x * (1.0 - x / K_val) * (x / A_val - 1.0)
                r_p, _, _ = _bounded_linear_fit(basis.reshape(-1, 1), y, ((0.5, 16.0),))
                cands.append(np.array([r_p[0], K_val, A_val], dtype=float))
        return cands

    def _init_power_sat(X: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        x = X[:, 0]
        cands: list[np.ndarray] = []
        for theta_val in (1.8, 2.6, 3.5):
            for K_val in (0.9, 1.15, 1.5):
                basis = x * (1.0 - np.power(np.maximum(x, 1e-6) / K_val, theta_val))
                r_p, _, _ = _bounded_linear_fit(basis.reshape(-1, 1), y, ((0.2, 6.0),))
                cands.append(np.array([r_p[0], K_val, theta_val], dtype=float))
        return cands

    def _init_power_harvest(X: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        x = X[:, 0]
        ht = _harvest_term(x)
        cands: list[np.ndarray] = []
        for theta_val in (2.0, 3.0, 3.8):
            for K_val in (0.95, 1.15, 1.4):
                b1 = x * (1.0 - np.power(np.maximum(x, 1e-6) / K_val, theta_val))
                D = np.column_stack([b1, -ht])
                lp, _, _ = _bounded_linear_fit(D, y, ((0.2, 6.0), (0.1, 4.0)))
                cands.append(np.array([lp[0], K_val, theta_val, lp[1]], dtype=float))
        return cands

    def _init_allee_harvest(X: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        x = X[:, 0]
        ht = _harvest_term(x)
        cands: list[np.ndarray] = []
        for A_val in (0.12, 0.22, 0.30):
            D = np.column_stack([x * (x / A_val - 1.0), -ht])
            lp, _, _ = _bounded_linear_fit(D, y, ((0.5, 8.0), (0.1, 4.0)))
            cands.append(np.array([lp[0], A_val, lp[1]], dtype=float))
        return cands

    def _init_unseen_allee_season_harvest(X: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        x, t = X[:, 0], X[:, 1]
        ht = _harvest_term(x)
        cands: list[np.ndarray] = []
        for A_val in (0.12, 0.22, 0.30):
            D = np.column_stack([x * (x / A_val - 1.0), x * np.cos(t), -ht])
            lp, _, _ = _bounded_linear_fit(D, y, ((0.5, 8.0), (0.5, 4.0), (0.2, 4.0)))
            cands.append(np.array([lp[0], A_val, lp[1], lp[2]], dtype=float))
        return cands

    # General label-blind dynamic composer for World C
    _C_ROLE: dict[str, str] = {
        "linear_growth": "intrinsic_growth",
        "logistic_saturation": "quadratic_saturation",
        "allee_threshold": "critical_threshold",
        "power_saturation": "power_law_saturation",
        "seasonal_capacity": "seasonal_forcing",
        "harvest_shock": "external_extraction",
        "exponential_only": "unbounded_growth",
        "constant_rate": "density_independent_drift",
    }
    _C_LIN_TERM: dict[str, tuple[str, tuple[float, float], Callable[[np.ndarray], np.ndarray]]] = {
        "linear_growth": ("r", (0.2, 6.0), lambda X: X[:, 0]),
        "logistic_saturation": ("s", (0.1, 6.0), lambda X: -(X[:, 0] ** 2)),
        "power_saturation": ("s_p", (0.1, 6.0), lambda X: -(X[:, 0] ** 3)),
        "seasonal_capacity": ("m", (-4.0, 4.0), lambda X: X[:, 0] * np.cos(X[:, 1])),
        "harvest_shock": ("h", (0.1, 4.0), lambda X: -_harvest_term(X[:, 0])),
        "exponential_only": ("r_exp", (0.1, 6.0), lambda X: X[:, 0]),
        "constant_rate": ("c0", (-4.0, 4.0), lambda X: np.ones(X.shape[0], dtype=float)),
    }
    _C_CONTRADICTIONS = (
        frozenset(("linear_growth", "exponential_only")),
        frozenset(("allee_threshold", "exponential_only")),
    )

    def _compose_c(canon: tuple[str, ...]) -> _MechanismImpl | None:
        pset = frozenset(canon)
        if any(pair.issubset(pset) for pair in _C_CONTRADICTIONS):
            return None
        dyn_id = f"comp_c__{'__'.join(canon)}"
        roles = tuple(_C_ROLE[p] for p in canon)

        # Standalone power_saturation (without linear_growth or allee_threshold) carries intrinsic r*x
        needs_intrinsic_x = (
            ("power_saturation" in pset)
            and ("linear_growth" not in pset)
            and ("allee_threshold" not in pset)
            and ("exponential_only" not in pset)
        )

        if "allee_threshold" not in pset:
            p_names_list: list[str] = []
            p_bounds_list: list[tuple[float, float]] = []
            col_fns_list: list[Callable[[np.ndarray], np.ndarray]] = []
            if needs_intrinsic_x:
                p_names_list.append("r")
                p_bounds_list.append((0.2, 6.0))
                col_fns_list.append(lambda X: X[:, 0])
            for p in canon:
                nm, bd, fn = _C_LIN_TERM[p]
                p_names_list.append(nm)
                p_bounds_list.append(bd)
                col_fns_list.append(fn)

            col_fns = tuple(col_fns_list)

            def _design(X: np.ndarray, fns=col_fns) -> np.ndarray:
                return np.column_stack([fn(X) for fn in fns])

            def _eval_lin(params: np.ndarray, X: np.ndarray, fns=col_fns) -> np.ndarray:
                out = np.zeros(X.shape[0], dtype=float)
                for idx, fn in enumerate(fns):
                    out += params[idx] * fn(X)
                return out

            spec = MechanismSpec(
                mech_id=dyn_id,
                world_id=world_id,
                primitives=canon,
                param_names=tuple(p_names_list),
                param_bounds=tuple(p_bounds_list),
                abstract_roles=roles,
                is_composite_unseen=False,
                description=f"Composed {len(canon)}-primitive growth candidate",
            )
            return _MechanismImpl(spec=spec, eval_fn=_eval_lin, design_fn=_design)

        # Nonlinear composition with allee_threshold: params (r_a, A, *other_lin)
        others = tuple(p for p in canon if p != "allee_threshold")
        p_names = ("r", "A") + tuple(_C_LIN_TERM[p][0] for p in others)
        lin_bounds = ((0.5, 10.0),) + tuple(_C_LIN_TERM[p][1] for p in others)
        p_bounds = ((0.5, 10.0), (0.08, 0.38)) + tuple(_C_LIN_TERM[p][1] for p in others)
        other_fns = tuple(_C_LIN_TERM[p][2] for p in others)

        def _eval_nl(params: np.ndarray, X: np.ndarray, fns=other_fns) -> np.ndarray:
            out = params[0] * X[:, 0] * (X[:, 0] / params[1] - 1.0)
            for idx, fn in enumerate(fns):
                out += params[2 + idx] * fn(X)
            return out

        def _init_nl(X: np.ndarray, y: np.ndarray, fns=other_fns, lb=lin_bounds) -> list[np.ndarray]:
            x = X[:, 0]
            cands: list[np.ndarray] = []
            for A_val in (0.12, 0.22, 0.30):
                cols = [x * (x / A_val - 1.0)] + [fn(X) for fn in fns]
                D = np.column_stack(cols)
                lp, _, _ = _bounded_linear_fit(D, y, lb)
                cands.append(np.array([lp[0], A_val, *lp[1:]], dtype=float))
            return cands

        spec = MechanismSpec(
            mech_id=dyn_id,
            world_id=world_id,
            primitives=canon,
            param_names=p_names,
            param_bounds=p_bounds,
            abstract_roles=roles,
            is_composite_unseen=False,
            description=f"Composed {len(canon)}-primitive growth candidate",
        )
        return _MechanismImpl(spec=spec, eval_fn=_eval_nl, init_fn=_init_nl)

    def _analytic_violation_c(
        prior: PriorContract,
        pred_fn: Callable[[np.ndarray], np.ndarray],
        X: np.ndarray,
    ) -> float:
        """Pure forward growth-rate invariant check (ZERO fit_mechanism calls)."""
        x = np.maximum(X[:, 0], 1e-4)
        y0 = pred_fn(X)
        g0 = y0 / x
        h = 1e-3

        Xp = X.copy(); Xp[:, 0] += h
        Xm = X.copy(); Xm[:, 0] = np.maximum(Xm[:, 0] - h, 1e-4)
        gp = pred_fn(Xp) / Xp[:, 0]
        gm = pred_fn(Xm) / Xm[:, 0]
        dx = np.maximum(Xp[:, 0] - Xm[:, 0], 1e-6)
        dg_dx = (gp - gm) / dx
        d2g_dx2 = (gp - 2.0 * g0 + gm) / ((0.5 * dx) ** 2)

        Tp = X.copy(); Tp[:, 1] += h
        Tm = X.copy(); Tm[:, 1] -= h
        dy_dt = (pred_fn(Tp) - pred_fn(Tm)) / (2.0 * h)
        time_viol = float(np.sqrt(np.mean(dy_dt ** 2)))

        if prior.base_mech_id == "c_wrong_exponential":
            # Exponential claims per-capita growth g = (dx/dt)/x is constant > 0.1.
            const_viol = float(np.std(g0) * np.mean(x))
            neg_viol = float(np.sqrt(np.mean(np.maximum(0.1 - g0, 0.0) ** 2)) * np.mean(x))
            return float(np.sqrt(const_viol**2 + neg_viol**2 + time_viol**2))

        # Logistic claims per-capita growth g(x) = r - s*x is linear in x with dg/dx <= -0.1,
        # zero curvature d2g/dx2 == 0, and time-invariant.
        span_x = max(float(np.ptp(x)), 0.25)
        curv_viol = float(np.sqrt(np.mean((d2g_dx2 * span_x * np.mean(x) * 0.35) ** 2)))
        slope_viol = float(np.sqrt(np.mean(np.maximum(dg_dx + 0.1, 0.0) ** 2)) * np.mean(x))
        return float(np.sqrt(curv_viol**2 + slope_viol**2 + time_viol**2))

    mechanisms = (
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_base_logistic",
                world_id=world_id,
                primitives=("linear_growth", "logistic_saturation"),
                param_names=("r", "s"),
                param_bounds=((0.2, 6.0), (0.1, 6.0)),
                abstract_roles=("intrinsic_growth", "quadratic_saturation"),
                description="Logistic growth: dx/dt = r*x - s*x^2 (K = r/s)",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0] - p[1] * (X[:, 0] ** 2),
            design_fn=lambda X: np.column_stack([X[:, 0], -(X[:, 0] ** 2)]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_allee_logistic",
                world_id=world_id,
                primitives=("linear_growth", "logistic_saturation", "allee_threshold"),
                param_names=("r", "K", "A"),
                param_bounds=((0.5, 16.0), (0.6, 2.5), (0.08, 0.38)),
                abstract_roles=("intrinsic_growth", "quadratic_saturation", "critical_threshold"),
                description="Allee-effect logistic growth: dx/dt = r*x*(1 - x/K)*(x/A - 1)",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0] * (1.0 - X[:, 0] / p[1]) * (X[:, 0] / p[2] - 1.0),
            init_fn=_init_allee_logistic,
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_power_saturation",
                world_id=world_id,
                primitives=("linear_growth", "power_saturation"),
                param_names=("r", "K", "theta"),
                param_bounds=((0.2, 6.0), (0.6, 2.5), (1.5, 4.5)),
                abstract_roles=("intrinsic_growth", "power_law_saturation"),
                description="Theta-logistic growth: dx/dt = r*x*(1 - (x/K)^theta)",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 0] * (1.0 - np.power(np.maximum(X[:, 0], 1e-6) / p[1], p[2]))
            ),
            init_fn=_init_power_sat,
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_seasonal_logistic",
                world_id=world_id,
                primitives=("linear_growth", "logistic_saturation", "seasonal_capacity"),
                param_names=("r", "s", "m"),
                param_bounds=((0.2, 6.0), (0.1, 6.0), (-4.0, 4.0)),
                abstract_roles=("intrinsic_growth", "quadratic_saturation", "seasonal_forcing"),
                description="Seasonal-capacity logistic: dx/dt = r*x - s*x^2 + m*x*cos(t)",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 0] - p[1] * (X[:, 0] ** 2) + p[2] * X[:, 0] * np.cos(X[:, 1])
            ),
            design_fn=lambda X: np.column_stack([X[:, 0], -(X[:, 0] ** 2), X[:, 0] * np.cos(X[:, 1])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_harvest_logistic",
                world_id=world_id,
                primitives=("linear_growth", "logistic_saturation", "harvest_shock"),
                param_names=("r", "s", "h"),
                param_bounds=((0.2, 6.0), (0.1, 6.0), (0.1, 4.0)),
                abstract_roles=("intrinsic_growth", "quadratic_saturation", "external_extraction"),
                description="Harvested logistic growth: dx/dt = r*x - s*x^2 - h*x^2/(x^2 + 0.16)",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0] - p[1] * (X[:, 0] ** 2) - p[2] * _harvest_term(X[:, 0]),
            design_fn=lambda X: np.column_stack([X[:, 0], -(X[:, 0] ** 2), -_harvest_term(X[:, 0])]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_allee_harvest",
                world_id=world_id,
                primitives=("linear_growth", "allee_threshold", "harvest_shock"),
                param_names=("r", "A", "h"),
                param_bounds=((0.5, 8.0), (0.08, 0.38), (0.1, 4.0)),
                abstract_roles=("intrinsic_growth", "critical_threshold", "external_extraction"),
                description="Allee growth with harvesting: dx/dt = r*x*(x/A - 1) - h*x^2/(x^2+0.16)",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0] * (X[:, 0] / p[1] - 1.0) - p[2] * _harvest_term(X[:, 0]),
            init_fn=_init_allee_harvest,
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_power_harvest",
                world_id=world_id,
                primitives=("linear_growth", "power_saturation", "harvest_shock"),
                param_names=("r", "K", "theta", "h"),
                param_bounds=((0.2, 6.0), (0.6, 2.5), (1.5, 4.5), (0.1, 4.0)),
                abstract_roles=("intrinsic_growth", "power_law_saturation", "external_extraction"),
                description="Theta-logistic with harvesting shock",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 0] * (1.0 - np.power(np.maximum(X[:, 0], 1e-6) / p[1], p[2]))
                - p[3] * _harvest_term(X[:, 0])
            ),
            init_fn=_init_power_harvest,
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_wrong_exponential",
                world_id=world_id,
                primitives=("exponential_only",),
                param_names=("r",),
                param_bounds=((0.1, 6.0),),
                abstract_roles=("unbounded_growth",),
                description="Wrong-plausible Malthusian exponential: dx/dt = r*x",
            ),
            eval_fn=lambda p, X: p[0] * X[:, 0],
            design_fn=lambda X: np.column_stack([X[:, 0]]),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_wrong_constant",
                world_id=world_id,
                primitives=("constant_rate",),
                param_names=("c0",),
                param_bounds=((-4.0, 4.0),),
                abstract_roles=("density_independent_drift",),
                description="Wrong-plausible constant drift: dx/dt = c0",
            ),
            eval_fn=lambda p, X: np.full(X.shape[0], p[0], dtype=float),
            design_fn=lambda X: np.ones((X.shape[0], 1), dtype=float),
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_unseen_allee_season_harvest",
                world_id=world_id,
                primitives=("allee_threshold", "seasonal_capacity", "harvest_shock"),
                param_names=("r", "A", "m", "h"),
                param_bounds=((0.5, 8.0), (0.08, 0.38), (0.5, 4.0), (0.2, 4.0)),
                abstract_roles=("critical_threshold", "seasonal_forcing", "external_extraction"),
                is_composite_unseen=True,
                description="Gate C unseen 3-primitive composite: Allee + seasonal + harvest",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 0] * (X[:, 0] / p[1] - 1.0)
                + p[2] * X[:, 0] * np.cos(X[:, 1])
                - p[3] * _harvest_term(X[:, 0])
            ),
            init_fn=_init_unseen_allee_season_harvest,
        ),
        _MechanismImpl(
            spec=MechanismSpec(
                mech_id="c_unseen_power_season_harvest",
                world_id=world_id,
                primitives=("power_saturation", "seasonal_capacity", "harvest_shock"),
                param_names=("r", "s_p", "m", "h"),
                param_bounds=((0.5, 6.0), (0.5, 6.0), (0.5, 4.0), (0.2, 4.0)),
                abstract_roles=("power_law_saturation", "seasonal_forcing", "external_extraction"),
                is_composite_unseen=True,
                description="Gate C unseen 3-primitive composite: cubic power saturation + seasonal + harvest",
            ),
            eval_fn=lambda p, X: (
                p[0] * X[:, 0]
                - p[1] * (X[:, 0] ** 3)
                + p[2] * X[:, 0] * np.cos(X[:, 1])
                - p[3] * _harvest_term(X[:, 0])
            ),
            design_fn=lambda X: np.column_stack(
                [X[:, 0], -(X[:, 0] ** 3), X[:, 0] * np.cos(X[:, 1]), -_harvest_term(X[:, 0])]
            ),
        ),
    )

    def _gt_resolver(
        prior_quality: PriorQuality, gate_mode: GateMode
    ) -> tuple[dict[str, str], dict[str, tuple[float, ...]], tuple[str, ...]]:
        base_p = (4.0, 3.6)
        if prior_quality == PriorQuality.CORRECT_IN_SCOPE:
            return (
                {
                    "omega_0": "c_base_logistic",
                    "omega_1": "c_base_logistic",
                    "omega_2": "c_base_logistic",
                },
                {"omega_0": base_p, "omega_1": base_p, "omega_2": base_p},
                ("omega_0", "omega_1", "omega_2"),
            )

        if gate_mode == GateMode.GATE_B_COUNTERFACTUAL_HISTORY:
            if prior_quality == PriorQuality.INCOMPLETE:
                return (
                    {
                        "omega_0": "c_base_logistic",
                        "omega_1": "c_base_logistic",
                        "omega_2": "c_seasonal_logistic",
                    },
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (4.0, 3.6, 3.2)},
                    ("omega_0", "omega_1"),
                )
            if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
                return (
                    {
                        "omega_0": "c_seasonal_logistic",
                        "omega_1": "c_seasonal_logistic",
                        "omega_2": "c_harvest_logistic",
                    },
                    {
                        "omega_0": (4.0, 3.6, 3.0),
                        "omega_1": (4.0, 3.6, 3.5),
                        "omega_2": (4.0, 3.6, 2.5),
                    },
                    (),
                )
            return (
                {
                    "omega_0": "c_base_logistic",
                    "omega_1": "c_seasonal_logistic",
                    "omega_2": "c_seasonal_logistic",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (4.0, 3.6, 3.5),
                    "omega_2": (4.0, 3.6, 3.2),
                },
                ("omega_0",),
            )

        if gate_mode == GateMode.GATE_C_UNSEEN_COMPOSITION:
            if prior_quality == PriorQuality.INCOMPLETE:
                return (
                    {
                        "omega_0": "c_base_logistic",
                        "omega_1": "c_base_logistic",
                        "omega_2": "c_unseen_power_season_harvest",
                    },
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (4.0, 3.0, 3.0, 2.5)},
                    ("omega_0", "omega_1"),
                )
            if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
                return (
                    {
                        "omega_0": "c_unseen_power_season_harvest",
                        "omega_1": "c_unseen_allee_season_harvest",
                        "omega_2": "c_unseen_power_season_harvest",
                    },
                    {
                        "omega_0": (4.0, 3.0, 3.0, 2.5),
                        "omega_1": (5.5, 0.22, 3.0, 1.8),
                        "omega_2": (4.0, 3.0, 3.0, 2.5),
                    },
                    (),
                )
            return (
                {
                    "omega_0": "c_base_logistic",
                    "omega_1": "c_unseen_allee_season_harvest",
                    "omega_2": "c_unseen_power_season_harvest",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (5.5, 0.22, 3.0, 1.8),
                    "omega_2": (4.0, 3.0, 3.0, 2.5),
                },
                ("omega_0",),
            )

        # STANDARD and GATE_A_FORMULA_STRIPPED
        if prior_quality == PriorQuality.INCOMPLETE:
            return (
                {
                    "omega_0": "c_base_logistic",
                    "omega_1": "c_base_logistic",
                    "omega_2": "c_power_saturation",
                },
                {"omega_0": base_p, "omega_1": base_p, "omega_2": (4.0, 1.1, 3.0)},
                ("omega_0", "omega_1"),
            )
        if prior_quality == PriorQuality.WRONG_PLAUSIBLE:
            return (
                {
                    "omega_0": "c_harvest_logistic",
                    "omega_1": "c_allee_logistic",
                    "omega_2": "c_power_saturation",
                },
                {
                    "omega_0": (4.0, 3.6, 2.2),
                    "omega_1": (12.0, 1.2, 0.24),
                    "omega_2": (4.0, 1.1, 3.0),
                },
                (),
            )
        if prior_quality == PriorQuality.OUTDATED:
            return (
                {
                    "omega_0": "c_base_logistic",
                    "omega_1": "c_allee_logistic",
                    "omega_2": "c_power_harvest",
                },
                {
                    "omega_0": base_p,
                    "omega_1": (12.0, 1.2, 0.24),
                    "omega_2": (4.0, 1.1, 3.0, 2.5),
                },
                ("omega_0",),
            )
        return (
            {
                "omega_0": "c_base_logistic",
                "omega_1": "c_allee_logistic",
                "omega_2": "c_power_saturation",
            },
            {
                "omega_0": base_p,
                "omega_1": (12.0, 1.2, 0.24),
                "omega_2": (4.0, 1.1, 3.0),
            },
            ("omega_0",),
        )

    return Microworld(
        world_id=world_id,
        feature_names=feat,
        scopes=scopes,
        primitives=primitives,
        mechanisms=mechanisms,
        gt_resolver=_gt_resolver,
        composer_fn=_compose_c,
        analytic_violation_fn=_analytic_violation_c,
    )


_WORLD_REGISTRY: dict[str, Callable[[], Microworld]] = {
    "world_a_dynamics": _build_world_a,
    "world_b_eos": _build_world_b,
    "world_c_growth": _build_world_c,
}


def list_worlds() -> tuple[str, ...]:
    """Return canonical tuple of all 3 deterministic microworld identifiers."""
    return ("world_a_dynamics", "world_b_eos", "world_c_growth")


def get_world(world_id: str, fit_loss: str = "l2") -> Microworld:
    """Create an isolated deterministic world for a canonical or Gate A identifier."""
    eff_loss = _validate_fit_loss(fit_loss)
    for canonical_id, build in _WORLD_REGISTRY.items():
        if world_id in (canonical_id, canonical_id.rsplit("_", 1)[0]):
            world = build()
            world.fit_loss = eff_loss
            return world
    raise KeyError(f"Unknown world_id '{world_id}'. Valid worlds: {list_worlds()}")
