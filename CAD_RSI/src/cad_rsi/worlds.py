"""Deterministic scientific microworlds for CAD-RSI 1-Week Minimal Kill-Gate.

Implements 3 deterministic physics/ecology microworlds:
  - world_a_dynamics: Nonlinear damped/driven oscillator dynamics (x, v, t -> a)
  - world_b_eos: Equation of state / intermolecular interactions (V, T -> P)
  - world_c_growth: Population growth, saturation, Allee & forcing (x, t -> dx/dt)
"""

from __future__ import annotations

from dataclasses import dataclass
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
    # Center ridge towards bound midpoints to remain well-behaved when n < k.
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

    # Pick best initial point by direct residual evaluation (cheap).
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
    ) -> None:
        self.world_id = world_id
        self.feature_names = feature_names
        self.scopes = scopes
        self._scope_by_id: dict[str, ScopeRegion] = {s.scope_id: s for s in scopes}
        self._primitives = primitives
        self._mechanisms = mechanisms
        self._mech_by_id: dict[str, _MechanismImpl] = {m.spec.mech_id: m for m in mechanisms}
        self._gt_resolver = gt_resolver

    def all_primitives(self) -> tuple[str, ...]:
        return self._primitives

    def candidate_library(self, include_unseen_composites: bool = True) -> list[MechanismSpec]:
        if include_unseen_composites:
            return [m.spec for m in self._mechanisms]
        return [m.spec for m in self._mechanisms if not m.spec.is_composite_unseen]

    def get_mechanism_spec(self, mech_id: str) -> MechanismSpec:
        if mech_id not in self._mech_by_id:
            raise KeyError(f"Unknown mechanism '{mech_id}' in world '{self.world_id}'")
        return self._mech_by_id[mech_id].spec

    def ground_truth_spec(
        self, prior_quality: PriorQuality, gate_mode: GateMode
    ) -> tuple[dict[str, str], dict[str, tuple[float, ...]], tuple[str, ...]]:
        return self._gt_resolver(prior_quality, gate_mode)

    def eval_mechanism(
        self, mech_id: str, params: tuple[float, ...] | np.ndarray, X: np.ndarray
    ) -> np.ndarray:
        if mech_id not in self._mech_by_id:
            raise KeyError(f"Unknown mechanism '{mech_id}' in world '{self.world_id}'")
        X_arr = _as_2d(X, len(self.feature_names))
        if X_arr.shape[0] == 0:
            return np.empty((0,), dtype=float)
        p_arr = np.asarray(params, dtype=float)
        impl = self._mech_by_id[mech_id]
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
        scope_to_mech, scope_to_params, _ = self.ground_truth_spec(prior_quality, gate_mode)
        out = np.empty((n,), dtype=float)
        scope_arr = np.asarray(scope_ids)
        for sid in self._scope_by_id:
            mask = scope_arr == sid
            if np.any(mask):
                out[mask] = self.eval_mechanism(
                    scope_to_mech[sid], scope_to_params[sid], X_arr[mask]
                )
        # Validate every scope_id was known.
        unknown = set(scope_ids) - set(self._scope_by_id.keys())
        if unknown:
            raise KeyError(f"Unknown scope_ids {unknown} for world '{self.world_id}'")
        return out

    def fit_mechanism(
        self,
        mech_id: str,
        X: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[tuple[float, ...], float, float]:
        if mech_id not in self._mech_by_id:
            raise KeyError(f"Unknown mechanism '{mech_id}' in world '{self.world_id}'")
        X_arr = _as_2d(X, len(self.feature_names))
        y_arr = np.asarray(y, dtype=float).reshape(-1)
        if X_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Mismatched X ({X_arr.shape[0]}) and y ({y_arr.shape[0]}) lengths")
        impl = self._mech_by_id[mech_id]
        if impl.design_fn is not None:
            design = impl.design_fn(X_arr)
            return _bounded_linear_fit(design, y_arr, impl.spec.param_bounds)
        x0_cands = impl.init_fn(X_arr, y_arr) if impl.init_fn is not None else None
        return _bounded_nonlinear_fit(
            impl.eval_fn, X_arr, y_arr, impl.spec.param_bounds, x0_candidates=x0_cands, rng=rng
        )

    def eval_constraint_violation(
        self,
        prior: PriorContract,
        hyp: FittedHypothesis,
        scope_id: str,
        X_probe: np.ndarray,
    ) -> float:
        """Strictly non-negative constraint violation g_k(h; Omega_j) >= 0.0.

        Uses projection RMSE of the hypothesis predictions onto the prior's
        admissible mechanism manifold on X_probe (zero signed-residual cancellation).
        Supports prior.mapping_corrupted=True by permuting input columns seen by
        the prior contract.
        """
        X_arr = _as_2d(X_probe, len(self.feature_names))
        if X_arr.shape[0] == 0:
            return 0.0

        h_mech = hyp.scope_mechanisms.get(scope_id, hyp.mech_id)
        h_params = hyp.scope_params.get(scope_id, hyp.params)
        y_hyp = self.eval_mechanism(h_mech, h_params, X_arr)

        if prior.mapping_corrupted:
            X_prior = np.roll(X_arr, shift=1, axis=1)
        else:
            X_prior = X_arr

        # Fast-path: identical mechanism without mapping corruption within bounds -> 0.0 violation.
        if (not prior.mapping_corrupted) and (h_mech == prior.base_mech_id):
            spec = self._mech_by_id[h_mech].spec
            in_bounds = all(
                (lo - 1e-9) <= float(val) <= (hi + 1e-9)
                for val, (lo, hi) in zip(h_params, spec.param_bounds)
            )
            if in_bounds:
                return 0.0

        _, proj_mse, _ = self.fit_mechanism(prior.base_mech_id, X_prior, y_hyp)
        rmse = float(np.sqrt(max(proj_mse, 0.0)))

        # If formula_lock is active and mechanisms differ structurally, include a
        # strictly non-negative structural mismatch floor.
        if prior.constraint_kind == "formula_lock" and h_mech != prior.base_mech_id:
            h_prims = set(self._mech_by_id[h_mech].spec.primitives)
            p_prims = set(prior.target_primitives)
            union = max(len(h_prims | p_prims), 1)
            jaccard_dist = 1.0 - (len(h_prims & p_prims) / union)
            rmse += 0.25 * jaccard_dist

        return float(max(rmse, 0.0))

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

        # Fallback for any out-of-tile query: assign to nearest scope box in normalized distance.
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
            description="Small amplitude, low velocity linear regime",
            feature_names=feat,
            bounds=((-0.5, 0.5), (-0.5, 0.5), (0.0, TWO_PI)),
            exp_cost=1.0,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_1",
            world_id=world_id,
            description="High velocity dissipation / forcing regime",
            feature_names=feat,
            bounds=((-0.5, 0.5), (1.2, 3.0), (0.0, TWO_PI)),
            exp_cost=1.5,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_2",
            world_id=world_id,
            description="Large displacement nonlinear / driven regime",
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
            # CORRECT_OUT_OF_SCOPE / OUTDATED under Gate B: flip textbook drag/hardening!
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
            # CORRECT_OUT_OF_SCOPE / OUTDATED under Gate C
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
        # CORRECT_OUT_OF_SCOPE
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
            description="Low density, high temperature ideal-gas regime",
            feature_names=feat,
            bounds=((4.0, 8.0), (3.0, 6.0)),
            exp_cost=1.0,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_1",
            world_id=world_id,
            description="Moderate density intermolecular interaction regime",
            feature_names=feat,
            bounds=((1.55, 2.35), (2.0, 4.5)),
            exp_cost=1.5,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_2",
            world_id=world_id,
            description="High density near-condensation / strong virial regime",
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
            # Parameter order is always (R, b, *rest)
            cands.append(np.array([lin_p[0], b_val, *lin_p[1:]], dtype=float))
        return cands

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
                    {"omega_0": base_p, "omega_1": base_p, "omega_2": (1.5, 0.45, 3.5)},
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
                        "omega_1": (1.5, 4.0),
                        "omega_2": (1.5, 0.45, 3.5),
                    },
                    (),
                )
            # CORRECT_OUT_OF_SCOPE / OUTDATED under Gate B: repulsive anomaly instead of vdW attraction!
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
        # CORRECT_OUT_OF_SCOPE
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
            description="Mid-density logistic baseline regime",
            feature_names=feat,
            bounds=((0.35, 0.80), (0.0, TWO_PI)),
            exp_cost=1.0,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_1",
            world_id=world_id,
            description="Low-density Allee threshold / seasonal regime",
            feature_names=feat,
            bounds=((0.04, 0.28), (0.0, TWO_PI)),
            exp_cost=1.5,
            is_safe=True,
        ),
        ScopeRegion(
            scope_id="omega_2",
            world_id=world_id,
            description="High-density nonlinear saturation / forcing regime",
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
            # CORRECT_OUT_OF_SCOPE / OUTDATED under Gate B: seasonal forcing instead of Allee/power!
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
        # CORRECT_OUT_OF_SCOPE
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
    )


_WORLD_REGISTRY: dict[str, Microworld] = {
    "world_a_dynamics": _build_world_a(),
    "world_b_eos": _build_world_b(),
    "world_c_growth": _build_world_c(),
}


def list_worlds() -> tuple[str, ...]:
    """Return canonical tuple of all 3 deterministic microworld identifiers."""
    return ("world_a_dynamics", "world_b_eos", "world_c_growth")


def get_world(world_id: str) -> Microworld:
    """Retrieve a deterministic Microworld instance by identifier."""
    if world_id not in _WORLD_REGISTRY:
        raise KeyError(f"Unknown world_id '{world_id}'. Valid worlds: {list_worlds()}")
    return _WORLD_REGISTRY[world_id]
