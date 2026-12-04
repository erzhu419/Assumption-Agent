"""Orthogonal 3D Information-Quality Data Generator for CAD-RSI Kill-Gate.

Orthogonally parameterizes:
  - q_fid: Measurement fidelity (noise_std, outlier_rate, measurement_bias)
  - q_sel: Selection/optimality purity (expert_fraction / high-leverage sampling)
  - q_id:  Structural identifiability (initial scope coverage across omega_0..omega_2)

Enforces strict provenance tagging:
  - REAL_OBSERVATION for initial observations & active real experiments
  - THEORY_SIMULATION for theory-simulated planning predictions
"""

from __future__ import annotations

import numpy as np

from cad_rsi.types import (
    DataProvenance,
    FittedHypothesis,
    GateMode,
    InfoQualitySpec,
    ObservationPoint,
    PriorQuality,
)
from cad_rsi.worlds import Microworld

_Q_ID_CONFIG: dict[str, tuple[float, tuple[int, ...]]] = {
    "low": (0.33, (0,)),
    "mid": (0.67, (0, 1)),
    "full": (1.0, (0, 1, 2)),
}


def get_info_quality_specs(q_id_level: str = "full") -> dict[str, InfoQualitySpec]:
    """Build the 4 orthogonal (q_fid x q_sel) conditions at the given q_id_level."""
    if q_id_level not in _Q_ID_CONFIG:
        raise ValueError(
            f"Invalid q_id_level '{q_id_level}'. Must be one of {tuple(_Q_ID_CONFIG.keys())}."
        )
    q_id, covered = _Q_ID_CONFIG[q_id_level]

    # High fidelity vs Low fidelity parameters (strictly independent of q_sel & q_id)
    fid_high = dict(q_fid=0.90, noise_std=0.05, outlier_rate=0.0, measurement_bias=0.0)
    fid_low = dict(q_fid=0.30, noise_std=0.30, outlier_rate=0.12, measurement_bias=0.20)

    # High selectivity vs Low selectivity parameters (strictly independent of q_fid & q_id)
    sel_high = dict(q_sel=0.90, expert_fraction=0.85)
    sel_low = dict(q_sel=0.25, expert_fraction=0.20)

    return {
        "HH": InfoQualitySpec(
            condition_id="HH",
            q_id=q_id,
            covered_scope_indices=covered,
            **fid_high,
            **sel_high,
        ),
        "HL": InfoQualitySpec(
            condition_id="HL",
            q_id=q_id,
            covered_scope_indices=covered,
            **fid_high,
            **sel_low,
        ),
        "LH": InfoQualitySpec(
            condition_id="LH",
            q_id=q_id,
            covered_scope_indices=covered,
            **fid_low,
            **sel_high,
        ),
        "LL": InfoQualitySpec(
            condition_id="LL",
            q_id=q_id,
            covered_scope_indices=covered,
            **fid_low,
            **sel_low,
        ),
    }


def _sample_single_point_with_selectivity(
    world: Microworld,
    scope_id: str,
    expert_fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw a point inside scope_id respecting q_sel (expert_fraction).

    High-selectivity draws cover the full discriminative range (favoring high-leverage
    boundary/spread positions); low-selectivity draws cluster in a narrow interior box
    that yields weaker mechanism separation without changing measurement fidelity.
    """
    scope = next(s for s in world.scopes if s.scope_id == scope_id)
    lows = np.array([b[0] for b in scope.bounds], dtype=float)
    highs = np.array([b[1] for b in scope.bounds], dtype=float)
    widths = highs - lows

    if rng.random() < expert_fraction:
        # Informative / high-leverage draw across full bounds (slight beta U-shape emphasis)
        u = rng.beta(0.65, 0.65, size=len(scope.bounds))
        return lows + u * widths

    # Low-selectivity draw clustered in the middle 35% of the scope
    center = 0.5 * (lows + highs)
    half_span = 0.175 * widths
    return rng.uniform(center - half_span, center + half_span)


def _apply_measurement_model(
    y_true: float,
    info_spec: InfoQualitySpec,
    rng: np.random.Generator,
) -> tuple[float, bool]:
    """Apply additive Gaussian noise, measurement bias, and sparse heavy-tailed outliers."""
    y_obs = float(y_true) + float(info_spec.measurement_bias)
    if info_spec.noise_std > 0.0:
        y_obs += float(rng.normal(0.0, info_spec.noise_std))
    is_outlier = False
    if info_spec.outlier_rate > 0.0 and rng.random() < info_spec.outlier_rate:
        is_outlier = True
        sign = 1.0 if rng.random() >= 0.5 else -1.0
        scale = max(abs(float(y_true)), 1.0)
        y_obs += sign * float(rng.uniform(2.5, 4.5)) * scale
    return float(y_obs), is_outlier


def generate_initial_observations(
    world: Microworld,
    prior_quality: PriorQuality,
    gate_mode: GateMode,
    info_spec: InfoQualitySpec,
    n_obs: int,
    rng: np.random.Generator,
) -> list[ObservationPoint]:
    """Generate initial empirical REAL_OBSERVATION points under info_spec."""
    if n_obs <= 0:
        return []
    covered_scopes = [world.scopes[idx] for idx in info_spec.covered_scope_indices]
    if not covered_scopes:
        raise ValueError("info_spec.covered_scope_indices cannot be empty")

    # Round-robin scope assignment ensures balanced coverage across covered scopes.
    points_x: list[np.ndarray] = []
    scope_ids: list[str] = []
    costs: list[float] = []
    for i in range(n_obs):
        scope = covered_scopes[i % len(covered_scopes)]
        pt = _sample_single_point_with_selectivity(
            world, scope.scope_id, info_spec.expert_fraction, rng
        )
        points_x.append(pt)
        scope_ids.append(scope.scope_id)
        costs.append(scope.exp_cost)

    X_arr = np.vstack(points_x)
    y_true_arr = world.eval_ground_truth(X_arr, scope_ids, prior_quality, gate_mode)

    observations: list[ObservationPoint] = []
    for i in range(n_obs):
        y_obs, is_outlier = _apply_measurement_model(float(y_true_arr[i]), info_spec, rng)
        observations.append(
            ObservationPoint(
                x=tuple(float(v) for v in X_arr[i]),
                y=y_obs,
                scope_id=scope_ids[i],
                provenance=DataProvenance.REAL_OBSERVATION,
                is_outlier=is_outlier,
                cost=float(costs[i]),
                source_tag="init",
            )
        )
    return observations


def query_real_experiment(
    world: Microworld,
    x: tuple[float, ...] | np.ndarray,
    prior_quality: PriorQuality,
    gate_mode: GateMode,
    info_spec: InfoQualitySpec,
    rng: np.random.Generator,
    source_tag: str = "active_exp",
) -> ObservationPoint:
    """Execute one real physical experiment at x, returning a REAL_OBSERVATION datum."""
    x_arr = np.asarray(x, dtype=float).reshape(1, len(world.feature_names))
    scope_id = world.classify_scope(x_arr)[0]
    scope = next(s for s in world.scopes if s.scope_id == scope_id)
    y_true = float(world.eval_ground_truth(x_arr, [scope_id], prior_quality, gate_mode)[0])
    y_obs, is_outlier = _apply_measurement_model(y_true, info_spec, rng)
    return ObservationPoint(
        x=tuple(float(v) for v in x_arr[0]),
        y=y_obs,
        scope_id=scope_id,
        provenance=DataProvenance.REAL_OBSERVATION,
        is_outlier=is_outlier,
        cost=float(scope.exp_cost),
        source_tag=source_tag,
    )


def simulate_theory_predictions(
    world: Microworld,
    hyp: FittedHypothesis,
    X: np.ndarray,
    scope_ids: list[str],
) -> list[ObservationPoint]:
    """Generate THEORY_SIMULATION points from a candidate hypothesis for planning only.

    Strictly tagged DataProvenance.THEORY_SIMULATION so assert_real_provenance()
    blocks any attempt to leak simulated points into empirical updates or SPRT.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.size == 0:
        return []
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(1, len(world.feature_names))
    n = X_arr.shape[0]
    if len(scope_ids) != n:
        raise ValueError(f"len(scope_ids)={len(scope_ids)} != len(X)={n}")

    y_pred = np.empty((n,), dtype=float)
    scope_arr = np.asarray(scope_ids)
    for sid in set(scope_ids):
        mask = scope_arr == sid
        mech_id = hyp.scope_mechanisms.get(sid, hyp.mech_id)
        params = hyp.scope_params.get(sid, hyp.params)
        y_pred[mask] = world.eval_mechanism(mech_id, params, X_arr[mask])

    return [
        ObservationPoint(
            x=tuple(float(v) for v in X_arr[i]),
            y=float(y_pred[i]),
            scope_id=scope_ids[i],
            provenance=DataProvenance.THEORY_SIMULATION,
            is_outlier=False,
            cost=0.0,
            source_tag=f"sim:{hyp.mech_id}",
        )
        for i in range(n)
    ]
