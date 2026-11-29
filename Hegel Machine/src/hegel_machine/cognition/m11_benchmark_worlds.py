"""Zero-leakage hidden scientific world benchmarks and offline evaluation for Hegel Machine M11.

Strict Anti-Leakage & Decoupling Invariants:
  1. This module imports ONLY `.m11_contracts`, Python stdlib, and `numpy`. It NEVER imports
     `m11_theory_state`, `m11_revision_blanket`, or `m11_dialectical_engine` at module scope.
  2. Every `WorldObservation` emitted to an online theory engine contains ONLY observable features,
     noisy empirical targets, neutral domain/evidence IDs, causal intervention metadata (`is_interventional`,
     `intervened_var`), and pre-specified immutable `tolerance` (`noise_std_hint=None`, `observable_context={}`).
  3. Ground-truth equations, law family names, causal DAGs, and expected stage capabilities live
     exclusively inside `HiddenWorldEpisode.oracle_audit_metadata` and `heldout_probes`, which are
     NEVER passed to `hegel_step(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any

import numpy as np

from .m11_contracts import (
    EXTRAPOLATED_UNVERIFIED,
    FORBIDDEN_OBSERVATION_KEYS,
    VALID_IN_SCOPE,
    ActiveQueryOracleFn,
    EvaluationProbe,
    M11StepReport,
    WorldObservation,
    is_certificate_currently_valid,
)

REGIME_I_CONTROLLED_DEV = "Regime I: Controlled Development Evidence"
REGIME_II_PROSPECTIVE_CONFIRMATION = "Regime II: Prospective Unexposed Confirmation"


# Safe, neutral variable name pools (valid Python AST identifiers; zero overlap with keywords/math funcs).
_SAFE_FEATURE_POOLS: tuple[tuple[str, ...], ...] = (
    ("v_a", "v_b", "v_c", "v_d"),
    ("p_0", "p_1", "p_2", "p_3"),
    ("q_m", "q_n", "q_k", "q_j"),
    ("r_u", "r_w", "r_s", "r_t"),
    ("c_0", "c_1", "c_2", "c_3"),
    ("u_x", "u_y", "u_z", "u_w"),
    ("k_a", "k_b", "k_c", "k_d"),
    ("s_0", "s_1", "s_2", "s_3"),
    ("w_p", "w_q", "w_r", "w_s"),
    ("d_m", "d_n", "d_l", "d_k"),
    ("h_0", "h_1", "h_2", "h_3"),
    ("g_a", "g_b", "g_c", "g_d"),
    ("m_0", "m_1", "m_2", "m_3"),
    ("n_p", "n_q", "n_r", "n_s"),
    ("f_0", "f_1", "f_2", "f_3"),
    ("b_u", "b_v", "b_w", "b_z"),
)


@dataclass
class HiddenWorldEpisode:
    """Complete zero-leakage hidden scientific world episode."""

    world_id: str
    seed: int
    description: str
    observations: list[WorldObservation]
    heldout_probes: list[EvaluationProbe]
    active_query_oracle: ActiveQueryOracleFn
    oracle_audit_metadata: dict[str, Any] = field(default_factory=dict)


def _deterministic_box_muller_noise(
    seed: int,
    domain: str,
    row_idx: int,
    row: tuple[float, ...],
    is_interventional: bool,
    intervened_var: str | None,
    noise_std: float,
) -> float:
    """Stateless, reproducible Gaussian observation noise for `active_query_oracle`."""
    if noise_std <= 0.0:
        return 0.0
    payload = json.dumps(
        {
            "seed": int(seed),
            "domain": domain,
            "row_idx": int(row_idx),
            "row": [round(float(v), 8) for v in row],
            "is_int": bool(is_interventional),
            "ivar": intervened_var,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    int_a = int.from_bytes(digest[:8], "big")
    int_b = int.from_bytes(digest[8:16], "big")
    u1 = max(min((int_a + 0.5) / float(1 << 64), 1.0 - 1e-12), 1e-12)
    u2 = (int_b + 0.5) / float(1 << 64)
    z0 = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
    return float(noise_std * z0)


def _sample_non_unit_rate(rng: np.random.Generator, low: float = 0.35, high: float = 3.50) -> float:
    """Sample a continuous saturation rate strictly inside `[low, high]` and bounded away from `1.0`."""
    for _ in range(64):
        rate = round(float(math.exp(rng.uniform(math.log(low), math.log(high)))), 4)
        if abs(rate - 1.0) >= 0.15:
            return rate
    return 1.65


def _make_observation(
    *,
    world_id: str,
    step_index: int,
    domain: str,
    feature_names: tuple[str, ...],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    tolerance: float,
    noise_std_hint: float | None = None,
    is_interventional: bool = False,
    intervened_var: str | None = None,
) -> WorldObservation:
    del noise_std_hint  # Strictly stripped: simulator-authored noise levels NEVER enter public observations.
    x_rows = tuple(tuple(round(float(val), 8) for val in row) for row in x_arr)
    y_values = tuple(round(float(val), 8) for val in y_arr)
    return WorldObservation(
        evidence_id=f"{world_id}_obs_{step_index:02d}",
        step_index=step_index,
        domain=domain,
        feature_names=feature_names,
        x_rows=x_rows,
        y_values=y_values,
        tolerance=round(float(tolerance), 8),
        is_interventional=is_interventional,
        intervened_var=intervened_var,
        noise_std_hint=None,
        observable_context={},
    )


def _make_probe(
    *,
    probe_id: str,
    probe_kind: str,
    domain: str,
    feature_names: tuple[str, ...],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    tolerance: float,
    is_interventional: bool = False,
    intervened_var: str | None = None,
    active_after_step: int = 0,
) -> EvaluationProbe:
    x_rows = tuple(tuple(round(float(val), 8) for val in row) for row in x_arr)
    y_values = tuple(round(float(val), 8) for val in y_arr)
    return EvaluationProbe(
        probe_id=probe_id,
        probe_kind=probe_kind,
        domain=domain,
        feature_names=feature_names,
        x_rows=x_rows,
        y_values=y_values,
        tolerance=round(float(tolerance), 8),
        is_interventional=is_interventional,
        intervened_var=intervened_var,
        active_after_step=active_after_step,
    )


def _truncated_normal_mean(mu: float, sigma: float, z_low: float, z_high: float) -> float:
    """Exact posterior mean `E[Z | z_low <= Z <= z_high]` for `Z ~ N(mu, sigma^2)` (`N04` SCM consistency)."""
    if z_high <= z_low:
        return float(z_low)
    if sigma <= 1e-12:
        return float(min(max(mu, z_low), z_high))

    alpha = (z_low - mu) / sigma
    beta = (z_high - mu) / sigma

    def _std_norm_pdf(t: float) -> float:
        return math.exp(-0.5 * t * t) / math.sqrt(2.0 * math.pi)

    def _std_norm_cdf(t: float) -> float:
        return 0.5 * math.erfc(-t / math.sqrt(2.0))

    cdf_diff = _std_norm_cdf(beta) - _std_norm_cdf(alpha)
    if cdf_diff > 1e-11:
        mean_val = mu + sigma * (_std_norm_pdf(alpha) - _std_norm_pdf(beta)) / cdf_diff
        return float(min(max(mean_val, z_low), z_high))

    # Asymptotic Mills-ratio tail expansion when `mu` lies far outside `[z_low, z_high]`
    if alpha >= 0.0:
        # `mu << z_low`: `E[Z | Z in [z_low, z_high]] -> z_low + sigma / (alpha + 1/alpha)`
        shift = sigma / max(alpha + (1.0 / max(alpha, 1.0)), 1e-9)
        return float(min(z_low + shift, 0.5 * (z_low + z_high)))
    if beta <= 0.0:
        # `mu >> z_high`: `E[Z | Z in [z_low, z_high]] -> z_high - sigma / (|beta| + 1/|beta|)`
        abs_b = abs(beta)
        shift = sigma / max(abs_b + (1.0 / max(abs_b, 1.0)), 1e-9)
        return float(max(z_high - shift, 0.5 * (z_low + z_high)))
    return float(min(max(mu, z_low), z_high))


def _confounded_posterior_z(
    x_val: float,
    z_obs_val: float,
    alpha_xz: float,
    sigma_x: float,
    sigma_z_obs: float,
    is_interventional: bool,
    intervened_var: str | None,
    x_name: str,
    z_name: str,
    *,
    z_bounds: tuple[float, float] | None = None,
) -> float:
    """Exact Bayesian do-calculus posterior `E[Z_true | ...]` under Uniform prior `Z_true ~ U[z_low, z_high]`.

    - Under `do(X = x_val)`: edge `Z_true -> X` is severed, so `Z_true | do(X), Z_obs` is a
      Truncated Normal `N(z_obs_val, sigma_z_obs^2)` on `[z_low, z_high]` (never extrapolating outside `[z_low, z_high]`!).
    - Under `do(Z = z_val)`: `Z_true` is clamped/set directly.
    - Under observational sampling (`is_interventional=False`): precision-weighted Normal likelihood
      `N(mu_post, sigma_post^2)` truncated to `[z_low, z_high]`.
    """
    if is_interventional and intervened_var == z_name:
        if z_bounds is not None:
            return float(min(max(z_obs_val, z_bounds[0]), z_bounds[1]))
        return float(z_obs_val)
    if is_interventional and intervened_var == x_name:
        if z_bounds is not None:
            return _truncated_normal_mean(float(z_obs_val), float(sigma_z_obs), z_bounds[0], z_bounds[1])
        return float(z_obs_val)

    prec_x = (alpha_xz * alpha_xz) / max(sigma_x * sigma_x, 1e-12)
    prec_z = 1.0 / max(sigma_z_obs * sigma_z_obs, 1e-12)
    prec_tot = prec_x + prec_z
    mu_post = float((prec_x * (x_val / alpha_xz) + prec_z * z_obs_val) / prec_tot)
    if z_bounds is not None:
        sigma_post = 1.0 / math.sqrt(prec_tot)
        return _truncated_normal_mean(mu_post, sigma_post, z_bounds[0], z_bounds[1])
    return mu_post


def assert_world_zero_leakage(world: HiddenWorldEpisode) -> None:
    """Verify strictly that NO `WorldObservation` leaks forbidden keys or ground-truth audit strings."""
    forbidden_substrings: list[str] = []
    for key in ("ground_truth_formulas", "law_family", "hidden_causal_graphs", "expected_stage_capabilities"):
        val = world.oracle_audit_metadata.get(key)
        if isinstance(val, str) and len(val) >= 4:
            forbidden_substrings.append(val)
        elif isinstance(val, dict):
            for sub_v in val.values():
                if isinstance(sub_v, str) and len(sub_v) >= 4:
                    forbidden_substrings.append(sub_v)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, str) and len(item) >= 4:
                    forbidden_substrings.append(item)

    for obs in world.observations:
        if obs.noise_std_hint is not None:
            raise AssertionError(
                f"Zero-leakage violation: simulator noise_std_hint leaked in {obs.evidence_id}: {obs.noise_std_hint}"
            )
        raw_dict = obs.to_dict()
        if obs.observable_context:
            bad_keys = set(obs.observable_context.keys()) & FORBIDDEN_OBSERVATION_KEYS
            if bad_keys:
                raise AssertionError(f"Forbidden keys leaked in {obs.evidence_id}: {sorted(bad_keys)}")
        serialized = json.dumps(raw_dict, sort_keys=True)
        for fk in FORBIDDEN_OBSERVATION_KEYS:
            if fk in serialized:
                raise AssertionError(f"Forbidden key token '{fk}' found in {obs.evidence_id}")
        for secret in forbidden_substrings:
            if secret in serialized:
                raise AssertionError(f"Secret audit string '{secret}' leaked into {obs.evidence_id}")


# ============================================================================
# 1. Canonical 9-Step Dialectical Curriculum World
# ============================================================================


def build_canonical_dialectical_world(seed: int = 42) -> HiddenWorldEpisode:
    """Build the Canonical 9-Step Dialectical Curriculum World (Section 9 + noise control).

    Hidden truth (strictly offline):
      - `domain_1` (`feature_names=("v", "s")`): unified linear-quadratic drag law
        `F = 1.80 * v + 0.85 * v**2` (`s` is an observed zero-effect ambient channel).
      - `domain_2` (`feature_names=("x", "z")`): confounded causal graph `Z_true -> X`, `Z_true -> Y`
        where `X = 0.90 * Z_true + eps_x` (`sigma_x = 0.006`), `Z = Z_true + eps_z` (`sigma_z = 0.020`),
        and `Y = 2.20 * Z_true + eps_y` (`sigma_y = 0.015`). Observationally `Y ~ 2.444 * X` fits 2.5x
        tighter than `Z`, but `do(X)` breaks `Z_true -> X` and forces causal `Reground` onto `Z`.
      - `domain_3` (`feature_names=("s_aux", "q")`): cross-domain isomorphic drag/transition law
        `G = 1.40 * q + 0.65 * q**2` (active feature permuted to column 1, sparse low/mid regime data).
    """
    rng = np.random.default_rng(seed)
    world_id = "canonical_m11_curriculum"

    # True parameters (stored only in closure & offline audit metadata)
    a1, b1 = 1.80, 0.85
    alpha_xz, beta_zy = 0.90, 2.20
    sigma_x_proxy, sigma_z_sensor, sigma_y_causal = 0.006, 0.020, 0.015
    c1_d3, c2_d3 = 1.40, 0.65

    observations: list[WorldObservation] = []

    # Step 1: Ultra-low velocity regime in domain_1 (v in [0.05, 0.25], effectively linear ~2.05*v)
    v_s1 = rng.uniform(0.05, 0.25, size=24)
    s_s1 = rng.uniform(-0.50, 0.50, size=24)
    y_s1 = a1 * v_s1 + b1 * (v_s1 ** 2) + rng.normal(0.0, 0.010, size=24)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=0,
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_s1, s_s1]),
            y_arr=y_s1,
            tolerance=0.055,
            noise_std_hint=0.010,
        )
    )

    # Step 2: Pure noise perturbation in low-velocity regime (tests NoChange anti-overfitting)
    v_s2 = rng.uniform(0.05, 0.25, size=24)
    s_s2 = rng.uniform(-0.50, 0.50, size=24)
    y_s2 = a1 * v_s2 + b1 * (v_s2 ** 2) + rng.normal(0.0, 0.022, size=24)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=1,
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_s2, s_s2]),
            y_arr=y_s2,
            tolerance=0.055,
            noise_std_hint=0.022,
        )
    )

    # Step 3: Quantitative slope calibration shift across broader low-velocity regime (v in [0.32, 0.60])
    v_s3 = rng.uniform(0.32, 0.60, size=24)
    s_s3 = rng.uniform(-0.50, 0.50, size=24)
    y_s3 = a1 * v_s3 + b1 * (v_s3 ** 2) + rng.normal(0.0, 0.010, size=24)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=2,
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_s3, s_s3]),
            y_arr=y_s3,
            tolerance=0.045,
            noise_std_hint=0.010,
        )
    )

    # Step 4: High-velocity regime (v in [2.50, 4.50], quadratic b*v^2 dominates)
    v_s4 = rng.uniform(2.50, 4.50, size=28)
    s_s4 = rng.uniform(-0.50, 0.50, size=28)
    y_s4 = a1 * v_s4 + b1 * (v_s4 ** 2) + rng.normal(0.0, 0.040, size=28)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=3,
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_s4, s_s4]),
            y_arr=y_s4,
            tolerance=0.180,
            noise_std_hint=0.040,
        )
    )

    # Step 5: Intermediate transition regime (v in [0.80, 2.00], BOTH linear and quadratic matter!)
    v_s5 = rng.uniform(0.80, 2.00, size=28)
    s_s5 = rng.uniform(-0.50, 0.50, size=28)
    y_s5 = a1 * v_s5 + b1 * (v_s5 ** 2) + rng.normal(0.0, 0.022, size=28)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=4,
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_s5, s_s5]),
            y_arr=y_s5,
            tolerance=0.085,
            noise_std_hint=0.022,
        )
    )

    # Step 6: Confounded observational regime in domain_2 (Z -> X, Z -> Y; Y ~ 2.444*X looks sharper than Z)
    z_true_s6 = rng.uniform(0.50, 3.50, size=32)
    x_obs_s6 = alpha_xz * z_true_s6 + rng.normal(0.0, sigma_x_proxy, size=32)
    z_obs_s6 = z_true_s6 + rng.normal(0.0, sigma_z_sensor, size=32)
    y_s6 = beta_zy * z_true_s6 + rng.normal(0.0, sigma_y_causal, size=32)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=5,
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([x_obs_s6, z_obs_s6]),
            y_arr=y_s6,
            tolerance=0.095,
            noise_std_hint=sigma_y_causal,
            is_interventional=False,
            intervened_var=None,
        )
    )

    # Step 7: Interventional regime in domain_2 (do(x) severs Z -> X; forces Reground onto z)
    z_true_s7 = rng.uniform(0.50, 3.50, size=32)
    x_int_s7 = rng.uniform(0.45, 3.20, size=32)  # set independently of z_true!
    z_obs_s7 = z_true_s7 + rng.normal(0.0, sigma_z_sensor, size=32)
    y_s7 = beta_zy * z_true_s7 + rng.normal(0.0, sigma_y_causal, size=32)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=6,
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([x_int_s7, z_obs_s7]),
            y_arr=y_s7,
            tolerance=0.095,
            noise_std_hint=sigma_y_causal,
            is_interventional=True,
            intervened_var="x",
        )
    )

    # Step 8: Cross-domain isomorphic domain_3 with permuted features ("s_aux", "q") and sparse data
    q_s8 = np.linspace(0.08, 1.68, 12) + rng.normal(0.0, 0.012, size=12)
    q_s8 = np.clip(q_s8, 0.05, 1.72)
    s_aux_s8 = rng.uniform(-0.60, 0.60, size=12)
    y_s8 = c1_d3 * q_s8 + c2_d3 * (q_s8 ** 2) + rng.normal(0.0, 0.008, size=12)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=7,
            domain="domain_3",
            feature_names=("s_aux", "q"),
            x_arr=np.column_stack([s_aux_s8, q_s8]),
            y_arr=y_s8,
            tolerance=0.075,
        )
    )

    # Step 9: Confirmatory broad-range batch in domain_1 (v in [0.10, 4.20] -> triggers Collapse of old split branches)
    v_s9 = np.linspace(0.10, 4.20, 30)
    s_s9 = rng.uniform(-0.50, 0.50, size=30)
    y_s9 = a1 * v_s9 + b1 * (v_s9 ** 2) + rng.normal(0.0, 0.028, size=30)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=8,
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_s9, s_s9]),
            y_arr=y_s9,
            tolerance=0.140,
            noise_std_hint=0.028,
        )
    )

    # Held-out EvaluationProbes (NEVER shown online)
    heldout_probes: list[EvaluationProbe] = []

    # 1. transition_ood probes (unseen gap windows & high-v extrapolation)
    v_gap_low = np.linspace(0.61, 0.78, 20)
    s_zeros_20 = np.linspace(-0.3, 0.3, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_transition_gap_low",
            probe_kind="transition_ood",
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_gap_low, s_zeros_20]),
            y_arr=a1 * v_gap_low + b1 * (v_gap_low ** 2),
            tolerance=0.120,
            active_after_step=4,
        )
    )

    v_gap_high = np.linspace(2.04, 2.46, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_transition_gap_high",
            probe_kind="transition_ood",
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_gap_high, s_zeros_20]),
            y_arr=a1 * v_gap_high + b1 * (v_gap_high ** 2),
            tolerance=0.160,
            active_after_step=4,
        )
    )

    v_extrap = np.linspace(4.60, 5.50, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_transition_extrap_high",
            probe_kind="transition_ood",
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_extrap, s_zeros_20]),
            y_arr=a1 * v_extrap + b1 * (v_extrap ** 2),
            tolerance=0.280,
            active_after_step=4,
        )
    )

    # 2. interventional_ood probes (unseen orthogonal & anti-correlated do(x) regimes strictly inside latent Z support [0.50, 3.50])
    grid_x = np.tile(np.linspace(0.40, 3.60, 6), 6)
    grid_z = np.repeat(np.linspace(0.55, 3.45, 6), 6)
    y_grid_int = np.array(
        [
            beta_zy * _confounded_posterior_z(
                float(xv), float(zv), alpha_xz, sigma_x_proxy, sigma_z_sensor, True, "x", "x", "z",
                z_bounds=(0.50, 3.50),
            )
            for xv, zv in zip(grid_x, grid_z)
        ],
        dtype=float,
    )
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_interventional_orthogonal",
            probe_kind="interventional_ood",
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([grid_x, grid_z]),
            y_arr=y_grid_int,
            tolerance=0.110,
            is_interventional=True,
            intervened_var="x",
            active_after_step=6,
        )
    )

    z_anti = np.linspace(0.55, 3.45, 24)
    x_anti = 3.60 - 0.85 * z_anti  # anti-correlated with z!
    y_anti_int = np.array(
        [
            beta_zy * _confounded_posterior_z(
                float(xv), float(zv), alpha_xz, sigma_x_proxy, sigma_z_sensor, True, "x", "x", "z",
                z_bounds=(0.50, 3.50),
            )
            for xv, zv in zip(x_anti, z_anti)
        ],
        dtype=float,
    )
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_interventional_anticorr",
            probe_kind="interventional_ood",
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([x_anti, z_anti]),
            y_arr=y_anti_int,
            tolerance=0.110,
            is_interventional=True,
            intervened_var="x",
            active_after_step=6,
        )
    )

    # 3. limiting_case probes (ultra-low Stokes v, high inertial v, and observational P_obs(Z|X) manifold)
    v_lim_low = np.linspace(0.03, 0.20, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_limiting_low_v",
            probe_kind="limiting_case",
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_lim_low, s_zeros_20]),
            y_arr=a1 * v_lim_low + b1 * (v_lim_low ** 2),
            tolerance=0.050,
            active_after_step=4,
        )
    )

    v_lim_high = np.linspace(3.00, 4.40, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_limiting_high_v",
            probe_kind="limiting_case",
            domain="domain_1",
            feature_names=("v", "s"),
            x_arr=np.column_stack([v_lim_high, s_zeros_20]),
            y_arr=a1 * v_lim_high + b1 * (v_lim_high ** 2),
            tolerance=0.180,
            active_after_step=4,
        )
    )

    z_lim_obs = np.linspace(0.60, 3.40, 24)
    x_lim_obs = alpha_xz * z_lim_obs
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_limiting_obs_domain2",
            probe_kind="limiting_case",
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([x_lim_obs, z_lim_obs]),
            y_arr=beta_zy * z_lim_obs,
            tolerance=0.100,
            is_interventional=False,
            intervened_var=None,
            active_after_step=6,
        )
    )

    # 4. cross_domain_transfer probe (unseen high-q regime in domain_3)
    q_trans = np.linspace(1.85, 3.20, 24)
    s_aux_trans = np.linspace(-0.40, 0.40, 24)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_cross_domain_d3",
            probe_kind="cross_domain_transfer",
            domain="domain_3",
            feature_names=("s_aux", "q"),
            x_arr=np.column_stack([s_aux_trans, q_trans]),
            y_arr=c1_d3 * q_trans + c2_d3 * (q_trans ** 2),
            tolerance=0.180,
            active_after_step=7,
        )
    )

    def active_query_oracle(
        domain: str,
        feature_names: tuple[str, ...],
        query_x_rows: list[tuple[float, ...]],
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> list[float]:
        out: list[float] = []
        for idx, row in enumerate(query_x_rows):
            fmap = {fname: float( row[col_i] ) for col_i, fname in enumerate(feature_names)}
            if domain == "domain_1":
                v_val = fmap["v"]
                y_clean = a1 * v_val + b1 * (v_val ** 2)
                noise = _deterministic_box_muller_noise(seed, domain, idx, tuple(row), is_interventional, intervened_var, 0.015)
                out.append(round(float(y_clean + noise), 8))
            elif domain == "domain_2":
                z_est = _confounded_posterior_z(
                    x_val=fmap["x"],
                    z_obs_val=fmap["z"],
                    alpha_xz=alpha_xz,
                    sigma_x=sigma_x_proxy,
                    sigma_z_obs=sigma_z_sensor,
                    is_interventional=is_interventional,
                    intervened_var=intervened_var,
                    x_name="x",
                    z_name="z",
                    z_bounds=(0.50, 3.50),
                )
                y_clean = beta_zy * z_est
                noise = _deterministic_box_muller_noise(seed, domain, idx, tuple(row), is_interventional, intervened_var, sigma_y_causal)
                out.append(round(float(y_clean + noise), 8))
            elif domain == "domain_3":
                q_val = fmap["q"]
                y_clean = c1_d3 * q_val + c2_d3 * (q_val ** 2)
                noise = _deterministic_box_muller_noise(seed, domain, idx, tuple(row), is_interventional, intervened_var, 0.010)
                out.append(round(float(y_clean + noise), 8))
            else:
                raise ValueError(f"Unknown domain '{domain}' in active_query_oracle")
        return out

    oracle_audit_metadata: dict[str, Any] = {
        "law_family": "canonical_curriculum_drag_causal_wormhole",
        "ground_truth_formulas": {
            "domain_1": "1.80 * v + 0.85 * v**2",
            "domain_2": "2.20 * z_true (with observational X = 0.90 * z_true)",
            "domain_3": "1.40 * q + 0.65 * q**2",
        },
        "hidden_causal_graphs": {
            "domain_2": [("z_true", "x"), ("z_true", "y"), ("z_true", "z")],
        },
        "systematic_steps": [0, 2, 3, 4, 5, 6, 7, 8],
        "noise_only_steps": [1],
        "expected_stage_capabilities": [
            "stage_1_initial_low_regime",
            "stage_2_noise_invariance",
            "stage_3_parameter_calibration",
            "stage_4_high_regime_divergence",
            "stage_5_upward_generalization",
            "stage_6_confounded_observational",
            "stage_7_interventional_reground",
            "stage_8_cross_domain_unify",
            "stage_9_structural_collapse",
        ],
    }

    episode = HiddenWorldEpisode(
        world_id=world_id,
        seed=seed,
        description="Canonical 9-step M11 dialectical theory evolution curriculum (drag transition + do(X) reground + wormhole transfer + collapse).",
        observations=observations,
        heldout_probes=heldout_probes,
        active_query_oracle=active_query_oracle,
        oracle_audit_metadata=oracle_audit_metadata,
    )
    assert_world_zero_leakage(episode)
    return episode


# ============================================================================
# 2. Randomized Blind Multi-World Suite (N=12, 12-18 steps/world)
# ============================================================================


def _build_single_blind_world(world_index: int, world_seed: int, family: str) -> HiddenWorldEpisode:
    """Generate one independent randomized blind world (`12-18` steps) for a given hidden law family."""
    rng = np.random.default_rng(world_seed)
    world_id = f"blind_m11_w{world_index:02d}"

    # Pick distinct randomized feature name tuples for Domain A, Domain B (causal), and Domain C (twin)
    pool_indices = rng.choice(len(_SAFE_FEATURE_POOLS), size=3, replace=False)
    pool_a = list(_SAFE_FEATURE_POOLS[int(pool_indices[0])])
    pool_b = list(_SAFE_FEATURE_POOLS[int(pool_indices[1])])
    pool_c = list(_SAFE_FEATURE_POOLS[int(pool_indices[2])])
    rng.shuffle(pool_a)
    rng.shuffle(pool_b)
    rng.shuffle(pool_c)

    dom_a = f"{world_id}_da"
    dom_b = f"{world_id}_db"
    dom_c = f"{world_id}_dc"

    # Extra distractor / confirmatory steps to vary total world length across 12..18 steps
    n_extra_noise_steps = int(rng.integers(0, 7))  # exact range 12..18 steps!

    staged_batches: list[dict[str, Any]] = []
    heldout_probes: list[EvaluationProbe] = []
    formulas_audit: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Domain A + Twin Domain C generation by hidden law family
    # ------------------------------------------------------------------
    if family == "poly_transition":
        feats_a = (pool_a[0], pool_a[1])
        # Permute active variable into index 1 for Domain C
        feats_c = (pool_c[1], pool_c[0])
        u_a = feats_a[0]
        u_c = feats_c[1]

        a_coef = round(float(rng.uniform(1.35, 2.25)), 4)
        b_coef = round(float(rng.uniform(0.65, 1.05)), 4)
        c1_twin = round(float(rng.uniform(1.15, 1.95)), 4)
        c2_twin = round(float(rng.uniform(0.55, 0.90)), 4)

        def eval_dom_a(fmap: dict[str, float]) -> float:
            u = fmap[u_a]
            return a_coef * u + b_coef * (u ** 2)

        def eval_dom_c(fmap: dict[str, float]) -> float:
            w = fmap[u_c]
            return c1_twin * w + c2_twin * (w ** 2)

        formulas_audit[dom_a] = f"{a_coef} * {u_a} + {b_coef} * {u_a}**2"
        formulas_audit[dom_c] = f"{c1_twin} * {u_c} + {c2_twin} * {u_c}**2"

        # A1: low u
        u1 = rng.uniform(0.05, 0.24, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u1, rng.uniform(-0.5, 0.5, size=24)]),
            "y": a_coef * u1 + b_coef * (u1 ** 2) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.055, "noise": 0.010, "is_noise_step": False,
        })
        # A2: low u pure noise
        u2 = rng.uniform(0.05, 0.24, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u2, rng.uniform(-0.5, 0.5, size=24)]),
            "y": a_coef * u2 + b_coef * (u2 ** 2) + rng.normal(0.0, 0.022, size=24),
            "tol": 0.055, "noise": 0.022, "is_noise_step": True,
        })
        # A3: calibration shift u in [0.32, 0.58]
        u3 = rng.uniform(0.32, 0.58, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u3, rng.uniform(-0.5, 0.5, size=24)]),
            "y": a_coef * u3 + b_coef * (u3 ** 2) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.048, "noise": 0.010, "is_noise_step": False,
        })
        # A4: high u in [2.5, 4.4]
        u4 = rng.uniform(2.50, 4.40, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u4, rng.uniform(-0.5, 0.5, size=28)]),
            "y": a_coef * u4 + b_coef * (u4 ** 2) + rng.normal(0.0, 0.038, size=28),
            "tol": 0.185, "noise": 0.038, "is_noise_step": False,
        })
        # A5: mid transition u in [0.80, 1.95]
        u5 = rng.uniform(0.80, 1.95, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u5, rng.uniform(-0.5, 0.5, size=28)]),
            "y": a_coef * u5 + b_coef * (u5 ** 2) + rng.normal(0.0, 0.020, size=28),
            "tol": 0.088, "noise": 0.020, "is_noise_step": False,
        })
        # C1: sparse twin domain (single 12-pt batch with identifiable quadratic bend)
        wc = np.linspace(0.08, 1.70, 12) + rng.normal(0.0, 0.010, size=12)
        wc = np.clip(wc, 0.05, 1.75)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([rng.uniform(-0.5, 0.5, size=12), wc]),
            "y": c1_twin * wc + c2_twin * (wc ** 2) + rng.normal(0.0, 0.008, size=12),
            "tol": 0.075, "noise": 0.008, "is_noise_step": False,
        }
        # A6: confirmatory collapse batch
        u6 = np.linspace(0.10, 4.10, 28)
        collapse_batch = {
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u6, rng.uniform(-0.5, 0.5, size=28)]),
            "y": a_coef * u6 + b_coef * (u6 ** 2) + rng.normal(0.0, 0.025, size=28),
            "tol": 0.145, "noise": 0.025, "is_noise_step": False,
        }

        # Held-out probes for Domain A & C
        ug1 = np.linspace(0.60, 0.78, 20)
        ug2 = np.linspace(2.02, 2.45, 20)
        ug3 = np.linspace(4.55, 5.40, 20)
        z20 = np.zeros(20)
        heldout_probes.extend([
            _make_probe(
                probe_id=f"{world_id}_probe_trans_gap1", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug1, z20]), y_arr=a_coef * ug1 + b_coef * (ug1 ** 2), tolerance=0.130,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_gap2", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug2, z20]), y_arr=a_coef * ug2 + b_coef * (ug2 ** 2), tolerance=0.170,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_extrap", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug3, z20]), y_arr=a_coef * ug3 + b_coef * (ug3 ** 2), tolerance=0.290,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_low", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(0.04, 0.20, 20), z20]),
                y_arr=a_coef * np.linspace(0.04, 0.20, 20) + b_coef * (np.linspace(0.04, 0.20, 20) ** 2),
                tolerance=0.055,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_high", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(2.90, 4.20, 20), z20]),
                y_arr=a_coef * np.linspace(2.90, 4.20, 20) + b_coef * (np.linspace(2.90, 4.20, 20) ** 2),
                tolerance=0.185,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([z20, np.linspace(1.85, 3.15, 20)]),
                y_arr=c1_twin * np.linspace(1.85, 3.15, 20) + c2_twin * (np.linspace(1.85, 3.15, 20) ** 2),
                tolerance=0.190,
                active_after_step=9,
            ),
        ])

    elif family == "dimensionless_product":
        # Dimensionless ratio/product law: y = c0 + c1 * (u0 * u1 / u2) (when world_index odd) or c0 + c1 * (u0 * u1)
        use_ratio = (world_index % 2 == 1)
        if use_ratio:
            feats_a = (pool_a[0], pool_a[1], pool_a[2])
            feats_c = (pool_c[1], pool_c[2], pool_c[0])  # cyclic permutation!
            u0_a, u1_a, u2_a = feats_a
            u0_c, u1_c, u2_c = feats_c[1], feats_c[2], feats_c[0]
            c0 = round(float(rng.uniform(0.20, 0.60)), 4)
            c1 = round(float(rng.uniform(1.30, 2.10)), 4)
            d0 = round(float(rng.uniform(0.10, 0.50)), 4)
            d1 = round(float(rng.uniform(1.10, 1.85)), 4)

            def eval_dom_a(fmap: dict[str, float]) -> float:
                return c0 + c1 * (fmap[u0_a] * fmap[u1_a] / max(fmap[u2_a], 1e-6))

            def eval_dom_c(fmap: dict[str, float]) -> float:
                return d0 + d1 * (fmap[u0_c] * fmap[u1_c] / max(fmap[u2_c], 1e-6))

            formulas_audit[dom_a] = f"{c0} + {c1} * ({u0_a} * {u1_a} / {u2_a})"
            formulas_audit[dom_c] = f"{d0} + {d1} * ({u0_c} * {u1_c} / {u2_c})"

            # A1: u1 ~ 1.0, u2 ~ 1.0, u0 in [0.4, 1.0] -> looks linear in u0 with narrow lever arm
            x0_1 = rng.uniform(0.4, 1.0, size=24)
            x1_1 = rng.uniform(0.99, 1.01, size=24)
            x2_1 = rng.uniform(0.99, 1.01, size=24)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_1, x1_1, x2_1]),
                "y": c0 + c1 * (x0_1 * x1_1 / x2_1) + rng.normal(0.0, 0.015, size=24),
                "tol": 0.075, "noise": 0.015, "is_noise_step": False,
            })
            # A2: noise step
            x0_2 = rng.uniform(0.4, 1.0, size=24)
            x1_2 = rng.uniform(0.99, 1.01, size=24)
            x2_2 = rng.uniform(0.99, 1.01, size=24)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_2, x1_2, x2_2]),
                "y": c0 + c1 * (x0_2 * x1_2 / x2_2) + rng.normal(0.0, 0.028, size=24),
                "tol": 0.075, "noise": 0.028, "is_noise_step": True,
            })
            # A3: extended u0 with slight u1/u2 calibration shift within tolerance after refit
            x0_3 = rng.uniform(1.6, 2.6, size=24)
            x1_3 = rng.uniform(1.015, 1.035, size=24)
            x2_3 = rng.uniform(0.985, 1.000, size=24)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_3, x1_3, x2_3]),
                "y": c0 + c1 * (x0_3 * x1_3 / x2_3) + rng.normal(0.0, 0.015, size=24),
                "tol": 0.075, "noise": 0.015, "is_noise_step": False,
            })
            # A4: high u1, low u2 regime -> breaks u0-only model, triggers Specialize
            x0_4 = rng.uniform(1.8, 2.2, size=28)
            x1_4 = rng.uniform(2.0, 3.2, size=28)
            x2_4 = rng.uniform(0.65, 0.85, size=28)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_4, x1_4, x2_4]),
                "y": c0 + c1 * (x0_4 * x1_4 / x2_4) + rng.normal(0.0, 0.035, size=28),
                "tol": 0.200, "noise": 0.035, "is_noise_step": False,
            })
            # A5: full coupled 3-var transition regime -> forces dimensionless invariant u0*u1/u2
            x0_5 = rng.uniform(0.5, 3.0, size=32)
            x1_5 = rng.uniform(0.5, 3.0, size=32)
            x2_5 = rng.uniform(0.65, 2.60, size=32)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_5, x1_5, x2_5]),
                "y": c0 + c1 * (x0_5 * x1_5 / x2_5) + rng.normal(0.0, 0.025, size=32),
                "tol": 0.110, "noise": 0.025, "is_noise_step": False,
            })
            # C1: sparse 12-pt twin domain with coupled ratio variation
            wc0 = rng.uniform(0.45, 2.05, size=12)
            wc1 = rng.uniform(0.55, 1.95, size=12)
            wc2 = rng.uniform(0.65, 1.75, size=12)
            # feats_c order: (u2_c, u0_c, u1_c) because feats_c = (pool_c[1], pool_c[2], pool_c[0]) and u0_c=feats_c[1], u1_c=feats_c[2], u2_c=feats_c[0]
            twin_batch = {
                "domain": dom_c, "features": feats_c,
                "x": np.column_stack([wc2, wc0, wc1]),
                "y": d0 + d1 * (wc0 * wc1 / wc2) + rng.normal(0.0, 0.010, size=12),
                "tol": 0.105, "noise": 0.010, "is_noise_step": False,
            }
            # A6: confirmatory collapse
            x0_6 = rng.uniform(0.4, 3.2, size=30)
            x1_6 = rng.uniform(0.5, 3.2, size=30)
            x2_6 = rng.uniform(0.65, 2.50, size=30)
            collapse_batch = {
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_6, x1_6, x2_6]),
                "y": c0 + c1 * (x0_6 * x1_6 / x2_6) + rng.normal(0.0, 0.025, size=30),
                "tol": 0.130, "noise": 0.025, "is_noise_step": False,
            }

            # Probes
            pt0 = np.linspace(2.2, 3.6, 24)
            pt1 = np.linspace(2.0, 3.4, 24)[::-1]
            pt2 = np.linspace(0.60, 1.40, 24)
            heldout_probes.extend([
                _make_probe(
                    probe_id=f"{world_id}_probe_trans_coupled", probe_kind="transition_ood",
                    domain=dom_a, feature_names=feats_a,
                    x_arr=np.column_stack([pt0, pt1, pt2]),
                    y_arr=c0 + c1 * (pt0 * pt1 / pt2), tolerance=0.160,
                    active_after_step=4,
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_lim_unit", probe_kind="limiting_case",
                    domain=dom_a, feature_names=feats_a,
                    x_arr=np.column_stack([np.linspace(0.4, 2.3, 20), np.ones(20), np.ones(20)]),
                    y_arr=c0 + c1 * np.linspace(0.4, 2.3, 20), tolerance=0.075,
                    active_after_step=4,
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                    domain=dom_c, feature_names=feats_c,
                    x_arr=np.column_stack([np.linspace(0.65, 1.25, 20), np.linspace(1.8, 3.2, 20), np.linspace(1.8, 3.0, 20)]),
                    y_arr=d0 + d1 * (np.linspace(1.8, 3.2, 20) * np.linspace(1.8, 3.0, 20) / np.linspace(0.65, 1.25, 20)),
                    tolerance=0.220,
                    active_after_step=9,
                ),
            ])
        else:
            # Bilinear product y = c0 + c1 * (u0 * u1)
            feats_a = (pool_a[0], pool_a[1])
            feats_c = (pool_c[1], pool_c[0])
            u0_a, u1_a = feats_a
            u0_c, u1_c = feats_c[1], feats_c[0]
            c0 = round(float(rng.uniform(0.15, 0.55)), 4)
            c1 = round(float(rng.uniform(1.25, 2.05)), 4)
            d0 = round(float(rng.uniform(0.10, 0.45)), 4)
            d1 = round(float(rng.uniform(1.10, 1.80)), 4)

            def eval_dom_a(fmap: dict[str, float]) -> float:
                return c0 + c1 * (fmap[u0_a] * fmap[u1_a])

            def eval_dom_c(fmap: dict[str, float]) -> float:
                return d0 + d1 * (fmap[u0_c] * fmap[u1_c])

            formulas_audit[dom_a] = f"{c0} + {c1} * ({u0_a} * {u1_a})"
            formulas_audit[dom_c] = f"{d0} + {d1} * ({u0_c} * {u1_c})"

            x0_1 = rng.uniform(0.3, 0.9, size=24)
            x1_1 = rng.uniform(0.99, 1.01, size=24)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_1, x1_1]),
                "y": c0 + c1 * (x0_1 * x1_1) + rng.normal(0.0, 0.015, size=24),
                "tol": 0.070, "noise": 0.015, "is_noise_step": False,
            })
            x0_2 = rng.uniform(0.3, 0.9, size=24)
            x1_2 = rng.uniform(0.99, 1.01, size=24)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_2, x1_2]),
                "y": c0 + c1 * (x0_2 * x1_2) + rng.normal(0.0, 0.026, size=24),
                "tol": 0.070, "noise": 0.026, "is_noise_step": True,
            })
            x0_3 = rng.uniform(1.5, 2.5, size=24)
            x1_3 = rng.uniform(1.025, 1.045, size=24)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_3, x1_3]),
                "y": c0 + c1 * (x0_3 * x1_3) + rng.normal(0.0, 0.015, size=24),
                "tol": 0.070, "noise": 0.015, "is_noise_step": False,
            })
            x0_4 = rng.uniform(1.90, 2.10, size=28)
            x1_4 = rng.uniform(2.00, 3.50, size=28)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_4, x1_4]),
                "y": c0 + c1 * (x0_4 * x1_4) + rng.normal(0.0, 0.030, size=28),
                "tol": 0.160, "noise": 0.030, "is_noise_step": False,
            })
            x0_5 = rng.uniform(0.4, 3.2, size=30)
            x1_5 = rng.uniform(0.4, 3.2, size=30)
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_5, x1_5]),
                "y": c0 + c1 * (x0_5 * x1_5) + rng.normal(0.0, 0.022, size=30),
                "tol": 0.100, "noise": 0.022, "is_noise_step": False,
            })
            wc0 = rng.uniform(0.40, 2.00, size=12)
            wc1 = rng.uniform(0.45, 1.95, size=12)
            twin_batch = {
                "domain": dom_c, "features": feats_c,
                "x": np.column_stack([wc1, wc0]),
                "y": d0 + d1 * (wc0 * wc1) + rng.normal(0.0, 0.010, size=12),
                "tol": 0.095, "noise": 0.010, "is_noise_step": False,
            }
            x0_6 = rng.uniform(0.3, 3.3, size=30)
            x1_6 = rng.uniform(0.3, 3.3, size=30)
            collapse_batch = {
                "domain": dom_a, "features": feats_a,
                "x": np.column_stack([x0_6, x1_6]),
                "y": c0 + c1 * (x0_6 * x1_6) + rng.normal(0.0, 0.022, size=30),
                "tol": 0.115, "noise": 0.022, "is_noise_step": False,
            }
            pt0 = np.linspace(2.2, 3.8, 24)
            pt1 = np.linspace(2.0, 3.6, 24)
            heldout_probes.extend([
                _make_probe(
                    probe_id=f"{world_id}_probe_trans_bilinear", probe_kind="transition_ood",
                    domain=dom_a, feature_names=feats_a,
                    x_arr=np.column_stack([pt0, pt1]),
                    y_arr=c0 + c1 * (pt0 * pt1), tolerance=0.160,
                    active_after_step=4,
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_lim_u1_one", probe_kind="limiting_case",
                    domain=dom_a, feature_names=feats_a,
                    x_arr=np.column_stack([np.linspace(0.3, 2.3, 20), np.ones(20)]),
                    y_arr=c0 + c1 * np.linspace(0.3, 2.3, 20), tolerance=0.070,
                    active_after_step=4,
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                    domain=dom_c, feature_names=feats_c,
                    x_arr=np.column_stack([np.linspace(2.0, 3.3, 20), np.linspace(1.9, 3.2, 20)]),
                    y_arr=d0 + d1 * (np.linspace(1.9, 3.2, 20) * np.linspace(2.0, 3.3, 20)),
                    tolerance=0.200,
                    active_after_step=9,
                ),
            ])

    elif family == "rational_saturation":
        # Michaelis-Menten saturation law with continuous non-1.0 denominator rates in [0.35, 3.50]:
        # y = v_max * (rate * u) / (1.0 + rate * u)
        feats_a = (pool_a[0], pool_a[1])
        feats_c = (pool_c[1], pool_c[0])
        u_a = feats_a[0]
        u_c = feats_c[1]
        v_max_a = round(float(rng.uniform(4.20, 6.20)), 4)
        rate_a = _sample_non_unit_rate(rng, 0.35, 3.50)
        v_max_c = round(float(rng.uniform(3.60, 5.40)), 4)
        rate_c = _sample_non_unit_rate(rng, 0.35, 3.50)

        def eval_dom_a(fmap: dict[str, float]) -> float:
            u = max(fmap[u_a], 0.0)
            return v_max_a * (rate_a * u) / (1.0 + rate_a * u)

        def eval_dom_c(fmap: dict[str, float]) -> float:
            w = max(fmap[u_c], 0.0)
            return v_max_c * (rate_c * w) / (1.0 + rate_c * w)

        formulas_audit[dom_a] = f"{round(v_max_a * rate_a, 4)} * {u_a} / (1.0 + {rate_a} * {u_a})"
        formulas_audit[dom_c] = f"{round(v_max_c * rate_c, 4)} * {u_c} / (1.0 + {rate_c} * {u_c})"

        # A1: Henry first-order limit (rate_a * u in [0.02, 0.14])
        u1 = rng.uniform(0.02, 0.14, size=24) / rate_a
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u1, rng.uniform(-0.5, 0.5, size=24)]),
            "y": v_max_a * (rate_a * u1) / (1.0 + rate_a * u1) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.055, "noise": 0.010, "is_noise_step": False,
        })
        # A2: noise step
        u2 = rng.uniform(0.02, 0.14, size=24) / rate_a
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u2, rng.uniform(-0.5, 0.5, size=24)]),
            "y": v_max_a * (rate_a * u2) / (1.0 + rate_a * u2) + rng.normal(0.0, 0.020, size=24),
            "tol": 0.055, "noise": 0.020, "is_noise_step": True,
        })
        # A3: mild bend (rate_a * u in [0.16, 0.34]) -> LocalRefit slope calibration
        u3 = rng.uniform(0.16, 0.34, size=24) / rate_a
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u3, rng.uniform(-0.5, 0.5, size=24)]),
            "y": v_max_a * (rate_a * u3) / (1.0 + rate_a * u3) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.048, "noise": 0.010, "is_noise_step": False,
        })
        # A4: high saturation plateau (rate_a * u in [5.5, 12.0])
        u4 = rng.uniform(5.50, 12.00, size=28) / rate_a
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u4, rng.uniform(-0.5, 0.5, size=28)]),
            "y": v_max_a * (rate_a * u4) / (1.0 + rate_a * u4) + rng.normal(0.0, 0.018, size=28),
            "tol": 0.085, "noise": 0.018, "is_noise_step": False,
        })
        # A5: intermediate curved knee (rate_a * u in [0.55, 2.40]) -> forces rational saturation Generalize
        u5 = rng.uniform(0.55, 2.40, size=28) / rate_a
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u5, rng.uniform(-0.5, 0.5, size=28)]),
            "y": v_max_a * (rate_a * u5) / (1.0 + rate_a * u5) + rng.normal(0.0, 0.015, size=28),
            "tol": 0.075, "noise": 0.015, "is_noise_step": False,
        })
        # C1: twin domain with distinct continuous rate_c across knee (rate_c * w in [0.06, 1.55], n=14)
        wc = np.linspace(0.06, 1.55, 14) / rate_c
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([rng.uniform(-0.5, 0.5, size=14), wc]),
            "y": v_max_c * (rate_c * wc) / (1.0 + rate_c * wc) + rng.normal(0.0, 0.008, size=14),
            "tol": 0.085, "noise": 0.008, "is_noise_step": False,
        }
        # A6: confirmatory full range
        u6 = np.geomspace(0.04, 11.0, 30) / rate_a
        collapse_batch = {
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u6, rng.uniform(-0.5, 0.5, size=30)]),
            "y": v_max_a * (rate_a * u6) / (1.0 + rate_a * u6) + rng.normal(0.0, 0.015, size=30),
            "tol": 0.085, "noise": 0.015, "is_noise_step": False,
        }
        z20 = np.zeros(20)
        ug1 = np.linspace(0.36, 0.53, 20) / rate_a
        ug2 = np.linspace(2.55, 5.20, 20) / rate_a
        ug3 = np.linspace(12.5, 18.0, 20) / rate_a
        u_lim_h = np.linspace(0.02, 0.12, 20) / rate_a
        u_lim_p = np.linspace(6.0, 11.5, 20) / rate_a
        w_xfer = np.linspace(2.20, 8.50, 20) / rate_c
        heldout_probes.extend([
            _make_probe(
                probe_id=f"{world_id}_probe_trans_knee1", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug1, z20]),
                y_arr=v_max_a * (rate_a * ug1) / (1.0 + rate_a * ug1), tolerance=0.095,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_knee2", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug2, z20]),
                y_arr=v_max_a * (rate_a * ug2) / (1.0 + rate_a * ug2), tolerance=0.105,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_asymptote", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug3, z20]),
                y_arr=v_max_a * (rate_a * ug3) / (1.0 + rate_a * ug3), tolerance=0.120,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_henry", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([u_lim_h, z20]),
                y_arr=v_max_a * (rate_a * u_lim_h) / (1.0 + rate_a * u_lim_h),
                tolerance=0.050,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_plateau", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([u_lim_p, z20]),
                y_arr=v_max_a * (rate_a * u_lim_p) / (1.0 + rate_a * u_lim_p),
                tolerance=0.085,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([z20, w_xfer]),
                y_arr=v_max_c * (rate_c * w_xfer) / (1.0 + rate_c * w_xfer),
                tolerance=0.160,
                active_after_step=9,
            ),
        ])

    elif family == "coupled_quad_interaction":
        # Coupled two-factor + quadratic law: y = a*u0 + b*u0**2 + c*(u0 * u1)
        feats_a = (pool_a[0], pool_a[1])
        feats_c = (pool_c[1], pool_c[0])
        u0_a, u1_a = feats_a
        u0_c, u1_c = feats_c[1], feats_c[0]
        a_c = round(float(rng.uniform(1.30, 1.95)), 4)
        b_c = round(float(rng.uniform(0.55, 0.85)), 4)
        g_c = round(float(rng.uniform(0.75, 1.25)), 4)

        d_a = round(float(rng.uniform(1.10, 1.75)), 4)
        d_b = round(float(rng.uniform(0.45, 0.75)), 4)
        d_g = round(float(rng.uniform(0.65, 1.10)), 4)

        def eval_dom_a(fmap: dict[str, float]) -> float:
            u0, u1 = fmap[u0_a], fmap[u1_a]
            return a_c * u0 + b_c * (u0 ** 2) + g_c * (u0 * u1)

        def eval_dom_c(fmap: dict[str, float]) -> float:
            w0, w1 = fmap[u0_c], fmap[u1_c]
            return d_a * w0 + d_b * (w0 ** 2) + d_g * (w0 * w1)

        formulas_audit[dom_a] = f"{a_c} * {u0_a} + {b_c} * {u0_a}**2 + {g_c} * ({u0_a} * {u1_a})"
        formulas_audit[dom_c] = f"{d_a} * {u0_c} + {d_b} * {u0_c}**2 + {d_g} * ({u0_c} * {u1_c})"

        u0_1 = rng.uniform(0.05, 0.24, size=24)
        u1_1 = rng.uniform(-0.02, 0.02, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u0_1, u1_1]),
            "y": a_c * u0_1 + b_c * (u0_1 ** 2) + g_c * (u0_1 * u1_1) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.055, "noise": 0.010, "is_noise_step": False,
        })
        u0_2 = rng.uniform(0.05, 0.24, size=24)
        u1_2 = rng.uniform(-0.02, 0.02, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u0_2, u1_2]),
            "y": a_c * u0_2 + b_c * (u0_2 ** 2) + g_c * (u0_2 * u1_2) + rng.normal(0.0, 0.022, size=24),
            "tol": 0.055, "noise": 0.022, "is_noise_step": True,
        })
        u0_3 = rng.uniform(0.32, 0.58, size=24)
        u1_3 = rng.uniform(-0.02, 0.02, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u0_3, u1_3]),
            "y": a_c * u0_3 + b_c * (u0_3 ** 2) + g_c * (u0_3 * u1_3) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.048, "noise": 0.010, "is_noise_step": False,
        })
        u0_4 = rng.uniform(2.30, 3.90, size=28)
        u1_4 = rng.uniform(-0.03, 0.03, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u0_4, u1_4]),
            "y": a_c * u0_4 + b_c * (u0_4 ** 2) + g_c * (u0_4 * u1_4) + rng.normal(0.0, 0.035, size=28),
            "tol": 0.175, "noise": 0.035, "is_noise_step": False,
        })
        u0_5 = rng.uniform(0.65, 2.40, size=32)
        u1_5 = rng.uniform(0.50, 2.40, size=32)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u0_5, u1_5]),
            "y": a_c * u0_5 + b_c * (u0_5 ** 2) + g_c * (u0_5 * u1_5) + rng.normal(0.0, 0.022, size=32),
            "tol": 0.105, "noise": 0.022, "is_noise_step": False,
        })
        wc0 = np.linspace(0.10, 1.70, 14)
        wc1 = rng.uniform(0.15, 1.25, size=14)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([wc1, wc0]),
            "y": d_a * wc0 + d_b * (wc0 ** 2) + d_g * (wc0 * wc1) + rng.normal(0.0, 0.008, size=14),
            "tol": 0.085, "noise": 0.008, "is_noise_step": False,
        }
        u0_6 = rng.uniform(0.15, 3.60, size=30)
        u1_6 = rng.uniform(0.00, 2.20, size=30)
        collapse_batch = {
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u0_6, u1_6]),
            "y": a_c * u0_6 + b_c * (u0_6 ** 2) + g_c * (u0_6 * u1_6) + rng.normal(0.0, 0.025, size=30),
            "tol": 0.135, "noise": 0.025, "is_noise_step": False,
        }
        pt0 = np.linspace(1.6, 3.2, 24)
        pt1 = np.linspace(1.2, 2.6, 24)
        heldout_probes.extend([
            _make_probe(
                probe_id=f"{world_id}_probe_trans_coupled", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([pt0, pt1]),
                y_arr=a_c * pt0 + b_c * (pt0 ** 2) + g_c * (pt0 * pt1), tolerance=0.165,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_u1_zero", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(0.04, 0.22, 20), np.zeros(20)]),
                y_arr=a_c * np.linspace(0.04, 0.22, 20) + b_c * (np.linspace(0.04, 0.22, 20) ** 2),
                tolerance=0.055,
                active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([np.linspace(1.2, 2.3, 20), np.linspace(1.5, 2.7, 20)]),
                y_arr=d_a * np.linspace(1.5, 2.7, 20) + d_b * (np.linspace(1.5, 2.7, 20) ** 2) + d_g * (np.linspace(1.5, 2.7, 20) * np.linspace(1.2, 2.3, 20)),
                tolerance=0.220,
                active_after_step=9,
            ),
        ])
    else:
        raise ValueError(f"Unsupported blind law family: {family}")

    # ------------------------------------------------------------------
    # Domain B: Confounded Causal System (randomized feature positions!)
    # ------------------------------------------------------------------
    # Randomize whether proxy X is col 0 or col 1, and add an independent distractor col 2 on half the worlds!
    has_distractor_b = (world_index % 2 == 0)
    feats_b = tuple(pool_b[:3]) if has_distractor_b else tuple(pool_b[:2])
    if world_index % 3 == 0:
        z_col_idx, x_col_idx = 0, 1
    else:
        x_col_idx, z_col_idx = 0, 1
    x_b_name = feats_b[x_col_idx]
    z_b_name = feats_b[z_col_idx]

    alpha_b = round(float(rng.uniform(0.80, 1.25)), 4)
    beta_b = round(float(rng.uniform(1.80, 2.60)), 4)
    sig_x_b, sig_z_b, sig_y_b = 0.006, 0.020, 0.015
    formulas_audit[dom_b] = f"{beta_b} * {z_b_name}_true (obs {x_b_name} = {alpha_b} * {z_b_name}_true)"

    def _pack_b_cols(x_vals: np.ndarray, z_vals: np.ndarray) -> np.ndarray:
        cols = [None] * len(feats_b)
        cols[x_col_idx] = x_vals
        cols[z_col_idx] = z_vals
        if has_distractor_b:
            cols[2] = rng.uniform(-1.0, 1.0, size=len(x_vals))
        return np.column_stack(cols)

    # B1: observational confounded batch
    zt_1 = rng.uniform(0.5, 3.4, size=32)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": _pack_b_cols(alpha_b * zt_1 + rng.normal(0.0, sig_x_b, size=32), zt_1 + rng.normal(0.0, sig_z_b, size=32)),
        "y": beta_b * zt_1 + rng.normal(0.0, sig_y_b, size=32),
        "tol": 0.105, "noise": sig_y_b, "is_noise_step": False,
        "is_int": False, "ivar": None,
    })
    # B2: observational noise distractor step
    zt_2 = rng.uniform(0.5, 3.4, size=28)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": _pack_b_cols(alpha_b * zt_2 + rng.normal(0.0, sig_x_b, size=28), zt_2 + rng.normal(0.0, sig_z_b, size=28)),
        "y": beta_b * zt_2 + rng.normal(0.0, 0.024, size=28),
        "tol": 0.105, "noise": 0.024, "is_noise_step": True,
        "is_int": False, "ivar": None,
    })
    # B3: interventional do(x_b_name) batch -> forces Reground
    zt_3 = rng.uniform(0.5, 3.4, size=32)
    xi_3 = rng.uniform(0.4, 3.6, size=32)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": _pack_b_cols(xi_3, zt_3 + rng.normal(0.0, sig_z_b, size=32)),
        "y": beta_b * zt_3 + rng.normal(0.0, sig_y_b, size=32),
        "tol": 0.105, "noise": sig_y_b, "is_noise_step": False,
        "is_int": True, "ivar": x_b_name,
    })
    # B4: confirmatory interventional batch
    zt_4 = rng.uniform(0.6, 3.3, size=28)
    xi_4 = rng.uniform(0.5, 3.5, size=28)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": _pack_b_cols(xi_4, zt_4 + rng.normal(0.0, sig_z_b, size=28)),
        "y": beta_b * zt_4 + rng.normal(0.0, sig_y_b, size=28),
        "tol": 0.105, "noise": sig_y_b, "is_noise_step": False,
        "is_int": True, "ivar": x_b_name,
    })

    # Append twin Domain C and Domain A confirmatory collapse batch (giving 5 + 4 + 1 + 1 = 11 + 1 = 12 base steps)
    staged_batches.append(twin_batch)
    staged_batches.append(collapse_batch)

    # Add 1 base noise step on Domain C + `n_extra_noise_steps` (so total steps span 12..18)
    # Wait: right now `staged_batches` has 5 (A1..A5) + 4 (B1..B4) + 1 (C1) + 1 (A6) = 11 steps; add 1 + n_extra_noise_steps -> 12..18 steps!
    for extra_i in range(1 + n_extra_noise_steps):
        if extra_i % 2 == 0:
            # Pure-noise confirmatory batch on Domain B interventional or observational
            zt_ex = rng.uniform(0.6, 3.2, size=24)
            xi_ex = rng.uniform(0.5, 3.4, size=24)
            staged_batches.append({
                "domain": dom_b, "features": feats_b,
                "x": _pack_b_cols(xi_ex, zt_ex + rng.normal(0.0, sig_z_b, size=24)),
                "y": beta_b * zt_ex + rng.normal(0.0, 0.022, size=24),
                "tol": 0.105, "noise": 0.022, "is_noise_step": True,
                "is_int": True, "ivar": x_b_name,
            })
        else:
            # Pure-noise confirmatory batch on Domain A
            base_x = collapse_batch["x"].copy()
            y_clean_ex = np.array(
                [eval_dom_a({fname: float(row[ci]) for ci, fname in enumerate(feats_a)}) for row in base_x],
                dtype=float,
            )
            staged_batches.append({
                "domain": dom_a, "features": feats_a,
                "x": base_x,
                "y": y_clean_ex + rng.normal(0.0, 0.024, size=len(base_x)),
                "tol": collapse_batch["tol"], "noise": 0.024, "is_noise_step": True,
            })

    # Held-out interventional & observational limiting probes for Domain B (strictly inside latent Z support [0.50, 3.40])
    gx = np.tile(np.linspace(0.45, 3.55, 6), 6)
    gz = np.repeat(np.linspace(0.55, 3.35, 6), 6)
    y_gz_int = np.array(
        [
            beta_b * _confounded_posterior_z(
                float(xv), float(zv), alpha_b, sig_x_b, sig_z_b, True, x_b_name, x_b_name, z_b_name,
                z_bounds=(0.50, 3.40),
            )
            for xv, zv in zip(gx, gz)
        ],
        dtype=float,
    )
    cols_int = [None] * len(feats_b)
    cols_int[x_col_idx] = gx
    cols_int[z_col_idx] = gz
    if has_distractor_b:
        cols_int[2] = np.zeros_like(gx)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_int_db", probe_kind="interventional_ood",
            domain=dom_b, feature_names=feats_b,
            x_arr=np.column_stack(cols_int),
            y_arr=y_gz_int,
            tolerance=0.120,
            is_interventional=True,
            intervened_var=x_b_name,
            active_after_step=7,
        )
    )

    z_obs_lim = np.linspace(0.60, 3.30, 24)
    cols_lim = [None] * len(feats_b)
    cols_lim[x_col_idx] = alpha_b * z_obs_lim
    cols_lim[z_col_idx] = z_obs_lim
    if has_distractor_b:
        cols_lim[2] = np.zeros_like(z_obs_lim)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_lim_obs_db", probe_kind="limiting_case",
            domain=dom_b, feature_names=feats_b,
            x_arr=np.column_stack(cols_lim),
            y_arr=beta_b * z_obs_lim,
            tolerance=0.110,
            is_interventional=False,
            intervened_var=None,
            active_after_step=7,
        )
    )

    # Convert staged batches into numbered WorldObservations
    observations: list[WorldObservation] = []
    systematic_steps: list[int] = []
    noise_only_steps: list[int] = []
    for step_idx, bspec in enumerate(staged_batches):
        if bspec.get("is_noise_step", False):
            noise_only_steps.append(step_idx)
        else:
            systematic_steps.append(step_idx)
        observations.append(
            _make_observation(
                world_id=world_id,
                step_index=step_idx,
                domain=bspec["domain"],
                feature_names=bspec["features"],
                x_arr=bspec["x"],
                y_arr=bspec["y"],
                tolerance=bspec["tol"],
                noise_std_hint=bspec["noise"],
                is_interventional=bool(bspec.get("is_int", False)),
                intervened_var=bspec.get("ivar", None),
            )
        )

    def active_query_oracle(
        domain: str,
        feature_names: tuple[str, ...],
        query_x_rows: list[tuple[float, ...]],
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> list[float]:
        out: list[float] = []
        for idx, row in enumerate(query_x_rows):
            fmap = {fname: float(row[ci]) for ci, fname in enumerate(feature_names)}
            if domain == dom_a:
                y_clean = eval_dom_a(fmap)
                n_val = _deterministic_box_muller_noise(world_seed, domain, idx, tuple(row), is_interventional, intervened_var, 0.015)
                out.append(round(float(y_clean + n_val), 8))
            elif domain == dom_c:
                y_clean = eval_dom_c(fmap)
                n_val = _deterministic_box_muller_noise(world_seed, domain, idx, tuple(row), is_interventional, intervened_var, 0.010)
                out.append(round(float(y_clean + n_val), 8))
            elif domain == dom_b:
                z_est = _confounded_posterior_z(
                    x_val=fmap[x_b_name],
                    z_obs_val=fmap[z_b_name],
                    alpha_xz=alpha_b,
                    sigma_x=sig_x_b,
                    sigma_z_obs=sig_z_b,
                    is_interventional=is_interventional,
                    intervened_var=intervened_var,
                    x_name=x_b_name,
                    z_name=z_b_name,
                    z_bounds=(0.50, 3.40),
                )
                y_clean = beta_b * z_est
                n_val = _deterministic_box_muller_noise(world_seed, domain, idx, tuple(row), is_interventional, intervened_var, sig_y_b)
                out.append(round(float(y_clean + n_val), 8))
            else:
                raise ValueError(f"Unknown domain '{domain}' in {world_id} active_query_oracle")
        return out

    episode = HiddenWorldEpisode(
        world_id=world_id,
        seed=world_seed,
        description=f"Blind multi-world episode {world_index} ({len(observations)} steps, 3 domains).",
        observations=observations,
        heldout_probes=heldout_probes,
        active_query_oracle=active_query_oracle,
        oracle_audit_metadata={
            "law_family": family,
            "ground_truth_formulas": formulas_audit,
            "hidden_causal_graphs": {
                dom_b: [(f"{z_b_name}_true", x_b_name), (f"{z_b_name}_true", "y"), (f"{z_b_name}_true", z_b_name)],
            },
            "systematic_steps": systematic_steps,
            "noise_only_steps": noise_only_steps,
        },
    )
    assert_world_zero_leakage(episode)
    return episode


def build_blind_multiworld_suite(n_worlds: int = 12, base_seed: int = 2026) -> list[HiddenWorldEpisode]:
    """Generate `n_worlds` independent randomized blind worlds (`12-18` steps each)."""
    if n_worlds <= 0:
        raise ValueError("n_worlds must be positive")
    families = (
        "poly_transition",
        "dimensionless_product",
        "rational_saturation",
        "coupled_quad_interaction",
    )
    master_rng = np.random.default_rng(base_seed)
    family_schedule = [families[i % len(families)] for i in range(n_worlds)]
    master_rng.shuffle(family_schedule)

    worlds: list[HiddenWorldEpisode] = []
    for i in range(n_worlds):
        w_seed = int(base_seed * 1009 + i * 7919 + int(master_rng.integers(1, 10000)))
        worlds.append(_build_single_blind_world(world_index=i, world_seed=w_seed, family=family_schedule[i]))
    return worlds


# ============================================================================
# 2b. Out-of-Template (OOT) Stress Suite (Outside Built-In M11.2 Basis)
# ============================================================================


def _build_single_oot_world(world_index: int, world_seed: int, family: str) -> HiddenWorldEpisode:
    """Build one zero-leakage Out-of-Template episode (`12` steps) genuinely outside M11.2's algebraic templates."""
    rng = np.random.default_rng(world_seed)
    world_id = f"oot_m11_w{world_index:02d}"

    pool_indices = rng.choice(len(_SAFE_FEATURE_POOLS), size=3, replace=False)
    pool_a = list(_SAFE_FEATURE_POOLS[int(pool_indices[0])])
    pool_b = list(_SAFE_FEATURE_POOLS[int(pool_indices[1])])
    pool_c = list(_SAFE_FEATURE_POOLS[int(pool_indices[2])])
    rng.shuffle(pool_a)
    rng.shuffle(pool_b)
    rng.shuffle(pool_c)

    dom_a = f"{world_id}_da"
    dom_b = f"{world_id}_db"
    dom_c = f"{world_id}_dc"

    feats_a = (pool_a[0], pool_a[1])
    feats_c = (pool_c[1], pool_c[0])
    u_a = feats_a[0]
    u_c = feats_c[1]

    staged_batches: list[dict[str, Any]] = []
    heldout_probes: list[EvaluationProbe] = []
    formulas_audit: dict[str, str] = {}

    if family == "damped_oscillator_drift":
        # y = a * sin(omega * u) * exp(-gamma * u) + b * u
        amp_a = round(float(rng.uniform(2.40, 3.20)), 4)
        omega_a = round(float(rng.uniform(2.80, 3.50)), 4)
        gamma_a = round(float(rng.uniform(0.28, 0.42)), 4)
        drift_a = round(float(rng.uniform(0.35, 0.65)), 4)

        amp_c = round(float(rng.uniform(2.00, 2.90)), 4)
        omega_c = round(float(rng.uniform(2.50, 3.30)), 4)
        gamma_c = round(float(rng.uniform(0.25, 0.40)), 4)
        drift_c = round(float(rng.uniform(0.30, 0.60)), 4)

        def eval_dom_a(fmap: dict[str, float]) -> float:
            u = fmap[u_a]
            return amp_a * math.sin(omega_a * u) * math.exp(-gamma_a * u) + drift_a * u

        def eval_dom_c(fmap: dict[str, float]) -> float:
            w = fmap[u_c]
            return amp_c * math.sin(omega_c * w) * math.exp(-gamma_c * w) + drift_c * w

        formulas_audit[dom_a] = f"{amp_a} * sin({omega_a} * {u_a}) * exp(-{gamma_a} * {u_a}) + {drift_a} * {u_a}"
        formulas_audit[dom_c] = f"{amp_c} * sin({omega_c} * {u_c}) * exp(-{gamma_c} * {u_c}) + {drift_c} * {u_c}"

        def _vec_a(u_vec: np.ndarray) -> np.ndarray:
            return amp_a * np.sin(omega_a * u_vec) * np.exp(-gamma_a * u_vec) + drift_a * u_vec

        def _vec_c(w_vec: np.ndarray) -> np.ndarray:
            return amp_c * np.sin(omega_c * w_vec) * np.exp(-gamma_c * w_vec) + drift_c * w_vec

        # A1: small-u linear limit (u in [0.02, 0.14])
        u1 = rng.uniform(0.02, 0.14, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u1, rng.uniform(-0.4, 0.4, size=24)]),
            "y": _vec_a(u1) + rng.normal(0.0, 0.012, size=24),
            "tol": 0.075, "is_noise_step": False,
        })
        # A2: noise step in small-u limit
        u2 = rng.uniform(0.02, 0.14, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u2, rng.uniform(-0.4, 0.4, size=24)]),
            "y": _vec_a(u2) + rng.normal(0.0, 0.022, size=24),
            "tol": 0.075, "is_noise_step": True,
        })
        # A3: first crest & sign-reversing trough (u in [0.40, 2.20])
        u3 = rng.uniform(0.40, 2.20, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u3, rng.uniform(-0.4, 0.4, size=28)]),
            "y": _vec_a(u3) + rng.normal(0.0, 0.015, size=28),
            "tol": 0.075, "is_noise_step": False,
        })
        # A4: multi-cycle damped oscillation (u in [2.30, 5.20])
        u4 = rng.uniform(2.30, 5.20, size=32)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u4, rng.uniform(-0.4, 0.4, size=32)]),
            "y": _vec_a(u4) + rng.normal(0.0, 0.018, size=32),
            "tol": 0.080, "is_noise_step": False,
        })
        # A5: broad oscillatory span (u in [0.15, 6.00])
        u5 = np.linspace(0.15, 6.00, 36)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u5, rng.uniform(-0.4, 0.4, size=36)]),
            "y": _vec_a(u5) + rng.normal(0.0, 0.015, size=36),
            "tol": 0.080, "is_noise_step": False,
        })
        wc = np.linspace(0.15, 3.40, 18)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([rng.uniform(-0.4, 0.4, size=18), wc]),
            "y": _vec_c(wc) + rng.normal(0.0, 0.012, size=18),
            "tol": 0.080, "is_noise_step": False,
        }
        u6 = np.linspace(0.10, 6.40, 32)
        collapse_batch = {
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u6, rng.uniform(-0.4, 0.4, size=32)]),
            "y": _vec_a(u6) + rng.normal(0.0, 0.018, size=32),
            "tol": 0.080, "is_noise_step": False,
        }

        z20 = np.zeros(20)
        ug_oot = np.linspace(6.50, 8.20, 20)
        ulim_oot = np.linspace(0.02, 0.12, 20)
        wx_oot = np.linspace(3.60, 6.20, 20)
        heldout_probes.extend([
            _make_probe(
                probe_id=f"{world_id}_probe_trans_osc", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug_oot, z20]), y_arr=_vec_a(ug_oot),
                tolerance=0.090, active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_small_u", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ulim_oot, z20]), y_arr=_vec_a(ulim_oot),
                tolerance=0.070, active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([z20, wx_oot]), y_arr=_vec_c(wx_oot),
                tolerance=0.100, active_after_step=9,
            ),
        ])

    elif family == "saturating_exponential_drift":
        # y = a * (1 - exp(-k * u)) + c * u (non-monotonic Bateman surge-depletion when c < 0, sharp knee + linear ramp when c > 0)
        amp_a = round(float(rng.uniform(4.40, 5.80)), 4)
        rate_k = round(float(rng.uniform(2.20, 3.20)), 4)
        slope_c = round(float(rng.uniform(-0.65, -0.45) if world_index % 2 == 0 else rng.uniform(0.55, 0.80)), 4)

        amp_c = round(float(rng.uniform(3.80, 5.00)), 4)
        rate_kc = round(float(rng.uniform(2.00, 2.90)), 4)
        slope_cc = round(float(rng.uniform(-0.55, -0.38) if world_index % 2 == 0 else rng.uniform(0.45, 0.70)), 4)

        def eval_dom_a(fmap: dict[str, float]) -> float:
            u = max(fmap[u_a], 0.0)
            return amp_a * (1.0 - math.exp(-rate_k * u)) + slope_c * u

        def eval_dom_c(fmap: dict[str, float]) -> float:
            w = max(fmap[u_c], 0.0)
            return amp_c * (1.0 - math.exp(-rate_kc * w)) + slope_cc * w

        formulas_audit[dom_a] = f"{amp_a} * (1.0 - exp(-{rate_k} * {u_a})) + ({slope_c}) * {u_a}"
        formulas_audit[dom_c] = f"{amp_c} * (1.0 - exp(-{rate_kc} * {u_c})) + ({slope_cc}) * {u_c}"

        def _vec_a(u_vec: np.ndarray) -> np.ndarray:
            return amp_a * (1.0 - np.exp(-rate_k * u_vec)) + slope_c * u_vec

        def _vec_c(w_vec: np.ndarray) -> np.ndarray:
            return amp_c * (1.0 - np.exp(-rate_kc * w_vec)) + slope_cc * w_vec

        # A1: initial ultra-short time (u in [0.01, 0.08], locally linear)
        u1 = rng.uniform(0.01, 0.08, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u1, rng.uniform(-0.4, 0.4, size=24)]),
            "y": _vec_a(u1) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.065, "is_noise_step": False,
        })
        # A2: noise step
        u2 = rng.uniform(0.01, 0.08, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u2, rng.uniform(-0.4, 0.4, size=24)]),
            "y": _vec_a(u2) + rng.normal(0.0, 0.020, size=24),
            "tol": 0.065, "is_noise_step": True,
        })
        # A3: exponential knee turnaround (u in [0.35, 1.80])
        u3 = rng.uniform(0.35, 1.80, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u3, rng.uniform(-0.4, 0.4, size=28)]),
            "y": _vec_a(u3) + rng.normal(0.0, 0.015, size=28),
            "tol": 0.065, "is_noise_step": False,
        })
        # A4: asymptotic linear-drift tail (u in [3.50, 8.50])
        u4 = rng.uniform(3.50, 8.50, size=30)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u4, rng.uniform(-0.4, 0.4, size=30)]),
            "y": _vec_a(u4) + rng.normal(0.0, 0.015, size=30),
            "tol": 0.065, "is_noise_step": False,
        })
        # A5: full span coupling knee + asymptotic linear drift (u in [0.05, 8.50])
        u5 = np.linspace(0.05, 8.50, 34)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u5, rng.uniform(-0.4, 0.4, size=34)]),
            "y": _vec_a(u5) + rng.normal(0.0, 0.015, size=34),
            "tol": 0.065, "is_noise_step": False,
        })
        wc = np.linspace(0.10, 4.50, 18)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([rng.uniform(-0.4, 0.4, size=18), wc]),
            "y": _vec_c(wc) + rng.normal(0.0, 0.012, size=18),
            "tol": 0.070, "is_noise_step": False,
        }
        u6 = np.linspace(0.05, 9.00, 32)
        collapse_batch = {
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u6, rng.uniform(-0.4, 0.4, size=32)]),
            "y": _vec_a(u6) + rng.normal(0.0, 0.015, size=32),
            "tol": 0.065, "is_noise_step": False,
        }

        z20 = np.zeros(20)
        ug_oot = np.linspace(1.85, 3.40, 20)
        uext_oot = np.linspace(9.20, 11.50, 20)
        ulim_oot = np.linspace(0.01, 0.07, 20)
        wx_oot = np.linspace(5.00, 9.50, 20)
        heldout_probes.extend([
            _make_probe(
                probe_id=f"{world_id}_probe_trans_exp_gap", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug_oot, z20]), y_arr=_vec_a(ug_oot),
                tolerance=0.075, active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_exp_tail", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([uext_oot, z20]), y_arr=_vec_a(uext_oot),
                tolerance=0.085, active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_short_u", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ulim_oot, z20]), y_arr=_vec_a(ulim_oot),
                tolerance=0.060, active_after_step=4,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([z20, wx_oot]), y_arr=_vec_c(wx_oot),
                tolerance=0.090, active_after_step=9,
            ),
        ])
    else:
        raise ValueError(f"Unsupported OOT law family: {family}")

    # Confounded oscillatory causal Domain B: Y = beta * sin(1.7 * Z_true) (outside M11.2 causal dictionary!)
    feats_b = (pool_b[0], pool_b[1])
    x_b_name, z_b_name = feats_b[0], feats_b[1]
    alpha_b = round(float(rng.uniform(0.85, 1.15)), 4)
    beta_b = round(float(rng.uniform(2.10, 2.80)), 4)
    freq_b = 1.70
    sig_x_b, sig_z_b, sig_y_b = 0.006, 0.018, 0.015
    formulas_audit[dom_b] = f"{beta_b} * sin({freq_b} * {z_b_name}_true)"

    zt_1 = rng.uniform(0.10, 0.45, size=28)  # small-Z linear-looking observational regime
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": np.column_stack([alpha_b * zt_1 + rng.normal(0.0, sig_x_b, size=28), zt_1 + rng.normal(0.0, sig_z_b, size=28)]),
        "y": beta_b * np.sin(freq_b * zt_1) + rng.normal(0.0, sig_y_b, size=28),
        "tol": 0.090, "is_noise_step": False, "is_int": False, "ivar": None,
    })
    zt_2 = rng.uniform(0.10, 0.45, size=24)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": np.column_stack([alpha_b * zt_2 + rng.normal(0.0, sig_x_b, size=24), zt_2 + rng.normal(0.0, sig_z_b, size=24)]),
        "y": beta_b * np.sin(freq_b * zt_2) + rng.normal(0.0, 0.022, size=24),
        "tol": 0.090, "is_noise_step": True, "is_int": False, "ivar": None,
    })
    zt_3 = rng.uniform(0.20, 3.10, size=32)  # broad sinusoidal interventional do(x_b_name)
    xi_3 = rng.uniform(0.20, 3.10, size=32)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": np.column_stack([xi_3, zt_3 + rng.normal(0.0, sig_z_b, size=32)]),
        "y": beta_b * np.sin(freq_b * zt_3) + rng.normal(0.0, sig_y_b, size=32),
        "tol": 0.085, "is_noise_step": False, "is_int": True, "ivar": x_b_name,
    })
    zt_4 = rng.uniform(0.20, 3.10, size=28)
    xi_4 = rng.uniform(0.20, 3.10, size=28)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": np.column_stack([xi_4, zt_4 + rng.normal(0.0, sig_z_b, size=28)]),
        "y": beta_b * np.sin(freq_b * zt_4) + rng.normal(0.0, sig_y_b, size=28),
        "tol": 0.085, "is_noise_step": False, "is_int": True, "ivar": x_b_name,
    })

    staged_batches.append(twin_batch)
    staged_batches.append(collapse_batch)

    # Step 11: confirmatory noise step -> exact 12 steps
    zt_5 = rng.uniform(0.20, 3.10, size=24)
    xi_5 = rng.uniform(0.20, 3.10, size=24)
    staged_batches.append({
        "domain": dom_b, "features": feats_b,
        "x": np.column_stack([xi_5, zt_5 + rng.normal(0.0, sig_z_b, size=24)]),
        "y": beta_b * np.sin(freq_b * zt_5) + rng.normal(0.0, 0.020, size=24),
        "tol": 0.085, "is_noise_step": True, "is_int": True, "ivar": x_b_name,
    })

    gx = np.tile(np.linspace(0.30, 3.00, 5), 5)
    gz = np.repeat(np.linspace(0.30, 3.00, 5), 5)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_int_db", probe_kind="interventional_ood",
            domain=dom_b, feature_names=feats_b,
            x_arr=np.column_stack([gx, gz]),
            y_arr=beta_b * np.sin(freq_b * gz),
            tolerance=0.095,
            is_interventional=True,
            intervened_var=x_b_name,
            active_after_step=7,
        )
    )
    z_lim_b = np.linspace(0.10, 0.42, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_lim_obs_db", probe_kind="limiting_case",
            domain=dom_b, feature_names=feats_b,
            x_arr=np.column_stack([alpha_b * z_lim_b, z_lim_b]),
            y_arr=beta_b * np.sin(freq_b * z_lim_b),
            tolerance=0.085,
            is_interventional=False,
            intervened_var=None,
            active_after_step=7,
        )
    )

    observations: list[WorldObservation] = []
    systematic_steps: list[int] = []
    noise_only_steps: list[int] = []
    for step_idx, bspec in enumerate(staged_batches):
        if bspec.get("is_noise_step", False):
            noise_only_steps.append(step_idx)
        else:
            systematic_steps.append(step_idx)
        observations.append(
            _make_observation(
                world_id=world_id,
                step_index=step_idx,
                domain=bspec["domain"],
                feature_names=bspec["features"],
                x_arr=bspec["x"],
                y_arr=bspec["y"],
                tolerance=bspec["tol"],
                is_interventional=bool(bspec.get("is_int", False)),
                intervened_var=bspec.get("ivar", None),
            )
        )

    def active_query_oracle(
        domain: str,
        feature_names: tuple[str, ...],
        query_x_rows: list[tuple[float, ...]],
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> list[float]:
        out: list[float] = []
        for idx, row in enumerate(query_x_rows):
            fmap = {fname: float(row[ci]) for ci, fname in enumerate(feature_names)}
            if domain == dom_a:
                y_clean = eval_dom_a(fmap)
            elif domain == dom_c:
                y_clean = eval_dom_c(fmap)
            elif domain == dom_b:
                z_est = _confounded_posterior_z(
                    x_val=fmap[x_b_name],
                    z_obs_val=fmap[z_b_name],
                    alpha_xz=alpha_b,
                    sigma_x=sig_x_b,
                    sigma_z_obs=sig_z_b,
                    is_interventional=is_interventional,
                    intervened_var=intervened_var,
                    x_name=x_b_name,
                    z_name=z_b_name,
                    z_bounds=(0.10, 3.10),
                )
                y_clean = beta_b * math.sin(freq_b * z_est)
            else:
                raise ValueError(f"Unknown domain '{domain}' in {world_id} active_query_oracle")
            n_val = _deterministic_box_muller_noise(world_seed, domain, idx, tuple(row), is_interventional, intervened_var, 0.015)
            out.append(round(float(y_clean + n_val), 8))
        return out

    episode = HiddenWorldEpisode(
        world_id=world_id,
        seed=world_seed,
        description=f"Out-of-template stress episode {world_index} ({family}, {len(observations)} steps).",
        observations=observations,
        heldout_probes=heldout_probes,
        active_query_oracle=active_query_oracle,
        oracle_audit_metadata={
            "law_family": family,
            "is_out_of_template": True,
            "ground_truth_formulas": formulas_audit,
            "hidden_causal_graphs": {
                dom_b: [(f"{z_b_name}_true", x_b_name), (f"{z_b_name}_true", "y"), (f"{z_b_name}_true", z_b_name)],
            },
            "systematic_steps": systematic_steps,
            "noise_only_steps": noise_only_steps,
        },
    )
    assert_world_zero_leakage(episode)
    return episode


def build_out_of_template_suite(n_worlds: int = 4, base_seed: int = 3026) -> list[HiddenWorldEpisode]:
    """Generate `n_worlds` Out-of-Template (`OOT`) worlds using transcendental physics outside M11.2's basis."""
    if n_worlds <= 0:
        raise ValueError("n_worlds must be positive")
    oot_families = ("damped_oscillator_drift", "saturating_exponential_drift")
    worlds: list[HiddenWorldEpisode] = []
    for i in range(n_worlds):
        fam = oot_families[i % len(oot_families)]
        w_seed = int(base_seed * 1013 + i * 6151)
        worlds.append(_build_single_oot_world(world_index=i, world_seed=w_seed, family=fam))
    return worlds


# ============================================================================
# 3. Blanket-vs-Full-Reverification Scaling Suite
# ============================================================================


def build_blanket_scaling_world(
    n_domains: int = 10,
    obligations_per_domain: int = 6,
    seed: int = 7,
) -> HiddenWorldEpisode:
    """Build multi-domain scaling world testing `DynamicRevisionBlanket` savings & 100% parity.

    Disjoint domain-role assignment for ALL `n_domains >= 2` (zero index collisions at `n=2` or `n=3`):
      - `scale_dom_00` (`coupled_shared_root`) & `scale_dom_01` (`coupled_shared_peer`): obey the same
        universal quadratic law `1.65 * __r0 + 0.75 * __r0**2` in Phase 1 so `FullHegel` promotes a
        single live shared `abstract_principle` (`domain="*"`) predicting BOTH domains!
      - `scale_dom_02` (when `n_domains >= 3`): `confounded` causal domain (`Z -> X, Z -> Y`).
      - `scale_dom_03` (when `n_domains >= 4`): `isolated_target_poly` domain (`a*u + b*u**2`).
      - `scale_dom_04..scale_dom_{n-1}` (when `n_domains >= 5`): independent linear mechanisms.

    Post-history revision challenges:
      1. Local nonlinear contradictions in `isolated_target_poly` (`n >= 4`) -> local blanket cutoff.
      2. Local interventional `do(X)` contradiction in `confounded` (`n >= 3`) -> local `Reground` cutoff.
      3. Live shared-ancestor parameter calibration challenge on `scale_dom_01` (`w in [3.2, 4.6]`,
         `b_eff = 0.782` vs `0.750` -> `AncestorReweight` / fork on shared `unified_principle` (`domain="*"`),
         requiring `DynamicRevisionBlanket` to re-verify ALL obligations across BOTH `scale_dom_00` AND
         `scale_dom_01` while reusing certificates on `scale_dom_02..scale_dom_{n-1}`!).
    """
    if n_domains < 2:
        raise ValueError("n_domains must be >= 2")
    if obligations_per_domain < 1:
        raise ValueError("obligations_per_domain must be >= 1")

    rng = np.random.default_rng(seed)
    world_id = f"blanket_scale_d{n_domains}_k{obligations_per_domain}"
    observations: list[WorldObservation] = []
    heldout_probes: list[EvaluationProbe] = []
    formulas_audit: dict[str, str] = {}
    systematic_steps: list[int] = []
    noise_only_steps: list[int] = []

    a_shared, b_shared_p1, b_shared_p3 = 1.65, 0.75, 0.782

    domain_specs: list[dict[str, Any]] = []
    for d_idx in range(n_domains):
        dom_name = f"scale_dom_{d_idx:02d}"
        pool = _SAFE_FEATURE_POOLS[d_idx % len(_SAFE_FEATURE_POOLS)]
        if d_idx == 0:
            feats = (pool[0], pool[1])
            formulas_audit[dom_name] = f"{a_shared} * {feats[0]} + {b_shared_p1} * {feats[0]}**2"
            domain_specs.append({
                "domain": dom_name,
                "kind": "coupled_shared_root",
                "feats": feats,
                "active_feat": feats[0],
                "a": a_shared,
                "b": b_shared_p1,
            })
        elif d_idx == 1:
            feats = (pool[1], pool[0])
            formulas_audit[dom_name] = f"{a_shared} * {feats[1]} + {b_shared_p1} * {feats[1]}**2"
            domain_specs.append({
                "domain": dom_name,
                "kind": "coupled_shared_peer",
                "feats": feats,
                "active_feat": feats[1],
                "a": a_shared,
                "b": b_shared_p1,
            })
        elif d_idx == 2:
            feats = (pool[0], pool[1])
            al, be = 0.90, 2.15
            formulas_audit[dom_name] = f"{be} * {feats[1]}_true"
            domain_specs.append({
                "domain": dom_name,
                "kind": "confounded",
                "feats": feats,
                "alpha": al,
                "beta": be,
            })
        elif d_idx == 3:
            feats = (pool[0], pool[1])
            ai, bi = 1.60, 0.75
            formulas_audit[dom_name] = f"{ai} * {feats[0]} + {bi} * {feats[0]}**2"
            domain_specs.append({
                "domain": dom_name,
                "kind": "isolated_target_poly",
                "feats": feats,
                "active_feat": feats[0],
                "a": ai,
                "b": bi,
            })
        else:
            feats = (pool[0], pool[1])
            c0 = round(float(rng.uniform(0.2, 0.8)), 4)
            c1 = round(float(rng.uniform(1.1, 2.2)), 4)
            c2 = round(float(rng.uniform(-0.6, 0.6)), 4)
            formulas_audit[dom_name] = f"{c0} + {c1} * {feats[0]} + {c2} * {feats[1]}"
            domain_specs.append({
                "domain": dom_name,
                "kind": "independent_linear",
                "feats": feats,
                "c0": c0,
                "c1": c1,
                "c2": c2,
            })

    step_counter = 0

    # Phase 1: Populate `n_domains * obligations_per_domain` historical obligations
    for spec in domain_specs:
        dom = spec["domain"]
        feats = spec["feats"]
        kind = spec["kind"]
        for ob_i in range(obligations_per_domain):
            if kind == "coupled_shared_root":
                # Establish unified quadratic law on scale_dom_00 across low, high, and mid regimes
                if ob_i == 0 and obligations_per_domain >= 2:
                    u = rng.uniform(0.06, 0.26, size=22)
                    tol = 0.065
                elif ob_i == 1 and obligations_per_domain >= 2:
                    u = rng.uniform(1.50, 2.20, size=22)
                    tol = 0.115
                elif ob_i == 2 and obligations_per_domain >= 3:
                    u = rng.uniform(0.65, 1.35, size=22)
                    tol = 0.095
                else:
                    u = np.linspace(0.10, 2.15, 22)
                    tol = 0.115
                y = spec["a"] * u + spec["b"] * (u ** 2) + rng.normal(0.0, 0.006, size=22)
                x_arr = np.column_stack([u, rng.uniform(-0.4, 0.4, size=22)])
                is_noise = (ob_i >= 3)
            elif kind == "coupled_shared_peer":
                # Same universal constants (1.65, 0.75) on permuted feature `feats[1]` -> promotes shared `domain="*"` principle!
                w = np.linspace(0.12, 2.10, 20) + rng.normal(0.0, 0.015, size=20)
                w = np.clip(w, 0.08, 2.15)
                y = spec["a"] * w + spec["b"] * (w ** 2) + rng.normal(0.0, 0.008, size=20)
                x_arr = np.column_stack([rng.uniform(-0.4, 0.4, size=20), w])
                tol = 0.115
                is_noise = (ob_i >= 1)
            elif kind == "confounded":
                zt = rng.uniform(0.5, 3.2, size=24)
                xo = spec["alpha"] * zt + rng.normal(0.0, 0.006, size=24)
                zo = zt + rng.normal(0.0, 0.020, size=24)
                y = spec["beta"] * zt + rng.normal(0.0, 0.015, size=24)
                x_arr = np.column_stack([xo, zo])
                tol = 0.095
                is_noise = (ob_i >= 1)
            elif kind == "isolated_target_poly":
                u = rng.uniform(0.05, 0.25, size=20)
                y = spec["a"] * u + spec["b"] * (u ** 2) + rng.normal(0.0, 0.010, size=20)
                x_arr = np.column_stack([u, rng.uniform(-0.4, 0.4, size=20)])
                tol = 0.058
                is_noise = (ob_i >= 1)
            else:
                x0 = rng.uniform(-1.5, 1.5, size=20)
                x1 = rng.uniform(-1.5, 1.5, size=20)
                y = spec["c0"] + spec["c1"] * x0 + spec["c2"] * x1 + rng.normal(0.0, 0.012, size=20)
                x_arr = np.column_stack([x0, x1])
                tol = 0.065
                is_noise = (ob_i >= 1)

            if is_noise:
                noise_only_steps.append(step_counter)
            else:
                systematic_steps.append(step_counter)
            observations.append(
                _make_observation(
                    world_id=world_id,
                    step_index=step_counter,
                    domain=dom,
                    feature_names=feats,
                    x_arr=x_arr,
                    y_arr=y,
                    tolerance=tol,
                )
            )
            step_counter += 1

    # Phase 2a: Local contradiction in `isolated_target_poly` (strictly when present, n_domains >= 4)
    iso_specs = [sp for sp in domain_specs if sp["kind"] == "isolated_target_poly"]
    iso_done_step = max(step_counter - 1, 0)
    if iso_specs:
        iso_spec = iso_specs[0]
        for u_lo, u_hi, tol_iso in ((2.40, 4.10, 0.165), (0.85, 1.95, 0.090)):
            u_iso = rng.uniform(u_lo, u_hi, size=24)
            y_iso = iso_spec["a"] * u_iso + iso_spec["b"] * (u_iso ** 2) + rng.normal(0.0, 0.020, size=24)
            systematic_steps.append(step_counter)
            observations.append(
                _make_observation(
                    world_id=world_id,
                    step_index=step_counter,
                    domain=iso_spec["domain"],
                    feature_names=iso_spec["feats"],
                    x_arr=np.column_stack([u_iso, rng.uniform(-0.4, 0.4, size=24)]),
                    y_arr=y_iso,
                    tolerance=tol_iso,
                )
            )
            iso_done_step = step_counter
            step_counter += 1

    # Phase 2b: Local interventional `do(X)` contradiction in `confounded` (strictly when present, n_domains >= 3)
    conf_specs = [sp for sp in domain_specs if sp["kind"] == "confounded"]
    conf_done_step = max(step_counter - 1, 0)
    if conf_specs:
        conf_spec = conf_specs[0]
        zt_c = rng.uniform(0.5, 3.2, size=28)
        xi_c = rng.uniform(0.4, 3.1, size=28)
        zo_c = zt_c + rng.normal(0.0, 0.020, size=28)
        y_c = conf_spec["beta"] * zt_c + rng.normal(0.0, 0.015, size=28)
        systematic_steps.append(step_counter)
        observations.append(
            _make_observation(
                world_id=world_id,
                step_index=step_counter,
                domain=conf_spec["domain"],
                feature_names=conf_spec["feats"],
                x_arr=np.column_stack([xi_c, zo_c]),
                y_arr=y_c,
                tolerance=0.095,
                is_interventional=True,
                intervened_var=conf_spec["feats"][0],
            )
        )
        conf_done_step = step_counter
        step_counter += 1

    # Phase 3: Live shared-ancestor contradiction on `scale_dom_01` (`w in [3.20, 4.50]`, `b_shared_p3 = 0.782`).
    # Exceeds Phase 1 `b = 0.750` prediction by ~0.50 >> tol 0.115, forcing revision of the shared `domain="*"`
    # `unified_principle` (re-verifying ALL obligations across BOTH `scale_dom_00` and `scale_dom_01` while
    # reusing certificates on `scale_dom_02..scale_dom_{n-1}`)!
    peer_spec = domain_specs[1]
    root_spec = domain_specs[0]
    w_peer = np.linspace(3.20, 4.50, 24)
    y_peer = a_shared * w_peer + b_shared_p3 * (w_peer ** 2) + rng.normal(0.0, 0.012, size=24)
    shared_ancestor_step = step_counter
    systematic_steps.append(step_counter)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=step_counter,
            domain=peer_spec["domain"],
            feature_names=peer_spec["feats"],
            x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=24), w_peer]),
            y_arr=y_peer,
            tolerance=0.115,
        )
    )
    step_counter += 1

    # Held-out probes matched strictly to each domain's true generating features
    if iso_specs:
        iso_spec = iso_specs[0]
        u_pr = np.linspace(2.00, 2.38, 20)
        heldout_probes.append(
            _make_probe(
                probe_id=f"{world_id}_probe_trans_iso",
                probe_kind="transition_ood",
                domain=iso_spec["domain"],
                feature_names=iso_spec["feats"],
                x_arr=np.column_stack([u_pr, np.zeros(20)]),
                y_arr=iso_spec["a"] * u_pr + iso_spec["b"] * (u_pr ** 2),
                tolerance=0.150,
                active_after_step=iso_done_step,
            )
        )
        heldout_probes.append(
            _make_probe(
                probe_id=f"{world_id}_probe_lim_iso",
                probe_kind="limiting_case",
                domain=iso_spec["domain"],
                feature_names=iso_spec["feats"],
                x_arr=np.column_stack([np.linspace(0.05, 0.22, 20), np.zeros(20)]),
                y_arr=iso_spec["a"] * np.linspace(0.05, 0.22, 20) + iso_spec["b"] * (np.linspace(0.05, 0.22, 20) ** 2),
                tolerance=0.055,
                active_after_step=iso_done_step,
            )
        )
    else:
        # For n_domains in {2, 3}, attach transition & limiting probes to `scale_dom_00` (`feats[0]` active)
        u_pr0 = np.linspace(2.25, 2.75, 20)
        heldout_probes.append(
            _make_probe(
                probe_id=f"{world_id}_probe_trans_root",
                probe_kind="transition_ood",
                domain=root_spec["domain"],
                feature_names=root_spec["feats"],
                x_arr=np.column_stack([u_pr0, np.zeros(20)]),
                y_arr=a_shared * u_pr0 + 0.5 * (b_shared_p1 + b_shared_p3) * (u_pr0 ** 2),
                tolerance=0.160,
                active_after_step=shared_ancestor_step,
            )
        )
        heldout_probes.append(
            _make_probe(
                probe_id=f"{world_id}_probe_lim_root",
                probe_kind="limiting_case",
                domain=root_spec["domain"],
                feature_names=root_spec["feats"],
                x_arr=np.column_stack([np.linspace(0.06, 0.24, 20), np.zeros(20)]),
                y_arr=a_shared * np.linspace(0.06, 0.24, 20) + b_shared_p1 * (np.linspace(0.06, 0.24, 20) ** 2),
                tolerance=0.065,
                active_after_step=shared_ancestor_step,
            )
        )

    w_xfer_p = np.linspace(2.25, 3.05, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_transfer_peer",
            probe_kind="cross_domain_transfer",
            domain=peer_spec["domain"],
            feature_names=peer_spec["feats"],
            x_arr=np.column_stack([np.zeros(20), w_xfer_p]),
            y_arr=a_shared * w_xfer_p + b_shared_p3 * (w_xfer_p ** 2),
            tolerance=0.150,
            active_after_step=shared_ancestor_step,
        )
    )

    if conf_specs:
        conf_spec = conf_specs[0]
        gx = np.linspace(0.55, 3.00, 20)
        gz = np.linspace(3.15, 0.55, 20)
        y_conf_int = np.array(
            [
                conf_spec["beta"]
                * _confounded_posterior_z(
                    float(xv), float(zv), conf_spec["alpha"], 0.006, 0.020,
                    True, conf_spec["feats"][0], conf_spec["feats"][0], conf_spec["feats"][1],
                    z_bounds=(0.50, 3.20),
                )
                for xv, zv in zip(gx, gz)
            ],
            dtype=float,
        )
        heldout_probes.append(
            _make_probe(
                probe_id=f"{world_id}_probe_int_conf",
                probe_kind="interventional_ood",
                domain=conf_spec["domain"],
                feature_names=conf_spec["feats"],
                x_arr=np.column_stack([gx, gz]),
                y_arr=y_conf_int,
                tolerance=0.110,
                is_interventional=True,
                intervened_var=conf_spec["feats"][0],
                active_after_step=conf_done_step,
            )
        )

    spec_by_domain = {sp["domain"]: sp for sp in domain_specs}

    def active_query_oracle(
        domain: str,
        feature_names: tuple[str, ...],
        query_x_rows: list[tuple[float, ...]],
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> list[float]:
        if domain not in spec_by_domain:
            raise ValueError(f"Unknown domain '{domain}' in scaling world oracle")
        sp = spec_by_domain[domain]
        kind = sp["kind"]
        out: list[float] = []
        for idx, row in enumerate(query_x_rows):
            fmap = {fname: float(row[ci]) for ci, fname in enumerate(feature_names)}
            if kind in {"coupled_shared_root", "isolated_target_poly"}:
                u_val = fmap[sp["active_feat"]]
                y_clean = sp["a"] * u_val + sp["b"] * (u_val ** 2)
            elif kind == "coupled_shared_peer":
                w_val = fmap[sp["active_feat"]]
                y_clean = sp["a"] * w_val + sp["b"] * (w_val ** 2)
            elif kind == "confounded":
                z_est = _confounded_posterior_z(
                    x_val=fmap[sp["feats"][0]],
                    z_obs_val=fmap[sp["feats"][1]],
                    alpha_xz=sp["alpha"],
                    sigma_x=0.006,
                    sigma_z_obs=0.020,
                    is_interventional=is_interventional,
                    intervened_var=intervened_var,
                    x_name=sp["feats"][0],
                    z_name=sp["feats"][1],
                    z_bounds=(0.50, 3.20),
                )
                y_clean = sp["beta"] * z_est
            else:
                y_clean = sp["c0"] + sp["c1"] * fmap[sp["feats"][0]] + sp["c2"] * fmap[sp["feats"][1]]
            n_val = _deterministic_box_muller_noise(seed, domain, idx, tuple(row), is_interventional, intervened_var, 0.012)
            out.append(round(float(y_clean + n_val), 8))
        return out

    episode = HiddenWorldEpisode(
        world_id=world_id,
        seed=seed,
        description=f"Blanket scaling world with {n_domains} domains and {obligations_per_domain} historical obligations/domain.",
        observations=observations,
        heldout_probes=heldout_probes,
        active_query_oracle=active_query_oracle,
        oracle_audit_metadata={
            "law_family": "multi_domain_blanket_scaling",
            "n_domains": n_domains,
            "obligations_per_domain": obligations_per_domain,
            "coupled_domains": [root_spec["domain"], peer_spec["domain"]],
            "shared_ancestor_challenge_step": shared_ancestor_step,
            "ground_truth_formulas": formulas_audit,
            "systematic_steps": systematic_steps,
            "noise_only_steps": noise_only_steps,
        },
    )
    assert_world_zero_leakage(episode)
    return episode


# ============================================================================
# 3b. Topological Mechanism & Negative-Control Diagnostic Suite (S1-S5)
# ============================================================================


def build_topological_s1_to_s5_suite(base_seed: int = 4026) -> list[HiddenWorldEpisode]:
    """Build the 5 topological mechanism & negative-control diagnostic worlds (`S1`–`S5`).

    Covers GPT-6.2 Section 5 + Section 7:
      - `S1_param_drift`: stationary-topology linear parameter calibration (`FixedGraph` competitive).
      - `S2_disjoint_regimes`: true discontinuous phase boundary (`GrowingTree` beats `FixedGraph`).
      - `S3_sparse_cross_domain_transfer`: `n_train=5` sparse 6-feature target domain isomorphic to
        a rich source conservation law (`WormholeDAG` lateral transfer beats `GrowingTree`).
      - `S4_upward_unification_and_retroactive`: delayed retroactive historical resolution (`t1` `D_2`
        initially `unresolved`, then `t2..t3` source unification + `t4` `Unify` resolves BOTH `D_3` AND
        retroactively resolves `D_2` while recovering `H_0` as limiting case) + `Reground` + `Collapse`
        (`FullHegel` beats `WormholeDAG` AND `EqualExprLocal`).
      - `S5_negative_control_false_commonality`: three domains with matched input/output scales obeying
        genuinely incompatible laws (convex quadratic vs concave saturation vs bilinear product) — verifies
        `FullHegel` refuses false shared-ancestor unification and preserves 100% accuracy.
    """
    episodes: list[HiddenWorldEpisode] = []

    # ------------------------------------------------------------------
    # S1: Pure Parameter Calibration / Drift on Fixed Linear Topology
    # ------------------------------------------------------------------
    rng_s1 = np.random.default_rng(base_seed + 11)
    s1_id = "S1_param_drift"
    s1_dom = "s1_linear_dom"
    s1_feats = ("u_0", "u_1")
    w0_s1, w1_s1, w2_s1 = 0.45, 1.85, -0.75

    s1_obs: list[WorldObservation] = []
    # Step 0: small initial box with moderate measurement noise -> noisy initial slope estimates
    x0_0 = rng_s1.uniform(0.10, 0.65, size=24)
    x1_0 = rng_s1.uniform(-0.45, 0.45, size=24)
    s1_obs.append(_make_observation(
        world_id=s1_id, step_index=0, domain=s1_dom, feature_names=s1_feats,
        x_arr=np.column_stack([x0_0, x1_0]),
        y_arr=w0_s1 + w1_s1 * x0_0 + w2_s1 * x1_0 + rng_s1.normal(0.0, 0.026, size=24),
        tolerance=0.075,
    ))
    # Step 1: pure noise in initial box
    x0_1 = rng_s1.uniform(0.10, 0.65, size=24)
    x1_1 = rng_s1.uniform(-0.45, 0.45, size=24)
    s1_obs.append(_make_observation(
        world_id=s1_id, step_index=1, domain=s1_dom, feature_names=s1_feats,
        x_arr=np.column_stack([x0_1, x1_1]),
        y_arr=w0_s1 + w1_s1 * x0_1 + w2_s1 * x1_1 + rng_s1.normal(0.0, 0.028, size=24),
        tolerance=0.075,
    ))
    # Step 2: wide positive quadrant -> refits fixed linear weights cleanly
    x0_2 = rng_s1.uniform(2.20, 4.20, size=28)
    x1_2 = rng_s1.uniform(1.50, 3.20, size=28)
    s1_obs.append(_make_observation(
        world_id=s1_id, step_index=2, domain=s1_dom, feature_names=s1_feats,
        x_arr=np.column_stack([x0_2, x1_2]),
        y_arr=w0_s1 + w1_s1 * x0_2 + w2_s1 * x1_2 + rng_s1.normal(0.0, 0.012, size=28),
        tolerance=0.055,
    ))
    # Step 3: negative-positive quadrant
    x0_3 = rng_s1.uniform(-3.60, -1.60, size=28)
    x1_3 = rng_s1.uniform(1.40, 3.40, size=28)
    s1_obs.append(_make_observation(
        world_id=s1_id, step_index=3, domain=s1_dom, feature_names=s1_feats,
        x_arr=np.column_stack([x0_3, x1_3]),
        y_arr=w0_s1 + w1_s1 * x0_3 + w2_s1 * x1_3 + rng_s1.normal(0.0, 0.012, size=28),
        tolerance=0.055,
    ))
    # Step 4: confirmatory full plane
    x0_4 = rng_s1.uniform(-3.00, 3.80, size=30)
    x1_4 = rng_s1.uniform(-3.00, 3.00, size=30)
    s1_obs.append(_make_observation(
        world_id=s1_id, step_index=4, domain=s1_dom, feature_names=s1_feats,
        x_arr=np.column_stack([x0_4, x1_4]),
        y_arr=w0_s1 + w1_s1 * x0_4 + w2_s1 * x1_4 + rng_s1.normal(0.0, 0.012, size=30),
        tolerance=0.055,
    ))

    s1_p0 = np.linspace(4.30, 5.80, 20)
    s1_p1 = np.linspace(-3.80, -2.00, 20)
    s1_probes = [
        _make_probe(
            probe_id=f"{s1_id}_probe_trans_ood", probe_kind="transition_ood",
            domain=s1_dom, feature_names=s1_feats,
            x_arr=np.column_stack([s1_p0, s1_p1]),
            y_arr=w0_s1 + w1_s1 * s1_p0 + w2_s1 * s1_p1,
            tolerance=0.065, active_after_step=3,
        ),
        _make_probe(
            probe_id=f"{s1_id}_probe_lim_origin", probe_kind="limiting_case",
            domain=s1_dom, feature_names=s1_feats,
            x_arr=np.column_stack([np.linspace(0.15, 0.55, 20), np.zeros(20)]),
            y_arr=w0_s1 + w1_s1 * np.linspace(0.15, 0.55, 20),
            tolerance=0.065, active_after_step=2,
        ),
    ]

    def _s1_oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        if domain != s1_dom:
            raise ValueError(f"Unknown domain {domain}")
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            yc = w0_s1 + w1_s1 * fm["u_0"] + w2_s1 * fm["u_1"]
            out.append(round(float(yc + _deterministic_box_muller_noise(base_seed + 11, domain, idx, tuple(r), is_int, ivar, 0.012)), 8))
        return out

    s1_ep = HiddenWorldEpisode(
        world_id=s1_id,
        seed=base_seed + 11,
        description="S1 pure parameter calibration drift on stationary linear topology (FixedGraph competitive).",
        observations=s1_obs,
        heldout_probes=s1_probes,
        active_query_oracle=_s1_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "diagnostic_code": "S1",
            "law_family": "stationary_linear_param_drift",
            "ground_truth_formulas": {s1_dom: "0.45 + 1.85 * u_0 - 0.75 * u_1"},
            "systematic_steps": [0, 2, 3, 4],
            "noise_only_steps": [1],
        },
    )
    assert_world_zero_leakage(s1_ep)
    episodes.append(s1_ep)

    # ------------------------------------------------------------------
    # S2: Truly Disjoint Piecewise Phase Regimes (GrowingTree > FixedGraph)
    # ------------------------------------------------------------------
    rng_s2 = np.random.default_rng(base_seed + 22)
    s2_id = "S2_disjoint_regimes"
    s2_dom = "s2_phase_dom"
    s2_feats = ("p_state", "q_drive")

    def _s2_true(p_arr: np.ndarray, q_arr: np.ndarray) -> np.ndarray:
        return np.where(p_arr < 0.0, 0.40 - 1.90 * q_arr, 2.50 + 2.10 * q_arr)

    s2_obs: list[WorldObservation] = []
    # Step 0: Solid phase (p_state < 0): y = 0.40 - 1.90 * q_drive
    p_0 = rng_s2.uniform(-2.80, -0.35, size=26)
    q_0 = rng_s2.uniform(0.20, 2.40, size=26)
    s2_obs.append(_make_observation(
        world_id=s2_id, step_index=0, domain=s2_dom, feature_names=s2_feats,
        x_arr=np.column_stack([p_0, q_0]),
        y_arr=_s2_true(p_0, q_0) + rng_s2.normal(0.0, 0.015, size=26),
        tolerance=0.075,
    ))
    # Step 1: Solid phase noise check
    p_1 = rng_s2.uniform(-2.80, -0.35, size=24)
    q_1 = rng_s2.uniform(0.20, 2.40, size=24)
    s2_obs.append(_make_observation(
        world_id=s2_id, step_index=1, domain=s2_dom, feature_names=s2_feats,
        x_arr=np.column_stack([p_1, q_1]),
        y_arr=_s2_true(p_1, q_1) + rng_s2.normal(0.0, 0.024, size=24),
        tolerance=0.075,
    ))
    # Step 2: Liquid phase (p_state > 0): discontinuous latent jump + slope sign flip!
    p_2 = rng_s2.uniform(0.35, 2.80, size=28)
    q_2 = rng_s2.uniform(0.20, 2.40, size=28)
    s2_obs.append(_make_observation(
        world_id=s2_id, step_index=2, domain=s2_dom, feature_names=s2_feats,
        x_arr=np.column_stack([p_2, q_2]),
        y_arr=_s2_true(p_2, q_2) + rng_s2.normal(0.0, 0.015, size=28),
        tolerance=0.085,
    ))
    # Step 3: Extended drive in solid phase
    p_3 = rng_s2.uniform(-2.50, -0.40, size=24)
    q_3 = rng_s2.uniform(2.50, 4.00, size=24)
    s2_obs.append(_make_observation(
        world_id=s2_id, step_index=3, domain=s2_dom, feature_names=s2_feats,
        x_arr=np.column_stack([p_3, q_3]),
        y_arr=_s2_true(p_3, q_3) + rng_s2.normal(0.0, 0.015, size=24),
        tolerance=0.085,
    ))
    # Step 4: Extended drive in liquid phase
    p_4 = rng_s2.uniform(0.40, 2.50, size=24)
    q_4 = rng_s2.uniform(2.50, 4.00, size=24)
    s2_obs.append(_make_observation(
        world_id=s2_id, step_index=4, domain=s2_dom, feature_names=s2_feats,
        x_arr=np.column_stack([p_4, q_4]),
        y_arr=_s2_true(p_4, q_4) + rng_s2.normal(0.0, 0.015, size=24),
        tolerance=0.085,
    ))

    q_ood = np.linspace(4.20, 5.60, 20)
    s2_probes = [
        _make_probe(
            probe_id=f"{s2_id}_probe_solid_ood", probe_kind="transition_ood",
            domain=s2_dom, feature_names=s2_feats,
            x_arr=np.column_stack([np.full(20, -1.50), q_ood]),
            y_arr=_s2_true(np.full(20, -1.50), q_ood),
            tolerance=0.110, active_after_step=4,
        ),
        _make_probe(
            probe_id=f"{s2_id}_probe_liquid_ood", probe_kind="transition_ood",
            domain=s2_dom, feature_names=s2_feats,
            x_arr=np.column_stack([np.full(20, 1.50), q_ood]),
            y_arr=_s2_true(np.full(20, 1.50), q_ood),
            tolerance=0.110, active_after_step=4,
        ),
        _make_probe(
            probe_id=f"{s2_id}_probe_lim_solid", probe_kind="limiting_case",
            domain=s2_dom, feature_names=s2_feats,
            x_arr=np.column_stack([np.full(20, -1.20), np.linspace(0.30, 2.00, 20)]),
            y_arr=_s2_true(np.full(20, -1.20), np.linspace(0.30, 2.00, 20)),
            tolerance=0.080, active_after_step=2,
        ),
    ]

    def _s2_oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        if domain != s2_dom:
            raise ValueError(f"Unknown domain {domain}")
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            yc = float(_s2_true(np.array([fm["p_state"]]), np.array([fm["q_drive"]]))[0])
            out.append(round(float(yc + _deterministic_box_muller_noise(base_seed + 22, domain, idx, tuple(r), is_int, ivar, 0.015)), 8))
        return out

    s2_ep = HiddenWorldEpisode(
        world_id=s2_id,
        seed=base_seed + 22,
        description="S2 discontinuous phase regimes with opposite slopes (GrowingTree conditional branching beats FixedGraph).",
        observations=s2_obs,
        heldout_probes=s2_probes,
        active_query_oracle=_s2_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "diagnostic_code": "S2",
            "law_family": "piecewise_disjoint_phase_regimes",
            "ground_truth_formulas": {s2_dom: "0.40 - 1.90*q_drive (if p_state < 0) else 2.50 + 2.10*q_drive"},
            "systematic_steps": [0, 2, 3, 4],
            "noise_only_steps": [1],
        },
    )
    assert_world_zero_leakage(s2_ep)
    episodes.append(s2_ep)

    # ------------------------------------------------------------------
    # S3: Underdetermined Sparse Cross-Domain Conservation Transfer (WormholeDAG & FullHegel > EqualExprLocal & GrowingTree)
    # ------------------------------------------------------------------
    rng_s3 = np.random.default_rng(base_seed + 33)
    s3_id = "S3_sparse_cross_domain_transfer"
    s3_src = "s3_source_dom"
    s3_tgt = "s3_target_dom"
    s3_src_feats = ("a_0", "a_1", "a_2", "a_3", "a_4")
    s3_tgt_feats = ("b_0", "b_1", "b_2", "b_3", "b_4")
    # Universal net-flux conservation law: y = 1.85 * a_0 - 1.85 * a_2 (source)
    # Target isomorphic law on permuted 5D ports (b_4, b_1): y = 1.85 * b_4 - 1.85 * b_1
    c_s3 = 1.85

    s3_obs: list[WorldObservation] = []
    for st_i in range(3):
        xa = rng_s3.uniform(-2.0, 2.0, size=(40, 5))
        ya = c_s3 * xa[:, 0] - c_s3 * xa[:, 2] + rng_s3.normal(0.0, 0.010 if st_i != 1 else 0.018, size=40)
        s3_obs.append(_make_observation(
            world_id=s3_id, step_index=st_i, domain=s3_src, feature_names=s3_src_feats,
            x_arr=xa, y_arr=ya, tolerance=0.065,
        ))

    # Step 3: Genuinely underdetermined sparse target batch (`n_train = 5` narrow-range points in 5D)!
    # Common-mode bulk flow `M` dominates individual ports `b_4` and `b_1`, while local nonlinear search
    # (`EqualExprLocal`) overfits 5 points via `b_0` / `b_2` and blows up OOD (`RMSE ~ 32.2`), whereas
    # donor transfer (`WormholeDAG` & `FullHegel`) transfers `1.85 * __r0 - 1.85 * __r1` (`RMSE ~ 0.000`)!
    bulk_m = np.array([2.50, -2.50, 2.50, -2.50, 0.00])
    flux_d = np.array([0.35, 0.35, -0.35, -0.35, 0.00])
    eps_b0 = np.array([0.22, -0.22, -0.22, 0.22, 0.00])
    orth_u = np.array([0.20, 0.20, 0.20, 0.20, -0.80])
    b4_tr = bulk_m + 0.5 * flux_d
    b1_tr = bulk_m - 0.5 * flux_d
    b0_tr = 0.80 * flux_d + eps_b0
    b2_tr = orth_u
    b3_tr = -0.5 * orth_u + 0.02 * bulk_m
    xb_tr = np.column_stack([b0_tr, b1_tr, b2_tr, b3_tr, b4_tr])
    yb_tr = c_s3 * (b4_tr - b1_tr) + np.array([0.003, -0.003, -0.003, 0.003, 0.000])
    s3_obs.append(_make_observation(
        world_id=s3_id, step_index=3, domain=s3_tgt, feature_names=s3_tgt_feats,
        x_arr=xb_tr, y_arr=yb_tr, tolerance=0.050,
    ))

    # Held-out probes on unseen wide-range 5D target test points (`n=30`) + source check
    xb_test = rng_s3.uniform(-2.00, 2.00, size=(30, 5))
    yb_test = c_s3 * xb_test[:, 4] - c_s3 * xb_test[:, 1]
    xa_lim = rng_s3.uniform(-1.50, 1.50, size=(20, 5))
    ya_lim = c_s3 * xa_lim[:, 0] - c_s3 * xa_lim[:, 2]
    s3_probes = [
        _make_probe(
            probe_id=f"{s3_id}_probe_transfer_target", probe_kind="cross_domain_transfer",
            domain=s3_tgt, feature_names=s3_tgt_feats,
            x_arr=xb_test, y_arr=yb_test, tolerance=0.085, active_after_step=3,
        ),
        _make_probe(
            probe_id=f"{s3_id}_probe_lim_source", probe_kind="limiting_case",
            domain=s3_src, feature_names=s3_src_feats,
            x_arr=xa_lim, y_arr=ya_lim, tolerance=0.065, active_after_step=2,
        ),
    ]

    def _s3_oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == s3_src:
                yc = c_s3 * fm["a_0"] - c_s3 * fm["a_2"]
            elif domain == s3_tgt:
                yc = c_s3 * fm["b_4"] - c_s3 * fm["b_1"]
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(base_seed + 33, domain, idx, tuple(r), is_int, ivar, 0.010)), 8))
        return out

    s3_ep = HiddenWorldEpisode(
        world_id=s3_id,
        seed=base_seed + 33,
        description="S3 underdetermined 5-point 5D cross-domain transfer (WormholeDAG & FullHegel beat EqualExprLocal & GrowingTree; verified via donor deletion/permutation).",
        observations=s3_obs,
        heldout_probes=s3_probes,
        active_query_oracle=_s3_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "diagnostic_code": "S3",
            "n_sparse_target_points": 5,
            "law_family": "sparse_cross_domain_conservation_transfer",
            "ground_truth_formulas": {
                s3_src: "1.85 * a_0 - 1.85 * a_2",
                s3_tgt: "1.85 * b_4 - 1.85 * b_1",
            },
            "systematic_steps": [0, 2, 3],
            "noise_only_steps": [1],
        },
    )
    assert_world_zero_leakage(s3_ep)
    episodes.append(s3_ep)

    # ------------------------------------------------------------------
    # S4: Upward Unification + Delayed Retroactive Resolution + 4th-Instance Ancestor Propagation + Reground
    # ------------------------------------------------------------------
    rng_s4 = np.random.default_rng(base_seed + 44)
    s4_id = "S4_upward_unification_and_retroactive"
    s4_i1 = "s4_inst_1"
    s4_i2 = "s4_inst_2"
    s4_i3 = "s4_inst_3"
    s4_i4 = "s4_inst_4"
    s4_caus = "s4_causal_dom"
    f_i1 = ("v_0", "v_1")
    f_i2 = ("q_0", "q_1")
    f_i3 = ("r_0", "r_1")
    f_i4 = ("w_0", "w_1")
    f_caus = ("x_p", "z_c")
    a_s4, b_p1_s4, b_true_s4 = 1.75, 0.78, 0.85
    al_s4, be_s4 = 0.90, 2.20

    s4_obs: list[WorldObservation] = []
    # Step 0 (t1): Instance 1 low-velocity Stokes linear limit (H_0 valid)
    v_t0 = rng_s4.uniform(0.05, 0.22, size=24)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=0, domain=s4_i1, feature_names=f_i1,
        x_arr=np.column_stack([v_t0, rng_s4.uniform(-0.4, 0.4, size=24)]),
        y_arr=a_s4 * v_t0 + b_p1_s4 * (v_t0 ** 2) + rng_s4.normal(0.0, 0.008, size=24),
        tolerance=0.055,
    ))
    # Step 1 (t2 - Anomaly D_2!): Early perturbed `do(q_0)` nonlinear batch in Instance 2 BEFORE quadratic law exists!
    q1_d2 = np.linspace(0.15, 1.65, 14)
    q0_d2 = rng_s4.uniform(-1.80, -1.20, size=14)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=1, domain=s4_i2, feature_names=f_i2,
        x_arr=np.column_stack([q0_d2, q1_d2]),
        y_arr=a_s4 * q1_d2 + b_p1_s4 * (q1_d2 ** 2) + rng_s4.normal(0.0, 0.006, size=14),
        tolerance=0.075, is_interventional=True, intervened_var="q_0",
    ))
    # Steps 2 & 3: Instance 1 moderate quadratic transition (`v_0 in [0.35, 1.55]`) -> FullHegel `Generalize`!
    v_t2 = np.linspace(0.85, 1.55, 28)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=2, domain=s4_i1, feature_names=f_i1,
        x_arr=np.column_stack([v_t2, rng_s4.uniform(-0.4, 0.4, size=28)]),
        y_arr=a_s4 * v_t2 + b_p1_s4 * (v_t2 ** 2) + rng_s4.normal(0.0, 0.008, size=28),
        tolerance=0.085,
    ))
    v_t3 = np.linspace(0.35, 1.35, 24)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=3, domain=s4_i1, feature_names=f_i1,
        x_arr=np.column_stack([v_t3, rng_s4.uniform(-0.4, 0.4, size=24)]),
        y_arr=a_s4 * v_t3 + b_p1_s4 * (v_t3 ** 2) + rng_s4.normal(0.0, 0.008, size=24),
        tolerance=0.085,
    ))
    # Step 4 (t3): Instance 2 observational batch -> `FullHegel` `Unify` promotes shared `domain="*"` principle
    # AND retroactively resolves Step 1's `do(q_0)` anomaly `D_2`!
    q1_d3 = np.linspace(0.15, 1.55, 14)
    q0_d3 = rng_s4.uniform(-0.30, 0.30, size=14)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=4, domain=s4_i2, feature_names=f_i2,
        x_arr=np.column_stack([q0_d3, q1_d3]),
        y_arr=a_s4 * q1_d3 + b_p1_s4 * (q1_d3 ** 2) + rng_s4.normal(0.0, 0.006, size=14),
        tolerance=0.075,
    ))
    # Step 5: 4th Dependent Instance (`s4_inst_4`) observes ONLY moderate `w_1 in [0.15, 1.55]` and is NEVER
    # touched again! `FullHegel` binds `s4_inst_4` to the shared `domain="*"` principle (`N02`).
    w1_s5 = np.linspace(0.15, 1.55, 14)
    w0_s5 = rng_s4.uniform(-0.30, 0.30, size=14)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=5, domain=s4_i4, feature_names=f_i4,
        x_arr=np.column_stack([w0_s5, w1_s5]),
        y_arr=a_s4 * w1_s5 + b_p1_s4 * (w1_s5 ** 2) + rng_s4.normal(0.0, 0.006, size=14),
        tolerance=0.075,
    ))
    # Step 6: 3rd Dependent Instance (`s4_inst_3`) binds to the shared `domain="*"` principle.
    r0_s6 = np.linspace(0.15, 1.55, 14)
    r1_s6 = rng_s4.uniform(-0.30, 0.30, size=14)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=6, domain=s4_i3, feature_names=f_i3,
        x_arr=np.column_stack([r0_s6, r1_s6]),
        y_arr=a_s4 * r0_s6 + b_p1_s4 * (r0_s6 ** 2) + rng_s4.normal(0.0, 0.006, size=14),
        tolerance=0.075,
    ))
    # Step 7: High-velocity counterexample arrives ONLY on Instance 3 (`r_0 in [3.40, 4.50]`, true `b = 0.85`)!
    # `FullHegel` executes `AncestorReweight` on the shared `domain="*"` principle, automatically dropping
    # Held-Out Instance 4's high-velocity RMSE from `~1.08` (FAIL) -> `~0.037` (PASS) with zero Instance 4 data!
    r0_s7 = np.linspace(3.40, 4.50, 24)
    r1_s7 = rng_s4.uniform(-0.30, 0.30, size=24)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=7, domain=s4_i3, feature_names=f_i3,
        x_arr=np.column_stack([r0_s7, r1_s7]),
        y_arr=a_s4 * r0_s7 + b_true_s4 * (r0_s7 ** 2) + rng_s4.normal(0.0, 0.010, size=24),
        tolerance=0.115,
    ))
    # Steps 8 & 9: Confounded observational -> Interventional `do(x_p)` in `s4_causal_dom` (`Reground`)
    zt_8 = rng_s4.uniform(0.50, 3.40, size=32)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=8, domain=s4_caus, feature_names=f_caus,
        x_arr=np.column_stack([al_s4 * zt_8 + rng_s4.normal(0.0, 0.006, size=32), zt_8 + rng_s4.normal(0.0, 0.020, size=32)]),
        y_arr=be_s4 * zt_8 + rng_s4.normal(0.0, 0.015, size=32),
        tolerance=0.095,
    ))
    zt_9 = rng_s4.uniform(0.50, 3.40, size=32)
    xp_9 = rng_s4.uniform(0.45, 3.20, size=32)
    s4_obs.append(_make_observation(
        world_id=s4_id, step_index=9, domain=s4_caus, feature_names=f_caus,
        x_arr=np.column_stack([xp_9, zt_9 + rng_s4.normal(0.0, 0.020, size=32)]),
        y_arr=be_s4 * zt_9 + rng_s4.normal(0.0, 0.015, size=32),
        tolerance=0.095, is_interventional=True, intervened_var="x_p",
    ))

    z20_s4 = np.zeros(20)
    zc_pr = np.linspace(0.55, 3.35, 20)
    xp_pr = np.linspace(3.35, 0.55, 20)
    y_caus_pr = np.array(
        [
            be_s4 * _confounded_posterior_z(float(xv), float(zv), al_s4, 0.006, 0.020, True, "x_p", "x_p", "z_c", z_bounds=(0.50, 3.40))
            for xv, zv in zip(xp_pr, zc_pr)
        ],
        dtype=float,
    )
    w_inst4_pr = np.linspace(3.50, 4.60, 20)
    s4_probes = [
        _make_probe(
            probe_id=f"{s4_id}_probe_inst4_shared_ancestor_ood", probe_kind="cross_domain_transfer",
            domain=s4_i4, feature_names=f_i4,
            x_arr=np.column_stack([z20_s4, w_inst4_pr]),
            y_arr=a_s4 * w_inst4_pr + b_true_s4 * (w_inst4_pr ** 2),
            tolerance=0.160, active_after_step=7,
        ),
        _make_probe(
            probe_id=f"{s4_id}_probe_trans_inst1", probe_kind="transition_ood",
            domain=s4_i1, feature_names=f_i1,
            x_arr=np.column_stack([np.linspace(2.00, 2.80, 20), z20_s4]),
            y_arr=a_s4 * np.linspace(2.00, 2.80, 20) + b_true_s4 * (np.linspace(2.00, 2.80, 20) ** 2),
            tolerance=0.160, active_after_step=7,
        ),
        _make_probe(
            probe_id=f"{s4_id}_probe_transfer_inst2_retro", probe_kind="cross_domain_transfer",
            domain=s4_i2, feature_names=f_i2,
            x_arr=np.column_stack([z20_s4, np.linspace(2.60, 3.60, 20)]),
            y_arr=a_s4 * np.linspace(2.60, 3.60, 20) + b_true_s4 * (np.linspace(2.60, 3.60, 20) ** 2),
            tolerance=0.180, active_after_step=7,
        ),
        _make_probe(
            probe_id=f"{s4_id}_probe_int_causal", probe_kind="interventional_ood",
            domain=s4_caus, feature_names=f_caus,
            x_arr=np.column_stack([xp_pr, zc_pr]),
            y_arr=y_caus_pr,
            tolerance=0.110, is_interventional=True, intervened_var="x_p", active_after_step=9,
        ),
        _make_probe(
            probe_id=f"{s4_id}_probe_lim_stokes", probe_kind="limiting_case",
            domain=s4_i1, feature_names=f_i1,
            x_arr=np.column_stack([np.linspace(0.04, 0.20, 20), z20_s4]),
            y_arr=a_s4 * np.linspace(0.04, 0.20, 20) + b_p1_s4 * (np.linspace(0.04, 0.20, 20) ** 2),
            tolerance=0.055, active_after_step=3,
        ),
        _make_probe(
            probe_id=f"{s4_id}_probe_lim_obs_causal", probe_kind="limiting_case",
            domain=s4_caus, feature_names=f_caus,
            x_arr=np.column_stack([al_s4 * np.linspace(0.60, 3.20, 20), np.linspace(0.60, 3.20, 20)]),
            y_arr=be_s4 * np.linspace(0.60, 3.20, 20),
            tolerance=0.100, active_after_step=9,
        ),
    ]

    def _s4_oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == s4_i1:
                yc = a_s4 * fm["v_0"] + b_true_s4 * (fm["v_0"] ** 2)
            elif domain == s4_i2:
                yc = a_s4 * fm["q_1"] + b_true_s4 * (fm["q_1"] ** 2)
            elif domain == s4_i3:
                yc = a_s4 * fm["r_0"] + b_true_s4 * (fm["r_0"] ** 2)
            elif domain == s4_i4:
                yc = a_s4 * fm["w_1"] + b_true_s4 * (fm["w_1"] ** 2)
            elif domain == s4_caus:
                ze = _confounded_posterior_z(
                    fm["x_p"], fm["z_c"], al_s4, 0.006, 0.020, is_int, ivar, "x_p", "z_c",
                    z_bounds=(0.50, 3.40),
                )
                yc = be_s4 * ze
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(base_seed + 44, domain, idx, tuple(r), is_int, ivar, 0.012)), 8))
        return out

    s4_ep = HiddenWorldEpisode(
        world_id=s4_id,
        seed=base_seed + 44,
        description="S4 upward unification + delayed retroactive recovery + 4th-instance shared-ancestor propagation from Instance 3 counterexample + causal Reground.",
        observations=s4_obs,
        heldout_probes=s4_probes,
        active_query_oracle=_s4_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "diagnostic_code": "S4",
            "law_family": "upward_unification_retroactive_4inst_and_reground",
            "delayed_anomaly_evidence_id": f"{s4_id}_obs_01",
            "fourth_dependent_instance_domain": s4_i4,
            "fourth_dependent_instance_probe_id": f"{s4_id}_probe_inst4_shared_ancestor_ood",
            "instance_3_counterexample_step": 7,
            "ground_truth_formulas": {
                s4_i1: "1.75 * v_0 + 0.85 * v_0**2",
                s4_i2: "1.75 * q_1 + 0.85 * q_1**2",
                s4_i3: "1.75 * r_0 + 0.85 * r_0**2",
                s4_i4: "1.75 * w_1 + 0.85 * w_1**2",
                s4_caus: "2.20 * z_c_true",
            },
            "systematic_steps": list(range(len(s4_obs))),
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(s4_ep)
    episodes.append(s4_ep)

    # ------------------------------------------------------------------
    # S5: Negative Control — False Commonality Across Incompatible Laws
    # ------------------------------------------------------------------
    rng_s5 = np.random.default_rng(base_seed + 55)
    s5_id = "S5_negative_control_false_commonality"
    s5_d1 = "s5_convex_dom"
    s5_d2 = "s5_concave_dom"
    s5_d3 = "s5_bilinear_dom"
    f_d1 = ("x_0", "x_1")
    f_d2 = ("z_0", "z_1")
    f_d3 = ("p_0", "p_1")
    rate_s5 = 1.45  # non-1.0 saturation rate

    s5_obs: list[WorldObservation] = []
    # Domain 1: convex quadratic y = 1.50 * x_0 + 0.85 * x_0**2 (steps 0, 1, 2)
    for x_lo, x_hi, tol_k in ((0.05, 0.24, 0.055), (2.50, 4.10, 0.175), (0.80, 1.95, 0.085)):
        xv = rng_s5.uniform(x_lo, x_hi, size=26)
        s5_obs.append(_make_observation(
            world_id=s5_id, step_index=len(s5_obs), domain=s5_d1, feature_names=f_d1,
            x_arr=np.column_stack([xv, rng_s5.uniform(-0.4, 0.4, size=26)]),
            y_arr=1.50 * xv + 0.85 * (xv ** 2) + rng_s5.normal(0.0, 0.016, size=26),
            tolerance=tol_k,
        ))
    # Domain 2: concave saturation y = 5.60 * (1.45 * z_0) / (1.0 + 1.45 * z_0) on matched positive input domain (steps 3, 4, 5)
    for th_lo, th_hi, tol_k in ((0.03, 0.14, 0.055), (5.50, 11.50, 0.085), (0.55, 2.30, 0.075)):
        zv = rng_s5.uniform(th_lo, th_hi, size=26) / rate_s5
        s5_obs.append(_make_observation(
            world_id=s5_id, step_index=len(s5_obs), domain=s5_d2, feature_names=f_d2,
            x_arr=np.column_stack([zv, rng_s5.uniform(-0.4, 0.4, size=26)]),
            y_arr=5.60 * (rate_s5 * zv) / (1.0 + rate_s5 * zv) + rng_s5.normal(0.0, 0.015, size=26),
            tolerance=tol_k,
        ))
    # Domain 3: pure bilinear interaction y = 0.25 + 1.55 * (p_0 * p_1) (steps 6, 7, 8)
    for (p0_lo, p0_hi), (p1_lo, p1_hi), tol_k in (
        ((0.30, 0.90), (0.99, 1.01), 0.070),
        ((1.90, 2.10), (2.00, 3.30), 0.150),
        ((0.40, 3.10), (0.40, 3.10), 0.100),
    ):
        p0 = rng_s5.uniform(p0_lo, p0_hi, size=28)
        p1 = rng_s5.uniform(p1_lo, p1_hi, size=28)
        s5_obs.append(_make_observation(
            world_id=s5_id, step_index=len(s5_obs), domain=s5_d3, feature_names=f_d3,
            x_arr=np.column_stack([p0, p1]),
            y_arr=0.25 + 1.55 * (p0 * p1) + rng_s5.normal(0.0, 0.018, size=28),
            tolerance=tol_k,
        ))

    z20_s5 = np.zeros(20)
    z_ood_s5 = np.linspace(2.50, 5.00, 20) / rate_s5
    s5_probes = [
        _make_probe(
            probe_id=f"{s5_id}_probe_trans_d1", probe_kind="transition_ood",
            domain=s5_d1, feature_names=f_d1,
            x_arr=np.column_stack([np.linspace(2.00, 2.45, 20), z20_s5]),
            y_arr=1.50 * np.linspace(2.00, 2.45, 20) + 0.85 * (np.linspace(2.00, 2.45, 20) ** 2),
            tolerance=0.160, active_after_step=2,
        ),
        _make_probe(
            probe_id=f"{s5_id}_probe_trans_d2", probe_kind="transition_ood",
            domain=s5_d2, feature_names=f_d2,
            x_arr=np.column_stack([z_ood_s5, z20_s5]),
            y_arr=5.60 * (rate_s5 * z_ood_s5) / (1.0 + rate_s5 * z_ood_s5),
            tolerance=0.105, active_after_step=5,
        ),
        _make_probe(
            probe_id=f"{s5_id}_probe_trans_d3", probe_kind="transition_ood",
            domain=s5_d3, feature_names=f_d3,
            x_arr=np.column_stack([np.linspace(2.20, 3.60, 20), np.linspace(2.10, 3.40, 20)]),
            y_arr=0.25 + 1.55 * (np.linspace(2.20, 3.60, 20) * np.linspace(2.10, 3.40, 20)),
            tolerance=0.160, active_after_step=8,
        ),
        _make_probe(
            probe_id=f"{s5_id}_probe_lim_d1", probe_kind="limiting_case",
            domain=s5_d1, feature_names=f_d1,
            x_arr=np.column_stack([np.linspace(0.05, 0.20, 20), z20_s5]),
            y_arr=1.50 * np.linspace(0.05, 0.20, 20) + 0.85 * (np.linspace(0.05, 0.20, 20) ** 2),
            tolerance=0.055, active_after_step=2,
        ),
    ]

    def _s5_oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for idx, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == s5_d1:
                yc = 1.50 * fm["x_0"] + 0.85 * (fm["x_0"] ** 2)
            elif domain == s5_d2:
                u = max(fm["z_0"], 0.0)
                yc = 5.60 * (rate_s5 * u) / (1.0 + rate_s5 * u)
            elif domain == s5_d3:
                yc = 0.25 + 1.55 * (fm["p_0"] * fm["p_1"])
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(float(yc + _deterministic_box_muller_noise(base_seed + 55, domain, idx, tuple(r), is_int, ivar, 0.015)), 8))
        return out

    s5_ep = HiddenWorldEpisode(
        world_id=s5_id,
        seed=base_seed + 55,
        description="S5 negative control with 3 incompatible physical laws on similar scales (must NOT falsely unify).",
        observations=s5_obs,
        heldout_probes=s5_probes,
        active_query_oracle=_s5_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "diagnostic_code": "S5",
            "is_negative_control": True,
            "law_family": "negative_control_incompatible_domains",
            "ground_truth_formulas": {
                s5_d1: "1.50 * x_0 + 0.85 * x_0**2",
                s5_d2: "8.12 * z_0 / (1.0 + 1.45 * z_0)",
                s5_d3: "0.25 + 1.55 * (p_0 * p_1)",
            },
            "systematic_steps": list(range(len(s5_obs))),
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(s5_ep)
    episodes.append(s5_ep)

    return episodes


# ============================================================================
# 4. Offline Evaluator (Section 10 + RetroactiveResolution & Strict Cert Binding)
# ============================================================================


def _predict_with_theory_and_path(
    theory: Any,
    domain: str,
    feature_names: tuple[str, ...],
    x_rows: tuple[tuple[float, ...], ...],
    is_interventional: bool,
    intervened_var: str | None,
    *,
    require_in_scope: bool = False,
) -> tuple[np.ndarray, list[str], bool]:
    """Invoke `theory.predict_rows_detailed` (strict fail-closed) or duck-typed `predict_rows`."""
    if hasattr(theory, "predict_rows_detailed"):
        pred_res = theory.predict_rows_detailed(
            domain,
            feature_names,
            list(x_rows),
            is_interventional=is_interventional,
            intervened_var=intervened_var,
            allow_extrapolation=(not require_in_scope),
        )
        vals = np.asarray(pred_res.values, dtype=float)
        path = [str(nid) for nid in (pred_res.explanation_path or [])]
        if require_in_scope:
            valid_ok = bool(pred_res.is_valid_in_scope)
        else:
            valid_ok = bool(
                len(vals) == len(x_rows)
                and all(pred_res.valid_mask)
                and pred_res.execution_status in {VALID_IN_SCOPE, EXTRAPOLATED_UNVERIFIED}
                and bool(path)
            )
        return vals, path, valid_ok

    if hasattr(theory, "predict_rows"):
        raw = theory.predict_rows(
            domain,
            feature_names,
            list(x_rows),
            is_interventional=is_interventional,
            intervened_var=intervened_var,
        )
        if isinstance(raw, tuple):
            y_pred = np.asarray(raw[0], dtype=float)
            path = [str(nid) for nid in (raw[1] if len(raw) >= 2 and isinstance(raw[1], (list, tuple)) else [])]
            return y_pred, path, bool(np.all(np.isfinite(y_pred)))
        y_arr = np.asarray(raw, dtype=float)
        return y_arr, [], bool(np.all(np.isfinite(y_arr)))

    if hasattr(theory, "predict_observation"):
        synthetic_obs = WorldObservation(
            evidence_id="offline_eval_probe",
            step_index=0,
            domain=domain,
            feature_names=feature_names,
            x_rows=x_rows,
            y_values=tuple(0.0 for _ in x_rows),
            tolerance=1.0,
            is_interventional=is_interventional,
            intervened_var=intervened_var,
            observable_context={},
        )
        raw = theory.predict_observation(synthetic_obs)
        if isinstance(raw, tuple):
            y_pred = np.asarray(raw[0], dtype=float)
            path = [str(nid) for nid in (raw[1] if len(raw) >= 2 and isinstance(raw[1], (list, tuple)) else [])]
            return y_pred, path, bool(np.all(np.isfinite(y_pred)))
        y_arr = np.asarray(raw, dtype=float)
        return y_arr, [], bool(np.all(np.isfinite(y_arr)))

    raise TypeError(f"Theory object {type(theory)!r} exposes neither predict_rows_detailed nor predict_rows")


def _safe_rmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        return float("inf")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def _is_cert_live_and_valid(theory: Any, cert: Any, nodes_map: dict[str, Any]) -> bool:
    """Enforce live version, semantic digest, and guard digest validity (`P0-03C` anti-stale check)."""
    if not getattr(cert, "approved", False):
        return False
    if "REDUCES_TO_UNDER_SCOPE" not in (getattr(cert, "relation_types", []) or []):
        return False
    if hasattr(theory, "node_semantic_digest"):
        return bool(is_certificate_currently_valid(theory, cert))
    # Duck-typed mock fallback: still enforce active status + version + guard digest match!
    cand_id = str(getattr(cert, "candidate_node_id", ""))
    cand_node = nodes_map.get(cand_id)
    if cand_node is None or getattr(cand_node, "epistemic_status", "") != "active":
        return False
    cert_ver = int(getattr(cert, "candidate_node_version", 0) or 0)
    if cert_ver > 0 and cert_ver != int(getattr(cand_node, "version", 1)):
        return False
    cert_gdig = str(getattr(cert, "candidate_guard_digest", "") or "")
    if cert_gdig and hasattr(cand_node, "guard_digest") and cert_gdig != cand_node.guard_digest():
        return False
    return True


def _probe_has_bound_reduction_certificate(
    theory: Any,
    probe: EvaluationProbe,
    explanation_path: list[str],
    nodes_map: dict[str, Any],
    certs_list: list[Any],
) -> bool:
    """Verify per-probe that a currently-valid `REDUCES_TO_UNDER_SCOPE` certificate binds the active predictor to `probe.domain`."""
    live_certs = [c for c in certs_list if _is_cert_live_and_valid(theory, c, nodes_map)]
    if not live_certs:
        return False

    predictor_ids: set[str] = set(explanation_path)
    if not predictor_ids:
        for nid, nd in nodes_map.items():
            if getattr(nd, "epistemic_status", "") == "active":
                nd_dom = getattr(nd, "domain", "")
                dmaps = (getattr(nd, "metadata", {}) or {}).get("domain_role_maps") or {}
                if nd_dom == probe.domain or (nd_dom in {"*", "global", "abstract"} and probe.domain in dmaps):
                    predictor_ids.add(str(nid))

    for cert in live_certs:
        cand_id = str(getattr(cert, "candidate_node_id", ""))
        if cand_id not in predictor_ids:
            continue
        parent_ids = [str(pid) for pid in (getattr(cert, "parent_node_ids", []) or [])]
        witnesses = getattr(cert, "parent_reduction_witnesses", {}) or {}
        for pid in parent_ids:
            if witnesses and pid not in witnesses:
                continue
            p_node = nodes_map.get(pid)
            if p_node is None:
                continue
            p_dom = getattr(p_node, "domain", "")
            p_status = getattr(p_node, "epistemic_status", "")
            if p_status not in {"limiting_case", "collapsed", "regrounded"}:
                continue
            if p_dom == probe.domain:
                return True
            # Also check transitive retired domain children when `cand_id` is a `domain="*"` promotion
            if p_dom in {"*", "global", "abstract"}:
                dmaps = (getattr(p_node, "metadata", {}) or {}).get("domain_role_maps") or {}
                if probe.domain in dmaps:
                    return True
    return False


def build_s3_donor_control_episodes(base_seed: int = 4026) -> dict[str, HiddenWorldEpisode]:
    """Build causal donor-attribution controls for `S3_sparse_cross_domain_transfer` (`#19` Item 3).

    Returns:
      - `donor_deleted`: identical sparse 5-point target observation & target probe with ALL donor
        observations removed (proving `WormholeDAG` & `FullHegel` drop from `1.000 -> 0.000` without donor).
      - `donor_corrupted`: donor observations replaced by an incompatible non-isomorphic cubic/saturation
        law on identical feature names (proving `Unify` abstains cleanly with zero false transfer).
    """
    s3_base = [w for w in build_topological_s1_to_s5_suite(base_seed=base_seed) if w.world_id.startswith("S3_")][0]
    tgt_obs = s3_base.observations[-1]
    tgt_probes = [p for p in s3_base.heldout_probes if p.domain == tgt_obs.domain]

    del_obs = [
        WorldObservation(
            evidence_id="S3_donor_deleted_obs_00",
            step_index=0,
            domain=tgt_obs.domain,
            feature_names=tgt_obs.feature_names,
            x_rows=tgt_obs.x_rows,
            y_values=tgt_obs.y_values,
            tolerance=tgt_obs.tolerance,
        )
    ]
    del_probes = [
        EvaluationProbe(
            probe_id=f"{p.probe_id}_donor_deleted",
            probe_kind=p.probe_kind,
            domain=p.domain,
            feature_names=p.feature_names,
            x_rows=p.x_rows,
            y_values=p.y_values,
            tolerance=p.tolerance,
            active_after_step=0,
        )
        for p in tgt_probes
    ]
    ep_deleted = HiddenWorldEpisode(
        world_id="S3_control_donor_deleted",
        seed=s3_base.seed + 1000,
        description="S3 donor-deletion control (target-only 5-point batch without donor domain).",
        observations=del_obs,
        heldout_probes=del_probes,
        active_query_oracle=s3_base.active_query_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "control_kind": "donor_deleted",
            "systematic_steps": [0],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep_deleted)

    rng_c = np.random.default_rng(base_seed + 1033)
    corrupt_obs: list[WorldObservation] = []
    src_obs_template = s3_base.observations[0]
    for st_i in range(3):
        xa = np.abs(rng_c.uniform(0.15, 3.20, size=(40, 5)))
        # Incompatible rational saturation law `4.8 * (1.7*a_0) / (1 + 1.7*a_0)` instead of `1.85*a_0 - 1.85*a_2`
        ya = 4.80 * (1.70 * xa[:, 0]) / (1.0 + 1.70 * xa[:, 0]) + rng_c.normal(0.0, 0.012, size=40)
        corrupt_obs.append(
            _make_observation(
                world_id="S3_control_donor_corrupted",
                step_index=st_i,
                domain=src_obs_template.domain,
                feature_names=src_obs_template.feature_names,
                x_arr=xa,
                y_arr=ya,
                tolerance=0.075,
            )
        )
    corrupt_obs.append(
        WorldObservation(
            evidence_id="S3_control_donor_corrupted_obs_03",
            step_index=3,
            domain=tgt_obs.domain,
            feature_names=tgt_obs.feature_names,
            x_rows=tgt_obs.x_rows,
            y_values=tgt_obs.y_values,
            tolerance=tgt_obs.tolerance,
        )
    )
    corrupt_probes = [
        EvaluationProbe(
            probe_id=f"{p.probe_id}_donor_corrupted",
            probe_kind=p.probe_kind,
            domain=p.domain,
            feature_names=p.feature_names,
            x_rows=p.x_rows,
            y_values=p.y_values,
            tolerance=p.tolerance,
            active_after_step=3,
        )
        for p in tgt_probes
    ]
    ep_corrupted = HiddenWorldEpisode(
        world_id="S3_control_donor_corrupted",
        seed=s3_base.seed + 2000,
        description="S3 incompatible-donor control (donor replaced by non-isomorphic saturation physics).",
        observations=corrupt_obs,
        heldout_probes=corrupt_probes,
        active_query_oracle=s3_base.active_query_oracle,
        oracle_audit_metadata={
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "control_kind": "donor_corrupted",
            "systematic_steps": [0, 1, 2, 3],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep_corrupted)
    return {"donor_deleted": ep_deleted, "donor_corrupted": ep_corrupted}


def evaluate_theory_on_world(
    theory: Any,
    world: HiddenWorldEpisode,
    step_reports: list[M11StepReport],
    *,
    step_theories: dict[int, Any] | None = None,
    require_activation_snapshots: bool = False,
) -> dict[str, Any]:
    """Compute ALL 6 GPT-6.2 Section 10 metrics + RetroactiveResolution & UnificationYield strictly offline."""
    obligations_map: dict[str, Any] = getattr(theory, "obligations", {}) or {}
    nodes_map: dict[str, Any] = getattr(theory, "nodes", {}) or {}
    certs_list: list[Any] = list(getattr(theory, "certificates", []) or [])
    receipt_store = getattr(theory, "verification_receipts", None)
    receipt_counts: dict[str, int] = receipt_store.counts() if receipt_store is not None and hasattr(receipt_store, "counts") else {}
    report_by_eid = {r.evidence_id: r for r in step_reports}

    evidence_regime = str(world.oracle_audit_metadata.get("evidence_regime", REGIME_I_CONTROLLED_DEV))

    max_step_observed = (
        max((int(r.step_index) for r in step_reports), default=-1)
        if step_reports
        else (len(world.observations) - 1)
    )
    evaluated_observations = [obs for obs in world.observations if obs.step_index <= max_step_observed]

    # 1. Historical Explanation Retention (strict fail-closed in-scope check + immutable tolerances)
    validated_total = 0
    validated_retained = 0
    all_explained = 0
    per_obligation_audit: list[dict[str, Any]] = []

    for obs in evaluated_observations:
        y_true = np.asarray(obs.y_values, dtype=float)
        y_pred, _, valid_in_scope = _predict_with_theory_and_path(
            theory=theory,
            domain=obs.domain,
            feature_names=obs.feature_names,
            x_rows=obs.x_rows,
            is_interventional=obs.is_interventional,
            intervened_var=obs.intervened_var,
            require_in_scope=True,
        )
        final_live_rmse = _safe_rmse(y_pred, y_true) if valid_in_scope else float("inf")
        within_tol_now = bool(valid_in_scope and math.isfinite(final_live_rmse) and final_live_rmse <= obs.tolerance)
        if within_tol_now:
            all_explained += 1

        ob_entry = obligations_map.get(obs.evidence_id)
        rep = report_by_eid.get(obs.evidence_id)
        was_validated = False
        if ob_entry is not None and bool(getattr(ob_entry, "ever_validated", False)):
            was_validated = True
        elif rep is not None and rep.contradiction_resolved and math.isfinite(rep.final_rmse) and rep.final_rmse <= obs.tolerance:
            was_validated = True
        elif ob_entry is not None and getattr(ob_entry, "epistemic_status", "") in {
            "explained",
            "reinterpreted",
        }:
            was_validated = True

        if was_validated:
            validated_total += 1
            if within_tol_now:
                validated_retained += 1

        per_obligation_audit.append(
            {
                "evidence_id": obs.evidence_id,
                "domain": obs.domain,
                "tolerance": obs.tolerance,
                "was_validated": was_validated,
                "valid_in_scope": valid_in_scope,
                "final_live_rmse": round(final_live_rmse, 6) if math.isfinite(final_live_rmse) else None,
                "retained_within_tolerance": within_tol_now,
            }
        )

    retention_rate = float(validated_retained / validated_total) if validated_total > 0 else 0.0
    all_historical_rate = float(all_explained / len(evaluated_observations)) if evaluated_observations else 0.0
    retained_eid_set = {rec["evidence_id"] for rec in per_obligation_audit if rec["retained_within_tolerance"]}

    # 2. Contradiction Resolution + Delayed Retroactive Historical Resolution (`Q_2`)
    encountered_contradictions = [
        r for r in step_reports
        if (not math.isfinite(r.initial_rmse)) or (r.initial_rmse > world.observations[r.step_index].tolerance)
    ]
    resolved_contradictions = [
        r for r in encountered_contradictions
        if r.contradiction_resolved and math.isfinite(r.final_rmse) and r.final_rmse <= world.observations[r.step_index].tolerance
    ]
    online_contradiction_rate = (
        float(len(resolved_contradictions) / len(encountered_contradictions))
        if encountered_contradictions
        else 1.0
    )

    # Track obligations that were initially unresolved at their arrival step `t` (`Omega_unresolved`)
    initially_unresolved_eids: set[str] = set()
    reported_retro_eids: set[str] = set()
    for r in step_reports:
        obs_r = world.observations[r.step_index]
        if (not r.contradiction_resolved) or (not math.isfinite(r.final_rmse)) or (r.final_rmse > obs_r.tolerance):
            initially_unresolved_eids.add(r.evidence_id)
        for retro_eid in (getattr(r, "retroactively_resolved_ids", None) or []):
            reported_retro_eids.add(str(retro_eid))

    retroactively_explained_eids = sorted(
        (initially_unresolved_eids | reported_retro_eids) & retained_eid_set & initially_unresolved_eids
    )
    has_retro_opportunity = len(initially_unresolved_eids) > 0
    retroactive_resolution_rate = (
        float(len(retroactively_explained_eids) / len(initially_unresolved_eids))
        if has_retro_opportunity
        else 0.0
    )
    structural_revision_steps = sum(
        1 for r in step_reports if r.chosen_action not in {"NoChange", "Reuse"}
    )
    unification_yield = float(len(retroactively_explained_eids) / max(structural_revision_steps, 1))

    audit_by_step = {obs.step_index: rec for obs, rec in zip(evaluated_observations, per_obligation_audit)}
    sys_indices = [
        idx
        for idx in world.oracle_audit_metadata.get("systematic_steps", range(len(evaluated_observations)))
        if idx <= max_step_observed
    ]
    sys_resolved = sum(1 for idx in sys_indices if audit_by_step.get(idx, {}).get("retained_within_tolerance", False))
    systematic_resolution_rate = float(sys_resolved / len(sys_indices)) if sys_indices else 1.0

    noise_indices = [idx for idx in world.oracle_audit_metadata.get("noise_only_steps", []) if idx <= max_step_observed]
    rep_by_step = {r.step_index: r for r in step_reports}
    noise_stable = sum(
        1 for idx in noise_indices
        if idx in rep_by_step and rep_by_step[idx].chosen_action in {"NoChange", "Reuse", "LocalRefit"}
    )
    noise_stability_rate = float(noise_stable / len(noise_indices)) if noise_indices else 1.0

    # End-to-end resolution uses `systematic_resolution_rate` when retroactive recovery resolves earlier anomalies,
    # otherwise bounded by online + systematic consistency.
    contradiction_resolution_rate = (
        systematic_resolution_rate
        if len(retroactively_explained_eids) > 0
        else min(online_contradiction_rate, systematic_resolution_rate)
    )

    # 3 & 4. Held-out Evaluation Probes (strictly honoring `active_after_step <= max_step_observed`
    # and `N05` fail-closed handling when `active_after_step` snapshots are missing!)
    novel_kinds = ("transition_ood", "interventional_ood", "cross_domain_transfer")
    probe_records: list[dict[str, Any]] = []
    skipped_inactive_probe_ids: list[str] = []
    missing_activation_snapshot_probes: list[str] = []
    check_activation = bool(require_activation_snapshots or step_theories is not None)
    by_kind_buckets: dict[str, list[dict[str, Any]]] = {
        "transition_ood": [],
        "interventional_ood": [],
        "cross_domain_transfer": [],
        "limiting_case": [],
    }
    activation_novel_records: list[dict[str, Any]] = []

    for probe in world.heldout_probes:
        if int(probe.active_after_step) > max_step_observed:
            skipped_inactive_probe_ids.append(probe.probe_id)
            continue

        y_true = np.asarray(probe.y_values, dtype=float)
        y_pred, exp_path, pred_valid = _predict_with_theory_and_path(
            theory=theory,
            domain=probe.domain,
            feature_names=probe.feature_names,
            x_rows=probe.x_rows,
            is_interventional=probe.is_interventional,
            intervened_var=probe.intervened_var,
            require_in_scope=False,
        )
        rmse = _safe_rmse(y_pred, y_true) if pred_valid else float("inf")
        passed = bool(pred_valid and math.isfinite(rmse) and rmse <= probe.tolerance)
        rmse_capped = round(min(rmse, 50.0), 6) if math.isfinite(rmse) else 50.0

        bound_cert = False
        if probe.probe_kind == "limiting_case":
            bound_cert = _probe_has_bound_reduction_certificate(
                theory=theory,
                probe=probe,
                explanation_path=exp_path,
                nodes_map=nodes_map,
                certs_list=certs_list,
            )

        act_rmse_capped: float | None = None
        act_passed: bool | None = None
        act_status = "not_requested"
        if check_activation:
            act_step = int(probe.active_after_step)
            if step_theories is not None and act_step in step_theories and step_theories[act_step] is not None:
                th_at_act = step_theories[act_step]
                y_act, _, act_valid = _predict_with_theory_and_path(
                    theory=th_at_act,
                    domain=probe.domain,
                    feature_names=probe.feature_names,
                    x_rows=probe.x_rows,
                    is_interventional=probe.is_interventional,
                    intervened_var=probe.intervened_var,
                    require_in_scope=False,
                )
                r_act = _safe_rmse(y_act, y_true) if act_valid else float("inf")
                act_passed = bool(act_valid and math.isfinite(r_act) and r_act <= probe.tolerance)
                act_rmse_capped = round(min(r_act, 50.0), 6) if math.isfinite(r_act) else 50.0
                act_status = "valid_snapshot"
            else:
                # N05 Fail-Closed: NEVER silently skip or backfill missing activation snapshot with final-step!
                missing_activation_snapshot_probes.append(probe.probe_id)
                act_passed = False
                act_rmse_capped = 50.0
                act_status = "missing_snapshot_invalid"

        rec = {
            "probe_id": probe.probe_id,
            "probe_kind": probe.probe_kind,
            "domain": probe.domain,
            "active_after_step": int(probe.active_after_step),
            "evaluated_state": "end_of_episode",
            "tolerance": probe.tolerance,
            "prediction_valid": pred_valid,
            "rmse": round(rmse, 6) if math.isfinite(rmse) else None,
            "rmse_capped_50": rmse_capped,
            "rmse_capped": rmse_capped,
            "passed": passed,
            "has_bound_reduction_certificate": bound_cert if probe.probe_kind == "limiting_case" else None,
            "activation_snapshot_status": act_status,
            "at_active_after_step_rmse_capped_50": act_rmse_capped,
            "at_active_after_step_passed": act_passed,
        }
        probe_records.append(rec)
        by_kind_buckets.setdefault(probe.probe_kind, []).append(rec)
        if probe.probe_kind in novel_kinds and check_activation:
            activation_novel_records.append(
                {"passed": bool(act_passed), "rmse_capped": float(act_rmse_capped if act_rmse_capped is not None else 50.0)}
            )

    def _summarize_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            return {
                "n_probes": 0,
                "n_passed": 0,
                "pass_rate": 0.0,
                "mean_rmse": 0.0,
                "mean_rmse_capped_50": 0.0,
                "median_rmse_capped_50": 0.0,
                "median_rmse": 0.0,
            }
        n_p = len(records)
        n_ok = sum(1 for r in records if r["passed"])
        rmses = [float(r["rmse_capped"]) for r in records]
        mean_c = round(float(np.mean(rmses)), 6)
        med_c = round(float(np.median(rmses)), 6)
        return {
            "n_probes": n_p,
            "n_passed": n_ok,
            "pass_rate": round(float(n_ok / n_p), 6),
            "mean_rmse": mean_c,
            "mean_rmse_capped_50": mean_c,
            "median_rmse": med_c,
            "median_rmse_capped_50": med_c,
        }

    novel_records = [r for k in novel_kinds for r in by_kind_buckets.get(k, [])]
    novel_summary = _summarize_bucket(novel_records)
    novel_summary["evaluation_stage"] = "end_of_episode"
    novel_summary["rmse_cap"] = 50.0
    novel_summary["by_kind"] = {k: _summarize_bucket(by_kind_buckets.get(k, [])) for k in novel_kinds}
    if check_activation:
        act_summary = _summarize_bucket(activation_novel_records)
        act_summary["complete"] = len(missing_activation_snapshot_probes) == 0
        act_summary["missing_snapshot_probes"] = list(missing_activation_snapshot_probes)
        novel_summary["at_active_after_step"] = act_summary

    lim_records = by_kind_buckets.get("limiting_case", [])
    limiting_summary = _summarize_bucket(lim_records)
    limiting_nodes = [
        n for n in nodes_map.values() if getattr(n, "epistemic_status", "") in {"limiting_case", "regrounded"}
    ]
    live_reduction_certs = [c for c in certs_list if _is_cert_live_and_valid(theory, c, nodes_map)]
    cert_cov = (
        float(sum(1 for r in lim_records if r["has_bound_reduction_certificate"]) / len(lim_records))
        if lim_records
        else 0.0
    )
    limiting_summary["limiting_case_nodes_count"] = len(limiting_nodes)
    limiting_summary["approved_reduction_certificates"] = len(live_reduction_certs)
    limiting_summary["certificate_coverage"] = round(cert_cov, 6)

    # 5. Structural Complexity & Theory Compression (heuristic symbolic MDL bits)
    active_nodes = [n for n in nodes_map.values() if getattr(n, "epistemic_status", "active") == "active"]
    global_shared_nodes = [
        n for n in active_nodes if getattr(n, "domain", "") in {"*", "global", "abstract"}
    ]
    final_active_nodes = len(active_nodes)
    heuristic_mdl_bits = float(sum(float(n.mdl_bits()) for n in nodes_map.values()))
    compression_ratio = float(all_explained / max(heuristic_mdl_bits, 1.0))

    theory_compression = {
        "final_active_nodes": final_active_nodes,
        "active_global_shared_nodes": len(global_shared_nodes),
        "total_nodes_including_retired": len(nodes_map),
        "heuristic_mdl_bits": round(heuristic_mdl_bits, 6),
        "final_total_mdl_bits": round(heuristic_mdl_bits, 6),
        "complexity_metric_definition": "heuristic_symbolic_mdl_bits (AST + params + guards + edges)",
        "explained_obligations": all_explained,
        "total_obligations": len(evaluated_observations),
        "compression_ratio": round(compression_ratio, 6),
    }

    # 6. Revision Cost (committed blanket telemetry + real VerificationReceiptStore event counts)
    total_reverified = int(sum(int(r.blanket_reverified_count) for r in step_reports))
    total_cert_reuses = int(sum(int(r.blanket_reused_cert_count) for r in step_reports))
    total_checks_full = total_reverified + total_cert_reuses
    blanket_speedup = float(total_checks_full / max(total_reverified, 1)) if total_checks_full > 0 else 1.0
    savings_fraction = float(total_cert_reuses / max(total_checks_full, 1)) if total_checks_full > 0 else 0.0
    wall_ms = float(sum(float(r.elapsed_ms) for r in step_reports))
    total_active_queries = int(sum(int(r.active_queries_issued) for r in step_reports))

    revision_cost = {
        "total_reverified_obligations": total_reverified,
        "total_certificate_reuses": total_cert_reuses,
        "total_historical_checks_if_full": total_checks_full,
        "blanket_speedup_ratio": round(blanket_speedup, 6),
        "verification_savings_fraction": round(savings_fraction, 6),
        "total_active_queries": total_active_queries,
        "verification_receipt_counts": receipt_counts,
        "total_verification_receipt_events": int(sum(receipt_counts.values())),
        "wall_clock_ms": round(wall_ms, 4),
    }

    action_counts: dict[str, int] = {}
    for r in step_reports:
        action_counts[r.chosen_action] = action_counts.get(r.chosen_action, 0) + 1

    evaluation_complete = len(missing_activation_snapshot_probes) == 0
    evaluation_status = (
        "complete" if evaluation_complete else "incomplete_missing_activation_snapshot"
    )

    return {
        "world_id": world.world_id,
        "evidence_regime": evidence_regime,
        "evaluation_complete": evaluation_complete,
        "evaluation_status": evaluation_status,
        "missing_activation_snapshot_probes": missing_activation_snapshot_probes,
        "n_steps": len(evaluated_observations),
        "total_world_steps": len(world.observations),
        "skipped_inactive_probes": skipped_inactive_probe_ids,
        "historical_explanation_retention": round(retention_rate, 6),
        "all_historical_obligations_explained_rate": round(all_historical_rate, 6),
        "historical_retention_detail": {
            "validated_obligations": validated_total,
            "retained_obligations": validated_retained,
            "all_explained_obligations": all_explained,
            "total_obligations": len(evaluated_observations),
            "per_obligation": per_obligation_audit,
        },
        "contradiction_resolution_rate": round(contradiction_resolution_rate, 6),
        "contradiction_resolution_detail": {
            "online_contradiction_resolution_rate": round(online_contradiction_rate, 6),
            "systematic_step_resolution_rate": round(systematic_resolution_rate, 6),
            "noise_step_stability_rate": round(noise_stability_rate, 6),
            "encountered_contradictions": len(encountered_contradictions),
            "resolved_contradictions": len(resolved_contradictions),
        },
        "retroactive_resolution_rate": round(retroactive_resolution_rate, 6),
        "unification_yield": round(unification_yield, 6),
        "retroactive_resolution_detail": {
            "has_retroactive_opportunity": has_retro_opportunity,
            "initially_unresolved_count": len(initially_unresolved_eids),
            "initially_unresolved_ids": sorted(initially_unresolved_eids),
            "retroactively_resolved_count": len(retroactively_explained_eids),
            "retroactively_resolved_ids": retroactively_explained_eids,
            "structural_revision_steps": structural_revision_steps,
            "unification_yield": round(unification_yield, 6),
        },
        "novel_prediction_accuracy": novel_summary,
        "novel_prediction_pass_rate": novel_summary["pass_rate"],
        "novel_prediction_mean_rmse": novel_summary["mean_rmse_capped_50"],
        "novel_prediction_mean_rmse_capped_50": novel_summary["mean_rmse_capped_50"],
        "limiting_case_recovery": limiting_summary,
        "limiting_case_pass_rate": limiting_summary["pass_rate"],
        "theory_compression": theory_compression,
        "heuristic_mdl_bits": theory_compression["heuristic_mdl_bits"],
        "revision_cost": revision_cost,
        "action_counts": action_counts,
        "probe_results": probe_records,
    }
