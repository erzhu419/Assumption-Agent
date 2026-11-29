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
     FORBIDDEN_OBSERVATION_KEYS,
    ActiveQueryOracleFn,
    EvaluationProbe,
    M11StepReport,
    WorldObservation,
)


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
) -> float:
    """Exact causal do-calculus evaluation for confounded `Z -> X, Z -> Y` with noisy sensor `Z_obs`.

    - Under `do(X = x_val)`: the edge `Z -> X` is severed, so `X` carries zero information about `Z`;
      the causal prediction uses `Z_obs` directly (`E[Z | do(X), Z_obs] = Z_obs`).
    - Under `do(Z = z_val)`: `Z` is directly set to `z_obs_val`.
    - Under observational sampling (`is_interventional=False`): both `X = alpha_xz * Z + eps_x` and
      `Z_obs = Z + eps_z` inform `Z` via precision-weighted Bayesian posterior.
    """
    if is_interventional and intervened_var == x_name:
        return float(z_obs_val)
    if is_interventional and intervened_var == z_name:
        return float(z_obs_val)
    prec_x = (alpha_xz * alpha_xz) / max(sigma_x * sigma_x, 1e-12)
    prec_z = 1.0 / max(sigma_z_obs * sigma_z_obs, 1e-12)
    return float((prec_x * (x_val / alpha_xz) + prec_z * z_obs_val) / (prec_x + prec_z))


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

    # 2. interventional_ood probes (unseen orthogonal & anti-correlated do(x) regimes)
    grid_x = np.tile(np.linspace(0.40, 3.60, 6), 6)
    grid_z = np.repeat(np.linspace(0.40, 3.60, 6), 6)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_interventional_orthogonal",
            probe_kind="interventional_ood",
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([grid_x, grid_z]),
            y_arr=beta_zy * grid_z,
            tolerance=0.110,
            is_interventional=True,
            intervened_var="x",
            active_after_step=6,
        )
    )

    z_anti = np.linspace(0.50, 3.50, 24)
    x_anti = 3.60 - 0.85 * z_anti  # anti-correlated with z!
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_interventional_anticorr",
            probe_kind="interventional_ood",
            domain="domain_2",
            feature_names=("x", "z"),
            x_arr=np.column_stack([x_anti, z_anti]),
            y_arr=beta_zy * z_anti,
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

    # Held-out interventional & observational limiting probes for Domain B
    gx = np.tile(np.linspace(0.45, 3.55, 6), 6)
    gz = np.repeat(np.linspace(0.45, 3.55, 6), 6)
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
            y_arr=beta_b * gz,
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
        gx = np.linspace(0.5, 3.0, 20)
        gz = np.linspace(3.0, 0.5, 20)
        heldout_probes.append(
            _make_probe(
                probe_id=f"{world_id}_probe_int_conf",
                probe_kind="interventional_ood",
                domain=conf_spec["domain"],
                feature_names=conf_spec["feats"],
                x_arr=np.column_stack([gx, gz]),
                y_arr=conf_spec["beta"] * gz,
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
# 4. Offline 6-Metric Evaluator (Section 10)
# ============================================================================


def _predict_with_theory_and_path(
    theory: Any,
    domain: str,
    feature_names: tuple[str, ...],
    x_rows: tuple[tuple[float, ...], ...],
    is_interventional: bool,
    intervened_var: str | None,
) -> tuple[np.ndarray, list[str]]:
    """Invoke `theory.predict_rows` or `theory.predict_observation` cleanly via duck-typing."""
    if hasattr(theory, "predict_rows"):
        raw = theory.predict_rows(
            domain,
            feature_names,
            list(x_rows),
            is_interventional=is_interventional,
            intervened_var=intervened_var,
        )
        if isinstance(raw, tuple):
            y_pred = raw[0]
            path = list(raw[1]) if len(raw) >= 2 and isinstance(raw[1], (list, tuple)) else []
            return np.asarray(y_pred, dtype=float), [str(nid) for nid in path]
        return np.asarray(raw, dtype=float), []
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
            y_pred = raw[0]
            path = list(raw[1]) if len(raw) >= 2 and isinstance(raw[1], (list, tuple)) else []
            return np.asarray(y_pred, dtype=float), [str(nid) for nid in path]
        return np.asarray(raw, dtype=float), []
    raise TypeError(f"Theory object {type(theory)!r} exposes neither predict_rows nor predict_observation")


def _safe_rmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        return float("inf")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def _probe_has_bound_reduction_certificate(
    probe: EvaluationProbe,
    explanation_path: list[str],
    nodes_map: dict[str, Any],
    certs_list: list[Any],
) -> bool:
    """Verify per-probe that an approved `REDUCES_TO_UNDER_SCOPE` certificate binds the active predictor to `probe.domain`."""
    approved_certs = [
        c
        for c in certs_list
        if getattr(c, "approved", False) and "REDUCES_TO_UNDER_SCOPE" in (getattr(c, "relation_types", []) or [])
    ]
    if not approved_certs:
        return False

    # Collect active predictor node IDs plus any retired domain children whose `limiting_case_of` points to them
    predictor_ids: set[str] = set(explanation_path)
    if not predictor_ids:
        for nid, nd in nodes_map.items():
            if getattr(nd, "epistemic_status", "") == "active":
                nd_dom = getattr(nd, "domain", "")
                dmaps = (getattr(nd, "metadata", {}) or {}).get("domain_role_maps") or {}
                if nd_dom == probe.domain or (nd_dom in {"*", "global", "abstract"} and probe.domain in dmaps):
                    predictor_ids.add(str(nid))

    # Expand upstream/downstream through `limiting_case_of` so superseded generalized nodes promoted to `domain="*"` stay bound
    expanded_ids = set(predictor_ids)
    changed = True
    while changed:
        changed = False
        for nid, nd in nodes_map.items():
            lim_target = getattr(nd, "limiting_case_of", None)
            if lim_target in expanded_ids and str(nid) not in expanded_ids:
                expanded_ids.add(str(nid))
                changed = True

    for cert in approved_certs:
        cand_id = str(getattr(cert, "candidate_node_id", ""))
        if cand_id not in expanded_ids:
            continue
        parent_ids = [str(pid) for pid in (getattr(cert, "parent_node_ids", []) or [])]
        for pid in parent_ids:
            p_node = nodes_map.get(pid)
            if p_node is None:
                continue
            p_dom = getattr(p_node, "domain", "")
            p_status = getattr(p_node, "epistemic_status", "")
            if p_dom == probe.domain and p_status in {"limiting_case", "collapsed", "regrounded"}:
                return True
    return False


def evaluate_theory_on_world(
    theory: Any,
    world: HiddenWorldEpisode,
    step_reports: list[M11StepReport],
    *,
    step_theories: dict[int, Any] | None = None,
) -> dict[str, Any]:
    """Compute ALL 6 GPT-6.2 Section 10 metrics strictly offline.

    Probe activation & scoring contract:
      - Only `WorldObservation`s up to `n_observed_steps = len(step_reports)` (or all if `step_reports` empty)
        and `EvaluationProbe`s with `probe.active_after_step < n_observed_steps` are evaluated!
      - End-of-run `novel_prediction_accuracy` evaluates active probes against `theory` (the final state at
        `n_observed_steps - 1`), while `novel_prediction_at_activation` evaluates each probe against
        `step_theories[probe.active_after_step]` whenever per-step snapshots are supplied.
      - Mean OOD RMSE values are explicitly capped at `50.0` (`mean_rmse_capped_50`) to prevent single
        divergent polynomial extrapolations from dominating arithmetic means.
      - `limiting_case_recovery.certificate_coverage` is computed strictly per limiting probe via
        domain-and-predictor-bound `REDUCES_TO_UNDER_SCOPE` certificate verification.
    """
    obligations_map: dict[str, Any] = getattr(theory, "obligations", {}) or {}
    nodes_map: dict[str, Any] = getattr(theory, "nodes", {}) or {}
    certs_list: list[Any] = list(getattr(theory, "certificates", []) or [])
    report_by_eid = {r.evidence_id: r for r in step_reports}

    max_step_observed = (
        max((int(r.step_index) for r in step_reports), default=-1)
        if step_reports
        else (len(world.observations) - 1)
    )
    evaluated_observations = [obs for obs in world.observations if obs.step_index <= max_step_observed]

    # 1. Historical Explanation Retention (re-evaluated live against immutable tolerances)
    validated_total = 0
    validated_retained = 0
    all_explained = 0
    per_obligation_audit: list[dict[str, Any]] = []

    for obs in evaluated_observations:
        y_true = np.asarray(obs.y_values, dtype=float)
        y_pred, _ = _predict_with_theory_and_path(
            theory=theory,
            domain=obs.domain,
            feature_names=obs.feature_names,
            x_rows=obs.x_rows,
            is_interventional=obs.is_interventional,
            intervened_var=obs.intervened_var,
        )
        final_live_rmse = _safe_rmse(y_pred, y_true)
        within_tol_now = bool(math.isfinite(final_live_rmse) and final_live_rmse <= obs.tolerance)
        if within_tol_now:
            all_explained += 1

        ob_entry = obligations_map.get(obs.evidence_id)
        rep = report_by_eid.get(obs.evidence_id)
        was_validated = False
        if rep is not None and math.isfinite(rep.final_rmse) and rep.final_rmse <= obs.tolerance:
            was_validated = True
        elif ob_entry is not None and getattr(ob_entry, "epistemic_status", "") in {
            "explained",
            "noisy_accepted",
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
                "final_live_rmse": round(final_live_rmse, 6) if math.isfinite(final_live_rmse) else None,
                "retained_within_tolerance": within_tol_now,
            }
        )

    retention_rate = float(validated_retained / validated_total) if validated_total > 0 else 0.0
    all_historical_rate = float(all_explained / len(evaluated_observations)) if evaluated_observations else 0.0

    # 2. Contradiction Resolution Rate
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

    contradiction_resolution_rate = min(online_contradiction_rate, systematic_resolution_rate)

    # 3 & 4. Held-out Evaluation Probes (strictly honoring `active_after_step <= max_step_observed`!)
    novel_kinds = ("transition_ood", "interventional_ood", "cross_domain_transfer")
    probe_records: list[dict[str, Any]] = []
    skipped_inactive_probe_ids: list[str] = []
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
        y_pred, exp_path = _predict_with_theory_and_path(
            theory=theory,
            domain=probe.domain,
            feature_names=probe.feature_names,
            x_rows=probe.x_rows,
            is_interventional=probe.is_interventional,
            intervened_var=probe.intervened_var,
        )
        rmse = _safe_rmse(y_pred, y_true)
        passed = bool(math.isfinite(rmse) and rmse <= probe.tolerance)
        rmse_capped = round(min(rmse, 50.0), 6) if math.isfinite(rmse) else 50.0

        bound_cert = False
        if probe.probe_kind == "limiting_case":
            bound_cert = _probe_has_bound_reduction_certificate(
                probe=probe,
                explanation_path=exp_path,
                nodes_map=nodes_map,
                certs_list=certs_list,
            )

        act_rmse_capped: float | None = None
        act_passed: bool | None = None
        if step_theories is not None and int(probe.active_after_step) in step_theories:
            th_at_act = step_theories[int(probe.active_after_step)]
            y_act, _ = _predict_with_theory_and_path(
                theory=th_at_act,
                domain=probe.domain,
                feature_names=probe.feature_names,
                x_rows=probe.x_rows,
                is_interventional=probe.is_interventional,
                intervened_var=probe.intervened_var,
            )
            r_act = _safe_rmse(y_act, y_true)
            act_passed = bool(math.isfinite(r_act) and r_act <= probe.tolerance)
            act_rmse_capped = round(min(r_act, 50.0), 6) if math.isfinite(r_act) else 50.0

        rec = {
            "probe_id": probe.probe_id,
            "probe_kind": probe.probe_kind,
            "domain": probe.domain,
            "active_after_step": int(probe.active_after_step),
            "evaluated_state": "end_of_episode",
            "tolerance": probe.tolerance,
            "rmse": round(rmse, 6) if math.isfinite(rmse) else None,
            "rmse_capped_50": rmse_capped,
            "rmse_capped": rmse_capped,
            "passed": passed,
            "has_bound_reduction_certificate": bound_cert if probe.probe_kind == "limiting_case" else None,
            "at_active_after_step_rmse_capped_50": act_rmse_capped,
            "at_active_after_step_passed": act_passed,
        }
        probe_records.append(rec)
        by_kind_buckets.setdefault(probe.probe_kind, []).append(rec)
        if probe.probe_kind in novel_kinds and act_passed is not None and act_rmse_capped is not None:
            activation_novel_records.append(
                {"passed": act_passed, "rmse_capped": act_rmse_capped}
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
    if activation_novel_records:
        novel_summary["at_active_after_step"] = _summarize_bucket(activation_novel_records)

    lim_records = by_kind_buckets.get("limiting_case", [])
    limiting_summary = _summarize_bucket(lim_records)
    limiting_nodes = [
        n for n in nodes_map.values() if getattr(n, "epistemic_status", "") in {"limiting_case", "regrounded"}
    ]
    approved_reduction_certs = [
        c for c in certs_list
        if getattr(c, "approved", False) and "REDUCES_TO_UNDER_SCOPE" in (getattr(c, "relation_types", []) or [])
    ]
    cert_cov = (
        float(sum(1 for r in lim_records if r["has_bound_reduction_certificate"]) / len(lim_records))
        if lim_records
        else 0.0
    )
    limiting_summary["limiting_case_nodes_count"] = len(limiting_nodes)
    limiting_summary["approved_reduction_certificates"] = len(approved_reduction_certs)
    limiting_summary["certificate_coverage"] = round(cert_cov, 6)

    # 5. Structural Complexity & Theory Compression (heuristic symbolic MDL bits)
    active_nodes = [n for n in nodes_map.values() if getattr(n, "epistemic_status", "active") == "active"]
    final_active_nodes = len(active_nodes)
    heuristic_mdl_bits = float(sum(float(n.mdl_bits()) for n in nodes_map.values()))
    compression_ratio = float(all_explained / max(heuristic_mdl_bits, 1.0))

    theory_compression = {
        "final_active_nodes": final_active_nodes,
        "total_nodes_including_retired": len(nodes_map),
        "heuristic_mdl_bits": round(heuristic_mdl_bits, 6),
        "final_total_mdl_bits": round(heuristic_mdl_bits, 6),
        "complexity_metric_definition": "heuristic_symbolic_mdl_bits (node_overhead + token_ops + guard_clauses)",
        "explained_obligations": all_explained,
        "total_obligations": len(evaluated_observations),
        "compression_ratio": round(compression_ratio, 6),
    }

    # 6. Revision Cost (committed step blanket telemetry)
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
        "wall_clock_ms": round(wall_ms, 4),
    }

    action_counts: dict[str, int] = {}
    for r in step_reports:
        action_counts[r.chosen_action] = action_counts.get(r.chosen_action, 0) + 1

    return {
        "world_id": world.world_id,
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
