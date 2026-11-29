"""Zero-leakage hidden scientific world benchmarks and offline evaluation for Hegel Machine M11.

Strict Anti-Leakage & Decoupling Invariants:
  1. This module imports ONLY `.m11_contracts`, Python stdlib, and `numpy`. It NEVER imports
     `m11_theory_state`, `m11_revision_blanket`, or `m11_dialectical_engine` at module scope.
  2. Every `WorldObservation` emitted to an online theory engine contains ONLY observable features,
     noisy empirical targets, neutral domain/evidence IDs, causal intervention metadata (`is_interventional`,
     `intervened_var`), noise scale hint, and pre-specified immutable `tolerance` (`observable_context={}`).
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


def _make_observation(
    *,
    world_id: str,
    step_index: int,
    domain: str,
    feature_names: tuple[str, ...],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    tolerance: float,
    noise_std_hint: float,
    is_interventional: bool = False,
    intervened_var: str | None = None,
) -> WorldObservation:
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
        noise_std_hint=round(float(noise_std_hint), 8),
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

    # Step 8: Cross-domain isomorphic domain_3 with permuted features ("s_aux", "q") and sparse low/mid data
    q_s8 = np.linspace(0.10, 1.30, 12) + rng.normal(0.0, 0.015, size=12)
    q_s8 = np.clip(q_s8, 0.06, 1.35)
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
            tolerance=0.082,
            noise_std_hint=0.008,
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

    # 4. cross_domain_transfer probe (unseen broad/high q regime in domain_3)
    q_trans = np.linspace(1.45, 2.85, 24)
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
        # C1: sparse twin domain
        wc = np.linspace(0.10, 1.25, 12) + rng.normal(0.0, 0.010, size=12)
        wc = np.clip(wc, 0.06, 1.30)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([rng.uniform(-0.5, 0.5, size=12), wc]),
            "y": c1_twin * wc + c2_twin * (wc ** 2) + rng.normal(0.0, 0.008, size=12),
            "tol": 0.085, "noise": 0.008, "is_noise_step": False,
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
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_gap2", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug2, z20]), y_arr=a_coef * ug2 + b_coef * (ug2 ** 2), tolerance=0.170,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_extrap", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug3, z20]), y_arr=a_coef * ug3 + b_coef * (ug3 ** 2), tolerance=0.290,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_low", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(0.04, 0.20, 20), z20]),
                y_arr=a_coef * np.linspace(0.04, 0.20, 20) + b_coef * (np.linspace(0.04, 0.20, 20) ** 2),
                tolerance=0.055,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_high", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(2.90, 4.20, 20), z20]),
                y_arr=a_coef * np.linspace(2.90, 4.20, 20) + b_coef * (np.linspace(2.90, 4.20, 20) ** 2),
                tolerance=0.185,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([z20, np.linspace(1.45, 2.75, 20)]),
                y_arr=c1_twin * np.linspace(1.45, 2.75, 20) + c2_twin * (np.linspace(1.45, 2.75, 20) ** 2),
                tolerance=0.190,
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
            # C1: sparse twin domain (mild u1, u2 variation around 1.0 so additive passes locally, ratio generalizes)
            wc0 = rng.uniform(0.6, 1.8, size=12)
            wc1 = rng.uniform(0.82, 1.22, size=12)
            wc2 = rng.uniform(0.85, 1.20, size=12)
            # feats_c order: (u2_c, u0_c, u1_c) because feats_c = (pool_c[1], pool_c[2], pool_c[0]) and u0_c=feats_c[1], u1_c=feats_c[2], u2_c=feats_c[0]
            twin_batch = {
                "domain": dom_c, "features": feats_c,
                "x": np.column_stack([wc2, wc0, wc1]),
                "y": d0 + d1 * (wc0 * wc1 / wc2) + rng.normal(0.0, 0.010, size=12),
                "tol": 0.130, "noise": 0.010, "is_noise_step": False,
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
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_lim_unit", probe_kind="limiting_case",
                    domain=dom_a, feature_names=feats_a,
                    x_arr=np.column_stack([np.linspace(0.4, 2.3, 20), np.ones(20), np.ones(20)]),
                    y_arr=c0 + c1 * np.linspace(0.4, 2.3, 20), tolerance=0.075,
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                    domain=dom_c, feature_names=feats_c,
                    x_arr=np.column_stack([np.linspace(0.65, 1.25, 20), np.linspace(1.8, 3.2, 20), np.linspace(1.8, 3.0, 20)]),
                    y_arr=d0 + d1 * (np.linspace(1.8, 3.2, 20) * np.linspace(1.8, 3.0, 20) / np.linspace(0.65, 1.25, 20)),
                    tolerance=0.220,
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
            wc0 = rng.uniform(0.6, 1.6, size=12)
            wc1 = rng.uniform(0.82, 1.20, size=12)
            twin_batch = {
                "domain": dom_c, "features": feats_c,
                "x": np.column_stack([wc1, wc0]),
                "y": d0 + d1 * (wc0 * wc1) + rng.normal(0.0, 0.010, size=12),
                "tol": 0.120, "noise": 0.010, "is_noise_step": False,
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
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_lim_u1_one", probe_kind="limiting_case",
                    domain=dom_a, feature_names=feats_a,
                    x_arr=np.column_stack([np.linspace(0.3, 2.3, 20), np.ones(20)]),
                    y_arr=c0 + c1 * np.linspace(0.3, 2.3, 20), tolerance=0.070,
                ),
                _make_probe(
                    probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                    domain=dom_c, feature_names=feats_c,
                    x_arr=np.column_stack([np.linspace(2.0, 3.3, 20), np.linspace(1.9, 3.2, 20)]),
                    y_arr=d0 + d1 * (np.linspace(1.9, 3.2, 20) * np.linspace(2.0, 3.3, 20)),
                    tolerance=0.200,
                ),
            ])

    elif family == "rational_saturation":
        # Michaelis-Menten saturation law: y = a * u / (1.0 + u)
        feats_a = (pool_a[0], pool_a[1])
        feats_c = (pool_c[1], pool_c[0])
        u_a = feats_a[0]
        u_c = feats_c[1]
        a_sat = round(float(rng.uniform(4.20, 6.20)), 4)
        b_sat_twin = round(float(rng.uniform(3.60, 5.40)), 4)

        def eval_dom_a(fmap: dict[str, float]) -> float:
            u = max(fmap[u_a], 0.0)
            return a_sat * u / (1.0 + u)

        def eval_dom_c(fmap: dict[str, float]) -> float:
            w = max(fmap[u_c], 0.0)
            return b_sat_twin * w / (1.0 + w)

        formulas_audit[dom_a] = f"{a_sat} * {u_a} / (1.0 + {u_a})"
        formulas_audit[dom_c] = f"{b_sat_twin} * {u_c} / (1.0 + {u_c})"

        # A1: low u in [0.02, 0.14] (first-order linear limit)
        u1 = rng.uniform(0.02, 0.14, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u1, rng.uniform(-0.5, 0.5, size=24)]),
            "y": a_sat * u1 / (1.0 + u1) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.055, "noise": 0.010, "is_noise_step": False,
        })
        # A2: noise step
        u2 = rng.uniform(0.02, 0.14, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u2, rng.uniform(-0.5, 0.5, size=24)]),
            "y": a_sat * u2 / (1.0 + u2) + rng.normal(0.0, 0.020, size=24),
            "tol": 0.055, "noise": 0.020, "is_noise_step": True,
        })
        # A3: mild bend u in [0.16, 0.34] -> LocalRefit slope calibration
        u3 = rng.uniform(0.16, 0.34, size=24)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u3, rng.uniform(-0.5, 0.5, size=24)]),
            "y": a_sat * u3 / (1.0 + u3) + rng.normal(0.0, 0.010, size=24),
            "tol": 0.048, "noise": 0.010, "is_noise_step": False,
        })
        # A4: high u saturation plateau u in [5.5, 12.0]
        u4 = rng.uniform(5.50, 12.00, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u4, rng.uniform(-0.5, 0.5, size=28)]),
            "y": a_sat * u4 / (1.0 + u4) + rng.normal(0.0, 0.018, size=28),
            "tol": 0.085, "noise": 0.018, "is_noise_step": False,
        })
        # A5: intermediate knee u in [0.55, 2.40] -> forces rational saturation Generalize
        u5 = rng.uniform(0.55, 2.40, size=28)
        staged_batches.append({
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u5, rng.uniform(-0.5, 0.5, size=28)]),
            "y": a_sat * u5 / (1.0 + u5) + rng.normal(0.0, 0.015, size=28),
            "tol": 0.075, "noise": 0.015, "is_noise_step": False,
        })
        # C1: sparse twin domain in [0.05, 0.65] (locally linear passes, Unify transfers saturation)
        wc = np.linspace(0.05, 0.65, 12)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([rng.uniform(-0.5, 0.5, size=12), wc]),
            "y": b_sat_twin * wc / (1.0 + wc) + rng.normal(0.0, 0.008, size=12),
            "tol": 0.078, "noise": 0.008, "is_noise_step": False,
        }
        # A6: confirmatory full range
        u6 = np.geomspace(0.04, 11.0, 30)
        collapse_batch = {
            "domain": dom_a, "features": feats_a,
            "x": np.column_stack([u6, rng.uniform(-0.5, 0.5, size=30)]),
            "y": a_sat * u6 / (1.0 + u6) + rng.normal(0.0, 0.015, size=30),
            "tol": 0.085, "noise": 0.015, "is_noise_step": False,
        }
        z20 = np.zeros(20)
        ug1 = np.linspace(0.36, 0.53, 20)
        ug2 = np.linspace(2.55, 5.20, 20)
        ug3 = np.linspace(12.5, 18.0, 20)
        heldout_probes.extend([
            _make_probe(
                probe_id=f"{world_id}_probe_trans_knee1", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug1, z20]), y_arr=a_sat * ug1 / (1.0 + ug1), tolerance=0.095,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_knee2", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug2, z20]), y_arr=a_sat * ug2 / (1.0 + ug2), tolerance=0.105,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_trans_asymptote", probe_kind="transition_ood",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([ug3, z20]), y_arr=a_sat * ug3 / (1.0 + ug3), tolerance=0.120,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_henry", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(0.02, 0.12, 20), z20]),
                y_arr=a_sat * np.linspace(0.02, 0.12, 20) / (1.0 + np.linspace(0.02, 0.12, 20)),
                tolerance=0.050,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_plateau", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(6.0, 11.5, 20), z20]),
                y_arr=a_sat * np.linspace(6.0, 11.5, 20) / (1.0 + np.linspace(6.0, 11.5, 20)),
                tolerance=0.085,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([z20, np.linspace(1.60, 8.50, 20)]),
                y_arr=b_sat_twin * np.linspace(1.60, 8.50, 20) / (1.0 + np.linspace(1.60, 8.50, 20)),
                tolerance=0.160,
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
        wc0 = np.linspace(0.15, 1.15, 14)
        wc1 = rng.uniform(0.10, 0.65, size=14)
        twin_batch = {
            "domain": dom_c, "features": feats_c,
            "x": np.column_stack([wc1, wc0]),
            "y": d_a * wc0 + d_b * (wc0 ** 2) + d_g * (wc0 * wc1) + rng.normal(0.0, 0.008, size=14),
            "tol": 0.095, "noise": 0.008, "is_noise_step": False,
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
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_lim_u1_zero", probe_kind="limiting_case",
                domain=dom_a, feature_names=feats_a,
                x_arr=np.column_stack([np.linspace(0.04, 0.22, 20), np.zeros(20)]),
                y_arr=a_c * np.linspace(0.04, 0.22, 20) + b_c * (np.linspace(0.04, 0.22, 20) ** 2),
                tolerance=0.055,
            ),
            _make_probe(
                probe_id=f"{world_id}_probe_transfer_dc", probe_kind="cross_domain_transfer",
                domain=dom_c, feature_names=feats_c,
                x_arr=np.column_stack([np.linspace(1.2, 2.3, 20), np.linspace(1.5, 2.7, 20)]),
                y_arr=d_a * np.linspace(1.5, 2.7, 20) + d_b * (np.linspace(1.5, 2.7, 20) ** 2) + d_g * (np.linspace(1.5, 2.7, 20) * np.linspace(1.2, 2.3, 20)),
                tolerance=0.220,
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
# 3. Blanket-vs-Full-Reverification Scaling Suite
# ============================================================================


def build_blanket_scaling_world(
    n_domains: int = 10,
    obligations_per_domain: int = 6,
    seed: int = 7,
) -> HiddenWorldEpisode:
    """Build multi-domain scaling world testing `DynamicRevisionBlanket` savings & 100% parity.

    Populates `n_domains * obligations_per_domain` historical obligations across `n_domains`
    domains (`dom_00` and `dom_01` share an isomorphic polynomial law enabling wormhole/shared-ancestor
    coupling, while `dom_02..dom_{n_domains-1}` are independent mechanisms), followed by:
      1. Targeted local contradiction in isolated `dom_{n_domains - 1}` (tests local cutoff & certificate reuse),
      2. Targeted interventional `do(X)` contradiction in confounded domain (when `n_domains >= 3`, `dom_{n_domains - 2}`),
      3. Shared-ancestor / wormhole-coupled transition contradiction in `dom_00` (tests coupled/global expansion).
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
    domain_evaluators: dict[str, Any] = {}
    systematic_steps: list[int] = []
    noise_only_steps: list[int] = []

    confounded_dom_idx = (n_domains - 2) if n_domains >= 3 else -1
    isolated_target_idx = n_domains - 1

    # Configure per-domain hidden mechanisms
    domain_specs: list[dict[str, Any]] = []
    for d_idx in range(n_domains):
        dom_name = f"scale_dom_{d_idx:02d}"
        pool = _SAFE_FEATURE_POOLS[d_idx % len(_SAFE_FEATURE_POOLS)]
        if d_idx == 0:
            feats = (pool[0], pool[1])
            a0, b0 = 1.70, 0.80
            formulas_audit[dom_name] = f"{a0} * {feats[0]} + {b0} * {feats[0]}**2"
            domain_specs.append({"domain": dom_name, "kind": "coupled_poly_root", "feats": feats, "a": a0, "b": b0})
        elif d_idx == 1:
            feats = (pool[1], pool[0])
            a1, b1 = 1.35, 0.65
            formulas_audit[dom_name] = f"{a1} * {feats[1]} + {b1} * {feats[1]}**2"
            domain_specs.append({"domain": dom_name, "kind": "coupled_poly_peer", "feats": feats, "a": a1, "b": b1})
        elif d_idx == confounded_dom_idx:
            feats = (pool[0], pool[1])
            al, be = 0.90, 2.15
            formulas_audit[dom_name] = f"{be} * {feats[1]}_true"
            domain_specs.append({"domain": dom_name, "kind": "confounded", "feats": feats, "alpha": al, "beta": be})
        elif d_idx == isolated_target_idx:
            feats = (pool[0], pool[1])
            ai, bi = 1.60, 0.75
            formulas_audit[dom_name] = f"{ai} * {feats[0]} + {bi} * {feats[0]}**2"
            domain_specs.append({"domain": dom_name, "kind": "isolated_target_poly", "feats": feats, "a": ai, "b": bi})
        else:
            feats = (pool[0], pool[1])
            c0 = round(float(rng.uniform(0.2, 0.8)), 4)
            c1 = round(float(rng.uniform(1.1, 2.2)), 4)
            c2 = round(float(rng.uniform(-0.6, 0.6)), 4)
            formulas_audit[dom_name] = f"{c0} + {c1} * {feats[0]} + {c2} * {feats[1]}"
            domain_specs.append({"domain": dom_name, "kind": "independent_linear", "feats": feats, "c0": c0, "c1": c1, "c2": c2})

    step_counter = 0

    # Phase 1: Populate `n_domains * obligations_per_domain` historical obligations
    for spec in domain_specs:
        dom = spec["domain"]
        feats = spec["feats"]
        kind = spec["kind"]
        for ob_i in range(obligations_per_domain):
            if kind == "coupled_poly_root":
                # Establish unified law on dom_00 across low & high regimes within Phase 1 when obligations_per_domain >= 2
                if ob_i == 0:
                    u = rng.uniform(0.08, 0.35, size=20)
                elif ob_i == 1:
                    u = rng.uniform(1.80, 3.20, size=20)
                else:
                    u = rng.uniform(0.20, 2.80, size=20)
                y = spec["a"] * u + spec["b"] * (u ** 2) + rng.normal(0.0, 0.015, size=20)
                x_arr = np.column_stack([u, rng.uniform(-0.4, 0.4, size=20)])
                tol = 0.110
                is_noise = (ob_i >= 2)
            elif kind == "coupled_poly_peer":
                w = rng.uniform(0.12, 1.20, size=16)
                y = spec["a"] * w + spec["b"] * (w ** 2) + rng.normal(0.0, 0.012, size=16)
                x_arr = np.column_stack([rng.uniform(-0.4, 0.4, size=16), w])
                tol = 0.085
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
                # Initially observed only in low regime so Phase 2 high-regime batch forces a genuine local revision!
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
                    noise_std_hint=0.015,
                )
            )
            step_counter += 1

    # Phase 2a: Targeted contradiction in isolated `dom_{n_domains - 1}` (high + transition regimes)
    iso_spec = domain_specs[isolated_target_idx]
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
                noise_std_hint=0.020,
            )
        )
        step_counter += 1

    # Phase 2b: Targeted interventional contradiction in confounded domain (if n_domains >= 3)
    if confounded_dom_idx >= 0:
        conf_spec = domain_specs[confounded_dom_idx]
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
                noise_std_hint=0.015,
                is_interventional=True,
                intervened_var=conf_spec["feats"][0],
            )
        )
        step_counter += 1

    # Phase 3: Shared-ancestor / wormhole-coupled high-regime challenge on `dom_01` (coupled to `dom_00`)
    peer_spec = domain_specs[1]
    w_peer = rng.uniform(2.20, 3.80, size=24)
    y_peer = peer_spec["a"] * w_peer + peer_spec["b"] * (w_peer ** 2) + rng.normal(0.0, 0.022, size=24)
    systematic_steps.append(step_counter)
    observations.append(
        _make_observation(
            world_id=world_id,
            step_index=step_counter,
            domain=peer_spec["domain"],
            feature_names=peer_spec["feats"],
            x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=24), w_peer]),
            y_arr=y_peer,
            tolerance=0.150,
            noise_std_hint=0.022,
        )
    )
    step_counter += 1

    # Held-out probes covering transition_ood, interventional_ood, limiting_case, cross_domain_transfer
    u_pr = np.linspace(2.00, 2.40, 20)
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_trans_iso",
            probe_kind="transition_ood",
            domain=iso_spec["domain"],
            feature_names=iso_spec["feats"],
            x_arr=np.column_stack([u_pr, np.zeros(20)]),
            y_arr=iso_spec["a"] * u_pr + iso_spec["b"] * (u_pr ** 2),
            tolerance=0.150,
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
        )
    )
    heldout_probes.append(
        _make_probe(
            probe_id=f"{world_id}_probe_transfer_peer",
            probe_kind="cross_domain_transfer",
            domain=peer_spec["domain"],
            feature_names=peer_spec["feats"],
            x_arr=np.column_stack([np.zeros(20), np.linspace(1.40, 2.15, 20)]),
            y_arr=peer_spec["a"] * np.linspace(1.40, 2.15, 20) + peer_spec["b"] * (np.linspace(1.40, 2.15, 20) ** 2),
            tolerance=0.140,
        )
    )
    if confounded_dom_idx >= 0:
        conf_spec = domain_specs[confounded_dom_idx]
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
            if kind in {"coupled_poly_root", "isolated_target_poly"}:
                u_val = fmap[sp["feats"][0]]
                y_clean = sp["a"] * u_val + sp["b"] * (u_val ** 2)
            elif kind == "coupled_poly_peer":
                w_val = fmap[sp["feats"][1]]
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


def _predict_with_theory(
    theory: Any,
    domain: str,
    feature_names: tuple[str, ...],
    x_rows: tuple[tuple[float, ...], ...],
    is_interventional: bool,
    intervened_var: str | None,
) -> np.ndarray:
    """Invoke `theory.predict_rows` or `theory.predict_observation` cleanly via duck-typing."""
    if hasattr(theory, "predict_rows"):
        raw = theory.predict_rows(
            domain,
            feature_names,
            list(x_rows),
            is_interventional=is_interventional,
            intervened_var=intervened_var,
        )
        y_pred = raw[0] if isinstance(raw, tuple) else raw
        return np.asarray(y_pred, dtype=float)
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
        y_pred = raw[0] if isinstance(raw, tuple) else raw
        return np.asarray(y_pred, dtype=float)
    raise TypeError(f"Theory object {type(theory)!r} exposes neither predict_rows nor predict_observation")


def _safe_rmse(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return 0.0
    if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
        return float("inf")
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def evaluate_theory_on_world(
    theory: Any,
    world: HiddenWorldEpisode,
    step_reports: list[M11StepReport],
) -> dict[str, Any]:
    """Compute ALL 6 GPT-6.2 Section 10 metrics strictly offline after an episode completes."""
    obligations_map: dict[str, Any] = getattr(theory, "obligations", {}) or {}
    nodes_map: dict[str, Any] = getattr(theory, "nodes", {}) or {}
    certs_list: list[Any] = list(getattr(theory, "certificates", []) or [])
    report_by_eid = {r.evidence_id: r for r in step_reports}

    # 1. Historical Explanation Retention (re-evaluated live against immutable tolerances)
    validated_total = 0
    validated_retained = 0
    all_explained = 0
    per_obligation_audit: list[dict[str, Any]] = []

    for obs in world.observations:
        y_true = np.asarray(obs.y_values, dtype=float)
        y_pred = _predict_with_theory(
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
    all_historical_rate = float(all_explained / len(world.observations)) if world.observations else 0.0

    # 2. Contradiction Resolution Rate
    encountered_contradictions = [
        r for r in step_reports if (not math.isfinite(r.initial_rmse)) or (r.initial_rmse > world.observations[r.step_index].tolerance)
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

    sys_indices = set(world.oracle_audit_metadata.get("systematic_steps", range(len(world.observations))))
    sys_resolved = 0
    for idx in sys_indices:
        if 0 <= idx < len(per_obligation_audit) and per_obligation_audit[idx]["retained_within_tolerance"]:
            sys_resolved += 1
    systematic_resolution_rate = float(sys_resolved / len(sys_indices)) if sys_indices else 1.0

    noise_indices = set(world.oracle_audit_metadata.get("noise_only_steps", []))
    noise_stable = 0
    for idx in noise_indices:
        rep = step_reports[idx] if idx < len(step_reports) else None
        if rep is not None and rep.chosen_action in {"NoChange", "Reuse", "LocalRefit"}:
            noise_stable += 1
    noise_stability_rate = float(noise_stable / len(noise_indices)) if noise_indices else 1.0

    # Use end-to-end systematic + online contradiction resolution (strictly punishes both online failure and later breakage)
    contradiction_resolution_rate = min(online_contradiction_rate, systematic_resolution_rate)

    # 3 & 4. Held-out Evaluation Probes (Novel Prediction Accuracy + Limiting-Case Recovery)
    novel_kinds = ("transition_ood", "interventional_ood", "cross_domain_transfer")
    probe_records: list[dict[str, Any]] = []
    by_kind_buckets: dict[str, list[dict[str, Any]]] = {
        "transition_ood": [],
        "interventional_ood": [],
        "cross_domain_transfer": [],
        "limiting_case": [],
    }

    for probe in world.heldout_probes:
        y_true = np.asarray(probe.y_values, dtype=float)
        y_pred = _predict_with_theory(
            theory=theory,
            domain=probe.domain,
            feature_names=probe.feature_names,
            x_rows=probe.x_rows,
            is_interventional=probe.is_interventional,
            intervened_var=probe.intervened_var,
        )
        rmse = _safe_rmse(y_pred, y_true)
        passed = bool(math.isfinite(rmse) and rmse <= probe.tolerance)
        rec = {
            "probe_id": probe.probe_id,
            "probe_kind": probe.probe_kind,
            "domain": probe.domain,
            "tolerance": probe.tolerance,
            "rmse": round(rmse, 6) if math.isfinite(rmse) else None,
            "rmse_capped": round(min(rmse, 50.0), 6) if math.isfinite(rmse) else 50.0,
            "passed": passed,
        }
        probe_records.append(rec)
        by_kind_buckets.setdefault(probe.probe_kind, []).append(rec)

    def _summarize_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
        if not records:
            return {"n_probes": 0, "n_passed": 0, "pass_rate": 0.0, "mean_rmse": 0.0, "median_rmse": 0.0}
        n_p = len(records)
        n_ok = sum(1 for r in records if r["passed"])
        rmses = [float(r["rmse_capped"]) for r in records]
        return {
            "n_probes": n_p,
            "n_passed": n_ok,
            "pass_rate": round(float(n_ok / n_p), 6),
            "mean_rmse": round(float(np.mean(rmses)), 6),
            "median_rmse": round(float(np.median(rmses)), 6),
        }

    novel_records = [r for k in novel_kinds for r in by_kind_buckets.get(k, [])]
    novel_summary = _summarize_bucket(novel_records)
    novel_summary["by_kind"] = {k: _summarize_bucket(by_kind_buckets.get(k, [])) for k in novel_kinds}

    limiting_summary = _summarize_bucket(by_kind_buckets.get("limiting_case", []))
    limiting_nodes = [
        n for n in nodes_map.values() if getattr(n, "epistemic_status", "") in {"limiting_case", "regrounded"}
    ]
    approved_reduction_certs = [
        c for c in certs_list
        if getattr(c, "approved", False) and "REDUCES_TO_UNDER_SCOPE" in (getattr(c, "relation_types", []) or [])
    ]
    n_lim_probes = limiting_summary["n_probes"]
    cert_cov = 1.0 if approved_reduction_certs else (0.5 if limiting_nodes else 0.0)
    limiting_summary["limiting_case_nodes_count"] = len(limiting_nodes)
    limiting_summary["approved_reduction_certificates"] = len(approved_reduction_certs)
    limiting_summary["certificate_coverage"] = round(float(cert_cov if n_lim_probes > 0 else 0.0), 6)

    # 5. Theory Compression
    active_nodes = [n for n in nodes_map.values() if getattr(n, "epistemic_status", "active") == "active"]
    final_active_nodes = len(active_nodes)
    final_total_mdl_bits = float(sum(float(n.mdl_bits()) for n in nodes_map.values()))
    compression_ratio = float(all_explained / max(final_total_mdl_bits, 1.0))

    theory_compression = {
        "final_active_nodes": final_active_nodes,
        "total_nodes_including_retired": len(nodes_map),
        "final_total_mdl_bits": round(final_total_mdl_bits, 6),
        "explained_obligations": all_explained,
        "total_obligations": len(world.observations),
        "compression_ratio": round(compression_ratio, 6),
    }

    # 6. Revision Cost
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
        "n_steps": len(world.observations),
        "historical_explanation_retention": round(retention_rate, 6),
        "all_historical_obligations_explained_rate": round(all_historical_rate, 6),
        "historical_retention_detail": {
            "validated_obligations": validated_total,
            "retained_obligations": validated_retained,
            "all_explained_obligations": all_explained,
            "total_obligations": len(world.observations),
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
        "novel_prediction_mean_rmse": novel_summary["mean_rmse"],
        "limiting_case_recovery": limiting_summary,
        "limiting_case_pass_rate": limiting_summary["pass_rate"],
        "theory_compression": theory_compression,
        "revision_cost": revision_cost,
        "action_counts": action_counts,
        "probe_results": probe_records,
    }
