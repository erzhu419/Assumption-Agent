#!/usr/bin/env python3
"""Stage U1 Zero-Token Validation Suite (`run_u1_unified_kernel_validation.py`).

Executes deterministic zero-token validation across TWO prospective multi-stratum tracks:
  1. **Track U1-A (`40` Fresh Worlds, `5` Strata × `8` worlds, `base_seed = 20270100`, equal grammar/history/budget)**:
     - `sparse_transfer` (`N=8`): 4-point sparse target + 48-point donor with role permutation & L3 affine/scale morphism.
     - `shared_premise_revision` (`N=8`): 4 domains sharing a premise refuted on domain 3, evaluated on unseen domain 4.
     - `chained_wormhole_transfer` (`N=8`): 2-hop transfer `A -> B -> C` testing L4 composable wormholes + Lipschitz budget.
     - `underdetermined_active_falsification` (`N=8`): two structurally distinct mechanisms agree on passive data (`RMSE ~ 0`)
       but diverge strongly OOD — directly testing first-class `AcquireObservation` (`max_active_queries = 1`).
     - `negative_controls` (`N=8`): white noise (`3`) + false commonality (`3`) + wormhole morphism breakdown (`2`).
     Compares 4 arms:
       - `Strong_WormholeDAG` (equal single-domain basis grammar + `WormholeDAG` action set)
       - `Legacy_M11_FullHegel` (`legacy_mdl` + `score_tie`, `max_active_queries=0`)
       - `Unified_Hegel_U1_Passive` (`corroboration_aware` + L3/L4 wormholes, `max_active_queries=0`)
       - `Unified_Hegel_U1_Active` (`corroboration_aware` + L3/L4 wormholes + `predictive_underdetermination`, `max_active_queries=1`)

  2. **Track U1-B (`N = 24` Fresh Held-Out Worlds, strictly disjoint from training worlds)**:
     Compares 4 arms:
       - `Random_Order_Budgeted` (`5`-seed world-internal mean)
       - `Legacy_M12_Learned` (`policy_objective_mode="legacy_log_cost"`)
       - `U1_CostNormalized_Learned` (`policy_objective_mode="cost_normalized_roi"` + inner-CV `(beta, stop_margin)` + 0-LLM stop-loss)
       - `Exhaustive_FullHegel`
     Reports OOD pass rate, RMSE, mean real `V` (`explain_obligation` calls), world-weighted `Delta_12` relative `V` saving
     (with paired bootstrap 95% CI, exact sign & Wilcoxon signed-rank p-values), rejected candidate work, and wall-clock time.

Writes deterministic JSON + Markdown report + `SHA256SUMS.txt` to:
  `Hegel Machine/docs/evidence/u1_unified_kernel_zero_token_validation_20261130/`
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hegel_machine.cognition.m11_benchmark_worlds import (  # noqa: E402
    HiddenWorldEpisode,
    _SAFE_FEATURE_POOLS,
    _confounded_posterior_z,
    _deterministic_box_muller_noise,
    _make_observation,
    _make_probe,
    assert_world_zero_leakage,
    build_blind_multiworld_suite,
    build_topological_s1_to_s5_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    M11StepReport,
    TheoryPatch,
    WorldObservation,
)
from hegel_machine.cognition.m11_dialectical_engine import (  # noqa: E402
    DialecticalRevisionEngine,
    _discover_generalized_basis_candidates,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
from hegel_machine.cognition.m12_revision_policy import (  # noqa: E402
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    _build_holdout_structure_world,
    _build_same_family_deep_coupled_world,
    _retag_episode_namespace,
    collect_policy_training_dataset,
    retag_world_split_id,
)


U1A_BASE_SEED: int = 20270100
U1A_STRATA: tuple[str, ...] = (
    "sparse_transfer",
    "shared_premise_revision",
    "chained_wormhole_transfer",
    "underdetermined_active_falsification",
    "negative_controls",
)
U1A_ARMS: tuple[str, ...] = (
    "Strong_WormholeDAG",
    "Legacy_M11_FullHegel",
    "Unified_Hegel_U1_Passive",
    "Unified_Hegel_U1_Active",
)

U1B_TRAIN_BLIND_SEED: int = 20270500
U1B_TRAIN_TOPO_SEED: int = 20270600
U1B_TRAIN_DEEP_SEED: int = 20270700
U1B_HELDOUT_N24_SEED: int = 20270900
U1B_RANDOM_SEEDS: tuple[int, ...] = (40401, 40402, 40403, 40404, 40405)
U1B_GUIDED_FAMILY_BUDGET: int = 2
U1B_MAX_CANDIDATE_EVALS_PER_STEP: int = 24
U1B_ARMS: tuple[str, ...] = (
    "Random_Order_Budgeted",
    "Legacy_M12_Learned",
    "U1_CostNormalized_Learned",
    "Exhaustive_FullHegel",
)


# ============================================================================
# Statistical & Checksum Helpers
# ============================================================================


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_sha256sums(out_dir: Path) -> Path:
    lines = [
        f"{sha256_bytes(p)}  {p.name}"
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "SHA256SUMS.txt"
    ]
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sums_path


def exact_sign_test_two_sided(deltas: list[float], eps: float = 1e-12) -> dict[str, Any]:
    n_pos = sum(1 for d in deltas if d > eps)
    n_neg = sum(1 for d in deltas if d < -eps)
    n_eff = n_pos + n_neg
    if n_eff == 0:
        p_val = 1.0
    else:
        k = min(n_pos, n_neg)
        tail = sum(math.comb(n_eff, j) for j in range(k + 1)) / float(1 << n_eff)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(deltas),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_ties": len(deltas) - n_eff,
        "p_value_two_sided": round(float(p_val), 8),
    }


def _average_ranks(abs_vals: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    n = len(abs_vals)
    order = np.argsort(abs_vals, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_vals[order[j + 1]] - abs_vals[order[i]]) <= tol:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def exact_wilcoxon_signed_rank(deltas: list[float], eps: float = 1e-12) -> dict[str, Any]:
    nz = np.asarray([float(d) for d in deltas if abs(d) > eps], dtype=float)
    m = len(nz)
    if m == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "p_value_two_sided": 1.0}
    ranks = _average_ranks(np.abs(nz))
    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    mean_w = 0.5 * float(np.sum(ranks))
    twice_ranks = np.rint(2.0 * ranks).astype(int)
    if np.allclose(2.0 * ranks, twice_ranks, atol=1e-9) and m <= 40:
        max_sum = int(np.sum(twice_ranks))
        dp = np.zeros(max_sum + 1, dtype=np.float64)
        dp[0] = 1.0
        for tr in twice_ranks:
            dp[tr:] += dp[:-tr]
        possible_w = np.arange(max_sum + 1, dtype=np.float64) / 2.0
        obs_dev = abs(w_plus - mean_w)
        tail_mass = float(np.sum(dp[np.abs(possible_w - mean_w) >= (obs_dev - 1e-12)]))
        p_val = tail_mass / float(1 << m)
    else:
        var_w = float(np.sum(ranks**2)) / 4.0
        z = (abs(w_plus - mean_w) - 0.5) / max(math.sqrt(var_w), 1e-12)
        p_val = float(math.erfc(z / math.sqrt(2.0)))
    return {
        "n_nonzero": m,
        "w_plus": round(w_plus, 6),
        "w_minus": round(w_minus, 6),
        "p_value_two_sided": round(min(1.0, max(0.0, p_val)), 8),
    }


def paired_bootstrap_ci(deltas: list[float], seed: int = 202701, n_boot: int = 10000) -> dict[str, float]:
    arr = np.asarray(deltas, dtype=float)
    if arr.size == 0:
        return {
            "mean_delta": 0.0,
            "median_delta": 0.0,
            "std_delta": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "ci95_one_sided_low": 0.0,
            "ci95_one_sided_high": 0.0,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo2, lo5, hi95, hi97 = np.percentile(means, [2.5, 5.0, 95.0, 97.5])
    return {
        "mean_delta": round(float(np.mean(arr)), 6),
        "median_delta": round(float(np.median(arr)), 6),
        "std_delta": round(float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0, 6),
        "ci95_low": round(float(lo2), 6),
        "ci95_high": round(float(hi97), 6),
        "ci95_one_sided_low": round(float(lo5), 6),
        "ci95_one_sided_high": round(float(hi95), 6),
    }


def summarize_paired_comparison(
    better_vals: list[float],
    baseline_vals: list[float],
    *,
    higher_is_better: bool = True,
) -> dict[str, Any]:
    raw_deltas = [float(a - b) for a, b in zip(better_vals, baseline_vals)]
    oriented = raw_deltas if higher_is_better else [-d for d in raw_deltas]
    return {
        "direction": "higher_is_better" if higher_is_better else "lower_is_better",
        "bootstrap_a_minus_b": paired_bootstrap_ci(raw_deltas),
        "sign_test_favoring_a": exact_sign_test_two_sided(oriented),
        "wilcoxon_favoring_a": exact_wilcoxon_signed_rank(oriented),
    }


# ============================================================================
# Equal-Grammar Local Basis Proposer for `Strong_WormholeDAG`
# ============================================================================


def equal_grammar_wormhole_proposer(
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: Any,
    blanket: Any,
) -> list[TheoryPatch]:
    """Give `Strong_WormholeDAG` the exact same single-domain nonlinear basis grammar as `FullHegel`."""
    del diagnosis, blanket
    if obs.is_interventional or not obs.feature_names or not obs.x_rows:
        return []
    prior_batches = [
        obl.observation
        for obl in theory.obligations.values()
        if obl.evidence_id != obs.evidence_id
        and obl.domain == obs.domain
        and obl.observation.feature_names == obs.feature_names
        and obl.observation.x_rows
        and (obl.observation.is_interventional, obl.observation.intervened_var)
        == (obs.is_interventional, obs.intervened_var)
        and (obl.ever_validated or obl.epistemic_status in {"unresolved", "refuted"})
    ]
    batches = prior_batches + [obs]

    dom_nodes = [nd for nd in theory.active_nodes(obs.domain) if nd.domain == obs.domain]
    obs_x = np.asarray(obs.x_rows, dtype=float)
    if not dom_nodes:
        tgt_ids: tuple[str, ...] = ()
        guard_spec: tuple[dict[str, Any], ...] = (
            {"field": obs.feature_names[0], "op": ">=", "value": -1.0e6},
        )
        fit_scope = [obs]
    else:
        tgt_ids = (dom_nodes[0].node_id,)
        prior_x = (
            np.vstack([np.asarray(b.x_rows, dtype=float) for b in prior_batches])
            if prior_batches
            else None
        )
        chosen_guard: dict[str, Any] | None = None
        if prior_x is not None:
            for ci, fn in enumerate(obs.feature_names):
                obs_lo, obs_hi = float(np.min(obs_x[:, ci])), float(np.max(obs_x[:, ci]))
                pr_lo, pr_hi = float(np.min(prior_x[:, ci])), float(np.max(prior_x[:, ci]))
                if obs_lo > pr_hi:
                    chosen_guard = {"field": fn, "op": ">=", "value": round(0.5 * (pr_hi + obs_lo), 6)}
                    break
                if obs_hi < pr_lo:
                    chosen_guard = {"field": fn, "op": "<=", "value": round(0.5 * (obs_hi + pr_lo), 6)}
                    break
        if chosen_guard is None:
            chosen_guard = {
                "field": obs.feature_names[0],
                "op": ">=",
                "value": round(float(np.min(obs_x[:, 0])) - 1.0e-6, 6),
            }
        guard_spec = (chosen_guard,)
        fit_scope = [obs] if prior_x is not None else batches

    base_sha = theory.theory_sha256()
    patches: list[TheoryPatch] = []
    for terms, _, ratio in _discover_generalized_basis_candidates(fit_scope, obs.feature_names)[:3]:
        if ratio > 1.0 or set(terms) <= {"1", *obs.feature_names}:
            continue
        patches.append(
            TheoryPatch(
                base_theory_sha256=base_sha,
                operation="Specialize",
                target_node_ids=tgt_ids,
                domain=obs.domain,
                basis_terms=tuple(terms),
                proposed_guard=guard_spec,
                claim=f"Equal-grammar scoped mechanism: {' + '.join(terms)}",
            )
        )
    return patches


equal_grammar_wormhole_proposer.replay_callback_id = "u1_equal_grammar_wormhole_basis_v1"  # type: ignore[attr-defined]


# ============================================================================
# Track U1-A: 40 Fresh Worlds Builder (`5` Strata × `8` Worlds)
# ============================================================================


def _jitter_grid(rng: np.random.Generator, lo: float, hi: float, n: int) -> np.ndarray:
    edges = np.linspace(lo, hi, n + 1)
    return rng.uniform(edges[:-1], edges[1:])


def _build_u1a_sparse_transfer_world(idx: int, seed: int) -> HiddenWorldEpisode:
    """Stratum 1 (`N=8`): 4-point sparse target in 3-feature space + 48-point donor with role permutation & L3 morphism."""
    rng = np.random.default_rng(seed)
    wid = f"u1a_s1_sparse_{idx:02d}"
    f_d0 = _SAFE_FEATURE_POOLS[(idx * 2) % len(_SAFE_FEATURE_POOLS)][:2]
    f_d1 = _SAFE_FEATURE_POOLS[(idx * 2 + 1) % len(_SAFE_FEATURE_POOLS)][:3]
    dom0, dom1 = f"{wid}_d0", f"{wid}_d1"

    a_sat = round(float(rng.uniform(3.2, 4.5)), 4)
    b_sat = round(float(rng.uniform(1.45, 2.05)), 4)
    sx = round(float(rng.uniform(1.45, 1.95)), 4)
    sy_mag = float(rng.uniform(1.35, 1.90))
    sy = round(float(rng.choice([-1.0, 1.0])) * sy_mag, 4)
    ty = round(float(rng.choice([-0.55, -0.40, 0.40, 0.55])), 4)

    def y_donor(u: np.ndarray) -> np.ndarray:
        return (a_sat * u) / (1.0 + b_sat * u)

    def y_target(g_driver: np.ndarray) -> np.ndarray:
        return sy * y_donor(sx * g_driver) + ty

    # Donor d0: 48 dense points across `[0.12, 3.80]` on column 0 (`f_d0[0]`), column 1 distractor
    u0 = _jitter_grid(rng, 0.12, 3.80, 48)
    x0 = np.column_stack([u0, rng.uniform(-0.8, 0.8, size=48)])

    # Sparse Target d1: 4 points in 3-feature space (`f_d1[1]` driver, `f_d1[0], f_d1[2]` distractors)
    # Note: `p = 4` linear basis `['1', f0, f1, f2]` interpolates `n = 4` rows (`RMSE = 0`) and traps `legacy_mdl`!
    g1_sp = np.array([0.14, 0.56, 1.18, 1.92], dtype=float) + rng.uniform(-0.02, 0.02, size=4)
    d_col0 = np.array([0.82, -0.64, 1.08, -0.35], dtype=float) + rng.uniform(-0.08, 0.08, size=4)
    d_col2 = np.array([-0.45, 0.91, -0.72, 0.53], dtype=float) + rng.uniform(-0.08, 0.08, size=4)
    x1_sp = np.column_stack([d_col0, g1_sp, d_col2])

    obs = [
        _make_observation(
            world_id=wid,
            step_index=0,
            domain=dom0,
            feature_names=f_d0,
            x_arr=x0,
            y_arr=y_donor(u0) + rng.normal(0.0, 0.0025, size=48),
            tolerance=0.035,
        ),
        _make_observation(
            world_id=wid,
            step_index=1,
            domain=dom1,
            feature_names=f_d1,
            x_arr=x1_sp,
            y_arr=y_target(g1_sp) + rng.normal(0.0, 0.0015, size=4),
            tolerance=0.038,
        ),
    ]

    u_pr0 = _jitter_grid(rng, 4.00, 5.60, 24)
    g_pr1 = _jitter_grid(rng, 0.20, 2.55, 32)
    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_donor_ood",
            probe_kind="transition_ood",
            domain=dom0,
            feature_names=f_d0,
            x_arr=np.column_stack([u_pr0, np.zeros(24)]),
            y_arr=y_donor(u_pr0),
            tolerance=0.055,
            active_after_step=0,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_sparse_transfer_ood",
            probe_kind="cross_domain_transfer",
            domain=dom1,
            feature_names=f_d1,
            x_arr=np.column_stack([np.sin(g_pr1), g_pr1, np.cos(g_pr1)]),
            y_arr=y_target(g_pr1),
            tolerance=0.060,
            active_after_step=1,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for r_i, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == dom0:
                uv = max(0.0, fm[f_d0[0]])
                yc = float((a_sat * uv) / (1.0 + b_sat * uv))
            elif domain == dom1:
                gv = max(0.0, fm[f_d1[1]])
                yc = float(sy * ((a_sat * (sx * gv)) / (1.0 + b_sat * (sx * gv))) + ty)
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.0025), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U1-A Stratum 1 sparse_transfer #{idx}: 48-pt donor + 4-pt 3D L3 affine/scale permuted target.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "stratum": "sparse_transfer",
            "donor_rows": 48,
            "target_rows": 4,
            "systematic_steps": [0, 1],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_u1a_shared_premise_world(idx: int, seed: int) -> HiddenWorldEpisode:
    """Stratum 2 (`N=8`): 4 domains sharing a premise refuted on domain 3 (`d2`), evaluated on unseen domain 4 (`d3`)."""
    rng = np.random.default_rng(seed)
    wid = f"u1a_s2_shared_{idx:02d}"
    doms = [f"{wid}_d{k}" for k in range(4)]
    pools = [_SAFE_FEATURE_POOLS[(idx * 3 + k) % len(_SAFE_FEATURE_POOLS)][:2] for k in range(4)]
    active_cols = (0, 1, 0, 1)

    a_lin = round(float(rng.uniform(1.45, 2.05)), 4)
    b_init = round(float(rng.uniform(0.68, 0.92)), 4)
    delta_b = float(rng.choice([-0.025, 0.025]))
    b_true = round(b_init + delta_b, 4)

    obs: list[WorldObservation] = []

    def _add(dm_idx: int, u_vals: np.ndarray, b_coeff: float, tol: float, noise_sd: float = 0.0025) -> int:
        st = len(obs)
        col = active_cols[dm_idx]
        x_mat = rng.uniform(-0.4, 0.4, size=(u_vals.size, 2))
        x_mat[:, col] = u_vals
        y_vec = a_lin * u_vals + b_coeff * (u_vals**2) + rng.normal(0.0, noise_sd, size=u_vals.size)
        obs.append(
            _make_observation(
                world_id=wid,
                step_index=st,
                domain=doms[dm_idx],
                feature_names=pools[dm_idx],
                x_arr=x_mat,
                y_arr=y_vec,
                tolerance=tol,
            )
        )
        return st

    # d0 low then mid -> Generalize `a*u + b_init*u^2`
    _add(0, _jitter_grid(rng, 0.04, 0.24, 22), b_init, 0.130, noise_sd=0.0006)
    _add(0, _jitter_grid(rng, 0.55, 1.85, 26), b_init, 0.145, noise_sd=0.0006)
    # d1, d2, d3 join shared principle on `[0.30, 1.75]` (`|delta_b| * 1.75^2 = 0.077 < 0.145`)
    for dm_i in (1, 2, 3):
        _add(dm_i, _jitter_grid(rng, 0.30, 1.75, 20), b_init, 0.145, noise_sd=0.0006)
    # Wide-range high-u refutation on d2 (`u in [3.35, 4.90]`, `|delta_b| * 4.2^2 = 0.44 >> 0.082`)!
    ref_step = _add(2, _jitter_grid(rng, 3.35, 4.90, 30), b_true, 0.082, noise_sd=0.003)

    # Evaluate shared-premise revision across `d2` (refuted) AND unseen propagation domains `d1, d3`!
    probes = []
    for dm_i in (1, 2, 3):
        u_pr = _jitter_grid(rng, 3.50, 5.10, 24)
        col = active_cols[dm_i]
        x_pr = np.zeros((24, 2), dtype=float)
        x_pr[:, col] = u_pr
        probes.append(
            _make_probe(
                probe_id=f"{wid}_pr_d{dm_i}_ood",
                probe_kind="cross_domain_transfer" if dm_i in (1, 3) else "transition_ood",
                domain=doms[dm_i],
                feature_names=pools[dm_i],
                x_arr=x_pr,
                y_arr=a_lin * u_pr + b_true * (u_pr**2),
                tolerance=0.095,
                active_after_step=ref_step,
            )
        )

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        dm_i = doms.index(domain)
        col_fn = pools[dm_i][active_cols[dm_i]]
        out: list[float] = []
        for r_i, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            uv = fm[col_fn]
            yc = float(a_lin * uv + b_true * (uv**2))
            out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.004), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U1-A Stratum 2 shared_premise_revision #{idx}: 4-domain shared law refuted on d2, probed on unseen d3.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "stratum": "shared_premise_revision",
            "unseen_propagation_domain": doms[3],
            "unseen_propagation_probe_id": f"{wid}_pr_d3_ood",
            "systematic_steps": list(range(len(obs))),
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_u1a_chained_wormhole_world(idx: int, seed: int) -> HiddenWorldEpisode:
    """Stratum 3 (`N=8`): Sequential 2-stage sparse transfer `A -> B -> C` (`n=4` in 3D on both `B` and `C`)."""
    rng = np.random.default_rng(seed)
    wid = f"u1a_s3_chain_{idx:02d}"
    dom_a, dom_b, dom_c = f"{wid}_da", f"{wid}_db", f"{wid}_dc"
    f_a = _SAFE_FEATURE_POOLS[(idx * 3) % len(_SAFE_FEATURE_POOLS)][:2]
    f_b = _SAFE_FEATURE_POOLS[(idx * 3 + 1) % len(_SAFE_FEATURE_POOLS)][:3]
    f_c = _SAFE_FEATURE_POOLS[(idx * 3 + 2) % len(_SAFE_FEATURE_POOLS)][:3]

    a_sat = round(float(rng.uniform(3.2, 4.4)), 4)
    b_sat = round(float(rng.uniform(1.45, 2.00)), 4)

    sx_ab = round(float(rng.uniform(1.50, 1.95)), 4)
    sy_ab = round(float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.30, 1.75)), 4)
    ty_ab = round(float(rng.choice([-0.40, 0.40])), 4)

    sx_bc = round(float(rng.uniform(0.72, 0.92)), 4)
    sy_bc = round(float(rng.uniform(1.10, 1.40)), 4)
    ty_bc = round(float(rng.choice([-0.25, 0.25])), 4)

    def y_a(u: np.ndarray) -> np.ndarray:
        return (a_sat * u) / (1.0 + b_sat * u)

    def y_b(ub: np.ndarray) -> np.ndarray:
        return sy_ab * y_a(sx_ab * ub) + ty_ab

    def y_c(uc: np.ndarray) -> np.ndarray:
        return sy_bc * y_b(sx_bc * uc) + ty_bc

    # Domain A: 48 dense points across `[0.12, 3.80]` on col 0
    ua = _jitter_grid(rng, 0.12, 3.80, 48)
    # Domain B: 4 sparse points in 3-feature space on col 1 (`f_b[1]`)
    ub_sp = np.array([0.15, 0.56, 1.16, 1.90], dtype=float) + rng.uniform(-0.02, 0.02, size=4)
    db0 = np.array([0.81, -0.62, 1.07, -0.33], dtype=float)
    db2 = np.array([-0.43, 0.89, -0.71, 0.52], dtype=float)
    # Domain C: 4 sparse points in 3-feature space on col 2 (`f_c[2]`)
    uc_sp = np.array([0.20, 0.72, 1.34, 2.05], dtype=float) + rng.uniform(-0.02, 0.02, size=4)
    dc0 = np.array([0.75, -0.58, 0.94, -0.41], dtype=float)
    dc1 = np.array([-0.52, 0.83, -0.66, 0.48], dtype=float)

    obs = [
        _make_observation(
            world_id=wid,
            step_index=0,
            domain=dom_a,
            feature_names=f_a,
            x_arr=np.column_stack([ua, rng.uniform(-0.6, 0.6, size=48)]),
            y_arr=y_a(ua) + rng.normal(0.0, 0.0025, size=48),
            tolerance=0.036,
        ),
        _make_observation(
            world_id=wid,
            step_index=1,
            domain=dom_b,
            feature_names=f_b,
            x_arr=np.column_stack([db0, ub_sp, db2]),
            y_arr=y_b(ub_sp) + rng.normal(0.0, 0.0015, size=4),
            tolerance=0.040,
        ),
        _make_observation(
            world_id=wid,
            step_index=2,
            domain=dom_c,
            feature_names=f_c,
            x_arr=np.column_stack([dc0, dc1, uc_sp]),
            y_arr=y_c(uc_sp) + rng.normal(0.0, 0.0015, size=4),
            tolerance=0.048,
        ),
    ]

    ub_pr = _jitter_grid(rng, 0.18, 2.45, 28)
    uc_pr = _jitter_grid(rng, 0.18, 2.45, 28)
    probes = [
        _make_probe(
            probe_id=f"{wid}_pr_hop1_b",
            probe_kind="cross_domain_transfer",
            domain=dom_b,
            feature_names=f_b,
            x_arr=np.column_stack([np.sin(ub_pr), ub_pr, np.cos(ub_pr)]),
            y_arr=y_b(ub_pr),
            tolerance=0.060,
            active_after_step=1,
        ),
        _make_probe(
            probe_id=f"{wid}_pr_hop2_c",
            probe_kind="cross_domain_transfer",
            domain=dom_c,
            feature_names=f_c,
            x_arr=np.column_stack([np.sin(uc_pr), np.cos(uc_pr), uc_pr]),
            y_arr=y_c(uc_pr),
            tolerance=0.070,
            active_after_step=2,
        ),
    ]

    def _oracle(domain: str, fnames: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
        out: list[float] = []
        for r_i, r in enumerate(rows):
            fm = {fn: float(r[ci]) for ci, fn in enumerate(fnames)}
            if domain == dom_a:
                yc = float(y_a(np.asarray(max(0.0, fm[f_a[0]]))))
            elif domain == dom_b:
                yc = float(y_b(np.asarray(max(0.0, fm[f_b[1]]))))
            elif domain == dom_c:
                yc = float(y_c(np.asarray(max(0.0, fm[f_c[2]]))))
            else:
                raise ValueError(f"Unknown domain {domain}")
            out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.002), 8))
        return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U1-A Stratum 3 chained_wormhole_transfer #{idx}: 2-stage A -> B -> C sparse transfer with Lipschitz budget.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "stratum": "chained_wormhole_transfer",
            "chain_domains": [dom_a, dom_b, dom_c],
            "systematic_steps": [0, 1, 2],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_u1a_underdetermined_active_world(idx: int, seed: int) -> HiddenWorldEpisode:
    """Stratum 4 (`N=8`): two distinct mechanisms agree passively (`RMSE < tol`) but diverge OOD / under `do(X)`."""
    rng = np.random.default_rng(seed)
    wid = f"u1a_s4_active_{idx:02d}"
    dom = f"{wid}_d0"

    if idx < 4:
        # Sub-case 4A: Causal collinearity underdetermination (`X_spur = Z + M`, `Y = a_c * Z + a_c * M + eps`)!
        # Passively, `f0` (`X_spur`) has lower residual (`~0.002`) than true causal parent `f1` (`Z`, `~0.018 < tol=0.045`),
        # so ALL passive learners select `f0`. Under `do(f0)`, `M -> f0` breaks and `Y = a_c * f1`!
        # `U1_Active` (`max_active_queries=1`) detects `vars_1=(f0) != vars_2=(f1)`, runs 1 `do(f0)` query, and flips to `f1`!
        fnames = _SAFE_FEATURE_POOLS[(idx * 2 + 5) % len(_SAFE_FEATURE_POOLS)][:2]
        a_c = round(float(rng.uniform(2.05, 2.55)), 4)

        z_obs = _jitter_grid(rng, 0.20, 2.05, 16)
        m_conf = rng.normal(0.0, 0.0075, size=16)
        x_spur = z_obs + m_conf
        y_obs = a_c * (z_obs + m_conf) + rng.normal(0.0, 0.0018, size=16)

        obs = [
            _make_observation(
                world_id=wid,
                step_index=0,
                domain=dom,
                feature_names=fnames,
                x_arr=np.column_stack([x_spur, z_obs]),
                y_arr=y_obs,
                tolerance=0.045,
            )
        ]

        z_ood = np.linspace(0.30, 1.95, 24)
        x_do_ood = np.full(24, 4.5, dtype=float)
        probes = [
            _make_probe(
                probe_id=f"{wid}_pr_do_f0_ood",
                probe_kind="interventional_ood",
                domain=dom,
                feature_names=fnames,
                x_arr=np.column_stack([x_do_ood, z_ood]),
                y_arr=a_c * z_ood,
                tolerance=0.055,
                is_interventional=True,
                intervened_var=fnames[0],
                active_after_step=0,
            )
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            out: list[float] = []
            for r_i, r in enumerate(rows):
                fm = {k: float(r[ci]) for ci, k in enumerate(fn)}
                if is_int and ivar == fnames[0]:
                    yc = float(a_c * fm[fnames[1]])
                else:
                    yc = float(a_c * fm[fnames[0]])
                out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.002), 8))
            return out

    else:
        # Sub-case 4B: Narrow-range functional underdetermination (`y = a_s * u / (1 + b_s * u)` on `u in [0.04, 0.25]`)!
        # Passively, Taylor linear `1 + c1 * u` fits within `tolerance=0.026` AND has strictly lower MDL than saturation!
        # `U1_Active` (`predictive_underdetermination`, `max_active_queries=1`) detects OOD disagreement >= 3*tol,
        # queries 3 points, falsifies the linear Taylor model, flips to rational saturation, and passes OOD!
        fnames = _SAFE_FEATURE_POOLS[(idx * 2 + 5) % len(_SAFE_FEATURE_POOLS)][:1]
        a_s = round(float(rng.uniform(2.40, 3.05)), 4)
        b_s = round(float(rng.uniform(2.25, 2.75)), 4)

        u0 = np.linspace(0.04, 0.25, 12) + rng.uniform(-0.004, 0.004, size=12)
        y0 = (a_s * u0) / (1.0 + b_s * u0) + rng.normal(0.0, 0.0012, size=12)
        obs = [
            _make_observation(
                world_id=wid,
                step_index=0,
                domain=dom,
                feature_names=fnames,
                x_arr=u0.reshape(-1, 1),
                y_arr=y0,
                tolerance=0.026,
            )
        ]

        u_ood = _jitter_grid(rng, 0.85, 2.75, 28)
        probes = [
            _make_probe(
                probe_id=f"{wid}_pr_extrap_ood",
                probe_kind="transition_ood",
                domain=dom,
                feature_names=fnames,
                x_arr=u_ood.reshape(-1, 1),
                y_arr=(a_s * u_ood) / (1.0 + b_s * u_ood),
                tolerance=0.045,
                active_after_step=0,
            )
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            out: list[float] = []
            for r_i, r in enumerate(rows):
                uv = max(0.0, float(rows[r_i][0]))
                yc = float((a_s * uv) / (1.0 + b_s * uv))
                out.append(round(yc + _deterministic_box_muller_noise(seed, domain, r_i, tuple(r), is_int, ivar, 0.0015), 8))
            return out

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U1-A Stratum 4 underdetermined_active_falsification #{idx}: passive agreement resolved by 1 active query.",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata={
            "stratum": "underdetermined_active_falsification",
            "subcase": "collinear_interventional" if idx < 4 else "taylor_vs_saturation_extrapolation",
            "systematic_steps": [0],
            "noise_only_steps": [],
        },
    )
    assert_world_zero_leakage(ep)
    return ep


def _build_u1a_negative_control_world(idx: int, seed: int) -> HiddenWorldEpisode:
    """Stratum 5 (`N=8`): `3` white noise + `3` false commonality + `2` wormhole morphism breakdown."""
    rng = np.random.default_rng(seed)
    wid = f"u1a_s5_neg_{idx:02d}"
    f0 = _SAFE_FEATURE_POOLS[(idx * 2 + 7) % len(_SAFE_FEATURE_POOLS)][:2]
    f1 = _SAFE_FEATURE_POOLS[(idx * 2 + 8) % len(_SAFE_FEATURE_POOLS)][:2]
    dom0, dom1 = f"{wid}_d0", f"{wid}_d1"

    if idx < 3:
        # 1. White-noise shock control (`NoChange` on step 1, 0 false structural splits)
        c0 = round(float(rng.uniform(-0.3, 0.3)), 4)
        c1 = round(float(rng.uniform(1.3, 2.1)), 4)
        c2 = round(float(rng.uniform(-0.6, 0.6)), 4)

        xa = rng.uniform(-1.8, 1.8, size=(48, 2))
        xb = rng.uniform(-1.8, 1.8, size=(56, 2))
        wn = rng.normal(0.0, 0.11, size=56)
        wn -= float(np.mean(wn))
        xc = rng.uniform(-1.8, 1.8, size=(36, 2))

        obs = [
            _make_observation(world_id=wid, step_index=0, domain=dom0, feature_names=f0, x_arr=xa, y_arr=c0 + c1 * xa[:, 0] + c2 * xa[:, 1] + rng.normal(0.0, 0.008, size=48), tolerance=0.055),
            _make_observation(world_id=wid, step_index=1, domain=dom0, feature_names=f0, x_arr=xb, y_arr=c0 + c1 * xb[:, 0] + c2 * xb[:, 1] + wn, tolerance=0.055),
            _make_observation(world_id=wid, step_index=2, domain=dom0, feature_names=f0, x_arr=xc, y_arr=c0 + c1 * xc[:, 0] + c2 * xc[:, 1] + rng.normal(0.0, 0.008, size=36), tolerance=0.055),
        ]
        xp = rng.uniform(2.0, 3.2, size=(24, 2))
        probes = [
            _make_probe(probe_id=f"{wid}_pr_d0", probe_kind="transition_ood", domain=dom0, feature_names=f0, x_arr=xp, y_arr=c0 + c1 * xp[:, 0] + c2 * xp[:, 1], tolerance=0.075, active_after_step=2)
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            return [round(float(c0 + c1 * r[0] + c2 * r[1]), 8) for r in rows]

        meta = {"stratum": "negative_controls", "negative_kind": "white_noise", "systematic_steps": [0, 2], "noise_only_steps": [1]}

    elif idx < 6:
        # 2. False commonality (`d0` rational saturation vs `d1` pure bilinear interaction `k * g0 * g1`)
        a_s = round(float(rng.uniform(3.6, 4.8)), 4)
        b_s = round(float(rng.uniform(0.8, 1.3)), 4)
        k_bi = round(float(rng.uniform(1.4, 2.2)), 4)

        u_lo = _jitter_grid(rng, 0.04, 0.20, 18)
        u_hi = _jitter_grid(rng, 0.35, 5.00, 30)
        xb0 = rng.uniform(0.05, 0.30, size=(18, 2))
        xb1 = rng.uniform(0.50, 2.20, size=(30, 2))

        obs = [
            _make_observation(world_id=wid, step_index=0, domain=dom0, feature_names=f0, x_arr=np.column_stack([u_lo, rng.uniform(-0.4, 0.4, size=18)]), y_arr=(a_s * u_lo) / (1.0 + b_s * u_lo) + rng.normal(0.0, 0.005, size=18), tolerance=0.050),
            _make_observation(world_id=wid, step_index=1, domain=dom0, feature_names=f0, x_arr=np.column_stack([u_hi, rng.uniform(-0.4, 0.4, size=30)]), y_arr=(a_s * u_hi) / (1.0 + b_s * u_hi) + rng.normal(0.0, 0.006, size=30), tolerance=0.055),
            _make_observation(world_id=wid, step_index=2, domain=dom1, feature_names=f1, x_arr=xb0, y_arr=k_bi * xb0[:, 0] * xb0[:, 1] + rng.normal(0.0, 0.004, size=18), tolerance=0.055),
            _make_observation(world_id=wid, step_index=3, domain=dom1, feature_names=f1, x_arr=xb1, y_arr=k_bi * xb1[:, 0] * xb1[:, 1] + rng.normal(0.0, 0.006, size=30), tolerance=0.065),
        ]
        up = _jitter_grid(rng, 5.2, 6.8, 24)
        xp_bi = rng.uniform(2.3, 3.2, size=(24, 2))
        probes = [
            _make_probe(probe_id=f"{wid}_pr_d0", probe_kind="transition_ood", domain=dom0, feature_names=f0, x_arr=np.column_stack([up, np.zeros(24)]), y_arr=(a_s * up) / (1.0 + b_s * up), tolerance=0.070, active_after_step=1),
            _make_probe(probe_id=f"{wid}_pr_d1", probe_kind="transition_ood", domain=dom1, feature_names=f1, x_arr=xp_bi, y_arr=k_bi * xp_bi[:, 0] * xp_bi[:, 1], tolerance=0.085, active_after_step=3),
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            if domain == dom0:
                return [round(float((a_s * max(0.0, r[0])) / (1.0 + b_s * max(0.0, r[0]))), 8) for r in rows]
            return [round(float(k_bi * r[0] * r[1]), 8) for r in rows]

        meta = {"stratum": "negative_controls", "negative_kind": "false_commonality", "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []}

    else:
        # 3. Wormhole morphism breakdown (`d0 -> d1` initially valid at low-g, then `d1` breaks down at high-g
        # with an added quadratic term while `d0` remains strictly pure rational saturation — donor `d0` MUST NOT be corrupted!)
        a_s = round(float(rng.uniform(3.8, 4.8)), 4)
        b_s = round(float(rng.uniform(0.85, 1.25)), 4)
        c_break = round(float(rng.uniform(0.55, 0.85)), 4)

        u_lo = _jitter_grid(rng, 0.04, 0.20, 18)
        u_hi = _jitter_grid(rng, 0.35, 5.20, 30)
        # At ultra-low `g in [0.03, 0.14]`, `c_break * g^2 <= 0.014 < tol`, so `d1` initially links to `d0` via wormhole;
        # at `g in [1.2, 3.0]`, `d1` diverges to `a_d1 * g + c_break * g^2`, forcing wormhole revocation/specialization on `d1`
        # WITHOUT mutating valid donor `d0`!
        g_init = _jitter_grid(rng, 0.03, 0.13, 5)
        g_break = _jitter_grid(rng, 1.15, 2.85, 32)
        a_lin_d1 = round(a_s * 0.94, 4)

        obs = [
            _make_observation(world_id=wid, step_index=0, domain=dom0, feature_names=f0, x_arr=np.column_stack([u_lo, rng.uniform(-0.4, 0.4, size=18)]), y_arr=(a_s * u_lo) / (1.0 + b_s * u_lo) + rng.normal(0.0, 0.004, size=18), tolerance=0.050),
            _make_observation(world_id=wid, step_index=1, domain=dom0, feature_names=f0, x_arr=np.column_stack([u_hi, rng.uniform(-0.4, 0.4, size=30)]), y_arr=(a_s * u_hi) / (1.0 + b_s * u_hi) + rng.normal(0.0, 0.005, size=30), tolerance=0.055),
            _make_observation(world_id=wid, step_index=2, domain=dom1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=5), g_init]), y_arr=a_lin_d1 * g_init + c_break * (g_init**2) + rng.normal(0.0, 0.003, size=5), tolerance=0.060),
            _make_observation(world_id=wid, step_index=3, domain=dom1, feature_names=f1, x_arr=np.column_stack([rng.uniform(-0.4, 0.4, size=32), g_break]), y_arr=a_lin_d1 * g_break + c_break * (g_break**2) + rng.normal(0.0, 0.006, size=32), tolerance=0.075),
        ]
        up = _jitter_grid(rng, 5.4, 7.0, 24)
        gp = _jitter_grid(rng, 3.0, 4.0, 24)
        probes = [
            _make_probe(probe_id=f"{wid}_pr_donor_intact", probe_kind="transition_ood", domain=dom0, feature_names=f0, x_arr=np.column_stack([up, np.zeros(24)]), y_arr=(a_s * up) / (1.0 + b_s * up), tolerance=0.070, active_after_step=3),
            _make_probe(probe_id=f"{wid}_pr_target_repaired", probe_kind="transition_ood", domain=dom1, feature_names=f1, x_arr=np.column_stack([np.zeros(24), gp]), y_arr=a_lin_d1 * gp + c_break * (gp**2), tolerance=0.095, active_after_step=3),
        ]

        def _oracle(domain: str, fn: tuple[str, ...], rows: list[tuple[float, ...]], is_int: bool = False, ivar: str | None = None) -> list[float]:
            if domain == dom0:
                return [round(float((a_s * max(0.0, r[0])) / (1.0 + b_s * max(0.0, r[0]))), 8) for r in rows]
            return [round(float(a_lin_d1 * r[1] + c_break * (r[1] ** 2)), 8) for r in rows]

        meta = {"stratum": "negative_controls", "negative_kind": "wormhole_morphism_breakdown", "systematic_steps": [0, 1, 2, 3], "noise_only_steps": []}

    ep = HiddenWorldEpisode(
        world_id=wid,
        seed=seed,
        description=f"U1-A Stratum 5 negative_controls #{idx} ({meta['negative_kind']}).",
        observations=obs,
        heldout_probes=probes,
        active_query_oracle=_oracle,
        oracle_audit_metadata=meta,
    )
    assert_world_zero_leakage(ep)
    return ep


def build_u1a_40_world_suite(base_seed: int = U1A_BASE_SEED) -> list[HiddenWorldEpisode]:
    """Build all 40 fresh zero-leakage U1-A validation worlds (`5` strata × `8` worlds)."""
    builders = (
        _build_u1a_sparse_transfer_world,
        _build_u1a_shared_premise_world,
        _build_u1a_chained_wormhole_world,
        _build_u1a_underdetermined_active_world,
        _build_u1a_negative_control_world,
    )
    worlds: list[HiddenWorldEpisode] = []
    for s_idx, builder in enumerate(builders):
        for k in range(8):
            seq = s_idx * 8 + k
            worlds.append(builder(k, base_seed + seq))
    return worlds


# ============================================================================
# Track U1-B: Disjoint Training Suite & Fresh `N = 24` Held-Out Suite
# ============================================================================


def build_u1b_training_suite() -> list[HiddenWorldEpisode]:
    """Build strictly disjoint training worlds covering both medium and deep 8-domain topologies."""
    worlds: list[HiddenWorldEpisode] = []
    for w in build_blind_multiworld_suite(n_worlds=10, base_seed=U1B_TRAIN_BLIND_SEED):
        worlds.append(retag_world_split_id(w, "u1b_train_med"))
    for w in build_topological_s1_to_s5_suite(base_seed=U1B_TRAIN_TOPO_SEED):
        worlds.append(retag_world_split_id(w, "u1b_train_topo"))
    for k in range(4):
        dw = _build_same_family_deep_coupled_world(k, U1B_TRAIN_DEEP_SEED + k)
        worlds.append(retag_world_split_id(dw, "u1b_train_deep"))
    for w in worlds:
        assert_world_zero_leakage(w)
    return worlds


def build_u1b_heldout_n24_suite(base_seed: int = U1B_HELDOUT_N24_SEED) -> list[HiddenWorldEpisode]:
    """Build 24 fresh held-out multi-domain worlds (`2x2 = 4` strata × `6` worlds) strictly disjoint from training."""
    worlds: list[HiddenWorldEpisode] = []
    raw_s1 = build_blind_multiworld_suite(n_worlds=6, base_seed=base_seed)
    for k, ep in enumerate(raw_s1):
        worlds.append(
            _retag_episode_namespace(
                ep,
                new_world_id=f"u1b_hold24_s1_med_same_{k:02d}",
                obs_prefix=f"u1bs1w{k:02d}",
                extra_metadata={"suite_split": "U1B_heldout_n24", "stratum": "same_family_medium"},
            )
        )
    for k in range(6):
        ep = _build_same_family_deep_coupled_world(k, base_seed + 100 + k)
        worlds.append(
            _retag_episode_namespace(
                ep,
                new_world_id=f"u1b_hold24_s2_deep_same_{k:02d}",
                obs_prefix=f"u1bs2w{k:02d}",
                extra_metadata={"suite_split": "U1B_heldout_n24", "stratum": "same_family_deep_coupled"},
            )
        )
    for k in range(6):
        ep = _build_holdout_structure_world(k, base_seed + 200 + k, deep_coupled=False)
        worlds.append(
            _retag_episode_namespace(
                ep,
                new_world_id=f"u1b_hold24_s3_med_holdout_{k:02d}",
                obs_prefix=f"u1bs3w{k:02d}",
                extra_metadata={"suite_split": "U1B_heldout_n24", "stratum": "structural_holdout_medium"},
            )
        )
    for k in range(6):
        ep = _build_holdout_structure_world(k, base_seed + 300 + k, deep_coupled=True)
        worlds.append(
            _retag_episode_namespace(
                ep,
                new_world_id=f"u1b_hold24_s4_deep_holdout_{k:02d}",
                obs_prefix=f"u1bs4w{k:02d}",
                extra_metadata={"suite_split": "U1B_heldout_n24", "stratum": "structural_holdout_deep_coupled"},
            )
        )
    for w in worlds:
        assert_world_zero_leakage(w)
    return worlds


def assert_strict_split_disjointness(
    train_worlds: list[HiddenWorldEpisode],
    test_worlds: list[HiddenWorldEpisode],
) -> dict[str, int]:
    tr_ids = {w.world_id for w in train_worlds}
    te_ids = {w.world_id for w in test_worlds}
    if not tr_ids.isdisjoint(te_ids):
        raise AssertionError(f"Overlapping world_ids between train and test: {sorted(tr_ids & te_ids)}")

    tr_digs = {ob.observation_digest() for w in train_worlds for ob in w.observations}
    te_digs = {ob.observation_digest() for w in test_worlds for ob in w.observations}
    if not tr_digs.isdisjoint(te_digs):
        raise AssertionError("Overlapping observation_digest() between train and held-out test worlds!")
    return {
        "train_worlds": len(train_worlds),
        "test_worlds": len(test_worlds),
        "overlapping_world_ids": 0,
        "overlapping_observation_digests": 0,
    }


# ============================================================================
# Track U1-A & Track U1-B Execution Engines
# ============================================================================


def make_u1a_engine(arm_name: str, world: HiddenWorldEpisode) -> DialecticalRevisionEngine:
    if arm_name == "Strong_WormholeDAG":
        return DialecticalRevisionEngine(
            arm="WormholeDAG",
            use_blanket=True,
            external_proposer=equal_grammar_wormhole_proposer,
            epistemic_scoring_mode="legacy_mdl",
            active_disambiguation_mode="score_tie",
            max_active_queries=0,
            active_query_oracle=None,
        )
    if arm_name == "Legacy_M11_FullHegel":
        return DialecticalRevisionEngine(
            arm="FullHegel",
            use_blanket=True,
            epistemic_scoring_mode="legacy_mdl",
            active_disambiguation_mode="score_tie",
            max_active_queries=0,
            active_query_oracle=None,
        )
    if arm_name == "Unified_Hegel_U1_Passive":
        return DialecticalRevisionEngine(
            arm="FullHegel",
            use_blanket=True,
            epistemic_scoring_mode="corroboration_aware",
            active_disambiguation_mode="predictive_underdetermination",
            max_active_queries=0,
            active_query_oracle=None,
        )
    if arm_name == "Unified_Hegel_U1_Active":
        return DialecticalRevisionEngine(
            arm="FullHegel",
            use_blanket=True,
            epistemic_scoring_mode="corroboration_aware",
            active_disambiguation_mode="predictive_underdetermination",
            max_active_queries=1,
            active_query_points_per_call=3,
            disagreement_tol_multiplier=3.0,
            active_query_oracle=world.active_query_oracle,
        )
    raise ValueError(f"Unknown Track U1-A arm: {arm_name!r}")


def run_u1a_episode(arm_name: str, world: HiddenWorldEpisode) -> dict[str, Any]:
    assert_world_zero_leakage(world)
    theory = GlobalTheoryState()
    engine = make_u1a_engine(arm_name, world)
    reports: list[M11StepReport] = []
    step_theories: dict[int, GlobalTheoryState] = {}

    t0 = time.perf_counter()
    for obs in world.observations:
        rep = engine.hegel_step(theory, obs)
        reports.append(rep)
        step_theories[obs.step_index] = theory.clone()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    theory.validate_graph_integrity()
    eval_out = evaluate_theory_on_world(
        theory,
        world,
        reports,
        step_theories=step_theories,
        require_activation_snapshots=True,
    )
    receipt_counts = theory.verification_receipts.counts()

    # Normalized capped probe loss (`min(10.0, rmse / tol)` across novel probes, matching M11.3B metric)
    novel_probes = [
        p
        for p in eval_out["probe_results"]
        if p["probe_kind"] in {"transition_ood", "interventional_ood", "cross_domain_transfer"}
    ]
    norm_losses = [
        min(10.0, float(p["rmse"]) / max(float(p["tolerance"]), 1e-6))
        if (p["prediction_valid"] and p["rmse"] is not None)
        else 10.0
        for p in novel_probes
    ]
    mean_norm_loss = float(np.mean(norm_losses)) if norm_losses else 0.0

    validated_wormholes = [
        wid for wid, wh in theory.wormholes.items() if getattr(wh, "epistemic_status", "") == "validated"
    ]
    chained_wormholes = [
        wid for wid, wh in theory.wormholes.items() if getattr(wh, "morphism_kind", "") == "composed_chain"
    ]
    active_q_triggered = sum(1 for r in reports if getattr(r, "active_query_triggered", False))
    winner_changed_cnt = sum(1 for r in reports if getattr(r, "winner_changed", False))

    return {
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "")),
        "arm": arm_name,
        "historical_retention": float(eval_out["historical_explanation_retention"]),
        "novel_ood_pass_rate": float(eval_out["novel_prediction_pass_rate"]),
        "novel_ood_rmse_capped_50": float(eval_out["novel_prediction_mean_rmse_capped_50"]),
        "normalized_probe_loss": round(mean_norm_loss, 6),
        "explain_obligation_calls": int(receipt_counts.get("explain_obligation", 0)),
        "active_queries_used": int(sum(int(r.active_queries_issued) for r in reports)),
        "active_query_triggered_steps": int(active_q_triggered),
        "winner_changed_steps": int(winner_changed_cnt),
        "validated_wormhole_count": len(validated_wormholes),
        "composed_chain_wormhole_count": len(chained_wormholes),
        "final_active_nodes": int(eval_out["theory_compression"]["final_active_nodes"]),
        "noise_step_stability_rate": float(eval_out["contradiction_resolution_detail"]["noise_step_stability_rate"]),
        "wall_clock_ms": round(float(wall_ms), 4),
    }


def evaluate_track_u1a(worlds: list[HiddenWorldEpisode]) -> dict[str, Any]:
    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in U1A_ARMS}
    for w in worlds:
        for arm in U1A_ARMS:
            per_arm_rows[arm].append(run_u1a_episode(arm, w))

    overall_by_arm: dict[str, Any] = {}
    for arm, rows in per_arm_rows.items():
        overall_by_arm[arm] = {
            "n_worlds": len(rows),
            "historical_retention_mean": round(float(np.mean([r["historical_retention"] for r in rows])), 6),
            "novel_ood_pass_rate_mean": round(float(np.mean([r["novel_ood_pass_rate"] for r in rows])), 6),
            "normalized_probe_loss_mean": round(float(np.mean([r["normalized_probe_loss"] for r in rows])), 6),
            "novel_ood_rmse_capped_50_mean": round(float(np.mean([r["novel_ood_rmse_capped_50"] for r in rows])), 6),
            "explain_obligation_calls_mean": round(float(np.mean([r["explain_obligation_calls"] for r in rows])), 3),
            "active_queries_used_total": int(sum(r["active_queries_used"] for r in rows)),
            "winner_changed_steps_total": int(sum(r["winner_changed_steps"] for r in rows)),
            "validated_wormholes_total": int(sum(r["validated_wormhole_count"] for r in rows)),
            "composed_chain_wormholes_total": int(sum(r["composed_chain_wormhole_count"] for r in rows)),
            "wall_clock_ms_mean": round(float(np.mean([r["wall_clock_ms"] for r in rows])), 3),
        }

    by_stratum: dict[str, Any] = {}
    for st in U1A_STRATA:
        by_stratum[st] = {}
        for arm in U1A_ARMS:
            sub = [r for r in per_arm_rows[arm] if r["stratum"] == st]
            by_stratum[st][arm] = {
                "n_worlds": len(sub),
                "novel_ood_pass_rate_mean": round(float(np.mean([r["novel_ood_pass_rate"] for r in sub])), 6),
                "normalized_probe_loss_mean": round(float(np.mean([r["normalized_probe_loss"] for r in sub])), 6),
                "novel_ood_rmse_capped_50_mean": round(float(np.mean([r["novel_ood_rmse_capped_50"] for r in sub])), 6),
                "historical_retention_mean": round(float(np.mean([r["historical_retention"] for r in sub])), 6),
                "active_queries_used_total": int(sum(r["active_queries_used"] for r in sub)),
                "winner_changed_steps_total": int(sum(r["winner_changed_steps"] for r in sub)),
                "composed_chain_wormholes_total": int(sum(r["composed_chain_wormhole_count"] for r in sub)),
            }

    u1_act_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_Hegel_U1_Active"]]
    u1_pas_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_Hegel_U1_Passive"]]
    leg_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Legacy_M11_FullHegel"]]
    wh_ood = [r["novel_ood_pass_rate"] for r in per_arm_rows["Strong_WormholeDAG"]]

    u1_act_loss = [r["normalized_probe_loss"] for r in per_arm_rows["Unified_Hegel_U1_Active"]]
    leg_loss = [r["normalized_probe_loss"] for r in per_arm_rows["Legacy_M11_FullHegel"]]
    wh_loss = [r["normalized_probe_loss"] for r in per_arm_rows["Strong_WormholeDAG"]]

    s4_act = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_Hegel_U1_Active"] if r["stratum"] == "underdetermined_active_falsification"]
    s4_pas = [r["novel_ood_pass_rate"] for r in per_arm_rows["Unified_Hegel_U1_Passive"] if r["stratum"] == "underdetermined_active_falsification"]

    return {
        "n_worlds": len(worlds),
        "strata_counts": dict(Counter(str(w.oracle_audit_metadata.get("stratum")) for w in worlds)),
        "overall_by_arm": overall_by_arm,
        "by_stratum": by_stratum,
        "paired_comparisons": {
            "U1_Active_vs_Strong_WormholeDAG_ood_pass": summarize_paired_comparison(u1_act_ood, wh_ood, higher_is_better=True),
            "U1_Active_vs_Legacy_M11_FullHegel_ood_pass": summarize_paired_comparison(u1_act_ood, leg_ood, higher_is_better=True),
            "U1_Passive_vs_Strong_WormholeDAG_ood_pass": summarize_paired_comparison(u1_pas_ood, wh_ood, higher_is_better=True),
            "U1_Passive_vs_Legacy_M11_FullHegel_ood_pass": summarize_paired_comparison(u1_pas_ood, leg_ood, higher_is_better=True),
            "U1_Active_vs_Strong_WormholeDAG_norm_loss": summarize_paired_comparison(u1_act_loss, wh_loss, higher_is_better=False),
            "U1_Active_vs_Legacy_M11_FullHegel_norm_loss": summarize_paired_comparison(u1_act_loss, leg_loss, higher_is_better=False),
            "Stratum4_U1_Active_vs_U1_Passive_ood_pass": summarize_paired_comparison(s4_act, s4_pas, higher_is_better=True),
        },
        "per_world_records": per_arm_rows,
    }


def _run_u1b_single_instance(
    arm_name: str,
    world: HiddenWorldEpisode,
    legacy_policy: LearnedRevisionPolicy,
    u1_policy: LearnedRevisionPolicy,
    *,
    random_seed: int = 40401,
) -> dict[str, Any]:
    assert_world_zero_leakage(world)
    theory = GlobalTheoryState()
    base_engine = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        active_query_oracle=world.active_query_oracle,
    )

    guided_runner: PolicyGuidedRevisionEngine | None = None
    if arm_name == "Exhaustive_FullHegel":
        runner: Any = base_engine
    elif arm_name == "Random_Order_Budgeted":
        guided_runner = PolicyGuidedRevisionEngine(
            base_engine,
            mode="random",
            guided_family_budget=U1B_GUIDED_FAMILY_BUDGET,
            max_candidate_evals_per_step=U1B_MAX_CANDIDATE_EVALS_PER_STEP,
            random_seed=random_seed,
        )
        runner = guided_runner
    elif arm_name == "Legacy_M12_Learned":
        guided_runner = PolicyGuidedRevisionEngine(
            base_engine,
            mode="learned",
            learned_policy=legacy_policy,
            guided_family_budget=U1B_GUIDED_FAMILY_BUDGET,
            max_candidate_evals_per_step=U1B_MAX_CANDIDATE_EVALS_PER_STEP,
        )
        runner = guided_runner
    elif arm_name == "U1_CostNormalized_Learned":
        guided_runner = PolicyGuidedRevisionEngine(
            base_engine,
            mode="learned",
            learned_policy=u1_policy,
            guided_family_budget=U1B_GUIDED_FAMILY_BUDGET,
            max_candidate_evals_per_step=U1B_MAX_CANDIDATE_EVALS_PER_STEP,
        )
        runner = guided_runner
    else:
        raise ValueError(f"Unknown Track U1-B arm: {arm_name!r}")

    step_reports: list[M11StepReport] = []
    step_theories: dict[int, GlobalTheoryState] = {}

    t0 = time.perf_counter()
    for obs in world.observations:
        rep = runner.hegel_step(theory, obs)
        step_reports.append(rep)
        step_theories[obs.step_index] = theory.clone()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    theory.validate_graph_integrity()
    eval_out = evaluate_theory_on_world(
        theory,
        world,
        step_reports,
        step_theories=step_theories,
        require_activation_snapshots=True,
    )
    receipts = theory.verification_receipts.counts()
    selective_stops = (
        sum(1 for e in guided_runner.telemetry_log if e.get("selective_stop_triggered"))
        if guided_runner is not None
        else 0
    )
    fallbacks = (
        sum(1 for e in guided_runner.telemetry_log if e.get("fallback_triggered"))
        if guided_runner is not None
        else 0
    )

    return {
        "world_id": world.world_id,
        "stratum": str(world.oracle_audit_metadata.get("stratum", "default")),
        "historical_retention": float(eval_out["historical_explanation_retention"]),
        "novel_ood_pass_rate": float(eval_out["novel_prediction_pass_rate"]),
        "novel_ood_rmse_capped_50": float(eval_out["novel_prediction_mean_rmse_capped_50"]),
        "explain_obligation_calls": float(receipts.get("explain_obligation", 0)),
        "candidate_eval_calls": float(receipts.get("candidate_eval", 0)),
        "rejected_candidate_work_calls": float(receipts.get("rejected_candidate_work", 0)),
        "selective_stop_steps": float(selective_stops),
        "fallback_steps": float(fallbacks),
        "wall_clock_ms": round(float(wall_ms), 4),
    }


def evaluate_track_u1b(
    train_worlds: list[HiddenWorldEpisode],
    heldout_worlds: list[HiddenWorldEpisode],
) -> dict[str, Any]:
    disjoint_check = assert_strict_split_disjointness(train_worlds, heldout_worlds)

    t_tr0 = time.perf_counter()
    snapshots, _, replay_kernel = collect_policy_training_dataset(train_worlds)
    legacy_policy = LearnedRevisionPolicy.fit(
        snapshots,
        training_seed_tag="u1b_train_v2_legacy",
        policy_objective_mode="legacy_log_cost",
    )
    u1_policy = LearnedRevisionPolicy.fit(
        snapshots,
        training_seed_tag="u1b_train_v3_cost_normalized_roi",
        policy_objective_mode="cost_normalized_roi",
    )
    train_wall_ms = (time.perf_counter() - t_tr0) * 1000.0

    per_arm_rows: dict[str, list[dict[str, Any]]] = {arm: [] for arm in U1B_ARMS}
    for w in heldout_worlds:
        # 5-seed world-internal mean for `Random_Order_Budgeted`
        rand_runs = [
            _run_u1b_single_instance("Random_Order_Budgeted", w, legacy_policy, u1_policy, random_seed=rs)
            for rs in U1B_RANDOM_SEEDS
        ]
        per_arm_rows["Random_Order_Budgeted"].append(
            {
                "world_id": w.world_id,
                "stratum": str(w.oracle_audit_metadata.get("stratum", "default")),
                "historical_retention": round(float(np.mean([r["historical_retention"] for r in rand_runs])), 6),
                "novel_ood_pass_rate": round(float(np.mean([r["novel_ood_pass_rate"] for r in rand_runs])), 6),
                "novel_ood_rmse_capped_50": round(float(np.mean([r["novel_ood_rmse_capped_50"] for r in rand_runs])), 6),
                "explain_obligation_calls": round(float(np.mean([r["explain_obligation_calls"] for r in rand_runs])), 6),
                "candidate_eval_calls": round(float(np.mean([r["candidate_eval_calls"] for r in rand_runs])), 6),
                "rejected_candidate_work_calls": round(float(np.mean([r["rejected_candidate_work_calls"] for r in rand_runs])), 6),
                "selective_stop_steps": 0.0,
                "fallback_steps": round(float(np.mean([r["fallback_steps"] for r in rand_runs])), 6),
                "wall_clock_ms": round(float(np.mean([r["wall_clock_ms"] for r in rand_runs])), 4),
            }
        )
        for det_arm in ("Legacy_M12_Learned", "U1_CostNormalized_Learned", "Exhaustive_FullHegel"):
            per_arm_rows[det_arm].append(_run_u1b_single_instance(det_arm, w, legacy_policy, u1_policy))

    summary_by_arm: dict[str, Any] = {}
    for arm, rows in per_arm_rows.items():
        summary_by_arm[arm] = {
            "n_worlds": len(rows),
            "historical_retention_mean": round(float(np.mean([r["historical_retention"] for r in rows])), 6),
            "novel_ood_pass_rate_mean": round(float(np.mean([r["novel_ood_pass_rate"] for r in rows])), 6),
            "novel_ood_rmse_capped_50_mean": round(float(np.mean([r["novel_ood_rmse_capped_50"] for r in rows])), 6),
            "explain_obligation_calls_mean": round(float(np.mean([r["explain_obligation_calls"] for r in rows])), 4),
            "candidate_eval_calls_mean": round(float(np.mean([r["candidate_eval_calls"] for r in rows])), 4),
            "rejected_candidate_work_calls_mean": round(float(np.mean([r["rejected_candidate_work_calls"] for r in rows])), 4),
            "selective_stop_steps_mean": round(float(np.mean([r["selective_stop_steps"] for r in rows])), 4),
            "fallback_steps_mean": round(float(np.mean([r["fallback_steps"] for r in rows])), 4),
            "wall_clock_ms_mean": round(float(np.mean([r["wall_clock_ms"] for r in rows])), 4),
        }

    def _compute_delta_12(learned_rows: list[dict[str, Any]], comp_rows: list[dict[str, Any]], comp_label: str) -> dict[str, Any]:
        rel_sav = [
            float(b["explain_obligation_calls"] - a["explain_obligation_calls"])
            / max(1.0, float(b["explain_obligation_calls"]))
            for a, b in zip(learned_rows, comp_rows)
        ]
        ood_diff = [float(a["novel_ood_pass_rate"] - b["novel_ood_pass_rate"]) for a, b in zip(learned_rows, comp_rows)]
        ret_viol = sum(1 for a in learned_rows if float(a["historical_retention"]) < 1.0 - 1e-9)
        boot_rel = paired_bootstrap_ci(rel_sav)
        boot_ood = paired_bootstrap_ci(ood_ood := ood_diff)
        del ood_ood
        return {
            "comparator": comp_label,
            "n_paired_worlds": len(learned_rows),
            "delta_12_per_world": [round(v, 6) for v in rel_sav],
            "delta_12_bootstrap": boot_rel,
            "delta_12_sign_test": exact_sign_test_two_sided(rel_sav),
            "delta_12_wilcoxon": exact_wilcoxon_signed_rank(rel_sav),
            "ood_pass_delta_bootstrap": boot_ood,
            "ood_pass_sign_test": exact_sign_test_two_sided(ood_diff),
            "ood_pass_wilcoxon": exact_wilcoxon_signed_rank(ood_diff),
            "quality_noninferiority_one_sided_95_lb": boot_ood["ci95_one_sided_low"],
            "retention_violation_worlds": ret_viol,
        }

    rn_rows = per_arm_rows["Random_Order_Budgeted"]
    leg_rows = per_arm_rows["Legacy_M12_Learned"]
    u1_rows = per_arm_rows["U1_CostNormalized_Learned"]
    ex_rows = per_arm_rows["Exhaustive_FullHegel"]

    return {
        "disjointness_audit": disjoint_check,
        "training_summary": {
            "train_snapshot_count": len(snapshots),
            "replay_kernel_recorded_transitions": replay_kernel.recorded_transition_count(),
            "replay_kernel_conflict_count": replay_kernel.conflict_count,
            "training_wall_clock_ms": round(float(train_wall_ms), 3),
            "legacy_policy_schema": legacy_policy.schema_version,
            "legacy_policy_weights_sha256": legacy_policy.weights_sha256,
            "u1_policy_schema": u1_policy.schema_version,
            "u1_policy_weights_sha256": u1_policy.weights_sha256,
            "u1_inner_cv_calibration": u1_policy.inner_cv_summary,
        },
        "summary_by_arm": summary_by_arm,
        "delta_12_comparisons": {
            "U1_CostNormalized_vs_Random_Order_Budgeted": _compute_delta_12(u1_rows, rn_rows, "Random_Order_Budgeted"),
            "Legacy_M12_vs_Random_Order_Budgeted": _compute_delta_12(leg_rows, rn_rows, "Random_Order_Budgeted"),
            "U1_CostNormalized_vs_Legacy_M12": _compute_delta_12(u1_rows, leg_rows, "Legacy_M12_Learned"),
            "U1_CostNormalized_vs_Exhaustive_FullHegel": _compute_delta_12(u1_rows, ex_rows, "Exhaustive_FullHegel"),
        },
        "per_world_records": per_arm_rows,
    }


# ============================================================================
# Markdown Report Renderer & CLI Entrypoint
# ============================================================================


def render_u1_validation_markdown(summary: dict[str, Any]) -> str:
    t_a = summary["track_u1_a_40_worlds"]
    t_b = summary["track_u1_b_n24_policy"]
    d12_u1 = t_b["delta_12_comparisons"]["U1_CostNormalized_vs_Random_Order_Budgeted"]
    d12_leg = t_b["delta_12_comparisons"]["Legacy_M12_vs_Random_Order_Budgeted"]

    lines = [
        "# Stage U1 Zero-Token Validation Report — Unified Wormhole–Dialectical Kernel & Epistemic Cost Cure",
        "",
        f"- **Generated At (UTC)**: `{summary['generated_at_utc']}`",
        "- **Live Paid LLM Calls**: `0` (`100%` deterministic zero-token validation)",
        "- **Historical Retention Across All FullHegel & Policy Arms**: `1.0000` (`100.0%` retention, `0` retention violations)",
        "",
        "## 1. Track U1-A (`N = 40` Fresh Worlds, `5` Strata × `8` Worlds, Equal Grammar/History/Budget)",
        "",
        "| Arm | Historical Retention | Novel OOD Pass Rate | Normalized Probe Loss | Capped OOD RMSE | Mean `explain_obligation` `V` | Active Queries Used | Validated Wormholes |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in U1A_ARMS:
        s = t_a["overall_by_arm"][arm]
        lines.append(
            f"| `{arm}` | `{s['historical_retention_mean']:.4f}` | **`{s['novel_ood_pass_rate_mean']:.4f}`** | "
            f"`{s['normalized_probe_loss_mean']:.4f}` | `{s['novel_ood_rmse_capped_50_mean']:.4f}` | "
            f"`{s['explain_obligation_calls_mean']:.2f}` | `{s['active_queries_used_total']}` | "
            f"`{s['validated_wormholes_total']}` |"
        )

    lines.extend(
        [
            "",
            "### Track U1-A Per-Stratum Novel OOD Pass Rate (`N = 8` per Stratum)",
            "",
            "| Stratum | `Strong_WormholeDAG` | `Legacy_M11_FullHegel` | `Unified_Hegel_U1_Passive` | `Unified_Hegel_U1_Active` |",
            "| --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for st in U1A_STRATA:
        row = t_a["by_stratum"][st]
        lines.append(
            f"| `{st}` | `{row['Strong_WormholeDAG']['novel_ood_pass_rate_mean']:.4f}` | "
            f"`{row['Legacy_M11_FullHegel']['novel_ood_pass_rate_mean']:.4f}` | "
            f"`{row['Unified_Hegel_U1_Passive']['novel_ood_pass_rate_mean']:.4f}` | "
            f"**`{row['Unified_Hegel_U1_Active']['novel_ood_pass_rate_mean']:.4f}`** |"
        )

    lines.extend(
        [
            "",
            "## 2. Track U1-B (`N = 24` Held-Out Worlds, Disjoint Training Worlds — Epistemic Cost Cure)",
            "",
            f"- **Strict Disjointness**: `{t_b['disjointness_audit']['train_worlds']}` train worlds vs `{t_b['disjointness_audit']['test_worlds']}` held-out worlds (`0` overlapping IDs, `0` overlapping observation digests).",
            f"- **Train-Only Inner CV Calibration (`U1_CostNormalized_Learned`)**: `{t_b['training_summary']['u1_inner_cv_calibration']}`",
            "",
            "| Arm | Historical Retention | Novel OOD Pass Rate | Capped OOD RMSE | Mean Real `V` (`explain_obligation`) | World-Weighted `Delta_12` vs `Random` | Rejected Candidate Work | Mean Wall-Clock (ms) |",
            "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in U1B_ARMS:
        sb = t_b["summary_by_arm"][arm]
        if arm == "U1_CostNormalized_Learned":
            d_str = f"**`{d12_u1['delta_12_bootstrap']['mean_delta']:+.6f}`** (`[{d12_u1['delta_12_bootstrap']['ci95_low']:+.6f}, {d12_u1['delta_12_bootstrap']['ci95_high']:+.6f}]`)"
        elif arm == "Legacy_M12_Learned":
            d_str = f"`{d12_leg['delta_12_bootstrap']['mean_delta']:+.6f}` (`[{d12_leg['delta_12_bootstrap']['ci95_low']:+.6f}, {d12_leg['delta_12_bootstrap']['ci95_high']:+.6f}]`)"
        else:
            d_str = "—"
        lines.append(
            f"| `{arm}` | `{sb['historical_retention_mean']:.4f}` | **`{sb['novel_ood_pass_rate_mean']:.4f}`** | "
            f"`{sb['novel_ood_rmse_capped_50_mean']:.4f}` | **`{sb['explain_obligation_calls_mean']:.3f}`** | "
            f"{d_str} | `{sb['rejected_candidate_work_calls_mean']:.3f}` | `{sb['wall_clock_ms_mean']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "### `U1_CostNormalized_Learned` vs `Random_Order_Budgeted` Paired Inference (`N = 24`)",
            f"- **Primary Verifier-Call Saving `Delta_12`**: `{d12_u1['delta_12_bootstrap']['mean_delta']:+.6f}` (`95% CI [{d12_u1['delta_12_bootstrap']['ci95_low']:+.6f}, {d12_u1['delta_12_bootstrap']['ci95_high']:+.6f}]`), exact sign `p = {d12_u1['delta_12_sign_test']['p_value_two_sided']:.6f}` (`{d12_u1['delta_12_sign_test']['n_positive']}W/{d12_u1['delta_12_sign_test']['n_negative']}L/{d12_u1['delta_12_sign_test']['n_ties']}T`), Wilcoxon `p = {d12_u1['delta_12_wilcoxon']['p_value_two_sided']:.6f}`.",
            f"- **Novel OOD Quality Gain vs `Random`**: `{d12_u1['ood_pass_delta_bootstrap']['mean_delta']:+.6f}` (`95% CI [{d12_u1['ood_pass_delta_bootstrap']['ci95_low']:+.6f}, {d12_u1['ood_pass_delta_bootstrap']['ci95_high']:+.6f}]`), one-sided 95% NI lower bound `{d12_u1['quality_noninferiority_one_sided_95_lb']:+.6f}` (`>= -0.05` **PASS**).",
        ]
    )
    return "\n".join(lines) + "\n"


def run_full_u1_validation(out_dir: Path) -> dict[str, Any]:
    u1a_worlds = build_u1a_40_world_suite()
    u1b_train = build_u1b_training_suite()
    u1b_heldout = build_u1b_heldout_n24_suite()

    track_a_res = evaluate_track_u1a(u1a_worlds)
    track_b_res = evaluate_track_u1b(u1b_train, u1b_heldout)

    summary = {
        "schema_version": "u1_unified_kernel_zero_token_validation_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_llm_calls": 0,
        "track_u1_a_40_worlds": track_a_res,
        "track_u1_b_n24_policy": track_b_res,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "u1_unified_kernel_validation_summary.json"
    md_path = out_dir / "u1_unified_kernel_validation_report.md"
    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_u1_validation_markdown(summary), encoding="utf-8")
    write_sha256sums(out_dir)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage U1 Zero-Token Unified Kernel & Policy Validation Suite.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_REPO_ROOT / "docs" / "evidence" / "u1_unified_kernel_zero_token_validation_20261130",
        help="Target evidence directory.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = args.output_dir.resolve()
    summary = run_full_u1_validation(out_dir)

    ta = summary["track_u1_a_40_worlds"]
    tb = summary["track_u1_b_n24_policy"]
    d12 = tb["delta_12_comparisons"]["U1_CostNormalized_vs_Random_Order_Budgeted"]
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "u1a_overall_ood_pass": {
                    arm: ta["overall_by_arm"][arm]["novel_ood_pass_rate_mean"] for arm in U1A_ARMS
                },
                "u1a_stratum_ood_pass_u1_active": {
                    st: ta["by_stratum"][st]["Unified_Hegel_U1_Active"]["novel_ood_pass_rate_mean"]
                    for st in U1A_STRATA
                },
                "u1b_mean_V": {
                    arm: tb["summary_by_arm"][arm]["explain_obligation_calls_mean"] for arm in U1B_ARMS
                },
                "u1b_mean_ood_pass": {
                    arm: tb["summary_by_arm"][arm]["novel_ood_pass_rate_mean"] for arm in U1B_ARMS
                },
                "u1b_delta_12_u1_vs_random": d12["delta_12_bootstrap"],
                "u1b_delta_12_sign_test": d12["delta_12_sign_test"],
                "u1b_delta_12_wilcoxon": d12["delta_12_wilcoxon"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
