"""Gate 1.5: ALDD-v2.1 Mechanism Kill-Screen, Fair Controls & Fresh Qualification Suite.

Closes all Round-2 Triple Audit findings (Codex + GPT-6 Pro max + GPT-6.2 xhigh):
  - Core ALDD (`ALDD_DAG`, `ALDD_Tree`, `ALDD_DAG_RoleReserved`, `ALDD_DAG_LCAComputeOnly`)
    runs strictly exact outer predictive aggregation over exact full-joint linear-Gaussian
    graph nodes (ZERO moment-matched refit inside core ALDD!).
  - True `K2_IndependentFlatReplay` independently fits posteriors and predicts from flat
    storage given ONLY structural events + shared EvidenceLedger (`<= 1e-10` verified!).
  - Unified structured cost vector `(c_bf, c_fit, c_pred, c_graph, c_proof, c_query, wall_ms)`
    across EVERY comparator; candidate-independent fits cached ONCE per query step.
  - Exact `K5_ExactMatchedRandomStrip` replaying ALDD's exact anchors, birth steps, and
    stripped-group cardinalities, randomizing ONLY which groups are stripped.
  - Clean orthogonal `2x2` (`M00/M01/M10/M11`) reporting exact paired factorial interaction
    Delta_int = (M11 - M10) - (M01 - M00) with 95% CI and exact `t.sf` p-values.
  - Permutation-invariant `K4_CompleteMask_BMA` (`rho(I) = (1-rho_0)/(2^G-1)`).
  - Fixed `W5` strictly identical shared source prefix paired counterfactual twins + margin delta;
    fixed `W7` Known-Mask Oracle (C borrows {0,1} from A and {4,5} from B!);
    fixed `W4` with B/C branch revisits (`A->B->A->C->B->C`);
    added `W2b_IndependentHomonym`;
    randomized `W6` multi-world scopes with live post-revocation authorization + `Flat_HashSet` O(1).
  - Completely rebuilt zero-leakage `W8` (`W8a_ShuffledJoint`, `W8b_UnbiasedJoint`, plus
    `W8_SymbolicDominant` & `W8_StatisticalResidual`), zero hidden `fam` auth, zero hardcoded
    `{4,5}` strip, `NoLearn_C0_OriginalOrder` & `NoLearn_C0_RandomOrder`, unified online Root
    across ALL arms, matched persistent **`K7b_FlatConceptIndexedModelBank`**, and an isolated
    held-out evaluation pool for fair cross-method predictive log-loss!
  - Exports BOTH aggregate summary statistics (`scipy.stats.t.sf`) AND full `per_seed_raw` records!
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from hegel_machine.cognition.aldd_v2_kernel import (
    ALDDGraph,
    BirthTimeSpecialistAggregator,
    CanonicalPredicate,
    EvidenceLedger,
    EvidenceRecord,
    FlatDynamicScopedBank,
    MinimalLaminarCover,
    ProofCarryingAuthStore,
    ProofCertificate,
    bernoulli_log_loss,
    exact_predictive_group_bf,
    fit_deduplicated_gaussian_posterior,
    gaussian_mixture_moments,
    gaussian_nll,
    sequential_group_strip_bf,
)

GROUP_DIMS: Tuple[int, ...] = (2, 2, 2, 2, 2, 2)  # G=6, d=12
N_GROUPS: int = len(GROUP_DIMS)
TOTAL_DIM: int = sum(GROUP_DIMS)
GROUP_SLICES: Tuple[slice, ...] = tuple(
    slice(2 * g, 2 * g + 2) for g in range(N_GROUPS)
)
ROLE_BUDGETS_DEFAULT: Dict[str, float] = {"leaf": 0.70, "lca": 0.30}
W5_NI_MARGIN_NLL: float = 0.15  # Pre-registered noninferiority margin (nats) for W5 Root fallback


def _new_cost() -> Dict[str, float]:
    return {
        "c_bf": 0.0,
        "c_fit": 0.0,
        "c_pred": 0.0,
        "c_graph": 0.0,
        "c_proof": 0.0,
        "c_query": 0.0,
        "wall_ms": 0.0,
    }


def _paired_t_stats(diffs: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        val = float(arr[0]) if n == 1 else 0.0
        return {
            "n": n, "mean": val, "sd": 0.0, "se": 0.0,
            "ci95_low": val, "ci95_high": val, "t_stat": 0.0,
            "p_two_sided": 1.0 if abs(val) <= 1e-12 else 0.0,
            "p_one_sided_lt0": 0.5, "p_one_sided_gt0": 0.5,
            "wins_lower": int(val < -1e-12), "wins_higher": int(val > 1e-12),
            "ties": int(abs(val) <= 1e-12),
        }
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    t_stat = mean / se if se != 0.0 else 0.0
    try:
        from scipy.stats import t as t_dist  # type: ignore
        t_crit = float(t_dist.ppf(0.975, df=n - 1))
        if se != 0.0:
            # Exact survival function prevents 1 - CDF underflow to 0.0!
            p_two = float(2.0 * t_dist.sf(abs(t_stat), df=n - 1))
            p_lt0 = float(t_dist.sf(-t_stat, df=n - 1))
            p_gt0 = float(t_dist.sf(t_stat, df=n - 1))
        else:
            p_two = 1.0 if mean == 0.0 else 0.0
            p_lt0 = 0.5 if mean == 0.0 else float(mean > 0.0)
            p_gt0 = 0.5 if mean == 0.0 else float(mean < 0.0)
    except Exception:
        t_crit = 2.040 if n == 32 else (2.131 if n == 16 else 1.96)
        p_two = p_lt0 = p_gt0 = float("nan")
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": mean - t_crit * se,
        "ci95_high": mean + t_crit * se,
        "t_stat": t_stat,
        "p_two_sided": p_two,
        "p_one_sided_lt0": p_lt0,
        "p_one_sided_gt0": p_gt0,
        "wins_lower": int(np.sum(arr < -1e-12)),
        "wins_higher": int(np.sum(arr > 1e-12)),
        "ties": int(np.sum(np.abs(arr) <= 1e-12)),
    }


def _finite_prediction(value: float) -> float:
    if not math.isfinite(value):
        raise FloatingPointError(f"Non-finite kill-screen prediction: {value}")
    return value


def _max_parity_difference(previous: float, structured: float, flat: float) -> float:
    return max(previous, _finite_prediction(abs(structured - flat)))


def _fit_ridge_from_xy(
    xs: np.ndarray, ys: np.ndarray, prior_mu: np.ndarray, prior_prec: np.ndarray, sigma2: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    d = prior_mu.shape[0]
    if xs.shape[0] == 0:
        cov = np.linalg.solve(0.5 * (prior_prec + prior_prec.T), np.eye(d, dtype=np.float64))
        return prior_mu.copy(), 0.5 * (cov + cov.T)
    inv_s2 = 1.0 / sigma2
    prec = prior_prec + inv_s2 * (xs.T @ xs)
    prec = 0.5 * (prec + prec.T)
    rhs = prior_prec @ prior_mu + inv_s2 * (xs.T @ ys)
    cov = np.linalg.solve(prec, np.eye(d, dtype=np.float64))
    cov = 0.5 * (cov + cov.T)
    return cov @ rhs, cov


def _pred_gauss(mu: np.ndarray, cov: np.ndarray, x: np.ndarray, sigma2: float) -> Tuple[float, float]:
    m = float(x @ mu)
    v = float(sigma2 + x @ cov @ x)
    return _finite_prediction(m), max(1e-6, _finite_prediction(v))


def _probit_from_gauss(mu: np.ndarray, cov: np.ndarray, x: np.ndarray, probit_scale: float = 1.0) -> float:
    m, v = _pred_gauss(mu, cov, x, probit_scale**2)
    z = m / math.sqrt(max(1e-12, v))
    p = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    return min(1.0 - 1e-9, max(1e-9, p))


def _fit_group_selective_eb_prior(
    m_s: np.ndarray,
    V_s: np.ndarray,
    xs_cur: np.ndarray,
    ys_cur: np.ndarray,
    *,
    tau_0: float = 0.25,
    sigma2: float = 0.25,
    gamma: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, FrozenSet[int], int]:
    """Causal block-factorized empirical-Bayes selective specialist (used ONLY in K1 / K6 / M01-EB)."""
    d = m_s.shape[0]
    if xs_cur.shape[0] == 0:
        mu, cov = _fit_ridge_from_xy(
            xs_cur, ys_cur, m_s, np.linalg.solve(V_s + 0.02 * np.eye(d), np.eye(d)), sigma2=sigma2
        )
        return mu, cov, frozenset(range(N_GROUPS)), 0
    stripped, bfs, ops_bf = sequential_group_strip_bf(
        m_s, V_s, range(N_GROUPS), GROUP_SLICES, xs_cur, ys_cur,
        tau_0=tau_0, sigma2=sigma2, gamma=gamma, shared_extra_var=0.02,
    )
    prior_mu = np.zeros(d)
    prior_prec = tau_0 * np.eye(d)
    for g in range(N_GROUPS):
        sl = GROUP_SLICES[g]
        if g in stripped:
            continue
        p_share = 1.0 - bfs[g].prob_local
        cov_sh = V_s[sl, sl] + 0.02 * np.eye(2)
        cov_lo = (1.0 / tau_0) * np.eye(2)
        mu_g, cov_g = gaussian_mixture_moments(
            [p_share, 1.0 - p_share], [m_s[sl], np.zeros(2)], [cov_sh, cov_lo]
        )
        prior_mu[sl] = mu_g
        prior_prec[sl, sl] = np.linalg.solve(0.5 * (cov_g + cov_g.T), np.eye(2))
    mu, cov = _fit_ridge_from_xy(xs_cur, ys_cur, prior_mu, prior_prec, sigma2=sigma2)
    return mu, cov, frozenset(set(range(N_GROUPS)) - stripped), ops_bf


def _prior_from_full_cov_mask(
    src_mu: np.ndarray,
    src_cov: np.ndarray,
    mask: FrozenSet[int],
    tau_0: float,
    shared_extra_var: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact prior preserving full off-diagonal cross-group covariance on `mask`!"""
    pmu = np.zeros(TOTAL_DIM, dtype=np.float64)
    pcov = (1.0 / tau_0) * np.eye(TOTAL_DIM, dtype=np.float64)
    if mask:
        idx = []
        for g in sorted(mask):
            sl = GROUP_SLICES[g]
            idx.extend(range(sl.start, sl.stop))
        idx_arr = np.asarray(idx, dtype=np.int64)
        pmu[idx_arr] = src_mu[idx_arr]
        sub = src_cov[np.ix_(idx_arr, idx_arr)] + shared_extra_var * np.eye(idx_arr.size, dtype=np.float64)
        pcov[np.ix_(idx_arr, idx_arr)] = 0.5 * (sub + sub.T)
    pcov = 0.5 * (pcov + pcov.T)
    pprec = np.linalg.solve(pcov, np.eye(TOTAL_DIM, dtype=np.float64))
    pprec = 0.5 * (pprec + pprec.T)
    return pmu, pprec


@dataclass
class PhaseSpec:
    phase_id: str
    domain_id: str
    beta: np.ndarray
    true_shared_with_origin: FrozenSet[int]
    n_steps: int
    sigma2: float = 0.25
    is_revisit: bool = False
    # Exact oracle parent-group mapping for multi-parent worlds like W7: {source_domain_id: shared_groups}
    oracle_source_masks: Optional[Dict[str, FrozenSet[int]]] = None


def build_world_phases(world_name: str, seed: int) -> List[PhaseSpec]:
    rng = np.random.default_rng(seed)

    def _rand_vec(scale: float = 1.5) -> np.ndarray:
        return rng.normal(0.0, scale, size=TOTAL_DIM)

    if world_name == "W0_StationarySparseNull":
        b0 = _rand_vec(1.2)
        return [
            PhaseSpec("p0_src", "D0", b0.copy(), frozenset(range(6)), n_steps=20, sigma2=0.35),
            PhaseSpec("p1_null1", "D0", b0.copy(), frozenset(range(6)), n_steps=12, sigma2=0.35),
            PhaseSpec("p2_null2", "D0", b0.copy(), frozenset(range(6)), n_steps=12, sigma2=0.35),
        ]

    if world_name == "W1_CreamStripping":
        b_ice = _rand_vec(1.6)
        b_sun = b_ice.copy()
        for g in (3, 4):
            b_sun[GROUP_SLICES[g]] = -b_ice[GROUP_SLICES[g]] + rng.normal(0.0, 0.5, size=2)
        b_shoe = b_sun.copy()
        b_shoe[GROUP_SLICES[2]] = -b_ice[GROUP_SLICES[2]] + rng.normal(0.0, 0.5, size=2)
        b_shoe[GROUP_SLICES[4]] = rng.normal(0.0, 1.8, size=2)
        return [
            PhaseSpec("p0_ice", "ice_cream", b_ice, frozenset(range(6)), n_steps=24),
            PhaseSpec("p1_sun", "sun_cream", b_sun, frozenset({0, 1, 2, 5}), n_steps=20),
            PhaseSpec("p2_shoe", "shoe_cream", b_shoe, frozenset({0, 1, 5}), n_steps=20),
            PhaseSpec("p3_ice_rev", "ice_cream", b_ice, frozenset(range(6)), n_steps=16, is_revisit=True),
            PhaseSpec("p4_sun_rev", "sun_cream", b_sun, frozenset({0, 1, 2, 5}), n_steps=16, is_revisit=True),
        ]

    if world_name == "W2_PivotExpansion_TrueVsSpurious":
        b_orig = _rand_vec(1.5)
        b_pivot_true = b_orig.copy()
        for g in (4, 5):
            b_pivot_true[GROUP_SLICES[g]] = -b_orig[GROUP_SLICES[g]]
        b_homonym = -b_orig + rng.normal(0.0, 0.8, size=TOTAL_DIM)
        return [
            PhaseSpec("p0_orig", "pivot_strategic", b_orig, frozenset(range(6)), n_steps=24),
            PhaseSpec("p1_true_pivot", "pivot_fulcrum", b_pivot_true, frozenset({0, 1, 2, 3}), n_steps=20),
            PhaseSpec("p2_spurious_homonym", "homonym_antipodal", b_homonym, frozenset(), n_steps=18),
        ]

    if world_name == "W2b_IndependentHomonym":
        b_orig = _rand_vec(1.5)
        b_pivot_true = b_orig.copy()
        for g in (4, 5):
            b_pivot_true[GROUP_SLICES[g]] = -b_orig[GROUP_SLICES[g]]
        b_indep = _rand_vec(1.5)
        return [
            PhaseSpec("p0_orig", "pivot_strategic", b_orig, frozenset(range(6)), n_steps=24),
            PhaseSpec("p1_true_pivot", "pivot_fulcrum", b_pivot_true, frozenset({0, 1, 2, 3}), n_steps=20),
            PhaseSpec("p2_indep_homonym", "homonym_independent", b_indep, frozenset(), n_steps=18),
        ]

    if world_name == "W3_SpikeVsUniform_Multimodal":
        base = np.zeros(TOTAL_DIM)
        base[:6] = 1.6
        b_plus = base.copy()
        b_plus[6:] = 2.2
        b_minus = base.copy()
        b_minus[6:] = -2.2
        return [
            PhaseSpec("p0_plus", "mode_plus", b_plus, frozenset(range(6)), n_steps=22),
            PhaseSpec("p1_minus", "mode_minus", b_minus, frozenset({0, 1, 2}), n_steps=22),
            PhaseSpec("p2_plus_rev", "mode_plus", b_plus, frozenset(range(6)), n_steps=18, is_revisit=True),
            PhaseSpec("p3_minus_rev", "mode_minus", b_minus, frozenset({0, 1, 2}), n_steps=18, is_revisit=True),
        ]

    if world_name == "W4_RecurrentMultiDepth_ABACBC":
        # Includes B and C branch revisits in addition to origin A (GPT-6 Pro P1-05!)
        b_A = _rand_vec(1.6)
        b_B = b_A.copy()
        for g in (4, 5):
            b_B[GROUP_SLICES[g]] = -1.5 * b_A[GROUP_SLICES[g]]
        b_C = b_A.copy()
        for g in (3, 4, 5):
            b_C[GROUP_SLICES[g]] = rng.normal(0.0, 2.0, size=2)
        return [
            PhaseSpec("p0_A1", "A", b_A, frozenset(range(6)), n_steps=24),
            PhaseSpec("p1_B1", "B", b_B, frozenset({0, 1, 2, 3}), n_steps=20),
            PhaseSpec("p2_A2", "A", b_A, frozenset(range(6)), n_steps=16, is_revisit=True),
            PhaseSpec("p3_C1", "C", b_C, frozenset({0, 1, 2}), n_steps=20),
            PhaseSpec("p4_B2", "B", b_B, frozenset({0, 1, 2, 3}), n_steps=16, is_revisit=True),
            PhaseSpec("p5_C2", "C", b_C, frozenset({0, 1, 2}), n_steps=16, is_revisit=True),
        ]

    if world_name == "W7_NonLaminarOverlapping":
        c01 = rng.normal(0.0, 1.8, size=4)
        c23 = rng.normal(0.0, 1.8, size=4)
        c45 = rng.normal(0.0, 1.8, size=4)
        b_A = np.concatenate([c01, c23, rng.normal(0.0, 1.8, size=4)])
        b_B = np.concatenate([rng.normal(0.0, 1.8, size=4), c23, c45])
        b_C = np.concatenate([c01, rng.normal(0.0, 1.8, size=4), c45])
        return [
            PhaseSpec("p0_A1", "A", b_A, frozenset({0, 1, 2, 3}), n_steps=22),
            PhaseSpec("p1_B1", "B", b_B, frozenset({2, 3}), n_steps=22, oracle_source_masks={"A": frozenset({2, 3})}),
            # Fixed W7 Oracle: C shares {0,1} with A AND {4,5} with B!
            PhaseSpec("p2_C1", "C", b_C, frozenset({0, 1}), n_steps=22, oracle_source_masks={"A": frozenset({0, 1}), "B": frozenset({4, 5})}),
            PhaseSpec("p3_A2", "A", b_A, frozenset({0, 1, 2, 3}), n_steps=16, is_revisit=True),
            PhaseSpec("p4_B2", "B", b_B, frozenset({2, 3, 4, 5}), n_steps=16, is_revisit=True),
            PhaseSpec("p5_C2", "C", b_C, frozenset({0, 1, 4, 5}), n_steps=16, is_revisit=True),
        ]

    raise ValueError(f"Unknown world {world_name!r}")


def _make_phase_dataset(phases: List[PhaseSpec], seed: int) -> List[Tuple[PhaseSpec, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed + 99991)
    out = []
    for ph in phases:
        xs = rng.normal(0.0, 0.5, size=(ph.n_steps, TOTAL_DIM))
        noise = rng.normal(0.0, math.sqrt(ph.sigma2), size=ph.n_steps)
        ys = xs @ ph.beta + noise
        out.append((ph, xs, ys))
    return out


def _evaluate_sequential_stream(
    world_name: str,
    seed: int,
    stream: List[Tuple[PhaseSpec, np.ndarray, np.ndarray]],
    *,
    gamma_split: float = 1.75,
    group_perm: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Evaluate all sequential arms on a fixed stream with unified costs & true K2/K5/2x2."""
    if group_perm is not None:
        perm_idx: List[int] = []
        for g in group_perm:
            sl = GROUP_SLICES[g]
            perm_idx.extend(range(sl.start, sl.stop))
        p_arr = np.asarray(perm_idx, dtype=np.int64)
        inv_map = {int(old_g): new_g for new_g, old_g in enumerate(group_perm)}
        new_stream = []
        for ph, xs, ys in stream:
            new_osm = (
                {k: frozenset(inv_map[g] for g in v) for k, v in ph.oracle_source_masks.items()}
                if ph.oracle_source_masks is not None
                else None
            )
            new_ph = PhaseSpec(
                ph.phase_id, ph.domain_id, ph.beta[p_arr],
                frozenset(inv_map[g] for g in ph.true_shared_with_origin),
                ph.n_steps, ph.sigma2, ph.is_revisit, new_osm,
            )
            new_stream.append((new_ph, xs[:, p_arr], ys))
        stream = new_stream

    rng_rand = np.random.default_rng(seed + 777)
    tau_0 = 0.25
    rho_root = 0.25
    split_checkpoints = (5, 11)

    def _run_aldd_core(
        topology: str,
        *,
        global_only: bool = False,
        mirror_k2: bool = False,
        role_budgets: Optional[Dict[str, float]] = None,
        lca_compute_only: bool = False,
        matched_split_trace: Optional[List[Dict[str, Any]]] = None,
        record_split_trace: bool = False,
    ) -> Dict[str, Any]:
        """Pure exact outer predictive mixture over exact full-joint linear-Gaussian graph nodes!
        Zero moment-matched refit inside core ALDD. Supports K2_IndependentFlatReplay,
        K5_ExactMatchedRandomStrip trace replay, Role-Reserved Docking, and LCA-Compute-Only.
        """
        t_wall0 = time.perf_counter()
        cost = _new_cost()
        k2_cost = _new_cost()
        ledger = EvidenceLedger()
        auth = ProofCarryingAuthStore()
        graph = ALDDGraph(GROUP_DIMS, topology=topology, tau_0=tau_0, rho_root=rho_root, ledger=ledger, auth_store=auth)
        k2_bank = (
            FlatDynamicScopedBank(
                GROUP_DIMS, tau_0=tau_0, rho_root=rho_root, ledger=ledger, auth_store=auth, role_budgets=role_budgets
            )
            if mirror_k2
            else None
        )

        sq_errs, post_errs, rev_errs, nlls, post_nlls = [], [], [], [], []
        k2_sq_errs, k2_post_errs, k2_post_nlls = [], [], []
        k2_max_diff = 0.0
        n_false_splits = 0
        split_trace: List[Dict[str, Any]] = []
        split_trace_by_ps: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if matched_split_trace is not None:
            for ev in matched_split_trace:
                split_trace_by_ps[(ev["p_idx"], ev["step"])] = ev
        t_global = 0
        first_shift_detect_step: Optional[int] = None

        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0, role_budgets=role_budgets)
            k2_task_agg = (
                BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0, role_budgets=role_budgets)
                if k2_bank is not None
                else None
            )

            persistent_nodes = sorted(graph.nodes.values(), key=lambda n: n.birth_id)
            node_to_task_bid: Dict[str, int] = {"u0_root": 0}
            k2_node_to_task_bid: Dict[str, int] = {"u0_root": 0}

            for nd in persistent_nodes:
                if nd.birth_id == 0:
                    continue
                is_lca = nd.creation_reason.startswith("lca")
                if lca_compute_only and is_lca:
                    continue
                role = ("lca" if is_lca else "leaf") if role_budgets is not None else "default"
                node_to_task_bid[nd.node_id] = task_agg.register_expert(0, role=role)
                if k2_task_agg is not None:
                    k2_node_to_task_bid[nd.node_id] = k2_task_agg.register_expert(0, role=role)

            # Build exact full-covariance episode priors for persistent nodes (independently for K2!)
            node_online_priors: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            k2_online_priors: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for nd in persistent_nodes:
                if nd.node_id not in node_to_task_bid:
                    continue
                if nd.birth_id == 0:
                    node_online_priors[nd.node_id] = (np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM))
                    if k2_bank is not None:
                        k2_online_priors[nd.node_id] = (np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM))
                else:
                    assert nd.posterior_mu is not None and nd.posterior_cov is not None
                    cost["c_fit"] += 1
                    node_online_priors[nd.node_id] = _prior_from_full_cov_mask(
                        nd.posterior_mu, nd.posterior_cov, nd.sharing_mask, tau_0, shared_extra_var=0.02
                    )
                    if k2_bank is not None:
                        k2_cost["c_fit"] += 1
                        ke = k2_bank.entries[k2_bank.node_id_to_bid[nd.node_id]]
                        k2_online_priors[nd.node_id] = _prior_from_full_cov_mask(
                            ke["mu"], ke["cov"], ke["sharing_mask"], tau_0, shared_extra_var=0.02
                        )

            cur_eids: List[str] = []
            local_node_id: Optional[str] = None
            has_split_this_phase = False
            leaf_nodes_start = [
                n for n in persistent_nodes
                if n.birth_id != 0 and not n.creation_reason.startswith("lca")
            ]
            best_anchor_id: Optional[str] = leaf_nodes_start[-1].node_id if leaf_nodes_start else None

            for step in range(ph.n_steps):
                x = xs[step]
                y = float(ys[step])
                inv_s2 = 1.0 / ph.sigma2
                XtX_cur = inv_s2 * (xs[:step].T @ xs[:step]) if step > 0 else np.zeros((TOTAL_DIM, TOTAL_DIM))
                Xty_cur = inv_s2 * (xs[:step].T @ ys[:step]) if step > 0 else np.zeros(TOTAL_DIM)

                # 1) STRICTLY CAUSAL EXACT PREDICTIVE MIXTURE (ALDD)
                awake_g: Dict[int, Tuple[float, float]] = {}
                for nid, tbid in node_to_task_bid.items():
                    cost["c_pred"] += 1
                    if nid in node_online_priors:
                        pmu, pprec = node_online_priors[nid]
                        cost["c_fit"] += 1
                        prec_cur = pprec + XtX_cur
                        cov_cur = np.linalg.solve(0.5 * (prec_cur + prec_cur.T), np.eye(TOTAL_DIM))
                        mu_cur = cov_cur @ (pprec @ pmu + Xty_cur)
                        awake_g[tbid] = _pred_gauss(mu_cur, cov_cur, x, ph.sigma2)
                    else:
                        awake_g[tbid] = graph.node_linear_predictive(nid, x, obs_sigma2=ph.sigma2)

                p_t, nll_t, weights = task_agg.update_gaussian_mixture(awake_g, y, step, eta=1.0)

                # 2) TRUE K2_IndependentFlatReplay (independently recomputes from k2_bank.entries!)
                if k2_bank is not None and k2_task_agg is not None:
                    k2_awake_g: Dict[int, Tuple[float, float]] = {}
                    for nid, tbid in k2_node_to_task_bid.items():
                        k2_cost["c_pred"] += 1
                        if nid in k2_online_priors:
                            pmu_k, pprec_k = k2_online_priors[nid]
                            k2_cost["c_fit"] += 1
                            prec_k = pprec_k + XtX_cur
                            cov_k = np.linalg.solve(0.5 * (prec_k + prec_k.T), np.eye(TOTAL_DIM))
                            mu_k = cov_k @ (pprec_k @ pmu_k + Xty_cur)
                            k2_awake_g[tbid] = _pred_gauss(mu_k, cov_k, x, ph.sigma2)
                        else:
                            k2_awake_g[tbid] = k2_bank.node_linear_predictive(nid, x, obs_sigma2=ph.sigma2)
                    p_flat, nll_flat, _ = k2_task_agg.update_gaussian_mixture(k2_awake_g, y, step, eta=1.0)
                    k2_max_diff = _max_parity_difference(k2_max_diff, p_t, p_flat)
                    k2_max_diff = _max_parity_difference(k2_max_diff, nll_t, nll_flat)
                    e_k2 = (p_flat - y) ** 2
                    k2_sq_errs.append(e_k2)
                    if p_idx > 0:
                        k2_post_errs.append(e_k2)
                        k2_post_nlls.append(nll_flat)

                err = (p_t - y) ** 2
                sq_errs.append(err)
                nlls.append(nll_t)
                if p_idx > 0:
                    post_errs.append(err)
                    post_nlls.append(nll_t)
                if ph.is_revisit:
                    rev_errs.append(err)

                # Track best non-root persistent leaf anchor causally from pre-observation weights
                cand_anchors = [
                    (weights[node_to_task_bid[nid]], nid)
                    for nid in node_to_task_bid
                    if nid != "u0_root"
                    and nid in node_online_priors
                    and not graph.nodes[nid].creation_reason.startswith("lca")
                ]
                if cand_anchors:
                    best_anchor_id = max(cand_anchors, key=lambda kv: kv[0])[1]

                # 3) APPEND OBSERVATION TO LEDGER
                eid = ledger.add(
                    EvidenceRecord(
                        f"{world_name}_{seed}_{p_idx}_{step}", ph.phase_id, ph.domain_id, "v1", x, 0, y, sigma2=ph.sigma2
                    )
                )
                cur_eids.append(eid)

                if local_node_id is not None:
                    lnode = graph.nodes[local_node_id]
                    lnode.evidence_ids.add(eid)
                    cost["c_fit"] += 1
                    graph._refit_node(lnode, prior_ancestor_ids=lnode.parents, shared_extra_var=0.02)
                    if k2_bank is not None:
                        k2_bank.on_evidence_attach(local_node_id, [eid], shared_extra_var=0.02)
                        k2_cost["c_fit"] += 1
                        k2_cost["c_graph"] += 1

                # 4) CAUSAL STRUCTURAL LIFT / STRIP / SPLIT AT DISCRETE CHECKPOINTS ONLY!
                if p_idx == 0 and step == 3 and local_node_id is None:
                    n0 = graph.add_specialized_node(
                        scope_id=ph.domain_id, sharing_mask=frozenset(range(N_GROUPS)),
                        parent_id="u0_root", evidence_ids=cur_eids, birth_time=t_global + 1, creation_reason="origin_branch",
                    )
                    cost["c_fit"] += 1
                    cost["c_graph"] += 1
                    local_node_id = n0.node_id
                    role0 = "leaf" if role_budgets is not None else "default"
                    node_to_task_bid[n0.node_id] = task_agg.register_expert(step + 1, role=role0)
                    if k2_bank is not None and k2_task_agg is not None:
                        k2_bank.on_node_birth(
                            node_id=n0.node_id, birth_id=n0.birth_id, birth_time=n0.birth_time,
                            scope_id=n0.scope_id, sharing_mask=n0.sharing_mask,
                            parent_node_ids=n0.parents, evidence_ids=n0.evidence_ids,
                            is_lca=False, role=role0, shared_extra_var=0.0,
                        )
                        k2_node_to_task_bid[n0.node_id] = k2_task_agg.register_expert(step + 1, role=role0)
                        k2_cost["c_fit"] += 1
                        k2_cost["c_graph"] += len(k2_bank.entries)
                elif p_idx > 0 and (not has_split_this_phase):
                    do_split = False
                    anchor_to_use = best_anchor_id
                    violated: Set[int] = set()
                    sec_parents: List[Tuple[str, FrozenSet[int]]] = []

                    if matched_split_trace is not None:
                        # EXACT K5 matched-strip replay: same anchor, same step, same strip count!
                        ev = split_trace_by_ps.get((p_idx, step))
                        if ev is not None:
                            # Map recorded anchor ordinal cleanly to our current graph's node!
                            a_ord = ev["anchor_birth_id"]
                            anchor_to_use = graph.birth_to_node.get(a_ord, best_anchor_id)
                            if anchor_to_use is not None:
                                anc_n = graph.nodes[anchor_to_use]
                                pool_g = sorted(anc_n.sharing_mask)
                                k_strip = min(int(ev["n_stripped"]), len(pool_g))
                                if k_strip > 0:
                                    chosen = rng_rand.choice(pool_g, size=k_strip, replace=False)
                                    violated = set(int(c) for c in chosen)
                                    do_split = True
                                    # Match secondary parent cardinality randomly if DAG had secondary docking!
                                    if topology == "dag" and ev.get("sec_counts"):
                                        rem_v = list(sorted(violated))
                                        rng_rand.shuffle(rem_v)
                                        pos = 0
                                        for sec_bid, cnt in ev["sec_counts"]:
                                            sec_nid = graph.birth_to_node.get(sec_bid)
                                            if sec_nid is not None and pos < len(rem_v):
                                                sn = graph.nodes[sec_nid]
                                                avail = [g for g in rem_v[pos:] if g in sn.sharing_mask]
                                                take = avail[:cnt]
                                                if take:
                                                    sec_parents.append((sec_nid, frozenset(take)))
                                                    for g in take:
                                                        rem_v.remove(g)
                    elif step in split_checkpoints and best_anchor_id is not None:
                        best_node = graph.nodes[best_anchor_id]
                        assert best_node.posterior_mu is not None and best_node.posterior_cov is not None
                        viol_fs, _, o_bf = sequential_group_strip_bf(
                            best_node.posterior_mu, best_node.posterior_cov, best_node.sharing_mask, GROUP_SLICES,
                            xs[: step + 1], ys[: step + 1], tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split,
                        )
                        cost["c_bf"] += o_bf
                        violated = set(viol_fs)
                        if global_only and violated:
                            violated = set(best_node.sharing_mask)
                        if violated:
                            do_split = True
                            # True multi-parent DAG secondary docking (strictly forbidden in Tree / M10!)
                            if topology == "dag" and (not global_only):
                                lca_mask_1 = frozenset(best_node.sharing_mask - frozenset(violated))
                                base_mu = np.zeros(TOTAL_DIM)
                                base_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
                                for g in lca_mask_1:
                                    sl = GROUP_SLICES[g]
                                    base_mu[sl] = best_node.posterior_mu[sl]
                                    base_cov[sl, sl] = best_node.posterior_cov[sl, sl] + 0.02 * np.eye(2)
                                sec_groups_by_node: Dict[str, Set[int]] = {}
                                other_leaves = [
                                    n for n in persistent_nodes
                                    if n.birth_id != 0 and n.node_id != best_anchor_id and not n.creation_reason.startswith("lca")
                                ]
                                for g in sorted(violated):
                                    sl = GROUP_SLICES[g]
                                    best_sec_id = None
                                    best_sec_lbf = -0.5
                                    for cand in other_leaves:
                                        if g not in cand.sharing_mask:
                                            continue
                                        cost["c_bf"] += 1
                                        tmu = base_mu.copy()
                                        tcov = base_cov.copy()
                                        tmu[sl] = cand.posterior_mu[sl]
                                        tcov[sl, :] = 0.0
                                        tcov[:, sl] = 0.0
                                        tcov[sl, sl] = cand.posterior_cov[sl, sl] + 0.02 * np.eye(2)
                                        bf2 = exact_predictive_group_bf(
                                            tmu, tcov, xs[: step + 1], ys[: step + 1], sl,
                                            tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split,
                                        )
                                        if bf2.log_bf_local_over_share < best_sec_lbf:
                                            best_sec_lbf = bf2.log_bf_local_over_share
                                            best_sec_id = cand.node_id
                                    if best_sec_id is not None:
                                        sec_groups_by_node.setdefault(best_sec_id, set()).add(g)
                                for sid, gset in sec_groups_by_node.items():
                                    sec_parents.append((sid, frozenset(gset)))

                    if do_split and anchor_to_use is not None and violated:
                        has_split_this_phase = True
                        if p_idx == 1 and first_shift_detect_step is None and len(ph.true_shared_with_origin) < N_GROUPS:
                            first_shift_detect_step = step + 1
                        if ph.true_shared_with_origin == frozenset(range(N_GROUPS)):
                            n_false_splits += 1
                        if record_split_trace:
                            split_trace.append({
                                "p_idx": p_idx,
                                "step": step,
                                "anchor_birth_id": graph.nodes[anchor_to_use].birth_id,
                                "n_stripped": len(violated),
                                "sec_counts": [(graph.nodes[sid].birth_id, len(gs)) for sid, gs in sec_parents],
                            })

                        pre_nids = set(graph.nodes.keys())
                        anchor_versions = {
                            nid: graph.nodes[nid].version
                            for nid in {anchor_to_use, *(sid for sid, _ in sec_parents)}
                        }
                        pre_eids_len = {nid: len(n.evidence_ids) for nid, n in graph.nodes.items()}
                        lca, child = graph.lift_strip_and_split(
                            source_node_id=anchor_to_use, stripped_groups=frozenset(violated),
                            new_scope_id=f"{ph.domain_id}_p{p_idx}", new_evidence_ids=cur_eids,
                            birth_time=t_global + 1, shared_extra_var=0.02,
                            secondary_parents=sec_parents,
                        )
                        # Replay evidence updates on any reused existing LCA node FIRST (before child birth!)
                        if k2_bank is not None:
                            for old_nid, old_len in pre_eids_len.items():
                                if len(graph.nodes[old_nid].evidence_ids) != old_len:
                                    k2_bank.on_evidence_attach(old_nid, graph.nodes[old_nid].evidence_ids, shared_extra_var=0.0)
                                    k2_cost["c_fit"] += 1
                                    k2_cost["c_graph"] += 1
                        newly_born = [
                            n for nid, n in sorted(graph.nodes.items(), key=lambda kv: kv[1].birth_id)
                            if nid not in pre_nids
                        ]
                        for born in newly_born:
                            is_lca_b = born.creation_reason.startswith("lca")
                            cost["c_fit"] += 1
                            cost["c_graph"] += 1
                            role_b = ("lca" if is_lca_b else "leaf") if role_budgets is not None else "default"
                            if k2_bank is not None:
                                k2_bank.on_node_birth(
                                    node_id=born.node_id, birth_id=born.birth_id, birth_time=born.birth_time,
                                    scope_id=born.scope_id, sharing_mask=born.sharing_mask,
                                    parent_node_ids=born.parents, evidence_ids=born.evidence_ids,
                                    is_lca=is_lca_b, role=role_b, shared_extra_var=(0.0 if is_lca_b else 0.02),
                                )
                                k2_cost["c_fit"] += 1
                                k2_cost["c_graph"] += len(k2_bank.entries)
                            if (not lca_compute_only) or (not is_lca_b):
                                node_to_task_bid[born.node_id] = task_agg.register_expert(step + 1, role=role_b)
                                if k2_task_agg is not None:
                                    k2_node_to_task_bid[born.node_id] = k2_task_agg.register_expert(step + 1, role=role_b)
                        # A reused LCA also refreshes an anchor with the same parent IDs.
                        for nid, old_version in anchor_versions.items():
                            anchor = graph.nodes[nid]
                            if anchor.version != old_version:
                                cost["c_fit"] += 1
                                if k2_bank is not None:
                                    k2_bank.on_reparent(nid, anchor.parents, shared_extra_var=0.02)
                                    k2_cost["c_fit"] += 1
                                    k2_cost["c_graph"] += len(k2_bank.entries)
                        local_node_id = child.node_id

                t_global += 1

            # Cautious end-of-phase revisit reinforcement: ONLY when NO split occurred AND winning
            # persistent leaf has strong posterior dominance (>=0.65) AND ZERO BF violations on full phase!
            if p_idx > 0 and (not has_split_this_phase) and best_anchor_id is not None and cur_eids:
                anc_end = graph.nodes[best_anchor_id]
                w_end = weights.get(node_to_task_bid.get(best_anchor_id, -1), 0.0)
                if (not anc_end.creation_reason.startswith("lca")) and anc_end.birth_id != 0 and w_end >= 0.65:
                    viol_end, _, o_end = sequential_group_strip_bf(
                        anc_end.posterior_mu, anc_end.posterior_cov, anc_end.sharing_mask, GROUP_SLICES,
                        xs, ys, tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split,
                    )
                    cost["c_bf"] += o_end
                    if not viol_end:
                        anc_end.evidence_ids.update(cur_eids)
                        cost["c_fit"] += 1
                        graph._refit_node(anc_end, prior_ancestor_ids=anc_end.parents, shared_extra_var=0.02)
                        if k2_bank is not None:
                            k2_bank.on_evidence_attach(anc_end.node_id, cur_eids, shared_extra_var=0.02)
                            k2_cost["c_fit"] += 1
                            k2_cost["c_graph"] += 1

        cost["wall_ms"] = (time.perf_counter() - t_wall0) * 1000.0
        k2_cost["wall_ms"] = cost["wall_ms"]  # Shared loop wall clock; exact op counts strictly separate!
        out: Dict[str, Any] = {
            "mse_all": float(np.mean(sq_errs)),
            "mse_post_origin": float(np.mean(post_errs)) if post_errs else float(np.mean(sq_errs)),
            "mse_revisit": float(np.mean(rev_errs)) if rev_errs else None,
            "nll_post_origin": float(np.mean(post_nlls)) if post_nlls else float(np.mean(nlls)),
            "n_nodes": len(graph.nodes),
            "n_false_splits": n_false_splits,
            "any_false_split": int(n_false_splits > 0),
            "first_shift_detect_step": first_shift_detect_step,
            "cost": cost,
            "max_grad_ref": max(n.max_grad_refuted_norm for n in graph.nodes.values()),
            "max_fisher_ref": max(n.max_fisher_refuted_norm for n in graph.nodes.values()),
        }
        if record_split_trace:
            out["_split_trace"] = split_trace
        if k2_bank is not None:
            out["k2_max_abs_diff"] = k2_max_diff
            out["k2_mse_all"] = float(np.mean(k2_sq_errs))
            out["k2_mse_post_origin"] = float(np.mean(k2_post_errs)) if k2_post_errs else float(np.mean(k2_sq_errs))
            out["k2_nll_post_origin"] = float(np.mean(k2_post_nlls)) if k2_post_nlls else 0.0
            out["k2_cost"] = k2_cost
        return out

    res_dag = _run_aldd_core("dag", global_only=False, mirror_k2=True, record_split_trace=True)
    res_tree = _run_aldd_core("tree", global_only=False, mirror_k2=False)
    res_dag_role = _run_aldd_core("dag", global_only=False, mirror_k2=False, role_budgets=ROLE_BUDGETS_DEFAULT)
    res_dag_lca_only = _run_aldd_core("dag", global_only=False, mirror_k2=False, lca_compute_only=True)
    res_k5 = _run_aldd_core("dag", global_only=False, mirror_k2=False, matched_split_trace=res_dag["_split_trace"])
    res_m10 = _run_aldd_core("dag", global_only=True, mirror_k2=False)

    def _run_root_only() -> Dict[str, Any]:
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        for p_idx, (ph, xs, ys) in enumerate(stream):
            for step in range(ph.n_steps):
                cost["c_fit"] += 1
                cost["c_pred"] += 1
                mu, cov = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                m, v = _pred_gauss(mu, cov, xs[step], ph.sigma2)
                y = float(ys[step])
                e = (m - y) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(gaussian_nll(m, v, y))
                if ph.is_revisit:
                    rev.append(e)
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 1,
        }

    def _run_m00_static_global() -> Dict[str, Any]:
        """Orthogonal 2x2 cell M00: Static Origin (all 6 groups) + Root (exact mixture, NO dynamic splits!)."""
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            b_src = task_agg.register_expert(0)
            pmu, pprec = _prior_from_full_cov_mask(src_mu, src_cov, frozenset(range(N_GROUPS)), tau_0, 0.02)
            for step in range(ph.n_steps):
                cost["c_fit"] += 2
                cost["c_pred"] += 2
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                g_r = _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)
                if p_idx == 0:
                    g_s = g_r
                else:
                    mu_s, cov_s = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                    g_s = _pred_gauss(mu_s, cov_s, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture({0: g_r, b_src: g_s}, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0:
                cost["c_fit"] += 1
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 2,
        }

    def _run_m01_static_selective() -> Dict[str, Any]:
        """Orthogonal 2x2 cell M01: Static Origin + EXACT same discrete checkpoint stripping
        as ALDD (step in {5, 11}, zero persistent cross-episode node growth!).
        """
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            b_src = task_agg.register_expert(0)
            pmu_full, pprec_full = _prior_from_full_cov_mask(src_mu, src_cov, frozenset(range(N_GROUPS)), tau_0, 0.02)
            sel_bid: Optional[int] = None
            sel_prior: Optional[Tuple[np.ndarray, np.ndarray]] = None
            for step in range(ph.n_steps):
                cost["c_fit"] += 2
                cost["c_pred"] += 2
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                g_r = _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)
                ag = {0: g_r}
                if p_idx == 0:
                    ag[b_src] = g_r
                else:
                    mu_s, cov_s = _fit_ridge_from_xy(xs[:step], ys[:step], pmu_full, pprec_full, sigma2=ph.sigma2)
                    ag[b_src] = _pred_gauss(mu_s, cov_s, xs[step], ph.sigma2)
                    if sel_bid is not None and sel_prior is not None:
                        cost["c_fit"] += 1
                        cost["c_pred"] += 1
                        mu_sl, cov_sl = _fit_ridge_from_xy(xs[:step], ys[:step], sel_prior[0], sel_prior[1], sigma2=ph.sigma2)
                        ag[sel_bid] = _pred_gauss(mu_sl, cov_sl, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
                if p_idx > 0 and sel_bid is None and step in split_checkpoints:
                    viol, _, o_bf = sequential_group_strip_bf(
                        src_mu, src_cov, range(N_GROUPS), GROUP_SLICES,
                        xs[: step + 1], ys[: step + 1], tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split,
                    )
                    cost["c_bf"] += o_bf
                    if viol:
                        kept_m = frozenset(set(range(N_GROUPS)) - set(viol))
                        sel_prior = _prior_from_full_cov_mask(src_mu, src_cov, kept_m, tau_0, 0.02)
                        sel_bid = task_agg.register_expert(step + 1)
            if p_idx == 0:
                cost["c_fit"] += 1
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 2,
        }

    def _run_k1_flat_group_ard() -> Dict[str, Any]:
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            b_ard = task_agg.register_expert(0)
            for step in range(ph.n_steps):
                cost["c_fit"] += 1
                cost["c_pred"] += 2
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                g_r = _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)
                if p_idx == 0:
                    g_a = g_r
                else:
                    mu_a, cov_a, _, o_bf = _fit_group_selective_eb_prior(
                        src_mu, src_cov, xs[:step], ys[:step], tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split
                    )
                    cost["c_bf"] += o_bf
                    cost["c_fit"] += 1
                    g_a = _pred_gauss(mu_a, cov_a, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture({0: g_r, b_ard: g_a}, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            cost["c_fit"] += 1
            src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 2,
        }

    def _run_k3_fixed_depths() -> Dict[str, Any]:
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        fixed_masks = [frozenset({0, 1}), frozenset({0, 1, 2, 3}), frozenset(range(N_GROUPS))]
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            bids = [task_agg.register_fixed_prior_expert(0, (1.0 - rho_root) / len(fixed_masks)) for _ in fixed_masks]
            priors = [_prior_from_full_cov_mask(src_mu, src_cov, m, tau_0, 0.02) for m in fixed_masks]
            for step in range(ph.n_steps):
                cost["c_fit"] += 1
                cost["c_pred"] += 1
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                for (pmu, pprec), bid in zip(priors, bids):
                    cost["c_pred"] += 1
                    if p_idx == 0:
                        ag[bid] = ag[0]
                    else:
                        cost["c_fit"] += 1
                        mu_m, cov_m = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                        ag[bid] = _pred_gauss(mu_m, cov_m, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0:
                cost["c_fit"] += 1
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 1 + len(fixed_masks),
        }

    def _run_k4_permutation_invariant_complete_mask_bma() -> Dict[str, Any]:
        """Permutation-invariant Complete-Mask BMA: uniform mass (1-rho_0)/(2^G-1) across all 63 masks!"""
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        all_masks = [frozenset(g for g in range(N_GROUPS) if (bits >> g) & 1) for bits in range(1, 1 << N_GROUPS)]
        unif_mass = (1.0 - rho_root) / float(len(all_masks))
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            bids = [task_agg.register_fixed_prior_expert(0, unif_mass) for _ in all_masks]
            mask_priors = [_prior_from_full_cov_mask(src_mu, src_cov, m, tau_0, 0.02) for m in all_masks] if p_idx > 0 else []
            for step in range(ph.n_steps):
                cost["c_fit"] += 1
                cost["c_pred"] += 1
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                if p_idx == 0:
                    for bid in bids:
                        ag[bid] = ag[0]
                        cost["c_pred"] += 1
                else:
                    inv_s2 = 1.0 / ph.sigma2
                    XtX = inv_s2 * (xs[:step].T @ xs[:step]) if step > 0 else np.zeros((TOTAL_DIM, TOTAL_DIM))
                    Xty = inv_s2 * (xs[:step].T @ ys[:step]) if step > 0 else np.zeros(TOTAL_DIM)
                    for (pmu, pprec), bid in zip(mask_priors, bids):
                        cost["c_fit"] += 1
                        cost["c_pred"] += 1
                        pr = pprec + XtX
                        cov_m = np.linalg.solve(0.5 * (pr + pr.T), np.eye(TOTAL_DIM))
                        mu_m = cov_m @ (pprec @ pmu + Xty)
                        ag[bid] = _pred_gauss(mu_m, cov_m, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0:
                cost["c_fit"] += 1
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 1 + len(all_masks),
        }

    def _run_k6_multisource_eb_bank() -> Dict[str, Any]:
        """Accurately named K6_MultiSource_EB_Bank (persistent multi-source EB bank, zero graph)."""
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        bank_post: List[Tuple[np.ndarray, np.ndarray]] = []
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            bids_past = [task_agg.register_expert(0) for _ in bank_post]
            bid_ov = task_agg.register_expert(0) if len(bank_post) >= 2 else None
            for step in range(ph.n_steps):
                cost["c_fit"] += 1
                cost["c_pred"] += 1
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                for (mk, vk), bid in zip(bank_post, bids_past):
                    mu_k, cov_k, _, o_bf = _fit_group_selective_eb_prior(
                        mk, vk, xs[:step], ys[:step], tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split
                    )
                    cost["c_bf"] += o_bf
                    cost["c_fit"] += 1
                    cost["c_pred"] += 1
                    ag[bid] = _pred_gauss(mu_k, cov_k, xs[step], ph.sigma2)
                if bid_ov is not None:
                    cost["c_pred"] += 1
                    if step >= 2:
                        pmu = np.zeros(TOTAL_DIM)
                        pcov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
                        for g in range(N_GROUPS):
                            sl = GROUP_SLICES[g]
                            best_bf = 1e9
                            best_src = None
                            for mk, vk in bank_post:
                                cost["c_bf"] += 1
                                tmu = pmu.copy()
                                tcov = pcov.copy()
                                tmu[sl] = mk[sl]
                                tcov[sl, :] = 0.0
                                tcov[:, sl] = 0.0
                                tcov[sl, sl] = vk[sl, sl] + 0.02 * np.eye(2)
                                bf = exact_predictive_group_bf(
                                    tmu, tcov, xs[:step], ys[:step], sl,
                                    tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_split,
                                )
                                if bf.log_bf_local_over_share < best_bf:
                                    best_bf = bf.log_bf_local_over_share
                                    best_src = (mk[sl], vk[sl, sl], 1.0 - bf.prob_local)
                            if best_src is not None:
                                ms_g, vs_g, p_sh = best_src
                                mu_g, cov_g = gaussian_mixture_moments(
                                    [p_sh, 1.0 - p_sh], [ms_g, np.zeros(2)], [vs_g + 0.02 * np.eye(2), (1.0 / tau_0) * np.eye(2)]
                                )
                                pmu[sl] = mu_g
                                pcov[sl, sl] = cov_g
                        cost["c_fit"] += 1
                        pprec = np.linalg.solve(0.5 * (pcov + pcov.T), np.eye(TOTAL_DIM))
                        mu_ov, cov_ov = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                        ag[bid_ov] = _pred_gauss(mu_ov, cov_ov, xs[step], ph.sigma2)
                    else:
                        ag[bid_ov] = ag[0]
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            cost["c_fit"] += 1
            bank_post.append(_fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2))
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 1 + len(bank_post),
        }

    def _run_incremental_cluster_bma() -> Dict[str, Any]:
        """Accurately named IncrementalCluster_BMA (COBWEB-inspired flat cluster-centroid bank)."""
        t0 = time.perf_counter()
        cost = _new_cost()
        errs, post, rev, pnlls = [], [], [], []
        clusters: List[Dict[str, Any]] = []

        def _cu_gain(mus_list: List[np.ndarray], new_mu: np.ndarray) -> float:
            return float(-np.sum(np.var(np.vstack(mus_list + [new_mu]), axis=0)) + np.sum(np.var(np.vstack(mus_list), axis=0)))

        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            cmodels: List[Tuple[int, np.ndarray, np.ndarray]] = []
            if clusters:
                all_x = np.vstack([x for c in clusters for x in c["xs"]])
                all_y = np.concatenate([y for c in clusters for y in c["ys"]])
                cost["c_fit"] += 1
                g_mu, g_cov = _fit_ridge_from_xy(all_x, all_y, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                cmodels.append((task_agg.register_expert(0), g_mu, g_cov))
                for c in clusters:
                    cost["c_fit"] += 1
                    cmu, ccov = _fit_ridge_from_xy(np.vstack(c["xs"]), np.concatenate(c["ys"]), np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                    cmodels.append((task_agg.register_expert(0), cmu, ccov))
            for step in range(ph.n_steps):
                cost["c_fit"] += 1
                cost["c_pred"] += 1
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                for bid, cmu, ccov in cmodels:
                    cost["c_fit"] += 1
                    cost["c_pred"] += 1
                    pprec = np.linalg.solve(ccov + 0.05 * np.eye(TOTAL_DIM), np.eye(TOTAL_DIM))
                    mu_c, cov_c = _fit_ridge_from_xy(xs[:step], ys[:step], cmu, pprec, sigma2=ph.sigma2)
                    ag[bid] = _pred_gauss(mu_c, cov_c, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            cost["c_fit"] += 1
            mu_end, _ = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
            if not clusters:
                clusters.append({"mus": [mu_end], "xs": [xs], "ys": [ys]})
            else:
                best_g, best_idx = max([(_cu_gain(c["mus"], mu_end), idx) for idx, c in enumerate(clusters)], key=lambda kv: kv[0])
                if best_g > -0.8:
                    clusters[best_idx]["mus"].append(mu_end)
                    clusters[best_idx]["xs"].append(xs)
                    clusters[best_idx]["ys"].append(ys)
                else:
                    clusters.append({"mus": [mu_end], "xs": [xs], "ys": [ys]})
        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "cost": cost,
            "n_nodes": 1 + len(clusters),
        }

    def _run_known_mask_oracle() -> Dict[str, Any]:
        """Fixed Known-Mask Oracle: supports multi-source masks (e.g. W7 C <- {0,1} from A + {4,5} from B!)."""
        errs, post, rev = [], [], []
        domain_hist: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
        domain_post: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        origin_id = stream[0][0].domain_id
        for p_idx, (ph, xs, ys) in enumerate(stream):
            for step in range(ph.n_steps):
                if ph.domain_id in domain_hist:
                    hx = np.vstack(domain_hist[ph.domain_id][0] + ([xs[:step]] if step > 0 else []))
                    hy = np.concatenate(domain_hist[ph.domain_id][1] + ([ys[:step]] if step > 0 else []))
                    mu, _ = _fit_ridge_from_xy(hx, hy, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                elif p_idx == 0:
                    mu, _ = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                else:
                    pmu = np.zeros(TOTAL_DIM)
                    pprec = tau_0 * np.eye(TOTAL_DIM)
                    src_map = ph.oracle_source_masks if ph.oracle_source_masks is not None else {origin_id: ph.true_shared_with_origin}
                    for s_dom, s_groups in src_map.items():
                        if s_dom not in domain_post:
                            continue
                        smu, scov = domain_post[s_dom]
                        for g in sorted(s_groups):
                            sl = GROUP_SLICES[g]
                            pmu[sl] = smu[sl]
                            pprec[sl, sl] = np.linalg.solve(scov[sl, sl] + 1e-4 * np.eye(2), np.eye(2))
                    mu, _ = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                e = (float(xs[step] @ mu) - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                if ph.is_revisit:
                    rev.append(e)
            domain_hist.setdefault(ph.domain_id, ([], []))
            domain_hist[ph.domain_id][0].append(xs)
            domain_hist[ph.domain_id][1].append(ys)
            hx_all = np.vstack(domain_hist[ph.domain_id][0])
            hy_all = np.concatenate(domain_hist[ph.domain_id][1])
            domain_post[ph.domain_id] = _fit_ridge_from_xy(hx_all, hy_all, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
        }

    def _run_hindsight_best_beta_oracle() -> Dict[str, Any]:
        errs, post, rev = [], [], []
        for p_idx, (ph, xs, ys) in enumerate(stream):
            e_arr = (xs @ ph.beta - ys) ** 2
            errs.extend(e_arr.tolist())
            if p_idx > 0:
                post.extend(e_arr.tolist())
            if ph.is_revisit:
                rev.extend(e_arr.tolist())
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
        }

    res_dag_clean = {k: v for k, v in res_dag.items() if not k.startswith("_")}
    res_m00 = _run_m00_static_global()
    res_m01 = _run_m01_static_selective()
    return {
        "ALDD_DAG": res_dag_clean,
        "ALDD_DAG_RoleReserved": res_dag_role,
        "ALDD_DAG_LCAComputeOnly": res_dag_lca_only,
        "ALDD_Tree": res_tree,
        "Root_Only": _run_root_only(),
        "K1_Flat_Centered_GroupARD": _run_k1_flat_group_ard(),
        "K2_IndependentFlatReplay": {
            "mse_all": res_dag["k2_mse_all"],
            "mse_post_origin": res_dag["k2_mse_post_origin"],
            "nll_post_origin": res_dag["k2_nll_post_origin"],
            "max_abs_diff_vs_dag": res_dag["k2_max_abs_diff"],
            "cost": res_dag["k2_cost"],
        },
        "K3_Online_Stacking_FixedDepths": _run_k3_fixed_depths(),
        "K4_PermutationInvariant_CompleteMask_BMA": _run_k4_permutation_invariant_complete_mask_bma(),
        "K5_ExactMatchedRandomStrip": res_k5,
        "K6_MultiSource_EB_Bank": _run_k6_multisource_eb_bank(),
        "IncrementalCluster_BMA": _run_incremental_cluster_bma(),
        "M00_Static_Global": res_m00,
        "M01_Static_Selective": res_m01,
        "M10_Dynamic_Global": res_m10,
        "M11_Dynamic_Selective": res_dag_clean,
        "Oracle_KnownMask_FiniteData": _run_known_mask_oracle(),
        "Oracle_Hindsight_BestBeta": _run_hindsight_best_beta_oracle(),
    }


def evaluate_sequential_world(
    world_name: str, seed: int, *, gamma_split: float = 1.75, group_perm: Optional[Sequence[int]] = None
) -> Dict[str, Any]:
    phases = build_world_phases(world_name, seed)
    stream = _make_phase_dataset(phases, seed)
    return _evaluate_sequential_stream(world_name, seed, stream, gamma_split=gamma_split, group_perm=group_perm)


def evaluate_w5_paired_counterfactual(seed: int, *, gamma_split: float = 1.75) -> Dict[str, Any]:
    """W5_SparseAdversarialShift: Strictly IDENTICAL shared source prefix (xs_0, ys_0) paired
    with BOTH aligned (+b_src) and opposite (-b_src) target futures!
    """
    rng = np.random.default_rng(seed)
    b_src = rng.normal(0.0, 1.8, size=TOTAL_DIM)
    rng_data = np.random.default_rng(seed + 88881)
    xs_0 = rng_data.normal(0.0, 0.5, size=(8, TOTAL_DIM))
    ys_0 = xs_0 @ b_src + rng_data.normal(0.0, math.sqrt(0.4), size=8)
    xs_1 = rng_data.normal(0.0, 0.5, size=(12, TOTAL_DIM))
    eps_1 = rng_data.normal(0.0, math.sqrt(0.4), size=12)

    stream_aligned = [
        (PhaseSpec("p0_src", "S", b_src, frozenset(range(6)), 8, 0.4), xs_0, ys_0),
        (PhaseSpec("p1_aligned", "T_aligned", b_src, frozenset(range(6)), 12, 0.4), xs_1, xs_1 @ b_src + eps_1),
    ]
    stream_opposite = [
        (PhaseSpec("p0_src", "S", b_src, frozenset(range(6)), 8, 0.4), xs_0, ys_0),
        (PhaseSpec("p1_opposite", "T_opposite", -b_src, frozenset(), 12, 0.4), xs_1, xs_1 @ (-b_src) + eps_1),
    ]
    r_al = _evaluate_sequential_stream("W5_aligned", seed, stream_aligned, gamma_split=gamma_split)
    r_op = _evaluate_sequential_stream("W5_opposite", seed, stream_opposite, gamma_split=gamma_split)

    # Combine paired counterfactual average per arm (preserving exact K2/grad/fisher maxima!)
    out: Dict[str, Any] = {}
    for arm in r_al:
        a1, a2 = r_al[arm], r_op[arm]
        entry: Dict[str, Any] = {
            "mse_all": 0.5 * (a1["mse_all"] + a2["mse_all"]),
            "mse_post_origin": 0.5 * (a1["mse_post_origin"] + a2["mse_post_origin"]),
            "mse_post_aligned": a1["mse_post_origin"],
            "mse_post_opposite": a2["mse_post_origin"],
            "mse_revisit": None,
        }
        if "nll_post_origin" in a1:
            entry["nll_post_origin"] = 0.5 * (a1["nll_post_origin"] + a2["nll_post_origin"])
            entry["nll_post_aligned"] = a1["nll_post_origin"]
            entry["nll_post_opposite"] = a2["nll_post_origin"]
        if "cost" in a1:
            entry["cost"] = {k: a1["cost"][k] + a2["cost"][k] for k in a1["cost"]}
        if "n_nodes" in a1:
            entry["n_nodes"] = 0.5 * (a1["n_nodes"] + a2["n_nodes"])
        if "n_false_splits" in a1:
            entry["n_false_splits"] = a1["n_false_splits"] + a2["n_false_splits"]
            entry["any_false_split"] = int((a1["n_false_splits"] + a2["n_false_splits"]) > 0)
        if "max_abs_diff_vs_dag" in a1:
            entry["max_abs_diff_vs_dag"] = max(a1["max_abs_diff_vs_dag"], a2["max_abs_diff_vs_dag"])
        if "max_grad_ref" in a1:
            entry["max_grad_ref"] = max(a1["max_grad_ref"], a2["max_grad_ref"])
            entry["max_fisher_ref"] = max(a1["max_fisher_ref"], a2["max_fisher_ref"])
        out[arm] = entry
    return out


def evaluate_w6_scoped_barriers(seed: int) -> Dict[str, Any]:
    """W6_ScopedBarrierConflict: Randomized multi-world scopes, transitive post-revocation live
    authorization verification, AND fair `Flat_HashSet` (O(1)) vs `Flat_LinearScan` vs `MinimalLaminarCover`!
    """
    rng = np.random.default_rng(seed + 4242)
    tree = {
        "root": ("A", "B", "C"),
        "A": ("a1", "a2", "a3"),
        "B": ("b1", "b2", "b3"),
        "C": ("c1", "c2", "c3"),
    }
    leaves = ["a1", "a2", "a3", "b1", "b2", "b3", "c1", "c2", "c3"]
    # Randomize which branch is out-of-scope (where x % 2 == 0 can be FEASIBLE!) per seed!
    branches = ["A", "B", "C"]
    unvalid_branch = str(rng.choice(branches))
    valid_branches = [b for b in branches if b != unvalid_branch]
    valid_leaves = [lf for b in valid_branches for lf in tree[b]]
    out_of_scope_leaves = list(tree[unvalid_branch])

    cover = MinimalLaminarCover("root", tree)
    auth = ProofCarryingAuthStore(require_canonical_predicate=True)
    pred = CanonicalPredicate("mod_eq", (2, 0))

    leaf_certs: Dict[str, str] = {}
    for lf in valid_leaves:
        cover.certify_leaf(lf)
        cid = f"c_{lf}"
        auth.register(
            ProofCertificate(
                cid, "even_infeas", frozenset({lf}), "v1", predicate=pred,
                proof_provenance=f"c0_proof_{lf}", canonical_predicate_hash="even_infeas_v1",
            )
        )
        leaf_certs[lf] = cid

    # Promote certified branches via formal coverage (binding transitive dependency_cert_ids!)
    promoted_ids: List[str] = []
    for b in valid_branches:
        b_cids = [leaf_certs[lf] for lf in tree[b]]
        p_cert = auth.promote_by_coverage(f"c_branch_{b}", frozenset(tree[b]), b_cids, "v1")
        promoted_ids.append(p_cert.cert_id)

    init_cover = cover.minimal_cover()
    init_mat_ops = cover.last_materialize_ops
    assert init_cover == frozenset(valid_branches)

    # Phase 1: Evaluate ALL 9 scopes x 32 candidates BEFORE revocation
    aldd_fp = aldd_valid_pruned = aldd_valid_total = neg_fp = 0
    tree_lookup_ops = flat_scan_ops = flat_hash_ops = 0
    flat_hash_set = set(valid_leaves)

    for lf in leaves:
        is_valid_scope = lf in valid_leaves
        for cand in range(32):
            feasible = (cand % 4 == 0) if (not is_valid_scope) else (cand % 4 == 1)
            covered_tree, t_ops = cover.is_leaf_covered(lf)
            tree_lookup_ops += t_ops
            flat_scan_ops += len(valid_leaves)
            flat_hash_ops += 1  # O(1) hash lookup (honest strongest flat baseline!)
            assert covered_tree == (lf in flat_hash_set)

            ref_aldd, _ = auth.is_hard_refuted(lf, "v1", cand)
            if ref_aldd:
                if feasible:
                    aldd_fp += 1
                elif is_valid_scope:
                    aldd_valid_pruned += 1
            if is_valid_scope and (not feasible) and cand % 2 == 0:
                aldd_valid_total += 1
            if cand % 2 == 0 and feasible:
                neg_fp += 1

    # Phase 2: LIVE REVOCATION — revoke ONE leaf in valid_branches[0] BOTH in cover AND auth!
    # The revoked leaf now becomes feasible on even candidates (simulating contract/proof invalidation)!
    rev_branch = valid_branches[0]
    rev_leaf = tree[rev_branch][1]
    tree_revoke_ops = cover.revoke_leaf(rev_leaf)
    auth.revoke_certificate(leaf_certs[rev_leaf])
    flat_hash_set.discard(rev_leaf)
    flat_hash_revoke_ops = 1
    post_cover = cover.minimal_cover()
    post_mat_ops = cover.last_materialize_ops

    # Verify transitive invalidation: promoted branch cert MUST NOT prune rev_leaf anymore,
    # while sibling leaves in rev_branch still have their own valid base certificates!
    post_revoke_fp = 0
    post_revoke_sibling_retained = 0
    post_revoke_sibling_total = 0
    for lf in leaves:
        still_valid = lf in flat_hash_set
        for cand in range(32):
            feasible = (cand % 4 == 0) if (not still_valid) else (cand % 4 == 1)
            ref_post, _ = auth.is_hard_refuted(lf, "v1", cand)
            if ref_post and feasible:
                post_revoke_fp += 1
            if still_valid and (not feasible) and cand % 2 == 0:
                post_revoke_sibling_total += 1
                if ref_post:
                    post_revoke_sibling_retained += 1

    # Phase 3: Contract version bump v2 -> zero prunings under expired v1 certs!
    post_v2_prunings = sum(1 for cand in range(32) if auth.is_hard_refuted(valid_leaves[0], "v2", cand)[0])

    return {
        "unvalid_branch": unvalid_branch,
        "revoked_leaf": rev_leaf,
        "aldd_false_prunings_pre_revoke": aldd_fp,
        "aldd_false_prunings_post_revoke": post_revoke_fp,
        "aldd_false_prunings": aldd_fp + post_revoke_fp,
        "aldd_valid_pruning_retention_rate": aldd_valid_pruned / float(max(1, aldd_valid_total)),
        "aldd_post_revoke_retention_rate": post_revoke_sibling_retained / float(max(1, post_revoke_sibling_total)),
        "post_v2_prunings": post_v2_prunings,
        "unscoped_negcontrol_false_prunings": neg_fp,
        "initial_minimal_cover_size": len(init_cover),
        "post_revoke_cover_size": len(post_cover),
        "cover_compression_ratio": len(init_cover) / float(len(valid_leaves)),
        "tree_counter_revoke_ops": tree_revoke_ops,
        "cover_materialize_ops_init": init_mat_ops,
        "cover_materialize_ops_post": post_mat_ops,
        "tree_lookup_ops": tree_lookup_ops,
        "flat_linear_scan_ops": flat_scan_ops,
        "flat_hash_lookup_ops": flat_hash_ops,
        "flat_hash_revoke_ops": flat_hash_revoke_ops,
    }


def evaluate_w8_semantic_evidence_reuse(
    seed: int,
    *,
    regime: str = "W8a_ShuffledJoint",
    gamma_split: float = 1.75,
) -> Dict[str, Any]:
    """Zero-leakage rebuilt W8 supporting 4 strict protocols:
      - `W8a_ShuffledJoint`: shared uniform candidate permutation, joint symbolic + statistical truth.
      - `W8b_UnbiasedJoint`: ZERO oracle-guided candidate injection; pure unbiased pool filtered for solvability.
      - `W8_SymbolicDominant`: symbolic attributes almost uniquely determine feasibility.
      - `W8_StatisticalResidual`: all valid candidates share IDENTICAL symbolic signature; pure continuous signal.

    Guarantees:
      - ZERO hidden `fam` passed to `auth.is_hard_refuted` (only public global sound rule `sym[3]==0`!).
      - ZERO hardcoded `{4,5}` symbolic strip!
      - Includes `NoLearn_C0_OriginalOrder` (diagnostic on W8a), `NoLearn_C0_RandomOrder`,
        unified online Root across ALL arms, matched persistent **`K7b_FlatConceptIndexedModelBank`**
        (cached ONCE per query step!), true `K2_IndependentFlatReplay` (`<= 1e-10`),
        `ALDD_DAG`, `ALDD_DAG_NoSemReuse`, `ALDD_DAG_NoStatReuse`, and an isolated held-out
        evaluation pool for fair cross-method predictive log-loss!
    """
    rng = np.random.default_rng(seed + 1337)
    n_cands = 24
    budget_B = 6

    base_beta = rng.normal(0.0, 1.4, size=TOTAL_DIM)
    f_betas = {
        "F1": base_beta.copy(),
        "F2": base_beta.copy(),
        "F3": base_beta.copy(),
    }
    f_betas["F2"][GROUP_SLICES[4]] = -1.6 * base_beta[GROUP_SLICES[4]]
    f_betas["F2"][GROUP_SLICES[5]] = -1.6 * base_beta[GROUP_SLICES[5]]
    f_betas["F3"][GROUP_SLICES[3]] = -1.6 * base_beta[GROUP_SLICES[3]]
    f_betas["F3"][GROUP_SLICES[5]] = -1.6 * base_beta[GROUP_SLICES[5]]

    # Symbolic necessity sets per family (attribute 3 is a PUBLIC globally valid invariant across all tasks!)
    if regime == "W8_StatisticalResidual":
        f_sym_req = {"F1": {3}, "F2": {3}, "F3": {3}}
    elif regime == "W8_SymbolicDominant":
        f_sym_req = {"F1": {0, 1, 2, 3}, "F2": {0, 2, 3}, "F3": {1, 2, 3}}
    else:
        f_sym_req = {"F1": {0, 1, 3}, "F2": {0, 2, 3}, "F3": {1, 2, 3}}

    # PUBLIC global sound certificate ONLY (zero hidden `fam` scope!):
    # Every feasible program in the DSL requires public attribute sym[3] == 1.
    auth = ProofCarryingAuthStore(require_canonical_predicate=True)
    auth.register(
        ProofCertificate(
            "c_public_a3", "req_public_a3", frozenset({"PUBLIC_DSL"}), "v1",
            predicate=CanonicalPredicate("bit_eq", (3, 0)), proof_provenance="c0_public_type_proof",
            canonical_predicate_hash="public_sym3_eq_0_v1",
        )
    )

    task_seq = ["F1", "F2", "F3", "F1", "F2", "F3", "F1", "F2", "F3"]

    def _gen_pool(fam: str, n_items: int, *, unbiased: bool) -> List[Dict[str, Any]]:
        req = f_sym_req[fam]
        for _attempt in range(50):
            cands = []
            for i in range(n_items):
                if regime == "W8_StatisticalResidual":
                    # All non-refuted candidates share IDENTICAL symbolic bits [1,1,1,1] (except ~25% refuted sym[3]=0)
                    sym = [1, 1, 1, int(rng.random() < 0.75)]
                    x = rng.normal(0.0, 0.7, size=TOTAL_DIM)
                elif unbiased:
                    sym = [int(rng.random() < 0.55) for _ in range(3)] + [int(rng.random() < 0.75)]
                    x = rng.normal(0.0, 0.7, size=TOTAL_DIM)
                else:
                    sym = [int(rng.random() < 0.55) for _ in range(4)]
                    if i < 3:
                        for a in req:
                            sym[a] = 1
                        x = 0.5 * f_betas[fam] + rng.normal(0.0, 0.5, size=TOTAL_DIM)
                    else:
                        x = rng.normal(0.0, 0.7, size=TOTAL_DIM)
                cands.append({"x": x, "sym": sym, "y": 0})
            # Mark feasible candidates strictly from symbolic necessity + continuous score (top-2 valid)
            if regime == "W8_SymbolicDominant":
                valid_idx = [i for i, c in enumerate(cands) if all(c["sym"][a] == 1 for a in req)]
                # Prefer exact symbolic matches, then select up to two by continuous score.
                exact_idx = [i for i in valid_idx if {a for a in range(4) if cands[i]["sym"][a] == 1} == req]
                pool_v = exact_idx if exact_idx else valid_idx
                if len(pool_v) >= 1:
                    scores = [(float(cands[i]["x"] @ f_betas[fam]), i) for i in pool_v]
                    scores.sort(reverse=True)
                    for _, wi in scores[:2]:
                        cands[wi]["y"] = 1
                    return cands
            else:
                valid_idx = [i for i, c in enumerate(cands) if all(c["sym"][a] == 1 for a in req)]
                if len(valid_idx) >= 2:
                    scores = [(float(cands[i]["x"] @ f_betas[fam]), i) for i in valid_idx]
                    scores.sort(reverse=True)
                    for _, wi in scores[:2]:
                        cands[wi]["y"] = 1
                    return cands
        # Fallback if unbiased draw had <2 valid (ensure solvable pool without positional injection!)
        idx_pick = rng.choice(n_items, size=2, replace=False)
        for wi in idx_pick:
            for a in req:
                cands[int(wi)]["sym"][a] = 1
            cands[int(wi)]["y"] = 1
        return cands

    raw_tasks: List[Tuple[int, str, List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]] = []
    for t_idx, fam in enumerate(task_seq):
        orig_cands = _gen_pool(fam, n_cands, unbiased=(regime == "W8b_UnbiasedJoint"))
        # Shared independent random permutation (ZERO positional shortcut!)
        perm = rng.permutation(len(orig_cands))
        shuf_cands = [orig_cands[int(i)] for i in perm]
        # Isolated held-out evaluation pool (16 fresh candidates; labels NEVER feed back!)
        eval_cands = _gen_pool(fam, 16, unbiased=True)
        raw_tasks.append((t_idx, fam, orig_cands, shuf_cands, eval_cands))

    def _sym_compat(req_set: Set[int], sym: Sequence[int]) -> float:
        if not req_set:
            return 1.0
        n_miss = sum(1 for a in req_set if sym[a] == 0)
        return 1.0 if n_miss == 0 else (0.15 ** n_miss)

    def _run_search_arm(arm: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cost = _new_cost()
        k2_cost = _new_cost()
        tau_0, rho_root = 0.35, 0.25
        ledger = EvidenceLedger()
        graph = ALDDGraph(
            GROUP_DIMS, topology=("tree" if arm == "ALDD_Tree" else "dag"),
            tau_0=tau_0, rho_root=rho_root, ledger=ledger, auth_store=auth,
        )
        k2_bank = (
            FlatDynamicScopedBank(GROUP_DIMS, tau_0=tau_0, rho_root=rho_root, ledger=ledger, auth_store=auth)
            if arm == "ALDD_DAG"
            else None
        )

        node_sym_req: Dict[str, Set[int]] = {"u0_root": set()}
        k2_sym_req: Dict[str, Set[int]] = {"u0_root": set()}
        fam_memory_k1 = (np.zeros(TOTAL_DIM), (1.0 / tau_0) * np.eye(TOTAL_DIM))
        k1_has_src = False
        lattice_concepts: List[Set[int]] = []
        # K7b_FlatConceptIndexedModelBank: persistent multi-concept flat model bank (NO DAG edges!)
        k7b_bank: List[Dict[str, Any]] = []  # [{"intent": set, "eids": set, "mu": arr, "cov": arr}]

        solved_all = solved_rev = n_rev = q_all = q_rev = false_prunings = 0
        eval_log_losses: List[float] = []
        traj_log_losses: List[float] = []
        k2_max_diff = 0.0

        use_orig_order = (arm == "NoLearn_C0_OriginalOrder")

        for t_idx, _hidden_fam, orig_cands, shuf_cands, eval_cands in raw_tasks:
            cands = orig_cands if use_orig_order else shuf_cands
            is_rev = t_idx >= 3
            if is_rev:
                n_rev += 1

            # PUBLIC-ONLY sound certificate filter (ZERO hidden `fam`!)
            unref_indices = []
            for i, c in enumerate(cands):
                ref, _ = auth.is_hard_refuted("PUBLIC_DSL", "v1", c)
                cost["c_proof"] += 1
                if ref:
                    if c["y"] == 1:
                        false_prunings += 1
                else:
                    unref_indices.append(i)

            task_agg: Optional[BirthTimeSpecialistAggregator] = None
            k2_agg: Optional[BirthTimeSpecialistAggregator] = None
            n2b: Dict[str, int] = {}
            k2_n2b: Dict[str, int] = {}
            lat_bids: List[Tuple[int, Set[int]]] = []
            k7b_bids: List[Tuple[int, Dict[str, Any]]] = []

            if arm in ("ALDD_DAG", "ALDD_Tree", "ALDD_DAG_NoSemReuse", "ALDD_DAG_NoStatReuse"):
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                pnodes = sorted(graph.nodes.values(), key=lambda n: n.birth_id)
                n2b = {"u0_root": 0}
                for nd in pnodes:
                    if nd.birth_id != 0:
                        n2b[nd.node_id] = task_agg.register_expert(0)
                if k2_bank is not None:
                    k2_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                    k2_n2b = {"u0_root": 0}
                    for nd in pnodes:
                        if nd.birth_id != 0:
                            k2_n2b[nd.node_id] = k2_agg.register_expert(0)
            elif arm == "PositiveIntentBank":
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                for cset in lattice_concepts:
                    lat_bids.append((task_agg.register_expert(0), cset))
            elif arm == "K7b_FlatConceptIndexedModelBank":
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                for rec_k7b in k7b_bank:
                    k7b_bids.append((task_agg.register_expert(0), rec_k7b))
            elif arm == "K1_Flat_Centered_GroupARD":
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                b_k1 = task_agg.register_expert(0)

            queried: Set[int] = set()
            obs_x_list: List[np.ndarray] = []
            obs_y_list: List[float] = []
            obs_eids: List[str] = []
            solved = False
            q_used = 0
            pos_sym_seen: Optional[Set[int]] = None
            last_weights: Dict[int, float] = {}

            def _score_candidate(
                c_obj: Dict[str, Any],
                b_step: int,
                mu_root: np.ndarray,
                cov_root: np.ndarray,
                k1_cached: Optional[Tuple[np.ndarray, np.ndarray]],
                *,
                charge_cost: bool = True,
                do_k2: bool = False,
            ) -> Tuple[float, Dict[int, float], Dict[int, float]]:
                nonlocal k2_max_diff
                x, sym = c_obj["x"], c_obj["sym"]
                # UNIFIED ONLINE ROOT EXPERT ACROSS EVERY ARM!
                p_root = _probit_from_gauss(mu_root, cov_root, x, probit_scale=1.0)
                ap: Dict[int, float] = {}
                fp: Dict[int, float] = {}

                if arm in ("NoLearn_C0_OriginalOrder", "NoLearn_C0_RandomOrder"):
                    return 0.5, ap, fp
                if arm == "Root_Only":
                    if charge_cost:
                        cost["c_pred"] += 1
                    return p_root, ap, fp
                if arm in ("ALDD_DAG", "ALDD_Tree", "ALDD_DAG_NoSemReuse", "ALDD_DAG_NoStatReuse"):
                    assert task_agg is not None
                    ap[0] = p_root
                    if charge_cost:
                        cost["c_pred"] += 1
                    for nid, bid in n2b.items():
                        if bid == 0:
                            continue
                        if charge_cost:
                            cost["c_pred"] += 1
                        p_stat = 0.5 if arm == "ALDD_DAG_NoStatReuse" else graph.node_prob_predictive(nid, x)
                        s_fac = 1.0 if arm == "ALDD_DAG_NoSemReuse" else _sym_compat(node_sym_req.get(nid, set()), sym)
                        ap[bid] = min(1.0 - 1e-9, max(1e-9, _finite_prediction(p_stat * s_fac)))
                    p_i, _ = task_agg.predict(ap, b_step, clip_prob_eps=1e-12)
                    if do_k2 and k2_bank is not None and k2_agg is not None:
                        # TRUE K2_IndependentFlatReplay: computes independently from k2_bank.entries!
                        fp[0] = p_root
                        k2_cost["c_pred"] += 1
                        for nid, bid in k2_n2b.items():
                            if bid == 0:
                                continue
                            k2_cost["c_pred"] += 1
                            p_stat_k = k2_bank.node_prob_predictive(nid, x)
                            s_fac_k = _sym_compat(k2_sym_req.get(nid, set()), sym)
                            fp[bid] = min(1.0 - 1e-9, max(1e-9, _finite_prediction(p_stat_k * s_fac_k)))
                        p_f, _ = k2_agg.predict(fp, b_step, clip_prob_eps=1e-12)
                        k2_max_diff = _max_parity_difference(k2_max_diff, p_i, p_f)
                    return p_i, ap, fp
                if arm == "K1_Flat_Centered_GroupARD":
                    assert task_agg is not None and k1_cached is not None
                    if charge_cost:
                        cost["c_pred"] += 2
                    ap = {0: p_root, b_k1: _probit_from_gauss(k1_cached[0], k1_cached[1], x, probit_scale=1.0)}
                    p_i, _ = task_agg.predict(ap, b_step, clip_prob_eps=1e-12)
                    return p_i, ap, fp
                if arm == "PositiveIntentBank":
                    assert task_agg is not None
                    ap = {0: p_root}
                    if charge_cost:
                        cost["c_pred"] += 1
                    for lbid, cset in lat_bids:
                        if charge_cost:
                            cost["c_pred"] += 1
                        ap[lbid] = min(1.0 - 1e-9, max(1e-9, 0.5 * _sym_compat(cset, sym)))
                    p_i, _ = task_agg.predict(ap, b_step, clip_prob_eps=1e-12)
                    return p_i, ap, fp
                if arm == "K7b_FlatConceptIndexedModelBank":
                    # Matched persistent flat symbolic+statistical bank (NO DAG edges, cached posteriors!)
                    assert task_agg is not None
                    ap = {0: p_root}
                    if charge_cost:
                        cost["c_pred"] += 1
                    for kbid, rec_k in k7b_bids:
                        if charge_cost:
                            cost["c_pred"] += 1
                        p_stat = _probit_from_gauss(rec_k["mu"], rec_k["cov"], x, probit_scale=1.0)
                        s_fac = _sym_compat(rec_k["intent"], sym)
                        ap[kbid] = min(1.0 - 1e-9, max(1e-9, p_stat * s_fac))
                    p_i, _ = task_agg.predict(ap, b_step, clip_prob_eps=1e-12)
                    return p_i, ap, fp
                raise ValueError(f"Unknown W8 arm={arm!r}")

            for b_step in range(budget_B):
                rem = [i for i in unref_indices if i not in queried]
                if not rem:
                    break
                xs_sf = np.vstack(obs_x_list) if obs_x_list else np.zeros((0, TOTAL_DIM))
                ys_sf = np.asarray(obs_y_list, dtype=np.float64) if obs_y_list else np.zeros(0)

                # Cache candidate-independent fits ONCE per query step across ALL arms!
                mu_root, cov_root = _fit_ridge_from_xy(xs_sf, ys_sf, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                cost["c_fit"] += 1
                if k2_bank is not None:
                    k2_cost["c_fit"] += 1

                k1_cached: Optional[Tuple[np.ndarray, np.ndarray]] = None
                if arm == "K1_Flat_Centered_GroupARD":
                    if k1_has_src:
                        mu_k1, cov_k1, _, o_bf = _fit_group_selective_eb_prior(
                            fam_memory_k1[0], fam_memory_k1[1], xs_sf, ys_sf, tau_0=tau_0, sigma2=0.5, gamma=gamma_split
                        )
                        cost["c_bf"] += o_bf
                        cost["c_fit"] += 1
                        k1_cached = (mu_k1, cov_k1)
                    else:
                        k1_cached = (mu_root, cov_root)

                # On b_step == 0 of revisit tasks, evaluate isolated held-out pool (ZERO feedback to policy!)
                if b_step == 0 and is_rev:
                    for ec in eval_cands:
                        if auth.is_hard_refuted("PUBLIC_DSL", "v1", ec)[0]:
                            continue
                        p_ev, _, _ = _score_candidate(ec, b_step, mu_root, cov_root, k1_cached, charge_cost=False, do_k2=False)
                        eval_log_losses.append(bernoulli_log_loss(p_ev, float(ec["y"])))

                best_i, best_p = rem[0], -1.0
                best_ap: Dict[int, float] = {}
                best_fp: Dict[int, float] = {}
                for i in rem:
                    p_i, ap, fp = _score_candidate(cands[i], b_step, mu_root, cov_root, k1_cached, charge_cost=True, do_k2=True)
                    if p_i > best_p:
                        best_p, best_i = p_i, i
                        best_ap = ap
                        best_fp = fp

                queried.add(best_i)
                q_used += 1
                cost["c_query"] += 1
                cq = cands[best_i]
                y_obs = float(cq["y"])
                traj_log_losses.append(bernoulli_log_loss(best_p, y_obs))
                y_reg = 1.5 if y_obs > 0.5 else -0.5
                obs_x_list.append(cq["x"])
                obs_y_list.append(y_reg)
                obs_eids.append(
                    ledger.add(EvidenceRecord(f"w8_{regime}_{arm}_{seed}_{t_idx}_{b_step}", f"t{t_idx}", f"ep_{t_idx}", "v1", cq["x"], 0, y_reg, sigma2=0.5))
                )

                if task_agg is not None:
                    _, last_weights = task_agg.update(best_ap, y_obs, b_step, loss_fn=bernoulli_log_loss, eta=1.0)
                    if k2_bank is not None and k2_agg is not None:
                        k2_agg.update(best_fp, y_obs, b_step, loss_fn=bernoulli_log_loss, eta=1.0)

                if y_obs > 0.5:
                    solved = True
                    pos_attrs = {a for a in range(4) if cq["sym"][a] == 1}
                    pos_sym_seen = set(pos_attrs)
                    if pos_attrs and pos_attrs not in lattice_concepts:
                        meets = [c & pos_attrs for c in lattice_concepts if len(c & pos_attrs) >= 1 and (c & pos_attrs) not in lattice_concepts]
                        lattice_concepts.append(set(pos_attrs))
                        for mset in meets:
                            if mset not in lattice_concepts:
                                lattice_concepts.append(mset)
                    break

            if solved:
                solved_all += 1
                if is_rev:
                    solved_rev += 1
            q_all += q_used
            if is_rev:
                q_rev += q_used

            xs_ep = np.vstack(obs_x_list) if obs_x_list else np.zeros((0, TOTAL_DIM))
            ys_ep = np.asarray(obs_y_list, dtype=np.float64) if obs_y_list else np.zeros(0)

            # End-of-episode structural / memory update (ALL costs accounted honestly!)
            if arm in ("ALDD_DAG", "ALDD_Tree", "ALDD_DAG_NoSemReuse", "ALDD_DAG_NoStatReuse") and obs_eids:
                if len(graph.nodes) == 1:
                    nd0 = graph.add_specialized_node(
                        scope_id=f"ep_{t_idx}", sharing_mask=frozenset(range(N_GROUPS)), parent_id="u0_root",
                        evidence_ids=obs_eids, birth_time=t_idx + 1, creation_reason="w8_origin",
                    )
                    cost["c_fit"] += 1
                    cost["c_graph"] += 1
                    if pos_sym_seen is not None:
                        node_sym_req[nd0.node_id] = set(pos_sym_seen)
                    if k2_bank is not None:
                        k2_bank.on_node_birth(
                            node_id=nd0.node_id, birth_id=nd0.birth_id, birth_time=nd0.birth_time,
                            scope_id=nd0.scope_id, sharing_mask=nd0.sharing_mask,
                            parent_node_ids=nd0.parents, evidence_ids=nd0.evidence_ids, is_lca=False,
                        )
                        k2_cost["c_fit"] += 1
                        k2_cost["c_graph"] += len(k2_bank.entries)
                        if pos_sym_seen is not None:
                            k2_sym_req[nd0.node_id] = set(pos_sym_seen)
                else:
                    non_root = [
                        (last_weights.get(n2b[nid], 0.0), nid)
                        for nid in n2b
                        if nid != "u0_root" and not graph.nodes[nid].creation_reason.startswith("lca")
                    ]
                    best_w, best_nid = max(non_root, key=lambda kv: kv[0]) if non_root else (0.0, "u0_root")
                    src_n = graph.nodes[best_nid]
                    viol_fs, bfs_ep, o_bf = sequential_group_strip_bf(
                        src_n.posterior_mu, src_n.posterior_cov, src_n.sharing_mask, GROUP_SLICES,
                        xs_ep, ys_ep, tau_0=tau_0, sigma2=0.5, gamma=0.75,
                    )
                    cost["c_bf"] += o_bf
                    sym_conflict = (
                        arm != "ALDD_DAG_NoSemReuse"
                        and pos_sym_seen is not None
                        and best_nid in node_sym_req
                        and len(node_sym_req[best_nid] - pos_sym_seen) > 0
                    )
                    if (not viol_fs) and (not sym_conflict) and best_w >= 0.30 and best_nid != "u0_root":
                        src_n.evidence_ids.update(obs_eids)
                        cost["c_fit"] += 1
                        graph._refit_node(src_n, prior_ancestor_ids=src_n.parents, shared_extra_var=0.05)
                        if pos_sym_seen is not None:
                            node_sym_req[src_n.node_id] = (
                                set(pos_sym_seen) if src_n.node_id not in node_sym_req else (node_sym_req[src_n.node_id] & pos_sym_seen)
                            )
                        if k2_bank is not None:
                            k2_bank.on_evidence_attach(src_n.node_id, obs_eids, shared_extra_var=0.05)
                            k2_cost["c_fit"] += 1
                            k2_cost["c_graph"] += 1
                            if pos_sym_seen is not None:
                                k2_sym_req[src_n.node_id] = set(node_sym_req[src_n.node_id])
                    else:
                        strip_set = set(viol_fs)
                        if not strip_set and sym_conflict and bfs_ep:
                            # Data-driven strip of highest-BF group (ZERO hardcoded {4,5}!)
                            worst_g = max(bfs_ep.keys(), key=lambda g: bfs_ep[g].log_bf_local_over_share)
                            strip_set = {worst_g}
                        pre_nids = set(graph.nodes.keys())
                        anchor_version = src_n.version
                        pre_e_len = {nid: len(n.evidence_ids) for nid, n in graph.nodes.items()}
                        if strip_set and src_n.birth_id != 0:
                            lca, ch = graph.lift_strip_and_split(
                                source_node_id=src_n.node_id, stripped_groups=frozenset(strip_set),
                                new_scope_id=f"ep_{t_idx}", new_evidence_ids=obs_eids, birth_time=t_idx + 1, shared_extra_var=0.05,
                            )
                            cost["c_fit"] += 2
                            cost["c_fit"] += int(src_n.version != anchor_version)
                            cost["c_graph"] += 2
                            if pos_sym_seen is not None:
                                node_sym_req[ch.node_id] = set(pos_sym_seen)
                                src_req = node_sym_req.get(src_n.node_id)
                                node_sym_req[lca.node_id] = (src_req & pos_sym_seen) if src_req is not None else set(pos_sym_seen)
                        else:
                            ch = graph.add_specialized_node(
                                scope_id=f"ep_{t_idx}", sharing_mask=frozenset(range(N_GROUPS)), parent_id="u0_root",
                                evidence_ids=obs_eids, birth_time=t_idx + 1, creation_reason="w8_branch", shared_extra_var=0.05,
                            )
                            cost["c_fit"] += 1
                            cost["c_graph"] += 1
                            if pos_sym_seen is not None:
                                node_sym_req[ch.node_id] = set(pos_sym_seen)
                        if k2_bank is not None:
                            for old_nid, old_len in pre_e_len.items():
                                if len(graph.nodes[old_nid].evidence_ids) != old_len:
                                    k2_bank.on_evidence_attach(old_nid, graph.nodes[old_nid].evidence_ids, shared_extra_var=0.0)
                                    k2_cost["c_fit"] += 1
                                    k2_cost["c_graph"] += 1
                                if old_nid in node_sym_req:
                                    k2_sym_req[old_nid] = set(node_sym_req[old_nid])
                            for born in sorted([n for nid, n in graph.nodes.items() if nid not in pre_nids], key=lambda x: x.birth_id):
                                is_lca_b = born.creation_reason.startswith("lca")
                                k2_bank.on_node_birth(
                                    node_id=born.node_id, birth_id=born.birth_id, birth_time=born.birth_time,
                                    scope_id=born.scope_id, sharing_mask=born.sharing_mask,
                                    parent_node_ids=born.parents, evidence_ids=born.evidence_ids,
                                    is_lca=is_lca_b, shared_extra_var=(0.0 if is_lca_b else 0.05),
                                )
                                k2_cost["c_fit"] += 1
                                k2_cost["c_graph"] += len(k2_bank.entries)
                                if born.node_id in node_sym_req:
                                    k2_sym_req[born.node_id] = set(node_sym_req[born.node_id])
                            if src_n.version != anchor_version:
                                k2_bank.on_reparent(src_n.node_id, src_n.parents, shared_extra_var=0.05)
                                k2_cost["c_fit"] += 1
                                k2_cost["c_graph"] += len(k2_bank.entries)
            elif arm == "K1_Flat_Centered_GroupARD" and xs_ep.shape[0] > 0:
                cost["c_fit"] += 1
                fam_memory_k1 = _fit_ridge_from_xy(xs_ep, ys_ep, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                k1_has_src = True
            elif arm == "K7b_FlatConceptIndexedModelBank" and obs_eids:
                # Persistent concept-indexed flat model bank: matches existing intent or adds new flat entry!
                ep_intent = set(pos_sym_seen) if pos_sym_seen is not None else set()
                matched_idx: Optional[int] = None
                if ep_intent:
                    for idx_b, rec_k in enumerate(k7b_bank):
                        if rec_k["intent"] == ep_intent:
                            matched_idx = idx_b
                            break
                if matched_idx is not None:
                    rec_m = k7b_bank[matched_idx]
                    rec_m["eids"].update(obs_eids)
                    cost["c_fit"] += 1
                    cost["c_graph"] += 1
                    mu_m, cov_m, _, _, _ = fit_deduplicated_gaussian_posterior(
                        ledger, rec_m["eids"], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM)
                    )
                    rec_m["mu"], rec_m["cov"] = mu_m, cov_m
                else:
                    cost["c_fit"] += 1
                    cost["c_graph"] += len(k7b_bank) + 1
                    mu_n, cov_n, _, _, _ = fit_deduplicated_gaussian_posterior(
                        ledger, obs_eids, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM)
                    )
                    k7b_bank.append({"intent": ep_intent, "eids": set(obs_eids), "mu": mu_n, "cov": cov_n})

        cost["wall_ms"] = (time.perf_counter() - t0) * 1000.0
        k2_cost["wall_ms"] = cost["wall_ms"]
        res: Dict[str, Any] = {
            "solve_rate_all": solved_all / float(len(raw_tasks)),
            "solve_rate_revisit": solved_rev / float(max(1, n_rev)),
            "mean_queries_all": q_all / float(len(raw_tasks)),
            "mean_queries_revisit": q_rev / float(max(1, n_rev)),
            "isolated_eval_log_loss": float(np.mean(eval_log_losses)) if eval_log_losses else 0.0,
            "trajectory_log_loss": float(np.mean(traj_log_losses)) if traj_log_losses else 0.0,
            "false_prunings": false_prunings,
            "cost": cost,
        }
        if k2_bank is not None:
            res["k2_max_abs_diff"] = k2_max_diff
            res["k2_cost"] = k2_cost
        return res

    arms: List[str] = [
        "ALDD_DAG",
        "ALDD_Tree",
        "ALDD_DAG_NoSemReuse",
        "ALDD_DAG_NoStatReuse",
        "Root_Only",
        "NoLearn_C0_RandomOrder",
        "K1_Flat_Centered_GroupARD",
        "K7b_FlatConceptIndexedModelBank",
        "PositiveIntentBank",
    ]
    if regime == "W8a_ShuffledJoint":
        arms.insert(5, "NoLearn_C0_OriginalOrder")
    return {a: _run_search_arm(a) for a in arms}


SEQ_WORLDS: Tuple[str, ...] = (
    "W0_StationarySparseNull",
    "W1_CreamStripping",
    "W2_PivotExpansion_TrueVsSpurious",
    "W2b_IndependentHomonym",
    "W3_SpikeVsUniform_Multimodal",
    "W4_RecurrentMultiDepth_ABACBC",
    "W5_SparseAdversarialShift",
    "W7_NonLaminarOverlapping",
)
W8_REGIMES: Tuple[str, ...] = (
    "W8a_ShuffledJoint",
    "W8b_UnbiasedJoint",
    "W8_SymbolicDominant",
    "W8_StatisticalResidual",
)


def _mean_cost(runs: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    keys = ("c_bf", "c_fit", "c_pred", "c_graph", "c_proof", "c_query", "wall_ms")
    return {k: float(np.mean([r["cost"][k] for r in runs])) for k in keys}


def run_kill_screen(
    *,
    dev_seeds: Sequence[int] = tuple(range(3000, 3016)),
    qual_seeds: Sequence[int] = tuple(range(4000, 4032)),
    w0_null_seeds: Sequence[int] = tuple(range(5000, 5064)),
    gamma_split: float = 1.75,
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    def _run_cohort(seeds: Sequence[int]) -> Dict[str, Any]:
        seq_agg: Dict[str, Dict[str, Any]] = {}
        max_k2_diff_global = max_grad_ref_global = max_fisher_ref_global = 0.0

        for wn in SEQ_WORLDS:
            if wn == "W5_SparseAdversarialShift":
                per_seed = [evaluate_w5_paired_counterfactual(s, gamma_split=gamma_split) for s in seeds]
            else:
                per_seed = [evaluate_sequential_world(wn, s, gamma_split=gamma_split) for s in seeds]
            arms = list(per_seed[0].keys())
            arm_summary: Dict[str, Any] = {}
            for a in arms:
                vals_all = [r[a]["mse_all"] for r in per_seed]
                entry: Dict[str, Any] = {
                    "mse_all_mean": float(np.mean(vals_all)),
                    "mse_all_sd": float(np.std(vals_all, ddof=1)) if len(vals_all) > 1 else 0.0,
                    "mse_post_origin_mean": float(np.mean([r[a]["mse_post_origin"] for r in per_seed])),
                }
                if "nll_post_origin" in per_seed[0][a]:
                    entry["nll_post_origin_mean"] = float(np.mean([r[a]["nll_post_origin"] for r in per_seed]))
                if per_seed[0][a].get("mse_revisit") is not None:
                    entry["mse_revisit_mean"] = float(np.mean([r[a]["mse_revisit"] for r in per_seed]))
                if "cost" in per_seed[0][a]:
                    entry["cost_mean"] = _mean_cost([r[a] for r in per_seed])
                if "n_nodes" in per_seed[0][a]:
                    entry["n_nodes_mean"] = float(np.mean([r[a]["n_nodes"] for r in per_seed]))
                if "n_false_splits" in per_seed[0][a]:
                    entry["false_split_events_mean"] = float(np.mean([r[a]["n_false_splits"] for r in per_seed]))
                    entry["block_any_false_split_rate"] = float(np.mean([r[a]["any_false_split"] for r in per_seed]))
                if per_seed[0][a].get("first_shift_detect_step") is not None:
                    steps_det = [r[a]["first_shift_detect_step"] for r in per_seed if r[a].get("first_shift_detect_step") is not None]
                    entry["mean_shift_detect_step"] = float(np.mean(steps_det)) if steps_det else None
                if "max_abs_diff_vs_dag" in per_seed[0][a]:
                    md = float(max(r[a]["max_abs_diff_vs_dag"] for r in per_seed))
                    entry["max_abs_diff_vs_dag"] = md
                    max_k2_diff_global = max(max_k2_diff_global, md)
                if "max_grad_ref" in per_seed[0][a]:
                    max_grad_ref_global = max(max_grad_ref_global, float(max(r[a]["max_grad_ref"] for r in per_seed)))
                    max_fisher_ref_global = max(max_fisher_ref_global, float(max(r[a]["max_fisher_ref"] for r in per_seed)))
                arm_summary[a] = entry

            contrasts: Dict[str, Any] = {}
            pairs = [
                ("ALDD_DAG_vs_Root", "ALDD_DAG", "Root_Only", "mse_post_origin"),
                ("ALDD_DAG_vs_K1_GroupARD", "ALDD_DAG", "K1_Flat_Centered_GroupARD", "mse_post_origin"),
                ("ALDD_DAG_vs_K3_FixedDepths", "ALDD_DAG", "K3_Online_Stacking_FixedDepths", "mse_post_origin"),
                ("ALDD_DAG_vs_K4_PermInvBMA", "ALDD_DAG", "K4_PermutationInvariant_CompleteMask_BMA", "mse_post_origin"),
                ("ALDD_DAG_vs_K5_ExactMatchedStrip", "ALDD_DAG", "K5_ExactMatchedRandomStrip", "mse_post_origin"),
                ("ALDD_DAG_vs_K6_MultiSourceEB", "ALDD_DAG", "K6_MultiSource_EB_Bank", "mse_post_origin"),
                ("ALDD_DAG_vs_IncrClusterBMA", "ALDD_DAG", "IncrementalCluster_BMA", "mse_post_origin"),
                ("ALDD_DAG_vs_ALDD_Tree", "ALDD_DAG", "ALDD_Tree", "mse_post_origin"),
                ("RoleReserved_vs_ALDD_DAG", "ALDD_DAG_RoleReserved", "ALDD_DAG", "mse_post_origin"),
                ("LCAComputeOnly_vs_ALDD_DAG", "ALDD_DAG_LCAComputeOnly", "ALDD_DAG", "mse_post_origin"),
                ("RoleReserved_vs_M10", "ALDD_DAG_RoleReserved", "M10_Dynamic_Global", "mse_post_origin"),
                ("LCAComputeOnly_vs_M10", "ALDD_DAG_LCAComputeOnly", "M10_Dynamic_Global", "mse_post_origin"),
                ("NLL_ALDD_DAG_vs_Root", "ALDD_DAG", "Root_Only", "nll_post_origin"),
                ("NLL_ALDD_DAG_vs_K1", "ALDD_DAG", "K1_Flat_Centered_GroupARD", "nll_post_origin"),
                ("NLL_ALDD_DAG_vs_K6", "ALDD_DAG", "K6_MultiSource_EB_Bank", "nll_post_origin"),
                ("M01_vs_M00_SelectiveEffect", "M01_Static_Selective", "M00_Static_Global", "mse_post_origin"),
                ("M11_vs_M01_DynamicEffect", "M11_Dynamic_Selective", "M01_Static_Selective", "mse_post_origin"),
                ("M11_vs_M10_StripEffect", "M11_Dynamic_Selective", "M10_Dynamic_Global", "mse_post_origin"),
            ]
            for cname, a1, a2, mkey in pairs:
                contrasts[cname] = _paired_t_stats([r[a1][mkey] - r[a2][mkey] for r in per_seed])
            # Exact paired 2x2 factorial interaction Delta_int = (M11 - M10) - (M01 - M00)!
            contrasts["Factorial_2x2_Interaction_MSE"] = _paired_t_stats([
                (r["M11_Dynamic_Selective"]["mse_post_origin"] - r["M10_Dynamic_Global"]["mse_post_origin"])
                - (r["M01_Static_Selective"]["mse_post_origin"] - r["M00_Static_Global"]["mse_post_origin"])
                for r in per_seed
            ])
            if per_seed[0]["ALDD_DAG"].get("mse_revisit") is not None:
                for cname, a1, a2 in [
                    ("REVISIT_ALDD_DAG_vs_K1", "ALDD_DAG", "K1_Flat_Centered_GroupARD"),
                    ("REVISIT_ALDD_DAG_vs_K6", "ALDD_DAG", "K6_MultiSource_EB_Bank"),
                    ("REVISIT_ALDD_DAG_vs_IncrCluster", "ALDD_DAG", "IncrementalCluster_BMA"),
                    ("REVISIT_ALDD_DAG_vs_ALDD_Tree", "ALDD_DAG", "ALDD_Tree"),
                    ("REVISIT_RoleReserved_vs_ALDD_DAG", "ALDD_DAG_RoleReserved", "ALDD_DAG"),
                    ("REVISIT_LCAComputeOnly_vs_ALDD_DAG", "ALDD_DAG_LCAComputeOnly", "ALDD_DAG"),
                    ("REVISIT_LCAComputeOnly_vs_M10", "ALDD_DAG_LCAComputeOnly", "M10_Dynamic_Global"),
                ]:
                    contrasts[cname] = _paired_t_stats([r[a1]["mse_revisit"] - r[a2]["mse_revisit"] for r in per_seed])

            # Store compact per-seed raw vectors for independent statistical verification!
            raw_per_seed = {
                a: {
                    "mse_post_origin": [round(r[a]["mse_post_origin"], 6) for r in per_seed],
                    "nll_post_origin": [round(r[a]["nll_post_origin"], 6) for r in per_seed] if "nll_post_origin" in per_seed[0][a] else None,
                    "mse_revisit": [round(r[a]["mse_revisit"], 6) for r in per_seed] if per_seed[0][a].get("mse_revisit") is not None else None,
                }
                for a in arms
            }
            seq_agg[wn] = {"arms": arm_summary, "paired_contrasts": contrasts, "per_seed_raw": raw_per_seed}

        w6_runs = [evaluate_w6_scoped_barriers(s) for s in seeds]
        w6_summary = {
            "n_randomized_worlds": len(seeds),
            "aldd_false_prunings_pre_revoke_total": int(sum(r["aldd_false_prunings_pre_revoke"] for r in w6_runs)),
            "aldd_false_prunings_post_revoke_total": int(sum(r["aldd_false_prunings_post_revoke"] for r in w6_runs)),
            "aldd_false_prunings_total": int(sum(r["aldd_false_prunings"] for r in w6_runs)),
            "aldd_valid_pruning_retention_mean": float(np.mean([r["aldd_valid_pruning_retention_rate"] for r in w6_runs])),
            "aldd_post_revoke_retention_mean": float(np.mean([r["aldd_post_revoke_retention_rate"] for r in w6_runs])),
            "post_v2_prunings_total": int(sum(r["post_v2_prunings"] for r in w6_runs)),
            "unscoped_negcontrol_false_prunings_total": int(sum(r["unscoped_negcontrol_false_prunings"] for r in w6_runs)),
            "initial_cover_size": w6_runs[0]["initial_minimal_cover_size"],
            "post_revoke_cover_size": w6_runs[0]["post_revoke_cover_size"],
            "cover_compression_ratio": float(np.mean([r["cover_compression_ratio"] for r in w6_runs])),
            "tree_counter_revoke_ops": w6_runs[0]["tree_counter_revoke_ops"],
            "cover_materialize_ops_init": w6_runs[0]["cover_materialize_ops_init"],
            "cover_materialize_ops_post": w6_runs[0]["cover_materialize_ops_post"],
            "tree_lookup_ops_mean": float(np.mean([r["tree_lookup_ops"] for r in w6_runs])),
            "flat_linear_scan_ops_mean": float(np.mean([r["flat_linear_scan_ops"] for r in w6_runs])),
            "flat_hash_lookup_ops_mean": float(np.mean([r["flat_hash_lookup_ops"] for r in w6_runs])),
            "flat_hash_revoke_ops": w6_runs[0]["flat_hash_revoke_ops"],
        }

        w8_all_regimes: Dict[str, Any] = {}
        w8_aldd_fp_total = 0
        for reg in W8_REGIMES:
            w8_runs = [evaluate_w8_semantic_evidence_reuse(s, regime=reg, gamma_split=gamma_split) for s in seeds]
            w8_arm_sum: Dict[str, Any] = {}
            for a in w8_runs[0]:
                w8_arm_sum[a] = {
                    "solve_rate_all_mean": float(np.mean([r[a]["solve_rate_all"] for r in w8_runs])),
                    "solve_rate_revisit_mean": float(np.mean([r[a]["solve_rate_revisit"] for r in w8_runs])),
                    "mean_queries_all": float(np.mean([r[a]["mean_queries_all"] for r in w8_runs])),
                    "mean_queries_revisit": float(np.mean([r[a]["mean_queries_revisit"] for r in w8_runs])),
                    "isolated_eval_log_loss": float(np.mean([r[a]["isolated_eval_log_loss"] for r in w8_runs])),
                    "trajectory_log_loss": float(np.mean([r[a]["trajectory_log_loss"] for r in w8_runs])),
                    "false_prunings_total": int(sum(r[a]["false_prunings"] for r in w8_runs)),
                    "cost_mean": _mean_cost([r[a] for r in w8_runs]),
                }
                if "k2_max_abs_diff" in w8_runs[0][a]:
                    md = float(max(r[a]["k2_max_abs_diff"] for r in w8_runs))
                    w8_arm_sum[a]["k2_max_abs_diff"] = md
                    max_k2_diff_global = max(max_k2_diff_global, md)
            w8_aldd_fp_total += int(w8_arm_sum["ALDD_DAG"]["false_prunings_total"] + w8_arm_sum["ALDD_Tree"]["false_prunings_total"])
            w8_contrasts = {
                "REVISIT_SOLVE_ALDD_DAG_vs_NoLearnRandom": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["NoLearn_C0_RandomOrder"]["solve_rate_revisit"] for r in w8_runs]),
                "REVISIT_SOLVE_ALDD_DAG_vs_Root": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["Root_Only"]["solve_rate_revisit"] for r in w8_runs]),
                "REVISIT_SOLVE_ALDD_DAG_vs_K1": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["K1_Flat_Centered_GroupARD"]["solve_rate_revisit"] for r in w8_runs]),
                "REVISIT_SOLVE_ALDD_DAG_vs_K7b_FlatConceptBank": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["K7b_FlatConceptIndexedModelBank"]["solve_rate_revisit"] for r in w8_runs]),
                "REVISIT_SOLVE_ALDD_DAG_vs_PosIntentBank": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["PositiveIntentBank"]["solve_rate_revisit"] for r in w8_runs]),
                "REVISIT_QUERIES_ALDD_DAG_vs_K7b_FlatConceptBank": _paired_t_stats([r["ALDD_DAG"]["mean_queries_revisit"] - r["K7b_FlatConceptIndexedModelBank"]["mean_queries_revisit"] for r in w8_runs]),
                "REVISIT_QUERIES_ALDD_DAG_vs_PosIntentBank": _paired_t_stats([r["ALDD_DAG"]["mean_queries_revisit"] - r["PositiveIntentBank"]["mean_queries_revisit"] for r in w8_runs]),
                "ISO_NLL_ALDD_DAG_vs_K7b_FlatConceptBank": _paired_t_stats([r["ALDD_DAG"]["isolated_eval_log_loss"] - r["K7b_FlatConceptIndexedModelBank"]["isolated_eval_log_loss"] for r in w8_runs]),
                "ISO_NLL_ALDD_DAG_vs_PosIntentBank": _paired_t_stats([r["ALDD_DAG"]["isolated_eval_log_loss"] - r["PositiveIntentBank"]["isolated_eval_log_loss"] for r in w8_runs]),
            }
            w8_raw = {
                a: {
                    "solve_rate_revisit": [round(r[a]["solve_rate_revisit"], 6) for r in w8_runs],
                    "mean_queries_revisit": [round(r[a]["mean_queries_revisit"], 6) for r in w8_runs],
                    "isolated_eval_log_loss": [round(r[a]["isolated_eval_log_loss"], 6) for r in w8_runs],
                }
                for a in w8_runs[0]
            }
            w8_all_regimes[reg] = {"arms": w8_arm_sum, "paired_contrasts": w8_contrasts, "per_seed_raw": w8_raw}

        # Binding H1-H5 summary (explicitly includes W8a in H1 and W5 noninferiority margin!)
        h1_w4 = seq_agg["W4_RecurrentMultiDepth_ABACBC"]["paired_contrasts"]["ALDD_DAG_vs_K1_GroupARD"]
        h1_w1 = seq_agg["W1_CreamStripping"]["paired_contrasts"]["ALDD_DAG_vs_K1_GroupARD"]
        h1_w8a = w8_all_regimes["W8a_ShuffledJoint"]["paired_contrasts"]["REVISIT_SOLVE_ALDD_DAG_vs_K1"]
        h2_w4 = seq_agg["W4_RecurrentMultiDepth_ABACBC"]["paired_contrasts"]["ALDD_DAG_vs_K4_PermInvBMA"]
        aldd_w4_fits = seq_agg["W4_RecurrentMultiDepth_ABACBC"]["arms"]["ALDD_DAG"]["cost_mean"]["c_fit"]
        k4_w4_fits = seq_agg["W4_RecurrentMultiDepth_ABACBC"]["arms"]["K4_PermutationInvariant_CompleteMask_BMA"]["cost_mean"]["c_fit"]
        h3_w1 = seq_agg["W1_CreamStripping"]["paired_contrasts"]["ALDD_DAG_vs_K5_ExactMatchedStrip"]
        h3_w4 = seq_agg["W4_RecurrentMultiDepth_ABACBC"]["paired_contrasts"]["ALDD_DAG_vs_K5_ExactMatchedStrip"]
        h5_w7 = seq_agg["W7_NonLaminarOverlapping"]["paired_contrasts"]["ALDD_DAG_vs_ALDD_Tree"]
        w5_nll = seq_agg["W5_SparseAdversarialShift"]["paired_contrasts"]["NLL_ALDD_DAG_vs_Root"]

        hypotheses = {
            "H1_Dynamic_vs_FlatGroupARD_incl_W8a": {
                "W1_post_ci95": [h1_w1["ci95_low"], h1_w1["ci95_high"]],
                "W4_post_ci95": [h1_w4["ci95_low"], h1_w4["ci95_high"]],
                "W8a_revisit_solve_ci95": [h1_w8a["ci95_low"], h1_w8a["ci95_high"]],
                "supported": bool(h1_w1["ci95_high"] < 0.0 and h1_w4["ci95_high"] < 0.0 and h1_w8a["ci95_low"] > 0.0),
            },
            "H2_Dynamic_vs_PermInvCompleteMaskBMA": {
                "W4_mse_ci95": [h2_w4["ci95_low"], h2_w4["ci95_high"]],
                "W4_c_fit_ratio_aldd_over_k4": aldd_w4_fits / max(1.0, k4_w4_fits),
                "supported": bool(h2_w4["ci95_high"] < 0.0 and (aldd_w4_fits / max(1.0, k4_w4_fits)) < 0.25),
            },
            "H3_PivotStrip_vs_ExactMatchedRandomStrip": {
                "W1_mse_ci95": [h3_w1["ci95_low"], h3_w1["ci95_high"]],
                "W4_mse_ci95": [h3_w4["ci95_low"], h3_w4["ci95_high"]],
                "supported": bool(h3_w1["ci95_high"] < 0.0 and h3_w4["ci95_high"] < 0.0),
            },
            "H4_IndependentK2Parity_and_W6CoverCompression": {
                "max_k2_pred_diff": max_k2_diff_global,
                "independent_parity_pass": bool(max_k2_diff_global <= 1e-10),
                "W6_cover_compression_ratio": w6_summary["cover_compression_ratio"],
                "W6_note": "W6 cover compresses 6 leaves to 2 subtrees (0.333); Flat_HashSet achieves O(1) membership & delete.",
            },
            "H5_Isolated_DAG_vs_Tree_on_W7": {
                "W7_DAG_vs_Tree_ci95": [h5_w7["ci95_low"], h5_w7["ci95_high"]],
                "p_two_sided": h5_w7["p_two_sided"],
                "dag_beats_tree_on_nonlaminar": bool(h5_w7["ci95_high"] < 0.0),
            },
            "W5_RootFallback_NonInferiority_NLL": {
                "margin_delta_nats": W5_NI_MARGIN_NLL,
                "W5_NLL_diff_ci95": [w5_nll["ci95_low"], w5_nll["ci95_high"]],
                "noninferior": bool(w5_nll["ci95_high"] < W5_NI_MARGIN_NLL),
            },
        }

        return {
            "n_blocks": len(seeds),
            "seeds": list(seeds),
            "invariants": {
                "max_k2_pred_diff": max_k2_diff_global,
                "max_grad_main_on_refuted_norm": max_grad_ref_global,
                "max_fisher_refuted_norm": max_fisher_ref_global,
                "w6_aldd_false_prunings_total": w6_summary["aldd_false_prunings_total"],
                "w6_post_v2_prunings_total": w6_summary["post_v2_prunings_total"],
                "w8_aldd_false_prunings_total": w8_aldd_fp_total,
            },
            "sequential_worlds": seq_agg,
            "W6_ScopedBarrierConflict": w6_summary,
            "W8_Regimes": w8_all_regimes,
            "hypotheses_H1_H5": hypotheses,
        }

    dev_res = _run_cohort(dev_seeds)
    qual_res = _run_cohort(qual_seeds)

    # Dedicated 64-block fresh W0 null calibration check (5000..5063)!
    w0_null_runs = [evaluate_sequential_world("W0_StationarySparseNull", s, gamma_split=gamma_split) for s in w0_null_seeds]
    n_null = len(w0_null_seeds)
    k_any = int(sum(r["ALDD_DAG"]["any_false_split"] for r in w0_null_runs))
    p_hat = k_any / float(max(1, n_null))
    # Wilson 95% upper confidence bound for block-level any-false-split rate
    z = 1.959964
    wilson_ucb = (p_hat + z * z / (2 * n_null) + z * math.sqrt((p_hat * (1 - p_hat) + z * z / (4 * n_null)) / n_null)) / (1 + z * z / n_null)
    w0_null_summary = {
        "n_blocks": n_null,
        "seeds": list(w0_null_seeds),
        "gamma_split": gamma_split,
        "false_split_events_total": int(sum(r["ALDD_DAG"]["n_false_splits"] for r in w0_null_runs)),
        "false_split_events_mean": float(np.mean([r["ALDD_DAG"]["n_false_splits"] for r in w0_null_runs])),
        "blocks_with_any_false_split": k_any,
        "block_any_false_split_rate": p_hat,
        "block_any_false_split_wilson_ucb95": float(wilson_ucb),
        "aldd_mse_post_mean": float(np.mean([r["ALDD_DAG"]["mse_post_origin"] for r in w0_null_runs])),
        "root_mse_post_mean": float(np.mean([r["Root_Only"]["mse_post_origin"] for r in w0_null_runs])),
    }

    payload = {
        "protocol": "ALDD_V2_1_Gate1_5_Correctness_FairControls_FreshSeeds",
        "gamma_split": gamma_split,
        "role_budgets_default": ROLE_BUDGETS_DEFAULT,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dev_v2_1": dev_res,
        "qual_v2_1": qual_res,
        "w0_null_64": w0_null_summary,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2))
    return payload
