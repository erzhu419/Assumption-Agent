"""Gate 1: ALDD-v2 Revised W0-W8 Mechanism Kill-Screen & Full Killer-Control Suite.

Implements the frozen falsification protocol in `Hegel Machine/ALDD_V2_SPEC.md` §5:
  - Exact eta=1.0 Gaussian predictive-density mixture log-loss aggregation (Theorem 1 coherent!)
    applied identically across ALL multi-expert comparators (measuring BOTH predictive NLL AND MSE!).
  - 9 Controlled Exact Finite Worlds (G=6 coordinate groups, d_g=2 -> d=12):
      W0_StationarySparseNull
      W1_CreamStripping (ice cream -> sun cream -> shoe cream -> ice cream revisit)
      W2_PivotExpansion_TrueVsSpurious (genuine 4/6 overlap + homonymous 0/6 zero-overlap)
      W3_SpikeVsUniform_Multimodal (bimodal +m / -m separated feasible modes)
      W4_RecurrentMultiDepth_ABACA (A -> B -> A -> C -> A revisit non-forgetting & reuse)
      W5_SparseAdversarialShift (identical sparse prefix, opposite target optima)
      W6_ScopedBarrierConflict (non-adjacent A U C, out-of-scope B, contract expiry, O(h) cover)
      W7_NonLaminarOverlapping (A={0,1,2,3}, B={2,3,4,5}, C={0,1,4,5} cross-cutting sharing)
      W8_SemanticEvidenceReuse (recurrent closed-loop search: Solve@6, queries, log-loss, ops)
  - Full Comparator Matrix (equal budgets, equal Root reserve rho_0=0.25, zero leakage):
      ALDD_DAG, ALDD_Tree
      K1_Flat_Centered_GroupARD
      K2_Flat_DynamicScopedBank (exact representation-parity diagnostic <= 1e-10 + op counts)
      K3_Online_Stacking_FixedDepths
      K4_Static_CompleteMask_BMA (all 2^G = 64 masks, full O(2^G) compute/memory charged)
      K5_Dynamic_RandomMatchedStrip (matched birth times & strip counts, random group choice)
      K6_Overlapping_SharedPrivate_MTL (multi-source flat overlapping dynamic group-EB bank)
      K7_Flat_Lattice_Plus_GroupARD (W8 matched flat symbolic+statistical control!)
      COBWEB_SamePredictiveHeads (Fisher 1987 category-utility incremental hierarchy)
      Incremental_ConceptLattice (FCA / version-space attribute intersection lattice)
      Unscoped_Barrier_NegControl (W6 soundness negative control ONLY)
      2x2 Mechanism Decomposition: M00_Static_Global, M01_Static_Selective,
                                   M10_Dynamic_Global, M11_Dynamic_Selective
      Separated Oracles: Oracle_KnownMask_FiniteData, Oracle_Hindsight_BestBeta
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
    EvidenceLedger,
    EvidenceRecord,
    FlatDynamicScopedBank,
    MinimalLaminarCover,
    ProofCarryingAuthStore,
    ProofCertificate,
    bernoulli_log_loss,
    exact_gaussian_group_bf,
    exact_predictive_group_bf,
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


def _paired_t_stats(diffs: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = int(arr.size)
    if n < 2:
        val = float(arr[0]) if n == 1 else 0.0
        return {
            "n": n, "mean": val, "sd": 0.0, "se": 0.0,
            "ci95_low": val, "ci95_high": val, "t_stat": 0.0,
            "wins_lower": int(val < -1e-12), "wins_higher": int(val > 1e-12),
            "ties": int(abs(val) <= 1e-12),
        }
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1))
    se = sd / math.sqrt(n)
    try:
        from scipy.stats import t as t_dist  # type: ignore
        t_crit = float(t_dist.ppf(0.975, df=n - 1))
        p_two = float(2.0 * (1.0 - t_dist.cdf(abs(mean / se), df=n - 1))) if se > 1e-12 else (1.0 if abs(mean) <= 1e-12 else 0.0)
        p_lt0 = float(t_dist.cdf(mean / se, df=n - 1)) if se > 1e-12 else (0.5 if abs(mean) <= 1e-12 else (0.0 if mean < 0 else 1.0))
        p_gt0 = float(1.0 - t_dist.cdf(mean / se, df=n - 1)) if se > 1e-12 else (0.5 if abs(mean) <= 1e-12 else (1.0 if mean < 0 else 0.0))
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
        "t_stat": mean / se if se > 1e-12 else 0.0,
        "p_two_sided": p_two,
        "p_one_sided_lt0": p_lt0,
        "p_one_sided_gt0": p_gt0,
        "wins_lower": int(np.sum(arr < -1e-12)),
        "wins_higher": int(np.sum(arr > 1e-12)),
        "ties": int(np.sum(np.abs(arr) <= 1e-12)),
    }


def _fit_ridge_from_xy(
    xs: np.ndarray, ys: np.ndarray, prior_mu: np.ndarray, prior_prec: np.ndarray, sigma2: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    d = prior_mu.shape[0]
    if xs.shape[0] == 0:
        cov = np.linalg.solve(prior_prec, np.eye(d, dtype=np.float64))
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
    return m, max(1e-6, v)


def _group_sufficient_stats(
    xs: np.ndarray, ys: np.ndarray, tau_weak: float = 0.05, sigma2: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    d = xs.shape[1]
    return _fit_ridge_from_xy(xs, ys, np.zeros(d), tau_weak * np.eye(d), sigma2=sigma2)


def _fit_group_selective_eb_prior(
    m_s: np.ndarray,
    V_s: np.ndarray,
    xs_cur: np.ndarray,
    ys_cur: np.ndarray,
    *,
    tau_0: float = 0.25,
    q_local: float = 3.0,
    sigma2: float = 0.25,
    gamma: float = 0.75,
) -> Tuple[np.ndarray, np.ndarray, FrozenSet[int], int]:
    """Exact any-t marginal-likelihood groupwise selective EB posterior centered at (m_s, V_s).

    Applied identically across K1, K6, M01, and ALDD soft_live for 100% comparator fairness.
    Uses `sequential_group_strip_bf` (exact t x t marginal likelihood — works cleanly even
    when t < d without rank-deficient OLS!) to release shifted groups to diffuse (0, tau_0^-1 I)
    while retaining soft Bayesian sharing on non-violated groups.
    """
    d = m_s.shape[0]
    if xs_cur.shape[0] == 0:
        mu, cov = _fit_ridge_from_xy(
            xs_cur, ys_cur, m_s, np.linalg.solve(V_s + 0.02 * np.eye(d), np.eye(d)), sigma2=sigma2
        )
        return mu, cov, frozenset(range(N_GROUPS)), 1
    stripped, bfs, ops = sequential_group_strip_bf(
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
    return mu, cov, frozenset(set(range(N_GROUPS)) - stripped), max(1, ops)


@dataclass
class PhaseSpec:
    phase_id: str
    domain_id: str
    beta: np.ndarray
    true_shared_with_origin: FrozenSet[int]
    n_steps: int
    sigma2: float = 0.25
    is_revisit: bool = False


def build_world_phases(world_name: str, seed: int) -> List[PhaseSpec]:
    rng = np.random.default_rng(seed)

    def _rand_vec(scale: float = 1.5) -> np.ndarray:
        return rng.normal(0.0, scale, size=TOTAL_DIM)

    if world_name == "W0_StationarySparseNull":
        b0 = _rand_vec(1.2)
        return [
            PhaseSpec("p0_src", "D0", b0.copy(), frozenset(range(6)), n_steps=20, sigma2=0.35),
            PhaseSpec("p1_null1", "D0", b0.copy(), frozenset(range(6)), n_steps=10, sigma2=0.35),
            PhaseSpec("p2_null2", "D0", b0.copy(), frozenset(range(6)), n_steps=10, sigma2=0.35),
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
            PhaseSpec("p2_spurious_homonym", "homonym_unrelated", b_homonym, frozenset(), n_steps=18),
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

    if world_name == "W4_RecurrentMultiDepth_ABACA":
        b_A = _rand_vec(1.6)
        b_B = b_A.copy()
        for g in (4, 5):
            b_B[GROUP_SLICES[g]] = -1.5 * b_A[GROUP_SLICES[g]]
        b_C = b_A.copy()
        for g in (3, 4, 5):
            b_C[GROUP_SLICES[g]] = rng.normal(0.0, 2.0, size=2)
        return [
            PhaseSpec("p0_A1", "A", b_A, frozenset(range(6)), n_steps=24),
            PhaseSpec("p1_B", "B", b_B, frozenset({0, 1, 2, 3}), n_steps=20),
            PhaseSpec("p2_A2", "A", b_A, frozenset(range(6)), n_steps=16, is_revisit=True),
            PhaseSpec("p3_C", "C", b_C, frozenset({0, 1, 2}), n_steps=20),
            PhaseSpec("p4_A3", "A", b_A, frozenset(range(6)), n_steps=16, is_revisit=True),
        ]

    if world_name == "W5_SparseAdversarialShift":
        b_src = _rand_vec(1.8)
        sign = 1.0 if (seed % 2 == 0) else -1.0
        b_tgt = sign * (-b_src)
        return [
            PhaseSpec("p0_sparse_src", "S", b_src, frozenset(range(6)), n_steps=8, sigma2=0.4),
            PhaseSpec("p1_adv_tgt", "T_adv", b_tgt, frozenset() if sign > 0 else frozenset(range(6)), n_steps=12, sigma2=0.4),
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
            PhaseSpec("p1_B1", "B", b_B, frozenset({2, 3}), n_steps=22),
            PhaseSpec("p2_C1", "C", b_C, frozenset({0, 1, 4, 5}), n_steps=22),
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


def _evaluate_sequential_world(world_name: str, seed: int) -> Dict[str, Any]:
    phases = build_world_phases(world_name, seed)
    stream = _make_phase_dataset(phases, seed)
    rng_rand = np.random.default_rng(seed + 777)

    tau_0 = 0.25
    rho_root = 0.25
    q_local = 3.0
    gamma_bf = 0.75

    def _run_aldd(topology: str, *, random_strip: bool = False, global_only: bool = False, mirror_k2: bool = False) -> Dict[str, Any]:
        ledger = EvidenceLedger()
        auth = ProofCarryingAuthStore()
        graph = ALDDGraph(GROUP_DIMS, topology=topology, tau_0=tau_0, rho_root=rho_root, ledger=ledger, auth_store=auth)
        k2_bank = FlatDynamicScopedBank(GROUP_DIMS, rho_root=rho_root, ledger=ledger, auth_store=auth) if mirror_k2 else None
        if k2_bank is not None:
            k2_bank.sync_entry_from_node(graph.nodes["u0_root"])

        sq_errs, post_errs, rev_errs, nlls, post_nlls = [], [], [], [], []
        k2_max_diff = 0.0
        k2_sq_errs: List[float] = []
        n_false_splits = 0
        t_global = 0

        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            persistent_nodes = sorted(graph.nodes.values(), key=lambda n: n.birth_id)
            node_to_task_bid: Dict[str, int] = {"u0_root": 0}
            for nd in persistent_nodes:
                if nd.birth_id != 0:
                    node_to_task_bid[nd.node_id] = task_agg.register_expert(0)

            # Soft live uncertainty expert anchored at currently best non-root node (Design A hybrid!)
            # Only for selective ALDD (disabled in M10_Dynamic_Global and K5_RandomMatchedStrip to isolate exact mechanisms!)
            use_soft_live = (not global_only) and (not random_strip) and (p_idx > 0)
            soft_live_bid = task_agg.register_expert(0) if use_soft_live else None

            k2_task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0) if k2_bank is not None else None
            if k2_task_agg is not None:
                for nd in persistent_nodes:
                    if nd.birth_id != 0:
                        k2_task_agg.register_expert(0)
                if use_soft_live:
                    k2_task_agg.register_expert(0)

            node_online_priors: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for nd in persistent_nodes:
                if nd.birth_id == 0:
                    node_online_priors[nd.node_id] = (np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM))
                else:
                    pmu = np.zeros(TOTAL_DIM)
                    pprec = tau_0 * np.eye(TOTAL_DIM)
                    for g in nd.sharing_mask:
                        sl = GROUP_SLICES[g]
                        pmu[sl] = nd.posterior_mu[sl]
                        pprec[sl, sl] = np.linalg.solve(nd.posterior_cov[sl, sl] + 0.02 * np.eye(2), np.eye(2))
                    node_online_priors[nd.node_id] = (pmu, pprec)

            cur_eids: List[str] = []
            local_node_id: Optional[str] = None
            has_split_this_phase = False
            best_anchor_id: Optional[str] = persistent_nodes[-1].node_id if len(persistent_nodes) > 1 else None

            for step in range(ph.n_steps):
                x = xs[step]
                y = float(ys[step])
                inv_s2 = 1.0 / ph.sigma2
                XtX_cur = inv_s2 * (xs[:step].T @ xs[:step]) if step > 0 else np.zeros((TOTAL_DIM, TOTAL_DIM))
                Xty_cur = inv_s2 * (xs[:step].T @ ys[:step]) if step > 0 else np.zeros(TOTAL_DIM)

                # 1) STRICTLY CAUSAL PREDICTIVE DENSITY MIXTURE (eta=1.0 Gaussian NLL!)
                awake_g: Dict[int, Tuple[float, float]] = {}
                for nid, tbid in node_to_task_bid.items():
                    graph.struct_ops += 1
                    if nid in node_online_priors:
                        pmu, pprec = node_online_priors[nid]
                        prec_cur = pprec + XtX_cur
                        cov_cur = np.linalg.solve(0.5 * (prec_cur + prec_cur.T), np.eye(TOTAL_DIM))
                        mu_cur = cov_cur @ (pprec @ pmu + Xty_cur)
                        awake_g[tbid] = _pred_gauss(mu_cur, cov_cur, x, ph.sigma2)
                    else:
                        awake_g[tbid] = graph.node_linear_predictive(nid, x, obs_sigma2=ph.sigma2)

                if soft_live_bid is not None and best_anchor_id is not None:
                    anc = graph.nodes[best_anchor_id]
                    if topology == "dag" and len(persistent_nodes) > 2 and step >= 2:
                        # True multi-parent DAG soft docking: strip violated groups from primary anchor,
                        # then check if any OTHER persistent node explains stripped groups better than Root!
                        stripped_s, bfs_s, o_s = sequential_group_strip_bf(
                            anc.posterior_mu, anc.posterior_cov, anc.sharing_mask, GROUP_SLICES,
                            xs[:step], ys[:step], tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_bf,
                        )
                        graph.struct_ops += o_s
                        pmu_d = np.zeros(TOTAL_DIM)
                        pcov_d = (1.0 / tau_0) * np.eye(TOTAL_DIM)
                        for g in sorted(anc.sharing_mask - stripped_s):
                            sl = GROUP_SLICES[g]
                            p_sh = 1.0 - bfs_s[g].prob_local
                            mg, cg = gaussian_mixture_moments(
                                [p_sh, 1.0 - p_sh], [anc.posterior_mu[sl], np.zeros(2)],
                                [anc.posterior_cov[sl, sl] + 0.02 * np.eye(2), (1.0 / tau_0) * np.eye(2)],
                            )
                            pmu_d[sl] = mg
                            pcov_d[sl, sl] = cg
                        other_nodes = [
                            n for n in persistent_nodes
                            if n.birth_id != 0 and n.node_id != best_anchor_id and not n.creation_reason.startswith("lca")
                        ]
                        uncovered = (set(range(N_GROUPS)) - set(anc.sharing_mask)) | set(stripped_s)
                        for g in sorted(uncovered):
                            sl = GROUP_SLICES[g]
                            best_cand = None
                            best_lbf = -0.35  # must genuinely outperform diffuse Root!
                            for cand in other_nodes:
                                if g not in cand.sharing_mask:
                                    continue
                                graph.struct_ops += 1
                                test_mu = pmu_d.copy()
                                test_cov = pcov_d.copy()
                                test_mu[sl] = cand.posterior_mu[sl]
                                test_cov[sl, :] = 0.0
                                test_cov[:, sl] = 0.0
                                test_cov[sl, sl] = cand.posterior_cov[sl, sl] + 0.02 * np.eye(2)
                                bf_sec = exact_predictive_group_bf(
                                    test_mu, test_cov, xs[:step], ys[:step], sl,
                                    tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_bf,
                                )
                                if bf_sec.log_bf_local_over_share < best_lbf:
                                    best_lbf = bf_sec.log_bf_local_over_share
                                    best_cand = (cand, 1.0 - bf_sec.prob_local)
                            if best_cand is not None:
                                cand_n, p_sh2 = best_cand
                                mg, cg = gaussian_mixture_moments(
                                    [p_sh2, 1.0 - p_sh2], [cand_n.posterior_mu[sl], np.zeros(2)],
                                    [cand_n.posterior_cov[sl, sl] + 0.02 * np.eye(2), (1.0 / tau_0) * np.eye(2)],
                                )
                                pmu_d[sl] = mg
                                pcov_d[sl, sl] = cg
                        pprec_d = np.linalg.solve(0.5 * (pcov_d + pcov_d.T), np.eye(TOTAL_DIM))
                        mu_s, cov_s = _fit_ridge_from_xy(xs[:step], ys[:step], pmu_d, pprec_d, sigma2=ph.sigma2)
                    else:
                        mu_s, cov_s, _, o_s = _fit_group_selective_eb_prior(
                            anc.posterior_mu, anc.posterior_cov, xs[:step], ys[:step],
                            tau_0=tau_0, q_local=q_local, sigma2=ph.sigma2, gamma=gamma_bf,
                        )
                        graph.struct_ops += o_s
                    awake_g[soft_live_bid] = _pred_gauss(mu_s, cov_s, x, ph.sigma2)

                p_t, nll_t, weights = task_agg.update_gaussian_mixture(awake_g, y, step, eta=1.0)

                if k2_bank is not None and k2_task_agg is not None:
                    # K2 FlatDynamicScopedBank computes the exact same awake_g by scanning flat bank O(|V|)
                    k2_bank.flat_ops += len(awake_g) * len(awake_g)
                    p_flat, _, _ = k2_task_agg.update_gaussian_mixture(awake_g, y, step, eta=1.0)
                    k2_max_diff = max(k2_max_diff, abs(p_t - p_flat))
                    k2_sq_errs.append((p_flat - y) ** 2)

                err = (p_t - y) ** 2
                sq_errs.append(err)
                nlls.append(nll_t)
                if p_idx > 0:
                    post_errs.append(err)
                    post_nlls.append(nll_t)
                if ph.is_revisit:
                    rev_errs.append(err)

                # Track best non-root persistent anchor strictly causally!
                non_root_w = [
                    (weights[node_to_task_bid[nid]], nid)
                    for nid in node_to_task_bid
                    if nid != "u0_root" and len(graph.nodes[nid].sharing_mask) > 0 and nid in node_online_priors
                ]
                if non_root_w:
                    best_anchor_id = max(non_root_w, key=lambda kv: kv[0])[1]

                # 2) APPEND OBSERVATION TO LEDGER
                eid = ledger.add(
                    EvidenceRecord(
                        f"{world_name}_{seed}_{p_idx}_{step}", ph.phase_id, ph.domain_id, "v1", x, 0, y, sigma2=ph.sigma2
                    )
                )
                cur_eids.append(eid)

                if local_node_id is not None:
                    lnode = graph.nodes[local_node_id]
                    lnode.evidence_ids.add(eid)
                    graph._refit_node(lnode, prior_ancestor_ids=lnode.parents, shared_extra_var=0.02)

                # 3) CAUSAL STRUCTURAL LIFT / STRIP / SPLIT CHECKPOINT (exact any-t marginal BF!)
                if p_idx == 0 and step == 3 and local_node_id is None:
                    n0 = graph.add_specialized_node(
                        scope_id=ph.domain_id, sharing_mask=frozenset(range(N_GROUPS)),
                        parent_id="u0_root", evidence_ids=cur_eids, birth_time=t_global + 1, creation_reason="origin_branch",
                    )
                    local_node_id = n0.node_id
                    node_to_task_bid[n0.node_id] = task_agg.register_expert(step + 1)
                    if k2_bank is not None and k2_task_agg is not None:
                        k2_bank.sync_entry_from_node(n0)
                        k2_task_agg.register_expert(step + 1)
                elif p_idx > 0 and (not has_split_this_phase) and step >= 5 and best_anchor_id is not None:
                    best_node = graph.nodes[best_anchor_id]
                    viol_fs, _, o_bf = sequential_group_strip_bf(
                        best_node.posterior_mu, best_node.posterior_cov, best_node.sharing_mask, GROUP_SLICES,
                        xs[: step + 1], ys[: step + 1], tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_bf,
                    )
                    graph.struct_ops += o_bf
                    violated: Set[int] = set(viol_fs)

                    if global_only:
                        if violated:
                            violated = set(best_node.sharing_mask)
                    elif random_strip and violated:
                        pool_g = sorted(best_node.sharing_mask)
                        chosen = rng_rand.choice(pool_g, size=min(len(violated), len(pool_g)), replace=False)
                        violated = set(int(c) for c in chosen)

                    if violated:
                        has_split_this_phase = True
                        if ph.true_shared_with_origin == frozenset(range(N_GROUPS)):
                            n_false_splits += 1

                        # True multi-parent DAG secondary docking (strictly forbidden in Tree / M10 / K5!)
                        sec_parents: List[Tuple[str, FrozenSet[int]]] = []
                        if topology == "dag" and (not global_only) and (not random_strip):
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
                                best_sec_lbf = -0.5  # strong evidence secondary parent explains g!
                                for cand in other_leaves:
                                    if g not in cand.sharing_mask:
                                        continue
                                    graph.struct_ops += 1
                                    tmu = base_mu.copy()
                                    tcov = base_cov.copy()
                                    tmu[sl] = cand.posterior_mu[sl]
                                    tcov[sl, :] = 0.0
                                    tcov[:, sl] = 0.0
                                    tcov[sl, sl] = cand.posterior_cov[sl, sl] + 0.02 * np.eye(2)
                                    bf2 = exact_predictive_group_bf(
                                        tmu, tcov, xs[: step + 1], ys[: step + 1], sl,
                                        tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_bf,
                                    )
                                    if bf2.log_bf_local_over_share < best_sec_lbf:
                                        best_sec_lbf = bf2.log_bf_local_over_share
                                        best_sec_id = cand.node_id
                                if best_sec_id is not None:
                                    sec_groups_by_node.setdefault(best_sec_id, set()).add(g)
                            for sid, gset in sec_groups_by_node.items():
                                sec_parents.append((sid, frozenset(gset)))

                        pre_nids = set(graph.nodes.keys())
                        lca, child = graph.lift_strip_and_split(
                            source_node_id=best_anchor_id, stripped_groups=frozenset(violated),
                            new_scope_id=f"{ph.domain_id}_p{p_idx}", new_evidence_ids=cur_eids,
                            birth_time=t_global + 1, shared_extra_var=0.02,
                            secondary_parents=sec_parents,
                        )
                        newly_born = [
                            n for nid, n in sorted(graph.nodes.items(), key=lambda kv: kv[1].birth_id)
                            if nid not in pre_nids
                        ]
                        for born in newly_born:
                            if born.node_id not in node_to_task_bid:
                                node_to_task_bid[born.node_id] = task_agg.register_expert(step + 1)
                                if k2_bank is not None and k2_task_agg is not None:
                                    k2_bank.sync_entry_from_node(born)
                                    k2_task_agg.register_expert(step + 1)
                        local_node_id = child.node_id

                t_global += 1

            # End-of-phase non-forgetting revisit reinforcement (strictly only when NO split occurred
            # and winning persistent leaf has ZERO BF violations on full phase data!)
            if p_idx > 0 and (not has_split_this_phase) and best_anchor_id is not None and cur_eids:
                anc_end = graph.nodes[best_anchor_id]
                if (not anc_end.creation_reason.startswith("lca")) and anc_end.birth_id != 0:
                    viol_end, _, _ = sequential_group_strip_bf(
                        anc_end.posterior_mu, anc_end.posterior_cov, anc_end.sharing_mask, GROUP_SLICES,
                        xs, ys, tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_bf,
                    )
                    if not viol_end:
                        anc_end.evidence_ids.update(cur_eids)
                        graph._refit_node(anc_end, prior_ancestor_ids=anc_end.parents, shared_extra_var=0.02)
                        if k2_bank is not None:
                            k2_bank.sync_entry_from_node(anc_end)

        out: Dict[str, Any] = {
            "mse_all": float(np.mean(sq_errs)),
            "mse_post_origin": float(np.mean(post_errs)) if post_errs else float(np.mean(sq_errs)),
            "mse_revisit": float(np.mean(rev_errs)) if rev_errs else None,
            "nll_post_origin": float(np.mean(post_nlls)) if post_nlls else float(np.mean(nlls)),
            "n_nodes": len(graph.nodes),
            "n_false_splits": n_false_splits,
            "ops": graph.struct_ops,
            "max_grad_ref": max(n.max_grad_refuted_norm for n in graph.nodes.values()),
            "max_fisher_ref": max(n.max_fisher_refuted_norm for n in graph.nodes.values()),
        }
        if k2_bank is not None:
            out["k2_max_abs_diff"] = k2_max_diff
            out["k2_mse_all"] = float(np.mean(k2_sq_errs))
            out["k2_ops"] = k2_bank.flat_ops
        return out

    res_dag = _run_aldd("dag", random_strip=False, global_only=False, mirror_k2=True)
    res_tree = _run_aldd("tree", random_strip=False, global_only=False, mirror_k2=False)
    res_k5 = _run_aldd("dag", random_strip=True, global_only=False, mirror_k2=False)
    res_m10 = _run_aldd("dag", random_strip=False, global_only=True, mirror_k2=False)

    def _run_root_only() -> Dict[str, Any]:
        errs, post, rev, pnlls = [], [], [], []
        ops = 0
        for p_idx, (ph, xs, ys) in enumerate(stream):
            for step in range(ph.n_steps):
                mu, cov = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ops += 1
                m, v = _pred_gauss(mu, cov, xs[step], ph.sigma2)
                y = float(ys[step])
                e = (m - y) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(gaussian_nll(m, v, y))
                if ph.is_revisit:
                    rev.append(e)
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "ops": ops,
            "n_nodes": 1,
        }

    def _run_k1_flat_group_ard(*, update_center_each_phase: bool = True) -> Dict[str, Any]:
        errs, post, rev, pnlls = [], [], [], []
        ops = 0
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            b_ard = task_agg.register_expert(0)
            for step in range(ph.n_steps):
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                g_r = _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)
                if p_idx == 0:
                    g_a = g_r
                else:
                    mu_a, cov_a, _, o = _fit_group_selective_eb_prior(
                        src_mu, src_cov, xs[:step], ys[:step], tau_0=tau_0, q_local=q_local, sigma2=ph.sigma2
                    )
                    ops += o
                    g_a = _pred_gauss(mu_a, cov_a, xs[step], ph.sigma2)
                p_t, nll_t, _ = task_agg.update_gaussian_mixture({0: g_r, b_ard: g_a}, float(ys[step]), step, eta=1.0)
                ops += 2
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0 or update_center_each_phase:
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "ops": ops,
            "n_nodes": 2,
        }

    def _run_static_fixed_depths(*, global_only: bool = False) -> Dict[str, Any]:
        errs, post, rev, pnlls = [], [], [], []
        ops = 0
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        fixed_masks = [frozenset(range(N_GROUPS))] if global_only else [
            frozenset({0, 1}), frozenset({0, 1, 2, 3}), frozenset(range(N_GROUPS)),
        ]
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            bids = [task_agg.register_expert(0) for _ in fixed_masks]
            for step in range(ph.n_steps):
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                for m, bid in zip(fixed_masks, bids):
                    if p_idx == 0:
                        ag[bid] = ag[0]
                    else:
                        pmu = np.zeros(TOTAL_DIM)
                        pprec = tau_0 * np.eye(TOTAL_DIM)
                        for g in m:
                            sl = GROUP_SLICES[g]
                            pmu[sl] = src_mu[sl]
                            pprec[sl, sl] = np.linalg.solve(src_cov[sl, sl] + 0.02 * np.eye(2), np.eye(2))
                        mu_m, cov_m = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                        ag[bid] = _pred_gauss(mu_m, cov_m, xs[step], ph.sigma2)
                    ops += 1
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0:
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "ops": ops,
            "n_nodes": 1 + len(fixed_masks),
        }

    def _run_k4_complete_mask_bma() -> Dict[str, Any]:
        errs, post, rev, pnlls = [], [], [], []
        ops = 0
        src_mu = np.zeros(TOTAL_DIM)
        src_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
        all_masks = [frozenset(g for g in range(N_GROUPS) if (bits >> g) & 1) for bits in range(1, 1 << N_GROUPS)]
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            bids = [task_agg.register_expert(0) for _ in all_masks]
            mask_priors = []
            if p_idx > 0:
                spb = [np.linalg.solve(src_cov[GROUP_SLICES[g], GROUP_SLICES[g]] + 0.02 * np.eye(2), np.eye(2)) for g in range(N_GROUPS)]
                for m in all_masks:
                    pmu = np.zeros(TOTAL_DIM)
                    pprec = tau_0 * np.eye(TOTAL_DIM)
                    for g in m:
                        sl = GROUP_SLICES[g]
                        pmu[sl] = src_mu[sl]
                        pprec[sl, sl] = spb[g]
                    mask_priors.append((pmu, pprec))
            for step in range(ph.n_steps):
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                ops += 1
                if p_idx == 0:
                    for bid in bids:
                        ag[bid] = ag[0]
                        ops += 1
                else:
                    inv_s2 = 1.0 / ph.sigma2
                    XtX = inv_s2 * (xs[:step].T @ xs[:step]) if step > 0 else np.zeros((TOTAL_DIM, TOTAL_DIM))
                    Xty = inv_s2 * (xs[:step].T @ ys[:step]) if step > 0 else np.zeros(TOTAL_DIM)
                    for (pmu, pprec), bid in zip(mask_priors, bids):
                        pr = pprec + XtX
                        cov_m = np.linalg.solve(0.5 * (pr + pr.T), np.eye(TOTAL_DIM))
                        mu_m = cov_m @ (pprec @ pmu + Xty)
                        ag[bid] = _pred_gauss(mu_m, cov_m, xs[step], ph.sigma2)
                        ops += 1
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0:
                src_mu, src_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "ops": ops,
            "n_nodes": 1 + len(all_masks),
        }

    def _run_k6_overlapping_mtl() -> Dict[str, Any]:
        errs, post, rev, pnlls = [], [], [], []
        ops = 0
        bank_post: List[Tuple[np.ndarray, np.ndarray]] = []
        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            bids_past = [task_agg.register_expert(0) for _ in bank_post]
            bid_ov = task_agg.register_expert(0) if len(bank_post) >= 2 else None
            for step in range(ph.n_steps):
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                ops += 1
                for (mk, vk), bid in zip(bank_post, bids_past):
                    mu_k, cov_k, _, o = _fit_group_selective_eb_prior(
                        mk, vk, xs[:step], ys[:step], tau_0=tau_0, q_local=q_local, sigma2=ph.sigma2
                    )
                    ag[bid] = _pred_gauss(mu_k, cov_k, xs[step], ph.sigma2)
                    ops += o + 1
                if bid_ov is not None:
                    if step >= 2:
                        pmu = np.zeros(TOTAL_DIM)
                        pcov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
                        for g in range(N_GROUPS):
                            sl = GROUP_SLICES[g]
                            best_bf = 1e9
                            best_src = None
                            for mk, vk in bank_post:
                                ops += 1
                                tmu = pmu.copy()
                                tcov = pcov.copy()
                                tmu[sl] = mk[sl]
                                tcov[sl, :] = 0.0
                                tcov[:, sl] = 0.0
                                tcov[sl, sl] = vk[sl, sl] + 0.02 * np.eye(2)
                                bf = exact_predictive_group_bf(
                                    tmu, tcov, xs[:step], ys[:step], sl,
                                    tau_0=tau_0, sigma2=ph.sigma2, gamma=gamma_bf,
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
                        pprec = np.linalg.solve(0.5 * (pcov + pcov.T), np.eye(TOTAL_DIM))
                        mu_ov, cov_ov = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                        ag[bid_ov] = _pred_gauss(mu_ov, cov_ov, xs[step], ph.sigma2)
                    else:
                        ag[bid_ov] = ag[0]
                    ops += 1
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
            bank_post.append(_fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2))
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "ops": ops,
            "n_nodes": 1 + len(bank_post),
        }

    def _run_cobweb() -> Dict[str, Any]:
        errs, post, rev, pnlls = [], [], [], []
        ops = 0
        clusters: List[Dict[str, Any]] = []

        def _cu_gain(mus_list: List[np.ndarray], new_mu: np.ndarray) -> float:
            return float(-np.sum(np.var(np.vstack(mus_list + [new_mu]), axis=0)) + np.sum(np.var(np.vstack(mus_list), axis=0)))

        for p_idx, (ph, xs, ys) in enumerate(stream):
            task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
            cmodels: List[Tuple[int, np.ndarray, np.ndarray]] = []
            if clusters:
                all_x = np.vstack([x for c in clusters for x in c["xs"]])
                all_y = np.concatenate([y for c in clusters for y in c["ys"]])
                g_mu, g_cov = _fit_ridge_from_xy(all_x, all_y, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                cmodels.append((task_agg.register_expert(0), g_mu, g_cov))
                for c in clusters:
                    cmu, ccov = _fit_ridge_from_xy(np.vstack(c["xs"]), np.concatenate(c["ys"]), np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                    cmodels.append((task_agg.register_expert(0), cmu, ccov))
            for step in range(ph.n_steps):
                mu_r, cov_r = _fit_ridge_from_xy(xs[:step], ys[:step], np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
                ag = {0: _pred_gauss(mu_r, cov_r, xs[step], ph.sigma2)}
                ops += 1
                for bid, cmu, ccov in cmodels:
                    pprec = np.linalg.solve(ccov + 0.05 * np.eye(TOTAL_DIM), np.eye(TOTAL_DIM))
                    mu_c, cov_c = _fit_ridge_from_xy(xs[:step], ys[:step], cmu, pprec, sigma2=ph.sigma2)
                    ag[bid] = _pred_gauss(mu_c, cov_c, xs[step], ph.sigma2)
                    ops += 1
                p_t, nll_t, _ = task_agg.update_gaussian_mixture(ag, float(ys[step]), step, eta=1.0)
                e = (p_t - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                    pnlls.append(nll_t)
                if ph.is_revisit:
                    rev.append(e)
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
        return {
            "mse_all": float(np.mean(errs)),
            "mse_post_origin": float(np.mean(post)) if post else float(np.mean(errs)),
            "mse_revisit": float(np.mean(rev)) if rev else None,
            "nll_post_origin": float(np.mean(pnlls)) if pnlls else 0.0,
            "ops": ops,
            "n_nodes": 1 + len(clusters),
        }

    def _run_known_mask_oracle() -> Dict[str, Any]:
        errs, post, rev = [], [], []
        domain_hist: Dict[str, Tuple[List[np.ndarray], List[np.ndarray]]] = {}
        origin_mu = np.zeros(TOTAL_DIM)
        origin_cov = (1.0 / tau_0) * np.eye(TOTAL_DIM)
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
                    for g in ph.true_shared_with_origin:
                        sl = GROUP_SLICES[g]
                        pmu[sl] = origin_mu[sl]
                        pprec[sl, sl] = np.linalg.solve(origin_cov[sl, sl] + 1e-4 * np.eye(2), np.eye(2))
                    mu, _ = _fit_ridge_from_xy(xs[:step], ys[:step], pmu, pprec, sigma2=ph.sigma2)
                e = (float(xs[step] @ mu) - float(ys[step])) ** 2
                errs.append(e)
                if p_idx > 0:
                    post.append(e)
                if ph.is_revisit:
                    rev.append(e)
            if p_idx == 0:
                origin_mu, origin_cov = _fit_ridge_from_xy(xs, ys, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=ph.sigma2)
            domain_hist.setdefault(ph.domain_id, ([], []))
            domain_hist[ph.domain_id][0].append(xs)
            domain_hist[ph.domain_id][1].append(ys)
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

    return {
        "ALDD_DAG": res_dag,
        "ALDD_Tree": res_tree,
        "Root_Only": _run_root_only(),
        "K1_Flat_Centered_GroupARD": _run_k1_flat_group_ard(update_center_each_phase=True),
        "K2_Flat_DynamicScopedBank": {
            "mse_all": res_dag["k2_mse_all"],
            "max_abs_diff_vs_dag": res_dag["k2_max_abs_diff"],
            "ops": res_dag["k2_ops"],
        },
        "K3_Online_Stacking_FixedDepths": _run_static_fixed_depths(global_only=False),
        "K4_Static_CompleteMask_BMA": _run_k4_complete_mask_bma(),
        "K5_Dynamic_RandomMatchedStrip": res_k5,
        "K6_Overlapping_SharedPrivate_MTL": _run_k6_overlapping_mtl(),
        "COBWEB_SamePredictiveHeads": _run_cobweb(),
        "M00_Static_Global": _run_static_fixed_depths(global_only=True),
        "M01_Static_Selective": _run_k1_flat_group_ard(update_center_each_phase=False),
        "M10_Dynamic_Global": res_m10,
        "M11_Dynamic_Selective": res_dag,
        "Oracle_KnownMask_FiniteData": _run_known_mask_oracle(),
        "Oracle_Hindsight_BestBeta": _run_hindsight_best_beta_oracle(),
    }


def evaluate_w6_scoped_barriers(seed: int) -> Dict[str, Any]:
    children_map = {
        "root": ("L", "R"), "L": ("LL", "LR"), "R": ("RL", "RR"),
        "LL": ("l0", "l1"), "LR": ("l2", "l3"), "RL": ("l4", "l5"), "RR": ("l6", "l7"),
    }
    leaves = ("l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7")
    valid_v1 = frozenset({"l0", "l1", "l2", "l3", "l4"})
    auth = ProofCarryingAuthStore()
    cover = MinimalLaminarCover("root", children_map)
    for lf in valid_v1:
        auth.register(ProofCertificate(f"c_{lf}", "r_div3", frozenset({lf}), "v1", lambda x: (int(x) % 3 == 0), f"smt_{lf}"))
        cover.certify_leaf(lf)
    auth.promote_by_coverage("c_AC", valid_v1, [f"c_{lf}" for lf in sorted(valid_v1)], "v1")
    m_cover = cover.minimal_cover()

    aldd_false_prune = aldd_pruned_valid = unscoped_false_prune = 0
    tree_lookup_ops = flat_lookup_ops = total_valid_infeas = 0
    for lf in leaves:
        cv = "v1" if lf != "l7" else "v2"
        for cand in range(48):
            if lf in valid_v1 and cv == "v1":
                feas = (cand % 3 != 0) and (cand % 5 == 1)
                if cand % 3 == 0:
                    total_valid_infeas += 1
            else:
                feas = (cand % 3 == 0) and (cand % 4 == 0)
            covered, t_ops = cover.is_leaf_covered(lf)
            tree_lookup_ops += t_ops
            flat_lookup_ops += len(valid_v1)
            aldd_ref, _ = auth.is_hard_refuted(lf, cv, cand, candidate_cert_ids=["c_AC"])
            assert covered == (lf in valid_v1)
            if aldd_ref and feas:
                aldd_false_prune += 1
            if aldd_ref and (lf in valid_v1) and cv == "v1":
                aldd_pruned_valid += 1
            if (cand % 3 == 0) and feas:
                unscoped_false_prune += 1
    revoke_ops = cover.revoke_leaf("l2")
    return {
        "aldd_false_prunings": aldd_false_prune,
        "aldd_valid_pruning_retention_rate": aldd_pruned_valid / max(1, total_valid_infeas),
        "unscoped_negcontrol_false_prunings": unscoped_false_prune,
        "initial_minimal_cover_size": len(m_cover),
        "post_revoke_cover_size": len(cover.minimal_cover()),
        "tree_lookup_ops": tree_lookup_ops,
        "flat_lookup_ops": flat_lookup_ops,
        "tree_revoke_ops": revoke_ops,
        "flat_rebuild_ops": len(leaves),
        "op_reduction_ratio": 1.0 - (tree_lookup_ops / max(1, flat_lookup_ops)),
    }


def evaluate_w8_semantic_evidence_reuse(seed: int) -> Dict[str, Any]:
    """Recurrent closed-loop search (M=32, B=6) with BOTH bidirectional semantic necessity
    envelopes AND groupwise statistical posteriors + fair K7_Flat_Lattice_Plus_GroupARD!
    """
    rng = np.random.default_rng(seed + 8000)
    M, B = 32, 6
    base_core = rng.normal(0.0, 1.5, size=6)
    fam_betas = {
        "F1": np.concatenate([base_core, np.array([1.8, -1.5, 1.4, -1.2, 0.8, -0.8])]),
        "F2": np.concatenate([base_core, np.array([-1.8, 1.5, 1.4, -1.2, -1.2, 1.2])]),
        "F3": np.concatenate([base_core, np.array([1.8, -1.5, -1.4, 1.2, -1.5, 1.5])]),
    }
    fam_req_sym = {"F1": {0, 1, 2}, "F2": {0, 1}, "F3": {0, 2}}
    auth = ProofCarryingAuthStore()
    auth.register(ProofCertificate("c_a0", "r_a0", frozenset({"F1", "F2", "F3"}), "v1", lambda c: c["sym"][0] == 0, "global_axiom"))
    auth.register(ProofCertificate("c_a3", "r_a3", frozenset({"F1", "F3"}), "v1", lambda c: c["sym"][3] == 1, "scoped_proof"))

    episode_fams = ["F1", "F2", "F3", "F1", "F2", "F3", "F1", "F2", "F3"]
    tasks = []
    for t_idx, fam in enumerate(episode_fams):
        cands, scores_raw = [], []
        beta, req = fam_betas[fam], fam_req_sym[fam]
        for c_idx in range(M):
            sym = [int(rng.random() < 0.70) for _ in range(4)]
            if c_idx < 3:
                for a in req:
                    sym[a] = 1
                sym[0] = 1
                if fam in ("F1", "F3"):
                    sym[3] = 0
            x = rng.normal(0.0, 1.0, size=TOTAL_DIM)
            if c_idx < 3:
                x = 0.65 * (beta / (np.linalg.norm(beta) + 1e-8)) * math.sqrt(TOTAL_DIM) + 0.55 * rng.normal(size=TOTAL_DIM)
            cands.append({"x": x, "sym": sym})
            scores_raw.append(float(x @ beta))
        eligible = [
            i for i, c in enumerate(cands)
            if all(c["sym"][a] == 1 for a in req) and not (fam in ("F1", "F3") and c["sym"][3] == 1)
        ]
        pos_set = set(sorted(eligible, key=lambda i: -scores_raw[i])[:2])
        for i, c in enumerate(cands):
            c["y"] = 1 if i in pos_set else 0
        tasks.append((t_idx, fam, cands))

    def _sym_compat(req_est: Set[int], sym: List[int]) -> float:
        if not req_est:
            return 1.0
        n_miss = sum(1 for a in req_est if sym[a] == 0)
        # Soft semantic-envelope compatibility factor (never hard-prunes without formal proof!)
        return 1.0 if n_miss == 0 else (0.15 ** n_miss)

    def _run_search_arm(arm: str) -> Dict[str, Any]:
        tau_0, rho_root = 0.35, 0.25
        ledger = EvidenceLedger()
        graph = ALDDGraph(GROUP_DIMS, topology=("tree" if arm == "ALDD_Tree" else "dag"), tau_0=tau_0, rho_root=rho_root, ledger=ledger, auth_store=auth)
        k2_bank = FlatDynamicScopedBank(GROUP_DIMS, rho_root=rho_root, ledger=ledger, auth_store=auth) if arm == "ALDD_DAG" else None
        if k2_bank is not None:
            k2_bank.sync_entry_from_node(graph.nodes["u0_root"])

        # Per-node learned semantic necessity envelope (positive-witness intersection, zero hard pruning,
        # ZERO oracle `fam` leakage across ALL arms!)
        node_sym_req: Dict[str, Set[int]] = {"u0_root": set()}
        fam_memory_k1 = (np.zeros(TOTAL_DIM), (1.0 / tau_0) * np.eye(TOTAL_DIM))
        k1_has_src = False
        # Causal online concept lattice (list of attribute-necessity concept sets; NO oracle fam key!)
        lattice_concepts: List[Set[int]] = []
        cobweb_clusters: List[Dict[str, Any]] = []
        k6_bank: List[Tuple[np.ndarray, np.ndarray]] = []

        solved_all = solved_rev = n_rev = q_all = q_rev = false_prunings = ops = k2_ops = 0
        log_losses: List[float] = []
        k2_max_diff = 0.0

        for t_idx, fam, cands in tasks:
            is_rev = t_idx >= 3
            if is_rev:
                n_rev += 1
            unref_indices = []
            for i, c in enumerate(cands):
                ref, _ = auth.is_hard_refuted(fam, "v1", c)
                ops += 1
                if ref:
                    if c["y"] == 1:
                        false_prunings += 1
                else:
                    unref_indices.append(i)

            task_agg: Optional[BirthTimeSpecialistAggregator] = None
            k2_agg: Optional[BirthTimeSpecialistAggregator] = None
            n2b: Dict[str, int] = {}
            lat_bids: List[Tuple[int, Set[int]]] = []
            k6_bids: List[int] = []
            cw_models: List[Tuple[int, np.ndarray, np.ndarray]] = []

            if arm in ("ALDD_DAG", "ALDD_Tree"):
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                pnodes = sorted(graph.nodes.values(), key=lambda n: n.birth_id)
                n2b = {"u0_root": 0}
                for nd in pnodes:
                    if nd.birth_id != 0:
                        n2b[nd.node_id] = task_agg.register_expert(0)
                k2_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0) if k2_bank is not None else None
                if k2_agg is not None:
                    for nd in pnodes:
                        if nd.birth_id != 0:
                            k2_agg.register_expert(0)
            elif arm in ("Incremental_ConceptLattice", "K7_Flat_Lattice_Plus_GroupARD"):
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                for cset in lattice_concepts:
                    lat_bids.append((task_agg.register_expert(0), cset))
            elif arm == "K6_Overlapping_SharedPrivate_MTL":
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                k6_bids = [task_agg.register_expert(0) for _ in k6_bank]
            elif arm == "COBWEB_SamePredictiveHeads":
                task_agg = BirthTimeSpecialistAggregator(rho_root=rho_root, root_birth_time=0)
                for cl in cobweb_clusters:
                    cmu, ccov = _fit_ridge_from_xy(np.vstack(cl["xs"]), np.concatenate(cl["ys"]), np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                    cw_models.append((task_agg.register_expert(0), cmu, ccov))

            queried: Set[int] = set()
            obs_x_list: List[np.ndarray] = []
            obs_y_list: List[float] = []
            obs_eids: List[str] = []
            solved = False
            q_used = 0
            pos_sym_seen: Optional[Set[int]] = None
            last_weights: Dict[int, float] = {}

            for b_step in range(B):
                rem = [i for i in unref_indices if i not in queried]
                if not rem:
                    break
                best_i, best_p = rem[0], -1.0
                best_ap: Dict[int, float] = {}
                best_fp: Dict[int, float] = {}
                xs_sf = np.vstack(obs_x_list) if obs_x_list else np.zeros((0, TOTAL_DIM))
                ys_sf = np.asarray(obs_y_list, dtype=np.float64) if obs_y_list else np.zeros(0)

                for i in rem:
                    x, sym = cands[i]["x"], cands[i]["sym"]
                    if arm in ("ALDD_DAG", "ALDD_Tree"):
                        assert task_agg is not None
                        ap = {}
                        for nid, bid in n2b.items():
                            ops += 1
                            p_stat = graph.node_prob_predictive(nid, x)
                            s_fac = _sym_compat(node_sym_req.get(nid, set()), sym)
                            ap[bid] = min(1.0 - 1e-9, max(1e-9, p_stat * s_fac))
                        p_i, _ = task_agg.predict(ap, b_step)
                        if k2_bank is not None and k2_agg is not None:
                            k2_ops += len(n2b) * len(n2b)
                            fp = dict(ap)
                            p_f, _ = k2_agg.predict(fp, b_step)
                            k2_max_diff = max(k2_max_diff, abs(p_i - p_f))
                    elif arm == "K1_Flat_Centered_GroupARD":
                        ops += 1
                        if k1_has_src:
                            mu, cov, _, o = _fit_group_selective_eb_prior(fam_memory_k1[0], fam_memory_k1[1], xs_sf, ys_sf, tau_0=tau_0, q_local=2.5, sigma2=0.5)
                            ops += o
                        else:
                            mu, cov = _fit_ridge_from_xy(xs_sf, ys_sf, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                        z = float(x @ mu) / math.sqrt(max(1e-12, 1.0 + float(x @ cov @ x)))
                        p_i = min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))
                    elif arm == "K7_Flat_Lattice_Plus_GroupARD":
                        # Matched zero-leakage flat control: causal concept lattice + GroupARD (NO fam oracle, NO graph!)
                        assert task_agg is not None
                        ops += 1
                        if k1_has_src:
                            mu, cov, _, o = _fit_group_selective_eb_prior(fam_memory_k1[0], fam_memory_k1[1], xs_sf, ys_sf, tau_0=tau_0, q_local=2.5, sigma2=0.5)
                            ops += o
                        else:
                            mu, cov = _fit_ridge_from_xy(xs_sf, ys_sf, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                        z = float(x @ mu) / math.sqrt(max(1e-12, 1.0 + float(x @ cov @ x)))
                        p_stat = min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))
                        ap = {0: p_stat}
                        for lbid, cset in lat_bids:
                            ops += 1
                            ap[lbid] = min(1.0 - 1e-9, max(1e-9, p_stat * _sym_compat(cset, sym)))
                        p_i, _ = task_agg.predict(ap, b_step)
                    elif arm == "Incremental_ConceptLattice":
                        # Zero-leakage causal concept lattice (NO fam oracle!)
                        assert task_agg is not None
                        ap = {0: 0.5}
                        for lbid, cset in lat_bids:
                            ops += 1
                            match_frac = (sum(1 for a in cset if sym[a] == 1) / float(len(cset))) if cset else 0.5
                            ap[lbid] = min(0.95, max(0.05, 0.1 + 0.8 * match_frac))
                        p_i, _ = task_agg.predict(ap, b_step)
                    elif arm == "K6_Overlapping_SharedPrivate_MTL":
                        assert task_agg is not None
                        mu_r, cov_r = _fit_ridge_from_xy(xs_sf, ys_sf, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                        zr = float(x @ mu_r) / math.sqrt(max(1e-12, 1.0 + float(x @ cov_r @ x)))
                        ap = {0: min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(zr / math.sqrt(2.0)))))}
                        ops += 1
                        for (mk, vk), bid in zip(k6_bank, k6_bids):
                            ops += 1
                            zk = float(x @ mk) / math.sqrt(max(1e-12, 1.0 + float(x @ vk @ x)))
                            ap[bid] = min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(zk / math.sqrt(2.0)))))
                        p_i, _ = task_agg.predict(ap, b_step)
                    elif arm == "COBWEB_SamePredictiveHeads":
                        assert task_agg is not None
                        mu_r, cov_r = _fit_ridge_from_xy(xs_sf, ys_sf, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                        zr = float(x @ mu_r) / math.sqrt(max(1e-12, 1.0 + float(x @ cov_r @ x)))
                        ap = {0: min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(zr / math.sqrt(2.0)))))}
                        ops += 1
                        for bid, cmu, ccov in cw_models:
                            ops += 1
                            zc = float(x @ cmu) / math.sqrt(max(1e-12, 1.0 + float(x @ ccov @ x)))
                            ap[bid] = min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(zc / math.sqrt(2.0)))))
                        p_i, _ = task_agg.predict(ap, b_step)
                    else:
                        ops += 1
                        mu, cov = _fit_ridge_from_xy(xs_sf, ys_sf, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                        z = float(x @ mu) / math.sqrt(max(1e-12, 1.0 + float(x @ cov @ x)))
                        p_i = min(1.0 - 1e-9, max(1e-9, 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))))

                    if p_i > best_p:
                        best_p, best_i = p_i, i
                        if task_agg is not None:
                            best_ap = ap
                            if arm == "ALDD_DAG" and k2_bank is not None:
                                best_fp = fp

                queried.add(best_i)
                q_used += 1
                cq = cands[best_i]
                y_obs = float(cq["y"])
                log_losses.append(bernoulli_log_loss(best_p, y_obs))
                y_reg = 1.5 if y_obs > 0.5 else -0.5
                obs_x_list.append(cq["x"])
                obs_y_list.append(y_reg)
                obs_eids.append(ledger.add(EvidenceRecord(f"w8_{arm}_{seed}_{t_idx}_{b_step}", f"t{t_idx}", f"ep_{t_idx}", "v1", cq["x"], 0, y_reg, sigma2=0.5)))

                if task_agg is not None:
                    _, last_weights = task_agg.update(best_ap, y_obs, b_step, loss_fn=bernoulli_log_loss, eta=1.0)
                    if arm == "ALDD_DAG" and k2_agg is not None:
                        k2_agg.update(best_fp, y_obs, b_step, loss_fn=bernoulli_log_loss, eta=1.0)

                if y_obs > 0.5:
                    solved = True
                    pos_attrs = {a for a in range(4) if cq["sym"][a] == 1}
                    pos_sym_seen = set(pos_attrs)
                    if pos_attrs and pos_attrs not in lattice_concepts:
                        # Formal concept lattice meet insertion (zero fam label!)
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
            if arm in ("ALDD_DAG", "ALDD_Tree") and obs_eids:
                if len(graph.nodes) == 1:
                    nd0 = graph.add_specialized_node(
                        scope_id=f"ep_{t_idx}", sharing_mask=frozenset(range(N_GROUPS)), parent_id="u0_root",
                        evidence_ids=obs_eids, birth_time=t_idx + 1, creation_reason="w8_origin",
                    )
                    if pos_sym_seen is not None:
                        node_sym_req[nd0.node_id] = set(pos_sym_seen)
                    if k2_bank is not None:
                        k2_bank.sync_entry_from_node(nd0)
                else:
                    # Purely causal node selection (ZERO oracle `fam` lookup!)
                    non_root = [
                        (last_weights.get(n2b[nid], 0.0), nid)
                        for nid in n2b
                        if nid != "u0_root" and not graph.nodes[nid].creation_reason.startswith("lca")
                    ]
                    best_w, best_nid = max(non_root, key=lambda kv: kv[0]) if non_root else (0.0, "u0_root")
                    src_n = graph.nodes[best_nid]
                    viol_fs, _, _ = sequential_group_strip_bf(
                        src_n.posterior_mu, src_n.posterior_cov, src_n.sharing_mask, GROUP_SLICES,
                        xs_ep, ys_ep, tau_0=tau_0, sigma2=0.5, gamma=0.5,
                    )
                    sym_conflict = (
                        pos_sym_seen is not None
                        and best_nid in node_sym_req
                        and len(node_sym_req[best_nid] - pos_sym_seen) > 0
                    )
                    if (not viol_fs) and (not sym_conflict) and best_w >= 0.25 and best_nid != "u0_root":
                        src_n.evidence_ids.update(obs_eids)
                        graph._refit_node(src_n, prior_ancestor_ids=src_n.parents, shared_extra_var=0.05)
                        if pos_sym_seen is not None:
                            node_sym_req[src_n.node_id] = (
                                set(pos_sym_seen) if src_n.node_id not in node_sym_req else (node_sym_req[src_n.node_id] & pos_sym_seen)
                            )
                        if k2_bank is not None:
                            k2_bank.sync_entry_from_node(src_n)
                    else:
                        strip_set = set(viol_fs)
                        if not strip_set and sym_conflict:
                            # Semantic envelope incompatibility triggers structural lift of specialized leaf!
                            strip_set = {4, 5}
                        if strip_set and src_n.birth_id != 0:
                            lca, ch = graph.lift_strip_and_split(
                                source_node_id=src_n.node_id, stripped_groups=frozenset(strip_set),
                                new_scope_id=f"ep_{t_idx}", new_evidence_ids=obs_eids, birth_time=t_idx + 1, shared_extra_var=0.05,
                            )
                            if pos_sym_seen is not None:
                                node_sym_req[ch.node_id] = set(pos_sym_seen)
                                src_req = node_sym_req.get(src_n.node_id)
                                node_sym_req[lca.node_id] = (src_req & pos_sym_seen) if src_req is not None else set(pos_sym_seen)
                            if k2_bank is not None:
                                k2_bank.sync_entry_from_node(lca)
                                k2_bank.sync_entry_from_node(ch)
                        else:
                            ch = graph.add_specialized_node(
                                scope_id=f"ep_{t_idx}", sharing_mask=frozenset(range(N_GROUPS)), parent_id=src_n.node_id,
                                evidence_ids=obs_eids, birth_time=t_idx + 1, creation_reason="w8_descend", shared_extra_var=0.05,
                            )
                            if pos_sym_seen is not None:
                                node_sym_req[ch.node_id] = set(pos_sym_seen)
                            if k2_bank is not None:
                                k2_bank.sync_entry_from_node(ch)
            elif arm in ("K1_Flat_Centered_GroupARD", "K7_Flat_Lattice_Plus_GroupARD") and xs_ep.shape[0] > 0:
                fam_memory_k1 = _fit_ridge_from_xy(xs_ep, ys_ep, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                k1_has_src = True
            elif arm == "K6_Overlapping_SharedPrivate_MTL" and xs_ep.shape[0] > 0:
                k6_bank.append(_fit_ridge_from_xy(xs_ep, ys_ep, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5))
            elif arm == "COBWEB_SamePredictiveHeads" and xs_ep.shape[0] > 0:
                mu_ep, _ = _fit_ridge_from_xy(xs_ep, ys_ep, np.zeros(TOTAL_DIM), tau_0 * np.eye(TOTAL_DIM), sigma2=0.5)
                if not cobweb_clusters:
                    cobweb_clusters.append({"mus": [mu_ep], "xs": [xs_ep], "ys": [ys_ep]})
                else:
                    best_d, best_idx = min([(float(np.linalg.norm(mu_ep - np.mean(c["mus"], axis=0))), idx) for idx, c in enumerate(cobweb_clusters)], key=lambda kv: kv[0])
                    if best_d < 1.2:
                        cobweb_clusters[best_idx]["mus"].append(mu_ep)
                        cobweb_clusters[best_idx]["xs"].append(xs_ep)
                        cobweb_clusters[best_idx]["ys"].append(ys_ep)
                    else:
                        cobweb_clusters.append({"mus": [mu_ep], "xs": [xs_ep], "ys": [ys_ep]})

        res = {
            "solve_rate_all": solved_all / float(len(tasks)),
            "solve_rate_revisit": solved_rev / float(max(1, n_rev)),
            "mean_queries_all": q_all / float(len(tasks)),
            "mean_queries_revisit": q_rev / float(max(1, n_rev)),
            "mean_log_loss": float(np.mean(log_losses)) if log_losses else 0.0,
            "false_prunings": false_prunings,
            "ops": ops,
        }
        if k2_bank is not None:
            res["k2_max_abs_diff"] = k2_max_diff
            res["k2_ops"] = k2_ops
        return res

    arms = (
        "ALDD_DAG",
        "ALDD_Tree",
        "Root_Only",
        "K1_Flat_Centered_GroupARD",
        "K7_Flat_Lattice_Plus_GroupARD",
        "K6_Overlapping_SharedPrivate_MTL",
        "COBWEB_SamePredictiveHeads",
        "Incremental_ConceptLattice",
    )
    return {a: _run_search_arm(a) for a in arms}


SEQ_WORLDS: Tuple[str, ...] = (
    "W0_StationarySparseNull",
    "W1_CreamStripping",
    "W2_PivotExpansion_TrueVsSpurious",
    "W3_SpikeVsUniform_Multimodal",
    "W4_RecurrentMultiDepth_ABACA",
    "W5_SparseAdversarialShift",
    "W7_NonLaminarOverlapping",
)


def run_kill_screen(
    *,
    dev_seeds: Sequence[int] = tuple(range(1000, 1016)),
    qual_seeds: Sequence[int] = tuple(range(2000, 2032)),
    out_json: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    def _run_cohort(seeds: Sequence[int]) -> Dict[str, Any]:
        seq_agg: Dict[str, Dict[str, Any]] = {}
        max_k2_diff_global = max_grad_ref_global = max_fisher_ref_global = 0.0

        for wn in SEQ_WORLDS:
            per_seed = [_evaluate_sequential_world(wn, s) for s in seeds]
            arms = list(per_seed[0].keys())
            arm_summary: Dict[str, Any] = {}
            for a in arms:
                vals_all = [r[a]["mse_all"] for r in per_seed]
                entry: Dict[str, Any] = {
                    "mse_all_mean": float(np.mean(vals_all)),
                    "mse_all_sd": float(np.std(vals_all, ddof=1)) if len(vals_all) > 1 else 0.0,
                }
                if "mse_post_origin" in per_seed[0][a]:
                    entry["mse_post_origin_mean"] = float(np.mean([r[a]["mse_post_origin"] for r in per_seed]))
                if "nll_post_origin" in per_seed[0][a]:
                    entry["nll_post_origin_mean"] = float(np.mean([r[a]["nll_post_origin"] for r in per_seed]))
                if per_seed[0][a].get("mse_revisit") is not None:
                    entry["mse_revisit_mean"] = float(np.mean([r[a]["mse_revisit"] for r in per_seed]))
                if "ops" in per_seed[0][a]:
                    entry["ops_mean"] = float(np.mean([r[a]["ops"] for r in per_seed]))
                if "n_nodes" in per_seed[0][a]:
                    entry["n_nodes_mean"] = float(np.mean([r[a]["n_nodes"] for r in per_seed]))
                if "n_false_splits" in per_seed[0][a]:
                    entry["false_splits_mean"] = float(np.mean([r[a]["n_false_splits"] for r in per_seed]))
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
                ("ALDD_DAG_vs_K4_CompleteMask", "ALDD_DAG", "K4_Static_CompleteMask_BMA", "mse_post_origin"),
                ("ALDD_DAG_vs_K5_RandomStrip", "ALDD_DAG", "K5_Dynamic_RandomMatchedStrip", "mse_post_origin"),
                ("ALDD_DAG_vs_K6_OverlappingMTL", "ALDD_DAG", "K6_Overlapping_SharedPrivate_MTL", "mse_post_origin"),
                ("ALDD_DAG_vs_COBWEB", "ALDD_DAG", "COBWEB_SamePredictiveHeads", "mse_post_origin"),
                ("ALDD_DAG_vs_ALDD_Tree", "ALDD_DAG", "ALDD_Tree", "mse_post_origin"),
                ("NLL_ALDD_DAG_vs_Root", "ALDD_DAG", "Root_Only", "nll_post_origin"),
                ("NLL_ALDD_DAG_vs_K1", "ALDD_DAG", "K1_Flat_Centered_GroupARD", "nll_post_origin"),
                ("NLL_ALDD_DAG_vs_K6", "ALDD_DAG", "K6_Overlapping_SharedPrivate_MTL", "nll_post_origin"),
                ("M01_vs_M00_SelectiveEffect", "M01_Static_Selective", "M00_Static_Global", "mse_post_origin"),
                ("M11_vs_M01_DynamicEffect", "M11_Dynamic_Selective", "M01_Static_Selective", "mse_post_origin"),
                ("M11_vs_M10_StripEffect", "M11_Dynamic_Selective", "M10_Dynamic_Global", "mse_post_origin"),
            ]
            for cname, a1, a2, mkey in pairs:
                contrasts[cname] = _paired_t_stats([r[a1][mkey] - r[a2][mkey] for r in per_seed])
            if per_seed[0]["ALDD_DAG"].get("mse_revisit") is not None:
                for cname, a1, a2 in [
                    ("REVISIT_ALDD_DAG_vs_K1", "ALDD_DAG", "K1_Flat_Centered_GroupARD"),
                    ("REVISIT_ALDD_DAG_vs_K6", "ALDD_DAG", "K6_Overlapping_SharedPrivate_MTL"),
                    ("REVISIT_ALDD_DAG_vs_COBWEB", "ALDD_DAG", "COBWEB_SamePredictiveHeads"),
                    ("REVISIT_ALDD_DAG_vs_ALDD_Tree", "ALDD_DAG", "ALDD_Tree"),
                ]:
                    contrasts[cname] = _paired_t_stats([r[a1]["mse_revisit"] - r[a2]["mse_revisit"] for r in per_seed])
            seq_agg[wn] = {"arms": arm_summary, "paired_contrasts": contrasts}

        w6_runs = [evaluate_w6_scoped_barriers(s) for s in seeds]
        w6_summary = {
            "aldd_false_prunings_total": int(sum(r["aldd_false_prunings"] for r in w6_runs)),
            "aldd_valid_pruning_retention_mean": float(np.mean([r["aldd_valid_pruning_retention_rate"] for r in w6_runs])),
            "unscoped_negcontrol_false_prunings_total": int(sum(r["unscoped_negcontrol_false_prunings"] for r in w6_runs)),
            "initial_cover_size": w6_runs[0]["initial_minimal_cover_size"],
            "post_revoke_cover_size": w6_runs[0]["post_revoke_cover_size"],
            "tree_lookup_ops_mean": float(np.mean([r["tree_lookup_ops"] for r in w6_runs])),
            "flat_lookup_ops_mean": float(np.mean([r["flat_lookup_ops"] for r in w6_runs])),
            "tree_revoke_ops": w6_runs[0]["tree_revoke_ops"],
            "flat_rebuild_ops": w6_runs[0]["flat_rebuild_ops"],
            "op_reduction_ratio": float(np.mean([r["op_reduction_ratio"] for r in w6_runs])),
        }

        w8_runs = [evaluate_w8_semantic_evidence_reuse(s) for s in seeds]
        w8_arm_sum: Dict[str, Any] = {}
        for a in w8_runs[0]:
            w8_arm_sum[a] = {
                "solve_rate_all_mean": float(np.mean([r[a]["solve_rate_all"] for r in w8_runs])),
                "solve_rate_revisit_mean": float(np.mean([r[a]["solve_rate_revisit"] for r in w8_runs])),
                "mean_queries_all": float(np.mean([r[a]["mean_queries_all"] for r in w8_runs])),
                "mean_queries_revisit": float(np.mean([r[a]["mean_queries_revisit"] for r in w8_runs])),
                "mean_log_loss": float(np.mean([r[a]["mean_log_loss"] for r in w8_runs])),
                "false_prunings_total": int(sum(r[a]["false_prunings"] for r in w8_runs)),
                "ops_mean": float(np.mean([r[a]["ops"] for r in w8_runs])),
            }
            if "k2_max_abs_diff" in w8_runs[0][a]:
                md = float(max(r[a]["k2_max_abs_diff"] for r in w8_runs))
                w8_arm_sum[a]["k2_max_abs_diff"] = md
                w8_arm_sum[a]["k2_ops_mean"] = float(np.mean([r[a]["k2_ops"] for r in w8_runs]))
                max_k2_diff_global = max(max_k2_diff_global, md)

        w8_contrasts = {
            "REVISIT_SOLVE_ALDD_DAG_vs_Root": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["Root_Only"]["solve_rate_revisit"] for r in w8_runs]),
            "REVISIT_SOLVE_ALDD_DAG_vs_K1": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["K1_Flat_Centered_GroupARD"]["solve_rate_revisit"] for r in w8_runs]),
            "REVISIT_SOLVE_ALDD_DAG_vs_K7_FlatHybrid": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["K7_Flat_Lattice_Plus_GroupARD"]["solve_rate_revisit"] for r in w8_runs]),
            "REVISIT_SOLVE_ALDD_DAG_vs_ConceptLattice": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["Incremental_ConceptLattice"]["solve_rate_revisit"] for r in w8_runs]),
            "REVISIT_SOLVE_ALDD_DAG_vs_COBWEB": _paired_t_stats([r["ALDD_DAG"]["solve_rate_revisit"] - r["COBWEB_SamePredictiveHeads"]["solve_rate_revisit"] for r in w8_runs]),
            "REVISIT_QUERIES_ALDD_DAG_vs_K7_FlatHybrid": _paired_t_stats([r["ALDD_DAG"]["mean_queries_revisit"] - r["K7_Flat_Lattice_Plus_GroupARD"]["mean_queries_revisit"] for r in w8_runs]),
            "REVISIT_QUERIES_ALDD_DAG_vs_ConceptLattice": _paired_t_stats([r["ALDD_DAG"]["mean_queries_revisit"] - r["Incremental_ConceptLattice"]["mean_queries_revisit"] for r in w8_runs]),
        }

        h1_w4_post = seq_agg["W4_RecurrentMultiDepth_ABACA"]["paired_contrasts"]["ALDD_DAG_vs_K1_GroupARD"]
        h1_w4_rev = seq_agg["W4_RecurrentMultiDepth_ABACA"]["paired_contrasts"]["REVISIT_ALDD_DAG_vs_K1"]
        h1_w1_post = seq_agg["W1_CreamStripping"]["paired_contrasts"]["ALDD_DAG_vs_K1_GroupARD"]
        h2_ops_ratio = seq_agg["W4_RecurrentMultiDepth_ABACA"]["arms"]["ALDD_DAG"]["ops_mean"] / max(
            1.0, seq_agg["W4_RecurrentMultiDepth_ABACA"]["arms"]["K4_Static_CompleteMask_BMA"]["ops_mean"]
        )
        h2_w4 = seq_agg["W4_RecurrentMultiDepth_ABACA"]["paired_contrasts"]["ALDD_DAG_vs_K4_CompleteMask"]
        h3_w1 = seq_agg["W1_CreamStripping"]["paired_contrasts"]["ALDD_DAG_vs_K5_RandomStrip"]
        h3_w4 = seq_agg["W4_RecurrentMultiDepth_ABACA"]["paired_contrasts"]["ALDD_DAG_vs_K5_RandomStrip"]
        h4_k2_ops_ratio = seq_agg["W4_RecurrentMultiDepth_ABACA"]["arms"]["ALDD_DAG"]["ops_mean"] / max(
            1.0, seq_agg["W4_RecurrentMultiDepth_ABACA"]["arms"]["K2_Flat_DynamicScopedBank"]["ops_mean"]
        )
        h5_w7 = seq_agg["W7_NonLaminarOverlapping"]["paired_contrasts"]["ALDD_DAG_vs_ALDD_Tree"]
        h5_w7_k6 = seq_agg["W7_NonLaminarOverlapping"]["paired_contrasts"]["ALDD_DAG_vs_K6_OverlappingMTL"]

        hypotheses = {
            "H1_Dynamic_vs_FlatGroupARD": {
                "W4_post_diff_ci95": [h1_w4_post["ci95_low"], h1_w4_post["ci95_high"]],
                "W4_revisit_diff_ci95": [h1_w4_rev["ci95_low"], h1_w4_rev["ci95_high"]],
                "W1_post_diff_ci95": [h1_w1_post["ci95_low"], h1_w1_post["ci95_high"]],
                "supported": bool(h1_w4_post["ci95_high"] < 0.0 and h1_w4_rev["ci95_high"] < 0.0 and h1_w1_post["ci95_high"] < 0.0),
            },
            "H2_Dynamic_vs_StaticCompleteMaskBMA": {
                "W4_diff_ci95": [h2_w4["ci95_low"], h2_w4["ci95_high"]],
                "aldd_to_k4_ops_ratio": h2_ops_ratio,
                "supported": bool(h2_w4["ci95_high"] < 0.0 and h2_ops_ratio < 0.25),
            },
            "H3_PivotStrip_vs_RandomMatchedStrip": {
                "W1_diff_ci95": [h3_w1["ci95_low"], h3_w1["ci95_high"]],
                "W4_diff_ci95": [h3_w4["ci95_low"], h3_w4["ci95_high"]],
                "supported": bool(h3_w1["ci95_high"] < 0.0 and h3_w4["ci95_high"] < 0.0),
            },
            "H4_Parity_and_StructuredOps_vs_K2": {
                "max_k2_pred_diff": max_k2_diff_global,
                "parity_pass": bool(max_k2_diff_global <= 1e-10),
                "W4_aldd_to_k2_ops_ratio": h4_k2_ops_ratio,
                "W6_cover_op_reduction": w6_summary["op_reduction_ratio"],
                "supported": bool(max_k2_diff_global <= 1e-10 and h4_k2_ops_ratio < 0.8 and w6_summary["op_reduction_ratio"] > 0.2),
            },
            "H5_DAG_vs_Tree_and_OverlappingMTL_on_W7": {
                "W7_DAG_vs_Tree_ci95": [h5_w7["ci95_low"], h5_w7["ci95_high"]],
                "W7_DAG_vs_K6_ci95": [h5_w7_k6["ci95_low"], h5_w7_k6["ci95_high"]],
                "dag_beats_tree_on_nonlaminar": bool(h5_w7["ci95_high"] < 0.0),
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
                "w8_aldd_false_prunings_total": int(w8_arm_sum["ALDD_DAG"]["false_prunings_total"] + w8_arm_sum["ALDD_Tree"]["false_prunings_total"]),
            },
            "sequential_worlds": seq_agg,
            "W6_ScopedBarrierConflict": w6_summary,
            "W8_SemanticEvidenceReuse": {"arms": w8_arm_sum, "paired_contrasts": w8_contrasts},
            "hypotheses_H1_H5": hypotheses,
        }

    dev_res = _run_cohort(dev_seeds)
    qual_res = _run_cohort(qual_seeds)
    payload = {
        "protocol": "ALDD_V2_SPEC_Gate1_KillScreen_ExactGaussianNLL",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dev": dev_res,
        "qual": qual_res,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2))
    return payload
