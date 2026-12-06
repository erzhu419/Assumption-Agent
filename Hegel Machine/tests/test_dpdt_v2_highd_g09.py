"""G0-9a..j Verification Suite for High-D Exact-First Kronecker WMC, RB-SMC & Batched Brier Covariance."""

from __future__ import annotations

import itertools
import math
import random
from typing import Dict, List, Sequence, Tuple

import numpy as np

from hegel_machine.cognition.dpdt_v2_highd import (
    HighDScopedTransportInference,
    kronecker_2x2_transform,
    reduce_scope_cnf_exact,
)
from hegel_machine.cognition.dpdt_v2_kernel import (
    EvidenceRecord,
    HierarchicalCrossTaskSharingModel,
)


def _mk_rec(eid: str, scope: str, preds: Dict[str, bool], y: int) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=eid,
        source_group_id=f"grp:{scope}",
        scope_key=scope,
        contract_digest=f"c:{scope}:v1",
        observation_digest=f"o:{scope}:v1",
        basis_version=1,
        learning_target="candidate_exists_success",
        evidence_kind="positive_execution_witness" if y == 1 else "exhaustive_candidate_failure",
        x_key=tuple(preds[k] for k in sorted(preds)),
        predicate_values=tuple(sorted(preds.items())),
        observed_result=y,
    )


def test_g0_9a_exact_kronecker_and_brier_covariance_identity() -> None:
    """G0-9a & A-02: Exact component-factored Kronecker backend + Brier covariance match brute-force to 1e-12!"""
    scopes = ("A", "B", "C")
    shared = ("s0", "s1", "s2", "s3")
    priv = ("p0",)
    all_p = shared + priv
    all_x = [{p: bool(b) for p, b in zip(all_p, bits)} for bits in itertools.product((0, 1), repeat=5)]
    use_domains = {s: [(x, 1.0 / len(all_x)) for x in all_x] for s in scopes}
    weights = {"A": 0.2, "B": 0.3, "C": 0.5}

    for eta in (0.0, 0.07):
        ref = HierarchicalCrossTaskSharingModel(scopes, shared, priv, p_share=0.85, noise_eta=eta, enable_sharing=True)
        hi = HighDScopedTransportInference(scopes, shared, priv, p_share=0.85, noise_eta=eta, enable_sharing=True)

        # Include positive elimination, singleton negative, multibit negative clauses, and cross-task sharing!
        obs = [
            _mk_rec("e1", "A", {"s0": True, "s1": True, "s2": False, "s3": True, "p0": True}, 1),
            _mk_rec("e2", "A", {"s0": False, "s1": False, "s2": True, "s3": True, "p0": True}, 0),  # multibit {s0, s1}
            _mk_rec("e3", "A", {"s0": True, "s1": True, "s2": True, "s3": False, "p0": False}, 0),  # multibit {s3, p0}
            _mk_rec("e4", "B", {"s0": True, "s1": False, "s2": False, "s3": True, "p0": True}, 1),
            _mk_rec("e5", "B", {"s0": False, "s1": True, "s2": True, "s3": True, "p0": True}, 0),   # singleton {s0}
            _mk_rec("e6", "C", {"s0": True, "s1": True, "s2": True, "s3": False, "p0": True}, 1),
        ]
        for r in obs:
            ref.observe(r)
            hi.observe(r)

        assert hi.compile_posterior() is not None
        assert hi.telemetry["inference_exactness"] == "exact_component_factored"

        # 1. Marginal predictions match brute-force exact reference to 1e-12
        max_q_err = 0.0
        for s in scopes:
            for x in all_x:
                err = abs(hi.predict_clean_prob(s, x) - ref.predict_clean_prob(s, x))
                max_q_err = max(max_q_err, err)
        assert max_q_err <= 1e-12, f"eta={eta}: max_q_err={max_q_err}"

        # 2. Shared Z marginals & sharing gate P(M_{s,j}=1) match brute-force to 1e-12 (B-01 check!)
        ref_z = ref.posterior_z_marginals()
        hi_z = hi.posterior_z_marginals()
        for p in shared:
            assert abs(hi_z[p] - ref_z[p]) <= 1e-12
        for s in scopes:
            for j in range(len(shared)):
                assert abs(hi.posterior_sharing_prob(s, j) - ref.posterior_sharing_prob(s, j)) <= 1e-12

        # 3. A-02: Batched Brier Covariance acquisition == brute-force dual-posterior lookahead to 1e-12!
        sample_probes = [(i, all_x[i], 1.0 + 0.25 * (i % 3)) for i in range(0, len(all_x), 3)]
        for mode in ("utility", "local_utility", "bald"):
            cov_scores = dict(
                hi.score_probes_brier_covariance("C", sample_probes, scope_weights=weights, use_domains=use_domains, mode=mode)
            )
            for key, x_a, cost in sample_probes:
                ref_sc = ref.score_probe(
                    "C", x_a, scope_weights=weights, use_domains=use_domains, cost=cost, mode=mode, risk_kind="brier"
                )
                assert abs(cov_scores[key] - ref_sc) <= 1e-11, f"eta={eta} mode={mode} key={key}: {cov_scores[key]} vs {ref_sc}"


def test_g0_9b_to_e_forced_rb_smc_fidelity_and_regret() -> None:
    """G0-9b,c,d,e: Forced RB-SMC on d=6 (with multibit clauses, multimodal & rare exception) vs exact!"""
    scopes = ("A", "B", "C", "D")
    shared = ("s0", "s1", "s2", "s3", "s4", "s5")
    all_x = [{p: bool(b) for p, b in zip(shared, bits)} for bits in itertools.product((0, 1), repeat=6)]
    use_domains = {s: [(x, 1.0 / len(all_x)) for x in all_x] for s in scopes}
    weights = {"A": 0.1, "B": 0.1, "C": 0.1, "D": 0.7}

    exact = HighDScopedTransportInference(scopes, shared, (), p_share=0.85, noise_eta=0.0, force_approx=False)
    approx = HighDScopedTransportInference(
        scopes, shared, (), p_share=0.85, noise_eta=0.0, force_approx=True, n_particles=512, seed=2026
    )

    # Dense coupled multibit negative clauses across A, B, C + local exception in D!
    def mkx(false_idxs: Sequence[int]) -> Dict[str, bool]:
        fs = set(false_idxs)
        return {f"s{i}": (i not in fs) for i in range(6)}

    obs = [
        _mk_rec("a1", "A", mkx([4, 5]), 1),
        _mk_rec("a2", "A", mkx([0, 1]), 0),   # s0 | s1
        _mk_rec("a3", "A", mkx([1, 2]), 0),   # s1 | s2
        _mk_rec("a4", "A", mkx([2, 3]), 0),   # s2 | s3
        _mk_rec("b1", "B", mkx([3, 4, 5]), 1),
        _mk_rec("b2", "B", mkx([0, 2]), 0),   # s0 | s2 (multimodal coupling!)
        _mk_rec("c1", "C", mkx([4, 5]), 1),
        _mk_rec("c2", "C", mkx([0, 1]), 0),
        _mk_rec("d1", "D", mkx([5]), 1),
        _mk_rec("d2", "D", mkx([4]), 0),      # rare local exception on s4 in D!
    ]
    for r in obs:
        exact.observe(r)
        approx.observe(r)

    exact.compile_posterior()
    approx.compile_posterior()
    assert exact.telemetry["inference_exactness"] == "exact_component_factored"
    assert approx.telemetry["inference_exactness"] == "rb_z_smc"

    # G0-9b: Marginal prediction max abs error <= 0.02
    max_q_err = max(
        abs(approx.predict_clean_prob(s, x) - exact.predict_clean_prob(s, x))
        for s in scopes for x in all_x
    )
    assert max_q_err <= 0.02, f"G0-9b failed: max_q_err={max_q_err}"

    # G0-9c: Cross-task joint prediction max abs error <= 0.02
    probe_sub = all_x[::4]
    max_joint_err = max(
        abs(approx.predict_joint_clean_prob("D", xu, "A", xa) - exact.predict_joint_clean_prob("D", xu, "A", xa))
        for xu in probe_sub for xa in probe_sub
    )
    assert max_joint_err <= 0.02, f"G0-9c failed: max_joint_err={max_joint_err}"

    # G0-9d: Sharing gate P(M_{s,j}=1) max abs error <= 0.02 + exception veto consistency!
    max_m_err = max(
        abs(approx.posterior_sharing_prob(s, j) - exact.posterior_sharing_prob(s, j))
        for s in scopes for j in range(6)
    )
    assert max_m_err <= 0.02, f"G0-9d failed: max_m_err={max_m_err}"
    # Rare local exception s4 in D has very low P(M_{D,4}=1) in BOTH exact and approx!
    assert exact.posterior_sharing_prob("D", 4) < 0.15 and approx.posterior_sharing_prob("D", 4) < 0.15

    # G0-9e: Acquisition decision regret <= 5%
    cands = [(i, all_x[i], 1.0) for i in range(len(all_x))]
    ex_scores = dict(exact.score_probes_brier_covariance("D", cands, scope_weights=weights, use_domains=use_domains, mode="utility"))
    ap_scores = dict(approx.score_probes_brier_covariance("D", cands, scope_weights=weights, use_domains=use_domains, mode="utility"))
    best_ex_key = max(ex_scores, key=lambda k: ex_scores[k])
    best_ap_key = max(ap_scores, key=lambda k: ap_scores[k])
    u_opt = ex_scores[best_ex_key]
    u_chosen = ex_scores[best_ap_key]
    rel_regret = (u_opt - u_chosen) / u_opt if u_opt > 1e-6 else 0.0
    assert rel_regret <= 0.05, f"G0-9e failed: rel_regret={rel_regret:.4f} (opt={u_opt:.5f}, chosen={u_chosen:.5f})"


def test_g0_9g_and_h_contradiction_and_noisy_soft_path() -> None:
    """G0-9g & G0-9h: Hard CNF detects MODEL_INADEQUATE; noisy path NEVER turns noisy labels into hard constraints!"""
    shared = ("s0", "s1", "s2")
    # 1. Hard path detects contradiction cleanly
    hard = HighDScopedTransportInference(("A",), shared, (), noise_eta=0.0, enable_sharing=False)
    hard.observe(_mk_rec("p1", "A", {"s0": False, "s1": False, "s2": False}, 1))
    hard.observe(_mk_rec("n1", "A", {"s0": False, "s1": False, "s2": False}, 0))
    hard.compile_posterior()
    assert hard.contradiction_by_scope["A"] == "MODEL_INADEQUATE"

    # 2. Noisy path (eta=0.05) retains full support (0 < q < 1) even on contradictory labels (B-03 / G0-9h)!
    noisy = HighDScopedTransportInference(("A",), shared, (), noise_eta=0.05, enable_sharing=False)
    noisy.observe(_mk_rec("p1", "A", {"s0": False, "s1": True, "s2": True}, 1))
    noisy.observe(_mk_rec("n1", "A", {"s0": False, "s1": True, "s2": True}, 0))
    noisy.compile_posterior()
    assert noisy.contradiction_by_scope["A"] == "OK"
    q = noisy.predict_clean_prob("A", {"s0": False, "s1": True, "s2": True})
    assert 0.05 < q < 0.95


def test_highd_d24_sparse_exact_routing_fast() -> None:
    """B-04: d=24 sparse factor graph decomposes into small components & solves 100% EXACTLY in milliseconds!"""
    d = 24
    shared = tuple(f"s{i}" for i in range(d))
    scopes = ("A", "B", "C", "D")
    hi = HighDScopedTransportInference(scopes, shared, (), p_share=0.88, noise_eta=0.0, enable_sharing=True)

    def mkx(false_idxs: Sequence[int]) -> Dict[str, bool]:
        fs = set(false_idxs)
        return {f"s{i}": (i not in fs) for i in range(d)}

    # 6 disjoint 4-variable coupled clusters across 4 tasks (6 * 2^4 = 96 states vs 2^24 = 16.7M!)
    ev = 0
    for sc in ("A", "B", "C"):
        hi.observe(_mk_rec(f"pos_{ev}", sc, mkx([i for i in range(d) if i % 4 >= 2]), 1))
        ev += 1
        for blk in range(6):
            base = blk * 4
            hi.observe(_mk_rec(f"neg_{ev}", sc, mkx([base, base + 1]), 0))
            ev += 1

    hi.compile_posterior()
    assert hi.telemetry["inference_exactness"] == "exact_component_factored"
    assert hi.telemetry["route_counts"]["E3_RB_SMC"] == 0
    assert hi.telemetry["last_compile_ms"] < 250.0  # sub-250ms exact inference on d=24!
    zm = hi.posterior_z_marginals()
    # Every pruned var (i % 4 >= 2) has very low Z posterior; coupled pairs (0,1), (4,5), ... have high posterior!
    for i in range(d):
        if i % 4 >= 2:
            assert zm[f"s{i}"] < 0.05
        else:
            assert zm[f"s{i}"] > 0.60
