"""Gate 1.5 Kill-Screen Smoke, Integrity & Protocol Invariance Tests (`ALDD-T17..T18`)."""

from __future__ import annotations

import numpy as np

from hegel_machine.cognition.aldd_v2_kill_screen import (
    SEQ_WORLDS,
    W8_REGIMES,
    _paired_t_stats,
    evaluate_sequential_world,
    evaluate_w6_scoped_barriers,
    evaluate_w8_semantic_evidence_reuse,
    run_kill_screen,
)


def test_kill_screen_smoke_and_invariants() -> None:
    res = run_kill_screen(dev_seeds=(9000, 9001), qual_seeds=(9100, 9101), w0_null_seeds=(9200, 9201))
    for cohort_name in ("dev_v2_1", "qual_v2_1"):
        c = res[cohort_name]
        inv = c["invariants"]
        assert inv["max_k2_pred_diff"] <= 1e-10
        assert inv["max_grad_main_on_refuted_norm"] == 0.0
        assert inv["max_fisher_refuted_norm"] == 0.0
        assert inv["w6_aldd_false_prunings_total"] == 0
        assert inv["w6_post_v2_prunings_total"] == 0
        assert inv["w8_aldd_false_prunings_total"] == 0
        for wn in SEQ_WORLDS:
            assert wn in c["sequential_worlds"]
            arms = c["sequential_worlds"][wn]["arms"]
            for req in (
                "ALDD_DAG",
                "ALDD_DAG_RoleReserved",
                "ALDD_DAG_LCAComputeOnly",
                "ALDD_Tree",
                "Root_Only",
                "K1_Flat_Centered_GroupARD",
                "K2_IndependentFlatReplay",
                "K3_Online_Stacking_FixedDepths",
                "K4_PermutationInvariant_CompleteMask_BMA",
                "K5_ExactMatchedRandomStrip",
                "K6_MultiSource_EB_Bank",
                "IncrementalCluster_BMA",
                "M00_Static_Global",
                "M01_Static_Selective",
                "M10_Dynamic_Global",
                "M11_Dynamic_Selective",
                "Oracle_KnownMask_FiniteData",
                "Oracle_Hindsight_BestBeta",
            ):
                assert req in arms
            # Verify K2 actually ran independent fits & predictions!
            assert arms["K2_IndependentFlatReplay"]["cost_mean"]["c_fit"] > 0
            assert arms["K2_IndependentFlatReplay"]["cost_mean"]["c_pred"] > 0
            assert arms["K2_IndependentFlatReplay"]["max_abs_diff_vs_dag"] <= 1e-10
        for reg in W8_REGIMES:
            assert reg in c["W8_Regimes"]


def test_w6_scoped_barrier_soundness_and_transitive_revocation() -> None:
    seen_branches = set()
    for s in range(100, 115):
        r = evaluate_w6_scoped_barriers(s)
        seen_branches.add(r["unvalid_branch"])
        assert r["aldd_false_prunings_pre_revoke"] == 0
        assert r["aldd_false_prunings_post_revoke"] == 0
        assert r["aldd_false_prunings"] == 0
        assert r["aldd_valid_pruning_retention_rate"] == 1.0
        assert r["aldd_post_revoke_retention_rate"] == 1.0
        assert r["post_v2_prunings"] == 0
        assert r["unscoped_negcontrol_false_prunings"] > 0
        assert r["initial_minimal_cover_size"] == 2
        assert r["post_revoke_cover_size"] == 3
    # Confirm randomized multi-world W6 scopes vary across seeds!
    assert len(seen_branches) >= 2


def test_paired_t_stats_tiny_positive_standard_error() -> None:
    from scipy.stats import t

    diffs = np.array([-1.0, 2.0, 4.0]) * 1e-15
    result = _paired_t_stats(diffs)
    assert 0 < result["se"] < 1e-12
    statistic = np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(len(diffs)))
    assert result["p_two_sided"] == 2.0 * t.sf(abs(statistic), df=2)
    assert result["p_one_sided_gt0"] == t.sf(statistic, df=2)
    assert result["p_one_sided_lt0"] == t.sf(-statistic, df=2)


def test_aldd_t17_w8_no_oracle_order_shortcut_and_k2_parity() -> None:
    """ALDD-T17: Shared-shuffled W8a & unbiased W8b eliminate the 100% positional shortcut,
    use zero hidden `fam` auth, and verify true independent K2 parity <= 1e-10.
    """
    nolearn_orig = []
    nolearn_rand = []
    for s in range(3000, 3008):
        r_a = evaluate_w8_semantic_evidence_reuse(s, regime="W8a_ShuffledJoint")
        for arm, d in r_a.items():
            assert d["false_prunings"] == 0
            assert 0.0 <= d["solve_rate_all"] <= 1.0
        assert r_a["ALDD_DAG"]["k2_max_abs_diff"] <= 1e-10
        assert r_a["ALDD_DAG"]["k2_cost"]["c_fit"] > 0
        assert r_a["ALDD_DAG"]["k2_cost"]["c_pred"] > 0
        nolearn_orig.append(r_a["NoLearn_C0_OriginalOrder"]["solve_rate_all"])
        nolearn_rand.append(r_a["NoLearn_C0_RandomOrder"]["solve_rate_all"])

        r_b = evaluate_w8_semantic_evidence_reuse(s, regime="W8b_UnbiasedJoint")
        assert r_b["ALDD_DAG"]["false_prunings"] == 0
        assert r_b["ALDD_DAG"]["k2_max_abs_diff"] <= 1e-10

    # Confirm NoLearn_C0_OriginalOrder reproduces the historical shortcut (~1.0),
    # while NoLearn_C0_RandomOrder drops sharply once pools are shuffled!
    assert float(np.mean(nolearn_orig)) > 0.95
    assert float(np.mean(nolearn_rand)) < float(np.mean(nolearn_orig)) - 0.15


def test_aldd_t18_k4_complete_mask_group_permutation_invariance() -> None:
    """ALDD-T18: Permuting group indices leaves K4_PermutationInvariant_CompleteMask_BMA
    predictions & MSE invariant to <= 1e-10!
    """
    r_id = evaluate_sequential_world("W1_CreamStripping", 3005, group_perm=[0, 1, 2, 3, 4, 5])
    r_perm = evaluate_sequential_world("W1_CreamStripping", 3005, group_perm=[5, 3, 0, 4, 2, 1])
    k4_a = r_id["K4_PermutationInvariant_CompleteMask_BMA"]
    k4_b = r_perm["K4_PermutationInvariant_CompleteMask_BMA"]
    assert abs(k4_a["mse_post_origin"] - k4_b["mse_post_origin"]) <= 1e-10
    assert abs(k4_a["nll_post_origin"] - k4_b["nll_post_origin"]) <= 1e-10
