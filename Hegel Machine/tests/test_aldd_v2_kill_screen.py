"""Gate 1 Kill-Screen Smoke & Integrity Tests (`test_aldd_v2_kill_screen.py`)."""

from __future__ import annotations

from hegel_machine.cognition.aldd_v2_kill_screen import (
    SEQ_WORLDS,
    evaluate_w6_scoped_barriers,
    evaluate_w8_semantic_evidence_reuse,
    run_kill_screen,
)


def test_kill_screen_smoke_and_invariants() -> None:
    res = run_kill_screen(dev_seeds=(1000, 1001), qual_seeds=(2000, 2001))
    for cohort_name in ("dev", "qual"):
        c = res[cohort_name]
        inv = c["invariants"]
        assert inv["max_k2_pred_diff"] <= 1e-10
        assert inv["max_grad_main_on_refuted_norm"] == 0.0
        assert inv["max_fisher_refuted_norm"] == 0.0
        assert inv["w6_aldd_false_prunings_total"] == 0
        assert inv["w8_aldd_false_prunings_total"] == 0
        for wn in SEQ_WORLDS:
            assert wn in c["sequential_worlds"]
            arms = c["sequential_worlds"][wn]["arms"]
            for req in (
                "ALDD_DAG",
                "ALDD_Tree",
                "Root_Only",
                "K1_Flat_Centered_GroupARD",
                "K2_Flat_DynamicScopedBank",
                "K3_Online_Stacking_FixedDepths",
                "K4_Static_CompleteMask_BMA",
                "K5_Dynamic_RandomMatchedStrip",
                "K6_Overlapping_SharedPrivate_MTL",
                "COBWEB_SamePredictiveHeads",
                "M00_Static_Global",
                "M01_Static_Selective",
                "M10_Dynamic_Global",
                "M11_Dynamic_Selective",
                "Oracle_KnownMask_FiniteData",
                "Oracle_Hindsight_BestBeta",
            ):
                assert req in arms


def test_w6_scoped_barrier_soundness_and_negcontrol_contrast() -> None:
    r = evaluate_w6_scoped_barriers(123)
    assert r["aldd_false_prunings"] == 0
    assert r["aldd_valid_pruning_retention_rate"] == 1.0
    assert r["unscoped_negcontrol_false_prunings"] > 0
    assert r["initial_minimal_cover_size"] == 2
    assert r["post_revoke_cover_size"] == 3
    assert r["tree_lookup_ops"] < r["flat_lookup_ops"]


def test_w8_semantic_evidence_reuse_zero_false_prunings_and_parity() -> None:
    r = evaluate_w8_semantic_evidence_reuse(456)
    for arm, d in r.items():
        assert d["false_prunings"] == 0
        assert 0.0 <= d["solve_rate_all"] <= 1.0
    assert r["ALDD_DAG"]["k2_max_abs_diff"] <= 1e-10
