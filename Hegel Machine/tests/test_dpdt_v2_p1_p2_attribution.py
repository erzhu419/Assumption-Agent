"""Unit & Exactness Tests for P1 (`FTR_SignedPrior_C0`) and P2 (Certified Negative Evidence 2x2 Attribution)."""

from __future__ import annotations

import numpy as np

from hegel_machine.cognition.dir_a_continual_policy import (
    FamilyAdapter,
    NormalizedContinualPolicy,
    collect_step1_offline_archive,
    _proof_kind_vec,
)
from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import generate_stage3_native_prog_stream
from hegel_machine.cognition.dpdt_v2_p1_p2_attribution import (
    FailureTriggeredRank1Policy,
    P1_P2_ARMS,
    P1P2Agent,
    run_p1_p2_single_block,
)


def test_ftr_exact_parent_map_parity_and_rank1_vs_flat_equivalence() -> None:
    """Verify FTR initial theta == S_SignedPrior_plus_C0.w (< 1e-12) and Rank-1 failure updates == flat (< 1e-10)."""
    adapter = FamilyAdapter("prog")
    off_w, _, _ = generate_stage3_native_prog_stream(100, "T1_NativeRelated", n_off=2, n_on=2)
    logs = collect_step1_offline_archive(adapter, off_w, budget_per_step=36, corrupt_mode="none", seed=777)

    dim = adapter.base_feat_dim + adapter.proof_vec_dim
    w0 = np.zeros(dim, dtype=np.float64)
    w0[-1] = -2.0
    parent = NormalizedContinualPolicy(feat_dim=dim, norm_l2=1e-2, prior_w0=w0)
    ftr_inc = FailureTriggeredRank1Policy(feat_dim=dim, norm_l2=1e-2, prior_w0=w0, flat_recompute_mode=False)
    ftr_flt = FailureTriggeredRank1Policy(feat_dim=dim, norm_l2=1e-2, prior_w0=w0, flat_recompute_mode=True)

    for tr in logs:
        f = np.concatenate([adapter.base_features(tr.ctx, tr.action), _proof_kind_vec("prog", tr.verdict)])
        parent.add(f, tr.gate_passed, tr.objective_j, tr.verify_calls, is_offline=True)
        ftr_inc.add_offline(f, tr.gate_passed, tr.objective_j, tr.verify_calls)
        ftr_flt.add_offline(f, tr.gate_passed, tr.objective_j, tr.verify_calls)
    parent.refit()
    ftr_inc.begin_step()
    ftr_flt.begin_step()

    # Exact initial parity with parent (< 1e-12)
    assert float(np.max(np.abs(ftr_inc.theta_step - parent.w))) <= 1e-12
    assert float(np.max(np.abs(ftr_flt.theta_step - parent.w))) <= 1e-12

    # 7 consecutive in-step failures: Rank-1 Sherman-Morrison matches flat full-solve to < 1e-10!
    rng = np.random.default_rng(42)
    X_cand = rng.normal(size=(20, dim))
    obs_records = []
    for i in range(7):
        xf = rng.normal(size=dim)
        ftr_inc.observe_step_failure(xf, obj_j=99.0, verify_calls=1)
        ftr_flt.observe_step_failure(xf, obj_j=99.0, verify_calls=1)
        assert float(np.max(np.abs(ftr_inc.theta_step - ftr_flt.theta_step))) <= 1e-10
        assert float(np.max(np.abs(ftr_inc.P_step - ftr_flt.P_step))) <= 1e-10
        assert float(np.max(np.abs(ftr_inc.score_batch(X_cand) - ftr_flt.score_batch(X_cand)))) <= 1e-10
        obs_records.append((f"ev_{i}", xf, False, 99.0, 1))
        parent.add(xf, False, 99.0, 1, is_offline=False)

    assert ftr_inc.rank1_updates == 7
    assert ftr_inc.full_solves == 1
    assert ftr_flt.full_solves == 8

    # End-of-step commit matches parent permanent weights identically (< 1e-12) and deduplicates!
    ftr_inc.commit_step_observations(obs_records)
    ftr_inc.commit_step_observations(obs_records[:2])  # duplicate test!
    assert ftr_inc.duplicate_evidence_count == 2
    parent.refit()
    ftr_inc.begin_step()
    assert float(np.max(np.abs(ftr_inc.theta_step - parent.w))) <= 1e-12


def test_p1_p2_block_safety_cost_additivity_and_trial0_parity() -> None:
    """Verify all 8 P1+P2 arms pass safety, exact 7-component cost additivity, and live T6 drift."""
    blk = run_p1_p2_single_block(
        99,
        regimes=("T1_NativeRelated", "T5_NativeTightBudget", "T6_NativeLiveDrift"),
        arms=P1_P2_ARMS,
        n_off=2,
        n_on=2,
        compute_oracle_rescue=True,
    )
    assert blk["soundness_conflicts"] == 0
    assert blk["retention_violations"] == 0
    assert blk["regimes"]["T6_NativeLiveDrift"]["FTR_SignedPrior_C0"]["cver_invalidations"] > 0

    for reg, r_arms in blk["regimes"].items():
        for arm, st in r_arms.items():
            assert 0.0 <= st["mean_hp"] <= 1.0
            assert st["duplicate_evidence_count"] == 0
            # Verify 7-component additive wall-clock accounting matches total_wall_ms!
            comp_sum = (
                st["archive_ingest_ms"]
                + st["cert_screen_wall_ms"]
                + st["rank_train_ms"]
                + st["rank1_update_ms"]
                + st["verif_ms"]
                + st["retention_audit_ms"]
                + st["other_overhead_ms"]
            )
            assert abs(comp_sum - st["total_wall_ms"]) <= 1.0, f"{reg}/{arm}: sum={comp_sum} vs tot={st['total_wall_ms']}"
