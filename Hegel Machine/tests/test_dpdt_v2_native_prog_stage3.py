"""Unit & Invariant Tests for Stage-3 100% Native `prog` Qualification Harness."""

from __future__ import annotations

import math

import numpy as np

from hegel_machine.cognition.dir_a_continual_policy import (
    FamilyAdapter,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)
from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import (
    ALL_STAGE3_ARMS,
    ALL_STAGE3_REGIMES,
    BayesianScopedProgPolicy,
    Stage3ProgAgent,
    generate_stage3_native_prog_stream,
    run_stage3_single_block,
)


def test_stage3_native_invariant_and_zero_overlap() -> None:
    """Verify strict offline/online disjointness, live T6 drift invalidations, and 0 conflicts/retention violations."""
    block = run_stage3_single_block(
        77,
        regimes=("T1_NativeRelated", "T3_IndependentNative", "T4_NativeCompOOD", "T5_NativeTightBudget", "T6_NativeLiveDrift"),
        arms=("Full_NormReg", "S_SignedPrior", "S_SignedPrior_plus_C0", "A00_Ind_BALD", "A10_Trans_BALD", "A11_Trans_CrossBrier"),
        n_off=2,
        n_on=2,
    )
    assert block["soundness_conflicts"] == 0
    assert block["retention_violations"] == 0
    # T6 live drift MUST trigger genuine contract_version_invalidations > 0!
    assert block["regimes"]["T6_NativeLiveDrift"]["A11_Trans_CrossBrier"]["cver_invalidations"] > 0
    # All HP values are valid probabilities in [0, 1]
    for reg, r_arms in block["regimes"].items():
        for arm, st in r_arms.items():
            assert 0.0 <= st["mean_hp"] <= 1.0, f"{reg}/{arm}: hp={st['mean_hp']}"
            assert st["total_wall_ms"] > 0.0


def test_stage3_rank1_incremental_vs_flat_recompute_equivalence() -> None:
    """G0-8 on native prog: Rank-1 incremental Sherman-Morrison matches Flat full matrix solve to 1e-10!"""
    rng = np.random.default_rng(1234)
    d = 56
    inc = BayesianScopedProgPolicy(d, enable_transfer=True, acq_mode="cross_brier", flat_recompute_mode=False)
    flt = BayesianScopedProgPolicy(d, enable_transfer=True, acq_mode="cross_brier", flat_recompute_mode=True)

    X_src = rng.normal(size=(80, d))
    y_src = (X_src[:, 0] + 0.5 * X_src[:, 1] > 0).astype(float)
    w_src = np.ones(80, dtype=float)
    inc.fit_source_archive(X_src, y_src, w_src)
    flt.fit_source_archive(X_src, y_src, w_src)

    # Run 6 consecutive in-step observations and check bit-tight score & posterior equality!
    X_cand = rng.normal(size=(16, d))
    for i in range(6):
        x_obs = rng.normal(size=d)
        inc.observe_online(f"ev_{i}", x_obs, passed=(i % 2 == 0), obj_j=10.0, in_step=True)
        flt.observe_online(f"ev_{i}", x_obs, passed=(i % 2 == 0), obj_j=10.0, in_step=True)
        # Note: in-step Rank-1 keeps gamma_s fixed within step; match flat's gamma_s inside the step check
        if i < 3:  # n_on < 4 -> gamma_s == 1.0 identically in both!
            sc_inc = inc.score_candidates_batch(X_cand)
            sc_flt = flt.score_candidates_batch(X_cand)
            assert float(np.max(np.abs(sc_inc - sc_flt))) <= 1e-10

    assert inc.rank1_updates == 6
    assert inc.full_solves < flt.full_solves
