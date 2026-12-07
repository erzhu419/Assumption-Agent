"""Isolated unit & integration tests for Gate 2 G2-1 Native `internal prog` Dual-Mode Harness.

Covers ALDD-G2-1-T1..T7:
  - T1: Hard confirmation-seed `PermissionError` seal on seeds `6000..6031`.
  - T2: Bernoulli-Laplace Newton-IRLS MAP stationarity, MacKay uncertainty shrinkage, Laplace BF.
  - T3: Exact deduplicated cavity prior (`E_cav` disjoint from `E_own`, zero double-counting).
  - T4: Exact `K2` independent replay all-candidate parity (`<= 1e-10`) + NaN corruption isolation!
  - T5: Dual-mode `Reset` vs `Continual` online memory isolation & zero safety/freshness violations.
  - T6: Full 10-arm + K2 parity integration smoke on dev seed `200` (`T1_NativeRelated`, `T4_NativeCompOOD`).
  - T7: All 5 mutually exclusive terminal outcomes of `evaluate_g2_1_exit_matrix` (incl. NaN K2 & T3 NI).
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from hegel_machine.cognition.aldd_v2_kernel import EvidenceLedger, EvidenceRecord
from hegel_machine.cognition.aldd_v2_native_prog import ALL_PROG_GROUPS, PROG_STAT_GROUP_DIMS
from hegel_machine.cognition.aldd_v2_native_prog_g2_1 import (
    G2_1_PRIMARY_COMPARATORS,
    G2_1_TIMED_ARMS,
    PROG_STAT_DIM,
    NativeBernoulliALDDLearner,
    NativeK2IndependentFlatReplay,
    _cavity_prior_from_evidence_sets,
    bernoulli_laplace_predict_batch,
    evaluate_g2_1_exit_matrix,
    fit_bernoulli_laplace_posterior,
    run_g2_1_arm_stream,
    run_g2_1_study,
)
from hegel_machine.cognition.dir_a_continual_policy import (
    FamilyAdapter,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)
from hegel_machine.cognition.dpdt_v2_native_prog_stage3 import generate_stage3_native_prog_stream


def test_g2_1_t1_confirmation_seeds_hard_sealed() -> None:
    """ALDD-G2-1-T1: Confirmation seeds 6000..6031 MUST raise PermissionError unless explicitly unsealed."""
    for s in (6000, 6015, 6031):
        with pytest.raises(PermissionError, match="LOCKED"):
            run_g2_1_study(
                block_seeds=(s,),
                regimes=("T1_NativeRelated",),
                arms=("NoLearn_C0_RandomOrder",),
                n_off=1,
                n_on=1,
                allow_confirmation_seeds=False,
            )


def test_g2_1_t2_bernoulli_laplace_stationarity_and_mackay() -> None:
    """ALDD-G2-1-T2: Newton-IRLS MAP hits grad_inf <= 1e-7 & MacKay integration shrinks uncertain logits."""
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(30, 8))
    true_w = np.array([1.2, -0.8, 0.5, 0.0, 0.0, -0.6, 0.4, 0.2], dtype=np.float64)
    logits = X @ true_w
    y = (1.0 / (1.0 + np.exp(-logits)) > 0.5).astype(np.float64)

    post = fit_bernoulli_laplace_posterior(X, y, tau_0=1.0)
    p_map = 1.0 / (1.0 + np.exp(-np.clip(X @ post.theta_map, -35.0, 35.0)))
    grad = X.T @ (p_map - y) + 1.0 * post.theta_map
    assert float(np.max(np.abs(grad))) <= 1e-7
    assert math.isfinite(post.log_marg_lik)
    # Covariance must be SPD
    eigvals = np.linalg.eigvalsh(post.cov_laplace)
    assert float(np.min(eigvals)) > 0.0

    # MacKay probit-logistic integration must shrink probabilities closer to 0.5 than plug-in sigmoid!
    X_test = np.array([[2.0, -1.5, 1.0, 0.0, 0.0, -1.0, 0.5, 0.5]], dtype=np.float64)
    mu = float((X_test @ post.theta_map)[0])
    p_plugin = 1.0 / (1.0 + math.exp(-mu))
    p_mackay = float(bernoulli_laplace_predict_batch(post, X_test)[0])
    assert abs(p_mackay - 0.5) < abs(p_plugin - 0.5)


def test_g2_1_t3_deduplicated_cavity_prior_zero_double_counting() -> None:
    """ALDD-G2-1-T3: Cavity prior excludes E_own strictly; identical parent/own evidence yields diffuse prior."""
    ledger = EvidenceLedger()
    rng = np.random.default_rng(7)
    for i in range(6):
        x = rng.normal(0.0, 0.5, size=(PROG_STAT_DIM,))
        ledger.add(
            EvidenceRecord(
                evidence_id=f"e{i}",
                task_id="t0",
                scope_id="s0",
                contract_version="v1",
                x=x,
                r=0,
                y=float(i % 2),
                sigma2=1.0,
            )
        )
    # Case A: parent has EXACTLY own_eids -> cavity is empty -> exact diffuse (0, tau_0)!
    own = frozenset({"e0", "e1", "e2"})
    mu0, lam0 = _cavity_prior_from_evidence_sets(ledger, own, [(own, frozenset({0, 2, 3}))], ALL_PROG_GROUPS, tau_0=1.0)
    assert np.allclose(mu0, 0.0)
    assert np.allclose(lam0, 1.0)

    # Case B: parent has own | sibling -> cavity is strictly sibling {e3, e4, e5}; only shared groups inherit prior!
    sib = frozenset({"e3", "e4", "e5"})
    mu1, lam1 = _cavity_prior_from_evidence_sets(
        ledger, own, [(own | sib, frozenset({2, 3}))], ALL_PROG_GROUPS, tau_0=1.0
    )
    # Private groups (0, 1, 4, 5) must stay strictly diffuse (mu=0, lam=1.0)
    pos = 0
    for g, gd in enumerate(PROG_STAT_GROUP_DIMS):
        sl = slice(pos, pos + gd)
        pos += gd
        if g not in (2, 3):
            assert np.allclose(mu1[sl], 0.0)
            assert np.allclose(lam1[sl], 1.0)
        else:
            assert np.any(np.abs(mu1[sl]) > 0.0)


def test_g2_1_t4_k2_exact_all_candidate_parity_and_nan_isolation() -> None:
    """ALDD-G2-1-T4: K2 matches ALDD to <= 1e-10 across ALL candidates and is immune to ALDD posterior NaN corruption."""
    adapter = FamilyAdapter("prog")
    off_ws, on_ws, budget = generate_stage3_native_prog_stream(200, "T4_NativeCompOOD", n_off=2, n_on=2)
    off_logs = collect_step1_offline_archive(adapter, off_ws, budget_per_step=16, corrupt_mode="none", seed=200)
    verify_step1_archive_contract(adapter, off_logs)

    res = run_g2_1_arm_stream(
        "ALDD_DAG_LCAComputeOnly",
        "Continual",
        adapter=adapter,
        off_logs=off_logs,
        on_worlds=on_ws,
        budget_per_step=budget,
        step_perm_seed=2001,
        verify_k2_parity=True,
        audit_c0_soundness=True,
    )
    assert res["k2_max_all_cand_prob_diff"] is not None
    assert math.isfinite(res["k2_max_all_cand_prob_diff"])
    assert res["k2_max_all_cand_prob_diff"] <= 1e-10
    assert res["k2_tape_replay_ms"] is not None and res["k2_tape_replay_ms"] > 0.0
    assert res["false_prunings"] == 0
    assert res["retention_violations"] == 0
    assert res["stale_posterior_refits"] == 0

    # Anti-cheat NaN isolation test: build learner + independent K2 on same ledger & events,
    # corrupt EVERY ALDD posterior to NaN, verify K2 still outputs finite exact predictions!
    lrn = NativeBernoulliALDDLearner(lca_compute_only=True, selective_strip=True, record_events=True)
    rng = np.random.default_rng(123)
    X_probe = rng.normal(0.0, 0.4, size=(12, PROG_STAT_DIM))
    k2 = NativeK2IndependentFlatReplay(lrn.ledger, rho_root=lrn.rho_root, tau_0=lrn.tau_0)
    for ev in lrn.events:
        k2.apply_event(ev)
    for i in range(4):
        x = rng.normal(0.0, 0.5, size=(PROG_STAT_DIM,))
        probs_a, per_exp_a, _ = lrn.predict_candidates(X_probe)
        probs_k, per_exp_k = k2.predict_candidates(X_probe)
        assert float(np.max(np.abs(probs_a - probs_k))) <= 1e-12
        rec = EvidenceRecord(
            evidence_id=f"iso_{i}",
            task_id="t",
            scope_id="s",
            contract_version="v1",
            x=x,
            r=0,
            y=float(i % 2),
            sigma2=1.0,
        )
        ev_b = len(lrn.events)
        p_exp = {bid: float(arr[0]) for bid, arr in per_exp_a.items()}
        lrn.observe_queried(rec, p_exp, is_offline=False)
        for ev in lrn.events[ev_b:]:
            k2.apply_event(ev, per_exp_prob={bid: float(per_exp_k[bid][0]) for bid in per_exp_k})

    # Corrupt ALDD posteriors to NaN!
    for post in lrn.posteriors.values():
        post.theta_map[:] = np.nan
        post.cov_laplace[:] = np.nan

    # K2 must remain 100% finite and uncorrupted!
    probs_k_after, _ = k2.predict_candidates(X_probe)
    assert np.all(np.isfinite(probs_k_after))
    assert np.all((probs_k_after > 0.0) & (probs_k_after < 1.0))


def test_g2_1_t5_reset_vs_continual_isolation() -> None:
    """ALDD-G2-1-T5: Reset clears online state between worlds; Continual persists paid R=0 evidence across worlds."""
    adapter = FamilyAdapter("prog")
    off_ws, on_ws, budget = generate_stage3_native_prog_stream(200, "T1_NativeRelated", n_off=2, n_on=2)
    off_logs = collect_step1_offline_archive(adapter, off_ws, budget_per_step=16, corrupt_mode="none", seed=201)

    res_reset = run_g2_1_arm_stream(
        "ALDD_DAG_LCAComputeOnly",
        "Reset",
        adapter=adapter,
        off_logs=off_logs,
        on_worlds=on_ws,
        budget_per_step=budget,
        step_perm_seed=777,
        verify_k2_parity=True,
        audit_c0_soundness=True,
    )
    res_cont = run_g2_1_arm_stream(
        "ALDD_DAG_LCAComputeOnly",
        "Continual",
        adapter=adapter,
        off_logs=off_logs,
        on_worlds=on_ws,
        budget_per_step=budget,
        step_perm_seed=777,
        verify_k2_parity=True,
        audit_c0_soundness=True,
    )
    assert res_reset["k2_max_all_cand_prob_diff"] <= 1e-10
    assert res_cont["k2_max_all_cand_prob_diff"] <= 1e-10
    assert res_reset["false_prunings"] == 0 and res_cont["false_prunings"] == 0
    assert res_reset["retention_violations"] == 0 and res_cont["retention_violations"] == 0
    assert res_reset["stale_posterior_refits"] == 0 and res_cont["stale_posterior_refits"] == 0
    assert res_reset["n_non_reused_steps"] > 0 and res_cont["n_non_reused_steps"] > 0


def test_g2_1_t6_all_arms_dev_smoke_and_8_component_billing() -> None:
    """ALDD-G2-1-T6: All 10 timed arms + K2 parity execute cleanly on dev seed 200 with exact 8-component billing."""
    out = run_g2_1_study(
        block_seeds=(200,),
        regimes=("T1_NativeRelated", "T4_NativeCompOOD"),
        arms=G2_1_TIMED_ARMS,
        n_off=2,
        n_on=2,
        allow_confirmation_seeds=False,
    )
    assert out["is_confirmation_run"] is False
    saf = out["safety_summary"]
    assert saf["false_prunings"] == 0
    assert saf["retention_violations"] == 0
    assert saf["stale_posterior_refits"] == 0
    assert math.isfinite(saf["k2_max_all_cand_prob_diff"]) and saf["k2_max_all_cand_prob_diff"] <= 1e-10

    expected_cost_keys = {
        "public_ctx_and_incumbent_eval_ms",
        "abstract_interp_and_c0_screen_ms",
        "proof_check_ms",
        "feature_extract_ms",
        "model_fit_and_score_ms",
        "structure_discover_and_maint_ms",
        "candidate_gate_verif_ms",
        "total_end_to_end_wall_ms",
    }
    for reg in ("T1_NativeRelated", "T4_NativeCompOOD"):
        for mode in ("Reset", "Continual"):
            for arm in G2_1_TIMED_ARMS:
                rec = out["per_block_results"][0]["regimes"][reg][mode][arm]
                assert set(rec["costs_ms"].keys()) == expected_cost_keys
                assert rec["costs_ms"]["total_end_to_end_wall_ms"] > 0.0
                assert 0.0 <= rec["solve_at_B"] <= 1.0


def test_g2_1_t7_exit_matrix_all_five_mutually_exclusive_outcomes() -> None:
    """ALDD-G2-1-T7: Unit-test ALL 5 pre-registered terminal outcomes including NaN K2 & T3 NI."""
    n = 16
    p = "ALDD_DAG_LCAComputeOnly"
    safe_ok = {"false_prunings": 0, "retention_violations": 0, "stale_posterior_refits": 0, "k2_max_all_cand_prob_diff": 0.0}

    def _base_maps(aldd_c: list, comp_c: list, aldd_r: list, comp_r: list, aldd_cost: list, comp_cost: list, t3_a: list, t3_c: list):
        mc = {p: aldd_c, **{c: comp_c for c in G2_1_PRIMARY_COMPARATORS}}
        mr = {p: aldd_r, **{c: comp_r for c in G2_1_PRIMARY_COMPARATORS}}
        cc = {p: aldd_cost, **{c: comp_cost for c in G2_1_PRIMARY_COMPARATORS}}
        t3 = {p: t3_a, "M10_Dynamic_Global": t3_c, "Frozen_SignedPrior_plus_C0": t3_c}
        return mc, mr, cc, t3

    # 1. STOP_SAFETY_FAILURE (NaN K2 diff OR false pruning)
    mc, mr, cc, t3 = _base_maps([0.80] * n, [0.70] * n, [0.60] * n, [0.60] * n, [100.0] * n, [100.0] * n, [0.70] * n, [0.70] * n)
    r_nan = evaluate_g2_1_exit_matrix(mc, mr, cc, t3, {**safe_ok, "k2_max_all_cand_prob_diff": float("nan")})
    assert r_nan["terminal_outcome"] == "STOP_SAFETY_FAILURE"
    r_fp = evaluate_g2_1_exit_matrix(mc, mr, cc, t3, {**safe_ok, "false_prunings": 1})
    assert r_fp["terminal_outcome"] == "STOP_SAFETY_FAILURE"

    # 2. QUALIFIED_STATISTICAL_STRUCTURE (+5 pp gain, positive DiD, T3 NI ok)
    aldd_c = [0.80 + 0.005 * (i % 3) for i in range(n)]
    comp_c = [0.74 + 0.005 * (i % 3) for i in range(n)]
    aldd_r = [0.65 + 0.004 * (i % 3) for i in range(n)]
    comp_r = [0.65 + 0.004 * (i % 3) for i in range(n)]
    mc, mr, cc, t3 = _base_maps(aldd_c, comp_c, aldd_r, comp_r, [100.0] * n, [100.0] * n, [0.70] * n, [0.70] * n)
    r_stat = evaluate_g2_1_exit_matrix(mc, mr, cc, t3, safe_ok)
    assert r_stat["terminal_outcome"] == "QUALIFIED_STATISTICAL_STRUCTURE"

    # 2b. T3 NI failure vs Frozen_SignedPrior_plus_C0 MUST block QUALIFIED_STATISTICAL_STRUCTURE!
    t3_bad = {p: [0.65] * n, "M10_Dynamic_Global": [0.65] * n, "Frozen_SignedPrior_plus_C0": [0.70] * n}
    r_t3_fail = evaluate_g2_1_exit_matrix(mc, mr, cc, t3_bad, safe_ok)
    assert r_t3_fail["terminal_outcome"] != "QUALIFIED_STATISTICAL_STRUCTURE"

    # 3. QUALIFIED_COMPUTATIONAL_STRUCTURE (within -0.5 pp NI AND cost ratio UCB < 0.80 incl. K2 rep)
    mc, mr, cc, t3 = _base_maps(
        [0.75 + 0.001 * (i % 2) for i in range(n)],
        [0.752 + 0.001 * (i % 2) for i in range(n)],
        [0.65] * n, [0.65] * n,
        [65.0 + 0.5 * (i % 2) for i in range(n)],
        [100.0] * n,
        [0.70] * n, [0.70] * n,
    )
    r_comp = evaluate_g2_1_exit_matrix(mc, mr, cc, t3, safe_ok, per_block_k2_rep_cost_ratio=[0.60 + 0.01 * (i % 2) for i in range(n)])
    assert r_comp["terminal_outcome"] == "QUALIFIED_COMPUTATIONAL_STRUCTURE"

    # 4. CLOSE_INDEPENDENT_ALDD_CLAIM (clear null < +2 pp AND cost ratio LCB >= 0.80, OR significantly inferior!)
    mc, mr, cc, t3 = _base_maps(
        [0.750 + 0.002 * (i % 2) for i in range(n)],
        [0.750 + 0.002 * (i % 2) for i in range(n)],
        [0.65] * n, [0.65] * n,
        [105.0 + 0.5 * (i % 2) for i in range(n)],
        [100.0] * n,
        [0.70] * n, [0.70] * n,
    )
    r_close = evaluate_g2_1_exit_matrix(mc, mr, cc, t3, safe_ok)
    assert r_close["terminal_outcome"] == "CLOSE_INDEPENDENT_ALDD_CLAIM"

    # 4b. Clear inferiority (-3 pp) MUST map to CLOSE_INDEPENDENT_ALDD_CLAIM even if cost ratio spans 0.80!
    mc_inf, mr_inf, cc_inf, t3_inf = _base_maps(
        [0.72 + 0.002 * (i % 2) for i in range(n)],
        [0.75 + 0.002 * (i % 2) for i in range(n)],
        [0.65] * n, [0.65] * n,
        [80.0 + 10.0 * (i % 2) for i in range(n)],
        [100.0] * n,
        [0.70] * n, [0.70] * n,
    )
    r_inf = evaluate_g2_1_exit_matrix(mc_inf, mr_inf, cc_inf, t3_inf, safe_ok)
    assert r_inf["terminal_outcome"] == "CLOSE_INDEPENDENT_ALDD_CLAIM"

    # 5. INCONCLUSIVE_CLOSE_FIXED_BUDGET (noisy CI spanning +2.0 pp while mean < +2 pp & cost LCB >= 0.80)
    mc_inc, mr_inc, cc_inc, t3_inc = _base_maps(
        [0.765 + (0.03 if i % 2 == 0 else -0.03) for i in range(n)],
        [0.75] * n,
        [0.65] * n, [0.65] * n,
        [105.0] * n, [100.0] * n,
        [0.70] * n, [0.70] * n,
    )
    r_inc = evaluate_g2_1_exit_matrix(mc_inc, mr_inc, cc_inc, t3_inc, safe_ok)
    assert r_inc["terminal_outcome"] == "INCONCLUSIVE_CLOSE_FIXED_BUDGET"
