"""Adversarial Soundness, Cache-Invalidation, C2 Trace-Equivalence, and Zero-Leakage Suite (6 Pro Section 7.3)."""

from __future__ import annotations

import copy
import numpy as np
import pytest

from hegel_machine.cognition.certified_task_families import (
    CertifiedAction,
    PROG_ACTIONS,
    PROG_CATALOG,
    ProgContractBatch,
    ProgObligation,
    ProgTheoryState,
    SCI4D_ACTIONS,
    SCI4D_BY_ID,
    SCI4D_CATALOG,
    SciContractBatch,
    SciObligation,
    SciTheoryState,
    build_prog_screener,
    build_sci4d_screener,
    discover_exact_pairs,
    generate_prog_world,
    generate_sci4d_world,
    prog_evaluate_gate,
    prog_is_eligible,
    sci4d_evaluate_gate,
    sci4d_is_eligible,
)
from hegel_machine.cognition.dir_a_continual_policy import (
    ALL_CERT_REGIMES,
    FamilyAdapter,
    Step1HegelAgent,
    collect_step1_offline_archive,
    verify_step1_archive_contract,
)


def test_sci4d_adversarial_near_tolerance_and_high_curvature_soundness() -> None:
    """Adversarial high-frequency, scarce, near-tolerance, and shifted-boundary batches:
    ZERO conflicts between REFUTED and ANY actual-gate passing candidate!"""
    rng = np.random.default_rng(2026)
    screener = build_sci4d_screener()
    state = SciTheoryState()

    # High-frequency / near-tolerance exact paired batch where true law is sin(2*x0)*x1 + cos(2*x0)
    # with noise pushing RMSE right near tol_rmse = 0.08!
    rows = []
    for _ in range(4):
        p = np.array([rng.uniform(0.4, 2.3), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)])
        rows.append(p); rows.append(-p)
        q = p.copy(); q[0] = -q[0]
        rows.append(p); rows.append(q)
    X = np.vstack(rows)
    w_true = np.array([2.5, -1.8])
    y_clean = SCI4D_BY_ID["t4_bilin_sin01"].eval_design(X) @ w_true
    # Noise right near boundary tolerance
    y = y_clean + rng.normal(0.0, 0.045, size=len(X))
    Xh = rng.uniform(-2.0, 2.0, size=(20, 4))
    yh = SCI4D_BY_ID["t4_bilin_sin01"].eval_design(Xh) @ w_true + rng.normal(0.0, 0.03, size=20)
    hi_idx = np.where(np.abs(X[:, 0]) > 1.35)[0]  # shifted boundary!
    batch = SciContractBatch(
        obs_id="adv_hf_near_tol", step_index=0, domain_id="adv_d0", ancestor_group="G0",
        X_contract=X, y_contract=y, X_holdout=Xh, y_holdout=yh,
        tol_rmse=0.08, split_threshold=1.35, is_scarce=False, is_high_field_shift=False,
        pairs_global=discover_exact_pairs(X),
        pairs_hi=discover_exact_pairs(X[hi_idx]) if len(hi_idx) else discover_exact_pairs(np.zeros((0, 4))),
        hi_indices=hi_idx, contract_version="adv_v1",
    )

    n_ref = n_pass = 0
    for act in SCI4D_ACTIONS:
        if not sci4d_is_eligible(state, batch, act):
            continue
        v = screener.screen_candidate(state, batch, act, candidate_digest=act.digest, contract_version=batch.contract_version)
        r = sci4d_evaluate_gate(state, batch, act)
        if v.is_refuted:
            n_ref += 1
        if r.gate_passed:
            n_pass += 1
            assert not v.is_refuted, f"Soundness conflict on adversarial near-tol batch: {act} {v}"
    assert n_ref > 0 and n_pass > 0


def test_prog_all_96_abstract_invariants_exact_over_integers() -> None:
    """Verify every one of the 96 discrete program templates satisfies ALL claimed abstract invariants."""
    xs = list(range(-25, 26))
    for p in PROG_CATALOG:
        ys = [p.eval_int(x) for x in xs]
        if p.always_nonneg:
            assert all(y >= 0 for y in ys), p.template_id
        if p.always_even:
            assert all((y % 2) == 0 for y in ys), p.template_id
        if p.always_odd:
            assert all((y % 2) != 0 for y in ys), p.template_id
        if p.monotone_nondec:
            assert all(ys[i] <= ys[i + 1] for i in range(len(ys) - 1)), p.template_id
        if p.monotone_noninc:
            assert all(ys[i] >= ys[i + 1] for i in range(len(ys) - 1)), p.template_id
        if p.global_min is not None:
            assert min(ys) >= p.global_min, p.template_id
        if p.global_max is not None:
            assert max(ys) <= p.global_max, p.template_id
        for a, b in [(-10, -3), (-7, 7), (0, 9), (2, 8)]:
            lo, hi = p.abstract_interval(a, b)
            for x in range(a, b + 1):
                assert lo <= p.eval_int(x) <= hi, (p.template_id, a, b, x)


def test_dynamic_cache_premise_invalidation_on_state_and_contract_mutation() -> None:
    """Verify CertifiedRefutationScreener automatically invalidates cached verdicts when
    obligations, allowed_effects, or contract_version mutate (6 Pro Section 4.4 & R2!)."""
    screener = build_prog_screener()
    state = ProgTheoryState()
    act = CertifiedAction("LocalPatch", "id__log_abs")  # requires WRITE_LOG effect!

    # Contract v1: ONLY PURE allowed -> REFUTED (effect_violation)
    b1 = ProgContractBatch(
        obs_id="b1", step_index=0, domain_id="d0", ancestor_group="G0",
        contract_io=((-2, 2), (3, 3)), holdout_io=((1, 1),),
        allowed_effects=frozenset(), guard_threshold=4, is_scarce=False,
        is_high_field_shift=False, contract_version="v1_pure",
    )
    v1 = screener.screen_candidate(state, b1, act, candidate_digest=act.digest, contract_version=b1.contract_version)
    assert v1.is_refuted and v1.proof_kind == "effect_violation"
    assert not v1.cache_hit

    # Repeat identical lookup -> cache hit
    v1b = screener.screen_candidate(state, b1, act, candidate_digest=act.digest, contract_version=b1.contract_version)
    assert v1b.is_refuted and v1b.cache_hit

    # Mutate contract premise: WRITE_LOG now allowed -> MUST invalidate cache and return UNKNOWN!
    b2 = ProgContractBatch(
        obs_id="b1", step_index=0, domain_id="d0", ancestor_group="G0",
        contract_io=((-2, 2), (3, 3)), holdout_io=((1, 1),),
        allowed_effects=frozenset({"WRITE_LOG"}), guard_threshold=4, is_scarce=False,
        is_high_field_shift=False, contract_version="v2_log_allowed",
    )
    v2 = screener.screen_candidate(state, b2, act, candidate_digest=act.digest, contract_version=b2.contract_version)
    assert not v2.is_refuted and not v2.cache_hit
    assert screener.costs.invalidated_lookups >= 1

    # Also test same obs_id & same contract_version across two distinct sci4d worlds (content-digest invalidation!)
    sci_scr = build_sci4d_screener()
    w_a = generate_sci4d_world(9000, regime="R1_Aligned", is_offline_source=True)
    w_b = generate_sci4d_world(9002, regime="R1_Aligned", is_offline_source=True)
    assert w_a.batches[0].obs_id == w_b.batches[0].obs_id
    st_s = SciTheoryState()
    act_s = CertifiedAction("LocalRefit", "e4_mix_012")
    va = sci_scr.screen_candidate(st_s, w_a.batches[0], act_s, candidate_digest=act_s.digest, contract_version=w_a.batches[0].contract_version)
    vb = sci_scr.screen_candidate(st_s, w_b.batches[0], act_s, candidate_digest=act_s.digest, contract_version=w_b.batches[0].contract_version)
    assert not vb.cache_hit
    assert sci_scr.costs.invalidated_lookups >= 1
    if vb.is_refuted:
        assert not sci4d_evaluate_gate(st_s, w_b.batches[0], act_s).gate_passed


@pytest.mark.parametrize("family", ["sci4d", "prog"])
def test_c2_bit_exact_trace_equivalence_and_zero_probe_leak(family: str) -> None:
    """Verify:
      1. C2: GE_NoFilt_NormReg and P_Penalty_TraceEq produce BIT-EXACT identical candidate traces!
      2. Zero leakage: mutating unseen world.probes & world.regime leaves ALL candidate traces byte-identical!
      3. R3a & R3b archive contracts enforce exact public-context verify_calls consistency!
    """
    adapter = FamilyAdapter(family)
    off_w = [adapter.generate_world(9000 + i, regime="R1_Aligned", is_offline_source=True) for i in range(3)]
    on_w = [adapter.generate_world(9100 + i, regime="R1_Aligned", is_offline_source=False) for i in range(2)]

    # Verify R3a & R3b archive contracts
    for cmode in ("global35", "unrefuted35"):
        logs_c = collect_step1_offline_archive(adapter, off_w, budget_per_step=24, corrupt_mode=cmode, seed=9200)
        verify_step1_archive_contract(adapter, logs_c)

    logs = collect_step1_offline_archive(adapter, off_w, budget_per_step=24, corrupt_mode="global35", seed=9201)
    ag_hard = Step1HegelAgent(adapter, "GE_NoFilt_NormReg", explore_seed=9300)
    ag_pen = Step1HegelAgent(adapter, "P_Penalty_TraceEq", explore_seed=9300)
    ag_hard.ingest_offline_logs(logs)
    ag_pen.ingest_offline_logs(logs)

    for w in on_w:
        r_h, tr_h = ag_hard.run_world(w, budget_per_step=8)
        r_p, tr_p = ag_pen.run_world(w, budget_per_step=8)
        assert tr_h == tr_p, f"C2 trace mismatch on {family} {w.world_id}"
        assert r_h["retention_violations"] == 0 and r_p["retention_violations"] == 0
        assert r_h["soundness_conflicts"] == 0 and r_p["soundness_conflicts"] == 0

    # Zero-leakage perturbation test: corrupt world.probes & world.regime and replay Full_NormReg!
    w_orig = on_w[0]
    w_mut = copy.deepcopy(w_orig)
    w_mut.regime = "MUTATED_REGIME_XXX"
    for pr in w_mut.probes:
        if family == "sci4d":
            pr.y_true = pr.y_true * -99.0 + 777.0
        else:
            pr.io_cases = tuple((x, -999) for x, _ in pr.io_cases)

    ag1 = Step1HegelAgent(adapter, "Full_NormReg", explore_seed=9400)
    ag2 = Step1HegelAgent(adapter, "Full_NormReg", explore_seed=9400)
    ag1.ingest_offline_logs(logs)
    ag2.ingest_offline_logs(logs)
    _, tr1 = ag1.run_world(w_orig, budget_per_step=8)
    _, tr2 = ag2.run_world(w_mut, budget_per_step=8)
    assert tr1 == tr2, f"Probe/regime leak detected on {family}!"

    # Verify batch screen_candidates() == single-item screen_candidate() bit-for-bit across all eligible actions
    scr_a = adapter.build_screener()
    scr_b = adapter.build_screener()
    st_eq = adapter.new_state()
    for batch in w_orig.batches[:4]:
        elig = [a for a in adapter.all_actions if adapter.is_eligible(st_eq, batch, a)]
        bv = scr_a.screen_candidates(st_eq, batch, elig, digest_fn=lambda a: a.digest, contract_version=batch.contract_version)
        for act in elig:
            sv = scr_b.screen_candidate(st_eq, batch, act, candidate_digest=act.digest, contract_version=batch.contract_version)
            assert bv[act].status == sv.status and bv[act].proof_kind == sv.proof_kind, (family, batch.obs_id, act, bv[act], sv)
            # Counterfactual soundness audit: EVERY REFUTED candidate (even unexecuted) MUST fail actual gate!
            if bv[act].is_refuted:
                assert not adapter.evaluate_gate(st_eq, batch, act).gate_passed, (family, batch.obs_id, act, bv[act])
        for act in elig:
            res = adapter.evaluate_gate(st_eq, batch, act)
            if res.gate_passed and res.proposed_state is not None:
                st_eq = res.proposed_state
                break


def test_codex_reproduced_counterexamples_all_closed() -> None:
    """Regression suite covering EVERY P0 & P1 counterexample from the Tier-1 Codex pre-run audit."""
    from hegel_machine.cognition.certified_refutation_screen import CHECKER_SEMANTIC_VERSION, RefutationVerdict
    from hegel_machine.cognition.certified_task_families import (
        ProgAbstractDomainProvider,
        ProgModuleModel,
        ProgObligationConflictProvider,
        SciDomainModel,
        SciFittedLaw,
        SciInvariantProjectionProvider,
    )
    from hegel_machine.cognition.dir_a_continual_policy import Step1LoggedTransition

    # 1. P0 #1: Cancellation-prone rectangle with huge y + passing LocalRefit/p4_odd_add_x2 must NEVER be REFUTED!
    X_rect = np.array([
        [0.0, 0.0, 1e8, 0.0],
        [1.0, 1.0, 1e8, 0.0],
        [0.0, 1.0, 1e8, 0.0],
        [1.0, 0.0, 1e8, 0.0],
    ], dtype=np.float64)
    w_true = np.array([1.0, 1.0], dtype=np.float64)
    y_rect = SCI4D_BY_ID["p4_odd_add_x2"].eval_design(X_rect) @ w_true
    b_cancel = SciContractBatch(
        obs_id="cancel_rect", step_index=0, domain_id="d0", ancestor_group="G0",
        X_contract=X_rect, y_contract=y_rect, X_holdout=X_rect.copy(), y_holdout=y_rect.copy(),
        tol_rmse=0.01, split_threshold=1.1, is_scarce=False, is_high_field_shift=False,
        pairs_global=discover_exact_pairs(X_rect), pairs_hi=discover_exact_pairs(np.zeros((0, 4))),
        hi_indices=np.zeros((0,), dtype=np.int64), contract_version="v1",
    )
    act_p4 = CertifiedAction("LocalRefit", "p4_odd_add_x2")
    scr_sci = build_sci4d_screener()
    v_cancel = scr_sci.screen_candidate(SciTheoryState(), b_cancel, act_p4, candidate_digest=act_p4.digest, contract_version="v1")
    assert not v_cancel.is_refuted, f"Cancellation false refutation! {v_cancel}"

    # 2. P0 #2: Lossless threshold key (1.1 - 1e-13 vs 1.1 + 1e-13) + witness mutation isolation!
    X_thr = np.array([
        [1.1,  0.5, 0.1, 0.2],
        [-1.1, -0.5, -0.1, -0.2],
        [0.5,  0.2, 0.1, 0.2],
        [-0.5, -0.2, -0.1, -0.2],
    ], dtype=np.float64)
    # Even on |x0|=1.1 (y=[5, 5]) -> refutes odd template when 1.1 > thr (thr = 1.1 - 1e-13),
    # but when thr = 1.1 + 1e-13 there are NO high-field points so AufhebungSplit must be UNKNOWN!
    y_thr = np.array([5.0, 5.0, 0.5, -0.5], dtype=np.float64)
    st_thr = SciTheoryState()
    st_thr.domains["d0"] = SciDomainModel("d0", "G0", base_law=SciFittedLaw("p4_odd_x0", np.array([1.0, 0.0])))
    act_sp = CertifiedAction("AufhebungSplit", "p4_odd_x0")
    b_t1 = SciContractBatch(
        obs_id="t_shift", step_index=0, domain_id="d0", ancestor_group="G0",
        X_contract=X_thr, y_contract=y_thr, X_holdout=X_thr.copy(), y_holdout=y_thr.copy(),
        tol_rmse=0.05, split_threshold=1.1 - 1e-13, is_scarce=False, is_high_field_shift=True,
        pairs_global=discover_exact_pairs(X_thr), pairs_hi=discover_exact_pairs(X_thr[:2]),
        hi_indices=np.array([0, 1]), contract_version="v1",
    )
    b_t2 = copy.deepcopy(b_t1)
    b_t2.split_threshold = 1.1 + 1e-13
    v_t1 = scr_sci.screen_candidate(st_thr, b_t1, act_sp, candidate_digest=act_sp.digest, contract_version="v1")
    assert v_t1.is_refuted
    v_t1.witness["tampered"] = True  # mutate returned receipt
    v_t1_again = scr_sci.screen_candidate(st_thr, b_t1, act_sp, candidate_digest=act_sp.digest, contract_version="v1")
    assert v_t1_again.cache_hit and "tampered" not in v_t1_again.witness
    v_t2 = scr_sci.screen_candidate(st_thr, b_t2, act_sp, candidate_digest=act_sp.digest, contract_version="v1")
    assert (not v_t2.cache_hit) and (not v_t2.is_refuted), f"Stale cache hit across 1e-13 threshold shift! {v_t2}"

    # 3. P0 #3: Reject forged target='obligation' proof for ScopeGuardSplit / AufhebungSplit!
    p_prov = ProgAbstractDomainProvider()
    st_p = ProgTheoryState()
    st_p.domains["d0"] = ProgModuleModel("d0", "G0", base_tid="id__pure_id")
    st_p.obligations.append(ProgObligation("ob0", "d0", "G0", ((-1, -1), (2, 2)), ((0, 0),), frozenset(), True))
    b_p = ProgContractBatch(
        obs_id="b_hi", step_index=1, domain_id="d0", ancestor_group="G0",
        contract_io=((6, 6), (7, 7)), holdout_io=((8, 8),), allowed_effects=frozenset(),
        guard_threshold=6, is_scarce=False, is_high_field_shift=True, contract_version="v1",
    )
    act_guard = CertifiedAction("ScopeGuardSplit", "abs__pure_id")
    forged = RefutationVerdict(
        "REFUTED", "ob_sign_nonneg_violation",
        {"kind": "sign_nonneg_violation", "target": "obligation", "obs_id": "ob0"},
        ("b_hi", "ob0"), "d0:ScopeGuardSplit", CHECKER_SEMANTIC_VERSION,
    )
    assert not p_prov.verify_proof(st_p, b_p, act_guard, forged), "Checker accepted forged obligation proof on ScopeGuardSplit!"

    # 4. P0 #5: Per-module probe disjointness across ALL 6 regimes on prog!
    for reg in ALL_CERT_REGIMES:
        w = generate_prog_world(12345, regime=reg, is_offline_source=False)
        seen = {}
        for b in w.batches:
            s = seen.setdefault(b.domain_id, set())
            s.update(x for x, _ in b.contract_io)
            s.update(x for x, _ in b.holdout_io)
        for pr in w.probes:
            assert {x for x, _ in pr.io_cases}.isdisjoint(seen.get(pr.domain_id, set()))

    # 5. P1 #1: Duplicate inputs in ProgObligation.contract_io verified consistently by screen & verify_proof!
    pc = ProgObligationConflictProvider()
    st_dup = ProgTheoryState()
    st_dup.domains["d0"] = ProgModuleModel("d0", "G0", base_tid="id__pure_id")
    st_dup.obligations.append(ProgObligation("ob_dup", "d0", "G0", ((1, 99), (1, 1)), ((0, 0),), frozenset(), True))
    b_dup = ProgContractBatch(
        obs_id="b_dup", step_index=1, domain_id="d0", ancestor_group="G0",
        contract_io=((1, 1),), holdout_io=((2, 2),), allowed_effects=frozenset(),
        guard_threshold=6, is_scarce=False, is_high_field_shift=False, contract_version="v1",
    )
    act_lp = CertifiedAction("LocalPatch", "id__pure_id")
    v_dup = pc.screen(st_dup, b_dup, act_lp)
    assert v_dup.is_refuted and pc.verify_proof(st_dup, b_dup, act_lp, v_dup)

    # 6. P1 #3: verify_step1_archive_contract rejects NaN objectives, unknown fail_reason, float verify_calls, string pass, & bogus receipts!
    ad_p = FamilyAdapter("prog")
    ctx_d = {"dom_obs_count": 0, "grp_obs_count": 0}
    valid_prog_scope = "prog_conf:d0:LocalPatch|prog_abs:d0:LocalPatch"
    v_unk = RefutationVerdict("UNKNOWN", "none", {}, (), valid_prog_scope, CHECKER_SEMANTIC_VERSION)
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_unk, False, "unknown_reason", 99.0, 1)])
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_unk, False, "contract_fail", float("nan"), 1)])
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_unk, False, "contract_fail", 99.0, 2.5)])  # type: ignore[arg-type]
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_unk, "true", "ok", 0.1, 1)])  # type: ignore[arg-type]
    v_bogus = RefutationVerdict("REFUTED", "effect_violation", {}, (), valid_prog_scope, CHECKER_SEMANTIC_VERSION)
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_bogus, False, "contract_fail", 99.0, 1)])
    v_bogus_kind = RefutationVerdict("REFUTED", "bogus_kind", {"batch_digest": "x", "contract_version": "v1"}, (), valid_prog_scope, CHECKER_SEMANTIC_VERSION)
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_bogus_kind, False, "contract_fail", 99.0, 1)])
    v_bogus_scope = RefutationVerdict("REFUTED", "effect_violation", {"batch_digest": "x", "contract_version": "v1"}, (), "bad:scope", CHECKER_SEMANTIC_VERSION)
    with pytest.raises(AssertionError):
        verify_step1_archive_contract(ad_p, [Step1LoggedTransition(ctx_d, act_lp, v_bogus_scope, False, "contract_fail", 99.0, 1)])

    # 7. Codex v2/v3 P0 #1: CrossDomainUnify with huge donor weights (both projection & triangle!) & mixed float32/float64 triangle -> UNKNOWN!
    st_don = SciTheoryState()
    st_don.domains["sib"] = SciDomainModel("sib", "G0", base_law=SciFittedLaw("p4_odd_add_x1", np.array([1e12, 1e12, 1e12], dtype=np.float64)))
    X_sm = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    y_sm = np.array([0.0, 5.0, 0.0, 0.0], dtype=np.float64)
    st_don.obligations.append(SciObligation("ob_don", "d0", "G0", X_sm.copy(), np.zeros(4, dtype=np.float64), X_sm.copy(), np.zeros(4, dtype=np.float64), 0.01, discover_exact_pairs(X_sm), True))
    b_don = SciContractBatch(
        obs_id="b_don", step_index=0, domain_id="d0", ancestor_group="G0",
        X_contract=X_sm, y_contract=y_sm, X_holdout=X_sm.copy(), y_holdout=y_sm.copy(),
        tol_rmse=0.05, split_threshold=1.1, is_scarce=False, is_high_field_shift=False,
        pairs_global=discover_exact_pairs(X_sm), pairs_hi=discover_exact_pairs(np.zeros((0, 4))),
        hi_indices=np.zeros((0,), dtype=np.int64), contract_version="v1",
    )
    act_cdu = CertifiedAction("CrossDomainUnify", "p4_odd_add_x1")
    assert not scr_sci.screen_candidate(st_don, b_don, act_cdu, candidate_digest=act_cdu.digest, contract_version="v1").is_refuted

    st_f32 = SciTheoryState()
    X_f32 = X_sm.astype(np.float32)
    y_f32 = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    st_f32.obligations.append(SciObligation("ob32", "d0", "G0", X_f32, y_f32, X_f32, y_f32, 0.01, discover_exact_pairs(X_f32), True))
    act_lr = CertifiedAction("LocalRefit", "p4_odd_add_x1")
    v_f32 = scr_sci.screen_candidate(st_f32, b_don, act_lr, candidate_digest=act_lr.digest, contract_version="v1")
    assert v_f32.proof_kind != "triangle_shared_obligation_conflict"

    # 8. Codex v2 P0 #2 & #3: longdouble threshold -> UNKNOWN; forged composite scope, changed cver, fractional/string indices -> False!
    b_ld = copy.deepcopy(b_t1)
    b_ld.split_threshold = np.longdouble("1.1")  # type: ignore[assignment]
    v_ld = scr_sci.screen_candidate(st_thr, b_ld, act_sp, candidate_digest=act_sp.digest, contract_version="v1")
    assert not v_ld.is_refuted

    sci_prov = SciInvariantProjectionProvider()
    valid_v = sci_prov.screen(st_thr, b_t1, act_sp)
    assert valid_v.is_refuted and sci_prov.verify_proof(st_thr, b_t1, act_sp, valid_v)
    # Arbitrary composite scope rejected
    v_bad_scope = copy.deepcopy(valid_v)
    object.__setattr__(v_bad_scope, "scope_key", f"evil:x|sci_proj:{b_t1.domain_id}:{act_sp.operator}")
    assert not sci_prov.verify_proof(st_thr, b_t1, act_sp, v_bad_scope)
    # Changed contract_version rejected
    b_cver = copy.deepcopy(b_t1)
    b_cver.contract_version = "v2_changed"
    assert not sci_prov.verify_proof(st_thr, b_cver, act_sp, valid_v)
    # Fractional index rejected & malformed string index returns False without raising!
    v_frac = copy.deepcopy(valid_v)
    v_frac.witness["indices"] = ((0.9, 1.1),)
    assert not sci_prov.verify_proof(st_thr, b_t1, act_sp, v_frac)
    v_str = copy.deepcopy(valid_v)
    v_str.witness["indices"] = (("bad", "idx"),)
    assert not sci_prov.verify_proof(st_thr, b_t1, act_sp, v_str)

    # 9. Codex v2 P1 #4: contract_version_invalidations == 0 without threshold shift, > 0 with shift!
    scr_cver = build_prog_screener()
    st_cv = ProgTheoryState()
    b_c1 = ProgContractBatch("o1", 0, "d0", "G0", ((-2, -2), (2, 2)), ((0, 0),), frozenset(), 9, False, False, "prog_gthr9")
    b_c2 = ProgContractBatch("o2", 0, "d0", "G0", ((-3, -3), (3, 3)), ((1, 1),), frozenset(), 9, False, False, "prog_gthr9")
    b_c3 = ProgContractBatch("o3", 0, "d0", "G0", ((-3, -3), (3, 3)), ((1, 1),), frozenset(), 11, False, False, "prog_gthr11")
    scr_cver.screen_candidate(st_cv, b_c1, act_lp, candidate_digest=act_lp.digest, contract_version=b_c1.contract_version)
    scr_cver.screen_candidate(st_cv, b_c2, act_lp, candidate_digest=act_lp.digest, contract_version=b_c2.contract_version)
    assert scr_cver.costs.contract_version_invalidations == 0
    scr_cver.screen_candidate(st_cv, b_c3, act_lp, candidate_digest=act_lp.digest, contract_version=b_c3.contract_version)
    assert scr_cver.costs.contract_version_invalidations == 1
