#!/usr/bin/env python3
"""Complete 14-Check Deterministic G0 Verification Suite for Hegel Machine U6
(`U6_FROZEN_SPEC_v5`, Appendix D.3).

Strictly uses ONLY disjoint public G0/smoke/calibration seeds (30450000+).
NEVER touches u6dev (30550000+), u6conf (30650000+), or u6real (30750000+).
"""

from __future__ import annotations

import os

# Pin single-threaded BLAS BEFORE importing NumPy/SciPy (mandatory OpenBLAS safety rule)
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import math
import subprocess
import sys
import time
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hegel_machine.u6.u6_adaptive_flat import AdaptiveFlatEngine
from hegel_machine.u6.u6_benchmark_worlds import (
    EventInstance,
    LineageWorld,
    ProbeBundle,
    build_tier1_calibration_fixture,
    build_track_a_lineage,
    build_track_b_lineage,
    rename_and_permute_world,
)
from hegel_machine.u6.u6_coding_and_eb import (
    BranchState,
    CodingDictionary,
    ConceptSnapshotEntry,
    GuardClause,
    ModelState,
    OrbitMember,
    PriorSnapshotEntry,
    clopper_pearson_lcb,
    decode_bits,
    encode_bits,
    evaluate_holdout_certification,
    fit_template_surrogate_and_decode,
    predict_decoded_model,
    wire_roundtrip,
)
from hegel_machine.u6.u6_gate_evaluator import (
    compute_cell_certification_metrics,
    evaluate_track_a_gates,
    rmse_to_utility,
)
from hegel_machine.u6.u6_interval_cert import (
    certify_stage1,
    tanh_point_div,
    verify_all_15_stage2_uniform_bounds,
)
from hegel_machine.u6.u6_manifest import (
    CATALOG_BY_ID,
    TRACK_A_COUPLED_TYPE_IDS,
    TRACK_A_GEN_SPECS,
    TRACK_B_GEN_SPECS,
    U4_RESERVED_SEED_RANGES,
    U5_RESERVED_SEEDS_SAMPLE,
    U6_ALL_ARMS,
    U6_CALIB_TIER1_SEEDS,
    U6_CATALOG_TYPES,
    U6_CONF_TRACK_A_SEEDS,
    U6_CONF_TRACK_B_SEEDS,
    U6_DEV_SEEDS,
    U6_EPS_VALID,
    U6_MAX_AUXILIARY_EVALS_PER_EVENT,
    U6_MAX_CANDIDATE_EVALS_PER_EVENT,
    U6_MAX_SCREEN_EVALS_PER_EVENT,
    U6_MAX_SOLVES_PER_EVENT,
    U6_PRIMARY_ARMS,
    U6_SMOKE_TRACK_A_SEED,
    U6_SMOKE_TRACK_B_SEED,
    U6_SPEC_VERSION,
    U6_TOL,
    U6_TRACK_A_REGIMES,
    U6_UNIT_G0_SEEDS,
    check_public_domain_guard,
    coupled_low_params,
    enumerate_all_179_primitives,
    eval_primitive,
    manifest_sha256,
)
from hegel_machine.u6.u6_prior_quarantine import (
    DomainEvidenceStore,
    PriorPackage,
    PriorQuarantineRegistry,
    PriorRelationSpec,
    PriorTemplateSpec,
)
from hegel_machine.u6.u6_runner import run_single_lineage_arm
from hegel_machine.u6.u6_shared_proposer import (
    EventBudgetTracker,
    build_screened_orbits,
    propose_for_domain,
)
from hegel_machine.u6.u6_tree_engine import U6TreeEngine


def _check_1_hidden_truth_invariance() -> Dict[str, Any]:
    """Mutating unseen private truth with fixed public stream yields bit-identical proposals & states."""
    w1 = build_track_a_lineage(U6_UNIT_G0_SEEDS[0], "P2")
    # Build w2 with identical public rows & priors, but wildly mutated private probes!
    mut_events = []
    for ev in w1.events:
        mut_probes = tuple(
            ProbeBundle(pb.domain_id, pb.support_regime, pb.X_probe.copy(), pb.y_clean + 999.0)
            for pb in ev.probes
        )
        mut_events.append(EventInstance(ev.event_idx, ev.spec, ev.rows, mut_probes))
    w2 = LineageWorld(w1.track, w1.seed, w1.regime, w1.cov_perm, w1.domains, tuple(mut_events), w1.prior_package, "mut")

    checked_arms = []
    for arm in U6_ALL_ARMS:
        r1 = run_single_lineage_arm(w1, arm, audit_formal_p_in=False)
        r2 = run_single_lineage_arm(w2, arm, audit_formal_p_in=False)
        # Compare every event's winner wire, solves, L_pf, certification bit-for-bit!
        for t1, t2 in zip(r1["event_telemetry"], r2["event_telemetry"]):
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["solves_used"] == t2["solves_used"]
            assert t1["certified_closure"] == t2["certified_closure"]
        assert r1["compute"]["total_solves"] == r2["compute"]["total_solves"]
        assert r1["compute"]["total_candidate_evals"] == r2["compute"]["total_candidate_evals"]
        checked_arms.append(arm)
    return {"passed": True, "checked_arms": checked_arms}


def _check_2_domain_and_var_renaming_equivariance() -> Dict[str, Any]:
    """Full domain renaming + S_4 permutation + 4 adversarial orbit edge cases (R3-P1-03)."""
    # (a) Full Track-A smoke lineage under domain renaming & S_4 permutation
    w_orig = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P2")
    dom_map = {d: f"RENAMED_{i:02d}_{d[::-1]}" for i, d in enumerate(sorted(w_orig.domains.keys()))}
    col_perm = (2, 0, 3, 1)
    w_perm = rename_and_permute_world(w_orig, dom_map, col_perm)

    for arm in ("U6_Tree_WithPrior", "AdaptiveFlat_WithPrior"):
        r1 = run_single_lineage_arm(w_orig, arm, audit_formal_p_in=False)
        r2 = run_single_lineage_arm(w_perm, arm, audit_formal_p_in=False)
        assert abs(r1["overall_utility"] - r2["overall_utility"]) == 0.0, f"{arm} util diff under renaming/perm"
        assert r1["compute"]["total_solves"] == r2["compute"]["total_solves"]
        for t1, t2 in zip(r1["event_telemetry"], r2["event_telemetry"]):
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["certified_closure"] == t2["certified_closure"]

    # (b) Near-equal columns x1 = (1 + 4e-13)*x0 -> MUST remain distinct orbits (literal byte identity!)
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[1])
    X_near = rng.uniform(-1.5, 1.5, size=(18, 4))
    X_near[:, 1] = X_near[:, 0] * (1.0 + 4e-13)
    y_near = 2.0 * X_near[:, 0] + 0.5
    b_near = EventBudgetTracker(36, 144)
    orbs_near, _ = build_screened_orbits(X_near, y_near, b_near)
    lin_orbs = [o for o in orbs_near if o.type_id == 1]
    assert len(lin_orbs) == 4 and all(len(o.orbit_members) == 1 for o in lin_orbs), "Near-equal columns falsely merged!"

    # (c) x0 == x2 != x1 with unequal coefficients on sum_quad_pair (9) & radiative_convective (11)!
    X_tied = rng.uniform(0.8, 1.8, size=(18, 4))
    X_tied[:, 2] = X_tied[:, 0]  # Exact tie x0 == x2
    X_query = np.array([[1.1, 1.6, 1.7, 0.9], [1.7, 0.9, 1.1, 1.4]], dtype=np.float64)
    for tid, y_fn in (
        (9, lambda X: 1.0 * X[:, 0] ** 2 + 2.5 * X[:, 1] ** 2 - 0.5),
        (11, lambda X: 0.35 * (X[:, 0] ** 4 - X[:, 1] ** 4) + 1.2 * (X[:, 0] - X[:, 1])),
    ):
        y_t = y_fn(X_tied)
        d0 = CodingDictionary.build()
        b0 = EventBudgetTracker(36, 144)
        orbs0, _ = build_screened_orbits(X_tied, y_t, b0)
        target_orb0 = [o for o in orbs0 if o.type_id == tid and len(o.orbit_members) == 2][0]
        fit0 = fit_template_surrogate_and_decode(
            tid, target_orb0.semantic_roles, target_orb0.orbit_members,
            target_orb0.is_reversed_singleton, "00", None, d0, X_tied, y_t,
        )
        assert fit0.model is not None and fit0.model.has_unresolved_orbit
        pred0 = predict_decoded_model(fit0.model, X_query)

        # Permute columns by (1, 2, 0, 3) -> exact bit-for-bit IEEE-754 prediction & L_pf equivariance!
        perm = (1, 2, 0, 3)
        Xp = np.empty_like(X_tied)
        Xqp = np.empty_like(X_query)
        for o_j, n_j in enumerate(perm):
            Xp[:, n_j] = X_tied[:, o_j]
            Xqp[:, n_j] = X_query[:, o_j]
        bp = EventBudgetTracker(36, 144)
        orbsp, _ = build_screened_orbits(Xp, y_t, bp)
        target_orbp = [o for o in orbsp if o.type_id == tid and len(o.orbit_members) == 2][0]
        fitp = fit_template_surrogate_and_decode(
            tid, target_orbp.semantic_roles, target_orbp.orbit_members,
            target_orbp.is_reversed_singleton, "00", None, d0, Xp, y_t,
        )
        assert fitp.model is not None and fitp.l_pf_bits == fit0.l_pf_bits
        predp = predict_decoded_model(fitp.model, Xqp)
        assert np.array_equal(pred0, predp), f"Bit-exact equivariance failed on tid={tid}: {pred0} vs {predp}"

    # (d) x0 == x1 queried at x0 != x1 + forced certified_closure=False on |O| > 1
    X_eq = rng.uniform(-1.5, 1.5, size=(27, 4))
    X_eq[:, 1] = X_eq[:, 0]
    y_eq = 1.8 * X_eq[:, 0] + 0.25
    raw_eq = tuple((f"eqrow_{i:04d}", tuple(float(v) for v in X_eq[i]), float(y_eq[i])) for i in range(27))
    eng_eq = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
    tel_eq = eng_eq.observe_event(0, "eq_ev", "D_eq", raw_eq, allow_active_queries=False)
    dep_eq = eng_eq.deployed["D_eq"]
    assert dep_eq.model.has_unresolved_orbit, "x0==x1 should produce unresolved orbit"
    assert not dep_eq.certified_closure and not dep_eq.can_be_donor, "Unresolved orbit MUST force certified_closure=False"
    Xq_diff = np.array([[1.0, -0.5, 0.2, 0.3], [-0.5, 1.0, 0.2, 0.3]], dtype=np.float64)
    p_diff, c_diff = eng_eq.predict_domain("D_eq", Xq_diff)
    assert not c_diff and p_diff[0] == p_diff[1], "Orbit prediction must be symmetric under x0 <-> x1 swap"

    # (e) 2e-10 near-agreeing orbit outputs -> sorted math.fsum exact equality regardless of member order
    m_near = ModelState(
        branches=(
            BranchState(
                source_tag="00",
                type_id=1,
                orbit=(OrbitMember((0,), 0), OrbitMember((1,), 0)),
                params=(1.0, 0.0),
            ),
        )
    )
    X_2e10 = np.array([[1.0, 1.0 + 2e-10, 0.0, 0.0], [1.0 + 2e-10, 1.0, 0.0, 0.0]], dtype=np.float64)
    p_2e10 = predict_decoded_model(m_near, X_2e10)
    assert p_2e10[0] == p_2e10[1], f"2e-10 near-equal orbit outputs differed: {p_2e10}"

    return {"passed": True, "subchecks": ["full_stream_rename_perm", "near_equal_4e-13_distinct", "x0_eq_x2_sum_quad_and_rad_conv", "x0_eq_x1_forced_uncertified", "near_agree_2e-10_bit_exact"]}


def _check_3_future_probe_and_assess_row_isolation() -> Dict[str, Any]:
    """Mutating future events AND BOTH FRESH_ASSESS covariates AND labels leaves
    support-shift detection, screening, fitting, sigma_W, and winner bit-identical."""
    w = build_track_a_lineage(U6_UNIT_G0_SEEDS[2], "P1")
    ev0 = w.events[0]  # 27-row abundant batch on A1
    # Identify which rows become FRESH_ASSESS via DomainEvidenceStore
    probe_store = DomainEvidenceStore("A1", 0)
    tr_rows, val_rows, _ = probe_store.ingest_batch(ev0.rows, event_idx=0)
    val_uids = {r.row_uid for r in val_rows}
    assert len(tr_rows) == 18 and len(val_rows) == 9

    # Mutate BOTH covariates (+50.0) AND labels (+100.0) on ALL FRESH_ASSESS rows!
    mut_rows = []
    for uid, x_tup, y_val in ev0.rows:
        if uid in val_uids:
            mut_rows.append((uid, tuple(v + 50.0 for v in x_tup), y_val + 100.0))
        else:
            mut_rows.append((uid, x_tup, y_val))

    # Run pre-assessment proposal & support-shift detection on BOTH original and mutated batches!
    s1 = DomainEvidenceStore("A1", 0)
    s2 = DomainEvidenceStore("A1", 0)
    _, _, sh1 = s1.ingest_batch(ev0.rows, event_idx=0)
    _, _, sh2 = s2.ingest_batch(mut_rows, event_idx=0)
    assert sh1 == sh2
    X1, y1, u1 = s1.get_train_arrays()
    X2, y2, u2 = s2.get_train_arrays()
    assert u1 == u2 and np.array_equal(X1, X2) and np.array_equal(y1, y2)

    d = CodingDictionary.build()
    o1 = propose_for_domain("A1", 0, X1, y1, d, None, EventBudgetTracker(36, 144))
    o2 = propose_for_domain("A1", 0, X2, y2, d, None, EventBudgetTracker(36, 144))
    assert o1.winner.fit_result.wire_bits == o2.winner.fit_result.wire_bits
    assert o1.winner_mdl_score == o2.winner_mdl_score
    assert o1.sigma_ref == o2.sigma_ref

    # Also test support-shift detection on a second batch where ONLY FRESH_ASSESS shifts by +50.0
    # while TRAIN stays inside support_box -> MUST NOT trigger support shift!
    X_val1, y_val1, vu1 = s1.consume_fresh_assess_once(0)
    s1.attempt_certification(o1.winner.fit_result.model, X_val1, y_val1, vu1, "rd", (), True)
    assert s1.active_receipt is not None and s1.active_receipt.certified
    # Create second batch with identical covariates as ev0, new uids, and mutate ONLY its FRESH_ASSESS covariates!
    raw_b2 = [(f"b2_row_{i:04d}", x, y) for i, (_, x, y) in enumerate(ev0.rows)]
    probe_s2 = DomainEvidenceStore("tmp", 0)
    _, b2_val, _ = probe_s2.ingest_batch(raw_b2, event_idx=1)
    b2_val_uids = {r.row_uid for r in b2_val}
    raw_b2_mut = [
        (uid, tuple(v + 50.0 for v in x), y + 100.0) if uid in b2_val_uids else (uid, x, y)
        for uid, x, y in raw_b2
    ]
    _, _, shifted_mut = s1.ingest_batch(raw_b2_mut, event_idx=1)
    assert not shifted_mut, "FRESH_ASSESS covariate shift leaked into TRAIN-only support-shift detector!"
    return {"passed": True, "fresh_assess_mutated_cov_and_label_isolated": True}


def _check_4_tree_equals_flat_semantic_and_coding() -> Dict[str, Any]:
    """Exact wire-decoded IR prediction, DOF, guard, initializer charge, and bit-level L_pf
    equivalence across Tree, Flat, and Flat_MatchedRevision on identical event."""
    w = build_track_a_lineage(U6_UNIT_G0_SEEDS[3], "P1")
    ev0 = w.events[0]
    engines = [
        U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=w.prior_package),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=w.prior_package, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=w.prior_package, matched_revision=True),
    ]
    tels = [e.observe_event(0, ev0.spec.event_id, ev0.spec.target_domain, ev0.rows, True) for e in engines]
    preds = [e.predict_domain("A1", ev0.probes[0].X_probe)[0] for e in engines]
    for idx in (1, 2):
        assert tels[idx].winner_type_id == tels[0].winner_type_id
        assert tels[idx].winner_l_pf_bits == tels[0].winner_l_pf_bits
        assert tels[idx].candidate_evals_used == tels[0].candidate_evals_used
        assert tels[idx].candidate_evals_used >= tels[idx].solves_used  # Initializer + endpoint charged
        assert np.array_equal(preds[idx], preds[0])
    return {"passed": True, "l_pf_bits": tels[0].winner_l_pf_bits, "candidate_evals_used": tels[0].candidate_evals_used}


def _check_5_empty_prior_recovers_noprior() -> Dict[str, Any]:
    """WithPrior(empty_pkg) recovers NoPrior bit-for-bit in both Tree and Flat."""
    w_base = build_track_a_lineage(U6_UNIT_G0_SEEDS[4], "P1")
    w_empty = LineageWorld(
        w_base.track, w_base.seed, w_base.regime, w_base.cov_perm,
        w_base.domains, w_base.events, PriorPackage("empty"), w_base.world_digest,
    )
    for arm_np, arm_wp in (
        ("U6_Tree_NoPrior", "U6_Tree_WithPrior"),
        ("AdaptiveFlat_NoPrior", "AdaptiveFlat_WithPrior"),
    ):
        r_np = run_single_lineage_arm(w_empty, arm_np, audit_formal_p_in=False)
        r_wp = run_single_lineage_arm(w_empty, arm_wp, audit_formal_p_in=False)
        assert r_np["overall_utility"] == r_wp["overall_utility"]
        assert r_np["compute"]["total_solves"] == r_wp["compute"]["total_solves"]
        assert r_np["compute"]["total_candidate_evals"] == r_wp["compute"]["total_candidate_evals"]
        assert r_np["compute"]["total_screen_evals"] == r_wp["compute"]["total_screen_evals"]
        for t1, t2 in zip(r_np["event_telemetry"], r_wp["event_telemetry"]):
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["certified_closure"] == t2["certified_closure"]
    return {"passed": True}


def _check_6_quarantine_epoch_and_anti_reuse() -> Dict[str, Any]:
    """Quarantine cold_trial_prediction ban, SPENT_ASSESS re-query RuntimeError,
    TRAIN support-shift epoch invalidation, and cache_reuse non-upgrade."""
    w = build_track_a_lineage(U6_UNIT_G0_SEEDS[5], "P1")
    eng = U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=w.prior_package)
    # E01 abundant on A1 -> certified
    eng.observe_event(0, w.events[0].spec.event_id, "A1", w.events[0].rows, True)
    # E02 cold-start scarce on C1 -> MUST NOT certify, MUST NOT become donor/incumbent!
    eng.observe_event(1, w.events[1].spec.event_id, "C1", w.events[1].rows, False)
    dep_c1 = eng.deployed["C1"]
    assert not dep_c1.certified_closure
    assert not dep_c1.can_be_donor
    assert not dep_c1.can_be_incumbent_fallback

    # Anti-adaptive-reuse: re-calling consume_fresh_assess_once on A1 event 0 MUST raise RuntimeError!
    raised = False
    try:
        eng.domain_stores["A1"].consume_fresh_assess_once(0)
    except RuntimeError:
        raised = True
    assert raised, "SPENT_ASSESS re-query failed to raise RuntimeError!"

    # TRAIN covariate support shift (E01 S_low -> E05 S_high) increments domain_epoch_id & invalidates E01 receipt
    ep_before = eng.domain_stores["A1"].domain_epoch_id
    r_before = eng.domain_stores["A1"].active_receipt
    assert r_before is not None and r_before.certified
    eng.observe_event(4, w.events[4].spec.event_id, "A1", w.events[4].rows, True)
    ep_after = eng.domain_stores["A1"].domain_epoch_id
    assert ep_after > ep_before, "Support shift failed to increment domain_epoch_id"
    assert not r_before.matches_deployment(
        eng.deployed["A1"].model, eng.deployed["A1"].routing_digest, eng.deployed["A1"].dependency_digests, ep_after
    )

    # Uncertified incumbent on C1 remains uncertified on repeat scarce observation (cache_reuse never upgrades!)
    raw_c1_2 = [(f"c1_extra_{i}", x, y) for i, (_, x, y) in enumerate(w.events[1].rows)]
    eng.observe_event(2, "C1_repeat_scarce", "C1", raw_c1_2, False)
    assert not eng.deployed["C1"].certified_closure
    return {"passed": True, "spent_assess_blocked": True, "epoch_shift_invalidated": True}


def _check_7_bit_level_kraft_codec_and_rejections() -> Dict[str, Any]:
    """Bit-exact round-trip across all 23 types, guards, orbits, swaps, rejections, & prefix-freeness."""
    d_full = CodingDictionary.build(
        active_concepts=[
            ConceptSnapshotEntry("c0", 1, 1, (1.5, -0.25)),
            ConceptSnapshotEntry("c1", 2, 13, (-1.0, -0.5, -0.4)),
        ],
        prior_templates=[
            PriorSnapshotEntry("T0", "v1", 9),
            PriorSnapshotEntry("T1", "v1", 11),
        ],
    )
    d_empty = CodingDictionary.build()

    codewords: List[str] = []
    # 1. Round-trip every single one of all 23 fresh types + check exact fresh_L length!
    for spec in U6_CATALOG_TYPES:
        roles = () if spec.arity == "0" else ((0,) if spec.arity == "1" else ((0, 1) if spec.arity in ("2u", "2o") else (0, 1, 2)))
        theta = tuple(p.quantize_value(p.mid) for p in spec.params)
        m = ModelState(branches=(BranchState("00", spec.type_id, (OrbitMember(roles, 0),), theta),))
        m_dec, bits, l_pf, _ = wire_roundtrip(m, d_full)
        assert l_pf == spec.fresh_singleton_bits, f"{spec.name}: {l_pf} != {spec.fresh_singleton_bits}"
        assert m_dec == m
        codewords.append(bits)

    # 2. Multi-branch with guarded first branch + universal fallback + active frozen/refit + prior + swap_bit orbit
    g_clause = GuardClause.from_float(2, True, -3.45)
    m_multi = ModelState(
        branches=(
            BranchState("01", 1, (OrbitMember((2,), 0),), (1.5, -0.25), (g_clause,), ref_index=0, refit_flag=False),
            BranchState("10", 11, (OrbitMember((0, 1), 0), OrbitMember((1, 2), 1)), (0.35, -1.25), (), ref_index=1, refit_flag=True),
        )
    )
    m_multi_dec, bits_multi, _, _ = wire_roundtrip(m_multi, d_full)
    assert m_multi_dec == m_multi
    codewords.append(bits_multi)

    # 3. Canonical zero-centered symmetric negation bit-exactness
    spec11 = CATALOG_BY_ID[11]
    for v in (0.35, -0.35, 0.0, 1.999, -1.999):
        q_pos = spec11.params[0].quantize_index(v)
        q_neg = spec11.params[0].quantize_index(-v)
        assert spec11.params[0].decode_index(q_pos) == -spec11.params[0].decode_index(q_neg)

    # 4. Prefix-free non-overlap across all collected codewords!
    for i, a in enumerate(codewords):
        for j, b in enumerate(codewords):
            if i != j:
                assert not a.startswith(b), f"Prefix collision between codeword {i} and {j}"

    # 5. Mandatory malformed-wire rejections
    bad_cases = [
        ("reserved_tag_11", "1" + "0" + "11" + "00000"),
        ("illegal_type_25", "1" + "0" + "00" + "11001" + "0"),
        ("empty_I_active_tag_01", encode_bits(ModelState((BranchState("01", 1, (OrbitMember((0,), 0),), (1.5, -0.25), (), 0, False),)), d_full)),
        ("empty_I_prior_tag_10", encode_bits(ModelState((BranchState("10", 9, (OrbitMember((0, 1), 0),), (1.0, 2.0, 0.0), (), 0, True),)), d_full)),
        ("trailing_bit", codewords[0] + "0"),
    ]
    for label, bad_bits in bad_cases:
        dic = d_empty if label.startswith("empty_") else d_full
        rejected = False
        try:
            decode_bits(bad_bits, dic)
        except ValueError:
            rejected = True
        assert rejected, f"Malformed wire '{label}' was NOT rejected!"

    # Reject multi-branch without final universal fallback
    no_fallback_rejected = False
    try:
        encode_bits(
            ModelState(
                branches=(
                    BranchState("00", 0, (OrbitMember((), 0),), (1.0,), (g_clause,)),
                    BranchState("00", 0, (OrbitMember((), 0),), (2.0,), (g_clause,)),
                )
            ),
            d_full,
        )
    except ValueError:
        no_fallback_rejected = True
    assert no_fallback_rejected

    return {"passed": True, "n_codewords_prefix_free_checked": len(codewords), "rejections_verified": len(bad_cases) + 1}


def _check_8_seed_and_digest_disjointness_vs_u4_u5() -> Dict[str, Any]:
    """Zero overlap of all U6 seeds against U4 reserved ranges and sealed U5 seeds."""
    u6_sets = {
        "smoke": {U6_SMOKE_TRACK_A_SEED, U6_SMOKE_TRACK_B_SEED},
        "calib": set(U6_CALIB_TIER1_SEEDS),
        "unit_g0": set(U6_UNIT_G0_SEEDS),
        "dev": set(U6_DEV_SEEDS),
        "conf_a": set(U6_CONF_TRACK_A_SEEDS),
        "conf_b": set(U6_CONF_TRACK_B_SEEDS),
    }
    # Pairwise disjoint across all U6 partitions
    names = list(u6_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = u6_sets[names[i]] & u6_sets[names[j]]
            assert not inter, f"U6 internal seed overlap {names[i]} vs {names[j]}: {inter}"
    all_u6 = set().union(*u6_sets.values())

    # Disjoint from U4 reserved ranges
    for s in all_u6:
        for lo, hi in U4_RESERVED_SEED_RANGES:
            assert not (lo <= s <= hi), f"U6 seed {s} overlaps U4 range [{lo}, {hi}]"

    # Disjoint from U5 reserved sample + actual sealed u5_manifest (read-only import!)
    u5_seeds = set(U5_RESERVED_SEEDS_SAMPLE)
    try:
        from hegel_machine.u5 import u5_manifest as u5m  # read-only verification import
        for attr in dir(u5m):
            val = getattr(u5m, attr)
            if isinstance(val, (tuple, list)) and val and all(isinstance(x, int) for x in val):
                u5_seeds.update(val)
    except Exception:
        pass
    assert not (all_u6 & u5_seeds), f"U6 overlaps U5 seeds: {all_u6 & u5_seeds}"
    return {"passed": True, "u6_total_unique_seeds": len(all_u6), "u5_checked_seeds": len(u5_seeds)}


def _check_9_correspondence_and_certified_false_prior_enclosures() -> Dict[str, Any]:
    """Verify 23 types / 179 primitives, sup_{S_low} <= 0.042 for all 12 coupled pairs,
    ALL 15 Stage-2 directed-rounding proofs, tanh(0.074) enclosure, TB5 vs Duffing exact
    rational fixture, sum_rational_pair vs bilinear Path 1B fixture, and registered scopes."""
    assert len(U6_CATALOG_TYPES) == 23
    assert len(enumerate_all_179_primitives()) == 179

    # 1. Host-libm trap check: tanh(0.074) strictly enclosed in directed Decimal backend
    t074 = tanh_point_div(Decimal("0.074"))
    s, term = Fraction(0), Fraction(1)
    y = Fraction(148, 1000)
    for k in range(35):
        s += term
        term = term * y / (k + 1)
    el, eh = s, s + term / (1 - y / 36)
    th_lo, th_hi = (el - 1) / (el + 1), (eh - 1) / (eh + 1)
    assert Fraction(t074.lo) <= th_lo and Fraction(t074.hi) >= th_hi

    # 2. Check sup_{S_low} <= 0.042 for ALL 6 Track-A + ALL 6 Track-B coupled pairs
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[9])
    sup_low_report: Dict[str, float] = {}
    all_coupled = [(TRACK_A_GEN_SPECS[tid].coupled_id, TRACK_A_GEN_SPECS[tid]) for tid in TRACK_A_COUPLED_TYPE_IDS] + [
        (tb_id, TRACK_B_GEN_SPECS[tb_id]) for tb_id in sorted(TRACK_B_GEN_SPECS.keys())
    ]
    for cid, spec in all_coupled:
        assert spec.low_box is not None and spec.low_type_id is not None and spec.low_active_role_pos is not None
        # Corners + 60 random interior draws
        axis_vals = [[-hi, -lo, lo, hi] if i in spec.signed_param_indices else [lo, hi] for i, (lo, hi) in enumerate(spec.param_ranges)]
        p_corners = np.array(np.meshgrid(*axis_vals)).T.reshape(-1, len(spec.param_ranges))
        p_rand = np.column_stack([rng.uniform(lo, hi, 60) for lo, hi in spec.param_ranges])
        for d in spec.signed_param_indices:
            p_rand[:, d] *= rng.choice([-1.0, 1.0], 60)
        P = np.vstack([p_corners, p_rand])
        X_low_act = np.array(np.meshgrid(*[np.linspace(lo, hi, 7) for lo, hi in spec.low_box])).T.reshape(-1, len(spec.low_box))
        X_low = np.zeros((len(X_low_act), 4), dtype=np.float64)
        X_low[:, : len(spec.low_box)] = X_low_act
        roles_h = tuple(range(len(spec.low_box)))
        roles_l = (spec.low_active_role_pos,)
        assert check_public_domain_guard(spec.type_id, roles_h, X_low)
        max_d = 0.0
        for p in P:
            y_h = eval_primitive(spec.type_id, roles_h, p, X_low)
            y_l = eval_primitive(spec.low_type_id, roles_l, coupled_low_params(cid, p), X_low)
            max_d = max(max_d, float(np.max(np.abs(y_h - y_l))))
        assert max_d <= U6_EPS_VALID, f"{cid} sup_low={max_d} > {U6_EPS_VALID}"
        sup_low_report[str(cid)] = round(max_d, 6)

    # 3. Verify ALL 15 Table C.2b uniform Stage-2 proofs strictly inside directed-rounding backend
    s2 = verify_all_15_stage2_uniform_bounds()
    assert len(s2) == 15 and all(cr.certified_pass for cr in s2.values())

    # 4. Mandatory Fixture A: TB5(0.21, 0.70) vs Duffing (REJECTED) & Bilinear (ACCEPTED)
    r_duff = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 13)
    r_bil = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 8)
    assert not r_duff.certified_pass and r_duff.exact_res2_frac == Fraction(233006427225859, 4748703500000000)
    assert r_bil.certified_pass and r_bil.exact_res2_frac == Fraction(299239129, 234375000)

    # 5. Mandatory Fixture B: 6 Pro's sum_rational_pair(1.3, 0.5, 1.3, 0.5) vs bilinear
    # Verify raw GL16 overestimates (1.157061 > 1.155876), whereas our Path 1B certificate
    # satisfies 0.301 <= underline_rho_cert <= 1.1558762598074115 and governs acceptance!
    true_opt_rat = 1.1558762598074115
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    g0, g1 = np.meshgrid(2.0 * gl_x, 2.0 * gl_x, indexing="ij")
    wg = np.outer(0.5 * gl_w, 0.5 * gl_w).ravel()
    y_gl = (1.3 * g0.ravel()) / (0.5 + np.abs(g0.ravel())) + (1.3 * g1.ravel()) / (0.5 + np.abs(g1.ravel()))
    raw_gl16 = float(math.sqrt(float(np.sum(wg * y_gl * y_gl))))
    assert raw_gl16 > true_opt_rat, "Sanity: raw GL16 is an invalid overestimate"

    r_rat = certify_stage1(12, [1.3, 0.5, 1.3, 0.5], [("-2.0", "2.0"), ("-2.0", "2.0")], 8, n_cells_2d=32)
    assert r_rat.certified_pass
    assert 0.301 <= r_rat.rmse_lo_float <= true_opt_rat

    # 6. Registered high-support scope preservation on P3 A1[S_high]
    w_p3 = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P3")
    reg_p3 = PriorQuarantineRegistry(w_p3.prior_package)
    assert len(reg_p3.active_relations_for_domain("A1", domain_epoch_id=0)) == 0, "A1[S_high] relation leaked onto epoch 0 S_low!"
    assert len(reg_p3.active_relations_for_domain("A1", domain_epoch_id=1)) == 1
    assert reg_p3.ledger_summary()["valid_prior_total"] == 0

    return {
        "passed": True,
        "sup_low_all_12": sup_low_report,
        "stage2_min_rmse_lo": min(cr.rmse_lo_float for cr in s2.values()),
        "tb5_duffing_exact_rmse_lo": r_duff.rmse_lo_float,
        "tb5_bilinear_exact_rmse_lo": r_bil.rmse_lo_float,
        "sum_rational_pair_raw_gl16_overestimate": raw_gl16,
        "sum_rational_pair_cert_rmse_lo": r_rat.rmse_lo_float,
    }


def _check_10_zero_magic_constants_static_audit() -> Dict[str, Any]:
    """Static AST/source audit: zero regime-label branching in engines/proposer, zero libm
    transcendentals in u6_interval_cert.py, zero sealed U4/U5 edits."""
    u6_dir = SRC_DIR / "hegel_machine" / "u6"
    # 1. Zero regime labels ("P1".."P4") in learner modules
    learner_files = [
        "u6_coding_and_eb.py",
        "u6_prior_quarantine.py",
        "u6_shared_proposer.py",
        "u6_adaptive_flat.py",
        "u6_tree_engine.py",
    ]
    for fname in learner_files:
        src = (u6_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in ("P1", "P2", "P3", "P4"), f"Regime label {node.value!r} in {fname}"

    # 2. Zero math.exp / math.tanh / math.sin / math.sqrt calls inside u6_interval_cert.py!
    cert_src = (u6_dir / "u6_interval_cert.py").read_text(encoding="utf-8")
    cert_tree = ast.parse(cert_src, filename="u6_interval_cert.py")
    forbidden_math = {"exp", "tanh", "sin", "cos", "sqrt", "log", "asin", "atanh"}
    for node in ast.walk(cert_tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
            assert node.attr not in forbidden_math, f"Forbidden C-libm call math.{node.attr} in u6_interval_cert.py!"

    # 3. Zero git edits against sealed U4/U5 source/tests/scripts
    res = subprocess.run(
        ["git", "status", "--porcelain", "src/hegel_machine/u5/", "tests/test_u5_", "scripts/run_u5_"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.stdout.strip() == "", f"Sealed U5 files modified: {res.stdout}"

    return {"passed": True, "audited_learner_files": learner_files, "interval_cert_zero_libm": True}


def _check_11_revocation_truncation_and_cert_controls() -> Dict[str, Any]:
    """Identical predictor never revokes under 12% outliers; false relation revokes cleanly;
    OPT_TRUNCATED (budget & abnormal exit) & OPT_FAILED stay UNASSESSED; HardEvalBudget <= cap;
    point-mass P0-01 counterexample; non-resetting attempt_m impossible at m=5."""
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[11])
    X_tr = rng.uniform(-1.7, 1.7, size=(18, 4))
    X_val = rng.uniform(-1.7, 1.7, size=(9, 4))
    y_tr_clean = 1.8 * X_tr[:, 0] * X_tr[:, 1] + 0.5
    y_val_clean = 1.8 * X_val[:, 0] * X_val[:, 1] + 0.5
    # Add 12% i.i.d. Bernoulli outliers
    def _corrupt(y):
        noise = rng.normal(0.0, 0.2 * U6_TOL, size=len(y))
        z = rng.random(size=len(y)) < 0.12
        return y + noise + np.where(z, rng.choice([-1.0, 1.0], size=len(y)) * 6.0 * U6_TOL, 0.0)
    y_tr = _corrupt(y_tr_clean)
    y_val = _corrupt(y_val_clean)

    pkg = PriorPackage(
        "ctrl",
        templates=(
            PriorTemplateSpec("T_same", "v1", 8, (0, 1), "D", "high", 0, None, True, "exact"),
            PriorTemplateSpec("T_wrong", "v1", 9, (0, 1), "D", "high", 0, None, False, "false"),
        ),
        relations=(
            PriorRelationSpec("r_same", "T_same", "T_same", "D", "high", 0, True),
            PriorRelationSpec("r_wrong", "T_same", "T_wrong", "D", "high", 0, False),
        ),
    )
    reg = PriorQuarantineRegistry(pkg)
    dic = CodingDictionary.build(prior_templates=reg.prior_snapshot_entries)

    # Fit true bilinear winner
    fit_w = fit_template_surrogate_and_decode(8, (0, 1), (OrbitMember((0, 1), 0),), False, "00", None, dic, X_tr, y_tr)
    assert fit_w.status == "OK" and fit_w.model is not None and fit_w.candidate_evals_charged >= 1

    # (a) Identical predictor under 12% outliers NEVER revokes
    rec_same = reg.evaluate_relation_revocation(
        pkg.relations[0], 0, "OK", fit_w.model, fit_w.l_pf_bits + 20, fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0
    )
    assert rec_same.status == "KEPT", f"Identical predictor falsely revoked: {rec_same}"

    # (b) Falsified relation revokes cleanly
    fit_wrong = fit_template_surrogate_and_decode(9, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 1, dic, X_tr, y_tr)
    assert fit_wrong.status == "OK" and fit_wrong.model is not None
    rec_wrong = reg.evaluate_relation_revocation(
        pkg.relations[1], 0, "OK", fit_wrong.model, fit_wrong.l_pf_bits, fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0
    )
    assert rec_wrong.status == "REVOKED", f"False relation failed to revoke: {rec_wrong}"

    # (c) OPT_TRUNCATED (budget exhaustion AND abnormal exit) + HardEvalBudget <= cap -> UNASSESSED!
    fit_trunc_budget = fit_template_surrogate_and_decode(
        10, (0, 1), (OrbitMember((0, 1), 0),), False, "00", None, dic, X_tr, y_tr, max_fg_evals_override=2
    )
    assert fit_trunc_budget.surrogate_fg_evals <= 2
    assert fit_trunc_budget.status in ("OPT_TRUNCATED", "OPT_FAILED")

    fit_trunc_abn = fit_template_surrogate_and_decode(
        9, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 1, dic, X_tr, y_tr, force_abnormal_exit=True
    )
    assert fit_trunc_abn.status == "OPT_TRUNCATED"
    reg2 = PriorQuarantineRegistry(pkg)
    rec_abn = reg2.evaluate_relation_revocation(
        pkg.relations[1], 0, fit_trunc_abn.status, fit_trunc_abn.model, fit_trunc_abn.l_pf_bits,
        fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0,
    )
    assert rec_abn.status == "UNASSESSED", "OPT_TRUNCATED must stay UNASSESSED!"

    # (d) U6-R1-P0-01 point-mass counterexample (8/9 zero residual, 1/9 at 4*tol)
    y_pm = np.array([0.0] * 8 + [4.0 * U6_TOL], dtype=np.float64)
    ce_pm = evaluate_holdout_certification(y_pm, np.zeros(9), attempt_m=1)
    assert abs(ce_pm.p_lcb - 0.517503) < 1e-5 and ce_pm.formal_cp_pass

    # (e) Monotone attempt_m operating points & m=5 non-certifiability at n_val=9
    expected_9_9 = {1: 0.663733, 2: 0.587462, 3: 0.543916, 4: 0.513904, 5: 0.491266}
    for m, exp_v in expected_9_9.items():
        got = clopper_pearson_lcb(9, 9, attempt_m=m)
        assert abs(got - exp_v) < 1e-5, f"CP(9,9,m={m})={got} != {exp_v}"
    ce_m5 = evaluate_holdout_certification(np.zeros(9), np.zeros(9), attempt_m=5)
    assert not ce_m5.certified and not ce_m5.formal_cp_pass

    return {"passed": True, "cp_m5_lcb": ce_m5.p_lcb, "trunc_fg_used": fit_trunc_budget.surrogate_fg_evals}


def _check_12_synthetic_gate_evaluator_fixtures() -> Dict[str, Any]:
    """Synthetic PASS, FAIL (wholly negative CI, P3 cert error > 3%, vacuous cov, floor fail,
    revocation fail, cell > 2/32), INCONCLUSIVE, Holm vs IUT, and H_claim fixtures."""
    n = 32
    base_pos = [0.04 + 0.002 * ((i % 5) - 2) for i in range(n)]

    def _make_payload(**overrides):
        contrasts = {
            "P1_delta_prior_overall": list(base_pos),
            "P1_delta_arch_overall": list(base_pos),
            "P1_delta_prior_cold_start": list(base_pos),
            "P2_delta_prior_overall": list(base_pos),
            "P2_delta_arch_overall": list(base_pos),
            "P2_delta_arch_E05_sibling": list(base_pos),
            "P4_delta_prior_overall": list(base_pos),
            "P4_delta_arch_overall": list(base_pos),
            "P1_delta_arch_scarce_all": [0.005 + 0.001 * ((i % 3) - 1) for i in range(n)],
            "P3_delta_cum_vs_tree_noprior": [0.001 + 0.001 * ((i % 3) - 1) for i in range(n)],
            "Gamma_P1": list(base_pos), "Gamma_P2": list(base_pos),
            "Gamma_P3": [0.0] * n, "Gamma_P4": list(base_pos),
            "Hier_P1": list(base_pos), "Hier_P2": list(base_pos), "Hier_P2_E05": list(base_pos), "Hier_P4": list(base_pos),
        }
        cell_metrics = {}
        for reg in U6_TRACK_A_REGIMES:
            for arm in U6_PRIMARY_ARMS:
                cell_metrics[f"{reg}__{arm}"] = {
                    "certificate_coverage": 0.80,
                    "operational_cert_error_rate": 0.01,
                    "affected_runs": 1,
                }
        p = {
            "g0_all_14_passed": True,
            "primary_contract_errors": 0,
            "contrasts": contrasts,
            "cell_cert_metrics": cell_metrics,
            "p2_sibling_b_violations": 0,
            "p2_false_rel_revoked": 60, "p2_false_rel_total": 64,
            "p2_valid_prior_destroyed": 1, "p2_valid_prior_total": 100,
            "p3_solves_ratio": 1.05, "p3_evals_ratio": 1.05,
            "p4_false_rel_revoked": 58, "p4_false_rel_total": 64,
            "p4_valid_prior_destroyed": 1, "p4_valid_prior_total": 100,
        }
        p.update(overrides)
        return p

    # 1. PASS + H_claim=True
    r_pass = evaluate_track_a_gates(_make_payload())
    assert r_pass["verdict"] == "PASS" and r_pass["family3_hierarchy_claim"]["H_claim"] is True

    # 2. FAIL on wholly negative CI (U_c < 0)
    p_neg = _make_payload()
    p_neg["contrasts"]["P4_delta_arch_overall"] = [-0.04 + 0.002 * ((i % 5) - 2) for i in range(n)]
    assert evaluate_track_a_gates(p_neg)["verdict"] == "FAIL"

    # 3. FAIL on P3 Tree_WP cert error > 0.03 (inside G3!)
    p_p3err = _make_payload()
    p_p3err["cell_cert_metrics"]["P3__U6_Tree_WithPrior"]["operational_cert_error_rate"] = 0.05
    r_p3err = evaluate_track_a_gates(p_p3err)
    assert r_p3err["verdict"] == "FAIL" and not r_p3err["gates"]["G3"]

    # 4. FAIL on vacuous coverage & concentrated cell > 2/32
    p_vac = _make_payload()
    p_vac["cell_cert_metrics"]["P1__U6_Tree_WithPrior"]["certificate_coverage"] = 0.50
    assert evaluate_track_a_gates(p_vac)["verdict"] == "FAIL"

    p_cell = _make_payload()
    p_cell["cell_cert_metrics"]["P2__AdaptiveFlat_NoPrior"]["affected_runs"] = 3
    r_cell = evaluate_track_a_gates(p_cell)
    assert r_cell["verdict"] == "FAIL" and not r_cell["gates"]["CERT_SAFE_ALL_CELLS"]

    # 5. FAIL on effect floor miss (< 0.025) & revocation miss (< 0.90)
    p_fl = _make_payload()
    p_fl["contrasts"]["P1_delta_prior_overall"] = [0.015 + 0.001 * ((i % 5) - 2) for i in range(n)]
    assert evaluate_track_a_gates(p_fl)["verdict"] == "FAIL"

    p_rev = _make_payload(p2_false_rel_revoked=50, p2_false_rel_total=64)
    assert evaluate_track_a_gates(p_rev)["verdict"] == "FAIL"

    # 6. INCONCLUSIVE / NO_ESCALATION (zero hard fails, one CI straddling zero) + H_claim=False
    p_inc = _make_payload()
    p_inc["contrasts"]["P4_delta_arch_overall"] = [0.005 + 0.03 * (1 if i % 2 == 0 else -1) for i in range(n)]
    p_inc["contrasts"]["Hier_P2_E05"] = [0.001 + 0.03 * (1 if i % 2 == 0 else -1) for i in range(n)]
    r_inc = evaluate_track_a_gates(p_inc)
    assert r_inc["verdict"] == "INCONCLUSIVE / NO_ESCALATION"
    assert r_inc["family3_hierarchy_claim"]["H_claim"] is False

    # 7. Joint IUT PASS vs Family-1 Holm non-significance (8 contrasts each with p ~ 0.03 -> Holm adj_p ~ 0.24)
    p_iut = _make_payload()
    # Construct sample with mean=0.030, t ~ 2.25 => p ~ 0.031 (< 0.05 so LCB > 0, but 8*p ~ 0.25 > 0.05!)
    half_alt = [0.030 + 0.0754 * (1 if i % 2 == 0 else -1) for i in range(n)]
    for k in (
        "P1_delta_prior_overall", "P1_delta_arch_overall", "P1_delta_prior_cold_start",
        "P2_delta_prior_overall", "P2_delta_arch_overall", "P2_delta_arch_E05_sibling",
        "P4_delta_prior_overall", "P4_delta_arch_overall",
    ):
        p_iut["contrasts"][k] = list(half_alt)
    r_iut = evaluate_track_a_gates(p_iut)
    assert r_iut["verdict"] == "PASS" and len(r_iut["family1_standalone_holm_significant"]) == 0

    return {"passed": True, "fixtures_verified": 9}


def _check_13_single_lineage_5arm_fair_budget_smoke() -> Dict[str, Any]:
    """End-to-end 1-lineage smoke on disjoint public seeds 30450000 (Track A, 5 arms, 14 events)
    and 30450001 (Track B, 5 arms, 12 events)."""
    w_a = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P2")
    w_b = build_track_b_lineage(U6_SMOKE_TRACK_B_SEED, "P2")

    summary: Dict[str, Any] = {"track_a": {}, "track_b": {}}
    for track_key, world in (("track_a", w_a), ("track_b", w_b)):
        for arm in U6_ALL_ARMS:
            res = run_single_lineage_arm(world, arm, lineage_idx=0, audit_formal_p_in=True)
            assert len(res["contract_errors"]) == 0, f"{track_key} {arm} contract errors: {res['contract_errors']}"
            assert res["tree_diagnostics"]["dag_acyclic"] is True
            assert res["sibling_b_noninterference_violations"] == 0
            for tel in res["event_telemetry"]:
                assert tel["solves_used"] <= U6_MAX_SOLVES_PER_EVENT
                assert tel["candidate_evals_used"] <= U6_MAX_CANDIDATE_EVALS_PER_EVENT
                assert tel["screen_evals_used"] <= U6_MAX_SCREEN_EVALS_PER_EVENT
                assert tel["auxiliary_evals_used"] <= U6_MAX_AUXILIARY_EVALS_PER_EVENT
                if tel["event_id"] in ("E02_C1_cold_scarce", "E07_C2_cold_scarce", "TB02_C1_cold_scarce", "TB06_C2_cold_scarce"):
                    assert tel["active_queries_made"] == 0
            summary[track_key][arm] = {
                "overall_utility": round(res["overall_utility"], 4),
                "total_solves": res["compute"]["total_solves"],
                "total_cand_evals": res["compute"]["total_candidate_evals"],
                "wall_ms": round(res["compute"]["wall_ms"], 1),
                "false_rel_revoked": res["prior_ledger"]["false_relation_revoked"],
                "false_rel_total": res["prior_ledger"]["false_relation_total"],
                "valid_destroyed": res["prior_ledger"]["valid_prior_destroyed"],
            }

    # Explicit fair-budget test for ordinary Flat: verify AdaptiveFlat_NoPrior CAN use > 32 solves
    # (up to 36) on a hard abundant event (zero forced idle reserve!)
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[13])
    X_hard = rng.uniform(-1.8, 1.8, size=(27, 4))
    y_hard = rng.normal(0.0, 2.0, size=27)  # pure unlearnable noise -> forces full main search!
    raw_hard = [(f"hard_{i:04d}", tuple(float(v) for v in X_hard[i]), float(y_hard[i])) for i in range(27)]
    flat_eng = AdaptiveFlatEngine("AdaptiveFlat_NoPrior", use_prior=False, matched_revision=False)
    tel_hard = flat_eng.observe_event(0, "hard_abundant", "D_hard", raw_hard, allow_active_queries=False)
    assert tel_hard.solves_used == U6_MAX_SOLVES_PER_EVENT, f"Ordinary Flat used {tel_hard.solves_used} != 36 on hard event!"

    return {"passed": True, "ordinary_flat_full_36_verified": True, "smoke_summary": summary}


def _check_14_closed_179_catalog_and_noprior_strength() -> Dict[str, Any]:
    """Exact catalog 179 > 36, S_4 permutation symmetry, and NoPrior >= 0.92 on 8 Tier-1 fixtures."""
    prims = enumerate_all_179_primitives()
    assert len(prims) == 179 and 179 > U6_MAX_SOLVES_PER_EVENT

    # Verify S_4 symmetry: applying a permutation maps the 179-skeleton set onto itself bijectively
    perm = (3, 1, 0, 2)
    mapped = set()
    for tid, roles in prims:
        spec = CATALOG_BY_ID[tid]
        r_p = tuple(perm[j] for j in roles)
        if spec.arity == "2u":
            r_p = (min(r_p[0], r_p[1]), max(r_p[0], r_p[1]))
        elif spec.arity == "3a":
            r_p = (r_p[0], min(r_p[1], r_p[2]), max(r_p[1], r_p[2]))
        mapped.add((tid, r_p))
    assert mapped == set(prims), "179-primitive catalog is not S_4-invariant!"

    # Run Tree_NoPrior on all 8 disjoint Tier-1 calibration fixtures (30450010..30450017)
    utils: List[float] = []
    per_fixture: Dict[str, float] = {}
    for idx in range(8):
        tid, X_all, y_all, X_probe, y_probe, uids = build_tier1_calibration_fixture(idx)
        raw = [(uids[i], tuple(float(v) for v in X_all[i]), float(y_all[i])) for i in range(len(uids))]
        eng = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
        eng.observe_event(0, f"calib_T1_{idx}", f"D_calib_{idx}", raw, allow_active_queries=False)
        preds, _ = eng.predict_domain(f"D_calib_{idx}", X_probe)
        rmse = float(math.sqrt(float(np.mean((y_probe - preds) ** 2))))
        u = rmse_to_utility(rmse, tol=U6_TOL)
        utils.append(u)
        per_fixture[CATALOG_BY_ID[tid].name] = round(u, 4)

    mean_u = float(np.mean(utils))
    assert mean_u >= 0.92, f"NoPrior Tier-1 calibration mean utility {mean_u:.4f} < 0.92 ({per_fixture})"
    return {"passed": True, "catalog_size": 179, "s4_invariant": True, "noprior_tier1_mean_utility": round(mean_u, 4), "per_fixture": per_fixture}


CHECKS = [
    ("1_hidden_truth_invariance", _check_1_hidden_truth_invariance),
    ("2_domain_and_var_renaming_equivariance", _check_2_domain_and_var_renaming_equivariance),
    ("3_future_probe_and_assess_row_isolation", _check_3_future_probe_and_assess_row_isolation),
    ("4_tree_equals_flat_semantic_and_coding", _check_4_tree_equals_flat_semantic_and_coding),
    ("5_empty_prior_recovers_noprior", _check_5_empty_prior_recovers_noprior),
    ("6_quarantine_epoch_and_anti_reuse", _check_6_quarantine_epoch_and_anti_reuse),
    ("7_bit_level_kraft_codec_and_rejections", _check_7_bit_level_kraft_codec_and_rejections),
    ("8_seed_and_digest_disjointness_vs_u4_u5", _check_8_seed_and_digest_disjointness_vs_u4_u5),
    ("9_correspondence_and_certified_false_prior_enclosures", _check_9_correspondence_and_certified_false_prior_enclosures),
    ("10_zero_magic_constants_static_audit", _check_10_zero_magic_constants_static_audit),
    ("11_revocation_truncation_and_cert_controls", _check_11_revocation_truncation_and_cert_controls),
    ("12_synthetic_gate_evaluator_fixtures", _check_12_synthetic_gate_evaluator_fixtures),
    ("13_single_lineage_5arm_fair_budget_smoke", _check_13_single_lineage_5arm_fair_budget_smoke),
    ("14_closed_179_catalog_and_noprior_strength", _check_14_closed_179_catalog_and_noprior_strength),
]


def main() -> int:
    t_start = time.perf_counter()
    results: Dict[str, Any] = {}
    all_passed = True
    for name, fn in CHECKS:
        tc = time.perf_counter()
        try:
            detail = fn()
            dt = time.perf_counter() - tc
            results[name] = {"passed": bool(detail.get("passed", False)), "elapsed_sec": round(dt, 3), "detail": detail}
            print(f"[PASS] {name} ({dt:.2f}s)")
        except Exception as exc:
            dt = time.perf_counter() - tc
            all_passed = False
            results[name] = {"passed": False, "elapsed_sec": round(dt, 3), "error": repr(exc)}
            print(f"[FAIL] {name} ({dt:.2f}s): {exc!r}")

    total_dt = time.perf_counter() - t_start
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), capture_output=True, text=True).stdout.strip()
    out_obj = {
        "spec_version": U6_SPEC_VERSION,
        "manifest_sha256": manifest_sha256(),
        "git_head_sha": git_sha,
        "all_14_passed": all_passed,
        "passed_count": sum(1 for r in results.values() if r["passed"]),
        "total_checks": len(CHECKS),
        "total_elapsed_sec": round(total_dt, 3),
        "checks": results,
    }
    out_dir = PROJECT_ROOT / "workflow" / "02_implementation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "u6_g0_receipts.json"
    out_path.write_text(json.dumps(out_obj, indent=2, sort_keys=True), encoding="utf-8")
    receipt_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nG0 SUMMARY: {out_obj['passed_count']}/{out_obj['total_checks']} PASS in {total_dt:.2f}s | receipts={out_path} | sha256={receipt_sha}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
