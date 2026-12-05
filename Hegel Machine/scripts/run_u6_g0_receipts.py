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
import itertools
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hegel_machine.u6.u6_adaptive_flat import AdaptiveFlatEngine
from hegel_machine.u6.u6_benchmark_worlds import (
    EventInstance,
    LineageWorld,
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
    evaluate_track_a_gates,
    rmse_to_utility,
)
from hegel_machine.u6.u6_interval_cert import (
    DIV,
    certify_stage1,
    downward_sqrt_to_float,
    relke_factor_div,
    tanh_div,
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
    U6_MAX_SURROGATE_FG_PER_SOLVE,
    U6_PHASE1_ACTIVE_REFIT_CAP,
    U6_PHASE1_SOLVE_CAP,
    U6_PHASE1_TIER1_CAP,
    U6_PHASE2_PRIOR_SOLVE_CAP,
    U6_PRIMARY_ARMS,
    U6_RETRO_RESERVE_AUX_EVALS,
    U6_RETRO_RESERVE_CAND_EVALS,
    U6_RETRO_RESERVE_SOLVES,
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
    manifest_dict,
    manifest_sha256,
)
from hegel_machine.u6.u6_prior_quarantine import (
    DomainEvidenceStore,
    PriorPackage,
    PriorQuarantineRegistry,
    PriorRelationSpec,
    PriorTemplateSpec,
    PublicPriorPackage,
    PublicPriorRelationSpec,
    PublicPriorTemplateSpec,
    evaluate_prior_ledger,
    scope_guard_digest,
)
from hegel_machine.u6.u6_runner import make_u6_engine, run_single_lineage_arm
from hegel_machine.u6.u6_shared_proposer import (
    EventBudgetTracker,
    build_screened_orbits,
    propose_for_domain,
)
from hegel_machine.u6.u6_tree_engine import U6TreeEngine


class _ForbiddenFloat(float):
    """Sentinel float subclass that raises immediately if converted/read before split."""

    def __float__(self) -> float:
        raise RuntimeError("FRESH_ASSESS value read before single-use assessment!")


def _check_1_hidden_truth_invariance() -> Dict[str, Any]:
    """Replay both private worlds through the lineage runner with identical public evidence."""
    w1 = build_track_a_lineage(U6_UNIT_G0_SEEDS[0], "P2")
    w2 = replace(
        w1,
        domains={
            name: replace(
                dom,
                high_params=tuple(p + 1.0 for p in dom.high_params),
                low_params=None if dom.low_params is None else tuple(p - 1.0 for p in dom.low_params),
            )
            for name, dom in w1.domains.items()
        },
        events=tuple(
            replace(ev, probes=tuple(replace(pb, y_clean=pb.y_clean + 999.0) for pb in ev.probes))
            for ev in w1.events
        ),
        prior_package=replace(
            w1.prior_package,
            package_id="mutated_private_package",
            templates=tuple(
                replace(
                    t,
                    truth_is_valid_on_registered_scope=not t.truth_is_valid_on_registered_scope,
                    truth_validity_kind="false" if t.truth_is_valid_on_registered_scope else "exact",
                )
                for t in w1.prior_package.templates
            ),
            relations=tuple(
                replace(
                    r,
                    truth_is_valid=not r.truth_is_valid,
                    certified_false_rmse_lo=(r.certified_false_rmse_lo or 0.0) + 1.0,
                )
                for r in w1.prior_package.relations
            ),
        ),
        world_digest="mutated_private_world",
    )
    assert w2.prior_package != w1.prior_package and w1.domains != w2.domains
    assert w1.prior_package.to_public() == w2.prior_package.to_public()
    assert [ev.rows for ev in w1.events] == [ev.rows for ev in w2.events]

    def run_with_state(world, arm):
        eng = make_u6_engine(arm, world)
        # Both learners can query the same public oracle. Only evaluator-side truth differs.
        with patch("hegel_machine.u6.u6_runner.make_u6_engine", return_value=eng), patch.object(
            LineageWorld, "query_oracle", w1.query_oracle
        ):
            result = run_single_lineage_arm(world, arm, audit_formal_p_in=False)
        # Stores and registry are mutable classes; their contents include every historical
        # receipt and revocation. The remaining state uses value-comparable dataclasses
        # and containers, including event telemetry, deployed models and the concept archive.
        state = dict(
            vars(eng),
            domain_stores={dom: vars(store) for dom, store in eng.domain_stores.items()},
            prior_registry=vars(eng.prior_registry),
        )
        return result, state

    checked_arms = []
    for arm in U6_ALL_ARMS:
        r1, state1 = run_with_state(w1, arm)
        r2, state2 = run_with_state(w2, arm)
        assert len(r1["event_telemetry"]) == len(w1.events)
        assert r1["event_telemetry"] == r2["event_telemetry"], arm
        assert state1.keys() == state2.keys()
        for key in state1:
            assert state1[key] == state2[key], (arm, key)
        for channel, total in r1["compute"].items():
            if channel != "wall_ms":
                assert total == r2["compute"][channel], (arm, channel)
        checked_arms.append(arm)
    return {
        "passed": True,
        "checked_arms": checked_arms,
        "exact_wire_bytes_verified": True,
        "full_learner_state_equal": True,
    }


def _check_2_domain_and_var_renaming_equivariance() -> Dict[str, Any]:
    """Full domain renaming + S_4 permutation + frozen-transfer equivariance + identity-swap
    orbit members + per-legal-primitive screening count + adversarial orbit edge cases."""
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
        assert r1["compute"]["total_candidate_evals"] == r2["compute"]["total_candidate_evals"]
        assert r1["compute"]["total_screen_evals"] == r2["compute"]["total_screen_evals"]
        for t1, t2 in zip(r1["event_telemetry"], r2["event_telemetry"]):
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["certified_closure"] == t2["certified_closure"]

    # (b) Near-equal columns x1 = (1 + 4e-13)*x0 -> MUST remain distinct orbits
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[1])
    X_near = rng.uniform(-1.5, 1.5, size=(18, 4))
    X_near[:, 1] = X_near[:, 0] * (1.0 + 4e-13)
    y_near = 2.0 * X_near[:, 0] + 0.5
    b_near = EventBudgetTracker(36, 144)
    orbs_near, _ = build_screened_orbits(X_near, y_near, b_near)
    lin_orbs = [o for o in orbs_near if o.type_id == 1]
    assert len(lin_orbs) == 4 and all(len(o.orbit_members) == 1 for o in lin_orbs), "Near-equal columns falsely merged!"

    # (c) x0 == x2 != x1 with unequal coefficients on sum_quad_pair (9) & radiative_convective (11)
    X_tied = rng.uniform(0.8, 1.8, size=(18, 4))
    X_tied[:, 2] = X_tied[:, 0]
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

    # (d) Frozen concept transfer permutation equivariance on asymmetric Type-9 (Codex P0-3 regression)
    rng_f = np.random.default_rng(U6_UNIT_G0_SEEDS[1])
    X_f = rng_f.uniform(-1.5, 1.5, size=(18, 4))
    y_f = X_f[:, 2] ** 2 + 2.0 * X_f[:, 3] ** 2 + 0.5
    X_f_sw = X_f[:, [0, 1, 3, 2]]
    dic_f = CodingDictionary.build(active_concepts=[ConceptSnapshotEntry("c_t9", 1, 9, (1.0, 2.0, 0.5))])
    o_f1 = propose_for_domain("D_f", 0, X_f, y_f, dic_f, None, EventBudgetTracker(36, 144), active_concept_role_hints={"c_t9": (0, 1)})
    o_f2 = propose_for_domain("D_f", 0, X_f_sw, y_f, dic_f, None, EventBudgetTracker(36, 144), active_concept_role_hints={"c_t9": (0, 1)})
    assert o_f1.winner.fit_result.l_pf_bits == o_f2.winner.fit_result.l_pf_bits, (
        f"Frozen transfer broke permutation equivariance: {o_f1.winner.fit_result.l_pf_bits} vs {o_f2.winner.fit_result.l_pf_bits}"
    )
    assert o_f1.winner.source_kind == o_f2.winner.source_kind

    # (e) Identity-swap families (8, 19, 22) MUST emit both swap_bit=0 and swap_bit=1 on identical pair columns (P0-4)
    X_id = rng_f.uniform(-1.7, 1.7, size=(27, 4))
    X_id[:, 1] = X_id[:, 0]
    X_id[:, 3] = X_id[:, 2]
    b_id = EventBudgetTracker(36, 144)
    orbs_id, prim_id = build_screened_orbits(X_id, np.zeros(27), b_id)
    for tid_id, roles_id in ((8, (0, 1)), (19, (2, 0, 1)), (22, (2, 0, 1))):
        orb_chk = prim_id[(tid_id, roles_id)]
        assert len(orb_chk.orbit_members) >= 2, f"Identity-swap type {tid_id} lost orbit member on identical columns!"
        assert {m.swap_bit for m in orb_chk.orbit_members if m.roles == roles_id} == {0, 1}
    # And per-legal-primitive screening charge MUST equal exact guard-passing count (P0-5)
    expected_legal = sum(1 for tid_p, r_p in enumerate_all_179_primitives() if check_public_domain_guard(tid_p, r_p, X_id))
    assert b_id.screen_evals_used == expected_legal, f"screen_evals={b_id.screen_evals_used} != legal={expected_legal}"

    # (f) x0 == x1 queried at x0 != x1 + forced certified_closure=False on |O| > 1
    X_eq = rng.uniform(-1.5, 1.5, size=(27, 4))
    X_eq[:, 1] = X_eq[:, 0]
    y_eq = 1.8 * X_eq[:, 0] + 0.25
    raw_eq = tuple((f"eqrow_{i:04d}", tuple(float(v) for v in X_eq[i]), float(y_eq[i])) for i in range(27))
    eng_eq = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
    eng_eq.observe_event(0, "eq_ev", "D_eq", raw_eq, allow_active_queries=False)
    dep_eq = eng_eq.deployed["D_eq"]
    assert dep_eq.model.has_unresolved_orbit, "x0==x1 should produce unresolved orbit"
    assert not dep_eq.certified_closure and not dep_eq.can_be_donor
    Xq_diff = np.array([[1.0, -0.5, 0.2, 0.3], [-0.5, 1.0, 0.2, 0.3]], dtype=np.float64)
    p_diff, c_diff = eng_eq.predict_domain("D_eq", Xq_diff)
    assert not c_diff and p_diff[0] == p_diff[1]

    # (g) 2e-10 near-agreeing orbit outputs -> sorted math.fsum exact equality
    m_near = ModelState(
        branches=(BranchState("00", 1, (OrbitMember((0,), 0), OrbitMember((1,), 0)), (1.0, 0.0)),)
    )
    X_2e10 = np.array([[1.0, 1.0 + 2e-10, 0.0, 0.0], [1.0 + 2e-10, 1.0, 0.0, 0.0]], dtype=np.float64)
    p_2e10 = predict_decoded_model(m_near, X_2e10)
    assert p_2e10[0] == p_2e10[1]

    return {
        "passed": True,
        "legal_primitives_screened_tied_case": expected_legal,
        "subchecks": [
            "full_stream_rename_perm",
            "near_equal_4e-13_distinct",
            "x0_eq_x2_sum_quad_and_rad_conv",
            "frozen_transfer_t9_equivariant",
            "identity_swap_8_19_22_orbit_members",
            "per_legal_primitive_screen_charge",
            "x0_eq_x1_forced_uncertified",
            "near_agree_2e-10_bit_exact",
        ],
    }


def _check_3_future_probe_and_assess_row_isolation() -> Dict[str, Any]:
    """Mutating future events AND FRESH_ASSESS covariates/labels (plus raising sentinel float)
    leaves support-shift detection, screening, fitting, sigma_W, and winner bit-identical."""
    w = build_track_a_lineage(U6_UNIT_G0_SEEDS[2], "P1")
    ev0 = w.events[0]
    probe_store = DomainEvidenceStore("A1", 0)
    tr_rows, val_rows, _ = probe_store.ingest_batch(ev0.rows, event_idx=0)
    val_uids = {r.row_uid for r in val_rows}
    assert len(tr_rows) == 18 and len(val_rows) == 9

    # (a) Sentinel _ForbiddenFloat on ALL FRESH_ASSESS covariates & labels MUST NOT be read during ingest or training!
    sentinel_rows = [
        (uid, tuple(_ForbiddenFloat(v) for v in x_tup), _ForbiddenFloat(y_val))
        if uid in val_uids else (uid, x_tup, y_val)
        for uid, x_tup, y_val in ev0.rows
    ]
    s_sent = DomainEvidenceStore("A1", 0)
    _, _, _ = s_sent.ingest_batch(sentinel_rows, event_idx=0)
    Xs, ys, _ = s_sent.get_train_arrays()
    assert Xs.shape == (18, 4) and ys.shape == (18,)

    # (b) Mutate BOTH covariates (+50.0) AND labels (+100.0) on ALL FRESH_ASSESS rows
    mut_rows = [
        (uid, tuple(v + 50.0 for v in x_tup), y_val + 100.0) if uid in val_uids else (uid, x_tup, y_val)
        for uid, x_tup, y_val in ev0.rows
    ]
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

    # (c) Second batch where ONLY FRESH_ASSESS shifts by +50.0 MUST NOT trigger support shift
    s1.reserve_next_attempt_m()
    X_val1, y_val1, vu1 = s1.consume_fresh_assess_once(0)
    s1.attempt_certification(o1.winner.fit_result.model, X_val1, y_val1, vu1, "rd", (), True)
    assert s1.active_receipt is not None and s1.active_receipt.certified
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

    # (d) Mutating FUTURE events (E02..E14) leaves E01 output, wire bytes, and receipt bit-identical!
    fut_events = [w.events[0]]
    for ev in w.events[1:]:
        mut_fut_rows = tuple((uid, tuple(v + 33.0 for v in x), y + 77.0) for uid, x, y in ev.rows)
        fut_events.append(EventInstance(ev.event_idx, ev.spec, mut_fut_rows, ev.probes))
    w_fut = LineageWorld(w.track, w.seed, w.regime, w.cov_perm, w.domains, tuple(fut_events), w.prior_package, "fut_mut")
    r_orig = run_single_lineage_arm(w, "U6_Tree_WithPrior", audit_formal_p_in=False)
    r_fut = run_single_lineage_arm(w_fut, "U6_Tree_WithPrior", audit_formal_p_in=False)
    assert r_orig["event_telemetry"][0]["winner_wire_bits"] == r_fut["event_telemetry"][0]["winner_wire_bits"]
    assert r_orig["event_telemetry"][0]["certified_closure"] == r_fut["event_telemetry"][0]["certified_closure"]
    assert r_orig["event_utilities"]["E01_A1_low_abundant"] == r_fut["event_utilities"]["E01_A1_low_abundant"]

    return {
        "passed": True,
        "fresh_assess_sentinel_untouched": True,
        "fresh_assess_mutated_cov_and_label_isolated": True,
        "future_event_mutation_isolated": True,
    }


def _check_4_tree_equals_flat_semantic_and_coding() -> Dict[str, Any]:
    """Exact wire-decoded IR prediction, wire bitstream, initializer+endpoint charge, and bit-level
    L_pf equivalence across Tree, Flat, and Flat_MatchedRevision on identical event."""
    w = build_track_a_lineage(U6_UNIT_G0_SEEDS[3], "P1")
    ev0 = w.events[0]
    pub_pkg = w.prior_package.to_public()
    engines = [
        U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=pub_pkg),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=pub_pkg, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=pub_pkg, matched_revision=True),
    ]
    tels = [e.observe_event(0, ev0.spec.event_id, ev0.spec.target_domain, ev0.rows, True) for e in engines]
    preds = [e.predict_domain("A1", ev0.probes[0].X_probe)[0] for e in engines]
    for idx in (1, 2):
        assert tels[idx].winner_type_id == tels[0].winner_type_id
        assert tels[idx].winner_l_pf_bits == tels[0].winner_l_pf_bits
        assert tels[idx].winner_wire_bits == tels[0].winner_wire_bits
        assert tels[idx].candidate_evals_used == tels[0].candidate_evals_used
        assert np.array_equal(preds[idx], preds[0])

    # Explicit initializer + endpoint candidate_evals check:
    # (a) Nonlinear fit where endpoint != init MUST charge >= 2 (up to 4 for 2 restarts);
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[3])
    X_nl = rng.uniform(-1.5, 1.5, size=(18, 4))
    y_nl = 2.0 * np.tanh(1.1 * X_nl[:, 0]) + 0.4
    d_empty = CodingDictionary.build()
    fit_nl = fit_template_surrogate_and_decode(6, (0,), (OrbitMember((0,), 0),), False, "00", None, d_empty, X_nl, y_nl)
    assert fit_nl.status == "OK" and 2 <= fit_nl.candidate_evals_charged <= 4
    # (b) Exact constant fit where ridge init == endpoint -> cached at exactly 1 candidate eval!
    fit_c = fit_template_surrogate_and_decode(0, (), (OrbitMember((), 0),), False, "00", None, d_empty, X_nl, np.full(18, 1.5))
    assert fit_c.status == "OK" and fit_c.candidate_evals_charged == 1

    return {
        "passed": True,
        "l_pf_bits": tels[0].winner_l_pf_bits,
        "candidate_evals_used": tels[0].candidate_evals_used,
        "nonlinear_init_plus_end_evals": fit_nl.candidate_evals_charged,
        "cached_const_evals": fit_c.candidate_evals_charged,
    }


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
            assert t1["winner_wire_bits"] == t2["winner_wire_bits"]
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["certified_closure"] == t2["certified_closure"]
    return {"passed": True}


def _check_repeated_assessment_binding() -> Dict[str, Any]:
    x = (0.3, 0.4, 0.5, 0.6)
    probe = np.array([x])
    prior = PriorPackage(
        "epoch_one",
        templates=(PriorTemplateSpec("T15", "v1", 15, (0, 1), "D", "low", 1, 1),),
        relations=(PriorRelationSpec("rel15", "T15", "T15", "D", "low", 1),),
    ).to_public()
    route_epochs = {}
    failed_relation_status = {}
    for engine_class, arm, prefix in (
        (U6TreeEngine, "U6_Tree_WithPrior", "tree_c_"),
        (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior", "flat_c_"),
    ):
        cid1, cid2, cid3 = (prefix + suffix for suffix in ("0001", "0002", "0003"))
        for passes_assessment in (True, False):
            live = engine_class(arm, use_prior=True, prior_package=prior)
            if isinstance(live, U6TreeEngine):
                routes, pool = live.routing_table, live.nodes
            else:
                routes, pool = live.domain_latest_concept_id, live.concepts
            expected_routes = (cid1, cid2, cid2, cid3 if passes_assessment else cid2)
            deployments = []
            # Three identical zero-label batches, then enough new TRAIN labels to change
            # the fitted constant on the same support, even with the old TRAIN rows retained.
            for idx, (n, label) in enumerate(((27, 0.0), (27, 0.0), (27, 0.0), (135, 0.1))):
                rows = [(f"{idx}_{i}", x, label) for i in range(n)]
                if idx >= 2 and not passes_assessment:
                    _, assess, _ = DomainEvidenceStore("split", 0).ingest_batch(rows, idx)
                    assess_uids = {r.row_uid for r in assess}
                    assert len(assess_uids) == n // 3
                    rows = [(uid, cov, 100.0 if uid in assess_uids else y) for uid, cov, y in rows]
                tel = live.observe_event(idx, f"repeat-{idx}", "D", rows, False)
                store, dep = live.domain_stores["D"], live.deployed["D"]
                deployments.append(dep)
                certified = idx < 2 or passes_assessment
                assert tel.receipt_issued and not tel.support_shifted
                assert tel.receipt_certified == dep.certified_closure == certified
                assert live.predict_domain("D", probe)[1] == certified
                assert store.active_receipt is dep.active_receipt
                assert (store.active_receipt is not None) == certified
                assert store.domain_epoch_id == dep.domain_epoch_id == (0, 1, 1, 2)[idx]
                cid = routes["D"]
                assert cid == expected_routes[idx] and cid in pool
                assert dep.routing_digest == live._routing_digest("D", cid)
                assert dep.dependency_digests == (cid,)
                assert dep.concept_id is None or dep.concept_id in pool
                if certified:
                    assert dep.concept_id == cid
                    assert dep.active_receipt is store.receipt_history[-1]
                if idx == 2:
                    assert cid3 not in pool
                    rec = live.prior_registry.revocation_records["rel15"]
                    assert rec.event_idx == idx and rec.fit_status == "OK" and rec.status in ("KEPT", "REVOKED")
                    assert tel.revocation_events == [vars(rec)]
                    if not passes_assessment:
                        failed_relation_status[arm] = rec.status
                        continue
                    if isinstance(live, U6TreeEngine):
                        node = pool[cid]
                        assert node.origin_receipt is dep.active_receipt
                        node.origin_receipt = replace(dep.active_receipt)
                        assert not live.predict_domain("D", probe)[1]
                        node.origin_receipt = dep.active_receipt
                    saved = pool.pop(cid)
                    assert not live.predict_domain("D", probe)[1]
                    pool[cid] = saved
            first, second, third, fourth = deployments
            assert first.model != second.model and second.model == third.model
            assert third.model.primary_branch.params != fourth.model.primary_branch.params
            if isinstance(live, AdaptiveFlatEngine):
                assert second.wire_bits == third.wire_bits
            route_epochs[arm] = [d.domain_epoch_id for d in deployments]

    # Repeated failed assessments after a support shift must NOT spuriously advance epoch on unchanged deployment!
    x_shift = (0.9, 0.9, 0.5, 0.6)
    probe_shift = np.array([x_shift])
    shift_fail_epochs: Dict[str, List[int]] = {}
    for engine_class, arm, prefix in (
        (U6TreeEngine, "U6_Tree_NoPrior", "tree_c_"),
        (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior", "flat_c_"),
    ):
        live = engine_class(arm, use_prior=False)
        routes = live.routing_table if isinstance(live, U6TreeEngine) else live.domain_latest_concept_id
        pool = live.nodes if isinstance(live, U6TreeEngine) else live.concepts
        ep_seq: List[int] = []
        batches = (
            (27, x, False),
            (27, x, False),
            (36, x_shift, True),
            (36, x_shift, True),
            (36, x_shift, False),
        )
        for idx, (n, pt, corrupt_assess) in enumerate(batches):
            rows = [(f"sf_{idx}_{i}", pt, 0.0) for i in range(n)]
            if corrupt_assess:
                _, assess, _ = DomainEvidenceStore("split_sf", 0).ingest_batch(rows, idx)
                assess_uids = {r.row_uid for r in assess}
                rows = [
                    (uid, cov, (100.0 if (k % 2 == 0) else -100.0) if uid in assess_uids else y)
                    for k, (uid, cov, y) in enumerate(rows)
                ]
            tel = live.observe_event(idx, f"sf-{idx}", "D", rows, False)
            store, dep = live.domain_stores["D"], live.deployed["D"]
            ep_seq.append(store.domain_epoch_id)
            if idx == 2:
                assert tel.support_shifted and not dep.certified_closure and store.active_receipt is None
            elif idx == 3:
                assert not tel.support_shifted and not dep.certified_closure and store.active_receipt is None
                assert f"{prefix}0003" not in pool and routes["D"] == f"{prefix}0002"
                assert dep.dependency_digests == (f"{prefix}0002",)
            elif idx == 4:
                # Subsequent passing batch commits 0003, changing live route/dep 0002 -> 0003 and advancing epoch 2 -> 3!
                assert not tel.support_shifted and dep.certified_closure and live.predict_domain("D", probe_shift)[1]
                assert routes["D"] == f"{prefix}0003" and f"{prefix}0003" in pool
                assert store.domain_epoch_id == dep.domain_epoch_id == 3
        assert ep_seq == [0, 1, 2, 2, 3], f"{arm} failed-shift epoch sequence {ep_seq} != [0, 1, 2, 2, 3]"
        shift_fail_epochs[arm] = ep_seq

    # Ordinary Flat also evicts a concept that a different scarce domain can still reference.
    flat = AdaptiveFlatEngine("AdaptiveFlat_NoPrior", use_prior=False)
    rows = [(f"a{i}", x, 0.0) for i in range(27)]
    flat.observe_event(0, "origin", "A", rows, False)
    old_cid = flat.domain_latest_concept_id["A"]
    flat.observe_event(1, "borrow", "B", [(f"b{i}", x, 0.0) for i in range(6)], False)
    assert flat.deployed["B"].concept_id == old_cid and flat.deployed["B"].dependency_digests == (old_cid,)
    flat.observe_event(2, "replace", "A", [(f"next-{uid}", cov, y) for uid, cov, y in rows], False)
    assert old_cid not in flat.concepts
    borrowed = flat.deployed["B"]
    assert borrowed.concept_id is None or borrowed.concept_id in flat.concepts
    assert all(cid in flat.concepts for cid in borrowed.dependency_digests)
    return {
        "route_change_epochs": route_epochs,
        "failed_assessment_relation_status": failed_relation_status,
        "failed_shift_repeat_epochs": shift_fail_epochs,
    }


def _check_6_quarantine_epoch_and_anti_reuse() -> Dict[str, Any]:
    """Quarantine cold_trial_prediction ban, SPENT_ASSESS & duplicate-certification RuntimeError,
    live routing digest validation, epoch receipt clearing, registered-role revocation guard,
    and cache_reuse non-upgrade."""
    w = build_track_a_lineage(U6_UNIT_G0_SEEDS[5], "P2")
    eng = U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=w.prior_package.to_public())
    # E01 abundant on A1 -> certified, and LIVE routing digest matches receipt!
    eng.observe_event(0, w.events[0].spec.event_id, "A1", w.events[0].rows, True)
    dep_a1 = eng.deployed["A1"]
    assert dep_a1.certified_closure and dep_a1.active_receipt is not None
    live_cid = eng.routing_table.get("A1")
    assert live_cid is not None
    assert dep_a1.active_receipt.routing_digest == eng._routing_digest("A1", live_cid), "Receipt digest != LIVE routing digest!"
    # Mutating routing_table MUST immediately invalidate predict_domain certification!
    saved_route = eng.routing_table["A1"]
    eng.routing_table["A1"] = "tampered_route"
    _, cert_tampered = eng.predict_domain("A1", w.events[0].probes[0].X_probe)
    assert not cert_tampered, "predict_domain failed to reject mutated routing_table!"
    eng.routing_table["A1"] = saved_route

    # E02 cold-start scarce on C1 -> MUST NOT certify, MUST NOT become donor/incumbent
    eng.observe_event(1, w.events[1].spec.event_id, "C1", w.events[1].rows, False)
    dep_c1 = eng.deployed["C1"]
    assert not dep_c1.certified_closure and not dep_c1.can_be_donor and not dep_c1.can_be_incumbent_fallback

    # Anti-adaptive-reuse #1: re-calling consume_fresh_assess_once MUST raise RuntimeError
    raised_consume = False
    try:
        eng.domain_stores["A1"].consume_fresh_assess_once(0)
    except RuntimeError:
        raised_consume = True
    assert raised_consume, "SPENT_ASSESS re-query failed to raise RuntimeError!"

    # Anti-adaptive-reuse #2 (Codex P0-6c): duplicate attempt_certification on same spent UIDs MUST raise RuntimeError!
    s_dup = DomainEvidenceStore("D_dup", 0)
    m_c0 = ModelState((BranchState("00", 0, (OrbitMember((), 0),), (0.0,)),))
    m_c1 = ModelState((BranchState("00", 0, (OrbitMember((), 0),), (0.001,)),))
    never_ingested = tuple(f"absent-{i}" for i in range(9))
    with np.testing.assert_raises(RuntimeError):
        s_dup.attempt_certification(m_c0, np.zeros((9, 4)), np.zeros(9), never_ingested, "rd", (), True)
    raw_dup = [(f"dup_{i:04d}", (0.1 * i, 0.2 * i, 0.3, 0.4), 0.0) for i in range(27)]
    s_dup.ingest_batch(raw_dup, 0)
    s_dup.reserve_next_attempt_m()
    Xv_d, yv_d, uids_d = s_dup.consume_fresh_assess_once(0)
    renamed = tuple(f"renamed-{uid}" for uid in uids_d)
    for X_try, y_try, uids_try in (
        (Xv_d, yv_d, renamed),
        (Xv_d, yv_d, uids_d[::-1]),
        (Xv_d + 1, yv_d, uids_d),
        (Xv_d, yv_d + 1, uids_d),
        (Xv_d, yv_d[:, None], uids_d),
    ):
        with np.testing.assert_raises(RuntimeError):
            s_dup.attempt_certification(m_c0, X_try, y_try, uids_try, "rd", (), True)
    r_d1, _ = s_dup.attempt_certification(m_c0, Xv_d, yv_d, uids_d, "rd", (), True)
    assert r_d1.certified
    for replay_uids in (uids_d, renamed):
        with np.testing.assert_raises(RuntimeError):
            s_dup.attempt_certification(m_c1, Xv_d, yv_d, replay_uids, "rd", (), True)
    assert s_dup.receipt_history == [r_d1] and s_dup.attempt_m == 1

    for transition in ("batch", "epoch"):
        s_stale = DomainEvidenceStore("D_stale", 0)
        s_stale.ingest_batch(raw_dup, 0)
        old_block = s_stale.consume_fresh_assess_once(0)
        if transition == "batch":
            s_stale.ingest_batch([("next-row", (0.1, 0.2, 0.3, 0.4), 0.0)], 1)
        else:
            s_stale.increment_epoch()
        with np.testing.assert_raises(RuntimeError):
            s_stale.attempt_certification(m_c0, *old_block, "rd", (), True)

    repeated_binding = _check_repeated_assessment_binding()

    # Pre-outcome attempt_m (Codex P0-6b): verify attempt_m >= 1 BEFORE evaluate_relation_revocation runs!
    observed_attempt_m: List[int] = []
    orig_eval_rev = eng.prior_registry.evaluate_relation_revocation

    def _spy_eval_rev(*args, **kwargs):
        dom_arg = kwargs["relation"].target_domain_hint if "relation" in kwargs else args[0].target_domain_hint
        observed_attempt_m.append(eng.domain_stores[dom_arg].attempt_m)
        return orig_eval_rev(*args, **kwargs)

    eng.prior_registry.evaluate_relation_revocation = _spy_eval_rev  # type: ignore[method-assign]
    eng.observe_event(9, w.events[9].spec.event_id, "N1", w.events[9].rows, True)
    eng.prior_registry.evaluate_relation_revocation = orig_eval_rev  # type: ignore[method-assign]
    assert observed_attempt_m and all(m >= 1 for m in observed_attempt_m), f"attempt_m not reserved before revocation: {observed_attempt_m}"

    # Epoch clearing & no spurious E06 shift when E05 fails certification (Codex P0-7b)
    w_s = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P2")
    eng_s = U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=w_s.prior_package.to_public())
    eng_s.observe_event(0, w_s.events[0].spec.event_id, "A1", w_s.events[0].rows, True)
    assert eng_s.domain_stores["A1"].active_receipt is not None
    # Corrupt ONLY E05 FRESH_ASSESS labels by +100 so E05 shifts to epoch 1 AND fails certification!
    ps_e5 = DomainEvidenceStore("tmp5", 0)
    _, e5_val, _ = ps_e5.ingest_batch(w_s.events[4].rows, 4)
    e5_val_uids = {r.row_uid for r in e5_val}
    e5_bad_rows = [(u, x, y + 100.0) if u in e5_val_uids else (u, x, y) for u, x, y in w_s.events[4].rows]
    tel_e5 = eng_s.observe_event(4, w_s.events[4].spec.event_id, "A1", e5_bad_rows, True)
    assert tel_e5.support_shifted and not tel_e5.receipt_certified
    assert eng_s.domain_stores["A1"].active_receipt is None, "Stale epoch-0 receipt survived shift to epoch 1!"
    tel_e6 = eng_s.observe_event(5, w_s.events[5].spec.event_id, "A1", w_s.events[5].rows, True)
    assert not tel_e6.support_shifted, "Spurious support shift triggered on E06 against stale epoch-0 receipt!"

    # Registered relation guard & public_max_epoch check (Codex P0-8)
    rng_r = np.random.default_rng(U6_UNIT_G0_SEEDS[5])
    X_g = rng_r.uniform(0.1, 0.7, size=(18, 4))
    X_g[:, 1] = rng_r.uniform(1.1, 1.5, size=18)  # breaks relativistic_ke (type 15) guard on role (0, 1) since |x1| > 0.92!
    y_g = 2.0 * X_g[:, 0] + 0.5
    pkg_g = PriorPackage(
        "guard_test",
        templates=(PriorTemplateSpec("T_rel15", "v1", 15, (0, 1), "D_g", "low", 0, 0, False, "false"),),
        relations=(PriorRelationSpec("rel_g", "T_rel15", "T_rel15", "D_g", "low", 0, False),),
    )
    reg_g = PriorQuarantineRegistry(pkg_g.to_public())
    assert len(reg_g.active_relations_for_domain("D_g", domain_epoch_id=0)) == 1
    assert len(reg_g.active_relations_for_domain("D_g", domain_epoch_id=1)) == 0, "public_max_epoch=0 relation leaked to epoch 1!"
    dic_g = CodingDictionary.build(prior_templates=reg_g.prior_snapshot_entries)
    out_g = propose_for_domain("D_g", 0, X_g, y_g, dic_g, reg_g, EventBudgetTracker(36, 144))
    assert "rel_g" not in out_g.tested_relations and any(r.relation_id == "rel_g" for r in out_g.untested_relations), (
        "Registered relation silently substituted a different role binding!"
    )

    # The Type-15 fit is eligible at proposal time; the deployment advances the epoch
    # before assessment. Repeat the same six covariates so support cannot cause the change.
    X_scope = np.random.default_rng(U6_UNIT_G0_SEEDS[1]).uniform(0.15, 0.65, (6, 4))
    scope_rows = [(f"r0_{i}", tuple(x), 0.0) for i, x in enumerate(X_scope)]
    abundant_rows = [(f"r1_{i}", tuple(X_scope[i % 6]), 2.0) for i in range(27)]
    expired = {}
    for engine_class in (U6TreeEngine, AdaptiveFlatEngine):
        scoped = engine_class("scope", use_prior=True, prior_package=pkg_g.to_public())
        scoped.observe_event(0, "scarce", "D_g", scope_rows, False)
        assert scoped.domain_stores["D_g"].domain_epoch_id == 0
        tel = scoped.observe_event(1, "abundant", "D_g", abundant_rows, False)
        assert not tel.support_shifted and scoped.domain_stores["D_g"].domain_epoch_id == 1
        reg = scoped.prior_registry
        rec = reg.revocation_records["rel_g"]
        assert rec.status == "UNASSESSED" and rec.reason == "relation_scope_expired_at_epoch"
        assert tel.revocation_events == [vars(rec)]
        assert not reg.revoked_relations and not reg.retired_template_scopes
        expired[engine_class.__name__] = rec.status

    # Adding a sibling version v2 eligible at epoch 1 MUST NOT allow the expired v1 fit to revoke!
    t_exp_v1 = PublicPriorTemplateSpec("T_exp", "v1", 15, (0, 1), "D_g", "low", 0, 0)
    t_exp_v2 = PublicPriorTemplateSpec("T_exp", "v2", 0, (), "D_g", "low", 1, None)
    r_exp = PublicPriorRelationSpec("r_exp", "T_exp", "T_exp", "D_g", "low", 0)
    for ord_exp in ((t_exp_v1, t_exp_v2), (t_exp_v2, t_exp_v1)):
        pkg_exp = PublicPriorPackage("exp_sibling_ver", ord_exp, (r_exp,))
        for eng_exp in (
            U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=pkg_exp),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=pkg_exp, matched_revision=False),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=pkg_exp, matched_revision=True),
        ):
            eng_exp.observe_event(0, "scarce", "D_g", scope_rows, False)
            tel_e = eng_exp.observe_event(1, "abundant", "D_g", abundant_rows, False)
            assert not tel_e.support_shifted and eng_exp.domain_stores["D_g"].domain_epoch_id == 1
            rec_e = eng_exp.prior_registry.revocation_records["r_exp"]
            assert rec_e.status == "UNASSESSED" and rec_e.reason == "relation_scope_expired_at_epoch"
            assert not eng_exp.prior_registry.revoked_relations and not eng_exp.prior_registry.retired_template_scopes

    rel = reg_g.relations_by_id["rel_g"]
    direct = reg_g.evaluate_relation_revocation(
        rel, 1, "OK", m_c0, 60, m_c1, 10, X_scope, np.ones(6), X_scope, np.ones(6), 1,
    )
    assert (direct.status, direct.reason) == ("UNASSESSED", "relation_scope_expired_at_epoch")
    assert not reg_g.revoked_relations and not reg_g.retired_template_scopes

    # Uncertified incumbent on C1 remains uncertified on repeat scarce observation
    raw_c1_2 = [(f"c1_extra_{i}", x, y) for i, (_, x, y) in enumerate(w.events[1].rows)]
    eng.observe_event(2, "C1_repeat_scarce", "C1", raw_c1_2, False)
    assert not eng.deployed["C1"].certified_closure

    # Scoped template retirement persistence across epoch changes + strict scope/domain isolation (U6-R6-P1-01)
    t_high = PublicPriorTemplateSpec("T_sc", "v1", 8, (0, 1), "D_sc", "high", 0, None)
    t_low = PublicPriorTemplateSpec("T_sc", "v1", 8, (0, 1), "D_sc", "low", 0, None)
    r_sc = PublicPriorRelationSpec("r_sc", "T_sc", "T_sc", "D_sc", "high", 0)
    reg_sc = PriorQuarantineRegistry(PublicPriorPackage("fixture", (t_high,), (r_sc,)))
    reg_sc.revoked_relations.add("r_sc")
    reg_sc.retire_template_scoped("T_sc", "D_sc", "high")
    for ep_check in (0, 1, 2, 3, 5):
        assert reg_sc.is_template_retired("T_sc", "D_sc", "high")
        assert not reg_sc.is_template_publicly_applicable(t_high, "D_sc", ep_check)
        assert not reg_sc.is_relation_publicly_applicable(r_sc, "D_sc", ep_check)
    # Different registered scope ('low') or different domain ('D_other') remains applicable (NOT a global ban!)
    assert not reg_sc.is_template_retired("T_sc", "D_sc", "low")
    assert reg_sc.is_template_publicly_applicable(t_low, "D_sc", 3)
    assert not reg_sc.is_template_retired("T_sc", "D_other", "high")
    assert reg_sc.is_template_publicly_applicable(t_high, "D_other", 3)
    # Ledger matches retired scope strictly by (template_id, domain_id, scope_guard_digest(registered_scope))
    truth_sc = PriorPackage(
        "truth_sc",
        templates=(
            PriorTemplateSpec("T_sc", "v1", 8, (0, 1), "D_sc", "low", 0, 0, True, "limiting_scope"),
            PriorTemplateSpec("T_sc_other", "v1", 8, (0, 1), "D_other", "high", 0, None, True, "exact"),
        ),
        relations=(),
    )
    assert evaluate_prior_ledger(reg_sc, truth_sc)["valid_prior_destroyed"] == 0
    reg_sc.retire_template_scoped("T_sc", "D_sc", "low")
    assert evaluate_prior_ledger(reg_sc, truth_sc)["valid_limiting_destroyed"] == 1

    # Multi-version same template_id ('low' vs 'high') MUST stay order-independent for relations & ledger!
    t_mv_low = PublicPriorTemplateSpec("T_mv", "v1", 8, (0, 1), "D_mv", "low", 0, None)
    t_mv_high = PublicPriorTemplateSpec("T_mv", "v2", 9, (0, 1), "D_mv", "high", 0, None)
    r_mv_low = PublicPriorRelationSpec("r_mv_low", "T_mv", "T_mv", "D_mv", "low", 0)
    r_mv_high = PublicPriorRelationSpec("r_mv_high", "T_mv", "T_mv", "D_mv", "high", 0)
    X_mv = np.random.default_rng(U6_UNIT_G0_SEEDS[10]).uniform(-1.5, 1.5, size=(18, 4))
    y_mv = 1.5 * X_mv[:, 0] * X_mv[:, 1] + 0.2
    for order_mv in ((t_mv_low, t_mv_high), (t_mv_high, t_mv_low)):
        reg_mv = PriorQuarantineRegistry(PublicPriorPackage("mv_pkg", order_mv, (r_mv_low, r_mv_high)))
        reg_mv.revoked_relations.add("r_mv_high")
        reg_mv.retire_template_scoped("T_mv", "D_mv", "high")
        assert not reg_mv.is_relation_publicly_applicable(r_mv_high, "D_mv", 1)
        assert reg_mv.is_relation_publicly_applicable(r_mv_low, "D_mv", 1)
        dic_mv = CodingDictionary.build(prior_templates=reg_mv.prior_snapshot_entries)
        out_mv = propose_for_domain("D_mv", 1, X_mv, y_mv, dic_mv, reg_mv, EventBudgetTracker(36, 144))
        assert "r_mv_low" in out_mv.tested_relations and "r_mv_high" not in out_mv.tested_relations

    # Public smoke world 30450000 P3: G_0 retired on E05 (A1, 'high') stays retired at E06 (epoch 2),
    # and G_1 retired on E04 (B1, 'high') stays retired at E14 (epoch >= 1), across all 3 WithPrior arms!
    w_p3_smoke = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P3")
    p3_retirement_persisted: Dict[str, Dict[str, Any]] = {}
    for arm_p3 in ("U6_Tree_WithPrior", "AdaptiveFlat_WithPrior", "AdaptiveFlat_WithPrior_MatchedRevision"):
        eng_p3 = make_u6_engine(arm_p3, w_p3_smoke)
        g0_spec = eng_p3.prior_registry.templates_by_id["G_0"]
        g1_spec = eng_p3.prior_registry.templates_by_id["G_1"]
        a1_e05_ep = a1_e06_ep = b1_e04_ep = b1_e14_ep = -1
        for ev in w_p3_smoke.events:
            eng_p3.observe_event(
                ev.event_idx, ev.spec.event_id, ev.spec.target_domain, ev.rows,
                ev.spec.allow_active_queries, w_p3_smoke.query_oracle if ev.spec.allow_active_queries else None,
            )
            if ev.spec.event_id == "E04_B1_protected_abundant":
                b1_e04_ep = eng_p3.domain_stores["B1"].domain_epoch_id
                assert eng_p3.prior_registry.is_template_retired("G_1", "B1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g1_spec, "B1", b1_e04_ep)
            elif ev.spec.event_id == "E05_A1_high_aufhebung":
                a1_e05_ep = eng_p3.domain_stores["A1"].domain_epoch_id
                assert eng_p3.prior_registry.is_template_retired("G_0", "A1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g0_spec, "A1", a1_e05_ep)
            elif ev.spec.event_id == "E06_A1_high_confirm":
                a1_e06_ep = eng_p3.domain_stores["A1"].domain_epoch_id
                assert a1_e06_ep > a1_e05_ep, f"{arm_p3}: expected A1 epoch advance E05({a1_e05_ep}) -> E06({a1_e06_ep})"
                assert eng_p3.prior_registry.is_template_retired("G_0", "A1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g0_spec, "A1", a1_e06_ep)
                assert eng_p3.prior_registry.is_template_publicly_applicable(g0_spec, "C1", a1_e06_ep)
            elif ev.spec.event_id == "E14_terminal_check":
                b1_e14_ep = eng_p3.domain_stores["B1"].domain_epoch_id
                assert b1_e14_ep > b1_e04_ep, f"{arm_p3}: expected B1 epoch advance E04({b1_e04_ep}) -> E14({b1_e14_ep})"
                assert eng_p3.prior_registry.is_template_retired("G_1", "B1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g1_spec, "B1", b1_e14_ep)
                assert eng_p3.prior_registry.is_template_publicly_applicable(g1_spec, "C1", b1_e14_ep)
        assert a1_e05_ep >= 0 and a1_e06_ep > a1_e05_ep and b1_e04_ep >= 0 and b1_e14_ep > b1_e04_ep
        assert ("G_0", "A1", scope_guard_digest("high")) in eng_p3.prior_registry.retired_template_scopes
        assert ("G_1", "B1", scope_guard_digest("high")) in eng_p3.prior_registry.retired_template_scopes
        p3_retirement_persisted[arm_p3] = {
            "A1_epochs": [a1_e05_ep, a1_e06_ep],
            "B1_epochs": [b1_e04_ep, b1_e14_ep],
        }

    return {
        "passed": True,
        "spent_assess_blocked": True,
        "duplicate_cert_blocked": True,
        "only_consumed_assess_block_authorized": True,
        "pre_outcome_attempt_m_verified": True,
        "live_routing_digest_verified": True,
        "epoch_shift_invalidated": True,
        **repeated_binding,
        "registered_relation_guard_enforced": True,
        "post_transition_relation_status": expired,
        "scoped_retirement_persists_across_epochs": True,
        "p3_smoke_retirement_persistence": p3_retirement_persisted,
    }


def _check_7_bit_level_kraft_codec_and_rejections() -> Dict[str, Any]:
    """Bit-exact round-trip across all 23 types, guards, orbits, swaps, guarded singleton NaN,
    raw malformed bitstream rejections (including raw duplicate orbit & raw missing fallback), & Kraft prefix-freeness."""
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
    for spec in U6_CATALOG_TYPES:
        roles = () if spec.arity == "0" else ((0,) if spec.arity == "1" else ((0, 1) if spec.arity in ("2u", "2o") else (0, 1, 2)))
        theta = tuple(p.quantize_value(p.mid) for p in spec.params)
        m = ModelState(branches=(BranchState("00", spec.type_id, (OrbitMember(roles, 0),), theta),))
        m_dec, bits, l_pf, _ = wire_roundtrip(m, d_full)
        assert l_pf == spec.fresh_singleton_bits, f"{spec.name}: {l_pf} != {spec.fresh_singleton_bits}"
        assert m_dec == m
        codewords.append(bits)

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

    # Guarded singleton MUST NOT predict outside its guard (Codex P1-1 regression)
    m_gs = ModelState((BranchState("00", 0, (OrbitMember((), 0),), (2.0,), (GuardClause.from_float(0, True, 5.0),)),))
    m_gs_dec, _, _, _ = wire_roundtrip(m_gs, d_full)
    p_gs = predict_decoded_model(m_gs_dec, np.array([[0.0, 0.0, 0.0, 0.0], [6.0, 0.0, 0.0, 0.0]]))
    assert math.isnan(float(p_gs[0])) and float(p_gs[1]) == 2.0, f"Guarded singleton predicted outside guard: {p_gs}"

    # Canonical zero-centered symmetric negation bit-exactness
    spec11 = CATALOG_BY_ID[11]
    for v in (0.35, -0.35, 0.0, 1.999, -1.999):
        q_pos = spec11.params[0].quantize_index(v)
        q_neg = spec11.params[0].quantize_index(-v)
        assert spec11.params[0].decode_index(q_pos) == -spec11.params[0].decode_index(q_neg)

    # Prefix-free non-overlap across all collected codewords
    for i, a in enumerate(codewords):
        for j, b in enumerate(codewords):
            if i != j:
                assert not a.startswith(b), f"Prefix collision between codeword {i} and {j}"

    # Raw malformed-wire rejections directly at decode_bits level (including raw duplicate orbit & raw missing fallback!)
    # Raw duplicate orbit for type 8 (2u): n_b=1('1') + has_guard=0('0') + tag='00' + type=8('01000') +
    # is_orbit=1('1') + |O|=2('010') + entry1=(role=0 '000', swap=0 '0') + entry2=(role=0 '000', swap=0 '0') + 2x14b params
    raw_dup_orbit = "1" + "0" + "00" + "01000" + "1" + "010" + "0000" + "0000" + ("0" * 28)
    # Raw multi-branch missing universal fallback: n_b=2('010') + 2 guarded const branches
    guarded_const_body = "1" + "1" + "00" + "1" + format(1500, "011b") + "00" + "00000" + "0" + format(10000, "015b")
    raw_no_fallback = "010" + guarded_const_body + guarded_const_body

    bad_cases = [
        ("reserved_tag_11", "1" + "0" + "11" + "00000"),
        ("illegal_type_25", "1" + "0" + "00" + "11001" + "0"),
        ("empty_I_active_tag_01", encode_bits(ModelState((BranchState("01", 1, (OrbitMember((0,), 0),), (1.5, -0.25), (), 0, False),)), d_full)),
        ("empty_I_prior_tag_10", encode_bits(ModelState((BranchState("10", 9, (OrbitMember((0, 1), 0),), (1.0, 2.0, 0.0), (), 0, True),)), d_full)),
        ("trailing_bit", codewords[0] + "0"),
        ("raw_duplicate_orbit", raw_dup_orbit),
        ("raw_missing_fallback", raw_no_fallback),
    ]
    for label, bad_bits in bad_cases:
        dic = d_empty if label.startswith("empty_") else d_full
        rejected = False
        try:
            decode_bits(bad_bits, dic)
        except ValueError:
            rejected = True
        assert rejected, f"Malformed wire '{label}' was NOT rejected by decode_bits!"

    # Also verify encode_bits rejects missing fallback
    no_fallback_enc_rejected = False
    try:
        encode_bits(
            ModelState((
                BranchState("00", 0, (OrbitMember((), 0),), (1.0,), (g_clause,)),
                BranchState("00", 0, (OrbitMember((), 0),), (2.0,), (g_clause,)),
            )),
            d_full,
        )
    except ValueError:
        no_fallback_enc_rejected = True
    assert no_fallback_enc_rejected

    return {
        "passed": True,
        "n_codewords_prefix_free_checked": len(codewords),
        "rejections_verified": len(bad_cases) + 1,
        "guarded_singleton_nan_verified": True,
    }


def _check_8_seed_and_digest_disjointness_vs_u4_u5() -> Dict[str, Any]:
    """Zero overlap of all U6 seeds and manifest digests against U4 reserved ranges and sealed U5."""
    from hegel_machine.u5 import u5_manifest as u5m
    from hegel_machine.u6 import u6_manifest as u6m

    u6_sets = {
        "smoke": {U6_SMOKE_TRACK_A_SEED, U6_SMOKE_TRACK_B_SEED},
        "calib": set(U6_CALIB_TIER1_SEEDS),
        "unit_g0": set(U6_UNIT_G0_SEEDS),
        "dev": set(U6_DEV_SEEDS),
        "conf_a": set(U6_CONF_TRACK_A_SEEDS),
        "conf_b": set(U6_CONF_TRACK_B_SEEDS),
    }
    names = list(u6_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            inter = u6_sets[names[i]] & u6_sets[names[j]]
            assert not inter, f"U6 internal seed overlap {names[i]} vs {names[j]}: {inter}"
    all_u6 = set().union(*u6_sets.values())

    for s in all_u6:
        for lo, hi in U4_RESERVED_SEED_RANGES:
            assert not (lo <= s <= hi), f"U6 seed {s} overlaps U4 range [{lo}, {hi}]"

    def integer_leaves(value):
        if type(value) is int:
            yield value
        elif isinstance(value, dict):
            for key, item in value.items():
                yield from integer_leaves(key)
                yield from integer_leaves(item)
        elif isinstance(value, (list, tuple, set, frozenset)):
            for item in value:
                yield from integer_leaves(item)

    u5_seeds = set(U5_RESERVED_SEEDS_SAMPLE)
    for name, value in vars(u5m).items():
        if not name.startswith("__"):
            u5_seeds.update(integer_leaves(value))
    # Each suite declares a base/stride/count rather than listing its lineage seeds.
    for suite in u5m.U5_SUITE_SEEDS.values():
        u5_seeds.update(suite["base_seed"] + i * suite["stride"] for i in range(suite["n_lineages"]))
    assert len(u5_seeds) >= 32, f"Expected sealed U5 seeds, found only {len(u5_seeds)}"
    assert not (all_u6 & u5_seeds), f"U6 overlaps U5 seeds: {all_u6 & u5_seeds}"

    # U4's sealed world spec owns its suite definitions. U5 exposes a canonical manifest hash.
    u6_dig = manifest_sha256()
    u4_spec_dig = hashlib.sha256((PROJECT_ROOT / "scripts/u4_benchmark_worlds.py").read_bytes()).hexdigest()
    u5_canonical_dig = u5m.manifest_sha256()
    assert u6_dig != u4_spec_dig, "U6 manifest collides with sealed U4 world specification"
    assert u6_dig != u5_canonical_dig, "U6 manifest collides with canonical U5 manifest"
    u5_src_dig = hashlib.sha256(Path(u5m.__file__).read_bytes()).hexdigest()
    assert u6_dig != u5_src_dig
    md = manifest_dict()
    assert len(md["track_a_events"]) == 14 and md["track_a_events"][0]["batch_size"] == 27
    assert len(md["track_a_gen_specs"]) == 15 and len(md["track_b_gen_specs"]) == 6
    assert len(md["seeds"]["unit_g0"]) == 100
    md_mut = json.loads(json.dumps(md))
    md_mut["track_a_events"][0]["batch_size"] = 6
    mut_dig = hashlib.sha256(json.dumps(md_mut, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert mut_dig != u6_dig, "manifest_sha256 insensitive to event batch_size!"

    # Change runtime inputs independently of their descriptive decimal strings.
    gen = u6m.TRACK_A_GEN_SPECS[8]
    narrower = replace(gen, high_box=((-1.0, 1.0),) + gen.high_box[1:])
    with patch.dict(u6m.TRACK_A_GEN_SPECS, {8: narrower}):
        assert manifest_sha256() != u6_dig, "manifest_sha256 insensitive to numeric high_box"
    with patch.object(u6m, "U6_GUARD_STEP", 2 * u6m.U6_GUARD_STEP):
        assert manifest_sha256() != u6_dig, "manifest_sha256 insensitive to U6_GUARD_STEP"
    assert manifest_sha256() == u6_dig

    return {
        "passed": True,
        "u6_total_unique_seeds": len(all_u6),
        "u5_checked_seeds": len(u5_seeds),
        "u5_manifest_imported": True,
        "u5_canonical_manifest_sha256": u5_canonical_dig,
        "u4_world_spec_sha256": u4_spec_dig,
        "manifest_digest_field_sensitive": True,
    }


def _check_9_correspondence_and_certified_false_prior_enclosures() -> Dict[str, Any]:
    """Verify 23/179 catalog, exact directed sqrt & 40-digit negation/abs/sq/tanh enclosures,
    sup_{S_low} <= 0.042 for all 12 coupled pairs, ALL 15 Stage-2 proofs >= 0.3128, TB5 exact
    rational fixture, sum_rational_pair Path 1B fixture, and registered scopes."""
    assert len(U6_CATALOG_TYPES) == 23
    assert len(enumerate_all_179_primitives()) == 179

    # 1. Exact directed sqrt, downward float sqrt, relke_factor_div, 40-digit negation/sq, & negative exact-binary tanh (P0-1, P0-2)
    sq2 = DIV(Decimal(2)).sqrt()
    assert Fraction(sq2.lo) ** 2 <= Fraction(2) <= Fraction(sq2.hi) ** 2 and sq2.lo < sq2.hi
    d_nines = Decimal("3." + "9" * 39)
    f_nines = downward_sqrt_to_float(d_nines)
    assert Fraction(f_nines) ** 2 <= Fraction(d_nines) and f_nines < 2.0
    rk088 = relke_factor_div(DIV(Decimal("0.088")))
    x088 = Fraction(Decimal("0.088"))
    assert (Fraction(rk088.hi) + 1) ** 2 * (1 - x088 ** 2) >= Fraction(1)
    assert (Fraction(rk088.lo) + 1) ** 2 * (1 - x088 ** 2) <= Fraction(1)

    d40 = Decimal("0.0741234567890123456789012345678901234567")
    d40_neg = Decimal("-0.0741234567890123456789012345678901234567")
    neg_iv = -DIV(d40)
    assert neg_iv.lo == d40_neg and neg_iv.hi == d40_neg and neg_iv.lo.copy_negate() == d40
    sq_neg_iv = DIV(Decimal("-0.0741234567890123456789012345648901234567"), Decimal("0.070")).sq()
    assert Fraction(sq_neg_iv.hi) >= Fraction(Decimal("-0.0741234567890123456789012345648901234567")) ** 2

    # Host-libm trap check: BOTH +0.074 decimal AND exact-binary -0.074 float64 strictly enclosed!
    t074 = tanh_point_div(Decimal("0.074"))
    s, term = Fraction(0), Fraction(1)
    y = Fraction(148, 1000)
    for k in range(35):
        s += term
        term = term * y / (k + 1)
    el, eh = s, s + term / (1 - y / 36)
    th_lo, th_hi = (el - 1) / (el + 1), (eh - 1) / (eh + 1)
    assert Fraction(t074.lo) <= th_lo and Fraction(t074.hi) >= th_hi

    t_neg_bin = tanh_div(DIV.from_float_exact(-0.074))
    y_bin = 2 * Fraction(0.074)
    sb, tb = Fraction(0), Fraction(1)
    for k in range(35):
        sb += tb
        tb = tb * y_bin / (k + 1)
    elb, ehb = sb, sb + tb / (1 - y_bin / 36)
    th_neg_lo, th_neg_hi = -((ehb - 1) / (ehb + 1)), -((elb - 1) / (elb + 1))
    assert Fraction(t_neg_bin.lo) <= th_neg_lo and Fraction(t_neg_bin.hi) >= th_neg_hi, "Negative binary tanh_div failed enclosure!"

    # 2. Check sup_{S_low} <= 0.042 for ALL 6 Track-A + ALL 6 Track-B coupled pairs
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[9])
    sup_low_report: Dict[str, float] = {}
    all_coupled = [(TRACK_A_GEN_SPECS[tid].coupled_id, TRACK_A_GEN_SPECS[tid]) for tid in TRACK_A_COUPLED_TYPE_IDS] + [
        (tb_id, TRACK_B_GEN_SPECS[tb_id]) for tb_id in sorted(TRACK_B_GEN_SPECS.keys())
    ]
    for cid, spec in all_coupled:
        assert spec.low_box is not None and spec.low_type_id is not None and spec.low_active_role_pos is not None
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

    # 3. Verify ALL 15 Table C.2b uniform Stage-2 proofs >= 0.3128 frozen floor (Codex P1-6)
    s2 = verify_all_15_stage2_uniform_bounds()
    assert len(s2) == 15
    for tid_s2, cr in s2.items():
        assert cr.certified_pass and cr.rmse_lo_float >= 0.3128, f"Stage-2 type {tid_s2} below 0.3128: {cr.rmse_lo_float}"

    # 4. Mandatory Fixture A: TB5(0.21, 0.70) vs Duffing (REJECTED) & Bilinear (ACCEPTED)
    r_duff = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 13)
    r_bil = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 8)
    assert not r_duff.certified_pass and r_duff.exact_res2_frac == Fraction(233006427225859, 4748703500000000)
    assert r_bil.certified_pass and r_bil.exact_res2_frac == Fraction(299239129, 234375000)

    # 5. Mandatory Fixture B: sum_rational_pair(1.3, 0.5, 1.3, 0.5) vs bilinear
    true_opt_rat = 1.1558762598074115
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    g0, g1 = np.meshgrid(2.0 * gl_x, 2.0 * gl_x, indexing="ij")
    wg = np.outer(0.5 * gl_w, 0.5 * gl_w).ravel()
    y_gl = (1.3 * g0.ravel()) / (0.5 + np.abs(g0.ravel())) + (1.3 * g1.ravel()) / (0.5 + np.abs(g1.ravel()))
    raw_gl16 = float(math.sqrt(float(np.sum(wg * y_gl * y_gl))))
    assert raw_gl16 > true_opt_rat

    r_rat = certify_stage1(12, [1.3, 0.5, 1.3, 0.5], [("-2.0", "2.0"), ("-2.0", "2.0")], 8, n_cells_2d=32)
    assert r_rat.certified_pass
    assert 0.301 <= r_rat.rmse_lo_float <= true_opt_rat

    # 6. Registered high-support scope preservation on P3 A1[S_high]
    w_p3 = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P3")
    reg_p3 = PriorQuarantineRegistry(w_p3.prior_package.to_public())
    assert len(reg_p3.active_relations_for_domain("A1", domain_epoch_id=0)) == 0
    assert len(reg_p3.active_relations_for_domain("A1", domain_epoch_id=1)) == 1
    assert evaluate_prior_ledger(reg_p3, w_p3.prior_package)["valid_prior_total"] == 0

    return {
        "passed": True,
        "directed_sqrt_and_neg_tanh_verified": True,
        "sup_low_all_12": sup_low_report,
        "stage2_min_rmse_lo": min(cr.rmse_lo_float for cr in s2.values()),
        "tb5_duffing_exact_rmse_lo": r_duff.rmse_lo_float,
        "tb5_bilinear_exact_rmse_lo": r_bil.rmse_lo_float,
        "sum_rational_pair_raw_gl16_overestimate": raw_gl16,
        "sum_rational_pair_cert_rmse_lo": r_rat.rmse_lo_float,
    }


def _check_10_zero_magic_constants_static_audit() -> Dict[str, Any]:
    """Static AST/source audit + sanitized learner interface + committed git history check
    against ALL sealed Paper-1 U4 and Paper-2 U5 paths."""
    u6_dir = SRC_DIR / "hegel_machine" / "u6"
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

    # Zero C-libm transcendental calls in u6_interval_cert.py
    cert_src = (u6_dir / "u6_interval_cert.py").read_text(encoding="utf-8")
    cert_tree = ast.parse(cert_src, filename="u6_interval_cert.py")
    forbidden_math = {"exp", "tanh", "sin", "cos", "sqrt", "log", "asin", "atanh"}
    for node in ast.walk(cert_tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
            assert node.attr not in forbidden_math, f"Forbidden C-libm call math.{node.attr} in u6_interval_cert.py!"

    # Sanitized learner boundary verification (Codex P0-9 regression): ZERO truth/cert/regime fields in learner!
    w_p2 = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P2")
    eng_p2 = make_u6_engine("U6_Tree_WithPrior", w_p2)
    assert isinstance(eng_p2.prior_registry.package, PublicPriorPackage)
    assert "P2" not in eng_p2.prior_registry.package.package_id
    for tmpl in eng_p2.prior_registry.templates_by_id.values():
        assert not hasattr(tmpl, "truth_is_valid_on_registered_scope")
        assert not hasattr(tmpl, "truth_validity_kind")
    for rel in eng_p2.prior_registry.relations_by_id.values():
        assert not hasattr(rel, "truth_is_valid")
        assert not hasattr(rel, "certified_false_rmse_lo")
        assert not hasattr(rel, "certified_false_method")

    # Committed history + worktree isolation check against ALL sealed U4 & U5 paths (Codex P1-5)
    sealed_prefixes = (
        "Hegel Machine/src/hegel_machine/u5/",
        "Hegel Machine/tests/test_u5_",
        "Hegel Machine/scripts/run_u5_",
        "Hegel Machine/src/hegel_machine/u4/",
        "Hegel Machine/tests/test_u4_",
        "Hegel Machine/src/hegel_machine/m11_",
        "Hegel Machine/src/hegel_machine/m12_",
        "Hegel Machine/workflow/03_diagnosis/batch_001",
        "Hegel Machine/workflow/03_diagnosis/batch_002",
        "Hegel Machine/workflow/03_diagnosis/batch_003",
        "Hegel Machine/workflow/03_diagnosis/batch_004",
        "Hegel Machine/workflow/03_diagnosis/batch_005",
        "Hegel Machine/workflow/03_diagnosis/batch_006",
        "Hegel Machine/workflow/03_diagnosis/batch_007",
        "Hegel Machine/workflow/03_diagnosis/batch_008",
    )
    diff_res = subprocess.run(
        ["git", "diff", "--name-only", "a65d8c169d54cc5b374e5e4851f09008aae8b133..HEAD"],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True,
    )
    stat_res = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True,
    )
    changed_paths = [p.strip() for p in diff_res.stdout.splitlines() if p.strip()]
    changed_paths += [line[3:].strip() for line in stat_res.stdout.splitlines() if len(line) > 3]
    for cp in changed_paths:
        for pref in sealed_prefixes:
            assert not cp.startswith(pref), f"Sealed U4/U5 path modified: {cp}"

    return {
        "passed": True,
        "audited_learner_files": learner_files,
        "interval_cert_zero_libm": True,
        "learner_prior_interface_sanitized": True,
        "committed_history_u4_u5_clean": True,
    }


def _check_11_revocation_truncation_and_cert_controls() -> Dict[str, Any]:
    """Identical predictor never revokes under 12% outliers; false relation revokes cleanly;
    genuine _BudgetExceeded OPT_TRUNCATED, genuine L-BFGS-B res.success=False OPT_TRUNCATED,
    and genuine OPT_FAILED all stay UNASSESSED in evaluate_relation_revocation; CP controls."""
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[11])
    X_tr = rng.uniform(-1.7, 1.7, size=(18, 4))
    X_val = rng.uniform(-1.7, 1.7, size=(9, 4))
    y_tr_clean = 1.8 * X_tr[:, 0] * X_tr[:, 1] + 0.5
    y_val_clean = 1.8 * X_val[:, 0] * X_val[:, 1] + 0.5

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
            PriorTemplateSpec("T_nl", "v1", 10, (0, 1), "D", "high", 0, None, False, "false"),
        ),
        relations=(
            PriorRelationSpec("r_same", "T_same", "T_same", "D", "high", 0, True),
            PriorRelationSpec("r_wrong", "T_same", "T_wrong", "D", "high", 0, False),
            PriorRelationSpec("r_nl", "T_same", "T_nl", "D", "high", 0, False),
        ),
    )
    pub_pkg = pkg.to_public()
    reg = PriorQuarantineRegistry(pub_pkg)
    dic = CodingDictionary.build(prior_templates=reg.prior_snapshot_entries)

    fit_w = fit_template_surrogate_and_decode(8, (0, 1), (OrbitMember((0, 1), 0),), False, "00", None, dic, X_tr, y_tr)
    assert fit_w.status == "OK" and fit_w.model is not None and fit_w.candidate_evals_charged >= 1

    # (a) Identical predictor under 12% outliers NEVER revokes
    rec_same = reg.evaluate_relation_revocation(
        pub_pkg.relations[0], 0, "OK", fit_w.model, fit_w.l_pf_bits + 20, fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0
    )
    assert rec_same.status == "KEPT"

    # (b) Falsified relation revokes cleanly
    fit_wrong = fit_template_surrogate_and_decode(9, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 2, dic, X_tr, y_tr)
    assert fit_wrong.status == "OK" and fit_wrong.model is not None
    rec_wrong = reg.evaluate_relation_revocation(
        pub_pkg.relations[1], 0, "OK", fit_wrong.model, fit_wrong.l_pf_bits, fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0
    )
    assert rec_wrong.status == "REVOKED"

    # (c1) Genuine _BudgetExceeded OPT_TRUNCATED passed into evaluate_relation_revocation -> UNASSESSED (Codex P1-6)
    fit_trunc_budget = fit_template_surrogate_and_decode(
        10, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 0, dic, X_tr, y_tr, max_fg_evals_override=2
    )
    assert fit_trunc_budget.surrogate_fg_evals <= 2 and fit_trunc_budget.status == "OPT_TRUNCATED"
    reg_b = PriorQuarantineRegistry(pub_pkg)
    rec_b = reg_b.evaluate_relation_revocation(
        pub_pkg.relations[2], 0, fit_trunc_budget.status, fit_trunc_budget.model, fit_trunc_budget.l_pf_bits,
        fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0,
    )
    assert rec_b.status == "UNASSESSED"

    # (c2) Genuine SciPy L-BFGS-B non-convergent exit (res.success=False via max_iter_override=1, NO budget hit!) -> UNASSESSED
    fit_trunc_maxit = fit_template_surrogate_and_decode(
        10, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 0, dic, X_tr, y_tr, max_iter_override=1
    )
    assert fit_trunc_maxit.status == "OPT_TRUNCATED" and fit_trunc_maxit.surrogate_fg_evals < 60
    reg_m = PriorQuarantineRegistry(pub_pkg)
    rec_m = reg_m.evaluate_relation_revocation(
        pub_pkg.relations[2], 0, fit_trunc_maxit.status, fit_trunc_maxit.model, fit_trunc_maxit.l_pf_bits,
        fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0,
    )
    assert rec_m.status == "UNASSESSED"

    # A one-step line search exercises the optimizer's abnormal-exit path on this finite fit.
    fit_abn = fit_template_surrogate_and_decode(
        10, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 0, dic, X_tr, y_tr, max_ls_override=1
    )
    assert "ABNORMAL" in fit_abn.last_optimizer_message.upper(), fit_abn.last_optimizer_message
    assert fit_abn.status == "OPT_TRUNCATED"
    reg_abn = PriorQuarantineRegistry(pub_pkg)
    rec_abn = reg_abn.evaluate_relation_revocation(
        pub_pkg.relations[2], 0, fit_abn.status, fit_abn.model, fit_abn.l_pf_bits,
        fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0,
    )
    assert rec_abn.status == "UNASSESSED"

    # Genuine OPT_FAILED (non-finite target) passed into evaluate_relation_revocation -> UNASSESSED
    fit_failed = fit_template_surrogate_and_decode(
        10, (0, 1), (OrbitMember((0, 1), 0),), False, "10", 0, dic, X_tr, np.full(18, np.nan)
    )
    assert fit_failed.status == "OPT_FAILED" and fit_failed.model is None
    reg_f = PriorQuarantineRegistry(pub_pkg)
    rec_f = reg_f.evaluate_relation_revocation(
        pub_pkg.relations[2], 0, fit_failed.status, fit_failed.model, fit_failed.l_pf_bits,
        fit_w.model, fit_w.l_pf_bits, X_tr, y_tr, X_val, y_val, 0,
    )
    assert rec_f.status == "UNASSESSED"

    # (d) U6-R1-P0-01 point-mass counterexample & monotone attempt_m operating points
    y_pm = np.array([0.0] * 8 + [4.0 * U6_TOL], dtype=np.float64)
    ce_pm = evaluate_holdout_certification(y_pm, np.zeros(9), attempt_m=1)
    assert abs(ce_pm.p_lcb - 0.517503) < 1e-5 and ce_pm.formal_cp_pass
    expected_9_9 = {1: 0.663733, 2: 0.587462, 3: 0.543916, 4: 0.513904, 5: 0.491266}
    for m, exp_v in expected_9_9.items():
        assert abs(clopper_pearson_lcb(9, 9, attempt_m=m) - exp_v) < 1e-5
    ce_m5 = evaluate_holdout_certification(np.zeros(9), np.zeros(9), attempt_m=5)
    assert not ce_m5.certified and not ce_m5.formal_cp_pass

    return {
        "passed": True,
        "cp_m5_lcb": ce_m5.p_lcb,
        "trunc_fg_used": fit_trunc_budget.surrogate_fg_evals,
        "genuine_maxiter_trunc_fg_used": fit_trunc_maxit.surrogate_fg_evals,
        "abnormal_optimizer_message": fit_abn.last_optimizer_message,
        "abnormal_revocation_status": rec_abn.status,
        "opt_failed_unassessed": True,
    }


def _check_12_synthetic_gate_evaluator_fixtures() -> Dict[str, Any]:
    """Check the frozen verdicts and fail-closed contracts of both evaluators."""
    from hegel_machine.u6.u6_gate_evaluator import evaluate_track_b_secondary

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

    # 5. FAIL on effect floor miss & revocation miss
    p_fl = _make_payload()
    p_fl["contrasts"]["P1_delta_prior_overall"] = [0.015 + 0.001 * ((i % 5) - 2) for i in range(n)]
    assert evaluate_track_a_gates(p_fl)["verdict"] == "FAIL"
    assert evaluate_track_a_gates(_make_payload(p2_false_rel_revoked=50, p2_false_rel_total=64))["verdict"] == "FAIL"

    # 6. INCONCLUSIVE / NO_ESCALATION + H_claim=False
    p_inc = _make_payload()
    p_inc["contrasts"]["P4_delta_arch_overall"] = [0.005 + 0.03 * (1 if i % 2 == 0 else -1) for i in range(n)]
    p_inc["contrasts"]["Hier_P2_E05"] = [0.001 + 0.03 * (1 if i % 2 == 0 else -1) for i in range(n)]
    r_inc = evaluate_track_a_gates(p_inc)
    assert r_inc["verdict"] == "INCONCLUSIVE / NO_ESCALATION" and r_inc["family3_hierarchy_claim"]["H_claim"] is False

    # 7. Joint IUT PASS vs Family-1 Holm non-significance
    p_iut = _make_payload()
    half_alt = [0.030 + 0.0754 * (1 if i % 2 == 0 else -1) for i in range(n)]
    for k in (
        "P1_delta_prior_overall", "P1_delta_arch_overall", "P1_delta_prior_cold_start",
        "P2_delta_prior_overall", "P2_delta_arch_overall", "P2_delta_arch_E05_sibling",
        "P4_delta_prior_overall", "P4_delta_arch_overall",
    ):
        p_iut["contrasts"][k] = list(half_alt)
    r_iut = evaluate_track_a_gates(p_iut)
    assert r_iut["verdict"] == "PASS" and len(r_iut["family1_standalone_holm_significant"]) == 0

    # 8. Fail-closed negatives (Codex P0-11): n=2, missing Gamma, relaxed max_affected_runs=3, missing P3 cell!
    p_short = _make_payload()
    for k in list(p_short["contrasts"].keys()):
        p_short["contrasts"][k] = p_short["contrasts"][k][:2]
    assert evaluate_track_a_gates(p_short)["verdict"] == "FAIL"

    p_no_gam = _make_payload()
    del p_no_gam["contrasts"]["Gamma_P2"]
    del p_no_gam["contrasts"]["Gamma_P3"]
    del p_no_gam["contrasts"]["Gamma_P4"]
    assert evaluate_track_a_gates(p_no_gam)["verdict"] == "FAIL"

    p_relax = _make_payload(max_affected_runs_allowed=3)
    p_relax["cell_cert_metrics"]["P2__AdaptiveFlat_NoPrior"]["affected_runs"] = 3
    assert evaluate_track_a_gates(p_relax)["verdict"] == "FAIL"

    p_miss_p3 = _make_payload()
    del p_miss_p3["cell_cert_metrics"]["P3__U6_Tree_WithPrior"]
    assert evaluate_track_a_gates(p_miss_p3)["verdict"] == "FAIL"  # MUST NOT raise KeyError!

    p_33 = _make_payload(expected_n=33)
    for values in p_33["contrasts"].values():
        values.append(values[-1])
    assert evaluate_track_a_gates(p_33)["verdict"] == "FAIL"

    p_overcount = _make_payload(p2_false_rel_revoked=17, p2_false_rel_total=16)
    r_overcount = evaluate_track_a_gates(p_overcount)
    assert r_overcount["verdict"] == "FAIL" and not r_overcount["gates"]["G2"]

    tb_names = ("TrackB_P1_delta_prior", "TrackB_P1_delta_arch", "TrackB_P2_sib_arch", "TrackB_P3_noninf")
    tb_17 = evaluate_track_b_secondary({"contrasts": {k: [0.04] * 17 for k in tb_names}, "expected_n": 17})
    assert tb_17["verdict"] == "FAIL" and not tb_17["valid"]
    tb_bad = {k: [0.04] * 16 for k in tb_names}
    tb_bad["TrackB_P1_delta_prior"] = ["bad"] * 16
    tb_bad_result = evaluate_track_b_secondary({"contrasts": tb_bad})
    assert tb_bad_result["verdict"] == "FAIL" and not tb_bad_result["valid"]

    return {"passed": True, "fixtures_verified": 17}


def _check_13_single_lineage_5arm_fair_budget_smoke() -> Dict[str, Any]:
    """End-to-end 1-lineage smoke on disjoint public seeds 30450000/30450001 + surrogate_fg cap +
    retro subcaps + ancestor preservation + ordinary Flat full-36 on BOTH arms + uncertified B1 protection."""
    w_a = build_track_a_lineage(U6_SMOKE_TRACK_A_SEED, "P2")
    w_b = build_track_b_lineage(U6_SMOKE_TRACK_B_SEED, "P2")

    summary: Dict[str, Any] = {"track_a": {}, "track_b": {}}
    for track_key, world, registered_false_relations in (("track_a", w_a, 2), ("track_b", w_b, 1)):
        for arm in U6_ALL_ARMS:
            res = run_single_lineage_arm(world, arm, lineage_idx=0, audit_formal_p_in=True)
            assert len(res["contract_errors"]) == 0, f"{track_key} {arm} contract errors: {res['contract_errors']}"
            assert res["tree_diagnostics"]["dag_acyclic"] is True
            assert res["sibling_b_noninterference_violations"] == 0
            n_cert_issued = 0
            for tel in res["event_telemetry"]:
                assert tel["solves_used"] <= U6_MAX_SOLVES_PER_EVENT
                assert tel["candidate_evals_used"] <= U6_MAX_CANDIDATE_EVALS_PER_EVENT
                assert tel["screen_evals_used"] <= U6_MAX_SCREEN_EVALS_PER_EVENT
                assert tel["auxiliary_evals_used"] <= U6_MAX_AUXILIARY_EVALS_PER_EVENT
                assert tel["surrogate_fg_evals_used"] <= U6_MAX_SURROGATE_FG_PER_SOLVE * tel["solves_used"]
                assert tel["active_refit_solves_used"] <= U6_PHASE1_ACTIVE_REFIT_CAP
                assert tel["tier1_solves_used"] <= U6_PHASE1_TIER1_CAP
                assert tel["phase1_solves_used"] <= U6_PHASE1_SOLVE_CAP
                assert tel["prior_solves_used"] <= U6_PHASE2_PRIOR_SOLVE_CAP
                if "NoPrior" in arm:
                    assert tel["prior_solves_used"] == 0
                assert tel["retro_solves_used"] <= U6_RETRO_RESERVE_SOLVES
                assert tel["retro_cand_evals_used"] <= U6_RETRO_RESERVE_CAND_EVALS
                assert tel["retro_aux_evals_used"] <= U6_RETRO_RESERVE_AUX_EVALS
                if tel["receipt_certified"]:
                    n_cert_issued += 1
                if tel["event_id"] in ("E02_C1_cold_scarce", "E07_C2_cold_scarce", "TB02_C1_cold_scarce", "TB06_C2_cold_scarce"):
                    assert tel["active_queries_made"] == 0
            # Verify ALL certified receipts (including superseded ones!) were formally audited (P1-2)
            assert res["formal_p_in_audit"]["certified_receipts_audited"] == n_cert_issued
            ledger = res["prior_ledger"]
            with_prior = "WithPrior" in arm
            false_total = registered_false_relations if with_prior else 0
            expected_counts = {
                "false_relation_total": false_total,
                "false_relation_revoked": false_total,
                "valid_prior_total": 7 if with_prior else 0,
                "valid_prior_destroyed": 0,
                "valid_exact_destroyed": 0,
                "valid_limiting_destroyed": 0,
                "valid_relations_revoked": 0,
            }
            for field, expected in expected_counts.items():
                assert ledger[field] == expected, (track_key, arm, field, ledger[field], expected)
            summary[track_key][arm] = {
                "overall_utility": round(res["overall_utility"], 4),
                "total_solves": res["compute"]["total_solves"],
                "total_cand_evals": res["compute"]["total_candidate_evals"],
                "certified_receipts_audited": n_cert_issued,
                "wall_ms": round(res["compute"]["wall_ms"], 1),
                "false_rel_revoked": ledger["false_relation_revoked"],
                "false_rel_total": ledger["false_relation_total"],
                "valid_prior_total": ledger["valid_prior_total"],
                "valid_destroyed": ledger["valid_prior_destroyed"],
            }

    # Explicit ancestor preservation check in U6_Tree_WithPrior after E05/E06 high-field sublation (P1-7)
    tree_anc = U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=w_a.prior_package.to_public())
    tree_anc.observe_event(0, w_a.events[0].spec.event_id, "A1", w_a.events[0].rows, True)
    c_low_id = tree_anc.routing_table.get("A1")
    assert c_low_id is not None and c_low_id in tree_anc.nodes
    low_receipt = tree_anc.nodes[c_low_id].origin_receipt
    for ev in w_a.events[1:5]:
        tree_anc.observe_event(
            ev.event_idx, ev.spec.event_id, ev.spec.target_domain, ev.rows, ev.spec.allow_active_queries, w_a.query_oracle,
        )
    c_high_id = tree_anc.routing_table.get("A1")
    assert c_high_id is not None and c_high_id != c_low_id
    assert c_low_id in tree_anc.nodes, "Sublated ancestor C_low was deleted from I_active!"
    assert c_low_id in tree_anc.sublates_edges.get(c_high_id, set()), "sublates pointer C_high -> C_low missing!"
    # Check prediction against the live ancestor, with the route and its edge intact.
    probe = w_a.events[4].probes[0].X_probe
    assert tree_anc.predict_domain("A1", probe)[1]
    with patch.dict(tree_anc.nodes):
        del tree_anc.nodes[c_low_id]
        assert not tree_anc.predict_domain("A1", probe)[1]
    ev6 = w_a.events[5]
    tree_anc.observe_event(
        ev6.event_idx, ev6.spec.event_id, ev6.spec.target_domain, ev6.rows, ev6.spec.allow_active_queries, w_a.query_oracle,
    )
    assert c_low_id in tree_anc.nodes
    assert tree_anc.nodes[c_low_id].origin_receipt is low_receipt and low_receipt.certified is True
    dictionary = tree_anc._build_dictionary()
    assert dictionary.active_concepts[dictionary.active_index(c_low_id)].concept_id == c_low_id

    # Explicit fair-budget test for BOTH ordinary Flat arms (NoPrior & WithPrior reach full 36 solves)
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[13])
    X_hard = rng.uniform(-1.8, 1.8, size=(27, 4))
    y_hard = rng.normal(0.0, 2.0, size=27)
    raw_hard = [(f"hard_{i:04d}", tuple(float(v) for v in X_hard[i]), float(y_hard[i])) for i in range(27)]
    for use_p, pkg_p in ((False, None), (True, w_a.prior_package.to_public())):
        flat_eng = AdaptiveFlatEngine("AdaptiveFlat_Full36", use_prior=use_p, prior_package=pkg_p, matched_revision=False)
        tel_hard = flat_eng.observe_event(0, "hard_abundant", "D_hard", raw_hard, allow_active_queries=False)
        assert tel_hard.solves_used == U6_MAX_SOLVES_PER_EVENT, f"Ordinary Flat(prior={use_p}) used {tel_hard.solves_used} != 36!"

    # Uncertified abundant B1 noninterference test (Codex P0-10 regression) on BOTH MatchedRevision & Tree!
    rng_b = np.random.default_rng(U6_UNIT_G0_SEEDS[1])
    X_b1 = rng_b.uniform(-0.9, 0.9, size=(27, 4))
    y_b1 = 0.04 * (X_b1[:, 0] ** 2)
    raw_b1_base = [(f"pb1_{i:04d}", tuple(float(v) for v in X_b1[i]), float(y_b1[i])) for i in range(27)]
    ps_b = DomainEvidenceStore("tmpb", 0)
    tr_b, val_b, _ = ps_b.ingest_batch(raw_b1_base, 0)
    tr_first2 = {r.row_uid for r in tr_b[:2]}
    val_set = {r.row_uid for r in val_b}
    raw_b1 = [
        (u, x, y + 1.0) if u in val_set else ((u, x, y + 0.9) if u in tr_first2 else (u, x, y))
        for u, x, y in raw_b1_base
    ]
    X_a1 = rng_b.uniform(-2.4, 2.4, size=(27, 4))
    y_a1 = 0.04 * (X_a1[:, 0] ** 2)
    raw_a1 = [(f"pa1_{i:04d}", tuple(float(v) for v in X_a1[i]), float(y_a1[i])) for i in range(27)]
    for eng_nb in (
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=False, matched_revision=True),
        U6TreeEngine("U6_Tree_NoPrior", use_prior=False),
    ):
        eng_nb.observe_event(3, "E04_B1_protected_abundant", "B1", raw_b1, True)
        assert not eng_nb.deployed["B1"].certified_closure
        b1_sha_before = eng_nb.deployed["B1"].wire_sha256
        b1_ep_before = eng_nb.domain_stores["B1"].domain_epoch_id
        eng_nb.observe_event(4, "E05_A1_high_aufhebung", "A1", raw_a1, True)
        assert eng_nb.deployed["B1"].wire_sha256 == b1_sha_before, f"{eng_nb.arm_name} overwrote uncertified abundant B1!"
        assert eng_nb.domain_stores["B1"].domain_epoch_id == b1_ep_before

    # Frozen main-event scheduler regressions (U6-R6-P1-02 Manifestations A & B):
    # A. Active-query continuation MUST NOT reset event-level phase quotas (active_refit<=4, tier1<=10, phase1<=14, prior<=6)!
    rng_aq = np.random.default_rng(U6_UNIT_G0_SEEDS[33])
    X_aq6 = rng_aq.uniform(-1.5, 1.5, size=(6, 4))
    y_aq6 = 0.35 * X_aq6[:, 0] * X_aq6[:, 1] + 0.15 * np.sin(1.8 * X_aq6[:, 2]) + rng_aq.normal(0.0, 0.08, size=6)
    rows_aq6 = [(f"aq6_{i:02d}", tuple(float(v) for v in X_aq6[i]), float(y_aq6[i])) for i in range(6)]
    X_aq4_y = rng_aq.normal(0.0, 0.5, size=4)

    def _aq_cb(dom_id: str, X_q: np.ndarray, q_idx: int):
        return [(f"aq_q{q_idx}_{i:02d}", tuple(float(v) for v in X_q[i]), float(X_aq4_y[i])) for i in range(len(X_q))]

    # 7 distinct universal-guard priors + 1 active relation targeting D_aq (matches 6 Pro reproduction!)
    aq_tmpls = tuple(
        PublicPriorTemplateSpec(f"P_aq_{i}", "v1", tid, roles, "D_aq", "high", 0, None)
        for i, (tid, roles) in enumerate(((8, (0, 1)), (9, (0, 1)), (10, (0, 1)), (11, (0, 1)), (12, (0, 1)), (13, (0, 1)), (18, (0, 1))))
    )
    aq_pkg = PublicPriorPackage(
        "aq_quota_fixture",
        templates=aq_tmpls,
        relations=(PublicPriorRelationSpec("r_aq_0", "P_aq_1", "P_aq_0", "D_aq", "high", 0),),
    )
    # Also seed 1 certified active concept before the scarce active-query event to exercise active_refit too!
    X_pre = rng_aq.uniform(-1.5, 1.5, size=(27, 4))
    rows_pre = [(f"pre_{i:02d}", tuple(float(v) for v in X_pre[i]), float(1.5 * X_pre[i, 0] + 0.2)) for i in range(27)]
    aq_telemetry: Dict[str, Dict[str, int]] = {}
    for arm_aq, eng_aq in (
        ("U6_Tree_WithPrior", U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=aq_pkg)),
        ("AdaptiveFlat_WithPrior", AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=aq_pkg, matched_revision=False)),
        ("AdaptiveFlat_WithPrior_MatchedRevision", AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=aq_pkg, matched_revision=True)),
    ):
        eng_aq.observe_event(0, "pre_abundant", "D_pre", rows_pre, allow_active_queries=False)
        tel_aq = eng_aq.observe_event(1, "scarce_aq", "D_aq", rows_aq6, allow_active_queries=True, query_callback=_aq_cb)
        assert tel_aq.active_queries_made == 1 and tel_aq.active_query_rows_added == 4, (
            f"{arm_aq}: active query did not trigger on scarce continuation fixture!"
        )
        assert tel_aq.active_refit_solves_used <= U6_PHASE1_ACTIVE_REFIT_CAP
        assert tel_aq.tier1_solves_used == U6_PHASE1_TIER1_CAP
        assert tel_aq.phase1_solves_used <= U6_PHASE1_SOLVE_CAP
        assert tel_aq.prior_solves_used == U6_PHASE2_PRIOR_SOLVE_CAP
        assert tel_aq.phase1_solves_used + tel_aq.prior_solves_used + tel_aq.phase3_solves_used == tel_aq.solves_used
        assert tel_aq.solves_used <= U6_MAX_SOLVES_PER_EVENT
        assert tel_aq.candidate_evals_used <= U6_MAX_CANDIDATE_EVALS_PER_EVENT
        assert tel_aq.screen_evals_used <= U6_MAX_SCREEN_EVALS_PER_EVENT
        assert eng_aq.contract_errors == [], f"{arm_aq}: unexpected contract errors {eng_aq.contract_errors}"
        aq_telemetry[arm_aq] = {
            "solves": tel_aq.solves_used,
            "phase1": tel_aq.phase1_solves_used,
            "active_refit": tel_aq.active_refit_solves_used,
            "tier1": tel_aq.tier1_solves_used,
            "prior": tel_aq.prior_solves_used,
            "phase3": tel_aq.phase3_solves_used,
        }

    # B. Phase-2 early-exit MUST compare remaining prior s_screen against best baseline s_screen (exact 6 Pro fixture)!
    X_p2b = np.random.default_rng(U6_UNIT_G0_SEEDS[0]).uniform(-1.0, 1.0, size=(18, 4))
    y_p2b = 0.06 * X_p2b[:, 0] * X_p2b[:, 1]
    bilin_pkg = PublicPriorPackage(
        "p2_screen_fixture",
        templates=(PublicPriorTemplateSpec("P_bilin", "v1", 8, (0, 1), "D_p2b", "high", 0, None),),
        relations=(),
    )
    reg_p2b = PriorQuarantineRegistry(bilin_pkg)
    dic_p2b = CodingDictionary.build(prior_templates=reg_p2b.prior_snapshot_entries)
    bud_p2b = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    out_p2b = propose_for_domain("D_p2b", 0, X_p2b, y_p2b, dic_p2b, reg_p2b, bud_p2b)
    assert bud_p2b.prior_solves_used == 1, f"Better-screened bilinear prior was skipped! prior_solves={bud_p2b.prior_solves_used}"
    assert any(c.source_kind == "prior_template" and c.type_id == 8 for c in out_p2b.all_candidates)

    # Also verify through all 3 WithPrior engine classes end-to-end
    rows_p2b = [(f"p2b_{i:02d}", tuple(float(v) for v in X_p2b[i]), float(y_p2b[i])) for i in range(18)]
    for eng_p2b in (
        U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=bilin_pkg),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=bilin_pkg, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=bilin_pkg, matched_revision=True),
    ):
        tel_p2b = eng_p2b.observe_event(0, "p2_better_prior", "D_p2b", rows_p2b, allow_active_queries=False)
        assert tel_p2b.prior_solves_used == 1 and eng_p2b.contract_errors == []

    # Negative control: worse-screened non-relation prior MUST early-exit with 0 prior solves!
    y_p2b_lin = 2.0 * X_p2b[:, 0] + 0.5
    bud_p2b_neg = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    propose_for_domain("D_p2b", 0, X_p2b, y_p2b_lin, dic_p2b, reg_p2b, bud_p2b_neg)
    assert bud_p2b_neg.prior_solves_used == 0, f"Worse-screened non-relation prior was fitted! prior_solves={bud_p2b_neg.prior_solves_used}"

    # Screen-omitted untested target relation MUST prevent premature Phase-2 early-exit!
    t22_pkg = PublicPriorPackage(
        "screen_omit_t22",
        templates=(
            PublicPriorTemplateSpec("P_t22", "v1", 22, (0, 1, 2), "D_p2b", "high", 0, None),
            PublicPriorTemplateSpec("P_bil", "v1", 8, (0, 1), "D_p2b", "high", 0, None),
        ),
        relations=(PublicPriorRelationSpec("r_t22", "P_bil", "P_t22", "D_p2b", "high", 0),),
    )
    reg_t22 = PriorQuarantineRegistry(t22_pkg)
    dic_t22 = CodingDictionary.build(prior_templates=reg_t22.prior_snapshot_entries)
    bud_t22 = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    bud_t22.screen_evals_used = 179
    out_t22 = propose_for_domain("D_p2b", 0, X_p2b, y_p2b_lin, dic_t22, reg_t22, bud_t22)
    assert any(r.relation_id == "r_t22" for r in out_t22.untested_relations)
    assert bud_t22.prior_solves_used == 1

    # Also verify exact phase-sum accounting & zero Tier-1 bypass when all non-const fits OPT_FAILED on continuation
    from hegel_machine.u6 import u6_shared_proposer as _sp
    from hegel_machine.u6.u6_coding_and_eb import FitResult as _FitResult
    _orig_fit = _sp.fit_template_surrogate_and_decode
    for eng_optf in (
        U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=aq_pkg),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=aq_pkg, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=aq_pkg, matched_revision=True),
    ):
        t1_actual = 0

        def _fail_nc(*args, **kwargs):
            nonlocal t1_actual
            tid = kwargs["type_id"] if "type_id" in kwargs else args[0]
            x_arg = kwargs["X_tr"] if "X_tr" in kwargs else args[7]
            if CATALOG_BY_ID[tid].tier == 1:
                t1_actual += 1
            if x_arg.shape[0] <= 6 or tid == 0:
                return _orig_fit(*args, **kwargs)
            return _FitResult("OPT_FAILED", None, "", 0, "", math.inf, math.inf, 1, 1)

        with patch.object(_sp, "fit_template_surrogate_and_decode", side_effect=_fail_nc):
            tel_optf = eng_optf.observe_event(0, "opt_fail_cont", "D_aq", rows_aq6, allow_active_queries=True, query_callback=_aq_cb)
        assert tel_optf.active_queries_made == 1 and t1_actual == 10 and tel_optf.tier1_solves_used == 10
        assert tel_optf.phase1_solves_used + tel_optf.prior_solves_used + tel_optf.phase3_solves_used == tel_optf.solves_used
        assert eng_optf.contract_errors == []

    # Cap-boundary fallback (cand_evals == 144) MUST NOT score uncharged candidates or read labels!
    bud_cap_1 = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    bud_cap_1.cand_evals_used = U6_MAX_CANDIDATE_EVALS_PER_EVENT
    out_cap_1 = propose_for_domain("D_p2b", 0, X_p2b, y_p2b_lin, dic_p2b, reg_p2b, bud_cap_1)
    bud_cap_2 = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    bud_cap_2.cand_evals_used = U6_MAX_CANDIDATE_EVALS_PER_EVENT
    out_cap_2 = propose_for_domain("D_p2b", 0, X_p2b, y_p2b_lin + 5.0, dic_p2b, reg_p2b, bud_cap_2)
    assert bud_cap_1.cand_evals_used == U6_MAX_CANDIDATE_EVALS_PER_EVENT
    assert out_cap_1.winner.fit_result.status == "OPT_FAILED"
    assert out_cap_1.winner.fit_result.candidate_evals_charged == 0
    assert out_cap_1.winner.fit_result.wire_sha256 == out_cap_2.winner.fit_result.wire_sha256

    # Same-scope multi-version templates MUST NOT overwrite tested_relations or bypass Phase-2 stop!
    t_sv_g = PublicPriorTemplateSpec("T_sv", "v1", 1, (0,), "D_sv", "high", 0, None)
    t_sv_b = PublicPriorTemplateSpec("T_sv", "v2", 8, (0, 1), "D_sv", "high", 0, None)
    r_sv = PublicPriorRelationSpec("r_sv", "T_sv", "T_sv", "D_sv", "high", 0)
    X_sv = np.random.default_rng(U6_UNIT_G0_SEEDS[0]).uniform(-1.0, 1.0, size=(27, 4))
    y_sv = 2.0 * X_sv[:, 0] + 0.5
    rows_sv = [(f"sv_{i:02d}", tuple(float(v) for v in X_sv[i]), float(y_sv[i])) for i in range(27)]
    for ord_sv in ((t_sv_g, t_sv_b), (t_sv_b, t_sv_g)):
        pkg_sv = PublicPriorPackage("sv_pkg", ord_sv, (r_sv,))
        for eng_sv in (
            U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=pkg_sv),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=pkg_sv, matched_revision=False),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=pkg_sv, matched_revision=True),
        ):
            tel_sv = eng_sv.observe_event(0, "sv_ev", "D_sv", rows_sv, allow_active_queries=False)
            assert tel_sv.prior_solves_used == 1 and "r_sv" not in eng_sv.prior_registry.revoked_relations
            assert eng_sv.contract_errors == []

    return {
        "passed": True,
        "ordinary_flat_full_36_both_arms_verified": True,
        "ancestor_c_low_preserved": True,
        "uncertified_abundant_b1_protected": True,
        "active_query_phase_quotas_preserved": aq_telemetry,
        "phase2_better_screened_prior_fitted": True,
        "phase2_worse_screened_prior_skipped": True,
        "smoke_summary": summary,
    }


def _check_14_closed_179_catalog_and_noprior_strength() -> Dict[str, Any]:
    """Exact catalog 179 > 36, ALL 24 S_4 permutations invariance, and NoPrior >= 0.92 on 8 Tier-1 fixtures."""
    prims = enumerate_all_179_primitives()
    prim_set = set(prims)
    assert len(prims) == 179 and 179 > U6_MAX_SOLVES_PER_EVENT

    # Verify ALL 24 S_4 permutations map the 179-skeleton catalog bijectively onto itself (Codex P1-7)
    n_perms_checked = 0
    for perm in itertools.permutations(range(4)):
        mapped = set()
        for tid, roles in prims:
            spec = CATALOG_BY_ID[tid]
            r_p = tuple(perm[j] for j in roles)
            if spec.arity == "2u":
                r_p = (min(r_p[0], r_p[1]), max(r_p[0], r_p[1]))
            elif spec.arity == "3a":
                r_p = (r_p[0], min(r_p[1], r_p[2]), max(r_p[1], r_p[2]))
            mapped.add((tid, r_p))
        assert mapped == prim_set, f"179-primitive catalog failed S_4 invariance on perm={perm}!"
        n_perms_checked += 1
    assert n_perms_checked == 24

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
    return {
        "passed": True,
        "catalog_size": 179,
        "s4_all_24_perms_verified": True,
        "noprior_tier1_mean_utility": round(mean_u, 4),
        "per_fixture": per_fixture,
    }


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
