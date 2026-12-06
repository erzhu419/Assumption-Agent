#!/usr/bin/env python3
"""Complete 16-Check Deterministic G0 Verification Suite for Hegel Machine U6
(`U6_FROZEN_SPEC_v6`, §6).

Strictly uses ONLY disjoint `u6_v6_public_fixtures` and legacy public calibration seeds.
NEVER touches `u6_v6_development`, `u6_v6_confirmation_track_a`, `u6_v6_confirmation_track_b`,
or retired V5 confirmation ranges (`30650000+`, `30750000+`).
Outputs fresh V6 receipts to `workflow/02_implementation/u6_v6_g0_receipts.json`
(preserving sealed V5 `u6_g0_receipts.json` intact!).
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

from hegel_machine.u6 import u6_coding_and_eb, u6_prior_quarantine
from hegel_machine.u6.u6_adaptive_flat import AdaptiveFlatEngine, DeployedDomainModel, run_source_aware_pool
from hegel_machine.u6.u6_benchmark_worlds import (
    EventInstance,
    LineageWorld,
    ProbeBundle,
    V6StreamKeyRing,
    build_tier1_calibration_fixture,
    build_track_a_lineage,
    build_track_b_lineage,
    build_v6_track_a_lineage,
    build_v6_track_b_lineage,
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
    PairedContrastResult,
    V6_TRACK_A_FAMILY1_CONTRASTS,
    V6_TRACK_A_FAMILY2_CONTRASTS,
    V6_TRACK_A_FAMILY3_GAMMA_NAMES,
    V6_TRACK_A_NONREG_9_NAMES,
    V6_TRACK_B_FAMILY4_CONTRASTS,
    V6_TRACK_B_NONREG_6_NAMES,
    apply_holm_bonferroni,
    evaluate_v6_track_a_gates,
    evaluate_v6_track_b_gates,
    paired_t_summary,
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
    U6_V6_DEV_DIAG_ARMS,
    U6_V6_NAMESPACES,
    U6_V6_NS_CONF_TRACK_A,
    U6_V6_NS_CONF_TRACK_B,
    U6_V6_NS_DEVELOPMENT,
    U6_V6_NS_PUBLIC_FIXTURES,
    U6_V6_TRACK_A_CONDITIONS,
    U6_V6_TRACK_B_CONDITIONS,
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
    registered_scope_digest,
    scope_guard_digest,
)
from hegel_machine.u6.u6_runner import make_u6_engine, run_single_lineage_arm
from hegel_machine.u6.u6_shared_proposer import (
    EventBudgetTracker,
    build_screened_orbits,
    evaluate_and_select_retro_mdl,
    propose_for_domain,
)
from hegel_machine.u6.u6_tree_engine import U6TreeEngine


class _ForbiddenFloat(float):
    """Sentinel float subclass that raises immediately if converted/read before split."""

    def __float__(self) -> float:
        raise RuntimeError("FRESH_ASSESS value read before single-use assessment!")


def _check_1_hidden_truth_invariance() -> Dict[str, Any]:
    """Replay both private worlds through the lineage runner with identical public evidence
    across ALL 6 primary V6 arms on u6_v6_public_fixtures."""
    w1 = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P2")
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
    """Full V6 domain renaming + S_4 permutation + rename-stable slot_id active queries +
    forced low screen-cap whole-orbit atomic cutoff equivariance + frozen-transfer equivariance +
    identity-swap orbit members + per-legal-primitive screening count + adversarial orbit edge cases."""
    # (a) Full V6 Track-A DH_P2 lineage under domain renaming & S_4 permutation across Tree, Flat, MatchedRevision
    w_orig = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P2")
    dom_map = {d: f"RENAMED_{i:02d}_{d[::-1]}" for i, d in enumerate(sorted(w_orig.domains.keys()))}
    col_perm = (2, 0, 3, 1)
    w_perm = rename_and_permute_world(w_orig, dom_map, col_perm)

    for arm in U6_ALL_ARMS:
        r1 = run_single_lineage_arm(w_orig, arm, audit_formal_p_in=False)
        r2 = run_single_lineage_arm(w_perm, arm, audit_formal_p_in=False)
        assert abs(r1["overall_utility"] - r2["overall_utility"]) == 0.0, f"{arm} u_all diff under renaming/perm"
        assert abs(r1["u_rev"] - r2["u_rev"]) == 0.0, f"{arm} u_rev diff under renaming/perm"
        assert r1["compute"]["total_solves"] == r2["compute"]["total_solves"]
        assert r1["compute"]["total_candidate_evals"] == r2["compute"]["total_candidate_evals"]
        assert r1["compute"]["total_screen_evals"] == r2["compute"]["total_screen_evals"]
        assert r1["compute"]["total_auxiliary_evals"] == r2["compute"]["total_auxiliary_evals"]
        for t1, t2 in zip(r1["event_telemetry"], r2["event_telemetry"]):
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["certified_closure"] == t2["certified_closure"]

    # (a2) Forced synthetic low screen_eval_cap (40) whole-orbit atomic cutoff exact S_4 equivariance!
    rng_sc = np.random.default_rng(U6_UNIT_G0_SEEDS[20])
    X_sc_nt = rng_sc.uniform(0.3, 1.5, size=(18, 4))
    y_sc_nt = 1.5 * X_sc_nt[:, 0] * X_sc_nt[:, 2] + 0.3
    X_sc_tied = X_sc_nt.copy()
    X_sc_tied[:, 3] = X_sc_tied[:, 1]
    for X_case in (X_sc_nt, X_sc_tied):
        b_orig = EventBudgetTracker(36, 160, screen_eval_cap=40)
        orbs_a, _ = build_screened_orbits(X_case, y_sc_nt, b_orig)
        assert b_orig.truncated_by_budget and b_orig.screen_evals_used <= 40
        X_case_p = np.empty_like(X_case)
        for o_j, n_j in enumerate(col_perm):
            X_case_p[:, n_j] = X_case[:, o_j]
        b_perm = EventBudgetTracker(36, 160, screen_eval_cap=40)
        orbs_b, _ = build_screened_orbits(X_case_p, y_sc_nt, b_perm)
        assert b_perm.truncated_by_budget and b_perm.screen_evals_used == b_orig.screen_evals_used
        assert [(o.type_id, o.canonical_sig_tuple, round(o.screen_score, 12)) for o in orbs_a] == [
            (o.type_id, o.canonical_sig_tuple, round(o.screen_score, 12)) for o in orbs_b
        ], "Low screen_eval_cap broke whole-orbit S_4 equivariance!"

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
    """Mutating future events AND future probes AND FRESH_ASSESS covariates/labels (plus raising
    sentinel float) on a V6 DH_P1 world leaves support-shift detection, screening, fitting,
    sigma_W, and winner bit-identical."""
    w = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1")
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

    # (d) Mutating BOTH future events' rows AND future events' probes (E02..terminal) leaves
    #     E01 output, wire bytes, certified closure, and utility bit-identical!
    fut_events = [w.events[0]]
    for ev in w.events[1:]:
        mut_fut_rows = tuple((uid, tuple(v + 33.0 for v in x), y + 77.0) for uid, x, y in ev.rows)
        mut_fut_probes = tuple(
            ProbeBundle(
                domain_id=pb.domain_id,
                support_regime=pb.support_regime,
                X_probe=pb.X_probe + 50.0,
                y_clean=pb.y_clean + 100.0,
            )
            for pb in ev.probes
        )
        fut_events.append(EventInstance(ev.event_idx, ev.spec, mut_fut_rows, mut_fut_probes))
    w_fut = replace(w, events=tuple(fut_events), world_digest="fut_mut")
    r_orig = run_single_lineage_arm(w, "U6_Tree_WithPrior", audit_formal_p_in=False)
    r_fut = run_single_lineage_arm(w_fut, "U6_Tree_WithPrior", audit_formal_p_in=False)
    assert r_orig["event_telemetry"][0]["winner_wire_bits"] == r_fut["event_telemetry"][0]["winner_wire_bits"]
    assert r_orig["event_telemetry"][0]["certified_closure"] == r_fut["event_telemetry"][0]["certified_closure"]
    assert r_orig["event_utilities"]["E01_A1_low_abundant"] == r_fut["event_utilities"]["E01_A1_low_abundant"]

    return {
        "passed": True,
        "v6_world_checked": True,
        "fresh_assess_sentinel_untouched": True,
        "fresh_assess_mutated_cov_and_label_isolated": True,
        "future_event_and_probe_mutation_isolated": True,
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
    """WithPrior(empty_pkg) recovers NoPrior bit-for-bit on ALL THREE architectures
    (U6_Tree, Ordinary AdaptiveFlat, AdaptiveFlat_MatchedRevision) on V6 world!"""
    w_base = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 1, "DL_P1")
    w_empty = replace(w_base, prior_package=PriorPackage("empty"))
    for arm_np, arm_wp in (
        ("U6_Tree_NoPrior", "U6_Tree_WithPrior"),
        ("AdaptiveFlat_NoPrior", "AdaptiveFlat_WithPrior"),
        ("AdaptiveFlat_NoPrior_MatchedRevision", "AdaptiveFlat_WithPrior_MatchedRevision"),
    ):
        r_np = run_single_lineage_arm(w_empty, arm_np, audit_formal_p_in=False)
        r_wp = run_single_lineage_arm(w_empty, arm_wp, audit_formal_p_in=False)
        assert r_np["overall_utility"] == r_wp["overall_utility"]
        assert r_np["u_rev"] == r_wp["u_rev"]
        assert r_np["compute"]["total_solves"] == r_wp["compute"]["total_solves"]
        assert r_np["compute"]["total_candidate_evals"] == r_wp["compute"]["total_candidate_evals"]
        assert r_np["compute"]["total_screen_evals"] == r_wp["compute"]["total_screen_evals"]
        assert r_np["compute"]["total_auxiliary_evals"] == r_wp["compute"]["total_auxiliary_evals"]
        for t1, t2 in zip(r_np["event_telemetry"], r_wp["event_telemetry"]):
            assert t1["winner_wire_bits"] == t2["winner_wire_bits"]
            assert t1["winner_type_id"] == t2["winner_type_id"]
            assert t1["winner_l_pf_bits"] == t2["winner_l_pf_bits"]
            assert t1["certified_closure"] == t2["certified_closure"]
    return {"passed": True, "architectures_verified": 3}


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

    # Scoped template retirement persistence across epoch changes + strict domain-hint isolation (V6 §3.1)
    t_high = PublicPriorTemplateSpec("T_sc", "v1", 8, (0, 1), "D_sc", "high", 0, None, 0)
    t_agn = PublicPriorTemplateSpec("T_agn", "v1", 8, (0, 1), None, "high", 0, None, 0)
    t_low = PublicPriorTemplateSpec("T_sc", "v1", 8, (0, 1), "D_sc", "low", 0, None, 0)
    r_sc = PublicPriorRelationSpec("r_sc", "T_sc", "T_sc", "D_sc", "high", 0, 0)
    reg_sc = PriorQuarantineRegistry(PublicPriorPackage("fixture", (t_high, t_agn), (r_sc,)))
    assert not reg_sc.is_template_publicly_applicable(t_high, "D_other", 0), "Hinted template leaked across domains!"
    assert reg_sc.is_template_publicly_applicable(t_agn, "D_other", 0)
    reg_sc.revoked_relations.add("r_sc")
    reg_sc.retire_template_scoped("T_sc", "D_sc", "high")
    reg_sc.retire_template_scoped("T_agn", "D_sc", "high")
    for ep_check in (0, 1, 2, 3, 5):
        assert reg_sc.is_template_retired("T_sc", "D_sc", "high")
        assert not reg_sc.is_template_publicly_applicable(t_high, "D_sc", ep_check)
        assert not reg_sc.is_relation_publicly_applicable(r_sc, "D_sc", ep_check)
    # Different registered scope ('low') or domain-agnostic template on different domain remains applicable!
    assert not reg_sc.is_template_retired("T_sc", "D_sc", "low")
    assert reg_sc.is_template_publicly_applicable(t_low, "D_sc", 3)
    assert not reg_sc.is_template_retired("T_agn", "D_other", "high")
    assert reg_sc.is_template_publicly_applicable(t_agn, "D_other", 3)
    # Ledger matches retired scope strictly by (template_id, domain_id, registered_scope_digest(registered_scope))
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
        out_mv = propose_for_domain("D_mv", 1, X_mv, y_mv, dic_mv, reg_mv, EventBudgetTracker(36, 160))
        assert "r_mv_low" in out_mv.tested_relations and "r_mv_high" not in out_mv.tested_relations

    # V6 public fixture DH_P3: G_0 released at E_auf and retired on E05 stays retired at E06;
    # G_1 retired on E04 stays retired at E14 across ALL 3 WithPrior arms!
    w_p3_smoke = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P3")
    p3_retirement_persisted: Dict[str, Dict[str, Any]] = {}
    for arm_p3 in ("U6_Tree_WithPrior", "AdaptiveFlat_WithPrior", "AdaptiveFlat_WithPrior_MatchedRevision"):
        eng_p3 = make_u6_engine(arm_p3, w_p3_smoke)
        a1_e05_ep = a1_e06_ep = b1_e04_ep = b1_e14_ep = -1
        dq_p3: Dict[str, int] = {}
        for ev in w_p3_smoke.events:
            eng_p3.ingest_prior_release(
                w_p3_smoke.prior_package.public_delta_for_event(ev.event_idx),
                current_event_idx=ev.event_idx,
            )

            def _cb_p3(dom_id: str, X_q: np.ndarray, _qi: int, _ei: int = ev.event_idx):
                dq_p3[dom_id] = dq_p3.get(dom_id, 0) + 1
                return w_p3_smoke.query_oracle(dom_id, X_q, dq_p3[dom_id], event_idx=_ei)

            eng_p3.observe_event(
                ev.event_idx, ev.spec.event_id, ev.spec.target_domain, ev.rows,
                ev.spec.allow_active_queries, _cb_p3 if ev.spec.allow_active_queries else None,
            )
            if ev.spec.event_id == "E04_B1_protected_abundant":
                b1_e04_ep = eng_p3.domain_stores["B1"].domain_epoch_id
                g1_spec = eng_p3.prior_registry.templates_by_id["G_1"]
                assert eng_p3.prior_registry.is_template_retired("G_1", "B1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g1_spec, "B1", b1_e04_ep)
            elif ev.spec.event_id == "E05_A1_high_aufhebung":
                a1_e05_ep = eng_p3.domain_stores["A1"].domain_epoch_id
                g0_spec = eng_p3.prior_registry.templates_by_id["G_0"]
                assert eng_p3.prior_registry.is_template_retired("G_0", "A1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g0_spec, "A1", a1_e05_ep)
            elif ev.spec.event_id == "E06_A1_high_confirm":
                a1_e06_ep = eng_p3.domain_stores["A1"].domain_epoch_id
                g0_spec = eng_p3.prior_registry.templates_by_id["G_0"]
                assert eng_p3.prior_registry.is_template_retired("G_0", "A1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g0_spec, "A1", a1_e06_ep)
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g0_spec, "C1", a1_e06_ep)
            elif ev.spec.event_id == "E14_terminal_check":
                b1_e14_ep = eng_p3.domain_stores["B1"].domain_epoch_id
                g1_spec = eng_p3.prior_registry.templates_by_id["G_1"]
                assert eng_p3.prior_registry.is_template_retired("G_1", "B1", "high")
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g1_spec, "B1", b1_e14_ep)
                assert not eng_p3.prior_registry.is_template_publicly_applicable(g1_spec, "C1", b1_e14_ep)
        assert a1_e05_ep >= 0 and a1_e06_ep >= a1_e05_ep and b1_e04_ep >= 0 and b1_e14_ep >= b1_e04_ep
        assert ("G_0", "A1", registered_scope_digest("high")) in eng_p3.prior_registry.retired_template_scopes
        assert ("G_1", "B1", registered_scope_digest("high")) in eng_p3.prior_registry.retired_template_scopes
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
    # Verify actual V6 registered schedules are serialized & hash-sensitive (Codex P2-1)
    assert "v6_schedules" in md
    v6s = md["v6_schedules"]
    assert len(v6s["track_a_high"]["core_events"]) + 2 * (v6s["track_a_high"]["k_sib"] + v6s["track_a_high"]["k_dist"]) == 35
    assert v6s["track_a_high"]["prior_release_events"]["aufhebung_delayed"] == 25
    assert v6s["track_a_high"]["core_events"][0][3] == 27
    assert len(v6s["track_a_low"]["core_events"]) + 2 * (v6s["track_a_low"]["k_sib"] + v6s["track_a_low"]["k_dist"]) == 17
    assert len(v6s["track_b_high"]["core_events"]) + 2 * (v6s["track_b_high"]["k_sib"] + v6s["track_b_high"]["k_dist"]) == 27
    assert v6s["track_b_high"]["prior_release_events"]["aufhebung_delayed"] == 19
    assert len(v6s["track_b_low"]["core_events"]) + 2 * (v6s["track_b_low"]["k_sib"] + v6s["track_b_low"]["k_dist"]) == 15
    assert len(md["legacy_v5_track_a_events"]) == 14
    assert len(md["track_a_gen_specs"]) == 15 and len(md["track_b_gen_specs"]) == 6
    assert len(md["seeds"]["unit_g0"]) == 100
    # Patch actual live V6 schedule definitions (core batch, release index, AND scored Aufhebung probe list!)
    # and confirm BOTH manifest_sha256() AND the generated V6 world change together (Codex P2-1)!
    w_orig_a = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1")
    mut_sched = dict(u6m.U6_V6_SCHEDULES["track_a_high"])
    mut_core = list(mut_sched["core_events"])
    ev0_c = list(mut_core[0])
    ev0_c[3] = 28  # mutate core E01 batch_size 27 -> 28
    mut_core[0] = tuple(ev0_c)
    mut_sched["core_events"] = mut_core
    mut_sched["prior_release_events"] = {**mut_sched["prior_release_events"], "aufhebung_delayed": 26}
    mut_sched["special_event_probes"] = {
        **mut_sched["special_event_probes"],
        "E05_A1_high_aufhebung": [("A1", "high"), ("__SIBLINGS__", "high")],  # drop B1 probe: 5 -> 4
    }
    with patch.dict(u6m.U6_V6_SCHEDULES, {"track_a_high": mut_sched}):
        assert manifest_sha256() != u6_dig, "manifest_sha256 insensitive to live V6 core/release/probe schedule!"
        w_mut_a = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1")
        assert len(w_mut_a.events[0].rows) == 28 and len(w_orig_a.events[0].rows) == 27
        assert max(t.release_event_idx for t in w_mut_a.prior_package.templates) == 26
        e05_orig = [e for e in w_orig_a.events if e.spec.event_id == "E05_A1_high_aufhebung"][0]
        e05_mut = [e for e in w_mut_a.events if e.spec.event_id == "E05_A1_high_aufhebung"][0]
        assert len(e05_orig.probes) == 5 and len(e05_mut.probes) == 4
    with patch.object(u6m, "U6_V6_TRACK_A_CONDITIONS", u6m.U6_V6_TRACK_A_CONDITIONS + ("FAKE_COND",)):
        assert manifest_sha256() != u6_dig, "manifest_sha256 insensitive to V6 Track-A conditions!"

    # Change runtime inputs independently of their descriptive decimal strings.
    gen = u6m.TRACK_A_GEN_SPECS[8]
    narrower = replace(gen, high_box=((-1.0, 1.0),) + gen.high_box[1:])
    with patch.dict(u6m.TRACK_A_GEN_SPECS, {8: narrower}):
        assert manifest_sha256() != u6_dig, "manifest_sha256 insensitive to numeric high_box"
    with patch.object(u6m, "U6_GUARD_STEP", 2 * u6m.U6_GUARD_STEP):
        assert manifest_sha256() != u6_dig, "manifest_sha256 insensitive to U6_GUARD_STEP"
    assert manifest_sha256() == u6_dig

    # V6 Keyed Stream Disjointness, Retired-V5 Exclusion, & Confirmation CSPRNG Provisioning Guard (V6 §5)
    ring_pub = V6StreamKeyRing.for_public_namespace(U6_V6_NS_PUBLIC_FIXTURES)
    ring_dev = V6StreamKeyRing.for_public_namespace(U6_V6_NS_DEVELOPMENT)
    ring_ca, sec_ca = V6StreamKeyRing.generate_confirmation_ring(U6_V6_NS_CONF_TRACK_A)
    ring_cb, sec_cb = V6StreamKeyRing.generate_confirmation_ring(U6_V6_NS_CONF_TRACK_B)
    assert len(sec_ca) == 32 and len(sec_cb) == 32 and sec_ca != sec_cb
    assert len({r.root_commitment_sha256 for r in (ring_pub, ring_dev, ring_ca, ring_cb)}) == 4
    for conf_ns in (U6_V6_NS_CONF_TRACK_A, U6_V6_NS_CONF_TRACK_B):
        for bad_call in (
            lambda ns=conf_ns: V6StreamKeyRing.for_public_namespace(ns),
            lambda ns=conf_ns: V6StreamKeyRing.from_master_root(ns, b"\x00" * 32),
            lambda ns=conf_ns: V6StreamKeyRing.from_master_root(
                ns, hashlib.sha256(f"hegel_u6_v6_public_master|{U6_V6_NS_PUBLIC_FIXTURES}".encode("ascii")).digest()
            ),
            lambda ns=conf_ns: V6StreamKeyRing.from_master_root(
                ns, hashlib.sha256(f"hegel_u6_v6_public_master|{ns}".encode("ascii")).digest()
            ),
        ):
            blocked = False
            try:
                bad_call()
            except ValueError:
                blocked = True
            assert blocked, f"Forbidden deterministic/trivial master root not blocked for {conf_ns}!"
    delim_blocked = False
    try:
        ring_pub.derive_seed_128("obs", "track_a", 0, "passive_obs", ("high", "A1|bad", "occ00"))
    except ValueError:
        delim_blocked = True
    assert delim_blocked

    # Verify all 9 typed message tuples & cross-namespace seeds are 100% distinct 128-bit ints & disjoint from retired V5
    sample_v6_seeds = set()
    for ring_x in (ring_pub, ring_dev, ring_ca, ring_cb):
        for key_dom, purpose, flds in (
            ("sealed", "truth/perm", ("perm",)),
            ("sealed", "truth/core_roles", ("core_roles",)),
            ("sealed", "truth/ha_family", ("ha_family",)),
            ("sealed", "truth/pool", ("pool", "high")),
            ("obs", "passive_obs", ("high", "A1", "occ00")),
            ("obs", "passive_obs", ("high", "A1", "occ01")),
            ("obs", "contamination", ("high", "A1", "occ00", "passive")),
            ("obs", "active_query", ("high", "A1", "dq01")),
            ("sealed", "sealed_probes", ("high", "ev00", "p00")),
            ("sealed", "cert_mc_audit", ("high", "ev00", "m01", "r000")),
        ):
            sv = ring_x.derive_seed_128(key_dom, "track_a", 0, purpose, flds)
            assert sv not in sample_v6_seeds
            assert sv not in all_u6 and sv not in u5_seeds
            sample_v6_seeds.add(sv)

    return {
        "passed": True,
        "u6_total_unique_seeds": len(all_u6),
        "u5_checked_seeds": len(u5_seeds),
        "v6_typed_128bit_seeds_verified_disjoint": len(sample_v6_seeds),
        "v6_confirmation_public_master_blocked": True,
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

    # 6. Worst-case V6 DH_P3 Pigeonhole proof fixture (H_A=9, A_low=2, {B1..C2}={8,10,11,12,18} -> <= 12 < 13)
    #    PLUS Track-B TB_DH_P3 (G_0..G_4, ZERO A2 alias!)
    w_p3_wc = build_v6_track_a_lineage(
        U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P3", ha_type_override=9, core_types_override=(8, 10, 11, 12, 18)
    )
    assert len(w_p3_wc.prior_package.templates) == 6
    assert {t.template_id for t in w_p3_wc.prior_package.templates} == {f"G_{i}" for i in range(6)}
    g0_wc = [t for t in w_p3_wc.prior_package.templates if t.template_id == "G_0"][0]
    assert g0_wc.release_event_idx == 25
    assert all(r.certified_false_rmse_lo is not None and r.certified_false_rmse_lo >= 0.301 for r in w_p3_wc.prior_package.relations)
    w_tb_p3 = build_v6_track_b_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "TB_DH_P3")
    assert {t.template_id for t in w_tb_p3.prior_package.templates} == {f"G_{i}" for i in range(5)}
    assert all(t.target_domain_hint != "A2" for t in w_tb_p3.prior_package.templates)
    assert all(r.certified_false_rmse_lo is not None and r.certified_false_rmse_lo >= 0.301 for r in w_tb_p3.prior_package.relations)

    return {
        "passed": True,
        "directed_sqrt_and_neg_tanh_verified": True,
        "sup_low_all_12": sup_low_report,
        "stage2_min_rmse_lo": min(cr.rmse_lo_float for cr in s2.values()),
        "tb5_duffing_exact_rmse_lo": r_duff.rmse_lo_float,
        "tb5_bilinear_exact_rmse_lo": r_bil.rmse_lo_float,
        "sum_rational_pair_raw_gl16_overestimate": raw_gl16,
        "sum_rational_pair_cert_rmse_lo": r_rat.rmse_lo_float,
        "worst_case_dh_p3_g0_type_id": g0_wc.type_id,
    }


def _check_10_zero_magic_constants_static_audit() -> Dict[str, Any]:
    """Static AST/source audit + zero seed/root/namespace learner imports + sanitized learner
    interface + committed git history check against ALL sealed U4, U5, and V5 paths."""
    u6_dir = SRC_DIR / "hegel_machine" / "u6"
    learner_files = [
        "u6_coding_and_eb.py",
        "u6_prior_quarantine.py",
        "u6_shared_proposer.py",
        "u6_adaptive_flat.py",
        "u6_tree_engine.py",
    ]
    forbidden_strings = (
        set(U6_TRACK_A_REGIMES)
        | set(U6_V6_TRACK_A_CONDITIONS)
        | set(U6_V6_TRACK_B_CONDITIONS)
        | set(U6_V6_NAMESPACES)
    )
    forbidden_imports = {
        "V6StreamKeyRing",
        "u6_benchmark_worlds",
        "U6_V6_NAMESPACES",
        "U6_V6_NS_PUBLIC_FIXTURES",
        "U6_V6_NS_DEVELOPMENT",
        "U6_V6_NS_CONF_TRACK_A",
        "U6_V6_NS_CONF_TRACK_B",
        "U6_DEV_SEEDS",
        "U6_CONF_TRACK_A_SEEDS",
        "U6_CONF_TRACK_B_SEEDS",
    }
    for fname in learner_files:
        src = (u6_dir / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in forbidden_strings, f"Forbidden regime/condition/ns string {node.value!r} in {fname}"
            if isinstance(node, ast.ImportFrom):
                if node.module and "u6_benchmark_worlds" in node.module:
                    raise AssertionError(f"Learner {fname} imports evaluator module {node.module}!")
                for alias in node.names:
                    assert alias.name not in forbidden_imports and not alias.name.endswith("_SEEDS"), (
                        f"Learner {fname} imports forbidden seed/ns symbol {alias.name!r}!"
                    )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "u6_benchmark_worlds" not in alias.name, f"Learner {fname} imports {alias.name}!"
            # Also catch module-qualified attribute accesses (e.g. u6_manifest.U6_DEV_SEEDS, m.U6_V6_NS_*) (Codex P2-5)
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_imports and not node.attr.endswith("_SEEDS"), (
                    f"Learner {fname} accesses forbidden attribute .{node.attr}!"
                )
            # Verify learner algorithm files never inspect/parse raw row_uid strings OR alias/subscript/iterate raw_rows/q_rows/val_uids
            if fname in ("u6_shared_proposer.py", "u6_adaptive_flat.py", "u6_tree_engine.py"):
                if isinstance(node, ast.Attribute) and node.attr == "row_uid":
                    raise AssertionError(f"Learner algorithm {fname} directly accesses .row_uid!")
                if isinstance(node, ast.Name) and node.id == "row_uid":
                    raise AssertionError(f"Learner algorithm {fname} directly references row_uid!")
        if fname in ("u6_shared_proposer.py", "u6_adaptive_flat.py", "u6_tree_engine.py"):
            # Track aliases of raw_rows/q_rows/val_uids and verify they ONLY flow into store.ingest_batch,
            # store.attempt_certification, or len(...) — NEVER subscripted, unpacked, iterated, or wrapped!
            uid_vars = {"raw_rows", "q_rows", "val_uids"}
            changed = True
            while changed:
                changed = False
                for node in ast.walk(tree):
                    if isinstance(node, ast.Assign):
                        # Ignore whitelisted calls that consume raw_rows/val_uids without returning aliases
                        if isinstance(node.value, ast.Call):
                            cfn = (
                                node.value.func.attr if isinstance(node.value.func, ast.Attribute)
                                else (node.value.func.id if isinstance(node.value.func, ast.Name) else "")
                            )
                            if cfn in ("ingest_batch", "attempt_certification", "len"):
                                continue
                        if any(isinstance(n, ast.Name) and n.id in uid_vars for n in ast.walk(node.value)):
                            for tgt in node.targets:
                                for tn in ast.walk(tgt):
                                    if isinstance(tn, ast.Name) and tn.id != "_" and tn.id not in uid_vars:
                                        uid_vars.add(tn.id)
                                        changed = True
            for node in ast.walk(tree):
                if isinstance(node, ast.Subscript):
                    if any(isinstance(n, ast.Name) and n.id in uid_vars for n in ast.walk(node.value)):
                        raise AssertionError(f"Learner algorithm {fname} subscripts raw row/UID container!")
                if isinstance(node, (ast.For, ast.comprehension)):
                    if any(isinstance(n, ast.Name) and n.id in uid_vars for n in ast.walk(node.iter)):
                        raise AssertionError(f"Learner algorithm {fname} iterates over raw row/UID container!")
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.attr if isinstance(node.func, ast.Attribute)
                        else (node.func.id if isinstance(node.func, ast.Name) else "")
                    )
                    if fn_name not in ("ingest_batch", "attempt_certification", "len"):
                        for arg_node in list(node.args) + [kw.value for kw in node.keywords]:
                            if any(isinstance(n, ast.Name) and n.id in uid_vars for n in ast.walk(arg_node)):
                                raise AssertionError(f"Learner algorithm {fname} passes raw row/UID container to {fn_name!r}!")

    # Zero C-libm transcendental calls in u6_interval_cert.py
    cert_src = (u6_dir / "u6_interval_cert.py").read_text(encoding="utf-8")
    cert_tree = ast.parse(cert_src, filename="u6_interval_cert.py")
    forbidden_math = {"exp", "tanh", "sin", "cos", "sqrt", "log", "asin", "atanh"}
    for node in ast.walk(cert_tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math":
            assert node.attr not in forbidden_math, f"Forbidden C-libm call math.{node.attr} in u6_interval_cert.py!"

    # Sanitized learner boundary + strict release_event_idx enforcement (ZERO preload bypass, Codex P1-3)
    w_p2 = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P2")
    eng_p2 = make_u6_engine("U6_Tree_WithPrior", w_p2)
    assert eng_p2.prior_registry.package.is_empty
    eng_p2.ingest_prior_release(w_p2.prior_package.public_delta_for_event(0), current_event_idx=0)
    # Attempting to ingest event-25 delta before event 0 MUST raise ValueError (whether index is 0, omitted, or spoofed as 25!)
    for call_fut in (
        lambda: eng_p2.ingest_prior_release(w_p2.prior_package.public_delta_for_event(25), current_event_idx=0),
        lambda: eng_p2.ingest_prior_release(w_p2.prior_package.public_delta_for_event(25)),
        lambda: eng_p2.ingest_prior_release(w_p2.prior_package.public_delta_for_event(25), current_event_idx=25),
    ):
        fut_rel_blocked = False
        try:
            call_fut()
        except ValueError:
            fut_rel_blocked = True
        assert fut_rel_blocked, "Future prior release at t=25 was NOT rejected before event 0!"
    assert isinstance(eng_p2.prior_registry.package, PublicPriorPackage)
    assert "P2" not in eng_p2.prior_registry.package.package_id
    for tmpl in eng_p2.prior_registry.templates_by_id.values():
        assert not hasattr(tmpl, "truth_is_valid_on_registered_scope")
        assert not hasattr(tmpl, "truth_validity_kind")
    for rel in eng_p2.prior_registry.relations_by_id.values():
        assert not hasattr(rel, "truth_is_valid")
        assert not hasattr(rel, "certified_false_rmse_lo")
        assert not hasattr(rel, "certified_false_method")

    # Committed history + worktree isolation check against ALL sealed U4, U5, and V5 paths!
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
    sealed_v5_prefixes = (
        "Hegel Machine/workflow/01_plan/U6_FROZEN_SPEC_v5.md",
        "Hegel Machine/workflow/02_implementation/u6_g0_receipts.json",
        "Hegel Machine/workflow/03_diagnosis/batch_015",
        "Hegel Machine/workflow/03_diagnosis/batch_016",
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
    wt_paths = [line[3:].strip() for line in stat_res.stdout.splitlines() if len(line) > 3]
    for cp in changed_paths + wt_paths:
        for pref in sealed_prefixes:
            assert not cp.startswith(pref), f"Sealed U4/U5 path modified: {cp}"
    # Check sealed V5 artifacts untouched since V5 reconciliation pin 8d5320062!
    v5_diff = subprocess.run(
        ["git", "diff", "--name-only", "8d5320062..HEAD"],
        cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True,
    )
    v5_changed = [p.strip() for p in v5_diff.stdout.splitlines() if p.strip()] + wt_paths
    for cp in v5_changed:
        for pref in sealed_v5_prefixes:
            assert not cp.startswith(pref), f"Sealed V5 artifact modified after 8d5320062: {cp}"

    return {
        "passed": True,
        "audited_learner_files": learner_files,
        "zero_learner_seed_root_ns_imports": True,
        "interval_cert_zero_libm": True,
        "learner_prior_interface_sanitized": True,
        "committed_history_u4_u5_v5_clean": True,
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
    """Verify V6 non-overlapping 4-outcome verdicts (Track A n=48/16 & Track B Family-4 n=24),
    strict-JSON zero-SE two-sided & directional one-sided margin rules (allow_nan=False),
    9/6-inequality FULL_STREAM_NONREG_OK, CERT_SAFE_ALL_CELLS, & shared-matrix B1 noninterference."""
    # 1. Zero-SE strict-JSON & directional margin checks INCLUDING exact registered n=48 & n=24 (Codex P1-1!)
    z_pos = paired_t_summary([0.05] * 16, "z_pos", floor=0.025)
    z_eq = paired_t_summary([0.025] * 16, "z_eq", floor=0.025)
    z_eq48 = paired_t_summary([0.025] * 48, "z_eq48", floor=0.025)
    z_eq24 = paired_t_summary([0.025] * 24, "z_eq24", floor=0.025)
    z_below = paired_t_summary([0.015] * 16, "z_below", floor=0.025)
    z_zero = paired_t_summary([0.0] * 16, "z_zero", floor=0.025)
    z_neg = paired_t_summary([-0.03] * 16, "z_neg", floor=0.025)
    assert z_pos.t_stat is None and z_pos.t_stat_infinite == "+inf" and z_pos.p_value == 0.0
    assert z_pos.p_margin_one_sided == 0.0 and z_pos.t_margin is None and z_pos.t_margin_infinite == "+inf"
    for z_e in (z_eq, z_eq48, z_eq24):
        assert z_e.mean == 0.025 and z_e.se == 0.0
        assert z_e.p_margin_one_sided == 1.0 and z_e.t_margin == 0.0 and z_e.t_margin_infinite is None
        assert z_e.status == "PASS_CONTRAST", f"Constant floor-equal contrast misclassified: {z_e}"
    assert z_below.p_margin_one_sided == 1.0 and z_below.t_margin is None and z_below.t_margin_infinite == "-inf"
    assert z_zero.p_value == 1.0 and z_zero.t_stat == 0.0 and z_zero.p_margin_one_sided == 1.0
    assert z_neg.t_stat is None and z_neg.t_stat_infinite == "-inf" and z_neg.p_value == 0.0
    json.dumps([z.__dict__ for z in (z_pos, z_eq, z_eq48, z_eq24, z_below, z_zero, z_neg)], allow_nan=False)

    # 1b. Independent Holm-Bonferroni discrimination test (identity p-value pass-through FAILS this!) (Codex P2-5)
    raw_ps = [0.010, 0.018, 0.020, 0.022]
    fake_res = [
        PairedContrastResult(f"c{i}", 48, 0.03, 0.01, 0.01, 0.05, 3.0, p, None, None, 0.025, 0.1, 0.5, None, "PASS_CONTRAST")
        for i, p in enumerate(raw_ps)
    ]
    holm_out = apply_holm_bonferroni(fake_res)
    exp_holm = [0.040, 0.054, 0.054, 0.054]
    for r_h, exp_p in zip(holm_out, exp_holm):
        assert abs(r_h.holm_adj_p - exp_p) < 1e-12, f"Holm mismatch: {r_h.holm_adj_p} vs {exp_p}"
    assert [r_h.status for r_h in holm_out] == [
        "PASS_CONTRAST", "UNCERTAIN_CONTRAST", "UNCERTAIN_CONTRAST", "UNCERTAIN_CONTRAST"
    ]

    # 2. Track-A V6 4-outcome matrix (n = 48)
    n = 48
    base_pos = [0.05 + 0.002 * ((i % 5) - 2) for i in range(n)]
    flat_pos = [0.001 + 0.002 * ((i % 5) - 2) for i in range(n)]

    def _make_v6_payload(**overrides):
        contrasts = {k: list(base_pos) for k, _ in V6_TRACK_A_FAMILY1_CONTRASTS}
        for k, _ in V6_TRACK_A_FAMILY2_CONTRASTS:
            contrasts[k] = list(base_pos)
        for k in V6_TRACK_A_FAMILY3_GAMMA_NAMES:
            contrasts[k] = list(base_pos)
        for k in V6_TRACK_A_NONREG_9_NAMES:
            contrasts[k] = list(flat_pos)
        contrasts["DH_P3_noninf_U_all"] = list(flat_pos)
        cell_metrics = {
            f"{cond}__{arm}": {"certificate_coverage": 0.85, "operational_cert_error_rate": 0.01, "affected_runs": 1}
            for cond in U6_V6_TRACK_A_CONDITIONS
            for arm in U6_ALL_ARMS
        }
        p = {
            "g0_all_16_passed": True,
            "primary_contract_errors": 0,
            "expected_n": n,
            "contrasts": contrasts,
            "cell_cert_metrics": cell_metrics,
            "b1_noninterference_violations_all_6_arms_p2": 0,
            "b1_noninterference_violations_all_6_arms_p4": 0,
            "dh_p2_false_rel_revoked": 92, "dh_p2_false_rel_total": 96,
            "dh_p2_valid_prior_destroyed": 2, "dh_p2_valid_prior_total": 240,
            "dh_p4_false_rel_revoked": 86, "dh_p4_false_rel_total": 96,
            "dh_p4_valid_prior_destroyed": 2, "dh_p4_valid_prior_total": 240,
            "dh_p3_solves_ratio": 1.05, "dh_p3_evals_ratio": 1.05,
        }
        p.update(overrides)
        return p

    r_pass_full = evaluate_v6_track_a_gates(_make_v6_payload())
    assert r_pass_full["verdict"] == "PASS_FULL_HIERARCHY"
    json.dumps(r_pass_full, allow_nan=False)

    # Zero-SE positive payload must still produce strict JSON (allow_nan=False)
    p_zse = _make_v6_payload()
    p_zse["contrasts"]["DH_P1_delta_hier_WP"] = [0.04] * n
    r_zse = evaluate_v6_track_a_gates(p_zse)
    assert r_zse["verdict"] == "PASS_FULL_HIERARCHY"
    json.dumps(r_zse, allow_nan=False)

    # PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY via Holm multiplicity rejection on Family 2:
    # Construct Family-2 vectors with raw two-sided p ≈ 0.020 < 0.05 & CI_lo > 0 & mean = 0.030 >= 0.025:
    # identity adjustment would falsely pass PASS_FULL_HIERARCHY, while true Holm (4 * 0.020 = 0.080 >= 0.05) rejects!
    half_amp = 0.030 / (2.40 / math.sqrt(n - 1))
    border_vec = [0.030 + (half_amp if i % 2 == 0 else -half_amp) for i in range(n)]
    bs_chk = paired_t_summary(border_vec, "border", floor=0.025)
    assert bs_chk.ci_low > 0.0 and bs_chk.mean >= 0.025 and 0.015 < bs_chk.p_value < 0.030
    p_holm_disc = _make_v6_payload()
    for k_f2, _ in V6_TRACK_A_FAMILY2_CONTRASTS:
        p_holm_disc["contrasts"][k_f2] = list(border_vec)
    r_holm_disc = evaluate_v6_track_a_gates(p_holm_disc)
    assert r_holm_disc["verdict"] == "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY", (
        f"Holm discrimination failed: got {r_holm_disc['verdict']}"
    )

    # PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY (F1 passes, F2 focal fails/uncertain)
    p_comp = _make_v6_payload()
    p_comp["contrasts"]["DH_P1_delta_hier_NoP"] = list(flat_pos)
    assert evaluate_v6_track_a_gates(p_comp)["verdict"] == "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY"

    # INCONCLUSIVE (F1 uncertain without HARD_FAIL)
    p_inc = _make_v6_payload()
    p_inc["contrasts"]["DH_P4_delta_prior_core"] = [0.005 + 0.03 * (1 if i % 2 == 0 else -1) for i in range(n)]
    assert evaluate_v6_track_a_gates(p_inc)["verdict"] == "INCONCLUSIVE"

    # Constant equality at exact floor [0.025]*48 on DH_P1_delta_prior_core clears floor cleanly (P1-1)!
    p_eq_floor = _make_v6_payload()
    p_eq_floor["contrasts"]["DH_P1_delta_prior_core"] = [0.025] * n
    assert evaluate_v6_track_a_gates(p_eq_floor)["verdict"] == "PASS_FULL_HIERARCHY"

    # FAIL on F1 floor miss (DH_P1_delta_rev_vs_flat has floor=0.035), 9-inequality nonreg fail,
    # affected_runs=4 > 3/48, extra certification cell, wrong revocation totals, B1 viol, missing cell (P2-4)
    p_fl = _make_v6_payload()
    p_fl["contrasts"]["DH_P1_delta_rev_vs_flat"] = [0.025] * n
    assert evaluate_v6_track_a_gates(p_fl)["verdict"] == "FAIL"

    p_extra_cell = _make_v6_payload()
    p_extra_cell["cell_cert_metrics"]["EXTRA__CELL"] = {
        "certificate_coverage": 0.0, "operational_cert_error_rate": 1.0, "affected_runs": 999
    }
    p_extra_cell["cell_cert_metrics"][123] = {
        "certificate_coverage": 0.0, "operational_cert_error_rate": 1.0, "affected_runs": 999
    }
    assert evaluate_v6_track_a_gates(p_extra_cell)["verdict"] == "FAIL"
    assert evaluate_v6_track_a_gates(_make_v6_payload(dh_p2_false_rel_revoked=1, dh_p2_false_rel_total=1))["verdict"] == "FAIL"
    assert evaluate_v6_track_a_gates(_make_v6_payload(dh_p2_valid_prior_destroyed=0, dh_p2_valid_prior_total=1))["verdict"] == "FAIL"

    for nr_key in (V6_TRACK_A_NONREG_9_NAMES[0], V6_TRACK_A_NONREG_9_NAMES[-1]):
        p_nr = _make_v6_payload()
        p_nr["contrasts"][nr_key] = [-0.02] * n
        assert evaluate_v6_track_a_gates(p_nr)["verdict"] == "FAIL"

    p_aff = _make_v6_payload()
    p_aff["cell_cert_metrics"]["DH_P2__AdaptiveFlat_NoPrior_MatchedRevision"]["affected_runs"] = 4
    assert evaluate_v6_track_a_gates(p_aff)["verdict"] == "FAIL"

    assert evaluate_v6_track_a_gates(_make_v6_payload(max_affected_runs_allowed=4))["verdict"] == "FAIL"
    assert evaluate_v6_track_a_gates(_make_v6_payload(b1_noninterference_violations_all_6_arms_p4=1))["verdict"] == "FAIL"
    p_miss = _make_v6_payload()
    del p_miss["cell_cert_metrics"]["EL_P1__U6_Tree_WithPrior"]
    assert evaluate_v6_track_a_gates(p_miss)["verdict"] == "FAIL"

    # Dev n=16 mode enforces affected_runs <= 1/16 and exact 2n=32 / 5n=80 revocation totals
    p_dev = _make_v6_payload(
        allow_dev_n=True,
        expected_n=16,
        dh_p2_false_rel_revoked=31, dh_p2_false_rel_total=32,
        dh_p2_valid_prior_destroyed=0, dh_p2_valid_prior_total=80,
        dh_p4_false_rel_revoked=29, dh_p4_false_rel_total=32,
        dh_p4_valid_prior_destroyed=0, dh_p4_valid_prior_total=80,
    )
    p_dev["contrasts"] = {k: v[:16] for k, v in p_dev["contrasts"].items()}
    assert evaluate_v6_track_a_gates(p_dev)["verdict"] == "PASS_FULL_HIERARCHY"
    p_dev["cell_cert_metrics"]["DH_P1__U6_Tree_NoPrior"]["affected_runs"] = 2
    assert evaluate_v6_track_a_gates(p_dev)["verdict"] == "FAIL"

    # 3. Track-B V6 Family-4 4-outcome matrix (n = 24, 6-inequality nonreg, 24 cells <= 1/24)
    nb = 24
    pos_b = [0.05 + 0.002 * ((i % 5) - 2) for i in range(nb)]
    zero_b = [0.001 + 0.002 * ((i % 5) - 2) for i in range(nb)]
    tb_p = {
        "g0_all_16_passed": True,
        "primary_contract_errors": 0,
        "expected_n": nb,
        "contrasts": {
            **{k: list(pos_b) for k, _ in V6_TRACK_B_FAMILY4_CONTRASTS},
            **{k: list(zero_b) for k in V6_TRACK_B_NONREG_6_NAMES},
            "TB_DH_P3_noninf_U_all": list(zero_b),
        },
        "cell_cert_metrics": {
            f"{cond}__{arm}": {"certificate_coverage": 0.85, "operational_cert_error_rate": 0.01, "affected_runs": 1}
            for cond in U6_V6_TRACK_B_CONDITIONS
            for arm in U6_ALL_ARMS
        },
        "b1_noninterference_violations_all_6_arms_tb_p2": 0,
        "tb_dh_p2_false_rel_revoked": 23, "tb_dh_p2_false_rel_total": 24,
        "tb_dh_p2_valid_prior_destroyed": 1, "tb_dh_p2_valid_prior_total": 120,
        "tb_dh_p3_solves_ratio": 1.04, "tb_dh_p3_evals_ratio": 1.04,
    }
    r_tb_full = evaluate_v6_track_b_gates(tb_p)
    assert r_tb_full["verdict"] == "PASS_FULL_HIERARCHY"
    json.dumps(r_tb_full, allow_nan=False)

    tb_no_hier = json.loads(json.dumps(tb_p))
    tb_no_hier["contrasts"]["TB_DH_P2_delta_hier_WP"] = list(zero_b)
    assert evaluate_v6_track_b_gates(tb_no_hier)["verdict"] == "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY"

    tb_nr_fail = json.loads(json.dumps(tb_p))
    tb_nr_fail["contrasts"][V6_TRACK_B_NONREG_6_NAMES[-1]] = [-0.02] * nb
    assert evaluate_v6_track_b_gates(tb_nr_fail)["verdict"] == "FAIL"

    # Track-B exact 24-cell & n/5n denominator rejections (Codex P2-4)
    tb_extra = json.loads(json.dumps(tb_p))
    tb_extra["cell_cert_metrics"]["EXTRA__TB"] = {
        "certificate_coverage": 0.0, "operational_cert_error_rate": 1.0, "affected_runs": 999
    }
    assert evaluate_v6_track_b_gates(tb_extra)["verdict"] == "FAIL"
    tb_bad_denom = json.loads(json.dumps(tb_p))
    tb_bad_denom["tb_dh_p2_false_rel_revoked"] = 1
    tb_bad_denom["tb_dh_p2_false_rel_total"] = 1
    assert evaluate_v6_track_b_gates(tb_bad_denom)["verdict"] == "FAIL"

    # 4. Shared-matrix B1 noninterference rule: width-only wire re-encoding is NOT interference,
    #    AND actual runner detects a real post-E05 B1 perturbation! (Codex P2-5)
    d_small = CodingDictionary.build(active_concepts=[ConceptSnapshotEntry("c1", 1, 1, (2.0, 0.5))])
    d_large = CodingDictionary.build(
        active_concepts=[
            ConceptSnapshotEntry("c1", 1, 1, (2.0, 0.5)),
            ConceptSnapshotEntry("c2", 2, 0, (0.0,)),
            ConceptSnapshotEntry("c3", 3, 0, (0.0,)),
        ]
    )
    m_b1 = ModelState((BranchState("01", 1, (OrbitMember((0,), 0),), (2.0, 0.5), (), 0, False),))
    m_dec_s, bits_s, _, sha_s = wire_roundtrip(m_b1, d_small)
    m_dec_l, bits_l, _, sha_l = wire_roundtrip(m_b1, d_large)
    assert sha_s != sha_l  # Different wire bit-width!
    X_pr = np.array([[0.5, 0.1, 0.2, 0.3], [-0.5, 0.2, 0.3, 0.4]], dtype=np.float64)
    assert u6_coding_and_eb.ast_structure_digest(m_dec_s) == u6_coding_and_eb.ast_structure_digest(m_dec_l)
    assert u6_coding_and_eb.decoded_params_digest(m_dec_s) == u6_coding_and_eb.decoded_params_digest(m_dec_l)
    assert float(np.max(np.abs(predict_decoded_model(m_dec_s, X_pr) - predict_decoded_model(m_dec_l, X_pr)))) == 0.0

    # Runner-level B1 noninterference positive + negative control on public DH_P2
    w_b1_ctrl = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P2")
    r_b1_clean = run_single_lineage_arm(w_b1_ctrl, "U6_Tree_WithPrior", audit_formal_p_in=False)
    assert r_b1_clean["sibling_b_noninterference_violations"] == 0 and r_b1_clean["b1_shared_matrix_max_abs_pred_diff"] == 0.0
    eng_sab = make_u6_engine("U6_Tree_WithPrior", w_b1_ctrl)
    orig_obs = eng_sab.observe_event

    def _sabotaged_observe(event_idx, event_id, domain_id, raw_rows, allow_active_queries, query_callback=None):
        tel_out = orig_obs(event_idx, event_id, domain_id, raw_rows, allow_active_queries, query_callback)
        if event_id == "E05_A1_high_aufhebung" and "B1" in eng_sab.deployed:
            b1_d = eng_sab.deployed["B1"]
            bad_m = ModelState((BranchState("00", 0, (OrbitMember((), 0),), (9.5,)),))
            eng_sab.deployed["B1"] = replace(b1_d, model=bad_m)
        return tel_out

    eng_sab.observe_event = _sabotaged_observe  # type: ignore[method-assign]
    with patch("hegel_machine.u6.u6_runner.make_u6_engine", return_value=eng_sab):
        r_b1_sab = run_single_lineage_arm(w_b1_ctrl, "U6_Tree_WithPrior", audit_formal_p_in=False)
    assert r_b1_sab["sibling_b_noninterference_violations"] == 1 and r_b1_sab["b1_shared_matrix_max_abs_pred_diff"] > 0.0

    return {"passed": True, "fixtures_verified": 28, "holm_discrimination_verified": True, "runner_b1_control_verified": True}


def _check_13_single_lineage_6arm_fair_budget_smoke() -> Dict[str, Any]:
    """End-to-end 1-lineage V6 6-arm smoke on u6_v6_public_fixtures (DH_P2 & TB_DH_P2) +
    36/160/360/256 ceilings + ancestor preservation + ordinary Flat full-36 + uncertified B1 protection."""
    w_a = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P2")
    w_b = build_v6_track_b_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "TB_DH_P2")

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
            assert res["formal_p_in_audit"]["certified_receipts_audited"] == n_cert_issued
            ledger = res["prior_ledger"]
            with_prior = "WithPrior" in arm
            false_total = registered_false_relations if with_prior else 0
            expected_counts = {
                "false_relation_total": false_total,
                "false_relation_revoked": false_total,
                "valid_prior_total": 5 if with_prior else 0,
                "valid_prior_destroyed": 0,
                "valid_exact_destroyed": 0,
                "valid_limiting_destroyed": 0,
                "valid_relations_revoked": 0,
            }
            for field, expected in expected_counts.items():
                assert ledger[field] == expected, (track_key, arm, field, ledger[field], expected)
            summary[track_key][arm] = {
                "u_all": round(res["u_all"], 4),
                "u_core": round(res["u_core"], 4),
                "u_rev": round(res["u_rev"], 4),
                "total_solves": res["compute"]["total_solves"],
                "total_cand_evals": res["compute"]["total_candidate_evals"],
                "certified_receipts_audited": n_cert_issued,
                "wall_ms": round(res["compute"]["wall_ms"], 1),
                "false_rel_revoked": ledger["false_relation_revoked"],
                "false_rel_total": ledger["false_relation_total"],
                "valid_prior_total": ledger["valid_prior_total"],
                "valid_destroyed": ledger["valid_prior_destroyed"],
            }

    # Explicit ancestor preservation check in U6_Tree_WithPrior after E05/E06 high-field sublation
    tree_anc = U6TreeEngine("U6_Tree_WithPrior", use_prior=True)
    dq_anc: Dict[str, int] = {}
    c_low_id = None
    low_receipt = None
    for ev in w_a.events:
        tree_anc.ingest_prior_release(w_a.prior_package.public_delta_for_event(ev.event_idx))

        def _cb_anc(dom_id: str, X_q: np.ndarray, _qi: int, _ei: int = ev.event_idx):
            dq_anc[dom_id] = dq_anc.get(dom_id, 0) + 1
            return w_a.query_oracle(dom_id, X_q, dq_anc[dom_id], event_idx=_ei)

        tree_anc.observe_event(
            ev.event_idx, ev.spec.event_id, ev.spec.target_domain, ev.rows,
            ev.spec.allow_active_queries, _cb_anc if ev.spec.allow_active_queries else None,
        )
        if ev.spec.event_id == "E01_A1_low_abundant":
            c_low_id = tree_anc.routing_table.get("A1")
            assert c_low_id is not None and c_low_id in tree_anc.nodes
            low_receipt = tree_anc.nodes[c_low_id].origin_receipt
        elif ev.spec.event_id == "E05_A1_high_aufhebung":
            c_high_id = tree_anc.routing_table.get("A1")
            assert c_high_id is not None and c_high_id != c_low_id
            assert c_low_id in tree_anc.nodes, "Sublated ancestor C_low was deleted from I_active!"
            assert c_low_id in tree_anc.sublates_edges.get(c_high_id, set()), "sublates pointer C_high -> C_low missing!"
            probe = ev.probes[0].X_probe
            assert tree_anc.predict_domain("A1", probe)[1]
            with patch.dict(tree_anc.nodes):
                del tree_anc.nodes[c_low_id]
                assert not tree_anc.predict_domain("A1", probe)[1]
        elif ev.spec.event_id == "E06_A1_high_confirm":
            assert c_low_id in tree_anc.nodes
            assert tree_anc.nodes[c_low_id].origin_receipt is low_receipt and low_receipt.certified is True
            dictionary = tree_anc._build_dictionary()
            assert dictionary.active_concepts[dictionary.active_index(c_low_id)].concept_id == c_low_id
            break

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
    bud_t22.screen_evals_used = U6_MAX_SCREEN_EVALS_PER_EVENT - 77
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


def _check_15_v6_zero_leakage_codec_and_e4() -> Dict[str, Any]:
    """V6 G0 #15: Counterfactual 0.000-bit prior-payload invariance, zero-covariate-tell Track-A pool,
    E4 non-shadowed receipt digest, recoverable dictionary snapshots across power-of-2 widths &
    ordinary-Flat overwrites, prefix-monotone rebinding rejection, retained retired I_prior entries,
    and E2 cached TRAIN residual reuse & charging (V6 §6 Row 15)."""
    ring = V6StreamKeyRing.for_public_namespace(U6_V6_NS_PUBLIC_FIXTURES)

    # (a) Counterfactual Prior-Payload Invariance across ALL 6 H_A in DH_P1..P4 & DL_P1
    for cond in ("DH_P1", "DH_P2", "DH_P3", "DH_P4", "DL_P1"):
        e_auf = 25 if cond.startswith("DH") else 7
        ref_pre = None
        for ha_tid in TRACK_A_COUPLED_TYPE_IDS:
            w = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 2, cond, key_ring=ring, ha_type_override=ha_tid)
            pre = w.prior_package.public_prefix_for_event(e_auf - 1)
            if ref_pre is None:
                ref_pre = pre
            else:
                assert pre == ref_pre, f"Counterfactual H_A leakage on {cond} (H_A={ha_tid})!"

    # NoPrior ingest_prior_release strict no-op across all 3 architectures
    w_p1 = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1", key_ring=ring)
    delta0 = w_p1.prior_package.public_delta_for_event(0)
    assert not delta0.is_empty
    for eng_np in (
        U6TreeEngine("U6_Tree_NoPrior", use_prior=False),
        AdaptiveFlatEngine("AdaptiveFlat_NoPrior", use_prior=False, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_NoPrior_MatchedRevision", use_prior=False, matched_revision=True),
    ):
        eng_np.ingest_prior_release(delta0)
        assert eng_np.prior_registry.package.is_empty and len(eng_np._build_dictionary().prior_templates) == 0

    # Strict domain-hint fit eligibility blocks cross-domain leakage
    reg_dh = PriorQuarantineRegistry(delta0)
    t_c1 = reg_dh.templates_by_id["T_C1"]
    assert reg_dh.is_template_publicly_applicable(t_c1, "C1", 0)
    assert not reg_dh.is_template_publicly_applicable(t_c1, "A1", 0)

    # (b) Zero-Covariate-Tell Track-A Pool: identical 4D sampling box/perm across all 11 pool domains
    d_a1 = w_p1.domains["A1"]
    for pub_id in w_p1.sibling_public_ids + w_p1.distractor_public_ids:
        dm = w_p1.domains[pub_id]
        eff_lo = dm.sample_low_box if dm.sample_low_box is not None else dm.low_box
        eff_hi = dm.sample_high_box if dm.sample_high_box is not None else dm.high_box
        eff_perm = dm.sample_cov_perm if dm.sample_cov_perm is not None else dm.cov_perm
        assert eff_lo == d_a1.low_box and eff_hi == d_a1.high_box and eff_perm == d_a1.cov_perm

    # Separate verification of support_shifted / TRAIN-window reset vs domain_epoch_id
    st_sh = DomainEvidenceStore("D_sh", 0)
    r_lo = [(f"sh_lo_{i:02d}", (0.1 + 0.01 * i, 0.01 * i, 0.2, 0.3), 1.0) for i in range(6)]
    _, _, s0 = st_sh.ingest_batch(r_lo, event_idx=0)
    assert not s0 and st_sh.domain_epoch_id == 0 and st_sh.get_train_arrays()[0].shape[0] == 6
    r_hi = [(f"sh_hi_{i:02d}", (0.1 + 0.01 * i, 1.5 + 0.05 * i, 0.2, 0.3), 2.0) for i in range(8)]
    _, _, s1 = st_sh.ingest_batch(r_hi, event_idx=1)
    assert s1 and st_sh.domain_epoch_id == 1 and st_sh.get_train_arrays()[0].shape[0] == 8  # TRAIN window reset!
    st_sh.increment_epoch(reset_train_window=False)
    assert st_sh.domain_epoch_id == 2 and st_sh.get_train_arrays()[0].shape[0] == 8  # epoch bump without TRAIN reset!

    # (c) E4: Non-shadowing receipt digest
    assert u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest
    eng_e4 = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
    eng_e4.observe_event(0, "e4_ev", "A1", w_p1.events[0].rows, True)
    dep_e4 = eng_e4.deployed["A1"]
    assert dep_e4.active_receipt is not None
    assert dep_e4.active_receipt.scope_guard_digest == u6_coding_and_eb.scope_guard_digest(dep_e4.model)

    # (d) Recoverable Dictionary Snapshots across power-of-2 bit-width transitions (1->2->3->5),
    #     all 3 source_tags (00/01/10), unresolved orbits, mid-stream releases (DH_P3 & Track B),
    #     historical decoding AFTER ordinary-Flat overwrite, rebinding rejection, retained retired entries,
    #     and E2 cached TRAIN residual reuse & charging!
    m_00 = ModelState((BranchState("00", 1, (OrbitMember((0,), 0),), (1.5, -0.5)),))
    m_01 = ModelState((BranchState("01", 1, (OrbitMember((0,), 0),), (1.5, -0.5), (), 0, False),))
    m_10_orb = ModelState((BranchState("10", 9, (OrbitMember((0, 1), 0), OrbitMember((1, 2), 1)), (1.0, 2.0, 0.0), (), 0, True),))
    for k_sz in (1, 2, 3, 5):
        act_list = [ConceptSnapshotEntry(f"c{i}", i + 1, 1, (1.5, -0.5)) for i in range(k_sz)]
        pri_list = [PriorSnapshotEntry(f"P{i:02d}", "v1", 9, release_event_idx=i) for i in range(k_sz)]
        dic_k = CodingDictionary.build(act_list, pri_list)
        for m_x in (m_00, m_01, m_10_orb):
            m_d, bits_x, _, _ = wire_roundtrip(m_x, dic_k)
            assert m_d == m_x and decode_bits(bits_x, dic_k) == m_x

    # Mid-stream releases (DH_P3 & TB_DH_P3) strictly append in I_prior without shifting t=0 indices!
    for w_ms, rel_ev in (
        (build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P3", key_ring=ring), 25),
        (build_v6_track_b_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "TB_DH_P3", key_ring=ring), 19),
    ):
        reg_ms = PriorQuarantineRegistry(w_ms.prior_package.public_delta_for_event(0))
        d_pre = CodingDictionary.build(prior_templates=reg_ms.prior_snapshot_entries)
        # Retire G_1 on B1 and verify it remains wire-addressable in I_prior after mid-stream release!
        reg_ms.retire_template_scoped("G_1", "B1", "high")
        reg_ms.ingest_release(w_ms.prior_package.public_delta_for_event(rel_ev), current_event_idx=rel_ev)
        d_post = CodingDictionary.build(prior_templates=reg_ms.prior_snapshot_entries)
        assert d_post.prior_templates[: len(d_pre.prior_templates)] == d_pre.prior_templates
        assert d_post.prior_index("G_1", "v1") == d_pre.prior_index("G_1", "v1")
        assert d_post.prior_index("G_0", "v1") == len(d_post.prior_templates) - 1

    # Ordinary Flat overwrite: historical wire_bits STILL decode bit-for-bit from dictionary_snapshots!
    flat_ov = AdaptiveFlatEngine("AdaptiveFlat_NoPrior", use_prior=False, matched_revision=False)
    x_ov = (0.3, 0.4, 0.5, 0.6)
    x_ov_shift = (1.5, 1.6, 0.5, 0.6)
    flat_ov.observe_event(0, "ov_a0", "A", [(f"ov_a0_{i}", x_ov, 0.0) for i in range(27)], False)
    old_c = flat_ov.domain_latest_concept_id["A"]
    flat_ov.observe_event(1, "ov_b0", "B", [(f"ov_b0_{i}", x_ov, 0.0) for i in range(6)], False)
    dep_b_hist = flat_ov.deployed["B"]
    assert dep_b_hist.concept_id == old_c
    # Support-shifted abundant event certifies a new concept on A, overwriting old_c in flat_ov.concepts!
    flat_ov.observe_event(2, "ov_a1", "A", [(f"ov_a1_{i}", x_ov_shift, 1.5) for i in range(27)], False)
    assert old_c not in flat_ov.concepts  # Overwritten in live archive!
    assert flat_ov.decode_deployed_wire("B") == dep_b_hist.model  # Still 100% decodable from snapshot!

    # Reference-identity rebinding rejection + cached TRAIN residual reuse (0 vs +1 cand_eval)
    rng_c = np.random.default_rng(U6_UNIT_G0_SEEDS[15])
    X_c = rng_c.uniform(-1.5, 1.5, size=(10, 4))
    y_c = 2.0 * X_c[:, 0] + 0.5
    c_new = ConceptSnapshotEntry("c_new", 2, 1, (2.0, 0.5))
    c_old = ConceptSnapshotEntry("c_old", 1, 0, (0.0,))
    dic_ok = CodingDictionary.build(active_concepts=[c_old, c_new])
    dic_rebound = CodingDictionary.build(active_concepts=[ConceptSnapshotEntry("c_tampered", 1, 0, (0.0,)), c_new])
    m_inc_01 = ModelState((BranchState("01", 0, (OrbitMember((), 0),), (0.0,), (), 0, False),))
    rebind_raised = False
    try:
        evaluate_and_select_retro_mdl(
            c_new, 1, (0,), dic_rebound, X_c, y_c, "uid_sha", m_inc_01, ("c_old",), tuple(float(v) for v in y_c), "uid_sha",
            EventBudgetTracker(32, 136, 224, 32),
        )
    except RuntimeError:
        rebind_raised = True
    assert rebind_raised, "Rebound ref_index was NOT rejected!"

    b_cached = EventBudgetTracker(32, 136, 224, 32)
    r_cached = evaluate_and_select_retro_mdl(
        c_new, 1, (0,), dic_ok, X_c, y_c, "uid_sha", m_inc_01, ("c_old",), tuple(float(v) for v in y_c), "uid_sha", b_cached
    )
    b_uncached = EventBudgetTracker(32, 136, 224, 32)
    r_uncached = evaluate_and_select_retro_mdl(
        c_new, 1, (0,), dic_ok, X_c, y_c, "uid_sha", m_inc_01, ("c_old",), None, "uid_old", b_uncached
    )
    assert r_cached.updated and r_uncached.updated
    assert b_cached.retro_cand_evals_used == 1 and b_uncached.retro_cand_evals_used == 2

    # (e) Atomic ingest_release rollback & intra-batch duplicate rejection (Codex P1-4),
    #     '@' identity aliasing rejection (P2-2), FitResult.train_uids_sha256 provenance (P2-3),
    #     and event-indexed release filtering in wire/fit/relation/retrieval (P1-3)!
    t_b0 = PublicPriorTemplateSpec("B_tmpl", "v1", 1, (0,), "D1", "high", 0, None, release_event_idx=0)
    t_a0 = PublicPriorTemplateSpec("A_tmpl", "v1", 1, (0,), "D1", "high", 0, None, release_event_idx=0)
    reg_atom = PriorQuarantineRegistry(PublicPriorPackage("p0", (t_b0,), ()))
    snap_before = (reg_atom.package, dict(reg_atom.templates_by_id), reg_atom.prior_snapshot_entries)
    prefix_rejected = False
    try:
        reg_atom.ingest_release(PublicPriorPackage("p1", (t_a0,), ()), current_event_idx=0)
    except RuntimeError:
        prefix_rejected = True
    assert prefix_rejected
    assert (reg_atom.package, dict(reg_atom.templates_by_id), reg_atom.prior_snapshot_entries) == snap_before
    dup_rejected = False
    try:
        reg_atom.ingest_release(PublicPriorPackage("dup", (t_a0, t_a0), ()), current_event_idx=0)
    except ValueError:
        dup_rejected = True
    assert dup_rejected and (reg_atom.package, dict(reg_atom.templates_by_id), reg_atom.prior_snapshot_entries) == snap_before

    for bad_ctor in (
        lambda: PriorSnapshotEntry("T@v", "1", 1, 0),
        lambda: PriorSnapshotEntry("T", "v@1", 1, 0),
        lambda: PublicPriorTemplateSpec("T@v", "1", 1, (0,)),
        lambda: PriorTemplateSpec("T", "v@1", 1, (0,)),
    ):
        at_rej = False
        try:
            bad_ctor()
        except ValueError:
            at_rej = True
        assert at_rej, "Reserved '@' character not rejected in prior template identity!"

    fit_prov = fit_template_surrogate_and_decode(
        1, (0,), (OrbitMember((0,), 0),), False, "00", None, dic_ok, X_c, y_c, train_uids_sha256="sha_prov_test"
    )
    assert fit_prov.train_uids_sha256 == "sha_prov_test" and fit_prov.train_residuals is not None
    out_prov = propose_for_domain(
        "D_prov", 0, X_c, y_c, dic_ok, None, EventBudgetTracker(36, 160), train_uids_sha256="sha_prov_prop"
    )
    assert out_prov.winner.fit_result.train_uids_sha256 == "sha_prov_prop"

    # Preloaded multi-event registry queried at event 0 MUST hide release_event_idx=25 everywhere!
    reg_pre = PriorQuarantineRegistry(w_p1.prior_package.to_public())
    assert all(e.release_event_idx <= 0 for e in reg_pre.prior_snapshot_entries_for_event(0))
    t_ah = reg_pre.templates_by_id["T_A_high"]
    assert t_ah.release_event_idx == 25
    assert not reg_pre.is_template_publicly_applicable(t_ah, "A1", 0, current_event_idx=0)
    assert len(reg_pre.untested_relations_for_domain("A1", 0, current_event_idx=0)) == 0
    assert len(reg_pre.active_domain_links("A1", current_event_idx=0)) == 0

    # Relation released at event 0 whose target template is released at event 25 MUST NOT produce event-0 link! (P1-3)
    t_unrel_a = PublicPriorTemplateSpec("T_src", "v1", 1, (0,), "D_src", "high", 0, None, release_event_idx=25)
    t_unrel_b = PublicPriorTemplateSpec("T_tgt", "v1", 1, (0,), "D_tgt", "high", 0, None, release_event_idx=25)
    r_early_1 = PublicPriorRelationSpec("r_e1", "T_src", "T_tgt", "D_tgt", "high", 0, release_event_idx=0)
    r_early_2 = PublicPriorRelationSpec("r_e2", "T_src", "T_src", "D_src", "high", 0, release_event_idx=0)
    reg_unrel = PriorQuarantineRegistry(PublicPriorPackage("unrel", (t_unrel_a, t_unrel_b), (r_early_1, r_early_2)))
    assert len(reg_unrel.active_domain_links("D_src", current_event_idx=0)) == 0
    assert "D_tgt" in reg_unrel.active_domain_links("D_src", current_event_idx=25)

    return {
        "passed": True,
        "counterfactual_6_ha_invariance_verified": True,
        "track_a_pool_matched_4d_verified": True,
        "e4_unshadowed_scope_guard_digest": True,
        "recoverable_snapshots_and_flat_overwrite_decode": True,
        "atomic_ingest_and_at_ban_and_uid_prov_verified": True,
        "e2_cached_vs_uncached_cand_evals": [b_cached.retro_cand_evals_used, b_uncached.retro_cand_evals_used],
    }


def _check_16_v6_6arm_selector_separation_and_metering() -> Dict[str, Any]:
    """V6 G0 #16: 6-arm + GraphDisabled_Diag smoke (DH_P1, EL_P1, TB_DH_P1), freeze-heavy main &
    E2 charge-before-work admission fixtures (1-cand-left skip-to-cached, absent incumbent, empty pool),
    atomic Tree main & accepted-retro aux_eval metering (observed at next donor event), reused-donor
    retro trigger parity, exact bit-for-bit GraphDisabled_Diag == MatchedRevision parity INCLUDING
    through accepted transfers, and verified public Phase-A Tier-1 Aufhebung blanket separation!"""
    ring = V6StreamKeyRing.for_public_namespace(U6_V6_NS_PUBLIC_FIXTURES)

    # 1. End-to-end smoke across ALL 6 primary arms + BOTH GraphDisabled_Diag arms on DH_P1, EL_P1, TB_DH_P1
    all_8_arms = U6_ALL_ARMS + U6_V6_DEV_DIAG_ARMS
    smoke_8: Dict[str, Dict[str, float]] = {}
    for label, world in (
        ("DH_P1", build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1", key_ring=ring)),
        ("EL_P1", build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "EL_P1", key_ring=ring)),
        ("TB_DH_P1", build_v6_track_b_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "TB_DH_P1", key_ring=ring)),
    ):
        smoke_8[label] = {}
        for arm in all_8_arms:
            r = run_single_lineage_arm(world, arm, lineage_idx=0, audit_formal_p_in=False)
            assert len(r["contract_errors"]) == 0, f"{label} {arm}: {r['contract_errors']}"
            assert r["sibling_b_noninterference_violations"] == 0
            for t in r["event_telemetry"]:
                assert t["solves_used"] <= U6_MAX_SOLVES_PER_EVENT
                assert t["candidate_evals_used"] <= U6_MAX_CANDIDATE_EVALS_PER_EVENT
                assert t["screen_evals_used"] <= U6_MAX_SCREEN_EVALS_PER_EVENT
                assert t["auxiliary_evals_used"] <= U6_MAX_AUXILIARY_EVALS_PER_EVENT
            smoke_8[label][arm] = round(r["u_rev"], 4)

    # 2. Freeze-heavy main Phase-1a cand cap skips cleanly with truncated_by_budget=True & 0 overruns
    rng = np.random.default_rng(U6_UNIT_G0_SEEDS[16])
    X_m = rng.uniform(-1.5, 1.5, size=(18, 4))
    y_m = 1.5 * X_m[:, 0] + 0.2
    many_c = [ConceptSnapshotEntry(f"fc_{i}", i + 1, 1, (1.0 + 0.05 * i, 0.1)) for i in range(6)]
    dic_fc = CodingDictionary.build(active_concepts=many_c)
    bud_fc = EventBudgetTracker(36, main_cand_eval_cap=3)
    out_fc = propose_for_domain("D_fc", 0, X_m, y_m, dic_fc, None, bud_fc)
    assert bud_fc.truncated_by_budget and bud_fc.cand_evals_used <= 3 and out_fc.winner.fit_result.model is not None

    # 3. E2 charge-before-work: 1-cand-left skip-to-cached THROUGH PRODUCTION run_source_aware_pool (Codex P2-5),
    #    plus absent incumbent & empty transfer pool!
    c_don = ConceptSnapshotEntry("c_don", 1, 1, (2.0, 0.5))
    dic_don = CodingDictionary.build(active_concepts=[c_don])
    m_zero = ModelState((BranchState("00", 0, (OrbitMember((), 0),), (0.0,)),))
    m_zero_dec, bits_z, lpf_z, sha_z = wire_roundtrip(m_zero, dic_don)
    X_t = rng.uniform(-1.5, 1.5, size=(8, 4))
    y_t = 2.0 * X_t[:, 0] + 0.5

    st_unc = DomainEvidenceStore("T_uncached", 0)
    st_unc.ingest_batch([(f"tu_{i:02d}", tuple(float(v) for v in X_t[i]), float(y_t[i])) for i in range(8)], event_idx=1)
    st_cac = DomainEvidenceStore("T_cached", 1)
    st_cac.ingest_batch([(f"tc_{i:02d}", tuple(float(v) for v in X_t[i]), float(y_t[i])) for i in range(8)], event_idx=2)
    X_cac_tr, y_cac_tr, _ = st_cac.get_train_arrays()
    dep_map_skip: Dict[str, DeployedDomainModel] = {
        "T_uncached": DeployedDomainModel(
            "T_uncached", m_zero_dec, bits_z, lpf_z, sha_z, "trial_link", False, False, False,
            5.0, 0, "rd_u", (), None, None, dic_don.snapshot_digest(), (None,), None, "stale_sha",
        ),
        "T_cached": DeployedDomainModel(
            "T_cached", m_zero_dec, bits_z, lpf_z, sha_z, "trial_link", False, False, False,
            3.0, 0, "rd_c", (), None, None, dic_don.snapshot_digest(), (None,),
            tuple(float(v) for v in y_cac_tr), st_cac.current_train_uids_sha256(),
        ),
    }
    accepted_skip: List[str] = []
    b_skip = EventBudgetTracker(32, 136, 224, 32)
    b_skip.retro_cand_evals_used = 23
    b_skip.cand_evals_used = 23
    chk_sk, upd_sk = run_source_aware_pool(
        candidates={"T_uncached", "T_cached"},
        source_domain_id="A",
        donor_concept=c_don,
        donor_role_hint=(0,),
        dictionary=dic_don,
        domain_stores={"T_uncached": st_unc, "T_cached": st_cac},
        deployed=dep_map_skip,
        meta_linked_all=set(),
        budget=b_skip,
        on_accept_commit=lambda d_id, _st, _res: accepted_skip.append(d_id),
    )
    # T_uncached (higher cur_err=5.0 -> ranked #1) needs 1+1=2 cand -> skipped with 0 charge;
    # T_cached (cur_err=3.0 -> ranked #2) needs 0+1=1 cand -> admitted & accepted through production pool!
    assert chk_sk == 1 and upd_sk == 1 and accepted_skip == ["T_cached"]
    assert b_skip.truncated_by_budget and b_skip.retro_cand_evals_used == 24
    # Absent incumbent (dep_model=None)
    b_abs = EventBudgetTracker(32, 136, 224, 32)
    r_abs = evaluate_and_select_retro_mdl(c_don, 0, (0,), dic_don, X_t, y_t, "s3", None, None, None, None, b_abs)
    assert r_abs.admitted and r_abs.updated and b_abs.retro_cand_evals_used == 1
    # Empty transfer pool (refit fails & frozen blocked via NaN target) -> deterministic no-update!
    b_emp = EventBudgetTracker(32, 136, 224, 32)
    r_emp = evaluate_and_select_retro_mdl(
        c_don, 0, (0,), dic_don, X_t, np.full(8, np.nan), "s4", None, None, None, None, b_emp
    )
    assert r_emp.admitted and not r_emp.updated

    # 4. Atomic aux_eval metering on Tree main (cap=0 & cap=1, Codex P1-2) AND accepted-retro blanket write
    #    verified at the NEXT donor event (Codex P2-5)!
    eng_aux = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
    rows_a = [(f"ma_{i:02d}", tuple(float(v) for v in X_m[i]), float(y_m[i])) for i in range(18)] + [
        (f"ma_v{i:02d}", tuple(float(v) for v in X_m[i % 18]), float(y_m[i % 18])) for i in range(9)
    ]
    eng_aux.observe_event(0, "mint_a", "A", rows_a, False)
    cid_a = eng_aux.routing_table["A"]
    rows_p2 = [(f"p2_{i:02d}", tuple(float(v) for v in X_t[i]), float(2.0 * X_t[i, 0] + 0.5)) for i in range(8)]
    st_p2 = eng_aux._get_or_create_store("T_p2")
    st_p2.ingest_batch(rows_p2, event_idx=1)
    assert "T_p2" not in eng_aux.concept_blanket_domains.get(cid_a, set())
    # Exact retro_aux=3 (+1 Phase-I, +1 Stage-A, +1 Stage-B E2 -> 0 left for blanket write!)
    b_exh = EventBudgetTracker(32, 136, 224, retro_aux_eval_cap=3)
    chk_ex, upd_ex = eng_aux._run_retroactive_two_phase("A", cid_a, {"T_p2"}, b_exh, current_event_idx=1)
    assert chk_ex == 1 and upd_ex == 1 and b_exh.truncated_by_budget
    assert "T_p2" in eng_aux.deployed and eng_aux.deployed["T_p2"].permission_state == "trial_link"
    assert "T_p2" not in eng_aux.concept_blanket_domains.get(cid_a, set())
    # Verify at the NEXT donor event (support-shifted sublating Aufhebung on A -> child inherits A's blanket!)
    # that T_p2 is NOT in the child's Phase-I Tier-1 blanket!
    X_m_hi = X_m + 4.0
    y_m_hi = 1.5 * X_m_hi[:, 0] + 0.2
    rows_a_hi = [(f"mahi_{i:02d}", tuple(float(v) for v in X_m_hi[i]), float(y_m_hi[i])) for i in range(18)] + [
        (f"mahi_v{i:02d}", tuple(float(v) for v in X_m_hi[i % 18]), float(y_m_hi[i % 18])) for i in range(9)
    ]
    eng_aux.observe_event(2, "mint_a_next", "A", rows_a_hi, False)
    cid_a_next = eng_aux.routing_table["A"]
    assert cid_a_next != cid_a and cid_a in eng_aux.sublates_edges[cid_a_next]
    anc_next = {cid_a_next} | eng_aux._ancestors(cid_a_next)
    t1_blanket_next = set().union(*(eng_aux.concept_blanket_domains.get(c, set()) for c in anc_next))
    # T_p2 was NOT inherited from cid_a (retro blanket write was blocked), AND was not updated by identical donor on event 2
    assert "T_p2" not in eng_aux.concept_blanket_domains.get(cid_a, set())
    assert "T_p2" not in t1_blanket_next

    # Atomic cert+mint main_aux_eval_cap=1 & cap=0 regression (Codex P1-2):
    # Two stationary 27-row constant batches with main_aux_eval_cap=1 on event 1 MUST NOT publish
    # a certified receipt for nonexistent tree_c_0002!
    rows_c0 = [(f"c0_{i:02d}", (0.2, 0.3, 0.4, 0.5), 2.0) for i in range(27)]
    rows_c1 = [(f"c1_{i:02d}", (0.2, 0.3, 0.4, 0.5), 2.0) for i in range(27)]
    eng_cap1 = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
    tel_c0 = eng_cap1.observe_event(0, "cap_c0", "A", rows_c0, False)
    assert tel_c0.certified_closure and eng_cap1.routing_table["A"] == "tree_c_0001"
    with patch("hegel_machine.u6.u6_tree_engine.U6_MAX_AUXILIARY_EVALS_PER_EVENT", 1):
        tel_c1 = eng_cap1.observe_event(1, "cap_c1", "A", rows_c1, False)
    assert not tel_c1.receipt_issued and not tel_c1.receipt_certified and not tel_c1.certified_closure
    assert tel_c1.truncated_by_budget and eng_cap1.routing_table["A"] == "tree_c_0001"
    assert set(eng_cap1.nodes.keys()) == {"tree_c_0001"}
    assert len(eng_cap1.domain_stores["A"].receipt_history) == 1
    assert eng_cap1.domain_stores["A"].receipt_history[0].dependency_digests == ("tree_c_0001",)
    # Cap=0 on both Tree and Flat MUST skip attempt_certification cleanly with 0 aux used!
    for eng_c0, mod_path in (
        (U6TreeEngine("U6_Tree_NoPrior", use_prior=False), "hegel_machine.u6.u6_tree_engine.U6_MAX_AUXILIARY_EVALS_PER_EVENT"),
        (AdaptiveFlatEngine("AdaptiveFlat_NoPrior", use_prior=False), "hegel_machine.u6.u6_adaptive_flat.U6_MAX_AUXILIARY_EVALS_PER_EVENT"),
    ):
        with patch(mod_path, 0):
            tel_z = eng_c0.observe_event(0, "cap_z", "A", rows_c0, False)
        assert not tel_z.receipt_issued and not tel_z.receipt_certified and tel_z.auxiliary_evals_used == 0
        assert len(eng_c0.domain_stores["A"].receipt_history) == 0

    # 5. GENUINE reused-donor retro trigger parity (unchanged concept_id AND unchanged _concept_mint_counter!) (Codex P2-5)
    #    Event 0 mints #1 (src="00"); Event 1 switches to src="01" and mints #2; Event 2 adds open target S_rd;
    #    Event 3 re-certifies identical src="01" on A -> REUSES #2 (mint_counter UNCHANGED!) AND fires retro!
    rows_a1 = [(f"ma1_{i:02d}", x, y) for i, (_, x, y) in enumerate(rows_a)]
    rows_a2 = [(f"ma2_{i:02d}", x, y) for i, (_, x, y) in enumerate(rows_a)]
    rows_s_rd = [(f"srd_{i:02d}", tuple(float(v) for v in X_t[i]), float(1.5 * X_t[i, 0] + 0.2)) for i in range(6)]
    for eng_rd in (
        U6TreeEngine("U6_Tree_NoPrior", use_prior=False),
        AdaptiveFlatEngine("AdaptiveFlat_NoPrior_MatchedRevision", use_prior=False, matched_revision=True),
    ):
        eng_rd.observe_event(0, "rd_a0", "A", rows_a, False)
        eng_rd.observe_event(1, "rd_a1_src01", "A", rows_a1, False)
        assert eng_rd.deployed["A"].certified_closure
        cid_before = eng_rd.deployed["A"].concept_id
        mint_before = eng_rd._concept_mint_counter
        assert cid_before is not None
        st_s = eng_rd._get_or_create_store("S_rd")
        st_s.ingest_batch(rows_s_rd, event_idx=2)
        tel_rd = eng_rd.observe_event(3, "rd_a2_genuine_reuse", "A", rows_a2, False)
        assert tel_rd.certified_closure
        assert eng_rd._concept_mint_counter == mint_before, (
            f"{eng_rd.arm_name} minted new concept instead of reusing ({mint_before} -> {eng_rd._concept_mint_counter})!"
        )
        assert eng_rd.deployed["A"].concept_id == cid_before, (
            f"{eng_rd.arm_name} changed concept_id on reused donor ({cid_before} -> {eng_rd.deployed['A'].concept_id})!"
        )
        assert tel_rd.retro_targets_checked >= 1 and tel_rd.retro_targets_updated >= 1, (
            f"{eng_rd.arm_name} failed to fire retro on genuine reused donor concept!"
        )

    # 6. Exact bit-for-bit parity between U6_Tree_GraphDisabled_Diag and MatchedRevision
    #    on identical pre-retro state WITH REAL DEPLOYED INCUMBENTS on T0..T3 INCLUDING through
    #    accepted transfers (both frozen & refit) (Codex P2-5)!
    eng_gd = U6TreeEngine("U6_Tree_NoPrior_GraphDisabled_Diag", use_prior=False, graph_disabled=True)
    eng_mr = AdaptiveFlatEngine("AdaptiveFlat_NoPrior_MatchedRevision", use_prior=False, matched_revision=True)
    X_bil_a = rng.uniform(-1.5, 1.5, size=(27, 4))
    y_bil_a = 1.8 * X_bil_a[:, 0] * X_bil_a[:, 1] + 0.3
    rows_bil_a = [(f"par_a_{i:02d}", tuple(float(v) for v in X_bil_a[i]), float(y_bil_a[i])) for i in range(27)]
    X_bil_t = rng.uniform(-1.5, 1.5, size=(8, 4))
    # First observe scarce targets T0..T3 (BEFORE donor A exists, with budget cap so T0/T1 deploy
    # imperfect Tier-1 linear incumbents rather than solving type-8 bilinear outright!)
    # Then mint donor A (abundant) and verify exact bit-for-bit parity through retro transfers!
    for eng_pair in (eng_gd, eng_mr):
        for k_t, y_kt in enumerate((
            1.8 * X_bil_t[:, 0] * X_bil_t[:, 1] + 0.3,          # T0: frozen transfer match!
            -2.2 * X_bil_t[:, 0] * X_bil_t[:, 1] - 0.6,         # T1: refit transfer match!
            2.5 * (X_bil_t[:, 2] ** 2) - 1.2,                   # T2: distractor
            -1.9 * np.sin(1.4 * X_bil_t[:, 3]) + 0.4,           # T3: distractor
        )):
            dk = f"T{k_t}"
            rows_tk = [(f"par_t{k_t}_{i}", tuple(float(v) for v in X_bil_t[i]), float(y_kt[i])) for i in range(8)]
            with patch("hegel_machine.u6.u6_tree_engine.U6_MAX_SOLVES_PER_EVENT", 2), patch(
                "hegel_machine.u6.u6_adaptive_flat.U6_MAX_SOLVES_PER_EVENT", 2
            ):
                eng_pair.observe_event(k_t, f"par_scarce_{dk}", dk, rows_tk, False)
            assert dk in eng_pair.deployed and eng_pair.deployed[dk].train_residuals is not None
        # Now observe abundant donor A on event 4 -> triggers production retro on real incumbents T0..T3!
        eng_pair.observe_event(4, "par_a_abundant", "A", rows_bil_a, False)
        assert eng_pair.deployed["A"].certified_closure
    tel_gd_a = eng_gd.event_telemetry[-1]
    tel_mr_a = eng_mr.event_telemetry[-1]
    assert tel_gd_a.retro_targets_updated >= 2
    assert (tel_gd_a.retro_targets_checked, tel_gd_a.retro_targets_updated) == (
        tel_mr_a.retro_targets_checked, tel_mr_a.retro_targets_updated
    )
    assert tel_gd_a.retro_solves_used == tel_mr_a.retro_solves_used
    assert tel_gd_a.retro_cand_evals_used == tel_mr_a.retro_cand_evals_used
    assert tel_gd_a.retro_aux_evals_used == tel_mr_a.retro_aux_evals_used
    for k_t in range(4):
        dk = f"T{k_t}"
        assert eng_gd.deployed[dk].wire_bits == eng_mr.deployed[dk].wire_bits
        assert eng_gd.deployed[dk].model == eng_mr.deployed[dk].model
        p_gd, _ = eng_gd.predict_domain(dk, X_bil_t)
        p_mr, _ = eng_mr.predict_domain(dk, X_bil_t)
        assert np.array_equal(p_gd, p_mr)
    # Also verify full 35-event DH_P1 end-to-end parity between GraphDisabled_Diag & MatchedRevision!
    w_dh1_par = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1", key_ring=ring)
    for gd_arm, mr_arm in (
        ("U6_Tree_NoPrior_GraphDisabled_Diag", "AdaptiveFlat_NoPrior_MatchedRevision"),
        ("U6_Tree_WithPrior_GraphDisabled_Diag", "AdaptiveFlat_WithPrior_MatchedRevision"),
    ):
        r_gd = run_single_lineage_arm(w_dh1_par, gd_arm, lineage_idx=0, audit_formal_p_in=False)
        r_mr = run_single_lineage_arm(w_dh1_par, mr_arm, lineage_idx=0, audit_formal_p_in=False)
        assert r_gd["u_rev"] == r_mr["u_rev"] and r_gd["u_all"] == r_mr["u_all"]
        assert r_gd["compute"]["total_retro_solves"] == r_mr["compute"]["total_retro_solves"]
        assert r_gd["compute"]["total_retro_cand_evals"] == r_mr["compute"]["total_retro_cand_evals"]
        assert r_gd["compute"]["total_retro_auxiliary_evals"] == r_mr["compute"]["total_retro_auxiliary_evals"]

    # 7. Verified Tier-1 Aufhebung blanket separation strictly from public Phase-A observations!
    w_sep = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "DH_P1", key_ring=ring)
    eng_sep = U6TreeEngine("U6_Tree_WithPrior", use_prior=True)
    dq_sep: Dict[str, int] = {}
    t1_blanket_at_e05: set = set()
    for ev in w_sep.events:
        eng_sep.ingest_prior_release(w_sep.prior_package.public_delta_for_event(ev.event_idx))

        def _cb_sep(dom_id: str, X_q: np.ndarray, _qi: int, _ei: int = ev.event_idx):
            dq_sep[dom_id] = dq_sep.get(dom_id, 0) + 1
            return w_sep.query_oracle(dom_id, X_q, dq_sep[dom_id], event_idx=_ei)

        eng_sep.observe_event(
            ev.event_idx, ev.spec.event_id, ev.spec.target_domain, ev.rows,
            ev.spec.allow_active_queries, _cb_sep if ev.spec.allow_active_queries else None,
        )
        if ev.spec.event_id == "E04_B1_protected_abundant":
            c_low_a1 = eng_sep.routing_table.get("A1")
            assert c_low_a1 is not None
            t1_blanket_at_e05 = set(eng_sep.concept_blanket_domains.get(c_low_a1, set())) - {"A1"}
            break
    sib_set = set(w_sep.sibling_public_ids)
    dist_set = set(w_sep.distractor_public_ids)
    sibs_in_blanket = len(t1_blanket_at_e05 & sib_set)
    dists_in_blanket = len(t1_blanket_at_e05 & dist_set)
    assert sibs_in_blanket >= 1 and sibs_in_blanket > dists_in_blanket, (
        f"Phase-A blanket failed to separate siblings ({sibs_in_blanket}/3) from distractors ({dists_in_blanket}/8)!"
    )

    return {
        "passed": True,
        "smoke_8_arms_u_rev": smoke_8,
        "e2_admission_and_skip_to_cached_verified": True,
        "atomic_aux_metering_verified": True,
        "reused_donor_retro_parity_verified": True,
        "graph_disabled_equals_matched_rev_through_accepted_transfers": True,
        "phase_a_blanket_separation": {"siblings_in_T1": sibs_in_blanket, "distractors_in_T1": dists_in_blanket},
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
    ("13_single_lineage_6arm_fair_budget_smoke", _check_13_single_lineage_6arm_fair_budget_smoke),
    ("14_closed_179_catalog_and_noprior_strength", _check_14_closed_179_catalog_and_noprior_strength),
    ("15_v6_zero_leakage_codec_and_e4", _check_15_v6_zero_leakage_codec_and_e4),
    ("16_v6_6arm_selector_separation_and_metering", _check_16_v6_6arm_selector_separation_and_metering),
]


def _u6_src_tree_sha256() -> str:
    h = hashlib.sha256()
    u6_dir = SRC_DIR / "hegel_machine" / "u6"
    for path in sorted(u6_dir.glob("*.py")):
        h.update(path.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(path.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def main() -> int:
    if not __debug__:
        raise SystemExit("REFUSED: run_u6_g0_receipts.py MUST NOT run under python -O / -OO (asserts disabled)!")
    t_start = time.perf_counter()
    results: Dict[str, Any] = {}
    for name, fn in CHECKS:
        tc = time.perf_counter()
        try:
            detail = fn()
            dt = time.perf_counter() - tc
            ok = isinstance(detail, dict) and detail.get("passed") is True
            results[name] = {"passed": ok, "elapsed_sec": round(dt, 3), "detail": detail}
            print(f"[{'PASS' if ok else 'FAIL'}] {name} ({dt:.2f}s)", flush=True)
        except Exception as exc:
            dt = time.perf_counter() - tc
            results[name] = {"passed": False, "elapsed_sec": round(dt, 3), "error": repr(exc)}
            print(f"[FAIL] {name} ({dt:.2f}s): {exc!r}", flush=True)

    expected_names = [name for name, _ in CHECKS]
    passed_count = sum(1 for k in expected_names if isinstance(results.get(k), dict) and results[k].get("passed") is True)
    all_passed = (
        len(expected_names) == 16
        and set(results.keys()) == set(expected_names)
        and passed_count == 16
    )

    total_dt = time.perf_counter() - t_start
    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), capture_output=True, text=True, check=True).stdout.strip()
    out_obj = {
        "spec_version": U6_SPEC_VERSION,
        "manifest_sha256": manifest_sha256(),
        "u6_src_tree_sha256": _u6_src_tree_sha256(),
        "git_head_sha": git_sha,
        "all_16_passed": all_passed,
        "passed_count": passed_count,
        "total_checks": len(CHECKS),
        "total_elapsed_sec": round(total_dt, 3),
        "checks": results,
    }
    out_dir = PROJECT_ROOT / "workflow" / "02_implementation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "u6_v6_g0_receipts.json"
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(out_obj, indent=2, sort_keys=True, allow_nan=False))
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, out_path)
    receipt_sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nG0 SUMMARY: {out_obj['passed_count']}/{out_obj['total_checks']} PASS in {total_dt:.2f}s | receipts={out_path} | sha256={receipt_sha}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
