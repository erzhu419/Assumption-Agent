"""Comprehensive pytest suite for Hegel Machine U6 V6 foundation & contract modules:
u6_manifest, u6_interval_cert, u6_coding_and_eb, u6_prior_quarantine,
u6_shared_proposer, u6_adaptive_flat, u6_tree_engine, u6_benchmark_worlds,
and u6_gate_evaluator (`U6_FROZEN_SPEC_v6`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from hegel_machine.u6 import u6_coding_and_eb, u6_prior_quarantine
from hegel_machine.u6 import u6_shared_proposer as sp
from hegel_machine.u6.u6_adaptive_flat import AdaptiveFlatEngine
from hegel_machine.u6.u6_benchmark_worlds import (
    V6StreamKeyRing,
    build_v6_track_a_lineage,
    build_v6_track_b_lineage,
)
from hegel_machine.u6.u6_coding_and_eb import (
    BranchState,
    CodingDictionary,
    ConceptSnapshotEntry,
    FitResult,
    GuardClause,
    ModelState,
    OrbitMember,
    PriorSnapshotEntry,
    clopper_pearson_lcb,
    decode_bits,
    decode_elias_gamma,
    encode_bits,
    encode_elias_gamma,
    evaluate_holdout_certification,
    fit_template_surrogate_and_decode,
    pack_framed_bytes,
    predict_decoded_model,
    robust_residual_scale,
    unpack_framed_bytes,
    wire_roundtrip,
)
from hegel_machine.u6.u6_gate_evaluator import (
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
    exp_point_div,
    relke_factor_div,
    sin_div,
    tanh_div,
    tanh_point_div,
    verify_all_15_stage2_uniform_bounds,
)
from hegel_machine.u6.u6_manifest import (
    CATALOG_BY_ID,
    TRACK_A_COUPLED_TYPE_IDS,
    U6_ALL_ARMS,
    U6_CATALOG_TYPES,
    U6_MAX_CANDIDATE_EVALS_PER_EVENT,
    U6_MAX_SCREEN_EVALS_PER_EVENT,
    U6_MAX_SOLVES_PER_EVENT,
    U6_TOL,
    U6_V6_NS_CONF_TRACK_A,
    U6_V6_NS_PUBLIC_FIXTURES,
    U6_V6_TRACK_A_CONDITIONS,
    U6_V6_TRACK_B_CONDITIONS,
    enumerate_all_179_primitives,
    eval_primitive,
    eval_primitive_and_jacobian,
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
)
from hegel_machine.u6.u6_shared_proposer import (
    EventBudgetTracker,
    build_screened_orbits,
    evaluate_and_select_retro_mdl,
    propose_for_domain,
)
from hegel_machine.u6.u6_tree_engine import U6TreeEngine


def test_catalog_cardinality_and_analytic_jacobians() -> None:
    assert len(U6_CATALOG_TYPES) == 23
    assert len(enumerate_all_179_primitives()) == 179
    assert len(manifest_sha256()) == 64

    rng = np.random.default_rng(30450101)
    X_safe = np.column_stack([
        rng.uniform(0.2, 1.5, 10),
        rng.uniform(0.1, 0.85, 10),
        rng.uniform(1.2, 2.5, 10),
        rng.uniform(0.1, 0.85, 10),
    ])
    for spec in U6_CATALOG_TYPES:
        if spec.arity == "0":
            roles = ()
        elif spec.arity == "1":
            roles = (0,)
        elif spec.type_id == 14:
            roles = (0, 2)
        elif spec.type_id == 15:
            roles = (0, 1)
        elif spec.arity in ("2u", "2o"):
            roles = (0, 1)
        else:
            roles = (0, 1, 2)
        theta = np.clip(
            [0.6 * p.lo + 0.4 * p.hi + 0.11 for p in spec.params],
            [p.lo + 0.02 for p in spec.params],
            [p.hi - 0.02 for p in spec.params],
        )
        y, J = eval_primitive_and_jacobian(spec.type_id, roles, theta, X_safe)
        y_ref = eval_primitive(spec.type_id, roles, theta, X_safe)
        assert np.array_equal(y, y_ref)
        eps = 1e-6
        for k in range(spec.k_free):
            tp = theta.copy()
            tm = theta.copy()
            tp[k] += eps
            tm[k] -= eps
            fd = (eval_primitive(spec.type_id, roles, tp, X_safe) - eval_primitive(spec.type_id, roles, tm, X_safe)) / (2 * eps)
            assert float(np.max(np.abs(J[:, k] - fd))) < 1e-6


def test_directed_rounding_interval_backend_and_counterexamples() -> None:
    t074 = tanh_point_div(Decimal("0.074"))
    s, term = Fraction(0), Fraction(1)
    y = Fraction(148, 1000)
    for k in range(35):
        s += term
        term = term * y / (k + 1)
    el, eh = s, s + term / (1 - y / 36)
    assert Fraction(t074.lo) <= (el - 1) / (el + 1)
    assert Fraction(t074.hi) >= (eh - 1) / (eh + 1)

    e1 = exp_point_div(Decimal("1"))
    e_true_mid = Decimal("2.71828182845904523536028747135266")
    assert e1.lo <= e_true_mid <= e1.hi
    assert e1.hi - e1.lo < Decimal("1e-25")
    s_peak = sin_div(DIV(Decimal("1.0"), Decimal("2.0")))
    assert s_peak.hi == Decimal("1")

    r_duff = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 13)
    r_bil = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 8)
    assert not r_duff.certified_pass
    assert r_duff.exact_res2_frac == Fraction(233006427225859, 4748703500000000)
    assert r_bil.certified_pass
    assert r_bil.exact_res2_frac == Fraction(299239129, 234375000)

    r_rat = certify_stage1(12, [1.3, 0.5, 1.3, 0.5], [("-2.0", "2.0"), ("-2.0", "2.0")], 8, n_cells_2d=32)
    assert r_rat.certified_pass
    assert 0.301 <= r_rat.rmse_lo_float <= 1.1558762598074115

    s2 = verify_all_15_stage2_uniform_bounds()
    assert len(s2) == 15
    assert all(cr.certified_pass and cr.rmse_lo_float >= 0.3128 for cr in s2.values())

    sq2 = DIV(Decimal(2)).sqrt()
    assert Fraction(sq2.lo) ** 2 <= Fraction(2) <= Fraction(sq2.hi) ** 2
    d9 = Decimal("3." + "9" * 39)
    assert Fraction(downward_sqrt_to_float(d9)) ** 2 <= Fraction(d9)
    rk = relke_factor_div(DIV(Decimal("0.088")))
    x88 = Fraction(Decimal("0.088"))
    assert (Fraction(rk.hi) + 1) ** 2 * (1 - x88 ** 2) >= Fraction(1)
    assert (-DIV(Decimal("0.0741234567890123456789012345678901234567"))).lo == Decimal("-0.0741234567890123456789012345678901234567")
    tnb = tanh_div(DIV.from_float_exact(-0.074))
    assert tnb.lo < tnb.hi < Decimal("0")


def test_bit_level_wire_codec_and_prefix_monotone_snapshots() -> None:
    assert u6_prior_quarantine.scope_guard_digest is u6_coding_and_eb.scope_guard_digest
    for n in (1, 2, 3, 4, 7, 15, 32, 100):
        b = encode_elias_gamma(n)
        v, pos = decode_elias_gamma(b, 0)
        assert v == n and pos == len(b)

    dic1 = CodingDictionary.build(
        active_concepts=[ConceptSnapshotEntry("c1", 1, 1, (2.0, -1.0))],
        prior_templates=[PriorSnapshotEntry("P_b", "v1", 9, release_event_idx=0)],
    )
    dic2 = CodingDictionary.build(
        active_concepts=[
            ConceptSnapshotEntry("c1", 1, 1, (2.0, -1.0)),
            ConceptSnapshotEntry("c2", 2, 8, (1.0, 0.0)),
        ],
        prior_templates=[
            PriorSnapshotEntry("P_b", "v1", 9, release_event_idx=0),
            # Lexicographically earlier template_id released later MUST append, preserving index 0!
            PriorSnapshotEntry("A_late", "v1", 13, release_event_idx=25),
        ],
    )
    assert dic2.prior_index("P_b", "v1") == 0 and dic2.prior_index("A_late", "v1") == 1
    m = ModelState(
        branches=(
            BranchState("01", 1, (OrbitMember((1,), 0),), (2.0, -1.0), (GuardClause.from_float(0, False, 1.25),), 0, False),
            BranchState("10", 9, (OrbitMember((0, 1), 0), OrbitMember((1, 2), 1)), (1.25, -2.5, 0.5), (), 0, True),
        )
    )
    ids = dic1.resolve_model_ref_identities(m)
    assert ids == ("c1", "P_b@v1")
    dic2.verify_model_ref_identities(m, ids)
    m_dec, bits, l_pf, sha = wire_roundtrip(m, dic1)
    assert m_dec == m and l_pf == len(bits) and len(sha) == 64
    framed = pack_framed_bytes(bits)
    assert unpack_framed_bytes(framed) == bits

    # Mutated/rebound dictionary MUST raise on verify_model_ref_identities
    dic_bad = CodingDictionary.build(
        active_concepts=[ConceptSnapshotEntry("c_other", 1, 1, (2.0, -1.0))],
        prior_templates=[PriorSnapshotEntry("P_b", "v1", 9, release_event_idx=0)],
    )
    with pytest.raises(RuntimeError):
        dic_bad.verify_model_ref_identities(m, ids)

    with pytest.raises(ValueError):
        decode_bits("101100000", dic1)
    with pytest.raises(ValueError):
        decode_bits(bits, CodingDictionary.build())


def test_swap_involution_exact_ieee754_equality() -> None:
    rng = np.random.default_rng(30450102)
    X = rng.uniform(-1.8, 1.8, size=(12, 4))
    X_swap_01 = X[:, [1, 0, 2, 3]]
    X_swap_12 = X[:, [0, 2, 1, 3]]

    for tid in (8, 9, 10, 11, 12):
        spec = CATALOG_BY_ID[tid]
        theta = tuple(p.quantize_value(0.65 * p.lo + 0.35 * p.hi + 0.37) for p in spec.params)
        theta_sw = spec.apply_swap(theta)
        assert spec.apply_swap(theta_sw) == theta
        assert np.array_equal(eval_primitive(tid, (0, 1), theta, X), eval_primitive(tid, (0, 1), theta_sw, X_swap_01))

    for tid in (19, 20, 21, 22):
        spec = CATALOG_BY_ID[tid]
        theta = tuple(p.quantize_value(0.65 * p.lo + 0.35 * p.hi + 0.37) for p in spec.params)
        theta_sw = spec.apply_swap(theta)
        assert spec.apply_swap(theta_sw) == theta
        assert np.array_equal(eval_primitive(tid, (0, 1, 2), theta, X), eval_primitive(tid, (0, 1, 2), theta_sw, X_swap_12))


def test_clopper_pearson_and_row_lifecycle_guards() -> None:
    assert abs(clopper_pearson_lcb(9, 9, 1) - 0.663733) < 1e-5
    assert abs(clopper_pearson_lcb(8, 9, 1) - 0.517503) < 1e-5
    assert abs(clopper_pearson_lcb(9, 9, 5) - 0.491266) < 1e-5
    assert not evaluate_holdout_certification(np.zeros(9), np.zeros(9), attempt_m=5).certified
    assert abs(robust_residual_scale(np.full(10, 0.5)) - 0.5) < 1e-12

    rows = [(f"uid_{i:04d}", (0.1 * i, 0.2 * i, 0.3, 0.4), 1.0) for i in range(27)]
    s1 = DomainEvidenceStore("Domain_A", 0)
    s2 = DomainEvidenceStore("Totally_Different_Name", 0)
    tr1, val1, _ = s1.ingest_batch(rows, 0)
    tr2, val2, _ = s2.ingest_batch(rows, 0)
    assert [r.row_uid for r in tr1] == [r.row_uid for r in tr2]
    assert [r.row_uid for r in val1] == [r.row_uid for r in val2]

    s1.consume_fresh_assess_once(0)
    with pytest.raises(RuntimeError):
        s1.consume_fresh_assess_once(0)


def test_v6_gate_evaluator_4_outcomes_zero_se_and_track_b() -> None:
    assert abs(rmse_to_utility(0.0) - 1.0) < 1e-12
    assert abs(rmse_to_utility(1.2) - 0.0) < 1e-12

    # Strict-JSON zero-SE two-sided & directional one-sided margin rules (V6 §4.3)
    z_pos = paired_t_summary([0.05] * 16, "z_pos", floor=0.025)
    z_eq = paired_t_summary([0.025] * 16, "z_eq", floor=0.025)
    z_neg = paired_t_summary([0.010] * 16, "z_neg", floor=0.025)
    z_zero = paired_t_summary([0.0] * 16, "z_zero", floor=0.025)
    assert z_pos.t_stat is None and z_pos.t_stat_infinite == "+inf" and z_pos.p_value == 0.0
    assert z_pos.p_margin_one_sided == 0.0 and z_pos.t_margin is None and z_pos.t_margin_infinite == "+inf"
    assert z_eq.p_margin_one_sided == 1.0 and z_eq.t_margin == 0.0 and z_eq.t_margin_infinite is None
    assert z_neg.p_margin_one_sided == 1.0 and z_neg.t_margin is None and z_neg.t_margin_infinite == "-inf"
    assert z_zero.p_value == 1.0 and z_zero.t_stat == 0.0 and z_zero.p_margin_one_sided == 1.0
    json.dumps([z_pos.__dict__, z_eq.__dict__, z_neg.__dict__, z_zero.__dict__], allow_nan=False)

    # Full Track-A V6 4-outcome matrix (n = 48)
    n = 48
    pos = [0.05 + 0.002 * ((i % 5) - 2) for i in range(n)]
    flat_zero = [0.001 + 0.002 * ((i % 5) - 2) for i in range(n)]

    def _make_v6_a(**overrides):
        contrasts = {k: list(pos) for k, _ in V6_TRACK_A_FAMILY1_CONTRASTS}
        for k, _ in V6_TRACK_A_FAMILY2_CONTRASTS:
            contrasts[k] = list(pos)
        for k in V6_TRACK_A_FAMILY3_GAMMA_NAMES:
            contrasts[k] = list(pos)
        for k in V6_TRACK_A_NONREG_9_NAMES:
            contrasts[k] = list(flat_zero)
        contrasts["DH_P3_noninf_U_all"] = list(flat_zero)
        cells = {
            f"{cond}__{arm}": {"certificate_coverage": 0.85, "operational_cert_error_rate": 0.01, "affected_runs": 1}
            for cond in U6_V6_TRACK_A_CONDITIONS
            for arm in U6_ALL_ARMS
        }
        p = {
            "g0_all_16_passed": True,
            "primary_contract_errors": 0,
            "expected_n": n,
            "contrasts": contrasts,
            "cell_cert_metrics": cells,
            "b1_noninterference_violations_all_6_arms_p2": 0,
            "b1_noninterference_violations_all_6_arms_p4": 0,
            "dh_p2_false_rel_revoked": 92, "dh_p2_false_rel_total": 96,
            "dh_p2_valid_prior_destroyed": 1, "dh_p2_valid_prior_total": 240,
            "dh_p4_false_rel_revoked": 86, "dh_p4_false_rel_total": 96,
            "dh_p4_valid_prior_destroyed": 2, "dh_p4_valid_prior_total": 240,
            "dh_p3_solves_ratio": 1.05, "dh_p3_evals_ratio": 1.05,
        }
        p.update(overrides)
        return p

    res_full = evaluate_v6_track_a_gates(_make_v6_a())
    assert res_full["verdict"] == "PASS_FULL_HIERARCHY"
    json.dumps(res_full, allow_nan=False)

    # Outcome 2: PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY
    p_no_hier = _make_v6_a()
    p_no_hier["contrasts"]["DH_P1_delta_hier_WP"] = list(flat_zero)
    assert evaluate_v6_track_a_gates(p_no_hier)["verdict"] == "PASS_COMPONENTS_AND_REVISION_NO_HIER_SUPERIORITY"

    # Outcome 3: INCONCLUSIVE (F1 uncertain without HARD_FAIL)
    p_inc = _make_v6_a()
    p_inc["contrasts"]["DH_P2_delta_prior_core"] = [0.005 + 0.03 * (1 if i % 2 == 0 else -1) for i in range(n)]
    assert evaluate_v6_track_a_gates(p_inc)["verdict"] == "INCONCLUSIVE"

    # Outcome 4: FAIL (on floor miss, nonreg failure, affected_runs=4 > 3/48, or B1 violation)
    p_fail = _make_v6_a()
    p_fail["contrasts"]["DH_P1_delta_prior_core"] = [0.015] * n
    assert evaluate_v6_track_a_gates(p_fail)["verdict"] == "FAIL"

    p_aff = _make_v6_a()
    p_aff["cell_cert_metrics"]["DH_P1__AdaptiveFlat_NoPrior_MatchedRevision"]["affected_runs"] = 4
    assert evaluate_v6_track_a_gates(p_aff)["verdict"] == "FAIL"

    p_nr = _make_v6_a()
    p_nr["contrasts"][V6_TRACK_A_NONREG_9_NAMES[-1]] = [-0.02] * n
    assert evaluate_v6_track_a_gates(p_nr)["verdict"] == "FAIL"

    # Full Track-B V6 4-outcome matrix (n = 24)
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
    res_tb = evaluate_v6_track_b_gates(tb_p)
    assert res_tb["verdict"] == "PASS_FULL_HIERARCHY"
    json.dumps(res_tb, allow_nan=False)
    tb_p2 = json.loads(json.dumps(tb_p))
    tb_p2["cell_cert_metrics"]["TB_EL_P1__U6_Tree_NoPrior"]["affected_runs"] = 2
    assert evaluate_v6_track_b_gates(tb_p2)["verdict"] == "FAIL"


def test_scoped_retirement_and_strict_domain_hint_isolation() -> None:
    # V6 §3.1: strict target_domain_hint blocks cross-domain applicability;
    # domain-agnostic templates (target_domain_hint=None) stay domain-scoped on retirement!
    t_hinted = PublicPriorTemplateSpec("T_h", "v1", 8, (0, 1), "D", "high", 0, None, 0)
    t_agnostic = PublicPriorTemplateSpec("T_a", "v1", 8, (0, 1), None, "high", 0, None, 0)
    t_low = PublicPriorTemplateSpec("T_h", "v1", 8, (0, 1), "D", "low", 0, None, 0)
    r_high = PublicPriorRelationSpec("r", "T_h", "T_h", "D", "high", 0, 0)
    reg = PriorQuarantineRegistry(PublicPriorPackage("fixture", (t_hinted, t_agnostic), (r_high,)))
    assert not reg.is_template_publicly_applicable(t_hinted, "D_other", 0)
    assert reg.is_template_publicly_applicable(t_agnostic, "D_other", 0)

    reg.revoked_relations.add("r")
    reg.retire_template_scoped("T_h", "D", "high")
    reg.retire_template_scoped("T_a", "D", "high")
    assert ("T_h", "D", registered_scope_digest("high")) in reg.retired_template_scopes
    for ep in (0, 1, 2, 3):
        assert not reg.is_template_publicly_applicable(t_hinted, "D", ep)
        assert not reg.is_relation_publicly_applicable(r_high, "D", ep)
    assert reg.is_template_publicly_applicable(t_low, "D", 3)
    assert reg.is_template_publicly_applicable(t_agnostic, "D_other", 3)

    truth = PriorPackage(
        "truth_fixture",
        templates=(PriorTemplateSpec("T_h", "v1", 8, (0, 1), "D", "low", 0, 0, True, "limiting_scope"),),
        relations=(),
    )
    assert evaluate_prior_ledger(reg, truth)["valid_prior_destroyed"] == 0
    reg.retire_template_scoped("T_h", "D", "low")
    assert evaluate_prior_ledger(reg, truth)["valid_limiting_destroyed"] == 1


def test_v6_keyring_counterfactual_invariance_and_track_b_worlds() -> None:
    # Confirmation namespace refuses deterministic public master
    with pytest.raises(ValueError):
        V6StreamKeyRing.for_public_namespace(U6_V6_NS_CONF_TRACK_A)

    ring = V6StreamKeyRing.for_public_namespace(U6_V6_NS_PUBLIC_FIXTURES)
    # Delimiter '|' prohibited
    with pytest.raises(ValueError):
        ring.derive_seed_128("obs", "track_a", 0, "passive_obs", ("high", "bad|slot", "occ00"))

    # Counterfactual 0.000-bit prior-payload invariance across ALL 6 H_A on DH_P1..P4 & DL_P1
    for cond in ("DH_P1", "DH_P2", "DH_P3", "DH_P4", "DL_P1"):
        e_auf = 25 if cond.startswith("DH") else 7
        ref_pre = None
        for ha_tid in TRACK_A_COUPLED_TYPE_IDS:
            w = build_v6_track_a_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, cond, key_ring=ring, ha_type_override=ha_tid)
            pre = w.prior_package.public_prefix_for_event(e_auf - 1)
            if ref_pre is None:
                ref_pre = pre
            else:
                assert pre == ref_pre, f"Pre-E_auf prior leakage on {cond} for H_A={ha_tid}!"

    # Track-B event counts & no A2 alias in TB_DH_P3
    w_tb_hi = build_v6_track_b_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "TB_DH_P3", key_ring=ring)
    w_tb_lo = build_v6_track_b_lineage(U6_V6_NS_PUBLIC_FIXTURES, 0, "TB_EL_P1", key_ring=ring)
    assert len(w_tb_hi.events) == 27 and len(w_tb_hi.core_event_ids) == 11
    assert len(w_tb_lo.events) == 15 and len(w_tb_lo.core_event_ids) == 11
    assert "A2" not in w_tb_hi.domains
    assert all(t.target_domain_hint != "A2" for t in w_tb_hi.prior_package.templates)


def test_scheduler_v6_quotas_screen_360_and_e2_admission() -> None:
    X = np.random.default_rng(30450100).uniform(-1.0, 1.0, size=(18, 4))
    y = 0.06 * X[:, 0] * X[:, 1]
    pkg = PublicPriorPackage(
        "bilin_fixture",
        templates=(PublicPriorTemplateSpec("P_bilin", "v1", 8, (0, 1), "D", "high", 0, None),),
        relations=(),
    )
    reg = PriorQuarantineRegistry(pkg)
    dic = CodingDictionary.build(prior_templates=reg.prior_snapshot_entries)
    bud = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    out = propose_for_domain("D", 0, X, y, dic, reg, bud)
    assert bud.prior_solves_used == 1
    assert any(c.source_kind == "prior_template" and c.type_id == 8 for c in out.all_candidates)

    # Screen-omitted target relation check under V6 360-screen cap
    y_lin = 2.0 * X[:, 0] + 0.5
    t22_pkg = PublicPriorPackage(
        "screen_omit_t22",
        templates=(
            PublicPriorTemplateSpec("P_t22", "v1", 22, (0, 1, 2), "D", "high", 0, None),
            PublicPriorTemplateSpec("P_bil", "v1", 8, (0, 1), "D", "high", 0, None),
        ),
        relations=(PublicPriorRelationSpec("r_t22", "P_bil", "P_t22", "D", "high", 0),),
    )
    reg_t22 = PriorQuarantineRegistry(t22_pkg)
    dic_t22 = CodingDictionary.build(prior_templates=reg_t22.prior_snapshot_entries)
    bud_t22 = EventBudgetTracker(U6_MAX_SOLVES_PER_EVENT, U6_MAX_CANDIDATE_EVALS_PER_EVENT)
    bud_t22.screen_evals_used = U6_MAX_SCREEN_EVALS_PER_EVENT - 77
    out_t22 = propose_for_domain("D", 0, X, y_lin, dic_t22, reg_t22, bud_t22)
    assert any(r.relation_id == "r_t22" for r in out_t22.untested_relations)
    assert bud_t22.prior_solves_used == 1

    # E2 absent-incumbent & cached-residual skip-to-cached test
    c_entry = ConceptSnapshotEntry("c1", 1, 1, (2.0, 0.5))
    dic_e2 = CodingDictionary.build(active_concepts=[c_entry])
    bud_e2 = EventBudgetTracker(32, 136, 224, 32)
    bud_e2.retro_cand_evals_used = 23  # Exactly 1 retro_cand remaining!
    bud_e2.cand_evals_used = 23
    m_inc = ModelState((BranchState("00", 0, (OrbitMember((), 0),), (0.0,)),))
    # Uncached incumbent requires 1+1=2 cand -> MUST NOT charge and return admitted=False!
    res_skip = evaluate_and_select_retro_mdl(
        c_entry, 0, (0,), dic_e2, X, y_lin, "sha_now", m_inc, (None,), None, "sha_old", bud_e2
    )
    assert not res_skip.admitted and res_skip.budget_blocked and bud_e2.retro_cand_evals_used == 23 and bud_e2.retro_aux_evals_used == 0
    # Cached incumbent (or absent incumbent) needs only 1 cand -> ADMITTED and updated cleanly!
    res_ok = evaluate_and_select_retro_mdl(
        c_entry, 0, (0,), dic_e2, X, y_lin, "sha_now", None, None, None, None, bud_e2
    )
    assert res_ok.admitted and res_ok.updated and bud_e2.retro_cand_evals_used == 24 and bud_e2.retro_aux_evals_used == 1


def test_codex_p1_p2_core_regressions() -> None:
    # P1-1: Exact constant floor-equal contrast at registered n=48 and n=24
    for n_reg in (48, 24):
        s_eq = paired_t_summary([0.025] * n_reg, f"edge_{n_reg}", floor=0.025)
        assert s_eq.mean == 0.025 and s_eq.se == 0.0
        assert s_eq.p_margin_one_sided == 1.0 and s_eq.t_margin == 0.0 and s_eq.t_margin_infinite is None
        assert s_eq.status == "PASS_CONTRAST"

    # P1-2: Tree main_aux_eval_cap=1 & cap=0 (and Flat cap=0) atomicity
    rows_c0 = [(f"c0_{i:02d}", (0.2, 0.3, 0.4, 0.5), 2.0) for i in range(27)]
    rows_c1 = [(f"c1_{i:02d}", (0.2, 0.3, 0.4, 0.5), 2.0) for i in range(27)]
    eng_t = U6TreeEngine("U6_Tree_NoPrior", use_prior=False)
    t0 = eng_t.observe_event(0, "e0", "A", rows_c0, False)
    assert t0.certified_closure and eng_t.routing_table["A"] == "tree_c_0001"
    with patch("hegel_machine.u6.u6_tree_engine.U6_MAX_AUXILIARY_EVALS_PER_EVENT", 1):
        t1 = eng_t.observe_event(1, "e1", "A", rows_c1, False)
    assert not t1.receipt_issued and not t1.receipt_certified and not t1.certified_closure and t1.truncated_by_budget
    assert set(eng_t.nodes.keys()) == {"tree_c_0001"} and len(eng_t.domain_stores["A"].receipt_history) == 1

    for eng_z, target_const in (
        (U6TreeEngine("U6_Tree_NoPrior", use_prior=False), "hegel_machine.u6.u6_tree_engine.U6_MAX_AUXILIARY_EVALS_PER_EVENT"),
        (AdaptiveFlatEngine("AdaptiveFlat_NoPrior", use_prior=False), "hegel_machine.u6.u6_adaptive_flat.U6_MAX_AUXILIARY_EVALS_PER_EVENT"),
    ):
        with patch(target_const, 0):
            tz = eng_z.observe_event(0, "ez", "A", rows_c0, False)
        assert not tz.receipt_issued and not tz.receipt_certified and tz.auxiliary_evals_used == 0
        assert len(eng_z.domain_stores["A"].receipt_history) == 0

    # P1-3 & P1-4: Event-indexed release isolation (incl. omitted index & unreleased-target retrieval link)
    # & atomic ingest_release rollback + intra-batch dup rejection
    t_b = PublicPriorTemplateSpec("B_k", "v1", 1, (0,), "D", "high", 0, None, release_event_idx=0)
    t_a = PublicPriorTemplateSpec("A_k", "v1", 1, (0,), "D", "high", 0, None, release_event_idx=0)
    t_late = PublicPriorTemplateSpec("Z_late", "v1", 1, (0,), "D", "high", 0, None, release_event_idx=25)
    reg = PriorQuarantineRegistry(PublicPriorPackage("p0", (t_b,), ()))
    snap = (reg.package, dict(reg.templates_by_id), reg.prior_snapshot_entries)
    with pytest.raises(RuntimeError):
        reg.ingest_release(PublicPriorPackage("bad_ord", (t_a,), ()), current_event_idx=0)
    assert (reg.package, dict(reg.templates_by_id), reg.prior_snapshot_entries) == snap
    with pytest.raises(ValueError):
        reg.ingest_release(PublicPriorPackage("bad_dup", (t_late, t_late), ()), current_event_idx=25)
    assert (reg.package, dict(reg.templates_by_id), reg.prior_snapshot_entries) == snap
    with pytest.raises(ValueError):
        reg.ingest_release(PublicPriorPackage("bad_fut", (t_late,), ()), current_event_idx=0)
    assert (reg.package, dict(reg.templates_by_id), reg.prior_snapshot_entries) == snap
    # Learner ingress before event 0 MUST reject event-25 delta whether omitted, 0, spoofed as 25, or after out-of-order obs!
    for eng_wp in (
        U6TreeEngine("U6_Tree_WithPrior", use_prior=True),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, matched_revision=True),
    ):
        with pytest.raises(ValueError):
            eng_wp.ingest_prior_release(PublicPriorPackage("late_only", (t_late,), ()))
        with pytest.raises(ValueError):
            eng_wp.ingest_prior_release(PublicPriorPackage("late_only", (t_late,), ()), current_event_idx=25)
        eng_wp.observe_event(25, "ooo_ev", "A", rows_c0, False)
        with pytest.raises(ValueError):
            eng_wp.ingest_prior_release(PublicPriorPackage("late_only", (t_late,), ()))
    # Unreleased target template MUST NOT form event-0 retrieval link!
    t_l1 = PublicPriorTemplateSpec("T_u1", "v1", 1, (0,), "D1", "high", 0, None, release_event_idx=25)
    t_l2 = PublicPriorTemplateSpec("T_u2", "v1", 1, (0,), "D2", "high", 0, None, release_event_idx=25)
    r_l1 = PublicPriorRelationSpec("r_u1", "T_u1", "T_u2", "D2", "high", 0, release_event_idx=0)
    r_l2 = PublicPriorRelationSpec("r_u2", "T_u1", "T_u1", "D1", "high", 0, release_event_idx=0)
    reg_ul = PriorQuarantineRegistry(PublicPriorPackage("ul", (t_l1, t_l2), (r_l1, r_l2)))
    assert len(reg_ul.active_domain_links("D1", current_event_idx=0)) == 0
    assert "D2" in reg_ul.active_domain_links("D1", current_event_idx=25)

    # New P2: Scarce revisit (27, 27, 8 stationary batches) clears store.active_receipt and advances epoch on dep change!
    rows_s8 = [(f"s8_{i:02d}", (0.2, 0.3, 0.4, 0.5), 2.0) for i in range(8)]
    for eng_rev in (
        U6TreeEngine("U6_Tree_NoPrior", use_prior=False),
        AdaptiveFlatEngine("AdaptiveFlat_NoPrior_MatchedRevision", use_prior=False, matched_revision=True),
    ):
        eng_rev.observe_event(0, "rv0", "A", rows_c0, False)
        eng_rev.observe_event(1, "rv1", "A", rows_c1, False)
        ep_before = eng_rev.domain_stores["A"].domain_epoch_id
        eng_rev.observe_event(2, "rv2_scarce", "A", rows_s8, False)
        assert eng_rev.domain_stores["A"].active_receipt is None
        assert eng_rev.domain_stores["A"].domain_epoch_id > ep_before

    # P1-7: Reject deterministic & trivial master roots AND detect shared master via master_key_id_sha256!
    det_pub = hashlib.sha256(f"hegel_u6_v6_public_master|{U6_V6_NS_PUBLIC_FIXTURES}".encode("ascii")).digest()
    det_conf = hashlib.sha256(f"hegel_u6_v6_public_master|{U6_V6_NS_CONF_TRACK_A}".encode("ascii")).digest()
    for bad_secret in (det_pub, det_conf, b"\x00" * 32, b"\xff" * 32):
        with pytest.raises(ValueError):
            V6StreamKeyRing.from_master_root(U6_V6_NS_CONF_TRACK_A, bad_secret)
        with pytest.raises(ValueError):
            V6StreamKeyRing(U6_V6_NS_CONF_TRACK_A, bad_secret)
    shared_m = bytes(range(32))
    r_sha_a = V6StreamKeyRing.from_master_root(U6_V6_NS_CONF_TRACK_A, shared_m)
    r_sha_b = V6StreamKeyRing.from_master_root("u6_v6_confirmation_track_b", shared_m)
    assert r_sha_a.root_commitment_sha256 != r_sha_b.root_commitment_sha256
    assert r_sha_a.master_key_id_sha256 == r_sha_b.master_key_id_sha256

    # P2-2: '@' prohibited in template_id and template_version
    for bad_fn in (
        lambda: PriorSnapshotEntry("T@v", "1", 1, 0),
        lambda: PriorSnapshotEntry("T", "v@1", 1, 0),
        lambda: PublicPriorTemplateSpec("T@v", "1", 1, (0,)),
        lambda: PriorTemplateSpec("T", "v@1", 1, (0,)),
    ):
        with pytest.raises(ValueError):
            bad_fn()

    # P2-3: FitResult.train_uids_sha256 threaded through fit & proposer
    X = np.random.default_rng(30450103).uniform(-1.0, 1.0, size=(18, 4))
    y = 2.0 * X[:, 0] + 0.5
    dic = CodingDictionary.build()
    fr = fit_template_surrogate_and_decode(
        1, (0,), (OrbitMember((0,), 0),), False, "00", None, dic, X, y, train_uids_sha256="uids_sha_123"
    )
    assert fr.train_uids_sha256 == "uids_sha_123" and fr.train_residuals is not None


def test_codex_p1_sweep_freeze_lock_and_g0_verification(tmp_path: Path) -> None:
    proj_root = Path(__file__).resolve().parents[1]
    sweep_path = proj_root / "scripts" / "run_u6_sweep.py"
    spec = importlib.util.spec_from_file_location("run_u6_sweep_mod", sweep_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # P1-8: Strict boolean G0 consumer rejects missing u6_src_tree_sha256, detail.passed=False, and tree SHA!
    cur_m = mod.manifest_sha256()
    cur_src = mod._u6_src_tree_sha256()
    fake_g0 = tmp_path / "fake_g0.json"
    fake_g0.write_text(json.dumps({"spec_version": mod.U6_SPEC_VERSION, "all_16_passed": "false", "manifest_sha256": cur_m}), encoding="utf-8")
    v_bad = mod.verify_g0_receipts(fake_g0, proj_root, cur_m, cur_src)
    assert v_bad["passed"] is False and v_bad["reason"] == "all_16_passed_not_strict_true"

    full_ok_checks = {
        k: {"passed": True, "elapsed_sec": 0.1, "detail": {"passed": True, "evidence": 1}}
        for k in mod.EXPECTED_16_G0_CHECK_KEYS
    }
    # Incorrect spec_version MUST fail
    fake_spec = tmp_path / "spec_g0.json"
    fake_spec.write_text(
        json.dumps({"spec_version": "WRONG_SPEC", "all_16_passed": True, "passed_count": 16, "total_checks": 16, "manifest_sha256": cur_m, "u6_src_tree_sha256": cur_src, "git_head_sha": "0" * 40, "checks": full_ok_checks}),
        encoding="utf-8",
    )
    assert mod.verify_g0_receipts(fake_spec, proj_root, cur_m, cur_src)["passed"] is False
    # Boolean-only check details (len(detail) < 2) MUST fail
    bare_checks = {k: {"passed": True, "elapsed_sec": 0.1, "detail": {"passed": True}} for k in mod.EXPECTED_16_G0_CHECK_KEYS}
    fake_bare = tmp_path / "bare_g0.json"
    fake_bare.write_text(
        json.dumps({"spec_version": mod.U6_SPEC_VERSION, "all_16_passed": True, "passed_count": 16, "total_checks": 16, "manifest_sha256": cur_m, "u6_src_tree_sha256": cur_src, "git_head_sha": "0" * 40, "checks": bare_checks}),
        encoding="utf-8",
    )
    assert mod.verify_g0_receipts(fake_bare, proj_root, cur_m, cur_src)["passed"] is False
    # Missing u6_src_tree_sha256 MUST fail
    fake_no_src = tmp_path / "no_src_g0.json"
    fake_no_src.write_text(
        json.dumps({"spec_version": mod.U6_SPEC_VERSION, "all_16_passed": True, "passed_count": 16, "total_checks": 16, "manifest_sha256": cur_m, "git_head_sha": "0" * 40, "checks": full_ok_checks}),
        encoding="utf-8",
    )
    assert mod.verify_g0_receipts(fake_no_src, proj_root, cur_m, cur_src)["passed"] is False
    # Contradictory detail.passed=False MUST fail
    bad_det_checks = json.loads(json.dumps(full_ok_checks))
    bad_det_checks[mod.EXPECTED_16_G0_CHECK_KEYS[0]]["detail"]["passed"] = False
    fake_bad_det = tmp_path / "bad_det_g0.json"
    fake_bad_det.write_text(
        json.dumps({"spec_version": mod.U6_SPEC_VERSION, "all_16_passed": True, "passed_count": 16, "total_checks": 16, "manifest_sha256": cur_m, "u6_src_tree_sha256": cur_src, "git_head_sha": "0" * 40, "checks": bad_det_checks}),
        encoding="utf-8",
    )
    v_det = mod.verify_g0_receipts(fake_bad_det, proj_root, cur_m, cur_src)
    assert v_det["passed"] is False and "check_detail_not_strict_true" in v_det["reason"]
    # HEAD^{tree} object SHA in git_head_sha MUST fail commit type check
    import subprocess
    tree_sha = subprocess.run(["git", "rev-parse", "HEAD^{tree}"], cwd=str(proj_root), capture_output=True, text=True, check=True).stdout.strip()
    fake_tree = tmp_path / "tree_g0.json"
    fake_tree.write_text(
        json.dumps({"spec_version": mod.U6_SPEC_VERSION, "all_16_passed": True, "passed_count": 16, "total_checks": 16, "manifest_sha256": cur_m, "u6_src_tree_sha256": cur_src, "git_head_sha": tree_sha, "checks": full_ok_checks}),
        encoding="utf-8",
    )
    v_tree = mod.verify_g0_receipts(fake_tree, proj_root, cur_m, cur_src)
    assert v_tree["passed"] is False and "not_commit" in v_tree["reason"]

    # P1-7: Git worktree boundary check rejects paths inside git toplevel (even outside Hegel Machine/)
    forbidden = mod._git_forbidden_secret_roots(proj_root)
    git_top = forbidden[1] if len(forbidden) > 1 else proj_root
    assert mod._path_is_inside_any(git_top / "sibling_secret.hex", forbidden) is not None
    assert mod._path_is_inside_any(tmp_path / "external_secret.hex", forbidden) is None

    # P1-6: Namespace-scoped durable attempt slot blocks restart after completed/aborted or identity mismatch
    att_path = tmp_path / "u6_v6_confirmation_track_a.attempt.json"
    ident = {"freeze_token": "tok1", "canonical_out_dir": str(tmp_path / "canon_a")}
    rec_run = mod.acquire_confirmation_attempt_slot(att_path, ident)
    assert rec_run["status"] == "running"
    assert mod.acquire_confirmation_attempt_slot(att_path, ident)["status"] == "running"
    with pytest.raises(SystemExit):
        mod.acquire_confirmation_attempt_slot(att_path, {"freeze_token": "tok1", "canonical_out_dir": str(tmp_path / "other")})
    mod._atomic_write_text(att_path, json.dumps({"status": "completed", "identity": ident, "summary_sha256": "abc"}))
    with pytest.raises(SystemExit):
        mod.acquire_confirmation_attempt_slot(att_path, ident)
    mod._atomic_write_text(att_path, json.dumps({"status": "aborted", "identity": ident, "error": "boom"}))
    with pytest.raises(SystemExit):
        mod.acquire_confirmation_attempt_slot(att_path, ident)

    # P1-5 / P1-6 / P1-7: Tracked inline freeze manifest authenticates ALL fields, rejects shared master,
    # rejects relative out-dir/lock-dir, and authenticates live HEAD + sweep_script_sha256!
    ring_a, _ = V6StreamKeyRing.generate_confirmation_ring(U6_V6_NS_CONF_TRACK_A)
    ring_b, _ = V6StreamKeyRing.generate_confirmation_ring(mod.U6_V6_NS_CONF_TRACK_B)
    head_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(proj_root), capture_output=True, text=True, check=True).stdout.strip()
    parent_sha = subprocess.run(["git", "rev-parse", "HEAD^"], cwd=str(proj_root), capture_output=True, text=True, check=True).stdout.strip()
    sweep_sha = mod._sweep_script_sha256()
    good_manifest = {
        "approved_parent_commit_sha": parent_sha,
        "g0_code_sha": head_sha,
        "u6_src_tree_sha256": cur_src,
        "g0_receipts_sha256": "b" * 64,
        "manifest_sha256": cur_m,
        "runtime_pin": mod._current_runtime_pin(),
        "canonical_lock_dir": str((tmp_path / "ext_locks").resolve()),
        "namespaces": {
            U6_V6_NS_CONF_TRACK_A: {
                "root_commitment_sha256": ring_a.root_commitment_sha256,
                "master_key_id_sha256": ring_a.master_key_id_sha256,
                "canonical_out_dir": str((tmp_path / "out_a").resolve()),
            },
            mod.U6_V6_NS_CONF_TRACK_B: {
                "root_commitment_sha256": ring_b.root_commitment_sha256,
                "master_key_id_sha256": ring_b.master_key_id_sha256,
                "canonical_out_dir": str((tmp_path / "out_b").resolve()),
            },
        },
    }
    ftok = mod.compute_freeze_manifest_sha256(good_manifest)
    cli_tok = mod.compute_cli_execution_token(ftok, head_sha, sweep_sha)
    # Reject /proc/self/cwd pseudo-path alias AND symlinks (Codex P1-6)!
    with pytest.raises(SystemExit):
        mod._validate_canonical_abs_path("/proc/self/cwd/ext_locks", "canonical_lock_dir")
    sym_dir = tmp_path / "sym_locks"
    sym_dir.symlink_to(tmp_path / "ext_locks")
    with pytest.raises(SystemExit):
        mod._validate_canonical_abs_path(str(sym_dir), "canonical_lock_dir")
    # Tampering sweep_sha or git_head invalidates cli_tok!
    assert mod.compute_cli_execution_token(ftok, head_sha, "0" * 64) != cli_tok
    assert mod.compute_cli_execution_token(ftok, "1" * 40, sweep_sha) != cli_tok
    # Positive simultaneous dual-namespace validation (mocking clean git status + single-file freeze commit diff)
    clean_proc = subprocess.CompletedProcess(["git"], 0, stdout="", stderr="")
    commit_proc = subprocess.CompletedProcess(["git"], 0, stdout="commit\n", stderr="")
    diff_sweep_proc = subprocess.CompletedProcess(["git"], 0, stdout="Hegel Machine/scripts/run_u6_sweep.py\n", stderr="")
    orig_sub_run = mod.subprocess.run

    def _mock_git(cmd, *a, **kw):
        if cmd[:2] == ["git", "status"]:
            return clean_proc
        if cmd[:3] == ["git", "cat-file", "-t"]:
            return commit_proc
        if cmd[:3] == ["git", "diff", "--name-only"] and f"{parent_sha}..{head_sha}" in cmd:
            return diff_sweep_proc
        return orig_sub_run(cmd, *a, **kw)

    with patch.object(mod.subprocess, "run", side_effect=_mock_git):
        fb_a = mod.validate_confirmation_freeze(
            mode="conf_track_a", namespace=U6_V6_NS_CONF_TRACK_A,
            requested_out_dir=(tmp_path / "out_a").resolve(), cli_token=cli_tok,
            root_commitment=ring_a.root_commitment_sha256, master_key_id=ring_a.master_key_id_sha256,
            git_head=head_sha, src_tree_sha=cur_src, sweep_sha=sweep_sha,
            cur_manifest_sha=cur_m, runtime_pin=mod._current_runtime_pin(),
            g0_verif={"passed": True, "g0_code_sha": head_sha, "g0_sha256": "b" * 64},
            project_root=proj_root, approved_token=ftok, approved_manifest=good_manifest,
        )
        fb_b = mod.validate_confirmation_freeze(
            mode="conf_track_b", namespace=mod.U6_V6_NS_CONF_TRACK_B,
            requested_out_dir=(tmp_path / "out_b").resolve(), cli_token=cli_tok,
            root_commitment=ring_b.root_commitment_sha256, master_key_id=ring_b.master_key_id_sha256,
            git_head=head_sha, src_tree_sha=cur_src, sweep_sha=sweep_sha,
            cur_manifest_sha=cur_m, runtime_pin=mod._current_runtime_pin(),
            g0_verif={"passed": True, "g0_code_sha": head_sha, "g0_sha256": "b" * 64},
            project_root=proj_root, approved_token=ftok, approved_manifest=good_manifest,
        )
        # A different real commit (parent_sha) MUST be rejected even with a newly computed CLI digest (Codex P1-5)!
        alt_cli = mod.compute_cli_execution_token(ftok, parent_sha, sweep_sha)
        with pytest.raises(SystemExit):
            mod.validate_confirmation_freeze(
                mode="conf_track_a", namespace=U6_V6_NS_CONF_TRACK_A,
                requested_out_dir=(tmp_path / "out_a").resolve(), cli_token=alt_cli,
                root_commitment=ring_a.root_commitment_sha256, master_key_id=ring_a.master_key_id_sha256,
                git_head=parent_sha, src_tree_sha=cur_src, sweep_sha=sweep_sha,
                cur_manifest_sha=cur_m, runtime_pin=mod._current_runtime_pin(),
                g0_verif={"passed": True, "g0_code_sha": head_sha, "g0_sha256": "b" * 64},
                project_root=proj_root, approved_token=ftok, approved_manifest=good_manifest,
            )
    assert fb_a["freeze_token"] == fb_b["freeze_token"] == ftok
    assert fb_a["canonical_lock_dir"] == fb_b["canonical_lock_dir"] == (tmp_path / "ext_locks").resolve()
    # Tampering canonical_out_dir invalidates ftok!
    tampered_m = json.loads(json.dumps(good_manifest))
    tampered_m["namespaces"][U6_V6_NS_CONF_TRACK_A]["canonical_out_dir"] = str((tmp_path / "hijack").resolve())
    assert mod.compute_freeze_manifest_sha256(tampered_m) != ftok
    # Shared master secret across Track A and Track B MUST be rejected even with a fresh ftok!
    shared_secret = bytes(range(1, 33))
    r_sa = V6StreamKeyRing.from_master_root(U6_V6_NS_CONF_TRACK_A, shared_secret)
    r_sb = V6StreamKeyRing.from_master_root(mod.U6_V6_NS_CONF_TRACK_B, shared_secret)
    shared_m = json.loads(json.dumps(good_manifest))
    shared_m["namespaces"][U6_V6_NS_CONF_TRACK_A]["root_commitment_sha256"] = r_sa.root_commitment_sha256
    shared_m["namespaces"][U6_V6_NS_CONF_TRACK_A]["master_key_id_sha256"] = r_sa.master_key_id_sha256
    shared_m["namespaces"][mod.U6_V6_NS_CONF_TRACK_B]["root_commitment_sha256"] = r_sb.root_commitment_sha256
    shared_m["namespaces"][mod.U6_V6_NS_CONF_TRACK_B]["master_key_id_sha256"] = r_sb.master_key_id_sha256
    s_ftok = mod.compute_freeze_manifest_sha256(shared_m)
    s_cli = mod.compute_cli_execution_token(s_ftok, head_sha, sweep_sha)
    with pytest.raises(SystemExit):
        mod.validate_confirmation_freeze(
            mode="conf_track_a", namespace=U6_V6_NS_CONF_TRACK_A,
            requested_out_dir=(tmp_path / "out_a").resolve(), cli_token=s_cli,
            root_commitment=r_sa.root_commitment_sha256, master_key_id=r_sa.master_key_id_sha256,
            git_head=head_sha, src_tree_sha=cur_src, sweep_sha=sweep_sha,
            cur_manifest_sha=cur_m, runtime_pin=mod._current_runtime_pin(),
            g0_verif={"passed": True, "g0_code_sha": head_sha, "g0_sha256": "b" * 64},
            project_root=proj_root, approved_token=s_ftok, approved_manifest=shared_m,
        )
    # Relative canonical_out_dir MUST be rejected (prevents multi-checkout reset, P1-6)!
    rel_m = json.loads(json.dumps(good_manifest))
    rel_m["namespaces"][U6_V6_NS_CONF_TRACK_A]["canonical_out_dir"] = "relative/out_a"
    r_ftok = mod.compute_freeze_manifest_sha256(rel_m)
    r_cli = mod.compute_cli_execution_token(r_ftok, head_sha, sweep_sha)
    with pytest.raises(SystemExit):
        mod.validate_confirmation_freeze(
            mode="conf_track_a", namespace=U6_V6_NS_CONF_TRACK_A,
            requested_out_dir=(proj_root / "relative/out_a").resolve(), cli_token=r_cli,
            root_commitment=ring_a.root_commitment_sha256, master_key_id=ring_a.master_key_id_sha256,
            git_head=head_sha, src_tree_sha=cur_src, sweep_sha=sweep_sha,
            cur_manifest_sha=cur_m, runtime_pin=mod._current_runtime_pin(),
            g0_verif={"passed": True, "g0_code_sha": head_sha, "g0_sha256": "b" * 64},
            project_root=proj_root, approved_token=r_ftok, approved_manifest=rel_m,
        )
    # Default hard-locked state refuses validation
    with pytest.raises(SystemExit):
        mod.validate_confirmation_freeze(
            mode="conf_track_a", namespace=U6_V6_NS_CONF_TRACK_A,
            requested_out_dir=(tmp_path / "out_a").resolve(), cli_token=cli_tok,
            root_commitment=ring_a.root_commitment_sha256, master_key_id=ring_a.master_key_id_sha256,
            git_head=head_sha, src_tree_sha=cur_src, sweep_sha=sweep_sha,
            cur_manifest_sha=cur_m, runtime_pin=mod._current_runtime_pin(),
            g0_verif={"passed": True, "g0_code_sha": head_sha, "g0_sha256": "b" * 64},
            project_root=proj_root,
        )

    # P1-8: Diagnostic-run contract errors MUST flip G0_OK=False and FAIL verdict in Track-A aggregation
    n_dev = 16
    pos = [0.05 + 0.002 * ((i % 5) - 2) for i in range(n_dev)]
    base_primary = []
    for cond in U6_V6_TRACK_A_CONDITIONS:
        for arm in U6_ALL_ARMS:
            for i in range(n_dev):
                u_val = 0.90 if arm == "U6_Tree_WithPrior" else (0.84 if "NoPrior" in arm else 0.85)
                if arm == "U6_Tree_NoPrior":
                    u_val = 0.84
                if arm == "AdaptiveFlat_NoPrior_MatchedRevision":
                    u_val = 0.78
                if arm == "AdaptiveFlat_WithPrior_MatchedRevision":
                    u_val = 0.84
                if arm == "AdaptiveFlat_WithPrior":
                    u_val = 0.82
                if arm == "AdaptiveFlat_NoPrior":
                    u_val = 0.78
                base_primary.append({
                    "condition": cond, "arm": arm, "lineage_idx": i,
                    "u_all": u_val, "u_core": u_val, "u_rev": u_val, "delta_e05_jump": 0.05,
                    "subset_utilities": {"cold_start_subset": u_val, "ancestor_return_subset": u_val},
                    "ancestor_diag": {"utility": u_val, "rmse": 0.01, "rmse_le_tol": True, "l_pf_bits": 100, "solves": 2, "surrogate_fg": 10},
                    "opportunities": [{"condition": cond, "arm": arm, "lineage_idx": i, "is_eligible": True, "authorized_cert": True, "erroneous_cert": False, "abstained": False}],
                    "distinct_receipts_issued": 1, "formally_false_p_in_receipts": 0,
                    "formal_p_in_audit": {"certified_receipts_audited": 1, "n_mc_per_receipt": 4096},
                    "sibling_b_noninterference_violations": 0, "contract_errors": [],
                    "compute": {"total_solves": 100, "total_candidate_evals": 300, "total_screen_evals": 1000, "total_auxiliary_evals": 50, "total_main_auxiliary_evals": 30, "total_retro_auxiliary_evals": 20, "total_retro_solves": 4, "total_retro_cand_evals": 20, "total_surrogate_fg_evals": 500, "active_queries_used": 0, "wall_ms": 10.0},
                    "phase_compute_totals": {"phase1_solves": 20, "active_refit_solves": 2, "tier1_solves": 18, "prior_solves": 4, "phase3_solves": 72, "retro_solves": 4, "retro_cand_evals": 20, "retro_aux_evals": 20, "main_aux_evals": 30, "retro_targets_checked": 2, "retro_targets_updated": 1},
                    "prior_ledger": {"false_relation_total": 2, "false_relation_revoked": 2, "false_relation_unassessed": 0, "valid_prior_total": 5, "valid_prior_destroyed": 0, "valid_exact_total": 4, "valid_exact_destroyed": 0, "valid_limiting_total": 1, "valid_limiting_destroyed": 0, "valid_relations_total": 3, "valid_relations_revoked": 0},
                })
    diag_with_err = []
    for cond in mod.U6_V6_DEV_DIAG_CONDITIONS:
        for arm in mod.U6_V6_DEV_DIAG_ARMS:
            for i in range(n_dev):
                rec_d = json.loads(json.dumps(base_primary[0]))
                rec_d["condition"] = cond
                rec_d["arm"] = arm
                rec_d["lineage_idx"] = i
                rec_d["contract_errors"] = ["synthetic_diag_violation"] if (cond == "DH_P1" and i == 0) else []
                diag_with_err.append(rec_d)
    agg_bad = mod._aggregate_v6_track_a(base_primary, diag_with_err, n_lineages=n_dev, allow_dev_n=True, g0_all_16_passed=True)
    assert agg_bad["gate_evaluation"]["gates"]["G0_OK"] is False
    assert agg_bad["gate_evaluation"]["verdict"] == "FAIL"
