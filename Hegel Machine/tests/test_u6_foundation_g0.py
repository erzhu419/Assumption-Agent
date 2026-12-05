"""Comprehensive pytest suite for Hegel Machine U6 foundation modules:
u6_manifest, u6_interval_cert, u6_coding_and_eb, u6_prior_quarantine,
u6_shared_proposer, and u6_gate_evaluator (`U6_FROZEN_SPEC_v5`).
"""

from __future__ import annotations

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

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
    huber_loss_bits,
    pack_framed_bytes,
    predict_decoded_model,
    robust_residual_scale,
    unpack_framed_bytes,
    wire_roundtrip,
)
from hegel_machine.u6.u6_gate_evaluator import (
    TRACK_A_REQUIRED_CONTRASTS,
    apply_holm_bonferroni,
    compute_cell_certification_metrics,
    evaluate_track_a_gates,
    evaluate_track_b_secondary,
    paired_t_summary,
    rmse_to_utility,
)
from hegel_machine.u6.u6_interval_cert import (
    DIV,
    certify_stage1,
    exp_point_div,
    sin_div,
    tanh_point_div,
    verify_all_15_stage2_uniform_bounds,
)
from hegel_machine.u6.u6_manifest import (
    CATALOG_BY_ID,
    U6_CATALOG_TYPES,
    U6_PRIMARY_ARMS,
    U6_TOL,
    U6_TRACK_A_REGIMES,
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
    scope_guard_digest,
)
from hegel_machine.u6.u6_shared_proposer import (
    EventBudgetTracker,
    build_screened_orbits,
    propose_for_domain,
)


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
    # 1. Host libm tanh(0.074) counterexample strictly enclosed
    t074 = tanh_point_div(Decimal("0.074"))
    s, term = Fraction(0), Fraction(1)
    y = Fraction(148, 1000)
    for k in range(35):
        s += term
        term = term * y / (k + 1)
    el, eh = s, s + term / (1 - y / 36)
    assert Fraction(t074.lo) <= (el - 1) / (el + 1)
    assert Fraction(t074.hi) >= (eh - 1) / (eh + 1)

    # 2. exp & sin stationary points strictly enclosed
    e1 = exp_point_div(Decimal("1"))
    e_true_mid = Decimal("2.71828182845904523536028747135266")
    assert e1.lo <= e_true_mid <= e1.hi
    assert e1.hi - e1.lo < Decimal("1e-25")
    s_peak = sin_div(DIV(Decimal("1.0"), Decimal("2.0")))
    assert s_peak.hi == Decimal("1")

    # 3. Exact rational Path 1A: TB5(0.21, 0.70) vs Duffing & bilinear
    r_duff = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 13)
    r_bil = certify_stage1(11, [Fraction("0.21"), Fraction("0.70")], [("0.8", "1.8"), ("0.8", "1.8")], 8)
    assert not r_duff.certified_pass
    assert r_duff.exact_res2_frac == Fraction(233006427225859, 4748703500000000)
    assert r_bil.certified_pass
    assert r_bil.exact_res2_frac == Fraction(299239129, 234375000)

    # 4. Outward-rounded Path 1B: sum_rational_pair(1.3, 0.5, 1.3, 0.5) vs bilinear
    r_rat = certify_stage1(12, [1.3, 0.5, 1.3, 0.5], [("-2.0", "2.0"), ("-2.0", "2.0")], 8, n_cells_2d=32)
    assert r_rat.certified_pass
    assert 0.301 <= r_rat.rmse_lo_float <= 1.1558762598074115

    # 5. All 15 Stage-2 uniform proofs pass >= 0.3128 frozen floor
    s2 = verify_all_15_stage2_uniform_bounds()
    assert len(s2) == 15
    assert all(cr.certified_pass and cr.rmse_lo_float >= 0.3128 for cr in s2.values())

    # 6. Exact directed sqrt & 40-digit negation/sq/negative-binary-tanh enclosures
    from hegel_machine.u6.u6_interval_cert import downward_sqrt_to_float, relke_factor_div, tanh_div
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


def test_bit_level_wire_codec_and_framed_bytes() -> None:
    for n in (1, 2, 3, 4, 7, 15, 32, 100):
        b = encode_elias_gamma(n)
        v, pos = decode_elias_gamma(b, 0)
        assert v == n and pos == len(b)

    dic = CodingDictionary.build(
        active_concepts=[ConceptSnapshotEntry("c1", 1, 1, (2.0, -1.0))],
        prior_templates=[PriorSnapshotEntry("P0", "v1", 9)],
    )
    m = ModelState(
        branches=(
            BranchState("01", 1, (OrbitMember((1,), 0),), (2.0, -1.0), (GuardClause.from_float(0, False, 1.25),), 0, False),
            BranchState("10", 9, (OrbitMember((0, 1), 0), OrbitMember((1, 2), 1)), (1.25, -2.5, 0.5), (), 0, True),
        )
    )
    m_dec, bits, l_pf, sha = wire_roundtrip(m, dic)
    assert m_dec == m and l_pf == len(bits) and len(sha) == 64
    framed = pack_framed_bytes(bits)
    assert unpack_framed_bytes(framed) == bits

    with pytest.raises(ValueError):
        decode_bits("101100000", dic)
    with pytest.raises(ValueError):
        decode_bits(bits, CodingDictionary.build())  # empty dicts reject '01'/'10'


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
        y1 = eval_primitive(tid, (0, 1), theta, X)
        y2 = eval_primitive(tid, (0, 1), theta_sw, X_swap_01)
        assert np.array_equal(y1, y2), f"Zero-ULP swap failed on {spec.name}"

    for tid in (19, 20, 21, 22):
        spec = CATALOG_BY_ID[tid]
        theta = tuple(p.quantize_value(0.65 * p.lo + 0.35 * p.hi + 0.37) for p in spec.params)
        theta_sw = spec.apply_swap(theta)
        assert spec.apply_swap(theta_sw) == theta
        y1 = eval_primitive(tid, (0, 1, 2), theta, X)
        y2 = eval_primitive(tid, (0, 1, 2), theta_sw, X_swap_12)
        assert np.array_equal(y1, y2), f"Zero-ULP swap failed on {spec.name}"


def test_clopper_pearson_and_row_lifecycle_guards() -> None:
    # Exact verified CP operating points at n_val = 9
    assert abs(clopper_pearson_lcb(9, 9, 1) - 0.663733) < 1e-5
    assert abs(clopper_pearson_lcb(8, 9, 1) - 0.517503) < 1e-5
    assert abs(clopper_pearson_lcb(9, 9, 2) - 0.587462) < 1e-5
    assert abs(clopper_pearson_lcb(9, 9, 3) - 0.543916) < 1e-5
    assert abs(clopper_pearson_lcb(9, 9, 4) - 0.513904) < 1e-5
    assert abs(clopper_pearson_lcb(9, 9, 5) - 0.491266) < 1e-5
    assert not evaluate_holdout_certification(np.zeros(9), np.zeros(9), attempt_m=5).certified

    # Zero-centered trimmed RMS does NOT mask constant bias
    assert abs(robust_residual_scale(np.full(10, 0.5)) - 0.5) < 1e-12

    # Domain-label-independent row_uid split + SPENT_ASSESS guard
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


def test_gate_evaluator_total_verdicts_and_track_b() -> None:
    assert abs(rmse_to_utility(0.0) - 1.0) < 1e-12
    assert abs(rmse_to_utility(1.2) - 0.0) < 1e-12
    assert abs(rmse_to_utility(5.0) - 0.0) < 1e-12

    # Paired-t + Holm monotonicity
    r1 = paired_t_summary([0.05, 0.06, 0.04, 0.055, 0.045, 0.052], "c1")
    r2 = paired_t_summary([0.001, -0.002, 0.003, -0.001, 0.002, 0.0], "c2")
    holm = apply_holm_bonferroni([r1, r2])
    assert holm[0].holm_adj_p is not None and holm[0].holm_adj_p < 0.01
    assert holm[1].holm_adj_p is not None and holm[1].holm_adj_p > 0.5

    # Track-B secondary evaluator smoke
    tb_payload = {
        "contrasts": {
            "TrackB_P1_delta_prior": [0.04 + 0.003 * ((i % 3) - 1) for i in range(16)],
            "TrackB_P1_delta_arch": [0.03 + 0.003 * ((i % 3) - 1) for i in range(16)],
            "TrackB_P2_sib_arch": [0.10 + 0.01 * ((i % 3) - 1) for i in range(16)],
            "TrackB_P3_noninf": [0.001 + 0.001 * ((i % 3) - 1) for i in range(16)],
            "TrackB_Hier_P1": [0.01 + 0.002 * ((i % 3) - 1) for i in range(16)],
        }
    }
    tb_res = evaluate_track_b_secondary(tb_payload)
    assert len(tb_res["holm_significant_positive"]) == 3
    assert tb_res["TrackB_P3_noninf_pass"] is True
    assert tb_res["valid"] and tb_res["verdict"] == "PASS"

    contrasts = tb_payload["contrasts"]
    tb_17 = evaluate_track_b_secondary({"contrasts": {k: v + v[:1] for k, v in contrasts.items()}, "expected_n": 17})
    assert not tb_17["valid"] and tb_17["verdict"] == "FAIL"
    tb_bad = evaluate_track_b_secondary({"contrasts": {**contrasts, "TrackB_P1_delta_prior": ["bad"] * 16}})
    assert not tb_bad["valid"] and tb_bad["verdict"] == "FAIL"
    assert evaluate_track_b_secondary({"contrasts": contrasts, "expected_n": "bad"})["verdict"] == "FAIL"
    for malformed in ([True] * 16, [True] + [0.04] * 15, [0.5 + 1j] * 16, [1e308] * 16):
        result = evaluate_track_b_secondary({"contrasts": {**contrasts, "TrackB_P1_delta_prior": malformed}})
        assert not result["valid"] and result["verdict"] == "FAIL"

    tb_unresolved = evaluate_track_b_secondary({"contrasts": {**contrasts, "TrackB_P1_delta_prior": [-0.04, 0.04] * 8}})
    assert tb_unresolved["valid"] and tb_unresolved["verdict"] == "INCONCLUSIVE / NO_ESCALATION"
    tb_negative = evaluate_track_b_secondary({"contrasts": {**contrasts, "TrackB_P1_delta_prior": [-0.04] * 16}})
    assert tb_negative["valid"] and tb_negative["verdict"] == "FAIL"
    tb_inferior = evaluate_track_b_secondary({"contrasts": {**contrasts, "TrackB_P3_noninf": [-0.02] * 16}})
    assert tb_inferior["valid"] and tb_inferior["verdict"] == "FAIL"


def test_track_a_rejects_nonfrozen_sizes_and_impossible_counts() -> None:
    names = [name for name, _ in TRACK_A_REQUIRED_CONTRASTS]
    names.extend(f"Gamma_{reg}" for reg in U6_TRACK_A_REGIMES)
    names.extend(("P1_delta_arch_scarce_all", "P3_delta_cum_vs_tree_noprior", "Hier_P1", "Hier_P2", "Hier_P2_E05"))
    payload = {
        "contrasts": {name: [0.04] * 32 for name in names},
        "cell_cert_metrics": {
            f"{reg}__{arm}": {"certificate_coverage": 1.0, "operational_cert_error_rate": 0.0, "affected_runs": 0}
            for reg in U6_TRACK_A_REGIMES for arm in U6_PRIMARY_ARMS
        },
        "g0_all_14_passed": True, "primary_contract_errors": 0, "p2_sibling_b_violations": 0,
        "p2_false_rel_revoked": 16, "p2_false_rel_total": 16, "p2_valid_prior_destroyed": 0, "p2_valid_prior_total": 16,
        "p4_false_rel_revoked": 16, "p4_false_rel_total": 16, "p4_valid_prior_destroyed": 0, "p4_valid_prior_total": 16,
        "p3_solves_ratio": 1.0, "p3_evals_ratio": 1.0,
    }
    assert evaluate_track_a_gates(payload)["verdict"] == "PASS"
    p_33 = {**payload, "expected_n": 33, "contrasts": {name: [0.04] * 33 for name in names}}
    assert evaluate_track_a_gates(p_33)["verdict"] == "FAIL"
    dev = {**payload, "allow_dev_n": True, "expected_n": 16, "contrasts": {name: [0.04] * 16 for name in names}}
    assert evaluate_track_a_gates(dev)["verdict"] == "PASS"
    assert evaluate_track_a_gates({**payload, "allow_dev_n": True, "expected_n": 32})["verdict"] == "FAIL"
    assert evaluate_track_a_gates({**dev, "allow_dev_n": "False"})["verdict"] == "FAIL"

    for reg in ("p2", "p4"):
        for field in ("false_rel_revoked", "valid_prior_destroyed"):
            for count in (17, -1, 0.5, "bad"):
                result = evaluate_track_a_gates({**payload, f"{reg}_{field}": count})
                assert result["verdict"] == "FAIL"
                assert any(reason.startswith("INVALID_COUNT_PAIR:") for reason in result["hard_fail_reasons"])
    for field in ("expected_n", "max_affected_runs_allowed", "primary_contract_errors", "p3_solves_ratio"):
        assert evaluate_track_a_gates({**payload, field: "bad"})["verdict"] == "FAIL"


def test_scoped_retirement_persists_across_epochs_and_preserves_scope_isolation() -> None:
    t_high = PublicPriorTemplateSpec("T", "v1", 8, (0, 1), "D", "high", 0, None)
    t_low = PublicPriorTemplateSpec("T", "v1", 8, (0, 1), "D", "low", 0, None)
    r_high = PublicPriorRelationSpec("r", "T", "T", "D", "high", 0)
    reg = PriorQuarantineRegistry(PublicPriorPackage("fixture", (t_high,), (r_high,)))
    reg.revoked_relations.add("r")
    reg.retire_template_scoped("T", "D", "high")

    assert ("T", "D", scope_guard_digest("high")) in reg.retired_template_scopes
    for ep in (0, 1, 2, 3, 4):
        assert reg.is_template_retired("T", "D", "high")
        assert not reg.is_template_publicly_applicable(t_high, "D", ep)
        assert not reg.is_relation_publicly_applicable(r_high, "D", ep)

    # Different registered scope or different domain remains applicable
    assert not reg.is_template_retired("T", "D", "low")
    assert reg.is_template_publicly_applicable(t_low, "D", 3)
    assert not reg.is_template_retired("T", "D_other", "high")
    assert reg.is_template_publicly_applicable(t_high, "D_other", 3)

    # Ledger destruction matches strictly on (template_id, domain_id, scope_guard_digest)
    truth = PriorPackage(
        "truth_fixture",
        templates=(PriorTemplateSpec("T", "v1", 8, (0, 1), "D", "low", 0, 0, True, "limiting_scope"),),
        relations=(),
    )
    assert evaluate_prior_ledger(reg, truth)["valid_prior_destroyed"] == 0
    reg.retire_template_scoped("T", "D", "low")
    assert evaluate_prior_ledger(reg, truth)["valid_limiting_destroyed"] == 1

    # Multi-version same template_id ('low' vs 'high') MUST stay order-independent after high revocation!
    t_v1_low = PublicPriorTemplateSpec("T_mv", "v1", 8, (0, 1), "D_mv", "low", 0, None)
    t_v2_high = PublicPriorTemplateSpec("T_mv", "v2", 9, (0, 1), "D_mv", "high", 0, None)
    r_mv_low = PublicPriorRelationSpec("r_mv_low", "T_mv", "T_mv", "D_mv", "low", 0)
    r_mv_high = PublicPriorRelationSpec("r_mv_high", "T_mv", "T_mv", "D_mv", "high", 0)
    truth_mv = PriorPackage(
        "truth_mv",
        templates=(
            PriorTemplateSpec("T_mv", "v1", 8, (0, 1), "D_mv", "low", 0, None, True, "limiting_scope"),
            PriorTemplateSpec("T_mv", "v2", 9, (0, 1), "D_mv", "high", 0, None, False, "false"),
        ),
        relations=(
            PriorRelationSpec("r_mv_low", "T_mv", "T_mv", "D_mv", "low", 0, True),
            PriorRelationSpec("r_mv_high", "T_mv", "T_mv", "D_mv", "high", 0, False),
        ),
    )
    X_mv = np.random.default_rng(30450110).uniform(-1.5, 1.5, size=(18, 4))
    y_mv = 1.5 * X_mv[:, 0] * X_mv[:, 1] + 0.2
    for tmpl_order in ((t_v1_low, t_v2_high), (t_v2_high, t_v1_low)):
        reg_mv = PriorQuarantineRegistry(PublicPriorPackage("mv_pkg", tmpl_order, (r_mv_low, r_mv_high)))
        reg_mv.revoked_relations.add("r_mv_high")
        reg_mv.retire_template_scoped("T_mv", "D_mv", "high")
        assert not reg_mv.is_relation_publicly_applicable(r_mv_high, "D_mv", 1)
        assert reg_mv.is_relation_publicly_applicable(r_mv_low, "D_mv", 1)
        dic_mv = CodingDictionary.build(prior_templates=reg_mv.prior_snapshot_entries)
        out_mv = propose_for_domain("D_mv", 1, X_mv, y_mv, dic_mv, reg_mv, EventBudgetTracker(36, 144))
        assert "r_mv_low" in out_mv.tested_relations and "r_mv_high" not in out_mv.tested_relations
        assert evaluate_prior_ledger(reg_mv, truth_mv)["valid_prior_destroyed"] == 0


def test_scheduler_phase_quotas_and_phase2_screening_stop() -> None:
    # 1. Exact 6 Pro better-screened bilinear prior fixture: MUST fit in Phase 2
    X = np.random.default_rng(30450100).uniform(-1.0, 1.0, size=(18, 4))
    y = 0.06 * X[:, 0] * X[:, 1]
    pkg = PublicPriorPackage(
        "bilin_fixture",
        templates=(PublicPriorTemplateSpec("P_bilin", "v1", 8, (0, 1), "D", "high", 0, None),),
        relations=(),
    )
    reg = PriorQuarantineRegistry(pkg)
    dic = CodingDictionary.build(prior_templates=reg.prior_snapshot_entries)
    bud = EventBudgetTracker(36, 144)
    out = propose_for_domain("D", 0, X, y, dic, reg, bud)
    assert bud.prior_solves_used == 1
    assert any(c.source_kind == "prior_template" and c.type_id == 8 for c in out.all_candidates)

    # 2. Negative control: worse-screened non-relation prior MUST early-exit with 0 prior solves
    y_lin = 2.0 * X[:, 0] + 0.5
    bud_neg = EventBudgetTracker(36, 144)
    propose_for_domain("D", 0, X, y_lin, dic, reg, bud_neg)
    assert bud_neg.prior_solves_used == 0

    # 3. Persistent phase quotas across repeated propose_for_domain calls on the same EventBudgetTracker
    rng = np.random.default_rng(30450133)
    X6 = rng.uniform(-1.5, 1.5, size=(6, 4))
    y6 = 0.35 * X6[:, 0] * X6[:, 1] + 0.15 * np.sin(1.8 * X6[:, 2]) + rng.normal(0.0, 0.08, size=6)
    X10 = np.vstack([X6, rng.uniform(-1.5, 1.5, size=(4, 4))])
    y10 = np.concatenate([y6, rng.normal(0.0, 0.5, size=4)])
    many_tmpls = tuple(
        PublicPriorTemplateSpec(f"P_{i}", "v1", tid, (0, 1), "D", "high", 0, None)
        for i, tid in enumerate((8, 9, 10, 11, 12, 13, 18))
    )
    reg_many = PriorQuarantineRegistry(
        PublicPriorPackage(
            "many_priors",
            templates=many_tmpls,
            relations=(PublicPriorRelationSpec("r0", "P_1", "P_0", "D", "high", 0),),
        )
    )
    # Include 5 active concepts so Phase-1 active_refit <= 4 is also saturated and bounded!
    five_concepts = [
        ConceptSnapshotEntry(f"c{i}", i + 1, tid, tuple(p.quantize_value(p.mid) for p in CATALOG_BY_ID[tid].params))
        for i, tid in enumerate((1, 2, 3, 5, 6))
    ]
    dic_many = CodingDictionary.build(active_concepts=five_concepts, prior_templates=reg_many.prior_snapshot_entries)
    bud_cont = EventBudgetTracker(36, 144)
    propose_for_domain("D", 0, X6, y6, dic_many, reg_many, bud_cont)
    assert bud_cont.solves_used + 2 <= 36
    propose_for_domain("D", 0, X10, y10, dic_many, reg_many, bud_cont)
    assert bud_cont.active_refit_solves_used == 4
    assert bud_cont.tier1_solves_used == 10
    assert bud_cont.phase1_solves_used == 14
    assert 1 <= bud_cont.prior_solves_used <= 6
    assert bud_cont.phase1_solves_used + bud_cont.prior_solves_used + bud_cont.phase3_solves_used == bud_cont.solves_used
    assert bud_cont.solves_used <= 36
    assert bud_cont.cand_evals_used <= 144
    assert bud_cont.screen_evals_used <= 256

    # Also verify exact prior_solves_used == 6 saturation across continuation (6 target relations)
    reg_sat = PriorQuarantineRegistry(
        PublicPriorPackage(
            "sat_priors",
            templates=many_tmpls,
            relations=tuple(
                PublicPriorRelationSpec(f"r{i}", "P_6", f"P_{i}", "D", "high", 0) for i in range(6)
            ),
        )
    )
    dic_pri_only = CodingDictionary.build(prior_templates=reg_sat.prior_snapshot_entries)
    bud_pri = EventBudgetTracker(36, 144)
    propose_for_domain("D", 0, X6, y6, dic_pri_only, reg_sat, bud_pri)
    assert bud_pri.prior_solves_used == 6 and bud_pri.solves_used + 2 <= 36
    propose_for_domain("D", 0, X10, y10, dic_pri_only, reg_sat, bud_pri)
    assert bud_pri.tier1_solves_used == 10
    assert bud_pri.prior_solves_used == 6
    assert bud_pri.phase1_solves_used == 10
    assert bud_pri.phase1_solves_used + bud_pri.prior_solves_used + bud_pri.phase3_solves_used == bud_pri.solves_used
    assert bud_pri.solves_used <= 36

    # 4. Constant fallback on OPT_FAILED continuation MUST NOT exceed Tier-1 quota or bypass phase accounting!
    from unittest.mock import patch
    from hegel_machine.u6 import u6_shared_proposer as sp
    from hegel_machine.u6.u6_adaptive_flat import AdaptiveFlatEngine
    from hegel_machine.u6.u6_tree_engine import U6TreeEngine

    orig_fit = sp.fit_template_surrogate_and_decode
    rows6_f = [(f"f6_{i:02d}", tuple(float(v) for v in X6[i]), float(y6[i])) for i in range(6)]
    y4_f = rng.normal(0.0, 0.5, size=4)
    cb_f = lambda d, Xq, qi: [(f"fq{qi}_{i:02d}", tuple(float(v) for v in Xq[i]), float(y4_f[i])) for i in range(len(Xq))]
    for eng_f in (
        U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=reg_many.package),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=reg_many.package, matched_revision=False),
        AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=reg_many.package, matched_revision=True),
    ):
        tier1_calls = 0

        def _fail_nonconst(*args, **kwargs):
            nonlocal tier1_calls
            tid = kwargs["type_id"] if "type_id" in kwargs else args[0]
            x_arg = kwargs["X_tr"] if "X_tr" in kwargs else args[7]
            if CATALOG_BY_ID[tid].tier == 1:
                tier1_calls += 1
            if x_arg.shape[0] <= 6 or tid == 0:
                return orig_fit(*args, **kwargs)
            return FitResult("OPT_FAILED", None, "", 0, "", math.inf, math.inf, 1, 1)

        with patch.object(sp, "fit_template_surrogate_and_decode", side_effect=_fail_nonconst):
            tel_f = eng_f.observe_event(0, "opt_fail_cont", "D", rows6_f, allow_active_queries=True, query_callback=cb_f)
        assert tel_f.active_queries_made == 1
        assert tier1_calls == 10 and tel_f.tier1_solves_used == 10
        assert tel_f.phase1_solves_used + tel_f.prior_solves_used + tel_f.phase3_solves_used == tel_f.solves_used
        assert eng_f.contract_errors == []

    # 5. Phase-2 stop MUST NOT early-exit when an active guard-eligible target relation is omitted by 256-screen cap!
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
    bud_t22 = EventBudgetTracker(36, 144)
    bud_t22.screen_evals_used = 179  # Leaves 77 screen evals -> reaches type 8, omits guard-eligible type 22!
    out_t22 = propose_for_domain("D", 0, X, y_lin, dic_t22, reg_t22, bud_t22)
    assert any(r.relation_id == "r_t22" for r in out_t22.untested_relations)
    assert bud_t22.prior_solves_used == 1, "Phase 2 early-exited despite untested target relation r_t22!"

    # 6. Cap-boundary fallback (cand_evals == 144) MUST NOT read labels, score uncharged candidates, or fake OPT_TRUNCATED!
    bud_cap_a = EventBudgetTracker(36, 144)
    bud_cap_a.cand_evals_used = 144
    out_cap_a = propose_for_domain("D", 0, X, y_lin, dic, reg, bud_cap_a)
    bud_cap_b = EventBudgetTracker(36, 144)
    bud_cap_b.cand_evals_used = 144
    out_cap_b = propose_for_domain("D", 0, X, y_lin + 7.5, dic, reg, bud_cap_b)
    assert bud_cap_a.cand_evals_used == 144 and bud_cap_b.cand_evals_used == 144
    assert out_cap_a.winner.fit_result.status == "OPT_FAILED"
    assert out_cap_b.winner.fit_result.status == "OPT_FAILED"
    assert out_cap_a.winner.fit_result.candidate_evals_charged == 0
    assert out_cap_a.winner.fit_result.wire_sha256 == out_cap_b.winner.fit_result.wire_sha256

    # 7. Same-scope multi-version templates MUST NOT overwrite tested_relations, bypass Phase-2 stop, or starve other edges!
    t_sv_good = PublicPriorTemplateSpec("T_sv", "v1", 1, (0,), "D_sv", "high", 0, None)
    t_sv_bad = PublicPriorTemplateSpec("T_sv", "v2", 8, (0, 1), "D_sv", "high", 0, None)
    r_sv = PublicPriorRelationSpec("r_sv", "T_sv", "T_sv", "D_sv", "high", 0)
    X_sv = np.random.default_rng(30450100).uniform(-1.0, 1.0, size=(27, 4))
    y_sv = 2.0 * X_sv[:, 0] + 0.5
    rows_sv = [(f"sv_{i:02d}", tuple(float(v) for v in X_sv[i]), float(y_sv[i])) for i in range(27)]
    for ord_sv in ((t_sv_good, t_sv_bad), (t_sv_bad, t_sv_good)):
        pkg_sv = PublicPriorPackage("sv_pkg", ord_sv, (r_sv,))
        for eng_sv in (
            U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=pkg_sv),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=pkg_sv, matched_revision=False),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=pkg_sv, matched_revision=True),
        ):
            tel_sv = eng_sv.observe_event(0, "sv_ev", "D_sv", rows_sv, allow_active_queries=False)
            assert tel_sv.prior_solves_used == 1, f"Worse version bypassed Phase-2 stop: {tel_sv.prior_solves_used}"
            assert "r_sv" not in eng_sv.prior_registry.revoked_relations
            assert eng_sv.contract_errors == []

    # 6 versions of T in same scope + 1 distinct active target edge u MUST test BOTH r and u without starving u!
    six_t = tuple(
        PublicPriorTemplateSpec("T_many", f"v{i}", tid, (0, 1), "D_sv", "high", 0, None)
        for i, tid in enumerate((8, 9, 10, 11, 12, 13))
    )
    t_u = PublicPriorTemplateSpec("U_edge", "v1", 18, (0, 1), "D_sv", "high", 0, None)
    pkg_starve = PublicPriorPackage(
        "starve_pkg",
        templates=six_t + (t_u,),
        relations=(
            PublicPriorRelationSpec("r_many", "U_edge", "T_many", "D_sv", "high", 0),
            PublicPriorRelationSpec("u_other", "T_many", "U_edge", "D_sv", "high", 0),
        ),
    )
    reg_st = PriorQuarantineRegistry(pkg_starve)
    dic_st = CodingDictionary.build(prior_templates=reg_st.prior_snapshot_entries)
    out_st = propose_for_domain("D_sv", 0, X, y_lin, dic_st, reg_st, EventBudgetTracker(36, 144))
    assert "r_many" in out_st.tested_relations and "u_other" in out_st.tested_relations

    # 8. Expired fitted version v1 MUST NOT drive revocation at epoch 1 even if sibling version v2 activates at epoch 1!
    X_exp = np.random.default_rng(30450101).uniform(0.15, 0.65, size=(6, 4))
    rows_exp0 = [(f"ex0_{i:02d}", tuple(float(v) for v in X_exp[i]), 0.0) for i in range(6)]
    rows_exp1 = [(f"ex1_{i:02d}", tuple(float(v) for v in X_exp[i % 6]), 2.0) for i in range(27)]
    t_exp_v1 = PublicPriorTemplateSpec("T_exp", "v1", 15, (0, 1), "D_exp", "high", 0, 0)
    t_exp_v2 = PublicPriorTemplateSpec("T_exp", "v2", 0, (), "D_exp", "high", 1, None)
    r_exp = PublicPriorRelationSpec("r_exp", "T_exp", "T_exp", "D_exp", "high", 0)
    truth_exp = PriorPackage(
        "truth_exp",
        templates=(
            PriorTemplateSpec("T_exp", "v1", 15, (0, 1), "D_exp", "high", 0, 0, False, "false"),
            PriorTemplateSpec("T_exp", "v2", 0, (), "D_exp", "high", 1, None, True, "exact"),
        ),
        relations=(PriorRelationSpec("r_exp", "T_exp", "T_exp", "D_exp", "high", 0, True),),
    )
    for ord_exp in ((t_exp_v1, t_exp_v2), (t_exp_v2, t_exp_v1)):
        pkg_exp = PublicPriorPackage("exp_ver_pkg", ord_exp, (r_exp,))
        for eng_exp in (
            U6TreeEngine("U6_Tree_WithPrior", use_prior=True, prior_package=pkg_exp),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior", use_prior=True, prior_package=pkg_exp, matched_revision=False),
            AdaptiveFlatEngine("AdaptiveFlat_WithPrior_MatchedRevision", use_prior=True, prior_package=pkg_exp, matched_revision=True),
        ):
            eng_exp.observe_event(0, "exp_scarce", "D_exp", rows_exp0, allow_active_queries=False)
            assert eng_exp.domain_stores["D_exp"].domain_epoch_id == 0
            tel_exp = eng_exp.observe_event(1, "exp_abundant", "D_exp", rows_exp1, allow_active_queries=False)
            assert not tel_exp.support_shifted and eng_exp.domain_stores["D_exp"].domain_epoch_id == 1
            rec_exp = eng_exp.prior_registry.revocation_records["r_exp"]
            assert rec_exp.status == "UNASSESSED" and rec_exp.reason == "relation_scope_expired_at_epoch"
            assert not eng_exp.prior_registry.revoked_relations
            assert evaluate_prior_ledger(eng_exp.prior_registry, truth_exp)["valid_prior_destroyed"] == 0
            assert eng_exp.contract_errors == []
