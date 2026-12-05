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
)
from hegel_machine.u6.u6_shared_proposer import (
    EventBudgetTracker,
    build_screened_orbits,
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
