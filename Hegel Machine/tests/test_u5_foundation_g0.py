"""Comprehensive G0 Protocol Integrity & Mathematical Foundation Tests for Hegel Machine U5.

Covers all 4 foundational modules:
1. `u5_coding_and_eb.py` (R2-P0-01 prefix AST codec, framing, Kraft, R2-P1-01 exact Huber CDF bin
   likelihood & decode-based execution, R2-P1-02 negative log-posterior Hessian Laplace & provenance,
   regional coherence check).
2. `u5_prior_quarantine.py` (5-state machine, zero premature authority, scope/version/receipt binding,
   high-field failure preserves low-field instance, decoupled (a_C, rho_C, s_C), post-hoc audit).
3. `u5_benchmark_worlds.py` (12-event stream, balanced orderings, randomized generator ranges,
   P2/P4 1-to-1 pairing & zero corruption flags, 32-pt clean probes, Event-12 return rows,
   U5ActiveQueryOracle hard caps, programmatic U4 seed & digest disjointness).
4. `u5_gate_evaluator.py` (Mode B primary vs Mode A diagnostic, paired-t LCB + 10k bootstrap,
   Clopper-Pearson LCB, Holm-Bonferroni, aggregate 1.15x resource check, PASS / FAIL /
   INCONCLUSIVE / NO_ESCALATION fixtures).
"""

from __future__ import annotations

from dataclasses import fields, replace
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hegel_machine.u5.u5_benchmark_worlds import (
    U5PublicProbeInput,
    assert_public_stream_clean,
    build_u5_lineage_world,
    compute_bounded_utility,
    verify_u5_seed_and_digest_disjointness,
)
from hegel_machine.u5.u5_coding_and_eb import (
    BitReader,
    BitWriter,
    _decode_model_scalar,
    _encode_model_scalar,
    decode_ast,
    decode_concatenated_models,
    decode_gamma,
    decode_model_state,
    decode_model_state_bits,
    decode_param,
    encode_ast,
    encode_gamma,
    encode_model_state,
    encode_model_state_bits,
    encode_param,
    eval_ast,
    estimate_posterior_prec_sqrt,
    gamma_bit_length,
    gaussian_mixture_bin_nll_bits,
    huber_bin_log_prob_nats,
    huber_bin_nll_bits,
    huber_cdf,
    huber_normalizer,
    model_code_length_bits,
    quantize_and_decode_params,
    quantize_param,
    regional_coherence_check,
    select_empirical_bayes_rho,
    u5_robust_fit,
)
from hegel_machine.u5.u5_gate_evaluator import (
    ARM_FLAT_NOPRIOR,
    ARM_FLAT_PRIOR,
    ARM_TREE_NOPRIOR,
    ARM_TREE_PRIOR,
    U5LineageScoreRecord,
    clopper_pearson_one_sided_lcb,
    compute_paired_t_and_bootstrap,
    evaluate_u5_gates,
    holm_bonferroni,
)
from hegel_machine.u5.u5_manifest import (
    DATA_BIN_WIDTH,
    DEFAULT_U5_BUDGET,
    EVENT12_RETURN_ROWS_PER_DOMAIN,
    GRAMMAR_PRIMITIVES_BINARY,
    GRAMMAR_PRIMITIVES_UNARY,
    GUARD_GRID_STEP,
    HUBER_DELTA,
    PARAM_GRID_STEP,
    PRIMARY_EVAL_MODE,
    PROBE_POINTS_PER_DOMAIN,
    PUBLIC_TOLERANCE_BASE,
    PriorHeritagePackage,
    PriorTemplateIR,
    RHO_GRID,
    U5BudgetConfig,
    U5ResourceLedger,
    U5_GENERATOR_RANGES,
    U5_STRESS_REGIMES,
    U5_SUITE_SEEDS,
    manifest_dict,
)
from hegel_machine.u5.u5_prior_quarantine import (
    AssessmentReceipt,
    PriorHeritageRegistry,
    PriorInstanceKey,
    compute_scope_guard_digest,
)
from hegel_machine.u5.u5_shared_proposer import quantize_guard_threshold


# =====================================================================
# 1. u5_coding_and_eb.py — R2-P0-01 Prefix Codec, Kraft & Framing
# =====================================================================


def test_elias_gamma_roundtrip_and_kraft() -> None:
    writer = BitWriter()
    kraft_sum = 0.0
    for n in range(1, 257):
        bits = encode_gamma(n, writer)
        assert bits == gamma_bit_length(n)
        kraft_sum += 2.0 ** (-bits)
    assert kraft_sum < 1.0  # Strictly < 1 for finite truncation of complete Kraft-1 code

    reader = BitReader(writer.to_bytes(), bit_length=writer.bit_length)
    for n in range(1, 257):
        assert decode_gamma(reader) == n
    assert reader.remaining == 0

    with pytest.raises(ValueError):
        encode_gamma(0, BitWriter())
    with pytest.raises(ValueError):
        decode_gamma(BitReader(b"\x00", bit_length=3))


def test_quantize_param_non_multiple_interval_and_malformed_rejection() -> None:
    # Interval width 1.37 is NOT an exact multiple of step=0.1 -> last bin representative must be hi=1.04
    bounds = (-0.33, 1.04)
    idx_hi, rep_hi = quantize_param(1.04, bounds, step=0.1)
    assert rep_hi == pytest.approx(1.04)
    idx_lo, rep_lo = quantize_param(-0.33, bounds, step=0.1)
    assert idx_lo == 0 and rep_lo == pytest.approx(-0.33)
    assert idx_hi == 14  # ceil(1.37 / 0.1) = 14 -> 15 legal bins in 4 bits (index 15 is unused!)

    # Round-trip decode-based execution
    decoded = quantize_and_decode_params({"a": 0.9999, "b": -0.3299}, {"a": bounds, "b": bounds}, step=0.1)
    assert isinstance(decoded, dict)
    assert bounds[0] <= decoded["a"] <= bounds[1]
    assert bounds[0] <= decoded["b"] <= bounds[1]

    # Unused bin codeword (15 >= 15) must be rejected with ValueError
    bad_w = BitWriter()
    bad_w.write_bits(15, 4)
    with pytest.raises(ValueError, match="Malformed quantized parameter"):
        decode_param(bounds, BitReader(bad_w.to_bytes(), bit_length=4), step=0.1)


def test_canonical_ticks_share_scalar_codes_across_boxes_but_reject_one_ulp() -> None:
    bounds = (-20.0, 20.0)
    assert quantize_param(1.234, (-5.0, 5.0), 0.001)[1] == quantize_param(1.234, bounds, 0.001)[1] == 1.234
    assert math.copysign(1.0, quantize_param(-0.0, (-0.0, -0.0), 0.001)[1]) == 1.0
    for value, step, expected_bits in (
        (1.234, PARAM_GRID_STEP, 16),
        (quantize_guard_threshold(0.17), GUARD_GRID_STEP, 12),
        (math.nextafter(1.234, 2.0), PARAM_GRID_STEP, 80),
    ):
        writer = BitWriter()
        _encode_model_scalar(value, bounds, step, writer)
        assert writer.bit_length == expected_bits
        reader = BitReader(writer.to_bytes(), bit_length=expected_bits)
        assert _decode_model_scalar(bounds, step, reader) == value


def test_r2_p0_01_ast_counterexample_and_bounded_kraft_enumeration() -> None:
    # Explicit R2-P0-01 counterexample: sin(sin(x)) vs x + x both have 3 nodes!
    ast_sin_sin = ("sin", ("sin", ("var", 0)))
    ast_add = ("add", ("var", 0), ("var", 0))

    w1 = BitWriter()
    encode_ast(ast_sin_sin, max_depth=2, n_vars=1, n_params=0, writer=w1)
    w2 = BitWriter()
    encode_ast(ast_add, max_depth=2, n_vars=1, n_params=0, writer=w2)
    assert w1.to_bitstring() != w2.to_bitstring()

    # Concatenated bit-level AST decoding without external delimiters
    w_cat = BitWriter()
    encode_ast(ast_sin_sin, 2, 1, 0, w_cat)
    encode_ast(ast_add, 2, 1, 0, w_cat)
    r_cat = BitReader(w_cat.to_bytes(), bit_length=w_cat.bit_length)
    assert decode_ast(2, 1, 0, r_cat) == ast_sin_sin
    assert decode_ast(2, 1, 0, r_cat) == ast_add
    assert r_cat.remaining == 0

    # Enumerate ALL legal ASTs up to depth 1 (n_vars=1, n_params=1) and check Kraft sum <= 1.0
    terminals = [("var", 0), ("param", 0), ("const", 0), ("const", 1)]
    all_asts = list(terminals)
    for op in GRAMMAR_PRIMITIVES_UNARY:
        for t in terminals:
            all_asts.append((op, t))
    for op in GRAMMAR_PRIMITIVES_BINARY:
        for t1 in terminals:
            for t2 in terminals:
                all_asts.append((op, t1, t2))

    seen_bits: set[str] = set()
    kraft = 0.0
    for tree in all_asts:
        w = BitWriter()
        blen = encode_ast(tree, max_depth=1, n_vars=1, n_params=1, writer=w)
        bs = w.to_bitstring()
        assert bs not in seen_bits
        seen_bits.add(bs)
        kraft += 2.0 ** (-blen)
        r = BitReader(w.to_bytes(), bit_length=w.bit_length)
        assert decode_ast(1, 1, 1, r) == tree
        assert r.remaining == 0
    assert kraft <= 1.0 + 1e-12


def test_full_model_framing_concatenation_malformed_and_tree_flat_equivalence() -> None:
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    pkg = world.prior_package

    # Semantically identical shared model represented in Tree vs Flat with DIFFERENT internal IDs & list order
    ir_tree = {
        "n_vars": 3,
        "max_ast_depth": 4,
        "shared_defs": [
            {
                "id": "tree_concept_alpha",
                "source": "prior",
                "template_id": "tpl_sat_rational_core",
                "role_perm": (0, 1, 2),
                "rho_index": 2,
                "params": [2.1, 1.2, 0.5, 0.1],
            },
            {
                "id": "tree_concept_beta",
                "source": "fresh",
                "n_params": 2,
                "body_ast": ("add", ("mul", ("param", 0), ("var", 0)), ("param", 1)),
                "rho_index": 0,
                "params": [1.5, -0.25],
            },
        ],
        "domain_bindings": [
            {
                "domain_index": 0,
                "guards": [{"feature_idx": 0, "op": "<=", "threshold": 1.5}],
                "kind": "shared_ref",
                "shared_id": "tree_concept_alpha",
            },
            {
                "domain_index": 1,
                "guards": [],
                "kind": "shared_ref",
                "shared_id": "tree_concept_beta",
                "local_params": [0.75],
                "local_ast": ("mul", ("param", 0), ("var", 1)),
            },
        ],
    }
    ir_flat = {
        "n_vars": 3,
        "max_ast_depth": 4,
        "shared_defs": [
            # Reversed order & renamed internal IDs!
            {
                "id": "flat_archive_entry_99",
                "source": "fresh",
                "n_params": 2,
                "body_ast": ("add", ("mul", ("param", 0), ("var", 0)), ("param", 1)),
                "rho": 0.0,
                "params": [1.5, -0.25],
            },
            {
                "id": "flat_archive_entry_07",
                "source": "prior",
                "template_id": "tpl_sat_rational_core",
                "role_perm": (0, 1, 2),
                "rho": RHO_GRID[2],
                "params": [2.1, 1.2, 0.5, 0.1],
            },
        ],
        "domain_bindings": [
            # Reversed binding order!
            {
                "domain_index": 1,
                "guards": [],
                "kind": "shared_ref",
                "shared_id": "flat_archive_entry_99",
                "local_params": [0.75],
                "local_ast": ("mul", ("param", 0), ("var", 1)),
            },
            {
                "domain_index": 0,
                "guards": [{"feature_idx": 0, "op": "<=", "threshold": 1.5}],
                "kind": "shared_ref",
                "shared_id": "flat_archive_entry_07",
            },
        ],
    }

    # Tree == Flat exact bit length and exact bytes!
    bits_tree = model_code_length_bits(ir_tree, pkg)
    bits_flat = model_code_length_bits(ir_flat, pkg)
    assert bits_tree == bits_flat
    b_tree = encode_model_state(ir_tree, pkg)
    b_flat = encode_model_state(ir_flat, pkg)
    assert b_tree == b_flat

    # Exact decode round-trip
    dec = decode_model_state(b_tree, pkg)
    assert dec["n_vars"] == 3
    assert len(dec["shared_defs"]) == 2
    assert len(dec["domain_bindings"]) == 2

    # Concatenated-record parsing (both bit-level and byte-level)
    w_cat = BitWriter()
    encode_model_state_bits(ir_tree, pkg, w_cat)
    encode_model_state_bits(ir_flat, pkg, w_cat)
    r_cat = BitReader(w_cat.to_bytes(), bit_length=w_cat.bit_length)
    d1 = decode_model_state_bits(r_cat, pkg)
    d2 = decode_model_state_bits(r_cat, pkg)
    assert r_cat.remaining == 0
    assert d1 == d2 == dec

    concat_models = decode_concatenated_models(b_tree + b_flat, pkg)
    assert len(concat_models) == 2
    assert concat_models[0] == concat_models[1] == dec

    # Complete consumption: extra trailing byte MUST raise ValueError
    with pytest.raises(ValueError, match="Unconsumed trailing data"):
        decode_model_state(b_tree + b"\x00", pkg)

    # Truncated bytes MUST raise ValueError
    with pytest.raises(ValueError):
        decode_model_state(b_tree[:-2], pkg)

    # Unused 3-bit rho codeword (index 6 or 7) MUST raise ValueError
    with pytest.raises(ValueError, match="out of valid RHO_GRID"):
        encode_model_state(
            {
                "n_vars": 2,
                "max_ast_depth": 2,
                "shared_defs": [],
                "domain_bindings": [
                    {
                        "domain_index": 0,
                        "guards": [],
                        "kind": "direct",
                        "source": "fresh",
                        "n_params": 1,
                        "body_ast": ("param", 0),
                        "rho_index": 6,
                        "params": [0.0],
                    }
                ],
            },
            pkg,
        )


def test_wire_preserves_roles_gauge_residual_frozen_values_and_precedence() -> None:
    off_grid = math.nextafter(0.9, 1.0)
    shared = {
        "id": "shared",
        "body_ast": ("mul", ("param", 0), ("var", 0)),
        "params": (2.0,),
    }
    wrapped = {
        "domain_index": 0,
        "kind": "shared_ref",
        "shared_id": "shared",
        "role_perm": (1, 0),
        "guards": [{"feature_idx": 0, "op": ">=", "threshold": off_grid}],
        "gauge_params": (off_grid, 1.75, -0.23),
        "gauge_kind": "raw",
        "shared_param_overrides": ((0, math.nextafter(2.0, 3.0)),),
        "local_params": (0.35, -0.55),
        "local_ast": ("add", ("param", 1), ("mul", ("param", 0), ("var", 1))),
        "offset_after_residual": True,
        "rho": 0.75,
    }
    direct = {
        "domain_index": 0,
        "kind": "direct",
        "body_ast": ("var", 0),
        "role_perm": (0, 1),
    }
    ir = {"n_vars": 2, "shared_defs": [shared], "domain_bindings": [wrapped, direct]}
    encoded = encode_model_state(ir)
    decoded = decode_model_state(encoded)
    assert encode_model_state(decoded) == encoded
    assert [binding["kind"] for binding in decoded["domain_bindings"]] == ["shared_ref", "direct"]
    decoded_wrapped, decoded_direct = decoded["domain_bindings"]
    for key in (
        "role_perm", "gauge_params", "gauge_kind", "shared_param_overrides",
        "local_params", "local_ast", "offset_after_residual", "rho",
    ):
        assert decoded_wrapped[key] == wrapped[key]
    assert decoded_wrapped["guards"][0]["op"] == ">="
    assert decoded_wrapped["guards"][0]["threshold"] == off_grid
    assert decoded_direct["role_perm"] == (0, 1)
    assert encode_model_state({**ir, "domain_bindings": [direct, wrapped]}) != encoded
    assert encode_model_state({
        **ir, "domain_bindings": [wrapped, {**direct, "role_perm": (1, 0)}],
    }) != encoded


def test_wire_shared_definition_ties_and_exact_prior_versions() -> None:
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    template_v1 = world.prior_package.templates[0]
    template_v2 = replace(template_v1, version=template_v1.version + 1)
    package = replace(world.prior_package, templates=(template_v2, template_v1))
    param_values = tuple(bounds[0] for bounds in template_v1.parameter_bounds.values())
    defs = [
        {
            "id": f"definition_{i}",
            "source": "prior",
            "template_id": template_v1.template_id,
            "template_version": version,
            "params": param_values,
        }
        for i, version in enumerate((template_v2.version, template_v1.version, template_v2.version))
    ]
    bindings = [
        {"domain_index": i, "kind": "shared_ref", "shared_id": defs[i]["id"]}
        for i in (2, 0, 1)
    ]
    ir = {"shared_defs": defs, "domain_bindings": bindings}
    encoded = encode_model_state(ir, package)
    assert encoded == encode_model_state({**ir, "shared_defs": list(reversed(defs))}, package)
    decoded = decode_model_state(encoded, package)
    assert [
        decoded["shared_defs"][binding["shared_index"]]["template_version"]
        for binding in decoded["domain_bindings"]
    ] == [template_v2.version, template_v1.version, template_v2.version]
    ambiguous = {key: value for key, value in defs[0].items() if key != "template_version"}
    with pytest.raises(ValueError, match="Expected one prior template"):
        encode_model_state({**ir, "shared_defs": [ambiguous, *defs[1:]]}, package)


# =====================================================================
# 2. u5_coding_and_eb.py — R2-P1-01 Huber Bin CDF & R2-P1-02 Laplace EB
# =====================================================================


def test_huber_cdf_bin_normalization_and_extreme_tail_stability() -> None:
    # Symmetry & monotonicity
    assert huber_cdf(0.0) == pytest.approx(0.5, abs=1e-12)
    for z in (0.2, 1.345, 3.0, 12.0):
        assert huber_cdf(-z) + huber_cdf(z) == pytest.approx(1.0, abs=1e-12)
        assert huber_cdf(z) > huber_cdf(0.0)

    # Sum over bin lattice equals 1.0 (true normalized discrete distribution!)
    dw = 0.05
    s_o = 1.0
    centers = np.arange(-30.0, 30.0, dw) + 0.5 * dw
    lps = huber_bin_log_prob_nats(centers, np.zeros_like(centers), s_o=s_o, delta=HUBER_DELTA, bin_width=dw)
    total_mass = float(np.sum(np.exp(lps)))
    assert total_mass == pytest.approx(1.0, abs=1e-6)

    # Extreme outliers (|z| = 50, 200, 1000) produce strictly finite, positive NLL bits (zero trimming!)
    y_ext = np.array([0.0, 50.0, -200.0, 1000.0])
    nll_ext = huber_bin_nll_bits(y_ext, np.zeros(4), s_o=1.0, delta=HUBER_DELTA, bin_width=DATA_BIN_WIDTH)
    assert math.isfinite(nll_ext) and nll_ext > 0.0
    # Verify outlier contributes linearly ~ delta * |z| / ln(2) in tail
    nll_1000 = huber_bin_nll_bits([1000.0], [0.0], s_o=1.0, delta=HUBER_DELTA, bin_width=DATA_BIN_WIDTH)
    nll_500 = huber_bin_nll_bits([500.0], [0.0], s_o=1.0, delta=HUBER_DELTA, bin_width=DATA_BIN_WIDTH)
    assert (nll_1000 - nll_500) == pytest.approx(HUBER_DELTA * 500.0 / math.log(2.0), rel=1e-4)


def test_huber_tail_keeps_exact_log_mass_when_the_endpoints_coincide() -> None:
    assert huber_cdf(-math.inf) == 0.0
    assert huber_cdf(math.inf) == 1.0
    values = np.array([-1e306, -1e12, 1e12, 1e306])
    half_width = DATA_BIN_WIDTH / 2.0
    delta = HUBER_DELTA
    tail_constant = delta**2 / 2.0 - math.log(delta * huber_normalizer())
    expected = -delta * np.abs(values) + math.log(2.0 * math.sinh(delta * half_width)) + tail_constant
    actual = huber_bin_log_prob_nats(values, np.zeros_like(values), s_o=1.0)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.00025)
    width = 1e-25
    for value in (10.0, -10.0):
        exact = -delta * abs(value) + math.log(2.0 * math.sinh(delta * width / 2.0)) + tail_constant
        assert huber_bin_log_prob_nats([value], [0.0], s_o=1.0, bin_width=width)[0] == pytest.approx(exact)


def test_fixed_floor_measurement_bins_have_identical_codes_for_same_bin() -> None:
    assert manifest_dict()["data_bin_convention"] == "fixed_floor_partition"
    for nll in (huber_bin_nll_bits, gaussian_mixture_bin_nll_bits):
        y1 = nll([1.000001], [0.0], s_o=0.024, bin_width=1e-4)
        y2 = nll([1.000099], [0.0], s_o=0.024, bin_width=1e-4)
        y3 = nll([1.000101], [0.0], s_o=0.024, bin_width=1e-4)
        assert y2 - y1 == 0.0
        assert y3 > y2
    nll_gauss = gaussian_mixture_bin_nll_bits
    centers = np.arange(-2.0, 2.0, 0.05) + 0.025
    assert sum(2.0 ** -nll_gauss([y], [0.0], s_o=0.024, bin_width=0.05) for y in centers) == pytest.approx(1.0)
    assert math.isfinite(nll_gauss([1e12, -1e12], [0.0, 0.0], s_o=1.0))
    # The Gaussian log mass itself exceeds binary64 range; avoid NaN when both terms underflow.
    assert nll_gauss([1e306], [0.0], s_o=1.0) == math.inf


def test_robust_fit_decode_execution_and_budget_enforcement() -> None:
    rng = np.random.default_rng(42)
    x = rng.uniform(0.0, 2.0, size=(30, 1))
    y = 1.75 * x[:, 0] - 0.42 + rng.normal(0.0, 0.02, size=30)
    bounds = {"a": (-5.0, 5.0), "b": (-5.0, 5.0)}

    def eval_fn(xm: np.ndarray, p: dict[str, float]) -> np.ndarray:
        return p["a"] * xm[:, 0] + p["b"]

    ledger = U5ResourceLedger()
    fit = u5_robust_fit(eval_fn, x, y, 0.024, ("a", "b"), bounds, ledger=ledger, is_refit=True)
    assert not fit.budget_exhausted
    assert ledger.solve_count == 1
    assert ledger.refit_count == 1
    assert ledger.optimizer_nfev_total > 0
    assert ledger.auxiliary_eval_count == 2
    ledger.assert_invariants(DEFAULT_U5_BUDGET, per_event=True)

    # Decode-based execution invariant: params_decoded == Decode(Encode(params_raw))
    redec = quantize_and_decode_params(fit.params_raw, bounds, step=PARAM_GRID_STEP)
    assert fit.params_decoded == redec
    # Exact NLL computed AT decoded parameters
    expected_nll = huber_bin_nll_bits(y, eval_fn(x, fit.params_decoded), 0.024)
    assert fit.nll_bits_decoded == pytest.approx(expected_nll, abs=1e-9)

    # Budget exhaustion stops cleanly without extra solves
    tight_budget = U5BudgetConfig(max_solves_per_event=1, max_refits_per_event=1)
    fit2 = u5_robust_fit(eval_fn, x, y, 0.024, ("a", "b"), bounds, ledger=ledger, budget=tight_budget)
    assert fit2.budget_exhausted
    assert ledger.solve_count == 1
    assert ledger.auxiliary_eval_count == 2


def test_objective_hard_cap_stops_an_optimizer_overrun(monkeypatch: pytest.MonkeyPatch) -> None:
    from hegel_machine.u5 import u5_coding_and_eb

    nfev = 0

    def eval_fn(x: np.ndarray, params: dict[str, float]) -> np.ndarray:
        nonlocal nfev
        nfev += 1
        return x[:, 0] * params["a"]

    def overrun(objective, start, **kwargs):
        for _ in range(252):
            objective(start)
        pytest.fail("The optimizer exceeded the objective cap")

    monkeypatch.setattr(u5_coding_and_eb, "minimize", overrun)
    x = np.arange(4.0).reshape(-1, 1)
    ledger = U5ResourceLedger()
    fit = u5_robust_fit(eval_fn, x, x[:, 0], 1.0, ("a",), {"a": (-5.0, 5.0)}, ledger=ledger)
    assert fit.budget_exhausted and not fit.success
    assert nfev == fit.nfev == ledger.optimizer_nfev_total == DEFAULT_U5_BUDGET.max_nfev_per_solve
    assert ledger.solve_count == 1
    assert ledger.auxiliary_eval_count == 0


def test_eb_rejects_failed_modes_and_retains_exact_prior_hessian() -> None:
    x = np.arange(4.0).reshape(-1, 1)
    bounds = {"a": (-5.0, 5.0), "b": (-5.0, 5.0)}
    names = ("a", "b")
    prior_root = np.array([[1.25, 0.5], [0.0, 2.25]])
    mode = dict.fromkeys(names, 0.0)

    def affine(z: np.ndarray, params: dict[str, float]) -> np.ndarray:
        return z[:, 0] * params["a"] + params["b"]

    ledger = U5ResourceLedger()
    eb = select_empirical_bayes_rho(
        affine, x, x[:, 0], 1.0, names, bounds, [0.0, 0.0], prior_root,
        {"source"}, {"target"}, ledger, budget=U5BudgetConfig(max_nfev_per_solve=1),
    )
    assert eb.selected_rho == 0.0 and not eb.laplace_valid and not eb.fit_success
    assert all(value is None for value in eb.log_evidences.values())
    assert all(item["reason"] == "budget_exhausted" for item in eb.diagnostics.values())
    assert ledger.optimizer_nfev_total == ledger.solve_count == len(RHO_GRID)

    rho = 0.75
    root, diagnostics = estimate_posterior_prec_sqrt(
        affine, x, np.full(4, 1e100), 1.0, names, bounds, mode,
        prior_mean=[0.0, 0.0], prior_prec_sqrt=prior_root, rho=rho,
    )
    assert diagnostics["valid"]
    assert root is not None
    np.testing.assert_allclose(root.T @ root, (1.0 / 25.0) * np.eye(2) + rho * (prior_root.T @ prior_root))


def test_conditional_robust_source_precision_contaminated_tails_and_eval_ledger() -> None:
    from hegel_machine.u5.u5_adaptive_flat import estimate_conditional_robust_source_prec_sqrt

    x = np.zeros((4, 1))
    y = np.array([-10.0, -10.0, 10.0, 10.0])
    bounds = {"theta": (-5.0, 5.0)}
    eval_count = 0

    def constant(z: np.ndarray, params: dict[str, float]) -> np.ndarray:
        nonlocal eval_count
        eval_count += 1
        return np.full(len(z), params["theta"])

    ledger = U5ResourceLedger()
    root, diag = estimate_conditional_robust_source_prec_sqrt(
        constant, x, y, {"theta": 0.0}, ("theta",), bounds, 0.024, ledger=ledger,
    )
    assert diag["valid"] and root is not None
    np.testing.assert_allclose(root.T @ root, [[0.04]], rtol=0.0, atol=1e-5)
    assert eval_count == ledger.auxiliary_eval_count == 4
    assert ledger.optimizer_nfev_total == ledger.solve_count == ledger.candidate_eval_count == 0

    invalid, diag = estimate_conditional_robust_source_prec_sqrt(
        constant, x, y, {"theta": 5.0}, ("theta",), bounds, 0.024, ledger=ledger,
    )
    assert invalid is None and not diag["valid"] and diag["reason"] == "boundary_mode"
    assert eval_count == ledger.auxiliary_eval_count == 4

    combined = U5ResourceLedger(auxiliary_eval_count=2, cpu_ms=2.0, wall_ms_total=3.0)
    ledger.wall_ms_total = 5.0
    combined.merge_from(ledger)
    assert combined.auxiliary_eval_count == 6 and combined.wall_ms_total == 8.0
    assert combined.cpu_ms == 2.0


def test_engine_wall_time_is_once_per_step_or_multi_batch_event(monkeypatch: pytest.MonkeyPatch) -> None:
    from hegel_machine.u5 import u5_adaptive_flat, u5_tree_engine

    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    first, second, third = world.public_events[:3]
    multi_batch = replace(second, batches=(second.batches[0], third.batches[0]))
    for module, engine_type, arm in (
        (u5_adaptive_flat, u5_adaptive_flat.AdaptiveFlatEngine, ARM_FLAT_NOPRIOR),
        (u5_tree_engine, u5_tree_engine.U5TreeEngine, ARM_TREE_NOPRIOR),
    ):
        clock = iter((1.0, 21.0, 22.0, 53.0))
        monkeypatch.setattr(module, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
        engine = engine_type(arm=arm, budget=U5BudgetConfig(max_solves_per_event=5))
        single = engine.step(first.batches[0])["ledger"]
        multi = engine.process_event(multi_batch)
        assert len(multi["batches"]) == 2 and len(engine.event_ledgers) == 2
        assert single["wall_ms_total"] == 20_000.0 and multi["ledger"]["wall_ms_total"] == 31_000.0
        assert engine.ledger.wall_ms_total == 51_000.0
        assert engine.ledger.wall_ms_total >= engine.ledger.cpu_ms > 0.0
        assert engine.ledger.auxiliary_eval_count > 0

        digest = engine.state_digest()
        engine.ledger.cpu_ms += 99.0
        engine.ledger.wall_ms_total += 123.0
        assert engine.state_digest() == digest


def test_laplace_eb_rho_selection_boundary_fallback_and_provenance_guard() -> None:
    rng = np.random.default_rng(123)
    x = rng.uniform(0.2, 2.0, size=(12, 1))
    true_a, true_b = 2.0, -0.5
    y = true_a * x[:, 0] + true_b + rng.normal(0.0, 0.024, size=12)
    bounds = {"a": (-5.0, 5.0), "b": (-5.0, 5.0)}

    def eval_fn(xm: np.ndarray, p: dict[str, float]) -> np.ndarray:
        return p["a"] * xm[:, 0] + p["b"]

    # 1. Good grounded source prior -> selects rho > 0 with valid interior Laplace mode
    ledger_good = U5ResourceLedger()
    res_good = select_empirical_bayes_rho(
        eval_fn,
        x,
        y,
        0.024,
        ("a", "b"),
        bounds,
        prior_mean=[2.02, -0.49],
        prior_prec_sqrt=np.diag([6.0, 6.0]),
        source_provenance_ids={"ev_src_1", "ev_src_2"},
        target_evidence_ids={"ev_tgt_1", "ev_tgt_2"},
        ledger=ledger_good,
    )
    assert res_good.laplace_valid is True
    assert res_good.fallback_reason is None
    assert res_good.selected_rho > 0.0
    assert ledger_good.solve_count == len(RHO_GRID)
    assert res_good.posterior_prec_sqrt is not None
    assert ledger_good.auxiliary_eval_count > 2 * ledger_good.solve_count  # Fit scoring plus curvature

    # 2. Transitive provenance overlap -> immediate fallback rho=0.0!
    ledger_ov = U5ResourceLedger()
    res_ov = select_empirical_bayes_rho(
        eval_fn,
        x,
        y,
        0.024,
        ("a", "b"),
        bounds,
        prior_mean=[2.02, -0.49],
        prior_prec_sqrt=np.diag([6.0, 6.0]),
        source_provenance_ids={"ev_src_1", "ev_shared_99"},
        target_evidence_ids={"ev_tgt_1", "ev_shared_99"},
        ledger=ledger_ov,
    )
    assert res_ov.selected_rho == 0.0
    assert res_ov.laplace_valid is False
    assert res_ov.fallback_reason == "transitive_provenance_overlap"

    # 3. Boundary mode (tight box forcing mode onto upper bound a=0.5) -> deterministic fallback rho=0.0!
    tight_bounds = {"a": (-0.5, 0.5), "b": (-5.0, 5.0)}
    ledger_bnd = U5ResourceLedger()
    res_bnd = select_empirical_bayes_rho(
        eval_fn,
        x,
        y,
        0.024,
        ("a", "b"),
        tight_bounds,
        prior_mean=[0.4, -0.5],
        prior_prec_sqrt=np.diag([4.0, 4.0]),
        source_provenance_ids={"ev_src_1"},
        target_evidence_ids={"ev_tgt_1"},
        ledger=ledger_bnd,
    )
    assert res_bnd.selected_rho == 0.0
    assert res_bnd.laplace_valid is False
    assert res_bnd.fallback_reason is not None and "boundary_mode" in res_bnd.fallback_reason


def test_regional_coherence_check_coherent_vs_sparse_outliers() -> None:
    tol = PUBLIC_TOLERANCE_BASE
    rng = np.random.default_rng(7)
    x = np.column_stack([rng.uniform(0.1, 2.5, 24), np.linspace(-0.9, 0.9, 24)])

    # Case A: Spatially contiguous exception for x[:, 1] > 0.35 (7 points with ~5*tol error)
    res_coherent = np.full(24, 0.1 * tol)
    res_coherent[x[:, 1] > 0.35] = 5.0 * tol
    chk_a = regional_coherence_check(x, res_coherent, tol)
    assert chk_a.triggered is True
    assert chk_a.best_feature == 1
    assert chk_a.best_op == ">"
    assert chk_a.best_count >= 4
    assert chk_a.best_median_abs_resid > 2.5 * tol

    # Case B: Sparse singleton outliers (3 isolated spikes = 12.5% contamination) -> MUST NOT trigger!
    res_sparse = np.full(24, 0.1 * tol)
    res_sparse[[2, 11, 20]] = 8.0 * tol
    chk_b = regional_coherence_check(x, res_sparse, tol)
    assert chk_b.triggered is False


# =====================================================================
# 3. u5_prior_quarantine.py — 5-State Machine & Scoped Receipt Invariants
# =====================================================================


def test_prior_quarantine_zero_premature_authority_and_scope_version_isolation() -> None:
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    reg = PriorHeritageRegistry(world.prior_package)

    # 1. Registration grants ZERO incumbent / donor / closure authority
    assert reg.active_verified_instances() == []
    global_scope = compute_scope_guard_digest(None)
    sentinel_key = PriorInstanceKey("tpl_sat_rational_core", 1, global_scope, "__quarantine_unassigned__")
    assert not reg.has_incumbent_authority(sentinel_key)
    assert not reg.has_donor_authority(sentinel_key)
    assert not reg.has_closure_authority(sentinel_key)

    # 2. Ground & promote on LOW-FIELD scope of domain d_01
    low_scope = compute_scope_guard_digest([{"feature_idx": 0, "op": "<=", "threshold": 1.5}])
    high_scope = compute_scope_guard_digest([{"feature_idx": 0, "op": ">", "threshold": 1.5}])
    low_key = PriorInstanceKey("tpl_sat_rational_core", 1, low_scope, "d_01")
    high_key = PriorInstanceKey("tpl_sat_rational_core", 1, high_scope, "d_01")

    reg.ground_trial(
        template_id="tpl_sat_rational_core",
        version=1,
        scope_guard_digest=low_scope,
        domain_id="d_01",
        frozen_params_decoded={"p0": 2.0, "p1": 1.0, "p2": 0.4, "p3": 0.0},
        source_provenance_ids={"ev_e01_1", "ev_e01_2"},
        posterior_mean=(2.0, 1.0, 0.4, 0.0),
        posterior_prec_sqrt=np.eye(4),
        rho_c=0.25,
    )
    # Still ZERO authority while trial_grounded!
    assert not reg.has_incumbent_authority(low_key)
    assert not reg.has_donor_authority(low_key)

    good_receipt = AssessmentReceipt.for_assessment(
        low_key,
        evidence_ids={"ev_e01_assess"},
        frozen_params_decoded={"p0": 2.0, "p1": 1.0, "p2": 0.4, "p3": 0.0},
        assessed_n=6,
        assessment_rmse=0.03,
        tolerance=PUBLIC_TOLERANCE_BASE,
        n_target=8,
        k_free=4,
    )
    reg.promote_to_verified(low_key, good_receipt)
    assert reg.has_incumbent_authority(low_key)
    assert reg.has_donor_authority(low_key)
    assert reg.has_closure_authority(low_key)

    # 3. Decoupled (a_C, rho_C, s_C): setting rho_C=0.0 does NOT disable structural activation a_C!
    reg.set_shrinkage(low_key, 0.0)
    assert reg.get_instance(low_key).rho_c == 0.0
    assert reg.get_instance(low_key).a_c == 1
    assert reg.has_incumbent_authority(low_key)

    # 4. High-field failure retires ONLY high_key; low_key remains verified_active!
    reg.ground_trial(
        template_id="tpl_sat_rational_core",
        version=1,
        scope_guard_digest=high_scope,
        domain_id="d_01",
        frozen_params_decoded={"p0": 2.0, "p1": 1.0, "p2": 0.4, "p3": 0.0},
        source_provenance_ids={"ev_e04_1"},
    )
    reg.retire_instance(high_key, "high_field_hinge_falsified", "sha_retire_high")
    assert reg.is_retired(high_key)
    assert not reg.has_incumbent_authority(high_key)
    assert reg.has_incumbent_authority(low_key)  # Low-field instance completely preserved!

    # 5. New version v2 does NOT inherit v1's receipt!
    tpl_v1 = reg.get_template("tpl_sat_rational_core", 1)
    assert tpl_v1 is not None
    tpl_v2 = PriorTemplateIR(
        template_id=tpl_v1.template_id,
        version=2,
        input_roles=tpl_v1.input_roles,
        body_ast=tpl_v1.body_ast,
        expression=tpl_v1.expression,
        parameter_names=tpl_v1.parameter_names,
        parameter_bounds=tpl_v1.parameter_bounds,
    )
    reg.register_template(tpl_v2)
    v2_key = PriorInstanceKey("tpl_sat_rational_core", 2, low_scope, "d_01")
    reg.ground_trial(
        template_id="tpl_sat_rational_core",
        version=2,
        scope_guard_digest=low_scope,
        domain_id="d_01",
        frozen_params_decoded={"p0": 2.0, "p1": 1.0, "p2": 0.4, "p3": 0.0},
        source_provenance_ids={"ev_e01_1"},
    )
    with pytest.raises(ValueError, match="AssessmentReceipt mismatch"):
        reg.promote_to_verified(v2_key, good_receipt)
    assert not reg.has_incumbent_authority(v2_key)

    # 6. Transitive provenance guard in get_transfer_prior
    mu, r_mat, _, block = reg.get_transfer_prior(low_key, target_evidence_ids={"ev_e01_1", "ev_new"})
    assert mu is None and r_mat is None and block == "transitive_provenance_overlap"
    mu_ok, r_ok, _, block_ok = reg.get_transfer_prior(low_key, target_evidence_ids={"ev_disjoint_9"})
    assert mu_ok is not None and r_ok is not None and block_ok is None

    # 7. Relation revocation & post-hoc audit counts
    false_ids = world.private_metadata["false_relation_ids"]
    assert len(false_ids) == 1
    reg.revoke_relation(false_ids[0], "empirical_falsification", "sha_rev_rel")
    audit = reg.audit_against_ground_truth(
        valid_template_scopes=[("tpl_sat_rational_core", low_scope)],
        false_relation_ids=false_ids,
    )
    assert audit["valid_prior_destruction_count"] == 0
    assert audit["false_relation_revocation_count"] == 1
    assert reg.valid_prior_destruction_count == 0
    assert reg.false_relation_revocation_count == 1


def test_quarantine_receipt_binds_exact_decoded_parameters_and_closure_support() -> None:
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    registry = PriorHeritageRegistry(world.prior_package)
    key = PriorInstanceKey("tpl_sat_rational_core", 1, compute_scope_guard_digest(None), "d_01")
    original = {"p": 1.0}
    receipt = AssessmentReceipt.for_assessment(
        key,
        evidence_ids={"ev_1_2"},
        frozen_params_decoded=original,
        assessed_n=2,
        assessment_rmse=0.03,
        tolerance=PUBLIC_TOLERANCE_BASE,
        n_target=4,
        k_free=3,
    )
    for p in (9.0, math.nextafter(1.0, 2.0), original["p"]):
        registry.ground_trial(
            template_id=key.template_id,
            version=key.version,
            scope_guard_digest=key.scope_guard_digest,
            domain_id=key.domain_id,
            frozen_params_decoded={"p": p},
            source_provenance_ids={"ev_1_0", "ev_1_1"},
        )
        if p != original["p"]:
            with pytest.raises(ValueError, match="frozen parameter digest mismatch"):
                registry.promote_to_verified(key, receipt)
            assert not registry.has_incumbent_authority(key)

    registry.promote_to_verified(key, receipt)
    assert registry.has_incumbent_authority(key)
    assert not registry.has_closure_authority(key)
    with pytest.raises(ValueError, match="frozen parameter digest mismatch"):
        registry.promote_to_verified(key, replace(receipt, n_target=5))
    supported = AssessmentReceipt.for_assessment(
        key,
        evidence_ids={"ev_1_2", "ev_2_0"},
        frozen_params_decoded=original,
        assessed_n=2,
        assessment_rmse=0.03,
        tolerance=PUBLIC_TOLERANCE_BASE,
        n_target=5,
        k_free=3,
    )
    registry.promote_to_verified(key, supported)
    assert registry.has_closure_authority(key)


# =====================================================================
# 4. u5_benchmark_worlds.py — 12-Event Stream, P2/P4 Pairing, Oracle & Seeds
# =====================================================================


def test_benchmark_worlds_12_events_balanced_orderings_and_p2_p4_pairing() -> None:
    orderings = set()
    u_cs = set()
    for idx in range(4):
        w_p2 = build_u5_lineage_world(suite="dev", lineage_idx=idx, regime="P2_OutdatedPartialPrior")
        w_p4 = build_u5_lineage_world(suite="dev", lineage_idx=idx, regime="P4_PairedContamination")
        assert_public_stream_clean(w_p2)
        assert_public_stream_clean(w_p4)

        assert len(w_p2.public_events) == 12
        assert len(w_p4.public_events) == 12
        orderings.add(w_p2.ordering_code)
        u_cs.add(round(w_p2.physics.params["u_c"], 6))

        # Parameter ranges check
        for pname, (lo, hi) in U5_GENERATOR_RANGES.items():
            assert lo <= w_p2.physics.params[pname] <= hi

        # 1-to-1 pairing between P2 and P4: identical physics, orderings, covariates, probes!
        assert w_p2.seed == w_p4.seed
        assert w_p2.ordering_code == w_p4.ordering_code
        assert w_p2.physics.params == w_p4.physics.params
        assert w_p2.prior_package == w_p4.prior_package

        total_diff_rows = 0
        for ev2, ev4 in zip(w_p2.public_events, w_p4.public_events):
            assert ev2.event_idx == ev4.event_idx
            for b2, b4 in zip(ev2.batches, ev4.batches):
                assert b2.domain_id == b4.domain_id
                assert np.array_equal(b2.x_mat, b4.x_mat)
                if b2.x_mat.shape[0] < 18:
                    assert np.array_equal(b2.y_obs, b4.y_obs)
                else:
                    diffs = np.abs(b4.y_obs - b2.y_obs)
                    changed = diffs > 1e-12
                    total_diff_rows += int(np.sum(changed))
                    assert np.all(diffs[changed] >= 4.0 * PUBLIC_TOLERANCE_BASE - 1e-9)
                    assert np.all(diffs[changed] <= 9.0 * PUBLIC_TOLERANCE_BASE + 1e-9)
        assert total_diff_rows == w_p4.private_metadata["p4_total_outliers"]
        assert total_diff_rows > 0

        # Probe sizes == 32 & Event 12 returning rows == 12 per returning domain
        for ev_idx, probes in w_p2.sealed_event_probes.items():
            for pr in probes:
                assert pr.x_probe.shape[0] == PROBE_POINTS_PER_DOMAIN
                assert pr.y_clean.shape[0] == PROBE_POINTS_PER_DOMAIN
        ev12 = w_p2.public_events[-1]
        assert len(ev12.batches) == 2
        for ret_b in ev12.batches:
            assert ret_b.is_returning_batch is True
            assert ret_b.x_mat.shape[0] == EVENT12_RETURN_ROWS_PER_DOMAIN

    # All 4 balanced legal block permutations covered across lineages 0..3
    assert len(orderings) == 4
    assert len(u_cs) == 4


def test_public_probe_contains_only_detached_domain_and_coordinates() -> None:
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    sealed = world.sealed_event_probes[4][0]
    public = sealed.to_public_input()
    assert type(public) is U5PublicProbeInput
    assert {field.name for field in fields(public)} == {"domain_id", "x_probe"}
    for field in ("y_clean", "probe_name", "tolerance", "weight", "__dict__"):
        assert not hasattr(public, field)
    assert public.domain_id == sealed.domain_id and public.x_probe.dtype == np.float64
    np.testing.assert_array_equal(public.x_probe, sealed.x_probe)
    assert not np.shares_memory(public.x_probe, sealed.x_probe)
    original = sealed.x_probe.copy()
    public.x_probe[:] = np.nan
    np.testing.assert_array_equal(sealed.x_probe, original)


def test_active_query_oracle_hard_caps() -> None:
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    ledger = U5ResourceLedger()
    oracle = world.make_active_query_oracle(ledger, DEFAULT_U5_BUDGET)
    dom = world.public_events[0].primary_domain_id

    # > 4 rows in one call MUST raise ValueError
    with pytest.raises(ValueError, match="max_points_per_query_call"):
        oracle.query(dom, np.zeros((5, 3)))

    # 6 calls of 4 rows each = 24 rows succeeds
    for _ in range(6):
        y_q, ev_ids = oracle.query(dom, np.ones((4, 3)))
        assert y_q.shape == (4,)
        assert len(ev_ids) == 4
    assert ledger.active_query_calls == 6
    assert ledger.active_query_rows == 24
    ledger.assert_invariants(DEFAULT_U5_BUDGET)

    # 7th call MUST raise RuntimeError
    with pytest.raises(RuntimeError, match="budget exhausted"):
        oracle.query(dom, np.ones((1, 3)))


def test_programmatic_u5_seed_and_digest_disjointness_against_u4(monkeypatch: pytest.MonkeyPatch) -> None:
    report = verify_u5_seed_and_digest_disjointness()
    assert report["disjoint"] is True
    assert report["u4_seed_count_checked"] == 164
    assert report["u5_dev_count"] == 16
    assert report["u5_confirmation_count"] == 32
    assert report["unique_digest_count"] == 48
    # The first medium-scale U4 seed appears only after expanding its scale offset.
    monkeypatch.setitem(U5_SUITE_SEEDS["dev"], "base_seed", 20485100)
    with pytest.raises(AssertionError, match="collides with sealed U4 suite seed"):
        verify_u5_seed_and_digest_disjointness()


# =====================================================================
# 5. u5_gate_evaluator.py — Mode B, Paired-t, Clopper-Pearson, Holm, Verdicts
# =====================================================================


def _make_synthetic_records(
    *,
    n: int = 32,
    p1_delta_prior: float = 0.08,
    p1_delta_arch: float = 0.06,
    p2_delta_prior: float = 0.09,
    p2_delta_arch: float = 0.07,
    p2_e4_prior: float = 0.14,
    p2_e4_arch: float = 0.12,
    p2_b_violations: int = 0,
    p2_revoked_count: int = 32,
    p2_destroyed_count: int = 0,
    p3_delta_cum: float = 0.002,
    p3_solve_ratio: float = 1.08,
    p4_delta_prior: float = 0.07,
    p4_delta_arch: float = 0.05,
    noise_sd: float = 0.01,
) -> list[U5LineageScoreRecord]:
    rng = np.random.default_rng(20654321)
    recs: list[U5LineageScoreRecord] = []
    for i in range(n):
        base = 0.70 + float(rng.normal(0.0, 0.02))
        eps_tp = float(rng.normal(0.0, noise_sd))
        eps_fp = float(rng.normal(0.0, noise_sd))
        eps_e4 = float(rng.normal(0.0, noise_sd))

        # P1
        tp_p1 = base + p1_delta_prior + eps_tp
        tn_p1 = base
        fp_p1 = tp_p1 - p1_delta_arch + eps_fp
        fn_p1 = base - 0.01
        recs.extend(
            [
                U5LineageScoreRecord(i, "P1_ValidAbstractPrior", ARM_TREE_PRIOR, tp_p1, tp_p1 + 0.02),
                U5LineageScoreRecord(i, "P1_ValidAbstractPrior", ARM_TREE_NOPRIOR, tn_p1, tn_p1),
                U5LineageScoreRecord(i, "P1_ValidAbstractPrior", ARM_FLAT_PRIOR, fp_p1, fp_p1),
                U5LineageScoreRecord(i, "P1_ValidAbstractPrior", ARM_FLAT_NOPRIOR, fn_p1, fn_p1),
            ]
        )

        # P2
        tp_p2 = base + p2_delta_prior + eps_tp
        tn_p2 = base
        fp_p2 = tp_p2 - p2_delta_arch + eps_fp
        fn_p2 = base - 0.01
        e4_tn = 0.55
        e4_tp = e4_tn + p2_e4_prior + eps_e4
        e4_fp = e4_tp - p2_e4_arch
        recs.extend(
            [
                U5LineageScoreRecord(
                    i,
                    "P2_OutdatedPartialPrior",
                    ARM_TREE_PRIOR,
                    tp_p2,
                    event4_sibling_utility=e4_tp,
                    sibling_b_noninterference_violations=1 if i < p2_b_violations else 0,
                    false_relation_revoked=1 if i < p2_revoked_count else 0,
                    false_relation_total=1,
                    valid_prior_destroyed=1 if i < p2_destroyed_count else 0,
                    valid_prior_total=1,
                ),
                U5LineageScoreRecord(i, "P2_OutdatedPartialPrior", ARM_TREE_NOPRIOR, tn_p2, event4_sibling_utility=e4_tn),
                U5LineageScoreRecord(i, "P2_OutdatedPartialPrior", ARM_FLAT_PRIOR, fp_p2, event4_sibling_utility=e4_fp),
                U5LineageScoreRecord(i, "P2_OutdatedPartialPrior", ARM_FLAT_NOPRIOR, fn_p2, event4_sibling_utility=e4_tn),
            ]
        )

        # P3
        tn_solves = 100
        tp_solves = int(round(tn_solves * p3_solve_ratio))
        recs.extend(
            [
                U5LineageScoreRecord(
                    i,
                    "P3_AdversarialGarbagePrior",
                    ARM_TREE_PRIOR,
                    base + p3_delta_cum + eps_tp,
                    solve_count=tp_solves,
                    candidate_eval_count=tp_solves * 2,
                ),
                U5LineageScoreRecord(
                    i,
                    "P3_AdversarialGarbagePrior",
                    ARM_TREE_NOPRIOR,
                    base,
                    solve_count=tn_solves,
                    candidate_eval_count=tn_solves * 2,
                ),
                U5LineageScoreRecord(i, "P3_AdversarialGarbagePrior", ARM_FLAT_PRIOR, base + 0.001),
                U5LineageScoreRecord(i, "P3_AdversarialGarbagePrior", ARM_FLAT_NOPRIOR, base),
            ]
        )

        # P4
        tp_p4 = base + p4_delta_prior + eps_tp
        fp_p4 = tp_p4 - p4_delta_arch + eps_fp
        recs.extend(
            [
                U5LineageScoreRecord(
                    i,
                    "P4_PairedContamination",
                    ARM_TREE_PRIOR,
                    tp_p4,
                    scope_errors=0,
                    false_branch_count=0,
                    event5_exception_recovered=True,
                    incorrect_closure_count=0,
                ),
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_TREE_NOPRIOR, base),
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_FLAT_PRIOR, fp_p4),
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_FLAT_NOPRIOR, base - 0.01),
            ]
        )
    return recs


def test_gate_evaluator_primitives_and_pass_fail_inconclusive_fixtures() -> None:
    # Exact Clopper-Pearson check for n=32, k=32 -> 0.05^(1/32) = 0.9106318 > 0.90
    cp32 = clopper_pearson_one_sided_lcb(32, 32, alpha=0.05)
    assert cp32 == pytest.approx(0.05 ** (1.0 / 32.0), abs=1e-12)
    assert cp32 > 0.90

    # Holm-Bonferroni check
    hb = holm_bonferroni({"h1": 0.005, "h2": 0.02, "h3": 0.04}, alpha=0.05)
    assert hb["h1"]["adjusted_p"] == pytest.approx(0.015) and hb["h1"]["reject"] is True
    assert hb["h2"]["adjusted_p"] == pytest.approx(0.04) and hb["h2"]["reject"] is True
    assert hb["h3"]["adjusted_p"] == pytest.approx(0.04) and hb["h3"]["reject"] is True

    # 1. Clean PASS fixture (Mode B)
    recs_pass = _make_synthetic_records()
    rep_pass = evaluate_u5_gates(recs_pass, g0_passed=True, eval_mode=PRIMARY_EVAL_MODE, bootstrap_resamples=2000)
    assert rep_pass["verdict"] == "PASS"
    assert rep_pass["all_gates_passed"] is True
    for g in ("G0", "G1", "G2", "G3", "G4"):
        assert rep_pass["gates"][g]["passed"] is True
    assert rep_pass["gates"]["G2"]["false_wormhole_clopper_pearson_95_lcb"] > 0.90

    # 2. Mode A CANNOT certify PASS
    rep_mode_a = evaluate_u5_gates(recs_pass, g0_passed=True, eval_mode="mode_a_common_replay", bootstrap_resamples=500)
    assert rep_mode_a["verdict"] == "DIAGNOSTIC_ONLY"
    assert rep_mode_a["all_gates_passed"] is False

    # 3. Hard FAIL fixtures: G2 noninterference, G3 1.15x resource, G1 effect floor
    rep_b_fail = evaluate_u5_gates(
        _make_synthetic_records(p2_b_violations=1), g0_passed=True, bootstrap_resamples=500
    )
    assert rep_b_fail["verdict"] == "FAIL"
    assert rep_b_fail["gates"]["G2"]["passed"] is False

    rep_res_fail = evaluate_u5_gates(
        _make_synthetic_records(p3_solve_ratio=1.18), g0_passed=True, bootstrap_resamples=500
    )
    assert rep_res_fail["verdict"] == "FAIL"
    assert rep_res_fail["gates"]["G3"]["passed"] is False

    rep_g1_fail = evaluate_u5_gates(
        _make_synthetic_records(p1_delta_arch=0.01), g0_passed=True, bootstrap_resamples=500
    )
    assert rep_g1_fail["verdict"] == "FAIL"
    assert rep_g1_fail["gates"]["G1"]["passed"] is False

    # 4. Explicit INCONCLUSIVE / NO_ESCALATION fixture: point estimates pass all floors, zero hard failures,
    #    but large variance makes G4 LCB straddle zero!
    recs_inc = _make_synthetic_records(p4_delta_arch=0.025, noise_sd=0.09)
    # Ensure P1/P2/P3 pass cleanly while P4 arch LCB crosses 0 with positive mean
    recs_inc_clean = [r for r in recs_pass if r.regime != "P4_PairedContamination"]
    rng_u = np.random.default_rng(999)
    # Construct paired P4 differences with mean +0.02 but wide SD so LCB < 0
    wide_diffs = rng_u.normal(0.02, 0.12, size=32)
    wide_diffs = wide_diffs - np.mean(wide_diffs) + 0.02
    assert compute_paired_t_and_bootstrap(wide_diffs, bootstrap_resamples=200).lcb_95 < 0.0
    for i in range(32):
        recs_inc_clean.extend(
            [
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_TREE_PRIOR, 0.78),
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_TREE_NOPRIOR, 0.70),
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_FLAT_PRIOR, 0.78 - float(wide_diffs[i])),
                U5LineageScoreRecord(i, "P4_PairedContamination", ARM_FLAT_NOPRIOR, 0.69),
            ]
        )
    rep_inc = evaluate_u5_gates(recs_inc_clean, g0_passed=True, bootstrap_resamples=500)
    assert rep_inc["gates"]["G4"]["passed"] is False
    assert rep_inc["verdict"] == "INCONCLUSIVE / NO_ESCALATION"
    assert compute_bounded_utility(0.0, PUBLIC_TOLERANCE_BASE) == 1.0
    assert compute_bounded_utility(12.0 * PUBLIC_TOLERANCE_BASE, PUBLIC_TOLERANCE_BASE) == 0.0


def test_gate_evaluator_rejects_incomplete_fixed_cohorts() -> None:
    records = _make_synthetic_records()
    for incomplete, reason in (
        ([r for r in records if r.lineage_idx < 31], "missing lineages [31]"),
        ([r for r in records if r.arm != ARM_FLAT_NOPRIOR], ARM_FLAT_NOPRIOR),
        ([replace(r, lineage_idx=32) if r.lineage_idx == 31 else r for r in records], "unexpected lineages [32]"),
        (
            [
                replace(r, event4_sibling_utility=None)
                if (r.regime, r.arm, r.lineage_idx) == ("P2_OutdatedPartialPrior", ARM_FLAT_PRIOR, 0)
                else r
                for r in records
            ],
            "missing or nonfinite event4_sibling_utility",
        ),
    ):
        report = evaluate_u5_gates(incomplete, g0_passed=True, bootstrap_resamples=100)
        assert report["verdict"] == "FAIL"
        assert report["gates"]["G1"]["status"] == "INVALID_COHORT"
        assert any(reason in error for error in report["hard_failure_reasons"])

    assert evaluate_u5_gates(_make_synthetic_records(n=16), suite="dev", g0_passed=True)["verdict"] == "PASS"


def test_gate_evaluator_cohort_override_is_test_only() -> None:
    clean_eight = _make_synthetic_records(n=8, noise_sd=0.0)
    for suite, expected_n in (("confirmation", 8), ("unit_test", None)):
        report = evaluate_u5_gates(clean_eight, suite=suite, expected_n=expected_n, g0_passed=True)
        assert report["verdict"] == "TEST_ONLY"
        assert report["is_primary_decision"] is report["all_gates_passed"] is False
        assert report["diagnostic_all_gates_passed"] is True
        assert all(report["gates"][gate]["passed"] for gate in ("G0", "G1", "G2", "G3", "G4"))
    full = evaluate_u5_gates(_make_synthetic_records(), suite="confirmation", g0_passed=True)
    assert full["verdict"] == "PASS" and full["is_primary_decision"] is True


@pytest.mark.parametrize(
    ("count_field", "total_field", "rate_field", "check_name"),
    [
        ("false_relation_revoked", "false_relation_total", "false_wormhole_revocation_rate", "false_wormhole_revocation"),
        ("valid_prior_destroyed", "valid_prior_total", "valid_prior_destruction_rate", "valid_prior_destruction"),
    ],
)
def test_gate_evaluator_rejects_invalid_g2_denominators(
    count_field: str, total_field: str, rate_field: str, check_name: str
) -> None:
    records = [
        replace(r, **{count_field: 0, total_field: 0})
        if (r.regime, r.arm) == ("P2_OutdatedPartialPrior", ARM_TREE_PRIOR)
        else r
        for r in _make_synthetic_records()
    ]
    report = evaluate_u5_gates(records, g0_passed=True, bootstrap_resamples=100)
    assert report["verdict"] == "FAIL"
    assert not report["gates"]["G2"]["passed"]
    assert report["gates"]["G2"][rate_field] is None
    assert f"G2_INVALID_DENOMINATOR_{check_name}" in report["hard_failure_reasons"]

    # These impossible per-lineage counts cancel in the aggregate.
    records = [
        replace(r, **{count_field: getattr(r, count_field) + (1 if r.lineage_idx == 0 else -1)})
        if (r.regime, r.arm) == ("P2_OutdatedPartialPrior", ARM_TREE_PRIOR) and r.lineage_idx < 2
        else r
        for r in _make_synthetic_records()
    ]
    report = evaluate_u5_gates(records, g0_passed=True, bootstrap_resamples=100)
    assert report["verdict"] == "FAIL"
    assert f"G2_INVALID_DENOMINATOR_{check_name}" in report["hard_failure_reasons"]


def test_g3_exact_115_percent_boundary_for_solves_and_evals() -> None:
    for prior_total in (115, 116):
        records = []
        for record in _make_synthetic_records(n=8, noise_sd=0.0):
            if record.regime == "P3_AdversarialGarbagePrior":
                resource = 0
                if record.lineage_idx == 0:
                    resource = prior_total if record.arm == ARM_TREE_PRIOR else 100
                record = replace(
                    record, solve_count=resource, candidate_eval_count=resource,
                    auxiliary_eval_count=resource * 2, cpu_ms=resource * 0.25, wall_ms_total=resource * 0.5,
                )
            records.append(record)
        report = evaluate_u5_gates(records, g0_passed=True, expected_n=8, bootstrap_resamples=100)
        gate = report["gates"]["G3"]
        legal = prior_total == 115
        assert gate["solves_within_115x"] is legal
        assert gate["evals_within_115x"] is legal
        assert gate["passed"] is legal
        assert gate["preregistered_proxy_budget_ratio"] == 1.15
        assert gate["compute_telemetry"][ARM_TREE_PRIOR] == {
            "auxiliary_eval_count": prior_total * 2, "cpu_ms": prior_total * 0.25, "wall_ms_total": prior_total * 0.5,
        }


def test_malformed_bitstream_rejection_and_eval_ast_safety() -> None:
    # 1. Raw bitstream with unused 3-bit rho codeword (7 >= 6) must raise ValueError on decode
    w = BitWriter()
    encode_gamma(2, w)  # n_vars=2
    encode_gamma(3, w)  # max_ast_depth=2 (nonneg_gamma(2)=gamma(3))
    encode_gamma(1, w)  # n_shared=0
    encode_gamma(2, w)  # n_bindings=1
    encode_gamma(1, w)  # domain_index=0
    encode_gamma(1, w)  # n_guards=0
    w.write_bit(1)      # kind=direct
    w.write_bit(1)      # source=fresh
    w.write_bits(1, 2)  # role_perm=(0,1)
    encode_gamma(1, w)  # n_params=0
    encode_ast(("const", 0), 2, 2, 0, w)
    w.write_bits(7, 3)  # INVALID unused rho codeword!
    with pytest.raises(ValueError, match="Malformed rho codeword"):
        decode_model_state(w.to_bytes(), None)

    # 2. Non-zero trailing byte-alignment padding bit must raise ValueError
    valid_ir = {
        "n_vars": 3,
        "max_ast_depth": 1,
        "shared_defs": [],
        "domain_bindings": [
            {
                "domain_index": 0,
                "guards": [],
                "kind": "direct",
                "source": "fresh",
                "n_params": 0,
                "body_ast": ("const", 1),
                "rho_index": 0,
                "params": [],
            }
        ],
    }
    w_ok = BitWriter()
    encode_model_state_bits(valid_ir, None, w_ok)
    assert (w_ok.bit_length % 8) != 0
    raw = bytearray(w_ok.to_bytes())
    raw[-1] |= 0x01  # flip LSB padding bit to 1
    with pytest.raises(ValueError, match="non-zero byte-alignment padding"):
        decode_model_state(bytes(raw), None)

    # 3. Out-of-range AST production index must raise ValueError
    w_ast = BitWriter()
    w_ast.write_bits(3, 2)  # depth=0, n_vars=1, n_params=0 -> table has 3 entries (0,1,2); 3 is invalid!
    with pytest.raises(ValueError, match="Malformed AST production"):
        decode_ast(0, 1, 0, BitReader(w_ast.to_bytes(), bit_length=2))

    # 4. eval_ast handles division by zero, huge exp, and all primitives cleanly
    x_test = np.array([[0.0, -2.0], [1.5, 3.0], [500.0, -500.0]])
    expr = (
        "add",
        ("pdiv", ("pos_part", ("var", 0)), ("const", 0)),
        ("add", ("exp", ("var", 0)), ("tanh", ("neg", ("square", ("var", 1))))),
    )
    vals = eval_ast(expr, x_test, [])
    assert vals.shape == (3,)
    assert np.all(np.isfinite(vals))


def test_laplace_ill_conditioned_hessian_fallback() -> None:
    # Extreme curvature disparity between p0 (scaled by 1e4) and p1 (unused -> baseline curvature 1/25)
    # produces Hessian condition number >> LAPLACE_MAX_COND=1e8 -> deterministic fallback rho=0.0!
    rng = np.random.default_rng(77)
    x = rng.uniform(0.5, 1.5, size=(20, 1))
    y = 1e4 * 0.001 * x[:, 0] + rng.normal(0.0, 0.001, size=20)
    bounds = {"a": (-2.0, 2.0), "b": (-2.0, 2.0)}

    def eval_fn(xm: np.ndarray, p: dict[str, float]) -> np.ndarray:
        return (1e4 * p["a"]) * xm[:, 0] + 0.0 * p["b"]

    ledger = U5ResourceLedger()
    res = select_empirical_bayes_rho(
        eval_fn,
        x,
        y,
        0.001,
        ("a", "b"),
        bounds,
        prior_mean=[0.001, 0.0],
        prior_prec_sqrt=np.diag([1.0, 1.0]),
        source_provenance_ids={"src_1"},
        target_evidence_ids={"tgt_1"},
        ledger=ledger,
    )
    assert res.selected_rho == 0.0
    assert res.laplace_valid is False
    assert res.fallback_reason is not None and "ill_conditioned_hessian" in res.fallback_reason


def test_domain_and_variable_renaming_equivariance_and_all_regimes() -> None:
    # All 4 stress regimes build cleanly & pass zero-leakage check
    for reg in U5_STRESS_REGIMES:
        w = build_u5_lineage_world(suite="dev", lineage_idx=1, regime=reg)
        assert_public_stream_clean(w)
        assert len(w.public_events) == 12

    # Domain renaming & variable permutation preserve exact latent physics evaluation
    perm_doms_a = ("d_01", "d_02", "d_03", "d_04", "d_05", "d_06", "d_07", "d_08")
    perm_doms_b = ("d_08", "d_07", "d_06", "d_05", "d_04", "d_03", "d_02", "d_01")
    w_a = build_u5_lineage_world(
        suite="dev",
        lineage_idx=2,
        regime="P1_ValidAbstractPrior",
        custom_domain_perm=perm_doms_a,
        custom_var_perm=(0, 1, 2),
    )
    w_b = build_u5_lineage_world(
        suite="dev",
        lineage_idx=2,
        regime="P1_ValidAbstractPrior",
        custom_domain_perm=perm_doms_b,
        custom_var_perm=(1, 0, 2),
    )
    # Event 1 is A1 (d_01 in w_a, d_08 in w_b) with columns 0 and 1 swapped!
    b_a = w_a.public_events[0].batches[0]
    b_b = w_b.public_events[0].batches[0]
    assert b_a.domain_id == "d_01" and b_b.domain_id == "d_08"
    assert np.allclose(b_a.x_mat[:, 0], b_b.x_mat[:, 1])
    assert np.allclose(b_a.x_mat[:, 1], b_b.x_mat[:, 0])
    # Exact clean physics predictions agree identically under simultaneous domain & column renaming!
    y_a = w_a.physics.evaluate_public_domain_clean("d_01", b_a.x_mat)
    y_b = w_b.physics.evaluate_public_domain_clean("d_08", b_b.x_mat)
    assert np.allclose(y_a, y_b, atol=1e-12)


def test_g3_zero_reference_resource_edge_case() -> None:
    recs = _make_synthetic_records()
    # Replace P3 solves with 0 for both arms -> 0 <= 1.15 * 0 must PASS without division-by-zero
    recs_zero = []
    for r in recs:
        if r.regime == "P3_AdversarialGarbagePrior":
            recs_zero.append(
                U5LineageScoreRecord(
                    r.lineage_idx,
                    r.regime,
                    r.arm,
                    r.overall_utility,
                    solve_count=0,
                    candidate_eval_count=0,
                )
            )
        else:
            recs_zero.append(r)
    rep = evaluate_u5_gates(recs_zero, g0_passed=True, bootstrap_resamples=200)
    assert rep["gates"]["G3"]["passed"] is True
    assert rep["gates"]["G3"]["solves_within_115x"] is True
    assert rep["gates"]["G3"]["evals_within_115x"] is True


def test_package_id_never_fingerprints_seed_across_all_48_frozen_lineages() -> None:
    """P0-3 regression: package_id is purely a regime schema digest, zero seed fingerprinting."""
    ids_by_regime: dict[str, set[str]] = {reg: set() for reg in U5_STRESS_REGIMES}
    for suite, n_lineages in (("dev", 16), ("confirmation", 32)):
        for idx in range(n_lineages):
            for reg in U5_STRESS_REGIMES:
                w = build_u5_lineage_world(suite=suite, lineage_idx=idx, regime=reg)
                assert_public_stream_clean(w)
                ids_by_regime[reg].add(w.prior_package.package_id)
    for reg, id_set in ids_by_regime.items():
        assert len(id_set) == 1, f"Regime {reg} leaked seed into package_id: {len(id_set)} distinct IDs"
    assert ids_by_regime["P2_OutdatedPartialPrior"] == ids_by_regime["P4_PairedContamination"]
    all_ids = set().union(*ids_by_regime.values())
    assert len(all_ids) == 3


