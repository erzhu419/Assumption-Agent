#!/usr/bin/env python3
"""Generate Auditable Gate G0 Protocol-Integrity Receipts for Hegel Machine U5 (`scripts/run_u5_g0_receipts.py`).

Runs the complete Phase-1 G0 protocol-integrity verification suite (WITHOUT running
`u5dev` or `u5conf` performance sweeps!) and writes an auditable JSON receipt to:
  `workflow/03_diagnosis/batch_003_r3_u5_phase1_implementation_and_g0/g0_receipts.json`
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition.checkpoint_storage import write_json_checkpoint  # noqa: E402
from hegel_machine.cognition.m11_contracts import WorldObservation  # noqa: E402
from hegel_machine.u5.u5_adaptive_flat import AdaptiveFlatEngine  # noqa: E402
from hegel_machine.u5.u5_benchmark_worlds import (  # noqa: E402
    U5PublicEvent,
    assert_public_stream_clean,
    build_u5_lineage_world,
    compute_bounded_utility,
    verify_u5_seed_and_digest_disjointness,
)
from hegel_machine.u5.u5_coding_and_eb import (  # noqa: E402
    BitWriter,
    ast_production_table,
    decode_concatenated_models,
    decode_model_state,
    encode_ast,
    encode_model_state,
    huber_bin_nll_bits,
    huber_cdf,
    model_code_length_bits,
    select_empirical_bayes_rho,
)
from hegel_machine.u5.u5_gate_evaluator import (  # noqa: E402
    ARM_FLAT_NOPRIOR,
    ARM_FLAT_PRIOR,
    ARM_TREE_NOPRIOR,
    ARM_TREE_PRIOR,
    U5LineageScoreRecord,
    evaluate_u5_gates,
)
from hegel_machine.u5.u5_manifest import (  # noqa: E402
    DEFAULT_U5_BUDGET,
    GRAMMAR_PRIMITIVES_BINARY,
    GRAMMAR_PRIMITIVES_UNARY,
    PriorHeritagePackage,
    U5_STRESS_REGIMES,
    U5BudgetConfig,
    U5ResourceLedger,
    manifest_dict,
    manifest_sha256,
)
from hegel_machine.u5.u5_prior_quarantine import (  # noqa: E402
    PriorInstanceKey,
    compute_scope_guard_digest,
)
from hegel_machine.u5.u5_shared_proposer import (  # noqa: E402
    build_common_candidate_bank,
    combine_additive_terms,
    expand_macro_ast,
    make_binary,
    make_const,
    make_macro_call,
    make_param,
    make_unary,
    make_var,
    predict_decoded_domain,
    propose,
    verify_u5_grammar_representability,
)
from hegel_machine.u5.u5_tree_engine import (  # noqa: E402
    ConceptNode,
    TheoryNode,
    U5TreeEngine,
    coerce_to_world_observation,
)

DEFAULT_RECEIPT_PATH = (
    _REPO_ROOT
    / "workflow"
    / "03_diagnosis"
    / "batch_003_r3_u5_phase1_implementation_and_g0"
    / "g0_receipts.json"
)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _enumerate_bounded_asts(remaining_depth: int, n_vars: int, n_params: int) -> list[tuple[Any, ...]]:
    prods = ast_production_table(remaining_depth, n_vars, n_params)
    if remaining_depth == 0:
        return [(p[0], int(p[1])) for p in prods]
    sub = _enumerate_bounded_asts(remaining_depth - 1, n_vars, n_params)
    out: list[tuple[Any, ...]] = []
    for p in prods:
        if p[0] in ("var", "param", "const"):
            out.append((p[0], int(p[1])))
        elif p[0] == "unary" and p[1] in GRAMMAR_PRIMITIVES_UNARY:
            for c in sub:
                out.append((p[1], c))
        elif p[0] == "binary" and p[1] in GRAMMAR_PRIMITIVES_BINARY:
            for l_node in sub:
                for r_node in sub:
                    out.append((p[1], l_node, r_node))
    return out


def _check_kraft_and_codec() -> dict[str, Any]:
    asts_d1 = _enumerate_bounded_asts(remaining_depth=1, n_vars=2, n_params=1)
    kraft_sum_d1 = 0.0
    bitstrings: set[str] = set()
    for node in asts_d1:
        w = BitWriter()
        nb = encode_ast(node, max_depth=1, n_vars=2, n_params=1, writer=w)
        kraft_sum_d1 += 2.0 ** (-nb)
        bitstrings.add(w.to_bitstring())

    # R2-P0-01 counterexample check: sin(sin(x0)) vs x0 + x0 MUST produce distinct codewords
    w_sin2, w_add = BitWriter(), BitWriter()
    encode_ast(("sin", ("sin", ("var", 0))), max_depth=2, n_vars=1, n_params=0, writer=w_sin2)
    encode_ast(("add", ("var", 0), ("var", 0)), max_depth=2, n_vars=1, n_params=0, writer=w_add)
    counterexample_distinct = w_sin2.to_bitstring() != w_add.to_bitstring()

    # Concatenated model stream round-trip
    m1 = {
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
                "body_ast": ("mul", ("param", 0), ("var", 0)),
                "rho": 0.0,
                "params": [1.25],
            }
        ],
    }
    m2 = {
        "n_vars": 2,
        "max_ast_depth": 2,
        "shared_defs": [],
        "domain_bindings": [
            {
                "domain_index": 1,
                "guards": [{"feature_idx": 1, "op": ">", "threshold": 0.25}],
                "kind": "direct",
                "source": "fresh",
                "n_params": 1,
                "body_ast": ("add", ("var", 1), ("param", 0)),
                "rho": 0.5,
                "params": [-0.5],
            }
        ],
    }
    b1 = encode_model_state(m1, None)
    b2 = encode_model_state(m2, None)
    concat_decoded = decode_concatenated_models(b1 + b2, None)
    concat_ok = len(concat_decoded) == 2
    override = {
        **m1["domain_bindings"][0],
        "role_perm": (1, 0),
        "guards": [{"feature_idx": 0, "op": ">=", "threshold": 1.0}],
    }
    overlap = {**m1, "domain_bindings": [*m1["domain_bindings"], override]}
    x = np.array([[0.5, 8.0], [1.0, 9.0]])
    overlap_stream = encode_model_state(overlap, None)
    complete_wire_execution = bool(np.array_equal(
        predict_decoded_domain(decode_model_state(overlap_stream, None), 0, x, None),
        [0.625, 11.25],
    ))

    passed = bool(
        kraft_sum_d1 <= 1.0 + 1e-12
        and len(bitstrings) == len(asts_d1)
        and counterexample_distinct
        and concat_ok
        and complete_wire_execution
    )
    return {
        "passed": passed,
        "enumerated_ast_count_depth1": len(asts_d1),
        "kraft_sum_depth1": round(kraft_sum_d1, 12),
        "sin_sin_vs_add_distinct": counterexample_distinct,
        "concatenated_stream_roundtrip_ok": concat_ok,
        "wire_role_guard_and_precedence_execution": complete_wire_execution,
    }


def _check_synthetic_gate_fixtures() -> dict[str, Any]:
    def _mk_records(delta: float, spread: float, solves_mult: float = 1.0) -> list[U5LineageScoreRecord]:
        recs: list[U5LineageScoreRecord] = []
        for reg in U5_STRESS_REGIMES:
            for lid in range(32):
                base = 0.72 + 0.002 * ((lid % 5) - 2)
                jit = spread if (lid % 2 == 0) else -spread
                tp_u = min(0.99, base + delta + jit)
                recs.append(
                    U5LineageScoreRecord(
                        lineage_idx=lid,
                        regime=reg,
                        arm=ARM_TREE_PRIOR,
                        overall_utility=tp_u,
                        scarce_shot_utility=tp_u,
                        event4_sibling_utility=(tp_u if reg == "P2_OutdatedPartialPrior" else None),
                        solve_count=int(round(120 * solves_mult)),
                        candidate_eval_count=int(round(240 * solves_mult)),
                        sibling_b_noninterference_violations=0,
                        false_relation_revoked=(1 if reg == "P2_OutdatedPartialPrior" else 0),
                        false_relation_total=(1 if reg == "P2_OutdatedPartialPrior" else 0),
                        valid_prior_destroyed=0,
                        valid_prior_total=(2 if reg == "P2_OutdatedPartialPrior" else 0),
                        event5_exception_recovered=True,
                    )
                )
                for ctrl_arm in (ARM_TREE_NOPRIOR, ARM_FLAT_PRIOR, ARM_FLAT_NOPRIOR):
                    recs.append(
                        U5LineageScoreRecord(
                            lineage_idx=lid,
                            regime=reg,
                            arm=ctrl_arm,
                            overall_utility=base,
                            scarce_shot_utility=base,
                            event4_sibling_utility=(base if reg == "P2_OutdatedPartialPrior" else None),
                            solve_count=120,
                            candidate_eval_count=240,
                        )
                    )
        return recs

    rep_pass = evaluate_u5_gates(_mk_records(delta=0.06, spread=0.01, solves_mult=1.05), g0_passed=True)
    rep_fail = evaluate_u5_gates(_mk_records(delta=-0.03, spread=0.01, solves_mult=1.30), g0_passed=True)
    rep_inc = evaluate_u5_gates(_mk_records(delta=0.03, spread=0.095, solves_mult=1.02), g0_passed=True)
    rep_mode_a = evaluate_u5_gates(
        _mk_records(delta=0.06, spread=0.01, solves_mult=1.05),
        g0_passed=True,
        eval_mode="mode_a_common_candidate",
    )

    passed = bool(
        rep_pass["verdict"] == "PASS"
        and rep_fail["verdict"] == "FAIL"
        and rep_inc["verdict"] == "INCONCLUSIVE / NO_ESCALATION"
        and rep_mode_a["verdict"] == "DIAGNOSTIC_ONLY"
        and rep_mode_a["all_gates_passed"] is False
    )
    return {
        "passed": passed,
        "verdict_pass_fixture": rep_pass["verdict"],
        "verdict_fail_fixture": rep_fail["verdict"],
        "verdict_inconclusive_fixture": rep_inc["verdict"],
        "verdict_mode_a_diagnostic_fixture": rep_mode_a["verdict"],
    }


def _check_engine_g0_invariants() -> dict[str, Any]:
    w = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    assert_public_stream_clean(w)

    # 1. Hidden-truth invariance
    w_mut = replace(
        w,
        physics=replace(w.physics, params={**w.physics.params, "gamma_a": 9.5, "delta_exc": 8.5}),
    )
    t_a = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package)
    t_b = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w_mut.prior_package)
    t_a.process_event(w.public_events[0])
    t_b.process_event(w_mut.public_events[0])
    hidden_truth_invariant = t_a.state_digest() == t_b.state_digest()

    # 2. Domain & variable renaming + column-permutation equivariance
    rng = np.random.default_rng(20600777)
    u = rng.uniform(0.15, 1.7, 18)
    z = rng.uniform(-0.9, 0.9, 18)
    y = (2.1 * u) / (1.0 + 1.1 * u) + 0.5 * u * z + 0.1
    x_orig = np.column_stack([u, z, np.zeros(18)])
    x_perm = x_orig[:, [2, 1, 0]]
    obs_o = WorldObservation("e0", 0, "d_01", ("x0", "x1", "x2"), tuple(map(tuple, x_orig)), tuple(y), 0.12)
    obs_r = WorldObservation("e0", 0, "d_99", ("c_z", "c_b", "c_a"), tuple(map(tuple, x_perm)), tuple(y), 0.12)
    te_o, te_r = U5TreeEngine(arm="U5_Tree_NoPrior"), U5TreeEngine(arm="U5_Tree_NoPrior")
    fe_o, fe_r = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior"), AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior")
    te_o.step(obs_o)
    te_r.step(obs_r)
    fe_o.step(obs_o)
    fe_r.step(obs_r)
    xp_o = np.column_stack([rng.uniform(0.2, 1.5, 12), rng.uniform(-0.8, 0.8, 12), np.zeros(12)])
    xp_r = xp_o[:, [2, 1, 0]]
    renaming_equivariant = bool(
        np.array_equal(
            te_o.predict_domain_detailed("d_01", ("x0", "x1", "x2"), xp_o)["predictions"],
            te_r.predict_domain_detailed("d_99", ("c_z", "c_b", "c_a"), xp_r)["predictions"],
        )
        and np.array_equal(
            fe_o.predict_domain_detailed("d_01", ("x0", "x1", "x2"), xp_o)["predictions"],
            fe_r.predict_domain_detailed("d_99", ("c_z", "c_b", "c_a"), xp_r)["predictions"],
        )
        and te_o.current_code_length_bits() == te_r.current_code_length_bits()
    )

    # 3. Future-probe invariance
    w_fp = replace(
        w,
        sealed_event_probes={
            k: tuple(replace(p, y_clean=p.y_clean * -50.0 + 777.0) for p in ps)
            for k, ps in w.sealed_event_probes.items()
        },
    )
    t_fp = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w_fp.prior_package)
    t_fp.process_event(w_fp.public_events[0])
    for pr in w_fp.sealed_event_probes[1]:
        _ = t_fp.predict_sealed_probe(pr)
    future_probe_invariant = t_fp.state_digest() == t_a.state_digest()

    # 4. Tree == Flat semantic & coding equivalence
    from hegel_machine.u5.u5_shared_proposer import ast_to_expression

    c_body = make_binary(
        "add",
        make_binary(
            "pdiv",
            make_unary("pos_part", make_var("v0")),
            make_binary("add", make_const(1), make_binary("mul", make_param("k_b"), make_unary("pos_part", make_var("v0")))),
        ),
        make_binary("mul", make_param("k_m"), make_binary("mul", make_unary("pos_part", make_var("v0")), make_var("v1"))),
    )
    call_d = make_binary(
        "add",
        make_binary(
            "mul",
            make_param("loc_a"),
            make_macro_call("c_shared_00", make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var("x0"))), make_var("x1")),
        ),
        make_param("loc_c"),
    )
    exp_d = expand_macro_ast(call_d, {"c_shared_00": (("v0", "v1"), c_body)})
    p_d = {"k_b": 1.1, "k_m": 0.4, "loc_s": 1.0, "loc_a": 2.0, "loc_c": 0.05}
    b_d = {"k_b": (0.1, 6.0), "k_m": (-8.0, 8.0), "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)}
    tr_eq = U5TreeEngine(arm="U5_Tree_NoPrior")
    fl_eq = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior")
    tr_eq.domain_first_seen_order = {"d_01": 0}
    fl_eq.domain_first_seen_order = {"d_01": 0}
    tr_eq.concepts["c_shared_00"] = ConceptNode(
        concept_id="c_shared_00",
        version=1,
        status="active",
        limiting_case_of=None,
        template_id=None,
        input_roles=("v0", "v1"),
        body_ast=c_body,
        expression=ast_to_expression(c_body),
        param_names=("k_b", "k_m"),
        params={"k_b": 1.1, "k_m": 0.4},
        param_bounds={"k_b": (0.1, 6.0), "k_m": (-8.0, 8.0)},
        prior_mean={"k_b": 1.1, "k_m": 0.4},
        prior_precision_sqrt=None,
        provenance_evidence_ids={"e0"},
        anchor_domain="d_01",
        dependent_domain_ids={"d_01"},
    )
    tr_eq.theory_nodes["tn_0"] = TheoryNode(
        node_id="tn_0",
        domain="d_01",
        feature_names=("x0", "x1"),
        version=1,
        status="active",
        parent_node_ids=(),
        child_node_ids=[],
        limiting_case_of=None,
        scope_guard=(),
        concept_id="c_shared_00",
        template_id=None,
        relation_id=None,
        wormhole_id=None,
        role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=call_d,
        expanded_ast=exp_d,
        local_residual_ast=None,
        expression=ast_to_expression(call_d),
        expanded_expression=ast_to_expression(exp_d),
        local_param_names=("loc_s", "loc_a", "loc_c"),
        expanded_param_names=("k_b", "k_m", "loc_s", "loc_a", "loc_c"),
        params=p_d,
        param_bounds=b_d,
    )
    tr_eq.active_domain_node_ids = {"d_01": ["tn_0"]}
    fl_eq.shared_models["c_shared_00"] = tr_eq.concepts["c_shared_00"].to_shared_def_dict()
    fl_eq.domain_models["d_01"] = {"domain": "d_01", "feature_names": ("x0", "x1"), "branches": [tr_eq.theory_nodes["tn_0"].to_branch_dict()]}
    tree_flat_equivalent = bool(
        tr_eq.to_canonical_model_ir() == fl_eq.to_canonical_model_ir()
        and encode_model_state(tr_eq.to_canonical_model_ir(), None) == encode_model_state(fl_eq.to_canonical_model_ir(), None)
        and tr_eq.current_code_length_bits() == fl_eq.current_code_length_bits()
    )

    # 5. Empty-prior recovers NoPrior bit-for-bit
    empty_pkg = PriorHeritagePackage("empty", "P2_OutdatedPartialPrior", (), ())
    tr_emp = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=empty_pkg)
    tr_nop = U5TreeEngine(arm="U5_Tree_NoPrior")
    fl_emp = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=empty_pkg)
    fl_nop = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior")
    for ev in w.public_stream()[:2]:
        tr_emp.process_event(ev)
        tr_nop.process_event(ev)
        fl_emp.process_event(ev)
        fl_nop.process_event(ev)
    empty_prior_exact = bool(
        tr_emp.state_digest() == tr_nop.state_digest()
        and fl_emp.state_digest() == fl_nop.state_digest()
    )

    # 6. Quarantine zero premature authority
    tr_q = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package)
    fl_q = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w.prior_package)
    quarantine_isolated = bool(
        tr_q.active_nodes() == ()
        and tr_q.active_concept_index() == {}
        and fl_q.active_shared_ids() == ()
        and tr_q.prior_registry.active_verified_instances() == []
    )

    # 7. End-to-end 1-lineage smoke check across all 5 arms
    smoke_arms = {
        "U5_Tree_WithPrior": U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package),
        "U5_Tree_NoPrior": U5TreeEngine(arm="U5_Tree_NoPrior"),
        "AdaptiveFlat_WithPrior": AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w.prior_package),
        "AdaptiveFlat_NoPrior": AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior"),
        "RigidTopDown_Tree": U5TreeEngine(arm="RigidTopDown_Tree", prior_pkg=w.prior_package),
    }
    smoke_utils: dict[str, float] = {}
    contract_errors = 0
    for arm_name, eng in smoke_arms.items():
        ev_scores: list[float] = []
        for ev in w.public_stream():
            eng.process_event(ev)
            p_scores: list[float] = []
            for pr in w.sealed_event_probes[ev.event_idx]:
                det = eng.predict_sealed_probe(pr)
                if det["status"] == "engine_contract_error":
                    contract_errors += 1
                rmse_p = (
                    float(np.sqrt(np.mean((det["predictions"] - pr.y_clean) ** 2)))
                    if det["status"] == "valid"
                    else 1e9
                )
                p_scores.append(compute_bounded_utility(rmse_p, pr.tolerance))
            ev_scores.append(float(np.mean(p_scores)))
        smoke_utils[arm_name] = round(float(np.mean(ev_scores)), 4)

    tp_eng = smoke_arms["U5_Tree_WithPrior"]
    assert isinstance(tp_eng, U5TreeEngine)
    smoke_ok = bool(contract_errors == 0 and tp_eng.sibling_b_noninterference_violations == 0)

    # Source static audit for forbidden U4 magic constants
    u5_dir = _REPO_ROOT / "src" / "hegel_machine" / "u5"
    zero_magic_constants = True
    for fn in ("u5_shared_proposer.py", "u5_adaptive_flat.py", "u5_tree_engine.py"):
        txt = (u5_dir / fn).read_text(encoding="utf-8")
        if any(tok in txt for tok in ("2.05", "0.15", "0.22", "ctx_t")):
            zero_magic_constants = False

    return {
        "hidden_truth_invariance": hidden_truth_invariant,
        "domain_and_var_renaming_equivariance": renaming_equivariant,
        "future_probe_invariance": future_probe_invariant,
        "tree_equals_flat_semantic_and_coding": tree_flat_equivalent,
        "empty_prior_recovers_noprior_bit_for_bit": empty_prior_exact,
        "quarantine_zero_premature_authority": quarantine_isolated,
        "zero_magic_constants_in_engine_sources": zero_magic_constants,
        "single_lineage_5arm_smoke_ok": smoke_ok,
        "single_lineage_5arm_utilities_diagnostic": smoke_utils,
        "single_lineage_retroactive_propagations": len(tp_eng.retroactive_propagations),
        "single_lineage_noninterference_audits": tp_eng.noninterference_audit_count,
        "single_lineage_noninterference_violations": tp_eng.sibling_b_noninterference_violations,
        "single_lineage_revoked_false_relations": [
            r.relation_id for r in tp_eng.prior_registry.list_relations() if tp_eng.prior_registry.is_relation_revoked(r.relation_id)
        ],
    }


def generate_g0_receipts(out_path: Path = DEFAULT_RECEIPT_PATH) -> dict[str, Any]:
    t0 = time.perf_counter()
    u5_dir = _REPO_ROOT / "src" / "hegel_machine" / "u5"
    module_files = (
        "u5_manifest.py",
        "u5_coding_and_eb.py",
        "u5_prior_quarantine.py",
        "u5_shared_proposer.py",
        "u5_benchmark_worlds.py",
        "u5_adaptive_flat.py",
        "u5_tree_engine.py",
        "u5_gate_evaluator.py",
    )
    module_sha256 = {fn: _file_sha256(u5_dir / fn) for fn in module_files}

    grammar_rep = verify_u5_grammar_representability()
    kraft_codec = _check_kraft_and_codec()
    seed_disjoint = verify_u5_seed_and_digest_disjointness()
    gate_fixtures = _check_synthetic_gate_fixtures()
    engine_checks = _check_engine_g0_invariants()

    g0_checks = {
        "1_hidden_truth_invariance": engine_checks["hidden_truth_invariance"],
        "2_domain_and_var_renaming_equivariance": engine_checks["domain_and_var_renaming_equivariance"],
        "3_future_probe_invariance": engine_checks["future_probe_invariance"],
        "4_tree_equals_flat_semantic_and_coding": engine_checks["tree_equals_flat_semantic_and_coding"],
        "5_empty_prior_recovers_noprior": engine_checks["empty_prior_recovers_noprior_bit_for_bit"],
        "6_quarantine_zero_premature_authority": engine_checks["quarantine_zero_premature_authority"],
        "7_kraft_prefix_codec_and_counterexample": kraft_codec["passed"],
        "8_seed_and_digest_disjointness_vs_u4": seed_disjoint["disjoint"],
        "9_grammar_representability_7_classes_and_macro_nonhiding": grammar_rep["all_7_classes_representable"],
        "10_zero_magic_constants_static_audit": engine_checks["zero_magic_constants_in_engine_sources"],
        "11_synthetic_gate_evaluator_fixtures": gate_fixtures["passed"],
        "12_single_lineage_5arm_functional_smoke": engine_checks["single_lineage_5arm_smoke_ok"],
    }
    all_g0_passed = all(bool(v) for v in g0_checks.values())

    receipt = {
        "stage": "U5_Phase1_Implementation_and_G0_Verification",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "performance_sweeps_executed": False,
        "manifest_sha256": manifest_sha256(),
        "manifest": manifest_dict(),
        "u5_module_sha256": module_sha256,
        "g0_overall_passed": all_g0_passed,
        "g0_boolean_checks": g0_checks,
        "kraft_and_codec_details": kraft_codec,
        "grammar_representability_details": grammar_rep,
        "seed_and_digest_disjointness_details": seed_disjoint,
        "synthetic_gate_evaluator_fixtures": gate_fixtures,
        "engine_protocol_and_smoke_details": engine_checks,
    }

    write_json_checkpoint(out_path, receipt, base=DEFAULT_RECEIPT_PATH, allow_nan=False)
    return receipt


def main() -> None:
    out_path = Path(os.environ.get("HEGEL_U5_G0_RECEIPT_PATH", str(DEFAULT_RECEIPT_PATH)))
    receipt = generate_g0_receipts(out_path)
    print(f"G0 overall passed: {receipt['g0_overall_passed']}")
    print(f"Manifest SHA256:   {receipt['manifest_sha256']}")
    print(f"Receipt written:   {out_path}")
    for k, v in receipt["g0_boolean_checks"].items():
        print(f"  [{ 'PASS' if v else 'FAIL' }] {k}")
    if not receipt["g0_overall_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
