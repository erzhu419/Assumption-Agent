"""Comprehensive G0 Engine & Protocol Integrity Tests for Hegel Machine U5 (`tests/test_u5_engines_g0.py`).

Covers all 9 mandatory G0 engine & protocol checks (`U5_FROZEN_SPEC_v2` + R2 amendments):
  1. Hidden-truth invariance (mutating unseen private truth with fixed public history yields bit-identical proposals & states);
  2. Domain & variable renaming + column-permutation equivariance (exact IEEE-754 prediction & code-length invariance);
  3. Future-probe & future-event invariance (mutating future probes/events leaves step-t state bit-identical);
  4. Tree == Flat semantic IR expansion, prediction, parameter count, guard, and prefix code-length equivalence;
  5. Empty-prior `WithPrior(empty)` recovers `NoPrior` bit-for-bit in both Tree and Flat;
  6. Quarantined prior never acquires incumbent/donor/closure rights by registration alone (+ scope-isolated retirement);
  7. Grammar representability fixtures for all 7 mechanism classes + macro non-hiding + zero magic constants audit;
  8. Budget exhaustion fallback, `refit_count <= solve_count`, active-query caps, and 4-shot vs certified closure (`n >= max(k_free+2, 4)`);
  9. End-to-end 1-lineage functional smoke check across all 4 primary arms + `RigidTopDown_Tree` (Mode B & Mode A).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation
from hegel_machine.u5.u5_adaptive_flat import AdaptiveFlatEngine
from hegel_machine.u5.u5_benchmark_worlds import (
    U5PublicDomainBatch,
    U5PublicEvent,
    U5SealedProbe,
    build_u5_lineage_world,
    compute_bounded_utility,
)
from hegel_machine.u5.u5_coding_and_eb import decode_model_state, encode_model_state, model_code_length_bits
from hegel_machine.u5.u5_manifest import (
    DEFAULT_U5_BUDGET,
    PriorHeritagePackage,
    PriorTemplateIR,
    U5_PRIMARY_ARMS,
    U5BudgetConfig,
    U5ResourceLedger,
)
from hegel_machine.u5.u5_prior_quarantine import PriorInstanceKey, compute_scope_guard_digest
from hegel_machine.u5.u5_shared_proposer import (
    U5ProposerProtocolError,
    build_common_candidate_bank,
    combine_additive_terms,
    make_binary,
    make_const,
    make_macro_call,
    make_param,
    make_unary,
    make_var,
    propose,
    verify_u5_grammar_representability,
)
from hegel_machine.u5.u5_tree_engine import (
    ConceptNode,
    TheoryNode,
    U5TreeEngine,
    coerce_to_world_observation,
)


# =====================================================================
# (1) Hidden-Truth Invariance
# =====================================================================
def test_g0_hidden_truth_invariance() -> None:
    """Changing private latent parameters unseen in low-field public prefix yields identical proposals & states."""
    w_base = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    ev1 = w_base.public_events[0]
    b1 = ev1.batches[0]
    obs1 = coerce_to_world_observation(b1, 0)

    # Construct a second world object with drastically mutated unseen high-field & private metadata
    mutated_params = {**w_base.physics.params, "gamma_a": 9.99, "gamma_b": 8.88, "delta_exc": 7.77, "omega": 6.66}
    mutated_physics = replace(w_base.physics, params=mutated_params, novel_kind="novel_surge")
    w_mut = replace(
        w_base,
        physics=mutated_physics,
        private_metadata={**w_base.private_metadata, "secret_tag": "mutated_hidden_world"},
    )
    obs1_mut = coerce_to_world_observation(w_mut.public_events[0].batches[0], 0)

    # Proposer outputs must be bit-for-bit identical
    led_a, led_b = U5ResourceLedger(), U5ResourceLedger()
    prop_a = propose([obs1], None, w_base.prior_package, ledger=led_a)
    prop_b = propose([obs1_mut], None, w_mut.prior_package, ledger=led_b)
    assert [c.expanded_expression for c in prop_a.candidates] == [c.expanded_expression for c in prop_b.candidates]
    assert [c.fitted_params for c in prop_a.candidates] == [c.fitted_params for c in prop_b.candidates]
    assert led_a.solve_count == led_b.solve_count
    assert led_a.candidate_eval_count == led_b.candidate_eval_count

    # Both Tree and Flat states must be bit-for-bit identical
    tree_a = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w_base.prior_package)
    tree_b = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w_mut.prior_package)
    flat_a = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w_base.prior_package)
    flat_b = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w_mut.prior_package)

    tree_a.process_event(w_base.public_events[0])
    tree_b.process_event(w_mut.public_events[0])
    flat_a.process_event(w_base.public_events[0])
    flat_b.process_event(w_mut.public_events[0])

    assert tree_a.state_digest() == tree_b.state_digest()
    assert flat_a.state_digest() == flat_b.state_digest()

    # Proposer must actively reject leaked EvaluationProbe or private_truth payloads
    probe_leak = EvaluationProbe(
        probe_id="pr_1",
        probe_kind="transition_ood",
        domain=b1.domain_id,
        feature_names=b1.feature_names,
        x_rows=tuple(map(tuple, b1.x_mat[:4])),
        y_values=tuple(b1.y_obs[:4]),
        tolerance=b1.tolerance,
    )
    with pytest.raises(U5ProposerProtocolError):
        propose([probe_leak], None, None)  # type: ignore[list-item]


# =====================================================================
# (2) Domain & Variable Renaming + Column Permutation Equivariance
# =====================================================================
def test_g0_domain_and_variable_renaming_equivariance() -> None:
    """Bijective domain renaming + feature renaming + column permutation yields exact IEEE-754 equivariance."""
    rng = np.random.default_rng(20600123)
    u1 = rng.uniform(0.15, 1.75, 18)
    z1 = rng.uniform(-0.9, 0.9, 18)
    t1 = np.zeros(18)
    y1 = (2.3 * u1) / (1.0 + 1.15 * u1) + 0.55 * u1 * z1 + 0.12

    u2 = rng.uniform(0.15, 1.65, 5)
    z2 = rng.uniform(-0.9, 0.9, 5)
    t2 = np.zeros(5)
    y2 = 1.25 * ((2.3 * (0.9 * u2)) / (1.0 + 1.15 * (0.9 * u2)) + 0.55 * (0.9 * u2) * z2) - 0.18

    x1_orig = np.column_stack([u1, z1, t1])
    x2_orig = np.column_stack([u2, z2, t2])
    obs1_orig = WorldObservation("ev_0", 0, "d_01", ("x0", "x1", "x2"), tuple(map(tuple, x1_orig)), tuple(y1), 0.12)
    obs2_orig = WorldObservation("ev_1", 1, "d_08", ("x0", "x1", "x2"), tuple(map(tuple, x2_orig)), tuple(y2), 0.12)

    # Permute columns (0, 1, 2) -> (2, 1, 0), rename features, AND flip domain lexicographic order ("d_99", "d_02")!
    col_perm = [2, 1, 0]
    ren_features = ("zeta_col", "beta_col", "alpha_col")
    x1_ren = x1_orig[:, col_perm]
    x2_ren = x2_orig[:, col_perm]
    obs1_ren = WorldObservation("ev_0", 0, "d_99", ren_features, tuple(map(tuple, x1_ren)), tuple(y1), 0.12)
    obs2_ren = WorldObservation("ev_1", 1, "d_02", ren_features, tuple(map(tuple, x2_ren)), tuple(y2), 0.12)

    x_probe_orig = np.column_stack([rng.uniform(0.2, 1.6, 16), rng.uniform(-0.8, 0.8, 16), np.zeros(16)])
    x_probe_ren = x_probe_orig[:, col_perm]

    for cls, arm_name in ((U5TreeEngine, "U5_Tree_NoPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior")):
        eng_orig = cls(arm=arm_name)
        eng_ren = cls(arm=arm_name)

        eng_orig.step(obs1_orig)
        eng_orig.step(obs2_orig)
        eng_ren.step(obs1_ren)
        eng_ren.step(obs2_ren)

        assert eng_orig.current_code_length_bits() == eng_ren.current_code_length_bits()
        assert eng_orig.ledger.solve_count == eng_ren.ledger.solve_count
        assert eng_orig.ledger.candidate_eval_count == eng_ren.ledger.candidate_eval_count

        p_orig_1 = eng_orig.predict_domain_detailed("d_01", ("x0", "x1", "x2"), x_probe_orig)["predictions"]
        p_ren_1 = eng_ren.predict_domain_detailed("d_99", ren_features, x_probe_ren)["predictions"]
        p_orig_2 = eng_orig.predict_domain_detailed("d_08", ("x0", "x1", "x2"), x_probe_orig)["predictions"]
        p_ren_2 = eng_ren.predict_domain_detailed("d_02", ren_features, x_probe_ren)["predictions"]

        assert p_orig_1 is not None and p_ren_1 is not None
        assert p_orig_2 is not None and p_ren_2 is not None
        np.testing.assert_array_equal(p_orig_1, p_ren_1)
        np.testing.assert_array_equal(p_orig_2, p_ren_2)


# =====================================================================
# (3) Future-Probe & Future-Event Invariance
# =====================================================================
def test_g0_future_probe_invariance() -> None:
    """Mutating sealed probes and future events leaves step-t engine state and predictions bit-for-bit identical."""
    w1 = build_u5_lineage_world(suite="dev", lineage_idx=1, regime="P2_OutdatedPartialPrior")

    # Mutate all sealed probes and all future events after event 3
    corrupted_probes: dict[int, tuple[U5SealedProbe, ...]] = {}
    for k, plist in w1.sealed_event_probes.items():
        corrupted_probes[k] = tuple(
            replace(p, y_clean=p.y_clean * -99.0 + 1234.5, x_probe=p.x_probe + 5.0) for p in plist
        )
    corrupted_events = list(w1.public_events)
    for idx in range(3, len(corrupted_events)):
        ev = corrupted_events[idx]
        corrupted_events[idx] = U5PublicEvent(
            event_idx=ev.event_idx,
            batches=tuple(replace(b, y_obs=b.y_obs * -50.0 + 999.0) for b in ev.batches),
        )
    w2 = replace(w1, public_events=tuple(corrupted_events), sealed_event_probes=corrupted_probes)

    for cls, arm_name in ((U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior")):
        e1 = cls(arm=arm_name, prior_pkg=w1.prior_package)
        e2 = cls(arm=arm_name, prior_pkg=w2.prior_package)
        for step_i in range(3):
            e1.process_event(w1.public_events[step_i])
            e2.process_event(w2.public_events[step_i])
            # Evaluate corrupted probes on e2 to verify probe evaluation is 100% read-only & non-leaky
            for pr in w2.sealed_event_probes[step_i + 1]:
                _ = e2.predict_sealed_probe(pr)
            assert e1.state_digest() == e2.state_digest()


# =====================================================================
# (4) Tree == Flat Semantic IR, Prediction, DoF, Guard & Code-Length Equivalence
# =====================================================================
def test_g0_tree_equals_flat_semantic_and_coding_equivalence() -> None:
    """Identical shared + scoped models in Tree and Flat yield identical IR, bits, guards, and predictions."""
    c_body = make_binary(
        "add",
        make_binary(
            "pdiv",
            make_unary("pos_part", make_var("v0")),
            make_binary("add", make_const(1), make_binary("mul", make_param("k_b"), make_unary("pos_part", make_var("v0")))),
        ),
        make_binary("mul", make_param("k_m"), make_binary("mul", make_unary("pos_part", make_var("v0")), make_var("v1"))),
    )
    c_params = {"k_b": 1.125, "k_m": 0.45}
    c_bounds = {"k_b": (0.10, 6.0), "k_m": (-8.0, 8.0)}

    call_dom = make_binary(
        "add",
        make_binary(
            "mul",
            make_param("loc_a"),
            make_macro_call(
                "c_shared_00",
                make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var("x0"))),
                make_var("x1"),
            ),
        ),
        make_param("loc_c"),
    )
    from hegel_machine.u5.u5_shared_proposer import ast_to_expression, expand_macro_ast

    exp_dom = expand_macro_ast(call_dom, {"c_shared_00": (("v0", "v1"), c_body)})

    # Scoped exception branch on domain d_02 for x1 > 0.25
    exc_ast = combine_additive_terms(
        [
            exp_dom,
            make_binary(
                "mul",
                make_param("p_exc"),
                make_binary(
                    "mul",
                    make_unary("pos_part", make_binary("add", make_var("x1"), make_param("p_zc"))),
                    make_unary("square", make_unary("pos_part", make_var("x0"))),
                ),
            ),
        ]
    )
    guard_exc = ({"field": "x1", "op": ">", "value": 0.25},)

    params_d1 = {"k_b": 1.125, "k_m": 0.45, "loc_s": 1.0, "loc_a": 2.2, "loc_c": 0.1}
    params_d2_base = {"k_b": 1.125, "k_m": 0.45, "loc_s": 0.9, "loc_a": 1.5, "loc_c": -0.2}
    params_d2_exc = {**params_d2_base, "p_exc": 0.75, "p_zc": -0.25}
    all_bounds = {
        **c_bounds,
        "loc_s": (0.35, 2.5),
        "loc_a": (-15.0, 15.0),
        "loc_c": (-10.0, 10.0),
        "p_exc": (-12.0, 12.0),
        "p_zc": (-2.0, 2.0),
    }

    tree = U5TreeEngine(arm="U5_Tree_NoPrior")
    flat = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior")
    tree.domain_first_seen_order = {"d_01": 0, "d_02": 1}
    flat.domain_first_seen_order = {"d_01": 0, "d_02": 1}

    # Populate Tree
    tree.concepts["c_shared_00"] = ConceptNode(
        concept_id="c_shared_00",
        version=1,
        status="active",
        limiting_case_of=None,
        template_id=None,
        input_roles=("v0", "v1"),
        body_ast=c_body,
        expression=ast_to_expression(c_body),
        param_names=("k_b", "k_m"),
        params=c_params,
        param_bounds=c_bounds,
        prior_mean=c_params,
        prior_precision_sqrt=None,
        provenance_evidence_ids={"ev_1"},
        anchor_domain="d_01",
        dependent_domain_ids={"d_01", "d_02"},
    )
    tree.theory_nodes["tn_0"] = TheoryNode(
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
        fragment_ast=call_dom,
        expanded_ast=exp_dom,
        local_residual_ast=None,
        expression=ast_to_expression(call_dom),
        expanded_expression=ast_to_expression(exp_dom),
        local_param_names=("loc_s", "loc_a", "loc_c"),
        expanded_param_names=("k_b", "k_m", "loc_s", "loc_a", "loc_c"),
        params=params_d1,
        param_bounds=all_bounds,
    )
    tree.theory_nodes["tn_1"] = TheoryNode(
        node_id="tn_1",
        domain="d_02",
        feature_names=("x0", "x1"),
        version=1,
        status="active",
        parent_node_ids=(),
        child_node_ids=["tn_2"],
        limiting_case_of=None,
        scope_guard=(),
        concept_id="c_shared_00",
        template_id=None,
        relation_id=None,
        wormhole_id="wh_0",
        role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=call_dom,
        expanded_ast=exp_dom,
        local_residual_ast=None,
        expression=ast_to_expression(call_dom),
        expanded_expression=ast_to_expression(exp_dom),
        local_param_names=("loc_s", "loc_a", "loc_c"),
        expanded_param_names=("k_b", "k_m", "loc_s", "loc_a", "loc_c"),
        params=params_d2_base,
        param_bounds=all_bounds,
    )
    tree.theory_nodes["tn_2"] = TheoryNode(
        node_id="tn_2",
        domain="d_02",
        feature_names=("x0", "x1"),
        version=1,
        status="active",
        parent_node_ids=("tn_1",),
        child_node_ids=[],
        limiting_case_of=None,
        scope_guard=guard_exc,
        concept_id=None,
        template_id=None,
        relation_id=None,
        wormhole_id=None,
        role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=exc_ast,
        expanded_ast=exc_ast,
        local_residual_ast=None,
        expression=ast_to_expression(exc_ast),
        expanded_expression=ast_to_expression(exc_ast),
        local_param_names=("k_b", "k_m", "loc_s", "loc_a", "loc_c", "p_exc", "p_zc"),
        expanded_param_names=("k_b", "k_m", "loc_s", "loc_a", "loc_c", "p_exc", "p_zc"),
        params=params_d2_exc,
        param_bounds=all_bounds,
    )
    tree.active_domain_node_ids = {"d_01": ["tn_0"], "d_02": ["tn_1", "tn_2"]}

    # Populate Flat with the exact semantically equivalent shared + scoped model
    flat.shared_models["c_shared_00"] = tree.concepts["c_shared_00"].to_shared_def_dict()
    flat.domain_models["d_01"] = {
        "domain": "d_01",
        "feature_names": ("x0", "x1"),
        "branches": [tree.theory_nodes["tn_0"].to_branch_dict()],
    }
    flat.domain_models["d_02"] = {
        "domain": "d_02",
        "feature_names": ("x0", "x1"),
        "branches": [
            tree.theory_nodes["tn_1"].to_branch_dict(),
            tree.theory_nodes["tn_2"].to_branch_dict(),
        ],
    }

    ir_tree = tree.to_canonical_model_ir()
    ir_flat = flat.to_canonical_model_ir()
    assert ir_tree == ir_flat

    bytes_tree = encode_model_state(ir_tree, None)
    bytes_flat = encode_model_state(ir_flat, None)
    assert bytes_tree == bytes_flat
    assert tree.current_code_length_bits() == flat.current_code_length_bits()
    assert model_code_length_bits(ir_tree, None) == int(tree.current_code_length_bits())
    decoded = decode_model_state(bytes_tree, None)
    assert len(decoded["shared_defs"]) == 1
    assert len(decoded["domain_bindings"]) == 3

    x_test = np.column_stack([np.linspace(0.1, 3.5, 24), np.linspace(-0.8, 0.9, 24)])
    for dom in ("d_01", "d_02"):
        p_t = tree.predict_domain_detailed(dom, ("x0", "x1"), x_test)["predictions"]
        p_f = flat.predict_domain_detailed(dom, ("x0", "x1"), x_test)["predictions"]
        assert p_t is not None and p_f is not None
        np.testing.assert_array_equal(p_t, p_f)


# =====================================================================
# (5) Empty-Prior `WithPrior(empty)` Recovers `NoPrior` Bit-for-Bit
# =====================================================================
def test_g0_empty_prior_recovers_noprior_bit_for_bit() -> None:
    """WithPrior(empty_package) recovers NoPrior bit-for-bit on both Tree and Flat."""
    w = build_u5_lineage_world(suite="dev", lineage_idx=2, regime="P1_ValidAbstractPrior")
    empty_pkg = PriorHeritagePackage(package_id="empty_prior_pkg", regime="P1_ValidAbstractPrior", templates=(), relations=())

    tree_emp = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=empty_pkg)
    tree_nop = U5TreeEngine(arm="U5_Tree_NoPrior", prior_pkg=None)
    flat_emp = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=empty_pkg)
    flat_nop = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior", prior_pkg=None)

    for ev in w.public_stream()[:4]:
        tree_emp.process_event(ev)
        tree_nop.process_event(ev)
        flat_emp.process_event(ev)
        flat_nop.process_event(ev)

        assert tree_emp.state_digest() == tree_nop.state_digest()
        assert flat_emp.state_digest() == flat_nop.state_digest()

        for pr in w.sealed_event_probes[ev.event_idx]:
            dt_e = tree_emp.predict_sealed_probe(pr)
            dt_n = tree_nop.predict_sealed_probe(pr)
            df_e = flat_emp.predict_sealed_probe(pr)
            df_n = flat_nop.predict_sealed_probe(pr)
            assert dt_e["status"] == dt_n["status"]
            assert df_e["status"] == df_n["status"]
            if dt_e["predictions"] is not None:
                np.testing.assert_array_equal(dt_e["predictions"], dt_n["predictions"])
            if df_e["predictions"] is not None:
                np.testing.assert_array_equal(df_e["predictions"], df_n["predictions"])


# =====================================================================
# (6) Quarantine Isolation & Scope-Bound Lifecycle Permissions
# =====================================================================
def test_g0_quarantined_prior_zero_premature_authority_and_scope_isolation() -> None:
    """Registration in PriorHeritageRegistry grants ZERO incumbent, donor, or closure authority."""
    w = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    tree = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package)
    flat = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w.prior_package)

    # Active tables in both engines must be 100% empty upon registration
    assert tree.active_nodes() == ()
    assert tree.active_concept_index() == {}
    assert tree.active_domains() == ()
    assert flat.active_shared_ids() == ()
    assert flat.active_domains() == ()
    assert tree.prior_registry.active_verified_instances() == []
    assert flat.prior_registry.active_verified_instances() == []

    # Predictions before data arrival must abstain cleanly with certified_closure == False
    pr0 = w.sealed_event_probes[1][0]
    det_t = tree.predict_sealed_probe(pr0)
    det_f = flat.predict_sealed_probe(pr0)
    assert det_t["status"] == "abstained" and det_t["certified_closure"] is False
    assert det_f["status"] == "abstained" and det_f["certified_closure"] is False

    # Verify scope-bound retirement isolation: retiring high-field scope preserves low-field verified instance,
    # and registering a new child/version template never inherits receipts!
    reg = tree.prior_registry
    tpl0 = w.prior_package.templates[0]
    low_dig = compute_scope_guard_digest([{"feature_idx": 0, "op": "<=", "threshold": 1.5}])
    high_dig = compute_scope_guard_digest([{"feature_idx": 0, "op": ">", "threshold": 1.5}])
    dom = pr0.domain_id

    from hegel_machine.u5.u5_adaptive_flat import registry_record_promotion, registry_record_retirement

    registry_record_promotion(
        reg,
        template_id=tpl0.template_id,
        guard_digest=low_dig,
        domain=dom,
        evidence_ids=("ev_low_1",),
        frozen_params={p: 1.0 for p in tpl0.parameter_names},
        assessed_n=6,
        assessment_rmse=0.02,
        tolerance=0.12,
    )
    key_low = PriorInstanceKey(tpl0.template_id, tpl0.version, low_dig, dom)
    key_high = PriorInstanceKey(tpl0.template_id, tpl0.version, high_dig, dom)
    assert reg.has_incumbent_authority(key_low) is True

    # Retire high-field scope on the same template & domain
    registry_record_retirement(
        reg,
        template_id=tpl0.template_id,
        guard_digest=high_dig,
        domain=dom,
        evidence_ids=("ev_high_1",),
        params={p: 1.0 for p in tpl0.parameter_names},
        reason="high_field_breakdown",
    )
    assert reg.is_retired(key_high) is True
    assert reg.is_retired(key_low) is False
    assert reg.has_incumbent_authority(key_low) is True

    # Child / v2 template does NOT inherit v1's receipt
    child_tpl = PriorTemplateIR(
        template_id=tpl0.template_id,
        version=2,
        input_roles=tpl0.input_roles,
        body_ast=tpl0.body_ast,
        expression=tpl0.expression,
        parameter_names=tpl0.parameter_names,
        parameter_bounds=tpl0.parameter_bounds,
        limiting_parent_id=tpl0.template_id,
    )
    reg.register_template(child_tpl)
    key_v2_low = PriorInstanceKey(tpl0.template_id, 2, low_dig, dom)
    assert reg.has_incumbent_authority(key_v2_low) is False


# =====================================================================
# (7) Grammar Representability + Macro Non-Hiding + Zero Magic Constants
# =====================================================================
def test_g0_grammar_representability_and_zero_magic_constants() -> None:
    """All 7 intended mechanism classes satisfy grammar bounds; engine source files contain zero U4 magic constants."""
    rep = verify_u5_grammar_representability()
    assert rep["all_7_classes_representable"] is True
    assert rep["macro_hiding_rejected"] is True
    expected_classes = {
        "fam_a",
        "fam_b",
        "fam_a_exc",
        "fam_a_superseded",
        "novel_wave",
        "novel_surge",
        "temporal_drift",
    }
    assert set(rep["classes"].keys()) == expected_classes
    for cls_name, stats in rep["classes"].items():
        assert stats["passed"] is True, f"Failed representability on {cls_name}: {stats}"
        assert stats["fragment_term_count"] <= 5
        assert stats["fragment_max_term_depth"] <= 4
        assert stats["new_param_count"] <= 6
        assert stats["expanded_param_count"] <= 12

    # Source-code static audit for forbidden benchmark-specific constants / covariate strings
    u5_dir = Path(__file__).resolve().parents[1] / "src" / "hegel_machine" / "u5"
    forbidden_literals = ("2.05", "0.15", "0.22", "ctx_t")
    for fname in ("u5_shared_proposer.py", "u5_adaptive_flat.py", "u5_tree_engine.py"):
        src_text = (u5_dir / fname).read_text(encoding="utf-8")
        for lit in forbidden_literals:
            assert lit not in src_text, f"Forbidden hardcoded constant {lit!r} found in {fname}!"


# =====================================================================
# (8) Budget Exhaustion Fallback, Active-Query Caps & 4-Shot vs Closure
# =====================================================================
def test_g0_budget_exhaustion_active_query_caps_and_closure_floor() -> None:
    """Enforce tight solve/eval/refit caps, active-query row caps, and n_target >= max(k_free + 2, 4) closure."""
    w = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    tight_budget = U5BudgetConfig(
        max_solves_per_event=2,
        max_refits_per_event=1,
        max_candidate_evals_per_event=4,
        max_verifies_per_event=2,
        max_nfev_per_solve=40,
        max_active_queries_per_lineage=2,
        max_points_per_query_call=4,
        max_active_query_rows_per_lineage=6,
    )

    tree_tight = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package, budget=tight_budget)
    flat_tight = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w.prior_package, budget=tight_budget)

    for ev in w.public_stream()[:4]:
        tree_tight.process_event(ev)
        flat_tight.process_event(ev)

    for ev_led in (*tree_tight.event_ledgers, *flat_tight.event_ledgers):
        ev_led.assert_invariants(tight_budget, per_event=True)
        assert ev_led.refit_count <= ev_led.solve_count

    # Active query oracle hard call & row cap enforcement
    q_led = U5ResourceLedger()
    oracle = w.make_active_query_oracle(q_led, budget=tight_budget)
    dom0 = w.public_events[0].primary_domain_id
    x4 = np.zeros((4, 3), dtype=float)
    y_q1, _ = oracle.query(dom0, x4)
    assert len(y_q1) == 4 and q_led.active_query_calls == 1 and q_led.active_query_rows == 4

    # Exceeding max_points_per_query_call (5 > 4) raises ValueError
    with pytest.raises(ValueError):
        oracle.query(dom0, np.zeros((5, 3), dtype=float))

    # Exceeding max_active_query_rows_per_lineage (4 + 3 = 7 > 6) raises RuntimeError
    with pytest.raises(RuntimeError):
        oracle.query(dom0, np.zeros((3, 3), dtype=float))

    # Valid 2-row second call reaches 6/6 rows and 2/2 calls
    oracle.query(dom0, np.zeros((2, 3), dtype=float))
    assert q_led.active_query_calls == 2 and q_led.active_query_rows == 6
    with pytest.raises(RuntimeError):
        oracle.query(dom0, np.zeros((1, 3), dtype=float))

    # Verify 4-shot predictive utility vs certified closure floor n_target >= max(k_free + 2, 4)
    tree_std = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package)
    for ev in w.public_stream()[:6]:
        tree_std.process_event(ev)
    a2_dom = w.private_metadata["a2_domain"]
    a3_dom = w.private_metadata["a3_domain"]
    det_a2 = tree_std.predict_domain_detailed(a2_dom, ("x0", "x1", "x2"), np.zeros((2, 3)))
    det_a3 = tree_std.predict_domain_detailed(a3_dom, ("x0", "x1", "x2"), np.zeros((2, 3)))
    assert det_a2["status"] == "valid"
    assert det_a3["status"] == "valid"
    # If A2 used 3-DOF gauge on 4 points, certified_closure MUST be False (4 < 3 + 2 = 5)!
    a2_node = tree_std.theory_nodes[tree_std.active_domain_node_ids[a2_dom][-1]]
    if len(a2_node.local_param_names) >= 3:
        assert det_a2["certified_closure"] is False
    # On 5-point A3, 5 >= max(3 + 2, 4) = 5 permits certified closure when no proposer search was invoked
    a3_node = tree_std.theory_nodes[tree_std.active_domain_node_ids[a3_dom][-1]]
    if len(a3_node.local_param_names) <= 3 and a3_node.concept_id is not None:
        assert isinstance(det_a3["certified_closure"], bool)


# =====================================================================
# (9) End-to-End 1-Lineage Functional Smoke Check (All 5 Arms + Mode A/B)
# =====================================================================
def test_g0_end_to_end_single_lineage_smoke_all_arms() -> None:
    """Verify all 4 primary arms + RigidTopDown_Tree complete a 12-event stream with zero contract errors."""
    w = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")

    arms = {
        "U5_Tree_WithPrior": U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package),
        "U5_Tree_NoPrior": U5TreeEngine(arm="U5_Tree_NoPrior"),
        "AdaptiveFlat_WithPrior": AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w.prior_package),
        "AdaptiveFlat_NoPrior": AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior"),
        "RigidTopDown_Tree": U5TreeEngine(arm="RigidTopDown_Tree", prior_pkg=w.prior_package),
    }
    assert set(U5_PRIMARY_ARMS).issubset(set(arms.keys()))

    for ev in w.public_stream():
        for arm_name, eng in arms.items():
            eng.process_event(ev)
            for pr in w.sealed_event_probes[ev.event_idx]:
                det = eng.predict_sealed_probe(pr)
                assert det["status"] in {"valid", "abstained"}, f"Contract error on {arm_name}: {det}"
                if det["status"] == "valid":
                    u = compute_bounded_utility(
                        float(np.sqrt(np.mean((det["predictions"] - pr.y_clean) ** 2))),
                        pr.tolerance,
                    )
                    assert 0.0 <= u <= 1.0

    tp = arms["U5_Tree_WithPrior"]
    assert isinstance(tp, U5TreeEngine)
    assert tp.sibling_b_noninterference_violations == 0
    assert tp.noninterference_audit_count > 0

    for eng in arms.values():
        assert len(eng.event_ledgers) == 12
        eng.ledger.assert_invariants(DEFAULT_U5_BUDGET, per_event=False)
        for ev_led in eng.event_ledgers:
            ev_led.assert_invariants(DEFAULT_U5_BUDGET, per_event=True)

    # Also verify Mode A (`build_common_candidate_bank`) feeds identically to Tree and Flat charging bank work
    ev1 = w.public_events[0]
    obs1 = coerce_to_world_observation(ev1.batches[0], 0)
    bank_led = U5ResourceLedger()
    common_bank = build_common_candidate_bank([obs1], w.prior_package, ledger=bank_led)
    assert bank_led.solve_count > 0 and len(common_bank.candidates) > 0

    tree_ma = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=w.prior_package, eval_mode="mode_a_common_candidate")
    flat_ma = AdaptiveFlatEngine(arm="AdaptiveFlat_WithPrior", prior_pkg=w.prior_package, eval_mode="mode_a_common_candidate")
    tree_ma.process_event(ev1, common_banks_by_batch=[common_bank], common_bank_ledger=bank_led)
    flat_ma.process_event(ev1, common_banks_by_batch=[common_bank], common_bank_ledger=bank_led)
    assert tree_ma.ledger.solve_count >= bank_led.solve_count
    assert flat_ma.ledger.solve_count >= bank_led.solve_count
