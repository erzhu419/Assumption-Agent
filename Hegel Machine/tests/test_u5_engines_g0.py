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

from copy import deepcopy
from dataclasses import asdict, replace
import json
import re
from pathlib import Path
import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation
from hegel_machine.u5.u5_adaptive_flat import (
    AdaptiveFlatEngine,
    authorize_prior_candidate,
    branch_prior_key,
    closure_authorized,
    registry_record_promotion,
)
from hegel_machine.u5.u5_benchmark_worlds import (
    U5PublicDomainBatch,
    U5PublicEvent,
    U5PublicProbeInput,
    U5SealedProbe,
    assert_public_stream_clean,
    build_u5_lineage_world,
    compute_bounded_utility,
)
from hegel_machine.u5.u5_coding_and_eb import (
    decode_model_state,
    encode_model_state,
    huber_bin_nll_bits,
    model_code_length_bits,
)
from hegel_machine.u5.u5_manifest import (
    DEFAULT_U5_BUDGET,
    NOISE_SCALE_TO_TOL_RATIO,
    PriorHeritagePackage,
    PriorRelationIR,
    PriorTemplateIR,
    U5_PRIMARY_ARMS,
    U5BudgetConfig,
    U5ResourceLedger,
)
from hegel_machine.u5.u5_prior_quarantine import PriorInstanceKey, compute_scope_guard_digest
from hegel_machine.u5.u5_shared_proposer import (
    ProposerResult,
    U5ProposerProtocolError,
    _build_candidate_spec,
    build_canonical_active_model_ir,
    build_common_candidate_bank,
    combine_additive_terms,
    deterministic_assessment_split,
    enumerate_generic_grammar_skeletons,
    evaluate_grammar_ast,
    make_binary,
    make_const,
    make_macro_call,
    make_param,
    make_unary,
    make_var,
    predict_decoded_domain,
    propose,
    validate_public_prefix_zero_leakage,
    verify_u5_grammar_representability,
)
from hegel_machine.u5.u5_tree_engine import (
    ConceptNode,
    TheoryNode,
    U5TreeEngine,
    WormholeEdge,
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
@pytest.mark.parametrize("cls,arm", [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_engine_rejects_sealed_inputs_and_exposes_only_metered_queries(cls, arm) -> None:
    from hegel_machine.u5.u5_benchmark_worlds import _stateless_noise

    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    budget = replace(DEFAULT_U5_BUDGET, max_active_queries_per_lineage=2, max_active_query_rows_per_lineage=5)
    oracle_ledger = U5ResourceLedger()
    engine = cls(arm=arm, prior_pkg=world.prior_package, budget=budget,
                 oracle=world.make_active_query_oracle(oracle_ledger, budget))
    probe = world.sealed_event_probes[4][0]
    assert not hasattr(engine, "predict_sealed_probe")
    with pytest.raises(TypeError, match="U5PublicProbeInput"):
        engine.predict_public_probe(probe)

    class InputWithTruth(U5PublicProbeInput):
        y_clean = probe.y_clean

    with pytest.raises(TypeError, match="U5PublicProbeInput"):
        engine.predict_public_probe(InputWithTruth(probe.domain_id, probe.x_probe))

    oracle = engine.oracle
    for field in ("_physics", "physics", "_ledger", "_budget", "_noise_std", "_tolerance", "_call_seq", "__dict__"):
        assert not hasattr(oracle, field)
    with pytest.raises(TypeError):
        vars(oracle)

    dom, x = probe.domain_id, probe.x_probe
    with pytest.raises(ValueError, match="max_points_per_query_call"):
        oracle.query(dom, x[:5])
    assert (oracle.remaining_calls, oracle.remaining_rows) == (2, 5)
    y, ids = oracle.query(dom, x[:4])
    assert ids == tuple(f"aq_{dom}_c0_r{i}" for i in range(4))
    noise = [
        _stateless_noise(world.seed, world.physics.public_domain_to_slot[dom], i, row,
                         NOISE_SCALE_TO_TOL_RATIO * probe.tolerance, tag="active_query")
        for i, row in enumerate(x[:4])
    ]
    np.testing.assert_array_equal(y, probe.y_clean[:4] + noise)
    assert np.all(y != probe.y_clean[:4])
    assert (oracle_ledger.active_query_calls, oracle_ledger.active_query_rows) == (1, 4)
    with pytest.raises(RuntimeError, match="row budget exhausted"):
        oracle.query(dom, x[:2])
    assert (oracle.remaining_calls, oracle.remaining_rows) == (1, 1)
    oracle.query(dom, x[:1])
    with pytest.raises(RuntimeError, match="call budget exhausted"):
        oracle.query(dom, x[:1])
    assert (oracle.remaining_calls, oracle.remaining_rows) == (0, 0)
    assert (oracle_ledger.active_query_calls, oracle_ledger.active_query_rows) == (2, 5)


@pytest.mark.parametrize("cls,arm", [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_runner_passes_only_public_inputs_for_every_event_probe(monkeypatch, cls, arm) -> None:
    from hegel_machine.u5.u5_runner import run_single_lineage_arm

    world = build_u5_lineage_world(suite="dev", lineage_idx=3, regime="P2_OutdatedPartialPrior")
    expected = []
    for event in world.public_events:
        probes = world.sealed_event_probes[event.event_idx]
        if world.event_roles[event.event_idx] == "E04_A1_high_retro":
            protected = next(p for p in probes if p.probe_name == "B1_protected_full")
            expected.extend([(protected.domain_id, protected.x_probe.tobytes())] * 2)
        expected.extend((p.domain_id, p.x_probe.tobytes()) for p in probes)

    predict = cls.predict_public_probe
    seen = []

    def spy(self, probe):
        assert type(probe) is U5PublicProbeInput and not hasattr(probe, "y_clean")
        seen.append((probe.domain_id, probe.x_probe.tobytes()))
        return predict(self, probe)

    monkeypatch.setattr(cls, "predict_public_probe", spy)
    result = run_single_lineage_arm(world, arm)
    assert result["engine_contract_errors"] == 0 and len(result["event_traces"]) == 12
    assert seen == expected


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
                _ = e2.predict_public_probe(pr.to_public_input())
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
            dt_e = tree_emp.predict_public_probe(pr.to_public_input())
            dt_n = tree_nop.predict_public_probe(pr.to_public_input())
            df_e = flat_emp.predict_public_probe(pr.to_public_input())
            df_n = flat_nop.predict_public_probe(pr.to_public_input())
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
    det_t = tree.predict_public_probe(pr0.to_public_input())
    det_f = flat.predict_public_probe(pr0.to_public_input())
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


def test_g0_frozen_prior_packages_reach_live_proposer() -> None:
    from hegel_machine.u5.u5_benchmark_worlds import verify_u5_prior_package_reachability

    receipt = verify_u5_prior_package_reachability()
    assert receipt["passed"], receipt
    regimes = receipt["regimes"]
    assert set(regimes) == {
        "P1_ValidAbstractPrior", "P2_OutdatedPartialPrior", "P3_AdversarialGarbagePrior", "P4_PairedContamination",
    }
    assert [stats["direct_template_count"] for stats in regimes.values()] == [6, 2, 3, 2]
    assert [stats["composed_modifier_count"] for stats in regimes.values()] == [3, 0, 3, 0]
    p1_depths = regimes["P1_ValidAbstractPrior"]["template_term_depths"]
    assert p1_depths["tpl_quad_hinge_modifier_v2"] == 4
    assert p1_depths["tpl_local_exc_modifier_v2"] == 4
    assert p1_depths["tpl_damped_wave_family_v2"] == 4


def test_signed_prior_templates_use_bound_covariate_for_initialization() -> None:
    from hegel_machine.u5.u5_shared_proposer import (
        expression_to_grammar_ast,
        extract_quantile_thresholds,
        normalize_ast_tuple,
    )

    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    features = ("f0", "f1", "f2")
    u = np.linspace(0.1, 2.5, 16)
    x_mat = np.column_stack((u, -2.0 - np.square(u), np.cos(u)))
    direct = {
        c.template_id: c for c in enumerate_generic_grammar_skeletons(
            "d_01", features, x_mat, u, prior_ir=world.prior_package,
        ) if c.proposal_source == "prior_template"
    }
    for template in world.prior_package.templates:
        if template.version != 2:
            continue
        assert expression_to_grammar_ast(template.expression, template.input_roles, template.parameter_names) == (
            normalize_ast_tuple(template.body_ast, template.input_roles, template.parameter_names)
        )
    for template_id, role in (("tpl_quad_hinge_modifier", "x0"), ("tpl_local_exc_modifier", "x1")):
        proposal = direct[template_id]
        shift_col = features.index(proposal.role_map[role])
        assert proposal.param_init["p1"] == -extract_quantile_thresholds(x_mat[:, shift_col], (0.5,))[0]
    assert direct["tpl_damped_wave_family"].param_init["p2"] < 0.0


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
                det = eng.predict_public_probe(pr.to_public_input())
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


@pytest.mark.parametrize("regime", ("P1_ValidAbstractPrior", "P2_OutdatedPartialPrior", "P3_AdversarialGarbagePrior", "P4_PairedContamination"))
def test_proposer_payload_keeps_only_public_prior_and_neutral_evidence(regime):
    world = build_u5_lineage_world(suite="dev", lineage_idx=3, regime=regime)
    pkg = world.prior_package
    assert_public_stream_clean(world)
    observations = [
        coerce_to_world_observation(batch, event.event_idx)
        for event in world.public_stream()
        for batch in event.batches
    ]
    validate_public_prefix_zero_leakage(observations, None, pkg)
    payload = json.dumps([asdict(pkg), [obs.to_dict() for obs in observations]]).lower()
    for hidden in (regime.lower(), str(world.seed), "u5_prior_dev", "var_perm", "e12_a1", "e12_b1", "decoy", "false_analogy"):
        assert hidden not in payload
    assert re.fullmatch(r"[0-9a-f]{64}", pkg.package_id)
    assert all(relation.role_permutation == (0, 1) for relation in pkg.relations)
    terminal_ids = [eid for obs in observations if obs.step_index == 12 for eid in obs.observable_context["row_evidence_ids"]]
    assert terminal_ids == [f"ev_12_{idx}" for idx in range(24)]

    bad_template = replace(pkg.templates[0], metadata={"generator_seed": world.seed})
    with pytest.raises(U5ProposerProtocolError, match="generator_seed"):
        validate_public_prefix_zero_leakage(observations, None, replace(pkg, templates=(bad_template,)))
    with pytest.raises(U5ProposerProtocolError, match="lineage metadata"):
        validate_public_prefix_zero_leakage(observations, None, replace(pkg, package_id="u5_prior_dev_03"))
    bad_obs = replace(observations[0], observable_context={"row_evidence_ids": ["ev_e12_a1_d_01_r0"]})
    with pytest.raises(U5ProposerProtocolError, match="private generator slot"):
        validate_public_prefix_zero_leakage([bad_obs], None, pkg)


def _indexed_batch(step=1, *, y=None):
    x = tuple((float(i + 1), float(i % 3 - 1)) for i in range(16))
    return WorldObservation(
        f"sample_{step}", step, "d_01", ("x0", "x1"), x,
        tuple(1.0 for _ in x) if y is None else tuple(y), 0.12,
        observable_context={"row_evidence_ids": [f"ev_{step}_{i}" for i in range(len(x))]},
    )


def test_mode_a_bank_and_split_ignore_assessment_responses():
    obs = _indexed_batch()
    train, x_assess, _ = deterministic_assessment_split(obs)
    y_bad = [1.0 if row in train.x_rows else 1000.0 for row in obs.x_rows]
    perturbed = replace(obs, y_values=tuple(y_bad))
    train_bad, x_assess_bad, y_assess_bad = deterministic_assessment_split(perturbed)
    assert train == train_bad
    np.testing.assert_array_equal(x_assess, x_assess_bad)
    np.testing.assert_array_equal(y_assess_bad, [1000.0] * 4)
    assert len(train.observable_context["row_evidence_ids"]) == 12

    base_ledger, changed_ledger = U5ResourceLedger(), U5ResourceLedger()
    base_bank = build_common_candidate_bank([obs], None, ledger=base_ledger)
    changed_bank = build_common_candidate_bank([perturbed], None, ledger=changed_ledger)
    assert base_bank.candidates and base_bank == changed_bank
    assert base_ledger.solve_count == changed_ledger.solve_count
    assert base_ledger.candidate_eval_count == changed_ledger.candidate_eval_count


def test_fresh_fragment_limit_counts_undeclared_ast_coordinates():
    fragment = combine_additive_terms([
        make_binary("mul", make_param(f"p{i}"), make_param(f"p{i + 1}")) for i in range(0, 6, 2)
    ] + [make_param("p6")])
    with pytest.raises(U5ProposerProtocolError, match="New fragment param count 7"):
        _build_candidate_spec(
            candidate_id="seven", proposal_source="grammar_fresh", domain="d_01",
            feature_names=("x0", "x1"), role_map={}, fragment_ast=fragment, shared_defs={},
            new_param_names=(),
        )


def _donor_concept(*, template_id=None, template_version=None):
    ast = make_binary("mul", make_param("p"), make_var("v0"))
    return ConceptNode(
        concept_id="donor", version=1, status="active", limiting_case_of=None, template_id=template_id,
        input_roles=("v0", "v1"), body_ast=ast, expression="p*v0",
        param_names=("p",), params={"p": 1.0}, param_bounds={"p": (-5.0, 5.0)},
        prior_mean={"p": 1.0}, prior_precision_sqrt=np.eye(1),
        provenance_evidence_ids={"ancestor", "immediate_source"}, anchor_domain="d_source",
        verified_non_prior=template_id is None, template_version=template_version,
    )


def test_shared_wire_executes_gauge_role_residual_and_precedence():
    concept = _donor_concept()
    gauge = make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var("x1")))
    residual = make_binary("mul", make_param("r"), make_var("x0"))
    body = combine_additive_terms([
        make_binary("mul", make_param("loc_a"), make_binary("mul", make_param("p"), gauge)),
        residual,
        make_param("loc_c"),
    ])
    first = {
        "role_map": {"v0": "x1", "v1": "x0"}, "expanded_ast": body,
        "local_residual_ast": residual, "shared_id": "donor",
        "params": {"loc_s": 0.9, "loc_a": 2.0, "loc_c": -0.25, "r": 0.4, "p": 1.25},
        "scope_guard": ({"field": "x0", "op": ">=", "value": 1.0},),
    }
    second = {
        "expanded_ast": make_var("x0"), "params": {},
        "scope_guard": ({"field": "x0", "op": "<=", "value": 2.0},),
    }
    shared = {"donor": concept.to_shared_def_dict()}
    domain = {"feature_names": ("x0", "x1"), "branches": [first, second]}
    x = np.array([[1.0, 5.0], [2.0, 2.0], [3.0, 4.0]])
    env = dict(zip(domain["feature_names"], x.T))
    expected = evaluate_grammar_ast(body, env, first["params"], n_rows=len(x))

    def decode(branches):
        ir = build_canonical_active_model_ir(shared, {"d_01": {**domain, "branches": branches}})
        stream = encode_model_state(ir, None)
        return stream, decode_model_state(stream, None)

    stream, decoded = decode([first, second])
    assert decoded["domain_bindings"][0]["local_ast"] is not None
    assert decoded["domain_bindings"][0]["role_perm"] == (1, 0)
    assert decoded["domain_bindings"][0]["shared_param_overrides"] == ((0, 1.25),)
    np.testing.assert_array_equal(predict_decoded_domain(decoded, 0, x, None), [1.0, 2.0, expected[-1]])
    reversed_stream, reversed_model = decode([second, first])
    assert reversed_stream != stream
    np.testing.assert_array_equal(predict_decoded_domain(reversed_model, 0, x, None), expected)
    gauge_stream, gauge_model = decode([{**first, "params": {**first["params"], "loc_s": 1.2}}, second])
    assert gauge_stream != stream
    assert predict_decoded_domain(gauge_model, 0, x, None)[-1] != expected[-1]


def _constant_prior_fixture():
    template = PriorTemplateIR(
        "tpl_constant", 2, ("v0", "v1"), ("param", "p"), "p", ("p",), {"p": (-5.0, 5.0)}
    )
    old = replace(template, version=1, body_ast=("var", "v0"), expression="v0")
    pkg = PriorHeritagePackage("fixture", "unlabeled", (old, template), ())
    candidate = _build_candidate_spec(
        candidate_id="constant_v2", proposal_source="prior_template", domain="d_01",
        feature_names=("x0", "x1"), role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=make_param("p"), shared_defs={}, template_id=template.template_id,
        template_version=template.version, new_param_names=("p",), param_bounds=template.parameter_bounds,
    )
    return pkg, replace(candidate, fitted_params={"p": 1.0}, train_rmse=0.0)


def test_proposer_exact_version_retirement_keeps_other_version_available():
    pkg, _ = _constant_prior_fixture()
    obs = _indexed_batch()
    candidates = enumerate_generic_grammar_skeletons(
        obs.domain, obs.feature_names, np.asarray(obs.x_rows), np.asarray(obs.y_values),
        neutral_state={"retired_template_keys": [("tpl_constant", 1)]}, prior_ir=pkg,
    )
    proposals = [c for c in candidates if c.template_id == "tpl_constant"]
    assert len(proposals) == 1
    assert proposals[0].template_version == 2
    assert proposals[0].expanded_ast == make_param("p")


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_prior_incumbent_requires_assessment_on_exact_live_version(engine_cls, arm):
    pkg, candidate = _constant_prior_fixture()
    obs = _indexed_batch()
    bank = ProposerResult(obs.domain, obs.feature_names, (candidate,), False, None)
    train, _, _ = deterministic_assessment_split(obs)
    corrupted = replace(obs, y_values=tuple(1.0 if row in train.x_rows else 5.0 for row in obs.x_rows))
    failed = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_a_common_candidate")
    failed.step(corrupted, common_bank=bank)
    assert not failed.active_domains()

    supported = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_a_common_candidate")
    supported.step(obs, common_bank=bank)
    det = supported.predict_domain_detailed(obs.domain, obs.feature_names, [(1.0, 3.0)])
    assert det["status"] == "valid"
    key = PriorInstanceKey(candidate.template_id, 2, compute_scope_guard_digest(None), obs.domain)
    assert supported.prior_registry.has_closure_authority(key)
    assert not supported.prior_registry.has_incumbent_authority(replace(key, version=1))


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_NoPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior"),
])
def test_incumbent_cache_decision_ignores_assessment_rows(engine_cls, arm):
    _, cand = _constant_prior_fixture()
    obs1, obs2 = _indexed_batch(), _indexed_batch(2)
    cand = replace(cand, template_id=None, template_version=None, proposal_source="grammar_fresh")
    bank = ProposerResult(obs1.domain, obs1.feature_names, (cand,), False, None)
    engines = [engine_cls(arm=arm, eval_mode="mode_a_common_candidate") for _ in range(2)]
    for engine in engines:
        engine.step(obs1, common_bank=bank)
        assert obs1.domain in engine.active_domains()

    train2, _, _ = deterministic_assessment_split(obs2)
    mutated = replace(obs2, y_values=tuple(1.0 if row in train2.x_rows else 50.0 for row in obs2.x_rows))
    retained = [engine.step(obs) for engine, obs in zip(engines, (obs2, mutated))]
    for result in retained:
        for timing_field in ("cpu_ms", "wall_ms_total"):
            result["ledger"].pop(timing_field)
    assert retained[0] == retained[1]
    assert retained[0]["action"] == "cache_reuse"


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_NoPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior"),
])
def test_exhausted_proposal_abstains_without_scoring_fresh_model(engine_cls, arm, monkeypatch):
    obs = _indexed_batch()
    budget = replace(DEFAULT_U5_BUDGET, max_candidate_evals_per_event=1, max_nfev_per_solve=200)
    engine = engine_cls(arm=arm, budget=budget)

    def unexpected_score(*args, **kwargs):
        pytest.fail("An exhausted proposal triggered an additional full-MDL score")

    monkeypatch.setattr(engine, "_score_candidate_full_mdl", unexpected_score)
    result = engine.step(obs)
    assert result["action"] == "abstain"
    assert result["budget_exhausted"]
    assert engine.ledger.candidate_eval_count <= 1
    assert engine.active_domains() == ()


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_NoPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior"),
])
def test_exhaustion_keeps_valid_incumbent_without_scoring_replacement(engine_cls, arm, monkeypatch):
    _, candidate = _constant_prior_fixture()
    candidate = replace(candidate, template_id=None, template_version=None, proposal_source="grammar_fresh")
    obs = _indexed_batch()
    bank = ProposerResult(obs.domain, obs.feature_names, (candidate,), False, None)
    engine = engine_cls(arm=arm, eval_mode="mode_a_common_candidate")
    engine.step(obs, common_bank=bank)
    original = encode_model_state(engine.to_canonical_model_ir(), None)
    engine.budget = replace(DEFAULT_U5_BUDGET, max_candidate_evals_per_event=1)

    def unexpected_score(*args, **kwargs):
        pytest.fail("The exhausted evaluation budget allowed another full-MDL score")

    monkeypatch.setattr(engine, "_score_candidate_full_mdl", unexpected_score)
    result = engine.step(_indexed_batch(2, y=[5.0] * 16))
    assert result["action"] == "incumbent_keep"
    assert result["budget_exhausted"]
    assert result["ledger"]["candidate_eval_count"] == 1
    assert encode_model_state(engine.to_canonical_model_ir(), None) == original


def _install_donor(engine, donor):
    if isinstance(engine, U5TreeEngine):
        engine.concepts[donor.concept_id] = donor
    else:
        engine.shared_models[donor.concept_id] = donor.to_shared_def_dict()


def _upgrade_candidate(donor, kind):
    roles = donor.input_roles
    defs = {donor.concept_id: (roles, donor.body_ast)}
    added = make_binary("mul", make_param("q"), make_var("v1"))
    if kind == "residual":
        core_args = (
            make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var("v0"))),
            make_var("v1"),
        )
        fragment = combine_additive_terms([
            make_binary("mul", make_param("loc_a"), make_macro_call(donor.concept_id, *core_args)),
            added, make_param("loc_c"),
        ])
        params = {"p": 1.0, "q": 2.0, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0}
        concept_fields = {}
    else:
        fragment = make_binary("add", donor.body_ast, added)
        params = {"p": 1.0, "q": 2.0}
        concept_fields = {
            "proposed_concept_id": "donor_upgrade",
            "proposed_concept_roles": roles,
            "proposed_concept_ast": fragment,
            "proposed_concept_params": ("p", "q"),
        }
    candidate = _build_candidate_spec(
        candidate_id=kind, proposal_source="residual_extension", domain="d_01",
        feature_names=("x0", "x1"), role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=fragment, shared_defs=defs, shared_id=donor.concept_id,
        template_id=donor.template_id, template_version=donor.template_version,
        shared_param_names=("p",), param_bounds={name: (-5.0, 5.0) for name in params},
        **concept_fields,
    )
    return replace(candidate, fitted_params=params, train_rmse=0.0)


def test_flat_materializes_and_charges_true_shared_residual_like_tree():
    donor = _donor_concept()
    flat, tree = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior"), U5TreeEngine(arm="U5_Tree_NoPrior")
    for engine in (flat, tree):
        _install_donor(engine, donor)
        engine.domain_first_seen_order["d_01"] = 0
    candidate = _upgrade_candidate(donor, "residual")
    x = np.asarray(_indexed_batch().x_rows)
    y = x[:, 0] + 2.0 * x[:, 1]
    target_ids = frozenset({"target"})
    fl = flat._materialize_proposer_candidate("d_01", candidate, x, y, 0.024, target_ids, U5ResourceLedger())
    tr = tree._materialize_proposer_candidate("d_01", candidate, x, y, 0.024, target_ids, U5ResourceLedger(), None)
    assert fl["branch"]["local_residual_ast"] == tr["branches"][0]["local_residual_ast"] == (
        "mul", ("param", "q"), ("var", "x1"),
    )
    assert fl["rmse"] == tr["rmse"] == 0.0
    assert fl["model_bits"] == tr["model_bits"]
    ir = flat._candidate_model_ir("d_01", fl["branch"])
    decoded = decode_model_state(encode_model_state(ir, None), None)
    assert decoded["domain_bindings"][0]["local_ast"] is not None
    np.testing.assert_array_equal(predict_decoded_domain(decoded, 0, x, None), y)


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_upgraded_donor_keeps_transitive_registry_and_live_provenance(engine_cls, arm):
    donor = _donor_concept(template_id="tpl_linear", template_version=2)
    template = PriorTemplateIR(
        "tpl_linear", 2, donor.input_roles, donor.body_ast, donor.expression, donor.param_names, donor.param_bounds,
    )
    pkg = PriorHeritagePackage("fixture", "unlabeled", (template,), ())
    engine = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_a_common_candidate")
    guard = compute_scope_guard_digest(None)
    donor.prior_key = PriorInstanceKey("tpl_linear", 2, guard, "d_source")
    registry_record_promotion(
        engine.prior_registry, template_id="tpl_linear", template_version=2, guard_digest=guard,
        domain="d_source", evidence_ids=("source_assessment",), frozen_params=donor.params,
        assessed_n=4, assessment_rmse=0.0, tolerance=0.12, n_target=8, k_free=1,
        provenance_ids=frozenset(donor.provenance_evidence_ids),
        posterior_mean=(1.0,), posterior_prec_sqrt=np.eye(1),
    )
    donor.prior_receipt_sha256 = engine.prior_registry.get_instance(donor.prior_key).assessment_receipt.evidence_receipt_sha256
    _install_donor(engine, donor)
    candidate = _upgrade_candidate(donor, "upgrade")
    x = np.asarray(_indexed_batch().x_rows)
    obs = _indexed_batch(y=x[:, 0] + 2.0 * x[:, 1])
    bank = ProposerResult(obs.domain, obs.feature_names, (candidate,), False, None)
    engine.step(obs, common_bank=bank)
    key = PriorInstanceKey("tpl_linear", 2, guard, obs.domain)
    record = engine.prior_registry.get_instance(key)
    assert engine.prior_registry.has_donor_authority(key)
    expected = donor.provenance_evidence_ids | {obs.evidence_id}
    assert expected <= set(record.source_provenance_ids)
    if isinstance(engine, U5TreeEngine):
        upgraded = next(c for c in engine.concepts.values() if c.concept_id != donor.concept_id)
        assert expected <= upgraded.provenance_evidence_ids
        transfer = engine._try_concept_and_limiting_transfer
    else:
        upgraded = next(s for sid, s in engine.shared_models.items() if sid != donor.concept_id)
        assert expected <= set(upgraded["provenance_evidence_ids"])
        transfer = engine._try_shared_and_archived_transfer
    ledger = U5ResourceLedger()
    assert transfer("d_03", obs.feature_names, x, np.asarray(obs.y_values), 0.12, 0.024,
                    frozenset({"ancestor"}), ledger) == []
    assert ledger.solve_count == ledger.candidate_eval_count == 0


@pytest.mark.parametrize(("engine_cls", "arm", "module"), [
    (U5TreeEngine, "U5_Tree_WithPrior", "u5_tree_engine"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior", "u5_adaptive_flat"),
])
def test_live_gauge_and_eb_preserve_relation_and_require_donor_authority(engine_cls, arm, module, monkeypatch):
    donor = _donor_concept(template_id="tpl_linear", template_version=2)
    template = PriorTemplateIR(
        "tpl_linear", 2, donor.input_roles, donor.body_ast, donor.expression, donor.param_names, donor.param_bounds,
    )
    relation = PriorRelationIR("rel_01", "tpl_linear", "tpl_linear", "d_01", "affine_gauge")
    engine = engine_cls(arm=arm, prior_pkg=PriorHeritagePackage("fixture", "unlabeled", (template,), (relation,)))
    obs = _indexed_batch()
    engine.domain_first_seen_order[obs.domain] = 0
    x = np.asarray(obs.x_rows)
    guard = compute_scope_guard_digest(None)
    donor.prior_key = PriorInstanceKey("tpl_linear", 2, guard, "d_source")
    _install_donor(engine, donor)
    transfer = (engine._try_concept_and_limiting_transfer if isinstance(engine, U5TreeEngine)
                else engine._try_shared_and_archived_transfer)

    def run_transfers():
        ledger = U5ResourceLedger()
        results = transfer(obs.domain, obs.feature_names, x, x[:, 0], 0.12, 0.024, frozenset({"target"}), ledger)
        return results, ledger

    rejected, ledger = run_transfers()
    assert rejected == [] and ledger.solve_count == 0
    registry_record_promotion(
        engine.prior_registry, template_id="tpl_linear", template_version=2, guard_digest=guard,
        domain="d_source", evidence_ids=("source_assessment",), frozen_params=donor.params,
        assessed_n=4, assessment_rmse=0.0, tolerance=0.12, n_target=8, k_free=1,
        provenance_ids=frozenset(donor.provenance_evidence_ids),
        posterior_mean=(1.0,), posterior_prec_sqrt=np.eye(1),
    )
    donor.prior_receipt_sha256 = engine.prior_registry.get_instance(donor.prior_key).assessment_receipt.evidence_receipt_sha256
    _install_donor(engine, replace(donor, template_version=1))
    mismatched, ledger = run_transfers()
    assert mismatched == [] and ledger.solve_count == 0
    _install_donor(engine, donor)
    monkeypatch.setattr(
        f"hegel_machine.u5.{module}.run_eb_rho_selection",
        lambda **_: (0.5, {"p": 1.0, "loc_a": 1.0, "loc_c": 0.0}, True),
    )
    results, _ = run_transfers()
    assert results
    gauge_results, eb_results = [], []
    for result in results:
        if isinstance(engine, U5TreeEngine):
            branch = result["branches"][0]
            ir = engine._candidate_model_ir(obs.domain, result["branches"])
        else:
            branch = result["branch"]
            ir = engine._candidate_model_ir(obs.domain, branch)
        assert branch["relation_id"] == relation.relation_id
        assert branch_prior_key(branch, obs.domain, obs.feature_names).version == 2
        assert result["model_bits"] == model_code_length_bits(ir, engine.effective_prior_pkg)
        (gauge_results if branch["shared_id"] else eb_results).append(branch)
    assert gauge_results and eb_results
    assert eb_results[0]["rho_value"] == 0.5


def test_flat_validates_and_restores_an_archived_domain_on_return():
    flat = AdaptiveFlatEngine(arm="AdaptiveFlat_NoPrior")
    obs = _indexed_batch()

    def model(value):
        return {
            "domain": obs.domain, "feature_names": obs.feature_names, "version": 1,
            "expanded_ast": make_param("p"), "expanded_param_names": ("p",), "params": {"p": value},
        }

    flat.domain_first_seen_order[obs.domain] = 0
    flat.domain_models[obs.domain] = model(7.0)
    flat.archived_models.extend([
        {"kind": "domain", **model(1.0)},
        {"kind": "domain", **model(3.0)},
    ])
    result = flat.step(obs)
    assert result["action"] == "archived_reemergence_reuse"
    assert result["ledger"]["retrieval_count"] == result["ledger"]["verify_count"] == 2
    assert result["ledger"]["solve_count"] == 0
    det = flat.predict_domain_detailed(obs.domain, obs.feature_names, obs.x_rows)
    np.testing.assert_array_equal(det["predictions"], obs.y_values)


def test_event4_sibling_upgrade_preserves_public_gauge_coordinates() -> None:
    tree = U5TreeEngine(arm="U5_Tree_NoPrior")
    source, sibling = "d_01", "d_02"
    features = ("distractor", "driver")
    roles = ("v0", "v1")
    role_map = dict(zip(roles, reversed(features)))
    tree.domain_first_seen_order = {source: 0, sibling: 1}
    shared_x = make_var("v0")
    old = ConceptNode(
        concept_id="c_base", version=1, status="limiting_case", limiting_case_of=None,
        template_id=None, input_roles=roles, body_ast=shared_x, expression="v0",
        param_names=(), params={}, param_bounds={}, prior_mean={}, prior_precision_sqrt=None,
        provenance_evidence_ids={"ev_1_0"}, anchor_domain=source,
        dependent_domain_ids={source, sibling}, verified_non_prior=True,
    )
    hinge = make_unary("square", make_unary(
        "pos_part", make_binary("add", shared_x, make_param("threshold")),
    ))
    new_shape_parameters = {"linear": 0.75, "threshold": -2.0, "gain": 0.8}
    upgraded = replace(
        old, concept_id="c_upgrade", status="active", limiting_case_of=old.concept_id,
        body_ast=make_binary("add", make_binary("mul", make_param("linear"), shared_x),
                             make_binary("mul", make_param("gain"), hinge)),
        param_names=tuple(new_shape_parameters), params=new_shape_parameters,
        param_bounds={"linear": (0.0, 2.0), "threshold": (-4.0, -0.5), "gain": (-4.0, 4.0)},
        prior_mean=new_shape_parameters.copy(),
        provenance_evidence_ids={"ev_1_0", "ev_4_0"}, dependent_domain_ids={source},
    )
    tree.concepts.update({old.concept_id: old, upgraded.concept_id: upgraded})
    gauge = {"loc_s": 1.5, "loc_a": 2.0, "loc_c": -0.4}
    scaled_x = make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var("driver")))
    old_ast = make_binary("add", make_binary("mul", make_param("loc_a"), scaled_x), make_param("loc_c"))
    incumbent = TheoryNode(
        node_id="tn_sibling", domain=sibling, feature_names=features, version=1, status="active",
        parent_node_ids=(), child_node_ids=[], limiting_case_of=None, scope_guard=(),
        concept_id=old.concept_id, template_id=None, relation_id=None, wormhole_id="wh_public",
        role_map=role_map.copy(), fragment_ast=old_ast, expanded_ast=old_ast, local_residual_ast=None,
        expression="old gauge", expanded_expression="old gauge", local_param_names=tuple(gauge),
        expanded_param_names=tuple(gauge), params=gauge.copy(),
        param_bounds={"loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
    )
    tree.theory_nodes[incumbent.node_id] = incumbent
    tree.active_domain_node_ids[sibling] = [incumbent.node_id]
    edge = WormholeEdge(
        "wh_public", source, sibling, old.concept_id, None, "affine_gauge", role_map.copy(), gauge.copy()
    )
    tree.wormholes[edge.wormhole_id] = edge
    x_low = np.column_stack([np.linspace(4.0, 20.0, 20) ** 1.2, np.linspace(0.1, 0.8, 20)])
    y_low = gauge["loc_a"] * gauge["loc_s"] * x_low[:, 1] + gauge["loc_c"]
    observation = WorldObservation(
        "ev_2_0", 2, sibling, features, tuple(map(tuple, x_low)), tuple(y_low), 0.003
    )
    train, _, _ = deterministic_assessment_split(observation)
    tree.domain_train_observations[sibling] = [train]
    tree.domain_observations[sibling] = [observation]
    ledger = U5ResourceLedger()
    source_roles = {"v0": "source_driver", "v1": "source_aux"}
    old_source = {"role_map": source_roles, "params": {"loc_s": 1.2, "loc_a": 1.0, "loc_c": 0.0}}
    new_source = {"role_map": source_roles, "params": {"loc_s": 1.6, "loc_a": 1.0, "loc_c": 0.0}}
    records = tree._propagate_sublated_concept_across_blanket(
        source, old, upgraded, {source, sibling}, ledger,
        old_source_branch=old_source, new_source_branch=new_source,
    )
    assert len(records) == 1
    assert edge.role_map == role_map
    expected_gauge = {**gauge, "loc_s": 2.0}
    assert edge.gauge_params == pytest.approx(expected_gauge, abs=1e-3)
    new_node = tree.theory_nodes[tree.active_domain_node_ids[sibling][0]]
    assert new_node.concept_id == upgraded.concept_id
    assert new_node.params["threshold"] == upgraded.params["threshold"]
    x_probe = np.array([[31.0, 0.9], [33.0, 1.0], [41.0, 1.1], [55.0, 1.4]])
    canonical_x = expected_gauge["loc_s"] * x_probe[:, 1]
    expected = gauge["loc_a"] * (0.75 * canonical_x + 0.8 * np.maximum(canonical_x - 2.0, 0) ** 2) + gauge["loc_c"]
    prediction = tree.predict_domain_detailed(sibling, features, x_probe)
    assert prediction["status"] == "valid"
    np.testing.assert_allclose(prediction["predictions"], expected, rtol=0, atol=0.003)
    ledger.assert_invariants(tree.budget, per_event=True)


def test_option_b_positive_revision_and_protected_noninterference() -> None:
    from run_u5_g0_receipts import option_b_positive_revision_fixture

    result = option_b_positive_revision_fixture()
    assert result["passed"] and result["protected_execution_closure_unchanged"]
    assert result["validated_propagations"] == result["trial_propagations"] == 1


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_option_b_scarce_predictions_never_gain_prior_authority(engine_cls, arm) -> None:
    from hegel_machine.u5.u5_adaptive_flat import branch_execution_digest, prior_branch_has_authority

    donor = _donor_concept(template_id="tpl_linear", template_version=2)
    template = PriorTemplateIR(
        "tpl_linear", 2, donor.input_roles, donor.body_ast, donor.expression, donor.param_names, donor.param_bounds,
    )
    engine = engine_cls(arm=arm, prior_pkg=PriorHeritagePackage("fixture", "unlabeled", (template,), ()))
    reg = engine.prior_registry
    guard = compute_scope_guard_digest(None)
    donor.prior_key = PriorInstanceKey("tpl_linear", 2, guard, donor.anchor_domain)
    obs = WorldObservation(
        "target_batch", 1, "d_target", ("x0", "x1"),
        ((0.5, 0.0), (1.0, 0.0), (1.5, 0.0), (2.0, 0.0)),
        (0.5, 1.0, 1.5, 2.0), 0.05,
        observable_context={"row_evidence_ids": ["target_0", "target_1", "target_2", "target_3"]},
    )
    empty_bank = ProposerResult(obs.domain, obs.feature_names, (), False, None)
    key = PriorInstanceKey("tpl_linear", 2, guard, obs.domain)
    _install_donor(engine, donor)
    assert deepcopy(engine).step(obs, common_bank=empty_bank)["action"] == "abstain"
    raw = _build_candidate_spec(
        candidate_id="unverified_prior", proposal_source="prior_template", domain=obs.domain,
        feature_names=obs.feature_names, role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=make_binary("mul", make_param("p"), make_var("x0")), shared_defs={},
        template_id=template.template_id, template_version=template.version,
        param_bounds=donor.param_bounds,
    )
    raw = replace(raw, fitted_params=donor.params, train_rmse=0.0)
    assert deepcopy(engine).step(obs, common_bank=replace(empty_bank, candidates=(raw,)))["action"] == "abstain"

    assert registry_record_promotion(
        reg, template_id="tpl_linear", template_version=2, guard_digest=guard, domain=donor.anchor_domain,
        evidence_ids=("source_holdout_1", "source_holdout_2"), frozen_params=donor.params, assessed_n=2,
        assessment_rmse=0.0, tolerance=0.05, n_target=16, k_free=1,
        provenance_ids=frozenset(donor.provenance_evidence_ids | {"source_holdout_1", "source_holdout_2"}),
        posterior_mean=(1.0,), posterior_prec_sqrt=np.eye(1),
    )
    donor.prior_receipt_sha256 = reg.get_instance(donor.prior_key).assessment_receipt.evidence_receipt_sha256
    _install_donor(engine, donor)
    overlapping = replace(obs, observable_context={"row_evidence_ids": ["ancestor", "t1", "t2", "t3"]})
    assert deepcopy(engine).step(overlapping, common_bank=empty_bank)["action"] == "abstain"
    retired_engine = deepcopy(engine)
    retired_engine.prior_registry.retire_instance(key, "retired_fixture", "retired_sha")
    assert retired_engine.step(obs, common_bank=empty_bank)["action"] == "abstain"

    result = engine.step(obs)
    assert result["action"] == "updated" and not result["certified_closure"]
    assert result["ledger"]["solve_count"] > 0 and result["ledger"]["candidate_eval_count"] > 0
    assert result["ledger"]["verify_count"] == 0
    record = reg.get_instance(key)
    assert (record.s_c, record.a_c, record.assessment_receipt) == ("trial_grounded", 0, None)
    assert set(obs.observable_context["row_evidence_ids"]) | donor.provenance_evidence_ids <= record.source_provenance_ids
    assert not reg.has_donor_authority(key) and not reg.has_closure_authority(key)

    def read(target=engine):
        return target.predict_domain_detailed(obs.domain, obs.feature_names, obs.x_rows)

    def active(target):
        if isinstance(target, U5TreeEngine):
            node = target.theory_nodes[target.active_domain_node_ids[obs.domain][0]]
            return node, node.to_branch_dict()
        branch = target.domain_models[obs.domain]["branches"][0]
        return None, branch

    node, branch = active(engine)
    assert branch["template_id"] == "tpl_linear" and branch["template_version"] == 2
    assert branch["donor_prior_key"] == donor.prior_key
    assert branch["donor_receipt_sha256"] == donor.prior_receipt_sha256
    assert branch["prior_receipt_sha256"] is None
    assert branch["permission_state"] == "trial_grounded" and branch["target_authority"] is False
    assert branch["k_free"] == 2  # Four points admit a fixed-scale gauge, not a 3-DOF gauge.
    assert not prior_branch_has_authority(reg, branch, obs.domain)
    if node is not None:
        assert engine.wormholes[node.wormhole_id].status == "trial_link"
    assert read()["status"] == "valid" and read()["certified_closure"] is False
    np.testing.assert_allclose(read()["predictions"], obs.y_values, rtol=0, atol=0.001)

    # Even recomputing the execution digest does not make tampered decoded params match.
    corrupt = deepcopy(engine)
    node, branch = active(corrupt)
    branch["params"]["p"] = float(np.nextafter(branch["params"]["p"], 2.0))
    branch["prior_execution_sha256"] = branch_execution_digest(branch)
    if node is not None:
        node.params.update(branch["params"])
        node.prior_execution_sha256 = branch["prior_execution_sha256"]
    assert read(corrupt)["status"] == "abstained"
    corrupt = deepcopy(engine)
    node, branch = active(corrupt)
    if node is not None:
        node.prior_execution_sha256 = "tampered"
    else:
        branch["prior_execution_sha256"] = "tampered"
    assert read(corrupt)["status"] == "abstained"

    revoked = deepcopy(engine)
    revoked.prior_registry.set_structural_activation(donor.prior_key, 0)
    assert not revoked.prior_registry.has_verified_donor_receipt_authority(donor.prior_key, donor.prior_receipt_sha256)
    assert not revoked.prior_registry.has_verified_receipt_authority(donor.prior_key, donor.params, donor.prior_receipt_sha256)
    assert read(revoked)["status"] == "abstained"
    unsupported = deepcopy(engine)
    unsupported.prior_registry.mark_unsupported(donor.prior_key, "unsupported_fixture")
    assert read(unsupported)["status"] == "abstained"
    retired = deepcopy(engine)
    retired.prior_registry.retire_instance(key, "retired_fixture", "retired_sha")
    assert read(retired)["status"] == "abstained"

    # A valid trial can predict, but is neither an archived reuse candidate nor a protected fallback.
    if isinstance(engine, U5TreeEngine):
        engine._archive_active_domain_snapshot(obs.domain)
        reuse = engine._try_historical_domain_reuse
    else:
        engine.archived_models.append({"kind": "domain", **deepcopy(engine.domain_models[obs.domain])})
        reuse = engine._try_archived_domain_reuse
    ledger = U5ResourceLedger()
    assert reuse(obs.domain, obs.feature_names, np.array(obs.x_rows), np.array(obs.y_values), obs.tolerance, ledger) is None
    assert ledger.retrieval_count == 0
    assert engine.step(replace(obs, step_index=2, evidence_id="target_second"))["action"] != "cache_reuse"
    public_probe = U5PublicProbeInput(obs.domain, np.asarray(obs.x_rows, dtype=float))
    donor_probe = U5PublicProbeInput(donor.anchor_domain, np.asarray(obs.x_rows, dtype=float))
    pre_abstain_closure = (
        engine.blanket.execution_closure_digest(engine, obs.domain) if isinstance(engine, U5TreeEngine) else None
    )
    pre_abstain_digest = engine.state_digest()
    pre_donor_closure = (
        engine.blanket.execution_closure_digest(engine, donor.anchor_domain)
        if isinstance(engine, U5TreeEngine) else None
    )
    pre_donor_detail = engine.predict_public_probe(donor_probe)

    # 1. Exhaustion under DEFAULT_U5_BUDGET (96 prior candidate evals in the event ledger) must abstain on readout.
    default_exhausted = deepcopy(engine)
    default_exhausted.budget = DEFAULT_U5_BUDGET
    prior_ledger = U5ResourceLedger(candidate_eval_count=DEFAULT_U5_BUDGET.max_candidate_evals_per_event)
    ev_abstain = U5PublicEvent(
        event_idx=1,
        batches=(
            U5PublicDomainBatch(
                domain_id=obs.domain,
                x_mat=np.asarray(obs.x_rows, dtype=float),
                y_obs=np.asarray(obs.y_values, dtype=float),
                feature_names=obs.feature_names,
                tolerance=obs.tolerance,
                noise_scale=0.2 * obs.tolerance,
                evidence_ids=tuple(f"ev_default_exhausted_{i}" for i in range(len(obs.x_rows))),
            ),
        ),
    )
    ev_out = default_exhausted.process_event(ev_abstain, common_bank_ledger=prior_ledger)
    assert ev_out["batches"][0]["action"] == "abstain"
    assert ev_out["batches"][0]["budget_exhausted"] is True
    for detail in (
        default_exhausted.predict_domain_detailed(obs.domain, obs.feature_names, obs.x_rows),
        default_exhausted.predict_public_probe(public_probe),
    ):
        assert detail["status"] == "abstained"
        assert detail["predictions"] is None
        assert detail["certified_closure"] is False
    # Historical trial state, provenance, and unrelated donor remain preserved.
    assert default_exhausted.prior_registry.get_instance(key) is not None
    assert len(default_exhausted.prior_registry.get_instance(key).source_provenance_ids) > 0
    assert default_exhausted.predict_public_probe(donor_probe)["status"] == pre_donor_detail["status"]
    assert default_exhausted.state_digest() != pre_abstain_digest
    if isinstance(default_exhausted, U5TreeEngine):
        assert default_exhausted.blanket.execution_closure_digest(default_exhausted, obs.domain) != pre_abstain_closure
        assert default_exhausted.blanket.execution_closure_digest(default_exhausted, donor.anchor_domain) == pre_donor_closure

    # 1b. Non-exhaustion no-winner abstention (budget_exhausted=False) also suppresses the retained trial on readout.
    no_winner = deepcopy(engine)
    no_winner_out = no_winner.step(
        replace(obs, step_index=3, evidence_id="target_no_winner", observable_context={"row_evidence_ids": ["ancestor", "nw1", "nw2", "nw3"]}),
        common_bank=empty_bank,
    )
    assert no_winner_out["action"] == "abstain" and no_winner_out["budget_exhausted"] is False
    for detail in (
        no_winner.predict_domain_detailed(obs.domain, obs.feature_names, obs.x_rows),
        no_winner.predict_public_probe(public_probe),
    ):
        assert detail["status"] == "abstained"
        assert detail["predictions"] is None
        assert detail["certified_closure"] is False

    # 2. Zero-candidate-budget exhaustion must also abstain on both readers, then recover on a subsequent eligible step.
    engine.budget = replace(DEFAULT_U5_BUDGET, max_candidate_evals_per_event=0)
    exhausted = engine.step(replace(obs, step_index=3, evidence_id="target_exhausted"))
    assert exhausted["action"] == "abstain" and exhausted["budget_exhausted"]
    for detail in (
        engine.predict_domain_detailed(obs.domain, obs.feature_names, obs.x_rows),
        engine.predict_public_probe(public_probe),
    ):
        assert detail["status"] == "abstained"
        assert detail["predictions"] is None
        assert detail["certified_closure"] is False
    # Restoring budget and installing an eligible update clears domain abstention.
    engine.budget = DEFAULT_U5_BUDGET
    recovered = engine.step(
        replace(
            obs,
            step_index=4,
            evidence_id="target_recovered",
            observable_context={"row_evidence_ids": ["rec_0", "rec_1", "rec_2", "rec_3"]},
        )
    )
    assert recovered["action"] == "updated"
    rec_detail = engine.predict_public_probe(public_probe)
    assert rec_detail["status"] == "valid" and rec_detail["predictions"] is not None
    assert rec_detail["certified_closure"] is False


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_deactivated_archive_cannot_restore_after_donor_trial(engine_cls, arm):
    donor = _donor_concept(template_id="tpl_linear", template_version=2)
    template = PriorTemplateIR(
        "tpl_linear", 2, donor.input_roles, donor.body_ast, donor.expression, donor.param_names, donor.param_bounds,
    )
    engine = engine_cls(arm=arm, prior_pkg=PriorHeritagePackage("fixture", "unlabeled", (template,), ()))
    registry = engine.prior_registry
    obs = _indexed_batch()
    obs = replace(obs, y_values=tuple(x0 for x0, _ in obs.x_rows))
    raw = _build_candidate_spec(
        candidate_id="linear_target", proposal_source="prior_template", domain=obs.domain,
        feature_names=obs.feature_names, role_map={"v0": "x0", "v1": "x1"},
        fragment_ast=make_binary("mul", make_param("p"), make_var("x0")), shared_defs={},
        template_id=template.template_id, template_version=template.version, param_bounds=donor.param_bounds,
    )
    candidate = replace(raw, fitted_params=donor.params, train_rmse=0.0)
    bank = ProposerResult(obs.domain, obs.feature_names, (candidate,), False, None)
    assert engine.step(obs, common_bank=bank)["action"] == "updated"
    key = PriorInstanceKey(template.template_id, template.version, compute_scope_guard_digest(None), obs.domain)
    sha = registry.get_instance(key).assessment_receipt.evidence_receipt_sha256
    assert registry.has_verified_receipt_authority(key, donor.params, sha, closure=True)
    registry.set_structural_activation(key, 0)

    donor.prior_key = replace(key, domain_id=donor.anchor_domain)
    assert registry_record_promotion(
        registry, template_id=template.template_id, template_version=template.version,
        guard_digest=key.scope_guard_digest, domain=donor.anchor_domain,
        evidence_ids=("source_holdout_1", "source_holdout_2"), frozen_params=donor.params, assessed_n=2,
        assessment_rmse=0.0, tolerance=obs.tolerance, n_target=16, k_free=1,
        provenance_ids=frozenset(donor.provenance_evidence_ids), posterior_mean=(1.0,), posterior_prec_sqrt=np.eye(1),
    )
    donor.prior_receipt_sha256 = registry.get_instance(donor.prior_key).assessment_receipt.evidence_receipt_sha256
    _install_donor(engine, donor)
    # The three arrivals and the twelve previous training rows give the donor trial exactly 15 support rows.
    trial_obs = WorldObservation("trial", 2, obs.domain, obs.feature_names, obs.x_rows[:3], obs.y_values[:3], obs.tolerance)
    trial = engine.step(trial_obs, common_bank=replace(bank, candidates=()))
    assert trial["action"] == "updated" and trial["certified_closure"] is False
    assert sum(len(batch.x_rows) for batch in engine.domain_train_observations[obs.domain]) == 15
    record = registry.get_instance(key)
    assert (record.s_c, record.a_c, record.assessment_receipt) == ("trial_grounded", 0, None)
    assert donor.provenance_evidence_ids <= record.source_provenance_ids
    registry.set_structural_activation(key, 0)

    # Ordinary return matches the old archive and has enough support for closure, but no new assessment.
    returning = WorldObservation("return", 3, obs.domain, obs.feature_names, obs.x_rows[:15], obs.y_values[:15], obs.tolerance)
    result = engine.step(returning)
    assert result["action"] != "archived_reemergence_reuse"
    assert not result.get("certified_closure", False)
    assert not registry.has_verified_receipt_authority(key, donor.params, sha, closure=True)


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_only_current_reassessed_receipt_can_reactivate(engine_cls, arm):
    pkg, _ = _constant_prior_fixture()
    registry = engine_cls(arm=arm, prior_pkg=pkg).prior_registry
    key = PriorInstanceKey("tpl_constant", 2, compute_scope_guard_digest(None), "d_01")

    def promote(p, evidence, source=None):
        assert registry_record_promotion(
            registry, template_id=key.template_id, template_version=key.version,
            domain=key.domain_id, guard_digest=key.scope_guard_digest, evidence_ids=(evidence,),
            frozen_params={"p": p}, assessed_n=1, assessment_rmse=0.0, tolerance=0.12,
            n_target=16, k_free=1, posterior_mean=(p,), posterior_prec_sqrt=np.eye(1),
            provenance_ids=frozenset({source or f"source_{evidence}"}),
        )
        return registry.get_instance(key).assessment_receipt.evidence_receipt_sha256

    first = promote(1.0, "first")
    regrounded = deepcopy(registry)
    regrounded.ground_trial(
        template_id=key.template_id, version=key.version, scope_guard_digest=key.scope_guard_digest,
        domain_id=key.domain_id, frozen_params_decoded={"p": 3.0}, source_provenance_ids=("trial",),
    )
    assert not regrounded.has_verified_receipt_authority(key, {"p": 1.0}, first)
    assert not regrounded.has_verified_donor_receipt_authority(key, first)
    assert regrounded.get_verified_receipt_provenance(key, first) == {"first", "source_first"}

    registry.set_structural_activation(key, 0)
    second = promote(2.0, "second")
    assert first != second
    assert not registry.has_verified_receipt_authority(key, {"p": 1.0}, first)
    assert not registry.has_verified_donor_receipt_authority(key, first)
    assert registry.has_verified_receipt_authority(key, {"p": 2.0}, second, closure=True)
    assert registry.has_verified_donor_receipt_authority(key, second)

    third = promote(3.0, "third")
    assert registry.has_verified_receipt_authority(key, {"p": 2.0}, second)
    registry.set_structural_activation(key, 0)
    registry.set_structural_activation(key, 1)
    assert not registry.has_verified_receipt_authority(key, {"p": 2.0}, second)
    assert registry.has_verified_receipt_authority(key, {"p": 3.0}, third)
    assert promote(1.0, "first", source="new_source") == first
    assert registry.has_verified_receipt_authority(key, {"p": 1.0}, first, closure=True)
    assert not registry.has_verified_receipt_authority(key, {"p": 2.0}, second)
    assert registry.get_transfer_prior(key, {"source_first"})[-1] == "transitive_provenance_overlap"
    registry.retire_instance(key, "retired_fixture", "retired_sha")
    for evidence, sha in (("first", first), ("second", second), ("third", third)):
        assert not registry.has_verified_donor_receipt_authority(key, sha)
        expected_ids = {evidence, f"source_{evidence}"}
        if sha == first:
            expected_ids.add("new_source")
        assert registry.get_verified_receipt_provenance(key, sha) == expected_ids


def test_option_b_direct_eb_trial_keeps_dependency_without_shared_execution(monkeypatch) -> None:
    donor = _donor_concept(template_id="tpl_linear", template_version=2)
    template = PriorTemplateIR(
        "tpl_linear", 2, donor.input_roles, donor.body_ast, donor.expression, donor.param_names, donor.param_bounds,
    )
    tree = U5TreeEngine(arm="U5_Tree_WithPrior", prior_pkg=PriorHeritagePackage("fixture", "unlabeled", (template,), ()))
    donor.prior_key = PriorInstanceKey("tpl_linear", 2, compute_scope_guard_digest(None), donor.anchor_domain)
    assert registry_record_promotion(
        tree.prior_registry, template_id="tpl_linear", template_version=2,
        guard_digest=donor.prior_key.scope_guard_digest, domain=donor.anchor_domain,
        evidence_ids=("source_holdout_1", "source_holdout_2"), frozen_params=donor.params, assessed_n=2,
        assessment_rmse=0.0, tolerance=0.05, n_target=16, k_free=1,
        posterior_mean=(1.0,), posterior_prec_sqrt=np.eye(1),
    )
    donor.prior_receipt_sha256 = tree.prior_registry.get_instance(donor.prior_key).assessment_receipt.evidence_receipt_sha256
    _install_donor(tree, donor)
    original = tree._try_concept_and_limiting_transfer

    def only_eb(*args, **kwargs):
        return [item for item in original(*args, **kwargs) if item["wormhole_morphism"] == "eb_partial_pool"]

    monkeypatch.setattr(tree, "_try_concept_and_limiting_transfer", only_eb)
    rows = tuple((0.25 * i, 0.0) for i in range(1, 7))
    obs = WorldObservation("ev_target", 1, "d_01", ("x0", "x1"), rows, tuple(x for x, _ in rows), 0.05)
    result = tree.step(obs, common_bank=ProposerResult(obs.domain, obs.feature_names, (), False, None))
    assert result["action"] == "updated"
    node = tree.active_nodes()[0]
    assert node.concept_id is None and node.permission_state == "trial_grounded" and not node.certified_closure
    binding = tree.to_canonical_model_ir()["domain_bindings"][0]
    assert binding["kind"] == "direct"
    edge = tree.wormholes[node.wormhole_id]
    assert (edge.status, edge.concept_id, edge.source_domain) == ("trial_link", donor.concept_id, donor.anchor_domain)
    assert tree.predict_domain_detailed(obs.domain, obs.feature_names, rows)["status"] == "valid"


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_engine_prediction_mdl_and_assessment_use_decoded_roles(engine_cls, arm, monkeypatch) -> None:
    from hegel_machine.u5 import u5_adaptive_flat

    obs = _indexed_batch()
    x = np.asarray(obs.x_rows)
    obs = replace(obs, y_values=tuple(x[:, 1]))
    template = PriorTemplateIR("tpl_wire", 2, ("v0", "v1"), make_var("v0"), "v0", (), {})
    package = PriorHeritagePackage("fixture", "unlabeled", (template,), ())
    candidate = _build_candidate_spec(
        candidate_id="wire_role_v2", proposal_source="prior_template", domain=obs.domain,
        feature_names=obs.feature_names, role_map=dict(zip(template.input_roles, obs.feature_names)),
        fragment_ast=template.body_ast, shared_defs={}, template_id=template.template_id,
        template_version=template.version,
    )
    bank = ProposerResult(obs.domain, obs.feature_names, (replace(candidate, train_rmse=0.0),), False, None)
    engine = engine_cls(arm=arm, prior_pkg=package, eval_mode="mode_a_common_candidate")

    def decode_with_changed_role(stream, prior_pkg):
        model = decode_model_state(stream, prior_pkg)
        for binding in model["domain_bindings"]:
            assert binding["role_perm"] == (0, 1)
            binding["role_perm"] = (1, 0)
        return model

    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_with_changed_role)
    result = engine.step(obs, common_bank=bank)
    assert result["action"] == "updated"
    assert result["rmse"] == 0.0
    train, _, _ = deterministic_assessment_split(obs)
    expected_data_bits = huber_bin_nll_bits(
        train.y_values, train.y_values, NOISE_SCALE_TO_TOL_RATIO * obs.tolerance,
    )
    assert result["total_bits"] == pytest.approx(engine.current_code_length_bits() + expected_data_bits)
    key = PriorInstanceKey(template.template_id, template.version, compute_scope_guard_digest(None), obs.domain)
    assert engine.prior_registry.has_closure_authority(key)
    deployed = engine.predict_domain_detailed(obs.domain, obs.feature_names, x)
    assert deployed["status"] == "valid"
    np.testing.assert_array_equal(deployed["predictions"], x[:, 1])


def test_aliased_shared_role_map_preserves_extra_public_feature_in_residual() -> None:
    """P0-1b regression: mapping both shared roles to x0 never drops x2 from local_ast."""
    concept = _donor_concept()
    features = ("x0", "x1", "x2")
    residual = make_binary("mul", make_param("r"), make_var("x2"))
    gauge = make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var("x0")))
    body = combine_additive_terms([
        make_binary("mul", make_param("loc_a"), make_binary("mul", make_param("p"), gauge)),
        residual,
        make_param("loc_c"),
    ])
    branch = {
        "role_map": {"v0": "x0", "v1": "x0"},
        "expanded_ast": body,
        "local_residual_ast": residual,
        "shared_id": concept.concept_id,
        "params": {"loc_s": 1.0, "loc_a": 2.0, "loc_c": -0.5, "r": 1.5, "p": 1.25},
        "scope_guard": (),
    }
    ir = build_canonical_active_model_ir(
        {concept.concept_id: concept.to_shared_def_dict()},
        {"d_01": {"feature_names": features, "branches": [branch]}},
    )
    decoded = decode_model_state(encode_model_state(ir, None), None)
    binding = decoded["domain_bindings"][0]
    assert binding["role_perm"] == (0, 0, 0)
    assert binding["local_ast"] == ("mul", ("param", 0), ("var", 2))
    x = np.array([[1.0, 9.0, 2.0], [2.0, 7.0, -3.0], [3.0, 5.0, 4.0]])
    env = dict(zip(features, x.T))
    expected = evaluate_grammar_ast(body, env, branch["params"], n_rows=len(x))
    np.testing.assert_allclose(predict_decoded_domain(decoded, 0, x, None), expected, atol=1e-6)


def test_prior_assessment_and_closure_use_decoded_wire_guards(monkeypatch) -> None:
    """P0-1a regression: decoder-perturbed guards yielding 0 executed rows must never issue a receipt."""
    from hegel_machine.u5 import u5_adaptive_flat

    pkg, _ = _constant_prior_fixture()
    registry = u5_adaptive_flat.create_isolated_prior_registry(pkg)
    features = ("x0", "x1")
    fallback = {
        "feature_names": features,
        "role_map": {"v0": "x0", "v1": "x1"},
        "expanded_ast": make_param("p"),
        "expanded_param_names": ("p",),
        "params": {"p": 1.0},
        "scope_guard": (),
        "k_free": 1,
    }
    prior_branch = {
        "feature_names": features,
        "role_map": {"v0": "x0", "v1": "x1"},
        "expanded_ast": make_param("p"),
        "expanded_param_names": ("p",),
        "params": {"p": 1.0},
        "template_id": "tpl_constant",
        "template_version": 2,
        "scope_guard": ({"field": "x0", "op": ">=", "value": 0.5},),
        "k_free": 1,
    }
    branches = [fallback, prior_branch]
    ir = build_canonical_active_model_ir(
        {}, {"d_01": {"feature_names": features, "branches": branches}}, prior_pkg=pkg,
    )
    assess_x = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    assess_y = np.ones(4)
    fallback_x = np.array([[-1.0, 0.0], [-2.0, 0.0], [-3.0, 0.0], [-4.0, 0.0]])
    target_x = np.vstack([fallback_x, assess_x, assess_x])

    def decode_with_shifted_prior_guard(stream, prior_pkg):
        model = decode_model_state(stream, prior_pkg)
        model["domain_bindings"][1]["guards"] = [{"feature_idx": 0, "op": ">=", "threshold": 9.0}]
        return model

    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_with_shifted_prior_guard)
    ledger = U5ResourceLedger()
    ok = authorize_prior_candidate(
        registry, "d_01", branches, ir, pkg, 0,
        assess_x, assess_y, target_x, ("ev_1_0", "ev_1_1", "ev_1_2", "ev_1_3"),
        frozenset({"ev_1_4"}), 0.12, ledger, DEFAULT_U5_BUDGET, 1,
    )
    assert ok is False
    key = branch_prior_key(prior_branch, "d_01", features)
    assert not registry.has_incumbent_authority(key)

    # Positive control without perturbation succeeds, then closure fails if decoded guard drops support
    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_model_state)
    ok_clean = authorize_prior_candidate(
        registry, "d_01", branches, ir, pkg, 0,
        assess_x, assess_y, target_x, ("ev_1_0", "ev_1_1", "ev_1_2", "ev_1_3"),
        frozenset({"ev_1_4"}), 0.12, U5ResourceLedger(), DEFAULT_U5_BUDGET, 1,
    )
    assert ok_clean is True
    assert registry.has_incumbent_authority(key)
    assert closure_authorized(registry, "d_01", branches, ir, pkg, 0, target_x, established_non_prior=True, k_free=1)
    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_with_shifted_prior_guard)
    assert not closure_authorized(registry, "d_01", branches, ir, pkg, 0, target_x, established_non_prior=True, k_free=1)


@pytest.mark.parametrize(("engine_cls", "arm", "module"), [
    (U5TreeEngine, "U5_Tree_WithPrior", "u5_tree_engine"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior", "u5_adaptive_flat"),
])
def test_live_donor_overlap_blocks_heldout_assessment_evidence_without_eb_solves(
    engine_cls, arm, module, monkeypatch
) -> None:
    """P1-2 regression: donor provenance containing a held-out assessment row is rejected with 0 EB solves."""
    obs = _indexed_batch(1)
    train_obs, _, _ = deterministic_assessment_split(obs)
    train_ids = set(train_obs.observable_context["row_evidence_ids"])
    heldout_ids = [rid for rid in obs.observable_context["row_evidence_ids"] if rid not in train_ids]
    assert "ev_1_3" in heldout_ids
    x = np.asarray(obs.x_rows)
    obs = replace(obs, y_values=tuple(x[:, 0]))

    donor = _donor_concept(template_id="tpl_linear", template_version=2)
    donor = replace(donor, provenance_evidence_ids={"ev_src_0", "ev_1_3"})
    template = PriorTemplateIR(
        "tpl_linear", 2, donor.input_roles, donor.body_ast, donor.expression, donor.param_names, donor.param_bounds,
    )
    pkg = PriorHeritagePackage("fixture", "unlabeled", (template,), ())
    engine = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_b_online_search")
    guard = compute_scope_guard_digest(None)
    donor.prior_key = PriorInstanceKey("tpl_linear", 2, guard, "d_source")
    registry_record_promotion(
        engine.prior_registry, template_id="tpl_linear", template_version=2, guard_digest=guard,
        domain="d_source", evidence_ids=("ev_1_3",), frozen_params=donor.params,
        assessed_n=4, assessment_rmse=0.0, tolerance=0.12, n_target=8, k_free=1,
        provenance_ids=frozenset(donor.provenance_evidence_ids),
        posterior_mean=(1.0,), posterior_prec_sqrt=np.eye(1),
    )
    donor.prior_receipt_sha256 = engine.prior_registry.get_instance(donor.prior_key).assessment_receipt.evidence_receipt_sha256
    _install_donor(engine, donor)

    eb_calls = 0

    def fail_if_eb_runs(**kwargs):
        nonlocal eb_calls
        eb_calls += 1
        pytest.fail("EB screening ran on a donor whose provenance overlapped held-out assessment row ev_1_3")

    monkeypatch.setattr(f"hegel_machine.u5.{module}.run_eb_rho_selection", fail_if_eb_runs)
    # Also confirm direct live step excludes the donor completely from transfer & neutral state
    result = engine.step(obs)
    assert eb_calls == 0
    if isinstance(engine, U5TreeEngine):
        active_branches = [engine.theory_nodes[nid].to_branch_dict() for nid in engine.active_domain_node_ids.get(obs.domain, ())]
    else:
        dm = engine.domain_models.get(obs.domain)
        active_branches = (dm.get("branches") or [dm]) if dm else []
    for br in active_branches:
        assert br.get("shared_id") != donor.concept_id
    assert result["action"] in {"updated", "abstain"}


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
    (U5TreeEngine, "U5_Tree_WithPrior"),
])
def test_archived_withprior_restoration_is_symmetric_and_invariant_to_heldout_y(engine_cls, arm) -> None:
    """P1-3 & parity regression: verified WithPrior archive restores in 0 solves regardless of held-out y."""
    pkg, cand_v1 = _constant_prior_fixture()
    cand_v2 = replace(cand_v1, candidate_id="constant_v2_alt", fitted_params={"p": 5.0})
    obs1 = _indexed_batch(1, y=[1.0] * 16)
    obs2_rows = tuple((float(i + 1) * 0.25, float((i % 5) - 2) * 0.5) for i in range(24))
    obs2 = WorldObservation(
        evidence_id="ev_2", step_index=2, domain=obs1.domain, feature_names=obs1.feature_names,
        x_rows=obs2_rows, y_values=tuple([5.0] * 24), tolerance=0.12,
        observable_context={"row_evidence_ids": [f"ev_2_{i}" for i in range(24)]},
    )

    engine = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_b_online_search")
    r1 = engine.step(obs1, common_bank=ProposerResult(obs1.domain, obs1.feature_names, (cand_v1,), False, None))
    assert r1["action"] == "updated"
    r2 = engine.step(obs2, common_bank=ProposerResult(obs2.domain, obs2.feature_names, (cand_v2,), False, None))
    assert r2["action"] == "updated"

    # Build Event 3 returning to y=1.0 on the 12 training rows; vary ONLY the 4 held-out assessment rows!
    obs3_clean = _indexed_batch(3, y=[1.0] * 16)
    train3, _, _ = deterministic_assessment_split(obs3_clean)
    train_ids = set(train3.observable_context["row_evidence_ids"])
    y_corrupted = [
        1.0 if rid in train_ids else 99.0
        for rid in obs3_clean.observable_context["row_evidence_ids"]
    ]
    obs3_perturbed = replace(obs3_clean, y_values=tuple(y_corrupted))

    clone_clean = deepcopy(engine)
    clone_perturbed = deepcopy(engine)
    res_clean = clone_clean.step(obs3_clean)
    res_perturbed = clone_perturbed.step(obs3_perturbed)
    assert res_clean["action"] == "archived_reemergence_reuse"
    assert res_perturbed["action"] == "archived_reemergence_reuse"
    assert res_clean["ledger"]["solve_count"] == res_perturbed["ledger"]["solve_count"] == 0
    det_clean = clone_clean.predict_domain_detailed(obs3_clean.domain, obs3_clean.feature_names, obs3_clean.x_rows)
    det_perturbed = clone_perturbed.predict_domain_detailed(obs3_clean.domain, obs3_clean.feature_names, obs3_clean.x_rows)
    np.testing.assert_array_equal(det_clean["predictions"], np.ones(16))
    np.testing.assert_array_equal(det_perturbed["predictions"], np.ones(16))

    # Negative control: retiring the key blocks archived restoration
    clone_retired = deepcopy(engine)
    key = PriorInstanceKey("tpl_constant", 2, compute_scope_guard_digest(None), obs1.domain)
    clone_retired.prior_registry.retire_instance(key, "empirical_falsification", "sha_ret_test")
    res_ret = clone_retired.step(obs3_clean)
    assert res_ret["action"] != "archived_reemergence_reuse"


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_NoPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior"),
])
def test_per_solve_nfev_exhaustion_is_reported_as_budget_exhausted(engine_cls, arm) -> None:
    """P1-5 regression: max_nfev_per_solve=1 reports budget_exhausted=True when all solves cap out."""
    budget = replace(DEFAULT_U5_BUDGET, max_nfev_per_solve=1)
    engine = engine_cls(arm=arm, budget=budget, eval_mode="mode_b_online_search")
    obs = _indexed_batch(1)
    result = engine.step(obs)
    assert result["action"] == "abstain"
    assert result["budget_exhausted"] is True
    assert result["ledger"]["solve_count"] > 0
    assert result["ledger"]["optimizer_nfev_total"] <= result["ledger"]["solve_count"]
    assert result["ledger"]["candidate_eval_count"] == 0


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior"),
    (U5TreeEngine, "U5_Tree_NoPrior"),
])
def test_flat_and_tree_both_evaluate_newest_upgraded_donor_first_under_8_solve_budget(engine_cls, arm) -> None:
    """AdaptiveFlat parity regression: both engines evaluate upgraded donor before superseded older donor."""
    roles = ("v0", "v1")
    old_donor = _donor_concept()
    old_donor = replace(old_donor, concept_id="c_old", mint_seq=0, anchor_domain="d_src_old")
    up_ast = make_binary(
        "add",
        make_binary("mul", make_param("p"), make_var("v0")),
        make_binary("mul", make_param("q"), make_var("v1")),
    )
    new_donor = ConceptNode(
        concept_id="c_upgrade", version=2, status="active", limiting_case_of="c_old", template_id=None,
        input_roles=roles, body_ast=up_ast, expression="p*v0 + q*v1",
        param_names=("p", "q"), params={"p": 1.0, "q": 2.0},
        param_bounds={"p": (-5.0, 5.0), "q": (-5.0, 5.0)},
        prior_mean={"p": 1.0, "q": 2.0}, prior_precision_sqrt=np.eye(2),
        provenance_evidence_ids={"src_up_0"}, anchor_domain="d_src_new",
        mint_seq=1, verified_non_prior=True,
    )
    budget = replace(DEFAULT_U5_BUDGET, max_solves_per_event=8)
    engine = engine_cls(arm=arm, budget=budget, eval_mode="mode_b_online_search")
    _install_donor(engine, old_donor)
    _install_donor(engine, new_donor)

    x_rows = tuple((float(i + 1) * 0.25, float((i % 5) - 2) * 0.6) for i in range(16))
    y_vals = tuple(1.0 * r[0] + 2.0 * r[1] for r in x_rows)
    obs = WorldObservation(
        evidence_id="ev_target", step_index=1, domain="d_target",
        feature_names=("x0", "x1"), x_rows=x_rows, y_values=y_vals, tolerance=0.12,
        observable_context={"row_evidence_ids": [f"ev_t_{i}" for i in range(16)]},
    )
    result = engine.step(obs)
    assert result["action"] == "updated"
    assert result["rmse"] <= 0.05
    assert result["ledger"]["solve_count"] <= 8
    det = engine.predict_domain_detailed(obs.domain, obs.feature_names, obs.x_rows)
    assert det["status"] == "valid"
    assert float(np.sqrt(np.mean((det["predictions"] - np.asarray(y_vals)) ** 2))) <= 0.05


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_decoder_parameter_fault_cannot_certify_unassessed_authored_params(engine_cls, arm, monkeypatch) -> None:
    """P0-1/P0-2 receipt issuance regression: decoder fault p=4->p=1 must NEVER issue a receipt for p=4."""
    from hegel_machine.u5 import u5_adaptive_flat

    pkg, cand = _constant_prior_fixture()
    cand_p4 = replace(cand, fitted_params={"p": 4.0}, train_rmse=0.0)
    obs = _indexed_batch(1, y=[1.0] * 16)
    bank = ProposerResult(obs.domain, obs.feature_names, (cand_p4,), False, None)
    engine = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_a_common_candidate")

    def decode_mutating_p4_to_p1(stream, prior_pkg):
        model = decode_model_state(stream, prior_pkg)
        for b in model["domain_bindings"]:
            if b.get("params"):
                b["params"] = [1.0 for _ in b["params"]]
        return model

    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_mutating_p4_to_p1)
    result = engine.step(obs, common_bank=bank)
    assert result["action"] == "abstain"
    key = PriorInstanceKey("tpl_constant", 2, compute_scope_guard_digest(None), obs.domain)
    assert not engine.prior_registry.has_incumbent_authority(key)
    assert engine.prior_registry.get_instance(key) is None


def test_scoped_prior_receipt_names_only_rows_executed_by_prior_branch() -> None:
    """P1 receipt precision regression: scoped prior receipt excludes fallback-only assessment row IDs."""
    from hegel_machine.u5 import u5_adaptive_flat

    pkg, _ = _constant_prior_fixture()
    registry = u5_adaptive_flat.create_isolated_prior_registry(pkg)
    features = ("x0", "x1")
    fallback = {
        "feature_names": features,
        "role_map": {"v0": "x0", "v1": "x1"},
        "expanded_ast": make_param("p"),
        "expanded_param_names": ("p",),
        "params": {"p": 1.0},
        "scope_guard": (),
        "k_free": 1,
    }
    prior_branch = {
        "feature_names": features,
        "role_map": {"v0": "x0", "v1": "x1"},
        "expanded_ast": make_param("p"),
        "expanded_param_names": ("p",),
        "params": {"p": 1.0},
        "template_id": "tpl_constant",
        "template_version": 2,
        "scope_guard": ({"field": "x0", "op": ">=", "value": 2.5},),
        "k_free": 1,
    }
    branches = [fallback, prior_branch]
    ir = build_canonical_active_model_ir(
        {}, {"d_01": {"feature_names": features, "branches": branches}}, prior_pkg=pkg,
    )
    assess_x = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    assess_y = np.ones(4)
    target_x = np.vstack([assess_x, assess_x])
    ok = authorize_prior_candidate(
        registry, "d_01", branches, ir, pkg, 0,
        assess_x, assess_y, target_x,
        ("ev_1_3", "ev_1_7", "ev_1_11", "ev_1_15"),
        frozenset({"ev_1_0", "ev_1_1"}), 0.12, U5ResourceLedger(), DEFAULT_U5_BUDGET, 1,
    )
    assert ok is True
    key = branch_prior_key(prior_branch, "d_01", features)
    receipt = registry.get_instance(key).assessment_receipt
    assert receipt is not None
    assert receipt.assessed_n == 2
    assert receipt.evidence_ids == frozenset({"ev_1_11", "ev_1_15"})
    assert "ev_1_3" not in receipt.evidence_ids and "ev_1_7" not in receipt.evidence_ids


def test_single_ulp_decoded_guard_fault_is_rejected_by_assessment_and_closure(monkeypatch) -> None:
    """P0-1 regression: even a 1-ULP same-8-decimal-digest guard fault is rejected."""
    import math
    from hegel_machine.u5 import u5_adaptive_flat

    pkg, _ = _constant_prior_fixture()
    registry = u5_adaptive_flat.create_isolated_prior_registry(pkg)
    features = ("x0", "x1")
    fallback = {
        "feature_names": features, "role_map": {"v0": "x0", "v1": "x1"},
        "expanded_ast": make_param("p"), "expanded_param_names": ("p",),
        "params": {"p": 1.0}, "scope_guard": (), "k_free": 1,
    }
    prior_branch = {
        "feature_names": features, "role_map": {"v0": "x0", "v1": "x1"},
        "expanded_ast": make_param("p"), "expanded_param_names": ("p",),
        "params": {"p": 4.0}, "template_id": "tpl_constant", "template_version": 2,
        "scope_guard": ({"field": "x0", "op": ">=", "value": 2.5},), "k_free": 1,
    }
    branches = [fallback, prior_branch]
    ir = build_canonical_active_model_ir(
        {}, {"d_01": {"feature_names": features, "branches": branches}}, prior_pkg=pkg,
    )
    assess_x = np.array([[1.0, 0.0], [2.5, 0.0], [3.0, 0.0], [4.0, 0.0]])
    assess_y = np.array([1.0, 1.0, 4.0, 4.0])
    target_x = np.vstack([
        np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]]),
        assess_x,
        assess_x,
    ])

    def decode_with_1ulp_guard(stream, prior_pkg):
        model = decode_model_state(stream, prior_pkg)
        model["domain_bindings"][1]["guards"][0]["threshold"] = math.nextafter(2.5, 3.0)
        return model

    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_with_1ulp_guard)
    assert authorize_prior_candidate(
        registry, "d_01", branches, ir, pkg, 0,
        assess_x, assess_y, target_x, ("ev_1_3", "ev_1_7", "ev_1_11", "ev_1_15"),
        frozenset({"ev_1_0"}), 0.12, U5ResourceLedger(), DEFAULT_U5_BUDGET, 1,
    ) is False
    key = branch_prior_key(prior_branch, "d_01", features)
    assert not registry.has_incumbent_authority(key)

    # Even if promoted cleanly, closure_authorized rejects the 1-ULP faulted decoder
    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_model_state)
    clean_y = np.array([1.0, 4.0, 4.0, 4.0])
    assert authorize_prior_candidate(
        registry, "d_01", branches, ir, pkg, 0,
        assess_x, clean_y, target_x, ("ev_1_3", "ev_1_7", "ev_1_11", "ev_1_15"),
        frozenset({"ev_1_0"}), 0.12, U5ResourceLedger(), DEFAULT_U5_BUDGET, 1,
    ) is True
    assert closure_authorized(registry, "d_01", branches, ir, pkg, 0, target_x, established_non_prior=True, k_free=1)
    monkeypatch.setattr(u5_adaptive_flat, "decode_model_state", decode_with_1ulp_guard)
    assert not closure_authorized(registry, "d_01", branches, ir, pkg, 0, target_x, established_non_prior=True, k_free=1)


def test_assessment_evidence_ids_handles_duplicate_and_truncated_row_ids_positionally() -> None:
    """P1 regression: duplicate or incomplete row_evidence_ids never attribute fallback/training rows."""
    from hegel_machine.u5.u5_adaptive_flat import assessment_evidence_ids

    base = _indexed_batch(2)
    # Case 1: duplicate row ID colliding with training row ev_2_0
    dup_ids = [f"ev_2_{i}" for i in range(16)]
    dup_ids[15] = "ev_2_0"
    obs_dup = replace(base, observable_context={"row_evidence_ids": dup_ids})
    tr_dup, _, _ = deterministic_assessment_split(obs_dup)
    ev_dup = assessment_evidence_ids(obs_dup, tr_dup)
    assert len(ev_dup) == 4
    assert ev_dup[2] == "ev_2_11"
    assert ev_dup[3] != "ev_2_0"
    assert len(set(ev_dup)) == 4

    # Case 2: truncated 12 IDs on a 16-row batch never falls back to ev_2_0
    obs_trunc = replace(base, observable_context={"row_evidence_ids": [f"ev_2_{i}" for i in range(12)]})
    tr_trunc, _, _ = deterministic_assessment_split(obs_trunc)
    ev_trunc = assessment_evidence_ids(obs_trunc, tr_trunc)
    assert len(ev_trunc) == 4
    assert "ev_2_0" not in ev_trunc
    assert ev_trunc[2] == "ev_2_11"
    assert ev_trunc[3].endswith("#row_15")
    assert "ev_2_3" not in tr_trunc.observable_context["row_evidence_ids"]

    # Case 3: supplied row ID deliberately matching synthesized tag never collides
    colliding_ids = ["batch_d_01_s2#row_15", *(f"ev_2_{i}" for i in range(1, 12))]
    obs_col = replace(base, observable_context={"row_evidence_ids": colliding_ids})
    tr_col, _, _ = deterministic_assessment_split(obs_col)
    ev_col = assessment_evidence_ids(obs_col, tr_col)
    assert len(ev_col) == 4 and len(set(ev_col)) == 4
    assert "batch_d_01_s2#row_15" not in ev_col


@pytest.mark.parametrize(("lineage_idx", "axis"), [(0, 0), (2, 1)])
def test_global_retirement_on_frozen_event4_reaches_runner_destruction(monkeypatch, lineage_idx, axis):
    from hegel_machine.u5.u5_adaptive_flat import registry_record_retirement
    from hegel_machine.u5.u5_runner import _valid_limiting_prior_units, run_single_lineage_arm

    world = build_u5_lineage_world(suite="dev", lineage_idx=lineage_idx, regime="P2_OutdatedPartialPrior")
    assert world.physics.var_perm[0] == axis
    unit = _valid_limiting_prior_units(world)[0]
    process = AdaptiveFlatEngine.process_event

    def destructive_event4(engine, event, **kwargs):
        result = process(engine, event, **kwargs)
        if world.event_roles[event.event_idx] == "E04_A1_high_retro":
            batch, = event.batches
            assert batch.domain_id == unit.domain_id and len(batch.y_obs) == 20
            registry_record_retirement(
                engine.prior_registry, template_id=unit.template_id, template_version=unit.version,
                domain=batch.domain_id, guard_digest=compute_scope_guard_digest(()), scope_guards=(),
                evidence_ids=batch.evidence_ids, params={}, reason="destructive_global_retirement_control",
            )
        return result

    monkeypatch.setattr(AdaptiveFlatEngine, "process_event", destructive_event4)
    record = run_single_lineage_arm(world, "AdaptiveFlat_WithPrior")["record"]
    assert (record.valid_prior_destroyed, record.valid_prior_total) == (1, 3)


def test_retirement_region_overlap_wrong_axis_variant_domain_and_legacy_digest():
    from hegel_machine.u5.u5_prior_quarantine import PriorHeritageRegistry
    from hegel_machine.u5.u5_runner import _valid_limiting_prior_units

    world = build_u5_lineage_world(suite="dev", lineage_idx=2, regime="P2_OutdatedPartialPrior")
    units = _valid_limiting_prior_units(world)
    a1 = units[0]
    assert world.physics.var_perm[0] != 0 and a1.template_id == "tpl_sat_rational_core"
    registry = PriorHeritageRegistry(world.prior_package)
    guards = [{"feature_idx": 0, "op": ">", "threshold": 0.0}]
    assert np.any(a1.valid_x[:, 0] > 0.0)
    key = PriorInstanceKey(a1.template_id, a1.version, compute_scope_guard_digest(guards), a1.domain_id)
    for unrelated in (
        replace(key, domain_id=world.private_metadata["n1_domain"]),
        replace(key, template_id="tpl_sat_tanh_core"), replace(key, version=2),
    ):
        registry.retire_instance(unrelated, "control", "test_receipt", scope_guards=guards)
    assert registry.audit_against_ground_truth(valid_prior_regions=units)["valid_prior_destruction_count"] == 0
    with pytest.raises(ValueError, match="scope digest"):
        registry.retire_instance(key, "invalid", "mismatch", scope_guards=())
    assert not registry.is_retired(key)
    invalid = [{**guards[0], "op": "=="}]
    invalid_key = replace(key, scope_guard_digest=compute_scope_guard_digest(invalid))
    with pytest.raises(ValueError, match="Invalid retirement scope guard"):
        registry.retire_instance(invalid_key, "invalid", "operator", scope_guards=invalid)
    assert registry.get_instance(invalid_key) is None
    serialized = [{"feature_idx": "0", "op": ">", "threshold": "0.0"}]
    record = registry.retire_instance(key, "wrong_axis", "overlap", scope_guards=serialized)
    serialized[0]["threshold"] = "100.0"
    assert record.scope_guards == tuple(guards)
    audit = registry.audit_against_ground_truth(valid_prior_regions=units)
    assert (audit["valid_prior_destruction_count"], audit["valid_prior_total"]) == (1, 3)
    # A digest-only legacy retirement applies on an exact scope match, once per unit.
    for unit in units[:2]:
        legacy = PriorInstanceKey(unit.template_id, unit.version, unit.expected_scope_guard_digest, unit.domain_id)
        registry.retire_instance(legacy, "legacy", "legacy_receipt")
        assert registry.audit_against_ground_truth(valid_prior_keys=[legacy])["valid_prior_destruction_count"] == 1
    assert registry.audit_against_ground_truth(valid_prior_regions=units)["valid_prior_destruction_count"] == 2


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_live_event4_retirement_preserves_permuted_low_field(engine_cls, arm):
    from hegel_machine.u5.u5_adaptive_flat import _infer_high_field_retirement_guard
    from hegel_machine.u5.u5_runner import _valid_limiting_prior_units

    world = build_u5_lineage_world(suite="dev", lineage_idx=2, regime="P2_OutdatedPartialPrior")
    engine = engine_cls(arm=arm, prior_pkg=world.prior_package)
    for event in world.public_events[:3]:
        engine.process_event(event)
    units = _valid_limiting_prior_units(world)
    a1 = units[0]
    assert (a1.template_id, a1.version, a1.domain_id) in engine.verified_template_domains
    event4 = world.public_events[3]
    obs = coerce_to_world_observation(event4.batches[0], len(engine.public_history))
    train, _, _ = deterministic_assessment_split(obs)
    x_batch = np.asarray(train.x_rows)
    bank = build_common_candidate_bank([*engine.public_history, obs], engine.effective_prior_pkg)
    # Inject a genuinely failed parameterization alongside the ordinary candidate bank.
    candidate = next(c for c in bank.candidates if c.template_id == a1.template_id)
    params = dict.fromkeys(candidate.fitted_params, 0.0)
    env = {role: x_batch[:, obs.feature_names.index(name)] for role, name in candidate.role_map.items()}
    pred = evaluate_grammar_ast(candidate.expanded_ast, env, params, n_rows=len(x_batch))
    rmse = float(np.sqrt(np.mean((pred - train.y_values) ** 2)))
    assert rmse > 2.5 * obs.tolerance
    failed = replace(candidate, candidate_id="failed_saturation_fit", train_rmse=rmse, fitted_params=params)
    bank = replace(bank, candidates=(*bank.candidates, failed))

    prev_x = np.vstack([o.x_rows for o in engine.domain_observations[a1.domain_id]])
    guards = _infer_high_field_retirement_guard(prev_x, x_batch)
    guard, = guards
    axis = world.physics.var_perm[0]
    assert axis != 0 and (guard["feature_idx"], guard["op"]) == (axis, ">")
    assert max(prev_x[:, axis].max(), a1.valid_x[:, axis].max()) <= guard["threshold"] < x_batch[:, axis].min()
    key = PriorInstanceKey(a1.template_id, a1.version, compute_scope_guard_digest(guards), a1.domain_id)
    engine.process_event(event4, common_banks_by_batch=[bank])
    assert engine.prior_registry.is_retired(key)
    assert engine.prior_registry.get_instance(key).scope_guards == tuple(guards)
    audit = engine.prior_registry.audit_against_ground_truth(valid_prior_regions=units)
    assert (audit["valid_prior_destruction_count"], audit["valid_prior_total"]) == (0, 3)


def test_retirement_guard_lower_tail_partial_overlap_and_no_supported_separation():
    from hegel_machine.u5.u5_adaptive_flat import _infer_high_field_retirement_guard
    from hegel_machine.u5.u5_coding_and_eb import canonical_tick_value
    from hegel_machine.u5.u5_manifest import GUARD_GRID_STEP

    prev = np.array([[0., 1.013], [1., 2.5]])
    cur = np.array([[0., 1.1], [1., 0.3], [1., 0.8]])
    guard, = _infer_high_field_retirement_guard(prev, cur)
    thr = guard["threshold"]
    assert guard == {"feature_idx": 1, "op": "<", "threshold": thr}
    assert thr == canonical_tick_value(round(thr / GUARD_GRID_STEP), GUARD_GRID_STEP)
    assert not np.any(prev[:, 1] < thr) and np.count_nonzero(cur[:, 1] < thr) == 2
    assert _infer_high_field_retirement_guard(prev[:, ::-1], cur[:, ::-1]) == [{**guard, "feature_idx": 0}]
    assert _infer_high_field_retirement_guard(prev, prev) is None
    # No canonical grid threshold can separate these rows.
    assert _infer_high_field_retirement_guard(np.array([[0.001]]), np.array([[0.009]])) is None


def test_locked_runner_scores_canonical_roles_and_exact_prior_audit() -> None:
    from hegel_machine.u5 import run_single_lineage_arm, run_u5_suite
    from hegel_machine.u5.u5_gate_evaluator import U5LineageScoreRecord, evaluate_u5_gates
    from hegel_machine.u5.u5_runner import _valid_limiting_prior_units

    world = build_u5_lineage_world(suite="dev", lineage_idx=3, regime="P2_OutdatedPartialPrior")
    assert world.event_roles[2] == "E03_B1_protected" and world.event_roles[7] == "E09_D1_early"
    result = run_single_lineage_arm(world, "U5_Tree_WithPrior")
    record = result["record"]
    events = {trace["role"]: trace for trace in result["event_traces"]}
    assert isinstance(record, U5LineageScoreRecord) and len(events) == 12
    assert result["lineage_digest"] == world.lineage_digest
    assert result["engine_contract_errors"] == 0
    for event in events.values():
        assert event["utility"] == np.mean([probe["utility"] for probe in event["probes"]])
    assert record.overall_utility == np.mean([event["utility"] for event in events.values()])
    assert record.scarce_shot_utility == np.mean([events[role]["utility"] for role in (
        "E02_A2_scarce_low", "E06_A3_post_rev", "E07_N1_scarce", "E11_A_lim_ancestor",
    )])
    assert record.event4_sibling_utility == next(p["utility"] for p in events["E04_A1_high_retro"]["probes"]
                                                if p["probe_name"] == "A2_retroactive_high_field")
    assert isinstance(record.event5_exception_recovered, bool)
    assert record.auxiliary_eval_count == sum(ev["ledger"]["auxiliary_eval_count"] for ev in events.values())
    assert record.wall_ms_total == sum(ev["ledger"]["wall_ms_total"] for ev in events.values())

    gates = evaluate_u5_gates([record], suite="confirmation", expected_n=1, g0_passed=True)
    assert gates["verdict"] == "TEST_ONLY" and gates["is_primary_decision"] is False
    assert gates["gates"]["G2"]["false_wormhole_total"] == len(world.private_metadata["false_relation_ids"])
    units = _valid_limiting_prior_units(world)
    assert gates["gates"]["G2"]["valid_prior_total"] == len(units) == 3
    for unit, name in zip(units, ("A1_low_field", "A2_low_field", "A_lim_ancestor_full"), strict=True):
        probe = next(p for group in world.sealed_event_probes.values() for p in group if p.probe_name == name)
        assert unit.domain_id == probe.domain_id and np.array_equal(unit.valid_x, probe.x_probe)
    roles = dict(world.event_roles)
    roles[1], roles[4] = roles[4], roles[1]
    with pytest.raises(ValueError, match="Missing preceding E03_B1_protected event before Event 4"):
        run_single_lineage_arm(replace(world, event_roles=roles), "U5_Tree_WithPrior")
    with pytest.raises(ValueError, match="Unknown U5 production suite"):
        run_u5_suite("small", g0_passed=True)


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
@pytest.mark.parametrize("restore_during_event4", [False, True], ids=["event2_only", "event4_reverts_event2"])
def test_odd_lineage_b1_violation_measures_event4_only(monkeypatch, engine_cls, arm, restore_during_event4):
    from hegel_machine.u5 import run_single_lineage_arm

    world = build_u5_lineage_world(suite="dev", lineage_idx=3, regime="P2_OutdatedPartialPrior")
    assert tuple(world.event_roles[i] for i in (2, 3, 4)) == (
        "E03_B1_protected", "E02_A2_scarce_low", "E04_A1_high_retro",
    )
    probe = next(p for p in world.sealed_event_probes[4] if p.probe_name == "B1_protected_full").to_public_input()
    original_process = engine_cls.process_event
    saved_model = None
    protected_predictions = None

    def process_with_b1_change(engine, event, **kwargs):
        nonlocal saved_model, protected_predictions
        result = original_process(engine, event, **kwargs)
        role = world.event_roles[event.event_idx]
        models = engine.active_domain_node_ids if isinstance(engine, U5TreeEngine) else engine.domain_models
        if role == "E03_B1_protected":
            detail = engine.predict_public_probe(probe)
            assert detail["status"] == "valid"
            protected_predictions = detail["predictions"].copy()
        elif role == "E02_A2_scarce_low":
            # Remove the actual active B1 binding after E02, before E04 starts.
            saved_model = models.pop(probe.domain_id)
            assert engine.predict_public_probe(probe)["status"] == "abstained"
        elif role == "E04_A1_high_retro":
            assert saved_model is not None and probe.domain_id not in models
            if restore_during_event4:
                models[probe.domain_id] = saved_model
                restored = engine.predict_public_probe(probe)
                assert restored["status"] == "valid"
                np.testing.assert_array_equal(restored["predictions"], protected_predictions)
        return result

    monkeypatch.setattr(engine_cls, "process_event", process_with_b1_change)
    result = run_single_lineage_arm(world, arm)
    assert result["record"].sibling_b_noninterference_violations == int(restore_during_event4)


def test_production_runner_cannot_pass_with_an_engine_contract_error(monkeypatch) -> None:
    from hegel_machine.u5 import u5_runner
    from types import SimpleNamespace

    def fake_world(*, suite, lineage_idx, regime):
        return SimpleNamespace(suite=suite, lineage_idx=lineage_idx, regime=regime)

    def fake_run(world, arm, **_):
        treatment = arm == "U5_Tree_WithPrior"
        return {
            "record": u5_runner.U5LineageScoreRecord(
                world.lineage_idx, world.regime, arm, 0.8 if treatment else 0.7,
                event4_sibling_utility=0.8 if treatment else 0.7, false_relation_revoked=int(treatment),
                false_relation_total=int(treatment), valid_prior_total=int(treatment),
            ),
            "engine_contract_errors": int(treatment and world.lineage_idx == 0 and world.regime.startswith("P2")),
        }

    monkeypatch.setattr(u5_runner, "build_u5_lineage_world", fake_world)
    monkeypatch.setattr(u5_runner, "run_single_lineage_arm", fake_run)
    result = u5_runner.run_u5_suite("dev", g0_passed=True, record_traces=False)
    assert len(result["results"]) == 16 * 4 * 4 and result["engine_contract_errors"] == 1
    report = result["gates"]
    assert report["is_primary_decision"] and report["verdict"] == "FAIL"
    assert all(report["gates"][g]["passed"] for g in ("G1", "G2", "G3", "G4"))
    assert not report["gates"]["G0"]["passed"]


def test_engine_eb_keeps_selected_joint_curvature_without_recomputing(monkeypatch) -> None:
    from hegel_machine.u5 import u5_adaptive_flat as flat
    from hegel_machine.u5.u5_coding_and_eb import EmpiricalBayesRhoResult

    r_mat = np.array([[2.0]])
    result = EmpiricalBayesRhoResult(
        0.5, 3, {"p": 1.0}, (1.0,), 0.0, True, None, {}, {0.5: {"valid": True, "reason": None}}, r_mat, True,
    )
    monkeypatch.setattr(flat, "run_eb_rho_selection_full", lambda **_: result)

    def unexpected_curvature(*_args, **_kwargs):
        pytest.fail("The engine must retain the already-paid EB curvature")

    monkeypatch.setattr(flat, "estimate_conditional_robust_source_prec_sqrt", unexpected_curvature)
    assert flat.run_eb_rho_selection() == (0.5, {"p": 1.0}, None)
    rho, params, reason, matrix, fields = flat.run_eb_candidate_precision(flat.run_eb_rho_selection)
    assert (rho, params, reason) == (0.5, {"p": 1.0}, None)
    assert matrix is r_mat and fields["precision_valid"] and fields["eb_laplace_valid"]
    assert fields["precision_kind"] == "eb_joint_robust_posterior"


def _trace_event_predictions(monkeypatch, engine):
    """Count each executed predictor once, including calls that abstain before wire execution."""
    from collections import Counter
    from hegel_machine.u5 import u5_adaptive_flat as flat, u5_tree_engine as tree

    module = tree if isinstance(engine, U5TreeEngine) else flat
    calls = Counter()
    wrong_candidate_charges = []
    active_ledger = None
    prediction_depth = 0

    def wrap_prediction(owner, name):
        original = getattr(owner, name)

        def predict(*args, **kwargs):
            nonlocal prediction_depth
            if active_ledger is None:
                return original(*args, **kwargs)
            if prediction_depth == 0:
                calls["predictions"] += 1
            prediction_depth += 1
            try:
                return original(*args, **kwargs)
            finally:
                prediction_depth -= 1

        monkeypatch.setattr(owner, name, predict)

    def check_helper_charges(owner, name):
        original = getattr(owner, name)

        def audited(*args, **kwargs):
            if active_ledger is None:
                return original(*args, **kwargs)
            before = calls["predictions"]
            aux = active_ledger.auxiliary_eval_count
            verifies = active_ledger.verify_count
            candidates = active_ledger.candidate_eval_count
            result = original(*args, **kwargs)
            # Only a held-out assessment uses a verification. Every other prediction
            # inside these three helpers must have its own auxiliary charge.
            expected = calls["predictions"] - before - (active_ledger.verify_count - verifies)
            assert active_ledger.auxiliary_eval_count - aux == expected, name
            assert active_ledger.candidate_eval_count == candidates, name
            calls[name] += expected
            return result

        monkeypatch.setattr(owner, name, audited)

    wrap_prediction(engine, "predict_domain_detailed")
    wrap_prediction(engine, "_candidate_prediction")
    wrap_prediction(flat, "predict_decoded_domain_with_masks")

    candidate_prediction = engine._candidate_prediction

    def check_candidate_charge(dom, model, x, *args, **kwargs):
        before = (active_ledger.candidate_eval_count, active_ledger.auxiliary_eval_count)
        # The residual evaluations use every retained training row. Archive checks
        # use the returning batch and query disambiguation uses new query points.
        retained = [obs.x_rows for obs in engine.domain_train_observations[dom]]
        on_training_rows = np.array_equal(x, np.vstack(retained))
        expected = (0, 1) if on_training_rows else (1, 0)
        try:
            return candidate_prediction(dom, model, x, *args, **kwargs)
        finally:
            delta = (active_ledger.candidate_eval_count - before[0], active_ledger.auxiliary_eval_count - before[1])
            if delta != expected:
                wrong_candidate_charges.append((dom, expected, delta))
            if on_training_rows:
                calls["residual_predictions"] += 1

    monkeypatch.setattr(engine, "_candidate_prediction", check_candidate_charge)
    check_helper_charges(module, "authorize_prior_candidate")
    check_helper_charges(module, "closure_authorized")
    if isinstance(engine, U5TreeEngine):
        check_helper_charges(engine.blanket, "execution_closure_digest")

    step_observation = engine._step_single_observation

    def audited_step(obs, ledger, **kwargs):
        nonlocal active_ledger
        active_ledger = ledger
        evaluations = ledger.auxiliary_eval_count + ledger.candidate_eval_count + ledger.verify_count
        before = calls["predictions"]
        try:
            result = step_observation(obs, ledger, **kwargs)
        finally:
            active_ledger = None
        charged = ledger.auxiliary_eval_count + ledger.candidate_eval_count + ledger.verify_count - evaluations
        assert calls["predictions"] - before <= charged
        assert not wrong_candidate_charges, wrong_candidate_charges
        calls["observations"] += 1
        return result

    monkeypatch.setattr(engine, "_step_single_observation", audited_step)
    return calls


@pytest.mark.parametrize("engine_cls,arm", [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_positive_revision_prediction_telemetry(monkeypatch, engine_cls, arm):
    from run_u5_g0_receipts import option_b_positive_revision_fixture

    # Replay the actual five G0 #13 observations and common candidate banks on each arm.
    steps = []
    original = U5TreeEngine.step

    def record_step(tree, observation, **kwargs):
        steps.append((tree, observation, deepcopy(kwargs)))
        return original(tree, observation, **kwargs)

    with monkeypatch.context() as capture:
        capture.setattr(U5TreeEngine, "step", record_step)
        assert option_b_positive_revision_fixture()["passed"]
    source = steps[0][0]
    engine = engine_cls(arm=arm, prior_pkg=source.effective_prior_pkg, budget=source.budget)
    counts = _trace_event_predictions(monkeypatch, engine)
    for _, observation, kwargs in steps:
        assert engine.step(observation, **kwargs)["action"] == "updated"
    assert counts["observations"] == 5
    assert counts["authorize_prior_candidate"] > 0 and counts["closure_authorized"] > 0
    if isinstance(engine, U5TreeEngine):
        assert counts["execution_closure_digest"] > 0
        assert len(engine.retroactive_propagations) == len(engine.trial_propagations) == 1


@pytest.mark.parametrize("engine_cls,arm", [
    (U5TreeEngine, "U5_Tree_WithPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_multievent_prediction_telemetry_and_read_only_probes(monkeypatch, engine_cls, arm):
    world = build_u5_lineage_world(suite="dev", lineage_idx=3, regime="P2_OutdatedPartialPrior")
    engine = engine_cls(arm=arm, prior_pkg=world.prior_package, oracle=world.make_active_query_oracle(U5ResourceLedger()))
    counts = _trace_event_predictions(monkeypatch, engine)
    for event in world.public_events:
        engine.process_event(event)
        before = (engine.ledger.to_dict(), engine.event_ledgers[-1].to_dict())
        for probe in world.sealed_event_probes[event.event_idx]:
            engine.predict_public_probe(probe.to_public_input())
            if isinstance(engine, U5TreeEngine):
                engine.blanket.execution_closure_digest(engine, probe.domain_id)
        assert (engine.ledger.to_dict(), engine.event_ledgers[-1].to_dict()) == before
    assert counts["observations"] == sum(len(event.batches) for event in world.public_events)
    assert counts["predictions"] > counts["observations"]
    assert counts["residual_predictions"] > 0


@pytest.mark.parametrize("engine_cls,arm", [
    (U5TreeEngine, "U5_Tree_NoPrior"), (AdaptiveFlatEngine, "AdaptiveFlat_NoPrior"),
])
def test_query_disambiguation_charges_only_invoked_predictions(monkeypatch, engine_cls, arm):
    world = build_u5_lineage_world(suite="dev", lineage_idx=3, regime="P2_OutdatedPartialPrior")
    obs = _indexed_batch()
    obs = replace(obs, x_rows=obs.x_rows[:4], y_values=obs.y_values[:4], observable_context={})
    _, template = _constant_prior_fixture()
    candidate = replace(template, template_id=None, template_version=None, proposal_source="grammar_fresh")
    bank = ProposerResult(obs.domain, obs.feature_names, (candidate, replace(candidate, candidate_id="second")), False, None)

    for fail_first, cap, expected_calls in ((True, 6, 1), (False, 6, 2), (False, 5, 0)):
        budget = replace(DEFAULT_U5_BUDGET, max_candidate_evals_per_event=cap)
        oracle_ledger = U5ResourceLedger()
        engine = engine_cls(arm=arm, budget=budget, oracle=world.make_active_query_oracle(oracle_ledger, budget))
        candidate_prediction = engine._candidate_prediction
        attempted = []

        def predict(*args, **kwargs):
            attempted.append(1)
            value = candidate_prediction(*args, **kwargs)
            if fail_first:
                raise ValueError("first query candidate failed")
            return value

        monkeypatch.setattr(engine, "_candidate_prediction", predict)
        result = engine.step(obs, common_bank=bank)
        assert len(attempted) == expected_calls
        assert result["ledger"]["candidate_eval_count"] == len(bank.candidates) + expected_calls
        assert oracle_ledger.active_query_calls == 0


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_abstention_runner_utility_and_authorized_incumbent_survival(monkeypatch, engine_cls, arm):
    """R4-P1-01 regression: runner scores 0.0 utility on trial-only abstention while authorized incumbents survive exhaustion."""
    from hegel_machine.u5 import u5_runner

    # Part A: Authorized incumbent survives frozen-budget exhaustion with action="incumbent_keep" and valid readout.
    pkg, cand = _constant_prior_fixture()
    obs_verified = _indexed_batch(1, y=[1.0] * 16)
    inc_engine = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_b_online_search")
    r_init = inc_engine.step(obs_verified, common_bank=ProposerResult(obs_verified.domain, obs_verified.feature_names, (cand,), False, None))
    assert r_init["action"] == "updated"
    inc_key = PriorInstanceKey("tpl_constant", 2, compute_scope_guard_digest(None), obs_verified.domain)
    assert inc_engine.prior_registry.has_incumbent_authority(inc_key)
    pub_inc = U5PublicProbeInput(obs_verified.domain, np.asarray(obs_verified.x_rows, dtype=float))
    pre_inc_pred = inc_engine.predict_public_probe(pub_inc)
    assert pre_inc_pred["status"] == "valid" and pre_inc_pred["predictions"] is not None

    prior_ledger = U5ResourceLedger(candidate_eval_count=DEFAULT_U5_BUDGET.max_candidate_evals_per_event)
    ev_inc = U5PublicEvent(
        event_idx=2,
        batches=(
            U5PublicDomainBatch(
                domain_id=obs_verified.domain,
                x_mat=np.asarray(obs_verified.x_rows, dtype=float),
                y_obs=np.asarray(obs_verified.y_values, dtype=float),
                feature_names=obs_verified.feature_names,
                tolerance=obs_verified.tolerance,
                noise_scale=0.2 * obs_verified.tolerance,
                evidence_ids=tuple(f"ev_inc_exhausted_{i}" for i in range(len(obs_verified.x_rows))),
            ),
        ),
    )
    inc_exhausted = inc_engine.process_event(ev_inc, common_bank_ledger=prior_ledger)
    assert inc_exhausted["batches"][0]["action"] == "incumbent_keep"
    assert inc_exhausted["batches"][0]["budget_exhausted"] is True
    post_inc_pred = inc_engine.predict_public_probe(pub_inc)
    assert post_inc_pred["status"] == "valid"
    assert post_inc_pred["certified_closure"] == pre_inc_pred["certified_closure"]
    np.testing.assert_array_equal(post_inc_pred["predictions"], pre_inc_pred["predictions"])

    # Part B: End-to-end locked runner assigns 0.0 abstention utility (0 contract/scope/closure errors)
    # when a domain that previously held a trial branch selects action="abstain" on a subsequent event.
    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    e02_idx = next(idx for idx, role in world.event_roles.items() if role == "E02_A2_scarce_low")
    a2_domain = world.physics.slot_to_public_domain["A2"]
    e04_idx = next(idx for idx, role in world.event_roles.items() if role == "E04_A1_high_retro")
    orig_process_event = engine_cls.process_event

    def spy_process_event(self, event, **kwargs):
        if event.event_idx == e02_idx:
            # Install an eligible trial branch on A2, then immediately hit abstention on a follow-up A2 batch.
            out = orig_process_event(self, event, **kwargs)
            saved_budget = self.budget
            try:
                self.budget = replace(saved_budget, max_candidate_evals_per_event=0)
                a2_batch = event.batches[0]
                follow = U5PublicEvent(
                    event_idx=event.event_idx,
                    batches=(replace(a2_batch, evidence_ids=tuple(f"{eid}_exhaust" for eid in a2_batch.evidence_ids)),),
                )
                abstain_out = orig_process_event(self, follow)
                assert abstain_out["batches"][0]["domain"] == a2_domain
                assert abstain_out["batches"][0]["action"] == "abstain"
                assert abstain_out["batches"][0]["budget_exhausted"] is True
            finally:
                self.budget = saved_budget
            return out
        return orig_process_event(self, event, **kwargs)

    monkeypatch.setattr(engine_cls, "process_event", spy_process_event)
    res = u5_runner.run_single_lineage_arm(world, arm)
    e02_trace = next(tr for tr in res["event_traces"] if tr["role"] == "E02_A2_scarce_low")
    a2_probe = next(p for p in e02_trace["probes"] if p["probe_name"] == "A2_low_field")
    assert a2_probe["status"] == "abstained"
    assert a2_probe["rmse"] is None
    assert a2_probe["utility"] == 0.0
    assert a2_probe["certified_closure"] is False
    assert e02_trace["utility"] == 0.0
    assert res["engine_contract_errors"] == 0
    assert res["record"].incorrect_closure_count == 0
    # Unrelated Event-4 B1 protected domain remains completely unaffected by A2 abstention.
    e04_trace = next(tr for tr in res["event_traces"] if tr["role"] == "E04_A1_high_retro")
    b1_probe = next(p for p in e04_trace["probes"] if p["probe_name"] == "B1_protected_full")
    assert b1_probe["status"] == "valid"
    assert res["record"].sibling_b_noninterference_violations == 0


def test_round6_robust_residual_scale_ignores_single_gross_outlier() -> None:
    from hegel_machine.u5.u5_adaptive_flat import robust_residual_scale

    small = np.array([0.02, -0.02, 0.02], dtype=float)
    assert robust_residual_scale(small) == pytest.approx(float(np.sqrt(np.mean(small ** 2))), abs=1e-12)
    contaminated = np.array([0.01, -0.015, 0.02, -0.01, 0.015, 0.01, -0.02, 3.5], dtype=float)
    assert float(np.sqrt(np.mean(contaminated ** 2))) > 1.0
    assert robust_residual_scale(contaminated) < 0.03


def test_round6_discredited_template_keys_require_zero_verifications() -> None:
    from hegel_machine.u5.u5_adaptive_flat import create_isolated_prior_registry
    from hegel_machine.u5.u5_manifest import PriorHeritagePackage, PriorTemplateIR
    from hegel_machine.u5.u5_prior_quarantine import AssessmentReceipt, PriorInstanceKey

    t_bad = PriorTemplateIR("tpl_bad", 1, ("v0",), ("mul", ("param", 0), ("var", 0)), "p0*v0", ("p0",), {"p0": (-5.0, 5.0)})
    t_good = PriorTemplateIR("tpl_good", 1, ("v0",), ("mul", ("param", 0), ("var", 0)), "p0*v0", ("p0",), {"p0": (-5.0, 5.0)})
    reg = create_isolated_prior_registry(PriorHeritagePackage("test", "P3_AdversarialGarbagePrior", (t_bad, t_good), ()))
    g = compute_scope_guard_digest(None)
    # Retire t_bad on 2 distinct domains with 0 verifications -> globally discredited
    for d in ("d_01", "d_02"):
        reg.retire_instance(PriorInstanceKey("tpl_bad", 1, g, d), "falsified", "a" * 64)
    assert reg.discredited_template_keys(min_retired_domains=2) == (("tpl_bad", 1),)
    # Verify t_good on d_01, retire on d_02 & d_03 -> must NEVER be globally discredited
    k_ok = PriorInstanceKey("tpl_good", 1, g, "d_01")
    reg.ground_trial(
        template_id="tpl_good",
        version=1,
        scope_guard_digest=g,
        domain_id="d_01",
        frozen_params_decoded={"p0": 1.0},
        source_provenance_ids=frozenset({"ev_1"}),
    )
    rcpt = AssessmentReceipt.for_assessment(
        k_ok,
        evidence_ids=("ev_1", "ev_2"),
        frozen_params_decoded={"p0": 1.0},
        assessed_n=4,
        assessment_rmse=0.01,
        tolerance=0.1,
        n_target=10,
        k_free=1,
    )
    reg.promote_to_verified(k_ok, rcpt, rho_c=0.0)
    for d in ("d_02", "d_03"):
        reg.retire_instance(PriorInstanceKey("tpl_good", 1, g, d), "falsified", "b" * 64)
    assert ("tpl_good", 1) not in reg.discredited_template_keys(min_retired_domains=2)


def test_round6_optimizer_usable_partial_preserves_honest_budget_exhausted_flag() -> None:
    import math
    from hegel_machine.u5.u5_coding_and_eb import u5_robust_fit

    x = np.linspace(0.2, 2.0, 12).reshape(-1, 1)
    y = 2.5 * x[:, 0] + 0.7

    def eval_fn(xm: np.ndarray, p: dict[str, float]) -> np.ndarray:
        return p["a"] * xm[:, 0] + p["b"]

    tight_1 = replace(DEFAULT_U5_BUDGET, max_nfev_per_solve=1)
    fit_1 = u5_robust_fit(eval_fn, x, y, 0.05, ("a", "b"), {"a": (-5.0, 5.0), "b": (-5.0, 5.0)}, budget=tight_1)
    assert fit_1.budget_exhausted is True and not math.isfinite(fit_1.nll_bits_decoded)

    tight_8 = replace(DEFAULT_U5_BUDGET, max_nfev_per_solve=8)
    fit_8 = u5_robust_fit(eval_fn, x, y, 0.05, ("a", "b"), {"a": (-5.0, 5.0), "b": (-5.0, 5.0)}, budget=tight_8)
    if fit_8.budget_exhausted:
        assert math.isfinite(fit_8.nll_bits_decoded)


def test_round6_trial_link_nonprior_sublation_propagates_without_closure() -> None:
    from hegel_machine.u5 import u5_runner

    world = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P2_OutdatedPartialPrior")
    res = u5_runner.run_single_lineage_arm(world, "U5_Tree_WithPrior")
    assert len(res["trial_propagations"]) >= 1
    assert all(p["certified_closure"] is False for p in res["trial_propagations"])
    assert res["record"].event4_sibling_utility > 0.60
    assert res["record"].sibling_b_noninterference_violations == 0
    assert res["record"].incorrect_closure_count == 0
    assert res["record"].valid_prior_destroyed == 0
    assert res["record"].false_relation_revoked == res["record"].false_relation_total == 1


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_round6_cache_reuse_does_not_bypass_unrevoked_abundant_relation(engine_cls, arm) -> None:
    from hegel_machine.u5 import u5_runner

    world = build_u5_lineage_world(suite="dev", lineage_idx=1, regime="P2_OutdatedPartialPrior")
    res = u5_runner.run_single_lineage_arm(world, arm)
    assert res["record"].false_relation_revoked == res["record"].false_relation_total == 1
    assert res["record"].valid_prior_destroyed == 0
    assert res["engine_contract_errors"] == 0


def test_r6_p1_01_nonprior_retro_zero_incorrect_closure_and_p4_b1_protected() -> None:
    from hegel_machine.u5 import u5_runner

    # P1 lin=0 Tree_NoPrior: retroactive non-prior propagation must not falsely certify closure
    w_p1 = build_u5_lineage_world(suite="dev", lineage_idx=0, regime="P1_ValidAbstractPrior")
    res_p1 = u5_runner.run_single_lineage_arm(w_p1, "U5_Tree_NoPrior")
    assert len(res_p1["retroactive_propagations"]) >= 1
    assert all(p["certified_closure"] is False for p in res_p1["retroactive_propagations"])
    assert res_p1["record"].incorrect_closure_count == 0
    assert res_p1["record"].sibling_b_noninterference_violations == 0

    # P4 lin=6 Tree_NoPrior: abundant protected sibling B1 must not be overwritten by a worse sublation
    w_p4 = build_u5_lineage_world(suite="dev", lineage_idx=6, regime="P4_PairedContamination")
    res_p4 = u5_runner.run_single_lineage_arm(w_p4, "U5_Tree_NoPrior")
    assert res_p4["record"].sibling_b_noninterference_violations == 0
    assert res_p4["record"].incorrect_closure_count == 0


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_r6_p1_02_aligned_revocation_negative_and_positive_controls(engine_cls, arm) -> None:
    from hegel_machine.u5.u5_manifest import PriorHeritagePackage, PriorRelationIR, PriorTemplateIR
    from hegel_machine.u5.u5_shared_proposer import CandidateProposalIR

    # Exact R6-P1-02 counterexample: tau=1.0, 16 rows (12 train + 4 assess) with 2/16 (12.5%) heavy-tail
    # outliers (10.0) placed strictly on training rows. A 3-parameter relation prior (p0 + p1*x0 + p2*x1,
    # all zero -> identical predictions 0.0) has higher MDL than the 1-parameter non-prior winner (p0=0.0),
    # guaranteeing the non-prior wins and exercises the aligned robust revocation comparison!
    prior_ast = combine_additive_terms([
        make_param("p0"),
        make_binary("mul", make_param("p1"), make_var("x0")),
        make_binary("mul", make_param("p2"), make_var("x1")),
    ])
    tpl = PriorTemplateIR(
        "tpl_const_rel", 1, ("v0", "v1"),
        combine_additive_terms([
            make_param("p0"),
            make_binary("mul", make_param("p1"), make_var("v0")),
            make_binary("mul", make_param("p2"), make_var("v1")),
        ]),
        "p0 + p1*v0 + p2*v1", ("p0", "p1", "p2"),
        {"p0": (-5.0, 5.0), "p1": (-5.0, 5.0), "p2": (-5.0, 5.0)},
    )
    rel = PriorRelationIR("rel_test", "tpl_const_rel", "tpl_const_rel", "d_contam", "analogous")
    pkg = PriorHeritagePackage("r6_p1_02", "unlabeled", (tpl,), (rel,))

    x_rows = tuple((float(i + 1) * 0.25, float((i % 3) - 1) * 0.5) for i in range(16))
    probe_obs = WorldObservation(
        "ev_contam", 1, "d_contam", ("x0", "x1"), x_rows, tuple([0.0] * 16), 1.0,
        observable_context={"row_evidence_ids": [f"row_{i}" for i in range(16)]},
    )
    tr_split = deterministic_assessment_split(
        probe_obs,
        min_batch_rows=DEFAULT_U5_BUDGET.assessment_min_batch_rows,
        holdout_frac=DEFAULT_U5_BUDGET.assessment_holdout_frac,
    )[0]
    train_ids = set(tr_split.observable_context["row_evidence_ids"])
    train_positions = [i for i in range(16) if f"row_{i}" in train_ids]
    assert len(train_positions) >= 10
    y_vals = [0.0] * 16
    # Place 2/16 (12.5%) heavy-tail outliers strictly on training rows.
    y_vals[train_positions[0]] = 10.0
    y_vals[train_positions[1]] = -10.0
    obs = replace(probe_obs, y_values=tuple(y_vals))
    const_ast = make_param("p0")

    def _cand(cid: str, val: float, *, is_prior: bool, raw_rmse: float, score: float) -> CandidateProposalIR:
        if is_prior:
            return CandidateProposalIR(
                candidate_id=cid,
                proposal_source="prior_template",
                domain="d_contam",
                feature_names=("x0", "x1"),
                role_map={"v0": "x0", "v1": "x1"},
                fragment_ast=prior_ast,
                expanded_ast=prior_ast,
                expression="p0 + p1*x0 + p2*x1",
                expanded_expression="p0 + p1*x0 + p2*x1",
                shared_id=None,
                template_id="tpl_const_rel",
                template_version=1,
                relation_id="rel_test",
                shared_param_names=(),
                new_param_names=("p0", "p1", "p2"),
                expanded_param_names=("p0", "p1", "p2"),
                param_bounds={"p0": (-5.0, 5.0), "p1": (-5.0, 5.0), "p2": (-5.0, 5.0)},
                param_init={"p0": val, "p1": 0.0, "p2": 0.0},
                frozen_params={},
                fitted_params={"p0": val, "p1": 0.0, "p2": 0.0},
                additive_term_count=3,
                max_term_depth=2,
                train_rmse=raw_rmse,
                train_nll_bits=score,
                code_length_bits=40.0,
                two_part_score_bits=score + 40.0,
            )
        return CandidateProposalIR(
            candidate_id=cid,
            proposal_source="grammar_fresh",
            domain="d_contam",
            feature_names=("x0", "x1"),
            role_map={"v0": "x0"},
            fragment_ast=const_ast,
            expanded_ast=const_ast,
            expression="p0",
            expanded_expression="p0",
            shared_id=None,
            template_id=None,
            template_version=None,
            relation_id=None,
            shared_param_names=(),
            new_param_names=("p0",),
            expanded_param_names=("p0",),
            param_bounds={"p0": (-5.0, 5.0)},
            param_init={"p0": val},
            frozen_params={},
            fitted_params={"p0": val},
            additive_term_count=1,
            max_term_depth=1,
            train_rmse=raw_rmse,
            train_nll_bits=score,
            code_length_bits=10.0,
            two_part_score_bits=score + 10.0,
        )

    # Negative control: non-prior winner (p0=0.0) wins by MDL and compares against identical relation prior
    # (p0=0.0, p1=0, p2=0) under 12.5% training outliers -> comparison MUST run and MUST NOT revoke!
    eng_neg = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_a_common_candidate")
    c_win_neg = _cand("fresh_zero", 0.0, is_prior=False, raw_rmse=4.082, score=10.0)
    c_rel_neg = _cand("prior_zero_identical", 0.0, is_prior=True, raw_rmse=4.082, score=50.0)
    bank_neg = ProposerResult("d_contam", ("x0", "x1"), (c_win_neg, c_rel_neg), False, None)
    out_neg = eng_neg.step(obs, common_bank=bank_neg)
    assert out_neg["action"] == "updated"
    if isinstance(eng_neg, U5TreeEngine):
        active_tpl = eng_neg.theory_nodes[eng_neg.active_domain_node_ids["d_contam"][-1]].template_id
    else:
        active_tpl = eng_neg.domain_models["d_contam"].get("template_id")
    assert active_tpl is None, "Negative control must deploy the non-prior winner so revocation runs"
    assert out_neg["ledger"]["auxiliary_eval_count"] >= 2, "Aligned robust revocation must meter auxiliary evals"
    assert eng_neg.prior_registry.is_relation_revoked("rel_test") is False

    # Positive control: non-prior winner (p0=0.0) fits clean rows while relation prior (p0=3.5) fails -> MUST revoke!
    eng_pos = engine_cls(arm=arm, prior_pkg=pkg, eval_mode="mode_a_common_candidate")
    c_rel_bad = _cand("prior_bad_3p5", 3.5, is_prior=True, raw_rmse=5.38, score=200.0)
    bank_pos = ProposerResult("d_contam", ("x0", "x1"), (c_win_neg, c_rel_bad), False, None)
    out_pos = eng_pos.step(obs, common_bank=bank_pos)
    assert out_pos["action"] == "updated"
    assert eng_pos.prior_registry.is_relation_revoked("rel_test") is True


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_r6_p1_03_proposer_cap_with_fitted_and_unvisited_skeleton_truthful_anytime(engine_cls, arm, monkeypatch) -> None:
    from hegel_machine.u5 import u5_shared_proposer
    from hegel_machine.u5.u5_manifest import PriorHeritagePackage, PriorTemplateIR
    from hegel_machine.u5.u5_shared_proposer import CandidateProposalIR

    obs = _indexed_batch()
    cap_budget = replace(DEFAULT_U5_BUDGET, max_solves_per_event=1, max_candidate_evals_per_event=24)

    # 1. Direct proposer contract: 1 fitted skeleton + >=1 unvisited skeleton at max_solves_per_event=1
    led = U5ResourceLedger()
    pres = u5_shared_proposer.propose([obs], None, None, budget=cap_budget, ledger=led)
    assert len(pres.candidates) == 1
    assert led.solve_count == 1
    assert pres.budget_exhausted is True
    assert pres.truncated_by_budget is True
    assert pres.unvisited_skeleton_count >= 1
    assert pres.fallback_action == cap_budget.exhaustion_fallback

    # 2. Engine consumer Case A: 1 authorized non-prior fitted candidate + unvisited skeletons -> deploys cleanly
    #    under zero additional solves while truthfully reporting cap truncation.
    eng_ok = engine_cls(arm=arm, prior_pkg=None, budget=cap_budget)
    out_ok = eng_ok.step(obs)
    assert out_ok["action"] == "updated"
    assert out_ok["certified_closure"] is False
    assert out_ok["budget_exhausted"] is True
    assert out_ok["search_truncated_by_budget"] is True
    assert out_ok["unvisited_skeleton_count"] >= 1
    assert out_ok["ledger"]["solve_count"] == 1
    assert eng_ok.ledger.solve_count == 1

    # 3. Engine consumer Case B: 1 UNAUTHORIZED prior candidate on scarce 4-row batch + unvisited skeleton ->
    #    fails deployment eligibility and invokes frozen abstain fallback truthfully.
    tpl = PriorTemplateIR("tpl_unauth", 1, ("v0",), ("param", 0), "p0", ("p0",), {"p0": (-5.0, 5.0)})
    pkg = PriorHeritagePackage("r6_p1_03", "unlabeled", (tpl,), ())
    scarce_obs = replace(obs, x_rows=obs.x_rows[:4], y_values=obs.y_values[:4], observable_context={})
    bad_prior_cand = CandidateProposalIR(
        candidate_id="prior_unauth",
        proposal_source="prior_template",
        domain=scarce_obs.domain,
        feature_names=scarce_obs.feature_names,
        role_map={"v0": "x0"},
        fragment_ast=make_param("p0"),
        expanded_ast=make_param("p0"),
        expression="p0",
        expanded_expression="p0",
        shared_id=None,
        template_id="tpl_unauth",
        template_version=1,
        relation_id=None,
        shared_param_names=(),
        new_param_names=("p0",),
        expanded_param_names=("p0",),
        param_bounds={"p0": (-5.0, 5.0)},
        param_init={"p0": 1.0},
        frozen_params={},
        fitted_params={"p0": 1.0},
        additive_term_count=1,
        max_term_depth=1,
        train_rmse=0.01,
        train_nll_bits=10.0,
        code_length_bits=10.0,
        two_part_score_bits=20.0,
    )
    trunc_bank = ProposerResult(
        scarce_obs.domain, scarce_obs.feature_names, (bad_prior_cand,),
        budget_exhausted=True, fallback_action=cap_budget.exhaustion_fallback,
        truncated_by_budget=True, unvisited_skeleton_count=1,
    )
    eng_fail = engine_cls(arm=arm, prior_pkg=pkg, budget=cap_budget, eval_mode="mode_a_common_candidate")
    out_fail = eng_fail.step(scarce_obs, common_bank=trunc_bank)
    assert out_fail["action"] == "abstain"
    assert out_fail["budget_exhausted"] is True
    assert eng_fail.predict_domain_detailed(scarce_obs.domain, scarce_obs.feature_names, scarce_obs.x_rows)["status"] == "abstained"


def test_r6_p1_04_dev_sweep_provenance_no_stale_audited_commit() -> None:
    import run_u5_dev_sweep

    src = Path(run_u5_dev_sweep.__file__).read_text(encoding="utf-8")
    assert "802ee8feff9aefae2219233ceefbd35f97c9d1a2" not in src


def test_r6_p1_03_scoped_carving_truncation_preserves_scored_pool() -> None:
    """When optional step 4b scoped-carving sub-proposer hits max_solves_per_event,
    already-scored valid candidates in scored_pool must not be discarded for abstain."""
    from hegel_machine.u5.u5_benchmark_worlds import build_u5_lineage_world
    from hegel_machine.u5.u5_runner import run_single_lineage_arm

    world = build_u5_lineage_world(suite="dev", lineage_idx=13, regime="P4_PairedContamination")
    for arm in ("U5_Tree_WithPrior", "AdaptiveFlat_WithPrior"):
        res = run_single_lineage_arm(world, arm, record_traces=True)
        e05 = next(e for e in res["event_traces"] if e["event_idx"] == 5)
        b0 = e05["batches"][0]
        assert b0["action"] != "abstain", f"{arm} unexpectedly abstained on P4 lin=13 E05"
        assert e05["utility"] > 0.80, f"{arm} utility dropped on P4 lin=13 E05: {e05['utility']}"
        if e05["ledger"]["solve_count"] >= DEFAULT_U5_BUDGET.max_solves_per_event:
            assert b0["budget_exhausted"] is True
            assert b0["search_truncated_by_budget"] is True
            assert int(b0["unvisited_skeleton_count"]) >= 1


@pytest.mark.parametrize(("engine_cls", "arm"), [
    (U5TreeEngine, "U5_Tree_WithPrior"),
    (AdaptiveFlatEngine, "AdaptiveFlat_WithPrior"),
])
def test_c7_p1_01_truncation_telemetry_exact_three_controls(engine_cls, arm) -> None:
    """Verify all three C7-P1-01 telemetry controls symmetrically on both engines:
    (1) 1-eval common_bank early-return preserves common_bank.unvisited_skeleton_count;
    (2) 2-solve/3-eval cap never double-counts fitted candidates into unvisited_skeleton_count;
    (3) Per-solve optimizer exhaustion with 0 unvisited skeletons reports truncated=False."""
    obs = _indexed_batch()
    tr_obs = deterministic_assessment_split(
        obs,
        min_batch_rows=DEFAULT_U5_BUDGET.assessment_min_batch_rows,
        holdout_frac=DEFAULT_U5_BUDGET.assessment_holdout_frac,
    )[0]
    total_skeletons = len(
        enumerate_generic_grammar_skeletons(
            tr_obs.domain, tr_obs.feature_names, np.asarray(tr_obs.x_rows, dtype=float), np.asarray(tr_obs.y_values, dtype=float)
        )
    )

    # Control 1: 1-eval cap + real common_bank (1 fitted, total_skeletons - 1 unvisited)
    b1 = replace(DEFAULT_U5_BUDGET, max_candidate_evals_per_event=1)
    led1 = U5ResourceLedger()
    bank1 = build_common_candidate_bank([obs], None, budget=b1, ledger=led1)
    assert len(bank1.candidates) == 1
    assert bank1.truncated_by_budget is True
    assert bank1.unvisited_skeleton_count == total_skeletons - 1
    eng1 = engine_cls(arm=arm, prior_pkg=None, budget=b1, eval_mode="mode_a_common_candidate")
    out1 = eng1.step(obs, common_bank=bank1, common_bank_ledger=led1)
    assert out1["action"] == "abstain"
    assert out1["budget_exhausted"] is True
    assert out1["search_truncated_by_budget"] is True
    assert out1["unvisited_skeleton_count"] == bank1.unvisited_skeleton_count

    # Control 2: 2 solves + 3 evals -> 2 fitted candidates, total_skeletons - 2 unvisited (never +1!)
    b2 = replace(DEFAULT_U5_BUDGET, max_solves_per_event=2, max_candidate_evals_per_event=3)
    eng2 = engine_cls(arm=arm, prior_pkg=None, budget=b2)
    out2 = eng2.step(obs)
    assert out2["budget_exhausted"] is True
    assert out2["search_truncated_by_budget"] is True
    assert out2["unvisited_skeleton_count"] == total_skeletons - 2

    # Control 3: all skeletons attempted, only per-solve optimizer caps hit (truncated_by_budget=False)
    bank3 = ProposerResult(
        obs.domain, obs.feature_names, (),
        budget_exhausted=True, fallback_action="abstain",
        truncated_by_budget=False, unvisited_skeleton_count=0,
    )
    eng3 = engine_cls(arm=arm, prior_pkg=None, eval_mode="mode_a_common_candidate")
    out3 = eng3.step(obs, common_bank=bank3)
    assert out3["action"] == "abstain"
    assert out3["budget_exhausted"] is True
    assert out3["search_truncated_by_budget"] is False
    assert out3["unvisited_skeleton_count"] == 0


def test_c7_p1_02_verify_code_pin_rejects_partial_receipt_and_dirty_driver(monkeypatch) -> None:
    """Verify _verify_code_pin fails closed on partial/empty u5_module_sha256 receipts
    and refuses tier1_audited_exact_pin whenever the sweep driver itself is dirty."""
    import subprocess
    import run_u5_dev_sweep
    from hegel_machine.u5.u5_manifest import manifest_sha256

    u5_dir = run_u5_dev_sweep.SRC_DIR / "hegel_machine" / "u5"
    full_hashes = {
        m: run_u5_dev_sweep._sha256_file(u5_dir / m)
        for m in run_u5_dev_sweep.EXPECTED_U5_MODULES
    }
    base_receipt = {
        "g0_overall_passed": True,
        "manifest_sha256": manifest_sha256(),
        "generated_at_utc": "2026-12-05T00:00:00+00:00",
        "u5_module_sha256": full_hashes,
    }
    fake_path = Path("/virtual/mock_g0_receipt.json")
    orig_read_text = Path.read_text
    orig_read_bytes = Path.read_bytes

    def _patch_receipt(payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        monkeypatch.setattr(
            Path, "read_text",
            lambda self, *a, **kw: raw.decode("utf-8") if self == fake_path.resolve() else orig_read_text(self, *a, **kw),
        )
        monkeypatch.setattr(
            Path, "read_bytes",
            lambda self, *a, **kw: raw if self == fake_path.resolve() else orig_read_bytes(self, *a, **kw),
        )

    # 1. Empty u5_module_sha256 map must raise RuntimeError
    _patch_receipt({**base_receipt, "u5_module_sha256": {}})
    with pytest.raises(RuntimeError, match="all 9 U5 modules"):
        run_u5_dev_sweep._verify_code_pin(fake_path)

    # 2. Partial (8/9) u5_module_sha256 map must raise RuntimeError
    partial = dict(full_hashes)
    partial.pop("u5_runner.py")
    _patch_receipt({**base_receipt, "u5_module_sha256": partial})
    with pytest.raises(RuntimeError, match="all 9 U5 modules"):
        run_u5_dev_sweep._verify_code_pin(fake_path)

    # 3. Simulated dirty sweep driver must NOT return tier1_audited_exact_pin
    _patch_receipt(base_receipt)
    fake_head = "deadbeef" * 5
    def _mock_git(cmd, **kw):
        if cmd[:3] == ["git", "rev-parse", "HEAD"]:
            return fake_head + "\n"
        if "src/hegel_machine/u5" in cmd:
            return ""
        if "scripts/run_u5_dev_sweep.py" in cmd:
            return " M scripts/run_u5_dev_sweep.py\n"
        return ""
    monkeypatch.setattr(subprocess, "check_output", _mock_git)
    prov_dirty = run_u5_dev_sweep._verify_code_pin(fake_path, audited_commit=fake_head)
    assert prov_dirty["git_u5_dirty"] is False
    assert prov_dirty["git_driver_dirty"] is True
    assert prov_dirty["audit_status"] == "pending_exact_pin_tier1_audit"

    # 4. Clean U5 + clean driver + matching audited_commit -> tier1_audited_exact_pin
    monkeypatch.setattr(
        subprocess, "check_output",
        lambda cmd, **kw: (fake_head + "\n") if cmd[:3] == ["git", "rev-parse", "HEAD"] else "",
    )
    prov_clean = run_u5_dev_sweep._verify_code_pin(fake_path, audited_commit=fake_head)
    assert prov_clean["git_u5_dirty"] is False
    assert prov_clean["git_driver_dirty"] is False
    assert prov_clean["audit_status"] == "tier1_audited_exact_pin"








