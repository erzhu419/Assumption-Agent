"""Comprehensive pytest suite for Hegel Machine M11.0, M11.1, and M11.2 Core Theory Evolution Engine."""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from hegel_machine.cognition import m11_dialectical_engine
from hegel_machine.cognition.m11_contracts import (
    M11_ABLATION_ARMS,
    M11_REQUIRED_PROMOTION_RELATIONS,
    ConservativeExtensionCert,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    WorldObservation,
    is_certificate_currently_valid,
)
from hegel_machine.cognition.m11_dialectical_engine import (
    CandidateProposal,
    DialecticalRevisionEngine,
    build_conservative_extension_certificate,
)
from hegel_machine.cognition.m11_revision_blanket import (
    ContradictionEngine,
    DynamicRevisionBlanket,
    _obligation_passes_retention,
    verify_blanket_equivalence_with_full_reverify,
    verify_per_candidate_blanket_parity,
)
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    RevisionTransaction,
    evaluate_basis_term,
)


def _make_obs(
    evidence_id: str,
    step_index: int,
    domain: str,
    feature_names: tuple[str, ...],
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    tolerance: float,
    *,
    is_interventional: bool = False,
    intervened_var: str | None = None,
    noise_std_hint: float | None = None,
) -> WorldObservation:
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(-1, 1)
    return WorldObservation(
        evidence_id=evidence_id,
        step_index=step_index,
        domain=domain,
        feature_names=feature_names,
        x_rows=tuple(tuple(float(v) for v in row) for row in x_arr),
        y_values=tuple(float(v) for v in y_arr),
        tolerance=tolerance,
        is_interventional=is_interventional,
        intervened_var=intervened_var,
        noise_std_hint=noise_std_hint,
    )


# ============================================================================
# M11.0 — Unified Theory Contract Tests
# ============================================================================


def test_m11_0_safe_basis_evaluator_and_security_whitelist() -> None:
    env = {
        "rho": np.array([1.2, 2.0, 0.8]),
        "v": np.array([0.5, 3.0, 1.5]),
        "L": np.array([2.0, 1.0, 0.5]),
        "mu": np.array([0.4, 0.0, 0.2]),  # includes exact zero to test safe division floor!
    }
    with pytest.raises((FloatingPointError, ValueError)):
        evaluate_basis_term("(rho * v * L) / mu", env)
    re_val = evaluate_basis_term("(rho * v * L) / mu", env, strict=False)
    assert isinstance(re_val, np.ndarray)
    assert np.all(np.isfinite(re_val))
    assert abs(float(re_val[0]) - 3.0) < 1e-9
    assert abs(float(re_val[2]) - 3.0) < 1e-9

    sat_val = evaluate_basis_term("tanh(sqrt(abs(v))) + log1p(v) + maximum(v, 1.0)", env)
    assert np.all(np.isfinite(sat_val))

    # Security: forbid raw eval / imports / attributes / subscripts / unknown functions
    for malicious in (
        "__import__('os').system('echo pwn')",
        "eval('1+1')",
        "rho.__class__",
        "rho[0]",
        "(lambda x: x)(rho)",
    ):
        with pytest.raises((ValueError, SyntaxError)):
            evaluate_basis_term(malicious, env)


def test_m11_0_global_theory_state_transactions_and_cold_start_checkpoint(tmp_path: Path) -> None:
    theory = GlobalTheoryState()
    node = TheoryNode(
        node_id="mech_drag_lin",
        domain="fluid",
        layer_role="mid_mechanism",
        claim="Low-speed Stokes drag F = 2.0 * v",
        basis_terms=["v"],
        weights=[2.0],
        causal_parents=["v"],
    )
    theory.upsert_node(node)
    assert "mech_drag_lin" in theory.forest.nodes

    v_vals = np.linspace(0.1, 0.5, 20)
    obs = _make_obs("ev_1", 0, "fluid", ("v",), v_vals, 2.0 * v_vals, tolerance=0.05)
    theory.append_obligation(obs)
    obl = theory.explain_obligation(obs)
    assert obl.epistemic_status == "explained"
    assert obl.residual_rmse < 1e-12
    assert obl.explanation_path == ["mech_drag_lin"]
    assert obl.bound_node_versions == {"mech_drag_lin": 1}
    assert len(obl.certificate_hash) == 16

    snap_before = theory.to_dict()
    pred_before, _, _ = theory.predict_observation(obs)

    # 1. Rollback on exception inside RevisionTransaction leaves zero mutation
    with pytest.raises(RuntimeError, match="simulated_revision_failure"):
        with RevisionTransaction(theory):
            theory.nodes["mech_drag_lin"].weights = [999.0]
            theory.nodes["mech_drag_lin"].version = 99
            theory.theory_version = 42
            raise RuntimeError("simulated_revision_failure")

    assert theory.to_dict() == snap_before
    pred_after_exc, _, _ = theory.predict_observation(obs)
    assert np.array_equal(pred_before, pred_after_exc)

    # 2. Rollback on uncommitted exit also leaves zero mutation
    with RevisionTransaction(theory):
        theory.upsert_node(
            TheoryNode(
                node_id="rogue_node",
                domain="fluid",
                layer_role="scoped_branch",
                claim="uncommitted",
                basis_terms=["1"],
                weights=[50.0],
            )
        )
    assert "rogue_node" not in theory.nodes
    assert theory.to_dict() == snap_before

    # 3. Cold-start atomic checkpoint round-trip is bit-exact
    ckpt_path = tmp_path / "m11_state_ckpt.json"
    theory.save_checkpoint(ckpt_path)
    reloaded = GlobalTheoryState.load_checkpoint(ckpt_path)
    assert reloaded.to_dict() == theory.to_dict()
    pred_reloaded, path_reloaded, ver_reloaded = reloaded.predict_observation(obs)
    assert np.array_equal(pred_before, pred_reloaded)
    assert path_reloaded == ["mech_drag_lin"]
    assert ver_reloaded == {"mech_drag_lin": 1}


def test_m11_0_conflicting_evidence_id_and_nested_context_are_transaction_safe() -> None:
    theory = GlobalTheoryState()
    obs = WorldObservation(
        "evidence", 0, "domain", ("x",), ((1.0,),), (2.0,), 0.1,
        observable_context={"instrument": {"calibration": [1.0]}},
    )
    obligation = theory.append_obligation(obs)
    assert theory.append_obligation(obs) is obligation
    before = theory.to_dict()
    with pytest.raises(ValueError):
        DialecticalRevisionEngine().hegel_step(theory, replace(obs, y_values=(3.0,)))
    assert theory.to_dict() == before

    data = obs.to_dict()
    deserialized = WorldObservation.from_dict(data)
    data["observable_context"]["instrument"]["calibration"].append(2.0)
    assert obs.observable_context["instrument"]["calibration"] == [1.0]
    assert deserialized.observable_context["instrument"]["calibration"] == [1.0]

    with RevisionTransaction(theory):
        context = theory.obligations[obs.evidence_id].observation.observable_context
        context["instrument"]["calibration"].append(3.0)
    assert theory.to_dict() == before


def test_m11_0_forest_upsert_refreshes_edges_and_rollback_restores_in_place() -> None:
    theory = GlobalTheoryState()
    forest = theory.forest
    for node_id in ("old_parent", "new_parent"):
        theory.upsert_node(TheoryNode(node_id, "domain", "mid_mechanism", "Parent"))
    original_guard = [{"field": "x", "op": "<", "value": 1.0}]
    child = TheoryNode(
        "child", "domain", "scoped_branch", "Child", scope_guard=original_guard,
        parent_node_ids=["old_parent", "new_parent"],
    )
    theory.upsert_node(child)
    before = theory.to_dict()
    changed_guard = [{"field": "x", "op": "<=", "value": 2.0}]
    with RevisionTransaction(theory):
        theory.upsert_node(replace(child, scope_guard=changed_guard, parent_node_ids=["new_parent"]))
        edges = [edge for edge in forest.local_implication_edges if edge["weaker_node_id"] == "child"]
        assert [edge["stronger_node_id"] for edge in edges] == ["new_parent"]
        assert edges[0]["scope"]["guards"] == changed_guard
        assert edges[0]["weaker_version"] == forest.nodes["child"]["version"]
    assert theory.forest is forest
    assert theory.to_dict() == before


def test_m11_0_ordered_structural_equations_and_candidate_sequence_resume(tmp_path: Path) -> None:
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine()
    equations = {
        "m": {"basis_terms": ["x"], "weights": [2.0]},
        "Y": {"basis_terms": ["m"], "weights": [3.0]},
    }
    theory.upsert_node(TheoryNode(
        "scm", "causal", "mid_mechanism", "x -> m -> Y", basis_terms=["x"], weights=[0.0],
        metadata={"structural_equations": equations},
    ))
    causal = _make_obs("causal", 0, "causal", ("x", "m"), np.array([[1.0, 0.0]]), np.array([6.0]), 0.01)
    theory.explain_obligation(causal)
    assert np.array_equal(theory.predict_observation(causal)[0], [6.0])

    x_low = np.linspace(0.05, 0.30, 20)
    low = _make_obs("low", 1, "transition", ("x",), x_low, 1.5 * x_low + 0.8 * x_low**2, 0.06)
    assert engine.hegel_step(theory, low).chosen_action == "LocalRefit"
    parent = theory.active_nodes("transition")[0]
    theory.upsert_node(replace(parent, scope_guard=[{"field": "x", "op": "<", "value": 0.4}]))
    theory.explain_obligation(low)
    assert theory.next_candidate_seq > 1

    path = tmp_path / "ordered_m11.json"
    theory.save_checkpoint(path)
    saved_equations = json.loads(path.read_text())["nodes"]["scm"]["metadata"]["structural_equations"]
    assert [pair[0] for pair in saved_equations] == ["m", "Y"]
    assert all(isinstance(part, str) for pair in saved_equations for part in pair)
    resumed = GlobalTheoryState.load_checkpoint(path)
    assert resumed.to_dict() == theory.to_dict()
    assert np.array_equal(resumed.predict_observation(causal)[0], [6.0])

    x_high = np.linspace(2.6, 4.2, 24)
    high = _make_obs("high", 2, "transition", ("x",), x_high, 1.5 * x_high + 0.8 * x_high**2, 0.18)
    warm = engine.hegel_step(theory, high)
    cold = DialecticalRevisionEngine().hegel_step(resumed, high)
    assert warm.chosen_action == cold.chosen_action == "Generalize"
    assert warm.certificate == cold.certificate
    assert warm.certificate and warm.certificate["certificate_hash"]
    assert resumed.to_dict() == theory.to_dict()
    assert np.array_equal(resumed.predict_observation(high)[0], theory.predict_observation(high)[0])


# ============================================================================
# M11.1 — Contradiction Engine & Dynamic Revision Blanket Tests
# ============================================================================


@pytest.mark.parametrize("intervened_var", ["x", "X"])
def test_m11_scm_intervention_clamps_physical_and_abstract_aliases(intervened_var: str) -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "scm", "d", "mid_mechanism", "U causes X which causes Y",
        feature_role_map={"U": "u", "X": "x"},
        metadata={"structural_equations": {"X": "U", "Y": "X"}},
    ))
    rows = ((1.0, 9.0),)
    observational = theory.predict_rows_detailed("d", ("u", "x"), rows)
    intervened = theory.predict_rows_detailed("d", ("u", "x"), rows, True, intervened_var)
    assert observational.is_valid_in_scope and observational.values[0] == 1.0
    assert intervened.is_valid_in_scope and intervened.values[0] == 9.0


def test_m11_scm_orders_equations_before_reading_observed_endogenous_columns() -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "scm", "d", "mid_mechanism", "x causes m which causes Y",
        metadata={"structural_equations": [("Y", "3*m"), ("m", "2*x")]},
    ))
    prediction = theory.predict_rows_detailed("d", ("x", "m"), ((1.0, 100.0),))
    assert prediction.is_valid_in_scope and prediction.values[0] == 6.0


@pytest.mark.parametrize("equations", [
    [("Y", "m"), ("m", "Y")],
    [("Y", "m"), ("m", "unknown")],
    [("Y", "m"), ("m", "2*x"), ("m", "3*x")],
    [("Y", "m"), ("m", "2*x"), ("M", "3*x")],
], ids=["cycle", "unresolved-reference", "duplicate-target", "duplicate-alias"])
def test_m11_scm_rejects_invalid_dependency_graphs(equations: list[tuple[str, str]]) -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "scm", "d", "mid_mechanism", "Invalid structural equations",
        feature_role_map={"M": "m"}, metadata={"structural_equations": equations},
    ))
    theory = GlobalTheoryState.from_dict(theory.to_dict())
    prediction = theory.predict_rows_detailed("d", ("x", "m"), ((1.0, 100.0),))
    assert prediction.execution_status == "EXECUTION_ERROR"
    assert prediction.valid_mask == prediction.in_scope_mask == (False,)
    assert math.isfinite(theory.total_mdl_bits())


def test_m11_1_blanket_parity_d_separation_lipschitz_and_global_expansion() -> None:
    rng = np.random.default_rng(101)
    theory = GlobalTheoryState()

    # Populate 4 independent domains + 1 wormhole-linked collider-shielded peer + 1 Lipschitz-bounded child
    for d_idx in range(4):
        dom = f"dom_{d_idx}"
        nid = f"mid_{dom}"
        nd = TheoryNode(
            node_id=nid,
            domain=dom,
            layer_role="mid_mechanism",
            claim=f"Law in {dom}",
            basis_terms=["x", "z"],
            weights=[1.5 + 0.2 * d_idx, 0.0],
            causal_parents=["x"],
            causal_edges=[("z", "x"), ("z", "Y"), ("x", "c_col"), ("w_orth", "c_col")],
            lipschitz_bound=1.2,
            metadata={
                "tolerance": 0.15,
                "wormhole_interfaces": {
                    "mid_dom_3": {"interface_vars": ["w_orth"], "lipschitz_factor": 0.9},
                }
                if d_idx == 0
                else {},
            },
        )
        theory.upsert_node(nd)
        for k in range(3):
            x_mat = rng.uniform(0.2, 1.5, size=(18, 2))
            y_vec = (1.5 + 0.2 * d_idx) * x_mat[:, 0]
            obs = _make_obs(f"ev_{dom}_{k}", d_idx * 3 + k, dom, ("x", "z"), x_mat, y_vec, tolerance=0.15)
            theory.append_obligation(obs)
            theory.explain_obligation(obs)

    # Link dom_0 <-> dom_3 over collider-shielded `w_orth` (`x -> c_col <- w_orth` => d-separated!)
    theory.add_wormhole_link("mid_dom_0", "mid_dom_3", role_map={"w_orth": "x"})

    # 1. Pre-revision discovery under `do(x)` on `dom_0`: `mid_dom_3` MUST be stopped by M6 d-separation!
    x_do = rng.uniform(-1.0, 1.0, size=(20, 2))
    obs_do = _make_obs(
        "ev_dom0_do",
        99,
        "dom_0",
        ("x", "z"),
        x_do,
        2.5 * x_do[:, 1],
        tolerance=0.15,
        is_interventional=True,
        intervened_var="x",
    )
    diag = ContradictionEngine.diagnose(theory, obs_do)
    assert diag.conflict_kind == "interventional_causal_refutation"

    pre_blanket = DynamicRevisionBlanket.discover_blanket(theory, obs_do, ["mid_dom_0"], diagnosis=diag)
    assert set(pre_blanket.b_edit_nodes) <= set(pre_blanket.b_verify_nodes) <= set(pre_blanket.b_inspect_nodes)
    assert "mid_dom_3" in pre_blanket.d_separated_stopped_nodes
    assert "mid_dom_3" not in pre_blanket.b_verify_nodes

    # 2. Candidate blanket on single-domain edit reuses 9/12 historical obligations & matches full reverify 100%
    cand_local = theory.clone()
    cand_local.nodes["mid_dom_0"].weights = [1.52, 0.0]
    cand_local.nodes["mid_dom_0"].version += 1
    cand_local.upsert_node(cand_local.nodes["mid_dom_0"])

    b_local = DynamicRevisionBlanket.compute_candidate_blanket(theory, cand_local)
    parity_local = verify_blanket_equivalence_with_full_reverify(theory, cand_local, b_local)
    assert parity_local["equivalent"] is True
    assert len(b_local.obligations_certificate_reused) == 9
    assert len(b_local.obligations_to_reverify) == 3
    assert b_local.expanded_to_global is False

    # 3. Lipschitz boundary cutoff on additive-residual child when parent perturbation is within slack
    theory_lip = GlobalTheoryState()
    anc = TheoryNode(
        node_id="anc_base",
        domain="d_lip",
        layer_role="mid_mechanism",
        claim="Base",
        basis_terms=["x"],
        weights=[2.0],
        child_node_ids=["child_res"],
        metadata={"is_router_only": True},
    )
    child = TheoryNode(
        node_id="child_res",
        domain="d_lip",
        layer_role="scoped_branch",
        claim="Child additive",
        basis_terms=["1"],
        weights=[0.5],
        parent_node_ids=["anc_base"],
        lipschitz_bound=1.0,
        metadata={"composition_mode": "additive_residual", "tolerance": 0.20},
    )
    theory_lip.upsert_node(anc)
    theory_lip.upsert_node(child)
    x_lip = np.linspace(0.1, 1.0, 15)
    obs_lip = _make_obs("ev_lip", 0, "d_lip", ("x",), x_lip, 2.0 * x_lip + 0.5, tolerance=0.20)
    theory_lip.append_obligation(obs_lip)
    theory_lip.explain_obligation(obs_lip)

    cand_small = theory_lip.clone()
    cand_small.nodes["anc_base"].weights = [2.05]  # max delta = 0.05 <= slack 0.20!
    cand_small.nodes["anc_base"].version += 1
    b_small = DynamicRevisionBlanket.compute_candidate_blanket(theory_lip, cand_small)
    assert "child_res" in b_small.b_boundary_nodes
    assert b_small.boundary_certificates["child_res"]["certified"] is True
    assert "ev_lip" in b_small.obligations_to_reverify
    assert verify_blanket_equivalence_with_full_reverify(theory_lip, cand_small, b_small)["equivalent"] is True

    # Large perturbation exceeding slack MUST refuse boundary certificate & force re-verification!
    cand_large = theory_lip.clone()
    cand_large.nodes["anc_base"].weights = [3.5]  # max delta = 1.5 > slack 0.20 -> fails retention!
    cand_large.nodes["anc_base"].version += 1
    b_large = DynamicRevisionBlanket.compute_candidate_blanket(theory_lip, cand_large)
    assert "child_res" not in b_large.b_boundary_nodes
    parity_large = verify_blanket_equivalence_with_full_reverify(theory_lip, cand_large, b_large)
    assert parity_large["equivalent"] is True
    assert parity_large["blanket_passed"] is False

    # 4. Global abstract principle edit expands cleanly to all mapped domains (`expanded_to_global=True`)
    cand_global = theory.clone()
    abs_nd = TheoryNode(
        node_id="global_law",
        domain="*",
        layer_role="abstract_principle",
        claim="Global law",
        basis_terms=["__r0"],
        weights=[1.5],
        metadata={"domain_role_maps": {"dom_0": {"__r0": "x"}, "dom_1": {"__r0": "x"}}},
    )
    cand_global.upsert_node(abs_nd)
    b_global = DynamicRevisionBlanket.compute_candidate_blanket(theory, cand_global)
    assert b_global.expanded_to_global is True
    assert verify_blanket_equivalence_with_full_reverify(theory, cand_global, b_global)["equivalent"] is True


@pytest.mark.parametrize("edit", ["fallback_guard", "router_only"])
def test_m11_1_routing_edits_invalidate_previously_unbound_nodes(edit: str) -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "z_fallback", "domain", "scoped_branch", "Old fallback", basis_terms=["1"], weights=[1.0],
        scope_guard=[{"field": "x", "op": "<", "value": 0.0}],
    ))
    theory.upsert_node(TheoryNode(
        "a_edited", "domain", "scoped_branch", "Potential fallback", basis_terms=["1"], weights=[9.0],
        scope_guard=[{"field": "x", "op": ">", "value": 10.0}] if edit == "fallback_guard" else [
            {"field": "x", "op": ">", "value": 0.0},
        ],
        metadata={"is_router_only": edit == "router_only"},
    ))
    obs = _make_obs("routing", 0, "domain", ("x",), np.array([1.0]), np.array([1.0]), 0.1)
    fallback = theory.explain_obligation(obs)
    assert fallback.execution_status == "EXTRAPOLATED_UNVERIFIED"
    assert not fallback.ever_validated

    candidate = theory.clone()
    node = candidate.nodes["a_edited"]
    if edit == "fallback_guard":
        node.scope_guard.append({"field": "x", "op": "<", "value": 20.0})
    else:
        node.metadata["is_router_only"] = False
    assert np.array_equal(candidate.predict_observation(obs)[0], [9.0])
    assert theory.domain_guard_digest("domain") != candidate.domain_guard_digest("domain")
    blanket = DynamicRevisionBlanket.compute_candidate_blanket(theory, candidate)
    assert "a_edited" in blanket.b_edit_nodes
    assert obs.evidence_id in blanket.obligations_to_reverify
    assert obs.evidence_id not in blanket.obligations_certificate_reused
    parity = verify_blanket_equivalence_with_full_reverify(theory, candidate, blanket)
    assert parity["equivalent"] is True
    assert parity["blanket_passed"] is True


def _additive_parent_theory() -> tuple[GlobalTheoryState, WorldObservation]:
    theory = GlobalTheoryState()
    for node_id in ("left", "right"):
        theory.upsert_node(TheoryNode(
            node_id, "domain", "mid_mechanism", "Additive parent", basis_terms=["1"], weights=[0.0],
            child_node_ids=["child"], metadata={"is_router_only": True},
        ))
    theory.upsert_node(TheoryNode(
        "child", "domain", "scoped_branch", "Composed prediction", basis_terms=["1"], weights=[0.0],
        parent_node_ids=["left", "right"], metadata={"composition_mode": "additive_residual"},
    ))
    obs = _make_obs("baseline", 0, "domain", ("x",), np.array([1.0]), np.array([0.0]), 0.10)
    assert theory.explain_obligation(obs).epistemic_status == "explained"
    return theory, obs


def test_m11_1_blanket_sums_all_changed_additive_parents() -> None:
    theory, obs = _additive_parent_theory()
    candidate = theory.clone()
    for node_id in ("left", "right"):
        candidate.nodes[node_id].weights[0] += 0.06
        candidate.nodes[node_id].version += 1
    blanket = DynamicRevisionBlanket.compute_candidate_blanket(theory, candidate)
    assert obs.evidence_id in blanket.obligations_to_reverify
    assert "child" not in blanket.b_boundary_nodes
    assert candidate.explain_obligation(obs, update_ledger=False).residual_rmse == pytest.approx(0.12)
    parity = verify_blanket_equivalence_with_full_reverify(theory, candidate, blanket)
    assert parity["equivalent"] is True
    assert parity["blanket_passed"] is False


def test_m11_1_ancestor_revisions_cannot_spend_the_same_slack_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    theory, baseline = _additive_parent_theory()
    engine = DialecticalRevisionEngine()

    def propose(state, *_):
        candidate = state.clone()
        candidate.nodes["left"].weights[0] += 0.06
        candidate.nodes["left"].version += 1
        return [CandidateProposal("AncestorReweight", candidate, "left")]

    monkeypatch.setattr(engine, "_collect_all_proposals", propose)
    first = _make_obs("first", 1, "domain", ("x",), np.array([2.0]), np.array([0.06]), 0.10)
    assert engine.hegel_step(theory, first).chosen_action == "AncestorReweight"
    assert theory.obligations[baseline.evidence_id].residual_rmse == pytest.approx(0.06)

    second = _make_obs("second", 2, "domain", ("x",), np.array([3.0]), np.array([0.12]), 0.10)
    report = engine.hegel_step(theory, second)
    assert report.chosen_action == "NoChange"
    assert theory.nodes["left"].weights == pytest.approx([0.06])
    assert theory.obligations[baseline.evidence_id].residual_rmse == pytest.approx(0.06)


# ============================================================================
# M11.2 — Individual Dialectical Operator Proofs
# ============================================================================


def test_m11_2_nochange_on_noise_and_local_refit_on_parameter_shift() -> None:
    rng = np.random.default_rng(202)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel")

    # Step 0: Establish initial law `y = 2.0 * v` on narrow low-v with slight estimation bias
    v0 = np.linspace(0.1, 0.4, 24)
    y0 = 2.00 * v0
    r0 = engine.hegel_step(theory, _make_obs("s0", 0, "kin", ("v",), v0, y0, tolerance=0.08))
    assert r0.chosen_action == "LocalRefit"
    assert theory.active_node_count() == 1
    shift_theory = theory.clone()

    # Step 1: Pure zero-mean white noise pushing RMSE slightly above tolerance -> MUST pick `NoChange`!
    v1 = np.linspace(0.1, 0.4, 40)
    white_noise = rng.normal(0.0, 0.09, size=v1.size)
    white_noise = white_noise - np.mean(white_noise)  # zero-mean pure white noise
    tolerance = 0.06
    white_noise *= 1.5 * tolerance / np.sqrt(np.mean(white_noise**2))
    y1 = 2.00 * v1 + white_noise
    noise_obs = _make_obs("s1_noise", 1, "kin", ("v",), v1, y1, tolerance=0.06)
    diag = ContradictionEngine.diagnose(theory, noise_obs)
    assert diag == ContradictionEngine.diagnose(theory, replace(noise_obs, noise_std_hint=0.001))
    r1 = engine.hegel_step(theory, noise_obs)
    assert r1.chosen_action == "NoChange"
    assert theory.active_node_count() == 1
    assert theory.obligations["s1_noise"].epistemic_status == "noise_compatible"
    assert r1.final_rmse == pytest.approx(1.5 * tolerance)
    assert not r1.contradiction_resolved
    assert not theory.obligations["s1_noise"].ever_validated

    # Step 2: Systematic slope calibration `2.08 * v` compatible with `s0` tolerance -> `LocalRefit`!
    v2 = np.linspace(0.2, 0.8, 25)
    y2 = 2.12 * v2
    shift_obs = _make_obs("s2_shift", 2, "kin", ("v",), v2, y2, tolerance=0.05)
    r2 = engine.hegel_step(shift_theory, shift_obs)
    assert r2.chosen_action == "LocalRefit"
    assert r2.contradiction_resolved is True
    assert shift_theory.historical_retention_rate() == 1.0

    parent = shift_theory.active_nodes("kin")[0]
    candidate = theory.clone()
    candidate.upsert_node(parent)
    previous = theory.obligations[noise_obs.evidence_id]
    revised = candidate.explain_obligation(noise_obs, update_ledger=False)
    assert previous.tolerance < revised.residual_rmse < 1.05 * previous.residual_rmse
    evaluated = engine.evaluate_candidate(theory, shift_obs, CandidateProposal("LocalRefit", candidate, parent.node_id))
    assert evaluated.gate_passed
    assert engine.hegel_step(theory, shift_obs).contradiction_resolved
    assert not theory.obligations["s1_noise"].ever_validated


def test_m11_2_ancestor_reweight_updates_shared_parent_across_branches() -> None:
    theory = GlobalTheoryState()
    anc = TheoryNode(
        node_id="anc_shared",
        domain="thermo",
        layer_role="mid_mechanism",
        claim="Shared thermal baseline a * T",
        basis_terms=["T"],
        weights=[1.5],
        child_node_ids=["br_low", "br_high"],
        metadata={"is_router_only": True},
    )
    br_low = TheoryNode(
        node_id="br_low",
        domain="thermo",
        layer_role="scoped_branch",
        claim="Low P offset",
        basis_terms=["1"],
        weights=[0.2],
        scope_guard=[{"field": "P", "op": "<", "value": 1.0}],
        parent_node_ids=["anc_shared"],
        metadata={"composition_mode": "additive_residual"},
    )
    br_high = TheoryNode(
        node_id="br_high",
        domain="thermo",
        layer_role="scoped_branch",
        claim="High P offset",
        basis_terms=["1"],
        weights=[1.2],
        scope_guard=[{"field": "P", "op": ">=", "value": 1.0}],
        parent_node_ids=["anc_shared"],
        metadata={"composition_mode": "additive_residual"},
    )
    theory.upsert_node(anc)
    theory.upsert_node(br_low)
    theory.upsert_node(br_high)

    engine = DialecticalRevisionEngine(arm="FixedGraph")
    # True shared ancestor slope is `1.8 * T` across BOTH low-P and high-P regimes!
    x_mix = np.array([[0.5, 0.3], [1.0, 0.4], [1.5, 0.2], [0.5, 1.5], [1.0, 1.8], [1.5, 2.0]])
    offsets = np.where(x_mix[:, 1] < 1.0, 0.2, 1.2)
    y_mix = 1.8 * x_mix[:, 0] + offsets
    rep = engine.hegel_step(theory, _make_obs("ev_anc", 0, "thermo", ("T", "P"), x_mix, y_mix, tolerance=0.05))
    assert rep.chosen_action == "AncestorReweight"
    assert rep.contradiction_resolved is True
    assert abs(theory.nodes["anc_shared"].weights[0] - 1.8) < 1e-3


def test_m11_ancestor_reweight_uses_only_the_winning_additive_branch() -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode("p", "d", "mid_mechanism", "p(x) = x", basis_terms=["x"], weights=[1.0]))
    for node_id, offset in [("a", 10.0), ("b", 1.0)]:
        theory.upsert_node(TheoryNode(
            node_id, "d", "scoped_branch", f"p(x) + {offset}", basis_terms=["1"], weights=[offset],
            parent_node_ids=["p"], metadata={"composition_mode": "additive_residual"},
        ))
    x = np.array([1.0, 2.0, 3.0])
    obs = _make_obs("overlap", 0, "d", ("x",), x, 2*x + 1, 0.01)
    prior = theory.predict_observation_detailed(obs)
    assert prior.explanation_path == ["p", "b"]
    np.testing.assert_array_equal(prior.values, x + 1)

    engine = DialecticalRevisionEngine(arm="FixedGraph")
    proposals = engine._propose_ancestor_reweight(theory, obs, prior.explanation_path)
    candidate = next(proposal.candidate_theory for proposal in proposals if proposal.primary_node_id == "p")
    assert candidate.nodes["p"].weights == pytest.approx([2.0], abs=1e-9)
    explanation = candidate.explain_obligation(obs, update_ledger=False)
    assert explanation.is_currently_validated and explanation.residual_rmse < 1e-9


def test_m11_2_specialize_vs_generalize_transition_prediction_and_anti_bloat() -> None:
    # True physical drag law: `F = 1.5 * v + 0.8 * v**2`
    v_low = np.linspace(0.05, 0.35, 24)
    f_low = 1.5 * v_low + 0.8 * (v_low**2)

    v_high = np.linspace(2.6, 4.2, 24)
    f_high = 1.5 * v_high + 0.8 * (v_high**2)

    v_mid_ood = np.linspace(0.9, 1.9, 25)
    f_mid_ood = 1.5 * v_mid_ood + 0.8 * (v_mid_ood**2)

    # 1. GrowingTree (downward Specialize only) vs FullHegel (upward Generalize)
    tree_theory = GlobalTheoryState()
    tree_engine = DialecticalRevisionEngine(arm="GrowingTree")
    tree_engine.hegel_step(tree_theory, _make_obs("d1_low", 0, "drag", ("v",), v_low, f_low, tolerance=0.06))
    rep_tree_hi = tree_engine.hegel_step(
        tree_theory, _make_obs("d1_high", 1, "drag", ("v",), v_high, f_high, tolerance=0.18)
    )
    assert rep_tree_hi.chosen_action == "Specialize"
    assert tree_theory.active_node_count() >= 2

    hegel_theory = GlobalTheoryState()
    hegel_engine = DialecticalRevisionEngine(arm="FullHegel")
    hegel_engine.hegel_step(hegel_theory, _make_obs("d1_low", 0, "drag", ("v",), v_low, f_low, tolerance=0.06))
    rep_hegel_hi = hegel_engine.hegel_step(
        hegel_theory, _make_obs("d1_high", 1, "drag", ("v",), v_high, f_high, tolerance=0.18)
    )
    assert rep_hegel_hi.chosen_action == "Generalize"
    assert hegel_theory.active_node_count() == 1
    assert hegel_theory.total_mdl_bits() < tree_theory.total_mdl_bits()

    # Check live ConservativeExtensionCert & limiting_case demotion
    assert len(hegel_theory.certificates) == 1
    cert = hegel_theory.certificates[0]
    assert cert.approved is True
    assert set(cert.relation_types) == set(M11_REQUIRED_PROMOTION_RELATIONS)
    limiting_nodes = [n for n in hegel_theory.nodes.values() if n.epistemic_status == "limiting_case"]
    assert len(limiting_nodes) == 1

    # Unseen transition regime OOD check: FullHegel succeeds accurately while piecewise GrowingTree fails!
    pred_hegel_ood, _, _ = hegel_theory.predict_rows("drag", ("v",), v_mid_ood.reshape(-1, 1))
    pred_tree_ood, _, _ = tree_theory.predict_rows("drag", ("v",), v_mid_ood.reshape(-1, 1))
    rmse_hegel_ood = float(np.sqrt(np.mean((f_mid_ood - pred_hegel_ood) ** 2)))
    rmse_tree_ood = float(np.sqrt(np.mean((f_mid_ood - pred_tree_ood) ** 2)))
    assert rmse_hegel_ood < 0.05
    assert rmse_tree_ood > 0.35

    # 2. Anti-bloat MDL rejection: bloated 8-term polynomial MUST be rejected by ConservativeExtensionCert!
    bloated_theory = hegel_theory.clone()
    bloated_node = TheoryNode(
        node_id="bloated_poly_8",
        domain="drag",
        layer_role="abstract_principle",
        claim="Bloated 8-term polynomial",
        basis_terms=["1", "v", "v**2", "v**3", "v**4", "v**5", "sin(v)", "cos(v)"],
        weights=[0.0, 1.5, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    bloated_theory.upsert_node(bloated_node)
    bloat_cert = build_conservative_extension_certificate(
        action="Generalize",
        prior_theory=tree_theory,
        candidate_theory=bloated_theory,
        candidate_node=bloated_node,
        parent_nodes=tree_theory.active_nodes("drag"),
        domain_obligations=list(tree_theory.obligations.values()),
        new_obs=_make_obs("d1_high", 1, "drag", ("v",), v_high, f_high, tolerance=0.18),
        initial_new_rmse=5.0,
        final_new_rmse=0.01,
    )
    assert bloat_cert.approved is False
    assert "mdl_bloat_rejected" in bloat_cert.reason


def test_m11_2_generalize_discovers_dimensionless_ratio_and_saturation() -> None:
    rng = np.random.default_rng(303)
    # 1. Dimensionless invariant `(rho * v) / mu`
    theory_re = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel")
    features = ("rho", "v", "mu")
    rho_hist = np.linspace(0.4, 0.9, 20)
    x_hist = np.column_stack([rho_hist, np.ones(20), np.ones(20)])
    y_hist = 1.0 + 2.5 * rho_hist
    engine.hegel_step(theory_re, _make_obs("re_0", 0, "pipe", features, x_hist, y_hist, 0.08))
    x1 = np.column_stack([rng.uniform(0.5, 2.0, 25), rng.uniform(0.5, 2.0, 25), rng.uniform(0.5, 2.0, 25)])
    y1 = 1.0 + 2.5 * ((x1[:, 0] * x1[:, 1]) / x1[:, 2])
    rep_re = engine.hegel_step(
        theory_re,
        _make_obs("re_1", 1, "pipe", features, x1, y1, tolerance=0.08),
    )
    assert rep_re.contradiction_resolved is True
    x_test = np.column_stack([rng.uniform(1.0, 3.0, 20), rng.uniform(1.0, 3.0, 20), rng.uniform(0.4, 1.5, 20)])
    y_test = 1.0 + 2.5 * ((x_test[:, 0] * x_test[:, 1]) / x_test[:, 2])
    y_pred, _, _ = theory_re.predict_rows("pipe", ("rho", "v", "mu"), x_test)
    assert float(np.sqrt(np.mean((y_test - y_pred) ** 2))) < 0.05

    # 2. The continuous saturation rate lies between adjacent search-grid points.
    theory_mm = GlobalTheoryState()
    rate = 1.73
    s_low = np.linspace(0.01, 0.08, 24)
    s_high = np.linspace(0.8, 5.0, 30)
    engine.hegel_step(
        theory_mm,
        _make_obs("mm_low", 0, "enzyme", ("s",), s_low, 3.0 * s_low / (1.0 + rate * s_low), tolerance=0.035),
    )
    rep_mm = engine.hegel_step(
        theory_mm,
        _make_obs("mm_high", 1, "enzyme", ("s",), s_high, 3.0 * s_high / (1.0 + rate * s_high), tolerance=0.012),
    )
    assert rep_mm.chosen_action == "Generalize"
    s_knee = np.r_[np.linspace(0.10, 0.75, 20), np.linspace(5.1, 12.0, 20)]
    y_knee_true = 3.0 * s_knee / (1.0 + rate * s_knee)
    y_knee_pred, _, _ = theory_mm.predict_rows("enzyme", ("s",), s_knee.reshape(-1, 1))
    assert float(np.sqrt(np.mean((y_knee_true - y_knee_pred) ** 2))) < 1e-4


def test_m11_2_promotion_certificate_rejects_empty_and_unimproved_evidence() -> None:
    prior = GlobalTheoryState()
    old = TheoryNode("old", "domain", "mid_mechanism", "Prior", basis_terms=["1"], weights=[1.0])
    prior.upsert_node(old)
    candidate = GlobalTheoryState()
    new = TheoryNode("new", "domain", "abstract_principle", "Candidate", basis_terms=["1"], weights=[1.05])
    candidate.upsert_node(new)
    empty = WorldObservation("empty", 0, "domain", ("x",), (), (), 0.1)
    cases = ((empty, float("inf"), 0.0), (replace(empty, x_rows=((1.0,),), y_values=(1.0,)), 0.0, 0.05))
    for obs, initial_rmse, final_rmse in cases:
        cert = build_conservative_extension_certificate(
            action="Reground", prior_theory=prior, candidate_theory=candidate, candidate_node=new,
            parent_nodes=[old], domain_obligations=[], new_obs=obs,
            initial_new_rmse=initial_rmse, final_new_rmse=final_rmse,
            retroactive_projection_passed=True,
        )
        assert not cert.approved
        assert cert.retroactive_projection_passed is None
        assert cert.residual_explanation_gain == 0.0
        assert cert.limiting_case_reduction_fidelity == 0.0
        assert not set(cert.relation_types) & (set(M11_REQUIRED_PROMOTION_RELATIONS) - {"PREDICTION_READY"})
        if not obs.x_rows:
            assert cert.novel_prediction_readiness == 0.0
            assert "PREDICTS_NEW_CASE" not in cert.relation_types


def test_m11_2_m6_projection_is_never_claimed_for_interventional_only_history(monkeypatch: pytest.MonkeyPatch) -> None:
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine()
    theory.upsert_node(TheoryNode(
        "old", "domain", "mid_mechanism", "Old X premise", basis_terms=["X"], weights=[2.0],
        causal_parents=["X"],
    ))
    rng = np.random.default_rng(405)
    prior_x = rng.normal(size=20)
    hist = _make_obs(
        "interventional_history", 0, "domain", ("X", "Z"), np.column_stack([prior_x, prior_x]),
        2.0 * prior_x, 0.10, is_interventional=True, intervened_var="Z",
    )
    assert theory.explain_obligation(hist).epistemic_status == "explained"
    intervention = rng.normal(size=(30, 2))
    current = _make_obs(
        "do_x", 1, "domain", ("X", "Z"), intervention, 2.0 * intervention[:, 1],
        0.10, is_interventional=True, intervened_var="X",
    )

    def unexpected_projection(**_):
        pytest.fail("M6 projection ran without observational history")

    monkeypatch.setattr(m11_dialectical_engine, "verify_retroactive_projection_certificate", unexpected_projection)
    build_certificate = m11_dialectical_engine.build_conservative_extension_certificate
    checked = []

    def record_certificate(**kwargs):
        cert = build_certificate(**kwargs)
        checked.append(cert)
        return cert

    monkeypatch.setattr(m11_dialectical_engine, "build_conservative_extension_certificate", record_certificate)
    initial = theory.explain_obligation(current, update_ledger=False).residual_rmse
    assert engine._propose_reground(theory, current, initial) == []
    assert len(checked) == 1
    assert checked[0].retroactive_projection_passed is None
    assert "REDUCES_TO_UNDER_SCOPE" not in checked[0].relation_types
    assert not checked[0].approved


def test_m11_2_certificate_hash_binds_metrics_projection_reason_and_inputs() -> None:
    cert = ConservativeExtensionCert(
        "cert", "Generalize", "new", ["old"], 1.0, 0.5, 0.9, -2.0, 0.8, 0.0,
        list(M11_REQUIRED_PROMOTION_RELATIONS),
        bound_node_digests={"new": "node-a"}, bound_evidence_digests={"evidence": "digest-a"},
    )
    for field, value in (
        ("novel_prediction_readiness", 0.7),
        ("max_historical_regression", 0.1),
        ("retroactive_projection_passed", True),
        ("reason", "audited"),
        ("bound_node_digests", {"new": "node-b"}),
        ("bound_evidence_digests", {"evidence": "digest-b"}),
        ("candidate_node_version", 2),
        ("candidate_semantic_digest", "changed-semantics"),
        ("candidate_guard_digest", "changed-guard"),
        ("verifier_version", "m11_v3"),
    ):
        assert replace(cert, certificate_hash="", **{field: value}).certificate_hash != cert.certificate_hash


def test_m11_2_reground_causal_premise_replacement_with_retroactive_projection() -> None:
    rng = np.random.default_rng(404)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel")

    # Step 0: Confounded observational data `Z -> X, Z -> Y` (`X = 0.9*Z + eps`, `Y = 2.2*Z + eps`)
    z_obs = rng.normal(0.0, 1.0, size=60)
    x_obs = 0.9 * z_obs + rng.normal(0.0, 0.03, size=60)
    y_obs = 2.2 * z_obs + rng.normal(0.0, 0.03, size=60)
    obs_0 = _make_obs("c_obs", 0, "med", ("X", "Z"), np.column_stack([x_obs, z_obs]), y_obs, tolerance=0.20)
    r0 = engine.hegel_step(theory, obs_0)
    assert r0.contradiction_resolved is True
    # Initial parsimonious hypothesis picks primary collinear surface cue `X`
    init_node = theory.active_nodes("med")[0]
    assert "X" in init_node.causal_parents

    # Step 1: Interventional `do(X)` breaks `Z -> X` (`X _||_ Z`)!
    z_int = rng.normal(0.0, 1.0, size=50)
    x_do = rng.uniform(-2.5, 2.5, size=50)
    y_do = 2.2 * z_int + rng.normal(0.0, 0.03, size=50)
    obs_1 = _make_obs(
        "c_do_x",
        1,
        "med",
        ("X", "Z"),
        np.column_stack([x_do, z_int]),
        y_do,
        tolerance=0.15,
        is_interventional=True,
        intervened_var="X",
    )
    r1 = engine.hegel_step(theory, obs_1)
    assert r1.chosen_action == "Reground"
    assert r1.contradiction_resolved is True
    assert r1.certificate is not None
    assert r1.certificate["retroactive_projection_passed"] is True
    projection = theory.nodes[r1.certificate["candidate_node_id"]].metadata["retroactive_projection_certificate"]
    assert projection["certified"] is True and projection["evaluated_bins"] > 0

    # The projection preserves the old observation under the four-state ledger.
    assert theory.nodes[init_node.node_id].epistemic_status == "limiting_case"
    assert theory.obligations["c_obs"].epistemic_status == "explained"
    regrounded = theory.nodes[r1.certificate["candidate_node_id"]]
    assert regrounded.epistemic_level == "L2_interventional_invariant"
    assert ("Z", "X") not in regrounded.causal_edges

    # Unseen `do(X)` test probe passes cleanly
    x_ood = np.column_stack([rng.uniform(-3.0, 3.0, 30), rng.normal(0.0, 1.2, 30)])
    y_ood = 2.2 * x_ood[:, 1]
    y_pred_ood, _, _ = theory.predict_rows("med", ("X", "Z"), x_ood, is_interventional=True, intervened_var="X")
    assert float(np.sqrt(np.mean((y_ood - y_pred_ood) ** 2))) < 0.08


def test_m11_2_unify_cross_domain_wormhole_transfer_and_collapse() -> None:
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel")

    # Establish unified nonlinear law `1.4 * v + 0.9 * v**2` in `aero`
    v_a = np.linspace(0.1, 0.4, 20)
    v_b = np.linspace(2.0, 4.0, 20)
    engine.hegel_step(
        theory,
        _make_obs("aero_1", 0, "aero", ("v",), v_a, 1.4 * v_a + 0.9 * (v_a**2), tolerance=0.05),
    )
    engine.hegel_step(
        theory,
        _make_obs("aero_2", 1, "aero", ("v",), v_b, 1.4 * v_b + 0.9 * (v_b**2), tolerance=0.15),
    )

    shared = theory.clone()
    same_law = _make_obs("same_law", 2, "peer", ("q",), v_b, 1.4 * v_b + 0.9 * v_b**2, 0.10)
    rep_shared = engine.hegel_step(shared, same_law)
    assert rep_shared.chosen_action == "Unify"
    assert rep_shared.certificate and rep_shared.certificate["approved"]
    shared_node = shared.nodes[rep_shared.certificate["candidate_node_id"]]
    assert shared_node.domain == "*"
    assert set(shared_node.metadata["domain_role_maps"]) == {"aero", "peer"}

    # Sparse target domain `hydro` with renamed features `(noise_s, flow_q)` obeying `2.1 * flow_q + 0.6 * flow_q**2`!
    q_sparse = np.array([0.2, 0.8, 1.5, 2.4, 3.2, 4.0])
    s_distract = np.array([1.1, -0.4, 0.7, -1.2, 0.3, 0.9])
    y_hydro = 2.1 * q_sparse + 0.6 * (q_sparse**2)
    rep_unify = engine.hegel_step(
        theory,
        _make_obs(
            "hydro_sparse",
            2,
            "hydro",
            ("noise_s", "flow_q"),
            np.column_stack([s_distract, q_sparse]),
            y_hydro,
            tolerance=0.10,
        ),
    )
    assert rep_unify.chosen_action == "Unify"
    assert rep_unify.contradiction_resolved is True

    # Predict unseen broad-range `hydro` points accurately
    q_test = np.linspace(0.5, 4.5, 25)
    s_test = np.linspace(-2.0, 2.0, 25)
    y_test_true = 2.1 * q_test + 0.6 * (q_test**2)
    y_test_pred, _, _ = theory.predict_rows("hydro", ("noise_s", "flow_q"), np.column_stack([s_test, q_test]))
    assert float(np.sqrt(np.mean((y_test_true - y_test_pred) ** 2))) < 0.05

    # Now test `Collapse` directly when an active unified principle coexists with >=2 redundant `scoped_branch` children
    collapse_theory = GlobalTheoryState()
    uni_parent = TheoryNode(
        node_id="uni_parent",
        domain="optics",
        layer_role="mid_mechanism",
        claim="Unified refraction law 1.2 * x + 0.5 * x**2",
        basis_terms=["x", "x**2"],
        weights=[1.2, 0.5],
    )
    b1 = TheoryNode(
        node_id="red_b1",
        domain="optics",
        layer_role="scoped_branch",
        claim="Low branch",
        basis_terms=["x", "x**2"],
        weights=[1.2, 0.5],
        scope_guard=[{"field": "x", "op": "<", "value": 1.0}],
        parent_node_ids=["uni_parent"],
    )
    b2 = TheoryNode(
        node_id="red_b2",
        domain="optics",
        layer_role="scoped_branch",
        claim="High branch",
        basis_terms=["x", "x**2"],
        weights=[1.2, 0.5],
        scope_guard=[{"field": "x", "op": ">=", "value": 1.0}],
        parent_node_ids=["uni_parent"],
    )
    collapse_theory.upsert_node(uni_parent)
    collapse_theory.upsert_node(b1)
    collapse_theory.upsert_node(b2)
    mdl_before = collapse_theory.total_mdl_bits()
    active_before = collapse_theory.active_node_count()
    assert active_before == 3

    x_conf = np.linspace(0.1, 3.0, 30)
    y_conf = 1.2 * x_conf + 0.5 * (x_conf**2)
    confirm = _make_obs("opt_conf", 2, "optics", ("x",), x_conf, y_conf, tolerance=0.08)
    assert engine.hegel_step(collapse_theory.clone(), confirm).chosen_action != "Collapse"
    for idx, x_hist in enumerate((np.linspace(0.2, 0.8, 12), np.linspace(1.3, 1.9, 12))):
        y_hist = 1.2 * x_hist + 0.5 * x_hist**2
        hist = _make_obs(f"opt_hist_{idx}", idx, "optics", ("x",), x_hist, y_hist, tolerance=0.08)
        assert collapse_theory.explain_obligation(hist).epistemic_status == "explained"
    rep_col = engine.hegel_step(collapse_theory, confirm)
    assert rep_col.chosen_action == "Collapse"
    assert rep_col.certificate and rep_col.certificate["approved"]
    assert rep_col.certificate["mdl_compression_delta"] < 0.0
    assert rep_col.historical_retention_rate == 1.0
    assert collapse_theory.active_node_count() == 1
    assert collapse_theory.total_mdl_bits() < mdl_before - 8.0
    assert collapse_theory.nodes["red_b1"].epistemic_status == "collapsed"
    assert collapse_theory.nodes["red_b2"].epistemic_status == "collapsed"


def test_m11_unify_extends_a_shared_quadratic_to_a_third_domain() -> None:
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel")
    for domain, feature in [("a", "x_a"), ("b", "x_b")]:
        theory.upsert_node(TheoryNode(
            f"law_{domain}", domain, "mid_mechanism", "Quadratic law",
            basis_terms=[feature, f"{feature}**2"], weights=[1.4, 0.9],
            scope_guard=[] if domain == "a" else [{"field": feature, "op": "<", "value": 1.0}],
        ))
    low = np.linspace(0.1, 0.8, 10)
    high = np.linspace(2.0, 4.0, 12)

    def quadratic(x: np.ndarray) -> np.ndarray:
        return 1.4 * x + 0.9 * x**2

    history = [
        _make_obs("a_low", 0, "a", ("x_a",), low, quadratic(low), 0.01),
        _make_obs("b_low", 1, "b", ("x_b",), low, quadratic(low), 0.01),
        _make_obs("b_high", 2, "b", ("x_b",), high, quadratic(high), 0.01),
    ]
    for batch in history[:2]:
        assert theory.explain_obligation(batch).is_currently_validated
    promoted = engine.hegel_step(theory, history[2])
    assert promoted.chosen_action == "Unify"
    assert promoted.certificate and promoted.certificate["approved"]
    shared_id = promoted.certificate["candidate_node_id"]
    old_maps = {domain: dict(mapping) for domain, mapping in theory.nodes[shared_id].metadata["domain_role_maps"].items()}
    assert set(old_maps) == {"a", "b"}
    assert all(theory.nodes[f"law_{domain}"].epistemic_status == "limiting_case" for domain in old_maps)

    incoming = _make_obs(
        "c", 3, "c", ("noise", "renamed_c"), np.column_stack([np.cos(high), high]), quadratic(high), 0.01,
    )
    transferred = engine.hegel_step(theory, incoming)
    assert transferred.chosen_action == "Unify" and transferred.contradiction_resolved
    assert transferred.final_rmse < 1e-9
    assert transferred.blanket_reverified_count == len(history) + 1
    shared = theory.nodes[shared_id]
    assert shared.layer_role == "abstract_principle" and shared.epistemic_status == "active"
    maps = shared.metadata["domain_role_maps"]
    assert maps == {**old_maps, "c": {next(iter(old_maps["a"])): "renamed_c"}}
    for batch in [*history, incoming]:
        checked = theory.obligations[batch.evidence_id]
        assert checked.is_currently_validated and checked.residual_rmse < 1e-9
        assert checked.bound_node_versions[shared_id] == shared.version


@pytest.mark.parametrize("arm", ["FullHegel", "WormholeDAG"])
def test_symbolic_mechanism_unify_transfers_to_sparse_domain(arm: str) -> None:
    expression = "A * exp(-k * u_0) * sin(w * u_0 + phi) + c"
    source_params = {"A": 1.8, "k": 0.19, "w": 2.3, "phi": 0.35, "c": 0.4}
    target_params = {**source_params, "A": 3.1, "c": -0.7}
    x_source = np.linspace(0.0, 7.0, 72)
    x_sparse = np.array([0.15, 1.70, 3.10, 4.45])
    source = _make_obs(
        "train_a", 0, "A", ("u_0",), x_source, evaluate_basis_term(expression, {"u_0": x_source, **source_params}), 0.02,
    )
    target = _make_obs(
        "train_c", 1, "C", ("q_0", "q_1"), np.column_stack([-0.25 - 0.1 * x_sparse, x_sparse]),
        evaluate_basis_term(expression, {"u_0": x_sparse, **target_params}), 0.005,
    )

    def discovery_patch(snapshot, obs, *_):
        feature = "u_0" if obs.domain == "A" else "q_1"
        return TheoryPatch(
            snapshot.theory_sha256(), "Specialize", (), domain=obs.domain,
            proposed_expression=expression, feature_role_map={"u_0": feature},
            linear_parameters=("A", "c"), nonlinear_parameters=("k", "w", "phi"),
            parameter_constraints={"A": (0.0, 4.0), "k": (0.0, 1.0), "w": (0.25, 5.0), "phi": (-np.pi, np.pi)},
            proposed_guard=({"field": feature, "op": ">=", "value": 0.0},),
        )

    local_engine = DialecticalRevisionEngine(arm="EqualExprLocal", external_proposer=discovery_patch)
    local = GlobalTheoryState()
    assert local_engine.hegel_step(local, source).chosen_action == "Specialize"
    donor, = local.active_nodes("A")
    assert donor.layer_role == "scoped_branch"
    inherited = SymbolicMechanism.from_dict(donor.metadata["symbolic_mechanism"])
    assert inherited.parameter_values == pytest.approx(source_params, abs=1e-7)
    full = local.clone()
    engine = DialecticalRevisionEngine(arm=arm)
    report = engine.hegel_step(full, target)
    assert report.chosen_action == "Unify" and report.contradiction_resolved, report.candidate_scores
    transferred, = full.active_nodes("C")
    assert transferred.wormhole_peer_ids == [donor.node_id]
    assert transferred.metadata["transferred_from"] == donor.node_id
    assert transferred.feature_role_map == {"__r0": "q_1"}
    assert transferred.scope_guard == [{"field": "q_1", "op": ">=", "value": 0.0}]
    assert not full.active_nodes("*")
    outside = full.predict_rows_detailed("C", target.feature_names, [[0.3, -0.1]])
    assert outside.execution_status == "OUT_OF_SCOPE"
    calibrated = SymbolicMechanism.from_dict(transferred.metadata["symbolic_mechanism"])
    assert calibrated.parameter_values == pytest.approx(target_params, abs=1e-7)
    for name in inherited.nonlinear_parameters:
        value = inherited.parameter_values[name]
        assert calibrated.parameter_constraints[name] == (value, value)

    # Also offer the local control the same expression and role assignment in C.
    local_report = local_engine.hegel_step(local, target)
    assert local_report.chosen_action == "Specialize" and local_report.contradiction_resolved
    assert local.active_nodes("C")[0].metadata["symbolic_mechanism"]["expression"] == expression
    x_ood = np.linspace(0.6, 8.0, 100)
    x_ood_rows = np.column_stack([np.cos(x_ood), x_ood])
    truth = evaluate_basis_term(expression, {"u_0": x_ood, **target_params})
    prediction = full.predict_rows_detailed("C", target.feature_names, x_ood_rows)
    local_prediction = local.predict_rows_detailed("C", target.feature_names, x_ood_rows)
    assert prediction.is_valid_in_scope
    assert np.sqrt(np.mean((prediction.values - truth)**2)) < 0.05
    assert local_prediction.is_valid_in_scope
    assert np.sqrt(np.mean((local_prediction.values - truth)**2)) > 0.05

    repeated = replace(target, evidence_id="confirm_c", step_index=2)
    confirmation = engine.hegel_step(local.clone(), repeated)
    assert confirmation.initial_rmse <= repeated.tolerance
    assert "Unify" in confirmation.candidate_scores


@pytest.mark.parametrize("guard_feature", ["u", "temperature"])
def test_r3_guarded_basis_donor_requires_a_mapped_guard(guard_feature) -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "donor", "A", "scoped_branch", "Scoped quadratic",
        basis_terms=["u**2"], weights=[1.0],
        scope_guard=[{"field": guard_feature, "op": ">=", "value": 0.0}],
    ))
    x = np.array([0.3, 2.0, 3.4, 5.0])
    obs = _make_obs("sparse_c", 0, "C", ("q0", "q1"), np.column_stack([-np.ones(len(x)), x]), x**2, 0.01)
    report = DialecticalRevisionEngine(arm="WormholeDAG").hegel_step(theory, obs)
    if guard_feature == "temperature":
        assert "Unify" not in report.candidate_scores
    else:
        assert report.chosen_action == "Unify" and report.contradiction_resolved
        transferred, = theory.active_nodes("C")
        assert transferred.scope_guard == [{"field": "q1", "op": ">=", "value": 0.0}]
        pred = theory.predict_rows_detailed("C", obs.feature_names, [[-1.0, -0.3]])
        assert pred.execution_status == "OUT_OF_SCOPE"


def test_symbolic_mechanism_unify_promotes_shared_and_extends_third_domain() -> None:
    expression = "A * (1 - exp(-k * u_0)) + b * u_0"
    mechanism = SymbolicMechanism(expression, ("A", "b"), ("k",), {"k": (0.0, 1.0)}, {"A": 2.5, "b": 0.15, "k": 0.5})

    def truth(x: np.ndarray) -> np.ndarray:
        return evaluate_basis_term(expression, {"u_0": x, **mechanism.parameter_values})

    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel")
    low = np.linspace(0.1, 0.8, 10)
    high = np.linspace(2.0, 8.0, 16)
    history = []
    for step, domain in enumerate(("A", "B")):
        feature = f"x_{domain}"
        theory.upsert_node(TheoryNode(
            f"law_{domain}", domain, "abstract_principle" if domain == "A" else "scoped_branch",
            expression, basis_terms=[expression], feature_role_map={"u_0": feature},
            scope_guard=[] if domain == "A" else [{"field": feature, "op": "<", "value": 1.0}],
            metadata={"symbolic_mechanism": mechanism.to_dict()},
        ))
        batch = _make_obs(f"low_{domain}", step, domain, (feature,), low, truth(low), 0.01)
        assert theory.explain_obligation(batch).is_currently_validated
        history.append(batch)

    incoming = _make_obs("high_B", 2, "B", ("x_B",), high, truth(high), 0.01)
    unification_patch = TheoryPatch(theory.theory_sha256(), "Unify", ("law_A",), domain="B")
    diagnosis = ContradictionEngine.diagnose(theory, incoming)
    patched, = engine._apply_external_patch(theory, incoming, diagnosis, unification_patch, float("inf"))
    assert patched.certificate and patched.certificate.approved
    assert patched.candidate_theory.nodes["law_B"].limiting_case_of == patched.primary_node_id
    promoted = engine.hegel_step(theory, incoming)
    assert promoted.chosen_action == "Unify" and promoted.certificate and promoted.certificate["approved"]
    shared, = theory.active_nodes()
    assert shared.domain == "*" and shared.layer_role == "abstract_principle"
    assert shared.weights == []
    shared_mechanism = SymbolicMechanism.from_dict(shared.metadata["symbolic_mechanism"])
    assert shared_mechanism.expression == "A * (1 - exp(-k * __r0)) + b * __r0"
    assert shared_mechanism.parameter_values == mechanism.parameter_values
    for domain in ("A", "B"):
        archived = theory.nodes[f"law_{domain}"]
        assert archived.epistemic_status == "limiting_case" and archived.limiting_case_of == shared.node_id
    history.append(incoming)

    initial_nodes = set(theory.nodes)
    for step, domain in enumerate(("C", "D"), start=3):
        previous_version = shared.version
        feature = f"x_{domain}"
        batch = _make_obs(
            f"high_{domain}", step, domain, ("noise", feature), np.column_stack([np.cos(high), high]), truth(high), 0.01,
        )
        extended = engine.hegel_step(theory, batch)
        assert extended.chosen_action == "Unify" and extended.contradiction_resolved
        assert set(theory.nodes) == initial_nodes
        shared, = theory.active_nodes()
        assert shared.version == previous_version + 1
        assert shared.metadata["domain_role_maps"][domain] == {"__r0": feature}
        history.append(batch)

    assert shared.metadata["domain_role_maps"] == {domain: {"__r0": f"x_{domain}"} for domain in "ABCD"}
    assert shared.metadata["symbolic_mechanism"] == shared_mechanism.to_dict()
    for batch in history:
        checked = theory.obligations[batch.evidence_id]
        assert checked.is_currently_validated and checked.residual_rmse < 1e-9
        assert checked.bound_node_versions == {shared.node_id: shared.version}


def test_symbolic_mechanism_ancestor_reweight_propagates_to_unseen_fourth_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expression = "A * (1 - exp(-k * __r0)) + b * __r0"
    params = {"A": 2.5, "b": 0.15, "k": 0.5}
    prior = SymbolicMechanism(expression, ("A", "b"), ("k",), {"k": (0.0, 1.0)}, {**params, "k": 0.37})
    role_maps = {domain: {"__r0": f"x_{domain}"} for domain in "ABCD"}

    def truth(x: np.ndarray) -> np.ndarray:
        return evaluate_basis_term(expression, {"__r0": x, **params})

    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "shared", "*", "abstract_principle", expression, basis_terms=[expression],
        metadata={"symbolic_mechanism": prior.to_dict(), "domain_role_maps": role_maps},
    ))
    low = np.linspace(0.02, 0.22, 12)
    train_a = _make_obs("train_a", 0, "A", ("x_A",), low, truth(low), 0.06)
    train_b = _make_obs(
        "train_b", 1, "B", ("noise", "x_B"), np.column_stack([np.sin(low), low]), truth(low), 0.06,
    )
    for batch in (train_a, train_b):
        assert theory.explain_obligation(batch).is_currently_validated

    x_ood = np.linspace(1.0, 9.0, 71).reshape(-1, 1)
    before = theory.predict_rows_detailed("D", ("x_D",), x_ood)
    assert before.is_valid_in_scope and before.explanation_path == ["shared"]
    assert np.sqrt(np.mean((before.values - truth(x_ood[:, 0]))**2)) > 0.1
    wide = np.linspace(0.3, 8.0, 32)
    counterexample = _make_obs("counter_c", 2, "C", ("x_C",), wide, truth(wide), 0.02)
    control = theory.clone()
    control_report = DialecticalRevisionEngine(arm="WormholeDAG").hegel_step(control, counterexample)
    assert control_report.chosen_action != "AncestorReweight"
    np.testing.assert_array_equal(control.predict_rows_detailed("D", ("x_D",), x_ood).values, before.values)
    refit_rows = []
    fit = m11_dialectical_engine.fit_symbolic_mechanism

    def record_fit(mechanism, feature_names, x_rows, y_values, **kwargs):
        if "residual_scale" in kwargs:
            refit_rows.append(np.column_stack((x_rows, y_values)))
        return fit(mechanism, feature_names, x_rows, y_values, **kwargs)

    monkeypatch.setattr(m11_dialectical_engine, "fit_symbolic_mechanism", record_fit)
    engine = DialecticalRevisionEngine(arm="FullHegel")
    report = engine.hegel_step(theory, counterexample)
    assert report.chosen_action == "AncestorReweight" and report.contradiction_resolved
    assert report.initial_rmse > counterexample.tolerance
    fitted_rows, = refit_rows
    np.testing.assert_allclose(fitted_rows, np.column_stack([np.r_[wide, low, low], truth(np.r_[wide, low, low])]))
    revised, = theory.active_nodes()
    assert revised.node_id == "shared" and revised.version == 2
    assert revised.metadata["domain_role_maps"] == role_maps
    assert SymbolicMechanism.from_dict(revised.metadata["symbolic_mechanism"]).parameter_values == pytest.approx(params)
    assert {obligation.domain for obligation in theory.obligations.values()} == {"A", "B", "C"}
    for batch in (train_a, train_b, counterexample):
        checked = theory.obligations[batch.evidence_id]
        assert checked.is_currently_validated and checked.bound_node_versions == {"shared": revised.version}
    after = theory.predict_rows_detailed("D", ("x_D",), x_ood)
    assert after.is_valid_in_scope and after.explanation_path == before.explanation_path
    assert np.sqrt(np.mean((after.values - truth(x_ood[:, 0]))**2)) < 0.01


@pytest.mark.parametrize("graph", ["one_child", "overlap", "two_paths"])
def test_r3_symbolic_ancestor_fits_the_executed_residual_rows(graph, monkeypatch) -> None:
    theory = GlobalTheoryState()
    mechanism = SymbolicMechanism("A * x", ("A",), parameter_values={"A": 1.0})
    theory.upsert_node(TheoryNode(
        "p", "d", "mid_mechanism", "Shared slope", basis_terms=["A * x"],
        metadata={"symbolic_mechanism": mechanism.to_dict(), "is_router_only": True},
    ))
    if graph == "two_paths":
        for nid, offset in (("left", 2.0), ("right", 5.0)):
            theory.upsert_node(TheoryNode(
                nid, "d", "mid_mechanism", nid, basis_terms=["1"], weights=[offset],
                parent_node_ids=["p"], metadata={"composition_mode": "additive_residual", "is_router_only": True},
            ))
    if graph != "one_child":
        theory.upsert_node(TheoryNode(
            "a", "d", "scoped_branch", "Ordinary residual path",
            basis_terms=["z"], weights=[-8.0 if graph == "overlap" else 3.0],
            parent_node_ids=["p"], metadata={"composition_mode": "additive_residual"},
        ))
    theory.upsert_node(TheoryNode(
        "c", "d", "scoped_branch", "Winning residual path", basis_terms=["z"], weights=[3.0],
        parent_node_ids=["left", "right"] if graph == "two_paths" else ["p"],
        scope_guard=[{"field": "z", "op": ">=", "value": 0.0}] if graph != "one_child" else [],
        metadata={"composition_mode": "additive_residual"},
    ))

    historical_rows = np.array([[1e-9, 1.0], [2e-9, 4.0]])
    current_rows = np.array([[1.0, 1.0], [2.0, 4.0], [6.0, 2.0], [3.0, 7.0]])
    if graph == "two_paths":
        current_rows[1, 1] *= -1.0

    def observations(eid, step, rows):
        x, z = rows.T
        multiplicities = np.where((graph == "two_paths") & (z >= 0), 2, 1)
        targets = 2 * multiplicities * x + 3 * z + 7 * (multiplicities == 2)
        return _make_obs(eid, step, "d", ("x", "z"), rows, targets, 0.01), multiplicities

    history, history_counts = observations("old", 0, historical_rows)
    new, new_counts = observations("new", 1, current_rows)
    assert theory.explain_obligation(history).is_currently_validated
    assert theory.explain_obligation(new, update_ledger=False).residual_rmse > new.tolerance

    fitted_scales = []
    fit = m11_dialectical_engine.fit_symbolic_mechanism

    def record_fit(*args, **kwargs):
        if "residual_scale" in kwargs:
            fitted_scales.append(kwargs["residual_scale"])
        return fit(*args, **kwargs)

    monkeypatch.setattr(m11_dialectical_engine, "fit_symbolic_mechanism", record_fit)
    report = DialecticalRevisionEngine(arm="FixedGraph").hegel_step(theory, new)
    assert report.chosen_action == "AncestorReweight" and report.contradiction_resolved
    assert report.final_rmse < 1e-6
    assert theory.obligations["old"].is_currently_validated
    assert theory.nodes["p"].metadata["symbolic_mechanism"]["parameter_values"]["A"] == pytest.approx(2.0)
    scales, = fitted_scales
    np.testing.assert_array_equal(scales, np.r_[new_counts, history_counts])


def test_r3_shared_symbolic_local_fork_keeps_the_peer_prediction() -> None:
    theory = GlobalTheoryState()
    shared = SymbolicMechanism("A * u", ("A",), parameter_constraints={"A": (0.0, 6.0)}, parameter_values={"A": 2.0})
    theory.upsert_node(TheoryNode(
        "shared", "*", "abstract_principle", "Shared slope",
        basis_terms=[shared.expression], feature_role_map={"u": "fallback"},
        metadata={"symbolic_mechanism": shared.to_dict(), "domain_role_maps": {"a": {"u": "x_a"}, "b": {"u": "x_b"}}},
    ))
    a = np.linspace(0.25, 5.0, 16)
    b_old = np.array([0.0, 1e-9, 2e-9])
    b_new = np.linspace(0.5, 6.0, 19)
    old_a = _make_obs("a_old", 0, "a", ("x_a",), a, 2 * a, 0.01)
    old_b = _make_obs("b_old", 1, "b", ("x_b",), b_old, 2 * b_old, 0.01)
    new_b = _make_obs("b_new", 2, "b", ("fallback", "x_b"), np.column_stack([np.sin(b_new), b_new]), 4 * b_new, 0.01)
    for obs in (old_a, old_b):
        assert theory.explain_obligation(obs).is_currently_validated
    before = theory.predict_observation_detailed(old_a).values.tobytes()
    report = DialecticalRevisionEngine(arm="FullHegel").hegel_step(theory, new_b)
    assert report.chosen_action == "LocalRefit" and report.contradiction_resolved, report.candidate_scores
    assert report.final_rmse < 1e-6
    assert theory.predict_observation_detailed(old_a).values.tobytes() == before
    assert theory.nodes["shared"].metadata["domain_role_maps"] == {"a": {"u": "x_a"}}
    assert theory.nodes["shared"].metadata["symbolic_mechanism"] == shared.to_dict()
    fork, = theory.active_nodes("b")
    assert fork.feature_role_map == {"u": "x_b"}
    assert [node.node_id for node in theory.routing_candidates_for_domain("b")] == [fork.node_id]
    fitted = SymbolicMechanism.from_dict(fork.metadata["symbolic_mechanism"])
    assert fitted.parameter_values == pytest.approx({"A": 4.0})
    assert replace(fitted, parameter_values={"A": 2.0}) == shared


def test_r3_verification_receipts_survive_rollback_and_cold_reload(tmp_path: Path) -> None:
    theory = GlobalTheoryState()
    obs = _make_obs("unresolved", 0, "d", ("x",), np.array([1.0, 2.0]), np.array([3.0, 4.0]), 0.01)
    theory.append_observation(obs)
    for i in range(6):
        with theory.transaction():
            assert not theory.explain_obligation(obs, update_ledger=False).is_currently_validated
            theory.verification_receipts.record("rejected_candidate_work", evidence_id=obs.evidence_id, candidate_id=str(i))
    before = theory.verification_receipts.events
    counts = theory.verification_receipts.counts()
    loaded = GlobalTheoryState.load_checkpoint(theory.save_checkpoint(tmp_path / "theory.json"))
    assert len(before) == len(loaded.verification_receipts.events) == 12
    assert loaded.verification_receipts.events == before
    assert loaded.verification_receipts.counts() == counts == {"explain_obligation": 6, "rejected_candidate_work": 6}
    assert loaded.verification_receipts.record("explain_obligation", evidence_id=obs.evidence_id) == "m11v_13"


def test_m11_2_wormhole_dag_keeps_good_local_fit_and_repairs_refuted_transfer() -> None:
    initial = GlobalTheoryState()
    peer = TheoryNode("peer", "source", "mid_mechanism", "Peer law", basis_terms=["v"], weights=[2.2])
    initial.upsert_node(peer)
    rng = np.random.default_rng(505)
    z = rng.normal(size=40)
    y = 2.2 * z + rng.normal(0.0, 0.04, size=z.size)
    proxy = y / 2.2 + rng.normal(0.0, 0.01, size=z.size)
    obs = _make_obs("obs", 0, "target", ("Z", "X"), np.column_stack([z, proxy]), y, tolerance=0.08)
    do_z = rng.normal(size=40)
    do_x = rng.uniform(-3.0, 3.0, size=do_z.size)
    intervention = _make_obs(
        "do", 1, "target", ("Z", "X"), np.column_stack([do_z, do_x]), 2.2 * do_z, 0.08,
        is_interventional=True, intervened_var="X",
    )
    outcomes = {}
    for arm in ("GrowingTree", "WormholeDAG"):
        state = initial.clone()
        engine = DialecticalRevisionEngine(arm=arm)
        report = engine.hegel_step(state, obs)
        assert report.chosen_action == "LocalRefit"
        assert state.active_nodes("target")[0].causal_parents == ["Z"]
        outcomes[arm] = engine.hegel_step(state, intervention)
    assert outcomes["WormholeDAG"].contradiction_resolved
    assert outcomes["WormholeDAG"].final_rmse == outcomes["GrowingTree"].final_rmse

    initial.upsert_node(TheoryNode(
        "proxy", "target", "mid_mechanism", "Previously transferred peer law", basis_terms=["__r0"],
        weights=[2.2], feature_role_map={"__r0": "X"}, causal_parents=["X"],
        metadata={"wormhole_skeleton_digest": "proxy-skeleton"},
    ))
    initial.add_wormhole_link("peer", "proxy", role_map={"__r0": "X"})
    assert initial.explain_obligation(obs).epistemic_status == "explained"
    repair = DialecticalRevisionEngine(arm="WormholeDAG").hegel_step(initial, intervention)
    assert repair.chosen_action in {"LocalRefit", "Specialize"}
    assert repair.contradiction_resolved
    assert repair.historical_retention_rate == 1.0
    assert initial.explain_obligation(obs, update_ledger=False).residual_rmse <= obs.tolerance


def test_m11_2_acquire_observation_disambiguates_competing_hypotheses() -> None:
    # True hidden law: Michaelis-Menten saturation `y = 4.0 * x / (1.0 + 1.0 * x)`
    # On narrow `[0.02, 0.32]`, quadratic `a*x + b*x**2` and rational `4*x/(1+x)` both fit within `0.04`
    # with nearly identical loss, while diverging dramatically for `x > 0.5`!
    rng = np.random.default_rng(707)
    queried_batches: list[list[tuple[float, ...]]] = []

    def oracle_fn(
        domain: str,
        feature_names: tuple[str, ...],
        query_x_rows: list[tuple[float, ...]],
        is_interventional: bool,
        intervened_var: str | None,
    ) -> list[float]:
        assert domain == "kinetics"
        assert feature_names == ("x",)
        queried_batches.append(query_x_rows)
        return [float(4.0 * row[0] / (1.0 + 1.0 * row[0])) for row in query_x_rows]

    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(
        arm="FullHegel",
        active_query_oracle=oracle_fn,
        tie_margin=0.25,
    )

    x_init = np.linspace(0.02, 0.08, 12)
    y_init = 4.0 * x_init / (1.0 + x_init) + rng.normal(0.0, 0.008, size=x_init.size)
    engine.hegel_step(
        theory,
        _make_obs("kin_0", 0, "kinetics", ("x",), x_init, y_init, tolerance=0.03),
    )

    x_ambig = np.linspace(0.15, 0.34, 14)
    y_ambig = 4.0 * x_ambig / (1.0 + x_ambig) + rng.normal(0.0, 0.010, size=x_ambig.size)
    rep = engine.hegel_step(
        theory,
        _make_obs("kin_1", 1, "kinetics", ("x",), x_ambig, y_ambig, tolerance=0.04),
    )
    assert rep.chosen_action == "AcquireObservation"
    assert rep.active_queries_issued == 1
    assert rep.query_changed_winner is True
    assert len(queried_batches) == 1

    # Disambiguated theory must accurately predict high-x saturation plateau `x in [1.5, 4.0]` (where quadratic collapses!)
    x_plateau = np.linspace(1.5, 4.0, 15)
    y_plateau_true = 4.0 * x_plateau / (1.0 + x_plateau)
    y_plateau_pred, _, _ = theory.predict_rows("kinetics", ("x",), x_plateau.reshape(-1, 1))
    assert float(np.sqrt(np.mean((y_plateau_true - y_plateau_pred) ** 2))) < 0.12


@pytest.mark.parametrize("outcome", ["rejected", "exception", "still_tied"])
def test_m11_2_active_query_persists_through_all_candidate_outcomes(
    monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    queried = []
    received = []

    def oracle(domain, features, rows, is_interventional, intervened_var):
        queried.extend(rows)
        received.extend([2.0 * row[0] for row in rows] if outcome == "still_tied" else [99.0] * len(rows))
        return received

    def external_proposer(*_):
        raise RuntimeError("proposal failed after query")

    theory = GlobalTheoryState()
    stable = _make_obs("stable", -1, "control", ("x",), np.array([1.0]), np.array([2.0]), 0.01)
    theory.upsert_node(TheoryNode("stable_node", "control", "mid_mechanism", "Stable", basis_terms=["x"], weights=[2.0]))
    stable_binding = theory.explain_obligation(stable)
    theory_hash = theory.theory_sha256()
    theory_structure = theory._serialize_forest()
    engine = DialecticalRevisionEngine(
        active_query_oracle=oracle, tie_margin=0.25, external_proposer=external_proposer,
    )

    def propose(state, current, diagnosis, blanket, initial_rmse):
        terms_and_weights = (("x", 1.0), ("x**2", 10.0))
        if "ambiguous_active_query" in state.obligations:
            if outcome == "exception":
                state.upsert_node(TheoryNode("aborted", "domain", "mid_mechanism", "Partial proposal"))
                return engine._propose_from_external_hook(state, current, diagnosis, blanket, initial_rmse)
            if outcome == "still_tied":
                terms_and_weights = (("x", 2.0), ("x + 0.0 * x**2", 2.0))
        proposals = []
        for term, weight in terms_and_weights:
            candidate = state.clone()
            node = TheoryNode(term, "domain", "mid_mechanism", term, basis_terms=[term], weights=[weight])
            candidate.upsert_node(node)
            proposals.append(CandidateProposal("LocalRefit", candidate, node.node_id))
        return proposals

    monkeypatch.setattr(engine, "_collect_all_proposals", propose)
    obs = _make_obs("ambiguous", 0, "domain", ("x",), np.zeros(8), np.zeros(8), 0.01)
    if outcome == "exception":
        with pytest.raises(RuntimeError, match="proposal failed after query"):
            engine.hegel_step(theory, obs)
        assert theory.obligations[obs.evidence_id].epistemic_status == "unresolved"
        assert theory.theory_sha256() == theory_hash
        assert theory._serialize_forest() == theory_structure
    else:
        report = engine.hegel_step(theory, obs)
        assert report.active_queries_issued == 1
        assert report.chosen_action == ("LocalRefit" if outcome == "still_tied" else "NoChange")
        assert report.query_changed_winner is False
        assert obs.evidence_id in theory.obligations
        assert report.total_obligations == 3
    assert "aborted" not in theory.forest.nodes
    assert queried
    assert theory.verification_receipts.counts()["active_query"] == 1
    assert set(theory.nodes) == ({"stable_node", "x"} if outcome == "still_tied" else {"stable_node"})
    obligation = theory.obligations["ambiguous_active_query"]
    assert obligation.observation.x_rows == tuple(queried)
    assert obligation.observation.y_values == tuple(received)
    assert obligation.epistemic_status == ("explained" if outcome == "still_tied" else "unresolved")
    assert len(obligation.observation_digest) == 64
    preserved = theory.obligations[stable.evidence_id]
    assert preserved.ever_validated
    assert preserved.first_validated_at == stable_binding.first_validated_at == stable.step_index


def test_m11_2_all_ablation_arms_instantiate_and_run_cleanly() -> None:
    x_a = np.linspace(0.1, 0.5, 15)
    x_b = np.linspace(1.5, 3.0, 15)
    obs_a = _make_obs("arm_a", 0, "d", ("x",), x_a, 2.0 * x_a + 0.7 * (x_a**2), tolerance=0.08)
    obs_b = _make_obs("arm_b", 1, "d", ("x",), x_b, 2.0 * x_b + 0.7 * (x_b**2), tolerance=0.15)

    for arm in M11_ABLATION_ARMS:
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm=arm)
        r_a = eng.hegel_step(th, obs_a)
        r_b = eng.hegel_step(th, obs_b)
        assert r_a.total_obligations == 1
        assert r_b.total_obligations == 2


def test_m11_2_flat_archive_uses_affine_fit_and_retains_validated_cases() -> None:
    x = np.linspace(0.1, 1.0, 25)
    old = _make_obs("old", 0, "domain", ("x",), x, 2.0 * x, 0.05)
    changed = _make_obs("new", 1, "domain", ("x",), x, 3.0 * x, 0.05)
    archive = GlobalTheoryState()
    tree = GlobalTheoryState()
    archive_engine = DialecticalRevisionEngine(arm="FlatArchive")
    archive_engine.hegel_step(archive, old)
    DialecticalRevisionEngine(arm="GrowingTree").hegel_step(tree, old)
    assert archive.active_nodes("domain")[0].basis_terms == tree.active_nodes("domain")[0].basis_terms == ["x"]
    assert archive.active_nodes("domain")[0].weights == tree.active_nodes("domain")[0].weights
    report = archive_engine.hegel_step(archive, changed)
    assert report.chosen_action == "NoChange"
    assert not report.contradiction_resolved
    assert archive.explain_obligation(old, update_ledger=False).residual_rmse <= old.tolerance


def test_m11_1_all_seven_contradiction_diagnosis_classes() -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(
        TheoryNode(
            node_id="n_lin",
            domain="d1",
            layer_role="mid_mechanism",
            claim="Linear",
            basis_terms=["x"],
            weights=[2.0],
            causal_parents=["x"],
        )
    )
    x0 = np.linspace(0.1, 0.5, 20)
    obs0 = _make_obs("e0", 0, "d1", ("x",), x0, 2.0 * x0, tolerance=0.06)
    theory.append_obligation(obs0)
    theory.explain_obligation(obs0)

    # 1. noise_only
    assert ContradictionEngine.diagnose(theory, obs0).conflict_kind == "noise_only"

    # 2. parametric_shift
    x_sh = np.linspace(0.2, 0.6, 20)
    obs_shift = _make_obs("e_shift", 1, "d1", ("x",), x_sh, 2.15 * x_sh, tolerance=0.04)
    assert ContradictionEngine.diagnose(theory, obs_shift).conflict_kind == "parametric_shift"

    # 3. localized_regime_exception
    x_hi = np.linspace(2.5, 4.0, 20)
    obs_loc = _make_obs("e_loc", 2, "d1", ("x",), x_hi, 2.0 * x_hi + 1.5 * (x_hi**2), tolerance=0.10)
    assert ContradictionEngine.diagnose(theory, obs_loc).conflict_kind == "localized_regime_exception"

    # 4. cross_domain_unification_opportunity
    theory_u = GlobalTheoryState()
    theory_u.upsert_node(
        TheoryNode(
            node_id="n_quad",
            domain="src_dom",
            layer_role="abstract_principle",
            claim="Quad",
            basis_terms=["v", "v**2"],
            weights=[1.5, 0.8],
        )
    )
    q_arr = np.linspace(0.2, 3.0, 15)
    obs_u = _make_obs("e_u", 0, "dst_dom", ("q",), q_arr, 2.0 * q_arr + 0.9 * (q_arr**2), tolerance=0.08)
    assert ContradictionEngine.diagnose(theory_u, obs_u).conflict_kind == "cross_domain_unification_opportunity"

    # 5. shared_ancestor_failure
    theory_anc = GlobalTheoryState()
    theory_anc.upsert_node(
        TheoryNode(
            node_id="anc",
            domain="da",
            layer_role="mid_mechanism",
            claim="Anc",
            basis_terms=["x"],
            weights=[1.0],
            child_node_ids=["c1", "c2"],
            metadata={"is_router_only": True},
        )
    )
    theory_anc.upsert_node(
        TheoryNode(
            node_id="c1",
            domain="da",
            layer_role="scoped_branch",
            claim="C1",
            basis_terms=["1"],
            weights=[0.5],
            scope_guard=[{"field": "x", "op": "<", "value": 2.0}],
            parent_node_ids=["anc"],
            metadata={"composition_mode": "additive_residual"},
        )
    )
    theory_anc.upsert_node(
        TheoryNode(
            node_id="c2",
            domain="da",
            layer_role="scoped_branch",
            claim="C2",
            basis_terms=["1"],
            weights=[1.5],
            scope_guard=[{"field": "x", "op": ">=", "value": 2.0}],
            parent_node_ids=["anc"],
            metadata={"composition_mode": "additive_residual"},
        )
    )
    xa = np.linspace(0.2, 1.5, 16)
    obs_anc = _make_obs("e_anc", 0, "da", ("x",), xa, 1.7 * xa + 0.5, tolerance=0.05)
    assert ContradictionEngine.diagnose(theory_anc, obs_anc).conflict_kind == "shared_ancestor_failure"

    # 6. multi_branch_generalization_opportunity
    theory_mb = GlobalTheoryState()
    theory_mb.upsert_node(
        TheoryNode(
            node_id="b_lo",
            domain="dmb",
            layer_role="scoped_branch",
            claim="Lo",
            basis_terms=["x"],
            weights=[1.0],
            scope_guard=[{"field": "x", "op": "<", "value": 1.0}],
        )
    )
    theory_mb.upsert_node(
        TheoryNode(
            node_id="b_hi",
            domain="dmb",
            layer_role="scoped_branch",
            claim="Hi",
            basis_terms=["1", "x"],
            weights=[-2.0, 4.0],
            scope_guard=[{"field": "x", "op": ">=", "value": 1.0}],
        )
    )
    xm = np.linspace(0.6, 1.6, 16)
    obs_mb = _make_obs("e_mb", 0, "dmb", ("x",), xm, 1.0 * xm + 0.9 * (xm**2), tolerance=0.05)
    assert ContradictionEngine.diagnose(theory_mb, obs_mb).conflict_kind == "multi_branch_generalization_opportunity"


def test_m11_2_external_proposer_and_blanket_vs_full_stream_parity() -> None:
    def ext_hook(theory, obs, diagnosis, blanket):
        # Propose both a bloated 7-term candidate (must be rejected!) and a compact trigonometric law `sin(x)`
        common = {
            "base_theory_sha256": theory.theory_sha256(),
            "operation": "Generalize",
            "target_node_ids": tuple(node.node_id for node in theory.active_nodes(obs.domain)),
        }
        return [
            {
                **common,
                "basis_terms": ["1", "x", "x**2", "x**3", "x**4", "x**5", "cos(x)"],
                "claim": "Bloated external",
            },
            {
                **common,
                "basis_terms": ["sin(x)"],
                "claim": "Compact external wave law",
            },
        ]

    th_ext = GlobalTheoryState()
    eng_ext = DialecticalRevisionEngine(arm="FullHegel", external_proposer=ext_hook)
    x_limiting = np.linspace(0.02, 0.25, 20)
    limiting = _make_obs("wave_limiting", 0, "wave", ("x",), x_limiting, 2.5 * np.sin(x_limiting), tolerance=0.05)
    assert DialecticalRevisionEngine().hegel_step(th_ext, limiting).chosen_action == "LocalRefit"
    xw = np.linspace(0.1, 3.0, 30)
    rep_ext = eng_ext.hegel_step(th_ext, _make_obs("wave_0", 1, "wave", ("x",), xw, 2.5 * np.sin(xw), tolerance=0.05))
    assert rep_ext.chosen_action == "Generalize"
    assert th_ext.active_nodes("wave")[0].basis_terms == ["sin(x)"]

    # Stream parity check: `use_blanket=True` vs `use_blanket=False` across 3 domains
    stream = [
        _make_obs(f"st_{d}_{k}", d * 2 + k, f"dom_{d}", ("x",), np.linspace(0.1 + 0.2 * k, 1.0 + 0.5 * k, 15), (1.2 + d) * np.linspace(0.1 + 0.2 * k, 1.0 + 0.5 * k, 15) + 0.4 * (np.linspace(0.1 + 0.2 * k, 1.0 + 0.5 * k, 15) ** 2), tolerance=0.08)
        for d in range(3)
        for k in range(2)
    ]
    th_b = GlobalTheoryState()
    th_f = GlobalTheoryState()
    eng_b = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    eng_f = DialecticalRevisionEngine(arm="FullHegel", use_blanket=False)
    reps_b = [eng_b.hegel_step(th_b, o) for o in stream]
    reps_f = [eng_f.hegel_step(th_f, o) for o in stream]

    assert [r.chosen_action for r in reps_b] == [r.chosen_action for r in reps_f]
    assert sum(r.blanket_reused_cert_count for r in reps_b) > 0
    assert sum(r.blanket_reused_cert_count for r in reps_f) == 0
    x_probe = np.linspace(0.3, 2.2, 20).reshape(-1, 1)
    for d in range(3):
        pb, _, _ = th_b.predict_rows(f"dom_{d}", ("x",), x_probe)
        pf, _, _ = th_f.predict_rows(f"dom_{d}", ("x",), x_probe)
        assert np.allclose(pb, pf, atol=1e-12)


@pytest.mark.parametrize(("term", "guard", "status"), [
    ("missing", [], "EXECUTION_ERROR"),
    ("sqrt(-1)", [], "EXECUTION_ERROR"),
    ("log1p(-1.01)", [], "EXECUTION_ERROR"),
    ("x / 0", [], "EXECUTION_ERROR"),
    ("exp(1000)", [], "NONFINITE"),
    ("0", [{"field": "x", "op": "<", "value": 0.0}], "EXTRAPOLATED_UNVERIFIED"),
])
def test_m11_round2_invalid_predictions_cannot_preserve_evidence_or_certify(term, guard, status) -> None:
    prior = GlobalTheoryState()
    old = TheoryNode("old", "d", "mid_mechanism", "Explicit zero", basis_terms=["0"], weights=[1.0])
    prior.upsert_node(old)
    history = _make_obs("valid_zero", 0, "d", ("x",), np.array([1.0, 2.0]), np.zeros(2), 0.01)
    validated = prior.explain_obligation(history)
    assert validated.ever_validated

    candidate = prior.clone()
    candidate.upsert_node(replace(old, epistemic_status="deprecated"))
    broken = TheoryNode("broken", "d", "mid_mechanism", "Invalid zero", basis_terms=[term], weights=[1.0], scope_guard=guard)
    candidate.upsert_node(broken)
    prediction = candidate.predict_observation_detailed(history)
    assert prediction.execution_status == status
    assert prediction.in_scope_mask == (False, False)
    assert prediction.valid_mask == (bool(guard), bool(guard))
    assert "old" not in prediction.explanation_path
    if not guard:
        assert "broken" not in prediction.explanation_path
    else:
        assert np.array_equal(prediction.values, np.zeros(2))
    checked = candidate.explain_obligation(validated, update_ledger=False)
    assert checked.epistemic_status != "explained"
    assert not _obligation_passes_retention(validated, checked)
    current = replace(history, evidence_id="another_zero", step_index=1, x_rows=((3.0,), (4.0,)))
    cert = build_conservative_extension_certificate(
        action="Generalize", prior_theory=prior, candidate_theory=candidate, candidate_node=broken,
        parent_nodes=[old], domain_obligations=[validated], new_obs=current,
        initial_new_rmse=1.0, final_new_rmse=0.0,
    )
    assert not cert.approved
    assert "PRESERVES_SUCCESS_CASES" not in cert.relation_types
    assert "PREDICTION_READY" not in cert.relation_types
    evaluation = DialecticalRevisionEngine().evaluate_candidate(
        prior, current, CandidateProposal("LocalRefit", candidate, broken.node_id),
    )
    assert not evaluation.gate_passed
    assert evaluation.gate_reason.startswith("historical_retention_violated")


def test_m11_round2_prediction_masks_distinguish_rows_and_unavailable_explanations() -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "square_root", "d", "mid_mechanism", "Square root", basis_terms=["sqrt(x)"], weights=[1.0],
    ))
    result = theory.predict_rows_detailed("d", ("x",), ((1.0,), (-1.0,)))
    assert result.execution_status == "EXECUTION_ERROR"
    assert result.valid_mask == (True, False)
    assert result.in_scope_mask == (True, False)
    assert result.values[0] == 1.0
    assert not result.is_valid_in_scope
    uncovered = theory.predict_rows_detailed("another_domain", ("x",), ((1.0,),))
    assert uncovered.execution_status in {"OUT_OF_SCOPE", "UNEXPLAINED"}
    assert not uncovered.explanation_path
    assert not any(uncovered.valid_mask)

    invalid_guard = TheoryNode(
        "bad_guard", "d", "scoped_branch", "Missing guard input", basis_terms=["0"], weights=[1.0],
        scope_guard=[{"field": "missing_feature", "op": "<", "value": 1.0}],
    )
    theory.upsert_node(invalid_guard)
    for status in ("collapsed", "limiting_case", "regrounded", "deprecated"):
        theory.upsert_node(replace(theory.nodes["square_root"], epistemic_status=status))
        invalid = theory.predict_rows_detailed("d", ("x",), ((1.0,),))
        assert invalid.execution_status == "EXECUTION_ERROR"
        assert invalid.valid_mask == (False,) and invalid.explanation_path == []

    prior = GlobalTheoryState()
    prior.upsert_node(TheoryNode("zero", "d", "mid_mechanism", "Explicit zero", basis_terms=["0"], weights=[1.0]))
    obs = _make_obs("zero", 0, "d", ("x",), np.array([1.0]), np.array([0.0]), 0.01)
    old = prior.explain_obligation(obs)
    removed = GlobalTheoryState().explain_obligation(old, update_ledger=False)
    assert old.ever_validated and not _obligation_passes_retention(old, removed)


@pytest.mark.parametrize("use_metadata", [False, True], ids=["parent-node-ids", "additive-parent-ids"])
def test_m11_missing_recursive_executable_parent_fails_affected_rows(use_metadata: bool) -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "bridge", "d", "mid_mechanism", "Broken intermediate dependency", basis_terms=["1"], weights=[1.0],
        parent_node_ids=[] if use_metadata else ["missing"],
        metadata={
            "is_router_only": True,
            **({"additive_parent_ids": ["missing"]} if use_metadata else {"composition_mode": "additive_residual"}),
        },
    ))
    theory.upsert_node(TheoryNode(
        "child", "d", "scoped_branch", "Additive child", basis_terms=["1"], weights=[1.0],
        parent_node_ids=["bridge"], metadata={"composition_mode": "additive_residual"},
        scope_guard=[{"field": "x", "op": ">=", "value": 1.0}],
    ))
    theory.upsert_node(TheoryNode(
        "base", "d", "scoped_branch", "Independent negative regime", basis_terms=["x"], weights=[1.0],
        scope_guard=[{"field": "x", "op": "<", "value": 1.0}],
    ))
    for allow_extrapolation in (False, True):
        prediction = theory.predict_rows_detailed(
            "d", ("x",), ((-1.0,), (2.0,)), allow_extrapolation=allow_extrapolation,
        )
        assert prediction.execution_status == "EXECUTION_ERROR"
        assert prediction.failure_reason == "missing_parent_node:missing"
        assert prediction.valid_mask == prediction.in_scope_mask == (True, False)
        assert prediction.values[0] == -1.0 and np.isnan(prediction.values[1])


def test_m11_recursive_parent_guard_limits_child_but_lineage_does_not() -> None:
    theory = GlobalTheoryState()
    parent = TheoryNode(
        "parent", "d", "mid_mechanism", "Negative domain law", basis_terms=["x"], weights=[1.0],
        scope_guard=[{"field": "x", "op": "<=", "value": 0.0}], metadata={"is_router_only": True},
    )
    child = TheoryNode(
        "child", "d", "scoped_branch", "Positive domain law", basis_terms=["1"], weights=[1.0],
        scope_guard=[{"field": "x", "op": ">=", "value": 1.0}], parent_node_ids=["parent"],
        metadata={"composition_mode": "additive_residual"},
    )
    theory.upsert_node(parent)
    theory.upsert_node(child)
    obs = _make_obs("positive", 0, "d", ("x",), np.array([2.0]), np.array([3.0]), 0.01)
    strict = theory.predict_observation_detailed(obs, allow_extrapolation=False)
    assert strict.execution_status == "OUT_OF_SCOPE"
    assert strict.valid_mask == strict.in_scope_mask == (False,)
    extrapolated = theory.predict_observation_detailed(obs)
    assert extrapolated.execution_status == "EXTRAPOLATED_UNVERIFIED"
    assert extrapolated.valid_mask == (True,) and extrapolated.in_scope_mask == (False,)
    assert not theory.explain_obligation(obs).is_currently_validated

    theory.upsert_node(replace(parent, epistemic_status="limiting_case", limiting_case_of="child"))
    theory.upsert_node(replace(child, weights=[3.0], metadata={}))
    lineage_only = theory.predict_observation_detailed(obs)
    assert lineage_only.is_valid_in_scope and lineage_only.explanation_path == ["child"]
    assert lineage_only.values[0] == 3.0


def test_m11_round2_certificates_stage_new_cases_and_require_all_parent_witnesses() -> None:
    prior = GlobalTheoryState()
    old = TheoryNode(
        "old", "d", "mid_mechanism", "Small-signal law", basis_terms=["x"], weights=[2.0],
        scope_guard=[{"field": "x", "op": "<", "value": 0.3}],
    )
    prior.upsert_node(old)
    missing_parents = [TheoryNode(f"parent_{i}", f"other_{i}", "mid_mechanism", "Unused", basis_terms=["x"], weights=[1.0])
                       for i in range(2)]
    for parent in missing_parents:
        prior.upsert_node(parent)
    x_hist = np.linspace(0.02, 0.14, 12)
    history = _make_obs("cert_hist", 0, "d", ("x",), x_hist, 2.0 * x_hist + x_hist**2, 0.06)
    obligation = prior.explain_obligation(history)
    x_train = np.linspace(0.8, 1.5, 20)
    training = _make_obs("cert_train", 1, "d", ("x",), x_train, 2.0 * x_train + x_train**2, 0.07)
    candidate = prior.clone()
    new = TheoryNode("new", "d", "abstract_principle", "Quadratic law", basis_terms=["x", "x**2"], weights=[2.0, 1.0])
    candidate.upsert_node(new)
    candidate.append_obligation(training)
    args = dict(action="Generalize", prior_theory=prior, candidate_theory=candidate, candidate_node=new,
                domain_obligations=[obligation], new_obs=training, initial_new_rmse=1.0, final_new_rmse=0.0)
    partial = build_conservative_extension_certificate(parent_nodes=[old, *missing_parents], **args)
    assert len(partial.parent_node_ids) == 3
    assert set(partial.parent_reduction_witnesses) == {old.node_id}
    assert "REDUCES_TO_UNDER_SCOPE" not in partial.relation_types
    assert not partial.approved

    ready = build_conservative_extension_certificate(parent_nodes=[old], **args)
    assert ready.approved
    assert prior.verification_receipts.counts()["limiting_reduction"] == 2
    witness = ready.parent_reduction_witnesses[old.node_id]
    assert math.isfinite(witness["fidelity"]) and witness["fidelity"] >= 0.60
    assert witness["compared_rows"] == len(history.x_rows)
    assert "PREDICTION_READY" in ready.relation_types
    assert "PREDICTS_NEW_CASE" not in ready.relation_types
    assert ready.novel_prediction_witness_ids == []
    assert is_certificate_currently_valid(candidate, ready)
    candidate.certificates.append(ready)
    engine = DialecticalRevisionEngine()
    relabeled_training = replace(training, evidence_id="relabeled", step_index=2)
    assert engine.verify_new_case(candidate, ready, relabeled_training) is ready
    x_test = np.array([1.6, 1.8])
    wrong = _make_obs("wrong_labels", 2, "d", ("x",), x_test + 0.1, np.zeros(2), 0.07)
    assert engine.verify_new_case(candidate, ready, wrong) is ready
    new_case = _make_obs("real_labels", 3, "d", ("x",), x_test, 2.0 * x_test + x_test**2, 0.07)
    upgraded = engine.verify_new_case(candidate, ready, new_case)
    assert "PREDICTS_NEW_CASE" in upgraded.relation_types
    assert upgraded.novel_prediction_witness_ids == [new_case.evidence_id]
    assert candidate.certificates == [upgraded]
    assert upgraded.certificate_hash != ready.certificate_hash
    assert is_certificate_currently_valid(candidate, upgraded)

    live = candidate.nodes[new.node_id]
    live.weights[0] += 1.0
    assert not is_certificate_currently_valid(candidate, ready)
    assert not is_certificate_currently_valid(candidate, upgraded)
    live.weights[0] -= 1.0
    live.scope_guard.append({"field": "x", "op": "<", "value": 10.0})
    assert not is_certificate_currently_valid(candidate, upgraded)


@pytest.mark.parametrize("change", [
    {"x_rows": ((1.0, 2.0),)}, {"x_rows": ((float("inf"),),)}, {"y_values": (float("nan"),)},
    {"tolerance": 0.0}, {"tolerance": float("inf")}, {"is_interventional": True, "intervened_var": "absent"},
])
def test_m11_round2_observation_rejects_invalid_shape_values_and_interventions(change) -> None:
    obs = WorldObservation("evidence", 0, "d", ("x",), ((1.0,),), (2.0,), 0.01)
    with pytest.raises(ValueError):
        replace(obs, **change)


def test_m11_round2_observation_identity_and_validation_time_survive_rollback() -> None:
    context = {"calibration": {"offsets": [0.1]}}
    obs = WorldObservation("evidence", 4, "d", ("x",), ((1.0,),), (2.0,), 0.01, observable_context=context)
    digest = obs.observation_digest()
    assert len(digest) == 64 and digest == digest.lower()
    assert int(digest, 16) > 0
    context["calibration"]["offsets"][0] = 0.2
    assert obs.observation_digest() == digest
    assert obs.to_dict()["observable_context"]["calibration"]["offsets"] == [0.1]
    for changed in (replace(obs, step_index=5), replace(obs, observable_context=context), replace(obs, noise_std_hint=0.1)):
        assert changed.observation_digest() != digest

    theory = GlobalTheoryState()
    theory.append_obligation(obs)
    with pytest.raises(RuntimeError, match="transient"):
        with RevisionTransaction(theory):
            theory.upsert_node(TheoryNode("transient", "d", "mid_mechanism", "Transient fit", basis_terms=["x"], weights=[2.0]))
            assert theory.explain_obligation(obs).ever_validated
            raise RuntimeError("transient")
    preserved = theory.obligations[obs.evidence_id]
    assert preserved.ever_validated and preserved.first_validated_at == obs.step_index
    assert preserved.epistemic_status == "unresolved"
    assert not preserved.explanation_path
    assert not theory.nodes


def test_m11_round2_external_patch_capabilities_and_graph_gate_reject_smuggling() -> None:
    theory = GlobalTheoryState()
    first = TheoryNode("first", "d", "mid_mechanism", "Existing", basis_terms=["x"], weights=[1.0])
    second = TheoryNode("second", "d", "mid_mechanism", "Child", basis_terms=["x"], weights=[1.0], parent_node_ids=["first"])
    theory.upsert_node(first)
    theory.upsert_node(second)
    obs = _make_obs("patch_obs", 0, "d", ("x",), np.array([1.0, 2.0]), np.array([1.0, 2.0]), 0.01)
    initial_hash = theory.theory_sha256()
    broken = theory.clone()
    broken.nodes[first.node_id].parent_node_ids = [second.node_id]
    with pytest.raises(ValueError, match="(?i)cycl"):
        broken.validate_graph_integrity()
    broken_forest = theory.clone()
    broken_forest.forest.local_implication_edges.append({
        "stronger_node_id": second.node_id, "weaker_node_id": first.node_id,
    })
    with pytest.raises(ValueError, match="(?i)cycl"):
        broken_forest.validate_graph_integrity()

    def external(snapshot, *_):
        return [
            TheoryPatch(snapshot.theory_sha256(), "Reuse", (first.node_id,), proposed_expression="x**2"),
            TheoryPatch(snapshot.theory_sha256(), "Reuse", (first.node_id,), requested_dependencies=(second.node_id,)),
            {"base_theory_sha256": snapshot.theory_sha256(), "operation": "Reuse", "target_node_ids": [first.node_id], "weights": [1.0]},
            TheoryPatch("0" * 64, "NoChange", ()),
            CandidateProposal("Reuse", broken, first.node_id),
        ]

    engine = DialecticalRevisionEngine(external_proposer=external)
    diagnosis = ContradictionEngine.diagnose(theory, obs)
    blanket = DynamicRevisionBlanket.discover_blanket(theory, obs, diagnosis=diagnosis)
    assert engine._propose_from_external_hook(theory, obs, diagnosis, blanket, diagnosis.residual_rmse) == []
    outcome = engine.evaluate_candidate(theory, obs, CandidateProposal("LocalRefit", broken, first.node_id))
    assert not outcome.gate_passed
    assert "graph" in outcome.gate_reason
    assert theory.theory_sha256() == initial_hash


def test_m11_round2_specialize_cannot_remap_an_inherited_guard() -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "scoped", "d", "scoped_branch", "Only low x", basis_terms=["x"], weights=[1.0],
        scope_guard=[{"field": "x", "op": "<", "value": 0.2}],
    ))
    obs = _make_obs("outside_parent", 0, "d", ("x", "z"), np.array([[1.0, 0.1], [2.0, 0.1]]), np.array([0.2, 0.2]), 0.01)

    def external(snapshot, *_):
        return TheoryPatch(
            snapshot.theory_sha256(), "Specialize", ("scoped",), basis_terms=("z",),
            proposed_guard=({"field": "z", "op": ">", "value": 0.0},), feature_role_map={"x": "z"},
        )

    diagnosis = ContradictionEngine.diagnose(theory, obs)
    blanket = DynamicRevisionBlanket.discover_blanket(theory, obs, diagnosis=diagnosis)
    engine = DialecticalRevisionEngine(external_proposer=external)
    assert engine._propose_from_external_hook(theory, obs, diagnosis, blanket, float("inf")) == []


def test_m11_round2_local_symbolic_arm_shares_bounded_parameter_optimizer() -> None:
    x = np.linspace(0.0, 7.0, 72)
    expression = "A * exp(-k * x) * sin(w * x + phi) + c"
    parameters = {"A": 1.8, "k": 0.19, "w": 2.3, "phi": 0.35, "c": 0.4}
    y = evaluate_basis_term(expression, {"x": x, **parameters})
    train = _make_obs("wave_train", 0, "wave", ("x",), x, y, 0.02)

    def external(snapshot, obs, *_):
        return TheoryPatch(
            snapshot.theory_sha256(), "Specialize", (), domain=obs.domain,
            proposed_expression=expression,
            linear_parameters=("A", "c"), nonlinear_parameters=("k", "w", "phi"),
            parameter_constraints={"A": (0.0, 4.0), "k": (0.0, 1.0), "w": (0.25, 5.0), "phi": (-np.pi, np.pi)},
            proposed_guard=({"field": "x", "op": ">=", "value": 0.0},),
            claim="Damped oscillation",
        )

    assert "EqualExprLocal" in M11_ABLATION_ARMS
    models = []
    for arm in ("EqualExprLocal", "FullHegel"):
        engine = DialecticalRevisionEngine(arm=arm, external_proposer=external)
        if arm == "EqualExprLocal":
            assert not ({"Unify", "Generalize", "Collapse", "Reground"} & engine.allowed_actions)
        state = GlobalTheoryState()
        report = engine.hegel_step(state, train)
        assert report.chosen_action == "Specialize" and report.contradiction_resolved
        assert report.final_rmse < 0.02
        node, = state.active_nodes("wave")
        models.append(node.metadata["symbolic_mechanism"])
        x_held = np.linspace(0.025, 7.5, 81)
        held = state.predict_rows_detailed("wave", ("x",), x_held.reshape(-1, 1))
        truth = evaluate_basis_term(expression, {"x": x_held, **parameters})
        assert held.is_valid_in_scope
        assert np.sqrt(np.mean((held.values - truth)**2)) < 0.02
    assert models[0] == models[1]


def test_m11_round2_wormhole_evaluates_transfer_against_an_adequate_sparse_local_fit() -> None:
    theory = GlobalTheoryState()
    source = TheoryNode("source", "source_domain", "mid_mechanism", "Quadratic", basis_terms=["s**2"], weights=[1.0])
    theory.upsert_node(source)
    x = np.array([0.8, 1.0, 1.2])
    obs = _make_obs("sparse_target", 0, "target", ("t",), x, x**2, 0.08)
    engine = DialecticalRevisionEngine(arm="WormholeDAG")
    local_terms, _ = m11_dialectical_engine._select_initial_linear_basis(obs)
    _, _, local_loss = m11_dialectical_engine._fit_basis_across_batches(local_terms, [obs])
    assert 0.0 < local_loss < 1.0

    transfer, = engine._propose_unify(theory, obs, float("inf"))
    checked = engine.evaluate_candidate(theory, obs, transfer)
    assert checked.gate_passed and checked.new_rmse / obs.tolerance < local_loss
    target = checked.candidate_theory.nodes[checked.primary_node_id]
    assert target.domain == "target" and target.wormhole_peer_ids == [source.node_id]
    assert target.layer_role == "mid_mechanism"
    probe = checked.candidate_theory.predict_rows_detailed("target", ("t",), ((2.0,), (3.0,)))
    assert probe.is_valid_in_scope
    assert np.allclose(probe.values, [4.0, 9.0])


def test_m11_round2_ast_mdl_charges_recursive_operations_and_semantic_fields() -> None:
    simple = TheoryNode("base", "d", "mid_mechanism", "Simple", basis_terms=["x"], weights=[1.0])
    duplicate = replace(simple, basis_terms=[" ((x)) "])
    nested = replace(simple, basis_terms=["sin(cos(tanh(x * 0.123456789 + 1))) + exp(-x**2)"])
    assert simple.mdl_bits() == duplicate.mdl_bits()
    assert nested.mdl_bits() > simple.mdl_bits()
    assert nested.mdl_bits() > replace(nested, basis_terms=["sin(cos(tanh(x * 0.1 + 1))) + exp(-x**2)"]).mdl_bits()
    guarded = replace(simple, scope_guard=[{"field": "x", "op": ">", "value": 0.0}])
    mapped = replace(guarded, feature_role_map={"x": "z"})
    causal = replace(mapped, causal_edges=[("z", "y")], metadata={
        "structural_equations": {"Y": {"basis_terms": ["1 + x**2"], "weights": [1.0]}},
    })
    assert simple.mdl_bits() < guarded.mdl_bits() < mapped.mdl_bits() < causal.mdl_bits()


def test_m11_round2_unresolved_history_gets_objective_credit_for_delayed_unification() -> None:
    theory = GlobalTheoryState()
    anchor = TheoryNode(
        "anchor", "d", "mid_mechanism", "Local approximation", basis_terms=["x"], weights=[2.0],
        scope_guard=[{"field": "x", "op": "<", "value": 0.2}],
    )
    theory.upsert_node(anchor)
    law = lambda x: 2.0 * x + x**2
    x_anchor = np.linspace(0.02, 0.10, 12)
    accepted = _make_obs("anchor_obs", 0, "d", ("x",), x_anchor, law(x_anchor), 0.04)
    assert theory.explain_obligation(accepted).ever_validated
    x_unresolved = np.linspace(0.6, 1.0, 12)
    unresolved = _make_obs("missed", 1, "d", ("x",), x_unresolved, law(x_unresolved), 0.04)
    assert not theory.explain_obligation(unresolved).ever_validated
    assert theory.obligations[unresolved.evidence_id].epistemic_status == "unresolved"
    x_current = np.linspace(1.4, 2.0, 15)
    current = _make_obs("delayed_confirmation", 2, "d", ("x",), x_current, law(x_current), 0.04)

    def external(snapshot, *_):
        return TheoryPatch(snapshot.theory_sha256(), "Generalize", (anchor.node_id,), basis_terms=("x", "x**2"))

    engine = DialecticalRevisionEngine(external_proposer=external, lambda_mdl=0.0, mu_cost=0.0)
    local = theory.clone()
    unified = theory.clone()
    law_node = TheoryNode("law", "d", "scoped_branch", "Quadratic law", basis_terms=["x", "x**2"], weights=[2.0, 1.0])
    local.upsert_node(replace(law_node, scope_guard=[{"field": "x", "op": ">", "value": 1.2}]))
    unified.upsert_node(replace(law_node, scope_guard=[{"field": "x", "op": ">", "value": 0.2}]))
    local_score = engine.evaluate_candidate(theory, current, CandidateProposal("Specialize", local, law_node.node_id))
    unified_score = engine.evaluate_candidate(theory, current, CandidateProposal("Specialize", unified, law_node.node_id))
    assert local_score.gate_passed and unified_score.gate_passed
    assert local_score.new_rmse == unified_score.new_rmse
    assert unified_score.objective_score < local_score.objective_score

    report = engine.hegel_step(theory, current)
    assert report.contradiction_resolved
    assert report.retroactively_resolved_ids == [unresolved.evidence_id]
    recovered = theory.obligations[unresolved.evidence_id]
    assert recovered.epistemic_status == "explained" and recovered.ever_validated
    assert recovered.first_validated_at == current.step_index


def test_m11_round2_all_candidate_blanket_parity_and_actual_receipts(monkeypatch: pytest.MonkeyPatch) -> None:
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine()
    x = np.linspace(0.08, 0.35, 18)
    for index, domain in enumerate(("target", "control")):
        base = TheoryNode(domain, domain, "mid_mechanism", "Known local baseline", basis_terms=["x"], weights=[1.0])
        theory.upsert_node(base)
        obs = _make_obs(domain, index, domain, ("x",), x, x, 0.08)
        assert theory.explain_obligation(obs).ever_validated
    current_x = np.linspace(1.0, 2.0, 20)
    current = _make_obs("candidate_probe", 2, "target", ("x",), current_x, current_x + current_x**2, 0.07)
    base_counts = theory.verification_receipts.counts()
    calls = []
    real_explain = GlobalTheoryState.explain_obligation

    def check_call(state, obs, **kwargs):
        calls.append(obs.evidence_id)
        return real_explain(state, obs, **kwargs)

    collect = engine._collect_all_proposals

    def collect_with_rejected(state, *args):
        candidates = collect(state, *args)
        invalid = state.clone()
        invalid.upsert_node(replace(invalid.nodes["target"], weights=[0.0]))
        return [*candidates, CandidateProposal("LocalRefit", invalid, "target")]

    monkeypatch.setattr(GlobalTheoryState, "explain_obligation", check_call)
    monkeypatch.setattr(engine, "_collect_all_proposals", collect_with_rejected)
    result = verify_per_candidate_blanket_parity(engine, theory, current)
    assert result["equivalent"]
    assert result["candidate_count"] >= 2
    assert result["matched_candidate_count"] == result["candidate_count"]
    assert result["per_candidate_match_rate"] == 1.0
    assert all(entry["objective_match"] and entry["verdict_match"] and not entry["mismatched_prediction_ids"]
               for entry in result["candidates"])
    counts = theory.verification_receipts.counts()
    assert counts["explain_obligation"] - base_counts.get("explain_obligation", 0) == len(calls)
    assert counts["candidate_eval"] - base_counts.get("candidate_eval", 0) == 2 * result["candidate_count"]
    assert counts["cert_reuse"] > base_counts.get("cert_reuse", 0)
    assert counts["rejected_candidate_work"] >= 2
    assert current.evidence_id not in theory.obligations

    compute_blanket = DynamicRevisionBlanket.compute_candidate_blanket

    def ignore_changed_target(*args, **kwargs):
        blanket = compute_blanket(*args, **kwargs)
        if "target" in blanket.obligations_to_reverify:
            blanket.obligations_to_reverify.remove("target")
            blanket.obligations_certificate_reused.append("target")
        return blanket

    monkeypatch.setattr(DynamicRevisionBlanket, "compute_candidate_blanket", staticmethod(ignore_changed_target))
    corrupted = verify_per_candidate_blanket_parity(engine, theory, current)
    assert not corrupted["equivalent"]
    assert any("target" in entry["mismatched_prediction_ids"] and not entry["objective_match"]
               for entry in corrupted["candidates"])

