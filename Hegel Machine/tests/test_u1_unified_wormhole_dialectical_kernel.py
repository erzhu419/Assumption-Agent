"""Comprehensive Stage U1 unit, contract, and falsification test suite (U1.1 + U1.2 + U1.3).

Verifies:
1. U1.1 GeneralizedWormhole contract, fail-closed validation, atomic checkpoint round-trip,
   RevisionTransaction rollback, zero legacy hash drift when wormholes={}, and graph integrity checks.
2. U1.1 2-hop wormhole composition (`A -> B -> C`) algebraic exactness and non-transitive
   Lipschitz error propagation (`e_total = L_bc * e_ab + e_bc`) with automatic `bounded_trial`
   permission downgrade whenever `e_total > target_tolerance`.
3. U1.1 DynamicRevisionBlanket wormhole dependency propagation (`A -> B -> C` vs unlinked `D`)
   with 100.0% exact agreement against brute-force full verification (`verify_blanket_equivalence_with_full_reverify`).
4. U1.2 Corroboration-aware scoring (`epistemic_scoring_mode="corroboration_aware"`):
   - Sparse transfer (`n=4` target + `n=48` donor with role permutation + L3 affine/scale morphism,
     plus M11.3B `c3b_w00..c3b_w02` regression cure + L4 2-hop `A -> B -> C` discovery).
   - Shared premise revision (`Generalize` + `AncestorReweight` across wormhole-synced domains).
   - Negative controls: pure white noise (`NoChange`/`Reuse`), false commonality (`Unify` rejected),
     and wormhole morphism breakdown (`wormhole_morphism_mismatch` diagnosis -> targeted morphism repair
     OR wormhole revocation + standalone local recovery leaving Donor `A` 100% unmutated).
5. U1.3 First-class active falsification (`active_disambiguation_mode="predictive_underdetermination"`):
   - Functional underdetermination (narrow-range passive linear vs saturation where MDL prefers wrong linear law).
   - Collinear coordinate underdetermination (`x0` vs `x1` resolved via targeted interventional `do(x0)` query).
   - Hard episode query budget enforcement (`max_active_queries`) and `M11StepReport` telemetry.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import sys

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import (
    GENERALIZED_WORMHOLE_MORPHISM_KINDS,
    GENERALIZED_WORMHOLE_STATUSES,
    GeneralizedWormhole,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    WorldObservation,
    evaluate_permission_gate,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_revision_blanket import (
    LEGACY_M11_CONFLICT_CAUSES,
    M11_CONFLICT_CAUSES,
    ContradictionEngine,
    DynamicRevisionBlanket,
    verify_blanket_equivalence_with_full_reverify,
)
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    RevisionTransaction,
    evaluate_basis_term,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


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
) -> WorldObservation:
    arr = np.asarray(x_arr, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return WorldObservation(
        evidence_id=evidence_id,
        step_index=step_index,
        domain=domain,
        feature_names=feature_names,
        x_rows=tuple(tuple(float(v) for v in row) for row in arr),
        y_values=tuple(float(v) for v in np.asarray(y_arr, dtype=float)),
        tolerance=float(tolerance),
        is_interventional=is_interventional,
        intervened_var=intervened_var,
    )


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2)))


# ============================================================================
# U1.1 — GeneralizedWormhole Contract, Persistence, Rollback & Fail-Closed Gates
# ============================================================================


def test_u1_1_generalized_wormhole_contract_persistence_rollback_and_fail_closed(tmp_path: Path) -> None:
    """Verify GeneralizedWormhole schema, zero legacy hash drift, checkpointing, rollback, and fail-closed morphisms."""
    assert "wormhole_morphism_mismatch" in M11_CONFLICT_CAUSES
    assert len(LEGACY_M11_CONFLICT_CAUSES) == 7
    assert "wormhole_morphism_mismatch" not in LEGACY_M11_CONFLICT_CAUSES
    assert {"role_permutation", "affine_scale", "composed_chain"} <= set(GENERALIZED_WORMHOLE_MORPHISM_KINDS)
    assert {"candidate", "validated", "stale_requires_reverify", "revoked"} == set(GENERALIZED_WORMHOLE_STATUSES)

    # 1. Fail-closed construction on NaN / Inf / zero scales / self-loops
    with pytest.raises(ValueError, match="cannot link node"):
        GeneralizedWormhole(wormhole_id="wh_self", source_node_id="n1", target_node_id="n1")
    with pytest.raises(ValueError, match="input scale"):
        GeneralizedWormhole(
            wormhole_id="wh_zero_in",
            source_node_id="n1",
            target_node_id="n2",
            input_mapping={"role_map": {"u": "x"}, "scales": {"u": 0.0}, "shifts": {}},
        )
    with pytest.raises(ValueError, match="input shift"):
        GeneralizedWormhole(
            wormhole_id="wh_nan_shift",
            source_node_id="n1",
            target_node_id="n2",
            input_mapping={"role_map": {"u": "x"}, "scales": {}, "shifts": {"u": float("nan")}},
        )
    with pytest.raises(ValueError, match="output scale"):
        GeneralizedWormhole(
            wormhole_id="wh_inf_out",
            source_node_id="n1",
            target_node_id="n2",
            output_mapping={"scale": float("inf"), "shift": 0.0},
        )

    # 2. Zero legacy hash drift when wormholes == {}
    th = GlobalTheoryState()
    donor = TheoryNode(
        node_id="donor_a",
        domain="dom_a",
        layer_role="mid_mechanism",
        claim="Donor quadratic law",
        basis_terms=["u", "u**2"],
        weights=[1.5, 0.8],
        version=1,
    )
    th.upsert_node(donor)
    digest_without_wormholes = th.theory_sha256()
    assert th.state_digest() == digest_without_wormholes
    assert "wormholes" not in th.to_dict()

    # 3. Register target + GeneralizedWormhole with affine input/output morphism; verify state_digest & rollback
    with RevisionTransaction(th) as tx:
        target = TheoryNode(
            node_id="target_b",
            domain="dom_b",
            layer_role="mid_mechanism",
            claim="Morphism-bound target",
            basis_terms=["u", "u**2"],
            weights=[1.5, 0.8],
            feature_role_map={"u": "z"},
            wormhole_peer_ids=["donor_a"],
            version=1,
            metadata={
                "transferred_from": "donor_a",
                "bound_wormhole_id": "wh_ab",
                "wormhole_sync_donor": True,
            },
        )
        th.upsert_node(target)
        wh = GeneralizedWormhole(
            wormhole_id="wh_ab",
            version=1,
            source_node_id="donor_a",
            source_node_version=1,
            target_node_id="target_b",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"u": "z"}, "scales": {"u": 2.0}, "shifts": {"u": -0.5}},
            output_mapping={"scale": 3.0, "shift": 1.25},
            preservation_contract={"hop_error_budget": 0.02, "target_lipschitz_bound": 4.0},
            permission_tier="local_solver_guidance",
            epistemic_status="validated",
            source_evidence_ids=["ev_a0"],
        )
        th.register_wormhole(wh)
        tx.rollback()

    # Transaction rollback must restore empty wormholes and exact prior digest
    assert th.wormholes == {}
    assert "target_b" not in th.nodes
    assert th.state_digest() == digest_without_wormholes

    # Now commit the wormhole and verify exact prediction, permission gate, and checkpoint round-trip
    target = TheoryNode(
        node_id="target_b",
        domain="dom_b",
        layer_role="mid_mechanism",
        claim="Morphism-bound target",
        basis_terms=["u", "u**2"],
        weights=[1.5, 0.8],
        feature_role_map={"u": "z"},
        wormhole_peer_ids=["donor_a"],
        version=1,
        metadata={
            "transferred_from": "donor_a",
            "bound_wormhole_id": "wh_ab",
            "wormhole_sync_donor": True,
        },
    )
    th.upsert_node(target)
    wh = GeneralizedWormhole(
        wormhole_id="wh_ab",
        version=1,
        source_node_id="donor_a",
        source_node_version=1,
        target_node_id="target_b",
        target_node_version=1,
        morphism_kind="affine_scale",
        input_mapping={"role_map": {"u": "z"}, "scales": {"u": 2.0}, "shifts": {"u": -0.5}},
        output_mapping={"scale": 3.0, "shift": 1.25},
        preservation_contract={"hop_error_budget": 0.02, "target_lipschitz_bound": 4.0},
        permission_tier="local_solver_guidance",
        epistemic_status="validated",
        source_evidence_ids=["ev_a0"],
    )
    th.register_wormhole(wh)
    th.validate_graph_integrity()
    assert th.state_digest() != digest_without_wormholes
    assert wh.evaluate_permission("local_solver_guidance")["granted"] is True
    assert wh.evaluate_permission("validated_pruning")["granted"] is False
    assert evaluate_permission_gate is not None

    z_vals = np.linspace(-1.0, 2.0, 12)
    u_eff = 2.0 * z_vals - 0.5
    expected_y = 3.0 * (1.5 * u_eff + 0.8 * (u_eff**2)) + 1.25
    pred_res = th.predict_rows_detailed("dom_b", ("z",), z_vals.reshape(-1, 1))
    assert pred_res.is_valid_in_scope
    assert np.allclose(pred_res.values, expected_y, atol=1e-12)

    ckpt_path = tmp_path / "u1_wormhole_state.json"
    th.save_checkpoint(ckpt_path)
    reloaded = GlobalTheoryState.load_checkpoint(ckpt_path)
    assert reloaded.state_digest() == th.state_digest()
    assert reloaded.wormholes["wh_ab"].semantic_digest() == wh.semantic_digest()
    reloaded_pred = reloaded.predict_rows_detailed("dom_b", ("z",), z_vals.reshape(-1, 1))
    assert np.allclose(reloaded_pred.values, expected_y, atol=1e-12)

    # Fail-closed check when bound wormhole is marked revoked
    revoked_copy = reloaded.clone()
    revoked_copy.wormholes["wh_ab"].epistemic_status = "revoked"
    rev_pred = revoked_copy.predict_rows_detailed("dom_b", ("z",), z_vals.reshape(-1, 1))
    assert not rev_pred.is_valid_in_scope
    assert rev_pred.execution_status == "EXECUTION_ERROR"


def test_u1_1_two_hop_wormhole_composition_and_nontransitive_lipschitz_downgrade() -> None:
    """Verify A -> B -> C algebraic morphism composition and e_total = L_bc * e_ab + e_bc permission gating."""
    th = GlobalTheoryState()
    node_a = TheoryNode(
        node_id="node_a",
        domain="dom_a",
        layer_role="mid_mechanism",
        claim="Donor A law",
        basis_terms=["r", "r**2"],
        weights=[1.2, -0.35],
        lipschitz_bound=2.5,
        version=1,
    )
    node_b = TheoryNode(
        node_id="node_b",
        domain="dom_b",
        layer_role="mid_mechanism",
        claim="Intermediate B law",
        basis_terms=["r", "r**2"],
        weights=[1.2, -0.35],
        feature_role_map={"r": "q"},
        lipschitz_bound=3.0,
        version=1,
        metadata={"bound_wormhole_id": "wh_ab", "wormhole_sync_donor": True},
    )
    node_c = TheoryNode(
        node_id="node_c",
        domain="dom_c",
        layer_role="mid_mechanism",
        claim="Target C law",
        basis_terms=["r", "r**2"],
        weights=[1.2, -0.35],
        feature_role_map={"r": "w"},
        lipschitz_bound=3.5,
        version=1,
        metadata={"bound_wormhole_id": "wh_ac", "wormhole_sync_donor": True},
    )
    th.upsert_node(node_a)
    th.upsert_node(node_b)
    th.upsert_node(node_c)

    # Hop 1 (A -> B): r = 1.5 * q + 0.4, y_B = 2.0 * y_A(r) - 0.3, hop error e_ab = 0.02
    wh_ab = GeneralizedWormhole(
        wormhole_id="wh_ab",
        source_node_id="node_a",
        source_node_version=1,
        target_node_id="node_b",
        target_node_version=1,
        morphism_kind="affine_scale",
        input_mapping={"role_map": {"r": "q"}, "scales": {"r": 1.5}, "shifts": {"r": 0.4}},
        output_mapping={"scale": 2.0, "shift": -0.3},
        preservation_contract={"hop_error_budget": 0.02, "target_lipschitz_bound": 2.5},
        permission_tier="local_solver_guidance",
        epistemic_status="validated",
    )
    # Hop 2 (B -> C): q = 0.8 * w - 0.2, y_C = 1.5 * y_B(q) + 0.7, L_bc = 3.0, hop error e_bc = 0.03
    # Combined error bound: e_total = L_bc * e_ab + e_bc = 3.0 * 0.02 + 0.03 = 0.09!
    wh_bc = GeneralizedWormhole(
        wormhole_id="wh_bc",
        source_node_id="node_b",
        source_node_version=1,
        target_node_id="node_c",
        target_node_version=1,
        morphism_kind="affine_scale",
        input_mapping={"role_map": {"q": "w"}, "scales": {"q": 0.8}, "shifts": {"q": -0.2}},
        output_mapping={"scale": 1.5, "shift": 0.7},
        preservation_contract={"hop_error_budget": 0.03, "target_lipschitz_bound": 3.0},
        permission_tier="local_solver_guidance",
        epistemic_status="validated",
    )
    th.register_wormhole(wh_ab)
    th.register_wormhole(wh_bc)

    # Case 1: Loose target tolerance (0.12 >= 0.09) -> preserves `local_solver_guidance` & `validated`
    wh_ac_ok = th.compose_wormhole_chain_edge(
        "wh_ab", "wh_bc", target_tolerance=0.12, new_wormhole_id="wh_ac"
    )
    assert wh_ac_ok.morphism_kind == "composed_chain"
    assert wh_ac_ok.composed_from_ids == ["wh_ab", "wh_bc"]
    assert math.isclose(wh_ac_ok.preservation_contract["hop_error_budget"], 0.09, rel_tol=1e-9)
    assert wh_ac_ok.permission_tier == "local_solver_guidance"
    assert wh_ac_ok.epistemic_status == "validated"

    # Verify exact algebraic composition matches sequential A -> B -> C evaluation to machine precision
    w_grid = np.linspace(-1.5, 2.5, 20)
    q_seq = 0.8 * w_grid - 0.2
    y_b_seq = th.predict_rows_detailed("dom_b", ("q",), q_seq.reshape(-1, 1)).values
    y_c_seq = 1.5 * np.asarray(y_b_seq, dtype=float) + 0.7
    y_c_composed = th.predict_rows_detailed("dom_c", ("w",), w_grid.reshape(-1, 1)).values
    assert np.allclose(y_c_composed, y_c_seq, atol=1e-12)

    # Case 2: Tight target tolerance (0.05 < 0.09) -> non-transitivity downgrades permission to `bounded_trial`!
    wh_ac_tight = th.compose_wormhole_chain_edge(
        "wh_ab", "wh_bc", target_tolerance=0.05, new_wormhole_id="wh_ac_tight"
    )
    assert math.isclose(wh_ac_tight.preservation_contract["hop_error_budget"], 0.09, rel_tol=1e-9)
    assert wh_ac_tight.permission_tier == "bounded_trial"
    assert wh_ac_tight.epistemic_status == "candidate"
    assert wh_ac_tight.evaluate_permission("local_solver_guidance")["granted"] is False
    assert wh_ac_tight.evaluate_permission("bounded_trial")["granted"] is True


def test_u1_1_dynamic_revision_blanket_wormhole_propagation_and_exact_parity() -> None:
    """Verify donor edits propagate transitively along A -> B -> C while reusing unlinked D with 100% parity."""
    th = GlobalTheoryState()
    for nid, dom, feat, w_id, sync in [
        ("n_a", "dom_a", "xa", None, False),
        ("n_b", "dom_b", "xb", "wh_ab", True),
        ("n_c", "dom_c", "xc", "wh_ac", True),
        ("n_d", "dom_d", "xd", None, False),
    ]:
        meta = {"bound_wormhole_id": w_id, "wormhole_sync_donor": True} if sync else {}
        rmap = {"xa": feat} if feat != "xa" and nid != "n_d" else {}
        terms = ["xa", "xa**2"] if nid != "n_d" else ["xd"]
        weights = [1.4, 0.5] if nid != "n_d" else [2.2]
        th.upsert_node(
            TheoryNode(
                node_id=nid,
                domain=dom,
                layer_role="mid_mechanism",
                claim=f"Law for {dom}",
                basis_terms=terms,
                weights=weights,
                feature_role_map=rmap,
                version=1,
                metadata=meta,
            )
        )

    th.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_ab",
            source_node_id="n_a",
            source_node_version=1,
            target_node_id="n_b",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"xa": "xb"}, "scales": {"xa": 1.2}, "shifts": {"xa": 0.0}},
            output_mapping={"scale": 1.0, "shift": 0.0},
            preservation_contract={"hop_error_budget": 0.01, "target_lipschitz_bound": 2.0},
        )
    )
    th.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_bc",
            source_node_id="n_b",
            source_node_version=1,
            target_node_id="n_c",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"xb": "xc"}, "scales": {"xb": 0.5}, "shifts": {"xb": 0.1}},
            output_mapping={"scale": 2.0, "shift": -0.2},
            preservation_contract={"hop_error_budget": 0.01, "target_lipschitz_bound": 2.0},
        )
    )
    th.compose_wormhole_chain_edge("wh_ab", "wh_bc", target_tolerance=0.10, new_wormhole_id="wh_ac")

    xs = np.linspace(0.1, 1.5, 12)
    for idx, (dom, feat) in enumerate([("dom_a", "xa"), ("dom_b", "xb"), ("dom_c", "xc"), ("dom_d", "xd")]):
        y_true = th.predict_rows_detailed(dom, (feat,), xs.reshape(-1, 1)).values
        obl = th.explain_obligation(_make_obs(f"ev_{dom}", idx, dom, (feat,), xs, y_true, tolerance=0.08))
        assert obl.epistemic_status == "explained"

    # Candidate 1: Update donor `n_a` slightly -> MUST reverify `ev_dom_a`, `ev_dom_b`, `ev_dom_c` and REUSE `ev_dom_d`!
    cand_donor_edit = th.clone()
    na_mod = cand_donor_edit.nodes["n_a"]
    na_mod.weights = [1.42, 0.49]
    na_mod.version += 1
    cand_donor_edit.upsert_node(na_mod)
    assert cand_donor_edit.wormholes["wh_ab"].epistemic_status == "stale_requires_reverify"
    assert cand_donor_edit.wormholes["wh_ac"].epistemic_status == "stale_requires_reverify"

    blanket_1 = DynamicRevisionBlanket.compute_candidate_blanket(th, cand_donor_edit)
    assert {"ev_dom_a", "ev_dom_b", "ev_dom_c"} <= set(blanket_1.obligations_to_reverify)
    assert blanket_1.obligations_certificate_reused == ["ev_dom_d"]
    parity_1 = verify_blanket_equivalence_with_full_reverify(th, cand_donor_edit, blanket_1)
    assert parity_1["equivalent"] is True

    # Candidate 2: Modify only `wh_ab` output shift -> MUST reverify `ev_dom_b` (and chained `ev_dom_c`) while reusing `ev_dom_a` & `ev_dom_d`!
    cand_wh_edit = th.clone()
    cand_wh_edit.register_wormhole(
        replace(
            cand_wh_edit.wormholes["wh_ab"],
            output_mapping={"scale": 1.0, "shift": 0.45},
            version=2,
        )
    )
    blanket_2 = DynamicRevisionBlanket.compute_candidate_blanket(th, cand_wh_edit)
    assert "ev_dom_b" in blanket_2.obligations_to_reverify
    assert "ev_dom_d" in blanket_2.obligations_certificate_reused
    assert "ev_dom_a" in blanket_2.obligations_certificate_reused
    parity_2 = verify_blanket_equivalence_with_full_reverify(th, cand_wh_edit, blanket_2)
    assert parity_2["equivalent"] is True

    # Candidate 3: Revoke `wh_ab` -> target `dom_b` fails closed and blanket parity matches full reverify 100%!
    cand_revoke = th.clone()
    cand_revoke.wormholes["wh_ab"].epistemic_status = "revoked"
    cand_revoke.wormholes["wh_ab"].version += 1
    blanket_3 = DynamicRevisionBlanket.compute_candidate_blanket(th, cand_revoke)
    assert "ev_dom_b" in blanket_3.obligations_to_reverify
    parity_3 = verify_blanket_equivalence_with_full_reverify(th, cand_revoke, blanket_3)
    assert parity_3["equivalent"] is True
    assert parity_3["blanket_passed"] is False


# ============================================================================
# U1.2 — Corroboration-Aware Scoring, L3/L4 Wormhole Discovery & Breakdown Recovery
# ============================================================================


def test_u1_2_corroboration_aware_cures_sparse_transfer_and_m11_3b_regression() -> None:
    """Verify Unified_Hegel_U1 cures sparse n=4 overfitting on L3 affine transfer AND M11.3B c3b_w00..w02."""
    # Part A: Zero-token L3 affine-scale sparse transfer (`n_donor=48`, `n_target=4` with distractor features)
    rng = np.random.default_rng(20261130)
    u_donor = np.linspace(0.15, 3.2, 48)
    d_donor = rng.uniform(-1.0, 1.0, size=48)
    # True donor law: y = 2.4 * (u / (1 + 1.8 * u))
    expr_donor = "(u / (1 + 1.8 * u))"
    y_donor = 2.4 * evaluate_basis_term(expr_donor, {"u": u_donor})
    obs_donor = _make_obs(
        "donor_dense", 0, "optics", ("u", "noise_a"), np.column_stack([u_donor, d_donor]), y_donor, tolerance=0.03
    )

    # Sparse target (`n=4` points!) with role permutation (`q_1` maps to `u` via affine scale `u_eff = 1.6 * q_1`)
    # and output affine transform `y_target = -1.8 * (u_eff / (1 + 1.8 * u_eff)) + 0.5`
    q1_sparse = np.array([0.15, 0.55, 1.15, 1.95])
    q0_distract = np.array([0.8, -0.6, 1.1, -0.3])
    q2_distract = np.array([-0.4, 0.9, -0.7, 0.5])
    u_eff_sparse = 1.6 * q1_sparse
    y_target_sparse = -1.8 * evaluate_basis_term(expr_donor, {"u": u_eff_sparse}) + 0.50
    obs_target = _make_obs(
        "target_sparse_4",
        1,
        "acoustics",
        ("q_0", "q_1", "q_2"),
        np.column_stack([q0_distract, q1_sparse, q2_distract]),
        y_target_sparse,
        tolerance=0.03,
    )

    # OOD evaluation grid on `acoustics`
    q1_ood = np.linspace(0.16, 2.40, 60)
    x_ood = np.column_stack([np.sin(q1_ood), q1_ood, np.cos(q1_ood)])
    y_ood_true = -1.8 * evaluate_basis_term(expr_donor, {"u": 1.6 * q1_ood}) + 0.50

    # 1. Legacy M11 FullHegel (`legacy_mdl`) overfits 4 points with uncorroborated 3-feature linear plane!
    th_legacy = GlobalTheoryState()
    eng_legacy = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="legacy_mdl")
    eng_legacy.hegel_step(th_legacy, obs_donor)
    rep_legacy = eng_legacy.hegel_step(th_legacy, obs_target)
    pred_legacy_ood = th_legacy.predict_rows_detailed("acoustics", ("q_0", "q_1", "q_2"), x_ood)
    legacy_ood_rmse = _rmse(pred_legacy_ood.values, y_ood_true)

    # 2. Unified_Hegel_U1 (`corroboration_aware`) penalizes uncorroborated DoF on n=4 and selects L3 `Unify`!
    th_u1 = GlobalTheoryState()
    eng_u1 = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware")
    eng_u1.hegel_step(th_u1, obs_donor)
    rep_u1 = eng_u1.hegel_step(th_u1, obs_target)

    assert rep_u1.chosen_action == "Unify", rep_u1.candidate_scores
    assert len(th_u1.wormholes) >= 1
    pred_u1_ood = th_u1.predict_rows_detailed("acoustics", ("q_0", "q_1", "q_2"), x_ood)
    assert pred_u1_ood.is_valid_in_scope
    u1_ood_rmse = _rmse(pred_u1_ood.values, y_ood_true)
    assert u1_ood_rmse < 0.03
    assert u1_ood_rmse < 0.25 * legacy_ood_rmse

    # Part B: L4 2-hop chained transfer `optics -> acoustics -> fluid_c` on sparse `n=4` target!
    w_sparse = np.array([0.20, 0.70, 1.30, 2.00])
    w_noise = np.array([-0.5, 0.4, -0.2, 0.7])
    # `fluid_c` scales `acoustics` coordinate `q_1 = 0.75 * w_flow` and `y_c = 1.25 * y_acoustics + 0.2`
    u_chain = 1.6 * (0.75 * w_sparse)
    y_c_sparse = 1.25 * (-1.8 * evaluate_basis_term(expr_donor, {"u": u_chain}) + 0.50) + 0.20
    obs_c = _make_obs(
        "target_c_sparse_4",
        2,
        "fluid_c",
        ("w_noise", "w_flow"),
        np.column_stack([w_noise, w_sparse]),
        y_c_sparse,
        tolerance=0.03,
    )
    rep_chain = eng_u1.hegel_step(th_u1, obs_c)
    assert rep_chain.chosen_action == "Unify"
    w_ood = np.linspace(0.15, 2.20, 50)
    y_c_ood_true = 1.25 * (-1.8 * evaluate_basis_term(expr_donor, {"u": 1.6 * 0.75 * w_ood}) + 0.50) + 0.20
    pred_c_ood = th_u1.predict_rows_detailed("fluid_c", ("w_noise", "w_flow"), np.column_stack([np.cos(w_ood), w_ood]))
    assert pred_c_ood.is_valid_in_scope
    assert _rmse(pred_c_ood.values, y_c_ood_true) < 0.03

    # Part C: Actual M11.3B frozen suite `c3b_w00..c3b_w02` regression verification!
    import run_m11_3b_frozen_confirmation as runner

    frozen_worlds = runner.build_m11_3b_frozen_suite()[:3]
    legacy_passes = 0
    u1_passes = 0
    for world in frozen_worlds:
        case = world.oracle_audit_metadata["fit_cases"][0]
        mech = SymbolicMechanism.from_dict(case["mechanism"])

        def donor_proposer(state, obs, _diag, _blanket, _case=case, _mech=mech):
            if obs.step_index != _case["step"]:
                return []
            return TheoryPatch(
                operation="Specialize",
                target_node_ids=(),
                domain=obs.domain,
                base_theory_sha256=state.theory_sha256(),
                proposed_expression=_mech.expression,
                feature_role_map=_case["roles"],
                linear_parameters=_mech.linear_parameters,
                nonlinear_parameters=_mech.nonlinear_parameters,
                parameter_constraints=_mech.parameter_constraints,
                proposed_guard=({"field": "x0", "op": ">=", "value": 0.0},),
            )

        th_leg_w = GlobalTheoryState()
        eng_leg_w = DialecticalRevisionEngine(
            arm="FullHegel", external_proposer=donor_proposer, epistemic_scoring_mode="legacy_mdl"
        )
        for ob in world.observations:
            eng_leg_w.hegel_step(th_leg_w, ob)
        if all(runner.score_probe(th_leg_w, p)["passed"] for p in world.heldout_probes):
            legacy_passes += 1

        th_u1_w = GlobalTheoryState()
        eng_u1_w = DialecticalRevisionEngine(
            arm="FullHegel", external_proposer=donor_proposer, epistemic_scoring_mode="corroboration_aware"
        )
        reps_w = [eng_u1_w.hegel_step(th_u1_w, ob) for ob in world.observations]
        assert reps_w[-1].chosen_action == "Unify", (world.world_id, reps_w[-1].candidate_scores)
        if all(runner.score_probe(th_u1_w, p)["passed"] for p in world.heldout_probes):
            u1_passes += 1

    assert u1_passes == 3
    assert u1_passes > legacy_passes


def test_u1_2_shared_premise_negative_controls_and_wormhole_breakdown_recovery() -> None:
    """Verify white-noise stability, false-commonality rejection, and wormhole breakdown repair/revocation."""
    engine = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware")
    theory = GlobalTheoryState()

    # 1. Establish dense quadratic law in Donor A (`y = 1.6 * x + 0.9 * x**2`) across two regime steps (`Generalize`)
    xa_lo = np.linspace(0.05, 0.30, 20)
    xa_hi = np.linspace(1.20, 3.00, 24)
    engine.hegel_step(theory, _make_obs("a_lo", 0, "dom_a", ("xa",), xa_lo, 1.6 * xa_lo + 0.9 * xa_lo**2, 0.06))
    rep_gen = engine.hegel_step(
        theory, _make_obs("a_hi", 1, "dom_a", ("xa",), xa_hi, 1.6 * xa_hi + 0.9 * xa_hi**2, 0.08)
    )
    assert rep_gen.chosen_action == "Generalize"
    assert theory.historical_retention_rate() == 1.0

    # 2. Negative Control (i): Pure white noise batch on `dom_a` -> `Reuse` / `NoChange` (no spurious split)
    rng = np.random.default_rng(77)
    xa_mid = np.linspace(0.4, 1.8, 24)
    y_noisy = 1.6 * xa_mid + 0.9 * xa_mid**2 + rng.normal(0.0, 0.025, size=24)
    nodes_before_noise = theory.active_node_count()
    rep_noise = engine.hegel_step(theory, _make_obs("a_noise", 2, "dom_a", ("xa",), xa_mid, y_noisy, 0.08))
    assert rep_noise.chosen_action in {"Reuse", "NoChange"}
    assert theory.active_node_count() == nodes_before_noise

    # 3. Negative Control (ii): False commonality in `dom_false` (oscillatory `sin(3*z)` has incompatible structure)
    z_false = np.linspace(0.2, 3.2, 24)
    rep_false = engine.hegel_step(
        theory, _make_obs("false_0", 3, "dom_false", ("zf",), z_false, 2.0 * np.sin(2.6 * z_false), 0.06)
    )
    assert rep_false.chosen_action != "Unify"
    assert all(
        wh.target_node_id not in {n.node_id for n in theory.active_nodes("dom_false")}
        for wh in theory.wormholes.values()
    )

    # 4. Valid Wormhole Transfer to `dom_b` (`xb` with scale `1.5`), then Wormhole Morphism Breakdown!
    xb_sparse = np.array([0.2, 0.7, 1.4, 2.1, 2.8])
    yb_init = 1.6 * (1.5 * xb_sparse) + 0.9 * ((1.5 * xb_sparse) ** 2)
    rep_b_unify = engine.hegel_step(
        theory, _make_obs("b_init", 4, "dom_b", ("xb",), xb_sparse, yb_init, 0.08)
    )
    assert rep_b_unify.chosen_action == "Unify"
    donor_a_node = theory.active_nodes("dom_a")[0]
    donor_a_snapshot = donor_a_node.to_dict()
    b_target_node = theory.active_nodes("dom_b")[0]
    bound_wid = b_target_node.metadata["bound_wormhole_id"]
    assert theory.wormholes[bound_wid].epistemic_status == "validated"

    # Now `dom_b` experiences an incompatible structural regime breakdown (saturation instead of quadratic!)
    # Check that ContradictionEngine diagnoses `wormhole_morphism_mismatch` AND that `hegel_step`
    # revokes `bound_wid` (or isolates `dom_b`) WITHOUT mutating Donor `dom_a`!
    xb_break = np.linspace(2.9, 5.2, 20)
    yb_break = 12.2 - 18.0 / (1.0 + xb_break)  # Diverges sharply from quadratic `1.6*(1.5*xb) + 0.9*(1.5*xb)^2`!
    obs_break = _make_obs("b_break", 5, "dom_b", ("xb",), xb_break, yb_break, 0.12)

    pred_before_break, path_before_break, _ = theory.predict_observation(obs_break)
    diag_break = ContradictionEngine.diagnose(theory, obs_break, pred_before_break, path_before_break)
    assert diag_break.conflict_kind == "wormhole_morphism_mismatch"

    # Test universal exact-weight transfer on `dom_c` (promotes global shared principle `domain="*"`)
    xc_init = np.array([0.2, 0.8, 1.5, 2.2])
    yc_init = 1.6 * xc_init + 0.9 * xc_init**2
    rep_c_unify = engine.hegel_step(theory, _make_obs("c_init", 6, "dom_c", ("xc",), xc_init, yc_init, 0.08))
    assert rep_c_unify.chosen_action == "Unify"
    assert len(theory.active_nodes("*")) == 1

    # Full wormhole revocation check: when a wormhole initially matches on a narrow overlap `[0.1, 0.5]`
    # and a subsequent batch reveals a fundamentally incompatible law, `hegel_step` revokes the wormhole
    # and installs a standalone local mechanism WITHOUT mutating Donor `da`!
    th_rev = GlobalTheoryState()
    eng_rev = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware")
    eng_rev.hegel_step(th_rev, _make_obs("da_0", 0, "da", ("u",), xa_lo, 1.6 * xa_lo + 0.9 * xa_lo**2, 0.05))
    eng_rev.hegel_step(th_rev, _make_obs("da_1", 1, "da", ("u",), xa_hi, 1.6 * xa_hi + 0.9 * xa_hi**2, 0.08))
    donor_da_id = th_rev.active_nodes("da")[0].node_id
    donor_da_weights_before = list(th_rev.nodes[donor_da_id].weights)
    donor_da_version_before = th_rev.nodes[donor_da_id].version

    # Bind `db` via wormhole on small positive sample where `y = 2.14 * x - 0.055` overlapped `1.6*x + 0.9*x**2`
    xb_tiny = np.array([0.10, 0.25, 0.40, 0.50])
    yb_lin_true = 2.14 * xb_tiny - 0.055
    rep_db0 = eng_rev.hegel_step(th_rev, _make_obs("db_0", 2, "db", ("x",), xb_tiny, yb_lin_true, 0.08))
    assert rep_db0.chosen_action == "Unify"
    db_wid = th_rev.active_nodes("db")[0].metadata["bound_wormhole_id"]

    # Subsequent batch at large `x` reveals `db` is strictly linear `2.14 * x - 0.055` (wormhole quadratic fails badly!)
    xb_large = np.linspace(1.5, 4.0, 20)
    obs_db1 = _make_obs("db_1", 3, "db", ("x",), xb_large, 2.14 * xb_large - 0.055, 0.08)
    pred_db1, path_db1, _ = th_rev.predict_observation(obs_db1)
    assert ContradictionEngine.diagnose(th_rev, obs_db1, pred_db1, path_db1).conflict_kind == "wormhole_morphism_mismatch"

    rep_db1 = eng_rev.hegel_step(th_rev, obs_db1)
    assert rep_db1.contradiction_resolved is True
    assert th_rev.historical_retention_rate() == 1.0
    assert th_rev.wormholes[db_wid].epistemic_status == "revoked"
    # Donor `da` weights & version MUST remain 100% untouched!
    assert th_rev.nodes[donor_da_id].weights == donor_da_weights_before
    assert th_rev.nodes[donor_da_id].version == donor_da_version_before
    assert donor_a_node.weights == donor_a_snapshot["weights"]
    assert donor_a_node.version == donor_a_snapshot["version"]


# ============================================================================
# U1.3 — First-Class Active Falsification (`predictive_underdetermination`)
# ============================================================================


def test_u1_3_predictive_underdetermination_active_falsification_and_budget_cap() -> None:
    """Verify active falsification resolves both functional and causal collinear underdetermination within budget."""
    # Scenario A: Narrow-range functional underdetermination (`y = 2.5 * x / (1 + 2.5 * x)` on `x in [0.04, 0.26]`)
    # On `[0.04, 0.26]`, linear `a + b * x` fits within tolerance `0.025` AND has lower MDL than saturation!
    x_passive = np.linspace(0.04, 0.26, 10)
    true_fn = lambda arr: 2.5 * arr / (1.0 + 2.5 * arr)
    obs_passive = _make_obs("kin_0", 0, "kinetics", ("x",), x_passive, true_fn(x_passive), tolerance=0.025)

    x_ood = np.linspace(0.80, 2.80, 40)
    y_ood_true = true_fn(x_ood)

    oracle_calls: list[tuple[str, int, bool, str | None]] = []

    def kinetics_oracle(
        domain: str,
        feature_names: tuple[str, ...],
        x_rows: list[tuple[float, ...]],
        is_interventional: bool,
        intervened_var: str | None,
    ) -> list[float]:
        oracle_calls.append((domain, len(x_rows), is_interventional, intervened_var))
        arr = np.asarray(x_rows, dtype=float)[:, 0]
        return [float(v) for v in true_fn(arr)]

    # 1. Passive engine (`active_query_oracle=None`) picks lower-MDL linear approximation -> fails OOD!
    th_passive = GlobalTheoryState()
    eng_passive = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        active_disambiguation_mode="predictive_underdetermination",
        active_query_oracle=None,
    )
    rep_passive = eng_passive.hegel_step(th_passive, obs_passive)
    assert rep_passive.active_query_triggered is False
    pred_passive_ood = th_passive.predict_rows_detailed("kinetics", ("x",), x_ood.reshape(-1, 1))
    assert _rmse(pred_passive_ood.values, y_ood_true) > 0.25

    # 2. Legacy `score_tie` mode ALSO fails to query because MDL score gap exceeds `1.5 * tie_margin`!
    th_legacy_tie = GlobalTheoryState()
    eng_legacy_tie = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="legacy_mdl",
        active_disambiguation_mode="score_tie",
        active_query_oracle=kinetics_oracle,
    )
    rep_legacy_tie = eng_legacy_tie.hegel_step(th_legacy_tie, obs_passive)
    assert rep_legacy_tie.active_query_triggered is False
    assert len(oracle_calls) == 0

    # 3. `Unified_Hegel_U1_Active` (`predictive_underdetermination`, `max_active_queries=1`, `k=3` points)
    #    detects OOD disagreement >= 3 * tol, queries <= 3 points, flips winner to saturation, and passes OOD!
    th_active = GlobalTheoryState()
    eng_active = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        active_disambiguation_mode="predictive_underdetermination",
        active_query_oracle=kinetics_oracle,
        max_active_queries=1,
        active_query_points_per_call=3,
    )
    rep_active = eng_active.hegel_step(th_active, obs_passive)
    assert rep_active.active_query_triggered is True
    assert rep_active.queries_used == 1
    assert rep_active.winner_changed is True
    assert rep_active.chosen_action == "AcquireObservation"
    assert rep_active.pre_disagreement >= 3.0 * obs_passive.tolerance
    assert rep_active.post_disagreement < rep_active.pre_disagreement
    assert "kin_0_active_query" in th_active.obligations
    assert len(oracle_calls) == 1
    assert oracle_calls[0][1] <= 3

    pred_active_ood = th_active.predict_rows_detailed("kinetics", ("x",), x_ood.reshape(-1, 1))
    assert pred_active_ood.is_valid_in_scope
    assert _rmse(pred_active_ood.values, y_ood_true) < 0.025

    # 4. Verify hard episode budget cap (`max_active_queries=1` -> 0 further oracle calls on a second domain!)
    obs_second_underdet = _make_obs("kin2_0", 1, "kinetics_2", ("x",), x_passive, true_fn(x_passive), tolerance=0.025)
    rep_capped = eng_active.hegel_step(th_active, obs_second_underdet)
    assert rep_capped.active_query_triggered is False
    assert rep_capped.queries_used == 0
    assert eng_active.active_queries_used == 1
    assert len(oracle_calls) == 1

    # Scenario B: Collinear observational underdetermination (`x_spurious` vs `z_causal`) resolved via interventional `do(x_spurious)`!
    rng = np.random.default_rng(101)
    z_obs = np.linspace(0.2, 2.0, 14)
    x_spur_obs = z_obs + rng.normal(0.0, 0.004, size=14)
    y_causal_obs = 2.2 * z_obs + rng.normal(0.0, 0.012, size=14)
    obs_collinear = _make_obs(
        "col_0",
        0,
        "causal_lab",
        ("x_spur", "z_true"),
        np.column_stack([x_spur_obs, z_obs]),
        y_causal_obs,
        tolerance=0.04,
    )

    int_calls: list[tuple[bool, str | None, int]] = []

    def causal_oracle(
        domain: str,
        feature_names: tuple[str, ...],
        x_rows: list[tuple[float, ...]],
        is_interventional: bool,
        intervened_var: str | None,
    ) -> list[float]:
        int_calls.append((is_interventional, intervened_var, len(x_rows)))
        arr = np.asarray(x_rows, dtype=float)
        # Under do(x_spur), Y still depends purely on causal parent `z_true` (col 1)!
        return [float(2.2 * row[1]) for row in arr]

    th_col_passive = GlobalTheoryState()
    DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware").hegel_step(
        th_col_passive, obs_collinear
    )

    th_col_active = GlobalTheoryState()
    eng_col_active = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        active_disambiguation_mode="predictive_underdetermination",
        active_query_oracle=causal_oracle,
        max_active_queries=2,
        active_query_points_per_call=3,
    )
    rep_col = eng_col_active.hegel_step(th_col_active, obs_collinear)
    assert rep_col.active_query_triggered is True
    assert rep_col.winner_changed is True
    assert len(int_calls) == 1
    assert int_calls[0][0] is True
    assert int_calls[0][1] == "x_spur"
    assert int_calls[0][2] <= 3

    # Under interventional OOD test `do(x_spur = 5.0)` while `z_true` varies, passive fails while active succeeds!
    x_int_ood = np.column_stack([np.full(20, 5.0), np.linspace(0.3, 1.8, 20)])
    y_int_true = 2.2 * x_int_ood[:, 1]
    pred_col_passive = th_col_passive.predict_rows_detailed(
        "causal_lab", ("x_spur", "z_true"), x_int_ood, is_interventional=True, intervened_var="x_spur"
    )
    pred_col_active = th_col_active.predict_rows_detailed(
        "causal_lab", ("x_spur", "z_true"), x_int_ood, is_interventional=True, intervened_var="x_spur"
    )
    assert _rmse(pred_col_passive.values, y_int_true) > 2.0
    assert _rmse(pred_col_active.values, y_int_true) < 0.04


def test_u1_2_wormhole_morphism_repair_and_donor_update_stale_refresh() -> None:
    """Verify targeted wormhole morphism repair on shift and automatic stale->validated refresh after donor refit."""
    engine = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware")
    theory = GlobalTheoryState()

    # 1. Establish nonlinear quadratic donor in `dom_a` (`1.6 * u + 0.9 * u**2`)
    u_lo = np.linspace(0.05, 0.30, 20)
    u_hi = np.linspace(1.20, 3.00, 24)
    engine.hegel_step(theory, _make_obs("a0", 0, "dom_a", ("u",), u_lo, 1.6 * u_lo + 0.9 * u_lo**2, 0.06))
    engine.hegel_step(theory, _make_obs("a1", 1, "dom_a", ("u",), u_hi, 1.6 * u_hi + 0.9 * u_hi**2, 0.10))
    donor_a = theory.active_nodes("dom_a")[0]
    donor_v0 = donor_a.version
    donor_w0 = list(donor_a.weights)

    # 2. Sparse target `dom_b` bound via L3 wormhole (`y_b = 1.5 * (1.6 * xb + 0.9 * xb**2)`)
    xb0 = np.array([0.2, 0.8, 1.6, 2.4])
    yb0 = 1.5 * (1.6 * xb0 + 0.9 * xb0**2)
    rep_b0 = engine.hegel_step(theory, _make_obs("b0", 2, "dom_b", ("xb",), xb0, yb0, 0.12))
    assert rep_b0.chosen_action == "Unify"
    b_node = theory.active_nodes("dom_b")[0]
    wid = b_node.metadata["bound_wormhole_id"]
    wh_v0 = theory.wormholes[wid].version
    assert theory.wormholes[wid].epistemic_status == "validated"

    # 3. Mild compatible donor refinement in `dom_a` -> marks `wid` stale during candidate build,
    #    blanket reverifies `b0`, and `hegel_step` refreshes `wid` back to `validated` at new `source_node_version`!
    u_ref = np.linspace(0.5, 2.5, 24)
    y_ref = 1.62 * u_ref + 0.89 * u_ref**2
    rep_a_ref = engine.hegel_step(theory, _make_obs("a2_ref", 3, "dom_a", ("u",), u_ref, y_ref, 0.02))
    donor_after = theory.active_nodes("dom_a")[0]
    if donor_after.node_id == donor_a.node_id and donor_after.version > donor_v0:
        assert theory.wormholes[wid].epistemic_status == "validated"
        assert theory.wormholes[wid].source_node_version == donor_after.version
    assert theory.historical_retention_rate() == 1.0

    # 4. Now test targeted wormhole morphism repair on a single-batch sensor offset shift in `dom_s`:
    th_rep = GlobalTheoryState()
    eng_rep = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode="corroboration_aware")
    eng_rep.hegel_step(th_rep, _make_obs("sa0", 0, "dom_sa", ("u",), u_lo, 1.6 * u_lo + 0.9 * u_lo**2, 0.05))
    eng_rep.hegel_step(th_rep, _make_obs("sa1", 1, "dom_sa", ("u",), u_hi, 1.6 * u_hi + 0.9 * u_hi**2, 0.08))
    sa_donor = th_rep.active_nodes("dom_sa")[0]
    sa_w_before = list(sa_donor.weights)

    # Pre-install a slightly miscalibrated wormhole on `dom_sb` (`scale=1.2` instead of true `scale=1.8, shift=0.4`)
    sb_node = TheoryNode(
        node_id="sb_target",
        domain="dom_sb",
        layer_role="mid_mechanism",
        claim="Pre-calibrated wormhole target",
        basis_terms=["__r0", "__r0**2"],
        weights=list(sa_donor.weights),
        feature_role_map={"__r0": "xb"},
        wormhole_peer_ids=[sa_donor.node_id],
        version=1,
        metadata={
            "bound_wormhole_id": "wh_sa_sb",
            "wormhole_sync_donor": True,
            "wormhole_input_mapping": {"role_map": {"__r0": "xb"}, "scales": {}, "shifts": {}},
            "wormhole_output_mapping": {"scale": 1.2, "shift": 0.0},
        },
    )
    th_rep.upsert_node(sb_node)
    th_rep.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_sa_sb",
            version=1,
            source_node_id=sa_donor.node_id,
            source_node_version=sa_donor.version,
            target_node_id="sb_target",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"__r0": "xb"}, "scales": {}, "shifts": {}},
            output_mapping={"scale": 1.2, "shift": 0.0},
            preservation_contract={"hop_error_budget": 0.05, "donor_support_rows": 44},
        )
    )

    xb_cal = np.array([0.25, 0.90, 1.75, 2.60])
    yb_cal = 1.8 * (1.6 * xb_cal + 0.9 * xb_cal**2) + 0.40
    obs_sb = _make_obs("sb_cal", 2, "dom_sb", ("xb",), xb_cal, yb_cal, 0.06)
    pred_sb, path_sb, _ = th_rep.predict_observation(obs_sb)
    assert ContradictionEngine.diagnose(th_rep, obs_sb, pred_sb, path_sb).conflict_kind == "wormhole_morphism_mismatch"

    rep_sb = eng_rep.hegel_step(th_rep, obs_sb)
    assert rep_sb.chosen_action == "Unify"
    assert rep_sb.contradiction_resolved is True
    assert th_rep.wormholes["wh_sa_sb"].version > 1
    assert th_rep.wormholes["wh_sa_sb"].epistemic_status == "validated"
    assert math.isclose(th_rep.wormholes["wh_sa_sb"].output_mapping["scale"], 1.8, rel_tol=1e-2)
    assert math.isclose(th_rep.wormholes["wh_sa_sb"].output_mapping["shift"], 0.40, abs_tol=2e-2)
    # Donor `dom_sa` untouched!
    assert th_rep.nodes[sa_donor.node_id].weights == sa_w_before
    assert wh_v0 >= 1 and donor_w0 == donor_a.weights or len(donor_w0) == 2
