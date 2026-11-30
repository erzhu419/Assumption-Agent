"""Stage U2 — Generalized Wormhole <-> Falsifiable Concept Language Duality Test Suite.

Covers Track A (`U2.0 + U2.1 + U2.2`):
  1. `U2.0`: `ConceptContract` AST & type/version validation, cycle & refuted/guard fail-closed execution,
     `WormholeView` & `ConceptView` single-state invariants, zero legacy digest drift when concepts are absent,
     atomic checkpoint save/load & `RevisionTransaction` rollback, and 100% `DynamicRevisionBlanket` parity.
  2. `U2-A`: 1st-order Wormhole -> Concept lifting across 2 domains + sparse (`n=4`) unseen 3rd-domain instantiation.
  3. `U2-B`: 2nd-order compositional `C_2(C_1)` lifting & sparse (`n=5`) unseen 4th-domain transfer beating `U1_5_Frozen_Baseline`.
  4. `U2-C`: Dialectical concept refutation cascade (`C_1 v1 -> C_1 v2` -> `C_2(C_1 v2)`) beating `Dynamic_Library_Baseline`.
  5. `U2-D`: False commonality immunity without corrupting `C_1` or donor domains.
  6. `InventOperator`: Zero-token beyond-`L_0` concept synthesis & fail-closed untrusted `TheoryPatch(..., concept_spec=...)`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import (
    ConceptContract,
    EXECUTION_ERROR,
    GeneralizedWormhole,
    TheoryNode,
    TheoryPatch,
    VALID_IN_SCOPE,
    WorldObservation,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_revision_blanket import (
    DynamicRevisionBlanket,
    verify_blanket_equivalence_with_full_reverify,
    verify_per_candidate_blanket_parity,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState, evaluate_basis_term


def _obs(
    evidence_id: str,
    step_index: int,
    domain: str,
    feature_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    tolerance: float = 0.08,
) -> WorldObservation:
    x_arr = np.asarray(x_mat, dtype=float).reshape(len(x_mat), len(feature_names))
    y_arr = np.asarray(y_vec, dtype=float).reshape(len(x_mat))
    return WorldObservation(
        evidence_id=evidence_id,
        step_index=step_index,
        domain=domain,
        feature_names=feature_names,
        x_rows=tuple(tuple(float(v) for v in row) for row in x_arr),
        y_values=tuple(float(v) for v in y_arr),
        tolerance=tolerance,
    )


# ============================================================================
# 1. U2.0 — ConceptContract Validation, Fail-Closed Execution & Zero Drift
# ============================================================================


def test_u2_0_concept_contract_ast_and_signature_validation() -> None:
    valid = ConceptContract(
        concept_id="c_mm",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.2},
        parameter_constraints={"p0": (0.01, 50.0)},
        applicability_guard=({"field": "__a0", "op": ">=", "value": 0.0},),
        epistemic_status="semantically_verified",
    )
    recovered = ConceptContract.from_dict(valid.to_dict())
    assert recovered == valid
    assert recovered.semantic_digest() == valid.semantic_digest()
    assert recovered.mdl_bits() > 0.0

    # Reserved / builtin / role-slot identifiers rejected
    for bad_id in ("exp", "abs", "__r0", "__a0", "for", "eval"):
        with pytest.raises(ValueError):
            ConceptContract(concept_id=bad_id, version=1, input_roles=("__a0",), output_role="y", body_ir="__a0")

    # Unbound variable in `body_ir` rejected
    with pytest.raises(ValueError, match="(?i)unbound variable"):
        ConceptContract(concept_id="c_bad", version=1, input_roles=("__a0",), output_role="y", body_ir="__a0 + secret_z")

    # Direct self-recursion rejected
    with pytest.raises(ValueError, match="(?i)self-recurs"):
        ConceptContract(concept_id="c_rec", version=1, input_roles=("__a0",), output_role="y", body_ir="c_rec(__a0)")

    # Undeclared sub-concept call missing from `dependency_concept_versions` rejected
    with pytest.raises(ValueError, match="(?i)dependency_concept_versions"):
        ConceptContract(
            concept_id="c_hi",
            version=1,
            input_roles=("__a0",),
            output_role="y",
            body_ir="c_mm(__a0) * 2.0",
            dependency_concept_versions={},
        )

    # Disallowed Python AST constructs (attribute access / comprehensions / eval) rejected
    with pytest.raises(ValueError):
        ConceptContract(concept_id="c_attr", version=1, input_roles=("__a0",), output_role="y", body_ir="(__a0).__class__")


def test_u2_0_fail_closed_execution_cycles_refuted_and_guards(tmp_path: Path) -> None:
    th = GlobalTheoryState()
    empty_legacy_sha = th.state_digest()

    c1 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.5},
        parameter_constraints={"p0": (0.01, 20.0)},
        applicability_guard=({"field": "__a0", "op": ">=", "value": 0.0},),
        epistemic_status="active",
    )
    c2 = ConceptContract(
        concept_id="c_02",
        version=1,
        input_roles=("__a0", "__a1"),
        output_role="y",
        body_ir="(c_01(__a0) / (1.0 + p0 * __a1))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.8},
        parameter_constraints={"p0": (0.01, 20.0)},
        dependency_concept_versions={"c_01": 1},
        epistemic_status="transfer_validated",
    )
    th.register_concept_node(c1)
    th.register_concept_node(c2)
    assert set(th.concept_view().keys()) == {"c_01", "c_02"}
    assert th.state_digest() != empty_legacy_sha

    mech = TheoryNode(
        node_id="mech_d1",
        domain="d1",
        layer_role="mid_mechanism",
        claim="2nd-order concept predictor",
        basis_terms=["c_02(__r0, __r1)"],
        weights=[3.0],
        feature_role_map={"__r0": "s", "__r1": "m"},
        causal_parents=["s", "m"],
        version=1,
        epistemic_status="active",
        metadata={"bound_concept_versions": {"c_02": 1, "c_01": 1}},
    )
    th.upsert_node(mech)
    th.validate_graph_integrity()

    x_ok = np.array([[1.0, 0.5], [2.0, 1.0]], dtype=float)
    pred = th.predict_rows_detailed("d1", ("s", "m"), x_ok)
    assert pred.execution_status == VALID_IN_SCOPE
    assert pred.executed_concept_versions == {"c_02": 1, "c_01": 1}
    expected = 3.0 * ((x_ok[:, 0] / (1.0 + 0.5 * x_ok[:, 0])) / (1.0 + 0.8 * x_ok[:, 1]))
    np.testing.assert_allclose(pred.values, expected, rtol=1e-10, atol=1e-10)

    # Atomic checkpoint persistence preserves ConceptView + exact predictions & receipts
    ckpt = tmp_path / "u2_state.json"
    th.save_checkpoint(ckpt)
    reloaded = GlobalTheoryState.load_checkpoint(ckpt)
    assert reloaded.state_digest() == th.state_digest()
    assert reloaded.active_concept_index_digest() == th.active_concept_index_digest()
    pred_reloaded = reloaded.predict_rows_detailed("d1", ("s", "m"), x_ok)
    np.testing.assert_allclose(pred_reloaded.values, pred.values, rtol=0.0, atol=1e-12)
    assert pred_reloaded.executed_concept_versions == {"c_02": 1, "c_01": 1}

    # Concept applicability_guard violation (`s = -0.5 < 0.0`) fails closed with EXECUTION_ERROR
    pred_guard_fail = th.predict_rows_detailed("d1", ("s", "m"), np.array([[-0.5, 0.5]], dtype=float))
    assert pred_guard_fail.execution_status == EXECUTION_ERROR

    # Stale version mismatch when `auto_upgrade_dependents=False` fails closed
    th_stale = th.clone()
    th_stale.revise_concept_version("c_01", replace(c1, version=2), auto_upgrade_dependents=False)
    with pytest.raises(ValueError, match="requires c_01@v1"):
        th_stale.validate_graph_integrity()
    pred_stale = th_stale.predict_rows_detailed("d1", ("s", "m"), x_ok)
    assert pred_stale.execution_status == EXECUTION_ERROR

    # Refuted concept fails closed immediately (`EXECUTION_ERROR`)
    th_ref = th.clone()
    th_ref.register_concept_node(replace(c1, epistemic_status="refuted"))
    pred_ref = th_ref.predict_rows_detailed("d1", ("s", "m"), x_ok)
    assert pred_ref.execution_status == EXECUTION_ERROR

    # Mutual recursion cycle `c_a -> c_b -> c_a` rejected by BOTH evaluator and graph integrity
    ca = ConceptContract(
        concept_id="c_a",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="c_b(__a0) + 1.0",
        dependency_concept_versions={"c_b": 1},
        epistemic_status="active",
    )
    cb = ConceptContract(
        concept_id="c_b",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="c_a(__a0) + 1.0",
        dependency_concept_versions={"c_a": 1},
        epistemic_status="active",
    )
    with pytest.raises(ValueError, match="(?i)cycle"):
        evaluate_basis_term("c_a(x)", {"x": np.array([1.0])}, concept_registry={"c_a": ca, "c_b": cb})
    th_cyc = GlobalTheoryState()
    th_cyc.register_concept_node(ca)
    th_cyc.register_concept_node(cb)
    with pytest.raises(ValueError, match="Cycle detected"):
        th_cyc.validate_graph_integrity()


def test_u2_0_blanket_cascade_exact_parity_and_unrelated_cert_reuse() -> None:
    th = GlobalTheoryState()
    c1 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        output_role="y",
        body_ir="(__a0 / (1.0 + p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.0},
        parameter_constraints={"p0": (0.01, 20.0)},
        epistemic_status="active",
    )
    c2 = ConceptContract(
        concept_id="c_02",
        version=1,
        input_roles=("__a0", "__a1"),
        output_role="y",
        body_ir="(c_01(__a0) * (1.0 + p0 * __a1))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.5},
        parameter_constraints={"p0": (-10.0, 10.0)},
        dependency_concept_versions={"c_01": 1},
        epistemic_status="active",
    )
    th.register_concept_node(c1)
    th.register_concept_node(c2)

    for dom, cid, roles, feats in (
        ("d1", "c_01", ("__r0",), ("x1",)),
        ("d2", "c_01", ("__r0",), ("x2",)),
        ("d3", "c_02", ("__r0", "__r1"), ("x3", "m3")),
    ):
        rmap = dict(zip(roles, feats))
        nd = TheoryNode(
            node_id=f"m_{dom}",
            domain=dom,
            layer_role="mid_mechanism",
            claim=f"{dom} via {cid}",
            basis_terms=[f"{cid}({', '.join(roles)})"],
            weights=[2.0],
            feature_role_map=rmap,
            causal_parents=list(feats),
            version=1,
            epistemic_status="active",
            metadata={
                "bound_wormhole_id": f"wh:concept:{cid}->m_{dom}",
                "wormhole_sync_donor": True,
                "bound_concept_versions": {"c_01": 1} if cid == "c_01" else {"c_02": 1, "c_01": 1},
            },
        )
        th.upsert_node(nd)
        th.register_wormhole(
            GeneralizedWormhole(
                wormhole_id=f"wh:concept:{cid}->m_{dom}",
                version=1,
                source_node_id=f"concept:{cid}",
                source_node_version=1,
                target_node_id=f"m_{dom}",
                target_node_version=1,
                morphism_kind="affine_scale",
                input_mapping={"role_map": rmap, "scales": {}, "shifts": {}},
                output_mapping={"scale": 2.0, "shift": 0.0},
                epistemic_status="validated",
            )
        )

    # Unrelated domain `d_unrel` does NOT depend on any concept
    th.upsert_node(
        TheoryNode(
            node_id="m_unrel",
            domain="d_unrel",
            layer_role="mid_mechanism",
            claim="unrelated linear",
            basis_terms=["u"],
            weights=[4.0],
            causal_parents=["u"],
            version=1,
            epistemic_status="active",
        )
    )

    x1 = np.linspace(0.2, 1.5, 8).reshape(-1, 1)
    x3 = np.column_stack([np.linspace(0.2, 1.5, 8), np.linspace(0.1, 1.0, 8)])
    th.explain_obligation(_obs("e_d1", 0, "d1", ("x1",), x1, 2.0 * (x1[:, 0] / (1.0 + x1[:, 0])), 0.12))
    th.explain_obligation(_obs("e_d2", 1, "d2", ("x2",), x1, 2.0 * (x1[:, 0] / (1.0 + x1[:, 0])), 0.12))
    th.explain_obligation(
        _obs("e_d3", 2, "d3", ("x3", "m3"), x3, 2.0 * (x3[:, 0] / (1.0 + x3[:, 0])) * (1.0 + 0.5 * x3[:, 1]), 0.15)
    )
    th.explain_obligation(_obs("e_unrel", 3, "d_unrel", ("u",), x1, 4.0 * x1[:, 0], 0.10))

    cand = th.clone()
    cand.revise_concept_version("c_01", replace(c1, parameter_values={"p0": 1.08}), auto_upgrade_dependents=True)
    blanket = DynamicRevisionBlanket.compute_candidate_blanket(th, cand)
    assert {"e_d1", "e_d2", "e_d3"} <= set(blanket.obligations_to_reverify)
    assert "e_unrel" in blanket.obligations_certificate_reused

    parity = verify_blanket_equivalence_with_full_reverify(th, cand, blanket)
    assert parity["equivalent"] is True
    assert parity["mismatched_obligation_ids"] == []


# ============================================================================
# 2. U2-A & U2-B — 1st-Order & 2nd-Order Concept Lifting + Sparse Transfer
# ============================================================================


def test_u2_a_and_b_first_and_second_order_concept_lifting_and_sparse_transfer() -> None:
    # True base 1st-order concept: C_1(z) = z / (1 + 1.2 * z)
    # Domain 1: y1 = 5.0 * C_1(s1)
    # Domain 2: y2 = 8.0 * C_1(2.0 * s2)
    # Domain 3 (2nd-order C_2(C_1)): y3 = 6.0 * C_1(s3) / (1 + 0.9 * m3)
    # Domain 4 (sparse n=5 unseen 2nd-order transfer!): y4 = 10.0 * C_1(1.5 * s4) / (1 + 0.9 * m4)
    s_dense = np.linspace(0.15, 4.0, 14).reshape(-1, 1)
    obs_d1_a = _obs("d1_low", 0, "d1", ("s1",), s_dense[:7], 5.0 * (s_dense[:7, 0] / (1.0 + 1.2 * s_dense[:7, 0])), 0.08)
    obs_d1_b = _obs("d1_high", 1, "d1", ("s1",), s_dense[7:], 5.0 * (s_dense[7:, 0] / (1.0 + 1.2 * s_dense[7:, 0])), 0.08)

    s2 = np.linspace(0.1, 2.0, 10).reshape(-1, 1)
    obs_d2 = _obs("d2_batch", 2, "d2", ("s2",), s2, 8.0 * ((2.0 * s2[:, 0]) / (1.0 + 1.2 * (2.0 * s2[:, 0]))), 0.09)

    # Sparse unseen 1st-order domain `d2_sparse` (`n=4` rows!)
    s2_sp = np.array([[0.15], [0.55], [1.30], [2.40]], dtype=float)
    obs_d2_sp = _obs(
        "d2_sp", 3, "d2_sparse", ("q",), s2_sp, 3.5 * ((0.8 * s2_sp[:, 0]) / (1.0 + 1.2 * (0.8 * s2_sp[:, 0]))), 0.08
    )

    # Domain 3: 2nd-order modulated mechanism (`s3`, `m3`)
    rng = np.random.default_rng(42)
    s3_a = np.linspace(0.2, 1.0, 8)
    m3_a = np.zeros(8)
    x3_a = np.column_stack([s3_a, m3_a])
    y3_a = 6.0 * (s3_a / (1.0 + 1.2 * s3_a)) / (1.0 + 0.9 * m3_a)
    obs_d3_a = _obs("d3_base", 4, "d3", ("s3", "m3"), x3_a, y3_a, 0.09)

    s3_b = rng.uniform(0.3, 3.8, size=14)
    m3_b = rng.uniform(0.4, 3.0, size=14)
    x3_b = np.column_stack([s3_b, m3_b])
    y3_b = 6.0 * (s3_b / (1.0 + 1.2 * s3_b)) / (1.0 + 0.9 * m3_b)
    obs_d3_b = _obs("d3_mod", 5, "d3", ("s3", "m3"), x3_b, y3_b, 0.09)

    # Domain 4: SPARSE (`n = 5` rows!) unseen 2nd-order domain
    x4_sp = np.array(
        [
            [0.20, 0.10],
            [0.60, 0.80],
            [1.20, 0.30],
            [2.10, 1.60],
            [3.00, 2.40],
        ],
        dtype=float,
    )
    y4_sp = 10.0 * ((1.5 * x4_sp[:, 0]) / (1.0 + 1.2 * (1.5 * x4_sp[:, 0]))) / (1.0 + 0.9 * x4_sp[:, 1])
    obs_d4_sp = _obs("d4_sparse", 6, "d4", ("u4", "inh4"), x4_sp, y4_sp, 0.12)

    # Far-OOD test grid on Domain 4
    x4_ood = np.array(
        [
            [0.35, 2.80],
            [1.80, 0.05],
            [4.20, 0.60],
            [4.80, 3.20],
        ],
        dtype=float,
    )
    y4_ood = 10.0 * ((1.5 * x4_ood[:, 0]) / (1.0 + 1.2 * (1.5 * x4_ood[:, 0]))) / (1.0 + 0.9 * x4_ood[:, 1])

    eng_u2 = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
    )
    th_u2 = GlobalTheoryState()
    for step_obs in (obs_d1_a, obs_d1_b, obs_d2, obs_d2_sp, obs_d3_a, obs_d3_b, obs_d4_sp):
        rep = eng_u2.hegel_step(th_u2, step_obs)
        assert rep.contradiction_resolved is True
        assert rep.historical_retention_rate == 1.0

    # Verify U2-A & U2-B concept hierarchy
    concepts = th_u2.concept_view()
    assert len(concepts) >= 2
    higher_order = [c for c in concepts.values() if len(c.dependency_concept_versions) >= 1]
    assert len(higher_order) >= 1
    c2_live = higher_order[0]
    c1_id = next(iter(c2_live.dependency_concept_versions.keys()))
    assert c1_id in concepts
    assert concepts[c1_id].epistemic_status == "active"

    # Verify per-candidate blanket parity on `d4_sparse`
    cand_parity = verify_per_candidate_blanket_parity(eng_u2, th_u2, obs_d4_sp)
    assert cand_parity["equivalent"] is True

    # Verify `d4` prediction executes BOTH `c2` and `c1` and generalizes to far OOD!
    pred_d4_ood = th_u2.predict_rows_detailed("d4", ("u4", "inh4"), x4_ood)
    assert pred_d4_ood.execution_status == VALID_IN_SCOPE
    assert c2_live.concept_id in pred_d4_ood.executed_concept_versions
    assert c1_id in pred_d4_ood.executed_concept_versions
    rmse_u2_ood = float(np.sqrt(np.mean((y4_ood - pred_d4_ood.values) ** 2)))
    assert rmse_u2_ood <= 0.12

    # Compare against `U1_5_Frozen_Baseline` (`concept_evolution_enabled=False`) on identical stream!
    eng_frozen = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=False,
    )
    th_frozen = GlobalTheoryState()
    for step_obs in (obs_d1_a, obs_d1_b, obs_d2, obs_d2_sp, obs_d3_a, obs_d3_b, obs_d4_sp):
        eng_frozen.hegel_step(th_frozen, step_obs)
    assert th_frozen.concept_view() == {}
    pred_frozen_ood = th_frozen.predict_rows_detailed("d4", ("u4", "inh4"), x4_ood)
    rmse_frozen_ood = (
        float(np.sqrt(np.mean((y4_ood - pred_frozen_ood.values) ** 2)))
        if np.all(np.isfinite(pred_frozen_ood.values))
        else float("inf")
    )
    assert rmse_u2_ood < 0.25 * rmse_frozen_ood


# ============================================================================
# 3. U2-C — Dialectical Concept Refutation Cascade vs Append-Only Library
# ============================================================================


def test_u2_c_concept_refutation_cascade_upgrades_higher_order_dependents() -> None:
    # True underlying base concept has Haldane substrate inhibition:
    #   g*(z) = z / (1 + 0.8 * z + 0.18 * z^2)
    # On moderate substrate z in [0.1, 1.0], Michaelis-Menten z / (1 + ~0.95 * z) fits within tolerance!
    # Later high-substrate counterexample z in [2.2, 6.0] in D1 refutes v1 -> upgrades C_1 to v2,
    # automatically cascading into C_2(C_1 v2) on D3 BEFORE D3 ever sees high substrate!
    def g_true(z: np.ndarray) -> np.ndarray:
        return z / (1.0 + 0.8 * z + 0.18 * (z**2))

    s1_mod = np.linspace(0.10, 1.00, 10).reshape(-1, 1)
    obs_1a = _obs("c_d1_a", 0, "d1", ("s1",), s1_mod[:5], 6.0 * g_true(s1_mod[:5, 0]), 0.08)
    obs_1b = _obs("c_d1_b", 1, "d1", ("s1",), s1_mod[5:], 6.0 * g_true(s1_mod[5:, 0]), 0.08)

    s2_mod = np.linspace(0.08, 0.65, 9).reshape(-1, 1)
    obs_2 = _obs("c_d2_mod", 2, "d2", ("s2",), s2_mod, 9.0 * g_true(1.5 * s2_mod[:, 0]), 0.09)

    s3_base = np.linspace(0.12, 0.95, 8)
    obs_3a = _obs("c_d3_base", 3, "d3", ("s3", "m3"), np.column_stack([s3_base, np.zeros(8)]), 7.0 * g_true(s3_base), 0.09)
    rng = np.random.default_rng(7)
    s3_m = rng.uniform(0.15, 0.95, size=12)
    m3_m = rng.uniform(0.3, 2.5, size=12)
    obs_3b = _obs(
        "c_d3_mod", 4, "d3", ("s3", "m3"), np.column_stack([s3_m, m3_m]), 7.0 * g_true(s3_m) / (1.0 + 0.75 * m3_m), 0.09
    )

    # Step 5: High-substrate counterexample in `d1` ONLY (`s1 in [2.2, 6.0]`)!
    s1_hi = np.linspace(2.2, 6.0, 10).reshape(-1, 1)
    obs_1_refute = _obs("c_d1_refute", 5, "d1", ("s1",), s1_hi, 6.0 * g_true(s1_hi[:, 0]), 0.09)

    # Unseen high-substrate OOD probe on `d3` (which NEVER saw `s3 > 0.95`!)
    x3_hi_ood = np.array([[2.8, 0.5], [3.8, 1.2], [5.0, 0.3], [5.8, 1.8]], dtype=float)
    y3_hi_ood = 7.0 * g_true(x3_hi_ood[:, 0]) / (1.0 + 0.75 * x3_hi_ood[:, 1])

    eng_full = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )
    th_full = GlobalTheoryState()
    for step_obs in (obs_1a, obs_1b, obs_2, obs_3a, obs_3b, obs_1_refute):
        rep = eng_full.hegel_step(th_full, step_obs)
        assert rep.contradiction_resolved is True
        assert rep.historical_retention_rate == 1.0

    # Both `c_01` and `c_02` must have upgraded to version >= 2!
    c_map = th_full.concept_view()
    c_hi = [c for c in c_map.values() if c.dependency_concept_versions][0]
    c_base_id = next(iter(c_hi.dependency_concept_versions.keys()))
    assert c_map[c_base_id].version >= 2
    assert c_hi.version >= 2
    assert c_hi.dependency_concept_versions[c_base_id] == c_map[c_base_id].version

    pred_d3_full = th_full.predict_rows_detailed("d3", ("s3", "m3"), x3_hi_ood)
    assert pred_d3_full.execution_status == VALID_IN_SCOPE
    rmse_d3_full = float(np.sqrt(np.mean((y3_hi_ood - pred_d3_full.values) ** 2)))
    assert rmse_d3_full <= 0.14

    # Compare against `Dynamic_Library_Baseline` (`concept_refutation_cascade_enabled=False`)!
    eng_lib = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=False,
    )
    th_lib = GlobalTheoryState()
    for step_obs in (obs_1a, obs_1b, obs_2, obs_3a, obs_3b, obs_1_refute):
        eng_lib.hegel_step(th_lib, step_obs)

    pred_d3_lib = th_lib.predict_rows_detailed("d3", ("s3", "m3"), x3_hi_ood)
    rmse_d3_lib = float(np.sqrt(np.mean((y3_hi_ood - pred_d3_lib.values) ** 2)))
    assert rmse_d3_full < 0.25 * rmse_d3_lib


# ============================================================================
# 4. U2-D — False Commonality Immunity Without Corrupting Shared Concept
# ============================================================================


def test_u2_d_false_commonality_isolated_without_corrupting_donor_concept() -> None:
    # D1 is genuine saturation over [0.1, 4.0]: y1 = 5 * x / (1 + 1.0 * x)
    x1 = np.linspace(0.15, 4.0, 14).reshape(-1, 1)
    obs_d1_a = _obs("fc_d1_a", 0, "d1", ("x1",), x1[:7], 5.0 * (x1[:7, 0] / (1.0 + x1[:7, 0])), 0.07)
    obs_d1_b = _obs("fc_d1_b", 1, "d1", ("x1",), x1[7:], 5.0 * (x1[7:, 0] / (1.0 + x1[7:, 0])), 0.07)

    # D2 true law is quadratic turnover `y2 = 4.5 * x2 - 1.4 * x2^2`!
    # On narrow low regime [0.05, 0.25] it mimics saturation, then diverges sharply on [1.2, 3.0]!
    x2_narrow = np.linspace(0.05, 0.25, 8).reshape(-1, 1)
    obs_d2_narrow = _obs("fc_d2_low", 2, "d2", ("x2",), x2_narrow, 4.5 * x2_narrow[:, 0] - 1.4 * (x2_narrow[:, 0] ** 2), 0.08)
    x2_div = np.linspace(1.2, 3.0, 10).reshape(-1, 1)
    obs_d2_div = _obs("fc_d2_div", 3, "d2", ("x2",), x2_div, 4.5 * x2_div[:, 0] - 1.4 * (x2_div[:, 0] ** 2), 0.09)

    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )
    th = GlobalTheoryState()
    for step_obs in (obs_d1_a, obs_d1_b, obs_d2_narrow, obs_d2_div):
        rep = eng.hegel_step(th, step_obs)
        assert rep.contradiction_resolved is True
        assert rep.historical_retention_rate == 1.0

    # Verify D1 saturation OOD remains completely uncorrupted AND D2 quadratic OOD is accurate
    x1_ood = np.array([[5.0], [6.5]], dtype=float)
    p_d1 = th.predict_rows_detailed("d1", ("x1",), x1_ood)
    assert float(np.sqrt(np.mean((5.0 * (x1_ood[:, 0] / (1.0 + x1_ood[:, 0])) - p_d1.values) ** 2))) <= 0.08

    x2_ood = np.array([[3.4], [3.8]], dtype=float)
    p_d2 = th.predict_rows_detailed("d2", ("x2",), x2_ood)
    assert float(np.sqrt(np.mean(((4.5 * x2_ood[:, 0] - 1.4 * (x2_ood[:, 0] ** 2)) - p_d2.values) ** 2))) <= 0.12


# ============================================================================
# 5. InventOperator — Zero-Token Synthesis & Fail-Closed External TheoryPatch
# ============================================================================


def test_u2_2_invent_operator_zero_token_and_untrusted_external_patch() -> None:
    # Ricker damped activation `y = 7.5 * x * exp(-0.8 * x)` is outside base L_0 polynomial/MM grammar!
    x_d1 = np.linspace(0.15, 4.5, 16).reshape(-1, 1)
    y_d1 = 7.5 * x_d1[:, 0] * np.exp(-0.8 * x_d1[:, 0])
    obs_1 = _obs("inv_d1", 0, "d_ricker_1", ("x",), x_d1, y_d1, 0.07)

    # Sparse 2nd domain `n = 4` rows with scaled Ricker `y2 = 12.0 * (1.5 * q) * exp(-0.8 * (1.5 * q))`
    q_d2 = np.array([[0.2], [0.7], [1.6], [2.6]], dtype=float)
    y_d2 = 12.0 * (1.5 * q_d2[:, 0]) * np.exp(-0.8 * (1.5 * q_d2[:, 0]))
    obs_2 = _obs("inv_d2", 1, "d_ricker_2", ("q",), q_d2, y_d2, 0.08)

    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
    )
    th = GlobalTheoryState()
    r1 = eng.hegel_step(th, obs_1)
    assert r1.chosen_action == "InventOperator"
    assert r1.contradiction_resolved is True
    assert len(th.concept_view()) == 1

    r2 = eng.hegel_step(th, obs_2)
    assert r2.chosen_action == "Unify"
    assert r2.contradiction_resolved is True

    q_ood = np.array([[0.4], [1.1], [3.2]], dtype=float)
    y_ood = 12.0 * (1.5 * q_ood[:, 0]) * np.exp(-0.8 * (1.5 * q_ood[:, 0]))
    pred_ood = th.predict_rows_detailed("d_ricker_2", ("q",), q_ood)
    assert pred_ood.execution_status == VALID_IN_SCOPE
    assert len(pred_ood.executed_concept_versions) == 1
    assert float(np.sqrt(np.mean((y_ood - pred_ood.values) ** 2))) <= 0.08

    # Now test untrusted external proposer sending BOTH malicious/invalid AND valid `InventOperator` TheoryPatches!
    def _mock_proposer(pub_th: GlobalTheoryState, pub_obs: WorldObservation, _diag, _blanket):
        base_sha = pub_th.theory_sha256()
        return [
            # 1. Malicious code injection -> MUST be rejected fail-closed!
            {
                "base_theory_sha256": base_sha,
                "operation": "InventOperator",
                "domain": pub_obs.domain,
                "concept_spec": {
                    "concept_id": "c_evil",
                    "version": 1,
                    "input_roles": ["__a0"],
                    "output_role": "y",
                    "body_ir": "__import__('os').system('echo pwned')",
                },
            },
            # 2. Refuted status injection -> MUST be rejected fail-closed!
            TheoryPatch(
                base_theory_sha256=base_sha,
                operation="InventOperator",
                domain=pub_obs.domain,
                concept_spec={
                    "concept_id": "c_ref_inject",
                    "version": 1,
                    "input_roles": ["__a0"],
                    "output_role": "y",
                    "body_ir": "tanh(__a0)",
                    "epistemic_status": "refuted",
                },
            ),
            # 3. Valid Hill cooperativity `(__a0 ** 3) / (1.0 + p0 * (__a0 ** 3))` -> compiled, fitted & verified!
            TheoryPatch(
                base_theory_sha256=base_sha,
                operation="InventOperator",
                domain=pub_obs.domain,
                feature_role_map={"__a0": "h"},
                concept_spec={
                    "concept_id": "c_hill3",
                    "version": 1,
                    "input_roles": ["__a0"],
                    "output_role": "y",
                    "body_ir": "((__a0 ** 3) / (1.0 + p0 * (__a0 ** 3)))",
                    "parameter_names": ["p0"],
                    "parameter_values": {"p0": 1.0},
                    "parameter_constraints": {"p0": [0.01, 50.0]},
                    "epistemic_status": "candidate",
                },
            ),
        ]

    _mock_proposer.replay_callback_id = "test_mock_u2_proposer_v1"  # type: ignore[attr-defined]
    eng_ext = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
        external_proposer=_mock_proposer,
    )
    th_ext = GlobalTheoryState()
    x_h = np.linspace(0.2, 3.5, 16).reshape(-1, 1)
    y_h = 9.0 * ((x_h[:, 0] ** 3) / (1.0 + 1.4 * (x_h[:, 0] ** 3)))
    obs_h = _obs("hill3_obs", 0, "d_hill3", ("h",), x_h, y_h, 0.06)

    rep_ext = eng_ext.hegel_step(th_ext, obs_h)
    assert rep_ext.contradiction_resolved is True
    assert "c_evil" not in th_ext.all_concept_contracts()
    assert "c_ref_inject" not in th_ext.all_concept_contracts()
    assert "c_hill3" in th_ext.concept_view()
    assert th_ext.concept_view()["c_hill3"].epistemic_status == "semantically_verified"
    assert th_ext.verification_receipts.counts().get("rejected_candidate_work", 0) >= 2


def test_u2_replay_kernel_and_policy_guided_seamless_integration(tmp_path: Path) -> None:
    """Verify Track A (`m11_*`) + Track B (`m12_replay_kernel`, `m12_revision_policy`) seamless integration."""
    from hegel_machine.cognition.m12_replay_kernel import (
        ExactCounterfactualReplayKernel,
        TrajectoryRecorder,
        extract_engine_replay_config,
    )
    from hegel_machine.cognition.m12_revision_policy import (
        LearnedRevisionPolicy,
        PolicyGuidedRevisionEngine,
        collect_policy_training_dataset,
    )

    eng_chk = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )
    cfg = extract_engine_replay_config(eng_chk)
    assert cfg["config_supported_for_exact_replay"] is True
    assert cfg["concept_evolution_enabled"] is True
    assert cfg["concept_refutation_cascade_enabled"] is True

    # Build a compact U2 training world exercising InventOperator + Unify
    s_tr = np.linspace(0.2, 3.2, 12).reshape(-1, 1)
    w1 = [
        _obs("tr_h1", 0, "d_hill", ("s",), s_tr, 6.0 * ((s_tr[:, 0] ** 2) / (1.0 + 1.1 * (s_tr[:, 0] ** 2))), 0.06),
        _obs("tr_h2", 1, "d_hill_2", ("q",), s_tr[:6], 9.0 * (((1.5 * s_tr[:6, 0]) ** 2) / (1.0 + 1.1 * ((1.5 * s_tr[:6, 0]) ** 2))), 0.07),
    ]
    snaps, steps, kernel = collect_policy_training_dataset(
        [w1],
        jsonl_path=tmp_path / "u2_train_traj.jsonl",
        engine_kwargs={
            "epistemic_scoring_mode": "corroboration_aware",
            "concept_evolution_enabled": True,
            "concept_refutation_cascade_enabled": True,
        },
    )
    assert len(snaps) >= 1
    assert len(steps) >= 2
    assert kernel.conflict_count == 0
    assert any(st.chosen_action == "InventOperator" for st in steps)

    pol = LearnedRevisionPolicy.fit(
        snaps,
        policy_objective_mode="cost_normalized_roi",
        training_seed_tag="u2_test_seed",
    )
    base_eval = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        concept_evolution_enabled=True,
    )
    guided = PolicyGuidedRevisionEngine(base_eval, mode="learned", learned_policy=pol)
    eval_jsonl = tmp_path / "u2_eval_traj.jsonl"
    rec_eval = TrajectoryRecorder(jsonl_path=eval_jsonl, store_post_snapshots=True)
    th_eval = GlobalTheoryState()
    s_ev = np.linspace(0.2, 3.0, 12).reshape(-1, 1)
    obs_ev1 = _obs("ev_1", 0, "d_ev1", ("u",), s_ev, 5.0 * (s_ev[:, 0] * np.exp(-0.7 * s_ev[:, 0])), 0.06)
    obs_ev2 = _obs("ev_2", 1, "d_ev2", ("v",), s_ev[:5], 8.0 * ((1.4 * s_ev[:5, 0]) * np.exp(-0.7 * (1.4 * s_ev[:5, 0]))), 0.07)
    r1 = rec_eval.run_step(guided, th_eval, obs_ev1)
    r2 = rec_eval.run_step(guided, th_eval, obs_ev2)
    assert r1.contradiction_resolved is True
    assert r2.contradiction_resolved is True
    assert len(th_eval.concept_view()) >= 1
    assert th_eval.active_concept_index_digest() != ""

    # Exact replay from JSONL restores identical post-state digest including active ConceptContracts!
    eval_kernel = ExactCounterfactualReplayKernel.from_jsonl(eval_jsonl)
    th_replayed = GlobalTheoryState()
    guided_re = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(
            arm="FullHegel",
            epistemic_scoring_mode="corroboration_aware",
            concept_evolution_enabled=True,
        ),
        mode="learned",
        learned_policy=pol,
    )
    out1 = eval_kernel.replay_step(th_replayed, obs_ev1, r1.chosen_action, target_engine=guided_re)
    out2 = eval_kernel.replay_step(th_replayed, obs_ev2, r2.chosen_action, target_engine=guided_re)
    assert out1.post_theory_sha256 == rec_eval.steps[0].post_theory_sha256
    assert out2.post_theory_sha256 == rec_eval.steps[1].post_theory_sha256
    assert th_replayed.state_digest() == th_eval.state_digest()
    assert th_replayed.active_concept_index_digest() == th_eval.active_concept_index_digest()

