"""Stage U3.0 + U3.1 — Recursive Dialectical Concept–Policy Coevolution Contract Tests (`G1`–`G5`).

Covers Track A closures from `04_neon_chief_architect_final_ruling.md`:
  - Legacy `0.000%` digest/schema invariance when U3 fields are at default values
  - `G1` (`P0-01A` + `P0-01B`): `GlobalTheoryState.execution_context(...)`, ordinary external concept calls,
    same-ID `ConceptContract` upgrade normalization (`AncestorReweight` / `Generalize`), parameter seed clamping,
    historical domain revision (`patch.domain != obs.domain`), and atomic `compound_group_id` transactions
  - `G2`: Mixed-caller dependency closure (wormhole + plain `SymbolicMechanism` AST + repeated AST + diamond
    higher-order DAG `C3(C1, C2)`) and topological joint concept revision with 100% blanket equivalence
  - `G3`: Runtime `"shared" / "domain" / "instance"` `concept_param_bindings` isolation, MDL accounting,
    and canonical reference-domain gauge `PARAMETER_GAUGE_VERSION = "u3_ref_gauge_v1"`
  - `G4`: `retain_with_new_evidence`, anti-gaming `fixed_denominator_epistemic_progress` (`R_explain`, `R_abstain`)
    & `compute_delta_r_retro`, `garbage_collect_concepts` (`active -> deprecated -> archived` + historical
    snapshot resolution), and atomic `(H_g, pi_g)` checkpoint save/restore
  - `G5-A` & `G5-B`: `export_generation_prior`, `clone_without_concepts` (`allow_rediscovery`), higher-order
    `C_2(C_1)` composition, `select_generation_exploration_targets`, leak-free executed-only
    `update_policy_from_generation_trajectories`, and replay method-override closure (`U3-P1-06`, `P2-01/02`)
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import (
    CONCEPT_LIFECYCLE_STATES,
    CONCEPT_SCOPE_TIERS,
    ConceptContract,
    PARAMETER_GAUGE_VERSION,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    UNIFIED_NLL_MDL_MODE,
    WorldObservation,
    classify_concept_mint_provenance,
    evaluate_donor_corruption,
    summarize_concept_mint_provenance,
)
from hegel_machine.cognition.m11_dialectical_engine import (
    DialecticalRevisionEngine,
    select_generation_exploration_targets,
)
from hegel_machine.cognition.m11_revision_blanket import (
    ContradictionEngine,
    DynamicRevisionBlanket,
    verify_blanket_equivalence_with_full_reverify,
)
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    build_reference_gauge,
    compute_delta_r_retro,
    evaluate_basis_term,
    select_canonical_reference_domain,
)
from hegel_machine.cognition.m12_replay_kernel import (
    REPLAY_CONFIG_SCHEMA_VERSION,
    TrajectoryRecorder,
    extract_engine_replay_config,
)
from hegel_machine.cognition.m12_revision_policy import (
    PolicyGuidedRevisionEngine,
    U3_COEVOLUTION_OPERATOR_FAMILIES,
    U3_POLICY_FEATURE_NAMES,
    U3_POLICY_SCHEMA_V4,
    generate_proposals_for_family,
    update_policy_from_generation_trajectories,
)


def _make_obs(
    evidence_id: str,
    domain: str,
    feature_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    step_index: int = 0,
    tolerance: float = 0.08,
) -> WorldObservation:
    return WorldObservation(
        evidence_id=evidence_id,
        domain=domain,
        feature_names=feature_names,
        x_rows=tuple(tuple(float(v) for v in row) for row in x_mat),
        y_values=tuple(float(v) for v in y_vec),
        step_index=step_index,
        tolerance=tolerance,
    )


def _make_symbolic_node(
    node_id: str,
    domain: str,
    mech: SymbolicMechanism,
    *,
    layer_role: str = "mid_mechanism",
    scope_guard: list[dict[str, Any]] | None = None,
    metadata_extra: dict[str, Any] | None = None,
) -> TheoryNode:
    meta = {"symbolic_mechanism": mech.to_dict()}
    if metadata_extra:
        meta.update(metadata_extra)
    return TheoryNode(
        node_id=node_id,
        domain=domain,
        layer_role=layer_role,
        claim=f"{domain}:{mech.expression}",
        basis_terms=[],
        weights=[],
        scope_guard=list(scope_guard or []),
        epistemic_status="active",
        metadata=meta,
    )


# ============================================================================
# 1. Legacy Zero-Drift Invariance
# ============================================================================


def test_legacy_digest_and_schema_invariance_at_defaults() -> None:
    assert PARAMETER_GAUGE_VERSION == "u3_ref_gauge_v1"
    assert {"active", "deprecated", "archived"} <= set(CONCEPT_LIFECYCLE_STATES)
    assert {"global", "domain", "instance"} <= set(CONCEPT_SCOPE_TIERS)

    c_leg = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 1.5},
        epistemic_status="semantically_verified",
    )
    cd = c_leg.to_dict()
    for u3_key in (
        "reference_gauge",
        "introduced_generation",
        "scope_tier",
        "lifecycle_state",
        "minted_by",
        "metadata",
    ):
        assert u3_key not in cd

    th = GlobalTheoryState()
    td = th.to_dict()
    for u3_tkey in (
        "lineage_id",
        "generation_index",
        "parent_checkpoint_digest",
        "persistent_epistemic_debt",
        "archived_concept_snapshots",
        "concept_version_history",
    ):
        assert u3_tkey not in td

    eng = DialecticalRevisionEngine()
    rcfg = extract_engine_replay_config(eng)
    assert rcfg["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION
    assert rcfg["config_supported_for_exact_replay"] is True
    for u3_rkey in ("lineage_id", "generation_index", "policy_digest", "parameter_gauge_version"):
        assert u3_rkey not in rcfg


# ============================================================================
# 2. G1: Unified Concept Execution Context, Same-ID Upgrade, & Compound Patches
# ============================================================================


def test_g1_execution_context_and_external_ordinary_concept_calls_p0_01a() -> None:
    th = GlobalTheoryState()
    c01 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 2.0},
        parameter_constraints={"p0": (0.1, 10.0)},
        epistemic_status="semantically_verified",
    )
    th.register_concept_node(c01)
    ctx = th.execution_context(domain="dom_b")
    assert "c_01" in ctx["concept_registry"]

    rng = np.random.default_rng(301)
    # Step 1: initial batch spanning `k_b in [0.2, 2.2]` (so 1D `c_01(k_a)` fails!) with mild slope perturbation
    ka1 = rng.uniform(0.5, 4.0, size=14)
    kb1 = rng.uniform(0.2, 2.2, size=14)
    x_b1 = np.column_stack([ka1, kb1])
    y_b1 = (2.4 + 0.76 * kb1) * (ka1 / (2.0 + ka1))
    obs_b = _make_obs("ev_b1", "dom_b", ("k_a", "k_b"), x_b1, y_b1, step_index=1, tolerance=0.10)

    # Exact `u24live_08` `c0003.json` pattern: `Specialize` with `proposed_guard` calling `c_01(k_a)`
    def _proposer(
        theory_view: GlobalTheoryState, obs: WorldObservation, diag: Any, blanket: Any = None
    ) -> list[TheoryPatch]:
        return [
            TheoryPatch(
                base_theory_sha256=theory_view.theory_sha256(),
                operation="Specialize",
                domain=obs.domain,
                proposed_expression="(A + B * k_b) * c_01(k_a)",
                linear_parameters=("A", "B"),
                proposed_guard=({"field": "k_a", "op": ">=", "value": 0.0},),
                claim="Affine gain multiplying shared c_01(k_a).",
            )
        ]

    setattr(_proposer, "replay_callback_id", "test_g1_ordinary_concept_proposer")
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_proposer,
    )
    rep = eng.hegel_step(th, obs_b)
    assert rep.chosen_action == "Specialize"
    assert rep.final_rmse <= 0.02
    assert th.obligations["ev_b1"].bound_concept_versions.get("c_01") == 1

    # Step 2: high-`k_b` batch (`kb2 in [2.5, 4.5]`, `tolerance=0.06`) exceeds initial `0.76` slope extrapolate error,
    # triggering host `LocalRefit` (`_refit_external_target`) with `c_01` resolved via `theory.execution_context`!
    ka2 = rng.uniform(0.5, 4.0, size=20)
    kb2 = rng.uniform(2.5, 4.5, size=20)
    x_b2 = np.column_stack([ka2, kb2])
    y_b2 = (2.4 + 0.70 * kb2) * (ka2 / (2.0 + ka2))
    obs_b2 = _make_obs("ev_b2", "dom_b", ("k_a", "k_b"), x_b2, y_b2, step_index=2, tolerance=0.06)
    eng_plain = DialecticalRevisionEngine(
        arm="FixedGraph",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
    )
    rep2 = eng_plain.hegel_step(th, obs_b2)
    assert rep2.chosen_action == "LocalRefit"
    assert rep2.final_rmse <= 0.06
    assert th.obligations["ev_b2"].bound_concept_versions.get("c_01") == 1


def test_g1_same_id_concept_upgrade_normalization_bounds_and_authority_p0_01b() -> None:
    rng = np.random.default_rng(302)
    u_low = rng.uniform(0.08, 0.35, size=16)
    y_low = 3.0 * (u_low / (2.0 + 1.0 * u_low + 0.18 * (u_low**2)))
    obs_d1 = _make_obs("ev_d1", "dom_1", ("x",), u_low.reshape(-1, 1), y_low, step_index=1, tolerance=0.06)

    th = GlobalTheoryState()
    c01_v1 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        body_ir="__a0 / (p0 + __a0)",
        parameter_names=("p0",),
        parameter_values={"p0": 2.0},
        parameter_constraints={"p0": (0.1, 20.0)},
        epistemic_status="transfer_validated",
    )
    th.register_concept_node(c01_v1)
    th.upsert_node(
        _make_symbolic_node(
            "mech_dom1",
            "dom_1",
            SymbolicMechanism(
                expression="A * c_01(x)",
                linear_parameters=("A",),
                parameter_values={"A": 2.95},
            ),
        )
    )
    th.append_observation(obs_d1)
    th.explain_obligation(obs_d1, update_ledger=True)
    assert th.obligations["ev_d1"].ever_validated

    # High-regime Haldane inhibition data refutes `__a0 / (p0 + __a0)`
    u_hi = np.linspace(0.4, 5.0, 22)
    y_hi = 3.0 * (u_hi / (2.0 + 1.0 * u_hi + 0.18 * (u_hi**2)))
    obs_hi = _make_obs("ev_d1_hi", "dom_1", ("x",), u_hi.reshape(-1, 1), y_hi, step_index=2, tolerance=0.04)

    def _haldane_upgrade_proposer(
        theory_view: GlobalTheoryState, obs: WorldObservation, diag: Any, blanket: Any = None
    ) -> list[TheoryPatch]:
        return [
            TheoryPatch(
                base_theory_sha256=theory_view.theory_sha256(),
                operation="InventOperator",
                target_node_ids=("mech_dom1",),
                domain=obs.domain,
                proposed_expression="A * c_01(x)",
                linear_parameters=("A",),
                concept_spec={
                    "concept_id": "c_01",
                    "version": 1,
                    "input_roles": ["__a0"],
                    "output_role": "y",
                    "body_ir": "__a0 / (p0 + p1 * __a0 + p2 * (__a0 ** 2))",
                    "parameter_names": ["p0", "p1", "p2"],
                    "parameter_values": {},
                    "parameter_constraints": {
                        "p0": [0.05, 20.0],
                        "p1": [0.1, 5.0],
                        "p2": [0.0, 0.3],
                    },
                    "epistemic_status": "candidate",
                },
            )
        ]

    setattr(_haldane_upgrade_proposer, "replay_callback_id", "test_haldane_upgrade_proposer")

    # Negative control 1: `GrowingTree` arm lacks `Generalize` authority -> shared concept upgrade blocked!
    th_blocked = th.clone()
    eng_blocked = DialecticalRevisionEngine(
        arm="GrowingTree",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        external_proposer=_haldane_upgrade_proposer,
    )
    eng_blocked.hegel_step(th_blocked, obs_hi)
    assert th_blocked.active_concept_index()["c_01"].version == 1

    # Negative control 2: incompatible arity (`2` vs existing `1`) rejected cleanly!
    def _bad_arity_proposer(
        theory_view: GlobalTheoryState, obs: WorldObservation, diag: Any, blanket: Any = None
    ) -> list[TheoryPatch]:
        return [
            TheoryPatch(
                base_theory_sha256=theory_view.theory_sha256(),
                operation="InventOperator",
                target_node_ids=("mech_dom1",),
                domain=obs.domain,
                proposed_expression="A * c_01(x, x)",
                linear_parameters=("A",),
                concept_spec={
                    "concept_id": "c_01",
                    "input_roles": ["__a0", "__a1"],
                    "body_ir": "(__a0 + __a1) / (p0 + __a0)",
                    "parameter_names": ["p0"],
                    "parameter_values": {"p0": 2.0},
                },
            )
        ]

    setattr(_bad_arity_proposer, "replay_callback_id", "test_bad_arity_proposer")
    th_bad_arity = th.clone()
    eng_bad = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        external_proposer=_bad_arity_proposer,
    )
    eng_bad.hegel_step(th_bad_arity, obs_hi)
    assert len(th_bad_arity.active_concept_index()["c_01"].input_roles) == 1

    # Positive check: `FullHegel` normalizes `InventOperator -> Generalize`, clamps `p2` into `[0.0, 0.3]`, and upgrades `c_01@v2`!
    th_ok = th.clone()
    eng_ok = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
        external_proposer=_haldane_upgrade_proposer,
    )
    rep_ok = eng_ok.hegel_step(th_ok, obs_hi)
    assert rep_ok.final_rmse <= 0.04
    assert rep_ok.requested_operation == "InventOperator"
    assert rep_ok.effective_operation == "Generalize"
    assert rep_ok.chosen_action == "Generalize"
    c_up = th_ok.active_concept_index()["c_01"]
    assert c_up.version == 2
    assert 0.0 <= c_up.parameter_values["p2"] <= 0.300001
    assert th_ok.obligations["ev_d1"].bound_concept_versions.get("c_01") == 2
    assert th_ok.obligations["ev_d1_hi"].bound_concept_versions.get("c_01") == 2


def test_g1_historical_domain_revision_and_compound_group_atomicity() -> None:
    rng = np.random.default_rng(303)
    x2 = rng.uniform(0.5, 3.5, size=(18, 2))
    y2 = 2.5 * (x2[:, 0] / (1.5 + x2[:, 0] + 0.6 * x2[:, 1]))
    obs2 = _make_obs("ev_dom2", "dom_2", ("k_a", "k_b"), x2, y2, step_index=1, tolerance=0.05)

    x3 = rng.uniform(0.5, 3.5, size=(18, 2))
    y3 = 4.0 * (x3[:, 0] / (1.5 + x3[:, 0] + 0.6 * x3[:, 1]))
    obs3 = _make_obs("ev_dom3", "dom_3", ("k_a", "k_b"), x3, y3, step_index=2, tolerance=0.05)

    base_th = GlobalTheoryState()
    base_th.append_observation(obs2)
    base_th.explain_obligation(obs2, update_ledger=True)
    assert not base_th.obligations["ev_dom2"].ever_validated

    # Negative control: patch targeting `dom_2` referencing undeclared feature `z_secret` rejected cleanly
    def _leak_proposer(
        th_v: GlobalTheoryState, obs: WorldObservation, diag: Any, blanket: Any = None
    ) -> list[TheoryPatch]:
        return [
            TheoryPatch(
                base_theory_sha256=th_v.theory_sha256(),
                operation="Specialize",
                domain="dom_2",
                proposed_expression="A * z_secret + B * k_a",
                linear_parameters=("A", "B"),
                proposed_guard=({"field": "k_a", "op": ">=", "value": 0.0},),
            )
        ]

    setattr(_leak_proposer, "replay_callback_id", "test_leak_proposer")
    eng_leak = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_leak_proposer,
    )
    th_leak = base_th.clone()
    eng_leak.hegel_step(th_leak, obs3)
    assert th_leak.obligations["ev_dom2"].ever_validated is False

    # Case A (`compound_group_id=None`): independent Patch #0 resolves historical `dom_2` debt,
    # while `obs3` on `dom_3` remains honestly marked `"unresolved"`!
    def _independent_proposer(
        th_v: GlobalTheoryState, obs: WorldObservation, diag: Any, blanket: Any = None
    ) -> list[TheoryPatch]:
        sha = th_v.theory_sha256()
        return [
            TheoryPatch(
                base_theory_sha256=sha,
                operation="InventOperator",
                domain="dom_2",
                proposed_expression="A * c_mod(k_a, k_b)",
                linear_parameters=("A",),
                concept_spec={
                    "concept_id": "c_mod",
                    "input_roles": ["u0", "u1"],
                    "body_ir": "u0 / (p0 + u0 + p1 * u1)",
                    "parameter_names": ["p0", "p1"],
                    "parameter_values": {"p0": 1.5, "p1": 0.6},
                    "parameter_constraints": {"p0": [0.1, 10.0], "p1": [0.05, 5.0]},
                },
                compound_group_id=None,
            ),
            TheoryPatch(
                base_theory_sha256=sha,
                operation="Specialize",
                domain="dom_3",
                proposed_expression="A * c_mod(k_a, k_b)",
                linear_parameters=("A",),
                proposed_guard=({"field": "k_a", "op": ">=", "value": 0.0},),
                compound_group_id=None,
            ),
        ]

    setattr(_independent_proposer, "replay_callback_id", "test_indep_proposer")
    th_indep = base_th.clone()
    eng_indep = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_independent_proposer,
    )
    eng_indep.allowed_actions = frozenset({"NoChange", "InventOperator"})
    eng_indep.hegel_step(th_indep, obs3)
    assert th_indep.obligations["ev_dom2"].ever_validated is True
    assert th_indep.obligations["ev_dom3"].ever_validated is False
    assert th_indep.obligations["ev_dom3"].epistemic_status == "unresolved"

    # Case B (`compound_group_id="grp_mod"`): atomic multi-patch transaction validates BOTH `dom_2` and `dom_3`!
    def _compound_proposer(
        th_v: GlobalTheoryState, obs: WorldObservation, diag: Any, blanket: Any = None
    ) -> list[TheoryPatch]:
        sha = th_v.theory_sha256()
        return [
            TheoryPatch(
                base_theory_sha256=sha,
                operation="InventOperator",
                domain="dom_2",
                proposed_expression="A * c_mod(k_a, k_b)",
                linear_parameters=("A",),
                concept_spec={
                    "concept_id": "c_mod",
                    "input_roles": ["u0", "u1"],
                    "body_ir": "u0 / (p0 + u0 + p1 * u1)",
                    "parameter_names": ["p0", "p1"],
                    "parameter_values": {"p0": 1.5, "p1": 0.6},
                    "parameter_constraints": {"p0": [0.1, 10.0], "p1": [0.05, 5.0]},
                },
                compound_group_id="grp_mod",
            ),
            TheoryPatch(
                base_theory_sha256=sha,
                operation="Specialize",
                domain="dom_3",
                proposed_expression="A * c_mod(k_a, k_b)",
                linear_parameters=("A",),
                proposed_guard=({"field": "k_a", "op": ">=", "value": 0.0},),
                compound_group_id="grp_mod",
            ),
        ]

    setattr(_compound_proposer, "replay_callback_id", "test_compound_proposer")
    th_comp = base_th.clone()
    eng_comp = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_compound_proposer,
    )
    rep_comp = eng_comp.hegel_step(th_comp, obs3)
    assert rep_comp.final_rmse <= 0.05
    assert th_comp.obligations["ev_dom2"].ever_validated is True
    assert th_comp.obligations["ev_dom3"].ever_validated is True
    assert "c_mod" in th_comp.active_concept_index()


def test_g1_sealed_u24_cached_payload_recovery_smoke() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_root = repo_root / "docs" / "evidence" / "u2_4_live_32cli_gpt62_astra_high_20261130" / "checkpoints"
    c0007_path = ckpt_root / "u24live_16__C_Explicit_Cascade" / "c0007.json"
    c0003_path = ckpt_root / "u24live_08__B_Corrected_DynamicLibrary" / "c0003.json"
    assert c0007_path.exists() and c0003_path.exists()

    # 1. Verify `u24live_16` `c0007.json` Patch #3 (`c_01` upgrade with `parameter_values={}`, `p2: [0.0, 0.5]`)
    raw_c0007 = json.loads(c0007_path.read_text(encoding="utf-8"))
    raw_p3 = dict(raw_c0007["proposed_patches"][3])
    th16 = GlobalTheoryState()
    th16.register_concept_node(
        ConceptContract(
            concept_id="c_01",
            version=1,
            input_roles=("__a0",),
            body_ir="p0 * (1 - exp(-p1 * __a0))",
            parameter_names=("p0", "p1"),
            parameter_values={"p0": 3.2, "p1": 1.4},
            epistemic_status="semantically_verified",
        )
    )
    th16.upsert_node(
        _make_symbolic_node(
            "ext_dom_0_13",
            "dom_0",
            SymbolicMechanism(expression="c_01(c_0)"),
        )
    )
    c0_low = np.linspace(0.1, 0.9, 14)
    y0_low = 3.4 * (1.0 - np.exp(-1.3 * c0_low)) * np.exp(-0.05 * c0_low)
    obs16_low = _make_obs("ev_16_low", "dom_0", ("c_0",), c0_low.reshape(-1, 1), y0_low, step_index=1, tolerance=0.08)
    th16.append_observation(obs16_low)
    th16.explain_obligation(obs16_low, update_ledger=True)
    assert th16.obligations["ev_16_low"].ever_validated

    c0_vals = np.linspace(0.2, 5.8, 22)
    y0_vals = 3.4 * (1.0 - np.exp(-1.3 * c0_vals)) * np.exp(-0.05 * c0_vals)
    obs16 = _make_obs("ev_16", "dom_0", ("c_0",), c0_vals.reshape(-1, 1), y0_vals, step_index=2, tolerance=0.05)

    raw_p3["base_theory_sha256"] = th16.theory_sha256()
    patch16 = TheoryPatch.from_dict(raw_p3)
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )
    pred16 = th16.predict_observation_detailed(obs16)
    diag16 = ContradictionEngine.diagnose(th16, obs16, prediction=pred16)
    props16 = eng._apply_external_patch(th16, obs16, diag16, patch16, diag16.residual_rmse)
    assert props16
    prop16 = props16[0]
    assert prop16.requested_operation == "InventOperator"
    assert prop16.effective_operation == "Generalize"
    c16_v2 = prop16.candidate_theory.active_concept_index()["c_01"]
    assert c16_v2.version == 2
    assert 0.0 <= c16_v2.parameter_values["p2"] <= 0.500001

    # 2. Verify `u24live_08` `c0003.json` Patch #1 (`(A + B * k_b) * c_01(k_a)`) compiles without `Disallowed concept call`
    raw_c0003 = json.loads(c0003_path.read_text(encoding="utf-8"))
    raw_p1 = dict(raw_c0003["proposed_patches"][1])
    th08 = GlobalTheoryState()
    th08.register_concept_node(
        ConceptContract(
            concept_id="c_01",
            version=1,
            input_roles=("u0",),
            body_ir="u0 / (1.2 + u0)",
            epistemic_status="semantically_verified",
        )
    )
    ka = np.linspace(0.3, 3.0, 16)
    kb = np.linspace(0.5, 2.0, 16)
    y08 = (2.0 + 3.0 * kb) * (ka / (1.2 + ka))
    obs08 = _make_obs("ev_08", "dom_2", ("k_a", "k_b"), np.column_stack([ka, kb]), y08, tolerance=0.05)
    raw_p1["base_theory_sha256"] = th08.theory_sha256()
    pred08 = th08.predict_observation_detailed(obs08)
    diag08 = ContradictionEngine.diagnose(th08, obs08, prediction=pred08)
    props08 = eng._apply_external_patch(th08, obs08, diag08, TheoryPatch.from_dict(raw_p1), diag08.residual_rmse)
    assert props08


# ============================================================================
# 3. G2: Mixed-Caller Dependency Closure & Diamond DAG Joint Revision
# ============================================================================


def test_g2_mixed_caller_blanket_closure_diamond_dag_and_joint_cascade() -> None:
    th = GlobalTheoryState()
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )

    c1_v1 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 1.5},
        parameter_constraints={"p0": (0.1, 15.0)},
        epistemic_status="transfer_validated",
    )
    c2_v1 = ConceptContract(
        concept_id="c_02",
        version=1,
        input_roles=("u0",),
        body_ir="c_01(u0) / (p0 + c_01(u0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.0},
        parameter_constraints={"p0": (0.1, 10.0)},
        dependency_concept_versions={"c_01": 1},
        epistemic_status="semantically_verified",
    )
    c3_v1 = ConceptContract(
        concept_id="c_03",
        version=1,
        input_roles=("u0",),
        body_ir="c_01(u0) + p0 * c_02(u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 0.5},
        parameter_constraints={"p0": (0.05, 5.0)},
        dependency_concept_versions={"c_01": 1, "c_02": 1},
        epistemic_status="semantically_verified",
    )
    n_c1 = th.register_concept_node(c1_v1).node_id
    n_c2 = th.register_concept_node(c2_v1).node_id
    n_c3 = th.register_concept_node(c3_v1).node_id

    def _true_c1(u: np.ndarray) -> np.ndarray:
        return u / (1.5 + u + 0.25 * (u**2))

    u_low = np.linspace(0.08, 0.35, 14)
    z_low = np.linspace(0.2, 1.0, 14)
    u2_low = np.linspace(0.10, 0.30, 14)

    # 1. Wormhole-bound caller (`dom_wh`)
    eng._bind_domain_node_to_concept(
        th,
        contract=c1_v1,
        target_id="node_wh",
        domain="dom_wh",
        in_map={"role_map": {"__r0": "x0"}, "scales": {}, "shifts": {}},
        out_map={"scale": 2.0, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.0,
        tolerance=0.06,
        step_index=1,
        donor_rows=14,
        source_evidence_ids=["ev_wh"],
        x_ref=u_low.reshape(-1, 1),
        feature_names=("x0",),
    )

    # 2. Plain SymbolicMechanism AST caller (`dom_sym`) — NO wormhole!
    th.upsert_node(
        _make_symbolic_node(
            "node_sym",
            "dom_sym",
            SymbolicMechanism(
                expression="(A + B * z) * c_01(x0)",
                linear_parameters=("A", "B"),
                parameter_values={"A": 1.8, "B": 0.6},
            ),
        )
    )

    # 3. Repeated-call AST caller (`dom_rep`): `A * c_01(x0) + B * c_01(x1)`
    th.upsert_node(
        _make_symbolic_node(
            "node_rep",
            "dom_rep",
            SymbolicMechanism(
                expression="A * c_01(x0) + B * c_01(x1)",
                linear_parameters=("A", "B"),
                parameter_values={"A": 1.5, "B": 1.1},
            ),
        )
    )

    # 4. Diamond higher-order DAG caller (`dom_dag`): calls `c_03(x0)` where `c_03 -> (c_01, c_02)` and `c_02 -> c_01`
    th.upsert_node(
        _make_symbolic_node(
            "node_dag",
            "dom_dag",
            SymbolicMechanism(
                expression="A * c_03(x0)",
                linear_parameters=("A",),
                parameter_values={"A": 2.0},
            ),
        )
    )

    obs_wh = _make_obs("ev_wh", "dom_wh", ("x0",), u_low.reshape(-1, 1), 2.0 * _true_c1(u_low), step_index=1, tolerance=0.06)
    obs_sym = _make_obs(
        "ev_sym",
        "dom_sym",
        ("x0", "z"),
        np.column_stack([u_low, z_low]),
        (1.8 + 0.6 * z_low) * _true_c1(u_low),
        step_index=2,
        tolerance=0.06,
    )
    obs_rep = _make_obs(
        "ev_rep",
        "dom_rep",
        ("x0", "x1"),
        np.column_stack([u_low, u2_low]),
        1.5 * _true_c1(u_low) + 1.1 * _true_c1(u2_low),
        step_index=3,
        tolerance=0.06,
    )
    c1_l = _true_c1(u_low)
    c2_l = c1_l / (1.0 + c1_l)
    c3_l = c1_l + 0.5 * c2_l
    obs_dag = _make_obs("ev_dag", "dom_dag", ("x0",), u_low.reshape(-1, 1), 2.0 * c3_l, step_index=4, tolerance=0.06)

    for ob in (obs_wh, obs_sym, obs_rep, obs_dag):
        th.append_observation(ob)
        res = th.explain_obligation(ob, update_ledger=True)
        assert res.is_currently_validated

    # High-regime refutation arrives on `dom_wh`
    u_hi = np.linspace(0.5, 4.5, 20)
    obs_wh_hi = _make_obs("ev_wh_hi", "dom_wh", ("x0",), u_hi.reshape(-1, 1), 2.0 * _true_c1(u_hi), step_index=5, tolerance=0.05)

    pred_hi = th.predict_observation_detailed(obs_wh_hi)
    diag_hi = ContradictionEngine.diagnose(th, obs_wh_hi, prediction=pred_hi)
    blanket = DynamicRevisionBlanket.discover_blanket(
        th,
        obs_wh_hi,
        explanation_path=pred_hi.explanation_path,
        diagnosis=diag_hi,
    )
    for expected_nid in ("node_wh", "node_sym", "node_rep", "node_dag", n_c1, n_c2, n_c3):
        assert expected_nid in blanket.b_verify_nodes
    for expected_eid in ("ev_wh", "ev_sym", "ev_rep", "ev_dag"):
        assert expected_eid in blanket.obligations_to_reverify

    cascade_props = eng._propose_concept_refutation_cascade(
        th,
        obs_wh_hi,
        pred_hi.explanation_path,
        diag_hi.residual_rmse,
        mode="structural",
    )
    assert cascade_props, "Expected joint concept refutation cascade proposal across mixed + diamond callers"

    evaluated = [eng.evaluate_candidate(th, obs_wh_hi, cp, diagnosis=diag_hi) for cp in cascade_props]
    passing = [cp for cp in evaluated if cp.gate_passed]
    assert passing, f"Expected passing joint cascade; reasons={[cp.gate_reason for cp in evaluated]}"
    best_cp = min(passing, key=lambda p: p.objective_score)
    cand_th = best_cp.candidate_theory

    cand_blanket = DynamicRevisionBlanket.compute_candidate_blanket(th, cand_th)
    eq = verify_blanket_equivalence_with_full_reverify(th, cand_th, cand_blanket)
    assert eq["equivalent"] is True

    act_idx = cand_th.active_concept_index()
    assert act_idx["c_01"].version == 2
    assert act_idx["c_02"].version == 2
    assert act_idx["c_02"].dependency_concept_versions["c_01"] == 2
    assert act_idx["c_03"].version == 2
    assert act_idx["c_03"].dependency_concept_versions == {"c_01": 2, "c_02": 2}
    for eid in ("ev_wh", "ev_sym", "ev_rep", "ev_wh_hi"):
        assert best_cp.verification_results[eid].bound_concept_versions.get("c_01") == 2
    assert best_cp.verification_results["ev_dag"].bound_concept_versions.get("c_03") == 2


# ============================================================================
# 4. G3: Runtime Parameter Scope Isolation, MDL, & Reference Gauge (`u3_ref_gauge_v1`)
# ============================================================================


def test_g3_runtime_parameter_scope_isolation_mdl_and_reference_gauge() -> None:
    th = GlobalTheoryState()
    c_shared = ConceptContract(
        concept_id="c_hill",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 2.0},
        parameter_scopes={"p0": "domain"},
        epistemic_status="transfer_validated",
    )
    th.register_concept_node(c_shared)

    mech_hill = SymbolicMechanism(
        expression="A * c_hill(x)",
        linear_parameters=("A",),
        parameter_values={"A": 3.0},
    )
    n1 = _make_symbolic_node(
        "law_dom1",
        "dom_1",
        mech_hill,
        metadata_extra={"concept_param_bindings": {"c_hill": {"p0": 1.0}}},
    )
    n2 = _make_symbolic_node(
        "law_dom2",
        "dom_2",
        mech_hill,
        metadata_extra={"concept_param_bindings": {"c_hill": {"p0": 5.0}}},
    )
    n_plain = _make_symbolic_node("law_plain", "dom_plain", mech_hill)
    assert n1.mdl_bits() > n_plain.mdl_bits()

    mdl_before = th.canonical_graph_mdl_bits()
    th.upsert_node(n1)
    th.upsert_node(n2)
    assert th.canonical_graph_mdl_bits() > mdl_before

    x_probe = np.array([[2.0], [4.0]], dtype=float)
    y1, _, _ = th.predict_rows("dom_1", ("x",), x_probe)
    y2, _, _ = th.predict_rows("dom_2", ("x",), x_probe)
    np.testing.assert_allclose(y1, 3.0 * (x_probe[:, 0] / (1.0 + x_probe[:, 0])), atol=1e-9)
    np.testing.assert_allclose(y2, 3.0 * (x_probe[:, 0] / (5.0 + x_probe[:, 0])), atol=1e-9)
    assert th.active_concept_index()["c_hill"].parameter_values["p0"] == 2.0

    val_override = evaluate_basis_term(
        "c_hill(x)",
        {"x": np.array([3.0])},
        concept_registry=th.active_concept_index(),
        concept_param_bindings={"c_hill": {"p0": 3.0}},
    )
    np.testing.assert_allclose(val_override, np.array([0.5]), atol=1e-12)

    th_rt = GlobalTheoryState.from_dict(th.to_dict())
    assert th_rt.theory_sha256() == th.theory_sha256()
    y1_rt, _, _ = th_rt.predict_rows("dom_1", ("x",), x_probe)
    np.testing.assert_allclose(y1_rt, y1, atol=1e-12)

    # Reference gauge `u3_ref_gauge_v1`: pins canonical reference domain `sy = 1.0` when concept body has free scale `p0`
    ref_dom = select_canonical_reference_domain(
        [(1, "dom_beta"), (1, "dom_alpha"), (0, "dom_gamma")]
    )
    assert ref_dom == "dom_gamma"
    gauge = build_reference_gauge(ref_dom)
    assert gauge["gauge_version"] == PARAMETER_GAUGE_VERSION
    assert gauge["reference_domain"] == "dom_gamma"

    th_g = GlobalTheoryState()
    eng_g = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=True,
    )
    c_scale = ConceptContract(
        concept_id="c_sc",
        version=1,
        input_roles=("u0",),
        body_ir="(p0 * u0) / (p1 + u0)",
        parameter_names=("p0", "p1"),
        parameter_values={"p0": 2.0, "p1": 1.8},
        parameter_constraints={"p0": (0.1, 20.0), "p1": (0.1, 20.0)},
        epistemic_status="transfer_validated",
    )
    th_g.register_concept_node(c_scale)
    xu = np.linspace(0.3, 4.0, 16)
    for dom_k, scale_y, step_k in (("dom_a", 3.0, 1), ("dom_b", 6.0, 2)):
        eng_g._bind_domain_node_to_concept(
            th_g,
            contract=c_scale,
            target_id=f"nd_{dom_k}",
            domain=dom_k,
            wormhole_id=f"wh_{dom_k}",
            in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
            out_map={"scale": scale_y / 2.0, "shift": 0.0},
            morphism_kind="affine_scale",
            hop_rmse=0.0,
            tolerance=0.05,
            step_index=step_k,
            donor_rows=16,
            source_evidence_ids=[f"ev_{dom_k}"],
            x_ref=xu.reshape(-1, 1),
            feature_names=("x",),
        )
        yu = scale_y * (xu / (1.8 + xu))
        ob_k = _make_obs(f"ev_{dom_k}", dom_k, ("x",), xu.reshape(-1, 1), yu, step_index=step_k, tolerance=0.05)
        th_g.append_observation(ob_k)
        th_g.explain_obligation(ob_k, update_ledger=True)

    # New observation on `dom_b` shifts half-saturation `p1` to `1.2` (`scale_y` still `3.0` on `dom_a` and `6.0` on `dom_b`)
    # First update `ev_dom_a` & `ev_dom_b` to a shifted parameter regime or run `AncestorReweight`
    th_g2 = GlobalTheoryState()
    th_g2.register_concept_node(c_scale)
    for dom_k, scale_y, step_k in (("dom_a", 3.0, 1), ("dom_b", 6.0, 2)):
        eng_g._bind_domain_node_to_concept(
            th_g2,
            contract=c_scale,
            target_id=f"nd_{dom_k}",
            domain=dom_k,
            wormhole_id=f"wh_{dom_k}",
            in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
            out_map={"scale": scale_y / 2.0, "shift": 0.0},
            morphism_kind="affine_scale",
            hop_rmse=0.0,
            tolerance=0.05,
            step_index=step_k,
            donor_rows=16,
            source_evidence_ids=[f"ev_{dom_k}"],
            x_ref=xu.reshape(-1, 1),
            feature_names=("x",),
        )
        yu_shift = scale_y * (xu / (1.8 + xu))
        ob_k = _make_obs(f"ev_{dom_k}", dom_k, ("x",), xu.reshape(-1, 1), yu_shift, step_index=step_k, tolerance=0.05)
        th_g2.append_observation(ob_k)
        th_g2.explain_obligation(ob_k, update_ledger=True)

    obs_b_new = _make_obs("ev_dom_b_2", "dom_b", ("x",), xu.reshape(-1, 1), 6.0 * (xu / (1.8 + xu)), step_index=3, tolerance=0.05)
    joint_prop = eng_g._joint_revise_shared_concept(
        th_g2,
        obs_b_new,
        target_cid="c_sc",
        body_try="(p0 * u0) / (p1 + u0)",
        p_names_try=("p0", "p1"),
        p_bounds_try={"p0": (0.1, 20.0), "p1": (0.1, 20.0)},
        p_seed_try={"p0": 2.0, "p1": 1.8},
        requested_operation="AncestorReweight",
        effective_operation="AncestorReweight",
        initial_rmse=0.2,
    )
    assert joint_prop is not None
    c_sc_v2 = joint_prop.candidate_theory.active_concept_index()["c_sc"]
    assert c_sc_v2.reference_gauge["gauge_version"] == PARAMETER_GAUGE_VERSION
    assert c_sc_v2.reference_gauge["reference_domain"] == "dom_a"
    assert abs(joint_prop.candidate_theory.wormholes["wh_dom_a"].output_mapping["scale"] - 1.0) < 1e-9
    assert abs(c_sc_v2.parameter_values["p0"] - 3.0) < 0.05
    assert abs(joint_prop.candidate_theory.wormholes["wh_dom_b"].output_mapping["scale"] - 2.0) < 0.05


# ============================================================================
# 5. G4: Evidence Retention, Fixed-Denominator Anti-Gaming, GC, & Checkpoint
# ============================================================================


def test_g4_retain_with_new_evidence_fixed_denominator_progress_gc_and_checkpoint() -> None:
    th = GlobalTheoryState()
    th.lineage_id = "lin_u3"
    th.generation_index = 1
    x1 = np.linspace(0.5, 3.0, 12).reshape(-1, 1)
    y1 = 2.0 * x1[:, 0]
    obs1 = _make_obs("ev_1", "dom_1", ("x0",), x1, y1, step_index=1, tolerance=0.05)

    th.upsert_node(
        TheoryNode(
            node_id="lin_dom1",
            domain="dom_1",
            layer_role="mid_mechanism",
            claim="Linear dom_1 law",
            epistemic_status="active",
            basis_terms=["x0"],
            weights=[2.0],
        )
    )
    th.append_observation(obs1)
    th.explain_obligation(obs1, update_ledger=True)
    assert th.obligations["ev_1"].ever_validated

    obs2 = _make_obs("ev_2_contradict", "dom_1", ("x0",), x1, 5.0 * (x1[:, 0] ** 2), step_index=2, tolerance=0.05)
    retained = th.retain_with_new_evidence(
        [obs2],
        failed_receipts=[{"reason": "gate_rejected_test", "action": "LocalRefit"}],
        cost_records=[{"candidate_evals": 3}],
    )
    assert "ev_2_contradict" in retained.obligations
    assert retained.obligations["ev_2_contradict"].epistemic_status in {"refuted", "unresolved"}
    assert any(
        d.get("kind") == "explanation_debt" and "ev_2_contradict" in (d.get("evidence_refs") or [])
        for d in retained.persistent_epistemic_debt
    )
    assert retained.nodes["lin_dom1"].weights == [2.0]

    # Anti-gaming guard-shrinking test: shrinking `scope_guard` to `x0 > 100.0` causes abstention, NOT progress!
    shrunk = retained.clone()
    shrunk_node = replace(
        shrunk.nodes["lin_dom1"],
        scope_guard=[{"field": "x0", "op": ">", "value": 100.0}],
        version=shrunk.nodes["lin_dom1"].version + 1,
    )
    shrunk.upsert_node(shrunk_node)

    prog_before = retained.fixed_denominator_epistemic_progress(["ev_1", "ev_2_contradict"])
    prog_shrunk = shrunk.fixed_denominator_epistemic_progress(["ev_1", "ev_2_contradict"])
    assert prog_before["R_explain"] == pytest.approx(0.5)
    assert prog_before["R_abstain"] == pytest.approx(0.0)
    assert prog_shrunk["R_explain"] == pytest.approx(0.0)
    assert prog_shrunk["R_abstain"] == pytest.approx(1.0)

    retro_bad = compute_delta_r_retro(retained, shrunk, ["ev_1", "ev_2_contradict"])
    assert retro_bad["delta_r_retro"] < 0.0
    assert retro_bad["Delta_R_abstain"] > 0.0

    # Logical GC (`active -> deprecated -> archived`) + historical snapshot resolution
    c_dead = ConceptContract(
        concept_id="c_dead",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (1.0 + u0)",
        epistemic_status="semantically_verified",
    )
    c_live = ConceptContract(
        concept_id="c_live",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (2.0 + u0)",
        epistemic_status="semantically_verified",
    )
    retained.register_concept_node(c_dead)
    retained.register_concept_node(c_live)
    retained.upsert_node(
        _make_symbolic_node(
            "caller_live",
            "dom_live",
            SymbolicMechanism(expression="c_live(x0)"),
        )
    )
    gc1 = retained.garbage_collect_concepts()
    assert "c_dead" in gc1["newly_deprecated"]
    assert "c_live" in gc1["reachable_concepts"]
    assert "c_dead" not in retained.active_concept_index()

    gc2 = retained.garbage_collect_concepts()
    assert "c_dead" in gc2["newly_archived"]
    snap_dead = retained.resolve_concept_snapshot("c_dead", 1, allow_archived=True)
    assert snap_dead is not None and snap_dead.body_ir == "u0 / (1.0 + u0)"
    hist_ctx = retained.execution_context(pinned_concept_versions={"c_dead": 1})
    assert "c_dead" in hist_ctx["concept_registry"]

    # Atomic `(H_g, pi_g)` checkpoint save & restore + tamper fail-closed check
    pol_u3 = update_policy_from_generation_trajectories(
        None,
        [
            {
                "trajectory_id": "t_init",
                "split": "public",
                "steps": [
                    {
                        "executed_family": "InventOperator",
                        "domain": "dom_1",
                        "gate_passed": True,
                        "immediate_reward": 0.9,
                        "delayed_reuse_domains": ["dom_2"],
                        "minted_concept_ids": ["c_live"],
                        "verifier_calls": 2,
                    }
                ],
            }
        ],
    )
    ckpt = retained.export_generation_checkpoint(
        pol_u3,
        evidence_ledger_cursor=2,
        cost_ledger_cursor=5,
        decision_config_digest="cfg_dig_u3",
    )
    th_restored, pol_restored = GlobalTheoryState.restore_generation_checkpoint(ckpt)
    assert th_restored.theory_sha256() == retained.theory_sha256()
    assert pol_restored is not None
    assert pol_restored.policy_digest() == pol_u3.policy_digest()

    tampered = json.loads(json.dumps(ckpt))
    tampered["theory_digest"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch|theory_digest mismatch"):
        GlobalTheoryState.restore_generation_checkpoint(tampered)


# ============================================================================
# 6. G5-A & G5-B: Prior Promotion, Higher-Order Composition, & Policy Coevolution
# ============================================================================


def test_g5a_concept_causal_withdrawal_prior_promotion_and_higher_order_composition() -> None:
    th_g0 = GlobalTheoryState()
    th_g0.lineage_id = "lin_g5"
    th_g0.generation_index = 0
    c1 = ConceptContract(
        concept_id="c_base",
        version=1,
        input_roles=("__a0",),
        body_ir="__a0 / (p0 + __a0)",
        parameter_names=("p0",),
        parameter_values={"p0": 1.5},
        parameter_constraints={"p0": (0.1, 10.0)},
        epistemic_status="transfer_validated",
        source_evidence_ids=("ev_g0_a", "ev_g0_b"),
    )
    th_g0.register_concept_node(c1)
    th_g0.upsert_node(
        _make_symbolic_node(
            "dom_a_law",
            "dom_a",
            SymbolicMechanism(expression="2.0 * c_base(x0)"),
        )
    )

    # 1. `export_generation_prior`: promotes `c_base` to `scope_tier="global"` with 0 domain laws carried over
    prior_g1 = th_g0.export_generation_prior(promote_concepts=True, promote_wormholes=False)
    assert prior_g1.generation_index == 1
    assert prior_g1.active_nodes("dom_a") == []
    assert prior_g1.active_concept_index()["c_base"].scope_tier == "global"

    # 2. Higher-order `C_2(C_1)` composition (`ConceptCompose`) enabled by promoted `c_base`!
    x0 = np.linspace(0.3, 4.0, 20)
    x1 = np.linspace(0.2, 2.5, 20)
    x_comp = np.column_stack([x0, x1])
    y_comp = 2.5 * ((x0 / (1.5 + x0)) * (1.0 + 0.8 * x1))
    obs_g1 = _make_obs("ev_g1_comp", "dom_next", ("x0", "x1"), x_comp, y_comp, step_index=1, tolerance=0.05)

    eng_g1 = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
    )
    pred_g1 = prior_g1.predict_observation_detailed(obs_g1)
    diag_g1 = ContradictionEngine.diagnose(prior_g1, obs_g1, prediction=pred_g1)
    comp_props = generate_proposals_for_family(eng_g1, "ConceptCompose", prior_g1, obs_g1, diag_g1, diag_g1.residual_rmse)
    assert comp_props, "Expected higher-order C_2(c_base) proposals when promoted c_base is in prior!"
    assert any(
        any("c_base" in c_obj.dependency_concept_versions for c_obj in cp.candidate_theory.active_concept_index().values())
        for cp in comp_props
    )

    # 3. Causal concept withdrawal (`clone_without_concepts`):
    # `allow_rediscovery=False` mechanically freezes archived `c_base` against re-minting;
    # `allow_rediscovery=True` removes `c_base` cleanly while permitting fair-budget re-discovery!
    withdrawn_frozen = prior_g1.clone_without_concepts({"c_base"}, allow_rediscovery=False)
    assert "c_base" not in withdrawn_frozen.active_concept_index()
    assert generate_proposals_for_family(eng_g1, "ConceptCompose", withdrawn_frozen, obs_g1, diag_g1, diag_g1.residual_rmse) == []

    def _make_remint_patch(th_v: GlobalTheoryState) -> TheoryPatch:
        return TheoryPatch(
            base_theory_sha256=th_v.theory_sha256(),
            operation="InventOperator",
            domain="dom_next",
            proposed_expression="A * c_base(x0)",
            linear_parameters=("A",),
            concept_spec={
                "concept_id": "c_base",
                "input_roles": ["__a0"],
                "body_ir": "__a0 / (p0 + __a0)",
                "parameter_names": ["p0"],
                "parameter_values": {"p0": 1.5},
            },
        )

    eng_no_casc = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        concept_refutation_cascade_enabled=False,
    )
    obs_1d = _make_obs("ev_1d", "dom_next", ("x0",), x0.reshape(-1, 1), 2.0 * (x0 / (1.5 + x0)), tolerance=0.05)
    diag_1d_f = ContradictionEngine.diagnose(
        withdrawn_frozen, obs_1d, prediction=withdrawn_frozen.predict_observation_detailed(obs_1d)
    )
    with pytest.raises(ValueError, match="frozen|archived|authority"):
        eng_no_casc._apply_external_patch(
            withdrawn_frozen, obs_1d, diag_1d_f, _make_remint_patch(withdrawn_frozen), diag_1d_f.residual_rmse
        )
    # Even under a brand-new `concept_id` ("c_redisc_new"), `allow_rediscovery=False` blocks re-minting `c_base`'s frozen body!
    renamed_patch = TheoryPatch(
        base_theory_sha256=withdrawn_frozen.theory_sha256(),
        operation="InventOperator",
        domain="dom_next",
        proposed_expression="A * c_redisc_new(x0)",
        linear_parameters=("A",),
        concept_spec={
            "concept_id": "c_redisc_new",
            "input_roles": ["__a0"],
            "body_ir": "__a0 / (p0 + __a0)",
            "parameter_names": ["p0"],
            "parameter_values": {"p0": 1.5},
        },
    )
    with pytest.raises(ValueError, match="frozen"):
        eng_g1._apply_external_patch(
            withdrawn_frozen, obs_1d, diag_1d_f, renamed_patch, diag_1d_f.residual_rmse
        )
    withdrawn_fair = prior_g1.clone_without_concepts({"c_base"}, allow_rediscovery=True)
    diag_1d_fair = ContradictionEngine.diagnose(
        withdrawn_fair, obs_1d, prediction=withdrawn_fair.predict_observation_detailed(obs_1d)
    )
    assert eng_no_casc._apply_external_patch(
        withdrawn_fair, obs_1d, diag_1d_fair, _make_remint_patch(withdrawn_fair), diag_1d_fair.residual_rmse
    )

    # 4. Exploration target selection (`select_generation_exploration_targets`)
    prior_g1.persistent_epistemic_debt = [
        {"debt_id": "d_exp", "kind": "explanation_debt", "domain": "dom_target_b", "status": "open"},
        {"debt_id": "d_abs", "kind": "abstraction_debt", "status": "open"},
    ]
    ranked_tasks = select_generation_exploration_targets(
        prior_g1,
        [
            {"task_id": "t_low", "domain": "dom_target_a", "feature_names": ["x0"]},
            {"task_id": "t_debt", "domain": "dom_target_b", "feature_names": ["x0", "x1"]},
        ],
        max_targets=1,
    )
    assert len(ranked_tasks) == 1
    assert ranked_tasks[0]["task_id"] == "t_debt"


def test_g5b_inter_generational_policy_update_delayed_reuse_and_holdout_guard() -> None:
    g0_pol = update_policy_from_generation_trajectories(None, [])
    for fam in U3_COEVOLUTION_OPERATOR_FAMILIES:
        g0_pol.pass_weights[fam][-1] = -1.5
        g0_pol.advantage_weights[fam][-1] = 0.20
    g0_pol.pass_weights["LocalRefit"][-1] = 2.5
    g0_pol.advantage_weights["LocalRefit"][-1] = 0.70
    g0_pol.query_trigger_threshold = 1.20
    g0_pol.weights_sha256 = g0_pol.compute_weights_sha256()

    untried_collapse_prior = list(g0_pol.pass_weights["Collapse"])

    public_trajectories = [
        {
            "trajectory_id": "gen0_pub_1",
            "split": "public",
            "generation_index": 0,
            "steps": [
                {
                    "executed_family": "LocalRefit",
                    "domain": "dom_1",
                    "gate_passed": False,
                    "immediate_reward": 0.05,
                    "verifier_calls": 3,
                    "epistemic_debt": [{"kind": "abstraction_debt", "status": "open"}],
                },
                {
                    "executed_family": "InventOperator",
                    "domain": "dom_1",
                    "gate_passed": True,
                    "immediate_reward": 1.15,
                    "minted_concept_ids": ["c_sat"],
                    "verifier_calls": 2,
                    "epistemic_debt": [{"kind": "abstraction_debt", "status": "open"}],
                },
                {
                    "executed_family": "Unify",
                    "domain": "dom_2",
                    "gate_passed": True,
                    "used_concept_ids": ["c_sat"],
                    "immediate_reward": 1.05,
                    "verifier_calls": 1,
                },
                {
                    "executed_family": "Unify",
                    "domain": "dom_3",
                    "gate_passed": True,
                    "used_concept_ids": ["c_sat"],
                    "immediate_reward": 1.10,
                    "verifier_calls": 1,
                },
                {
                    "executed_family": "AcquireObservation",
                    "domain": "dom_4",
                    "queries_used": 1,
                    "pre_disagreement": 0.42,
                    "post_disagreement": 0.05,
                    "query_helpful": True,
                },
            ],
        }
    ]

    g1_pol = g0_pol.update_from_generation_trajectories(
        public_trajectories,
        delayed_reuse_weight=0.8,
        l2_reg=0.6,
        training_seed_tag="u3_g0_to_g1",
    )
    assert g1_pol.u3_coevolution_enabled is True
    assert g1_pol.schema_version == U3_POLICY_SCHEMA_V4
    assert g1_pol.feature_names == U3_POLICY_FEATURE_NAMES
    assert g1_pol.policy_digest() != g0_pol.policy_digest()
    assert g1_pol.pass_weights["Collapse"] == untried_collapse_prior
    assert g1_pol.delayed_reuse_credit_by_family.get("InventOperator", 0.0) > 0.25

    q_ctx = {"pre_disagreement": 0.90, "remaining_budget": 1, "default_threshold": 1.20}
    assert g0_pol.should_trigger_active_query(q_ctx) is False
    assert g1_pol.should_trigger_active_query(q_ctx) is True

    xs = np.linspace(0.2, 5.0, 20).reshape(-1, 1)
    ys = 3.0 * (xs[:, 0] / (1.4 + xs[:, 0]))
    obs_nl = _make_obs("ev_nl", "dom_new", ("x0",), xs, ys, step_index=1, tolerance=0.04)

    th_frozen = GlobalTheoryState()
    th_frozen.lineage_id = "l_f"
    th_frozen.generation_index = 1
    th_frozen.persistent_epistemic_debt = [{"debt_id": "d1", "kind": "abstraction_debt", "status": "open"}]
    eng_f = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(
            arm="FullHegel",
            epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
            concept_evolution_enabled=True,
        ),
        mode="learned",
        learned_policy=g0_pol,
        guided_family_budget=1,
    )
    eng_f.hegel_step(th_frozen, obs_nl)

    th_coev = GlobalTheoryState()
    th_coev.lineage_id = "l_c"
    th_coev.generation_index = 1
    th_coev.persistent_epistemic_debt = [{"debt_id": "d1", "kind": "abstraction_debt", "status": "open"}]
    eng_c = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(
            arm="FullHegel",
            epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
            concept_evolution_enabled=True,
        ),
        mode="learned",
        learned_policy=g1_pol,
        guided_family_budget=1,
    )
    eng_c.hegel_step(th_coev, obs_nl)

    assert eng_f.telemetry_log[-1]["ranked_top3"][0] == "LocalRefit"
    assert eng_c.telemetry_log[-1]["ranked_top3"][0] in {"InventOperator", "Unify"}
    assert eng_c.telemetry_log[-1]["visited_families"][0] != eng_f.telemetry_log[-1]["visited_families"][0]

    with pytest.raises(ValueError, match="Holdout split"):
        update_policy_from_generation_trajectories(
            g0_pol,
            [{"trajectory_id": "bad_1", "split": "sealed_holdout", "steps": []}],
        )
    with pytest.raises(ValueError, match="Forbidden holdout/oracle key"):
        update_policy_from_generation_trajectories(
            g0_pol,
            [{"trajectory_id": "bad_2", "steps": [{"executed_family": "LocalRefit", "oracle_expression": "2*x"}]}],
        )


# ============================================================================
# 7. U3-P1-06 Replay Method-Override Whitelist Closure & P2-01/P2-02 Helpers
# ============================================================================


def test_u3_p1_06_replay_override_whitelist_closure_and_p2_helpers() -> None:
    base_eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
    )
    pol = update_policy_from_generation_trajectories(None, [])
    guided = PolicyGuidedRevisionEngine(base_eng, mode="learned", learned_policy=pol)
    cfg_guided = extract_engine_replay_config(guided)
    assert cfg_guided["config_supported_for_exact_replay"] is True

    rec_eng = DialecticalRevisionEngine(arm="FullHegel")
    TrajectoryRecorder().wrap_engine(rec_eng)
    assert extract_engine_replay_config(rec_eng)["config_supported_for_exact_replay"] is True

    for method_name in (
        "_propose_invent_operator",
        "_propose_concept_lift",
        "_propose_concept_instantiate",
        "_propose_retrospective_relifting",
        "hegel_step",
    ):
        patched_eng = DialecticalRevisionEngine(arm="FullHegel", concept_evolution_enabled=True)
        setattr(patched_eng, method_name, lambda *args, **kwargs: [])
        cfg_bad = extract_engine_replay_config(patched_eng)
        assert cfg_bad["config_supported_for_exact_replay"] is False
        assert f"unregistered_engine_method_override:{method_name}" in cfg_bad["unsupported_config_reason"]

    dc_clean = evaluate_donor_corruption({"d1": True, "d2": True}, {"d1": True, "d2": True})
    assert dc_clean["donor_corrupted"] is False
    assert dc_clean["regressed_ids"] == []
    assert dc_clean["status"] == "clean"

    dc_bad = evaluate_donor_corruption({"d1": True, "d2": True, "d3": False}, {"d1": True, "d2": False, "d3": False})
    assert dc_bad["donor_corrupted"] is True
    assert dc_bad["regressed_ids"] == ["d2"]
    assert dc_bad["pre_existing_unlearned_ids"] == ["d3"]

    th_prov = GlobalTheoryState()
    th_prov.register_concept_node(
        ConceptContract(
            concept_id="c_llm_named_like_host",
            version=1,
            input_roles=("u0",),
            body_ir="u0 / (1.0 + u0)",
            epistemic_status="semantically_verified",
            minted_by="external_llm",
        )
    )
    th_prov.register_concept_node(
        ConceptContract(
            concept_id="phi_host_minted",
            version=1,
            input_roles=("u0",),
            body_ir="(u0 ** 2) / (1.0 + (u0 ** 2))",
            epistemic_status="semantically_verified",
            minted_by="host_grammar",
        )
    )
    assert classify_concept_mint_provenance(th_prov, "c_llm_named_like_host") == "proposer_minted"
    assert classify_concept_mint_provenance(th_prov, "phi_host_minted") == "host_minted"
    summary = summarize_concept_mint_provenance(th_prov)
    assert summary["proposer_minted_concepts"] == ["c_llm_named_like_host"]
    assert summary["host_minted_concepts"] == ["phi_host_minted"]


def test_u3_integration_repro_clone_without_concepts_frozen_invent_and_subfamily_dedup() -> None:
    """Regression test for #74 multi-domain `clone_without_concepts`, frozen zero-token `InventOperator`, and subfamily dedup."""
    th = GlobalTheoryState()
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        retrospective_relifting_enabled=True,
    )

    c01 = ConceptContract(
        concept_id="c_01",
        version=1,
        input_roles=("__a0",),
        body_ir="(__a0 / (p0 + __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.5},
        parameter_constraints={"p0": (0.05, 20.0)},
        epistemic_status="transfer_validated",
    )
    c02 = ConceptContract(
        concept_id="c_02",
        version=1,
        input_roles=("__a0", "__a1"),
        body_ir="((c_01(__a0)) * (1.0 + p0 * __a1))",
        parameter_names=("p0",),
        parameter_values={"p0": 0.6},
        parameter_constraints={"p0": (-10.0, 10.0)},
        dependency_concept_versions={"c_01": 1},
        epistemic_status="semantically_verified",
    )
    c03 = ConceptContract(
        concept_id="c_03",
        version=1,
        input_roles=("__a0",),
        body_ir="(1.0 - exp(-p0 * __a0))",
        parameter_names=("p0",),
        parameter_values={"p0": 1.1},
        parameter_constraints={"p0": (0.05, 10.0)},
        epistemic_status="transfer_validated",
    )
    n_c1 = th.register_concept_node(c01).node_id
    th.register_concept_node(c02)
    th.register_concept_node(c03)

    x1 = np.linspace(0.3, 4.0, 16)
    x2 = np.linspace(0.2, 2.5, 16)

    # Wormhole caller (`relift_dom_1_21`), composed wormhole caller (`lift_inst_dom_2`),
    # plain symbolic AST caller (`expr_dom_3`), and surviving independent `c_03` caller (`inst_dom_4`)!
    eng._bind_domain_node_to_concept(
        th,
        contract=c01,
        target_id="relift_dom_1_21",
        domain="dom_1",
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 2.5, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.0,
        tolerance=0.05,
        step_index=1,
        donor_rows=16,
        source_evidence_ids=["ev_d1"],
        x_ref=x1.reshape(-1, 1),
        feature_names=("x",),
    )
    # Add an active child branch pointing `parent_node_ids=["relift_dom_1_21"]` + `wormhole_peer_ids=[n_c1]`
    th.upsert_node(
        TheoryNode(
            node_id="child_dom_1_res",
            domain="dom_1",
            layer_role="scoped_branch",
            claim="Additive residual child on dom_1",
            basis_terms=["x"],
            weights=[0.0],
            scope_guard=[{"field": "x", "op": ">", "value": 2.0}],
            parent_node_ids=["relift_dom_1_21"],
            wormhole_peer_ids=[n_c1],
            epistemic_status="active",
            metadata={"composition_mode": "additive_residual", "dependency_node_ids": ["relift_dom_1_21", n_c1]},
        )
    )
    eng._bind_domain_node_to_concept(
        th,
        contract=c02,
        target_id="lift_inst_dom_2",
        domain="dom_2",
        in_map={"role_map": {"__r0": "x", "__r1": "z"}, "scales": {}, "shifts": {}},
        out_map={"scale": 1.8, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.0,
        tolerance=0.05,
        step_index=2,
        donor_rows=16,
        source_evidence_ids=["ev_d2"],
        x_ref=np.column_stack([x1, x2]),
        feature_names=("x", "z"),
    )
    th.upsert_node(
        _make_symbolic_node(
            "expr_dom_3",
            "dom_3",
            SymbolicMechanism(expression="A * c_01(x)", linear_parameters=("A",), parameter_values={"A": 3.0}),
            metadata_extra={"bound_concept_versions": {"c_01": 1}},
        )
    )
    eng._bind_domain_node_to_concept(
        th,
        contract=c03,
        target_id="inst_dom_4",
        domain="dom_4",
        in_map={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
        out_map={"scale": 2.0, "shift": 0.0},
        morphism_kind="affine_scale",
        hop_rmse=0.0,
        tolerance=0.05,
        step_index=4,
        donor_rows=16,
        source_evidence_ids=["ev_d4"],
        x_ref=x1.reshape(-1, 1),
        feature_names=("x",),
    )

    for ob in (
        _make_obs("ev_d1", "dom_1", ("x",), x1.reshape(-1, 1), 2.5 * (x1 / (1.5 + x1)), step_index=1, tolerance=0.05),
        _make_obs("ev_d2", "dom_2", ("x", "z"), np.column_stack([x1, x2]), 1.8 * (x1 / (1.5 + x1)) * (1.0 + 0.6 * x2), step_index=2, tolerance=0.05),
        _make_obs("ev_d3", "dom_3", ("x",), x1.reshape(-1, 1), 3.0 * (x1 / (1.5 + x1)), step_index=3, tolerance=0.05),
        _make_obs("ev_d4", "dom_4", ("x",), x1.reshape(-1, 1), 2.0 * (1.0 - np.exp(-1.1 * x1)), step_index=4, tolerance=0.05),
    ):
        th.append_observation(ob)
        assert th.explain_obligation(ob, update_ledger=True).is_currently_validated
    th.validate_graph_integrity()

    # 1. Both `allow_rediscovery=False` AND `allow_rediscovery=True` pass `validate_graph_integrity()` immediately
    # while keeping independent `c_03` and `inst_dom_4` active and validated!
    for allow_redisc in (False, True):
        cloned = th.clone_without_concepts({"c_01"}, allow_rediscovery=allow_redisc)
        cloned.validate_graph_integrity()
        assert "c_01" not in cloned.active_concept_index()
        assert "c_02" not in cloned.active_concept_index()
        assert "c_03" in cloned.active_concept_index()
        assert cloned.nodes["inst_dom_4"].epistemic_status == "active"
        assert cloned.obligations["ev_d4"].is_currently_validated
        for dep_nid in ("relift_dom_1_21", "child_dom_1_res", "lift_inst_dom_2", "expr_dom_3"):
            assert cloned.nodes[dep_nid].epistemic_status == "deprecated"

    # 2. Zero-token `_propose_invent_operator` must NOT re-mint `(__a0 / (p0 + __a0))` when `allow_rediscovery=False`!
    cloned_frozen = th.clone_without_concepts({"c_01"}, allow_rediscovery=False)
    obs_mm = _make_obs("ev_mm", "dom_new_mm", ("x",), x1.reshape(-1, 1), 4.0 * (x1 / (1.5 + x1)), step_index=5, tolerance=0.04)
    diag_mm = ContradictionEngine.diagnose(cloned_frozen, obs_mm, prediction=cloned_frozen.predict_observation_detailed(obs_mm))
    inv_frozen = eng._propose_invent_operator(cloned_frozen, obs_mm, diag_mm, diag_mm.residual_rmse)
    for cp in inv_frozen:
        for c_mint in cp.candidate_theory.active_concept_index().values():
            assert c_mint.body_ir != "(__a0 / (p0 + __a0))"

    # 3. `generate_proposals_for_family("Generalize", include_concept_subfamilies=False)` emits pure L0 Generalize only!
    gen_pure = generate_proposals_for_family(
        eng,
        "Generalize",
        th,
        obs_mm,
        diag_mm,
        diag_mm.residual_rmse,
        include_concept_subfamilies=False,
    )
    assert all(cp.action == "Generalize" for cp in gen_pure)

