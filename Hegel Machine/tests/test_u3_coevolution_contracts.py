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

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import (
    CONCEPT_LIFECYCLE_STATES,
    CONCEPT_SCOPE_TIERS,
    ConceptContract,
    GeneralizedWormhole,
    PARAMETER_GAUGE_VERSION,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    UNIFIED_NLL_MDL_MODE,
    VALID_IN_SCOPE,
    WorldObservation,
    classify_concept_mint_provenance,
    evaluate_donor_corruption,
    summarize_concept_mint_provenance,
)
from hegel_machine.cognition.m11_dialectical_engine import (
    DialecticalRevisionEngine,
    select_generation_exploration_targets,
)
from hegel_machine.cognition.m11_os_isolation import (
    ALLOWED_BWRAP_PASSTHROUGH_ENV_KEYS,
    BwrapCodexIsolationWrapper,
)
from hegel_machine.cognition.m11_revision_blanket import (
    ContradictionEngine,
    DynamicRevisionBlanket,
    verify_blanket_equivalence_with_full_reverify,
)
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    build_reference_gauge,
    collect_public_evidence_delta,
    compute_delta_r_retro,
    evaluate_basis_term,
    retain_evidence_on_frozen_structure,
    retain_with_new_evidence,
    select_canonical_reference_domain,
)
from hegel_machine.cognition.m12_replay_kernel import (
    REPLAY_CONFIG_SCHEMA_VERSION,
    TrajectoryRecorder,
    extract_engine_replay_config,
)
from hegel_machine.cognition.m12_revision_policy import (
    EPISTEMIC_META_ACTIONS,
    PolicyGuidedRevisionEngine,
    U3_COEVOLUTION_OPERATOR_FAMILIES,
    U3_POLICY_FEATURE_NAMES,
    U3_POLICY_SCHEMA_V4,
    extract_policy_state_features,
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


# ============================================================================
# 7. Stage U3.2.1 One-Shot Closure: Adversarial & Counterexample Suite
# ============================================================================


def test_u321_p0_03_clone_isolation_and_full_checkpoint_digest() -> None:
    """`P0-03`: Evaluation clones never mutate parent `verification_receipts` or `active_query_ledger`."""
    th = GlobalTheoryState()
    th.lineage_id = "u321_iso"
    th.generation_index = 1
    th.upsert_node(
        TheoryNode(
            node_id="law_a",
            domain="dom_a",
            layer_role="mid_mechanism",
            claim="Linear law",
            basis_terms=["x"],
            weights=[2.0],
        )
    )
    x = np.linspace(0.5, 2.5, 8).reshape(-1, 1)
    obs0 = _make_obs("ev_0", "dom_a", ("x",), x, 2.0 * x[:, 0], step_index=0, tolerance=0.05)
    th.append_observation(obs0)
    th.explain_obligation(obs0, update_ledger=True)
    pol = update_policy_from_generation_trajectories(None, [])

    with pytest.raises(ValueError, match="Unsupported clone purpose"):
        th.clone(purpose="unknown_mode")

    # 1. Isolated evaluation & isolated branch clones keep parent full_checkpoint_digest bit-identical!
    sha_before = th.full_checkpoint_digest(pol)
    events_before = len(th.verification_receipts.events)
    for iso_purpose in ("isolated_evaluation", "isolated_branch"):
        eval_clone = th.clone(purpose=iso_purpose)
        assert eval_clone.verification_receipts is not th.verification_receipts
        assert eval_clone.active_query_ledger is not th.active_query_ledger
        probe_obs = _make_obs("ev_probe_200", "dom_a", ("x",), x, 5.0 * x[:, 0], step_index=10, tolerance=0.05)
        eval_clone.explain_obligation(probe_obs, update_ledger=True)
        eval_clone.active_query_ledger["aq_probe"] = {"request_id": "aq_probe", "status": "failed", "requested_rows": 3}
        eval_clone.persistent_epistemic_debt.append({"debt_id": "d_tmp", "kind": "explanation_debt", "status": "open"})
        eng_eval = DialecticalRevisionEngine(arm="FullHegel")
        eng_eval.hegel_step(eval_clone, probe_obs)

    assert len(th.verification_receipts.events) == events_before
    assert len(th.active_query_ledger) == 0
    assert th.full_checkpoint_digest(pol) == sha_before

    # 2. Default `purpose="revision_candidate"` still shares receipts & query ledger for candidate accounting
    cand_clone = th.clone(purpose="revision_candidate")
    assert cand_clone.verification_receipts is th.verification_receipts
    assert cand_clone.active_query_ledger is th.active_query_ledger


def test_u321_p0_01_public_evidence_delta_frozen_projection_and_idempotency() -> None:
    """`P0-01`: `collect_public_evidence_delta`, `retain_evidence_on_frozen_structure`, and idempotency."""
    x_col = np.linspace(0.5, 2.5, 8)
    # Collinear training batch (`x1 == x0`), disambiguated by interventional active query!
    x_train = np.column_stack([x_col, x_col])
    y_train = 2.0 * x_col
    obs_explore = _make_obs("ev_col_0", "dom_q", ("x0", "x1"), x_train, y_train, step_index=0, tolerance=0.05)

    def _oracle_x1(
        domain: str,
        feature_names: tuple[str, ...],
        query_rows: list[tuple[float, ...]],
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> list[float]:
        arr = np.asarray(query_rows, dtype=float)
        return [float(2.0 * r[1]) for r in arr]

    setattr(_oracle_x1, "replay_callback_id", "u321_test_oracle_x1")

    h_before = GlobalTheoryState()
    h_before.lineage_id = "u321_ev"
    h_before.generation_index = 1
    h_before.upsert_node(
        TheoryNode(
            node_id="frozen_wrong",
            domain="dom_q",
            layer_role="mid_mechanism",
            claim="Frozen incumbent",
            basis_terms=["x0"],
            weights=[0.5],
        )
    )

    h_after = h_before.clone(purpose="isolated_branch")
    eng = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        active_disambiguation_mode="predictive_underdetermination",
        active_query_oracle=_oracle_x1,
        max_active_queries=2,
        disagreement_tol_multiplier=1.2,
    )
    # Seed a failed query attempt + run live step with active query acquisition
    h_after.active_query_ledger["aq_failed_0"] = {
        "request_id": "aq_failed_0",
        "ledger_key": "aq_failed_0",
        "evidence_id": "ev_prior_fail",
        "step_index": 0,
        "generation_index": 1,
        "requested_rows": 3,
        "status": "failed",
        "y_values": None,
        "error": "oracle_timeout",
    }
    eng.hegel_step(h_after, obs_explore)
    obs_extra = WorldObservation(
        evidence_id="ev_aq_extra",
        step_index=1,
        domain="dom_q",
        feature_names=("x0", "x1"),
        x_rows=((1.0, 3.0), (2.0, 0.5)),
        y_values=(6.0, 1.0),
        tolerance=0.05,
        is_interventional=True,
        intervened_var="x0",
    )
    h_after.append_observation(obs_extra)
    h_after.explain_obligation(obs_extra, update_ledger=True)

    delta = collect_public_evidence_delta(h_before, h_after)
    assert "ev_col_0" in delta["new_evidence_ids"]
    assert "ev_aq_extra" in delta["new_evidence_ids"]
    assert "aq_failed_0" in delta["new_active_query_ledger"]
    assert delta["cost_summary"]["active_query_attempts_delta"] >= 1
    assert delta["cost_summary"]["active_query_rows_delta"] >= 3

    # 1. `00_Frozen` / `01_PolicyEvolution`: frozen structure + 100% accumulated evidence & failed query ledger!
    frozen_next = retain_evidence_on_frozen_structure(h_before, h_after, actual_delta=delta)
    assert frozen_next.nodes["frozen_wrong"].weights == [0.5]
    assert set(delta["new_evidence_ids"]).issubset(frozen_next.obligations.keys())
    assert "aq_failed_0" in frozen_next.active_query_ledger
    assert any(d["status"] == "open" for d in frozen_next.persistent_epistemic_debt)

    # 2. `10` / `11` rejected promotion: functional `retain_with_new_evidence(h_before, delta)` preserves everything
    inc_with_facts = retain_with_new_evidence(h_before, delta)
    assert set(delta["new_evidence_ids"]).issubset(inc_with_facts.obligations.keys())
    assert inc_with_facts.active_query_attempts_used() == h_after.active_query_attempts_used()
    assert len(h_before.obligations) == 0  # `clone_first=True` leaves original untouched

    # 3. Conflicting `(evidence_id, observation_digest)` fails closed (`ValueError`)
    conflicting_obs = _make_obs("ev_col_0", "dom_q", ("x0", "x1"), x_train, y_train + 9.0, step_index=0, tolerance=0.05)
    with pytest.raises(ValueError, match="Conflicting observation"):
        inc_with_facts.append_obligation(conflicting_obs)


def test_u321_p0_02_and_p1_06_wormhole_counterexamples_circularity_and_role_mismatch() -> None:
    """`P0-02` & `P1-06`: GPT-6 Pro Counterexamples 1 & 2, circularity guard, and `u3dev_01` role-mismatch containment."""
    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE)
    x_grid = np.array([[1.0], [2.0], [3.0]], dtype=float)

    def _build_ab_pair(sync_target: bool = False) -> GlobalTheoryState:
        th = GlobalTheoryState()
        th.upsert_node(
            TheoryNode(
                node_id="node_s",
                domain="dom_a",
                layer_role="mid_mechanism",
                claim="s(u) = u",
                basis_terms=["u"],
                weights=[1.0],
                version=1,
            )
        )
        t_meta: dict[str, Any] = {}
        if sync_target:
            t_meta = {"bound_wormhole_id": "wh_s_to_t", "wormhole_sync_donor": True}
        th.upsert_node(
            TheoryNode(
                node_id="node_t",
                domain="dom_b",
                layer_role="mid_mechanism",
                claim="t(x) = x",
                basis_terms=["x"],
                weights=[1.0],
                wormhole_peer_ids=["node_s"],
                version=1,
                metadata=t_meta,
            )
        )
        th.register_wormhole(
            GeneralizedWormhole(
                wormhole_id="wh_s_to_t",
                version=1,
                source_node_id="node_s",
                source_node_version=1,
                target_node_id="node_t",
                target_node_version=1,
                morphism_kind="role_permutation",
                input_mapping={"role_map": {"u": "x"}, "scales": {}, "shifts": {}},
                output_mapping={"scale": 1.0, "shift": 0.0},
                epistemic_status="validated",
            )
        )
        obs_a0 = _make_obs("ev_a0", "dom_a", ("u",), x_grid, x_grid[:, 0], step_index=0, tolerance=0.05)
        th.append_observation(obs_a0)
        th.explain_obligation(obs_a0, update_ledger=True)
        return th

    # --- Counterexample 1: Revise s(u) -> 2u; 0 target obligations on dom_b; step in 3rd domain dom_c ---
    th_ce1 = _build_ab_pair(sync_target=False)
    s_rev = replace(th_ce1.nodes["node_s"], weights=[2.0], version=2)
    th_ce1.upsert_node(s_rev)
    # Replace ev_a0 with y = 2u so dom_a is consistent at v2
    th_ce1.obligations.clear()
    obs_a2 = _make_obs("ev_a2", "dom_a", ("u",), x_grid, 2.0 * x_grid[:, 0], step_index=0, tolerance=0.05)
    th_ce1.append_observation(obs_a2)
    th_ce1.explain_obligation(obs_a2, update_ledger=True)
    assert th_ce1.wormholes["wh_s_to_t"].epistemic_status == "stale_requires_reverify"
    assert th_ce1.wormholes["wh_s_to_t"].has_certified_cross_domain_transport is False

    obs_c = _make_obs("ev_c1", "dom_c", ("z",), x_grid, 3.0 * x_grid[:, 0], step_index=1, tolerance=0.05)
    eng.hegel_step(th_ce1, obs_c)
    wh_after_ce1 = th_ce1.wormholes["wh_s_to_t"]
    assert wh_after_ce1.epistemic_status != "validated"
    assert wh_after_ce1.has_certified_cross_domain_transport is False
    assert wh_after_ce1.preservation_contract.get("guarantees_valid") is False

    # --- Counterexample 2: Standalone t(x) = x explains ev_b0 (`rmse == 0`), while s(u) = 2u (`O(s(I(1))) = 2 != 1`) ---
    th_ce2 = _build_ab_pair(sync_target=False)
    obs_b_id = _make_obs("ev_b_id", "dom_b", ("x",), x_grid, 1.0 * x_grid[:, 0], step_index=1, tolerance=0.05)
    th_ce2.append_observation(obs_b_id)
    assert th_ce2.explain_obligation(obs_b_id, update_ledger=True).residual_rmse == 0.0
    th_ce2.upsert_node(replace(th_ce2.nodes["node_s"], weights=[2.0], version=2))
    del th_ce2.obligations["ev_a0"]
    obs_a_ce2 = _make_obs("ev_a0_2u", "dom_a", ("u",), x_grid, 2.0 * x_grid[:, 0], step_index=0, tolerance=0.05)
    th_ce2.append_observation(obs_a_ce2)
    th_ce2.explain_obligation(obs_a_ce2, update_ledger=True)
    eng.hegel_step(th_ce2, obs_c)
    wh_after_ce2 = th_ce2.wormholes["wh_s_to_t"]
    assert wh_after_ce2.epistemic_status != "validated"
    assert wh_after_ce2.has_certified_cross_domain_transport is False

    # --- Positive Case A: Independent mechanisms `s(u) = 2u` and `t(x) = 2x` + matching witness `y = 2x` on `dom_b` ---
    th_pos_indep = _build_ab_pair(sync_target=False)
    th_pos_indep.obligations.clear()
    th_pos_indep.upsert_node(replace(th_pos_indep.nodes["node_s"], weights=[2.0], version=2))
    th_pos_indep.upsert_node(replace(th_pos_indep.nodes["node_t"], weights=[2.0], version=2))
    for ob_w in (
        _make_obs("ev_a_2u", "dom_a", ("u",), x_grid, 2.0 * x_grid[:, 0], step_index=0, tolerance=0.05),
        _make_obs("ev_b_2x", "dom_b", ("x",), x_grid, 2.0 * x_grid[:, 0], step_index=1, tolerance=0.05),
    ):
        th_pos_indep.append_observation(ob_w)
        assert th_pos_indep.explain_obligation(ob_w, update_ledger=True).is_currently_validated
    eng.hegel_step(th_pos_indep, obs_c)
    wh_indep = th_pos_indep.wormholes["wh_s_to_t"]
    assert wh_indep.epistemic_status == "validated"
    assert wh_indep.has_certified_cross_domain_transport is True
    assert len(wh_indep.verification_receipt_ids) >= 1
    assert wh_indep.preservation_contract["certification_mode"] == "independent_commutativity"
    assert wh_indep.preservation_contract["commutativity_certified"] is True

    # --- Positive Case B (`Circularity Guard`): `t` synced via `W` (`wormhole_sync_donor=True`) -> `empirical_transport_only` ---
    th_pos_sync = _build_ab_pair(sync_target=True)
    th_pos_sync.obligations.clear()
    th_pos_sync.upsert_node(replace(th_pos_sync.nodes["node_s"], weights=[2.0], version=2))
    for ob_w in (
        _make_obs("ev_a_2u", "dom_a", ("u",), x_grid, 2.0 * x_grid[:, 0], step_index=0, tolerance=0.05),
        _make_obs("ev_b_2x", "dom_b", ("x",), x_grid, 2.0 * x_grid[:, 0], step_index=1, tolerance=0.05),
    ):
        th_pos_sync.append_observation(ob_w)
        assert th_pos_sync.explain_obligation(ob_w, update_ledger=True).is_currently_validated
    eng.hegel_step(th_pos_sync, obs_c)
    wh_sync = th_pos_sync.wormholes["wh_s_to_t"]
    assert wh_sync.epistemic_status == "validated"
    assert wh_sync.has_certified_cross_domain_transport is True
    assert len(wh_sync.verification_receipt_ids) >= 1
    assert wh_sync.preservation_contract["certification_mode"] == "empirical_transport_only"
    assert wh_sync.preservation_contract["commutativity_certified"] is False

    # --- `P1-06` (`u3dev_01`): Donor revised from 1 role (`u`) to 2 roles (`n_p * v_a`) while `W` binds only `u` ---
    th_mismatch = _build_ab_pair(sync_target=True)
    th_mismatch.obligations.clear()
    th_mismatch.upsert_node(
        TheoryNode(
            node_id="node_s",
            domain="dom_a",
            layer_role="mid_mechanism",
            claim="2-var donor",
            basis_terms=["n_p * v_a"],
            weights=[1.0],
            version=2,
        )
    )
    # Add an independent valid predictor in `dom_b` so `dom_b` stays routable despite broken stale `node_t`
    th_mismatch.upsert_node(
        TheoryNode(
            node_id="node_t_valid_backup",
            domain="dom_b",
            layer_role="abstract_principle",
            claim="Valid dom_b law",
            basis_terms=["x"],
            weights=[4.0],
            version=1,
        )
    )
    obs_a_2v = _make_obs(
        "ev_a_2v", "dom_a", ("n_p", "v_a"), np.array([[1.0, 2.0], [2.0, 3.0]]), np.array([2.0, 6.0]), step_index=0, tolerance=0.05
    )
    obs_b_ok = _make_obs("ev_b_ok", "dom_b", ("x",), x_grid, 4.0 * x_grid[:, 0], step_index=1, tolerance=0.05)
    th_mismatch.append_observation(obs_a_2v)
    th_mismatch.explain_obligation(obs_a_2v, update_ledger=True)
    th_mismatch.append_observation(obs_b_ok)
    pred_b = th_mismatch.predict_observation_detailed(obs_b_ok)
    assert pred_b.execution_status == VALID_IN_SCOPE
    assert "node_t_valid_backup" in pred_b.explanation_path
    th_mismatch.explain_obligation(obs_b_ok, update_ledger=True)

    # Running `hegel_step` must NOT raise an unhandled `KeyError`/`ValueError` during wormhole re-certification!
    rep_mm = eng.hegel_step(th_mismatch, obs_c)
    assert rep_mm.contradiction_resolved is True
    assert th_mismatch.wormholes["wh_s_to_t"].epistemic_status != "validated"
    assert th_mismatch.wormholes["wh_s_to_t"].structure_mapping.get("role_binding_incompatible") is True


def test_u321_p1_01_and_p1_02_execution_context_scopes_gauge_and_historical_wormhole_patch() -> None:
    """`P1-01` & `P1-02`: Internal basis refit/AncestorReweight context, scope conflicts, MDL dedup, gauge, & hist wormhole."""
    th = GlobalTheoryState()
    c_mm = ConceptContract(
        concept_id="c_mm",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 2.0},
        parameter_scopes={"p0": "domain"},
        epistemic_status="transfer_validated",
    )
    c_nid = th.register_concept_node(c_mm).node_id

    # 1. Cross-domain `(domain="dom_2", node_id="n_dom1")` rejected with `ValueError`!
    th.upsert_node(
        TheoryNode(
            node_id="n_dom1",
            domain="dom_1",
            layer_role="scoped_branch",
            claim="Branch 1",
            basis_terms=["c_mm(x)"],
            weights=[3.0],
            scope_guard=[{"field": "x", "op": "<=", "value": 2.0}],
            metadata={"domain_param_bindings": {"c_mm": {"p0": 1.0}}, "bound_concept_versions": {"c_mm": 1}},
        )
    )
    with pytest.raises(ValueError, match="Cross-domain execution_context mismatch"):
        th.execution_context(domain="dom_2", node_id="n_dom1")

    # 2. Sibling branch in `dom_1` with SAME `domain_param_bindings` deduplicates domain-level MDL;
    #    conflicting `domain_param_bindings` in `dom_1` raises `ValueError`!
    mdl_one_branch = th.canonical_graph_mdl_bits()
    th.upsert_node(
        TheoryNode(
            node_id="n_dom1_hi",
            domain="dom_1",
            layer_role="scoped_branch",
            claim="Branch 2",
            basis_terms=["c_mm(x)"],
            weights=[3.0],
            scope_guard=[{"field": "x", "op": ">", "value": 2.0}],
            metadata={"domain_param_bindings": {"c_mm": {"p0": 1.0}}, "bound_concept_versions": {"c_mm": 1}},
        )
    )
    mdl_two_branches_same_dom_param = th.canonical_graph_mdl_bits()

    th_inst = th.clone(purpose="isolated_branch")
    c_inst = replace(c_mm, parameter_scopes={"p0": "instance"})
    th_inst.register_concept_node(c_inst, node_id=c_nid)
    th_inst.nodes["n_dom1"].metadata = {"instance_param_bindings": {"c_mm": {"p0": 1.0}}, "bound_concept_versions": {"c_mm": 1}}
    th_inst.nodes["n_dom1_hi"].metadata = {"instance_param_bindings": {"c_mm": {"p0": 1.0}}, "bound_concept_versions": {"c_mm": 1}}
    assert th_inst.canonical_graph_mdl_bits() > mdl_two_branches_same_dom_param
    assert mdl_two_branches_same_dom_param > mdl_one_branch  # still pays predictor header, not duplicate p0

    th_conflict = th.clone(purpose="isolated_branch")
    th_conflict.nodes["n_dom1_hi"].metadata["domain_param_bindings"] = {"c_mm": {"p0": 4.5}}
    with pytest.raises(ValueError, match="Conflicting domain-scoped parameter binding"):
        th_conflict.execution_context(domain="dom_1")

    # 3. Internal `LocalRefit` & `AncestorReweight` on basis-term concept callers use `execution_context`!
    th_fit = GlobalTheoryState()
    th_fit.register_concept_node(c_mm)
    th_fit.upsert_node(
        TheoryNode(
            node_id="anc_dom1",
            domain="dom_1",
            layer_role="mid_mechanism",
            claim="Basis concept caller",
            basis_terms=["c_mm(x)"],
            weights=[2.0],
            child_node_ids=["leaf_dom1"],
            metadata={"domain_param_bindings": {"c_mm": {"p0": 1.0}}, "bound_concept_versions": {"c_mm": 1}},
        )
    )
    th_fit.upsert_node(
        TheoryNode(
            node_id="leaf_dom1",
            domain="dom_1",
            layer_role="scoped_branch",
            claim="Additive leaf",
            basis_terms=["x"],
            weights=[0.0],
            parent_node_ids=["anc_dom1"],
            metadata={"composition_mode": "additive_residual"},
        )
    )
    xf = np.linspace(0.4, 3.5, 14).reshape(-1, 1)
    obs_shift = _make_obs("ev_f1", "dom_1", ("x",), xf, 5.0 * (xf[:, 0] / (1.0 + xf[:, 0])), step_index=1, tolerance=0.04)
    eng_fixed = DialecticalRevisionEngine(arm="FixedGraph", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True)
    rep_fit = eng_fixed.hegel_step(th_fit, obs_shift)
    assert rep_fit.final_rmse <= 0.04
    assert rep_fit.chosen_action in {"LocalRefit", "AncestorReweight"}

    # 4. External `wormhole_specs` patch targeting historical `dom_hist != obs.domain` instantiates on `dom_hist`!
    th_wh_hist = GlobalTheoryState()
    c_nid_h = th_wh_hist.register_concept_node(c_mm).node_id
    xh = np.linspace(0.5, 4.0, 14).reshape(-1, 1)
    obs_hist = _make_obs("ev_hist", "dom_hist", ("u_h",), xh, 4.0 * (xh[:, 0] / (2.0 + xh[:, 0])), step_index=0, tolerance=0.05)
    th_wh_hist.append_observation(obs_hist)
    th_wh_hist.explain_obligation(obs_hist, update_ledger=True)
    assert not th_wh_hist.obligations["ev_hist"].is_currently_validated

    obs_curr = _make_obs("ev_curr", "dom_curr", ("z_c",), xh, 2.0 * xh[:, 0], step_index=1, tolerance=0.05)
    th_wh_hist.upsert_node(
        TheoryNode(node_id="law_curr", domain="dom_curr", layer_role="mid_mechanism", claim="curr", basis_terms=["z_c"], weights=[2.0])
    )
    eng_ext = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True)
    hist_patch = TheoryPatch(
        base_theory_sha256=th_wh_hist.theory_sha256(),
        operation="Unify",
        domain="dom_hist",
        wormhole_specs=({"source_node_id": c_nid_h, "input_mapping": {"role_map": {"__r0": "u_h"}}},),
    )
    props_h = eng_ext._apply_external_concept_patch(th_wh_hist, obs_curr, hist_patch, 1.0)
    assert len(props_h) == 1
    assert props_h[0].candidate_theory.active_nodes("dom_hist"), "Expected instantiation on historical dom_hist, not obs.domain"

    # 5. External new-concept gauge: fake `reference_gauge` stripped when scale-free; absorbed & pinned when scale-symmetric!
    th_gauge = GlobalTheoryState()
    th_gauge.lineage_id = "u321_gauge"
    th_gauge.generation_index = 1
    obs_g = _make_obs("ev_g", "dom_g", ("x",), xh, 4.0 * (xh[:, 0] / (1.5 + xh[:, 0])), step_index=0, tolerance=0.05)
    th_gauge.append_observation(obs_g)
    patch_no_scale = TheoryPatch(
        base_theory_sha256=th_gauge.theory_sha256(),
        operation="InventOperator",
        domain="dom_g",
        concept_spec={
            "concept_id": "c_noscale",
            "input_roles": ["__a0"],
            "body_ir": "__a0 / (p0 + __a0)",
            "parameter_names": ["p0"],
            "parameter_values": {"p0": 1.5},
            "parameter_constraints": {"p0": [0.1, 10.0]},
            "reference_gauge": {"gauge_version": "spoofed_gauge", "reference_domain": "fake_dom"},
        },
    )
    p_ns = eng_ext._apply_external_concept_patch(th_gauge, obs_g, patch_no_scale, 1.0)[0]
    assert p_ns.candidate_theory.active_concept_index()["c_noscale"].reference_gauge == {}

    patch_with_scale = TheoryPatch(
        base_theory_sha256=th_gauge.theory_sha256(),
        operation="InventOperator",
        domain="dom_g",
        concept_spec={
            "concept_id": "c_withscale",
            "input_roles": ["__a0"],
            "body_ir": "(p0 * __a0) / (p1 + __a0)",
            "parameter_names": ["p0", "p1"],
            "parameter_values": {"p0": 1.0, "p1": 1.5},
            "parameter_constraints": {"p0": [0.1, 20.0], "p1": [0.1, 10.0]},
        },
    )
    p_ws = eng_ext._apply_external_concept_patch(th_gauge, obs_g, patch_with_scale, 1.0)[0]
    c_ws = p_ws.candidate_theory.active_concept_index()["c_withscale"]
    assert c_ws.reference_gauge.get("gauge_version") == PARAMETER_GAUGE_VERSION
    assert c_ws.reference_gauge.get("reference_domain") == "dom_g"
    wh_ws = next(iter(p_ws.candidate_theory.wormholes.values()))
    assert abs(float(wh_ws.output_mapping["scale"]) - 1.0) < 1e-9


def test_u321_p1_04_host_bound_replay_override_registry_rejects_spoofing() -> None:
    """`P1-04` (`U3-P1-06`): Spoofed or transplanted override callables fail closed (`config_supported_for_exact_replay=False`)."""
    pol = update_policy_from_generation_trajectories(None, [])
    eng_legit = DialecticalRevisionEngine(arm="FullHegel")
    pg_legit = PolicyGuidedRevisionEngine(eng_legit, mode="learned", learned_policy=pol)
    cfg_legit = pg_legit.export_replay_config()
    assert cfg_legit["config_supported_for_exact_replay"] is True

    # Attack 1: Attach `_m12_registered_override_id` string onto a custom callable
    eng_spoof1 = DialecticalRevisionEngine(arm="FullHegel")
    custom_fn1 = lambda *args, **kwargs: []  # noqa: E731
    setattr(custom_fn1, "_m12_registered_override_id", "policy_guided_revision_engine_hook_v1")
    eng_spoof1._collect_all_proposals = custom_fn1  # type: ignore[method-assign]
    cfg_s1 = extract_engine_replay_config(eng_spoof1)
    assert cfg_s1["config_supported_for_exact_replay"] is False
    assert "unregistered_engine_method_override:_collect_all_proposals" in cfg_s1["unsupported_config_reason"]

    # Attack 2: Copy `__dict__` from `eng_legit._collect_all_proposals` onto another callable
    eng_spoof2 = DialecticalRevisionEngine(arm="FullHegel")

    def _custom_fn2(*args: Any, **kwargs: Any) -> list[Any]:
        return []

    _custom_fn2.__dict__.update(getattr(eng_legit._collect_all_proposals, "__dict__", {}))
    eng_spoof2._collect_all_proposals = _custom_fn2  # type: ignore[method-assign]
    cfg_s2 = extract_engine_replay_config(eng_spoof2)
    assert cfg_s2["config_supported_for_exact_replay"] is False

    # Attack 3: Transplant genuine registered hook function from `eng_legit` onto a different engine `eng_spoof3`
    eng_spoof3 = DialecticalRevisionEngine(arm="FullHegel")
    eng_spoof3._collect_all_proposals = eng_legit._collect_all_proposals  # type: ignore[method-assign]
    cfg_s3 = extract_engine_replay_config(eng_spoof3)
    assert cfg_s3["config_supported_for_exact_replay"] is False

    # Genuine TrajectoryRecorder wrap remains supported
    eng_rec = DialecticalRevisionEngine(arm="FullHegel")
    rec = TrajectoryRecorder(store_post_snapshots=True)
    rec.wrap_engine(eng_rec)
    assert extract_engine_replay_config(eng_rec)["config_supported_for_exact_replay"] is True


def test_u321_p1_05_and_p1_08_bidirectional_coupling_normalized_disagreement_and_hierarchical_budgets() -> None:
    """`P1-05` & `P1-08`: Scale-invariant disagreement, hierarchical query caps, executed-only credit, & causal coupling."""
    pol0 = update_policy_from_generation_trajectories(None, [])
    assert pol0.query_trigger_threshold == 1.0

    # 1. Scale-normalized disagreement (`A: 0.01/0.001 = 10` triggers; `B: 0.1/1.0 = 0.1` does NOT; 100x rescaling invariant!)
    obs_a = _make_obs("ev_scale_a", "dom_a", ("x",), [[1.0], [2.0]], [0.01, 0.02], step_index=0, tolerance=0.001)
    obs_b = _make_obs("ev_scale_b", "dom_b", ("x",), [[1.0], [2.0]], [1.0, 2.0], step_index=0, tolerance=1.0)
    obs_a_100x = _make_obs("ev_scale_a100", "dom_a", ("x",), [[1.0], [2.0]], [1.0, 2.0], step_index=0, tolerance=0.1)

    trig_a = pol0.should_trigger_active_query(obs=obs_a, pre_disagreement=0.01, remaining_budget=1)
    trig_b = pol0.should_trigger_active_query(obs=obs_b, pre_disagreement=0.10, remaining_budget=1)
    trig_a_100x = pol0.should_trigger_active_query(obs=obs_a_100x, pre_disagreement=1.00, remaining_budget=1)
    assert trig_a is True
    assert trig_b is False
    assert trig_a_100x == trig_a

    # 2. Hierarchical Active Query Budgets (`step=1, gen=2, lineage=5`): Step 0 does NOT zero out Step 1!
    th_q = GlobalTheoryState()
    th_q.lineage_id = "u321_hier_q"
    th_q.generation_index = 0
    eng_q = DialecticalRevisionEngine(
        arm="FullHegel",
        max_active_queries=10,
        max_active_queries_per_step=1,
        max_active_queries_per_generation=2,
        max_active_queries_per_lineage=5,
    )
    s0_obs = _make_obs("ev_s0", "dom_q", ("x",), [[1.0]], [1.0], step_index=0, tolerance=0.05)
    s1_obs = _make_obs("ev_s1", "dom_q", ("x",), [[2.0]], [2.0], step_index=1, tolerance=0.05)
    s2_obs = _make_obs("ev_s2", "dom_q", ("x",), [[3.0]], [3.0], step_index=2, tolerance=0.05)

    assert eng_q.remaining_active_query_budget(th_q, s0_obs) == 1
    th_q.active_query_ledger["aq_g0_s0"] = {
        "request_id": "aq_g0_s0",
        "evidence_id": "ev_s0",
        "step_index": 0,
        "generation_index": 0,
        "requested_rows": 3,
        "status": "succeeded",
    }
    assert eng_q.remaining_active_query_budget(th_q, s0_obs) == 0  # step cap hit on step 0
    assert eng_q.remaining_active_query_budget(th_q, s1_obs) == 1  # step 1 still has 1 query available!

    # Failed query attempt on step 1 ALSO counts against step/gen/lineage budgets
    th_q.active_query_ledger["aq_g0_s1_fail"] = {
        "request_id": "aq_g0_s1_fail",
        "evidence_id": "ev_s1",
        "step_index": 1,
        "generation_index": 0,
        "requested_rows": 3,
        "status": "failed",
    }
    assert eng_q.remaining_active_query_budget(th_q, s2_obs) == 0  # generation cap (2) reached in Gen 0
    th_q.generation_index = 1
    assert eng_q.remaining_active_query_budget(th_q, s0_obs) == 1  # Gen 1 gets fresh generation budget (3 lineage left)
    cfg_hier = extract_engine_replay_config(eng_q)
    assert cfg_hier["max_active_queries_per_step"] == 1
    assert cfg_hier["max_active_queries_per_generation"] == 2
    assert cfg_hier["max_active_queries_per_lineage"] == 5

    # 3. Executed-path-only `(concept_id, version)` delayed reuse credit: idle unexecuted domain node gets 0 credit!
    th_idle = GlobalTheoryState()
    c_idle = ConceptContract(
        concept_id="c_idle",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 1.5},
        epistemic_status="transfer_validated",
    )
    th_idle.register_concept_node(c_idle)
    # `node_unused` sits active in `dom_2` with `bound_concept_ids=["c_idle"]`, guarded out so it NEVER executes!
    th_idle.upsert_node(
        TheoryNode(
            node_id="node_unused",
            domain="dom_2",
            layer_role="scoped_branch",
            claim="Unused branch",
            basis_terms=["c_idle(x)"],
            weights=[1.0],
            scope_guard=[{"field": "x", "op": ">", "value": 999.0}],
            metadata={"bound_concept_ids": ["c_idle"], "bound_concept_versions": {"c_idle": 1}},
        )
    )
    th_idle.upsert_node(
        TheoryNode(
            node_id="node_winner_linear",
            domain="dom_2",
            layer_role="mid_mechanism",
            claim="Linear winner",
            basis_terms=["x"],
            weights=[2.0],
        )
    )
    obs_d2 = _make_obs("ev_d2_lin", "dom_2", ("x",), [[1.0], [2.0]], [2.0, 4.0], step_index=1, tolerance=0.05)
    th_idle.append_observation(obs_d2)
    th_idle.explain_obligation(obs_d2, update_ledger=True)
    assert th_idle.obligations["ev_d2_lin"].bound_concept_versions == {}

    traj_unexecuted = [
        [
            {
                "step_index": 0,
                "domain": "dom_1",
                "executed_family": "InventOperator",
                "minted_concept_versions": {"c_idle": 1},
                "executed_concept_versions": {"c_idle": 1},
                "step_validated": True,
                "initial_rmse": 0.8,
                "final_rmse": 0.01,
                "tolerance": 0.05,
            },
            {
                "step_index": 1,
                "incoming_evidence_id": "ev_d2_lin",
                "domain": "dom_2",
                "executed_family": "LocalRefit",
                "post_theory_snapshot": th_idle.to_dict(),
                "step_validated": True,
                "initial_rmse": 0.2,
                "final_rmse": 0.0,
                "tolerance": 0.05,
            },
        ]
    ]
    pol_no_credit = update_policy_from_generation_trajectories(pol0, traj_unexecuted)
    assert pol_no_credit.delayed_reuse_credit_by_family.get("InventOperator", 0.0) == 0.0

    # Positive check: when `(c_idle, 1)` IS in winning `executed_concept_versions` on `dom_2 != dom_1`, credit > 0!
    traj_executed = [
        [
            traj_unexecuted[0][0],
            {
                "step_index": 1,
                "incoming_evidence_id": "ev_d2_used",
                "domain": "dom_2",
                "executed_family": "Unify",
                "executed_concept_versions": {"c_idle": 1},
                "step_validated": True,
                "initial_rmse": 0.6,
                "final_rmse": 0.01,
                "tolerance": 0.05,
            },
        ]
    ]
    pol_with_credit = update_policy_from_generation_trajectories(pol0, traj_executed)
    assert pol_with_credit.delayed_reuse_credit_by_family.get("InventOperator", 0.0) > 0.0

    # 4. Decision-time 37-D features + `select_next_epistemic_action` bidirectional `pi -> H` & `H -> pi` coupling!
    assert EPISTEMIC_META_ACTIONS == ("VerifyOrReuse", "AcquireObservation", "ExploreStructure")
    pol_explore = replace(
        pol_with_credit,
        abstraction_priority_bias=0.95,
        delayed_reuse_credit_by_family={"InventOperator": 0.90, "ConceptLift": 0.85},
    )
    pol_explore.weights_sha256 = pol_explore.compute_weights_sha256()

    xg = np.linspace(0.4, 2.0, 14).reshape(-1, 1)
    # Mildly curved saturation on [0.4, 2.0]: linear `LocalRefit` passes within tol=0.10 (`VerifyOrReuse` stops!),
    # while `ExploreStructure` invokes external proposer to mint exact `c_bi_01` (`RMSE = 0.0`)!
    obs_shared = _make_obs("ev_bi", "dom_bi", ("x",), xg, 4.0 * (xg[:, 0] / (1.0 + 0.08 * xg[:, 0])), step_index=0, tolerance=0.10)

    proposer_calls = {"verify": 0, "explore": 0}

    def _make_bi_patch(th_v: GlobalTheoryState, ob_v: WorldObservation) -> list[TheoryPatch]:
        return [
            TheoryPatch(
                base_theory_sha256=th_v.theory_sha256(),
                operation="InventOperator",
                domain=ob_v.domain,
                concept_spec={
                    "concept_id": "c_bi_01",
                    "input_roles": ["__a0"],
                    "body_ir": "__a0 / (1.0 + p0 * __a0)",
                    "parameter_names": ["p0"],
                    "parameter_values": {"p0": 0.08},
                    "parameter_constraints": {"p0": [0.01, 5.0]},
                },
            )
        ]

    def _counting_proposer_verify(th_v: GlobalTheoryState, ob_v: WorldObservation, dg_v: Any, bk_v: Any = None) -> list[TheoryPatch]:
        proposer_calls["verify"] += 1
        return _make_bi_patch(th_v, ob_v)

    def _counting_proposer_explore(th_v: GlobalTheoryState, ob_v: WorldObservation, dg_v: Any, bk_v: Any = None) -> list[TheoryPatch]:
        proposer_calls["explore"] += 1
        return _make_bi_patch(th_v, ob_v)

    setattr(_counting_proposer_verify, "replay_callback_id", "u321_cnt_verify")
    setattr(_counting_proposer_explore, "replay_callback_id", "u321_cnt_explore")

    # Exact `do(pi)` intervention: IDENTICAL `H_0`, IDENTICAL `obs_shared`, IDENTICAL proposer & budgets!
    th_v = GlobalTheoryState()
    th_v.lineage_id = "u321_bi"
    th_v.generation_index = 1
    th_e = th_v.clone(purpose="isolated_branch")

    eng_v = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_counting_proposer_verify,
    )
    pg_v = PolicyGuidedRevisionEngine(eng_v, mode="learned", learned_policy=pol0, guided_family_budget=2)
    rep_v = pg_v.hegel_step(th_v, obs_shared)

    eng_e = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE,
        concept_evolution_enabled=True,
        external_proposer=_counting_proposer_explore,
    )
    pg_e = PolicyGuidedRevisionEngine(eng_e, mode="learned", learned_policy=pol_explore, guided_family_budget=2)
    rep_e = pg_e.hegel_step(th_e, obs_shared)

    assert len(rep_v.decision_transitions) == 1
    dt_v = rep_v.decision_transitions[0]
    assert len(dt_v["executed_feature_vector"]) == len(U3_POLICY_FEATURE_NAMES)
    assert dt_v["selected_meta_action"] == "VerifyOrReuse"
    assert proposer_calls["verify"] == 0  # `VerifyOrReuse` stopped cleanly without invoking external proposer!
    assert len(th_v.active_concept_index()) == 0

    assert len(rep_e.decision_transitions) == 1
    dt_e = rep_e.decision_transitions[0]
    assert dt_e["selected_meta_action"] == "ExploreStructure"
    assert proposer_calls["explore"] == 1
    assert "c_bi_01" in th_e.active_concept_index()  # `do(pi_explore) -> H` minted shared concept on SAME obs!
    assert th_e.theory_sha256() != th_v.theory_sha256()

    # Verify `dt_v["executed_feature_vector"]` matches exact post-intake 37-D feature extraction
    th_post_intake = GlobalTheoryState()
    th_post_intake.lineage_id = "u321_bi"
    th_post_intake.generation_index = 1
    obs_b = th_post_intake.append_observation(obs_shared).observation
    pred_b = th_post_intake.predict_observation_detailed(obs_b)
    diag_b = ContradictionEngine.diagnose(th_post_intake, obs_b, prediction=pred_b)
    blk_b = DynamicRevisionBlanket.discover_blanket(th_post_intake, obs_b, explanation_path=diag_b.explanation_path, diagnosis=diag_b)
    expected_u3_vec = extract_policy_state_features(
        th_post_intake, obs_b, diag_b, blk_b, feature_names=U3_POLICY_FEATURE_NAMES
    )
    np.testing.assert_allclose(dt_v["executed_feature_vector"], expected_u3_vec, atol=1e-12)

    # `H -> pi` coupling: running `obs_mm2` on `th_e` (`H^+` with minted concept) vs concept-free `H^-` updates `pol0` differently!
    xg2 = np.linspace(0.5, 8.0, 18).reshape(-1, 1)
    obs_mm2 = _make_obs("ev_bi2", "dom_bi_2", ("u",), xg2, 2.5 * (xg2[:, 0] / (1.0 + 0.08 * xg2[:, 0])), step_index=1, tolerance=0.04)
    h_plus = th_e.clone(purpose="isolated_branch")
    h_minus = th_e.clone_without_concepts(set(th_e.active_concept_index().keys()), allow_rediscovery=False)

    pg_plus = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=True),
        mode="learned",
        learned_policy=pol0,
    )
    rep_plus = pg_plus.hegel_step(h_plus, obs_mm2)

    pg_minus = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE, concept_evolution_enabled=False),
        mode="learned",
        learned_policy=pol0,
    )
    rep_minus = pg_minus.hegel_step(h_minus, obs_mm2)

    pol_from_h_plus = update_policy_from_generation_trajectories(
        pol0,
        [[{"step_report": {"chosen_action": rep_plus.chosen_action, "decision_transitions": rep_plus.decision_transitions}}]],
    )
    pol_from_h_minus = update_policy_from_generation_trajectories(
        pol0,
        [[{"step_report": {"chosen_action": rep_minus.chosen_action, "decision_transitions": rep_minus.decision_transitions}}]],
    )
    assert pol_from_h_plus.policy_digest() != pol_from_h_minus.policy_digest()


@pytest.fixture
def u322_query_case(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_u3_recursive_coevolution as u3

    spec = u3.build_lineage("zero_token", 2)
    eager = u3.TrackA.initial_policy()
    selective = u3.TrackA.clone_policy(eager)
    eager.query_trigger_threshold = 0.10
    selective.query_trigger_threshold = 3.50
    return u3, spec, eager, selective


def test_r9_p1_03_failed_calibration_query_breaks_cost_tie(u322_query_case) -> None:
    u3, spec, eager, selective = u322_query_case
    theory = u3.TrackA.new_state(spec.lineage_id, 1)
    requested = []

    def short_oracle(domain, features, rows, is_interventional, intervened_var):
        requested.append(len(rows))
        return []

    attempted, abstained = [
        u3.decision_calibration_utility(
            theory, policy, spec.promotion_pi[1], calibration_oracle=short_oracle, strict_engine_errors=True,
        )
        for policy in (eager, selective)
    ]
    assert requested == [3]
    assert attempted["utility"] == abstained["utility"]
    for result in (attempted, abstained):
        decisions = [d for task in result["per_task_decisions"].values() for d in task]
        assert sum(d["query_attempted"] for d in decisions) == result["queries_attempted"]
        for d in decisions:
            if d["query_attempted"]:
                assert d["query_authorized"] and d["post_disagreement_meta_action"] == "AcquireObservation"
    assert [attempted[k] for k in ("queries_attempted", "queries_issued", "queries_failed", "query_rows_requested")] == [1, 0, 1, 3]
    assert [abstained[k] for k in ("queries_attempted", "queries_issued", "queries_failed", "query_rows_requested")] == [0, 0, 0, 0]
    assert attempted["verification_cost"] + attempted["candidate_eval_cost"] == abstained["decision_cost"] == 25
    assert attempted["decision_cost"] == 28


def test_u322_p1_15_promotion_pi_isolated_from_prior_failed_explore_query_and_uses_remaining_budget(
    u322_query_case, monkeypatch: pytest.MonkeyPatch,
) -> None:
    u3, spec, eager, selective = u322_query_case
    theory = u3.TrackA.new_state(spec.lineage_id, 1)
    failed = {"request_id": "failed_g0", "evidence_id": "other", "step_index": 0,
              "generation_index": 0, "status": "failed", "requested_rows": 3}

    def calibrate():
        results = [
            u3.decision_calibration_utility(
                theory, policy, spec.promotion_pi[1], calibration_oracle=spec.promotion_pi_oracle,
                strict_engine_errors=True,
            )
            for policy in (eager, selective)
        ]
        assert all(r["status"] == "ok" for r in results)
        assert results[1]["utility"] - results[0]["utility"] > u3.PROMOTION_DELTA
        return [(r["utility"], r["decision_cost"], r["queries_issued"]) for r in results]

    reference = calibrate()
    assert reference == [(0.331255, 32, 1), (0.378178, 25, 0)]
    theory.active_query_ledger["failed_g0"] = dict(failed)
    original_step = PolicyGuidedRevisionEngine.hegel_step

    def check_calibration_clone(wrapper, clone, obs):
        assert clone is not theory and clone.active_query_ledger["failed_g0"] == failed
        assert wrapper.engine.active_query_ledger_baseline_ids == {"failed_g0"}
        return original_step(wrapper, clone, obs)

    monkeypatch.setattr(PolicyGuidedRevisionEngine, "hegel_step", check_calibration_clone)
    assert calibrate() == reference
    assert theory.active_query_ledger == {"failed_g0": failed}

    isolated = DialecticalRevisionEngine(active_query_ledger_baseline_ids=("failed_g0",))
    assert isolated.effective_active_queries_used(theory) == isolated.effective_active_query_rows_used(theory) == 0
    wrapped = PolicyGuidedRevisionEngine(isolated, mode="learned", learned_policy=eager)
    for engine in (isolated, wrapped):
        assert extract_engine_replay_config(engine)["extra_config"]["active_query_ledger_baseline_ids"] == ["failed_g0"]
    assert wrapped.export_decision_context(theory)["active_queries_used"] == 0
    default_engine = DialecticalRevisionEngine()
    default_config = extract_engine_replay_config(default_engine)
    assert default_config["extra_config"] == {}
    default_engine.replay_extra_config = None
    assert extract_engine_replay_config(default_engine) == default_config

    # Outside calibration, the old failure consumes a lineage attempt but the next generation is funded.
    engine = DialecticalRevisionEngine(
        active_query_oracle=spec.oracle, active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=1, max_active_queries_per_generation=1, max_active_queries_per_lineage=2,
    )
    obs = theory.append_observation(spec.explore[0][0]).observation
    diagnosis = ContradictionEngine.diagnose(theory, obs)
    assert engine.effective_active_queries_used(theory) == engine.max_active_queries
    budget_checks = []
    remaining = engine.remaining_active_query_budget

    def record_remaining(state, observation):
        budget = remaining(state, observation)
        budget_checks.append((observation.evidence_id, budget))
        return budget

    monkeypatch.setattr(engine, "remaining_active_query_budget", record_remaining)
    engine._propose_local_refit(theory, obs, [])
    engine._propose_local_expressions(theory, obs, diagnosis)
    assert budget_checks == [(obs.evidence_id, 1), (obs.evidence_id, 1)]


def test_u33_post_disagreement_policy_authorizes_oracle_before_reservation(u322_query_case, monkeypatch):
    u3, spec, eager, selective = u322_query_case
    obs = spec.explore[0][0]
    measurements = []
    candidates = []
    for policy, final_choice, exhaust, reason in (
        (eager, "AcquireObservation", False, None),
        (eager, "VerifyOrReuse", False, "policy_declined_post_disagreement"),
        (eager, "ExploreStructure", False, "policy_declined_post_disagreement"),
        (selective, "AcquireObservation", False, "below_learned_threshold"),
        (eager, "AcquireObservation", True, "budget_exhausted"),
    ):
        theory = u3.TrackA.new_state(spec.lineage_id, 0)
        oracle_calls = []

        def oracle(*args):
            oracle_calls.append(args)
            assert len(theory.active_query_ledger) == 1
            assert next(iter(theory.active_query_ledger.values()))["status"] == "reserved"
            return spec.oracle(*args)

        wrapper = u3.make_engine(
            policy, oracle=oracle, external_proposer=None,
            concept_proposal_mode="deterministic_grammar", max_active_queries=1,
        )
        select = wrapper.select_next_epistemic_action
        decisions = []

        def choose(*args, **kwargs):
            decision = select(*args, **kwargs)
            measured = kwargs.get("estimated_normalized_disagreement")
            decisions.append((measured, dict(kwargs["remaining_budgets"])))
            return {**decision, "selected_meta_action": "VerifyOrReuse" if measured is None else final_choice}

        monkeypatch.setattr(wrapper, "select_next_epistemic_action", choose)
        compare = wrapper.engine._maybe_disambiguate_tied_candidates

        def compare_fixed(state, observation, passing, **kwargs):
            candidates.append([wrapper.engine._proposal_structure(p) for p in passing])
            if exhaust:
                # Exhaust the allowance after identical candidate searches, before final authorization.
                wrapper.engine.max_active_queries = 0
            return compare(state, observation, passing, **kwargs)

        monkeypatch.setattr(wrapper.engine, "_maybe_disambiguate_tied_candidates", compare_fixed)
        report = wrapper.hegel_step(theory, obs)
        pre = report.decision_transitions[0]
        [(real_disagreement, final_budget)] = [d for d in decisions if d[0] is not None]
        measurements.append(real_disagreement)
        assert real_disagreement > 0
        assert pre["normalized_pre_disagreement"] == pytest.approx(real_disagreement, abs=1e-6)
        assert pre["presearch_intent"] == pre["policy_selected_meta_action"] == "VerifyOrReuse"
        assert pre["post_disagreement_meta_action"] == final_choice
        assert pre["query_authorized"] is pre["query_attempted"] is (reason is None)
        assert pre["query_rejection_reason"] == reason
        assert len(oracle_calls) == len(theory.active_query_ledger) == int(reason is None)
        assert report.active_queries_issued == int(reason is None)
        assert decisions[0][1]["remaining_structural_proposals"] > 1
        assert final_budget["remaining_candidate_evals"] < decisions[0][1]["remaining_candidate_evals"]
        assert final_budget["remaining_structural_proposals"] <= final_budget["remaining_candidate_evals"]
        assert final_budget["remaining_active_queries"] == int(not exhaust)
    assert all(group == candidates[0] for group in candidates)
    assert len(set(measurements)) == 1


def test_u322_p1_16_pre_and_post_query_decisions_preserved_and_do_pi_counts_query_divergence(u322_query_case) -> None:
    u3, spec, eager, selective = u322_query_case
    theory = u3.TrackA.new_state(spec.lineage_id, 0)
    obs = spec.explore[0][0]
    assert obs.evidence_id == "u3z_02_obs_00"
    single_step = replace(spec, explore=[[obs], *spec.explore[1:]])
    ctx = u3.StreamContext()
    records = [
        u3.run_generation_explore(theory.clone(purpose="isolated_branch"), pol, single_step, 0, ctx, "11")[0][0]
        for pol in (eager, selective)
    ]
    queried, control = records
    assert [r["queries_used"] for r in records] == [1, 0]
    pre, post = queried["decision_transitions"]
    (control_pre,) = control["decision_transitions"]
    assert [p["decision_phase"] for p in (pre, post)] == ["pre_query", "post_query"]
    assert pre["selected_action"] == pre["selected_meta_action"] == "AcquireObservation"
    assert pre["policy_selected_meta_action"] == control_pre["policy_selected_meta_action"]
    assert pre["executed_feature_vector"] == control_pre["executed_feature_vector"]
    assert pre["eligible_actions"] == control_pre["eligible_actions"]
    assert pre["pre_state_digest"] == control_pre["pre_state_digest"]
    assert pre["executed_feature_vector"] != post["executed_feature_vector"]
    assert pre["budget_before"]["remaining_active_queries"] == 1
    assert post["budget_before"]["remaining_active_queries"] == 0
    assert pre["post_state_digest"] == post["pre_state_digest"]
    assert queried["post_state_digest"] == post["post_state_digest"]
    assert pre["acquired_evidence_ids"] == [f"{obs.evidence_id}_active_query"]
    assert post["acquired_evidence_ids"] == []
    assert [p["actual_action_cost"]["active_queries_issued"] for p in (pre, post)] == [1, 0]
    assert [p["actual_action_cost"]["active_query_attempts"] for p in (pre, post)] == [1, 0]
    assert post["selected_meta_action"] == post["policy_selected_meta_action"]
    assert post["selected_action"] == queried["effective_operation"]
    assert post["selected_action"] in U3_COEVOLUTION_OPERATOR_FAMILIES

    # Changing only the structural decision's context changes the fit of its executed operator.
    trained = update_policy_from_generation_trajectories(eager, [[queried]])
    swapped = {**post, "executed_feature_vector": pre["executed_feature_vector"]}
    wrong = update_policy_from_generation_trajectories(
        eager, [[{**queried, "decision_transitions": [pre, swapped]}]],
    )
    fam = post["selected_action"]
    assert trained.pass_weights[fam] != wrong.pass_weights[fam]

    swap = u3.matched_policy_swap_diagnostic(single_step, theory, eager, selective, generation_index=0, ctx=ctx)
    assert swap["status"] == "completed"
    assert swap["matched_state_policy_divergences"] == swap["matched_decision_opportunities"] == 1
    assert swap["post_divergence_branch_steps"] == 0


@pytest.mark.parametrize("failure", ["exception", "length_mismatch", "nonfinite"])
def test_u322b_p1_16_failed_query_attempt_trains_policy_and_counts_matched_divergence(
    u322_query_case, failure: str,
) -> None:
    u3, spec, eager, selective = u322_query_case
    obs = spec.explore[0][0]
    assert obs.evidence_id == "u3z_02_obs_00"

    def failing_oracle(domain, features, rows, is_interventional, intervened_var):
        if failure == "exception":
            raise RuntimeError("oracle unavailable")
        return [] if failure == "length_mismatch" else [float("nan")] * len(rows)

    single_step = replace(spec, oracle=failing_oracle, explore=[[obs], *spec.explore[1:]])
    initial = u3.TrackA.new_state(spec.lineage_id, 0)
    attempted = initial.clone(purpose="isolated_branch")
    abstained = initial.clone(purpose="isolated_branch")
    ctx = u3.StreamContext()
    (queried,), _ = u3.run_generation_explore(attempted, eager, single_step, 0, ctx, "11")
    (control,), _ = u3.run_generation_explore(abstained, selective, single_step, 0, ctx, "11")

    (attempt,) = attempted.active_query_ledger.values()
    assert attempt["status"] == f"failed_{failure}"
    assert not abstained.active_query_ledger
    (receipt,) = [e for e in attempted.verification_receipts.events if e["kind"] == "active_query_failed"]
    assert receipt["details"]["request_id"] == attempt["request_id"]
    assert (queried["queries_attempted"], control["queries_attempted"]) == (1, 0)
    assert queried["queries_used"] == control["queries_used"] == 0
    assert queried["acquired_evidence_ids"] == control["acquired_evidence_ids"] == []

    pre, post = queried["decision_transitions"]
    (control_pre,) = control["decision_transitions"]
    assert [p["decision_phase"] for p in (pre, post)] == ["pre_query", "post_query"]
    assert pre["selected_action"] == pre["selected_meta_action"] == "AcquireObservation"
    assert pre["outcome_status"] == "query_failed"
    for field in ("executed_feature_vector", "budget_before", "pre_state_digest"):
        assert pre[field] == control_pre[field]
    assert pre["budget_before"]["remaining_active_queries"] == 1
    assert post["budget_before"]["remaining_active_queries"] == 0
    assert post["selected_action"] == control_pre["selected_action"] == "LocalRefit"
    assert pre["acquired_evidence_ids"] == post["acquired_evidence_ids"] == []
    assert [p["actual_action_cost"]["active_query_attempts"] for p in (pre, post)] == [1, 0]
    assert [p["actual_action_cost"]["active_queries_issued"] for p in (pre, post)] == [0, 0]

    # The trainer fits query selection through its disagreement threshold.
    learned = update_policy_from_generation_trajectories(eager, [[queried]])
    helpful = {**queried, "decision_transitions": [{**pre, "query_helpful": True}, post]}
    learned_helpful = update_policy_from_generation_trajectories(eager, [[helpful]])
    assert learned.query_trigger_threshold > learned_helpful.query_trigger_threshold > eager.query_trigger_threshold

    swap = u3.matched_policy_swap_diagnostic(single_step, initial, eager, selective, generation_index=0, ctx=ctx)
    assert swap["status"] == "completed"
    assert (swap["queries_attempted_evolved"], swap["queries_attempted_baseline"]) == (1, 0)
    assert swap["queries_evolved"] == swap["queries_baseline"] == 0
    assert swap["matched_decision_opportunities"] == swap["matched_state_policy_divergences"] == 1
    assert swap["post_divergence_branch_steps"] == 0
    assert swap["classification"] != "no_change"


# ============================================================================
# Stage U3.2.1b — Batch 005 Surgical Closure Regression Tests
# ============================================================================


def test_u321b_p0_02_wormhole_bound_target_refit_and_donor_guard_recertification() -> None:
    """`P0-02`: Bound target revision invalidates `v1` wormhole cert; donor guard checked on transported inputs."""
    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE)

    # 1. Bound target refit (`x -> 2x`, `v1 -> v2`) MUST invalidate `v1` wormhole certificate
    th = GlobalTheoryState()
    th.upsert_node(
        TheoryNode(
            node_id="n_src",
            domain="dom_src",
            layer_role="scoped_branch",
            claim="Donor linear",
            basis_terms=["u"],
            weights=[1.0],
            version=1,
        )
    )
    th.upsert_node(
        TheoryNode(
            node_id="n_tgt",
            domain="dom_tgt",
            layer_role="scoped_branch",
            claim="Target linear",
            basis_terms=["x"],
            weights=[1.0],
            version=1,
            metadata={"bound_wormhole_id": "wh_st"},
        )
    )
    rec0 = th.verification_receipts.record("wormhole_edge_reverified", wormhole_id="wh_st")
    th.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_st",
            source_node_id="n_src",
            source_node_version=1,
            target_node_id="n_tgt",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
            output_mapping={"scale": 1.0, "shift": 0.0},
            epistemic_status="validated",
            preservation_contract={"guarantees_valid": True, "requires_verification_receipt": True},
            verification_receipt_ids=[rec0],
        )
    )
    assert th.wormholes["wh_st"].has_certified_cross_domain_transport is True

    # Revise target to `2x` (`v2`) while keeping `bound_wormhole_id="wh_st"`
    th.upsert_node(
        TheoryNode(
            node_id="n_tgt",
            domain="dom_tgt",
            layer_role="scoped_branch",
            claim="Target refitted 2x",
            basis_terms=["x"],
            weights=[2.0],
            version=2,
            metadata={"bound_wormhole_id": "wh_st"},
        )
    )
    wh_after = th.wormholes["wh_st"]
    assert wh_after.epistemic_status == "stale_requires_reverify"
    assert wh_after.has_certified_cross_domain_transport is False
    assert list(wh_after.verification_receipt_ids) == []

    x_tgt = np.array([[1.0], [2.0], [3.0]], dtype=float)
    obs_tgt_2x = _make_obs("ev_tgt_2x", "dom_tgt", ("x",), x_tgt, 2.0 * x_tgt[:, 0], step_index=1, tolerance=0.05)
    th.append_observation(obs_tgt_2x)
    eng._recertify_stale_wormholes_with_independent_witnesses(th, evidence_id="ev_tgt_2x")
    assert th.wormholes["wh_st"].has_certified_cross_domain_transport is False

    # 2. Donor scope-guard tightening (`u > 10`) MUST block recertification on out-of-scope target inputs (`u = 1, 2`)
    th_g = GlobalTheoryState()
    th_g.upsert_node(
        TheoryNode(
            node_id="d_src",
            domain="dom_src",
            layer_role="scoped_branch",
            claim="Donor 3u",
            basis_terms=["u"],
            weights=[3.0],
            version=1,
        )
    )
    th_g.upsert_node(
        TheoryNode(
            node_id="d_tgt",
            domain="dom_tgt",
            layer_role="scoped_branch",
            claim="Target 3x",
            basis_terms=["x"],
            weights=[3.0],
            version=1,
        )
    )
    rec_g = th_g.verification_receipts.record("wormhole_edge_reverified", wormhole_id="wh_guard")
    th_g.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_guard",
            source_node_id="d_src",
            source_node_version=1,
            target_node_id="d_tgt",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"__r0": "x"}, "scales": {}, "shifts": {}},
            output_mapping={"scale": 1.0, "shift": 0.0},
            epistemic_status="validated",
            preservation_contract={"guarantees_valid": True, "requires_verification_receipt": True},
            verification_receipt_ids=[rec_g],
        )
    )
    x_low = np.array([[1.0], [2.0]], dtype=float)
    th_g.append_observation(_make_obs("ev_low", "dom_tgt", ("x",), x_low, 3.0 * x_low[:, 0], step_index=1, tolerance=0.05))

    # Tighten donor `scope_guard` to `u > 10.0` (`v2`)
    th_g.upsert_node(
        replace(
            th_g.nodes["d_src"],
            version=2,
            scope_guard=[{"field": "u", "op": ">", "value": 10.0}],
        )
    )
    assert th_g.wormholes["wh_guard"].epistemic_status == "stale_requires_reverify"
    eng._recertify_stale_wormholes_with_independent_witnesses(th_g, evidence_id="ev_low")
    assert th_g.wormholes["wh_guard"].has_certified_cross_domain_transport is False

    # Restricting edge `applicability_guard` to `x > 10.0` with in-scope witness `x = [12, 15]` recertifies cleanly
    th_g.wormholes["wh_guard"] = replace(
        th_g.wormholes["wh_guard"],
        applicability_guard=({"field": "x", "op": ">", "value": 10.0},),
    )
    x_hi = np.array([[12.0], [15.0]], dtype=float)
    th_g.append_observation(_make_obs("ev_hi", "dom_tgt", ("x",), x_hi, 3.0 * x_hi[:, 0], step_index=2, tolerance=0.05))
    eng._recertify_stale_wormholes_with_independent_witnesses(th_g, evidence_id="ev_hi")
    assert th_g.wormholes["wh_guard"].has_certified_cross_domain_transport is True


def test_u321b_p0_03_live_policy_mutation_changes_policy_and_checkpoint_digests() -> None:
    """`P0-03`: Live in-memory policy mutations immediately change `policy_digest()` and `full_checkpoint_digest(H, pi)`."""
    th = GlobalTheoryState()
    th.lineage_id = "u321b_p003"
    th.generation_index = 1
    pol = update_policy_from_generation_trajectories(None, [])
    assert len(pol.weights_sha256) == 64

    dig_pol_0 = pol.policy_digest()
    dig_ckpt_0 = th.full_checkpoint_digest(pol)

    # Mutate live weight WITHOUT clearing `pol.weights_sha256`
    pol.pass_weights["LocalRefit"][0] += 0.25
    dig_pol_1 = pol.policy_digest()
    dig_ckpt_1 = th.full_checkpoint_digest(pol)
    assert dig_pol_1 != dig_pol_0
    assert dig_ckpt_1 != dig_ckpt_0

    # Sub-10-decimal IEEE-754 perturbation also changes `full_checkpoint_digest(H, pi)` via `policy_live_state`
    pol.pass_weights["LocalRefit"][0] += 1e-13
    assert th.full_checkpoint_digest(pol) != dig_ckpt_1


def test_u321c_p1_02_legacy_shared_equal_alias_mdl_invariant() -> None:
    theory = GlobalTheoryState()
    concept = ConceptContract(
        concept_id="c_sh", version=1, input_roles=("u0",), body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",), parameter_values={"p0": 1.0}, parameter_scopes={"p0": "shared"},
        epistemic_status="transfer_validated",
    )
    theory.register_concept_node(concept)
    theory.upsert_node(TheoryNode(
        node_id="law", domain="d", layer_role="mid_mechanism", claim="Shared law",
        basis_terms=["c_sh(x)"], weights=[1.0], metadata={"bound_concept_versions": {"c_sh": 1}},
    ))
    rows = np.array([[1.0], [2.0]])
    expected, _, _ = theory.predict_rows("d", ("x",), rows)
    np.testing.assert_allclose(expected, [0.5, 2.0 / 3.0])
    assert theory.canonical_graph_mdl_bits() == 15.25

    metadata = theory.nodes["law"].metadata
    metadata["concept_param_bindings"] = {"c_sh": {"p0": 1.0}}
    prediction, _, _ = theory.predict_rows("d", ("x",), rows)
    np.testing.assert_array_equal(prediction, expected)
    assert theory.canonical_graph_mdl_bits() == 15.25
    metadata["concept_param_bindings"]["c_sh"]["p0"] += 5e-13
    assert theory.canonical_graph_mdl_bits() == 15.25
    metadata["concept_param_bindings"]["c_sh"]["p0"] = 1.5
    with pytest.raises(ValueError, match="Shared parameter c_sh.p0"):
        theory.execution_context(domain="d", node_id="law")
    del metadata["concept_param_bindings"]

    for key in ("instance_param_bindings", "domain_param_bindings"):
        metadata[key] = {"c_sh": {"p0": 1.0}}
        assert theory.canonical_graph_mdl_bits() == 15.25
        del metadata[key]


def test_u321b_p1_02_shared_scope_ownership_shadow_mdl_and_gauge_restore() -> None:
    """`P1-02`: Shared-scope ownership enforced; instance overrides never shadowed in MDL; scale-free gauge rejected on restore."""
    # 1. Shared-scope parameter cannot be bound in `instance_param_bindings`, `domain_param_bindings`, or divergent branch bindings
    th_sh = GlobalTheoryState()
    c_sh = ConceptContract(
        concept_id="c_sh",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (p0 + u0)",
        parameter_names=("p0",),
        parameter_values={"p0": 1.0},
        parameter_scopes={"p0": "shared"},
        epistemic_status="transfer_validated",
    )
    th_sh.register_concept_node(c_sh)
    th_sh.upsert_node(
        TheoryNode(
            node_id="b_lo",
            domain="dom_s",
            layer_role="scoped_branch",
            claim="Lo",
            basis_terms=["c_sh(x)"],
            weights=[2.0],
            scope_guard=[{"field": "x", "op": "<=", "value": 2.0}],
            metadata={"concept_param_bindings": {"c_sh": {"p0": 1.0}}, "bound_concept_versions": {"c_sh": 1}},
        )
    )
    th_sh.upsert_node(
        TheoryNode(
            node_id="b_hi",
            domain="dom_s",
            layer_role="scoped_branch",
            claim="Hi",
            basis_terms=["c_sh(x)"],
            weights=[2.0],
            scope_guard=[{"field": "x", "op": ">", "value": 2.0}],
            metadata={"concept_param_bindings": {"c_sh": {"p0": 2.0}}, "bound_concept_versions": {"c_sh": 1}},
        )
    )
    with pytest.raises(ValueError, match="Shared parameter c_sh.p0"):
        th_sh.execution_context(domain="dom_s")
    with pytest.raises(ValueError, match="Shared parameter c_sh.p0"):
        th_sh.execution_context(domain="dom_s", node_id="b_lo")

    th_sh_inst = GlobalTheoryState()
    th_sh_inst.register_concept_node(c_sh)
    th_sh_inst.upsert_node(
        TheoryNode(
            node_id="b_inst",
            domain="dom_s",
            layer_role="scoped_branch",
            claim="Inst illegal",
            basis_terms=["c_sh(x)"],
            weights=[2.0],
            metadata={"instance_param_bindings": {"c_sh": {"p0": 1.0}}, "bound_concept_versions": {"c_sh": 1}},
        )
    )
    with pytest.raises(ValueError, match="Shared parameter c_sh.p0"):
        th_sh_inst.execution_context(domain="dom_s", node_id="b_inst")

    # 2. Shadow MDL accounting: decoy `domain_param_bindings` NEVER discounts active `instance_param_bindings`
    c_inst = replace(c_sh, concept_id="c_inst", parameter_scopes={"p0": "instance"})
    th_clean = GlobalTheoryState()
    th_clean.register_concept_node(c_inst)
    for nid_k, op_k, val_k in (("n_1", "<=", 2.345), ("n_2", ">", 6.789)):
        th_clean.upsert_node(
            TheoryNode(
                node_id=nid_k,
                domain="dom_i",
                layer_role="scoped_branch",
                claim=nid_k,
                basis_terms=["c_inst(x)"],
                weights=[2.0],
                scope_guard=[{"field": "x", "op": op_k, "value": 2.0}],
                metadata={"instance_param_bindings": {"c_inst": {"p0": val_k}}, "bound_concept_versions": {"c_inst": 1}},
            )
        )
    mdl_clean = th_clean.canonical_graph_mdl_bits()

    th_shadow = th_clean.clone(purpose="isolated_branch")
    for nid_k in ("n_1", "n_2"):
        th_shadow.nodes[nid_k].metadata["domain_param_bindings"] = {"c_inst": {"p0": 1.0}}
    mdl_shadow = th_shadow.canonical_graph_mdl_bits()
    assert mdl_shadow >= mdl_clean
    assert th_shadow.nodes["n_1"].mdl_bits() >= th_clean.nodes["n_1"].mdl_bits()

    # 3. `ConceptContract.from_dict` and `GlobalTheoryState.from_dict` reject `reference_gauge` on scale-free `body_ir`
    bad_cc_dict = c_sh.to_dict()
    bad_cc_dict["reference_gauge"] = build_reference_gauge("dom_a")
    with pytest.raises(ValueError, match="without a free multiplicative scale parameter"):
        ConceptContract.from_dict(bad_cc_dict)

    raw_state = th_clean.to_dict()
    raw_state["nodes"]["concept:c_inst"]["metadata"]["concept_contract"]["reference_gauge"] = build_reference_gauge("dom_i")
    with pytest.raises(ValueError, match="without a free multiplicative scale parameter"):
        GlobalTheoryState.from_dict(raw_state)


def test_u321b_p1_10_bwrap_clearenv_blocks_host_env_canary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`P1-10`: `bwrap` enforces `--clearenv` + minimal allowlist so `HEGEL_HOST_ENV_CANARY` never leaks into sandbox."""
    monkeypatch.setenv("HEGEL_HOST_ENV_CANARY", "secret123")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-host-secret-canary")
    monkeypatch.setenv("LANG", "C.UTF-8")

    sbox = tmp_path / "iso_sbox"
    sbox.mkdir()
    wrapper = BwrapCodexIsolationWrapper(sbox, codex_real_bin="/usr/bin/python3", discover_runtime=False)
    argv = wrapper.build_bwrap_argv(["/bin/true"])
    assert "--clearenv" in argv
    assert "secret123" not in argv

    probe_code = "import json, os; print(json.dumps(dict(os.environ)))"
    res = wrapper.run_inside_bwrap(
        ["/usr/bin/python3", "-I", "-c", probe_code],
        mount_codex_runtime=False,
    )
    assert res.returncode == 0, res.stderr
    inner_env = json.loads(res.stdout.strip())
    assert "HEGEL_HOST_ENV_CANARY" not in inner_env
    assert "OPENAI_API_KEY" not in inner_env
    allowed_inner = set(ALLOWED_BWRAP_PASSTHROUGH_ENV_KEYS) | {"PATH", "HOME", "TMPDIR", "PWD", "CODEX_HOME"}
    assert set(inner_env.keys()) <= allowed_inner

    # Also verify routed launcher execution path blocks `HEGEL_HOST_ENV_CANARY` while staging `CODEX_HOME`
    account = tmp_path / "acct"
    account.mkdir()
    (account / "auth.json").write_text('{"ok": true}', encoding="utf-8")
    router = tmp_path / "router_canary.py"
    router.write_text(
        "import os, sys\n"
        f"os.environ['CODEX_HOME'] = {str(account)!r}\n"
        "launcher = os.environ['CODEX_REAL_BIN']\n"
        "os.execv(launcher, [launcher, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    cli = tmp_path / "cli_canary"
    cli.write_text(
        "#!/usr/bin/python3\n"
        "import json, os\n"
        "print(json.dumps({'canary': os.environ.get('HEGEL_HOST_ENV_CANARY'), 'codex_home': os.environ.get('CODEX_HOME')}))\n",
        encoding="utf-8",
    )
    cli.chmod(0o700)
    monkeypatch.setenv("HEGEL_CODEX_REAL_BIN", str(cli))
    monkeypatch.setenv("HEGEL_CODEX_ROUTER_PY", str(router))
    routed_wrap = BwrapCodexIsolationWrapper(sbox, discover_runtime=False)
    with routed_wrap.routed_launcher_context() as (launcher_path, prefix):
        host_env = {**os.environ, "CODEX_REAL_BIN": str(launcher_path), "HEGEL_HOST_ENV_CANARY": "secret123"}
        proc = subprocess.run(prefix, capture_output=True, text=True, env=host_env, timeout=20, check=False)
    assert proc.returncode == 0, proc.stderr
    routed_out = json.loads(proc.stdout.strip())
    assert routed_out["canary"] is None
    assert routed_out["codex_home"] == "/run/hegel-codex-profile"


def test_u321c_p2_01_distinct_deltas_with_identical_cost_payload_both_retained() -> None:
    before = GlobalTheoryState()
    after_first = before.clone(purpose="isolated_branch")
    after_first.verification_receipts.record("candidate_evaluated")
    after_second = after_first.clone(purpose="isolated_branch")
    after_second.verification_receipts.record("candidate_evaluated")
    first = collect_public_evidence_delta(before, after_first)
    second = collect_public_evidence_delta(after_first, after_second)
    assert first["delta_id"] != second["delta_id"]
    assert first["cost_summary"] == second["cost_summary"]

    retained = GlobalTheoryState()
    cost = {"llm_calls": 1, "scope1_v2_known_tenths": 122}
    for delta in (first, second):
        retained.retain_with_new_evidence(actual_delta=delta, cost_records=[cost])
        digest = retained.full_checkpoint_digest()
        retained.retain_with_new_evidence(actual_delta=delta, cost_records=[cost])
        assert retained.full_checkpoint_digest() == digest

    receipts = [
        event["details"]["details"] for event in retained.verification_receipts.events
        if event["kind"] == "retained_cost_record"
    ]
    assert receipts == [
        {**payload, "delta_id": delta["delta_id"]}
        for delta in (first, second) for payload in (cost, delta["cost_summary"])
    ]

    # Old checkpoints tagged only the closing cost summary of each retention.
    legacy = GlobalTheoryState()
    unrelated = {"llm_calls": 3}
    legacy.retain_with_new_evidence(cost_records=[unrelated])
    legacy.retain_with_new_evidence(actual_delta=first, cost_records=[cost])
    serialized = legacy.to_dict()
    explicit_cost = serialized["verification_receipts"]["events"][1]["details"]["details"]
    assert explicit_cost.pop("delta_id") == first["delta_id"]
    legacy_checkpoint = GlobalTheoryState.from_dict(serialized).export_generation_checkpoint()
    restored, _ = GlobalTheoryState.restore_generation_checkpoint(legacy_checkpoint)
    restored.retain_with_new_evidence(actual_delta=first, cost_records=[cost])
    assert restored.export_generation_checkpoint() == legacy_checkpoint
    restored.retain_with_new_evidence(actual_delta=first, cost_records=[unrelated])
    restored.retain_with_new_evidence(actual_delta=second, cost_records=[cost])
    added = restored.verification_receipts.events[3:]
    assert [ev["details"]["details"] for ev in added] == [
        {**unrelated, "delta_id": first["delta_id"]},
        {**cost, "delta_id": second["delta_id"]},
        {**second["cost_summary"], "delta_id": second["delta_id"]},
    ]


def test_u321b_p2_01_02_idempotent_delta_retention_and_unhashable_override() -> None:
    """`P2-01` & `P2-02`: Duplicate delta retention is idempotent; unhashable callable override exports cleanly."""
    # 1. `P2-01`: Applying identical `actual_delta` twice does not duplicate retained cost receipts or history
    th_before = GlobalTheoryState()
    th_after = th_before.clone(purpose="isolated_branch")
    obs_new = _make_obs(
        "ev_p201",
        "dom_p2",
        ("x",),
        np.array([[1.0], [2.0]], dtype=float),
        np.array([2.0, 4.0], dtype=float),
        step_index=1,
        tolerance=0.05,
    )
    th_after.append_observation(obs_new)
    th_after.verification_receipts.record("candidate_evaluated", evidence_id="ev_p201", candidate_id="cand_1")
    th_after.active_query_ledger["q_1"] = {"attempts": 1, "rows_acquired": 2, "generation_index": 1}

    delta = collect_public_evidence_delta(th_before, th_after)
    assert len(delta["delta_id"]) == 64

    th_target = GlobalTheoryState()
    th_target.retain_with_new_evidence(actual_delta=delta, failed_receipts=[{"failed_id": "fp_1"}])
    counts_1 = th_target.verification_receipts.counts()
    hist_len_1 = len(th_target.revision_history)
    dig_1 = th_target.full_checkpoint_digest()
    assert counts_1.get("retained_cost_record", 0) == 1
    assert counts_1.get("retained_failed_promotion", 0) == 1

    # Re-applying the exact same delta + failed receipt is a strict no-op on receipts and history
    th_target = retain_with_new_evidence(th_target, actual_delta=delta, failed_receipts=[{"failed_id": "fp_1"}])
    assert th_target.verification_receipts.counts() == counts_1
    assert len(th_target.revision_history) == hist_len_1
    assert th_target.full_checkpoint_digest() == dig_1

    # 2. `P2-02`: Unhashable callable override (`__hash__ is None`) fails closed without `TypeError`
    @dataclass(eq=True)
    class _UnhashableProposerOverride:
        tag: str = "custom"

        def __call__(self, *args: Any, **kwargs: Any) -> list[Any]:
            return []

    assert _UnhashableProposerOverride.__hash__ is None
    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE)
    eng._propose_local_refit = _UnhashableProposerOverride(tag="unhashable_hook")  # type: ignore[method-assign]
    cfg = extract_engine_replay_config(eng)
    assert cfg["config_supported_for_exact_replay"] is False
    assert "unregistered_engine_method_override:_propose_local_refit" in cfg["unsupported_config_reason"]


def test_u321d_p0_08_near_constant_concept_lstsq_and_saturation_overflow_no_warning() -> None:
    """`P0-08`: Near-constant design uses exact `lstsq` SVD and saturation grid handles `8e307..1e308` without warnings."""
    from hegel_machine.cognition.m11_dialectical_engine import _fit_saturation_basis

    eng = DialecticalRevisionEngine(arm="FullHegel", epistemic_scoring_mode=UNIFIED_NLL_MDL_MODE)
    xs = np.linspace(1.0 - 0.00015, 1.0 + 0.00015, 12)
    k_true = 1.7
    ys = 2.5 * (xs / (1.0 + k_true * xs)) + 3.25
    obs = WorldObservation(
        evidence_id="p0_08_near_const",
        domain="dom_p0_08",
        step_index=0,
        feature_names=("x",),
        x_rows=tuple((float(v),) for v in xs),
        y_values=tuple(float(v) for v in ys),
        tolerance=1e-4,
    )
    fit = eng._fit_concept_template_on_batches(
        input_roles=("x",),
        body_ir="x / (1.0 + k * x)",
        param_names=("k",),
        param_bounds={"k": (0.05, 20.0)},
        param_seeds={"k": 1.0},
        perm=("x",),
        batches=[obs],
        allow_input_scale_slot0=False,
        allow_output_shift=True,
    )
    assert fit is not None
    mr, max_rmse, _, _, _, _ = fit
    assert mr < 0.25, f"Near-constant concept projection lost precision: max_ratio={mr}, max_rmse={max_rmse}"

    # Finite extreme inputs near float64 overflow MUST NOT trigger RuntimeWarning under `-W error`
    huge_xs = np.linspace(8e307, 1e308, 8)
    huge_obs = WorldObservation(
        evidence_id="p0_08_huge",
        domain="dom_p0_08_huge",
        step_index=0,
        feature_names=("x",),
        x_rows=tuple((float(v),) for v in huge_xs),
        y_values=tuple(float(1.0) for _ in huge_xs),
        tolerance=0.1,
    )
    terms, weights, ratio = _fit_saturation_basis([huge_obs], "x", use_abs=True)
    assert len(terms) == 1 and len(weights) == 1
    assert np.isfinite(ratio)

    # Extreme finite targets (`y=1e308` weighting overflow & `y=+-1e200` residual-squaring overflow) MUST NOT warn under `-W error`
    for eid, y_vals in (
        ("p0_08_huge_y1e308", tuple(1e308 for _ in huge_xs)),
        ("p0_08_huge_y200", tuple(1e200 if i % 2 == 0 else -1e200 for i in range(len(huge_xs)))),
    ):
        ext_obs = WorldObservation(
            evidence_id=eid,
            domain="dom_p0_08_huge",
            step_index=0,
            feature_names=("x",),
            x_rows=tuple((float(v),) for v in huge_xs),
            y_values=y_vals,
            tolerance=0.1,
        )
        t_ext, w_ext, r_ext = _fit_saturation_basis([ext_obs], "x", use_abs=True)
        assert len(t_ext) == 1 and len(w_ext) == 1
        assert isinstance(r_ext, float) and not np.isnan(r_ext)


def test_u321d_p1_12_13_14_perf_edge_parity() -> None:
    """`P1-12/13/14`: Strict JSON keys, object-ndarray isolation across clone, and strict NumPy subclass parity."""
    import warnings

    # P1-12: ConceptContract rejects NaN dict key and mixed str/int keys (matching json.dumps(sort_keys=True, allow_nan=False))
    with pytest.raises((ValueError, TypeError)):
        ConceptContract(
            concept_id="c_nan_key",
            version=1,
            input_roles=("x",),
            output_role="y",
            body_ir="x",
            metadata={float("nan"): 1.0},  # type: ignore[dict-item]
        )
    with pytest.raises(TypeError):
        ConceptContract(
            concept_id="c_mixed_keys",
            version=1,
            input_roles=("x",),
            output_role="y",
            body_ir="x",
            metadata={"a": 1, 2: "b"},  # type: ignore[dict-item]
        )

    # P1-13: Object-dtype ndarray inside node metadata is deeply isolated across clone(purpose="isolated_branch")
    th = GlobalTheoryState()
    nested = {"tag": "orig"}
    obj_arr = np.empty(1, dtype=object)
    obj_arr[0] = nested
    th.upsert_node(
        TheoryNode(
            node_id="n_obj",
            domain="dom_obj",
            layer_role="mid_mechanism",
            claim="obj",
            basis_terms=["x"],
            weights=[1.0],
            metadata={"arr": obj_arr},
        )
    )
    cloned = th.clone(purpose="isolated_branch")
    cloned.nodes["n_obj"].metadata["arr"][0]["tag"] = "mutated"
    assert th.nodes["n_obj"].metadata["arr"][0]["tag"] == "orig"

    # P1-14: Masked NaN is rejected under strict=True; np.matrix column converts to base ndarray elementwise
    masked = np.ma.array([1.0, float("nan"), 3.0], mask=[False, True, False], dtype=float)
    with pytest.raises(ValueError):
        evaluate_basis_term("x + 1.0", {"x": masked}, strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        col_mat = np.asmatrix([[2.0], [3.0]], dtype=float)
    res_mat = evaluate_basis_term("x * x", {"x": col_mat}, strict=True)
    assert type(res_mat) is np.ndarray
    assert np.allclose(res_mat, np.asarray([[4.0], [9.0]]))
