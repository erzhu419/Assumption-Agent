"""Stage U4 Track 1 — Core Contracts, Identifiability, Shared Regularized Fitter, Retrieval & Blanket Audit Tests.

Proves zero-token U4 core invariants (`04_neon_u4_triage_and_blueprint.md`):
  - Zero legacy digest/schema drift on `GlobalTheoryState`, `ConceptContract`, `SharedDependencyEvidence`,
    and `ParameterSupportSummary` (including clean `None` JSON serialization of non-finite `condition_number`).
  - `Z01` core: `fit_symbolic_regularized` + `fit_joint_shared_mechanism` produces `max_abs_diff == 0.0`
    between a `GlobalTheoryState` concept/node and a plain Python `dict` under identical candidates, priors,
    evidence, and bounds (including the `n=3, k=5, rank=3` regularized example & frozen-shape transfer).
  - `Z04` core: noise-tolerant history contract (`f(x)=x` with noisy `(1.0, 1.02)` at `tolerance=0.05` allows
    `f_new(x)=x` even though `MSE_old` rises `0 -> 0.0004`; genuinely destructive edit violating tolerance is
    rejected), plus revealed-regime vs temporal-drift separation (`scope_guard_for_time_window`, `is_temporal_drift_scoped`).
  - `Z05` core: `compute_selective_propagation_sets`, `verify_blanket_equivalence_with_full_reverify`, and
    `audit_blanket_with_fault_injection` (`100%` parity on valid selective shared update with unrelated domain B
    untouched; fault injection of `drop_dependency_edge`, `stale_certificate`, and `skip_cache_invalidation` is caught
    and sets `v_blanket_over_v_full = None`).
  - `Z06` core: `compute_aicc_safe` returns `("not_applicable", None)` when `n=3, k=2`; Schur complement marks
    `gamma` `"unidentified"` in `C_2(x, z) = C_1(x) * (1 + gamma * z)` with constant `z` (never inheriting `C_1`'s
    support!); scale/gauge ambiguity detected in `f_d(x) = a_d * theta * x` without anchor and resolved with anchor;
    duplicate rows de-duplicated.
  - `U4-B` core: `GlobalTheoryState.retrieve_executable_hypotheses` retrieves single-domain `scoped_branch` symbolic
    laws AND archived `limiting_case` laws across all 5 priority tiers with zero mutation to `H_t`.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hegel_machine.cognition import m11_os_isolation
from hegel_machine.cognition.m11_contracts import (
    ConceptContract,
    ConservativeExtensionCert,
    GeneralizedWormhole,
    ParameterSupportSummary,
    SharedDependencyEvidence,
    SymbolicMechanism,
    TheoryNode,
    U4_EPISTEMIC_TIERS,
    VALID_IN_SCOPE,
    WorldObservation,
    is_certificate_currently_valid,
)
from hegel_machine.cognition.m11_dialectical_engine import (
    CandidateProposal,
    DialecticalRevisionEngine,
    build_conservative_extension_certificate,
)
from hegel_machine.cognition.m11_revision_blanket import (
    _obligation_passes_retention,
    audit_blanket_with_fault_injection,
    compute_selective_propagation_sets,
    verify_blanket_equivalence_with_full_reverify,
)
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    analyze_parameter_identifiability,
    compute_aicc_safe,
    evaluate_basis_term,
    fit_joint_shared_mechanism,
    fit_symbolic_regularized,
    is_temporal_drift_scoped,
    scope_guard_for_time_window,
)
from hegel_machine.cognition.m12_replay_kernel import (
    U4_V4_OPTIONAL_KEYS,
    compute_replay_config_digest,
    extract_engine_replay_config,
    normalize_replay_execution_config,
)


def _obs(
    evidence_id: str,
    domain: str,
    feature_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    step_index: int = 0,
    tolerance: float = 0.05,
) -> WorldObservation:
    arr = np.asarray(x_mat, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return WorldObservation(
        evidence_id=evidence_id,
        step_index=step_index,
        domain=domain,
        feature_names=feature_names,
        x_rows=tuple(tuple(float(v) for v in row) for row in arr),
        y_values=tuple(float(v) for v in np.asarray(y_vec, dtype=float).reshape(-1)),
        tolerance=tolerance,
    )


# ============================================================================
# 1. U4 Contracts Serialization & Zero Legacy Drift
# ============================================================================


def test_u4_contracts_roundtrip_and_zero_legacy_drift() -> None:
    assert U4_EPISTEMIC_TIERS == ("local_verified", "transfer_supported", "active_shared")

    dep = SharedDependencyEvidence(
        dependency_id="concept:c_01",
        source_model_version=2,
        target_domain="d_04",
        supporting_observation_ids=("ev_01", "ev_03", "ev_01"),
        identified_parameter_directions=("p0",),
        validity_scope=({"field": "x0", "op": ">=", "value": 0.0},),
        remaining_ambiguity="partial_regime",
        epistemic_tier="transfer_supported",
    )
    assert dep.supporting_observation_ids == ("ev_01", "ev_03")
    dep_dict = dep.to_dict()
    json.dumps(dep_dict, sort_keys=True, allow_nan=False)
    assert SharedDependencyEvidence.from_dict(dep_dict) == dep

    with pytest.raises(ValueError):
        SharedDependencyEvidence(
            dependency_id="concept:c_01",
            source_model_version=1,
            target_domain="d_01",
            epistemic_tier="invalid_tier",
        )
    with pytest.raises(ValueError):
        SharedDependencyEvidence(
            dependency_id="concept:c_01",
            source_model_version=1,
            target_domain="d_01",
            remaining_ambiguity="guessing",
        )

    # Non-finite `condition_number` must serialize cleanly as `None` for strict JSON (`allow_nan=False`)
    summary_inf = ParameterSupportSummary(
        parameter_names=("theta", "eta"),
        identifiability_status={"theta": "unidentified", "eta": "regularized"},
        jacobian_rank=1,
        condition_number=float("inf"),
        schur_min_eigenvalue=0.0,
        schur_param_eigenvalues={"theta": 0.0, "eta": 0.0},
        gauge_anchor_domain="",
        gauge_ambiguity_detected=True,
        unique_support_rows=3,
        effective_dof=3,
        n_observations=3,
        aicc_status="not_applicable",
        aicc_value=None,
    )
    s_dict = summary_inf.to_dict()
    assert s_dict["condition_number"] is None
    json.dumps(s_dict, sort_keys=True, allow_nan=False)
    recovered = ParameterSupportSummary.from_dict(s_dict)
    assert math.isinf(recovered.condition_number)
    assert recovered == summary_inf

    with pytest.raises(ValueError):
        ParameterSupportSummary(
            n_observations=3,
            effective_dof=2,
            aicc_status="applicable",
            aicc_value=-5.0,
        )


# ============================================================================
# 2. Z01 Core: Tree-vs-Dict Exact Numerical Parity (`max_abs_diff == 0.0`)
# ============================================================================


def test_z01_tree_vs_dict_exact_zero_diff_regularized_n3_k5_rank3_and_joint() -> None:
    # Part A: Exact GPT-6 Pro counterexample (`n = 3, k = 5, rank(X) = 3`) with historical Ridge prior
    x_cal = np.array([[0.5], [1.2], [2.4]], dtype=float)
    basis_matrix = np.column_stack([np.ones(3), x_cal[:, 0], x_cal[:, 0] ** 2, x_cal[:, 0] ** 3, np.tanh(x_cal[:, 0])])
    assert np.linalg.matrix_rank(basis_matrix) == 3

    theta_hist = {"p0": 0.4, "p1": 1.8, "p2": -0.25, "p3": 0.05, "p4": 0.6}
    # Noisy 3-point target batch
    y_cal = np.array([1.62, 3.01, 4.18], dtype=float)
    x_probe = np.linspace(0.1, 3.5, 25).reshape(-1, 1)

    param_names = ("p0", "p1", "p2", "p3", "p4")
    param_bounds = {p: (-20.0, 20.0) for p in param_names}
    prior_prec_sqrt = {p: 1.75 for p in param_names}

    # Container 1: Hegel GlobalTheoryState (`ConceptContract` + `TheoryNode`)
    theory = GlobalTheoryState()
    c_poly = ConceptContract(
        concept_id="c_basis5",
        version=1,
        input_roles=("u0",),
        body_ir="p0 + p1 * u0 + p2 * (u0 ** 2) + p3 * (u0 ** 3) + p4 * tanh(u0)",
        parameter_names=param_names,
        parameter_values=dict(theta_hist),
        parameter_constraints=param_bounds,
        epistemic_status="active",
        scope_tier="global",
    )
    theory.register_concept_node(c_poly)
    ctx_hegel = theory.execution_context("d_target")
    c_from_tree = ctx_hegel["c_basis5"] if "c_basis5" in ctx_hegel else theory.active_concept_index()["c_basis5"]

    hegel_fit = fit_symbolic_regularized(
        expression="c_basis5(x0)",
        feature_names=("x0",),
        x_rows=x_cal,
        y_values=y_cal,
        param_names=param_names,
        param_bounds=c_from_tree.parameter_constraints,
        prior_mean=c_from_tree.parameter_values,
        prior_precision_sqrt=prior_prec_sqrt,
        noise_sigma=0.05,
        concept_registry=theory.active_concept_index(),
        shared_param_names=param_names,
    )
    assert hegel_fit["ok"] is True
    assert hegel_fit["support_summary"].n_observations == 3
    assert hegel_fit["support_summary"].jacobian_rank == 3
    assert hegel_fit["aicc_status"] == "not_applicable"
    assert hegel_fit["aicc_value"] is None

    # Commit fitted shared concept into GlobalTheoryState and predict via `theory.predict_rows`
    theory.register_concept_node(replace(c_poly, version=2, parameter_values=dict(hegel_fit["params"])))
    theory.upsert_node(
        TheoryNode(
            node_id="node_target",
            domain="d_target",
            layer_role="mid_mechanism",
            claim="c_basis5(x0)",
            basis_terms=["c_basis5(x0)"],
            weights=[1.0],
            metadata={"bound_concept_versions": {"c_basis5": 2}},
        )
    )
    pred_hegel, _, _ = theory.predict_rows("d_target", ("x0",), x_probe)

    # Container 2: Plain Python dict (`Strong Online_MemoryArchive` representation — ZERO Hegel objects!)
    plain_archive: dict[str, Any] = {
        "shared_models": {
            "m_basis5": {
                "expression": "p0 + p1 * x0 + p2 * (x0 ** 2) + p3 * (x0 ** 3) + p4 * tanh(x0)",
                "params": dict(theta_hist),
                "bounds": dict(param_bounds),
                "prior_precision_sqrt": dict(prior_prec_sqrt),
            }
        }
    }
    dict_entry = plain_archive["shared_models"]["m_basis5"]
    dict_fit = fit_symbolic_regularized(
        expression=dict_entry["expression"],
        feature_names=("x0",),
        x_rows=x_cal,
        y_values=y_cal,
        param_names=param_names,
        param_bounds=dict_entry["bounds"],
        prior_mean=dict_entry["params"],
        prior_precision_sqrt=dict_entry["prior_precision_sqrt"],
        noise_sigma=0.05,
        shared_param_names=param_names,
    )
    assert dict_fit["ok"] is True
    pred_dict = np.asarray(
        evaluate_basis_term(
            dict_entry["expression"],
            {"x0": x_probe[:, 0], **dict_fit["params"]},
            strict=True,
        ),
        dtype=float,
    )

    # Exact bit-for-bit IEEE-754 parity (`max_abs_diff == 0.0`)
    for pname in param_names:
        assert abs(hegel_fit["params"][pname] - dict_fit["params"][pname]) == 0.0
    assert float(np.max(np.abs(pred_hegel - pred_dict))) == 0.0

    # Part B: Joint multi-domain estimation -> sparse noisy target partial-pooling transfer (`max_abs_diff == 0.0`)
    x_d0 = np.linspace(0.2, 4.0, 12).reshape(-1, 1)
    x_d1 = np.linspace(0.3, 4.5, 12).reshape(-1, 1)
    y_d0 = 2.2 * (x_d0[:, 0] / (1.4 + x_d0[:, 0])) + 0.3
    y_d1 = 3.5 * (x_d1[:, 0] / (1.4 + x_d1[:, 0])) - 0.4

    th_joint = GlobalTheoryState()
    c_sat = ConceptContract(
        concept_id="c_sat",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (theta + u0)",
        parameter_names=("theta",),
        parameter_values={"theta": 1.0},
        parameter_constraints={"theta": (0.05, 20.0)},
        epistemic_status="active",
        scope_tier="global",
    )
    th_joint.register_concept_node(c_sat)
    obs_d0 = _obs("ev_d0", "d_00", ("x0",), x_d0, y_d0, tolerance=0.05)
    obs_d1 = _obs("ev_d1", "d_01", ("x0",), x_d1, y_d1, tolerance=0.05)
    th_joint.append_obligation(obs_d0)
    th_joint.append_obligation(obs_d1)

    joint_hegel = fit_joint_shared_mechanism(
        domain_datasets={"d_00": obs_d0, "d_01": obs_d1},
        expression_by_domain="a * c_sat(x0) + b",
        shared_params=("theta",),
        local_params_by_domain={"d_00": ("a", "b"), "d_01": ("a", "b")},
        param_bounds={"theta": (0.05, 20.0), "a": (-20.0, 20.0), "b": (-20.0, 20.0)},
        concept_registry=th_joint.active_concept_index(),
    )
    # Reversed domain insertion order in plain dict to simultaneously verify zero dict-order dependence
    joint_dict = fit_joint_shared_mechanism(
        domain_datasets={
            "d_01": {"feature_names": ("x0",), "x_rows": x_d1, "y_values": y_d1, "tolerance": 0.05},
            "d_00": {"feature_names": ("x0",), "x_rows": x_d0, "y_values": y_d0, "tolerance": 0.05},
        },
        expression_by_domain="a * (x0 / (theta + x0)) + b",
        shared_params=("theta",),
        local_params_by_domain={"d_01": ("a", "b"), "d_00": ("a", "b")},
        param_bounds={"theta": (0.05, 20.0), "a": (-20.0, 20.0), "b": (-20.0, 20.0)},
    )
    assert joint_hegel["ok"] and joint_dict["ok"]
    assert abs(joint_hegel["shared_params"]["theta"] - joint_dict["shared_params"]["theta"]) == 0.0
    assert float(np.max(np.abs(joint_hegel["prior_precision_sqrt"] - joint_dict["prior_precision_sqrt"]))) == 0.0

    # Sparse 3-point target transfer under learned `(theta_hat, L_inv)`
    x_sparse = np.array([[0.4], [1.5], [3.2]], dtype=float)
    y_sparse = np.array([0.85, 1.98, 2.71], dtype=float)

    th_joint.register_concept_node(replace(c_sat, version=2, parameter_values=dict(joint_hegel["shared_params"])))
    sparse_hegel = fit_symbolic_regularized(
        expression="a * c_sat(x0) + b",
        feature_names=("x0",),
        x_rows=x_sparse,
        y_values=y_sparse,
        param_names=("theta", "a", "b"),
        param_bounds={"theta": (0.05, 20.0), "a": (-20.0, 20.0), "b": (-20.0, 20.0)},
        prior_mean=joint_hegel["shared_params"],
        prior_precision_sqrt=joint_hegel["prior_precision_sqrt"],
        prior_param_names=("theta",),
        noise_sigma=0.05,
        concept_registry=th_joint.active_concept_index(),
        shared_param_names=("theta",),
    )
    sparse_dict = fit_symbolic_regularized(
        expression="a * (x0 / (theta + x0)) + b",
        feature_names=("x0",),
        x_rows=x_sparse,
        y_values=y_sparse,
        param_names=("theta", "a", "b"),
        param_bounds={"theta": (0.05, 20.0), "a": (-20.0, 20.0), "b": (-20.0, 20.0)},
        prior_mean=joint_dict["shared_params"],
        prior_precision_sqrt=joint_dict["prior_precision_sqrt"],
        prior_param_names=("theta",),
        noise_sigma=0.05,
        shared_param_names=("theta",),
    )
    th_joint.register_concept_node(replace(c_sat, version=3, parameter_values={"theta": sparse_hegel["params"]["theta"]}))
    th_joint.upsert_node(
        TheoryNode(
            node_id="node_d2",
            domain="d_02",
            layer_role="mid_mechanism",
            claim="a * c_sat(x0) + b",
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="a * c_sat(x0) + b",
                    linear_parameters=("a", "b"),
                    parameter_values={"a": sparse_hegel["params"]["a"], "b": sparse_hegel["params"]["b"]},
                ).to_dict(),
                "bound_concept_versions": {"c_sat": 3},
            },
        )
    )
    pred_sp_hegel, _, _ = th_joint.predict_rows("d_02", ("x0",), x_probe)
    pred_sp_dict = np.asarray(
        evaluate_basis_term(
            "a * (x0 / (theta + x0)) + b",
            {"x0": x_probe[:, 0], **sparse_dict["params"]},
            strict=True,
        ),
        dtype=float,
    )
    assert float(np.max(np.abs(pred_sp_hegel - pred_sp_dict))) == 0.0


# ============================================================================
# 3. Z04 Core: Noise-Tolerant History Contract & Temporal-Drift Scope Helpers
# ============================================================================


def test_z04_noise_tolerant_history_contract_and_temporal_drift_separation() -> None:
    theory = GlobalTheoryState()
    # Historical single noisy point `(1.0, 1.02)` with pre-specified `tolerance = 0.05`
    obs_old = _obs("ev_noisy_0", "d_lin", ("x0",), np.array([[1.0]]), np.array([1.02]), step_index=0, tolerance=0.05)
    node_old = TheoryNode(
        node_id="mech_lin",
        domain="d_lin",
        layer_role="mid_mechanism",
        claim="f_old(x0) = 1.02 * x0",
        basis_terms=["x0"],
        weights=[1.02],
        version=1,
    )
    theory.upsert_node(node_old)
    theory.append_obligation(obs_old)
    obl_old = theory.explain_obligation(obs_old, update_ledger=True)
    assert obl_old.ever_validated is True
    assert obl_old.residual_rmse == pytest.approx(0.0, abs=1e-12)

    # New clean high-leverage evidence reveals true law `f(x0) = 1.0 * x0`
    obs_new = _obs(
        "ev_clean_1",
        "d_lin",
        ("x0",),
        np.array([[4.0], [6.0], [8.0]]),
        np.array([4.0, 6.0, 8.0]),
        step_index=1,
        tolerance=0.05,
    )
    theory.append_obligation(obs_new)
    engine = DialecticalRevisionEngine()

    # Valid noise-tolerant candidate `f_new(x0) = 1.0 * x0`: MSE on `obs_old` increases `0 -> 0.0004` (`RMSE = 0.02 <= 0.05`)
    cand_good = theory.clone()
    cand_good.upsert_node(replace(node_old, weights=[1.0], version=2, claim="f_new(x0) = 1.0 * x0"))
    checked_old_good = cand_good.explain_obligation(obs_old, update_ledger=False)
    mse_old_before = obl_old.residual_rmse ** 2
    mse_old_after = checked_old_good.residual_rmse ** 2
    assert mse_old_before == pytest.approx(0.0, abs=1e-15)
    assert mse_old_after == pytest.approx(0.0004, abs=1e-12)
    assert _obligation_passes_retention(obl_old, checked_old_good) is True

    eval_good = engine.evaluate_candidate(
        theory,
        obs_new,
        CandidateProposal(action="LocalRefit", candidate_theory=cand_good, primary_node_id="mech_lin"),
    )
    assert eval_good.gate_passed is True

    # Genuinely destructive candidate `f_bad(x0) = 1.15 * x0` (`RMSE = 0.13 > 0.05` on `obs_old`) MUST be rejected
    cand_bad = theory.clone()
    cand_bad.upsert_node(replace(node_old, weights=[1.15], version=2, claim="f_bad(x0) = 1.15 * x0"))
    checked_old_bad = cand_bad.explain_obligation(obs_old, update_ledger=False)
    assert _obligation_passes_retention(obl_old, checked_old_bad) is False

    eval_bad = engine.evaluate_candidate(
        theory,
        obs_new,
        CandidateProposal(action="LocalRefit", candidate_theory=cand_bad, primary_node_id="mech_lin"),
    )
    assert eval_bad.gate_passed is False
    assert "historical_retention_violated" in eval_bad.gate_reason

    # Temporal parameter drift (`theta_t` over `ctx_t`) vs timeless revealed-regime scope
    guard_t0 = scope_guard_for_time_window("ctx_t", 0.0, 2.0)
    guard_t1 = scope_guard_for_time_window("ctx_t", 3.0, None)
    nd_drift_0 = TheoryNode(
        node_id="drift_early",
        domain="d_drift",
        layer_role="scoped_branch",
        claim="early epoch slope 2.0",
        basis_terms=["x0"],
        weights=[2.0],
        scope_guard=guard_t0,
        metadata={"require_scope_match": True},
    )
    nd_drift_1 = TheoryNode(
        node_id="drift_late",
        domain="d_drift",
        layer_role="scoped_branch",
        claim="late epoch slope 3.5",
        basis_terms=["x0"],
        weights=[3.5],
        scope_guard=guard_t1,
        metadata={"require_scope_match": True},
    )
    nd_revealed = TheoryNode(
        node_id="revealed_regime",
        domain="d_drift",
        layer_role="scoped_branch",
        claim="timeless spatial guard",
        basis_terms=["x0"],
        weights=[2.0],
        scope_guard=[{"field": "x0", "op": "<=", "value": 5.0}],
    )
    assert is_temporal_drift_scoped(nd_drift_0) is True
    assert is_temporal_drift_scoped(nd_drift_1) is True
    assert is_temporal_drift_scoped(nd_revealed) is False

    th_drift = GlobalTheoryState()
    th_drift.upsert_node(nd_drift_0)
    th_drift.upsert_node(nd_drift_1)
    obs_e0 = _obs("ev_t0", "d_drift", ("x0", "ctx_t"), np.array([[1.0, 1.0], [2.0, 2.0]]), np.array([2.0, 4.0]), tolerance=0.05)
    obs_e1 = _obs("ev_t1", "d_drift", ("x0", "ctx_t"), np.array([[1.0, 4.0], [2.0, 5.0]]), np.array([3.5, 7.0]), tolerance=0.05)
    th_drift.append_obligation(obs_e0)
    th_drift.append_obligation(obs_e1)
    assert th_drift.explain_obligation(obs_e0).is_currently_validated is True
    assert th_drift.explain_obligation(obs_e1).is_currently_validated is True
    assert th_drift.historical_retention_rate() == 1.0


# ============================================================================
# 4. Z05 Core: Selective Propagation Sets, Blanket Parity & Fault Injection
# ============================================================================


def test_z05_selective_propagation_blanket_parity_and_fault_injection() -> None:
    theory = GlobalTheoryState()
    c_fam_a = ConceptContract(
        concept_id="c_fam_a",
        version=1,
        input_roles=("u0",),
        body_ir="u0 / (1.0 + 0.1 * u0)",
        parameter_names=(),
        epistemic_status="active",
        scope_tier="global",
    )
    c_fam_b = ConceptContract(
        concept_id="c_fam_b",
        version=1,
        input_roles=("u0",),
        body_ir="tanh(u0)",
        parameter_names=(),
        epistemic_status="active",
        scope_tier="global",
    )
    theory.register_concept_node(c_fam_a)
    theory.register_concept_node(c_fam_b)

    # Family A domains: `d_01`, `d_02`
    for dom_id, scale_a in (("d_01", 2.0), ("d_02", 3.0)):
        theory.upsert_node(
            TheoryNode(
                node_id=f"pred_{dom_id}",
                domain=dom_id,
                layer_role="mid_mechanism",
                claim=f"{scale_a} * c_fam_a(x0)",
                basis_terms=["c_fam_a(x0)"],
                weights=[scale_a],
                metadata={"bound_concept_versions": {"c_fam_a": 1}},
            )
        )
        x_low = np.array([[0.05], [0.10], [0.15]], dtype=float)
        y_low = scale_a * (x_low[:, 0] / (1.0 + 0.1 * x_low[:, 0] + 0.02 * (x_low[:, 0] ** 2)))
        obs_a = _obs(f"ev_{dom_id}", dom_id, ("x0",), x_low, y_low, tolerance=0.05)
        theory.append_obligation(obs_a)
        assert theory.explain_obligation(obs_a).is_currently_validated is True

    # Unrelated Family B domains: `d_03`, `d_04` (MUST remain protected & untouched!)
    for dom_id, scale_b in (("d_03", 1.5), ("d_04", 2.5)):
        theory.upsert_node(
            TheoryNode(
                node_id=f"pred_{dom_id}",
                domain=dom_id,
                layer_role="mid_mechanism",
                claim=f"{scale_b} * c_fam_b(x0)",
                basis_terms=["c_fam_b(x0)"],
                weights=[scale_b],
                metadata={"bound_concept_versions": {"c_fam_b": 1}},
            )
        )
        x_b = np.array([[0.2], [0.8], [1.6]], dtype=float)
        y_b = scale_b * np.tanh(x_b[:, 0])
        obs_b = _obs(f"ev_{dom_id}", dom_id, ("x0",), x_b, y_b, tolerance=0.05)
        theory.append_obligation(obs_b)
        assert theory.explain_obligation(obs_b).is_currently_validated is True

    # Unlinked single-domain historical law `d_05` (eligible for `b_inspect` retrospective relifting, NOT `b_verify`)
    theory.upsert_node(
        TheoryNode(
            node_id="pred_d_05",
            domain="d_05",
            layer_role="mid_mechanism",
            claim="unlinked historical law",
            basis_terms=["x0"],
            weights=[4.0],
        )
    )
    obs_d5 = _obs("ev_d_05", "d_05", ("x0",), np.array([[0.1], [0.2]]), np.array([0.4, 0.8]), tolerance=0.05)
    theory.append_obligation(obs_d5)
    assert theory.explain_obligation(obs_d5).is_currently_validated is True

    prop_sets = compute_selective_propagation_sets(theory, "c_fam_a", include_unlinked_candidates=True)
    assert prop_sets["b_verify_node_ids"] == ["concept:c_fam_a", "pred_d_01", "pred_d_02"]
    assert prop_sets["affected_domains"] == ["d_01", "d_02"]
    assert prop_sets["unrelated_protected_domains"] == ["d_03", "d_04", "d_05"]
    assert "pred_d_05" in prop_sets["unlinked_relift_candidate_ids"]
    assert "pred_d_05" in prop_sets["b_inspect_node_ids"]
    assert "pred_d_05" not in prop_sets["b_verify_node_ids"]

    # Selective upgrade of `c_fam_a -> v2` propagates to `d_01, d_02` while leaving `d_03, d_04, d_05` untouched
    cand_valid = theory.clone(purpose="isolated_branch")
    c_fam_a_v2 = replace(
        c_fam_a,
        version=2,
        body_ir="u0 / (1.0 + 0.1 * u0 + 0.02 * (u0 ** 2))",
    )
    cand_valid.revise_concept_version("c_fam_a", c_fam_a_v2, auto_upgrade_dependents=True)

    for protected_dom in ("d_03", "d_04", "d_05"):
        x_chk = np.array([[0.5], [1.5]], dtype=float)
        p_before, _, v_before = theory.predict_rows(protected_dom, ("x0",), x_chk)
        p_after, _, v_after = cand_valid.predict_rows(protected_dom, ("x0",), x_chk)
        assert float(np.max(np.abs(p_before - p_after))) == 0.0
        assert v_before == v_after

    parity = verify_blanket_equivalence_with_full_reverify(theory.clone(purpose="isolated_evaluation"), cand_valid.clone(purpose="isolated_evaluation"))
    assert parity["equivalent"] is True
    assert parity["blanket_passed"] is True
    assert parity["full_reverify_passed"] is True
    assert parity["blanket_reverified_count"] == 2  # ONLY `ev_d_01` and `ev_d_02`!
    assert parity["blanket_reused_count"] == 3      # `ev_d_03`, `ev_d_04`, `ev_d_05` reused!

    prior_dig = theory.full_checkpoint_digest()
    cand_dig = cand_valid.full_checkpoint_digest()
    clean_audit = audit_blanket_with_fault_injection(theory, cand_valid, fault_mode="none")
    assert clean_audit["audit_passed"] is True
    assert clean_audit["defect_detected"] is False
    assert clean_audit["v_blanket"] == 2
    assert clean_audit["v_full"] == 5
    assert clean_audit["v_blanket_over_v_full"] == pytest.approx(0.4, abs=1e-9)
    # Audit is strictly read-only on caller states
    assert theory.full_checkpoint_digest() == prior_dig
    assert cand_valid.full_checkpoint_digest() == cand_dig

    # Controlled fault injections: ALL THREE must be caught and refuse to report `v_blanket_over_v_full`
    for f_mode in ("drop_dependency_edge", "missing_dependency", "stale_certificate", "skip_cache_invalidation", "cache_poison"):
        fault_audit = audit_blanket_with_fault_injection(theory, cand_valid, fault_mode=f_mode)
        assert fault_audit["defect_detected"] is True, f"Fault {f_mode} was not detected!"
        assert fault_audit["audit_passed"] is False
        assert fault_audit["equivalent"] is False
        assert fault_audit["v_blanket_over_v_full"] is None

    # Destructive root edit where dropping dependency edges causes a direct verdict mismatch (`blanket_passed != full_reverify_passed`)
    cand_broken = theory.clone(purpose="isolated_branch")
    cand_broken.revise_concept_version(
        "c_fam_a",
        replace(c_fam_a, version=2, body_ir="u0 * 50.0"),
        auto_upgrade_dependents=True,
    )
    broken_drop_audit = audit_blanket_with_fault_injection(theory, cand_broken, fault_mode="drop_dependency_edge")
    assert broken_drop_audit["defect_detected"] is True
    assert broken_drop_audit["verdict_equivalent"] is False
    assert set(broken_drop_audit["mismatched_obligation_ids"]) == {"ev_d_01", "ev_d_02"}
    assert broken_drop_audit["v_blanket_over_v_full"] is None


# ============================================================================
# 5. Z06 Core: Safe AICc, Schur Complement Identifiability, Gauge & Dedup
# ============================================================================


def test_z06_safe_aicc_schur_identifiability_gauge_anchor_and_deduplication() -> None:
    # 1. Invalid small-n AICc (`n=3, k=2`) MUST return `("not_applicable", None)`
    assert compute_aicc_safe(0.01, n=3, k_params=2, include_variance_param=True) == ("not_applicable", None)
    assert compute_aicc_safe(0.01, n=3, k_params=2, include_variance_param=False) == ("not_applicable", None)
    assert compute_aicc_safe(0.01, n=4, k_params=2, include_variance_param=True) == ("not_applicable", None)
    assert compute_aicc_safe(float("nan"), n=20, k_params=2) == ("not_applicable", None)
    st_ok, val_ok = compute_aicc_safe(0.05, n=12, k_params=2, include_variance_param=True)
    assert st_ok == "applicable" and val_ok is not None and math.isfinite(val_ok)

    # 2. Higher-order `C_2(x, z) = C_1(x) * (1 + gamma * z)` with constant `z`:
    #    100 rows strongly identify `C_1`'s shape `b`, while `gamma` MUST be `"unidentified"` (never inheriting `C_1` support!)
    x_grid = np.linspace(0.2, 6.0, 100)
    # Case 2a: constant `z == 0.0`
    xz_zero = np.column_stack([x_grid, np.zeros_like(x_grid)])
    y_c2_zero = 2.5 * (x_grid / (1.3 + x_grid))
    summary_z0 = analyze_parameter_identifiability(
        "(a * x0 / (b + x0)) * (1.0 + gamma * z0)",
        shared_params=("a", "b", "gamma"),
        local_params=(),
        param_values={"a": 2.5, "b": 1.3, "gamma": 0.7},
        y_values=y_c2_zero,
        residual_sigma=0.05,
        x_rows=xz_zero,
        feature_names=("x0", "z0"),
    )
    assert summary_z0.identifiability_status["a"] == "identified"
    assert summary_z0.identifiability_status["b"] == "identified"
    assert summary_z0.identifiability_status["gamma"] == "unidentified"
    assert summary_z0.schur_param_eigenvalues["gamma"] == 0.0
    assert summary_z0.jacobian_rank == 2

    # Case 2b: non-zero constant `z == 2.0` (`var(z) == 0`) with local domain scale `a_d`
    xz_const = np.column_stack([x_grid, np.full_like(x_grid, 2.0)])
    y_c2_const = 2.5 * (x_grid / (1.3 + x_grid)) * (1.0 + 0.4 * 2.0)
    summary_z_const = analyze_parameter_identifiability(
        "a_d * (x0 / (b + x0)) * (1.0 + gamma * z0)",
        shared_params=("b", "gamma"),
        local_params=("a_d",),
        param_values={"b": 1.3, "gamma": 0.4, "a_d": 2.5},
        y_values=y_c2_const,
        residual_sigma=0.05,
        x_rows=xz_const,
        feature_names=("x0", "z0"),
    )
    assert summary_z_const.identifiability_status["b"] == "identified"
    assert summary_z_const.identifiability_status["gamma"] == "unidentified"
    assert summary_z_const.schur_param_eigenvalues["gamma"] == 0.0

    # When `gamma` is given a Ridge prior, it becomes `"regularized"` (still NOT `"identified"`)
    summary_z_reg = analyze_parameter_identifiability(
        "(a * x0 / (b + x0)) * (1.0 + gamma * z0)",
        shared_params=("a", "b", "gamma"),
        local_params=(),
        param_values={"a": 2.5, "b": 1.3, "gamma": 0.0},
        y_values=y_c2_zero,
        residual_sigma=0.05,
        regularized_params=frozenset({"gamma"}),
        x_rows=xz_zero,
        feature_names=("x0", "z0"),
    )
    assert summary_z_reg.identifiability_status["gamma"] == "regularized"

    # 3. Scale / gauge ambiguity in `f_d(x) = a_d * theta * x`: detected without anchor, resolved with anchor
    x_dom = np.linspace(0.5, 3.5, 8).reshape(-1, 1)
    ds_gauge = {
        "d_00": {"feature_names": ("x0",), "x_rows": x_dom, "y_values": 2.0 * x_dom[:, 0], "noise_sigma": 0.05},
        "d_01": {"feature_names": ("x0",), "x_rows": x_dom, "y_values": 6.0 * x_dom[:, 0], "noise_sigma": 0.05},
    }
    unanchored = fit_joint_shared_mechanism(
        domain_datasets=ds_gauge,
        expression_by_domain="a_d * theta * x0",
        shared_params=("theta",),
        local_params_by_domain={"d_00": ("a_d",), "d_01": ("a_d",)},
        param_bounds={"theta": (0.1, 20.0), "a_d": (0.1, 20.0)},
        gauge_anchor_domain="",
    )
    s_unanch = unanchored["support_summary"]
    assert s_unanch.gauge_ambiguity_detected is True
    assert math.isinf(s_unanch.condition_number)
    assert s_unanch.schur_min_eigenvalue == 0.0
    assert s_unanch.identifiability_status["theta"] == "unidentified"

    anchored = fit_joint_shared_mechanism(
        domain_datasets=ds_gauge,
        expression_by_domain="a_d * theta * x0",
        shared_params=("theta",),
        local_params_by_domain={"d_00": ("a_d",), "d_01": ("a_d",)},
        param_bounds={"theta": (0.1, 20.0), "a_d": (0.1, 20.0)},
        gauge_anchor_domain="d_00",
    )
    s_anch = anchored["support_summary"]
    assert s_anch.gauge_ambiguity_detected is False
    assert math.isfinite(s_anch.condition_number)
    assert s_anch.schur_min_eigenvalue > 1.0
    assert s_anch.identifiability_status["theta"] == "identified"
    assert anchored["shared_params"]["theta"] == pytest.approx(2.0, abs=1e-5)
    assert anchored["local_params_by_domain"]["d_01"]["a_d"] == pytest.approx(3.0, abs=1e-5)

    # 4. Duplicate observation rows de-duplication (repeating 2 unique rows 15x cannot fake rank 3 or valid AICc!)
    x_two = np.array([[1.0], [2.0]], dtype=float)
    y_two = np.array([2.5, 4.5], dtype=float)
    x_dup = np.vstack([x_two for _ in range(15)])
    y_dup = np.concatenate([y_two for _ in range(15)])

    s_orig = analyze_parameter_identifiability(
        "p0 + p1 * x0 + p2 * (x0 ** 2)",
        shared_params=("p0", "p1", "p2"),
        param_values={"p0": 0.5, "p1": 2.0, "p2": 0.0},
        y_values=y_two,
        residual_sigma=0.05,
        x_rows=x_two,
        feature_names=("x0",),
    )
    s_dup = analyze_parameter_identifiability(
        "p0 + p1 * x0 + p2 * (x0 ** 2)",
        shared_params=("p0", "p1", "p2"),
        param_values={"p0": 0.5, "p1": 2.0, "p2": 0.0},
        y_values=y_dup,
        residual_sigma=0.05,
        x_rows=x_dup,
        feature_names=("x0",),
    )
    assert s_dup.n_observations == 30
    assert s_dup.unique_support_rows == 2
    assert s_dup.jacobian_rank == 2
    assert s_dup.aicc_status == "not_applicable"
    assert s_dup.aicc_value is None
    for p in ("p0", "p1", "p2"):
        assert s_dup.identifiability_status[p] == "unidentified"
        assert s_dup.schur_param_eigenvalues[p] == pytest.approx(s_orig.schur_param_eigenvalues[p], abs=1e-12)


# ============================================================================
# 6. U4-B Core: Full-Tree Unified Retrieval (`scoped_branch` + `limiting_case`)
# ============================================================================


def test_u4_b_retrieve_executable_hypotheses_includes_scoped_branch_and_limiting_case() -> None:
    theory = GlobalTheoryState()

    # Tier 1: Current-domain (`d_target`) active law
    theory.upsert_node(
        TheoryNode(
            node_id="local_lin_target",
            domain="d_target",
            layer_role="mid_mechanism",
            claim="initial linear law",
            basis_terms=["1", "x0"],
            weights=[0.5, 1.2],
        )
    )

    # Tier 2: Validated wormhole donor -> target
    theory.upsert_node(
        TheoryNode(
            node_id="donor_exp",
            domain="d_donor",
            layer_role="mid_mechanism",
            claim="exponential decay",
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="a * exp(-k * x0)",
                    linear_parameters=("a",),
                    nonlinear_parameters=("k",),
                    parameter_values={"a": 2.0, "k": 0.5},
                ).to_dict()
            },
        )
    )
    theory.upsert_node(
        TheoryNode(
            node_id="relay_wh_node",
            domain="d_other_wh",
            layer_role="mid_mechanism",
            claim="wormhole bound target",
            basis_terms=["x0"],
            weights=[1.0],
            metadata={"bound_wormhole_id": "wh_exp", "wormhole_sync_donor": True},
        )
    )
    theory.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_exp",
            source_node_id="donor_exp",
            source_node_version=1,
            target_node_id="relay_wh_node",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"x0": "x0"}, "scales": {"x0": 1.5}, "shifts": {}},
            output_mapping={"scale": 2.0, "shift": 0.0},
            epistemic_status="validated",
        )
    )

    # Tier 3: Shared ConceptContract
    theory.register_concept_node(
        ConceptContract(
            concept_id="c_shared_sat",
            version=1,
            input_roles=("u0",),
            body_ir="u0 / (p0 + u0)",
            parameter_names=("p0",),
            parameter_values={"p0": 1.8},
            epistemic_status="active",
            scope_tier="global",
        )
    )

    # Tier 4: Single-domain `scoped_branch` oscillatory symbolic law in another domain (NEVER lifted to a concept!)
    theory.upsert_node(
        TheoryNode(
            node_id="single_dom_osc_branch",
            domain="d_osc_only",
            layer_role="scoped_branch",
            claim="high-field damped oscillation branch",
            scope_guard=[{"field": "x0", "op": ">", "value": 1.5}],
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="amp * sin(omega * x0) / (1.0 + x0)",
                    linear_parameters=("amp",),
                    nonlinear_parameters=("omega",),
                    parameter_values={"amp": 3.0, "omega": 2.4},
                ).to_dict()
            },
        )
    )

    # Tier 5: Historical archived `limiting_case` law (enabling Regime 3 re-emergence!)
    theory.upsert_node(
        TheoryNode(
            node_id="retired_limiting_law",
            domain="d_target",
            layer_role="mid_mechanism",
            claim="previously superseded quadratic limiting case",
            basis_terms=["x0", "x0 ** 2"],
            weights=[1.0, -0.35],
            epistemic_status="limiting_case",
            limiting_case_of="local_lin_target",
        )
    )

    obs_query = _obs("ev_q", "d_target", ("x0",), np.array([[2.0], [3.0]]), np.array([1.2, 0.8]), tolerance=0.05)
    digest_before = theory.full_checkpoint_digest()

    retrieved = theory.retrieve_executable_hypotheses(obs_query, include_archived=True, max_candidates=32)
    assert theory.full_checkpoint_digest() == digest_before

    tiers = [item["priority_tier"] for item in retrieved]
    assert tiers == sorted(tiers)
    assert {1, 2, 3, 4, 5} <= set(tiers)

    by_nid = {item["node_id"]: item for item in retrieved if item["node_id"] is not None}
    assert "local_lin_target" in by_nid
    assert by_nid["local_lin_target"]["priority_tier"] == 1
    assert by_nid["local_lin_target"]["epistemic_tier"] == "local_verified"

    assert any(item["wormhole_id"] == "wh_exp" and item["priority_tier"] == 2 for item in retrieved)
    assert any(item["concept_id"] == "c_shared_sat" and item["priority_tier"] == 3 for item in retrieved)

    # Must retrieve the unlifted single-domain `scoped_branch` symbolic mechanism!
    assert "single_dom_osc_branch" in by_nid
    osc_desc = by_nid["single_dom_osc_branch"]
    assert osc_desc["priority_tier"] == 4
    assert osc_desc["layer_role"] == "scoped_branch"
    assert osc_desc["expression"] == "amp * sin(omega * x0) / (1.0 + x0)"
    assert osc_desc["epistemic_tier"] in U4_EPISTEMIC_TIERS

    # Must retrieve the archived `limiting_case` law when `include_archived=True`, and omit when `False`
    assert "retired_limiting_law" in by_nid
    lim_desc = by_nid["retired_limiting_law"]
    assert lim_desc["priority_tier"] == 5
    assert lim_desc["epistemic_status"] == "limiting_case"

    no_archived = theory.retrieve_executable_hypotheses(obs_query, include_archived=False, max_candidates=32)
    assert all(item["node_id"] != "retired_limiting_law" for item in no_archived)
    assert all(item["priority_tier"] < 5 for item in no_archived)


def test_fast_fit_skips_identification_and_both_fitters_measure_process_time(monkeypatch) -> None:
    import hegel_machine.cognition.m11_theory_state as state

    cpu_times = iter([1.0, 1.25, 2.0, 2.5, 3.0, 3.125])
    monkeypatch.setattr(state, "time", SimpleNamespace(process_time=lambda: next(cpu_times)))
    data = dict(feature_names=("x",), x_rows=[[1]] * 5, y_values=[2] * 5)
    args = dict(expression="a*x+b*x", param_names=("a", "b"), **data)
    full = fit_symbolic_regularized(**args)
    assert full["fit_cpu_ms"] == 250
    assert full["support_summary"].jacobian_rank == full["unique_support_rows"] == 1
    assert full["identifiability"] == {"a": "unidentified", "b": "unidentified"}
    assert (full["aicc_status"], full["aicc"]) == ("not_applicable", None)

    joint = fit_joint_shared_mechanism({"d": data}, "a*x", ("a",))
    assert joint["fit_cpu_ms"] == 500

    def unexpected_analysis(*args, **kwargs):
        pytest.fail("fast fit ran a support diagnostic")

    monkeypatch.setattr(state, "analyze_parameter_identifiability", unexpected_analysis)
    monkeypatch.setattr(state, "compute_aicc_safe", unexpected_analysis)
    fast = fit_symbolic_regularized(**args, compute_support_summary=False)
    assert fast["ok"] and fast["params"] == full["params"] and fast["rmse"] == full["rmse"]
    assert fast["unique_support_rows"] == 1 and fast["effective_dof"] == 3
    assert fast["support_summary"] is fast["identifiability"] is None
    assert fast["aicc_status"] == "not_computed" and fast["aicc_value"] is fast["aicc"] is None
    assert fast["fit_cpu_ms"] == 125


def test_exact_fit_aicc_uses_unique_support_and_its_residuals() -> None:
    # The first two inputs are close but distinct. The last input has two responses.
    x = [0.0, 1e-10, 1.0, 2.0, 2.0]
    y = [0.0, 1e-10, 1.0, 3.0, 5.0]
    args = dict(expression="a*x", param_names=("a",), frozen_params={"a": 1.0},
                feature_names=("x",), x_rows=x, y_values=y)
    fit = fit_symbolic_regularized(**args)
    assert fit["ok"] and fit["unique_support_rows"] == 4
    assert fit_symbolic_regularized(**args, compute_support_summary=False)["unique_support_rows"] == 4
    # One mean response of 4 at x=2 gives support RSS=4. Raw prediction RSS remains 10.
    assert fit["rss"] == pytest.approx(10)
    assert (fit["aicc_status"], fit["aicc_value"]) == compute_aicc_safe(4.0, n=4, k_params=0)


def test_joint_precision_counts_each_domain_input_once() -> None:
    def fit(repeats):
        x = [1] + [2] * repeats
        d = dict(feature_names=("x",), x_rows=x, y_values=x)
        return fit_joint_shared_mechanism({"one": d, "two": d}, "a*x", ("a",))

    for result in (fit(1), fit(10)):
        assert result["ok"]
        assert result["support_summary"].unique_support_rows == 4
        np.testing.assert_allclose(result["prior_precision_sqrt"], [[math.sqrt(10)]])
        np.testing.assert_allclose(result["shared_covariance"], [[0.1]])


def test_joint_precision_is_invariant_to_repeated_mixed_noise_observation_batches() -> None:
    observations = [
        _obs("quiet", "d", ("x",), [[1]], [2], tolerance=1.0),
        _obs("noisy", "d", ("x",), [[2]], [4], tolerance=2.0),
    ]

    def fit(rows):
        return fit_joint_shared_mechanism({"d": rows}, "a*x", ("a",))

    original = fit(observations)
    duplicate = fit([*observations, replace(observations[0], evidence_id="quiet-copy")])
    np.testing.assert_allclose(duplicate["prior_precision_sqrt"], original["prior_precision_sqrt"])
    np.testing.assert_allclose(duplicate["shared_covariance"], original["shared_covariance"])
    assert duplicate["support_summary"].unique_support_rows == 2


@pytest.mark.parametrize("anchor", ["b", "unrelated"])
def test_gauge_label_cannot_pin_a_free_parameter(anchor) -> None:
    data = dict(expression="a*b*x", feature_names=("x",), x_rows=[1, 2], y_values=[2, 4],
                shared_params=("a",), local_params=("b",), param_values={"a": 1, "b": 2},
                gauge_anchor_domain=anchor)
    free = analyze_parameter_identifiability(**data)
    assert free.gauge_ambiguity_detected
    assert free.identifiability_status == {"a": "unidentified", "b": "unidentified"}
    pinned = analyze_parameter_identifiability(**data, frozen_params={"b": 2})
    assert pinned.identifiability_status == {"a": "identified", "b": "regularized"}


@pytest.mark.parametrize("value,accepted", [(-2e-9, False), (1 + 2e-9, False), (1 + 5e-10, True)])
def test_frozen_bounds_apply_to_shared_local_and_anchor_values(value, accepted) -> None:
    data = dict(feature_names=("x",), x_rows=[1, 2], y_values=[1, 2])
    bounds = {"a": (0, 1)}
    results = [
        fit_symbolic_regularized("a*x", **data, param_names=(), frozen_params={"a": value}, param_bounds=bounds),
        fit_joint_shared_mechanism({"d": data}, "a*x", ("a",), frozen_params={"a": value}, param_bounds=bounds),
        fit_joint_shared_mechanism({"d": data}, "a*x", (), {"d": ("a",)}, frozen_params={"d::a": value},
                                   local_param_bounds_by_domain={"d": bounds}),
        fit_joint_shared_mechanism({"d": data}, "a*x", (), {"d": ("a",)}, gauge_anchor_domain="d",
                                   anchor_local_values={"a": value}, local_param_bounds_by_domain={"d": bounds}),
    ]
    for result in results:
        assert result["ok"] is accepted
        if not accepted:
            assert result["reason"] == "frozen_param_out_of_bounds"


@pytest.mark.parametrize("overrides,witnessed", [
    ({}, True),
    ({"source_model_version": 999}, False),
    ({"source_model_version": 1.9}, False),
    ({"source_model_version": True}, False),
    ({"target_domain": "other"}, False),
    ({"supporting_observation_ids": []}, False),
    ({"supporting_observation_ids": ["ev", "absent"]}, False),
    ({"supporting_observation_ids": ["ev_src"]}, True),
    ({"supporting_observation_ids": ["ev_other"]}, False),
    ({"supporting_observation_ids": ["ev", "ev_other"]}, False),
    ({"identified_parameter_directions": []}, False),
    ({"identified_parameter_directions": "theta"}, False),
    ({"identified_parameter_directions": ["x"]}, True),
    ({"identified_parameter_directions": ["made_up"]}, False),
    ({"identified_parameter_directions": ["w0", "made_up"]}, False),
])
def test_selective_propagation_requires_live_witnesses(overrides, witnessed) -> None:
    theory = GlobalTheoryState()
    root = TheoryNode("source", "src", "mid_mechanism", "source law", basis_terms=["x"], weights=[2])
    theory.upsert_node(root)
    record = dict(dependency_id="source", source_model_version=root.version, target_domain="dst",
                  supporting_observation_ids=["ev"], identified_parameter_directions=["w0"],
                  epistemic_tier="active_shared")
    theory.upsert_node(TheoryNode("target", "dst", "mid_mechanism", "target law", basis_terms=["x"], weights=[3],
                                  metadata={"shared_dependency_evidence": {**record, **overrides}}))
    theory.append_obligation(_obs("ev", "dst", ("x",), [[1]], [3]))
    theory.append_obligation(_obs("ev_src", "src", ("x",), [[1]], [2]))
    theory.append_obligation(_obs("ev_other", "other", ("x",), [[1]], [4]))
    result = compute_selective_propagation_sets(theory, "source")
    assert ("target" in result["b_verify_node_ids"]) is witnessed


def test_shared_symbolic_directions_with_cross_domain_execution_witness() -> None:
    theory = GlobalTheoryState()
    theory.upsert_node(TheoryNode(
        "source", "*", "mid_mechanism", "global power law",
        metadata={"symbolic_mechanism": SymbolicMechanism(
            "a*x**b", linear_parameters=("a",), nonlinear_parameters=("b",), parameter_values={"a": 2, "b": 1},
        ).to_dict(), "domain_role_maps": {"other": {"x": "x"}}},
    ))
    witness = theory.explain_obligation(_obs("ev_other", "other", ("x",), [[1]], [2]))
    assert witness.is_currently_validated and "source" in witness.bound_node_versions
    record = dict(dependency_id="source", source_model_version=1, target_domain="dst",
                  supporting_observation_ids=["ev_other"], epistemic_tier="active_shared")
    for directions, expected in [(["a", "b"], True), (["a", "w0"], False)]:
        theory.upsert_node(TheoryNode(
            "target", "dst", "mid_mechanism", "target law", basis_terms=["x"], weights=[3],
            metadata={"shared_dependency_evidence": {**record, "identified_parameter_directions": directions}},
        ))
        result = compute_selective_propagation_sets(theory, "source")
        assert ("target" in result["b_verify_node_ids"]) is expected


def test_legacy_generalize_certificate_matches_round_two_audit_digest() -> None:
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(u4_empowered_mode=False)
    x = np.linspace(0.05, 0.30, 20)
    low = _obs("low", "d", ("x",), x, 1.5 * x + 0.8 * x**2, step_index=1, tolerance=0.06)
    assert engine.hegel_step(theory, low).chosen_action == "LocalRefit"
    parent, = theory.active_nodes()
    theory.upsert_node(replace(parent, scope_guard=[{"field": "x", "op": "<", "value": 0.4}]))
    theory.explain_obligation(low)
    x = np.linspace(2.6, 4.2, 24)
    high = _obs("high", "d", ("x",), x, 1.5 * x + 0.8 * x**2, step_index=2, tolerance=0.18)
    assert engine.hegel_step(theory, high).chosen_action == "Generalize"
    cert, = theory.certificates
    assert cert.verifier_version == "m11_v2"
    # Full SHA-256 from eae26fa42 on the Round-2 audit's legacy Generalize case.
    assert cert.candidate_semantic_digest == "3d2148576e7ebcd9c9849adafd2adf196aa3ab1e22306ab600e92f36b03443fb"
    assert is_certificate_currently_valid(theory, cert)


def test_bound_generalize_certificate_replays_legacy_digest_and_tracks_donor() -> None:
    prior = GlobalTheoryState()
    parent = prior.upsert_node(TheoryNode(
        "parent", "dst", "scoped_branch", "local law", basis_terms=["x"], weights=[2],
        scope_guard=[{"field": "x", "op": "<", "value": 0.4}],
    ))
    history = prior.explain_obligation(_obs("low", "dst", ("x",), [[0.1], [0.2]], [0.2, 0.4]))
    theory = prior.clone()
    theory.upsert_node(TheoryNode("donor", "src", "mid_mechanism", "source", basis_terms=["x"], weights=[2]))
    node = theory.upsert_node(TheoryNode(
        "law", "dst", "abstract_principle", "borrowed law", basis_terms=["x"], weights=[1],
        metadata={"bound_wormhole_id": "w", "wormhole_sync_donor": True},
    ))
    theory.register_wormhole(GeneralizedWormhole(
        wormhole_id="w", source_node_id="donor", source_node_version=1,
        target_node_id="law", target_node_version=1, morphism_kind="affine_scale",
        input_mapping={"role_map": {"x": "x"}}, output_mapping={"scale": 1.0, "shift": 0.0},
        epistemic_status="validated",
    ))
    obs = _obs("high", "dst", ("x",), [[1], [2]], [2, 4], step_index=1)
    legacy = build_conservative_extension_certificate(
        action="Generalize", prior_theory=prior, candidate_theory=theory, candidate_node=node,
        parent_nodes=[parent], domain_obligations=[history], new_obs=obs,
    )
    assert legacy.approved
    assert legacy.verifier_version == "m11_v2"
    # Both hashes were issued by the eae26fa42 builder on this bound-wormhole fixture.
    assert legacy.candidate_semantic_digest == "8ede57c70d654372dfbf6a7fe396d1e9da39093d4197d1f4afd52c1428c4d013"
    assert legacy.certificate_hash == "aafa124d4644fa7590f2804233cca6ec5fa9b1b967adba88e81b9e4a3de56069"
    assert "candidate:donor" in legacy.bound_node_digests
    v3 = replace(
        legacy, verifier_version="m11_v3", certificate_hash="",
        candidate_semantic_digest=theory.node_semantic_digest("law", ignore_backlinks=True),
    )
    plain_binding = replace(
        legacy, bound_node_digests={"donor": theory.node_semantic_digest("donor")}, certificate_hash="",
    )
    unbound = replace(legacy, bound_node_digests={}, certificate_hash="")
    assert not is_certificate_currently_valid(theory, unbound)
    certs = (legacy, plain_binding, v3)
    assert all(is_certificate_currently_valid(theory, cert) for cert in certs)
    node = theory.nodes["law"]
    for backlinks in (node.wormhole_peer_ids, node.child_node_ids):
        backlinks.append("downstream")
        assert not is_certificate_currently_valid(theory, legacy)
        assert is_certificate_currently_valid(theory, v3)
        backlinks.pop()

    node.weights[0] = 3
    assert all(not is_certificate_currently_valid(theory, cert) for cert in certs)
    node.weights[0] = 1.0
    assert all(is_certificate_currently_valid(theory, cert) for cert in certs)
    assert theory.predict_observation_detailed(obs).values[0] == 2
    theory.upsert_node(replace(theory.nodes["donor"], weights=[7]))
    assert theory.predict_observation_detailed(obs).values[0] == 7
    assert theory.node_semantic_digest("law") == legacy.candidate_semantic_digest
    assert theory.node_semantic_digest("law", ignore_backlinks=True) != v3.candidate_semantic_digest
    assert all(not is_certificate_currently_valid(theory, cert) for cert in certs)


def test_legacy_certificate_checks_each_synchronized_donor_in_chain() -> None:
    theory = GlobalTheoryState()
    for nid in ("source", "relay", "target"):
        theory.upsert_node(TheoryNode(nid, nid, "mid_mechanism", nid, basis_terms=["x"], weights=[2]))
    for src, dst in (("source", "relay"), ("relay", "target")):
        wid = f"{src}_to_{dst}"
        theory.register_wormhole(GeneralizedWormhole(
            wormhole_id=wid, source_node_id=src, target_node_id=dst,
            input_mapping={"role_map": {"x": "x"}},
        ))
        theory.nodes[dst].metadata.update(bound_wormhole_id=wid, wormhole_sync_donor=True)

    target = theory.nodes["target"]
    cert = ConservativeExtensionCert(
        certificate_id="chain", action="Generalize", candidate_node_id="target", parent_node_ids=[],
        old_success_preservation=1, residual_explanation_gain=1, limiting_case_reduction_fidelity=1,
        mdl_compression_delta=-1, novel_prediction_readiness=1, max_historical_regression=0,
        relation_types=[], approved=True, candidate_node_version=target.version,
        candidate_guard_digest=target.guard_digest(), candidate_semantic_digest=theory.node_semantic_digest("target"),
        bound_node_digests={nid: theory.node_semantic_digest(nid) for nid in ("relay", "source")},
    )
    assert is_certificate_currently_valid(theory, cert)
    source = theory.nodes["source"]
    source.weights[0] = 7
    assert not is_certificate_currently_valid(theory, cert)
    # A fresh digest cannot authorize a source version different from the edge's pinned version.
    source.version += 1
    rebound = replace(
        cert, bound_node_digests={**cert.bound_node_digests, "source": theory.node_semantic_digest("source")},
        certificate_hash="",
    )
    assert not is_certificate_currently_valid(theory, rebound)


@pytest.mark.parametrize("account,home,error", [
    ("zl701465", None, "requires explicit router-resolved CODEX_HOME"),
    ("zl701465", "  ", "requires explicit router-resolved CODEX_HOME"),
    ("zl701465", "/profiles/another-account", "does not match requested CODEX_ROUTER_ACCOUNT"),
    ("   ", "/profiles/zl701465", "Empty/whitespace CODEX_ROUTER_ACCOUNT"),
])
def test_routed_codex_rejects_invalid_profile_before_spawn(monkeypatch, tmp_path, account, home, error) -> None:
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", account)
    if home is None:
        monkeypatch.delenv("CODEX_HOME", raising=False)
    else:
        monkeypatch.setenv("CODEX_HOME", home)

    def unexpected_spawn(*args, **kwargs):
        pytest.fail("Invalid routed profile reached subprocess creation")

    monkeypatch.setattr(m11_os_isolation.subprocess, "Popen", unexpected_spawn)
    with pytest.raises(RuntimeError, match=error):
        m11_os_isolation._launch_routed_codex(str(tmp_path), {}, [])


@pytest.mark.parametrize("verifier_version", ["m11_v2", "m11_v3"])
def test_blanket_audits_superseded_certificate_against_fresh_obligations(verifier_version) -> None:
    prior = GlobalTheoryState()
    node = prior.upsert_node(TheoryNode("law", "d", "mid_mechanism", "law", basis_terms=["x"], weights=[1]))
    obs = _obs("ev", "d", ("x",), [[1], [2]], [1, 2])
    other = _obs("ev2", "d", ("x",), [[3]], [3])
    for observation in (obs, other):
        prior.append_obligation(observation)
        prior.explain_obligation(observation)
    cert = ConservativeExtensionCert(
        certificate_id="v1-cert", action="Generalize", candidate_node_id="law", parent_node_ids=[],
        old_success_preservation=1, residual_explanation_gain=1, limiting_case_reduction_fidelity=1,
        mdl_compression_delta=-1, novel_prediction_readiness=1, max_historical_regression=0,
        relation_types=[], approved=True, candidate_node_version=node.version,
        candidate_semantic_digest=prior.node_semantic_digest("law", ignore_backlinks=verifier_version == "m11_v3"),
        candidate_guard_digest=node.guard_digest(), verifier_version=verifier_version,
        bound_evidence_digests={o.evidence_id: o.observation_digest() for o in (obs, other)},
    )
    prior.certificates.append(cert)
    assert audit_blanket_with_fault_injection(prior, prior)["audit_passed"]
    unversioned_edit = prior.clone()
    unversioned_edit.upsert_node(replace(node, weights=[1.001]))
    unversioned_edit.explain_obligation(obs)
    assert audit_blanket_with_fault_injection(prior, unversioned_edit)["stale_certificate_ids"] == ["v1-cert"]
    candidate = prior.clone()
    candidate.upsert_node(replace(node, version=node.version + 1))
    assert audit_blanket_with_fault_injection(prior, candidate)["stale_certificate_ids"] == ["v1-cert"]
    assert candidate.explain_obligation(obs).is_currently_validated
    assert audit_blanket_with_fault_injection(prior, candidate)["stale_certificate_ids"] == ["v1-cert"]
    assert candidate.explain_obligation(other).is_currently_validated
    audit = audit_blanket_with_fault_injection(prior, candidate)
    assert audit["audit_passed"] and audit["verdict_equivalent"] and not audit["stale_certificate_ids"]
    for mode in ("stale_certificate", "missing_dependency", "cache_poison"):
        fault = audit_blanket_with_fault_injection(prior, candidate, fault_mode=mode)
        assert fault["defect_detected"] and not fault["audit_passed"]
        assert "v1-cert" not in fault["stale_certificate_ids"]
    candidate.upsert_node(replace(node, epistemic_status="deprecated"))
    assert not audit_blanket_with_fault_injection(prior, candidate)["stale_certificate_ids"]


def test_retrieval_preserves_fitted_laws_guards_and_requested_duplicates(monkeypatch) -> None:
    state = GlobalTheoryState()
    for name, weight, cutoff in [("a", 2, 0), ("b", 3, 0), ("c", 3, 1), ("z", 3, 0)]:
        state.upsert_node(TheoryNode(name, name, "mid_mechanism", "slope", basis_terms=["x"], weights=[weight],
                                     scope_guard=[{"field": "x", "op": ">", "value": cutoff}]))
    for name, slope in (("p", 2), ("q", 3)):
        mechanism = SymbolicMechanism(expression="a*x", linear_parameters=("a",), parameter_values={"a": slope})
        state.upsert_node(TheoryNode(name, name, "mid_mechanism", "slope",
                                     metadata={"symbolic_mechanism": mechanism.to_dict()}))
    obs = _obs("ev", "dst", ("x",), [[2]], [4])

    def ids(**kwargs):
        return [item["node_id"] for item in state.retrieve_executable_hypotheses(obs, **kwargs)]

    assert ids() == ["p", "q", "a", "b", "c"]
    assert ids(max_candidates=1, include_node_ids=("z",)) == ["z"]
    assert set(ids(max_candidates=0, include_node_ids={"b", "z"})) == {"b", "z"}
    assert len(ids(max_candidates=3, include_node_ids=("z",))) == 3

    visited = []
    descriptor = state._node_hypothesis_descriptor

    def tracked(node, *args, **kwargs):
        visited.append(node.node_id)
        return descriptor(node, *args, **kwargs)

    monkeypatch.setattr(state, "_node_hypothesis_descriptor", tracked)
    assert ids(allowed_scope=["q", "z"], max_candidates=1) == visited == ["q"]


def test_u4_replay_round_trip_preserves_explicit_false_subflags() -> None:
    for disabled in U4_V4_OPTIONAL_KEYS - {"u4_empowered_mode"}:
        engine = DialecticalRevisionEngine(u4_empowered_mode=True, **{disabled: False})
        config = normalize_replay_execution_config(extract_engine_replay_config(engine))
        flags = {key: config[key] for key in U4_V4_OPTIONAL_KEYS}
        assert flags == {key: key != disabled for key in U4_V4_OPTIONAL_KEYS}
        restored = DialecticalRevisionEngine(**flags)
        assert getattr(restored, disabled) is False
        assert extract_engine_replay_config(restored) == config


@pytest.mark.parametrize("kwargs,legacy_digest", [
    ({}, "3ae5000cfced151f223734ccd4720ef165761a18d14b876b51e601611e997daa"),
    ({"epistemic_scoring_mode": "unified_nll_mdl"}, "4f5c6b0a1f616941429717b02ecac6ba20db0235b7ffee5597b901b8c2d554ca"),
])
def test_u4_disabled_replay_matches_pre_u4_digest(kwargs, legacy_digest) -> None:
    flags = {key: key != "u4_empowered_mode" for key in U4_V4_OPTIONAL_KEYS}
    engine = DialecticalRevisionEngine(**kwargs, **flags)
    legacy = extract_engine_replay_config(DialecticalRevisionEngine(**kwargs))
    assert U4_V4_OPTIONAL_KEYS.isdisjoint(legacy)
    assert extract_engine_replay_config(engine) == legacy
    assert normalize_replay_execution_config({**legacy, **flags}) == legacy
    assert compute_replay_config_digest(execution_config=legacy) == legacy_digest


def test_u3_lineage_with_disabled_u4_matches_pre_u4_digest() -> None:
    engine = DialecticalRevisionEngine()
    engine.lineage_id = "legacy-lineage"
    engine.generation_index = 1
    config = extract_engine_replay_config(engine)
    digest = "e9d15de1613bb7d0154b079ff5144da972c0997d9c96263cb5885ca29fc1656c"
    flags = {key: key != "u4_empowered_mode" for key in U4_V4_OPTIONAL_KEYS}
    assert U4_V4_OPTIONAL_KEYS.isdisjoint(config)
    assert normalize_replay_execution_config({**config, **flags}) == config
    assert compute_replay_config_digest(execution_config=config) == digest


def test_u4_unify_skips_composing_revoked_wormhole_chain() -> None:
    """Regression: `_propose_unify` must not raise ValueError when `incoming_wh_ab` is effectively revoked."""
    theory = GlobalTheoryState()
    n_a = TheoryNode(
        node_id="node_a",
        domain="d_00",
        layer_role="mid_mechanism",
        claim="y = 2 * x0",
        basis_terms=["x0"],
        weights=[2.0],
        version=1,
        epistemic_status="active",
    )
    n_b = TheoryNode(
        node_id="node_b",
        domain="d_01",
        layer_role="mid_mechanism",
        claim="y = 2 * x0",
        basis_terms=["x0"],
        weights=[2.0],
        version=1,
        epistemic_status="active",
        metadata={"bound_wormhole_id": "wh_ab"},
    )
    theory.upsert_node(n_a)
    theory.upsert_node(n_b)
    theory.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_ab",
            version=1,
            source_node_id="node_a",
            source_node_version=1,
            target_node_id="node_b",
            target_node_version=1,
            morphism_kind="role_permutation",
            input_mapping={"role_map": {"__r0": "x0"}, "scales": {}, "shifts": {}},
            output_mapping={"scale": 1.0, "shift": 0.0},
            preservation_contract={"hop_error_budget": 0.05, "lipschitz_factor": 1.0},
            permission_tier="local_solver_guidance",
            epistemic_status="validated",
        )
    )
    # Force an effectively revoked upstream component (stored status still 'validated', component missing)
    theory.wormholes["wh_ab"] = replace(
        theory.wormholes["wh_ab"],
        composed_from_ids=("missing_upstream_leg",),
    )
    assert theory._effective_wormhole_status(theory.wormholes["wh_ab"]) == "revoked"

    x_c = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=float)
    obs_c = _obs("ev_c", "d_02", ("x0",), x_c, 2.0 * x_c[:, 0], step_index=2, tolerance=0.05)
    theory.append_obligation(obs_c)
    engine = DialecticalRevisionEngine(u4_empowered_mode=True)
    proposals = engine._propose_unify(theory, obs_c, initial_rmse=5.0)
    assert isinstance(proposals, list)


def test_u4_l3_wormhole_fit_handles_large_min_abs_sx_bounds() -> None:
    """Regression: Tier 2.5 `least_squares` must not raise ValueError when `min_abs_sx[0] >= 15.0`."""
    theory = GlobalTheoryState()
    c_node = TheoryNode(
        node_id="concept_tiny_x",
        domain="*",
        layer_role="concept",
        claim="C(v0, v1) = v0 + v1",
        version=1,
        epistemic_status="active",
        metadata={
            "concept_id": "c_tiny",
            "symbolic_mechanism": SymbolicMechanism(
                expression="v0 + v1",
            ).to_dict(),
        },
    )
    theory.upsert_node(c_node)
    # Huge donor scale vs tiny target x0 forces min_abs_sx[0] >= 15.0
    obs_donor = _obs(
        "ev_donor", "d_00", ("x0", "x1"),
        np.array([[1000.0, 1.0], [2000.0, 2.0], [3000.0, 3.0], [4000.0, 4.0]], dtype=float),
        np.array([1001.0, 2002.0, 3003.0, 4004.0], dtype=float),
        step_index=0, tolerance=0.05,
    )
    theory.append_obligation(obs_donor)
    obs_tiny = _obs(
        "ev_tiny", "d_01", ("x0", "x1"),
        np.array([[1e-5, 0.1], [2e-5, 0.2], [3e-5, 0.3], [4e-5, 0.4], [5e-5, 0.5]], dtype=float),
        np.array([5.0, 1.0, 4.0, 2.0, 3.0], dtype=float),
        step_index=1, tolerance=0.05,
    )
    theory.append_obligation(obs_tiny)
    engine = DialecticalRevisionEngine(u4_empowered_mode=True)
    res = engine._fit_l3_wormhole_morphism(
        theory, c_node, ["v0", "v1"], ["__r0", "__r1"], ("x0", "x1"), [obs_tiny]
    )
    assert res is None or isinstance(res, tuple)


def test_u4_canonicalize_and_concept_lift_skip_out_of_bounds_params() -> None:
    """Regression: `_canonicalize_node_to_concept_spec` and `_propose_concept_lift` must reject out-of-bounds params."""
    theory = GlobalTheoryState()
    nd_sym = TheoryNode(
        node_id="node_huge_sym",
        domain="d_00",
        layer_role="mid_mechanism",
        claim="y = a * x0 / (1 + b * x0)",
        version=1,
        epistemic_status="active",
        metadata={
            "symbolic_mechanism": SymbolicMechanism(
                expression="a * x0 / (1.0 + b * x0)",
                linear_parameters=("a",),
                nonlinear_parameters=("b",),
                parameter_values={"a": -2847.347, "b": 0.5},
            ).to_dict(),
        },
    )
    nd_lin = TheoryNode(
        node_id="node_huge_lin",
        domain="d_01",
        layer_role="mid_mechanism",
        claim="y = -500 * x0 + 300",
        basis_terms=["x0", "1"],
        weights=[-500.0, 300.0],
        version=1,
        epistemic_status="active",
    )
    assert DialecticalRevisionEngine._canonicalize_node_to_concept_spec(nd_sym, allow_linear=True) is None
    assert DialecticalRevisionEngine._canonicalize_node_to_concept_spec(nd_lin, allow_linear=True) is None

    theory.upsert_node(nd_sym)
    x_a = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=float)
    obs_a = _obs("ev_a", "d_00", ("x0",), x_a, -2847.347 * x_a[:, 0] / (1.0 + 0.5 * x_a[:, 0]), step_index=0, tolerance=0.5)
    theory.explain_obligation(obs_a)
    obs_b = _obs("ev_b", "d_02", ("x0",), x_a, 2.0 * x_a[:, 0], step_index=1, tolerance=0.05)
    theory.append_obligation(obs_b)
    engine = DialecticalRevisionEngine(u4_empowered_mode=True)
    props = engine._propose_concept_lift(theory, obs_b, initial_rmse=5.0, from_unify=True)
    assert isinstance(props, list)
