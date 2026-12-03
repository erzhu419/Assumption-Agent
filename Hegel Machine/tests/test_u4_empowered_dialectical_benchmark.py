"""Master Acceptance Test Suite for Stage U4 Empowered Dialectical Benchmark (`Z01–Z12` & `G1–G6`).

Covers every gate required for Stage U4:
  - `Z01`: Tree-vs-Dict exact numerical equivalence (`max_abs_diff == 0.0`) on U4 benchmark tasks;
  - `Z02`: Identical-prefix twin worlds `(world_A, world_B)` produce bit-identical online states & actions
    in BOTH Hegel `11_U4_FullHegel` and `Strong_Online_MemoryArchive`;
  - `Z03`: Domain-ID permutation invariance on `U4LineageSpec` yields identical semantic predictions & utility;
  - `Z04` / `G1`: Noise-tolerant historical contract (`f(x)=x` vs noisy `(1,1.02)`) + destructive edit rejection
    + non-amnesic 3-tier epistemic retention across generations;
  - `Z05` / `G3`: Blanket vs full-reverification 100% parity + fault-injection detection on U4 selective revision;
  - `Z06` / `G4`: Invalid `AICc` (`not_applicable`), Schur-complement unidentified `gamma` on `C_2`,
    gauge ambiguity, and duplicate support de-duplication;
  - `Z07` / `G2`: `evaluate_zero_call_closure_gate` rejects single-candidate uncorroborated pool while accepting
    corroborated known/scaled/permuted reuse at 0 LLM calls;
  - `Z08` / `G5`: `do(pi)` intervention on matched state clone flips legal actions in BOTH improving and degrading
    directions with full `eligible_actions / policy_selected_action / authorized_action / executed_action / override_reason`
    audit, AND `do(H)` alters policy trajectories;
  - `Z09` / `G6`: `mutate_u4_private_truth` produces 0% change to online training state, actions, and calls;
  - `Z10`: Failed queries, failed fits, retries, unknown usage (`paused_unknown_usage`, `conserved=False`),
    budget exhaustion, retired-account block, and `non_llm_work` all enter the ledger cleanly;
  - `Z11`: Exact zero interaction (`I == 0.0`) and `0.05 vs 0.049999` MCID boundary tests;
  - `Z12` + E2E: Episode timeline reconstruction (`observation_time_step < revision_time_step < prediction_time_step < scoring_time_step`,
    strictly monotonic `state_version`, `Offline_FullHistoryBatch` never pooled with online), plus end-to-end mock
    Stage 1 + Stage 2 + `--resume` (`0` extra calls) + `--seal` (`SHA256SUMS.txt`) + `small/medium/large` scale smoke.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hegel_machine.cognition.m11_contracts import (
    ConceptContract,
    SymbolicMechanism,
    TheoryNode,
    U4_EPISTEMIC_TIERS,
    WorldObservation,
)
from hegel_machine.cognition.m11_dialectical_engine import (
    CandidateProposal,
    DialecticalRevisionEngine,
)
from hegel_machine.cognition.m11_revision_blanket import (
    audit_blanket_with_fault_injection,
    compute_selective_propagation_sets,
    verify_blanket_equivalence_with_full_reverify,
)
from hegel_machine.cognition.m11_theory_state import (
    GlobalTheoryState,
    analyze_parameter_identifiability,
    compute_aicc_safe,
    fit_joint_shared_mechanism,
    fit_symbolic_regularized,
)

import run_u4_empowered_dialectical_benchmark as u4r
import u4_benchmark_worlds as u4w
import u4_external_baselines as u4ext


def _make_obs(
    eid: str, domain: str, fnames: tuple[str, ...], x_arr: np.ndarray, y_arr: np.ndarray,
    *, step_index: int = 0, tolerance: float = 0.05,
) -> WorldObservation:
    mat = np.asarray(x_arr, dtype=float)
    if mat.ndim == 1:
        mat = mat.reshape(-1, 1)
    return WorldObservation(
        evidence_id=eid,
        step_index=step_index,
        domain=domain,
        feature_names=fnames,
        x_rows=tuple(tuple(float(v) for v in row) for row in mat),
        y_values=tuple(float(v) for v in np.asarray(y_arr, dtype=float).reshape(-1)),
        tolerance=tolerance,
    )


# ============================================================================
# Z01: Tree-vs-Dict Exact Numerical Equivalence (`max_abs_diff == 0.0`)
# ============================================================================


def test_z01_tree_vs_dict_exact_zero_diff_on_u4_benchmark_tasks() -> None:
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    fam_a_doms = [
        d for d, r in sorted(spec.private_truth.domain_roles.items())
        if r in {"family_a_relift", "family_a_sentinel"}
    ]
    obs_by_dom = {ep.observations[-1].domain: ep.observations[-1] for ep in spec.episodes}
    d0, d1 = fam_a_doms[0], fam_a_doms[1]
    obs0, obs1 = obs_by_dom[d0], obs_by_dom[d1]

    # Joint multi-domain estimation across two U4 benchmark domains in Tree vs Dict
    th = GlobalTheoryState()
    c_u4 = ConceptContract(
        concept_id="c_u4_z01",
        version=1,
        input_roles=("__a0", "__a1"),
        body_ir="(__a0 / (1.0 + p_b * __a0)) + p_m * __a0 * __a1",
        parameter_names=("p_b", "p_m"),
        parameter_values={"p_b": 1.1, "p_m": 0.9},
        parameter_constraints={"p_b": (0.1, 8.0), "p_m": (-5.0, 5.0)},
        epistemic_status="active",
        scope_tier="global",
    )
    th.register_concept_node(c_u4)
    bounds = {"p_b": (0.1, 8.0), "p_m": (-5.0, 5.0), "loc_a": (-20.0, 20.0), "loc_c": (-10.0, 10.0)}

    joint_tree = fit_joint_shared_mechanism(
        domain_datasets={d0: obs0, d1: obs1},
        expression_by_domain="loc_a * c_u4_z01(x0, x1) + loc_c",
        shared_params=("p_b", "p_m"),
        local_params_by_domain={d0: ("loc_a", "loc_c"), d1: ("loc_a", "loc_c")},
        param_bounds=bounds,
        concept_registry=th.active_concept_index(),
    )
    joint_dict = fit_joint_shared_mechanism(
        domain_datasets={d1: obs1, d0: obs0},
        expression_by_domain="loc_a * ((x0 / (1.0 + p_b * x0)) + p_m * x0 * x1) + loc_c",
        shared_params=("p_b", "p_m"),
        local_params_by_domain={d1: ("loc_a", "loc_c"), d0: ("loc_a", "loc_c")},
        param_bounds=bounds,
    )
    assert joint_tree["ok"] and joint_dict["ok"]
    for p in ("p_b", "p_m"):
        assert abs(joint_tree["shared_params"][p] - joint_dict["shared_params"][p]) == 0.0

    # Sparse nested calibration task (`n_cal = 3`) in Hegel Tree vs U4MemoryArchiveState Dict
    ncal_task = spec.nested_calibration_tasks[0]
    cal_obs = ncal_task.calibration_by_n[3]
    probe = ncal_task.probes[0]

    th.register_concept_node(replace(c_u4, version=2, parameter_values=dict(joint_tree["shared_params"])))
    fit_tree = fit_symbolic_regularized(
        expression="loc_a * c_u4_z01(x0, x1) + loc_c",
        feature_names=cal_obs.feature_names,
        x_rows=cal_obs.x_rows,
        y_values=cal_obs.y_values,
        param_names=("p_b", "p_m", "loc_a", "loc_c"),
        param_bounds=bounds,
        param_init=dict(joint_tree["shared_params"]),
        prior_mean=joint_tree["shared_params"],
        prior_precision_sqrt=joint_tree["prior_precision_sqrt"],
        prior_param_names=("p_b", "p_m"),
        noise_sigma=cal_obs.tolerance,
        max_nfev=250,
        seed=11,
        concept_registry=th.active_concept_index(),
        shared_param_names=("p_b", "p_m"),
    )
    th.register_concept_node(
        replace(c_u4, version=3, parameter_values={k: fit_tree["params"][k] for k in ("p_b", "p_m")})
    )
    th.upsert_node(
        TheoryNode(
            node_id="nd_ncal",
            domain=cal_obs.domain,
            layer_role="mid_mechanism",
            claim="loc_a * c_u4_z01(x0, x1) + loc_c",
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="loc_a * c_u4_z01(x0, x1) + loc_c",
                    linear_parameters=("loc_a", "loc_c"),
                    parameter_values={"loc_a": fit_tree["params"]["loc_a"], "loc_c": fit_tree["params"]["loc_c"]},
                ).to_dict(),
                "bound_concept_versions": {"c_u4_z01": 3},
            },
        )
    )

    archive = u4ext.U4MemoryArchiveState()
    archive.shared_models["f_z01"] = {
        "family_id": "f_z01",
        "input_vars": ["v0", "v1"],
        "expression": "(v0 / (1.0 + p_b * v0)) + p_m * v0 * v1",
        "shared_param_names": ["p_b", "p_m"],
        "shared_params": dict(joint_dict["shared_params"]),
        "param_bounds": {"p_b": (0.1, 8.0), "p_m": (-5.0, 5.0)},
        "local_param_bounds": {"loc_a": (-20.0, 20.0), "loc_c": (-10.0, 10.0)},
        "prior_mean": dict(joint_dict["shared_params"]),
        "prior_precision_sqrt": joint_dict["prior_precision_sqrt"],
        "adaptation_mode": "direct",
        "domain_template": "loc_a * {call} + loc_c",
        "local_param_names": ["loc_a", "loc_c"],
    }
    cal_res = archive.calibrate_on_observation(
        cal_obs,
        allow_shared_freeze=False,
        allow_partial_pooling=True,
        allow_local_fallback=False,
        noise_sigma=cal_obs.tolerance,
        max_nfev=250,
        seed=11,
        commit=True,
    )
    assert cal_res["ok"] is True

    pred_tree, _, _ = th.predict_rows(probe.domain, probe.feature_names, probe.x_rows)
    pred_dict = archive.predict_domain(probe.domain, probe.feature_names, np.asarray(probe.x_rows, dtype=float))
    assert float(np.max(np.abs(pred_tree - pred_dict))) == 0.0

    sc_tree = u4r.score_u4_probe_on_theory(th, probe)
    sc_dict = u4ext.score_u4_predictions_on_probe(pred_dict, probe)
    assert sc_tree["utility"] == sc_dict["utility"]
    assert sc_tree["loss"] == pytest.approx(sc_dict["loss"], abs=1e-12)


# ============================================================================
# Z02: Identical-Prefix Twin Worlds (`world_A` vs `world_B`)
# ============================================================================


def test_z02_identical_prefix_twin_worlds_bit_identical_online_states_and_actions() -> None:
    world_a, world_b = u4w.build_identical_prefix_twin_worlds(seed=20400100)
    assert u4w.public_prefix_digest(world_a) == u4w.public_prefix_digest(world_b)
    assert world_a.terminal_probes[-1].y_values != world_b.terminal_probes[-1].y_values

    no_query_proto = {"budget": {"max_active_queries_per_lineage": 0}, "max_active_queries_per_lineage": 0}

    # 1. Hegel 11_U4_FullHegel
    h_a = u4r.run_u4_hegel_stream(world_a, "11_U4_FullHegel", protocol=no_query_proto, transport="mock")
    h_b = u4r.run_u4_hegel_stream(world_b, "11_U4_FullHegel", protocol=no_query_proto, transport="mock")
    assert h_a["final_state_digest"] == h_b["final_state_digest"]
    assert h_a["state_snapshot"] == h_b["state_snapshot"]
    assert [e["executed_action"] for e in h_a["episode_timeline"]] == [e["executed_action"] for e in h_b["episode_timeline"]]
    assert h_a["call_ledger"]["call_count"] == h_b["call_ledger"]["call_count"]
    assert h_a["non_llm_work"]["active_query_attempts"] == 0 and h_b["non_llm_work"]["active_query_attempts"] == 0

    # 2. Strong_Online_MemoryArchive
    m_a = u4ext.run_u4_external_stream(world_a, "Strong_Online_MemoryArchive", protocol=no_query_proto, transport="mock")
    m_b = u4ext.run_u4_external_stream(world_b, "Strong_Online_MemoryArchive", protocol=no_query_proto, transport="mock")
    assert m_a["final_state_digest"] == m_b["final_state_digest"]
    assert m_a["state_snapshot"] == m_b["state_snapshot"]
    assert [e["zero_call_closed"] for e in m_a["episode_timeline"]] == [e["zero_call_closed"] for e in m_b["episode_timeline"]]
    assert m_a["call_ledger"]["call_count"] == m_b["call_ledger"]["call_count"]

    # Unclipped RMSE against private high-regime twin probe genuinely differs while online states match
    twin_pr_a, twin_pr_b = world_a.terminal_probes[-1], world_b.terminal_probes[-1]
    for twin_probe in (twin_pr_a, twin_pr_b):
        abstention = u4ext.score_u4_predictions_on_probe(None, twin_probe, status="abstained")
        assert (abstention["loss"], abstention["utility"]) == (10, 0)
    arch_a = u4ext.U4MemoryArchiveState.from_dict(m_a["state_snapshot"])
    pred_ma = arch_a.predict_domain(twin_pr_a.domain, twin_pr_a.feature_names, twin_pr_a.x_rows)
    assert pred_ma is not None
    assert u4ext.score_u4_predictions_on_probe(pred_ma, twin_pr_a)["rmse"] != u4ext.score_u4_predictions_on_probe(pred_ma, twin_pr_b)["rmse"]

    # With active queries enabled, twin worlds diverge legitimately once queried while remaining zero-leakage
    m_q_a = u4ext.run_u4_external_stream(world_a, "Strong_Online_MemoryArchive", transport="mock")
    m_q_b = u4ext.run_u4_external_stream(world_b, "Strong_Online_MemoryArchive", transport="mock")
    assert m_q_a["final_state_digest"] != m_q_b["final_state_digest"]


# ============================================================================
# Z03: Domain-ID Permutation Invariance
# ============================================================================


def test_z03_domain_id_permutation_invariance_on_u4_lineage_spec() -> None:
    spec_orig = u4w.build_u4_lineage("pilot", 1, scale="small")
    spec_perm = u4w.permute_lineage_domain_ids(spec_orig, perm_seed=91)
    assert [o.domain for o in spec_orig.public_observations()] != [o.domain for o in spec_perm.public_observations()]

    res_orig = u4r.run_u4_hegel_stream(spec_orig, "11_U4_FullHegel", transport="zero_token")
    res_perm = u4r.run_u4_hegel_stream(spec_perm, "11_U4_FullHegel", transport="zero_token")

    assert res_orig["status"] == "completed" and res_perm["status"] == "completed"
    assert res_orig["online_utility_mean"] == pytest.approx(res_perm["online_utility_mean"], abs=1e-6)
    assert res_orig["terminal_utility"] == pytest.approx(res_perm["terminal_utility"], abs=1e-6)
    u_ep_orig = [e["episode_utility"] for e in res_orig["episode_timeline"]]
    u_ep_perm = [e["episode_utility"] for e in res_perm["episode_timeline"]]
    assert np.allclose(u_ep_orig, u_ep_perm, atol=1e-6)


# ============================================================================
# Z04 & G1: Noise-Tolerant Contract + Non-Amnesic 3-Tier Retention
# ============================================================================


def test_z04_noise_tolerant_historical_contract_and_non_amnesic_3tier_retention_g1() -> None:
    th = GlobalTheoryState()
    obs_noisy = _make_obs("ev_n0", "d_00", ("x0",), np.array([[1.0]]), np.array([1.02]), step_index=0, tolerance=0.05)
    nd_init = TheoryNode(node_id="nd_0", domain="d_00", layer_role="mid_mechanism", claim="1.02*x0", basis_terms=["x0"], weights=[1.02])
    th.upsert_node(nd_init)
    th.append_obligation(obs_noisy)
    assert th.explain_obligation(obs_noisy, update_ledger=True).ever_validated is True

    obs_clean = _make_obs("ev_n1", "d_00", ("x0",), np.array([[3.0], [5.0], [7.0]]), np.array([3.0, 5.0, 7.0]), step_index=1, tolerance=0.05)
    th.append_obligation(obs_clean)
    eng = DialecticalRevisionEngine(u4_empowered_mode=True)

    cand_clean = th.clone()
    cand_clean.upsert_node(replace(nd_init, weights=[1.0], version=2, claim="1.0*x0"))
    ev_ok = eng.evaluate_candidate(th, obs_clean, CandidateProposal(action="LocalRefit", candidate_theory=cand_clean, primary_node_id="nd_0"))
    assert ev_ok.gate_passed is True

    cand_destr = th.clone()
    cand_destr.upsert_node(replace(nd_init, weights=[1.18], version=2, claim="1.18*x0"))
    ev_bad = eng.evaluate_candidate(th, obs_clean, CandidateProposal(action="LocalRefit", candidate_theory=cand_destr, primary_node_id="nd_0"))
    assert ev_bad.gate_passed is False
    assert "historical_retention_violated" in ev_bad.gate_reason

    # G1 / U4-A: 00_U4_LocalFixed is NOT amnesic across generation boundaries; all valid domain laws persist with 3-tier tags
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    r00 = u4r.run_u4_hegel_stream(spec, "00_U4_LocalFixed", transport="mock")
    assert r00["status"] == "completed"
    snap00 = r00["state_snapshot"]
    assert snap00["obligation_count"] >= len(spec.episodes)
    assert snap00["active_node_count"] >= 3
    assert snap00["active_concepts"] == {}
    assert snap00["validated_wormhole_count"] == 0
    assert r00["historical_retention_mean"] is not None and r00["historical_retention_mean"] > 0.40
    for nd_entry in snap00["active_nodes"]:
        assert nd_entry["epistemic_tier"] in U4_EPISTEMIC_TIERS


# ============================================================================
# Z05 & G3: Blanket Parity, Unrelated Family Protection, & Fault Injection
# ============================================================================


def test_z05_blanket_parity_and_fault_injection_on_u4_selective_shared_revision_g3() -> None:
    theory = GlobalTheoryState()
    c_a = ConceptContract(concept_id="c_fa", version=1, input_roles=("u0",), body_ir="u0 / (1.0 + 0.2 * u0)", parameter_names=(), epistemic_status="active", scope_tier="global")
    c_b = ConceptContract(concept_id="c_fb", version=1, input_roles=("u0",), body_ir="tanh(u0)", parameter_names=(), epistemic_status="active", scope_tier="global")
    theory.register_concept_node(c_a)
    theory.register_concept_node(c_b)

    for dom_id, w in (("d_00", 2.0), ("d_01", 3.0)):
        theory.upsert_node(TheoryNode(node_id=f"nd_{dom_id}", domain=dom_id, layer_role="mid_mechanism", claim="fa", basis_terms=["c_fa(x0)"], weights=[w], metadata={"bound_concept_versions": {"c_fa": 1}}))
        x = np.array([[0.05], [0.10], [0.15]])
        y = w * (x[:, 0] / (1.0 + 0.2 * x[:, 0] + 0.02 * (x[:, 0] ** 2)))
        obs = _make_obs(f"ev_{dom_id}", dom_id, ("x0",), x, y, tolerance=0.05)
        theory.append_obligation(obs)
        assert theory.explain_obligation(obs).is_currently_validated is True

    for dom_id, w in (("d_02", 1.5), ("d_03", 2.5)):
        theory.upsert_node(TheoryNode(node_id=f"nd_{dom_id}", domain=dom_id, layer_role="mid_mechanism", claim="fb", basis_terms=["c_fb(x0)"], weights=[w], metadata={"bound_concept_versions": {"c_fb": 1}}))
        x = np.array([[0.3], [0.9], [1.5]])
        obs = _make_obs(f"ev_{dom_id}", dom_id, ("x0",), x, w * np.tanh(x[:, 0]), tolerance=0.05)
        theory.append_obligation(obs)
        assert theory.explain_obligation(obs).is_currently_validated is True

    theory.upsert_node(TheoryNode(node_id="nd_d_04", domain="d_04", layer_role="mid_mechanism", claim="unlinked", basis_terms=["x0"], weights=[2.0]))
    obs_u = _make_obs("ev_d_04", "d_04", ("x0",), np.array([[0.1], [0.2]]), np.array([0.2, 0.4]), tolerance=0.05)
    theory.append_obligation(obs_u)
    assert theory.explain_obligation(obs_u).is_currently_validated is True

    sets = compute_selective_propagation_sets(theory, "c_fa", include_unlinked_candidates=True)
    assert sets["affected_domains"] == ["d_00", "d_01"]
    assert sets["unrelated_protected_domains"] == ["d_02", "d_03", "d_04"]
    assert "nd_d_04" in sets["b_inspect_node_ids"] and "nd_d_04" not in sets["b_verify_node_ids"]

    cand = theory.clone(purpose="isolated_branch")
    cand.revise_concept_version("c_fa", replace(c_a, version=2, body_ir="u0 / (1.0 + 0.2 * u0 + 0.02 * (u0 ** 2))"), auto_upgrade_dependents=True)

    # Family B & d_04 strictly untouched
    for p_dom in ("d_02", "d_03", "d_04"):
        p0, _, _ = theory.predict_rows(p_dom, ("x0",), np.array([[0.4], [1.2]]))
        p1, _, _ = cand.predict_rows(p_dom, ("x0",), np.array([[0.4], [1.2]]))
        assert float(np.max(np.abs(p0 - p1))) == 0.0

    eq = verify_blanket_equivalence_with_full_reverify(theory.clone(purpose="isolated_evaluation"), cand.clone(purpose="isolated_evaluation"))
    assert eq["equivalent"] is True and eq["blanket_reverified_count"] == 2 and eq["blanket_reused_count"] == 3

    clean = audit_blanket_with_fault_injection(theory, cand, fault_mode="none")
    assert clean["audit_passed"] is True and clean["v_blanket_over_v_full"] == pytest.approx(0.4, abs=1e-9)

    for fault in ("drop_dependency_edge", "stale_certificate", "skip_cache_invalidation"):
        fa = audit_blanket_with_fault_injection(theory, cand, fault_mode=fault)
        assert fa["defect_detected"] is True and fa["v_blanket_over_v_full"] is None


# ============================================================================
# Z06 & G4: Invalid AICc, Schur Unidentified Gamma, Gauge, & Deduplication
# ============================================================================


def test_z06_invalid_aicc_schur_unidentified_gamma_gauge_and_deduplication_g4() -> None:
    assert compute_aicc_safe(0.02, n=3, k_params=2, include_variance_param=True) == ("not_applicable", None)
    st_ok, val_ok = compute_aicc_safe(0.04, n=14, k_params=2, include_variance_param=True)
    assert st_ok == "applicable" and val_ok is not None and math.isfinite(val_ok)

    x = np.linspace(0.2, 5.0, 60)
    xz_const = np.column_stack([x, np.zeros_like(x)])
    y_c2 = 2.4 * (x / (1.2 + x))
    s_c2 = analyze_parameter_identifiability(
        "(a * x0 / (b + x0)) * (1.0 + gamma * x1)",
        shared_params=("a", "b", "gamma"),
        param_values={"a": 2.4, "b": 1.2, "gamma": 0.8},
        y_values=y_c2,
        residual_sigma=0.05,
        x_rows=xz_const,
        feature_names=("x0", "x1"),
    )
    assert s_c2.identifiability_status["a"] == "identified"
    assert s_c2.identifiability_status["b"] == "identified"
    assert s_c2.identifiability_status["gamma"] == "unidentified"
    assert s_c2.schur_param_eigenvalues["gamma"] == 0.0

    x_g = np.linspace(0.5, 3.0, 8).reshape(-1, 1)
    ds_g = {
        "d_00": {"feature_names": ("x0",), "x_rows": x_g, "y_values": 2.0 * x_g[:, 0], "noise_sigma": 0.05},
        "d_01": {"feature_names": ("x0",), "x_rows": x_g, "y_values": 6.0 * x_g[:, 0], "noise_sigma": 0.05},
    }
    unanch = fit_joint_shared_mechanism(ds_g, "a_d * theta * x0", ("theta",), {"d_00": ("a_d",), "d_01": ("a_d",)}, param_bounds={"theta": (0.1, 20.0), "a_d": (0.1, 20.0)})
    assert unanch["support_summary"].gauge_ambiguity_detected is True
    assert unanch["support_summary"].identifiability_status["theta"] == "unidentified"

    anch = fit_joint_shared_mechanism(ds_g, "a_d * theta * x0", ("theta",), {"d_00": ("a_d",), "d_01": ("a_d",)}, param_bounds={"theta": (0.1, 20.0), "a_d": (0.1, 20.0)}, gauge_anchor_domain="d_00")
    assert anch["support_summary"].gauge_ambiguity_detected is False
    assert anch["support_summary"].identifiability_status["theta"] == "identified"

    x_dup = np.vstack([np.array([[1.0], [2.0]]) for _ in range(12)])
    y_dup = np.tile(np.array([2.5, 4.5]), 12)
    s_dup = analyze_parameter_identifiability("p0 + p1 * x0 + p2 * (x0 ** 2)", shared_params=("p0", "p1", "p2"), param_values={"p0": 0.5, "p1": 2.0, "p2": 0.0}, y_values=y_dup, residual_sigma=0.05, x_rows=x_dup, feature_names=("x0",))
    assert s_dup.unique_support_rows == 2 and s_dup.aicc_status == "not_applicable"


# ============================================================================
# Z07 & G2: Guarded 0-LLM Closure Gate (`evaluate_zero_call_closure_gate`)
# ============================================================================


def test_z07_zero_call_closure_gate_rejects_single_uncorroborated_and_accepts_reuse_g2() -> None:
    eng = DialecticalRevisionEngine(u4_empowered_mode=True, u4_zero_call_closure_enabled=True)
    th = GlobalTheoryState()

    # 1. Single uncorroborated candidate (3 sparse points, marginal RMSE = 0.042 > 0.5*tol=0.025) -> MUST REJECT!
    obs_sparse = _make_obs("ev_sp", "d_00", ("x0",), np.array([[0.2], [0.4], [0.6]]), np.array([0.2, 0.4, 0.64]), tolerance=0.05)
    cand_single = th.clone()
    cand_single.upsert_node(TheoryNode(node_id="nd_s", domain="d_00", layer_role="mid_mechanism", claim="x0", basis_terms=["x0"], weights=[1.0], metadata={"uncorroborated_extrapolation": True}))
    prop_single = CandidateProposal(action="Specialize", candidate_theory=cand_single, primary_node_id="nd_s", gate_passed=True, gate_reason="ok", new_rmse=0.042, history_loss=0.0, k_free_target=3)
    gate_single = eng.evaluate_zero_call_closure_gate([prop_single], th, obs_sparse)
    assert gate_single["distinct_passing_count"] == 1
    assert gate_single["g_uncertainty"] is False
    assert gate_single["passed"] is False

    # 2. Corroborated incumbent Reuse -> ACCEPTS at 0 LLM calls!
    th_inc = GlobalTheoryState()
    th_inc.upsert_node(TheoryNode(node_id="nd_inc", domain="d_01", layer_role="mid_mechanism", claim="2*x0", basis_terms=["x0"], weights=[2.0]))
    obs_revisit = _make_obs("ev_rev", "d_01", ("x0",), np.array([[0.5], [1.0], [1.5], [2.0]]), np.array([1.0, 2.0, 3.0, 4.0]), tolerance=0.05)
    prop_reuse = CandidateProposal(action="Reuse", candidate_theory=th_inc.clone(), primary_node_id="nd_inc", gate_passed=True, gate_reason="ok", new_rmse=0.005, history_loss=0.0)
    gate_reuse = eng.evaluate_zero_call_closure_gate([prop_reuse], th_inc, obs_revisit)
    assert gate_reuse["passed"] is True
    assert gate_reuse["unambiguous_fast_path"] is True

    # 3. Corroborated Unify donor transfer -> ACCEPTS at 0 LLM calls!
    cand_unify = th_inc.clone()
    cand_unify.upsert_node(TheoryNode(node_id="nd_u", domain="d_02", layer_role="mid_mechanism", claim="transfer", basis_terms=["x0"], weights=[3.0]))
    obs_trans = _make_obs("ev_tr", "d_02", ("x0",), np.array([[0.5], [1.0], [1.5], [2.0]]), np.array([1.5, 3.0, 4.5, 6.0]), tolerance=0.05)
    prop_unify = CandidateProposal(action="Unify", candidate_theory=cand_unify, primary_node_id="nd_u", gate_passed=True, gate_reason="ok", new_rmse=0.008, history_loss=0.0, donor_support_rows=12, k_free_target=1)
    gate_unify = eng.evaluate_zero_call_closure_gate([prop_unify], th_inc, obs_trans)
    assert gate_unify["passed"] is True

    # End-to-end stream check: corroborated revisits/transfers close at 0 LLM calls in mock stream
    spec = u4w.build_u4_lineage("pilot", 3, scale="small")
    r11 = u4r.run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="mock")
    assert r11["successful_zero_call_closure_rate"] > 0.0
    assert r11["call_ledger"]["call_count"] < len(spec.episodes)


# ============================================================================
# Z08 & G5: Bidirectional `do(pi)` Intervention + `do(H)` Policy Trajectory
# ============================================================================


def test_z08_do_pi_bidirectional_flip_with_audit_and_do_h_alters_policy_trajectories_g5() -> None:
    spec = u4w.build_u4_lineage("pilot", 1, scale="small")
    undet_ep_idx = next(
        ep.episode_index for ep in spec.episodes
        if spec.private_truth.domain_roles.get(ep.observations[-1].domain) == "underdetermined"
    )
    # Build matched state with two competing concepts (`c_a` vs `c_b`) that tie on `z == 0` but diverge on `z != 0`
    state = GlobalTheoryState()
    bp = spec.private_truth.base_params
    a_v, b_v, uc_v = float(bp["a"]), float(bp["b"]), float(bp["u_c"])
    ga_v, gb_v, ma_v, mb_v = float(bp["gamma_a"]), float(bp["gamma_b"]), float(bp["m_a"]), float(bp["m_b"])
    core_ir = f"({a_v} * __a0) / (1.0 + {b_v} * __a0)" if spec.private_truth.variant == 0 else f"{a_v} * tanh({b_v} * __a0)"

    c_a = ConceptContract(
        concept_id="c_z08_a", version=1, input_roles=("__a0", "__a1"),
        body_ir=f"{core_ir} - {ga_v} * (maximum(__a0 - {uc_v}, 0.0) ** 2) + {ma_v} * __a0 * __a1",
        parameter_names=(), epistemic_status="active", scope_tier="global",
    )
    c_b = ConceptContract(
        concept_id="c_z08_b", version=1, input_roles=("__a0", "__a1"),
        body_ir=f"{core_ir} + {gb_v} * maximum(__a0 - {uc_v}, 0.0) + {mb_v} * __a0 * (__a1 ** 2)",
        parameter_names=(), epistemic_status="active", scope_tier="global",
    )
    state.register_concept_node(c_a)
    state.register_concept_node(c_b)

    # Seed two donor domains so `ConceptInstantiate`/`Unify` proposes BOTH competing models on `d_undet`!
    other_doms = [d for d in sorted(spec.oracle.allowed_domains()) if d != spec.episodes[undet_ep_idx].observations[-1].domain]
    for idx_d, (cid, d_id) in enumerate((("c_z08_a", other_doms[0]), ("c_z08_b", other_doms[1]))):
        state.upsert_node(
            TheoryNode(
                node_id=f"donor_{idx_d}", domain=d_id, layer_role="mid_mechanism", claim=f"A * {cid}(x0, x1)",
                metadata={
                    "symbolic_mechanism": SymbolicMechanism(expression=f"A * {cid}(x0, x1) + c0", linear_parameters=("A", "c0"), parameter_values={"A": 1.0, "c0": 0.0}).to_dict(),
                    "bound_concept_versions": {cid: 1},
                },
            )
        )

    # Policy A: aggressive active-query disambiguator; Policy B: passive query-averse policy
    pi_query = u4r.build_u4_calibrated_initial_policy()
    pi_query.query_trigger_threshold = 0.01
    for fam in pi_query.operator_families:
        pi_query.empirical_pass_prior[fam] = 0.95 if fam == "AcquireObservation" else 0.20
        pi_query.empirical_utility_over_cost_prior[fam] = 0.95 if fam == "AcquireObservation" else 0.20

    pi_passive = u4r.build_u4_calibrated_initial_policy()
    pi_passive.query_trigger_threshold = 1e6
    for fam in pi_passive.operator_families:
        pi_passive.empirical_pass_prior[fam] = 0.01 if fam == "AcquireObservation" else 0.90
        pi_passive.empirical_utility_over_cost_prior[fam] = 0.01 if fam == "AcquireObservation" else 0.90

    # Direction 1 (`pi_query` vs `pi_passive`) & Direction 2 (`pi_passive` vs `pi_query`)
    swap_improve = u4r.run_u4_do_pi_intervention(spec, state, episode_index=undet_ep_idx, pi_a=pi_query, pi_b=pi_passive)
    swap_degrade = u4r.run_u4_do_pi_intervention(spec, state, episode_index=undet_ep_idx, pi_a=pi_passive, pi_b=pi_query)

    assert swap_improve["action_flipped"] is True
    assert swap_improve["pi_a"]["queries_used"] > swap_improve["pi_b"]["queries_used"]
    eff_pos, eff_neg = (swap["utility_delta_a_minus_b"] for swap in (swap_improve, swap_degrade))
    assert abs(eff_pos) > 1e-6 and abs(eff_neg) > 1e-6
    assert swap_improve["utility_delta_a_minus_b"] == pytest.approx(-swap_degrade["utility_delta_a_minus_b"], abs=1e-9)
    for side in (swap_improve["pi_a"], swap_improve["pi_b"]):
        for req_key in ("eligible_actions", "policy_selected_action", "authorized_action", "executed_action", "override_reason"):
            assert req_key in side
        assert len(side["eligible_actions"]) >= 1

    # Budget-exhausted override audit (`max_active_queries_per_lineage = 0`)
    swap_exhausted = u4r.run_u4_do_pi_intervention(
        spec, state, episode_index=undet_ep_idx, pi_a=pi_query, pi_b=pi_passive,
        budget_overrides={"max_active_queries_per_lineage": 0, "max_active_queries_per_generation": 0, "max_active_queries_per_step": 0},
    )
    assert swap_exhausted["pi_a"]["queries_used"] == 0

    # `do(H^+)` vs `do(H^-)` alters executed features & policy trajectories (`G5`)
    do_h = u4r.run_u4_do_h_intervention(spec, state, u4r.build_u4_calibrated_initial_policy(), generation_index=0)
    assert do_h["features_changed"] is True
    assert do_h["policy_trajectory_altered"] is True


# ============================================================================
# Z09 & G6: Private-Truth Mutation Invariance (`0%` Training Change)
# ============================================================================


def test_z09_mutate_u4_private_truth_zero_training_change_g6() -> None:
    spec_true = u4w.build_u4_lineage("pilot", 0, scale="small")
    spec_mut = u4w.mutate_u4_private_truth(spec_true, scale=3.5)

    # 1. Hegel `11_U4_FullHegel`
    h_true = u4r.run_u4_hegel_stream(spec_true, "11_U4_FullHegel", transport="mock")
    h_mut = u4r.run_u4_hegel_stream(spec_mut, "11_U4_FullHegel", transport="mock")
    assert h_true["final_state_digest"] == h_mut["final_state_digest"]
    assert h_true["state_snapshot"] == h_mut["state_snapshot"]
    assert [e["executed_action"] for e in h_true["episode_timeline"]] == [e["executed_action"] for e in h_mut["episode_timeline"]]
    assert h_true["call_ledger"]["call_count"] == h_mut["call_ledger"]["call_count"]
    assert h_true["non_llm_work"]["active_query_attempts"] == h_mut["non_llm_work"]["active_query_attempts"]
    assert h_true["online_utility_mean"] != h_mut["online_utility_mean"]
    assert h_true["terminal_utility"] != h_mut["terminal_utility"]

    # 2. `Strong_Online_MemoryArchive`
    m_true = u4ext.run_u4_external_stream(spec_true, "Strong_Online_MemoryArchive", transport="mock")
    m_mut = u4ext.run_u4_external_stream(spec_mut, "Strong_Online_MemoryArchive", transport="mock")
    assert m_true["final_state_digest"] == m_mut["final_state_digest"]
    assert m_true["call_ledger"]["call_count"] == m_mut["call_ledger"]["call_count"]
    assert m_true["terminal_utility"] != m_mut["terminal_utility"]


# ============================================================================
# Z10: Failed Queries/Fits, Retries, Unknown Usage, Budget Cap, Account Safety
# ============================================================================


def test_z10_failed_queries_failed_fits_retries_unknown_usage_budget_and_account_guards(tmp_path: Path, monkeypatch) -> None:
    # 1. Retired account `"erzhu419-me"` blocked & worker cap > 8 rejected
    with pytest.raises(ValueError, match="erzhu419-me"):
        u4r.parse_u4_codex_accounts("erzhu419-gmail,erzhu419-me")
    assert u4r.parse_u4_codex_accounts(None) == ("erzhu419-gmail", "zl701465")
    with pytest.raises(ValueError, match="max-workers-per-account"):
        u4r.resolve_u4_max_workers_per_account(9)

    spec = u4w.build_u4_lineage("pilot", 0, scale="small")

    # 2. Budget exhaustion (`max_calls_per_lineage = 2`) stops cleanly without exceeding cap
    scales = []
    base_mock = u4r.make_u4_mock_response_fn(allow_concept_invention=True)
    def capture_bounds(*args):
        response = base_mock(*args)
        for patch in response["patches"]:
            if "loc_s" in patch["nonlinear_parameters"]:
                scales.append([(b["low"], b["high"]) for b in patch["parameter_constraints"] if b["param"] == "loc_s"])
        return response
    r_cap = u4r.run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="mock", max_calls_per_lineage=2, mock_response_fn=capture_bounds)
    assert scales and all(bounds == [(0.2, 4.0)] for bounds in scales)
    assert r_cap["call_ledger"]["call_count"] <= 2
    assert r_cap["non_llm_work"]["budget_exhaustion"] == "max_calls_per_lineage_exhausted"
    assert r_cap["non_llm_work"]["fits"] >= len(spec.episodes)
    assert r_cap["non_llm_work"]["verifications"] > 0

    # 3. Retry accounting (`max_retries=1`: 1st attempt malformed response with known usage -> 2nd succeeds)
    attempt_counter = {"n": 0}
    good_mock = u4r.make_u4_mock_response_fn(allow_concept_invention=True)

    from hegel_machine.cognition.m11_live_llm_bridge import _CliAttemptOutput
    def isolated_reply(self, *, sandbox_dir, stdin_payload):
        assert u4r.os.environ["CODEX_ROUTER_ACCOUNT"] == "zl701465"
        attempt_counter["n"] += 1
        valid = good_mock(sandbox_dir, json.loads(stdin_payload))
        content = "{broken_json" if attempt_counter["n"] == 1 else json.dumps({"patches": valid["patches"], "scientific_rationale": "public"})
        usage = {"input_tokens": 500, "cached_input_tokens": 0, "output_tokens": 40}
        return _CliAttemptOutput(returncode=0, bwrap_kernel_isolated=True, response=content,
                                 stdout=json.dumps({"type": "turn.completed", "usage": usage}))
    monkeypatch.setattr(u4r.IsolatedGPTTheoryProposer, "_invoke_codex_sandbox", isolated_reply)
    r_retry = u4r.run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="live", account_name="zl701465", max_retries=1, max_calls_per_lineage=1, out_dir=tmp_path)
    assert r_retry["status"] == "completed"
    receipt, = r_retry["raw_call_receipts"]
    assert [attempt["status"] for attempt in receipt["attempt_receipts"]] == ["malformed_json", "ok"]
    assert receipt["prompt_tokens"] == 1000 and attempt_counter["n"] == 2

    # 4. Unknown usage (`usage=None`) pauses fail-closed (`status="paused_unknown_usage"`, `conserved=False`)
    def _unknown_usage_mock(sandbox_dir: Path, host_ctx: dict[str, Any]) -> dict[str, Any]:
        res = good_mock(sandbox_dir, host_ctx)
        return {"patches": res["patches"], "usage": None}

    r_unk = u4r.run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="mock", mock_response_fn=_unknown_usage_mock)
    assert r_unk["status"] == "paused_unknown_usage"
    assert r_unk["unknown_usage_count"] >= 1
    gates_unk = u4r.evaluate_u4_gates([r_unk], {"conserved": False}, {}, {})
    assert gates_unk["contract_integrity_gate"]["passed"] is False


# ============================================================================
# Z11: Exact Zero Interaction (`I == 0.0`) & `0.05 vs 0.049999` MCID Boundary
# ============================================================================


def test_z11_exact_zero_interaction_and_mcid_boundary() -> None:
    # Exact zero interaction: U_11 - U_10 - U_01 + U_00 == 0 across all lineages
    scores_zero = {
        f"l_{i:02d}": {
            "00_U4_LocalFixed": 0.50 + 0.01 * i,
            "10_U4_StructureFixed": 0.62 + 0.01 * i,
            "01_U4_LocalPolicy": 0.55 + 0.01 * i,
            "11_U4_FullHegel": 0.67 + 0.01 * i,
        }
        for i in range(8)
    }
    fac = u4r.compute_u4_factorial_contrasts(scores_zero)
    inter = fac["interaction"]
    assert inter["mean"] == 0.0
    assert inter["bootstrap"]["ci95_low"] == 0.0
    assert inter["bootstrap"]["ci95_high"] == 0.0
    assert inter["decision_outcome"] == "inconclusive_direction"
    assert inter["mcid_005_supported"] is False

    # Exact MCID boundary: +0.050000 supported vs +0.049999 NOT supported
    base = [0.70, 0.72, 0.75, 0.78, 0.80, 0.82]
    c_pass = u4r.compute_u4_paired_contrast([round(v + 0.05, 6) for v in base], base)
    c_fail = u4r.compute_u4_paired_contrast([round(v + 0.049999, 6) for v in base], base)
    assert c_pass["mcid_005_supported"] is True
    assert c_fail["mcid_005_supported"] is False


# ============================================================================
# Z12 + End-to-End Mock Stage 1, Stage 2, `--resume`, `--seal`, & Scale Smoke
# ============================================================================


def test_z12_timeline_causality_and_end_to_end_stage1_stage2_resume_seal_and_scale_smoke(tmp_path: Path) -> None:
    # 1. End-to-end Stage 1 (`11_U4_FullHegel`, `Strong_Online_MemoryArchive`, `Online_PrefixFullHistory`, `Offline_FullHistoryBatch`)
    s1_dir = tmp_path / "u4_stage1"
    sum_s1 = u4r.run_u4_benchmark(
        out_dir=s1_dir,
        suite="pilot",
        stage="stage1_external",
        mode="mock",
        lineage_indices="0",
        scale="small",
        workers=1,
        seal=False,
    )
    assert sum_s1["status"] == "completed"
    assert sum_s1["pilot_descriptive_only"] is True
    assert sum_s1["cost"]["conservation"]["conserved"] is True
    assert sum_s1["gates"]["contract_integrity_gate"]["passed"] is True

    # Z12 checks: online vs offline separation & strict timeline causality
    offline_row = next(r for r in sum_s1["streams"] if r["arm"] == "Offline_FullHistoryBatch")
    assert offline_row["is_online"] is False
    assert offline_row["online_utility_mean"] is None
    assert all("Offline_FullHistoryBatch" not in k for k in sum_s1["primary_contrasts"])

    for r in sum_s1["streams"]:
        assert u4r.verify_u4_timeline_causality(r) == []
        if r["is_online"]:
            episodes = r["episode_timeline"]
            assert r["online_utility_mean_exact"] == u4ext.exact_mean(e["episode_utility"] for e in episodes)
            assert all(len(e["producing_state_digest"]) == 64 for e in episodes)
            if r["arm"] in ("11_U4_FullHegel", "Strong_Online_MemoryArchive", "Online_PrefixFullHistory"):
                assert all(e["zero_call_closed"] == (not e["llm_calls_in_episode"] and e["step_valid"] and e["zero_call_gate_passed"]) for e in episodes)
            assert len(r["episode_timeline"]) == 8
            assert r["online_utility_mean"] is not None
            assert set(r["nested_calibration_curve"]["by_n_cal"].keys()) == {"2", "3", "4", "8", "16"}

    # Idempotent `--resume` + `--seal`: `0` extra LLM calls and verified `SHA256SUMS.txt`
    calls_before = sum_s1["cost"]["total"]["call_count"]
    sum_s1_resumed = u4r.run_u4_benchmark(
        out_dir=s1_dir,
        suite="pilot",
        stage="stage1_external",
        mode="mock",
        lineage_indices="0",
        scale="small",
        workers=1,
        resume=True,
        seal=True,
    )
    assert sum_s1_resumed["cost"]["total"]["call_count"] == calls_before
    assert (s1_dir / "u4_summary.json").is_file()
    assert (s1_dir / "u4_report.md").is_file()
    assert (s1_dir / "u4_call_receipts.jsonl").is_file()
    assert u4r.verify_u4_sha256sums(s1_dir) >= 4
    json.loads((s1_dir / "u4_summary.json").read_text(encoding="utf-8"))

    with pytest.raises(u4r.U4ProtocolError, match="sealed"):
        u4r.run_u4_benchmark(out_dir=s1_dir, resume=True)

    # 2. End-to-end Stage 2 (`00_U4_LocalFixed`, `10_U4_StructureFixed`, `01_U4_LocalPolicy`, `Online_SelfRefine`)
    s2_dir = tmp_path / "u4_stage2"
    with pytest.raises(u4r.U4ProtocolError, match="stage1-dir"):
        u4r.run_u4_benchmark(out_dir=s2_dir, stage="stage2_ablations", mode="zero_token")

    # 3. Zero-token scale diagnostics smoke (`small=8 / medium=24 / large=96`)
    ladder = u4w.build_u4_scale_ladder_suite(0)
    scale_sub = {k: ladder[k] for k in ("small", "medium", "large")}
    diag = u4r.run_u4_scale_diagnostics(scale_sub)
    assert diag["paid_llm_calls"] == 0
    sc = diag["scales"]
    assert sc["small"]["n_episodes"] == 8
    assert sc["medium"]["n_episodes"] == 24
    assert sc["large"]["n_episodes"] == 96
    assert sc["small"]["serialized_prefix_tokens"] < sc["medium"]["serialized_prefix_tokens"] < sc["large"]["serialized_prefix_tokens"]
    for k in ("small", "medium", "large"):
        assert sc[k]["llm_calls"] == 0
        assert sc[k]["fits"] >= sc[k]["n_episodes"]
        assert sc[k]["verifications"] > 0


def _prediction_evidence():
    return {"producing_state_digest": "b"*64, **u4w.episode_prediction_digests([{"probe_id": "p", "prediction_digest": "a"*64}])}


def test_exact_screen_and_gate_evidence():
    primary = "11_U4_FullHegel_minus_Strong_Online_MemoryArchive"
    secondary = "11_U4_FullHegel_minus_Online_PrefixFullHistory"
    timeline = [{"observation_time_step": 4*i, "revision_time_step": 4*i+1, "prediction_time_step": 4*i+2,
                 "scoring_time_step": 4*i+3, "state_version": i+1, "producing_state_version": i+1,
                 **_prediction_evidence(), "zero_call_closed": True} for i in range(2)]
    row = {"arm": "11_U4_FullHegel", "status": "completed", "episode_timeline": timeline,
           "structural_revision_count": 1, "state_snapshot": {"validated_wormhole_count": 1}, "call_ledger": {"call_count": 1}}
    def gates(row, values, expected=1):
        contrasts = {primary: u4r.compute_u4_paired_contrast(values, [0]*4), secondary: {"per_lineage": [-1]*4, "mean": -1}}
        return u4r.evaluate_u4_gates([row], {"conserved": True}, contrasts, {primary: 1}, expected_streams=expected)
    exact = gates(row, [0.02]*3 + [0.019999])["stage1_investment_screening_gate"]
    assert not exact["passed"] and exact["by_baseline"][primary]["mean_delta"] == 0.01999975
    assert gates(row, [0.02]*4)["stage1_investment_screening_gate"]["passed"]
    for invalid in ({"episode_timeline": []}, {"blanket_audit_failures": 1}, {"episode_timeline": [dict(e, zero_call_closed=False) for e in timeline]}):
        assert not gates(row | invalid, [1]*4)["contract_integrity_gate"]["passed"]
    assert not gates(row, [1]*4, expected=2)["contract_integrity_gate"]["passed"]


def test_cli_opt_in_and_live_guards(tmp_path, monkeypatch):
    accounts = "erzhu419-gmail,zl701465,erzhu419-me"
    captured = {}
    def benchmark(**kwargs):
        captured.update(kwargs)
        raise StopIteration
    monkeypatch.setattr(u4r, "run_u4_benchmark", benchmark)
    with pytest.raises(StopIteration):
        u4r.main(["--output-dir", str(tmp_path), "--allow-retired-accounts", "--codex-accounts", accounts])
    assert u4r.parse_u4_codex_accounts(captured["codex_accounts"], allow_retired=captured["allow_retired_accounts"]) == tuple(accounts.split(","))
    with pytest.raises(ValueError, match="Unknown"):
        u4r.parse_u4_codex_accounts("other", allow_retired=True)
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    for stream, arm in ((u4r.run_u4_hegel_stream, "11_U4_FullHegel"), (u4ext.run_u4_external_stream, "Online_SelfRefine")):
        with pytest.raises(ValueError, match="bwrap"):
            stream(spec, arm, transport="live", use_bwrap_isolation=False)
        with pytest.raises(ValueError, match="Retired"):
            stream(spec, arm, transport="live", account_name="erzhu419-me")


def test_interrupted_hegel_intent_pauses_without_dispatch(tmp_path):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    arm = "11_U4_FullHegel"
    path = tmp_path / "checkpoints/calls" / f"{spec.lineage_id}__{arm}" / "intents/i0001_1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"call_uuid": "interrupted", "attempt_uuid": "lost", "call_seq": 1}))
    result = u4r.run_u4_hegel_stream(spec, arm, out_dir=tmp_path, mock_response_fn=lambda *_: pytest.fail("orphan redispatched"))
    assert result["status"] == "paused_unknown_usage" and result["unknown_usage_count"] == 1


def _paused_worker(job):
    return {"status": "paused_unknown_usage"}


def test_dispatch_stops_on_pause_and_manifest_coverage(tmp_path, monkeypatch):
    monkeypatch.setattr(u4r, "_execute_single_u4_job", _paused_worker)
    rows, _ = u4r._dispatch_u4_jobs_bounded([()] * 4, workers=1, accounts=("zl701465",), max_workers_per_account=1)
    assert rows == [{"status": "paused_unknown_usage"}]
    (tmp_path / "a").write_text("a")
    manifest = u4r._seal_directory_sha256(tmp_path)
    (tmp_path / "b").write_text("b")
    with pytest.raises(u4r.U4ProtocolError, match="coverage"):
        u4r.verify_u4_sha256sums(tmp_path)
    manifest.write_text("")
    with pytest.raises(u4r.U4ProtocolError, match="Empty"):
        u4r.verify_u4_sha256sums(tmp_path)


def test_stage2_imports_only_sealed_passing_stage1_pairs(tmp_path, monkeypatch):
    scores = {"11_U4_FullHegel": .8, "10_U4_StructureFixed": .6, "01_U4_LocalPolicy": .5, "00_U4_LocalFixed": .4}
    exact_scores, isolation_failures = {}, set()
    def dispatch(jobs, **kwargs):
        rows = []
        for spec, arm, _, out in jobs:
            online = not arm.startswith("Offline_")
            timeline = [{"observation_time_step": 4*i, "revision_time_step": 4*i+1, "prediction_time_step": 4*i+2,
                         "scoring_time_step": 4*i+3, "state_version": i+1, "producing_state_version": i+1,
                         **_prediction_evidence(), "step_valid": True, "fits_in_episode": 1} for i in range(len(spec.episodes))]
            call = {"call_uuid": f"{spec.lineage_id}-{arm}", "usage_known": True, "prompt_tokens": 10, "cached_tokens": 0,
                    "completion_tokens": 0, "scope1_v2_cost_units": 10, "attempt_count": 1, "attempt_receipts": [], "bwrap_kernel_isolated": True}
            path = Path(out) / "checkpoints/calls" / f"{spec.lineage_id}__{arm}" / "c0001.json"
            disk = (call | {"status": "isolation_failure"}) if arm in isolation_failures else call
            u4r.write_json_checkpoint(path, disk)
            rows.append({"lineage_id": spec.lineage_id, "arm": arm, "is_online": online, "status": "completed",
                         "online_utility_mean": scores.get(arm, .3) if online else None, "terminal_utility": .5,
                         "episode_timeline": timeline if online else [], "non_llm_work": {}, "raw_call_receipts": [call],
                         "structural_revision_count": 1, "state_snapshot": {"active_concepts": {"a": 1}},
                         "call_ledger": {"call_count": 1}, "online_utility_mean_exact": exact_scores.get(arm, str(scores.get(arm, .3))) if online else None})
        return rows, {}
    monkeypatch.setattr(u4r, "_dispatch_u4_jobs_bounded", dispatch)
    opts = {"mode": "mock", "scale": "small", "lineage_indices": "0"}
    stage1 = tmp_path / "stage1"
    prior = u4r.run_u4_benchmark(out_dir=stage1, seal=True, **opts)
    assert prior["gates"]["stage1_investment_screening_gate"]["passed"]
    result = u4r.run_u4_benchmark(out_dir=tmp_path / "stage2", stage="stage2_ablations", stage1_dir=stage1, **opts)
    factorial = result["secondary_contrasts"]["hegel_2x2_factorial"]
    assert factorial["interaction"]["mean"] == .1
    assert [factorial["secondary"]["11_minus_" + code]["mean"] for code in ("10", "01", "00")] == [.2, .3, .4]
    assert len(result["streams"]) == 4
    with pytest.raises(u4r.U4ProtocolError, match="stage1-dir"):
        u4r.run_u4_benchmark(out_dir=tmp_path / "live", mode="live", stage="stage2_ablations")
    for destination in (stage1, stage1 / "nested"):
        with pytest.raises(u4r.U4ProtocolError, match="outside sealed"):
            u4r.run_u4_benchmark(out_dir=destination, stage="stage2_ablations", stage1_dir=stage1, **opts)
        u4r.verify_u4_sha256sums(stage1)
    live_opts = dict(opts, mode="live", suite="dev")
    live_prior = tmp_path / "simulated_live_dev"
    u4r.run_u4_benchmark(out_dir=live_prior, seal=True, **live_opts)
    with pytest.raises(u4r.U4ProtocolError, match="four screened"):
        u4r.run_u4_benchmark(out_dir=tmp_path / "live2", stage="stage2_ablations", stage1_dir=live_prior, **live_opts)
    four_dev = dict(live_opts, lineage_indices="0,1,2,3")
    dev_seal = tmp_path / "four_dev"
    prior = u4r.run_u4_benchmark(out_dir=dev_seal, seal=True, **four_dev)
    assert prior["n_lineages"] == 4 and prior["gates"]["stage1_investment_screening_gate"]["passed"]
    with pytest.raises(u4r.U4ProtocolError, match="pilot"):
        u4r.run_u4_benchmark(out_dir=tmp_path / "blocked_dev", stage="stage2_ablations", stage1_dir=dev_seal, **four_dev)
    four_conf = dict(opts, mode="live", suite="confirmation", lineage_indices="0,1,2,3")
    conf_seal = tmp_path / "four_conf"
    conf_prior = u4r.run_u4_benchmark(out_dir=conf_seal, seal=True, **four_conf)
    assert conf_prior["n_lineages"] == 4 and conf_prior["gates"]["stage1_investment_screening_gate"]["passed"]
    conf_s2 = u4r.run_u4_benchmark(out_dir=tmp_path / "conf_stage2", stage="stage2_ablations", stage1_dir=conf_seal, **four_conf)
    assert conf_s2["status"] == "completed" and len(conf_s2["streams"]) == 16
    isolation_failures.add("11_U4_FullHegel")
    unsafe = u4r.run_u4_benchmark(out_dir=tmp_path / "live_isolation_failure", **live_opts)
    assert unsafe["status"] == "paused_isolation_failure"
    assert not unsafe["gates"]["contract_integrity_gate"]["passed"]
    isolation_failures.clear()
    scores["11_U4_FullHegel"] = .1
    failed_dir = tmp_path / "failed_stage1"
    failed = u4r.run_u4_benchmark(out_dir=failed_dir, seal=True, **opts)
    assert not failed["gates"]["stage1_investment_screening_gate"]["passed"]
    with pytest.raises(u4r.U4ProtocolError, match="gate"):
        u4r.run_u4_benchmark(out_dir=tmp_path / "blocked", stage="stage2_ablations", stage1_dir=failed_dir, **opts)
    scores.update({"11_U4_FullHegel": .52, "Strong_Online_MemoryArchive": .5})
    exact_scores["11_U4_FullHegel"] = u4ext.exact_mean([.52, .52, .52, .519999])
    boundary = u4r.run_u4_benchmark(out_dir=tmp_path / "exact", **opts)
    screen = boundary["gates"]["stage1_investment_screening_gate"]
    assert not screen["passed"]
    assert screen["by_baseline"]["11_U4_FullHegel_minus_Strong_Online_MemoryArchive"]["mean_delta"] == .01999975
    (stage1 / "u4_report.md").write_text("changed")
    with pytest.raises(u4r.U4ProtocolError, match="checksum"):
        u4r.run_u4_benchmark(out_dir=tmp_path / "tampered", stage="stage2_ablations", stage1_dir=stage1, **opts)


def test_hegel_partial_resume_replays_paid_episode_at_cap(tmp_path):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    arm = "11_U4_FullHegel"
    opts = {"out_dir": tmp_path, "max_calls_per_lineage": 1}
    first = u4r.run_u4_hegel_stream(spec, arm, **opts)
    intent, = (tmp_path / "checkpoints/calls" / f"{spec.lineage_id}__{arm}" / "intents").glob("*.json")
    receipt, = first["raw_call_receipts"]
    assert json.loads(intent.read_text())["attempt_uuid"] == receipt["attempt_receipts"][0]["attempt_uuid"]
    (tmp_path / "checkpoints/streams" / f"{spec.lineage_id}__{arm}.json").unlink()
    replay = u4r.run_u4_hegel_stream(spec, arm, **opts, mock_response_fn=lambda *_: pytest.fail("paid re-dispatch"))
    assert replay["status"] == "completed"
    assert replay["episode_timeline"][0]["llm_calls_in_episode"] == 1
    assert not replay["episode_timeline"][0]["zero_call_closed"]
    assert replay["final_state_digest"] == first["final_state_digest"]


def test_scale_suite_built_once(monkeypatch):
    calls = []
    def builder(index):
        calls.append(index)
        return dict.fromkeys(("small", "medium", "large", "extra"), index)
    monkeypatch.setattr(u4r, "build_u4_scale_ladder_suite", builder)
    assert u4r.build_u4_suite_specs("scale_ladder") == [0]*4
    assert calls == [0]


@pytest.mark.parametrize("workers", [1, 2])
def test_pool_uses_physical_cpu_initializer(monkeypatch, workers):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "32")
    groups = u4r.experiment_runtime.physical_cpu_groups(workers, workers)
    monkeypatch.setattr(u4r, "_execute_single_u4_job", _read_worker_limits)
    results, _ = u4r._dispatch_u4_jobs_bounded([()] * 4, workers=workers, accounts=("zl701465",), max_workers_per_account=2)
    assert all(r["cpus"] in groups and r["openblas"] == r["omp"] == "1" and all(n == 1 for n in r["blas"]) for r in results)


def _read_worker_limits(job):
    import os
    from threadpoolctl import threadpool_info
    return {"status": "completed", "cpus": tuple(os.sched_getaffinity(0)), "omp": os.environ.get("OMP_NUM_THREADS"),
            "openblas": os.environ.get("OPENBLAS_NUM_THREADS"), "blas": [pool["num_threads"] for pool in threadpool_info() if pool["user_api"] == "blas"]}


def test_concurrent_resume_excluded_until_seal_finishes(tmp_path, monkeypatch):
    from threading import Event, Thread

    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    monkeypatch.setattr(u4r, "build_u4_suite_specs", lambda *a, **k: [spec])
    monkeypatch.setitem(u4r.U4_STAGE_ARMS, "stage1_external", ("Offline_FullHistoryBatch",))
    entered, release = Event(), Event()
    orig = u4r._seal_directory_sha256
    def seal(directory):
        entered.set()
        assert release.wait(30)
        return orig(directory)
    monkeypatch.setattr(u4r, "_seal_directory_sha256", seal)
    opts = dict(out_dir=tmp_path, workers=1, resume=True, seal=True, max_calls_per_lineage=1)
    # Use a real durable external call while the overlapping invocation observes the lock.
    results = []
    thread = Thread(target=lambda: results.append(u4r.run_u4_benchmark(**opts)))
    thread.start()
    try:
        assert entered.wait(30)
        with pytest.raises(u4r.U4ProtocolError, match="Concurrent benchmark run holds lock on output_dir"):
            u4r.run_u4_benchmark(**opts)
    finally:
        release.set()
        thread.join(30)
    assert results[0]["cost"]["total"]["call_count"] == 1
    assert len(list((tmp_path / "checkpoints/calls").glob("*/c*.json"))) == 1


@pytest.mark.parametrize("arm", ["11_U4_FullHegel", "Online_SelfRefine"])
def test_completed_stream_checks_orphan_and_lone_isolation_failure(tmp_path, monkeypatch, arm):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    monkeypatch.setattr(u4r, "build_u4_suite_specs", lambda *a, **k: [spec])
    monkeypatch.setitem(u4r.U4_STAGE_ARMS, "stage1_external", (arm,))
    opts = dict(out_dir=tmp_path, workers=1, max_calls_per_lineage=1)
    result = u4r.run_u4_benchmark(**opts)
    assert result["status"] == "completed"
    assert result["protocol"]["max_attempts_per_lineage"] == 2
    assert result["protocol"]["budget"]["max_attempts_per_lineage"] == 2
    directory = tmp_path / "checkpoints/calls" / f"{spec.lineage_id}__{arm}"
    orphan = directory / "intents/extra.json"
    u4r.write_json_checkpoint(orphan, {"call_uuid": "orphan", "attempt_uuid": "dispatched"})
    monkeypatch.setattr(u4r, "_dispatch_u4_jobs_bounded", lambda *a, **k: pytest.fail("dispatched unsafe stream"))
    resumed = u4r.run_u4_benchmark(**opts, resume=True)
    assert resumed["status"] == resumed["streams"][0]["status"] == "paused_unknown_usage"
    orphan.unlink()
    path, = directory.glob("c*.json")
    payload = json.loads(path.read_text())
    rec = payload.get("receipt", payload)
    rec.update(status="isolation_failure", usage_known=True)
    u4r.write_json_checkpoint(path, payload)
    resumed = u4r.run_u4_benchmark(**opts, resume=True)
    assert resumed["status"] == resumed["streams"][0]["status"] == "paused_isolation_failure"
    assert not resumed["gates"]["contract_integrity_gate"]["passed"]
    rec["status"] = "ok"
    rec["attempt_receipts"][0].update(mode="live", bwrap_kernel_isolated=False)
    u4r.write_json_checkpoint(path, payload)
    assert u4r.run_u4_benchmark(**opts, resume=True)["streams"][0]["status"] == "paused_isolation_failure"


def test_uuid_token_swap_and_private_scoring_resume(tmp_path, monkeypatch):
    twins = u4w.build_identical_prefix_twin_worlds()
    spec = twins[0]
    monkeypatch.setattr(u4r, "build_u4_suite_specs", lambda *a, **k: [spec])
    arm = "Online_SelfRefine"
    monkeypatch.setitem(u4r.U4_STAGE_ARMS, "stage1_external", (arm,))
    opts = dict(out_dir=tmp_path, workers=1, max_calls_per_lineage=2)
    first = u4r.run_u4_benchmark(**opts)
    assert first["cost"]["conservation"]["conserved"]
    paths = sorted((tmp_path / "checkpoints/calls").glob("*/c*.json"))
    assert len(paths) == 2
    payloads = [json.loads(p.read_text()) for p in paths]
    a, b = (p["receipt"] for p in payloads)
    assert a["prompt_tokens"] != b["prompt_tokens"]
    for field in ("prompt_tokens", "cached_tokens", "completion_tokens", "scope1_v2_cost_units"):
        a[field], b[field] = b[field], a[field]
    for path, payload in zip(paths, payloads):
        u4r.write_json_checkpoint(path, payload)
    assert not u4r.run_u4_benchmark(**opts, resume=True)["cost"]["conservation"]["conserved"]
    spec = twins[1]
    with pytest.raises(u4r.U4ProtocolError, match="scoring_truth_digest"):
        u4r.run_u4_benchmark(**opts, resume=True)


@pytest.mark.parametrize("bad", ["", "   "])
def test_blank_stream_account(tmp_path, bad):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    for arm, run in (("11_U4_FullHegel", u4r.run_u4_hegel_stream), ("Online_SelfRefine", u4ext.run_u4_external_stream)):
        with pytest.raises(u4r.U4ProtocolError, match="Empty"):
            run(spec, arm, transport="live", account_name=bad, out_dir=tmp_path)
    assert u4r._stream_account(" zl701465 ", "live", True, {}) == "zl701465"


def test_sixteen_inactive_streams_fail_integrity():
    rows = []
    for i in range(4):
        for arm in u4r.U4_STAGE_ARMS["stage1_external"]:
            online = not arm.startswith("Offline")
            episode = dict(observation_time_step=0, revision_time_step=1, prediction_time_step=2, scoring_time_step=3,
                           state_version=0, producing_state_version=0, **_prediction_evidence(), step_valid=True, fits_in_episode=1)
            rows.append(dict(arm=arm, lineage_id=str(i), status="completed", is_online=online, episode_timeline=[episode] if online else []))
    gate = u4r.evaluate_u4_gates(rows, {"conserved": True}, {}, {}, expected_streams=16)["contract_integrity_gate"]
    assert not gate["timeline_violations"]
    assert not gate["activation_passed"] and not gate["passed"]
    def activated():
        return u4r.evaluate_u4_gates(rows, {"conserved": True}, {}, {}, expected_streams=len(rows))["contract_integrity_gate"]["activation_passed"]
    for row in rows:
        row.update(call_ledger={"call_count": int(row["arm"] != "Strong_Online_MemoryArchive")}, structural_revision_count=2)
        if row["episode_timeline"]: row["episode_timeline"][0]["zero_call_closed"] = True
    assert not activated()
    full, strong, prefix, offline = rows[:4]
    full["state_snapshot"] = {"active_concepts": {"c": 1}}
    assert not activated()  # Prefix and offline calls cannot substitute for the Strong arm.
    strong["call_ledger"]["call_count"] = 1
    assert activated()
    full["state_snapshot"] = {}
    assert not activated()  # Local revisions and zero-call closures cannot substitute for shared structure.
    full["state_snapshot"] = {"validated_wormhole_count": 1}
    assert activated()
    rows[:] = [full, prefix, offline]
    assert activated()
    prefix["call_ledger"]["call_count"] = 0
    assert not activated()


@pytest.mark.parametrize("hegel", [True, False])
def test_probe_batch_freezes_predictions_before_scoring(monkeypatch, hegel):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    probes = spec.terminal_probes[:2]
    events = []
    def score(*args, **kwargs):
        events.append("score")
        return original_score(*args, **kwargs)
    state = GlobalTheoryState() if hegel else u4ext.U4MemoryArchiveState()
    name = "predict_rows_detailed" if hegel else "predict_domain_detailed"
    original_predict = getattr(type(state), name)
    def predict(*args, **kwargs):
        events.append("predict")
        return original_predict(*args, **kwargs)
    monkeypatch.setattr(type(state), name, predict)
    original_score = u4ext.score_u4_predictions_on_probe
    if hegel:
        state.theory_version = 37
        monkeypatch.setattr(u4r, "score_u4_predictions_fallback", score)
        result = u4r._evaluate_probes_readonly(state, u4r.build_u4_calibrated_initial_policy(), probes)
        records = list(result["per_probe"].values())
    else:
        state.version = 37
        monkeypatch.setattr(u4ext, "score_u4_predictions_on_probe", score)
        records = u4ext._evaluate_probes_readonly(state, probes)["probes"]
    assert events == ["predict", "predict", "score", "score"]
    assert all(p["producing_state_version"] == 37 and len(p["producing_state_digest"]) == 64 for p in records)


@pytest.mark.parametrize("arm", ["11_U4_FullHegel", "Online_SelfRefine"])
def test_resume_attempt_budget_counts_prior_attempts_at_admission(tmp_path, arm):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    run = u4r.run_u4_hegel_stream if arm == "11_U4_FullHegel" else u4ext.run_u4_external_stream
    opts = dict(out_dir=tmp_path, max_calls_per_lineage=2, max_retries=1)
    first = run(spec, arm, **opts)
    key = f"{spec.lineage_id}__{arm}"
    path, *rest = sorted((tmp_path / "checkpoints/calls" / key).glob("c*.json"))
    # Retain both real logical calls but inject a paid retry history exceeding the lineage cap.
    payload = json.loads(path.read_text())
    rec = payload.get("receipt", payload)
    rec["attempt_count"] = 5
    u4r.write_json_checkpoint(path, payload)
    assert first["raw_call_receipts"] and rest
    paused = run(spec, arm, **opts, mock_response_fn=lambda *_: pytest.fail("over-budget dispatch"))
    assert paused["status"] == "paused_attempt_budget"


def test_timeline_tracks_scoring_theory_version_even_without_revision(monkeypatch):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    spec = replace(spec, episodes=spec.episodes[:3], nested_calibration_tasks=())
    evaluate = u4r._evaluate_probes_readonly
    observed = []
    def record(theory, policy, probes, **kwargs):
        if probes and probes[0] in [ep.eval_probes[0] for ep in spec.episodes]:
            observed.append((theory.theory_version, theory.theory_sha256()))
        return evaluate(theory, policy, probes, **kwargs)
    monkeypatch.setattr(u4r, "_evaluate_probes_readonly", record)
    result = u4r.run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="zero_token")
    assert len(observed) == 3
    assert [(e["producing_state_version"], e["producing_state_digest"]) for e in result["episode_timeline"]] == observed

def test_healthy_live_hegel_intent_and_receipt_complete_on_resume(tmp_path, monkeypatch):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    spec = replace(spec, episodes=spec.episodes[:1], nested_calibration_tasks=())
    arm = "11_U4_FullHegel"
    monkeypatch.setattr(u4r, "build_u4_suite_specs", lambda *a, **kw: [spec])
    monkeypatch.setitem(u4r.U4_STAGE_ARMS, "stage1_external", (arm,))
    def reply(*args, **kwargs):
        usage = dict(input_tokens=100, cached_input_tokens=10, output_tokens=20)
        return u4ext.bridge._CliAttemptOutput(returncode=0, bwrap_kernel_isolated=True, response=json.dumps({"scientific_rationale": "public", "patches": []}),
                                              stdout=json.dumps({"type": "turn.completed", "usage": usage}))
    monkeypatch.setattr(u4r.U4JournaledProposer, "_invoke_codex_sandbox", reply)
    opts = dict(out_dir=tmp_path, mode="live", workers=1, max_calls_per_lineage=1, max_retries=0)
    first = u4r.run_u4_benchmark(**opts)
    path, = (tmp_path / "checkpoints/calls").glob("*/c*.json")
    call = json.loads(path.read_text())
    attempt, = call["attempt_receipts"]
    intent, = (tmp_path / "raw_events").glob("*/intent_*.json")
    record = json.loads(intent.read_text())
    assert record["status"] == "in_flight" and record["attempt_uuid"] == attempt["attempt_uuid"]
    assert call["bwrap_kernel_isolated"] is attempt["bwrap_kernel_isolated"] is True
    monkeypatch.setattr(u4r.U4JournaledProposer, "_invoke_codex_sandbox", lambda *a, **kw: pytest.fail("redispatch"))
    for result in (first, u4r.run_u4_benchmark(resume=True, **opts)):
        assert result["status"] == result["streams"][0]["status"] == "completed"
        assert result["cost"]["conservation"]["conserved"] and result["cost"]["total"]["call_count"] == 1


def test_resume_rejects_only_nested_scoring_roles_changed(tmp_path, monkeypatch):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    spec = replace(spec, episodes=())
    arm = "Strong_Online_MemoryArchive"
    monkeypatch.setattr(u4r, "build_u4_suite_specs", lambda *a, **kw: [spec])
    monkeypatch.setitem(u4r.U4_STAGE_ARMS, "stage1_external", (arm,))
    opts = dict(out_dir=tmp_path, mode="zero_token", workers=1)
    first = u4r.run_u4_benchmark(**opts)
    assert first["streams"][0]["nested_calibration_curve"]["good_prior_by_n_cal"]["2"] is not None
    spec.private_truth.nested_task_roles = dict.fromkeys(spec.private_truth.nested_task_roles, "bad_prior")
    with pytest.raises(u4r.U4ProtocolError, match="scoring_truth_digest"):
        u4r.run_u4_benchmark(resume=True, **opts)


@pytest.mark.parametrize("stdout_only", [False, True])
def test_crash_after_external_raw_event_retains_known_charge(tmp_path, monkeypatch, stdout_only):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    arm = "Offline_FullHistoryBatch"
    monkeypatch.setattr(u4r, "build_u4_suite_specs", lambda *a, **kw: [spec])
    monkeypatch.setitem(u4r.U4_STAGE_ARMS, "stage1_external", (arm,))
    usage = dict(input_tokens=100, cached_input_tokens=10, output_tokens=20)
    def reply(*a, **kw):
        return u4ext.bridge._CliAttemptOutput(returncode=0, bwrap_kernel_isolated=True,
                response=json.dumps(dict(scientific_rationale="none", shared_model_updates=[], domain_updates=[])),
                stdout=json.dumps({"type": "turn.completed", "usage": usage}))
    def crash(*a, **kw):
        raise RuntimeError("interrupted before receipt commit")
    monkeypatch.setattr(u4ext.IsolatedU4ExternalGPTClient, "_invoke_codex_sandbox", reply)
    monkeypatch.setattr(u4ext.U4CallJournal, "save_call", crash)
    opts = dict(out_dir=tmp_path, mode="live", workers=1, max_retries=0)
    with pytest.raises(RuntimeError, match="interrupted before receipt commit"):
        u4r.run_u4_benchmark(**opts)
    raw, = (tmp_path / "raw_events").glob("*/*.json")
    event = json.loads(raw.read_text())
    assert event["bwrap_kernel_isolated"] and event["known_usage"]["scope1_v2_cost_units"] == 171
    if stdout_only:
        del event["known_usage"]
        u4r.write_json_checkpoint(raw, event)
    assert not list((tmp_path / "checkpoints/calls").glob("*/c*.json"))
    monkeypatch.setattr(u4r, "_dispatch_u4_jobs_bounded", lambda *a, **kw: pytest.fail("redispatch"))
    resumed = u4r.run_u4_benchmark(resume=True, **opts)
    stream, = resumed["streams"]
    assert resumed["status"] == stream["status"] == "paused_unknown_usage"
    assert resumed["cost"]["conservation"]["conserved"] is False
    for ledger in (stream["call_ledger"], resumed["cost"]["by_arm"][arm], resumed["cost"]["total"]):
        assert [ledger[k] for k in ("call_count", "prompt_tokens", "cached_tokens", "completion_tokens", "scope1_v2_known")] == [1, 100, 10, 20, 171]


def test_terminal_hegel_counts_each_nested_fit_and_probe(monkeypatch):
    spec = replace(u4w.build_u4_lineage("pilot", 0, scale="small"), episodes=())
    numerical_fit = u4r.fit_symbolic_regularized
    fits = []
    def counted(*a, **kw):
        result = numerical_fit(*a, **kw)
        fits.append(result["fit_cpu_ms"])
        return result
    monkeypatch.setattr(u4r, "fit_symbolic_regularized", counted)
    row = u4r.run_u4_hegel_stream(spec, "11_U4_FullHegel", transport="zero_token")
    work = row["non_llm_work"]
    assert work["fits"] == len(fits) == 36
    assert work["verifications"] == sum(len(t.probes) * len(t.calibration_by_n) for t in spec.nested_calibration_tasks)
    assert work["fit_cpu_ms"] == pytest.approx(sum(fits))
    assert 0 < row["nested_calibration_curve"]["non_llm_work"]["cpu_ms"] <= work["cpu_ms"] + .001


def test_nested_calibration_handles_abstract_role_vars_and_unbound_features():
    """Regression: `_calibrate_theory_slice_readonly` must handle wormhole `__r0/__r1` & unbound features."""
    from hegel_machine.cognition.m11_contracts import SymbolicMechanism, TheoryNode, WorldObservation
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
    import numpy as np

    th = GlobalTheoryState()
    # Node 1: wormhole expression using abstract __r0/__r1 with valid feature_role_map
    th.upsert_node(TheoryNode(
        node_id="wh_node_mapped",
        domain="d_00",
        layer_role="mid_mechanism",
        claim="a0 * __r0 + a1 * __r1 + c0",
        feature_role_map={"__r0": "x0", "__r1": "x1"},
        metadata={"symbolic_mechanism": SymbolicMechanism(
            expression="a0 * __r0 + a1 * __r1 + c0",
            linear_parameters=("a0", "a1", "c0"),
            parameter_values={"a0": 2.0, "a1": -1.0, "c0": 0.5},
        ).to_dict()},
    ))
    # Node 2: expression referencing unbound variable (__r0 without role_map, or ctx_t)
    th.upsert_node(TheoryNode(
        node_id="wh_node_unmapped",
        domain="d_01",
        layer_role="mid_mechanism",
        claim="a0 * __r0 + a1 * ctx_t",
        metadata={"symbolic_mechanism": SymbolicMechanism(
            expression="a0 * __r0 + a1 * ctx_t",
            linear_parameters=("a0", "a1"),
            parameter_values={"a0": 1.0, "a1": 1.0},
        ).to_dict()},
    ))
    x = np.array([[0.5, -0.3], [1.0, 0.2], [1.5, -0.1], [2.0, 0.4]], dtype=float)
    y = 2.0 * x[:, 0] - 1.0 * x[:, 1] + 0.5
    cal_obs = WorldObservation(
        evidence_id="ev_ncal",
        step_index=10,
        domain="d_cal",
        feature_names=("x0", "x1"),
        x_rows=tuple(tuple(float(v) for v in row) for row in x),
        y_values=tuple(float(v) for v in y),
        tolerance=0.05,
    )
    winner = u4r._calibrate_theory_slice_readonly(th, cal_obs, allow_concepts=True)
    preds, _, _ = winner.predict_rows("d_cal", ("x0", "x1"), x)
    assert np.allclose(preds, y, atol=1e-2)
