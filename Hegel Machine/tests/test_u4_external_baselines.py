"""Zero-token acceptance test suite for Stage U4 External Baselines (`u4_external_baselines.py`).

Verifies:
  1. Line budget (`< 900` lines) & exact shared public contract (`U4_EXTERNAL_ARMS`, `U4_ONLINE_EXTERNAL_ARMS`,
     `score_u4_predictions_on_probe`, `U4MemoryArchiveState`, `run_u4_external_stream`).
  2. `Z01` end-to-end container parity: `U4MemoryArchiveState` vs `GlobalTheoryState` achieves
     `max_abs_diff == 0.0` across regularized small-sample (`n=3, k=5`), joint multi-domain shared estimation,
     identified-frozen transfer, and partial-pooling Ridge transfer.
  3. Zero leakage across all 4 external arms (`U4_CANARY_FORBIDDEN_STRINGS`, `private_truth`, probes,
     nested calibration domains, future episodes) + `Z02` identical-prefix twin invariance + `Z09`
     private-truth mutation invariance.
  4. `Strong_Online_MemoryArchive` genuinely exercises shared function creation/revision, joint cross-domain
     fitting, 0-LLM archive reuse, active `U4ActiveQueryOracle` disambiguation, selective updates, and
     read-only nested calibration curves (`n_cal in (2, 3, 4, 8, 16)`).
  5. `Offline_FullHistoryBatch` non-pooling contract (`is_online=False`, `online_utility_mean=None`).
  6. Idempotent `--resume` (`0` extra calls), `KeyboardInterrupt` / `unknown_usage` fail-closed pause
     (`status="paused_unknown_usage"`), `cost_policy` v2 Call-UUID conservation, `Z10` failed-query &
     `non_llm_work` accounting, and `Z12` causal timeline reconstruction.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    FORBIDDEN_OBSERVATION_KEYS,
    ConceptContract,
    EvaluationProbe,
    SymbolicMechanism,
    TheoryNode,
    WorldObservation,
)
from hegel_machine.cognition.m11_theory_state import (  # noqa: E402
    GlobalTheoryState,
    fit_joint_shared_mechanism,
    fit_symbolic_regularized,
)
import u4_benchmark_worlds as u4w  # noqa: E402
import u4_external_baselines as u4b  # noqa: E402


REQUIRED_STREAM_KEYS: frozenset[str] = frozenset({
    "lineage_id", "arm", "is_online", "status", "assigned_account",
    "online_utility_mean", "terminal_utility", "historical_retention_mean",
    "forgetting_max_drop", "selective_propagation_metrics", "nested_calibration_curve",
    "episode_timeline", "successful_zero_call_closure_rate", "call_ledger",
    "non_llm_work", "final_state_digest", "state_snapshot", "raw_call_receipts",
    "engine_error_count", "scientific_abstention_count", "unknown_usage_count",
})

REQUIRED_NON_LLM_KEYS: frozenset[str] = frozenset({
    "fits", "verifications", "cpu_ms", "serialized_prefix_tokens",
    "active_query_attempts", "active_query_succeeded", "active_query_failed",
    "active_query_rows_requested",
})


def _make_obs(eid: str, dom: str, fnames: tuple[str, ...], x_arr: np.ndarray, y_arr: np.ndarray, tol: float = 0.05) -> WorldObservation:
    arr = np.asarray(x_arr, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return WorldObservation(
        evidence_id=eid,
        step_index=0,
        domain=dom,
        feature_names=fnames,
        x_rows=tuple(tuple(float(v) for v in r) for r in arr),
        y_values=tuple(float(v) for v in np.asarray(y_arr, dtype=float).reshape(-1)),
        tolerance=tol,
    )


def test_line_budget_constants_and_probe_scoring_contract() -> None:
    script_path = _REPO_ROOT / "scripts" / "u4_external_baselines.py"
    line_count = len(script_path.read_text(encoding="utf-8").splitlines())
    assert line_count < 900, f"u4_external_baselines.py must be <900 lines, got {line_count}"

    assert u4b.U4_EXTERNAL_ARMS == (
        "Strong_Online_MemoryArchive",
        "Online_PrefixFullHistory",
        "Online_SelfRefine",
        "Offline_FullHistoryBatch",
    )
    assert u4b.U4_ONLINE_EXTERNAL_ARMS == (
        "Strong_Online_MemoryArchive",
        "Online_PrefixFullHistory",
        "Online_SelfRefine",
    )

    pr = EvaluationProbe(
        probe_id="pr_test",
        probe_kind="transition_ood",
        domain="d_00",
        feature_names=("x0",),
        x_rows=((1.0,), (2.0,)),
        y_values=(2.0, 4.0),
        tolerance=0.10,
        active_after_step=0,
    )
    sc_exact = u4b.score_u4_predictions_on_probe(np.array([2.0, 4.0]), pr)
    assert sc_exact["classification"] == "evaluated"
    assert sc_exact["loss"] == 0.0 and sc_exact["utility"] == 1.0 and sc_exact["passed"] is True

    sc_half = u4b.score_u4_predictions_on_probe(np.array([2.05, 4.05]), pr)
    assert sc_half["classification"] == "evaluated"
    assert sc_half["loss"] == pytest.approx(0.5, abs=1e-9)
    assert sc_half["utility"] == pytest.approx(0.95, abs=1e-6)

    sc_abs = u4b.score_u4_predictions_on_probe(None, pr, status="abstained")
    assert sc_abs["classification"] == "scientific_abstention"
    assert sc_abs["loss"] == 10.0 and sc_abs["utility"] == 0.0

    sc_err = u4b.score_u4_predictions_on_probe(np.array([np.nan, 4.0]), pr, status="valid")
    assert sc_err["classification"] == "engine_contract_error"
    assert sc_err["loss"] == 10.0 and sc_err["utility"] == 0.0


def test_z01_end_to_end_archive_vs_global_theory_state_exact_zero_diff() -> None:
    # Part 1: Small-sample rank-deficient regularized calibration (`n=3, k=5, rank=3`)
    x_cal = np.array([[0.5], [1.2], [2.4]], dtype=float)
    y_cal = np.array([1.62, 3.01, 4.18], dtype=float)
    x_probe = np.linspace(0.1, 3.5, 25).reshape(-1, 1)
    obs_cal = _make_obs("ev_z01_a", "d_target", ("x0",), x_cal, y_cal, tol=0.05)

    p_names = ("p0", "p1", "p2", "p3", "p4")
    p_bounds = {p: (-20.0, 20.0) for p in p_names}
    theta_prior = {"p0": 0.4, "p1": 1.8, "p2": -0.25, "p3": 0.05, "p4": 0.6}
    prec_sqrt = {p: 1.75 for p in p_names}

    theory = GlobalTheoryState()
    c_poly = ConceptContract(
        concept_id="c_basis5",
        version=1,
        input_roles=("v0",),
        body_ir="p0 + p1 * v0 + p2 * (v0 ** 2) + p3 * (v0 ** 3) + p4 * tanh(v0)",
        parameter_names=p_names,
        parameter_values=dict(theta_prior),
        parameter_constraints=p_bounds,
        epistemic_status="active",
        scope_tier="global",
    )
    theory.register_concept_node(c_poly)
    hegel_fit = fit_symbolic_regularized(
        expression="c_basis5(x0)",
        feature_names=("x0",),
        x_rows=x_cal,
        y_values=y_cal,
        param_names=p_names,
        param_bounds=p_bounds,
        prior_mean=theta_prior,
        prior_precision_sqrt=prec_sqrt,
        noise_sigma=0.05,
        concept_registry=theory.active_concept_index(),
        shared_param_names=p_names,
    )
    theory.register_concept_node(replace(c_poly, version=2, parameter_values=dict(hegel_fit["params"])))
    theory.upsert_node(
        TheoryNode(
            node_id="nd_target",
            domain="d_target",
            layer_role="mid_mechanism",
            claim="c_basis5(x0)",
            basis_terms=["c_basis5(x0)"],
            weights=[1.0],
            metadata={"bound_concept_versions": {"c_basis5": 2}},
        )
    )
    pred_hegel, _, _ = theory.predict_rows("d_target", ("x0",), x_probe)

    archive = u4b.U4MemoryArchiveState()
    archive.register_shared_model(
        "c_basis5",
        expression="p0 + p1 * v0 + p2 * (v0 ** 2) + p3 * (v0 ** 3) + p4 * tanh(v0)",
        input_vars=("v0",),
        shared_param_names=p_names,
        shared_params=theta_prior,
        param_bounds=p_bounds,
        prior_mean=theta_prior,
        prior_precision_sqrt=prec_sqrt,
        adaptation_mode="direct",
    )
    cal_arch = archive.calibrate_on_observation(
        obs_cal,
        allow_shared_freeze=False,
        allow_partial_pooling=True,
        noise_sigma=0.05,
    )
    assert cal_arch["ok"] is True
    pred_archive = archive.predict_domain("d_target", ("x0",), x_probe)
    assert pred_archive is not None
    for pn in p_names:
        assert abs(hegel_fit["params"][pn] - cal_arch["params"][pn]) == 0.0
    assert float(np.max(np.abs(pred_hegel - pred_archive))) == 0.0

    # Part 2: Joint multi-domain shared mechanism -> both frozen & partial-pooling sparse target calibration
    x_d0 = np.linspace(0.2, 4.0, 12).reshape(-1, 1)
    x_d1 = np.linspace(0.3, 4.5, 12).reshape(-1, 1)
    y_d0 = 2.2 * (x_d0[:, 0] / (1.4 + x_d0[:, 0])) + 0.3
    y_d1 = 3.5 * (x_d1[:, 0] / (1.4 + x_d1[:, 0])) - 0.4
    obs_d0 = _make_obs("ev_d0", "d_00", ("x0",), x_d0, y_d0, tol=0.05)
    obs_d1 = _make_obs("ev_d1", "d_01", ("x0",), x_d1, y_d1, tol=0.05)

    th2 = GlobalTheoryState()
    c_sat = ConceptContract(
        concept_id="c_sat",
        version=1,
        input_roles=("v0",),
        body_ir="v0 / (theta + v0)",
        parameter_names=("theta",),
        parameter_values={"theta": 1.0},
        parameter_constraints={"theta": (0.05, 20.0)},
        epistemic_status="active",
        scope_tier="global",
    )
    th2.register_concept_node(c_sat)
    j_hegel = fit_joint_shared_mechanism(
        domain_datasets={"d_00": obs_d0, "d_01": obs_d1},
        expression_by_domain="loc_a * c_sat(x0) + loc_c",
        shared_params=("theta",),
        local_params_by_domain={"d_00": ("loc_a", "loc_c"), "d_01": ("loc_a", "loc_c")},
        param_bounds={"theta": (0.05, 20.0), "loc_a": (-20.0, 20.0), "loc_c": (-20.0, 20.0)},
        concept_registry=th2.active_concept_index(),
    )

    arch2 = u4b.U4MemoryArchiveState()
    arch2.register_shared_model(
        "c_sat",
        expression="v0 / (theta + v0)",
        input_vars=("v0",),
        shared_param_names=("theta",),
        shared_params={"theta": 1.0},
        param_bounds={"theta": (0.05, 20.0)},
        adaptation_mode="direct",
    )
    j_arch = arch2.fit_joint_family(
        "c_sat",
        {"d_01": obs_d1, "d_00": obs_d0},
        expression_by_domain="loc_a * c_sat(x0) + loc_c",
        shared_params=("theta",),
        local_params_by_domain={"d_00": ("loc_a", "loc_c"), "d_01": ("loc_a", "loc_c")},
        param_bounds={"theta": (0.05, 20.0), "loc_a": (-20.0, 20.0), "loc_c": (-20.0, 20.0)},
    )
    assert abs(j_hegel["shared_params"]["theta"] - j_arch["shared_params"]["theta"]) == 0.0
    assert float(np.max(np.abs(j_hegel["prior_precision_sqrt"] - j_arch["prior_precision_sqrt"]))) == 0.0

    # Sparse target d_02 under partial pooling (`max_abs_diff == 0.0`) and JSON checkpoint roundtrip
    arch2 = u4b.U4MemoryArchiveState.from_dict(json.loads(json.dumps(arch2.to_dict(), allow_nan=False)))
    arch2.shared_models["c_sat"]["domain_template"] = "loc_a * {call} + loc_c"
    arch2.shared_models["c_sat"]["local_param_names"] = ["loc_a", "loc_c"]
    arch2.shared_models["c_sat"]["local_param_bounds"] = {"loc_a": [-20.0, 20.0], "loc_c": [-20.0, 20.0]}

    x_sp = np.array([[0.4], [1.5], [3.2]], dtype=float)
    y_sp = np.array([0.85, 1.98, 2.71], dtype=float)
    obs_sp = _make_obs("ev_sp", "d_02", ("x0",), x_sp, y_sp, tol=0.05)

    th2.register_concept_node(replace(c_sat, version=2, parameter_values=dict(j_hegel["shared_params"])))
    sp_hegel = fit_symbolic_regularized(
        expression="loc_a * c_sat(x0) + loc_c",
        feature_names=("x0",),
        x_rows=x_sp,
        y_values=y_sp,
        param_names=("theta", "loc_a", "loc_c"),
        param_bounds={"theta": (0.05, 20.0), "loc_a": (-20.0, 20.0), "loc_c": (-20.0, 20.0)},
        param_init=j_hegel["shared_params"],
        prior_mean=j_hegel["shared_params"],
        prior_precision_sqrt=j_hegel["prior_precision_sqrt"],
        prior_param_names=("theta",),
        noise_sigma=0.05,
        concept_registry=th2.active_concept_index(),
        shared_param_names=("theta",),
    )
    th2.register_concept_node(replace(c_sat, version=3, parameter_values={"theta": sp_hegel["params"]["theta"]}))
    th2.upsert_node(
        TheoryNode(
            node_id="nd_d2",
            domain="d_02",
            layer_role="mid_mechanism",
            claim="loc_a * c_sat(x0) + loc_c",
            metadata={
                "symbolic_mechanism": SymbolicMechanism(
                    expression="loc_a * c_sat(x0) + loc_c",
                    linear_parameters=("loc_a", "loc_c"),
                    parameter_values={"loc_a": sp_hegel["params"]["loc_a"], "loc_c": sp_hegel["params"]["loc_c"]},
                ).to_dict(),
                "bound_concept_versions": {"c_sat": 3},
            },
        )
    )
    pred_sp_hegel, _, _ = th2.predict_rows("d_02", ("x0",), x_probe)

    sp_arch = arch2.calibrate_on_observation(
        obs_sp,
        allow_shared_freeze=False,
        allow_partial_pooling=True,
        noise_sigma=0.05,
    )
    pred_sp_arch = arch2.predict_domain("d_02", ("x0",), x_probe)
    assert pred_sp_arch is not None
    assert float(np.max(np.abs(pred_sp_hegel - pred_sp_arch))) == 0.0


def test_all_four_arms_zero_leakage_offline_nonpooling_and_strong_archive_capabilities(tmp_path: Path) -> None:
    captured_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in u4b.U4_EXTERNAL_ARMS}
    base_mock = u4b.make_u4_external_mock_response_fn()

    def _make_auditing_mock(arm_name: str, spec_ref: u4w.U4LineageSpec):
        all_forb = set(u4b.u4_lineage_forbidden_strings(spec_ref)) | {str(k) for k in FORBIDDEN_OBSERVATION_KEYS}

        def _audit_mock(sandbox_dir: Path, pub_ctx: dict[str, Any]) -> dict[str, Any]:
            for fname in ("public_context.json", "patch_schema.json", "instructions.txt"):
                txt_low = (sandbox_dir / fname).read_text(encoding="utf-8").lower()
                for tok in all_forb:
                    assert tok.lower() not in txt_low, f"Leaked forbidden token {tok!r} in {fname} on {arm_name}"
            disk_ctx = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
            cur_step = int(disk_ctx["step_index"])
            for obs_rec in disk_ctx["public_observations"]:
                assert int(obs_rec["step_index"]) <= cur_step
            captured_by_arm[arm_name].append(disk_ctx)
            return base_mock(sandbox_dir, pub_ctx)

        return _audit_mock

    results: dict[str, dict[str, Any]] = {}
    for arm in u4b.U4_EXTERNAL_ARMS:
        spec = u4w.build_u4_lineage("pilot", 0, scale="medium")
        res = u4b.run_u4_external_stream(
            spec,
            arm,
            out_dir=tmp_path / arm,
            transport="mock",
            mock_response_fn=_make_auditing_mock(arm, spec),
        )
        assert REQUIRED_STREAM_KEYS.issubset(res.keys())
        assert REQUIRED_NON_LLM_KEYS.issubset(res["non_llm_work"].keys())
        assert res["status"] == "completed"
        assert res["engine_error_count"] == 0
        assert res["unknown_usage_count"] == 0
        assert len(captured_by_arm[arm]) == res["call_ledger"]["call_count"] > 0
        # Nested calibration curve covers all 5 sizes without mutating state
        assert res["nested_calibration_curve"]["state_digest_unchanged"] is True
        assert set(res["nested_calibration_curve"]["by_n_cal"].keys()) == {"2", "3", "4", "8", "16"}
        results[arm] = res

    # Verify Strong_Online_MemoryArchive exercises shared functions, joint fit, 0-LLM reuse, active query, and high utility
    strong = results["Strong_Online_MemoryArchive"]
    assert strong["is_online"] is True
    assert strong["online_utility_mean"] is not None and strong["online_utility_mean"] >= 0.85
    assert strong["terminal_utility"] is not None and strong["terminal_utility"] >= 0.85
    assert strong["successful_zero_call_closure_rate"] > 0.0
    assert any(ep["zero_call_closed"] for ep in strong["episode_timeline"])
    assert strong["non_llm_work"]["active_query_succeeded"] >= 1
    assert strong["non_llm_work"]["active_query_rows_requested"] >= 4
    assert strong["non_llm_work"]["fits"] > 0 and strong["non_llm_work"]["verifications"] > 0
    snap_shared = strong["state_snapshot"]["shared_models"]
    assert "shared_0" in snap_shared and "shared_1" in snap_shared
    assert len(snap_shared["shared_0"]["member_domains"]) >= 2
    assert snap_shared["shared_0"]["prior_precision_sqrt"] is not None
    sel = strong["selective_propagation_metrics"]
    assert sel["family_a_high_utility"] >= 0.85
    assert sel["family_b_degradation"] <= 0.05
    assert sel["local_exception_utility"] >= 0.80
    assert sel["retro_relift_utility"] >= 0.85
    assert sel["underdetermined_utility"] >= 0.85

    # Verify Offline_FullHistoryBatch is strictly non-online and never exposes online metrics for pooling
    offline = results["Offline_FullHistoryBatch"]
    assert offline["is_online"] is False
    assert offline["online_utility_mean"] is None
    assert offline["historical_retention_mean"] is None
    assert offline["forgetting_max_drop"] is None
    assert offline["episode_timeline"] == []
    assert offline["call_ledger"]["call_count"] == 1
    assert offline["terminal_utility"] is not None and offline["terminal_utility"] >= 0.85

    # Verify cost_policy v2 hierarchical conservation across all 4 arms
    all_receipts = [r for res in results.values() for r in res["raw_call_receipts"]]
    total_ref = cost_policy.aggregate_call_usages(all_receipts, deduplicate_uuid=True)
    cons = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total_ref,
        named_partition_ledgers={"by_arm": [res["call_ledger"] for res in results.values()]},
        context_label="u4_external_suite",
    )
    assert cons["conserved"] is True


def test_z02_twin_invariance_z03_permutation_and_z09_private_truth_mutation() -> None:
    # Z02: Identical public prefix (passive, max_active_queries=0) -> bit-identical online states & timeline
    world_a, world_b = u4w.build_identical_prefix_twin_worlds(seed=20400100)
    res_a = u4b.run_u4_external_stream(world_a, "Strong_Online_MemoryArchive", protocol={"max_active_queries": 0}, transport="mock")
    res_b = u4b.run_u4_external_stream(world_b, "Strong_Online_MemoryArchive", protocol={"max_active_queries": 0}, transport="mock")
    assert res_a["final_state_digest"] == res_b["final_state_digest"]
    assert res_a["state_snapshot"] == res_b["state_snapshot"]
    assert [e["state_digest"] for e in res_a["episode_timeline"]] == [e["state_digest"] for e in res_b["episode_timeline"]]
    assert res_a["call_ledger"]["call_count"] == res_b["call_ledger"]["call_count"]

    # With active queries enabled, Strong_Online_MemoryArchive disambiguates both twin branches cleanly
    act_a = u4b.run_u4_external_stream(u4w.build_identical_prefix_twin_worlds(seed=20400100)[0], "Strong_Online_MemoryArchive", transport="mock")
    act_b = u4b.run_u4_external_stream(u4w.build_identical_prefix_twin_worlds(seed=20400100)[1], "Strong_Online_MemoryArchive", transport="mock")
    assert act_a["selective_propagation_metrics"]["underdetermined_utility"] >= 0.85
    assert act_b["selective_propagation_metrics"]["underdetermined_utility"] >= 0.85

    # Z03: Domain-ID permutation invariance on semantic predictions & utility
    orig = u4w.build_u4_lineage("pilot", 3, scale="small")
    perm = u4w.permute_lineage_domain_ids(orig, perm_seed=424242)
    r_orig = u4b.run_u4_external_stream(orig, "Strong_Online_MemoryArchive", transport="zero_token")
    r_perm = u4b.run_u4_external_stream(perm, "Strong_Online_MemoryArchive", transport="zero_token")
    assert r_orig["terminal_utility"] == pytest.approx(r_perm["terminal_utility"], abs=0.02)
    assert r_orig["online_utility_mean"] == pytest.approx(r_perm["online_utility_mean"], abs=0.02)

    # Z09: Mutating private probes/truth produces 0% change to online training state, actions, and calls
    base_spec = u4w.build_u4_lineage("pilot", 1, scale="small")
    mut_spec = u4w.mutate_u4_private_truth(base_spec, scale=3.0)
    r_base = u4b.run_u4_external_stream(base_spec, "Strong_Online_MemoryArchive", transport="mock")
    r_mut = u4b.run_u4_external_stream(mut_spec, "Strong_Online_MemoryArchive", transport="mock")
    assert r_base["final_state_digest"] == r_mut["final_state_digest"]
    assert r_base["state_snapshot"] == r_mut["state_snapshot"]
    assert r_base["call_ledger"]["call_count"] == r_mut["call_ledger"]["call_count"]
    assert r_base["non_llm_work"]["active_query_attempts"] == r_mut["non_llm_work"]["active_query_attempts"]
    assert [e["state_digest"] for e in r_base["episode_timeline"]] == [e["state_digest"] for e in r_mut["episode_timeline"]]


def test_idempotent_resume_keyboard_interrupt_unknown_usage_z10_and_z12_timeline(tmp_path: Path) -> None:
    base_mock = u4b.make_u4_external_mock_response_fn()
    mock_invocations = 0

    def _counting_mock(sdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        nonlocal mock_invocations
        mock_invocations += 1
        return base_mock(sdir, ctx)

    # 1. Run once & verify Z12 timeline invariants
    resume_dir = tmp_path / "resume_test"
    spec1 = u4w.build_u4_lineage("pilot", 0, scale="small")
    first = u4b.run_u4_external_stream(spec1, "Strong_Online_MemoryArchive", out_dir=resume_dir, transport="mock", mock_response_fn=_counting_mock)
    assert first["status"] == "completed"
    first_calls = mock_invocations
    assert first_calls > 0
    assert first["call_ledger"]["call_count"] == first_calls

    tl = first["episode_timeline"]
    assert len(tl) == len(spec1.episodes)
    prev_ver = 0
    for idx, entry in enumerate(tl):
        assert entry["episode_index"] == idx
        assert entry["observation_time_step"] < entry["revision_time_step"] < entry["prediction_time_step"] < entry["scoring_time_step"]
        assert entry["producing_state_version"] == entry["state_version"] and len(entry["prediction_digest"]) == 64
        assert entry["state_version"] > prev_ver
        prev_ver = entry["state_version"]
    assert sum(e["llm_calls_in_episode"] for e in tl) == first["call_ledger"]["call_count"]
    assert sum(e["active_queries_in_episode"] for e in tl) == first["non_llm_work"]["active_query_attempts"]

    # 2. Idempotent --resume on same out_dir executes 0 extra mock/LLM calls and preserves identical ledger & state
    spec1_replay = u4w.build_u4_lineage("pilot", 0, scale="small")
    resumed = u4b.run_u4_external_stream(spec1_replay, "Strong_Online_MemoryArchive", out_dir=resume_dir, transport="mock", mock_response_fn=_counting_mock)
    assert mock_invocations == first_calls  # 0 extra calls!
    assert resumed["status"] == "completed"
    assert resumed["final_state_digest"] == first["final_state_digest"]
    assert resumed["online_utility_mean"] == first["online_utility_mean"]
    assert resumed["terminal_utility"] == first["terminal_utility"]
    assert resumed["call_ledger"] == first["call_ledger"]

    # 3. KeyboardInterrupt mid-call persists durable unknown_usage receipt -> resume fails closed (`paused_unknown_usage`)
    crash_dir = tmp_path / "crash_unknown_usage"
    crash_calls = 0

    def _interrupting_mock(sdir: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        nonlocal crash_calls
        crash_calls += 1
        raise KeyboardInterrupt("Simulated mid-flight operator interrupt")

    with pytest.raises(KeyboardInterrupt):
        u4b.run_u4_external_stream(
            u4w.build_u4_lineage("pilot", 0, scale="small"),
            "Online_PrefixFullHistory",
            out_dir=crash_dir,
            transport="mock",
            mock_response_fn=_interrupting_mock,
        )
    assert crash_calls == 1

    post_crash = u4b.run_u4_external_stream(
        u4w.build_u4_lineage("pilot", 0, scale="small"),
        "Online_PrefixFullHistory",
        out_dir=crash_dir,
        transport="mock",
        mock_response_fn=_counting_mock,
    )
    assert mock_invocations == first_calls  # 0 extra calls on resume after unknown_usage!
    assert post_crash["status"] == "paused_unknown_usage"
    assert post_crash["unknown_usage_count"] >= 1
    assert post_crash["call_ledger"]["usage_unknown_attempt_count"] >= 1

    # 4. Z10: Failed / exhausted active queries & retired account guard
    spec_exhaust = u4w.build_u4_lineage("pilot", 1, scale="small")
    spec_exhaust = replace(spec_exhaust, oracle=spec_exhaust.oracle.clone_budget_clean(max_calls=0, max_total_rows=0))
    r_ex = u4b.run_u4_external_stream(spec_exhaust, "Strong_Online_MemoryArchive", transport="zero_token")
    assert r_ex["non_llm_work"]["active_query_attempts"] >= 1
    assert r_ex["non_llm_work"]["active_query_failed"] >= 1
    assert r_ex["non_llm_work"]["active_query_succeeded"] == 0
    assert r_ex["non_llm_work"]["active_query_rows_requested"] >= 1

    with pytest.raises(ValueError, match="erzhu419-me"):
        u4b.run_u4_external_stream(spec1, "Strong_Online_MemoryArchive", transport="live", account_name="erzhu419-me")


def test_malformed_family_and_empty_guard_preserve_archive():
    obs = _make_obs("seen", "d_00", ("x0",), np.arange(4), 2 * np.arange(4))
    state = u4b.U4MemoryArchiveState()
    state.register_shared_model("prior", expression="2 * v0", input_vars=["v0"])
    state.set_domain_model(obs.domain, feature_names=obs.feature_names, expression="prior(x0)", family_id="prior",
                           scope_guards=[{"field": "x0", "op": ">=", "value": 0}])
    before = state.state_digest()
    family = {"family_id": "prior", "input_vars": ["v0"], "expression": "p * (", "shared_param_names": ["p"],
              "param_bounds": [], "member_domains": [obs.domain], "gauge_anchor_domain": obs.domain}
    domain = {"domain": obs.domain, "family_id": None, "expression": "999", "local_param_names": [], "param_bounds": [],
              "scope_guards": [{"field": "x0", "op": ">", "value": 99}], "scope_mode": "replace"}
    proposal = {"scientific_rationale": "test", "shared_model_updates": [family], "domain_updates": [domain]}
    assert u4b.bridge._matches_output_schema(proposal, u4b.build_u4_external_json_schema())
    result = u4b._apply_external_proposal(state, proposal, {obs.domain: [obs]})
    assert result.state_digest() == state.state_digest() == before
    assert result.predict_domain_detailed(obs.domain, obs.feature_names, [[-1]])["status"] == "abstained"


def test_four_member_joint_fit_uses_every_proposed_local_bound(monkeypatch):
    xs = np.arange(6, dtype=float)
    prefix = {f"d_{i:02}": [_make_obs(f"e{i}", f"d_{i:02}", ("x0",), xs, xs + i)] for i in range(4)}
    bounds = [{"param": "offset", "low": -5, "high": 5}]
    domains = [{"domain": dom, "family_id": "curve", "expression": "curve(x0) + offset",
                "local_param_names": ["offset"], "param_bounds": bounds, "scope_guards": []} for dom in prefix]
    family = {"family_id": "curve", "expression": "p * v0", "input_vars": ["v0"], "shared_param_names": ["p"],
              "param_bounds": [{"param": "p", "low": 0.5, "high": 2.0}], "member_domains": list(prefix)}
    captured = {}
    joint = u4b.fit_joint_shared_mechanism
    def record(**kwargs):
        captured.update(kwargs)
        return joint(**kwargs)
    monkeypatch.setattr(u4b, "fit_joint_shared_mechanism", record)
    res = u4b._apply_external_proposal(u4b.U4MemoryArchiveState(), {"shared_model_updates": [family], "domain_updates": domains}, prefix)
    assert set(captured["domain_datasets"]) == set(prefix)
    assert captured["local_param_bounds_by_domain"] == {dom: {"offset": (-5., 5.)} for dom in prefix}
    assert set(res.domain_models) == set(prefix)


def test_external_partial_resume_at_cap_and_query_caps(tmp_path):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    calls = []
    mock = u4b.make_u4_external_mock_response_fn()
    def observed(*args):
        calls.append(1)
        return mock(*args)
    kwargs = {"out_dir": tmp_path, "max_calls_per_lineage": 1, "mock_response_fn": observed,
              "protocol": {"budget": {"max_active_queries_per_step": 0}}}
    first = u4b.run_u4_external_stream(spec, "Online_SelfRefine", **kwargs)
    replay = u4b.run_u4_external_stream(spec, "Online_SelfRefine", **kwargs)
    assert len(calls) == 1
    assert [e["llm_calls_in_episode"] for e in replay["episode_timeline"]] == [1] + [0] * (len(spec.episodes)-1)
    assert first["final_state_digest"] == replay["final_state_digest"]
    assert replay["raw_call_receipts"][0]["parsed_proposals"] > 0
    assert replay["non_llm_work"]["active_query_attempts"] == 0
    assert replay["non_llm_work"]["actual_prompt_tokens_sent"] == replay["call_ledger"]["prompt_tokens"]


@pytest.mark.parametrize("indirect", [False, True])
def test_replacement_must_preserve_undeclared_sibling_arity_and_fit(indirect):
    xs = np.arange(4, dtype=float)
    prefix = {d: [_make_obs(d, d, ("x0",), xs, xs)] for d in ("d_00", "d_01")}
    state = u4b.U4MemoryArchiveState()
    state.register_shared_model("line", expression="v0 + v1", input_vars=["v0", "v1"])
    state.set_domain_model("d_00", feature_names=["x0"], family_id="line", expression="line(x0, 0)")
    if indirect:
        state.register_shared_model("wrapper", expression="line(v0, 0)", input_vars=["v0"])
    state.set_domain_model("d_01", feature_names=["x0"], family_id="wrapper" if indirect else "line",
                           expression="wrapper(x0)" if indirect else "line(x0, 0)")
    prefix["d_01"] = [replace(prefix["d_01"][0], tolerance=1e-11)]
    before = state.state_digest()
    for inputs, expression, wrapper in ((["v0"], "p * v0", "line(x0)"),
                                       (["v0", "v1"], "p * v0 + 3", "line(x0, 0) - 3"),
                                       (["v0", "v1"], "p * v0 + 3e-9", "line(x0, 0) - 3e-9")):
        family = dict(family_id="line", input_vars=inputs, expression=expression, shared_param_names=["p"],
                      member_domains=["d_00"], param_bounds=[], gauge_anchor_domain="d_00")
        update = dict(domain="d_00", family_id="line", expression=wrapper, scope_mode="replace",
                      local_param_names=[], param_bounds=[], scope_guards=[])
        proposal = dict(scientific_rationale="replace", shared_model_updates=[family], domain_updates=[update])
        assert u4b.bridge._matches_output_schema(proposal, u4b.build_u4_external_json_schema())
        result = u4b._apply_external_proposal(state, proposal, prefix)
        assert state.state_digest() == result.state_digest() == before
        np.testing.assert_array_equal(result.predict_domain("d_01", ["x0"], xs[:, None]), xs)
    state.shared_models["line"]["input_vars"] = ["v0"]
    assert state.predict_domain_detailed("d_01", ["x0"], xs[:, None])["status"] == "engine_contract_error"
    assert state.calibrate_on_observation(prefix["d_01"][0])["mode"] == "invalid_incumbent"


@pytest.mark.parametrize("slope", [18., 30.])
def test_hegel_and_archive_local_affine_slope_parity(slope):
    import run_u4_empowered_dialectical_benchmark as runner
    x = np.array([[0., 0.], [1., .5], [2., -.5], [3., 1.]])
    obs = _make_obs("steep", "d_00", ("x0", "x1"), x, slope*x[:, 0])
    state = u4b.U4MemoryArchiveState()
    fit = state.calibrate_on_observation(obs, max_nfev=80)
    hegel = runner._calibrate_theory_slice_readonly(GlobalTheoryState(), obs, allow_concepts=False)
    pred = hegel.predict_rows_detailed(obs.domain, obs.feature_names, obs.x_rows).values
    assert fit["rmse"] < 1e-12
    assert np.sqrt(np.mean((np.array(pred) - obs.y_values)**2)) < 1e-12


def test_nested_archive_fit_accounting(monkeypatch):
    n = 0
    original = u4b.fit_symbolic_regularized
    def counted(*args, **kwargs):
        nonlocal n
        n += 1
        return original(*args, **kwargs)
    monkeypatch.setattr(u4b, "fit_symbolic_regularized", counted)
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    row = u4b.run_u4_external_stream(spec, "Offline_FullHistoryBatch", max_calls_per_lineage=0)
    assert n >= 32 and row["non_llm_work"]["fits"] == n
    assert row["non_llm_work"]["fit_cpu_ms"] > 0


@pytest.mark.parametrize("malformed", [None, {"input_tokens": "bad"}])
def test_partial_usage_preserves_observed_charge_on_disk(tmp_path, monkeypatch, malformed):
    partial = {"input_tokens": 100, "cached_input_tokens": 10, "output_tokens": 20}
    def reply(*args, **kwargs):
        events = [json.dumps({"type": "turn.completed", "usage": u}) for u in (partial, malformed)]
        response = {"scientific_rationale": "none", "shared_model_updates": [], "domain_updates": []}
        return u4b.bridge._CliAttemptOutput(returncode=0, bwrap_kernel_isolated=True,
                                            stdout="\n".join(events), response=json.dumps(response))
    monkeypatch.setattr(u4b.IsolatedU4ExternalGPTClient, "_invoke_codex_sandbox", reply)
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    row = u4b.run_u4_external_stream(spec, "Offline_FullHistoryBatch", transport="live", out_dir=tmp_path, account_name="zl701465")
    assert row["status"] == "paused_unknown_usage"
    receipt = json.loads(next((tmp_path / "checkpoints/calls").glob("*/c*.json")).read_text())["receipt"]
    assert receipt["status"] == "unknown_usage" and receipt["usage_known"] is False
    assert (receipt["prompt_tokens"], receipt["cached_tokens"], receipt["completion_tokens"], receipt["scope1_v2_cost_units"]) == (100, 10, 20, 171)

@pytest.mark.parametrize("arm", ["Strong_Online_MemoryArchive", "Online_PrefixFullHistory"])
def test_at_cap_ambiguous_incumbent_does_not_close_episode(tmp_path, arm):
    spec = u4w.build_u4_lineage("pilot", 0, scale="small")
    original, = spec.episodes[0].observations
    x = np.arange(4.)
    obs = replace(original, x_rows=tuple(zip(x, np.zeros_like(x))), y_values=tuple(x))
    repeat = replace(obs, evidence_id="u4_repeat", step_index=1)
    eps = tuple(replace(ep, observations=(o,)) for ep, o in zip(spec.episodes, (obs, repeat)))
    spec = replace(spec, episodes=eps, nested_calibration_tasks=())
    def propose(*args):
        update = dict(domain=obs.domain, family_id=None, expression=obs.feature_names[0], scope_mode="replace",
                      local_param_names=[], param_bounds=[], scope_guards=[])
        return {"response": dict(scientific_rationale="linear", shared_model_updates=[], domain_updates=[update]),
                "usage": dict(prompt_tokens=10, cached_tokens=0, completion_tokens=2)}
    row = u4b.run_u4_external_stream(spec, arm, protocol={"max_active_queries_per_lineage": 0}, max_calls_per_lineage=1,
                                     out_dir=tmp_path, mock_response_fn=propose)
    first, last = row["episode_timeline"]
    assert first["llm_calls_in_episode"] == 1 and last["llm_calls_in_episode"] == 0
    assert last["step_valid"] and last["zero_call_gate_passed"] is False and last["zero_call_closed"] is False
