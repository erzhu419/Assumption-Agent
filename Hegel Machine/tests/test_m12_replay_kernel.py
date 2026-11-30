"""Exhaustive pytest suite for M12.0–M12.1 Exact Replay Kernel (`R3-04`, `C2` `P0-B`, and `C3` `P1-04`)."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest

from hegel_machine.cognition.m11_benchmark_worlds import build_blind_multiworld_suite
from hegel_machine.cognition.m11_contracts import TheoryNode, WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m12_replay_kernel import (
    REPLAY_CONFIG_SCHEMA_VERSION,
    ExactCounterfactualReplayKernel,
    ReplayIntegrityError,
    ReplayKeyConflictError,
    RevisionTrajectoryStep,
    TrajectoryRecorder,
    build_single_action_replay_config,
    compute_decision_state_digest,
    compute_snapshot_content_digest,
    compute_theory_semantic_digest,
    compute_transition_record_digest,
    configure_single_action_engine,
    execute_single_action_counterfactual,
    extract_engine_replay_config,
    generate_branching_replay_dataset,
    is_complete_v3_replay_config,
)
from hegel_machine.cognition.m12_revision_policy import collect_policy_training_dataset


def _obs(
    evidence_id: str,
    step_index: int,
    domain: str,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    tolerance: float = 0.08,
) -> WorldObservation:
    arr = x_vals.reshape(-1, 1) if x_vals.ndim == 1 else x_vals
    return WorldObservation(
        evidence_id=evidence_id,
        step_index=step_index,
        domain=domain,
        feature_names=tuple(f"x{i}" for i in range(arr.shape[1])),
        x_rows=tuple(tuple(float(v) for v in row) for row in arr),
        y_values=tuple(float(v) for v in y_vals),
        tolerance=tolerance,
    )


def test_m12_0_jsonl_trajectory_recording_and_v3_config_roundtrip(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "traj_m12.jsonl"
    recorder = TrajectoryRecorder(jsonl_path=jsonl_file, extra_config={"suite": "unit_m12_0"})
    engine = recorder.wrap_engine(DialecticalRevisionEngine(arm="FullHegel"))
    theory = GlobalTheoryState()

    x0 = np.linspace(0.05, 0.35, 20)
    x1 = np.linspace(2.2, 3.8, 20)
    obs0 = _obs("ev_0", 0, "drag", x0, 1.5 * x0 + 0.7 * (x0**2), tolerance=0.05)
    obs1 = _obs("ev_1", 1, "drag", x1, 1.5 * x1 + 0.7 * (x1**2), tolerance=0.15)

    rep0 = engine.hegel_step(theory, obs0)
    rep1 = engine.hegel_step(theory, obs1)
    assert rep0.chosen_action == "LocalRefit"
    assert rep1.chosen_action == "Generalize"

    loaded = TrajectoryRecorder.load_jsonl(jsonl_file)
    assert len(loaded) == 2
    for st in loaded:
        st.verify_record_integrity()
        assert is_complete_v3_replay_config(st.execution_config)
        assert st.execution_config["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION
        assert st.execution_config["lambda_mdl"] == 0.03
        assert st.execution_config["mu_cost"] == 0.005
        assert st.execution_config["tie_margin"] == 0.045
        assert st.execution_config["extra_config"] == {"suite": "unit_m12_0"}
        assert len(st.pre_theory_sha256) == 64
        assert len(st.pre_decision_state_digest) == 64
        assert len(st.lookup_key) == 64
        assert len(st.transition_record_digest) == 64
        assert st.historical_cost["explain_obligation_calls"] >= 1

    assert loaded[1].pre_theory_sha256 == loaded[0].post_theory_sha256
    assert loaded[1].chosen_action == "Generalize"
    assert len(loaded[1].candidate_records) >= 2


def test_m12_1_verified_exact_transition_and_c3_receipt_delta_parity(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "strict_replay.jsonl"
    recorder = TrajectoryRecorder(jsonl_path=jsonl_file)
    engine = DialecticalRevisionEngine(arm="FullHegel")
    theory = GlobalTheoryState()

    x0 = np.linspace(0.05, 0.35, 20)
    x1 = np.linspace(2.2, 3.8, 20)
    obs0 = _obs("s0", 0, "fluid", x0, 1.6 * x0 + 0.8 * (x0**2), tolerance=0.05)
    obs1 = _obs("s1", 1, "fluid", x1, 1.6 * x1 + 0.8 * (x1**2), tolerance=0.15)

    recorder.run_step(engine, theory, obs0)
    recorder.run_step(engine, theory, obs1)
    final_expected_sha = theory.theory_sha256()
    final_expected_dec = compute_decision_state_digest(theory)

    kernel = ExactCounterfactualReplayKernel.from_jsonl(jsonl_file)
    assert kernel.conflict_count == 0

    # 1. Step 0 verified exact transition: 0 prior validated obligations + 1 incoming RMSE check = 1 actual call!
    replay_th = GlobalTheoryState()
    c0_before = replay_th.verification_receipts.counts().get("explain_obligation", 0)
    out0 = kernel.replay_step(replay_th, obs0, "LocalRefit")
    c0_after = replay_th.verification_receipts.counts().get("explain_obligation", 0)
    assert out0.source == "verified_exact_transition"
    assert out0.executed is True
    assert out0.verifier_calls_charged == 1
    assert out0.actual_replay_cost["explain_obligation_calls"] == 1
    assert (c0_after - c0_before) == out0.verifier_calls_charged
    assert out0.replayed_historical_cost is not None
    assert out0.replayed_historical_cost["explain_obligation_calls"] >= 1

    # 2. Strict rejection (`unknown_unrecorded`) when `verifier_version` diverges -> 0 actual calls!
    c_miss_before = replay_th.verification_receipts.counts().get("explain_obligation", 0)
    bad_ver = kernel.replay_step(replay_th, obs1, "Generalize", verifier_version="m11_v999", mutate_theory=False)
    assert bad_ver.source == "unknown_unrecorded"
    assert bad_ver.executed is False
    assert bad_ver.reason == "verifier_version_mismatch"
    assert bad_ver.verifier_calls_charged == 0
    assert replay_th.verification_receipts.counts().get("explain_obligation", 0) == c_miss_before

    # 3. Strict rejection (`unknown_unrecorded`) when `proposed_action` was never recorded!
    bad_act = kernel.replay_step(replay_th, obs1, "Specialize", mutate_theory=False)
    assert bad_act.source == "unknown_unrecorded"
    assert bad_act.executed is False
    assert bad_act.reason == "unrecorded_counterfactual_action"
    assert bad_act.verifier_calls_charged == 0

    # 4. Strict rejection (`unknown_unrecorded`) when incoming `obs` diverges!
    obs1_perturbed = _obs("s1", 1, "fluid", x1, 1.6 * x1 + 0.8 * (x1**2) + 1e-4, tolerance=0.15)
    bad_obs = kernel.replay_step(replay_th, obs1_perturbed, "Generalize", mutate_theory=False)
    assert bad_obs.source == "unknown_unrecorded"
    assert bad_obs.executed is False

    # 5. Strict rejection (`unknown_unrecorded`) when pre-state diverges!
    mutated_th = replay_th.clone()
    mutated_th.upsert_node(
        TheoryNode(
            node_id="extra_perturbation",
            domain="other_dom",
            layer_role="mid_mechanism",
            claim="Perturbed state",
            basis_terms=["x0"],
            weights=[1.0],
        )
    )
    bad_state = kernel.replay_step(mutated_th, obs1, "Generalize", mutate_theory=False)
    assert bad_state.source == "unknown_unrecorded"
    assert bad_state.reason == "divergent_pre_theory_state"

    # 6. Step 1 verified exact transition: 1 prior validated obligation (`s0`) + 1 incoming (`s1`) = 2 actual calls,
    #    strictly separated from historical simulated cost (`>= 10` calls)!
    c1_before = replay_th.verification_receipts.counts().get("explain_obligation", 0)
    out1 = kernel.replay_step(replay_th, obs1, "Generalize")
    c1_after = replay_th.verification_receipts.counts().get("explain_obligation", 0)
    assert out1.source == "verified_exact_transition"
    assert out1.verifier_calls_charged == 2
    assert out1.actual_replay_cost["explain_obligation_calls"] == 2
    assert (c1_after - c1_before) == 2
    assert out1.replayed_historical_cost is not None
    assert out1.replayed_historical_cost["explain_obligation_calls"] >= 10
    assert out1.replayed_historical_cost["explain_obligation_calls"] != out1.actual_replay_cost["explain_obligation_calls"]
    assert replay_th.theory_sha256() == final_expected_sha
    assert compute_decision_state_digest(replay_th) == final_expected_dec


def test_m12_1_branching_replay_dataset_and_true_counterfactual_exec_parity(tmp_path: Path) -> None:
    x0 = np.linspace(0.05, 0.35, 20)
    x1 = np.linspace(2.2, 3.8, 20)
    x2 = np.linspace(0.9, 1.8, 20)
    stream = [
        _obs("b0", 0, "mech", x0, 1.4 * x0 + 0.9 * (x0**2), tolerance=0.05),
        _obs("b1", 1, "mech", x1, 1.4 * x1 + 0.9 * (x1**2), tolerance=0.16),
        _obs("b2", 2, "mech", x2, 1.4 * x2 + 0.9 * (x2**2), tolerance=0.10),
    ]
    jsonl_path = tmp_path / "branching.jsonl"
    steps, kernel = generate_branching_replay_dataset(
        worlds=[stream],
        branch_actions=("LocalRefit", "Specialize", "Generalize"),
        jsonl_path=jsonl_path,
    )
    assert len(steps) >= 5
    assert kernel.conflict_count == 0

    th_branch = GlobalTheoryState()
    r0 = kernel.replay_step(th_branch, stream[0], "LocalRefit")
    assert r0.source == "verified_exact_transition"

    avail_at_s1 = kernel.available_actions(th_branch, stream[1])
    assert "Generalize" in avail_at_s1
    assert "Specialize" in avail_at_s1

    th_live_cf = th_branch.clone()
    spec_cfg = build_single_action_replay_config("Specialize")
    out_spec_cached = kernel.replay_step(th_branch, stream[1], "Specialize", execution_config=spec_cfg)
    rep_spec_live = execute_single_action_counterfactual(th_live_cf, stream[1], "Specialize")
    assert out_spec_cached.source == "verified_exact_transition"
    assert th_branch.theory_sha256() == th_live_cf.theory_sha256()
    assert compute_decision_state_digest(th_branch) == compute_decision_state_digest(th_live_cf)
    assert out_spec_cached.step_report is not None
    assert abs(out_spec_cached.step_report.final_rmse - rep_spec_live.final_rmse) < 1e-12

    gen_cfg = build_single_action_replay_config("Generalize")
    miss_at_b2 = kernel.replay_step(th_branch, stream[2], "Generalize", execution_config=gen_cfg, mutate_theory=False)
    assert miss_at_b2.source == "unknown_unrecorded"

    th_live_b2 = GlobalTheoryState.from_dict(th_branch.snapshot())
    ev_b2_before = th_branch.verification_receipts.counts().get("explain_obligation", 0)
    exec_at_b2 = kernel.replay_step(
        th_branch,
        stream[2],
        "Generalize",
        execution_config=gen_cfg,
        fallback_execute_fn=execute_single_action_counterfactual,
    )
    ev_b2_after = th_branch.verification_receipts.counts().get("explain_obligation", 0)
    rep_live_b2 = execute_single_action_counterfactual(th_live_b2, stream[2], "Generalize")
    assert exec_at_b2.source == "true_counterfactual_exec"
    assert exec_at_b2.executed is True
    assert exec_at_b2.verifier_calls_charged == (ev_b2_after - ev_b2_before)
    assert exec_at_b2.verifier_calls_charged >= 1
    assert th_branch.theory_sha256() == th_live_b2.theory_sha256()
    assert exec_at_b2.step_report is not None
    assert abs(exec_at_b2.step_report.final_rmse - rep_live_b2.final_rmse) < 1e-12


# ============================================================================
# Original Round 3 `R3-04` (`P0-04`) Regressions + `C3` Rollback Cost Parity
# ============================================================================


def test_r3_04_counterexample_1_zero_silent_overwrites_and_conflict_rejection() -> None:
    train_worlds = build_blind_multiworld_suite(n_worlds=3, base_seed=7026)
    _, steps, kernel = collect_policy_training_dataset(train_worlds, max_snapshots_per_world=16)
    assert len(steps) >= 20
    assert kernel.conflict_count == 0

    forged = deepcopy(steps[0])
    forged.post_theory_sha256 = "f" * 64
    forged.transition_record_digest = ""
    with pytest.raises((ReplayKeyConflictError, ReplayIntegrityError)):
        kernel.add_step(forged)

    forged.transition_record_digest = compute_transition_record_digest(
        pre_theory_sha256=forged.pre_theory_sha256,
        pre_decision_state_digest=forged.pre_decision_state_digest,
        evidence_prefix_digest=forged.evidence_prefix_digest,
        action_digest=forged.action_digest,
        config_digest=forged.config_digest,
        chosen_action=forged.chosen_action,
        post_theory_sha256=forged.post_theory_sha256,
        post_decision_state_digest=forged.post_decision_state_digest,
        post_snapshot_digest=forged.post_snapshot_digest,
        step_report=forged.step_report,
        historical_cost=forged.historical_cost,
    )
    with pytest.raises(ReplayKeyConflictError, match="Conflicting replay transition"):
        kernel.add_step(forged)


def test_r3_04_counterexample_2_ever_validated_and_next_seq_cannot_collide_or_bypass_retention() -> None:
    x = np.linspace(0.2, 1.5, 20)
    obs_pos = _obs("ev_pos", 0, "kin", x, 2.0 * x, tolerance=0.05)
    obs_neg = _obs("ev_neg", 1, "kin", x, -2.0 * x, tolerance=0.05)

    state_b = GlobalTheoryState()
    DialecticalRevisionEngine(arm="FullHegel").hegel_step(state_b, obs_pos)

    state_a = state_b.clone()
    state_a.obligations["ev_pos"].ever_validated = False
    state_a.obligations["ev_pos"].epistemic_status = "unresolved"
    assert state_a.obligations["ev_pos"].ever_validated is False
    assert state_b.obligations["ev_pos"].ever_validated is True
    assert compute_theory_semantic_digest(state_a) == compute_theory_semantic_digest(state_b)

    dec_a = compute_decision_state_digest(state_a, incoming_obs=obs_neg)
    dec_b = compute_decision_state_digest(state_b, incoming_obs=obs_neg)
    assert dec_a != dec_b

    state_b_seq1000 = state_b.clone()
    state_b_seq1000.next_candidate_seq = 1000
    assert compute_theory_semantic_digest(state_b) == compute_theory_semantic_digest(state_b_seq1000)
    assert compute_decision_state_digest(state_b) != compute_decision_state_digest(state_b_seq1000)

    rec = TrajectoryRecorder()
    eng = configure_single_action_engine(DialecticalRevisionEngine(arm="FullHegel"), "LocalRefit")
    rep_a = rec.run_step(eng, state_a, obs_neg, action_key_override="LocalRefit", is_counterfactual_branch=True)
    assert rep_a.chosen_action == "LocalRefit"

    kernel = ExactCounterfactualReplayKernel(rec.steps)
    cfg = build_single_action_replay_config("LocalRefit")

    b_before = state_b.theory_sha256()
    out_b = kernel.replay_step(state_b, obs_neg, "LocalRefit", execution_config=cfg, mutate_theory=True)
    assert out_b.source == "unknown_unrecorded"
    assert out_b.executed is False
    assert state_b.theory_sha256() == b_before
    assert state_b.historical_retention_rate() == 1.0


def test_r3_04_and_c3_tampered_snapshot_and_mid_verification_rollback_preserve_real_receipts() -> None:
    """Tests both pre-restore snapshot digest rejection AND mid-verification rollback cost preservation (`C3`)."""
    x = np.linspace(0.1, 1.0, 20)
    obs0 = _obs("t0", 0, "opt", x, 2.5 * x, tolerance=0.05)

    rec = TrajectoryRecorder()
    th = GlobalTheoryState()
    rec.run_step(DialecticalRevisionEngine(arm="FullHegel"), th, obs0)

    kernel = ExactCounterfactualReplayKernel(rec.steps)
    stored_step = next(iter(kernel._index.values()))
    assert stored_step.post_theory_snapshot is not None

    # Part A: Corrupt stored snapshot weights `+100.0` without re-signing -> fails pre-restore digest check (`0` calls)
    first_nid = next(iter(stored_step.post_theory_snapshot["nodes"]))
    stored_step.post_theory_snapshot["nodes"][first_nid]["weights"][0] += 100.0

    victim_th = GlobalTheoryState()
    pre_sha = victim_th.theory_sha256()
    ev0 = victim_th.verification_receipts.counts().get("explain_obligation", 0)
    with pytest.raises(ReplayIntegrityError, match="invalid_snapshot_integrity") as exc_info:
        kernel.replay_step(victim_th, obs0, "LocalRefit", mutate_theory=True)
    assert exc_info.value.verifier_calls_charged == 0
    assert victim_th.verification_receipts.counts().get("explain_obligation", 0) == ev0
    assert victim_th.theory_sha256() == pre_sha

    out_bad = kernel.replay_step(victim_th, obs0, "LocalRefit", mutate_theory=True, strict_integrity_errors=False)
    assert out_bad.source == "invalid_snapshot_integrity"
    assert out_bad.executed is False
    assert out_bad.verifier_calls_charged == 0
    assert victim_th.theory_sha256() == pre_sha

    # Part B (`C3`): Craft a record with valid digests whose `step_report.final_rmse` disagrees with actual snapshot RMSE!
    # Re-verification runs `tmp_state.explain_obligation(obs0)` (`1` real call!), then raises/rolls back;
    # the `1` real `explain_obligation` call MUST NOT vanish on rollback!
    rec_clean = TrajectoryRecorder()
    th_clean = GlobalTheoryState()
    rec_clean.run_step(DialecticalRevisionEngine(arm="FullHegel"), th_clean, obs0)
    forged_rmse_step = deepcopy(rec_clean.steps[0])
    forged_rmse_step.step_report["final_rmse"] = 0.4321  # lies about incoming RMSE (`true ~ 0.0`)
    forged_rmse_step.post_snapshot_digest = compute_snapshot_content_digest(forged_rmse_step.post_theory_snapshot)
    forged_rmse_step.transition_record_digest = compute_transition_record_digest(
        pre_theory_sha256=forged_rmse_step.pre_theory_sha256,
        pre_decision_state_digest=forged_rmse_step.pre_decision_state_digest,
        evidence_prefix_digest=forged_rmse_step.evidence_prefix_digest,
        action_digest=forged_rmse_step.action_digest,
        config_digest=forged_rmse_step.config_digest,
        chosen_action=forged_rmse_step.chosen_action,
        post_theory_sha256=forged_rmse_step.post_theory_sha256,
        post_decision_state_digest=forged_rmse_step.post_decision_state_digest,
        post_snapshot_digest=forged_rmse_step.post_snapshot_digest,
        step_report=forged_rmse_step.step_report,
        historical_cost=forged_rmse_step.historical_cost,
    )
    kernel_mid_fail = ExactCounterfactualReplayKernel([forged_rmse_step])

    rollback_th = GlobalTheoryState()
    rb_sha_before = rollback_th.theory_sha256()
    rb_ev_before = rollback_th.verification_receipts.counts().get("explain_obligation", 0)
    out_rb = kernel_mid_fail.replay_step(
        rollback_th,
        obs0,
        "LocalRefit",
        mutate_theory=True,
        strict_integrity_errors=False,
    )
    rb_ev_after = rollback_th.verification_receipts.counts().get("explain_obligation", 0)
    assert out_rb.source == "invalid_snapshot_integrity"
    assert out_rb.executed is False
    assert rollback_th.theory_sha256() == rb_sha_before  # scientific state 100% rolled back!
    assert (rb_ev_after - rb_ev_before) == 1  # real verification work did NOT vanish on rollback!
    assert out_rb.verifier_calls_charged == 1
    assert out_rb.actual_replay_cost["explain_obligation_calls"] == 1


def test_r3_04_counterexample_4_missing_snapshot_returns_recorded_result_only_executed_false() -> None:
    x = np.linspace(0.1, 1.0, 20)
    obs0 = _obs("m0", 0, "opt", x, 1.8 * x, tolerance=0.05)

    rec_light = TrajectoryRecorder(store_post_snapshots=False)
    th = GlobalTheoryState()
    rec_light.run_step(DialecticalRevisionEngine(arm="FullHegel"), th, obs0)

    kernel_light = ExactCounterfactualReplayKernel(rec_light.steps)
    replay_th = GlobalTheoryState()
    pre_sha = replay_th.theory_sha256()
    ev_before = replay_th.verification_receipts.counts().get("explain_obligation", 0)

    out = kernel_light.replay_step(replay_th, obs0, "LocalRefit", mutate_theory=True)
    ev_after = replay_th.verification_receipts.counts().get("explain_obligation", 0)
    assert out.source == "recorded_result_only"
    assert out.executed is False
    assert out.replayed_historical_cost is not None
    assert out.replayed_historical_cost["explain_obligation_calls"] >= 1
    assert out.actual_replay_cost["explain_obligation_calls"] == 0
    assert (ev_after - ev_before) == 0
    assert replay_th.theory_sha256() == pre_sha


# ============================================================================
# Final Closure `C2` (`P0-B`) Configuration Identity & Fail-Closed Regressions
# ============================================================================


def test_c2_p0_b_lambda_mu_tie_and_extra_config_isolation_and_exact_hit(tmp_path: Path) -> None:
    """`C2` (`P0-B`): Same state & action under `lambda_mdl=0.03` vs `10.0` (or `mu_cost`/`tie_margin`/`extra_config`) NEVER cross-hit!"""
    # Construct pre-state where `Generalize` has competing 2-term vs 3-term candidates whose winner flips under `lambda_mdl=10.0`
    rng = np.random.default_rng(202612)
    x0 = np.column_stack([np.linspace(0.05, 0.30, 20), rng.uniform(-0.5, 0.5, size=20)])
    y0 = 1.5 * x0[:, 0] + 0.8 * (x0[:, 0] ** 2) + 0.045 * x0[:, 1]
    obs0 = _obs("c2_0", 0, "dyn", x0, y0, tolerance=0.08)

    x1 = np.column_stack([np.linspace(1.8, 3.4, 24), rng.uniform(-0.5, 0.5, size=24)])
    y1 = 1.5 * x1[:, 0] + 0.8 * (x1[:, 0] ** 2) + 0.045 * x1[:, 1]
    obs1 = _obs("c2_1", 1, "dyn", x1, y1, tolerance=0.12)

    base_state = GlobalTheoryState()
    DialecticalRevisionEngine(arm="FullHegel").hegel_step(base_state, obs0)

    # Verify live `lambda_mdl=0.03` vs `lambda_mdl=10.0` produce genuinely different post-states on `Generalize`!
    eng_a = configure_single_action_engine(
        DialecticalRevisionEngine(arm="FullHegel", lambda_mdl=0.03, mu_cost=0.005, tie_margin=0.045),
        "Generalize",
    )
    eng_b = configure_single_action_engine(
        DialecticalRevisionEngine(arm="FullHegel", lambda_mdl=10.0, mu_cost=0.005, tie_margin=0.045),
        "Generalize",
    )

    state_live_a = base_state.clone()
    state_live_b = base_state.clone()
    jsonl_a = tmp_path / "only_lambda_003.jsonl"
    rec_a = TrajectoryRecorder(jsonl_path=jsonl_a, extra_config={"profile": "alpha", "budget": 2})
    rep_a = rec_a.run_step(eng_a, state_live_a, obs1, action_key_override="Generalize", is_counterfactual_branch=True)
    rep_b = eng_b.hegel_step(state_live_b, obs1)
    assert rep_a.chosen_action == "Generalize"
    assert rep_b.chosen_action == "Generalize"
    assert state_live_a.theory_sha256() != state_live_b.theory_sha256()

    # Load kernel containing ONLY config A (`lambda_mdl=0.03`, `extra_config={"profile": "alpha", "budget": 2}`)
    kernel_only_a = ExactCounterfactualReplayKernel.from_jsonl(jsonl_a)

    # 1. Querying with config B (`lambda_mdl=10.0`) MUST MISS (`unknown_unrecorded`), NEVER `verified_exact_transition`!
    q_th = base_state.clone()
    eng_b_alpha = configure_single_action_engine(
        DialecticalRevisionEngine(arm="FullHegel", lambda_mdl=10.0, mu_cost=0.005, tie_margin=0.045),
        "Generalize",
    )
    eng_b_alpha.replay_extra_config = {"profile": "alpha", "budget": 2}  # type: ignore[attr-defined]
    miss_lambda = kernel_only_a.replay_step(q_th, obs1, "Generalize", execution_config=eng_b_alpha, mutate_theory=True)
    assert miss_lambda.source == "unknown_unrecorded"
    assert miss_lambda.executed is False
    assert miss_lambda.reason == "divergent_execution_config"
    assert q_th.theory_sha256() == base_state.theory_sha256()

    # 2. Querying with different `mu_cost`, `tie_margin`, or `extra_config` MUST ALSO MISS!
    for bad_cfg in (
        build_single_action_replay_config("Generalize", lambda_mdl=0.03, mu_cost=0.25, extra_config={"profile": "alpha", "budget": 2}),
        build_single_action_replay_config("Generalize", lambda_mdl=0.03, tie_margin=0.25, extra_config={"profile": "alpha", "budget": 2}),
        build_single_action_replay_config("Generalize", lambda_mdl=0.03, extra_config={"profile": "beta", "budget": 2}),
        None,  # default `extra_config={}` != `{"profile": "alpha", "budget": 2}`!
    ):
        m_out = kernel_only_a.replay_step(q_th, obs1, "Generalize", execution_config=bad_cfg, mutate_theory=True)
        assert m_out.source == "unknown_unrecorded"
        assert m_out.executed is False
        assert q_th.theory_sha256() == base_state.theory_sha256()

    # 3. Querying with exact matching config A (`lambda_mdl=0.03` + `extra_config={"budget": 2, "profile": "alpha"}`) HITS!
    exact_cfg_a = build_single_action_replay_config(
        "Generalize",
        lambda_mdl=0.03,
        mu_cost=0.005,
        tie_margin=0.045,
        extra_config={"budget": 2, "profile": "alpha"},  # key order normalized canonically!
    )
    hit_a = kernel_only_a.replay_step(q_th, obs1, "Generalize", execution_config=exact_cfg_a, mutate_theory=True)
    assert hit_a.source == "verified_exact_transition"
    assert hit_a.executed is True
    assert q_th.theory_sha256() == state_live_a.theory_sha256()


def test_c2_fail_closed_on_unidentifiable_callbacks_invalid_extra_config_and_legacy_records(tmp_path: Path) -> None:
    """`C2`: Unidentifiable callbacks, unserializable/nondeterministic `extra_config`, and legacy pre-v3 records fail closed!"""
    x0 = np.linspace(0.1, 0.9, 20)
    obs0 = _obs("u0", 0, "chem", x0, 2.2 * x0, tolerance=0.05)

    # 1. Engine with unidentifiable `external_proposer` lambda -> `unsupported_exact_replay_config`, even if recorded!
    eng_unid = DialecticalRevisionEngine(arm="FullHegel", external_proposer=lambda *a, **k: None)
    cfg_unid = extract_engine_replay_config(eng_unid)
    assert cfg_unid["config_supported_for_exact_replay"] is False

    rec_unid = TrajectoryRecorder()
    th_rec = GlobalTheoryState()
    rec_unid.run_step(eng_unid, th_rec, obs0)
    kernel_unid = ExactCounterfactualReplayKernel(rec_unid.steps)

    q_th = GlobalTheoryState()
    out_unid = kernel_unid.replay_step(q_th, obs0, "LocalRefit", execution_config=eng_unid, mutate_theory=True)
    assert out_unid.source == "unsupported_exact_replay_config"
    assert out_unid.executed is False
    assert q_th.theory_sha256() == GlobalTheoryState().theory_sha256()

    # 2. Callback with explicit declared `replay_callback_id` IS supported and isolates distinct IDs!
    def _declared_proposer_v1(*_a: object, **_k: object) -> None:
        return None

    def _declared_proposer_v2(*_a: object, **_k: object) -> None:
        return None

    _declared_proposer_v1.replay_callback_id = "det_proposer_v1"  # type: ignore[attr-defined]
    _declared_proposer_v2.replay_callback_id = "det_proposer_v2"  # type: ignore[attr-defined]

    eng_dec1 = DialecticalRevisionEngine(arm="FullHegel", external_proposer=_declared_proposer_v1)
    eng_dec2 = DialecticalRevisionEngine(arm="FullHegel", external_proposer=_declared_proposer_v2)
    rec_dec = TrajectoryRecorder()
    th_dec_live = GlobalTheoryState()
    rec_dec.run_step(eng_dec1, th_dec_live, obs0)
    kernel_dec = ExactCounterfactualReplayKernel(rec_dec.steps)

    q_dec = GlobalTheoryState()
    miss_dec2 = kernel_dec.replay_step(q_dec, obs0, "LocalRefit", execution_config=eng_dec2)
    assert miss_dec2.source == "unknown_unrecorded"
    assert miss_dec2.executed is False

    hit_dec1 = kernel_dec.replay_step(q_dec, obs0, "LocalRefit", execution_config=eng_dec1)
    assert hit_dec1.source == "verified_exact_transition"
    assert hit_dec1.executed is True
    assert q_dec.theory_sha256() == th_dec_live.theory_sha256()

    # 3. Non-serializable / NaN / nondeterministic `extra_config` or unknown config dict keys -> fail closed!
    for bad_exec_cfg in (
        {"extra_config": {"bad_fn": lambda z: z}},
        {"extra_config": {"bad_nan": float("nan")}},
        {"extra_config": {"nondeterministic": True}},
        {"lamda_mdl_typo": 10.0},
    ):
        out_bad_cfg = kernel_dec.replay_step(GlobalTheoryState(), obs0, "LocalRefit", execution_config=bad_exec_cfg)
        assert out_bad_cfg.source == "unsupported_exact_replay_config"
        assert out_bad_cfg.executed is False

    # 4. Legacy pre-v3 record lacking `lambda_mdl` / `mu_cost` / `tie_margin` / `m12_replay_config_v3` MUST NOT promote!
    rec_v3 = TrajectoryRecorder()
    th_v3 = GlobalTheoryState()
    rec_v3.run_step(DialecticalRevisionEngine(arm="FullHegel"), th_v3, obs0)
    legacy_dict = rec_v3.steps[0].to_dict()
    legacy_dict["schema_version"] = "m12_exact_replay_v2_r3"
    legacy_dict["execution_config"] = {
        "verifier_version": "m11_v2",
        "arm": "FullHegel",
        "allowed_actions": ["LocalRefit"],
        "use_blanket": True,
        "has_active_query_oracle": False,
        "has_external_proposer": False,
    }
    legacy_jsonl = tmp_path / "legacy_v2.jsonl"
    legacy_jsonl.write_text(json.dumps(legacy_dict) + "\n", encoding="utf-8")

    loaded_legacy = TrajectoryRecorder.load_jsonl(legacy_jsonl)
    assert len(loaded_legacy) == 1
    assert not is_complete_v3_replay_config(loaded_legacy[0].execution_config)

    kernel_legacy = ExactCounterfactualReplayKernel(loaded_legacy)
    # Querying with `execution_config=None` OR explicit v3 config MUST NEVER return `verified_exact_transition`!
    out_leg_default = kernel_legacy.replay_step(GlobalTheoryState(), obs0, "LocalRefit", execution_config=None)
    assert out_leg_default.source == "unsupported_exact_replay_config"
    assert out_leg_default.executed is False

    out_leg_v3 = kernel_legacy.replay_step(
        GlobalTheoryState(),
        obs0,
        "LocalRefit",
        execution_config=build_single_action_replay_config("LocalRefit"),
    )
    assert out_leg_v3.source in {"unknown_unrecorded", "unsupported_exact_replay_config"}
    assert out_leg_v3.executed is False
