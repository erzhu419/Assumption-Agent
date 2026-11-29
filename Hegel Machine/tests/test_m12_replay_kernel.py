"""Exhaustive pytest suite for M12.0–M12.1 Trajectory Instrumentation & Hardened Exact Replay Kernel (`R3-04`)."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import numpy as np
import pytest

from hegel_machine.cognition.m11_benchmark_worlds import build_blind_multiworld_suite
from hegel_machine.cognition.m11_contracts import TheoryNode, WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m12_replay_kernel import (
    ExactCounterfactualReplayKernel,
    ReplayIntegrityError,
    ReplayKeyConflictError,
    TrajectoryRecorder,
    build_single_action_replay_config,
    compute_decision_state_digest,
    compute_theory_semantic_digest,
    execute_single_action_counterfactual,
    generate_branching_replay_dataset,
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


def test_m12_0_jsonl_trajectory_recording_and_three_digest_separation(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "traj_m12.jsonl"
    recorder = TrajectoryRecorder(jsonl_path=jsonl_file)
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
        assert len(st.pre_theory_sha256) == 64
        assert len(st.pre_decision_state_digest) == 64
        assert len(st.lookup_key) == 64
        assert len(st.transition_record_digest) == 64
        assert st.historical_cost["explain_obligation_calls"] >= 1

    assert loaded[1].pre_theory_sha256 == loaded[0].post_theory_sha256
    assert loaded[1].chosen_action == "Generalize"
    assert len(loaded[1].candidate_records) >= 2
    assert any(c["approved"] is True and c["action"] == "Generalize" for c in loaded[1].candidate_records)
    assert any(c["approved"] is False for c in loaded[1].candidate_records)


def test_m12_1_verified_exact_transition_and_strict_rejection_on_divergence(tmp_path: Path) -> None:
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

    # 1. Verified exact transition across rollout from fresh GlobalTheoryState
    replay_th = GlobalTheoryState()
    out0 = kernel.replay_step(replay_th, obs0, "LocalRefit")
    assert out0.source == "verified_exact_transition"
    assert out0.executed is True
    assert out0.verifier_calls_charged == 0
    assert out0.actual_replay_cost["explain_obligation_calls"] == 0
    assert out0.replayed_historical_cost is not None
    assert out0.replayed_historical_cost["explain_obligation_calls"] >= 1

    # 2. Strict rejection (`unknown_unrecorded`) when `verifier_version` diverges!
    bad_ver = kernel.replay_step(replay_th, obs1, "Generalize", verifier_version="m11_v999", mutate_theory=False)
    assert bad_ver.source == "unknown_unrecorded"
    assert bad_ver.executed is False
    assert bad_ver.reason == "verifier_version_mismatch"

    # 3. Strict rejection (`unknown_unrecorded`) when `proposed_action` was never recorded!
    bad_act = kernel.replay_step(replay_th, obs1, "Specialize", mutate_theory=False)
    assert bad_act.source == "unknown_unrecorded"
    assert bad_act.executed is False
    assert bad_act.reason == "unrecorded_counterfactual_action"

    # 4. Strict rejection (`unknown_unrecorded`) when incoming `obs` diverges (`decision_state_digest` changes)!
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

    # Finish exact step 1 on untouched `replay_th` -> matches both semantic & full decision-state digests!
    out1 = kernel.replay_step(replay_th, obs1, "Generalize")
    assert out1.source == "verified_exact_transition"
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

    # Take single-action counterfactual `"Specialize"` branch using its explicit `execution_config`
    th_live_cf = th_branch.clone()
    spec_cfg = build_single_action_replay_config("Specialize")
    out_spec_cached = kernel.replay_step(th_branch, stream[1], "Specialize", execution_config=spec_cfg)
    rep_spec_live = execute_single_action_counterfactual(th_live_cf, stream[1], "Specialize")
    assert out_spec_cached.source == "verified_exact_transition"
    assert th_branch.theory_sha256() == th_live_cf.theory_sha256()
    assert compute_decision_state_digest(th_branch) == compute_decision_state_digest(th_live_cf)
    assert out_spec_cached.step_report is not None
    assert abs(out_spec_cached.step_report.final_rmse - rep_spec_live.final_rmse) < 1e-12

    # At `b2` from `s_2^(Specialize)`: unrecorded -> `unknown_unrecorded` without fallback
    gen_cfg = build_single_action_replay_config("Generalize")
    miss_at_b2 = kernel.replay_step(th_branch, stream[2], "Generalize", execution_config=gen_cfg, mutate_theory=False)
    assert miss_at_b2.source == "unknown_unrecorded"

    # With `fallback_execute_fn` -> executes true counterfactual branching & charges real verifier calls!
    th_live_b2 = th_branch.clone()
    exec_at_b2 = kernel.replay_step(
        th_branch,
        stream[2],
        "Generalize",
        execution_config=gen_cfg,
        fallback_execute_fn=execute_single_action_counterfactual,
    )
    rep_live_b2 = execute_single_action_counterfactual(th_live_b2, stream[2], "Generalize")
    assert exec_at_b2.source == "true_counterfactual_exec"
    assert exec_at_b2.executed is True
    assert exec_at_b2.verifier_calls_charged >= 1
    assert th_branch.theory_sha256() == th_live_b2.theory_sha256()
    assert exec_at_b2.step_report is not None
    assert abs(exec_at_b2.step_report.final_rmse - rep_live_b2.final_rmse) < 1e-12


# ============================================================================
# Mandatory Round 3 `R3-04` (`P0-04`) GPT-6 Pro Counterexample Regressions
# ============================================================================


def test_r3_04_counterexample_1_zero_silent_overwrites_and_conflict_rejection() -> None:
    """`R3-04` #1: Training dataset builds with `0` key conflicts; conflicting post-states raise `ReplayKeyConflictError`."""
    train_worlds = build_blind_multiworld_suite(n_worlds=3, base_seed=7026)
    _, steps, kernel = collect_policy_training_dataset(train_worlds, max_snapshots_per_world=16)
    assert len(steps) >= 20
    assert kernel.conflict_count == 0

    # Inject a synthetic conflicting transition under an existing `lookup_key` -> MUST raise `ReplayKeyConflictError`!
    forged = deepcopy(steps[0])
    forged.post_theory_sha256 = "f" * 64
    forged.transition_record_digest = ""  # recomputed on check if bypassed, or fails conflict gate
    with pytest.raises((ReplayKeyConflictError, ReplayIntegrityError)):
        kernel.add_step(forged)

    # Recompute `transition_record_digest` cleanly so record-level integrity passes, isolating `ReplayKeyConflictError`!
    from hegel_machine.cognition.m12_replay_kernel import compute_transition_record_digest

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
    """`R3-04` #2: GPT-6 Pro `y=2x` vs `y=-2x` `ever_validated=False` vs `True` + `next_candidate_seq` separation."""
    x = np.linspace(0.2, 1.5, 20)
    obs_pos = _obs("ev_pos", 0, "kin", x, 2.0 * x, tolerance=0.05)
    obs_neg = _obs("ev_neg", 1, "kin", x, -2.0 * x, tolerance=0.05)

    # State B: `FullHegel` validated (`ever_validated=True` on `ev_pos`)
    state_b = GlobalTheoryState()
    DialecticalRevisionEngine(arm="FullHegel").hegel_step(state_b, obs_pos)

    # State A: exact clone of `state_b` except `ev_pos` is unvalidated (`ever_validated=False` — GPT-6 Pro Appendix C 2.2!)
    state_a = state_b.clone()
    state_a.obligations["ev_pos"].ever_validated = False
    state_a.obligations["ev_pos"].epistemic_status = "unresolved"
    assert state_a.obligations["ev_pos"].ever_validated is False
    assert state_b.obligations["ev_pos"].ever_validated is True
    assert compute_theory_semantic_digest(state_a) == compute_theory_semantic_digest(state_b)

    # CRITICAL `R3-04` invariant: `decision_state_digest` MUST still separate State A from State B!
    dec_a = compute_decision_state_digest(state_a, incoming_obs=obs_neg)
    dec_b = compute_decision_state_digest(state_b, incoming_obs=obs_neg)
    assert dec_a != dec_b

    # Also check `next_candidate_seq` separation (`1` vs `1000`) on identical `state_b`!
    state_b_seq1000 = state_b.clone()
    state_b_seq1000.next_candidate_seq = 1000
    assert compute_theory_semantic_digest(state_b) == compute_theory_semantic_digest(state_b_seq1000)
    assert compute_decision_state_digest(state_b) != compute_decision_state_digest(state_b_seq1000)

    # Record `LocalRefit` on State A (succeeds by overwriting `y=2x` with `y=-2x` ONLY because `ev_pos` was never validated!)
    rec = TrajectoryRecorder()
    eng = DialecticalRevisionEngine(arm="FullHegel")
    eng.allowed_actions = {"LocalRefit"}
    rep_a = rec.run_step(eng, state_a, obs_neg)
    assert rep_a.chosen_action == "LocalRefit"

    kernel = ExactCounterfactualReplayKernel(rec.steps)
    cfg = build_single_action_replay_config("LocalRefit")

    # Replaying that transition onto State B (`ever_validated=True`) MUST be rejected as `unknown_unrecorded`!
    b_before = state_b.theory_sha256()
    out_b = kernel.replay_step(state_b, obs_neg, "LocalRefit", execution_config=cfg, mutate_theory=True)
    assert out_b.source == "unknown_unrecorded"
    assert out_b.executed is False
    assert state_b.theory_sha256() == b_before
    assert state_b.historical_retention_rate() == 1.0


def test_r3_04_counterexample_3_tampered_snapshot_weights_raises_replay_integrity_error() -> None:
    """`R3-04` #3: Adding `+100.0` to stored snapshot weights with unchanged advertised `post_sha` raises `ReplayIntegrityError`."""
    x = np.linspace(0.1, 1.0, 20)
    obs0 = _obs("t0", 0, "opt", x, 2.5 * x, tolerance=0.05)

    rec = TrajectoryRecorder()
    th = GlobalTheoryState()
    rec.run_step(DialecticalRevisionEngine(arm="FullHegel"), th, obs0)

    kernel = ExactCounterfactualReplayKernel(rec.steps)
    stored_step = next(iter(kernel._index.values()))
    assert stored_step.post_theory_snapshot is not None

    # Corrupt stored snapshot weights `+100.0` WITHOUT changing `post_theory_sha256` or `step_report_dict`!
    first_nid = next(iter(stored_step.post_theory_snapshot["nodes"]))
    stored_step.post_theory_snapshot["nodes"][first_nid]["weights"][0] += 100.0

    victim_th = GlobalTheoryState()
    pre_sha = victim_th.theory_sha256()
    with pytest.raises(ReplayIntegrityError, match="invalid_snapshot_integrity"):
        kernel.replay_step(victim_th, obs0, "LocalRefit", mutate_theory=True)
    # Atomic guarantee: `victim_th` was NEVER mutated!
    assert victim_th.theory_sha256() == pre_sha

    # Non-throwing audit mode returns `invalid_snapshot_integrity` with `executed=False`
    out_bad = kernel.replay_step(victim_th, obs0, "LocalRefit", mutate_theory=True, strict_integrity_errors=False)
    assert out_bad.source == "invalid_snapshot_integrity"
    assert out_bad.executed is False
    assert victim_th.theory_sha256() == pre_sha


def test_r3_04_counterexample_4_missing_snapshot_returns_recorded_result_only_executed_false() -> None:
    """`R3-04` #4: `store_post_snapshots=False` returns `recorded_result_only` (`executed=False`), never claiming restore!"""
    x = np.linspace(0.1, 1.0, 20)
    obs0 = _obs("m0", 0, "opt", x, 1.8 * x, tolerance=0.05)

    rec_light = TrajectoryRecorder(store_post_snapshots=False)
    th = GlobalTheoryState()
    rec_light.run_step(DialecticalRevisionEngine(arm="FullHegel"), th, obs0)

    kernel_light = ExactCounterfactualReplayKernel(rec_light.steps)
    replay_th = GlobalTheoryState()
    pre_sha = replay_th.theory_sha256()

    out = kernel_light.replay_step(replay_th, obs0, "LocalRefit", mutate_theory=True)
    assert out.source == "recorded_result_only"
    assert out.executed is False
    assert out.replayed_historical_cost is not None
    assert out.replayed_historical_cost["explain_obligation_calls"] >= 1
    assert out.actual_replay_cost["explain_obligation_calls"] == 0
    assert replay_th.theory_sha256() == pre_sha
