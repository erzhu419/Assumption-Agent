"""Exhaustive pytest suite for M12.0–M12.1 Trajectory Instrumentation & Exact Counterfactual Replay Kernel."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from hegel_machine.cognition.m11_contracts import TheoryNode, WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m12_replay_kernel import (
    ExactCounterfactualReplayKernel,
    TrajectoryRecorder,
    execute_single_action_counterfactual,
    generate_branching_replay_dataset,
)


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


def test_m12_0_jsonl_trajectory_recording_and_roundtrip(tmp_path: Path) -> None:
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
    assert loaded[0].pre_theory_sha256 != loaded[0].post_theory_sha256
    assert loaded[1].pre_theory_sha256 == loaded[0].post_theory_sha256
    assert loaded[1].chosen_action == "Generalize"
    assert loaded[1].verifier_version == "m11_v2"

    # Candidate records capture MULTIPLE competing proposals (approved & rejected) with real verifier_calls!
    assert len(loaded[1].candidate_records) >= 2
    assert any(c["approved"] is True and c["action"] == "Generalize" for c in loaded[1].candidate_records)
    assert any(c["approved"] is False for c in loaded[1].candidate_records)
    assert all(c["verifier_calls"] >= 1 for c in loaded[1].candidate_records)


def test_m12_1_exact_cache_hit_and_strict_rejection_on_any_divergence(tmp_path: Path) -> None:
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

    kernel = ExactCounterfactualReplayKernel.from_jsonl(jsonl_file)

    # 1. Exact cache hit across full 2-step rollout from fresh GlobalTheoryState (0 verifier calls charged!)
    replay_th = GlobalTheoryState()
    out0 = kernel.replay_step(replay_th, obs0, "LocalRefit")
    assert out0.source == "exact_cache_hit"
    assert out0.executed is True
    assert out0.verifier_calls_charged == 0

    # 2. Strict rejection (`unknown_unrecorded`) when `verifier_version` diverges!
    bad_ver = kernel.replay_step(replay_th, obs1, "Generalize", verifier_version="m11_v999", mutate_theory=False)
    assert bad_ver.source == "unknown_unrecorded"
    assert bad_ver.executed is False
    assert bad_ver.reason == "verifier_version_mismatch"

    # 3. Strict rejection (`unknown_unrecorded`) when `proposed_action` was never recorded as a transition!
    bad_act = kernel.replay_step(replay_th, obs1, "Specialize", mutate_theory=False)
    assert bad_act.source == "unknown_unrecorded"
    assert bad_act.executed is False
    assert bad_act.reason == "unrecorded_counterfactual_action"

    # 4. Strict rejection (`unknown_unrecorded`) when `evidence_prefix_digest` diverges!
    obs1_perturbed = _obs("s1", 1, "fluid", x1, 1.6 * x1 + 0.8 * (x1**2) + 1e-4, tolerance=0.15)
    bad_prefix = kernel.replay_step(replay_th, obs1_perturbed, "Generalize", mutate_theory=False)
    assert bad_prefix.source == "unknown_unrecorded"
    assert bad_prefix.reason == "divergent_evidence_prefix"

    # 5. Strict rejection (`unknown_unrecorded`) when `pre_theory_sha256` diverges (`s'_t != s_t` trap)!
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

    # Finish exact step 1 on untouched `replay_th` -> matches `final_expected_sha` bit-for-bit!
    out1 = kernel.replay_step(replay_th, obs1, "Generalize")
    assert out1.source == "exact_cache_hit"
    assert replay_th.theory_sha256() == final_expected_sha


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

    # Advance to `s_1` via exact cache hit
    th_branch = GlobalTheoryState()
    r0 = kernel.replay_step(th_branch, stream[0], "LocalRefit")
    assert r0.source == "exact_cache_hit"

    # At `s_1`, BOTH `"Generalize"` (primary) AND `"Specialize"` (counterfactual branch) are exact cache hits!
    avail_at_s1 = kernel.available_actions(th_branch, stream[1])
    assert "Generalize" in avail_at_s1
    assert "Specialize" in avail_at_s1

    # Take counterfactual `"Specialize"` branch at `s_1` -> exact cache hit advancing to `s_2^(Specialize)`!
    th_live_cf = th_branch.clone()
    out_spec_cached = kernel.replay_step(th_branch, stream[1], "Specialize")
    rep_spec_live = execute_single_action_counterfactual(th_live_cf, stream[1], "Specialize")
    assert out_spec_cached.source == "exact_cache_hit"
    assert th_branch.theory_sha256() == th_live_cf.theory_sha256()
    assert out_spec_cached.step_report is not None
    assert abs(out_spec_cached.step_report.final_rmse - rep_spec_live.final_rmse) < 1e-12

    # Now at `b2` from `s_2^(Specialize) != s_2^(Generalize)`:
    # Without fallback -> MUST return `unknown_unrecorded` (`divergent_pre_theory_state`)!
    miss_at_b2 = kernel.replay_step(th_branch, stream[2], "Generalize", mutate_theory=False)
    assert miss_at_b2.source == "unknown_unrecorded"
    assert miss_at_b2.reason == "divergent_pre_theory_state"

    # With `fallback_execute_fn` -> executes true counterfactual branching & charges real verifier calls!
    th_live_b2 = th_branch.clone()
    exec_at_b2 = kernel.replay_step(
        th_branch,
        stream[2],
        "Generalize",
        fallback_execute_fn=execute_single_action_counterfactual,
    )
    rep_live_b2 = execute_single_action_counterfactual(th_live_b2, stream[2], "Generalize")
    assert exec_at_b2.source == "true_counterfactual_exec"
    assert exec_at_b2.executed is True
    assert exec_at_b2.verifier_calls_charged >= 1
    assert th_branch.theory_sha256() == th_live_b2.theory_sha256()
    assert exec_at_b2.step_report is not None
    assert abs(exec_at_b2.step_report.final_rmse - rep_live_b2.final_rmse) < 1e-12
