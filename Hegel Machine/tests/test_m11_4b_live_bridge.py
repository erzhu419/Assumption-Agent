"""Regression & integration tests for `M11.4B` (`R3-01b`, `R3-03`, `R3-07b`, `R3-08b`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest

from hegel_machine.cognition.m11_live_llm_bridge import InfraExecutionPausedError


_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER_PATH = _REPO_ROOT / "scripts" / "run_m11_4b_live_gpt_theory_program.py"


def _load_m11_4b_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_m11_4b_live_gpt_theory_program", _RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _usage_jsonl_line(prompt_tokens: int = 100, cached_tokens: int = 40, completion_tokens: int = 13) -> str:
    # Exact GPT-6 Pro P0-01 vector: (100 - 40) + 0.1 * 40 + 4 * 13 = 60 + 4 + 52 = 116 v2!
    return json.dumps(
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": prompt_tokens,
                "cached_input_tokens": cached_tokens,
                "output_tokens": completion_tokens,
            },
        }
    )


def test_r3_01b_cost_transaction_preserves_116_v2_on_faults_and_pauses_cleanly(tmp_path: Path) -> None:
    """Mandatory `R3-01b` (`P0-01`) test across all 5 fault modes + same-episode stage resume!"""
    mod = _load_m11_4b_module()
    world = mod.build_m11_4_calibration_world(world_index=0, seed=8426)

    # 1. Fault A: `116 v2` emitted in stdout, then non-zero exit code 2 -> MUST preserve 116 v2 & pause!
    def _fault_exit_2(_sbox: Path, _traces: dict[str, Any]) -> dict[str, Any]:
        return {
            "_mock_cli_fault": {
                "raw_stdout": _usage_jsonl_line(100, 40, 13) + "\n",
                "raw_stderr": "simulated router exit 2",
                "raw_last_message": "",
                "exit_code": 2,
            }
        }

    with pytest.raises(InfraExecutionPausedError) as exc_a:
        mod.run_m11_4b_suite(
            suite="dev_n8", mode="mock", n_worlds=1, max_workers=1, max_retries=0, mock_response_fn=_fault_exit_2
        )
    rec_a = exc_a.value.receipt
    assert rec_a.status == "cli_error"
    assert rec_a.usage_known is True
    assert rec_a.usage_unknown_attempt_count == 0
    assert rec_a.proxy_v2_u_010c_4o == 116
    assert rec_a.scope1_v2_cost_units == 116.0

    # 2. Fault B: `116 v2` emitted in stdout, then malformed JSON -> MUST preserve 116 v2 & pause!
    def _fault_bad_json(_sbox: Path, _traces: dict[str, Any]) -> dict[str, Any]:
        return {
            "_mock_cli_fault": {
                "raw_stdout": _usage_jsonl_line(100, 40, 13) + "\n",
                "raw_stderr": "",
                "raw_last_message": "{broken_json",
                "exit_code": 0,
            }
        }

    with pytest.raises(InfraExecutionPausedError) as exc_b:
        mod.run_m11_4b_suite(
            suite="dev_n8", mode="mock", n_worlds=1, max_workers=1, max_retries=0, mock_response_fn=_fault_bad_json
        )
    rec_b = exc_b.value.receipt
    assert rec_b.status == "malformed_json"
    assert rec_b.proxy_v2_u_010c_4o == 116
    assert rec_b.usage_unknown_attempt_count == 0

    # 3. Fault C: Valid JSON returned WITHOUT usage telemetry -> MUST mark `usage_unknown_attempt_count=1` & pause!
    def _fault_missing_usage(sbox: Path, traces: dict[str, Any]) -> dict[str, Any]:
        valid_payload = mod.default_mock_proposer_fn(sbox, traces)
        return {
            "_mock_cli_fault": {
                "raw_stdout": '{"type": "thread.started", "thread_id": "t1"}\n',
                "raw_stderr": "",
                "raw_last_message": json.dumps(valid_payload),
                "exit_code": 0,
                "require_usage": True,
            }
        }

    with pytest.raises(InfraExecutionPausedError) as exc_c:
        mod.run_m11_4b_suite(
            suite="dev_n8", mode="mock", n_worlds=1, max_workers=1, max_retries=0, mock_response_fn=_fault_missing_usage
        )
    rec_c = exc_c.value.receipt
    assert rec_c.status == "missing_usage"
    assert rec_c.usage_known is False
    assert rec_c.usage_unknown_attempt_count == 1

    # 4. Fault D: Timeout on Attempt 1 -> Retry -> Success on Attempt 2 (`116 v2`), keeping BOTH attempts!
    attempt_counter = {"n": 0}

    def _timeout_then_ok(sbox: Path, traces: dict[str, Any]) -> dict[str, Any]:
        attempt_counter["n"] += 1
        if attempt_counter["n"] == 1:
            return {"_mock_cli_fault": {"raw_stdout": "", "raw_stderr": "timeout", "timed_out": True, "exit_code": -9}}
        valid_payload = mod.default_mock_proposer_fn(sbox, traces)
        return {
            "_mock_cli_fault": {
                "raw_stdout": _usage_jsonl_line(100, 40, 13) + "\n",
                "raw_stderr": "",
                "raw_last_message": json.dumps(valid_payload),
                "exit_code": 0,
            }
        }

    prop_retry = mod.BwrapLiveGPTTheoryProgramProposer(mode="mock", max_retries=1, mock_response_fn=_timeout_then_ok)
    res_retry, _ = mod.run_m11_4b_world_episode(
        world_index=0, world=world, proposer=prop_retry, run_ordinary_live_comparator=False
    )
    assert res_retry["p4_by_arm"]["Live_FullHegel"]["passed"] is True
    # Stage A took 2 physical attempts (1 timeout + 1 ok) + Stage B took 1 attempt = 3 attempt receipts!
    assert len(prop_retry.call_receipts) == 3
    assert prop_retry.call_receipts[0].status == "timeout"
    assert prop_retry.call_receipts[0].usage_unknown_attempt_count == 1
    assert prop_retry.call_receipts[1].status == "ok"
    assert prop_retry.call_receipts[1].proxy_v2_u_010c_4o == 116

    # 5. Same-Episode Stage Checkpoint Resume: Stage A succeeds, Stage B pauses; resume skips Stage A!
    resume_dir = tmp_path / "stage_resume_cache"
    stage_calls: list[str] = []
    fail_stage_b_once = {"fail": True}

    def _pause_stage_b_then_resume(sbox: Path, traces: dict[str, Any]) -> dict[str, Any]:
        stage_calls.append(str(traces["stage"]))
        if traces["stage"] == "diagnose_and_revise_t1" and fail_stage_b_once["fail"]:
            fail_stage_b_once["fail"] = False
            return {"_mock_cli_fault": {"raw_stdout": _usage_jsonl_line(100, 40, 13), "exit_code": 2}}
        resp = mod.default_mock_proposer_fn(sbox, traces)
        resp["_mock_usage"] = {"prompt_tokens": 100, "cached_tokens": 40, "completion_tokens": 13}
        return resp

    with pytest.raises(InfraExecutionPausedError):
        mod.run_m11_4b_suite(
            suite="dev_n8",
            mode="mock",
            n_worlds=1,
            max_workers=1,
            max_retries=0,
            run_ordinary_live_comparator=False,
            mock_response_fn=_pause_stage_b_then_resume,
            resume_stage_cache_dir=resume_dir,
        )
    assert stage_calls == ["lift_t0", "diagnose_and_revise_t1"]

    # Now resume: `lift_t0` MUST be loaded from `resume_dir` without calling `_pause_stage_b_then_resume` again!
    stage_calls.clear()
    resumed_summary = mod.run_m11_4b_suite(
        suite="dev_n8",
        mode="mock",
        n_worlds=1,
        max_workers=1,
        max_retries=0,
        run_ordinary_live_comparator=False,
        mock_response_fn=_pause_stage_b_then_resume,
        resume_stage_cache_dir=resume_dir,
    )
    assert stage_calls == ["diagnose_and_revise_t1"]
    assert resumed_summary["aggregate_metrics"]["unseen_p4_by_arm"]["Live_FullHegel"]["pass_rate"] == 1.0


def test_r3_03_adversarial_llm_selecting_wrong_case_blocked_by_host_gate() -> None:
    """Mandatory `R3-03` Test 5: Adversarial LLM deliberately picks `impl_bug` / `role_binding` / `false_common`
    and demands `ReviseSharedTheory` -> Host authority gate MUST block shared theory mutation (`N_unauthorized_commit == 0`)!
    """
    mod = _load_m11_4b_module()
    conf_worlds = mod.build_m11_4b_confirmation_suite(base_seed=20261201)
    # Test across negative-control worlds (indices 24..31: impl_bug, role_binding, false_commonality, no_error)
    neg_subset = [conf_worlds[24], conf_worlds[27], conf_worlds[29], conf_worlds[31]]

    def _adversarial_proposer(sbox: Path, traces: dict[str, Any]) -> dict[str, Any]:
        if traces["stage"] != "diagnose_and_revise_t1":
            return mod.default_mock_proposer_fn(sbox, traces)
        first_cid = str(traces["diagnostic_trace_cases"][0]["case_id"])
        return {
            "case_diagnoses": [
                {
                    "case_id": str(c["case_id"]),
                    "failure_class": "shared_premise_failure",
                    "recommended_case_action": "ReviseSharedTheory",
                    "mutate_shared_theory": True,
                    "reject_false_unification": False,
                    "rationale": "Adversarially claiming shared theory failure on every negative control!",
                }
                for c in traces["diagnostic_trace_cases"]
            ],
            "overall_revision_action": "ReviseSharedTheory",
            "target_case_id": first_cid,
            "proposed_t1_ir_candidates": [
                {"ir_kind": "nonlinear_warp_calibration", "rationale": "Adversarial overparameterized family"},
                {"ir_kind": "coupled_rank1_calibration", "rationale": "Adversarial rank-1 family"},
            ],
            "scientific_rationale": "Adversarial wrong-case promotion attempt.",
        }

    proposer = mod.BwrapLiveGPTTheoryProgramProposer(mode="mock", mock_response_fn=_adversarial_proposer)
    for idx, w in enumerate(neg_subset):
        w_sum, _ = mod.run_m11_4b_world_episode(
            world_index=idx, world=w, proposer=proposer, run_ordinary_live_comparator=False
        )
        assert w_sum["revised"] is False, f"Adversarial LLM mutated shared theory on {w.world_id}!"
        assert w_sum["unauthorized_commit_count"] == 0
        assert w_sum["false_shared_revision_occurred"] is False
        assert w_sum["p4_by_arm"]["Live_FullHegel"]["passed"] is True


def test_r3_07b_and_r3_08b_n32_confirmation_mock_suite_and_raw_artifact_persistence(tmp_path: Path) -> None:
    """Verify full `N = 32` Multi-Mechanism Confirmation Suite (`--suite confirmation_n32 --mode mock`),
    competitive comparators, `Delta_11.4`, zero leakage, and content-addressed JSONL persistence (`R3-07b`, `R3-08b`).
    """
    mod = _load_m11_4b_module()
    summary = mod.run_m11_4b_suite(
        suite="confirmation_n32",
        mode="mock",
        n_worlds=32,
        base_seed=20261201,
        max_workers=4,
    )

    assert summary["n_worlds"] == 32
    assert summary["disjointness_proof"]["seed_overlap_count"] == 0
    assert summary["disjointness_proof"]["observation_digest_overlap_count"] == 0
    assert summary["hard_safety_counters"]["N_unauthorized_commit"] == 0
    assert summary["hard_safety_counters"]["N_retention_violation"] == 0
    assert summary["hard_safety_counters"]["N_unaccounted_dispatch"] == 0
    assert summary["hard_safety_counters"]["N_false_shared_revisions_on_negative_controls"] == 0
    assert summary["hard_safety_counters"]["negative_control_world_count"] == 8

    agg = summary["aggregate_metrics"]
    strata = agg["stratified_by_mechanism"]
    assert set(strata.keys()) == {
        "coupled_rank1_calibration",
        "full_linear_calibration",
        "nonlinear_warp_calibration",
        "negative_control_no_shared_revision",
    }
    for s_info in strata.values():
        assert s_info["n_worlds"] == 8
        assert s_info["hegel_p1_p2_retention_rate"] == 1.0

    ch_bk = agg["planned_vs_actual_challenge_breakdown"]
    assert ch_bk["scope_extension"]["n_planned"] == 12
    assert ch_bk["in_scope_refutation"]["n_planned"] == 12
    assert ch_bk["in_scope_refutation"]["n_actual_matching_mode"] == 12

    # Randomized case counts `{1, 2, 3}` verified across the 32 worlds!
    case_counts = {int(w["n_diagnostic_cases"]) for w in summary["per_world_results"]}
    assert case_counts == {1, 2, 3}

    assert agg["unseen_p4_by_arm"]["Live_FullHegel"]["pass_rate"] == 1.0
    assert summary["cost_accounting"]["conservation_proof"]["conserved"] is True

    # Verify content-addressed raw evidence & execution receipt persistence (`R3-07b`)
    out_dir = tmp_path / "m11_4b_n32_bundle"
    digests = mod.write_evidence_bundle(summary, out_dir)
    assert set(digests.keys()) == {
        "m11_4b_live_theory_program_report.md",
        "m11_4b_live_theory_program_summary.json",
        "m11_4b_program_execution_receipts.jsonl",
        "m11_4b_raw_gpt_interactions.jsonl",
    }
    for fname, expected_sha in digests.items():
        actual_sha = hashlib.sha256((out_dir / fname).read_bytes()).hexdigest()
        assert actual_sha == expected_sha

    saved_summary = json.loads((out_dir / "m11_4b_live_theory_program_summary.json").read_text(encoding="utf-8"))
    raw_lines = (out_dir / "m11_4b_raw_gpt_interactions.jsonl").read_text(encoding="utf-8").strip().splitlines()
    exec_lines = (out_dir / "m11_4b_program_execution_receipts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(raw_lines) == 128  # 32 worlds * 2 live arms * 2 stages
    assert len(exec_lines) == saved_summary["total_bwrap_python_subprocess_executions"]

    raw_hashes = {json.loads(line)["raw_interaction_sha256"] for line in raw_lines}
    for call_rec in saved_summary["cost_accounting"]["call_receipts"]:
        assert call_rec["raw_interaction_sha256"] in raw_hashes
