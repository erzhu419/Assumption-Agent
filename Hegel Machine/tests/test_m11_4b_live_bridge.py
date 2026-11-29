"""Unit & integration tests for `M11.4B` OS-isolated Live GPT Theory–Program Bridge."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER_PATH = _REPO_ROOT / "scripts" / "run_m11_4b_live_gpt_theory_program.py"


def _load_m11_4b_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_m11_4b_live_gpt_theory_program", _RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_m11_4b_mock_suite_gates_disjointness_and_cost_conservation() -> None:
    mod = _load_m11_4b_module()

    def _mock_with_tokens(sandbox_dir: Path, public_traces: dict[str, Any]) -> dict[str, Any]:
        resp = mod.default_mock_proposer_fn(sandbox_dir, public_traces)
        resp["_mock_usage"] = {
            "prompt_tokens": 1250,
            "cached_tokens": 250,
            "completion_tokens": 180,
        }
        return resp

    summary = mod.run_m11_4b_suite(
        mode="mock",
        n_worlds=4,
        base_seed=8426,
        max_workers=2,
        mock_response_fn=_mock_with_tokens,
    )

    assert summary["disjointness_from_m11_4a_proof"]["seed_overlap_count"] == 0
    assert summary["disjointness_from_m11_4a_proof"]["observation_digest_overlap_count"] == 0
    assert summary["bwrap_os_isolation"]["preflight_verifications_passed"] == 8  # 2 stages * 4 worlds

    agg = summary["aggregate_metrics"]
    assert agg["unseen_p4_pass_rate_by_arm"]["LiveGPT_Revised_T1_FullHegel"] == 1.0
    assert agg["unseen_p4_pass_rate_by_arm"]["Frozen_T0_Control"] == 0.0
    assert agg["unseen_p4_pass_rate_by_arm"]["M10_Local_Program_Patch"] == 0.0
    assert agg["delta_propagation_t0_minus_t1_rmse"]["bootstrap_95ci"]["mean"] > 0.10

    for gate_name, pass_rate in agg["c01_to_c06_and_g01_gate_pass_rates"].items():
        assert pass_rate == 1.0, f"Gate {gate_name} failed in mock suite: {pass_rate}"

    cost = summary["cost_accounting"]
    assert cost["call_count"] == 8
    assert cost["prompt_tokens"] == 8 * 1250
    assert cost["cached_tokens"] == 8 * 250
    assert cost["completion_tokens"] == 8 * 180
    # Each call: uncached = 1000, cached//10 = 25, 4*180 = 720 -> 1745 per call -> 8 * 1745 = 13960
    assert cost["proxy_v2_u_010c_4o"] == 13960
    assert cost["conservation_proof"]["conserved"] is True


def test_m11_4b_zero_silent_fallback_when_llm_proposes_underfitting_t1() -> None:
    """Verify host NEVER silently substitutes unproposed `coupled_rank1` if LLM proposes ONLY `diagonal_calibration`."""
    mod = _load_m11_4b_module()

    def _bad_stage_b_proposer(sandbox_dir: Path, public_traces: dict[str, Any]) -> dict[str, Any]:
        resp = mod.default_mock_proposer_fn(sandbox_dir, public_traces)
        if public_traces["stage"] == "diagnose_and_revise_t1":
            resp["proposed_t1_ir_candidates"] = [
                {"ir_kind": "diagonal_calibration", "rationale": "Deliberately wrong uncoupled family."}
            ]
        return resp

    summary = mod.run_m11_4b_suite(
        mode="mock",
        n_worlds=1,
        base_seed=8426,
        max_workers=1,
        mock_response_fn=_bad_stage_b_proposer,
    )
    w0 = summary["per_world_results"][0]
    assert w0["revised"] is False
    assert w0["t1_ir_kind"] == "diagonal_calibration"
    assert w0["p4_unseen_revised_t1_passed"] is False


def test_m11_4b_zero_leakage_canary_guard_blocks_contaminated_sandbox(tmp_path: Path) -> None:
    """Verify `verify_m11_4b_sandbox_zero_leakage` fails closed on extra files or canary/P4 strings."""
    mod = _load_m11_4b_module()
    world = mod.build_m11_4_calibration_world(world_index=0, seed=8426)

    sbox = tmp_path / "sbox_check"
    sbox.mkdir()
    (sbox / "public_program_traces.json").write_text('{"clean": true}\n', encoding="utf-8")
    (sbox / "output_schema.json").write_text("{}\n", encoding="utf-8")
    (sbox / "instructions.txt").write_text("Clean instructions\n", encoding="utf-8")

    # Clean sandbox passes
    mod.verify_m11_4b_sandbox_zero_leakage(sbox, world, extra_canary_strings=("CANARY_SECRET_99",))

    # Canary string injected -> must raise AssertionError
    (sbox / "public_program_traces.json").write_text('{"leak": "CANARY_SECRET_99"}\n', encoding="utf-8")
    with pytest.raises(AssertionError, match="Zero-leakage breach"):
        mod.verify_m11_4b_sandbox_zero_leakage(sbox, world, extra_canary_strings=("CANARY_SECRET_99",))

    # Extra unexpected file -> must raise AssertionError
    (sbox / "public_program_traces.json").write_text('{"clean": true}\n', encoding="utf-8")
    (sbox / "extra_note.txt").write_text("unexpected", encoding="utf-8")
    with pytest.raises(AssertionError, match="Sandbox allowlist violation"):
        mod.verify_m11_4b_sandbox_zero_leakage(sbox, world)
