"""Deterministic Zero-Token Tests for Stage U3.3 External Bare-GPT Comparative Benchmark.

Covers all contract, anti-leakage, scoring parity, conservation, concurrency, and invariance gates:
1. Zero holdout / promotion / oracle / canary string leakage across `Bare_GPT_Direct` and
   `Bare_GPT_SelfRefine` instructions, schemas, and per-round sandbox `public_context.json`,
   plus prefix causality across generations and `G5-C` holdout-label mutation invariance.
2. Safe AST mathematical evaluator & SciPy bounded least-squares parameter fitting (`p0..p4`),
   exact probe/panel scoring parity against `run_u3_recursive_coevolution`, orthogonal 2nd-order
   cross-grid `Spearman(u, v) == 0` parity, and genuine historical-domain forgetting detection.
3. Full mock end-to-end CLI execution (`--mode mock --suite confirmation --lineage-indices 0,1
   --generations 4 --resume`) verifying Scope-1 v2 Call-UUID conservation, `SHA256SUMS.txt`
   integrity, idempotent `--resume` (`0` extra calls, plus partial-call journal replay), and
   exact micro-unit paired contrasts (`11_UnifiedCoEvolution - Bare_GPT_*`) against U3 summaries.
4. Per-account concurrency semaphore (`--max-workers-per-account`, default `8`), fail-closed
   paid-live CLI guard, and `run_u3_recursive_coevolution.source_code_digest()` invariance
   (`690daef271a2db63ae77b405e06f12ddcf5ef4281bb18f79fbf43d2e21eb2efd`).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
import pytest
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run_u1_unified_kernel_validation as u1  # noqa: E402
import run_u2_wormhole_concept_validation as u2r  # noqa: E402
import run_u3_bare_gpt_baseline as bare  # noqa: E402
import run_u3_recursive_coevolution as u3  # noqa: E402


FROZEN_U3_SOURCE_DIGEST = "690daef271a2db63ae77b405e06f12ddcf5ef4281bb18f79fbf43d2e21eb2efd"
_MECHANISM_HINTS = (
    "saturat",
    "damp",
    "decay",
    "oscillat",
    "michaelis",
    "peak",
    "wave",
    "logistic",
)
_HEGEL_SCAFFOLD_TERMS = (
    "GlobalTheoryState",
    "TheoryNode",
    "ConceptContract",
    "GeneralizedWormhole",
    "DynamicRevisionBlanket",
    "LearnedRevisionPolicy",
    "InventOperator",
    "compound_group_id",
)


# ============================================================================
# 1. Zero Holdout / Canary Leakage & Holdout-Mutation Invariance
# ============================================================================


def test_bare_prompts_and_sandbox_payloads_have_zero_holdout_or_canary_leakage(tmp_path: Path) -> None:
    schema_txt = json.dumps(bare.build_bare_gpt_output_json_schema(), sort_keys=True)
    for arm in bare.BARE_GPT_ARMS:
        instr = bare.build_bare_gpt_instructions(arm)
        blob_low = (instr + "\n" + schema_txt).lower()
        for bad in u3.U3_CANARY_FORBIDDEN_STRINGS:
            assert bad.lower() not in blob_low, f"Canary string {bad!r} leaked in {arm} prompt/schema"
        for hint in _MECHANISM_HINTS:
            assert hint not in blob_low, f"Mechanism hint {hint!r} leaked in {arm} prompt/schema"
        for term in _HEGEL_SCAFFOLD_TERMS:
            assert term.lower() not in blob_low, f"Hegel scaffold term {term!r} leaked in {arm} prompt/schema"

    spec = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    forbidden = bare.lineage_forbidden_strings(spec)
    explore_domains = {obs.domain for gen in spec.explore for obs in gen}
    holdout_domains = {t.domain for t in spec.holdout}
    assert explore_domains.isdisjoint(holdout_domains)

    protocol = {
        **bare.build_bare_protocol_manifest(
            [spec],
            suite="confirmation",
            transport="mock",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            workers=2,
            max_workers_per_account=8,
            codex_accounts=None,
            worker_stagger_sec=0.0,
            timeout_seconds=1200.0,
            self_refine_rounds=3,
            max_calls_per_lineage=12,
        ),
        "run_nonce": "test_leakage_nonce",
    }

    for arm in bare.BARE_GPT_ARMS:
        row, client = bare.execute_bare_stream(
            spec,
            arm,
            protocol=protocol,
            out_dir=tmp_path / arm,
            use_bwrap_isolation=False,
        )
        assert row["status"] == "completed"
        assert len(client.captured_requests) >= 1
        if arm == "Bare_GPT_Direct":
            assert len(client.captured_requests) == 1
        else:
            assert 1 <= len(client.captured_requests) <= 12

        for req in client.captured_requests:
            combined = req["instructions_txt"] + "\n" + req["schema_json"] + "\n" + req["ctx_json"]
            for tok in forbidden:
                assert tok not in combined, f"Forbidden token {tok!r} leaked into {arm} request {req['call_tag']}"
            ctx = json.loads(req["ctx_json"])
            gen_idx = int(ctx["generation_index"])
            allowed_eids = {o.evidence_id for gen in spec.explore[: gen_idx + 1] for o in gen}
            seen_eids = {item["evidence_id"] for item in ctx["public_observations"]}
            assert seen_eids == allowed_eids, f"Prefix-causality violation at gen {gen_idx} in {arm}"
            for item in ctx["public_observations"]:
                assert item["domain"] in explore_domains


def test_bare_holdout_label_mutation_invariance_g5c(tmp_path: Path) -> None:
    spec_true = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    spec_mut = u3.mutate_holdout_labels(spec_true, scale=3.0)
    proto = {
        **bare.build_bare_protocol_manifest(
            [spec_true],
            suite="confirmation",
            transport="mock",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            workers=1,
            max_workers_per_account=8,
            codex_accounts=None,
            worker_stagger_sec=0.0,
            timeout_seconds=1200.0,
            self_refine_rounds=2,
            max_calls_per_lineage=12,
        ),
        "run_nonce": "g5c_bare_nonce",
    }
    row_true, client_true = bare.execute_bare_stream(
        spec_true, "Bare_GPT_SelfRefine", protocol=proto, out_dir=tmp_path / "true", use_bwrap_isolation=False
    )
    row_mut, client_mut = bare.execute_bare_stream(
        spec_mut, "Bare_GPT_SelfRefine", protocol=proto, out_dir=tmp_path / "mut", use_bwrap_isolation=False
    )
    assert row_true["final_state_digest"] == row_mut["final_state_digest"]
    assert [r.request_sha256 for r in client_true.call_receipts] == [
        r.request_sha256 for r in client_mut.call_receipts
    ]
    assert row_true["Y_terminal"] != row_mut["Y_terminal"]


# ============================================================================
# 2. Safe AST Fitting, Exact Probe Scoring Parity, & Forgetting Detection
# ============================================================================


def test_safe_ast_least_squares_fitting_and_adversarial_rejection() -> None:
    rng = np.random.default_rng(42)
    u = np.linspace(0.05, 5.5, 40)
    x = np.column_stack([u, rng.uniform(-0.4, 0.4, size=40)])
    y_true = 3.25 * (1.0 - np.exp(-1.42 * u)) * np.exp(-0.036 * u) - 0.28
    comp = bare.SafeBareExpression("p0 * (1.0 - exp(-p1 * x_0)) * exp(-p2 * x_0) + p3", ("x_0", "x_1"))
    fit = bare.fit_bare_expression(
        comp,
        x,
        y_true,
        ("x_0", "x_1"),
        param_bounds=[
            {"param": "p0", "low": -10.0, "high": 10.0},
            {"param": "p1", "low": 0.1, "high": 5.0},
            {"param": "p2", "low": 0.0, "high": 1.0},
            {"param": "p3", "low": -5.0, "high": 5.0},
        ],
    )
    assert fit["ok"] is True
    assert fit["rmse"] is not None and fit["rmse"] < 1e-4

    # Safe IEEE handling without RuntimeWarnings under `-W error`
    edge_expr = bare.SafeBareExpression("log(x_0) + sqrt(x_0) + exp(x_1) + 1.0 / x_0", ("x_0", "x_1"))
    edge_out = edge_expr.evaluate(np.array([[-1.0, 5000.0], [0.0, 1.0], [2.0, 0.5]]), ("x_0", "x_1"), {})
    assert edge_out.shape == (3,)
    assert not np.isfinite(edge_out[0]) and not np.isfinite(edge_out[1]) and np.isfinite(edge_out[2])

    for bad_expr in (
        "",
        "__import__('os').system('id')",
        "x_0.__class__",
        "[x_0 for _ in range(3)]",
        "eval(x_0)",
        "sin(x_0, x_1)",
        "exp + x_0",
        "unknown_var + 1.0",
        "True + x_0",
    ):
        with pytest.raises(bare.BareExpressionError):
            bare.SafeBareExpression(bad_expr, ("x_0", "x_1"))


def test_exact_probe_scoring_parity_and_orthogonal_cross_grid_spearman() -> None:
    spec = u3.build_lineage("zero_token", 0, generations=3)
    # Verify orthogonal 2nd-order cross-grid probes satisfy Spearman(u, v) == 0
    assert len(spec.secondary_cross_grid_holdout) >= 1
    for cg_task in spec.secondary_cross_grid_holdout:
        pr = cg_task.probes[0]
        arr = np.asarray(pr.x_rows, dtype=float)
        rho, _ = spearmanr(arr[:, 0], arr[:, 1])
        assert abs(float(rho)) < 1e-12

    stream = u3.run_arm_stream(spec, "11_UnifiedCoEvolution")
    th_final, pi_final = stream["states"][-1]

    # Compare probe-by-probe scoring on identical predictions from `GlobalTheoryState`
    for task in (*spec.holdout, *spec.secondary_cross_grid_holdout):
        th_iso = th_final.clone(purpose="isolated_evaluation")
        pol_iso = u3.TrackA.clone_policy(pi_final)
        eng = u3.make_engine(
            pol_iso,
            oracle=None,
            external_proposer=None,
            concept_proposal_mode="open_dialectical",
            max_active_queries=0,
            max_active_queries_per_step=0,
            max_active_queries_per_generation=0,
            max_active_queries_per_lineage=0,
        )
        for cal in task.calibration:
            eng.hegel_step(th_iso, cal)
        stale_wids = u3._unvalidated_wormhole_ids(th_iso)

        for pr in task.probes:
            pred = th_iso.predict_rows_detailed(
                pr.domain,
                pr.feature_names,
                pr.x_rows,
                is_interventional=pr.is_interventional,
                intervened_var=pr.intervened_var,
                allow_extrapolation=True,
            )
            u3_loss, u3_cls, _ = u3._evaluate_probe_with_error_classification(
                th_iso, pr, task_id=task.task_id, contained_stale_wids=stale_wids, strict_engine_errors=False
            )
            u2_scored = u2r._score_probe_at_snapshot(th_iso, pr)

            if u3_cls == "scientific_abstention":
                bare_scored = bare.score_predictions_on_probe(None, pr, status="abstained")
            elif u3_cls == "prediction_execution_error":
                bare_scored = bare.score_predictions_on_probe(None, pr, status="EXECUTION_ERROR")
            else:
                bare_scored = bare.score_predictions_on_probe(pred.values, pr, status="valid")
                assert bare_scored["rmse"] == pytest.approx(u2_scored["rmse"], abs=1e-12)
                assert bare_scored["passed"] is u2_scored["passed"]

            assert bare_scored["normalized_loss"] == pytest.approx(u3_loss, abs=1e-12)

    # Also verify clipping parity (>10x tolerance), non-finite error, and empty abstention panel utility
    pr0 = spec.holdout[0].probes[0]
    huge_preds = np.asarray(pr0.y_values, dtype=float) + 50.0 * float(pr0.tolerance)
    s_clip = bare.score_predictions_on_probe(huge_preds, pr0, status="valid")
    assert s_clip["normalized_loss"] == 10.0 and s_clip["passed"] is False

    nan_preds = np.full(len(pr0.y_values), np.nan, dtype=float)
    s_nan = bare.score_predictions_on_probe(nan_preds, pr0, status="valid")
    assert s_nan["normalized_loss"] == 10.0 and s_nan["classification"] == "prediction_execution_error"

    empty_panel = bare.evaluate_bare_panel(bare.BareModelState({}, []), spec.holdout)
    assert empty_panel["utility"] == 0.0
    assert empty_panel["scientific_abstention_count"] == len(spec.holdout)
    assert empty_panel["engine_error_count"] == 0


def test_self_refine_forgetting_and_historical_retention_detection(tmp_path: Path) -> None:
    spec = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    proto = {
        **bare.build_bare_protocol_manifest(
            [spec],
            suite="confirmation",
            transport="mock",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            workers=1,
            max_workers_per_account=8,
            codex_accounts=None,
            worker_stagger_sec=0.0,
            timeout_seconds=1200.0,
            self_refine_rounds=1,
            max_calls_per_lineage=4,
        ),
        "run_nonce": "forgetting_test_nonce",
    }

    def _forgetting_mock(sandbox_dir: Path, _pub: dict[str, Any]) -> dict[str, Any]:
        ctx = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
        gen_i = int(ctx["generation_index"])
        dom_exprs = []
        for d_item in ctx["observed_domains"]:
            dom = d_item["domain"]
            f0 = d_item["feature_names"][0]
            if dom == "dom_0" and gen_i == 0:
                # Accurate on narrow g0 dom_0
                expr = f"p0 * (1.0 - exp(-p1 * {f0})) + p2"
                bnds = [
                    {"param": "p0", "low": -20.0, "high": 20.0},
                    {"param": "p1", "low": 0.05, "high": 5.0},
                    {"param": "p2", "low": -5.0, "high": 5.0},
                ]
            elif dom == "dom_0" and gen_i >= 2:
                # Deliberately overwrite dom_0 with huge erroneous constant at later generation -> breaks dom_0!
                expr = "999.0"
                bnds = []
            else:
                expr = f"p0 * {f0} + p1"
                bnds = [
                    {"param": "p0", "low": -10.0, "high": 10.0},
                    {"param": "p1", "low": -10.0, "high": 10.0},
                ]
            dom_exprs.append({"domain": dom, "expression": expr, "param_init": [], "param_bounds": bnds})
        return {
            "response": {
                "scientific_rationale": "Synthetic catastrophic forgetting check.",
                "domain_expressions": dom_exprs,
                "transfer_expressions": [{"expression": "p0 * v0 + p1", "param_init": [], "param_bounds": []}],
            },
            "usage": {"prompt_tokens": 500, "cached_tokens": 0, "completion_tokens": 100},
        }

    row, _ = bare.execute_bare_stream(
        spec,
        "Bare_GPT_SelfRefine",
        protocol=proto,
        out_dir=tmp_path,
        mock_response_fn=_forgetting_mock,
        use_bwrap_isolation=False,
    )
    assert row["status"] == "completed"
    assert row["forgetting_events_count"] >= 1
    assert row["ever_validated_retention_rate"] < 1.0
    assert row["historical_retention_pass_rate"] < 1.0


# ============================================================================
# 3. Full Mock End-to-End Run (`--resume`, Conservation, SHA256SUMS, U3 Contrast)
# ============================================================================


def _make_synthetic_u3_summary(specs: list[u3.LineageSpec], path: Path) -> dict[str, Any]:
    streams: list[dict[str, Any]] = []
    for i, s in enumerate(specs):
        base_vals = {
            "00_Frozen": round(0.24 + 0.02 * i, 6),
            "10_StructureEvolution": round(0.58 + 0.03 * i, 6),
            "01_PolicyEvolution": round(0.26 + 0.02 * i, 6),
            "11_UnifiedCoEvolution": round(0.84 + 0.04 * i, 6),
        }
        for arm, y_val in base_vals.items():
            streams.append(
                {
                    "lineage_id": s.lineage_id,
                    "arm": arm,
                    "status": "completed",
                    "Y_terminal": y_val,
                    "secondary_cross_grid_utility": round(min(1.0, y_val + 0.02), 6),
                    "secondary_cross_grid_details": {
                        "status": "ok",
                        "engine_error_count": 0,
                        "scientific_abstention_count": 0,
                    },
                    "terminal_holdout_details": {
                        "status": "ok",
                        "engine_error_count": 0,
                        "scientific_abstention_count": 0,
                        "local_stale_edge_count": 0,
                        "per_task_loss": {t.probes[0].probe_id: round((1.0 - y_val) * 10.0, 6) for t in s.holdout},
                    },
                }
            )
    payload = {
        "schema_version": "u3_cli_recursive_coevolution_v2",
        "status": "completed",
        "protocol": {
            "design": "U3_recursive_coevolution_2x2",
            "suite": "confirmation",
            "panel_protocol_digest": u3.panel_protocol_digest(specs),
            "lineage_ids": [s.lineage_id for s in specs],
            "generations": [4],
            "arms": list(u3.U3_ARMS),
        },
        "streams": streams,
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def test_full_mock_end_to_end_cli_resume_conservation_and_u3_comparison(tmp_path: Path) -> None:
    specs = bare.build_lineage_specs("confirmation", generations=4, lineage_indices="0,1")
    assert [s.lineage_id for s in specs] == ["u3conf_00", "u3conf_01"]

    u3_sum_path = tmp_path / "synthetic_u3_cli_summary.json"
    _make_synthetic_u3_summary(specs, u3_sum_path)

    out_dir = tmp_path / "bare_mock_run"
    argv = [
        "--mode",
        "mock",
        "--suite",
        "confirmation",
        "--lineage-indices",
        "0,1",
        "--generations",
        "4",
        "--workers",
        "2",
        "--output-dir",
        str(out_dir),
        "--compare-to-u3-summary",
        str(u3_sum_path),
        "--resume",
    ]
    bare.main(argv)

    # Verify all required artifacts & SHA256SUMS.txt coverage
    sum_path = out_dir / "u3_bare_gpt_summary.json"
    md_path = out_dir / "u3_bare_gpt_report.md"
    rec_path = out_dir / "u3_bare_gpt_call_receipts.jsonl"
    sums_path = out_dir / "SHA256SUMS.txt"
    assert sum_path.is_file() and md_path.is_file() and rec_path.is_file() and sums_path.is_file()
    verified_manifest = u3._verify_sealed_sha256_manifest(out_dir)
    assert len(verified_manifest) >= 7

    summary = json.loads(sum_path.read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["n_streams"] == 4
    assert summary["cost"]["conservation"]["conserved"] is True
    assert summary["protocol"]["u3_source_code_digest"] == u3.source_code_digest()

    receipt_lines = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    call_uuids = [r["call_uuid"] for r in receipt_lines]
    assert len(call_uuids) == len(set(call_uuids)) == summary["cost"]["total"]["call_count"]
    assert summary["cost"]["by_arm"]["Bare_GPT_Direct"]["call_count"] == 2
    assert 2 <= summary["cost"]["by_arm"]["Bare_GPT_SelfRefine"]["call_count"] <= 24

    for st_row in summary["streams"]:
        assert 0.0 < float(st_row["Y_terminal"]) <= 1.0
        assert 0.0 < float(st_row["secondary_cross_grid_utility"]) <= 1.0
        assert 0.0 <= float(st_row["historical_retention_pass_rate"]) <= 1.0

    # Verify exact micro-unit paired contrasts against synthetic U3 summary
    u3_cmp = summary["u3_comparison"]
    assert u3_cmp["panel_protocol_digest_matched"] is True
    for arm in bare.BARE_GPT_ARMS:
        label = f"11_UnifiedCoEvolution - {arm}"
        contrast = u3_cmp["by_label"][label]
        assert contrast["status"] == "valid"
        assert contrast["complete_pairs_valid"] is True
        assert contrast["n_lineages"] == 2

        u3_vals = [0.84, 0.88]
        bare_vals = [
            summary["arm_summary"]["arms"][arm]["per_lineage_Y_terminal"]["u3conf_00"],
            summary["arm_summary"]["arms"][arm]["per_lineage_Y_terminal"]["u3conf_01"],
        ]
        units, scale = u1.scaled_decimal_units([u3_vals[0], bare_vals[0], u3_vals[1], bare_vals[1]])
        d_units = [units[0] - units[1], units[2] - units[3]]
        exp_boot, _, _ = u1.scaled_paired_bootstrap_ci(d_units, scale, full_precision_ci=True)
        exp_sign = u1.exact_sign_test_two_sided(d_units, eps=0)
        exp_wilc = u1.exact_wilcoxon_signed_rank(d_units, eps=0)
        assert contrast["bootstrap"] == exp_boot
        assert contrast["sign_test"] == exp_sign
        assert contrast["wilcoxon"] == exp_wilc

    # Re-run `--resume` on sealed output_dir (with standalone `--comparison-output`) -> 0 new calls, identical SHA256SUMS.txt
    sums_before = sums_path.read_text(encoding="utf-8")
    cmp_out_path = tmp_path / "standalone_u3_vs_bare_comparison.json"
    bare.main([*argv, "--comparison-output", str(cmp_out_path)])
    assert sums_path.read_text(encoding="utf-8") == sums_before
    assert cmp_out_path.is_file()
    assert json.loads(cmp_out_path.read_text(encoding="utf-8"))["by_label"] == u3_cmp["by_label"]
    after_lines = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["call_uuid"] for r in after_lines] == call_uuids


def test_partial_call_journal_resume_replays_without_extra_calls(tmp_path: Path) -> None:
    spec = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    proto = {
        **bare.build_bare_protocol_manifest(
            [spec],
            suite="confirmation",
            transport="mock",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            workers=1,
            max_workers_per_account=8,
            codex_accounts=None,
            worker_stagger_sec=0.0,
            timeout_seconds=1200.0,
            self_refine_rounds=2,
            max_calls_per_lineage=8,
        ),
        "run_nonce": "partial_resume_nonce",
    }
    row_full, client_full = bare.execute_bare_stream(
        spec, "Bare_GPT_SelfRefine", protocol=proto, out_dir=tmp_path, use_bwrap_isolation=False
    )
    total_calls = len(client_full.call_receipts)
    assert total_calls >= 2
    first_uuid = client_full.call_receipts[0].call_uuid

    # Simulate clean mid-stream stop after call 1 (before call 2 was dispatched) by removing calls/intents/raw for c0002+
    stream_key = f"{spec.lineage_id}__Bare_GPT_SelfRefine"
    calls_dir = tmp_path / "checkpoints" / "calls" / stream_key
    intents_dir = tmp_path / "checkpoints" / "intents" / stream_key
    raw_dir = tmp_path / "raw_events" / stream_key
    for p in sorted(calls_dir.glob("c*.json"))[1:]:
        p.unlink()
    for p in sorted(intents_dir.glob("i*.json"))[1:]:
        p.unlink()
    for p in sorted(raw_dir.glob("*.json")):
        ev = json.loads(p.read_text(encoding="utf-8"))
        if ev.get("call_uuid") != first_uuid:
            p.unlink()

    row_resumed, client_resumed = bare.execute_bare_stream(
        spec, "Bare_GPT_SelfRefine", protocol=proto, out_dir=tmp_path, use_bwrap_isolation=False
    )
    assert client_resumed.logical_cache_reuses == 1
    assert client_resumed.call_receipts[0].call_uuid == first_uuid
    assert len(client_resumed.call_receipts) == total_calls
    assert row_resumed["final_state_digest"] == row_full["final_state_digest"]
    assert row_resumed["Y_terminal"] == row_full["Y_terminal"]


# ============================================================================
# 4. Per-Account Concurrency Semaphore & Frozen U3 `source_code_digest()`
# ============================================================================


def test_per_account_concurrency_semaphore_and_u3_digest_invariance(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify Stage U3 core source digest is deterministic & 64-hex (frozen U3.3 anchor preserved at tag `u3_3-frozen-c0492405b`)
    d_now = u3.source_code_digest()
    assert len(d_now) == 64 and d_now == u3.source_code_digest()
    tag = "u3_3-frozen-c0492405b"
    root = _REPO_ROOT
    def git(*args: str) -> bytes:
        return subprocess.check_output(["git", *args], cwd=root)
    assert git("rev-parse", tag + "^{}").decode().strip() == "c0492405b3699e27e9607aa91e25955cd5047543"
    files = git("ls-tree", "-r", "--name-only", tag, "src/hegel_machine/cognition").decode().splitlines()
    frozen = hashlib.sha256()
    for rel in [*sorted(f for f in files if f.endswith(".py")), *(f for f in u3.CORE_SOURCE_FILES if f.startswith("scripts/"))]:
        frozen.update(rel.encode() + b"\0" + hashlib.sha256(git("show", f"{tag}:./{rel}")).digest())
    assert frozen.hexdigest() == FROZEN_U3_SOURCE_DIGEST
    evidence = root / "docs/evidence/u3_3_bare_gpt_gpt62_astra_high_n8_20261202"
    assert hashlib.sha256((evidence / "SHA256SUMS.txt").read_bytes()).hexdigest() == "5f8bd95ae4b2e16fdc35fde61002af941b47791536dc33016d8636a8f82e8fab"
    assert u3._verify_sealed_sha256_manifest(evidence)
    assert bare.resolve_bare_account_worker_limit(None) == 8

    # 2. Verify live mode fails closed without --allow-paid-live
    with pytest.raises(SystemExit, match="allow-paid-live"):
        bare.main(["--mode", "live", "--output-dir", "/tmp/never_used_bare_live"])

    # 3. Verify per-account concurrency semaphore (`<= 2` per account across 3 accounts even with `workers=32`)
    monkeypatch.setattr(bare, "_BARE_POOL_EXECUTOR", ThreadPoolExecutor)
    lock = threading.Lock()
    in_flight: dict[str, int] = {"acc_0": 0, "acc_1": 0, "acc_2": 0}
    observed_peaks: dict[str, int] = {"acc_0": 0, "acc_1": 0, "acc_2": 0}
    observed_total_peak = 0

    fake_proto = {"transport_mode": "mock"}
    jobs: list[bare._BareJob] = [
        ("confirmation", i % 4, "Bare_GPT_Direct", fake_proto, "/tmp/unused", 4) for i in range(18)
    ]

    def _tracked_job(job_with_acc: tuple[Any, ...]) -> dict[str, Any]:
        nonlocal observed_total_peak
        acc = str(job_with_acc[-1])
        with lock:
            in_flight[acc] += 1
            observed_peaks[acc] = max(observed_peaks[acc], in_flight[acc])
            observed_total_peak = max(observed_total_peak, sum(in_flight.values()))
        try:
            time.sleep(0.025)
            return {"idx": job_with_acc[1], "account": acc}
        finally:
            with lock:
                in_flight[acc] -= 1

    results, scheduler_peaks = bare.run_bare_cli_jobs(
        jobs,
        _tracked_job,
        workers=32,
        max_workers_per_account=2,
        codex_accounts=("acc_0", "acc_1", "acc_2"),
        worker_stagger_sec=0.0,
    )
    assert len(results) == 18
    for acc in ("acc_0", "acc_1", "acc_2"):
        assert observed_peaks[acc] <= 2
        assert scheduler_peaks[acc] <= 2
    assert observed_total_peak <= 6


# ============================================================================
# 5. Codex Pre-Live Audit Regression Suite (P0 + P1 #1-#5 + P2 #1-#2)
# ============================================================================


def test_p0_crash_between_raw_attempt_and_receipt_and_unresolved_in_flight_intent(tmp_path: Path) -> None:
    spec = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    proto = {
        **bare.build_bare_protocol_manifest(
            [spec],
            suite="confirmation",
            transport="mock",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            workers=1,
            max_workers_per_account=8,
            codex_accounts=None,
            worker_stagger_sec=0.0,
            timeout_seconds=1200.0,
            self_refine_rounds=1,
            max_calls_per_lineage=4,
        ),
        "run_nonce": "p0_recovery_nonce",
    }

    # (a) Crash after raw attempt persisted, before call receipt committed -> resume recovers original UUID with 0 re-dispatch
    dir_a = tmp_path / "case_raw_recovery"
    row_full, client_full = bare.execute_bare_stream(
        spec, "Bare_GPT_Direct", protocol=proto, out_dir=dir_a, use_bwrap_isolation=False
    )
    orig_uuid = client_full.call_receipts[0].call_uuid
    orig_tokens = client_full.call_receipts[0].total_tokens

    stream_key = f"{spec.lineage_id}__Bare_GPT_Direct"
    (dir_a / "checkpoints" / "calls" / stream_key / "c0001.json").unlink()
    intent_p = dir_a / "checkpoints" / "intents" / stream_key / "i0001.json"
    intent_obj = json.loads(intent_p.read_text(encoding="utf-8"))
    intent_obj["status"] = "in_flight"
    intent_p.write_text(json.dumps(intent_obj), encoding="utf-8")

    dispatch_counter = {"n": 0}
    base_mock = bare.make_bare_gpt_mock_response_fn()

    def _counting_mock(sb: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        dispatch_counter["n"] += 1
        return base_mock(sb, ctx)

    row_rec, client_rec = bare.execute_bare_stream(
        spec,
        "Bare_GPT_Direct",
        protocol=proto,
        out_dir=dir_a,
        mock_response_fn=_counting_mock,
        use_bwrap_isolation=False,
    )
    assert row_rec["status"] == "completed"
    assert dispatch_counter["n"] == 0
    assert len(client_rec.call_receipts) == 1
    assert client_rec.call_receipts[0].call_uuid == orig_uuid
    assert client_rec.call_receipts[0].total_tokens == orig_tokens
    assert row_rec["Y_terminal"] == row_full["Y_terminal"]

    # (b) Unresolved pre-dispatch in_flight intent with ZERO raw attempts -> fails closed as paused_unknown_usage
    dir_b = tmp_path / "case_unresolved_intent"
    journal_b = bare.BareCallJournal(dir_b, stream_key)
    orphan_uuid = "deadbeef" * 4
    journal_b.save_intent(
        1,
        {
            "call_seq": 1,
            "call_uuid": orphan_uuid,
            "request_sha256": "abc123",
            "base_theory_sha256": "def456",
            "call_tag": f"{spec.lineage_id}__direct__all",
            "step_index": 0,
            "domain_tag": "all_explore",
            "started_at_utc": "2026-12-02T00:00:00+00:00",
            "status": "in_flight",
        },
    )
    row_b, client_b = bare.execute_bare_stream(
        spec,
        "Bare_GPT_Direct",
        protocol=proto,
        out_dir=dir_b,
        mock_response_fn=_counting_mock,
        use_bwrap_isolation=False,
    )
    assert dispatch_counter["n"] == 0
    assert row_b["status"] == "paused_unknown_usage"
    assert len(client_b.call_receipts) == 1
    assert client_b.call_receipts[0].call_uuid == orphan_uuid
    assert client_b.call_receipts[0].usage_known is False


def test_p1_1_u3_matched_self_refine_call_budget_and_evidence_disclosure(tmp_path: Path) -> None:
    specs = bare.build_lineage_specs("confirmation", generations=4, lineage_indices="0,1")
    u3_path = tmp_path / "u3_budget_summary.json"
    u3_payload = _make_synthetic_u3_summary(specs, u3_path)
    u3_payload["protocol"]["budget_vector"] = {"active_query_points_per_call": 3}
    for s in u3_payload["streams"]:
        if s["arm"] == "11_UnifiedCoEvolution":
            n_calls = 14 if s["lineage_id"] == "u3conf_00" else 11
            n_aq = 4 if s["lineage_id"] == "u3conf_00" else 2
            s["costs"] = [{"generation_index": 0, "call_ledger": {"call_count": n_calls}}]
            s["query_telemetry"] = {"succeeded": n_aq}
        elif s["arm"] == "10_StructureEvolution":
            s["costs"] = [{"generation_index": 0, "call_ledger": {"call_count": 10}}]
    u3_path.write_text(json.dumps(u3_payload, indent=2), encoding="utf-8")

    # Verify default budget mode auto-selects match_u3_per_lineage when --compare-to-u3-summary is provided
    out_dir = tmp_path / "bare_matched_budget"
    summary = bare.run_bare_gpt_suite(
        out_dir=out_dir,
        transport="mock",
        suite="confirmation",
        lineage_indices=[0, 1],
        generations=4,
        workers=2,
        compare_to_u3_summary=u3_path,
    )
    assert summary["protocol"]["call_budget_mode"] == "match_u3_per_lineage"
    assert summary["protocol"]["per_lineage_max_calls"] == {"u3conf_00": 14, "u3conf_01": 11}
    disc = summary["fairness_and_evidence_disclosure"]
    assert disc["u3_11_calls_per_lineage"] == {"u3conf_00": 14, "u3conf_01": 11}
    assert disc["u3_11_active_query_rows_per_lineage"] == {"u3conf_00": 12, "u3conf_01": 6}
    assert disc["bare_scheduled_explore_rows_per_lineage"]["u3conf_00"] > 0
    assert (
        disc["u3_11_total_explore_rows_per_lineage"]["u3conf_00"]
        == disc["bare_scheduled_explore_rows_per_lineage"]["u3conf_00"] + 12
    )

    # Verify SelfRefine actually utilizes >12 calls (up to 14) on u3conf_00 when batches keep needing refinement
    spec0 = specs[0]
    proto_match = {**summary["protocol"], "run_nonce": "test_14_calls_nonce"}

    def _never_passing_mock(_sb: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "response": {
                "scientific_rationale": f"iter {ctx['refine_round']}",
                "domain_expressions": [
                    {
                        "domain": d["domain"],
                        "expression": "p0",
                        "param_init": [{"param": "p0", "value": 0.0}],
                        "param_bounds": [{"param": "p0", "low": -1.0, "high": 1.0}],
                    }
                    for d in ctx["observed_domains"]
                ],
                "transfer_expressions": [],
            },
            "usage": {"prompt_tokens": 200, "cached_tokens": 0, "completion_tokens": 40},
        }

    row14, client14 = bare.execute_bare_stream(
        spec0,
        "Bare_GPT_SelfRefine",
        protocol=proto_match,
        out_dir=tmp_path / "bare_14_calls",
        mock_response_fn=_never_passing_mock,
        use_bwrap_isolation=False,
    )
    assert row14["status"] == "completed"
    assert row14["effective_max_calls_lineage"] == 14
    assert len(client14.call_receipts) == 14


def test_p1_2_compare_to_u3_strict_validation_and_arm_scoping(tmp_path: Path) -> None:
    specs = bare.build_lineage_specs("confirmation", generations=4, lineage_indices="0,1")
    u3_path = tmp_path / "u3_valid.json"
    u3_base = _make_synthetic_u3_summary(specs, u3_path)
    out_dir = tmp_path / "bare_base"
    bare_sum = bare.run_bare_gpt_suite(
        out_dir=out_dir,
        transport="mock",
        suite="confirmation",
        lineage_indices=[0, 1],
        generations=4,
        workers=2,
    )

    # (a) Mismatched panel digest -> invalid_panel_mismatch
    u3_bad_panel = deepcopy(u3_base)
    u3_bad_panel["protocol"]["panel_protocol_digest"] = "0" * 64
    cmp_panel = bare.compare_bare_to_u3_summary(bare_sum, u3_bad_panel)
    assert cmp_panel["protocol_parity_ok"] is False
    assert cmp_panel["contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]["status"] == "invalid_panel_mismatch"
    assert cmp_panel["contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]["complete_pairs_valid"] is False

    # (b) Duplicate (lineage_id, arm) row -> invalid_duplicate_rows
    u3_dup = deepcopy(u3_base)
    s11_copy = deepcopy([s for s in u3_dup["streams"] if s["arm"] == "11_UnifiedCoEvolution"][0])
    u3_dup["streams"].append(s11_copy)
    cmp_dup = bare.compare_bare_to_u3_summary(bare_sum, u3_dup)
    assert cmp_dup["contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]["status"] == "invalid_duplicate_rows"
    assert cmp_dup["contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]["complete_pairs_valid"] is False

    # (c) Cross-grid engine error -> cross-grid contrast MUST be invalid_cross_grid_engine_error (never valid!)
    u3_bad_cg = deepcopy(u3_base)
    for s in u3_bad_cg["streams"]:
        if s["arm"] == "11_UnifiedCoEvolution" and s["lineage_id"] == "u3conf_00":
            s["secondary_cross_grid_details"] = {"status": "engine_contract_error", "engine_error_count": 1}
        else:
            s["secondary_cross_grid_details"] = {"status": "ok", "engine_error_count": 0}
    cmp_cg = bare.compare_bare_to_u3_summary(bare_sum, u3_bad_cg)
    cg_entry = cmp_cg["secondary_cross_grid_contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]
    assert cg_entry["status"] == "invalid_cross_grid_engine_error"
    assert cg_entry["complete_pairs_valid"] is False

    # (d) Unrelated paused U3 arm (01_PolicyEvolution) does NOT invalidate complete 11_UnifiedCoEvolution contrast
    u3_paused_01 = deepcopy(u3_base)
    u3_paused_01["status"] = "paused_unknown_usage"
    for s in u3_paused_01["streams"]:
        if s["arm"] == "01_PolicyEvolution" and s["lineage_id"] == "u3conf_00":
            s["status"] = "paused_unknown_usage"
            s["Y_terminal"] = None
    cmp_scoped = bare.compare_bare_to_u3_summary(bare_sum, u3_paused_01)
    assert cmp_scoped["contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]["status"] == "valid"
    assert cmp_scoped["contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]["complete_pairs_valid"] is True
    assert len(cmp_scoped["unrelated_u3_invalid_streams"]) == 1


def test_p1_3_calibration_fit_failure_records_scientific_abstention_not_engine_error() -> None:
    spec = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    # Allowed AST formula that always produces NaN on calibration inputs (`log(-1.0 - abs(v0))`)
    bad_tmpl = bare.BareTransferTemplate(
        expression="log(-1.0 - abs(v0))",
        param_init={},
        param_bounds=(),
    )
    state = bare.BareModelState(domain_models={}, transfer_templates=[bad_tmpl])
    ev = bare.evaluate_bare_panel(state, spec.holdout)
    assert ev["status"] == "ok"
    assert ev["engine_error_count"] == 0
    assert ev["utility"] == 0.0
    assert ev["scientific_abstention_count"] == len(ev["per_task_loss"]) > 0
    assert len(ev["calibration_fit_failures"]) == len(ev["per_task_loss"])


def test_p1_4_and_p2_1_live_parser_markdown_fence_format_retry_and_bwrap_attestation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = bare.build_lineage_specs("confirmation", generations=4, lineage_indices=[0])[0]
    pub_ctx = bare.build_bare_public_context(
        arm="Bare_GPT_Direct",
        lineage_id=spec.lineage_id,
        observations_by_gen=spec.explore,
        generation_index=3,
        refine_round=0,
        remaining_calls=1,
    )
    valid_obj = {
        "scientific_rationale": "Fenced valid JSON response.",
        "domain_expressions": [
            {
                "domain": d["domain"],
                "expression": "p0",
                "param_init": [{"param": "p0", "value": 0.0}],
                "param_bounds": [{"param": "p0", "low": -5.0, "high": 5.0}],
            }
            for d in pub_ctx["observed_domains"]
        ],
        "transfer_expressions": [],
    }
    fenced_text = "Here is the JSON result:\n```json\n" + json.dumps(valid_obj) + "\n```\n"
    usage_jsonl = json.dumps(
        {"type": "turn.completed", "usage": {"input_tokens": 500, "cached_input_tokens": 100, "output_tokens": 80}}
    )

    # (a) Fenced JSON parses cleanly on attempt 1 when bwrap_kernel_isolated=True
    j_a = bare.BareCallJournal(tmp_path / "live_fence", "s0")
    client_a = bare.IsolatedBareGPTClient(
        arm="Bare_GPT_Direct",
        model="gpt-6.2-sol",
        reasoning_effort="high",
        mode="live",
        run_id="live_fence",
        journal=j_a,
        forbidden_strings=bare.lineage_forbidden_strings(spec),
        max_retries=1,
    )
    monkeypatch.setattr(
        client_a,
        "_invoke_codex_sandbox",
        lambda **_: bare.bridge._CliAttemptOutput(
            returncode=0, stdout=usage_jsonl, stderr="", response=fenced_text, bwrap_kernel_isolated=True
        ),
    )
    parsed_a = client_a.invoke_bare_call(
        call_tag="fence_ok", step_index=10, domain_tag="all_explore", public_context=pub_ctx
    )
    assert parsed_a["scientific_rationale"] == "Fenced valid JSON response."
    assert len(client_a.call_receipts) == 1
    assert client_a.call_receipts[0].attempt_count == 1
    assert client_a.call_receipts[0].status == "ok"

    # (b) Known-usage malformed JSON on attempt 1 retries and succeeds on attempt 2, conserving BOTH attempts' tokens
    j_b = bare.BareCallJournal(tmp_path / "live_retry", "s1")
    client_b = bare.IsolatedBareGPTClient(
        arm="Bare_GPT_Direct",
        model="gpt-6.2-sol",
        reasoning_effort="high",
        mode="live",
        run_id="live_retry",
        journal=j_b,
        forbidden_strings=bare.lineage_forbidden_strings(spec),
        max_retries=1,
    )
    responses_b = iter(
        [
            bare.bridge._CliAttemptOutput(
                returncode=0, stdout=usage_jsonl, stderr="", response="NOT VALID JSON {{{", bwrap_kernel_isolated=True
            ),
            bare.bridge._CliAttemptOutput(
                returncode=0, stdout=usage_jsonl, stderr="", response=fenced_text, bwrap_kernel_isolated=True
            ),
        ]
    )
    monkeypatch.setattr(client_b, "_invoke_codex_sandbox", lambda **_: next(responses_b))
    parsed_b = client_b.invoke_bare_call(
        call_tag="retry_ok", step_index=10, domain_tag="all_explore", public_context=pub_ctx
    )
    assert parsed_b["scientific_rationale"] == "Fenced valid JSON response."
    assert client_b.call_receipts[0].attempt_count == 2
    assert client_b.call_receipts[0].prompt_tokens == 1000
    assert client_b.call_receipts[0].completion_tokens == 160

    # (c) Live response with bwrap_kernel_isolated=False fails closed (never accepted!)
    j_c = bare.BareCallJournal(tmp_path / "live_no_bwrap", "s2")
    client_c = bare.IsolatedBareGPTClient(
        arm="Bare_GPT_Direct",
        model="gpt-6.2-sol",
        reasoning_effort="high",
        mode="live",
        run_id="live_no_bwrap",
        journal=j_c,
        forbidden_strings=bare.lineage_forbidden_strings(spec),
        max_retries=1,
    )
    monkeypatch.setattr(
        client_c,
        "_invoke_codex_sandbox",
        lambda **_: bare.bridge._CliAttemptOutput(
            returncode=0, stdout=usage_jsonl, stderr="", response=json.dumps(valid_obj), bwrap_kernel_isolated=False
        ),
    )
    with pytest.raises(bare.InfraExecutionPausedError, match="bwrap_kernel_isolated=False"):
        client_c.invoke_bare_call(
            call_tag="no_bwrap", step_index=10, domain_tag="all_explore", public_context=pub_ctx
        )
    assert client_c.call_receipts[0].status == "isolation_error"
    assert client_c.call_receipts[0].attempt_count == 1


def test_p1_5_sealed_bundle_protects_against_comparison_output_mutation(tmp_path: Path) -> None:
    specs = bare.build_lineage_specs("confirmation", generations=4, lineage_indices="0,1")
    u3_path = tmp_path / "u3_sum.json"
    _make_synthetic_u3_summary(specs, u3_path)

    # (a) Writing --comparison-output inside UNSEALED out_dir during initial run seals it cleanly
    out_dir = tmp_path / "sealed_run"
    inside_cmp = out_dir / "u3_comparison.json"
    bare.main(
        [
            "--mode",
            "mock",
            "--suite",
            "confirmation",
            "--lineage-indices",
            "0,1",
            "--generations",
            "4",
            "--workers",
            "2",
            "--output-dir",
            str(out_dir),
            "--compare-to-u3-summary",
            str(u3_path),
            "--comparison-output",
            str(inside_cmp),
        ]
    )
    assert inside_cmp.is_file()
    sums_before = (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "u3_comparison.json" in sums_before
    u3._verify_sealed_sha256_manifest(out_dir)

    # (b) Re-running `--resume` trying to write `--comparison-output` INSIDE sealed out_dir MUST fail closed
    with pytest.raises(u3.U3ProtocolError, match="Refusing to write"):
        bare.main(
            [
                "--mode",
                "mock",
                "--suite",
                "confirmation",
                "--lineage-indices",
                "0,1",
                "--generations",
                "4",
                "--workers",
                "2",
                "--output-dir",
                str(out_dir),
                "--compare-to-u3-summary",
                str(u3_path),
                "--comparison-output",
                str(out_dir / "illegal_post_seal.json"),
                "--resume",
            ]
        )
    assert not (out_dir / "illegal_post_seal.json").exists()
    assert (out_dir / "SHA256SUMS.txt").read_text(encoding="utf-8") == sums_before
    u3._verify_sealed_sha256_manifest(out_dir)


def test_p2_2_self_refine_vs_direct_contrast_labels() -> None:
    rows = [
        {
            "lineage_id": "u3conf_00",
            "arm": "Bare_GPT_Direct",
            "status": "completed",
            "Y_terminal": 0.40,
            "terminal_holdout_details": {"status": "ok", "engine_error_count": 0},
        },
        {
            "lineage_id": "u3conf_01",
            "arm": "Bare_GPT_Direct",
            "status": "completed",
            "Y_terminal": 0.42,
            "terminal_holdout_details": {"status": "ok", "engine_error_count": 0},
        },
        {
            "lineage_id": "u3conf_00",
            "arm": "Bare_GPT_SelfRefine",
            "status": "completed",
            "Y_terminal": 0.70,
            "terminal_holdout_details": {"status": "ok", "engine_error_count": 0},
        },
        {
            "lineage_id": "u3conf_01",
            "arm": "Bare_GPT_SelfRefine",
            "status": "completed",
            "Y_terminal": 0.72,
            "terminal_holdout_details": {"status": "ok", "engine_error_count": 0},
        },
    ]
    arm_sum = bare._summarize_bare_arms(rows, ["u3conf_00", "u3conf_01"], bare.BARE_GPT_ARMS)
    sr_vs_dir = arm_sum["self_refine_minus_direct"]
    assert sr_vs_dir is not None
    assert sr_vs_dir["decision_outcome"] == "bare_self_refine_superior"
    assert sr_vs_dir["decision_outcome"] != "hegel_11_superior"
    assert sr_vs_dir["mean_Bare_GPT_SelfRefine"] == pytest.approx(0.71, abs=1e-6)
    assert sr_vs_dir["mean_Bare_GPT_Direct"] == pytest.approx(0.41, abs=1e-6)


def test_codex_round2_all_six_edge_cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    specs = bare.build_lineage_specs("confirmation", generations=4, lineage_indices="0,1")
    spec0 = specs[0]

    # 1. P0: Crash during retry (attempt 1 known usage + attempt 2 in-flight missing raw event) -> fail closed & conserved=False
    out_retry_crash = tmp_path / "retry_crash_suite"
    stream_key = f"{spec0.lineage_id}__Bare_GPT_Direct"
    j_rc = bare.BareCallJournal(out_retry_crash, stream_key)
    crash_cu = "cafebabe" * 4
    j_rc.save_intent(
        1,
        {
            "call_seq": 1,
            "call_uuid": crash_cu,
            "request_sha256": "req_crash",
            "base_theory_sha256": "ctx_crash",
            "call_tag": f"{spec0.lineage_id}__direct__all",
            "step_index": 0,
            "domain_tag": "all_explore",
            "started_at_utc": "2026-12-02T00:00:00+00:00",
            "status": "in_flight",
            "active_attempt_index": 2,
            "active_attempt_uuid": "att_uuid_2_in_flight",
            "dispatched_attempt_uuids": ["att_uuid_1_failed_known", "att_uuid_2_in_flight"],
        },
    )
    # Persist ONLY attempt 1 (failed with known usage); attempt 2 vanished mid-flight
    (j_rc.raw_dir / "att1.json").write_text(
        json.dumps(
            {
                "call_seq": 1,
                "call_uuid": crash_cu,
                "attempt_uuid": "att_uuid_1_failed_known",
                "attempt_index": 1,
                "evidence_id": f"{spec0.lineage_id}__direct__all",
                "request_sha256": "req_crash",
                "base_theory_sha256": "ctx_crash",
                "known_usage": {"input_tokens": 120, "cached_input_tokens": 0, "output_tokens": 20, "scope1_v2_cost_units": 200.0},
                "usage_known": True,
                "returncode": 0,
                "timed_out": False,
                "bwrap_kernel_isolated": True,
                "response": "NOT JSON",
                "status": "malformed_json",
            }
        ),
        encoding="utf-8",
    )
    sum_rc = bare.run_bare_gpt_suite(
        out_dir=out_retry_crash,
        transport="mock",
        suite="confirmation",
        lineage_indices=[0],
        generations=4,
        arms=("Bare_GPT_Direct",),
        workers=1,
    )
    assert sum_rc["status"] == "paused_unknown_usage"
    assert sum_rc["cost"]["conservation"]["conserved"] is False
    assert sum_rc["cost"]["total"]["call_count"] == 1
    assert sum_rc["cost"]["total"]["usage_unknown_attempt_count"] == 1
    assert not (out_retry_crash / "SHA256SUMS.txt").exists()

    # 2. P1 #1: Early exit on g0 rolls unused matched calls over to final gen g3 -> uses ALL 14 matched calls
    u3_path = tmp_path / "u3_rollover.json"
    u3_p = _make_synthetic_u3_summary(specs, u3_path)
    for s in u3_p["streams"]:
        if s["arm"] == "11_UnifiedCoEvolution":
            s["costs"] = [{"generation_index": 0, "call_ledger": {"call_count": 14}}]
            s["query_telemetry"] = {"succeeded": 2}
    u3_path.write_text(json.dumps(u3_p, indent=2), encoding="utf-8")
    good_mock = bare.make_bare_gpt_mock_response_fn()

    def _g0_pass_rest_fail_mock(sb: Path, ctx: dict[str, Any]) -> dict[str, Any]:
        if int(ctx["generation_index"]) == 0:
            return good_mock(sb, ctx)
        return {
            "response": {
                "scientific_rationale": f"g{ctx['generation_index']} r{ctx['refine_round']}",
                "domain_expressions": [
                    {
                        "domain": d["domain"],
                        "expression": "p0",
                        "param_init": [{"param": "p0", "value": 0.0}],
                        "param_bounds": [{"param": "p0", "low": -1.0, "high": 1.0}],
                    }
                    for d in ctx["observed_domains"]
                ],
                "transfer_expressions": [],
            },
            "usage": {"prompt_tokens": 200, "cached_tokens": 0, "completion_tokens": 40},
        }

    proto_roll = {
        **bare.build_bare_protocol_manifest(
            [spec0],
            suite="confirmation",
            transport="mock",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            workers=1,
            max_workers_per_account=8,
            codex_accounts=None,
            worker_stagger_sec=0.0,
            timeout_seconds=1200.0,
            self_refine_rounds=4,
            max_calls_per_lineage=12,
            call_budget_mode="match_u3_per_lineage",
            per_lineage_max_calls={spec0.lineage_id: 14},
        ),
        "run_nonce": "rollover_14_nonce",
    }
    row_roll, client_roll = bare.execute_bare_stream(
        spec0,
        "Bare_GPT_SelfRefine",
        protocol=proto_roll,
        out_dir=tmp_path / "rollover_stream",
        mock_response_fn=_g0_pass_rest_fail_mock,
        use_bwrap_isolation=False,
    )
    assert row_roll["status"] == "completed"
    assert len(client_roll.call_receipts) == 14

    # 3. P1 #2: Numeric cross-grid score with missing/malformed secondary_cross_grid_details MUST NOT certify valid
    bare_base = bare.run_bare_gpt_suite(
        out_dir=tmp_path / "cg_missing_bare",
        transport="mock",
        suite="confirmation",
        lineage_indices=[0, 1],
        generations=4,
        workers=2,
    )
    u3_missing_cg_det = deepcopy(u3_p)
    for s in u3_missing_cg_det["streams"]:
        if s["arm"] == "11_UnifiedCoEvolution" and s["lineage_id"] == "u3conf_00":
            s.pop("secondary_cross_grid_details", None)
    cmp_missing = bare.compare_bare_to_u3_summary(bare_base, u3_missing_cg_det)
    cg_res = cmp_missing["secondary_cross_grid_contrasts"]["11_UnifiedCoEvolution_minus_Bare_GPT_Direct"]
    assert cg_res["status"] == "invalid_cross_grid_engine_error"
    assert cg_res["complete_pairs_valid"] is False

    # 4. P1 #4: Plain and fenced JSON arrays containing a valid dict MUST be rejected (not unwrapped!)
    inner_obj = {"scientific_rationale": "x", "domain_expressions": [], "transfer_expressions": []}
    with pytest.raises(bare._BareSchemaValidationError):
        bare._parse_bare_live_json_response(json.dumps([inner_obj]))
    with pytest.raises(bare._BareSchemaValidationError):
        bare._parse_bare_live_json_response("```json\n" + json.dumps([inner_obj]) + "\n```")

    # 5. P1 #5: In-bundle `--comparison-output comparison.tmp` is sealed cleanly (not skipped -> broken manifest!)
    out_tmp_cmp = tmp_path / "seal_dot_tmp"
    bare.main(
        [
            "--mode",
            "mock",
            "--suite",
            "confirmation",
            "--lineage-indices",
            "0,1",
            "--generations",
            "4",
            "--workers",
            "2",
            "--output-dir",
            str(out_tmp_cmp),
            "--compare-to-u3-summary",
            str(u3_path),
            "--comparison-output",
            str(out_tmp_cmp / "comparison.tmp"),
        ]
    )
    assert (out_tmp_cmp / "comparison.tmp").is_file()
    assert "comparison.tmp" in (out_tmp_cmp / "SHA256SUMS.txt").read_text(encoding="utf-8")
    u3._verify_sealed_sha256_manifest(out_tmp_cmp)

    # 6. P2 #1: Truthy string bwrap_kernel_isolated="yes" AND nonzero exit with bwrap=False both fail closed immediately
    pub_ctx = bare.build_bare_public_context(
        arm="Bare_GPT_Direct",
        lineage_id=spec0.lineage_id,
        observations_by_gen=spec0.explore,
        generation_index=3,
        refine_round=0,
        remaining_calls=1,
    )
    usage_jsonl = json.dumps(
        {"type": "turn.completed", "usage": {"input_tokens": 100, "cached_input_tokens": 0, "output_tokens": 20}}
    )
    for tag, bad_out in (
        (
            "truthy_str",
            bare.bridge._CliAttemptOutput(
                returncode=0, stdout=usage_jsonl, stderr="", response=json.dumps(inner_obj), bwrap_kernel_isolated="yes"  # type: ignore[arg-type]
            ),
        ),
        (
            "nonzero_no_bwrap",
            bare.bridge._CliAttemptOutput(
                returncode=1, stdout=usage_jsonl, stderr="boom", response=None, bwrap_kernel_isolated=False
            ),
        ),
    ):
        jc = bare.BareCallJournal(tmp_path / f"iso_{tag}", "s0")
        cli = bare.IsolatedBareGPTClient(
            arm="Bare_GPT_Direct",
            model="gpt-6.2-sol",
            reasoning_effort="high",
            mode="live",
            run_id=f"iso_{tag}",
            journal=jc,
            forbidden_strings=bare.lineage_forbidden_strings(spec0),
            max_retries=2,
        )
        monkeypatch.setattr(cli, "_invoke_codex_sandbox", lambda o=bad_out, **_: o)
        with pytest.raises(bare.InfraExecutionPausedError, match="strict bwrap kernel isolation"):
            cli.invoke_bare_call(call_tag=tag, step_index=10, domain_tag="all_explore", public_context=pub_ctx)
        assert cli.call_receipts[0].status == "isolation_error"
        assert cli.call_receipts[0].attempt_count == 1

    # 7. P0 KeyboardInterrupt during retry attempt 2 -> finally MUST record unknown_usage and block re-dispatch on resume!
    kb_dir = tmp_path / "kb_interrupt_retry"
    j_kb = bare.BareCallJournal(kb_dir, stream_key)
    cli_kb = bare.IsolatedBareGPTClient(
        arm="Bare_GPT_Direct",
        model="gpt-6.2-sol",
        reasoning_effort="high",
        mode="live",
        run_id="kb_retry",
        journal=j_kb,
        forbidden_strings=bare.lineage_forbidden_strings(spec0),
        max_retries=1,
    )
    kb_calls = {"n": 0}

    def _kb_on_second(**_: Any) -> bare.bridge._CliAttemptOutput:
        kb_calls["n"] += 1
        if kb_calls["n"] == 1:
            return bare.bridge._CliAttemptOutput(
                returncode=0, stdout=usage_jsonl, stderr="", response="NOT JSON {{{", bwrap_kernel_isolated=True
            )
        raise KeyboardInterrupt("simulated Ctrl-C during retry attempt 2")

    monkeypatch.setattr(cli_kb, "_invoke_codex_sandbox", _kb_on_second)
    with pytest.raises(KeyboardInterrupt):
        cli_kb.invoke_bare_call(call_tag="kb_retry", step_index=10, domain_tag="all_explore", public_context=pub_ctx)
    assert cli_kb.call_receipts[0].status == "unknown_usage"
    assert cli_kb.call_receipts[0].usage_known is False
    assert cli_kb.call_receipts[0].usage_unknown_attempt_count == 1
    assert cli_kb.call_receipts[0].attempt_count == 2
    orig_kb_uuid = cli_kb.call_receipts[0].call_uuid

    # Resume after KeyboardInterrupt MUST pause with conserved=False and ZERO redispatches!
    sum_kb = bare.run_bare_gpt_suite(
        out_dir=kb_dir,
        transport="mock",
        suite="confirmation",
        lineage_indices=[0],
        generations=4,
        arms=("Bare_GPT_Direct",),
        workers=1,
    )
    assert sum_kb["status"] == "paused_unknown_usage"
    assert sum_kb["cost"]["conservation"]["conserved"] is False
    assert sum_kb["cost"]["total"]["call_count"] == 1
    assert sum_kb["cost"]["total"]["usage_unknown_attempt_count"] == 1
    saved_kb_rec = j_kb.load_calls()[0]["receipt"]
    assert saved_kb_rec["call_uuid"] == orig_kb_uuid
