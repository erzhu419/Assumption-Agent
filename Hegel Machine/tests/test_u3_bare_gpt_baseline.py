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
from dataclasses import replace
import hashlib
import json
from pathlib import Path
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
    assert summary["protocol"]["u3_source_code_digest"] == FROZEN_U3_SOURCE_DIGEST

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

    # Simulate mid-stream interruption after call 1 by deleting calls c0002+
    calls_dir = tmp_path / "checkpoints" / "calls" / f"{spec.lineage_id}__Bare_GPT_SelfRefine"
    for p in sorted(calls_dir.glob("c*.json"))[1:]:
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
    # 1. Verify frozen Stage U3.3 core source digest is 100% untouched
    assert u3.source_code_digest() == FROZEN_U3_SOURCE_DIGEST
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
