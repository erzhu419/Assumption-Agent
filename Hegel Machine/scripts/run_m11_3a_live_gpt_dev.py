#!/usr/bin/env python3
"""M11.3A Isolated Live-GPT (`codex exec`) & Zero-Token Mock Development Runner (`D1-D6`).

Runs 4 controlled arms under identical symbolic grammar, bounded optimizer, public history, and gate:
  1. `Live_FullHegel` (`FullHegel` + `IsolatedGPTTheoryProposer`)
  2. `Live_WormholeDAG` (`WormholeDAG` + `IsolatedGPTTheoryProposer`)
  3. `Live_IndependentSymbolic` (`EqualExprLocal` + `IsolatedGPTTheoryProposer`)
  4. `ZeroToken_FullHegel` (`FullHegel` without external proposer — `0` LLM calls)

Suites & Controls Executed:
  - `D1-D6` Development Worlds (`base_seed=5026`, `excluded_from_confirmation=True`):
      * `D1_oot_damped_oscillator`
      * `D2_sparse_underdetermined_transfer` (`n_train=4` narrow-range points in `d2_dc`)
      * `D3_multidomain_transfer_chain` (`A + B -> shared * -> C`)
      * `D4_shared_premise_refutation_4th_inst` (unseen `d4_inst_4` propagation `Delta_propagation`)
      * `D5_delayed_retroactive_resolution` (`R_retro` on Step 1 `do(q_0)` anomaly)
      * `D6_negative_control_noise_and_false_commonality` (`NoChange` restraint + `Unify == 0`)
  - `D2` Causal Donor Controls: `donor_deleted` & `donor_corrupted`
  - Authoritative `cost_policy` hierarchical Call-UUID conservation (`v1` & `v2` proxies)

Modes:
  - `--mode mock`: Deterministic 0-token dry-run exercising real `/tmp` sandboxes, JSON schema parsing,
    `SymbolicMechanism` fitting, `D2`/`D4` controls, `cost_policy` conservation, and `SHA256SUMS.txt`.
  - `--mode live`: Real `codex exec -C /tmp/... --sandbox read-only --model gpt-6.2-sol` execution.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hegel_machine.cognition.cost_policy import (  # noqa: E402
    COST_POLICY_VERSION,
    aggregate_call_usages,
    assert_hierarchical_ledger_conservation,
    sum_aggregated_ledgers,
)
from hegel_machine.cognition.m11_benchmark_worlds import (  # noqa: E402
    REGIME_I_CONTROLLED_DEV,
    HiddenWorldEpisode,
    assert_world_zero_leakage,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import M11StepReport  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    IsolatedGPTTheoryProposer,
    M11_3_DEV_ARMS,
    build_m11_3_d2_donor_controls,
    build_m11_3_dev_suite,
    resolve_m11_3_arm_spec,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402


# ============================================================================
# Zero-Leakage Public-Context-Only Mock Proposer (`--mode mock`)
# ============================================================================


def _empty_patch_dict(op: str, target_ids: list[str], domain: str, claim: str) -> dict[str, Any]:
    return {
        "operation": op,
        "target_node_ids": target_ids,
        "domain": domain,
        "proposed_expression": None,
        "linear_parameters": [],
        "nonlinear_parameters": [],
        "parameter_constraints": [],
        "basis_terms": [],
        "proposed_guard": None,
        "requested_dependencies": [],
        "feature_role_map": [],
        "claim": claim,
        "falsifiable_predictions": [],
    }


def make_zero_leakage_mock_response_fn() -> Any:
    """Return a strictly zero-leakage mock responder reading ONLY `public_context` (`0` oracle access)."""

    def _mock_responder(_sandbox_dir: Path, public_context: dict[str, Any]) -> str:
        allowed_ops = set(public_context["allowed_operations"])
        cur = public_context["current_observation"]
        dom = str(cur["domain"])
        fnames = list(cur["feature_names"])
        x_arr = np.asarray(cur["x_rows"], dtype=float)
        y_arr = np.asarray(cur["y_values"], dtype=float)
        is_int = bool(cur["is_interventional"])
        ivar = cur["intervened_var"]

        hints = public_context["routing_hints"]
        cur_active_ids = list(hints["current_domain_active_node_ids"])
        donor_ids = list(hints["cross_domain_donor_node_ids"])
        active_nodes = list(public_context["active_theory_nodes"])

        patches: list[dict[str, Any]] = []

        # 1. Shared-ancestor parameter recalibration (`AncestorReweight`) when a `"*"` node covers `dom`
        shared_ids = [
            str(n["node_id"])
            for n in active_nodes
            if n["domain"] in {"*", "global", "abstract"} and n["node_id"] in cur_active_ids
        ]
        if shared_ids and "AncestorReweight" in allowed_ops and not is_int:
            patches.append(
                _empty_patch_dict(
                    "AncestorReweight",
                    [shared_ids[0]],
                    dom,
                    "Recalibrate shared universal principle across dependent domains",
                )
            )

        # 2. Cross-domain donor transfer (`Unify`) when `cur_active_ids` is empty and donors exist
        if not cur_active_ids and donor_ids and "Unify" in allowed_ops and not is_int:
            for did in donor_ids[:2]:
                patches.append(
                    _empty_patch_dict(
                        "Unify",
                        [str(did)],
                        dom,
                        f"Transfer mathematical skeleton from donor {did}",
                    )
                )

        # 3. Interventional `Reground` onto non-intervened invariant feature(s)
        if is_int and cur_active_ids and "Reground" in allowed_ops and ivar in fnames and len(fnames) >= 2:
            inv_feats = [f for f in fnames if f != ivar]
            f_inv = inv_feats[0]
            patches.append(
                {
                    "operation": "Reground",
                    "target_node_ids": cur_active_ids,
                    "domain": dom,
                    "proposed_expression": f"A * {f_inv} + c0",
                    "linear_parameters": ["A", "c0"],
                    "nonlinear_parameters": [],
                    "parameter_constraints": [],
                    "basis_terms": [],
                    "proposed_guard": None,
                    "requested_dependencies": [],
                    "feature_role_map": [],
                    "claim": f"Causal invariant mechanism over {f_inv}",
                    "falsifiable_predictions": [
                        {"regime": f"do({ivar})", "expected_behavior": f"invariant in {f_inv}"}
                    ],
                }
            )

        # 4. Identify best candidate driver feature purely from empirical correlation/nonlinear variation in `x_arr, y_arr`
        driver_feat = fnames[0]
        if x_arr.ndim == 2 and x_arr.shape[0] >= 4 and len(fnames) >= 2:
            # Pick non-intervened feature with strongest monotonic + quadratic + finite-difference signal wrt `y_arr`
            best_score = -1.0
            for idx, fn in enumerate(fnames):
                if is_int and fn == ivar:
                    continue
                col = x_arr[:, idx]
                if float(np.std(col)) < 1e-8:
                    continue
                order = np.argsort(col)
                diffs = np.abs(np.diff(y_arr[order]))
                smoothness = 1.0 / (1.0 + float(np.mean(diffs)) / max(float(np.std(y_arr)), 1e-6))
                corr_abs = abs(float(np.corrcoef(col, y_arr)[0, 1])) if float(np.std(y_arr)) > 1e-8 else 0.0
                score = smoothness + 0.5 * corr_abs
                if score > best_score:
                    best_score = score
                    driver_feat = fn

        min_x = float(np.min(x_arr[:, fnames.index(driver_feat)])) if x_arr.size else -1000.0
        has_sign_reversal = bool(
            x_arr.shape[0] >= 8
            and np.any(np.diff(np.sign(np.diff(y_arr[np.argsort(x_arr[:, fnames.index(driver_feat)])]))) != 0)
        )

        # Choose candidate symbolic laws (strictly compact, bounded nonlinear params)
        candidate_laws: list[tuple[str, list[str], list[str], list[dict[str, Any]], str]] = []
        if has_sign_reversal or x_arr.shape[0] <= 6:
            candidate_laws.append(
                (
                    f"A * exp(-k_rate * {driver_feat}) * sin(omega * {driver_feat} + phi) + c0",
                    ["A", "c0"],
                    ["k_rate", "omega", "phi"],
                    [
                        {"param": "k_rate", "low": 0.0, "high": 2.5},
                        {"param": "omega", "low": 0.8, "high": 4.5},
                        {"param": "phi", "low": -1.6, "high": 1.6},
                    ],
                    f"Damped harmonic wave in {driver_feat}",
                )
            )
            candidate_laws.append(
                (
                    f"A * sin(omega * {driver_feat})",
                    ["A"],
                    ["omega"],
                    [{"param": "omega", "low": 0.8, "high": 4.5}],
                    f"Undamped harmonic wave in {driver_feat}",
                )
            )
        candidate_laws.append(
            (
                f"A * (1.0 - exp(-k_rate * {driver_feat})) + slope_b * {driver_feat}",
                ["A", "slope_b"],
                ["k_rate"],
                [{"param": "k_rate", "low": 0.1, "high": 5.0}],
                f"Bateman saturating exponential with drift in {driver_feat}",
            )
        )
        candidate_laws.append(
            (
                f"A * (1.0 - exp(-k_rate * {driver_feat}))",
                ["A"],
                ["k_rate"],
                [{"param": "k_rate", "low": 0.1, "high": 5.0}],
                f"Monotone exponential saturation in {driver_feat}",
            )
        )

        # Emit `Generalize` (if allowed & existing domain & observational) or `Specialize` (when allowed)
        if not is_int:
            for expr, lin_p, nonlin_p, p_bounds, claim_txt in candidate_laws:
                if len(patches) >= int(public_context.get("max_patches", 4)):
                    break
                if cur_active_ids and "Generalize" in allowed_ops:
                    patches.append(
                        {
                            "operation": "Generalize",
                            "target_node_ids": cur_active_ids,
                            "domain": dom,
                            "proposed_expression": expr,
                            "linear_parameters": lin_p,
                            "nonlinear_parameters": nonlin_p,
                            "parameter_constraints": p_bounds,
                            "basis_terms": [],
                            "proposed_guard": None,
                            "requested_dependencies": [],
                            "feature_role_map": [],
                            "claim": claim_txt,
                            "falsifiable_predictions": [
                                {"regime": f"{driver_feat} -> 0", "expected_behavior": "recovers linear tangent"}
                            ],
                        }
                    )
                elif "Specialize" in allowed_ops and (not cur_active_ids or len(cur_active_ids) >= 1):
                    if not cur_active_ids and donor_ids and "Unify" in allowed_ops and x_arr.shape[0] <= 6 and (len(lin_p) + len(nonlin_p)) >= x_arr.shape[0]:
                        continue
                    tgt = [cur_active_ids[0]] if cur_active_ids else []
                    guard_val = round(min_x - 0.05, 4) if cur_active_ids else -1000.0
                    patches.append(
                        {
                            "operation": "Specialize",
                            "target_node_ids": tgt,
                            "domain": dom,
                            "proposed_expression": expr,
                            "linear_parameters": lin_p,
                            "nonlinear_parameters": nonlin_p,
                            "parameter_constraints": p_bounds,
                            "basis_terms": [],
                            "proposed_guard": [{"field": driver_feat, "op": ">=", "value": guard_val}],
                            "requested_dependencies": [],
                            "feature_role_map": [],
                            "claim": claim_txt,
                            "falsifiable_predictions": [],
                        }
                    )

        return json.dumps(
            {
                "scientific_rationale": "Public-context-only candidate proposals.",
                "usage": {
                    "prompt_tokens": 1400 + 20 * int(cur["step_index"]),
                    "cached_tokens": 500,
                    "completion_tokens": 160 + 15 * len(patches),
                },
                "patches": patches[: int(public_context.get("max_patches", 4))],
            }
        )

    return _mock_responder


# ============================================================================
# Episode Execution & Aggregation
# ============================================================================


def run_arm_on_world(
    *,
    arm_label: str,
    world: HiddenWorldEpisode,
    mode: str,
    model: str,
    reasoning_effort: str,
    timeout_seconds: float,
    max_retries: int,
    run_tag: str,
) -> dict[str, Any]:
    """Run one `(arm_label, world)` episode cleanly and return metrics + call receipts + D4 snapshots."""
    assert_world_zero_leakage(world)
    spec = resolve_m11_3_arm_spec(arm_label)
    engine_arm = spec["engine_arm"]
    use_ext = bool(spec["use_external_proposer"])

    proposer: IsolatedGPTTheoryProposer | None = None
    if use_ext:
        mock_fn = make_zero_leakage_mock_response_fn() if mode == "mock" else None
        opaque_run_id = hashlib.sha256(f"{run_tag}:{arm_label}:{world.world_id}".encode("utf-8")).hexdigest()[:12]
        proposer = IsolatedGPTTheoryProposer(
            arm=engine_arm,
            allowed_operations=spec["allowed_operations"],
            model=("mock_public_proposer" if mode == "mock" else model),
            reasoning_effort=reasoning_effort,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_patches=4,
            run_id=opaque_run_id,
            mock_response_fn=mock_fn,
        )

    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(
        arm=engine_arm,
        use_blanket=True,
        active_query_oracle=world.active_query_oracle,
        external_proposer=proposer,
    )

    needed_snaps = {int(p.active_after_step) for p in world.heldout_probes}
    is_d4 = world.world_id.startswith("D4_")
    if is_d4:
        needed_snaps |= {
            int(world.oracle_audit_metadata["pre_counterexample_step"]),
            int(world.oracle_audit_metadata["counterexample_step"]),
        }

    step_theories: dict[int, GlobalTheoryState] = {}
    step_reports: list[M11StepReport] = []
    t0 = time.perf_counter()
    for obs in world.observations:
        rep = engine.hegel_step(theory, obs)
        step_reports.append(rep)
        if obs.step_index in needed_snaps:
            step_theories[obs.step_index] = theory.clone()
    wall_ms = (time.perf_counter() - t0) * 1000.0

    eval_metrics = evaluate_theory_on_world(
        theory,
        world,
        step_reports,
        step_theories=step_theories,
        require_activation_snapshots=True,
    )
    if not eval_metrics.get("evaluation_complete", False):
        raise RuntimeError(
            f"Fail-closed activation snapshot violation on {world.world_id} ({arm_label}): "
            f"{eval_metrics.get('missing_activation_snapshot_probes')}"
        )

    call_dicts = [r.to_dict() for r in proposer.call_receipts] if proposer is not None else []
    episode_cost_ledger = aggregate_call_usages(call_dicts, deduplicate_uuid=True)

    d4_propagation: dict[str, Any] | None = None
    if is_d4:
        pre_step = int(world.oracle_audit_metadata["pre_counterexample_step"])
        post_step = int(world.oracle_audit_metadata["counterexample_step"])
        target_pid = str(world.oracle_audit_metadata["fourth_dependent_instance_probe_id"])
        inst4_probe = [p for p in world.heldout_probes if p.probe_id == target_pid][0]
        y_true = np.asarray(inst4_probe.y_values, dtype=float)
        pr_pre = step_theories[pre_step].predict_rows_detailed(
            inst4_probe.domain, inst4_probe.feature_names, list(inst4_probe.x_rows)
        )
        pr_post = step_theories[post_step].predict_rows_detailed(
            inst4_probe.domain, inst4_probe.feature_names, list(inst4_probe.x_rows)
        )
        rmse_pre = (
            float(np.sqrt(np.mean((pr_pre.values - y_true) ** 2)))
            if pr_pre.valid_mask and all(pr_pre.valid_mask)
            else 50.0
        )
        rmse_post = (
            float(np.sqrt(np.mean((pr_post.values - y_true) ** 2)))
            if pr_post.valid_mask and all(pr_post.valid_mask)
            else 50.0
        )
        d4_propagation = {
            "pre_counterexample_step": pre_step,
            "post_counterexample_step": post_step,
            "pre_rmse_capped_50": round(min(rmse_pre, 50.0), 6),
            "post_rmse_capped_50": round(min(rmse_post, 50.0), 6),
            "delta_propagation": round(min(rmse_pre, 50.0) - min(rmse_post, 50.0), 6),
            "counterexample_step_action": step_reports[post_step].chosen_action,
            "passed_after_counterexample": bool(rmse_post <= inst4_probe.tolerance),
        }

    patch_rej_by_ev: dict[str, list[str]] = {}
    for ev in theory.verification_receipts.events:
        if ev.get("kind") == "rejected_candidate_work":
            det = ev.get("details") or {}
            if det.get("stage") == "patch_validation":
                ev_id = str(ev.get("evidence_id") or "")
                patch_rej_by_ev.setdefault(ev_id, []).append(str(det.get("reason") or ""))

    eval_metrics["arm_label"] = arm_label
    eval_metrics["engine_arm"] = engine_arm
    eval_metrics["episode_wall_clock_ms"] = round(float(wall_ms), 3)
    eval_metrics["cost_ledger"] = episode_cost_ledger
    eval_metrics["d4_propagation"] = d4_propagation
    eval_metrics["step_trace"] = [
        {
            "step_index": r.step_index,
            "evidence_id": r.evidence_id,
            "domain": r.domain,
            "initial_rmse": round(r.initial_rmse, 6) if math.isfinite(r.initial_rmse) else None,
            "final_rmse": round(r.final_rmse, 6) if math.isfinite(r.final_rmse) else None,
            "chosen_action": r.chosen_action,
            "contradiction_resolved": r.contradiction_resolved,
            "retroactively_resolved_ids": list(getattr(r, "retroactively_resolved_ids", []) or []),
            "active_node_count": r.active_node_count,
            "mdl_bits": round(r.total_mdl_bits, 4),
            "patch_validation_rejections": patch_rej_by_ev.get(r.evidence_id, []),
        }
        for r in step_reports
    ]
    return {
        "arm_label": arm_label,
        "world_id": world.world_id,
        "metrics": eval_metrics,
        "call_receipts": call_dicts,
    }


def aggregate_dev_arm(world_metrics: list[dict[str, Any]], d2_ctrl_ledgers: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate `D1-D6` metrics and verify `cost_policy` conservation for one arm."""
    def _mean(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 6) if vals else 0.0

    dev_ledgers = [m["cost_ledger"] for m in world_metrics]
    total_arm_ledger = sum_aggregated_ledgers([*dev_ledgers, *d2_ctrl_ledgers])

    pooled_actions: dict[str, int] = {}
    for m in world_metrics:
        for act, cnt in m["action_counts"].items():
            pooled_actions[act] = pooled_actions.get(act, 0) + int(cnt)

    return {
        "n_dev_worlds": len(world_metrics),
        "historical_explanation_retention_mean": _mean([float(m["historical_explanation_retention"]) for m in world_metrics]),
        "all_historical_obligations_explained_mean": _mean([float(m["all_historical_obligations_explained_rate"]) for m in world_metrics]),
        "contradiction_resolution_rate_mean": _mean([float(m["contradiction_resolution_rate"]) for m in world_metrics]),
        "retroactive_resolution_rate_mean": _mean([float(m["retroactive_resolution_rate"]) for m in world_metrics]),
        "novel_prediction_pass_rate_mean": _mean([float(m["novel_prediction_pass_rate"]) for m in world_metrics]),
        "novel_prediction_at_activation_pass_rate_mean": _mean(
            [float(m["novel_prediction_accuracy"]["at_active_after_step"]["pass_rate"]) for m in world_metrics]
        ),
        "novel_prediction_rmse_capped_50_mean": _mean([float(m["novel_prediction_mean_rmse_capped_50"]) for m in world_metrics]),
        "limiting_case_pass_rate_mean": _mean([float(m["limiting_case_pass_rate"]) for m in world_metrics]),
        "limiting_case_cert_coverage_mean": _mean(
            [float(m["limiting_case_recovery"]["certificate_coverage"]) for m in world_metrics]
        ),
        "final_active_nodes_mean": _mean([float(m["theory_compression"]["final_active_nodes"]) for m in world_metrics]),
        "active_global_shared_nodes_mean": _mean(
            [float(m["theory_compression"]["active_global_shared_nodes"]) for m in world_metrics]
        ),
        "ast_mdl_bits_mean": _mean([float(m["heuristic_mdl_bits"]) for m in world_metrics]),
        "dev_suite_cost_ledger": sum_aggregated_ledgers(dev_ledgers),
        "total_arm_cost_ledger_with_controls": total_arm_ledger,
        "pooled_action_counts": dict(sorted(pooled_actions.items())),
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    cfg = summary["config"]
    lines: list[str] = []
    lines.append(f"# Hegel Machine M11.3A Isolated GPT `TheoryPatch` Dev Report (`mode={cfg['mode']}`)")
    lines.append("")
    lines.append(f"- **Evidence Regime**: `{cfg['evidence_regime']}` (`excluded_from_confirmation = True`)")
    lines.append(f"- **Execution Mode**: `{cfg['mode']}` (`model = {cfg['model']}`, `reasoning_effort = {cfg['reasoning_effort']}`, `max_workers = {cfg['max_workers']}`, `bwrap_kernel_isolated_calls = {cfg['bwrap_kernel_isolated_calls']}`)")
    lines.append(f"- **Cost Policy**: `{cfg['cost_policy_version']}` (`conserved = {summary['cost_conservation']['suite_conserved']}`)")
    lines.append(f"- **Arms**: `{', '.join(cfg['arms'])}`")
    lines.append("")

    # Table 1: Suite Aggregate Across D1-D6
    lines.append("## 1. `D1–D6` Development Suite Aggregate (4 Controlled Arms)")
    lines.append("")
    lines.append("| Arm | Hist. Ret. | Contra. Res. | Retro. Res. | Novel OOD Pass (End / At-Act) | OOD Mean RMSE | Limiting Pass (Cert Cov.) | Active Nodes (`*`) | AST MDL Bits | LLM Calls | Total Tokens | Scope-1 `v2` Proxy |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for arm in M11_3_DEV_ARMS:
        ag = summary["arm_aggregates"][arm]
        cl = ag["total_arm_cost_ledger_with_controls"]
        lines.append(
            f"| `{arm}` | {ag['historical_explanation_retention_mean']:.3f} | "
            f"{ag['contradiction_resolution_rate_mean']:.3f} | "
            f"{ag['retroactive_resolution_rate_mean']:.3f} | "
            f"{ag['novel_prediction_pass_rate_mean']:.3f} / {ag['novel_prediction_at_activation_pass_rate_mean']:.3f} | "
            f"{ag['novel_prediction_rmse_capped_50_mean']:.3f} | "
            f"{ag['limiting_case_pass_rate_mean']:.3f} ({ag['limiting_case_cert_coverage_mean']:.2f}) | "
            f"{ag['final_active_nodes_mean']:.2f} ({ag['active_global_shared_nodes_mean']:.2f}) | "
            f"{ag['ast_mdl_bits_mean']:.2f} | "
            f"{cl['call_count']} | {cl['total_tokens']} | {cl['proxy_v2_u_010c_4o']} |"
        )
    lines.append("")

    # Table 2: Per-World Matrix (D1-D6)
    lines.append("## 2. Per-World `D1–D6` Diagnostic Matrix")
    lines.append("")
    lines.append("| World | Arm | Hist. Ret. | Contra. Res. | Retro. Res. | Novel OOD Pass | OOD RMSE | Active Nodes (`*`) | AST MDL Bits | Chosen Actions | Calls |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    for wid in summary["world_ids"]:
        for arm in M11_3_DEV_ARMS:
            m = summary["per_world_results"][wid][arm]
            tc = m["theory_compression"]
            lines.append(
                f"| `{wid}` | `{arm}` | {m['historical_explanation_retention']:.3f} | "
                f"{m['contradiction_resolution_rate']:.3f} | "
                f"{m['retroactive_resolution_rate']:.3f} | "
                f"{m['novel_prediction_pass_rate']:.3f} | "
                f"{m['novel_prediction_mean_rmse_capped_50']:.3f} | "
                f"{tc['final_active_nodes']} ({tc['active_global_shared_nodes']}) | "
                f"{tc['heuristic_mdl_bits']:.2f} | "
                f"`{m['action_counts']}` | {m['cost_ledger']['call_count']} |"
            )
    lines.append("")

    # Table 3: D2 Donor Controls (rendered when D2 is included in the run)
    if "D2_sparse_underdetermined_transfer" in summary["per_world_results"] and summary["d2_donor_controls"]:
        lines.append("## 3. `D2` Sparse `n_train=4` Causal Donor-Deletion & Donor-Corruption Controls")
        lines.append("")
        lines.append("| Arm | Full `D2` Pass (RMSE) | Donor-Deleted Pass (RMSE) | Donor-Corrupted Pass (RMSE, `Unify` Count) |")
        lines.append("| --- | ---: | ---: | ---: |")
        for arm in M11_3_DEV_ARMS:
            mf = summary["per_world_results"]["D2_sparse_underdetermined_transfer"][arm]
            md = summary["d2_donor_controls"]["donor_deleted"][arm]
            mc = summary["d2_donor_controls"]["donor_corrupted"][arm]
            lines.append(
                f"| `{arm}` | {mf['novel_prediction_pass_rate']:.3f} ({mf['novel_prediction_mean_rmse_capped_50']:.3f}) | "
                f"{md['novel_prediction_pass_rate']:.3f} ({md['novel_prediction_mean_rmse_capped_50']:.3f}) | "
                f"{mc['novel_prediction_pass_rate']:.3f} ({mc['novel_prediction_mean_rmse_capped_50']:.3f}, `Unify={mc['action_counts'].get('Unify', 0)}`) |"
            )
        lines.append("")

    # Table 4: D4 Unseen 4th Instance Propagation (rendered when D4 is included in the run)
    if "D4_shared_premise_refutation_4th_inst" in summary["per_world_results"]:
        lines.append("## 4. `D4` Unseen 4th Dependent Instance (`d4_inst_4`) Propagation (`Delta_propagation`)")
        lines.append("")
        lines.append("| Arm | Step 3 Pre-Counterexample RMSE | Step 5 Action on `d4_inst_3` | Step 5 Post-Counterexample RMSE | `Delta_propagation` | Passed (`<= 0.125`) |")
        lines.append("| --- | ---: | --- | ---: | ---: | :---: |")
        for arm in M11_3_DEV_ARMS:
            d4p = summary["per_world_results"]["D4_shared_premise_refutation_4th_inst"][arm]["d4_propagation"]
            lines.append(
                f"| `{arm}` | {d4p['pre_rmse_capped_50']:.4f} | `{d4p['counterexample_step_action']}` | "
                f"{d4p['post_rmse_capped_50']:.4f} | `{d4p['delta_propagation']:+.4f}` | "
                f"`{'PASS' if d4p['passed_after_counterexample'] else 'FAIL'}` |"
            )
        lines.append("")
    return "\n".join(lines)


def write_sha256sums(evidence_dir: Path, filenames: list[str]) -> Path:
    lines: list[str] = []
    for fname in sorted(filenames):
        fpath = evidence_dir / fname
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        lines.append(f"{digest}  {fname}")
    sha_path = evidence_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sha_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run M11.3A Isolated GPT TheoryPatch Dev Suite (D1-D6).")
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--worlds", type=str, default="all", help="Comma-separated world prefixes (e.g. 'D1' or 'D1,D2' or 'all').")
    parser.add_argument("--base-seed", type=int, default=5026)
    parser.add_argument("--model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", type=str, default="high")
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    is_subset = args.worlds.strip().lower() != "all"
    out_dir: Path = (
        args.output_dir
        if args.output_dir is not None
        else (
            (
                Path(tempfile.gettempdir()) / f"hegel_m11_3a_live_smoke_{args.worlds.replace(',', '_')}"
                if is_subset
                else _REPO_ROOT / "docs" / "evidence" / "m11_3a_live_gpt_dev_20261129"
            )
            if args.mode == "live"
            else Path(tempfile.gettempdir()) / "hegel_m11_3a_mock_dryrun_20261129"
        )
    )

    all_dev_worlds = build_m11_3_dev_suite(n_worlds=6, base_seed=args.base_seed)
    if is_subset:
        wanted = [tok.strip().upper() for tok in args.worlds.split(",") if tok.strip()]
        dev_worlds = [
            w for w in all_dev_worlds
            if any(w.world_id.upper().startswith(prefix) for prefix in wanted)
        ]
        if not dev_worlds:
            raise ValueError(f"No worlds matched --worlds={args.worlds!r}; available={[w.world_id for w in all_dev_worlds]}")
    else:
        dev_worlds = all_dev_worlds

    has_d2 = any(w.world_id.startswith("D2_") for w in dev_worlds)
    d2_controls = build_m11_3_d2_donor_controls(base_seed=args.base_seed) if has_d2 else {}

    # Build job list across all 4 arms x (6 D1-D6 worlds + 2 D2 donor controls) = 32 episodes
    jobs: list[tuple[str, str, HiddenWorldEpisode]] = []
    for world in dev_worlds:
        for arm in M11_3_DEV_ARMS:
            jobs.append(("dev", arm, world))
    for ctrl_key, ctrl_ep in d2_controls.items():
        for arm in M11_3_DEV_ARMS:
            jobs.append((f"ctrl:{ctrl_key}", arm, ctrl_ep))

    raw_outputs: list[tuple[str, dict[str, Any]]] = []
    workers = max(1, int(args.max_workers))
    run_tag = f"m11_3a_{args.mode}"

    if workers == 1 or args.mode == "mock":
        for kind_tag, arm, world in jobs:
            res = run_arm_on_world(
                arm_label=arm,
                world=world,
                mode=args.mode,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                timeout_seconds=args.timeout_seconds,
                max_retries=args.max_retries,
                run_tag=run_tag,
            )
            raw_outputs.append((kind_tag, res))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(
                    run_arm_on_world,
                    arm_label=arm,
                    world=world,
                    mode=args.mode,
                    model=args.model,
                    reasoning_effort=args.reasoning_effort,
                    timeout_seconds=args.timeout_seconds,
                    max_retries=args.max_retries,
                    run_tag=run_tag,
                ): (kind_tag, arm, world.world_id)
                for kind_tag, arm, world in jobs
            }
            for fut in as_completed(fut_map):
                kind_tag, _, _ = fut_map[fut]
                raw_outputs.append((kind_tag, fut.result()))

    per_world_results: dict[str, dict[str, Any]] = {w.world_id: {} for w in dev_worlds}
    d2_ctrl_results: dict[str, dict[str, Any]] = {k: {} for k in d2_controls}
    all_call_receipts: list[dict[str, Any]] = []
    per_arm_call_receipts: dict[str, list[dict[str, Any]]] = {arm: [] for arm in M11_3_DEV_ARMS}

    for kind_tag, item in raw_outputs:
        arm = item["arm_label"]
        wid = item["world_id"]
        metrics = item["metrics"]
        receipts = item["call_receipts"]
        all_call_receipts.extend(receipts)
        per_arm_call_receipts[arm].extend(receipts)
        if kind_tag == "dev":
            per_world_results[wid][arm] = metrics
        else:
            ctrl_name = kind_tag.split(":", 1)[1]
            d2_ctrl_results[ctrl_name][arm] = metrics

    # Order call receipts deterministically by `(arm, evidence_id, call_seq)`
    all_call_receipts.sort(key=lambda r: (str(r["arm"]), str(r["evidence_id"]), int(r["call_seq"])))

    arm_aggregates: dict[str, Any] = {}
    arm_conservation_checks: dict[str, Any] = {}
    for arm in M11_3_DEV_ARMS:
        w_list = [per_world_results[w.world_id][arm] for w in dev_worlds]
        c_ledgers = [d2_ctrl_results[ck][arm]["cost_ledger"] for ck in sorted(d2_controls)]
        arm_aggregates[arm] = aggregate_dev_arm(w_list, c_ledgers)

        ref_arm_from_calls = aggregate_call_usages(per_arm_call_receipts[arm], deduplicate_uuid=True)
        arm_conservation_checks[arm] = assert_hierarchical_ledger_conservation(
            reference_arm_ledger=ref_arm_from_calls,
            named_partition_ledgers={
                "episodes_plus_controls": [*[m["cost_ledger"] for m in w_list], *c_ledgers],
            },
            context_label=arm,
        )

    assert arm_aggregates["ZeroToken_FullHegel"]["total_arm_cost_ledger_with_controls"]["call_count"] == 0
    suite_ref_ledger = aggregate_call_usages(all_call_receipts, deduplicate_uuid=True)
    suite_conservation = assert_hierarchical_ledger_conservation(
        reference_arm_ledger=suite_ref_ledger,
        named_partition_ledgers={
            "arms": [arm_aggregates[a]["total_arm_cost_ledger_with_controls"] for a in M11_3_DEV_ARMS],
        },
        context_label="m11_3a_suite",
    )

    summary_payload: dict[str, Any] = {
        "schema_version": "m11_3a_live_gpt_dev_v1",
        "config": {
            "mode": args.mode,
            "evidence_regime": REGIME_I_CONTROLLED_DEV,
            "suite_split": "M11.3A_dev",
            "excluded_from_confirmation": True,
            "base_seed": args.base_seed,
            "model": ("mock_public_proposer" if args.mode == "mock" else args.model),
            "reasoning_effort": args.reasoning_effort,
            "timeout_seconds": args.timeout_seconds,
            "max_retries": args.max_retries,
            "max_workers": workers,
            "bwrap_kernel_isolated_calls": sum(1 for r in all_call_receipts if r.get("bwrap_kernel_isolated")),
            "arms": list(M11_3_DEV_ARMS),
            "cost_policy_version": COST_POLICY_VERSION,
        },
        "world_ids": [w.world_id for w in dev_worlds],
        "cost_conservation": {
            "suite_conserved": bool(suite_conservation["conserved"]),
            "suite_ledger": suite_ref_ledger,
            "suite_partition_check": suite_conservation,
            "per_arm_checks": arm_conservation_checks,
        },
        "arm_aggregates": arm_aggregates,
        "per_world_results": per_world_results,
        "d2_donor_controls": d2_ctrl_results,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_name = "m11_3a_live_gpt_dev_summary.json"
    md_name = "m11_3a_live_gpt_dev_report.md"
    jsonl_name = "m11_3a_call_receipts.jsonl"

    (out_dir / json_name).write_text(json.dumps(summary_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out_dir / md_name).write_text(render_markdown_report(summary_payload), encoding="utf-8")
    (out_dir / jsonl_name).write_text(
        "".join(json.dumps(rec, sort_keys=True) + "\n" for rec in all_call_receipts),
        encoding="utf-8",
    )
    sha_path = write_sha256sums(out_dir, [json_name, md_name, jsonl_name])

    print(f"[M11.3A {args.mode.upper()}] Summary JSON : {out_dir / json_name}")
    print(f"[M11.3A {args.mode.upper()}] Report MD    : {out_dir / md_name}")
    print(f"[M11.3A {args.mode.upper()}] Receipts     : {out_dir / jsonl_name} ({len(all_call_receipts)} calls)")
    print(f"[M11.3A {args.mode.upper()}] SHA256SUMS   : {sha_path}")
    for arm in M11_3_DEV_ARMS:
        ag = arm_aggregates[arm]
        cl = ag["total_arm_cost_ledger_with_controls"]
        print(
            f"  {arm:25s} | OOD Pass={ag['novel_prediction_pass_rate_mean']:.3f} "
            f"(RMSE={ag['novel_prediction_rmse_capped_50_mean']:.3f}) | "
            f"Retro={ag['retroactive_resolution_rate_mean']:.3f} | "
            f"MDL={ag['ast_mdl_bits_mean']:.2f} | "
            f"Calls={cl['call_count']} | ProxyV2={cl['proxy_v2_u_010c_4o']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
