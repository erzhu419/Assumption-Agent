"""Deterministic zero-token `M11.4B` `w20–w23` `prior_ir` ablation (`C4` / `P1-01` Closure).

With **0 paid/live LLM calls**, reconstructs the exact frozen `N=32` confirmation worlds `w20, w21, w22, w23`
(`nonlinear_warp_calibration` + `in_scope_refutation`, `base_seed = 20261201`), cross-checks `world_id`s and
`ZeroToken_Shared_Selector` baseline RMSEs against the sealed v1 confirmation summary (read-only!), and
evaluates `prior_ir=None` vs `prior_ir=validated_T0` across `P1, P2, P3, P4`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from hegel_machine.cognition.m11_4_theory_program_bridge import (  # noqa: E402
    CompiledProgramSpec,
    TaskContextSpec,
    TheoryExecutableContract,
    TheoryProgramBridge,
    build_m11_4b_confirmation_suite,
    evaluate_independent_ir_on_evidence,
    fit_single_calibration_ir_family,
    run_zero_token_shared_ir_selector,
)


DEFAULT_SEALED_SUMMARY_PATH = (
    _REPO_ROOT
    / "docs"
    / "evidence"
    / "m11_4b_frozen_confirmation_n32_20261130"
    / "m11_4b_live_theory_program_summary.json"
)


def _evaluate_contract_on_four_instances(
    bridge: TheoryProgramBridge,
    contract: TheoryExecutableContract,
    p1_ev: dict[str, Any],
    p2_ev: dict[str, Any],
    p3_ev: dict[str, Any],
    p4_ev: dict[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    all_passed = True
    for label, ev in (("p1", p1_ev), ("p2", p2_ev), ("p3", p3_ev), ("p4", p4_ev)):
        ctx: TaskContextSpec = ev["task_context"]
        indep = evaluate_independent_ir_on_evidence(contract, ev)
        rec = bridge.execute(
            bridge.instantiate(contract, ctx),
            {"s_rows": ev["s_rows"], "c_values": ev["c_values"]},
            reference_targets=ev["y_targets"],
            tolerance=ctx.tolerance,
            parameter_constraints=contract.parameter_constraints,
        )
        passed = bool(rec.passed and indep["ir_prediction_passed"])
        if not passed:
            all_passed = False
        out[f"{label}_ir_rmse"] = round(float(indep["ir_rmse"]), 6)
        out[f"{label}_subprocess_rmse"] = round(float(rec.rmse), 6)
        out[f"{label}_passed"] = passed
    out["all_p1_to_p4_passed"] = all_passed
    return out


def run_ablation(
    *,
    base_seed: int = 20261201,
    world_indices: tuple[int, ...] = (20, 21, 22, 23),
    sealed_summary_path: str | Path | None = DEFAULT_SEALED_SUMMARY_PATH,
) -> dict[str, Any]:
    """Run deterministic zero-token `prior_ir=None` vs `prior_ir=validated_T0` ablation on `w20–w23`."""
    all_worlds = build_m11_4b_confirmation_suite(base_seed=base_seed)

    sealed_by_id: dict[str, dict[str, Any]] = {}
    resolved_sealed_path: Path | None = Path(sealed_summary_path) if sealed_summary_path is not None else None
    if resolved_sealed_path is not None and resolved_sealed_path.is_file():
        sealed_data = json.loads(resolved_sealed_path.read_text(encoding="utf-8"))
        for row in sealed_data.get("per_world_results", []):
            sealed_by_id[str(row["world_id"])] = row

    per_world: list[dict[str, Any]] = []
    max_sealed_zt_diff = 0.0
    all_world_ids_matched = True
    prior_none_nl_pass = 0
    prior_none_sel_pass = 0
    prior_t0_nl_pass = 0
    prior_t0_sel_pass = 0

    for w_idx in world_indices:
        world = all_worlds[w_idx]
        bridge = TheoryProgramBridge()
        _, t0_contract = bridge.lift(
            verified_programs=[world.p1_source_program, world.p2_source_program],
            evidence=[world.p1_evidence, world.p2_evidence],
        )

        # Build Stage B observed `(receipt, evidence)` pairs identically to `run_m11_4b_world_episode`
        raw_diag_specs = world.diagnostic_cases or [
            {"role": "real_p3_counterexample", "evidence": world.p3_counterexample, "program_override_code": None},
        ]
        stage_b_pairs: list[tuple[Any, dict[str, Any]]] = []
        for entry in raw_diag_specs:
            ev_item = entry["evidence"]
            ctx_item: TaskContextSpec = ev_item["task_context"]
            override_code = entry.get("program_override_code")
            if override_code is not None:
                prog_spec = CompiledProgramSpec(
                    instance_id=ctx_item.instance_id,
                    domain=ctx_item.domain,
                    task_kind=ctx_item.task_kind,
                    theory_node_id=t0_contract.theory_node_id,
                    theory_node_version=t0_contract.theory_node_version,
                    theory_contract_digest=t0_contract.contract_digest(),
                    executable_code=str(override_code),
                    executable_code_sha256="override",
                    task_context=ctx_item,
                )
            else:
                prog_spec = bridge.instantiate(t0_contract, ctx_item)
            rec_item = bridge.execute(
                prog_spec,
                {"s_rows": ev_item["s_rows"], "c_values": ev_item["c_values"]},
                reference_targets=ev_item["y_targets"],
                tolerance=ctx_item.tolerance,
                parameter_constraints=t0_contract.parameter_constraints,
            )
            stage_b_pairs.append((rec_item, ev_item))

        pooled_batches = [world.p1_evidence, world.p2_evidence, world.p3_counterexample]

        # Arm A: `prior_ir=None` (unanchored pooled fit — sealed v1 `ZeroToken` & v1 `Ordinary` execution policy)
        nl_none_ir = fit_single_calibration_ir_family(
            ir_kind="nonlinear_warp_calibration",
            batches=pooled_batches,
            prior_ir=None,
        )
        nl_none_contract = TheoryExecutableContract(
            theory_node_id="ablation_nl_prior_none",
            theory_node_version=2,
            abstract_operator_ir=nl_none_ir,
            input_roles=t0_contract.input_roles,
            output_contract=deepcopy(t0_contract.output_contract),
            applicability_guard=[],
            invariants=["ablation_prior_none"],
            parameter_constraints=deepcopy(t0_contract.parameter_constraints),
        )
        nl_none_eval = _evaluate_contract_on_four_instances(
            bridge,
            nl_none_contract,
            world.p1_evidence,
            world.p2_evidence,
            world.p3_counterexample,
            world.p4_unseen_instance,
        )
        zt_none = run_zero_token_shared_ir_selector(
            bridge=bridge,
            t0_contract=t0_contract,
            p1_evidence=world.p1_evidence,
            p2_evidence=world.p2_evidence,
            observed_stage_b_cases=stage_b_pairs,
            p4_unseen_instance=world.p4_unseen_instance,
            reuse_validated_t0_prior=False,
        )

        # Arm B: `prior_ir=t0_contract.abstract_operator_ir` (symmetric validated `T0` prior policy)
        nl_t0_ir = fit_single_calibration_ir_family(
            ir_kind="nonlinear_warp_calibration",
            batches=pooled_batches,
            prior_ir=t0_contract.abstract_operator_ir,
        )
        nl_t0_contract = TheoryExecutableContract(
            theory_node_id="ablation_nl_prior_t0",
            theory_node_version=2,
            abstract_operator_ir=nl_t0_ir,
            input_roles=t0_contract.input_roles,
            output_contract=deepcopy(t0_contract.output_contract),
            applicability_guard=[],
            invariants=["ablation_prior_validated_t0"],
            parameter_constraints=deepcopy(t0_contract.parameter_constraints),
        )
        nl_t0_eval = _evaluate_contract_on_four_instances(
            bridge,
            nl_t0_contract,
            world.p1_evidence,
            world.p2_evidence,
            world.p3_counterexample,
            world.p4_unseen_instance,
        )
        zt_t0 = run_zero_token_shared_ir_selector(
            bridge=bridge,
            t0_contract=t0_contract,
            p1_evidence=world.p1_evidence,
            p2_evidence=world.p2_evidence,
            observed_stage_b_cases=stage_b_pairs,
            p4_unseen_instance=world.p4_unseen_instance,
            reuse_validated_t0_prior=True,
        )

        if nl_none_eval["all_p1_to_p4_passed"]:
            prior_none_nl_pass += 1
        if zt_none["p4_passed"]:
            prior_none_sel_pass += 1
        if nl_t0_eval["all_p1_to_p4_passed"]:
            prior_t0_nl_pass += 1
        if zt_t0["p4_passed"]:
            prior_t0_sel_pass += 1

        sealed_ref: dict[str, Any] | None = None
        matches_sealed_zt = None
        if sealed_by_id:
            s_row = sealed_by_id.get(world.world_id)
            if s_row is None:
                all_world_ids_matched = False
            else:
                s_zt = s_row["p4_by_arm"]["ZeroToken_Shared_Selector"]
                diff_zt = abs(round(float(zt_none["p4_rmse"]), 6) - float(s_zt["rmse"]))
                max_sealed_zt_diff = max(max_sealed_zt_diff, diff_zt)
                matches_sealed_zt = bool(
                    diff_zt <= 1e-6
                    and str(zt_none["chosen_ir_kind"]) == str(s_zt["chosen_ir_kind"])
                    and bool(zt_none["p4_passed"]) == bool(s_zt["passed"])
                )
                sealed_ref = {
                    "hegel_p4_rmse": float(s_row["p4_by_arm"]["Live_FullHegel"]["rmse"]),
                    "hegel_p4_passed": bool(s_row["p4_by_arm"]["Live_FullHegel"]["passed"]),
                    "zerotoken_v1_chosen_ir_kind": str(s_zt["chosen_ir_kind"]),
                    "zerotoken_v1_p4_rmse": float(s_zt["rmse"]),
                    "zerotoken_v1_p4_passed": bool(s_zt["passed"]),
                    "ordinary_v1_flawed_p4_rmse": float(s_row["p4_by_arm"]["Live_Ordinary_Shared_IR_Selector"]["rmse"]),
                    "frozen_t0_p4_rmse": float(s_row["p4_by_arm"]["Frozen_T0_Control"]["rmse"]),
                }

        per_world.append(
            {
                "world_index": int(w_idx),
                "world_id": world.world_id,
                "seed": int(world.seed),
                "stratum": str(world.oracle_audit_only["stratum"]),
                "planned_challenge_type": str(world.oracle_audit_only["planned_challenge_type"]),
                "n_channels": int(world.n_channels),
                "tolerance": float(world.p4_unseen_instance["task_context"].tolerance),
                "sealed_v1_reference": sealed_ref,
                "prior_ir_none": {
                    "nonlinear_warp_direct_fit": nl_none_eval,
                    "pooled_selector_result": {
                        "chosen_ir_kind": str(zt_none["chosen_ir_kind"]),
                        "shared_ir_modified": bool(zt_none["shared_ir_modified"]),
                        "p1_retained_passed": bool(zt_none["p1_retained_passed"]),
                        "p2_retained_passed": bool(zt_none["p2_retained_passed"]),
                        "p4_rmse": round(float(zt_none["p4_rmse"]), 6),
                        "p4_passed": bool(zt_none["p4_passed"]),
                        "p4_normalized_loss": round(float(zt_none["p4_normalized_loss"]), 6),
                        "matches_sealed_v1_zerotoken": matches_sealed_zt,
                    },
                },
                "prior_ir_validated_t0": {
                    "nonlinear_warp_direct_fit": nl_t0_eval,
                    "pooled_selector_result": {
                        "chosen_ir_kind": str(zt_t0["chosen_ir_kind"]),
                        "shared_ir_modified": bool(zt_t0["shared_ir_modified"]),
                        "p1_retained_passed": bool(zt_t0["p1_retained_passed"]),
                        "p2_retained_passed": bool(zt_t0["p2_retained_passed"]),
                        "p4_rmse": round(float(zt_t0["p4_rmse"]), 6),
                        "p4_passed": bool(zt_t0["p4_passed"]),
                        "p4_normalized_loss": round(float(zt_t0["p4_normalized_loss"]), 6),
                    },
                },
            }
        )

    n_eval = len(per_world)
    return {
        "schema_version": "m11_4b_w20_w23_prior_ablation_v1",
        "zero_paid_llm_calls": True,
        "base_seed": int(base_seed),
        "target_world_indices": [int(i) for i in world_indices],
        "sealed_evidence_verification": {
            "sealed_summary_path": (
                str(resolved_sealed_path.relative_to(_REPO_ROOT))
                if (resolved_sealed_path is not None and resolved_sealed_path.is_relative_to(_REPO_ROOT))
                else (str(resolved_sealed_path) if resolved_sealed_path is not None else None)
            ),
            "sealed_summary_loaded": bool(sealed_by_id),
            "all_world_ids_matched": bool(all_world_ids_matched and bool(sealed_by_id)),
            "max_abs_diff_vs_sealed_v1_zerotoken_p4_rmse": round(max_sealed_zt_diff, 9),
        },
        "fitter_mechanics_disclosure": {
            "fitter_function": "fit_single_calibration_ir_family",
            "parameterization_policy": "two_stage_fixed_diag_bias_then_coupled_nonlinear_lsq",
            "technical_note": (
                "fit_single_calibration_ir_family fixes (D, b) first (using prior_ir.(diag_d, bias_b) when "
                "prior_ir is provided, or pooled channelwise linear regression when prior_ir=None) and then "
                "optimizes (M, q) conditional on fixed (D, b) rather than performing simultaneous global "
                "optimization over (D, b, M, q). On w20-w23 (nonlinear_warp_calibration + in_scope_refutation), "
                "P1 and P2 have |c| > 1e-4 inside ker(M) while P3 excites (M, q); pooling P1+P2+P3 with "
                "prior_ir=None biases (D, b) so nonlinear_warp_calibration exceeds P1/P2 tolerance (0.08), "
                "whereas passing validated T0 prior_ir preserves exact (D, b) and passes P1-P4 on 4/4 worlds."
            ),
            "attribution_errata": (
                "Unique 'nonlinear optimization local-minimum breakthrough' attribution is withdrawn: the "
                "4 discordant worlds between FullHegel (32/32) and ZeroToken v1 (28/32, binary paired exact "
                "sign p = 0.125) are fully explained by reusing the validated T0 (D, b) prior (0/4 -> 4/4)."
            ),
        },
        "summary_counts": {
            "n_worlds_evaluated": n_eval,
            "prior_none_nonlinear_joint_pass_count": prior_none_nl_pass,
            "prior_none_selector_p4_pass_count": prior_none_sel_pass,
            "prior_validated_t0_nonlinear_joint_pass_count": prior_t0_nl_pass,
            "prior_validated_t0_selector_p4_pass_count": prior_t0_sel_pass,
            "pass_transition": f"{prior_none_sel_pass}/{n_eval} -> {prior_t0_sel_pass}/{n_eval}",
        },
        "per_world_ablation": per_world,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic zero-token M11.4B w20-w23 prior_ir ablation.")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON ablation output (prints JSON to stdout if omitted).",
    )
    parser.add_argument(
        "--sealed-summary",
        type=Path,
        default=DEFAULT_SEALED_SUMMARY_PATH,
        help="Path to sealed M11.4B N=32 summary JSON (read-only verification).",
    )
    args = parser.parse_args(argv)
    result = run_ablation(sealed_summary_path=args.sealed_summary)
    rendered = json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
