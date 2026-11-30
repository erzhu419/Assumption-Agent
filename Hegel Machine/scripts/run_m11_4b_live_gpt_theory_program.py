#!/usr/bin/env python3
"""M11.4B — OS-Isolated (`bwrap`) Live GPT CLI Bidirectional Theory–Program Runner (`R3-01b/03/07b/08b`).

Closes all Round 3 Track 2 gates:
  1. `R3-01b` (Cost Transaction & Same-Episode Pause/Resume):
     - Pre-registers per-attempt `call_uuid`, parses & persists known `prompt/cached/completion` tokens
       and raw `stdout/stderr/last_message` BEFORE raising on non-zero exit / malformed JSON / missing
       usage (`116 v2` NEVER dropped to `0`!).
     - Raises `InfraExecutionPausedError` (shared with `m11_live_llm_bridge.py`) on CLI/timeout/unknown-usage
       errors so scientific updates pause immediately without silent fallback.
     - Supports `--resume-stage-cache-dir` so resumed runs reuse already-completed stage checkpoints
       without repeating finished calls or duplicating costs.
  2. `R3-03` (Host-Enforced Action Permissions & Unified `TheoryEvidenceAdapter` Contract):
     - Stage B schema explicitly supports `overall_revision_action` in
       `["NoChange", "RepairProgram", "RebindRoles", "ExtendScope", "ReviseSharedTheory"]` and
       `target_case_id: string | null` (never forces choosing a case for shared revision).
     - Host enforces permissions strictly via `bridge.diagnose` + `bridge.revise` (`implementation_error ->
       RepairProgram`, `role_binding_error -> RebindRoles`, `no_error / false_commonality -> NoChange`,
       `Delta_theory = L_IR(T0; D) - L_IR(T1; D) > 0` from independent IR, `N_unauthorized_commit == 0`).
  3. `R3-07b` (Content-Addressed Raw Evidence & Receipt Persistence):
     - Persists complete raw GPT requests/responses (`m11_4b_raw_gpt_interactions.jsonl`) and all hermetic
       program execution receipts (`m11_4b_program_execution_receipts.jsonl`), referenced by SHA-256 in
       the summary JSON and `SHA256SUMS.txt`.
  4. `R3-08b` (`N = 32` Multi-Mechanism Confirmation Suite + Competitive Shared IR Selectors + `Delta_11.4`):
     - Supports `--suite dev_n8` (`base_seed = 8426`) and `--suite confirmation_n32` (`base_seed = 20261201`:
       `8` `coupled_rank1`, `8` `full_linear`, `8` `nonlinear_warp` [`4` `scope_extension` + `4`
       `in_scope_refutation` each], and `8` `negative_control_no_shared_revision` [`3` `impl_bug`,
       `2` `role_binding`, `2` `false_commonality`, `1` `no_error`]), with randomized case count (`1..3`)
       and order.
     - Evaluates all 6 pre-registered arms:
       `Live_FullHegel`, `Live_Ordinary_Shared_IR_Selector` (primary competitive comparator),
       `ZeroToken_Shared_Selector`, `Frozen_T0_Control`, `M10_Local_Program_Patch`, and
       `Wrong_Theory_Same_Param_Control`.
     - Reports primary endpoint `Delta_11.4` over bounded normalized loss `ell_ij = min(10, RMSE_ij / eps_ij)`
       alongside `Delta_propagation`, false-shared-revision rate, historical retention, and full Scope-1 v2 cost.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
import datetime as dt
import hashlib
from itertools import permutations
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hegel_machine.cognition.cost_policy import (  # noqa: E402
    COST_POLICY_VERSION,
    aggregate_call_usages,
    assert_hierarchical_ledger_conservation,
    score_single_call_usage,
)
from hegel_machine.cognition.m11_4_theory_program_bridge import (  # noqa: E402
    CALIBRATION_IR_KINDS,
    M11_4_DIAGNOSIS_CLASSES,
    M11_4_REVISION_ACTIONS,
    CalibrationTheoryIR,
    CalibrationWorldBundle,
    CompiledProgramSpec,
    ProgramExecutionReceipt,
    TaskContextSpec,
    TheoryExecutableContract,
    TheoryProgramBridge,
    build_m11_4_calibration_world,
    build_m11_4b_confirmation_suite,
    compute_normalized_instance_loss,
    evaluate_independent_ir_on_evidence,
    evaluate_task_operator_numpy,
    fit_single_calibration_ir_family,
    invert_task_outputs_to_z_checked,
    run_m10_local_program_repair_baseline,
    run_wrong_theory_same_param_control,
    run_zero_token_shared_ir_selector,
)
from hegel_machine.cognition.m11_contracts import canonical_json_hash  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    compute_scope1_v2_cost_units,
)
from hegel_machine.cognition.m11_os_isolation import (  # noqa: E402
    DEFAULT_BWRAP_BIN,
    BwrapCodexIsolationWrapper,
    probe_bwrap_capabilities,
    run_python_in_bwrap_sandbox,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402


def _bwrap_available() -> bool:
    cand = os.environ.get("HEGEL_BWRAP_BIN") or DEFAULT_BWRAP_BIN
    return bool(shutil.which(cand) or Path(cand).is_file())


M11_4A_DEV_BASE_SEED = 20261129
M11_4A_DEV_N_WORLDS = 8
M11_4B_DEV_BASE_SEED = 8426
M11_4B_DEV_N_WORLDS = 8
M11_4B_CONFIRMATION_BASE_SEED = 20261201
M11_4B_CONFIRMATION_N_WORLDS = 32

M11_4B_ARMS: tuple[str, ...] = (
    "Live_FullHegel",
    "Live_Ordinary_Shared_IR_Selector",
    "ZeroToken_Shared_Selector",
    "Frozen_T0_Control",
    "M10_Local_Program_Patch",
    "Wrong_Theory_Same_Param_Control",
)

_SCRUBBED_ENV_PREFIXES: tuple[str, ...] = ("RUOLI_", "GPT5_")
_SCRUBBED_ENV_EXACT: frozenset[str] = frozenset(
    {
        "OPENAI_BASE_URL",
        "OPENAI_API_BASE",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "GIT_DIR",
        "GIT_WORK_TREE",
    }
)

_DISABLED_CODEX_FEATURES: tuple[str, ...] = (
    "code_mode",
    "code_mode_host",
    "shell_tool",
    "unified_exec",
    "apps",
    "browser_use",
    "computer_use",
    "skill_search",
    "view_image",
    "sleep_tool",
    "tool_suggest",
)

_EXPECTED_SANDBOX_FILES: frozenset[str] = frozenset(
    {"public_program_traces.json", "output_schema.json", "instructions.txt"}
)


@dataclass
class AttemptCallReceipt:
    """Authoritative per-attempt LLM call receipt (`call_count = 1`, unique `call_uuid`)."""

    call_seq: int
    call_uuid: str
    run_id: str
    arm: str
    world_id: str
    stage: str
    attempt_index: int
    sandbox_dir_digest: str
    bwrap_isolated: bool
    model: str
    reasoning_effort: str
    status: str  # "ok" | "timeout" | "cli_error" | "malformed_json" | "missing_usage" | "exception"
    usage_known: bool = True
    usage_unknown_attempt_count: int = 0
    prompt_tokens: int = 0
    uncached_prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    proxy_v1_u_025c_1o: int = 0
    proxy_v2_u_010c_4o: int = 0
    scope1_v2_cost_units: float = 0.0
    wall_ms: float = 0.0
    request_sha256: str = ""
    response_sha256: str = ""
    raw_interaction_sha256: str = ""
    error_message: str = ""
    started_at_utc: str = ""
    ended_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cost_policy_version": COST_POLICY_VERSION,
            "call_count": 1,
            "call_seq": self.call_seq,
            "call_uuid": self.call_uuid,
            "attempt_uuid": self.call_uuid,
            "known_usage": (
                {
                    "prompt_tokens": self.prompt_tokens,
                    "cached_tokens": self.cached_tokens,
                    "completion_tokens": self.completion_tokens,
                    "proxy_v2_u_010c_4o": self.proxy_v2_u_010c_4o,
                    "scope1_v2_cost_units": self.scope1_v2_cost_units,
                }
                if self.usage_known
                else None
            ),
            "run_id": self.run_id,
            "arm": self.arm,
            "world_id": self.world_id,
            "stage": self.stage,
            "attempt_index": self.attempt_index,
            "sandbox_dir_digest": self.sandbox_dir_digest,
            "bwrap_isolated": self.bwrap_isolated,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "status": self.status,
            "usage_known": self.usage_known,
            "usage_unknown_attempt_count": self.usage_unknown_attempt_count,
            "prompt_tokens": self.prompt_tokens,
            "uncached_prompt_tokens": self.uncached_prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "proxy_v1_u_025c_1o": self.proxy_v1_u_025c_1o,
            "proxy_v2_u_010c_4o": self.proxy_v2_u_010c_4o,
            "scope1_v2_cost_units": self.scope1_v2_cost_units,
            "wall_ms": round(self.wall_ms, 2),
            "request_sha256": self.request_sha256,
            "response_sha256": self.response_sha256,
            "raw_interaction_sha256": self.raw_interaction_sha256,
            "error_message": self.error_message,
            "started_at_utc": self.started_at_utc,
            "ended_at_utc": self.ended_at_utc,
        }


# ============================================================================
# 1. Hermetic `bwrap --unshare-net` Subclass of `TheoryProgramBridge`
# ============================================================================


class BwrapHermeticTheoryProgramBridge(TheoryProgramBridge):
    """Subclasses `TheoryProgramBridge` so `execute()` runs inside `bwrap` (`--unshare-net --tmpfs /home`)."""

    def __init__(self, *, lambda_ir_mdl: float = 0.015, use_bwrap: bool | None = None) -> None:
        super().__init__(lambda_ir_mdl=lambda_ir_mdl)
        self.use_bwrap = _bwrap_available() if use_bwrap is None else bool(use_bwrap)

    def execute(
        self,
        program_spec: CompiledProgramSpec,
        public_inputs: dict[str, Any],
        *,
        reference_targets: Any | None = None,
        tolerance: float | None = None,
        timeout_sec: float = 5.0,
        parameter_constraints: dict[str, Any] | None = None,
    ) -> ProgramExecutionReceipt:
        if not self.use_bwrap:
            return super().execute(
                program_spec,
                public_inputs,
                reference_targets=reference_targets,
                tolerance=tolerance,
                timeout_sec=timeout_sec,
                parameter_constraints=parameter_constraints,
            )

        t0 = time.perf_counter()
        eff_tol = float(tolerance if tolerance is not None else program_spec.task_context.tolerance)
        s_rows = [list(map(float, r)) for r in public_inputs["s_rows"]]
        c_values = [float(v) for v in public_inputs["c_values"]]
        stdin_payload = json.dumps({"s_rows": s_rows, "c_values": c_values})

        exit_code = -1
        timed_out = False
        stderr_str = ""
        stdout_str = ""

        try:
            proc = run_python_in_bwrap_sandbox(
                program_spec.executable_code,
                stdin_payload,
                timeout_sec=timeout_sec,
            )
            exit_code = int(proc.returncode)
            stderr_str = (proc.stderr or "").strip()
            stdout_str = proc.stdout or ""
        except subprocess.TimeoutExpired:
            timed_out = True
            stderr_str = f"TimeoutExpired after {timeout_sec}s"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._finalize_execution_receipt(
            program_spec=program_spec,
            stdin_payload=stdin_payload,
            exit_code=exit_code,
            timed_out=timed_out,
            stderr_str=stderr_str,
            stdout_str=stdout_str,
            reference_targets=reference_targets,
            eff_tol=eff_tol,
            elapsed_ms=elapsed_ms,
            parameter_constraints=parameter_constraints,
        )


# ============================================================================
# 2. Structured-Output Schemas & Equal-Information Public Diagnostics
# ============================================================================


def build_stage_a_lift_json_schema() -> dict[str, Any]:
    """Strict JSON Schema for Stage A (`lift_t0`)."""
    ir_enum = list(CALIBRATION_IR_KINDS)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "proposed_t0_ir_kind",
            "candidate_t0_ir_ranking",
            "applicability_guard_max_abs_c",
            "scientific_rationale",
        ],
        "properties": {
            "proposed_t0_ir_kind": {"type": "string", "enum": ir_enum},
            "candidate_t0_ir_ranking": {
                "type": "array",
                "items": {"type": "string", "enum": ir_enum},
            },
            "applicability_guard_max_abs_c": {"type": "number"},
            "scientific_rationale": {"type": "string"},
        },
    }


def build_stage_b_hegel_json_schema(case_ids: list[str]) -> dict[str, Any]:
    """Strict JSON Schema for `Live_FullHegel` Stage B (`R3-03`: allows `NoChange` & `target_case_id: null`)."""
    ir_enum = list(CALIBRATION_IR_KINDS)
    diag_enum = list(M11_4_DIAGNOSIS_CLASSES)
    act_enum = list(M11_4_REVISION_ACTIONS)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "case_diagnoses",
            "overall_revision_action",
            "target_case_id",
            "proposed_t1_ir_candidates",
            "scientific_rationale",
        ],
        "properties": {
            "case_diagnoses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "case_id",
                        "failure_class",
                        "recommended_case_action",
                        "mutate_shared_theory",
                        "reject_false_unification",
                        "rationale",
                    ],
                    "properties": {
                        "case_id": {"type": "string", "enum": list(case_ids)},
                        "failure_class": {"type": "string", "enum": diag_enum},
                        "recommended_case_action": {"type": "string", "enum": act_enum},
                        "mutate_shared_theory": {"type": "boolean"},
                        "reject_false_unification": {"type": "boolean"},
                        "rationale": {"type": "string"},
                    },
                },
            },
            "overall_revision_action": {"type": "string", "enum": act_enum},
            "target_case_id": {
                "anyOf": [
                    {"type": "string", "enum": list(case_ids)},
                    {"type": "null"},
                ]
            },
            "proposed_t1_ir_candidates": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["ir_kind", "rationale"],
                    "properties": {
                        "ir_kind": {"type": "string", "enum": ir_enum},
                        "rationale": {"type": "string"},
                    },
                },
            },
            "scientific_rationale": {"type": "string"},
        },
    }


def build_stage_b_ordinary_selector_json_schema(case_ids: list[str]) -> dict[str, Any]:
    """Strict JSON Schema for `Live_Ordinary_Shared_IR_Selector` (`R3-08b` primary competitive baseline)."""
    ir_enum = list(CALIBRATION_IR_KINDS)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "update_shared_model",
            "included_batch_case_ids",
            "selected_ir_kind",
            "fallback_ir_kinds",
            "scientific_rationale",
        ],
        "properties": {
            "update_shared_model": {"type": "boolean"},
            "included_batch_case_ids": {
                "type": "array",
                "items": {"type": "string", "enum": list(case_ids)},
            },
            "selected_ir_kind": {"type": "string", "enum": ir_enum},
            "fallback_ir_kinds": {
                "type": "array",
                "items": {"type": "string", "enum": ir_enum},
            },
            "scientific_rationale": {"type": "string"},
        },
    }


def _describe_ir_catalog(k: int) -> list[dict[str, Any]]:
    dummy_d = tuple(1.0 for _ in range(k))
    dummy_b = tuple(0.0 for _ in range(k))
    dummy_u = tuple(1.0 / math.sqrt(k) for _ in range(k))
    dummy_m = tuple(tuple(0.0 for _ in range(k)) for _ in range(k))
    catalog = [
        CalibrationTheoryIR("diagonal_calibration", k, dummy_d, dummy_b),
        CalibrationTheoryIR("coupled_rank1_calibration", k, dummy_d, dummy_b, gamma=0.5, u_vec=dummy_u, v_vec=dummy_u),
        CalibrationTheoryIR("full_linear_calibration", k, dummy_d, dummy_b, full_matrix_m=dummy_m),
        CalibrationTheoryIR("nonlinear_warp_calibration", k, dummy_d, dummy_b, full_matrix_m=dummy_m, quad_warp_q=dummy_b),
    ]
    formulas = {
        "diagonal_calibration": "s - b = diag(d) @ z   (independent per-channel gain+bias)",
        "coupled_rank1_calibration": "s - b = (diag(d) + gamma * c * outer(u, v)) @ z   (rank-1 coupled Jacobian; 4K - 1 params)",
        "full_linear_calibration": "s - b = (diag(d) + c * M) @ z   (higher-rank KxK linear coupling matrix M; 2K + K^2 params)",
        "nonlinear_warp_calibration": "z = solve(diag(d) + c * M, s - b) + c^2 * q * (s - b)^2   (linear coupling + quadratic sensor warp; 3K + K^2 params)",
    }
    return [
        {
            "ir_kind": ir.ir_kind,
            "formula": formulas[ir.ir_kind],
            "parameter_count": ir.parameter_count(),
            "complexity_surrogate": round(ir.complexity_surrogate(), 4),
        }
        for ir in catalog
    ]


def build_stage_a_public_traces(
    p1_rec: ProgramExecutionReceipt,
    p2_rec: ProgramExecutionReceipt,
    ev_p1: dict[str, Any],
    ev_p2: dict[str, Any],
    *,
    lambda_ir_mdl: float = 0.015,
) -> dict[str, Any]:
    """Build strictly zero-leakage Stage A (`lift_t0`) public execution trace summary from `P1, P2`."""
    k = int(ev_p1["task_context"].n_channels)
    traces: list[dict[str, Any]] = []

    # Equal-information Stage A joint fit preview across the 4 IR families on `P1 + P2` ONLY
    p12_fit_batches = [
        {"task_context": ev_p1["task_context"], "s_rows": ev_p1["s_rows"], "c_values": ev_p1["c_values"], "y_targets": p1_rec.task_outputs},
        {"task_context": ev_p2["task_context"], "s_rows": ev_p2["s_rows"], "c_values": ev_p2["c_values"], "y_targets": p2_rec.task_outputs},
    ]
    p12_family_preview: dict[str, Any] = {}
    for ir_kind in CALIBRATION_IR_KINDS:
        cand = fit_single_calibration_ir_family(ir_kind=ir_kind, batches=p12_fit_batches, prior_ir=None)
        pc = TheoryExecutableContract(
            theory_node_id="p12_prev",
            theory_node_version=1,
            abstract_operator_ir=cand,
            input_roles=ev_p1["task_context"].channel_names,
            output_contract={},
            applicability_guard=[],
            invariants=[],
            parameter_constraints={"min_abs_diag_d": 0.05, "max_cond_number": 100.0, "min_singular_value": 1e-4},
        )
        r1 = float(evaluate_independent_ir_on_evidence(pc, p12_fit_batches[0])["ir_rmse"])
        r2 = float(evaluate_independent_ir_on_evidence(pc, p12_fit_batches[1])["ir_rmse"])
        p12_family_preview[ir_kind] = {
            "program_A_rmse": round(r1, 6),
            "program_B_rmse": round(r2, 6),
            "complexity_surrogate": round(cand.complexity_surrogate(), 4),
            "objective_score": round(
                0.5 * (r1 / ev_p1["task_context"].tolerance + r2 / ev_p2["task_context"].tolerance)
                + lambda_ir_mdl * cand.complexity_surrogate(),
                6,
            ),
        }

    for label, rec, ev in (("verified_program_A", p1_rec, ev_p1), ("verified_program_B", p2_rec, ev_p2)):
        ctx: TaskContextSpec = ev["task_context"]
        s_mat = np.asarray(ev["s_rows"], dtype=float)
        c_arr = np.asarray(ev["c_values"], dtype=float).reshape(-1)
        y_out = np.asarray(rec.task_outputs, dtype=float)
        traces.append(
            {
                "program_label": label,
                "task_kind": ctx.task_kind,
                "tolerance": float(ctx.tolerance),
                "n_rows": int(s_mat.shape[0]),
                "c_values_summary": {
                    "min_c": round(float(np.min(c_arr)), 6),
                    "max_c": round(float(np.max(c_arr)), 6),
                    "max_abs_c": round(float(np.max(np.abs(c_arr))), 6),
                    "mean_abs_c": round(float(np.mean(np.abs(c_arr))), 6),
                },
                "sample_rows": [
                    {
                        "s": [round(float(x), 5) for x in s_mat[idx]],
                        "c": round(float(c_arr[idx]), 5),
                        "task_output": [round(float(x), 5) for x in y_out[idx]],
                    }
                    for idx in range(min(6, s_mat.shape[0]))
                ],
            }
        )

    return {
        "stage": "lift_t0",
        "n_channels": k,
        "lambda_ir_mdl": lambda_ir_mdl,
        "ir_catalog": _describe_ir_catalog(k),
        "p1_p2_family_fit_preview": p12_family_preview,
        "verified_program_traces": traces,
    }


def _compute_public_case_diagnostics(
    *,
    case_id: str,
    t0_contract: TheoryExecutableContract,
    p1_ev: dict[str, Any],
    p2_ev: dict[str, Any],
    exec_receipt: ProgramExecutionReceipt,
    case_ev: dict[str, Any],
    lambda_ir_mdl: float = 0.015,
) -> dict[str, Any]:
    """Compute equal-information public diagnostics for one anonymized Stage B trace case (`R3-03`, `R3-08b`)."""
    ctx: TaskContextSpec = case_ev["task_context"]
    k = ctx.n_channels
    s_arr = np.asarray(case_ev["s_rows"], dtype=float)
    c_arr = np.asarray(case_ev["c_values"], dtype=float).reshape(-1)
    y_true = np.asarray(case_ev["y_targets"], dtype=float)
    y_prog = np.asarray(exec_receipt.task_outputs, dtype=float)

    t0_eval = evaluate_independent_ir_on_evidence(t0_contract, case_ev)
    ir0_rmse = float(t0_eval["ir_rmse"])
    y_ir0 = np.asarray(t0_eval["y_ir"], dtype=float)
    prog_vs_ir0_rmse = (
        float(np.sqrt(np.mean((y_prog - y_ir0) ** 2)))
        if (exec_receipt.execution_ok and y_prog.shape == y_ir0.shape)
        else float("inf")
    )

    best_perm_rmse = float("inf")
    any_perm_passed = False
    active_roles = ctx.role_binding if ctx.role_binding is not None else t0_contract.input_roles
    if 2 <= k <= 5:
        for perm in permutations(ctx.channel_names):
            if perm == active_roles:
                continue
            pe = evaluate_independent_ir_on_evidence(t0_contract, case_ev, role_override=perm)
            pe_rmse = float(pe["ir_rmse"])
            if pe["feasible"] and pe["numerical_constraints_ok"] and math.isfinite(pe_rmse):
                if pe_rmse < best_perm_rmse:
                    best_perm_rmse = pe_rmse
                if pe["ir_prediction_passed"]:
                    any_perm_passed = True
        perm_check_status = "PERMUTATION_MATCH" if any_perm_passed else "TESTED_NO_MATCH"
    else:
        perm_check_status = "NOT_EVALUATED"

    row_err = np.sqrt(np.mean((y_true - y_ir0) ** 2, axis=1)) if np.all(np.isfinite(y_ir0)) else np.full(y_true.shape[0], np.inf)
    in_scope_frac = float(np.mean(row_err <= ctx.tolerance))
    tail_ratio = float(np.max(row_err) / max(float(np.median(row_err)), 1e-9)) if np.all(np.isfinite(row_err)) else 0.0

    # Joint `P1 + P2 + case` fit preview across all 4 IR families (identical public information & symmetric
    # validated-`T0` `prior_ir` policy for ALL arms — `C4` closure!).
    joint_family_preview: dict[str, dict[str, Any]] = {}
    for ir_kind in CALIBRATION_IR_KINDS:
        use_t0_prior = ir_kind != "diagonal_calibration"
        cand_ir = fit_single_calibration_ir_family(
            ir_kind=ir_kind,
            batches=[p1_ev, p2_ev, case_ev],
            prior_ir=t0_contract.abstract_operator_ir if use_t0_prior else None,
        )
        probe_c = TheoryExecutableContract(
            theory_node_id="joint_prev",
            theory_node_version=1,
            abstract_operator_ir=cand_ir,
            input_roles=t0_contract.input_roles,
            output_contract=t0_contract.output_contract,
            applicability_guard=[],
            invariants=[],
            parameter_constraints=t0_contract.parameter_constraints,
        )
        ev_c = evaluate_independent_ir_on_evidence(probe_c, case_ev)
        ev_1 = evaluate_independent_ir_on_evidence(probe_c, p1_ev)
        ev_2 = evaluate_independent_ir_on_evidence(probe_c, p2_ev)
        h_max_rmse = max(float(ev_1["ir_rmse"]), float(ev_2["ir_rmse"]))
        c_rmse = float(ev_c["ir_rmse"])
        comp = cand_ir.complexity_surrogate()
        h_ratio = 0.5 * (
            float(ev_1["ir_rmse"]) / p1_ev["task_context"].tolerance
            + float(ev_2["ir_rmse"]) / p2_ev["task_context"].tolerance
        )
        joint_family_preview[ir_kind] = {
            "case_ir_rmse": float(c_rmse) if math.isfinite(c_rmse) else None,
            "historical_p1_p2_max_rmse": float(h_max_rmse) if math.isfinite(h_max_rmse) else None,
            "both_historical_and_case_within_tolerance": bool(
                ev_c["ir_prediction_passed"] and ev_1["ir_prediction_passed"] and ev_2["ir_prediction_passed"]
            ),
            "fitter_prior_policy": (
                "fixed_validated_t0_diag_bias_then_coupled_lsq"
                if use_t0_prior
                else "joint_diag_bias_lsq"
            ),
            "complexity_surrogate": round(comp, 4),
            "mdl_objective_score": round(h_ratio + c_rmse / ctx.tolerance + lambda_ir_mdl * comp, 6),
        }

    # Coupled linear SVD spectrum preview when interior inversion is supported and |c| > 0
    sing_vals_list: list[float] = []
    inv_check = invert_task_outputs_to_z_checked(ctx.task_kind, y_true, ctx.public_task_params)
    if inv_check["status"] == "ok" and inv_check["z_emp"] is not None and float(np.mean(np.abs(c_arr))) > 1e-3:
        z_emp = np.asarray(inv_check["z_emp"], dtype=float)
        d0 = np.asarray(t0_contract.abstract_operator_ir.diag_d, dtype=float)
        b0 = np.asarray(t0_contract.abstract_operator_ir.bias_b, dtype=float)
        r_sensor = (s_arr - b0[None, :]) - z_emp * d0[None, :]
        m_est = np.linalg.lstsq(z_emp * c_arr[:, None], r_sensor, rcond=None)[0].T
        s_svd = np.linalg.svd(m_est, compute_uv=False)
        sing_vals_list = [round(float(v), 6) for v in s_svd]

    return {
        "case_id": case_id,
        "task_kind": ctx.task_kind,
        "tolerance": float(ctx.tolerance),
        "c_values_summary": {
            "min_c": round(float(np.min(c_arr)), 6),
            "max_c": round(float(np.max(c_arr)), 6),
            "max_abs_c": round(float(np.max(np.abs(c_arr))), 6),
            "mean_abs_c": round(float(np.mean(np.abs(c_arr))), 6),
        },
        "executed_program_trace": {
            "exit_code": int(exec_receipt.exit_code),
            "timed_out": bool(exec_receipt.timed_out),
            "execution_ok": bool(exec_receipt.execution_ok),
            "in_t0_guard_scope": bool(exec_receipt.in_scope),
            "numerical_constraints_ok": bool(exec_receipt.numerical_constraints_ok),
            "max_cond_number_2": round(float(exec_receipt.max_cond_number), 6) if math.isfinite(exec_receipt.max_cond_number) else None,
            "program_rmse_vs_target": round(float(exec_receipt.rmse), 6) if math.isfinite(exec_receipt.rmse) else None,
            "passed": bool(exec_receipt.passed),
        },
        "independent_t0_ir_diagnostics": {
            "in_t0_guard_scope": bool(t0_eval["in_scope"]),
            "t0_ir_prediction_passed": bool(t0_eval["ir_prediction_passed"]),
            "t0_ir_rmse_vs_target": round(ir0_rmse, 6) if math.isfinite(ir0_rmse) else None,
            "program_vs_t0_ir_output_discrepancy_rmse": round(prog_vs_ir0_rmse, 6) if math.isfinite(prog_vs_ir0_rmse) else None,
            "channel_permutation_check_status": perm_check_status,
            "best_channel_permutation_rmse": round(best_perm_rmse, 6) if math.isfinite(best_perm_rmse) else None,
            "in_scope_row_pass_fraction": round(in_scope_frac, 4),
            "tail_spike_max_over_median": round(tail_ratio, 4),
            "coupled_jacobian_singular_values": sing_vals_list,
        },
        "joint_p1_p2_plus_case_ir_family_preview": joint_family_preview,
        "sample_rows": [
            {
                "s": [round(float(x), 5) for x in s_arr[idx]],
                "c": round(float(c_arr[idx]), 5),
                "program_output": [round(float(x), 5) for x in y_prog[idx]] if idx < len(y_prog) else [],
                "t0_ir_output": [round(float(x), 5) for x in y_ir0[idx]],
                "y_target": [round(float(x), 5) for x in y_true[idx]],
            }
            for idx in range(min(6, s_arr.shape[0]))
        ],
    }


compute_stage_b_public_diagnostics = _compute_public_case_diagnostics


def verify_m11_4b_sandbox_zero_leakage(
    sandbox_dir: Path,
    world: CalibrationWorldBundle,
    *,
    extra_canary_strings: tuple[str, ...] = (),
) -> None:
    """Fail-closed audit verifying ONLY allowlisted files & ZERO oracle / `P4` / repo / role strings exist."""
    present = {p.name for p in sandbox_dir.iterdir()}
    if present != _EXPECTED_SANDBOX_FILES:
        raise AssertionError(
            f"Sandbox allowlist violation in {sandbox_dir}: expected {_EXPECTED_SANDBOX_FILES}, got {present}"
        )

    p4_first_val = f"{float(world.p4_unseen_instance['s_rows'][0][0]):.5f}"
    forbidden_substrings = [
        "/home/erzhu419/mine_code",
        "Asumption Agent",
        "oracle_audit_only",
        "planned_challenge_type",
        "requires_shared_theory_revision",
        "real_p3_counterexample",
        "impl_bug_control",
        "role_binding_control",
        "false_commonality_control",
        "no_error_control",
        "p4_unseen",
        "p_buggy",
        "p_false",
        "def calibrate_row",
        p4_first_val,
        *extra_canary_strings,
    ]
    if "true_gamma" in world.oracle_audit_only:
        forbidden_substrings.append(repr(float(world.oracle_audit_only["true_gamma"])))

    for fname in _EXPECTED_SANDBOX_FILES:
        txt = (sandbox_dir / fname).read_text(encoding="utf-8")
        for bad in forbidden_substrings:
            if bad and bad in txt:
                raise AssertionError(f"Zero-leakage breach in {fname}: forbidden token {bad!r} detected!")


# ============================================================================
# 3. Prompts, Mock Proposers & `BwrapLiveGPTTheoryProgramProposer` (`R3-01b/07b`)
# ============================================================================


def _stage_a_instructions() -> str:
    return (
        "You are an isolated mathematical theory synthesis proposer (`M11.4B` Stage A: Lift).\n"
        "You operate inside an OS-level `bwrap` read-only sandbox containing ONLY `public_program_traces.json`.\n\n"
        "TASK:\n"
        "Inspect `verified_program_traces` (`verified_program_A` and `verified_program_B`) and\n"
        "`p1_p2_family_fit_preview`. Select `proposed_t0_ir_kind` with minimum `objective_score`\n"
        "(balancing fit within `tolerance` and `complexity_surrogate`).\n"
        "Set `applicability_guard_max_abs_c` conservatively around the observed `max_abs_c` domain on `P1, P2`\n"
        "(e.g., `max(0.05, 1.15 * max_observed_abs_c + 0.02)`).\n"
        "Return strict JSON matching `output_schema.json`."
    )


def _stage_b_hegel_instructions() -> str:
    return (
        "You are an isolated dialectical theory diagnosis & revision proposer (`M11.4B` Stage B: `FullHegel`).\n"
        "You operate inside an OS-level `bwrap` read-only sandbox containing ONLY `public_program_traces.json`.\n\n"
        "CRITICAL RULES:\n"
        "1. Do NOT assume a shared-theory revision is required! Between 0 and 1 cases may warrant shared-theory\n"
        "   revision; in negative-control worlds, ZERO cases warrant modifying `T0`!\n"
        "2. Diagnose EVERY case in `diagnostic_trace_cases`:\n"
        "   - `no_error` (`recommended_case_action: \"NoChange\"`, `mutate_shared_theory: false`): when\n"
        "     `executed_program_trace.passed == true` AND `t0_ir_prediction_passed == true`.\n"
        "   - `implementation_error` (`recommended_case_action: \"RepairProgram\"`, `mutate_shared_theory: false`):\n"
        "     when `t0_ir_prediction_passed == true`, whereas the executed program failed or\n"
        "     `program_vs_t0_ir_output_discrepancy_rmse > tolerance`!\n"
        "   - `role_binding_error` (`recommended_case_action: \"RebindRoles\"`, `mutate_shared_theory: false`):\n"
        "     when `t0_ir_prediction_passed == false`, yet `channel_permutation_check_status == \"PERMUTATION_MATCH\"`\n"
        "     (`best_channel_permutation_rmse <= tolerance`)!\n"
        "   - `false_commonality` (`recommended_case_action: \"NoChange\"`, `mutate_shared_theory: false`,\n"
        "     `reject_false_unification: true`): when NO family in `joint_p1_p2_plus_case_ir_family_preview` has\n"
        "     `both_historical_and_case_within_tolerance == true`!\n"
        "   - `scope_extension` (`recommended_case_action: \"ExtendScope\"`, `mutate_shared_theory: true`):\n"
        "     when `in_t0_guard_scope == false`, `t0_ir_prediction_passed == false`, not a binding error, AND at\n"
        "     least one IR family in `joint_p1_p2_plus_case_ir_family_preview` satisfies\n"
        "     `both_historical_and_case_within_tolerance == true`!\n"
        "   - `in_scope_refutation` (`recommended_case_action: \"ReviseSharedTheory\"`, `mutate_shared_theory: true`):\n"
        "     when `in_t0_guard_scope == true`, `t0_ir_prediction_passed == false`, not a binding error, AND at\n"
        "     least one IR family in `joint_p1_p2_plus_case_ir_family_preview` satisfies\n"
        "     `both_historical_and_case_within_tolerance == true`!\n"
        "3. If NO case has `mutate_shared_theory == true`, set `target_case_id: null`, `proposed_t1_ir_candidates: []`,\n"
        "   and set `overall_revision_action` to `\"RepairProgram\"` (if any impl error), `\"RebindRoles\"` (if any\n"
        "   binding error), or `\"NoChange\"`!\n"
        "4. If a genuine `scope_extension` or `in_scope_refutation` case exists, set `target_case_id` to that\n"
        "   case, set `overall_revision_action` accordingly, and rank `proposed_t1_ir_candidates` by lowest\n"
        "   `mdl_objective_score` among families with `both_historical_and_case_within_tolerance == true`!\n"
        "Return strict JSON matching `output_schema.json`."
    )


def _stage_b_ordinary_selector_instructions() -> str:
    return (
        "You are a strong ordinary shared calibration model selector (`M11.4B` Baseline: `Ordinary_Shared_IR_Selector`).\n"
        "You operate inside an OS-level `bwrap` read-only sandbox containing ONLY `public_program_traces.json`.\n\n"
        "TASK:\n"
        "Inspect `diagnostic_trace_cases`, `independent_t0_ir_diagnostics`, and `joint_p1_p2_plus_case_ir_family_preview`.\n"
        "- Include ONLY trace cases in `included_batch_case_ids` where `t0_ir_prediction_passed == false`, NOT a pure\n"
        "  channel-permutation artifact (`channel_permutation_check_status == \"TESTED_NO_MATCH\"` and\n"
        "  `best_channel_permutation_rmse > tolerance`; NEVER treat `null` / `\"NOT_EVALUATED\"` as evidence of no match!),\n"
        "  AND at least one IR family in `joint_p1_p2_plus_case_ir_family_preview` has\n"
        "  `both_historical_and_case_within_tolerance == true`!\n"
        "- If `included_batch_case_ids` is empty, set `update_shared_model: false` and keep `active_t0_summary.ir_kind`.\n"
        "- Otherwise set `update_shared_model: true` and pick `selected_ir_kind` minimizing `mdl_objective_score`\n"
        "  among families with `both_historical_and_case_within_tolerance == true`.\n"
        "Return strict JSON matching `output_schema.json`."
    )


def default_mock_proposer_fn(sandbox_dir: Path, public_traces: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-token mock proposer operating strictly on `public_program_traces.json`."""
    assert {p.name for p in sandbox_dir.iterdir()} == _EXPECTED_SANDBOX_FILES
    stage = public_traces["stage"]

    if stage == "lift_t0":
        max_c = max(
            float(t["c_values_summary"]["max_abs_c"]) for t in public_traces["verified_program_traces"]
        )
        guard_c = round(max(0.05, 1.15 * max_c + 0.02), 4)
        ranked = sorted(
            CALIBRATION_IR_KINDS,
            key=lambda k_name: float(public_traces["p1_p2_family_fit_preview"][k_name]["objective_score"]),
        )
        return {
            "proposed_t0_ir_kind": ranked[0],
            "candidate_t0_ir_ranking": list(ranked[:2]),
            "applicability_guard_max_abs_c": guard_c,
            "scientific_rationale": "Selected minimum complexity-penalized IR explaining verified P1 and P2 traces.",
        }

    if stage == "diagnose_and_revise_t1":
        diagnoses: list[dict[str, Any]] = []
        target_cid: str | None = None
        target_action = "NoChange"
        candidates: list[dict[str, str]] = []
        saw_repair = False
        saw_rebind = False

        for item in public_traces["diagnostic_trace_cases"]:
            cid = str(item["case_id"])
            tol = float(item["tolerance"])
            exec_tr = item["executed_program_trace"]
            indep = item["independent_t0_ir_diagnostics"]
            fam_prev = item["joint_p1_p2_plus_case_ir_family_preview"]

            feasible_fams = [
                fk for fk in CALIBRATION_IR_KINDS if fam_prev[fk]["both_historical_and_case_within_tolerance"]
            ]
            feasible_fams.sort(key=lambda fk: float(fam_prev[fk]["mdl_objective_score"]))

            if indep["t0_ir_prediction_passed"] and indep["in_t0_guard_scope"] and exec_tr["passed"]:
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "no_error",
                        "recommended_case_action": "NoChange",
                        "mutate_shared_theory": False,
                        "reject_false_unification": False,
                        "rationale": "Both independent T0 IR and compiled program pass in scope.",
                    }
                )
            elif indep["t0_ir_prediction_passed"] and (
                not exec_tr["execution_ok"]
                or (indep["program_vs_t0_ir_output_discrepancy_rmse"] or 999.0) > tol
            ):
                saw_repair = True
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "implementation_error",
                        "recommended_case_action": "RepairProgram",
                        "mutate_shared_theory": False,
                        "reject_false_unification": False,
                        "rationale": "Independent T0 IR passes while compiled program wrapper diverges.",
                    }
                )
            elif (
                indep.get("channel_permutation_check_status") == "PERMUTATION_MATCH"
                and indep["best_channel_permutation_rmse"] is not None
                and float(indep["best_channel_permutation_rmse"]) <= tol
            ):
                saw_rebind = True
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "role_binding_error",
                        "recommended_case_action": "RebindRoles",
                        "mutate_shared_theory": False,
                        "reject_false_unification": False,
                        "rationale": "Channel role permutation under unchanged T0 IR satisfies tolerance.",
                    }
                )
            elif not feasible_fams:
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "false_commonality",
                        "recommended_case_action": "NoChange",
                        "mutate_shared_theory": False,
                        "reject_false_unification": True,
                        "rationale": "No shared calibration IR reconciles this batch with P1 and P2.",
                    }
                )
            else:
                in_sc = bool(indep["in_t0_guard_scope"])
                f_cls = "in_scope_refutation" if in_sc else "scope_extension"
                c_act = "ReviseSharedTheory" if in_sc else "ExtendScope"
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": f_cls,
                        "recommended_case_action": c_act,
                        "mutate_shared_theory": True,
                        "reject_false_unification": False,
                        "rationale": f"Genuine {f_cls} resolved by {feasible_fams[0]}.",
                    }
                )
                if target_cid is None:
                    target_cid = cid
                    target_action = c_act
                    candidates = [
                        {"ir_kind": fk, "rationale": f"Feasible joint fit score={fam_prev[fk]['mdl_objective_score']}"}
                        for fk in feasible_fams[:2]
                    ]

        if target_cid is None:
            overall_act = "RepairProgram" if saw_repair else ("RebindRoles" if saw_rebind else "NoChange")
        else:
            overall_act = target_action

        return {
            "case_diagnoses": diagnoses,
            "overall_revision_action": overall_act,
            "target_case_id": target_cid,
            "proposed_t1_ir_candidates": candidates,
            "scientific_rationale": "Layered attribution over public independent-IR and joint-fit diagnostics.",
        }

    if stage == "ordinary_shared_selector":
        valid_cids: list[str] = []
        fam_scores: dict[str, float] = {fk: 0.0 for fk in CALIBRATION_IR_KINDS}
        for item in public_traces["diagnostic_trace_cases"]:
            indep = item["independent_t0_ir_diagnostics"]
            tol = float(item["tolerance"])
            fam_prev = item["joint_p1_p2_plus_case_ir_family_preview"]
            feasible = [fk for fk in CALIBRATION_IR_KINDS if fam_prev[fk]["both_historical_and_case_within_tolerance"]]
            if (
                not indep["t0_ir_prediction_passed"]
                and indep.get("channel_permutation_check_status") == "TESTED_NO_MATCH"
                and indep["best_channel_permutation_rmse"] is not None
                and float(indep["best_channel_permutation_rmse"]) > tol
                and feasible
            ):
                valid_cids.append(str(item["case_id"]))
                for fk in CALIBRATION_IR_KINDS:
                    pen = 0.0 if fam_prev[fk]["both_historical_and_case_within_tolerance"] else 25.0
                    fam_scores[fk] += pen + float(fam_prev[fk]["mdl_objective_score"])
        if not valid_cids:
            return {
                "update_shared_model": False,
                "included_batch_case_ids": [],
                "selected_ir_kind": str(public_traces["active_t0_summary"]["ir_kind"]),
                "fallback_ir_kinds": [],
                "scientific_rationale": "No reconcilable shared-model counterexample batch; keep current shared IR.",
            }
        ranked = sorted(CALIBRATION_IR_KINDS, key=lambda fk: fam_scores[fk])
        return {
            "update_shared_model": True,
            "included_batch_case_ids": valid_cids,
            "selected_ir_kind": ranked[0],
            "fallback_ir_kinds": list(ranked[1:3]),
            "scientific_rationale": "Selected lowest pooled objective IR family across reconcilable counterexample batches.",
        }

    raise ValueError(f"Unknown stage: {stage!r}")


class BwrapLiveGPTTheoryProgramProposer:
    """OS-isolated (`bwrap`) Live GPT CLI proposer with `R3-01b` cost transaction & `R3-07b` raw persistence."""

    def __init__(
        self,
        *,
        mode: str = "live",
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "high",
        timeout_seconds: float = 180.0,
        max_retries: int = 1,
        run_id: str | None = None,
        canary_forbidden_strings: tuple[str, ...] = (),
        mock_response_fn: Callable[[Path, dict[str, Any]], Any] | None = None,
        resume_stage_cache_dir: Path | None = None,
    ) -> None:
        if mode not in {"mock", "live"}:
            raise ValueError(f"mode must be 'mock' or 'live', got {mode!r}")
        self.mode = mode
        self.model = str(model)
        self.reasoning_effort = str(reasoning_effort)
        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = max(0, int(max_retries))
        self.run_id = str(run_id or uuid.uuid4().hex[:10])
        self.canary_forbidden_strings = tuple(canary_forbidden_strings)
        self.mock_response_fn = mock_response_fn or (default_mock_proposer_fn if mode == "mock" else None)
        self.resume_stage_cache_dir = resume_stage_cache_dir
        if self.resume_stage_cache_dir is not None:
            self.resume_stage_cache_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._call_seq = 0
        self.call_receipts: list[AttemptCallReceipt] = []
        self.raw_interactions: list[dict[str, Any]] = []
        self.bwrap_preflight_verified_count = 0

    def _next_seq(self) -> int:
        with self._lock:
            self._call_seq += 1
            return self._call_seq

    def _record_attempt_and_raw(
        self,
        receipt: AttemptCallReceipt,
        raw_interaction: dict[str, Any],
    ) -> None:
        with self._lock:
            self.call_receipts.append(receipt)
            self.raw_interactions.append(raw_interaction)

    def _stage_cache_path(self, arm: str, world_id: str, stage: str, req_sha: str) -> Path | None:
        if self.resume_stage_cache_dir is None:
            return None
        key = canonical_json_hash({"arm": arm, "world_id": world_id, "stage": stage, "req_sha": req_sha}, length=24)
        return self.resume_stage_cache_dir / f"stage_{arm}_{world_id}_{stage}_{key}.json"

    def invoke_stage(
        self,
        *,
        arm: str,
        world: CalibrationWorldBundle,
        world_id: str,
        stage: str,
        public_traces: dict[str, Any],
        output_schema: dict[str, Any],
        instructions_txt: str,
    ) -> dict[str, Any]:
        """Execute one isolated proposer stage with `R3-01b` known-usage preservation & `InfraExecutionPausedError`."""
        traces_json = json.dumps(public_traces, indent=2, sort_keys=True, ensure_ascii=False)
        schema_json = json.dumps(output_schema, indent=2, sort_keys=True, ensure_ascii=False)
        req_sha = hashlib.sha256(
            (instructions_txt + "\0" + schema_json + "\0" + traces_json).encode("utf-8")
        ).hexdigest()

        # Check same-episode stage resume checkpoint (`R3-01b`: never repeat already-completed stages!)
        cache_path = self._stage_cache_path(arm, world_id, stage, req_sha)
        if cache_path is not None and cache_path.is_file():
            cached_bundle = json.loads(cache_path.read_text(encoding="utf-8"))
            for r_dict, raw_dict in zip(cached_bundle["receipts"], cached_bundle["raw_interactions"]):
                seq = self._next_seq()
                rec_obj = AttemptCallReceipt(
                    call_seq=seq,
                    call_uuid=str(r_dict["call_uuid"]),
                    run_id=str(r_dict["run_id"]),
                    arm=str(r_dict["arm"]),
                    world_id=str(r_dict["world_id"]),
                    stage=str(r_dict["stage"]),
                    attempt_index=int(r_dict["attempt_index"]),
                    sandbox_dir_digest=str(r_dict["sandbox_dir_digest"]),
                    bwrap_isolated=bool(r_dict["bwrap_isolated"]),
                    model=str(r_dict["model"]),
                    reasoning_effort=str(r_dict["reasoning_effort"]),
                    status=str(r_dict["status"]),
                    usage_known=bool(r_dict["usage_known"]),
                    usage_unknown_attempt_count=int(r_dict["usage_unknown_attempt_count"]),
                    prompt_tokens=int(r_dict["prompt_tokens"]),
                    uncached_prompt_tokens=int(r_dict["uncached_prompt_tokens"]),
                    cached_tokens=int(r_dict["cached_tokens"]),
                    completion_tokens=int(r_dict["completion_tokens"]),
                    total_tokens=int(r_dict["total_tokens"]),
                    proxy_v1_u_025c_1o=int(r_dict["proxy_v1_u_025c_1o"]),
                    proxy_v2_u_010c_4o=int(r_dict["proxy_v2_u_010c_4o"]),
                    scope1_v2_cost_units=float(r_dict["scope1_v2_cost_units"]),
                    wall_ms=float(r_dict["wall_ms"]),
                    request_sha256=str(r_dict["request_sha256"]),
                    response_sha256=str(r_dict["response_sha256"]),
                    raw_interaction_sha256=str(r_dict["raw_interaction_sha256"]),
                    error_message=str(r_dict["error_message"]),
                    started_at_utc=str(r_dict["started_at_utc"]),
                    ended_at_utc=str(r_dict["ended_at_utc"]),
                )
                self._record_attempt_and_raw(rec_obj, raw_dict)
            return dict(cached_bundle["parsed_response"])

        max_attempts = 1 + self.max_retries
        stage_receipts_for_cache: list[dict[str, Any]] = []
        stage_raws_for_cache: list[dict[str, Any]] = []
        last_pause_exc: InfraExecutionPausedError | None = None

        for attempt_idx in range(max_attempts):
            call_seq = self._next_seq()
            call_uuid = uuid.uuid4().hex
            started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            t0 = time.perf_counter()

            sbox_nonce = hashlib.sha256(f"{self.run_id}:{call_seq}:{call_uuid}".encode("utf-8")).hexdigest()[:12]
            sandbox_dir = Path(tempfile.mkdtemp(prefix=f"hegel_sbox_{sbox_nonce}_", dir="/tmp"))
            sbox_digest = hashlib.sha256(str(sandbox_dir).encode("utf-8")).hexdigest()[:16]

            prompt_tok = cached_tok = comp_tok = 0
            saw_usage = False
            status = "ok"
            err_msg = ""
            resp_sha = ""
            raw_stdout = ""
            raw_stderr = ""
            raw_last_message = ""
            exit_code = 0
            bwrap_verified = False
            parsed_obj: dict[str, Any] | None = None

            try:
                (sandbox_dir / "public_program_traces.json").write_text(traces_json + "\n", encoding="utf-8")
                (sandbox_dir / "output_schema.json").write_text(schema_json + "\n", encoding="utf-8")
                (sandbox_dir / "instructions.txt").write_text(instructions_txt + "\n", encoding="utf-8")

                verify_m11_4b_sandbox_zero_leakage(
                    sandbox_dir,
                    world,
                    extra_canary_strings=self.canary_forbidden_strings,
                )

                if self.mode == "live":
                    # Fail-closed OS-level bwrap isolation REQUIRED in live mode!
                    wrapper = BwrapCodexIsolationWrapper(sandbox_dir, discover_runtime=True)
                    wrapper.verify_kernel_isolation_preflight()
                    bwrap_verified = True
                    with self._lock:
                        self.bwrap_preflight_verified_count += 1

                    exec_out = self._execute_bwrap_routed_codex_attempt(
                        wrapper=wrapper,
                        sandbox_dir=sandbox_dir,
                        stdin_payload=traces_json,
                    )
                    exit_code = int(exec_out["exit_code"])
                    raw_stdout = str(exec_out["raw_stdout"])
                    raw_stderr = str(exec_out["raw_stderr"])
                    raw_last_message = str(exec_out["raw_last_message"])
                    prompt_tok = int(exec_out["prompt_tokens"])
                    cached_tok = int(exec_out["cached_tokens"])
                    comp_tok = int(exec_out["completion_tokens"])
                    saw_usage = bool(exec_out["saw_usage"])

                    if bool(exec_out["timed_out"]):
                        status = "timeout"
                        err_msg = f"Timed out after {self.timeout_seconds}s"
                    elif not exec_out["routed_preflight_seen"]:
                        status = "cli_error"
                        err_msg = "Fail-closed G01: missing routed bwrap preflight marker on stderr"
                    elif exit_code != 0:
                        status = "cli_error"
                        err_msg = str(exec_out["cli_error_detail"] or f"Non-zero exit {exit_code}")
                    elif not raw_last_message.strip():
                        status = "cli_error"
                        err_msg = "CLI exited 0 without --output-last-message content"
                    else:
                        try:
                            cand_json = json.loads(raw_last_message)
                            if not isinstance(cand_json, dict):
                                status = "malformed_json"
                                err_msg = "Structured output root is not a JSON object"
                            elif not saw_usage:
                                status = "missing_usage"
                                err_msg = "CLI completed without turn.completed token usage telemetry"
                            else:
                                parsed_obj = cand_json
                                resp_sha = hashlib.sha256(raw_last_message.encode("utf-8")).hexdigest()
                        except json.JSONDecodeError as exc:
                            status = "malformed_json"
                            err_msg = f"Malformed JSON in last_message: {exc}"
                else:
                    # Portable `--mode mock` (`P2-01`): run bwrap tmpfs /home check if /usr/bin/bwrap exists,
                    # without requiring author-specific `codex-real` binary!
                    if _bwrap_available():
                        wrapper_m = BwrapCodexIsolationWrapper(
                            sandbox_dir,
                            codex_real_bin="/usr/bin/python3",
                            discover_runtime=False,
                        )
                        if self.bwrap_preflight_verified_count == 0:
                            wrapper_m.verify_kernel_isolation_preflight()
                        bwrap_verified = True
                        with self._lock:
                            self.bwrap_preflight_verified_count += 1

                    assert self.mock_response_fn is not None
                    mock_out = self.mock_response_fn(sandbox_dir, public_traces)
                    # Support rich fault-injection dicts from tests (`_mock_cli_fault`) to test `R3-01b`!
                    if isinstance(mock_out, dict) and "_mock_cli_fault" in mock_out:
                        fault = mock_out["_mock_cli_fault"]
                        raw_stdout = str(fault.get("raw_stdout", ""))
                        raw_stderr = str(fault.get("raw_stderr", ""))
                        raw_last_message = str(fault.get("raw_last_message", ""))
                        exit_code = int(fault.get("exit_code", 0))
                        p_in, p_ca, p_out, p_saw, p_errs = self._parse_codex_jsonl_events(raw_stdout)
                        prompt_tok, cached_tok, comp_tok, saw_usage = p_in, p_ca, p_out, p_saw
                        if bool(fault.get("timed_out", False)):
                            status = "timeout"
                            err_msg = "Simulated timeout"
                        elif exit_code != 0:
                            status = "cli_error"
                            err_msg = "; ".join(p_errs) or raw_stderr or f"Simulated exit {exit_code}"
                        else:
                            try:
                                cand_json = json.loads(raw_last_message)
                                if not isinstance(cand_json, dict):
                                    status = "malformed_json"
                                    err_msg = "Root not dict"
                                elif bool(fault.get("require_usage", True)) and not saw_usage:
                                    status = "missing_usage"
                                    err_msg = "Missing usage telemetry"
                                else:
                                    parsed_obj = cand_json
                                    resp_sha = hashlib.sha256(raw_last_message.encode("utf-8")).hexdigest()
                            except json.JSONDecodeError as exc:
                                status = "malformed_json"
                                err_msg = f"Malformed JSON: {exc}"
                    else:
                        if isinstance(mock_out, str):
                            cand_json = json.loads(mock_out)
                        elif isinstance(mock_out, dict):
                            cand_json = deepcopy(mock_out)
                        else:
                            raise TypeError(f"Unsupported mock output type: {type(mock_out)!r}")
                        usage = cand_json.pop("_mock_usage", None)
                        if usage is not None:
                            prompt_tok = int(usage.get("prompt_tokens") or 0)
                            cached_tok = int(usage.get("cached_tokens") or 0)
                            comp_tok = int(usage.get("completion_tokens") or 0)
                        saw_usage = True
                        parsed_obj = cand_json
                        raw_last_message = json.dumps(parsed_obj, sort_keys=True)
                        resp_sha = hashlib.sha256(raw_last_message.encode("utf-8")).hexdigest()

            except AssertionError:
                shutil.rmtree(sandbox_dir, ignore_errors=True)
                raise
            except Exception as exc:  # noqa: BLE001
                status = "exception"
                err_msg = f"{type(exc).__name__}: {exc}"
            finally:
                shutil.rmtree(sandbox_dir, ignore_errors=True)

            wall_ms = (time.perf_counter() - t0) * 1000.0
            ended_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            unk_count = 0 if saw_usage else 1
            scored = score_single_call_usage(
                prompt_tokens=prompt_tok,
                cached_tokens=cached_tok,
                completion_tokens=comp_tok,
                wall_ms=wall_ms,
            )
            v2_units = compute_scope1_v2_cost_units(
                prompt_tokens=scored["prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
            )

            raw_record_body = {
                "call_uuid": call_uuid,
                "call_seq": call_seq,
                "run_id": self.run_id,
                "arm": arm,
                "world_id": world_id,
                "stage": stage,
                "attempt_index": attempt_idx + 1,
                "status": status,
                "exit_code": exit_code,
                "usage_known": saw_usage,
                "prompt_tokens": scored["prompt_tokens"],
                "cached_tokens": scored["cached_tokens"],
                "completion_tokens": scored["completion_tokens"],
                "proxy_v2_u_010c_4o": scored["proxy_v2_u_010c_4o"],
                "scope1_v2_cost_units": v2_units,
                "request_sha256": req_sha,
                "response_sha256": resp_sha,
                "instructions_txt": instructions_txt,
                "output_schema": output_schema,
                "public_program_traces": public_traces,
                "raw_stdout": raw_stdout,
                "raw_stderr": raw_stderr,
                "raw_last_message": raw_last_message,
                "error_message": err_msg,
                "started_at_utc": started_utc,
                "ended_at_utc": ended_utc,
            }
            raw_sha = canonical_json_hash(raw_record_body, length=64)
            raw_record = {"raw_interaction_sha256": raw_sha, **raw_record_body}

            receipt = AttemptCallReceipt(
                call_seq=call_seq,
                call_uuid=call_uuid,
                run_id=self.run_id,
                arm=arm,
                world_id=world_id,
                stage=stage,
                attempt_index=attempt_idx + 1,
                sandbox_dir_digest=sbox_digest,
                bwrap_isolated=bwrap_verified,
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                status=status,
                usage_known=saw_usage,
                usage_unknown_attempt_count=unk_count,
                prompt_tokens=scored["prompt_tokens"],
                uncached_prompt_tokens=scored["uncached_prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
                total_tokens=scored["total_tokens"],
                proxy_v1_u_025c_1o=scored["proxy_v1_u_025c_1o"],
                proxy_v2_u_010c_4o=scored["proxy_v2_u_010c_4o"],
                scope1_v2_cost_units=v2_units,
                wall_ms=scored["wall_ms"],
                request_sha256=req_sha,
                response_sha256=resp_sha,
                raw_interaction_sha256=raw_sha,
                error_message=err_msg,
                started_at_utc=started_utc,
                ended_at_utc=ended_utc,
            )

            # Persist receipt + raw interaction BEFORE raising or retrying (`R3-01b`!)
            self._record_attempt_and_raw(receipt, raw_record)
            stage_receipts_for_cache.append(receipt.to_dict())
            stage_raws_for_cache.append(raw_record)

            if status == "ok" and parsed_obj is not None:
                if cache_path is not None:
                    cache_path.write_text(
                        json.dumps(
                            {
                                "parsed_response": parsed_obj,
                                "receipts": stage_receipts_for_cache,
                                "raw_interactions": stage_raws_for_cache,
                            },
                            indent=2,
                            sort_keys=True,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                return parsed_obj

            last_pause_exc = InfraExecutionPausedError(
                f"M11.4B {arm}/{world_id}/{stage} paused on {status}: {err_msg}",
                receipt,  # type: ignore[arg-type]
                receipt.to_dict(),
            )
            # Retry ONLY on transient timeout/cli_error, NEVER silently dropping prior attempt receipt!
            if status in {"timeout", "cli_error"} and attempt_idx + 1 < max_attempts:
                if self.mode == "live":
                    time.sleep(0.8)
                continue
            break

        assert last_pause_exc is not None
        raise last_pause_exc

    def _execute_bwrap_routed_codex_attempt(
        self,
        *,
        wrapper: BwrapCodexIsolationWrapper,
        sandbox_dir: Path,
        stdin_payload: str,
    ) -> dict[str, Any]:
        """Run `codex_routed_bin.py` with `CODEX_REAL_BIN` bwrap launcher and return ALL raw outputs + usage."""
        schema_path = sandbox_dir / "output_schema.json"
        instr_path = sandbox_dir / "instructions.txt"
        resp_path = sandbox_dir / "last_message.json"
        if resp_path.exists():
            resp_path.unlink()

        with wrapper.routed_launcher_context() as (launcher_path, host_cmd_prefix):
            cmd: list[str] = [
                *host_cmd_prefix,
                "-a",
                "never",
                "exec",
                "-C",
                str(sandbox_dir),
                "--sandbox",
                "read-only",
                "--skip-git-repo-check",
                "--ephemeral",
                "--json",
                "--color",
                "never",
                "--output-schema",
                str(schema_path),
                "--output-last-message",
                str(resp_path),
                "-c",
                f"model_instructions_file={json.dumps(str(instr_path))}",
                "-c",
                "project_doc_max_bytes=0",
                "-c",
                'developer_instructions=""',
                "-c",
                'web_search="disabled"',
                "-c",
                "mcp_servers={}",
                "-c",
                "plugins={}",
                "-c",
                "notify=[]",
                "-c",
                "features.memories=false",
                "-c",
                "features.multi_agent=false",
                "-c",
                f"model_reasoning_effort={json.dumps(self.reasoning_effort)}",
                "--enable",
                "skip_host_skill_discovery",
            ]
            for feat in _DISABLED_CODEX_FEATURES:
                cmd.extend(("--disable", feat))
            cmd.extend(("--model", self.model, "-"))

            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in _SCRUBBED_ENV_EXACT and not k.startswith(_SCRUBBED_ENV_PREFIXES)
            }
            clean_env["PWD"] = str(sandbox_dir)
            clean_env["CODEX_REAL_BIN"] = str(launcher_path)

            proc = subprocess.Popen(
                cmd,
                cwd=str(sandbox_dir),
                env=clean_env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                start_new_session=True,
            )
            timed_out = False
            try:
                stdout_txt, stderr_txt = proc.communicate(input=stdin_payload, timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                out_rem, err_rem = proc.communicate()
                stdout_txt = out_rem or ""
                stderr_txt = err_rem or ""

            in_tok, ca_tok, out_tok, saw_u, cli_errs = self._parse_codex_jsonl_events(stdout_txt)
            raw_last = resp_path.read_text(encoding="utf-8") if resp_path.is_file() else ""
            preflight_seen = wrapper.PREFLIGHT_MARKER in (stderr_txt or "")
            detail = "; ".join(cli_errs) or (stderr_txt or "").strip()[-400:]

            return {
                "exit_code": -9 if timed_out else int(proc.returncode or 0),
                "timed_out": timed_out,
                "routed_preflight_seen": preflight_seen,
                "raw_stdout": stdout_txt or "",
                "raw_stderr": stderr_txt or "",
                "raw_last_message": raw_last,
                "prompt_tokens": in_tok,
                "cached_tokens": ca_tok,
                "completion_tokens": out_tok,
                "saw_usage": saw_u,
                "cli_error_detail": detail,
            }

    @staticmethod
    def _parse_codex_jsonl_events(stdout_txt: str | None) -> tuple[int, int, int, bool, list[str]]:
        if not stdout_txt:
            return 0, 0, 0, False, []
        in_t = ca_t = out_t = 0
        saw_u = False
        errs: list[str] = []
        for line in stdout_txt.splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                ev = json.loads(s)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
                u = ev["usage"]
                in_t += int(u.get("input_tokens") or 0)
                ca_t += int(u.get("cached_input_tokens") or 0)
                out_t += int(u.get("output_tokens") or 0)
                saw_u = True
            elif ev.get("type") in {"error", "turn.failed"}:
                errs.append(str(ev.get("message") or ev.get("error") or ""))
        return in_t, ca_t, out_t, saw_u, errs


# ============================================================================
# 4. World Episode Execution Across All 6 Pre-Registered Arms (`R3-03`, `R3-08b`)
# ============================================================================


def _commit_llm_proposed_t0(
    *,
    bridge: BwrapHermeticTheoryProgramBridge,
    proposed_stage_a: dict[str, Any],
    p1_ev: dict[str, Any],
    p2_ev: dict[str, Any],
    p1_src_outputs: np.ndarray,
    p2_src_outputs: np.ndarray,
) -> tuple[GlobalTheoryState, TheoryExecutableContract]:
    chosen_t0_kind = str(proposed_stage_a["proposed_t0_ir_kind"])
    obs_max_c = max(
        float(np.max(np.abs(np.asarray(p1_ev["c_values"], dtype=float)))),
        float(np.max(np.abs(np.asarray(p2_ev["c_values"], dtype=float)))),
    )
    raw_guard_c = float(proposed_stage_a.get("applicability_guard_max_abs_c", max(0.05, 1.15 * obs_max_c + 0.02)))
    guard_max_c = max(obs_max_c + 0.02, min(2.5, max(0.05, raw_guard_c)))

    fit_batches = [
        {"task_context": p1_ev["task_context"], "s_rows": p1_ev["s_rows"], "c_values": p1_ev["c_values"], "y_targets": p1_src_outputs.tolist()},
        {"task_context": p2_ev["task_context"], "s_rows": p2_ev["s_rows"], "c_values": p2_ev["c_values"], "y_targets": p2_src_outputs.tolist()},
    ]
    t0_ir = fit_single_calibration_ir_family(
        ir_kind=chosen_t0_kind,
        batches=fit_batches,
        prior_ir=None,
    )
    ctx_p1: TaskContextSpec = p1_ev["task_context"]
    ctx_p2: TaskContextSpec = p2_ev["task_context"]
    t0_contract = TheoryExecutableContract(
        theory_node_id="theory_cal_T0",
        theory_node_version=1,
        abstract_operator_ir=t0_ir,
        input_roles=ctx_p1.channel_names,
        output_contract={
            "n_channels": ctx_p1.n_channels,
            "tolerance": min(ctx_p1.tolerance, ctx_p2.tolerance),
        },
        applicability_guard=[{"field": "abs_c", "op": "<=", "value": round(guard_max_c, 4)}],
        invariants=["invertible_channel_calibration_kappa2_bounded", f"llm_lifted_{chosen_t0_kind}"],
        parameter_constraints={
            "min_abs_diag_d": 0.05,
            "max_cond_number": 100.0,
            "min_singular_value": 1e-4,
        },
        instance_binding={
            ctx_p1.instance_id: {"role_binding": list(ctx_p1.channel_names), "binding_version": 1},
            ctx_p2.instance_id: {"role_binding": list(ctx_p2.channel_names), "binding_version": 1},
        },
    )

    receipt_ids: list[str] = []
    for ctx, ev, y_src in ((ctx_p1, p1_ev, p1_src_outputs), (ctx_p2, p2_ev, p2_src_outputs)):
        inst_prog = bridge.instantiate(t0_contract, ctx)
        inst_rec = bridge.execute(
            inst_prog,
            {"s_rows": ev["s_rows"], "c_values": ev["c_values"]},
            reference_targets=ev["y_targets"],
            tolerance=ctx.tolerance,
            parameter_constraints=t0_contract.parameter_constraints,
        )
        diff_err = float(np.sqrt(np.mean((np.asarray(inst_rec.task_outputs, dtype=float) - y_src) ** 2)))
        if diff_err > ctx.tolerance + 1e-6 or not inst_rec.passed:
            raise ValueError(
                f"LLM-proposed T0 ({chosen_t0_kind}) failed differential execution on {ctx.instance_id}: {diff_err:.6f}"
            )
        receipt_ids.append(inst_rec.receipt_id)
        t0_contract.executable_code_sha256 = inst_prog.executable_code_sha256

    t0_contract.verification_receipt_ids = receipt_ids
    theory = GlobalTheoryState()
    bridge._register_contract_in_theory(
        theory,
        t0_contract,
        domain="calibration_shared",
        claim=f"LLM-lifted calibration theory T0 ({chosen_t0_kind})",
    )
    theory.theory_version += 1
    for s_idx, (ev, rid) in enumerate(zip((p1_ev, p2_ev), receipt_ids)):
        bridge._bind_evidence_via_adapter(
            theory=theory,
            contract=t0_contract,
            evidence_batch=ev,
            step_index=s_idx,
            execution_receipt_ids=[rid],
        )
    theory.revision_history.append(
        {
            "theory_version": theory.theory_version,
            "action": "LiveGPT_LiftCodeToTheory",
            "node_id": "theory_cal_T0",
            "ir_kind": chosen_t0_kind,
            "applicability_guard": deepcopy(t0_contract.applicability_guard),
        }
    )
    return theory, t0_contract


def run_m11_4b_world_episode(
    *,
    world_index: int,
    world: CalibrationWorldBundle,
    proposer: BwrapLiveGPTTheoryProgramProposer,
    run_ordinary_live_comparator: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute one `M11.4B` world across `Live_FullHegel`, `Live_Ordinary_Shared_IR_Selector`, & 4 controls."""
    world_id = world.world_id if world.world_id.startswith("m11_4b_") else f"m11_4b_world_{world_index:02d}_s{world.seed}"
    bridge = BwrapHermeticTheoryProgramBridge(use_bwrap=(proposer.mode == "live") and _bwrap_available())
    persisted_exec_records: list[dict[str, Any]] = []

    def _tag_new_receipts(arm_label: str, prev_idx: int) -> list[str]:
        hashes: list[str] = []
        for rec in bridge.execution_receipts[prev_idx:]:
            r_sha = rec.receipt_sha256()
            hashes.append(r_sha)
            persisted_exec_records.append(
                {
                    "receipt_sha256": r_sha,
                    "world_id": world_id,
                    "arm": arm_label,
                    **rec.to_dict(include_arrays=False),
                }
            )
        return hashes

    # 1. Execute verified `P1, P2` in `bwrap --unshare-net` subprocesses
    r_cursor = len(bridge.execution_receipts)
    ctx_p1: TaskContextSpec = world.p1_evidence["task_context"]
    ctx_p2: TaskContextSpec = world.p2_evidence["task_context"]
    p1_raw_spec = CompiledProgramSpec(
        instance_id=ctx_p1.instance_id,
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        theory_node_id="raw_source_program",
        theory_node_version=0,
        theory_contract_digest="",
        executable_code=str(world.p1_source_program["source_code"]),
        executable_code_sha256=hashlib.sha256(world.p1_source_program["source_code"].encode("utf-8")).hexdigest(),
        task_context=ctx_p1,
    )
    p2_raw_spec = CompiledProgramSpec(
        instance_id=ctx_p2.instance_id,
        domain=ctx_p2.domain,
        task_kind=ctx_p2.task_kind,
        theory_node_id="raw_source_program",
        theory_node_version=0,
        theory_contract_digest="",
        executable_code=str(world.p2_source_program["source_code"]),
        executable_code_sha256=hashlib.sha256(world.p2_source_program["source_code"].encode("utf-8")).hexdigest(),
        task_context=ctx_p2,
    )
    rec_p1_src = bridge.execute(
        p1_raw_spec,
        {"s_rows": world.p1_evidence["s_rows"], "c_values": world.p1_evidence["c_values"]},
        reference_targets=world.p1_evidence["y_targets"],
        tolerance=ctx_p1.tolerance,
    )
    rec_p2_src = bridge.execute(
        p2_raw_spec,
        {"s_rows": world.p2_evidence["s_rows"], "c_values": world.p2_evidence["c_values"]},
        reference_targets=world.p2_evidence["y_targets"],
        tolerance=ctx_p2.tolerance,
    )

    # 2. `Live_FullHegel` Stage A (`lift_t0`)
    stage_a_traces = build_stage_a_public_traces(
        rec_p1_src, rec_p2_src, world.p1_evidence, world.p2_evidence, lambda_ir_mdl=bridge.lambda_ir_mdl
    )
    stage_a_hegel = proposer.invoke_stage(
        arm="Live_FullHegel",
        world=world,
        world_id=world_id,
        stage="lift_t0",
        public_traces=stage_a_traces,
        output_schema=build_stage_a_lift_json_schema(),
        instructions_txt=_stage_a_instructions(),
    )
    theory, t0_contract = _commit_llm_proposed_t0(
        bridge=bridge,
        proposed_stage_a=stage_a_hegel,
        p1_ev=world.p1_evidence,
        p2_ev=world.p2_evidence,
        p1_src_outputs=np.asarray(rec_p1_src.task_outputs, dtype=float),
        p2_src_outputs=np.asarray(rec_p2_src.task_outputs, dtype=float),
    )
    ver_after_lift = theory.theory_version

    # 3. Execute diagnostic cases (`1..3` cases, seed-shuffled anonymously!)
    raw_diag_specs = world.diagnostic_cases or [
        {"role": "real_p3_counterexample", "evidence": world.p3_counterexample, "program_override_code": None},
        {"role": "impl_bug_control", "evidence": world.p1_evidence, "program_override_code": world.p_buggy_wrapper_code},
        {"role": "false_commonality_control", "evidence": world.p_false_commonality, "program_override_code": None},
    ]
    perm_rng = np.random.default_rng(world.seed + 991)
    perm_order = list(perm_rng.permutation(len(raw_diag_specs)))

    anon_case_ids = [f"trace_case_{idx + 1}" for idx in range(len(raw_diag_specs))]
    anon_to_entry: dict[str, dict[str, Any]] = {}
    anon_trace_items: list[dict[str, Any]] = []
    stage_b_rec_ev_pairs: list[tuple[ProgramExecutionReceipt, dict[str, Any]]] = []

    for slot_idx, raw_idx in enumerate(perm_order):
        cid = anon_case_ids[slot_idx]
        entry = raw_diag_specs[int(raw_idx)]
        ev_item: dict[str, Any] = entry["evidence"]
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
                executable_code_sha256=hashlib.sha256(str(override_code).encode("utf-8")).hexdigest(),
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
        host_diag_item = bridge.diagnose(
            theory,
            rec_item,
            prog_spec,
            diagnostic_evidence=ev_item,
            historical_evidence=[world.p1_evidence, world.p2_evidence],
        )
        anon_to_entry[cid] = {
            "role": str(entry["role"]),
            "evidence": ev_item,
            "program_spec": prog_spec,
            "receipt": rec_item,
            "host_diagnosis": host_diag_item,
        }
        stage_b_rec_ev_pairs.append((rec_item, ev_item))
        anon_trace_items.append(
            _compute_public_case_diagnostics(
                case_id=cid,
                t0_contract=t0_contract,
                p1_ev=world.p1_evidence,
                p2_ev=world.p2_evidence,
                exec_receipt=rec_item,
                case_ev=ev_item,
                lambda_ir_mdl=bridge.lambda_ir_mdl,
            )
        )

    stage_b_hegel_traces = {
        "stage": "diagnose_and_revise_t1",
        "active_t0_summary": {
            "theory_node_id": t0_contract.theory_node_id,
            "ir_kind": t0_contract.abstract_operator_ir.ir_kind,
            "n_channels": world.n_channels,
            "ir_complexity_surrogate": round(t0_contract.ir_complexity_surrogate, 4),
            "applicability_guard": t0_contract.applicability_guard,
        },
        "lambda_ir_mdl": bridge.lambda_ir_mdl,
        "ir_catalog": _describe_ir_catalog(world.n_channels),
        "diagnostic_trace_cases": anon_trace_items,
    }
    stage_b_hegel = proposer.invoke_stage(
        arm="Live_FullHegel",
        world=world,
        world_id=world_id,
        stage="diagnose_and_revise_t1",
        public_traces=stage_b_hegel_traces,
        output_schema=build_stage_b_hegel_json_schema(anon_case_ids),
        instructions_txt=_stage_b_hegel_instructions(),
    )

    # 4. Frozen-T0 Counterfactual on Unseen `P4` & `P3` BEFORE revision (`C04` + `C05`)
    ctx_p3: TaskContextSpec = world.p3_counterexample["task_context"]
    rec_p3_frozen_t0 = bridge.execute(
        bridge.instantiate(t0_contract, ctx_p3),
        {"s_rows": world.p3_counterexample["s_rows"], "c_values": world.p3_counterexample["c_values"]},
        reference_targets=world.p3_counterexample["y_targets"],
        tolerance=ctx_p3.tolerance,
        parameter_constraints=t0_contract.parameter_constraints,
    )
    ctx_p4: TaskContextSpec = world.p4_unseen_instance["task_context"]
    rec_p4_frozen_t0 = bridge.execute(
        bridge.instantiate(t0_contract, ctx_p4),
        {"s_rows": world.p4_unseen_instance["s_rows"], "c_values": world.p4_unseen_instance["c_values"]},
        reference_targets=world.p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
        parameter_constraints=t0_contract.parameter_constraints,
    )

    unrel_prog_before: CompiledProgramSpec = world.p_unrelated_instance["program_spec"]
    rec_unrel_before = bridge.execute(
        unrel_prog_before,
        {"s_rows": world.p_unrelated_instance["s_rows"], "c_values": world.p_unrelated_instance["c_values"]},
        reference_targets=world.p_unrelated_instance["y_targets"],
        tolerance=world.p_unrelated_instance["task_context"].tolerance,
    )

    # 5. Host-Governed Execution of `Live_FullHegel` Stage B (`R3-03` strict permission enforcement!)
    diag_by_cid = {str(d["case_id"]): d for d in stage_b_hegel["case_diagnoses"]}
    local_repairs_performed = 0
    role_rebindings_performed = 0
    unauthorized_commit_count = 0

    for cid, entry_info in anon_to_entry.items():
        h_diag = entry_info["host_diagnosis"]
        llm_d = diag_by_cid.get(cid, {})
        if h_diag["failure_class"] == "implementation_error" and (
            llm_d.get("recommended_case_action") == "RepairProgram"
            or llm_d.get("failure_class") == "implementation_error"
        ):
            bridge.repair_program_instance(theory, entry_info["program_spec"], entry_info["evidence"])
            local_repairs_performed += 1
        elif h_diag["failure_class"] == "role_binding_error" and (
            llm_d.get("recommended_case_action") == "RebindRoles"
            or llm_d.get("failure_class") == "role_binding_error"
        ):
            bridge.rebind_instance_roles(
                theory,
                entry_info["program_spec"],
                h_diag["suggested_role_binding"],
                entry_info["evidence"],
            )
            role_rebindings_performed += 1

    overall_act = str(stage_b_hegel["overall_revision_action"])
    target_cid = stage_b_hegel["target_case_id"]
    llm_t1_kinds = [str(item["ir_kind"]) for item in stage_b_hegel["proposed_t1_ir_candidates"]]

    if overall_act in {"ExtendScope", "ReviseSharedTheory"} and target_cid is not None and target_cid in anon_to_entry:
        sel_entry = anon_to_entry[str(target_cid)]
        rev_out = bridge.revise(
            theory,
            sel_entry["receipt"],
            {"historical": [world.p1_evidence, world.p2_evidence], "counterexample": sel_entry["evidence"]},
            allowed_ir_kinds=llm_t1_kinds,
        )
        # Verify hard invariant: if host diagnosis had `mutate_shared_theory == False`, `rev_out["revised"]` MUST be False!
        if not sel_entry["host_diagnosis"]["mutate_shared_theory"] and rev_out["revised"]:
            unauthorized_commit_count += 1
    else:
        rev_out = {
            "revised": False,
            "enforced_action": overall_act,
            "contradiction_mode": "none",
            "active_theory_node_id": t0_contract.theory_node_id,
            "candidate_audit": [],
        }

    if not world.oracle_audit_only["requires_shared_theory_revision"] and theory.theory_version != ver_after_lift:
        unauthorized_commit_count += 1

    post_contract = bridge.get_active_contract(theory, domain="calibration_shared")
    rebound = bridge.rebind(
        theory,
        [
            world.p1_evidence,
            world.p2_evidence,
            world.p3_counterexample,
            world.p4_unseen_instance,
            world.p_unrelated_instance,
        ],
    )
    rec_p1_hegel: ProgramExecutionReceipt = rebound[ctx_p1.instance_id]["receipt"]
    rec_p2_hegel: ProgramExecutionReceipt = rebound[ctx_p2.instance_id]["receipt"]
    rec_p3_hegel: ProgramExecutionReceipt = rebound[ctx_p3.instance_id]["receipt"]
    rec_p4_hegel: ProgramExecutionReceipt = rebound[ctx_p4.instance_id]["receipt"]
    unrel_after = rebound[world.p_unrelated_instance["task_context"].instance_id]
    rec_unrel_after: ProgramExecutionReceipt = unrel_after["receipt"]

    unrelated_zero_drift = (
        unrel_after["rebound"] is False
        and unrel_after["program_spec"].executable_code_sha256 == unrel_prog_before.executable_code_sha256
        and np.allclose(rec_unrel_before.task_outputs, rec_unrel_after.task_outputs, atol=1e-12)
    )
    hegel_exec_hashes = _tag_new_receipts("Live_FullHegel", r_cursor)

    # 6. Competitive Arm 2: `Live_Ordinary_Shared_IR_Selector` (`R3-08b` primary comparator!)
    r_cursor = len(bridge.execution_receipts)
    if run_ordinary_live_comparator:
        ord_stage_a = proposer.invoke_stage(
            arm="Live_Ordinary_Shared_IR_Selector",
            world=world,
            world_id=world_id,
            stage="lift_t0",
            public_traces=stage_a_traces,
            output_schema=build_stage_a_lift_json_schema(),
            instructions_txt=_stage_a_instructions(),
        )
        ord_t0_ir = fit_single_calibration_ir_family(
            ir_kind=str(ord_stage_a["proposed_t0_ir_kind"]),
            batches=[world.p1_evidence, world.p2_evidence],
            prior_ir=None,
        )
        ord_stage_b_traces = {
            **stage_b_hegel_traces,
            "stage": "ordinary_shared_selector",
            "active_t0_summary": {
                "theory_node_id": "ordinary_shared_T0",
                "ir_kind": ord_t0_ir.ir_kind,
                "n_channels": world.n_channels,
                "ir_complexity_surrogate": round(ord_t0_ir.complexity_surrogate(), 4),
            },
        }
        ord_stage_b = proposer.invoke_stage(
            arm="Live_Ordinary_Shared_IR_Selector",
            world=world,
            world_id=world_id,
            stage="ordinary_shared_selector",
            public_traces=ord_stage_b_traces,
            output_schema=build_stage_b_ordinary_selector_json_schema(anon_case_ids),
            instructions_txt=_stage_b_ordinary_selector_instructions(),
        )
        inc_cids = [c for c in ord_stage_b["included_batch_case_ids"] if c in anon_to_entry]
        if bool(ord_stage_b["update_shared_model"]) and inc_cids:
            pooled_evs = [world.p1_evidence, world.p2_evidence, *(anon_to_entry[c]["evidence"] for c in inc_cids)]
            selected_ord_kind = str(ord_stage_b["selected_ir_kind"])
            # Symmetric validated `T0` prior policy (`C4` closure): `Ordinary` receives the exact same legal
            # validated `T0` `(diag_d, bias_b)` prior as `FullHegel` and `joint_family_preview`!
            ord_prior_ir = ord_t0_ir if selected_ord_kind != "diagonal_calibration" else None
            ord_ir = fit_single_calibration_ir_family(
                ir_kind=selected_ord_kind,
                batches=pooled_evs,
                prior_ir=ord_prior_ir,
            )
            ord_modified = ord_ir.to_dict() != ord_t0_ir.to_dict()
        else:
            ord_ir = ord_t0_ir
            ord_modified = False

        ord_contract = TheoryExecutableContract(
            theory_node_id="ordinary_shared_active",
            theory_node_version=2 if ord_modified else 1,
            abstract_operator_ir=ord_ir,
            input_roles=t0_contract.input_roles,
            output_contract=deepcopy(t0_contract.output_contract),
            applicability_guard=[],
            invariants=["ordinary_pooled_shared_ir_selector"],
            parameter_constraints=deepcopy(t0_contract.parameter_constraints),
        )
        rec_p1_ord = bridge.execute(
            bridge.instantiate(ord_contract, ctx_p1),
            {"s_rows": world.p1_evidence["s_rows"], "c_values": world.p1_evidence["c_values"]},
            reference_targets=world.p1_evidence["y_targets"],
            tolerance=ctx_p1.tolerance,
        )
        rec_p2_ord = bridge.execute(
            bridge.instantiate(ord_contract, ctx_p2),
            {"s_rows": world.p2_evidence["s_rows"], "c_values": world.p2_evidence["c_values"]},
            reference_targets=world.p2_evidence["y_targets"],
            tolerance=ctx_p2.tolerance,
        )
        rec_p4_ord = bridge.execute(
            bridge.instantiate(ord_contract, ctx_p4),
            {"s_rows": world.p4_unseen_instance["s_rows"], "c_values": world.p4_unseen_instance["c_values"]},
            reference_targets=world.p4_unseen_instance["y_targets"],
            tolerance=ctx_p4.tolerance,
        )
        ord_norm_loss = round(
            compute_normalized_instance_loss(
                rmse=rec_p4_ord.rmse,
                tolerance=ctx_p4.tolerance,
                execution_ok=rec_p4_ord.execution_ok,
                numerical_constraints_ok=rec_p4_ord.numerical_constraints_ok,
            ),
            6,
        )
        ord_res = {
            "chosen_ir_kind": ord_ir.ir_kind,
            "shared_ir_modified": ord_modified,
            "p1_retained_passed": rec_p1_ord.passed,
            "p2_retained_passed": rec_p2_ord.passed,
            "rmse": round(rec_p4_ord.rmse, 6),
            "passed": rec_p4_ord.passed,
            "normalized_loss": ord_norm_loss,
            "p4_rmse": round(rec_p4_ord.rmse, 6),
            "p4_passed": rec_p4_ord.passed,
            "p4_normalized_loss": ord_norm_loss,
        }
    else:
        ord_res = None
    ord_exec_hashes = _tag_new_receipts("Live_Ordinary_Shared_IR_Selector", r_cursor)

    # 7. Zero-Token & Mediation Control Arms (`ZeroToken_Shared_Selector`, `M10_Local`, `Wrong_Theory`)
    r_cursor = len(bridge.execution_receipts)
    zt_shared = run_zero_token_shared_ir_selector(
        bridge=bridge,
        t0_contract=t0_contract,
        p1_evidence=world.p1_evidence,
        p2_evidence=world.p2_evidence,
        observed_stage_b_cases=stage_b_rec_ev_pairs,
        p4_unseen_instance=world.p4_unseen_instance,
    )
    m10_local = run_m10_local_program_repair_baseline(
        bridge=bridge,
        t0_contract=t0_contract,
        p3_counterexample=world.p3_counterexample,
        p4_unseen_instance=world.p4_unseen_instance,
    )
    wrong_ctrl = run_wrong_theory_same_param_control(bridge, post_contract, world.p4_unseen_instance)
    ctrl_exec_hashes = _tag_new_receipts("ZeroToken_And_Mediation_Controls", r_cursor)

    # Compute bounded normalized losses `ell_ij = min(10, RMSE_ij / eps_ij)` across all arms
    loss_hegel = compute_normalized_instance_loss(
        rmse=rec_p4_hegel.rmse,
        tolerance=ctx_p4.tolerance,
        execution_ok=rec_p4_hegel.execution_ok,
        numerical_constraints_ok=rec_p4_hegel.numerical_constraints_ok,
    )
    loss_t0 = compute_normalized_instance_loss(
        rmse=rec_p4_frozen_t0.rmse,
        tolerance=ctx_p4.tolerance,
        execution_ok=rec_p4_frozen_t0.execution_ok,
        numerical_constraints_ok=rec_p4_frozen_t0.numerical_constraints_ok,
    )
    loss_ord = float(ord_res["p4_normalized_loss"]) if ord_res is not None else float(zt_shared["p4_normalized_loss"])
    delta_11_4_vs_live_ord = float(loss_ord - loss_hegel)
    delta_11_4_vs_zt_shared = float(zt_shared["p4_normalized_loss"] - loss_hegel)
    delta_prop_rmse = float(rec_p4_frozen_t0.rmse - rec_p4_hegel.rmse)
    delta_prop_norm = float(loss_t0 - loss_hegel)

    hegel_calls = [r.to_dict() for r in proposer.call_receipts if r.world_id == world_id and r.arm == "Live_FullHegel"]
    ord_calls = [
        r.to_dict()
        for r in proposer.call_receipts
        if r.world_id == world_id and r.arm == "Live_Ordinary_Shared_IR_Selector"
    ]

    requires_rev = bool(world.oracle_audit_only["requires_shared_theory_revision"])
    actual_mode = str(rev_out.get("contradiction_mode", "none"))

    world_summary = {
        "world_id": world_id,
        "seed": world.seed,
        "stratum": world.oracle_audit_only["stratum"],
        "planned_challenge_type": world.oracle_audit_only["planned_challenge_type"],
        "actual_contradiction_mode": actual_mode,
        "requires_shared_theory_revision": requires_rev,
        "n_channels": world.n_channels,
        "n_diagnostic_cases": len(anon_case_ids),
        "task_kinds": world.oracle_audit_only["task_kinds"],
        "t0_ir_kind": t0_contract.abstract_operator_ir.ir_kind,
        "t1_ir_kind": post_contract.abstract_operator_ir.ir_kind,
        "revised": bool(rev_out["revised"]),
        "false_shared_revision_occurred": bool((not requires_rev) and rev_out["revised"]),
        "unauthorized_commit_count": int(unauthorized_commit_count),
        "local_repairs_performed": int(local_repairs_performed),
        "role_rebindings_performed": int(role_rebindings_performed),
        "registered_obligation_count": len(theory.obligations),
        "certificate_hash": rev_out.get("certificate_hash", ""),
        "llm_stage_a_proposal": {
            "proposed_t0_ir_kind": stage_a_hegel["proposed_t0_ir_kind"],
            "applicability_guard_max_abs_c": stage_a_hegel["applicability_guard_max_abs_c"],
        },
        "llm_stage_b_decision": {
            "overall_revision_action": overall_act,
            "target_case_id": target_cid,
            "proposed_t1_ir_kinds": llm_t1_kinds,
            "case_diagnoses_by_role": {
                anon_to_entry[cid]["role"]: diag_by_cid.get(cid, {}).get("failure_class")
                for cid in anon_case_ids
            },
        },
        "p3_rmse_before_t0": round(rec_p3_frozen_t0.rmse, 6),
        "p3_rmse_after_post": round(rec_p3_hegel.rmse, 6),
        "p1_retained_passed": rec_p1_hegel.passed,
        "p2_retained_passed": rec_p2_hegel.passed,
        "p3_post_passed": rec_p3_hegel.passed,
        "p4_by_arm": {
            "Live_FullHegel": {
                "rmse": round(rec_p4_hegel.rmse, 6),
                "passed": rec_p4_hegel.passed,
                "normalized_loss": round(loss_hegel, 6),
            },
            "Live_Ordinary_Shared_IR_Selector": ord_res,
            "ZeroToken_Shared_Selector": {
                "chosen_ir_kind": zt_shared["chosen_ir_kind"],
                "shared_ir_modified": zt_shared["shared_ir_modified"],
                "p1_retained_passed": zt_shared["p1_retained_passed"],
                "p2_retained_passed": zt_shared["p2_retained_passed"],
                "rmse": round(zt_shared["p4_rmse"], 6),
                "passed": zt_shared["p4_passed"],
                "normalized_loss": round(zt_shared["p4_normalized_loss"], 6),
            },
            "Frozen_T0_Control": {
                "rmse": round(rec_p4_frozen_t0.rmse, 6),
                "passed": rec_p4_frozen_t0.prediction_passed,
                "normalized_loss": round(loss_t0, 6),
            },
            "M10_Local_Program_Patch": {
                "p3_local_passed": m10_local["p3_local_patched_passed"],
                "rmse": round(m10_local["p4_rmse"], 6),
                "passed": m10_local["p4_passed"],
                "normalized_loss": round(m10_local["p4_normalized_loss"], 6),
            },
            "Wrong_Theory_Same_Param_Control": {
                "rmse": round(wrong_ctrl["p4_rmse"], 6),
                "passed": wrong_ctrl["p4_passed"],
                "normalized_loss": round(wrong_ctrl["p4_normalized_loss"], 6),
            },
        },
        "delta_11_4_norm_loss_vs_live_ordinary_selector": round(delta_11_4_vs_live_ord, 6),
        "delta_11_4_norm_loss_vs_zerotoken_selector": round(delta_11_4_vs_zt_shared, 6),
        "delta_propagation_rmse_reduction": round(delta_prop_rmse, 6),
        "delta_propagation_norm_loss_reduction": round(delta_prop_norm, 6),
        "empirical_execution_gates": {
            "zero_unauthorized_shared_commit": unauthorized_commit_count == 0,
            "historical_p1_p2_retention_preserved": bool(rec_p1_hegel.passed and rec_p2_hegel.passed),
            "unrelated_domain_zero_drift": bool(unrelated_zero_drift),
            "obligations_registered_via_adapter": len(theory.obligations) >= 2,
        },
        "execution_receipt_hashes": {
            "Live_FullHegel": hegel_exec_hashes,
            "Live_Ordinary_Shared_IR_Selector": ord_exec_hashes,
            "ZeroToken_And_Mediation_Controls": ctrl_exec_hashes,
        },
        "total_bwrap_python_subprocess_receipts": len(bridge.execution_receipts),
        "cost_ledger_by_arm": {
            "Live_FullHegel": aggregate_call_usages(hegel_calls, deduplicate_uuid=True),
            "Live_Ordinary_Shared_IR_Selector": aggregate_call_usages(ord_calls, deduplicate_uuid=True),
        },
    }
    return world_summary, persisted_exec_records


# ============================================================================
# 5. Suite Orchestration, Disjointness Proofs & Content-Addressed Bundle I/O
# ============================================================================


def assert_suite_disjointness(
    target_worlds: list[CalibrationWorldBundle],
    *,
    suite_name: str,
) -> dict[str, Any]:
    """Verify `0` seed overlap and `0` observation-digest overlap against prior dev suites."""
    reference_worlds = [
        build_m11_4_calibration_world(world_index=i, seed=M11_4A_DEV_BASE_SEED)
        for i in range(M11_4A_DEV_N_WORLDS)
    ]
    if suite_name == "confirmation_n32":
        reference_worlds.extend(
            build_m11_4_calibration_world(world_index=i, seed=M11_4B_DEV_BASE_SEED)
            for i in range(M11_4B_DEV_N_WORLDS)
        )

    ref_seeds = {w.seed for w in reference_worlds}
    ref_digests = {
        canonical_json_hash({"s": w.p3_counterexample["s_rows"], "p4": w.p4_unseen_instance["s_rows"]}, length=64)
        for w in reference_worlds
    }
    tgt_seeds = {w.seed for w in target_worlds}
    tgt_digests = {
        canonical_json_hash({"s": w.p3_counterexample["s_rows"], "p4": w.p4_unseen_instance["s_rows"]}, length=64)
        for w in target_worlds
    }

    seed_overlap = sorted(ref_seeds & tgt_seeds)
    digest_overlap = sorted(ref_digests & tgt_digests)
    if seed_overlap or digest_overlap:
        raise AssertionError(
            f"Suite {suite_name!r} overlaps prior worlds: seeds={seed_overlap}, digests={digest_overlap}"
        )
    return {
        "suite_name": suite_name,
        "reference_worlds_checked": len(reference_worlds),
        "target_worlds_checked": len(target_worlds),
        "seed_overlap_count": 0,
        "observation_digest_overlap_count": 0,
    }


def _exact_sign_test_two_sided(deltas: list[float], eps: float = 1e-12) -> dict[str, Any]:
    n_pos = sum(1 for d in deltas if d > eps)
    n_neg = sum(1 for d in deltas if d < -eps)
    n_eff = n_pos + n_neg
    if n_eff == 0:
        p_val = 1.0
    else:
        k = min(n_pos, n_neg)
        tail = sum(math.comb(n_eff, j) for j in range(k + 1)) / float(1 << n_eff)
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_pairs": len(deltas),
        "n_positive": n_pos,
        "n_negative": n_neg,
        "n_ties": len(deltas) - n_eff,
        "p_value_two_sided": round(float(p_val), 8),
    }


def _bootstrap_mean_ci(vals: list[float], seed: int = 20261201, n_boot: int = 10000) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "median": 0.0, "std": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    arr = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(np.mean(arr)), 6),
        "median": round(float(np.median(arr)), 6),
        "std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def run_m11_4b_suite(
    *,
    suite: str = "dev_n8",
    mode: str = "live",
    n_worlds: int | None = None,
    base_seed: int | None = None,
    max_workers: int = 4,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    timeout_seconds: float = 180.0,
    max_retries: int = 1,
    run_ordinary_live_comparator: bool = True,
    mock_response_fn: Callable[[Path, dict[str, Any]], Any] | None = None,
    resume_stage_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the `M11.4B` suite (`dev_n8` or `confirmation_n32`) in `mock` or `live` mode."""
    t0 = time.perf_counter()

    if suite == "confirmation_n32":
        eff_seed = M11_4B_CONFIRMATION_BASE_SEED if base_seed is None else int(base_seed)
        all_conf = build_m11_4b_confirmation_suite(base_seed=eff_seed)
        eff_n = len(all_conf) if n_worlds is None else min(int(n_worlds), len(all_conf))
        worlds = all_conf[:eff_n]
    elif suite == "dev_n8":
        eff_seed = M11_4B_DEV_BASE_SEED if base_seed is None else int(base_seed)
        eff_n = M11_4B_DEV_N_WORLDS if n_worlds is None else int(n_worlds)
        worlds = [build_m11_4_calibration_world(world_index=i, seed=eff_seed) for i in range(eff_n)]
    else:
        raise ValueError(f"Unsupported suite: {suite!r} (expected 'dev_n8' or 'confirmation_n32')")

    disjoint_proof = assert_suite_disjointness(worlds, suite_name=suite)

    if _bwrap_available():
        caps_dict = probe_bwrap_capabilities(discover_runtime=(mode == "live")).to_dict()
    elif mode == "live":
        raise RuntimeError("Fail-closed G01: /usr/bin/bwrap is required for mode='live'")
    else:
        caps_dict = {"bwrap_bin": DEFAULT_BWRAP_BIN, "supports_mount_tmpfs_home": False, "supports_unshare_pid": False, "supports_unshare_net": False}

    proposer = BwrapLiveGPTTheoryProgramProposer(
        mode=mode,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
        mock_response_fn=mock_response_fn,
        resume_stage_cache_dir=resume_stage_cache_dir,
    )

    indexed_results: dict[int, dict[str, Any]] = {}
    indexed_exec_records: dict[int, list[dict[str, Any]]] = {}
    eff_workers = max(1, min(int(max_workers), len(worlds)))

    if eff_workers == 1:
        for w_idx, w_bundle in enumerate(worlds):
            w_sum, w_recs = run_m11_4b_world_episode(
                world_index=w_idx,
                world=w_bundle,
                proposer=proposer,
                run_ordinary_live_comparator=run_ordinary_live_comparator,
            )
            indexed_results[w_idx] = w_sum
            indexed_exec_records[w_idx] = w_recs
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {
                pool.submit(
                    run_m11_4b_world_episode,
                    world_index=w_idx,
                    world=w_bundle,
                    proposer=proposer,
                    run_ordinary_live_comparator=run_ordinary_live_comparator,
                ): w_idx
                for w_idx, w_bundle in enumerate(worlds)
            }
            for fut in as_completed(futs):
                w_idx = futs[fut]
                w_sum, w_recs = fut.result()
                indexed_results[w_idx] = w_sum
                indexed_exec_records[w_idx] = w_recs

    world_results = [indexed_results[i] for i in range(len(worlds))]
    all_exec_records = [rec for i in range(len(worlds)) for rec in indexed_exec_records[i]]
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Authoritative Call-UUID CostPolicy v2 hierarchical conservation across `calls == arms == stages == worlds == total`!
    all_call_dicts = [r.to_dict() for r in sorted(proposer.call_receipts, key=lambda x: x.call_seq)]
    total_ledger = aggregate_call_usages(all_call_dicts, deduplicate_uuid=True)
    per_call_ledgers = [aggregate_call_usages([c], deduplicate_uuid=True) for c in all_call_dicts]
    arm_ledgers = {
        arm_name: aggregate_call_usages([c for c in all_call_dicts if c["arm"] == arm_name], deduplicate_uuid=True)
        for arm_name in ("Live_FullHegel", "Live_Ordinary_Shared_IR_Selector")
    }
    stage_ledgers = [
        aggregate_call_usages([c for c in all_call_dicts if c["stage"] == st], deduplicate_uuid=True)
        for st in ("lift_t0", "diagnose_and_revise_t1", "ordinary_shared_selector")
    ]
    world_total_ledgers = [
        aggregate_call_usages(
            [c for c in all_call_dicts if c["world_id"] == w["world_id"]],
            deduplicate_uuid=True,
        )
        for w in world_results
    ]
    conservation_proof = assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total_ledger,
        named_partition_ledgers={
            "calls": per_call_ledgers,
            "arms": list(arm_ledgers.values()),
            "stages": stage_ledgers,
            "worlds": world_total_ledgers,
        },
        context_label="M11.4B_Total_Run_Ledger",
    )

    # Aggregate endpoints overall & by stratum
    delta_11_4_live = [float(r["delta_11_4_norm_loss_vs_live_ordinary_selector"]) for r in world_results]
    delta_11_4_zt = [float(r["delta_11_4_norm_loss_vs_zerotoken_selector"]) for r in world_results]
    delta_prop_all_rmse = [float(r["delta_propagation_rmse_reduction"]) for r in world_results]
    pos_worlds = [r for r in world_results if r["requires_shared_theory_revision"]]
    neg_worlds = [r for r in world_results if not r["requires_shared_theory_revision"]]
    delta_prop_pos_rmse = [float(r["delta_propagation_rmse_reduction"]) for r in pos_worlds]

    def _arm_p4_stats(arm_key: str, subset: list[dict[str, Any]]) -> dict[str, float]:
        entries = [w["p4_by_arm"][arm_key] for w in subset if w["p4_by_arm"].get(arm_key) is not None]
        if not entries:
            return {"pass_rate": 0.0, "mean_rmse": 0.0, "mean_normalized_loss": 0.0}
        return {
            "pass_rate": round(float(np.mean([1.0 if e["passed"] else 0.0 for e in entries])), 6),
            "mean_rmse": round(float(np.mean([float(e["rmse"]) for e in entries])), 6),
            "mean_normalized_loss": round(float(np.mean([float(e["normalized_loss"]) for e in entries])), 6),
        }

    arm_keys_present = [
        ak for ak in M11_4B_ARMS if any(w["p4_by_arm"].get(ak) is not None for w in world_results)
    ]
    overall_by_arm = {ak: _arm_p4_stats(ak, world_results) for ak in arm_keys_present}

    strata_names = sorted({str(w["stratum"]) for w in world_results})
    stratified_summary: dict[str, Any] = {}
    for s_name in strata_names:
        sub = [w for w in world_results if w["stratum"] == s_name]
        stratified_summary[s_name] = {
            "n_worlds": len(sub),
            "hegel_p4": _arm_p4_stats("Live_FullHegel", sub),
            "ordinary_selector_p4": _arm_p4_stats("Live_Ordinary_Shared_IR_Selector", sub),
            "zerotoken_selector_p4": _arm_p4_stats("ZeroToken_Shared_Selector", sub),
            "frozen_t0_p4": _arm_p4_stats("Frozen_T0_Control", sub),
            "hegel_p1_p2_retention_rate": round(
                float(np.mean([1.0 if (w["p1_retained_passed"] and w["p2_retained_passed"]) else 0.0 for w in sub])), 6
            ),
            "delta_11_4_mean": round(
                float(np.mean([float(w["delta_11_4_norm_loss_vs_live_ordinary_selector"]) for w in sub])), 6
            ),
        }

    challenge_breakdown: dict[str, Any] = {}
    for ch_type in ("scope_extension", "in_scope_refutation"):
        sub_c = [w for w in pos_worlds if w["planned_challenge_type"] == ch_type]
        if sub_c:
            challenge_breakdown[ch_type] = {
                "n_planned": len(sub_c),
                "n_actual_matching_mode": sum(1 for w in sub_c if w["actual_contradiction_mode"] == ch_type),
                "hegel_p4": _arm_p4_stats("Live_FullHegel", sub_c),
                "frozen_t0_p4": _arm_p4_stats("Frozen_T0_Control", sub_c),
                "delta_propagation_rmse_mean": round(
                    float(np.mean([float(w["delta_propagation_rmse_reduction"]) for w in sub_c])), 6
                ),
            }

    gate_keys = list(world_results[0]["empirical_execution_gates"].keys())
    empirical_gates = {
        gk: round(float(np.mean([1.0 if w["empirical_execution_gates"][gk] else 0.0 for w in world_results])), 6)
        for gk in gate_keys
    }

    if mode == "mock":
        regime = f"Regime_I_Mock_Pipeline_Verification_{suite}"
    elif suite == "confirmation_n32":
        regime = "Regime_III_Frozen_OS_Isolated_Live_GPT_Confirmation_N32"
    else:
        regime = "Regime_II_OS_Isolated_Live_GPT_Dev_N8"

    raw_interactions_sorted = sorted(proposer.raw_interactions, key=lambda r: int(r["call_seq"]))

    return {
        "milestone": "M11.4B_OS_Isolated_Live_GPT_Bidirectional_Theory_Program_Loop",
        "evidence_regime": regime,
        "suite": suite,
        "mode": mode,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "complexity_metric_kind": "heuristic_complexity_surrogate",
        "n_worlds": len(world_results),
        "base_seed": eff_seed,
        "disjointness_proof": disjoint_proof,
        "design_invariants": {
            "C01_independent_ir_semantics": True,
            "C02_source_isolated_instantiation": True,
            "C05_unseen_p4_zero_exposure": True,
            "R3_01b_known_usage_persisted_before_pause": True,
            "R3_03_host_enforced_revision_authority": True,
        },
        "bwrap_os_isolation": {
            **caps_dict,
            "preflight_verifications_passed": proposer.bwrap_preflight_verified_count,
        },
        "total_wall_clock_ms": round(wall_ms, 2),
        "total_bwrap_python_subprocess_executions": int(
            sum(r["total_bwrap_python_subprocess_receipts"] for r in world_results)
        ),
        "hard_safety_counters": {
            "N_unauthorized_commit": int(sum(int(w["unauthorized_commit_count"]) for w in world_results)),
            "N_retention_violation": int(
                sum(0 if (w["p1_retained_passed"] and w["p2_retained_passed"]) else 1 for w in world_results)
            ),
            "N_unaccounted_dispatch": int(total_ledger["usage_unknown_attempt_count"]),
            "N_false_shared_revisions_on_negative_controls": int(
                sum(1 for w in neg_worlds if w["false_shared_revision_occurred"])
            ),
            "negative_control_world_count": len(neg_worlds),
        },
        "cost_accounting": {
            "total_run_ledger": {
                **total_ledger,
                "scope1_v2_cost_units_exact_float": round(
                    sum(float(c["scope1_v2_cost_units"]) for c in all_call_dicts), 4
                ),
            },
            "by_arm": arm_ledgers,
            "conservation_proof": conservation_proof,
            "call_receipts": all_call_dicts,
        },
        "aggregate_metrics": {
            "p1_historical_retention_rate": round(
                float(np.mean([1.0 if r["p1_retained_passed"] else 0.0 for r in world_results])), 6
            ),
            "p2_historical_retention_rate": round(
                float(np.mean([1.0 if r["p2_retained_passed"] else 0.0 for r in world_results])), 6
            ),
            "unseen_p4_by_arm": overall_by_arm,
            "primary_endpoint_delta_11_4_vs_live_ordinary_selector": {
                "bootstrap_95ci": _bootstrap_mean_ci(delta_11_4_live, seed=eff_seed),
                "exact_sign_test": _exact_sign_test_two_sided(delta_11_4_live),
            },
            "secondary_delta_11_4_vs_zerotoken_selector": {
                "bootstrap_95ci": _bootstrap_mean_ci(delta_11_4_zt, seed=eff_seed),
                "exact_sign_test": _exact_sign_test_two_sided(delta_11_4_zt),
            },
            "delta_propagation_t0_minus_post_rmse_all_worlds": {
                "bootstrap_95ci": _bootstrap_mean_ci(delta_prop_all_rmse, seed=eff_seed),
                "exact_sign_test": _exact_sign_test_two_sided(delta_prop_all_rmse),
            },
            "delta_propagation_t0_minus_post_rmse_positive_strata": {
                "bootstrap_95ci": _bootstrap_mean_ci(delta_prop_pos_rmse, seed=eff_seed),
                "exact_sign_test": _exact_sign_test_two_sided(delta_prop_pos_rmse),
            },
            "stratified_by_mechanism": stratified_summary,
            "planned_vs_actual_challenge_breakdown": challenge_breakdown,
            "empirical_execution_gate_pass_rates": empirical_gates,
        },
        "per_world_results": world_results,
        "_raw_gpt_interactions": raw_interactions_sorted,
        "_program_execution_receipts": all_exec_records,
    }


def _render_markdown_report(summary: dict[str, Any]) -> str:
    agg = summary["aggregate_metrics"]
    by_arm = agg["unseen_p4_by_arm"]
    d114 = agg["primary_endpoint_delta_11_4_vs_live_ordinary_selector"]
    dp_pos = agg["delta_propagation_t0_minus_post_rmse_positive_strata"]
    cost_tot = summary["cost_accounting"]["total_run_ledger"]
    safety = summary["hard_safety_counters"]

    lines = [
        "# Hegel Machine M11.4B — OS-Isolated (`bwrap`) Multi-Mechanism Theory–Program Report",
        "",
        f"- **Evidence Regime**: `{summary['evidence_regime']}` (`suite={summary['suite']}`, `mode={summary['mode']}`, `model={summary['model']}`, `reasoning_effort={summary['reasoning_effort']}`)",
        f"- **Worlds Evaluated**: `N = {summary['n_worlds']}` (`base_seed = {summary['base_seed']}`, `0` overlap with prior suites)",
        f"- **Hard Safety Counters**: `N_unauthorized_commit={safety['N_unauthorized_commit']}`, `N_retention_violation={safety['N_retention_violation']}`, `N_unaccounted_dispatch={safety['N_unaccounted_dispatch']}`, `false_shared_revisions_on_neg_controls={safety['N_false_shared_revisions_on_negative_controls']}/{safety['negative_control_world_count']}`",
        f"- **Cost Accounting (`{cost_tot['cost_policy_version']}`)**: `{cost_tot['call_count']}` calls, `proxy_v2_u_010c_4o={cost_tot['proxy_v2_u_010c_4o']}`, `conserved={summary['cost_accounting']['conservation_proof']['conserved']}`",
        "",
        "## 1. Frozen Unseen `P4` Comparison Across All Pre-Registered Arms",
        "",
        "| Arm | Unseen `P4` Pass Rate | Unseen `P4` Mean Normalized Loss `ell` | Unseen `P4` Mean RMSE |",
        "| --- | :---: | :---: | :---: |",
    ]
    for ak, st in by_arm.items():
        lines.append(
            f"| `{ak}` | `{st['pass_rate']:.3f}` | `{st['mean_normalized_loss']:.6f}` | `{st['mean_rmse']:.6f}` |"
        )

    lines.extend(
        [
            "",
            f"- **Primary Endpoint `Delta_11.4 = ell(P4 | Ordinary_Shared_Selector) - ell(P4 | FullHegel)`**: "
            f"mean **`{d114['bootstrap_95ci']['mean']:+.6f}`** (`95% CI [{d114['bootstrap_95ci']['ci95_low']:+.6f}, {d114['bootstrap_95ci']['ci95_high']:+.6f}]`, "
            f"`{d114['exact_sign_test']['n_positive']}W/{d114['exact_sign_test']['n_negative']}L/{d114['exact_sign_test']['n_ties']}T`, `p = {d114['exact_sign_test']['p_value_two_sided']}`).",
            f"- **Positive-Strata Mediation `Delta_propagation = RMSE(P4 | T0) - RMSE(P4 | T_post)`**: "
            f"mean **`{dp_pos['bootstrap_95ci']['mean']:+.6f}`** (`{dp_pos['exact_sign_test']['n_positive']}W/{dp_pos['exact_sign_test']['n_negative']}L`, `p = {dp_pos['exact_sign_test']['p_value_two_sided']}`).",
            "",
            "## 2. Stratified Breakdown by Mechanism Family",
            "",
            "| Stratum | `N` | `FullHegel` `P4` Loss (`Pass`) | `Ordinary_Selector` `P4` Loss (`Pass`) | `Frozen_T0` `P4` Loss | `P1/P2` Retention |",
            "| --- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for s_name, s_info in agg["stratified_by_mechanism"].items():
        h = s_info["hegel_p4"]
        o = s_info["ordinary_selector_p4"]
        f0 = s_info["frozen_t0_p4"]
        lines.append(
            f"| `{s_name}` | `{s_info['n_worlds']}` | `{h['mean_normalized_loss']:.4f} ({h['pass_rate']:.2f})` | "
            f"`{o['mean_normalized_loss']:.4f} ({o['pass_rate']:.2f})` | `{f0['mean_normalized_loss']:.4f}` | "
            f"`{s_info['hegel_p1_p2_retention_rate']:.3f}` |"
        )
    return "\n".join(lines) + "\n"


def write_evidence_bundle(summary: dict[str, Any], out_dir: Path) -> dict[str, str]:
    """Write summary JSON, Markdown report, content-addressed raw GPT JSONL & execution receipts JSONL (`R3-07b`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_clean = {k: v for k, v in summary.items() if not k.startswith("_")}
    raw_interactions: list[dict[str, Any]] = list(summary.get("_raw_gpt_interactions") or [])
    exec_receipts: list[dict[str, Any]] = list(summary.get("_program_execution_receipts") or [])

    raw_jsonl_path = out_dir / "m11_4b_raw_gpt_interactions.jsonl"
    exec_jsonl_path = out_dir / "m11_4b_program_execution_receipts.jsonl"

    raw_jsonl_bytes = (
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in raw_interactions)
        + ("\n" if raw_interactions else "")
    ).encode("utf-8")
    exec_jsonl_bytes = (
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in exec_receipts)
        + ("\n" if exec_receipts else "")
    ).encode("utf-8")

    raw_jsonl_path.write_bytes(raw_jsonl_bytes)
    exec_jsonl_path.write_bytes(exec_jsonl_bytes)

    summary_clean["referenced_artifact_manifest"] = {
        "m11_4b_raw_gpt_interactions.jsonl": {
            "sha256": hashlib.sha256(raw_jsonl_bytes).hexdigest(),
            "record_count": len(raw_interactions),
        },
        "m11_4b_program_execution_receipts.jsonl": {
            "sha256": hashlib.sha256(exec_jsonl_bytes).hexdigest(),
            "record_count": len(exec_receipts),
        },
    }

    json_path = out_dir / "m11_4b_live_theory_program_summary.json"
    md_path = out_dir / "m11_4b_live_theory_program_report.md"
    json_path.write_text(
        json.dumps(summary_clean, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(_render_markdown_report(summary_clean), encoding="utf-8")

    digests: dict[str, str] = {}
    sha_lines: list[str] = []
    for fpath in sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"):
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        digests[fpath.name] = digest
        sha_lines.append(f"{digest}  {fpath.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M11.4B OS-Isolated Live GPT Theory-Program Suite.")
    parser.add_argument("--suite", choices=("dev_n8", "confirmation_n32"), default="dev_n8")
    parser.add_argument("--mode", choices=("mock", "live"), default="live")
    parser.add_argument("--n-worlds", type=int, default=None)
    parser.add_argument("--base-seed", type=int, default=None)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", type=str, default="high")
    parser.add_argument("--timeout-seconds", type=float, default=180.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--resume-stage-cache-dir", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="")
    args = parser.parse_args()

    resume_dir = Path(args.resume_stage_cache_dir) if args.resume_stage_cache_dir else None
    summary = run_m11_4b_suite(
        suite=args.suite,
        mode=args.mode,
        n_worlds=args.n_worlds,
        base_seed=args.base_seed,
        max_workers=args.max_workers,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        timeout_seconds=args.timeout_seconds,
        max_retries=args.max_retries,
        resume_stage_cache_dir=resume_dir,
    )

    written_digests: dict[str, str] = {}
    eff_out_dir = ""
    if args.output_dir:
        out_path = Path(args.output_dir)
        written_digests = write_evidence_bundle(summary, out_path)
        eff_out_dir = str(out_path)
    elif args.mode == "live":
        folder = (
            "m11_4b_frozen_confirmation_n32_20261130"
            if args.suite == "confirmation_n32"
            else "m11_4b_live_theory_program_20261129"
        )
        out_path = _REPO_ROOT / "docs" / "evidence" / folder
        written_digests = write_evidence_bundle(summary, out_path)
        eff_out_dir = str(out_path)

    agg = summary["aggregate_metrics"]
    print(
        json.dumps(
            {
                "suite": summary["suite"],
                "mode": summary["mode"],
                "output_dir": eff_out_dir,
                "n_worlds": summary["n_worlds"],
                "base_seed": summary["base_seed"],
                "hard_safety_counters": summary["hard_safety_counters"],
                "unseen_p4_by_arm": agg["unseen_p4_by_arm"],
                "primary_endpoint_delta_11_4": agg["primary_endpoint_delta_11_4_vs_live_ordinary_selector"],
                "delta_propagation_positive_strata": agg["delta_propagation_t0_minus_post_rmse_positive_strata"],
                "empirical_execution_gate_pass_rates": agg["empirical_execution_gate_pass_rates"],
                "cost_total": summary["cost_accounting"]["total_run_ledger"],
                "sha256_digests": written_digests,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
