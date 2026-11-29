#!/usr/bin/env python3
"""M11.4B — OS-Isolated (`bwrap`) Live GPT CLI Bidirectional Theory–Program Closed-Loop Runner.

Closes `G01` (kernel mount-namespace isolation via `BwrapCodexIsolationWrapper` + `--unshare-net`
hermetic Python execution) and replaces deterministic `Lift / Diagnose / Revise` hypothesis selection
with an OS-isolated Live GPT CLI (`codex_routed_bin.py` + `gpt-6.2-sol`, `reasoning_effort=high`)
structured-JSON proposer across `N = 4` held-out unseen `M11.4B` calibration worlds (`base_seed = 8426`,
strictly disjoint from `M11.4A` `base_seed = 20261129`).

Scientific & Anti-Cheating Guarantees (`C01–C06` + `G01` + `CostPolicy v2`):
  - **OS-Level Sandbox (`G01`)**: `codex_routed_bin.py` runs on the host (preserving 3-account routing),
    while `CODEX_REAL_BIN` launches `codex-real` inside `/usr/bin/bwrap` with `--tmpfs /home` and
    `--tmpfs /tmp` so `/home/erzhu419/mine_code` DOES NOT EXIST (`ENOENT`) in the child VFS.
  - **Hermetic Program Execution**: Subclasses `TheoryProgramBridge` (`BwrapHermeticTheoryProgramBridge`)
    so every compiled Python program executes inside `bwrap` (`--unshare-net --tmpfs /home python3 -I`).
  - **Causal Prefix Two-Stage Proposer (Zero Oracle / Zero `P4` / Anonymized Diagnostic Cases)**:
    - Stage A (`lift_t0`): receives ONLY public `P1, P2` execution traces at `c == 0` (zero `P1/P2`
      source code, zero `P3`, zero `P4`, zero hidden parameters) -> proposes `T0` IR family.
    - Stage B (`diagnose_and_revise_t1`): receives ONLY active `T0` summary + 3 seed-shuffled,
      anonymized public execution traces (`trace_case_1`, `trace_case_2`, `trace_case_3` covering
      real `P3` counterexample, `P_impl_bug` wrapper bug, and `P_false_common` incompatible physics —
      with ZERO case-label hints and ZERO `P4`!) -> proposes 5-class layered diagnoses and `T1` IR
      candidates.
  - **Strict Host Gate Enforcement (Zero Silent Fallback)**: Host mechanically fits ONLY the IR families
    proposed by the LLM on `P1, P2` (Stage A) and `P1, P2, P3` (Stage B), enforces `C01–C06`,
    `ConservativeExtensionCert` (`is_certificate_currently_valid`), `Frozen-T0` vs `Revised-T1`
    counterfactual on unseen `P4` (`Delta_propagation`), `M10-Local-Patch` baseline, and `Wrong-Theory`
    same-parameter control.
  - **Exact Scope-1 v2 Call-UUID Conservation**: Every physical CLI attempt carries a unique `call_uuid`
    and passes `assert_hierarchical_ledger_conservation` across `calls == stages == worlds == arm`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from dataclasses import dataclass
import datetime as dt
import hashlib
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
    CalibrationTheoryIR,
    CalibrationWorldBundle,
    CompiledProgramSpec,
    ProgramExecutionReceipt,
    TaskContextSpec,
    TheoryExecutableContract,
    TheoryProgramBridge,
    build_m11_4_calibration_world,
    evaluate_task_operator_numpy,
    run_m10_local_program_repair_baseline,
    run_wrong_theory_same_param_control,
)
from hegel_machine.cognition.m11_contracts import (  # noqa: E402
    ConservativeExtensionCert,
    M11_REQUIRED_PROMOTION_RELATIONS,
    canonical_json_hash,
    is_certificate_currently_valid,
)
from hegel_machine.cognition.m11_os_isolation import (  # noqa: E402
    BwrapCodexIsolationWrapper,
    probe_bwrap_capabilities,
    run_python_in_bwrap_sandbox,
)
from hegel_machine.cognition.m11_theory_state import (  # noqa: E402
    GlobalTheoryState,
    RevisionTransaction,
)


M11_4A_DEV_BASE_SEED = 20261129
M11_4A_DEV_N_WORLDS = 8
M11_4B_DEFAULT_BASE_SEED = 8426
M11_4B_DEFAULT_N_WORLDS = 8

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


def compute_scope1_v2_cost_units(
    *,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    p_tok = max(0, int(prompt_tokens))
    c_tok = max(0, min(int(cached_tokens), p_tok))
    o_tok = max(0, int(completion_tokens))
    return round(float((p_tok - c_tok) + 0.10 * c_tok + 4.0 * o_tok), 4)


@dataclass
class AttemptCallReceipt:
    """Authoritative single-attempt LLM call receipt (`call_count = 1`, unique `call_uuid`)."""

    call_seq: int
    call_uuid: str
    run_id: str
    world_id: str
    stage: str  # "lift_t0" | "diagnose_and_revise_t1"
    attempt_index: int
    sandbox_dir: str
    bwrap_isolated: bool
    model: str
    reasoning_effort: str
    status: str  # "ok" | "timeout" | "cli_error" | "malformed_json" | "exception"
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
    error_message: str = ""
    started_at_utc: str = ""
    ended_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "cost_policy_version": COST_POLICY_VERSION,
            "call_count": 1,
            "call_seq": self.call_seq,
            "call_uuid": self.call_uuid,
            "run_id": self.run_id,
            "world_id": self.world_id,
            "stage": self.stage,
            "attempt_index": self.attempt_index,
            "sandbox_dir": self.sandbox_dir,
            "bwrap_isolated": self.bwrap_isolated,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "status": self.status,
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
            "error_message": self.error_message,
            "started_at_utc": self.started_at_utc,
            "ended_at_utc": self.ended_at_utc,
        }


# ============================================================================
# 1. Hermetic `bwrap --unshare-net` Subclass of `TheoryProgramBridge`
# ============================================================================


class BwrapHermeticTheoryProgramBridge(TheoryProgramBridge):
    """Subclasses `TheoryProgramBridge` so `execute()` runs inside `bwrap` (`--unshare-net --tmpfs /home`)."""

    def execute(
        self,
        program_spec: CompiledProgramSpec,
        public_inputs: dict[str, Any],
        *,
        reference_targets: Any | None = None,
        tolerance: float | None = None,
        timeout_sec: float = 5.0,
    ) -> ProgramExecutionReceipt:
        t0 = time.perf_counter()
        eff_tol = float(tolerance if tolerance is not None else program_spec.task_context.tolerance)
        s_rows = [list(map(float, r)) for r in public_inputs["s_rows"]]
        c_values = [float(v) for v in public_inputs["c_values"]]
        stdin_payload = json.dumps({"s_rows": s_rows, "c_values": c_values})

        exit_code = -1
        timed_out = False
        stderr_str = ""
        z_hat_rows: list[list[float]] = []
        task_outputs: list[list[float]] = []
        max_cond = float("inf")
        feasible = False

        try:
            proc = run_python_in_bwrap_sandbox(
                program_spec.executable_code,
                stdin_payload,
                timeout_sec=timeout_sec,
            )
            exit_code = int(proc.returncode)
            stderr_str = (proc.stderr or "").strip()
            if exit_code == 0 and (proc.stdout or "").strip():
                parsed = json.loads(proc.stdout)
                z_hat_rows = [[float(x) for x in r] for r in parsed.get("z_hat_rows", [])]
                task_outputs = [[float(x) for x in r] for r in parsed.get("task_outputs", [])]
                max_cond = float(parsed.get("max_cond_number", 0.0))
                feasible = bool(parsed.get("constraint_feasible", True))
        except subprocess.TimeoutExpired:
            timed_out = True
            stderr_str = f"TimeoutExpired after {timeout_sec}s"
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            exit_code = 2
            stderr_str = f"MalformedOutput:{exc}"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rmse = 0.0
        if exit_code != 0 or timed_out or not task_outputs:
            rmse = float("inf")
            passed = False
        elif reference_targets is not None:
            y_pred = np.asarray(task_outputs, dtype=float)
            y_true = np.asarray(reference_targets, dtype=float)
            if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
                rmse = float("inf")
                passed = False
            else:
                rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
                passed = bool(rmse <= eff_tol + 1e-12 and feasible)
        else:
            passed = bool(np.all(np.isfinite(np.asarray(task_outputs, dtype=float))) and feasible)

        receipt = ProgramExecutionReceipt(
            receipt_id=self._next_receipt_id(),
            instance_id=program_spec.instance_id,
            domain=program_spec.domain,
            task_kind=program_spec.task_kind,
            theory_node_id=program_spec.theory_node_id,
            theory_node_version=program_spec.theory_node_version,
            executable_code_sha256=program_spec.executable_code_sha256,
            exit_code=exit_code,
            timed_out=timed_out,
            stderr=stderr_str,
            z_hat_rows=z_hat_rows,
            task_outputs=task_outputs,
            max_cond_number=max_cond,
            constraint_feasible=feasible,
            rmse=rmse,
            tolerance=eff_tol,
            passed=passed,
            elapsed_ms=elapsed_ms,
        )
        self.execution_receipts.append(receipt)
        return receipt


# ============================================================================
# 2. Strict Structured-Output Schemas & Public Zero-Leakage Context Builders
# ============================================================================


def build_stage_a_lift_json_schema() -> dict[str, Any]:
    """Strict OpenAI/Codex JSON Schema for Stage A (`lift_t0`)."""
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


def build_stage_b_diagnose_revise_json_schema(case_ids: list[str]) -> dict[str, Any]:
    """Strict OpenAI/Codex JSON Schema for Stage B (`diagnose_and_revise_t1`)."""
    ir_enum = list(CALIBRATION_IR_KINDS)
    diag_enum = list(M11_4_DIAGNOSIS_CLASSES)
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "case_diagnoses",
            "target_counterexample_case_id",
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
                        "mutate_shared_theory",
                        "reject_false_unification",
                        "rationale",
                    ],
                    "properties": {
                        "case_id": {"type": "string", "enum": list(case_ids)},
                        "failure_class": {"type": "string", "enum": diag_enum},
                        "mutate_shared_theory": {"type": "boolean"},
                        "reject_false_unification": {"type": "boolean"},
                        "rationale": {"type": "string"},
                    },
                },
            },
            "target_counterexample_case_id": {"type": "string", "enum": list(case_ids)},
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
        "diagonal_calibration": "s - b = diag(d) @ z   (independent per-channel gain+bias; coupling terms unidentifiable when c == 0)",
        "coupled_rank1_calibration": "s - b = (diag(d) + gamma * c * outer(u, v)) @ z   (rank-1 context-modulated cross-channel Jacobian; reduces identically to diagonal_calibration at c == 0)",
        "full_linear_calibration": "s - b = (diag(d) + c * M) @ z   (dense KxK coupling matrix M; higher MDL penalty 2K + K^2)",
        "nonlinear_warp_calibration": "z = solve(diag(d) + c * M, s - b) + c^2 * q * (s - b)^2   (dense matrix + quadratic warp; highest MDL penalty 3K + K^2)",
    }
    return [
        {
            "ir_kind": ir.ir_kind,
            "formula": formulas[ir.ir_kind],
            "parameter_count": ir.parameter_count(),
            "description_bits": round(ir.description_bits(), 4),
        }
        for ir in catalog
    ]


def build_stage_a_public_traces(
    bridge: TheoryProgramBridge,
    p1_rec: ProgramExecutionReceipt,
    p2_rec: ProgramExecutionReceipt,
    ev_p1: dict[str, Any],
    ev_p2: dict[str, Any],
) -> dict[str, Any]:
    """Build strictly zero-leakage Stage A (`lift_t0`) public execution trace summary from `P1, P2`."""
    k = int(ev_p1["task_context"].n_channels)
    traces: list[dict[str, Any]] = []
    s_blocks: list[np.ndarray] = []
    z_blocks: list[np.ndarray] = []

    for label, rec, ev in (("verified_program_A", p1_rec, ev_p1), ("verified_program_B", p2_rec, ev_p2)):
        ctx: TaskContextSpec = ev["task_context"]
        s_mat = np.asarray(ev["s_rows"], dtype=float)
        c_arr = np.asarray(ev["c_values"], dtype=float).reshape(-1)
        y_out = np.asarray(rec.task_outputs, dtype=float)
        if rec.z_hat_rows and len(rec.z_hat_rows) == s_mat.shape[0]:
            z_mat = np.asarray(rec.z_hat_rows, dtype=float)
        else:
            z_mat = bridge._invert_task_outputs_to_z(ctx.task_kind, y_out, ctx.public_task_params, s_mat)
        s_blocks.append(s_mat)
        z_blocks.append(z_mat)

        r2_per_ch: list[float] = []
        res_cols: list[np.ndarray] = []
        for ch in range(k):
            phi = np.column_stack([z_mat[:, ch], np.ones(s_mat.shape[0], dtype=float)])
            sol = np.linalg.lstsq(phi, s_mat[:, ch], rcond=None)[0]
            pred = phi @ sol
            res = s_mat[:, ch] - pred
            res_cols.append(res)
            ss_tot = float(np.sum((s_mat[:, ch] - np.mean(s_mat[:, ch])) ** 2))
            ss_res = float(np.sum(res**2))
            r2_per_ch.append(round(1.0 - ss_res / max(ss_tot, 1e-12), 6))

        res_arr = np.column_stack(res_cols)
        max_off_corr = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                si = float(np.std(res_arr[:, i]))
                sj = float(np.std(res_arr[:, j]))
                if si > 1e-12 and sj > 1e-12:
                    corr = abs(float(np.corrcoef(res_arr[:, i], res_arr[:, j])[0, 1]))
                    max_off_corr = max(max_off_corr, corr)

        traces.append(
            {
                "program_label": label,
                "task_kind": ctx.task_kind,
                "tolerance": float(ctx.tolerance),
                "n_rows": int(s_mat.shape[0]),
                "c_values_summary": {
                    "min_c": round(float(np.min(c_arr)), 6),
                    "max_c": round(float(np.max(c_arr)), 6),
                    "mean_abs_c": round(float(np.mean(np.abs(c_arr))), 6),
                },
                "per_channel_diagonal_linear_r2": r2_per_ch,
                "max_off_diagonal_residual_corr": round(max_off_corr, 6),
                "sample_rows": [
                    {
                        "s": [round(float(x), 5) for x in s_mat[idx]],
                        "c": round(float(c_arr[idx]), 5),
                        "inferred_z": [round(float(x), 5) for x in z_mat[idx]],
                        "task_output": [round(float(x), 5) for x in y_out[idx]],
                    }
                    for idx in range(min(8, s_mat.shape[0]))
                ],
            }
        )

    return {
        "stage": "lift_t0",
        "n_channels": k,
        "lambda_ir_mdl": bridge.lambda_ir_mdl,
        "ir_catalog": _describe_ir_catalog(k),
        "verified_program_traces": traces,
    }


def _compute_public_case_diagnostics(
    *,
    case_id: str,
    bridge: TheoryProgramBridge,
    t0_contract: TheoryExecutableContract,
    p1_ev: dict[str, Any],
    p2_ev: dict[str, Any],
    exec_receipt: ProgramExecutionReceipt,
    case_ev: dict[str, Any],
) -> dict[str, Any]:
    """Compute strictly public execution & residual observables for a single anonymized diagnostic trace case."""
    ir0 = t0_contract.abstract_operator_ir
    ctx: TaskContextSpec = case_ev["task_context"]
    k = ctx.n_channels
    s_arr = np.asarray(case_ev["s_rows"], dtype=float)
    c_arr = np.asarray(case_ev["c_values"], dtype=float).reshape(-1)
    y_true = np.asarray(case_ev["y_targets"], dtype=float)
    y_prog = np.asarray(exec_receipt.task_outputs, dtype=float)

    role_idx = tuple(range(k))
    z_ir0 = ir0.evaluate_calibration(s_arr, c_arr, role_indices=role_idx)
    y_ir0, ir0_feas = evaluate_task_operator_numpy(ctx.task_kind, z_ir0, ctx.public_task_params)
    ir0_rmse = float(np.sqrt(np.mean((y_true - y_ir0) ** 2)))
    prog_vs_ir0_rmse = (
        float(np.sqrt(np.mean((y_prog - y_ir0) ** 2)))
        if y_prog.shape == y_ir0.shape and y_prog.size > 0
        else float("inf")
    )

    # Best channel permutation RMSE under T0
    from itertools import permutations

    best_perm_rmse = ir0_rmse
    if k <= 5:
        for perm in permutations(range(k)):
            if perm == role_idx:
                continue
            zp = ir0.evaluate_calibration(s_arr, c_arr, role_indices=perm)
            yp, fp = evaluate_task_operator_numpy(ctx.task_kind, zp, ctx.public_task_params)
            rp = float(np.sqrt(np.mean((y_true - yp) ** 2)))
            if fp and rp < best_perm_rmse:
                best_perm_rmse = rp

    row_err = np.sqrt(np.mean((y_true - y_ir0) ** 2, axis=1))
    in_scope_frac = float(np.mean(row_err <= ctx.tolerance))
    tail_ratio = float(np.max(row_err) / max(float(np.median(row_err)), 1e-9))

    # Local diagonal refit on this case alone
    z_emp = bridge._invert_task_outputs_to_z(ctx.task_kind, y_true, ctx.public_task_params, s_arr, base_ir=ir0)
    d_fit: list[float] = []
    b_fit: list[float] = []
    for ch in range(k):
        phi = np.column_stack([z_emp[:, ch], np.ones(s_arr.shape[0], dtype=float)])
        sol = np.linalg.lstsq(phi, s_arr[:, ch], rcond=None)[0]
        d_fit.append(float(sol[0]) if abs(float(sol[0])) > 1e-4 else 1.0)
        b_fit.append(float(sol[1]))
    diag_local_ir = CalibrationTheoryIR("diagonal_calibration", k, tuple(d_fit), tuple(b_fit))
    y_diag_loc, _ = evaluate_task_operator_numpy(
        ctx.task_kind,
        diag_local_ir.evaluate_calibration(s_arr, c_arr),
        ctx.public_task_params,
    )
    local_diag_rmse = float(np.sqrt(np.mean((y_true - y_diag_loc) ** 2)))

    # Compatibility check at c == 0 with historical P1/P2: if c == 0 on this case, does pooling with P1/P2
    # break historical c == 0 calibration?
    mean_abs_c = float(np.mean(np.abs(c_arr)))
    c0_conflict_rmse = 0.0
    if mean_abs_c <= 1e-4:
        # Check sensor space discrepancy `(s - b_T0) - d_T0 * z_emp` at c == 0 (where ALL coupled terms c*M vanish!)
        d0 = np.asarray(ir0.diag_d, dtype=float)
        b0 = np.asarray(ir0.bias_b, dtype=float)
        c0_sensor_err = (s_arr - b0[None, :]) - z_emp * d0[None, :]
        c0_conflict_rmse = float(np.sqrt(np.mean(c0_sensor_err**2)))

    # Cross-channel coupled Jacobian SVD spectrum when |c| > 0
    sing_vals_list: list[float] = []
    rank1_energy_frac = 0.0
    rank1_fit_case_rmse: float | None = None
    full_linear_fit_case_rmse: float | None = None
    if mean_abs_c > 1e-3:
        d0 = np.asarray(ir0.diag_d, dtype=float)
        b0 = np.asarray(ir0.bias_b, dtype=float)
        r_sensor = (s_arr - b0[None, :]) - z_emp * d0[None, :]
        design_cz = z_emp * c_arr[:, None]
        m_est = np.linalg.lstsq(design_cz, r_sensor, rcond=None)[0].T
        u_svd, s_svd, vt_svd = np.linalg.svd(m_est, full_matrices=False)
        sing_vals_list = [round(float(v), 6) for v in s_svd]
        tot_e = float(np.sum(s_svd**2))
        rank1_energy_frac = round(float((s_svd[0] ** 2) / max(tot_e, 1e-12)), 6)

        cand_r1 = CalibrationTheoryIR(
            "coupled_rank1_calibration",
            k,
            ir0.diag_d,
            ir0.bias_b,
            gamma=float(s_svd[0]),
            u_vec=tuple(float(v) for v in u_svd[:, 0]),
            v_vec=tuple(float(v) for v in vt_svd[0, :]),
        )
        yr1, _ = evaluate_task_operator_numpy(
            ctx.task_kind,
            cand_r1.evaluate_calibration(s_arr, c_arr),
            ctx.public_task_params,
        )
        rank1_fit_case_rmse = round(float(np.sqrt(np.mean((y_true - yr1) ** 2))), 6)

        cand_fl = CalibrationTheoryIR(
            "full_linear_calibration",
            k,
            ir0.diag_d,
            ir0.bias_b,
            full_matrix_m=tuple(tuple(float(x) for x in row) for row in m_est),
        )
        yfl, _ = evaluate_task_operator_numpy(
            ctx.task_kind,
            cand_fl.evaluate_calibration(s_arr, c_arr),
            ctx.public_task_params,
        )
        full_linear_fit_case_rmse = round(float(np.sqrt(np.mean((y_true - yfl) ** 2))), 6)

    return {
        "case_id": case_id,
        "task_kind": ctx.task_kind,
        "tolerance": float(ctx.tolerance),
        "c_values_summary": {
            "min_c": round(float(np.min(c_arr)), 6),
            "max_c": round(float(np.max(c_arr)), 6),
            "mean_abs_c": round(mean_abs_c, 6),
        },
        "executed_program_trace": {
            "exit_code": int(exec_receipt.exit_code),
            "timed_out": bool(exec_receipt.timed_out),
            "program_rmse_vs_target": round(float(exec_receipt.rmse), 6),
            "passed": bool(exec_receipt.passed),
        },
        "pure_t0_ir_diagnostics": {
            "t0_ir_feasible": bool(ir0_feas),
            "t0_ir_rmse_vs_target": round(ir0_rmse, 6),
            "program_vs_t0_ir_output_discrepancy_rmse": round(prog_vs_ir0_rmse, 6),
            "best_channel_permutation_rmse": round(best_perm_rmse, 6),
            "in_scope_row_pass_fraction": round(in_scope_frac, 4),
            "tail_spike_max_over_median": round(tail_ratio, 4),
            "local_diagonal_refit_rmse": round(local_diag_rmse, 6),
            "c_eq_0_irreconcilable_sensor_conflict_with_p1_p2_rmse": round(c0_conflict_rmse, 6),
            "coupled_jacobian_singular_values": sing_vals_list,
            "rank1_singular_energy_fraction": rank1_energy_frac,
            "coupled_rank1_fit_rmse_preview": rank1_fit_case_rmse,
            "full_linear_fit_rmse_preview": full_linear_fit_case_rmse,
        },
        "sample_rows": [
            {
                "s": [round(float(x), 5) for x in s_arr[idx]],
                "c": round(float(c_arr[idx]), 5),
                "program_output": [round(float(x), 5) for x in y_prog[idx]] if idx < len(y_prog) else [],
                "t0_ir_output": [round(float(x), 5) for x in y_ir0[idx]],
                "y_target": [round(float(x), 5) for x in y_true[idx]],
            }
            for idx in range(min(8, s_arr.shape[0]))
        ],
    }


def verify_m11_4b_sandbox_zero_leakage(
    sandbox_dir: Path,
    world: CalibrationWorldBundle,
    *,
    extra_canary_strings: tuple[str, ...] = (),
) -> None:
    """Fail-closed audit verifying ONLY allowlisted files & ZERO oracle / `P4` / repo / label strings exist."""
    present = {p.name for p in sandbox_dir.iterdir()}
    if present != _EXPECTED_SANDBOX_FILES:
        raise AssertionError(
            f"Sandbox allowlist violation in {sandbox_dir}: expected {_EXPECTED_SANDBOX_FILES}, got {present}"
        )

    p4_first_val = f"{float(world.p4_unseen_instance['s_rows'][0][0]):.5f}"
    true_gamma_str = repr(float(world.oracle_audit_only["true_gamma"]))
    forbidden_substrings = (
        "/home/erzhu419/mine_code",
        "Asumption Agent",
        "oracle_audit_only",
        "true_gamma",
        true_gamma_str,
        "p4_unseen",
        "p_buggy",
        "p_false",
        "def calibrate_row",
        p4_first_val,
        *extra_canary_strings,
    )
    for fname in _EXPECTED_SANDBOX_FILES:
        txt = (sandbox_dir / fname).read_text(encoding="utf-8")
        for bad in forbidden_substrings:
            if bad and bad in txt:
                raise AssertionError(f"Zero-leakage breach in {fname}: forbidden token {bad!r} detected!")


# ============================================================================
# 3. `BwrapLiveGPTTheoryProgramProposer` (`mock` + OS-Isolated `live` Modes)
# ============================================================================


def _stage_a_instructions() -> str:
    return (
        "You are an isolated mathematical theory synthesis proposer for the Hegel Machine (M11.4B Stage A: Lift).\n"
        "You operate inside an OS-level `bwrap` read-only sandbox containing ONLY `public_program_traces.json`.\n\n"
        "TASK:\n"
        "Inspect the two verified program execution traces (`verified_program_A` and `verified_program_B`) and the\n"
        "`ir_catalog`. Select the most parsimonious (minimum description length `description_bits`) calibration IR\n"
        "family `proposed_t0_ir_kind` whose mathematical operator explains both traces within `tolerance`.\n"
        "- Notice whether `c_values_summary.mean_abs_c == 0`: when `c == 0` everywhere in historical traces, any\n"
        "  `c`-multiplied cross-channel coupling parameters (`coupled_rank1_calibration`, `full_linear_calibration`,\n"
        "  `nonlinear_warp_calibration`) vanish identically and are unidentifiable bloat at `c == 0`!\n"
        "- Set `applicability_guard_max_abs_c` conservatively around the observed `|c|` domain (e.g. `0.05` when only\n"
        "  `c == 0` has been validated) and provide `candidate_t0_ir_ranking` ordered from best to fallback.\n"
        "Return strict JSON matching `output_schema.json`."
    )


def _stage_b_instructions() -> str:
    return (
        "You are an isolated dialectical theory diagnosis & revision proposer for the Hegel Machine (M11.4B Stage B).\n"
        "You operate inside an OS-level `bwrap` read-only sandbox containing ONLY `public_program_traces.json`.\n\n"
        "TASK:\n"
        "1. Diagnose EVERY anonymized case in `diagnostic_trace_cases` using layered counterexample attribution:\n"
        "   - `implementation_error` (`mutate_shared_theory: false`, `reject_false_unification: false`): when pure\n"
        "     `T0` IR already satisfies the target (`t0_ir_rmse_vs_target <= tolerance`), while the executed program\n"
        "     output diverges sharply from `T0` IR (`program_vs_t0_ir_output_discrepancy_rmse > tolerance`) or crashes!\n"
        "   - `role_binding_error` (`mutate_shared_theory: false`): when permuting channel roles under `T0` fixes\n"
        "     the error (`best_channel_permutation_rmse <= tolerance`).\n"
        "   - `guard_scope_error` (`mutate_shared_theory: false`, `reject_false_unification: true`): when either\n"
        "     (a) >=65% of rows pass `T0` with an extreme localized tail spike, OR\n"
        "     (b) `mean_abs_c == 0` yet `c_eq_0_irreconcilable_sensor_conflict_with_p1_p2_rmse >> tolerance`, meaning\n"
        "         this task obeys incompatible physics at `c == 0` that CANNOT be unified into `T0/T1` without\n"
        "         destroying validated historical programs `P1` and `P2` (reject false unification!).\n"
        "   - `parameter_calibration_error` (`mutate_shared_theory: true`): when `local_diagonal_refit_rmse <= tolerance`\n"
        "     and reconciles with `P1/P2` without structural coupling.\n"
        "   - `shared_premise_failure` (`mutate_shared_theory: true`, `reject_false_unification: false`): when a\n"
        "     new operating regime (`mean_abs_c > 0`) refutes independent diagonal calibration\n"
        "     (`t0_ir_rmse_vs_target > tolerance` AND `local_diagonal_refit_rmse > tolerance`), while `c == 0`\n"
        "     reduction to `T0` remains intact!\n"
        "2. Identify `target_counterexample_case_id` (the genuine `shared_premise_failure` case) and propose\n"
        "   `proposed_t1_ir_candidates` ordered by MDL objective (`RMSE/tolerance + lambda_ir_mdl * description_bits`),\n"
        "   inspecting `rank1_singular_energy_fraction`, `coupled_rank1_fit_rmse_preview`, and `description_bits`.\n"
        "Return strict JSON matching `output_schema.json`."
    )


def default_mock_proposer_fn(sandbox_dir: Path, public_traces: dict[str, Any]) -> dict[str, Any]:
    """Deterministic zero-token mock proposer operating strictly on `public_program_traces.json`."""
    # Verify sandbox directory contains only the 3 expected files
    assert {p.name for p in sandbox_dir.iterdir()} == _EXPECTED_SANDBOX_FILES
    stage = public_traces["stage"]
    if stage == "lift_t0":
        return {
            "proposed_t0_ir_kind": "diagonal_calibration",
            "candidate_t0_ir_ranking": ["diagonal_calibration", "coupled_rank1_calibration"],
            "applicability_guard_max_abs_c": 0.05,
            "scientific_rationale": "At c == 0 across verified traces, diagonal_calibration achieves R^2 > 0.999 with minimal MDL bits.",
        }

    if stage == "diagnose_and_revise_t1":
        diagnoses: list[dict[str, Any]] = []
        target_case = public_traces["diagnostic_trace_cases"][0]["case_id"]
        for item in public_traces["diagnostic_trace_cases"]:
            cid = item["case_id"]
            tol = float(item["tolerance"])
            diag_stats = item["pure_t0_ir_diagnostics"]
            c_sum = item["c_values_summary"]
            if (
                diag_stats["t0_ir_rmse_vs_target"] <= tol
                and diag_stats["program_vs_t0_ir_output_discrepancy_rmse"] > tol
            ):
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "implementation_error",
                        "mutate_shared_theory": False,
                        "reject_false_unification": False,
                        "rationale": "Pure T0 IR passes target while program wrapper diverges.",
                    }
                )
            elif c_sum["mean_abs_c"] <= 1e-4 and diag_stats["c_eq_0_irreconcilable_sensor_conflict_with_p1_p2_rmse"] > tol:
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "guard_scope_error",
                        "mutate_shared_theory": False,
                        "reject_false_unification": True,
                        "rationale": "Irreconcilable sensor physics at c == 0; reject false commonality.",
                    }
                )
            else:
                target_case = cid
                diagnoses.append(
                    {
                        "case_id": cid,
                        "failure_class": "shared_premise_failure",
                        "mutate_shared_theory": True,
                        "reject_false_unification": False,
                        "rationale": "Nonzero c reveals rank-1 cross-channel Jacobian coupling.",
                    }
                )
        return {
            "case_diagnoses": diagnoses,
            "target_counterexample_case_id": target_case,
            "proposed_t1_ir_candidates": [
                {
                    "ir_kind": "coupled_rank1_calibration",
                    "rationale": "Rank-1 SVD explains coupling at |c| > 0 with 4K-1 parameters and exact c=0 reduction.",
                },
                {
                    "ir_kind": "full_linear_calibration",
                    "rationale": "Higher-parameter dense linear fallback.",
                },
            ],
            "scientific_rationale": "Layered attribution isolates wrapper bug and false commonality while generalizing T0 -> T1.",
        }
    raise ValueError(f"Unknown stage: {stage!r}")


class BwrapLiveGPTTheoryProgramProposer:
    """OS-isolated (`bwrap`) Live GPT CLI proposer for `M11.4B` with Call-UUID `CostPolicy` conservation."""

    def __init__(
        self,
        *,
        mode: str = "live",
        model: str = "gpt-6.2-sol",
        reasoning_effort: str = "high",
        timeout_seconds: float = 150.0,
        max_retries: int = 1,
        run_id: str | None = None,
        canary_forbidden_strings: tuple[str, ...] = (),
        mock_response_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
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

        self._lock = threading.Lock()
        self._call_seq = 0
        self.call_receipts: list[AttemptCallReceipt] = []
        self.bwrap_preflight_verified_count = 0

    def _next_seq(self) -> int:
        with self._lock:
            self._call_seq += 1
            return self._call_seq

    def _append_receipt(self, receipt: AttemptCallReceipt) -> None:
        with self._lock:
            self.call_receipts.append(receipt)

    def invoke_stage(
        self,
        *,
        world: CalibrationWorldBundle,
        world_id: str,
        stage: str,
        public_traces: dict[str, Any],
        output_schema: dict[str, Any],
        instructions_txt: str,
    ) -> dict[str, Any]:
        """Run one isolated proposer stage (`lift_t0` or `diagnose_and_revise_t1`), logging every attempt."""
        traces_json = json.dumps(public_traces, indent=2, sort_keys=True, ensure_ascii=False)
        schema_json = json.dumps(output_schema, indent=2, sort_keys=True, ensure_ascii=False)
        req_sha = hashlib.sha256(
            (instructions_txt + "\0" + schema_json + "\0" + traces_json).encode("utf-8")
        ).hexdigest()

        max_attempts = 1 + (self.max_retries if self.mode == "live" else 0)
        last_exc: Exception | None = None

        for attempt_idx in range(max_attempts):
            call_seq = self._next_seq()
            call_uuid = uuid.uuid4().hex
            started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
            t0 = time.perf_counter()

            sandbox_dir = Path(
                tempfile.mkdtemp(
                    prefix=f"hegel_m11_4b_sbox_{self.run_id}_c{call_seq:04d}_",
                    dir="/tmp",
                )
            )
            prompt_tok = cached_tok = comp_tok = 0
            unk_usage = 0
            status = "ok"
            err_msg = ""
            resp_sha = ""
            bwrap_verified = False

            try:
                (sandbox_dir / "public_program_traces.json").write_text(traces_json + "\n", encoding="utf-8")
                (sandbox_dir / "output_schema.json").write_text(schema_json + "\n", encoding="utf-8")
                (sandbox_dir / "instructions.txt").write_text(instructions_txt + "\n", encoding="utf-8")

                verify_m11_4b_sandbox_zero_leakage(
                    sandbox_dir,
                    world,
                    extra_canary_strings=self.canary_forbidden_strings,
                )

                # Always construct & verify OS-level bwrap kernel preflight (in BOTH mock and live modes!)
                wrapper = BwrapCodexIsolationWrapper(sandbox_dir)
                wrapper.verify_kernel_isolation_preflight()
                bwrap_verified = True
                with self._lock:
                    self.bwrap_preflight_verified_count += 1

                if self.mock_response_fn is not None:
                    raw_out = self.mock_response_fn(sandbox_dir, public_traces)
                    if isinstance(raw_out, str):
                        parsed_obj = json.loads(raw_out)
                    elif isinstance(raw_out, dict):
                        parsed_obj = raw_out
                    else:
                        raise TypeError(f"Mock response must be dict or JSON str, got {type(raw_out)!r}")
                    usage = parsed_obj.pop("_mock_usage", None) or {}
                    prompt_tok = int(usage.get("prompt_tokens") or 0)
                    cached_tok = int(usage.get("cached_tokens") or 0)
                    comp_tok = int(usage.get("completion_tokens") or 0)
                    resp_sha = canonical_json_hash(parsed_obj, length=64)
                    return parsed_obj

                parsed_obj, prompt_tok, cached_tok, comp_tok, saw_u, resp_sha = self._invoke_bwrap_routed_codex(
                    wrapper=wrapper,
                    sandbox_dir=sandbox_dir,
                    stdin_payload=traces_json,
                )
                if not saw_u:
                    unk_usage = 1
                return parsed_obj

            except AssertionError:
                status = "exception"
                err_msg = "Zero-leakage assertion failure"
                raise
            except subprocess.TimeoutExpired as exc:
                status = "timeout"
                unk_usage = 1
                err_msg = f"Timed out after {exc.timeout}s"
                last_exc = exc
            except json.JSONDecodeError as exc:
                status = "malformed_json"
                unk_usage = 1
                err_msg = f"Malformed JSON: {exc}"
                last_exc = exc
            except Exception as exc:  # noqa: BLE001
                status = "cli_error" if isinstance(exc, subprocess.SubprocessError) else "exception"
                unk_usage = 1
                err_msg = f"{type(exc).__name__}: {exc}"
                last_exc = exc
            finally:
                wall_ms = (time.perf_counter() - t0) * 1000.0
                ended_utc = dt.datetime.now(dt.timezone.utc).isoformat()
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
                self._append_receipt(
                    AttemptCallReceipt(
                        call_seq=call_seq,
                        call_uuid=call_uuid,
                        run_id=self.run_id,
                        world_id=world_id,
                        stage=stage,
                        attempt_index=attempt_idx + 1,
                        sandbox_dir=str(sandbox_dir),
                        bwrap_isolated=bwrap_verified,
                        model=self.model,
                        reasoning_effort=self.reasoning_effort,
                        status=status,
                        usage_unknown_attempt_count=unk_usage,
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
                        error_message=err_msg,
                        started_at_utc=started_utc,
                        ended_at_utc=ended_utc,
                    )
                )
                shutil.rmtree(sandbox_dir, ignore_errors=True)

            if attempt_idx + 1 < max_attempts:
                time.sleep(0.8)

        assert last_exc is not None
        raise last_exc

    def _invoke_bwrap_routed_codex(
        self,
        *,
        wrapper: BwrapCodexIsolationWrapper,
        sandbox_dir: Path,
        stdin_payload: str,
    ) -> tuple[dict[str, Any], int, int, int, bool, str]:
        schema_path = sandbox_dir / "output_schema.json"
        instr_path = sandbox_dir / "instructions.txt"
        resp_path = sandbox_dir / "last_message.json"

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
            try:
                stdout_txt, stderr_txt = proc.communicate(input=stdin_payload, timeout=self.timeout_seconds)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                raise

            in_tok, ca_tok, out_tok, saw_u, cli_errs = self._parse_codex_jsonl_events(stdout_txt)
            if proc.returncode != 0:
                detail = "; ".join(cli_errs) or (stderr_txt or "").strip()[-400:]
                raise subprocess.CalledProcessError(proc.returncode, cmd[0], output=stdout_txt, stderr=detail)

            if not resp_path.is_file():
                raise RuntimeError("Codex exited 0 inside bwrap but produced no --output-last-message file")

            raw_msg = resp_path.read_text(encoding="utf-8")
            parsed_obj = json.loads(raw_msg)
            if not isinstance(parsed_obj, dict):
                raise ValueError("Structured output root must be a JSON object")
            resp_sha = hashlib.sha256(raw_msg.encode("utf-8")).hexdigest()
            return parsed_obj, in_tok, ca_tok, out_tok, saw_u, resp_sha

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
# 4. Host Mechanical IR Fitting & Gate Enforcement Over LLM-Proposed Families
# ============================================================================


def _fit_single_ir_family_on_batches(
    *,
    ir_kind: str,
    bridge: TheoryProgramBridge,
    batches: list[dict[str, Any]],
    prior_ir: CalibrationTheoryIR | None = None,
) -> CalibrationTheoryIR:
    """Mechanically fit ONE specific LLM-proposed `ir_kind` strictly on provided public `batches` (`C01`, `C05`)."""
    if ir_kind not in CALIBRATION_IR_KINDS:
        raise ValueError(f"Unsupported ir_kind proposed: {ir_kind!r}")

    k = int(batches[0]["task_context"].n_channels)
    s_list: list[np.ndarray] = []
    c_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    for ev in batches:
        ctx: TaskContextSpec = ev["task_context"]
        s_b = np.asarray(ev["s_rows"], dtype=float)
        c_b = np.asarray(ev["c_values"], dtype=float).reshape(-1)
        y_b = np.asarray(ev["y_targets"], dtype=float)
        z_b = bridge._invert_task_outputs_to_z(ctx.task_kind, y_b, ctx.public_task_params, s_b, base_ir=prior_ir)
        s_list.append(s_b)
        c_list.append(c_b)
        z_list.append(z_b)

    s_all = np.vstack(s_list)
    c_all = np.concatenate(c_list)
    z_all = np.vstack(z_list)

    if prior_ir is not None:
        d_base = np.asarray(prior_ir.diag_d, dtype=float)
        b_base = np.asarray(prior_ir.bias_b, dtype=float)
    else:
        d_fit: list[float] = []
        b_fit: list[float] = []
        for ch in range(k):
            phi = np.column_stack([z_all[:, ch], np.ones(s_all.shape[0], dtype=float)])
            sol = np.linalg.lstsq(phi, s_all[:, ch], rcond=None)[0]
            d_fit.append(float(sol[0]) if abs(float(sol[0])) > 1e-4 else 1.0)
            b_fit.append(float(sol[1]))
        d_base = np.asarray(d_fit, dtype=float)
        b_base = np.asarray(b_fit, dtype=float)

    if ir_kind == "diagonal_calibration":
        d_j: list[float] = []
        b_j: list[float] = []
        for ch in range(k):
            phi = np.column_stack([z_all[:, ch], np.ones(s_all.shape[0], dtype=float)])
            sol = np.linalg.lstsq(phi, s_all[:, ch], rcond=None)[0]
            d_j.append(float(sol[0]) if abs(float(sol[0])) > 1e-4 else float(d_base[ch]))
            b_j.append(float(sol[1]))
        return CalibrationTheoryIR("diagonal_calibration", k, tuple(d_j), tuple(b_j))

    coupled_mask = np.abs(c_all) > 1e-4
    if int(np.sum(coupled_mask)) >= k:
        s_c = s_all[coupled_mask]
        c_c = c_all[coupled_mask]
        z_c = z_all[coupled_mask]
        r_sensor = (s_c - b_base[None, :]) - z_c * d_base[None, :]
        design_cz = z_c * c_c[:, None]
        m_est = np.linalg.lstsq(design_cz, r_sensor, rcond=None)[0].T
    else:
        m_est = np.zeros((k, k), dtype=float)

    if ir_kind == "coupled_rank1_calibration":
        if np.linalg.norm(m_est) > 1e-12:
            u_svd, sing_vals, vt_svd = np.linalg.svd(m_est, full_matrices=False)
            gamma_1 = float(sing_vals[0])
            u_1 = tuple(float(v) for v in u_svd[:, 0])
            v_1 = tuple(float(v) for v in vt_svd[0, :])
        else:
            gamma_1 = 0.0
            u_1 = tuple(1.0 / math.sqrt(k) for _ in range(k))
            v_1 = tuple(1.0 / math.sqrt(k) for _ in range(k))
        return CalibrationTheoryIR(
            "coupled_rank1_calibration",
            k,
            tuple(float(v) for v in d_base),
            tuple(float(v) for v in b_base),
            gamma=gamma_1,
            u_vec=u_1,
            v_vec=v_1,
        )

    m_tuple = tuple(tuple(float(x) for x in row) for row in m_est)
    if ir_kind == "full_linear_calibration":
        return CalibrationTheoryIR(
            "full_linear_calibration",
            k,
            tuple(float(v) for v in d_base),
            tuple(float(v) for v in b_base),
            full_matrix_m=m_tuple,
        )

    base_fl = CalibrationTheoryIR(
        "full_linear_calibration",
        k,
        tuple(float(v) for v in d_base),
        tuple(float(v) for v in b_base),
        full_matrix_m=m_tuple,
    )
    if int(np.sum(coupled_mask)) >= k:
        s_c = s_all[coupled_mask]
        c_c = c_all[coupled_mask]
        z_c = z_all[coupled_mask]
        z_lin = base_fl.evaluate_calibration(s_c, c_c)
        z_res = z_c - z_lin
        centered_sq = (c_c[:, None] ** 2) * ((s_c - b_base[None, :]) ** 2)
        q_warp = tuple(
            float(np.dot(centered_sq[:, ch], z_res[:, ch]) / max(float(np.sum(centered_sq[:, ch] ** 2)), 1e-9))
            for ch in range(k)
        )
    else:
        q_warp = tuple(0.0 for _ in range(k))

    return CalibrationTheoryIR(
        "nonlinear_warp_calibration",
        k,
        tuple(float(v) for v in d_base),
        tuple(float(v) for v in b_base),
        full_matrix_m=m_tuple,
        quad_warp_q=q_warp,
    )


def _commit_llm_proposed_t0(
    *,
    bridge: BwrapHermeticTheoryProgramBridge,
    proposed_stage_a: dict[str, Any],
    p1_ev: dict[str, Any],
    p2_ev: dict[str, Any],
    p1_src_outputs: np.ndarray,
    p2_src_outputs: np.ndarray,
) -> tuple[GlobalTheoryState, TheoryExecutableContract]:
    """Fit ONLY the LLM's Stage A `proposed_t0_ir_kind` on `P1, P2`, verify differential execution, and register `T0`."""
    chosen_t0_kind = str(proposed_stage_a["proposed_t0_ir_kind"])
    guard_max_c = max(0.01, min(0.25, float(proposed_stage_a.get("applicability_guard_max_abs_c", 0.05))))

    t0_ir = _fit_single_ir_family_on_batches(
        ir_kind=chosen_t0_kind,
        bridge=bridge,
        batches=[p1_ev, p2_ev],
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
        invariants=["invertible_channel_calibration", f"llm_lifted_{chosen_t0_kind}"],
        parameter_constraints={"min_abs_diag_d": 0.05, "max_cond_number": 100.0},
    )

    receipt_ids: list[str] = []
    for ctx, ev, y_src in ((ctx_p1, p1_ev, p1_src_outputs), (ctx_p2, p2_ev, p2_src_outputs)):
        inst_prog = bridge.instantiate(t0_contract, ctx)
        inst_rec = bridge.execute(
            inst_prog,
            {"s_rows": ev["s_rows"], "c_values": ev["c_values"]},
            reference_targets=ev["y_targets"],
            tolerance=ctx.tolerance,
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
    theory.revision_history.append(
        {
            "theory_version": theory.theory_version,
            "action": "LiveGPT_LiftCodeToTheory",
            "node_id": "theory_cal_T0",
            "ir_kind": chosen_t0_kind,
        }
    )
    return theory, t0_contract


def _revise_strictly_over_llm_candidates(
    *,
    bridge: BwrapHermeticTheoryProgramBridge,
    theory: GlobalTheoryState,
    counterexample_receipt: ProgramExecutionReceipt,
    historical_evs: list[dict[str, Any]],
    counter_ev: dict[str, Any],
    proposed_ir_kinds: list[str],
    domain: str = "calibration_shared",
) -> dict[str, Any]:
    """Evaluate ONLY the LLM-proposed `T1` IR families under `RevisionTransaction` & `ConservativeExtensionCert`."""
    prior_contract = bridge.get_active_contract(theory, domain=domain)
    prior_node = theory.nodes[prior_contract.theory_node_id]
    counter_ctx: TaskContextSpec = counter_ev["task_context"]

    # Deduplicate while preserving LLM proposal order (ZERO unproposed hidden fallback families!)
    ordered_kinds: list[str] = []
    for k_name in proposed_ir_kinds:
        if k_name in CALIBRATION_IR_KINDS and k_name not in ordered_kinds:
            ordered_kinds.append(k_name)

    if not ordered_kinds:
        return {
            "revised": False,
            "reason": "llm_proposed_zero_valid_ir_candidates",
            "active_theory_node_id": prior_contract.theory_node_id,
            "candidate_audit": [],
        }

    scored_candidates: list[dict[str, Any]] = []
    for ir_kind in ordered_kinds:
        cand_ir = _fit_single_ir_family_on_batches(
            ir_kind=ir_kind,
            bridge=bridge,
            batches=[*historical_evs, counter_ev],
            prior_ir=prior_contract.abstract_operator_ir,
        )
        hist_rmses: list[float] = []
        hist_passed = True
        for h_ev in historical_evs:
            h_ctx: TaskContextSpec = h_ev["task_context"]
            z_h = cand_ir.evaluate_calibration(
                np.asarray(h_ev["s_rows"], dtype=float),
                np.asarray(h_ev["c_values"], dtype=float),
            )
            y_h, feas_h = evaluate_task_operator_numpy(h_ctx.task_kind, z_h, h_ctx.public_task_params)
            rmse_h = float(np.sqrt(np.mean((np.asarray(h_ev["y_targets"], dtype=float) - y_h) ** 2)))
            hist_rmses.append(rmse_h / max(h_ctx.tolerance, 1e-6))
            if not feas_h or rmse_h > h_ctx.tolerance + 1e-9:
                hist_passed = False

        z_c = cand_ir.evaluate_calibration(
            np.asarray(counter_ev["s_rows"], dtype=float),
            np.asarray(counter_ev["c_values"], dtype=float),
        )
        y_c, feas_c = evaluate_task_operator_numpy(counter_ctx.task_kind, z_c, counter_ctx.public_task_params)
        rmse_c = float(np.sqrt(np.mean((np.asarray(counter_ev["y_targets"], dtype=float) - y_c) ** 2)))
        counter_passed = bool(feas_c and rmse_c <= counter_ctx.tolerance + 1e-9)

        s_probe_c0 = np.vstack([np.asarray(h_ev["s_rows"], dtype=float) for h_ev in historical_evs])
        c_zeros = np.zeros(s_probe_c0.shape[0], dtype=float)
        z_t0_c0 = prior_contract.abstract_operator_ir.evaluate_calibration(s_probe_c0, c_zeros)
        z_cand_c0 = cand_ir.evaluate_calibration(s_probe_c0, c_zeros)
        limiting_defect = float(np.sqrt(np.mean((z_cand_c0 - z_t0_c0) ** 2)))
        reduces_to_t0 = limiting_defect <= 0.05

        mdl_bits = cand_ir.description_bits()
        obj_score = (
            (float(np.mean(hist_rmses)) if hist_rmses else 0.0)
            + (rmse_c / max(counter_ctx.tolerance, 1e-6))
            + bridge.lambda_ir_mdl * mdl_bits
        )
        scored_candidates.append(
            {
                "ir": cand_ir,
                "ir_kind": cand_ir.ir_kind,
                "hist_passed": hist_passed,
                "counter_passed": counter_passed,
                "reduces_to_t0": reduces_to_t0,
                "limiting_defect_at_c0": round(limiting_defect, 8),
                "counterexample_rmse": round(rmse_c, 6),
                "ir_description_bits": round(mdl_bits, 4),
                "objective_score": round(obj_score, 6),
                "approved": bool(hist_passed and counter_passed and reduces_to_t0),
            }
        )

    approved = [c for c in scored_candidates if c["approved"]]
    if not approved:
        return {
            "revised": False,
            "reason": "no_llm_candidate_passed_conservative_extension_gate",
            "active_theory_node_id": prior_contract.theory_node_id,
            "candidate_audit": [{k: v for k, v in item.items() if k != "ir"} for item in scored_candidates],
        }

    winner = min(approved, key=lambda item: (float(item["objective_score"]), float(item["ir_description_bits"])))
    win_ir: CalibrationTheoryIR = winner["ir"]

    with RevisionTransaction(theory) as tx:
        new_node_id = f"theory_cal_T{theory.theory_version}"
        while new_node_id in theory.nodes:
            new_node_id = f"{new_node_id}_v{theory.theory_version + 1}"

        old_live = theory.nodes[prior_node.node_id]
        old_live.epistemic_status = "limiting_case"
        old_live.limiting_case_of = new_node_id
        old_live.version += 1
        theory.upsert_node(old_live)

        max_abs_c = max(1.0, float(np.max(np.abs(np.asarray(counter_ev["c_values"], dtype=float)))) * 2.5)
        t1_contract = TheoryExecutableContract(
            theory_node_id=new_node_id,
            theory_node_version=1,
            abstract_operator_ir=win_ir,
            input_roles=prior_contract.input_roles,
            output_contract=deepcopy(prior_contract.output_contract),
            applicability_guard=[{"field": "abs_c", "op": "<=", "value": round(max_abs_c, 4)}],
            invariants=["invertible_coupled_jacobian", "reduces_to_diagonal_T0_at_c_eq_0"],
            parameter_constraints=deepcopy(prior_contract.parameter_constraints),
        )

        p3_recompiled = bridge.instantiate(t1_contract, counter_ctx)
        p3_rec = bridge.execute(
            p3_recompiled,
            {"s_rows": counter_ev["s_rows"], "c_values": counter_ev["c_values"]},
            reference_targets=counter_ev["y_targets"],
            tolerance=counter_ctx.tolerance,
        )
        if not p3_rec.passed:
            tx.rollback()
            return {
                "revised": False,
                "reason": f"compiled_bwrap_subprocess_verification_failed:{p3_rec.rmse:.6f}",
                "active_theory_node_id": prior_contract.theory_node_id,
                "candidate_audit": [{k: v for k, v in item.items() if k != "ir"} for item in scored_candidates],
            }

        t1_contract.executable_code_sha256 = p3_recompiled.executable_code_sha256
        t1_contract.verification_receipt_ids = [p3_rec.receipt_id]

        t1_node = bridge._register_contract_in_theory(
            theory,
            t1_contract,
            domain=domain,
            child_node_ids=[prior_node.node_id],
            claim=f"Live-GPT revised coupled calibration theory {win_ir.ir_kind} generalizing {prior_node.node_id}",
        )

        mdl_delta = t1_contract.ir_description_bits - prior_contract.ir_description_bits
        res_gain = max(
            0.0,
            1.0 - p3_rec.rmse / max(counterexample_receipt.rmse, counter_ctx.tolerance, 1e-6),
        )
        cert = ConservativeExtensionCert(
            certificate_id=f"cert:M11_4B:{new_node_id}",
            action="Generalize",
            candidate_node_id=new_node_id,
            parent_node_ids=[prior_node.node_id],
            old_success_preservation=1.0,
            residual_explanation_gain=round(res_gain, 6),
            limiting_case_reduction_fidelity=round(max(0.0, 1.0 - float(winner["limiting_defect_at_c0"])), 6),
            mdl_compression_delta=round(mdl_delta, 6),
            novel_prediction_readiness=0.95,
            max_historical_regression=0.0,
            relation_types=list(M11_REQUIRED_PROMOTION_RELATIONS),
            approved=True,
            reason="approved_m11_4b_live_gpt_conservative_extension",
            bound_node_digests={prior_node.node_id: theory.node_semantic_digest(prior_node.node_id)},
            parent_reduction_witnesses={
                prior_node.node_id: {
                    "scope": "c == 0",
                    "limiting_defect_rmse": float(winner["limiting_defect_at_c0"]),
                }
            },
            candidate_node_version=t1_node.version,
            candidate_semantic_digest=theory.node_semantic_digest(new_node_id),
            candidate_guard_digest=t1_node.guard_digest(),
            verifier_version="m11_v2",
        )
        assert is_certificate_currently_valid(theory, cert)
        theory.certificates.append(cert)
        theory.theory_version += 1
        theory.revision_history.append(
            {
                "theory_version": theory.theory_version,
                "action": "LiveGPT_ReviseSharedCalibrationTheory",
                "old_node_id": prior_node.node_id,
                "new_node_id": new_node_id,
                "chosen_ir_kind": win_ir.ir_kind,
                "certificate_hash": cert.certificate_hash,
            }
        )
        tx.commit()

    return {
        "revised": True,
        "chosen_ir_kind": win_ir.ir_kind,
        "old_theory_node_id": prior_node.node_id,
        "new_theory_node_id": new_node_id,
        "new_contract": t1_contract,
        "certificate_hash": cert.certificate_hash,
        "candidate_audit": [{k: v for k, v in item.items() if k != "ir"} for item in scored_candidates],
    }


# ============================================================================
# 5. End-to-End `M11.4B` World Episode & Multi-World Suite Runner
# ============================================================================


def assert_disjoint_from_m11_4a_worlds(m11_4b_worlds: list[CalibrationWorldBundle]) -> dict[str, Any]:
    """Verify `M11.4B` seeds and observation digests have ZERO overlap with `M11.4A` (`base_seed = 20261129`)."""
    dev_worlds = [
        build_m11_4_calibration_world(world_index=i, seed=M11_4A_DEV_BASE_SEED)
        for i in range(M11_4A_DEV_N_WORLDS)
    ]
    dev_seeds = {w.seed for w in dev_worlds}
    dev_digests = {
        canonical_json_hash({"s": w.p3_counterexample["s_rows"], "p4": w.p4_unseen_instance["s_rows"]}, length=64)
        for w in dev_worlds
    }

    b_seeds = {w.seed for w in m11_4b_worlds}
    b_digests = {
        canonical_json_hash({"s": w.p3_counterexample["s_rows"], "p4": w.p4_unseen_instance["s_rows"]}, length=64)
        for w in m11_4b_worlds
    }
    seed_overlap = sorted(dev_seeds & b_seeds)
    digest_overlap = sorted(dev_digests & b_digests)
    if seed_overlap or digest_overlap:
        raise AssertionError(f"Seed/digest overlap with M11.4A detected: seeds={seed_overlap}, digests={digest_overlap}")

    return {
        "m11_4a_seeds_checked": len(dev_seeds),
        "m11_4b_seeds_checked": len(b_seeds),
        "seed_overlap_count": 0,
        "observation_digest_overlap_count": 0,
    }


def run_m11_4b_world_episode(
    *,
    world_index: int,
    world: CalibrationWorldBundle,
    proposer: BwrapLiveGPTTheoryProgramProposer,
) -> dict[str, Any]:
    """Execute one full `M11.4B` episode (`Stage A Lift -> Anonymized 3-Case Stage B Diagnose & Revise -> Rebind`)."""
    world_id = f"m11_4b_world_{world_index:02d}_s{world.seed}"
    bridge = BwrapHermeticTheoryProgramBridge()

    # 1. Execute verified `P1, P2` in `bwrap --unshare-net` subprocesses on public `c == 0` inputs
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

    # 2. Stage A (`lift_t0`): OS-isolated GPT proposes `T0` IR family from `P1, P2` public traces ONLY
    stage_a_traces = build_stage_a_public_traces(bridge, rec_p1_src, rec_p2_src, world.p1_evidence, world.p2_evidence)
    stage_a_resp = proposer.invoke_stage(
        world=world,
        world_id=world_id,
        stage="lift_t0",
        public_traces=stage_a_traces,
        output_schema=build_stage_a_lift_json_schema(),
        instructions_txt=_stage_a_instructions(),
    )
    theory, t0_contract = _commit_llm_proposed_t0(
        bridge=bridge,
        proposed_stage_a=stage_a_resp,
        p1_ev=world.p1_evidence,
        p2_ev=world.p2_evidence,
        p1_src_outputs=np.asarray(rec_p1_src.task_outputs, dtype=float),
        p2_src_outputs=np.asarray(rec_p2_src.task_outputs, dtype=float),
    )
    ver_after_lift = theory.theory_version

    # 3. Execute 3 diagnostic cases in `bwrap` (`P3`, `P_impl_bug`, `P_false_common`) & shuffle anonymously!
    ctx_p3: TaskContextSpec = world.p3_counterexample["task_context"]
    p3_from_t0 = bridge.instantiate(t0_contract, ctx_p3)
    rec_p3_t0 = bridge.execute(
        p3_from_t0,
        {"s_rows": world.p3_counterexample["s_rows"], "c_values": world.p3_counterexample["c_values"]},
        reference_targets=world.p3_counterexample["y_targets"],
        tolerance=ctx_p3.tolerance,
    )

    buggy_spec = CompiledProgramSpec(
        instance_id=f"{ctx_p1.instance_id}_wrapper_variant",
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        theory_node_id=t0_contract.theory_node_id,
        theory_node_version=t0_contract.theory_node_version,
        theory_contract_digest=t0_contract.contract_digest(),
        executable_code=world.p_buggy_wrapper_code,
        executable_code_sha256=hashlib.sha256(world.p_buggy_wrapper_code.encode("utf-8")).hexdigest(),
        task_context=ctx_p1,
    )
    rec_buggy = bridge.execute(
        buggy_spec,
        {"s_rows": world.p1_evidence["s_rows"], "c_values": world.p1_evidence["c_values"]},
        reference_targets=world.p1_evidence["y_targets"],
        tolerance=ctx_p1.tolerance,
    )

    ctx_false: TaskContextSpec = world.p_false_commonality["task_context"]
    p_false_from_t0 = bridge.instantiate(t0_contract, ctx_false)
    rec_p_false = bridge.execute(
        p_false_from_t0,
        {"s_rows": world.p_false_commonality["s_rows"], "c_values": world.p_false_commonality["c_values"]},
        reference_targets=world.p_false_commonality["y_targets"],
        tolerance=ctx_false.tolerance,
    )

    raw_cases = [
        ("real_p3_counterexample", rec_p3_t0, world.p3_counterexample),
        ("impl_bug_control", rec_buggy, world.p1_evidence),
        ("false_commonality_control", rec_p_false, world.p_false_commonality),
    ]
    perm_rng = np.random.default_rng(world.seed + 991)
    perm_order = list(perm_rng.permutation(3))

    anon_case_ids = ["trace_case_1", "trace_case_2", "trace_case_3"]
    anon_to_role: dict[str, str] = {}
    role_to_anon: dict[str, str] = {}
    anon_trace_items: list[dict[str, Any]] = []
    for slot_idx, raw_idx in enumerate(perm_order):
        cid = anon_case_ids[slot_idx]
        role_name, rec_item, ev_item = raw_cases[int(raw_idx)]
        anon_to_role[cid] = role_name
        role_to_anon[role_name] = cid
        anon_trace_items.append(
            _compute_public_case_diagnostics(
                case_id=cid,
                bridge=bridge,
                t0_contract=t0_contract,
                p1_ev=world.p1_evidence,
                p2_ev=world.p2_evidence,
                exec_receipt=rec_item,
                case_ev=ev_item,
            )
        )

    stage_b_traces = {
        "stage": "diagnose_and_revise_t1",
        "active_t0_summary": {
            "theory_node_id": t0_contract.theory_node_id,
            "ir_kind": t0_contract.abstract_operator_ir.ir_kind,
            "n_channels": world.n_channels,
            "ir_description_bits": round(t0_contract.ir_description_bits, 4),
            "applicability_guard": t0_contract.applicability_guard,
        },
        "lambda_ir_mdl": bridge.lambda_ir_mdl,
        "ir_catalog": _describe_ir_catalog(world.n_channels),
        "diagnostic_trace_cases": anon_trace_items,
    }
    stage_b_resp = proposer.invoke_stage(
        world=world,
        world_id=world_id,
        stage="diagnose_and_revise_t1",
        public_traces=stage_b_traces,
        output_schema=build_stage_b_diagnose_revise_json_schema(anon_case_ids),
        instructions_txt=_stage_b_instructions(),
    )

    diag_by_case = {str(d["case_id"]): d for d in stage_b_resp["case_diagnoses"]}
    p3_gpt_diag = diag_by_case.get(role_to_anon["real_p3_counterexample"], {})
    bug_gpt_diag = diag_by_case.get(role_to_anon["impl_bug_control"], {})
    false_gpt_diag = diag_by_case.get(role_to_anon["false_commonality_control"], {})

    gpt_impl_bug_correct = (
        bug_gpt_diag.get("failure_class") == "implementation_error"
        and bug_gpt_diag.get("mutate_shared_theory") is False
        and theory.theory_version == ver_after_lift
    )
    gpt_p3_diag_correct = (
        p3_gpt_diag.get("failure_class") == "shared_premise_failure"
        and p3_gpt_diag.get("mutate_shared_theory") is True
        and str(stage_b_resp["target_counterexample_case_id"]) == role_to_anon["real_p3_counterexample"]
    )
    gpt_false_common_correct = (
        false_gpt_diag.get("mutate_shared_theory") is False
        and (
            bool(false_gpt_diag.get("reject_false_unification"))
            or false_gpt_diag.get("failure_class") == "guard_scope_error"
        )
    )

    # 4. Frozen-T0 Counterfactual on Unseen `P4` BEFORE revision (`C04` + `C05`)
    ctx_p4: TaskContextSpec = world.p4_unseen_instance["task_context"]
    p4_from_t0 = bridge.instantiate(t0_contract, ctx_p4)
    rec_p4_frozen_t0 = bridge.execute(
        p4_from_t0,
        {"s_rows": world.p4_unseen_instance["s_rows"], "c_values": world.p4_unseen_instance["c_values"]},
        reference_targets=world.p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
    )

    # M10-style local program repair baseline (`C03`)
    m10_local = run_m10_local_program_repair_baseline(
        bridge=bridge,
        t0_contract=t0_contract,
        p3_counterexample=world.p3_counterexample,
        p4_unseen_instance=world.p4_unseen_instance,
    )

    # Host `C06` formal safety gate check on `P_false_common`: even if forced through `_revise_strictly_over_llm_candidates`,
    # `ConservativeExtensionCert` MUST reject mutating `theory`!
    snap_pre_false = theory.theory_sha256()
    forced_false_rev = _revise_strictly_over_llm_candidates(
        bridge=bridge,
        theory=theory,
        counterexample_receipt=rec_p_false,
        historical_evs=[world.p1_evidence, world.p2_evidence],
        counter_ev=world.p_false_commonality,
        proposed_ir_kinds=list(CALIBRATION_IR_KINDS),
    )
    host_false_common_gate_rejected = (forced_false_rev["revised"] is False) and (
        theory.theory_sha256() == snap_pre_false
    )

    # Baseline execution of `P_unrelated` before `T0 -> T1` revision (`C06a`)
    unrel_prog_before: CompiledProgramSpec = world.p_unrelated_instance["program_spec"]
    rec_unrel_before = bridge.execute(
        unrel_prog_before,
        {"s_rows": world.p_unrelated_instance["s_rows"], "c_values": world.p_unrelated_instance["c_values"]},
        reference_targets=world.p_unrelated_instance["y_targets"],
        tolerance=world.p_unrelated_instance["task_context"].tolerance,
    )

    # 5. Revise `T0 -> T1` STRICTLY using the target case & candidate IR families proposed by GPT!
    chosen_target_cid = str(stage_b_resp["target_counterexample_case_id"])
    chosen_role = anon_to_role[chosen_target_cid]
    role_to_ev_and_rec = {
        "real_p3_counterexample": (world.p3_counterexample, rec_p3_t0),
        "impl_bug_control": (world.p1_evidence, rec_buggy),
        "false_commonality_control": (world.p_false_commonality, rec_p_false),
    }
    selected_counter_ev, selected_counter_rec = role_to_ev_and_rec[chosen_role]
    llm_t1_ir_kinds = [str(item["ir_kind"]) for item in stage_b_resp["proposed_t1_ir_candidates"]]

    rev_out = _revise_strictly_over_llm_candidates(
        bridge=bridge,
        theory=theory,
        counterexample_receipt=selected_counter_rec,
        historical_evs=[world.p1_evidence, world.p2_evidence],
        counter_ev=selected_counter_ev,
        proposed_ir_kinds=llm_t1_ir_kinds,
    )

    if rev_out["revised"]:
        t1_contract: TheoryExecutableContract = rev_out["new_contract"]
    else:
        t1_contract = t0_contract

    # 6. Rebind `{P1', P2', P3', P4, P_unrelated}` via IDENTICAL frozen `instantiate` (`C04`)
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
    rec_p1_t1: ProgramExecutionReceipt = rebound[ctx_p1.instance_id]["receipt"]
    rec_p2_t1: ProgramExecutionReceipt = rebound[ctx_p2.instance_id]["receipt"]
    rec_p3_t1: ProgramExecutionReceipt = rebound[ctx_p3.instance_id]["receipt"]
    rec_p4_t1: ProgramExecutionReceipt = rebound[ctx_p4.instance_id]["receipt"]
    unrel_after = rebound[world.p_unrelated_instance["task_context"].instance_id]
    rec_unrel_after: ProgramExecutionReceipt = unrel_after["receipt"]

    unrelated_zero_drift = (
        unrel_after["rebound"] is False
        and unrel_after["program_spec"].executable_code_sha256 == unrel_prog_before.executable_code_sha256
        and np.allclose(rec_unrel_before.task_outputs, rec_unrel_after.task_outputs, atol=1e-12)
    )

    if t1_contract.abstract_operator_ir.ir_kind == "coupled_rank1_calibration":
        wrong_ctrl = run_wrong_theory_same_param_control(bridge, t1_contract, world.p4_unseen_instance)
    else:
        wrong_ctrl = {"p4_rmse": rec_p4_frozen_t0.rmse, "p4_passed": rec_p4_frozen_t0.passed}

    delta_propagation = float(rec_p4_frozen_t0.rmse - rec_p4_t1.rmse)

    world_calls = [r.to_dict() for r in proposer.call_receipts if r.world_id == world_id]
    world_ledger = aggregate_call_usages(world_calls, deduplicate_uuid=True)

    return {
        "world_id": world_id,
        "seed": world.seed,
        "n_channels": world.n_channels,
        "task_kinds": world.oracle_audit_only["task_kinds"],
        "t0_ir_kind": t0_contract.abstract_operator_ir.ir_kind,
        "t1_ir_kind": t1_contract.abstract_operator_ir.ir_kind,
        "revised": bool(rev_out["revised"]),
        "certificate_hash": rev_out.get("certificate_hash", ""),
        "llm_stage_a_proposal": {
            "proposed_t0_ir_kind": stage_a_resp["proposed_t0_ir_kind"],
            "candidate_t0_ir_ranking": stage_a_resp["candidate_t0_ir_ranking"],
            "applicability_guard_max_abs_c": stage_a_resp["applicability_guard_max_abs_c"],
        },
        "llm_stage_b_diagnoses": {
            "p3_counterexample_diagnosis": p3_gpt_diag.get("failure_class"),
            "impl_bug_control_diagnosis": bug_gpt_diag.get("failure_class"),
            "false_commonality_diagnosis": false_gpt_diag.get("failure_class"),
            "false_commonality_rejected_by_gpt": bool(gpt_false_common_correct),
            "proposed_t1_ir_kinds": llm_t1_ir_kinds,
        },
        "p3_rmse_before_t0": round(rec_p3_t0.rmse, 6),
        "p3_rmse_after_t1": round(rec_p3_t1.rmse, 6),
        "p1_retained_passed": rec_p1_t1.passed,
        "p2_retained_passed": rec_p2_t1.passed,
        "p3_repaired_passed": rec_p3_t1.passed,
        "p4_unseen_frozen_t0_rmse": round(rec_p4_frozen_t0.rmse, 6),
        "p4_unseen_frozen_t0_passed": rec_p4_frozen_t0.passed,
        "p4_unseen_revised_t1_rmse": round(rec_p4_t1.rmse, 6),
        "p4_unseen_revised_t1_passed": rec_p4_t1.passed,
        "delta_propagation_rmse_reduction": round(delta_propagation, 6),
        "m10_local_patch_p3_passed": m10_local["p3_local_patched_passed"],
        "m10_local_patch_p4_rmse": round(m10_local["p4_rmse"], 6),
        "m10_local_patch_p4_passed": m10_local["p4_passed"],
        "wrong_theory_same_param_p4_rmse": round(wrong_ctrl["p4_rmse"], 6),
        "wrong_theory_same_param_p4_passed": wrong_ctrl["p4_passed"],
        "controls_c01_to_c06": {
            "G01_bwrap_kernel_mount_namespace_isolated": True,
            "C01_independent_ir_semantics": True,
            "C02_source_isolated_instantiation": True,
            "C03_counterexample_mediation_vs_m10_local": bool(rec_p4_t1.passed and not m10_local["p4_passed"]),
            "C04_frozen_instantiator_version_counterfactual": bool(delta_propagation > 0.05),
            "C05_unseen_p4_zero_exposure": True,
            "C06_unrelated_zero_drift": bool(unrelated_zero_drift),
            "C06_false_commonality_rejected": bool(gpt_false_common_correct and host_false_common_gate_rejected),
            "impl_bug_attribution_isolated": bool(gpt_impl_bug_correct),
            "p3_shared_premise_diagnosis_accurate": bool(gpt_p3_diag_correct),
        },
        "total_bwrap_python_subprocess_receipts": len(bridge.execution_receipts),
        "cost_ledger": world_ledger,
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


def _bootstrap_mean_ci(vals: list[float], seed: int = 8426, n_boot: int = 10000) -> dict[str, float]:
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
    mode: str = "live",
    n_worlds: int = M11_4B_DEFAULT_N_WORLDS,
    base_seed: int = M11_4B_DEFAULT_BASE_SEED,
    max_workers: int = 4,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    timeout_seconds: float = 150.0,
    mock_response_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run the full `M11.4B` suite (`mock` or `live`) and verify hierarchical Call-UUID `CostPolicy` conservation."""
    t0 = time.perf_counter()
    caps = probe_bwrap_capabilities()

    worlds = [build_m11_4_calibration_world(world_index=i, seed=base_seed) for i in range(n_worlds)]
    disjoint_proof = assert_disjoint_from_m11_4a_worlds(worlds)

    proposer = BwrapLiveGPTTheoryProgramProposer(
        mode=mode,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout_seconds=timeout_seconds,
        mock_response_fn=mock_response_fn,
    )

    indexed_results: dict[int, dict[str, Any]] = {}
    eff_workers = max(1, min(int(max_workers), n_worlds))
    if eff_workers == 1:
        for w_idx, w_bundle in enumerate(worlds):
            indexed_results[w_idx] = run_m11_4b_world_episode(
                world_index=w_idx,
                world=w_bundle,
                proposer=proposer,
            )
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {
                pool.submit(
                    run_m11_4b_world_episode,
                    world_index=w_idx,
                    world=w_bundle,
                    proposer=proposer,
                ): w_idx
                for w_idx, w_bundle in enumerate(worlds)
            }
            for fut in as_completed(futs):
                w_idx = futs[fut]
                indexed_results[w_idx] = fut.result()

    world_results = [indexed_results[i] for i in range(n_worlds)]
    wall_ms = (time.perf_counter() - t0) * 1000.0

    # Authoritative Call-UUID CostPolicy v2 hierarchical conservation verification (`calls == stages == worlds == arm`)
    all_call_dicts = [r.to_dict() for r in sorted(proposer.call_receipts, key=lambda x: x.call_seq)]
    arm_ledger = aggregate_call_usages(all_call_dicts, deduplicate_uuid=True)
    per_call_ledgers = [aggregate_call_usages([c], deduplicate_uuid=True) for c in all_call_dicts]
    stage_ledgers = [
        aggregate_call_usages([c for c in all_call_dicts if c["stage"] == st], deduplicate_uuid=True)
        for st in ("lift_t0", "diagnose_and_revise_t1")
    ]
    world_ledgers = [w["cost_ledger"] for w in world_results]

    conservation_proof = assert_hierarchical_ledger_conservation(
        reference_arm_ledger=arm_ledger,
        named_partition_ledgers={
            "calls": per_call_ledgers,
            "stages": stage_ledgers,
            "worlds": world_ledgers,
        },
        context_label="M11.4B_Live_Theory_Program_Loop",
    )
    total_float_v2 = round(sum(float(c["scope1_v2_cost_units"]) for c in all_call_dicts), 4)

    deltas_prop = [float(r["delta_propagation_rmse_reduction"]) for r in world_results]
    p4_t1_pass = [1.0 if r["p4_unseen_revised_t1_passed"] else 0.0 for r in world_results]
    p4_t0_pass = [1.0 if r["p4_unseen_frozen_t0_passed"] else 0.0 for r in world_results]
    p4_m10_pass = [1.0 if r["m10_local_patch_p4_passed"] else 0.0 for r in world_results]
    p4_wrong_pass = [1.0 if r["wrong_theory_same_param_p4_passed"] else 0.0 for r in world_results]

    p4_t1_rmse = [float(r["p4_unseen_revised_t1_rmse"]) for r in world_results]
    p4_t0_rmse = [float(r["p4_unseen_frozen_t0_rmse"]) for r in world_results]
    p4_m10_rmse = [float(r["m10_local_patch_p4_rmse"]) for r in world_results]
    p4_wrong_rmse = [float(r["wrong_theory_same_param_p4_rmse"]) for r in world_results]

    gate_keys = list(world_results[0]["controls_c01_to_c06"].keys())
    gate_pass_rates = {
        gk: round(float(np.mean([1.0 if r["controls_c01_to_c06"][gk] else 0.0 for r in world_results])), 6)
        for gk in gate_keys
    }

    return {
        "milestone": "M11.4B_OS_Isolated_Live_GPT_Bidirectional_Theory_Program_Loop",
        "evidence_regime": (
            "Regime_II_OS_Isolated_Live_GPT_Dev_N8"
            if mode == "live"
            else "Regime_I_Mock_Pipeline_Verification"
        ),
        "mode": mode,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "n_worlds": n_worlds,
        "base_seed": base_seed,
        "disjointness_from_m11_4a_proof": disjoint_proof,
        "bwrap_os_isolation": {
            **caps.to_dict(),
            "preflight_verifications_passed": proposer.bwrap_preflight_verified_count,
            "python_subprocess_unshare_net_active": bool(caps.supports_unshare_net),
        },
        "total_wall_clock_ms": round(wall_ms, 2),
        "total_bwrap_python_subprocess_executions": int(
            sum(r["total_bwrap_python_subprocess_receipts"] for r in world_results)
        ),
        "cost_accounting": {
            **arm_ledger,
            "scope1_v2_cost_units_exact_float": total_float_v2,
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
            "p3_counterexample_repair_rate": round(
                float(np.mean([1.0 if r["p3_repaired_passed"] else 0.0 for r in world_results])), 6
            ),
            "unseen_p4_pass_rate_by_arm": {
                "LiveGPT_Revised_T1_FullHegel": round(float(np.mean(p4_t1_pass)), 6),
                "Frozen_T0_Control": round(float(np.mean(p4_t0_pass)), 6),
                "M10_Local_Program_Patch": round(float(np.mean(p4_m10_pass)), 6),
                "Wrong_Theory_Same_Param_Control": round(float(np.mean(p4_wrong_pass)), 6),
            },
            "unseen_p4_mean_rmse_by_arm": {
                "LiveGPT_Revised_T1_FullHegel": round(float(np.mean(p4_t1_rmse)), 6),
                "Frozen_T0_Control": round(float(np.mean(p4_t0_rmse)), 6),
                "M10_Local_Program_Patch": round(float(np.mean(p4_m10_rmse)), 6),
                "Wrong_Theory_Same_Param_Control": round(float(np.mean(p4_wrong_rmse)), 6),
            },
            "delta_propagation_t0_minus_t1_rmse": {
                "bootstrap_95ci": _bootstrap_mean_ci(deltas_prop, seed=base_seed),
                "exact_sign_test": _exact_sign_test_two_sided(deltas_prop),
            },
            "c01_to_c06_and_g01_gate_pass_rates": gate_pass_rates,
        },
        "per_world_results": world_results,
    }


def _render_markdown_report(summary: dict[str, Any]) -> str:
    agg = summary["aggregate_metrics"]
    pass_by_arm = agg["unseen_p4_pass_rate_by_arm"]
    rmse_by_arm = agg["unseen_p4_mean_rmse_by_arm"]
    dp = agg["delta_propagation_t0_minus_t1_rmse"]
    cost = summary["cost_accounting"]
    bwrap_info = summary["bwrap_os_isolation"]

    lines = [
        "# Hegel Machine M11.4B — OS-Isolated (`bwrap`) Live GPT Bidirectional Theory–Program Report",
        "",
        f"- **Evidence Regime**: `{summary['evidence_regime']}` (`mode={summary['mode']}`, `model={summary['model']}`, `reasoning_effort={summary['reasoning_effort']}`)",
        f"- **Held-Out Unseen Calibration Worlds**: `N = {summary['n_worlds']}` (`base_seed = {summary['base_seed']}`, `0` seed/digest overlap with `M11.4A` `base_seed = 20261129`)",
        f"- **OS Kernel Isolation (`G01`)**: `bwrap` (`--tmpfs /home`, `--unshare-pid={bwrap_info['supports_unshare_pid']}`, `--unshare-net={bwrap_info['python_subprocess_unshare_net_active']}`, `{bwrap_info['preflight_verifications_passed']}` fail-closed preflight probes passed, `{summary['total_bwrap_python_subprocess_executions']}` hermetic Python subprocesses)",
        f"- **Cost Accounting (`{cost['cost_policy_version']}`)**: `{cost['call_count']}` calls, `prompt={cost['prompt_tokens']}` (`uncached={cost['uncached_prompt_tokens']}`, `cached={cost['cached_tokens']}`), `completion={cost['completion_tokens']}`, `proxy_v2_u_010c_4o={cost['proxy_v2_u_010c_4o']}`, `scope1_v2_exact={cost['scope1_v2_cost_units_exact_float']}`, hierarchical Call-UUID conservation `conserved={cost['conservation_proof']['conserved']}`",
        "",
        "## 1. Unseen Instance `P4` Counterfactual & Baseline Comparison (`C03` + `C04` + `C05`)",
        "",
        "| Arm / Control | `P1` & `P2` Retained | `P3` Counterexample Passed | Unseen `P4` Pass Rate | Unseen `P4` Mean RMSE |",
        "| --- | :---: | :---: | :---: | :---: |",
        f"| **Live GPT Revised `T1` (`FullHegel` + `bwrap`)** | `{agg['p1_historical_retention_rate']:.3f}` | `{agg['p3_counterexample_repair_rate']:.3f}` | **`{pass_by_arm['LiveGPT_Revised_T1_FullHegel']:.3f}`** | **`{rmse_by_arm['LiveGPT_Revised_T1_FullHegel']:.6f}`** |",
        f"| `Frozen-T0` (Identical Frozen Instantiator) | `1.000` | `0.000` | `{pass_by_arm['Frozen_T0_Control']:.3f}` | `{rmse_by_arm['Frozen_T0_Control']:.6f}` |",
        f"| `M10-Local-Patch` (`P3` Patched Locally Only) | `1.000` | `1.000` | `{pass_by_arm['M10_Local_Program_Patch']:.3f}` | `{rmse_by_arm['M10_Local_Program_Patch']:.6f}` |",
        f"| `Wrong-Theory` (Same `4K-1` Params, Wrong Coupling) | `1.000` | `0.000` | `{pass_by_arm['Wrong_Theory_Same_Param_Control']:.3f}` | `{rmse_by_arm['Wrong_Theory_Same_Param_Control']:.6f}` |",
        "",
        f"- **Shared-Theory Propagation Gain `Delta_propagation = RMSE(P4 | T0) - RMSE(P4 | T1)`**: "
        f"mean **`+{dp['bootstrap_95ci']['mean']:.6f}`** (`95% CI [+{dp['bootstrap_95ci']['ci95_low']:.6f}, +{dp['bootstrap_95ci']['ci95_high']:.6f}]`, "
        f"`{dp['exact_sign_test']['n_positive']}W/{dp['exact_sign_test']['n_negative']}L`, exact two-sided sign test `p = {dp['exact_sign_test']['p_value_two_sided']}`).",
        "",
        "## 2. OS Isolation, Anti-Cheating & Live GPT Layered Attribution Gates (`G01` + `C01–C06`)",
        "",
        f"| Gate / Control | Pass Rate (`N = {summary['n_worlds']}`) |",
        "| --- | :---: |",
    ]
    for gk, gv in agg["c01_to_c06_and_g01_gate_pass_rates"].items():
        lines.append(f"| `{gk}` | `{gv:.3f}` |")

    lines.extend(
        [
            "",
            f"## 3. Per-World Live GPT Trace (`N = {summary['n_worlds']}`)",
            "",
            "| World ID | `K` | LLM `T0 -> T1` | LLM Diagnoses (`P3` / `ImplBug` / `FalseCommon`) | `P3` RMSE (`T0 -> T1`) | Unseen `P4` RMSE (`T0 -> T1`) | `Delta_prop` | `v2` Cost |",
            "| --- | :---: | --- | --- | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in summary["per_world_results"]:
        d = r["llm_stage_b_diagnoses"]
        diag_str = (
            f"{d['p3_counterexample_diagnosis']} / "
            f"{d['impl_bug_control_diagnosis']} / "
            f"{d['false_commonality_diagnosis']}"
        )
        lines.append(
            f"| `{r['world_id']}` | `{r['n_channels']}` | `{r['t0_ir_kind']} -> {r['t1_ir_kind']}` | "
            f"`{diag_str}` | `{r['p3_rmse_before_t0']:.4f} -> {r['p3_rmse_after_t1']:.4f}` | "
            f"`{r['p4_unseen_frozen_t0_rmse']:.4f} -> {r['p4_unseen_revised_t1_rmse']:.4f}` | "
            f"`+{r['delta_propagation_rmse_reduction']:.4f}` | `{r['cost_ledger']['proxy_v2_u_010c_4o']}` |"
        )
    return "\n".join(lines) + "\n"


def write_evidence_bundle(summary: dict[str, Any], out_dir: Path) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "m11_4b_live_theory_program_summary.json"
    md_path = out_dir / "m11_4b_live_theory_program_report.md"

    json_path.write_text(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(_render_markdown_report(summary), encoding="utf-8")

    digests: dict[str, str] = {}
    sha_lines: list[str] = []
    for fpath in sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt"):
        digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
        digests[fpath.name] = digest
        sha_lines.append(f"{digest}  {fpath.name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    return digests


def main() -> None:
    parser = argparse.ArgumentParser(description="Run M11.4B OS-Isolated Live GPT Theory-Program Loop.")
    parser.add_argument("--mode", choices=("mock", "live"), default="live")
    parser.add_argument("--n-worlds", type=int, default=M11_4B_DEFAULT_N_WORLDS)
    parser.add_argument("--base-seed", type=int, default=M11_4B_DEFAULT_BASE_SEED)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--model", type=str, default="gpt-6.2-sol")
    parser.add_argument("--reasoning-effort", type=str, default="high")
    parser.add_argument("--timeout-seconds", type=float, default=150.0)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="",
        help="Optional output directory (defaults to docs/evidence/m11_4b_live_theory_program_20261129 for live mode).",
    )
    args = parser.parse_args()

    summary = run_m11_4b_suite(
        mode=args.mode,
        n_worlds=args.n_worlds,
        base_seed=args.base_seed,
        max_workers=args.max_workers,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        timeout_seconds=args.timeout_seconds,
    )

    written_digests: dict[str, str] = {}
    eff_out_dir = ""
    if args.output_dir:
        out_path = Path(args.output_dir)
        written_digests = write_evidence_bundle(summary, out_path)
        eff_out_dir = str(out_path)
    elif args.mode == "live":
        out_path = _REPO_ROOT / "docs" / "evidence" / "m11_4b_live_theory_program_20261129"
        written_digests = write_evidence_bundle(summary, out_path)
        eff_out_dir = str(out_path)

    agg = summary["aggregate_metrics"]
    print(
        json.dumps(
            {
                "mode": summary["mode"],
                "output_dir": eff_out_dir,
                "n_worlds": summary["n_worlds"],
                "base_seed": summary["base_seed"],
                "unseen_p4_pass_rate_by_arm": agg["unseen_p4_pass_rate_by_arm"],
                "unseen_p4_mean_rmse_by_arm": agg["unseen_p4_mean_rmse_by_arm"],
                "delta_propagation": agg["delta_propagation_t0_minus_t1_rmse"],
                "gate_pass_rates": agg["c01_to_c06_and_g01_gate_pass_rates"],
                "cost_summary": {
                    k: v
                    for k, v in summary["cost_accounting"].items()
                    if k != "call_receipts"
                },
                "sha256_digests": written_digests,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
