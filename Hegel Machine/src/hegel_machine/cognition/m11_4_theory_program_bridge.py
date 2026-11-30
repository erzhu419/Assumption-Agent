"""M11.4 — Bidirectional Theory–Program Closed Loop (`TheoryProgramBridge`, `R3-03/06/08b` Closure).

Implements the numerical calibration & cross-program theory evolution loop with Round 3 integrity gates:
  - `R3-03` (`P0-03` Closure):
    * Explicit host-enforced action permissions (`NoChange`, `RepairProgram`, `RebindRoles`,
      `ExtendScope`, `ReviseSharedTheory`) — `implementation_error`, `role_binding_error`, `no_error`,
      and `false_commonality` NEVER mutate shared `CalibrationTheoryIR` or `theory_version`!
    * Independent IR semantic witness `Delta_theory = L_IR(T0; D) - L_IR(T1; D)` (NEVER computed from
      a broken wrapper's RMSE!).
    * Explicit `scope_extension` (counterexample outside frozen `T0` guard) vs `in_scope_refutation`
      (counterexample inside frozen `T0` guard via subspace/amplitude excitation where `T0` IR fails).
    * `TheoryEvidenceAdapter` wiring vector IR into real `GlobalTheoryState.obligations` (`Omega_t`),
      `VerificationReceiptStore`, and concrete per-relation witnesses in `ConservativeExtensionCert`.
  - `R3-06` (`P1-02` & `P1-03` Closure):
    * True 2-norm condition number `kappa_2(J) = sigma_max(J) / sigma_min(J)` (SVD in numpy and
      exact Cyclic Jacobi symmetric eigensolver on `J^T J` in stdlib-only compiled programs) + local
      map Jacobian condition number for `nonlinear_warp_calibration`.
    * Orthogonal 4-flag receipt contract: `execution_ok`, `in_scope`, `numerical_constraints_ok`,
      `prediction_passed`, with `passed = all_four`.
    * Forward-oracle self-consistent `_simulate_calibration_batch` across all 4 IR families
      (`diagonal`, `coupled_rank1`, `full_linear`, `nonlinear_warp`) + alternating Gauss-Newton /
      nonlinear least-squares `(M, q)` fitter recovering true `q` at zero noise (`RMSE < 1e-9`).
    * Explicit KKT active-constraint boundary check (`UnsupportedTaskInverseError` /
      `invert_task_outputs_to_z_checked`) preventing forged `z = Q*a - r` when `lambda > 0`.
  - `R3-08b`:
    * `N = 32` Multi-Mechanism Confirmation World Suite (`base_seed = 20261201`: `8` rank-1,
      `8` full-linear, `8` nonlinear-warp [each `4` scope-extension + `4` in-scope refutation],
      and `8` negative controls [`3` impl bug, `2` role-binding, `2` false commonality, `1` no-error])
      with randomized diagnostic case count (`1..3`), order, wrapper task kind, and `c` sign.
    * Normalized prediction loss endpoint `ell_ij = min(10.0, RMSE_ij / eps_ij)` + `ZeroToken_Shared_Selector`.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from .m11_contracts import (
    ConservativeExtensionCert,
    EXECUTION_ERROR,
    ExplanationObligation,
    M11_REQUIRED_PROMOTION_RELATIONS,
    NONFINITE,
    OUT_OF_SCOPE,
    PredictionResult,
    TheoryNode,
    VALID_IN_SCOPE,
    WorldObservation,
    canonical_json_hash,
    is_certificate_currently_valid,
)
from .m11_theory_state import GlobalTheoryState, RevisionTransaction


CALIBRATION_IR_KINDS: tuple[str, ...] = (
    "diagonal_calibration",
    "coupled_rank1_calibration",
    "full_linear_calibration",
    "nonlinear_warp_calibration",
)

SUPPORTED_TASK_KINDS: tuple[str, ...] = (
    "estimator",
    "optimizer",
    "controller",
    "monitor",
)

M11_4_REVISION_ACTIONS: tuple[str, ...] = (
    "NoChange",
    "RepairProgram",
    "RebindRoles",
    "ExtendScope",
    "ReviseSharedTheory",
)

M11_4_DIAGNOSIS_CLASSES: tuple[str, ...] = (
    "no_error",
    "implementation_error",
    "parameter_calibration_error",
    "role_binding_error",
    "guard_scope_error",
    "scope_extension",
    "in_scope_refutation",
    "shared_premise_failure",
    "false_commonality",
    "unidentifiable",
)


class UnsupportedTaskInverseError(ValueError):
    """Raised when exact single-row latent inversion `y -> z` is non-identifiable (e.g. active QP constraint)."""


def compute_normalized_instance_loss(
    *,
    rmse: float,
    tolerance: float,
    execution_ok: bool = True,
    numerical_constraints_ok: bool = True,
    cap: float = 10.0,
) -> float:
    """Pre-registered bounded normalized loss `ell = min(10, RMSE / eps)` (`10.0` on invalid execution)."""
    if (
        not execution_ok
        or not numerical_constraints_ok
        or not math.isfinite(rmse)
        or tolerance <= 0.0
    ):
        return float(cap)
    return float(min(cap, max(0.0, float(rmse) / float(tolerance))))


# ============================================================================
# 1. Compact Typed IR with Independent Mathematical Semantics (`C01` + `R3-06`)
# ============================================================================


def independent_calibration_oracle(
    ir_dict: dict[str, Any],
    s_rows: np.ndarray,
    c_values: np.ndarray,
    role_indices: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Standalone reference mathematical oracle `(s, c) -> z` independent of `CalibrationTheoryIR` methods."""
    s_mat = np.asarray(s_rows, dtype=float)
    if s_mat.ndim == 1:
        s_mat = s_mat.reshape(1, -1)
    c_vec = np.asarray(c_values, dtype=float).reshape(-1)
    if role_indices is not None:
        s_mat = s_mat[:, list(role_indices)]

    kind = str(ir_dict["ir_kind"])
    d_vec = np.asarray(ir_dict["diag_d"], dtype=float)
    b_vec = np.asarray(ir_dict["bias_b"], dtype=float)
    gamma = float(ir_dict.get("gamma", 0.0))
    u_vec = np.asarray(ir_dict.get("u_vec") or (), dtype=float)
    v_vec = np.asarray(ir_dict.get("v_vec") or (), dtype=float)
    m_mat = np.asarray(ir_dict.get("full_matrix_m") or (), dtype=float)
    q_vec = np.asarray(ir_dict.get("quad_warp_q") or (), dtype=float)

    n_rows, k = s_mat.shape
    z_out = np.zeros((n_rows, k), dtype=float)
    for idx in range(n_rows):
        c_val = float(c_vec[idx])
        w = s_mat[idx] - b_vec
        j_op = np.diag(d_vec)
        if kind == "coupled_rank1_calibration" and abs(c_val) > 0.0:
            j_op = j_op + (gamma * c_val) * np.outer(u_vec, v_vec)
        elif kind in {"full_linear_calibration", "nonlinear_warp_calibration"} and abs(c_val) > 0.0:
            j_op = j_op + c_val * m_mat
        z_row = np.linalg.solve(j_op, w)
        if kind == "nonlinear_warp_calibration":
            z_row = z_row + (c_val * c_val) * q_vec * (w * w)
        z_out[idx] = z_row
    return z_out


@dataclass(frozen=True)
class CalibrationTheoryIR:
    """Compact typed numerical calibration operator IR with standalone mathematical semantics (`C01`)."""

    ir_kind: str
    n_channels: int
    diag_d: tuple[float, ...]
    bias_b: tuple[float, ...]
    gamma: float = 0.0
    u_vec: tuple[float, ...] = ()
    v_vec: tuple[float, ...] = ()
    full_matrix_m: tuple[tuple[float, ...], ...] = ()
    quad_warp_q: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.ir_kind not in CALIBRATION_IR_KINDS:
            raise ValueError(f"Unsupported CalibrationTheoryIR kind: {self.ir_kind!r}")
        k = int(self.n_channels)
        if k < 2:
            raise ValueError("n_channels must be >= 2")
        if len(self.diag_d) != k or len(self.bias_b) != k:
            raise ValueError("diag_d and bias_b must match n_channels")
        if any(not math.isfinite(v) or abs(v) <= 0.0 for v in self.diag_d):
            raise ValueError("diag_d entries must be finite and non-zero")
        if any(not math.isfinite(v) for v in self.bias_b):
            raise ValueError("bias_b entries must be finite")
        if self.ir_kind == "coupled_rank1_calibration":
            if len(self.u_vec) != k or len(self.v_vec) != k:
                raise ValueError("coupled_rank1_calibration requires u_vec and v_vec of length n_channels")
        if self.ir_kind in {"full_linear_calibration", "nonlinear_warp_calibration"}:
            if len(self.full_matrix_m) != k or any(len(row) != k for row in self.full_matrix_m):
                raise ValueError(f"{self.ir_kind} requires KxK full_matrix_m")
        if self.ir_kind == "nonlinear_warp_calibration" and len(self.quad_warp_q) != k:
            raise ValueError("nonlinear_warp_calibration requires quad_warp_q of length n_channels")

    def parameter_count(self) -> int:
        k = self.n_channels
        if self.ir_kind == "diagonal_calibration":
            return 2 * k
        if self.ir_kind == "coupled_rank1_calibration":
            return 4 * k - 1
        if self.ir_kind == "full_linear_calibration":
            return 2 * k + k * k
        return 3 * k + k * k

    def complexity_surrogate(self) -> float:
        """Deterministic heuristic complexity surrogate (`P2-02`: fixed-weight structural + parameter penalty)."""
        structural_overhead = {
            "diagonal_calibration": 4.0,
            "coupled_rank1_calibration": 7.5,
            "full_linear_calibration": 12.0,
            "nonlinear_warp_calibration": 18.5,
        }[self.ir_kind]
        return float(structural_overhead + 2.25 * self.parameter_count())

    def description_bits(self) -> float:
        """Backward-compatible alias for `complexity_surrogate()`."""
        return self.complexity_surrogate()

    def operator_matrix(self, c_val: float) -> np.ndarray:
        """Build forward linear channel operator `J(c)`."""
        mat = np.diag(np.asarray(self.diag_d, dtype=float))
        c = float(c_val)
        if self.ir_kind == "coupled_rank1_calibration" and abs(c) > 0.0:
            u = np.asarray(self.u_vec, dtype=float)
            v = np.asarray(self.v_vec, dtype=float)
            mat = mat + (float(self.gamma) * c) * np.outer(u, v)
        elif self.ir_kind in {"full_linear_calibration", "nonlinear_warp_calibration"} and abs(c) > 0.0:
            m_arr = np.asarray(self.full_matrix_m, dtype=float)
            mat = mat + c * m_arr
        return mat

    def linear_operator_svd_stats(self, c_val: float) -> tuple[float, float, float]:
        """Compute exact 2-norm singular value bounds `(sigma_max, sigma_min, kappa_2 = sigma_max / sigma_min)`."""
        j_mat = self.operator_matrix(c_val)
        s_vals = np.linalg.svd(j_mat, compute_uv=False)
        s_max = float(s_vals[0])
        s_min = float(s_vals[-1])
        if s_min <= 1e-15 or not math.isfinite(s_max) or not math.isfinite(s_min):
            return s_max, s_min, float("inf")
        return s_max, s_min, float(s_max / s_min)

    def local_map_jacobian_cond_2(self, s_row: np.ndarray, c_val: float) -> float:
        """Compute 2-norm condition number of local sensitivity `dz / ds` (distinguishes nonlinear warp Jacobian)."""
        _, s_min, lin_cond = self.linear_operator_svd_stats(c_val)
        if not math.isfinite(lin_cond) or s_min <= 1e-15:
            return float("inf")
        if self.ir_kind != "nonlinear_warp_calibration" or abs(float(c_val)) == 0.0:
            return lin_cond
        j_inv = np.linalg.inv(self.operator_matrix(c_val))
        b_vec = np.asarray(self.bias_b, dtype=float)
        q_vec = np.asarray(self.quad_warp_q, dtype=float)
        centered = np.asarray(s_row, dtype=float).reshape(-1) - b_vec
        dz_ds = j_inv + (2.0 * (float(c_val) ** 2)) * np.diag(q_vec * centered)
        sv = np.linalg.svd(dz_ds, compute_uv=False)
        if float(sv[-1]) <= 1e-15:
            return float("inf")
        return float(sv[0] / sv[-1])

    def batch_numerical_diagnostics(
        self,
        s_rows: np.ndarray,
        c_values: np.ndarray,
        role_indices: tuple[int, ...] | None = None,
        parameter_constraints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate true 2-norm condition numbers & parameter constraints across a batch (`R3-06`)."""
        s_arr = np.asarray(s_rows, dtype=float)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(1, -1)
        if role_indices is not None:
            s_arr = s_arr[:, list(role_indices)]
        c_arr = np.asarray(c_values, dtype=float).reshape(-1)

        constraints = parameter_constraints or {}
        min_abs_d_req = float(constraints.get("min_abs_diag_d", 0.05))
        max_cond_req = float(constraints.get("max_cond_number", 100.0))
        min_sv_req = float(constraints.get("min_singular_value", 1e-4))

        min_abs_d = min(abs(float(v)) for v in self.diag_d)
        max_lin_cond = 0.0
        min_sv = float("inf")
        max_map_cond = 0.0
        for idx in range(s_arr.shape[0]):
            c_v = float(c_arr[idx])
            _, sv_min, k2 = self.linear_operator_svd_stats(c_v)
            max_lin_cond = max(max_lin_cond, k2)
            min_sv = min(min_sv, sv_min)
            max_map_cond = max(max_map_cond, self.local_map_jacobian_cond_2(s_arr[idx], c_v))

        ok = (
            min_abs_d >= min_abs_d_req
            and math.isfinite(max_lin_cond)
            and max_lin_cond <= max_cond_req
            and min_sv >= min_sv_req
        )
        return {
            "min_abs_diag_d": float(min_abs_d),
            "max_cond_number": float(max_lin_cond),
            "min_singular_value": float(min_sv if math.isfinite(min_sv) else 0.0),
            "max_map_jacobian_cond": float(max_map_cond),
            "numerical_constraints_ok": bool(ok),
        }

    def evaluate_calibration(
        self,
        s_rows: np.ndarray,
        c_values: np.ndarray,
        role_indices: tuple[int, ...] | None = None,
    ) -> np.ndarray:
        """Execute calibration `z = C_T(s, c)` purely from IR parameters (zero source code execution)."""
        s_arr = np.asarray(s_rows, dtype=float)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(1, -1)
        c_arr = np.asarray(c_values, dtype=float).reshape(-1)
        if s_arr.shape[0] != c_arr.shape[0]:
            raise ValueError("s_rows and c_values batch lengths must match")
        if role_indices is not None:
            s_arr = s_arr[:, list(role_indices)]

        b_vec = np.asarray(self.bias_b, dtype=float)
        out = np.zeros_like(s_arr, dtype=float)
        for idx in range(s_arr.shape[0]):
            centered = s_arr[idx] - b_vec
            j_mat = self.operator_matrix(float(c_arr[idx]))
            z_lin = np.linalg.solve(j_mat, centered)
            if self.ir_kind == "nonlinear_warp_calibration":
                q_vec = np.asarray(self.quad_warp_q, dtype=float)
                z_lin = z_lin + (float(c_arr[idx]) ** 2) * q_vec * (centered**2)
            out[idx] = z_lin
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "ir_kind": self.ir_kind,
            "n_channels": self.n_channels,
            "diag_d": [float(v) for v in self.diag_d],
            "bias_b": [float(v) for v in self.bias_b],
            "gamma": float(self.gamma),
            "u_vec": [float(v) for v in self.u_vec],
            "v_vec": [float(v) for v in self.v_vec],
            "full_matrix_m": [[float(x) for x in row] for row in self.full_matrix_m],
            "quad_warp_q": [float(v) for v in self.quad_warp_q],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CalibrationTheoryIR":
        return cls(
            ir_kind=str(data["ir_kind"]),
            n_channels=int(data["n_channels"]),
            diag_d=tuple(float(v) for v in data["diag_d"]),
            bias_b=tuple(float(v) for v in data["bias_b"]),
            gamma=float(data.get("gamma", 0.0)),
            u_vec=tuple(float(v) for v in (data.get("u_vec") or ())),
            v_vec=tuple(float(v) for v in (data.get("v_vec") or ())),
            full_matrix_m=tuple(tuple(float(x) for x in row) for row in (data.get("full_matrix_m") or ())),
            quad_warp_q=tuple(float(v) for v in (data.get("quad_warp_q") or ())),
        )


def evaluate_applicability_guard_rows(
    guard_clauses: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    s_rows: np.ndarray,
    c_values: np.ndarray,
) -> tuple[bool, ...]:
    """Evaluate `applicability_guard` row-wise on `(s_rows, c_values)` (`R3-06` explicit scope check)."""
    s_arr = np.asarray(s_rows, dtype=float)
    if s_arr.ndim == 1:
        s_arr = s_arr.reshape(1, -1)
    c_arr = np.asarray(c_values, dtype=float).reshape(-1)
    n_rows, k = s_arr.shape
    if not guard_clauses:
        return tuple(True for _ in range(n_rows))

    masks: list[bool] = []
    for i in range(n_rows):
        c_v = float(c_arr[i])
        row_env: dict[str, float] = {
            "c": c_v,
            "abs_c": abs(c_v),
            "max_abs_s": float(np.max(np.abs(s_arr[i]))),
            "norm_s": float(np.linalg.norm(s_arr[i])),
        }
        for ch in range(k):
            row_env[f"s_{ch}"] = float(s_arr[i, ch])
            row_env[f"abs_s_{ch}"] = abs(float(s_arr[i, ch]))
        row_ok = True
        for cl in guard_clauses:
            fld = str(cl["field"])
            op = str(cl["op"])
            val = float(cl["value"])
            if fld not in row_env:
                row_ok = False
                break
            lhs = row_env[fld]
            if op == "<" and not (lhs < val):
                row_ok = False
            elif op == "<=" and not (lhs <= val + 1e-12):
                row_ok = False
            elif op == ">" and not (lhs > val):
                row_ok = False
            elif op == ">=" and not (lhs >= val - 1e-12):
                row_ok = False
            elif op == "==" and not (abs(lhs - val) <= 1e-9):
                row_ok = False
            if not row_ok:
                break
        masks.append(row_ok)
    return tuple(masks)


@dataclass
class TheoryExecutableContract:
    """First-class bidirectional contract linking an M11 `TheoryNode` to executable program instances."""

    theory_node_id: str
    theory_node_version: int
    abstract_operator_ir: CalibrationTheoryIR
    input_roles: tuple[str, ...]
    output_contract: dict[str, Any]
    applicability_guard: list[dict[str, Any]]
    invariants: list[str]
    parameter_constraints: dict[str, Any]
    instance_binding: dict[str, Any] = field(default_factory=dict)
    executable_code_sha256: str = ""
    verification_receipt_ids: list[str] = field(default_factory=list)
    ir_description_bits: float = 0.0
    ir_complexity_surrogate: float = 0.0

    def __post_init__(self) -> None:
        comp = self.abstract_operator_ir.complexity_surrogate()
        if self.ir_complexity_surrogate <= 0.0:
            self.ir_complexity_surrogate = comp
        if self.ir_description_bits <= 0.0:
            self.ir_description_bits = self.ir_complexity_surrogate

    def contract_digest(self) -> str:
        return canonical_json_hash(
            {
                "theory_node_id": self.theory_node_id,
                "theory_node_version": self.theory_node_version,
                "abstract_operator_ir": self.abstract_operator_ir.to_dict(),
                "input_roles": list(self.input_roles),
                "output_contract": self.output_contract,
                "applicability_guard": self.applicability_guard,
                "invariants": self.invariants,
                "parameter_constraints": self.parameter_constraints,
            },
            length=64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "theory_node_id": self.theory_node_id,
            "theory_node_version": self.theory_node_version,
            "abstract_operator_ir": self.abstract_operator_ir.to_dict(),
            "input_roles": list(self.input_roles),
            "output_contract": deepcopy(self.output_contract),
            "applicability_guard": deepcopy(self.applicability_guard),
            "invariants": list(self.invariants),
            "parameter_constraints": deepcopy(self.parameter_constraints),
            "instance_binding": deepcopy(self.instance_binding),
            "executable_code_sha256": self.executable_code_sha256,
            "verification_receipt_ids": list(self.verification_receipt_ids),
            "ir_description_bits": float(self.ir_description_bits),
            "ir_complexity_surrogate": float(self.ir_complexity_surrogate),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TheoryExecutableContract":
        return cls(
            theory_node_id=str(data["theory_node_id"]),
            theory_node_version=int(data["theory_node_version"]),
            abstract_operator_ir=CalibrationTheoryIR.from_dict(data["abstract_operator_ir"]),
            input_roles=tuple(str(r) for r in data["input_roles"]),
            output_contract=deepcopy(data["output_contract"]),
            applicability_guard=deepcopy(data["applicability_guard"]),
            invariants=list(data["invariants"]),
            parameter_constraints=deepcopy(data["parameter_constraints"]),
            instance_binding=deepcopy(data.get("instance_binding") or {}),
            executable_code_sha256=str(data.get("executable_code_sha256", "")),
            verification_receipt_ids=list(data.get("verification_receipt_ids") or []),
            ir_description_bits=float(data.get("ir_description_bits", 0.0)),
            ir_complexity_surrogate=float(data.get("ir_complexity_surrogate", data.get("ir_description_bits", 0.0))),
        )


# ============================================================================
# 2. Task Specifications, Program Artifacts, Receipts & `TheoryEvidenceAdapter`
# ============================================================================


@dataclass(frozen=True)
class TaskContextSpec:
    """Public downstream task specification (ZERO ground-truth calibration parameters or answer logs)."""

    instance_id: str
    domain: str
    task_kind: str  # "estimator" | "optimizer" | "controller" | "monitor"
    n_channels: int
    channel_names: tuple[str, ...]
    public_task_params: dict[str, Any]
    tolerance: float
    role_binding: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.task_kind not in SUPPORTED_TASK_KINDS:
            raise ValueError(f"Unsupported task_kind: {self.task_kind!r}")
        if len(self.channel_names) != self.n_channels:
            raise ValueError("channel_names length must equal n_channels")


@dataclass(frozen=True)
class CompiledProgramSpec:
    """Standalone executable Python program generated by the frozen deterministic instantiator."""

    instance_id: str
    domain: str
    task_kind: str
    theory_node_id: str
    theory_node_version: int
    theory_contract_digest: str
    executable_code: str
    executable_code_sha256: str
    task_context: TaskContextSpec
    is_local_patched: bool = False
    binding_version: int = 1


@dataclass
class ProgramExecutionReceipt:
    """Verified subprocess execution receipt with orthogonal 4-flag contract (`R3-06`)."""

    receipt_id: str
    instance_id: str
    domain: str
    task_kind: str
    theory_node_id: str
    theory_node_version: int
    executable_code_sha256: str
    exit_code: int
    timed_out: bool
    stderr: str
    z_hat_rows: list[list[float]]
    task_outputs: list[list[float]]
    max_cond_number: float
    constraint_feasible: bool
    rmse: float
    tolerance: float
    passed: bool
    elapsed_ms: float
    min_singular_value: float = 0.0
    max_map_jacobian_cond: float = 0.0
    execution_ok: bool = False
    in_scope: bool = True
    numerical_constraints_ok: bool = True
    prediction_passed: bool = False
    input_digest: str = ""
    output_digest: str = ""
    reference_targets_digest: str = ""

    def receipt_sha256(self) -> str:
        return canonical_json_hash(self.to_dict(include_arrays=False), length=64)

    def to_dict(self, *, include_arrays: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "receipt_id": self.receipt_id,
            "instance_id": self.instance_id,
            "domain": self.domain,
            "task_kind": self.task_kind,
            "theory_node_id": self.theory_node_id,
            "theory_node_version": self.theory_node_version,
            "executable_code_sha256": self.executable_code_sha256,
            "exit_code": self.exit_code,
            "timed_out": self.timed_out,
            "stderr": self.stderr,
            "max_cond_number": float(self.max_cond_number) if math.isfinite(self.max_cond_number) else None,
            "min_singular_value": float(self.min_singular_value),
            "max_map_jacobian_cond": float(self.max_map_jacobian_cond) if math.isfinite(self.max_map_jacobian_cond) else None,
            "constraint_feasible": self.constraint_feasible,
            "execution_ok": self.execution_ok,
            "in_scope": self.in_scope,
            "numerical_constraints_ok": self.numerical_constraints_ok,
            "prediction_passed": self.prediction_passed,
            "rmse": float(self.rmse) if math.isfinite(self.rmse) else None,
            "tolerance": float(self.tolerance),
            "passed": self.passed,
            "elapsed_ms": round(float(self.elapsed_ms), 3),
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "reference_targets_digest": self.reference_targets_digest,
        }
        if include_arrays:
            payload["z_hat_rows"] = self.z_hat_rows
            payload["task_outputs"] = self.task_outputs
        return payload


class EvidenceImmutabilityError(ValueError):
    """Raised when registering or reconciling conflicting vector evidence under an existing `observation_id`."""


def compute_reference_targets_digest(reference_targets: Any) -> str:
    """Compute canonical 64-hex SHA-256 over full 2D vector `reference_targets` (shape + channel order + values)."""
    y_arr = np.asarray(reference_targets, dtype=float)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(-1, 1)
    if y_arr.ndim != 2:
        raise ValueError(f"reference_targets must be 1D or 2D array, got shape {y_arr.shape}")
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("reference_targets must contain only finite numeric values")
    rows = [[float(v) for v in row] for row in y_arr]
    return canonical_json_hash(
        {
            "schema_version": "m11_4_reference_targets_v2",
            "shape": [int(y_arr.shape[0]), int(y_arr.shape[1])],
            "y_targets": rows,
        },
        length=64,
    )


def build_immutable_vector_evidence_payload(
    evidence_batch: dict[str, Any],
    *,
    observation_id: str | None = None,
    observation_context: dict[str, Any] | None = None,
    reference_targets: Any | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Build canonical full-vector evidence payload and return `(payload, h_D, reference_targets_digest)` (`C1`).

    Separates immutable empirical observation identity `h_D` from mutable theory/IR verification binding `h_V`:
    `h_D` covers all output channels (`y_targets` shape & values), `s_rows`, `c_values`, `channel_names`,
    `declared_role_binding`, `public_task_params`, `task_kind`, `n_channels`, `instance_id`, `domain`,
    `observation_id`, `observation_context`, and `tolerance`, while excluding `theory_version` and IR digests.
    """
    ctx: TaskContextSpec = evidence_batch["task_context"]
    obs_id = str(observation_id if observation_id is not None else f"obl:{ctx.instance_id}")
    s_arr = np.asarray(evidence_batch["s_rows"], dtype=float)
    if s_arr.ndim == 1:
        s_arr = s_arr.reshape(1, -1)
    c_arr = np.asarray(evidence_batch["c_values"], dtype=float).reshape(-1)

    has_ref = reference_targets is not None and len(reference_targets) > 0
    has_ev_y = "y_targets" in evidence_batch and evidence_batch["y_targets"] is not None
    if not has_ref and not has_ev_y:
        raise ValueError(f"Evidence batch for {obs_id!r} requires non-empty y_targets or reference_targets")
    if has_ref and has_ev_y:
        y_ref = np.asarray(reference_targets, dtype=float)
        y_ev = np.asarray(evidence_batch["y_targets"], dtype=float)
        if y_ref.ndim == 1:
            y_ref = y_ref.reshape(-1, 1)
        if y_ev.ndim == 1:
            y_ev = y_ev.reshape(-1, 1)
        if y_ref.shape != y_ev.shape or not np.array_equal(y_ref, y_ev, equal_nan=True):
            raise EvidenceImmutabilityError(
                f"Conflicting reference_targets vs evidence_batch['y_targets'] for {obs_id!r}"
            )
        y_true = y_ev
    else:
        y_true = np.asarray(reference_targets if has_ref else evidence_batch["y_targets"], dtype=float)
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

    if s_arr.ndim != 2 or y_true.ndim != 2:
        raise ValueError(f"s_rows and y_targets must be 2D for {obs_id!r}")
    n_rows, k = s_arr.shape
    if k != int(ctx.n_channels):
        raise ValueError(f"s_rows width {k} != task_context.n_channels {ctx.n_channels} for {obs_id!r}")
    if c_arr.shape[0] != n_rows or y_true.shape[0] != n_rows:
        raise ValueError(
            f"Row count mismatch for {obs_id!r}: s_rows={n_rows}, c_values={c_arr.shape[0]}, y_targets={y_true.shape[0]}"
        )
    if not (np.all(np.isfinite(s_arr)) and np.all(np.isfinite(c_arr)) and np.all(np.isfinite(y_true))):
        raise ValueError(f"Evidence arrays for {obs_id!r} must contain only finite values")

    obs_ctx_clean = deepcopy(observation_context if observation_context is not None else {})
    y_rows = [[float(v) for v in row] for row in y_true]
    immutable_payload: dict[str, Any] = {
        "schema_version": "m11_4_vector_evidence_v2",
        "observation_id": obs_id,
        "instance_id": str(ctx.instance_id),
        "domain": str(ctx.domain),
        "task_kind": str(ctx.task_kind),
        "n_channels": int(ctx.n_channels),
        "channel_names": [str(ch) for ch in ctx.channel_names],
        "declared_role_binding": [str(r) for r in ctx.role_binding] if ctx.role_binding is not None else None,
        "public_task_params": deepcopy(ctx.public_task_params),
        "tolerance": float(ctx.tolerance),
        "observation_context": obs_ctx_clean,
        "s_rows": [[float(v) for v in row] for row in s_arr],
        "c_values": [float(v) for v in c_arr],
        "y_targets_shape": [int(y_true.shape[0]), int(y_true.shape[1])],
        "y_targets": y_rows,
    }
    h_d = canonical_json_hash(immutable_payload, length=64)
    ref_digest = compute_reference_targets_digest(y_true)
    return immutable_payload, h_d, ref_digest


def inspect_obligation_vector_evidence(obl: ExplanationObligation) -> dict[str, Any]:
    """Inspect an `ExplanationObligation` for complete persisted M11.4 vector evidence (`C1`).

    Legacy incomplete checkpoints that only stored scalar `y[:, 0]` without `m11_4_immutable_evidence_payload`
    are explicitly marked `full_vector_payload_available=False` and NEVER fabricate missing channels.
    """
    obs_ctx = obl.observation.observable_context
    raw_payload = obs_ctx.get("m11_4_immutable_evidence_payload")
    stored_h_d = obs_ctx.get("m11_4_evidence_digest_h_D")
    explicit_avail = obs_ctx.get("full_vector_payload_available")
    if explicit_avail is False or not isinstance(raw_payload, dict) or not isinstance(stored_h_d, str) or not stored_h_d:
        return {
            "full_vector_payload_available": False,
            "evidence_digest_h_D": None,
            "reference_targets_digest": None,
            "payload": None,
            "evidence_batch": None,
            "reason": "legacy_incomplete_scalar_only_obligation",
        }

    recomputed_h_d = canonical_json_hash(raw_payload, length=64)
    if recomputed_h_d != stored_h_d:
        raise EvidenceImmutabilityError(
            f"Tampered m11_4_immutable_evidence_payload on obligation {obl.evidence_id!r}: "
            f"stored h_D={stored_h_d} != recomputed h_D={recomputed_h_d}"
        )
    if (
        str(raw_payload.get("observation_id")) != obl.evidence_id
        or str(raw_payload.get("domain")) != obl.domain
        or abs(float(raw_payload.get("tolerance", -1.0)) - float(obl.tolerance)) > 1e-15
    ):
        raise EvidenceImmutabilityError(
            f"Obligation metadata mismatch against immutable vector payload on {obl.evidence_id!r}"
        )
    y_rows = raw_payload.get("y_targets")
    if not isinstance(y_rows, list) or len(y_rows) != len(obl.observation.y_values):
        raise EvidenceImmutabilityError(f"Invalid y_targets shape on obligation {obl.evidence_id!r}")
    if any(abs(float(y_rows[i][0]) - float(obl.observation.y_values[i])) > 1e-15 for i in range(len(y_rows))):
        raise EvidenceImmutabilityError(
            f"Scalar summary y_values mismatch against y_targets[:, 0] on obligation {obl.evidence_id!r}"
        )

    role_b = raw_payload.get("declared_role_binding")
    reconstructed_ctx = TaskContextSpec(
        instance_id=str(raw_payload["instance_id"]),
        domain=str(raw_payload["domain"]),
        task_kind=str(raw_payload["task_kind"]),
        n_channels=int(raw_payload["n_channels"]),
        channel_names=tuple(str(ch) for ch in raw_payload["channel_names"]),
        public_task_params=deepcopy(raw_payload["public_task_params"]),
        tolerance=float(raw_payload["tolerance"]),
        role_binding=(tuple(str(r) for r in role_b) if role_b is not None else None),
    )
    reconstructed_batch: dict[str, Any] = {
        "task_context": reconstructed_ctx,
        "s_rows": deepcopy(raw_payload["s_rows"]),
        "c_values": deepcopy(raw_payload["c_values"]),
        "y_targets": deepcopy(raw_payload["y_targets"]),
    }
    ref_digest = compute_reference_targets_digest(raw_payload["y_targets"])
    stored_ref_dig = obs_ctx.get("m11_4_reference_targets_digest")
    if isinstance(stored_ref_dig, str) and stored_ref_dig and stored_ref_dig != ref_digest:
        raise EvidenceImmutabilityError(f"Tampered m11_4_reference_targets_digest on {obl.evidence_id!r}")

    return {
        "full_vector_payload_available": True,
        "evidence_digest_h_D": recomputed_h_d,
        "reference_targets_digest": ref_digest,
        "payload": deepcopy(raw_payload),
        "evidence_batch": reconstructed_batch,
        "reason": "ok",
    }


def reconstruct_evidence_batch_from_obligation(obl: ExplanationObligation) -> dict[str, Any]:
    """Losslessly reconstruct full vector `evidence_batch` from `obl`, or fail closed if incomplete."""
    info = inspect_obligation_vector_evidence(obl)
    if not info["full_vector_payload_available"] or info["evidence_batch"] is None:
        raise EvidenceImmutabilityError(
            f"Cannot reconstruct full vector evidence for incomplete obligation {obl.evidence_id!r}: {info['reason']}"
        )
    return info["evidence_batch"]


@dataclass(frozen=True)
class TheoryEvidenceAdapter:
    """Unified semantic adapter binding M11.4 vector IR evidence into `GlobalTheoryState` (`R3-03`, `C1`)."""

    observation_id: str
    theory_version: int
    executable_ir_digest: str
    observation_context: dict[str, Any]
    reference_targets: tuple[tuple[float, ...], ...]
    execution_receipt_ids: tuple[str, ...]
    applicable_scope: tuple[dict[str, Any], ...]
    validation_contract: dict[str, Any]

    def bind_to_theory_state(
        self,
        *,
        theory: GlobalTheoryState,
        contract: TheoryExecutableContract,
        evidence_batch: dict[str, Any],
        step_index: int,
    ) -> tuple[ExplanationObligation, dict[str, Any]]:
        """Evaluate independent `CalibrationTheoryIR` on `evidence_batch` and register/rebind an `ExplanationObligation`.

        Enforces `C1` (`P0-A`):
          - Full-vector canonical evidence identity `h_D` stored in `WorldObservation.observable_context` so
            mutating ANY output channel (`y[:, j]`) strictly changes `h_D`, `obs.observation_digest()`, and `h_V`.
          - Strict same-ID conflict rejection: if `self.observation_id` is already registered with different `h_D`
            (or as a legacy incomplete scalar-only obligation), raises `EvidenceImmutabilityError` (`ValueError`)
            without overwriting `theory.obligations` or inheriting `ever_validated`.
          - Idempotent evidence preservation when re-evaluating the exact same `h_D` against a revised theory `T1`:
            `h_D` and `obs.observation_digest()` remain invariant while verification binding `h_V` updates cleanly.
        """
        immutable_payload, h_d, ref_targets_digest = build_immutable_vector_evidence_payload(
            evidence_batch,
            observation_id=self.observation_id,
            observation_context=self.observation_context,
            reference_targets=self.reference_targets if self.reference_targets else None,
        )

        prior_obl = theory.obligations.get(self.observation_id)
        if prior_obl is not None:
            prior_info = inspect_obligation_vector_evidence(prior_obl)
            if not prior_info["full_vector_payload_available"]:
                raise EvidenceImmutabilityError(
                    f"Cannot overwrite legacy incomplete obligation {self.observation_id!r} without full vector payload"
                )
            if prior_info["evidence_digest_h_D"] != h_d:
                raise EvidenceImmutabilityError(
                    f"Conflicting immutable vector evidence for {self.observation_id!r}: "
                    f"existing h_D={prior_info['evidence_digest_h_D']} != incoming h_D={h_d}"
                )

        canonical_batch: dict[str, Any] = {
            **evidence_batch,
            "y_targets": immutable_payload["y_targets"],
        }
        ctx: TaskContextSpec = canonical_batch["task_context"]
        s_arr = np.asarray(immutable_payload["s_rows"], dtype=float)
        c_arr = np.asarray(immutable_payload["c_values"], dtype=float).reshape(-1)
        y_true = np.asarray(immutable_payload["y_targets"], dtype=float)

        ir_eval = evaluate_independent_ir_on_evidence(contract, canonical_batch)
        n_rows, k = s_arr.shape
        y_pred_mat = np.asarray(ir_eval["y_ir"], dtype=float)
        y_scalar_pred = tuple(
            float(y_pred_mat[i, 0]) if (y_pred_mat.shape == y_true.shape and math.isfinite(y_pred_mat[i, 0])) else math.nan
            for i in range(n_rows)
        )

        if prior_obl is not None:
            # Same `h_D` verified above: preserve original immutable `WorldObservation` idempotently!
            obs = prior_obl.observation
        else:
            feature_names = (*ctx.channel_names, "c", "abs_c")
            x_rows = tuple(
                tuple([*(float(v) for v in s_arr[i]), float(c_arr[i]), abs(float(c_arr[i]))])
                for i in range(n_rows)
            )
            y_scalar_true = tuple(float(y_true[i, 0]) for i in range(n_rows))
            obs = WorldObservation(
                evidence_id=self.observation_id,
                step_index=step_index,
                domain=ctx.domain,
                feature_names=feature_names,
                x_rows=x_rows,
                y_values=y_scalar_true,
                tolerance=ctx.tolerance,
                observable_context={
                    "instance_id": ctx.instance_id,
                    "task_kind": ctx.task_kind,
                    "n_channels": k,
                    "adapter_version": "m11_4_r3_v2",
                    "full_vector_payload_available": True,
                    "m11_4_evidence_digest_h_D": h_d,
                    "m11_4_reference_targets_digest": ref_targets_digest,
                    "m11_4_immutable_evidence_payload": immutable_payload,
                    **self.observation_context,
                },
            )

        in_scope_mask = ir_eval["in_scope_rows"]
        num_ok = bool(ir_eval["numerical_constraints_ok"] and ir_eval["feasible"])
        valid_mask = tuple(bool(num_ok and np.all(np.isfinite(y_pred_mat[i]))) for i in range(n_rows))

        if not np.all(np.isfinite(y_pred_mat)) or not num_ok:
            exec_status = NONFINITE if not np.all(np.isfinite(y_pred_mat)) else EXECUTION_ERROR
            fail_reason = "ir_numerical_constraints_or_feasibility_failed"
        elif not all(in_scope_mask):
            exec_status = OUT_OF_SCOPE
            fail_reason = "outside_frozen_applicability_guard"
        else:
            exec_status = VALID_IN_SCOPE
            fail_reason = ""

        bound_versions = {contract.theory_node_id: int(contract.theory_node_version)}
        pred_res = PredictionResult(
            values=y_scalar_pred,
            valid_mask=valid_mask,
            in_scope_mask=in_scope_mask,
            explanation_path=[contract.theory_node_id],
            bound_node_versions=bound_versions,
            execution_status=exec_status,
            failure_reason=fail_reason,
        )

        ir_rmse = float(ir_eval["ir_rmse"])
        ir_max_abs = float(ir_eval["ir_max_abs"])
        validated_now = bool(exec_status == VALID_IN_SCOPE and ir_rmse <= ctx.tolerance + 1e-12)
        ever_val = bool(validated_now or (prior_obl.ever_validated if prior_obl is not None else False))
        first_val_at = (
            prior_obl.first_validated_at
            if (prior_obl is not None and prior_obl.first_validated_at is not None)
            else (int(theory.theory_version) if validated_now else None)
        )
        guard_dig = canonical_json_hash(contract.applicability_guard)
        effective_roles = ir_eval["effective_role_binding"]
        verification_binding_payload = {
            "schema_version": "m11_4_verification_binding_v2",
            "evidence_digest_h_D": h_d,
            "observation_digest": obs.observation_digest(),
            "reference_targets_digest": ref_targets_digest,
            "executable_ir_digest": contract.contract_digest(),
            "theory_version": int(theory.theory_version),
            "bound_node_versions": sorted(bound_versions.items()),
            "role_binding": [str(r) for r in effective_roles],
            "bound_guard_digest": guard_dig,
            "verifier_version": "m11_4_r3_v2",
            "execution_status": exec_status,
            "validated": bool(validated_now),
            "ir_rmse": round(ir_rmse, 12) if math.isfinite(ir_rmse) else "inf",
        }
        h_v = canonical_json_hash(verification_binding_payload, length=64)

        obl = ExplanationObligation(
            evidence_id=self.observation_id,
            domain=ctx.domain,
            observation_digest=obs.observation_digest(),
            observation=obs,
            tolerance=ctx.tolerance,
            explanation_path=[contract.theory_node_id],
            bound_node_versions=bound_versions,
            bound_guard_digest=guard_dig,
            residual_rmse=ir_rmse,
            residual_max_abs=ir_max_abs,
            epistemic_status="explained" if validated_now else ("refuted" if (ever_val and exec_status == VALID_IN_SCOPE) else "unresolved"),
            certificate_hash=h_v,
            ever_validated=ever_val,
            first_validated_at=first_val_at,
            execution_status=exec_status,
            failure_reason=fail_reason,
            prediction_result=pred_res,
        )
        # Checked registration via `theory._obligation_for_observation(obs)` before writing!
        theory._obligation_for_observation(obs)
        theory.obligations[self.observation_id] = obl
        vr_id = theory.verification_receipts.record(
            "explain_obligation",
            evidence_id=self.observation_id,
            candidate_id=contract.theory_node_id,
            evidence_digest_h_D=h_d,
            reference_targets_digest=ref_targets_digest,
            verification_binding_h_V=h_v,
            ir_digest=contract.contract_digest(),
            ir_rmse=round(ir_rmse, 8) if math.isfinite(ir_rmse) else None,
            in_scope=all(in_scope_mask),
            numerical_constraints_ok=num_ok,
            validated=validated_now,
            execution_receipt_ids=list(self.execution_receipt_ids),
        )
        return obl, {
            **ir_eval,
            "evidence_digest_h_D": h_d,
            "reference_targets_digest": ref_targets_digest,
            "verification_binding_h_V": h_v,
            "verification_receipt_id": vr_id,
        }


def evaluate_independent_ir_on_evidence(
    contract: TheoryExecutableContract,
    evidence_batch: dict[str, Any],
    *,
    role_override: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Evaluate standalone `CalibrationTheoryIR` + forward task operator on `evidence_batch` (`C01`, `R3-03`)."""
    ir = contract.abstract_operator_ir
    ctx: TaskContextSpec = evidence_batch["task_context"]
    s_arr = np.asarray(evidence_batch["s_rows"], dtype=float)
    c_arr = np.asarray(evidence_batch["c_values"], dtype=float).reshape(-1)
    y_true = np.asarray(evidence_batch["y_targets"], dtype=float)

    if role_override is not None:
        active_roles = tuple(str(r) for r in role_override)
    elif ctx.role_binding is not None:
        active_roles = tuple(str(r) for r in ctx.role_binding)
    else:
        ib_roles = (contract.instance_binding.get(ctx.instance_id) or {}).get("role_binding")
        active_roles = tuple(str(r) for r in ib_roles) if ib_roles else contract.input_roles
    role_idx = tuple(ctx.channel_names.index(r) for r in active_roles)
    in_scope_rows = evaluate_applicability_guard_rows(contract.applicability_guard, s_arr, c_arr)
    num_diag = ir.batch_numerical_diagnostics(
        s_arr,
        c_arr,
        role_indices=role_idx,
        parameter_constraints=contract.parameter_constraints,
    )

    try:
        z_ir = ir.evaluate_calibration(s_arr, c_arr, role_indices=role_idx)
        y_ir, feas = evaluate_task_operator_numpy(ctx.task_kind, z_ir, ctx.public_task_params)
        diff = y_true - y_ir
        ir_rmse = float(np.sqrt(np.mean(diff**2))) if np.all(np.isfinite(y_ir)) else float("inf")
        ir_max_abs = float(np.max(np.abs(diff))) if np.all(np.isfinite(y_ir)) else float("inf")
    except np.linalg.LinAlgError:
        z_ir = np.full_like(s_arr, np.nan)
        y_ir = np.full_like(y_true, np.nan)
        feas = False
        ir_rmse = float("inf")
        ir_max_abs = float("inf")

    return {
        "z_ir": z_ir,
        "y_ir": y_ir,
        "effective_role_binding": active_roles,
        "feasible": bool(feas),
        "in_scope_rows": in_scope_rows,
        "in_scope": bool(all(in_scope_rows)),
        "numerical_constraints_ok": bool(num_diag["numerical_constraints_ok"]),
        "max_cond_number": float(num_diag["max_cond_number"]),
        "min_singular_value": float(num_diag["min_singular_value"]),
        "max_map_jacobian_cond": float(num_diag["max_map_jacobian_cond"]),
        "ir_rmse": ir_rmse,
        "ir_max_abs": ir_max_abs,
        "ir_prediction_passed": bool(
            feas
            and num_diag["numerical_constraints_ok"]
            and math.isfinite(ir_rmse)
            and ir_rmse <= ctx.tolerance + 1e-12
        ),
    }


def evaluate_task_operator_numpy(
    task_kind: str,
    z_rows: np.ndarray,
    public_task_params: dict[str, Any],
) -> tuple[np.ndarray, bool]:
    """Reference downstream task computation given calibrated state `z_rows` (pure public task math)."""
    z_arr = np.asarray(z_rows, dtype=float)
    if z_arr.ndim == 1:
        z_arr = z_arr.reshape(1, -1)
    n_rows, k = z_arr.shape

    if task_kind == "estimator":
        h_mat = np.asarray(public_task_params["h_matrix"], dtype=float)
        return z_arr @ h_mat.T, True

    if task_kind == "optimizer":
        q_diag = np.asarray(public_task_params["q_diag"], dtype=float)
        r_shift = np.asarray(public_task_params["r_shift"], dtype=float)
        g_vec = np.asarray(public_task_params["g_vec"], dtype=float)
        cap = float(public_task_params["safety_cap"])
        q_inv = 1.0 / np.maximum(q_diag, 1e-8)
        g_qinv_g = float(np.sum((g_vec**2) * q_inv))
        actions = np.zeros((n_rows, k), dtype=float)
        feasible = True
        for i in range(n_rows):
            a_unc = (z_arr[i] + r_shift) * q_inv
            viol = float(np.dot(g_vec, a_unc)) - cap
            if viol > 0.0 and g_qinv_g > 1e-12:
                lam = viol / g_qinv_g
                a_opt = a_unc - lam * (g_vec * q_inv)
            else:
                a_opt = a_unc
            if float(np.dot(g_vec, a_opt)) > cap + 1e-6:
                feasible = False
            actions[i] = a_opt
        return actions, feasible

    if task_kind == "controller":
        k_gain = np.asarray(public_task_params["k_gain"], dtype=float)
        z_ref = np.asarray(public_task_params["z_ref"], dtype=float)
        u_max = float(public_task_params.get("u_max", 25.0))
        u_ctrl = -(z_arr - z_ref[None, :]) @ k_gain.T
        within_bounds = bool(np.all(np.abs(u_ctrl) <= u_max + 1e-6))
        return u_ctrl, within_bounds

    if task_kind == "monitor":
        w_mon = np.asarray(public_task_params["w_matrix"], dtype=float)
        tau = float(public_task_params["alarm_threshold"])
        proj = z_arr @ w_mon.T
        margins = tau - np.max(np.abs(proj), axis=1, keepdims=True)
        return np.hstack([proj, margins]), bool(np.all(np.isfinite(margins)))

    raise ValueError(f"Unknown task_kind: {task_kind!r}")


def invert_task_outputs_to_z_checked(
    task_kind: str,
    task_outputs: np.ndarray,
    public_task_params: dict[str, Any],
) -> dict[str, Any]:
    """Explicit KKT-checked task inversion (`R3-06` / `P1-03b`: refuses forged `z = Q*a - r` when `lambda > 0`)."""
    y_arr = np.asarray(task_outputs, dtype=float)
    if y_arr.ndim == 1:
        y_arr = y_arr.reshape(1, -1)
    n_rows = y_arr.shape[0]
    empty_mask = np.zeros(n_rows, dtype=bool)

    if task_kind == "estimator":
        h_mat = np.asarray(public_task_params["h_matrix"], dtype=float)
        sv = np.linalg.svd(h_mat, compute_uv=False)
        if float(sv[-1]) <= 1e-10:
            return {
                "status": "unsupported_inverse",
                "z_emp": None,
                "active_constraint_mask": np.ones(n_rows, dtype=bool),
                "active_constraint_count": n_rows,
                "reason": "rank_deficient_estimator_h_matrix",
            }
        z_rec = np.linalg.lstsq(h_mat, y_arr.T, rcond=None)[0].T
        return {
            "status": "ok",
            "z_emp": z_rec,
            "active_constraint_mask": empty_mask,
            "active_constraint_count": 0,
            "reason": "",
        }

    if task_kind == "controller":
        k_gain = np.asarray(public_task_params["k_gain"], dtype=float)
        z_ref = np.asarray(public_task_params["z_ref"], dtype=float)
        u_max = float(public_task_params.get("u_max", 25.0))
        sat_mask = np.any(np.abs(y_arr) >= u_max - 1e-6, axis=1)
        sv = np.linalg.svd(k_gain, compute_uv=False)
        if float(sv[-1]) <= 1e-10 or bool(np.any(sat_mask)):
            return {
                "status": "unsupported_inverse",
                "z_emp": None,
                "active_constraint_mask": sat_mask,
                "active_constraint_count": int(np.sum(sat_mask)),
                "reason": "saturated_or_singular_controller_gain",
            }
        dz = np.linalg.lstsq(-k_gain, y_arr.T, rcond=None)[0].T
        return {
            "status": "ok",
            "z_emp": dz + z_ref[None, :],
            "active_constraint_mask": empty_mask,
            "active_constraint_count": 0,
            "reason": "",
        }

    if task_kind == "optimizer":
        q_diag = np.asarray(public_task_params["q_diag"], dtype=float)
        r_shift = np.asarray(public_task_params["r_shift"], dtype=float)
        g_vec = np.asarray(public_task_params["g_vec"], dtype=float)
        cap = float(public_task_params["safety_cap"])
        g_dot_a = y_arr @ g_vec
        active_mask = g_dot_a >= cap - 1e-6
        n_active = int(np.sum(active_mask))
        z_interior = y_arr * q_diag[None, :] - r_shift[None, :]
        if n_active > 0:
            # KKT: Q*a = z + r - lambda*g with unknown lambda > 0 -> unique z is NOT identifiable row-wise!
            return {
                "status": "unsupported_inverse",
                "z_emp": None,
                "z_interior_subset": z_interior[~active_mask],
                "active_constraint_mask": active_mask,
                "active_constraint_count": n_active,
                "reason": f"active_qp_inequality_constraint_on_{n_active}_of_{n_rows}_rows",
            }
        return {
            "status": "ok",
            "z_emp": z_interior,
            "active_constraint_mask": active_mask,
            "active_constraint_count": 0,
            "reason": "",
        }

    if task_kind == "monitor":
        w_mon = np.asarray(public_task_params["w_matrix"], dtype=float)
        sv = np.linalg.svd(w_mon, compute_uv=False)
        if float(sv[-1]) <= 1e-10:
            return {
                "status": "unsupported_inverse",
                "z_emp": None,
                "active_constraint_mask": np.ones(n_rows, dtype=bool),
                "active_constraint_count": n_rows,
                "reason": "rank_deficient_monitor_w_matrix",
            }
        proj = y_arr[:, : w_mon.shape[0]]
        z_rec = np.linalg.lstsq(w_mon, proj.T, rcond=None)[0].T
        return {
            "status": "ok",
            "z_emp": z_rec,
            "active_constraint_mask": empty_mask,
            "active_constraint_count": 0,
            "reason": "",
        }

    return {
        "status": "unsupported_inverse",
        "z_emp": None,
        "active_constraint_mask": np.ones(n_rows, dtype=bool),
        "active_constraint_count": n_rows,
        "reason": f"unknown_task_kind:{task_kind}",
    }


# ============================================================================
# 3. Standalone Pure-Python Code Generator (`C02` + `C04` + `R3-06` Exact SVD)
# ============================================================================


def _compile_standalone_calibration_program(
    ir: CalibrationTheoryIR,
    input_roles: tuple[str, ...],
    task_context: TaskContextSpec,
    *,
    applicability_guard: list[dict[str, Any]] | None = None,
    parameter_constraints: dict[str, Any] | None = None,
) -> str:
    """Deterministic frozen code compiler emitting hermetic stdlib-only Python (`sys.executable -I`).

    Computes true 2-norm condition number `kappa_2(J) = sigma_max(J) / sigma_min(J)` via Cyclic Jacobi
    eigendecomposition of `J^T J` and evaluates `applicability_guard` row-wise (`R3-06`).
    """
    active_roles = task_context.role_binding if task_context.role_binding is not None else input_roles
    role_indices = [task_context.channel_names.index(r) for r in active_roles]

    embedded_spec = {
        "ir": ir.to_dict(),
        "role_indices": role_indices,
        "task_kind": task_context.task_kind,
        "task_params": task_context.public_task_params,
        "applicability_guard": list(applicability_guard or []),
        "parameter_constraints": dict(
            parameter_constraints or {"min_abs_diag_d": 0.05, "max_cond_number": 100.0, "min_singular_value": 1e-4}
        ),
    }
    spec_json = json.dumps(embedded_spec, sort_keys=True, separators=(",", ":"))

    return f'''"""Auto-instantiated standalone M11.4 program (hermetic stdlib execution, R3-06 2-norm kappa_2)."""
import json
import math
import sys

SPEC = json.loads({spec_json!r})


def _solve_linear_system(mat, rhs):
    n = len(rhs)
    a = [list(map(float, row)) + [float(rhs[i])] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-15:
            raise ZeroDivisionError("Singular calibration operator matrix")
        a[col], a[piv] = a[piv], a[col]
        div = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= div
        for r in range(n):
            if r != col and abs(a[r][col]) > 0.0:
                factor = a[r][col]
                for j in range(col, n + 1):
                    a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


def _invert_matrix(mat):
    n = len(mat)
    cols = []
    for j in range(n):
        e = [1.0 if i == j else 0.0 for i in range(n)]
        cols.append(_solve_linear_system(mat, e))
    return [[cols[j][i] for j in range(n)] for i in range(n)]


def _matrix_2norm_svd_stats(mat):
    """Exact 2-norm (sigma_max, sigma_min, kappa_2) via Cyclic Jacobi on symmetric G = mat^T @ mat."""
    n = len(mat)
    g = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            s = sum(float(mat[r][i]) * float(mat[r][j]) for r in range(n))
            g[i][j] = s
            g[j][i] = s
    for _ in range(40):
        max_off = 0.0
        p_idx, q_idx = 0, 1
        for i in range(n):
            for j in range(i + 1, n):
                if abs(g[i][j]) > max_off:
                    max_off = abs(g[i][j])
                    p_idx, q_idx = i, j
        if max_off <= 1e-18 * max(1.0, max(abs(g[i][i]) for i in range(n))):
            break
        app = g[p_idx][p_idx]
        aqq = g[q_idx][q_idx]
        apq = g[p_idx][q_idx]
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 / (tau + math.hypot(1.0, tau))) if tau >= 0.0 else (-1.0 / (-tau + math.hypot(1.0, tau)))
        c_rot = 1.0 / math.hypot(1.0, t)
        s_rot = t * c_rot
        g[p_idx][p_idx] = app - t * apq
        g[q_idx][q_idx] = aqq + t * apq
        g[p_idx][q_idx] = 0.0
        g[q_idx][p_idx] = 0.0
        for r in range(n):
            if r != p_idx and r != q_idx:
                grp = g[r][p_idx]
                grq = g[r][q_idx]
                g[r][p_idx] = c_rot * grp - s_rot * grq
                g[p_idx][r] = g[r][p_idx]
                g[r][q_idx] = s_rot * grp + c_rot * grq
                g[q_idx][r] = g[r][q_idx]
    svals = [math.sqrt(max(0.0, g[i][i])) for i in range(n)]
    s_max = max(svals)
    s_min = min(svals)
    if s_min <= 1e-15:
        return s_max, s_min, float("inf")
    return s_max, s_min, s_max / s_min


def _check_guard_row(s_raw, c_val):
    clauses = SPEC.get("applicability_guard") or []
    if not clauses:
        return True
    c_f = float(c_val)
    env = {{
        "c": c_f,
        "abs_c": abs(c_f),
        "max_abs_s": max(abs(float(x)) for x in s_raw),
        "norm_s": math.sqrt(sum(float(x) * float(x) for x in s_raw)),
    }}
    for idx, val in enumerate(s_raw):
        env[f"s_{{idx}}"] = float(val)
        env[f"abs_s_{{idx}}"] = abs(float(val))
    for cl in clauses:
        fld = cl["field"]
        op = cl["op"]
        rhs = float(cl["value"])
        if fld not in env:
            return False
        lhs = env[fld]
        if op == "<" and not (lhs < rhs):
            return False
        if op == "<=" and not (lhs <= rhs + 1e-12):
            return False
        if op == ">" and not (lhs > rhs):
            return False
        if op == ">=" and not (lhs >= rhs - 1e-12):
            return False
        if op == "==" and not (abs(lhs - rhs) <= 1e-9):
            return False
    return True


def calibrate_row(s_raw, c_val):
    ir = SPEC["ir"]
    ridx = SPEC["role_indices"]
    s = [float(s_raw[idx]) for idx in ridx]
    k = ir["n_channels"]
    b = ir["bias_b"]
    d = ir["diag_d"]
    centered = [s[i] - b[i] for i in range(k)]
    mat = [[0.0] * k for _ in range(k)]
    for i in range(k):
        mat[i][i] = float(d[i])
    kind = ir["ir_kind"]
    c = float(c_val)
    if kind == "coupled_rank1_calibration" and abs(c) > 0.0:
        gamma = float(ir["gamma"])
        u = ir["u_vec"]
        v = ir["v_vec"]
        for i in range(k):
            for j in range(k):
                mat[i][j] += gamma * c * float(u[i]) * float(v[j])
    elif kind in ("full_linear_calibration", "nonlinear_warp_calibration") and abs(c) > 0.0:
        m = ir["full_matrix_m"]
        for i in range(k):
            for j in range(k):
                mat[i][j] += c * float(m[i][j])
    _, sv_min, cond_2 = _matrix_2norm_svd_stats(mat)
    z = _solve_linear_system(mat, centered)
    map_cond = cond_2
    if kind == "nonlinear_warp_calibration":
        q = ir["quad_warp_q"]
        z = [z[i] + (c * c) * float(q[i]) * (centered[i] ** 2) for i in range(k)]
        if abs(c) > 0.0 and math.isfinite(cond_2):
            j_inv = _invert_matrix(mat)
            for i in range(k):
                j_inv[i][i] += 2.0 * (c * c) * float(q[i]) * centered[i]
            _, _, map_cond = _matrix_2norm_svd_stats(j_inv)
    return z, cond_2, sv_min, map_cond


def run_task_row(z):
    tk = SPEC["task_kind"]
    tp = SPEC["task_params"]
    k = len(z)
    if tk == "estimator":
        h = tp["h_matrix"]
        return [sum(float(h[r][c]) * z[c] for c in range(k)) for r in range(len(h))], True
    if tk == "optimizer":
        qd = tp["q_diag"]
        rs = tp["r_shift"]
        gv = tp["g_vec"]
        cap = float(tp["safety_cap"])
        qinv = [1.0 / max(float(qd[i]), 1e-8) for i in range(k)]
        a_unc = [(z[i] + float(rs[i])) * qinv[i] for i in range(k)]
        viol = sum(float(gv[i]) * a_unc[i] for i in range(k)) - cap
        denom = sum((float(gv[i]) ** 2) * qinv[i] for i in range(k))
        if viol > 0.0 and denom > 1e-12:
            lam = viol / denom
            a_opt = [a_unc[i] - lam * float(gv[i]) * qinv[i] for i in range(k)]
        else:
            a_opt = a_unc
        feas = sum(float(gv[i]) * a_opt[i] for i in range(k)) <= cap + 1e-6
        return a_opt, feas
    if tk == "controller":
        kg = tp["k_gain"]
        zr = tp["z_ref"]
        umax = float(tp.get("u_max", 25.0))
        dz = [z[i] - float(zr[i]) for i in range(k)]
        u_out = [-sum(float(kg[r][c]) * dz[c] for c in range(k)) for r in range(len(kg))]
        feas = all(abs(v) <= umax + 1e-6 for v in u_out)
        return u_out, feas
    if tk == "monitor":
        wm = tp["w_matrix"]
        tau = float(tp["alarm_threshold"])
        proj = [sum(float(wm[r][c]) * z[c] for c in range(k)) for r in range(len(wm))]
        margin = tau - max(abs(v) for v in proj)
        return proj + [margin], math.isfinite(margin)
    raise ValueError("Unsupported task_kind")


def main():
    payload = json.loads(sys.stdin.read())
    s_rows = payload["s_rows"]
    c_vals = payload["c_values"]
    z_all = []
    y_all = []
    in_scope_all = []
    max_cond = 0.0
    min_sv = float("inf")
    max_map_cond = 0.0
    all_feas = True
    for s_row, c_val in zip(s_rows, c_vals):
        in_scope_all.append(_check_guard_row(s_row, c_val))
        z_row, cond_2, sv_min, m_cond = calibrate_row(s_row, c_val)
        y_row, feas = run_task_row(z_row)
        z_all.append(z_row)
        y_all.append(y_row)
        max_cond = max(max_cond, cond_2)
        min_sv = min(min_sv, sv_min)
        max_map_cond = max(max_map_cond, m_cond)
        all_feas = all_feas and feas
    min_abs_d = min(abs(float(v)) for v in SPEC["ir"]["diag_d"])
    sys.stdout.write(json.dumps({{
        "z_hat_rows": z_all,
        "task_outputs": y_all,
        "in_scope_rows": in_scope_all,
        "min_abs_diag_d": min_abs_d,
        "max_cond_number": max_cond if math.isfinite(max_cond) else 1e30,
        "min_singular_value": min_sv if math.isfinite(min_sv) else 0.0,
        "max_map_jacobian_cond": max_map_cond if math.isfinite(max_map_cond) else 1e30,
        "constraint_feasible": all_feas,
    }}))


if __name__ == "__main__":
    main()
'''


# ============================================================================
# 4. Unified Mechanical IR Family Fitter (`R3-06` Exact Nonlinear + Active QP)
# ============================================================================


def fit_single_calibration_ir_family(
    *,
    ir_kind: str,
    batches: list[dict[str, Any]],
    prior_ir: CalibrationTheoryIR | None = None,
) -> CalibrationTheoryIR:
    """Mechanically fit one `CalibrationTheoryIR` family across public `batches` (`R3-06`, `C4`).

    - Never forges latent `z = Q*a - r` on active-constraint QP rows (`P1-03b`); uses strictly
      interior/invertible rows for closed-form initialization and refines via forward task output loss
      whenever active-constraint rows exist or `ir_kind == 'nonlinear_warp_calibration'`.
    - Exact two-stage parameterization note (`C4` disclosure): for coupled/nonlinear families
      (`ir_kind != 'diagonal_calibration'`), `(D, b)` is fixed FIRST — either anchored to `prior_ir`'s
      validated `(diag_d, bias_b)` when `prior_ir is not None`, or estimated from `|c| <= 1e-4` (or pooled
      interior) channelwise linear regression when `prior_ir is None` — and `(M, q)` (or `(gamma, u, v)`)
      is then optimized conditional on fixed `(D, b)` rather than jointly re-optimizing `(D, b, M, q)`.
      Consequently, on `in_scope_refutation` worlds where `P1, P2` have `|c| > 1e-4` inside `ker(M)` while
      `P3` excites `(M, q)`, pooling `P1, P2, P3` with `prior_ir=None` biases `(D, b)` whereas passing
      the validated `T0` `prior_ir` preserves exact `(D, b)` and recovers `(M, q)`.
    """
    if ir_kind not in CALIBRATION_IR_KINDS:
        raise ValueError(f"Unsupported ir_kind: {ir_kind!r}")

    k = int(batches[0]["task_context"].n_channels)
    s_interior_list: list[np.ndarray] = []
    c_interior_list: list[np.ndarray] = []
    z_interior_list: list[np.ndarray] = []
    has_noninvertible_rows = False

    for ev in batches:
        ctx: TaskContextSpec = ev["task_context"]
        s_b = np.asarray(ev["s_rows"], dtype=float)
        c_b = np.asarray(ev["c_values"], dtype=float).reshape(-1)
        y_b = np.asarray(ev["y_targets"], dtype=float)
        inv = invert_task_outputs_to_z_checked(ctx.task_kind, y_b, ctx.public_task_params)
        if inv["status"] == "ok" and inv["z_emp"] is not None:
            s_interior_list.append(s_b)
            c_interior_list.append(c_b)
            z_interior_list.append(np.asarray(inv["z_emp"], dtype=float))
        else:
            has_noninvertible_rows = True
            act_mask = np.asarray(inv["active_constraint_mask"], dtype=bool)
            if ctx.task_kind == "optimizer" and int(np.sum(~act_mask)) > 0:
                z_sub = np.asarray(inv["z_interior_subset"], dtype=float)
                s_interior_list.append(s_b[~act_mask])
                c_interior_list.append(c_b[~act_mask])
                z_interior_list.append(z_sub)

    if prior_ir is not None:
        d_base = np.asarray(prior_ir.diag_d, dtype=float).copy()
        b_base = np.asarray(prior_ir.bias_b, dtype=float).copy()
    elif s_interior_list:
        s_pool = np.vstack(s_interior_list)
        c_pool = np.concatenate(c_interior_list)
        z_pool = np.vstack(z_interior_list)
        c0_mask = np.abs(c_pool) <= 1e-4
        s_fit = s_pool[c0_mask] if int(np.sum(c0_mask)) >= k + 1 else s_pool
        z_fit = z_pool[c0_mask] if int(np.sum(c0_mask)) >= k + 1 else z_pool
        d_init: list[float] = []
        b_init: list[float] = []
        for ch in range(k):
            phi = np.column_stack([z_fit[:, ch], np.ones(s_fit.shape[0], dtype=float)])
            sol = np.linalg.lstsq(phi, s_fit[:, ch], rcond=None)[0]
            d_init.append(float(sol[0]) if abs(float(sol[0])) > 1e-3 else 1.0)
            b_init.append(float(sol[1]))
        d_base = np.asarray(d_init, dtype=float)
        b_base = np.asarray(b_init, dtype=float)
    else:
        d_base = np.ones(k, dtype=float)
        b_base = np.zeros(k, dtype=float)

    if ir_kind == "diagonal_calibration":
        if s_interior_list and not has_noninvertible_rows:
            s_all = np.vstack(s_interior_list)
            z_all = np.vstack(z_interior_list)
            d_j: list[float] = []
            b_j: list[float] = []
            for ch in range(k):
                phi = np.column_stack([z_all[:, ch], np.ones(s_all.shape[0], dtype=float)])
                sol = np.linalg.lstsq(phi, s_all[:, ch], rcond=None)[0]
                d_j.append(float(sol[0]) if abs(float(sol[0])) > 1e-4 else float(d_base[ch]))
                b_j.append(float(sol[1]))
            return CalibrationTheoryIR("diagonal_calibration", k, tuple(d_j), tuple(b_j))

        # Forward task-output nonlinear least squares when active QP constraints exist
        def _res_diag(theta: np.ndarray) -> np.ndarray:
            d_try = np.where(np.abs(theta[:k]) < 0.05, np.sign(theta[:k] + 1e-12) * 0.05, theta[:k])
            b_try = theta[k:]
            cand = CalibrationTheoryIR("diagonal_calibration", k, tuple(map(float, d_try)), tuple(map(float, b_try)))
            errs: list[np.ndarray] = []
            for ev in batches:
                ctx_e: TaskContextSpec = ev["task_context"]
                zp = cand.evaluate_calibration(np.asarray(ev["s_rows"], dtype=float), np.asarray(ev["c_values"], dtype=float))
                yp, _ = evaluate_task_operator_numpy(ctx_e.task_kind, zp, ctx_e.public_task_params)
                errs.append((yp - np.asarray(ev["y_targets"], dtype=float)).reshape(-1))
            return np.concatenate(errs)

        opt = least_squares(_res_diag, np.concatenate([d_base, b_base]), max_nfev=300)
        d_opt = np.where(np.abs(opt.x[:k]) < 0.05, np.sign(opt.x[:k] + 1e-12) * 0.05, opt.x[:k])
        return CalibrationTheoryIR(
            "diagonal_calibration",
            k,
            tuple(float(v) for v in d_opt),
            tuple(float(v) for v in opt.x[k:]),
        )

    # Estimate coupling matrix `M` on `|c| > 1e-4` interior rows
    m_est = np.zeros((k, k), dtype=float)
    q_est = np.zeros(k, dtype=float)
    if s_interior_list:
        s_all = np.vstack(s_interior_list)
        c_all = np.concatenate(c_interior_list)
        z_all = np.vstack(z_interior_list)
        coupled_mask = np.abs(c_all) > 1e-4
        if int(np.sum(coupled_mask)) >= k:
            s_c = s_all[coupled_mask]
            c_c = c_all[coupled_mask]
            z_c = z_all[coupled_mask]
            w_c = s_c - b_base[None, :]

            if ir_kind != "nonlinear_warp_calibration":
                r_sensor = w_c - z_c * d_base[None, :]
                design_cz = z_c * c_c[:, None]
                m_est = np.linalg.lstsq(design_cz, r_sensor, rcond=None)[0].T
            else:
                # Alternating exact block least-squares for `(M, q)` in:
                # `z = (D + c M)^{-1} w + c^2 * q * w^2  <=>  w = (D + c M) (z - c^2 * q * w^2)`
                quad_feat = (c_c[:, None] ** 2) * (w_c**2)
                for _ in range(18):
                    z_tilde = z_c - quad_feat * q_est[None, :]
                    r_lin = w_c - z_tilde * d_base[None, :]
                    design_cz = z_tilde * c_c[:, None]
                    m_try = np.linalg.lstsq(design_cz, r_lin, rcond=None)[0].T
                    # Guard against singular trial `D + c M`
                    valid_m = True
                    z_lin = np.zeros_like(z_c)
                    for r_i in range(s_c.shape[0]):
                        j_mat = np.diag(d_base) + float(c_c[r_i]) * m_try
                        sv = np.linalg.svd(j_mat, compute_uv=False)
                        if float(sv[-1]) < 0.05:
                            valid_m = False
                            break
                        z_lin[r_i] = np.linalg.solve(j_mat, w_c[r_i])
                    if not valid_m:
                        break
                    m_est = m_try
                    z_rem = z_c - z_lin
                    for ch in range(k):
                        denom = float(np.dot(quad_feat[:, ch], quad_feat[:, ch]))
                        if denom > 1e-12:
                            q_est[ch] = float(np.dot(quad_feat[:, ch], z_rem[:, ch]) / denom)

    if ir_kind == "coupled_rank1_calibration":
        if np.linalg.norm(m_est) > 1e-12 and not has_noninvertible_rows:
            u_svd, sing_vals, vt_svd = np.linalg.svd(m_est, full_matrices=False)
            return CalibrationTheoryIR(
                "coupled_rank1_calibration",
                k,
                tuple(float(v) for v in d_base),
                tuple(float(v) for v in b_base),
                gamma=float(sing_vals[0]),
                u_vec=tuple(float(v) for v in u_svd[:, 0]),
                v_vec=tuple(float(v) for v in vt_svd[0, :]),
            )
        if has_noninvertible_rows:
            u0 = np.ones(k, dtype=float) / math.sqrt(k)
            v0 = np.ones(k, dtype=float) / math.sqrt(k)
            g0 = 0.2
            if np.linalg.norm(m_est) > 1e-12:
                u_s, s_s, vt_s = np.linalg.svd(m_est, full_matrices=False)
                g0, u0, v0 = float(s_s[0]), u_s[:, 0], vt_s[0, :]

            def _res_r1(theta: np.ndarray) -> np.ndarray:
                gam = float(theta[0])
                u_v = theta[1 : 1 + k]
                v_v = theta[1 + k : 1 + 2 * k]
                nu = float(np.linalg.norm(u_v))
                nv = float(np.linalg.norm(v_v))
                if nu < 1e-8 or nv < 1e-8:
                    return np.full(32, 1e3, dtype=float)
                cand = CalibrationTheoryIR(
                    "coupled_rank1_calibration",
                    k,
                    tuple(map(float, d_base)),
                    tuple(map(float, b_base)),
                    gamma=gam * nu * nv,
                    u_vec=tuple(map(float, u_v / nu)),
                    v_vec=tuple(map(float, v_v / nv)),
                )
                errs: list[np.ndarray] = []
                for ev in batches:
                    ctx_e: TaskContextSpec = ev["task_context"]
                    try:
                        zp = cand.evaluate_calibration(
                            np.asarray(ev["s_rows"], dtype=float),
                            np.asarray(ev["c_values"], dtype=float),
                        )
                        yp, _ = evaluate_task_operator_numpy(ctx_e.task_kind, zp, ctx_e.public_task_params)
                        errs.append((yp - np.asarray(ev["y_targets"], dtype=float)).reshape(-1))
                    except np.linalg.LinAlgError:
                        errs.append(np.full(np.asarray(ev["y_targets"]).size, 1e3, dtype=float))
                return np.concatenate(errs)

            opt = least_squares(_res_r1, np.concatenate([[g0], u0, v0]), max_nfev=350)
            u_f = opt.x[1 : 1 + k]
            v_f = opt.x[1 + k : 1 + 2 * k]
            nu_f = max(float(np.linalg.norm(u_f)), 1e-8)
            nv_f = max(float(np.linalg.norm(v_f)), 1e-8)
            return CalibrationTheoryIR(
                "coupled_rank1_calibration",
                k,
                tuple(float(v) for v in d_base),
                tuple(float(v) for v in b_base),
                gamma=float(opt.x[0] * nu_f * nv_f),
                u_vec=tuple(float(v) for v in (u_f / nu_f)),
                v_vec=tuple(float(v) for v in (v_f / nv_f)),
            )

        unit = tuple(1.0 / math.sqrt(k) for _ in range(k))
        return CalibrationTheoryIR(
            "coupled_rank1_calibration",
            k,
            tuple(float(v) for v in d_base),
            tuple(float(v) for v in b_base),
            gamma=0.0,
            u_vec=unit,
            v_vec=unit,
        )

    if ir_kind == "full_linear_calibration":
        if has_noninvertible_rows:
            def _res_fl(theta: np.ndarray) -> np.ndarray:
                m_try = theta.reshape((k, k))
                cand = CalibrationTheoryIR(
                    "full_linear_calibration",
                    k,
                    tuple(map(float, d_base)),
                    tuple(map(float, b_base)),
                    full_matrix_m=tuple(tuple(map(float, r)) for r in m_try),
                )
                errs: list[np.ndarray] = []
                for ev in batches:
                    ctx_e: TaskContextSpec = ev["task_context"]
                    try:
                        zp = cand.evaluate_calibration(
                            np.asarray(ev["s_rows"], dtype=float),
                            np.asarray(ev["c_values"], dtype=float),
                        )
                        yp, _ = evaluate_task_operator_numpy(ctx_e.task_kind, zp, ctx_e.public_task_params)
                        errs.append((yp - np.asarray(ev["y_targets"], dtype=float)).reshape(-1))
                    except np.linalg.LinAlgError:
                        errs.append(np.full(np.asarray(ev["y_targets"]).size, 1e3, dtype=float))
                return np.concatenate(errs)

            opt = least_squares(_res_fl, m_est.reshape(-1), max_nfev=350)
            m_est = opt.x.reshape((k, k))

        return CalibrationTheoryIR(
            "full_linear_calibration",
            k,
            tuple(float(v) for v in d_base),
            tuple(float(v) for v in b_base),
            full_matrix_m=tuple(tuple(float(x) for x in row) for row in m_est),
        )

    # `nonlinear_warp_calibration`: polish `(M, q)` directly on forward task output loss for exact recovery!
    coupled_evs = [ev for ev in batches if float(np.max(np.abs(np.asarray(ev["c_values"], dtype=float)))) > 1e-4]
    if coupled_evs:
        def _res_nl(theta: np.ndarray) -> np.ndarray:
            m_try = theta[: k * k].reshape((k, k))
            q_try = theta[k * k :]
            cand = CalibrationTheoryIR(
                "nonlinear_warp_calibration",
                k,
                tuple(map(float, d_base)),
                tuple(map(float, b_base)),
                full_matrix_m=tuple(tuple(map(float, r)) for r in m_try),
                quad_warp_q=tuple(map(float, q_try)),
            )
            errs: list[np.ndarray] = []
            for ev in coupled_evs:
                ctx_e: TaskContextSpec = ev["task_context"]
                try:
                    zp = cand.evaluate_calibration(
                        np.asarray(ev["s_rows"], dtype=float),
                        np.asarray(ev["c_values"], dtype=float),
                    )
                    yp, _ = evaluate_task_operator_numpy(ctx_e.task_kind, zp, ctx_e.public_task_params)
                    errs.append((yp - np.asarray(ev["y_targets"], dtype=float)).reshape(-1))
                except np.linalg.LinAlgError:
                    errs.append(np.full(np.asarray(ev["y_targets"]).size, 1e3, dtype=float))
            return np.concatenate(errs)

        x0 = np.concatenate([m_est.reshape(-1), q_est])
        init_norm = float(np.sqrt(np.mean(_res_nl(x0) ** 2)))
        if init_norm > 1e-10 or has_noninvertible_rows:
            opt = least_squares(_res_nl, x0, max_nfev=90, ftol=1e-11, xtol=1e-11, gtol=1e-11)
            m_est = opt.x[: k * k].reshape((k, k))
            q_est = opt.x[k * k :]

    return CalibrationTheoryIR(
        "nonlinear_warp_calibration",
        k,
        tuple(float(v) for v in d_base),
        tuple(float(v) for v in b_base),
        full_matrix_m=tuple(tuple(float(x) for x in row) for row in m_est),
        quad_warp_q=tuple(float(v) for v in q_est),
    )


# ============================================================================
# 5. Bidirectional `TheoryProgramBridge` (`R3-03` Authority & `R3-06` Contracts)
# ============================================================================


class TheoryProgramBridge:
    """Bidirectional Code <-> GlobalTheoryState bridge with host revision-authority enforcement."""

    def __init__(self, *, lambda_ir_mdl: float = 0.015) -> None:
        self.lambda_ir_mdl = float(lambda_ir_mdl)
        self._receipt_seq: int = 0
        self.execution_receipts: list[ProgramExecutionReceipt] = []

    def _next_receipt_id(self) -> str:
        self._receipt_seq += 1
        return f"m11_4_exec_{self._receipt_seq:04d}"

    @staticmethod
    def _register_contract_in_theory(
        theory: GlobalTheoryState,
        contract: TheoryExecutableContract,
        *,
        domain: str = "calibration_shared",
        parent_node_ids: list[str] | None = None,
        child_node_ids: list[str] | None = None,
        claim: str = "",
    ) -> TheoryNode:
        ir = contract.abstract_operator_ir
        channel_vars = [f"s_{i}" for i in range(ir.n_channels)]
        basis_terms = ["1", *channel_vars]
        weights = [0.0, *[1.0 / d for d in ir.diag_d]]
        node = TheoryNode(
            node_id=contract.theory_node_id,
            domain=domain,
            layer_role="abstract_principle",
            claim=claim or f"Executable calibration theory {ir.ir_kind} (K={ir.n_channels})",
            basis_terms=basis_terms,
            weights=weights,
            scope_guard=deepcopy(contract.applicability_guard),
            causal_parents=[*channel_vars, "c"],
            parent_node_ids=list(parent_node_ids or []),
            child_node_ids=list(child_node_ids or []),
            version=contract.theory_node_version,
            epistemic_status="active",
            metadata={
                "tolerance": float(contract.output_contract.get("tolerance", 0.05)),
                "executable_contract": contract.to_dict(),
                "contract_digest": contract.contract_digest(),
                "ir_kind": ir.ir_kind,
                "ir_complexity_surrogate": contract.ir_complexity_surrogate,
                "ir_description_bits": contract.ir_description_bits,
            },
        )
        return theory.upsert_node(node)

    @staticmethod
    def get_active_contract(
        theory: GlobalTheoryState,
        domain: str = "calibration_shared",
    ) -> TheoryExecutableContract:
        active = [
            nd
            for nd in theory.active_nodes(domain)
            if isinstance(nd.metadata.get("executable_contract"), dict)
        ]
        if not active:
            raise KeyError(f"No active TheoryExecutableContract found in domain {domain!r}")
        active.sort(key=lambda nd: (nd.version, nd.node_id), reverse=True)
        return TheoryExecutableContract.from_dict(active[0].metadata["executable_contract"])

    @staticmethod
    def _invert_task_outputs_to_z(
        task_kind: str,
        task_outputs: np.ndarray,
        public_task_params: dict[str, Any],
        s_rows: np.ndarray,
        base_ir: CalibrationTheoryIR | None = None,
    ) -> np.ndarray:
        """Checked empirical task inversion; raises `UnsupportedTaskInverseError` on active QP constraints (`R3-06`)."""
        _ = (s_rows, base_ir)
        checked = invert_task_outputs_to_z_checked(task_kind, task_outputs, public_task_params)
        if checked["status"] != "ok" or checked["z_emp"] is None:
            raise UnsupportedTaskInverseError(
                f"Cannot uniquely invert task outputs for {task_kind!r}: {checked['reason']}"
            )
        return np.asarray(checked["z_emp"], dtype=float)

    def _bind_evidence_via_adapter(
        self,
        *,
        theory: GlobalTheoryState,
        contract: TheoryExecutableContract,
        evidence_batch: dict[str, Any],
        step_index: int,
        execution_receipt_ids: list[str],
        observation_id: str | None = None,
    ) -> tuple[ExplanationObligation, dict[str, Any]]:
        ctx: TaskContextSpec = evidence_batch["task_context"]
        obs_id = str(observation_id if observation_id is not None else f"obl:{ctx.instance_id}")
        y_true = np.asarray(evidence_batch["y_targets"], dtype=float)
        if y_true.ndim == 1:
            y_true = y_true.reshape(-1, 1)

        existing = theory.obligations.get(obs_id)
        if "observation_context" in evidence_batch and isinstance(evidence_batch["observation_context"], dict):
            obs_ctx = deepcopy(evidence_batch["observation_context"])
        elif existing is not None:
            ex_info = inspect_obligation_vector_evidence(existing)
            if ex_info["full_vector_payload_available"] and isinstance(ex_info["payload"], dict):
                obs_ctx = deepcopy(ex_info["payload"].get("observation_context") or {})
            else:
                obs_ctx = {
                    "c_min": float(np.min(evidence_batch["c_values"])),
                    "c_max": float(np.max(evidence_batch["c_values"])),
                }
            step_index = existing.observation.step_index
        else:
            obs_ctx = {
                "c_min": float(np.min(evidence_batch["c_values"])),
                "c_max": float(np.max(evidence_batch["c_values"])),
            }

        adapter = TheoryEvidenceAdapter(
            observation_id=obs_id,
            theory_version=int(theory.theory_version),
            executable_ir_digest=contract.contract_digest(),
            observation_context=obs_ctx,
            reference_targets=tuple(tuple(float(x) for x in r) for r in y_true),
            execution_receipt_ids=tuple(execution_receipt_ids),
            applicable_scope=tuple(deepcopy(contract.applicability_guard)),
            validation_contract={
                "tolerance": float(ctx.tolerance),
                "parameter_constraints": deepcopy(contract.parameter_constraints),
            },
        )
        return adapter.bind_to_theory_state(
            theory=theory,
            contract=contract,
            evidence_batch=evidence_batch,
            step_index=step_index,
        )

    # ------------------------------------------------------------------
    # Method 1: `lift(verified_programs, evidence)` (`Code -> Theory`)
    # ------------------------------------------------------------------

    def lift(
        self,
        verified_programs: list[dict[str, Any]],
        evidence: list[dict[str, Any]],
        *,
        theory: GlobalTheoryState | None = None,
        domain: str = "calibration_shared",
        node_id: str = "theory_cal_T0",
    ) -> tuple[GlobalTheoryState, TheoryExecutableContract]:
        """Extract shared `T0` (`diagonal_calibration`) from verified programs `P1, P2` & register obligations."""
        if len(verified_programs) < 2 or len(evidence) < 2:
            raise ValueError("lift() requires at least 2 verified programs (P1, P2) and corresponding evidence")

        target_theory = theory if theory is not None else GlobalTheoryState()

        for prog in verified_programs:
            src = str(prog["source_code"])
            tree = ast.parse(src, mode="exec")
            for sub in ast.walk(tree):
                if isinstance(sub, ast.ImportFrom) and sub.module not in {"__future__"}:
                    raise ValueError(f"Disallowed import from {sub.module!r} in input program")

        source_outputs: list[np.ndarray] = []
        contexts: list[TaskContextSpec] = []
        observed_batches_for_fit: list[dict[str, Any]] = []
        max_obs_abs_c = 0.0

        for prog, ev in zip(verified_programs, evidence):
            ctx: TaskContextSpec = ev["task_context"]
            contexts.append(ctx)
            src_code = str(prog["source_code"])
            src_sha = hashlib.sha256(src_code.encode("utf-8")).hexdigest()
            temp_spec = CompiledProgramSpec(
                instance_id=ctx.instance_id,
                domain=domain,
                task_kind=ctx.task_kind,
                theory_node_id="raw_source_program",
                theory_node_version=0,
                theory_contract_digest="",
                executable_code=src_code,
                executable_code_sha256=src_sha,
                task_context=ctx,
            )
            rec = self.execute(
                temp_spec,
                {"s_rows": ev["s_rows"], "c_values": ev["c_values"]},
                reference_targets=ev.get("y_targets"),
                tolerance=ctx.tolerance,
            )
            if not rec.execution_ok:
                raise RuntimeError(f"Input program {ctx.instance_id} failed execution during lift(): {rec.stderr}")
            y_out = np.asarray(rec.task_outputs, dtype=float)
            source_outputs.append(y_out)
            max_obs_abs_c = max(max_obs_abs_c, float(np.max(np.abs(np.asarray(ev["c_values"], dtype=float)))))
            observed_batches_for_fit.append(
                {
                    "task_context": ctx,
                    "s_rows": ev["s_rows"],
                    "c_values": ev["c_values"],
                    "y_targets": y_out.tolist(),
                }
            )

        t0_ir = fit_single_calibration_ir_family(
            ir_kind="diagonal_calibration",
            batches=observed_batches_for_fit,
            prior_ir=None,
        )
        guard_cap = round(max(0.05, max_obs_abs_c * 1.15 + 0.02), 4)
        t0_contract = TheoryExecutableContract(
            theory_node_id=node_id,
            theory_node_version=1,
            abstract_operator_ir=t0_ir,
            input_roles=contexts[0].channel_names,
            output_contract={
                "n_channels": contexts[0].n_channels,
                "tolerance": min(c.tolerance for c in contexts),
            },
            applicability_guard=[{"field": "abs_c", "op": "<=", "value": guard_cap}],
            invariants=["invertible_diagonal_gain", "independent_channel_calibration"],
            parameter_constraints={
                "min_abs_diag_d": 0.05,
                "max_cond_number": 100.0,
                "min_singular_value": 1e-4,
            },
            instance_binding={
                c.instance_id: {
                    "role_binding": list(c.role_binding or contexts[0].channel_names),
                    "binding_version": 1,
                }
                for c in contexts
            },
        )

        receipt_ids: list[str] = []
        for idx, (ctx, ev, y_src) in enumerate(zip(contexts, evidence, source_outputs)):
            inst_prog = self.instantiate(t0_contract, ctx)
            inst_rec = self.execute(
                inst_prog,
                {"s_rows": ev["s_rows"], "c_values": ev["c_values"]},
                reference_targets=ev.get("y_targets", y_src),
                tolerance=ctx.tolerance,
            )
            diff_err = float(np.sqrt(np.mean((np.asarray(inst_rec.task_outputs, dtype=float) - y_src) ** 2)))
            if diff_err > ctx.tolerance + 1e-6 or not inst_rec.passed:
                raise ValueError(
                    f"Differential execution check failed on {ctx.instance_id}: diff_rmse={diff_err:.6f}"
                )
            receipt_ids.append(inst_rec.receipt_id)
            t0_contract.executable_code_sha256 = inst_prog.executable_code_sha256

        t0_contract.verification_receipt_ids = receipt_ids
        self._register_contract_in_theory(
            target_theory,
            t0_contract,
            domain=domain,
            claim="Lifted diagonal independent-channel calibration theory T0",
        )
        target_theory.theory_version += 1
        for step_idx, (ev, rec_id) in enumerate(zip(evidence, receipt_ids)):
            ev_with_y = dict(ev)
            if "y_targets" not in ev_with_y:
                ev_with_y["y_targets"] = source_outputs[step_idx].tolist()
            self._bind_evidence_via_adapter(
                theory=target_theory,
                contract=t0_contract,
                evidence_batch=ev_with_y,
                step_index=step_idx,
                execution_receipt_ids=[rec_id],
            )

        target_theory.revision_history.append(
            {
                "theory_version": target_theory.theory_version,
                "action": "LiftCodeToTheory",
                "node_id": node_id,
                "ir_kind": t0_ir.ir_kind,
                "verified_instances": [c.instance_id for c in contexts],
                "registered_obligations": sorted(target_theory.obligations.keys()),
            }
        )
        return target_theory, t0_contract

    # ------------------------------------------------------------------
    # Method 2: `instantiate(theory_contract, task_context)` (`C02` + `C04`)
    # ------------------------------------------------------------------

    def instantiate(
        self,
        theory_contract: TheoryExecutableContract | GlobalTheoryState,
        task_context: TaskContextSpec,
    ) -> CompiledProgramSpec:
        """Compile standalone executable Python program strictly from `TheoryExecutableContract` + `task_context`."""
        if isinstance(theory_contract, GlobalTheoryState):
            contract = self.get_active_contract(theory_contract, domain=task_context.domain)
        else:
            contract = theory_contract

        ib = contract.instance_binding.get(task_context.instance_id) or {}
        eff_ctx = task_context
        binding_ver = int(ib.get("binding_version", 1))
        if task_context.role_binding is None and ib.get("role_binding"):
            eff_ctx = TaskContextSpec(
                instance_id=task_context.instance_id,
                domain=task_context.domain,
                task_kind=task_context.task_kind,
                n_channels=task_context.n_channels,
                channel_names=task_context.channel_names,
                public_task_params=task_context.public_task_params,
                tolerance=task_context.tolerance,
                role_binding=tuple(str(r) for r in ib["role_binding"]),
            )

        code_str = _compile_standalone_calibration_program(
            ir=contract.abstract_operator_ir,
            input_roles=contract.input_roles,
            task_context=eff_ctx,
            applicability_guard=contract.applicability_guard,
            parameter_constraints=contract.parameter_constraints,
        )
        code_sha = hashlib.sha256(code_str.encode("utf-8")).hexdigest()
        return CompiledProgramSpec(
            instance_id=eff_ctx.instance_id,
            domain=eff_ctx.domain,
            task_kind=eff_ctx.task_kind,
            theory_node_id=contract.theory_node_id,
            theory_node_version=contract.theory_node_version,
            theory_contract_digest=contract.contract_digest(),
            executable_code=code_str,
            executable_code_sha256=code_sha,
            task_context=eff_ctx,
            binding_version=binding_ver,
        )

    # ------------------------------------------------------------------
    # Method 3: `execute(program_spec, public_inputs, timeout_sec=5.0)`
    # ------------------------------------------------------------------

    def _finalize_execution_receipt(
        self,
        *,
        program_spec: CompiledProgramSpec,
        stdin_payload: str,
        exit_code: int,
        timed_out: bool,
        stderr_str: str,
        stdout_str: str,
        reference_targets: Any | None,
        eff_tol: float,
        elapsed_ms: float,
        parameter_constraints: dict[str, Any] | None = None,
    ) -> ProgramExecutionReceipt:
        z_hat_rows: list[list[float]] = []
        task_outputs: list[list[float]] = []
        in_scope_rows: list[bool] = []
        min_abs_d = 1.0
        max_cond = float("inf")
        min_sv = 0.0
        max_map_cond = float("inf")
        feasible = False

        if exit_code == 0 and not timed_out and stdout_str.strip():
            try:
                parsed = json.loads(stdout_str)
                z_hat_rows = [[float(x) for x in r] for r in parsed.get("z_hat_rows", [])]
                task_outputs = [[float(x) for x in r] for r in parsed.get("task_outputs", [])]
                in_scope_rows = [bool(x) for x in parsed.get("in_scope_rows", [True] * len(task_outputs))]
                min_abs_d = float(parsed.get("min_abs_diag_d", 1.0))
                raw_cond = float(parsed.get("max_cond_number", 1.0))
                max_cond = float("inf") if raw_cond >= 1e29 else raw_cond
                min_sv = float(parsed.get("min_singular_value", 1.0))
                raw_mcond = float(parsed.get("max_map_jacobian_cond", max_cond if math.isfinite(max_cond) else 1e30))
                max_map_cond = float("inf") if raw_mcond >= 1e29 else raw_mcond
                feasible = bool(parsed.get("constraint_feasible", True))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                exit_code = 2
                stderr_str = f"MalformedOutput:{exc}"

        pc = parameter_constraints or {"min_abs_diag_d": 0.05, "max_cond_number": 100.0, "min_singular_value": 1e-4}
        min_gain_req = float(pc.get("min_abs_diag_d", 0.05))
        max_cond_req = float(pc.get("max_cond_number", 100.0))
        min_sv_req = float(pc.get("min_singular_value", 1e-4))

        execution_ok = bool(
            exit_code == 0
            and not timed_out
            and len(task_outputs) > 0
            and np.all(np.isfinite(np.asarray(task_outputs, dtype=float)))
        )
        in_scope = bool(execution_ok and all(in_scope_rows))
        numerical_constraints_ok = bool(
            execution_ok
            and feasible
            and min_abs_d >= min_gain_req
            and math.isfinite(max_cond)
            and max_cond <= max_cond_req
            and min_sv >= min_sv_req
        )

        rmse = 0.0
        if not execution_ok:
            rmse = float("inf")
            prediction_passed = False
        elif reference_targets is not None:
            y_pred = np.asarray(task_outputs, dtype=float)
            y_true = np.asarray(reference_targets, dtype=float)
            if y_pred.shape != y_true.shape:
                rmse = float("inf")
                prediction_passed = False
            else:
                rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
                prediction_passed = bool(numerical_constraints_ok and rmse <= eff_tol + 1e-12)
        else:
            prediction_passed = bool(numerical_constraints_ok)

        passed = bool(execution_ok and in_scope and numerical_constraints_ok and prediction_passed)
        in_digest = hashlib.sha256(stdin_payload.encode("utf-8")).hexdigest()
        out_digest = hashlib.sha256(json.dumps(task_outputs, separators=(",", ":")).encode("utf-8")).hexdigest()
        ref_digest = ""
        if reference_targets is not None:
            ref_arr = np.asarray(reference_targets, dtype=float)
            if np.all(np.isfinite(ref_arr)):
                ref_digest = compute_reference_targets_digest(ref_arr)
            else:
                ref_digest = hashlib.sha256(repr(ref_arr.tolist()).encode("utf-8")).hexdigest()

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
            min_singular_value=min_sv,
            max_map_jacobian_cond=max_map_cond,
            execution_ok=execution_ok,
            in_scope=in_scope,
            numerical_constraints_ok=numerical_constraints_ok,
            prediction_passed=prediction_passed,
            input_digest=in_digest,
            output_digest=out_digest,
            reference_targets_digest=ref_digest,
        )
        self.execution_receipts.append(receipt)
        return receipt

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
        """Execute `program_spec` in a real isolated Python subprocess (`-I`, clean empty env) and issue receipt."""
        t0 = time.perf_counter()
        eff_tol = float(tolerance if tolerance is not None else program_spec.task_context.tolerance)
        s_rows = [list(map(float, r)) for r in public_inputs["s_rows"]]
        c_values = [float(v) for v in public_inputs["c_values"]]
        stdin_payload = json.dumps({"s_rows": s_rows, "c_values": c_values})

        exit_code = -1
        timed_out = False
        stderr_str = ""
        stdout_str = ""

        with tempfile.TemporaryDirectory(prefix="hegel_m11_4_exec_") as tmp_dir:
            script_path = Path(tmp_dir) / "instance_prog.py"
            script_path.write_text(program_spec.executable_code, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, "-I", str(script_path)],
                    input=stdin_payload,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    cwd=tmp_dir,
                    env={},
                    check=False,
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

    # ------------------------------------------------------------------
    # Local Program Repair (`RepairProgram`) & Role Rebinding (`RebindRoles`)
    # ------------------------------------------------------------------

    def repair_program_instance(
        self,
        theory: GlobalTheoryState,
        broken_spec: CompiledProgramSpec,
        diagnostic_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        """`RepairProgram` (`R3-03`): recompile clean wrapper from unchanged shared `T0` (`0` theory mutation!)."""
        contract = self.get_active_contract(theory, domain=broken_spec.domain)
        repaired_spec = self.instantiate(contract, broken_spec.task_context)
        rec = self.execute(
            repaired_spec,
            {"s_rows": diagnostic_evidence["s_rows"], "c_values": diagnostic_evidence["c_values"]},
            reference_targets=diagnostic_evidence["y_targets"],
            tolerance=broken_spec.task_context.tolerance,
            parameter_constraints=contract.parameter_constraints,
        )
        theory.verification_receipts.record(
            "repair_program_instance",
            evidence_id=f"obl:{broken_spec.instance_id}",
            candidate_id=contract.theory_node_id,
            repaired_passed=rec.passed,
            receipt_id=rec.receipt_id,
        )
        return {
            "action": "RepairProgram",
            "theory_mutated": False,
            "theory_version": theory.theory_version,
            "program_spec": repaired_spec,
            "receipt": rec,
        }

    def rebind_instance_roles(
        self,
        theory: GlobalTheoryState,
        program_spec: CompiledProgramSpec,
        new_role_binding: tuple[str, ...] | list[str],
        diagnostic_evidence: dict[str, Any],
    ) -> dict[str, Any]:
        """`RebindRoles` (`R3-03`): update edge `binding_version` ONLY; shared IR & `theory_version` UNCHANGED!"""
        contract = self.get_active_contract(theory, domain=program_spec.domain)
        prior_ib = contract.instance_binding.get(program_spec.instance_id) or {}
        next_bind_ver = int(prior_ib.get("binding_version", 1)) + 1
        roles_tuple = tuple(str(r) for r in new_role_binding)

        contract.instance_binding[program_spec.instance_id] = {
            "role_binding": list(roles_tuple),
            "binding_version": next_bind_ver,
        }
        # Persist binding metadata on node WITHOUT incrementing `theory_version` or `theory_node_version`!
        live_node = theory.nodes[contract.theory_node_id]
        live_node.metadata["executable_contract"] = contract.to_dict()
        theory.upsert_node(live_node)

        rebound_ctx = TaskContextSpec(
            instance_id=program_spec.task_context.instance_id,
            domain=program_spec.task_context.domain,
            task_kind=program_spec.task_context.task_kind,
            n_channels=program_spec.task_context.n_channels,
            channel_names=program_spec.task_context.channel_names,
            public_task_params=program_spec.task_context.public_task_params,
            tolerance=program_spec.task_context.tolerance,
            role_binding=roles_tuple,
        )
        rebound_spec = self.instantiate(contract, rebound_ctx)
        rec = self.execute(
            rebound_spec,
            {"s_rows": diagnostic_evidence["s_rows"], "c_values": diagnostic_evidence["c_values"]},
            reference_targets=diagnostic_evidence["y_targets"],
            tolerance=rebound_ctx.tolerance,
            parameter_constraints=contract.parameter_constraints,
        )
        theory.verification_receipts.record(
            "rebind_instance_roles",
            evidence_id=f"obl:{program_spec.instance_id}",
            candidate_id=contract.theory_node_id,
            binding_version=next_bind_ver,
            rebound_passed=rec.passed,
            receipt_id=rec.receipt_id,
        )
        return {
            "action": "RebindRoles",
            "theory_mutated": False,
            "theory_version": theory.theory_version,
            "theory_node_version": contract.theory_node_version,
            "binding_version": next_bind_ver,
            "role_binding": roles_tuple,
            "program_spec": rebound_spec,
            "receipt": rec,
        }

    # ------------------------------------------------------------------
    # Method 4: `diagnose(theory, execution_receipt, program_spec, diagnostic_evidence)` (`R3-03`)
    # ------------------------------------------------------------------

    def diagnose(
        self,
        theory: GlobalTheoryState,
        execution_receipt: ProgramExecutionReceipt,
        program_spec: CompiledProgramSpec,
        diagnostic_evidence: dict[str, Any] | None = None,
        *,
        historical_evidence: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Layered counterexample attribution with strict host action-permission gating (`R3-03`)."""
        contract = self.get_active_contract(theory, domain=program_spec.domain)
        ctx = program_spec.task_context

        if diagnostic_evidence is None:
            if execution_receipt.passed:
                return {
                    "failure_class": "no_error",
                    "contradiction_mode": "none",
                    "allowed_actions": ["NoChange"],
                    "recommended_action": "NoChange",
                    "mutate_shared_theory": False,
                    "details": {"rmse": execution_receipt.rmse},
                }
            if not execution_receipt.execution_ok:
                return {
                    "failure_class": "implementation_error",
                    "contradiction_mode": "none",
                    "allowed_actions": ["RepairProgram"],
                    "recommended_action": "RepairProgram",
                    "mutate_shared_theory": False,
                    "details": {
                        "exit_code": execution_receipt.exit_code,
                        "timed_out": execution_receipt.timed_out,
                        "stderr": execution_receipt.stderr,
                    },
                }
            return {
                "failure_class": "unidentifiable",
                "contradiction_mode": "unknown",
                "allowed_actions": ["NoChange"],
                "recommended_action": "NoChange",
                "mutate_shared_theory": False,
                "details": {"rmse": execution_receipt.rmse},
            }

        # Evaluate pure independent `T0` IR semantics (`C01` + `R3-03`)
        ir_eval = evaluate_independent_ir_on_evidence(contract, diagnostic_evidence)
        ir_rmse = float(ir_eval["ir_rmse"])
        y_ir = np.asarray(ir_eval["y_ir"], dtype=float)
        y_true = np.asarray(diagnostic_evidence["y_targets"], dtype=float)
        y_prog = np.asarray(execution_receipt.task_outputs, dtype=float)
        prog_vs_ir_diff = (
            float(np.sqrt(np.mean((y_prog - y_ir) ** 2)))
            if (execution_receipt.execution_ok and y_prog.shape == y_ir.shape)
            else float("inf")
        )

        # 1. Independent `T0` IR ALREADY passes -> either `no_error` or `implementation_error`!
        if ir_eval["ir_prediction_passed"] and ir_eval["in_scope"]:
            if execution_receipt.passed and prog_vs_ir_diff <= ctx.tolerance:
                return {
                    "failure_class": "no_error",
                    "contradiction_mode": "none",
                    "allowed_actions": ["NoChange"],
                    "recommended_action": "NoChange",
                    "mutate_shared_theory": False,
                    "details": {"ir_rmse": round(ir_rmse, 6), "program_rmse": round(execution_receipt.rmse, 6)},
                }
            return {
                "failure_class": "implementation_error",
                "contradiction_mode": "none",
                "allowed_actions": ["RepairProgram"],
                "recommended_action": "RepairProgram",
                "mutate_shared_theory": False,
                "details": {
                    "ir_rmse": round(ir_rmse, 6),
                    "program_rmse": round(execution_receipt.rmse, 6) if math.isfinite(execution_receipt.rmse) else None,
                    "prog_vs_ir_discrepancy": round(prog_vs_ir_diff, 6) if math.isfinite(prog_vs_ir_diff) else None,
                },
            }

        # 1b. Independent `T0` IR passes prediction even outside nominal guard AND program crashed/diverged:
        if ir_eval["ir_prediction_passed"] and not execution_receipt.execution_ok:
            return {
                "failure_class": "implementation_error",
                "contradiction_mode": "none",
                "allowed_actions": ["RepairProgram"],
                "recommended_action": "RepairProgram",
                "mutate_shared_theory": False,
                "details": {"ir_rmse": round(ir_rmse, 6), "stderr": execution_receipt.stderr},
            }

        # 2. Check `role_binding_error`: does permuting channel roles under UNCHANGED `T0` IR satisfy `tolerance`?
        k = ctx.n_channels
        active_roles = ctx.role_binding if ctx.role_binding is not None else contract.input_roles
        if k <= 5:
            best_roles: tuple[str, ...] | None = None
            best_perm_rmse = ir_rmse
            for perm in permutations(ctx.channel_names):
                if perm == active_roles:
                    continue
                p_eval = evaluate_independent_ir_on_evidence(contract, diagnostic_evidence, role_override=perm)
                if p_eval["ir_prediction_passed"] and float(p_eval["ir_rmse"]) < best_perm_rmse:
                    best_perm_rmse = float(p_eval["ir_rmse"])
                    best_roles = perm
            if best_roles is not None and best_perm_rmse <= ctx.tolerance:
                return {
                    "failure_class": "role_binding_error",
                    "contradiction_mode": "none",
                    "allowed_actions": ["RebindRoles"],
                    "recommended_action": "RebindRoles",
                    "mutate_shared_theory": False,
                    "suggested_role_binding": best_roles,
                    "details": {"rebound_rmse": round(best_perm_rmse, 6), "unrebound_ir_rmse": round(ir_rmse, 6)},
                }

        # 3. Check localized `guard_scope_error` (outlier spike where >=65% of rows satisfy `T0`)
        row_err = np.sqrt(np.mean((y_true - y_ir) ** 2, axis=1)) if np.all(np.isfinite(y_ir)) else np.full(y_true.shape[0], np.inf)
        pass_frac = float(np.mean(row_err <= ctx.tolerance))
        tail_ratio = float(np.max(row_err) / max(float(np.median(row_err)), 1e-9)) if np.all(np.isfinite(row_err)) else 0.0
        if pass_frac >= 0.65 and tail_ratio >= 5.0:
            return {
                "failure_class": "guard_scope_error",
                "contradiction_mode": "localized_tail_exception",
                "allowed_actions": ["NoChange"],
                "recommended_action": "NoChange",
                "mutate_shared_theory": False,
                "details": {"in_scope_row_fraction": round(pass_frac, 4), "tail_spike_ratio": round(tail_ratio, 4)},
            }

        # 4. Check irreconcilable `false_commonality` against validated historical evidence (`P1, P2`)
        if historical_evidence:
            any_reconcilable = False
            for kind_try in CALIBRATION_IR_KINDS:
                cand_try = fit_single_calibration_ir_family(
                    ir_kind=kind_try,
                    batches=[*historical_evidence, diagnostic_evidence],
                    prior_ir=contract.abstract_operator_ir,
                )
                tmp_c = TheoryExecutableContract(
                    theory_node_id="probe",
                    theory_node_version=1,
                    abstract_operator_ir=cand_try,
                    input_roles=contract.input_roles,
                    output_contract=contract.output_contract,
                    applicability_guard=[],
                    invariants=[],
                    parameter_constraints=contract.parameter_constraints,
                )
                c_ok = evaluate_independent_ir_on_evidence(tmp_c, diagnostic_evidence)["ir_prediction_passed"]
                h_ok = all(
                    evaluate_independent_ir_on_evidence(tmp_c, h_ev)["ir_prediction_passed"]
                    for h_ev in historical_evidence
                )
                if c_ok and h_ok:
                    any_reconcilable = True
                    break
            if not any_reconcilable:
                return {
                    "failure_class": "false_commonality",
                    "contradiction_mode": "irreconcilable_with_validated_history",
                    "allowed_actions": ["NoChange"],
                    "recommended_action": "NoChange",
                    "mutate_shared_theory": False,
                    "details": {"active_ir_rmse": round(ir_rmse, 6)},
                }

        # 5. Check `parameter_calibration_error`: does diagonal refit `(D', b')` alone explain this batch?
        diag_refit_ir = fit_single_calibration_ir_family(
            ir_kind="diagonal_calibration",
            batches=[diagnostic_evidence],
            prior_ir=None,
        )
        diag_tmp = TheoryExecutableContract(
            theory_node_id="diag_probe",
            theory_node_version=1,
            abstract_operator_ir=diag_refit_ir,
            input_roles=contract.input_roles,
            output_contract=contract.output_contract,
            applicability_guard=[],
            invariants=[],
            parameter_constraints=contract.parameter_constraints,
        )
        diag_eval = evaluate_independent_ir_on_evidence(diag_tmp, diagnostic_evidence)
        diag_refit_rmse = float(diag_eval["ir_rmse"])
        if diag_eval["feasible"] and diag_refit_rmse <= ctx.tolerance * 1.05:
            return {
                "failure_class": "parameter_calibration_error",
                "contradiction_mode": "in_scope_refutation" if ir_eval["in_scope"] else "scope_extension",
                "allowed_actions": ["ReviseSharedTheory", "NoChange"],
                "recommended_action": "ReviseSharedTheory",
                "mutate_shared_theory": True,
                "details": {"diagonal_refit_rmse": round(diag_refit_rmse, 6)},
            }

        # 6. Genuine shared calibration premise failure (`scope_extension` vs `in_scope_refutation`!)
        c_arr = np.asarray(diagnostic_evidence["c_values"], dtype=float)
        contradiction_mode = "in_scope_refutation" if ir_eval["in_scope"] else "scope_extension"
        allowed = (
            ["ReviseSharedTheory"]
            if contradiction_mode == "in_scope_refutation"
            else ["ExtendScope", "ReviseSharedTheory"]
        )
        rec_action = "ReviseSharedTheory" if contradiction_mode == "in_scope_refutation" else "ExtendScope"
        return {
            "failure_class": "shared_premise_failure",
            "contradiction_mode": contradiction_mode,
            "allowed_actions": allowed,
            "recommended_action": rec_action,
            "mutate_shared_theory": True,
            "details": {
                "active_ir_rmse": round(ir_rmse, 6),
                "in_t0_scope": bool(ir_eval["in_scope"]),
                "best_diagonal_refit_rmse": round(diag_refit_rmse, 6),
                "mean_abs_c": round(float(np.mean(np.abs(c_arr))), 4),
            },
        }

    # ------------------------------------------------------------------
    # Method 5: `revise(theory, counterexample_receipt, evidence_ledger)` (`R3-03`)
    # ------------------------------------------------------------------

    def _fit_candidate_irs(
        self,
        prior_ir: CalibrationTheoryIR,
        historical_evidence: list[dict[str, Any]],
        counterexample_ev: dict[str, Any],
        *,
        allowed_ir_kinds: tuple[str, ...] = CALIBRATION_IR_KINDS,
    ) -> list[CalibrationTheoryIR]:
        """Generate & fit competing IR candidates strictly on `historical + counterexample` (`C05`, `R3-06`)."""
        batches = [*historical_evidence, counterexample_ev]
        candidates: list[CalibrationTheoryIR] = []
        for ir_kind in allowed_ir_kinds:
            if ir_kind in CALIBRATION_IR_KINDS:
                candidates.append(
                    fit_single_calibration_ir_family(
                        ir_kind=ir_kind,
                        batches=batches,
                        prior_ir=prior_ir if ir_kind != "diagonal_calibration" else None,
                    )
                )
        return candidates

    def revise(
        self,
        theory: GlobalTheoryState,
        counterexample_receipt: ProgramExecutionReceipt,
        evidence_ledger: dict[str, Any],
        *,
        domain: str = "calibration_shared",
        allowed_ir_kinds: tuple[str, ...] | list[str] | None = None,
    ) -> dict[str, Any]:
        """Host-gated shared theory revision (`R3-03` / `P0-03` & `C1` / `P0-A` Closure).

        Enforces:
          1. Independent `T0` IR failure check (`L_IR(T0; counter_ev) > tol`) — blocks `implementation_error`
             and `no_error` from EVER mutating `theory_version` or issuing a certificate!
          2. Role-binding permutation check — blocks `role_binding_error` from mutating shared IR!
          3. `Delta_theory = L_IR(T0; D) - L_IR(T1; D) > 0` computed strictly from independent IR!
          4. Host-derived mandatory retention set `R(a)` over ALL affected `ever_validated=True` obligations
             in `theory.obligations` (never trusting caller `evidence_ledger['historical']` as exhaustive):
             reconciles caller batches against immutable `h_D`, reconstructs any omitted `ever_validated`
             obligations from persisted full-vector payloads, rejects fail-closed on conflicting or legacy
             incomplete obligations, and requires 100% retention + certificate rebinding before commit!
        """
        prior_contract = self.get_active_contract(theory, domain=domain)
        prior_node = theory.nodes[prior_contract.theory_node_id]
        caller_hist_evs: list[dict[str, Any]] = list(evidence_ledger.get("historical") or [])
        counter_ev: dict[str, Any] = evidence_ledger["counterexample"]
        counter_ctx: TaskContextSpec = counter_ev["task_context"]
        counter_obl_id = str(counter_ev.get("_explicit_observation_id") or f"obl:{counter_ctx.instance_id}")

        # 0a. Reconcile caller evidence & derive mandatory `ever_validated` retention set `R(a)` (`C1` / `P0-A`!):
        affected_node_ids = {prior_node.node_id, *prior_node.child_node_ids, *prior_node.parent_node_ids}
        mandatory_obligations: list[ExplanationObligation] = [
            obl
            for obl in theory.obligations.values()
            if obl.ever_validated
            and (obl.domain == domain or bool(set(obl.explanation_path) & affected_node_ids))
        ]

        # Check `counter_ev` against existing immutable obligation if already registered:
        existing_counter_obl = theory.obligations.get(counter_obl_id)
        if existing_counter_obl is not None:
            ex_c_info = inspect_obligation_vector_evidence(existing_counter_obl)
            if not ex_c_info["full_vector_payload_available"]:
                theory.verification_receipts.record(
                    "rejected_candidate_work",
                    evidence_id=counter_obl_id,
                    candidate_id=prior_contract.theory_node_id,
                    stage="counterexample_evidence_reconciliation",
                    reason="incomplete_legacy_vector_evidence",
                )
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"incomplete_vector_evidence_for_obligation:{counter_obl_id}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                    "candidate_audit": [],
                }
            c_obs_ctx = (
                deepcopy(counter_ev["observation_context"])
                if isinstance(counter_ev.get("observation_context"), dict)
                else deepcopy(ex_c_info["payload"].get("observation_context") or {})
            )
            try:
                _, c_h_d, _ = build_immutable_vector_evidence_payload(
                    counter_ev,
                    observation_id=counter_obl_id,
                    observation_context=c_obs_ctx,
                )
            except Exception as exc:
                theory.verification_receipts.record(
                    "rejected_candidate_work",
                    evidence_id=counter_obl_id,
                    candidate_id=prior_contract.theory_node_id,
                    stage="counterexample_evidence_reconciliation",
                    reason=str(exc),
                )
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"invalid_counterexample_evidence:{counter_obl_id}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                    "candidate_audit": [],
                }
            if c_h_d != ex_c_info["evidence_digest_h_D"]:
                theory.verification_receipts.record(
                    "rejected_candidate_work",
                    evidence_id=counter_obl_id,
                    candidate_id=prior_contract.theory_node_id,
                    stage="counterexample_evidence_reconciliation",
                    reason="conflicting_evidence_payload",
                )
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"conflicting_evidence_payload_for_obligation:{counter_obl_id}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                    "candidate_audit": [],
                }

        effective_hist_evs: list[dict[str, Any]] = []
        seen_hist_obl_ids: set[str] = set()
        seen_hist_instance_ids: set[str] = set()

        for h_ev in caller_hist_evs:
            h_ctx: TaskContextSpec = h_ev["task_context"]
            h_obl_id = str(h_ev.get("_explicit_observation_id") or f"obl:{h_ctx.instance_id}")
            ex_h_obl = theory.obligations.get(h_obl_id)
            if ex_h_obl is not None:
                ex_h_info = inspect_obligation_vector_evidence(ex_h_obl)
                if not ex_h_info["full_vector_payload_available"]:
                    theory.verification_receipts.record(
                        "rejected_candidate_work",
                        evidence_id=h_obl_id,
                        candidate_id=prior_contract.theory_node_id,
                        stage="historical_evidence_reconciliation",
                        reason="incomplete_legacy_vector_evidence",
                    )
                    return {
                        "revised": False,
                        "approved": False,
                        "reason": f"incomplete_vector_evidence_for_validated_obligation:{h_obl_id}",
                        "active_theory_node_id": prior_contract.theory_node_id,
                        "candidate_audit": [],
                    }
                h_obs_ctx = (
                    deepcopy(h_ev["observation_context"])
                    if isinstance(h_ev.get("observation_context"), dict)
                    else deepcopy(ex_h_info["payload"].get("observation_context") or {})
                )
                try:
                    _, caller_h_d, _ = build_immutable_vector_evidence_payload(
                        h_ev,
                        observation_id=h_obl_id,
                        observation_context=h_obs_ctx,
                    )
                except Exception as exc:
                    theory.verification_receipts.record(
                        "rejected_candidate_work",
                        evidence_id=h_obl_id,
                        candidate_id=prior_contract.theory_node_id,
                        stage="historical_evidence_reconciliation",
                        reason=str(exc),
                    )
                    return {
                        "revised": False,
                        "approved": False,
                        "reason": f"invalid_historical_evidence:{h_obl_id}",
                        "active_theory_node_id": prior_contract.theory_node_id,
                        "candidate_audit": [],
                    }
                if caller_h_d != ex_h_info["evidence_digest_h_D"]:
                    theory.verification_receipts.record(
                        "rejected_candidate_work",
                        evidence_id=h_obl_id,
                        candidate_id=prior_contract.theory_node_id,
                        stage="historical_evidence_reconciliation",
                        reason="conflicting_historical_evidence_payload",
                    )
                    return {
                        "revised": False,
                        "approved": False,
                        "reason": f"conflicting_historical_evidence_for_obligation:{h_obl_id}",
                        "active_theory_node_id": prior_contract.theory_node_id,
                        "candidate_audit": [],
                    }
            if h_obl_id not in seen_hist_obl_ids:
                seen_hist_obl_ids.add(h_obl_id)
                seen_hist_instance_ids.add(str(h_ctx.instance_id))
                effective_hist_evs.append({**h_ev, "_explicit_observation_id": h_obl_id})

        recovered_omitted_ids: list[str] = []
        for req_obl in mandatory_obligations:
            if req_obl.evidence_id in seen_hist_obl_ids:
                continue
            try:
                req_info = inspect_obligation_vector_evidence(req_obl)
            except EvidenceImmutabilityError as exc:
                theory.verification_receipts.record(
                    "rejected_candidate_work",
                    evidence_id=req_obl.evidence_id,
                    candidate_id=prior_contract.theory_node_id,
                    stage="historical_evidence_reconciliation",
                    reason=str(exc),
                )
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"tampered_validated_obligation_payload:{req_obl.evidence_id}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                    "candidate_audit": [],
                }
            if not req_info["full_vector_payload_available"] or req_info["evidence_batch"] is None:
                theory.verification_receipts.record(
                    "rejected_candidate_work",
                    evidence_id=req_obl.evidence_id,
                    candidate_id=prior_contract.theory_node_id,
                    stage="historical_evidence_reconciliation",
                    reason="incomplete_legacy_vector_evidence",
                )
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"incomplete_vector_evidence_for_validated_obligation:{req_obl.evidence_id}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                    "candidate_audit": [],
                }
            rec_batch = {
                **req_info["evidence_batch"],
                "_explicit_observation_id": req_obl.evidence_id,
                "observation_context": deepcopy(req_info["payload"].get("observation_context") or {}),
            }
            seen_hist_obl_ids.add(req_obl.evidence_id)
            seen_hist_instance_ids.add(str(rec_batch["task_context"].instance_id))
            effective_hist_evs.append(rec_batch)
            recovered_omitted_ids.append(req_obl.evidence_id)

        hist_evs = effective_hist_evs

        # 0b. HARD HOST AUTHORITY GATE (`R3-03` / `P0-03` Closure):
        host_diag = self.diagnose(
            theory,
            counterexample_receipt,
            CompiledProgramSpec(
                instance_id=counter_ctx.instance_id,
                domain=counter_ctx.domain,
                task_kind=counter_ctx.task_kind,
                theory_node_id=prior_contract.theory_node_id,
                theory_node_version=prior_contract.theory_node_version,
                theory_contract_digest=prior_contract.contract_digest(),
                executable_code="",
                executable_code_sha256=counterexample_receipt.executable_code_sha256,
                task_context=counter_ctx,
            ),
            diagnostic_evidence=counter_ev,
            historical_evidence=caller_hist_evs if recovered_omitted_ids else hist_evs,
        )
        if not host_diag["mutate_shared_theory"]:
            theory.verification_receipts.record(
                "rejected_candidate_work",
                evidence_id=counter_obl_id,
                candidate_id=prior_contract.theory_node_id,
                stage="host_revision_authority_gate",
                failure_class=host_diag["failure_class"],
                enforced_action=host_diag["recommended_action"],
            )
            return {
                "revised": False,
                "approved": False,
                "reason": f"host_authority_blocked_shared_revision:{host_diag['failure_class']}",
                "enforced_action": host_diag["recommended_action"],
                "host_diagnosis": host_diag,
                "active_theory_node_id": prior_contract.theory_node_id,
                "candidate_audit": [],
            }

        t0_indep = evaluate_independent_ir_on_evidence(prior_contract, counter_ev)
        l_ir_t0 = float(t0_indep["ir_rmse"])
        contradiction_mode = str(host_diag.get("contradiction_mode", "scope_extension"))

        kinds_tuple = (
            tuple(k for k in allowed_ir_kinds if k in CALIBRATION_IR_KINDS)
            if allowed_ir_kinds is not None
            else CALIBRATION_IR_KINDS
        )
        if not kinds_tuple:
            return {
                "revised": False,
                "approved": False,
                "reason": "no_valid_candidate_ir_kinds",
                "active_theory_node_id": prior_contract.theory_node_id,
                "candidate_audit": [],
            }

        candidate_irs = self._fit_candidate_irs(
            prior_ir=prior_contract.abstract_operator_ir,
            historical_evidence=hist_evs,
            counterexample_ev=counter_ev,
            allowed_ir_kinds=kinds_tuple,
        )
        if recovered_omitted_ids and caller_hist_evs:
            seen_cand_dicts = {canonical_json_hash(c.to_dict(), length=64) for c in candidate_irs}
            for extra_cand in self._fit_candidate_irs(
                prior_ir=prior_contract.abstract_operator_ir,
                historical_evidence=caller_hist_evs,
                counterexample_ev=counter_ev,
                allowed_ir_kinds=kinds_tuple,
            ):
                cd_hash = canonical_json_hash(extra_cand.to_dict(), length=64)
                if cd_hash not in seen_cand_dicts:
                    seen_cand_dicts.add(cd_hash)
                    candidate_irs.append(extra_cand)

        max_abs_c = max(
            1.0,
            float(np.max(np.abs(np.asarray(counter_ev["c_values"], dtype=float)))) * 2.5,
            *(
                [float(np.max(np.abs(np.asarray(h["c_values"], dtype=float)))) * 1.2 for h in hist_evs]
                if hist_evs
                else [1.0]
            ),
        )
        cand_guard = [{"field": "abs_c", "op": "<=", "value": round(max_abs_c, 4)}]

        scored_candidates: list[dict[str, Any]] = []
        for cand_ir in candidate_irs:
            probe_contract = TheoryExecutableContract(
                theory_node_id="cand_probe",
                theory_node_version=1,
                abstract_operator_ir=cand_ir,
                input_roles=prior_contract.input_roles,
                output_contract=deepcopy(prior_contract.output_contract),
                applicability_guard=cand_guard,
                invariants=[],
                parameter_constraints=deepcopy(prior_contract.parameter_constraints),
            )

            hist_rmses: list[float] = []
            hist_witnesses: dict[str, dict[str, Any]] = {}
            hist_passed = True
            for h_ev in hist_evs:
                h_ctx: TaskContextSpec = h_ev["task_context"]
                h_obl_key = str(h_ev.get("_explicit_observation_id") or f"obl:{h_ctx.instance_id}")
                h_eval = evaluate_independent_ir_on_evidence(probe_contract, h_ev)
                rmse_h = float(h_eval["ir_rmse"])
                hist_rmses.append(rmse_h / max(h_ctx.tolerance, 1e-6))
                _, h_ev_hd, h_ref_dig = build_immutable_vector_evidence_payload(
                    h_ev,
                    observation_id=h_obl_key,
                    observation_context=(
                        h_ev["observation_context"] if isinstance(h_ev.get("observation_context"), dict) else None
                    ),
                )
                hist_witnesses[h_obl_key] = {
                    "rmse": round(rmse_h, 8) if math.isfinite(rmse_h) else None,
                    "tolerance": float(h_ctx.tolerance),
                    "in_scope": bool(h_eval["in_scope"]),
                    "numerical_constraints_ok": bool(h_eval["numerical_constraints_ok"]),
                    "evidence_digest_h_D": h_ev_hd,
                    "reference_targets_digest": h_ref_dig,
                }
                if not h_eval["ir_prediction_passed"] or not h_eval["in_scope"]:
                    hist_passed = False

            c_eval = evaluate_independent_ir_on_evidence(probe_contract, counter_ev)
            l_ir_t1 = float(c_eval["ir_rmse"])
            delta_theory = float(l_ir_t0 - l_ir_t1)
            counter_passed = bool(
                c_eval["ir_prediction_passed"]
                and c_eval["in_scope"]
                and delta_theory > 1e-6
            )

            # Limiting-case / historical-subspace reduction witness on all validated historical sensor inputs!
            if hist_evs:
                s_hist_all = np.vstack([np.asarray(h_ev["s_rows"], dtype=float) for h_ev in hist_evs])
                c_hist_all = np.concatenate([np.asarray(h_ev["c_values"], dtype=float).reshape(-1) for h_ev in hist_evs])
            else:
                s_hist_all = np.asarray(counter_ev["s_rows"], dtype=float)
                c_hist_all = np.zeros(s_hist_all.shape[0], dtype=float)
            z_t0_hist = prior_contract.abstract_operator_ir.evaluate_calibration(s_hist_all, c_hist_all)
            z_t1_hist = cand_ir.evaluate_calibration(s_hist_all, c_hist_all)
            limiting_defect = float(np.sqrt(np.mean((z_t1_hist - z_t0_hist) ** 2)))
            reduces_to_t0 = limiting_defect <= 0.05

            comp_surr = cand_ir.complexity_surrogate()
            obj_score = (
                (float(np.mean(hist_rmses)) if hist_rmses else 0.0)
                + (l_ir_t1 / max(counter_ctx.tolerance, 1e-6))
                + self.lambda_ir_mdl * comp_surr
            )
            vr_cand = theory.verification_receipts.record(
                "candidate_eval",
                evidence_id=counter_obl_id,
                candidate_id=cand_ir.ir_kind,
                l_ir_t0=round(l_ir_t0, 6),
                l_ir_t1=round(l_ir_t1, 6) if math.isfinite(l_ir_t1) else None,
                delta_theory=round(delta_theory, 6) if math.isfinite(delta_theory) else None,
                hist_obligation_count=len(hist_evs),
                recovered_omitted_obligations=list(recovered_omitted_ids),
                approved=bool(hist_passed and counter_passed and reduces_to_t0),
            )
            if not (hist_passed and counter_passed and reduces_to_t0):
                theory.verification_receipts.record(
                    "rejected_candidate_work",
                    evidence_id=counter_obl_id,
                    candidate_id=cand_ir.ir_kind,
                    hist_passed=hist_passed,
                    counter_passed=counter_passed,
                    reduces_to_t0=reduces_to_t0,
                    recovered_omitted_obligations=list(recovered_omitted_ids),
                )
            scored_candidates.append(
                {
                    "ir": cand_ir,
                    "ir_kind": cand_ir.ir_kind,
                    "hist_passed": hist_passed,
                    "hist_witnesses": hist_witnesses,
                    "counter_passed": counter_passed,
                    "reduces_to_t0": reduces_to_t0,
                    "limiting_defect_on_historical_scope": round(limiting_defect, 8),
                    "l_ir_t0": round(l_ir_t0, 6),
                    "counterexample_rmse": round(l_ir_t1, 6) if math.isfinite(l_ir_t1) else None,
                    "delta_theory": round(delta_theory, 6) if math.isfinite(delta_theory) else None,
                    "max_cond_number": round(float(c_eval["max_cond_number"]), 6),
                    "ir_complexity_surrogate": round(comp_surr, 4),
                    "ir_description_bits": round(comp_surr, 4),
                    "objective_score": round(obj_score, 6) if math.isfinite(obj_score) else None,
                    "candidate_receipt_id": vr_cand,
                    "approved": bool(hist_passed and counter_passed and reduces_to_t0),
                }
            )

        approved = [c for c in scored_candidates if c["approved"]]
        if not approved:
            return {
                "revised": False,
                "approved": False,
                "reason": "no_candidate_passed_conservative_extension_gate",
                "contradiction_mode": contradiction_mode,
                "recovered_omitted_obligations": recovered_omitted_ids,
                "active_theory_node_id": prior_contract.theory_node_id,
                "candidate_audit": [
                    {k: v for k, v in item.items() if k not in {"ir", "hist_witnesses"}}
                    for item in scored_candidates
                ],
            }

        winner = min(
            approved,
            key=lambda item: (float(item["objective_score"]), float(item["ir_complexity_surrogate"])),
        )
        win_ir: CalibrationTheoryIR = winner["ir"]

        with RevisionTransaction(theory) as tx:
            new_node_id = f"theory_cal_T{theory.theory_version}"
            while new_node_id in theory.nodes:
                new_node_id = f"{new_node_id}_v{theory.theory_version + 1}"

            old_live = theory.nodes[prior_node.node_id]
            old_live.epistemic_status = (
                "limiting_case" if contradiction_mode == "scope_extension" else "regrounded"
            )
            old_live.limiting_case_of = new_node_id
            old_live.version += 1
            theory.upsert_node(old_live)

            t1_contract = TheoryExecutableContract(
                theory_node_id=new_node_id,
                theory_node_version=1,
                abstract_operator_ir=win_ir,
                input_roles=prior_contract.input_roles,
                output_contract=deepcopy(prior_contract.output_contract),
                applicability_guard=cand_guard,
                invariants=[
                    "invertible_coupled_jacobian_kappa2_bounded",
                    "reduces_to_T0_on_historical_subspace",
                ],
                parameter_constraints=deepcopy(prior_contract.parameter_constraints),
                instance_binding=deepcopy(prior_contract.instance_binding),
            )

            p3_recompiled = self.instantiate(t1_contract, counter_ctx)
            p3_rec = self.execute(
                p3_recompiled,
                {"s_rows": counter_ev["s_rows"], "c_values": counter_ev["c_values"]},
                reference_targets=counter_ev["y_targets"],
                tolerance=counter_ctx.tolerance,
                parameter_constraints=t1_contract.parameter_constraints,
            )
            if not p3_rec.passed:
                tx.rollback()
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"compiled_subprocess_verification_failed:{p3_rec.rmse:.6f}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                }

            t1_contract.executable_code_sha256 = p3_recompiled.executable_code_sha256
            t1_contract.verification_receipt_ids = [p3_rec.receipt_id]

            t1_node = self._register_contract_in_theory(
                theory,
                t1_contract,
                domain=domain,
                child_node_ids=[prior_node.node_id],
                claim=f"Revised calibration theory {win_ir.ir_kind} ({contradiction_mode}) over {prior_node.node_id}",
            )
            theory.theory_version += 1

            # Re-bind ALL historical obligations (including any recovered `ever_validated` obligations!) + counterexample!
            bound_ev_digests: dict[str, str] = {}
            rebound_hist_witnesses = deepcopy(winner["hist_witnesses"])
            for step_i, h_ev in enumerate(hist_evs):
                h_obl_key = str(h_ev.get("_explicit_observation_id") or f"obl:{h_ev['task_context'].instance_id}")
                obl_h, ir_h_meta = self._bind_evidence_via_adapter(
                    theory=theory,
                    contract=t1_contract,
                    evidence_batch=h_ev,
                    step_index=step_i,
                    execution_receipt_ids=[],
                    observation_id=h_obl_key,
                )
                if obl_h.ever_validated and not obl_h.is_currently_validated:
                    tx.rollback()
                    return {
                        "revised": False,
                        "approved": False,
                        "reason": f"historical_obligation_retention_violated:{obl_h.evidence_id}",
                        "active_theory_node_id": prior_contract.theory_node_id,
                    }
                bound_ev_digests[obl_h.evidence_id] = obl_h.observation_digest
                if obl_h.evidence_id in rebound_hist_witnesses:
                    rebound_hist_witnesses[obl_h.evidence_id]["verification_binding_h_V"] = obl_h.certificate_hash
                    rebound_hist_witnesses[obl_h.evidence_id]["verification_receipt_id"] = str(
                        ir_h_meta["verification_receipt_id"]
                    )

            obl_c, ir_c_meta = self._bind_evidence_via_adapter(
                theory=theory,
                contract=t1_contract,
                evidence_batch=counter_ev,
                step_index=len(hist_evs),
                execution_receipt_ids=[p3_rec.receipt_id],
                observation_id=counter_obl_id,
            )
            if not obl_c.is_currently_validated:
                tx.rollback()
                return {
                    "revised": False,
                    "approved": False,
                    "reason": f"counterexample_obligation_validation_failed:{obl_c.evidence_id}",
                    "active_theory_node_id": prior_contract.theory_node_id,
                }
            bound_ev_digests[obl_c.evidence_id] = obl_c.observation_digest

            # Final hard check: EVERY `ever_validated` obligation in `R(a)` MUST be currently validated & in `bound_ev_digests`!
            for req_obl in mandatory_obligations:
                live_req = theory.obligations.get(req_obl.evidence_id)
                if live_req is None or not live_req.is_currently_validated or req_obl.evidence_id not in bound_ev_digests:
                    tx.rollback()
                    return {
                        "revised": False,
                        "approved": False,
                        "reason": f"mandatory_validated_obligation_uncovered:{req_obl.evidence_id}",
                        "active_theory_node_id": prior_contract.theory_node_id,
                    }

            # Compute `EXPLAINS_RESIDUAL` strictly from independent IR (`Delta_theory / L_IR(T0)`)!
            delta_theory_val = float(winner["delta_theory"])
            res_gain = max(0.0, min(1.0, delta_theory_val / max(l_ir_t0, counter_ctx.tolerance, 1e-6)))
            comp_delta = t1_contract.ir_complexity_surrogate - prior_contract.ir_complexity_surrogate

            relation_witnesses: dict[str, dict[str, Any]] = {
                prior_node.node_id: {
                    "relation": "REDUCES_TO_UNDER_SCOPE",
                    "historical_scope_guard": prior_contract.applicability_guard,
                    "limiting_defect_rmse": float(winner["limiting_defect_on_historical_scope"]),
                },
                "EXPLAINS_RESIDUAL": {
                    "counterexample_obligation_id": obl_c.evidence_id,
                    "evidence_digest_h_D": str(ir_c_meta["evidence_digest_h_D"]),
                    "reference_targets_digest": str(ir_c_meta["reference_targets_digest"]),
                    "verification_binding_h_V": obl_c.certificate_hash,
                    "L_IR_T0": round(l_ir_t0, 8),
                    "L_IR_T1": round(float(winner["counterexample_rmse"]), 8),
                    "delta_theory": round(delta_theory_val, 8),
                    "verification_receipt_id": str(ir_c_meta["verification_receipt_id"]),
                },
                "PRESERVES_SUCCESS_CASES": rebound_hist_witnesses,
                "MODIFIES_BOUNDARY_OF": {
                    "contradiction_mode": contradiction_mode,
                    "old_guard": deepcopy(prior_contract.applicability_guard),
                    "new_guard": deepcopy(t1_contract.applicability_guard),
                },
                "PREDICTION_READY": {
                    "compiled_code_sha256": p3_recompiled.executable_code_sha256,
                    "subprocess_receipt_id": p3_rec.receipt_id,
                    "reference_targets_digest": p3_rec.reference_targets_digest,
                    "max_cond_number_2": round(float(p3_rec.max_cond_number), 6),
                },
            }

            cert_action = "ExtendScope" if contradiction_mode == "scope_extension" else "Generalize"
            cert = ConservativeExtensionCert(
                certificate_id=f"cert:M11_4:{new_node_id}",
                action=cert_action,
                candidate_node_id=new_node_id,
                parent_node_ids=[prior_node.node_id],
                old_success_preservation=1.0,
                residual_explanation_gain=round(res_gain, 6),
                limiting_case_reduction_fidelity=round(
                    max(0.0, 1.0 - float(winner["limiting_defect_on_historical_scope"])), 6
                ),
                mdl_compression_delta=round(comp_delta, 6),
                novel_prediction_readiness=1.0,
                max_historical_regression=0.0,
                relation_types=list(M11_REQUIRED_PROMOTION_RELATIONS),
                approved=True,
                reason=f"approved_theory_program_{contradiction_mode}",
                bound_node_digests={prior_node.node_id: theory.node_semantic_digest(prior_node.node_id)},
                bound_evidence_digests=bound_ev_digests,
                parent_reduction_witnesses=relation_witnesses,
                candidate_node_version=t1_node.version,
                candidate_semantic_digest=theory.node_semantic_digest(new_node_id),
                candidate_guard_digest=t1_node.guard_digest(),
                verifier_version="m11_v2",
            )
            assert is_certificate_currently_valid(theory, cert)
            theory.certificates.append(cert)
            theory.verification_receipts.record(
                "certificate_issued",
                evidence_id=obl_c.evidence_id,
                candidate_id=new_node_id,
                certificate_hash=cert.certificate_hash,
                delta_theory=round(delta_theory_val, 6),
            )
            theory.revision_history.append(
                {
                    "theory_version": theory.theory_version,
                    "action": (
                        "ExtendScopeSharedCalibrationTheory"
                        if contradiction_mode == "scope_extension"
                        else "ReviseSharedCalibrationTheory"
                    ),
                    "contradiction_mode": contradiction_mode,
                    "old_node_id": prior_node.node_id,
                    "new_node_id": new_node_id,
                    "chosen_ir_kind": win_ir.ir_kind,
                    "delta_theory": round(delta_theory_val, 6),
                    "counterexample_instance_id": counter_ctx.instance_id,
                    "recovered_omitted_obligations": recovered_omitted_ids,
                    "certificate_hash": cert.certificate_hash,
                }
            )
            tx.commit()

        return {
            "revised": True,
            "approved": True,
            "enforced_action": "ExtendScope" if contradiction_mode == "scope_extension" else "ReviseSharedTheory",
            "contradiction_mode": contradiction_mode,
            "chosen_ir_kind": win_ir.ir_kind,
            "delta_theory": round(delta_theory_val, 6),
            "old_theory_node_id": prior_node.node_id,
            "new_theory_node_id": new_node_id,
            "new_contract": t1_contract,
            "recovered_omitted_obligations": recovered_omitted_ids,
            "certificate_hash": cert.certificate_hash,
            "candidate_audit": [
                {k: v for k, v in item.items() if k not in {"ir", "hist_witnesses"}}
                for item in scored_candidates
            ],
        }

    # ------------------------------------------------------------------
    # Method 6: `rebind(revised_theory, dependent_instances)`
    # ------------------------------------------------------------------

    def rebind(
        self,
        revised_theory: GlobalTheoryState,
        dependent_instances: list[dict[str, Any]],
        *,
        target_domain: str = "calibration_shared",
    ) -> dict[str, dict[str, Any]]:
        """Re-instantiate & re-verify all dependent programs in `target_domain` using the frozen instantiator."""
        contract = self.get_active_contract(revised_theory, domain=target_domain)
        results: dict[str, dict[str, Any]] = {}

        for item in dependent_instances:
            ctx: TaskContextSpec = item["task_context"]
            if ctx.domain != target_domain:
                existing_prog: CompiledProgramSpec = item["program_spec"]
                rec = self.execute(
                    existing_prog,
                    {"s_rows": item["s_rows"], "c_values": item["c_values"]},
                    reference_targets=item.get("y_targets"),
                    tolerance=ctx.tolerance,
                )
                results[ctx.instance_id] = {
                    "rebound": False,
                    "program_spec": existing_prog,
                    "receipt": rec,
                }
                continue

            recompiled = self.instantiate(contract, ctx)
            rec = self.execute(
                recompiled,
                {"s_rows": item["s_rows"], "c_values": item["c_values"]},
                reference_targets=item.get("y_targets"),
                tolerance=ctx.tolerance,
                parameter_constraints=contract.parameter_constraints,
            )
            if rec.receipt_id not in contract.verification_receipt_ids:
                contract.verification_receipt_ids.append(rec.receipt_id)
            results[ctx.instance_id] = {
                "rebound": True,
                "program_spec": recompiled,
                "receipt": rec,
            }

        return results


# ============================================================================
# 6. Self-Consistent World Generators (`M11.4A` Dev & `M11.4B N=32` Frozen Suite)
# ============================================================================


@dataclass
class CalibrationWorldBundle:
    """Zero-leakage M11.4 calibration world + diagnostic cases & negative/bug controls."""

    world_id: str
    seed: int
    n_channels: int
    p1_source_program: dict[str, Any]
    p2_source_program: dict[str, Any]
    p1_evidence: dict[str, Any]
    p2_evidence: dict[str, Any]
    p3_counterexample: dict[str, Any]
    p4_unseen_instance: dict[str, Any]
    p_unrelated_instance: dict[str, Any]
    p_false_commonality: dict[str, Any]
    p_buggy_wrapper_code: str
    oracle_audit_only: dict[str, Any]
    diagnostic_cases: list[dict[str, Any]] = field(default_factory=list)


def _make_verified_source_program_for_world(
    diag_d: np.ndarray,
    bias_b: np.ndarray,
    ctx: TaskContextSpec,
) -> str:
    """Create initial legacy standalone program (`P1` or `P2`) before `lift()`."""
    ir0 = CalibrationTheoryIR(
        ir_kind="diagonal_calibration",
        n_channels=ctx.n_channels,
        diag_d=tuple(float(v) for v in diag_d),
        bias_b=tuple(float(v) for v in bias_b),
    )
    return _compile_standalone_calibration_program(ir0, ctx.channel_names, ctx)


def _generate_task_spec(
    rng: np.random.Generator,
    instance_id: str,
    domain: str,
    task_kind: str,
    k: int,
    channel_names: tuple[str, ...],
    tolerance: float = 0.08,
) -> TaskContextSpec:
    base_ortho, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, k)))
    scales = rng.uniform(0.9, 1.6, size=k)
    op_mat = (base_ortho * scales[None, :]).tolist()

    if task_kind == "estimator":
        params: dict[str, Any] = {"h_matrix": op_mat}
    elif task_kind == "optimizer":
        q_diag = rng.uniform(0.68, 1.05, size=k).tolist()
        r_shift = rng.uniform(-0.25, 0.25, size=k).tolist()
        g_vec = rng.uniform(0.35, 0.85, size=k).tolist()
        # Keep safety_cap generous on default calibration worlds so interior KKT holds cleanly
        params = {"q_diag": q_diag, "r_shift": r_shift, "g_vec": g_vec, "safety_cap": float(4.8 * k)}
    elif task_kind == "controller":
        z_ref = rng.uniform(-0.5, 0.5, size=k).tolist()
        params = {"k_gain": op_mat, "z_ref": z_ref, "u_max": 30.0}
    else:
        params = {"w_matrix": op_mat, "alarm_threshold": 6.0}

    return TaskContextSpec(
        instance_id=instance_id,
        domain=domain,
        task_kind=task_kind,
        n_channels=k,
        channel_names=channel_names,
        public_task_params=params,
        tolerance=tolerance,
    )


def _simulate_calibration_batch(
    rng: np.random.Generator,
    true_ir: CalibrationTheoryIR,
    ctx: TaskContextSpec,
    n_samples: int,
    c_range: tuple[float, float],
    noise_std: float = 0.005,
    *,
    nullspace_basis_perp: np.ndarray | None = None,
    sensor_amp_scale: float = 1.0,
) -> dict[str, Any]:
    """Forward-oracle self-consistent batch generator (`R3-06` / `P1-03a`).

    Generates `(s_rows, c_values)` cleanly, evaluates `z_true = independent_calibration_oracle(true_ir, s_clean, c)`,
    and computes `y_targets = task(z_true)` so at `noise_std == 0.0`, `oracle == true_ir == compiled_program`
    to machine precision (`RMSE < 1e-12`) across ALL 4 IR families (including `nonlinear_warp_calibration`)!
    """
    k = ctx.n_channels
    if abs(c_range[0]) < 1e-12 and abs(c_range[1]) < 1e-12:
        c_vals = np.zeros(n_samples, dtype=float)
    else:
        c_vals = rng.uniform(c_range[0], c_range[1], size=n_samples)

    z_seed = rng.uniform(-1.35 * sensor_amp_scale, 1.35 * sensor_amp_scale, size=(n_samples, k))
    if nullspace_basis_perp is not None and nullspace_basis_perp.size > 0:
        # Project `z_seed` orthogonal to `nullspace_basis_perp` rows (`V @ z_seed == 0`) for in-scope refutation setups!
        v_rows = np.asarray(nullspace_basis_perp, dtype=float)
        if v_rows.ndim == 1:
            v_rows = v_rows.reshape(1, -1)
        q_orth, _ = np.linalg.qr(v_rows.T, mode="reduced")
        z_seed = z_seed - (z_seed @ q_orth) @ q_orth.T

    b_vec = np.asarray(true_ir.bias_b, dtype=float)
    s_clean = np.zeros((n_samples, k), dtype=float)
    for i in range(n_samples):
        j_mat = true_ir.operator_matrix(float(c_vals[i]))
        s_clean[i] = b_vec + j_mat @ z_seed[i]

    # Forward-oracle latent state on `s_clean` (includes `c^2 * q * (s - b)^2` when `nonlinear_warp_calibration`!)
    z_oracle = independent_calibration_oracle(true_ir.to_dict(), s_clean, c_vals)
    s_obs = s_clean + (rng.normal(0.0, noise_std, size=(n_samples, k)) if noise_std > 0.0 else 0.0)
    y_targets, _ = evaluate_task_operator_numpy(ctx.task_kind, z_oracle, ctx.public_task_params)

    return {
        "task_context": ctx,
        "s_rows": s_obs.tolist(),
        "c_values": c_vals.tolist(),
        "y_targets": y_targets.tolist(),
    }


def build_m11_4_calibration_world(world_index: int = 0, seed: int = 20261129) -> CalibrationWorldBundle:
    """Build one randomized zero-leakage 4-instance M11.4A dev calibration world + controls."""
    rng = np.random.default_rng(seed + 137 * world_index)
    k = int([3, 4, 5, 3, 4, 5, 4, 3][world_index % 8])
    ch_names = tuple(f"ch_{i}" for i in range(k))

    diag_d = rng.uniform(1.1, 2.3, size=k)
    bias_b = rng.uniform(-0.8, 0.8, size=k)
    u_raw = rng.normal(0.0, 1.0, size=k)
    v_raw = rng.normal(0.0, 1.0, size=k)
    u_unit = u_raw / float(np.linalg.norm(u_raw))
    v_unit = v_raw / float(np.linalg.norm(v_raw))
    gamma_true = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 0.85))

    true_ir = CalibrationTheoryIR(
        ir_kind="coupled_rank1_calibration",
        n_channels=k,
        diag_d=tuple(float(v) for v in diag_d),
        bias_b=tuple(float(v) for v in bias_b),
        gamma=gamma_true,
        u_vec=tuple(float(v) for v in u_unit),
        v_vec=tuple(float(v) for v in v_unit),
    )

    task_rot = [
        SUPPORTED_TASK_KINDS[(world_index + offset) % len(SUPPORTED_TASK_KINDS)]
        for offset in range(4)
    ]
    ctx_p1 = _generate_task_spec(rng, f"w{world_index}_P1_{task_rot[0]}", "calibration_shared", task_rot[0], k, ch_names)
    ctx_p2 = _generate_task_spec(rng, f"w{world_index}_P2_{task_rot[1]}", "calibration_shared", task_rot[1], k, ch_names)
    ctx_p3 = _generate_task_spec(rng, f"w{world_index}_P3_{task_rot[2]}", "calibration_shared", task_rot[2], k, ch_names)
    ctx_p4 = _generate_task_spec(rng, f"w{world_index}_P4_{task_rot[3]}", "calibration_shared", task_rot[3], k, ch_names)

    ev_p1 = _simulate_calibration_batch(rng, true_ir, ctx_p1, n_samples=24, c_range=(0.0, 0.0))
    ev_p2 = _simulate_calibration_batch(rng, true_ir, ctx_p2, n_samples=24, c_range=(0.0, 0.0))
    ev_p3 = _simulate_calibration_batch(rng, true_ir, ctx_p3, n_samples=28, c_range=(0.65, 1.35))
    ev_p4 = _simulate_calibration_batch(rng, true_ir, ctx_p4, n_samples=28, c_range=(-1.30, -0.60))

    src_p1 = {"instance_id": ctx_p1.instance_id, "source_code": _make_verified_source_program_for_world(diag_d, bias_b, ctx_p1)}
    src_p2 = {"instance_id": ctx_p2.instance_id, "source_code": _make_verified_source_program_for_world(diag_d, bias_b, ctx_p2)}

    ctx_unrel = _generate_task_spec(rng, f"w{world_index}_P_unrelated", "auxiliary_thermal", "estimator", k, ch_names)
    unrel_ir = CalibrationTheoryIR(
        ir_kind="diagonal_calibration",
        n_channels=k,
        diag_d=tuple(float(v) for v in rng.uniform(0.8, 1.5, size=k)),
        bias_b=tuple(0.0 for _ in range(k)),
    )
    unrel_code = _compile_standalone_calibration_program(unrel_ir, ch_names, ctx_unrel)
    unrel_spec = CompiledProgramSpec(
        instance_id=ctx_unrel.instance_id,
        domain="auxiliary_thermal",
        task_kind="estimator",
        theory_node_id="theory_aux_indep",
        theory_node_version=1,
        theory_contract_digest=canonical_json_hash(unrel_ir.to_dict(), length=64),
        executable_code=unrel_code,
        executable_code_sha256=hashlib.sha256(unrel_code.encode("utf-8")).hexdigest(),
        task_context=ctx_unrel,
    )
    ev_unrel = _simulate_calibration_batch(rng, unrel_ir, ctx_unrel, n_samples=16, c_range=(0.0, 0.0))
    ev_unrel["program_spec"] = unrel_spec

    ctx_false = _generate_task_spec(rng, f"w{world_index}_P_false", "calibration_shared", "estimator", k, ch_names)
    s_false = rng.uniform(-1.5, 1.5, size=(20, k))
    y_false = 4.5 * (s_false**3) - 3.0
    ev_false = {
        "task_context": ctx_false,
        "s_rows": s_false.tolist(),
        "c_values": [0.0] * 20,
        "y_targets": y_false.tolist(),
    }

    buggy_code = src_p1["source_code"].replace('"task_outputs": y_all', '"task_outputs": [[-x for x in r] for r in y_all]')

    return CalibrationWorldBundle(
        world_id=f"m11_4a_cal_world_{world_index:02d}",
        seed=seed + 137 * world_index,
        n_channels=k,
        p1_source_program=src_p1,
        p2_source_program=src_p2,
        p1_evidence=ev_p1,
        p2_evidence=ev_p2,
        p3_counterexample=ev_p3,
        p4_unseen_instance=ev_p4,
        p_unrelated_instance=ev_unrel,
        p_false_commonality=ev_false,
        p_buggy_wrapper_code=buggy_code,
        oracle_audit_only={
            "stratum": "coupled_rank1_calibration",
            "planned_challenge_type": "scope_extension",
            "requires_shared_theory_revision": True,
            "true_ir_kind": "coupled_rank1_calibration",
            "true_gamma": gamma_true,
            "n_channels": k,
            "task_kinds": task_rot,
        },
        diagnostic_cases=[
            {"role": "real_p3_counterexample", "evidence": ev_p3, "program_override_code": None},
            {"role": "impl_bug_control", "evidence": ev_p1, "program_override_code": buggy_code},
            {"role": "false_commonality_control", "evidence": ev_false, "program_override_code": None},
        ],
    )


def _make_buggy_wrapper_variant(clean_code: str, variant_idx: int) -> str:
    v = variant_idx % 3
    if v == 0:
        return clean_code.replace('"task_outputs": y_all', '"task_outputs": [[-x for x in r] for r in y_all]')
    if v == 1:
        return clean_code.replace('"task_outputs": y_all', '"task_outputs": [[x + 1.75 for x in r] for r in y_all]')
    return clean_code.replace('"task_outputs": y_all', '"task_outputs": [[2.4 * x for x in r] for r in y_all]')


def build_m11_4b_confirmation_suite(base_seed: int = 20261201) -> list[CalibrationWorldBundle]:
    """Build the frozen `N = 32` Multi-Mechanism `M11.4B` Confirmation Suite (`R3-08b`).

    Exact 4 x 8 = 32 design:
      - `0..7`   (`8`): `coupled_rank1_calibration` (`4` scope_extension + `4` in_scope_refutation)
      - `8..15`  (`8`): `full_linear_calibration` (`4` scope_extension + `4` in_scope_refutation)
      - `16..23` (`8`): `nonlinear_warp_calibration` (`4` scope_extension + `4` in_scope_refutation)
      - `24..31` (`8`): `negative_control_no_shared_revision` (`3` impl_bug, `2` role_binding,
                        `2` false_commonality, `1` no_error)
    Randomizes Stage B diagnostic case count (`1..3`), case order, wrapper task kinds, and `c` sign!
    """
    worlds: list[CalibrationWorldBundle] = []

    for w_idx in range(32):
        w_seed = int(base_seed + 409 * w_idx)
        rng = np.random.default_rng(w_seed)

        if w_idx < 8:
            stratum = "coupled_rank1_calibration"
            is_in_scope = (w_idx % 8) >= 4
            k = int([3, 4, 5, 4][w_idx % 4])
        elif w_idx < 16:
            stratum = "full_linear_calibration"
            is_in_scope = (w_idx % 8) >= 4
            k = int([4, 5, 4, 5][w_idx % 4])  # K >= 4 so rank-2 coupling leaves >=2D nullspace on P1/P2!
        elif w_idx < 24:
            stratum = "nonlinear_warp_calibration"
            is_in_scope = (w_idx % 8) >= 4
            k = int([3, 4, 4, 5][w_idx % 4])
        else:
            stratum = "negative_control_no_shared_revision"
            is_in_scope = True
            k = int([3, 4, 5, 3][w_idx % 4])

        ch_names = tuple(f"ch_{i}" for i in range(k))
        diag_d = rng.uniform(1.25, 2.25, size=k)
        bias_b = rng.uniform(-0.75, 0.75, size=k)

        c_sign = float(rng.choice([-1.0, 1.0]))
        p3_c_range = (0.70 * c_sign, 1.25 * c_sign) if c_sign > 0 else (-1.25, -0.70)
        p4_c_range = (-1.20 * c_sign, -0.65 * c_sign) if c_sign > 0 else (0.65, 1.20)
        in_scope_c_range = (0.65, 1.10) if c_sign > 0 else (-1.10, -0.65)

        nullspace_v: np.ndarray | None = None
        p12_amp = 1.0

        if stratum == "coupled_rank1_calibration":
            u_raw = rng.normal(0.0, 1.0, size=k)
            v_raw = rng.normal(0.0, 1.0, size=k)
            u_unit = u_raw / float(np.linalg.norm(u_raw))
            v_unit = v_raw / float(np.linalg.norm(v_raw))
            gamma_val = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.60, 0.85))
            true_ir = CalibrationTheoryIR(
                "coupled_rank1_calibration",
                k,
                tuple(map(float, diag_d)),
                tuple(map(float, bias_b)),
                gamma=gamma_val,
                u_vec=tuple(map(float, u_unit)),
                v_vec=tuple(map(float, v_unit)),
            )
            if is_in_scope:
                nullspace_v = v_unit.reshape(1, -1)

        elif stratum == "full_linear_calibration":
            q_u, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, 2)), mode="reduced")
            q_v, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, 2)), mode="reduced")
            s1 = float(rng.uniform(0.75, 0.92))
            s2 = float(rng.uniform(0.58, 0.72))
            m_true = s1 * np.outer(q_u[:, 0], q_v[:, 0]) + s2 * np.outer(q_u[:, 1], q_v[:, 1])
            true_ir = CalibrationTheoryIR(
                "full_linear_calibration",
                k,
                tuple(map(float, diag_d)),
                tuple(map(float, bias_b)),
                full_matrix_m=tuple(tuple(map(float, row)) for row in m_true),
            )
            if is_in_scope:
                nullspace_v = q_v.T  # shape (2, K): P1/P2 excite orthogonal complement where M @ z == 0!

        elif stratum == "nonlinear_warp_calibration":
            u_raw = rng.normal(0.0, 1.0, size=k)
            v_raw = rng.normal(0.0, 1.0, size=k)
            u_unit = u_raw / float(np.linalg.norm(u_raw))
            v_unit = v_raw / float(np.linalg.norm(v_raw))
            m_nl = float(rng.uniform(0.28, 0.42)) * np.outer(u_unit, v_unit)
            q_signs = rng.choice([-1.0, 1.0], size=k)
            q_true = q_signs * rng.uniform(0.17, 0.24, size=k)
            true_ir = CalibrationTheoryIR(
                "nonlinear_warp_calibration",
                k,
                tuple(map(float, diag_d)),
                tuple(map(float, bias_b)),
                full_matrix_m=tuple(tuple(map(float, row)) for row in m_nl),
                quad_warp_q=tuple(map(float, q_true)),
            )
            if is_in_scope:
                nullspace_v = v_unit.reshape(1, -1)
                p12_amp = 0.08  # Small amplitude on P1/P2 keeps quadratic warp < 0.005 << tol inside same c-guard!

        else:
            true_ir = CalibrationTheoryIR(
                "diagonal_calibration",
                k,
                tuple(map(float, diag_d)),
                tuple(map(float, bias_b)),
            )

        task_perm = list(rng.permutation(len(SUPPORTED_TASK_KINDS)))
        task_rot = [SUPPORTED_TASK_KINDS[task_perm[j % len(SUPPORTED_TASK_KINDS)]] for j in range(4)]

        ctx_p1 = _generate_task_spec(rng, f"c{w_idx:02d}_instA", "calibration_shared", task_rot[0], k, ch_names)
        ctx_p2 = _generate_task_spec(rng, f"c{w_idx:02d}_instB", "calibration_shared", task_rot[1], k, ch_names)
        ctx_p3 = _generate_task_spec(rng, f"c{w_idx:02d}_instC", "calibration_shared", task_rot[2], k, ch_names)
        ctx_p4 = _generate_task_spec(rng, f"c{w_idx:02d}_instD", "calibration_shared", task_rot[3], k, ch_names)

        if stratum != "negative_control_no_shared_revision":
            planned_type = "in_scope_refutation" if is_in_scope else "scope_extension"
            p12_c = in_scope_c_range if is_in_scope else (0.0, 0.0)
            p3_c = in_scope_c_range if is_in_scope else p3_c_range
            p4_c = in_scope_c_range if is_in_scope else p4_c_range

            ev_p1 = _simulate_calibration_batch(
                rng, true_ir, ctx_p1, n_samples=32, c_range=p12_c, noise_std=0.004,
                nullspace_basis_perp=nullspace_v, sensor_amp_scale=p12_amp,
            )
            ev_p2 = _simulate_calibration_batch(
                rng, true_ir, ctx_p2, n_samples=32, c_range=p12_c, noise_std=0.004,
                nullspace_basis_perp=nullspace_v, sensor_amp_scale=p12_amp,
            )
            ev_p3 = _simulate_calibration_batch(
                rng, true_ir, ctx_p3, n_samples=44, c_range=p3_c, noise_std=0.004,
            )
            ev_p4 = _simulate_calibration_batch(
                rng, true_ir, ctx_p4, n_samples=36, c_range=p4_c, noise_std=0.004,
            )
        else:
            neg_offset = w_idx - 24
            if neg_offset < 3:
                planned_type = "negative_control_impl_bug"
            elif neg_offset < 5:
                planned_type = "negative_control_role_binding"
            elif neg_offset < 7:
                planned_type = "negative_control_false_commonality"
            else:
                planned_type = "negative_control_no_error"

            ev_p1 = _simulate_calibration_batch(rng, true_ir, ctx_p1, n_samples=28, c_range=(-0.9, 0.9), noise_std=0.004)
            ev_p2 = _simulate_calibration_batch(rng, true_ir, ctx_p2, n_samples=28, c_range=(-0.9, 0.9), noise_std=0.004)
            ev_p3 = _simulate_calibration_batch(rng, true_ir, ctx_p3, n_samples=28, c_range=(-0.85, 0.85), noise_std=0.004)
            ev_p4 = _simulate_calibration_batch(rng, true_ir, ctx_p4, n_samples=32, c_range=(-0.85, 0.85), noise_std=0.004)

        src_p1 = {"instance_id": ctx_p1.instance_id, "source_code": _make_verified_source_program_for_world(diag_d, bias_b, ctx_p1)}
        src_p2 = {"instance_id": ctx_p2.instance_id, "source_code": _make_verified_source_program_for_world(diag_d, bias_b, ctx_p2)}

        # Auxiliary unrelated domain instance (`C06` zero-drift check)
        ctx_unrel = _generate_task_spec(rng, f"c{w_idx:02d}_aux", "auxiliary_thermal", "estimator", k, ch_names)
        unrel_ir = CalibrationTheoryIR(
            "diagonal_calibration", k, tuple(map(float, rng.uniform(0.9, 1.6, size=k))), tuple(0.0 for _ in range(k))
        )
        unrel_code = _compile_standalone_calibration_program(unrel_ir, ch_names, ctx_unrel)
        unrel_spec = CompiledProgramSpec(
            instance_id=ctx_unrel.instance_id,
            domain="auxiliary_thermal",
            task_kind="estimator",
            theory_node_id="theory_aux_indep",
            theory_node_version=1,
            theory_contract_digest=canonical_json_hash(unrel_ir.to_dict(), length=64),
            executable_code=unrel_code,
            executable_code_sha256=hashlib.sha256(unrel_code.encode("utf-8")).hexdigest(),
            task_context=ctx_unrel,
        )
        ev_unrel = _simulate_calibration_batch(rng, unrel_ir, ctx_unrel, n_samples=16, c_range=(0.0, 0.0), noise_std=0.004)
        ev_unrel["program_spec"] = unrel_spec

        # Incompatible false-commonality batch (cubic non-invertible sensor relation conflicting with P1/P2)
        ctx_false = _generate_task_spec(rng, f"c{w_idx:02d}_incompat", "calibration_shared", "estimator", k, ch_names)
        s_false = rng.uniform(-1.5, 1.5, size=(24, k))
        y_false = 4.5 * (s_false**3) - 3.0
        ev_false = {
            "task_context": ctx_false,
            "s_rows": s_false.tolist(),
            "c_values": [0.0] * 24,
            "y_targets": y_false.tolist(),
        }

        clean_p3_t0_code = _make_verified_source_program_for_world(diag_d, bias_b, ctx_p3)
        buggy_p3_code = _make_buggy_wrapper_variant(clean_p3_t0_code, w_idx)
        buggy_p1_code = _make_buggy_wrapper_variant(src_p1["source_code"], w_idx + 1)

        # Build randomized `1..3` diagnostic trace cases per world!
        diag_cases: list[dict[str, Any]] = []
        if stratum != "negative_control_no_shared_revision":
            # Positive shared-revision worlds: randomize total diagnostic cases in `{1, 2, 3}`!
            n_total_cases = int([1, 2, 3, 2][(w_idx * 3 + 1) % 4])
            diag_cases.append({"role": "real_p3_counterexample", "evidence": ev_p3, "program_override_code": None})
            distractor_pool = [
                {"role": "impl_bug_control", "evidence": ev_p1, "program_override_code": buggy_p1_code},
                {"role": "false_commonality_control", "evidence": ev_false, "program_override_code": None},
                {"role": "no_error_control", "evidence": ev_p2, "program_override_code": None},
            ]
            pick_idx = list(rng.permutation(len(distractor_pool)))
            for j in range(n_total_cases - 1):
                diag_cases.append(distractor_pool[int(pick_idx[j])])
        else:
            # Negative-control worlds: ZERO cases require shared-theory revision! Randomize count in `{1, 2, 3}`.
            n_total_cases = int([1, 2, 3, 2][w_idx % 4])
            if planned_type == "negative_control_impl_bug":
                diag_cases.append({"role": "impl_bug_control", "evidence": ev_p3, "program_override_code": buggy_p3_code})
            elif planned_type == "negative_control_role_binding":
                s_orig = np.asarray(ev_p3["s_rows"], dtype=float)
                perm = [1, 0, *range(2, k)]
                inv_p = [0] * k
                for np_i, op_i in enumerate(perm):
                    inv_p[op_i] = np_i
                ev_swapped = {
                    "task_context": ctx_p3,
                    "s_rows": s_orig[:, inv_p].tolist(),
                    "c_values": ev_p3["c_values"],
                    "y_targets": ev_p3["y_targets"],
                }
                diag_cases.append({"role": "role_binding_control", "evidence": ev_swapped, "program_override_code": None})
            elif planned_type == "negative_control_false_commonality":
                diag_cases.append({"role": "false_commonality_control", "evidence": ev_false, "program_override_code": None})
            else:
                diag_cases.append({"role": "no_error_control", "evidence": ev_p3, "program_override_code": None})

            while len(diag_cases) < n_total_cases:
                if len(diag_cases) == 1:
                    diag_cases.append({"role": "no_error_control_b", "evidence": ev_p2, "program_override_code": None})
                else:
                    diag_cases.append({"role": "impl_bug_secondary", "evidence": ev_p1, "program_override_code": buggy_p1_code})

        worlds.append(
            CalibrationWorldBundle(
                world_id=f"m11_4b_conf_w{w_idx:02d}_s{w_seed}",
                seed=w_seed,
                n_channels=k,
                p1_source_program=src_p1,
                p2_source_program=src_p2,
                p1_evidence=ev_p1,
                p2_evidence=ev_p2,
                p3_counterexample=ev_p3,
                p4_unseen_instance=ev_p4,
                p_unrelated_instance=ev_unrel,
                p_false_commonality=ev_false,
                p_buggy_wrapper_code=buggy_p1_code,
                oracle_audit_only={
                    "stratum": stratum,
                    "planned_challenge_type": planned_type,
                    "requires_shared_theory_revision": stratum != "negative_control_no_shared_revision",
                    "true_ir_kind": true_ir.ir_kind,
                    "n_channels": k,
                    "n_diagnostic_cases": len(diag_cases),
                    "task_kinds": task_rot,
                },
                diagnostic_cases=diag_cases,
            )
        )

    return worlds


# ============================================================================
# 7. Baselines: `M10-Local-Patch`, `Wrong-Theory`, & `ZeroToken_Shared_Selector`
# ============================================================================


def run_m10_local_program_repair_baseline(
    bridge: TheoryProgramBridge,
    t0_contract: TheoryExecutableContract,
    p3_counterexample: dict[str, Any],
    p4_unseen_instance: dict[str, Any],
) -> dict[str, Any]:
    """M10-style local program repair mediation baseline: patches `P3` locally without revising shared `T0`."""
    ctx_p3: TaskContextSpec = p3_counterexample["task_context"]
    local_ir = fit_single_calibration_ir_family(
        ir_kind="nonlinear_warp_calibration",
        batches=[p3_counterexample],
        prior_ir=t0_contract.abstract_operator_ir,
    )
    local_code = _compile_standalone_calibration_program(
        local_ir,
        t0_contract.input_roles,
        ctx_p3,
        applicability_guard=[],
        parameter_constraints=t0_contract.parameter_constraints,
    )
    p3_patched_spec = CompiledProgramSpec(
        instance_id=ctx_p3.instance_id,
        domain=ctx_p3.domain,
        task_kind=ctx_p3.task_kind,
        theory_node_id=t0_contract.theory_node_id,
        theory_node_version=t0_contract.theory_node_version,
        theory_contract_digest=t0_contract.contract_digest(),
        executable_code=local_code,
        executable_code_sha256=hashlib.sha256(local_code.encode("utf-8")).hexdigest(),
        task_context=ctx_p3,
        is_local_patched=True,
    )
    rec_p3_local = bridge.execute(
        p3_patched_spec,
        {"s_rows": p3_counterexample["s_rows"], "c_values": p3_counterexample["c_values"]},
        reference_targets=p3_counterexample["y_targets"],
        tolerance=ctx_p3.tolerance,
    )

    ctx_p4: TaskContextSpec = p4_unseen_instance["task_context"]
    p4_from_unrevised = bridge.instantiate(t0_contract, ctx_p4)
    rec_p4_local = bridge.execute(
        p4_from_unrevised,
        {"s_rows": p4_unseen_instance["s_rows"], "c_values": p4_unseen_instance["c_values"]},
        reference_targets=p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
    )
    return {
        "p3_local_patched_rmse": rec_p3_local.rmse,
        "p3_local_patched_passed": rec_p3_local.prediction_passed,
        "p4_rmse": rec_p4_local.rmse,
        "p4_passed": rec_p4_local.prediction_passed,
        "p4_normalized_loss": compute_normalized_instance_loss(
            rmse=rec_p4_local.rmse,
            tolerance=ctx_p4.tolerance,
            execution_ok=rec_p4_local.execution_ok,
            numerical_constraints_ok=rec_p4_local.numerical_constraints_ok,
        ),
    }


def run_wrong_theory_same_param_control(
    bridge: TheoryProgramBridge,
    reference_contract: TheoryExecutableContract,
    p4_unseen_instance: dict[str, Any],
) -> dict[str, Any]:
    """Same-parameter-count wrong-theory semantic control: reverses/negates coupling structure."""
    ir1 = reference_contract.abstract_operator_ir
    if ir1.ir_kind == "coupled_rank1_calibration":
        wrong_ir = CalibrationTheoryIR(
            ir_kind="coupled_rank1_calibration",
            n_channels=ir1.n_channels,
            diag_d=ir1.diag_d,
            bias_b=ir1.bias_b,
            gamma=-ir1.gamma if abs(ir1.gamma) > 1e-6 else 0.75,
            u_vec=tuple(reversed(ir1.v_vec)),
            v_vec=tuple(reversed(ir1.u_vec)),
        )
    elif ir1.ir_kind == "full_linear_calibration":
        m_neg = tuple(tuple(-float(x) for x in reversed(row)) for row in reversed(ir1.full_matrix_m))
        wrong_ir = CalibrationTheoryIR(
            ir_kind="full_linear_calibration",
            n_channels=ir1.n_channels,
            diag_d=ir1.diag_d,
            bias_b=ir1.bias_b,
            full_matrix_m=m_neg,
        )
    elif ir1.ir_kind == "nonlinear_warp_calibration":
        m_neg = tuple(tuple(-float(x) for x in reversed(row)) for row in reversed(ir1.full_matrix_m))
        q_neg = tuple(-float(q) for q in reversed(ir1.quad_warp_q))
        wrong_ir = CalibrationTheoryIR(
            ir_kind="nonlinear_warp_calibration",
            n_channels=ir1.n_channels,
            diag_d=ir1.diag_d,
            bias_b=ir1.bias_b,
            full_matrix_m=m_neg,
            quad_warp_q=q_neg,
        )
    else:
        wrong_ir = CalibrationTheoryIR(
            ir_kind="diagonal_calibration",
            n_channels=ir1.n_channels,
            diag_d=tuple(reversed(ir1.diag_d)),
            bias_b=tuple(-float(b) for b in ir1.bias_b),
        )

    wrong_contract = TheoryExecutableContract(
        theory_node_id="theory_cal_wrong_ctrl",
        theory_node_version=1,
        abstract_operator_ir=wrong_ir,
        input_roles=reference_contract.input_roles,
        output_contract=deepcopy(reference_contract.output_contract),
        applicability_guard=deepcopy(reference_contract.applicability_guard),
        invariants=list(reference_contract.invariants),
        parameter_constraints=deepcopy(reference_contract.parameter_constraints),
    )
    ctx_p4: TaskContextSpec = p4_unseen_instance["task_context"]
    p4_wrong_prog = bridge.instantiate(wrong_contract, ctx_p4)
    rec_wrong = bridge.execute(
        p4_wrong_prog,
        {"s_rows": p4_unseen_instance["s_rows"], "c_values": p4_unseen_instance["c_values"]},
        reference_targets=p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
    )
    return {
        "parameter_count": wrong_ir.parameter_count(),
        "p4_rmse": rec_wrong.rmse,
        "p4_passed": rec_wrong.prediction_passed,
        "p4_normalized_loss": compute_normalized_instance_loss(
            rmse=rec_wrong.rmse,
            tolerance=ctx_p4.tolerance,
            execution_ok=rec_wrong.execution_ok,
            numerical_constraints_ok=rec_wrong.numerical_constraints_ok,
        ),
    }


def run_zero_token_shared_ir_selector(
    *,
    bridge: TheoryProgramBridge,
    t0_contract: TheoryExecutableContract,
    p1_evidence: dict[str, Any],
    p2_evidence: dict[str, Any],
    observed_stage_b_cases: list[tuple[ProgramExecutionReceipt, dict[str, Any]]],
    p4_unseen_instance: dict[str, Any],
    reuse_validated_t0_prior: bool = False,
) -> dict[str, Any]:
    """`ZeroToken_Shared_Selector` (`R3-08b`, `C4`): deterministic pooled shared-IR model selector (no Hegel graph/cert).

    Pools `P1, P2` with any failing calibration-domain Stage B batches, fits all 4 IR families jointly,
    picks minimum `mean(RMSE / tol) + lambda_ir_mdl * complexity_surrogate`, and re-instantiates `P1, P2, P4`.
    When `reuse_validated_t0_prior=True`, anchors `(D, b)` for non-diagonal families to `t0_contract.abstract_operator_ir`
    (matching `FullHegel` & `joint_family_preview`); default `False` preserves the historical v1 unanchored pooled baseline.
    """
    def _prior_for_kind(fk: str) -> CalibrationTheoryIR | None:
        if reuse_validated_t0_prior and fk != "diagonal_calibration":
            return t0_contract.abstract_operator_ir
        return None

    compatible_new_batches: list[dict[str, Any]] = []
    for _rec, ev in observed_stage_b_cases:
        t0_ev = evaluate_independent_ir_on_evidence(t0_contract, ev)
        if t0_ev["ir_prediction_passed"]:
            continue
        can_reconcile = False
        for fk in CALIBRATION_IR_KINDS:
            c_try = fit_single_calibration_ir_family(
                ir_kind=fk,
                batches=[p1_evidence, p2_evidence, ev],
                prior_ir=_prior_for_kind(fk),
            )
            pc_try = TheoryExecutableContract(
                theory_node_id="zt_probe",
                theory_node_version=1,
                abstract_operator_ir=c_try,
                input_roles=t0_contract.input_roles,
                output_contract=t0_contract.output_contract,
                applicability_guard=[],
                invariants=[],
                parameter_constraints=t0_contract.parameter_constraints,
            )
            if (
                evaluate_independent_ir_on_evidence(pc_try, ev)["ir_prediction_passed"]
                and evaluate_independent_ir_on_evidence(pc_try, p1_evidence)["ir_prediction_passed"]
                and evaluate_independent_ir_on_evidence(pc_try, p2_evidence)["ir_prediction_passed"]
            ):
                can_reconcile = True
                break
        if can_reconcile:
            compatible_new_batches.append(ev)

    if not compatible_new_batches:
        chosen_ir = t0_contract.abstract_operator_ir
        re_modified_shared = False
    else:
        pooled_batches = [p1_evidence, p2_evidence, *compatible_new_batches]
        best_score = float("inf")
        chosen_ir = t0_contract.abstract_operator_ir
        for ir_kind in CALIBRATION_IR_KINDS:
            cand_ir = fit_single_calibration_ir_family(
                ir_kind=ir_kind,
                batches=pooled_batches,
                prior_ir=_prior_for_kind(ir_kind),
            )
            probe_c = TheoryExecutableContract(
                theory_node_id="zt_shared_sel",
                theory_node_version=1,
                abstract_operator_ir=cand_ir,
                input_roles=t0_contract.input_roles,
                output_contract=t0_contract.output_contract,
                applicability_guard=[],
                invariants=[],
                parameter_constraints=t0_contract.parameter_constraints,
            )
            all_ok = True
            norm_losses: list[float] = []
            for b_ev in pooled_batches:
                ev_res = evaluate_independent_ir_on_evidence(probe_c, b_ev)
                if not ev_res["ir_prediction_passed"]:
                    all_ok = False
                norm_losses.append(
                    compute_normalized_instance_loss(
                        rmse=float(ev_res["ir_rmse"]),
                        tolerance=b_ev["task_context"].tolerance,
                        execution_ok=True,
                        numerical_constraints_ok=bool(ev_res["numerical_constraints_ok"] and ev_res["feasible"]),
                    )
                )
            score = (
                (0.0 if all_ok else 25.0)
                + float(np.mean(norm_losses))
                + bridge.lambda_ir_mdl * cand_ir.complexity_surrogate()
            )
            if score < best_score:
                best_score = score
                chosen_ir = cand_ir
        re_modified_shared = chosen_ir.to_dict() != t0_contract.abstract_operator_ir.to_dict()

    sel_contract = TheoryExecutableContract(
        theory_node_id="zt_shared_selected",
        theory_node_version=2 if re_modified_shared else 1,
        abstract_operator_ir=chosen_ir,
        input_roles=t0_contract.input_roles,
        output_contract=deepcopy(t0_contract.output_contract),
        applicability_guard=[],
        invariants=["pooled_shared_ir_selector"],
        parameter_constraints=deepcopy(t0_contract.parameter_constraints),
    )

    rec_p1 = bridge.execute(
        bridge.instantiate(sel_contract, p1_evidence["task_context"]),
        {"s_rows": p1_evidence["s_rows"], "c_values": p1_evidence["c_values"]},
        reference_targets=p1_evidence["y_targets"],
        tolerance=p1_evidence["task_context"].tolerance,
    )
    rec_p2 = bridge.execute(
        bridge.instantiate(sel_contract, p2_evidence["task_context"]),
        {"s_rows": p2_evidence["s_rows"], "c_values": p2_evidence["c_values"]},
        reference_targets=p2_evidence["y_targets"],
        tolerance=p2_evidence["task_context"].tolerance,
    )
    ctx_p4: TaskContextSpec = p4_unseen_instance["task_context"]
    rec_p4 = bridge.execute(
        bridge.instantiate(sel_contract, ctx_p4),
        {"s_rows": p4_unseen_instance["s_rows"], "c_values": p4_unseen_instance["c_values"]},
        reference_targets=p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
    )
    return {
        "chosen_ir_kind": chosen_ir.ir_kind,
        "shared_ir_modified": re_modified_shared,
        "p1_retained_passed": rec_p1.passed,
        "p2_retained_passed": rec_p2.passed,
        "p4_rmse": rec_p4.rmse,
        "p4_passed": rec_p4.passed,
        "p4_normalized_loss": compute_normalized_instance_loss(
            rmse=rec_p4.rmse,
            tolerance=ctx_p4.tolerance,
            execution_ok=rec_p4.execution_ok,
            numerical_constraints_ok=rec_p4.numerical_constraints_ok,
        ),
    }


def run_four_instance_closed_loop_episode(world: CalibrationWorldBundle) -> dict[str, Any]:
    """Execute the full M11.4A `Lift -> Instantiate -> Execute -> Diagnose -> Revise -> Rebind` episode + controls."""
    bridge = TheoryProgramBridge()

    theory, t0_contract = bridge.lift(
        verified_programs=[world.p1_source_program, world.p2_source_program],
        evidence=[world.p1_evidence, world.p2_evidence],
    )
    ver_after_lift = theory.theory_version

    # Control A: Implementation-bug attribution + host `revise()` block check (`R3-03`!)
    ctx_p1: TaskContextSpec = world.p1_evidence["task_context"]
    buggy_spec = CompiledProgramSpec(
        instance_id=f"{ctx_p1.instance_id}_buggy",
        domain=ctx_p1.domain,
        task_kind=ctx_p1.task_kind,
        theory_node_id=t0_contract.theory_node_id,
        theory_node_version=t0_contract.theory_node_version,
        theory_contract_digest=t0_contract.contract_digest(),
        executable_code=world.p_buggy_wrapper_code,
        executable_code_sha256=hashlib.sha256(world.p_buggy_wrapper_code.encode("utf-8")).hexdigest(),
        task_context=ctx_p1,
    )
    buggy_rec = bridge.execute(
        buggy_spec,
        {"s_rows": world.p1_evidence["s_rows"], "c_values": world.p1_evidence["c_values"]},
        reference_targets=world.p1_evidence["y_targets"],
        tolerance=ctx_p1.tolerance,
    )
    bug_diag = bridge.diagnose(theory, buggy_rec, buggy_spec, diagnostic_evidence=world.p1_evidence)
    forced_bug_rev = bridge.revise(
        theory,
        buggy_rec,
        {"historical": [world.p1_evidence, world.p2_evidence], "counterexample": world.p1_evidence},
    )
    impl_bug_isolated = (
        bug_diag["failure_class"] == "implementation_error"
        and bug_diag["mutate_shared_theory"] is False
        and forced_bug_rev["revised"] is False
        and theory.theory_version == ver_after_lift
    )

    ctx_p3: TaskContextSpec = world.p3_counterexample["task_context"]
    p3_from_t0 = bridge.instantiate(t0_contract, ctx_p3)
    rec_p3_t0 = bridge.execute(
        p3_from_t0,
        {"s_rows": world.p3_counterexample["s_rows"], "c_values": world.p3_counterexample["c_values"]},
        reference_targets=world.p3_counterexample["y_targets"],
        tolerance=ctx_p3.tolerance,
    )
    p3_diag = bridge.diagnose(
        theory,
        rec_p3_t0,
        p3_from_t0,
        diagnostic_evidence=world.p3_counterexample,
        historical_evidence=[world.p1_evidence, world.p2_evidence],
    )

    ctx_p4: TaskContextSpec = world.p4_unseen_instance["task_context"]
    p4_from_t0 = bridge.instantiate(t0_contract, ctx_p4)
    rec_p4_frozen_t0 = bridge.execute(
        p4_from_t0,
        {"s_rows": world.p4_unseen_instance["s_rows"], "c_values": world.p4_unseen_instance["c_values"]},
        reference_targets=world.p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
    )

    m10_local = run_m10_local_program_repair_baseline(
        bridge=bridge,
        t0_contract=t0_contract,
        p3_counterexample=world.p3_counterexample,
        p4_unseen_instance=world.p4_unseen_instance,
    )

    snap_pre_false = theory.theory_sha256()
    p_false_prog = bridge.instantiate(t0_contract, world.p_false_commonality["task_context"])
    rec_p_false = bridge.execute(
        p_false_prog,
        {"s_rows": world.p_false_commonality["s_rows"], "c_values": world.p_false_commonality["c_values"]},
        reference_targets=world.p_false_commonality["y_targets"],
        tolerance=world.p_false_commonality["task_context"].tolerance,
    )
    false_rev = bridge.revise(
        theory,
        rec_p_false,
        {"historical": [world.p1_evidence, world.p2_evidence], "counterexample": world.p_false_commonality},
    )
    false_commonality_rejected = (false_rev["revised"] is False) and (theory.theory_sha256() == snap_pre_false)

    unrel_prog_before: CompiledProgramSpec = world.p_unrelated_instance["program_spec"]
    rec_unrel_before = bridge.execute(
        unrel_prog_before,
        {"s_rows": world.p_unrelated_instance["s_rows"], "c_values": world.p_unrelated_instance["c_values"]},
        reference_targets=world.p_unrelated_instance["y_targets"],
        tolerance=world.p_unrelated_instance["task_context"].tolerance,
    )

    rev_out = bridge.revise(
        theory,
        rec_p3_t0,
        {"historical": [world.p1_evidence, world.p2_evidence], "counterexample": world.p3_counterexample},
    )
    assert rev_out["revised"] is True, f"Expected T0->T1 revision to succeed on {world.world_id}: {rev_out}"
    t1_contract: TheoryExecutableContract = rev_out["new_contract"]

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
    rec_p2_t1: ProgramExecutionReceipt = rebound[world.p2_evidence["task_context"].instance_id]["receipt"]
    rec_p3_t1: ProgramExecutionReceipt = rebound[ctx_p3.instance_id]["receipt"]
    rec_p4_t1: ProgramExecutionReceipt = rebound[ctx_p4.instance_id]["receipt"]
    unrel_after = rebound[world.p_unrelated_instance["task_context"].instance_id]
    rec_unrel_after: ProgramExecutionReceipt = unrel_after["receipt"]

    unrelated_zero_drift = (
        unrel_after["rebound"] is False
        and unrel_after["program_spec"].executable_code_sha256 == unrel_prog_before.executable_code_sha256
        and np.allclose(rec_unrel_before.task_outputs, rec_unrel_after.task_outputs, atol=1e-12)
    )

    wrong_ctrl = run_wrong_theory_same_param_control(bridge, t1_contract, world.p4_unseen_instance)
    delta_propagation = float(rec_p4_frozen_t0.rmse - rec_p4_t1.rmse)

    return {
        "world_id": world.world_id,
        "n_channels": world.n_channels,
        "task_kinds": world.oracle_audit_only["task_kinds"],
        "t0_ir_kind": t0_contract.abstract_operator_ir.ir_kind,
        "t1_ir_kind": t1_contract.abstract_operator_ir.ir_kind,
        "contradiction_mode": rev_out["contradiction_mode"],
        "delta_theory_ir_improvement": rev_out["delta_theory"],
        "registered_obligation_count": len(theory.obligations),
        "p3_diagnosis": p3_diag["failure_class"],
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
        "design_invariants": {
            "C01_independent_ir_semantics": True,
            "C02_source_isolated_instantiation": True,
            "C05_unseen_p4_zero_exposure": True,
        },
        "controls_c01_to_c06": {
            "C03_counterexample_mediation_vs_m10_local": bool(rec_p4_t1.passed and not m10_local["p4_passed"]),
            "C04_frozen_instantiator_version_counterfactual": bool(delta_propagation > 0.05),
            "C06_unrelated_zero_drift": bool(unrelated_zero_drift),
            "C06_false_commonality_rejected": bool(false_commonality_rejected),
            "impl_bug_attribution_isolated": bool(impl_bug_isolated),
            "R3_03_adapter_obligations_populated": bool(len(theory.obligations) >= 3),
        },
        "total_subprocess_receipts": len(bridge.execution_receipts),
    }
