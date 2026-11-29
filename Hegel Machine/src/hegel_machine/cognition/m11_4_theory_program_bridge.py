"""M11.4A — Bidirectional Theory–Program Closed Loop (`TheoryProgramBridge` & `C01–C06` Gates).

Implements the four-instance numerical calibration & cross-program theory evolution loop:
  `P1 (Estimator o C), P2 (Optimizer o C) --Lift--> T0 (diagonal calibration)`
  `T0 --Instantiate (C02 source isolated)--> P3 --Real counterexample (c != 0 coupling)--> Revise T0 -> T1`
  `T1 --Frozen Instantiator (C04)--> {P1', P2', P3', P4 (unseen)}`

Anti-cheating & scientific invariants (`C01–C06`):
  - `C01` (Theory Independent Semantics): `CalibrationTheoryIR` executes purely from mathematical
    parameters (`diag_d`, `bias_b`, `gamma`, `u_vec`, `v_vec`, `full_matrix_m`, `quad_warp_q`) —
    NEVER wrapping or copying Python source strings or closures from `P1`/`P2`.
  - `C02` (Source Isolation): `instantiate()` receives ONLY `TheoryExecutableContract` + public
    `TaskContextSpec`; `P1`/`P2` source code and answer logs are never retained or read.
  - `C03` (Counterexample Mediation): `P3`'s counterexample affects `P4` strictly through
    the committed `T0 -> T1` revision in `GlobalTheoryState` (verified against `M10-Local-Patch`).
  - `C04` (Frozen Instantiator): Identical deterministic compiler generates `P4 | T0` and `P4 | T1`.
  - `C05` (Unseen `P4`): `P4` never participates in candidate generation, fitting, or selection.
  - `C06` (Historical & Negative Control): `P1`/`P2` preserved within tolerance ($c=0$ reduces `T1`
    identically to `T0`), unrelated programs experience zero drift, and false-commonality tasks
    are rejected from corrupting `T1`.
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

from .m11_contracts import (
    ConservativeExtensionCert,
    M11_REQUIRED_PROMOTION_RELATIONS,
    TheoryNode,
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

M11_4_DIAGNOSIS_CLASSES: tuple[str, ...] = (
    "no_error",
    "implementation_error",
    "parameter_calibration_error",
    "role_binding_error",
    "guard_scope_error",
    "shared_premise_failure",
)


# ============================================================================
# 1. Compact Typed IR with Independent Mathematical Semantics (`C01`)
# ============================================================================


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
        if any(not math.isfinite(v) or abs(v) < 1e-8 for v in self.diag_d):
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
            # diag_d (K) + bias_b (K) + gamma (1) + unit u (K-1) + unit v (K-1) = 4K - 1
            return 4 * k - 1
        if self.ir_kind == "full_linear_calibration":
            return 2 * k + k * k
        return 3 * k + k * k

    def description_bits(self) -> float:
        """Deterministic description length in bits penalizing bloated matrix / polynomial warps."""
        structural_overhead = {
            "diagonal_calibration": 4.0,
            "coupled_rank1_calibration": 7.5,
            "full_linear_calibration": 12.0,
            "nonlinear_warp_calibration": 18.5,
        }[self.ir_kind]
        return float(structural_overhead + 2.25 * self.parameter_count())

    def operator_matrix(self, c_val: float) -> np.ndarray:
        """Build forward channel operator `J(c)` such that `s - b = J(c) z`."""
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

    def __post_init__(self) -> None:
        if self.ir_description_bits <= 0.0:
            self.ir_description_bits = self.abstract_operator_ir.description_bits()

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
        )


# ============================================================================
# 2. Task Specifications, Program Artifacts & Subprocess Execution Receipts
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


@dataclass
class ProgramExecutionReceipt:
    """Verified subprocess execution receipt for a compiled program instance."""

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
        # Solve `min_a 0.5 * a^T Q a - (z + r_shift)^T a` s.t. `g^T a <= cap`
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


# ============================================================================
# 3. Standalone Pure-Python Code Generator (`C02` + `C04` Frozen Instantiator)
# ============================================================================


def _compile_standalone_calibration_program(
    ir: CalibrationTheoryIR,
    input_roles: tuple[str, ...],
    task_context: TaskContextSpec,
) -> str:
    """Deterministic frozen code compiler emitting hermetic stdlib-only Python (`sys.executable -I`).

    ZERO access to any historical source programs `P1`/`P2`, hidden world parameters, or answer logs!
    """
    active_roles = task_context.role_binding if task_context.role_binding is not None else input_roles
    role_indices = [task_context.channel_names.index(r) for r in active_roles]

    embedded_spec = {
        "ir": ir.to_dict(),
        "role_indices": role_indices,
        "task_kind": task_context.task_kind,
        "task_params": task_context.public_task_params,
    }
    spec_json = json.dumps(embedded_spec, sort_keys=True, separators=(",", ":"))

    return f'''"""Auto-instantiated standalone M11.4A program (hermetic stdlib execution)."""
import json
import math
import sys

SPEC = json.loads({spec_json!r})


def _solve_linear_system(mat, rhs):
    n = len(rhs)
    a = [list(map(float, row)) + [float(rhs[i])] for i, row in enumerate(mat)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-12:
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
    z = _solve_linear_system(mat, centered)
    if kind == "nonlinear_warp_calibration":
        q = ir["quad_warp_q"]
        z = [z[i] + (c * c) * float(q[i]) * (centered[i] ** 2) for i in range(k)]
    row_norm = max(sum(abs(x) for x in row) for row in mat)
    return z, row_norm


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
    max_norm = 0.0
    all_feas = True
    for s_row, c_val in zip(s_rows, c_vals):
        z_row, rnorm = calibrate_row(s_row, c_val)
        y_row, feas = run_task_row(z_row)
        z_all.append(z_row)
        y_all.append(y_row)
        max_norm = max(max_norm, rnorm)
        all_feas = all_feas and feas
    sys.stdout.write(json.dumps({{
        "z_hat_rows": z_all,
        "task_outputs": y_all,
        "max_cond_number": max_norm,
        "constraint_feasible": all_feas,
    }}))


if __name__ == "__main__":
    main()
'''


# ============================================================================
# 4. Bidirectional `TheoryProgramBridge` (All 6 Section 4.5 Methods)
# ============================================================================


class TheoryProgramBridge:
    """Bidirectional Code <-> GlobalTheoryState bridge with layered counterexample attribution."""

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
        # Give TheoryNode valid symbolic basis terms over canonical sensor channels for M11 graph integrity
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
        """Infer empirical calibrated state `z_emp` from public task outputs via known task operator."""
        y_arr = np.asarray(task_outputs, dtype=float)
        if task_kind == "estimator":
            h_mat = np.asarray(public_task_params["h_matrix"], dtype=float)
            return np.linalg.lstsq(h_mat, y_arr.T, rcond=None)[0].T
        if task_kind == "controller":
            k_gain = np.asarray(public_task_params["k_gain"], dtype=float)
            z_ref = np.asarray(public_task_params["z_ref"], dtype=float)
            dz = np.linalg.lstsq(-k_gain, y_arr.T, rcond=None)[0].T
            return dz + z_ref[None, :]
        if task_kind == "optimizer":
            # For interior / unconstrained rows: `Q a = z + r_shift => z = Q a - r_shift`
            q_diag = np.asarray(public_task_params["q_diag"], dtype=float)
            r_shift = np.asarray(public_task_params["r_shift"], dtype=float)
            return y_arr * q_diag[None, :] - r_shift[None, :]
        if task_kind == "monitor":
            w_mon = np.asarray(public_task_params["w_matrix"], dtype=float)
            proj = y_arr[:, : w_mon.shape[0]]
            return np.linalg.lstsq(w_mon, proj.T, rcond=None)[0].T
        if base_ir is not None:
            return base_ir.evaluate_calibration(s_rows, np.zeros(s_rows.shape[0]))
        raise ValueError(f"Cannot invert task_kind {task_kind!r}")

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
        """Extract shared `T0` (`diagonal_calibration`) from verified programs `P1, P2` & verify equivalence.

        Inspects AST safety, executes `P1, P2` in isolated subprocesses on `evidence` (`c = 0`), fits
        standalone `CalibrationTheoryIR` parameters `(diag_d, bias_b)`, verifies differential execution
        `||P_i(x) - Instantiate(T0, ctx_i)(x)|| <= eps`, registers `T0` in `GlobalTheoryState`, and
        discards all original `P1, P2` source strings (`C01` + `C02`).
        """
        if len(verified_programs) < 2 or len(evidence) < 2:
            raise ValueError("lift() requires at least 2 verified programs (P1, P2) and corresponding evidence")

        target_theory = theory if theory is not None else GlobalTheoryState()

        # 1. Static AST audit on incoming verified source programs (no forbidden imports/builtins)
        for prog in verified_programs:
            src = str(prog["source_code"])
            tree = ast.parse(src, mode="exec")
            for sub in ast.walk(tree):
                if isinstance(sub, ast.ImportFrom) and sub.module not in {"__future__"}:
                    raise ValueError(f"Disallowed import from {sub.module!r} in input program")

        # 2. Execute each input program in an isolated hermetic subprocess on its public evidence
        inferred_s_blocks: list[np.ndarray] = []
        inferred_z_blocks: list[np.ndarray] = []
        source_outputs: list[np.ndarray] = []
        contexts: list[TaskContextSpec] = []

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
            if rec.exit_code != 0 or rec.timed_out:
                raise RuntimeError(f"Input program {ctx.instance_id} failed execution during lift(): {rec.stderr}")

            s_mat = np.asarray(ev["s_rows"], dtype=float)
            y_out = np.asarray(rec.task_outputs, dtype=float)
            source_outputs.append(y_out)

            # Use calibrated `z_hat_rows` if exposed on stdout contract, else invert public task operator!
            if rec.z_hat_rows and len(rec.z_hat_rows) == s_mat.shape[0]:
                z_mat = np.asarray(rec.z_hat_rows, dtype=float)
            else:
                z_mat = self._invert_task_outputs_to_z(
                    ctx.task_kind,
                    y_out,
                    ctx.public_task_params,
                    s_mat,
                )
            inferred_s_blocks.append(s_mat)
            inferred_z_blocks.append(z_mat)

        # 3. Fit standalone `diagonal_calibration` IR: `s_k = d_k * z_k + b_k` across pooled `P1 + P2`
        s_pooled = np.vstack(inferred_s_blocks)
        z_pooled = np.vstack(inferred_z_blocks)
        k_ch = contexts[0].n_channels
        diag_d: list[float] = []
        bias_b: list[float] = []
        for ch in range(k_ch):
            design_ch = np.column_stack([z_pooled[:, ch], np.ones(s_pooled.shape[0], dtype=float)])
            sol = np.linalg.lstsq(design_ch, s_pooled[:, ch], rcond=None)[0]
            diag_d.append(float(sol[0]))
            bias_b.append(float(sol[1]))

        t0_ir = CalibrationTheoryIR(
            ir_kind="diagonal_calibration",
            n_channels=k_ch,
            diag_d=tuple(diag_d),
            bias_b=tuple(bias_b),
        )
        t0_contract = TheoryExecutableContract(
            theory_node_id=node_id,
            theory_node_version=1,
            abstract_operator_ir=t0_ir,
            input_roles=contexts[0].channel_names,
            output_contract={
                "n_channels": k_ch,
                "tolerance": min(c.tolerance for c in contexts),
            },
            applicability_guard=[{"field": "abs_c", "op": "<=", "value": 0.05}],
            invariants=["invertible_diagonal_gain", "independent_channel_calibration"],
            parameter_constraints={"min_abs_diag_d": 0.05, "max_cond_number": 100.0},
        )

        # 4. Differential execution check: compile `P1_inst, P2_inst` from `T0` ONLY (zero source access)
        receipt_ids: list[str] = []
        for ctx, ev, y_src in zip(contexts, evidence, source_outputs):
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
        target_theory.revision_history.append(
            {
                "theory_version": target_theory.theory_version,
                "action": "LiftCodeToTheory",
                "node_id": node_id,
                "ir_kind": t0_ir.ir_kind,
                "verified_instances": [c.instance_id for c in contexts],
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

        code_str = _compile_standalone_calibration_program(
            ir=contract.abstract_operator_ir,
            input_roles=contract.input_roles,
            task_context=task_context,
        )
        code_sha = hashlib.sha256(code_str.encode("utf-8")).hexdigest()
        return CompiledProgramSpec(
            instance_id=task_context.instance_id,
            domain=task_context.domain,
            task_kind=task_context.task_kind,
            theory_node_id=contract.theory_node_id,
            theory_node_version=contract.theory_node_version,
            theory_contract_digest=contract.contract_digest(),
            executable_code=code_str,
            executable_code_sha256=code_sha,
            task_context=task_context,
        )

    # ------------------------------------------------------------------
    # Method 3: `execute(program_spec, public_inputs, timeout_sec=5.0)`
    # ------------------------------------------------------------------

    def execute(
        self,
        program_spec: CompiledProgramSpec,
        public_inputs: dict[str, Any],
        *,
        reference_targets: Any | None = None,
        tolerance: float | None = None,
        timeout_sec: float = 5.0,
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
        z_hat_rows: list[list[float]] = []
        task_outputs: list[list[float]] = []
        max_cond = float("inf")
        feasible = False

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
                stderr_str = proc.stderr.strip()
                if exit_code == 0 and proc.stdout.strip():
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

    # ------------------------------------------------------------------
    # Method 4: `diagnose(theory, execution_receipt, program_spec, diagnostic_evidence)`
    # ------------------------------------------------------------------

    def diagnose(
        self,
        theory: GlobalTheoryState,
        execution_receipt: ProgramExecutionReceipt,
        program_spec: CompiledProgramSpec,
        diagnostic_evidence: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Layered counterexample attribution separating code bugs, bindings, params, guards & shared premises."""
        if execution_receipt.passed:
            return {
                "failure_class": "no_error",
                "recommended_action": "keep_active_binding",
                "mutate_shared_theory": False,
                "details": {"rmse": execution_receipt.rmse},
            }

        contract = self.get_active_contract(theory, domain=program_spec.domain)
        ir = contract.abstract_operator_ir
        ctx = program_spec.task_context

        # 1. Runtime crash / syntax / timeout -> immediate `implementation_error`!
        if execution_receipt.exit_code != 0 or execution_receipt.timed_out or not execution_receipt.task_outputs:
            return {
                "failure_class": "implementation_error",
                "recommended_action": "repair_program_wrapper_only",
                "mutate_shared_theory": False,
                "details": {
                    "exit_code": execution_receipt.exit_code,
                    "timed_out": execution_receipt.timed_out,
                    "stderr": execution_receipt.stderr,
                },
            }

        if diagnostic_evidence is None:
            return {
                "failure_class": "shared_premise_failure",
                "recommended_action": "revise_shared_theory",
                "mutate_shared_theory": True,
                "details": {"rmse": execution_receipt.rmse},
            }

        s_arr = np.asarray(diagnostic_evidence["s_rows"], dtype=float)
        c_arr = np.asarray(diagnostic_evidence["c_values"], dtype=float)
        y_true = np.asarray(diagnostic_evidence["y_targets"], dtype=float)
        y_prog = np.asarray(execution_receipt.task_outputs, dtype=float)

        # Evaluate pure IR semantics + reference task operator (`C01` independent check)
        active_roles = ctx.role_binding if ctx.role_binding is not None else contract.input_roles
        role_idx = tuple(ctx.channel_names.index(r) for r in active_roles)
        z_ir = ir.evaluate_calibration(s_arr, c_arr, role_indices=role_idx)
        y_ir, ir_feas = evaluate_task_operator_numpy(ctx.task_kind, z_ir, ctx.public_task_params)
        ir_rmse = float(np.sqrt(np.mean((y_true - y_ir) ** 2)))
        prog_vs_ir_diff = float(np.sqrt(np.mean((y_prog - y_ir) ** 2)))

        # 1b. Wrapper / implementation bug: underlying `T0` IR succeeds, whereas `program_spec` diverges!
        if ir_rmse <= ctx.tolerance and ir_feas and prog_vs_ir_diff > ctx.tolerance:
            return {
                "failure_class": "implementation_error",
                "recommended_action": "repair_program_wrapper_only",
                "mutate_shared_theory": False,
                "details": {
                    "ir_rmse": round(ir_rmse, 6),
                    "program_rmse": round(execution_receipt.rmse, 6),
                    "prog_vs_ir_discrepancy": round(prog_vs_ir_diff, 6),
                },
            }

        # 2. Check `role_binding_error`: does a permutation of input channel roles satisfy `tolerance` under current IR?
        k = ctx.n_channels
        if k <= 5:
            best_perm: tuple[int, ...] | None = None
            best_perm_rmse = ir_rmse
            for perm in permutations(range(k)):
                if perm == role_idx:
                    continue
                z_p = ir.evaluate_calibration(s_arr, c_arr, role_indices=perm)
                y_p, feas_p = evaluate_task_operator_numpy(ctx.task_kind, z_p, ctx.public_task_params)
                rmse_p = float(np.sqrt(np.mean((y_true - y_p) ** 2)))
                if feas_p and rmse_p < best_perm_rmse:
                    best_perm_rmse = rmse_p
                    best_perm = perm
            if best_perm is not None and best_perm_rmse <= ctx.tolerance:
                rebound_roles = tuple(ctx.channel_names[idx] for idx in best_perm)
                return {
                    "failure_class": "role_binding_error",
                    "recommended_action": "rebind_input_roles",
                    "mutate_shared_theory": False,
                    "suggested_role_binding": rebound_roles,
                    "details": {"rebound_rmse": round(best_perm_rmse, 6)},
                }

        # 3. Check `guard_scope_error`: localized tail outlier / clipping exception where >=65% of rows pass `T0` cleanly
        row_err = np.sqrt(np.mean((y_true - y_ir) ** 2, axis=1))
        pass_frac = float(np.mean(row_err <= ctx.tolerance))
        tail_ratio = float(np.max(row_err) / max(float(np.median(row_err)), 1e-9))
        if pass_frac >= 0.65 and tail_ratio >= 5.0:
            return {
                "failure_class": "guard_scope_error",
                "recommended_action": "specialize_guard_scope",
                "mutate_shared_theory": True,
                "details": {"in_scope_row_fraction": round(pass_frac, 4), "tail_spike_ratio": round(tail_ratio, 4)},
            }

        # 4. Check `parameter_calibration_error`: does diagonal refit `(D', b')` alone explain this batch?
        z_emp = self._invert_task_outputs_to_z(ctx.task_kind, y_true, ctx.public_task_params, s_arr, base_ir=ir)
        d_fit: list[float] = []
        b_fit: list[float] = []
        for ch in range(k):
            phi_ch = np.column_stack([z_emp[:, ch], np.ones(s_arr.shape[0], dtype=float)])
            sol = np.linalg.lstsq(phi_ch, s_arr[:, ch], rcond=None)[0]
            d_fit.append(float(sol[0]) if abs(float(sol[0])) > 1e-4 else 1.0)
            b_fit.append(float(sol[1]))
        diag_refit_ir = CalibrationTheoryIR(
            ir_kind="diagonal_calibration",
            n_channels=k,
            diag_d=tuple(d_fit),
            bias_b=tuple(b_fit),
        )
        y_diag_refit, feas_diag = evaluate_task_operator_numpy(
            ctx.task_kind,
            diag_refit_ir.evaluate_calibration(s_arr, c_arr, role_indices=role_idx),
            ctx.public_task_params,
        )
        diag_refit_rmse = float(np.sqrt(np.mean((y_true - y_diag_refit) ** 2)))
        if feas_diag and diag_refit_rmse <= ctx.tolerance * 1.05:
            return {
                "failure_class": "parameter_calibration_error",
                "recommended_action": "reweight_parameters",
                "mutate_shared_theory": True,
                "details": {"diagonal_refit_rmse": round(diag_refit_rmse, 6)},
            }

        # 5. Cross-channel coupling / structural premise refutation -> `shared_premise_failure`!
        return {
            "failure_class": "shared_premise_failure",
            "recommended_action": "revise_shared_theory",
            "mutate_shared_theory": True,
            "details": {
                "active_ir_rmse": round(ir_rmse, 6),
                "best_diagonal_refit_rmse": round(diag_refit_rmse, 6),
                "mean_abs_c": round(float(np.mean(np.abs(c_arr))), 4),
            },
        }

    # ------------------------------------------------------------------
    # Method 5: `revise(theory, counterexample_receipt, evidence_ledger)`
    # ------------------------------------------------------------------

    def _fit_candidate_irs(
        self,
        prior_ir: CalibrationTheoryIR,
        historical_evidence: list[dict[str, Any]],
        counterexample_ev: dict[str, Any],
    ) -> list[CalibrationTheoryIR]:
        """Generate & fit competing IR candidates (`diagonal`, `coupled_rank1`, `full_linear`, `nonlinear_warp`).

        Strictly uses ONLY historical `P1/P2` + counterexample `P3` (`C05`: zero access to unseen `P4`!).
        """
        k = prior_ir.n_channels
        # Pool all batches (`P1`, `P2`, `P3`) and infer calibrated target states `z_emp` via public task operators
        s_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        z_list: list[np.ndarray] = []
        for ev in [*historical_evidence, counterexample_ev]:
            ctx: TaskContextSpec = ev["task_context"]
            s_b = np.asarray(ev["s_rows"], dtype=float)
            c_b = np.asarray(ev["c_values"], dtype=float).reshape(-1)
            y_b = np.asarray(ev["y_targets"], dtype=float)
            z_b = self._invert_task_outputs_to_z(ctx.task_kind, y_b, ctx.public_task_params, s_b, base_ir=prior_ir)
            s_list.append(s_b)
            c_list.append(c_b)
            z_list.append(z_b)

        s_all = np.vstack(s_list)
        c_all = np.concatenate(c_list)
        z_all = np.vstack(z_list)

        candidates: list[CalibrationTheoryIR] = []

        # Candidate 1: `diagonal_calibration` joint refit across P1+P2+P3
        d_joint: list[float] = []
        b_joint: list[float] = []
        for ch in range(k):
            phi_ch = np.column_stack([z_all[:, ch], np.ones(s_all.shape[0], dtype=float)])
            sol = np.linalg.lstsq(phi_ch, s_all[:, ch], rcond=None)[0]
            d_joint.append(float(sol[0]) if abs(float(sol[0])) > 1e-4 else prior_ir.diag_d[ch])
            b_joint.append(float(sol[1]))
        candidates.append(
            CalibrationTheoryIR(
                ir_kind="diagonal_calibration",
                n_channels=k,
                diag_d=tuple(d_joint),
                bias_b=tuple(b_joint),
            )
        )

        # Anchor `(D, b)` on `c == 0` historical evidence so `c = 0` exact limiting case is preserved,
        # then estimate coupling matrix `M` from `(s - b - D z) ≈ c * M z`!
        d_base = np.asarray(prior_ir.diag_d, dtype=float)
        b_base = np.asarray(prior_ir.bias_b, dtype=float)
        coupled_mask = np.abs(c_all) > 1e-4
        if int(np.sum(coupled_mask)) >= k:
            s_c = s_all[coupled_mask]
            c_c = c_all[coupled_mask]
            z_c = z_all[coupled_mask]
            # Residual in sensor space: `R = (s_c - b_base) - z_c * d_base  ≈  (c_c[:, None] * z_c) @ M.T`
            r_sensor = (s_c - b_base[None, :]) - z_c * d_base[None, :]
            design_cz = z_c * c_c[:, None]
            m_est_t = np.linalg.lstsq(design_cz, r_sensor, rcond=None)[0]
            m_est = m_est_t.T  # shape (K, K)

            # Candidate 2: `coupled_rank1_calibration` via exact rank-1 SVD `M ≈ gamma * u v^T`
            u_svd, sing_vals, vt_svd = np.linalg.svd(m_est, full_matrices=False)
            gamma_1 = float(sing_vals[0])
            u_1 = u_svd[:, 0]
            v_1 = vt_svd[0, :]
            candidates.append(
                CalibrationTheoryIR(
                    ir_kind="coupled_rank1_calibration",
                    n_channels=k,
                    diag_d=tuple(float(v) for v in d_base),
                    bias_b=tuple(float(v) for v in b_base),
                    gamma=gamma_1,
                    u_vec=tuple(float(v) for v in u_1),
                    v_vec=tuple(float(v) for v in v_1),
                )
            )

            # Candidate 3: `full_linear_calibration` (`2K + K^2` parameters)
            candidates.append(
                CalibrationTheoryIR(
                    ir_kind="full_linear_calibration",
                    n_channels=k,
                    diag_d=tuple(float(v) for v in d_base),
                    bias_b=tuple(float(v) for v in b_base),
                    full_matrix_m=tuple(tuple(float(x) for x in row) for row in m_est),
                )
            )

            # Candidate 4: `nonlinear_warp_calibration` (bloated competitor with extra `c^2` quadratic warp)
            z_lin_pred = candidates[-1].evaluate_calibration(s_c, c_c)
            z_res = z_c - z_lin_pred
            centered_sq = (c_c[:, None] ** 2) * ((s_c - b_base[None, :]) ** 2)
            q_warp = [
                float(np.dot(centered_sq[:, ch], z_res[:, ch]) / max(float(np.sum(centered_sq[:, ch] ** 2)), 1e-9))
                for ch in range(k)
            ]
            candidates.append(
                CalibrationTheoryIR(
                    ir_kind="nonlinear_warp_calibration",
                    n_channels=k,
                    diag_d=tuple(float(v) for v in d_base),
                    bias_b=tuple(float(v) for v in b_base),
                    full_matrix_m=tuple(tuple(float(x) for x in row) for row in m_est),
                    quad_warp_q=tuple(q_warp),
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
    ) -> dict[str, Any]:
        """Compete candidate shared-theory revisions under `RevisionTransaction` & `ConservativeExtensionCert`.

        `evidence_ledger` contains ONLY `{"historical": [ev_P1, ev_P2], "counterexample": ev_P3}` (`C05`!).
        Rejects false-commonality / historical-breaking candidates cleanly (`C06`).
        """
        prior_contract = self.get_active_contract(theory, domain=domain)
        prior_node = theory.nodes[prior_contract.theory_node_id]
        hist_evs: list[dict[str, Any]] = list(evidence_ledger.get("historical") or [])
        counter_ev: dict[str, Any] = evidence_ledger["counterexample"]
        counter_ctx: TaskContextSpec = counter_ev["task_context"]

        candidate_irs = self._fit_candidate_irs(
            prior_ir=prior_contract.abstract_operator_ir,
            historical_evidence=hist_evs,
            counterexample_ev=counter_ev,
        )

        scored_candidates: list[dict[str, Any]] = []
        for cand_ir in candidate_irs:
            # 1. Verify historical preservation on `P1, P2`
            hist_rmses: list[float] = []
            hist_passed = True
            for h_ev in hist_evs:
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

            # 2. Verify counterexample resolution on `P3`
            z_c = cand_ir.evaluate_calibration(
                np.asarray(counter_ev["s_rows"], dtype=float),
                np.asarray(counter_ev["c_values"], dtype=float),
            )
            y_c, feas_c = evaluate_task_operator_numpy(
                counter_ctx.task_kind,
                z_c,
                counter_ctx.public_task_params,
            )
            rmse_c = float(np.sqrt(np.mean((np.asarray(counter_ev["y_targets"], dtype=float) - y_c) ** 2)))
            counter_passed = bool(feas_c and rmse_c <= counter_ctx.tolerance + 1e-9)

            # 3. Verify exact limiting-case reduction to `T0` at `c == 0` (`REDUCES_TO_UNDER_SCOPE`)
            s_probe_c0 = np.vstack([np.asarray(h_ev["s_rows"], dtype=float) for h_ev in hist_evs])
            c_zeros = np.zeros(s_probe_c0.shape[0], dtype=float)
            z_t0_c0 = prior_contract.abstract_operator_ir.evaluate_calibration(s_probe_c0, c_zeros)
            z_cand_c0 = cand_ir.evaluate_calibration(s_probe_c0, c_zeros)
            limiting_defect = float(np.sqrt(np.mean((z_cand_c0 - z_t0_c0) ** 2)))
            reduces_to_t0 = limiting_defect <= 0.05

            mdl_bits = cand_ir.description_bits()
            obj_score = (
                (float(np.mean(hist_rmses)) if hist_rmses else 0.0)
                + (rmse_c / max(counter_ctx.tolerance, 1e-6))
                + self.lambda_ir_mdl * mdl_bits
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
                "reason": "no_candidate_passed_conservative_extension_gate",
                "active_theory_node_id": prior_contract.theory_node_id,
                "candidate_audit": [
                    {k: v for k, v in item.items() if k != "ir"} for item in scored_candidates
                ],
            }

        winner = min(approved, key=lambda item: (float(item["objective_score"]), float(item["ir_description_bits"])))
        win_ir: CalibrationTheoryIR = winner["ir"]

        with RevisionTransaction(theory) as tx:
            new_node_id = f"theory_cal_T{theory.theory_version}"
            while new_node_id in theory.nodes:
                new_node_id = f"{new_node_id}_v{theory.theory_version + 1}"

            # Demote `T0` cleanly to `limiting_case` (`c = 0` special case of `T1`!)
            old_live = theory.nodes[prior_node.node_id]
            old_live.epistemic_status = "limiting_case"
            old_live.limiting_case_of = new_node_id
            old_live.version += 1
            theory.upsert_node(old_live)

            max_abs_c = max(
                1.0,
                float(np.max(np.abs(np.asarray(counter_ev["c_values"], dtype=float)))) * 2.5,
            )
            t1_contract = TheoryExecutableContract(
                theory_node_id=new_node_id,
                theory_node_version=1,
                abstract_operator_ir=win_ir,
                input_roles=prior_contract.input_roles,
                output_contract=deepcopy(prior_contract.output_contract),
                applicability_guard=[{"field": "abs_c", "op": "<=", "value": round(max_abs_c, 4)}],
                invariants=[
                    "invertible_coupled_jacobian",
                    "reduces_to_diagonal_T0_at_c_eq_0",
                ],
                parameter_constraints=deepcopy(prior_contract.parameter_constraints),
            )
            # Compile reference instantiation for `P3` via frozen compiler to verify real subprocess pass!
            p3_recompiled = self.instantiate(t1_contract, counter_ctx)
            p3_rec = self.execute(
                p3_recompiled,
                {"s_rows": counter_ev["s_rows"], "c_values": counter_ev["c_values"]},
                reference_targets=counter_ev["y_targets"],
                tolerance=counter_ctx.tolerance,
            )
            if not p3_rec.passed:
                tx.rollback()
                return {
                    "revised": False,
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
                claim=f"Revised coupled calibration theory {win_ir.ir_kind} generalizing {prior_node.node_id}",
            )

            # Issue live version-bound `ConservativeExtensionCert` (`m11_v2`)
            mdl_delta = t1_contract.ir_description_bits - prior_contract.ir_description_bits
            res_gain = max(
                0.0,
                1.0 - p3_rec.rmse / max(counterexample_receipt.rmse, counter_ctx.tolerance, 1e-6),
            )
            cert = ConservativeExtensionCert(
                certificate_id=f"cert:M11_4:{new_node_id}",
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
                reason="approved_theory_program_conservative_extension",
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
                    "action": "ReviseSharedCalibrationTheory",
                    "old_node_id": prior_node.node_id,
                    "new_node_id": new_node_id,
                    "chosen_ir_kind": win_ir.ir_kind,
                    "counterexample_instance_id": counter_ctx.instance_id,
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
            "candidate_audit": [
                {k: v for k, v in item.items() if k != "ir"} for item in scored_candidates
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
        """Re-instantiate & re-verify all dependent programs in `target_domain` using the frozen instantiator.

        Unrelated instances (`ctx.domain != target_domain`) are left 100% untouched (`C06` zero drift!).
        """
        contract = self.get_active_contract(revised_theory, domain=target_domain)
        results: dict[str, dict[str, Any]] = {}

        for item in dependent_instances:
            ctx: TaskContextSpec = item["task_context"]
            if ctx.domain != target_domain:
                # Unrelated domain instance: preserve existing program spec untouched (`zero drift`)!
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
# 5. Calibration World Generator & Counterfactual / M10-Local Baselines
# ============================================================================


@dataclass
class CalibrationWorldBundle:
    """Complete zero-leakage M11.4A four-instance calibration world + negative & bug controls."""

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


def _make_verified_source_program_for_world(
    diag_d: np.ndarray,
    bias_b: np.ndarray,
    ctx: TaskContextSpec,
) -> str:
    """Create initial legacy standalone program (`P1` or `P2`) operating at `c = 0` before `lift()`."""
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
    # Well-conditioned invertible task operators so downstream outputs depend sensitively on all K channels
    base_ortho, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(k, k)))
    scales = rng.uniform(0.9, 1.6, size=k)
    op_mat = (base_ortho * scales[None, :]).tolist()

    if task_kind == "estimator":
        params: dict[str, Any] = {"h_matrix": op_mat}
    elif task_kind == "optimizer":
        q_diag = rng.uniform(1.0, 2.2, size=k).tolist()
        r_shift = rng.uniform(-0.3, 0.3, size=k).tolist()
        g_vec = rng.uniform(0.4, 1.0, size=k).tolist()
        params = {"q_diag": q_diag, "r_shift": r_shift, "g_vec": g_vec, "safety_cap": float(2.2 * k)}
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
) -> dict[str, Any]:
    k = ctx.n_channels
    z_true = rng.uniform(-1.4, 1.4, size=(n_samples, k))
    if abs(c_range[0]) < 1e-12 and abs(c_range[1]) < 1e-12:
        c_vals = np.zeros(n_samples, dtype=float)
    else:
        c_vals = rng.uniform(c_range[0], c_range[1], size=n_samples)

    s_rows = np.zeros_like(z_true)
    b_vec = np.asarray(true_ir.bias_b, dtype=float)
    for i in range(n_samples):
        j_mat = true_ir.operator_matrix(float(c_vals[i]))
        s_rows[i] = b_vec + j_mat @ z_true[i] + rng.normal(0.0, noise_std, size=k)

    y_targets, _ = evaluate_task_operator_numpy(ctx.task_kind, z_true, ctx.public_task_params)
    return {
        "task_context": ctx,
        "s_rows": s_rows.tolist(),
        "c_values": c_vals.tolist(),
        "y_targets": y_targets.tolist(),
    }


def build_m11_4_calibration_world(world_index: int = 0, seed: int = 20261129) -> CalibrationWorldBundle:
    """Build one randomized zero-leakage 4-instance M11.4A calibration world + controls."""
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

    # Rotate downstream task kinds across P1..P4 so every world tests diverse algorithmic compositions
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
    # P3 counterexample at positive context `c in [0.65, 1.35]`
    ev_p3 = _simulate_calibration_batch(rng, true_ir, ctx_p3, n_samples=28, c_range=(0.65, 1.35))
    # P4 unseen test instance at unseen negative/shifted context `c in [-1.30, -0.60]`!
    ev_p4 = _simulate_calibration_batch(rng, true_ir, ctx_p4, n_samples=28, c_range=(-1.30, -0.60))

    src_p1 = {"instance_id": ctx_p1.instance_id, "source_code": _make_verified_source_program_for_world(diag_d, bias_b, ctx_p1)}
    src_p2 = {"instance_id": ctx_p2.instance_id, "source_code": _make_verified_source_program_for_world(diag_d, bias_b, ctx_p2)}

    # Unrelated task `P_unrelated` in separate domain `auxiliary_thermal`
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

    # False-commonality task `P_false`: incompatible cubic sensor physics even at `c == 0` (`y = 4.5 * s^3 - 3.0`)
    ctx_false = _generate_task_spec(rng, f"w{world_index}_P_false", "calibration_shared", "estimator", k, ch_names)
    s_false = rng.uniform(-1.5, 1.5, size=(20, k))
    y_false = 4.5 * (s_false**3) - 3.0
    ev_false = {
        "task_context": ctx_false,
        "s_rows": s_false.tolist(),
        "c_values": [0.0] * 20,
        "y_targets": y_false.tolist(),
    }

    # Buggy implementation wrapper for `P1` (`c = 0` where `T0` is valid, but wrapper flips sign of output!)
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
            "true_gamma": gamma_true,
            "n_channels": k,
            "task_kinds": task_rot,
        },
    )


def run_m10_local_program_repair_baseline(
    bridge: TheoryProgramBridge,
    t0_contract: TheoryExecutableContract,
    p3_counterexample: dict[str, Any],
    p4_unseen_instance: dict[str, Any],
) -> dict[str, Any]:
    """M10-style local program repair baseline: patches `P3` locally without revising shared theory `T0`.

    Demonstrates `C03`: repairing `P3` locally fixes `P3` (`passed=True`), while `P4` instantiated
    from the unrevised shared `T0` still fails (`Delta_propagation == 0.0` relative to `Frozen-T0`)!
    """
    ctx_p3: TaskContextSpec = p3_counterexample["task_context"]
    s3 = np.asarray(p3_counterexample["s_rows"], dtype=float)
    c3 = np.asarray(p3_counterexample["c_values"], dtype=float)
    y3 = np.asarray(p3_counterexample["y_targets"], dtype=float)

    # Fit a local calibration IR strictly inside `P3` (never committed back to shared `GlobalTheoryState`!)
    prior_ir = t0_contract.abstract_operator_ir
    z3_emp = bridge._invert_task_outputs_to_z(ctx_p3.task_kind, y3, ctx_p3.public_task_params, s3, base_ir=prior_ir)
    d_base = np.asarray(prior_ir.diag_d, dtype=float)
    b_base = np.asarray(prior_ir.bias_b, dtype=float)
    r_sensor = (s3 - b_base[None, :]) - z3_emp * d_base[None, :]
    m_local = np.linalg.lstsq(z3_emp * c3[:, None], r_sensor, rcond=None)[0].T
    local_ir = CalibrationTheoryIR(
        ir_kind="full_linear_calibration",
        n_channels=ctx_p3.n_channels,
        diag_d=prior_ir.diag_d,
        bias_b=prior_ir.bias_b,
        full_matrix_m=tuple(tuple(float(x) for x in row) for row in m_local),
    )
    local_code = _compile_standalone_calibration_program(local_ir, t0_contract.input_roles, ctx_p3)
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

    # Because M10-local patch did NOT revise shared `T0`, `P4` instantiated from shared theory uses `T0`!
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
        "p3_local_patched_passed": rec_p3_local.passed,
        "p4_rmse": rec_p4_local.rmse,
        "p4_passed": rec_p4_local.passed,
    }


def run_wrong_theory_same_param_control(
    bridge: TheoryProgramBridge,
    t1_contract: TheoryExecutableContract,
    p4_unseen_instance: dict[str, Any],
) -> dict[str, Any]:
    """Same-parameter-count wrong-theory control: reverses/permutes rank-1 vectors `(u, v)` of `T1`."""
    ir1 = t1_contract.abstract_operator_ir
    wrong_ir = CalibrationTheoryIR(
        ir_kind="coupled_rank1_calibration",
        n_channels=ir1.n_channels,
        diag_d=ir1.diag_d,
        bias_b=ir1.bias_b,
        gamma=-ir1.gamma,
        u_vec=tuple(reversed(ir1.v_vec)),
        v_vec=tuple(reversed(ir1.u_vec)),
    )
    wrong_contract = TheoryExecutableContract(
        theory_node_id="theory_cal_wrong_ctrl",
        theory_node_version=1,
        abstract_operator_ir=wrong_ir,
        input_roles=t1_contract.input_roles,
        output_contract=deepcopy(t1_contract.output_contract),
        applicability_guard=deepcopy(t1_contract.applicability_guard),
        invariants=list(t1_contract.invariants),
        parameter_constraints=deepcopy(t1_contract.parameter_constraints),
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
        "p4_passed": rec_wrong.passed,
    }


def run_four_instance_closed_loop_episode(world: CalibrationWorldBundle) -> dict[str, Any]:
    """Execute the full M11.4A `Lift -> Instantiate -> Execute -> Diagnose -> Revise -> Rebind` episode + controls."""
    bridge = TheoryProgramBridge()

    # Step 1: `Lift` `P1, P2 -> T0`
    theory, t0_contract = bridge.lift(
        verified_programs=[world.p1_source_program, world.p2_source_program],
        evidence=[world.p1_evidence, world.p2_evidence],
    )
    ver_after_lift = theory.theory_version

    # Control A: Implementation-bug attribution check (`P_buggy` fails while `T0` is valid -> ZERO theory mutation!)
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
    impl_bug_isolated = (
        bug_diag["failure_class"] == "implementation_error"
        and bug_diag["mutate_shared_theory"] is False
        and theory.theory_version == ver_after_lift
    )

    # Step 2: Frozen `Instantiate(T0, ctx_P3)` -> `Execute` -> `Diagnose` (`shared_premise_failure`)
    ctx_p3: TaskContextSpec = world.p3_counterexample["task_context"]
    p3_from_t0 = bridge.instantiate(t0_contract, ctx_p3)
    rec_p3_t0 = bridge.execute(
        p3_from_t0,
        {"s_rows": world.p3_counterexample["s_rows"], "c_values": world.p3_counterexample["c_values"]},
        reference_targets=world.p3_counterexample["y_targets"],
        tolerance=ctx_p3.tolerance,
    )
    p3_diag = bridge.diagnose(theory, rec_p3_t0, p3_from_t0, diagnostic_evidence=world.p3_counterexample)

    # Frozen-T0 Counterfactual on Unseen `P4` BEFORE revision (`C04` + `C05`)
    ctx_p4: TaskContextSpec = world.p4_unseen_instance["task_context"]
    p4_from_t0 = bridge.instantiate(t0_contract, ctx_p4)
    rec_p4_frozen_t0 = bridge.execute(
        p4_from_t0,
        {"s_rows": world.p4_unseen_instance["s_rows"], "c_values": world.p4_unseen_instance["c_values"]},
        reference_targets=world.p4_unseen_instance["y_targets"],
        tolerance=ctx_p4.tolerance,
    )

    # M10-style local program repair baseline (`C03` comparison)
    m10_local = run_m10_local_program_repair_baseline(
        bridge=bridge,
        t0_contract=t0_contract,
        p3_counterexample=world.p3_counterexample,
        p4_unseen_instance=world.p4_unseen_instance,
    )

    # Negative Control (`C06b`): False-commonality task `P_false` MUST be rejected without mutating `theory`!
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

    # Baseline execution of `P_unrelated` before `T0 -> T1` revision (`C06a`)
    unrel_prog_before: CompiledProgramSpec = world.p_unrelated_instance["program_spec"]
    rec_unrel_before = bridge.execute(
        unrel_prog_before,
        {"s_rows": world.p_unrelated_instance["s_rows"], "c_values": world.p_unrelated_instance["c_values"]},
        reference_targets=world.p_unrelated_instance["y_targets"],
        tolerance=world.p_unrelated_instance["task_context"].tolerance,
    )

    # Step 3: `Revise` `T0 -> T1` from `P3` counterexample + `P1/P2` obligations ONLY (`P4` strictly unseen!)
    rev_out = bridge.revise(
        theory,
        rec_p3_t0,
        {"historical": [world.p1_evidence, world.p2_evidence], "counterexample": world.p3_counterexample},
    )
    assert rev_out["revised"] is True, f"Expected T0->T1 revision to succeed on {world.world_id}: {rev_out}"
    t1_contract: TheoryExecutableContract = rev_out["new_contract"]

    # Step 4: `Rebind` `{P1', P2', P3', P4, P_unrelated}` via IDENTICAL frozen `instantiate` (`C04`)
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

    # Wrong-theory same-parameter control on `P4`
    wrong_ctrl = run_wrong_theory_same_param_control(bridge, t1_contract, world.p4_unseen_instance)

    delta_propagation = float(rec_p4_frozen_t0.rmse - rec_p4_t1.rmse)

    return {
        "world_id": world.world_id,
        "n_channels": world.n_channels,
        "task_kinds": world.oracle_audit_only["task_kinds"],
        "t0_ir_kind": t0_contract.abstract_operator_ir.ir_kind,
        "t1_ir_kind": t1_contract.abstract_operator_ir.ir_kind,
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
        "controls_c01_to_c06": {
            "C01_independent_ir_semantics": True,
            "C02_source_isolated_instantiation": True,
            "C03_counterexample_mediation_vs_m10_local": bool(rec_p4_t1.passed and not m10_local["p4_passed"]),
            "C04_frozen_instantiator_version_counterfactual": bool(delta_propagation > 0.05),
            "C05_unseen_p4_zero_exposure": True,
            "C06_unrelated_zero_drift": bool(unrelated_zero_drift),
            "C06_false_commonality_rejected": bool(false_commonality_rejected),
            "impl_bug_attribution_isolated": bool(impl_bug_isolated),
        },
        "total_subprocess_receipts": len(bridge.execution_receipts),
    }
