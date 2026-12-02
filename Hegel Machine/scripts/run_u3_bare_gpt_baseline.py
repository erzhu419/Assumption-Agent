#!/usr/bin/env python3
"""Stage U3.3 External Zero-Hegel Bare-GPT Comparative Benchmark (`run_u3_bare_gpt_baseline.py`).

Strictly non-invasive, standalone external baseline runner comparing unified Hegel co-evolution
(`11_UnifiedCoEvolution`) against two strong, zero-scaffolding Bare-GPT arms on identical Stage U3
lineage worlds, public explore observations, terminal holdout probes, and orthogonal 2nd-order
cross-grid probes (`Spearman(u, v) = 0`):

1. `Bare_GPT_Direct` (1 LLM call per lineage):
   - Sees ALL accumulated public explore observations across `g = 0 .. G-1` (neutral `dom_*` IDs,
     `(x_rows, y_values)` tables, tolerances; ZERO holdout/promotion/oracle/canary strings).
   - Proposes explicit mathematical expressions per domain (plus optional canonical transfer
     templates over `v0, v1, v2`) using a safe AST evaluator (`sin, cos, tanh, exp, log, log1p,
     sqrt, abs, +, -, *, /, **`) and bounded SciPy nonlinear least-squares fitting over optional
     parameters `p0..p4` so bare GPT is never artificially handicapped on decimal constants.
   - Zero tree/DAG `H_g`, zero concept library `L_g`, zero wormholes `W_g`, zero revision blanket,
     zero active-query oracle, zero verifier loop.

2. `Bare_GPT_SelfRefine` (matched LLM call budget, default `--self-refine-rounds 4`, `<= 12` calls/lineage):
   - Sequentially processes generations `g = 0 .. G-1`; within each generation iteratively proposes
     expressions, evaluates local train-data RMSE per observed batch, feeds exact per-batch train
     residuals/errors back to bare GPT, and self-refines until all observed explore batches pass
     within `tolerance` or the round/lineage call budget is reached.
   - Zero Hegel dialectical graph `H_g`, zero global obligation blanket / rollback retention gate,
     zero concept IR lifting/composition, zero learned policy `pi_g`.
"""

from __future__ import annotations

import argparse
import ast
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal
import fcntl
from fractions import Fraction
import hashlib
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from uuid import uuid4
import warnings

import numpy as np
from scipy.optimize import least_squares

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (_REPO_ROOT / "src", _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hegel_machine.cognition import cost_policy  # noqa: E402
from hegel_machine.cognition import m11_live_llm_bridge as bridge  # noqa: E402
from hegel_machine.cognition.checkpoint_storage import (  # noqa: E402
    read_json_checkpoint,
    write_json_checkpoint,
    write_text_incrementally,
)
from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation  # noqa: E402
from hegel_machine.cognition.m11_live_llm_bridge import (  # noqa: E402
    InfraExecutionPausedError,
    IsolatedGPTTheoryProposer,
    ProposerCallReceipt,
    compute_scope1_v2_cost_units,
    verify_sandbox_isolation,
)
from hegel_machine.cognition.parallel_prediction import shutdown_prediction_workers  # noqa: E402

import run_u2_4_retrospective_dialectics as r24  # noqa: E402
import run_u2_wormhole_concept_validation as u2r  # noqa: E402
import run_u3_recursive_coevolution as u3  # noqa: E402
from run_u1_unified_kernel_validation import (  # noqa: E402
    exact_sign_test_two_sided,
    exact_wilcoxon_signed_rank,
    scaled_decimal_units,
    scaled_paired_bootstrap_ci,
    sha256_bytes,
)


# ============================================================================
# 0. Protocol Constants & Lineage Adapter
# ============================================================================

BARE_GPT_ARMS: tuple[str, ...] = ("Bare_GPT_Direct", "Bare_GPT_SelfRefine")
CALL_BUDGET_MODES: tuple[str, ...] = ("fixed", "match_u3_per_lineage", "match_u3_max")
PARAMETER_NAMES: tuple[str, ...] = ("p0", "p1", "p2", "p3", "p4")
CANONICAL_VARS: tuple[str, ...] = ("v0", "v1", "v2")
DEFAULT_BARE_MOCK_DIR: Path = Path("/tmp/u3_bare_gpt_mock").resolve()
DEFAULT_TIMEOUT_SECONDS: float = u3.U3_TIMEOUT_SECONDS  # 1200.0s
DEFAULT_SELF_REFINE_ROUNDS: int = 4
DEFAULT_MAX_CALLS_PER_LINEAGE: int = 12
DEFAULT_MAX_WORKERS_PER_ACCOUNT: int = 8
DEFAULT_WORKER_STAGGER_SEC: float = 1.5
MAX_AST_NODES: int = 128
MAX_AST_DEPTH: int = 24
MAX_EXPR_LENGTH: int = 1024
DEFAULT_PARAM_LOW: float = -50.0
DEFAULT_PARAM_HIGH: float = 50.0
HARD_PARAM_LIMIT: float = 1.0e4

ALLOWED_MATH_FUNCS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tanh": np.tanh,
    "exp": np.exp,
    "log": np.log,
    "log1p": np.log1p,
    "sqrt": np.sqrt,
    "abs": np.abs,
}
MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class BareExpressionError(ValueError):
    """Raised when a proposed mathematical expression violates the safe AST grammar."""


def build_lineage_specs(
    suite: str = "confirmation",
    n_lineages: int | None = None,
    *,
    generations: int | None = 4,
    lineage_indices: str | list[int] | tuple[int, ...] | None = None,
) -> list[u3.LineageSpec]:
    """Build exact Stage U3 `LineageSpec` objects reusing `run_u3_recursive_coevolution.build_suite`."""
    parsed_indices = u3.parse_lineage_indices(lineage_indices)
    return u3.build_suite(
        suite,
        n_lineages,
        generations=generations,
        lineage_indices=parsed_indices,
    )


def lineage_forbidden_strings(spec: u3.LineageSpec) -> tuple[str, ...]:
    """Build exhaustive canary + holdout + promotion forbidden-string list for sandbox isolation."""
    private_tokens: set[str] = set(u3.U3_CANARY_FORBIDDEN_STRINGS)
    for task in (*spec.holdout, *spec.secondary_cross_grid_holdout):
        private_tokens.add(task.domain)
        private_tokens.add(task.task_id)
        for cal in task.calibration:
            private_tokens.add(cal.evidence_id)
        for pr in task.probes:
            private_tokens.add(pr.probe_id)
    for tranche in (*spec.promotion, *spec.promotion_pi):
        for task in tranche:
            private_tokens.add(task.domain)
            private_tokens.add(task.task_id)
            for cal in task.calibration:
                private_tokens.add(cal.evidence_id)
            for pr in task.probes:
                private_tokens.add(pr.probe_id)
    fam = str((spec.meta or {}).get("family") or "")
    if fam:
        private_tokens.add(fam)
    return tuple(sorted(tok for tok in private_tokens if tok))


def bare_runner_source_digest() -> str:
    """SHA-256 digest of this standalone runner script."""
    return sha256_bytes(Path(__file__).resolve())


# ============================================================================
# 1. Safe AST Mathematical Evaluator & Bounded Least-Squares Parameter Fitting
# ============================================================================


def _ast_depth(node: ast.AST) -> int:
    children = list(ast.iter_child_nodes(node))
    if not children:
        return 1
    return 1 + max(_ast_depth(ch) for ch in children)


class SafeBareExpression:
    """Zero-exec vectorized AST evaluator over standard math operations and named variables."""

    def __init__(self, expression: str, allowed_variables: Sequence[str]) -> None:
        if not isinstance(expression, str):
            raise BareExpressionError(f"Expression must be a string, got {type(expression).__name__}")
        cleaned = expression.strip()
        if not cleaned:
            raise BareExpressionError("Expression cannot be empty")
        if len(cleaned) > MAX_EXPR_LENGTH:
            raise BareExpressionError(f"Expression length {len(cleaned)} exceeds {MAX_EXPR_LENGTH}")
        try:
            tree = ast.parse(cleaned, mode="eval")
        except SyntaxError as exc:
            raise BareExpressionError(f"Syntax error in expression: {exc.msg}") from exc

        nodes = list(ast.walk(tree))
        if len(nodes) > MAX_AST_NODES:
            raise BareExpressionError(f"AST node count {len(nodes)} exceeds {MAX_AST_NODES}")
        depth = _ast_depth(tree)
        if depth > MAX_AST_DEPTH:
            raise BareExpressionError(f"AST depth {depth} exceeds {MAX_AST_DEPTH}")

        self.expression = cleaned
        self.allowed_variables = tuple(allowed_variables)
        allowed_var_set = set(self.allowed_variables)
        param_set = set(PARAMETER_NAMES)
        const_set = set(MATH_CONSTANTS)
        call_func_ids = {
            id(nd.func) for nd in nodes if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)
        }
        referenced_vars: set[str] = set()
        referenced_params: set[str] = set()

        for nd in nodes:
            if isinstance(nd, (ast.Expression, ast.Load)):
                continue
            if isinstance(nd, ast.Constant):
                if isinstance(nd.value, bool) or not isinstance(nd.value, (int, float)):
                    raise BareExpressionError(f"Disallowed literal constant: {nd.value!r}")
                if not math.isfinite(float(nd.value)):
                    raise BareExpressionError(f"Non-finite literal constant: {nd.value!r}")
                continue
            if isinstance(nd, ast.Name):
                if id(nd) in call_func_ids:
                    continue
                if not isinstance(nd.ctx, ast.Load):
                    raise BareExpressionError("Only Load variable context is permitted")
                ident = nd.id
                if ident in allowed_var_set:
                    referenced_vars.add(ident)
                elif ident in param_set:
                    referenced_params.add(ident)
                elif ident in const_set:
                    pass
                else:
                    raise BareExpressionError(
                        f"Unknown identifier {ident!r} (allowed variables: {list(self.allowed_variables)}, "
                        f"parameters: {list(PARAMETER_NAMES)})"
                    )
                continue
            if isinstance(nd, ast.UnaryOp):
                if not isinstance(nd.op, (ast.UAdd, ast.USub)):
                    raise BareExpressionError(f"Disallowed unary operator: {type(nd.op).__name__}")
                continue
            if isinstance(nd, ast.BinOp):
                if not isinstance(nd.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
                    raise BareExpressionError(f"Disallowed binary operator: {type(nd.op).__name__}")
                continue
            if isinstance(nd, ast.Call):
                if not isinstance(nd.func, ast.Name) or nd.func.id not in ALLOWED_MATH_FUNCS:
                    fn_name = nd.func.id if isinstance(nd.func, ast.Name) else type(nd.func).__name__
                    raise BareExpressionError(f"Disallowed function call: {fn_name!r}")
                if len(nd.args) != 1 or nd.keywords:
                    raise BareExpressionError(f"Function {nd.func.id!r} requires exactly 1 positional argument")
                continue
            if isinstance(nd, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
                continue
            raise BareExpressionError(f"Disallowed AST construct: {type(nd).__name__}")

        self._tree = tree
        self.used_variables: tuple[str, ...] = tuple(v for v in self.allowed_variables if v in referenced_vars)
        self.used_parameters: tuple[str, ...] = tuple(p for p in PARAMETER_NAMES if p in referenced_params)

    def evaluate(
        self,
        x_arr: np.ndarray,
        feature_names: Sequence[str],
        params: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        arr = np.asarray(x_arr, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        n_rows = arr.shape[0]
        if arr.shape[1] != len(feature_names):
            raise BareExpressionError(
                f"Feature count mismatch: x_arr has {arr.shape[1]} columns, expected {len(feature_names)}"
            )
        env: dict[str, np.ndarray | float] = {
            fname: arr[:, idx] for idx, fname in enumerate(feature_names)
        }
        for cname, cval in MATH_CONSTANTS.items():
            env.setdefault(cname, cval)
        p_map = params or {}
        for pname in self.used_parameters:
            if pname not in p_map:
                raise BareExpressionError(f"Missing parameter value for {pname!r}")
            env[pname] = float(p_map[pname])

        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            raw = self._eval_node(self._tree.body, env)
            out = np.asarray(raw, dtype=float)
            if out.ndim == 0:
                out = np.full(n_rows, float(out), dtype=float)
            elif out.shape != (n_rows,):
                out = np.broadcast_to(out, (n_rows,)).astype(float, copy=True)
        return out

    def _eval_node(self, node: ast.AST, env: Mapping[str, np.ndarray | float]) -> np.ndarray | float:
        if isinstance(node, ast.Constant):
            return float(node.value)  # type: ignore[arg-type]
        if isinstance(node, ast.Name):
            return env[node.id]
        if isinstance(node, ast.UnaryOp):
            val = self._eval_node(node.operand, env)
            if isinstance(node.op, ast.UAdd):
                return +val
            if isinstance(node.op, ast.USub):
                return -val
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left, env)
            right = self._eval_node(node.right, env)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return np.true_divide(left, right)
            if isinstance(node.op, ast.Pow):
                return np.power(left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            arg = self._eval_node(node.args[0], env)
            return ALLOWED_MATH_FUNCS[node.func.id](np.asarray(arg, dtype=float))
        raise BareExpressionError(f"Unsupported runtime AST node: {type(node).__name__}")


def rewrite_expression_variables(expression: str, var_mapping: Mapping[str, str]) -> str:
    """Safely rename variable identifiers in a validated expression AST."""
    tree = ast.parse(expression.strip(), mode="eval")
    all_nodes = list(ast.walk(tree))
    call_func_ids = {
        id(nd.func) for nd in all_nodes if isinstance(nd, ast.Call) and isinstance(nd.func, ast.Name)
    }
    for nd in all_nodes:
        if isinstance(nd, ast.Name) and id(nd) not in call_func_ids and nd.id in var_mapping:
            nd.id = var_mapping[nd.id]
    return ast.unparse(tree)


def _normalize_param_bounds(
    used_params: tuple[str, ...],
    raw_bounds: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[float | None]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    bounds_map: dict[str, tuple[float, float]] = {}
    if isinstance(raw_bounds, Mapping):
        for pname, pair in raw_bounds.items():
            if isinstance(pair, Sequence) and len(pair) == 2:
                lo_raw, hi_raw = pair[0], pair[1]
                lo = DEFAULT_PARAM_LOW if lo_raw is None else float(lo_raw)
                hi = DEFAULT_PARAM_HIGH if hi_raw is None else float(hi_raw)
                bounds_map[str(pname)] = (lo, hi)
    elif isinstance(raw_bounds, Sequence):
        for item in raw_bounds:
            if isinstance(item, Mapping) and "param" in item:
                lo_raw = item.get("low")
                hi_raw = item.get("high")
                lo = DEFAULT_PARAM_LOW if lo_raw is None else float(lo_raw)
                hi = DEFAULT_PARAM_HIGH if hi_raw is None else float(hi_raw)
                bounds_map[str(item["param"])] = (lo, hi)

    lbs: list[float] = []
    ubs: list[float] = []
    for pname in used_params:
        lo, hi = bounds_map.get(pname, (DEFAULT_PARAM_LOW, DEFAULT_PARAM_HIGH))
        if not math.isfinite(lo):
            lo = DEFAULT_PARAM_LOW
        if not math.isfinite(hi):
            hi = DEFAULT_PARAM_HIGH
        lo = max(-HARD_PARAM_LIMIT, min(HARD_PARAM_LIMIT - 1.0, lo))
        hi = max(lo + 1e-3, min(HARD_PARAM_LIMIT, hi))
        lbs.append(lo)
        ubs.append(hi)
    return np.asarray(lbs, dtype=float), np.asarray(ubs, dtype=float)


def _normalize_param_init(
    used_params: tuple[str, ...],
    raw_init: Sequence[Mapping[str, Any]] | Mapping[str, float] | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(raw_init, Mapping):
        for k, v in raw_init.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                out[str(k)] = float(v)
    elif isinstance(raw_init, Sequence):
        for item in raw_init:
            if isinstance(item, Mapping) and "param" in item and "value" in item:
                val = item["value"]
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    out[str(item["param"])] = float(val)
    return {p: out[p] for p in used_params if p in out}


def fit_bare_expression(
    compiled: SafeBareExpression,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    feature_names: Sequence[str],
    *,
    param_init: Sequence[Mapping[str, Any]] | Mapping[str, float] | None = None,
    param_bounds: Sequence[Mapping[str, Any]] | Mapping[str, Sequence[float | None]] | None = None,
    max_nfev: int = 250,
) -> dict[str, Any]:
    """Fit optional `p0..p4` parameters via bounded nonlinear least squares (`scipy.optimize.least_squares`)."""
    x_mat = np.asarray(x_arr, dtype=float)
    y_vec = np.asarray(y_arr, dtype=float)
    used = compiled.used_parameters
    if not used:
        preds = compiled.evaluate(x_mat, feature_names, {})
        valid = preds.shape == y_vec.shape and bool(np.all(np.isfinite(preds)))
        rmse = float(np.sqrt(np.mean((preds - y_vec) ** 2))) if valid else None
        return {
            "ok": bool(valid and rmse is not None and math.isfinite(rmse)),
            "params": {},
            "rmse": rmse if (rmse is not None and math.isfinite(rmse)) else None,
            "predictions": preds if valid else None,
        }

    lb, ub = _normalize_param_bounds(used, param_bounds)
    init_map = _normalize_param_init(used, param_init)
    defaults_pool: list[list[float]] = [
        [init_map.get(p, d) for p, d in zip(used, (1.0, 1.0, 0.1, 0.0, 0.0))],
        [1.0, 1.2, 0.05, 0.0, 0.0][: len(used)],
        [-1.0, 1.2, 0.2, 0.3, 0.0][: len(used)],
        [2.5, 2.0, 0.8, -0.3, 0.0][: len(used)],
    ]

    penalty_scale = max(float(np.max(np.abs(y_vec))) if y_vec.size else 1.0, 1.0) * 1.0e3
    penalty_vec = np.full(y_vec.shape, penalty_scale, dtype=float)

    def _residuals(theta: np.ndarray) -> np.ndarray:
        p_dict = {pname: float(val) for pname, val in zip(used, theta)}
        pred = compiled.evaluate(x_mat, feature_names, p_dict)
        if pred.shape != y_vec.shape or not np.all(np.isfinite(pred)):
            return penalty_vec
        diff = pred - y_vec
        if not np.all(np.isfinite(diff)):
            return penalty_vec
        return np.clip(diff, -1.0e6, 1.0e6)

    best_params: dict[str, float] | None = None
    best_rmse: float | None = None
    best_preds: np.ndarray | None = None

    with warnings.catch_warnings(), np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        for raw_start in defaults_pool:
            x0 = np.clip(np.asarray(raw_start, dtype=float), lb + 1.0e-6, ub - 1.0e-6)
            try:
                res = least_squares(_residuals, x0, bounds=(lb, ub), method="trf", max_nfev=max_nfev)
                cand_theta = res.x
            except Exception:  # noqa: BLE001
                cand_theta = x0
            cand_map = {pname: round(float(val), 8) for pname, val in zip(used, cand_theta)}
            preds = compiled.evaluate(x_mat, feature_names, cand_map)
            if preds.shape == y_vec.shape and np.all(np.isfinite(preds)):
                rmse = float(np.sqrt(np.mean((preds - y_vec) ** 2)))
                if math.isfinite(rmse) and (best_rmse is None or rmse < best_rmse):
                    best_rmse = rmse
                    best_params = cand_map
                    best_preds = preds

    if best_params is None or best_rmse is None or best_preds is None:
        return {"ok": False, "params": {}, "rmse": None, "predictions": None}
    return {
        "ok": True,
        "params": best_params,
        "rmse": best_rmse,
        "predictions": best_preds,
    }


# ============================================================================
# 2. Bare-GPT Flat Model State & Exact U3 Probe/Panel Evaluation Parity
# ============================================================================


@dataclass(frozen=True)
class BareDomainModel:
    domain: str
    feature_names: tuple[str, ...]
    expression: str
    params: dict[str, float]
    param_bounds: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "feature_names": list(self.feature_names),
            "expression": self.expression,
            "params": dict(sorted(self.params.items())),
            "param_bounds": [dict(b) for b in self.param_bounds],
        }


@dataclass(frozen=True)
class BareTransferTemplate:
    expression: str
    param_init: dict[str, float]
    param_bounds: tuple[dict[str, Any], ...] = ()
    source: str = "explicit"

    def to_dict(self) -> dict[str, Any]:
        return {
            "expression": self.expression,
            "param_init": dict(sorted(self.param_init.items())),
            "param_bounds": [dict(b) for b in self.param_bounds],
            "source": self.source,
        }


@dataclass
class BareModelState:
    """Flat, zero-Hegel model state (no DAG, no concepts, no wormholes, no blanket, no policy)."""

    domain_models: dict[str, BareDomainModel]
    transfer_templates: list[BareTransferTemplate]

    def state_digest(self) -> str:
        payload = {
            "domain_models": {k: v.to_dict() for k, v in sorted(self.domain_models.items())},
            "transfer_templates": [t.to_dict() for t in self.transfer_templates],
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain_models": {k: v.to_dict() for k, v in sorted(self.domain_models.items())},
            "transfer_templates": [t.to_dict() for t in self.transfer_templates],
            "state_digest": self.state_digest(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BareModelState":
        doms = {
            str(k): BareDomainModel(
                domain=str(v["domain"]),
                feature_names=tuple(str(f) for f in v["feature_names"]),
                expression=str(v["expression"]),
                params={str(pk): float(pv) for pk, pv in (v.get("params") or {}).items()},
                param_bounds=tuple(dict(b) for b in (v.get("param_bounds") or ())),
            )
            for k, v in (data.get("domain_models") or {}).items()
        }
        tmpls = [
            BareTransferTemplate(
                expression=str(t["expression"]),
                param_init={str(pk): float(pv) for pk, pv in (t.get("param_init") or {}).items()},
                param_bounds=tuple(dict(b) for b in (t.get("param_bounds") or ())),
                source=str(t.get("source", "explicit")),
            )
            for t in (data.get("transfer_templates") or ())
        ]
        return cls(domain_models=doms, transfer_templates=tmpls)


def score_predictions_on_probe(
    pred_values: Sequence[float] | np.ndarray | None,
    probe: EvaluationProbe,
    *,
    status: str = "valid",
    error_message: str = "",
) -> dict[str, Any]:
    """Score raw predictions on an `EvaluationProbe` with exact parity to `run_u3_recursive_coevolution`."""
    if status == "abstained":
        return {
            "passed": False,
            "rmse": None,
            "normalized_loss": 10.0,
            "classification": "scientific_abstention",
            "error_record": None,
        }
    if status != "valid" or pred_values is None:
        return {
            "passed": False,
            "rmse": None,
            "normalized_loss": 10.0,
            "classification": "prediction_execution_error",
            "error_record": {
                "domain": probe.domain,
                "probe_id": probe.probe_id,
                "stage": "probe_prediction",
                "error_type": status,
                "error_message": error_message or "Prediction execution failed",
            },
        }

    arr = np.asarray(pred_values, dtype=float)
    y_true = np.asarray(probe.y_values, dtype=float)
    if arr.shape != y_true.shape or not np.all(np.isfinite(arr)):
        return {
            "passed": False,
            "rmse": None,
            "normalized_loss": 10.0,
            "classification": "prediction_execution_error",
            "error_record": {
                "domain": probe.domain,
                "probe_id": probe.probe_id,
                "stage": "probe_prediction",
                "error_type": "NONFINITE" if arr.shape == y_true.shape else "SHAPE_MISMATCH",
                "error_message": error_message or "Non-finite or shape-mismatched probe predictions",
            },
        }

    rmse = float(np.sqrt(np.mean((arr - y_true) ** 2)))
    if not math.isfinite(rmse):
        return {
            "passed": False,
            "rmse": None,
            "normalized_loss": 10.0,
            "classification": "prediction_execution_error",
            "error_record": {
                "domain": probe.domain,
                "probe_id": probe.probe_id,
                "stage": "probe_prediction",
                "error_type": "NONFINITE_RMSE",
                "error_message": "Computed RMSE is non-finite",
            },
        }

    loss = min(10.0, rmse / max(float(probe.tolerance), 1e-6))
    return {
        "passed": bool(rmse <= float(probe.tolerance)),
        "rmse": rmse,
        "normalized_loss": float(loss),
        "classification": "evaluated",
        "error_record": None,
    }


def _candidate_column_orders(x_cal: np.ndarray, n_vars_used: int) -> list[tuple[int, ...]]:
    n_cols = x_cal.shape[1]
    stds = np.std(x_cal, axis=0) if x_cal.shape[0] >= 2 else np.ones(n_cols, dtype=float)
    var_order = tuple(int(i) for i in np.argsort(-stds, kind="mergesort"))
    nat_order = tuple(range(n_cols))
    orders: list[tuple[int, ...]] = [var_order]
    if nat_order not in orders:
        orders.append(nat_order)
    if n_cols >= 2 and n_vars_used >= 1:
        swapped = (var_order[1], var_order[0], *var_order[2:])
        if swapped not in orders:
            orders.append(swapped)
    return orders


def evaluate_bare_panel(
    state: BareModelState,
    tasks: Sequence[u3.PanelTask],
) -> dict[str, Any]:
    """Zero-LLM post-hoc evaluation of a frozen `BareModelState` on `holdout` or `secondary_cross_grid_holdout`."""
    pre_digest = state.state_digest()
    losses: list[float] = []
    per_task: dict[str, float] = {}
    task_classifications: dict[str, str] = {}
    calibration_errors: list[dict[str, Any]] = []
    calibration_fit_failures: list[dict[str, Any]] = []
    scientific_abstention_count = 0
    engine_error_count = 0

    try:
        for task in tasks:
            cal_fnames = task.calibration[0].feature_names
            x_cal = np.vstack([np.asarray(o.x_rows, dtype=float) for o in task.calibration])
            y_cal = np.concatenate([np.asarray(o.y_values, dtype=float) for o in task.calibration])
            tol_cal = float(np.mean([float(o.tolerance) for o in task.calibration]))

            best_eval_fn: Callable[[np.ndarray, Sequence[str]], np.ndarray] | None = None
            best_score: float | None = None
            saw_candidate = False

            # 1. Direct domain hit if domain already exists in state
            direct = state.domain_models.get(task.domain)
            if direct is not None and direct.feature_names == cal_fnames:
                saw_candidate = True
                try:
                    comp = SafeBareExpression(direct.expression, cal_fnames)
                    fit = fit_bare_expression(
                        comp, x_cal, y_cal, cal_fnames, param_init=direct.params, param_bounds=direct.param_bounds
                    )
                    if fit["ok"] and fit["rmse"] is not None:
                        best_score = (fit["rmse"] / max(tol_cal, 1e-6)) ** 2
                        fitted_p = dict(fit["params"])
                        best_eval_fn = lambda xq, fn, c=comp, p=fitted_p: c.evaluate(xq, fn, p)  # noqa: E731
                except BareExpressionError:
                    pass

            # 2. Canonical transfer / canonicalized domain expressions fitted strictly on `task.calibration`
            for tmpl in state.transfer_templates:
                try:
                    comp_t = SafeBareExpression(tmpl.expression, CANONICAL_VARS[: len(cal_fnames)])
                except BareExpressionError:
                    continue
                saw_candidate = True
                for col_order in _candidate_column_orders(x_cal, len(comp_t.used_variables)):
                    var_map = {
                        CANONICAL_VARS[pos]: cal_fnames[col_idx]
                        for pos, col_idx in enumerate(col_order[: len(CANONICAL_VARS)])
                        if pos < len(cal_fnames)
                    }
                    try:
                        mapped_expr = rewrite_expression_variables(tmpl.expression, var_map)
                        comp_dom = SafeBareExpression(mapped_expr, cal_fnames)
                    except (BareExpressionError, SyntaxError):
                        continue
                    fit = fit_bare_expression(
                        comp_dom,
                        x_cal,
                        y_cal,
                        cal_fnames,
                        param_init=tmpl.param_init,
                        param_bounds=tmpl.param_bounds,
                    )
                    if not fit["ok"] or fit["rmse"] is None:
                        continue
                    rmse_c = float(fit["rmse"])
                    k_free = len(comp_dom.used_parameters)
                    reg_score = (rmse_c / max(tol_cal, 1e-6)) ** 2 + 0.02 * k_free / max(len(y_cal), 1)
                    if best_score is None or reg_score < best_score:
                        best_score = reg_score
                        fitted_p = dict(fit["params"])
                        best_eval_fn = lambda xq, fn, c=comp_dom, p=fitted_p: c.evaluate(xq, fn, p)  # noqa: E731

            for pr in task.probes:
                if not saw_candidate and not state.domain_models and not state.transfer_templates:
                    scored = score_predictions_on_probe(None, pr, status="abstained")
                elif best_eval_fn is None:
                    if saw_candidate:
                        calibration_fit_failures.append(
                            {
                                "task_id": task.task_id,
                                "probe_id": pr.probe_id,
                                "reason": "all_candidate_expressions_failed_calibration",
                            }
                        )
                    scored = score_predictions_on_probe(None, pr, status="abstained")
                else:
                    try:
                        xq = np.asarray(pr.x_rows, dtype=float)
                        preds = best_eval_fn(xq, pr.feature_names)
                        scored = score_predictions_on_probe(preds, pr, status="valid")
                    except Exception as exc:  # noqa: BLE001
                        scored = score_predictions_on_probe(
                            None, pr, status=type(exc).__name__, error_message=str(exc)
                        )

                cls_label = str(scored["classification"])
                task_classifications[pr.probe_id] = cls_label
                if cls_label == "scientific_abstention":
                    scientific_abstention_count += 1
                elif scored["error_record"] is not None:
                    engine_error_count += 1
                    calibration_errors.append({"task_id": task.task_id, **scored["error_record"]})
                loss = float(scored["normalized_loss"])
                losses.append(loss)
                per_task[pr.probe_id] = round(loss, 6)
    finally:
        post_digest = state.state_digest()
        if post_digest != pre_digest:
            raise u3.U3ProtocolError(
                f"Holdout evaluation mutated BareModelState digest ({pre_digest} -> {post_digest})"
            )

    y = 1.0 - (float(np.mean(losses)) / 10.0 if losses else 1.0)
    return {
        "status": "engine_contract_error" if engine_error_count > 0 else "ok",
        "utility": round(y, 6),
        "per_task_loss": per_task,
        "task_classifications": task_classifications,
        "verification_cost": 0,
        "scientific_abstention_count": int(scientific_abstention_count),
        "local_stale_edge_count": 0,
        "engine_error_count": int(engine_error_count),
        "calibration_errors": calibration_errors,
        "calibration_fit_failures": calibration_fit_failures,
    }


# ============================================================================
# 3. Bare-GPT Structured Output Schema, Neutral Prompts, & Residual Evaluation
# ============================================================================


def build_bare_gpt_output_json_schema() -> dict[str, Any]:
    """Strict OpenAI/Codex structured-output JSON schema (`additionalProperties: false` everywhere)."""
    param_init_item: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["param", "value"],
        "properties": {
            "param": {"type": "string", "enum": list(PARAMETER_NAMES)},
            "value": {"type": "number"},
        },
    }
    param_bound_item: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["param", "low", "high"],
        "properties": {
            "param": {"type": "string", "enum": list(PARAMETER_NAMES)},
            "low": {"type": ["number", "null"]},
            "high": {"type": ["number", "null"]},
        },
    }
    domain_expr_item: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["domain", "expression", "param_init", "param_bounds"],
        "properties": {
            "domain": {"type": "string"},
            "expression": {"type": "string"},
            "param_init": {"type": "array", "items": param_init_item},
            "param_bounds": {"type": "array", "items": param_bound_item},
        },
    }
    transfer_expr_item: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "required": ["expression", "param_init", "param_bounds"],
        "properties": {
            "expression": {"type": "string"},
            "param_init": {"type": "array", "items": param_init_item},
            "param_bounds": {"type": "array", "items": param_bound_item},
        },
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["scientific_rationale", "domain_expressions", "transfer_expressions"],
        "properties": {
            "scientific_rationale": {"type": "string"},
            "domain_expressions": {"type": "array", "items": domain_expr_item},
            "transfer_expressions": {"type": "array", "items": transfer_expr_item},
        },
    }


def build_bare_gpt_instructions(arm: str) -> str:
    """Neutral mathematical regression prompt for Bare-GPT arms (zero Hegel concepts, zero mechanism hints)."""
    header = (
        "You are an autonomous mathematical modeling baseline operating in a read-only sandbox.\n"
        "The sandbox contains ONLY `public_context.json`, `patch_schema.json`, and `instructions.txt`.\n"
        "Return valid JSON matching `patch_schema.json`.\n\n"
        "1. GOAL:\n"
        "   - Given the observed numeric tables `(x_rows, y_values)` across neutral domain IDs (`dom_0`, `dom_1`, ...),\n"
        "     propose an explicit mathematical expression for each observed domain in `domain_expressions`.\n"
        "   - Also provide 1 to 4 feature-agnostic candidate `transfer_expressions` written over canonical input\n"
        "     names `v0`, `v1`, `v2` (`v0` = primary input, `v1` = secondary input, `v2` = tertiary input) so your\n"
        "     inferred mathematical forms can be calibrated on unseen target domains.\n\n"
        "2. ALLOWED EXPRESSION GRAMMAR & PARAMETER FITTING:\n"
        "   - Allowed operators: `+`, `-`, `*`, `/`, `**` (and unary `+`, `-`).\n"
        "   - Allowed functions: `sin`, `cos`, `tanh`, `exp`, `log`, `log1p`, `sqrt`, `abs`.\n"
        "   - Allowed identifiers in `domain_expressions`: exact `feature_names` of that domain, constants `pi`, `e`,\n"
        "     and up to 5 optional fittable numeric parameters `p0`, `p1`, `p2`, `p3`, `p4`.\n"
        "   - Allowed identifiers in `transfer_expressions`: `v0`, `v1`, `v2`, constants `pi`, `e`, and `p0..p4`.\n"
        "   - Bounded nonlinear least squares fits `p0..p4` automatically on each domain's public data using your\n"
        "     optional `param_init` and `param_bounds`. Prefer parameterizing unknown scale, rate, and offset\n"
        "     constants with `p0..p4` rather than guessing raw decimal weights by hand.\n"
    )
    if arm == "Bare_GPT_SelfRefine":
        header += (
            "\n3. ITERATIVE SELF-REFINEMENT:\n"
            "   - Inspect `current_hypotheses` and `residual_feedback` in `public_context.json`.\n"
            "   - Whenever any observed batch has `passed: false` (`rmse > tolerance`) or an evaluation error,\n"
            "     refine the corresponding domain expression(s) and `transfer_expressions` while keeping previously\n"
            "     accurate domains accurate across all their observed batches.\n"
        )
    else:
        header += (
            "\n3. SINGLE-PASS PROPOSAL:\n"
            "   - Inspect all observed batches of every domain in `public_context.json` and emit one complete\n"
            "     `domain_expressions` entry per observed domain plus general `transfer_expressions`.\n"
        )
    return header + "\nReturn valid JSON matching the output schema."


def compute_bare_prompt_schema_digest() -> str:
    payload = {
        "schema": build_bare_gpt_output_json_schema(),
        "instructions": {arm: build_bare_gpt_instructions(arm) for arm in BARE_GPT_ARMS},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def build_bare_public_context(
    *,
    arm: str,
    lineage_id: str,
    observations_by_gen: Sequence[Sequence[WorldObservation]],
    generation_index: int,
    refine_round: int = 0,
    remaining_calls: int = 1,
    current_state: BareModelState | None = None,
    residual_feedback: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Serialize strictly public explore observations (neutral IDs ONLY; zero holdout/oracle/canary keys)."""
    domain_groups: dict[str, dict[str, Any]] = {}
    chronological: list[dict[str, Any]] = []
    for g_idx, gen_obs in enumerate(observations_by_gen):
        for obs in gen_obs:
            if obs.noise_std_hint is not None:
                raise u3.U3ProtocolError(f"Zero-leakage violation: noise_std_hint present on {obs.evidence_id}")
            item = {
                "evidence_id": obs.evidence_id,
                "generation_index": int(g_idx),
                "step_index": int(obs.step_index),
                "domain": obs.domain,
                "feature_names": list(obs.feature_names),
                "n_rows": len(obs.x_rows),
                "x_rows": [[round(float(v), 8) for v in row] for row in obs.x_rows],
                "y_values": [round(float(v), 8) for v in obs.y_values],
                "tolerance": float(obs.tolerance),
                "is_interventional": bool(obs.is_interventional),
                "intervened_var": obs.intervened_var,
            }
            chronological.append(item)
            d_entry = domain_groups.setdefault(
                obs.domain,
                {"domain": obs.domain, "feature_names": list(obs.feature_names), "batches": []},
            )
            d_entry["batches"].append(item)

    payload: dict[str, Any] = {
        "schema_version": "u3_bare_gpt_self_refine_v1" if arm == "Bare_GPT_SelfRefine" else "u3_bare_gpt_direct_v1",
        "arm": arm,
        "lineage_id": lineage_id,
        "generation_index": int(generation_index),
        "refine_round": int(refine_round),
        "remaining_calls_in_lineage": int(remaining_calls),
        "allowed_grammar": {
            "operators": ["+", "-", "*", "/", "**"],
            "functions": sorted(ALLOWED_MATH_FUNCS.keys()),
            "parameters": list(PARAMETER_NAMES),
            "canonical_transfer_variables": list(CANONICAL_VARS),
        },
        "observed_domains": [domain_groups[d] for d in sorted(domain_groups)],
        "public_observations": sorted(chronological, key=lambda r: (int(r["step_index"]), str(r["evidence_id"]))),
    }
    if arm == "Bare_GPT_SelfRefine":
        payload["current_hypotheses"] = current_state.to_dict() if current_state is not None else None
        payload["residual_feedback"] = [dict(item) for item in residual_feedback]
    return payload


def update_bare_state_from_response(
    prior_state: BareModelState | None,
    parsed_response: Mapping[str, Any],
    observed_batches: Sequence[WorldObservation],
    *,
    merge_prior_domains: bool,
) -> tuple[BareModelState, list[dict[str, Any]]]:
    """Compile and fit Bare-GPT expressions per domain without any Hegel rollback/retention gate."""
    by_domain: dict[str, list[WorldObservation]] = {}
    for obs in observed_batches:
        by_domain.setdefault(obs.domain, []).append(obs)

    domain_models: dict[str, BareDomainModel] = (
        dict(prior_state.domain_models) if (prior_state is not None and merge_prior_domains) else {}
    )
    parse_errors: list[dict[str, Any]] = []

    for raw_item in parsed_response.get("domain_expressions") or ():
        if not isinstance(raw_item, Mapping):
            continue
        dom = str(raw_item.get("domain", "")).strip()
        expr = str(raw_item.get("expression", "")).strip()
        if dom not in by_domain:
            parse_errors.append({"domain": dom, "stage": "domain_lookup", "error": f"Unknown domain {dom!r}"})
            continue
        batches = by_domain[dom]
        fnames = batches[0].feature_names
        x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches])
        y_all = np.concatenate([np.asarray(b.y_values, dtype=float) for b in batches])
        raw_init = raw_item.get("param_init") or ()
        raw_bounds = raw_item.get("param_bounds") or ()
        try:
            comp = SafeBareExpression(expr, fnames)
            fit = fit_bare_expression(comp, x_all, y_all, fnames, param_init=raw_init, param_bounds=raw_bounds)
        except BareExpressionError as exc:
            # No Hegel conservative rollback: if Bare GPT overwrote an existing domain with an invalid formula,
            # remove the prior formula so any forgetting/breakage is measured honestly.
            domain_models.pop(dom, None)
            parse_errors.append({"domain": dom, "stage": "ast_compile", "error": str(exc)})
            continue

        if not fit["ok"]:
            domain_models.pop(dom, None)
            parse_errors.append({"domain": dom, "stage": "parameter_fit", "error": "Non-finite fit across starts"})
            continue

        domain_models[dom] = BareDomainModel(
            domain=dom,
            feature_names=fnames,
            expression=expr,
            params=dict(fit["params"]),
            param_bounds=tuple(dict(b) for b in raw_bounds if isinstance(b, Mapping)),
        )

    templates: list[BareTransferTemplate] = []
    seen_exprs: set[str] = set()
    for raw_t in (parsed_response.get("transfer_expressions") or ())[:6]:
        if not isinstance(raw_t, Mapping):
            continue
        t_expr = str(raw_t.get("expression", "")).strip()
        try:
            comp_t = SafeBareExpression(t_expr, CANONICAL_VARS)
        except BareExpressionError as exc:
            parse_errors.append({"domain": "*", "stage": "transfer_ast_compile", "error": str(exc)})
            continue
        if comp_t.expression not in seen_exprs:
            seen_exprs.add(comp_t.expression)
            templates.append(
                BareTransferTemplate(
                    expression=comp_t.expression,
                    param_init=_normalize_param_init(comp_t.used_parameters, raw_t.get("param_init") or ()),
                    param_bounds=tuple(dict(b) for b in (raw_t.get("param_bounds") or ()) if isinstance(b, Mapping)),
                    source="explicit",
                )
            )

    if not templates and prior_state is not None and merge_prior_domains:
        for prior_t in prior_state.transfer_templates:
            if prior_t.source == "explicit" and prior_t.expression not in seen_exprs:
                seen_exprs.add(prior_t.expression)
                templates.append(prior_t)

    # Always append canonicalized variable-renamed forms of Bare GPT's own `domain_models`
    for dom in sorted(domain_models):
        dm = domain_models[dom]
        batches = by_domain.get(dom)
        if not batches:
            continue
        x_dom = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches])
        stds = np.std(x_dom, axis=0) if x_dom.shape[0] >= 2 else np.ones(x_dom.shape[1], dtype=float)
        var_rank = [int(i) for i in np.argsort(-stds, kind="mergesort")]
        vmap = {
            dm.feature_names[col_i]: CANONICAL_VARS[pos]
            for pos, col_i in enumerate(var_rank[: len(CANONICAL_VARS)])
        }
        try:
            canon_expr = rewrite_expression_variables(dm.expression, vmap)
            comp_c = SafeBareExpression(canon_expr, CANONICAL_VARS)
        except (BareExpressionError, SyntaxError):
            continue
        if comp_c.expression not in seen_exprs:
            seen_exprs.add(comp_c.expression)
            templates.append(
                BareTransferTemplate(
                    expression=comp_c.expression,
                    param_init={k: v for k, v in dm.params.items() if k in comp_c.used_parameters},
                    param_bounds=dm.param_bounds,
                    source=f"canonicalized:{dom}",
                )
            )

    return BareModelState(domain_models=domain_models, transfer_templates=templates), parse_errors


def evaluate_explore_observations(
    state: BareModelState,
    observations_with_gen: Sequence[tuple[int, WorldObservation]],
    *,
    parse_errors: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Evaluate `BareModelState` on observed public explore batches to produce exact train RMSE/residual feedback."""
    err_by_dom: dict[str, list[str]] = {}
    for pe in parse_errors:
        err_by_dom.setdefault(str(pe.get("domain", "")), []).append(f"{pe.get('stage')}: {pe.get('error')}")

    batch_reports: list[dict[str, Any]] = []
    for gen_idx, obs in observations_with_gen:
        dm = state.domain_models.get(obs.domain)
        x_mat = np.asarray(obs.x_rows, dtype=float)
        y_vec = np.asarray(obs.y_values, dtype=float)
        if dm is None:
            batch_reports.append(
                {
                    "evidence_id": obs.evidence_id,
                    "generation_index": int(gen_idx),
                    "step_index": int(obs.step_index),
                    "domain": obs.domain,
                    "passed": False,
                    "rmse": None,
                    "max_abs_error": None,
                    "tolerance": float(obs.tolerance),
                    "expression": None,
                    "error": "; ".join(err_by_dom.get(obs.domain, ["No valid expression proposed for domain"])),
                    "worst_residuals": [],
                }
            )
            continue

        try:
            comp = SafeBareExpression(dm.expression, obs.feature_names)
            preds = comp.evaluate(x_mat, obs.feature_names, dm.params)
        except Exception as exc:  # noqa: BLE001
            preds = np.full(y_vec.shape, np.nan, dtype=float)
            err_by_dom.setdefault(obs.domain, []).append(str(exc))

        if preds.shape != y_vec.shape or not np.all(np.isfinite(preds)):
            batch_reports.append(
                {
                    "evidence_id": obs.evidence_id,
                    "generation_index": int(gen_idx),
                    "step_index": int(obs.step_index),
                    "domain": obs.domain,
                    "passed": False,
                    "rmse": None,
                    "max_abs_error": None,
                    "tolerance": float(obs.tolerance),
                    "expression": dm.expression,
                    "error": "; ".join(err_by_dom.get(obs.domain, ["Non-finite predictions on domain batch"])),
                    "worst_residuals": [],
                }
            )
            continue

        residuals = y_vec - preds
        abs_err = np.abs(residuals)
        rmse = float(np.sqrt(np.mean(residuals**2)))
        max_err = float(np.max(abs_err)) if abs_err.size else 0.0
        worst_idx = [int(i) for i in np.argsort(-abs_err, kind="mergesort")[:4]]
        worst_rows = [
            {
                "row_index": idx,
                "x": [round(float(v), 6) for v in x_mat[idx]],
                "y_true": round(float(y_vec[idx]), 6),
                "y_pred": round(float(preds[idx]), 6),
                "residual": round(float(residuals[idx]), 6),
            }
            for idx in worst_idx
        ]
        batch_reports.append(
            {
                "evidence_id": obs.evidence_id,
                "generation_index": int(gen_idx),
                "step_index": int(obs.step_index),
                "domain": obs.domain,
                "passed": bool(math.isfinite(rmse) and rmse <= float(obs.tolerance)),
                "rmse": round(rmse, 6),
                "max_abs_error": round(max_err, 6),
                "tolerance": float(obs.tolerance),
                "expression": dm.expression,
                "fitted_params": dict(dm.params),
                "error": "",
                "worst_residuals": worst_rows,
            }
        )

    n_total = len(batch_reports)
    n_passed = sum(1 for r in batch_reports if r["passed"])
    return {
        "all_passed": n_total > 0 and n_passed == n_total,
        "n_batches": n_total,
        "n_passed": n_passed,
        "pass_rate": round(n_passed / n_total, 6) if n_total else 1.0,
        "batches": batch_reports,
    }


# ============================================================================
# 4. Zero-Leakage Mock Function & Isolated Bare-GPT Sandbox Client
# ============================================================================


def make_bare_gpt_mock_response_fn() -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    """Zero-leakage mock reading ONLY `sandbox_dir / 'public_context.json'` (zero host/oracle access)."""

    def _mock(sandbox_dir: Path, public_context: dict[str, Any]) -> dict[str, Any]:
        names = {p.name for p in sandbox_dir.iterdir()}
        assert names == {"public_context.json", "patch_schema.json", "instructions.txt"}
        disk_ctx = json.loads((sandbox_dir / "public_context.json").read_text(encoding="utf-8"))
        schema = json.loads((sandbox_dir / "patch_schema.json").read_text(encoding="utf-8"))
        assert disk_ctx["lineage_id"] == public_context["lineage_id"]

        arm = str(disk_ctx["arm"])
        refine_round = int(disk_ctx.get("refine_round", 0))
        feedback_by_dom: dict[str, list[dict[str, Any]]] = {}
        for fb in disk_ctx.get("residual_feedback") or ():
            feedback_by_dom.setdefault(str(fb["domain"]), []).append(fb)

        prior_doms: dict[str, dict[str, Any]] = {}
        cur_hyp = disk_ctx.get("current_hypotheses")
        if isinstance(cur_hyp, dict):
            prior_doms = dict(cur_hyp.get("domain_models") or {})

        domain_expressions: list[dict[str, Any]] = []
        for dom_entry in disk_ctx["observed_domains"]:
            dom = str(dom_entry["domain"])
            fnames = [str(f) for f in dom_entry["feature_names"]]
            batches = dom_entry["batches"]
            x_all = np.vstack([np.asarray(b["x_rows"], dtype=float) for b in batches])
            y_all = np.concatenate([np.asarray(b["y_values"], dtype=float) for b in batches])
            stds = np.std(x_all, axis=0) if x_all.shape[0] >= 2 else np.ones(len(fnames), dtype=float)
            order = [int(i) for i in np.argsort(-stds, kind="mergesort")]
            drv = fnames[order[0]]
            mod = fnames[order[1]] if len(order) >= 2 else drv

            dom_fb = feedback_by_dom.get(dom, [])
            already_ok = bool(dom_fb) and all(bool(item.get("passed")) for item in dom_fb) and dom in prior_doms
            if arm == "Bare_GPT_SelfRefine" and already_ok:
                prev = prior_doms[dom]
                domain_expressions.append(
                    {
                        "domain": dom,
                        "expression": str(prev["expression"]),
                        "param_init": [
                            {"param": k, "value": float(v)} for k, v in sorted((prev.get("params") or {}).items())
                        ],
                        "param_bounds": list(prev.get("param_bounds") or []),
                    }
                )
                continue

            has_sign_flip = bool(np.min(y_all) < -0.25 and np.max(y_all) > 0.25)
            two_dim_active = len(order) >= 2 and float(stds[order[1]]) > 0.35

            if arm == "Bare_GPT_Direct" or refine_round == 0:
                # Round 0 / Direct: simple first-pass hypothesis
                if has_sign_flip:
                    expr = f"p0 * sin(p1 * {drv}) + p2"
                    p_init = [{"param": "p0", "value": 2.0}, {"param": "p1", "value": 2.1}, {"param": "p2", "value": 0.0}]
                    p_bnds = [
                        {"param": "p0", "low": -10.0, "high": 10.0},
                        {"param": "p1", "low": 0.5, "high": 5.0},
                        {"param": "p2", "low": -5.0, "high": 5.0},
                    ]
                else:
                    expr = f"p0 * (1.0 - exp(-p1 * {drv})) + p2"
                    p_init = [{"param": "p0", "value": 2.5}, {"param": "p1", "value": 1.2}, {"param": "p2", "value": 0.0}]
                    p_bnds = [
                        {"param": "p0", "low": -20.0, "high": 20.0},
                        {"param": "p1", "low": 0.05, "high": 5.0},
                        {"param": "p2", "low": -5.0, "high": 5.0},
                    ]
            elif refine_round == 1:
                if two_dim_active:
                    expr = f"p0 * (1.0 - exp(-p1 * {drv})) * exp(-p2 * {drv}) * (1.0 + p3 * {mod}) + p4"
                    p_init = [
                        {"param": "p0", "value": 2.5},
                        {"param": "p1", "value": 1.3},
                        {"param": "p2", "value": 0.04},
                        {"param": "p3", "value": 0.8},
                        {"param": "p4", "value": 0.0},
                    ]
                    p_bnds = [
                        {"param": "p0", "low": -25.0, "high": 25.0},
                        {"param": "p1", "low": 0.05, "high": 5.0},
                        {"param": "p2", "low": 0.0, "high": 2.0},
                        {"param": "p3", "low": -2.0, "high": 4.0},
                        {"param": "p4", "low": -5.0, "high": 5.0},
                    ]
                else:
                    expr = f"p0 * (1.0 - exp(-p1 * {drv})) * exp(-p2 * {drv}) + p3"
                    p_init = [
                        {"param": "p0", "value": 3.0},
                        {"param": "p1", "value": 1.3},
                        {"param": "p2", "value": 0.04},
                        {"param": "p3", "value": 0.0},
                    ]
                    p_bnds = [
                        {"param": "p0", "low": -25.0, "high": 25.0},
                        {"param": "p1", "low": 0.05, "high": 5.0},
                        {"param": "p2", "low": 0.0, "high": 2.0},
                        {"param": "p3", "low": -5.0, "high": 5.0},
                    ]
            else:
                if two_dim_active:
                    expr = f"p0 * (exp(-p1 * {drv}) - exp(-p2 * {drv})) / (1.0 + p3 * {mod}) + p4"
                    p_init = [
                        {"param": "p0", "value": 3.0},
                        {"param": "p1", "value": 0.25},
                        {"param": "p2", "value": 1.5},
                        {"param": "p3", "value": 0.8},
                        {"param": "p4", "value": 0.0},
                    ]
                    p_bnds = [
                        {"param": "p0", "low": -25.0, "high": 25.0},
                        {"param": "p1", "low": 0.02, "high": 2.0},
                        {"param": "p2", "low": 0.3, "high": 5.0},
                        {"param": "p3", "low": 0.0, "high": 4.0},
                        {"param": "p4", "low": -5.0, "high": 5.0},
                    ]
                else:
                    expr = f"p0 * (exp(-p1 * {drv}) - exp(-p2 * {drv})) + p3"
                    p_init = [
                        {"param": "p0", "value": 3.0},
                        {"param": "p1", "value": 0.25},
                        {"param": "p2", "value": 1.5},
                        {"param": "p3", "value": 0.0},
                    ]
                    p_bnds = [
                        {"param": "p0", "low": -25.0, "high": 25.0},
                        {"param": "p1", "low": 0.02, "high": 2.0},
                        {"param": "p2", "low": 0.3, "high": 5.0},
                        {"param": "p3", "low": -5.0, "high": 5.0},
                    ]

            domain_expressions.append(
                {"domain": dom, "expression": expr, "param_init": p_init, "param_bounds": p_bnds}
            )

        transfer_expressions = [
            {
                "expression": "p0 * (1.0 - exp(-p1 * v0)) * exp(-p2 * v0) + p3",
                "param_init": [
                    {"param": "p0", "value": 2.5},
                    {"param": "p1", "value": 1.3},
                    {"param": "p2", "value": 0.04},
                    {"param": "p3", "value": 0.0},
                ],
                "param_bounds": [
                    {"param": "p0", "low": -25.0, "high": 25.0},
                    {"param": "p1", "low": 0.05, "high": 5.0},
                    {"param": "p2", "low": 0.0, "high": 2.0},
                    {"param": "p3", "low": -5.0, "high": 5.0},
                ],
            },
            {
                "expression": "p0 * sin(p1 * v0) + p2",
                "param_init": [
                    {"param": "p0", "value": 2.0},
                    {"param": "p1", "value": 2.1},
                    {"param": "p2", "value": 0.0},
                ],
                "param_bounds": [
                    {"param": "p0", "low": -10.0, "high": 10.0},
                    {"param": "p1", "low": 0.5, "high": 5.0},
                    {"param": "p2", "low": -5.0, "high": 5.0},
                ],
            },
        ]

        structured = {
            "scientific_rationale": f"Public-table zero-Hegel {arm} round-{refine_round} synthesis.",
            "domain_expressions": domain_expressions,
            "transfer_expressions": transfer_expressions,
        }
        assert bridge._matches_output_schema(structured, schema), "Mock response violated bare_gpt_schema!"
        return {
            "response": structured,
            "usage": {
                "prompt_tokens": 1100 + 80 * refine_round,
                "cached_tokens": 300 if refine_round > 0 else 0,
                "completion_tokens": 220,
            },
        }

    return _mock


_FENCED_JSON_RE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)


def _extract_balanced_json_object(text: str) -> str | None:
    """Extract the first balanced outermost `{...}` substring while respecting JSON string escapes."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _fsync_directory(dir_path: Path) -> None:
    """Fsync parent directory so atomic renames survive power/process crash."""
    dfd = os.open(str(dir_path), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _parse_bare_live_json_response(raw_text: str) -> dict[str, Any]:
    """Parse Bare-GPT JSON object, stripping Markdown code fences without unwrapping JSON arrays."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise json.JSONDecodeError("Empty Bare-GPT response", str(raw_text), 0)
    stripped = raw_text.strip()

    # 1. Try raw payload directly; if valid JSON but not an object (e.g. JSON array), reject immediately
    try:
        parsed_raw = json.loads(stripped)
    except json.JSONDecodeError as raw_exc:
        last_err: Exception = raw_exc
    else:
        if isinstance(parsed_raw, dict):
            return parsed_raw
        raise _BareSchemaValidationError(
            f"Expected top-level JSON object in Bare-GPT response, got {type(parsed_raw).__name__}"
        )

    # 2. Try fenced Markdown JSON blocks; if a fenced block parses as valid non-dict JSON, reject immediately
    fenced_blocks = [m.group(1).strip() for m in _FENCED_JSON_RE.finditer(stripped) if m.group(1).strip()]
    for inner in fenced_blocks:
        try:
            parsed_fenced = json.loads(inner)
        except json.JSONDecodeError as exc:
            last_err = exc
            continue
        if isinstance(parsed_fenced, dict):
            return parsed_fenced
        raise _BareSchemaValidationError(
            f"Expected fenced JSON object in Bare-GPT response, got {type(parsed_fenced).__name__}"
        )

    # 3. Prose wrapper fallback: only if raw/fenced text was not valid JSON and not an array wrapper
    if not fenced_blocks and not stripped.startswith("["):
        balanced = _extract_balanced_json_object(stripped)
        if balanced:
            try:
                parsed_bal = json.loads(balanced)
            except json.JSONDecodeError as exc:
                last_err = exc
            else:
                if isinstance(parsed_bal, dict):
                    return parsed_bal
                raise _BareSchemaValidationError(
                    f"Expected JSON object in Bare-GPT response, got {type(parsed_bal).__name__}"
                )

    if isinstance(last_err, json.JSONDecodeError):
        raise last_err
    raise ValueError(str(last_err))


class _BareSchemaValidationError(ValueError):
    """Raised when parsed JSON fails the Bare-GPT structured output schema."""


class BareCallJournal:
    """Durable per-stream intent, raw-attempt, and call-receipt journal for fail-closed `--resume`."""

    def __init__(self, out_dir: Path, stream_key: str) -> None:
        self.calls_dir = out_dir / "checkpoints" / "calls" / stream_key
        self.intents_dir = out_dir / "checkpoints" / "intents" / stream_key
        self.raw_dir = out_dir / "raw_events" / stream_key
        self.calls_dir.mkdir(parents=True, exist_ok=True)
        self.intents_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def save_intent(self, seq: int, payload: Mapping[str, Any]) -> None:
        path = self.intents_dir / f"i{seq:04d}.json"
        write_json_checkpoint(path, dict(payload), base=path, allow_nan=False)
        _fsync_directory(path.parent)

    def load_intents(self) -> list[dict[str, Any]]:
        return [read_json_checkpoint(p) for p in sorted(self.intents_dir.glob("i*.json"))]

    def save_call(self, seq: int, payload: Mapping[str, Any]) -> None:
        path = self.calls_dir / f"c{seq:04d}.json"
        write_json_checkpoint(path, dict(payload), base=path, allow_nan=False)
        _fsync_directory(path.parent)

    def load_calls(self) -> list[dict[str, Any]]:
        return [read_json_checkpoint(p) for p in sorted(self.calls_dir.glob("c*.json"))]

    def load_raw_attempts(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for p in sorted(self.raw_dir.glob("*.json")):
            obj = read_json_checkpoint(p)
            if isinstance(obj, dict):
                events.append(obj)
        return events

    def inspect_uncommitted_state(self) -> dict[str, Any]:
        """Audit intents and raw attempts against committed call receipts for fail-closed conservation."""
        calls = self.load_calls()
        committed_uuids: set[str] = set()
        for item in calls:
            rec = item.get("receipt") if isinstance(item, Mapping) and "receipt" in item else item
            if isinstance(rec, Mapping) and rec.get("call_uuid"):
                committed_uuids.add(str(rec["call_uuid"]))
        unresolved_intents = [
            it
            for it in self.load_intents()
            if str(it.get("call_uuid", "")) not in committed_uuids
            and str(it.get("status", "in_flight")) != "committed"
        ]
        orphaned_raw_attempts = [
            ev
            for ev in self.load_raw_attempts()
            if str(ev.get("call_uuid", "")) not in committed_uuids
        ]
        return {
            "committed_uuids": committed_uuids,
            "unresolved_intents": unresolved_intents,
            "orphaned_raw_attempts": orphaned_raw_attempts,
        }


class IsolatedBareGPTClient(IsolatedGPTTheoryProposer):
    """Reuses `IsolatedGPTTheoryProposer`'s `bwrap` sandbox & `cost_policy` conservation with Bare-GPT schemas."""

    _build_output_schema = staticmethod(build_bare_gpt_output_json_schema)
    _build_instructions = staticmethod(build_bare_gpt_instructions)
    _request_file_ending = "\n"

    @staticmethod
    def _serialize_request_payload(obj: Any) -> str:
        return json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def _failure_status(exc: Exception) -> str:
        if isinstance(exc, _BareSchemaValidationError):
            return "schema_invalid"
        return IsolatedGPTTheoryProposer._failure_status(exc)

    def _recover_uncommitted_calls(
        self,
        *,
        mode: str,
        model: str,
        reasoning_effort: str,
        run_id: str,
        arm: str,
        saved_raw: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Recover interrupted pre-dispatch intents and raw attempts deterministically without re-dispatching."""
        output_schema = self._build_output_schema()
        committed_uuids: set[str] = set()
        max_seq = 0
        for item in saved_raw:
            rec = item.get("receipt") if isinstance(item, Mapping) and "receipt" in item else item
            if isinstance(rec, Mapping):
                if rec.get("call_uuid"):
                    committed_uuids.add(str(rec["call_uuid"]))
                max_seq = max(max_seq, int(rec.get("call_seq", 0) or 0))

        intents_by_uuid: dict[str, dict[str, Any]] = {}
        for it in self.journal.load_intents():
            cu = str(it.get("call_uuid", ""))
            if cu and cu not in committed_uuids:
                intents_by_uuid[cu] = it
                max_seq = max(max_seq, int(it.get("call_seq", 0) or 0))

        raw_by_uuid: dict[str, list[dict[str, Any]]] = {}
        for ev in self.journal.load_raw_attempts():
            cu = str(ev.get("call_uuid", ""))
            if cu and cu not in committed_uuids:
                raw_by_uuid.setdefault(cu, []).append(ev)

        uncommitted_uuids = sorted(
            set(intents_by_uuid) | set(raw_by_uuid),
            key=lambda cu: (
                int((intents_by_uuid.get(cu) or {}).get("call_seq", 0) or 0),
                cu,
            ),
        )
        recovered_items: list[dict[str, Any]] = []
        for cu in uncommitted_uuids:
            intent = intents_by_uuid.get(cu) or {}
            # Deduplicate repeated raw events for the same attempt_uuid (prefer event with known status/usage)
            dedup_atts: dict[str, dict[str, Any]] = {}
            for ev in raw_by_uuid.get(cu, []):
                au = str(ev.get("attempt_uuid") or uuid4().hex)
                prev = dedup_atts.get(au)
                if prev is None or (bool(ev.get("status")) and not bool(prev.get("status"))):
                    dedup_atts[au] = ev
            atts = sorted(dedup_atts.values(), key=lambda a: int(a.get("attempt_index", 0) or 0))

            rec_seq = int(intent.get("call_seq") or (atts[0].get("call_seq") if atts else 0) or (max_seq + 1))
            max_seq = max(max_seq, rec_seq)
            req_sha = str(intent.get("request_sha256") or (atts[0].get("request_sha256") if atts else ""))
            ctx_sha = str(intent.get("base_theory_sha256") or (atts[0].get("base_theory_sha256") if atts else ""))
            call_tag = str(intent.get("call_tag") or (atts[0].get("evidence_id") if atts else f"recovered_c{rec_seq:04d}"))
            step_idx = int(intent.get("step_index") or (atts[0].get("step_index") if atts else 0) or 0)
            domain_tag = str(intent.get("domain_tag") or (atts[0].get("domain") if atts else "recovered"))
            started_utc = str(intent.get("started_at_utc") or datetime.now(timezone.utc).isoformat())
            ended_utc = datetime.now(timezone.utc).isoformat()

            known_usages = [
                a["known_usage"]
                for a in atts
                if bool(a.get("usage_known")) and isinstance(a.get("known_usage"), Mapping)
            ]
            dispatched_att_uuids: list[str] = [
                str(x) for x in (intent.get("dispatched_attempt_uuids") or ()) if str(x)
            ]
            active_att_uuid = str(intent.get("active_attempt_uuid") or "")
            if active_att_uuid and active_att_uuid not in dispatched_att_uuids:
                dispatched_att_uuids.append(active_att_uuid)
            missing_dispatched = [au for au in dispatched_att_uuids if au not in dedup_atts]
            unknown_count = (len(atts) - len(known_usages)) + len(missing_dispatched)
            if not atts and not missing_dispatched:
                unknown_count = 1
            all_known = bool(atts) and unknown_count == 0

            prompt_tok = sum(int(u.get("input_tokens", 0)) for u in known_usages)
            cached_tok = sum(int(u.get("cached_input_tokens", 0)) for u in known_usages)
            comp_tok = sum(int(u.get("output_tokens", 0)) for u in known_usages)
            scored = cost_policy.score_single_call_usage(
                prompt_tokens=prompt_tok,
                cached_tokens=cached_tok,
                completion_tokens=comp_tok,
                wall_ms=0.0,
            )
            cost_units = compute_scope1_v2_cost_units(
                prompt_tokens=scored["prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
            )

            rec_status = "unknown_usage"
            rec_err = "Interrupted in-flight call without known usage receipt"
            rec_parsed: dict[str, Any] | None = None

            if all_known:
                last_att = atts[-1]
                try:
                    if mode == "mock":
                        rm = last_att.get("mock_response_json")
                        if isinstance(rm, Mapping) and isinstance(rm.get("response"), Mapping):
                            cand = dict(rm["response"])
                            if bridge._matches_output_schema(cand, output_schema):
                                rec_parsed = cand
                                rec_status = "ok"
                                rec_err = ""
                    else:
                        if (
                            not bool(last_att.get("timed_out"))
                            and int(last_att.get("returncode") or 0) == 0
                            and last_att.get("bwrap_kernel_isolated") is True
                            and not last_att.get("response_read_error")
                            and isinstance(last_att.get("response"), str)
                        ):
                            cand = _parse_bare_live_json_response(last_att["response"])
                            if bridge._matches_output_schema(cand, output_schema):
                                rec_parsed = cand
                                rec_status = "ok"
                                rec_err = ""
                except Exception as exc:  # noqa: BLE001
                    rec_parsed = None
                    rec_err = f"Recovered raw attempt parse error: {type(exc).__name__}: {exc}"

                if rec_parsed is None:
                    rec_status = str(last_att.get("status") or "interrupted_known_usage")
                    if rec_status == "ok":
                        rec_status = "interrupted_known_usage"
                    rec_err = str(last_att.get("error_message") or rec_err or "Interrupted known-usage attempt")

            dom_exprs = (rec_parsed or {}).get("domain_expressions") or []
            receipt = ProposerCallReceipt(
                call_seq=rec_seq,
                call_uuid=cu,
                run_id=run_id,
                arm=arm,
                evidence_id=call_tag,
                step_index=step_idx,
                domain=domain_tag,
                base_theory_sha256=ctx_sha,
                sandbox_dir=str(intent.get("sandbox_dir") or ""),
                model=model,
                reasoning_effort=reasoning_effort,
                status=rec_status,
                attempt_count=max(len(atts), 1),
                usage_known=all_known,
                usage_unknown_attempt_count=int(unknown_count),
                attempt_receipts=atts,
                observation_digest=ctx_sha,
                mode=mode,
                prompt_tokens=scored["prompt_tokens"],
                uncached_prompt_tokens=scored["uncached_prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
                total_tokens=scored["total_tokens"],
                proxy_v1_u_025c_1o=scored["proxy_v1_u_025c_1o"],
                proxy_v2_u_010c_4o=scored["proxy_v2_u_010c_4o"],
                scope1_v2_cost_units=cost_units,
                wall_ms=0.0,
                raw_patches_returned=len(dom_exprs),
                valid_patches_parsed=len(dom_exprs) if rec_status == "ok" else 0,
                rejected_patches_count=0,
                scientific_rationale=str((rec_parsed or {}).get("scientific_rationale", "")),
                proposed_patches=(),
                bwrap_kernel_isolated=any(bool(a.get("bwrap_kernel_isolated")) for a in atts),
                error_message=rec_err,
                request_sha256=req_sha,
                started_at_utc=started_utc,
                ended_at_utc=ended_utc,
            )
            item_payload = {
                "receipt": receipt.to_dict(),
                "parsed_response": rec_parsed,
                "recovered_from_raw_attempt": True,
            }
            self.journal.save_call(rec_seq, item_payload)
            if cu in intents_by_uuid:
                self.journal.save_intent(
                    rec_seq,
                    {
                        **intent,
                        "status": "committed" if all_known else "paused_unknown_usage",
                        "recovered_at_utc": ended_utc,
                    },
                )
            recovered_items.append(item_payload)
        return recovered_items

    def __init__(
        self,
        *,
        arm: str,
        model: str,
        reasoning_effort: str,
        mode: str,
        run_id: str,
        journal: BareCallJournal,
        forbidden_strings: tuple[str, ...],
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = 1,
        extra_codex_args: Sequence[str] = (),
        mock_response_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
        use_bwrap_isolation: bool = True,
        keep_sandbox_for_audit: bool = False,
    ) -> None:
        eff_mock = (make_bare_gpt_mock_response_fn() if mock_response_fn is None else mock_response_fn) if mode == "mock" else None
        self.journal = journal
        saved_raw = journal.load_calls()
        recovered = self._recover_uncommitted_calls(
            mode=mode,
            model=model,
            reasoning_effort=reasoning_effort,
            run_id=run_id,
            arm=arm,
            saved_raw=saved_raw,
        )
        all_saved = saved_raw + recovered
        self._saved_responses_by_req: dict[str, dict[str, Any]] = {}
        prior_receipts: list[dict[str, Any]] = []
        for item in all_saved:
            rec_dict = dict(item["receipt"]) if "receipt" in item else dict(item)
            prior_receipts.append(rec_dict)
            req_sha = str(rec_dict.get("request_sha256", ""))
            if (
                req_sha
                and rec_dict.get("status") == "ok"
                and bool(rec_dict.get("usage_known", False))
                and int(rec_dict.get("usage_unknown_attempt_count", 0)) == 0
                and isinstance(item.get("parsed_response"), dict)
            ):
                self._saved_responses_by_req[req_sha] = deepcopy(item["parsed_response"])

        super().__init__(
            arm=arm,
            allowed_operations=("NoChange",),
            model=model,
            reasoning_effort=reasoning_effort,
            timeout_seconds=float(timeout_seconds),
            extra_codex_args=extra_codex_args,
            max_retries=int(max_retries),
            max_patches=4,
            run_id=run_id,
            keep_sandbox_for_audit=keep_sandbox_for_audit,
            use_bwrap_isolation=use_bwrap_isolation,
            canary_forbidden_strings=forbidden_strings,
            mock_response_fn=eff_mock,
            mode=mode,
            pause_on_infra_failure=True,
            raw_events_dir=journal.raw_dir,
            prior_call_receipts=prior_receipts,
        )
        self.LogicalReuses = 0
        self.captured_requests: list[dict[str, Any]] = []

    def invoke_bare_call(
        self,
        *,
        call_tag: str,
        step_index: int,
        domain_tag: str,
        public_context: dict[str, Any],
        extra_forbidden_strings: tuple[str, ...] = (),
        replay_receipt: ProposerCallReceipt | None = None,
    ) -> dict[str, Any]:
        """Execute (or deterministically replay on `--resume`) one isolated Bare-GPT LLM call."""
        bad_unknown = next(
            (r for r in self.call_receipts if (not r.usage_known) or int(r.usage_unknown_attempt_count) > 0),
            None,
        )
        if bad_unknown is not None:
            raise InfraExecutionPausedError(
                "unknown_usage_unbounded: prior interrupted attempt has unaccounted usage",
                bad_unknown,
                bad_unknown.attempt_receipts[-1] if bad_unknown.attempt_receipts else None,
            )

        output_schema = self._build_output_schema()
        instructions_txt = self._build_instructions(self.arm)
        ctx_json = self._serialize_request_payload(public_context)
        schema_json = self._serialize_request_payload(output_schema)
        req_sha = hashlib.sha256((instructions_txt + "\0" + schema_json + "\0" + ctx_json).encode("utf-8")).hexdigest()
        ctx_sha = hashlib.sha256(ctx_json.encode("utf-8")).hexdigest()

        if replay_receipt is not None and (
            replay_receipt.request_sha256 != req_sha or req_sha not in self._saved_responses_by_req
        ):
            raise InfraExecutionPausedError("External resume request cannot be replayed", replay_receipt, None)
        if req_sha in self._saved_responses_by_req:
            self.logical_cache_reuses += 1
            return deepcopy(self._saved_responses_by_req[req_sha])

        self._call_seq += 1
        call_seq = self._call_seq
        call_uuid = uuid4().hex
        started_utc = datetime.now(timezone.utc).isoformat()
        t0 = time.perf_counter()

        sandbox_dir = Path(
            tempfile.mkdtemp(
                prefix=f"hegel_u3_bare_sandbox_{self.run_id}_c{call_seq:04d}_",
                dir=tempfile.gettempdir(),
            )
        )
        self.last_sandbox_dir = sandbox_dir

        call_attempts: list[dict[str, Any]] = []
        dispatched_attempt_uuids: list[str] = []
        call_error: Exception | None = None
        status = "ok"
        err_msg = ""
        parsed_resp: dict[str, Any] = {
            "scientific_rationale": "",
            "domain_expressions": [],
            "transfer_expressions": [],
        }

        intent_payload = {
            "call_seq": call_seq,
            "call_uuid": call_uuid,
            "request_sha256": req_sha,
            "base_theory_sha256": ctx_sha,
            "call_tag": call_tag,
            "step_index": int(step_index),
            "domain_tag": domain_tag,
            "sandbox_dir": str(sandbox_dir),
            "started_at_utc": started_utc,
            "status": "in_flight",
        }

        try:
            write_text_incrementally(sandbox_dir / "public_context.json", ctx_json + self._request_file_ending)
            (sandbox_dir / "patch_schema.json").write_text(schema_json + self._request_file_ending, encoding="utf-8")
            (sandbox_dir / "instructions.txt").write_text(instructions_txt + self._request_file_ending, encoding="utf-8")

            verify_sandbox_isolation(
                sandbox_dir,
                current_step_index=step_index,
                extra_forbidden_strings=tuple(dict.fromkeys((*self.canary_forbidden_strings, *extra_forbidden_strings))),
            )
            self.captured_requests.append(
                {
                    "call_seq": call_seq,
                    "call_tag": call_tag,
                    "instructions_txt": instructions_txt,
                    "schema_json": schema_json,
                    "ctx_json": ctx_json,
                }
            )

            # Persist durable pre-dispatch intent BEFORE any external/mock call runs
            self.journal.save_intent(call_seq, intent_payload)

            max_total_attempts = 1 + self.max_retries
            for attempt_idx in range(max_total_attempts):
                attempt_uuid = uuid4().hex
                dispatched_attempt_uuids.append(attempt_uuid)
                self.journal.save_intent(
                    call_seq,
                    {
                        **intent_payload,
                        "status": "in_flight",
                        "active_attempt_index": attempt_idx + 1,
                        "active_attempt_uuid": attempt_uuid,
                        "dispatched_attempt_uuids": list(dispatched_attempt_uuids),
                    },
                )
                transport_error: Exception | None = None
                output = bridge._CliAttemptOutput()
                usage: dict[str, Any] | None = None
                raw_mock: Any = None
                cli_errors: list[str] = []
                try:
                    if self.mock_response_fn is not None:
                        raw_mock = self.mock_response_fn(sandbox_dir, public_context)
                        if isinstance(raw_mock, Mapping) and isinstance(raw_mock.get("usage"), Mapping):
                            u_raw = raw_mock["usage"]
                            usage = self._usage_fields(
                                int(u_raw.get("prompt_tokens", 0)),
                                int(u_raw.get("cached_tokens", 0)),
                                int(u_raw.get("completion_tokens", 0)),
                            )
                    else:
                        (sandbox_dir / "last_message.json").unlink(missing_ok=True)
                        output = self._invoke_codex_sandbox(sandbox_dir=sandbox_dir, stdin_payload=ctx_json)
                        a_in, a_ca, a_out, saw_usage, cli_errors = self._parse_codex_jsonl_events(output.stdout)
                        if saw_usage:
                            usage = self._usage_fields(a_in, a_ca, a_out)
                except Exception as exc:  # noqa: BLE001
                    transport_error = exc

                attempt: dict[str, Any] = {
                    "call_seq": call_seq,
                    "call_uuid": call_uuid,
                    "attempt_uuid": attempt_uuid,
                    "attempt_index": attempt_idx + 1,
                    "evidence_id": call_tag,
                    "step_index": int(step_index),
                    "domain": domain_tag,
                    "base_theory_sha256": ctx_sha,
                    "request_sha256": req_sha,
                    "known_usage": usage,
                    "usage_known": usage is not None,
                    "scope1_v2_cost_units": usage["scope1_v2_cost_units"] if usage else 0.0,
                    "returncode": output.returncode,
                    "timed_out": output.timed_out,
                    "bwrap_kernel_isolated": output.bwrap_kernel_isolated,
                }
                call_attempts.append(attempt)
                self.attempt_receipts.append(attempt)
                raw_event = {
                    **attempt,
                    **asdict(output),
                    "transport_error": repr(transport_error) if transport_error else "",
                }
                if self.mode == "mock" and raw_mock is not None:
                    raw_event["mock_response"] = repr(raw_mock)
                    if isinstance(raw_mock, Mapping):
                        try:
                            json.dumps(raw_mock)
                            raw_event["mock_response_json"] = dict(raw_mock)
                        except TypeError:
                            pass
                self._persist_attempt_event(attempt, raw_event)

                if isinstance(transport_error, AssertionError):
                    status, err_msg = "exception", str(transport_error)
                    attempt.update(status=status, error_message=err_msg)
                    raise transport_error

                status, err_msg = "ok", ""
                try:
                    if transport_error is not None:
                        raise transport_error
                    if self.mode == "mock":
                        if not isinstance(raw_mock, Mapping) or "response" not in raw_mock:
                            raise ValueError("Mock bare response must return {'response': ..., 'usage': ...}")
                        cand_parsed = dict(raw_mock["response"])
                        if not bridge._matches_output_schema(cand_parsed, output_schema):
                            raise _BareSchemaValidationError("Mock response violated Bare-GPT structured output schema")
                        if usage is None:
                            u_raw = raw_mock.get("usage") or {}
                            usage = self._usage_fields(
                                int(u_raw.get("prompt_tokens", 0)),
                                int(u_raw.get("cached_tokens", 0)),
                                int(u_raw.get("completion_tokens", 0)),
                            )
                            attempt.update(
                                known_usage=usage,
                                usage_known=True,
                                scope1_v2_cost_units=usage["scope1_v2_cost_units"],
                            )
                        parsed_resp = cand_parsed
                    else:
                        if output.bwrap_kernel_isolated is not True:
                            status = "isolation_error"
                            raise RuntimeError(
                                f"Live Bare-GPT call completed without strict bwrap kernel isolation "
                                f"(bwrap_kernel_isolated={output.bwrap_kernel_isolated!r})"
                            )
                        if output.timed_out:
                            raise subprocess.TimeoutExpired("codex", self.timeout_seconds)
                        if output.returncode:
                            detail = "; ".join(cli_errors) or output.stderr.strip()[-400:]
                            raise subprocess.CalledProcessError(output.returncode, "codex", stderr=detail)
                        if output.response_read_error:
                            raise ValueError(output.response_read_error)
                        if output.response is None:
                            raise ValueError("Codex produced no --output-last-message file")
                        cand_parsed = _parse_bare_live_json_response(output.response)
                        if not bridge._matches_output_schema(cand_parsed, output_schema):
                            raise _BareSchemaValidationError(
                                "Codex response does not match Bare-GPT structured output schema"
                            )
                        if usage is None:
                            status = "unknown_usage"
                            raise ValueError("Codex returned no parseable usage")
                        parsed_resp = cand_parsed
                except Exception as exc:  # noqa: BLE001
                    call_error = exc
                    if status not in {"unknown_usage", "isolation_error"}:
                        status = self._failure_status(exc)
                    err_msg = f"{type(exc).__name__}: {exc}"
                    attempt.update(status=status, error_message=err_msg)
                    if (
                        self.mode == "live"
                        and attempt_idx + 1 < max_total_attempts
                        and status in {"timeout", "cli_error", "exception", "malformed_json", "schema_invalid"}
                        and usage is not None
                    ):
                        time.sleep(0.5)
                        continue
                    break
                else:
                    call_error = None
                    attempt.update(status="ok", error_message="")
                    break

            if call_error is not None:
                raise call_error
        except AssertionError:
            raise
        except Exception as exc:  # noqa: BLE001
            call_error = exc
            if status == "ok":
                status = self._failure_status(exc)
                err_msg = f"{type(exc).__name__}: {exc}"
        finally:
            known = [att["known_usage"] for att in call_attempts if att["usage_known"]]
            recorded_att_uuids = {str(att.get("attempt_uuid", "")) for att in call_attempts}
            missing_dispatched = [au for au in dispatched_attempt_uuids if au not in recorded_att_uuids]
            unknown_att_count = (len(call_attempts) - len(known)) + len(missing_dispatched)
            if missing_dispatched:
                status = "unknown_usage"
                err_msg = err_msg or (
                    f"Interrupted in-flight attempt(s) with unknown usage: {missing_dispatched}"
                )
            prompt_tok = sum(u["input_tokens"] for u in known)
            cached_tok = sum(u["cached_input_tokens"] for u in known)
            comp_tok = sum(u["output_tokens"] for u in known)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            ended_utc = datetime.now(timezone.utc).isoformat()
            scored = cost_policy.score_single_call_usage(
                prompt_tokens=prompt_tok,
                cached_tokens=cached_tok,
                completion_tokens=comp_tok,
                wall_ms=wall_ms,
            )
            cost_units = compute_scope1_v2_cost_units(
                prompt_tokens=scored["prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
            )
            dom_exprs = parsed_resp.get("domain_expressions") or []
            total_att_count = len(call_attempts) + len(missing_dispatched)
            receipt = ProposerCallReceipt(
                call_seq=call_seq,
                call_uuid=call_uuid,
                run_id=self.run_id,
                arm=self.arm,
                evidence_id=call_tag,
                step_index=int(step_index),
                domain=domain_tag,
                base_theory_sha256=ctx_sha,
                sandbox_dir=str(sandbox_dir),
                model=self.model,
                reasoning_effort=self.reasoning_effort,
                status=status,
                attempt_count=total_att_count,
                usage_known=bool(known) and (unknown_att_count == 0),
                usage_unknown_attempt_count=unknown_att_count,
                attempt_receipts=call_attempts,
                observation_digest=ctx_sha,
                mode=self.mode,
                prompt_tokens=scored["prompt_tokens"],
                uncached_prompt_tokens=scored["uncached_prompt_tokens"],
                cached_tokens=scored["cached_tokens"],
                completion_tokens=scored["completion_tokens"],
                total_tokens=scored["total_tokens"],
                proxy_v1_u_025c_1o=scored["proxy_v1_u_025c_1o"],
                proxy_v2_u_010c_4o=scored["proxy_v2_u_010c_4o"],
                scope1_v2_cost_units=cost_units,
                wall_ms=scored["wall_ms"],
                raw_patches_returned=len(dom_exprs),
                valid_patches_parsed=len(dom_exprs) if status == "ok" else 0,
                rejected_patches_count=0,
                scientific_rationale=str(parsed_resp.get("scientific_rationale", "")),
                proposed_patches=(),
                bwrap_kernel_isolated=(
                    all(a["bwrap_kernel_isolated"] is True for a in call_attempts)
                    if (call_attempts and not missing_dispatched)
                    else False
                ),
                error_message=err_msg,
                request_sha256=req_sha,
                started_at_utc=started_utc,
                ended_at_utc=ended_utc,
            )
            self.call_receipts.append(receipt)
            self.journal.save_call(
                call_seq,
                {
                    "receipt": receipt.to_dict(),
                    "parsed_response": parsed_resp if status == "ok" else None,
                },
            )
            self.journal.save_intent(
                call_seq,
                {
                    **intent_payload,
                    "dispatched_attempt_uuids": list(dispatched_attempt_uuids),
                    "missing_dispatched_attempt_uuids": list(missing_dispatched),
                    "status": "committed" if unknown_att_count == 0 else "paused_unknown_usage",
                    "ended_at_utc": ended_utc,
                },
            )
            if not self.keep_sandbox_for_audit and sandbox_dir.exists():
                shutil.rmtree(sandbox_dir, ignore_errors=True)

        if call_error is not None:
            raise InfraExecutionPausedError(
                err_msg,
                receipt,
                call_attempts[-1] if call_attempts else None,
            ) from call_error

        if receipt.usage_known and receipt.usage_unknown_attempt_count == 0:
            self._saved_responses_by_req[req_sha] = deepcopy(parsed_resp)
        return parsed_resp


# ============================================================================
# 5. Per-Stream Execution (`Bare_GPT_Direct` & `Bare_GPT_SelfRefine`)
# ============================================================================


def execute_bare_stream(
    spec: u3.LineageSpec,
    arm: str,
    *,
    protocol: Mapping[str, Any],
    out_dir: Path,
    mock_response_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
    use_bwrap_isolation: bool = True,
    assigned_account: str | None = None,
) -> tuple[dict[str, Any], IsolatedBareGPTClient]:
    """Execute one `(lineage, arm)` stream (`Bare_GPT_Direct` or `Bare_GPT_SelfRefine`)."""
    if arm not in BARE_GPT_ARMS:
        raise ValueError(f"Unsupported Bare-GPT arm {arm!r} (expected one of {BARE_GPT_ARMS})")
    u3.assert_lineage_neutral_and_split(spec)
    stream_key = f"{spec.lineage_id}__{arm}"
    journal = BareCallJournal(out_dir, stream_key)
    run_id = hashlib.sha256(f"{protocol['run_nonce']}:{stream_key}".encode("utf-8")).hexdigest()[:16]
    client = IsolatedBareGPTClient(
        arm=arm,
        model=str(protocol["model"]),
        reasoning_effort=str(protocol["reasoning_effort"]),
        mode=str(protocol["transport_mode"]),
        run_id=run_id,
        journal=journal,
        forbidden_strings=lineage_forbidden_strings(spec),
        timeout_seconds=float(protocol.get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS)),
        max_retries=int(protocol.get("max_retries_per_call", 1)),
        mock_response_fn=mock_response_fn,
        use_bwrap_isolation=use_bwrap_isolation,
    )

    all_obs_with_gen: list[tuple[int, WorldObservation]] = [
        (g_i, obs) for g_i, gen in enumerate(spec.explore) for obs in gen
    ]
    all_obs: list[WorldObservation] = [obs for _, obs in all_obs_with_gen]
    max_step_all = max((int(obs.step_index) for obs in all_obs), default=0)

    state = BareModelState(domain_models={}, transfer_templates=[])
    round_records: list[dict[str, Any]] = []
    ever_passed_eids: set[str] = set()
    currently_passing_eids: set[str] = set()
    forgetting_events_count = 0
    status = "completed"
    pause_reason: str | None = None

    try:
        if arm == "Bare_GPT_Direct":
            pub_ctx = build_bare_public_context(
                arm=arm,
                lineage_id=spec.lineage_id,
                observations_by_gen=spec.explore,
                generation_index=spec.generations - 1,
                refine_round=0,
                remaining_calls=1,
            )
            parsed = client.invoke_bare_call(
                call_tag=f"{spec.lineage_id}__direct__all",
                step_index=max_step_all,
                domain_tag="all_explore",
                public_context=pub_ctx,
            )
            state, parse_errs = update_bare_state_from_response(
                None, parsed, all_obs, merge_prior_domains=False
            )
            train_eval = evaluate_explore_observations(state, all_obs_with_gen, parse_errors=parse_errs)
            for b_rep in train_eval["batches"]:
                if b_rep["passed"]:
                    ever_passed_eids.add(str(b_rep["evidence_id"]))
            round_records.append(
                {
                    "generation_index": spec.generations - 1,
                    "refine_round": 0,
                    "n_batches": train_eval["n_batches"],
                    "n_passed": train_eval["n_passed"],
                    "pass_rate": train_eval["pass_rate"],
                    "state_digest": state.state_digest(),
                }
            )
        else:
            per_lid_caps = protocol.get("per_lineage_max_calls") or {}
            base_max_calls = int(protocol.get("max_calls_per_lineage", DEFAULT_MAX_CALLS_PER_LINEAGE))
            max_calls_lineage = max(1, int(per_lid_caps.get(spec.lineage_id, base_max_calls)))
            base_rounds = max(1, int(protocol.get("self_refine_rounds", DEFAULT_SELF_REFINE_ROUNDS)))
            if protocol.get("call_budget_mode", "fixed") != "fixed" or max_calls_lineage > base_rounds * max(1, spec.generations):
                self_refine_rounds = max(base_rounds, math.ceil(max_calls_lineage / max(1, spec.generations)))
            else:
                self_refine_rounds = base_rounds
            calls_dispatched = 0
            last_feedback: list[dict[str, Any]] = []

            for g_idx in range(spec.generations):
                if calls_dispatched >= max_calls_lineage:
                    break
                obs_prefix_gens = spec.explore[: g_idx + 1]
                obs_prefix_with_gen = [
                    (gg, o) for gg, gen_list in enumerate(obs_prefix_gens) for o in gen_list
                ]
                obs_prefix = [o for _, o in obs_prefix_with_gen]
                step_max_g = max((int(o.step_index) for o in obs_prefix), default=0)

                # Reserve 1 call per remaining future generation when budget permits so late generations aren't starved;
                # on the final generation in matched-budget mode, allow unused calls from earlier early-exits to roll over.
                remaining_future_gens = max(0, spec.generations - 1 - g_idx)
                available_now = max_calls_lineage - calls_dispatched
                if remaining_future_gens == 0 and protocol.get("call_budget_mode", "fixed") != "fixed":
                    gen_round_cap = available_now
                elif available_now > remaining_future_gens:
                    gen_round_cap = min(self_refine_rounds, available_now - remaining_future_gens)
                else:
                    gen_round_cap = min(self_refine_rounds, available_now)

                # Re-evaluate carried-over state on newly arrived generation batches before round 0
                if g_idx > 0 and state.domain_models:
                    pre_eval = evaluate_explore_observations(state, obs_prefix_with_gen)
                    last_feedback = pre_eval["batches"]

                for r_idx in range(gen_round_cap):
                    remaining_calls = max_calls_lineage - calls_dispatched
                    if remaining_calls <= 0:
                        break
                    pub_ctx = build_bare_public_context(
                        arm=arm,
                        lineage_id=spec.lineage_id,
                        observations_by_gen=obs_prefix_gens,
                        generation_index=g_idx,
                        refine_round=r_idx,
                        remaining_calls=remaining_calls,
                        current_state=state if (g_idx > 0 or r_idx > 0) else None,
                        residual_feedback=last_feedback if (g_idx > 0 or r_idx > 0) else (),
                    )
                    parsed = client.invoke_bare_call(
                        call_tag=f"{spec.lineage_id}__sr__g{g_idx}__r{r_idx}",
                        step_index=step_max_g,
                        domain_tag=f"gen_{g_idx}",
                        public_context=pub_ctx,
                    )
                    calls_dispatched += 1
                    state, parse_errs = update_bare_state_from_response(
                        state, parsed, obs_prefix, merge_prior_domains=True
                    )
                    train_eval = evaluate_explore_observations(state, obs_prefix_with_gen, parse_errors=parse_errs)
                    last_feedback = train_eval["batches"]

                    new_passing = {str(b["evidence_id"]) for b in last_feedback if b["passed"]}
                    dropped = currently_passing_eids - new_passing
                    forgetting_events_count += len(dropped)
                    currently_passing_eids = new_passing
                    ever_passed_eids.update(new_passing)

                    round_rec = {
                        "generation_index": int(g_idx),
                        "refine_round": int(r_idx),
                        "n_batches": train_eval["n_batches"],
                        "n_passed": train_eval["n_passed"],
                        "pass_rate": train_eval["pass_rate"],
                        "forgetting_events_delta": len(dropped),
                        "state_digest": state.state_digest(),
                    }
                    round_records.append(round_rec)
                    round_ckpt = (
                        out_dir
                        / "checkpoints"
                        / "rounds"
                        / f"{spec.lineage_id}__{arm}__g{g_idx}__r{r_idx}.json"
                    )
                    write_json_checkpoint(
                        round_ckpt,
                        {"round_record": round_rec, "state": state.to_dict()},
                        base=round_ckpt,
                        allow_nan=False,
                    )
                    if train_eval["all_passed"]:
                        break
    except InfraExecutionPausedError as exc:
        raw_calls_err = [r.to_dict() for r in client.call_receipts]
        if any(u3._receipt_has_unknown_usage(c) for c in raw_calls_err):
            status = "paused_unknown_usage"
        else:
            status = "paused_cli_failure"
        pause_reason = str(exc)

    raw_calls = [r.to_dict() for r in client.call_receipts]
    uncommitted_audit = journal.inspect_uncommitted_state()
    if (
        any(u3._receipt_has_unknown_usage(c) for c in raw_calls)
        or uncommitted_audit["unresolved_intents"]
        or uncommitted_audit["orphaned_raw_attempts"]
    ):
        status = "paused_unknown_usage"
    call_ledger = u2r._u2_cost_ledger(raw_calls)
    per_lid_caps = protocol.get("per_lineage_max_calls") or {}
    eff_max_calls = (
        1
        if arm == "Bare_GPT_Direct"
        else max(1, int(per_lid_caps.get(spec.lineage_id, protocol.get("max_calls_per_lineage", DEFAULT_MAX_CALLS_PER_LINEAGE))))
    )
    scheduled_explore_rows = int(sum(len(o.y_values) for o in all_obs))

    row: dict[str, Any] = {
        "lineage_id": spec.lineage_id,
        "arm": arm,
        "status": status,
        "assigned_account": assigned_account,
        "logical_calls_executed": len(raw_calls),
        "logical_cache_reuses": int(client.logical_cache_reuses),
        "effective_max_calls_lineage": int(eff_max_calls),
        "scheduled_explore_rows": scheduled_explore_rows,
        "call_ledger": call_ledger,
        "round_records": round_records,
    }
    if pause_reason is not None:
        row["pause_reason"] = pause_reason

    if status != "completed":
        return row, client

    # Terminal explore train & historical-domain retention evaluation
    terminal_train = evaluate_explore_observations(state, all_obs_with_gen)
    term_passed_eids = {str(b["evidence_id"]) for b in terminal_train["batches"] if b["passed"]}
    prior_gen_batches = [b for b in terminal_train["batches"] if int(b["generation_index"]) < max(1, spec.generations - 1)]
    prior_gen_pass_rate = (
        round(sum(1 for b in prior_gen_batches if b["passed"]) / len(prior_gen_batches), 6)
        if prior_gen_batches
        else terminal_train["pass_rate"]
    )
    ever_validated_retention = (
        round(len(ever_passed_eids & term_passed_eids) / len(ever_passed_eids), 6)
        if ever_passed_eids
        else 1.0
    )
    # Unified historical-domain train/retention pass rate on prior-generation domains (`g < G - 1`)
    historical_retention_pass_rate = prior_gen_pass_rate

    holdout_eval = evaluate_bare_panel(state, spec.holdout)
    cross_grid_eval = (
        evaluate_bare_panel(state, list(spec.secondary_cross_grid_holdout))
        if spec.secondary_cross_grid_holdout
        else None
    )

    row.update(
        {
            "Y_terminal": holdout_eval["utility"],
            "terminal_holdout_details": holdout_eval,
            "secondary_cross_grid_utility": cross_grid_eval["utility"] if cross_grid_eval is not None else None,
            "secondary_cross_grid_details": cross_grid_eval,
            "explore_train_pass_rate": terminal_train["pass_rate"],
            "historical_retention_pass_rate": historical_retention_pass_rate,
            "ever_validated_retention_rate": ever_validated_retention,
            "forgetting_events_count": int(forgetting_events_count),
            "explore_batch_outcomes": [
                {
                    "evidence_id": b["evidence_id"],
                    "generation_index": b["generation_index"],
                    "domain": b["domain"],
                    "passed": b["passed"],
                    "rmse": b["rmse"],
                    "tolerance": b["tolerance"],
                }
                for b in terminal_train["batches"]
            ],
            "final_state": state.to_dict(),
            "final_state_digest": state.state_digest(),
        }
    )
    return row, client


# ============================================================================
# 6. Checkpoints, Manifest, Per-Account Concurrency Semaphore, & Suite Driver
# ============================================================================

SCIENTIFIC_BARE_MANIFEST_KEYS: tuple[str, ...] = (
    "design",
    "suite",
    "transport_mode",
    "u3_source_code_digest",
    "bare_runner_digest",
    "prompt_schema_digest",
    "model",
    "reasoning_effort",
    "timeout_seconds",
    "self_refine_rounds",
    "max_calls_per_lineage",
    "call_budget_mode",
    "per_lineage_max_calls",
    "panel_protocol_digest",
    "lineage_ids",
    "generations",
    "arms",
)


def _write_text_atomic(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via sibling temporary file + file fsync + os.replace + dir fsync."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{uuid4().hex}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_directory(path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _assert_path_not_inside_sealed_dir(target: Path) -> None:
    """Reject writing any file inside an already-sealed bundle directory (containing `SHA256SUMS.txt`)."""
    resolved = Path(target).resolve()
    for anc in (resolved.parent, *resolved.parent.parents):
        sums_path = anc / "SHA256SUMS.txt"
        if sums_path.is_file() or sums_path.is_symlink():
            raise u3.U3ProtocolError(
                f"Refusing to write {resolved} inside sealed bundle directory {anc} (contains SHA256SUMS.txt); "
                "pass a --comparison-output path outside the sealed bundle."
            )


def _extract_u3_budget_and_evidence(
    u3_summary_or_path: Mapping[str, Any] | Path | str,
    expected_lids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read per-lineage U3 arm-11/arm-10 call counts and active-query explore rows from a U3 summary."""
    u3_sum = (
        read_json_checkpoint(Path(u3_summary_or_path))
        if isinstance(u3_summary_or_path, (Path, str))
        else dict(u3_summary_or_path)
    )
    u3_proto = u3_sum.get("protocol") or u3_sum.get("manifest") or {}
    budget_vec = u3_proto.get("budget_vector") or {}
    pts_per_query = int(budget_vec.get("active_query_points_per_call", 3) or 3)
    target_set = set(expected_lids) if expected_lids is not None else None

    calls_11: dict[str, int] = {}
    calls_10: dict[str, int] = {}
    aq_succeeded_11: dict[str, int] = {}
    aq_rows_11: dict[str, int] = {}

    for row in u3_sum.get("streams") or ():
        lid = str(row.get("lineage_id", ""))
        arm = str(row.get("arm", ""))
        if not lid or (target_set is not None and lid not in target_set):
            continue
        costs_list = row.get("costs")
        if isinstance(costs_list, list):
            c_cnt = sum(int((g.get("call_ledger") or {}).get("call_count", 0) or 0) for g in costs_list if isinstance(g, Mapping))
        else:
            c_cnt = int((row.get("call_ledger") or {}).get("call_count", row.get("logical_calls_executed", 0)) or 0)
        if arm == "11_UnifiedCoEvolution":
            calls_11[lid] = c_cnt
            qt = row.get("query_telemetry")
            if isinstance(qt, Mapping) and "succeeded" in qt:
                succ = int(qt.get("succeeded", 0) or 0)
            elif isinstance(costs_list, list):
                succ = sum(
                    int((g.get("query_telemetry") or {}).get("succeeded", g.get("active_queries_issued", 0)) or 0)
                    for g in costs_list
                    if isinstance(g, Mapping)
                )
            else:
                succ = 0
            aq_succeeded_11[lid] = succ
            aq_rows_11[lid] = succ * pts_per_query
        elif arm == "10_StructureEvolution":
            calls_10[lid] = c_cnt

    return {
        "active_query_points_per_call": pts_per_query,
        "u3_11_calls_by_lineage": calls_11,
        "u3_10_calls_by_lineage": calls_10,
        "u3_11_active_queries_succeeded_by_lineage": aq_succeeded_11,
        "u3_11_active_query_rows_by_lineage": aq_rows_11,
        "u3_suite_overall_status": u3_sum.get("status"),
    }


def _bare_manifest_digest(protocol_or_manifest: Mapping[str, Any]) -> str:
    payload = {k: protocol_or_manifest.get(k) for k in SCIENTIFIC_BARE_MANIFEST_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def build_bare_protocol_manifest(
    specs: list[u3.LineageSpec],
    *,
    suite: str,
    transport: str,
    model: str,
    reasoning_effort: str,
    workers: int,
    max_workers_per_account: int,
    codex_accounts: tuple[str, ...] | None,
    worker_stagger_sec: float,
    timeout_seconds: float,
    self_refine_rounds: int,
    max_calls_per_lineage: int,
    call_budget_mode: str = "fixed",
    per_lineage_max_calls: Mapping[str, int] | None = None,
    arms: tuple[str, ...] = BARE_GPT_ARMS,
) -> dict[str, Any]:
    lid_caps = (
        {s.lineage_id: int(per_lineage_max_calls[s.lineage_id]) for s in specs if s.lineage_id in per_lineage_max_calls}
        if per_lineage_max_calls
        else {s.lineage_id: int(max_calls_per_lineage) for s in specs}
    )
    return {
        "design": "U3_external_bare_gpt_baseline",
        "suite": suite,
        "transport_mode": transport,
        "git_commit": u3.git_commit(),
        "u3_source_code_digest": u3.source_code_digest(),
        "bare_runner_digest": bare_runner_source_digest(),
        "prompt_schema_digest": compute_bare_prompt_schema_digest(),
        "model": model,
        "reasoning_effort": reasoning_effort,
        "timeout_seconds": float(timeout_seconds),
        "self_refine_rounds": int(self_refine_rounds),
        "max_calls_per_lineage": int(max_calls_per_lineage),
        "call_budget_mode": str(call_budget_mode),
        "per_lineage_max_calls": lid_caps,
        "max_retries_per_call": int(u3.U3_BUDGET_VECTOR["max_retries_per_call"]),
        "cost_policy_version": cost_policy.COST_POLICY_VERSION,
        "panel_protocol_digest": u3.panel_protocol_digest(specs),
        "lineage_ids": [s.lineage_id for s in specs],
        "generations": sorted({s.generations for s in specs}),
        "arms": list(arms),
        "workers": int(workers),
        "max_workers_per_account": int(max_workers_per_account),
        "codex_accounts": list(codex_accounts) if codex_accounts else None,
        "worker_stagger_sec": float(worker_stagger_sec),
    }


def _bare_resume_is_read_only(out_dir: Path, resume: bool) -> bool:
    sums_path = out_dir / "SHA256SUMS.txt"
    if sums_path.is_symlink():
        raise u3.U3ProtocolError(f"Sealed SHA256SUMS.txt rejects symlink manifest {sums_path}")
    if (
        resume
        and sums_path.is_file()
        and not out_dir.is_relative_to((_REPO_ROOT / "docs" / "evidence").resolve())
        and (out_dir / "checkpoints" / "protocol.json").is_file()
        and (out_dir / "u3_bare_gpt_summary.json").is_file()
    ):
        u3._assert_unsealed_ancestors(out_dir)
        u3._verify_sealed_sha256_manifest(out_dir)
        return True
    u3.assert_writable_output_dir(out_dir, allow_cli_resume=resume)
    return False


def _stream_checkpoint_path(out_dir: Path, lineage_id: str, arm: str) -> Path:
    return out_dir / "checkpoints" / "streams" / f"{lineage_id}__{arm}.json"


def _load_verified_bare_stream_cache(
    ckpt_path: Path,
    *,
    spec: u3.LineageSpec,
    arm: str,
    protocol: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not ckpt_path.exists():
        return None
    saved = read_json_checkpoint(ckpt_path)
    if not isinstance(saved, dict) or saved.get("status") != "completed":
        return None
    if saved.get("lineage_id") != spec.lineage_id or saved.get("arm") != arm:
        raise u3.U3ProtocolError(f"Swapped lineage/arm in Bare-GPT stream checkpoint {ckpt_path}")
    if saved.get("manifest_digest") != _bare_manifest_digest(protocol):
        raise u3.U3ProtocolError(f"Manifest digest mismatch in Bare-GPT stream checkpoint {ckpt_path}")
    rd = saved.get("result_data")
    if not isinstance(rd, dict) or rd.get("lineage_id") != spec.lineage_id or rd.get("arm") != arm:
        raise u3.U3ProtocolError(f"Malformed result_data in Bare-GPT stream checkpoint {ckpt_path}")
    state = BareModelState.from_dict(rd["final_state"])
    if state.state_digest() != rd.get("final_state_digest"):
        raise u3.U3ProtocolError(f"State digest mismatch in Bare-GPT stream checkpoint {ckpt_path}")
    re_eval = evaluate_bare_panel(state, spec.holdout)
    if abs(float(re_eval["utility"]) - float(rd["Y_terminal"])) > 1e-9:
        raise u3.U3ProtocolError(f"Holdout utility mismatch in Bare-GPT stream checkpoint {ckpt_path}")
    return rd


_BareJob = tuple[str, int, str, dict[str, Any], str, int | None]
_BARE_POOL_EXECUTOR: Any = ProcessPoolExecutor


def _bare_worker_job(job: _BareJob | tuple[str, int, str, dict[str, Any], str, int | None, str | None]) -> dict[str, Any]:
    suite, idx, arm, protocol, out_dir_str, generations, *acc_rest = job
    assigned_account = acc_rest[0] if acc_rest else None
    with u3._cli_worker_context(assigned_account):
        out_dir = Path(out_dir_str)
        sums_path = out_dir / "SHA256SUMS.txt"
        if sums_path.is_symlink() or sums_path.is_file():
            u3._verify_sealed_sha256_manifest(out_dir)
        spec = u3.build_lineage(suite, idx, generations=generations)
        ckpt = _stream_checkpoint_path(out_dir, spec.lineage_id, arm)
        cached = _load_verified_bare_stream_cache(ckpt, spec=spec, arm=arm, protocol=protocol)
        if cached is not None:
            return cached
        u3.assert_writable_output_dir(out_dir)
        row, _ = execute_bare_stream(
            spec,
            arm,
            protocol=protocol,
            out_dir=out_dir,
            assigned_account=assigned_account,
        )
        write_json_checkpoint(
            ckpt,
            {
                "cache_schema": "u3_bare_gpt_stream_cache_v1",
                "status": row["status"],
                "lineage_id": spec.lineage_id,
                "arm": arm,
                "manifest_digest": _bare_manifest_digest(protocol),
                "final_state_digest": row.get("final_state_digest", ""),
                "result_data": row,
            },
            base=ckpt,
            allow_nan=False,
        )
        return row


def resolve_bare_account_worker_limit(limit: int | None) -> int:
    """Default per-account concurrency semaphore is 8 (`0` explicitly disables per-account cap)."""
    if limit is None:
        return DEFAULT_MAX_WORKERS_PER_ACCOUNT
    if int(limit) < 0:
        raise ValueError("--max-workers-per-account must be non-negative")
    return int(limit)


def run_bare_cli_jobs(
    jobs: Sequence[_BareJob],
    run_job: Callable[..., dict[str, Any]],
    *,
    workers: int = 32,
    max_workers_per_account: int | None = DEFAULT_MAX_WORKERS_PER_ACCOUNT,
    codex_accounts: Sequence[str] | str | None = None,
    worker_stagger_sec: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Bounded worker pool with strict per-account concurrency semaphore (`<= max_workers_per_account`)."""
    accounts = u3._parse_codex_accounts(
        list(codex_accounts) if isinstance(codex_accounts, Sequence) and not isinstance(codex_accounts, str) else codex_accounts
    )
    account_limit = resolve_bare_account_worker_limit(max_workers_per_account)
    if account_limit == 0 and len(set(accounts or ())) > 1:
        raise ValueError("--max-workers-per-account must be positive when multiple --codex-accounts are configured")
    if not jobs:
        return [], {}

    account_keys: tuple[str | None, ...] = tuple(dict.fromkeys(accounts)) if accounts else (None,)
    active_counts: dict[str | None, int] = dict.fromkeys(account_keys, 0)
    peak_counts: dict[str | None, int] = dict.fromkeys(account_keys, 0)

    pool_size = max(1, min(int(workers), len(jobs)))
    if account_limit > 0:
        pool_size = min(pool_size, account_limit * len(account_keys))

    if pool_size == 1:
        seq_results: list[dict[str, Any]] = []
        for pos, job in enumerate(jobs):
            acc = account_keys[pos % len(account_keys)]
            active_counts[acc] += 1
            peak_counts[acc] = max(peak_counts[acc], active_counts[acc])
            try:
                seq_results.append(run_job((*job, acc)))
            finally:
                active_counts[acc] -= 1
        return seq_results, {(k or "default"): v for k, v in peak_counts.items()}

    shutdown_prediction_workers()
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    executor_kwargs: dict[str, Any] = {"max_workers": pool_size}
    if _BARE_POOL_EXECUTOR is ProcessPoolExecutor:
        executor_kwargs["mp_context"] = get_context("fork")
        executor_kwargs["initializer"] = r24._u24_init_io_worker

    with _BARE_POOL_EXECUTOR(**executor_kwargs) as ex:
        pending: dict[Any, tuple[int, str | None]] = {}
        next_pos = 0
        while next_pos < len(jobs) or pending:
            while next_pos < len(jobs) and len(pending) < pool_size:
                # Pick least-loaded account strictly under `account_limit`
                eligible = [
                    acc for acc in account_keys if account_limit == 0 or active_counts[acc] < account_limit
                ]
                if not eligible:
                    break
                job = jobs[next_pos]
                if 0 < next_pos < pool_size:
                    is_live = str(job[3].get("transport_mode", "")) == "live"
                    stagger = u3._worker_stagger_seconds(worker_stagger_sec, live=is_live)
                    if stagger > 0:
                        time.sleep(stagger)
                account = min(eligible, key=active_counts.__getitem__)
                # Rotate tie order by re-inserting at end of dict
                new_val = active_counts.pop(account) + 1
                active_counts[account] = new_val
                peak_counts[account] = max(peak_counts[account], new_val)
                fut = ex.submit(run_job, (*job, account))
                pending[fut] = (next_pos, account)
                next_pos += 1

            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                pos, account = pending.pop(fut)
                try:
                    results[pos] = fut.result()
                finally:
                    active_counts[account] -= 1

    peak_named = {(k or "default"): int(v) for k, v in peak_counts.items()}
    return [r for r in results if r is not None], peak_named


# ============================================================================
# 7. Exact Micro-Unit Paired Comparison Against Stage U3 Summary
# ============================================================================


def _micro_unit_paired_stats(
    vals_a: Sequence[float | Decimal],
    vals_b: Sequence[float | Decimal],
    *,
    estimand: str,
    arm_a_label: str = "11_UnifiedCoEvolution",
    arm_b_label: str = "bare_arm",
    positive_outcome_label: str = "hegel_11_superior",
    negative_outcome_label: str = "bare_gpt_superior",
) -> dict[str, Any]:
    if len(vals_a) != len(vals_b):
        raise ValueError(f"Paired vectors must have identical length ({len(vals_a)} != {len(vals_b)})")
    if not vals_a:
        return {
            "estimand": estimand,
            "n_lineages": 0,
            "per_lineage": [],
            "mean": None,
            "bootstrap": None,
            "sign_test": None,
            "wilcoxon": None,
            "mcid_005_supported": False,
        }
    interleaved = [v for pair in zip(vals_a, vals_b) for v in pair]
    units, scale = scaled_decimal_units(interleaved)
    a_units = units[0::2]
    b_units = units[1::2]
    delta_units = [ua - ub for ua, ub in zip(a_units, b_units)]
    bootstrap, low, high = scaled_paired_bootstrap_ci(delta_units, scale, full_precision_ci=True)
    sign_test = exact_sign_test_two_sided(delta_units, eps=0)
    wilcoxon = exact_wilcoxon_signed_rank(delta_units, eps=0)
    if low > 0:
        direction = positive_outcome_label
    elif high < 0:
        direction = negative_outcome_label
    else:
        direction = "inconclusive_direction"
    mean_a = round(sum(a_units) / (len(a_units) * scale), 6)
    mean_b = round(sum(b_units) / (len(b_units) * scale), 6)
    out: dict[str, Any] = {
        "estimand": estimand,
        "arm_a": arm_a_label,
        "arm_b": arm_b_label,
        "n_lineages": len(delta_units),
        "per_lineage": [round(d / scale, 6) for d in delta_units],
        "mean_arm_a": mean_a,
        "mean_arm_b": mean_b,
        f"mean_{arm_a_label}": mean_a,
        f"mean_{arm_b_label}": mean_b,
        "mean": bootstrap["mean_delta"],
        "bootstrap": bootstrap,
        "sign_test": sign_test,
        "wilcoxon": wilcoxon,
        "decision_outcome": direction,
        "mcid_005_supported": bool(low >= Fraction(1, 20)),
    }
    return out


def _extract_valid_stream_scores(
    streams: Sequence[Mapping[str, Any]],
    *,
    allowed_arms: Sequence[str],
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    y_by_arm: dict[str, dict[str, float]] = {a: {} for a in allowed_arms}
    cg_by_arm: dict[str, dict[str, float]] = {a: {} for a in allowed_arms}
    invalid_term_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in allowed_arms}
    invalid_cg_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in allowed_arms}
    dup_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in allowed_arms}
    seen_keys: set[tuple[str, str]] = set()
    allowed_set = set(allowed_arms)

    for row in streams:
        arm = str(row.get("arm", ""))
        if arm not in allowed_set:
            continue
        lid = str(row.get("lineage_id", ""))
        key = (lid, arm)
        if key in seen_keys:
            dup_by_arm[arm].append({"lineage_id": lid, "arm": arm, "reason": "duplicate_lineage_arm_row"})
            y_by_arm[arm].pop(lid, None)
            cg_by_arm[arm].pop(lid, None)
            continue
        seen_keys.add(key)

        st = str(row.get("status", ""))
        det = row.get("terminal_holdout_details")
        err_cnt = det.get("engine_error_count") if isinstance(det, Mapping) else None
        det_st = det.get("status") if isinstance(det, Mapping) else None
        yv = row.get("Y_terminal")
        if (
            st != "completed"
            or type(err_cnt) is not int
            or err_cnt != 0
            or det_st != "ok"
            or type(yv) not in (int, float)
            or not math.isfinite(float(yv))
        ):
            invalid_term_by_arm[arm].append(
                {
                    "lineage_id": lid,
                    "arm": arm,
                    "status": st,
                    "terminal_holdout_status": det_st,
                    "engine_error_count": err_cnt,
                }
            )
            continue
        y_by_arm[arm][lid] = float(yv)

        cg_v = row.get("secondary_cross_grid_utility")
        cg_det = row.get("secondary_cross_grid_details")
        if cg_det is not None or cg_v is not None:
            cg_err = cg_det.get("engine_error_count") if isinstance(cg_det, Mapping) else None
            cg_st = cg_det.get("status") if isinstance(cg_det, Mapping) else None
            if (
                not isinstance(cg_det, Mapping)
                or cg_st != "ok"
                or type(cg_err) is not int
                or cg_err != 0
                or type(cg_v) not in (int, float)
                or not math.isfinite(float(cg_v))
            ):
                invalid_cg_by_arm[arm].append(
                    {
                        "lineage_id": lid,
                        "arm": arm,
                        "status": st,
                        "secondary_cross_grid_status": cg_st,
                        "secondary_cross_grid_engine_error_count": cg_err,
                    }
                )
            else:
                cg_by_arm[arm][lid] = float(cg_v)

    return y_by_arm, cg_by_arm, invalid_term_by_arm, invalid_cg_by_arm, dup_by_arm


def _build_fairness_and_evidence_disclosure(
    bare_sum: Mapping[str, Any],
    u3_sum: Mapping[str, Any] | None,
    target_lids: Sequence[str],
) -> dict[str, Any]:
    bare_proto = bare_sum.get("protocol") or {}
    bare_calls_by_arm: dict[str, dict[str, int]] = {}
    bare_sched_rows: dict[str, int] = {}
    for row in bare_sum.get("streams") or ():
        lid = str(row.get("lineage_id", ""))
        arm = str(row.get("arm", ""))
        if not lid or (target_lids and lid not in target_lids):
            continue
        cl = row.get("call_ledger") or {}
        bare_calls_by_arm.setdefault(arm, {})[lid] = int(cl.get("call_count", row.get("logical_calls_executed", 0)) or 0)
        if isinstance(row.get("scheduled_explore_rows"), int):
            bare_sched_rows[lid] = int(row["scheduled_explore_rows"])

    disclosure: dict[str, Any] = {
        "call_budget_mode": bare_proto.get("call_budget_mode", "fixed"),
        "per_lineage_call_caps": bare_proto.get("per_lineage_max_calls") or {},
        "bare_calls_per_lineage": bare_calls_by_arm,
        "bare_scheduled_explore_rows_per_lineage": bare_sched_rows,
    }
    if u3_sum is not None:
        u3_ev = _extract_u3_budget_and_evidence(u3_sum, expected_lids=target_lids or None)
        u3_11_aq = u3_ev["u3_11_active_query_rows_by_lineage"]
        u3_11_total = {
            lid: bare_sched_rows[lid] + int(u3_11_aq.get(lid, 0))
            for lid in target_lids
            if lid in bare_sched_rows
        }
        disclosure.update(
            {
                "u3_11_calls_per_lineage": u3_ev["u3_11_calls_by_lineage"],
                "u3_10_calls_per_lineage": u3_ev["u3_10_calls_by_lineage"],
                "u3_11_active_queries_succeeded_per_lineage": u3_ev["u3_11_active_queries_succeeded_by_lineage"],
                "u3_11_active_query_rows_per_lineage": u3_11_aq,
                "u3_11_total_explore_rows_per_lineage": u3_11_total,
                "active_query_points_per_call": u3_ev["active_query_points_per_call"],
                "evidence_parity_note": (
                    "Bare-GPT arms receive the exact same public scheduled explore observations as Stage U3; "
                    "Stage U3 arm 11_UnifiedCoEvolution may additionally acquire active-query explore rows "
                    "via its own evolved policy module pi_g (zero holdout/oracle leakage)."
                ),
            }
        )
    return disclosure


def compare_bare_to_u3_summary(
    bare_summary_or_path: Mapping[str, Any] | Path | str,
    u3_summary_or_path: Mapping[str, Any] | Path | str,
) -> dict[str, Any]:
    """Compute exact micro-unit paired contrasts (`11_UnifiedCoEvolution - Bare_GPT_*`) on matched lineages."""
    bare_sum = (
        read_json_checkpoint(Path(bare_summary_or_path))
        if isinstance(bare_summary_or_path, (Path, str))
        else dict(bare_summary_or_path)
    )
    u3_sum = (
        read_json_checkpoint(Path(u3_summary_or_path))
        if isinstance(u3_summary_or_path, (Path, str))
        else dict(u3_summary_or_path)
    )

    bare_proto = bare_sum.get("protocol") or {}
    u3_proto = u3_sum.get("protocol") or u3_sum.get("manifest") or {}
    expected_bare_lids = list(bare_proto.get("lineage_ids") or ())
    expected_u3_lids = list(u3_proto.get("lineage_ids") or (u3_sum.get("factorial") or {}).get("expected_lineages") or ())
    target_lids = [lid for lid in expected_bare_lids if lid in set(expected_u3_lids)] or sorted(
        set(expected_bare_lids) & set(expected_u3_lids)
    )

    bare_suite = bare_proto.get("suite")
    u3_suite = u3_proto.get("suite")
    suite_matched = bool(bare_suite) and bare_suite == u3_suite

    bare_gens = list(bare_proto.get("generations") or ())
    u3_gens = list(u3_proto.get("generations") or ())
    generations_matched = bool(bare_gens) and bare_gens == u3_gens

    bare_panel_digest = bare_proto.get("panel_protocol_digest")
    u3_panel_digest = u3_proto.get("panel_protocol_digest")
    panel_digest_matched = bool(bare_panel_digest) and bare_panel_digest == u3_panel_digest
    protocol_parity_ok = suite_matched and generations_matched and panel_digest_matched

    bare_arms = tuple(bare_proto.get("arms") or BARE_GPT_ARMS)
    u3_all_arms = ("11_UnifiedCoEvolution", "10_StructureEvolution", "00_Frozen", "01_PolicyEvolution")
    bare_y, bare_cg, bare_inv_term, bare_inv_cg, bare_dup = _extract_valid_stream_scores(
        bare_sum.get("streams") or (), allowed_arms=bare_arms
    )
    u3_y, u3_cg, u3_inv_term, u3_inv_cg, u3_dup = _extract_valid_stream_scores(
        u3_sum.get("streams") or (), allowed_arms=u3_all_arms
    )

    def _build_arm_pair_contrast(
        u3_arm: str,
        b_arm: str,
        *,
        positive_label: str,
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        label = f"{u3_arm} - {b_arm}"
        paired_lids = [lid for lid in target_lids if lid in u3_y[u3_arm] and lid in bare_y[b_arm]]
        missing_lids = [lid for lid in target_lids if lid not in set(paired_lids)]
        dup_issues = [*u3_dup[u3_arm], *bare_dup[b_arm]]
        term_issues = [*u3_inv_term[u3_arm], *bare_inv_term[b_arm]]
        cg_issues = [*u3_inv_cg[u3_arm], *bare_inv_cg[b_arm]]

        if not protocol_parity_ok:
            term_status = "invalid_panel_mismatch"
        elif dup_issues:
            term_status = "invalid_duplicate_rows"
        elif (not target_lids) or missing_lids or term_issues:
            term_status = "invalid_incomplete_or_errored_pairs"
        else:
            term_status = "valid"

        if term_status == "valid":
            stats = _micro_unit_paired_stats(
                [u3_y[u3_arm][lid] for lid in paired_lids],
                [bare_y[b_arm][lid] for lid in paired_lids],
                estimand=label,
                arm_a_label=u3_arm,
                arm_b_label="bare_arm" if u3_arm == "11_UnifiedCoEvolution" else b_arm,
                positive_outcome_label=positive_label,
                negative_outcome_label="bare_gpt_superior",
            )
            term_entry = {
                "status": "valid",
                "complete_pairs_valid": True,
                "expected_lineages": target_lids,
                "paired_lineages": paired_lids,
                "missing_lineages": [],
                **stats,
            }
        else:
            diag = (
                _micro_unit_paired_stats(
                    [u3_y[u3_arm][lid] for lid in paired_lids],
                    [bare_y[b_arm][lid] for lid in paired_lids],
                    estimand=label,
                    arm_a_label=u3_arm,
                    arm_b_label="bare_arm" if u3_arm == "11_UnifiedCoEvolution" else b_arm,
                    positive_outcome_label=positive_label,
                    negative_outcome_label="bare_gpt_superior",
                )
                if paired_lids and protocol_parity_ok and not dup_issues
                else None
            )
            term_entry = {
                "status": term_status,
                "complete_pairs_valid": False,
                "estimand": label,
                "expected_lineages": target_lids,
                "paired_lineages": paired_lids,
                "missing_lineages": missing_lids,
                "n_lineages": len(target_lids),
                "per_lineage": None,
                "mean": None,
                "bootstrap": None,
                "sign_test": None,
                "wilcoxon": None,
                "duplicate_rows": dup_issues,
                "invalid_stream_rows": term_issues,
                "complete_case_diagnostic_only": diag,
            }

        cg_lids = [lid for lid in target_lids if lid in u3_cg[u3_arm] and lid in bare_cg[b_arm]]
        has_any_cg = bool(cg_lids or cg_issues)
        cg_entry: dict[str, Any] | None = None
        if has_any_cg:
            if not protocol_parity_ok:
                cg_status = "invalid_panel_mismatch"
            elif dup_issues:
                cg_status = "invalid_duplicate_rows"
            elif cg_issues:
                cg_status = "invalid_cross_grid_engine_error"
            elif term_status != "valid" or len(cg_lids) != len(target_lids):
                cg_status = "invalid_incomplete_or_errored_pairs"
            else:
                cg_status = "valid"

            if cg_status == "valid":
                cg_entry = {
                    "status": "valid",
                    "complete_pairs_valid": True,
                    "paired_lineages": cg_lids,
                    **_micro_unit_paired_stats(
                        [u3_cg[u3_arm][lid] for lid in cg_lids],
                        [bare_cg[b_arm][lid] for lid in cg_lids],
                        estimand=f"{label} (secondary_cross_grid_utility)",
                        arm_a_label=u3_arm,
                        arm_b_label="bare_arm" if u3_arm == "11_UnifiedCoEvolution" else b_arm,
                        positive_outcome_label=positive_label,
                        negative_outcome_label="bare_gpt_superior",
                    ),
                }
            else:
                cg_entry = {
                    "status": cg_status,
                    "complete_pairs_valid": False,
                    "estimand": f"{label} (secondary_cross_grid_utility)",
                    "expected_lineages": target_lids,
                    "paired_lineages": cg_lids,
                    "missing_lineages": [lid for lid in target_lids if lid not in set(cg_lids)],
                    "duplicate_rows": dup_issues,
                    "invalid_cross_grid_rows": cg_issues,
                }
        return term_entry, cg_entry

    contrasts: dict[str, Any] = {}
    by_label: dict[str, Any] = {}
    cross_grid_contrasts: dict[str, Any] = {}
    secondary_u3_arm_contrasts: dict[str, Any] = {}

    for b_arm in bare_arms:
        key = f"11_UnifiedCoEvolution_minus_{b_arm}"
        label = f"11_UnifiedCoEvolution - {b_arm}"
        entry, cg_entry = _build_arm_pair_contrast(
            "11_UnifiedCoEvolution", b_arm, positive_label="hegel_11_superior"
        )
        contrasts[key] = entry
        by_label[label] = entry
        if cg_entry is not None:
            cross_grid_contrasts[key] = cg_entry

        if u3_y["10_StructureEvolution"] or u3_inv_term["10_StructureEvolution"] or u3_dup["10_StructureEvolution"]:
            key10 = f"10_StructureEvolution_minus_{b_arm}"
            entry10, _ = _build_arm_pair_contrast(
                "10_StructureEvolution", b_arm, positive_label="hegel_10_superior"
            )
            secondary_u3_arm_contrasts[key10] = entry10

    bare_inv_flat = [x for a in bare_arms for x in bare_inv_term[a]]
    u3_11_inv_flat = list(u3_inv_term["11_UnifiedCoEvolution"])
    u3_unrelated_inv = [
        x for a in ("10_StructureEvolution", "00_Frozen", "01_PolicyEvolution") for x in u3_inv_term[a]
    ]
    all_dups = [x for a in bare_arms for x in bare_dup[a]] + [x for a in u3_all_arms for x in u3_dup[a]]

    return {
        "schema_version": "u3_bare_vs_hegel_paired_comparison_v2",
        "protocol_parity_ok": protocol_parity_ok,
        "suite_matched": suite_matched,
        "generations_matched": generations_matched,
        "panel_protocol_digest_matched": panel_digest_matched,
        "bare_panel_protocol_digest": bare_panel_digest,
        "u3_panel_protocol_digest": u3_panel_digest,
        "u3_suite_overall_status": u3_sum.get("status"),
        "expected_paired_lineages": target_lids,
        "duplicate_rows": all_dups,
        "invalid_bare_streams": bare_inv_flat,
        "invalid_u3_streams": u3_11_inv_flat,
        "unrelated_u3_invalid_streams": u3_unrelated_inv,
        "invalid_cross_grid_streams": {
            "bare": {a: bare_inv_cg[a] for a in bare_arms if bare_inv_cg[a]},
            "u3": {a: u3_inv_cg[a] for a in u3_all_arms if u3_inv_cg[a]},
        },
        "fairness_and_evidence_disclosure": _build_fairness_and_evidence_disclosure(bare_sum, u3_sum, target_lids),
        "contrasts": contrasts,
        "by_label": by_label,
        "secondary_cross_grid_contrasts": cross_grid_contrasts,
        "secondary_u3_arm_contrasts": secondary_u3_arm_contrasts,
    }


# ============================================================================
# 8. Suite Runner & Markdown Report Rendering
# ============================================================================


def _summarize_bare_arms(
    rows: Sequence[Mapping[str, Any]],
    expected_lids: Sequence[str],
    arms: Sequence[str],
) -> dict[str, Any]:
    y_by_arm, cg_by_arm, invalid_term_by_arm, invalid_cg_by_arm, dup_by_arm = _extract_valid_stream_scores(
        rows, allowed_arms=arms
    )
    invalid = [x for a in arms for x in invalid_term_by_arm[a]]
    duplicates = [x for a in arms for x in dup_by_arm[a]]
    invalid_cg = [x for a in arms for x in invalid_cg_by_arm[a]]
    arm_summaries: dict[str, Any] = {}
    for arm in arms:
        sub = [r for r in rows if r.get("arm") == arm and r.get("status") == "completed"]
        valid_lids = [lid for lid in expected_lids if lid in y_by_arm[arm]]
        complete = (
            len(valid_lids) == len(expected_lids)
            and not invalid_term_by_arm[arm]
            and not dup_by_arm[arm]
        )
        cg_complete = complete and not invalid_cg_by_arm[arm] and all(lid in cg_by_arm[arm] for lid in expected_lids)
        y_vals = [y_by_arm[arm][lid] for lid in valid_lids]
        cg_vals = [cg_by_arm[arm][lid] for lid in expected_lids if lid in cg_by_arm[arm]]
        ret_vals = [
            float(r["historical_retention_pass_rate"])
            for r in sub
            if isinstance(r.get("historical_retention_pass_rate"), (int, float))
        ]
        ev_ret_vals = [
            float(r["ever_validated_retention_rate"])
            for r in sub
            if isinstance(r.get("ever_validated_retention_rate"), (int, float))
        ]
        tr_vals = [
            float(r["explore_train_pass_rate"])
            for r in sub
            if isinstance(r.get("explore_train_pass_rate"), (int, float))
        ]
        arm_summaries[arm] = {
            "n_expected_lineages": len(expected_lids),
            "n_valid_lineages": len(valid_lids),
            "complete": bool(complete),
            "Y_terminal_mean": round(float(np.mean(y_vals)), 6) if (complete and y_vals) else None,
            "secondary_cross_grid_utility_mean": round(float(np.mean(cg_vals)), 6) if (cg_complete and cg_vals) else None,
            "historical_retention_pass_rate_mean": round(float(np.mean(ret_vals)), 6) if ret_vals else None,
            "ever_validated_retention_rate_mean": round(float(np.mean(ev_ret_vals)), 6) if ev_ret_vals else None,
            "explore_train_pass_rate_mean": round(float(np.mean(tr_vals)), 6) if tr_vals else None,
            "total_forgetting_events": int(sum(int(r.get("forgetting_events_count", 0)) for r in sub)),
            "per_lineage_Y_terminal": {lid: round(y_by_arm[arm][lid], 6) for lid in valid_lids},
        }

    # Internal SelfRefine - Direct paired contrast when both arms are present and complete
    self_refine_vs_direct: dict[str, Any] | None = None
    if "Bare_GPT_Direct" in arms and "Bare_GPT_SelfRefine" in arms:
        both = [
            lid
            for lid in expected_lids
            if lid in y_by_arm["Bare_GPT_Direct"] and lid in y_by_arm["Bare_GPT_SelfRefine"]
        ]
        if len(both) == len(expected_lids) and not invalid and not duplicates:
            self_refine_vs_direct = _micro_unit_paired_stats(
                [y_by_arm["Bare_GPT_SelfRefine"][lid] for lid in both],
                [y_by_arm["Bare_GPT_Direct"][lid] for lid in both],
                estimand="Bare_GPT_SelfRefine - Bare_GPT_Direct",
                arm_a_label="Bare_GPT_SelfRefine",
                arm_b_label="Bare_GPT_Direct",
                positive_outcome_label="bare_self_refine_superior",
                negative_outcome_label="bare_direct_superior",
            )
    return {
        "arms": arm_summaries,
        "invalid_terminal_streams": invalid,
        "invalid_cross_grid_streams": invalid_cg,
        "duplicate_streams": duplicates,
        "self_refine_minus_direct": self_refine_vs_direct,
    }


def render_bare_gpt_markdown(summary: Mapping[str, Any]) -> str:
    proto = summary["protocol"]
    cost = summary["cost"]
    tot = cost["total"]
    arms_block = summary["arm_summary"]["arms"]
    lines = [
        f"# Stage U3.3 External Zero-Hegel Bare-GPT Baseline (`mode = {proto['transport_mode']}`)",
        "",
        f"- **Status**: `{summary['status']}` (`{summary['n_streams']}` streams, Call-UUID conservation = `{cost['conservation']['conserved']}`)",
        f"- **Model**: `{proto['model']} @ {proto['reasoning_effort']}`; suite `{proto['suite']}`; lineages `{proto['lineage_ids']}`; generations `{proto['generations']}`",
        f"- **U3 Core Source Digest (Untouched)**: `{proto['u3_source_code_digest']}`",
        f"- **Panel Protocol Digest**: `{proto['panel_protocol_digest']}`",
        f"- **Total Calls / Scope-1 v2**: `{tot['call_count']}` calls, Scope-1 v2 = `{tot['scope1_v2_display']}`",
        "",
        "## 1. Arm Summary (`Y_terminal`, Orthogonal Cross-Grid, Historical Retention, Cost)",
        "",
        "| Arm | Mean `Y_terminal` | Mean `secondary_cross_grid` | Historical Retention | Explore Train Pass | Forgetting Events | Calls | Scope-1 v2 |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in proto["arms"]:
        ab = arms_block[arm]
        cl = cost["by_arm"][arm]
        lines.append(
            f"| `{arm}` | `{ab['Y_terminal_mean']}` | `{ab['secondary_cross_grid_utility_mean']}` | "
            f"`{ab['historical_retention_pass_rate_mean']}` | `{ab['explore_train_pass_rate_mean']}` | "
            f"`{ab['total_forgetting_events']}` | `{cl['call_count']}` | `{cl['scope1_v2_display']}` |"
        )

    sr_vs_dir = summary["arm_summary"].get("self_refine_minus_direct")
    if isinstance(sr_vs_dir, Mapping):
        bs = sr_vs_dir.get("bootstrap") or {}
        lines += [
            "",
            "## 2. Internal Baseline Contrast (`Bare_GPT_SelfRefine - Bare_GPT_Direct`)",
            "",
            f"- Mean delta = `{sr_vs_dir.get('mean')}` (95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, "
            f"sign p = `{(sr_vs_dir.get('sign_test') or {}).get('p_value_two_sided')}`, "
            f"Wilcoxon p = `{(sr_vs_dir.get('wilcoxon') or {}).get('p_value_two_sided')}`)",
        ]

    u3_cmp = summary.get("u3_comparison")
    if isinstance(u3_cmp, Mapping):
        lines += ["", "## 3. Paired Contrasts Against Stage U3 (`11_UnifiedCoEvolution`)", ""]
        for label, item in (u3_cmp.get("by_label") or {}).items():
            bs = item.get("bootstrap") or {}
            st = item.get("sign_test") or {}
            wx = item.get("wilcoxon") or {}
            lines.append(
                f"- **`{label}`** (`status = {item.get('status')}`, `N = {item.get('n_lineages')}`): "
                f"mean = **`{item.get('mean')}`** (95% CI `[{bs.get('ci95_low')}, {bs.get('ci95_high')}]`, "
                f"MCID>=0.05 = `{item.get('mcid_005_supported')}`, sign p = `{st.get('p_value_two_sided')}`, "
                f"Wilcoxon p = `{wx.get('p_value_two_sided')}`)"
            )
    lines.append("")
    return "\n".join(lines)


def run_bare_gpt_suite(
    *,
    out_dir: Path,
    transport: str,
    suite: str = "confirmation",
    n_lineages: int | None = None,
    lineage_indices: str | list[int] | tuple[int, ...] | None = None,
    generations: int | None = 4,
    arms: tuple[str, ...] = BARE_GPT_ARMS,
    self_refine_rounds: int = DEFAULT_SELF_REFINE_ROUNDS,
    max_calls_per_lineage: int = DEFAULT_MAX_CALLS_PER_LINEAGE,
    call_budget_mode: str | None = None,
    max_calls_explicit: bool = False,
    workers: int = 32,
    max_workers_per_account: int | None = DEFAULT_MAX_WORKERS_PER_ACCOUNT,
    codex_accounts: Sequence[str] | str | None = None,
    worker_stagger_sec: float | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    model: str = "gpt-6.2-sol",
    reasoning_effort: str = "high",
    resume: bool = False,
    compare_to_u3_summary: Path | str | None = None,
    comparison_output: Path | str | None = None,
) -> dict[str, Any]:
    """Run the external Bare-GPT baseline suite with durable checkpoints, conservation, and `SHA256SUMS.txt`."""
    if transport not in {"mock", "live"}:
        raise ValueError(f"Unsupported transport {transport!r} (expected 'mock' or 'live')")
    if call_budget_mode is not None and call_budget_mode not in CALL_BUDGET_MODES:
        raise ValueError(f"Unsupported call_budget_mode {call_budget_mode!r} (expected one of {CALL_BUDGET_MODES})")
    accounts = u3._parse_codex_accounts(
        list(codex_accounts) if isinstance(codex_accounts, Sequence) and not isinstance(codex_accounts, str) else codex_accounts
    )
    account_limit = resolve_bare_account_worker_limit(max_workers_per_account)
    stagger = u3._worker_stagger_seconds(worker_stagger_sec, live=transport == "live")
    out_dir = Path(out_dir).resolve()
    cmp_out_resolved: Path | None = Path(comparison_output).resolve() if comparison_output is not None else None
    if cmp_out_resolved is not None:
        _assert_path_not_inside_sealed_dir(cmp_out_resolved)

    read_only = _bare_resume_is_read_only(out_dir, resume)
    if not read_only:
        out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_lineage_specs(
        suite=suite,
        n_lineages=n_lineages,
        generations=generations,
        lineage_indices=lineage_indices,
    )
    expected_lids = [s.lineage_id for s in specs]

    if call_budget_mode is not None:
        eff_budget_mode = str(call_budget_mode)
    elif compare_to_u3_summary is not None and not max_calls_explicit:
        eff_budget_mode = "match_u3_per_lineage"
    else:
        eff_budget_mode = "fixed"

    u3_loaded_sum: dict[str, Any] | None = (
        read_json_checkpoint(Path(compare_to_u3_summary)) if compare_to_u3_summary is not None else None
    )
    per_lid_caps: dict[str, int] = {s.lineage_id: int(max_calls_per_lineage) for s in specs}
    if u3_loaded_sum is not None and eff_budget_mode != "fixed":
        u3_ev = _extract_u3_budget_and_evidence(u3_loaded_sum, expected_lids=expected_lids)
        u3_11_calls = u3_ev["u3_11_calls_by_lineage"]
        if eff_budget_mode == "match_u3_per_lineage":
            for s in specs:
                if s.lineage_id in u3_11_calls and u3_11_calls[s.lineage_id] > 0:
                    per_lid_caps[s.lineage_id] = max(int(s.generations), int(u3_11_calls[s.lineage_id]))
        elif eff_budget_mode == "match_u3_max":
            max_u3 = max((int(v) for v in u3_11_calls.values() if int(v) > 0), default=int(max_calls_per_lineage))
            for s in specs:
                per_lid_caps[s.lineage_id] = max(int(s.generations), max_u3)

    manifest = build_bare_protocol_manifest(
        specs,
        suite=suite,
        transport=transport,
        model=model,
        reasoning_effort=reasoning_effort,
        workers=workers,
        max_workers_per_account=account_limit,
        codex_accounts=accounts,
        worker_stagger_sec=stagger,
        timeout_seconds=timeout_seconds,
        self_refine_rounds=self_refine_rounds,
        max_calls_per_lineage=max_calls_per_lineage,
        call_budget_mode=eff_budget_mode,
        per_lineage_max_calls=per_lid_caps,
        arms=arms,
    )

    proto_path = out_dir / "checkpoints" / "protocol.json"
    if proto_path.exists():
        if not resume:
            raise u3.U3ProtocolError(f"{out_dir} already holds a Bare-GPT run (append-only); pass --resume")
        protocol = read_json_checkpoint(proto_path)
        drift = sorted(k for k in SCIENTIFIC_BARE_MANIFEST_KEYS if protocol.get(k) != manifest[k])
        if drift:
            raise u3.U3ProtocolError(f"--resume scientific protocol mismatch on {drift}")
    else:
        protocol = {**manifest, "run_nonce": uuid4().hex}
        write_json_checkpoint(proto_path, protocol, allow_nan=False)

    if read_only:
        sealed_sum = read_json_checkpoint(out_dir / "u3_bare_gpt_summary.json")
        if compare_to_u3_summary is not None:
            sealed_sum = dict(sealed_sum)
            sealed_sum["u3_comparison"] = compare_bare_to_u3_summary(sealed_sum, Path(compare_to_u3_summary))
            if cmp_out_resolved is not None:
                _assert_path_not_inside_sealed_dir(cmp_out_resolved)
                write_json_checkpoint(cmp_out_resolved, sealed_sum["u3_comparison"], base=cmp_out_resolved, indent=2, allow_nan=False)
        return sealed_sum

    all_suite_specs = u3.build_suite(suite, generations=generations)
    idx_map = {s.lineage_id: i for i, s in enumerate(all_suite_specs)}
    schedule = u3.balanced_arm_schedule(expected_lids, arms=arms)

    results: list[dict[str, Any] | None] = [None] * len(schedule)
    pending_positions: list[int] = []
    pending_jobs: list[_BareJob] = []
    for pos, (lid, arm) in enumerate(schedule):
        spec_i = u3.build_lineage(suite, idx_map[lid], generations=generations)
        ckpt = _stream_checkpoint_path(out_dir, lid, arm)
        cached = _load_verified_bare_stream_cache(ckpt, spec=spec_i, arm=arm, protocol=protocol)
        if cached is not None:
            results[pos] = cached
            continue
        pending_positions.append(pos)
        pending_jobs.append((suite, idx_map[lid], arm, protocol, str(out_dir), generations))

    dispatched_rows, peak_per_account = run_bare_cli_jobs(
        pending_jobs,
        _bare_worker_job,
        workers=max(1, int(workers)),
        max_workers_per_account=account_limit,
        codex_accounts=accounts,
        worker_stagger_sec=stagger,
    )
    for pos, row in zip(pending_positions, dispatched_rows):
        results[pos] = row
    rows = [r for r in results if r is not None]

    # Collect per-call receipts across all `(lineage, arm)` journals and verify hierarchical conservation + zero orphan intents/attempts
    receipts: list[dict[str, Any]] = []
    unresolved_intents_total = 0
    orphaned_raw_attempts_total = 0
    for s in specs:
        for arm in arms:
            j = BareCallJournal(out_dir, f"{s.lineage_id}__{arm}")
            uncomm = j.inspect_uncommitted_state()
            unresolved_intents_total += len(uncomm["unresolved_intents"])
            orphaned_raw_attempts_total += len(uncomm["orphaned_raw_attempts"])
            calls_saved = j.load_calls()
            for item in calls_saved:
                rec = dict(item["receipt"]) if "receipt" in item else dict(item)
                receipts.append({**rec, "lineage_id": s.lineage_id, "arm_label": arm})

    total_ledger = u2r._u2_cost_ledger(receipts)
    by_arm_ledger = {a: u2r._u2_cost_ledger(c for c in receipts if c["arm_label"] == a) for a in arms}
    by_stream_ledger = [
        u2r._u2_cost_ledger(c for c in receipts if (c["lineage_id"], c["arm_label"]) == (r["lineage_id"], r["arm"]))
        for r in rows
    ]
    conservation = cost_policy.assert_hierarchical_ledger_conservation(
        reference_arm_ledger=total_ledger,
        context_label="U3 Bare-GPT baseline partition",
        named_partition_ledgers={"arms": by_arm_ledger.values(), "streams": by_stream_ledger},
    )
    unknown_usage_attempts = int(total_ledger.get("usage_unknown_attempt_count", 0) or 0)
    if unresolved_intents_total > 0 or orphaned_raw_attempts_total > 0 or unknown_usage_attempts > 0:
        conservation = {
            **conservation,
            "conserved": False,
            "unknown_usage_attempt_count": unknown_usage_attempts,
            "unresolved_intents_count": unresolved_intents_total,
            "orphaned_raw_attempts_count": orphaned_raw_attempts_total,
        }

    arm_summary = _summarize_bare_arms(rows, expected_lids, arms)
    invalid_streams = arm_summary["invalid_terminal_streams"]
    done_cnt = sum(1 for r in rows if r.get("status") == "completed")
    if (
        unresolved_intents_total > 0
        or orphaned_raw_attempts_total > 0
        or any(str(r.get("status", "")).startswith("paused_unknown_usage") for r in rows)
    ):
        overall_status = "paused_unknown_usage"
    elif any(r.get("status") == "paused_cli_failure" for r in rows):
        overall_status = "paused_cli_failure"
    elif done_cnt < len(rows):
        overall_status = "paused"
    elif invalid_streams or arm_summary.get("duplicate_streams"):
        overall_status = "engine_contract_error"
    else:
        overall_status = "completed"

    unified_uncached_by_arm = {
        a: int(by_arm_ledger[a]["prompt_tokens"]) + 4 * int(by_arm_ledger[a]["completion_tokens"]) for a in arms
    }
    literal_uncached_by_arm = {
        a: int(by_arm_ledger[a]["uncached_prompt_tokens"]) + 4 * int(by_arm_ledger[a]["completion_tokens"])
        for a in arms
    }

    summary: dict[str, Any] = {
        "schema_version": "u3_bare_gpt_baseline_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "protocol": protocol,
        "n_streams": len(rows),
        "peak_workers_per_account": peak_per_account,
        "arm_summary": arm_summary,
        "cost": {
            "total": total_ledger,
            "by_arm": by_arm_ledger,
            "unified_uncached_total_prompt_plus_4O": {
                "total": int(total_ledger["prompt_tokens"]) + 4 * int(total_ledger["completion_tokens"]),
                "by_arm": unified_uncached_by_arm,
            },
            "literal_uncached_plus_4O": {
                "total": int(total_ledger["uncached_prompt_tokens"]) + 4 * int(total_ledger["completion_tokens"]),
                "by_arm": literal_uncached_by_arm,
            },
            "conservation": conservation,
        },
        "streams": sorted(rows, key=lambda r: (str(r["lineage_id"]), str(r["arm"]))),
    }
    summary["fairness_and_evidence_disclosure"] = _build_fairness_and_evidence_disclosure(
        summary, u3_loaded_sum, expected_lids
    )
    if compare_to_u3_summary is not None:
        summary["u3_comparison"] = compare_bare_to_u3_summary(summary, Path(compare_to_u3_summary))
        if cmp_out_resolved is not None:
            _assert_path_not_inside_sealed_dir(cmp_out_resolved)
            write_json_checkpoint(
                cmp_out_resolved,
                summary["u3_comparison"],
                base=cmp_out_resolved,
                indent=2,
                allow_nan=False,
            )

    sum_path = out_dir / "u3_bare_gpt_summary.json"
    md_path = out_dir / "u3_bare_gpt_report.md"
    receipts_path = out_dir / "u3_bare_gpt_call_receipts.jsonl"
    write_json_checkpoint(sum_path, summary, base=sum_path, indent=2, allow_nan=False)
    _write_text_atomic(md_path, render_bare_gpt_markdown(summary))
    _write_text_atomic(receipts_path, "".join(u2r._json_line(r) for r in receipts))

    if overall_status.startswith("paused") or overall_status.startswith("incomplete"):
        return summary

    all_files = [
        p for p in sorted(out_dir.rglob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"
    ]
    sums_path = out_dir / "SHA256SUMS.txt"
    _write_text_atomic(
        sums_path,
        "".join(f"{sha256_bytes(p)}  {p.relative_to(out_dir).as_posix()}\n" for p in all_files),
    )
    try:
        u3._verify_sealed_sha256_manifest(out_dir)
    except Exception:
        sums_path.unlink(missing_ok=True)
        raise
    return summary


# ============================================================================
# 9. CLI Entrypoint
# ============================================================================


def _parse_arms(raw: str | Sequence[str] | None) -> tuple[str, ...]:
    if raw is None:
        return BARE_GPT_ARMS
    items = [x.strip() for x in (raw.split(",") if isinstance(raw, str) else raw) if x.strip()]
    if not items:
        raise ValueError("--arms cannot be empty")
    unknown = [x for x in items if x not in BARE_GPT_ARMS]
    if unknown:
        raise ValueError(f"Unknown Bare-GPT arm(s) {unknown}; expected subset of {BARE_GPT_ARMS}")
    return tuple(dict.fromkeys(items))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage U3.3 standalone external Zero-Hegel Bare-GPT comparative benchmark."
    )
    ap.add_argument("--mode", choices=("mock", "live", "mock_32cli", "live_32cli"), required=True)
    ap.add_argument("--suite", choices=tuple(u3.U3_SUITES), default="confirmation")
    ap.add_argument("--lineages", type=int, default=None)
    ap.add_argument(
        "--lineage-indices",
        type=str,
        default=None,
        help="Explicit comma-separated lineage indices or ranges (e.g. 0,1 or 0-7).",
    )
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--arms", type=str, default=None, help="Comma-separated subset of Bare_GPT_Direct,Bare_GPT_SelfRefine.")
    ap.add_argument("--self-refine-rounds", type=int, default=DEFAULT_SELF_REFINE_ROUNDS)
    ap.add_argument("--max-calls-per-lineage", type=int, default=None)
    ap.add_argument(
        "--call-budget-mode",
        choices=CALL_BUDGET_MODES,
        default=None,
        help="SelfRefine call budget policy: defaults to match_u3_per_lineage when --compare-to-u3-summary is provided (unless --max-calls-per-lineage is explicitly set), else fixed.",
    )
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument(
        "--max-workers-per-account",
        type=int,
        default=DEFAULT_MAX_WORKERS_PER_ACCOUNT,
        help="Max concurrent active workers per account (default: 8; 0 disables cap for single account).",
    )
    ap.add_argument("--codex-accounts", type=str, default=None, help="Comma-separated Codex router account aliases.")
    ap.add_argument("--worker-stagger-sec", type=float, default=None, help="Stagger delay in seconds for live launches (default: 1.5).")
    ap.add_argument("--timeout-seconds", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    ap.add_argument("--model", type=str, default="gpt-6.2-sol")
    ap.add_argument("--reasoning-effort", type=str, default="high")
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--compare-to-u3-summary", type=Path, default=None)
    ap.add_argument("--comparison-output", type=Path, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--allow-paid-live", action="store_true")
    args = ap.parse_args(argv)
    args.max_calls_explicit = args.max_calls_per_lineage is not None
    if args.max_calls_per_lineage is None:
        args.max_calls_per_lineage = DEFAULT_MAX_CALLS_PER_LINEAGE
    args.transport = "mock" if args.mode in {"mock", "mock_32cli"} else "live"
    args.arms = _parse_arms(args.arms)
    args.codex_accounts = u3._parse_codex_accounts(args.codex_accounts)
    args.max_workers_per_account = resolve_bare_account_worker_limit(args.max_workers_per_account)
    args.worker_stagger_sec = u3._worker_stagger_seconds(args.worker_stagger_sec, live=args.transport == "live")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.transport == "live" and not args.allow_paid_live:
        raise SystemExit("live mode launches PAID LLM calls; re-run with --allow-paid-live once approved.")
    explicit_indices = u3.parse_lineage_indices(args.lineage_indices)
    n_lin = (
        args.lineages
        if args.lineages is not None
        else ((2 if args.transport == "mock" else None) if explicit_indices is None else None)
    )
    gens = args.generations if args.generations is not None else int(u3.U3_SUITES[args.suite]["generations"])
    out = args.output_dir or (DEFAULT_BARE_MOCK_DIR if args.transport == "mock" else None)
    if out is None:
        raise SystemExit("live mode requires --output-dir")
    out = Path(out).resolve()
    if args.comparison_output is not None:
        _assert_path_not_inside_sealed_dir(Path(args.comparison_output).resolve())
    if not _bare_resume_is_read_only(out, bool(args.resume)):
        out.mkdir(parents=True, exist_ok=True)

    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = run_bare_gpt_suite(
            out_dir=out,
            transport=args.transport,
            suite=args.suite,
            n_lineages=n_lin,
            lineage_indices=explicit_indices,
            generations=gens,
            arms=args.arms,
            self_refine_rounds=args.self_refine_rounds,
            max_calls_per_lineage=args.max_calls_per_lineage,
            call_budget_mode=args.call_budget_mode,
            max_calls_explicit=bool(args.max_calls_explicit),
            workers=max(1, int(args.workers)),
            max_workers_per_account=args.max_workers_per_account,
            codex_accounts=args.codex_accounts,
            worker_stagger_sec=args.worker_stagger_sec,
            timeout_seconds=args.timeout_seconds,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            resume=bool(args.resume),
            compare_to_u3_summary=args.compare_to_u3_summary,
            comparison_output=args.comparison_output,
        )
    finally:
        os.close(fd)

    arm_means = {
        a: summary["arm_summary"]["arms"][a]["Y_terminal_mean"] for a in summary["protocol"]["arms"]
    }
    out_print: dict[str, Any] = {
        "mode": args.mode,
        "status": summary["status"],
        "output_dir": str(out),
        "n_streams": summary["n_streams"],
        "calls": summary["cost"]["total"]["call_count"],
        "scope1_v2": summary["cost"]["total"]["scope1_v2_display"],
        "conserved": summary["cost"]["conservation"]["conserved"],
        "u3_source_code_digest": summary["protocol"]["u3_source_code_digest"],
        "arm_means": arm_means,
    }
    if "u3_comparison" in summary:
        out_print["u3_comparison"] = {
            k: {
                "status": v.get("status"),
                "mean": v.get("mean"),
                "ci95_low": (v.get("bootstrap") or {}).get("ci95_low"),
                "ci95_high": (v.get("bootstrap") or {}).get("ci95_high"),
                "sign_p": (v.get("sign_test") or {}).get("p_value_two_sided"),
                "wilcoxon_p": (v.get("wilcoxon") or {}).get("p_value_two_sided"),
            }
            for k, v in (summary["u3_comparison"].get("by_label") or {}).items()
        }
    print(json.dumps(out_print, indent=2))


if __name__ == "__main__":
    main()
