"""M11.0 — Unified Theory Contract (`GlobalTheoryState`, safe AST basis evaluator, transactions & persistence).

Implements the authoritative living world hypothesis `H_t = (V_t, E_t, Theta_t, G_t, Omega_t)`
wrapping `PhilosophicalForest` without mutating legacy M0-M10 modules:
  1. Safe AST-whitelisted symbolic basis evaluator (`evaluate_basis_term` — zero `eval()`).
  2. Bidirectional theory <-> evidence binding (`predict_observation`, `explain_obligation`) with
     scope-guard routing via `evaluate_predicate_rule`, cross-domain `feature_role_map` lifting,
     additive ancestor composition, and Pearl `do(X)` interventional structural evaluation.
  3. `RevisionTransaction` atomic commit/rollback guaranteeing failed revisions never mutate `H_t`.
  4. Atomic JSON checkpoint persistence (`save_checkpoint` / `load_checkpoint`) with bit-exact recovery.
"""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np

from .m11_contracts import (
    ConservativeExtensionCert,
    ExplanationObligation,
    TheoryNode,
    WorldObservation,
    canonical_json_hash,
)
from .wormhole_forest import (
    ClaimContract,
    ObservationMap,
    PhilosophicalForest,
    ScaleMap,
    TaskView,
    evaluate_predicate_rule,
)


_DENOM_EPS: float = 1e-9
_VALUE_CLIP: float = 1e12

_ALLOWED_AST_CALLS: frozenset[str] = frozenset(
    {
        "abs",
        "sqrt",
        "log1p",
        "exp",
        "tanh",
        "sin",
        "cos",
        "maximum",
        "minimum",
    }
)


def _safe_div(num: Any, den: Any) -> Any:
    if isinstance(num, np.ndarray) or isinstance(den, np.ndarray):
        num_arr = np.asarray(num, dtype=float)
        den_arr = np.asarray(den, dtype=float)
        safe_den = np.where(
            np.abs(den_arr) < _DENOM_EPS,
            np.where(den_arr < 0.0, -_DENOM_EPS, _DENOM_EPS),
            den_arr,
        )
        return np.clip(num_arr / safe_den, -_VALUE_CLIP, _VALUE_CLIP)
    den_f = float(den)
    if abs(den_f) < _DENOM_EPS:
        den_f = -_DENOM_EPS if den_f < 0.0 else _DENOM_EPS
    val = float(num) / den_f
    return float(max(-_VALUE_CLIP, min(_VALUE_CLIP, val)))


def _safe_pow(base: Any, exp: Any) -> Any:
    if isinstance(exp, (int, float, np.floating, np.integer)) and not isinstance(exp, bool):
        exp_f = float(exp)
        is_int_exp = abs(exp_f - round(exp_f)) < 1e-12 and abs(exp_f) <= 12.0
        if isinstance(base, np.ndarray):
            b_arr = np.asarray(base, dtype=float)
            if is_int_exp:
                n_exp = int(round(exp_f))
                if n_exp < 0:
                    return _safe_div(1.0, np.power(b_arr, -n_exp))
                return np.clip(np.power(b_arr, n_exp), -_VALUE_CLIP, _VALUE_CLIP)
            return np.clip(np.power(np.maximum(b_arr, 0.0), np.clip(exp_f, -8.0, 8.0)), -_VALUE_CLIP, _VALUE_CLIP)
        b_f = float(base)
        if is_int_exp:
            n_exp = int(round(exp_f))
            if n_exp < 0:
                return _safe_div(1.0, b_f ** (-n_exp))
            return float(max(-_VALUE_CLIP, min(_VALUE_CLIP, b_f**n_exp)))
        return float(max(-_VALUE_CLIP, min(_VALUE_CLIP, max(b_f, 0.0) ** max(-8.0, min(8.0, exp_f)))))
    b_arr = np.asarray(base, dtype=float)
    e_arr = np.clip(np.asarray(exp, dtype=float), -8.0, 8.0)
    return np.clip(np.power(np.maximum(b_arr, 0.0), e_arr), -_VALUE_CLIP, _VALUE_CLIP)


def _eval_ast_node(node: ast.AST, env: dict[str, Any], term_src: str) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, env, term_src)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal {node.value!r} in basis term {term_src!r}")
        return float(node.value)

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise ValueError(f"Unsupported Name context in basis term {term_src!r}")
        if node.id in _ALLOWED_AST_CALLS:
            raise ValueError(f"Function identifier {node.id!r} cannot be used as bare variable in {term_src!r}")
        if node.id not in env:
            raise KeyError(f"Unknown feature {node.id!r} in basis term {term_src!r}")
        return env[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand, env, term_src)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator {type(node.op).__name__} in {term_src!r}")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left, env, term_src)
        right = _eval_ast_node(node.right, env, term_src)
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            return _safe_div(left, right)
        elif isinstance(node.op, ast.Pow):
            return _safe_pow(left, right)
        else:
            raise ValueError(f"Unsupported binary operator {type(node.op).__name__} in {term_src!r}")
        if isinstance(res, np.ndarray):
            return np.clip(res, -_VALUE_CLIP, _VALUE_CLIP)
        return float(max(-_VALUE_CLIP, min(_VALUE_CLIP, float(res))))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_AST_CALLS:
            fname = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
            raise ValueError(f"Disallowed function call {fname!r} in basis term {term_src!r}")
        if node.keywords:
            raise ValueError(f"Keyword arguments disallowed in basis term {term_src!r}")
        fn = node.func.id
        args = [_eval_ast_node(a, env, term_src) for a in node.args]
        if fn in {"maximum", "minimum"}:
            if len(args) != 2:
                raise ValueError(f"{fn}() expects exactly 2 arguments in {term_src!r}")
            out = np.maximum(args[0], args[1]) if fn == "maximum" else np.minimum(args[0], args[1])
            return out if isinstance(out, np.ndarray) else float(out)
        if len(args) != 1:
            raise ValueError(f"{fn}() expects exactly 1 argument in {term_src!r}")
        x = args[0]
        is_arr = isinstance(x, np.ndarray)
        if fn == "abs":
            out = np.abs(x)
        elif fn == "sqrt":
            out = np.sqrt(np.maximum(x, 0.0))
        elif fn == "log1p":
            out = np.log1p(np.maximum(x, -1.0 + _DENOM_EPS))
        elif fn == "exp":
            out = np.exp(np.clip(x, -40.0, 40.0))
        elif fn == "tanh":
            out = np.tanh(x)
        elif fn == "sin":
            out = np.sin(x)
        elif fn == "cos":
            out = np.cos(x)
        else:
            raise ValueError(f"Unhandled safe function {fn!r}")
        return np.asarray(out, dtype=float) if is_arr else float(out)

    raise ValueError(f"Disallowed AST construct {type(node).__name__} in basis term {term_src!r}")


def evaluate_basis_term(term: str, feature_dict: dict[str, Any]) -> np.ndarray | float:
    """Safely evaluate one symbolic basis term via strict `ast.parse` whitelist (NEVER raw `eval()`).

    Supports scalar dicts (`dict[str, float]`) -> `float` and array dicts (`dict[str, np.ndarray]`) -> `np.ndarray`.
    """
    if not isinstance(term, str) or not term.strip():
        raise ValueError("Basis term must be a non-empty string")
    parsed = ast.parse(term.strip(), mode="eval")

    vector_len: int | None = None
    env: dict[str, Any] = {}
    for k, v in feature_dict.items():
        if isinstance(v, np.ndarray):
            arr = np.asarray(v, dtype=float)
            if arr.ndim == 1:
                vector_len = arr.shape[0]
            env[k] = arr
        elif isinstance(v, (list, tuple)):
            arr = np.asarray(v, dtype=float)
            if arr.ndim == 1:
                vector_len = arr.shape[0]
            env[k] = arr
        else:
            env[k] = float(v)

    raw = _eval_ast_node(parsed, env, term)
    if vector_len is not None:
        if isinstance(raw, np.ndarray):
            return np.nan_to_num(np.asarray(raw, dtype=float), nan=0.0, posinf=_VALUE_CLIP, neginf=-_VALUE_CLIP)
        return np.full(vector_len, float(raw), dtype=float)
    if isinstance(raw, np.ndarray):
        return float(raw.item()) if raw.ndim == 0 else np.asarray(raw, dtype=float)
    val = float(raw)
    return 0.0 if not math.isfinite(val) else val


def extract_basis_variables(basis_terms: list[str]) -> list[str]:
    """Return ordered unique variable names referenced across `basis_terms`."""
    seen: list[str] = []
    for term in basis_terms:
        parsed = ast.parse(term.strip(), mode="eval")
        for sub in ast.walk(parsed):
            if isinstance(sub, ast.Name) and sub.id not in _ALLOWED_AST_CALLS and sub.id not in seen:
                seen.append(sub.id)
    return seen


def _rewrite_ast_names(node: ast.AST, var_map: dict[str, str]) -> ast.AST:
    node_copy = deepcopy(node)
    for sub in ast.walk(node_copy):
        if isinstance(sub, ast.Name) and sub.id in var_map:
            sub.id = var_map[sub.id]
    return node_copy


def canonicalize_basis_skeleton(basis_terms: list[str]) -> tuple[list[str], list[str], str]:
    """Anti-unify `basis_terms` into canonical role slots `(__r0, __r1, ...)` and compute structural digest."""
    ordered_vars = extract_basis_variables(basis_terms)
    var_to_role = {v: f"__r{idx}" for idx, v in enumerate(ordered_vars)}
    abstract_terms: list[str] = []
    structural_tokens: list[str] = []
    for term in basis_terms:
        parsed = ast.parse(term.strip(), mode="eval")
        rewritten = _rewrite_ast_names(parsed, var_to_role)
        unparsed = ast.unparse(rewritten)
        abstract_terms.append(unparsed)
        structural_tokens.append(_ast_structure_token(rewritten.body))
    digest = canonical_json_hash({"n_vars": len(ordered_vars), "tokens": structural_tokens})
    return ordered_vars, abstract_terms, digest


def _ast_structure_token(node: ast.AST) -> str:
    """Normalize numeric constants (except exponents and identity `1`) so isomorphic laws match across scales."""
    if isinstance(node, ast.Constant):
        v = float(node.value)
        if abs(v - 1.0) < 1e-12:
            return "CONST_1"
        if abs(v) < 1e-12:
            return "CONST_0"
        return "CONST"
    if isinstance(node, ast.Name):
        return f"VAR:{node.id}"
    if isinstance(node, ast.UnaryOp):
        return f"UOP:{type(node.op).__name__}({_ast_structure_token(node.operand)})"
    if isinstance(node, ast.BinOp):
        op_name = type(node.op).__name__
        if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant):
            return f"POW({_ast_structure_token(node.left)},{round(float(node.right.value), 4)})"
        if isinstance(node.op, (ast.Add, ast.Mult)):
            parts = sorted([_ast_structure_token(node.left), _ast_structure_token(node.right)])
            return f"BOP:{op_name}({parts[0]},{parts[1]})"
        return f"BOP:{op_name}({_ast_structure_token(node.left)},{_ast_structure_token(node.right)})"
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args_tok = ",".join(_ast_structure_token(a) for a in node.args)
        return f"CALL:{node.func.id}({args_tok})"
    return type(node).__name__


def build_feature_env(
    feature_names: tuple[str, ...] | list[str],
    x_arr: np.ndarray,
    feature_role_map: dict[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """Construct vectorized feature dictionary augmented by `feature_role_map` (`abstract_var -> domain_feature`)."""
    env: dict[str, np.ndarray] = {}
    for idx, fname in enumerate(feature_names):
        env[str(fname)] = x_arr[:, idx]
    if feature_role_map:
        for role_var, domain_var in feature_role_map.items():
            if domain_var in env:
                env[str(role_var)] = env[domain_var]
    return env


def evaluate_basis_matrix(
    basis_terms: list[str],
    feature_names: tuple[str, ...] | list[str],
    x_rows: Any,
    feature_role_map: dict[str, str] | None = None,
) -> np.ndarray:
    """Evaluate `basis_terms` on `(N, D)` `x_rows`, returning `(N, M)` design matrix."""
    x_arr = np.asarray(x_rows, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    n_rows = x_arr.shape[0]
    if not basis_terms or n_rows == 0:
        return np.zeros((n_rows, len(basis_terms)), dtype=float)
    env = build_feature_env(feature_names, x_arr, feature_role_map=feature_role_map)
    cols = [np.asarray(evaluate_basis_term(t, env), dtype=float).reshape(n_rows) for t in basis_terms]
    return np.column_stack(cols)


def evaluate_scope_guard_mask(
    scope_guard: list[dict[str, Any]],
    feature_names: tuple[str, ...] | list[str],
    x_rows: np.ndarray,
    feature_role_map: dict[str, str] | None = None,
) -> np.ndarray:
    """Evaluate conjunctive `scope_guard` rules on every row via `wormhole_forest.evaluate_predicate_rule`.

    Supports direct feature names, mapped `feature_role_map` aliases, and composite dimensionless guard fields.
    """
    n_rows = x_rows.shape[0]
    if not scope_guard:
        return np.ones(n_rows, dtype=bool)
    if n_rows == 0:
        return np.zeros(0, dtype=bool)

    vec_env = build_feature_env(feature_names, x_rows, feature_role_map=feature_role_map)
    derived_cols: dict[str, np.ndarray] = {}
    for rule in scope_guard:
        field_expr = str(rule.get("field", ""))
        if field_expr and field_expr not in vec_env and field_expr not in derived_cols:
            try:
                derived_cols[field_expr] = np.asarray(evaluate_basis_term(field_expr, vec_env), dtype=float)
            except (ValueError, KeyError, SyntaxError):
                pass

    mask = np.ones(n_rows, dtype=bool)
    for row_idx in range(n_rows):
        row_features: dict[str, Any] = {k: float(col[row_idx]) for k, col in vec_env.items()}
        for dk, dcol in derived_cols.items():
            row_features[dk] = float(dcol[row_idx])
        for rule in scope_guard:
            verdict = evaluate_predicate_rule(rule, row_features)
            if verdict != "TRUE":
                mask[row_idx] = False
                break
    return mask


def estimate_node_lipschitz_bound(
    node: TheoryNode,
    x_reference: np.ndarray | None = None,
    feature_names: tuple[str, ...] | list[str] | None = None,
    role_map: dict[str, str] | None = None,
) -> float:
    """Estimate upper Lipschitz constant `L >= sup ||grad_x f_node(x)||_2` over reference box."""
    if not node.basis_terms or not node.weights:
        return 0.0
    if x_reference is None or feature_names is None or x_reference.size == 0:
        return max(0.1, float(np.sum(np.abs(node.weights))))
    eff_rmap = dict(node.feature_role_map)
    if role_map:
        eff_rmap.update(role_map)
    elif not eff_rmap and isinstance(node.metadata.get("domain_role_maps"), dict):
        for d_map in node.metadata["domain_role_maps"].values():
            if isinstance(d_map, dict) and set(d_map.values()) <= set(feature_names):
                eff_rmap.update({str(k): str(v) for k, v in d_map.items()})
                break
    x_arr = np.asarray(x_reference, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    n_rows, n_cols = x_arr.shape
    w = np.asarray(node.weights, dtype=float)
    eps = 1e-5
    try:
        base_pred = evaluate_basis_matrix(node.basis_terms, feature_names, x_arr, eff_rmap) @ w
    except (KeyError, ValueError):
        return max(0.1, float(np.sum(np.abs(node.weights))))
    grad_sq = np.zeros(n_rows, dtype=float)
    for j in range(n_cols):
        x_pert = x_arr.copy()
        x_pert[:, j] += eps
        pert_pred = evaluate_basis_matrix(node.basis_terms, feature_names, x_pert, eff_rmap) @ w
        grad_j = (pert_pred - base_pred) / eps
        grad_sq += grad_j**2
    return float(max(1e-4, np.max(np.sqrt(grad_sq))))


class RevisionTransaction:
    """Atomic transaction wrapper guaranteeing failed or uncommitted revisions never mutate `GlobalTheoryState`."""

    def __init__(self, theory: "GlobalTheoryState") -> None:
        self.theory = theory
        self._snapshot: dict[str, Any] | None = None
        self._forest: PhilosophicalForest | None = None
        self._committed: bool = False

    def __enter__(self) -> "RevisionTransaction":
        self._snapshot = self.theory.snapshot()
        self._forest = self.theory.forest
        self._committed = False
        return self

    def commit(self) -> None:
        self._committed = True

    def rollback(self) -> None:
        if self._snapshot is not None and self._forest is not None:
            self.theory.forest = self._forest
            self.theory.restore(self._snapshot)
        self._committed = False

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None or not self._committed:
            self.rollback()
        return False


class GlobalTheoryState:
    """Single authoritative world hypothesis `H_t = (V_t, E_t, Theta_t, G_t, Omega_t)`."""

    _LAYER_PRIORITY: dict[str, int] = {
        "abstract_principle": 3,
        "scoped_branch": 2,
        "executable_program": 2,
        "mid_mechanism": 1,
    }

    def __init__(
        self,
        *,
        forest: PhilosophicalForest | None = None,
        artifact_root: str | None = None,
        next_candidate_seq: int = 1,
    ) -> None:
        self.forest: PhilosophicalForest = forest if forest is not None else PhilosophicalForest(artifact_root=artifact_root)
        self.nodes: dict[str, TheoryNode] = {}
        self.obligations: dict[str, ExplanationObligation] = {}
        self.certificates: list[ConservativeExtensionCert] = []
        self.revision_history: list[dict[str, Any]] = []
        self.theory_version: int = 0
        self.next_candidate_seq: int = next_candidate_seq

    # ------------------------------------------------------------------
    # Node & Forest Registry Management
    # ------------------------------------------------------------------

    @staticmethod
    def _forest_layer_role(m11_layer_role: str) -> str:
        if m11_layer_role == "abstract_principle":
            return "root"
        if m11_layer_role == "mid_mechanism":
            return "mid"
        return "leaf"

    def upsert_node(self, node: TheoryNode, *, sync_forest: bool = True) -> TheoryNode:
        """Insert or update a `TheoryNode` and synchronize its contract into `self.forest`."""
        stored = TheoryNode.from_dict(node.to_dict())
        self.nodes[stored.node_id] = stored
        if sync_forest:
            self._sync_node_to_forest(stored)
        return stored

    def _sync_node_to_forest(self, node: TheoryNode) -> None:
        tree_id = f"tree_{node.domain}"
        tol = float(node.metadata.get("tolerance", 0.10))
        tv = TaskView(
            goal_kind="global_dialectical_theory_prediction",
            target_metric="rmse",
            tolerance=tol,
            input_domain={"domain": node.domain},
        )
        om = ObservationMap(
            raw_channel=node.domain,
            parameter_semantics={str(k): str(v) for k, v in node.feature_role_map.items()},
        )
        sm = ScaleMap(
            coarse_graining_op=("limiting_reduction" if node.epistemic_status == "limiting_case" else "identity"),
            closure_scope="exact",
        )
        cc = ClaimContract(
            claim_id=f"claim:{node.node_id}",
            family_plugin="m11_symbolic_mechanism",
            preconditions=deepcopy(node.scope_guard),
            conclusion_or_action={
                "claim": node.claim,
                "basis_terms": list(node.basis_terms),
                "weights": list(node.weights),
                "epistemic_status": node.epistemic_status,
                "limiting_case_of": node.limiting_case_of,
            },
            protocol_spec={
                "causal_parents": list(node.causal_parents),
                "node_version": node.version,
            },
            tolerance=tol,
            evidence_status=("SUPPORTED_IN_SCOPE" if node.epistemic_status == "active" else "candidate"),
            permission_tier="local_solver_guidance",
        )
        self.forest.register_node(
            node_id=node.node_id,
            tree_id=tree_id,
            layer_role=self._forest_layer_role(node.layer_role),
            task_view=tv,
            observation_map=om,
            scale_map=sm,
            claim_contract=cc,
            probe_signatures=[f"sig:{node.domain}:{node.layer_role}"],
        )
        self._sync_forest_parent_edges(node)

    def _sync_forest_parent_edges(self, node: TheoryNode) -> None:
        forest_nodes = self.forest.nodes
        edges = self.forest.local_implication_edges
        # Updating a parent also refreshes the versions on its outgoing edges and
        # connects children that were registered before the parent was available.
        child_ids = {node.node_id} | {
            child.node_id for child in self.nodes.values()
            if node.node_id in child.parent_node_ids and child.node_id in forest_nodes
        }
        parents_by_child = {}
        for child_id in sorted(child_ids):
            parents_by_child[child_id] = dict.fromkeys(
                parent_id for parent_id in self.nodes[child_id].parent_node_ids
                if parent_id in forest_nodes and forest_nodes[parent_id]["tree_id"] == forest_nodes[child_id]["tree_id"]
            )
        edges[:] = [
            edge for edge in edges
            if edge["weaker_node_id"] not in parents_by_child
            or edge["stronger_node_id"] in parents_by_child[edge["weaker_node_id"]]
        ]
        for edge in edges:
            child_id = edge["weaker_node_id"]
            if child_id in parents_by_child:
                parent_id = edge["stronger_node_id"]
                edge["stronger_version"] = forest_nodes[parent_id]["version"]
                edge["weaker_version"] = forest_nodes[child_id]["version"]
                edge["scope"]["guards"] = deepcopy(self.nodes[child_id].scope_guard)
                edge["stale_endpoint_revision"] = False
                parents_by_child[child_id].pop(parent_id, None)
        for child_id, missing_parents in parents_by_child.items():
            for parent_id in missing_parents:
                if not self.forest._can_reach_implication(child_id, parent_id):
                    self.forest.add_local_implication_edge(
                        stronger_node_id=parent_id,
                        weaker_node_id=child_id,
                        preserved_contract={"metric": "rmse"},
                        scope={"guards": deepcopy(self.nodes[child_id].scope_guard)},
                    )

    def add_wormhole_link(
        self,
        node_a_id: str,
        node_b_id: str,
        role_map: dict[str, str],
        *,
        hop_error_budget: float = 0.05,
        lipschitz_factor: float = 1.0,
        wormhole_id: str | None = None,
    ) -> str:
        """Link two cross-domain `TheoryNode`s as wormhole peers and sync into `PhilosophicalForest`."""
        na = self.nodes[node_a_id]
        nb = self.nodes[node_b_id]
        if node_b_id not in na.wormhole_peer_ids:
            na.wormhole_peer_ids.append(node_b_id)
        if node_a_id not in nb.wormhole_peer_ids:
            nb.wormhole_peer_ids.append(node_a_id)

        wid = wormhole_id or f"wh:{node_a_id}<->{node_b_id}"
        fa = self.forest.nodes.get(node_a_id)
        fb = self.forest.nodes.get(node_b_id)
        if fa is not None and fb is not None and fa["tree_id"] != fb["tree_id"]:
            port_a = node_a_id
            port_b = node_b_id
            if fa["layer_role"] != "mid":
                port_a = f"mid_port:{node_a_id}"
                if port_a not in self.forest.nodes:
                    self.forest.register_node(
                        node_id=port_a,
                        tree_id=fa["tree_id"],
                        layer_role="mid",
                        task_view=fa["task_view"],
                        observation_map=fa["observation_map"],
                        scale_map=fa["scale_map"],
                        claim_contract=fa["claim_contract"],
                        probe_signatures=fa["probe_signatures"],
                    )
            if fb["layer_role"] != "mid":
                port_b = f"mid_port:{node_b_id}"
                if port_b not in self.forest.nodes:
                    self.forest.register_node(
                        node_id=port_b,
                        tree_id=fb["tree_id"],
                        layer_role="mid",
                        task_view=fb["task_view"],
                        observation_map=fb["observation_map"],
                        scale_map=fb["scale_map"],
                        claim_contract=fb["claim_contract"],
                        probe_signatures=fb["probe_signatures"],
                    )
            self.forest.add_horizontal_wormhole(
                wormhole_id=wid,
                node_a_id=port_a,
                node_b_id=port_b,
                probe_signature_refs=[f"sig:{na.domain}:{nb.domain}"],
                role_and_observation_map={"feature_role_map": dict(role_map), "m11_nodes": [node_a_id, node_b_id]},
                hop_error_budget=hop_error_budget,
                lipschitz_factor=lipschitz_factor,
                permission_tier="local_solver_guidance",
            )
        return wid

    # ------------------------------------------------------------------
    # Active Nodes, Routing & Prediction
    # ------------------------------------------------------------------

    def active_nodes(self, domain: str | None = None) -> list[TheoryNode]:
        out: list[TheoryNode] = []
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.epistemic_status != "active":
                continue
            if domain is not None and nd.domain != domain:
                continue
            out.append(nd)
        return out

    def active_node_count(self) -> int:
        return sum(1 for nd in self.nodes.values() if nd.epistemic_status == "active")

    def total_mdl_bits(self) -> float:
        return float(sum(self.nodes[nid].mdl_bits() for nid in sorted(self.nodes.keys())))

    def routing_candidates_for_domain(self, domain: str) -> list[TheoryNode]:
        """Return active nodes eligible to route/predict in `domain` (local domain + mapped global principles)."""
        candidates: list[TheoryNode] = []
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.epistemic_status != "active":
                continue
            if nd.domain == domain:
                candidates.append(nd)
            elif nd.domain in {"*", "global", "abstract"}:
                domain_maps = nd.metadata.get("domain_role_maps") or {}
                if domain in domain_maps or nd.feature_role_map or not extract_basis_variables(nd.basis_terms):
                    candidates.append(nd)
        return candidates

    def _predictive_routing_candidates(self, domain: str) -> list[TheoryNode]:
        return [
            node for node in self.routing_candidates_for_domain(domain)
            if not node.metadata.get("is_router_only", False) and node.basis_terms
        ]

    def node_routing_digest(self, node: TheoryNode) -> str:
        equations = node.metadata.get("structural_equations")
        return canonical_json_hash(
            {
                "domain": node.domain,
                "status": node.epistemic_status,
                "layer_role": node.layer_role,
                "rank": self._node_routing_key(node),
                "is_router_only": bool(node.metadata.get("is_router_only", False)),
                "scope_guard": node.scope_guard,
                "box_centroid": node.metadata.get("box_centroid"),
                "feature_role_map": node.feature_role_map,
                "domain_role_maps": node.metadata.get("domain_role_maps"),
                "basis_terms": node.basis_terms,
                "weights": node.weights,
                "parent_node_ids": node.parent_node_ids,
                "composition_mode": node.metadata.get("composition_mode"),
                "structural_equations": list(equations.items()) if isinstance(equations, dict) else equations,
            }
        )

    def domain_guard_digest(self, domain: str) -> str:
        """Digest routing and prediction inputs for a domain's candidates and their ancestors."""
        cands = self.routing_candidates_for_domain(domain)
        tokens: dict[str, str] = {}

        def _collect(nd: TheoryNode) -> None:
            if nd.node_id in tokens:
                return
            tokens[nd.node_id] = self.node_routing_digest(nd)
            for pid in nd.parent_node_ids:
                if pid in self.nodes:
                    _collect(self.nodes[pid])

        for c in cands:
            _collect(c)
        return canonical_json_hash(tokens)

    def _effective_role_map(self, node: TheoryNode, domain: str) -> dict[str, str]:
        role_map = dict(node.feature_role_map)
        domain_maps = node.metadata.get("domain_role_maps")
        if isinstance(domain_maps, dict) and domain in domain_maps:
            role_map.update({str(k): str(v) for k, v in domain_maps[domain].items()})
        return role_map

    def _routing_guard_mask(
        self,
        node: TheoryNode,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_arr: np.ndarray,
    ) -> np.ndarray:
        try:
            return evaluate_scope_guard_mask(
                node.scope_guard, feature_names, x_arr,
                feature_role_map=self._effective_role_map(node, domain),
            )
        except (KeyError, ValueError):
            return np.zeros(x_arr.shape[0], dtype=bool)

    def evaluate_single_node(
        self,
        node: TheoryNode,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_arr: np.ndarray,
        *,
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> np.ndarray:
        """Evaluate one `TheoryNode`'s prediction on `x_arr` (including additive parent composition & Pearl `do()`)."""
        n_rows = x_arr.shape[0]
        if n_rows == 0:
            return np.zeros(0, dtype=float)

        role_map = self._effective_role_map(node, domain)
        work_x = x_arr
        work_names = tuple(feature_names)

        # Support optional explicit structural equations (`X -> M -> Y` under `do(M)` or `do(X)`)
        scm_eqs = node.metadata.get("structural_equations")
        if isinstance(scm_eqs, dict) and scm_eqs:
            env = build_feature_env(work_names, work_x, feature_role_map=role_map)
            for target_var, eq_spec in scm_eqs.items():
                if is_interventional and intervened_var is not None and target_var == intervened_var:
                    # Pearl graph mutilation: `do(intervened_var)` keeps observed intervened value!
                    continue
                if isinstance(eq_spec, str):
                    val_vec = np.broadcast_to(evaluate_basis_term(eq_spec, env), (n_rows,))
                else:
                    eq_terms = list(eq_spec.get("basis_terms") or [])
                    eq_weights = np.asarray(eq_spec.get("weights") or [], dtype=float)
                    if not eq_terms or len(eq_terms) != len(eq_weights):
                        continue
                    cols = [np.broadcast_to(evaluate_basis_term(t, env), (n_rows,)) for t in eq_terms]
                    val_vec = np.column_stack(cols) @ eq_weights
                env[str(target_var)] = val_vec
                if target_var == "Y":
                    base_pred = val_vec
                    break
            else:
                design = evaluate_basis_matrix(node.basis_terms, list(env.keys()), np.column_stack(list(env.values())))
                w = np.asarray(node.weights, dtype=float)
                base_pred = design @ w if design.shape[1] == len(w) else np.zeros(n_rows, dtype=float)
        else:
            if not node.basis_terms or not node.weights:
                base_pred = np.zeros(n_rows, dtype=float)
            else:
                design = evaluate_basis_matrix(node.basis_terms, work_names, work_x, feature_role_map=role_map)
                w = np.asarray(node.weights, dtype=float)
                base_pred = design @ w

        # Support additive hierarchical residual composition (`y = f_ancestor(x) + f_child(x)`)
        if node.metadata.get("composition_mode") == "additive_residual":
            for pid in node.parent_node_ids:
                parent = self.nodes.get(pid)
                if parent is not None and parent.epistemic_status == "active":
                    base_pred = base_pred + self.evaluate_single_node(
                        parent,
                        domain,
                        work_names,
                        work_x,
                        is_interventional=is_interventional,
                        intervened_var=intervened_var,
                    )
        return np.nan_to_num(base_pred, nan=0.0, posinf=_VALUE_CLIP, neginf=-_VALUE_CLIP)

    def _node_routing_key(self, node: TheoryNode) -> tuple[int, int, int, int, str]:
        prio = self._LAYER_PRIORITY.get(node.layer_role, 1)
        if node.metadata.get("is_router_only"):
            prio = 0
        guard_specificity = len(node.scope_guard)
        step_created = int(node.metadata.get("created_step", 0))
        return (prio, guard_specificity, step_created, node.version, node.node_id)

    def _ancestor_chain(self, node_id: str) -> list[str]:
        chain: list[str] = []
        visited: set[str] = set()

        def _walk(nid: str) -> None:
            if nid in visited or nid not in self.nodes:
                return
            visited.add(nid)
            nd = self.nodes[nid]
            for pid in nd.parent_node_ids:
                if pid in self.nodes:
                    _walk(pid)
            chain.append(nid)

        _walk(node_id)
        return chain

    def predict_rows(
        self,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_rows: Any,
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> tuple[np.ndarray, list[str], dict[str, int]]:
        """Predict targets row-by-row through active `TheoryNode`s and return `(y_pred, explanation_path, bound_versions)`."""
        x_arr = np.asarray(x_rows, dtype=float)
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=float), [], {}
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1) if len(feature_names) > 0 else x_arr.reshape(-1, 1)
        n_rows = x_arr.shape[0]

        candidates = self._predictive_routing_candidates(domain)
        if not candidates:
            return np.zeros(n_rows, dtype=float), [], {}

        # Sort candidates from highest routing priority to lowest
        ranked = sorted(candidates, key=self._node_routing_key, reverse=True)
        assigned_node_idx = np.full(n_rows, -1, dtype=int)

        for c_idx, nd in enumerate(ranked):
            unassigned = assigned_node_idx < 0
            if not np.any(unassigned):
                break
            sub_mask = self._routing_guard_mask(nd, domain, feature_names, x_arr[unassigned])
            unassigned_indices = np.flatnonzero(unassigned)
            matched_rows = unassigned_indices[sub_mask]
            if matched_rows.size > 0:
                assigned_node_idx[matched_rows] = c_idx

        # Fallback for uncovered rows (e.g., FlatArchive boxes outside unseen OOD points):
        # route to nearest centroid node if box centers exist, else highest-ranked fallback node.
        still_unassigned = np.flatnonzero(assigned_node_idx < 0)
        if still_unassigned.size > 0:
            centroid_nodes = [
                (c_idx, np.asarray(nd.metadata["box_centroid"], dtype=float))
                for c_idx, nd in enumerate(ranked)
                if "box_centroid" in nd.metadata and len(nd.metadata["box_centroid"]) == x_arr.shape[1]
            ]
            if centroid_nodes:
                for r_idx in still_unassigned:
                    best_c = min(
                        centroid_nodes,
                        key=lambda item: float(np.sum((x_arr[r_idx] - item[1]) ** 2)),
                    )[0]
                    assigned_node_idx[r_idx] = best_c
            else:
                assigned_node_idx[still_unassigned] = 0

        y_pred = np.zeros(n_rows, dtype=float)
        used_leaf_ids: list[str] = []
        for c_idx, nd in enumerate(ranked):
            rows_mask = assigned_node_idx == c_idx
            if not np.any(rows_mask):
                continue
            try:
                y_sub = self.evaluate_single_node(
                    nd,
                    domain,
                    feature_names,
                    x_arr[rows_mask],
                    is_interventional=is_interventional,
                    intervened_var=intervened_var,
                )
            except (KeyError, ValueError):
                y_sub = np.zeros(int(np.sum(rows_mask)), dtype=float)
            y_pred[rows_mask] = y_sub
            if nd.node_id not in used_leaf_ids:
                used_leaf_ids.append(nd.node_id)

        explanation_path: list[str] = []
        for leaf_id in used_leaf_ids:
            for nid in self._ancestor_chain(leaf_id):
                if nid not in explanation_path:
                    explanation_path.append(nid)
        bound_versions = {nid: self.nodes[nid].version for nid in explanation_path if nid in self.nodes}
        return y_pred, explanation_path, bound_versions

    def predict_observation(self, obs: WorldObservation) -> tuple[np.ndarray, list[str], dict[str, int]]:
        """Predict `obs.y_values` using ONLY public `obs` fields (strict zero-leakage protocol)."""
        return self.predict_rows(
            domain=obs.domain,
            feature_names=obs.feature_names,
            x_rows=obs.x_rows,
            is_interventional=obs.is_interventional,
            intervened_var=obs.intervened_var,
        )

    # ------------------------------------------------------------------
    # Explanation Obligation Ledger (`Omega_t`)
    # ------------------------------------------------------------------

    def append_obligation(self, obs: WorldObservation) -> ExplanationObligation:
        """Append `obs` to persistent `self.obligations` ledger if not already registered."""
        existing = self._obligation_for_observation(obs)
        if existing is not None:
            return existing
        obl = ExplanationObligation(
            evidence_id=obs.evidence_id,
            domain=obs.domain,
            observation_digest=obs.observation_digest(),
            observation=deepcopy(obs),
            tolerance=obs.tolerance,
        )
        self.obligations[obs.evidence_id] = obl
        return obl

    def _obligation_for_observation(self, obs: WorldObservation) -> ExplanationObligation | None:
        existing = self.obligations.get(obs.evidence_id)
        if existing is not None and existing.observation is not obs:
            # Legacy checkpoints can carry rounded digests. Compare the recovered
            # evidence itself with the same canonicalization as incoming evidence.
            if existing.observation.observation_digest() != obs.observation_digest():
                raise ValueError(f"Conflicting observation for evidence_id {obs.evidence_id!r}")
        return existing

    def explain_obligation(
        self,
        obs: WorldObservation | ExplanationObligation,
        *,
        update_ledger: bool = True,
    ) -> ExplanationObligation:
        """Evaluate active theory on `obs`, compute residual & incremental verification certificate hash."""
        w_obs = obs.observation if isinstance(obs, ExplanationObligation) else obs
        existing = self._obligation_for_observation(w_obs)
        if existing is None and isinstance(obs, ExplanationObligation):
            existing = obs
        tolerance = w_obs.tolerance if existing is None else existing.tolerance
        if existing is not None:
            w_obs = existing.observation

        y_pred, explanation_path, bound_node_versions = self.predict_observation(w_obs)
        y_true = np.asarray(w_obs.y_values, dtype=float)
        if y_true.size == 0:
            rmse = 0.0
            max_abs = 0.0
        else:
            resid = y_true - y_pred
            rmse = float(np.sqrt(np.mean(resid**2)))
            max_abs = float(np.max(np.abs(resid)))

        bound_guard_digest = self.domain_guard_digest(w_obs.domain)
        sorted_node_versions = sorted(bound_node_versions.items())
        observation_digest = w_obs.observation_digest()
        cert_hash = canonical_json_hash(
            (
                observation_digest,
                sorted_node_versions,
                bound_guard_digest,
                "m11_v1",
            )
        )

        prev_status = existing.epistemic_status if existing is not None else "unresolved"
        if y_true.size and rmse <= tolerance and explanation_path:
            status = "reinterpreted" if prev_status == "reinterpreted" else "explained"
        elif y_true.size and prev_status == "noisy_accepted" and rmse <= tolerance:
            status = "noisy_accepted"
        else:
            status = "unresolved"

        obl_out = ExplanationObligation(
            evidence_id=w_obs.evidence_id,
            domain=w_obs.domain,
            observation_digest=observation_digest,
            observation=deepcopy(w_obs) if update_ledger and existing is None else w_obs,
            tolerance=tolerance,
            explanation_path=explanation_path,
            bound_node_versions=bound_node_versions,
            bound_guard_digest=bound_guard_digest,
            residual_rmse=rmse,
            residual_max_abs=max_abs,
            epistemic_status=status,
            certificate_hash=cert_hash,
        )
        if update_ledger:
            self.obligations[w_obs.evidence_id] = obl_out
        return obl_out

    def historical_retention_rate(self, *, validated_only: bool = True) -> float:
        """Fraction of obligations remaining within their immutable pre-specified `tolerance`."""
        if not self.obligations:
            return 1.0
        relevant = [
            obl
            for obl in self.obligations.values()
            if (not validated_only) or (obl.epistemic_status in {"explained", "reinterpreted"})
        ]
        if not relevant:
            return 1.0
        passed = sum(1 for obl in relevant if obl.residual_rmse <= obl.tolerance)
        return float(passed) / float(len(relevant))

    # ------------------------------------------------------------------
    # Serialization, Transactions & Atomic Cold-Start Persistence
    # ------------------------------------------------------------------

    def _serialize_forest(self) -> dict[str, Any]:
        return {
            "nodes": deepcopy(self.forest.nodes),
            "node_history": deepcopy(self.forest.node_history),
            "local_implication_edges": deepcopy(self.forest.local_implication_edges),
            "coarse_graining_edges": deepcopy(self.forest.coarse_graining_edges),
            "horizontal_wormhole_edges": deepcopy(self.forest.horizontal_wormhole_edges),
            "wormhole_history": deepcopy(self.forest.wormhole_history),
            "shared_base_subtrees": deepcopy(self.forest.shared_base_subtrees),
            "shared_base_subtree_history": deepcopy(self.forest.shared_base_subtree_history),
            "conflict_relations": deepcopy(self.forest.conflict_relations),
            "raw_episode_archive": deepcopy(self.forest.raw_episode_archive),
            "questions": deepcopy(self.forest.questions),
            "artifact_root": self.forest.artifact_root,
            "mutation_epoch": int(self.forest.mutation_epoch),
        }

    @staticmethod
    def _deserialize_forest(data: dict[str, Any]) -> PhilosophicalForest:
        forest = PhilosophicalForest(artifact_root=data.get("artifact_root"))
        forest.nodes = deepcopy(data.get("nodes") or {})
        forest.node_history = deepcopy(data.get("node_history") or {})
        forest.local_implication_edges = deepcopy(data.get("local_implication_edges") or [])
        forest.coarse_graining_edges = deepcopy(data.get("coarse_graining_edges") or [])
        forest.horizontal_wormhole_edges = deepcopy(data.get("horizontal_wormhole_edges") or {})
        forest.wormhole_history = deepcopy(data.get("wormhole_history") or {})
        forest.shared_base_subtrees = deepcopy(data.get("shared_base_subtrees") or {})
        forest.shared_base_subtree_history = deepcopy(data.get("shared_base_subtree_history") or {})
        forest.conflict_relations = deepcopy(data.get("conflict_relations") or [])
        forest.raw_episode_archive = deepcopy(data.get("raw_episode_archive") or [])
        forest.questions = deepcopy(data.get("questions") or {})
        forest.mutation_epoch = int(data.get("mutation_epoch", 0))
        return forest

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "m11_global_theory_state_v1",
            "theory_version": int(self.theory_version),
            "next_candidate_seq": self.next_candidate_seq,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "node_order": list(self.nodes),
            "obligations": {eid: obligation.to_dict() for eid, obligation in self.obligations.items()},
            "obligation_order": list(self.obligations),
            "certificates": [asdict(cert) for cert in self.certificates],
            "revision_history": deepcopy(self.revision_history),
            "forest": self._serialize_forest(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GlobalTheoryState":
        forest = cls._deserialize_forest(data.get("forest") or {})
        state = cls(forest=forest, next_candidate_seq=int(data.get("next_candidate_seq", 1)))
        state.theory_version = int(data.get("theory_version", 0))
        nodes = data.get("nodes") or {}
        obligations = data.get("obligations") or {}
        state.nodes = {
            str(nid): TheoryNode.from_dict(nodes[nid])
            for nid in data.get("node_order", nodes)
        }
        state.obligations = {
            str(eid): ExplanationObligation.from_dict(obligations[eid])
            for eid in data.get("obligation_order", obligations)
        }
        state.certificates = [
            ConservativeExtensionCert(
                certificate_id=str(c["certificate_id"]),
                action=str(c["action"]),
                candidate_node_id=str(c["candidate_node_id"]),
                parent_node_ids=list(c.get("parent_node_ids") or []),
                old_success_preservation=float(c["old_success_preservation"]),
                residual_explanation_gain=float(c["residual_explanation_gain"]),
                limiting_case_reduction_fidelity=float(c["limiting_case_reduction_fidelity"]),
                mdl_compression_delta=float(c["mdl_compression_delta"]),
                novel_prediction_readiness=float(c["novel_prediction_readiness"]),
                max_historical_regression=float(c["max_historical_regression"]),
                relation_types=list(c.get("relation_types") or []),
                retroactive_projection_passed=(
                    bool(c["retroactive_projection_passed"])
                    if c.get("retroactive_projection_passed") is not None
                    else None
                ),
                approved=bool(c.get("approved", False)),
                reason=str(c.get("reason", "")),
                certificate_hash=str(c.get("certificate_hash", "")),
                bound_node_digests=dict(c.get("bound_node_digests") or {}),
                bound_evidence_digests=dict(c.get("bound_evidence_digests") or {}),
            )
            for c in (data.get("certificates") or [])
        ]
        state.revision_history = deepcopy(data.get("revision_history") or [])
        return state

    def snapshot(self) -> dict[str, Any]:
        return self.to_dict()

    def restore(self, snapshot_data: dict[str, Any]) -> None:
        recovered = GlobalTheoryState.from_dict(snapshot_data)
        vars(self.forest).update(vars(recovered.forest))
        self.nodes = recovered.nodes
        self.obligations = recovered.obligations
        self.certificates = recovered.certificates
        self.revision_history = recovered.revision_history
        self.theory_version = recovered.theory_version
        self.next_candidate_seq = recovered.next_candidate_seq

    def clone(self) -> "GlobalTheoryState":
        return GlobalTheoryState.from_dict(self.to_dict())

    def transaction(self) -> RevisionTransaction:
        return RevisionTransaction(self)

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically persist full `GlobalTheoryState` to disk via sibling temp-file + `os.replace`."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        payload = json.dumps(self.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
        return target

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "GlobalTheoryState":
        """Load a persisted `GlobalTheoryState` checkpoint with bit-exact state & prediction recovery."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
