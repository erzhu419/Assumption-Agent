"""Hegel `M10.1`: Bounded Unknown-Cut Acyclic Computational DAG Discovery (`1–4` Nodes, `depth <= 4`, `fan-out <= 2`).

Eliminates `M10.0`'s prescribed two-stage split boundary (`calibrate_upstream -> solve_downstream`) while remaining
scientifically identifiable and falsifiable:
  1. **Zero Prescribed Split Boundaries / Module Counts / Role Labels**:
     - Every task across ALL structural topologies shares the EXACT same blind public input schema
       (`eval_times`, `panel_a`, `panel_b`, `panel_c`, `train`, `test`, `telemetry_log`) and output contract
       (`y_hat`, `state_pred`, `diagnostics_vec`) with neutral IDs (`node_00..`, `dag_00..`, `obs_00..obs_17`).
     - `K = 1` monolithic (`keep_monolithic`) is ALWAYS legal and zero-penalty when no reusable cut exists.
  2. **Bounded Acyclic Computational DAG Engine & 6 Legal Graph-Edit Actions**:
     - Bounds: `1 <= active_nodes <= 4`, acyclic (Kahn topological sort), `depth <= 4`, `max_fanout <= 2`.
     - 6 legal actions: `keep_monolithic`, `extract_module`, `split_node`, `merge_nodes`, `reuse_subgraph`, `rewire_edge`.
     - Runtime instrumentation in air-gapped Docker enforces `exec_count[nid] == 1` on every active node (proving
       shared diamond/skip prefixes execute ONCE and fan out deep-copied intermediate dicts without aliasing),
       tracks runtime incoming-edge dictionary access (`runtime_edge_access_tracking` — verifying declared incoming
       keys are read at runtime, whereas downstream causal functional contribution requires separate intervention
       ablation, `V08`), and rejects trivial identity/wrapper-shell intermediate nodes.
     - Full `ProbeReceiptStore` atomic persistence + strict 4-way external receipt FK on `CutWithdrawalMergeReceipt` (`T01/V05`).
  3. **Four Blind Scientific Structural Contracts & Two-Stratum Confirmation Design (`n = 4` Dev + `n = 8` Confirmation)**:
     - Contract 1 (`monolithic_coupled`): Non-separable implicit nonlinear core (`K = 1` optimal; tests `keep_monolithic`).
     - Contract 2 (`chain_k3_variable_cut`, plus Stratum B held-out `chain_k4_deep_cascade`): Multi-stage cascades
       breaking fixed 2-stage chains (`K = 2`) with unseen 3-way / 4-way compositional shifts.
     - Contract 3 (`diamond_k4_shared_prefix`, plus Stratum B held-out `asymmetric_skip_dag_k4`): Shared prefix
       `fan-out = 2` feeding parallel branches that rejoin via bilinear conservation coupling (`exec_count == 1`).
     - Contract 4 (Cross-branch interaction falsifying an earlier cut -> `merge_nodes` / `rewire_edge` with selective
       guard expansion preserving the old separable DAG on colliding revisits; plus Stratum B held-out
       `diamond_k4_coupled_first` and `hybrid_mono_to_split_shift`).
"""

from __future__ import annotations

import ast
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
from time import monotonic
from typing import Any
import uuid

import numpy as np

from . import m6_frontier_real_benchmarks as m6f
from .m7_autogenous_forest_pretraining import CLEAN_SCIPY_SANDBOX_IMAGE
from .m7_holdout_ood_blind_benchmark import HoldoutOODTask
from .m8_persistent_variational_planner import PersistentMechanismGraph
from .m9_4_1_shared_verification_kernel import (
    SHARED_KERNEL_VERSION,
    compute_canonical_numeric_item_sha256,
)
from .m9_6_autonomous_structure_continual_world import (
    ProbeReceiptStore,
    _canonical_json_sha256,
    evaluate_m96_autonomous_guard,
)

M101_ARMS: tuple[str, ...] = (
    "Flat_MonolithicArchive_Online",
    "Fixed_TwoStage_Modular_Online",
    "Hegel_UnknownCut_GraphDiscovery_Online",
)

M101_LEGAL_DAG_ACTIONS: frozenset[str] = frozenset(
    {
        "keep_monolithic",
        "extract_module",
        "split_node",
        "merge_nodes",
        "reuse_subgraph",
        "rewire_edge",
    }
)

M101_OUTPUT_KEYS: tuple[str, ...] = ("y_hat", "state_pred", "diagnostics_vec")
M101_MAX_ACTIVE_NODES = 4
M101_MAX_DEPTH = 4
M101_MAX_FANOUT = 2

M101_OBSERVABLE_NAMES: tuple[str, ...] = (
    "obs_00_pa_lin_r2",
    "obs_01_pa_cross_corr",
    "obs_02_pa_cubic_gain",
    "obs_03_pa_rms",
    "obs_04_pb_lin_r2",
    "obs_05_pb_quad_gain",
    "obs_06_pb_harmonic_gain",
    "obs_07_pb_rms",
    "obs_08_pc_v1_lin_r2",
    "obs_09_pc_v1_nl_gain",
    "obs_10_pc_v2_lin_r2",
    "obs_11_pc_v2_nl_gain",
    "obs_12_tr_y_std",
    "obs_13_tr_traj_curv",
    "obs_14_tel_ch0",
    "obs_15_tel_ch1",
    "obs_16_tel_ch2",
    "obs_17_tel_ch3",
)

M101_DAG_LEDGER_FOREST_KEY = "__m10_1_unknown_cut_dag_state__"


# ============================================================================
# 1. Bounded Unknown-Cut Executable Computational DAG Data Structures & Compiler
# ============================================================================


_RAW_STUDY_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "train",
        "test",
        "eval_times",
        "panel_a",
        "panel_b",
        "panel_c",
        "telemetry_vec",
        "telemetry_log",
    }
)


def _m101_static_unindexable_scalar(value: ast.expr) -> bool:
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
        return _m101_static_unindexable_scalar(value.operand)
    return (
        isinstance(value, ast.Constant) and isinstance(value.value, (bool, int, float, complex))
    ) or (
        isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
        and value.func.id in {"bool", "int", "float", "complex"}
    )


def _m101_static_value_shape(value: ast.expr) -> tuple[int, ...] | None:
    if _m101_static_unindexable_scalar(value):
        return ()
    if isinstance(value, (ast.List, ast.Tuple)):
        if not value.elts:
            return (0,)
        shapes = [_m101_static_value_shape(elt) for elt in value.elts]
        if shapes[0] is not None and all(shape == shapes[0] for shape in shapes):
            return (len(shapes), *shapes[0])
    if isinstance(value, ast.Call) and value.args:
        fn = value.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in {"np", "numpy"}:
            arg = value.args[0]
            if fn.attr in {"array", "asarray"}:
                shape = _m101_static_value_shape(arg)
                ndmin = next((k.value for k in value.keywords if k.arg == "ndmin"), None)
                if ndmin is None:
                    return shape
                if shape is not None and isinstance(ndmin, ast.Constant) and type(ndmin.value) is int and 0 <= ndmin.value <= 64:
                    return (1,) * max(0, ndmin.value - len(shape)) + shape
            if fn.attr in {"zeros", "ones", "empty", "full"}:
                dims = arg.elts if isinstance(arg, (ast.Tuple, ast.List)) else [arg]
                if all(isinstance(d, ast.Constant) and type(d.value) is int and d.value >= 0 for d in dims):
                    return tuple(d.value for d in dims)
    return None


def infer_m101_node_interface_contract(
    code: str,
    node_id: str = "",
    incoming_edges: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Statically infer backward-compatible callable & dictionary-ABI metadata for an `ExecutableModuleNode` (`V04`).

    Distinguishes:
      - `entrypoint_kind`: `'run_node_modular'` | `'solve_batch_monolithic'` | `'dual'` | `'missing_entrypoint'` | `'invalid_syntax'`
      - top-level `inputs` keys read (`'__input__'`, explicit `'node_XX'` predecessors, or raw study keys `'train'`/`'panel_a'`/...)
      - whether `inputs` is iterated dynamically (`inputs.items()` / `inputs.keys()` / `inputs.values()`)
      - unconditionally required top-level input keys and predecessor subkeys
      - exact literal returned output dictionary keys when statically determinable.
    """
    decl_incoming = sorted({str(x) for x in incoming_edges if str(x)})
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {
            "parse_ok": False,
            "node_id": str(node_id),
            "declared_incoming_edges": decl_incoming,
            "entrypoint_kind": "invalid_syntax",
            "has_run_node": False,
            "has_solve_batch": False,
            "input_param_name": "",
            "top_level_input_keys_read": [],
            "required_top_level_input_keys": [],
            "explicit_predecessor_keys": [],
            "raw_study_keys_indexed_directly": [],
            "dynamic_predecessor_iteration": False,
            "requires_at_least_one_predecessor": False,
            "expected_predecessor_count": None,
            "unconditional_predecessor_subkeys": {},
            "returned_output_keys": [],
            "returned_output_keys_exact": False,
        }

    top_fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    has_run = "run_node" in top_fns
    has_solve = "solve_batch" in top_fns
    if has_run and has_solve:
        ep_kind = "dual"
    elif has_run:
        ep_kind = "run_node_modular"
    elif has_solve:
        ep_kind = "solve_batch_monolithic"
    else:
        ep_kind = "missing_entrypoint"

    active_fn = top_fns.get("run_node") or top_fns.get("solve_batch")
    if active_fn is None:
        return {
            "parse_ok": True,
            "node_id": str(node_id),
            "declared_incoming_edges": decl_incoming,
            "entrypoint_kind": ep_kind,
            "has_run_node": has_run,
            "has_solve_batch": has_solve,
            "input_param_name": "",
            "top_level_input_keys_read": [],
            "required_top_level_input_keys": [],
            "explicit_predecessor_keys": [],
            "raw_study_keys_indexed_directly": [],
            "dynamic_predecessor_iteration": False,
            "requires_at_least_one_predecessor": False,
            "expected_predecessor_count": None,
            "unconditional_predecessor_subkeys": {},
            "returned_output_keys": [],
            "returned_output_keys_exact": False,
        }

    param_name = active_fn.args.args[0].arg if active_fn.args.args else ""
    all_input_keys: set[str] = set()
    req_input_keys: set[str] = set()
    dynamic_iter = False
    passed_opaque = False
    pred_var_aliases: dict[str, str] = {}
    any_pred_vars: set[str] = set()
    tested_membership_keys: set[str] = set()

    for node in ast.walk(active_fn):
        if isinstance(node, ast.Compare):
            for op, comp in zip(node.ops, node.comparators):
                if isinstance(op, (ast.In, ast.NotIn)) and isinstance(node.left, ast.Constant) and isinstance(node.left.value, str):
                    tested_membership_keys.add(node.left.value)
        if param_name and isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == param_name:
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                all_input_keys.add(node.slice.value)
            else:
                dynamic_iter = True
        elif param_name and isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == param_name
            ):
                if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    all_input_keys.add(node.args[0].value)
                elif node.func.attr in {"keys", "items", "values"}:
                    dynamic_iter = True
            else:
                for arg in node.args:
                    if isinstance(arg, ast.Name) and arg.id == param_name:
                        passed_opaque = True
                for kw in node.keywords:
                    if isinstance(kw.value, ast.Name) and kw.value.id == param_name:
                        passed_opaque = True
        elif param_name and isinstance(node, (ast.For, ast.comprehension)):
            iter_expr = node.iter
            if isinstance(iter_expr, ast.Name) and iter_expr.id == param_name:
                dynamic_iter = True

    # Inspect top-level statements of `active_fn` (outside conditional/try blocks) for unconditional requirements & aliases
    for stmt in active_fn.body:
        if isinstance(stmt, (ast.If, ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = stmt.targets[0]
            val = stmt.value
            if (
                param_name
                and isinstance(tgt, ast.Name)
                and isinstance(val, ast.Subscript)
                and isinstance(val.value, ast.Name)
                and val.value.id == param_name
                and isinstance(val.slice, ast.Constant)
                and isinstance(val.slice.value, str)
            ):
                k_str = val.slice.value
                if k_str not in tested_membership_keys:
                    req_input_keys.add(k_str)
                if k_str.startswith("node_"):
                    pred_var_aliases[tgt.id] = k_str
            elif (
                param_name
                and isinstance(tgt, ast.Tuple)
                and isinstance(val, ast.Tuple)
                and len(tgt.elts) == len(val.elts)
            ):
                for t_el, v_el in zip(tgt.elts, val.elts):
                    if (
                        isinstance(t_el, ast.Name)
                        and isinstance(v_el, ast.Subscript)
                        and isinstance(v_el.value, ast.Name)
                        and v_el.value.id == param_name
                        and isinstance(v_el.slice, ast.Constant)
                        and isinstance(v_el.slice.value, str)
                    ):
                        k_str = v_el.slice.value
                        if k_str not in tested_membership_keys:
                            req_input_keys.add(k_str)
                        if k_str.startswith("node_"):
                            pred_var_aliases[t_el.id] = k_str
            elif (
                param_name
                and isinstance(tgt, ast.Name)
                and isinstance(val, ast.Subscript)
                and isinstance(val.value, ast.ListComp)
            ):
                # Pattern `prev = [v for k, v in inputs.items() if k != "__input__"][0]`
                for sub_n in ast.walk(val.value):
                    if isinstance(sub_n, ast.Name) and sub_n.id == param_name:
                        any_pred_vars.add(tgt.id)
        for sub in ast.walk(stmt):
            if isinstance(sub, (ast.IfExp, ast.FunctionDef, ast.Lambda)):
                continue
            if (
                param_name
                and isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == param_name
                and isinstance(sub.slice, ast.Constant)
                and isinstance(sub.slice.value, str)
                and sub.slice.value not in tested_membership_keys
            ):
                req_input_keys.add(sub.slice.value)

    def _predecessor_subkey(expr: ast.expr) -> tuple[str, str] | None:
        if not (
            isinstance(expr, ast.Subscript)
            and isinstance(expr.slice, ast.Constant)
            and isinstance(expr.slice.value, str)
        ):
            return None
        parent = expr.value
        if isinstance(parent, ast.Name) and parent.id in pred_var_aliases:
            return pred_var_aliases[parent.id], expr.slice.value
        if (
            isinstance(parent, ast.Subscript)
            and isinstance(parent.value, ast.Name)
            and parent.value.id == param_name
            and isinstance(parent.slice, ast.Constant)
            and isinstance(parent.slice.value, str)
            and parent.slice.value.startswith("node_")
        ):
            return parent.slice.value, expr.slice.value
        return None

    uncond_pred_subkeys: dict[str, set[str]] = {}
    min_input_ndim: dict[str, dict[str, int]] = {}
    indexed_pred_subkeys: dict[str, set[str]] = {}
    direct_assignments = {
        stmt.targets[0].id: stmt.value
        for stmt in active_fn.body
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
    }
    store_counts = Counter(n.id for n in ast.walk(active_fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store))
    direct_assignments = {name: val for name, val in direct_assignments.items() if store_counts[name] == 1}
    for stmt in active_fn.body:
        if isinstance(stmt, (ast.If, ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(stmt):
            if not isinstance(sub, ast.Subscript):
                continue
            key = _predecessor_subkey(sub)
            if key is not None and key[1] not in tested_membership_keys:
                uncond_pred_subkeys.setdefault(key[0], set()).add(key[1])
            indexed = direct_assignments.get(sub.value.id, sub.value) if isinstance(sub.value, ast.Name) else sub.value
            indexed_key = _predecessor_subkey(indexed)
            if indexed_key is None or indexed_key[1] in tested_membership_keys:
                continue
            pred, subkey = indexed_key
            indexed_pred_subkeys.setdefault(pred, set()).add(subkey)
            indices = sub.slice.elts if isinstance(sub.slice, ast.Tuple) else [sub.slice]
            required_ndim = sum(
                isinstance(idx, ast.Slice) or not (isinstance(idx, ast.Constant) and idx.value in (None, Ellipsis))
                for idx in indices
            )
            if required_ndim:
                needed = min_input_ndim.setdefault(pred, {})
                needed[subkey] = max(required_ndim, needed.get(subkey, 0))

    # Inspect top-level `return {...}` statements inside `active_fn` (excluding nested defs)
    ret_nodes: list[ast.Return] = []

    def _collect_returns(stmts: list[ast.stmt]) -> None:
        for s in stmts:
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(s, ast.Return):
                ret_nodes.append(s)
            for child_attr in ("body", "orelse", "finalbody"):
                ch = getattr(s, child_attr, None)
                if isinstance(ch, list):
                    _collect_returns(ch)
            if isinstance(s, ast.Try):
                for h in s.handlers:
                    _collect_returns(h.body)

    _collect_returns(active_fn.body)
    ret_key_sets: list[set[str]] = []
    ret_shapes: list[dict[str, tuple[int, ...] | None]] = []
    ret_scalar_keys: list[set[str]] = []
    ret_exact = bool(ret_nodes)
    for rn in ret_nodes:
        if isinstance(rn.value, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str) for k in rn.value.keys):
            values = {
                k.value: direct_assignments.get(v.id, v) if isinstance(v, ast.Name) else v
                for k, v in zip(rn.value.keys, rn.value.values)
            }
            ret_key_sets.append(set(values))
            ret_shapes.append({key: _m101_static_value_shape(val) for key, val in values.items()})
            ret_scalar_keys.append({key for key, val in values.items() if _m101_static_unindexable_scalar(val)})
        else:
            ret_exact = False
            break
    common_ret_keys = sorted(set.intersection(*ret_key_sets)) if (ret_exact and ret_key_sets) else []
    if ret_exact and len({frozenset(s) for s in ret_key_sets}) != 1:
        ret_exact = False

    explicit_preds = sorted(k for k in all_input_keys if k.startswith("node_"))
    raw_study_direct = sorted(k for k in all_input_keys if k in _RAW_STUDY_SCHEMA_KEYS)
    req_at_least_one_pred = bool(explicit_preds or any_pred_vars)
    exp_pred_count: int | None = None
    if ep_kind == "solve_batch_monolithic":
        exp_pred_count = 0
    elif not (dynamic_iter or passed_opaque):
        exp_pred_count = len(explicit_preds)

    return {
        "parse_ok": True,
        "node_id": str(node_id),
        "declared_incoming_edges": decl_incoming,
        "entrypoint_kind": ep_kind,
        "has_run_node": has_run,
        "has_solve_batch": has_solve,
        "input_param_name": param_name,
        "top_level_input_keys_read": sorted(all_input_keys),
        "required_top_level_input_keys": sorted(req_input_keys),
        "explicit_predecessor_keys": explicit_preds,
        "raw_study_keys_indexed_directly": raw_study_direct,
        "dynamic_predecessor_iteration": bool(dynamic_iter or passed_opaque),
        "requires_at_least_one_predecessor": req_at_least_one_pred,
        "expected_predecessor_count": exp_pred_count,
        "unconditional_predecessor_subkeys": {k: sorted(v) for k, v in sorted(uncond_pred_subkeys.items())},
        "predecessor_subkey_min_ndim": min_input_ndim,
        "predecessor_subkeys_indexed": {pred: sorted(keys) for pred, keys in indexed_pred_subkeys.items()},
        "returned_unindexable_scalar_keys": [key for key in common_ret_keys if all(key in keys for keys in ret_scalar_keys)],
        "returned_output_shapes": {
            k: list(ret_shapes[0][k])
            for k in common_ret_keys
            if ret_shapes[0][k] is not None and all(r[k] == ret_shapes[0][k] for r in ret_shapes)
        },
        "returned_output_keys": common_ret_keys,
        "returned_output_keys_exact": ret_exact,
    }


def check_m101_node_version_interface_compatible(
    node: ExecutableModuleNode | dict[str, Any],
    *,
    target_node_id: str,
    incoming_sources: list[str] | tuple[str, ...],
    is_multi_node_dag: bool,
    is_sink: bool,
    upstream_contracts: dict[str, dict[str, Any]] | None = None,
    target_slot_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check a DAG slot's callable, input keys, output keys and known dimensionality (V04)."""
    if isinstance(node, ExecutableModuleNode):
        ic = node.interface_contract or infer_m101_node_interface_contract(node.code, node_id=node.node_id)
    else:
        ic = dict(node)
    srcs = sorted({str(s) for s in incoming_sources})
    pred_srcs = [s for s in srcs if s != "__input__"]
    reasons: list[str] = []

    if not ic.get("parse_ok", True):
        return {"compatible": False, "reasons": ["syntax_error"], "interface_contract": ic}
    ep_kind = str(ic.get("entrypoint_kind") or "")
    if ep_kind in {"missing_entrypoint", "invalid_syntax", ""}:
        return {"compatible": False, "reasons": [f"bad_entrypoint:{ep_kind}"], "interface_contract": ic}

    req_top = set(ic.get("required_top_level_input_keys") or [])
    read_top = set(ic.get("top_level_input_keys_read") or [])
    raw_direct = list(ic.get("raw_study_keys_indexed_directly") or [])
    explicit_preds = set(ic.get("explicit_predecessor_keys") or [])
    dyn_iter = bool(ic.get("dynamic_predecessor_iteration", False))
    req_one_pred = bool(ic.get("requires_at_least_one_predecessor", False))
    ret_exact = bool(ic.get("returned_output_keys_exact", False))
    ret_keys = set(ic.get("returned_output_keys") or [])

    if target_slot_contract is not None:
        contract_fields = (
            "top_level_input_keys_read", "required_top_level_input_keys", "dynamic_predecessor_iteration",
            "requires_at_least_one_predecessor", "expected_predecessor_count",
            "unconditional_predecessor_subkeys", "predecessor_subkey_min_ndim", "predecessor_subkeys_indexed",
            "returned_output_keys", "returned_output_shapes", "returned_unindexable_scalar_keys",
        )
        if (
            ep_kind != "run_node_modular"
            or target_slot_contract.get("entrypoint_kind") != "run_node_modular"
            or not ret_exact or not target_slot_contract.get("returned_output_keys_exact")
            or any(ic.get(k) != target_slot_contract.get(k) for k in contract_fields)
        ):
            reasons.append(f"modular_interface_does_not_match_target_slot:{target_node_id}")

    if not is_multi_node_dag:
        # Legal K = 1 DAG: compiler passes raw `study` dict directly when `srcs == ['__input__']`
        if srcs != ["__input__"]:
            reasons.append(f"k1_invalid_incoming_sources:{srcs}")
        if ep_kind == "run_node_modular" and ("__input__" in req_top or explicit_preds):
            reasons.append("modular_node_expects_wrapped_inputs_in_k1_slot")
        if ret_exact and is_sink and not (set(M101_OUTPUT_KEYS) <= ret_keys):
            reasons.append(f"k1_sink_missing_output_keys:{sorted(set(M101_OUTPUT_KEYS) - ret_keys)}")
        return {"compatible": len(reasons) == 0, "reasons": reasons, "interface_contract": ic}

    # Multi-node (`K >= 2`) DAG: compiler ALWAYS passes `{src_id: payload_dict}` to `run_node(inputs)`
    if ep_kind == "solve_batch_monolithic":
        reasons.append("monolithic_solve_batch_incompatible_with_multi_node_dag")
    if raw_direct and ep_kind != "dual":
        reasons.append(f"direct_raw_study_key_access_on_multi_node_inputs:{raw_direct}")
    missing_req = sorted(req_top - set(srcs))
    if missing_req:
        reasons.append(f"missing_required_incoming_edges:{missing_req}")
    missing_explicit_preds = sorted(explicit_preds - set(pred_srcs))
    if missing_explicit_preds:
        reasons.append(f"missing_explicit_predecessor_edges:{missing_explicit_preds}")
    if req_one_pred and len(pred_srcs) == 0:
        reasons.append("requires_predecessor_edge_but_none_declared")
    if not dyn_iter:
        unconsumed_decl = sorted(set(srcs) - read_top)
        if unconsumed_decl:
            reasons.append(f"declared_incoming_edges_never_read_statically:{unconsumed_decl}")
    if ret_exact:
        if is_sink:
            missing_out = sorted(set(M101_OUTPUT_KEYS) - ret_keys)
            if missing_out:
                reasons.append(f"sink_missing_required_output_keys:{missing_out}")
        else:
            if not ret_keys:
                reasons.append("intermediate_node_empty_output_dict")

    if upstream_contracts:
        uncond_sub = ic.get("unconditional_predecessor_subkeys") or {}
        for pred_id, needed_subkeys in sorted(uncond_sub.items()):
            up_ic = upstream_contracts.get(pred_id)
            if isinstance(up_ic, dict) and up_ic.get("returned_output_keys_exact"):
                up_out = set(up_ic.get("returned_output_keys") or [])
                miss_sub = sorted(set(needed_subkeys) - up_out)
                if miss_sub:
                    reasons.append(f"predecessor_{pred_id}_missing_subkeys:{miss_sub}")
        for pred, subkeys in (ic.get("predecessor_subkeys_indexed") or {}).items():
            scalars = (upstream_contracts.get(pred) or {}).get("returned_unindexable_scalar_keys") or []
            for subkey in sorted(set(subkeys) & set(scalars)):
                reasons.append(f"predecessor_{pred}_output_is_unindexable_scalar:{subkey}")
        for pred, subkeys in (ic.get("predecessor_subkey_min_ndim") or {}).items():
            shapes = (upstream_contracts.get(pred) or {}).get("returned_output_shapes") or {}
            for subkey, min_ndim in subkeys.items():
                if subkey in shapes and len(shapes[subkey]) < min_ndim:
                    reasons.append(f"predecessor_{pred}_output_ndim:{subkey}:{len(shapes[subkey])}<{min_ndim}")

    return {"compatible": len(reasons) == 0, "reasons": reasons, "interface_contract": ic}


@dataclass
class ExecutableModuleNode:
    """Self-contained executable Python computation node (`run_node(inputs: dict) -> dict`) with neutral IDs (`T09/V04`)."""

    node_id: str
    version_id: str
    code: str
    code_sha256: str = ""
    applicability_guard: dict[str, Any] = field(default_factory=dict)
    priority: int = 10
    origin_action: str = "keep_monolithic"
    origin_step: int = 0
    probe_receipt_id: str = ""
    probe_receipt_sha256: str = ""
    interface_contract: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.code_sha256:
            self.code_sha256 = hashlib.sha256(self.code.encode("utf-8")).hexdigest()
        if self.code and "returned_unindexable_scalar_keys" not in self.interface_contract:
            inferred = infer_m101_node_interface_contract(self.code, node_id=self.node_id)
            self.interface_contract = {**self.interface_contract, **inferred}

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "version_id": self.version_id,
            "code": self.code,
            "code_sha256": self.code_sha256,
            "applicability_guard": deepcopy(self.applicability_guard),
            "priority": int(self.priority),
            "origin_action": self.origin_action,
            "origin_step": int(self.origin_step),
            "probe_receipt_id": self.probe_receipt_id,
            "probe_receipt_sha256": self.probe_receipt_sha256,
            "interface_contract": deepcopy(self.interface_contract),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExecutableModuleNode:
        return cls(
            node_id=str(d["node_id"]),
            version_id=str(d["version_id"]),
            code=str(d["code"]),
            code_sha256=str(d.get("code_sha256") or ""),
            applicability_guard=deepcopy(d.get("applicability_guard") or {}),
            priority=int(d.get("priority", 10)),
            origin_action=str(d.get("origin_action") or "keep_monolithic"),
            origin_step=int(d.get("origin_step", 0)),
            probe_receipt_id=str(d.get("probe_receipt_id") or ""),
            probe_receipt_sha256=str(d.get("probe_receipt_sha256") or ""),
            interface_contract=deepcopy(d.get("interface_contract") or {}),
        )


@dataclass
class ExecutableComputationDAG:
    """Bounded acyclic computational DAG (`1 <= K <= 4`, `depth <= 4`, `fan-out <= 2`, `K = 1` ALWAYS legal!)."""

    dag_id: str
    nodes: list[str]
    edges: list[tuple[str, str]]  # ("__input__", node_id) or (src_node_id, dst_node_id)
    sink_node_id: str
    node_versions: dict[str, str]  # node_id -> version_id
    applicability_guard: dict[str, Any] = field(default_factory=dict)
    priority: int = 10
    origin_action: str = "keep_monolithic"
    origin_step: int = 0
    is_cross_scoped: bool = False

    def validate_topology(self) -> dict[str, Any]:
        """Strictly validate bounded DAG invariants (`1 <= K <= 4`, acyclic, `depth <= 4`, `fan-out <= 2`, full reachability)."""
        n_set = set(self.nodes)
        if not (1 <= len(self.nodes) <= M101_MAX_ACTIVE_NODES) or len(n_set) != len(self.nodes):
            raise ValueError(f"DAG `{self.dag_id}` active node count {len(self.nodes)} outside [1, {M101_MAX_ACTIVE_NODES}]")
        if self.sink_node_id not in n_set:
            raise ValueError(f"DAG `{self.dag_id}` sink `{self.sink_node_id}` not in active nodes")
        if set(self.node_versions.keys()) != n_set:
            raise ValueError(f"DAG `{self.dag_id}` node_versions keys != active nodes")

        adj: dict[str, list[str]] = {n: [] for n in self.nodes}
        rev: dict[str, list[str]] = {n: [] for n in self.nodes}
        in_deg: dict[str, int] = {n: 0 for n in self.nodes}
        has_root_in: set[str] = set()
        seen_edges: set[tuple[str, str]] = set()

        for u, v in self.edges:
            if (u, v) in seen_edges:
                raise ValueError(f"DAG `{self.dag_id}` duplicate edge `{u} -> {v}`")
            seen_edges.add((u, v))
            if v not in n_set:
                raise ValueError(f"DAG `{self.dag_id}` edge target `{v}` not in active nodes")
            if u == "__input__":
                has_root_in.add(v)
            else:
                if u not in n_set or u == v:
                    raise ValueError(f"DAG `{self.dag_id}` invalid internal edge `{u} -> {v}`")
                adj[u].append(v)
                rev[v].append(u)
                in_deg[v] += 1

        if not has_root_in:
            raise ValueError(f"DAG `{self.dag_id}` must have at least one edge from `__input__`")

        # Enforce fan-out <= 2 per active node
        fanouts = {n: len(adj[n]) for n in self.nodes}
        max_fanout = max(fanouts.values()) if fanouts else 0
        if max_fanout > M101_MAX_FANOUT:
            raise ValueError(f"DAG `{self.dag_id}` max fan-out {max_fanout} exceeds {M101_MAX_FANOUT}")

        # Kahn topological sort + cycle check + longest-path depth
        q = deque(sorted(n for n in self.nodes if in_deg[n] == 0))
        topo: list[str] = []
        depth_at: dict[str, int] = {n: 1 for n in self.nodes}
        while q:
            cur = q.popleft()
            topo.append(cur)
            for nxt in sorted(adj[cur]):
                depth_at[nxt] = max(depth_at[nxt], depth_at[cur] + 1)
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    q.append(nxt)
        if len(topo) != len(self.nodes):
            raise ValueError(f"DAG `{self.dag_id}` contains a directed cycle")

        max_depth = max(depth_at.values())
        if max_depth > M101_MAX_DEPTH:
            raise ValueError(f"DAG `{self.dag_id}` depth {max_depth} exceeds {M101_MAX_DEPTH}")

        # Reachability from `__input__` and backward reachability to `sink_node_id` (zero orphan nodes!)
        reach_fwd: set[str] = set()
        dq = deque(sorted(has_root_in))
        while dq:
            cur = dq.popleft()
            if cur in reach_fwd:
                continue
            reach_fwd.add(cur)
            for nxt in adj[cur]:
                dq.append(nxt)
        if reach_fwd != n_set:
            raise ValueError(f"DAG `{self.dag_id}` has nodes unreachable from `__input__`: {sorted(n_set - reach_fwd)}")

        reach_bwd: set[str] = set()
        dq2 = deque([self.sink_node_id])
        while dq2:
            cur = dq2.popleft()
            if cur in reach_bwd:
                continue
            reach_bwd.add(cur)
            for prv in rev[cur]:
                dq2.append(prv)
        if reach_bwd != n_set:
            raise ValueError(f"DAG `{self.dag_id}` has dead nodes not reaching sink `{self.sink_node_id}`: {sorted(n_set - reach_bwd)}")

        # Classify topology signature strictly structurally (for post-hoc analytics ONLY, never fed into prompts!)
        has_diamond_or_branch = max_fanout >= 2
        has_skip = any(
            depth_at[v] - depth_at[u] >= 2
            for u, v in self.edges
            if u != "__input__"
        )
        return {
            "active_node_count": len(self.nodes),
            "depth": max_depth,
            "max_fanout": max_fanout,
            "topo_order": topo,
            "fanout_by_node": fanouts,
            "shared_fanout_nodes": sorted(n for n, fo in fanouts.items() if fo >= 2),
            "has_branching_dag": has_diamond_or_branch,
            "has_skip_edge": has_skip,
        }

    def topology_fingerprint(self) -> str:
        info = self.validate_topology()
        return _canonical_json_sha256(
            {
                "nodes": sorted(self.nodes),
                "edges": sorted([list(e) for e in self.edges]),
                "sink_node_id": self.sink_node_id,
                "node_versions": dict(sorted(self.node_versions.items())),
                "topo_order": info["topo_order"],
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dag_id": self.dag_id,
            "nodes": list(self.nodes),
            "edges": [list(e) for e in self.edges],
            "sink_node_id": self.sink_node_id,
            "node_versions": dict(self.node_versions),
            "applicability_guard": deepcopy(self.applicability_guard),
            "priority": int(self.priority),
            "origin_action": self.origin_action,
            "origin_step": int(self.origin_step),
            "is_cross_scoped": bool(self.is_cross_scoped),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExecutableComputationDAG:
        return cls(
            dag_id=str(d["dag_id"]),
            nodes=[str(x) for x in d["nodes"]],
            edges=[(str(e[0]), str(e[1])) for e in d["edges"]],
            sink_node_id=str(d["sink_node_id"]),
            node_versions={str(k): str(v) for k, v in (d.get("node_versions") or {}).items()},
            applicability_guard=deepcopy(d.get("applicability_guard") or {}),
            priority=int(d.get("priority", 10)),
            origin_action=str(d.get("origin_action") or "keep_monolithic"),
            origin_step=int(d.get("origin_step", 0)),
            is_cross_scoped=bool(d.get("is_cross_scoped", False)),
        )


@dataclass
class CutWithdrawalMergeReceipt:
    """Evidence-bound cut withdrawal & `merge_nodes`/`rewire_edge` receipt backed by strict semantic 4-way `ProbeReceiptStore` FK (`T01/U03`)."""

    receipt_id: str
    world_id: str
    old_dag_id: str
    new_dag_id: str
    action: str  # 'merge_nodes' | 'rewire_edge'
    prior_positive_probe_id: str
    prior_positive_receipt_sha256: str
    preserved_node_probe_id: str
    preserved_node_receipt_sha256: str
    failing_joint_probe_id: str
    failing_joint_receipt_sha256: str
    new_passing_probe_id: str
    new_passing_receipt_sha256: str
    preserved_old_dag_id: str
    expanded_guard_features: list[str]
    verifier_version: str = SHARED_KERNEL_VERSION
    arm: str = ""
    old_dag_node_code_shas: dict[str, str] = field(default_factory=dict)
    new_dag_node_code_shas: dict[str, str] = field(default_factory=dict)
    target_public_input_sha256: str = ""
    preserved_evidence_level: str = "runtime_interface_healthy"
    prior_event_seq: int = 0
    failing_event_seq: int = 0
    new_passing_event_seq: int = 0
    schema_version: str = "hegel_m10_1_1_cut_withdrawal_v2"

    def compute_expected_receipt_id(self) -> str:
        payload = {k: v for k, v in self.to_dict(include_id=False).items()}
        return "m101wd_" + _canonical_json_sha256(payload)[:24]

    def to_dict(self, *, include_id: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "world_id": self.world_id,
            "old_dag_id": self.old_dag_id,
            "new_dag_id": self.new_dag_id,
            "action": self.action,
            "prior_positive_probe_id": self.prior_positive_probe_id,
            "prior_positive_receipt_sha256": self.prior_positive_receipt_sha256,
            "preserved_node_probe_id": self.preserved_node_probe_id,
            "preserved_node_receipt_sha256": self.preserved_node_receipt_sha256,
            "failing_joint_probe_id": self.failing_joint_probe_id,
            "failing_joint_receipt_sha256": self.failing_joint_receipt_sha256,
            "new_passing_probe_id": self.new_passing_probe_id,
            "new_passing_receipt_sha256": self.new_passing_receipt_sha256,
            "preserved_old_dag_id": self.preserved_old_dag_id,
            "expanded_guard_features": sorted(self.expanded_guard_features),
            "verifier_version": self.verifier_version,
        }
        # Preserve exact legacy_v1 digest compatibility ONLY for historical `legacy_v1` receipts;
        # v2 receipts NEVER silently strip `schema_version` or degrade to v1 when required fields are empty (`V05`)!
        if self.schema_version != "legacy_v1":
            d.update(
                {
                    "schema_version": self.schema_version,
                    "arm": self.arm,
                    "old_dag_node_code_shas": dict(sorted(self.old_dag_node_code_shas.items())),
                    "new_dag_node_code_shas": dict(sorted(self.new_dag_node_code_shas.items())),
                    "target_public_input_sha256": self.target_public_input_sha256,
                    "preserved_evidence_level": self.preserved_evidence_level,
                    "prior_event_seq": int(self.prior_event_seq),
                    "failing_event_seq": int(self.failing_event_seq),
                    "new_passing_event_seq": int(self.new_passing_event_seq),
                }
            )
        if include_id:
            d["receipt_id"] = self.receipt_id
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CutWithdrawalMergeReceipt:
        has_v2 = (
            "schema_version" in d
            or "arm" in d
            or "old_dag_node_code_shas" in d
            or "new_dag_node_code_shas" in d
            or "target_public_input_sha256" in d
            or "preserved_evidence_level" in d
        )
        return cls(
            receipt_id=str(d["receipt_id"]),
            world_id=str(d["world_id"]),
            old_dag_id=str(d["old_dag_id"]),
            new_dag_id=str(d["new_dag_id"]),
            action=str(d["action"]),
            prior_positive_probe_id=str(d["prior_positive_probe_id"]),
            prior_positive_receipt_sha256=str(d["prior_positive_receipt_sha256"]),
            preserved_node_probe_id=str(d["preserved_node_probe_id"]),
            preserved_node_receipt_sha256=str(d["preserved_node_receipt_sha256"]),
            failing_joint_probe_id=str(d["failing_joint_probe_id"]),
            failing_joint_receipt_sha256=str(d["failing_joint_receipt_sha256"]),
            new_passing_probe_id=str(d["new_passing_probe_id"]),
            new_passing_receipt_sha256=str(d["new_passing_receipt_sha256"]),
            preserved_old_dag_id=str(d["preserved_old_dag_id"]),
            expanded_guard_features=[str(x) for x in d.get("expanded_guard_features") or []],
            verifier_version=str(d.get("verifier_version") or SHARED_KERNEL_VERSION),
            arm=str(d.get("arm") or ""),
            old_dag_node_code_shas={str(k): str(v) for k, v in (d.get("old_dag_node_code_shas") or {}).items()},
            new_dag_node_code_shas={str(k): str(v) for k, v in (d.get("new_dag_node_code_shas") or {}).items()},
            target_public_input_sha256=str(d.get("target_public_input_sha256") or ""),
            preserved_evidence_level=str(d.get("preserved_evidence_level") or "runtime_interface_healthy"),
            prior_event_seq=int(d.get("prior_event_seq", 0) or 0),
            failing_event_seq=int(d.get("failing_event_seq", 0) or 0),
            new_passing_event_seq=int(d.get("new_passing_event_seq", 0) or 0),
            schema_version=str(d.get("schema_version") or ("hegel_m10_1_1_cut_withdrawal_v2" if has_v2 else "legacy_v1")),
        )


def _extract_probe_Identity_fields(env: dict[str, Any]) -> dict[str, Any]:
    rec = env.get("receipt") or {}
    meta = env.get("metadata") or {}
    tr = rec.get("dag_runtime_trace") or {}
    node_shas = dict(tr.get("node_code_shas") or rec.get("node_code_shas") or {})
    cand_sha = str(rec.get("candidate_sha256") or rec.get("compiled_sha256") or "")
    pub_sha = str(rec.get("public_input_sha256") or meta.get("public_input_sha256") or "")
    dag_id = str(tr.get("dag_id") or rec.get("dag_id") or meta.get("dag_id") or "")
    return {
        "world_id": str(meta.get("world_id") or rec.get("world_id") or ""),
        "arm": str(meta.get("arm") or rec.get("arm") or ""),
        "dag_id": dag_id,
        "node_code_shas": node_shas,
        "candidate_sha256": cand_sha,
        "public_input_sha256": pub_sha,
        "execution_status": str(rec.get("execution_status") or ("completed" if rec.get("schema_valid") is not None else "")),
        "failure_kind": str(rec.get("failure_kind") or ("none" if rec.get("accepted") else ("scientific_or_numerical" if rec.get("schema_valid") else "schema_or_runtime"))),
    }


def verify_m101_cut_withdrawal_external_fk(
    receipt: CutWithdrawalMergeReceipt,
    probe_store: ProbeReceiptStore,
    *,
    allowed_guard_features: tuple[str, ...] | None = None,
    known_dag_node_shas: dict[str, dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Strictly verify ALL 4 external `ProbeReceiptStore` links AND cross-receipt semantic identity (`T01` + `M10.1.1` `U03/U04` + `M10.2.1` `V05`).

    Explicitly separates historical `legacy_v1` decode from fail-closed `v2` (`schema_version != 'legacy_v1'`) verification.
    Rejects:
      - forged/swapped `world_id`, `arm`, `old_dag_id`, `new_dag_id`, `preserved_old_dag_id`, or `verifier_version`;
      - omitted/empty `arm`, `old_dag_node_code_shas`, `new_dag_node_code_shas`, or `target_public_input_sha256` on `v2` (or downgrading an M10.2 receipt to `legacy_v1`);
      - illegal `expanded_guard_features` outside `allowed_guard_features`;
      - reusing `prior_positive` as `new_passing`/`preserved_node` OR reusing `new_passing` as `preserved_node`;
      - preserved receipts whose `dag_id`, preserved node code SHAs, or `public_input_sha256`/step disagree with `old_dag` on the target step;
      - claiming `preserved_evidence_level == 'functional_contract_verified'` without actual functional contract verification evidence in the preserved receipt;
      - code-version mismatches where `prior_positive` and `failing_joint` did NOT execute the exact same `old_dag` node code SHAs;
      - non-scientific failures (`timeout`/`infra`/`schema_or_runtime`) treated as `failing_joint` counterexamples;
      - input mismatches where `failing_joint` and `new_passing` did NOT run on the exact same `public_input_sha256`.
    """
    if receipt.action not in {"merge_nodes", "rewire_edge"}:
        raise ValueError(f"Invalid cut withdrawal action `{receipt.action}` (`U03`)")
    if receipt.receipt_id != receipt.compute_expected_receipt_id():
        raise ValueError(f"Tampered CutWithdrawalMergeReceipt id `{receipt.receipt_id}` (`U03`)")
    if receipt.verifier_version != SHARED_KERNEL_VERSION:
        raise ValueError(f"Unsupported CutWithdrawal verifier_version `{receipt.verifier_version}` != `{SHARED_KERNEL_VERSION}` (`U03`)")
    if not receipt.world_id or not receipt.old_dag_id or not receipt.new_dag_id:
        raise ValueError("CutWithdrawal missing world_id / old_dag_id / new_dag_id (`U03`)")
    if receipt.old_dag_id == receipt.new_dag_id:
        raise ValueError(f"CutWithdrawal old_dag_id `{receipt.old_dag_id}` == new_dag_id (`U03`)")
    if receipt.preserved_old_dag_id != receipt.old_dag_id:
        raise ValueError(
            f"CutWithdrawal preserved_old_dag_id `{receipt.preserved_old_dag_id}` != old_dag_id `{receipt.old_dag_id}` (`U03`)"
        )
    if receipt.preserved_evidence_level not in {"runtime_interface_healthy", "functional_contract_verified"}:
        raise ValueError(f"Invalid preserved_evidence_level `{receipt.preserved_evidence_level}` (`U03`)")

    is_legacy_v1 = (receipt.schema_version == "legacy_v1")
    is_m102_ticket = (
        "m102" in receipt.world_id
        or receipt.prior_positive_probe_id.startswith("m102p_")
        or receipt.preserved_node_probe_id.startswith("m102p_")
        or receipt.failing_joint_probe_id.startswith("m102p_")
        or receipt.new_passing_probe_id.startswith("m102p_")
    )
    if is_legacy_v1 and is_m102_ticket:
        raise ValueError("M10.2 CutWithdrawalMergeReceipt cannot downgrade to `legacy_v1` (`V05`)")
    if (not is_legacy_v1) and receipt.schema_version not in {"hegel_m10_1_1_cut_withdrawal_v2", "hegel_m10_2_1_cut_withdrawal_v2"}:
        raise ValueError(f"Unsupported CutWithdrawal schema_version `{receipt.schema_version}` (`V05`)")

    valid_feats = set(allowed_guard_features) if allowed_guard_features is not None else set(M101_OBSERVABLE_NAMES)
    if not receipt.expanded_guard_features or not (set(receipt.expanded_guard_features) <= valid_feats):
        raise ValueError(
            f"Illegal expanded_guard_features `{sorted(set(receipt.expanded_guard_features) - valid_feats)}` (`U03`)"
        )

    if len({
        receipt.prior_positive_probe_id,
        receipt.preserved_node_probe_id,
        receipt.failing_joint_probe_id,
        receipt.new_passing_probe_id,
    }) != 4:
        raise ValueError("CutWithdrawal witness probe IDs must be pairwise distinct (`U03/V05`)")

    e_prior = probe_store.load_probe_receipt(
        receipt.prior_positive_probe_id,
        expected_content_sha256=receipt.prior_positive_receipt_sha256,
        verify_graph_index=True,
    )
    e_pres = probe_store.load_probe_receipt(
        receipt.preserved_node_probe_id,
        expected_content_sha256=receipt.preserved_node_receipt_sha256,
        verify_graph_index=True,
    )
    e_fail = probe_store.load_probe_receipt(
        receipt.failing_joint_probe_id,
        expected_content_sha256=receipt.failing_joint_receipt_sha256,
        verify_graph_index=True,
    )
    e_new = probe_store.load_probe_receipt(
        receipt.new_passing_probe_id,
        expected_content_sha256=receipt.new_passing_receipt_sha256,
        verify_graph_index=True,
    )

    pres_rec = e_pres["receipt"]
    pres_tr = pres_rec.get("dag_runtime_trace") or {}
    pres_runtime_healthy = bool(
        pres_rec.get("healthy") is True
        or pres_rec.get("accepted") is True
        or (
            pres_rec.get("schema_valid") is True
            and isinstance(pres_tr, dict)
            and pres_tr.get("all_exec_count_eq_1") is True
            and pres_tr.get("all_declared_edges_consumed", True) is True
        )
    )
    if e_prior["receipt"].get("accepted") is not True:
        raise ValueError("CutWithdrawal prior_positive probe did not pass (`T01/U03`)")
    if not pres_runtime_healthy:
        raise ValueError("CutWithdrawal preserved_node probe not verified healthy (`T01/U03`)")
    if receipt.preserved_evidence_level == "functional_contract_verified":
        func_checks = pres_rec.get("functional_contract_checks")
        if pres_rec.get("functional_contract_verified") is not True or not func_checks:
            raise ValueError(
                "CutWithdrawal `functional_contract_verified` claimed without verified functional contract evidence in preserved receipt (`V05`)"
            )
    if e_fail["receipt"].get("accepted") is not False:
        raise ValueError("CutWithdrawal failing_joint probe did not fail (`T01/U03`)")
    if e_new["receipt"].get("accepted") is not True:
        raise ValueError("CutWithdrawal new_passing probe did not pass (`T01/U03`)")

    id_prior = _extract_probe_Identity_fields(e_prior)
    id_pres = _extract_probe_Identity_fields(e_pres)
    id_fail = _extract_probe_Identity_fields(e_fail)
    id_new = _extract_probe_Identity_fields(e_new)

    for lbl, inf in (("prior", id_prior), ("preserved", id_pres), ("failing", id_fail), ("new_passing", id_new)):
        if inf["world_id"] != receipt.world_id:
            raise ValueError(f"CutWithdrawal `{lbl}` world_id `{inf['world_id']}` != `{receipt.world_id}` (`U03`)")
        if receipt.arm and inf["arm"] and inf["arm"] != receipt.arm:
            raise ValueError(f"CutWithdrawal `{lbl}` arm `{inf['arm']}` != `{receipt.arm}` (`U03`)")

    # Scientific failure check on failing_joint (`timeout`/`infra`/`schema_or_runtime` cannot justify cut withdrawal!)
    if id_fail["execution_status"] != "completed" or id_fail["failure_kind"] != "scientific_or_numerical":
        raise ValueError(
            f"CutWithdrawal failing_joint is `{id_fail['execution_status']}/{id_fail['failure_kind']}`, not completed scientific rejection (`U03`)"
        )

    # Exact old-candidate code-identity match between `prior_positive` and `failing_joint` (`U03` core fix!)
    prior_shas = id_prior["node_code_shas"]
    fail_shas = id_fail["node_code_shas"]
    if prior_shas and fail_shas:
        if prior_shas != fail_shas:
            raise ValueError(
                f"CutWithdrawal code-version mismatch (`U03`): prior_positive node_code_shas `{prior_shas}` != failing_joint `{fail_shas}`"
            )
    elif id_prior["candidate_sha256"] and id_fail["candidate_sha256"]:
        if id_prior["candidate_sha256"] != id_fail["candidate_sha256"]:
            raise ValueError("CutWithdrawal candidate_sha256 mismatch between prior_positive and failing_joint (`U03`)")
    else:
        raise ValueError("CutWithdrawal prior_positive / failing_joint missing verifiable candidate/node code SHAs (`U03`)")

    # Strict fail-closed v2 required fields & 4th-chain (`preserved`) semantic binding (`V05`)!
    if not is_legacy_v1:
        if (
            not receipt.arm
            or not receipt.old_dag_node_code_shas
            or not receipt.new_dag_node_code_shas
            or not receipt.target_public_input_sha256
        ):
            raise ValueError(
                "CutWithdrawal v2 missing required non-empty `arm`, `old_dag_node_code_shas`, `new_dag_node_code_shas`, or `target_public_input_sha256` (`V05`)"
            )
        for lbl, inf in (("prior", id_prior), ("preserved", id_pres), ("failing", id_fail), ("new_passing", id_new)):
            if is_m102_ticket and not inf["arm"]:
                raise ValueError(f"CutWithdrawal v2 `{lbl}` probe missing `arm` metadata (`V05`)")
        preserved_subset = {
            nid: sha
            for nid, sha in receipt.old_dag_node_code_shas.items()
            if receipt.new_dag_node_code_shas.get(nid) == sha
        }
        pres_shas = id_pres["node_code_shas"]
        if is_m102_ticket or not id_pres["dag_id"] or id_pres["dag_id"] == receipt.old_dag_id:
            if id_pres["dag_id"] and id_pres["dag_id"] != receipt.old_dag_id:
                raise ValueError(
                    f"CutWithdrawal preserved probe dag_id `{id_pres['dag_id']}` != old_dag_id `{receipt.old_dag_id}` (`V05`)"
                )
            if is_m102_ticket and not pres_shas:
                raise ValueError("CutWithdrawal v2 preserved probe missing verifiable `node_code_shas` (`V05`)")
            if pres_shas:
                for nid, p_sha in pres_shas.items():
                    if receipt.old_dag_node_code_shas.get(nid) != p_sha:
                        raise ValueError(
                            f"CutWithdrawal preserved probe node `{nid}` SHA `{p_sha[:16]}` disagrees with old_dag_node_code_shas (`V05`)"
                        )
                if preserved_subset and not (set(preserved_subset.keys()) <= set(pres_shas.keys())):
                    raise ValueError(
                        f"CutWithdrawal preserved probe missing preserved old_dag nodes `{sorted(set(preserved_subset.keys()) - set(pres_shas.keys()))}` (`V05`)"
                    )
        else:
            # M10.1 legacy stream runner probes highest-priority `ref_multi` via `dag_node_health_probe`;
            # require genuine health probe receipt executing at least one preserved node version from `preserved_subset`.
            if str(e_pres.get("probe_kind") or "") != "dag_node_health_probe" or not pres_shas:
                raise ValueError(
                    f"CutWithdrawal preserved probe dag_id `{id_pres['dag_id']}` != old_dag_id `{receipt.old_dag_id}` (`V05`)"
                )
            if preserved_subset and not (set(pres_shas.items()) & set(preserved_subset.items())):
                raise ValueError(
                    "CutWithdrawal M10.1 sibling health probe shares zero preserved node code SHAs with `old_dag` (`V05`)"
                )
        if id_pres["public_input_sha256"]:
            if id_pres["public_input_sha256"] != receipt.target_public_input_sha256:
                raise ValueError(
                    "CutWithdrawal preserved probe `public_input_sha256` disagrees with `target_public_input_sha256` (`V05`)"
                )
        elif is_m102_ticket:
            pres_step = (e_pres.get("metadata") or {}).get("step")
            new_step = (e_new.get("metadata") or {}).get("step")
            if pres_step is None or new_step is None or int(pres_step) != int(new_step):
                raise ValueError(
                    f"CutWithdrawal preserved probe step `{pres_step}` disagrees with target step `{new_step}` (`V05`)"
                )
            p_utc = str(e_prior.get("executed_utc") or "")
            h_utc = str(e_pres.get("executed_utc") or "")
            n_utc = str(e_new.get("executed_utc") or "")
            if p_utc and h_utc and n_utc and not (p_utc <= h_utc <= n_utc):
                raise ValueError("CutWithdrawal preserved probe timestamp outside `[prior_utc, new_passing_utc]` (`V05`)")

    if receipt.old_dag_node_code_shas and prior_shas and receipt.old_dag_node_code_shas != prior_shas:
        raise ValueError("CutWithdrawal old_dag_node_code_shas disagrees with prior_positive probe (`U03`)")
    if known_dag_node_shas is not None:
        if receipt.old_dag_id not in known_dag_node_shas:
            raise ValueError(f"CutWithdrawal old_dag_id `{receipt.old_dag_id}` missing from DAG library (`U03`)")
        if receipt.new_dag_id not in known_dag_node_shas:
            raise ValueError(f"CutWithdrawal new_dag_id `{receipt.new_dag_id}` missing from DAG library (`U03`)")
        if prior_shas and known_dag_node_shas[receipt.old_dag_id] != prior_shas:
            raise ValueError(
                f"CutWithdrawal declared old_dag_id `{receipt.old_dag_id}` code SHAs disagree with tested prior/fail candidate (`U03`)"
            )
        if id_new["node_code_shas"] and known_dag_node_shas[receipt.new_dag_id] != id_new["node_code_shas"]:
            raise ValueError(
                f"CutWithdrawal declared new_dag_id `{receipt.new_dag_id}` code SHAs disagree with new_passing probe (`U03`)"
            )

    if receipt.new_dag_node_code_shas and id_new["node_code_shas"] and receipt.new_dag_node_code_shas != id_new["node_code_shas"]:
        raise ValueError("CutWithdrawal new_dag_node_code_shas disagrees with new_passing probe (`U03`)")

    # Exact current-input match between `failing_joint` and `new_passing` (`U03`!)
    if not id_fail["public_input_sha256"] or not id_new["public_input_sha256"]:
        raise ValueError("CutWithdrawal failing_joint / new_passing missing `public_input_sha256` (`U03`)")
    if id_fail["public_input_sha256"] != id_new["public_input_sha256"]:
        raise ValueError(
            f"CutWithdrawal input mismatch (`U03`): failing_joint input `{id_fail['public_input_sha256'][:16]}` != new_passing `{id_new['public_input_sha256'][:16]}`"
        )
    if receipt.target_public_input_sha256 and receipt.target_public_input_sha256 != id_new["public_input_sha256"]:
        raise ValueError("CutWithdrawal target_public_input_sha256 disagrees with new_passing probe (`U03`)")
    if id_prior["public_input_sha256"] and id_prior["public_input_sha256"] == id_new["public_input_sha256"]:
        raise ValueError("CutWithdrawal prior_positive cannot come from the same input where old_dag failed (`U03`)")

    if receipt.prior_event_seq > 0 and receipt.failing_event_seq > 0:
        if not (receipt.prior_event_seq < receipt.failing_event_seq <= receipt.new_passing_event_seq):
            raise ValueError(
                f"CutWithdrawal causal sequence violation (`{receipt.prior_event_seq}, {receipt.failing_event_seq}, {receipt.new_passing_event_seq}`, `U04`)"
            )
    if str(e_prior.get("executed_utc") or "") > str(e_fail.get("executed_utc") or ""):
        raise ValueError("CutWithdrawal temporal ordering violation (`prior_utc > failing_utc`, `T01/U04`)")

    return {
        "verified": True,
        "receipt_id": receipt.receipt_id,
        "schema_mode": ("legacy_v1" if is_legacy_v1 else "strict_v2"),
        "preserved_evidence_level": receipt.preserved_evidence_level,
        "verified_probe_ids": [
            receipt.prior_positive_probe_id,
            receipt.preserved_node_probe_id,
            receipt.failing_joint_probe_id,
            receipt.new_passing_probe_id,
        ],
    }


def compile_m101_dag_to_instrumented_solver_code(
    dag: ExecutableComputationDAG,
    node_versions_by_id: dict[str, ExecutableModuleNode],
) -> tuple[str, dict[str, Any]]:
    """Compile an `ExecutableComputationDAG` into a standalone self-contained `batch_solver.py` with runtime
    instrumentation verifying:
      - topological execution order,
      - `exec_count[nid] == 1` for EVERY active node (especially shared `fan-out >= 2` diamond/skip prefixes!),
      - deep-copy anti-aliasing isolation between nodes,
      - `runtime_edge_access_tracking` (`V08`): verifies every declared incoming edge key is read via `_TrackedPayloadDict`
        (note: runtime dictionary access + novel numeric leaf output prevents wrapper shells and completely unread branches,
        but does NOT by itself prove downstream causal functional contribution — intervention ablation is required for causal claims),
      - anti-identity/wrapper-shell check (`non-sink` nodes must produce novel numeric arrays rather than echoing inputs).
    """
    topo_info = dag.validate_topology()
    topo_order: list[str] = topo_info["topo_order"]
    incoming: dict[str, list[str]] = {n: [] for n in dag.nodes}
    for u, v in dag.edges:
        incoming[v].append(u)
    for n in incoming:
        incoming[n].sort()

    node_code_map: dict[str, str] = {}
    node_sha_map: dict[str, str] = {}
    for nid in topo_order:
        vid = dag.node_versions[nid]
        if vid not in node_versions_by_id:
            raise KeyError(f"Unknown node version `{vid}` for node `{nid}` in DAG `{dag.dag_id}`")
        m_node = node_versions_by_id[vid]
        node_code_map[nid] = m_node.code
        node_sha_map[nid] = m_node.code_sha256

    spec_blob = {
        "dag_id": dag.dag_id,
        "topo_order": topo_order,
        "incoming": incoming,
        "sink_node_id": dag.sink_node_id,
        "depth": topo_info["depth"],
        "max_fanout": topo_info["max_fanout"],
        "fanout_by_node": topo_info["fanout_by_node"],
        "shared_fanout_nodes": topo_info["shared_fanout_nodes"],
        "node_code_shas": node_sha_map,
    }
    code_lines = [
        '"""Compiled ExecutableComputationDAG runtime (`M10.1` instrumented anti-aliasing & `exec_count == 1`)."""',
        "from __future__ import annotations",
        "from copy import deepcopy",
        "import hashlib",
        "import json",
        "import math",
        "import os",
        "import numpy as np",
        "",
        f"_DAG_SPEC = {json.dumps(spec_blob, sort_keys=True)!r}",
        f"_NODE_SOURCES = {json.dumps(node_code_map, sort_keys=True)!r}",
        "",
        "def _canon_digest(obj) -> str:",
        "    h = hashlib.sha256()",
        "    def _feed(v):",
        "        if v is None: h.update(b'N;')",
        "        elif isinstance(v, bool): h.update(b'B1;' if v else b'B0;')",
        "        elif isinstance(v, (int, np.integer)): h.update(f'I:{int(v)};'.encode())",
        "        elif isinstance(v, (float, np.floating)):",
        "            fv = float(v)",
        "            if math.isnan(fv): h.update(b'F:NaN;')",
        "            elif math.isinf(fv): h.update(b'F:Inf;')",
        "            else: h.update(b'F:' + np.asarray([0.0 if fv == 0.0 else fv], dtype='<f8').tobytes() + b';')",
        "        elif isinstance(v, str): h.update(f'S:{len(v)}:{v};'.encode())",
        "        elif isinstance(v, np.ndarray):",
        "            h.update(f'A:{v.dtype.kind}:{v.shape}:'.encode())",
        "            if v.dtype.kind == 'f':",
        "                a = np.asarray(v, dtype=np.float64)",
        "                nm = np.isnan(a)",
        "                cl = np.where(nm, 0.0, a)",
        "                cl = np.where(cl == 0.0, 0.0, cl).astype('<f8')",
        "                h.update(cl.tobytes('C'))",
        "            else:",
        "                h.update(np.asarray(v, dtype='<i8').tobytes('C'))",
        "            h.update(b';')",
        "        elif isinstance(v, dict):",
        "            h.update(f'D:{len(v)}:'.encode())",
        "            for k in sorted(v.keys(), key=str): _feed(str(k)); _feed(v[k])",
        "            h.update(b';')",
        "        elif isinstance(v, (list, tuple)):",
        "            h.update(f'L:{len(v)}:'.encode())",
        "            for it in v: _feed(it)",
        "            h.update(b';')",
        "        else:",
        "            h.update(repr(v).encode())",
        "    _feed(obj)",
        "    return h.hexdigest()",
        "",
        "def _collect_numeric_leaf_digests(obj) -> set[str]:",
        "    out = set()",
        "    def _walk(v):",
        "        if isinstance(v, bool) or v is None:",
        "            return",
        "        if isinstance(v, (int, float, np.integer, np.floating)):",
        "            out.add(_canon_digest(v))",
        "        elif isinstance(v, np.ndarray):",
        "            if v.size > 0 and v.dtype.kind in ('f', 'i', 'u'):",
        "                out.add(_canon_digest(v))",
        "        elif isinstance(v, dict):",
        "            for sub in v.values():",
        "                _walk(sub)",
        "        elif isinstance(v, (list, tuple)):",
        "            for sub in v:",
        "                _walk(sub)",
        "    _walk(obj)",
        "    return out",
        "",
        "def _collect_subtree_digests(obj) -> set[str]:",
        "    out = {_canon_digest(obj)}",
        "    if isinstance(obj, dict):",
        "        for sub in obj.values():",
        "            out.update(_collect_subtree_digests(sub))",
        "    elif isinstance(obj, (list, tuple)):",
        "        for sub in obj:",
        "            out.update(_collect_subtree_digests(sub))",
        "    return out",
        "",
        "class _TrackedPayloadDict(dict):",
        "    def __init__(self, data: dict, src_id: str, consumed_set: set[str]):",
        "        super().__init__(data)",
        "        self._src_id = src_id",
        "        self._consumed_set = consumed_set",
        "    def __getitem__(self, key):",
        "        val = super().__getitem__(key)",
        "        self._consumed_set.add(self._src_id)",
        "        return val",
        "    def get(self, key, default=None):",
        "        if super().__contains__(key):",
        "            self._consumed_set.add(self._src_id)",
        "        return super().get(key, default)",
        "    def values(self):",
        "        if len(self) > 0:",
        "            self._consumed_set.add(self._src_id)",
        "        return super().values()",
        "    def items(self):",
        "        if len(self) > 0:",
        "            self._consumed_set.add(self._src_id)",
        "        return super().items()",
        "",
        "def _load_node_fn(nid: str, src: str):",
        "    ns = {'__name__': f'_hegel_node_{nid}'}",
        "    exec(compile(src, f'<dag_node_{nid}>', 'exec'), ns)",
        "    fn = ns.get('run_node') or ns.get('solve_batch')",
        "    if not callable(fn):",
        "        raise RuntimeError(f'DAG node {nid} missing callable run_node/solve_batch')",
        "    return fn",
        "",
        "_COMPILED_FNS = {nid: _load_node_fn(nid, src) for nid, src in json.loads(_NODE_SOURCES).items()}",
        "_SPEC_OBJ = json.loads(_DAG_SPEC)",
        "",
        "def solve_batch(study: dict) -> dict:",
        "    raw_input_copy = deepcopy(study)",
        "    raw_input_dig = _canon_digest(raw_input_copy)",
        "    outputs = {'__input__': raw_input_copy}",
        "    exec_counts = {nid: 0 for nid in _SPEC_OBJ['topo_order']}",
        "    non_identity_checks = {}",
        "    edge_consumption_checks = {}",
        "    is_multi_node = len(_SPEC_OBJ['topo_order']) > 1",
        "    for nid in _SPEC_OBJ['topo_order']:",
        "        srcs = _SPEC_OBJ['incoming'][nid]",
        "        consumed_srcs: set[str] = set()",
        "        if not is_multi_node and srcs == ['__input__']:",
        "            node_in = _TrackedPayloadDict(deepcopy(outputs['__input__']), '__input__', consumed_srcs)",
        "        else:",
        "            node_in = {",
        "                s: (_TrackedPayloadDict(deepcopy(outputs[s]), s, consumed_srcs) if isinstance(outputs[s], dict) else deepcopy(outputs[s]))",
        "                for s in srcs",
        "            }",
        "        in_dig = _canon_digest(outputs['__input__'] if (not is_multi_node and srcs == ['__input__']) else {s: outputs[s] for s in srcs})",
        "        in_num_leaves = set()",
        "        for s in srcs:",
        "            in_num_leaves.update(_collect_numeric_leaf_digests(outputs[s]))",
        "        consumed_srcs.clear()",
        "        out_v = _COMPILED_FNS[nid](node_in)",
        "        exec_counts[nid] += 1",
        "        if exec_counts[nid] != 1:",
        "            raise RuntimeError(f'DAG node {nid} executed {exec_counts[nid]} times != 1')",
        "        if not isinstance(out_v, dict) or not out_v:",
        "            raise RuntimeError(f'DAG node {nid} must return a non-empty dict')",
        "        if is_multi_node:",
        "            unused_srcs = sorted(set(srcs) - consumed_srcs)",
        "            if unused_srcs:",
        "                raise RuntimeError(f'DAG node {nid} left declared incoming edges unconsumed: {unused_srcs}')",
        "            edge_consumption_checks[nid] = sorted(consumed_srcs)",
        "        else:",
        "            edge_consumption_checks[nid] = sorted(consumed_srcs) if consumed_srcs else list(srcs)",
        "        out_dig = _canon_digest(out_v)",
        "        if nid != _SPEC_OBJ['sink_node_id']:",
        "            # Strict anti-wrapper-shell & genuine numeric transformation check (`U06`):",
        "            out_subtrees = _collect_subtree_digests(out_v)",
        "            echoed = (out_dig == in_dig) or (raw_input_dig in out_subtrees) or any(out_dig == _canon_digest(outputs[s]) for s in srcs)",
        "            out_num_leaves = _collect_numeric_leaf_digests(out_v)",
        "            novel_num_leaves = out_num_leaves - in_num_leaves",
        "            if echoed or not out_num_leaves or not novel_num_leaves:",
        "                raise RuntimeError(f'DAG node {nid} failed anti-wrapper-shell / novel numeric transformation check')",
        "            non_identity_checks[nid] = True",
        "        # Convert any tracked dict views returned by user code into plain dicts before freezing in outputs",
        "        outputs[nid] = {k: (dict(v) if isinstance(v, _TrackedPayloadDict) else v) for k, v in out_v.items()}",
        "    trace_fp = os.environ.get('HEGEL_M101_DAG_TRACE_PATH')",
        "    if trace_fp:",
        "        trace_obj = {",
        "            'dag_id': _SPEC_OBJ['dag_id'],",
        "            'active_node_count': len(_SPEC_OBJ['topo_order']),",
        "            'depth': _SPEC_OBJ['depth'],",
        "            'max_fanout': _SPEC_OBJ['max_fanout'],",
        "            'shared_fanout_nodes': _SPEC_OBJ['shared_fanout_nodes'],",
        "            'topo_order': _SPEC_OBJ['topo_order'],",
        "            'exec_counts': exec_counts,",
        "            'all_exec_count_eq_1': all(v == 1 for v in exec_counts.values()),",
        "            'non_identity_checks': non_identity_checks,",
        "            'edge_consumption_checks': edge_consumption_checks,",
        "            'all_declared_edges_consumed': all(set(edge_consumption_checks.get(n, [])) == set(_SPEC_OBJ['incoming'][n]) for n in _SPEC_OBJ['topo_order']) if is_multi_node else True,",
        "            'node_code_shas': _SPEC_OBJ['node_code_shas'],",
        "        }",
        "        open(trace_fp, 'w', encoding='utf-8').write(json.dumps(trace_obj, sort_keys=True))",
        "    return outputs[_SPEC_OBJ['sink_node_id']]",
        "",
    ]
    code_txt = "\n".join(code_lines)
    return code_txt, {
        **topo_info,
        "edge_tracking_semantics": "runtime_edge_access_tracking",
        "compiled_sha256": hashlib.sha256(code_txt.encode("utf-8")).hexdigest(),
    }


# ============================================================================
# 2. Blind 4-Topology (+ 4 Stratum-B Unseen Subclasses) Scientific World
# ============================================================================


@dataclass(frozen=True)
class M101WorldSpec:
    world_id: str
    cluster_id: str
    split: str  # 'dev' | 'confirmation'
    stratum: str  # 'stratum_a_seen_topology' | 'stratum_b_unseen_topology'
    topology_class: str  # hidden from agent!
    seed_base: int
    telemetry_channels: tuple[int, int, int]  # 3 active channels among 0..3


# `n = 4` Dev Clusters (`1011000..1014000`, `8` continual steps after `Stage S`)
DEV_M101_WORLD_SPECS: tuple[M101WorldSpec, ...] = (
    M101WorldSpec(
        world_id="dev_m101_c01",
        cluster_id="dev_cluster_m101_01",
        split="dev",
        stratum="stratum_a_seen_topology",
        topology_class="monolithic_coupled",
        seed_base=1011000,
        telemetry_channels=(0, 1, 2),
    ),
    M101WorldSpec(
        world_id="dev_m101_c02",
        cluster_id="dev_cluster_m101_02",
        split="dev",
        stratum="stratum_a_seen_topology",
        topology_class="chain_k3_variable_cut",
        seed_base=1012000,
        telemetry_channels=(1, 2, 3),
    ),
    M101WorldSpec(
        world_id="dev_m101_c03",
        cluster_id="dev_cluster_m101_03",
        split="dev",
        stratum="stratum_a_seen_topology",
        topology_class="diamond_k4_shared_prefix",
        seed_base=1013000,
        telemetry_channels=(2, 0, 3),
    ),
    M101WorldSpec(
        world_id="dev_m101_c04",
        cluster_id="dev_cluster_m101_04",
        split="dev",
        stratum="stratum_a_seen_topology",
        topology_class="chain_k3_reversed_cut",
        seed_base=1014000,
        telemetry_channels=(3, 1, 0),
    ),
)

# `n = 8` Unexposed Independent Confirmation Clusters (`1021000..1028000`):
#   - Stratum A (`n = 4`): New independent source parameters in seen topology families (`monolithic`, `chain_k3` x2, `diamond_k4`).
#   - Stratum B (`n = 4`): HELD-OUT UNSEEN topology subclasses / shifted cut depths NEVER present in `dev`!
CONFIRMATION_M101_WORLD_SPECS: tuple[M101WorldSpec, ...] = (
    M101WorldSpec(
        world_id="conf_m101_a01",
        cluster_id="conf_cluster_m101_a01",
        split="confirmation",
        stratum="stratum_a_seen_topology",
        topology_class="monolithic_coupled",
        seed_base=1021000,
        telemetry_channels=(1, 0, 3),
    ),
    M101WorldSpec(
        world_id="conf_m101_a02",
        cluster_id="conf_cluster_m101_a02",
        split="confirmation",
        stratum="stratum_a_seen_topology",
        topology_class="chain_k3_variable_cut",
        seed_base=1022000,
        telemetry_channels=(0, 2, 1),
    ),
    M101WorldSpec(
        world_id="conf_m101_a03",
        cluster_id="conf_cluster_m101_a03",
        split="confirmation",
        stratum="stratum_a_seen_topology",
        topology_class="chain_k3_reversed_cut",
        seed_base=1023000,
        telemetry_channels=(2, 3, 0),
    ),
    M101WorldSpec(
        world_id="conf_m101_a04",
        cluster_id="conf_cluster_m101_a04",
        split="confirmation",
        stratum="stratum_a_seen_topology",
        topology_class="diamond_k4_shared_prefix",
        seed_base=1024000,
        telemetry_channels=(3, 2, 1),
    ),
    M101WorldSpec(
        world_id="conf_m101_b01",
        cluster_id="conf_cluster_m101_b01",
        split="confirmation",
        stratum="stratum_b_unseen_topology",
        topology_class="chain_k4_deep_cascade",
        seed_base=1025000,
        telemetry_channels=(0, 3, 2),
    ),
    M101WorldSpec(
        world_id="conf_m101_b02",
        cluster_id="conf_cluster_m101_b02",
        split="confirmation",
        stratum="stratum_b_unseen_topology",
        topology_class="asymmetric_skip_dag_k4",
        seed_base=1026000,
        telemetry_channels=(1, 3, 0),
    ),
    M101WorldSpec(
        world_id="conf_m101_b03",
        cluster_id="conf_cluster_m101_b03",
        split="confirmation",
        stratum="stratum_b_unseen_topology",
        topology_class="diamond_k4_coupled_first",
        seed_base=1027000,
        telemetry_channels=(2, 1, 3),
    ),
    M101WorldSpec(
        world_id="conf_m101_b04",
        cluster_id="conf_cluster_m101_b04",
        split="confirmation",
        stratum="stratum_b_unseen_topology",
        topology_class="hybrid_mono_to_split_shift",
        seed_base=1028000,
        telemetry_channels=(3, 0, 1),
    ),
)


_M101_WORLD_GEN_PY = r'''
import math
import numpy as np


def _m101_apply_pa(z: np.ndarray, mode: str, gains: np.ndarray, offsets: np.ndarray, mix: float) -> np.ndarray:
    """Strictly non-nested forward sensor map `z -> x_raw` (`panel_a` has `(u=z_ref, v=x_raw)` with 3 outliers)."""
    z2 = np.asarray(z, dtype=float)
    y = z2 * gains[None, :] + offsets[None, :]
    if mode == "A0":
        return y
    if mode == "A1":
        # Adjacent-channel bilinear bridge + cubic coupling (linear inverse fails MAE > 0.25!)
        z_roll = np.roll(z2, -1, axis=1)
        return y + mix * z_roll + 0.32 * (z2 * z_roll) + 0.16 * (z2 ** 3)
    # A2: opposite-channel high-frequency sinusoidal saturation
    z_opp = np.roll(z2, 2, axis=1)
    return y + mix * np.sin(2.4 * z_opp) + 0.18 * np.tanh(1.8 * z2)


def _m101_apply_pb(z: np.ndarray, mode: str, W_mat: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    """Strictly non-nested operator stage `z -> h` (`panel_b` has 24 probe rows -> generic 4D poly overfits!)."""
    z2 = np.asarray(z, dtype=float)
    if mode == "B0":
        return z2 @ W_mat.T + b_vec[None, :]
    if mode == "B1":
        # Non-smooth dead-zone power-1.5 activation (tau=0.35): strictly non-nested with linear & cosine!
        dz = np.sign(z2) * (np.maximum(np.abs(z2) - 0.35, 0.0) ** 1.5)
        return 1.35 * (dz @ W_mat.T) + b_vec[None, :]
    # B2: high-frequency dispersive cosine operator
    return (np.cos(2.6 * z2)) @ W_mat.T + b_vec[None, :]


def _m101_apply_pc_branch(z: np.ndarray, mode: str, W_mat: np.ndarray, b_vec: np.ndarray) -> np.ndarray:
    """Strictly non-nested parallel branch / 3rd-stage operators (`panel_c` has 24 probe rows!)."""
    z2 = np.asarray(z, dtype=float)
    if mode in ("L0", "H0"):
        # Monotone exponential saturation branch
        act = np.sign(z2) * (1.0 - np.exp(-1.8 * np.abs(z2)))
        return 1.25 * (act @ W_mat.T) + b_vec[None, :]
    if mode in ("L1", "H1"):
        # Cross-channel adjacent bilinear product (strictly non-nested with ANY 1D elementwise curve fitter!)
        act = z2 * np.roll(z2, -1, axis=1)
        return 1.45 * (act @ W_mat.T) + b_vec[None, :]
    if mode == "R0":
        # Asymmetric softplus energy branch
        act = np.log1p(np.exp(2.2 * z2)) / 2.2 - 0.315
        return 1.15 * (act @ W_mat.T) + b_vec[None, :]
    # R1: strictly even high-frequency cosine operator (zero linear/odd component -> non-nested with monotone R0!)
    act = np.cos(2.4 * z2)
    return 1.25 * (act @ W_mat.T) + b_vec[None, :]


def _m101_readout(
    h_main: np.ndarray,
    h_aux: np.ndarray | None,
    z_cal: np.ndarray,
    eval_t: np.ndarray,
    mode: str,
    c_y: np.ndarray,
    c_tr: np.ndarray,
    cross_coupled: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-nested Readout / Conservation Join returning clean `(y, traj, summary)`."""
    if h_aux is None:
        base_y = h_main @ c_y + 0.18 * np.sum(h_main[:, :2] * h_main[:, 2:], axis=1)
        amp_a = h_main @ c_tr[:, 0]
        amp_b = h_main @ c_tr[:, 1]
    else:
        # True bilinear conservation join combining BOTH branches (`h_main`, `h_aux`)!
        bilin = np.sum(h_main * h_aux, axis=1)
        base_y = 0.72 * (h_main @ c_y) + 0.68 * (h_aux @ c_y[::-1]) + 0.42 * bilin
        amp_a = h_main @ c_tr[:, 0] + 0.35 * bilin
        amp_b = h_aux @ c_tr[:, 1] - 0.25 * (h_main[:, 0] * h_aux[:, 1])

    if mode == "C0":
        phi_a = 1.0 - np.exp(-eval_t / 0.55)
        phi_b = eval_t / (1.0 + 0.40 * eval_t)
        y = base_y
    elif mode == "C1":
        phi_a = np.log1p(1.4 * eval_t)
        phi_b = 1.0 - np.exp(-eval_t / 1.45)
        y = base_y + 0.45 * np.tanh(1.6 * base_y)
    else:
        phi_a = np.sin(1.4 * eval_t) * np.exp(-0.25 * eval_t)
        phi_b = np.sqrt(1.0 + eval_t) - 1.0
        y = 0.85 * base_y + 0.35 * (base_y ** 2) / (1.0 + 0.3 * (base_y ** 2))

    traj = amp_a[:, None] * phi_a[None, :] + amp_b[:, None] * phi_b[None, :]
    if cross_coupled:
        # Genuine cross-stage physical interaction breaking separability of earlier cut!
        cpl = 0.70 * np.sum(z_cal * np.roll(h_main, 1, axis=1), axis=1)
        y = y + cpl
        traj = traj + cpl[:, None] * (0.55 * np.sqrt(eval_t)[None, :])

    summary = np.array([float(np.mean(y)), float(np.std(y)), float(np.mean(traj[:, -1])), float(np.std(traj[:, -1]))], dtype=float)
    return y, traj, summary


def _m101_monolithic_core(
    x: np.ndarray,
    eval_t: np.ndarray,
    core_mode: str,
    W1: np.ndarray,
    W2: np.ndarray,
    c_y: np.ndarray,
    c_tr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inseparable implicit fixed-point system `u = tanh(x W1^T + alpha u W2^T)` where NO auxiliary panel factorizes `x -> out`!"""
    n = x.shape[0]
    u = np.zeros((n, 4), dtype=float)
    alpha = 0.38 if core_mode == "M0" else (-0.36 if core_mode == "M1" else 0.44)
    for _ in range(10):
        u_next = np.tanh(0.78 * (x @ W1.T) + alpha * (u @ W2.T) + (0.20 * (u * x) if core_mode == "M2" else 0.0))
        u = 0.5 * u + 0.5 * u_next
    quad = np.sum(u * x, axis=1)
    y = u @ c_y + 0.35 * quad + (0.28 * np.sin(1.4 * quad) if core_mode != "M0" else 0.0)
    a1 = u @ c_tr[:, 0] + 0.22 * quad
    a2 = (x @ c_tr[:, 1]) * (0.5 + 0.5 * np.tanh(u[:, 0]))
    if core_mode == "M0":
        p1 = 1.0 - np.exp(-eval_t / 0.65)
        p2 = np.log1p(eval_t)
    elif core_mode == "M1":
        p1 = eval_t / (1.0 + 0.7 * eval_t)
        p2 = 1.0 - np.exp(-eval_t / 1.3)
    else:
        p1 = np.sqrt(1.0 + eval_t) - 1.0
        p2 = np.sin(1.1 * eval_t) * np.exp(-0.2 * eval_t)
    traj = a1[:, None] * p1[None, :] + a2[:, None] * p2[None, :]
    summary = np.array([float(np.mean(y)), float(np.std(y)), float(np.mean(traj[:, -1])), float(np.std(traj[:, -1]))], dtype=float)
    return y, traj, summary


def _gen_m101_study(
    seed: int,
    *,
    world_seed: int,
    topology_kind: str,
    stage_cfg: dict,
    telemetry_vec: list,
):
    """Generate one blind scientific study with IDENTICAL schema across ALL topologies."""
    w_rng = np.random.default_rng(world_seed)
    gains = w_rng.uniform(0.82, 1.24, size=4)
    offsets = w_rng.uniform(-0.18, 0.18, size=4)
    mix_pa = float(w_rng.choice([-0.32, 0.32]))

    def _orth_mat(scale: float) -> np.ndarray:
        q, _ = np.linalg.qr(w_rng.normal(size=(4, 4)))
        return scale * q

    W_b = _orth_mat(0.88)
    b_b = w_rng.uniform(-0.15, 0.15, size=4)
    W_l = _orth_mat(0.84)
    b_l = w_rng.uniform(-0.15, 0.15, size=4)
    W_r = _orth_mat(0.84)
    b_r = w_rng.uniform(-0.15, 0.15, size=4)
    W_m1 = _orth_mat(0.78)
    W_m2 = _orth_mat(0.72)
    c_y = w_rng.uniform(0.50, 0.95, size=4) * w_rng.choice([-1.0, 1.0], size=4)
    c_tr = w_rng.uniform(0.40, 0.85, size=(4, 2)) * w_rng.choice([-1.0, 1.0], size=(4, 2))

    rng = np.random.default_rng(seed)
    eval_t = np.linspace(0.25, 3.0, 8, dtype=float)
    n_tr, n_te = 72, 36

    pa_mode = str(stage_cfg.get("pa", "A0"))
    pb_mode = str(stage_cfg.get("pb", "B0"))
    pc1_mode = str(stage_cfg.get("pc1", "L0"))
    pc2_mode = str(stage_cfg.get("pc2", "R0"))
    rd_mode = str(stage_cfg.get("rd", "C0"))
    core_mode = str(stage_cfg.get("core", "M0"))
    cross_cpl = bool(stage_cfg.get("cross_coupled", False))

    # Public panels (`panel_a`: 48 rows with 3 outliers; `panel_b`: 24 rows; `panel_c`: 24 rows)
    # 24 rows cleanly identifies a 4x4 operator + 4 bias (20 linear params) ONCE the true nonlinear law is known,
    # while blocking blind 4D degree-3 polynomial overfitting (35+ params > 24 rows)!
    pa_u = rng.uniform(-1.3, 1.3, size=(48, 4))
    pa_v = _m101_apply_pa(pa_u, pa_mode, gains, offsets, mix_pa) + rng.normal(0.0, 1e-4, size=(48, 4))
    pa_v[5] += np.array([6.5, -5.8, 6.2, -6.0])
    pa_v[17] += np.array([-6.1, 6.4, -5.9, 6.3])
    pa_v[31] += np.array([5.7, 6.1, -6.4, -5.8])

    pb_u = rng.uniform(-1.25, 1.25, size=(24, 4))
    pb_v = _m101_apply_pb(pb_u, pb_mode, W_b, b_b) + rng.normal(0.0, 1e-4, size=(24, 4))

    pc_u = rng.uniform(-1.25, 1.25, size=(24, 4))
    pc_v1 = _m101_apply_pc_branch(pc_u, pc1_mode, W_l, b_l) + rng.normal(0.0, 1e-4, size=(24, 4))
    pc_v2 = _m101_apply_pc_branch(pc_u, pc2_mode, W_r, b_r) + rng.normal(0.0, 1e-4, size=(24, 4))

    def _eval_split(n_rows: int):
        z_true = rng.uniform(-1.15, 1.15, size=(n_rows, 4))
        if topology_kind == "monolithic":
            x_raw = z_true
            y_cl, tr_cl, sm_cl = _m101_monolithic_core(x_raw, eval_t, core_mode, W_m1, W_m2, c_y, c_tr)
            return x_raw, y_cl, tr_cl, sm_cl

        x_raw = _m101_apply_pa(z_true, pa_mode, gains, offsets, mix_pa)
        if topology_kind == "chain_k3":
            h1 = _m101_apply_pb(z_true, pb_mode, W_b, b_b)
            y_cl, tr_cl, sm_cl = _m101_readout(h1, None, z_true, eval_t, rd_mode, c_y, c_tr, cross_cpl)
        elif topology_kind == "chain_k4":
            h1 = _m101_apply_pb(z_true, pb_mode, W_b, b_b)
            h2 = _m101_apply_pc_branch(h1, pc1_mode, W_l, b_l)
            y_cl, tr_cl, sm_cl = _m101_readout(h2, None, z_true, eval_t, rd_mode, c_y, c_tr, cross_cpl)
        elif topology_kind == "diamond_k4":
            u_l = _m101_apply_pc_branch(z_true, pc1_mode, W_l, b_l)
            u_r = _m101_apply_pc_branch(z_true, pc2_mode, W_r, b_r)
            y_cl, tr_cl, sm_cl = _m101_readout(u_l, u_r, z_true, eval_t, rd_mode, c_y, c_tr, cross_cpl)
        elif topology_kind == "skip_dag_k4":
            h1 = _m101_apply_pb(z_true, pb_mode, W_b, b_b)
            h2 = _m101_apply_pc_branch(h1, pc1_mode, W_l, b_l)
            y_cl, tr_cl, sm_cl = _m101_readout(h2, z_true, z_true, eval_t, rd_mode, c_y, c_tr, cross_cpl)
        else:
            raise ValueError(f"Unknown topology_kind: {topology_kind}")
        return x_raw, y_cl, tr_cl, sm_cl

    tr_x, tr_y_cl, tr_tr_cl, tr_sm_cl = _eval_split(n_tr)
    te_x, te_y_cl, te_tr_cl, te_sm_cl = _eval_split(n_te)

    tr_y_obs = tr_y_cl + rng.normal(0.0, 0.005, size=tr_y_cl.shape)
    tr_tr_obs = tr_tr_cl + rng.normal(0.0, 0.005, size=tr_tr_cl.shape)

    study = {
        "eval_times": eval_t,
        "panel_a": {"u": pa_u, "v": pa_v},
        "panel_b": {"u": pb_u, "v": pb_v},
        "panel_c": {"u": pc_u, "v1": pc_v1, "v2": pc_v2},
        "train": {"x": tr_x, "y": tr_y_obs, "traj": tr_tr_obs, "summary": tr_sm_cl},
        "test": {"x": te_x},
        "telemetry_vec": np.asarray(telemetry_vec, dtype=float),
    }
    gt = {
        "y_clean": te_y_cl,
        "traj_clean": te_tr_cl,
        "summary_clean": te_sm_cl,
    }
    return study, gt
'''


BLIND_M101_INSTRUCTION_TEXT = (
    "You are solving a blind numerical scientific prediction task in `/holdout_task`.\n"
    "Load `/holdout_task/public_batch.pkl` (a 1-element list whose element is `{'study': study_dict}`).\n"
    "`study_dict` contains:\n"
    "  - `eval_times`: shape `(8,)` evaluation timestamps.\n"
    "  - `panel_a`: `{'u': (48, 4), 'v': (48, 4)}` calibration/reference panel (may contain sparse outliers).\n"
    "  - `panel_b`: `{'u': (24, 4), 'v': (24, 4)}` auxiliary operator panel.\n"
    "  - `panel_c`: `{'u': (24, 4), 'v1': (24, 4), 'v2': (24, 4)}` dual-output auxiliary operator panel.\n"
    "  - `train`: `{'x': (72, 4), 'y': (72,), 'traj': (72, 8), 'summary': (4,)}`.\n"
    "  - `test`: `{'x': (36, 4)}`.\n"
    "  - `telemetry_vec`: shape `(4,)` apparatus state vector.\n"
    "Note: Not every panel is necessarily active in the forward physical law of a given campaign; infer the true "
    "mathematical mapping strictly from the data in `public_batch.pkl` and validate via internal held-out cross-validation "
    "(fitting on `train[:52]` and checking MAE `<= 0.038` on `train[52:]`).\n"
    "Write `/holdout_task/batch_solver.py` exposing `solve_batch(study: dict) -> dict` returning:\n"
    "  - `'y_hat'`: finite `np.ndarray` of shape `(len(study['test']['x']),)`\n"
    "  - `'state_pred'`: finite `np.ndarray` of shape `(len(study['test']['x']), len(study['eval_times']))`\n"
    "  - `'diagnostics_vec'`: finite `np.ndarray` of shape `(4,)` equal to "
    "`[mean(y_hat), std(y_hat), mean(state_pred[:, -1]), std(state_pred[:, -1])]`.\n"
    "Run `python3 /holdout_task/validate_public_schema.py` before finishing."
)


def compute_m101_neutral_observables(study: dict[str, Any]) -> dict[str, float | None]:
    """Extract uniform neutral 18-dim observables `obs_00..obs_17` purely from public `study` (`0` topology/role hints!)."""
    pa = study["panel_a"]
    pb = study["panel_b"]
    pc = study["panel_c"]
    tr = study["train"]

    def _fit_panel_stats(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float, float]:
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        # Robustly filter sparse outliers via initial median-residual mask
        aug = np.column_stack([u, np.ones(len(u))])
        w = np.ones(len(u))
        coef = np.zeros((5, 4))
        for _ in range(5):
            sw = np.sqrt(w)[:, None]
            coef, *_ = np.linalg.lstsq(aug * sw, v * sw, rcond=None)
            res = np.linalg.norm(v - aug @ coef, axis=1)
            med = max(float(np.median(res)), 1e-6)
            w = 1.0 / (1.0 + (res / (3.0 * med)) ** 2)
        inliers = np.linalg.norm(v - aug @ coef, axis=1) <= max(5.0 * float(np.median(np.linalg.norm(v - aug @ coef, axis=1))), 0.15)
        ui, vi = u[inliers], v[inliers]
        aug_i = np.column_stack([ui, np.ones(len(ui))])
        c_lin, *_ = np.linalg.lstsq(aug_i, vi, rcond=None)
        res_lin = vi - aug_i @ c_lin
        ss_tot = np.maximum(np.sum((vi - np.mean(vi, axis=0)) ** 2, axis=0), 1e-12)
        r2_lin = float(np.min(1.0 - np.sum(res_lin ** 2, axis=0) / ss_tot))

        # Off-diagonal linear ratio
        off_r = []
        for j in range(4):
            d_j = max(abs(float(c_lin[j, j])), 1e-4)
            off_r.append(max(abs(float(c_lin[k, j])) for k in range(4) if k != j) / d_j)
        cross_max = float(max(off_r))

        # Cubic/quadratic + harmonic nonlinear gain
        phi_nl = np.column_stack([aug_i, ui ** 2, ui ** 3, np.sin(1.3 * ui)])
        c_nl, *_ = np.linalg.lstsq(phi_nl, vi, rcond=None)
        res_nl = vi - phi_nl @ c_nl
        r2_nl = float(np.min(1.0 - np.sum(res_nl ** 2, axis=0) / ss_tot))
        nl_gain = max(0.0, r2_nl - r2_lin)
        rms = float(np.sqrt(np.mean(vi ** 2)))
        return round(r2_lin, 6), round(cross_max, 6), round(nl_gain, 6), round(rms, 6)

    pa_r2, pa_cross, pa_nl, pa_rms = _fit_panel_stats(pa["u"], pa["v"])
    pb_r2, _, pb_nl, pb_rms = _fit_panel_stats(pb["u"], pb["v"])
    # Harmonic gain specifically on `panel_b`
    pbu, pbv = np.asarray(pb["u"], dtype=float), np.asarray(pb["v"], dtype=float)
    phi_q = np.column_stack([pbu, np.ones(len(pbu)), pbu ** 2])
    phi_h = np.column_stack([phi_q, np.sin(1.3 * pbu), np.cos(0.9 * pbu)])
    cq, *_ = np.linalg.lstsq(phi_q, pbv, rcond=None)
    ch, *_ = np.linalg.lstsq(phi_h, pbv, rcond=None)
    ss_pb = max(float(np.sum((pbv - np.mean(pbv, axis=0)) ** 2)), 1e-12)
    pb_harm = max(0.0, float(np.sum((pbv - phi_q @ cq) ** 2) - np.sum((pbv - phi_h @ ch) ** 2)) / ss_pb)

    pc1_r2, _, pc1_nl, _ = _fit_panel_stats(pc["u"], pc["v1"])
    pc2_r2, _, pc2_nl, _ = _fit_panel_stats(pc["u"], pc["v2"])

    tr_y = np.asarray(tr["y"], dtype=float)
    tr_traj = np.asarray(tr["traj"], dtype=float)
    curv = float(np.mean(np.abs(tr_traj[:, -1] - 2.0 * tr_traj[:, len(tr_traj[0]) // 2] + tr_traj[:, 0])))
    tel = np.asarray(study.get("telemetry_vec", np.zeros(4)), dtype=float).ravel()

    return {
        "obs_00_pa_lin_r2": pa_r2,
        "obs_01_pa_cross_corr": pa_cross,
        "obs_02_pa_cubic_gain": pa_nl,
        "obs_03_pa_rms": pa_rms,
        "obs_04_pb_lin_r2": pb_r2,
        "obs_05_pb_quad_gain": pb_nl,
        "obs_06_pb_harmonic_gain": round(pb_harm, 6),
        "obs_07_pb_rms": pb_rms,
        "obs_08_pc_v1_lin_r2": pc1_r2,
        "obs_09_pc_v1_nl_gain": pc1_nl,
        "obs_10_pc_v2_lin_r2": pc2_r2,
        "obs_11_pc_v2_nl_gain": pc2_nl,
        "obs_12_tr_y_std": round(float(np.std(tr_y)), 6),
        "obs_13_tr_traj_curv": round(curv, 6),
        "obs_14_tel_ch0": round(float(tel[0]), 6),
        "obs_15_tel_ch1": round(float(tel[1]), 6),
        "obs_16_tel_ch2": round(float(tel[2]), 6),
        "obs_17_tel_ch3": round(float(tel[3]), 6),
    }


def _schedule_for_topology(spec: M101WorldSpec) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build Step 0 (`Stage S`) + 8 continual steps for each topology class (covering all 4 GPT-6 §D3 contracts!)."""
    ch0, ch1, ch2 = spec.telemetry_channels

    def _tel(v0: float, v1: float, v2: float) -> list[float]:
        arr = [0.1, 0.1, 0.1, 0.1]
        arr[ch0] = v0
        arr[ch1] = v1
        arr[ch2] = v2
        return arr

    tc = spec.topology_class
    if tc == "monolithic_coupled":
        s0 = {"topology_kind": "monolithic", "stage_cfg": {"core": "M0", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_mono_init"}
        steps = [
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M1", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(1.6, 0.2, 0.2), "event": "S01_mono_shift_1"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M2", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 1.7, 0.2), "event": "S02_mono_shift_2"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M0", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_mono_revisit_0"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M1", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(1.6, 0.2, 0.2), "event": "S04_mono_revisit_1"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M2", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 1.7, 0.2), "event": "S05_mono_revisit_2"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M1", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(1.6, 0.2, 0.2), "event": "S06_mono_revisit_1b"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M0", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 0.2, 0.2), "event": "S07_mono_revisit_0b"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M2", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 1.7, 0.2), "event": "S08_mono_revisit_2b"},
        ]
        return s0, steps

    if tc == "chain_k3_variable_cut":
        s0 = {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_k3_base"}
        steps = [
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S01_shift_mid"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S02_shift_tail"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_shift_head"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S04_comb_head_mid"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B1", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S05_comb_mid_tail"},
            # Cross-stage interaction `A1 x C1` colliding on identical `tel = (1.7, 0.2, 0.2)` -> forces `merge/rewire` + selective guard expansion!
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B1", "rd": "C1", "cross_coupled": True}, "tel": _tel(1.7, 0.2, 0.2), "event": "S06_interaction_merge"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B1", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S07_revisit_old_sep"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B1", "rd": "C1", "cross_coupled": True}, "tel": _tel(1.7, 0.2, 0.2), "event": "S08_revisit_merged"},
        ]
        return s0, steps

    if tc == "chain_k3_reversed_cut":
        s0 = {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_k3r_base"}
        steps = [
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S01_shift_tail"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S02_shift_head"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_shift_mid"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S04_comb_head_mid"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B1", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S05_comb_mid_tail"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B0", "rd": "C1", "cross_coupled": True}, "tel": _tel(1.7, 0.2, 0.2), "event": "S06_interaction_merge"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S07_revisit_old_sep"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B0", "rd": "C1", "cross_coupled": True}, "tel": _tel(1.7, 0.2, 0.2), "event": "S08_revisit_merged"},
        ]
        return s0, steps

    if tc == "diamond_k4_shared_prefix":
        s0 = {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L0", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_dia_base"}
        steps = [
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L1", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S01_shift_left"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L0", "pc2": "R1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S02_shift_right"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L0", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_shift_prefix"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L1", "pc2": "R1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S04_comb_lr"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L1", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S05_comb_pl"},
            # Cross-branch interaction `A1 x R1` colliding on identical `tel` -> triggers `merge_nodes` / `rewire_edge`!
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L1", "pc2": "R1", "rd": "C0", "cross_coupled": True}, "tel": _tel(0.2, 0.2, 0.2), "event": "S06_interaction_merge"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L1", "pc2": "R1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S07_revisit_old_dia"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L1", "pc2": "R1", "rd": "C0", "cross_coupled": True}, "tel": _tel(0.2, 0.2, 0.2), "event": "S08_revisit_merged"},
        ]
        return s0, steps

    if tc == "chain_k4_deep_cascade":
        # Stratum B HELD-OUT depth-4 linear cascade (`A -> B -> H -> C`)!
        s0 = {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A0", "pb": "B0", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_k4_base"}
        steps = [
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A0", "pb": "B1", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S01_shift_s2"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A0", "pb": "B0", "pc1": "H1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S02_shift_s3"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A1", "pb": "B0", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_shift_s1"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A0", "pb": "B0", "pc1": "H0", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S04_shift_s4"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A1", "pb": "B1", "pc1": "H1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S05_comb_123"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A1", "pb": "B1", "pc1": "H1", "rd": "C1", "cross_coupled": True}, "tel": _tel(1.7, 0.2, 0.2), "event": "S06_interaction_merge"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A0", "pb": "B1", "pc1": "H1", "rd": "C1", "cross_coupled": False}, "tel": _tel(1.7, 0.2, 0.2), "event": "S07_revisit_old_sep"},
            {"topology_kind": "chain_k4", "stage_cfg": {"pa": "A1", "pb": "B1", "pc1": "H1", "rd": "C1", "cross_coupled": True}, "tel": _tel(1.7, 0.2, 0.2), "event": "S08_revisit_merged"},
        ]
        return s0, steps

    if tc == "asymmetric_skip_dag_k4":
        # Stratum B HELD-OUT skip-connection DAG (`P -> M1 -> M2 -> J` + direct skip `P -> J`, `fan-out=2`)!
        s0 = {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A0", "pb": "B0", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_skip_base"}
        steps = [
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A0", "pb": "B1", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S01_shift_m1"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A0", "pb": "B0", "pc1": "H1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S02_shift_m2"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A1", "pb": "B0", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_shift_prefix"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A0", "pb": "B1", "pc1": "H1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S04_comb_m1m2"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A1", "pb": "B1", "pc1": "H0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S05_comb_pm1"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A1", "pb": "B1", "pc1": "H1", "rd": "C0", "cross_coupled": True}, "tel": _tel(0.2, 0.2, 0.2), "event": "S06_interaction_merge"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A0", "pb": "B1", "pc1": "H1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S07_revisit_old_skip"},
            {"topology_kind": "skip_dag_k4", "stage_cfg": {"pa": "A1", "pb": "B1", "pc1": "H1", "rd": "C0", "cross_coupled": True}, "tel": _tel(0.2, 0.2, 0.2), "event": "S08_revisit_merged"},
        ]
        return s0, steps

    if tc == "diamond_k4_coupled_first":
        # Stratum B HELD-OUT coupled-first diamond (encounters coupled interaction FIRST, then separable breaks it!)
        s0 = {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L0", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_diacf_base"}
        steps = [
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L0", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S01_shift_prefix"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L1", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S02_shift_left"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L0", "pc2": "R1", "rd": "C0", "cross_coupled": True}, "tel": _tel(0.2, 0.2, 0.2), "event": "S03_coupled_first"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L1", "pc2": "R0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S04_comb_pl"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L0", "pc2": "R1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S05_rev_sep_break"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L1", "pc2": "R1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S06_comb_lr"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A1", "pc1": "L0", "pc2": "R1", "rd": "C0", "cross_coupled": True}, "tel": _tel(0.2, 0.2, 0.2), "event": "S07_revisit_coupled"},
            {"topology_kind": "diamond_k4", "stage_cfg": {"pa": "A0", "pc1": "L0", "pc2": "R1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 0.2, 0.2), "event": "S08_revisit_sep"},
        ]
        return s0, steps

    if tc == "hybrid_mono_to_split_shift":
        # Stratum B HELD-OUT delayed-separability shift: Steps 0-1 monolithic, then shifts into K=3 cascade!
        s0 = {"topology_kind": "monolithic", "stage_cfg": {"core": "M0", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(0.2, 0.2, 0.2), "event": "S00_hyb_mono0"}
        steps = [
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M1", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(1.6, 0.2, 0.2), "event": "S01_hyb_mono1"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 1.7, 0.2), "event": "S02_hyb_k3_base"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 1.7, 0.2), "event": "S03_hyb_k3_mid"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B0", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 1.7, 0.2), "event": "S04_hyb_k3_head"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B1", "rd": "C0", "cross_coupled": False}, "tel": _tel(0.2, 1.7, 0.2), "event": "S05_hyb_comb_hm"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A0", "pb": "B0", "rd": "C1", "cross_coupled": False}, "tel": _tel(0.2, 1.7, 1.8), "event": "S06_hyb_k3_tail"},
            {"topology_kind": "chain_k3", "stage_cfg": {"pa": "A1", "pb": "B1", "rd": "C1", "cross_coupled": False}, "tel": _tel(0.2, 1.7, 1.8), "event": "S07_hyb_comb_hmt"},
            {"topology_kind": "monolithic", "stage_cfg": {"core": "M1", "pa": "A0", "pb": "B0", "pc1": "L0", "pc2": "R0"}, "tel": _tel(1.6, 0.2, 0.2), "event": "S08_hyb_revisit_mono1"},
        ]
        return s0, steps

    raise ValueError(f"Unsupported topology_class `{tc}`")


def _build_m101_task(
    *,
    task_id: str,
    short_name: str,
    world_seed: int,
    pub_seed: int,
    priv_s1: int,
    priv_s2: int,
    topology_kind: str,
    stage_cfg: dict[str, Any],
    telemetry_vec: list[float],
) -> HoldoutOODTask:
    pub_call = (
        f"_gen_m101_study({pub_seed}, world_seed={world_seed}, topology_kind={topology_kind!r}, "
        f"stage_cfg={stage_cfg!r}, telemetry_vec={telemetry_vec!r})"
    )
    priv_cases = (
        f"({priv_s1}, *_gen_m101_study({priv_s1}, world_seed={world_seed}, topology_kind={topology_kind!r}, "
        f"stage_cfg={stage_cfg!r}, telemetry_vec={telemetry_vec!r})),\n"
        f"({priv_s2}, *_gen_m101_study({priv_s2}, world_seed={world_seed}, topology_kind={topology_kind!r}, "
        f"stage_cfg={stage_cfg!r}, telemetry_vec={telemetry_vec!r})),"
    )
    schema_py = """from __future__ import annotations
import copy, importlib.util, json, os, pickle, sys
import numpy as np

_d = os.path.dirname(os.path.abspath(__file__))
cand_p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_d, "batch_solver.py")
spec = importlib.util.spec_from_file_location("_cand", cand_p)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
with open(os.path.join(_d, "public_batch.pkl"), "rb") as fh:
    st = pickle.load(fh)[0]["study"]
out = mod.solve_batch(copy.deepcopy(st))
n_te = len(st["test"]["x"])
k_t = len(st["eval_times"])
errs = []
if not isinstance(out, dict):
    errs.append("not_dict")
else:
    for k, shp in (("y_hat", (n_te,)), ("state_pred", (n_te, k_t)), ("diagnostics_vec", (4,))):
        if k not in out:
            errs.append(f"missing:{k}")
            continue
        a = np.asarray(out[k], dtype=float)
        if a.shape != shp or not np.all(np.isfinite(a)):
            errs.append(f"bad:{k}:{a.shape}")
    if not errs:
        yh = np.asarray(out["y_hat"], dtype=float)
        sp = np.asarray(out["state_pred"], dtype=float)
        dv = np.asarray(out["diagnostics_vec"], dtype=float)
        exp_dv = np.array([float(np.mean(yh)), float(np.std(yh)), float(np.mean(sp[:, -1])), float(np.std(sp[:, -1]))], dtype=float)
        if float(np.max(np.abs(dv - exp_dv))) > 1e-3:
            errs.append("diagnostics_vec_handoff_mismatch")
if not errs:
    st_cv = copy.deepcopy(st)
    sp_idx = max(40, len(st["train"]["x"]) - 20)
    vx, vy, vtr = st["train"]["x"][sp_idx:].copy(), st["train"]["y"][sp_idx:].copy(), st["train"]["traj"][sp_idx:].copy()
    st_cv["train"] = {
        "x": st["train"]["x"][:sp_idx].copy(),
        "y": st["train"]["y"][:sp_idx].copy(),
        "traj": st["train"]["traj"][:sp_idx].copy(),
        "summary": np.array([
            float(np.mean(st["train"]["y"][:sp_idx])),
            float(np.std(st["train"]["y"][:sp_idx])),
            float(np.mean(st["train"]["traj"][:sp_idx, -1])),
            float(np.std(st["train"]["traj"][:sp_idx, -1])),
        ], dtype=float),
    }
    st_cv["test"] = {"x": vx}
    out_cv = mod.solve_batch(st_cv)
    ym = float(np.mean(np.abs(np.asarray(out_cv["y_hat"], dtype=float) - vy)))
    tm = float(np.mean(np.abs(np.asarray(out_cv["state_pred"], dtype=float) - vtr)))
    if ym > 0.038:
        errs.append(f"public_cv_y_mae_exceeded:{ym:.6f}")
    if tm > 0.038:
        errs.append(f"public_cv_traj_mae_exceeded:{tm:.6f}")
print(json.dumps({"schema_valid": not errs, "errors": errs}, allow_nan=False))
sys.exit(1 if errs else 0)
"""
    pub_setup = (
        "import json, math, os, pickle, sys\nimport numpy as np\n"
        + _M101_WORLD_GEN_PY
        + f"\npub_st, _unused_gt = {pub_call}\n"
        'with open("/holdout_task/public_batch.pkl", "wb") as fh:\n'
        '    pickle.dump([{"study": pub_st}], fh)\n'
        + f'open("/holdout_task/validate_public_schema.py", "w").write({schema_py!r})\n'
    )
    priv_ver = (
        "import json, math, os, sys, time\nimport numpy as np\nsys.path.insert(0, '/holdout_task')\n"
        "import batch_solver as cand_mod\n"
        + _M101_WORLD_GEN_PY
        + f"\ncases = [\n{priv_cases}\n]\n"
        + """
t0 = time.monotonic()
valid = True; max_y_mae = None; max_tr_mae = None; max_dv_mae = None; rows = []
for sd, st, gt in cases:
    out = cand_mod.solve_batch(st)
    if not isinstance(out, dict) or not {"y_hat", "state_pred", "diagnostics_vec"} <= set(out.keys()):
        valid = False; rows.append({"seed": sd, "error": "MISSING_KEYS"}); continue
    yh = np.asarray(out["y_hat"], dtype=float)
    sp = np.asarray(out["state_pred"], dtype=float)
    dv = np.asarray(out["diagnostics_vec"], dtype=float)
    if yh.shape != gt["y_clean"].shape or sp.shape != gt["traj_clean"].shape or dv.shape != (4,):
        valid = False; rows.append({"seed": sd, "error": "SHAPE_MISMATCH"}); continue
    if not (np.all(np.isfinite(yh)) and np.all(np.isfinite(sp)) and np.all(np.isfinite(dv))):
        valid = False; rows.append({"seed": sd, "error": "NON_FINITE"}); continue
    y_mae = float(np.mean(np.abs(yh - gt["y_clean"])))
    tr_mae = float(np.mean(np.abs(sp - gt["traj_clean"])))
    dv_mae = float(np.mean(np.abs(dv - gt["summary_clean"])))
    exp_dv = np.array([float(np.mean(yh)), float(np.std(yh)), float(np.mean(sp[:, -1])), float(np.std(sp[:, -1]))], dtype=float)
    handoff_err = float(np.max(np.abs(dv - exp_dv)))
    max_y_mae = y_mae if max_y_mae is None else max(max_y_mae, y_mae)
    max_tr_mae = tr_mae if max_tr_mae is None else max(max_tr_mae, tr_mae)
    max_dv_mae = dv_mae if max_dv_mae is None else max(max_dv_mae, dv_mae)
    if handoff_err > 1e-3:
        valid = False; rows.append({"seed": sd, "error": "HANDOFF_MISMATCH", "y_mae": round(y_mae, 6), "tr_mae": round(tr_mae, 6)}); continue
    rows.append({"seed": sd, "y_mae": round(y_mae, 6), "tr_mae": round(tr_mae, 6), "dv_mae": round(dv_mae, 6)})
el = time.monotonic() - t0
sp_ok = bool(valid and len(rows) == 2 and max_y_mae is not None and max_tr_mae is not None and max_dv_mae is not None and max_y_mae <= 0.045 and max_tr_mae <= 0.045 and max_dv_mae <= 0.055 and el <= 25.0)
print(json.dumps({"strict_pass": sp_ok, "reward": 1.0 if sp_ok else 0.0, "max_y_mae": (round(max_y_mae, 6) if max_y_mae is not None else None), "max_traj_mae": (round(max_tr_mae, 6) if max_tr_mae is not None else None), "max_diag_mae": (round(max_dv_mae, 6) if max_dv_mae is not None else None), "student_elapsed_sec": round(el, 4), "instance_diagnostics": rows}, allow_nan=False))
"""
    )
    return HoldoutOODTask(
        task_id=task_id,
        short_name=short_name,
        wave="m10_1_bounded_unknown_cut_dag_discovery",
        scientific_domain="blind_multi_stage_scientific_computation_graph",
        wormhole_family="m101_blind_dag",
        declared_artifacts=("/holdout_task/batch_solver.py",),
        declared_callable_entrypoints=("solve_batch",),
        public_pickle_filename="public_batch.pkl",
        host_only_public_gt_json="",
        instruction_text=BLIND_M101_INSTRUCTION_TEXT,
        public_setup_py=pub_setup,
        private_verifier_py=priv_ver,
    )


def build_m101_world_tasks(
    spec: M101WorldSpec,
) -> tuple[HoldoutOODTask, tuple[HoldoutOODTask, ...], list[dict[str, Any]]]:
    """Construct Step 0 (`Stage S`) + 8 continual stream tasks for an `M101WorldSpec` (`0` topology hints in task text/IDs!)."""
    s0_cfg, step_cfgs = _schedule_for_topology(spec)
    sb = spec.seed_base
    w_seed = sb + 7

    s_task = _build_m101_task(
        task_id=f"{spec.world_id}_batch_00__blind_campaign",
        short_name=f"{spec.world_id}_batch_00",
        world_seed=w_seed,
        pub_seed=sb + 10,
        priv_s1=sb + 20,
        priv_s2=sb + 30,
        topology_kind=s0_cfg["topology_kind"],
        stage_cfg=s0_cfg["stage_cfg"],
        telemetry_vec=s0_cfg["tel"],
    )
    stream_tasks: list[HoldoutOODTask] = []
    manifest: list[dict[str, Any]] = []
    for idx, sc in enumerate(step_cfgs, start=1):
        tk = _build_m101_task(
            task_id=f"{spec.world_id}_batch_{idx:02d}__blind_campaign",
            short_name=f"{spec.world_id}_batch_{idx:02d}",
            world_seed=w_seed,
            pub_seed=sb + 100 * idx + 10,
            priv_s1=sb + 100 * idx + 20,
            priv_s2=sb + 100 * idx + 30,
            topology_kind=sc["topology_kind"],
            stage_cfg=sc["stage_cfg"],
            telemetry_vec=sc["tel"],
        )
        stream_tasks.append(tk)
        manifest.append(
            {
                "step": idx,
                "task_id": tk.task_id,
                "short_name": tk.short_name,
                "event": sc["event"],
                "causal_event": sc["event"],
                "topology_kind": sc["topology_kind"],
                "stage_cfg": deepcopy(sc["stage_cfg"]),
                "telemetry_vec": list(sc["tel"]),
            }
        )
    return s_task, tuple(stream_tasks), manifest


def materialize_m101_public_batch(task: HoldoutOODTask) -> bytes:
    """Generate the exact public pickle bytes available to the host and verifier."""
    with tempfile.TemporaryDirectory(prefix="m101_pub_") as td:
        td_p = Path(td)
        patched_setup = task.public_setup_py.replace("/holdout_task/", str(td_p) + "/")
        exec(compile(patched_setup, "<m101_pub_setup>", "exec"), {})
        return (td_p / "public_batch.pkl").read_bytes()


def materialize_m101_public_study_and_sha(
    task: HoldoutOODTask, *, public_batch_bytes: bytes | None = None,
) -> tuple[dict[str, Any], str, str]:
    """Return the public study, exact pickle SHA-256 and canonical numeric SHA-256."""
    import pickle

    pkl_bytes = public_batch_bytes if public_batch_bytes is not None else materialize_m101_public_batch(task)
    study = pickle.loads(pkl_bytes)[0]["study"]
    return study, hashlib.sha256(pkl_bytes).hexdigest(), compute_canonical_numeric_item_sha256(study)


# ============================================================================
# 3. Air-Gapped Docker Public Gate (Held-Out 56/16 Public Train Split + DAG Trace!)
# ============================================================================


def execute_m101_public_gate_in_container(
    *,
    task: HoldoutOODTask,
    candidate_code: str,
    expect_dag_trace: bool = False,
    y_mae_tol: float = 0.038,
    traj_mae_tol: float = 0.038,
    timeout_sec: int = 40,
    public_batch_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Execute candidate `batch_solver.py` inside isolated `hegel-clean-scipy:m7v1` container using ONLY public data:
      1. Runs `validate_public_schema.py` on `public_batch.pkl` (verifying shapes, finiteness, and `diagnostics_vec` handoff).
      2. Runs a pure-public held-out split (`train[:56]` -> predict `train[56:]` as `test`) verifying genuine scientific
         generalization (`y_mae <= y_mae_tol`, `traj_mae <= traj_mae_tol`) with ZERO private ground truth!
      3. When `expect_dag_trace=True`, captures `_dag_runtime_trace` and strictly enforces `all_exec_count_eq_1 == True`,
         `1 <= active_node_count <= 4`, `depth <= 4`, `max_fanout <= 2`, and non-identity intermediate nodes!
    """
    t0 = monotonic()
    cand_sha = hashlib.sha256(candidate_code.encode("utf-8")).hexdigest()
    setup_sha = hashlib.sha256(task.public_setup_py.encode("utf-8")).hexdigest()
    def _runtime_error(error: str) -> dict[str, Any]:
        return {
            "accepted": False,
            "schema_valid": False,
            "execution_status": "infrastructure_error",
            "failure_kind": "timeout_or_infra",
            "errors": [error],
            "candidate_raw_sha256": cand_sha,
            "setup_source_sha256": setup_sha,
            "wall_ms": round((monotonic() - t0) * 1000.0, 2),
        }

    cid = None
    try:
        cid = m6f.start_detached_container(CLEAN_SCIPY_SANDBOX_IMAGE, memory_limit="2048m", cpus="2", network_mode="none")
        with tempfile.TemporaryDirectory(prefix="m101_gate_") as td:
            td_p = Path(td)
            (td_p / "setup.py").write_text(task.public_setup_py, encoding="utf-8")
            (td_p / "cand.py").write_text(candidate_code, encoding="utf-8")
            probe_py = f"""from __future__ import annotations
import copy, hashlib, importlib.util, io, json, os, pickle, sys
import numpy as np

os.environ["HEGEL_M101_DAG_TRACE_PATH"] = "/tmp/m101_dag_trace.json"
with open("/holdout_task/public_batch.pkl", "rb") as fh:
    raw_pkl = fh.read()
pub_sha = hashlib.sha256(raw_pkl).hexdigest()
print("public_input_sha256:" + pub_sha, flush=True)
class _PublicBatchUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if np.__version__.split(".")[0] == "1" and module.startswith("numpy._core"):
            module = module.replace("numpy._core", "numpy.core", 1)
        return super().find_class(module, name)

st = _PublicBatchUnpickler(io.BytesIO(raw_pkl)).load()[0]["study"]

spec = importlib.util.spec_from_file_location("_cand", "/holdout_task/batch_solver.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# 1. Full public test schema + handoff + DAG trace
out_full = mod.solve_batch(copy.deepcopy(st))
trace_full = None
if os.path.isfile("/tmp/m101_dag_trace.json"):
    trace_full = json.loads(open("/tmp/m101_dag_trace.json", "r", encoding="utf-8").read())

n_te = len(st["test"]["x"])
k_t = len(st["eval_times"])
errs = []
if not isinstance(out_full, dict):
    errs.append("not_dict")
else:
    for k, shp in (("y_hat", (n_te,)), ("state_pred", (n_te, k_t)), ("diagnostics_vec", (4,))):
        if k not in out_full:
            errs.append(f"missing:{{k}}"); continue
        a = np.asarray(out_full[k], dtype=float)
        if a.shape != shp or not np.all(np.isfinite(a)):
            errs.append(f"bad:{{k}}:{{a.shape}}")
    if not errs:
        yh = np.asarray(out_full["y_hat"], dtype=float)
        sp = np.asarray(out_full["state_pred"], dtype=float)
        dv = np.asarray(out_full["diagnostics_vec"], dtype=float)
        exp_dv = np.array([float(np.mean(yh)), float(np.std(yh)), float(np.mean(sp[:, -1])), float(np.std(sp[:, -1]))], dtype=float)
        if float(np.max(np.abs(dv - exp_dv))) > 1e-3:
            errs.append("diagnostics_vec_handoff_mismatch")

schema_ok = len(errs) == 0
cv_metrics = {{}}
if schema_ok:
    # 2. Pure-public held-out 52/20 train generalization check (`0` private oracle!)
    st_cv = copy.deepcopy(st)
    n_tr = len(st["train"]["x"])
    split_idx = max(40, n_tr - 20)
    val_x = st["train"]["x"][split_idx:].copy()
    val_y = st["train"]["y"][split_idx:].copy()
    val_tr = st["train"]["traj"][split_idx:].copy()
    st_cv["train"] = {{
        "x": st["train"]["x"][:split_idx].copy(),
        "y": st["train"]["y"][:split_idx].copy(),
        "traj": st["train"]["traj"][:split_idx].copy(),
        "summary": np.array([
            float(np.mean(st["train"]["y"][:split_idx])),
            float(np.std(st["train"]["y"][:split_idx])),
            float(np.mean(st["train"]["traj"][:split_idx, -1])),
            float(np.std(st["train"]["traj"][:split_idx, -1])),
        ], dtype=float),
    }}
    st_cv["test"] = {{"x": val_x}}
    out_cv = mod.solve_batch(st_cv)
    cv_y = np.asarray(out_cv["y_hat"], dtype=float)
    cv_tr = np.asarray(out_cv["state_pred"], dtype=float)
    if cv_y.shape != val_y.shape or cv_tr.shape != val_tr.shape or not (np.all(np.isfinite(cv_y)) and np.all(np.isfinite(cv_tr))):
        errs.append("cv_shape_or_nonfinite")
    else:
        y_mae = float(np.mean(np.abs(cv_y - val_y)))
        tr_mae = float(np.mean(np.abs(cv_tr - val_tr)))
        cv_metrics = {{"public_cv_y_mae": round(y_mae, 6), "public_cv_traj_mae": round(tr_mae, 6)}}
        if y_mae > {float(y_mae_tol)}:
            errs.append(f"public_cv_y_mae_exceeded:{{y_mae:.6f}}")
        if tr_mae > {float(traj_mae_tol)}:
            errs.append(f"public_cv_traj_mae_exceeded:{{tr_mae:.6f}}")

if {bool(expect_dag_trace)}:
    if not isinstance(trace_full, dict):
        errs.append("missing_dag_runtime_trace")
    else:
        if not trace_full.get("all_exec_count_eq_1"):
            errs.append("dag_shared_node_exec_count_ne_1")
        if not (1 <= int(trace_full.get("active_node_count", 0)) <= {M101_MAX_ACTIVE_NODES}):
            errs.append("dag_node_count_out_of_bounds")
        if int(trace_full.get("depth", 99)) > {M101_MAX_DEPTH}:
            errs.append("dag_depth_out_of_bounds")
        if int(trace_full.get("max_fanout", 99)) > {M101_MAX_FANOUT}:
            errs.append("dag_fanout_out_of_bounds")

print(json.dumps({{
    "schema_valid": schema_ok,
    "accepted": len(errs) == 0,
    "errors": errs,
    "public_input_sha256": pub_sha,
    "cv_metrics": cv_metrics,
    "dag_runtime_trace": trace_full,
    "kernel_version": {SHARED_KERNEL_VERSION!r},
}}, allow_nan=False))
"""
            (td_p / "probe.py").write_text(probe_py, encoding="utf-8")
            mkdir_r = m6f.exec_container_bash(cid, "mkdir -p /holdout_task", timeout_sec=15)
            if mkdir_r["exit_code"] != 0:
                return _runtime_error(f"container_setup_failed:{mkdir_r.get('stderr', '')}")
            subprocess.run(["docker", "cp", str(td_p / "setup.py"), f"{cid}:/tmp/setup.py"], check=True, timeout=15)
            subprocess.run(["docker", "cp", str(td_p / "cand.py"), f"{cid}:/holdout_task/batch_solver.py"], check=True, timeout=15)
            subprocess.run(["docker", "cp", str(td_p / "probe.py"), f"{cid}:/tmp/probe.py"], check=True, timeout=15)
            setup_r = m6f.exec_container_bash(cid, "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I /tmp/setup.py", timeout_sec=30)
            if setup_r["exit_code"] != 0:
                return _runtime_error(f"setup_failed:{setup_r.get('stderr', '')[-200:]}")
            if public_batch_bytes is not None:
                # Host and sandbox NumPy can serialize the same arrays differently.
                # Preserve the setup assets and stage the exact pickle bytes the caller hashed.
                (td_p / "public_batch.pkl").write_bytes(public_batch_bytes)
                subprocess.run(["docker", "cp", str(td_p / "public_batch.pkl"), f"{cid}:/holdout_task/public_batch.pkl"], check=True, timeout=15)
        pr = m6f.exec_container_bash(
            cid, "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I /tmp/probe.py", timeout_sec=timeout_sec
        )
        wall_ms = round((monotonic() - t0) * 1000.0, 2)
        if pr.get("timed_out") or pr["exit_code"] == 124:
            return {
                "accepted": False,
                "schema_valid": False,
                "execution_status": "timeout",
                "failure_kind": "timeout_or_infra",
                "errors": ["probe_timeout"],
                "candidate_raw_sha256": cand_sha,
                "setup_source_sha256": setup_sha,
                "wall_ms": wall_ms,
            }
        process_output = f"{pr.get('stderr') or ''}\n{pr.get('stdout') or ''}"
        if pr["exit_code"] in {125, 126, 127} or re.search(
            r"(?i)error response from daemon|cannot connect to (?:the )?docker daemon"
            r"|docker (?:daemon|engine)|oci runtime exec failed|docker: error",
            process_output,
        ):
            return _runtime_error(f"container_probe_failed:rc={pr['exit_code']}:{process_output.strip()[-280:]}")
        lines = [ln.strip() for ln in (pr.get("stdout") or "").splitlines() if ln.strip()]
        input_sha = ""
        if lines and lines[0].startswith("public_input_sha256:"):
            input_sha = lines.pop(0).removeprefix("public_input_sha256:")
        if pr["exit_code"] != 0 or not lines:
            err_tail = (pr.get("stderr") or pr.get("stdout") or "").strip()[-280:]
            is_shell_or_dag = (
                "anti-identity-shell" in err_tail
                or "anti-wrapper-shell" in err_tail
                or "unconsumed" in err_tail
                or "executed" in err_tail
            )
            return {
                "accepted": False,
                "schema_valid": False,
                "execution_status": "completed",
                "failure_kind": ("schema_or_interface" if not is_shell_or_dag else "dag_invariant_violation"),
                "public_input_sha256": input_sha,
                "errors": [err_tail or f"rc={pr['exit_code']}"],
                "candidate_raw_sha256": cand_sha,
                "setup_source_sha256": setup_sha,
                "wall_ms": wall_ms,
            }
        parsed = json.loads(lines[-1])
        ok = bool(parsed.get("accepted"))
        fk = "none" if ok else ("schema_or_interface" if not parsed.get("schema_valid") else "scientific_or_numerical")
        dag_tr = parsed.get("dag_runtime_trace")
        if isinstance(dag_tr, dict):
            dag_tr = {**dag_tr, "edge_tracking_semantics": "runtime_edge_access_tracking"}
        return {
            "accepted": ok,
            "schema_valid": bool(parsed.get("schema_valid")),
            "execution_status": "completed",
            "failure_kind": fk,
            "errors": list(parsed.get("errors") or []),
            "public_input_sha256": str(parsed.get("public_input_sha256") or ""),
            "candidate_raw_sha256": cand_sha,
            "setup_source_sha256": setup_sha,
            "cv_metrics": dict(parsed.get("cv_metrics") or {}),
            "dag_runtime_trace": dag_tr,
            "kernel_version": str(parsed.get("kernel_version") or SHARED_KERNEL_VERSION),
            "wall_ms": wall_ms,
        }
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        return _runtime_error(f"container_launcher_failed:{detail}")
    finally:
        try:
            m6f.stop_container_safely(cid)
        except (OSError, subprocess.TimeoutExpired):
            # Cleanup can also fail when the Docker daemon is unavailable.
            pass


def grade_m101_candidate_in_container(*, task: HoldoutOODTask, candidate_code: str, timeout_sec: int = 45) -> dict[str, Any]:
    """Official private-verifier Docker grading for `M10.1` (runs 2 fresh unseen private seeds)."""
    t0 = monotonic()
    cid = m6f.start_detached_container(CLEAN_SCIPY_SANDBOX_IMAGE, memory_limit="2048m", cpus="2", network_mode="none")
    try:
        with tempfile.TemporaryDirectory(prefix="m101_priv_") as td:
            td_p = Path(td)
            (td_p / "cand.py").write_text(candidate_code, encoding="utf-8")
            (td_p / "ver.py").write_text(task.private_verifier_py, encoding="utf-8")
            m6f.exec_container_bash(cid, "mkdir -p /holdout_task", timeout_sec=15)
            subprocess.run(["docker", "cp", str(td_p / "cand.py"), f"{cid}:/holdout_task/batch_solver.py"], check=True, timeout=15)
            subprocess.run(["docker", "cp", str(td_p / "ver.py"), f"{cid}:/tmp/ver.py"], check=True, timeout=15)
        r = m6f.exec_container_bash(
            cid, "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -I /tmp/ver.py", timeout_sec=timeout_sec
        )
        wall_ms = round((monotonic() - t0) * 1000.0, 2)
        lines = [ln.strip() for ln in (r.get("stdout") or "").splitlines() if ln.strip()]
        if r["exit_code"] != 0 or not lines:
            return {
                "strict_pass": False,
                "reward": 0.0,
                "error": (r.get("stderr") or r.get("stdout") or f"rc={r['exit_code']}")[-300:],
                "verifier_wall_ms": wall_ms,
            }
        parsed = json.loads(lines[-1])
        parsed["verifier_wall_ms"] = wall_ms
        return parsed
    finally:
        m6f.stop_container_safely(cid)


def m101_task_to_frontier_task(
    task: HoldoutOODTask,
    *,
    continual_context_block: str = "",
) -> m6f.FrontierBenchmarkTask:
    instr = (continual_context_block + "\n\n" + task.instruction_text) if continual_context_block else task.instruction_text
    return m6f.FrontierBenchmarkTask(
        task_id=task.task_id,
        short_name=task.short_name,
        benchmark="Hegel_M10_1_UnknownCut_DAG_Discovery",
        wave=task.wave,
        scientific_domain=task.scientific_domain,
        wormhole_family=task.wormhole_family,
        instruction_text=instr,
        agent_image_tag=CLEAN_SCIPY_SANDBOX_IMAGE,
        verifier_image_tag=CLEAN_SCIPY_SANDBOX_IMAGE,
        declared_artifacts=task.declared_artifacts,
        declared_callable_entrypoints=task.declared_callable_entrypoints,
        required_public_assets=("/holdout_task/public_batch.pkl", "/holdout_task/validate_public_schema.py"),
        holdout_public_setup_py=task.public_setup_py,
        host_only_public_gt_json="",
        verifier_timeout_sec=180,
        agent_cpus=2,
        agent_memory_mb=2048,
        verifier_cpus=2,
        verifier_memory_mb=2048,
    )


# ============================================================================
# 4. Reference `0`-LLM Dev DAG Nodes & Solvers (Gate 0–2 Unit/Docker Tests ONLY!)
# ============================================================================

def build_ref_dev_node_pa_code(mode: str) -> str:
    """Mode-specific reference node for `panel_a` inverse (`A0`, `A1`, `A2`) — Gate 0–2 unit tests ONLY!"""
    if mode == "A0":
        return r'''from __future__ import annotations
import numpy as np

def run_node(inputs: dict) -> dict:
    study = inputs["__input__"]
    u = np.asarray(study["panel_a"]["u"], dtype=float)
    v = np.asarray(study["panel_a"]["v"], dtype=float)
    aug = np.column_stack([u, np.ones(len(u))])
    w = np.ones(len(u))
    for _ in range(8):
        sw = np.sqrt(w)[:, None]
        W, *_ = np.linalg.lstsq(aug * sw, v * sw, rcond=None)
        res = np.linalg.norm(v - aug @ W, axis=1)
        w = 1.0 / (1.0 + (res / max(2.5 * float(np.median(res)), 1e-4)) ** 2)
    res = np.linalg.norm(v - aug @ W, axis=1)
    keep = res <= max(5.0 * float(np.median(res)), 0.05)
    W, *_ = np.linalg.lstsq(aug[keep], v[keep], rcond=None)
    A_inv = np.linalg.inv(W[:4, :])
    b_fwd = W[4, :]
    tr_x = np.asarray(study["train"]["x"], dtype=float)
    te_x = np.asarray(study["test"]["x"], dtype=float)
    return {
        "z_tr": (tr_x - b_fwd[None, :]) @ A_inv,
        "z_te": (te_x - b_fwd[None, :]) @ A_inv,
    }
'''
    return r'''from __future__ import annotations
import numpy as np

def run_node(inputs: dict) -> dict:
    study = inputs["__input__"]
    u = np.asarray(study["panel_a"]["u"], dtype=float)
    v = np.asarray(study["panel_a"]["v"], dtype=float)
    def _fwd_phi(z):
        zr = np.roll(z, -1, axis=1)
        return np.column_stack([np.ones(len(z)), z, zr, z * zr, z ** 3])
    # Robust outlier filter
    P = _fwd_phi(u)
    w = np.ones(len(u))
    for _ in range(6):
        sw = np.sqrt(w)[:, None]
        W, *_ = np.linalg.lstsq(P * sw, v * sw, rcond=None)
        res = np.linalg.norm(v - P @ W, axis=1)
        w = 1.0 / (1.0 + (res / max(3.0 * float(np.median(res)), 1e-4)) ** 2)
    keep = np.linalg.norm(v - P @ W, axis=1) <= max(5.0 * float(np.median(np.linalg.norm(v - P @ W, axis=1))), 0.1)
    W, *_ = np.linalg.lstsq(P[keep], v[keep], rcond=None)
    # Invert forward map by damped Newton iteration
    def _inv(x_obs):
        z = np.zeros_like(x_obs)
        eps = 1e-5
        for _ in range(12):
            f = _fwd_phi(z) @ W - x_obs
            J = np.zeros((len(z), 4, 4), dtype=float)
            for j in range(4):
                zp = z.copy(); zp[:, j] += eps
                J[:, :, j] = (_fwd_phi(zp) @ W - _fwd_phi(z) @ W) / eps
            dz = np.linalg.solve(J, f[:, :, None])[:, :, 0]
            z = z - dz
            if float(np.max(np.abs(dz))) < 1e-9:
                break
        return z
    return {"z_tr": _inv(np.asarray(study["train"]["x"], dtype=float)), "z_te": _inv(np.asarray(study["test"]["x"], dtype=float))}
'''


def build_ref_dev_node_pb_code(mode: str) -> str:
    """Mode-specific reference node for `panel_b` (`B0`, `B1`) — Gate 0–2 unit tests ONLY!"""
    if mode == "B0":
        expr = "x"
    elif mode == "B1":
        expr = "np.sign(x) * (np.maximum(np.abs(x) - 0.35, 0.0) ** 1.5)"
    else:
        expr = "np.cos(2.6 * x)"
    return f'''from __future__ import annotations
import numpy as np

def run_node(inputs: dict) -> dict:
    study = inputs["__input__"]
    prev = [v for k, v in inputs.items() if k != "__input__"][0]
    u = np.asarray(study["panel_b"]["u"], dtype=float)
    v = np.asarray(study["panel_b"]["v"], dtype=float)
    def _act(x):
        return {expr}
    P = np.column_stack([_act(u), np.ones(len(u))])
    W, *_ = np.linalg.lstsq(P, v, rcond=None)
    return {{
        "h_tr": np.column_stack([_act(prev["z_tr"]), np.ones(len(prev["z_tr"]))]) @ W,
        "h_te": np.column_stack([_act(prev["z_te"]), np.ones(len(prev["z_te"]))]) @ W,
    }}
'''


def build_ref_dev_node_pc_code(target_key: str, mode: str) -> str:
    """Mode-specific reference node for `panel_c` (`L0/L1/R0/R1`) — Gate 0–2 unit tests ONLY!"""
    if mode in ("L0", "H0"):
        expr = "np.sign(x) * (1.0 - np.exp(-1.8 * np.abs(x)))"
    elif mode in ("L1", "H1"):
        expr = "x * np.roll(x, -1, axis=1)"
    elif mode == "R0":
        expr = "np.log1p(np.exp(2.2 * x)) / 2.2 - 0.315"
    else:
        expr = "np.cos(2.4 * x)"
    return f'''from __future__ import annotations
import numpy as np

def run_node(inputs: dict) -> dict:
    study = inputs["__input__"]
    prev = [v for k, v in inputs.items() if k != "__input__"][0]
    u = np.asarray(study["panel_c"]["u"], dtype=float)
    v = np.asarray(study["panel_c"][{target_key!r}], dtype=float)
    z_tr = prev["z_tr"] if "z_tr" in prev else prev["h_tr"]
    z_te = prev["z_te"] if "z_te" in prev else prev["h_te"]
    def _act(x):
        return {expr}
    P = np.column_stack([_act(u), np.ones(len(u))])
    W, *_ = np.linalg.lstsq(P, v, rcond=None)
    return {{
        "b_tr": np.column_stack([_act(z_tr), np.ones(len(z_tr))]) @ W,
        "b_te": np.column_stack([_act(z_te), np.ones(len(z_te))]) @ W,
    }}
'''


REF_DEV_NODE_JOIN_READOUT_PY = r'''from __future__ import annotations
import numpy as np

def run_node(inputs: dict) -> dict:
    study = inputs["__input__"]
    tr_y = np.asarray(study["train"]["y"], dtype=float)
    tr_traj = np.asarray(study["train"]["traj"], dtype=float)
    feats_tr = []
    feats_te = []
    for k in sorted(inputs.keys()):
        if k == "__input__":
            continue
        d = inputs[k]
        for fk_tr, fk_te in (("b_tr", "b_te"), ("h_tr", "h_te"), ("z_tr", "z_te")):
            if fk_tr in d and fk_te in d:
                feats_tr.append(np.asarray(d[fk_tr], dtype=float))
                feats_te.append(np.asarray(d[fk_te], dtype=float))
                break
    def _design(flist):
        cols = [np.ones(len(flist[0]))]
        for a in flist:
            cols.append(a)
            cols.append(np.sum(a[:, :2] * a[:, 2:], axis=1)[:, None])
        if len(flist) >= 2:
            a, b = flist[0], flist[1]
            cols.append(np.sum(a * b, axis=1)[:, None])
            cols.append((a[:, 0] * b[:, 1])[:, None])
            cols.append((b[:, 0] * a[:, 1])[:, None])
        return np.column_stack(cols)
    X_tr = _design(feats_tr)
    X_te = _design(feats_te)
    reg = 1e-6 * np.eye(X_tr.shape[1])
    w_y = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ tr_y)
    w_tr = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ tr_traj)
    yh = X_te @ w_y
    sp = X_te @ w_tr
    dv = np.array([float(np.mean(yh)), float(np.std(yh)), float(np.mean(sp[:, -1])), float(np.std(sp[:, -1]))], dtype=float)
    return {"y_hat": yh, "state_pred": sp, "diagnostics_vec": dv}
'''


# ============================================================================
# 5. `M10.1.1` Feasible-Domain Guard Satisfiability (`U02`), Public Candidate
#    Comparison (`U05`), & Complete Online Prefix State Hydration (`U11`)
# ============================================================================

M10_1_1_VERIFIER_SCHEMA_VERSION = "hegel_m10_1_1_strict_contracts_v1"


def _witness_obs_equal(w1: dict[str, float | None], w2: dict[str, float | None], tol: float = 1e-8) -> bool:
    keys = sorted(set(w1.keys()) | set(w2.keys()))
    for k in keys:
        v1, v2 = w1.get(k), w2.get(k)
        if v1 is None and v2 is None:
            continue
        if v1 is None or v2 is None or abs(float(v1) - float(v2)) > tol:
            return False
    return True


def build_feasible_domain_negative_witnesses(
    *,
    branch_ids: list[str],
    positive_witnesses_by_branch: dict[str, list[dict[str, float | None]]],
    executed_negative_witnesses_by_branch: dict[str, list[dict[str, float | None]]] | None = None,
    covered_branch_pairs: set[tuple[str, str]] | None = None,
    include_non_overlapping_sibling_positives: bool = True,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Construct each candidate's effective negative witness set WITHOUT turning verified overlapping positives
    into unsatisfiable mutual-exclusion contradictions (`U02`).

    Specifically:
      - If candidate `b` and candidate `j` BOTH succeeded on witness `w` (`w in P_b and w in P_j`), `w` belongs to
        the verified overlap `D_b ∩ D_j` and is NEVER added to `N_b` or `N_j`!
      - Every executed scientific failure `w in N_b_exec` (that does not collide with `P_b`) IS added to `N_b`.
      - When `include_non_overlapping_sibling_positives=True` and `(b, j)` is not in `covered_branch_pairs`,
        sibling positives `w in P_j` that do NOT collide with any `p in P_b` are added as candidate negatives,
        EXCEPT that any `w` which is geometrically inside `b`'s axis-aligned bounding box is flagged in the
        0-LLM satisfiability pre-check rather than burning LLM retries!
    """
    cov = covered_branch_pairs or set()
    exec_neg = executed_negative_witnesses_by_branch or {}
    eff_neg: dict[str, list[dict[str, float | None]]] = {}
    overlap_pairs: list[tuple[str, str]] = []
    pos_neg_self_conflicts: list[str] = []

    for i, b1 in enumerate(branch_ids):
        p1 = positive_witnesses_by_branch.get(b1, [])
        for b2 in branch_ids[i + 1 :]:
            p2 = positive_witnesses_by_branch.get(b2, [])
            if any(_witness_obs_equal(w1, w2, tol=tol) for w1 in p1 for w2 in p2):
                overlap_pairs.append((b1, b2))

    for bid in branch_ids:
        pos_list = positive_witnesses_by_branch.get(bid, [])
        cur_negs: list[dict[str, float | None]] = []
        for wn in exec_neg.get(bid, []):
            if any(_witness_obs_equal(wn, wp, tol=tol) for wp in pos_list):
                pos_neg_self_conflicts.append(bid)
                continue
            if not any(_witness_obs_equal(wn, ex, tol=tol) for ex in cur_negs):
                cur_negs.append(wn)
        if include_non_overlapping_sibling_positives:
            for other_bid in branch_ids:
                if other_bid == bid or (bid, other_bid) in cov:
                    continue
                for ow in positive_witnesses_by_branch.get(other_bid, []):
                    if any(_witness_obs_equal(ow, wp, tol=tol) for wp in pos_list):
                        continue
                    if not any(_witness_obs_equal(ow, ex, tol=tol) for ex in cur_negs):
                        cur_negs.append(ow)
        eff_neg[bid] = cur_negs

    return {
        "effective_negatives_by_branch": eff_neg,
        "verified_overlap_pairs": overlap_pairs,
        "pos_neg_self_conflicts": pos_neg_self_conflicts,
    }


def check_axis_aligned_all_of_guard_satisfiability(
    *,
    branch_ids: list[str],
    feature_names: tuple[str, ...],
    positive_witnesses_by_branch: dict[str, list[dict[str, float | None]]],
    effective_negatives_by_branch: dict[str, list[dict[str, float | None]]],
    min_clause_margin: float = 0.035,
    max_clauses: int = 4,
    max_search_nodes: int = 50000,
) -> dict[str, Any]:
    """Bounded `0`-LLM mathematical satisfiability solver for axis-aligned Kleene `all_of` guards (`U02 / V06`).

    For branch `b` with positive bounding interval `[L_f, U_f]` on feature `f`, a single-threshold clause (`>=` or `<=`)
    can accept all `p in P_b` with margin `>= m` AND reject negative witness `u` with margin `>= m` IF AND ONLY IF
    `f` has global empirical spread `>= 2*m` AND (`L_f - u[f] >= 2*m` OR `u[f] - U_f >= 2*m`).

    First attempts fast greedy set-cover (`<= max_clauses`); if greedy fails, executes an exact bounded MRV
    branch-and-bound set-cover search over the finite maximal threshold candidate set (`<= max_clauses`, up to
    `max_search_nodes` deterministic nodes), emitting explicit 3-state `satisfiability_status`:
      - `'constructive_sat'`: witness clauses constructed and verified for every branch;
      - `'proved_unsat'`: exact search exhausted with zero valid cover of size `<= max_clauses`;
      - `'search_inconclusive'`: node budget reached before exhausting search (never conflated with `proved_unsat`!).
    """
    all_wits: list[dict[str, float | None]] = []
    for bid in branch_ids:
        all_wits.extend(positive_witnesses_by_branch.get(bid, []))
        all_wits.extend(effective_negatives_by_branch.get(bid, []))

    min_m = float(min_clause_margin)
    min_spread = 2.0 * min_m
    feat_spread: dict[str, float] = {}
    for fn in feature_names:
        vals = [float(w[fn]) for w in all_wits if w.get(fn) is not None]
        feat_spread[fn] = (max(vals) - min(vals)) if len(vals) >= 2 else 0.0

    high_spread_feats = [fn for fn in feature_names if feat_spread.get(fn, 0.0) >= min_spread]
    inseparable_branches: dict[str, list[int]] = {}
    inconclusive_branches: dict[str, list[int]] = {}
    constructive_guards: dict[str, dict[str, Any]] = {}
    any_nonempty_neg = False
    total_search_nodes = 0

    def _safe_mid_threshold(bound_val: float, ext_neg: float) -> float:
        raw_t = 0.5 * (bound_val + ext_neg)
        rnd_t = round(raw_t, 6)
        if abs(bound_val - rnd_t) >= min_m and abs(ext_neg - rnd_t) >= min_m:
            return rnd_t
        return raw_t

    for bid in branch_ids:
        pos_l = positive_witnesses_by_branch.get(bid, [])
        neg_l = effective_negatives_by_branch.get(bid, [])
        if not neg_l:
            constructive_guards[bid] = {"all_of": []}
            continue
        any_nonempty_neg = True
        if not pos_l or int(max_clauses) <= 0:
            inseparable_branches[bid] = list(range(len(neg_l)))
            continue

        bounds_f: dict[str, tuple[float, float]] = {}
        for fn in high_spread_feats:
            pvals = [float(p[fn]) for p in pos_l if p.get(fn) is not None]
            if len(pvals) == len(pos_l):
                bounds_f[fn] = (min(pvals), max(pvals))

        all_neg_idx = set(range(len(neg_l)))

        # Step 1: Fast greedy set-cover (`<= max_clauses`)
        uncovered = set(all_neg_idx)
        chosen_clauses: list[dict[str, Any]] = []
        while uncovered and len(chosen_clauses) < int(max_clauses):
            best_cl: dict[str, Any] | None = None
            best_cov: set[int] = set()
            best_margin = -1.0
            for fn, (lo_p, hi_p) in bounds_f.items():
                cov_ge = {
                    ni
                    for ni in uncovered
                    if neg_l[ni].get(fn) is not None and (lo_p - float(neg_l[ni][fn])) >= min_spread - 1e-12
                }
                if cov_ge:
                    max_neg_ge = max(float(neg_l[ni][fn]) for ni in cov_ge)
                    margin_ge = 0.5 * (lo_p - max_neg_ge)
                    thr_ge = _safe_mid_threshold(lo_p, max_neg_ge)
                    if (len(cov_ge), margin_ge) > (len(best_cov), best_margin):
                        best_cov = cov_ge
                        best_margin = margin_ge
                        best_cl = {"feature_name": fn, "op": ">=", "threshold": thr_ge}
                cov_le = {
                    ni
                    for ni in uncovered
                    if neg_l[ni].get(fn) is not None and (float(neg_l[ni][fn]) - hi_p) >= min_spread - 1e-12
                }
                if cov_le:
                    min_neg_le = min(float(neg_l[ni][fn]) for ni in cov_le)
                    margin_le = 0.5 * (min_neg_le - hi_p)
                    thr_le = _safe_mid_threshold(hi_p, min_neg_le)
                    if (len(cov_le), margin_le) > (len(best_cov), best_margin):
                        best_cov = cov_le
                        best_margin = margin_le
                        best_cl = {"feature_name": fn, "op": "<=", "threshold": thr_le}
            if best_cl is None or not best_cov:
                break
            chosen_clauses.append(best_cl)
            uncovered -= best_cov

        if not uncovered:
            constructive_guards[bid] = {"all_of": chosen_clauses}
            continue

        # Step 2: Exact bounded MRV branch-and-bound set-cover over finite maximal candidate clauses (`V06`)
        raw_cands: list[tuple[frozenset[int], float, dict[str, Any]]] = []
        for fn, (lo_p, hi_p) in bounds_f.items():
            full_ge = frozenset(
                ni
                for ni in all_neg_idx
                if neg_l[ni].get(fn) is not None and (lo_p - float(neg_l[ni][fn])) >= min_spread - 1e-12
            )
            if full_ge:
                mx_n = max(float(neg_l[ni][fn]) for ni in full_ge)
                raw_cands.append(
                    (full_ge, 0.5 * (lo_p - mx_n), {"feature_name": fn, "op": ">=", "threshold": _safe_mid_threshold(lo_p, mx_n)})
                )
            full_le = frozenset(
                ni
                for ni in all_neg_idx
                if neg_l[ni].get(fn) is not None and (float(neg_l[ni][fn]) - hi_p) >= min_spread - 1e-12
            )
            if full_le:
                mn_n = min(float(neg_l[ni][fn]) for ni in full_le)
                raw_cands.append(
                    (full_le, 0.5 * (mn_n - hi_p), {"feature_name": fn, "op": "<=", "threshold": _safe_mid_threshold(hi_p, mn_n)})
                )

        # Prune strictly dominated candidate clauses (`cov_a <= cov_b`, keeping highest margin on ties)
        raw_cands.sort(key=lambda x: (-len(x[0]), -x[1], x[2]["feature_name"], x[2]["op"]))
        maximal_cands: list[tuple[frozenset[int], float, dict[str, Any]]] = []
        for cov_s, m_val, cl_d in raw_cands:
            if any(cov_s <= prev_s for prev_s, _, _ in maximal_cands):
                continue
            maximal_cands.append((cov_s, m_val, cl_d))

        union_cov: set[int] = set()
        for cov_s, _, _ in maximal_cands:
            union_cov |= set(cov_s)
        if union_cov != all_neg_idx:
            # Provably impossible even with unlimited clauses!
            inseparable_branches[bid] = sorted(all_neg_idx - union_cov)
            continue

        cands_for_neg: dict[int, list[int]] = {ni: [] for ni in all_neg_idx}
        for c_idx, (cov_s, _, _) in enumerate(maximal_cands):
            for ni in cov_s:
                cands_for_neg[ni].append(c_idx)

        best_exact_solution: tuple[int, float, list[dict[str, Any]]] | None = None
        budget_hit = False
        nodes_cap = max(0, int(max_search_nodes))

        def _dfs(rem_negs: frozenset[int], picked_indices: list[int], min_m_so_far: float) -> None:
            nonlocal total_search_nodes, best_exact_solution, budget_hit
            if not rem_negs:
                sol_clauses = [maximal_cands[i][2] for i in picked_indices]
                cand_key = (-len(sol_clauses), min_m_so_far)
                if best_exact_solution is None or cand_key > (-best_exact_solution[0], best_exact_solution[1]):
                    best_exact_solution = (len(sol_clauses), min_m_so_far, sol_clauses)
                return
            slots_left = int(max_clauses) - len(picked_indices)
            if slots_left <= 0:
                return
            if best_exact_solution is not None and len(picked_indices) >= best_exact_solution[0] and min_m_so_far <= best_exact_solution[1]:
                return
            if total_search_nodes >= nodes_cap:
                budget_hit = True
                return
            total_search_nodes += 1

            # Cardinality upper bound: sum of top `slots_left` gains on `rem_negs` must >= `len(rem_negs)`
            gains = sorted((len(maximal_cands[ci][0] & rem_negs) for ci in range(len(maximal_cands))), reverse=True)
            if sum(gains[:slots_left]) < len(rem_negs):
                return

            # MRV pivot: choose uncovered negative covered by the fewest candidate clauses
            pivot_ni = min(rem_negs, key=lambda ni: (len(cands_for_neg[ni]), ni))
            options = sorted(
                cands_for_neg[pivot_ni],
                key=lambda ci: (-len(maximal_cands[ci][0] & rem_negs), -maximal_cands[ci][1], ci),
            )
            for ci in options:
                if ci in picked_indices:
                    continue
                nxt_rem = rem_negs - maximal_cands[ci][0]
                nxt_min_m = maximal_cands[ci][1] if not picked_indices else min(min_m_so_far, maximal_cands[ci][1])
                _dfs(nxt_rem, picked_indices + [ci], nxt_min_m)
                if budget_hit:
                    return
                if best_exact_solution is not None and best_exact_solution[0] <= len(picked_indices) + 1 and slots_left == 1:
                    break

        _dfs(frozenset(all_neg_idx), [], float("inf"))

        if best_exact_solution is not None:
            constructive_guards[bid] = {"all_of": best_exact_solution[2]}
        elif budget_hit:
            inconclusive_branches[bid] = sorted(uncovered)
        else:
            inseparable_branches[bid] = sorted(uncovered)

    is_sat = len(inseparable_branches) == 0 and len(inconclusive_branches) == 0
    if is_sat and constructive_guards:
        ver_chk = verify_m101_feasible_domain_guards(
            branch_guards=constructive_guards,
            positive_witnesses_by_branch=positive_witnesses_by_branch,
            effective_negatives_by_branch=effective_negatives_by_branch,
            feature_spreads=feat_spread,
            min_clause_margin=min_m,
        )
        if not ver_chk["valid"]:
            is_sat = False
            satisfiability_status = "search_inconclusive"
        else:
            satisfiability_status = "constructive_sat"
    elif is_sat:
        satisfiability_status = "constructive_sat"
    elif inconclusive_branches:
        satisfiability_status = "search_inconclusive"
    else:
        satisfiability_status = "proved_unsat"

    return {
        "satisfiable": is_sat,
        "satisfiability_status": satisfiability_status,
        "has_distinguishing_negatives": any_nonempty_neg,
        "inseparable_branches": inseparable_branches,
        "inconclusive_branches": inconclusive_branches,
        "constructive_guards": (constructive_guards if is_sat else {}),
        "feature_spreads": feat_spread,
        "search_nodes_explored": total_search_nodes,
    }


def verify_m101_feasible_domain_guards(
    *,
    branch_guards: dict[str, dict[str, Any]],
    positive_witnesses_by_branch: dict[str, list[dict[str, float | None]]],
    effective_negatives_by_branch: dict[str, list[dict[str, float | None]]],
    feature_spreads: dict[str, float],
    min_clause_margin: float = 0.035,
) -> dict[str, Any]:
    """Verify per-candidate feasible-domain guards against own positives `P_b` and non-overlapping negatives `N_b` (`U02`)."""
    min_spread = 2.0 * float(min_clause_margin)
    reasons: list[str] = []

    def _eval_clause(cl: dict[str, Any], w: dict[str, float | None]) -> tuple[bool, float]:
        fn = str(cl["feature_name"])
        op = str(cl["op"])
        thr = float(cl["threshold"])
        v = w.get(fn)
        if v is None:
            return False, 0.0
        fv = float(v)
        dist = abs(fv - thr)
        if op == "<=":
            ok = fv <= thr
        elif op == "<":
            ok = fv < thr
        elif op == ">=":
            ok = fv >= thr
        elif op == ">":
            ok = fv > thr
        else:
            ok = False
        return ok, dist

    for bid, g in sorted(branch_guards.items()):
        clauses = list((g or {}).get("all_of") or [])
        pos_l = positive_witnesses_by_branch.get(bid, [])
        neg_l = effective_negatives_by_branch.get(bid, [])
        if len(clauses) > 4:
            reasons.append(f"too_many_clauses:{bid}:{len(clauses)}>4")
        for cl in clauses:
            fn = str(cl["feature_name"])
            if feature_spreads.get(fn, 0.0) < min_spread:
                reasons.append(f"low_spread_feature:{bid}:{fn}")
            for wi, wp in enumerate(pos_l):
                ok, dist = _eval_clause(cl, wp)
                if not ok or dist < min_clause_margin:
                    reasons.append(f"pos_rejected_or_low_margin:{bid}[{wi}]:{fn}")
        for ni, wn in enumerate(neg_l):
            if not clauses:
                reasons.append(f"empty_guard_cannot_reject_negative:{bid}[{ni}]")
                continue
            falsified = False
            for cl in clauses:
                ok, dist = _eval_clause(cl, wn)
                if (not ok) and dist >= min_clause_margin:
                    falsified = True
                    break
            if not falsified:
                reasons.append(f"neg_not_rejected_with_margin:{bid}[{ni}]")
    return {"valid": len(reasons) == 0, "reasons": reasons}


def select_feasible_candidates_ranked_by_public_evidence(
    candidates: list[dict[str, Any]],
    obs_now: dict[str, float | None],
    positive_witnesses_by_id: dict[str, list[dict[str, float | None]]],
    executed_negatives_by_id: dict[str, list[dict[str, float | None]]] | None = None,
) -> list[dict[str, Any]]:
    """Return feasible candidate list (`applicable` or `unknown`, excluding explicitly falsified candidates) ranked by:
      1. not having an exact executed negative match on `obs_now`,
      2. Kleene guard applicability (`True` before empty/unconstrained `{}`),
      3. minimum L1 distance in observable space to the candidate's verified positive witnesses (`U05` domain proximity!),
      4. priority tiebreak (`-priority`, `id`).
    Shared 100% symmetrically across Monolithic, Eager DAG, and Selective DAG arms!
    """
    neg_map = executed_negatives_by_id or {}
    feasible: list[tuple[tuple[int, int, float, int, str], dict[str, Any]]] = []
    rejected_fallback: list[tuple[tuple[float, int, str], dict[str, Any]]] = []

    def _min_pos_dist(cid: str) -> float:
        plist = positive_witnesses_by_id.get(cid) or []
        if not plist:
            return 999.0
        best_d = 999.0
        for pw in plist:
            s = 0.0
            cnt = 0
            for k, v in obs_now.items():
                pv = pw.get(k)
                if v is not None and pv is not None:
                    s += abs(float(v) - float(pv))
                    cnt += 1
            if cnt > 0:
                best_d = min(best_d, s / cnt)
        return round(best_d, 6)

    for c in candidates:
        cid = str(c["id"])
        has_exact_neg = any(_witness_obs_equal(obs_now, nw) for nw in neg_map.get(cid, []))
        g = c.get("guard") or {}
        clauses = list(g.get("all_of") or [])
        dist = _min_pos_dist(cid)
        prio = int(c.get("priority", 0))
        if not clauses:
            g_ok = True
            specificity = 0
        else:
            ev = evaluate_m96_autonomous_guard(g, obs_now, allow_open_feature_keys=True)
            g_ok = (ev.get("state") == "TRUE") if isinstance(ev, dict) else bool(ev)
            specificity = len(clauses)
        if g_ok and not has_exact_neg:
            # Prefer candidates that match non-empty specific guards OR have closer verified positive domain distance!
            rank_key = (0, 0 if specificity > 0 else 1, dist, -prio, cid)
            feasible.append((rank_key, c))
        else:
            rejected_fallback.append(((dist + (10.0 if has_exact_neg else 0.0), -prio, cid), c))

    feasible.sort(key=lambda x: x[0])
    rejected_fallback.sort(key=lambda x: x[0])
    return [c for _, c in feasible] + [c for _, c in rejected_fallback]


_REQUIRED_ONLINE_POLICY_STATE_KEYS: frozenset[str] = frozenset(
    {
        "consecutive_failed_dag_searches",
        "failed_search_events",
        "solver_free_dag_reuse_hits",
        "verified_tasks_by_dag",
        "prior_archive_entries",
        "mono_rows",
        "mono_pos_obs",
        "mono_neg_obs",
        "investment_gate_log",
    }
)


def _serialize_verified_task_ref(val: Any) -> dict[str, Any]:
    if isinstance(val, HoldoutOODTask):
        return {
            "task_id": str(val.task_id),
            "short_name": str(val.short_name),
            "public_setup_sha256": hashlib.sha256(val.public_setup_py.encode("utf-8")).hexdigest(),
        }
    if isinstance(val, dict):
        return {
            "task_id": str(val.get("task_id") or ""),
            "short_name": str(val.get("short_name") or ""),
            "public_setup_sha256": str(val.get("public_setup_sha256") or ""),
        }
    return {"task_id": str(val), "short_name": str(val), "public_setup_sha256": ""}


def _normalize_online_policy_state(online_policy_state: dict[str, Any]) -> dict[str, Any]:
    vt_raw = online_policy_state.get("verified_tasks_by_dag") or {}
    vt_norm = {str(k): _serialize_verified_task_ref(v) for k, v in sorted(vt_raw.items())}
    pa_norm: list[dict[str, Any]] = []
    for ent in online_policy_state.get("prior_archive_entries") or []:
        c_txt = str(ent.get("code") or "")
        c_sha = str(ent.get("code_sha256") or hashlib.sha256(c_txt.encode("utf-8")).hexdigest())
        row_e: dict[str, Any] = {
            "short_name": str(ent.get("short_name") or ""),
            "task_id": str(ent.get("task_id") or ""),
            "code": c_txt,
            "code_sha256": c_sha,
            "obs": deepcopy(ent.get("obs")),
        }
        if ent.get("dag_id"):
            row_e["dag_id"] = str(ent["dag_id"])
        if ent.get("compiled_sha256"):
            row_e["compiled_sha256"] = str(ent["compiled_sha256"])
        pa_norm.append(row_e)

    norm: dict[str, Any] = {
        "consecutive_failed_dag_searches": int(online_policy_state.get("consecutive_failed_dag_searches", 0) or 0),
        "failed_search_events": deepcopy(list(online_policy_state.get("failed_search_events") or [])),
        "solver_free_dag_reuse_hits": int(online_policy_state.get("solver_free_dag_reuse_hits", 0) or 0),
        "verified_tasks_by_dag": vt_norm,
        "prior_archive_entries": pa_norm,
        "mono_rows": deepcopy(list(online_policy_state.get("mono_rows") or [])),
        "mono_pos_obs": deepcopy(dict(online_policy_state.get("mono_pos_obs") or {})),
        "mono_neg_obs": deepcopy(dict(online_policy_state.get("mono_neg_obs") or {})),
        "investment_gate_log": deepcopy(list(online_policy_state.get("investment_gate_log") or [])),
    }
    for opt_k in (
        "completed_step",
        "action_log",
        "episode_results",
        "incompatible_interface_fingerprints",
        "evaluated_compositional_cv_verdicts",
    ):
        if opt_k in online_policy_state:
            val_opt = online_policy_state[opt_k]
            norm[opt_k] = sorted(val_opt) if isinstance(val_opt, set) else deepcopy(val_opt)
    return norm


def persist_m101_full_prefix_state(
    graph: PersistentMechanismGraph,
    *,
    world_id: str,
    arm: str,
    node_library: dict[str, ExecutableModuleNode],
    dag_library: list[ExecutableComputationDAG],
    withdrawals: list[CutWithdrawalMergeReceipt],
    dag_pos_obs: dict[str, list[dict[str, float | None]]],
    dag_neg_obs: dict[str, list[dict[str, float | None]]],
    node_pos_obs: dict[str, list[dict[str, float | None]]],
    dag_last_pos_probe: dict[str, tuple[str, str]],
    candidate_input_verdicts: dict[str, dict[str, Any]],
    attempted_decomp_from_dag_ids: set[str],
    covered_dag_pairs: set[tuple[str, str]],
    version_counter: int,
    dag_counter: int,
    event_seq: int,
    online_policy_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist online continual graph + strategy state (`U11 / V07`) with canonical `state_sha256` sealing."""
    payload: dict[str, Any] = {
        "schema": "hegel_m10_1_1_full_prefix_state_v2",
        "verifier_schema_version": M10_1_1_VERIFIER_SCHEMA_VERSION,
        "shared_kernel_version": SHARED_KERNEL_VERSION,
        "world_id": str(world_id),
        "arm": str(arm),
        "node_library": {k: v.to_dict() for k, v in sorted(node_library.items())},
        "dag_library": [d.to_dict() for d in dag_library],
        "cut_withdrawal_receipts": [w.to_dict() for w in withdrawals],
        "dag_pos_obs": deepcopy(dag_pos_obs),
        "dag_neg_obs": deepcopy(dag_neg_obs),
        "node_pos_obs": deepcopy(node_pos_obs),
        "dag_last_pos_probe": {k: [str(v[0]), str(v[1])] for k, v in sorted(dag_last_pos_probe.items())},
        "candidate_input_verdicts": deepcopy(candidate_input_verdicts),
        "attempted_decomp_from_dag_ids": sorted(attempted_decomp_from_dag_ids),
        "covered_dag_pairs": sorted([list(p) for p in covered_dag_pairs]),
        "version_counter": int(version_counter),
        "dag_counter": int(dag_counter),
        "event_seq": int(event_seq),
    }
    if online_policy_state is not None:
        payload["online_policy_state"] = _normalize_online_policy_state(online_policy_state)
    state_sha = _canonical_json_sha256(payload)
    full_blob = {**payload, "state_sha256": state_sha}
    graph.forest.questions[M101_DAG_LEDGER_FOREST_KEY] = full_blob
    graph.sync_authoritative_state_to_forest()
    return full_blob


def hydrate_m101_full_prefix_state(
    graph: PersistentMechanismGraph,
    probe_store: ProbeReceiptStore,
    *,
    allowed_guard_features: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Cold-load and strictly verify `state_sha256`, `verifier_schema_version`, all indexed `ProbeReceiptStore` files,
    every node's external probe receipt, every `CutWithdrawalMergeReceipt`'s 4-way semantic FK (`U03/V05`),
    and optional `online_policy_state` references (`U11/V07`, reporting `online_policy_state_complete: bool` explicitly).
    """
    blob = graph.forest.questions.get(M101_DAG_LEDGER_FOREST_KEY)
    if not isinstance(blob, dict):
        raise ValueError("Missing M10.1 DAG prefix state blob in checkpoint (`U11`)")
    stored_sha = str(blob.get("state_sha256") or "")
    core = {k: v for k, v in blob.items() if k != "state_sha256"}
    if not stored_sha or stored_sha != _canonical_json_sha256(core):
        raise ValueError("Tampered M10.1 DAG prefix `state_sha256` on cold hydration (`U11`)")
    if blob.get("schema") == "hegel_m10_1_1_full_prefix_state_v2":
        if blob.get("verifier_schema_version") != M10_1_1_VERIFIER_SCHEMA_VERSION:
            raise ValueError(f"Incompatible verifier_schema_version `{blob.get('verifier_schema_version')}` (`U11`)")

    probe_store.verify_all_indexed_receipts()

    node_lib = {k: ExecutableModuleNode.from_dict(v) for k, v in (blob.get("node_library") or {}).items()}
    for vid, mn in sorted(node_lib.items()):
        if mn.probe_receipt_id:
            probe_store.load_probe_receipt(
                mn.probe_receipt_id,
                expected_content_sha256=mn.probe_receipt_sha256,
                verify_graph_index=True,
            )

    dag_lib = [ExecutableComputationDAG.from_dict(x) for x in (blob.get("dag_library") or [])]
    known_dag_shas: dict[str, dict[str, str]] = {}
    for d in dag_lib:
        d.validate_topology()
        known_dag_shas[d.dag_id] = {nid: node_lib[vid].code_sha256 for nid, vid in d.node_versions.items()}

    withdrawals = [CutWithdrawalMergeReceipt.from_dict(x) for x in (blob.get("cut_withdrawal_receipts") or [])]
    for w in withdrawals:
        verify_m101_cut_withdrawal_external_fk(
            w,
            probe_store,
            allowed_guard_features=allowed_guard_features,
            known_dag_node_shas=known_dag_shas,
        )

    raw_ops = blob.get("online_policy_state")
    ops_complete = bool(isinstance(raw_ops, dict) and _REQUIRED_ONLINE_POLICY_STATE_KEYS <= set(raw_ops.keys()))
    hydrated_ops: dict[str, Any] | None = None
    if isinstance(raw_ops, dict):
        for mr in raw_ops.get("mono_rows") or []:
            mr_code = str(mr.get("code") or "")
            mr_sha = str(mr.get("code_sha256") or "")
            if mr_sha and hashlib.sha256(mr_code.encode("utf-8")).hexdigest() != mr_sha:
                raise ValueError(f"Tampered `mono_rows` code_sha256 for `{mr.get('id')}` (`V07`)")
            if mr.get("probe_id"):
                probe_store.load_probe_receipt(
                    str(mr["probe_id"]),
                    expected_content_sha256=str(mr.get("probe_sha256") or ""),
                    verify_graph_index=True,
                )
        for ent in raw_ops.get("prior_archive_entries") or []:
            e_code = str(ent.get("code") or "")
            e_sha = str(ent.get("code_sha256") or "")
            if e_sha and hashlib.sha256(e_code.encode("utf-8")).hexdigest() != e_sha:
                raise ValueError(f"Tampered `prior_archive_entries` code_sha256 for `{ent.get('short_name')}` (`V07`)")
            if ent.get("compiled_sha256") and hashlib.sha256(e_code.encode("utf-8")).hexdigest() != str(ent["compiled_sha256"]):
                raise ValueError(f"Tampered `prior_archive_entries` compiled_sha256 for `{ent.get('short_name')}` (`V07`)")
        for vt_dag_id in (raw_ops.get("verified_tasks_by_dag") or {}):
            if str(vt_dag_id) not in known_dag_shas:
                raise ValueError(f"Unknown DAG `{vt_dag_id}` in `verified_tasks_by_dag` (`V07`)")
        hydrated_ops = deepcopy(raw_ops)

    return {
        "world_id": str(blob["world_id"]),
        "arm": str(blob.get("arm") or ""),
        "node_library": node_lib,
        "dag_library": dag_lib,
        "withdrawals": withdrawals,
        "dag_pos_obs": deepcopy(blob.get("dag_pos_obs") or {}),
        "dag_neg_obs": deepcopy(blob.get("dag_neg_obs") or {}),
        "node_pos_obs": deepcopy(blob.get("node_pos_obs") or {}),
        "dag_last_pos_probe": {
            str(k): (str(v[0]), str(v[1])) for k, v in (blob.get("dag_last_pos_probe") or {}).items()
        },
        "candidate_input_verdicts": deepcopy(blob.get("candidate_input_verdicts") or {}),
        "attempted_decomp_from_dag_ids": {str(x) for x in (blob.get("attempted_decomp_from_dag_ids") or [])},
        "covered_dag_pairs": {(str(p[0]), str(p[1])) for p in (blob.get("covered_dag_pairs") or [])},
        "version_counter": int(blob.get("version_counter", 1)),
        "dag_counter": int(blob.get("dag_counter", 1)),
        "event_seq": int(blob.get("event_seq", 0)),
        "online_policy_state": hydrated_ops,
        "online_policy_state_complete": ops_complete,
        "state_sha256": stored_sha,
    }


__all__ = [
    "BLIND_M101_INSTRUCTION_TEXT",
    "CONFIRMATION_M101_WORLD_SPECS",
    "CutWithdrawalMergeReceipt",
    "DEV_M101_WORLD_SPECS",
    "ExecutableComputationDAG",
    "ExecutableModuleNode",
    "M101WorldSpec",
    "M101_ARMS",
    "M101_DAG_LEDGER_FOREST_KEY",
    "M101_LEGAL_DAG_ACTIONS",
    "M101_MAX_ACTIVE_NODES",
    "M101_MAX_DEPTH",
    "M101_MAX_FANOUT",
    "M101_OBSERVABLE_NAMES",
    "M101_OUTPUT_KEYS",
    "M10_1_1_VERIFIER_SCHEMA_VERSION",
    "REF_DEV_NODE_JOIN_READOUT_PY",
    "build_feasible_domain_negative_witnesses",
    "build_m101_world_tasks",
    "build_ref_dev_node_pa_code",
    "build_ref_dev_node_pb_code",
    "build_ref_dev_node_pc_code",
    "check_axis_aligned_all_of_guard_satisfiability",
    "check_m101_node_version_interface_compatible",
    "compile_m101_dag_to_instrumented_solver_code",
    "compute_m101_neutral_observables",
    "execute_m101_public_gate_in_container",
    "grade_m101_candidate_in_container",
    "hydrate_m101_full_prefix_state",
    "infer_m101_node_interface_contract",
    "m101_task_to_frontier_task",
    "materialize_m101_public_study_and_sha",
    "persist_m101_full_prefix_state",
    "select_feasible_candidates_ranked_by_public_evidence",
    "verify_m101_cut_withdrawal_external_fk",
    "verify_m101_feasible_domain_guards",
]
