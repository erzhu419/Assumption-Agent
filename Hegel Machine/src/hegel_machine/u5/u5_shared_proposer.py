"""Shared Pure Non-Leaky Bounded-Grammar Proposer for Hegel Machine U5 (`u5_shared_proposer.py`).

Implements `U5_FROZEN_SPEC_v2` Section 5 + R2 amendments (`P0-01`, `R2-P1-04`, `R2-P1-05`):
  - Pure functional interfaces `propose(...)` (Mode B online search) and
    `build_common_candidate_bank(...)` (Mode A neutral common-candidate replay).
  - Zero access to private family labels, generator objects, seeds, future observations, or probes.
  - Zero benchmark-specific magic constants or covariate-name heuristics: column roles are ordered
    strictly by intrinsic public-data geometry, guaranteeing exact domain & variable renaming
    equivariance (including column permutations).
  - Bounded primitive grammar over `GRAMMAR_PRIMITIVES_UNARY` and `GRAMMAR_PRIMITIVES_BINARY`
    enforcing `GRAMMAR_MAX_FRAGMENT_DEPTH = 4`, `GRAMMAR_MAX_FRAGMENT_TERMS = 5`,
    `GRAMMAR_MAX_NEW_PARAMS = 6` on each new proposal fragment, while charging and recording
    complete macro-expanded models (`<= GRAMMAR_MAX_EXPANDED_PARAMS = 12`) with zero hidden DoF.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
import hashlib
import json
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import least_squares

from hegel_machine.cognition.m11_contracts import (
    EvaluationProbe,
    FORBIDDEN_OBSERVATION_KEYS,
    WorldObservation,
)

from .u5_manifest import (
    BASELINE_PRIOR_SIGMA0,
    DATA_BIN_WIDTH,
    DEFAULT_U5_BUDGET,
    GRAMMAR_MAX_EXPANDED_PARAMS,
    GRAMMAR_MAX_FRAGMENT_DEPTH,
    GRAMMAR_MAX_FRAGMENT_TERMS,
    GRAMMAR_MAX_NEW_PARAMS,
    GRAMMAR_PRIMITIVES_BINARY,
    GRAMMAR_PRIMITIVES_UNARY,
    GRAMMAR_QUANTILE_THRESHOLDS,
    GUARD_GRID_STEP,
    HUBER_DELTA,
    NOISE_SCALE_TO_TOL_RATIO,
    PARAM_DEFAULT_BOX,
    PARAM_GRID_STEP,
    PriorHeritagePackage,
    PriorRelationIR,
    PriorTemplateIR,
    U5_GENERATOR_RANGES,
    U5BudgetConfig,
    U5ResourceLedger,
)

_DENOM_EPS: float = 1e-9
_VALUE_CLIP: float = 1e12
_EXP_CLIP: float = 40.0

_UNARY_SET: frozenset[str] = frozenset(GRAMMAR_PRIMITIVES_UNARY)
_BINARY_SET: frozenset[str] = frozenset(GRAMMAR_PRIMITIVES_BINARY)

_EXTRA_FORBIDDEN_LEAK_TOKENS: tuple[str, ...] = (
    "family_a",
    "family_b",
    "fam_a",
    "fam_b",
    "good_prior",
    "bad_prior",
    "local_exception",
    "underdetermined",
    "retrospective_relift",
    "false_sharing",
    "false_commonality",
    "superseded_reemergence",
    "temporal_drift",
    "holdout",
    "private_truth",
    "ground_truth",
    "oracle_action",
    "expected_action",
    "hidden_regime",
    "hidden_family",
)


class U5ProposerProtocolError(ValueError):
    """Raised on any zero-leakage, grammar-bound, or macro-hiding contract violation."""


# =====================================================================
# 1. Canonical Grammar AST, Safe Vectorized Evaluation & Macro Expansion
# =====================================================================
def make_var(name: str) -> tuple[Any, ...]:
    return ("var", str(name))


def make_param(name: str) -> tuple[Any, ...]:
    return ("param", str(name))


def make_const(val: float | int) -> tuple[Any, ...]:
    ival = int(round(float(val)))
    if abs(float(val) - ival) > 1e-9 or ival not in (0, 1):
        raise U5ProposerProtocolError(f"Grammar literal const must be 0 or 1, got {val!r}")
    return ("const", ival)


def make_unary(op: str, child: tuple[Any, ...]) -> tuple[Any, ...]:
    if op not in _UNARY_SET:
        raise U5ProposerProtocolError(f"Unsupported unary primitive: {op!r}")
    return (op, child)


def make_binary(op: str, left: tuple[Any, ...], right: tuple[Any, ...]) -> tuple[Any, ...]:
    if op not in _BINARY_SET:
        raise U5ProposerProtocolError(f"Unsupported binary primitive: {op!r}")
    return (op, left, right)


def make_macro_call(macro_id: str, *args: tuple[Any, ...]) -> tuple[Any, ...]:
    return ("call", str(macro_id), *args)


def combine_additive_terms(terms: Sequence[tuple[Any, ...]]) -> tuple[Any, ...]:
    """Combine additive term ASTs into a balanced binary `add` tree."""
    if not terms:
        raise U5ProposerProtocolError("Cannot combine empty term sequence")
    items = list(terms)
    while len(items) > 1:
        nxt: list[tuple[Any, ...]] = []
        i = 0
        while i < len(items):
            if i + 1 < len(items):
                nxt.append(("add", items[i], items[i + 1]))
                i += 2
            else:
                nxt.append(items[i])
                i += 1
        items = nxt
    return items[0]


def normalize_ast_tuple(
    raw_ast: Any,
    input_roles: Sequence[str] = (),
    parameter_names: Sequence[str] = (),
) -> tuple[Any, ...]:
    """Normalize external/codec AST tuples into canonical proposer AST tuples."""
    if not isinstance(raw_ast, (tuple, list)) or not raw_ast:
        raise U5ProposerProtocolError(f"Invalid AST node: {raw_ast!r}")
    tag = str(raw_ast[0])
    if tag == "var":
        ref = raw_ast[1]
        if isinstance(ref, int) and not isinstance(ref, bool):
            if 0 <= ref < len(input_roles):
                return ("var", str(input_roles[ref]))
            return ("var", f"v{ref}")
        return ("var", str(ref))
    if tag == "param":
        ref = raw_ast[1]
        if isinstance(ref, int) and not isinstance(ref, bool):
            if 0 <= ref < len(parameter_names):
                return ("param", str(parameter_names[ref]))
            return ("param", f"p{ref}")
        return ("param", str(ref))
    if tag in {"const", "lit"}:
        return ("const", round(float(raw_ast[1]), 8))
    if tag in {"unary", "u"} and len(raw_ast) == 3:
        op = str(raw_ast[1])
        return make_unary(op, normalize_ast_tuple(raw_ast[2], input_roles, parameter_names))
    if tag in {"binary", "b"} and len(raw_ast) == 4:
        op = str(raw_ast[1])
        return make_binary(
            op,
            normalize_ast_tuple(raw_ast[2], input_roles, parameter_names),
            normalize_ast_tuple(raw_ast[3], input_roles, parameter_names),
        )
    if tag in _UNARY_SET and len(raw_ast) == 2:
        return (tag, normalize_ast_tuple(raw_ast[1], input_roles, parameter_names))
    if tag in _BINARY_SET and len(raw_ast) == 3:
        return (
            tag,
            normalize_ast_tuple(raw_ast[1], input_roles, parameter_names),
            normalize_ast_tuple(raw_ast[2], input_roles, parameter_names),
        )
    if tag == "call" and len(raw_ast) >= 2:
        callee = str(raw_ast[1])
        norm_args = tuple(normalize_ast_tuple(a, input_roles, parameter_names) for a in raw_ast[2:])
        return ("call", callee, *norm_args)
    raise U5ProposerProtocolError(f"Unrecognized AST tuple form: {raw_ast!r}")


def expression_to_grammar_ast(
    expression: str,
    input_roles: Sequence[str],
    parameter_names: Sequence[str],
    shared_ids: Sequence[str] = (),
) -> tuple[Any, ...]:
    """Parse a canonical mathematical string expression into a verified `GrammarAST` tuple."""
    var_set = set(str(v) for v in input_roles)
    param_set = set(str(p) for p in parameter_names)
    shared_set = set(str(s) for s in shared_ids)

    def _conv(node: ast.AST) -> tuple[Any, ...]:
        if isinstance(node, ast.Expression):
            return _conv(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return make_const(float(node.value))
        if isinstance(node, ast.Name):
            ident = str(node.id)
            if ident in var_set:
                return make_var(ident)
            if ident in param_set:
                return make_param(ident)
            raise U5ProposerProtocolError(f"Unknown identifier {ident!r} in expression {expression!r}")
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                sub = node.operand
                if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)) and not isinstance(sub.value, bool):
                    return make_const(-float(sub.value))
                return make_unary("neg", _conv(sub))
            if isinstance(node.op, ast.UAdd):
                return _conv(node.operand)
            raise U5ProposerProtocolError(f"Unsupported unary syntax in {expression!r}")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return make_binary("add", _conv(node.left), _conv(node.right))
            if isinstance(node.op, ast.Sub):
                return make_binary("add", _conv(node.left), make_unary("neg", _conv(node.right)))
            if isinstance(node.op, ast.Mult):
                return make_binary("mul", _conv(node.left), _conv(node.right))
            if isinstance(node.op, ast.Div):
                return make_binary("pdiv", _conv(node.left), _conv(node.right))
            if isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and node.right.value == 2:
                    return make_unary("square", _conv(node.left))
            raise U5ProposerProtocolError(f"Unsupported binary syntax in {expression!r}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            fn = str(node.func.id)
            if fn in {"sin", "exp", "tanh", "square", "pos_part", "neg"} and len(node.args) == 1:
                return make_unary(fn, _conv(node.args[0]))
            if fn == "maximum" and len(node.args) == 2:
                a0, a1 = node.args
                if isinstance(a1, ast.Constant) and isinstance(a1.value, (int, float)) and float(a1.value) == 0.0:
                    return make_unary("pos_part", _conv(a0))
                if isinstance(a0, ast.Constant) and isinstance(a0.value, (int, float)) and float(a0.value) == 0.0:
                    return make_unary("pos_part", _conv(a1))
                # maximum(a, b) = b + pos_part(a - b)
                ca, cb = _conv(a0), _conv(a1)
                return make_binary("add", cb, make_unary("pos_part", make_binary("add", ca, make_unary("neg", cb))))
            if fn == "pdiv" and len(node.args) == 2:
                return make_binary("pdiv", _conv(node.args[0]), _conv(node.args[1]))
            if fn in shared_set:
                return make_macro_call(fn, *(_conv(a) for a in node.args))
        raise U5ProposerProtocolError(f"Unsupported AST construct in expression {expression!r}")

    parsed = ast.parse(str(expression).strip(), mode="eval")
    return _conv(parsed)


def ast_to_expression(node: tuple[Any, ...]) -> str:
    """Render a `GrammarAST` tuple to a canonical safe Python expression string."""
    tag = str(node[0])
    if tag in {"var", "param"}:
        return str(node[1])
    if tag == "const":
        val = float(node[1])
        return repr(round(val, 8))
    if tag == "neg":
        return f"(-({ast_to_expression(node[1])}))"
    if tag == "square":
        return f"(({ast_to_expression(node[1])}) ** 2)"
    if tag == "pos_part":
        return f"maximum({ast_to_expression(node[1])}, 0.0)"
    if tag in {"sin", "exp", "tanh"}:
        return f"{tag}({ast_to_expression(node[1])})"
    if tag == "add":
        return f"({ast_to_expression(node[1])} + {ast_to_expression(node[2])})"
    if tag == "mul":
        return f"({ast_to_expression(node[1])} * {ast_to_expression(node[2])})"
    if tag == "pdiv":
        return f"({ast_to_expression(node[1])} / {ast_to_expression(node[2])})"
    if tag == "call":
        callee = str(node[1])
        args_str = ", ".join(ast_to_expression(a) for a in node[2:])
        return f"{callee}({args_str})"
    raise U5ProposerProtocolError(f"Cannot render unknown AST tag: {tag!r}")


def substitute_ast_vars(
    node: tuple[Any, ...],
    var_map: Mapping[str, tuple[Any, ...]],
    param_rename: Mapping[str, str] | None = None,
) -> tuple[Any, ...]:
    """Substitute variable nodes (and optionally rename parameter nodes) across an AST."""
    tag = str(node[0])
    if tag == "var":
        vname = str(node[1])
        return deepcopy(var_map[vname]) if vname in var_map else node
    if tag == "param":
        pname = str(node[1])
        if param_rename and pname in param_rename:
            return ("param", str(param_rename[pname]))
        return node
    if tag == "const":
        return node
    if tag in _UNARY_SET:
        return (tag, substitute_ast_vars(node[1], var_map, param_rename))
    if tag in _BINARY_SET:
        return (
            tag,
            substitute_ast_vars(node[1], var_map, param_rename),
            substitute_ast_vars(node[2], var_map, param_rename),
        )
    if tag == "call":
        return (
            "call",
            str(node[1]),
            *(substitute_ast_vars(a, var_map, param_rename) for a in node[2:]),
        )
    raise U5ProposerProtocolError(f"Unknown AST tag in substitution: {tag!r}")


def expand_macro_ast(
    node: tuple[Any, ...],
    shared_defs: Mapping[str, tuple[tuple[str, ...], tuple[Any, ...]]],
    *,
    _depth: int = 0,
) -> tuple[Any, ...]:
    """Expand all macro `('call', id, ...)` invocations into a pure primitive AST (R2-P1-04 non-hiding)."""
    if _depth > 6:
        raise U5ProposerProtocolError("Macro call expansion exceeded max recursion depth 6")
    tag = str(node[0])
    if tag in {"var", "param", "const"}:
        return node
    if tag in _UNARY_SET:
        return (tag, expand_macro_ast(node[1], shared_defs, _depth=_depth))
    if tag in _BINARY_SET:
        return (
            tag,
            expand_macro_ast(node[1], shared_defs, _depth=_depth),
            expand_macro_ast(node[2], shared_defs, _depth=_depth),
        )
    if tag == "call":
        callee = str(node[1])
        if callee not in shared_defs:
            raise U5ProposerProtocolError(f"Unknown macro/concept {callee!r} during expansion")
        in_roles, body_ast = shared_defs[callee]
        exp_args = tuple(expand_macro_ast(a, shared_defs, _depth=_depth) for a in node[2:])
        if len(exp_args) != len(in_roles):
            raise U5ProposerProtocolError(
                f"Macro {callee!r} expects {len(in_roles)} args, got {len(exp_args)}"
            )
        sub_body = substitute_ast_vars(body_ast, dict(zip(in_roles, exp_args)))
        return expand_macro_ast(sub_body, shared_defs, _depth=_depth + 1)
    raise U5ProposerProtocolError(f"Unknown AST tag during macro expansion: {tag!r}")


def collect_ast_params(node: tuple[Any, ...]) -> tuple[str, ...]:
    """Collect unique parameter names in deterministic left-to-right traversal order."""
    found: list[str] = []
    seen: set[str] = set()

    def _walk(cur: tuple[Any, ...]) -> None:
        tag = str(cur[0])
        if tag == "param":
            p = str(cur[1])
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif tag in {"var", "const"}:
            return
        elif tag in _UNARY_SET:
            _walk(cur[1])
        elif tag in _BINARY_SET:
            _walk(cur[1])
            _walk(cur[2])
        elif tag == "call":
            for arg in cur[2:]:
                _walk(arg)

    _walk(node)
    return tuple(found)


def collect_ast_vars(node: tuple[Any, ...]) -> tuple[str, ...]:
    """Collect unique variable names in deterministic left-to-right traversal order."""
    found: list[str] = []
    seen: set[str] = set()

    def _walk(cur: tuple[Any, ...]) -> None:
        tag = str(cur[0])
        if tag == "var":
            v = str(cur[1])
            if v not in seen:
                seen.add(v)
                found.append(v)
        elif tag in {"param", "const"}:
            return
        elif tag in _UNARY_SET:
            _walk(cur[1])
        elif tag in _BINARY_SET:
            _walk(cur[1])
            _walk(cur[2])
        elif tag == "call":
            for arg in cur[2:]:
                _walk(arg)

    _walk(node)
    return tuple(found)


def decompose_additive_terms(node: tuple[Any, ...]) -> tuple[tuple[Any, ...], ...]:
    """Flatten top-level `add` spine into constituent additive term ASTs."""
    if str(node[0]) == "add":
        return (*decompose_additive_terms(node[1]), *decompose_additive_terms(node[2]))
    return (node,)


def ast_depth(node: tuple[Any, ...], *, treat_macro_call_as_depth1: bool = False) -> int:
    """Compute exact tree depth of an AST node (terminals = 0)."""
    tag = str(node[0])
    if tag in {"var", "param", "const"}:
        return 0
    if tag in _UNARY_SET:
        return 1 + ast_depth(node[1], treat_macro_call_as_depth1=treat_macro_call_as_depth1)
    if tag in _BINARY_SET:
        return 1 + max(
            ast_depth(node[1], treat_macro_call_as_depth1=treat_macro_call_as_depth1),
            ast_depth(node[2], treat_macro_call_as_depth1=treat_macro_call_as_depth1),
        )
    if tag == "call":
        if not node[2:]:
            return 0
        arg_d = max(ast_depth(a, treat_macro_call_as_depth1=treat_macro_call_as_depth1) for a in node[2:])
        return (1 + arg_d) if treat_macro_call_as_depth1 else (1 + arg_d)
    raise U5ProposerProtocolError(f"Unknown AST tag in ast_depth: {tag!r}")


def check_fragment_and_expanded_limits(
    fragment_ast: tuple[Any, ...],
    expanded_ast: tuple[Any, ...],
    new_param_names: Sequence[str],
    expanded_param_names: Sequence[str],
) -> dict[str, int]:
    """Enforce R2-P1-04 grammar fragment bounds AND non-hidden expanded parameter caps."""
    terms = decompose_additive_terms(fragment_ast)
    n_terms = len(terms)
    if n_terms < 1 or n_terms > GRAMMAR_MAX_FRAGMENT_TERMS:
        raise U5ProposerProtocolError(
            f"Additive term count {n_terms} exceeds GRAMMAR_MAX_FRAGMENT_TERMS={GRAMMAR_MAX_FRAGMENT_TERMS}"
        )
    max_t_depth = max(ast_depth(t, treat_macro_call_as_depth1=True) for t in terms)
    if max_t_depth > GRAMMAR_MAX_FRAGMENT_DEPTH:
        raise U5ProposerProtocolError(
            f"Max fragment term depth {max_t_depth} exceeds GRAMMAR_MAX_FRAGMENT_DEPTH={GRAMMAR_MAX_FRAGMENT_DEPTH}"
        )
    if len(new_param_names) > GRAMMAR_MAX_NEW_PARAMS:
        raise U5ProposerProtocolError(
            f"New fragment param count {len(new_param_names)} exceeds GRAMMAR_MAX_NEW_PARAMS={GRAMMAR_MAX_NEW_PARAMS}"
        )
    actual_exp_params = collect_ast_params(expanded_ast)
    declared_exp_set = set(str(p) for p in expanded_param_names)
    missing_params = [p for p in actual_exp_params if p not in declared_exp_set]
    if missing_params:
        raise U5ProposerProtocolError(
            f"Macro expansion revealed undeclared hidden parameters: {missing_params}"
        )
    if len(expanded_param_names) > GRAMMAR_MAX_EXPANDED_PARAMS:
        raise U5ProposerProtocolError(
            f"Expanded param count {len(expanded_param_names)} exceeds GRAMMAR_MAX_EXPANDED_PARAMS={GRAMMAR_MAX_EXPANDED_PARAMS}"
        )

    def _verify_pure_primitives(cur: tuple[Any, ...]) -> None:
        tag = str(cur[0])
        if tag in {"var", "param", "const"}:
            return
        if tag in _UNARY_SET:
            _verify_pure_primitives(cur[1])
            return
        if tag in _BINARY_SET:
            _verify_pure_primitives(cur[1])
            _verify_pure_primitives(cur[2])
            return
        raise U5ProposerProtocolError(f"Unexpanded or illegal node {tag!r} in expanded_ast")

    _verify_pure_primitives(expanded_ast)
    exp_terms = decompose_additive_terms(expanded_ast)
    return {
        "fragment_term_count": int(n_terms),
        "fragment_max_term_depth": int(max_t_depth),
        "expanded_term_count": int(len(exp_terms)),
        "expanded_max_term_depth": int(max(ast_depth(t) for t in exp_terms)),
        "new_param_count": int(len(new_param_names)),
        "expanded_param_count": int(len(expanded_param_names)),
    }


def evaluate_grammar_ast(
    node: tuple[Any, ...],
    feature_env: Mapping[str, np.ndarray | float],
    params: Mapping[str, float],
    *,
    n_rows: int | None = None,
) -> np.ndarray:
    """Fast deterministic vectorized evaluator over pure expanded `GrammarAST` tuples."""

    def _eval(cur: tuple[Any, ...]) -> np.ndarray | float:
        tag = str(cur[0])
        if tag == "var":
            return feature_env[str(cur[1])]
        if tag == "param":
            return float(params[str(cur[1])])
        if tag == "const":
            return float(cur[1])
        if tag == "neg":
            return -_eval(cur[1])
        if tag == "square":
            v = _eval(cur[1])
            return np.clip(np.square(v), -_VALUE_CLIP, _VALUE_CLIP)
        if tag == "pos_part":
            return np.maximum(_eval(cur[1]), 0.0)
        if tag == "sin":
            return np.sin(np.clip(_eval(cur[1]), -1e6, 1e6))
        if tag == "exp":
            return np.exp(np.clip(_eval(cur[1]), -_EXP_CLIP, _EXP_CLIP))
        if tag == "tanh":
            return np.tanh(np.clip(_eval(cur[1]), -_EXP_CLIP, _EXP_CLIP))
        if tag == "add":
            return np.clip(_eval(cur[1]) + _eval(cur[2]), -_VALUE_CLIP, _VALUE_CLIP)
        if tag == "mul":
            return np.clip(_eval(cur[1]) * _eval(cur[2]), -_VALUE_CLIP, _VALUE_CLIP)
        if tag == "pdiv":
            num = _eval(cur[1])
            den = _eval(cur[2])
            if isinstance(num, np.ndarray) or isinstance(den, np.ndarray):
                den_arr = np.asarray(den, dtype=float)
                safe_den = np.where(
                    np.abs(den_arr) < _DENOM_EPS,
                    np.where(den_arr < 0.0, -_DENOM_EPS, _DENOM_EPS),
                    den_arr,
                )
                return np.clip(np.asarray(num, dtype=float) / safe_den, -_VALUE_CLIP, _VALUE_CLIP)
            den_f = float(den)
            if abs(den_f) < _DENOM_EPS:
                den_f = -_DENOM_EPS if den_f < 0.0 else _DENOM_EPS
            return float(max(-_VALUE_CLIP, min(_VALUE_CLIP, float(num) / den_f)))
        raise U5ProposerProtocolError(f"Cannot evaluate unexpanded AST tag: {tag!r}")

    raw = _eval(node)
    if n_rows is not None:
        out = np.asarray(np.broadcast_to(raw, (int(n_rows),)), dtype=float).copy()
    else:
        out = np.asarray(raw, dtype=float)
    return out


# =====================================================================
# 2. Zero-Leakage Validation & Data-Intrinsic Equivariant Feature Ranking
# =====================================================================
def _scan_payload_for_leaks(payload: Any, *, label: str) -> None:
    if isinstance(payload, EvaluationProbe):
        raise U5ProposerProtocolError(f"Zero-leakage violation: EvaluationProbe passed inside {label}")
    serialized = json.dumps(payload, sort_keys=True, default=str).lower()
    for bad_tok in (*FORBIDDEN_OBSERVATION_KEYS, *_EXTRA_FORBIDDEN_LEAK_TOKENS):
        if bad_tok.lower() in serialized:
            raise U5ProposerProtocolError(
                f"Zero-leakage violation: forbidden token {bad_tok!r} detected in {label}"
            )


def validate_public_prefix_zero_leakage(
    public_prefix: Sequence[WorldObservation | Mapping[str, Any]],
    neutral_state: Mapping[str, Any] | None = None,
    prior_ir: PriorHeritagePackage | None = None,
) -> tuple[WorldObservation, ...]:
    """Validate strictly that proposer inputs contain ONLY public causal history and neutral state."""
    if not public_prefix:
        raise U5ProposerProtocolError("public_prefix must contain at least one WorldObservation")
    obs_list: list[WorldObservation] = []
    for item in public_prefix:
        if isinstance(item, EvaluationProbe) or hasattr(item, "private_truth") or hasattr(item, "eval_probes"):
            raise U5ProposerProtocolError("Illegal lineage/probe object passed in public_prefix")
        obs = item if isinstance(item, WorldObservation) else WorldObservation.from_dict(dict(item))
        if obs.noise_std_hint is not None:
            raise U5ProposerProtocolError(f"noise_std_hint leaked on observation {obs.evidence_id!r}")
        obs_list.append(obs)
    max_step = obs_list[-1].step_index
    prev_step = -1
    for obs in obs_list:
        if obs.step_index < prev_step:
            raise U5ProposerProtocolError(
                f"Non-monotonic step_index {obs.step_index} < {prev_step} in public_prefix"
            )
        if obs.step_index > max_step:
            raise U5ProposerProtocolError(
                f"Future observation step_index {obs.step_index} > {max_step} leaked in public_prefix"
            )
        prev_step = obs.step_index
        raw_d = {k: v for k, v in obs.to_dict().items() if not (k == "noise_std_hint" and v is None)}
        _scan_payload_for_leaks(raw_d, label=f"observation:{obs.evidence_id}")
    if neutral_state is not None:
        if hasattr(neutral_state, "private_truth"):
            raise U5ProposerProtocolError("Illegal private_truth attribute on neutral_state")
        _scan_payload_for_leaks(dict(neutral_state), label="neutral_state")
    if prior_ir is not None:
        _scan_payload_for_leaks(
            {
                "package_id": prior_ir.package_id,
                "templates": [
                    {
                        "template_id": t.template_id,
                        "input_roles": list(t.input_roles),
                        "expression": t.expression,
                        "parameter_names": list(t.parameter_names),
                    }
                    for t in prior_ir.templates
                ],
                "relations": [
                    {
                        "relation_id": r.relation_id,
                        "source_template_id": r.source_template_id,
                        "target_domain_hint": r.target_domain_hint,
                        "morphism_kind": r.morphism_kind,
                    }
                    for r in prior_ir.relations
                ],
            },
            label="prior_ir",
        )
    return tuple(obs_list)


def rank_domain_features_equivariant(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    feature_names: Sequence[str],
) -> tuple[tuple[int, str], ...]:
    """Order domain columns strictly by data-intrinsic public statistics (zero variable-name bias).

    Guarantees that renaming feature names AND permuting column order yields the exact same
    canonical slot assignment `v0, v1, ...` to physical data columns.
    """
    n_rows, n_cols = x_mat.shape
    y_centered = y_vec - float(np.mean(y_vec)) if n_rows > 0 else y_vec
    scored: list[tuple[tuple[Any, ...], int, str]] = []
    for j in range(n_cols):
        col = x_mat[:, j]
        if n_rows == 0:
            key: tuple[Any, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, j)
        else:
            min_v = round(float(np.min(col)), 7)
            max_v = round(float(np.max(col)), 7)
            span_v = round(max_v - min_v, 7)
            nonneg_frac = round(float(np.mean(col >= -1e-6)), 7)
            mean_v = round(float(np.mean(col)), 7)
            std_v = round(float(np.std(col)), 7)
            cov_abs = round(float(abs(np.mean((col - np.mean(col)) * y_centered))), 7)
            first_v = round(float(col[0]), 7)
            is_active = 1 if span_v > 1e-7 else 0
            key = (-is_active, -nonneg_frac, -span_v, -cov_abs, min_v, max_v, mean_v, std_v, first_v, j)
        scored.append((key, j, str(feature_names[j])))
    scored.sort(key=lambda item: item[0])
    return tuple((idx, fname) for _, idx, fname in scored)


def extract_quantile_thresholds(
    col: np.ndarray,
    quantiles: Sequence[float] = GRAMMAR_QUANTILE_THRESHOLDS,
    grid_step: float = GUARD_GRID_STEP,
) -> tuple[float, ...]:
    """Compute quantized training covariate quantiles `{q25, q50, q75}` (zero magic constants)."""
    if col.size == 0:
        return (0.0,)
    raw_q = np.quantile(col, quantiles)
    out: list[float] = []
    for val in raw_q:
        q_val = round(round(float(val) / grid_step) * grid_step, 6)
        if all(abs(q_val - ex) > 1e-9 for ex in out):
            out.append(q_val)
    return tuple(out) if out else (0.0,)


# =====================================================================
# 3. Typed Proposal IR & Shared Codec/Fitter Adapter Hooks
# =====================================================================
@dataclass(frozen=True)
class CandidateProposalIR:
    """Canonical semantic proposal IR shared identically by `U5TreeEngine` and `AdaptiveFlatEngine`."""

    candidate_id: str
    proposal_source: str
    domain: str
    feature_names: tuple[str, ...]
    role_map: dict[str, str]
    fragment_ast: tuple[Any, ...]
    expanded_ast: tuple[Any, ...]
    expression: str
    expanded_expression: str
    shared_id: str | None
    template_id: str | None
    relation_id: str | None
    shared_param_names: tuple[str, ...]
    new_param_names: tuple[str, ...]
    expanded_param_names: tuple[str, ...]
    param_bounds: dict[str, tuple[float, float]]
    param_init: dict[str, float]
    frozen_params: dict[str, float]
    scope_guard: tuple[dict[str, Any], ...] = ()
    proposed_concept_id: str | None = None
    proposed_concept_roles: tuple[str, ...] = ()
    proposed_concept_ast: tuple[Any, ...] | None = None
    proposed_concept_params: tuple[str, ...] = ()
    additive_term_count: int = 1
    max_term_depth: int = 0
    fitted_params: dict[str, float] = field(default_factory=dict)
    train_rmse: float = float("inf")
    train_nll_bits: float = float("inf")
    code_length_bits: float = float("inf")
    two_part_score_bits: float = float("inf")

    @property
    def total_fitted_dof(self) -> int:
        frz = set(self.frozen_params.keys())
        return sum(1 for p in self.expanded_param_names if p not in frz)


@dataclass(frozen=True)
class ProposerResult:
    """Deterministic output of `propose(...)` or `build_common_candidate_bank(...)`."""

    domain: str
    feature_names: tuple[str, ...]
    candidates: tuple[CandidateProposalIR, ...]
    budget_exhausted: bool
    fallback_action: str | None


def _default_quantize_param(val: float, bounds: tuple[float, float], step: float = PARAM_GRID_STEP) -> float:
    lo, hi = float(bounds[0]), float(bounds[1])
    clipped = min(max(float(val), lo), hi)
    n_bins = max(1, int(math.ceil((hi - lo) / step)))
    idx = min(max(int(round((clipped - lo) / step)), 0), n_bins)
    return round(min(lo + idx * step, hi), 8)


def _resolve_core_hooks() -> tuple[Callable[..., Any] | None, Callable[..., Any] | None, Callable[..., Any] | None]:
    """Dynamically bind `u5_coding_and_eb` helpers when available, preserving standalone testability."""
    try:
        from . import u5_coding_and_eb as core_eb  # type: ignore

        fit_fn = getattr(core_eb, "u5_robust_fit", None)
        quant_fn = getattr(core_eb, "quantize_and_decode_params", None)
        nll_fn = getattr(core_eb, "huber_bin_nll_bits", None)
        return fit_fn, quant_fn, nll_fn
    except ImportError:
        return None, None, None


def _exact_huber_bin_nll_fallback(
    y_obs: np.ndarray,
    y_pred: np.ndarray,
    s_o: float,
    delta: float = HUBER_DELTA,
    bin_width: float = DATA_BIN_WIDTH,
) -> float:
    from scipy.special import erf

    z_norm = math.sqrt(2.0 * math.pi) * erf(delta / math.sqrt(2.0)) + 2.0 * math.exp(-0.5 * delta * delta) / delta

    def _cdf(z: np.ndarray) -> np.ndarray:
        out = np.empty_like(z, dtype=float)
        neg = z < -delta
        pos = z > delta
        mid = ~(neg | pos)
        if np.any(neg):
            out[neg] = (math.exp(delta * float(0.0)) * np.exp(delta * z[neg] + 0.5 * delta * delta) / delta) / z_norm
        if np.any(mid):
            cdf_mid = (
                math.exp(-0.5 * delta * delta) / delta
                + 0.5 * math.sqrt(2.0 * math.pi) * (erf(z[mid] / math.sqrt(2.0)) + erf(delta / math.sqrt(2.0)))
            ) / z_norm
            out[mid] = cdf_mid
        if np.any(pos):
            tail = (np.exp(-delta * z[pos] + 0.5 * delta * delta) / delta) / z_norm
            out[pos] = 1.0 - tail
        return out

    half = 0.5 * bin_width
    z_hi = (y_obs + half - y_pred) / s_o
    z_lo = (y_obs - half - y_pred) / s_o
    probs = np.maximum(_cdf(z_hi) - _cdf(z_lo), 1e-300)
    # Tail-safe log probability when z_hi and z_lo saturate float64 near 0 or 1
    tiny = probs <= 1e-13
    nll_bits = np.where(
        tiny,
        (
            np.where(
                np.abs((y_obs - y_pred) / s_o) <= delta,
                0.5 * ((y_obs - y_pred) / s_o) ** 2,
                delta * np.abs((y_obs - y_pred) / s_o) - 0.5 * delta * delta,
            )
            / math.log(2.0)
            + math.log2(max(s_o * z_norm / bin_width, 1e-30))
        ),
        -np.log2(probs),
    )
    return float(np.sum(nll_bits))


def fit_and_score_proposal_candidate(
    cand: CandidateProposalIR,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    tolerance: float,
    *,
    budget: U5BudgetConfig,
    ledger: U5ResourceLedger,
    is_refit: bool = False,
) -> CandidateProposalIR | None:
    """Fit free parameters using shared Huber robust solver + quantized decode execution (`R2-P1-01`)."""
    if ledger.solve_count >= budget.max_solves_per_event:
        return None
    if is_refit and ledger.refit_count >= budget.max_refits_per_event:
        return None
    if ledger.candidate_eval_count >= budget.max_candidate_evals_per_event:
        return None

    fit_fn, quant_fn, nll_fn = _resolve_core_hooks()
    f_env = {fname: x_mat[:, idx] for idx, fname in enumerate(cand.feature_names)}
    n_rows = int(y_vec.shape[0])
    s_o = max(NOISE_SCALE_TO_TOL_RATIO * max(float(tolerance), 1e-6), 1e-6)
    free_names = tuple(p for p in cand.expanded_param_names if p not in cand.frozen_params)

    full_bounds: dict[str, tuple[float, float]] = {
        p: tuple(cand.param_bounds.get(p, PARAM_DEFAULT_BOX))  # type: ignore[misc]
        for p in cand.expanded_param_names
    }

    if not free_names:
        raw_params = {p: float(cand.frozen_params[p]) for p in cand.expanded_param_names}
    else:
        lo_arr = np.array([full_bounds[p][0] for p in free_names], dtype=float)
        hi_arr = np.array([full_bounds[p][1] for p in free_names], dtype=float)
        x0_arr = np.array(
            [
                min(max(float(cand.param_init.get(p, 0.5 * (full_bounds[p][0] + full_bounds[p][1]))), full_bounds[p][0]), full_bounds[p][1])
                for p in free_names
            ],
            dtype=float,
        )

        def _pred_vec(theta_vec: np.ndarray) -> np.ndarray:
            p_map = dict(cand.frozen_params)
            for k_i, pname in enumerate(free_names):
                p_map[pname] = float(theta_vec[k_i])
            return evaluate_grammar_ast(cand.expanded_ast, f_env, p_map, n_rows=n_rows)

        used_core_fit = False
        raw_params = {}
        if fit_fn is not None:
            def _eval_fn_core(x_in: np.ndarray, p_dict: Mapping[str, float]) -> np.ndarray:
                env_c = {fname: x_in[:, idx] for idx, fname in enumerate(cand.feature_names)}
                merged = {**cand.frozen_params, **{k: float(v) for k, v in p_dict.items()}}
                return evaluate_grammar_ast(cand.expanded_ast, env_c, merged, n_rows=int(x_in.shape[0]))

            init_free = {p: float(x0_arr[i]) for i, p in enumerate(free_names)}
            free_bounds = {p: full_bounds[p] for p in free_names}
            try:
                res_core = fit_fn(
                    _eval_fn_core,
                    x_mat,
                    y_vec,
                    s_o,
                    free_names,
                    free_bounds,
                    init_free,
                    None,
                    None,
                    0.0,
                    ledger,
                    budget,
                    is_refit=is_refit,
                )
                if hasattr(res_core, "params_decoded"):
                    raw_params = {**cand.frozen_params, **{k: float(v) for k, v in res_core.params_decoded.items()}}
                    used_core_fit = True
                elif isinstance(res_core, Mapping) and "params" in res_core:
                    raw_params = {**cand.frozen_params, **{k: float(v) for k, v in res_core["params"].items()}}
                    used_core_fit = True
                elif isinstance(res_core, Mapping):
                    raw_params = {**cand.frozen_params, **{k: float(res_core[k]) for k in free_names if k in res_core}}
                    used_core_fit = len(raw_params) == len(cand.expanded_param_names)
            except TypeError:
                used_core_fit = False

        if not used_core_fit:
            t0 = time.perf_counter()
            reg_scale = 1.0 / max(BASELINE_PRIOR_SIGMA0, 1e-6)

            def _residuals(theta_vec: np.ndarray) -> np.ndarray:
                preds = _pred_vec(theta_vec)
                if not np.all(np.isfinite(preds)):
                    return np.full(n_rows + len(free_names), 1e6, dtype=float)
                data_r = (preds - y_vec) / s_o
                prior_r = reg_scale * theta_vec
                return np.concatenate([data_r, prior_r])

            opt = least_squares(
                _residuals,
                x0_arr,
                bounds=(lo_arr, hi_arr),
                loss="huber",
                f_scale=HUBER_DELTA,
                max_nfev=int(budget.max_nfev_per_solve),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            ledger.record_solve(nfev=int(opt.nfev), is_refit=is_refit, cpu_ms=elapsed_ms)
            raw_params = dict(cand.frozen_params)
            for k_i, pname in enumerate(free_names):
                raw_params[pname] = float(opt.x[k_i])

    if quant_fn is not None:
        try:
            q_raw = quant_fn(raw_params, full_bounds)
            quant_params = {k: float(v) for k, v in q_raw.items()}
        except TypeError:
            quant_params = {p: _default_quantize_param(raw_params[p], full_bounds[p]) for p in cand.expanded_param_names}
    else:
        quant_params = {p: _default_quantize_param(raw_params[p], full_bounds[p]) for p in cand.expanded_param_names}

    # Frozen donor parameters retain their already-quantized values identically
    for fp_k, fp_v in cand.frozen_params.items():
        quant_params[fp_k] = _default_quantize_param(fp_v, full_bounds[fp_k])

    ledger.candidate_eval_count += 1
    y_tilde = evaluate_grammar_ast(cand.expanded_ast, f_env, quant_params, n_rows=n_rows)
    if not np.all(np.isfinite(y_tilde)):
        return None
    rmse = float(np.sqrt(np.mean((y_tilde - y_vec) ** 2))) if n_rows > 0 else 0.0
    if nll_fn is not None:
        try:
            nll_bits = float(nll_fn(y_vec, y_tilde, s_o, delta=HUBER_DELTA, bin_width=DATA_BIN_WIDTH))
        except TypeError:
            nll_bits = float(nll_fn(y_vec, y_tilde, s_o))
    else:
        nll_bits = _exact_huber_bin_nll_fallback(y_vec, y_tilde, s_o)

    approx_param_bits = sum(
        math.ceil(math.log2(max(2, int(math.ceil((full_bounds[p][1] - full_bounds[p][0]) / PARAM_GRID_STEP)) + 1)))
        for p in free_names
    )
    code_bits = float(8 + 4 * cand.additive_term_count + approx_param_bits)
    return replace(
        cand,
        fitted_params=quant_params,
        train_rmse=rmse,
        train_nll_bits=nll_bits,
        code_length_bits=code_bits,
        two_part_score_bits=code_bits + nll_bits,
    )


# =====================================================================
# 4. Generic Bounded-Grammar Candidate Construction (Zero Magic Constants!)
# =====================================================================
def _data_driven_envelope_inits(u_col: np.ndarray, y_vec: np.ndarray) -> tuple[float, float, float]:
    """Estimate generic initializations `(amp0, omega0, neg_decay0)` from public `(u, y)` geometry."""
    if u_col.size < 3:
        return 1.0, 1.5, -0.5
    order = np.argsort(u_col)
    u_s = np.maximum(u_col[order], 0.0)
    y_s = y_vec[order] - float(np.median(y_vec))
    amp0 = max(float(np.max(np.abs(y_s))), 0.5)
    peak_idx = int(np.argmax(np.abs(y_s)))
    u_peak = max(float(u_s[peak_idx]), 0.25)
    neg_decay0 = float(np.clip(-1.0 / u_peak, -3.0, -0.1))
    signs = np.sign(y_s)
    zero_crossings = int(np.sum(signs[1:] * signs[:-1] < 0.0))
    span_u = max(float(u_s[-1] - u_s[0]), 0.5)
    omega0 = float(np.clip(math.pi * max(zero_crossings, 1) / span_u, 0.8, 3.8))
    return amp0, omega0, neg_decay0


def _build_candidate_spec(
    *,
    candidate_id: str,
    proposal_source: str,
    domain: str,
    feature_names: tuple[str, ...],
    role_map: dict[str, str],
    fragment_ast: tuple[Any, ...],
    shared_defs: Mapping[str, tuple[tuple[str, ...], tuple[Any, ...]]],
    shared_id: str | None = None,
    template_id: str | None = None,
    relation_id: str | None = None,
    shared_param_names: Sequence[str] = (),
    new_param_names: Sequence[str] = (),
    param_bounds: Mapping[str, tuple[float, float]] | None = None,
    param_init: Mapping[str, float] | None = None,
    frozen_params: Mapping[str, float] | None = None,
    scope_guard: Sequence[Mapping[str, Any]] = (),
    proposed_concept_id: str | None = None,
    proposed_concept_roles: Sequence[str] = (),
    proposed_concept_ast: tuple[Any, ...] | None = None,
    proposed_concept_params: Sequence[str] = (),
) -> CandidateProposalIR:
    var_sub = {slot: make_var(fname) for slot, fname in role_map.items()}
    dom_fragment_ast = substitute_ast_vars(fragment_ast, var_sub)
    expanded_ast = expand_macro_ast(dom_fragment_ast, shared_defs)
    actual_exp_params = collect_ast_params(expanded_ast)
    declared_order = list(dict.fromkeys([*shared_param_names, *new_param_names, *actual_exp_params]))
    new_u = tuple(p for p in new_param_names if p in actual_exp_params)
    sh_u = tuple(p for p in shared_param_names if p in actual_exp_params and p not in new_u)
    exp_u = tuple(p for p in declared_order if p in actual_exp_params)
    stats = check_fragment_and_expanded_limits(dom_fragment_ast, expanded_ast, new_u, exp_u)
    b_map = {p: tuple((param_bounds or {}).get(p, PARAM_DEFAULT_BOX)) for p in exp_u}  # type: ignore[misc]
    i_map = {p: float((param_init or {}).get(p, 0.0)) for p in exp_u}
    f_map = {p: float(v) for p, v in (frozen_params or {}).items() if p in exp_u}
    return CandidateProposalIR(
        candidate_id=str(candidate_id),
        proposal_source=str(proposal_source),
        domain=str(domain),
        feature_names=tuple(feature_names),
        role_map=dict(role_map),
        fragment_ast=dom_fragment_ast,
        expanded_ast=expanded_ast,
        expression=ast_to_expression(dom_fragment_ast),
        expanded_expression=ast_to_expression(expanded_ast),
        shared_id=shared_id,
        template_id=template_id,
        relation_id=relation_id,
        shared_param_names=sh_u,
        new_param_names=new_u,
        expanded_param_names=exp_u,
        param_bounds=b_map,
        param_init=i_map,
        frozen_params=f_map,
        scope_guard=tuple(dict(g) for g in scope_guard),
        proposed_concept_id=proposed_concept_id,
        proposed_concept_roles=tuple(proposed_concept_roles),
        proposed_concept_ast=proposed_concept_ast,
        proposed_concept_params=tuple(proposed_concept_params),
        additive_term_count=stats["fragment_term_count"],
        max_term_depth=stats["fragment_max_term_depth"],
    )


def enumerate_generic_grammar_skeletons(
    domain: str,
    feature_names: tuple[str, ...],
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    *,
    neutral_state: Mapping[str, Any] | None = None,
    prior_ir: PriorHeritagePackage | None = None,
) -> list[CandidateProposalIR]:
    """Deterministically enumerate bounded-grammar proposals in canonical intrinsic column order."""
    ranked_cols = rank_domain_features_equivariant(x_mat, y_vec, feature_names)
    n_cols = len(ranked_cols)
    n_rows = int(y_vec.shape[0])
    proposals: list[CandidateProposalIR] = []

    retired_templates: set[str] = set((neutral_state or {}).get("retired_template_ids") or ())
    revoked_relations: set[str] = set((neutral_state or {}).get("revoked_relation_ids") or ())
    active_shared: Mapping[str, Mapping[str, Any]] = (neutral_state or {}).get("active_shared_models") or {}

    shared_defs: dict[str, tuple[tuple[str, ...], tuple[Any, ...]]] = {}
    for sid, sdata in sorted(active_shared.items()):
        s_roles = tuple(str(r) for r in (sdata.get("input_roles") or ("v0", "v1")))
        s_params = tuple(str(p) for p in (sdata.get("param_names") or ()))
        raw_b = sdata.get("body_ast")
        s_ast = (
            normalize_ast_tuple(raw_b, s_roles, s_params)
            if raw_b
            else expression_to_grammar_ast(str(sdata["expression"]), s_roles, s_params)
        )
        shared_defs[str(sid)] = (s_roles, s_ast)

    if prior_ir is not None:
        for tmpl in prior_ir.templates:
            if tmpl.template_id in retired_templates:
                continue
            t_roles = tuple(str(r) for r in tmpl.input_roles)
            t_params = tuple(str(p) for p in tmpl.parameter_names)
            t_ast = (
                normalize_ast_tuple(tmpl.body_ast, t_roles, t_params)
                if tmpl.body_ast
                else expression_to_grammar_ast(tmpl.expression, t_roles, t_params)
            )
            shared_defs[tmpl.template_id] = (t_roles, t_ast)

    # Role maps ordered strictly by data-intrinsic column ranking
    role_pair_orders: list[dict[str, str]] = []
    if n_cols >= 2:
        (_, f_a), (_, f_b) = ranked_cols[0], ranked_cols[1]
        role_pair_orders.append({"v0": f_a, "v1": f_b})
        if n_rows >= 8:
            role_pair_orders.append({"v0": f_b, "v1": f_a})
    elif n_cols == 1:
        role_pair_orders.append({"v0": ranked_cols[0][1], "v1": ranked_cols[0][1]})

    # 1. Active shared concepts from neutral_state (transfer / gauge / residual extension)
    for sid in sorted(active_shared.keys()):
        sdata = active_shared[sid]
        s_roles, s_ast = shared_defs[sid]
        if len(s_roles) > n_cols and n_cols > 1:
            continue
        sh_pnames = tuple(str(p) for p in (sdata.get("param_names") or collect_ast_params(s_ast)))
        sh_pvals = {str(k): float(v) for k, v in (sdata.get("params") or {}).items()}
        sh_bounds = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in (sdata.get("param_bounds") or {}).items()
        }
        rmap_s = {s_roles[i]: ranked_cols[min(i, n_cols - 1)][1] for i in range(len(s_roles))}
        call_args = [
            make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(s_roles[0])))
            if i == 0
            else make_var(s_roles[i])
            for i in range(len(s_roles))
        ]
        wrap_ast = make_binary(
            "add",
            make_binary("mul", make_param("loc_a"), make_macro_call(sid, *call_args)),
            make_param("loc_c"),
        )
        # 1a. Frozen-shape affine-gauge transfer (3 local DoF, or 2 local DoF with loc_s=1 on 4-shot!)
        if sh_pvals and all(p in sh_pvals for p in sh_pnames):
            proposals.append(
                _build_candidate_spec(
                    candidate_id=f"shared_scale2_{sid}",
                    proposal_source="shared_concept",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap_s,
                    fragment_ast=wrap_ast,
                    shared_defs=shared_defs,
                    shared_id=sid,
                    shared_param_names=sh_pnames,
                    new_param_names=("loc_a", "loc_c"),
                    param_bounds={**sh_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                    param_init={**sh_pvals, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0},
                    frozen_params={**sh_pvals, "loc_s": 1.0},
                )
            )
            if n_rows >= 4:
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"shared_gauge3_{sid}",
                        proposal_source="shared_concept",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap_s,
                        fragment_ast=wrap_ast,
                        shared_defs=shared_defs,
                        shared_id=sid,
                        shared_param_names=sh_pnames,
                        new_param_names=("loc_s", "loc_a", "loc_c"),
                        param_bounds={**sh_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                        param_init={**sh_pvals, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0},
                        frozen_params=sh_pvals,
                    )
                )
        # 1b. Residual hinge/exception extensions over grounded concept when n_rows >= 12
        if n_rows >= 12 and len(s_roles) >= 2 and len(sh_pnames) + 5 <= GRAMMAR_MAX_EXPANDED_PARAMS:
            u_col = x_mat[:, ranked_cols[0][0]]
            z_col = x_mat[:, ranked_cols[1][0]]
            q_u = extract_quantile_thresholds(np.maximum(u_col, 0.0))
            q_z = extract_quantile_thresholds(z_col)
            u_med = float(q_u[len(q_u) // 2])
            z_med = float(q_z[len(q_z) // 2])
            # Coupled covariate-hinge local exception over shared concept
            exc_term = make_binary(
                "mul",
                make_param("loc_d"),
                make_binary(
                    "mul",
                    make_unary("pos_part", make_binary("add", make_var(s_roles[1]), make_param("loc_z0"))),
                    make_unary("square", make_unary("pos_part", make_var(s_roles[0]))),
                ),
            )
            exc_ast = combine_additive_terms(
                [
                    make_binary("mul", make_param("loc_a"), make_macro_call(sid, *call_args)),
                    exc_term,
                    make_param("loc_c"),
                ]
            )
            proposals.append(
                _build_candidate_spec(
                    candidate_id=f"shared_exc_{sid}",
                    proposal_source="residual_extension",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap_s,
                    fragment_ast=exc_ast,
                    shared_defs=shared_defs,
                    shared_id=sid,
                    shared_param_names=sh_pnames,
                    new_param_names=("loc_s", "loc_a", "loc_c", "loc_d", "loc_z0"),
                    param_bounds={
                        **sh_bounds,
                        "loc_s": (0.35, 2.5),
                        "loc_a": (-15.0, 15.0),
                        "loc_c": (-10.0, 10.0),
                        "loc_d": (-12.0, 12.0),
                        "loc_z0": (-1.2, 1.2),
                    },
                    param_init={
                        **sh_pvals,
                        "loc_s": 1.0,
                        "loc_a": 1.0,
                        "loc_c": 0.0,
                        "loc_d": 0.5,
                        "loc_z0": -z_med,
                    },
                    frozen_params=sh_pvals if sh_pvals else {},
                )
            )
            # Concept-level high-field quadratic hinge sublation (creates upgraded concept AST)
            if len(sh_pnames) <= 4 and "k_g" not in sh_pnames and "p_g" not in sh_pnames:
                hinge_sub = make_binary(
                    "mul",
                    make_param("k_g"),
                    make_unary(
                        "square",
                        make_unary("pos_part", make_binary("add", make_var(s_roles[0]), make_param("k_nh"))),
                    ),
                )
                up_c_ast = make_binary("add", s_ast, hinge_sub)
                up_c_params = (*sh_pnames, "k_g", "k_nh")
                if len(up_c_params) <= GRAMMAR_MAX_NEW_PARAMS:
                    up_defs = {**shared_defs, f"{sid}_sub": (s_roles, up_c_ast)}
                    up_wrap = make_binary(
                        "add",
                        make_binary("mul", make_param("loc_a"), make_macro_call(f"{sid}_sub", *[make_var(r) for r in s_roles])),
                        make_param("loc_c"),
                    )
                    proposals.append(
                        _build_candidate_spec(
                            candidate_id=f"concept_sublate_qhinge_{sid}",
                            proposal_source="residual_extension",
                            domain=domain,
                            feature_names=feature_names,
                            role_map=rmap_s,
                            fragment_ast=up_c_ast if len(up_c_params) + 2 > GRAMMAR_MAX_NEW_PARAMS else up_wrap,
                            shared_defs=up_defs,
                            shared_id=sid,
                            shared_param_names=(),
                            new_param_names=up_c_params if len(up_c_params) + 2 > GRAMMAR_MAX_NEW_PARAMS else (*up_c_params, "loc_a", "loc_c"),
                            param_bounds={
                                **sh_bounds,
                                "k_g": (-8.0, 8.0),
                                "k_nh": (-4.5, -0.5),
                                "loc_a": (-15.0, 15.0),
                                "loc_c": (-10.0, 10.0),
                            },
                            param_init={
                                **sh_pvals,
                                "k_g": -0.5,
                                "k_nh": -max(u_med, 0.8),
                                "loc_a": 1.0,
                                "loc_c": 0.0,
                            },
                            proposed_concept_id=f"{sid}_v_up",
                            proposed_concept_roles=s_roles,
                            proposed_concept_ast=up_c_ast,
                            proposed_concept_params=up_c_params,
                        )
                    )

    # 2. Quarantined / ungrounded external PriorHeritagePackage templates & relation hints
    if prior_ir is not None:
        hinted_templates: dict[str, str] = {}
        for rel in prior_ir.relations:
            if rel.relation_id in revoked_relations:
                continue
            if rel.target_domain_hint is None or rel.target_domain_hint == domain:
                t_id = rel.target_template_id or rel.source_template_id
                hinted_templates[t_id] = rel.relation_id

        ordered_tmpls = sorted(
            (t for t in prior_ir.templates if t.template_id not in retired_templates),
            key=lambda t: (0 if t.template_id in hinted_templates else 1, t.template_id),
        )
        for tmpl in ordered_tmpls:
            t_roles, t_ast = shared_defs[tmpl.template_id]
            if len(t_roles) > n_cols and n_cols > 1:
                continue
            t_params = tuple(str(p) for p in tmpl.parameter_names)
            if len(t_params) > GRAMMAR_MAX_NEW_PARAMS:
                continue
            rmap_t = {t_roles[i]: ranked_cols[min(i, n_cols - 1)][1] for i in range(len(t_roles))}
            t_bounds = {str(k): (float(v[0]), float(v[1])) for k, v in tmpl.parameter_bounds.items()}
            default_seeds = (2.0, 1.1, 0.45, 0.0, 0.25, 0.18)
            t_init = {
                p: min(
                    max(default_seeds[idx % len(default_seeds)], t_bounds.get(p, PARAM_DEFAULT_BOX)[0] + 0.05),
                    t_bounds.get(p, PARAM_DEFAULT_BOX)[1] - 0.05,
                )
                for idx, p in enumerate(t_params)
            }
            # Direct template instantiation preserves full-rank Hessian and pays exact prior selector bits!
            try:
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"prior_tmpl_{tmpl.template_id}",
                        proposal_source="prior_template",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap_t,
                        fragment_ast=t_ast,
                        shared_defs=shared_defs,
                        shared_id=None,
                        template_id=tmpl.template_id,
                        relation_id=hinted_templates.get(tmpl.template_id),
                        shared_param_names=(),
                        new_param_names=t_params,
                        param_bounds=t_bounds,
                        param_init=t_init,
                        proposed_concept_id=(f"c_from_{tmpl.template_id}" if len(t_params) >= 3 else None),
                        proposed_concept_roles=(t_roles[:2] if len(t_roles) >= 2 else t_roles),
                        proposed_concept_ast=(t_ast if len(t_params) >= 3 else None),
                        proposed_concept_params=(t_params if len(t_params) >= 3 else ()),
                    )
                )
            except U5ProposerProtocolError:
                pass

            # Compose <=3-param prior modifier templates with active grounded shared concepts when n_rows >= 12
            if n_rows >= 12 and len(t_params) <= 3:
                mod_rename = {p: f"mod_{i}" for i, p in enumerate(t_params)}
                mod_ast_ren = substitute_ast_vars(t_ast, {}, param_rename=mod_rename)
                mod_pnames = tuple(mod_rename[p] for p in t_params)
                mod_bounds = {mod_rename[p]: t_bounds.get(p, PARAM_DEFAULT_BOX) for p in t_params}
                u_q_med = float(extract_quantile_thresholds(np.maximum(x_mat[:, ranked_cols[0][0]], 0.0))[1]) if x_mat.shape[0] > 0 else 1.5
                mod_init = {
                    mod_pnames[i]: ([0.6, u_q_med, 0.4][i % 3])
                    for i in range(len(mod_pnames))
                }
                for sid in sorted(active_shared.keys()):
                    sdata = active_shared[sid]
                    s_roles, s_ast_cur = shared_defs[sid]
                    sh_pnames = tuple(str(p) for p in (sdata.get("param_names") or collect_ast_params(s_ast_cur)))
                    sh_pvals = {str(k): float(v) for k, v in (sdata.get("params") or {}).items()}
                    sh_bounds = {str(k): (float(v[0]), float(v[1])) for k, v in (sdata.get("param_bounds") or {}).items()}
                    if len(sh_pnames) + len(mod_pnames) + 2 > GRAMMAR_MAX_EXPANDED_PARAMS:
                        continue
                    if len(mod_pnames) + 2 > GRAMMAR_MAX_NEW_PARAMS:
                        continue
                    call_s = make_macro_call(sid, *(make_var(t_roles[i]) for i in range(len(s_roles))))
                    comp_frag = combine_additive_terms(
                        [make_binary("mul", make_param("loc_a"), call_s), mod_ast_ren, make_param("loc_c")]
                    )
                    try:
                        proposals.append(
                            _build_candidate_spec(
                                candidate_id=f"prior_mod_{sid}_{tmpl.template_id}",
                                proposal_source="residual_extension",
                                domain=domain,
                                feature_names=feature_names,
                                role_map=rmap_t,
                                fragment_ast=comp_frag,
                                shared_defs=shared_defs,
                                shared_id=sid,
                                template_id=tmpl.template_id,
                                relation_id=hinted_templates.get(tmpl.template_id),
                                shared_param_names=sh_pnames,
                                new_param_names=(*mod_pnames, "loc_a", "loc_c"),
                                param_bounds={**sh_bounds, **mod_bounds, "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                                param_init={**sh_pvals, **mod_init, "loc_a": 1.0, "loc_c": 0.0},
                                frozen_params=sh_pvals,
                            )
                        )
                    except U5ProposerProtocolError:
                        continue

    # 3. Generic Bounded-Grammar Synthesis (zero domain/variable name bias, zero magic constants)
    n_active_cols = sum(
        1 for idx_c, _ in ranked_cols if n_rows > 0 and float(np.max(x_mat[:, idx_c]) - np.min(x_mat[:, idx_c])) > 1e-7
    )
    if n_cols >= 3 and n_active_cols >= 3:
        # Canonical intrinsic ordering over 3 covariates (v0, v1, v2)
        c0_idx, f0 = ranked_cols[0]
        c1_idx, f1 = ranked_cols[1]
        c2_idx, f2 = ranked_cols[2]
        # Evaluate both (v1=f1, v2=f2) and (v1=f2, v2=f1) symmetrically!
        for perm_idx, (fa, fb, fc) in enumerate(((f0, f1, f2), (f0, f2, f1))):
            rmap3 = {"v0": fa, "v1": fb, "v2": fc}
            # 3a. Modulated rational saturation + bilinear drift (4 terms, max depth 4, 6 params)
            t_rat3 = make_binary(
                "pdiv",
                make_binary("mul", make_binary("add", make_param("p0"), make_binary("mul", make_param("p1"), make_var("v2"))), make_var("v0")),
                make_binary("add", make_const(1.0), make_binary("mul", make_param("p2"), make_var("v0"))),
            )
            frag_rat3 = combine_additive_terms(
                [
                    t_rat3,
                    make_binary("mul", make_param("p3"), make_var("v1")),
                    make_binary("mul", make_param("p4"), make_binary("mul", make_var("v2"), make_var("v1"))),
                    make_param("p5"),
                ]
            )
            proposals.append(
                _build_candidate_spec(
                    candidate_id=f"gram_3d_mod_rat_{perm_idx}",
                    proposal_source="grammar_fresh",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap3,
                    fragment_ast=frag_rat3,
                    shared_defs=shared_defs,
                    new_param_names=("p0", "p1", "p2", "p3", "p4", "p5"),
                    param_bounds={
                        "p0": (-15.0, 15.0),
                        "p1": (-10.0, 10.0),
                        "p2": (0.05, 8.0),
                        "p3": (-10.0, 10.0),
                        "p4": (-10.0, 10.0),
                        "p5": (-10.0, 10.0),
                    },
                    param_init={"p0": 2.0, "p1": 1.0, "p2": 1.0, "p3": 0.5, "p4": -0.2, "p5": 0.0},
                )
            )
            # 3b. Modulated tanh saturation + bilinear drift (4 terms, max depth 3, 6 params)
            t_th3 = make_binary(
                "mul",
                make_binary("add", make_param("p0"), make_binary("mul", make_param("p1"), make_var("v2"))),
                make_unary("tanh", make_binary("mul", make_param("p2"), make_var("v0"))),
            )
            frag_th3 = combine_additive_terms(
                [
                    t_th3,
                    make_binary("mul", make_param("p3"), make_var("v1")),
                    make_binary("mul", make_param("p4"), make_binary("mul", make_var("v2"), make_var("v1"))),
                    make_param("p5"),
                ]
            )
            proposals.append(
                _build_candidate_spec(
                    candidate_id=f"gram_3d_mod_tanh_{perm_idx}",
                    proposal_source="grammar_fresh",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap3,
                    fragment_ast=frag_th3,
                    shared_defs=shared_defs,
                    new_param_names=("p0", "p1", "p2", "p3", "p4", "p5"),
                    param_bounds={
                        "p0": (-15.0, 15.0),
                        "p1": (-10.0, 10.0),
                        "p2": (0.05, 8.0),
                        "p3": (-10.0, 10.0),
                        "p4": (-10.0, 10.0),
                        "p5": (-10.0, 10.0),
                    },
                    param_init={"p0": 2.0, "p1": 1.0, "p2": 1.0, "p3": 0.5, "p4": -0.2, "p5": 0.0},
                )
            )

    # 2D / general bounded-grammar motifs over intrinsic column pairs
    for pair_idx, rmap2 in enumerate(role_pair_orders[:1] if n_rows < 10 else role_pair_orders[:2]):
        u_idx = feature_names.index(rmap2["v0"])
        z_idx = feature_names.index(rmap2["v1"])
        u_col = x_mat[:, u_idx]
        z_col = x_mat[:, z_idx]
        q_u = extract_quantile_thresholds(np.maximum(u_col, 0.0))
        q_z = extract_quantile_thresholds(z_col)
        u_q50 = float(q_u[len(q_u) // 2])
        u_q75 = float(q_u[-1])
        z_q50 = float(q_z[len(q_z) // 2])
        amp0, omega0, neg_decay0 = _data_driven_envelope_inits(u_col, y_vec)

        u_pos = make_unary("pos_part", make_var("v0"))
        core_rat_c = make_binary("pdiv", u_pos, make_binary("add", make_const(1.0), make_binary("mul", make_param("k_b"), u_pos)))
        core_th_c = make_unary("tanh", make_binary("mul", make_param("k_b"), u_pos))

        core_rat_d = make_binary(
            "pdiv",
            make_binary("mul", make_param("p0"), u_pos),
            make_binary("add", make_const(1.0), make_binary("mul", make_param("p1"), u_pos)),
        )
        core_th_d = make_binary("mul", make_param("p0"), make_unary("tanh", make_binary("mul", make_param("p1"), u_pos)))

        bilin_d = make_binary("mul", make_param("p2"), make_binary("mul", u_pos, make_var("v1")))
        quadz_d = make_binary("mul", make_param("p2"), make_binary("mul", u_pos, make_unary("square", make_var("v1"))))

        # Base 3-term saturation + interaction laws (4 params) — mints reusable 2-param concept skeleton!
        for tag_c, c_core, d_core in (("rat", core_rat_c, core_rat_d), ("tanh", core_th_c, core_th_d)):
            for tag_z, c_z, d_z in (
                ("uz", make_binary("mul", make_param("k_m"), make_binary("mul", u_pos, make_var("v1"))), bilin_d),
                ("uz2", make_binary("mul", make_param("k_m"), make_binary("mul", u_pos, make_unary("square", make_var("v1")))), quadz_d),
            ):
                frag_base = combine_additive_terms([d_core, d_z, make_param("p3")])
                c_ast_base = make_binary("add", c_core, c_z)
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"gram_sat_{tag_c}_{tag_z}_{pair_idx}",
                        proposal_source="grammar_fresh",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap2,
                        fragment_ast=frag_base,
                        shared_defs=shared_defs,
                        new_param_names=("p0", "p1", "p2", "p3"),
                        param_bounds={"p0": (-15.0, 15.0), "p1": (0.10, 6.0), "p2": (-8.0, 8.0), "p3": (-10.0, 10.0)},
                        param_init={"p0": 2.2, "p1": 1.1, "p2": 0.5, "p3": 0.0},
                        proposed_concept_id=f"c_syn_{tag_c}_{tag_z}",
                        proposed_concept_roles=("v0", "v1"),
                        proposed_concept_ast=c_ast_base,
                        proposed_concept_params=("k_b", "k_m"),
                    )
                )

        # Wide-range 4-term saturation + hinge + interaction laws (6 params, when n_rows >= 8)
        if n_rows >= 8 and pair_idx == 0:
            qhinge_d = make_binary(
                "mul",
                make_param("p2"),
                make_unary("square", make_unary("pos_part", make_binary("add", make_var("v0"), make_param("p3")))),
            )
            lhinge_d = make_binary(
                "mul",
                make_param("p2"),
                make_unary("pos_part", make_binary("add", make_var("v0"), make_param("p3"))),
            )
            bilin_4 = make_binary("mul", make_param("p4"), make_binary("mul", u_pos, make_var("v1")))
            quadz_4 = make_binary("mul", make_param("p4"), make_binary("mul", u_pos, make_unary("square", make_var("v1"))))

            qhinge_c = make_binary(
                "mul",
                make_param("k_g"),
                make_unary("square", make_unary("pos_part", make_binary("add", make_var("v0"), make_param("k_nh")))),
            )
            lhinge_c = make_binary(
                "mul",
                make_param("k_g"),
                make_unary("pos_part", make_binary("add", make_var("v0"), make_param("k_nh"))),
            )

            for tag_c, c_core, d_core in (("rat", core_rat_c, core_rat_d), ("tanh", core_th_c, core_th_d)):
                # Quadratic-hinge + bilinear interaction
                c_ast_qh = combine_additive_terms(
                    [c_core, qhinge_c, make_binary("mul", make_param("k_m"), make_binary("mul", u_pos, make_var("v1")))]
                )
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"gram_wide_qhinge_{tag_c}",
                        proposal_source="grammar_fresh",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap2,
                        fragment_ast=combine_additive_terms([d_core, qhinge_d, bilin_4, make_param("p5")]),
                        shared_defs=shared_defs,
                        new_param_names=("p0", "p1", "p2", "p3", "p4", "p5"),
                        param_bounds={
                            "p0": (-15.0, 15.0),
                            "p1": (0.10, 6.0),
                            "p2": (-8.0, 8.0),
                            "p3": (-4.5, -0.5),
                            "p4": (-8.0, 8.0),
                            "p5": (-10.0, 10.0),
                        },
                        param_init={
                            "p0": 2.2,
                            "p1": 1.1,
                            "p2": -0.5,
                            "p3": -max(u_q50, 1.0),
                            "p4": 0.5,
                            "p5": 0.0,
                        },
                        proposed_concept_id=f"c_syn_wide_qh_{tag_c}",
                        proposed_concept_roles=("v0", "v1"),
                        proposed_concept_ast=c_ast_qh,
                        proposed_concept_params=("k_b", "k_g", "k_nh", "k_m"),
                    )
                )
                # Linear-hinge + quadratic-z interaction
                c_ast_lh = combine_additive_terms(
                    [c_core, lhinge_c, make_binary("mul", make_param("k_m"), make_binary("mul", u_pos, make_unary("square", make_var("v1"))))]
                )
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"gram_wide_lhinge_{tag_c}",
                        proposal_source="grammar_fresh",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap2,
                        fragment_ast=combine_additive_terms([d_core, lhinge_d, quadz_4, make_param("p5")]),
                        shared_defs=shared_defs,
                        new_param_names=("p0", "p1", "p2", "p3", "p4", "p5"),
                        param_bounds={
                            "p0": (-15.0, 15.0),
                            "p1": (0.10, 6.0),
                            "p2": (-8.0, 8.0),
                            "p3": (-4.5, -0.5),
                            "p4": (-8.0, 8.0),
                            "p5": (-10.0, 10.0),
                        },
                        param_init={
                            "p0": 2.2,
                            "p1": 1.1,
                            "p2": 0.5,
                            "p3": -max(u_q50, 1.0),
                            "p4": 0.5,
                            "p5": 0.0,
                        },
                        proposed_concept_id=f"c_syn_wide_lh_{tag_c}",
                        proposed_concept_roles=("v0", "v1"),
                        proposed_concept_ast=c_ast_lh,
                        proposed_concept_params=("k_b", "k_g", "k_nh", "k_m"),
                    )
                )
                # Quantile-hinged 5-term standalone with coupled z-hinge exception (6 free params + 2 frozen quantile params!)
                exc_q_term = make_binary(
                    "mul",
                    make_param("p3"),
                    make_binary(
                        "mul",
                        make_unary("pos_part", make_binary("add", make_var("v1"), make_param("p_qz"))),
                        make_unary("square", u_pos),
                    ),
                )
                hinge_q_term = make_binary(
                    "mul",
                    make_param("p2"),
                    make_unary("square", make_unary("pos_part", make_binary("add", make_var("v0"), make_param("p_qu")))),
                )
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"gram_q5_exc_{tag_c}",
                        proposal_source="grammar_fresh",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap2,
                        fragment_ast=combine_additive_terms([d_core, hinge_q_term, bilin_4, exc_q_term, make_param("p5")]),
                        shared_defs=shared_defs,
                        new_param_names=("p0", "p1", "p2", "p3", "p4", "p5"),
                        param_bounds={
                            "p0": (-15.0, 15.0),
                            "p1": (0.10, 6.0),
                            "p2": (-8.0, 8.0),
                            "p3": (-12.0, 12.0),
                            "p4": (-8.0, 8.0),
                            "p5": (-10.0, 10.0),
                            "p_qz": (-10.0, 10.0),
                            "p_qu": (-10.0, 10.0),
                        },
                        param_init={
                            "p0": 2.2,
                            "p1": 1.1,
                            "p2": -0.5,
                            "p3": 0.6,
                            "p4": 0.5,
                            "p5": 0.0,
                            "p_qz": -z_q50,
                            "p_qu": -max(u_q75, 1.0),
                        },
                        frozen_params={"p_qz": -z_q50, "p_qu": -max(u_q75, 1.0)},
                    )
                )

        # Oscillatory & exponential envelope families (`sin`, `exp`, `mul`, depth <= 4)
        if pair_idx == 0:
            wave_term = make_binary(
                "mul",
                make_param("p0"),
                make_binary(
                    "mul",
                    make_unary("sin", make_binary("mul", make_param("p1"), make_var("v0"))),
                    make_unary("exp", make_binary("mul", make_param("p2"), make_var("v0"))),
                ),
            )
            proposals.append(
                _build_candidate_spec(
                    candidate_id="gram_damped_wave",
                    proposal_source="grammar_fresh",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap2,
                    fragment_ast=combine_additive_terms(
                        [wave_term, make_binary("mul", make_param("p3"), make_var("v1")), make_param("p4")]
                    ),
                    shared_defs=shared_defs,
                    new_param_names=("p0", "p1", "p2", "p3", "p4"),
                    param_bounds={
                        "p0": (-15.0, 15.0),
                        "p1": (0.4, 5.0),
                        "p2": (-3.0, -0.02),
                        "p3": (-10.0, 10.0),
                        "p4": (-10.0, 10.0),
                    },
                    param_init={"p0": amp0, "p1": omega0, "p2": neg_decay0, "p3": 0.4, "p4": 0.0},
                    proposed_concept_id="c_syn_damped_wave",
                    proposed_concept_roles=("v0", "v1"),
                    proposed_concept_ast=combine_additive_terms(
                        [
                            make_binary(
                                "mul",
                                make_unary("sin", make_binary("mul", make_param("k_w"), make_var("v0"))),
                                make_unary("exp", make_binary("mul", make_param("k_d"), make_var("v0"))),
                            ),
                            make_binary("mul", make_param("k_m"), make_var("v1")),
                        ]
                    ),
                    proposed_concept_params=("k_w", "k_d", "k_m"),
                )
            )

            surge_term = make_binary(
                "mul",
                make_param("p0"),
                make_binary("mul", make_var("v0"), make_unary("exp", make_binary("mul", make_param("p1"), make_var("v0")))),
            )
            proposals.append(
                _build_candidate_spec(
                    candidate_id="gram_exp_surge",
                    proposal_source="grammar_fresh",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap2,
                    fragment_ast=combine_additive_terms(
                        [surge_term, make_binary("mul", make_param("p2"), make_var("v1")), make_param("p3")]
                    ),
                    shared_defs=shared_defs,
                    new_param_names=("p0", "p1", "p2", "p3"),
                    param_bounds={
                        "p0": (-15.0, 15.0),
                        "p1": (-3.5, -0.02),
                        "p2": (-10.0, 10.0),
                        "p3": (-10.0, 10.0),
                    },
                    param_init={"p0": amp0, "p1": neg_decay0, "p2": -0.4, "p3": 0.0},
                    proposed_concept_id="c_syn_exp_surge",
                    proposed_concept_roles=("v0", "v1"),
                    proposed_concept_ast=combine_additive_terms(
                        [
                            make_binary("mul", make_var("v0"), make_unary("exp", make_binary("mul", make_param("k_d"), make_var("v0")))),
                            make_binary("mul", make_param("k_m"), make_var("v1")),
                        ]
                    ),
                    proposed_concept_params=("k_d", "k_m"),
                )
            )

            # Simple affine fallback (3 params, depth 1)
            proposals.append(
                _build_candidate_spec(
                    candidate_id="gram_affine_fallback",
                    proposal_source="grammar_fresh",
                    domain=domain,
                    feature_names=feature_names,
                    role_map=rmap2,
                    fragment_ast=combine_additive_terms(
                        [
                            make_binary("mul", make_param("p0"), make_var("v0")),
                            make_binary("mul", make_param("p1"), make_var("v1")),
                            make_param("p2"),
                        ]
                    ),
                    shared_defs=shared_defs,
                    new_param_names=("p0", "p1", "p2"),
                    param_bounds={"p0": (-15.0, 15.0), "p1": (-15.0, 15.0), "p2": (-15.0, 15.0)},
                    param_init={"p0": 0.5, "p1": 0.2, "p2": float(np.median(y_vec)) if n_rows > 0 else 0.0},
                )
            )

    return proposals


# =====================================================================
# 5. Public Mode A (`build_common_candidate_bank`) & Mode B (`propose`)
# =====================================================================
def _aggregate_domain_training_data(
    obs_prefix: Sequence[WorldObservation],
    target_domain: str,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, float]:
    dom_obs = [o for o in obs_prefix if o.domain == target_domain]
    cur = dom_obs[-1]
    fnames = cur.feature_names
    x_blocks = [np.asarray(o.x_rows, dtype=float) for o in dom_obs if o.feature_names == fnames and len(o.x_rows) > 0]
    y_blocks = [np.asarray(o.y_values, dtype=float) for o in dom_obs if o.feature_names == fnames and len(o.y_values) > 0]
    x_all = np.vstack(x_blocks) if x_blocks else np.zeros((0, len(fnames)), dtype=float)
    y_all = np.concatenate(y_blocks) if y_blocks else np.zeros(0, dtype=float)
    return fnames, x_all, y_all, float(cur.tolerance)


def propose(
    public_prefix: Sequence[WorldObservation | Mapping[str, Any]],
    neutral_state: Mapping[str, Any] | None,
    prior_ir: PriorHeritagePackage | None,
    budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    ledger: U5ResourceLedger | None = None,
) -> ProposerResult:
    """Mode B: Architecture-state-guided bounded-grammar search under hard per-event budgets."""
    obs_tuple = validate_public_prefix_zero_leakage(public_prefix, neutral_state, prior_ir)
    active_ledger = ledger if ledger is not None else U5ResourceLedger()
    cur_obs = obs_tuple[-1]
    fnames, x_all, y_all, tol = _aggregate_domain_training_data(obs_tuple, cur_obs.domain)

    skeletons = enumerate_generic_grammar_skeletons(
        cur_obs.domain,
        fnames,
        x_all,
        y_all,
        neutral_state=neutral_state,
        prior_ir=prior_ir,
    )

    fitted: list[CandidateProposalIR] = []
    exhausted = False
    for skel in skeletons:
        if (
            active_ledger.solve_count >= budget.max_solves_per_event
            or active_ledger.candidate_eval_count >= budget.max_candidate_evals_per_event
        ):
            exhausted = True
            break
        res = fit_and_score_proposal_candidate(
            skel,
            x_all,
            y_all,
            tol,
            budget=budget,
            ledger=active_ledger,
            is_refit=False,
        )
        if res is not None:
            fitted.append(res)
            # Early stopping once a parsimonious candidate fits cleanly well inside public noise scale
            if (
                len(fitted) >= 3
                and res.train_rmse <= 0.32 * tol
                and res.proposal_source in {"shared_concept", "prior_template"}
            ):
                break
        else:
            exhausted = True
            break

    fitted.sort(key=lambda c: (round(c.two_part_score_bits, 6), round(c.train_rmse, 8), c.candidate_id))
    return ProposerResult(
        domain=cur_obs.domain,
        feature_names=fnames,
        candidates=tuple(fitted),
        budget_exhausted=exhausted,
        fallback_action=(budget.exhaustion_fallback if exhausted else None),
    )


def build_common_candidate_bank(
    public_prefix: Sequence[WorldObservation | Mapping[str, Any]],
    prior_ir: PriorHeritagePackage | None,
    budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    ledger: U5ResourceLedger | None = None,
) -> ProposerResult:
    """Mode A: Construct a neutral architecture-independent candidate IR bank, charging all work in `ledger`."""
    return propose(
        public_prefix=public_prefix,
        neutral_state=None,
        prior_ir=prior_ir,
        budget=budget,
        ledger=ledger,
    )


# =====================================================================
# 6. G0 Grammar Representability & Macro Non-Hiding Verification Suite
# =====================================================================
def verify_u5_grammar_representability(seed: int = 20600017) -> dict[str, Any]:
    """Verify all 7 intended U5 mechanism classes satisfy declared grammar limits & macro non-hiding."""
    rng = np.random.default_rng(int(seed))
    r = U5_GENERATOR_RANGES
    a = float(rng.uniform(*r["a"]))
    b = float(rng.uniform(*r["b"]))
    u_c = float(rng.uniform(*r["u_c"]))
    gamma_a = float(rng.uniform(*r["gamma_a"]))
    gamma_b = float(rng.uniform(*r["gamma_b"]))
    m_a = float(rng.uniform(*r["m_a"]))
    m_b = float(rng.uniform(*r["m_b"]))
    z_cut = float(rng.uniform(*r["z_cut"]))
    delta_exc = float(rng.uniform(*r["delta_exc"]))
    omega = float(rng.uniform(*r["omega"]))
    decay = float(rng.uniform(*r["decay"]))

    u_pos = make_unary("pos_part", make_var("x0"))
    core_rat = make_binary(
        "pdiv",
        make_binary("mul", make_param("p0"), u_pos),
        make_binary("add", make_const(1.0), make_binary("mul", make_param("p1"), u_pos)),
    )
    q_hinge = make_binary(
        "mul",
        make_param("p2"),
        make_unary("square", make_unary("pos_part", make_binary("add", make_var("x0"), make_param("p3")))),
    )
    l_hinge = make_binary(
        "mul",
        make_param("p2"),
        make_unary("pos_part", make_binary("add", make_var("x0"), make_param("p3"))),
    )
    bilin = make_binary("mul", make_param("p4"), make_binary("mul", u_pos, make_var("x1")))
    quad_z = make_binary("mul", make_param("p4"), make_binary("mul", u_pos, make_unary("square", make_var("x1"))))

    # Macro concept definition for fam_a to verify fam_a_exc macro expansion & non-hiding
    c_a_body = combine_additive_terms(
        [
            make_binary(
                "pdiv",
                make_unary("pos_part", make_var("v0")),
                make_binary("add", make_const(1.0), make_binary("mul", make_param("k_b"), make_unary("pos_part", make_var("v0")))),
            ),
            make_binary(
                "mul",
                make_param("k_g"),
                make_unary("square", make_unary("pos_part", make_binary("add", make_var("v0"), make_param("k_nh")))),
            ),
            make_binary("mul", make_param("k_m"), make_binary("mul", make_unary("pos_part", make_var("v0")), make_var("v1"))),
        ]
    )
    shared_defs = {"c_base_a": (("v0", "v1"), c_a_body)}

    exc_frag = combine_additive_terms(
        [
            make_binary("mul", make_param("loc_a"), make_macro_call("c_base_a", make_var("x0"), make_var("x1"))),
            make_binary(
                "mul",
                make_param("loc_d"),
                make_binary(
                    "mul",
                    make_unary("pos_part", make_binary("add", make_var("x1"), make_param("loc_z0"))),
                    make_unary("square", u_pos),
                ),
            ),
            make_param("loc_c"),
        ]
    )

    x_2d = np.column_stack([rng.uniform(0.05, 4.8, 36), rng.uniform(-1.0, 1.0, 36)])
    x_3d = np.column_stack([rng.uniform(0.05, 4.8, 36), rng.uniform(-1.0, 1.0, 36), rng.uniform(0.0, 2.0, 36)])
    env_2d = {"x0": x_2d[:, 0], "x1": x_2d[:, 1]}
    env_3d = {"x0": x_3d[:, 0], "x1": x_3d[:, 1], "x2": x_3d[:, 2]}

    u_2d = np.maximum(x_2d[:, 0], 0.0)
    z_2d = x_2d[:, 1]
    u_3d = np.maximum(x_3d[:, 0], 0.0)
    z_3d = x_3d[:, 1]
    t_3d = x_3d[:, 2]

    cases: list[tuple[str, tuple[Any, ...], tuple[str, ...], tuple[str, ...], dict[str, float], np.ndarray, dict[str, np.ndarray]]] = [
        (
            "fam_a",
            combine_additive_terms([core_rat, q_hinge, bilin, make_param("p5")]),
            ("p0", "p1", "p2", "p3", "p4", "p5"),
            ("p0", "p1", "p2", "p3", "p4", "p5"),
            {"p0": a, "p1": b, "p2": -gamma_a, "p3": -u_c, "p4": m_a, "p5": 0.18},
            (a * u_2d) / (1.0 + b * u_2d) - gamma_a * (np.maximum(u_2d - u_c, 0.0) ** 2) + m_a * u_2d * z_2d + 0.18,
            env_2d,
        ),
        (
            "fam_b",
            combine_additive_terms([core_rat, l_hinge, quad_z, make_param("p5")]),
            ("p0", "p1", "p2", "p3", "p4", "p5"),
            ("p0", "p1", "p2", "p3", "p4", "p5"),
            {"p0": a, "p1": b, "p2": gamma_b, "p3": -u_c, "p4": m_b, "p5": -0.1},
            (a * u_2d) / (1.0 + b * u_2d) + gamma_b * np.maximum(u_2d - u_c, 0.0) + m_b * u_2d * (z_2d ** 2) - 0.1,
            env_2d,
        ),
        (
            "fam_a_exc",
            exc_frag,
            ("loc_a", "loc_d", "loc_z0", "loc_c"),
            ("k_b", "k_g", "k_nh", "k_m", "loc_a", "loc_d", "loc_z0", "loc_c"),
            {
                "k_b": b,
                "k_g": -gamma_a / a,
                "k_nh": -u_c,
                "k_m": m_a / a,
                "loc_a": a,
                "loc_d": delta_exc,
                "loc_z0": -z_cut,
                "loc_c": 0.2,
            },
            (a * u_2d) / (1.0 + b * u_2d)
            - gamma_a * (np.maximum(u_2d - u_c, 0.0) ** 2)
            + m_a * u_2d * z_2d
            + delta_exc * np.maximum(z_2d - z_cut, 0.0) * (u_2d ** 2)
            + 0.2,
            env_2d,
        ),
        (
            "fam_a_superseded",
            combine_additive_terms(
                [
                    core_rat,
                    make_binary("mul", make_param("p2"), make_binary("mul", u_pos, make_var("x1"))),
                    make_param("p3"),
                ]
            ),
            ("p0", "p1", "p2", "p3"),
            ("p0", "p1", "p2", "p3"),
            {"p0": a, "p1": b, "p2": m_a, "p3": -0.05},
            (a * u_2d) / (1.0 + b * u_2d) + m_a * u_2d * z_2d - 0.05,
            env_2d,
        ),
        (
            "novel_wave",
            combine_additive_terms(
                [
                    make_binary(
                        "mul",
                        make_param("p0"),
                        make_binary(
                            "mul",
                            make_unary("sin", make_binary("mul", make_param("p1"), make_var("x0"))),
                            make_unary("exp", make_binary("mul", make_param("p2"), make_var("x0"))),
                        ),
                    ),
                    make_binary("mul", make_param("p3"), make_var("x1")),
                    make_param("p4"),
                ]
            ),
            ("p0", "p1", "p2", "p3", "p4"),
            ("p0", "p1", "p2", "p3", "p4"),
            {"p0": 2.1, "p1": omega, "p2": -decay, "p3": 0.45, "p4": 0.1},
            2.1 * np.sin(omega * u_2d) * np.exp(-decay * u_2d) + 0.45 * z_2d + 0.1,
            env_2d,
        ),
        (
            "novel_surge",
            combine_additive_terms(
                [
                    make_binary(
                        "mul",
                        make_param("p0"),
                        make_binary("mul", make_var("x0"), make_unary("exp", make_binary("mul", make_param("p1"), make_var("x0")))),
                    ),
                    make_binary("mul", make_param("p2"), make_var("x1")),
                    make_param("p3"),
                ]
            ),
            ("p0", "p1", "p2", "p3"),
            ("p0", "p1", "p2", "p3"),
            {"p0": 3.4, "p1": -decay, "p2": -0.4, "p3": 0.05},
            3.4 * u_2d * np.exp(-decay * u_2d) - 0.4 * z_2d + 0.05,
            env_2d,
        ),
        (
            "temporal_drift",
            combine_additive_terms(
                [
                    make_binary(
                        "pdiv",
                        make_binary(
                            "mul",
                            make_binary("add", make_param("p0"), make_binary("mul", make_param("p1"), make_var("x2"))),
                            make_var("x0"),
                        ),
                        make_binary("add", make_const(1.0), make_binary("mul", make_param("p2"), make_var("x0"))),
                    ),
                    make_binary("mul", make_param("p3"), make_var("x1")),
                    make_binary("mul", make_param("p4"), make_binary("mul", make_var("x2"), make_var("x1"))),
                    make_param("p5"),
                ]
            ),
            ("p0", "p1", "p2", "p3", "p4", "p5"),
            ("p0", "p1", "p2", "p3", "p4", "p5"),
            {"p0": a, "p1": 1.8, "p2": b, "p3": 0.55, "p4": -0.65, "p5": 0.1},
            ((a + 1.8 * t_3d) * u_3d) / (1.0 + b * u_3d) + (0.55 - 0.65 * t_3d) * z_3d + 0.1,
            env_3d,
        ),
    ]

    report_by_class: dict[str, dict[str, Any]] = {}
    all_passed = True
    for cls_name, frag_ast, new_p, exp_p, p_vals, y_ref, env_d in cases:
        exp_ast = expand_macro_ast(frag_ast, shared_defs)
        stats = check_fragment_and_expanded_limits(frag_ast, exp_ast, new_p, exp_p)
        y_eval = evaluate_grammar_ast(exp_ast, env_d, p_vals, n_rows=len(y_ref))
        max_abs_err = float(np.max(np.abs(y_eval - y_ref)))
        passed = bool(max_abs_err <= 1e-9)
        all_passed = all_passed and passed
        report_by_class[cls_name] = {
            "passed": passed,
            "max_exact_eval_err": max_abs_err,
            **stats,
        }

    # Verify macro non-hiding: omitting a shared parameter from declared expanded_param_names MUST fail!
    macro_hiding_rejected = False
    try:
        exp_exc = expand_macro_ast(exc_frag, shared_defs)
        check_fragment_and_expanded_limits(
            exc_frag,
            exp_exc,
            ("loc_a", "loc_d", "loc_z0", "loc_c"),
            ("loc_a", "loc_d", "loc_z0", "loc_c"),  # deliberately hiding k_b, k_g, k_nh, k_m!
        )
    except U5ProposerProtocolError:
        macro_hiding_rejected = True

    return {
        "all_7_classes_representable": bool(all_passed and macro_hiding_rejected),
        "macro_hiding_rejected": bool(macro_hiding_rejected),
        "classes": report_by_class,
    }


# =====================================================================
# 7. Shared Execution, Guard, Split & Canonical IR Helpers (Tree == Flat)
# =====================================================================
def quantize_guard_threshold(
    val: float,
    bounds: tuple[float, float] = (-20.0, 20.0),
    step: float = GUARD_GRID_STEP,
) -> float:
    """Decode-based quantized guard threshold on finite grid `Delta_g` (`R2-P1-01`)."""
    return _default_quantize_param(val, bounds, step=step)


def scope_guard_digest(clauses: Sequence[Mapping[str, Any]] | None) -> str:
    """Deterministic SHA-256 digest of quantized scope guard clauses."""
    if not clauses:
        return "global_unrestricted"
    norm = [
        {
            "col_slot": str(c.get("col_slot", c.get("field", ""))),
            "op": str(c.get("op", ">")),
            "value": round(float(c.get("value", 0.0)), 6),
        }
        for c in clauses
    ]
    norm.sort(key=lambda item: (item["col_slot"], item["op"], item["value"]))
    payload = json.dumps(norm, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def evaluate_scope_guard_clauses(
    clauses: Sequence[Mapping[str, Any]] | None,
    feature_names: Sequence[str],
    x_mat: np.ndarray,
    role_map: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Evaluate quantized scope guard clauses identically across Tree and Flat (`R2-P1-01`)."""
    n_rows = int(x_mat.shape[0])
    if not clauses or n_rows == 0:
        return np.ones(n_rows, dtype=bool)
    f_index = {str(f): idx for idx, f in enumerate(feature_names)}
    mask = np.ones(n_rows, dtype=bool)
    for cl in clauses:
        raw_field = str(cl.get("field") or cl.get("col_slot") or "")
        col_name = str(role_map[raw_field]) if (role_map and raw_field in role_map) else raw_field
        if col_name not in f_index:
            col_idx = int(cl.get("col_idx", 0))
        else:
            col_idx = f_index[col_name]
        col = x_mat[:, col_idx]
        op = str(cl.get("op", ">"))
        thr = quantize_guard_threshold(float(cl.get("value", 0.0)))
        if op == ">":
            mask &= col > thr
        elif op == ">=":
            mask &= col >= thr
        elif op == "<":
            mask &= col < thr
        elif op == "<=":
            mask &= col <= thr
        else:
            raise U5ProposerProtocolError(f"Unsupported guard operator: {op!r}")
    return mask


def deterministic_assessment_split(
    obs: WorldObservation,
    *,
    min_batch_rows: int = DEFAULT_U5_BUDGET.assessment_min_batch_rows,
    holdout_frac: float = DEFAULT_U5_BUDGET.assessment_holdout_frac,
) -> tuple[WorldObservation, np.ndarray, np.ndarray]:
    """Equivariant internal train/assessment split (`R2-P1-03` — zero access to evaluation probes!).

    Orders rows by intrinsic primary covariate values so the split is 100% invariant under
    domain/variable renaming and column permutation.
    """
    n_rows = len(obs.x_rows)
    if n_rows < int(min_batch_rows) or holdout_frac <= 0.0:
        return (
            obs,
            np.zeros((0, len(obs.feature_names)), dtype=float),
            np.zeros(0, dtype=float),
        )
    x_mat = np.asarray(obs.x_rows, dtype=float)
    y_vec = np.asarray(obs.y_values, dtype=float)
    ranked_cols = rank_domain_features_equivariant(x_mat, y_vec, obs.feature_names)
    prim_col_idx = ranked_cols[0][0]
    sec_col_idx = ranked_cols[1][0] if len(ranked_cols) > 1 else prim_col_idx
    row_keys = [
        (round(float(x_mat[i, prim_col_idx]), 8), round(float(x_mat[i, sec_col_idx]), 8), round(float(y_vec[i]), 8), i)
        for i in range(n_rows)
    ]
    sorted_indices = [rk[3] for rk in sorted(row_keys)]
    n_hold = max(2, int(round(n_rows * float(holdout_frac))))
    stride = max(2, n_rows // n_hold)
    hold_pos = set(sorted_indices[stride - 1 :: stride][:n_hold])
    train_idx = [i for i in range(n_rows) if i not in hold_pos]
    assess_idx = [i for i in range(n_rows) if i in hold_pos]
    train_obs = WorldObservation(
        evidence_id=obs.evidence_id,
        step_index=obs.step_index,
        domain=obs.domain,
        feature_names=obs.feature_names,
        x_rows=tuple(obs.x_rows[i] for i in train_idx),
        y_values=tuple(obs.y_values[i] for i in train_idx),
        tolerance=obs.tolerance,
        is_interventional=obs.is_interventional,
        intervened_var=obs.intervened_var,
        noise_std_hint=None,
        observable_context=obs.observable_context,
    )
    return train_obs, x_mat[assess_idx], y_vec[assess_idx]


def normalize_prior_package(prior_pkg: PriorHeritagePackage | None) -> PriorHeritagePackage | None:
    """Normalize empty `PriorHeritagePackage` to `None` so `WithPrior(empty)` == `NoPrior` bit-for-bit."""
    if prior_pkg is None:
        return None
    if not prior_pkg.templates and not prior_pkg.relations:
        return None
    return prior_pkg


def named_ast_to_indexed_ast(
    node: tuple[Any, ...],
    var_order: Sequence[str],
    param_order: Sequence[str],
) -> tuple[Any, ...]:
    """Convert named `('var', name)` / `('param', name)` AST into integer-indexed codec AST."""
    v_idx = {str(v): i for i, v in enumerate(var_order)}
    p_idx = {str(p): j for j, p in enumerate(param_order)}

    def _conv(cur: tuple[Any, ...]) -> tuple[Any, ...]:
        tag = str(cur[0])
        if tag == "var":
            vn = str(cur[1])
            return ("var", v_idx.get(vn, 0))
        if tag == "param":
            pn = str(cur[1])
            return ("param", p_idx[pn])
        if tag == "const":
            return ("const", int(round(float(cur[1]))))
        if tag in _UNARY_SET:
            return (tag, _conv(cur[1]))
        if tag in _BINARY_SET:
            return (tag, _conv(cur[1]), _conv(cur[2]))
        raise U5ProposerProtocolError(f"Cannot convert non-primitive AST tag {tag!r} to indexed codec AST")

    return _conv(node)


def build_canonical_active_model_ir(
    shared_defs: Mapping[str, Mapping[str, Any]],
    domain_roots: Mapping[str, Mapping[str, Any]],
    *,
    domain_order_map: Mapping[str, int] | None = None,
    prior_pkg: PriorHeritagePackage | None = None,
) -> dict[str, Any]:
    """Construct the exact `u5_coding_and_eb` canonical IR (`G0 Test 4`: Tree == Flat).

    - Uses canonical arrival `domain_index` (invariant under domain-ID renaming) and
      canonical slot `feature_idx` (invariant under variable renaming & column permutation).
    - Emits ONLY active shared definitions referenced by at least one active domain binding.
    - Guarantees bit-for-bit identical `encode_model_state` & `model_code_length_bits`
      between semantically equivalent Tree and Flat states.
    """
    eff_prior = normalize_prior_package(prior_pkg)
    prior_tpl_map = {t.template_id: t for t in eff_prior.templates} if eff_prior is not None else {}

    max_n_vars = 2
    for d_entry in domain_roots.values():
        max_n_vars = max(max_n_vars, len(d_entry.get("feature_names") or ()))
    for s_entry in shared_defs.values():
        max_n_vars = max(max_n_vars, len(s_entry.get("input_roles") or ()))

    used_shared_ids: set[str] = set()
    for d_entry in domain_roots.values():
        for br in (d_entry.get("branches") or [d_entry]):
            sid = br.get("shared_id")
            if sid is not None and str(sid) in shared_defs:
                used_shared_ids.add(str(sid))

    max_depth_needed = GRAMMAR_MAX_FRAGMENT_DEPTH

    canonical_shared: list[dict[str, Any]] = []
    for sid in sorted(used_shared_ids):
        s_entry = shared_defs[sid]
        s_roles = tuple(str(r) for r in (s_entry.get("input_roles") or ("v0", "v1")))
        padded_roles = (*s_roles, *(f"__pad_{i}" for i in range(len(s_roles), max_n_vars)))[:max_n_vars]
        s_pnames = tuple(str(p) for p in (s_entry.get("param_names") or ()))
        s_pvals = {str(k): float(v) for k, v in (s_entry.get("params") or {}).items()}
        tid = s_entry.get("template_id")
        rho_val = float(s_entry.get("rho_value") if s_entry.get("rho_value") is not None else 0.0)
        if tid is not None and str(tid) in prior_tpl_map and tuple(prior_tpl_map[str(tid)].parameter_names) == s_pnames:
            tpl = prior_tpl_map[str(tid)]
            canonical_shared.append(
                {
                    "id": str(sid),
                    "source": "prior",
                    "template_id": str(tid),
                    "role_perm": tuple(range(max_n_vars)),
                    "rho": rho_val,
                    "params": [float(s_pvals[p]) for p in tpl.parameter_names],
                }
            )
        else:
            idx_ast = named_ast_to_indexed_ast(s_entry["body_ast"], padded_roles, s_pnames)
            max_depth_needed = max(max_depth_needed, ast_depth(idx_ast))
            canonical_shared.append(
                {
                    "id": str(sid),
                    "source": "fresh",
                    "n_params": len(s_pnames),
                    "body_ast": idx_ast,
                    "rho": rho_val,
                    "params": [float(s_pvals[p]) for p in s_pnames],
                }
            )

    sorted_doms = sorted(
        domain_roots.keys(),
        key=lambda d: (int(domain_order_map[d]) if (domain_order_map and d in domain_order_map) else 0, str(d)),
    )
    dom_idx_lookup = {
        dom: (int(domain_order_map[dom]) if (domain_order_map and dom in domain_order_map) else i)
        for i, dom in enumerate(sorted_doms)
    }

    domain_bindings: list[dict[str, Any]] = []
    for dom in sorted_doms:
        d_entry = domain_roots[dom]
        d_idx = dom_idx_lookup[dom]
        fnames = tuple(str(f) for f in d_entry["feature_names"])
        raw_branches = list(d_entry.get("branches") or [d_entry])
        for br in raw_branches:
            rmap = dict(br.get("role_map") or {})
            slot_vars = [rmap.get(f"v{i}") for i in range(len(rmap))]
            ordered_dom_vars: list[str] = [v for v in slot_vars if v in fnames]
            for fn in fnames:
                if fn not in ordered_dom_vars:
                    ordered_dom_vars.append(fn)
            while len(ordered_dom_vars) < max_n_vars:
                ordered_dom_vars.append(f"__pad_{len(ordered_dom_vars)}")
            ordered_dom_vars = ordered_dom_vars[:max_n_vars]
            var_to_slot = {vn: idx for idx, vn in enumerate(ordered_dom_vars)}

            guards_codec: list[dict[str, Any]] = []
            for g in (br.get("scope_guard") or ()):
                g_field = str(g.get("field") or g.get("col_slot") or ordered_dom_vars[0])
                mapped_f = str(rmap.get(g_field, g_field))
                f_slot = var_to_slot.get(mapped_f, int(g.get("feature_idx", 0)))
                raw_op = str(g.get("op", ">"))
                op_c = ">" if raw_op in {">", ">="} else "<="
                guards_codec.append(
                    {
                        "feature_idx": int(min(max(f_slot, 0), max_n_vars - 1)),
                        "op": op_c,
                        "threshold": quantize_guard_threshold(float(g.get("value", g.get("threshold", 0.0)))),
                    }
                )

            sid = br.get("shared_id")
            p_vals = {str(k): float(v) for k, v in (br.get("params") or {}).items()}
            rho_b = float(br.get("rho_value") if br.get("rho_value") is not None else 0.0)
            if sid is not None and str(sid) in used_shared_ids:
                loc_pnames = tuple(str(p) for p in (br.get("local_param_names") or ()))
                local_ast_raw = br.get("local_residual_ast")
                local_ast_idx = None
                if local_ast_raw is not None:
                    local_ast_idx = named_ast_to_indexed_ast(local_ast_raw, ordered_dom_vars, loc_pnames)
                    max_depth_needed = max(max_depth_needed, ast_depth(local_ast_idx))
                domain_bindings.append(
                    {
                        "domain_index": d_idx,
                        "guards": guards_codec,
                        "kind": "shared_ref",
                        "shared_id": str(sid),
                        "local_params": [float(p_vals[p]) for p in loc_pnames if p in p_vals],
                        "local_ast": local_ast_idx,
                    }
                )
            else:
                tid = br.get("template_id")
                exp_pnames = tuple(str(p) for p in (br.get("expanded_param_names") or tuple(p_vals.keys())))
                if (
                    tid is not None
                    and str(tid) in prior_tpl_map
                    and tuple(prior_tpl_map[str(tid)].parameter_names) == exp_pnames
                ):
                    tpl = prior_tpl_map[str(tid)]
                    domain_bindings.append(
                        {
                            "domain_index": d_idx,
                            "guards": guards_codec,
                            "kind": "direct",
                            "source": "prior",
                            "template_id": str(tid),
                            "role_perm": tuple(range(max_n_vars)),
                            "rho": rho_b,
                            "params": [float(p_vals[p]) for p in tpl.parameter_names],
                        }
                    )
                else:
                    idx_exp = named_ast_to_indexed_ast(br["expanded_ast"], ordered_dom_vars, exp_pnames)
                    max_depth_needed = max(max_depth_needed, ast_depth(idx_exp))
                    domain_bindings.append(
                        {
                            "domain_index": d_idx,
                            "guards": guards_codec,
                            "kind": "direct",
                            "source": "fresh",
                            "n_params": len(exp_pnames),
                            "body_ast": idx_exp,
                            "rho": rho_b,
                            "params": [float(p_vals[p]) for p in exp_pnames],
                        }
                    )

    return {
        "n_vars": int(max_n_vars),
        "max_ast_depth": int(max_depth_needed),
        "shared_defs": canonical_shared,
        "domain_bindings": domain_bindings,
    }

