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
from dataclasses import asdict, dataclass, field, replace
import hashlib
import json
import math
import re
from typing import Any

import numpy as np

from hegel_machine.cognition.m11_contracts import (
    EvaluationProbe,
    FORBIDDEN_OBSERVATION_KEYS,
    WorldObservation,
)

from .u5_manifest import (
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
    PriorTemplateIR,
    U5_GENERATOR_RANGES,
    U5_STRESS_REGIMES,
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
    "private_metadata",
    "generator_seed",
    "lineage_seed",
    "true_permutation",
    "column_permutation",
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
    *,
    fixed_or_inherited: set[str] | None = None,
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
    actual_new = (set(collect_ast_params(fragment_ast)) | set(new_param_names)) - (fixed_or_inherited or set())
    if len(actual_new) > GRAMMAR_MAX_NEW_PARAMS:
        raise U5ProposerProtocolError(
            f"New fragment param count {len(actual_new)} exceeds GRAMMAR_MAX_NEW_PARAMS={GRAMMAR_MAX_NEW_PARAMS}"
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
        "new_param_count": len(actual_new),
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
        evidence_ids = (obs.evidence_id, *(obs.observable_context.get("row_evidence_ids") or ()))
        if any(re.fullmatch(r"ev_e\d+_[a-z][a-z_0-9]*_d_\d+_r\d+", str(eid)) for eid in evidence_ids):
            raise U5ProposerProtocolError("Legacy evidence ID contains a private generator slot")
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
        if re.match(r"u5_prior_(?:dev|confirmation)_\d+", prior_ir.package_id, flags=re.IGNORECASE):
            raise U5ProposerProtocolError("Legacy prior package ID contains generator lineage metadata")
        if (prior_ir.templates or prior_ir.relations) and prior_ir.regime in U5_STRESS_REGIMES:
            raise U5ProposerProtocolError("Prior package exposes the private stress regime")
        _scan_payload_for_leaks(
            {
                "package_id": prior_ir.package_id,
                "templates": [asdict(t) for t in prior_ir.templates],
                "relations": [asdict(r) for r in prior_ir.relations],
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
    from .u5_coding_and_eb import canonical_tick_value

    if col.size == 0:
        return (0.0,)
    raw_q = np.quantile(col, quantiles)
    out: list[float] = []
    for val in raw_q:
        q_val = canonical_tick_value(round(float(val) / grid_step), grid_step)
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
    template_version: int | None = None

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
    truncated_by_budget: bool = False
    unvisited_skeleton_count: int = 0


def fit_and_score_proposal_candidate(
    cand: CandidateProposalIR,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    tolerance: float,
    *,
    budget: U5BudgetConfig,
    ledger: U5ResourceLedger,
    is_refit: bool = False,
    exhaustion_flag: list[bool] | None = None,
) -> CandidateProposalIR | None:
    """Fit free coordinates with the shared solver and rank the decoded candidate."""
    from .u5_coding_and_eb import (
        decode_model_state,
        encode_model_state,
        huber_bin_nll_bits,
        u5_robust_fit,
    )

    if ledger.candidate_eval_count >= budget.max_candidate_evals_per_event:
        if exhaustion_flag is not None:
            exhaustion_flag.append(True)
        return None
    free_names = tuple(p for p in cand.expanded_param_names if p not in cand.frozen_params)
    s_o = max(NOISE_SCALE_TO_TOL_RATIO * max(float(tolerance), 1e-6), 1e-6)
    params = dict(cand.frozen_params)
    if free_names:
        if ledger.solve_count >= budget.max_solves_per_event:
            if exhaustion_flag is not None:
                exhaustion_flag.append(True)
            return None
        if is_refit and ledger.refit_count >= budget.max_refits_per_event:
            if exhaustion_flag is not None:
                exhaustion_flag.append(True)
            return None

        def evaluate(x_in: np.ndarray, free_params: Mapping[str, float]) -> np.ndarray:
            env = {name: x_in[:, i] for i, name in enumerate(cand.feature_names)}
            return evaluate_grammar_ast(cand.expanded_ast, env, {**params, **free_params}, n_rows=len(x_in))

        fit = u5_robust_fit(
            evaluate, x_mat, y_vec, s_o, free_names, cand.param_bounds, cand.param_init,
            None, None, 0.0, ledger, budget, is_refit=is_refit,
        )
        if fit.budget_exhausted and not math.isfinite(fit.nll_bits_decoded):
            if exhaustion_flag is not None:
                exhaustion_flag.append(True)
            return None
        params.update(fit.params_decoded)

    # Rank the same quantized execution that can be recovered from the wire.
    ir = build_canonical_active_model_ir(
        {},
        {cand.domain: {
            "feature_names": cand.feature_names,
            "expanded_ast": cand.expanded_ast,
            "expanded_param_names": cand.expanded_param_names,
            "role_map": cand.role_map,
            "params": params,
        }},
    )
    stream = encode_model_state(ir, None)
    decoded = decode_model_state(stream, None)
    ledger.candidate_eval_count += 1
    y_tilde = predict_decoded_domain(decoded, 0, x_mat, None)
    if not np.all(np.isfinite(y_tilde)):
        return None
    rmse = float(np.sqrt(np.mean((y_tilde - y_vec) ** 2))) if len(y_vec) else 0.0
    nll_bits = huber_bin_nll_bits(y_vec, y_tilde, s_o, delta=HUBER_DELTA, bin_width=DATA_BIN_WIDTH)
    # The engine separately charges the full model code, including any sharing.
    code_bits = float(8 + 4 * cand.additive_term_count + sum(
        math.ceil(math.log2(max(2, int(math.ceil(
            (cand.param_bounds[p][1] - cand.param_bounds[p][0]) / PARAM_GRID_STEP
        )) + 1)))
        for p in free_names
    ))
    return replace(
        cand,
        fitted_params=dict(zip(cand.expanded_param_names, decoded["domain_bindings"][0]["params"])),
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


def _data_driven_prior_shape_inits(
    body: tuple[Any, ...],
    role_columns: Mapping[str, np.ndarray],
    y_vec: np.ndarray,
) -> dict[str, float]:
    """Initialize signed shifts and envelopes by AST shape, never by template ID."""
    inits: dict[str, float] = {}

    def _param_times_var(node: tuple[Any, ...]) -> tuple[str, str] | None:
        if node[0] == "mul":
            for factor, covariate in ((node[1], node[2]), (node[2], node[1])):
                if factor[0] == "param" and covariate[0] == "var":
                    return factor[1], covariate[1]
        return None

    def _walk(node: tuple[Any, ...]) -> None:
        tag = node[0]
        if tag == "pos_part" and node[1][0] == "add":
            lhs, rhs = node[1][1:]
            for covariate, shift in ((lhs, rhs), (rhs, lhs)):
                if covariate[0] != "var":
                    continue
                is_negative = shift[0] == "neg"
                shift_param = shift[1] if is_negative else shift
                col = role_columns.get(covariate[1])
                if shift_param[0] == "param" and col is not None:
                    median = extract_quantile_thresholds(col, (0.5,))[0]
                    inits[shift_param[1]] = median if is_negative else -median
        if tag == "mul":
            for wave, env in ((node[1], node[2]), (node[2], node[1])):
                if wave[0] != "sin" or env[0] != "exp":
                    continue
                freq = _param_times_var(wave[1])
                decay = _param_times_var(env[1])
                if freq is not None and decay is not None and freq[1] == decay[1] and freq[1] in role_columns:
                    _, omega, neg_decay = _data_driven_envelope_inits(role_columns[freq[1]], y_vec)
                    inits[freq[0]], inits[decay[0]] = omega, neg_decay
        if tag in _UNARY_SET or tag in _BINARY_SET:
            for child in node[1:]:
                _walk(child)

    _walk(body)
    return inits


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
    template_version: int | None = None,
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
    inherited = set(collect_ast_params(shared_defs[shared_id][1])) if shared_id in shared_defs else set()
    fixed = set(frozen_params or {})
    new_coords = set(actual_exp_params) - inherited - fixed
    new_u = tuple(p for p in declared_order if p in new_coords)
    sh_u = tuple(p for p in declared_order if p in inherited and p in actual_exp_params)
    exp_u = tuple(p for p in declared_order if p in actual_exp_params)
    stats = check_fragment_and_expanded_limits(
        dom_fragment_ast, expanded_ast, new_u, exp_u, fixed_or_inherited=inherited | fixed,
    )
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
        template_version=template_version,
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

    retired_templates = set((neutral_state or {}).get("retired_template_ids") or ())
    retired_keys = {tuple(key) for key in (neutral_state or {}).get("retired_template_keys", ())}
    discredited_keys = {tuple(key) for key in (neutral_state or {}).get("discredited_template_keys", ())}
    revoked_relations: set[str] = set((neutral_state or {}).get("revoked_relation_ids") or ())
    active_shared: Mapping[str, Mapping[str, Any]] = (neutral_state or {}).get("active_shared_models") or {}
    speculative_prior_mods: list[CandidateProposalIR] = []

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
        structure_only = bool(sdata.get("structure_only"))
        s_roles, s_ast = shared_defs[sid]
        if len(s_roles) > n_cols and n_cols > 1:
            continue
        sh_pnames = tuple(str(p) for p in (sdata.get("param_names") or collect_ast_params(s_ast)))
        sh_pvals = {str(k): float(v) for k, v in (sdata.get("params") or {}).items()}
        sh_bounds = {
            str(k): (float(v[0]), float(v[1]))
            for k, v in (sdata.get("param_bounds") or {}).items()
        }
        source_template = {
            "template_id": sdata.get("template_id"),
            "template_version": sdata.get("template_version"),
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
        if not structure_only and sh_pvals and all(p in sh_pvals for p in sh_pnames):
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
                    **source_template,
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
                        **source_template,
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
            if not structure_only:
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
                        **source_template,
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
                            **source_template,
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
            (
                t for t in prior_ir.templates
                if t.template_id not in retired_templates
                and (t.template_id, t.version) not in retired_keys
                and (
                    (t.template_id, t.version) not in discredited_keys
                    or t.template_id in hinted_templates
                )
            ),
            key=lambda t: (0 if t.template_id in hinted_templates else 1, t.template_id, t.version),
        )
        # Bound speculative modifier cross-products to at most the 2 newest active concepts
        # so multi-template prior packages do not crowd out generic grammar search.
        mod_target_sids = [
            sid
            for sid, _ in sorted(
                ((sid, sdata) for sid, sdata in active_shared.items() if not sdata.get("structure_only")),
                key=lambda item: (-int(item[1].get("mint_seq", 0)), item[0]),
            )[:2]
        ]
        for tmpl in ordered_tmpls:
            t_roles = tuple(tmpl.input_roles)
            t_ast = _prior_template_ast(tmpl)
            if len(t_roles) > n_cols and n_cols > 1:
                continue
            t_params = tuple(str(p) for p in tmpl.parameter_names)
            if len(t_params) > GRAMMAR_MAX_NEW_PARAMS:
                continue
            rmap_t = {t_roles[i]: ranked_cols[min(i, n_cols - 1)][1] for i in range(len(t_roles))}
            t_bounds = {str(k): (float(v[0]), float(v[1])) for k, v in tmpl.parameter_bounds.items()}
            role_columns = {role: x_mat[:, ranked_cols[min(i, n_cols - 1)][0]] for i, role in enumerate(t_roles)}
            shape_inits = _data_driven_prior_shape_inits(t_ast, role_columns, y_vec)
            default_seeds = (2.0, 1.1, 0.45, 0.0, 0.25, 0.18)
            t_init = {
                p: min(
                    max(
                        shape_inits.get(p, default_seeds[idx % len(default_seeds)]),
                        t_bounds.get(p, PARAM_DEFAULT_BOX)[0] + 0.05,
                    ),
                    t_bounds.get(p, PARAM_DEFAULT_BOX)[1] - 0.05,
                )
                for idx, p in enumerate(t_params)
            }
            # Direct template instantiation preserves full-rank Hessian and pays exact prior selector bits!
            try:
                proposals.append(
                    _build_candidate_spec(
                        candidate_id=f"prior_tmpl_{tmpl.template_id}_v{tmpl.version}",
                        proposal_source="prior_template",
                        domain=domain,
                        feature_names=feature_names,
                        role_map=rmap_t,
                        fragment_ast=t_ast,
                        shared_defs=shared_defs,
                        shared_id=None,
                        template_id=tmpl.template_id,
                        template_version=tmpl.version,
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

            # Compose <=3-param prior modifier templates with newest grounded shared concepts when n_rows >= 12
            if n_rows >= 12 and len(t_params) <= 3 and (tmpl.template_id, tmpl.version) not in discredited_keys:
                mod_rename = {p: f"mod_{i}" for i, p in enumerate(t_params)}
                mod_ast_ren = substitute_ast_vars(t_ast, {}, param_rename=mod_rename)
                mod_pnames = tuple(mod_rename[p] for p in t_params)
                mod_bounds = {mod_rename[p]: t_bounds.get(p, PARAM_DEFAULT_BOX) for p in t_params}
                u_q_med = extract_quantile_thresholds(np.maximum(x_mat[:, ranked_cols[0][0]], 0.0), (0.5,))[0]
                mod_init = {
                    mod_rename[p]: t_init[p] if p in shape_inits else (0.6, u_q_med, 0.4)[i]
                    for i, p in enumerate(t_params)
                }
                for sid in mod_target_sids:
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
                        speculative_prior_mods.append(
                            _build_candidate_spec(
                                candidate_id=f"prior_mod_{sid}_{tmpl.template_id}_v{tmpl.version}",
                                proposal_source="residual_extension",
                                domain=domain,
                                feature_names=feature_names,
                                role_map=rmap_t,
                                fragment_ast=comp_frag,
                                shared_defs=shared_defs,
                                shared_id=sid,
                                template_id=tmpl.template_id,
                                template_version=tmpl.version,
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

    proposals.extend(speculative_prior_mods)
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

    revoked_relations: set[str] = set((neutral_state or {}).get("revoked_relation_ids") or ())
    hinted_tids: set[str] = set()
    if prior_ir is not None:
        for rel in prior_ir.relations:
            if rel.relation_id not in revoked_relations and rel.target_domain_hint == cur_obs.domain:
                hinted_tids.add(rel.target_template_id or rel.source_template_id)

    fitted: list[CandidateProposalIR] = []
    truncated = False
    unvisited_count = 0
    solve_capped: list[bool] = []
    has_nonprior_candidate = False
    tested_tids: set[str] = set()
    for idx, skel in enumerate(skeletons):
        if (
            active_ledger.solve_count >= budget.max_solves_per_event
            or active_ledger.candidate_eval_count >= budget.max_candidate_evals_per_event
        ):
            truncated = True
            unvisited_count = len(skeletons) - idx
            break
        res = fit_and_score_proposal_candidate(
            skel,
            x_all,
            y_all,
            tol,
            budget=budget,
            ledger=active_ledger,
            is_refit=False,
            exhaustion_flag=solve_capped,
        )
        if res is not None:
            fitted.append(res)
            has_nonprior_candidate |= res.template_id is None
            if res.template_id is not None:
                tested_tids.add(res.template_id)
            # Early stopping once a parsimonious candidate fits cleanly well inside public noise scale
            # and any relation-hinted templates for this domain have been empirically tested.
            if (
                len(fitted) >= 3
                and has_nonprior_candidate
                and hinted_tids.issubset(tested_tids)
                and res.train_rmse <= 0.32 * tol
                and (
                    res.proposal_source == "shared_concept"
                    or (res.proposal_source == "prior_template" and len(y_all) >= budget.assessment_min_batch_rows)
                )
            ):
                break
    exhausted = bool(truncated or (not fitted and solve_capped))

    fitted.sort(key=lambda c: (round(c.two_part_score_bits, 6), round(c.train_rmse, 8), c.candidate_id))
    return ProposerResult(
        domain=cur_obs.domain,
        feature_names=fnames,
        candidates=tuple(fitted),
        budget_exhausted=exhausted,
        fallback_action=(budget.exhaustion_fallback if exhausted else None),
        truncated_by_budget=truncated,
        unvisited_skeleton_count=unvisited_count,
    )


def build_common_candidate_bank(
    public_prefix: Sequence[WorldObservation | Mapping[str, Any]],
    prior_ir: PriorHeritagePackage | None,
    budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
    ledger: U5ResourceLedger | None = None,
) -> ProposerResult:
    """Fit the common bank on each public batch's training partition."""
    obs_tuple = validate_public_prefix_zero_leakage(public_prefix, None, prior_ir)
    train_prefix = [
        deterministic_assessment_split(
            obs,
            min_batch_rows=budget.assessment_min_batch_rows,
            holdout_frac=budget.assessment_holdout_frac,
        )[0]
        for obs in obs_tuple
    ]
    return propose(
        public_prefix=train_prefix,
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
    from .u5_coding_and_eb import quantize_param

    return quantize_param(val, bounds, step=step)[1]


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


def canonical_scope_guard_clauses(
    clauses: Sequence[Mapping[str, Any]] | None,
    feature_names: Sequence[str],
    role_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Resolve guard fields into physical public columns and quantized thresholds."""
    f_index = {str(name): i for i, name in enumerate(feature_names)}
    role_map = role_map or {}
    guards = []
    for clause in clauses or ():
        field = str(clause.get("field") or clause.get("col_slot") or "")
        col_idx = f_index.get(role_map.get(field, field), int(clause.get("col_idx", clause.get("feature_idx", 0))))
        op = str(clause.get("op", ">"))
        if op not in (">", ">=", "<", "<="):
            raise U5ProposerProtocolError(f"Unsupported guard operator: {op!r}")
        guards.append({
            "feature_idx": col_idx,
            "op": op,
            "threshold": quantize_guard_threshold(float(clause.get("value", clause.get("threshold", 0.0)))),
        })
    return guards


def _decoded_guard_mask(guards: Sequence[Mapping[str, Any]], x_mat: np.ndarray) -> np.ndarray:
    mask = np.ones(len(x_mat), dtype=bool)
    for guard in guards:
        col = x_mat[:, guard["feature_idx"]]
        threshold = guard["threshold"]
        op = guard["op"]
        if op == ">":
            mask &= col > threshold
        elif op == ">=":
            mask &= col >= threshold
        elif op == "<":
            mask &= col < threshold
        else:
            mask &= col <= threshold
    return mask


def evaluate_scope_guard_clauses(
    clauses: Sequence[Mapping[str, Any]] | None,
    feature_names: Sequence[str],
    x_mat: np.ndarray,
    role_map: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Evaluate quantized scope guard clauses identically across Tree and Flat."""
    return _decoded_guard_mask(canonical_scope_guard_clauses(clauses, feature_names, role_map), x_mat)


def assessment_split_indices(
    n_rows: int,
    *,
    min_batch_rows: int = DEFAULT_U5_BUDGET.assessment_min_batch_rows,
    holdout_frac: float = DEFAULT_U5_BUDGET.assessment_holdout_frac,
) -> tuple[list[int], list[int]]:
    """Deterministic positional `(train_idx, assess_idx)` independent of response values."""
    if n_rows < max(2, int(min_batch_rows)) or holdout_frac <= 0.0:
        return list(range(n_rows)), []
    n_hold = min(n_rows - 1, max(2, int(round(n_rows * float(holdout_frac)))))
    assess_idx = [((i + 1) * n_rows // n_hold) - 1 for i in range(n_hold)]
    held = set(assess_idx)
    train_idx = [i for i in range(n_rows) if i not in held]
    return train_idx, assess_idx


def deterministic_assessment_split(
    obs: WorldObservation,
    *,
    min_batch_rows: int = DEFAULT_U5_BUDGET.assessment_min_batch_rows,
    holdout_frac: float = DEFAULT_U5_BUDGET.assessment_holdout_frac,
) -> tuple[WorldObservation, np.ndarray, np.ndarray]:
    """Split by public row position before observing any response values."""
    n_rows = len(obs.x_rows)
    train_idx, assess_idx = assessment_split_indices(
        n_rows, min_batch_rows=min_batch_rows, holdout_frac=holdout_frac,
    )
    if not assess_idx:
        return obs, np.zeros((0, len(obs.feature_names)), dtype=float), np.zeros(0, dtype=float)

    context = dict(obs.observable_context)
    row_ids = context.get("row_evidence_ids")
    if row_ids is not None:
        context["row_evidence_ids"] = tuple(row_ids[i] for i in train_idx if i < len(row_ids))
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
        observable_context=context,
    )
    return train_obs, np.asarray(obs.x_rows, dtype=float)[assess_idx], np.asarray(obs.y_values, dtype=float)[assess_idx]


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
    v_idx = {str(v): i for i, v in reversed(tuple(enumerate(var_order)))}
    p_idx = {str(p): j for j, p in enumerate(param_order)}

    def _conv(cur: tuple[Any, ...]) -> tuple[Any, ...]:
        tag = str(cur[0])
        if tag == "var":
            vn = str(cur[1])
            return ("var", v_idx[vn])
        if tag == "param":
            pn = str(cur[1])
            return ("param", p_idx[pn])
        if tag == "const":
            return make_const(float(cur[1]))
        if tag in _UNARY_SET:
            return (tag, _conv(cur[1]))
        if tag in _BINARY_SET:
            return (tag, _conv(cur[1]), _conv(cur[2]))
        raise U5ProposerProtocolError(f"Cannot convert non-primitive AST tag {tag!r} to indexed codec AST")

    return _conv(node)


def _prior_template_ast(template: PriorTemplateIR) -> tuple[Any, ...]:
    if template.body_ast:
        return normalize_ast_tuple(template.body_ast, template.input_roles, template.parameter_names)
    return expression_to_grammar_ast(template.expression, template.input_roles, template.parameter_names)


def _bind_shared_body(
    branch: Mapping[str, Any],
    shared: Mapping[str, Any],
    domain_vars: tuple[str, ...],
) -> dict[str, Any] | None:
    """Describe a shared branch only when its complete AST matches the shared execution."""
    roles = tuple(shared.get("input_roles") or ("v0", "v1"))
    role_map = branch.get("role_map") or {}
    role_vars = tuple(str(role_map.get(role, domain_vars[min(i, len(domain_vars) - 1)])) for i, role in enumerate(roles))
    if any(name not in domain_vars for name in role_vars):
        return None
    actual = branch["expanded_ast"]
    params = branch["params"]
    residual = branch.get("local_residual_ast")
    primary = make_var(role_vars[0])
    base_args = {role: make_var(name) for role, name in zip(roles, role_vars)}
    if {"loc_a", "loc_c"} <= params.keys():
        first_inputs = {
            "positive": make_binary("mul", make_param("loc_s"), make_unary("pos_part", primary)),
            "raw": make_binary("mul", make_param("loc_s"), primary),
            "identity": primary,
        }
        for kind, first in first_inputs.items():
            if kind != "identity" and "loc_s" not in params:
                continue
            body = substitute_ast_vars(shared["body_ast"], {**base_args, roles[0]: first})
            scaled = make_binary("mul", make_param("loc_a"), body)
            offset = make_param("loc_c")
            with_offset = make_binary("add", scaled, offset)
            residual_after = actual == make_binary("add", with_offset, residual) if residual is not None else False
            residual_before = actual == make_binary("add", make_binary("add", scaled, residual), offset) if residual is not None else False
            if actual == with_offset or residual_after or residual_before:
                return {
                    "role_vars": role_vars,
                    "gauge_kind": kind,
                    "gauge_params": (float(params.get("loc_s", 1.0)), float(params["loc_a"]), float(params["loc_c"])),
                    "local_ast": residual if residual_after or residual_before else None,
                    "offset_after_residual": residual_before,
                }
    body = substitute_ast_vars(shared["body_ast"], base_args)
    if actual == body or (residual is not None and actual == make_binary("add", body, residual)):
        return {"role_vars": role_vars, "local_ast": residual if actual != body else None}
    return None


def build_canonical_active_model_ir(
    shared_defs: Mapping[str, Mapping[str, Any]],
    domain_roots: Mapping[str, Mapping[str, Any]],
    *,
    domain_order_map: Mapping[str, int] | None = None,
    prior_pkg: PriorHeritagePackage | None = None,
) -> dict[str, Any]:
    """Build executable wire IR from either arm's active model state."""
    prior_pkg = normalize_prior_package(prior_pkg)
    templates = {
        (t.template_id, t.version): t for t in (prior_pkg.templates if prior_pkg is not None else ())
    }
    n_vars = max(
        [2]
        + [len(entry["feature_names"]) for entry in domain_roots.values()]
        + [len(entry.get("input_roles") or ()) for entry in shared_defs.values()]
    )
    max_depth = GRAMMAR_MAX_FRAGMENT_DEPTH

    def operator(
        record: Mapping[str, Any],
        ast: tuple[Any, ...],
        var_names: tuple[str, ...],
        param_names: tuple[str, ...],
    ) -> dict[str, Any]:
        nonlocal max_depth
        body = named_ast_to_indexed_ast(ast, var_names, param_names)
        params = [float(record["params"][p]) for p in param_names]
        rho = float(record.get("rho_value") or 0.0)
        template_id = record.get("template_id")
        version = record.get("template_version")
        template = templates.get((template_id, version))
        if version is None and template_id is not None:
            matches = [t for (tid, _), t in templates.items() if tid == template_id]
            if len(matches) == 1:
                template = matches[0]
        if template is not None and param_names == template.parameter_names:
            prior_body = named_ast_to_indexed_ast(
                _prior_template_ast(template), template.input_roles, template.parameter_names,
            )
            if body == prior_body:
                return {"source": "prior", "template_id": template.template_id,
                        "template_version": template.version, "params": params, "rho": rho}
        max_depth = max(max_depth, ast_depth(body))
        return {"source": "fresh", "n_params": len(params), "body_ast": body, "params": params, "rho": rho}

    def role_perm(var_names: tuple[str, ...], features: tuple[str, ...]) -> tuple[int, ...]:
        indices = tuple(features.index(var) for var in var_names)
        return indices + (0,) * (n_vars - len(indices))

    shared: dict[str, dict[str, Any]] = {}
    bindings: list[dict[str, Any]] = []
    domain_order = domain_order_map or {}
    sorted_domains = sorted(domain_roots, key=lambda dom: (domain_order.get(dom, 0), dom))
    for i, domain in enumerate(sorted_domains):
        entry = domain_roots[domain]
        features = tuple(entry["feature_names"])
        for branch in entry.get("branches") or (entry,):
            rmap = branch.get("role_map") or {}
            domain_vars = tuple(dict.fromkeys((
                *(rmap[role] for role in sorted(rmap) if rmap[role] in features), *features,
            )))
            guards = canonical_scope_guard_clauses(branch.get("scope_guard"), features, rmap)
            binding = {"domain_index": int(domain_order.get(domain, i)), "guards": guards}
            sid = branch.get("shared_id")
            concept = shared_defs.get(sid)
            matched = _bind_shared_body(branch, concept, domain_vars) if concept is not None else None
            if matched is not None:
                concept_params = tuple(concept.get("param_names") or ())
                if sid not in shared:
                    roles = tuple(concept.get("input_roles") or ("v0", "v1"))
                    shared[sid] = {"id": sid, **operator(concept, concept["body_ast"], roles, concept_params)}
                # Shared body roles map via role_perm; local_ast indexes canonical public features directly
                # so aliased role maps never truncate or drop extra public input columns.
                role_vars = matched.pop("role_vars")
                residual = matched.pop("local_ast")
                residual_params = collect_ast_params(residual) if residual is not None else ()
                local_ast = named_ast_to_indexed_ast(residual, features, residual_params) if residual is not None else None
                if local_ast is not None:
                    max_depth = max(max_depth, ast_depth(local_ast))
                p_vals = branch["params"]
                bindings.append({
                    **binding, **matched,
                    "kind": "shared_ref",
                    "shared_id": sid,
                    "role_perm": role_perm(role_vars, features),
                    "rho": float(branch.get("rho_value") or 0.0),
                    "local_ast": local_ast,
                    "local_params": [float(p_vals[name]) for name in residual_params],
                    "shared_param_overrides": tuple(
                        (j, float(p_vals[name])) for j, name in enumerate(concept_params)
                        if name in p_vals and float(p_vals[name]) != float(concept["params"][name])
                    ),
                })
            else:
                p_names = tuple(branch.get("expanded_param_names") or branch["params"])
                bindings.append({
                    **binding,
                    "kind": "direct",
                    "role_perm": role_perm(domain_vars, features),
                    **operator(branch, branch["expanded_ast"], domain_vars, p_names),
                })
    return {
        "n_vars": n_vars,
        "max_ast_depth": max_depth,
        "shared_defs": list(shared.values()),
        "domain_bindings": bindings,
    }


def predict_decoded_domain_with_masks(
    decoded_ir: Mapping[str, Any],
    domain_index: int,
    x_mat: np.ndarray,
    prior_pkg: PriorHeritagePackage | None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Execute the decoded stream and return `(y_pred, wire_branch_masks)` in binding order."""
    templates = {
        (t.template_id, t.version): t for t in (prior_pkg.templates if prior_pkg is not None else ())
    }

    def body_ast(operator: Mapping[str, Any]) -> tuple[Any, ...]:
        if operator["source"] == "fresh":
            return operator["body_ast"]
        t = templates[(operator["template_id"], operator["template_version"])]
        return named_ast_to_indexed_ast(_prior_template_ast(t), t.input_roles, t.parameter_names)

    dom_bindings = [b for b in decoded_ir["domain_bindings"] if b["domain_index"] == domain_index]
    y_pred = np.full(len(x_mat), np.nan, dtype=float)
    available = np.ones(len(x_mat), dtype=bool)
    masks_rev: list[np.ndarray] = []
    for binding in reversed(dom_bindings):
        mask = available & _decoded_guard_mask(binding["guards"], x_mat)
        masks_rev.append(mask.copy())
        if not np.any(mask):
            continue
        cols = x_mat[mask]
        env = {str(i): cols[:, j] for i, j in enumerate(binding["role_perm"])}
        public_env = {str(i): cols[:, i] for i in range(cols.shape[1])}
        operator = binding
        if binding["kind"] == "shared_ref":
            operator = decoded_ir["shared_defs"][binding["shared_index"]]
        params = {str(i): v for i, v in enumerate(operator["params"])}
        for i, val in binding.get("shared_param_overrides", ()):
            params[str(i)] = val

        gauge = binding.get("gauge_params")
        body_env = env
        if gauge:
            loc_s, loc_a, loc_c = gauge
            kind = binding["gauge_kind"]
            if kind != "identity":
                primary = np.maximum(env["0"], 0.0) if kind == "positive" else env["0"]
                body_env = {**env, "0": np.clip(loc_s * primary, -_VALUE_CLIP, _VALUE_CLIP)}
        if binding["kind"] == "shared_ref":
            body_env = {str(i): body_env[str(j)] for i, j in enumerate(operator["role_perm"])}
        vals = evaluate_grammar_ast(body_ast(operator), body_env, params, n_rows=len(cols))
        if gauge:
            vals = np.clip(loc_a * vals, -_VALUE_CLIP, _VALUE_CLIP)
            if not binding.get("offset_after_residual"):
                vals = np.clip(vals + loc_c, -_VALUE_CLIP, _VALUE_CLIP)
        residual = binding.get("local_ast")
        if residual is not None:
            local_params = {str(i): v for i, v in enumerate(binding["local_params"])}
            local_vals = evaluate_grammar_ast(residual, public_env, local_params, n_rows=len(cols))
            vals = np.clip(vals + local_vals, -_VALUE_CLIP, _VALUE_CLIP)
        if gauge and binding.get("offset_after_residual"):
            vals = np.clip(vals + loc_c, -_VALUE_CLIP, _VALUE_CLIP)
        y_pred[mask] = vals
        available[mask] = False
    return y_pred, list(reversed(masks_rev))


def predict_decoded_domain(
    decoded_ir: Mapping[str, Any],
    domain_index: int,
    x_mat: np.ndarray,
    prior_pkg: PriorHeritagePackage | None,
) -> np.ndarray:
    """Execute the decoded stream on columns in the domain's public schema order."""
    return predict_decoded_domain_with_masks(decoded_ir, domain_index, x_mat, prior_pkg)[0]
