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
from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, replace
from functools import lru_cache
from graphlib import CycleError, TopologicalSorter
import heapq
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from .checkpoint_storage import read_json_checkpoint, write_json_checkpoint
from .m11_contracts import (
    CONCEPT_LIFECYCLE_STATES,
    CONCEPT_SCOPE_TIERS,
    ConceptContract,
    ConservativeExtensionCert,
    DEFAULT_PUBLIC_NOISE_SCALE_RATIO,
    EXECUTION_ERROR,
    EXTRAPOLATED_UNVERIFIED,
    ExplanationObligation,
    FORBIDDEN_OBSERVATION_KEYS,
    GeneralizedWormhole,
    NONFINITE,
    OUT_OF_SCOPE,
    PARAMETER_GAUGE_VERSION,
    ParameterSupportSummary,
    PredictionResult,
    RESERVED_CONCEPT_IDENTIFIERS,
    SharedDependencyEvidence,
    SymbolicMechanism,
    TheoryNode,
    U4_EPISTEMIC_TIERS,
    UNEXPLAINED,
    UNIFIED_NLL_MDL_MODE,
    VALID_IN_SCOPE,
    VerificationReceiptStore,
    WorldObservation,
    _data_description_bits,
    _expression_description_bits,
    _fast_copy_plain,
    _numeric_description_bits,
    canonical_json_hash,
    classify_concept_mint_provenance,
    evaluate_donor_corruption,
    is_certificate_currently_valid,
    summarize_concept_mint_provenance,
    validate_concept_call_arity_and_values,
)
from .wormhole_forest import (
    ClaimContract,
    ObservationMap,
    PhilosophicalForest,
    ScaleMap,
    TaskView,
    compose_wormhole_chain,
    evaluate_predicate_rule,
)


_DENOM_EPS: float = 1e-9
_STRICT_DENOM_EPS: float = 1e-12
_VALUE_CLIP: float = 1e12


def _measurement_provenance_links(obs: WorldObservation) -> tuple[str | None, str | None]:
    ctx = (
        object.__getattribute__(obs, "observable_context")
        if type(obs) is WorldObservation
        else obs.observable_context
    )
    replay, acquisition = ctx.get("replay_of_evidence_id"), ctx.get("acquisition_id")
    return (
        replay if isinstance(replay, str) and replay else None,
        acquisition if isinstance(acquisition, str) and acquisition else None,
    )


def measurement_component_representatives(observations: list[WorldObservation]) -> dict[int, int]:
    """Map each non-empty observation index to the earliest representative index of its
    equal-content acquisition/replay component.

    Evidence IDs and acquisition IDs are separate namespaces. Virtual evidence
    vertices also join sibling replays when their common source is absent, and
    transitive replay chains collapse regardless of input order. Independent
    repeated acquisitions without linking provenance metadata remain distinct.
    """
    present = [i for i, obs in enumerate(observations) if obs.x_rows]
    if not present:
        return {}

    links = [_measurement_provenance_links(observations[i]) for i in present]
    has_links = any(replay or acquisition for replay, acquisition in links)
    all_plain_obs = all(type(observations[i]) is WorldObservation for i in present)
    eid_counts: dict[str, int] = {}
    for i in present:
        eid_i = str(observations[i].evidence_id)
        eid_counts[eid_i] = eid_counts.get(eid_i, 0) + 1
    if not has_links and all_plain_obs and len(eid_counts) == len(present):
        # Fast path: `WorldObservation.observation_digest()` includes `evidence_id`,
        # so distinct `evidence_id`s with no provenance links are guaranteed distinct.
        return {i: i for i in present}

    replay_by_index = {i: bool(link[0]) for i, link in zip(present, links)}

    def acquisition_order(i: int) -> tuple[int, bool, str, int]:
        obs = observations[i]
        return obs.step_index, replay_by_index[i], str(obs.evidence_id), i

    if has_links:
        referenced_eids = {replay for replay, _ in links if replay}
        dup_eids = {e for e, c in eid_counts.items() if c > 1}
        parents: dict[tuple[str, str, str], tuple[str, str, str]] = {}

        def find(key: tuple[str, str, str]) -> tuple[str, str, str]:
            parents.setdefault(key, key)
            while parents[key] != key:
                parents[key] = parents[parents[key]]
                key = parents[key]
            return key

        node_keys: dict[int, tuple[str, str, str]] = {}
        prelim: dict[int, int] = {}
        for i, (replay, acquisition) in zip(present, links):
            obs = observations[i]
            eid = str(obs.evidence_id)
            if replay is None and acquisition is None and eid not in referenced_eids and eid not in dup_eids:
                # Degree-0 vertex with unique evidence_id: cannot join any other batch.
                prelim[i] = i
                continue
            content = obs.measurement_content_digest()
            key = (content, "evidence", eid)
            node_keys[i] = key
            for kind, alias in (("evidence", replay), ("acquisition", acquisition)):
                if alias:
                    parents[find((content, kind, alias))] = find(key)

        root_rep: dict[tuple[str, str, str], int] = {}
        for i, key in node_keys.items():
            root = find(key)
            prior = root_rep.get(root)
            if prior is None or acquisition_order(i) < acquisition_order(prior):
                root_rep[root] = i
        for i, key in node_keys.items():
            prelim[i] = root_rep[find(key)]
    else:
        prelim = {i: i for i in present}

    if all_plain_obs:
        unique_reps = set(prelim.values())
        if len({str(observations[r].evidence_id) for r in unique_reps}) == len(unique_reps):
            return prelim

    # Collapse exact duplicate `evidence_id` or `observation_digest()` consistently.
    rep_by_eid: dict[str, int] = {}
    rep_by_digest: dict[str, int] = {}
    out: dict[int, int] = {}
    for i in sorted(present, key=acquisition_order):
        r = prelim[i]
        obs_r = observations[r]
        eid_r = str(obs_r.evidence_id)
        dig_r = obs_r.observation_digest()
        canon = rep_by_eid.get(eid_r)
        if canon is None:
            canon = rep_by_digest.get(dig_r)
        if canon is None:
            canon = r
        rep_by_eid.setdefault(eid_r, canon)
        rep_by_digest.setdefault(dig_r, canon)
        out[i] = canon
    return out


def unique_measurement_indices(observations: list[WorldObservation]) -> list[int]:
    """Deduplicate observations and equal-content acquisition/replay components.

    Evidence IDs and acquisition IDs are separate namespaces. Virtual evidence
    vertices also join sibling replays when their common source is not in the
    input. Keep the earliest representative of each replay component.
    """
    reps = measurement_component_representatives(observations)
    seen: set[int] = set()
    unique: list[int] = []
    for i in range(len(observations)):
        rep = reps.get(i)
        if rep is not None and rep not in seen:
            seen.add(rep)
            unique.append(rep)
    return unique


def compute_observation_noise_scale(
    obs: WorldObservation,
    *,
    noise_scale_ratio: float = DEFAULT_PUBLIC_NOISE_SCALE_RATIO,
) -> float:
    """Compute pre-registered public scale `sigma_o = max(public_noise_scale_o, ratio * tol_o)` (`U24-G1`, zero oracle leakage)."""
    pub_sigma = 0.0
    raw_pub = getattr(obs, "public_noise_scale", None)
    if isinstance(raw_pub, (int, float)) and not isinstance(raw_pub, bool) and math.isfinite(float(raw_pub)) and float(raw_pub) > 0.0:
        pub_sigma = float(raw_pub)
    ratio = max(1e-4, float(noise_scale_ratio))
    return max(pub_sigma, ratio * max(float(obs.tolerance), 1e-6), 1e-6)
_INACTIVE_NODE_STATUSES = frozenset({"collapsed", "limiting_case", "regrounded", "deprecated"})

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


class NonfiniteEvaluationError(ValueError):
    """An otherwise executable mechanism produced a non-finite numerical value."""


def _require_finite(result: Any, source: str) -> Any:
    t = type(result)
    if t is float or t is int:
        if not math.isfinite(result):
            raise NonfiniteEvaluationError(f"Non-finite value in {source}")
        return result
    if isinstance(result, np.ndarray):
        if not np.isfinite(result).all():
            raise NonfiniteEvaluationError(f"Non-finite value in {source}")
        return result
    if isinstance(result, (np.floating, np.integer)):
        if not math.isfinite(float(result)):
            raise NonfiniteEvaluationError(f"Non-finite value in {source}")
        return result
    if not np.all(np.isfinite(result)):
        raise NonfiniteEvaluationError(f"Non-finite value in {source}")
    return result


def _unbound_obligation(obligation: ExplanationObligation) -> ExplanationObligation:
    return ExplanationObligation(
        evidence_id=obligation.evidence_id, domain=obligation.domain,
        observation_digest=obligation.observation_digest, observation=obligation.observation,
        tolerance=obligation.tolerance, ever_validated=obligation.ever_validated,
        first_validated_at=obligation.first_validated_at,
    )


def _keep_first_validation(
    bindings: ExplanationObligation, live: ExplanationObligation,
) -> ExplanationObligation:
    if live.ever_validated and (not bindings.ever_validated or bindings.first_validated_at is None):
        return replace(bindings, ever_validated=True, first_validated_at=live.first_validated_at)
    return bindings


_MAX_CONCEPT_CALL_DEPTH: int = 6


def _eval_concept_guard_on_env(
    guard_rules: tuple[dict[str, Any], ...] | list[dict[str, Any]],
    c_env: dict[str, Any],
    concept_id: str,
) -> None:
    """Fail-closed evaluation of `ConceptContract.applicability_guard` on local argument frame `c_env`."""
    if not guard_rules:
        return
    n_vec: int | None = None
    for val in c_env.values():
        if isinstance(val, np.ndarray) and val.ndim == 1:
            n_vec = val.shape[0]
            break
    if n_vec is None:
        row_dict: dict[str, Any] = {k: float(v) for k, v in c_env.items() if not isinstance(v, np.ndarray)}
        for rule in guard_rules:
            f_expr = str(rule.get("field", ""))
            if f_expr not in row_dict:
                row_dict[f_expr] = float(evaluate_basis_term(f_expr, row_dict, strict=True))
            if evaluate_predicate_rule(rule, row_dict) != "TRUE":
                raise ValueError(f"Concept {concept_id!r} applicability_guard violated on {rule!r}")
        return
    if n_vec == 0:
        return
    derived: dict[str, np.ndarray] = {}
    for rule in guard_rules:
        f_expr = str(rule.get("field", ""))
        if f_expr not in c_env and f_expr not in derived:
            derived[f_expr] = np.broadcast_to(
                np.asarray(evaluate_basis_term(f_expr, c_env, strict=True), dtype=float),
                (n_vec,),
            )
    for r_i in range(n_vec):
        row_d: dict[str, Any] = {
            k: float(v[r_i]) if isinstance(v, np.ndarray) and v.ndim == 1 else float(v)
            for k, v in c_env.items()
        }
        for k_d, col_d in derived.items():
            row_d[k_d] = float(col_d[r_i])
        for rule in guard_rules:
            if evaluate_predicate_rule(rule, row_d) != "TRUE":
                raise ValueError(f"Concept {concept_id!r} applicability_guard violated at row {r_i}: {rule!r}")


def select_canonical_reference_domain(
    caller_entries: list[tuple[int, str]] | tuple[tuple[int, str], ...],
) -> str:
    """Deterministically select reference domain by earliest public validation step, then lexicographic domain (`G3`)."""
    if not caller_entries:
        raise ValueError("select_canonical_reference_domain requires at least one (step_index, domain) entry")
    best = min(caller_entries, key=lambda item: (int(item[0]), str(item[1])))
    return str(best[1])


def build_reference_gauge(
    reference_domain: str,
    *,
    pin_input_scale: bool = True,
    pin_output_scale: bool = True,
) -> dict[str, Any]:
    """Construct canonical reference-domain gauge specification (`u3_ref_gauge_v1`, `G3`)."""
    ref_dom = str(reference_domain).strip()
    if not ref_dom:
        raise ValueError("reference_domain must be a non-empty string")
    return {
        "reference_domain": ref_dom,
        "pinned_input_scale": 1.0 if pin_input_scale else None,
        "pinned_output_scale": 1.0 if pin_output_scale else None,
        "gauge_version": PARAMETER_GAUGE_VERSION,
    }


def _eval_ast_node(
    node: ast.AST,
    env: dict[str, Any],
    term_src: str,
    strict: bool,
    concept_registry: dict[str, ConceptContract] | None = None,
    executed_concepts: dict[str, int] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
    _call_stack: tuple[str, ...] = (),
) -> Any:
    result = _eval_ast_expression(
        node,
        env,
        term_src,
        strict,
        concept_registry=concept_registry,
        executed_concepts=executed_concepts,
        concept_param_bindings=concept_param_bindings,
        _call_stack=_call_stack,
    )
    return _require_finite(result, term_src) if strict else result


def _eval_ast_expression(
    node: ast.AST,
    env: dict[str, Any],
    term_src: str,
    strict: bool,
    *,
    concept_registry: dict[str, ConceptContract] | None = None,
    executed_concepts: dict[str, int] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
    _call_stack: tuple[str, ...] = (),
) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(
            node.body,
            env,
            term_src,
            strict,
            concept_registry=concept_registry,
            executed_concepts=executed_concepts,
            concept_param_bindings=concept_param_bindings,
            _call_stack=_call_stack,
        )

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal {node.value!r} in basis term {term_src!r}")
        return float(node.value)

    if isinstance(node, ast.Name):
        if not isinstance(node.ctx, ast.Load):
            raise ValueError(f"Unsupported Name context in basis term {term_src!r}")
        if node.id in _ALLOWED_AST_CALLS or (concept_registry is not None and node.id in concept_registry):
            raise ValueError(f"Function/concept identifier {node.id!r} cannot be used as bare variable in {term_src!r}")
        if node.id not in env:
            raise KeyError(f"Unknown feature {node.id!r} in basis term {term_src!r}")
        return env[node.id]

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(
            node.operand,
            env,
            term_src,
            strict,
            concept_registry=concept_registry,
            executed_concepts=executed_concepts,
            concept_param_bindings=concept_param_bindings,
            _call_stack=_call_stack,
        )
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ValueError(f"Unsupported unary operator {type(node.op).__name__} in {term_src!r}")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(
            node.left,
            env,
            term_src,
            strict,
            concept_registry=concept_registry,
            executed_concepts=executed_concepts,
            concept_param_bindings=concept_param_bindings,
            _call_stack=_call_stack,
        )
        right = _eval_ast_node(
            node.right,
            env,
            term_src,
            strict,
            concept_registry=concept_registry,
            executed_concepts=executed_concepts,
            concept_param_bindings=concept_param_bindings,
            _call_stack=_call_stack,
        )
        if isinstance(node.op, ast.Add):
            res = left + right
        elif isinstance(node.op, ast.Sub):
            res = left - right
        elif isinstance(node.op, ast.Mult):
            res = left * right
        elif isinstance(node.op, ast.Div):
            if not strict:
                return _safe_div(left, right)
            if np.any(np.abs(right) < _STRICT_DENOM_EPS):
                raise ValueError(f"Division requires |denominator| >= {_STRICT_DENOM_EPS:g} in {term_src!r}")
            return np.divide(left, right)
        elif isinstance(node.op, ast.Pow):
            return np.power(left, right) if strict else _safe_pow(left, right)
        else:
            raise ValueError(f"Unsupported binary operator {type(node.op).__name__} in {term_src!r}")
        if strict:
            return res
        if isinstance(res, np.ndarray):
            return np.clip(res, -_VALUE_CLIP, _VALUE_CLIP)
        return float(max(-_VALUE_CLIP, min(_VALUE_CLIP, float(res))))

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError(f"Disallowed function call {type(node.func).__name__!r} in basis term {term_src!r}")
        if node.keywords:
            raise ValueError(f"Keyword arguments disallowed in basis term {term_src!r}")
        fn = node.func.id
        args = [
            _eval_ast_node(
                a,
                env,
                term_src,
                strict,
                concept_registry=concept_registry,
                executed_concepts=executed_concepts,
                concept_param_bindings=concept_param_bindings,
                _call_stack=_call_stack,
            )
            for a in node.args
        ]
        if fn in _ALLOWED_AST_CALLS:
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
                if strict and np.any(np.asarray(x) < 0.0):
                    raise ValueError(f"sqrt() requires nonnegative input in {term_src!r}")
                out = np.sqrt(x if strict else np.maximum(x, 0.0))
            elif fn == "log1p":
                if strict and np.any(np.asarray(x) <= -1.0):
                    raise ValueError(f"log1p() requires input greater than -1 in {term_src!r}")
                out = np.log1p(x if strict else np.maximum(x, -1.0 + _DENOM_EPS))
            elif fn == "exp":
                out = np.exp(x if strict else np.clip(x, -40.0, 40.0))
            elif fn == "tanh":
                out = np.tanh(x)
            elif fn == "sin":
                out = np.sin(x)
            elif fn == "cos":
                out = np.cos(x)
            else:
                raise ValueError(f"Unhandled safe function {fn!r}")
            return np.asarray(out, dtype=float) if is_arr else float(out)

        # Executable Concept Call (`U2.0` / `G3` — recursive tracing with cycle, depth, status, version, scope & guard)
        if concept_registry is None or fn not in concept_registry:
            raise ValueError(f"Disallowed or unknown concept call {fn!r} in basis term {term_src!r}")
        contract = concept_registry[fn]
        if fn in _call_stack or len(_call_stack) >= _MAX_CONCEPT_CALL_DEPTH:
            raise ValueError(f"Concept call cycle or max depth ({_MAX_CONCEPT_CALL_DEPTH}) exceeded: {(*_call_stack, fn)!r}")
        if (
            contract.epistemic_status in {"refuted", "deprecated", "archived"}
            or contract.lifecycle_state in {"deprecated", "archived"}
            or (strict and not contract.is_executable)
        ):
            raise ValueError(
                f"Concept {fn!r} (status={contract.epistemic_status!r}, lifecycle={contract.lifecycle_state!r}) is not executable"
            )
        validate_concept_call_arity_and_values(
            contract,
            args,
            check_finite=strict,
            term_src=term_src,
        )
        for dep_cid, req_ver in contract.dependency_concept_versions.items():
            if dep_cid not in concept_registry:
                raise ValueError(f"Concept {fn!r} missing required sub-concept {dep_cid!r}")
            dep_c = concept_registry[dep_cid]
            if (
                dep_c.epistemic_status in {"refuted", "deprecated", "archived"}
                or dep_c.lifecycle_state in {"deprecated", "archived"}
                or (strict and not dep_c.is_executable)
            ):
                raise ValueError(
                    f"Sub-concept {dep_cid!r} of {fn!r} has non-executable status {dep_c.epistemic_status!r}/{dep_c.lifecycle_state!r}"
                )
            if int(dep_c.version) != int(req_ver):
                raise ValueError(
                    f"Concept {fn!r} requires {dep_cid!r}@v{req_ver}, but live version is v{dep_c.version}"
                )

        c_env: dict[str, Any] = {}
        any_arr = False
        arr_len: int | None = None
        for r_name, arg_val in zip(contract.input_roles, args):
            if isinstance(arg_val, np.ndarray):
                arr_v = np.asarray(arg_val, dtype=float)
                if arr_v.ndim == 1:
                    any_arr = True
                    arr_len = arr_v.shape[0]
                c_env[r_name] = arr_v
            else:
                c_env[r_name] = float(arg_val)

        local_overrides = (
            concept_param_bindings.get(fn)
            if isinstance(concept_param_bindings, dict) and isinstance(concept_param_bindings.get(fn), dict)
            else None
        )
        for p_name in contract.parameter_names:
            p_scope = contract.parameter_scopes.get(p_name, "shared")
            if p_scope in {"domain", "instance"} and local_overrides is not None and p_name in local_overrides:
                raw_ov = local_overrides[p_name]
                if isinstance(raw_ov, bool) or not isinstance(raw_ov, (int, float, np.floating, np.integer)) or not math.isfinite(float(raw_ov)):
                    raise ValueError(f"Concept {fn!r} non-finite {p_scope} override for {p_name!r}")
                fv = float(raw_ov)
                lo, hi = contract.parameter_constraints.get(p_name, (None, None))
                if (lo is not None and fv < lo - 1e-12) or (hi is not None and fv > hi + 1e-12):
                    raise ValueError(f"Concept {fn!r} {p_scope} override {p_name!r}={fv} violates bounds {(lo, hi)!r}")
                c_env[p_name] = fv
            elif p_name in contract.parameter_values:
                c_env[p_name] = float(contract.parameter_values[p_name])
            else:
                raise ValueError(f"Concept {fn!r} missing value for parameter {p_name!r} (scope={p_scope!r})")

        if contract.applicability_guard:
            _eval_concept_guard_on_env(contract.applicability_guard, c_env, fn)

        if executed_concepts is not None:
            if fn in executed_concepts and executed_concepts[fn] != int(contract.version):
                raise ValueError(f"Conflicting executed versions for concept {fn!r}")
            executed_concepts[fn] = int(contract.version)

        c_tree = _parse_basis_term(contract.body_ir)
        c_out = _eval_ast_node(
            c_tree,
            c_env,
            f"concept:{fn}:{contract.body_ir}",
            strict,
            concept_registry=concept_registry,
            executed_concepts=executed_concepts,
            concept_param_bindings=concept_param_bindings,
            _call_stack=(*_call_stack, fn),
        )
        if any_arr and arr_len is not None and not isinstance(c_out, np.ndarray):
            return np.full(arr_len, float(c_out), dtype=float)
        return np.asarray(c_out, dtype=float) if any_arr else float(c_out)

    raise ValueError(f"Disallowed AST construct {type(node).__name__} in basis term {term_src!r}")


@lru_cache(maxsize=4096)
def _parse_basis_term(term: str) -> ast.Expression:
    return ast.parse(term, mode="eval")


def _eval_concept_call(
    fn: str,
    args: list[Any],
    term_src: str,
    strict: bool,
    concept_registry: dict[str, ConceptContract] | None,
    executed_concepts: dict[str, int] | None,
    concept_param_bindings: dict[str, dict[str, float]] | None,
    _call_stack: tuple[str, ...],
) -> Any:
    if concept_registry is None or fn not in concept_registry:
        raise ValueError(f"Disallowed or unknown concept call {fn!r} in basis term {term_src!r}")
    contract = concept_registry[fn]
    if fn in _call_stack or len(_call_stack) >= _MAX_CONCEPT_CALL_DEPTH:
        raise ValueError(f"Concept call cycle or max depth ({_MAX_CONCEPT_CALL_DEPTH}) exceeded: {(*_call_stack, fn)!r}")
    if (
        contract.epistemic_status in {"refuted", "deprecated", "archived"}
        or contract.lifecycle_state in {"deprecated", "archived"}
        or (strict and not contract.is_executable)
    ):
        raise ValueError(
            f"Concept {fn!r} (status={contract.epistemic_status!r}, lifecycle={contract.lifecycle_state!r}) is not executable"
        )
    validate_concept_call_arity_and_values(
        contract,
        args,
        check_finite=strict,
        term_src=term_src,
    )
    for dep_cid, req_ver in contract.dependency_concept_versions.items():
        if dep_cid not in concept_registry:
            raise ValueError(f"Concept {fn!r} missing required sub-concept {dep_cid!r}")
        dep_c = concept_registry[dep_cid]
        if (
            dep_c.epistemic_status in {"refuted", "deprecated", "archived"}
            or dep_c.lifecycle_state in {"deprecated", "archived"}
            or (strict and not dep_c.is_executable)
        ):
            raise ValueError(
                f"Sub-concept {dep_cid!r} of {fn!r} has non-executable status {dep_c.epistemic_status!r}/{dep_c.lifecycle_state!r}"
            )
        if int(dep_c.version) != int(req_ver):
            raise ValueError(
                f"Concept {fn!r} requires {dep_cid!r}@v{req_ver}, but live version is v{dep_c.version}"
            )

    c_env: dict[str, Any] = {}
    any_arr = False
    arr_len: int | None = None
    for r_name, arg_val in zip(contract.input_roles, args):
        if isinstance(arg_val, np.ndarray):
            arr_v = arg_val if (type(arg_val) is np.ndarray and arg_val.dtype == np.float64) else np.asarray(arg_val, dtype=float)
            if arr_v.ndim == 1:
                any_arr = True
                arr_len = arr_v.shape[0]
            c_env[r_name] = arr_v
        else:
            c_env[r_name] = float(arg_val)

    local_overrides = (
        concept_param_bindings.get(fn)
        if isinstance(concept_param_bindings, dict) and isinstance(concept_param_bindings.get(fn), dict)
        else None
    )
    for p_name in contract.parameter_names:
        p_scope = contract.parameter_scopes.get(p_name, "shared")
        if p_scope in {"domain", "instance"} and local_overrides is not None and p_name in local_overrides:
            raw_ov = local_overrides[p_name]
            if isinstance(raw_ov, bool) or not isinstance(raw_ov, (int, float, np.floating, np.integer)) or not math.isfinite(float(raw_ov)):
                raise ValueError(f"Concept {fn!r} non-finite {p_scope} override for {p_name!r}")
            fv = float(raw_ov)
            lo, hi = contract.parameter_constraints.get(p_name, (None, None))
            if (lo is not None and fv < lo - 1e-12) or (hi is not None and fv > hi + 1e-12):
                raise ValueError(f"Concept {fn!r} {p_scope} override {p_name!r}={fv} violates bounds {(lo, hi)!r}")
            c_env[p_name] = fv
        elif p_name in contract.parameter_values:
            c_env[p_name] = float(contract.parameter_values[p_name])
        else:
            raise ValueError(f"Concept {fn!r} missing value for parameter {p_name!r} (scope={p_scope!r})")

    if contract.applicability_guard:
        _eval_concept_guard_on_env(contract.applicability_guard, c_env, fn)

    if executed_concepts is not None:
        if fn in executed_concepts and executed_concepts[fn] != int(contract.version):
            raise ValueError(f"Conflicting executed versions for concept {fn!r}")
        executed_concepts[fn] = int(contract.version)

    c_eval = _compile_basis_term(contract.body_ir.strip())
    c_out = c_eval(
        c_env,
        f"concept:{fn}:{contract.body_ir}",
        strict,
        concept_registry,
        executed_concepts,
        concept_param_bindings,
        (*_call_stack, fn),
    )
    if any_arr and arr_len is not None and not isinstance(c_out, np.ndarray):
        return np.full(arr_len, float(c_out), dtype=float)
    return (c_out if (isinstance(c_out, np.ndarray) and c_out.dtype == np.float64) else np.asarray(c_out, dtype=float)) if any_arr else float(c_out)


@lru_cache(maxsize=4096)
def _compile_basis_term(term_stripped: str):
    """Compile a strictly AST-whitelisted expression into a flat pre-dispatched closure (ZERO `eval()`)."""
    parsed = _parse_basis_term(term_stripped)

    def _compile_node(node: ast.AST):
        if isinstance(node, ast.Expression):
            return _compile_node(node.body)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                bad_val = node.value
                def _bad_const(env, src, strict, creg, exec_c, cpb, cstack):
                    raise ValueError(f"Unsupported literal {bad_val!r} in basis term {src!r}")
                return _bad_const
            fval = float(node.value)
            if math.isfinite(fval):
                def _const_ok(env, src, strict, creg, exec_c, cpb, cstack):
                    return fval
                return _const_ok
            def _const_nf(env, src, strict, creg, exec_c, cpb, cstack):
                return _require_finite(fval, src) if strict else fval
            return _const_nf

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                def _bad_ctx(env, src, strict, creg, exec_c, cpb, cstack):
                    raise ValueError(f"Unsupported Name context in basis term {src!r}")
                return _bad_ctx
            name = node.id
            if name in _ALLOWED_AST_CALLS:
                def _bad_fn_name(env, src, strict, creg, exec_c, cpb, cstack):
                    raise ValueError(f"Function/concept identifier {name!r} cannot be used as bare variable in {src!r}")
                return _bad_fn_name
            def _load_name(env, src, strict, creg, exec_c, cpb, cstack):
                if creg is not None and name in creg:
                    raise ValueError(f"Function/concept identifier {name!r} cannot be used as bare variable in {src!r}")
                if name not in env:
                    raise KeyError(f"Unknown feature {name!r} in basis term {src!r}")
                val = env[name]
                return _require_finite(val, src) if strict else val
            return _load_name

        if isinstance(node, ast.UnaryOp):
            sub = _compile_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                def _uadd(env, src, strict, creg, exec_c, cpb, cstack):
                    return +sub(env, src, strict, creg, exec_c, cpb, cstack)
                return _uadd
            if isinstance(node.op, ast.USub):
                def _usub(env, src, strict, creg, exec_c, cpb, cstack):
                    return -sub(env, src, strict, creg, exec_c, cpb, cstack)
                return _usub
            op_name = type(node.op).__name__
            def _bad_uop(env, src, strict, creg, exec_c, cpb, cstack):
                raise ValueError(f"Unsupported unary operator {op_name} in {src!r}")
            return _bad_uop

        if isinstance(node, ast.BinOp):
            lf = _compile_node(node.left)
            rf = _compile_node(node.right)
            if isinstance(node.op, ast.Add):
                def _add(env, src, strict, creg, exec_c, cpb, cstack):
                    res = lf(env, src, strict, creg, exec_c, cpb, cstack) + rf(env, src, strict, creg, exec_c, cpb, cstack)
                    if strict:
                        return _require_finite(res, src)
                    return np.clip(res, -_VALUE_CLIP, _VALUE_CLIP) if isinstance(res, np.ndarray) else float(max(-_VALUE_CLIP, min(_VALUE_CLIP, float(res))))
                return _add
            if isinstance(node.op, ast.Sub):
                def _sub(env, src, strict, creg, exec_c, cpb, cstack):
                    res = lf(env, src, strict, creg, exec_c, cpb, cstack) - rf(env, src, strict, creg, exec_c, cpb, cstack)
                    if strict:
                        return _require_finite(res, src)
                    return np.clip(res, -_VALUE_CLIP, _VALUE_CLIP) if isinstance(res, np.ndarray) else float(max(-_VALUE_CLIP, min(_VALUE_CLIP, float(res))))
                return _sub
            if isinstance(node.op, ast.Mult):
                def _mul(env, src, strict, creg, exec_c, cpb, cstack):
                    res = lf(env, src, strict, creg, exec_c, cpb, cstack) * rf(env, src, strict, creg, exec_c, cpb, cstack)
                    if strict:
                        return _require_finite(res, src)
                    return np.clip(res, -_VALUE_CLIP, _VALUE_CLIP) if isinstance(res, np.ndarray) else float(max(-_VALUE_CLIP, min(_VALUE_CLIP, float(res))))
                return _mul
            if isinstance(node.op, ast.Div):
                def _div(env, src, strict, creg, exec_c, cpb, cstack):
                    left = lf(env, src, strict, creg, exec_c, cpb, cstack)
                    right = rf(env, src, strict, creg, exec_c, cpb, cstack)
                    if not strict:
                        return _safe_div(left, right)
                    if isinstance(right, np.ndarray):
                        if (np.abs(right) < _STRICT_DENOM_EPS).any():
                            raise ValueError(f"Division requires |denominator| >= {_STRICT_DENOM_EPS:g} in {src!r}")
                    elif abs(float(right)) < _STRICT_DENOM_EPS:
                        raise ValueError(f"Division requires |denominator| >= {_STRICT_DENOM_EPS:g} in {src!r}")
                    return _require_finite(np.divide(left, right), src)
                return _div
            if isinstance(node.op, ast.Pow):
                def _pow(env, src, strict, creg, exec_c, cpb, cstack):
                    left = lf(env, src, strict, creg, exec_c, cpb, cstack)
                    right = rf(env, src, strict, creg, exec_c, cpb, cstack)
                    return _require_finite(np.power(left, right), src) if strict else _safe_pow(left, right)
                return _pow
            op_name = type(node.op).__name__
            def _bad_bop(env, src, strict, creg, exec_c, cpb, cstack):
                raise ValueError(f"Unsupported binary operator {op_name} in {src!r}")
            return _bad_bop

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                ft = type(node.func).__name__
                def _bad_callee(env, src, strict, creg, exec_c, cpb, cstack):
                    raise ValueError(f"Disallowed function call {ft!r} in basis term {src!r}")
                return _bad_callee
            if node.keywords:
                def _bad_kw(env, src, strict, creg, exec_c, cpb, cstack):
                    raise ValueError(f"Keyword arguments disallowed in basis term {src!r}")
                return _bad_kw
            fn = node.func.id
            arg_fns = tuple(_compile_node(a) for a in node.args)
            if fn in _ALLOWED_AST_CALLS:
                if fn in {"maximum", "minimum"}:
                    if len(arg_fns) != 2:
                        def _bad_arity2(env, src, strict, creg, exec_c, cpb, cstack):
                            raise ValueError(f"{fn}() expects exactly 2 arguments in {src!r}")
                        return _bad_arity2
                    a0, a1 = arg_fns
                    np_fn = np.maximum if fn == "maximum" else np.minimum
                    def _call_minmax(env, src, strict, creg, exec_c, cpb, cstack):
                        out = np_fn(a0(env, src, strict, creg, exec_c, cpb, cstack), a1(env, src, strict, creg, exec_c, cpb, cstack))
                        res = out if isinstance(out, np.ndarray) else float(out)
                        return _require_finite(res, src) if strict else res
                    return _call_minmax
                if len(arg_fns) != 1:
                    def _bad_arity1(env, src, strict, creg, exec_c, cpb, cstack):
                        raise ValueError(f"{fn}() expects exactly 1 argument in {src!r}")
                    return _bad_arity1
                a0 = arg_fns[0]
                if fn == "abs":
                    def _call_abs(env, src, strict, creg, exec_c, cpb, cstack):
                        x = a0(env, src, strict, creg, exec_c, cpb, cstack)
                        if isinstance(x, np.ndarray):
                            out = np.abs(x)
                            return _require_finite(out, src) if strict else out
                        out = abs(float(x))
                        return _require_finite(out, src) if strict else out
                    return _call_abs
                if fn == "sqrt":
                    def _call_sqrt(env, src, strict, creg, exec_c, cpb, cstack):
                        x = a0(env, src, strict, creg, exec_c, cpb, cstack)
                        if isinstance(x, np.ndarray):
                            if strict and (x < 0.0).any():
                                raise ValueError(f"sqrt() requires nonnegative input in {src!r}")
                            out = np.sqrt(x if strict else np.maximum(x, 0.0))
                            return _require_finite(out, src) if strict else out
                        fx = float(x)
                        if strict and fx < 0.0:
                            raise ValueError(f"sqrt() requires nonnegative input in {src!r}")
                        out = math.sqrt(fx if strict else max(fx, 0.0))
                        return _require_finite(out, src) if strict else out
                    return _call_sqrt
                if fn == "log1p":
                    def _call_log1p(env, src, strict, creg, exec_c, cpb, cstack):
                        x = a0(env, src, strict, creg, exec_c, cpb, cstack)
                        if isinstance(x, np.ndarray):
                            if strict and (x <= -1.0).any():
                                raise ValueError(f"log1p() requires input greater than -1 in {src!r}")
                            out = np.log1p(x if strict else np.maximum(x, -1.0 + _DENOM_EPS))
                            return _require_finite(out, src) if strict else out
                        fx = float(x)
                        if strict and fx <= -1.0:
                            raise ValueError(f"log1p() requires input greater than -1 in {src!r}")
                        out = math.log1p(fx if strict else max(fx, -1.0 + _DENOM_EPS))
                        return _require_finite(out, src) if strict else out
                    return _call_log1p
                if fn == "exp":
                    def _call_exp(env, src, strict, creg, exec_c, cpb, cstack):
                        x = a0(env, src, strict, creg, exec_c, cpb, cstack)
                        if isinstance(x, np.ndarray):
                            out = np.exp(x if strict else np.clip(x, -40.0, 40.0))
                            return _require_finite(out, src) if strict else out
                        out = float(np.exp(float(x) if strict else max(-40.0, min(40.0, float(x)))))
                        return _require_finite(out, src) if strict else out
                    return _call_exp
                np_unary = {"tanh": np.tanh, "sin": np.sin, "cos": np.cos}[fn]
                def _call_unary(env, src, strict, creg, exec_c, cpb, cstack):
                    x = a0(env, src, strict, creg, exec_c, cpb, cstack)
                    is_arr = isinstance(x, np.ndarray)
                    out = np_unary(x)
                    res = out if is_arr else float(out)
                    return _require_finite(res, src) if strict else res
                return _call_unary

            def _call_concept(env, src, strict, creg, exec_c, cpb, cstack):
                args = [af(env, src, strict, creg, exec_c, cpb, cstack) for af in arg_fns]
                res = _eval_concept_call(fn, args, src, strict, creg, exec_c, cpb, cstack)
                return _require_finite(res, src) if strict else res
            return _call_concept

        nt = type(node).__name__
        def _bad_ast(env, src, strict, creg, exec_c, cpb, cstack):
            raise ValueError(f"Disallowed AST construct {nt} in basis term {src!r}")
        return _bad_ast

    return _compile_node(parsed)


def evaluate_basis_term(
    term: str,
    feature_dict: dict[str, Any],
    *,
    strict: bool = True,
    concept_registry: dict[str, ConceptContract] | None = None,
    executed_concepts: dict[str, int] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
) -> np.ndarray | float:
    """Safely evaluate one symbolic basis term via strict `ast.parse` whitelist (NEVER raw `eval()`).

    Supports scalar dicts (`dict[str, float]`) -> `float`, array dicts (`dict[str, np.ndarray]`) -> `np.ndarray`,
    and recursive `ConceptContract` calls recording executed `(concept_id, version)` receipts (`U2.0` / `G3`).
    """
    if not isinstance(term, str) or not term.strip():
        raise ValueError("Basis term must be a non-empty string")
    compiled = _compile_basis_term(term.strip())

    vector_len: int | None = None
    env: dict[str, Any] = {}
    for k, v in feature_dict.items():
        if isinstance(v, np.ndarray):
            arr = v if (type(v) is np.ndarray and v.dtype == np.float64) else np.asarray(v, dtype=float)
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

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        raw = compiled(
            env,
            term,
            strict,
            concept_registry,
            executed_concepts,
            concept_param_bindings,
            (),
        )
    if vector_len is not None:
        if isinstance(raw, np.ndarray):
            if strict:
                return raw if raw.dtype == np.float64 else np.asarray(raw, dtype=float)
            return np.nan_to_num(np.asarray(raw, dtype=float), nan=0.0, posinf=_VALUE_CLIP, neginf=-_VALUE_CLIP)
        return np.full(vector_len, float(raw), dtype=float)
    if isinstance(raw, np.ndarray):
        return float(raw.item()) if raw.ndim == 0 else np.asarray(raw, dtype=float)
    val = float(raw)
    return val if strict or math.isfinite(val) else 0.0


def extract_basis_variables(basis_terms: list[str]) -> list[str]:
    """Return ordered unique variable names referenced across `basis_terms` (excluding function/concept call targets)."""
    seen: list[str] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.Call):
            for arg in node.args:
                _visit(arg)
            return
        if isinstance(node, ast.Name):
            if node.id not in _ALLOWED_AST_CALLS and node.id not in seen:
                seen.append(node.id)
            return
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for term in basis_terms:
        parsed = _parse_basis_term(term.strip())
        _visit(parsed)
    return seen


def extract_called_concepts(basis_terms: list[str] | tuple[str, ...]) -> list[str]:
    """Return ordered unique non-primitive `concept_id` call targets referenced across `basis_terms` (`U2.0`)."""
    seen: list[str] = []
    for term in basis_terms:
        if not isinstance(term, str) or not term.strip():
            continue
        try:
            parsed = _parse_basis_term(term.strip())
        except (SyntaxError, ValueError, RecursionError):
            continue
        for sub in ast.walk(parsed):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                fn = sub.func.id
                if fn not in _ALLOWED_AST_CALLS and fn not in seen:
                    seen.append(fn)
    return seen


def extract_node_called_concepts(node: TheoryNode, *, include_bindings: bool = True) -> list[str]:
    """Collect all `concept_id`s referenced in `node`'s basis, symbolic mechanism, or structural equations."""
    if node.layer_role == "concept":
        raw_cc = node.metadata.get("concept_contract")
        if isinstance(raw_cc, dict):
            if not include_bindings:
                return extract_called_concepts([raw_cc.get("body_ir", "")])
            return sorted(str(k) for k in (raw_cc.get("dependency_concept_versions") or {}).keys())
        if isinstance(raw_cc, ConceptContract):
            if not include_bindings:
                return extract_called_concepts([raw_cc.body_ir])
            return sorted(raw_cc.dependency_concept_versions.keys())
        return []
    exprs: list[str] = list(node.basis_terms)
    sym = node.metadata.get("symbolic_mechanism")
    if isinstance(sym, SymbolicMechanism):
        exprs.append(sym.expression)
    elif isinstance(sym, dict) and isinstance(sym.get("expression"), str):
        exprs.append(sym["expression"])
    eqs = node.metadata.get("structural_equations")
    if isinstance(eqs, dict):
        for spec in eqs.values():
            if isinstance(spec, str):
                exprs.append(spec)
            elif isinstance(spec, dict):
                exprs.extend(str(t) for t in (spec.get("basis_terms") or ()))
    called = extract_called_concepts(exprs)
    if not include_bindings:
        return called
    for b_cid in (node.metadata.get("bound_concept_versions") or {}).keys():
        if str(b_cid) not in called:
            called.append(str(b_cid))
    return called


def _decode_theory_node(data: dict[str, Any]) -> TheoryNode:
    metadata = data.get("metadata") or {}
    equations = metadata.get("structural_equations")
    if equations is None or isinstance(equations, dict):
        return TheoryNode.from_dict(data)
    if isinstance(equations, (list, tuple)):
        targets = [str(pair[0]) for pair in equations if isinstance(pair, (list, tuple)) and len(pair) == 2]
        if len(set(targets)) == len(equations):
            try:
                return TheoryNode.from_dict({**data, "metadata": {**metadata, "structural_equations": list(equations)}})
            except json.JSONDecodeError:
                pass
    # Preserve invalid declarations for prediction without passing them to dict-based consumers.
    return TheoryNode.from_dict({**data, "metadata": {
        **metadata, "structural_equations": None, "invalid_structural_equations": equations,
    }})


def _execute_structural_equations(
    equations: Any,
    env: dict[str, np.ndarray],
    role_map: dict[str, str],
    n_rows: int,
    intervened_var: str | None,
    *,
    strict: bool,
    concept_registry: dict[str, ConceptContract] | None = None,
    executed_concepts: dict[str, int] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
) -> np.ndarray | None:
    if isinstance(equations, dict):
        declarations = equations.items()
    elif isinstance(equations, (list, tuple)):
        declarations = equations
    else:
        raise ValueError("Structural equations must be a mapping or sequence of pairs")

    aliases: dict[str, list[str]] = {}
    for role, feature in role_map.items():
        aliases.setdefault(feature, []).append(role)

    def bind(variable: str, values: np.ndarray) -> None:
        if role_map.get(variable, variable) == variable:
            env[variable] = values
        for role in aliases.get(variable, ()):
            env[role] = values

    physical_features = set(env)
    observed = env.copy()
    for role, feature in sorted(role_map.items()):
        if role in env:
            observed.setdefault(feature, env[role])
    env.clear()
    for variable, values in observed.items():
        bind(variable, values)

    assignments: dict[str, tuple[list[str], np.ndarray | None]] = {}
    dependencies: dict[str, set[str]] = {}
    for declaration in declarations:
        if not isinstance(declaration, (tuple, list)) or len(declaration) != 2:
            raise ValueError("Each structural equation must be a target and specification pair")
        target_var, spec = declaration
        if not isinstance(target_var, str) or not target_var.isidentifier():
            raise ValueError(f"Invalid structural equation target {target_var!r}")
        target = role_map.get(target_var, target_var)
        if target in assignments:
            raise ValueError(f"Duplicate structural equation target {target!r}")
        if isinstance(spec, str):
            terms, weights = [spec], None
        elif isinstance(spec, dict):
            terms = list(spec.get("basis_terms") or [])
            weights = np.asarray(spec.get("weights") or [], dtype=float)
            if weights.shape != (len(terms),):
                raise ValueError(f"Invalid structural equation weights for {target_var!r}")
        else:
            raise ValueError(f"Invalid structural equation for {target_var!r}")
        if not terms or any(not isinstance(term, str) or not term.strip() for term in terms):
            raise ValueError(f"Invalid structural equation terms for {target_var!r}")
        assignments[target] = (terms, weights)
        dependencies[target] = {role_map.get(name, name) for name in extract_basis_variables(terms)}

    graph = TopologicalSorter()
    for target in sorted(dependencies):
        unknown = dependencies[target] - assignments.keys() - observed.keys()
        if unknown:
            raise ValueError(f"Unresolved structural equation dependencies for {target!r}: {sorted(unknown)}")
        graph.add(target, *sorted(dependencies[target] & assignments.keys()))
    try:
        execution_order = tuple(graph.static_order())
    except CycleError as exc:
        raise ValueError(f"Structural equation cycle: {exc.args[1]}") from exc

    # Interventions name observed columns when role and physical names overlap.
    intervention = intervened_var
    if intervention is not None and (intervention not in physical_features or intervention not in aliases):
        intervention = role_map.get(intervention, intervention)
    output = role_map.get("Y", "Y")
    prediction = None
    for target in execution_order:
        if target == intervention:
            if target not in observed:
                raise ValueError(f"Missing observed intervention value for {target!r}")
            values = observed[target]
        else:
            terms, weights = assignments[target]
            cols = [
                np.broadcast_to(
                    evaluate_basis_term(
                        term,
                        env,
                        strict=strict,
                        concept_registry=concept_registry,
                        executed_concepts=executed_concepts,
                        concept_param_bindings=concept_param_bindings,
                    ),
                    (n_rows,),
                )
                for term in terms
            ]
            values = cols[0] if weights is None else np.column_stack(cols) @ weights
        if strict:
            _require_finite(values, f"structural equation for {target!r}")
        bind(target, values)
        if target == output:
            prediction = values
    return prediction


def _rewrite_ast_names(node: ast.AST, var_map: dict[str, str]) -> ast.AST:
    node_copy = deepcopy(node)

    def _visit(sub: ast.AST) -> None:
        if isinstance(sub, ast.Call):
            for arg in sub.args:
                _visit(arg)
            return
        if isinstance(sub, ast.Name) and sub.id in var_map:
            sub.id = var_map[sub.id]
            return
        for child in ast.iter_child_nodes(sub):
            _visit(child)

    _visit(node_copy)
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
        env.update({str(role): env[feature] for role, feature in feature_role_map.items() if feature in env})
    return env


def evaluate_basis_matrix(
    basis_terms: list[str],
    feature_names: tuple[str, ...] | list[str],
    x_rows: Any,
    feature_role_map: dict[str, str] | None = None,
    *,
    strict: bool = True,
    concept_registry: dict[str, ConceptContract] | None = None,
    executed_concepts: dict[str, int] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
) -> np.ndarray:
    """Evaluate `basis_terms` on `(N, D)` `x_rows`, returning `(N, M)` design matrix."""
    x_arr = np.asarray(x_rows, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    n_rows = x_arr.shape[0]
    if not basis_terms or n_rows == 0:
        return np.zeros((n_rows, len(basis_terms)), dtype=float)
    env = build_feature_env(feature_names, x_arr, feature_role_map=feature_role_map)
    cols = [
        np.asarray(
            evaluate_basis_term(
                t,
                env,
                strict=strict,
                concept_registry=concept_registry,
                executed_concepts=executed_concepts,
                concept_param_bindings=concept_param_bindings,
            ),
            dtype=float,
        ).reshape(n_rows)
        for t in basis_terms
    ]
    return np.column_stack(cols)


def _linear_parameter_degree(node: ast.AST, parameter_names: set[str]) -> int:
    """Check that the declared linear parameters enter the expression jointly affinely."""
    if isinstance(node, ast.Name):
        return int(node.id in parameter_names)
    if isinstance(node, ast.UnaryOp):
        return _linear_parameter_degree(node.operand, parameter_names)
    if isinstance(node, ast.BinOp):
        left = _linear_parameter_degree(node.left, parameter_names)
        right = _linear_parameter_degree(node.right, parameter_names)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return max(left, right)
        if isinstance(node.op, ast.Mult):
            return left + right
        if isinstance(node.op, ast.Div) and right == 0:
            return left
        return 2 if left or right else 0
    if isinstance(node, ast.Call):
        return 2 if any(_linear_parameter_degree(arg, parameter_names) for arg in node.args) else 0
    return 2 if any(_linear_parameter_degree(child, parameter_names) for child in ast.iter_child_nodes(node)) else 0


def fit_symbolic_mechanism(
    mechanism: SymbolicMechanism,
    feature_names: tuple[str, ...] | list[str],
    x_rows: Any,
    y_values: Any,
    feature_role_map: dict[str, str] | None = None,
    *,
    residual_scale: np.ndarray | None = None,
    concept_registry: dict[str, ConceptContract] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
) -> SymbolicMechanism:
    """Fit a whitelisted expression by projecting out its affine parameters at each nonlinear trial."""
    from scipy.optimize import least_squares, lsq_linear

    x = np.asarray(x_rows, dtype=float)
    y = np.asarray(y_values, dtype=float)
    if x.ndim != 2 or x.shape != (y.size, len(feature_names)) or y.ndim != 1 or not y.size:
        raise ValueError("Symbolic fitting requires a nonempty aligned observation batch")
    _require_finite(x, "symbolic fitting features")
    _require_finite(y, "symbolic fitting targets")
    row_scale = np.ones_like(y) if residual_scale is None else np.asarray(residual_scale, dtype=float)
    if row_scale.shape != y.shape or not np.all(np.isfinite(row_scale) & (row_scale > 0)):
        raise ValueError("Symbolic fitting requires one positive finite residual scale per row")
    features = build_feature_env(feature_names, x, feature_role_map)
    linear = tuple(mechanism.linear_parameters)
    nonlinear = tuple(mechanism.nonlinear_parameters)
    parameters = (*linear, *nonlinear)
    if set(parameters) & set(features):
        raise ValueError("Symbolic parameters cannot shadow observed features or feature roles")
    expression = mechanism.expression
    ast_expr = _parse_basis_term(expression.strip())
    variables = set(extract_basis_variables([expression]))
    if variables - (set(features) | set(parameters)):
        raise ValueError("Symbolic expression references unknown variables")
    if set(parameters) - variables:
        raise ValueError("Every declared parameter must occur in the symbolic expression")
    if _linear_parameter_degree(ast_expr.body, set(linear)) > 1:
        raise ValueError("Declared linear parameters must enter the expression jointly affinely")

    def bounds(names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        limits = [mechanism.parameter_constraints.get(name, (None, None)) for name in names]
        return (
            np.array([-np.inf if low is None else low for low, _ in limits], dtype=float),
            np.array([np.inf if high is None else high for _, high in limits], dtype=float),
        )

    linear_low, linear_high = bounds(linear)
    nonlinear_low, nonlinear_high = bounds(nonlinear)
    linear_free = linear_low < linear_high
    nonlinear_free = nonlinear_low < nonlinear_high
    nonlinear_seed = np.clip(
        np.array([mechanism.parameter_values.get(name, 0.0) for name in nonlinear], dtype=float),
        nonlinear_low, nonlinear_high,
    )

    def projected_fit(free_params: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
        nonlinear_params = nonlinear_seed.copy()
        nonlinear_params[nonlinear_free] = free_params
        fitted = dict(zip(nonlinear, map(float, nonlinear_params)))
        env = {**features, **fitted, **dict.fromkeys(linear, 0.0)}
        offset = np.broadcast_to(
            evaluate_basis_term(
                expression,
                env,
                concept_registry=concept_registry,
                concept_param_bindings=concept_param_bindings,
            ),
            y.shape,
        )
        linear_params = linear_low.copy()
        if linear:
            columns = [
                np.broadcast_to(
                    evaluate_basis_term(
                        expression,
                        {**env, name: 1.0},
                        concept_registry=concept_registry,
                        concept_param_bindings=concept_param_bindings,
                    ),
                    y.shape,
                )
                - offset
                for name in linear
            ]
            design = np.column_stack(columns)
            target = y - offset - design[:, ~linear_free] @ linear_params[~linear_free]
            if np.any(linear_free):
                design_free = design[:, linear_free] * row_scale[:, None]
                target = target * row_scale
                low, high = linear_low[linear_free], linear_high[linear_free]
                if np.any(np.isfinite(low)) or np.any(np.isfinite(high)):
                    solution = lsq_linear(design_free, target, bounds=(low, high), method="bvls")
                    if not solution.success:
                        raise ValueError("Bounded linear projection did not converge")
                    linear_params[linear_free] = solution.x
                else:
                    linear_params[linear_free] = np.linalg.lstsq(design_free, target, rcond=None)[0]
        fitted.update(zip(linear, map(float, linear_params)))
        prediction = np.broadcast_to(
            evaluate_basis_term(
                expression,
                {**features, **fitted},
                concept_registry=concept_registry,
                concept_param_bindings=concept_param_bindings,
            ),
            y.shape,
        )
        return _require_finite((prediction - y) * row_scale, "symbolic fit residual"), fitted

    if not np.any(nonlinear_free):
        _, fitted = projected_fit(np.empty(0))
        return replace(mechanism, parameter_values=fitted)

    low, high = nonlinear_low[nonlinear_free], nonlinear_high[nonlinear_free]
    initial = nonlinear_seed[nonlinear_free]
    penalty = np.full(y.size, min(1e100, max(1.0, float(np.max(np.abs(y)))) * 1e6))

    def residual(params: np.ndarray) -> np.ndarray:
        try:
            return projected_fit(params)[0]
        except (KeyError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            return penalty

    # Preview deterministic starts across both feature-scaled and raw parameter ranges.
    # Only the strongest previews need a full nonlinear optimization.
    positive_spans = np.ptp(x, axis=0)
    positive_spans = positive_spans[positive_spans > 0.0]
    span = float(np.median(positive_spans)) if positive_spans.size else 1.0
    rng = np.random.default_rng(11)
    starts = [initial]
    for scale in (1.0, max(1.0, min(100.0, 12.0 / span)), max(2.0, min(1e4, 48.0 / span))):
        start_low = np.where(np.isfinite(low), low, np.minimum(initial, high) - scale)
        start_high = np.where(np.isfinite(high), high, np.maximum(initial, low) + scale)
        start_low = np.maximum(start_low, initial - scale)
        start_high = np.minimum(start_high, initial + scale)
        starts.extend(start_low + (start_high - start_low) * rng.random((16, initial.size)))
    ranked = sorted(starts, key=lambda params: float(np.linalg.norm(residual(params))))
    best_values: dict[str, float] | None = None
    best_error = float("inf")
    for initial in ranked[:10]:
        result = least_squares(residual, initial, bounds=(low, high), max_nfev=200)
        try:
            difference, values = projected_fit(result.x)
        except (KeyError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            continue
        error = float(np.linalg.norm(difference))
        if error < best_error:
            best_error, best_values = error, values
        if best_error <= 1e-10 * max(1.0, float(np.linalg.norm(y))):
            break
    if best_values is None:
        raise ValueError("Symbolic expression could not be fitted over its declared parameter bounds")
    return replace(mechanism, parameter_values=best_values)


# ============================================================================
# Stage U4 — Safe AICc, Schur-Complement Identifiability, Canonical Shared
# Regularized Fitter (`Z01`/`Z06`), & Temporal-Drift Scope Helpers
# ============================================================================


def compute_aicc_safe(
    rss: float,
    n: int,
    k_params: int,
    *,
    include_variance_param: bool = True,
) -> tuple[str, float | None]:
    """Compute finite-sample corrected AIC (`AICc`), returning `('not_applicable', None)` when `n <= k_eff + 1` (`Z06`)."""
    if isinstance(n, bool) or isinstance(k_params, bool):
        raise ValueError("n and k_params must be integers")
    n_int = int(n)
    k_int = int(k_params)
    if k_int < 0:
        raise ValueError(f"k_params must be >= 0, got {k_int}")
    k_eff = k_int + (1 if include_variance_param else 0)
    if (
        n_int <= 0
        or n_int <= k_eff + 1
        or isinstance(rss, bool)
        or not isinstance(rss, (int, float, np.integer, np.floating))
        or not math.isfinite(float(rss))
        or float(rss) < 0.0
    ):
        return ("not_applicable", None)
    rss_f = float(rss)
    aicc = (
        float(n_int) * math.log(max(rss_f / float(n_int), 1e-18))
        + 2.0 * float(k_eff)
        + float(2 * k_eff * (k_eff + 1)) / float(n_int - k_eff - 1)
    )
    return ("applicable", float(aicc))


def _fast_clone_concept_with_params(
    contract: ConceptContract,
    updated_shared_values: dict[str, float],
) -> ConceptContract:
    """Fast internal trial clone of an already-validated `ConceptContract` with updated shared parameter values."""
    obj = ConceptContract.__new__(ConceptContract)
    for attr in (
        "concept_id",
        "version",
        "input_roles",
        "output_role",
        "body_ir",
        "parameter_names",
        "parameter_constraints",
        "parameter_scopes",
        "dependency_concept_versions",
        "applicability_guard",
        "preservation_contract",
        "source_evidence_ids",
        "source_wormhole_ids",
        "verification_receipt_ids",
        "epistemic_status",
        "reference_gauge",
        "introduced_generation",
        "scope_tier",
        "lifecycle_state",
        "minted_by",
        "metadata",
    ):
        object.__setattr__(obj, attr, getattr(contract, attr))
    object.__setattr__(obj, "parameter_values", updated_shared_values)
    return obj


def _bind_trial_params_for_eval(
    base_env: dict[str, Any],
    trial_params: Mapping[str, float],
    concept_registry: dict[str, ConceptContract] | None,
    base_concept_bindings: dict[str, dict[str, float]] | None,
    called_concept_ids: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, ConceptContract] | None, dict[str, dict[str, float]] | None]:
    """Bind trial parameter dictionary into both outer expression `env` and referenced `ConceptContract`s (`Z01`)."""
    eval_env = {**base_env}
    for k, v in trial_params.items():
        if "." not in k and k not in base_env:
            eval_env[k] = float(v)
    if not concept_registry or not called_concept_ids:
        return eval_env, concept_registry, base_concept_bindings

    eff_reg: dict[str, ConceptContract] | None = None
    eff_bindings: dict[str, dict[str, float]] | None = None
    for cid in called_concept_ids:
        c_obj = concept_registry.get(cid)
        if c_obj is None or not c_obj.parameter_names:
            continue
        shared_updates: dict[str, float] | None = None
        local_updates: dict[str, float] | None = None
        for pname in c_obj.parameter_names:
            qual_key = f"{cid}.{pname}"
            val_opt: float | None = None
            if qual_key in trial_params:
                val_opt = float(trial_params[qual_key])
            elif pname in trial_params:
                val_opt = float(trial_params[pname])
            if val_opt is None:
                continue
            p_scope = c_obj.parameter_scopes.get(pname, "shared")
            if p_scope == "shared":
                if shared_updates is None:
                    shared_updates = dict(c_obj.parameter_values)
                shared_updates[pname] = val_opt
            else:
                if local_updates is None:
                    local_updates = dict((base_concept_bindings or {}).get(cid) or {})
                local_updates[pname] = val_opt
        if shared_updates is not None:
            if eff_reg is None:
                eff_reg = dict(concept_registry)
            eff_reg[cid] = _fast_clone_concept_with_params(c_obj, shared_updates)
        if local_updates is not None:
            if eff_bindings is None:
                eff_bindings = {k: dict(v) for k, v in (base_concept_bindings or {}).items()}
            eff_bindings[cid] = local_updates

    return (
        eval_env,
        eff_reg if eff_reg is not None else concept_registry,
        eff_bindings if eff_bindings is not None else base_concept_bindings,
    )


def _transitive_registry_concepts(
    expression: str,
    concept_registry: dict[str, ConceptContract] | None,
) -> tuple[str, ...]:
    if not concept_registry:
        return ()
    ordered: list[str] = []
    seen: set[str] = set()
    queue = [cid for cid in extract_called_concepts([expression]) if cid in concept_registry]
    while queue:
        cid = queue.pop(0)
        if cid in seen:
            continue
        seen.add(cid)
        ordered.append(cid)
        c_obj = concept_registry.get(cid)
        if c_obj is not None:
            for dep_cid in (*c_obj.dependency_concept_versions.keys(), *extract_called_concepts([c_obj.body_ir])):
                if dep_cid in concept_registry and dep_cid not in seen:
                    queue.append(dep_cid)
    return tuple(ordered)


def _unique_input_support(
    x_rows: Any, y_values: np.ndarray, sigma: float | np.ndarray = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One response and noise scale per input, retaining first-observed row order."""
    x = np.asarray(x_rows, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if x.ndim != 2 or len(x) != len(y_values):
        raise ValueError("x_rows and y_values must have aligned rows")
    scales = np.broadcast_to(sigma, y_values.shape)
    _, first, group = np.unique(x, axis=0, return_index=True, return_inverse=True)
    if len(first) == len(y_values):
        return np.arange(len(y_values)), y_values, scales

    # Discard exact copies before pooling conflicting measurements of the same
    # input. Mean precision gives each input one vote in the information matrix.
    group = group.reshape(-1)
    _, distinct = np.unique(np.column_stack((group, y_values, scales)), axis=0, return_index=True)
    if len(distinct) == len(first):
        first.sort()
        return first, y_values[first], scales[first]
    group = group[distinct]
    precision = 1.0 / scales[distinct] ** 2
    precision_sum = np.bincount(group, weights=precision)
    mean_y = np.bincount(group, weights=y_values[distinct] * precision) / precision_sum
    mean_sigma = np.sqrt(np.bincount(group) / precision_sum)
    order = np.argsort(first)
    return first[order], mean_y[order], mean_sigma[order]


def analyze_parameter_identifiability(
    expression_or_pred_fn: str | Callable[[dict[str, float]], np.ndarray] | None = None,
    shared_params: Sequence[str] = (),
    local_params: Sequence[str] = (),
    param_values: Mapping[str, float] | None = None,
    n_unique_rows: int | None = None,
    y_values: Any = (),
    residual_sigma: float = 1.0,
    gauge_anchor_domain: str = "",
    regularized_params: frozenset[str] | set[str] | Sequence[str] = frozenset(),
    *,
    expression: str | None = None,
    pred_fn: Callable[[dict[str, float]], np.ndarray] | None = None,
    x_rows: Any | None = None,
    feature_names: Sequence[str] = (),
    feature_role_map: Mapping[str, str] | None = None,
    concept_registry: dict[str, ConceptContract] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
    frozen_params: Mapping[str, float] | None = None,
    prior_precision_matrix: np.ndarray | None = None,
    include_variance_param: bool = True,
    info_tol: float = 1e-6,
) -> ParameterSupportSummary:
    """Compute Schur-complement Fisher information `I_{theta|eta}`, gauge ambiguity, and safe AICc (`U4-D` / `Z06`)."""
    target_spec = expression_or_pred_fn
    if target_spec is None:
        target_spec = pred_fn if pred_fn is not None else expression
    if target_spec is None:
        raise ValueError("analyze_parameter_identifiability requires an expression string or pred_fn callable")

    y_arr = np.asarray(y_values, dtype=float).reshape(-1)
    n_obs = int(y_arr.size)
    if x_rows is None:
        dedup_idx, support_y = np.arange(n_obs), y_arr
    else:
        dedup_idx, support_y, _ = _unique_input_support(x_rows, y_arr)
    unique_rows = len(dedup_idx)
    if n_unique_rows is not None:
        unique_rows = max(0, min(unique_rows, int(n_unique_rows)))

    shared_all = tuple(dict.fromkeys(str(p) for p in shared_params))
    local_all = tuple(dict.fromkeys(str(p) for p in local_params if str(p) not in shared_all))
    all_param_names = (*shared_all, *local_all)
    frozen_map = {str(k): float(v) for k, v in (frozen_params or {}).items()}
    base_vals: dict[str, float] = {
        **{p: 0.0 for p in all_param_names},
        **{str(k): float(v) for k, v in (param_values or {}).items()},
        **frozen_map,
    }
    reg_set = {str(p) for p in regularized_params} | set(frozen_map.keys())
    anchor_dom = str(gauge_anchor_domain).strip()

    if isinstance(target_spec, str):
        if x_rows is None:
            raise ValueError("x_rows is required when analyzing an expression string")
        x_mat = np.asarray(x_rows, dtype=float)
        if x_mat.ndim == 1:
            x_mat = x_mat.reshape(-1, 1)
        env_base = build_feature_env(
            tuple(str(f) for f in feature_names),
            x_mat,
            dict(feature_role_map) if feature_role_map else None,
        )
        called_cids = _transitive_registry_concepts(target_spec, concept_registry)

        def _eval_fn(p_dict: dict[str, float]) -> np.ndarray:
            ev_env, eff_reg, eff_cb = _bind_trial_params_for_eval(
                env_base, p_dict, concept_registry, concept_param_bindings, called_cids
            )
            with np.errstate(all="ignore"):
                out = evaluate_basis_term(
                    target_spec,
                    ev_env,
                    strict=False,
                    concept_registry=eff_reg,
                    concept_param_bindings=eff_cb,
                )
            return np.asarray(np.broadcast_to(out, (n_obs,)), dtype=float)

    elif callable(target_spec):
        def _eval_fn(p_dict: dict[str, float]) -> np.ndarray:
            with np.errstate(all="ignore"):
                out = target_spec(dict(p_dict))
            return np.asarray(out, dtype=float).reshape(n_obs)
    else:
        raise ValueError("expression_or_pred_fn must be a string or callable")

    if n_obs == 0:
        return ParameterSupportSummary(
            parameter_names=all_param_names,
            identifiability_status={p: ("regularized" if p in reg_set else "unidentified") for p in all_param_names},
            jacobian_rank=0,
            condition_number=float("inf") if all_param_names else 1.0,
            schur_min_eigenvalue=0.0,
            schur_param_eigenvalues={p: 0.0 for p in all_param_names},
            gauge_anchor_domain=anchor_dom,
            gauge_ambiguity_detected=False,
            unique_support_rows=0,
            effective_dof=len([p for p in all_param_names if p not in frozen_map]) + (1 if include_variance_param else 0),
            n_observations=0,
            aicc_status="not_applicable",
            aicc_value=None,
        )

    with np.errstate(all="ignore"):
        f_base = _eval_fn(base_vals)
        rss_for_aicc = float(np.sum((support_y - f_base[dedup_idx]) ** 2))

    free_shared = [p for p in shared_all if p not in frozen_map]
    free_local = [p for p in local_all if p not in frozen_map]

    def _compute_jacobian_cols(p_list: list[str]) -> np.ndarray:
        if not p_list or dedup_idx.size == 0:
            return np.zeros((dedup_idx.size, len(p_list)), dtype=float)
        cols: list[np.ndarray] = []
        for pname in p_list:
            v0 = float(base_vals.get(pname, 0.0))
            step = 1e-6 * max(1.0, abs(v0))
            p_plus = {**base_vals, pname: v0 + step}
            p_minus = {**base_vals, pname: v0 - step}
            with np.errstate(all="ignore"):
                f_plus = _eval_fn(p_plus)[dedup_idx]
                f_minus = _eval_fn(p_minus)[dedup_idx]
                deriv = (f_plus - f_minus) / (2.0 * step)
            if not np.all(np.isfinite(deriv)):
                deriv = np.nan_to_num(deriv, nan=0.0, posinf=0.0, neginf=0.0)
            cols.append(deriv)
        return np.column_stack(cols)

    sigma_sq = max(float(residual_sigma) ** 2, 1e-12)
    dup_scale = (
        min(1.0, float(unique_rows) / float(dedup_idx.size))
        if (x_rows is None and dedup_idx.size > 0 and unique_rows < dedup_idx.size)
        else 1.0
    )
    w_scalar = dup_scale / sigma_sq

    j_theta = _compute_jacobian_cols(free_shared)
    j_eta = _compute_jacobian_cols(free_local)

    p_theta = len(free_shared)
    p_eta = len(free_local)
    p_free = p_theta + p_eta
    j_joint = np.hstack([j_theta, j_eta]) if p_free > 0 else np.zeros((dedup_idx.size, 0), dtype=float)

    if p_free == 0 or unique_rows == 0 or j_joint.size == 0:
        jac_rank = 0
        cond_num = 1.0 if p_free == 0 else float("inf")
        i_joint = np.zeros((p_free, p_free), dtype=float)
        i_tt = np.zeros((p_theta, p_theta), dtype=float)
        i_theta_given_eta = np.zeros((p_theta, p_theta), dtype=float)
    else:
        with np.errstate(all="ignore"):
            svals = np.linalg.svd(math.sqrt(w_scalar) * j_joint, compute_uv=False)
            s0 = float(svals[0]) if svals.size > 0 else 0.0
            rank_tol = max(1e-8 * math.sqrt(w_scalar), 1e-7 * s0)
            raw_rank = int(np.sum(svals > rank_tol))
            jac_rank = min(unique_rows, raw_rank)
            if jac_rank < p_free or svals[p_free - 1] <= rank_tol:
                cond_num = float("inf")
            else:
                cond_num = float(s0 / float(svals[p_free - 1]))

            i_joint = w_scalar * (j_joint.T @ j_joint)
            i_joint = 0.5 * (i_joint + i_joint.T)
            i_tt = w_scalar * (j_theta.T @ j_theta) if p_theta > 0 else np.zeros((0, 0), dtype=float)
            if p_theta > 0 and p_eta > 0:
                i_te = w_scalar * (j_theta.T @ j_eta)
                i_ee = w_scalar * (j_eta.T @ j_eta)
                pinv_ee = np.linalg.pinv(i_ee, rcond=1e-8)
                i_theta_given_eta = i_tt - i_te @ pinv_ee @ i_te.T
                i_theta_given_eta = 0.5 * (i_theta_given_eta + i_theta_given_eta.T)
            else:
                i_theta_given_eta = i_tt.copy()

    def _conditional_schur_diag(mat: np.ndarray, idx: int, ref_marg: float) -> float:
        m_dim = mat.shape[0]
        if m_dim == 0:
            return 0.0
        diag_val = float(mat[idx, idx])
        cutoff = max(1e-10, 1e-8 * max(0.0, float(ref_marg)))
        if m_dim == 1:
            return 0.0 if diag_val <= cutoff else diag_val
        others = [k for k in range(m_dim) if k != idx]
        sub = mat[np.ix_(others, others)]
        cross = mat[idx, others]
        with np.errstate(all="ignore"):
            proj = diag_val - float(cross @ np.linalg.pinv(sub, rcond=1e-8) @ cross.T)
        if not math.isfinite(proj) or proj <= cutoff:
            return 0.0
        return float(proj)

    param_eigs: dict[str, float] = {p: 0.0 for p in all_param_names}
    for i_s, pname in enumerate(free_shared):
        marg_s = float(i_tt[i_s, i_s]) if i_s < i_tt.shape[0] else 0.0
        param_eigs[pname] = _conditional_schur_diag(i_theta_given_eta, i_s, marg_s)
    for i_l, pname in enumerate(free_local):
        marg_l = float(i_joint[p_theta + i_l, p_theta + i_l]) if (p_theta + i_l) < i_joint.shape[0] else 0.0
        param_eigs[pname] = _conditional_schur_diag(i_joint, p_theta + i_l, marg_l)

    if p_theta > 0 and i_theta_given_eta.size > 0:
        with np.errstate(all="ignore"):
            eig_vals_s = np.linalg.eigvalsh(i_theta_given_eta)
        min_eig = float(np.min(eig_vals_s)) if eig_vals_s.size else 0.0
        schur_min = 0.0 if (not math.isfinite(min_eig) or min_eig < 1e-10) else min_eig
    elif p_free > 0 and i_joint.size > 0:
        with np.errstate(all="ignore"):
            eig_vals_j = np.linalg.eigvalsh(i_joint)
        min_eig = float(np.min(eig_vals_j)) if eig_vals_j.size else 0.0
        schur_min = 0.0 if (not math.isfinite(min_eig) or min_eig < 1e-10) else min_eig
    else:
        schur_min = 0.0

    # Gauge ambiguity: a free parameter has non-zero marginal sensitivity (`I_{p,p} > 0`)
    # yet loses identifiability due to collinearity with another scale/local parameter (`proj_p ~ 0`).
    gauge_ambiguity = False
    if unique_rows > 0:
        for i_s, pname in enumerate(free_shared):
            marg = float(i_tt[i_s, i_s]) if i_s < i_tt.shape[0] else 0.0
            proj = param_eigs[pname]
            if marg > max(info_tol, 1e-10 * w_scalar) and proj <= max(info_tol, 1e-7 * marg):
                # Distinguish pure collinearity with other nonzero columns from zero-Jacobian dead features
                if p_free > 1:
                    gauge_ambiguity = True
                    break
        if not gauge_ambiguity and p_free > 1:
            for idx_k, pname in enumerate([*free_shared, *free_local]):
                marg = float(i_joint[idx_k, idx_k])
                proj = param_eigs[pname]
                if marg > max(info_tol, 1e-10 * w_scalar) and proj <= max(info_tol, 1e-7 * marg):
                    gauge_ambiguity = True
                    break

    status_map: dict[str, str] = {}
    free_index_lookup = {pname: idx for idx, pname in enumerate([*free_shared, *free_local])}
    for pname in all_param_names:
        if pname in frozen_map:
            status_map[pname] = "regularized"
            continue
        k_idx = free_index_lookup[pname]
        marg_info = float(i_joint[k_idx, k_idx]) if unique_rows > 0 and k_idx < i_joint.shape[0] else 0.0
        proj_info = param_eigs[pname]
        is_indep_identified = (
            unique_rows >= 1
            and marg_info > 1e-12 * w_scalar
            and proj_info > info_tol
            and proj_info > 1e-7 * marg_info
        )
        if is_indep_identified:
            status_map[pname] = "identified"
        elif pname in reg_set:
            status_map[pname] = "regularized"
        else:
            status_map[pname] = "unidentified"

    # Compute effective DoF (accounting for prior precision shrinkage when provided; unregularized params pay full 1 DoF)
    if prior_precision_matrix is not None and p_free > 0 and prior_precision_matrix.shape == (p_free, p_free):
        with np.errstate(all="ignore"):
            p_mat = 0.5 * (prior_precision_matrix + prior_precision_matrix.T)
            reg_mask = np.diag(p_mat) > 1e-12
            n_unreg = int(np.sum(~reg_mask))
            if np.any(reg_mask):
                h_tot = i_joint + p_mat
                hat_mat = np.linalg.pinv(h_tot, rcond=1e-10) @ i_joint
                tr_reg = float(np.trace(hat_mat[np.ix_(reg_mask, reg_mask)]))
                tr_reg = max(0.0, min(float(int(np.sum(reg_mask))), tr_reg if math.isfinite(tr_reg) else 0.0))
                k_model = n_unreg + int(math.ceil(max(0.0, tr_reg - 1e-9)))
            else:
                k_model = p_free
    else:
        k_model = p_free

    eff_dof = int(k_model) + (1 if include_variance_param else 0)
    aicc_status, aicc_val = compute_aicc_safe(
        rss_for_aicc,
        unique_rows,
        k_model,
        include_variance_param=include_variance_param,
    )

    return ParameterSupportSummary(
        parameter_names=all_param_names,
        identifiability_status=status_map,
        jacobian_rank=jac_rank,
        condition_number=cond_num,
        schur_min_eigenvalue=schur_min,
        schur_param_eigenvalues=param_eigs,
        gauge_anchor_domain=anchor_dom,
        gauge_ambiguity_detected=gauge_ambiguity,
        unique_support_rows=unique_rows,
        effective_dof=eff_dof,
        n_observations=n_obs,
        aicc_status=aicc_status,
        aicc_value=aicc_val,
    )


def _resolve_prior_penalty_spec(
    all_param_names: tuple[str, ...],
    prior_mean: Mapping[str, float] | None,
    prior_precision_sqrt: Mapping[str, float] | np.ndarray | float | None,
    prior_param_names: Sequence[str],
    shared_param_names: Sequence[str],
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, frozenset[str]]:
    """Normalize prior `(prior_params, mu_vec, L_inv_mat, regularized_param_set)` deterministically."""
    if prior_mean is None or prior_precision_sqrt is None:
        return (), np.empty(0, dtype=float), np.zeros((0, 0), dtype=float), frozenset()

    mean_map = {str(k): float(v) for k, v in prior_mean.items()}
    if any(not math.isfinite(v) for v in mean_map.values()):
        raise ValueError("prior_mean values must be finite")

    if isinstance(prior_precision_sqrt, Mapping):
        prec_map = {str(k): float(v) for k, v in prior_precision_sqrt.items()}
        if any(not math.isfinite(v) or v < 0.0 for v in prec_map.values()):
            raise ValueError("prior_precision_sqrt mapping values must be finite and >= 0")
        if prior_param_names:
            p_order = tuple(dict.fromkeys(str(p) for p in prior_param_names))
        else:
            p_order = tuple(p for p in all_param_names if p in mean_map and p in prec_map and prec_map[p] > 0.0)
        if not p_order:
            return (), np.empty(0, dtype=float), np.zeros((0, 0), dtype=float), frozenset()
        for p in p_order:
            if p not in mean_map:
                raise ValueError(f"prior_param {p!r} missing from prior_mean")
        mu_vec = np.asarray([mean_map[p] for p in p_order], dtype=float)
        diag_vals = [float(prec_map.get(p, 0.0)) for p in p_order]
        l_mat = np.diag(np.asarray(diag_vals, dtype=float))
        reg_names = frozenset(p for p, dv in zip(p_order, diag_vals) if abs(dv) > 1e-12)
        return p_order, mu_vec, l_mat, reg_names

    if isinstance(prior_precision_sqrt, (int, float, np.integer, np.floating)) and not isinstance(prior_precision_sqrt, bool):
        scalar_l = float(prior_precision_sqrt)
        if not math.isfinite(scalar_l) or scalar_l < 0.0:
            raise ValueError("Scalar prior_precision_sqrt must be finite and >= 0")
        p_order = (
            tuple(dict.fromkeys(str(p) for p in prior_param_names))
            if prior_param_names
            else tuple(p for p in all_param_names if p in mean_map)
        )
        if not p_order or scalar_l == 0.0:
            return (), np.empty(0, dtype=float), np.zeros((0, 0), dtype=float), frozenset()
        mu_vec = np.asarray([mean_map[p] for p in p_order], dtype=float)
        l_mat = scalar_l * np.eye(len(p_order), dtype=float)
        return p_order, mu_vec, l_mat, frozenset(p_order)

    arr = np.asarray(prior_precision_sqrt, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError("prior_precision_sqrt array must contain only finite values")
    if arr.size == 0:
        return (), np.empty(0, dtype=float), np.zeros((0, 0), dtype=float), frozenset()
    col_dim = arr.shape[-1]
    if prior_param_names:
        p_order = tuple(dict.fromkeys(str(p) for p in prior_param_names))
    elif shared_param_names and len(shared_param_names) == col_dim:
        p_order = tuple(dict.fromkeys(str(p) for p in shared_param_names))
    else:
        cand_from_mean = tuple(p for p in all_param_names if p in mean_map)
        p_order = cand_from_mean if len(cand_from_mean) == col_dim else all_param_names[:col_dim]
    if len(p_order) != col_dim:
        raise ValueError(
            f"prior_precision_sqrt dimension ({col_dim}) does not match prior parameter count ({len(p_order)})"
        )
    for p in p_order:
        if p not in mean_map:
            raise ValueError(f"prior_param {p!r} missing from prior_mean")
    mu_vec = np.asarray([mean_map[p] for p in p_order], dtype=float)
    if arr.ndim == 1:
        l_mat = np.diag(arr)
    elif arr.ndim == 2:
        l_mat = arr.copy()
    else:
        raise ValueError("prior_precision_sqrt array must be 1D or 2D")
    col_norms = np.linalg.norm(l_mat, axis=0)
    reg_names = frozenset(p for p, cn in zip(p_order, col_norms) if float(cn) > 1e-12)
    return p_order, mu_vec, l_mat, reg_names


def fit_symbolic_regularized(
    expression: str,
    feature_names: Sequence[str],
    x_rows: Any,
    y_values: Any,
    param_names: Sequence[str],
    param_bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    param_init: Mapping[str, float] | None = None,
    feature_role_map: Mapping[str, str] | None = None,
    prior_mean: Mapping[str, float] | None = None,
    prior_precision_sqrt: Mapping[str, float] | np.ndarray | None = None,
    prior_param_names: Sequence[str] = (),
    frozen_params: Mapping[str, float] | None = None,
    noise_sigma: float = 1.0,
    concept_registry: dict[str, ConceptContract] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
    max_nfev: int = 250,
    seed: int = 11,
    shared_param_names: Sequence[str] = (),
    gauge_anchor_domain: str = "",
    compute_support_summary: bool = True,
) -> dict[str, Any]:
    """Canonical shared regularized fitter used identically by Hegel U4 and Strong Bare-GPT baselines (`Z01`/`Z06`).

    Minimizes `sum((y_i - f(x_i; theta, eta))^2 / sigma^2) + ||L_inv @ (theta - theta_hat)||^2`
    via augmented residual vector in `scipy.optimize.least_squares(..., method="trf")`.
    """
    from scipy.optimize import least_squares

    t_start = time.process_time()
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("expression must be a non-empty string")
    if not isinstance(noise_sigma, (int, float, np.integer, np.floating)) or isinstance(noise_sigma, bool) or not math.isfinite(float(noise_sigma)) or float(noise_sigma) <= 0.0:
        raise ValueError(f"noise_sigma must be finite and > 0, got {noise_sigma!r}")
    sigma = max(float(noise_sigma), 1e-12)

    f_names = tuple(str(f) for f in feature_names)
    x_arr = np.asarray(x_rows, dtype=float)
    y_arr = np.asarray(y_values, dtype=float).reshape(-1)
    if x_arr.ndim == 1 and len(f_names) == 1:
        x_arr = x_arr.reshape(-1, 1)
    if x_arr.ndim != 2 or x_arr.shape != (y_arr.size, len(f_names)) or y_arr.size == 0:
        raise ValueError("fit_symbolic_regularized requires non-empty aligned x_rows and y_values")
    _require_finite(x_arr, "fit_symbolic_regularized x_rows")
    _require_finite(y_arr, "fit_symbolic_regularized y_values")

    ordered_params = tuple(dict.fromkeys(str(p) for p in param_names))
    role_map_dict = {str(k): str(v) for k, v in (feature_role_map or {}).items()}
    features_env = build_feature_env(f_names, x_arr, role_map_dict if role_map_dict else None)
    if set(ordered_params) & set(features_env.keys()):
        raise ValueError("Parameter names cannot shadow observed features or feature roles")

    expr_clean = expression.strip()
    _parse_basis_term(expr_clean)
    called_cids = _transitive_registry_concepts(expr_clean, concept_registry)
    concept_param_pool: set[str] = set()
    if concept_registry:
        for cid in called_cids:
            c_obj = concept_registry.get(cid)
            if c_obj is not None:
                concept_param_pool.update(c_obj.parameter_names)
                concept_param_pool.update(f"{cid}.{pn}" for pn in c_obj.parameter_names)

    frozen_map = {str(k): float(v) for k, v in (frozen_params or {}).items()}

    expr_vars = set(extract_basis_variables([expr_clean]))
    unknown_vars = expr_vars - (set(features_env.keys()) | set(ordered_params) | set(frozen_map.keys()))
    if unknown_vars:
        raise ValueError(f"Expression {expr_clean!r} references unbound variables: {sorted(unknown_vars)}")

    all_declared = tuple(dict.fromkeys([*ordered_params, *(k for k in frozen_map if k not in features_env)]))
    bounds_map: dict[str, tuple[float, float]] = {}
    for pname in dict.fromkeys((*ordered_params, *frozen_map)):
        raw_b = (param_bounds or {}).get(pname)
        if raw_b is None and concept_registry:
            for cid in called_cids:
                c_obj = concept_registry[cid]
                if pname in c_obj.parameter_constraints:
                    raw_b = c_obj.parameter_constraints[pname]
                    break
        lo_raw, hi_raw = raw_b if raw_b is not None else (None, None)
        lo_f = -np.inf if lo_raw is None else float(lo_raw)
        hi_f = np.inf if hi_raw is None else float(hi_raw)
        if (lo_raw is not None and not math.isfinite(lo_f)) or (hi_raw is not None and not math.isfinite(hi_f)):
            raise ValueError(f"Non-finite bound on parameter {pname!r}")
        if lo_f > hi_f:
            raise ValueError(f"Lower bound exceeds upper bound for parameter {pname!r}: ({lo_f}, {hi_f})")
        if pname in frozen_map and (
            not math.isfinite(frozen_map[pname]) or not lo_f - 1e-9 <= frozen_map[pname] <= hi_f + 1e-9
        ):
            return {"ok": False, "reason": "frozen_param_out_of_bounds", "parameter": pname}
        if math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f == hi_f and pname not in frozen_map:
            frozen_map[pname] = lo_f
        else:
            bounds_map[pname] = (lo_f, hi_f)

    free_params = tuple(p for p in ordered_params if p not in frozen_map)
    prior_p_order, prior_mu, prior_l_mat, prior_reg_set = _resolve_prior_penalty_spec(
        all_declared,
        prior_mean=prior_mean,
        prior_precision_sqrt=prior_precision_sqrt,
        prior_param_names=prior_param_names,
        shared_param_names=shared_param_names,
    )

    init_map = {str(k): float(v) for k, v in (param_init or {}).items()}
    mean_init_map = {str(k): float(v) for k, v in (prior_mean or {}).items()}

    def _default_seed(pname: str, lo_f: float, hi_f: float) -> float:
        if pname in init_map and math.isfinite(init_map[pname]):
            raw = init_map[pname]
        elif pname in mean_init_map and math.isfinite(mean_init_map[pname]):
            raw = mean_init_map[pname]
        elif concept_registry:
            raw = 0.0
            for cid in called_cids:
                if pname in concept_registry[cid].parameter_values:
                    raw = float(concept_registry[cid].parameter_values[pname])
                    break
            else:
                if math.isfinite(lo_f) and math.isfinite(hi_f):
                    raw = 0.5 * (lo_f + hi_f)
        elif math.isfinite(lo_f) and math.isfinite(hi_f):
            raw = 0.5 * (lo_f + hi_f)
        else:
            raw = 0.0
        return float(np.clip(raw, lo_f, hi_f))

    low_vec = np.asarray([bounds_map[p][0] for p in free_params], dtype=float)
    high_vec = np.asarray([bounds_map[p][1] for p in free_params], dtype=float)
    seed_vec = np.asarray([_default_seed(p, bounds_map[p][0], bounds_map[p][1]) for p in free_params], dtype=float)

    compiled_expr = _compile_basis_term(expr_clean)
    base_fast_env: dict[str, Any] = {
        k: (v if (type(v) is np.ndarray and v.dtype == np.float64) else (np.asarray(v, dtype=float) if isinstance(v, (np.ndarray, list, tuple)) else float(v)))
        for k, v in features_env.items()
    }
    for fk, fv in frozen_map.items():
        base_fast_env[fk] = float(fv)
    # The compiled no-concept expression reads features and parameters together.
    # Concept binding takes a separate mapping containing just trial parameters.
    work_fast_env: dict[str, Any] = dict(frozen_map) if called_cids else dict(base_fast_env)

    def _assemble_params(free_vec: np.ndarray) -> dict[str, float]:
        out = dict(frozen_map)
        for idx_p, pname in enumerate(free_params):
            out[pname] = float(free_vec[idx_p])
        return out

    def _eval_predictions_vec(free_vec: np.ndarray) -> np.ndarray:
        for idx_p, pname in enumerate(free_params):
            work_fast_env[pname] = float(free_vec[idx_p])
        if not called_cids:
            with np.errstate(all="ignore"):
                raw = compiled_expr(work_fast_env, expr_clean, False, None, None, None, ())
                pred = raw if (type(raw) is np.ndarray and raw.shape == y_arr.shape) else np.asarray(np.broadcast_to(raw, y_arr.shape), dtype=float)
            if not np.all(np.isfinite(pred)):
                raise ValueError("Non-finite prediction")
            return pred
        ev_env, eff_reg, eff_cb = _bind_trial_params_for_eval(
            base_fast_env, work_fast_env, concept_registry, concept_param_bindings, called_cids
        )
        with np.errstate(all="ignore"):
            raw = compiled_expr(ev_env, expr_clean, False, eff_reg, None, eff_cb, ())
            pred = raw if (type(raw) is np.ndarray and raw.shape == y_arr.shape) else np.asarray(np.broadcast_to(raw, y_arr.shape), dtype=float)
        return _require_finite(pred, expr_clean)

    n_aug = y_arr.size + (prior_l_mat.shape[0] if prior_l_mat.size > 0 else 0)
    penalty_val = min(1e50, max(1.0, float(np.max(np.abs(y_arr))) / sigma) * 1e6)
    penalty_vec = np.full(n_aug, penalty_val, dtype=float)
    prior_names_bound = all(p in free_params or p in frozen_map for p in prior_p_order)

    def _augmented_residual(free_vec: np.ndarray) -> np.ndarray:
        try:
            pred = _eval_predictions_vec(free_vec)
            r_data = (pred - y_arr) / sigma
            if prior_l_mat.size > 0:
                if not prior_names_bound:
                    return penalty_vec
                theta_vec = np.asarray([work_fast_env[p] for p in prior_p_order], dtype=float)
                r_prior = prior_l_mat @ (theta_vec - prior_mu)
                r_tot = np.concatenate([r_data, r_prior])
            else:
                r_tot = r_data
            if not np.all(np.isfinite(r_tot)):
                return penalty_vec
            return r_tot
        except (KeyError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            return penalty_vec

    total_nfev = 0
    ok_fit = True
    if len(free_params) == 0:
        best_free = np.empty(0, dtype=float)
        try:
            best_params = _assemble_params(best_free)
            best_pred = _eval_predictions_vec(best_free)
            r_final = _augmented_residual(best_free)
            best_reg_obj = float(np.sum(r_final**2))
            total_nfev = 1
        except (KeyError, ValueError, ArithmeticError):
            ok_fit = False
            best_params = dict(frozen_map)
            best_pred = np.full_like(y_arr, np.nan)
            best_reg_obj = float("inf")
    else:
        starts: list[np.ndarray] = [seed_vec.copy()]
        if prior_mean:
            prior_start = np.asarray(
                [
                    float(np.clip(mean_init_map.get(p, seed_vec[i]), low_vec[i], high_vec[i]))
                    for i, p in enumerate(free_params)
                ],
                dtype=float,
            )
            if not np.allclose(prior_start, seed_vec, rtol=0.0, atol=1e-12):
                starts.append(prior_start)
        one_start = np.clip(np.ones(len(free_params), dtype=float), low_vec, high_vec)
        if not any(np.allclose(one_start, s, rtol=0.0, atol=1e-12) for s in starts):
            starts.append(one_start)

        rng = np.random.default_rng(int(seed))
        pos_spans = np.ptp(x_arr, axis=0)
        pos_spans = pos_spans[pos_spans > 0.0]
        x_span = float(np.median(pos_spans)) if pos_spans.size else 1.0
        for scale in (1.0, max(2.0, min(50.0, 12.0 / x_span))):
            s_lo = np.where(np.isfinite(low_vec), np.maximum(low_vec, seed_vec - scale), seed_vec - scale)
            s_hi = np.where(np.isfinite(high_vec), np.minimum(high_vec, seed_vec + scale), seed_vec + scale)
            s_hi = np.maximum(s_lo, s_hi)
            draws = s_lo + (s_hi - s_lo) * rng.random((6, len(free_params)))
            for row_s in draws:
                starts.append(np.clip(row_s, low_vec, high_vec))

        preview_scored: list[tuple[float, int, np.ndarray]] = []
        for idx_st, st in enumerate(starts):
            r_st = _augmented_residual(st)
            total_nfev += 1
            obj_st = float(np.sum(r_st**2))
            preview_scored.append((obj_st, idx_st, st))
        preview_scored.sort(key=lambda item: (item[0], item[1]))

        best_reg_obj = float("inf")
        best_free = seed_vec.copy()
        any_converged = False
        per_start_nfev = max(25, int(max_nfev))
        good_data_thresh = 0.04 * float(y_arr.size)
        for s_rank, (_, idx_st, st_init) in enumerate(preview_scored[:4]):
            # After top-2 starts, stop early if already well-fitted (prevents 3x-5x redundant restarts on noisy/regularized fits!)
            if s_rank >= 2 and any_converged and best_reg_obj <= max(good_data_thresh, 1.5 * float(y_arr.size)):
                break
            st_clamped = np.clip(st_init, low_vec, high_vec)
            with np.errstate(all="ignore"):
                res = least_squares(
                    _augmented_residual,
                    st_clamped,
                    bounds=(low_vec, high_vec),
                    method="trf",
                    max_nfev=per_start_nfev,
                    ftol=1e-8,
                    xtol=1e-8,
                    gtol=1e-8,
                )
            total_nfev += int(res.nfev)
            cand_obj = float(np.sum(res.fun**2))
            prev_best = best_reg_obj
            if math.isfinite(cand_obj) and cand_obj < best_reg_obj - 1e-12:
                best_reg_obj = cand_obj
                best_free = res.x.copy()
                any_converged = True
            elif not any_converged and math.isfinite(cand_obj):
                best_reg_obj = cand_obj
                best_free = res.x.copy()
                any_converged = True
            if any_converged and (
                (best_reg_obj <= 1e-14 and prior_l_mat.size == 0)
                or (s_rank >= 1 and math.isfinite(prev_best) and abs(cand_obj - prev_best) <= 1e-6 * max(1.0, prev_best) and best_reg_obj <= 2.0 * float(y_arr.size))
            ):
                break

        best_params = _assemble_params(best_free)
        try:
            best_pred = _eval_predictions_vec(best_free)
            ok_fit = bool(any_converged and np.all(np.isfinite(best_pred)) and best_reg_obj < 0.99 * float(np.sum(penalty_vec**2)))
        except (KeyError, ValueError, ArithmeticError):
            best_pred = np.full_like(y_arr, np.nan)
            ok_fit = False

    if ok_fit:
        rss_val = float(np.sum((y_arr - best_pred) ** 2))
        rmse_val = float(math.sqrt(rss_val / float(y_arr.size)))
    else:
        rss_val = float("inf")
        rmse_val = float("inf")

    support = None
    if compute_support_summary:
        eff_shared = (
            tuple(str(p) for p in shared_param_names if str(p) in all_declared)
            if shared_param_names
            else tuple(p for p in prior_p_order if p in all_declared)
        )
        eff_local = tuple(p for p in all_declared if p not in eff_shared)

        # Embed prior precision `L_inv^T L_inv` into free parameter coordinates `[free_shared, free_local]`
        free_order_id = [*[p for p in eff_shared if p not in frozen_map], *[p for p in eff_local if p not in frozen_map]]
        p_prior_free: np.ndarray | None = None
        if prior_l_mat.size > 0 and free_order_id:
            p_full_prior = prior_l_mat.T @ prior_l_mat
            prior_idx_map = {p: i for i, p in enumerate(prior_p_order)}
            p_prior_free = np.zeros((len(free_order_id), len(free_order_id)), dtype=float)
            for a_i, pa in enumerate(free_order_id):
                if pa not in prior_idx_map:
                    continue
                ia = prior_idx_map[pa]
                for b_i, pb in enumerate(free_order_id):
                    if pb not in prior_idx_map:
                        continue
                    ib = prior_idx_map[pb]
                    p_prior_free[a_i, b_i] = float(p_full_prior[ia, ib])

        support = analyze_parameter_identifiability(
            expr_clean,
            shared_params=eff_shared,
            local_params=eff_local,
            param_values=best_params,
            y_values=y_arr,
            residual_sigma=sigma,
            gauge_anchor_domain=gauge_anchor_domain,
            regularized_params=prior_reg_set,
            x_rows=x_arr,
            feature_names=f_names,
            feature_role_map=role_map_dict if role_map_dict else None,
            concept_registry=concept_registry,
            concept_param_bindings=concept_param_bindings,
            frozen_params=frozen_map,
            prior_precision_matrix=p_prior_free,
        )
        n_unique = support.unique_support_rows
    else:
        n_unique = len(np.unique(x_arr, axis=0))
    if not ok_fit and support is not None:
        support = ParameterSupportSummary(
            parameter_names=support.parameter_names,
            identifiability_status={p: "unidentified" for p in support.parameter_names},
            jacobian_rank=0,
            condition_number=float("inf"),
            schur_min_eigenvalue=0.0,
            schur_param_eigenvalues={p: 0.0 for p in support.parameter_names},
            gauge_anchor_domain=support.gauge_anchor_domain,
            gauge_ambiguity_detected=support.gauge_ambiguity_detected,
            unique_support_rows=support.unique_support_rows,
            effective_dof=support.effective_dof,
            n_observations=support.n_observations,
            aicc_status="not_applicable",
            aicc_value=None,
        )

    elapsed_cpu_ms = float((time.process_time() - t_start) * 1000.0)
    return {
        "ok": bool(ok_fit),
        "params": {p: float(best_params[p]) for p in all_declared if p in best_params},
        "rmse": rmse_val,
        "rss": rss_val,
        "regularized_objective": float(best_reg_obj) if ok_fit else float("inf"),
        "predictions": best_pred.copy(),
        "nfev": int(total_nfev),
        "fit_cpu_ms": elapsed_cpu_ms,
        "support_summary": support,
        "unique_support_rows": n_unique,
        "identifiability": support.identifiability_status if support is not None else None,
        "aicc_status": support.aicc_status if support is not None else "not_computed",
        "aicc": support.aicc_value if support is not None else None,
        "aicc_value": support.aicc_value if support is not None else None,
        "effective_dof": support.effective_dof if support is not None else len(free_params) + 1,
    }


def fit_joint_shared_mechanism(
    domain_datasets: Mapping[str, Any],
    expression_by_domain: Mapping[str, str] | str,
    shared_params: Sequence[str],
    local_params_by_domain: Mapping[str, Sequence[str]] | None = None,
    *,
    param_bounds: Mapping[str, tuple[float | None, float | None]] | None = None,
    local_param_bounds_by_domain: Mapping[str, Mapping[str, tuple[float | None, float | None]]] | None = None,
    param_init: Mapping[str, float] | None = None,
    local_param_init_by_domain: Mapping[str, Mapping[str, float]] | None = None,
    feature_role_maps: Mapping[str, Mapping[str, str]] | None = None,
    prior_mean: Mapping[str, float] | None = None,
    prior_precision_sqrt: Mapping[str, float] | np.ndarray | None = None,
    prior_param_names: Sequence[str] = (),
    frozen_params: Mapping[str, float] | None = None,
    gauge_anchor_domain: str = "",
    anchor_local_values: Mapping[str, float] | None = None,
    concept_registry: dict[str, ConceptContract] | None = None,
    concept_param_bindings_by_domain: Mapping[str, dict[str, dict[str, float]]] | None = None,
    max_nfev: int = 300,
    seed: int = 11,
) -> dict[str, Any]:
    """Jointly estimate `(theta_hat, {eta_d}, V_theta)` across multiple historical domains (`Z01`/`Z06`).

    Identical statistical estimator for BOTH Hegel `GlobalTheoryState` and `Strong Online_MemoryArchive`.
    """
    from scipy.optimize import least_squares

    t_start = time.process_time()
    sorted_domains = sorted(str(d) for d in domain_datasets.keys())
    if not sorted_domains:
        raise ValueError("fit_joint_shared_mechanism requires at least one domain dataset")

    shared_tuple = tuple(dict.fromkeys(str(p) for p in shared_params))
    anchor_dom = str(gauge_anchor_domain).strip()
    if anchor_dom and anchor_dom not in sorted_domains:
        raise ValueError(f"gauge_anchor_domain {anchor_dom!r} not in domain_datasets {sorted_domains!r}")

    # Normalize per-domain observations deterministically (independent of input dict insertion order)
    norm_domains: list[dict[str, Any]] = []
    support_indices = []
    row_offset = 0
    for dom in sorted_domains:
        raw_ds = domain_datasets[dom]
        if isinstance(raw_ds, WorldObservation):
            f_names = tuple(raw_ds.feature_names)
            x_mat = np.asarray(raw_ds.x_rows, dtype=float)
            y_vec = np.asarray(raw_ds.y_values, dtype=float)
            sigma_d = compute_observation_noise_scale(raw_ds)
        elif isinstance(raw_ds, (list, tuple)) and raw_ds and all(isinstance(o, WorldObservation) for o in raw_ds):
            obs_list = list(raw_ds)
            f_names = tuple(obs_list[0].feature_names)
            seen_eids: set[str] = set()
            x_blocks: list[np.ndarray] = []
            y_blocks: list[np.ndarray] = []
            sigmas: list[np.ndarray] = []
            for o_item in obs_list:
                if o_item.evidence_id in seen_eids or not o_item.x_rows:
                    continue
                seen_eids.add(o_item.evidence_id)
                if tuple(o_item.feature_names) != f_names:
                    raise ValueError(f"Mismatched feature_names across observations in domain {dom!r}")
                x_blocks.append(np.asarray(o_item.x_rows, dtype=float))
                y_blocks.append(np.asarray(o_item.y_values, dtype=float))
                sigmas.append(np.full(len(o_item.y_values), compute_observation_noise_scale(o_item)))
            x_mat = np.vstack(x_blocks) if x_blocks else np.zeros((0, len(f_names)), dtype=float)
            y_vec = np.concatenate(y_blocks) if y_blocks else np.empty(0, dtype=float)
            sigma_d = np.concatenate(sigmas) if sigmas else np.empty(0)
        elif isinstance(raw_ds, Mapping):
            f_names = tuple(str(f) for f in raw_ds["feature_names"])
            x_mat = np.asarray(raw_ds["x_rows"], dtype=float)
            y_vec = np.asarray(raw_ds["y_values"], dtype=float).reshape(-1)
            if x_mat.ndim == 1 and len(f_names) == 1:
                x_mat = x_mat.reshape(-1, 1)
            if "noise_sigma" in raw_ds and raw_ds["noise_sigma"] is not None:
                sigma_d = max(float(raw_ds["noise_sigma"]), 1e-12)
            elif "tolerance" in raw_ds and raw_ds["tolerance"] is not None:
                sigma_d = max(DEFAULT_PUBLIC_NOISE_SCALE_RATIO * float(raw_ds["tolerance"]), 1e-6)
            else:
                sigma_d = 1.0
        else:
            raise ValueError(f"Unsupported dataset format for domain {dom!r}")

        if x_mat.ndim != 2 or x_mat.shape != (y_vec.size, len(f_names)) or y_vec.size == 0:
            raise ValueError(f"Domain {dom!r} requires non-empty aligned x_rows and y_values")
        _require_finite(x_mat, f"joint fit x_rows[{dom}]")
        _require_finite(y_vec, f"joint fit y_values[{dom}]")

        expr_d = (
            expression_by_domain.strip()
            if isinstance(expression_by_domain, str)
            else str(expression_by_domain[dom]).strip()
        )
        _parse_basis_term(expr_d)
        rmap_d = {str(k): str(v) for k, v in ((feature_role_maps or {}).get(dom) or {}).items()}
        env_d = build_feature_env(f_names, x_mat, rmap_d if rmap_d else None)
        called_d = _transitive_registry_concepts(expr_d, concept_registry)
        first, means, scales = _unique_input_support(x_mat, y_vec, sigma_d)
        support_indices.append(row_offset + first)
        row_offset += len(y_vec)
        loc_p_d = tuple(dict.fromkeys(str(p) for p in ((local_params_by_domain or {}).get(dom) or ())))

        norm_domains.append(
            {
                "domain": dom,
                "expr": expr_d,
                "compiled_expr": _compile_basis_term(expr_d),
                "feature_names": f_names,
                "x_mat": x_mat,
                "y_vec": y_vec,
                "support_indices": first,
                "support_y": means,
                "support_sigma": scales,
                "env": {
                    k_e: (v_e if (type(v_e) is np.ndarray and v_e.dtype == np.float64) else (np.asarray(v_e, dtype=float) if isinstance(v_e, (np.ndarray, list, tuple)) else float(v_e)))
                    for k_e, v_e in env_d.items()
                },
                "work_env": {
                    k_e: (v_e if (type(v_e) is np.ndarray and v_e.dtype == np.float64) else (np.asarray(v_e, dtype=float) if isinstance(v_e, (np.ndarray, list, tuple)) else float(v_e)))
                    for k_e, v_e in env_d.items()
                },
                "called_cids": called_d,
                "local_params": loc_p_d,
                "concept_bindings": (concept_param_bindings_by_domain or {}).get(dom),
            }
        )

    # Build disambiguated global parameter table: shared `theta` + per-domain `dom::lp`
    frozen_global: dict[str, float] = {str(k): float(v) for k, v in (frozen_params or {}).items()}
    if anchor_dom and anchor_local_values:
        for lp_k, lp_v in anchor_local_values.items():
            frozen_global[f"{anchor_dom}::{lp_k}"] = float(lp_v)

    local_qual_names: list[str] = []
    qual_to_dom_lp: dict[str, tuple[str, str]] = {}
    for d_rec in norm_domains:
        dom = d_rec["domain"]
        for lp in d_rec["local_params"]:
            qname = f"{dom}::{lp}"
            local_qual_names.append(qname)
            qual_to_dom_lp[qname] = (dom, lp)

    all_joint_params = (*shared_tuple, *local_qual_names)
    bounds_joint: dict[str, tuple[float, float]] = {}
    init_joint: dict[str, float] = {}
    raw_init_shared = {str(k): float(v) for k, v in (param_init or {}).items()}
    mean_shared = {str(k): float(v) for k, v in (prior_mean or {}).items()}

    for sp in shared_tuple:
        lo_r, hi_r = (param_bounds or {}).get(sp, (None, None))
        lo_f = -np.inf if lo_r is None else float(lo_r)
        hi_f = np.inf if hi_r is None else float(hi_r)
        if lo_f > hi_f:
            raise ValueError(f"Invalid bounds for shared param {sp!r}: ({lo_f}, {hi_f})")
        if math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f == hi_f and sp not in frozen_global:
            frozen_global[sp] = lo_f
        bounds_joint[sp] = (lo_f, hi_f)
        s_val = raw_init_shared.get(sp, mean_shared.get(sp, 0.5 * (lo_f + hi_f) if (math.isfinite(lo_f) and math.isfinite(hi_f)) else 1.0))
        init_joint[sp] = float(np.clip(s_val, lo_f, hi_f))

    for qname in local_qual_names:
        dom, lp = qual_to_dom_lp[qname]
        dom_bmap = (local_param_bounds_by_domain or {}).get(dom) or {}
        fallback_bounds = (param_bounds or {}).get(qname, (param_bounds or {}).get(lp, (None, None)))
        lo_r, hi_r = dom_bmap.get(lp, fallback_bounds)
        lo_f = -np.inf if lo_r is None else float(lo_r)
        hi_f = np.inf if hi_r is None else float(hi_r)
        if lo_f > hi_f:
            raise ValueError(f"Invalid bounds for local param {qname!r}: ({lo_f}, {hi_f})")
        if math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f == hi_f and qname not in frozen_global:
            frozen_global[qname] = lo_f
        bounds_joint[qname] = (lo_f, hi_f)
        dom_imap = (local_param_init_by_domain or {}).get(dom) or {}
        l_val = float(dom_imap.get(lp, raw_init_shared.get(lp, 0.5 * (lo_f + hi_f) if (math.isfinite(lo_f) and math.isfinite(hi_f)) else 1.0)))
        init_joint[qname] = float(np.clip(l_val, lo_f, hi_f))

    # Check explicit pins as well as the effective anchor, even when their names overlap.
    for pins in (frozen_params or {}, frozen_global):
        for pname, value in pins.items():
            lo, hi = bounds_joint.get(pname, (param_bounds or {}).get(pname, (None, None)))
            v = float(value)
            if not math.isfinite(v) or (lo is not None and v < lo - 1e-9) or (hi is not None and v > hi + 1e-9):
                return {"ok": False, "reason": "frozen_param_out_of_bounds", "parameter": pname}

    # If `gauge_anchor_domain` is specified without explicit `anchor_local_values`, detect pure scale gauge
    # collinearity on the anchor domain and pin that anchor scale parameter at its reference init (default 1.0).
    if anchor_dom and not anchor_local_values:
        anchor_rec = next(r for r in norm_domains if r["domain"] == anchor_dom)
        anchor_lps = [lp for lp in anchor_rec["local_params"] if f"{anchor_dom}::{lp}" not in frozen_global]
        free_sp_probe = [sp for sp in shared_tuple if sp not in frozen_global]
        if anchor_lps and free_sp_probe:
            probe_p = {sp: (init_joint[sp] if abs(init_joint[sp]) > 1e-4 else 1.0) for sp in shared_tuple}
            for lp in anchor_rec["local_params"]:
                qv = init_joint[f"{anchor_dom}::{lp}"]
                probe_p[lp] = qv if abs(qv) > 1e-4 else 1.0

            def _anchor_pred(pd: dict[str, float]) -> np.ndarray:
                ev_e, eff_r, eff_c = _bind_trial_params_for_eval(
                    anchor_rec["env"], pd, concept_registry, anchor_rec["concept_bindings"], anchor_rec["called_cids"]
                )
                with np.errstate(all="ignore"):
                    out_a = evaluate_basis_term(anchor_rec["expr"], ev_e, strict=False, concept_registry=eff_r, concept_param_bindings=eff_c)
                predictions = np.broadcast_to(out_a, anchor_rec["y_vec"].shape)
                return predictions[anchor_rec["support_indices"]] / anchor_rec["support_sigma"]

            probe_summary = analyze_parameter_identifiability(
                _anchor_pred,
                shared_params=free_sp_probe,
                local_params=anchor_lps,
                param_values=probe_p,
                y_values=anchor_rec["support_y"] / anchor_rec["support_sigma"],
                residual_sigma=1.0,
                gauge_anchor_domain="",
                n_unique_rows=len(anchor_rec["support_indices"]),
            )
            if probe_summary.gauge_ambiguity_detected:
                # Pin the first collinear local scale parameter on `anchor_dom` to reference gauge `1.0` (clamped to bounds)
                for lp in anchor_lps:
                    if probe_summary.identifiability_status.get(lp) != "identified":
                        q_pin = f"{anchor_dom}::{lp}"
                        lo_p, hi_p = bounds_joint.get(q_pin, (-np.inf, np.inf))
                        pin_val = float(np.clip(1.0 if (lo_p <= 1.0 <= hi_p) else init_joint[q_pin], lo_p, hi_p))
                        frozen_global[q_pin] = pin_val
                        bounds_joint.pop(q_pin, None)
                        break

    free_joint = tuple(p for p in all_joint_params if p not in frozen_global)
    low_vec = np.asarray([bounds_joint[p][0] for p in free_joint], dtype=float)
    high_vec = np.asarray([bounds_joint[p][1] for p in free_joint], dtype=float)
    seed_vec = np.asarray([np.clip(init_joint[p], bounds_joint[p][0], bounds_joint[p][1]) for p in free_joint], dtype=float)

    prior_p_order, prior_mu, prior_l_mat, prior_reg_set = _resolve_prior_penalty_spec(
        shared_tuple,
        prior_mean=prior_mean,
        prior_precision_sqrt=prior_precision_sqrt,
        prior_param_names=prior_param_names,
        shared_param_names=shared_tuple,
    )

    y_concat = np.concatenate([r["y_vec"] for r in norm_domains])

    unique_idx = np.concatenate(support_indices)
    unique_y = np.concatenate([r["support_y"] for r in norm_domains])
    total_unique_x = len(unique_idx)
    unique_sigma = np.concatenate([r["support_sigma"] for r in norm_domains])

    def _assemble_joint(free_vec: np.ndarray) -> dict[str, float]:
        out = dict(frozen_global)
        for idx_p, pname in enumerate(free_joint):
            out[pname] = float(free_vec[idx_p])
        return out

    def _eval_joint_standardized_and_raw(j_dict: dict[str, float]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        shared_map = {sp: j_dict[sp] for sp in shared_tuple}
        preds_by_dom: dict[str, np.ndarray] = {}
        blocks: list[np.ndarray] = []
        for r in norm_domains:
            dom = r["domain"]
            compiled_d = r["compiled_expr"]
            if not r["called_cids"]:
                w_env = r["work_env"]
                for sp, sv in shared_map.items():
                    w_env[sp] = sv
                for lp in r["local_params"]:
                    w_env[lp] = j_dict[f"{dom}::{lp}"]
                with np.errstate(all="ignore"):
                    raw_p = compiled_d(w_env, r["expr"], False, None, None, None, ())
                    pred_d = raw_p if (type(raw_p) is np.ndarray and raw_p.shape == r["y_vec"].shape) else np.asarray(np.broadcast_to(raw_p, r["y_vec"].shape), dtype=float)
            else:
                dom_params = {**shared_map, **{lp: j_dict[f"{dom}::{lp}"] for lp in r["local_params"]}}
                ev_e, eff_r, eff_c = _bind_trial_params_for_eval(
                    r["env"], dom_params, concept_registry, r["concept_bindings"], r["called_cids"]
                )
                with np.errstate(all="ignore"):
                    raw_p = compiled_d(ev_e, r["expr"], False, eff_r, None, eff_c, ())
                    pred_d = raw_p if (type(raw_p) is np.ndarray and raw_p.shape == r["y_vec"].shape) else np.asarray(np.broadcast_to(raw_p, r["y_vec"].shape), dtype=float)
            if not np.all(np.isfinite(pred_d)):
                raise ValueError(f"Non-finite prediction in {dom}")
            preds_by_dom[dom] = pred_d
            blocks.append(pred_d)
        return np.concatenate(blocks), preds_by_dom

    n_aug = total_unique_x + (prior_l_mat.shape[0] if prior_l_mat.size > 0 else 0)
    pen_val = min(1e50, max(1.0, float(np.max(np.abs(unique_y / unique_sigma)))) * 1e6)
    pen_vec = np.full(n_aug, pen_val, dtype=float)

    def _joint_residual(free_vec: np.ndarray) -> np.ndarray:
        try:
            jd = _assemble_joint(free_vec)
            pred_all, _ = _eval_joint_standardized_and_raw(jd)
            r_data = (pred_all[unique_idx] - unique_y) / unique_sigma
            if prior_l_mat.size > 0:
                th_vec = np.asarray([jd[p] for p in prior_p_order], dtype=float)
                r_prior = prior_l_mat @ (th_vec - prior_mu)
                r_tot = np.concatenate([r_data, r_prior])
            else:
                r_tot = r_data
            return r_tot if np.all(np.isfinite(r_tot)) else pen_vec
        except (KeyError, ValueError, ArithmeticError, np.linalg.LinAlgError):
            return pen_vec

    total_nfev = 0
    ok_fit = True
    if len(free_joint) == 0:
        best_free = np.empty(0, dtype=float)
        best_jdict = _assemble_joint(best_free)
        try:
            pred_concat, preds_by_dom = _eval_joint_standardized_and_raw(best_jdict)
            best_reg_obj = float(np.sum(_joint_residual(best_free) ** 2))
            total_nfev = 1
        except (KeyError, ValueError, ArithmeticError):
            ok_fit = False
            pred_concat = np.full_like(y_concat, np.nan)
            preds_by_dom = {r["domain"]: np.full_like(r["y_vec"], np.nan) for r in norm_domains}
            best_reg_obj = float("inf")
    else:
        starts: list[np.ndarray] = [seed_vec.copy()]
        one_s = np.clip(np.ones(len(free_joint), dtype=float), low_vec, high_vec)
        if not np.allclose(one_s, seed_vec, rtol=0.0, atol=1e-12):
            starts.append(one_s)
        rng = np.random.default_rng(int(seed))
        for scale in (1.0, 4.0):
            s_lo = np.where(np.isfinite(low_vec), np.maximum(low_vec, seed_vec - scale), seed_vec - scale)
            s_hi = np.where(np.isfinite(high_vec), np.minimum(high_vec, seed_vec + scale), seed_vec + scale)
            s_hi = np.maximum(s_lo, s_hi)
            for row_s in s_lo + (s_hi - s_lo) * rng.random((4, len(free_joint))):
                starts.append(np.clip(row_s, low_vec, high_vec))

        scored_starts: list[tuple[float, int, np.ndarray]] = []
        for idx_s, st in enumerate(starts):
            r_s = _joint_residual(st)
            total_nfev += 1
            scored_starts.append((float(np.sum(r_s**2)), idx_s, st))
        scored_starts.sort(key=lambda item: (item[0], item[1]))

        best_reg_obj = float("inf")
        best_free = seed_vec.copy()
        any_ok = False
        for s_rank, (_, _, st_init) in enumerate(scored_starts[:3]):
            if s_rank >= 2 and any_ok and best_reg_obj <= 1.5 * float(total_unique_x):
                break
            with np.errstate(all="ignore"):
                res = least_squares(
                    _joint_residual,
                    np.clip(st_init, low_vec, high_vec),
                    bounds=(low_vec, high_vec),
                    method="trf",
                    max_nfev=max(30, int(max_nfev)),
                    ftol=1e-8,
                    xtol=1e-8,
                    gtol=1e-8,
                )
            total_nfev += int(res.nfev)
            c_obj = float(np.sum(res.fun**2))
            prev_best = best_reg_obj
            if math.isfinite(c_obj) and (not any_ok or c_obj < best_reg_obj - 1e-12):
                best_reg_obj = c_obj
                best_free = res.x.copy()
                any_ok = True
            if any_ok and (
                (best_reg_obj <= 1e-14 and prior_l_mat.size == 0)
                or (s_rank >= 1 and math.isfinite(prev_best) and abs(c_obj - prev_best) <= 1e-6 * max(1.0, prev_best) and best_reg_obj <= 2.0 * float(total_unique_x))
            ):
                break

        best_jdict = _assemble_joint(best_free)
        try:
            pred_concat, preds_by_dom = _eval_joint_standardized_and_raw(best_jdict)
            ok_fit = bool(any_ok and np.all(np.isfinite(pred_concat)) and best_reg_obj < 0.99 * float(np.sum(pen_vec**2)))
        except (KeyError, ValueError, ArithmeticError):
            pred_concat = np.full_like(y_concat, np.nan)
            preds_by_dom = {r["domain"]: np.full_like(r["y_vec"], np.nan) for r in norm_domains}
            ok_fit = False

    # Standardized joint prediction callable (`y_tilde = y / sigma`, `residual_sigma = 1.0`) for exact weighted Schur Fisher `I_{theta|eta}`
    y_tilde = unique_y / unique_sigma

    def _joint_pred_tilde(pd: dict[str, float]) -> np.ndarray:
        raw_cat, _ = _eval_joint_standardized_and_raw(pd)
        return raw_cat[unique_idx] / unique_sigma

    support = analyze_parameter_identifiability(
        _joint_pred_tilde,
        shared_params=shared_tuple,
        local_params=tuple(local_qual_names),
        param_values=best_jdict,
        n_unique_rows=total_unique_x,
        y_values=y_tilde,
        residual_sigma=1.0,
        gauge_anchor_domain=anchor_dom,
        regularized_params=prior_reg_set,
        frozen_params=frozen_global,
    )

    # Recompute unweighted RSS/AICc cleanly on actual `y_concat - pred_concat`
    if ok_fit:
        rss_joint = float(np.sum((y_concat - pred_concat) ** 2))
        rmse_joint = float(math.sqrt(rss_joint / float(y_concat.size)))
        rmse_by_dom = {
            r["domain"]: float(math.sqrt(float(np.mean((r["y_vec"] - preds_by_dom[r["domain"]]) ** 2))))
            for r in norm_domains
        }
        aicc_st, aicc_v = compute_aicc_safe(
            float(np.sum((unique_y - pred_concat[unique_idx]) ** 2)),
            total_unique_x,
            max(0, support.effective_dof - 1),
            include_variance_param=True,
        )
        support = ParameterSupportSummary(
            parameter_names=support.parameter_names,
            identifiability_status=support.identifiability_status,
            jacobian_rank=support.jacobian_rank,
            condition_number=support.condition_number,
            schur_min_eigenvalue=support.schur_min_eigenvalue,
            schur_param_eigenvalues=support.schur_param_eigenvalues,
            gauge_anchor_domain=support.gauge_anchor_domain,
            gauge_ambiguity_detected=support.gauge_ambiguity_detected,
            unique_support_rows=support.unique_support_rows,
            effective_dof=support.effective_dof,
            n_observations=int(y_concat.size),
            aicc_status=aicc_st,
            aicc_value=aicc_v,
        )
    else:
        rss_joint = float("inf")
        rmse_joint = float("inf")
        rmse_by_dom = {r["domain"]: float("inf") for r in norm_domains}

    # Estimate shared parameter posterior precision `I_{theta|eta} + P_prior` & `V_theta = pinv(...)`
    p_sh = len(shared_tuple)
    if ok_fit and p_sh > 0:
        free_sh = [sp for sp in shared_tuple if sp not in frozen_global]
        free_loc = [qp for qp in local_qual_names if qp not in frozen_global]

        def _jac_cols(plist: list[str]) -> np.ndarray:
            if not plist:
                return np.zeros((y_tilde.size, 0), dtype=float)
            cols_j: list[np.ndarray] = []
            for pn in plist:
                v0 = float(best_jdict[pn])
                h = 1e-6 * max(1.0, abs(v0))
                with np.errstate(all="ignore"):
                    fp = _joint_pred_tilde({**best_jdict, pn: v0 + h})
                    fm = _joint_pred_tilde({**best_jdict, pn: v0 - h})
                    cols_j.append(np.nan_to_num((fp - fm) / (2.0 * h), nan=0.0, posinf=0.0, neginf=0.0))
            return np.column_stack(cols_j)

        jt = _jac_cols(free_sh)
        je = _jac_cols(free_loc)
        with np.errstate(all="ignore"):
            itt_f = jt.T @ jt
            if je.shape[1] > 0:
                ite_f = jt.T @ je
                iee_f = je.T @ je
                schur_f = itt_f - ite_f @ np.linalg.pinv(iee_f, rcond=1e-8) @ ite_f.T
            else:
                schur_f = itt_f
            schur_f = 0.5 * (schur_f + schur_f.T)

        i_post_sh = np.zeros((p_sh, p_sh), dtype=float)
        sh_idx = {sp: i for i, sp in enumerate(shared_tuple)}
        for a_i, spa in enumerate(free_sh):
            for b_i, spb in enumerate(free_sh):
                i_post_sh[sh_idx[spa], sh_idx[spb]] = float(schur_f[a_i, b_i])
        if prior_l_mat.size > 0:
            p_mat_sh = prior_l_mat.T @ prior_l_mat
            for a_i, spa in enumerate(prior_p_order):
                if spa not in sh_idx:
                    continue
                for b_i, spb in enumerate(prior_p_order):
                    if spb not in sh_idx:
                        continue
                    i_post_sh[sh_idx[spa], sh_idx[spb]] += float(p_mat_sh[a_i, b_i])
        i_post_sh = 0.5 * (i_post_sh + i_post_sh.T)
        with np.errstate(all="ignore"):
            evals, evecs = np.linalg.eigh(i_post_sh)
            clean_evals = np.where(evals > 1e-9, evals, 0.0)
            v_theta = evecs @ np.diag(np.where(clean_evals > 0.0, 1.0 / np.maximum(clean_evals, 1e-18), 0.0)) @ evecs.T
            l_inv_post = np.diag(np.sqrt(clean_evals)) @ evecs.T
    else:
        v_theta = np.zeros((p_sh, p_sh), dtype=float)
        l_inv_post = np.zeros((p_sh, p_sh), dtype=float)

    shared_hat = {sp: float(best_jdict[sp]) for sp in shared_tuple}
    local_hat = {
        r["domain"]: {lp: float(best_jdict[f"{r['domain']}::{lp}"]) for lp in r["local_params"]}
        for r in norm_domains
    }
    elapsed_ms = float((time.process_time() - t_start) * 1000.0)
    return {
        "ok": bool(ok_fit),
        "shared_params": shared_hat,
        "local_params_by_domain": local_hat,
        "shared_covariance": v_theta,
        "prior_precision_sqrt": l_inv_post,
        "predictions_by_domain": preds_by_dom,
        "rmse_by_domain": rmse_by_dom,
        "rss": rss_joint,
        "rmse": rmse_joint,
        "regularized_objective": float(best_reg_obj) if ok_fit else float("inf"),
        "nfev": int(total_nfev),
        "fit_cpu_ms": elapsed_ms,
        "support_summary": support,
        "aicc_status": support.aicc_status,
        "aicc_value": support.aicc_value,
        "effective_dof": support.effective_dof,
    }


_TEMPORAL_FEATURE_PREFIXES: tuple[str, ...] = ("ctx_t", "time_", "t_ctx", "epoch_")
_TEMPORAL_FEATURE_EXACT: frozenset[str] = frozenset({"ctx_t", "t", "time", "time_idx", "step_time", "t_step", "epoch"})


def scope_guard_for_time_window(
    time_col: str,
    min_t: float | None,
    max_t: float | None,
) -> list[dict[str, Any]]:
    """Build conjunctive public time/context window guard separating temporal drift (`theta_t`) from revealed regimes."""
    if not isinstance(time_col, str) or not time_col.strip():
        raise ValueError("time_col must be a non-empty string")
    tc = time_col.strip()
    if tc in FORBIDDEN_OBSERVATION_KEYS:
        raise ValueError(f"Zero-leakage violation: forbidden time_col {tc!r}")
    _parse_basis_term(tc)
    if min_t is not None and (isinstance(min_t, bool) or not isinstance(min_t, (int, float, np.integer, np.floating)) or not math.isfinite(float(min_t))):
        raise ValueError(f"min_t must be a finite float or None, got {min_t!r}")
    if max_t is not None and (isinstance(max_t, bool) or not isinstance(max_t, (int, float, np.integer, np.floating)) or not math.isfinite(float(max_t))):
        raise ValueError(f"max_t must be a finite float or None, got {max_t!r}")
    if min_t is not None and max_t is not None and float(min_t) > float(max_t):
        raise ValueError(f"min_t ({min_t}) cannot exceed max_t ({max_t})")
    guards: list[dict[str, Any]] = []
    if min_t is not None:
        guards.append({"field": tc, "op": ">=", "value": float(min_t)})
    if max_t is not None:
        guards.append({"field": tc, "op": "<=", "value": float(max_t)})
    return guards


def is_temporal_drift_scoped(node: TheoryNode) -> bool:
    """Return `True` iff `node` is explicitly scoped to a public temporal/context window (`theta_t`), not timeless `x`."""
    explicit_flag = node.metadata.get("temporal_drift_scoped")
    if isinstance(explicit_flag, bool):
        return explicit_flag
    explicit_tcol = str(node.metadata.get("time_window_col") or node.metadata.get("temporal_feature_name") or "").strip()
    if not node.scope_guard:
        return bool(explicit_tcol)
    for rule in node.scope_guard:
        if not isinstance(rule, dict):
            continue
        f_expr = str(rule.get("field", "")).strip()
        if not f_expr:
            continue
        if explicit_tcol and f_expr == explicit_tcol:
            return True
        try:
            vars_in_guard = extract_basis_variables([f_expr])
        except (SyntaxError, ValueError):
            continue
        for v_name in vars_in_guard:
            if (
                (explicit_tcol and v_name == explicit_tcol)
                or v_name in _TEMPORAL_FEATURE_EXACT
                or any(v_name.startswith(pref) for pref in _TEMPORAL_FEATURE_PREFIXES)
            ):
                return True
    return False


def evaluate_scope_guard_mask(
    scope_guard: list[dict[str, Any]],
    feature_names: tuple[str, ...] | list[str],
    x_rows: np.ndarray,
    feature_role_map: dict[str, str] | None = None,
) -> np.ndarray:
    """Evaluate conjunctive `scope_guard` rules on every row via `wormhole_forest.evaluate_predicate_rule`.

    Supports direct feature names, mapped `feature_role_map` aliases, and composite dimensionless guard fields.
    """
    return _scope_guard_matches(scope_guard, feature_names, x_rows, feature_role_map)[0]


def _scope_guard_matches(
    scope_guard: list[dict[str, Any]],
    feature_names: tuple[str, ...] | list[str],
    x_rows: np.ndarray,
    feature_role_map: dict[str, str] | None,
) -> tuple[np.ndarray, np.ndarray]:
    n_rows = x_rows.shape[0]
    invalid = np.zeros(n_rows, dtype=bool)
    if not scope_guard:
        return np.ones(n_rows, dtype=bool), invalid
    if n_rows == 0:
        return invalid, invalid.copy()

    vec_env = build_feature_env(feature_names, x_rows, feature_role_map=feature_role_map)
    derived_cols: dict[str, np.ndarray] = {}
    for rule in scope_guard:
        field_expr = str(rule.get("field", ""))
        if field_expr and field_expr not in vec_env and field_expr not in derived_cols:
            try:
                derived_cols[field_expr] = np.asarray(evaluate_basis_term(field_expr, vec_env), dtype=float)
            except (ValueError, KeyError, SyntaxError, ArithmeticError):
                # One invalid row must not erase valid guard matches in the rest of a batch.
                derived = np.full(n_rows, np.nan, dtype=float)
                for row_idx in range(n_rows):
                    try:
                        derived[row_idx] = evaluate_basis_term(
                            field_expr, {key: values[row_idx] for key, values in vec_env.items()},
                        )
                    except (ValueError, KeyError, SyntaxError, ArithmeticError):
                        continue
                derived_cols[field_expr] = derived

    mask = np.ones(n_rows, dtype=bool)
    for row_idx in range(n_rows):
        row_features: dict[str, Any] = {k: float(col[row_idx]) for k, col in vec_env.items()}
        row_features.update({key: float(col[row_idx]) for key, col in derived_cols.items() if np.isfinite(col[row_idx])})
        for rule in scope_guard:
            try:
                verdict = evaluate_predicate_rule(rule, row_features) if rule.get("value") is not None else "UNKNOWN"
            except (TypeError, ValueError):
                verdict = "UNKNOWN"
            if verdict != "TRUE":
                mask[row_idx] = False
                invalid[row_idx] = verdict == "UNKNOWN"
                break
    return mask, invalid


def canonical_node_source_roles(node: TheoryNode) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Derive deterministic `(source_vars, canonical_roles)` purely from AST order (`G1` — zero dict-order dependence)."""
    if node.layer_role == "concept":
        raw_c = node.metadata.get("concept_contract")
        if isinstance(raw_c, dict):
            c_obj = ConceptContract.from_dict(raw_c)
            return c_obj.input_roles, tuple(f"__r{idx}" for idx in range(len(c_obj.input_roles)))
    symbolic = node.metadata.get("symbolic_mechanism")
    if symbolic is not None:
        mech = symbolic if isinstance(symbolic, SymbolicMechanism) else SymbolicMechanism.from_dict(symbolic)
        params = set(mech.linear_parameters) | set(mech.nonlinear_parameters)
        s_vars = tuple(v for v in extract_basis_variables([mech.expression]) if v not in params)
        canon_roles = tuple(
            f"__r{idx}" for idx in range(len(s_vars) + len(params)) if f"__r{idx}" not in params
        )[: len(s_vars)]
        return s_vars, canon_roles
    if node.basis_terms:
        s_vars_list, _, _ = canonicalize_basis_skeleton(node.basis_terms)
        s_vars = tuple(s_vars_list)
        canon_roles = tuple(f"__r{idx}" for idx in range(len(s_vars)))
        return s_vars, canon_roles
    return (), ()


def resolve_canonical_wormhole_bindings(
    s_vars: tuple[str, ...] | list[str],
    canon_roles: tuple[str, ...] | list[str],
    input_mapping: dict[str, Any] | None,
    *,
    source_feature_map: dict[str, str] | None = None,
    node_id: str = "",
) -> tuple[dict[str, str], dict[str, str], dict[str, float], dict[str, float]]:
    """Deterministically resolve `(donor_var_to_target, canon_role_to_target, donor_scales, donor_shifts)` (`G1`).

    Never relies on Python/JSON dict key insertion order or naive lexicographic string sorting (`__r10` vs `__r2`).
    Fails closed (`ValueError`) whenever non-canonical role keys cannot be unambiguously paired with `s_vars`.
    """
    sv_tuple = tuple(str(v) for v in s_vars)
    cr_tuple = tuple(str(r) for r in canon_roles)
    if len(sv_tuple) != len(cr_tuple):
        raise ValueError(f"Mismatched source_vars {sv_tuple!r} and canonical roles {cr_tuple!r} on {node_id!r}")
    if not input_mapping:
        ident_d = {sv: sv for sv in sv_tuple}
        ident_r = {cr: sv for cr, sv in zip(cr_tuple, sv_tuple)}
        return ident_d, ident_r, {sv: 1.0 for sv in sv_tuple}, {sv: 0.0 for sv in sv_tuple}
    if not isinstance(input_mapping, dict):
        raise ValueError(f"Invalid wormhole_input_mapping on {node_id!r}")

    rmap = input_mapping.get("role_map") or {}
    scales = input_mapping.get("scales") or {}
    shifts = input_mapping.get("shifts") or {}
    explicit_src_roles = input_mapping.get("source_variable_roles")
    explicit_tgt_binds = input_mapping.get("target_role_bindings")
    if not isinstance(rmap, dict) or not isinstance(scales, dict) or not isinstance(shifts, dict):
        raise ValueError(f"Malformed wormhole_input_mapping components on {node_id!r}")

    for k_sc, v_sc in scales.items():
        if isinstance(v_sc, bool) or not isinstance(v_sc, (int, float)) or not math.isfinite(float(v_sc)) or abs(float(v_sc)) < 1e-12:
            raise ValueError(f"Invalid wormhole input scale {v_sc!r} for {k_sc!r} on {node_id!r}")
    for k_sh, v_sh in shifts.items():
        if isinstance(v_sh, bool) or not isinstance(v_sh, (int, float)) or not math.isfinite(float(v_sh)):
            raise ValueError(f"Invalid wormhole input shift {v_sh!r} for {k_sh!r} on {node_id!r}")

    if not sv_tuple:
        if rmap or scales or shifts:
            raise ValueError(f"Cannot resolve wormhole input_mapping without source variables on {node_id!r}")
        return {}, {}, {}, {}

    # Unambiguous declared slot aliases from `source_feature_map` (e.g. intermediate node `feature_role_map={'r': 'q'}`)
    alias_slots: dict[str, list[int]] = {}
    if isinstance(source_feature_map, dict) and source_feature_map:
        for idx, (sv, cr) in enumerate(zip(sv_tuple, cr_tuple)):
            for cand_k in (sv, cr):
                if cand_k in source_feature_map:
                    alias_name = str(source_feature_map[cand_k])
                    if alias_name not in sv_tuple and alias_name not in cr_tuple:
                        alias_slots.setdefault(alias_name, []).append(idx)
    alias_to_slot: dict[str, int] = {
        a_name: sorted(set(slot_list))[0]
        for a_name, slot_list in alias_slots.items()
        if len(set(slot_list)) == 1
    }

    donor_var_to_target: dict[str, str] = {}
    if isinstance(explicit_tgt_binds, dict) and explicit_tgt_binds:
        if explicit_src_roles is not None and tuple(str(x) for x in explicit_src_roles) != sv_tuple:
            raise ValueError(
                f"Explicit source_variable_roles {explicit_src_roles!r} != donor canonical {sv_tuple!r} on {node_id!r}"
            )
        if set(str(k) for k in explicit_tgt_binds.keys()) != set(sv_tuple):
            raise ValueError(
                f"Explicit target_role_bindings keys {sorted(explicit_tgt_binds)!r} != {sv_tuple!r} on {node_id!r}"
            )
        donor_var_to_target = {sv: str(explicit_tgt_binds[sv]) for sv in sv_tuple}
        # Verify `rmap` if non-empty does not contradict `donor_var_to_target`
        for rk, rv in rmap.items():
            rk_s, rv_s = str(rk), str(rv)
            if rk_s in sv_tuple and donor_var_to_target[rk_s] != rv_s:
                raise ValueError(f"role_map[{rk_s!r}]={rv_s!r} contradicts target_role_bindings on {node_id!r}")
            if rk_s in cr_tuple and donor_var_to_target[sv_tuple[cr_tuple.index(rk_s)]] != rv_s:
                raise ValueError(f"role_map[{rk_s!r}]={rv_s!r} contradicts target_role_bindings on {node_id!r}")
            if rk_s in alias_to_slot and donor_var_to_target[sv_tuple[alias_to_slot[rk_s]]] != rv_s:
                raise ValueError(f"role_map[{rk_s!r}]={rv_s!r} contradicts target_role_bindings on {node_id!r}")
    elif rmap:
        if len(rmap) != len(sv_tuple):
            raise ValueError(
                f"Wormhole role_map arity {len(rmap)} != donor variable count {len(sv_tuple)} on {node_id!r}"
            )
        by_idx: dict[int, str] = {}
        for rk, rv in rmap.items():
            rk_s, rv_s = str(rk), str(rv)
            slot_idx: int | None = None
            if rk_s in sv_tuple:
                slot_idx = sv_tuple.index(rk_s)
            elif rk_s in cr_tuple:
                slot_idx = cr_tuple.index(rk_s)
            elif rk_s in alias_to_slot:
                slot_idx = alias_to_slot[rk_s]
            else:
                raise ValueError(
                    f"Ambiguous non-canonical wormhole role key {rk_s!r} for donor vars {sv_tuple!r} on {node_id!r}"
                )
            if slot_idx in by_idx and by_idx[slot_idx] != rv_s:
                raise ValueError(f"Conflicting role_map bindings for slot {slot_idx} on {node_id!r}")
            by_idx[slot_idx] = rv_s
        if len(by_idx) != len(sv_tuple):
            raise ValueError(f"Incomplete wormhole role_map bindings for {sv_tuple!r} on {node_id!r}")
        donor_var_to_target = {sv_tuple[i]: by_idx[i] for i in range(len(sv_tuple))}
    else:
        # Implicit same-name transform (`role_map == {}`): every referenced scale/shift key must match `sv_tuple`, `cr_tuple`, or `alias_to_slot`
        allowed_implicit = set(sv_tuple) | set(cr_tuple) | set(alias_to_slot.keys())
        stray = (set(str(k) for k in scales) | set(str(k) for k in shifts)) - allowed_implicit
        if stray:
            raise ValueError(
                f"Implicit wormhole transform references unknown variable(s) {sorted(stray)!r} vs {sv_tuple!r} on {node_id!r}"
            )
        slot_to_alias = {s_idx: a_key for a_key, s_idx in alias_to_slot.items()}
        for i, (sv, cr) in enumerate(zip(sv_tuple, cr_tuple)):
            if sv in scales or sv in shifts or cr in scales or cr in shifts or i not in slot_to_alias:
                donor_var_to_target[sv] = sv
            else:
                donor_var_to_target[sv] = slot_to_alias[i]

    canon_role_to_target = {cr_tuple[i]: donor_var_to_target[sv_tuple[i]] for i in range(len(sv_tuple))}
    target_counts = {tf: list(donor_var_to_target.values()).count(tf) for tf in set(donor_var_to_target.values())}

    # Build reverse lookup for any unambiguous slot key -> slot index
    key_to_slot: dict[str, int] = {}
    for i, (sv, cr) in enumerate(zip(sv_tuple, cr_tuple)):
        key_to_slot[sv] = i
        key_to_slot[cr] = i
        tf = donor_var_to_target[sv]
        if target_counts[tf] == 1 and tf not in key_to_slot:
            key_to_slot[tf] = i
    for a_key, s_idx in alias_to_slot.items():
        key_to_slot.setdefault(a_key, s_idx)

    donor_scales = {sv: 1.0 for sv in sv_tuple}
    seen_sc_slot: dict[int, float] = {}
    for k_sc, v_sc in scales.items():
        ks = str(k_sc)
        if ks not in key_to_slot:
            raise ValueError(f"Unmapped wormhole scale key {ks!r} on {node_id!r}")
        slot = key_to_slot[ks]
        fv = float(v_sc)
        if slot in seen_sc_slot and not math.isclose(seen_sc_slot[slot], fv, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Conflicting wormhole scales for slot {slot} on {node_id!r}")
        seen_sc_slot[slot] = fv
        donor_scales[sv_tuple[slot]] = fv

    donor_shifts = {sv: 0.0 for sv in sv_tuple}
    seen_sh_slot: dict[int, float] = {}
    for k_sh, v_sh in shifts.items():
        ks = str(k_sh)
        if ks not in key_to_slot:
            raise ValueError(f"Unmapped wormhole shift key {ks!r} on {node_id!r}")
        slot = key_to_slot[ks]
        fv = float(v_sh)
        if slot in seen_sh_slot and not math.isclose(seen_sh_slot[slot], fv, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"Conflicting wormhole shifts for slot {slot} on {node_id!r}")
        seen_sh_slot[slot] = fv
        donor_shifts[sv_tuple[slot]] = fv

    return donor_var_to_target, canon_role_to_target, donor_scales, donor_shifts


def pullback_scope_guard_affine(
    guards: list[dict[str, Any]],
    var_to_affine: dict[str, tuple[str, float, float]],
) -> tuple[list[dict[str, Any]], bool]:
    """Pull back guard predicates `G_AB` along `b_var = scale * c_feat + shift` (`G2` — flips `<`/`<=`/`>`/`>=` when `scale < 0`)."""
    if not guards:
        return [], True
    supported_ops = {"<", "<=", ">", ">=", "==", "!="}
    flip_ops = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
    pulled: list[dict[str, Any]] = []
    for rule in guards:
        if not isinstance(rule, dict) or "field" not in rule or "op" not in rule:
            return [], False
        f_raw = str(rule["field"]).strip()
        op = str(rule.get("op", ""))
        val = rule.get("value")
        if op not in supported_ops or isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return [], False
        if f_raw in var_to_affine:
            c_feat, sc, sh = var_to_affine[f_raw]
            if not math.isfinite(sc) or abs(sc) < 1e-12 or not math.isfinite(sh):
                return [], False
            new_val = (float(val) - sh) / sc
            new_op = flip_ops[op] if sc < 0.0 else op
            pulled.append({**rule, "field": c_feat, "op": new_op, "value": float(new_val)})
        else:
            try:
                parsed = ast.parse(f_raw, mode="eval")
                vars_in_f = extract_basis_variables([f_raw])
            except (SyntaxError, ValueError):
                return [], False
            if not vars_in_f or not set(vars_in_f) <= set(var_to_affine.keys()):
                return [], False
            # Substitute each upstream variable `v -> (sc * c_feat + sh)` via AST rewrite
            placeholder_map = {v: f"__pb_var_{idx}__" for idx, v in enumerate(vars_in_f)}
            rewritten = ast.unparse(_rewrite_ast_names(parsed, placeholder_map))
            for idx, v in enumerate(vars_in_f):
                c_feat, sc, sh = var_to_affine[v]
                if not math.isfinite(sc) or abs(sc) < 1e-12 or not math.isfinite(sh):
                    return [], False
                rewritten = rewritten.replace(f"__pb_var_{idx}__", f"({sc} * {c_feat} + {sh})")
            pulled.append({**rule, "field": rewritten, "op": op, "value": float(val)})
    return pulled, True


def _apply_wormhole_input_mapping_to_env(
    env: dict[str, np.ndarray],
    input_mapping: dict[str, Any] | None,
    node_id: str,
) -> dict[str, np.ndarray]:
    """Apply validated affine/scale input morphism `z_k = s_k * x_{role_map[k]} + t_k` fail-closed on NaN/Inf/0-scale."""
    if not input_mapping:
        return env
    if not isinstance(input_mapping, dict):
        raise ValueError(f"Invalid wormhole_input_mapping on {node_id!r}")
    out_env = dict(env)
    rmap = input_mapping.get("role_map") or {}
    scales = input_mapping.get("scales") or {}
    shifts = input_mapping.get("shifts") or {}
    if not isinstance(rmap, dict) or not isinstance(scales, dict) or not isinstance(shifts, dict):
        raise ValueError(f"Malformed wormhole_input_mapping components on {node_id!r}")

    for k_sc, v_sc in scales.items():
        if isinstance(v_sc, bool) or not isinstance(v_sc, (int, float)) or not math.isfinite(float(v_sc)) or abs(float(v_sc)) < 1e-12:
            raise ValueError(f"Invalid wormhole input scale {v_sc!r} for {k_sc!r} on {node_id!r}")
    for k_sh, v_sh in shifts.items():
        if isinstance(v_sh, bool) or not isinstance(v_sh, (int, float)) or not math.isfinite(float(v_sh)):
            raise ValueError(f"Invalid wormhole input shift {v_sh!r} for {k_sh!r} on {node_id!r}")

    if rmap:
        for role_var, target_feat in rmap.items():
            r_str = str(role_var)
            f_str = str(target_feat)
            if f_str not in env:
                raise KeyError(f"Wormhole role {r_str!r} maps to missing feature {f_str!r} on {node_id!r}")
            sc = float(scales.get(r_str, scales.get(f_str, 1.0)))
            sh = float(shifts.get(r_str, shifts.get(f_str, 0.0)))
            out_env[r_str] = _require_finite(sc * np.asarray(env[f_str], dtype=float) + sh, node_id)
    for key_var in set(scales) | set(shifts):
        k_str = str(key_var)
        if k_str not in rmap and k_str in out_env:
            sc = float(scales.get(k_str, 1.0))
            sh = float(shifts.get(k_str, 0.0))
            out_env[k_str] = _require_finite(sc * np.asarray(out_env[k_str], dtype=float) + sh, node_id)
    return out_env


def _apply_wormhole_output_mapping(
    pred: np.ndarray,
    output_mapping: dict[str, Any] | None,
    node_id: str,
) -> np.ndarray:
    """Apply validated affine/scale output morphism `y_target = scale * y_donor + shift` fail-closed on NaN/Inf/0-scale."""
    if not output_mapping:
        return pred
    if not isinstance(output_mapping, dict):
        raise ValueError(f"Invalid wormhole_output_mapping on {node_id!r}")
    sc = output_mapping.get("scale", 1.0)
    sh = output_mapping.get("shift", 0.0)
    if isinstance(sc, bool) or not isinstance(sc, (int, float)) or not math.isfinite(float(sc)) or abs(float(sc)) < 1e-12:
        raise ValueError(f"Invalid wormhole output scale {sc!r} on {node_id!r}")
    if isinstance(sh, bool) or not isinstance(sh, (int, float)) or not math.isfinite(float(sh)):
        raise ValueError(f"Invalid wormhole output shift {sh!r} on {node_id!r}")
    return _require_finite(float(sc) * np.asarray(pred, dtype=float) + float(sh), node_id)


def estimate_node_lipschitz_bound(
    node: TheoryNode,
    x_reference: np.ndarray | None = None,
    feature_names: tuple[str, ...] | list[str] | None = None,
    role_map: dict[str, str] | None = None,
    *,
    concept_registry: dict[str, ConceptContract] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
) -> float:
    """Estimate upper Lipschitz constant `L >= sup ||grad_x f_node(x)||_2` over reference box."""
    has_sym = bool(node.metadata.get("symbolic_mechanism"))
    if (not node.basis_terms or not node.weights) and not has_sym:
        return 0.0
    if x_reference is None or feature_names is None or x_reference.size == 0:
        return max(0.1, float(np.sum(np.abs(node.weights)))) if node.weights else 1.0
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
    wh_in = node.metadata.get("wormhole_input_mapping")
    wh_out = node.metadata.get("wormhole_output_mapping")
    eps = 1e-5

    eff_c_bindings = concept_param_bindings
    if eff_c_bindings is None and isinstance(node.metadata.get("concept_param_bindings"), dict):
        eff_c_bindings = node.metadata.get("concept_param_bindings")

    def _eval_at(mat: np.ndarray) -> np.ndarray:
        env = build_feature_env(feature_names, mat, feature_role_map=eff_rmap)
        env = _apply_wormhole_input_mapping_to_env(env, wh_in, node.node_id)
        if has_sym:
            sym_raw = node.metadata["symbolic_mechanism"]
            mech = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
            raw_y = np.broadcast_to(
                evaluate_basis_term(
                    mech.expression,
                    {**env, **mech.parameter_values},
                    concept_registry=concept_registry,
                    concept_param_bindings=eff_c_bindings,
                ),
                (n_rows,),
            )
        else:
            cols = [
                np.broadcast_to(
                    evaluate_basis_term(
                        t,
                        env,
                        concept_registry=concept_registry,
                        concept_param_bindings=eff_c_bindings,
                    ),
                    (n_rows,),
                )
                for t in node.basis_terms
            ]
            raw_y = np.column_stack(cols) @ np.asarray(node.weights, dtype=float)
        return _apply_wormhole_output_mapping(np.asarray(raw_y, dtype=float), wh_out, node.node_id)

    try:
        with np.errstate(over="ignore", invalid="ignore"):
            base_pred = _eval_at(x_arr)
            grad_sq = np.zeros(n_rows, dtype=float)
            for j in range(n_cols):
                x_pert = x_arr.copy()
                x_pert[:, j] += eps
                pert_pred = _eval_at(x_pert)
                grad_j = (pert_pred - base_pred) / eps
                grad_sq += grad_j**2
        return float(max(1e-4, np.max(np.sqrt(_require_finite(grad_sq, node.node_id)))))
    except (KeyError, ValueError, SyntaxError, ArithmeticError):
        return float("inf")


class RevisionTransaction:
    """Roll back theory structure and verification bindings while retaining appended evidence."""

    def __init__(self, theory: "GlobalTheoryState") -> None:
        self.theory = theory
        self._snapshot: dict[str, Any] | None = None
        self._obligation_bindings: dict[str, ExplanationObligation] = {}
        self._forest: PhilosophicalForest | None = None
        self._committed: bool = False
        self._rolled_back = False

    @property
    def structure_committed(self) -> bool:
        """Whether the transaction committed without reverting the candidate structure."""
        return self._committed and not self._rolled_back

    def __enter__(self) -> "RevisionTransaction":
        self._snapshot = self.theory._structure_snapshot()
        self._obligation_bindings = {
            evidence_id: replace(
                obligation,
                explanation_path=list(obligation.explanation_path),
                bound_node_versions=dict(obligation.bound_node_versions),
                bound_concept_versions=dict(obligation.bound_concept_versions),
                prediction_result=deepcopy(obligation.prediction_result),
            )
            for evidence_id, obligation in self.theory.obligations.items()
        }
        self._forest = self.theory.forest
        self._committed = False
        self._rolled_back = False
        return self

    def commit(self) -> None:
        self._committed = True

    def rollback(self) -> None:
        self._rolled_back = True
        if self._snapshot is not None and self._forest is not None:
            self.theory.forest = self._forest
            self.theory._restore_structure(self._snapshot)
            live = self.theory.obligations
            for evidence_id, previous in self._obligation_bindings.items():
                current = live.get(evidence_id)
                if current is not None and current.observation_digest == previous.observation_digest:
                    previous = _keep_first_validation(previous, current)
                live[evidence_id] = previous
            for evidence_id, current in live.items():
                if evidence_id in self._obligation_bindings:
                    continue
                live[evidence_id] = _unbound_obligation(current)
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
        self.wormholes: dict[str, GeneralizedWormhole] = {}
        self.obligations: dict[str, ExplanationObligation] = {}
        self.certificates: list[ConservativeExtensionCert] = []
        self.revision_history: list[dict[str, Any]] = []
        self.theory_version: int = 0
        self.next_candidate_seq: int = next_candidate_seq
        self.verification_receipts = VerificationReceiptStore()
        self.active_query_ledger: dict[str, dict[str, Any]] = {}
        self.lineage_id: str = ""
        self.generation_index: int = 0
        self.parent_checkpoint_digest: str = ""
        self.persistent_epistemic_debt: list[dict[str, Any]] = []
        self.archived_concept_snapshots: dict[str, dict[str, Any]] = {}
        self._concept_version_history: dict[str, dict[str, Any]] = {}

    def active_query_attempts_used(self) -> int:
        """Count all reserved external measurement attempts in this episode (`G3` — includes failed attempts)."""
        return len(self.active_query_ledger)

    def active_query_rows_used(self) -> int:
        """Count all requested external measurement rows in this episode (`G3` — includes failed attempts)."""
        return sum(int(rec.get("requested_rows", 0)) for rec in self.active_query_ledger.values())

    def _effective_wormhole_status(
        self,
        wh: GeneralizedWormhole,
        _seen: frozenset[str] = frozenset(),
    ) -> str:
        """Resolve effective wormhole lifecycle status including transitive `composed_from_ids` (`G2`)."""
        if wh.wormhole_id in _seen:
            return "revoked"
        if wh.epistemic_status == "revoked":
            return "revoked"
        next_seen = _seen | {wh.wormhole_id}
        has_stale_or_cand = wh.epistemic_status != "validated"
        comp_digests = (wh.structure_mapping or {}).get("component_digests") or {}
        for cid in wh.composed_from_ids:
            comp = self.wormholes.get(cid)
            if comp is None:
                return "revoked"
            c_status = self._effective_wormhole_status(comp, next_seen)
            if c_status == "revoked":
                return "revoked"
            if c_status != "validated":
                has_stale_or_cand = True
            elif cid in comp_digests and comp.semantic_digest() != comp_digests[cid]:
                has_stale_or_cand = True
        if has_stale_or_cand and wh.epistemic_status == "validated":
            return "stale_requires_reverify"
        return wh.epistemic_status

    def _cascade_wormhole_dependencies(self) -> None:
        """Propagate component updates/revocations transitively to composed wormholes (`G2`)."""
        changed = True
        while changed:
            changed = False
            for wid, wh in list(self.wormholes.items()):
                if not wh.composed_from_ids or wh.epistemic_status == "revoked":
                    continue
                eff = self._effective_wormhole_status(wh)
                if eff != wh.epistemic_status:
                    self.wormholes[wid] = replace(wh, epistemic_status=eff, version=wh.version + 1)
                    changed = True

    def revoke_wormhole(self, wormhole_id: str) -> GeneralizedWormhole:
        """Explicitly revoke `wormhole_id` and cascade revocation to any composed chains (`G2`)."""
        if wormhole_id not in self.wormholes:
            raise KeyError(f"Unknown wormhole_id {wormhole_id!r}")
        wh = self.wormholes[wormhole_id]
        if wh.epistemic_status != "revoked":
            wh = replace(wh, epistemic_status="revoked", version=wh.version + 1)
            self.wormholes[wormhole_id] = wh
        self._cascade_wormhole_dependencies()
        return wh

    # ------------------------------------------------------------------
    # Derived Views (`WormholeView` & `ConceptView`) and Concept Lifecycle (`U2.0`)
    # ------------------------------------------------------------------

    def wormhole_view(self) -> dict[str, GeneralizedWormhole]:
        """Derived read-only view `W_t = WormholeView(H_t)` of non-revoked wormholes in `self.wormholes`."""
        return {
            wid: self.wormholes[wid]
            for wid in sorted(self.wormholes.keys())
            if self._effective_wormhole_status(self.wormholes[wid]) != "revoked"
        }

    def concept_node_id_map(self) -> dict[str, str]:
        """Map `concept_id -> node_id` across all `TheoryNode(layer_role='concept')` entries."""
        out: dict[str, str] = {}
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.layer_role != "concept":
                continue
            raw_c = nd.metadata.get("concept_contract")
            if isinstance(raw_c, dict) and raw_c.get("concept_id"):
                cid = str(raw_c["concept_id"])
                if cid not in out or nd.epistemic_status == "active":
                    out[cid] = nid
        return out

    def all_concept_contracts(self) -> dict[str, ConceptContract]:
        """Return `{concept_id: ConceptContract}` across all `layer_role == 'concept'` nodes (including refuted/deprecated)."""
        out: dict[str, ConceptContract] = {}
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.layer_role != "concept":
                continue
            raw_c = nd.metadata.get("concept_contract")
            if isinstance(raw_c, dict):
                c_obj = ConceptContract.from_dict(raw_c)
                if c_obj.concept_id not in out or nd.epistemic_status == "active":
                    out[c_obj.concept_id] = c_obj
        return out

    def active_concept_index(self) -> dict[str, ConceptContract]:
        """Derived read-only index `L_t = ConceptView(H_t)` of active executable `ConceptContract`s."""
        out: dict[str, ConceptContract] = {}
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.layer_role != "concept" or nd.epistemic_status != "active":
                continue
            raw_c = nd.metadata.get("concept_contract")
            if isinstance(raw_c, dict):
                c_obj = ConceptContract.from_dict(raw_c)
                if c_obj.is_executable:
                    out[c_obj.concept_id] = c_obj
        return out

    def concept_view(self) -> dict[str, ConceptContract]:
        """Alias for `active_concept_index()` (`ConceptView(H_t)`)."""
        return self.active_concept_index()

    def _infer_node_epistemic_tier(self, node: TheoryNode) -> str:
        raw_tier = node.metadata.get("epistemic_tier")
        if isinstance(raw_tier, str) and raw_tier in U4_EPISTEMIC_TIERS:
            return raw_tier
        if node.layer_role == "concept":
            raw_c = node.metadata.get("concept_contract")
            if isinstance(raw_c, dict):
                sc_tier = str(raw_c.get("scope_tier", "domain"))
                ep_st = str(raw_c.get("epistemic_status", "candidate"))
                if sc_tier == "global" or ep_st == "active":
                    return "active_shared"
                if ep_st == "transfer_validated":
                    return "transfer_supported"
            return "local_verified"
        if node.domain in {"*", "global", "abstract"}:
            return "active_shared"
        b_wid = node.metadata.get("bound_wormhole_id")
        if b_wid is not None and str(b_wid) in self.wormholes:
            wh = self.wormholes[str(b_wid)]
            if self._effective_wormhole_status(wh) == "validated":
                return "transfer_supported"
        for wh in self.wormholes.values():
            if wh.source_node_id == node.node_id and self._effective_wormhole_status(wh) == "validated":
                return "transfer_supported"
        return "local_verified"

    def _node_hypothesis_descriptor(
        self,
        node: TheoryNode,
        obs: WorldObservation,
        *,
        priority_tier: int,
        source_kind: str,
        wormhole_override: GeneralizedWormhole | None = None,
    ) -> dict[str, Any] | None:
        if node.metadata.get("is_router_only", False) or "invalid_structural_equations" in node.metadata:
            return None

        wh = wormhole_override
        if wh is None:
            b_wid = node.metadata.get("bound_wormhole_id")
            if b_wid is not None and str(b_wid) in self.wormholes:
                cand_wh = self.wormholes[str(b_wid)]
                if self._effective_wormhole_status(cand_wh) != "revoked":
                    wh = cand_wh

        mech_node = node
        if (
            wh is not None
            and (wormhole_override is not None or node.metadata.get("wormhole_sync_donor"))
            and wh.source_node_id in self.nodes
        ):
            mech_node = self.nodes[wh.source_node_id]

        law = None
        if mech_node.layer_role == "concept":
            raw_cc = mech_node.metadata.get("concept_contract")
            if not isinstance(raw_cc, dict):
                return None
            c_obj = ConceptContract.from_dict(raw_cc)
            if c_obj.epistemic_status == "refuted":
                return None
            s_roles = list(c_obj.input_roles)
            expr: str | None = c_obj.body_ir
            b_terms: list[str] = []
            w_vals: list[float] = []
            p_names = list(c_obj.parameter_names)
            p_vals = dict(c_obj.parameter_values)
            p_cons = {k: [v[0], v[1]] for k, v in c_obj.parameter_constraints.items()}
            cid_out: str | None = c_obj.concept_id
            try:
                parsed_ir = _parse_basis_term(c_obj.body_ir)
                role_norm = {r: f"__r{idx}" for idx, r in enumerate(s_roles)}
                param_norm = {p: f"__p{idx}" for idx, p in enumerate(p_names)}
                normalized = _rewrite_ast_names(parsed_ir, {**role_norm, **param_norm}).body
                skel_tok = _ast_structure_token(normalized)
                law = ast.unparse(normalized) if priority_tier >= 4 else None
            except (SyntaxError, ValueError):
                skel_tok = f"raw:{c_obj.body_ir}"
        else:
            sym_raw = mech_node.metadata.get("symbolic_mechanism")
            scm_raw = mech_node.metadata.get("structural_equations")
            if sym_raw is not None:
                try:
                    mech = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
                except (TypeError, ValueError):
                    return None
                expr = mech.expression
                b_terms = list(mech_node.basis_terms)
                w_vals = list(mech_node.weights)
                p_names = [*mech.linear_parameters, *mech.nonlinear_parameters]
                p_vals = dict(mech.parameter_values)
                p_cons = {k: [v[0], v[1]] for k, v in mech.parameter_constraints.items()}
                s_vars, _ = canonical_node_source_roles(mech_node)
                s_roles = list(s_vars)
                called_c = extract_called_concepts([mech.expression])
                cid_out = called_c[0] if len(called_c) == 1 else None
                try:
                    parsed_sym = _parse_basis_term(mech.expression)
                    role_norm = {r: f"__r{idx}" for idx, r in enumerate(s_roles)}
                    param_norm = {p: f"__p{idx}" for idx, p in enumerate(p_names)}
                    normalized = _rewrite_ast_names(parsed_sym, {**role_norm, **param_norm}).body
                    skel_tok = _ast_structure_token(normalized)
                    law = ast.unparse(normalized) if priority_tier >= 4 else None
                except (SyntaxError, ValueError):
                    skel_tok = f"sym:{mech.expression}"
            elif mech_node.basis_terms:
                expr = None
                b_terms = list(mech_node.basis_terms)
                w_vals = [float(w) for w in mech_node.weights]
                p_names = []
                p_vals = {}
                p_cons = {}
                try:
                    s_vars_l, law, skel_dig = canonicalize_basis_skeleton(mech_node.basis_terms)
                except (SyntaxError, ValueError):
                    return None
                s_roles = list(s_vars_l)
                called_c = extract_called_concepts(mech_node.basis_terms)
                cid_out = called_c[0] if len(called_c) == 1 else None
                skel_tok = f"basis:{skel_dig}"
            elif isinstance(scm_raw, dict) and scm_raw:
                expr = None
                b_terms = []
                w_vals = []
                p_names = []
                p_vals = {}
                p_cons = {}
                s_roles = list(mech_node.causal_parents)
                cid_out = None
                skel_tok = f"scm:{canonical_json_hash(scm_raw)}"
            else:
                return None

        n_obs_feats = len(obs.feature_names)
        arity_ok = len(s_roles) <= n_obs_feats if n_obs_feats > 0 else (len(s_roles) == 0)

        if priority_tier == 1:
            struct_key = canonical_json_hash(
                {
                    "scope": "local_domain",
                    "domain": node.domain,
                    "skel": skel_tok,
                    "params": {k: round(float(v), 8) for k, v in sorted(p_vals.items())},
                    "weights": [round(float(w), 8) for w in w_vals],
                    "guard": node.scope_guard,
                },
                length=32,
            )
        elif priority_tier == 2 and wh is not None:
            struct_key = canonical_json_hash(
                {
                    "scope": "wormhole",
                    "skel": skel_tok,
                    "params": p_vals,
                    "weights": w_vals,
                    "guard": node.scope_guard,
                    "target_domain": self.nodes[wh.target_node_id].domain if wh.target_node_id in self.nodes else "",
                    "morphism_kind": wh.morphism_kind,
                    "input_mapping": wh.input_mapping if wh.target_node_id in self.nodes and self.nodes[wh.target_node_id].domain == obs.domain else {},
                },
                length=32,
            )
        elif priority_tier == 3:
            struct_key = canonical_json_hash(
                {"scope": "concept", "concept_id": cid_out, "skel": skel_tok},
                length=32,
            )
        elif priority_tier == 4:
            struct_key = canonical_json_hash(
                {
                    "scope": "cross_template",
                    "skel": skel_tok,
                    "layer_role": node.layer_role,
                    "law": law,
                    "params": [p_vals.get(name) for name in p_names],
                    "weights": w_vals,
                    "guard": node.scope_guard,
                },
                length=32,
            )
        else:
            struct_key = canonical_json_hash(
                {
                    "scope": "archived",
                    "domain": node.domain if node.domain == obs.domain else "*",
                    "skel": skel_tok,
                    "law": law,
                    "params": [p_vals.get(name) for name in p_names],
                    "weights": w_vals,
                    "guard": node.scope_guard,
                },
                length=32,
            )

        ep_tier = (
            "transfer_supported"
            if (priority_tier == 2 and wh is not None and self._effective_wormhole_status(wh) == "validated")
            else self._infer_node_epistemic_tier(node)
        )
        return {
            "priority_tier": int(priority_tier),
            "structural_key": struct_key,
            "node_id": node.node_id,
            "source_kind": source_kind,
            "epistemic_tier": ep_tier,
            "epistemic_status": node.epistemic_status,
            "layer_role": node.layer_role,
            "domain": node.domain,
            "version": int(node.version),
            "concept_id": cid_out,
            "wormhole_id": wh.wormhole_id if wh is not None else None,
            "expression": expr,
            "basis_terms": b_terms,
            "weights": w_vals,
            "parameter_names": p_names,
            "parameter_values": p_vals,
            "parameter_constraints": p_cons,
            "scope_guard": _fast_copy_plain(node.scope_guard),
            "source_roles": s_roles,
            "arity_compatible": bool(arity_ok),
        }

    def retrieve_executable_hypotheses(
        self,
        obs: WorldObservation,
        *,
        allowed_scope: Sequence[str] | None = None,
        include_archived: bool = True,
        max_candidates: int = 64,
        include_node_ids: Sequence[str] | frozenset[str] = (),
    ) -> list[dict[str, Any]]:
        """Derived full-tree retrieval view over `H_t` across 5 priority tiers (`U4-B` — zero duplicate store!).

        Eligible requested nodes survive deduplication and may exceed the cap.

        Priority tiers:
          1. Current-domain active / `local_verified` laws;
          2. Validated wormholes & existing bindings;
          3. Active shared concepts & higher-order concepts (`ConceptView(H_t)`);
          4. Other domains' single-domain valid laws (`mid_mechanism`, `scoped_branch`, `abstract_principle`
             with `symbolic_mechanism` or `basis_terms` — NEVER dropping valid single-domain symbolic mechanisms!);
          5. Historical archived / `limiting_case` / previously superseded laws (when `include_archived=True`).
        """
        requested = frozenset(include_node_ids)
        cap = max(0, int(max_candidates))
        if cap == 0 and not requested:
            return []

        known_kind_tags = {
            "current_domain",
            "current_domain_law",
            "local_verified",
            "wormhole",
            "validated_wormhole",
            "transfer_supported",
            "concept",
            "shared_concept",
            "active_shared",
            "cross_domain",
            "cross_domain_single_law",
            "archived",
            "archived_or_limiting_law",
            "limiting_case",
        }
        kind_filter: set[str] | None = None
        domain_filter: set[str] | None = None
        if allowed_scope is not None:
            scope_items = {str(s).strip() for s in allowed_scope if str(s).strip()}
            if not scope_items:
                return []
            matched_kinds = scope_items & known_kind_tags
            matched_domains = scope_items - known_kind_tags
            if matched_kinds:
                kind_filter = matched_kinds
            if matched_domains:
                domain_filter = matched_domains | {"*", "global", "abstract", "concept"}

        def in_domain(node: TheoryNode) -> bool:
            return domain_filter is None or node.domain in domain_filter

        def ranked_nodes():
            # Tier 1: Current-domain active / `local_verified` laws
            local_cands = sorted(self._predictive_routing_candidates(obs.domain), key=self._node_routing_key, reverse=True)
            for nd in local_cands:
                yield nd, 1, "current_domain_law", None

            # Tier 2: Validated wormholes & existing bindings (`WormholeView(H_t)`)
            wh_view = self.wormhole_view()
            sorted_wids = sorted(
                wh_view.keys(),
                key=lambda wid: (
                    0 if (wh_view[wid].target_node_id in self.nodes and self.nodes[wh_view[wid].target_node_id].domain == obs.domain) else 1,
                    0 if self._effective_wormhole_status(wh_view[wid]) == "validated" else 1,
                    wid,
                ),
            )
            for wid in sorted_wids:
                wh = wh_view[wid]
                if self._effective_wormhole_status(wh) != "validated":
                    continue
                tgt_nd = self.nodes.get(wh.target_node_id)
                src_nd = self.nodes.get(wh.source_node_id)
                ref_nd = tgt_nd if (tgt_nd is not None and tgt_nd.domain == obs.domain and tgt_nd.epistemic_status == "active") else src_nd
                if ref_nd is None or ref_nd.epistemic_status != "active":
                    continue
                yield ref_nd, 2, "validated_wormhole", wh

            # Tier 3: Active shared concepts & higher-order concepts (`ConceptView(H_t)`)
            c_nid_map = self.concept_node_id_map()
            active_concepts = self.active_concept_index()
            sorted_cids = sorted(
                active_concepts.keys(),
                key=lambda cid: (
                    0 if len(active_concepts[cid].input_roles) <= max(1, len(obs.feature_names)) else 1,
                    -len(active_concepts[cid].dependency_concept_versions),
                    -len(active_concepts[cid].source_evidence_ids),
                    cid,
                ),
            )
            for cid in sorted_cids:
                c_nid = c_nid_map.get(cid)
                if c_nid is None or c_nid not in self.nodes:
                    continue
                yield self.nodes[c_nid], 3, "shared_concept", None

            # Tier 4: Other domains' single-domain valid laws (`mid_mechanism`, `scoped_branch`, `abstract_principle`, `executable_program`)
            local_cand_ids = {nd.node_id for nd in local_cands}
            other_active = [
                (-self._LAYER_PRIORITY.get(nd.layer_role, 1), len(nd.scope_guard), nd.domain, nd.node_id)
                for nd in self.nodes.values()
                if nd.epistemic_status == "active" and nd.layer_role != "concept"
                and nd.node_id not in local_cand_ids and nd.domain != obs.domain and in_domain(nd)
            ]
            heapq.heapify(other_active)
            while other_active:
                nid = heapq.heappop(other_active)[-1]
                yield self.nodes[nid], 4, "cross_domain_single_law", None

            # Tier 5: Historical archived nodes and concept snapshots
            if include_archived:
                inactive_nodes = [
                    (nd.domain != obs.domain, nd.epistemic_status != "limiting_case", -nd.version, nd.node_id)
                    for nd in self.nodes.values() if nd.epistemic_status in _INACTIVE_NODE_STATUSES and in_domain(nd)
                ]
                heapq.heapify(inactive_nodes)
                while inactive_nodes:
                    nid = heapq.heappop(inactive_nodes)[-1]
                    yield self.nodes[nid], 5, "archived_or_limiting_law", None

                live_cids = set(active_concepts.keys())
                for snap_key in sorted(self.archived_concept_snapshots.keys()):
                    raw_snap = self.archived_concept_snapshots[snap_key]
                    if not isinstance(raw_snap, dict):
                        continue
                    try:
                        c_arch = ConceptContract.from_dict(raw_snap)
                    except (KeyError, TypeError, ValueError):
                        continue
                    if c_arch.epistemic_status == "refuted" or (
                        c_arch.concept_id in live_cids and active_concepts[c_arch.concept_id].version == c_arch.version
                    ):
                        continue
                    synth_nid = c_nid_map.get(c_arch.concept_id, f"archived_concept:{snap_key}")
                    synth_node = TheoryNode(
                        node_id=synth_nid,
                        domain="concept",
                        layer_role="concept",
                        claim=f"archived concept {c_arch.concept_id}@v{c_arch.version}",
                        scope_guard=list(c_arch.applicability_guard),
                        version=c_arch.version,
                        epistemic_status="deprecated",
                        metadata={"concept_contract": c_arch.to_dict(), "epistemic_tier": "local_verified"},
                    )
                    yield synth_node, 5, "archived_or_limiting_law", None

        # Tiers arrive in priority order. Within a tier compatible arity wins ties.
        ordinary: dict[str, dict[str, Any]] = {}
        pinned: dict[str, dict[str, Any]] = {}
        seen_keys: set[str] = set()
        tier_tags = ("", "current_domain", "wormhole", "concept", "cross_domain", "archived")
        current_tier = 0
        guaranteed = 0
        for node, tier, kind, wh in ranked_nodes():
            if tier != current_tier:
                current_tier = tier
                guaranteed = len(ordinary) + len(pinned)
            if guaranteed >= cap and node.node_id not in requested:
                if requested.issubset(pinned):
                    break
                continue
            if not in_domain(node):
                continue
            if kind_filter and not kind_filter.intersection((kind, tier_tags[tier], node.epistemic_status)):
                ep_tier = "transfer_supported" if tier == 2 else self._infer_node_epistemic_tier(node)
                if ep_tier not in kind_filter:
                    continue
            item = self._node_hypothesis_descriptor(
                node, obs, priority_tier=tier, source_kind=kind, wormhole_override=wh
            )
            if item is None:
                continue
            if node.node_id in requested:
                if node.node_id in pinned:
                    continue
                previous = ordinary.pop(item["structural_key"], None)
                if previous is not None:
                    guaranteed -= int(previous["priority_tier"] < tier or previous["arity_compatible"])
                pinned[node.node_id] = item
            elif item["structural_key"] not in seen_keys:
                ordinary[item["structural_key"]] = item
            else:
                continue
            seen_keys.add(item["structural_key"])
            guaranteed += int(item["arity_compatible"])
            if guaranteed >= cap and requested.issubset(pinned):
                break

        def priority(item: dict[str, Any]) -> tuple[int, bool]:
            return item["priority_tier"], not item["arity_compatible"]

        regular = sorted(ordinary.values(), key=priority)
        return sorted([*pinned.values(), *regular[:max(0, cap - len(pinned))]], key=priority)

    def active_concept_index_digest(self) -> str:
        """Canonical digest of all concept contracts in `H_t` (`''` when no concept nodes exist -> `0` legacy drift)."""
        contracts = self.all_concept_contracts()
        if not contracts:
            return ""
        return canonical_json_hash(
            [[cid, contracts[cid].semantic_digest()] for cid in sorted(contracts.keys())],
            length=64,
        )

    def _transitive_called_concepts(self, start_cids: tuple[str, ...] | list[str]) -> tuple[str, ...]:
        contracts = self.all_concept_contracts()
        ordered: list[str] = []
        seen: set[str] = set()
        queue = [str(c) for c in start_cids]
        while queue:
            cid = queue.pop(0)
            if cid in seen:
                continue
            seen.add(cid)
            ordered.append(cid)
            c_obj = contracts.get(cid)
            if c_obj is not None:
                for sub_cid in (*c_obj.dependency_concept_versions.keys(), *extract_called_concepts([c_obj.body_ir])):
                    if sub_cid not in seen:
                        queue.append(str(sub_cid))
        return tuple(ordered)

    def register_concept_node(
        self,
        contract: ConceptContract,
        *,
        node_id: str | None = None,
        parent_node_ids: list[str] | None = None,
        metadata_extra: dict[str, Any] | None = None,
        sync_forest: bool = True,
    ) -> TheoryNode:
        """Register or update an explicit falsifiable `ConceptContract` inside `self.nodes` (`layer_role='concept'`)."""
        c_valid = ConceptContract.from_dict(contract.to_dict())
        self._concept_version_history[f"{c_valid.concept_id}@v{c_valid.version}"] = c_valid.to_dict()
        nid_map = self.concept_node_id_map()
        target_nid = node_id or nid_map.get(c_valid.concept_id, f"concept:{c_valid.concept_id}")
        existing = self.nodes.get(target_nid)
        if existing is not None:
            raw_prev = existing.metadata.get("concept_contract")
            if isinstance(raw_prev, dict) and raw_prev.get("concept_id"):
                prev_c = ConceptContract.from_dict(raw_prev)
                self._concept_version_history[f"{prev_c.concept_id}@v{prev_c.version}"] = prev_c.to_dict()
        node_status = (
            "deprecated"
            if (
                c_valid.epistemic_status in {"deprecated", "refuted", "archived"}
                or c_valid.lifecycle_state in {"deprecated", "archived"}
            )
            else "active"
        )
        merged_meta: dict[str, Any] = deepcopy(existing.metadata) if existing is not None else {}
        if metadata_extra:
            merged_meta.update(deepcopy(metadata_extra))
        merged_meta["concept_contract"] = c_valid.to_dict()
        c_node = TheoryNode(
            node_id=target_nid,
            domain="concept",
            layer_role="concept",
            claim=f"concept {c_valid.concept_id}({', '.join(c_valid.input_roles)}) -> {c_valid.output_role} := {c_valid.body_ir}",
            scope_guard=list(c_valid.applicability_guard),
            basis_terms=[],
            weights=[],
            parent_node_ids=list(parent_node_ids) if parent_node_ids is not None else (list(existing.parent_node_ids) if existing else []),
            child_node_ids=list(existing.child_node_ids) if existing is not None else [],
            wormhole_peer_ids=list(existing.wormhole_peer_ids) if existing is not None else [],
            version=c_valid.version,
            epistemic_status=node_status,
            metadata=merged_meta,
        )
        stored = self.upsert_node(c_node, sync_forest=sync_forest)
        if c_valid.epistemic_status in {"refuted", "archived"} or c_valid.lifecycle_state == "archived":
            for wid, wh in list(self.wormholes.items()):
                if wh.source_node_id == stored.node_id and wh.epistemic_status != "revoked":
                    self.revoke_wormhole(wid)
        return stored

    def resolve_concept_snapshot(
        self,
        concept_id: str,
        version: int | None = None,
        *,
        allow_archived: bool = True,
    ) -> ConceptContract | None:
        """Resolve a live or immutable archived `ConceptContract` snapshot by `(concept_id, version)` (`G1`/`G4`)."""
        cid = str(concept_id).strip()
        if not cid:
            return None
        live_all = self.all_concept_contracts()
        if cid in live_all:
            live_c = live_all[cid]
            if version is None or int(live_c.version) == int(version):
                if allow_archived or live_c.lifecycle_state == "active":
                    return live_c
        if not allow_archived:
            return None
        if version is not None:
            v_key = f"{cid}@v{int(version)}"
            for store in (self.archived_concept_snapshots, self._concept_version_history):
                raw_snap = store.get(v_key)
                if isinstance(raw_snap, dict):
                    return ConceptContract.from_dict(raw_snap)
            return None
        best_ver = -1
        best_raw: dict[str, Any] | None = None
        prefix = f"{cid}@v"
        for store in (self.archived_concept_snapshots, self._concept_version_history):
            for k_snap, raw_snap in store.items():
                if str(k_snap).startswith(prefix) and isinstance(raw_snap, dict):
                    v_num = int(raw_snap.get("version", 0))
                    if v_num > best_ver:
                        best_ver = v_num
                        best_raw = raw_snap
        return ConceptContract.from_dict(best_raw) if best_raw is not None else None

    def _resolve_parameter_bindings(
        self,
        domain: str | None = None,
        node_id: str | None = None,
        *,
        pinned_concept_versions: dict[str, int] | None = None,
    ) -> tuple[
        dict[str, ConceptContract],
        dict[str, dict[str, float]],
        dict[str, dict[str, float]],
        dict[str, dict[str, float]],
    ]:
        """Resolve and validate candidate bindings without hashing the theory."""
        reg: dict[str, ConceptContract] = dict(self.active_concept_index())
        if pinned_concept_versions:
            pending_pins: list[tuple[str, int]] = [(str(k), int(v)) for k, v in pinned_concept_versions.items()]
            seen_pins: set[tuple[str, int]] = set()
            while pending_pins:
                p_cid, p_ver = pending_pins.pop(0)
                if (p_cid, p_ver) in seen_pins:
                    continue
                seen_pins.add((p_cid, p_ver))
                snap = self.resolve_concept_snapshot(p_cid, p_ver, allow_archived=True)
                if snap is None:
                    raise KeyError(f"Missing pinned concept snapshot {p_cid!r}@v{p_ver}")
                if snap.epistemic_status == "refuted":
                    raise ValueError(f"Cannot execute refuted concept snapshot {p_cid!r}@v{p_ver}")
                exec_snap = replace(
                    snap,
                    lifecycle_state="active",
                    epistemic_status=(
                        "active"
                        if snap.epistemic_status in {"deprecated", "archived", "candidate"}
                        else snap.epistemic_status
                    ),
                )
                reg[p_cid] = exec_snap
                for dep_cid, dep_ver in snap.dependency_concept_versions.items():
                    if (dep_cid, int(dep_ver)) not in seen_pins:
                        pending_pins.append((str(dep_cid), int(dep_ver)))

        param_bindings: dict[str, dict[str, float]] = {}
        domain_bindings: dict[str, dict[str, float]] = {}
        instance_bindings: dict[str, dict[str, float]] = {}

        nd_target: TheoryNode | None = None
        if node_id is not None and node_id in self.nodes:
            nd_target = self.nodes[node_id]
            if (
                domain is not None
                and nd_target.domain not in {"*", "global", "abstract", "concept", domain}
            ):
                raise ValueError(
                    f"Cross-domain execution_context mismatch: node {node_id!r} belongs to domain "
                    f"{nd_target.domain!r}, cannot resolve in domain {domain!r}"
                )

        eff_domain: str | None = domain
        if eff_domain is None and nd_target is not None and nd_target.domain not in {"*", "global", "abstract", "concept"}:
            eff_domain = nd_target.domain

        # Global shared-scope integrity check (`P1-02`): a parameter declared `scope == "shared"` on `ConceptContract`
        # is owned exclusively by `ConceptContract.parameter_values` and must NEVER be overridden in `domain_param_bindings`,
        # `instance_param_bindings`, or with divergent per-node/per-branch `concept_param_bindings`.
        seen_shared_vals: dict[tuple[str, str], tuple[float, str]] = {}
        nodes_to_check: list[TheoryNode] = [
            self.nodes[nid_k]
            for nid_k in sorted(self.nodes.keys())
            if self.nodes[nid_k].epistemic_status == "active" and self.nodes[nid_k].layer_role != "concept"
        ]
        if nd_target is not None and nd_target.layer_role != "concept" and all(n.node_id != nd_target.node_id for n in nodes_to_check):
            nodes_to_check.append(nd_target)

        for nd_chk in nodes_to_check:
            for meta_key in ("domain_param_bindings", "instance_param_bindings", "concept_param_bindings"):
                raw_m = nd_chk.metadata.get(meta_key)
                if not isinstance(raw_m, dict):
                    continue
                for b_cid, b_map in raw_m.items():
                    if not isinstance(b_map, dict):
                        continue
                    c_ref = reg.get(str(b_cid))
                    if c_ref is None:
                        continue
                    for p_k, p_v in b_map.items():
                        p_scope = c_ref.parameter_scopes.get(str(p_k), "shared")
                        f_val = float(p_v)
                        if p_scope == "shared":
                            if meta_key in {"domain_param_bindings", "instance_param_bindings"}:
                                raise ValueError(
                                    f"Shared parameter {b_cid}.{p_k} cannot be bound in {meta_key} on {nd_chk.node_id!r}"
                                )
                            auth_val = c_ref.parameter_values.get(str(p_k))
                            if auth_val is not None and abs(f_val - float(auth_val)) > 1e-12:
                                raise ValueError(
                                    f"Shared parameter {b_cid}.{p_k} cannot be overridden per-node on {nd_chk.node_id!r} "
                                    f"({f_val} != shared {float(auth_val)})"
                                )
                            s_key = (str(b_cid), str(p_k))
                            if s_key in seen_shared_vals:
                                prev_s_val, prev_s_nid = seen_shared_vals[s_key]
                                if abs(f_val - prev_s_val) > 1e-12:
                                    raise ValueError(
                                        f"Conflicting shared parameter binding for {b_cid}.{p_k}: "
                                        f"{prev_s_nid}={prev_s_val} vs {nd_chk.node_id}={f_val}"
                                    )
                            else:
                                seen_shared_vals[s_key] = (f_val, nd_chk.node_id)
                        elif p_scope == "domain" and meta_key == "instance_param_bindings":
                            raise ValueError(
                                f"Domain-scoped parameter {b_cid}.{p_k} cannot be overridden in instance_param_bindings on {nd_chk.node_id!r}"
                            )
                        elif p_scope == "instance" and meta_key == "domain_param_bindings":
                            raise ValueError(
                                f"Instance-scoped parameter {b_cid}.{p_k} cannot be bound in domain_param_bindings on {nd_chk.node_id!r}"
                            )

        if eff_domain is not None:
            seen_dom_vals: dict[tuple[str, str], tuple[float, str]] = {}
            for nid_cand in sorted(self.nodes.keys()):
                nd_cand = self.nodes[nid_cand]
                if nd_cand.domain != eff_domain or nd_cand.epistemic_status != "active" or nd_cand.layer_role == "concept":
                    continue
                cand_dom_maps: list[dict[str, Any]] = []
                raw_dom_b = nd_cand.metadata.get("domain_param_bindings")
                if isinstance(raw_dom_b, dict):
                    cand_dom_maps.append(raw_dom_b)
                raw_legacy_b = nd_cand.metadata.get("concept_param_bindings")
                if isinstance(raw_legacy_b, dict):
                    cand_dom_maps.append(raw_legacy_b)
                for src_idx, m_dict in enumerate(cand_dom_maps):
                    is_explicit_dom = src_idx == 0 and isinstance(raw_dom_b, dict)
                    for b_cid, b_map in m_dict.items():
                        if not isinstance(b_map, dict):
                            continue
                        c_ref = reg.get(str(b_cid))
                        for p_k, p_v in b_map.items():
                            p_scope = c_ref.parameter_scopes.get(str(p_k), "shared") if c_ref is not None else "domain"
                            if not is_explicit_dom and p_scope != "domain":
                                continue
                            if is_explicit_dom and c_ref is not None and p_scope != "domain":
                                raise ValueError(
                                    f"Parameter {b_cid}.{p_k} has scope {p_scope!r} and cannot be bound in domain_param_bindings"
                                )
                            f_val = float(p_v)
                            d_key = (str(b_cid), str(p_k))
                            if d_key in seen_dom_vals:
                                prev_val, prev_nid = seen_dom_vals[d_key]
                                if abs(f_val - prev_val) > 1e-12:
                                    raise ValueError(
                                        f"Conflicting domain-scoped parameter binding for {b_cid}.{p_k} in domain "
                                        f"{eff_domain!r}: {prev_nid}={prev_val} vs {nd_cand.node_id}={f_val}"
                                    )
                            else:
                                seen_dom_vals[d_key] = (f_val, nd_cand.node_id)
                            domain_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val
                            param_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val

        if nd_target is not None:
            wh, _, _ = self._resolve_node_wormhole_binding(nd_target, strict=False)
            if (
                wh is not None
                and nd_target.metadata.get("wormhole_sync_donor")
                and wh.source_node_id in self.nodes
                and wh.has_certified_cross_domain_transport
            ):
                donor_b = self.nodes[wh.source_node_id].metadata.get("concept_param_bindings")
                if isinstance(donor_b, dict):
                    for b_cid, b_map in donor_b.items():
                        if isinstance(b_map, dict):
                            c_ref = reg.get(str(b_cid))
                            for k, v in b_map.items():
                                p_scope = c_ref.parameter_scopes.get(str(k), "shared") if c_ref is not None else "shared"
                                if p_scope == "shared" and str(k) not in param_bindings.get(str(b_cid), {}):
                                    param_bindings.setdefault(str(b_cid), {})[str(k)] = float(v)
            raw_t_dom = nd_target.metadata.get("domain_param_bindings")
            if isinstance(raw_t_dom, dict):
                for b_cid, b_map in raw_t_dom.items():
                    if isinstance(b_map, dict):
                        c_ref = reg.get(str(b_cid))
                        for p_k, p_v in b_map.items():
                            if c_ref is not None and c_ref.parameter_scopes.get(str(p_k), "shared") != "domain":
                                raise ValueError(
                                    f"Parameter {b_cid}.{p_k} cannot be bound in domain_param_bindings on {nd_target.node_id!r}"
                                )
                            f_val = float(p_v)
                            if (
                                str(b_cid) in domain_bindings
                                and str(p_k) in domain_bindings[str(b_cid)]
                                and abs(domain_bindings[str(b_cid)][str(p_k)] - f_val) > 1e-12
                            ):
                                raise ValueError(
                                    f"Conflicting domain-scoped parameter binding for {b_cid}.{p_k} on {nd_target.node_id!r}"
                                )
                            domain_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val
                            param_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val
            raw_t_inst = nd_target.metadata.get("instance_param_bindings")
            if isinstance(raw_t_inst, dict):
                for b_cid, b_map in raw_t_inst.items():
                    if isinstance(b_map, dict):
                        c_ref = reg.get(str(b_cid))
                        for p_k, p_v in b_map.items():
                            if c_ref is not None and c_ref.parameter_scopes.get(str(p_k), "instance") in {"domain", "shared"}:
                                raise ValueError(
                                    f"Non-instance parameter {b_cid}.{p_k} cannot be overridden in instance_param_bindings on {nd_target.node_id!r}"
                                )
                            f_val = float(p_v)
                            instance_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val
                            param_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val
            raw_b = nd_target.metadata.get("concept_param_bindings")
            if isinstance(raw_b, dict):
                for b_cid, b_map in raw_b.items():
                    if isinstance(b_map, dict):
                        c_ref = reg.get(str(b_cid))
                        tgt_map = param_bindings.setdefault(str(b_cid), {})
                        for p_k, p_v in b_map.items():
                            f_val = float(p_v)
                            p_scope = c_ref.parameter_scopes.get(str(p_k), "shared") if c_ref is not None else "instance"
                            if p_scope == "shared" and c_ref is not None:
                                auth_val = c_ref.parameter_values.get(str(p_k))
                                if auth_val is not None and abs(f_val - float(auth_val)) > 1e-12:
                                    raise ValueError(
                                        f"Shared parameter {b_cid}.{p_k} cannot be overridden per-node on {nd_target.node_id!r}"
                                    )
                            if (
                                p_scope == "domain"
                                and str(b_cid) in domain_bindings
                                and str(p_k) in domain_bindings[str(b_cid)]
                                and abs(domain_bindings[str(b_cid)][str(p_k)] - f_val) > 1e-12
                            ):
                                raise ValueError(
                                    f"Conflicting domain-scoped parameter binding for {b_cid}.{p_k} on {nd_target.node_id!r}"
                                )
                            if p_scope == "instance":
                                if (
                                    str(b_cid) in instance_bindings
                                    and str(p_k) in instance_bindings[str(b_cid)]
                                    and abs(instance_bindings[str(b_cid)][str(p_k)] - f_val) > 1e-12
                                ):
                                    raise ValueError(
                                        f"Conflicting instance parameter binding for {b_cid}.{p_k} on {nd_target.node_id!r}"
                                    )
                                instance_bindings.setdefault(str(b_cid), {})[str(p_k)] = f_val
                            tgt_map[str(p_k)] = f_val

        return reg, param_bindings, domain_bindings, instance_bindings

    def execution_context(
        self,
        domain: str | None = None,
        node_id: str | None = None,
        *,
        pinned_concept_versions: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Authoritative candidate-bound execution context for fitting, validation, and prediction (`G1`/`G3`)."""
        reg, param_bindings, domain_bindings, instance_bindings = self._resolve_parameter_bindings(
            domain, node_id, pinned_concept_versions=pinned_concept_versions
        )
        return {
            "theory_digest": self.theory_sha256(),
            "domain": domain,
            "node_id": node_id,
            "concept_registry": reg,
            "parameter_bindings": param_bindings,
            "domain_parameter_bindings": domain_bindings,
            "instance_parameter_bindings": instance_bindings,
            "parameter_gauge_version": PARAMETER_GAUGE_VERSION,
        }

    def revise_concept_version(
        self,
        concept_id: str,
        new_contract: ConceptContract,
        *,
        auto_upgrade_dependents: bool = True,
        sync_forest: bool = True,
    ) -> TheoryNode:
        """Evolve `concept_id` (`v -> v+1`) and optionally cascade version bindings through higher-order concepts & callers."""
        if new_contract.concept_id != concept_id:
            raise ValueError(f"Concept ID mismatch: {new_contract.concept_id!r} != {concept_id!r}")
        contracts_before = self.all_concept_contracts()
        old_c = contracts_before.get(concept_id)
        min_ver = (old_c.version + 1) if old_c is not None else max(1, new_contract.version)
        c_next = replace(new_contract, version=max(min_ver, int(new_contract.version)))
        stored_root = self.register_concept_node(c_next, sync_forest=sync_forest)
        if not auto_upgrade_dependents or not c_next.is_executable:
            return stored_root

        # Compute complete affected executable concept closure and upgrade in exact topological DAG order (`U24-G7`)
        live_contracts = self.all_concept_contracts()
        nid_map = self.concept_node_id_map()
        direct_deps: dict[str, set[str]] = {}
        rev_dependents: dict[str, set[str]] = {}
        for cid, c_obj in live_contracts.items():
            if cid == concept_id or not c_obj.is_executable:
                continue
            c_nd = self.nodes.get(nid_map.get(cid, ""))
            if c_nd is None or c_nd.epistemic_status != "active":
                continue
            deps = {
                str(d_id)
                for d_id in (*c_obj.dependency_concept_versions.keys(), *extract_called_concepts([c_obj.body_ir]))
                if str(d_id) in live_contracts
            }
            direct_deps[cid] = deps
            for d_id in deps:
                rev_dependents.setdefault(d_id, set()).add(cid)

        affected_cids: set[str] = set()
        bfs_q: list[str] = sorted(rev_dependents.get(concept_id, ()))
        while bfs_q:
            cur_c = bfs_q.pop(0)
            if cur_c in affected_cids:
                continue
            affected_cids.add(cur_c)
            for nxt_c in sorted(rev_dependents.get(cur_c, ())):
                if nxt_c not in affected_cids:
                    bfs_q.append(nxt_c)

        topo = TopologicalSorter()
        for cid in sorted(affected_cids):
            topo.add(cid, *sorted(direct_deps.get(cid, set()) & affected_cids))
        try:
            topo.prepare()
        except CycleError as exc:
            raise ValueError(f"Concept dependency cycle detected during upgrade: {exc.args[1]}") from exc

        upgraded_cids: set[str] = {concept_id}
        while topo.is_active():
            ready_batch = sorted(topo.get_ready())
            for cid in ready_batch:
                cur_contracts = self.all_concept_contracts()
                c_obj = cur_contracts[cid]
                new_deps = {
                    dep_id: cur_contracts[dep_id].version
                    for dep_id in c_obj.dependency_concept_versions.keys()
                    if dep_id in cur_contracts
                }
                c_up = replace(c_obj, version=c_obj.version + 1, dependency_concept_versions=new_deps)
                self.register_concept_node(c_up, node_id=nid_map[cid], sync_forest=sync_forest)
                upgraded_cids.add(cid)
                topo.done(cid)

        live_contracts = self.all_concept_contracts()
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.layer_role == "concept" or nd.epistemic_status != "active":
                continue
            called = extract_node_called_concepts(nd)
            trans_called = self._transitive_called_concepts(called)
            bcv = nd.metadata.get("bound_concept_versions") or {}
            if (set(trans_called) | set(bcv.keys())) & upgraded_cids:
                new_bcv = {
                    cid: live_contracts[cid].version
                    for cid in trans_called
                    if cid in live_contracts
                }
                new_meta = deepcopy(nd.metadata)
                new_meta["bound_concept_versions"] = new_bcv
                self.upsert_node(replace(nd, version=nd.version + 1, metadata=new_meta), sync_forest=sync_forest)
        return self.nodes[stored_root.node_id]

    def refresh_reverified_wormholes(
        self,
        *,
        verified: bool = False,
        verified_wormhole_ids: set[str] | None = None,
    ) -> None:
        """Rebind stale wormholes (`U24-G7` `Rebind != Revalidate`): unverified rebinds stay `candidate` without stale guarantees."""
        ordered_wids = sorted(
            self.wormholes.keys(),
            key=lambda wid: (1 if self.wormholes[wid].composed_from_ids else 0, wid),
        )
        for wid in ordered_wids:
            wh = self.wormholes[wid]
            if wh.epistemic_status not in {"stale_requires_reverify", "candidate"}:
                continue
            src = self.nodes.get(wh.source_node_id)
            tgt = self.nodes.get(wh.target_node_id)
            if src is None or tgt is None or src.epistemic_status != "active" or tgt.epistemic_status != "active":
                continue
            if src.layer_role == "concept":
                raw_c = src.metadata.get("concept_contract")
                if not isinstance(raw_c, dict) or not ConceptContract.from_dict(raw_c).is_executable:
                    continue
            is_ver = bool(verified) or (verified_wormhole_ids is not None and wid in verified_wormhole_ids)
            comps_validated = all(
                self._effective_wormhole_status(self.wormholes[cid]) == "validated"
                for cid in wh.composed_from_ids
                if cid in self.wormholes
            )
            unresolved_guard = bool((wh.structure_mapping or {}).get("unresolved_upstream_guard", False))
            role_compatible = True
            s_vars_chk, canon_roles_chk = self._infer_wormhole_source_roles(src, wh.input_mapping)
            if s_vars_chk:
                try:
                    resolve_canonical_wormhole_bindings(
                        s_vars_chk,
                        canon_roles_chk,
                        wh.input_mapping,
                        source_feature_map=src.feature_role_map,
                        node_id=tgt.node_id,
                    )
                except (KeyError, ValueError, TypeError):
                    role_compatible = False
            needs_receipt = bool(wh.preservation_contract.get("requires_verification_receipt", False))

            if is_ver and comps_validated and not unresolved_guard and role_compatible:
                rec_ids = list(wh.verification_receipt_ids)
                if not rec_ids:
                    rec_id = self.verification_receipts.record(
                        "wormhole_rebind_verified",
                        wormhole_id=wid,
                        source_node_id=src.node_id,
                        source_node_version=src.version,
                        target_node_id=tgt.node_id,
                        target_node_version=tgt.version,
                    )
                    rec_ids = [str(rec_id)]
                clean_smap = {
                    k: v
                    for k, v in deepcopy(wh.structure_mapping or {}).items()
                    if k not in {"stale_rebound_unverified", "role_binding_incompatible"}
                }
                clean_pres = {
                    **deepcopy(wh.preservation_contract),
                    "guarantees_valid": True,
                    "requires_verification_receipt": True,
                }
                self.wormholes[wid] = replace(
                    wh,
                    source_node_version=src.version,
                    target_node_version=tgt.version,
                    structure_mapping=clean_smap,
                    preservation_contract=clean_pres,
                    verification_receipt_ids=rec_ids,
                    epistemic_status="validated",
                )
            elif (
                wh.epistemic_status == "stale_requires_reverify"
                or wh.source_node_version != src.version
                or wh.target_node_version != tgt.version
                or not role_compatible
            ):
                rebound_smap = {
                    **deepcopy(wh.structure_mapping or {}),
                    "stale_rebound_unverified": True,
                    **({"role_binding_incompatible": True} if not role_compatible else {}),
                }
                rebound_pres = {
                    **deepcopy(wh.preservation_contract),
                    "guarantees_valid": False,
                    "requires_verification_receipt": True,
                    "hop_error_budget": max(float(wh.preservation_contract.get("hop_error_budget", 0.05)), 1.0),
                    "commutativity_error_bound": max(float(wh.preservation_contract.get("commutativity_error_bound", 0.05)), 1.0),
                }
                self.wormholes[wid] = replace(
                    wh,
                    source_node_version=src.version,
                    target_node_version=tgt.version,
                    structure_mapping=rebound_smap,
                    preservation_contract=rebound_pres,
                    permission_tier="bounded_trial",
                    epistemic_status="candidate",
                    verification_receipt_ids=[],
                )
        self._cascade_wormhole_dependencies()

    # ------------------------------------------------------------------
    # Node & Forest Registry Management
    # ------------------------------------------------------------------

    @staticmethod
    def _forest_layer_role(m11_layer_role: str) -> str:
        if m11_layer_role in {"abstract_principle", "concept"}:
            return "root"
        if m11_layer_role == "mid_mechanism":
            return "mid"
        return "leaf"

    def upsert_node(self, node: TheoryNode, *, sync_forest: bool = True) -> TheoryNode:
        """Insert or update a `TheoryNode`, propagate endpoint status to dependent `wormholes`, and sync `self.forest`."""
        stored = _decode_theory_node(node.to_dict())
        self.nodes[stored.node_id] = stored
        for wid, wh in list(self.wormholes.items()):
            if wh.epistemic_status == "revoked":
                continue
            if wh.source_node_id == stored.node_id and (
                stored.version != wh.source_node_version or stored.epistemic_status != "active"
            ):
                if wh.epistemic_status == "validated":
                    stale_pres = {
                        **deepcopy(wh.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    }
                    self.wormholes[wid] = replace(
                        wh,
                        epistemic_status="stale_requires_reverify",
                        preservation_contract=stale_pres,
                        verification_receipt_ids=[],
                        version=wh.version + 1,
                    )
            elif wh.target_node_id == stored.node_id:
                if stored.epistemic_status != "active":
                    self.wormholes[wid] = replace(wh, epistemic_status="revoked", version=wh.version + 1)
                elif stored.version != wh.target_node_version and wh.epistemic_status == "validated":
                    has_receipt_contract = bool(
                        wh.verification_receipt_ids
                        or "guarantees_valid" in wh.preservation_contract
                        or wh.preservation_contract.get("requires_verification_receipt", False)
                        or "certification_mode" in wh.preservation_contract
                        or stored.metadata.get("bound_wormhole_id") != wid
                    )
                    stale_pres = (
                        {
                            **deepcopy(wh.preservation_contract),
                            "guarantees_valid": False,
                            "requires_verification_receipt": True,
                        }
                        if has_receipt_contract
                        else deepcopy(wh.preservation_contract)
                    )
                    self.wormholes[wid] = replace(
                        wh,
                        epistemic_status="stale_requires_reverify",
                        preservation_contract=stale_pres,
                        verification_receipt_ids=[],
                        version=wh.version + 1,
                    )
        self._cascade_wormhole_dependencies()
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

    def validate_graph_integrity(self) -> None:
        """Validate references and acyclicity over the union of theory, concept, and forest DAG edges."""
        edges: dict[str, set[str]] = {node_id: set() for node_id in self.nodes.keys() | self.forest.nodes.keys()}

        def check_reference(node_id: str, registry: dict[str, Any]) -> None:
            if not isinstance(node_id, str) or node_id not in registry:
                raise ValueError(f"Graph references unknown node {node_id!r}")

        concept_nid_by_cid: dict[str, str] = {}
        concept_contracts: dict[str, ConceptContract] = {}
        for node_id, node in self.nodes.items():
            if node.layer_role == "concept":
                raw_c = node.metadata.get("concept_contract")
                if not isinstance(raw_c, dict):
                    raise ValueError(f"Concept TheoryNode {node_id!r} missing valid concept_contract metadata")
                c_obj = ConceptContract.from_dict(raw_c)
                if c_obj.version != node.version:
                    raise ValueError(
                        f"Concept TheoryNode {node_id!r} version {node.version} != contract version {c_obj.version}"
                    )
                if c_obj.concept_id in concept_nid_by_cid:
                    raise ValueError(
                        f"Duplicate ConceptContract {c_obj.concept_id!r} on {node_id!r} and {concept_nid_by_cid[c_obj.concept_id]!r}"
                    )
                if node.epistemic_status == "active" and c_obj.epistemic_status in {"deprecated", "refuted"}:
                    raise ValueError(
                        f"Active concept node {node_id!r} cannot hold {c_obj.epistemic_status!r} ConceptContract"
                    )
                concept_nid_by_cid[c_obj.concept_id] = node_id
                concept_contracts[c_obj.concept_id] = c_obj

        for cid, c_obj in concept_contracts.items():
            c_nid = concept_nid_by_cid[cid]
            c_node = self.nodes[c_nid]
            for dep_cid, dep_ver in c_obj.dependency_concept_versions.items():
                if dep_cid not in concept_contracts:
                    raise ValueError(f"Concept {cid!r} depends on missing sub-concept {dep_cid!r}")
                dep_nid = concept_nid_by_cid[dep_cid]
                edges[dep_nid].add(c_nid)
                if c_node.epistemic_status == "active" and c_obj.is_executable:
                    dep_c = concept_contracts[dep_cid]
                    dep_nd = self.nodes[dep_nid]
                    if dep_nd.epistemic_status != "active" or not dep_c.is_executable:
                        raise ValueError(
                            f"Executable concept {cid!r} depends on non-executable sub-concept {dep_cid!r}"
                        )
                    if dep_c.version != dep_ver:
                        raise ValueError(
                            f"Executable concept {cid!r} requires {dep_cid}@v{dep_ver}, found live v{dep_c.version}"
                        )

        for node_id, node in self.nodes.items():
            if node.node_id != node_id:
                raise ValueError(f"Theory node key {node_id!r} does not match its identifier")
            dependencies = [
                *node.metadata.get("dependency_node_ids", []),
                *node.metadata.get("requested_dependencies", []),
                *self._executable_parent_ids(node),
            ]
            for parent_id in [*node.parent_node_ids, *dependencies]:
                check_reference(parent_id, self.nodes)
                edges[parent_id].add(node_id)
                if (node.epistemic_status == "active" and self.nodes[parent_id].epistemic_status != "active"
                        and parent_id in dependencies):
                    raise ValueError(f"Active predictor {node_id!r} depends on inactive node {parent_id!r}")
            for child_id in node.child_node_ids:
                check_reference(child_id, self.nodes)
                edges[node_id].add(child_id)
            for peer_id in node.wormhole_peer_ids:
                check_reference(peer_id, self.nodes)
                if peer_id == node_id:
                    raise ValueError(f"Wormhole peer {node_id!r} links to itself")
            if node.limiting_case_of is not None:
                check_reference(node.limiting_case_of, self.nodes)
                edges[node.limiting_case_of].add(node_id)
            if node.layer_role != "concept":
                called_cids = extract_node_called_concepts(node)
                bcv = node.metadata.get("bound_concept_versions")
                for cid in called_cids:
                    if cid not in concept_nid_by_cid:
                        if node.epistemic_status == "active":
                            raise ValueError(f"Active predictor {node_id!r} calls unknown concept {cid!r}")
                        continue
                    c_nid = concept_nid_by_cid[cid]
                    edges[c_nid].add(node_id)
                    if node.epistemic_status == "active":
                        c_live = concept_contracts[cid]
                        if self.nodes[c_nid].epistemic_status != "active" or not c_live.is_executable:
                            raise ValueError(
                                f"Active predictor {node_id!r} calls non-executable concept {cid!r} ({c_live.epistemic_status!r})"
                            )
                        if isinstance(bcv, dict) and cid in bcv and int(bcv[cid]) != c_live.version:
                            raise ValueError(
                                f"Active predictor {node_id!r} bound_concept_versions[{cid!r}]={bcv[cid]} != live v{c_live.version}"
                            )
                if node.epistemic_status == "active" and isinstance(bcv, dict):
                    for b_cid, b_ver in bcv.items():
                        b_str = str(b_cid)
                        if b_str not in concept_contracts:
                            raise ValueError(
                                f"Active predictor {node_id!r} bound_concept_versions references missing concept {b_str!r}"
                            )
                        c_live = concept_contracts[b_str]
                        if self.nodes[concept_nid_by_cid[b_str]].epistemic_status != "active" or not c_live.is_executable:
                            raise ValueError(
                                f"Active predictor {node_id!r} bound to non-executable concept {b_str!r}"
                            )
                        if int(b_ver) != c_live.version:
                            raise ValueError(
                                f"Active predictor {node_id!r} bound_concept_versions[{b_str!r}]={b_ver} != live v{c_live.version}"
                            )
            bound_wid = node.metadata.get("bound_wormhole_id")
            if bound_wid is not None and node.epistemic_status == "active":
                wid_str = str(bound_wid)
                if wid_str not in self.wormholes:
                    raise ValueError(
                        f"Active node {node_id!r} references missing bound_wormhole_id {wid_str!r}"
                    )
                wh_bound = self.wormholes[wid_str]
                if wh_bound.target_node_id != node_id:
                    raise ValueError(
                        f"Active node {node_id!r} bound_wormhole_id {wid_str!r} targets {wh_bound.target_node_id!r} instead of {node_id!r}"
                    )
                if self._effective_wormhole_status(wh_bound) == "revoked":
                    raise ValueError(
                        f"Active node {node_id!r} bound to revoked wormhole {wid_str!r}"
                    )

        for records, source, target in (
            (self.forest.local_implication_edges, "stronger_node_id", "weaker_node_id"),
            (self.forest.coarse_graining_edges, "fine_node_id", "coarse_node_id"),
        ):
            for record in records:
                start, end = record.get(source), record.get(target)
                check_reference(start, self.forest.nodes)
                check_reference(end, self.forest.nodes)
                edges[start].add(end)

        # Wormholes are symmetric correspondences rather than directed execution edges.
        for record in self.forest.horizontal_wormhole_edges.values():
            a_id, b_id = record.get("node_a_id"), record.get("node_b_id")
            check_reference(a_id, self.forest.nodes)
            check_reference(b_id, self.forest.nodes)
            if a_id == b_id:
                raise ValueError(f"Forest wormhole endpoint {a_id!r} links to itself")
            role_map = record.get("role_and_observation_map") or {}
            for node_id in role_map.get("m11_nodes", ()):
                check_reference(node_id, self.nodes)

        for wid, wh in self.wormholes.items():
            if wh.wormhole_id != wid:
                raise ValueError(f"Wormhole key {wid!r} does not match wormhole_id {wh.wormhole_id!r}")
            check_reference(wh.source_node_id, self.nodes)
            check_reference(wh.target_node_id, self.nodes)
            if wh.source_node_id == wh.target_node_id:
                raise ValueError(f"GeneralizedWormhole {wid!r} links node {wh.source_node_id!r} to itself")
            for comp_id in wh.composed_from_ids:
                if comp_id == wid or comp_id not in self.wormholes:
                    raise ValueError(f"GeneralizedWormhole {wid!r} references invalid composed_from_id {comp_id!r}")
            src_nd = self.nodes[wh.source_node_id]
            tgt_nd = self.nodes[wh.target_node_id]
            if wh.epistemic_status == "validated":
                if self._effective_wormhole_status(wh) != "validated":
                    raise ValueError(
                        f"Wormhole {wid!r} claims validated status while a component in composed_from_ids={wh.composed_from_ids!r} is stale or revoked"
                    )
                if bool((wh.structure_mapping or {}).get("unresolved_upstream_guard", False)):
                    raise ValueError(
                        f"Wormhole {wid!r} cannot be validated with unresolved_upstream_guard"
                    )
                if not bool(wh.preservation_contract.get("guarantees_valid", True)):
                    raise ValueError(
                        f"Wormhole {wid!r} claims validated status with guarantees_valid=False"
                    )
                if (
                    bool(wh.preservation_contract.get("requires_verification_receipt", False))
                    and not bool(wh.verification_receipt_ids)
                ):
                    raise ValueError(
                        f"Validated wormhole {wid!r} requires non-empty verification_receipt_ids after re-certification"
                    )
                if src_nd.version != wh.source_node_version:
                    raise ValueError(
                        f"Validated wormhole {wid!r} source_node_version {wh.source_node_version} != live {src_nd.version}"
                    )
                if tgt_nd.version != wh.target_node_version:
                    raise ValueError(
                        f"Validated wormhole {wid!r} target_node_version {wh.target_node_version} != live {tgt_nd.version}"
                    )
                if tgt_nd.epistemic_status != "active":
                    raise ValueError(
                        f"Validated wormhole {wid!r} targets inactive node {wh.target_node_id!r} ({tgt_nd.epistemic_status})"
                    )

        incoming = dict.fromkeys(edges, 0)
        for children in edges.values():
            for child_id in children:
                incoming[child_id] += 1
        ready = [node_id for node_id, count in incoming.items() if count == 0]
        visited = 0
        while ready:
            node_id = ready.pop()
            visited += 1
            for child_id in edges[node_id]:
                incoming[child_id] -= 1
                if incoming[child_id] == 0:
                    ready.append(child_id)
        if visited != len(edges):
            raise ValueError("Cycle detected in theory/forest graph")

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

    def _infer_wormhole_source_roles(
        self,
        src_nd: TheoryNode,
        input_mapping: dict[str, Any] | None = None,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        s_vars, canon_roles = canonical_node_source_roles(src_nd)
        if s_vars:
            return s_vars, canon_roles
        # Relay node fallback: check incoming wormhole targeting `src_nd` or `src_nd.feature_role_map`
        in_wid = src_nd.metadata.get("bound_wormhole_id")
        in_wh = self.wormholes.get(str(in_wid)) if in_wid is not None else None
        if in_wh is None:
            for cand_wh in self.wormholes.values():
                if cand_wh.target_node_id == src_nd.node_id and cand_wh.epistemic_status != "revoked":
                    in_wh = cand_wh
                    break
        if in_wh is not None:
            in_binds = in_wh.input_mapping.get("target_role_bindings") or in_wh.input_mapping.get("role_map") or {}
            in_src_order = in_wh.input_mapping.get("source_variable_roles") or sorted(in_binds.keys())
            relay_vars = tuple(dict.fromkeys(str(in_binds[k]) for k in in_src_order if k in in_binds))
            if relay_vars:
                return relay_vars, tuple(f"__r{idx}" for idx in range(len(relay_vars)))
        if src_nd.feature_role_map:
            f_vars = tuple(dict.fromkeys(str(v) for v in src_nd.feature_role_map.values()))
            return f_vars, tuple(f"__r{idx}" for idx in range(len(f_vars)))
        if isinstance(input_mapping, dict):
            explicit_src = input_mapping.get("source_variable_roles")
            if isinstance(explicit_src, (list, tuple)) and explicit_src:
                sv = tuple(str(x) for x in explicit_src)
                return sv, tuple(f"__r{idx}" for idx in range(len(sv)))
            rmap = input_mapping.get("role_map") or {}
            sc = input_mapping.get("scales") or {}
            sh = input_mapping.get("shifts") or {}
            if not rmap and len(set(sc) | set(sh)) == 1:
                only_var = str(next(iter(set(sc) | set(sh))))
                return (only_var,), ("__r0",)
        return (), ()

    def register_wormhole(
        self,
        edge: GeneralizedWormhole,
        *,
        sync_forest: bool = True,
        sync_peer_lists: bool = True,
    ) -> GeneralizedWormhole:
        """Register or update a first-class `GeneralizedWormhole` in `self.wormholes` (`U1.1` / `G1` / `G2`)."""
        stored = GeneralizedWormhole.from_dict(edge.to_dict())
        if stored.source_node_id not in self.nodes:
            raise ValueError(f"Unknown wormhole source_node_id {stored.source_node_id!r}")
        if stored.target_node_id not in self.nodes:
            raise ValueError(f"Unknown wormhole target_node_id {stored.target_node_id!r}")
        src_nd = self.nodes[stored.source_node_id]
        tgt_nd = self.nodes[stored.target_node_id]
        for comp_id in stored.composed_from_ids:
            if comp_id == stored.wormhole_id or comp_id not in self.wormholes:
                raise ValueError(f"Unknown or self-referential composed_from_id {comp_id!r}")

        # Canonicalize input_mapping against `src_nd`'s AST variable order (`G1` + `G2` implicit scale normalization)
        s_vars, canon_roles = self._infer_wormhole_source_roles(src_nd, stored.input_mapping)
        if s_vars:
            try:
                donor_to_tgt, canon_to_tgt, donor_sc, donor_sh = resolve_canonical_wormhole_bindings(
                    s_vars,
                    canon_roles,
                    stored.input_mapping,
                    source_feature_map=src_nd.feature_role_map,
                    node_id=stored.target_node_id,
                )
            except (KeyError, ValueError, TypeError):
                if stored.epistemic_status == "validated":
                    raise
                stored = replace(
                    stored,
                    structure_mapping={
                        **deepcopy(stored.structure_mapping or {}),
                        "role_binding_incompatible": True,
                    },
                    preservation_contract={
                        **deepcopy(stored.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    },
                    verification_receipt_ids=[],
                )
            else:
                orig_rmap = stored.input_mapping.get("role_map") or {}
                uses_canon_keys = bool(orig_rmap) and all(str(k) in canon_roles for k in orig_rmap.keys())
                norm_rmap = (
                    dict(sorted(canon_to_tgt.items(), key=lambda kv: kv[0]))
                    if uses_canon_keys
                    else dict(sorted(donor_to_tgt.items(), key=lambda kv: kv[0]))
                )
                key_for_sv = {sv: (cr if uses_canon_keys else sv) for sv, cr in zip(s_vars, canon_roles)}
                norm_scales = {
                    key_for_sv[sv]: float(donor_sc[sv])
                    for sv in sorted(s_vars, key=lambda v: key_for_sv[v])
                    if abs(float(donor_sc[sv]) - 1.0) > 1e-12
                }
                norm_shifts = {
                    key_for_sv[sv]: float(donor_sh[sv])
                    for sv in sorted(s_vars, key=lambda v: key_for_sv[v])
                    if abs(float(donor_sh[sv])) > 1e-12
                }
                clean_smap_reg = {
                    k: v
                    for k, v in deepcopy(stored.structure_mapping or {}).items()
                    if k != "role_binding_incompatible"
                }
                stored = replace(
                    stored,
                    input_mapping={
                        "role_map": norm_rmap,
                        "scales": norm_scales,
                        "shifts": norm_shifts,
                        "source_variable_roles": list(s_vars),
                        "target_role_bindings": dict(sorted(donor_to_tgt.items(), key=lambda kv: kv[0])),
                    },
                    structure_mapping=clean_smap_reg,
                )

        if stored.epistemic_status == "validated":
            if self._effective_wormhole_status(stored) != "validated":
                raise ValueError(
                    f"Cannot register validated wormhole {stored.wormhole_id!r}: component in {stored.composed_from_ids!r} is not validated"
                )
            if bool((stored.structure_mapping or {}).get("unresolved_upstream_guard", False)):
                raise ValueError(
                    f"Cannot register validated wormhole {stored.wormhole_id!r} with unresolved_upstream_guard"
                )
            if not bool(stored.preservation_contract.get("guarantees_valid", True)):
                raise ValueError(
                    f"Cannot register validated wormhole {stored.wormhole_id!r} with guarantees_valid=False"
                )
            if (
                bool(stored.preservation_contract.get("requires_verification_receipt", False))
                and not bool(stored.verification_receipt_ids)
            ):
                raise ValueError(
                    f"Cannot register validated wormhole {stored.wormhole_id!r} without verification_receipt_ids"
                )
            if src_nd.version != stored.source_node_version:
                raise ValueError(
                    f"Cannot register validated wormhole {stored.wormhole_id!r}: source version {stored.source_node_version} != {src_nd.version}"
                )
            if tgt_nd.version != stored.target_node_version or tgt_nd.epistemic_status != "active":
                raise ValueError(
                    f"Cannot register validated wormhole {stored.wormhole_id!r}: target {stored.target_node_id!r} version/status mismatch"
                )

        self.wormholes[stored.wormhole_id] = stored
        self._cascade_wormhole_dependencies()
        stored = self.wormholes[stored.wormhole_id]
        if sync_peer_lists and stored.epistemic_status != "revoked":
            if stored.target_node_id not in src_nd.wormhole_peer_ids:
                src_nd.wormhole_peer_ids.append(stored.target_node_id)
            if stored.source_node_id not in tgt_nd.wormhole_peer_ids:
                tgt_nd.wormhole_peer_ids.append(stored.source_node_id)
        if sync_forest and stored.epistemic_status != "revoked":
            fa = self.forest.nodes.get(stored.source_node_id)
            fb = self.forest.nodes.get(stored.target_node_id)
            if fa is not None and fb is not None and fa["tree_id"] != fb["tree_id"]:
                port_a = stored.source_node_id if fa["layer_role"] == "mid" else f"mid_port:{stored.source_node_id}"
                port_b = stored.target_node_id if fb["layer_role"] == "mid" else f"mid_port:{stored.target_node_id}"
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
                    wormhole_id=stored.wormhole_id,
                    node_a_id=port_a,
                    node_b_id=port_b,
                    probe_signature_refs=[f"sig:{src_nd.domain}:{tgt_nd.domain}"],
                    role_and_observation_map={
                        "feature_role_map": deepcopy(stored.input_mapping.get("role_map") or {}),
                        "input_mapping": deepcopy(stored.input_mapping),
                        "output_mapping": deepcopy(stored.output_mapping),
                        "m11_nodes": [stored.source_node_id, stored.target_node_id],
                    },
                    hop_error_budget=float(stored.preservation_contract["hop_error_budget"]),
                    lipschitz_factor=float(stored.preservation_contract["lipschitz_factor"]),
                    permission_tier=stored.permission_tier,
                )
        return stored

    def compose_wormhole_chain_edge(
        self,
        w_ab_id: str,
        w_bc_id: str,
        *,
        target_tolerance: float,
        new_wormhole_id: str | None = None,
        sync_forest: bool = True,
    ) -> GeneralizedWormhole:
        """Compose 2-hop wormhole `A -> B -> C` with canonical binding normalization & guard pullback (`G2`)."""
        if w_ab_id not in self.wormholes or w_bc_id not in self.wormholes:
            raise KeyError(f"Cannot compose unknown wormhole IDs: {w_ab_id!r}, {w_bc_id!r}")
        w_ab = self.wormholes[w_ab_id]
        w_bc = self.wormholes[w_bc_id]
        eff_ab = self._effective_wormhole_status(w_ab)
        eff_bc = self._effective_wormhole_status(w_bc)
        if eff_ab == "revoked" or eff_bc == "revoked":
            raise ValueError("Cannot compose revoked GeneralizedWormhole edges")
        if w_ab.target_node_id != w_bc.source_node_id:
            raise ValueError(
                f"Wormhole chain endpoint mismatch: {w_ab_id} targets {w_ab.target_node_id!r} != {w_bc_id} source {w_bc.source_node_id!r}"
            )
        if w_ab.source_node_id == w_bc.target_node_id:
            raise ValueError("Composed wormhole chain cannot form a self-loop")

        chain_report = compose_wormhole_chain(
            [
                {
                    "wormhole_id": w_ab.wormhole_id,
                    "hop_error_budget": float(w_ab.preservation_contract["hop_error_budget"]),
                    "lipschitz_factor": float(w_ab.preservation_contract["lipschitz_factor"]),
                    "permission_tier": w_ab.permission_tier,
                },
                {
                    "wormhole_id": w_bc.wormhole_id,
                    "hop_error_budget": float(w_bc.preservation_contract["hop_error_budget"]),
                    "lipschitz_factor": float(w_bc.preservation_contract["lipschitz_factor"]),
                    "permission_tier": w_bc.permission_tier,
                },
            ],
            target_tolerance=float(target_tolerance),
        )

        node_a = self.nodes[w_ab.source_node_id]
        node_b = self.nodes[w_ab.target_node_id]
        tgt_nd = self.nodes[w_bc.target_node_id]

        # Normalize hop 1 (`A -> B`) and hop 2 (`B -> C`) bindings explicitly before composing (`G2`)
        s_vars_a, canon_roles_a = self._infer_wormhole_source_roles(node_a, w_ab.input_mapping)
        if not s_vars_a:
            raise ValueError(f"Cannot compose wormhole chain from {node_a.node_id!r}: empty source variable roles")
        d_ab, _, sc_ab, sh_ab = resolve_canonical_wormhole_bindings(
            s_vars_a,
            canon_roles_a,
            w_ab.input_mapping,
            source_feature_map=node_a.feature_role_map,
            node_id=node_b.node_id,
        )

        s_vars_b, canon_roles_b = self._infer_wormhole_source_roles(node_b, w_bc.input_mapping)
        if not s_vars_b:
            s_vars_b = tuple(dict.fromkeys(d_ab.values()))
            canon_roles_b = tuple(f"__r{idx}" for idx in range(len(s_vars_b)))
        d_bc, _, sc_bc, sh_bc = resolve_canonical_wormhole_bindings(
            s_vars_b,
            canon_roles_b,
            w_bc.input_mapping,
            source_feature_map=node_b.feature_role_map,
            node_id=tgt_nd.node_id,
        )

        # Build `B`-feature -> `(C-feature, scale_bc, shift_bc)` lookup (including `node_b.feature_role_map` aliases)
        b_to_c_affine: dict[str, tuple[str, float, float]] = {}
        for sv_b in s_vars_b:
            b_to_c_affine[sv_b] = (d_bc[sv_b], float(sc_bc[sv_b]), float(sh_bc[sv_b]))
        for role_b, feat_b in node_b.feature_role_map.items():
            rb_s, fb_s = str(role_b), str(feat_b)
            if rb_s in b_to_c_affine and fb_s not in b_to_c_affine:
                b_to_c_affine[fb_s] = b_to_c_affine[rb_s]
            elif fb_s in b_to_c_affine and rb_s not in b_to_c_affine:
                b_to_c_affine[rb_s] = b_to_c_affine[fb_s]

        # Compose `I_AC = I_AB ∘ I_BC`
        uses_canon_a = bool(w_ab.input_mapping.get("role_map")) and all(
            str(k) in canon_roles_a for k in (w_ab.input_mapping.get("role_map") or {}).keys()
        )
        composed_rmap: dict[str, str] = {}
        composed_scales: dict[str, float] = {}
        composed_shifts: dict[str, float] = {}
        composed_tgt_binds: dict[str, str] = {}
        for sv_a, cr_a in zip(s_vars_a, canon_roles_a):
            b_col = d_ab[sv_a]
            if b_col not in b_to_c_affine:
                raise ValueError(
                    f"Cannot compose {w_ab_id} -> {w_bc_id}: intermediate coordinate {b_col!r} unmapped in {b_to_c_affine!r}"
                )
            c_col, s_2, t_2 = b_to_c_affine[b_col]
            s_1 = float(sc_ab[sv_a])
            t_1 = float(sh_ab[sv_a])
            out_key = cr_a if uses_canon_a else sv_a
            composed_rmap[out_key] = c_col
            composed_tgt_binds[sv_a] = c_col
            s_tot = s_1 * s_2
            t_tot = s_1 * t_2 + t_1
            if abs(s_tot - 1.0) > 1e-12:
                composed_scales[out_key] = s_tot
            if abs(t_tot) > 1e-12:
                composed_shifts[out_key] = t_tot

        # Compose `O_AC = O_BC ∘ O_AB`
        sy_ab = float(w_ab.output_mapping.get("scale", 1.0))
        ty_ab = float(w_ab.output_mapping.get("shift", 0.0))
        sy_bc = float(w_bc.output_mapping.get("scale", 1.0))
        ty_bc = float(w_bc.output_mapping.get("shift", 0.0))
        composed_sy = sy_bc * sy_ab
        composed_ty = sy_bc * ty_ab + ty_bc

        # Pull back upstream guards (`node_a.scope_guard` via I_AB -> B, union `w_ab.applicability_guard` & `node_b.scope_guard`, then via I_BC -> C)
        a_to_b_affine: dict[str, tuple[str, float, float]] = {
            sv_a: (d_ab[sv_a], float(sc_ab[sv_a]), float(sh_ab[sv_a])) for sv_a in s_vars_a
        }
        for r_a, f_a in node_a.feature_role_map.items():
            if str(r_a) in a_to_b_affine and str(f_a) not in a_to_b_affine:
                a_to_b_affine[str(f_a)] = a_to_b_affine[str(r_a)]
        pulled_from_a, ok_a = pullback_scope_guard_affine(list(node_a.scope_guard), a_to_b_affine)
        upstream_b_guards = [*pulled_from_a, *deepcopy(w_ab.applicability_guard), *deepcopy(node_b.scope_guard)]
        pulled_to_c, ok_b = pullback_scope_guard_affine(upstream_b_guards, b_to_c_affine)
        guard_pullback_exact = ok_a and ok_b

        combined_guards: list[dict[str, Any]] = []
        seen_guard_hashes: set[str] = set()
        for g_rule in [*pulled_to_c, *deepcopy(w_bc.applicability_guard)]:
            gh = canonical_json_hash(g_rule)
            if gh not in seen_guard_hashes:
                seen_guard_hashes.add(gh)
                combined_guards.append(g_rule)
        if not guard_pullback_exact:
            combined_guards.append({"field": "__unresolved_upstream_guard__", "op": "==", "value": None})

        lip_ab = float(w_ab.preservation_contract["lipschitz_factor"])
        lip_bc = float(w_bc.preservation_contract["lipschitz_factor"])
        e_total = float(chain_report["cumulative_error_budget"])
        within_tol = bool(chain_report["within_tolerance"])
        eff_tier = str(chain_report["effective_permission_tier"])
        if not within_tol or not guard_pullback_exact:
            eff_tier = "bounded_trial"

        donor_rows = max(
            int(w_ab.preservation_contract.get("donor_support_rows", 0)),
            int(w_bc.preservation_contract.get("donor_support_rows", 0)),
        )
        both_val = eff_ab == "validated" and eff_bc == "validated"
        status = (
            "validated"
            if (
                within_tol
                and guard_pullback_exact
                and both_val
                and node_a.version == w_ab.source_node_version
                and tgt_nd.version == w_bc.target_node_version
                and tgt_nd.epistemic_status == "active"
            )
            else "candidate"
        )
        wid_out = new_wormhole_id or f"wh_chain:{w_ab.source_node_id}->{w_ab.target_node_id}->{w_bc.target_node_id}"
        composed_edge = GeneralizedWormhole(
            wormhole_id=wid_out,
            version=1,
            source_node_id=w_ab.source_node_id,
            source_node_version=node_a.version if status == "validated" else w_ab.source_node_version,
            target_node_id=w_bc.target_node_id,
            target_node_version=tgt_nd.version if status == "validated" else w_bc.target_node_version,
            morphism_kind="composed_chain",
            input_mapping={
                "role_map": composed_rmap,
                "scales": composed_scales,
                "shifts": composed_shifts,
                "source_variable_roles": list(s_vars_a),
                "target_role_bindings": composed_tgt_binds,
            },
            output_mapping={"scale": composed_sy, "shift": composed_ty},
            structure_mapping={
                "via_intermediate_node_id": w_ab.target_node_id,
                "chain_report": chain_report,
                "component_digests": {
                    w_ab_id: w_ab.semantic_digest(),
                    w_bc_id: w_bc.semantic_digest(),
                },
                **(
                    {"unresolved_upstream_guard": True}
                    if not guard_pullback_exact
                    else {}
                ),
            },
            applicability_guard=combined_guards,
            preservation_contract={
                "hop_error_budget": e_total,
                "lipschitz_factor": max(1.0, lip_ab * lip_bc),
                "donor_support_rows": donor_rows,
                "commutativity_error_bound": e_total,
                "within_target_tolerance": within_tol,
            },
            permission_tier=eff_tier,
            epistemic_status=status,
            source_evidence_ids=list(dict.fromkeys([*w_ab.source_evidence_ids, *w_bc.source_evidence_ids])),
            verification_receipt_ids=list(dict.fromkeys([*w_ab.verification_receipt_ids, *w_bc.verification_receipt_ids])),
            composed_from_ids=[w_ab_id, w_bc_id],
        )
        return self.register_wormhole(composed_edge, sync_forest=sync_forest)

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

    def effective_graph_mdl_bits(self) -> float:
        """Action-invariant state-pure graph MDL (`G5` / `P1-02`): counts shared donor laws once and wormholes as morphism bindings."""
        total = 0.0
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.epistemic_status != "active":
                total += nd.mdl_bits()
                continue
            b_wid = nd.metadata.get("bound_wormhole_id")
            wh = self.wormholes.get(str(b_wid)) if b_wid is not None else None
            if (
                wh is not None
                and wh.target_node_id == nd.node_id
                and self._effective_wormhole_status(wh) != "revoked"
                and wh.source_node_id in self.nodes
                and self.nodes[wh.source_node_id].epistemic_status == "active"
            ):
                if nd.metadata.get("wormhole_sync_donor"):
                    total += wh.mdl_bits()
                else:
                    # Calibrated target parameters on shared donor skeleton: pay morphism + free target weights once
                    sym = nd.metadata.get("symbolic_mechanism")
                    if isinstance(sym, dict) and sym.get("expression"):
                        mech = SymbolicMechanism.from_dict(sym)
                        constraints = mech.parameter_constraints or {}
                        param_bits = 0.0
                        for pname in (*mech.linear_parameters, *mech.nonlinear_parameters):
                            bounds = constraints.get(pname)
                            if bounds is not None and bounds[0] == bounds[1]:
                                continue
                            pval = mech.parameter_values.get(pname)
                            if pval is not None:
                                param_bits += float(TheoryNode("_w", "_", "mid_mechanism", "", weights=[float(pval)]).mdl_bits() - 2.0)
                        total += wh.mdl_bits() + max(0.0, param_bits)
                    else:
                        w_only = TheoryNode("_w", "_", "mid_mechanism", "", weights=list(nd.weights)).mdl_bits() - 2.0
                        total += wh.mdl_bits() + max(0.0, w_only)
            else:
                total += nd.mdl_bits()
        return float(total)

    def canonical_graph_mdl_bits(self) -> float:
        """Representation-fair canonical complexity `L_M(H)` in bits (`U24-G3`: zero wrapper/constant MDL arbitrage)."""
        def _is_canonical_fixed_constant(val: float, bounds: tuple[float | None, float | None] | None) -> bool:
            if bounds is None or bounds[0] is None or bounds[1] is None or bounds[0] != bounds[1]:
                return False
            return any(math.isclose(float(val), c_ref, rel_tol=0.0, abs_tol=1e-12) for c_ref in (0.0, 1.0, -1.0))

        total = 0.0
        all_c = self.all_concept_contracts()
        nid_map = self.concept_node_id_map()
        referenced_cids: set[str] = set()
        for nd in self.nodes.values():
            if nd.layer_role != "concept" and nd.epistemic_status == "active":
                for cid in self._transitive_called_concepts(extract_node_called_concepts(nd)):
                    referenced_cids.add(cid)

        # 1. Shared ConceptContract definitions (`L_definitions` — paid once per active/referenced concept)
        for cid in sorted(all_c.keys()):
            c_obj = all_c[cid]
            c_nd = self.nodes.get(nid_map.get(cid, ""))
            if (
                (
                    c_nd is None
                    or c_nd.epistemic_status != "active"
                    or c_obj.epistemic_status in {"deprecated", "refuted", "archived"}
                    or c_obj.lifecycle_state in {"deprecated", "archived"}
                )
                and cid not in referenced_cids
            ):
                total += 0.25
                continue
            c_bits = 1.5 + _expression_description_bits(c_obj.body_ir) + 0.5 * len(c_obj.input_roles)
            for pname in c_obj.parameter_names:
                pval = c_obj.parameter_values.get(pname)
                bounds = c_obj.parameter_constraints.get(pname)
                if pval is not None and _is_canonical_fixed_constant(float(pval), bounds):
                    continue
                c_bits += 1.0
                if pval is not None:
                    c_bits += _numeric_description_bits(float(pval))
            for rule in c_obj.applicability_guard:
                c_bits += 1.0 + _expression_description_bits(str(rule.get("field", "")))
                c_bits += _data_description_bits(rule.get("value"))
            c_bits += 0.5 * len(c_obj.dependency_concept_versions)
            total += c_bits

        # 2. Domain Predictor Nodes (`L_calls + L_bindings + L_guards + L_parameters + L_routing`)
        charged_domain_params: set[tuple[str, str, str]] = set()
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.layer_role == "concept":
                continue
            if nd.epistemic_status != "active":
                total += 0.35
                continue

            # Identical base predictor header & routing cost across inline and concept-calling nodes
            n_bits = 2.0 + 0.35 * float(len(nd.feature_role_map))
            n_bits += sum(0.5 + len(mapping) for mapping in (nd.metadata.get("domain_role_maps") or {}).values())
            for rule in nd.scope_guard:
                n_bits += 1.0 + _expression_description_bits(str(rule.get("field", "")))
                n_bits += _data_description_bits(rule.get("value"))
            for equation in (nd.metadata.get("structural_equations") or {}).values():
                n_bits += 1.0
                if isinstance(equation, str):
                    n_bits += _expression_description_bits(equation)
                elif isinstance(equation, dict):
                    terms = equation.get("basis_terms") or ()
                    weights = equation.get("weights") or ()
                    n_bits += sum(_expression_description_bits(term) for term in terms)
                    n_bits += sum(1.0 + _numeric_description_bits(float(w)) for w in weights)
            if nd.executable_code:
                n_bits += _expression_description_bits(nd.executable_code, mode="exec")

            b_wid = nd.metadata.get("bound_wormhole_id")
            wh = self.wormholes.get(str(b_wid)) if b_wid is not None else None
            has_valid_wh = (
                wh is not None
                and wh.target_node_id == nd.node_id
                and self._effective_wormhole_status(wh) != "revoked"
                and wh.source_node_id in self.nodes
                and self.nodes[wh.source_node_id].epistemic_status == "active"
            )
            if has_valid_wh and wh is not None:
                is_concept_src = self.nodes[wh.source_node_id].layer_role == "concept"
                # Canonical ConceptContract calls pay a compact symbol-call header (`0.75` bits),
                # whereas ad-hoc domain-to-domain predictor wormholes pay donor-projection overhead (`6.0` bits).
                n_bits += 0.75 if is_concept_src else 6.0
                for sc in (wh.input_mapping.get("scales") or {}).values():
                    if abs(float(sc) - 1.0) > 1e-9:
                        n_bits += 1.0 + _numeric_description_bits(float(sc))
                for sh in (wh.input_mapping.get("shifts") or {}).values():
                    if abs(float(sh)) > 1e-9:
                        n_bits += 1.0 + _numeric_description_bits(float(sh))
                sc_y = float(wh.output_mapping.get("scale", 1.0))
                sh_y = float(wh.output_mapping.get("shift", 0.0))
                if abs(sc_y - 1.0) > 1e-9:
                    n_bits += 1.0 + _numeric_description_bits(sc_y)
                if abs(sh_y) > 1e-9:
                    n_bits += 1.0 + _numeric_description_bits(sh_y)
                if not nd.metadata.get("wormhole_sync_donor"):
                    sym = nd.metadata.get("symbolic_mechanism")
                    if isinstance(sym, SymbolicMechanism):
                        sym = sym.to_dict()
                    if isinstance(sym, dict) and sym.get("expression"):
                        mech = SymbolicMechanism.from_dict(sym)
                        for pname in (*mech.linear_parameters, *mech.nonlinear_parameters):
                            pval = mech.parameter_values.get(pname)
                            if pval is not None and not _is_canonical_fixed_constant(float(pval), mech.parameter_constraints.get(pname)):
                                n_bits += 1.0 + _numeric_description_bits(float(pval))
                    else:
                        n_bits += sum(1.0 + _numeric_description_bits(float(w)) for w in nd.weights)
            else:
                sym = nd.metadata.get("symbolic_mechanism")
                if isinstance(sym, SymbolicMechanism):
                    sym = sym.to_dict()
                if isinstance(sym, dict) and sym.get("expression"):
                    mech = SymbolicMechanism.from_dict(sym)
                    n_bits += _expression_description_bits(mech.expression)
                    for pname in (*mech.linear_parameters, *mech.nonlinear_parameters):
                        pval = mech.parameter_values.get(pname)
                        if pval is not None and not _is_canonical_fixed_constant(float(pval), mech.parameter_constraints.get(pname)):
                            n_bits += 1.0 + _numeric_description_bits(float(pval))
                else:
                    n_bits += sum(_expression_description_bits(term) for term in nd.basis_terms)
                    n_bits += sum(1.0 + _numeric_description_bits(float(w)) for w in nd.weights)
            node_charged_params: dict[tuple[str, str], float] = {}
            for bind_key in ("concept_param_bindings", "instance_param_bindings", "domain_param_bindings"):
                c_param_binds = nd.metadata.get(bind_key)
                if not isinstance(c_param_binds, dict):
                    continue
                for cid_b, p_map in sorted(c_param_binds.items(), key=lambda kv: str(kv[0])):
                    if not isinstance(p_map, dict):
                        continue
                    c_def = all_c.get(str(cid_b))
                    for p_k, p_val in sorted(p_map.items(), key=lambda kv: str(kv[0])):
                        if not (isinstance(p_val, (int, float)) and not isinstance(p_val, bool) and math.isfinite(float(p_val))):
                            continue
                        pk_pair = (str(cid_b), str(p_k))
                        f_pval = float(p_val)
                        if c_def is not None and c_def.parameter_scopes.get(str(p_k)) == "shared":
                            shared_value = c_def.parameter_values.get(str(p_k))
                            if shared_value is not None and abs(f_pval - shared_value) <= 1e-12:
                                continue  # The concept definition already accounts for this value.
                        p_scope = (
                            "domain"
                            if bind_key == "domain_param_bindings"
                            else (
                                "instance"
                                if bind_key == "instance_param_bindings"
                                else (c_def.parameter_scopes.get(str(p_k), "instance") if c_def is not None else "instance")
                            )
                        )
                        if pk_pair in node_charged_params:
                            if p_scope == "domain":
                                dom_key = (nd.domain, str(cid_b), str(p_k))
                                if dom_key not in charged_domain_params and abs(f_pval - node_charged_params[pk_pair]) > 1e-12:
                                    charged_domain_params.add(dom_key)
                                    n_bits += 1.0 + _numeric_description_bits(f_pval)
                            continue
                        if p_scope == "domain":
                            dom_key = (nd.domain, str(cid_b), str(p_k))
                            node_charged_params[pk_pair] = f_pval
                            if dom_key in charged_domain_params:
                                continue
                            charged_domain_params.add(dom_key)
                        else:
                            node_charged_params[pk_pair] = f_pval
                        n_bits += 1.0 + _numeric_description_bits(f_pval)
            total += n_bits
        return float(total)

    def unique_evidence_nll_bits(
        self,
        obligations_or_observations: dict[str, ExplanationObligation] | list[ExplanationObligation] | list[WorldObservation] | None = None,
        *,
        noise_scale_ratio: float = DEFAULT_PUBLIC_NOISE_SCALE_RATIO,
        precomputed_results: dict[str, ExplanationObligation] | None = None,
    ) -> float:
        """Unique-observation deduplicated Fixed-Scale Evidence Coding `L_D(H)` in pure bits (`U24-G1`)."""
        if obligations_or_observations is None:
            raw_items: list[Any] = list(self.obligations.values())
        elif isinstance(obligations_or_observations, dict):
            raw_items = list(obligations_or_observations.values())
        else:
            raw_items = list(obligations_or_observations)

        entries = [
            (item.observation, item) if isinstance(item, ExplanationObligation)
            else (item, self.obligations.get(item.evidence_id))
            for item in raw_items if isinstance(item, (ExplanationObligation, WorldObservation))
        ]
        inv_two_ln2 = 0.5 / math.log(2.0)
        total_sq_std = 0.0

        for i in unique_measurement_indices([obs for obs, _ in entries]):
            obs, obl_ref = entries[i]
            eid = str(obs.evidence_id)
            sigma_o = compute_observation_noise_scale(obs, noise_scale_ratio=noise_scale_ratio)
            y_true = np.asarray(obs.y_values, dtype=float)
            n_rows = y_true.shape[0]

            pred_res: PredictionResult | None = None
            if precomputed_results is not None and eid in precomputed_results:
                cand_obl = precomputed_results[eid]
                if cand_obl.prediction_result is not None:
                    pred_res = cand_obl.prediction_result
            if pred_res is None:
                pred_res = self.predict_observation_detailed(obs)

            if (
                pred_res.execution_status != VALID_IN_SCOPE
                or not pred_res.explanation_path
                or len(pred_res.values) != n_rows
            ):
                if obl_ref is not None and not obl_ref.ever_validated and obl_ref.epistemic_status in {"unresolved", "refuted"}:
                    # Unvalidated historical anomaly still unresolved: penalize consistently without NaN
                    cap_ratio = 4.0 / max(float(noise_scale_ratio), 1e-3)
                    total_sq_std += float(n_rows) * (cap_ratio ** 2)
                    continue
                return float("inf")

            y_hat = np.asarray(pred_res.values, dtype=float)
            if not np.all(np.isfinite(y_hat)):
                return float("inf")

            for r_idx in range(n_rows):
                diff = float(y_true[r_idx] - y_hat[r_idx])
                total_sq_std += (diff / sigma_o) ** 2

        return float(inv_two_ln2 * total_sq_std)

    def routing_candidates_for_domain(self, domain: str) -> list[TheoryNode]:
        """Return active nodes eligible to route/predict in `domain` (local domain + mapped global principles)."""
        candidates: list[TheoryNode] = []
        for nid in sorted(self.nodes.keys()):
            nd = self.nodes[nid]
            if nd.epistemic_status != "active" or nd.layer_role == "concept":
                continue
            if nd.domain == domain:
                candidates.append(nd)
            elif nd.domain in {"*", "global", "abstract"}:
                if domain in nd.metadata.get("excluded_routing_domains", ()):
                    continue
                domain_maps = nd.metadata.get("domain_role_maps") or {}
                symbolic = nd.metadata.get("symbolic_mechanism")
                terms = nd.basis_terms
                parameters: set[str] = set()
                if isinstance(symbolic, dict):
                    terms = [symbolic["expression"]]
                    parameters = set(symbolic.get("linear_parameters", ())) | set(symbolic.get("nonlinear_parameters", ()))
                try:
                    feature_vars = set(extract_basis_variables(terms)) - parameters
                except (SyntaxError, ValueError):
                    feature_vars = {"<invalid expression>"}
                if domain in domain_maps or nd.feature_role_map or not feature_vars:
                    candidates.append(nd)
        return candidates

    def _has_incompatible_stale_wormhole(self, node: TheoryNode) -> bool:
        """Return `True` iff `node` is a wormhole-synced predictor whose stale/candidate edge fails source role binding."""
        if not node.metadata.get("wormhole_sync_donor"):
            return False
        wh, wh_in, _ = self._resolve_node_wormhole_binding(node, strict=False)
        if wh is None or wh.epistemic_status == "validated":
            return False
        if bool((wh.structure_mapping or {}).get("role_binding_incompatible", False)):
            return True
        src_nd = self.nodes.get(wh.source_node_id)
        if src_nd is None or wh_in is None:
            return False
        s_vars, canon_roles = self._infer_wormhole_source_roles(src_nd, wh_in)
        if not s_vars:
            return False
        try:
            resolve_canonical_wormhole_bindings(
                s_vars,
                canon_roles,
                wh_in,
                source_feature_map=src_nd.feature_role_map,
                node_id=node.node_id,
            )
        except (KeyError, ValueError, TypeError):
            return True
        return False

    def _predictive_routing_candidates(self, domain: str) -> list[TheoryNode]:
        raw = [
            node for node in self.routing_candidates_for_domain(domain)
            if not node.metadata.get("is_router_only", False) and (
                node.basis_terms or node.metadata.get("symbolic_mechanism") or node.metadata.get("structural_equations")
                or "invalid_structural_equations" in node.metadata or "bound_wormhole_id" in node.metadata
            )
        ]
        if len(raw) > 1:
            compatible = [nd for nd in raw if not self._has_incompatible_stale_wormhole(nd)]
            if compatible:
                return compatible
        return raw

    def _resolve_node_wormhole_binding(
        self,
        node: TheoryNode,
        *,
        strict: bool = False,
    ) -> tuple[GeneralizedWormhole | None, dict[str, Any] | None, dict[str, Any] | None]:
        wid = node.metadata.get("bound_wormhole_id")
        if wid is not None:
            wid_str = str(wid)
            wh = self.wormholes.get(wid_str)
            if wh is None:
                if strict:
                    raise ValueError(
                        f"Node {node.node_id!r} references missing bound_wormhole_id {wid_str!r}"
                    )
                return None, None, None
            if wh.target_node_id != node.node_id:
                if strict:
                    raise ValueError(
                        f"Node {node.node_id!r} bound to wormhole {wid_str!r} whose target_node_id is {wh.target_node_id!r}"
                    )
                return None, None, None
            if strict and self._effective_wormhole_status(wh) == "revoked":
                raise ValueError(
                    f"Bound GeneralizedWormhole {wid_str!r} on {node.node_id!r} (or a composed component) is revoked"
                )
            return wh, wh.input_mapping, wh.output_mapping
        return None, node.metadata.get("wormhole_input_mapping"), node.metadata.get("wormhole_output_mapping")

    def node_routing_digest(self, node: TheoryNode) -> str:
        equations = node.metadata.get("invalid_structural_equations", node.metadata.get("structural_equations"))
        wid = node.metadata.get("bound_wormhole_id")
        wh, wh_in, wh_out = self._resolve_node_wormhole_binding(node, strict=False)
        extra_wh: dict[str, Any] = {}
        if wid is not None and wh is None:
            extra_wh["invalid_bound_wormhole_id"] = str(wid)
        elif wh is not None:
            extra_wh["bound_wormhole_digest"] = wh.semantic_digest()
            extra_wh["effective_wormhole_status"] = self._effective_wormhole_status(wh)
            if node.metadata.get("wormhole_sync_donor") and wh.source_node_id in self.nodes:
                src = self.nodes[wh.source_node_id]
                extra_wh["bound_donor_state"] = {
                    "id": src.node_id,
                    "version": src.version,
                    "status": src.epistemic_status,
                    "basis_terms": src.basis_terms,
                    "weights": src.weights,
                    "symbolic_mechanism": src.to_dict()["metadata"].get("symbolic_mechanism"),
                }
        else:
            if wh_in is not None:
                extra_wh["wormhole_input_mapping"] = wh_in
            if wh_out is not None:
                extra_wh["wormhole_output_mapping"] = wh_out
        direct_cids = list(extract_node_called_concepts(node))
        if wh is not None and node.metadata.get("wormhole_sync_donor") and wh.source_node_id in self.nodes:
            src_nd = self.nodes[wh.source_node_id]
            if src_nd.layer_role != "concept":
                direct_cids.extend(extract_node_called_concepts(src_nd))
        if direct_cids:
            all_c = self.all_concept_contracts()
            trans_cids = self._transitive_called_concepts(direct_cids)
            extra_wh["bound_concepts"] = [
                [cid, all_c[cid].semantic_digest() if cid in all_c else "<missing>"]
                for cid in trans_cids
            ]
        if node.metadata.get("concept_param_bindings"):
            extra_wh["concept_param_bindings"] = node.metadata["concept_param_bindings"]
        if node.metadata.get("domain_param_bindings"):
            extra_wh["domain_param_bindings"] = node.metadata["domain_param_bindings"]
        if node.metadata.get("instance_param_bindings"):
            extra_wh["instance_param_bindings"] = node.metadata["instance_param_bindings"]
        return canonical_json_hash(
            {
                "domain": node.domain,
                "status": node.epistemic_status,
                "layer_role": node.layer_role,
                "rank": self._node_routing_key(node),
                "is_router_only": bool(node.metadata.get("is_router_only", False)),
                "scope_guard": node.scope_guard,
                **({"require_scope_match": True} if node.metadata.get("require_scope_match") else {}),
                "box_centroid": node.metadata.get("box_centroid"),
                "feature_role_map": node.feature_role_map,
                "domain_role_maps": node.metadata.get("domain_role_maps"),
                **({"excluded_routing_domains": node.metadata["excluded_routing_domains"]}
                   if node.metadata.get("excluded_routing_domains") else {}),
                "basis_terms": node.basis_terms,
                "weights": node.weights,
                "parent_node_ids": node.parent_node_ids,
                "dependency_node_ids": node.metadata.get("dependency_node_ids"),
                "requested_dependencies": node.metadata.get("requested_dependencies"),
                "composition_mode": node.metadata.get("composition_mode"),
                **({"additive_parent_ids": node.metadata["additive_parent_ids"]}
                   if node.metadata.get("additive_parent_ids") else {}),
                "symbolic_mechanism": node.metadata.get("symbolic_mechanism"),
                "structural_equations": list(equations.items()) if isinstance(equations, dict) else equations,
                **extra_wh,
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
            for pid in [*nd.parent_node_ids, *nd.metadata.get("dependency_node_ids", ()),
                        *nd.metadata.get("requested_dependencies", ()), *self._executable_parent_ids(nd)]:
                if pid in self.nodes:
                    _collect(self.nodes[pid])

        for c in cands:
            _collect(c)
        return canonical_json_hash(tokens)

    def iter_semantic_inputs(
        self, node_id: str, *, follow_wormholes: bool,
    ) -> Iterator[tuple[str, TheoryNode | None, GeneralizedWormhole | None]]:
        """Visit each semantic input once, including missing references in the digest scope."""
        seen: set[str] = set()
        c_nid_map = self.concept_node_id_map()
        pending = [node_id]
        while pending:
            current_id = pending.pop()
            if current_id in seen:
                continue
            seen.add(current_id)
            node = self.nodes.get(current_id)
            if node is None:
                yield current_id, None, None
                continue
            wid = node.metadata.get("bound_wormhole_id")
            wormhole = self.wormholes.get(str(wid)) if wid is not None else None
            yield current_id, node, wormhole
            if follow_wormholes and wormhole is not None:
                pending.append(wormhole.source_node_id)
            pending.extend(node.parent_node_ids)
            pending.extend(node.metadata.get("dependency_node_ids", ()))
            pending.extend(node.metadata.get("requested_dependencies", ()))
            pending.extend(self._executable_parent_ids(node))
            if node.layer_role == "concept":
                raw_c = node.metadata.get("concept_contract")
                if isinstance(raw_c, dict):
                    for dep_cid in (raw_c.get("dependency_concept_versions") or {}).keys():
                        if str(dep_cid) in c_nid_map:
                            pending.append(c_nid_map[str(dep_cid)])
            else:
                for cid in extract_node_called_concepts(node):
                    if cid in c_nid_map:
                        pending.append(c_nid_map[cid])

    def node_semantic_digest(self, node_id: str, *, ignore_backlinks: bool = False) -> str:
        """Hash legacy node inputs, or bind donors and omit downstream backlinks for v3."""
        inputs = {}
        for nid, node, wormhole in self.iter_semantic_inputs(node_id, follow_wormholes=ignore_backlinks):
            if node is None:
                inputs[nid] = None
                continue
            payload = node.to_dict()
            if ignore_backlinks:
                payload.pop("wormhole_peer_ids", None)
                payload.pop("child_node_ids", None)
            if wormhole is not None:
                payload["_bound_wormhole"] = wormhole.to_dict()
            inputs[nid] = payload
        return canonical_json_hash(inputs, length=64)

    def theory_sha256(self) -> str:
        """Identity of the structural theory a proposal is authorized to change (`0` legacy drift when `wormholes`/concepts empty!)."""
        payload: dict[str, Any] = {
            "version": self.theory_version,
            "nodes": {node_id: node.to_dict() for node_id, node in self.nodes.items()},
            "forest_nodes": self.forest.nodes,
            "implications": self.forest.local_implication_edges,
            "coarse_graining": self.forest.coarse_graining_edges,
            "wormholes": self.forest.horizontal_wormhole_edges,
        }
        if self.wormholes:
            payload["generalized_wormholes"] = [
                [wid, self.wormholes[wid].semantic_digest()] for wid in sorted(self.wormholes.keys())
            ]
        cdig = self.active_concept_index_digest()
        if cdig:
            payload["active_concept_index_digest"] = cdig
        return canonical_json_hash(payload, length=64)

    def state_digest(self) -> str:
        """Canonical structural digest of `GlobalTheoryState` (identical to legacy when `self.wormholes` is empty)."""
        return self.theory_sha256()

    def _effective_role_map(self, node: TheoryNode, domain: str) -> dict[str, str]:
        role_map = dict(node.feature_role_map)
        domain_maps = node.metadata.get("domain_role_maps")
        if isinstance(domain_maps, dict) and domain in domain_maps:
            role_map.update({str(k): str(v) for k, v in domain_maps[domain].items()})
        return role_map

    @staticmethod
    def _executable_parent_ids(node: TheoryNode) -> tuple[str, ...]:
        explicit = node.metadata.get("additive_parent_ids")
        if explicit:
            return tuple(explicit)
        if node.metadata.get("composition_mode") == "additive_residual":
            return tuple(node.parent_node_ids)
        return ()

    def _routing_guard_mask(
        self,
        node: TheoryNode,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_arr: np.ndarray,
    ) -> np.ndarray:
        try:
            return self._routing_guard_assessment(node, domain, feature_names, x_arr)[0]
        except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
            return np.zeros(x_arr.shape[0], dtype=bool)

    def _routing_guard_assessment(
        self,
        node: TheoryNode,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_arr: np.ndarray,
        active_path: frozenset[str] = frozenset(),
    ) -> tuple[np.ndarray, np.ndarray]:
        if node.node_id in active_path or node.epistemic_status in _INACTIVE_NODE_STATUSES:
            raise ValueError(f"Invalid routing dependency on {node.node_id!r}")
        wh, _, _ = self._resolve_node_wormhole_binding(node, strict=False)
        eff_guard = list(node.scope_guard)
        if wh is not None and wh.applicability_guard:
            eff_guard = [*eff_guard, *wh.applicability_guard]
        matches, invalid = _scope_guard_matches(
            eff_guard, feature_names, x_arr, self._effective_role_map(node, domain),
        )
        parent_ids = self._executable_parent_ids(node)
        if parent_ids:
            active_path = active_path | {node.node_id}
            for parent_id in parent_ids:
                selected = np.flatnonzero(matches)
                if not selected.size:
                    break
                parent = self.nodes.get(parent_id)
                if parent is None:
                    # Preserve routing priority so execution can report the missing dependency.
                    continue
                parent_matches, parent_invalid = self._routing_guard_assessment(
                    parent, domain, feature_names, x_arr[selected], active_path,
                )
                invalid[selected] |= parent_invalid
                matches[selected] &= parent_matches
        return matches, invalid

    def evaluate_single_node(
        self,
        node: TheoryNode,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_arr: np.ndarray,
        *,
        is_interventional: bool = False,
        intervened_var: str | None = None,
        strict: bool = True,
        executed_concepts: dict[str, int] | None = None,
        _evaluating: frozenset[str] = frozenset(),
    ) -> np.ndarray:
        """Evaluate one `TheoryNode`'s prediction on `x_arr` (including canonical wormhole morphisms, concepts & Pearl `do()`)."""
        if node.epistemic_status in _INACTIVE_NODE_STATUSES or node.layer_role == "concept":
            raise ValueError(f"Inactive or raw concept node {node.node_id!r} cannot execute directly as a domain predictor")
        if node.node_id in _evaluating:
            raise ValueError(f"Cycle while evaluating node {node.node_id!r}")
        _evaluating = _evaluating | {node.node_id}
        n_rows = x_arr.shape[0]
        if n_rows == 0:
            return np.zeros(0, dtype=float)

        concept_reg = self.all_concept_contracts()
        _, node_param_bindings, _, _ = self._resolve_parameter_bindings(domain=domain, node_id=node.node_id)
        if strict:
            bcv = node.metadata.get("bound_concept_versions")
            if isinstance(bcv, dict):
                for b_cid, b_ver in bcv.items():
                    b_str = str(b_cid)
                    if b_str not in concept_reg:
                        raise ValueError(f"Node {node.node_id!r} bound to missing concept {b_str!r}")
                    live_c = concept_reg[b_str]
                    if not live_c.is_executable:
                        raise ValueError(
                            f"Node {node.node_id!r} bound to non-executable concept {b_str!r} ({live_c.epistemic_status!r})"
                        )
                    if int(b_ver) != live_c.version:
                        raise ValueError(
                            f"Node {node.node_id!r} bound_concept_versions[{b_str!r}]={b_ver} != live v{live_c.version}"
                        )

        wh, wh_in, wh_out = self._resolve_node_wormhole_binding(node, strict=True)
        role_map = self._effective_role_map(node, domain)
        work_x = x_arr
        work_names = tuple(feature_names)

        mech_node = node
        if wh is not None and node.metadata.get("wormhole_sync_donor") and wh.source_node_id in self.nodes:
            src_candidate = self.nodes[wh.source_node_id]
            if (
                src_candidate.layer_role != "concept"
                and src_candidate.epistemic_status == "active"
                and (src_candidate.basis_terms or src_candidate.metadata.get("symbolic_mechanism"))
            ):
                mech_node = src_candidate

        # Support optional explicit structural equations (`X -> M -> Y` under `do(M)` or `do(X)`)
        scm_eqs = node.metadata.get("invalid_structural_equations", node.metadata.get("structural_equations"))

        # Resolve canonical AST-ordered wormhole bindings (`G1`: zero dict-order dependence, fail-closed on ambiguity)
        canonical_binding_spec: tuple[dict[str, str], dict[str, str], dict[str, float], dict[str, float]] | None = None
        ref_src_node = (
            self.nodes[wh.source_node_id]
            if (wh is not None and wh.source_node_id in self.nodes)
            else mech_node
        )
        s_vars_m: tuple[str, ...] = ()
        canon_roles_m: tuple[str, ...] = ()
        if wh_in is not None and scm_eqs is None:
            s_vars_m, canon_roles_m = self._infer_wormhole_source_roles(ref_src_node, wh_in)
            if not s_vars_m:
                s_vars_m, canon_roles_m = canonical_node_source_roles(mech_node)
            if s_vars_m:
                canonical_binding_spec = resolve_canonical_wormhole_bindings(
                    s_vars_m,
                    canon_roles_m,
                    wh_in,
                    source_feature_map=ref_src_node.feature_role_map,
                    node_id=node.node_id,
                )

        # If `ref_src_node` itself executes through a wormhole morphism, evaluate sequentially through `ref_src_node`!
        if (
            wh is not None
            and node.metadata.get("wormhole_sync_donor")
            and ref_src_node.node_id != node.node_id
            and ref_src_node.layer_role != "concept"
            and ("bound_wormhole_id" in ref_src_node.metadata or "wormhole_input_mapping" in ref_src_node.metadata)
            and canonical_binding_spec is not None
            and scm_eqs is None
        ):
            env_seq = build_feature_env(work_names, work_x, role_map)
            d_to_tgt, _, d_scales, d_shifts = canonical_binding_spec
            src_col_names: list[str] = []
            src_cols: list[np.ndarray] = []
            for d_var in s_vars_m:
                tgt_feat = d_to_tgt[d_var]
                if tgt_feat not in env_seq:
                    raise KeyError(f"Wormhole role {d_var!r} maps to missing feature {tgt_feat!r} on {node.node_id!r}")
                z_col = _require_finite(
                    float(d_scales[d_var]) * np.asarray(env_seq[tgt_feat], dtype=float) + float(d_shifts[d_var]),
                    node.node_id,
                )
                pub_col = str(ref_src_node.feature_role_map.get(d_var, d_var))
                src_col_names.append(pub_col)
                src_cols.append(z_col)
            z_mat_src = np.column_stack(src_cols) if src_cols else np.zeros((n_rows, 0), dtype=float)
            out_seq = self.evaluate_single_node(
                ref_src_node,
                ref_src_node.domain,
                tuple(src_col_names),
                z_mat_src,
                is_interventional=False,
                strict=strict,
                executed_concepts=executed_concepts,
                _evaluating=_evaluating,
            )
            if isinstance(wh_out, dict) and wh_out:
                scale_y = float(wh_out.get("scale", 1.0))
                shift_y = float(wh_out.get("shift", 0.0))
                out_seq = scale_y * out_seq + shift_y
            return _require_finite(out_seq, node.node_id)

        def evaluate_mechanism(env: dict[str, Any]) -> np.ndarray:
            eval_env = dict(env)
            if canonical_binding_spec is not None:
                d_to_tgt, _, d_scales, d_shifts = canonical_binding_spec
                c_keys_by_sv = dict(zip(s_vars_m, canon_roles_m))
                for d_var, tgt_feat in d_to_tgt.items():
                    if tgt_feat not in env:
                        raise KeyError(f"Wormhole role {d_var!r} maps to missing feature {tgt_feat!r} on {node.node_id!r}")
                    z_vec = _require_finite(
                        float(d_scales[d_var]) * np.asarray(env[tgt_feat], dtype=float) + float(d_shifts[d_var]),
                        node.node_id,
                    )
                    eval_env[d_var] = z_vec
                    if d_var in c_keys_by_sv:
                        eval_env[c_keys_by_sv[d_var]] = z_vec
            symbolic = mech_node.metadata.get("symbolic_mechanism")
            if symbolic is not None:
                mechanism = symbolic if isinstance(symbolic, SymbolicMechanism) else SymbolicMechanism.from_dict(symbolic)
                declared = set(mechanism.linear_parameters) | set(mechanism.nonlinear_parameters)
                if declared != set(mechanism.parameter_values) or declared & set(eval_env):
                    raise ValueError(f"Invalid symbolic parameter bindings for {mech_node.node_id!r}")
                val = evaluate_basis_term(
                    mechanism.expression,
                    {**eval_env, **mechanism.parameter_values},
                    strict=strict,
                    concept_registry=concept_reg,
                    executed_concepts=executed_concepts,
                    concept_param_bindings=node_param_bindings,
                )
                return np.broadcast_to(val, (n_rows,))
            if not mech_node.basis_terms or len(mech_node.basis_terms) != len(mech_node.weights):
                raise ValueError(f"Node {mech_node.node_id!r} has no aligned executable basis and weights")
            cols = [
                np.broadcast_to(
                    evaluate_basis_term(
                        term,
                        eval_env,
                        strict=strict,
                        concept_registry=concept_reg,
                        executed_concepts=executed_concepts,
                        concept_param_bindings=node_param_bindings,
                    ),
                    (n_rows,),
                )
                for term in mech_node.basis_terms
            ]
            return np.column_stack(cols) @ np.asarray(mech_node.weights, dtype=float)

        env = build_feature_env(work_names, work_x, feature_role_map=role_map if scm_eqs is None else None)
        if scm_eqs is None and canonical_binding_spec is None:
            env = _apply_wormhole_input_mapping_to_env(env, wh_in, node.node_id)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            base_pred = None
            if scm_eqs is None:
                pass
            else:
                base_pred = _execute_structural_equations(
                    scm_eqs,
                    env,
                    role_map,
                    n_rows,
                    intervened_var if is_interventional else None,
                    strict=strict,
                    concept_registry=concept_reg,
                    executed_concepts=executed_concepts,
                    concept_param_bindings=node_param_bindings,
                )
            if base_pred is None:
                base_pred = evaluate_mechanism(env)
            base_pred = _apply_wormhole_output_mapping(np.asarray(base_pred, dtype=float), wh_out, node.node_id)

            for pid in self._executable_parent_ids(node):
                parent = self.nodes.get(pid)
                if parent is None:
                    raise ValueError(f"missing_parent_node:{pid}")
                base_pred = base_pred + self.evaluate_single_node(
                    parent, domain, work_names, work_x, is_interventional=is_interventional,
                    intervened_var=intervened_var, strict=strict,
                    executed_concepts=executed_concepts, _evaluating=_evaluating,
                )
        if strict:
            return _require_finite(np.asarray(base_pred, dtype=float), node.node_id)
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
            if nd.epistemic_status != "active":
                return
            for pid in [*nd.parent_node_ids, *self._executable_parent_ids(nd)]:
                if pid in self.nodes:
                    _walk(pid)
            chain.append(nid)

        _walk(node_id)
        return chain

    def predict_rows_detailed(
        self,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_rows: Any,
        is_interventional: bool = False,
        intervened_var: str | None = None,
        *,
        allow_extrapolation: bool = True,
        _executed_node_ids: list[str | None] | None = None,
    ) -> PredictionResult:
        """Route rows to active mechanisms and report whether their predictions can count as evidence."""
        if _executed_node_ids is not None:
            _executed_node_ids.clear()
        try:
            x_arr = np.asarray(x_rows, dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            count = len(x_rows) if hasattr(x_rows, "__len__") else 1
            return PredictionResult(np.full(count, np.nan), (False,) * count, (False,) * count, [], {},
                                    EXECUTION_ERROR, str(exc))
        if x_arr.ndim and x_arr.shape[0] == 0:
            return PredictionResult(np.empty(0, dtype=float), (), (), [], {}, UNEXPLAINED, "No input rows")
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        if x_arr.ndim != 2 or x_arr.shape[1] != len(feature_names):
            count = x_arr.shape[0] if x_arr.ndim else 1
            return PredictionResult(np.full(count, np.nan), (False,) * count, (False,) * count, [], {},
                                    EXECUTION_ERROR, "Input row widths do not match feature names")
        n_rows = x_arr.shape[0]
        if _executed_node_ids is not None:
            _executed_node_ids.extend([None] * n_rows)
        y_pred = np.full(n_rows, np.nan, dtype=float)
        valid = np.zeros(n_rows, dtype=bool)
        in_scope = np.zeros(n_rows, dtype=bool)
        finite_input = np.all(np.isfinite(x_arr), axis=1)
        failures: dict[str, str] = {}
        if not np.all(finite_input):
            failures[NONFINITE] = "Non-finite observed feature value"
        candidates = self._predictive_routing_candidates(domain)
        if not candidates:
            status = NONFINITE if failures else UNEXPLAINED
            return PredictionResult(y_pred, (False,) * n_rows, (False,) * n_rows, [], {}, status,
                                    failures.get(status, "No active predictor for the domain"))

        # Sort candidates from highest routing priority to lowest
        ranked = sorted(candidates, key=self._node_routing_key, reverse=True)
        assigned_node_idx = np.full(n_rows, -1, dtype=int)
        invalid_guards: dict[int, np.ndarray] = {}

        for c_idx, nd in enumerate(ranked):
            unassigned = (assigned_node_idx < 0) & finite_input
            if not np.any(unassigned):
                break
            unassigned_indices = np.flatnonzero(unassigned)
            try:
                sub_mask, invalid = self._routing_guard_assessment(nd, domain, feature_names, x_arr[unassigned])
            except (KeyError, TypeError, ValueError, AttributeError, ArithmeticError):
                sub_mask = np.zeros(len(unassigned_indices), dtype=bool)
                invalid = ~sub_mask
            if np.any(invalid):
                invalid_guards[c_idx] = unassigned_indices[invalid]
            matched_rows = unassigned_indices[sub_mask]
            if matched_rows.size > 0:
                assigned_node_idx[matched_rows] = c_idx
                in_scope[matched_rows] = True

        # Fallback for uncovered rows (e.g., FlatArchive boxes outside unseen OOD points):
        # route to nearest centroid node if box centers exist, else highest-ranked fallback node.
        # Guarded transfers require an in-scope match and cannot supply fallback predictions.
        still_unassigned = np.flatnonzero((assigned_node_idx < 0) & finite_input)
        if allow_extrapolation and still_unassigned.size > 0:
            fallbacks = [
                (c_idx, nd) for c_idx, nd in enumerate(ranked) if not nd.metadata.get("require_scope_match")
            ]
            centroid_nodes = [
                (c_idx, np.asarray(nd.metadata["box_centroid"], dtype=float))
                for c_idx, nd in fallbacks
                if "box_centroid" in nd.metadata and len(nd.metadata["box_centroid"]) == x_arr.shape[1]
            ]
            if centroid_nodes:
                for r_idx in still_unassigned:
                    with np.errstate(over="ignore", invalid="ignore"):
                        best_c = min(
                            centroid_nodes, key=lambda item: float(np.linalg.norm(x_arr[r_idx] - item[1])),
                        )[0]
                    assigned_node_idx[r_idx] = best_c
            elif fallbacks:
                assigned_node_idx[still_unassigned] = fallbacks[0][0]

        used_leaf_ids: list[str] = []
        failed_nodes: set[str] = set()
        executed_concepts: dict[str, int] = {}
        for c_idx, guard_rows in invalid_guards.items():
            unusable = guard_rows[assigned_node_idx[guard_rows] == c_idx]
            if unusable.size:
                assigned_node_idx[unusable] = -1
                node_id = ranked[c_idx].node_id
                failed_nodes.add(node_id)
                failures.setdefault(EXECUTION_ERROR, f"Could not evaluate the scope guard for node {node_id!r}")

        def evaluate_assigned_rows(node: TheoryNode, row_indices: np.ndarray) -> None:
            local_concepts: dict[str, int] = {}
            prediction = self.evaluate_single_node(
                node, domain, feature_names, x_arr[row_indices], is_interventional=is_interventional,
                intervened_var=intervened_var, strict=True, executed_concepts=local_concepts,
            )
            if prediction.shape != (len(row_indices),):
                raise ValueError(f"Mechanism {node.node_id!r} produced an invalid prediction shape")
            y_pred[row_indices] = _require_finite(prediction, node.node_id)
            valid[row_indices] = True
            executed_concepts.update(local_concepts)
            if _executed_node_ids is not None:
                for row_index in row_indices:
                    _executed_node_ids[row_index] = node.node_id

        for c_idx, nd in enumerate(ranked):
            rows = np.flatnonzero(assigned_node_idx == c_idx)
            if not rows.size:
                continue
            try:
                evaluate_assigned_rows(nd, rows)
            except (KeyError, TypeError, ValueError, SyntaxError, ArithmeticError, IndexError, RecursionError) as batch_error:
                if rows.size == 1:
                    failures.setdefault(NONFINITE if isinstance(batch_error, NonfiniteEvaluationError) else EXECUTION_ERROR,
                                        str(batch_error))
                    failed_nodes.add(nd.node_id)
                    continue
                # Retry individually only after failure to preserve the status of independent rows.
                for row_id in rows:
                    try:
                        evaluate_assigned_rows(nd, np.array([row_id]))
                    except (KeyError, TypeError, ValueError, SyntaxError, ArithmeticError, IndexError, RecursionError) as exc:
                        failures.setdefault(NONFINITE if isinstance(exc, NonfiniteEvaluationError) else EXECUTION_ERROR,
                                            str(exc))
                        failed_nodes.add(nd.node_id)
            if nd.node_id not in failed_nodes:
                used_leaf_ids.append(nd.node_id)

        explanation_path: list[str] = []
        for leaf_id in used_leaf_ids:
            for nid in self._ancestor_chain(leaf_id):
                if nid not in explanation_path and nid not in failed_nodes:
                    explanation_path.append(nid)
        bound_versions = {nid: self.nodes[nid].version for nid in explanation_path if nid in self.nodes}
        in_scope &= valid
        if EXECUTION_ERROR in failures:
            status = EXECUTION_ERROR
        elif NONFINITE in failures:
            status = NONFINITE
        elif np.any(~valid):
            status = OUT_OF_SCOPE
        elif np.any(~in_scope):
            status = EXTRAPOLATED_UNVERIFIED
        else:
            status = VALID_IN_SCOPE if explanation_path else UNEXPLAINED
        reason = failures.get(status, {
            OUT_OF_SCOPE: "No applicable guard for at least one row",
            EXTRAPOLATED_UNVERIFIED: "At least one row used an out-of-scope fallback",
        }.get(status, ""))
        return PredictionResult(y_pred, tuple(map(bool, valid)), tuple(map(bool, in_scope)), explanation_path,
                                bound_versions, status, reason, executed_concepts)

    def predict_rows(
        self,
        domain: str,
        feature_names: tuple[str, ...] | list[str],
        x_rows: Any,
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> tuple[np.ndarray, list[str], dict[str, int]]:
        """Return the legacy array, explanation path, and bound version tuple."""
        result = self.predict_rows_detailed(domain, feature_names, x_rows, is_interventional, intervened_var)
        return np.asarray(result.values), result.explanation_path, result.bound_node_versions

    def predict_observation_detailed(self, obs: WorldObservation, *, allow_extrapolation: bool = True) -> PredictionResult:
        return self.predict_rows_detailed(
            obs.domain, obs.feature_names, obs.x_rows, obs.is_interventional, obs.intervened_var,
            allow_extrapolation=allow_extrapolation,
        )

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
            observation=obs,
            tolerance=obs.tolerance,
        )
        self.obligations[obs.evidence_id] = obl
        return obl

    def append_observation(self, obs: WorldObservation) -> ExplanationObligation:
        return self.append_obligation(obs)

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
        step_index: int | None = None,
    ) -> ExplanationObligation:
        """Evaluate active theory on `obs`, compute residual & incremental verification certificate hash."""
        w_obs = obs.observation if isinstance(obs, ExplanationObligation) else obs
        self.verification_receipts.record("explain_obligation", evidence_id=w_obs.evidence_id)
        existing = self._obligation_for_observation(w_obs)
        if existing is None and isinstance(obs, ExplanationObligation):
            existing = obs
        tolerance = w_obs.tolerance if existing is None else existing.tolerance
        if existing is not None:
            w_obs = existing.observation

        prediction = self.predict_observation_detailed(w_obs)
        explanation_path = prediction.explanation_path
        bound_node_versions = prediction.bound_node_versions
        y_true = np.asarray(w_obs.y_values, dtype=float)
        rmse = max_abs = float("inf")
        if y_true.size and all(prediction.valid_mask):
            with np.errstate(over="ignore", invalid="ignore"):
                residuals = y_true - np.asarray(prediction.values, dtype=float)
                max_abs = float(np.max(np.abs(residuals)))
                if math.isfinite(max_abs):
                    rmse = max_abs * float(np.sqrt(np.mean((residuals / max_abs) ** 2))) if max_abs else 0.0

        bound_guard_digest = self.domain_guard_digest(w_obs.domain)
        sorted_node_versions = sorted(bound_node_versions.items())
        sorted_concept_versions = sorted(prediction.executed_concept_versions.items())
        observation_digest = w_obs.observation_digest()
        passed = prediction.is_valid_in_scope and rmse <= tolerance
        cert_payload: tuple[Any, ...] = (
            (
                observation_digest,
                sorted_node_versions,
                bound_guard_digest,
                "m11_v2",
            )
            if not sorted_concept_versions
            else (
                observation_digest,
                sorted_node_versions,
                sorted_concept_versions,
                bound_guard_digest,
                "m11_v2_u2",
            )
        )
        cert_hash = canonical_json_hash(cert_payload) if passed else ""

        prev_status = existing.epistemic_status if existing is not None else "unresolved"
        prior_validated = bool(existing and existing.ever_validated)
        first_validated_at = existing.first_validated_at if existing is not None else None
        if passed:
            status = "explained"
            if first_validated_at is None:
                first_validated_at = w_obs.step_index if step_index is None else step_index
        elif prior_validated and prediction.is_valid_in_scope:
            status = "refuted"
        elif prev_status in {"noise_compatible", "refuted"}:
            status = prev_status
        else:
            status = "unresolved"

        obl_out = ExplanationObligation(
            evidence_id=w_obs.evidence_id,
            domain=w_obs.domain,
            observation_digest=observation_digest,
            observation=w_obs,
            tolerance=tolerance,
            explanation_path=explanation_path,
            bound_node_versions=bound_node_versions,
            bound_guard_digest=bound_guard_digest,
            residual_rmse=rmse,
            residual_max_abs=max_abs,
            epistemic_status=status,
            certificate_hash=cert_hash,
            ever_validated=prior_validated or passed,
            first_validated_at=first_validated_at,
            execution_status=prediction.execution_status,
            failure_reason=prediction.failure_reason,
            prediction_result=prediction,
            bound_concept_versions=dict(prediction.executed_concept_versions),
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
            if not validated_only or obl.ever_validated
        ]
        if not relevant:
            return 1.0
        passed = sum(1 for obl in relevant if obl.is_currently_validated)
        return float(passed) / float(len(relevant))

    # ------------------------------------------------------------------
    # Stage U3 Generation State, Non-Rollback Evidence, Fixed-Denominator Progress & Logical GC (`G4`)
    # ------------------------------------------------------------------

    def collect_public_evidence_delta(self, after_theory: "GlobalTheoryState") -> dict[str, Any]:
        """Extract ordered newly appended public observations, active-query ledger entries, and receipts (`P0-01`)."""
        return collect_public_evidence_delta(self, after_theory)

    def retain_with_new_evidence(
        self,
        new_observations: list[WorldObservation] | tuple[WorldObservation, ...] | dict[str, Any] = (),
        failed_receipts: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        cost_records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
        *,
        actual_delta: dict[str, Any] | None = None,
        active_query_ledger_updates: dict[str, dict[str, Any]] | None = None,
    ) -> "GlobalTheoryState":
        """Retain incumbent structure while irreversibly appending new public evidence, query ledger, failures & costs (`G4`/`P0-01`).

        Invalidates any incumbent certificate, wormhole guarantee, or domain status contradicted by `new_observations`
        so a rejected promotion or frozen-structure baseline NEVER erases observed refutations, acquired active-query
        observations, or failed query ledger entries.
        """
        if isinstance(new_observations, dict):
            if actual_delta is None:
                actual_delta = new_observations
            combined_obs: list[WorldObservation] = []
        else:
            combined_obs = list(new_observations or ())
        if isinstance(actual_delta, dict):
            for raw_o in actual_delta.get("new_observations") or ():
                obs_item = raw_o if isinstance(raw_o, WorldObservation) else WorldObservation.from_dict(raw_o)
                combined_obs.append(obs_item)

        merged_aq_updates: dict[str, dict[str, Any]] = {}
        if isinstance(actual_delta, dict) and isinstance(actual_delta.get("new_active_query_ledger"), dict):
            for k_aq, v_aq in actual_delta["new_active_query_ledger"].items():
                if isinstance(v_aq, dict):
                    merged_aq_updates[str(k_aq)] = deepcopy(v_aq)
        if isinstance(active_query_ledger_updates, dict):
            for k_aq, v_aq in active_query_ledger_updates.items():
                if isinstance(v_aq, dict):
                    merged_aq_updates[str(k_aq)] = deepcopy(v_aq)

        for k_aq, v_aq in merged_aq_updates.items():
            existing_aq = self.active_query_ledger.get(k_aq)
            if existing_aq is not None and existing_aq != v_aq:
                # Allow monotonic progression from reserved -> succeeded/failed on the same request_id
                if existing_aq.get("request_id") == v_aq.get("request_id") and existing_aq.get("status") == "reserved":
                    self.active_query_ledger[k_aq] = deepcopy(v_aq)
                else:
                    raise ValueError(f"Conflicting active_query_ledger entry for key {k_aq!r}")
            else:
                self.active_query_ledger[k_aq] = deepcopy(v_aq)

        contradicted_nodes: set[str] = set()
        contradicted_domains: set[str] = set()
        appended_ids: list[str] = []

        for obs in combined_obs:
            was_present = obs.evidence_id in self.obligations
            prev_obl = self.obligations.get(obs.evidence_id)
            was_unchanged_present = bool(
                prev_obl is not None
                and prev_obl.observation_digest == obs.observation_digest()
                and prev_obl.bound_guard_digest == self.domain_guard_digest(obs.domain)
            )
            self.append_obligation(obs)
            if not was_present and obs.evidence_id not in appended_ids:
                appended_ids.append(obs.evidence_id)
            obl = self.obligations[obs.evidence_id] if was_unchanged_present else self.explain_obligation(obs, update_ledger=True)
            if not was_unchanged_present and not obl.is_currently_validated:
                contradicted_domains.add(obs.domain)
                for nid in obl.explanation_path:
                    contradicted_nodes.add(nid)
                pred_res = obl.prediction_result
                covered_in_scope = bool(pred_res is not None and any(pred_res.in_scope_mask))
                if covered_in_scope and obl.epistemic_status != "refuted":
                    has_prior_dom_validation = any(
                        o.domain == obs.domain and o.ever_validated and o.evidence_id != obs.evidence_id
                        for o in self.obligations.values()
                    )
                    if has_prior_dom_validation:
                        self.obligations[obs.evidence_id] = replace(obl, epistemic_status="refuted")
                debt_id = f"debt:{obs.domain}:{obs.evidence_id}"
                existing_ids = {str(d.get("debt_id", "")) for d in self.persistent_epistemic_debt}
                if debt_id not in existing_ids:
                    self.persistent_epistemic_debt.append(
                        {
                            "debt_id": debt_id,
                            "kind": "explanation_debt",
                            "domain": obs.domain,
                            "evidence_refs": [obs.evidence_id],
                            "residual_rmse": float(obl.residual_rmse) if math.isfinite(obl.residual_rmse) else None,
                            "tolerance": float(obs.tolerance),
                            "status": "open",
                        }
                    )

        if contradicted_nodes:
            for idx, cert in enumerate(self.certificates):
                if cert.approved and cert.candidate_node_id in contradicted_nodes:
                    self.certificates[idx] = replace(
                        cert,
                        approved=False,
                        reason=f"contradicted_by_retained_evidence:{','.join(sorted(appended_ids))}",
                    )
            for wid, wh in list(self.wormholes.items()):
                if wh.epistemic_status == "validated" and wh.target_node_id in contradicted_nodes:
                    new_pres = {
                        **deepcopy(wh.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    }
                    self.wormholes[wid] = replace(
                        wh,
                        epistemic_status="stale_requires_reverify",
                        preservation_contract=new_pres,
                        verification_receipt_ids=[],
                        version=wh.version + 1,
                    )
            self._cascade_wormhole_dependencies()

        if contradicted_domains:
            for eid, prev_obl in list(self.obligations.items()):
                if eid not in appended_ids and prev_obl.domain in contradicted_domains:
                    self.explain_obligation(prev_obl.observation, update_ledger=True)

        eff_cost_records: list[dict[str, Any]] = list(cost_records or ())
        delta_summary = actual_delta.get("cost_summary") if isinstance(actual_delta, dict) else None
        if delta_summary:
            eff_cost_records.append(delta_summary)
        delta_id = actual_delta.get("delta_id") if isinstance(actual_delta, dict) else None

        def _unwrap_receipt_details(ev: dict[str, Any]) -> Any:
            raw_d = ev.get("details", {})
            if isinstance(raw_d, dict) and set(raw_d.keys()) == {"details"}:
                return raw_d["details"]
            return raw_d

        seen_failed_digests = {
            canonical_json_hash(_unwrap_receipt_details(ev), length=64)
            for ev in self.verification_receipts.events
            if ev.get("kind") == "retained_failed_promotion"
        }
        retained_costs = [
            _unwrap_receipt_details(ev)
            for ev in self.verification_receipts.events
            if ev.get("kind") == "retained_cost_record"
        ]
        seen_cost_digests = {canonical_json_hash(payload, length=64) for payload in retained_costs}
        if delta_id and cost_records and isinstance(delta_summary, dict):
            # Older checkpoints tagged only the last receipt (the summary) in each retention.
            # Use its recorded group size to associate legacy costs without rewriting history.
            tagged_summary = {**delta_summary, "delta_id": str(delta_id)}
            if tagged_summary in retained_costs:
                sizes = [
                    r.get("cost_record_count", 0) for r in self.revision_history
                    if r.get("action") == "RetainWithNewEvidence"
                ]
                if all(type(n) is int and n >= 0 for n in sizes) and sum(sizes) == len(retained_costs):
                    start = 0
                    for size in sizes:
                        batch = retained_costs[start:start + size]
                        start += size
                        if batch and batch[-1] == tagged_summary:
                            seen_cost_digests.update(
                                canonical_json_hash({**payload, "delta_id": str(delta_id)}, length=64)
                                for payload in batch[:-1] if isinstance(payload, dict) and "delta_id" not in payload
                            )
        recorded_failed_n = 0
        recorded_cost_n = 0

        for f_rec in failed_receipts or ():
            payload = deepcopy(f_rec) if isinstance(f_rec, dict) else {"record": str(f_rec)}
            f_dig = canonical_json_hash(payload, length=64)
            if f_dig not in seen_failed_digests:
                self.verification_receipts.record("retained_failed_promotion", details=payload)
                seen_failed_digests.add(f_dig)
                recorded_failed_n += 1

        for c_rec in eff_cost_records:
            payload = deepcopy(c_rec) if isinstance(c_rec, dict) else {"record": str(c_rec)}
            if delta_id:
                payload["delta_id"] = str(delta_id)
            c_dig = canonical_json_hash(payload, length=64)
            if c_dig not in seen_cost_digests:
                self.verification_receipts.record("retained_cost_record", details=payload)
                seen_cost_digests.add(c_dig)
                recorded_cost_n += 1

        if appended_ids or recorded_failed_n > 0 or recorded_cost_n > 0:
            self.revision_history.append(
                {
                    "action": "RetainWithNewEvidence",
                    "appended_evidence_ids": appended_ids,
                    "active_query_keys_retained": sorted(merged_aq_updates.keys()),
                    "contradicted_domains": sorted(contradicted_domains),
                    "failed_receipt_count": recorded_failed_n,
                    "cost_record_count": recorded_cost_n,
                }
            )
        return self

    def fixed_denominator_epistemic_progress(
        self,
        reference_evidence_ids: list[str] | tuple[str, ...] | None = None,
    ) -> dict[str, Any]:
        """Compute fixed-denominator `R_explain` and `R_abstain` over `reference_evidence_ids` (`G4`).

        Prevents guard-shrinking gaming: rows or batches pushed outside active scope guards count toward `R_abstain`
        and NEVER reduce the denominator.
        """
        raw_ids = list(self.obligations.keys()) if reference_evidence_ids is None else [str(x) for x in reference_evidence_ids]
        ref_ids: list[str] = list(dict.fromkeys(raw_ids))
        if not ref_ids:
            return {
                "R_explain": 1.0,
                "R_abstain": 0.0,
                "r_explain": 1.0,
                "r_abstain": 0.0,
                "explained_count": 0,
                "abstained_count": 0,
                "unresolved_count": 0,
                "refuted_count": 0,
                "total_count": 0,
                "row_weighted_r_explain": 1.0,
                "row_weighted_r_abstain": 0.0,
                "explained_ids": [],
                "abstained_ids": [],
                "unresolved_ids": [],
                "refuted_ids": [],
                "reference_evidence_ids": [],
            }

        explained_ids: list[str] = []
        abstained_ids: list[str] = []
        unresolved_ids: list[str] = []
        refuted_ids: list[str] = []
        total_rows = 0
        explained_rows = 0
        abstained_rows = 0

        for eid in ref_ids:
            obl = self.obligations.get(eid)
            if obl is None:
                abstained_ids.append(eid)
                unresolved_ids.append(eid)
                total_rows += 1
                abstained_rows += 1
                continue
            obs = obl.observation
            pred = self.predict_observation_detailed(obs, allow_extrapolation=False)
            y_true = np.asarray(obs.y_values, dtype=float)
            n_rows = max(1, int(y_true.size))
            total_rows += n_rows

            if y_true.size == 0:
                is_batch_explained = pred.is_valid_in_scope
                is_batch_abstained = not pred.is_valid_in_scope
                if is_batch_explained:
                    explained_rows += 1
                else:
                    abstained_rows += 1
            else:
                in_scope_valid = np.asarray(pred.valid_mask, dtype=bool) & np.asarray(pred.in_scope_mask, dtype=bool)
                n_abstain_r = int(np.sum(~in_scope_valid))
                abstained_rows += n_abstain_r
                if np.all(in_scope_valid) and pred.execution_status == VALID_IN_SCOPE:
                    y_hat = np.asarray(pred.values, dtype=float)
                    rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2))) if np.all(np.isfinite(y_hat)) else float("inf")
                    is_batch_explained = bool(rmse <= float(obl.tolerance))
                    is_batch_abstained = False
                    if is_batch_explained:
                        explained_rows += n_rows
                    else:
                        explained_rows += int(np.sum(np.abs(y_true - y_hat) <= float(obl.tolerance)))
                else:
                    is_batch_explained = False
                    is_batch_abstained = bool(n_abstain_r > 0 or pred.execution_status in {OUT_OF_SCOPE, EXTRAPOLATED_UNVERIFIED, UNEXPLAINED})
                    if np.any(in_scope_valid):
                        y_hat = np.asarray(pred.values, dtype=float)
                        ok_r = in_scope_valid & np.isfinite(y_hat) & (np.abs(y_true - y_hat) <= float(obl.tolerance))
                        explained_rows += int(np.sum(ok_r))

            if is_batch_explained:
                explained_ids.append(eid)
            else:
                unresolved_ids.append(eid)
                if is_batch_abstained:
                    abstained_ids.append(eid)
                elif obl.ever_validated or obl.epistemic_status == "refuted":
                    refuted_ids.append(eid)

        n_tot = len(ref_ids)
        r_exp = float(len(explained_ids)) / float(n_tot)
        r_abs = float(len(abstained_ids)) / float(n_tot)
        rw_exp = float(explained_rows) / float(max(1, total_rows))
        rw_abs = float(abstained_rows) / float(max(1, total_rows))
        return {
            "R_explain": r_exp,
            "R_abstain": r_abs,
            "r_explain": r_exp,
            "r_abstain": r_abs,
            "explained_count": len(explained_ids),
            "abstained_count": len(abstained_ids),
            "unresolved_count": len(unresolved_ids),
            "refuted_count": len(refuted_ids),
            "total_count": n_tot,
            "row_weighted_r_explain": rw_exp,
            "row_weighted_r_abstain": rw_abs,
            "explained_ids": explained_ids,
            "abstained_ids": abstained_ids,
            "unresolved_ids": unresolved_ids,
            "refuted_ids": refuted_ids,
            "reference_evidence_ids": ref_ids,
        }

    def garbage_collect_concepts(
        self,
        keep_root_node_ids: list[str] | tuple[str, ...] = (),
    ) -> dict[str, Any]:
        """Two-step logical concept GC (`active -> deprecated -> archived`) over full reachability closure (`G4`).

        Archives inactive snapshots into `self.archived_concept_snapshots` so historical `c_id@v_k` definitions
        always remain resolvable for pinned replay, verification, and rollback.
        """
        all_c = self.all_concept_contracts()
        nid_map = self.concept_node_id_map()
        keep_roots = {str(x).strip() for x in (keep_root_node_ids or ()) if str(x).strip()}
        seed_cids: set[str] = set()

        for rk in keep_roots:
            if rk in all_c:
                seed_cids.add(rk)
            elif rk.startswith("concept:") and rk.split(":", 1)[1] in all_c:
                seed_cids.add(rk.split(":", 1)[1])
            elif rk in self.nodes:
                seed_cids.update(extract_node_called_concepts(self.nodes[rk]))

        for nd in self.nodes.values():
            if nd.layer_role != "concept" and nd.epistemic_status == "active":
                seed_cids.update(extract_node_called_concepts(nd))

        for wh in self.wormholes.values():
            if self._effective_wormhole_status(wh) == "revoked":
                continue
            tgt_nd = self.nodes.get(wh.target_node_id)
            if tgt_nd is not None and (tgt_nd.epistemic_status == "active" or tgt_nd.node_id in keep_roots):
                src_nd = self.nodes.get(wh.source_node_id)
                if src_nd is not None:
                    if src_nd.layer_role == "concept":
                        raw_cc = src_nd.metadata.get("concept_contract")
                        if isinstance(raw_cc, dict) and raw_cc.get("concept_id"):
                            seed_cids.add(str(raw_cc["concept_id"]))
                    else:
                        seed_cids.update(extract_node_called_concepts(src_nd))

        for cert in self.certificates:
            if is_certificate_currently_valid(self, cert) and cert.candidate_node_id in self.nodes:
                seed_cids.update(extract_node_called_concepts(self.nodes[cert.candidate_node_id]))

        reachable_cids = set(self._transitive_called_concepts(sorted(seed_cids)))
        newly_deprecated: list[str] = []
        newly_archived: list[str] = []

        for cid in sorted(all_c.keys()):
            c_obj = all_c[cid]
            c_nid = nid_map.get(cid, f"concept:{cid}")
            snap_key = f"{cid}@v{c_obj.version}"
            self._concept_version_history[snap_key] = c_obj.to_dict()
            if cid in reachable_cids:
                if c_obj.lifecycle_state != "active" and c_obj.epistemic_status not in {"refuted"}:
                    restored_c = replace(
                        c_obj,
                        lifecycle_state="active",
                        epistemic_status=("active" if c_obj.epistemic_status in {"deprecated", "archived"} else c_obj.epistemic_status),
                    )
                    self.register_concept_node(restored_c, node_id=c_nid)
                continue

            # Persist all known historical versions of `cid` into `archived_concept_snapshots`
            prefix = f"{cid}@v"
            for hist_k, hist_raw in self._concept_version_history.items():
                if hist_k.startswith(prefix):
                    self.archived_concept_snapshots.setdefault(hist_k, deepcopy(hist_raw))

            if c_obj.lifecycle_state == "active" and c_obj.epistemic_status not in {"deprecated", "archived", "refuted"}:
                self.archived_concept_snapshots[snap_key] = c_obj.to_dict()
                c_dep = replace(c_obj, lifecycle_state="deprecated", epistemic_status="deprecated")
                self.register_concept_node(c_dep, node_id=c_nid)
                newly_deprecated.append(cid)
            elif c_obj.lifecycle_state == "deprecated" or c_obj.epistemic_status == "deprecated":
                self.archived_concept_snapshots.setdefault(snap_key, c_obj.to_dict())
                c_arch = replace(c_obj, lifecycle_state="archived", epistemic_status="archived")
                self.register_concept_node(c_arch, node_id=c_nid)
                newly_archived.append(cid)

        return {
            "reachable_concepts": sorted(reachable_cids),
            "newly_deprecated": newly_deprecated,
            "newly_archived": newly_archived,
            "archived_snapshot_keys": sorted(self.archived_concept_snapshots.keys()),
        }

    def clone_without_concepts(
        self,
        concept_ids: list[str] | tuple[str, ...] | set[str],
        *,
        allow_rediscovery: bool = True,
    ) -> "GlobalTheoryState":
        """Counterfactual concept-withdrawal clone (`G4`/`G5-A`: mechanical freeze vs fair-budget re-discovery)."""
        out = self.clone()
        targets = {str(x).strip() for x in (concept_ids or ()) if str(x).strip()}
        if not targets:
            return out

        all_c = out.all_concept_contracts()
        nid_map = out.concept_node_id_map()
        withdrawn_cids: set[str] = set(targets & set(all_c.keys()))
        changed = True
        while changed:
            changed = False
            for cid, c_obj in all_c.items():
                if cid in withdrawn_cids:
                    continue
                deps = set(c_obj.dependency_concept_versions.keys()) | set(extract_called_concepts([c_obj.body_ir]))
                if deps & withdrawn_cids:
                    withdrawn_cids.add(cid)
                    changed = True

        withdrawn_cnids: set[str] = {
            nid_map.get(cid, f"concept:{cid}") for cid in withdrawn_cids
        }
        for cid in sorted(withdrawn_cids):
            c_obj = all_c[cid]
            out.archived_concept_snapshots[f"{cid}@v{c_obj.version}"] = c_obj.to_dict()

        affected_wids: set[str] = {
            wid
            for wid, wh in out.wormholes.items()
            if wh.source_node_id in withdrawn_cnids or wh.target_node_id in withdrawn_cnids
        }
        wh_prog = True
        while wh_prog:
            wh_prog = False
            for wid, wh in out.wormholes.items():
                if wid in affected_wids:
                    continue
                if any(comp_id in affected_wids for comp_id in wh.composed_from_ids):
                    affected_wids.add(wid)
                    wh_prog = True

        if allow_rediscovery:
            for c_nid in sorted(withdrawn_cnids):
                out.nodes.pop(c_nid, None)
            for wid in sorted(affected_wids):
                out.wormholes.pop(wid, None)
            for nd in out.nodes.values():
                if nd.parent_node_ids:
                    nd.parent_node_ids = [x for x in nd.parent_node_ids if x not in withdrawn_cnids]
                if nd.child_node_ids:
                    nd.child_node_ids = [x for x in nd.child_node_ids if x not in withdrawn_cnids]
                if nd.wormhole_peer_ids:
                    nd.wormhole_peer_ids = [x for x in nd.wormhole_peer_ids if x not in withdrawn_cnids]
                if nd.limiting_case_of in withdrawn_cnids:
                    nd.limiting_case_of = None
                for dep_k in ("dependency_node_ids", "requested_dependencies"):
                    if isinstance(nd.metadata.get(dep_k), list):
                        nd.metadata[dep_k] = [x for x in nd.metadata[dep_k] if x not in withdrawn_cnids]
                b_wid0 = nd.metadata.get("bound_wormhole_id")
                if b_wid0 is not None and str(b_wid0) in affected_wids:
                    nd.metadata.pop("bound_wormhole_id", None)
                    nd.metadata["withdrawn_wormhole_id"] = str(b_wid0)

            removed_forest_ids = withdrawn_cnids | {f"mid_port:{c_nid}" for c_nid in withdrawn_cnids}
            for fid in sorted(removed_forest_ids):
                out.forest.nodes.pop(fid, None)
                out.forest.node_history.pop(fid, None)
            out.forest.local_implication_edges = [
                rec
                for rec in out.forest.local_implication_edges
                if rec.get("stronger_node_id") not in removed_forest_ids
                and rec.get("weaker_node_id") not in removed_forest_ids
            ]
            out.forest.coarse_graining_edges = [
                rec
                for rec in out.forest.coarse_graining_edges
                if rec.get("fine_node_id") not in removed_forest_ids
                and rec.get("coarse_node_id") not in removed_forest_ids
            ]
            out.forest.horizontal_wormhole_edges = {
                k_wh: rec
                for k_wh, rec in out.forest.horizontal_wormhole_edges.items()
                if k_wh not in affected_wids
                and rec.get("node_a_id") not in removed_forest_ids
                and rec.get("node_b_id") not in removed_forest_ids
                and not any(
                    mn in withdrawn_cnids
                    for mn in ((rec.get("role_and_observation_map") or {}).get("m11_nodes") or ())
                )
            }
        else:
            for wid in sorted(affected_wids):
                if wid in out.wormholes and out.wormholes[wid].epistemic_status != "revoked":
                    out.revoke_wormhole(wid)
            for cid in sorted(withdrawn_cids):
                c_obj = all_c[cid]
                c_nid = nid_map.get(cid, f"concept:{cid}")
                frozen_meta = {**deepcopy(c_obj.metadata), "withdrawn_frozen": True}
                c_frozen = replace(
                    c_obj,
                    lifecycle_state="archived",
                    epistemic_status="archived",
                    metadata=frozen_meta,
                )
                out.register_concept_node(c_frozen, node_id=c_nid)

        dep_progress = True
        while dep_progress:
            dep_progress = False
            for nid in sorted(list(out.nodes.keys())):
                nd = out.nodes[nid]
                if nd.layer_role == "concept" or nd.epistemic_status != "active":
                    continue
                called = set(extract_node_called_concepts(nd))
                bcv_keys = {str(k) for k in (nd.metadata.get("bound_concept_versions") or {}).keys()}
                b_wid = nd.metadata.get("bound_wormhole_id")
                bad_wormhole = bool(
                    (b_wid is not None and (str(b_wid) not in out.wormholes or out._effective_wormhole_status(out.wormholes[str(b_wid)]) == "revoked"))
                    or nd.metadata.get("withdrawn_wormhole_id")
                )
                exec_deps = [
                    *nd.metadata.get("dependency_node_ids", []),
                    *nd.metadata.get("requested_dependencies", []),
                    *out._executable_parent_ids(nd),
                ]
                bad_exec_dep = any(
                    d_id not in out.nodes or out.nodes[d_id].epistemic_status != "active"
                    for d_id in exec_deps
                )
                if (called & withdrawn_cids) or (bcv_keys & withdrawn_cids) or bad_wormhole or bad_exec_dep:
                    out.upsert_node(replace(nd, epistemic_status="deprecated", version=nd.version + 1))
                    for wid, wh in list(out.wormholes.items()):
                        if (wh.source_node_id == nid or wh.target_node_id == nid) and wh.epistemic_status != "revoked":
                            out.revoke_wormhole(wid)
                    dep_progress = True

        out.refresh_reverified_wormholes()
        out.validate_graph_integrity()

        for eid in list(out.obligations.keys()):
            out.explain_obligation(out.obligations[eid].observation, update_ledger=True)
        out.revision_history.append(
            {
                "action": "CloneWithoutConcepts",
                "withdrawn_concepts": sorted(withdrawn_cids),
                "allow_rediscovery": bool(allow_rediscovery),
            }
        )
        return out

    def export_generation_prior(
        self,
        *,
        promote_concepts: bool = True,
        promote_wormholes: bool = False,
    ) -> "GlobalTheoryState":
        """Create a clean next-generation world state carrying only promoted `Global`-tier structure (`G3`/`G4`)."""
        nxt = GlobalTheoryState(next_candidate_seq=self.next_candidate_seq)
        nxt.lineage_id = self.lineage_id
        nxt.generation_index = int(self.generation_index) + 1
        nxt.parent_checkpoint_digest = self.theory_sha256()
        nxt.archived_concept_snapshots = deepcopy(self.archived_concept_snapshots)
        nxt._concept_version_history = deepcopy(self._concept_version_history)
        if promote_concepts:
            active_c = self.active_concept_index()
            for cid in sorted(active_c.keys()):
                c_obj = active_c[cid]
                shared_vals = {
                    pname: float(pval)
                    for pname, pval in c_obj.parameter_values.items()
                    if c_obj.parameter_scopes.get(pname, "shared") == "shared"
                }
                c_prom = replace(
                    c_obj,
                    scope_tier="global",
                    lifecycle_state="active",
                    parameter_values=shared_vals if len(shared_vals) == len(c_obj.parameter_values) else dict(c_obj.parameter_values),
                )
                nxt.register_concept_node(c_prom)
        if promote_wormholes:
            for wid, wh in sorted(self.wormholes.items()):
                if (
                    self._effective_wormhole_status(wh) == "validated"
                    and wh.source_node_id in nxt.nodes
                    and wh.target_node_id in nxt.nodes
                ):
                    nxt.wormholes[wid] = deepcopy(wh)
        return nxt

    def export_generation_checkpoint(
        self,
        policy: Any = None,
        *,
        evidence_ledger_cursor: int = 0,
        cost_ledger_cursor: int = 0,
        decision_config_digest: str = "",
    ) -> dict[str, Any]:
        """Atomically export `S_g = (H_g, pi_g)` bound by lineage, generation, digests, and cursors (`G4`)."""
        for k_hist, v_hist in self._concept_version_history.items():
            self.archived_concept_snapshots.setdefault(k_hist, deepcopy(v_hist))
        theory_dict = self.to_dict()
        t_digest = self.theory_sha256()
        policy_dict: dict[str, Any] | None = None
        p_digest = ""
        p_schema_digest = ""
        if policy is not None:
            policy_dict = policy.to_dict() if hasattr(policy, "to_dict") else deepcopy(policy)
            p_digest = (
                str(policy.policy_digest())
                if hasattr(policy, "policy_digest") and callable(policy.policy_digest)
                else canonical_json_hash(policy_dict, length=64)
            )
            schema_ver = getattr(policy, "schema_version", policy_dict.get("schema_version", "") if isinstance(policy_dict, dict) else "")
            feat_names = list(
                getattr(
                    policy,
                    "feature_names",
                    policy_dict.get("feature_names", ()) if isinstance(policy_dict, dict) else (),
                )
            )
            p_schema_digest = canonical_json_hash({"schema_version": str(schema_ver), "feature_names": feat_names}, length=64)

        payload: dict[str, Any] = {
            "checkpoint_schema": "u3_atomic_generation_state_v1",
            "lineage_id": str(self.lineage_id),
            "generation_index": int(self.generation_index),
            "parent_checkpoint_digest": str(self.parent_checkpoint_digest),
            "theory_digest": t_digest,
            "policy_digest": p_digest,
            "policy_feature_schema_digest": p_schema_digest,
            "evidence_ledger_cursor": int(evidence_ledger_cursor),
            "cost_ledger_cursor": int(cost_ledger_cursor),
            "parameter_gauge_version": PARAMETER_GAUGE_VERSION,
            "decision_config_digest": str(decision_config_digest),
            "theory_state": theory_dict,
            "policy_state": policy_dict,
        }
        payload["checkpoint_sha256"] = canonical_json_hash(payload, length=64)
        return payload

    @classmethod
    def restore_generation_checkpoint(cls, ckpt: dict[str, Any]) -> tuple["GlobalTheoryState", Any]:
        """Atomically restore and fail-closed verify `S_g = (H_g, pi_g)` (`G4`)."""
        if not isinstance(ckpt, dict) or ckpt.get("checkpoint_schema") != "u3_atomic_generation_state_v1":
            raise ValueError("Invalid generation checkpoint schema")
        expected_sha = str(ckpt.get("checkpoint_sha256", ""))
        body = {k: v for k, v in ckpt.items() if k != "checkpoint_sha256"}
        actual_sha = canonical_json_hash(body, length=64)
        if not expected_sha or actual_sha != expected_sha:
            raise ValueError(f"Generation checkpoint SHA-256 mismatch: expected {expected_sha!r}, got {actual_sha!r}")
        if ckpt.get("parameter_gauge_version") != PARAMETER_GAUGE_VERSION:
            raise ValueError(
                f"Unsupported parameter_gauge_version {ckpt.get('parameter_gauge_version')!r} != {PARAMETER_GAUGE_VERSION!r}"
            )
        theory = cls.from_dict(ckpt["theory_state"])
        theory.lineage_id = str(ckpt.get("lineage_id", theory.lineage_id))
        theory.generation_index = int(ckpt.get("generation_index", theory.generation_index))
        theory.parent_checkpoint_digest = str(ckpt.get("parent_checkpoint_digest", theory.parent_checkpoint_digest))
        if theory.theory_sha256() != str(ckpt.get("theory_digest", "")):
            raise ValueError("Generation checkpoint theory_digest mismatch")

        policy_obj: Any = None
        raw_pol = ckpt.get("policy_state")
        if raw_pol is not None:
            from .m12_revision_policy import LearnedRevisionPolicy

            policy_obj = LearnedRevisionPolicy.from_dict(raw_pol)
            actual_p_dig = (
                str(policy_obj.policy_digest())
                if hasattr(policy_obj, "policy_digest") and callable(policy_obj.policy_digest)
                else canonical_json_hash(policy_obj.to_dict(), length=64)
            )
            if actual_p_dig != str(ckpt.get("policy_digest", "")):
                raise ValueError("Generation checkpoint policy_digest mismatch")
            actual_schema_dig = canonical_json_hash(
                {"schema_version": str(policy_obj.schema_version), "feature_names": list(policy_obj.feature_names)},
                length=64,
            )
            if actual_schema_dig != str(ckpt.get("policy_feature_schema_digest", "")):
                raise ValueError("Generation checkpoint policy_feature_schema_digest mismatch")
        elif ckpt.get("policy_digest"):
            raise ValueError("Generation checkpoint missing policy_state for non-empty policy_digest")

        return theory, policy_obj

    # ------------------------------------------------------------------
    # Serialization, Transactions & Atomic Cold-Start Persistence
    # ------------------------------------------------------------------

    def _serialize_forest(self) -> dict[str, Any]:
        return {
            "nodes": _fast_copy_plain(self.forest.nodes),
            "node_history": _fast_copy_plain(self.forest.node_history),
            "local_implication_edges": _fast_copy_plain(self.forest.local_implication_edges),
            "coarse_graining_edges": _fast_copy_plain(self.forest.coarse_graining_edges),
            "horizontal_wormhole_edges": _fast_copy_plain(self.forest.horizontal_wormhole_edges),
            "wormhole_history": _fast_copy_plain(self.forest.wormhole_history),
            "shared_base_subtrees": _fast_copy_plain(self.forest.shared_base_subtrees),
            "shared_base_subtree_history": _fast_copy_plain(self.forest.shared_base_subtree_history),
            "conflict_relations": _fast_copy_plain(self.forest.conflict_relations),
            "raw_episode_archive": _fast_copy_plain(self.forest.raw_episode_archive),
            "questions": _fast_copy_plain(self.forest.questions),
            "artifact_root": self.forest.artifact_root,
            "mutation_epoch": int(self.forest.mutation_epoch),
        }

    @staticmethod
    def _deserialize_forest(data: dict[str, Any]) -> PhilosophicalForest:
        forest = PhilosophicalForest(artifact_root=data.get("artifact_root"))
        forest.nodes = _fast_copy_plain(data.get("nodes") or {})
        forest.node_history = _fast_copy_plain(data.get("node_history") or {})
        forest.local_implication_edges = _fast_copy_plain(data.get("local_implication_edges") or [])
        forest.coarse_graining_edges = _fast_copy_plain(data.get("coarse_graining_edges") or [])
        forest.horizontal_wormhole_edges = _fast_copy_plain(data.get("horizontal_wormhole_edges") or {})
        forest.wormhole_history = _fast_copy_plain(data.get("wormhole_history") or {})
        forest.shared_base_subtrees = _fast_copy_plain(data.get("shared_base_subtrees") or {})
        forest.shared_base_subtree_history = _fast_copy_plain(data.get("shared_base_subtree_history") or {})
        forest.conflict_relations = _fast_copy_plain(data.get("conflict_relations") or [])
        forest.raw_episode_archive = _fast_copy_plain(data.get("raw_episode_archive") or [])
        forest.questions = _fast_copy_plain(data.get("questions") or {})
        forest.mutation_epoch = int(data.get("mutation_epoch", 0))
        return forest

    def _clone_forest_fast(self) -> PhilosophicalForest:
        forest = PhilosophicalForest(artifact_root=self.forest.artifact_root)
        forest.nodes = _fast_copy_plain(self.forest.nodes)
        forest.node_history = _fast_copy_plain(self.forest.node_history)
        forest.local_implication_edges = _fast_copy_plain(self.forest.local_implication_edges)
        forest.coarse_graining_edges = _fast_copy_plain(self.forest.coarse_graining_edges)
        forest.horizontal_wormhole_edges = _fast_copy_plain(self.forest.horizontal_wormhole_edges)
        forest.wormhole_history = _fast_copy_plain(self.forest.wormhole_history)
        forest.shared_base_subtrees = _fast_copy_plain(self.forest.shared_base_subtrees)
        forest.shared_base_subtree_history = _fast_copy_plain(self.forest.shared_base_subtree_history)
        forest.conflict_relations = _fast_copy_plain(self.forest.conflict_relations)
        forest.raw_episode_archive = _fast_copy_plain(self.forest.raw_episode_archive)
        forest.questions = _fast_copy_plain(self.forest.questions)
        forest.mutation_epoch = int(self.forest.mutation_epoch)
        return forest

    def _structure_snapshot(self) -> dict[str, Any]:
        snap: dict[str, Any] = {
            "schema_version": "m11_global_theory_state_v1",
            "theory_version": int(self.theory_version),
            "next_candidate_seq": self.next_candidate_seq,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "node_order": list(self.nodes),
            "certificates": [cert.to_dict() for cert in self.certificates],
            "revision_history": _fast_copy_plain(self.revision_history),
            "forest": self._serialize_forest(),
        }
        if self.wormholes:
            snap["wormholes"] = {wid: wh.to_dict() for wid, wh in self.wormholes.items()}
            snap["wormhole_order"] = list(self.wormholes)
        if self.lineage_id:
            snap["lineage_id"] = str(self.lineage_id)
        if int(self.generation_index) != 0:
            snap["generation_index"] = int(self.generation_index)
        if self.parent_checkpoint_digest:
            snap["parent_checkpoint_digest"] = str(self.parent_checkpoint_digest)
        if self.persistent_epistemic_debt:
            snap["persistent_epistemic_debt"] = _fast_copy_plain(self.persistent_epistemic_debt)
        if self.archived_concept_snapshots:
            snap["archived_concept_snapshots"] = _fast_copy_plain(self.archived_concept_snapshots)
        return snap

    def _snapshot_for_revision(self) -> dict[str, Any]:
        snap = {
            **self._structure_snapshot(),
            "obligations": {eid: obligation.to_dict() for eid, obligation in self.obligations.items()},
            "obligation_order": list(self.obligations),
        }
        if self.active_query_ledger:
            snap["active_query_ledger"] = _fast_copy_plain(self.active_query_ledger)
        return snap

    def to_dict(self) -> dict[str, Any]:
        events = self.verification_receipts.events
        return {
            **self._snapshot_for_revision(),
            "verification_receipts": {
                "events": events,
                "counts": self.verification_receipts.counts(),
                "next_receipt_sequence": len(events) + 1,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GlobalTheoryState":
        forest = cls._deserialize_forest(data.get("forest") or {})
        state = cls(forest=forest, next_candidate_seq=int(data.get("next_candidate_seq", 1)))
        state.theory_version = int(data.get("theory_version", 0))
        nodes = data.get("nodes") or {}
        obligations = data.get("obligations") or {}
        state.nodes = {
            str(nid): _decode_theory_node(nodes[nid])
            for nid in data.get("node_order", nodes)
        }
        raw_wormholes = data.get("wormholes") or {}
        state.wormholes = {
            str(wid): GeneralizedWormhole.from_dict(raw_wormholes[wid])
            for wid in data.get("wormhole_order", raw_wormholes)
        }
        raw_aq_ledger = data.get("active_query_ledger") or {}
        if isinstance(raw_aq_ledger, dict) and raw_aq_ledger:
            state.active_query_ledger = {str(k): deepcopy(v) for k, v in raw_aq_ledger.items()}
        state.obligations = {
            str(eid): ExplanationObligation.from_dict(obligations[eid])
            for eid in data.get("obligation_order", obligations)
        }
        state.certificates = [ConservativeExtensionCert(**deepcopy(c)) for c in (data.get("certificates") or [])]
        state.revision_history = deepcopy(data.get("revision_history") or [])
        state.lineage_id = str(data.get("lineage_id", ""))
        state.generation_index = int(data.get("generation_index", 0))
        state.parent_checkpoint_digest = str(data.get("parent_checkpoint_digest", ""))
        state.persistent_epistemic_debt = deepcopy(data.get("persistent_epistemic_debt") or [])
        state.archived_concept_snapshots = deepcopy(data.get("archived_concept_snapshots") or {})
        for cid, c_obj in state.all_concept_contracts().items():
            state._concept_version_history[f"{cid}@v{c_obj.version}"] = c_obj.to_dict()
        for k_arch, v_arch in state.archived_concept_snapshots.items():
            if isinstance(v_arch, dict):
                ConceptContract.from_dict(v_arch)
            state._concept_version_history.setdefault(str(k_arch), deepcopy(v_arch))
        for evidence_id, saved in obligations.items():
            if "execution_status" not in saved and saved.get("epistemic_status") in {"explained", "reinterpreted"}:
                state.explain_obligation(state.obligations[evidence_id])
        receipts = data.get("verification_receipts")
        if receipts is not None:
            events = deepcopy(receipts["events"])
            # The existing store derives its sequence from the append-only event list.
            if receipts["next_receipt_sequence"] != len(events) + 1 or any(
                event["receipt_id"] != f"m11v_{index}" for index, event in enumerate(events, 1)
            ):
                raise ValueError("Invalid verification receipt sequence")
            state.verification_receipts._events = events
            if state.verification_receipts.counts() != receipts["counts"]:
                raise ValueError("Invalid cumulative verification receipt counts")
        return state

    def snapshot(self) -> dict[str, Any]:
        return self.to_dict()

    def restore(self, snapshot_data: dict[str, Any]) -> None:
        recovered = GlobalTheoryState.from_dict(snapshot_data)
        merged_aq_ledger = {**recovered.active_query_ledger, **deepcopy(self.active_query_ledger)}
        bindings = dict(recovered.obligations)
        for evidence_id, live in self.obligations.items():
            from_snapshot = bindings.get(evidence_id)
            if from_snapshot is None:
                bindings[evidence_id] = _unbound_obligation(live)
                continue
            if from_snapshot.observation_digest != live.observation_digest:
                raise ValueError(f"Conflicting observation for evidence_id {evidence_id!r}")
            bindings[evidence_id] = _keep_first_validation(from_snapshot, live)
            if live.ever_validated and live.first_validated_at is not None:
                bindings[evidence_id].first_validated_at = live.first_validated_at
        self._apply_structure(recovered)
        self.active_query_ledger = merged_aq_ledger
        self.obligations.update(bindings)

    def _restore_structure(self, structure_snapshot: dict[str, Any]) -> None:
        preserved_aq = deepcopy(self.active_query_ledger)
        self._apply_structure(GlobalTheoryState.from_dict(structure_snapshot))
        self.active_query_ledger = preserved_aq

    def _apply_structure(self, recovered: "GlobalTheoryState") -> None:
        vars(self.forest).update(vars(recovered.forest))
        self.nodes = recovered.nodes
        self.wormholes = recovered.wormholes
        self.certificates = recovered.certificates
        self.revision_history = recovered.revision_history
        self.theory_version = recovered.theory_version
        self.next_candidate_seq = recovered.next_candidate_seq
        self.lineage_id = recovered.lineage_id
        self.generation_index = recovered.generation_index
        self.parent_checkpoint_digest = recovered.parent_checkpoint_digest
        self.persistent_epistemic_debt = recovered.persistent_epistemic_debt
        self.archived_concept_snapshots = recovered.archived_concept_snapshots
        self._concept_version_history = recovered._concept_version_history

    def clone(self, *, purpose: str = "revision_candidate") -> "GlobalTheoryState":
        """Clone `GlobalTheoryState` with explicit receipt & query-ledger isolation semantics (`P0-03`).

        - `purpose="revision_candidate"` (default inside `hegel_step` / `RevisionTransaction`): shares
          `verification_receipts` and `active_query_ledger` so rejected candidate work and oracle calls
          are durably accounted on the parent transaction.
        - `purpose="isolated_evaluation"` / `"isolated_branch"`: deep-copies `verification_receipts`,
          `active_query_ledger`, `persistent_epistemic_debt`, and `_concept_version_history` so evaluation
          panels, ablations, and counterfactual probes NEVER mutate the parent state (`HashFull(S_before) == HashFull(S_after)`).
        """
        valid_purposes = {"revision_candidate", "isolated_evaluation", "isolated_branch"}
        if purpose not in valid_purposes:
            raise ValueError(f"Unsupported clone purpose {purpose!r}; expected one of {sorted(valid_purposes)}")
        state = GlobalTheoryState(forest=self._clone_forest_fast(), next_candidate_seq=self.next_candidate_seq)
        state.theory_version = int(self.theory_version)
        state.nodes = {nid: node.fast_clone() for nid, node in self.nodes.items()}
        state.wormholes = {wid: wh.fast_clone() for wid, wh in self.wormholes.items()}
        state.obligations = {eid: ob.fast_clone() for eid, ob in self.obligations.items()}
        state.certificates = [cert.fast_clone() for cert in self.certificates]
        state.revision_history = _fast_copy_plain(self.revision_history)
        state.lineage_id = str(self.lineage_id)
        state.generation_index = int(self.generation_index)
        state.parent_checkpoint_digest = str(self.parent_checkpoint_digest)
        state.persistent_epistemic_debt = _fast_copy_plain(self.persistent_epistemic_debt)
        state.archived_concept_snapshots = _fast_copy_plain(self.archived_concept_snapshots)
        state._concept_version_history = _fast_copy_plain(self._concept_version_history)
        if purpose == "revision_candidate":
            state.verification_receipts = self.verification_receipts
            state.active_query_ledger = self.active_query_ledger
            return state
        state.verification_receipts = VerificationReceiptStore()
        state.verification_receipts._events = _fast_copy_plain(self.verification_receipts._events)
        state.active_query_ledger = _fast_copy_plain(self.active_query_ledger)
        return state

    def full_checkpoint_digest(self, policy: Any = None) -> str:
        """Compute 64-hex SHA-256 over the ENTIRE checkpoint (`to_dict()` + receipts + query ledger + debts + policy)."""
        def _sanitize_for_hash(val: Any) -> Any:
            if isinstance(val, float):
                if math.isnan(val):
                    return {"__nonfinite_float__": "nan"}
                if math.isinf(val):
                    return {"__nonfinite_float__": "+inf" if val > 0 else "-inf"}
                return val
            if isinstance(val, dict):
                return {str(k): _sanitize_for_hash(v) for k, v in val.items()}
            if isinstance(val, (list, tuple)):
                return [_sanitize_for_hash(x) for x in val]
            return val

        pol_dig: str | None = None
        pol_live_state: Any = None
        if policy is not None:
            if hasattr(policy, "compute_weights_sha256") and callable(policy.compute_weights_sha256):
                pol_dig = str(policy.compute_weights_sha256())
            elif hasattr(policy, "policy_digest") and callable(policy.policy_digest):
                pol_dig = str(policy.policy_digest())
            if hasattr(policy, "to_dict") and callable(policy.to_dict):
                raw_pol = policy.to_dict()
                if isinstance(raw_pol, dict):
                    pol_live_state = _sanitize_for_hash(
                        {
                            k: v
                            for k, v in raw_pol.items()
                            if k not in {"weights_sha256", "canonical_weights_sha256"}
                        }
                    )
                else:
                    pol_live_state = _sanitize_for_hash(raw_pol)
                if pol_dig is None:
                    pol_dig = canonical_json_hash(pol_live_state, length=64)
            elif isinstance(policy, dict):
                pol_live_state = _sanitize_for_hash(
                    {
                        k: v
                        for k, v in policy.items()
                        if k not in {"weights_sha256", "canonical_weights_sha256"}
                    }
                )
                if pol_dig is None:
                    pol_dig = canonical_json_hash(pol_live_state, length=64)
        payload = {
            "schema_version": "u3_full_checkpoint_digest_v1",
            "theory_full_state": _sanitize_for_hash(self.to_dict()),
            "concept_version_history": _sanitize_for_hash(self._concept_version_history),
            "policy_digest": pol_dig,
            "policy_live_state": pol_live_state,
        }
        return canonical_json_hash(payload, length=64)

    def transaction(self) -> RevisionTransaction:
        return RevisionTransaction(self)

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically persist the full theory and verification ledger."""
        target = Path(path)
        write_json_checkpoint(target, self.to_dict(), ensure_ascii=False, allow_nan=True)
        return target

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "GlobalTheoryState":
        """Load a persisted `GlobalTheoryState` checkpoint with bit-exact state & prediction recovery."""
        return cls.from_dict(read_json_checkpoint(path))


def collect_public_evidence_delta(
    before_theory: GlobalTheoryState,
    after_theory: GlobalTheoryState,
) -> dict[str, Any]:
    """Extract ordered newly added public observations, active-query ledger entries, and receipt costs (`P0-01`)."""
    for eid_prev, obl_prev in before_theory.obligations.items():
        if eid_prev in after_theory.obligations:
            after_obl = after_theory.obligations[eid_prev]
            if obl_prev.observation.observation_digest() != after_obl.observation.observation_digest():
                raise ValueError(
                    f"Conflicting historical observation digest for evidence_id {eid_prev!r} in collect_public_evidence_delta"
                )
    new_obs: list[WorldObservation] = []
    new_eids: list[str] = []
    for eid_cur, obl_cur in after_theory.obligations.items():
        if eid_cur not in before_theory.obligations:
            new_obs.append(obl_cur.observation)
            new_eids.append(eid_cur)

    new_aq_ledger: dict[str, dict[str, Any]] = {}
    for k_aq, v_aq in after_theory.active_query_ledger.items():
        prev_aq = before_theory.active_query_ledger.get(k_aq)
        if prev_aq is None or prev_aq != v_aq:
            new_aq_ledger[str(k_aq)] = deepcopy(v_aq)

    ev_before_n = len(before_theory.verification_receipts.events)
    ev_after = after_theory.verification_receipts.events
    new_events = deepcopy(ev_after[ev_before_n:]) if len(ev_after) >= ev_before_n else []
    before_counts = before_theory.verification_receipts.counts()
    after_counts = after_theory.verification_receipts.counts()
    delta_counts = {
        k: max(0, int(after_counts.get(k, 0)) - int(before_counts.get(k, 0)))
        for k in sorted(set(before_counts.keys()) | set(after_counts.keys()))
    }
    cost_summary = {
        "delta_evidence_ids": list(new_eids),
        "receipt_delta_counts": delta_counts,
        "active_query_attempts_delta": max(
            0, after_theory.active_query_attempts_used() - before_theory.active_query_attempts_used()
        ),
        "active_query_rows_delta": max(
            0, after_theory.active_query_rows_used() - before_theory.active_query_rows_used()
        ),
    }
    delta_id = canonical_json_hash(
        {
            "before_receipt_count": int(ev_before_n),
            "after_receipt_count": int(len(ev_after)),
            "new_evidence_ids": list(new_eids),
            "new_active_query_keys": sorted(new_aq_ledger.keys()),
            "cost_summary": cost_summary,
        },
        length=64,
    )
    return {
        "delta_id": delta_id,
        "new_observations": new_obs,
        "new_evidence_ids": new_eids,
        "new_active_query_ledger": new_aq_ledger,
        "new_verification_events_count": len(new_events),
        "cost_summary": cost_summary,
    }


def retain_evidence_on_frozen_structure(
    frozen_template: GlobalTheoryState,
    source_with_evidence: GlobalTheoryState,
    *,
    failed_receipts: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    cost_records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    actual_delta: dict[str, Any] | None = None,
) -> GlobalTheoryState:
    """Project all public evidence, active-query ledger records, & refutations onto frozen `00/01` structure (`P0-01`)."""
    out = frozen_template.clone(purpose="isolated_branch")
    delta = actual_delta if actual_delta is not None else collect_public_evidence_delta(out, source_with_evidence)
    out.retain_with_new_evidence(
        failed_receipts=failed_receipts,
        cost_records=cost_records,
        actual_delta=delta,
    )
    return out


def retain_with_new_evidence(
    incumbent_theory: GlobalTheoryState,
    new_observations_or_delta: list[WorldObservation] | tuple[WorldObservation, ...] | dict[str, Any] = (),
    failed_receipts: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    cost_records: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
    *,
    actual_delta: dict[str, Any] | None = None,
    active_query_ledger_updates: dict[str, dict[str, Any]] | None = None,
    clone_first: bool = True,
) -> GlobalTheoryState:
    """Functional wrapper returning an isolated incumbent state updated with `new_observations_or_delta` (`P0-01`)."""
    target = incumbent_theory.clone(purpose="isolated_branch") if clone_first else incumbent_theory
    return target.retain_with_new_evidence(
        new_observations_or_delta,
        failed_receipts=failed_receipts,
        cost_records=cost_records,
        actual_delta=actual_delta,
        active_query_ledger_updates=active_query_ledger_updates,
    )


def compute_delta_r_retro(
    prior_theory: GlobalTheoryState,
    next_theory: GlobalTheoryState,
    evidence_ids: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Compute fixed-denominator retrospective explanation delta `Delta_R_retro = R_explain(next; Omega) - R_explain(prior; Omega)` (`G4`)."""
    ref_ids = (
        list(prior_theory.obligations.keys())
        if evidence_ids is None
        else [str(x) for x in evidence_ids]
    )
    p_prior = prior_theory.fixed_denominator_epistemic_progress(ref_ids)
    p_next = next_theory.fixed_denominator_epistemic_progress(ref_ids)
    delta_exp = float(p_next["R_explain"]) - float(p_prior["R_explain"])
    delta_abs = float(p_next["R_abstain"]) - float(p_prior["R_abstain"])
    prior_exp_set = set(p_prior["explained_ids"])
    next_exp_set = set(p_next["explained_ids"])
    return {
        "Delta_R_retro": delta_exp,
        "delta_r_retro": delta_exp,
        "Delta_R_abstain": delta_abs,
        "prior_R_explain": float(p_prior["R_explain"]),
        "next_R_explain": float(p_next["R_explain"]),
        "prior_R_abstain": float(p_prior["R_abstain"]),
        "next_R_abstain": float(p_next["R_abstain"]),
        "newly_explained_ids": [eid for eid in p_next["reference_evidence_ids"] if eid in (next_exp_set - prior_exp_set)],
        "regressed_ids": [eid for eid in p_next["reference_evidence_ids"] if eid in (prior_exp_set - next_exp_set)],
        "reference_evidence_ids": list(p_next["reference_evidence_ids"]),
    }
