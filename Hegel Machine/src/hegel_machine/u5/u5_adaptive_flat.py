"""Strong Equal-Power Adaptive Flat Archive Engine for Hegel Machine U5 (`u5_adaptive_flat.py`).

Implements `U5_FROZEN_SPEC_v2` Section 1 & P0-02 (`AdaptiveFlat_WithPrior` & `AdaptiveFlat_NoPrior`):
  - Full-strength pooled, scoped, cached, prior-rejecting adaptive flat archive modeled directly
    on `U4MemoryArchiveState`'s full capabilities, upgraded with U5's shared Kraft prefix codec,
    exact Huber CDF bin likelihood, decode-based quantized execution `theta_tilde`, Laplace
    Empirical-Bayes shrinkage `rho_C`, isolated `PriorHeritageRegistry`, and `u5_shared_proposer`.
  - Receives the EXACT SAME typed executable `PriorHeritagePackage` (templates + relation hints)
    as `U5TreeEngine`, with zero artificial crippling.
  - Strictly honors empty-prior identity (`AdaptiveFlat_WithPrior(empty) == AdaptiveFlat_NoPrior`
    bit-for-bit), internal holdout assessment (`R2-P1-03`), and certified closure sample floors
    (`n_target >= max(k_free + 2, 4)`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
import hashlib
import json
import math
import time
from typing import Any

import numpy as np

from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation

from .u5_benchmark_worlds import U5PublicProbeInput
from .u5_manifest import (
    CERTIFIED_CLOSURE_MIN_BASE,
    DATA_BIN_WIDTH,
    DEFAULT_U5_BUDGET,
    GRAMMAR_MAX_EXPANDED_PARAMS,
    GUARD_GRID_STEP,
    HUBER_DELTA,
    NOISE_SCALE_TO_TOL_RATIO,
    PARAM_DEFAULT_BOX,
    PARAM_GRID_STEP,
    PriorHeritagePackage,
    REGIONAL_MEDIAN_TOL_MULT,
    REGIONAL_MIN_POINTS,
    RHO_GRID,
    U5BudgetConfig,
    U5ResourceLedger,
)
from .u5_shared_proposer import (
    CandidateProposalIR,
    ProposerResult,
    U5ProposerProtocolError,
    assessment_split_indices,
    ast_to_expression,
    build_canonical_active_model_ir,
    canonical_scope_guard_clauses,
    collect_ast_params,
    combine_additive_terms,
    decompose_additive_terms,
    deterministic_assessment_split,
    evaluate_grammar_ast,
    evaluate_scope_guard_clauses,
    expand_macro_ast,
    expression_to_grammar_ast,
    fit_and_score_proposal_candidate,
    make_binary,
    make_macro_call,
    make_param,
    make_unary,
    make_var,
    normalize_ast_tuple,
    normalize_prior_package,
    predict_decoded_domain,
    predict_decoded_domain_with_masks,
    propose,
    quantize_guard_threshold,
    rank_domain_features_equivariant,
    scope_guard_digest,
    substitute_ast_vars,
    validate_public_prefix_zero_leakage,
)

_MAX_FLAT_ARCHIVE_LEN: int = 48


# =====================================================================
# 1. Core Module Integration Bridges (`u5_coding_and_eb` & `u5_prior_quarantine`)
# =====================================================================
from .u5_coding_and_eb import (
    EmpiricalBayesRhoResult,
    canonical_tick_value,
    decode_model_state,
    encode_model_state,
    estimate_posterior_prec_sqrt,
    huber_bin_nll_bits,
    model_code_length_bits,
    quantize_and_decode_params,
    regional_coherence_check,
    select_empirical_bayes_rho,
)
from .u5_prior_quarantine import (
    AssessmentReceipt,
    PriorHeritageRegistry,
    PriorInstanceKey,
    compute_evidence_receipt_sha256,
    compute_scope_guard_digest,
)


def create_isolated_prior_registry(prior_pkg: PriorHeritagePackage | None) -> PriorHeritageRegistry:
    return PriorHeritageRegistry(prior_pkg=prior_pkg)


def _clauses_to_quarantine_guards(
    clauses: Sequence[Mapping[str, Any]] | None,
    feature_names: Sequence[str] = (),
    role_map: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    return canonical_scope_guard_clauses(clauses, feature_names, role_map)


def registry_retired_templates_for_domain(
    registry: PriorHeritageRegistry | None,
    domain: str,
) -> tuple[tuple[str, int], ...]:
    if registry is None:
        return ()
    g_dig = compute_scope_guard_digest(None)
    retired: list[tuple[str, int]] = []
    for tpl in registry.list_templates():
        key = PriorInstanceKey(
            template_id=tpl.template_id,
            version=int(tpl.version),
            scope_guard_digest=g_dig,
            domain_id=str(domain),
        )
        if registry.is_retired(key):
            retired.append((tpl.template_id, tpl.version))
    return tuple(sorted(set(retired)))


def registry_revoked_relations(registry: PriorHeritageRegistry | None) -> tuple[str, ...]:
    if registry is None:
        return ()
    return tuple(
        sorted(
            rel.relation_id
            for rel in registry.list_relations()
            if registry.is_relation_revoked(rel.relation_id)
        )
    )


def branch_prior_key(
    branch: Mapping[str, Any], domain: str, feature_names: Sequence[str]
) -> PriorInstanceKey | None:
    template_id = branch.get("template_id")
    if template_id is None:
        return None
    guards = _clauses_to_quarantine_guards(branch.get("scope_guard"), feature_names, branch.get("role_map"))
    return PriorInstanceKey(
        str(template_id), int(branch.get("template_version") or 1),
        compute_scope_guard_digest(guards), domain,
    )


def branch_execution_digest(branch: Mapping[str, Any]) -> str:
    execution = {
        key: branch.get(key) for key in ("feature_names", "role_map", "expanded_ast", "params", "scope_guard")
    }
    return hashlib.sha256(json.dumps(execution, sort_keys=True, default=str).encode()).hexdigest()


def robust_residual_scale(residuals: np.ndarray) -> float:
    """Outlier-resistant residual scale: exact L2 RMSE for n < 4, upper-trimmed RMSE for n >= 4.

    Drops `max(1, floor(0.2 * n))` largest absolute residuals (1 row = 25% at n=4, ~20% for larger n).
    """
    r = np.asarray(residuals, dtype=float).reshape(-1)
    if r.size == 0 or not np.all(np.isfinite(r)):
        return float("inf")
    if r.size < 4:
        return float(np.sqrt(np.mean(r ** 2)))
    abs_sorted = np.sort(np.abs(r))
    trim = max(1, int(math.floor(0.2 * r.size)))
    keep = max(2, r.size - trim)
    return float(np.sqrt(np.mean(abs_sorted[:keep] ** 2)))


def evaluate_candidate_robust_train_error(
    x_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: Sequence[str],
    expanded_ast: tuple[Any, ...],
    params: Mapping[str, float],
    ledger: U5ResourceLedger | None = None,
) -> float:
    """Evaluate a candidate AST on aligned `(x_train, y_train)` under `robust_residual_scale` and meter the eval."""
    if len(x_train) == 0 or len(y_train) != len(x_train):
        return float("inf")
    if ledger is not None:
        ledger.auxiliary_eval_count += 1
    env = {name: x_train[:, idx] for idx, name in enumerate(feature_names)}
    y_pred = evaluate_grammar_ast(expanded_ast, env, params, n_rows=len(x_train))
    return robust_residual_scale(y_train - y_pred)


def prior_branch_has_authority(
    registry: PriorHeritageRegistry, branch: Mapping[str, Any], domain: str, *, closure: bool = False
) -> bool:
    if branch.get("permission_state") == "trial_grounded" or branch.get("target_authority") is False:
        return False
    key = branch_prior_key(branch, domain, branch["feature_names"])
    if key is None:
        return True
    if branch.get("prior_execution_sha256") != branch_execution_digest(branch):
        return False
    return registry.has_verified_receipt_authority(
        key, branch["params"], branch.get("prior_receipt_sha256"), closure=closure
    )


def _verified_transfer_source(
    registry: PriorHeritageRegistry, branch: Mapping[str, Any], key: PriorInstanceKey,
    target_ids: frozenset[str], *, require_same_template: bool = True,
) -> frozenset[str] | None:
    """Validate a distinct, provenance-disjoint source without borrowing its receipt."""
    donor_key = branch.get("donor_prior_key")
    donor_receipt = branch.get("donor_receipt_sha256")
    if (
        not isinstance(donor_key, PriorInstanceKey)
        or donor_key.domain_id == key.domain_id
        or registry.is_retired(key)
        or (require_same_template and (donor_key.template_id, donor_key.version) != (key.template_id, key.version))
        or not donor_has_authority(
            registry, donor_key.template_id, donor_key, False, donor_receipt,
            template_version=donor_key.version,
        )
    ):
        return None
    provenance = donor_provenance_ids(registry, donor_key, branch.get("donor_provenance_ids"), donor_receipt)
    return None if provenance & target_ids else provenance


def prior_trial_candidate_eligible(
    registry: PriorHeritageRegistry, branch: Mapping[str, Any], domain: str,
    target_ids: frozenset[str], n_target: int, k_free: int,
) -> bool:
    key = branch_prior_key(branch, domain, branch["feature_names"])
    return bool(
        key is not None
        and max(int(branch.get("k_free", k_free)) + 2, CERTIFIED_CLOSURE_MIN_BASE)
        <= n_target < DEFAULT_U5_BUDGET.assessment_min_batch_rows
        and _verified_transfer_source(registry, branch, key, target_ids) is not None
    )


def prior_branch_can_predict(
    registry: PriorHeritageRegistry, branch: Mapping[str, Any], domain: str,
    target_evidence_ids: Iterable[str],
) -> bool:
    if prior_branch_has_authority(registry, branch, domain):
        return True
    if (
        branch.get("permission_state") != "trial_grounded"
        or branch.get("target_authority") is not False
        or branch.get("certified_closure", False) is not False
        or branch.get("prior_receipt_sha256") is not None
        or branch.get("prior_execution_sha256") != branch_execution_digest(branch)
    ):
        return False
    key = branch_prior_key(branch, domain, branch["feature_names"])
    if key is None:
        return False
    record = registry.get_instance(key)
    provenance = _verified_transfer_source(registry, branch, key, frozenset(target_evidence_ids))
    return bool(
        record is not None and record.s_c == "trial_grounded" and record.a_c == 0
        and record.assessment_receipt is None
        and record.frozen_params_decoded == branch["params"]
        and provenance is not None and provenance <= record.source_provenance_ids
    )


def observation_provenance_ids(observations: Iterable[WorldObservation]) -> frozenset[str]:
    return frozenset(
        str(e) for obs in observations
        for e in (obs.evidence_id, *(obs.observable_context.get("row_evidence_ids") or ()))
    )


def registry_record_promotion(
    registry: PriorHeritageRegistry | None,
    *,
    template_id: str,
    guard_digest: str,
    domain: str,
    evidence_ids: Sequence[str] | frozenset[str],
    frozen_params: Mapping[str, float],
    assessed_n: int,
    assessment_rmse: float,
    tolerance: float,
    rho_value: float = 0.0,
    template_version: int = 1,
    n_target: int | None = None,
    k_free: int = 0,
    provenance_ids: frozenset[str] | None = None,
    posterior_mean: Sequence[float] | None = None,
    posterior_prec_sqrt: np.ndarray | None = None,
) -> bool:
    if registry is None:
        return False
    key = PriorInstanceKey(template_id, template_version, guard_digest, domain)
    if registry.is_retired(key):
        return False
    rho = float(rho_value) if float(rho_value) in RHO_GRID else 0.0
    registry.ground_trial(
        template_id=template_id,
        version=template_version,
        scope_guard_digest=guard_digest,
        domain_id=domain,
        frozen_params_decoded=dict(frozen_params),
        source_provenance_ids=evidence_ids if provenance_ids is None else provenance_ids,
        posterior_mean=posterior_mean,
        posterior_prec_sqrt=posterior_prec_sqrt,
        rho_c=rho,
    )
    receipt = AssessmentReceipt.for_assessment(
        key, evidence_ids=evidence_ids, frozen_params_decoded=dict(frozen_params),
        assessed_n=assessed_n, assessment_rmse=assessment_rmse, tolerance=tolerance,
        n_target=assessed_n if n_target is None else n_target, k_free=k_free,
    )
    registry.promote_to_verified(key, receipt, rho_c=rho)
    return registry.has_incumbent_authority(key)


def registry_record_retirement(
    registry: PriorHeritageRegistry | None,
    *,
    template_id: str,
    guard_digest: str,
    domain: str,
    evidence_ids: Sequence[str] | frozenset[str],
    params: Mapping[str, float],
    reason: str,
    template_version: int = 1,
    scope_guards: Sequence[dict[str, Any]] | None = None,
) -> None:
    if registry is None:
        return
    key = PriorInstanceKey(template_id, template_version, guard_digest, domain)
    rcpt_sha = compute_evidence_receipt_sha256(
        evidence_ids,
        {str(k): float(v) for k, v in params.items()},
        {"retired_reason": reason},
    )
    registry.retire_instance(key, reason, rcpt_sha, scope_guards=scope_guards)


def _infer_high_field_retirement_guard(prev_x: np.ndarray, cur_x: np.ndarray) -> list[dict[str, Any]] | None:
    """Find a public grid-aligned tail containing new observations and no previous observations."""
    if not len(prev_x) or not len(cur_x):
        return None
    choices = []
    for feature_idx in range(cur_x.shape[1]):
        for sign, op in ((1, ">"), (-1, "<")):
            old, new = sign * prev_x[:, feature_idx], sign * cur_x[:, feature_idx]
            edge = float(np.max(old))
            tick = round(edge / GUARD_GRID_STEP)
            if canonical_tick_value(tick, GUARD_GRID_STEP) < edge:
                tick += 1
            outward = canonical_tick_value(tick, GUARD_GRID_STEP)
            tail = new[new > outward]
            if not len(tail):
                continue
            nearest = float(np.min(tail))
            midpoint = canonical_tick_value(round((edge + nearest) / (2 * GUARD_GRID_STEP)), GUARD_GRID_STEP)
            threshold = midpoint if outward <= midpoint < nearest else outward
            span = max(float(np.max(new)) - min(float(np.min(old)), float(np.min(new))), GUARD_GRID_STEP)
            score = (len(tail), (nearest - edge) / span, (float(np.median(tail)) - edge) / span)
            signed_threshold = sign * threshold if threshold else 0.0
            choices.append((score, {"feature_idx": feature_idx, "op": op, "threshold": signed_threshold}))
    if not choices:
        return None
    best = max(score for score, _ in choices)
    winners = [guard for score, guard in choices if score == best]
    # A column-index tiebreak would change the retirement under a coordinate permutation.
    return winners if len(winners) == 1 else None


def _retire_falsified_priors(
    registry: PriorHeritageRegistry,
    candidates: Sequence[CandidateProposalIR],
    verified_domains: set[tuple[str, int, str]],
    previous_observations: Sequence[WorldObservation],
    obs: WorldObservation,
    x_batch: np.ndarray,
    evidence_ids: frozenset[str],
    initial_failure_reason: str,
    y_batch: np.ndarray | None = None,
    ledger: U5ResourceLedger | None = None,
) -> None:
    failed = [pc for pc in candidates
              if pc.proposal_source == "prior_template" and pc.template_id and pc.train_rmse > 2.5 * obs.tolerance]
    if not failed:
        return
    prior_rows = [o.x_rows for o in previous_observations if o.feature_names == obs.feature_names and len(o.x_rows)]
    prev_x = np.vstack(prior_rows) if prior_rows else None
    y_cur = (
        np.asarray(y_batch, dtype=float).reshape(-1)
        if y_batch is not None
        else np.asarray(obs.y_values, dtype=float).reshape(-1)
    )
    env_batch = {name: x_batch[:, idx] for idx, name in enumerate(obs.feature_names)} if len(x_batch) else {}
    for pc in failed:
        if len(x_batch) and len(y_cur) == len(x_batch):
            if ledger is not None:
                ledger.auxiliary_eval_count += 1
            y_pc = evaluate_grammar_ast(pc.expanded_ast, env_batch, pc.fitted_params, n_rows=len(x_batch))
            if robust_residual_scale(y_cur - y_pc) <= 2.5 * obs.tolerance:
                continue
        else:
            y_pc = None
        if (pc.template_id, pc.template_version or 1, obs.domain) in verified_domains:
            if prev_x is None or y_pc is None:
                continue
            fail_mask = (~np.isfinite(y_pc)) | (np.abs(y_pc - y_cur) > 2.5 * obs.tolerance)
            if int(fail_mask.sum()) < 2:
                continue
            high_guard = _infer_high_field_retirement_guard(prev_x, x_batch[fail_mask])
            if high_guard is None:
                continue
            guards = high_guard
            reason = "high_field_scope_exceeded_low_field_preserved"
        elif not pc.relation_id:
            guards = _clauses_to_quarantine_guards(pc.scope_guard, obs.feature_names, pc.role_map)
            reason = initial_failure_reason
        else:
            continue
        registry_record_retirement(
            registry, template_id=pc.template_id, template_version=pc.template_version or 1,
            guard_digest=compute_scope_guard_digest(guards), scope_guards=guards, domain=obs.domain,
            evidence_ids=evidence_ids, params=pc.fitted_params, reason=reason,
        )


def donor_has_authority(
    registry: PriorHeritageRegistry, template_id: str | None,
    key: PriorInstanceKey | None, verified_non_prior: bool, receipt_sha256: str | None = None,
    *, template_version: int | None = None,
) -> bool:
    """Admit established learned non-priors, or require the exact prior donor receipt."""
    if template_id is None:
        return verified_non_prior
    if key is None or (key.template_id, key.version) != (template_id, template_version or 1):
        return False
    return registry.has_verified_donor_receipt_authority(key, receipt_sha256)


def donor_provenance_ids(
    registry: PriorHeritageRegistry,
    key: PriorInstanceKey | None,
    stored_ids: Iterable[str] | None,
    receipt_sha256: str | None = None,
) -> frozenset[str]:
    return frozenset(str(e) for e in (stored_ids or ())) | registry.get_verified_receipt_provenance(key, receipt_sha256)


def donor_relations_for_domain(
    registry: PriorHeritageRegistry, domain: str, *, include_revoked: bool = False
) -> dict[str, str]:
    relations: dict[str, str] = {}
    for relation in registry.list_relations():
        if relation.target_domain_hint != domain:
            continue
        if not include_revoked and registry.is_relation_revoked(relation.relation_id):
            continue
        for template_id in (relation.source_template_id, relation.target_template_id):
            if template_id is not None:
                relations[template_id] = relation.relation_id
    return relations


def candidate_evals_available(ledger: U5ResourceLedger, budget: U5BudgetConfig, count: int = 1) -> bool:
    return ledger.candidate_eval_count + count <= budget.max_candidate_evals_per_event


def record_zero_work_reuse(ledger: U5ResourceLedger) -> None:
    ledger.no_external_proposal_events += 1
    ledger.no_symbolic_search_events += 1
    ledger.no_numerical_refit_events += 1
    ledger.no_active_query_events += 1


def budget_fallback(
    domain: str, ledger: U5ResourceLedger, has_incumbent: bool, rmse: float = math.inf,
    invoked_proposer: bool = False, used_active_query: bool = False, *, exhausted: bool = True,
    search_truncated: bool = False, unvisited_skeleton_count: int = 0,
) -> dict[str, Any]:
    if not invoked_proposer:
        ledger.no_external_proposal_events += 1
    ledger.no_symbolic_search_events += 1
    if ledger.solve_count == 0:
        ledger.no_numerical_refit_events += 1
    if not used_active_query:
        ledger.no_active_query_events += 1
    return {
        "domain": domain, "action": "incumbent_keep" if has_incumbent else "abstain",
        "rmse": rmse if has_incumbent and math.isfinite(rmse) else None, "budget_exhausted": bool(exhausted),
        "search_truncated_by_budget": bool(search_truncated),
        "unvisited_skeleton_count": int(unvisited_skeleton_count),
    }


def domain_wire_index(domain: str, order: Mapping[str, int]) -> int:
    return order[domain] if domain in order else max(order.values(), default=-1) + 1


def decode_wire_state(
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None
) -> dict[str, Any]:
    return decode_model_state(encode_model_state(ir, prior_pkg), prior_pkg)


def wire_domain_execution(
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None, domain_index: int, x_mat: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    return predict_decoded_domain_with_masks(decode_wire_state(ir, prior_pkg), domain_index, x_mat, prior_pkg)


def wire_domain_prediction(
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None, domain_index: int, x_mat: np.ndarray
) -> np.ndarray:
    return wire_domain_execution(ir, prior_pkg, domain_index, x_mat)[0]


def predict_active_wire(
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None, domain_index: int,
    feature_names: Sequence[str], x_rows: Any, certified_closure: bool,
) -> dict[str, Any]:
    result = {"status": "engine_contract_error", "predictions": None, "certified_closure": False}
    try:
        x_mat = np.asarray(x_rows, dtype=float)
        if x_mat.ndim == 1:
            x_mat = x_mat.reshape(-1, len(feature_names))
        if x_mat.ndim != 2 or x_mat.shape[1] != len(feature_names) or not np.all(np.isfinite(x_mat)):
            return {**result, "error_message": "Invalid input coordinate matrix"}
        y_pred = wire_domain_prediction(ir, prior_pkg, domain_index, x_mat)
        if np.isnan(y_pred).any():
            return {**result, "status": "abstained", "error_message": "OUT_OF_SCOPE"}
        if not np.all(np.isfinite(y_pred)):
            return {**result, "error_message": "Non-finite prediction"}
        return {"status": "valid", "predictions": y_pred, "certified_closure": certified_closure, "error_message": ""}
    except Exception as exc:  # noqa: BLE001
        return {**result, "error_message": str(exc)}


def score_wire_candidate(
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None, domain_index: int,
    x_mat: np.ndarray, y_vec: np.ndarray, s_o: float,
) -> tuple[float, float, float, float]:
    prediction = wire_domain_prediction(ir, prior_pkg, domain_index, x_mat)
    if not np.all(np.isfinite(prediction)):
        return (float("inf"),) * 4
    m_bits = compute_exact_model_bits(ir, prior_pkg)
    d_bits = compute_exact_data_nll_bits(y_vec, prediction, s_o)
    rmse = float(np.sqrt(np.mean((prediction - y_vec) ** 2)))
    return m_bits + d_bits, m_bits, d_bits, rmse


def scoped_branch_masks(
    branches: Sequence[Mapping[str, Any]], x_mat: np.ndarray,
) -> list[np.ndarray]:
    assigned = np.zeros(len(x_mat), dtype=bool)
    masks = []
    for branch in reversed(branches):
        mask = ~assigned & evaluate_scope_guard_clauses(
            branch.get("scope_guard"), branch["feature_names"], x_mat, branch.get("role_map")
        )
        assigned |= mask
        masks.append(mask)
    return list(reversed(masks))


def _exact_guard_clauses(
    guards: Sequence[Mapping[str, Any]] | None,
) -> tuple[tuple[int, str, float], ...]:
    """Exact unrounded IEEE-754 guard clause tuples for wire-vs-encoded equality checks."""
    return tuple(
        sorted(
            (int(g["feature_idx"]), str(g["op"]), float(g["threshold"]))
            for g in (guards or ())
        )
    )


def _decoded_branch_frozen_params(
    branch: Mapping[str, Any],
    enc_binding: Mapping[str, Any],
    dec_binding: Mapping[str, Any],
    ir: Mapping[str, Any],
    decoded_ir: Mapping[str, Any],
    key: PriorInstanceKey,
) -> dict[str, float] | None:
    """Recover exact wire-decoded frozen parameters and reject encode/decode parameter divergence."""
    enc_kind = str(enc_binding.get("kind", "direct"))
    dec_kind = str(dec_binding.get("kind", "direct"))
    if dec_kind != enc_kind:
        return None
    authored = {str(k): float(v) for k, v in (branch.get("params") or {}).items()}
    if dec_kind == "direct":
        if enc_binding.get("source") == "prior" and dec_binding.get("source") != "prior":
            return None
        if dec_binding.get("source") == "prior":
            if (
                dec_binding.get("template_id") != key.template_id
                or int(dec_binding.get("template_version", -1)) != key.version
            ):
                return None
        p_names = tuple(branch.get("expanded_param_names") or authored.keys())
        dec_vals = dec_binding.get("params") or ()
        if len(dec_vals) != len(p_names):
            return None
        decoded_params = {str(name): float(val) for name, val in zip(p_names, dec_vals)}
        if decoded_params != authored:
            return None
        return decoded_params

    enc_shared_id = enc_binding.get("shared_id")
    enc_op = next((s for s in ir.get("shared_defs", ()) if s.get("id") == enc_shared_id), None)
    dec_shared_idx = int(dec_binding.get("shared_index", -1))
    dec_shared_defs = decoded_ir.get("shared_defs", ())
    if enc_op is None or not (0 <= dec_shared_idx < len(dec_shared_defs)):
        return None
    dec_op = dec_shared_defs[dec_shared_idx]
    if enc_op.get("source") == "prior" and dec_op.get("source") != "prior":
        return None
    if dec_op.get("source") == "prior":
        if (
            dec_op.get("template_id") != key.template_id
            or int(dec_op.get("template_version", -1)) != key.version
        ):
            return None
    enc_shared = [float(v) for v in enc_op.get("params", ())]
    for i, val in enc_binding.get("shared_param_overrides", ()):
        if not (0 <= int(i) < len(enc_shared)):
            return None
        enc_shared[int(i)] = float(val)
    dec_shared = [float(v) for v in dec_op.get("params", ())]
    for i, val in dec_binding.get("shared_param_overrides", ()):
        if not (0 <= int(i) < len(dec_shared)):
            return None
        dec_shared[int(i)] = float(val)
    if enc_shared != dec_shared:
        return None
    if dec_binding.get("gauge_kind") != enc_binding.get("gauge_kind"):
        return None
    enc_gauge = tuple(float(v) for v in (enc_binding.get("gauge_params") or ()))
    dec_gauge = tuple(float(v) for v in (dec_binding.get("gauge_params") or ()))
    if enc_gauge != dec_gauge:
        return None
    enc_local = tuple(float(v) for v in (enc_binding.get("local_params") or ()))
    dec_local = tuple(float(v) for v in (dec_binding.get("local_params") or ()))
    if enc_local != dec_local:
        return None
    residual = branch.get("local_residual_ast")
    residual_names = collect_ast_params(residual) if residual is not None else ()
    gauge_names = ("loc_s", "loc_a", "loc_c") if dec_gauge else ()
    ordered_names = tuple(branch.get("expanded_param_names") or authored.keys())
    shared_names = tuple(
        name for name in ordered_names if name not in gauge_names and name not in residual_names
    )
    if len(shared_names) != len(dec_shared) or len(residual_names) != len(dec_local):
        return None
    decoded_params: dict[str, float] = {}
    for name, val in zip(shared_names, dec_shared):
        decoded_params[str(name)] = float(val)
    for name, val in zip(gauge_names, dec_gauge):
        if name in authored:
            decoded_params[str(name)] = float(val)
    for name, val in zip(residual_names, dec_local):
        decoded_params[str(name)] = float(val)
    if decoded_params != authored:
        return None
    return decoded_params


def authorize_prior_candidate(
    registry: PriorHeritageRegistry, domain: str, branches: Sequence[dict[str, Any]],
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None, domain_index: int,
    assessment_x: np.ndarray, assessment_y: np.ndarray, target_x: np.ndarray,
    evidence_ids: Sequence[str], target_provenance: frozenset[str], tolerance: float,
    ledger: U5ResourceLedger, budget: U5BudgetConfig, k_free: int, *, allow_trial: bool = True,
) -> bool:
    for branch in branches:
        if branch.get("template_id") is None:
            branch.setdefault("permission_state", "learned_non_prior")
            branch.setdefault("target_authority", True)
    pending = [
        (idx, branch, key) for idx, branch in enumerate(branches)
        if (key := branch_prior_key(branch, domain, branch["feature_names"])) is not None
        and not prior_branch_has_authority(registry, branch, domain)
    ]
    if not pending:
        return True
    if any(registry.is_retired(key) for _, _, key in pending):
        return False
    all_target_ids = target_provenance | frozenset(str(e) for e in evidence_ids)
    provenance_by_index: dict[int, frozenset[str]] = {}
    for idx, branch, key in pending:
        donor_ids = frozenset(branch.get("donor_provenance_ids") or ())
        if donor_ids & all_target_ids:
            return False
        if branch.get("donor_prior_key") is not None or branch.get("donor_receipt_sha256") is not None:
            verified_ids = _verified_transfer_source(
                registry, branch, key, all_target_ids, require_same_template=len(assessment_y) < 2,
            )
            if verified_ids is None:
                return False
            provenance_by_index[idx] = verified_ids
    trial = len(assessment_y) < 2
    if trial:
        if not allow_trial or not all(
            prior_trial_candidate_eligible(registry, branch, domain, all_target_ids, len(target_x), k_free)
            for _, branch, _ in pending
        ):
            return False
    else:
        if ledger.verify_count >= budget.max_verifies_per_event:
            return False
        ledger.verify_count += 1
    decoded_ir = decode_wire_state(ir, prior_pkg)
    enc_bindings = [b for b in ir["domain_bindings"] if int(b["domain_index"]) == domain_index]
    dom_bindings = [b for b in decoded_ir["domain_bindings"] if b["domain_index"] == domain_index]
    if not trial:
        y_assess, assessed_masks = predict_decoded_domain_with_masks(decoded_ir, domain_index, assessment_x, prior_pkg)
    ledger.auxiliary_eval_count += 1
    _, support_masks = predict_decoded_domain_with_masks(decoded_ir, domain_index, target_x, prior_pkg)
    if (
        len(enc_bindings) != len(branches)
        or len(dom_bindings) != len(branches)
        or (not trial and len(assessed_masks) != len(branches))
        or len(support_masks) != len(branches)
    ):
        return False
    if any(
        _exact_guard_clauses(eb.get("guards")) != _exact_guard_clauses(db.get("guards"))
        for eb, db in zip(enc_bindings, dom_bindings)
    ):
        return False
    receipts = []
    trial_records = []
    for idx, branch, key in pending:
        if compute_scope_guard_digest(dom_bindings[idx]["guards"]) != key.scope_guard_digest:
            return False
        decoded_params = _decoded_branch_frozen_params(
            branch, enc_bindings[idx], dom_bindings[idx], ir, decoded_ir, key
        )
        if decoded_params is None:
            return False
        if trial:
            if int(support_masks[idx].sum()) < max(int(branch.get("k_free", k_free)) + 2, CERTIFIED_CLOSURE_MIN_BASE):
                return False
            trial_records.append((branch, key, decoded_params, provenance_by_index[idx]))
            continue
        mask = assessed_masks[idx]
        n_assessed = int(mask.sum())
        if n_assessed < 2 or not np.all(np.isfinite(y_assess[mask])):
            return False
        rmse = robust_residual_scale(y_assess[mask] - assessment_y[mask])
        if not math.isfinite(rmse) or rmse > 1.35 * tolerance:
            return False
        if len(evidence_ids) == len(mask):
            branch_ev_ids = tuple(str(ev_id) for ev_id, active in zip(evidence_ids, mask) if bool(active))
        else:
            branch_ev_ids = tuple(str(ev_id) for ev_id in evidence_ids)
        receipts.append((idx, branch, key, decoded_params, branch_ev_ids, n_assessed, rmse))
    for branch, key, decoded_params, donor_ids in trial_records:
        provenance = donor_ids | all_target_ids | frozenset(branch.get("source_provenance_ids") or ())
        rho = float(branch.get("rho_value") or 0.0)
        registry.ground_trial(
            template_id=key.template_id, version=key.version, scope_guard_digest=key.scope_guard_digest,
            domain_id=domain, frozen_params_decoded=decoded_params, source_provenance_ids=provenance,
            rho_c=rho if rho in RHO_GRID else 0.0,
        )
        branch.update(
            permission_state="trial_grounded", target_authority=False, certified_closure=False,
            prior_receipt_sha256=None, prior_execution_sha256=branch_execution_digest(branch),
            donor_provenance_ids=donor_ids, source_provenance_ids=provenance,
        )
    if trial:
        return all(prior_branch_can_predict(registry, branch, domain, all_target_ids) for branch in branches)
    for idx, branch, key, decoded_params, branch_ev_ids, n_assessed, rmse in receipts:
        donor_ids = provenance_by_index.get(idx, frozenset())
        provenance = all_target_ids | donor_ids | frozenset(branch.get("source_provenance_ids") or ())
        registry_record_promotion(
            registry, template_id=key.template_id, template_version=key.version,
            guard_digest=key.scope_guard_digest, domain=domain,
            evidence_ids=branch_ev_ids, frozen_params=decoded_params,
            assessed_n=n_assessed, assessment_rmse=rmse, tolerance=tolerance,
            n_target=int(support_masks[idx].sum()), k_free=int(branch.get("k_free", k_free)),
            provenance_ids=provenance,
            posterior_mean=branch.get("posterior_mean"),
            posterior_prec_sqrt=branch.get("posterior_prec_sqrt"),
            rho_value=float(branch.get("rho_value") or 0.0),
        )
        receipt = registry.get_instance(key).assessment_receipt
        branch.update(permission_state="verified_active", target_authority=True, source_provenance_ids=provenance)
        branch["prior_receipt_sha256"] = receipt.evidence_receipt_sha256
        branch["prior_execution_sha256"] = branch_execution_digest(branch)
    return all(prior_branch_has_authority(registry, branch, domain) for branch in branches)


def assessment_evidence_ids(
    observation: WorldObservation,
    train_observation: WorldObservation,
    *,
    min_batch_rows: int = DEFAULT_U5_BUDGET.assessment_min_batch_rows,
    holdout_frac: float = DEFAULT_U5_BUDGET.assessment_holdout_frac,
) -> tuple[str, ...]:
    """Return exact positional held-out row IDs matching `deterministic_assessment_split`."""
    _ = train_observation
    _, assess_idx = assessment_split_indices(
        len(observation.x_rows), min_batch_rows=min_batch_rows, holdout_frac=holdout_frac,
    )
    if not assess_idx:
        return ()
    source_rows = tuple(str(r) for r in (observation.observable_context.get("row_evidence_ids") or ()))
    counts: dict[str, int] = {}
    for rid in source_rows:
        counts[rid] = counts.get(rid, 0) + 1
    used_ids: set[str] = set(source_rows)
    batch_tag = f"batch_{observation.domain}_s{observation.step_index}"
    out: list[str] = []
    for i in assess_idx:
        if i < len(source_rows) and counts.get(source_rows[i], 0) == 1:
            out.append(source_rows[i])
        else:
            cand = f"{batch_tag}#row_{i}"
            nonce = 1
            while cand in used_ids:
                cand = f"{batch_tag}#row_{i}_{nonce}"
                nonce += 1
            used_ids.add(cand)
            out.append(cand)
    return tuple(out)


def closure_authorized(
    registry: PriorHeritageRegistry, domain: str, branches: Sequence[Mapping[str, Any]],
    ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None, domain_index: int,
    x_target: np.ndarray, *, established_non_prior: bool, k_free: int = 0,
    ledger: U5ResourceLedger | None = None,
) -> bool:
    decoded_ir = decode_wire_state(ir, prior_pkg)
    enc_bindings = [b for b in ir["domain_bindings"] if int(b["domain_index"]) == domain_index]
    dom_bindings = [b for b in decoded_ir["domain_bindings"] if b["domain_index"] == domain_index]
    if ledger is not None:
        ledger.auxiliary_eval_count += 1
    _, support_masks = predict_decoded_domain_with_masks(decoded_ir, domain_index, x_target, prior_pkg)
    if (
        len(enc_bindings) != len(branches)
        or len(dom_bindings) != len(branches)
        or len(support_masks) != len(branches)
    ):
        return False
    if any(
        _exact_guard_clauses(eb.get("guards")) != _exact_guard_clauses(db.get("guards"))
        for eb, db in zip(enc_bindings, dom_bindings)
    ):
        return False
    for idx, (branch, mask) in enumerate(zip(branches, support_masks)):
        if int(mask.sum()) < max(int(branch.get("k_free", k_free)) + 2, CERTIFIED_CLOSURE_MIN_BASE):
            return False
        key = branch_prior_key(branch, domain, branch["feature_names"])
        if key is not None:
            if compute_scope_guard_digest(dom_bindings[idx]["guards"]) != key.scope_guard_digest:
                return False
            if _decoded_branch_frozen_params(branch, enc_bindings[idx], dom_bindings[idx], ir, decoded_ir, key) is None:
                return False
            if not prior_branch_has_authority(registry, branch, domain, closure=True):
                return False
        elif not established_non_prior:
            return False
    return True


def resolve_shared_residual(
    candidate: CandidateProposalIR, shared_id: str | None,
) -> tuple[str | None, tuple[Any, ...] | None]:
    """Recover the additive local residual from the shared macro's actual fragment."""
    if shared_id is None or candidate.proposal_source != "residual_extension":
        return shared_id, None
    donor_call_found = False
    residual_terms = []
    for term in decompose_additive_terms(candidate.fragment_ast):
        if term[0] == "mul":
            left, right = term[1:]
            if left == make_param("loc_a") and right[:2] == ("call", shared_id):
                donor_call_found = True
                continue
        if term != make_param("loc_c"):
            residual_terms.append(term)
    if not donor_call_found:
        return None, None
    return shared_id, combine_additive_terms(residual_terms) if residual_terms else None


def registry_revoke_relation(
    registry: PriorHeritageRegistry | None,
    relation_id: str,
    evidence_ids: Sequence[str] | frozenset[str],
    reason: str = "empirical_falsification",
) -> None:
    if registry is None or registry.get_relation_record(relation_id) is None:
        return
    if registry.is_relation_revoked(relation_id):
        return
    rcpt_sha = compute_evidence_receipt_sha256(evidence_ids, {}, {"revoked_relation": relation_id, "reason": reason})
    registry.revoke_relation(relation_id, reason, rcpt_sha)


def compute_exact_model_bits(canonical_ir: dict[str, Any], prior_pkg: PriorHeritagePackage | None) -> float:
    return float(model_code_length_bits(canonical_ir, prior_pkg))


def compute_exact_data_nll_bits(y_obs: np.ndarray, y_pred: np.ndarray, s_o: float) -> float:
    return float(huber_bin_nll_bits(y_obs, y_pred, s_o, delta=HUBER_DELTA, bin_width=DATA_BIN_WIDTH))


def quantize_decoded_params(
    params: Mapping[str, float],
    bounds: Mapping[str, tuple[float, float]],
) -> dict[str, float]:
    res = quantize_and_decode_params(dict(params), dict(bounds), step=PARAM_GRID_STEP)
    assert isinstance(res, dict)
    return {str(k): float(v) for k, v in res.items()}


def check_regional_coherence_equivariant(
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    residuals: np.ndarray,
    fnames: Sequence[str],
    tol: float,
) -> dict[str, Any]:
    """Run `regional_coherence_check` on canonically ordered columns so tie-breaks are equivariant."""
    if x_mat.shape[0] < REGIONAL_MIN_POINTS:
        return {"triggered": False}
    ranked_cols = rank_domain_features_equivariant(x_mat, y_vec, fnames)
    x_canon = np.column_stack([x_mat[:, col_idx] for col_idx, _ in ranked_cols])
    res = regional_coherence_check(x_canon, residuals, tol)
    if not res.triggered or res.best_feature is None or res.best_op is None or res.best_threshold_decoded is None:
        return {"triggered": False}
    orig_col_idx, orig_fname = ranked_cols[int(res.best_feature)]
    return {
        "triggered": True,
        "col_idx": int(orig_col_idx),
        "field": str(orig_fname),
        "op": str(res.best_op),
        "threshold": float(res.best_threshold_decoded),
        "median_abs_resid": float(res.best_median_abs_resid),
        "count": int(res.best_count),
    }


def run_eb_rho_selection_full(
    *,
    eval_fn: Any,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    s_o: float,
    param_names: Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    init_params: Mapping[str, float],
    prior_mean: Mapping[str, float] | Sequence[float] | np.ndarray,
    prior_prec_sqrt: np.ndarray,
    source_provenance_ids: frozenset[str],
    target_evidence_ids: frozenset[str],
    ledger: U5ResourceLedger,
    budget: U5BudgetConfig,
) -> EmpiricalBayesRhoResult:
    p_names = tuple(str(p) for p in param_names)
    if isinstance(prior_mean, Mapping):
        pm_seq: Sequence[float] | np.ndarray = [float(prior_mean[p]) for p in p_names]
    else:
        pm_seq = prior_mean
    return select_empirical_bayes_rho(
        eval_fn,
        x_mat,
        y_vec,
        s_o,
        p_names,
        dict(bounds),
        pm_seq,
        prior_prec_sqrt,
        source_provenance_ids,
        target_evidence_ids,
        ledger,
        budget=budget,
        init_params=dict(init_params),
    )


def run_eb_rho_selection(**kwargs: Any) -> tuple[float, dict[str, float], str | None]:
    """Retain the existing three-value caller and replay seam."""
    result = run_eb_rho_selection_full(**kwargs)
    return float(result.selected_rho), dict(result.params_decoded) if result.fit_success else {}, result.fallback_reason


_DEFAULT_EB_SELECTOR = run_eb_rho_selection


def estimate_conditional_robust_source_prec_sqrt(
    eval_fn: Any,
    x_mat: np.ndarray,
    y_vec: np.ndarray,
    params: Mapping[str, float],
    param_names: Sequence[str],
    bounds: Mapping[str, tuple[float, float]],
    s_o: float,
    *,
    ledger: U5ResourceLedger | None = None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Robust posterior precision in shape coordinates with local gauges held fixed."""
    return estimate_posterior_prec_sqrt(
        eval_fn, x_mat, y_vec, s_o, param_names, dict(bounds), dict(params), ledger=ledger,
    )


def precision_metadata(kind: str, matrix: np.ndarray | None, diag: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "precision_kind": kind,
        "precision_valid": matrix is not None and bool(diag.get("valid")),
        "precision_fallback_reason": diag.get("reason"),
    }


def run_eb_candidate_precision(
    selector: Any, **kwargs: Any,
) -> tuple[float, dict[str, float], str | None, np.ndarray | None, dict[str, Any]]:
    """Reuse EB's joint curvature, or honor a legacy three-value test selector."""
    if selector is _DEFAULT_EB_SELECTOR:
        result = run_eb_rho_selection_full(**kwargs)
        matrix = result.posterior_prec_sqrt
        selected = result.diagnostics.get(result.selected_rho, {})
        diag = selected.get("posterior_precision", selected)
        fields = precision_metadata("eb_joint_robust_posterior", matrix, diag)
        if matrix is None and fields["precision_fallback_reason"] is None:
            fields["precision_fallback_reason"] = result.fallback_reason
        fields["eb_laplace_valid"] = result.laplace_valid
        fields["eb_fallback_reason"] = result.fallback_reason
        params = dict(result.params_decoded) if result.fit_success else {}
        return float(result.selected_rho), params, result.fallback_reason, matrix, fields

    rho, params, reason = selector(**kwargs)
    matrix, diag = (None, {"valid": False, "reason": reason})
    if params:
        matrix, diag = estimate_conditional_robust_source_prec_sqrt(
            kwargs["eval_fn"], kwargs["x_mat"], kwargs["y_vec"], params, kwargs["param_names"],
            kwargs["bounds"], kwargs["s_o"], ledger=kwargs["ledger"],
        )
    fields = precision_metadata("conditional_robust_posterior", matrix, diag)
    fields["eb_fallback_reason"] = reason
    return rho, params, reason, matrix, fields


# =====================================================================
# 2. Strong Equal-Power Adaptive Flat Archive Engine
# =====================================================================
class AdaptiveFlatEngine:
    """Pooled, scoped, cached, prior-rejecting adaptive flat archive (`P0-02` decisive control)."""

    def __init__(
        self,
        *,
        arm: str = "AdaptiveFlat_WithPrior",
        prior_pkg: PriorHeritagePackage | None = None,
        budget: U5BudgetConfig = DEFAULT_U5_BUDGET,
        eval_mode: str = "mode_b_online_search",
        oracle: Any = None,
    ) -> None:
        if arm not in {"AdaptiveFlat_WithPrior", "AdaptiveFlat_NoPrior"}:
            raise ValueError(f"Unsupported AdaptiveFlatEngine arm: {arm!r}")
        self.arm: str = str(arm)
        # Empty-prior normalization guarantees AdaptiveFlat_WithPrior(empty) == AdaptiveFlat_NoPrior bit-for-bit!
        self.effective_prior_pkg: PriorHeritagePackage | None = (
            None if arm == "AdaptiveFlat_NoPrior" else normalize_prior_package(prior_pkg)
        )
        self.budget: U5BudgetConfig = budget
        self.eval_mode: str = str(eval_mode)
        self.oracle: Any = oracle

        # Active flat tables — completely separate from isolated PriorHeritageRegistry!
        self.shared_models: dict[str, dict[str, Any]] = {}
        self.domain_models: dict[str, dict[str, Any]] = {}
        self.archived_models: list[dict[str, Any]] = []
        self.prior_registry: Any = create_isolated_prior_registry(self.effective_prior_pkg)

        # Matched evidence retention & domain-order equivariant counters
        self.public_history: list[WorldObservation] = []
        self.train_history: list[WorldObservation] = []
        self.domain_observations: dict[str, list[WorldObservation]] = {}
        self.domain_train_observations: dict[str, list[WorldObservation]] = {}
        self.domain_first_seen_order: dict[str, int] = {}
        self.verified_template_domains: set[tuple[str, int, str]] = set()
        self.abstained_domains: set[str] = set()
        self._shared_mint_counter: int = 0
        self.version: int = 0

        self.ledger: U5ResourceLedger = U5ResourceLedger()
        self.event_ledgers: list[U5ResourceLedger] = []

    def active_shared_ids(self) -> tuple[str, ...]:
        """Return active grounded shared model IDs (quarantined priors NEVER appear here!)."""
        return tuple(sorted(self.shared_models.keys()))

    def active_domains(self) -> tuple[str, ...]:
        """Return domains with active grounded models (quarantined priors NEVER appear here!)."""
        return tuple(sorted(self.domain_models.keys()))

    def to_canonical_model_ir(self) -> dict[str, Any]:
        return build_canonical_active_model_ir(
            self.shared_models,
            self.domain_models,
            domain_order_map=self.domain_first_seen_order,
            prior_pkg=self.effective_prior_pkg,
        )

    def current_code_length_bits(self) -> float:
        return compute_exact_model_bits(self.to_canonical_model_ir(), self.effective_prior_pkg)

    def state_digest(self) -> str:
        det_ledger = {k: v for k, v in self.ledger.to_dict().items() if k not in {"cpu_ms", "wall_ms_total"}}
        payload = {
            "canonical_ir": self.to_canonical_model_ir(),
            "archived_count": len(self.archived_models),
            "abstained_domains": sorted(self.abstained_domains),
            "version": int(self.version),
            "ledger": det_ledger,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _ordered_shared_ids(self) -> list[str]:
        return [
            sid
            for sid, _ in sorted(
                self.shared_models.items(),
                key=lambda item: (-int(item[1].get("mint_seq", 0)), item[0]),
            )
        ]

    def _shared_defs_ast_map(self) -> dict[str, tuple[tuple[str, ...], tuple[Any, ...]]]:
        return {
            sid: (tuple(s["input_roles"]), s["body_ast"])
            for sid, s in self.shared_models.items()
        }

    def predict_domain_detailed(
        self,
        domain: str,
        feature_names: Sequence[str],
        x_rows: Any,
    ) -> dict[str, Any]:
        """Execute decoded quantized predictor `theta_tilde` on `domain` (`R2-P1-01`)."""
        dom = str(domain)
        if dom in self.abstained_domains:
            return {
                "status": "abstained",
                "predictions": None,
                "certified_closure": False,
                "error_message": "ABSTAINED",
            }
        if dom not in self.domain_models:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        f_names = tuple(str(f) for f in feature_names)
        entry = self.domain_models[dom]
        if tuple(entry["feature_names"]) != f_names:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        branches = entry.get("branches") or [entry]
        target_ids = observation_provenance_ids(self.domain_observations.get(dom, ()))
        if not all(prior_branch_can_predict(self.prior_registry, branch, dom, target_ids) for branch in branches):
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        cert = bool(entry.get("certified_closure")) and all(
            prior_branch_has_authority(self.prior_registry, branch, dom, closure=True) for branch in branches
        )
        return predict_active_wire(
            self.to_canonical_model_ir(), self.effective_prior_pkg, self.domain_first_seen_order.get(dom, 0),
            f_names, x_rows, cert,
        )

    def predict_probe(self, probe: EvaluationProbe) -> dict[str, Any]:
        """Read-only prediction on a sealed `EvaluationProbe` (zero state mutation!)."""
        return self.predict_domain_detailed(probe.domain, probe.feature_names, probe.x_rows)

    def predict_public_probe(self, probe: U5PublicProbeInput) -> dict[str, Any]:
        if not isinstance(probe, U5PublicProbeInput) or hasattr(probe, "y_clean"):
            raise TypeError("Probe prediction requires a U5PublicProbeInput")
        fnames = ("x0", "x1", "x2")
        if str(probe.domain_id) in self.domain_models:
            fnames = tuple(self.domain_models[str(probe.domain_id)]["feature_names"])
        return self.predict_domain_detailed(probe.domain_id, fnames, probe.x_probe)

    def _candidate_model_ir(
        self, dom: str, branch_dict: dict[str, Any],
        shared_override: tuple[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        temp_shared = dict(self.shared_models)
        if shared_override is not None:
            temp_shared[shared_override[0]] = shared_override[1]
        temp_domains = dict(self.domain_models)
        temp_domains[dom] = branch_dict
        return build_canonical_active_model_ir(
            temp_shared, temp_domains,
            domain_order_map={**self.domain_first_seen_order, dom: domain_wire_index(dom, self.domain_first_seen_order)},
            prior_pkg=self.effective_prior_pkg,
        )

    def _candidate_prediction(
        self, dom: str, branch: dict[str, Any], x_mat: np.ndarray, shared_override=None, *,
        ledger: U5ResourceLedger, for_residuals: bool = False,
    ) -> np.ndarray:
        if for_residuals:
            ledger.auxiliary_eval_count += 1
        else:
            ledger.candidate_eval_count += 1
        return wire_domain_prediction(
            self._candidate_model_ir(dom, branch, shared_override), self.effective_prior_pkg,
            domain_wire_index(dom, self.domain_first_seen_order), x_mat,
        )

    def _score_candidate_full_mdl(
        self, dom: str, branch_dict: dict[str, Any], x_train: np.ndarray, y_train: np.ndarray, s_o: float,
        ledger: U5ResourceLedger, *, shared_override: tuple[str, dict[str, Any]] | None = None,
    ) -> tuple[float, float, float, float]:
        if not candidate_evals_available(ledger, self.budget):
            return (math.inf,) * 4
        ledger.candidate_eval_count += 1
        return score_wire_candidate(
            self._candidate_model_ir(dom, branch_dict, shared_override), self.effective_prior_pkg,
            domain_wire_index(dom, self.domain_first_seen_order), x_train, y_train, s_o,
        )

    def _try_archived_domain_reuse(
        self, dom: str, fnames: tuple[str, ...], x_batch: np.ndarray, y_batch: np.ndarray,
        tolerance: float, ledger: U5ResourceLedger,
        *,
        x_support: np.ndarray | None = None,
    ) -> dict[str, Any] | None:
        """Validate a previously authorized archived domain strictly on arriving training rows."""
        if not len(y_batch):
            return None
        for archived in reversed(self.archived_models):
            if ledger.verify_count >= self.budget.max_verifies_per_event or not candidate_evals_available(ledger, self.budget):
                break
            if archived.get("kind") != "domain" or archived.get("domain") != dom or tuple(archived["feature_names"]) != fnames:
                continue
            trial = {key: deepcopy(value) for key, value in archived.items() if key != "kind"}
            branches = trial.get("branches") or [trial]
            if not all(prior_branch_has_authority(self.prior_registry, branch, dom) for branch in branches):
                continue
            ledger.retrieval_count += 1
            ledger.verify_count += 1
            y_pred = self._candidate_prediction(dom, trial, x_batch, ledger=ledger)
            rmse = float(np.sqrt(np.mean((y_pred - y_batch) ** 2)))
            if not math.isfinite(rmse) or rmse > tolerance:
                continue
            if check_regional_coherence_equivariant(x_batch, y_batch, y_batch - y_pred, fnames, tolerance).get("triggered"):
                continue
            support_x = x_batch if x_support is None else x_support
            original = self.domain_models.get(dom)
            if original is not None:
                self.archived_models = [
                    *self.archived_models, {"kind": "domain", **deepcopy(original)}
                ][-_MAX_FLAT_ARCHIVE_LEN:]
            trial["version"] = int((original or {}).get("version", 0)) + 1
            trial["certified_closure"] = closure_authorized(
                self.prior_registry, dom, branches,
                self._candidate_model_ir(dom, trial), self.effective_prior_pkg,
                domain_wire_index(dom, self.domain_first_seen_order),
                support_x, established_non_prior=True, ledger=ledger,
            )
            for branch in branches:
                branch["certified_closure"] = trial["certified_closure"]
            self.domain_models[dom] = trial
            self.version += 1
            record_zero_work_reuse(ledger)
            return {
                "domain": dom, "action": "archived_reemergence_reuse", "rmse": rmse,
                "certified_closure": trial["certified_closure"],
            }
        return None

    def _try_shared_and_archived_transfer(
        self,
        dom: str,
        fnames: tuple[str, ...],
        x_train: np.ndarray,
        y_train: np.ndarray,
        tol: float,
        s_o: float,
        target_ev_ids: frozenset[str],
        ev_ledger: U5ResourceLedger,
        *,
        exhaustion_flag: list[bool] | None = None,
    ) -> list[dict[str, Any]]:
        """Pool/transfer from active `shared_models` and flat `archived_models` using Laplace EB `rho_C`."""
        n_rows = int(y_train.shape[0])
        n_cols = len(fnames)
        ranked_cols = rank_domain_features_equivariant(x_train, y_train, fnames)
        results: list[dict[str, Any]] = []

        rel_for_dom = donor_relations_for_domain(self.prior_registry, dom)

        # 1. Active shared models (newest/upgraded first; EB shrinkage rho_C over RHO_GRID + affine gauge)
        for sid in self._ordered_shared_ids():
            if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget, 2):
                break
            s_entry = self.shared_models[sid]
            if not donor_has_authority(
                self.prior_registry, s_entry.get("template_id"), s_entry.get("prior_key"),
                bool(s_entry.get("verified_non_prior")), s_entry.get("prior_receipt_sha256"),
                template_version=s_entry.get("template_version"),
            ):
                continue
            source_ids = donor_provenance_ids(
                self.prior_registry, s_entry.get("prior_key"),
                s_entry.get("provenance_evidence_ids"), s_entry.get("prior_receipt_sha256"),
            )
            if source_ids & target_ev_ids:
                continue
            matched_rel_id = rel_for_dom.get(s_entry.get("template_id"))
            s_roles = tuple(s_entry["input_roles"])
            if len(s_roles) > n_cols and n_cols > 1:
                continue
            rmap = {s_roles[i]: ranked_cols[min(i, n_cols - 1)][1] for i in range(len(s_roles))}
            sh_pnames = tuple(s_entry["param_names"])
            sh_pvals = dict(s_entry["params"])
            sh_bounds = dict(s_entry["param_bounds"])
            s_defs = {sid: (s_roles, s_entry["body_ast"])}
            call_args = [
                make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(s_roles[0])))
                if i == 0
                else make_var(s_roles[i])
                for i in range(len(s_roles))
            ]
            wrap_slot_ast = make_binary(
                "add",
                make_binary("mul", make_param("loc_a"), make_macro_call(sid, *call_args)),
                make_param("loc_c"),
            )
            var_sub = {slot: make_var(fname) for slot, fname in rmap.items()}
            dom_frag = substitute_ast_vars(wrap_slot_ast, var_sub)
            exp_ast = expand_macro_ast(dom_frag, s_defs)

            # 1a. Frozen shared shape + 2-DOF (loc_s=1) or 3-DOF gauge fit
            for gauge_mode, loc_free, frz_extra in (
                ("frozen_2dof", ("loc_a", "loc_c"), {"loc_s": 1.0}),
                ("frozen_3dof", ("loc_s", "loc_a", "loc_c"), {}),
            ):
                if gauge_mode == "frozen_3dof" and n_rows < 4:
                    continue
                if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget, 2):
                    break
                cand_g = CandidateProposalIR(
                    candidate_id=f"flat_{gauge_mode}_{sid}",
                    proposal_source="shared_concept",
                    domain=dom,
                    feature_names=fnames,
                    role_map=rmap,
                    fragment_ast=dom_frag,
                    expanded_ast=exp_ast,
                    expression=ast_to_expression(dom_frag),
                    expanded_expression=ast_to_expression(exp_ast),
                    shared_id=sid,
                    template_id=s_entry.get("template_id"),
                    template_version=s_entry.get("template_version"),
                    relation_id=matched_rel_id,
                    shared_param_names=sh_pnames,
                    new_param_names=loc_free,
                    expanded_param_names=(*sh_pnames, "loc_s", "loc_a", "loc_c"),
                    param_bounds={**sh_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                    param_init={**sh_pvals, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0},
                    frozen_params={**sh_pvals, **frz_extra},
                    additive_term_count=2,
                    max_term_depth=3,
                )
                fitted_g = fit_and_score_proposal_candidate(
                    cand_g,
                    x_train,
                    y_train,
                    tol,
                    budget=self.budget,
                    ledger=ev_ledger,
                    is_refit=True,
                    exhaustion_flag=exhaustion_flag,
                )
                if fitted_g is not None:
                    br_g = {
                        "feature_names": fnames,
                        "role_map": rmap,
                        "fragment_ast": dom_frag,
                        "expanded_ast": exp_ast,
                        "expression": fitted_g.expression,
                        "expanded_expression": fitted_g.expanded_expression,
                        "shared_id": sid,
                        "template_id": s_entry.get("template_id"),
                        "template_version": s_entry.get("template_version"),
                        "relation_id": matched_rel_id,
                        "source_provenance_ids": source_ids,
                        "donor_provenance_ids": source_ids,
                        "donor_prior_key": s_entry.get("prior_key"),
                        "donor_receipt_sha256": s_entry.get("prior_receipt_sha256"),
                        "posterior_mean": tuple(s_entry["prior_mean"][p] for p in sh_pnames),
                        "posterior_prec_sqrt": s_entry.get("prior_precision_sqrt"),
                        "precision_kind": s_entry.get("precision_kind"),
                        "precision_valid": s_entry.get("precision_valid", False),
                        "precision_fallback_reason": s_entry.get("precision_fallback_reason"),
                        "local_param_names": loc_free,
                        "expanded_param_names": fitted_g.expanded_param_names,
                        "params": fitted_g.fitted_params,
                        "param_bounds": fitted_g.param_bounds,
                        "rho_value": 1.0,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b, rmse = self._score_candidate_full_mdl(dom, br_g, x_train, y_train, s_o, ev_ledger)
                    results.append(
                        {
                            "branch": br_g,
                            "rmse": rmse,
                            "total_bits": j_tot,
                            "model_bits": m_b,
                            "data_bits": d_b,
                            "used_symbolic_search": False,
                            "k_free": len(loc_free),
                            "shared_override": None,
                        }
                    )

            # 1b. Empirical-Bayes partial pooling over RHO_GRID when grounded source precision exists
            if (
                s_entry.get("prior_precision_sqrt") is not None
                and n_rows >= 6
                and candidate_evals_available(ev_ledger, self.budget)
                and ev_ledger.solve_count + len(RHO_GRID) <= self.budget.max_solves_per_event
                and len(sh_pnames) + 2 <= GRAMMAR_MAX_EXPANDED_PARAMS
            ):
                eb_pnames = (*sh_pnames, "loc_a", "loc_c")
                eb_bounds = {**sh_bounds, "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)}
                eb_init = {**sh_pvals, "loc_a": 1.0, "loc_c": 0.0}
                d_tot = len(eb_pnames)
                d_sh = len(sh_pnames)
                p_mean_full = {**{p: float(s_entry["prior_mean"][p]) for p in sh_pnames}, "loc_a": 1.0, "loc_c": 0.0}
                r_full = np.zeros((d_tot, d_tot), dtype=float)
                r_src = np.asarray(s_entry["prior_precision_sqrt"], dtype=float)
                r_full[:d_sh, :d_sh] = r_src

                def _eb_eval(x_in: np.ndarray, p_map: Mapping[str, float]) -> np.ndarray:
                    env_in = {fn: x_in[:, idx] for idx, fn in enumerate(fnames)}
                    merged = {**p_map, "loc_s": 1.0}
                    return evaluate_grammar_ast(exp_ast, env_in, merged, n_rows=int(x_in.shape[0]))

                rho_sel, q_eb_params, eb_reason, r_eb, eb_fields = run_eb_candidate_precision(
                    run_eb_rho_selection,
                    eval_fn=_eb_eval,
                    x_mat=x_train,
                    y_vec=y_train,
                    s_o=s_o,
                    param_names=eb_pnames,
                    bounds=eb_bounds,
                    init_params=eb_init,
                    prior_mean=p_mean_full,
                    prior_prec_sqrt=r_full,
                    source_provenance_ids=source_ids,
                    target_evidence_ids=target_ev_ids,
                    ledger=ev_ledger,
                    budget=self.budget,
                )
                if not q_eb_params:
                    if exhaustion_flag is not None and isinstance(eb_reason, str) and "budget" in eb_reason:
                        exhaustion_flag.append(True)
                    continue
                q_eb_full = {
                    **q_eb_params,
                    "loc_s": quantize_decoded_params({"loc_s": 1.0}, {"loc_s": (0.35, 2.5)})["loc_s"],
                }
                br_eb = {
                    "feature_names": fnames,
                    "role_map": rmap,
                    "fragment_ast": dom_frag,
                    "expanded_ast": exp_ast,
                    "expression": ast_to_expression(dom_frag),
                    "expanded_expression": ast_to_expression(exp_ast),
                    "shared_id": None,  # domain carries its own shrunk parameter vector
                    "template_id": s_entry.get("template_id"),
                    "template_version": s_entry.get("template_version"),
                    "relation_id": matched_rel_id,
                    "source_provenance_ids": source_ids,
                    "donor_provenance_ids": source_ids,
                    "donor_prior_key": s_entry.get("prior_key"),
                    "donor_receipt_sha256": s_entry.get("prior_receipt_sha256"),
                    "posterior_mean": tuple(q_eb_full[p] for p in eb_pnames),
                    "posterior_prec_sqrt": r_eb,
                    **eb_fields,
                    "local_param_names": eb_pnames,
                    "expanded_param_names": (*eb_pnames, "loc_s"),
                    "params": q_eb_full,
                    "param_bounds": {**eb_bounds, "loc_s": (0.35, 2.5)},
                    "rho_value": rho_sel,
                    "scope_guard": (),
                }
                j_tot, m_b, d_b, rmse_eb = self._score_candidate_full_mdl(dom, br_eb, x_train, y_train, s_o, ev_ledger)
                results.append(
                    {
                        "branch": br_eb,
                        "rmse": rmse_eb,
                        "total_bits": j_tot,
                        "model_bits": m_b,
                        "data_bits": d_b,
                        "used_symbolic_search": False,
                        "k_free": len(eb_pnames),
                        "shared_override": None,
                    }
                )

        # 2. Archived shared/domain models (flat FIFO retrieval on re-emerging episodes)
        for arch_idx, arch in enumerate(reversed(self.archived_models)):
            if (
                ev_ledger.solve_count >= self.budget.max_solves_per_event
                or not candidate_evals_available(ev_ledger, self.budget, 2)
                or arch_idx >= 4
            ):
                break
            if arch.get("kind") == "shared":
                if not donor_has_authority(
                    self.prior_registry, arch.get("template_id"), arch.get("prior_key"),
                    bool(arch.get("verified_non_prior")), arch.get("prior_receipt_sha256"),
                    template_version=arch.get("template_version"),
                ):
                    continue
                source_ids = donor_provenance_ids(
                    self.prior_registry, arch.get("prior_key"),
                    arch.get("provenance_evidence_ids"), arch.get("prior_receipt_sha256"),
                )
                if source_ids & target_ev_ids:
                    continue
                ev_ledger.retrieval_count += 1
                a_roles = tuple(arch.get("input_roles") or ("v0", "v1"))
                if len(a_roles) > n_cols and n_cols > 1:
                    continue
                rmap_a = {a_roles[i]: ranked_cols[min(i, n_cols - 1)][1] for i in range(len(a_roles))}
                a_pnames = tuple(arch.get("param_names") or ())
                a_pvals = dict(arch.get("params") or {})
                a_bounds = dict(arch.get("param_bounds") or {})
                a_id = f"arch_sh_{arch_idx}"
                s_defs_a = {a_id: (a_roles, arch["body_ast"])}
                wrap_a = make_binary(
                    "add",
                    make_binary(
                        "mul",
                        make_param("loc_a"),
                        make_macro_call(
                            a_id,
                            make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(a_roles[0]))),
                            *(make_var(r) for r in a_roles[1:]),
                        ),
                    ),
                    make_param("loc_c"),
                )
                dom_frag_a = substitute_ast_vars(wrap_a, {slot: make_var(fn) for slot, fn in rmap_a.items()})
                exp_ast_a = expand_macro_ast(dom_frag_a, s_defs_a)
                loc_free_a = ("loc_a", "loc_c") if n_rows <= 4 else ("loc_s", "loc_a", "loc_c")
                frz_a = {**a_pvals, **({"loc_s": 1.0} if n_rows <= 4 else {})}
                cand_a = CandidateProposalIR(
                    candidate_id=f"flat_arch_retr_{arch_idx}",
                    proposal_source="shared_concept",
                    domain=dom,
                    feature_names=fnames,
                    role_map=rmap_a,
                    fragment_ast=exp_ast_a,
                    expanded_ast=exp_ast_a,
                    expression=ast_to_expression(exp_ast_a),
                    expanded_expression=ast_to_expression(exp_ast_a),
                    shared_id=None,
                    template_id=arch.get("template_id"),
                    template_version=arch.get("template_version"),
                    relation_id=rel_for_dom.get(arch.get("template_id")),
                    shared_param_names=a_pnames,
                    new_param_names=loc_free_a,
                    expanded_param_names=(*a_pnames, "loc_s", "loc_a", "loc_c"),
                    param_bounds={**a_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                    param_init={**a_pvals, "loc_s": 1.0, "loc_a": 1.0, "loc_c": 0.0},
                    frozen_params=frz_a,
                    additive_term_count=min(5, len(a_pnames) + 1),
                    max_term_depth=4,
                )
                fitted_a = fit_and_score_proposal_candidate(
                    cand_a,
                    x_train,
                    y_train,
                    tol,
                    budget=self.budget,
                    ledger=ev_ledger,
                    is_refit=True,
                    exhaustion_flag=exhaustion_flag,
                )
                if fitted_a is not None:
                    br_a = {
                        "feature_names": fnames,
                        "role_map": rmap_a,
                        "fragment_ast": exp_ast_a,
                        "expanded_ast": exp_ast_a,
                        "expression": fitted_a.expanded_expression,
                        "expanded_expression": fitted_a.expanded_expression,
                        "shared_id": None,
                        "template_id": arch.get("template_id"),
                        "template_version": arch.get("template_version"),
                        "relation_id": rel_for_dom.get(arch.get("template_id")),
                        "source_provenance_ids": source_ids,
                        "donor_provenance_ids": source_ids,
                        "donor_prior_key": arch.get("prior_key"),
                        "donor_receipt_sha256": arch.get("prior_receipt_sha256"),
                        "local_param_names": (*a_pnames, *loc_free_a),
                        "expanded_param_names": fitted_a.expanded_param_names,
                        "params": fitted_a.fitted_params,
                        "param_bounds": fitted_a.param_bounds,
                        "rho_value": None,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b, rmse = self._score_candidate_full_mdl(dom, br_a, x_train, y_train, s_o, ev_ledger)
                    results.append(
                        {
                            "branch": br_a,
                            "rmse": rmse,
                            "total_bits": j_tot,
                            "model_bits": m_b,
                            "data_bits": d_b,
                            "used_symbolic_search": False,
                            "k_free": len(loc_free_a),
                            "shared_override": None,
                        }
                    )
        return results

    def _try_regional_scoped_split(
        self,
        dom: str,
        incumbent_entry: dict[str, Any],
        fnames: tuple[str, ...],
        x_train: np.ndarray,
        y_train: np.ndarray,
        residuals: np.ndarray,
        tol: float,
        s_o: float,
        ev_ledger: U5ResourceLedger,
        train_ev_ids: frozenset[str],
    ) -> dict[str, Any] | None:
        """Carve a scoped branch when `regional_coherence_check` flags a contiguous anomaly (`P1-06`)."""
        coh = check_regional_coherence_equivariant(x_train, y_train, residuals, fnames, tol)
        if not coh.get("triggered") or ev_ledger.solve_count >= self.budget.max_solves_per_event:
            return None

        col_idx = int(coh["col_idx"])
        op_str = str(coh["op"])
        q_thr = quantize_guard_threshold(float(coh["threshold"]))
        guard_clause = ({"field": fnames[col_idx], "op": op_str, "value": q_thr},)
        mask = evaluate_scope_guard_clauses(guard_clause, fnames, x_train)
        if int(np.sum(mask)) < REGIONAL_MIN_POINTS or int(np.sum(~mask)) < 4:
            return None
        comp_rmse = float(np.sqrt(np.mean(residuals[~mask] ** 2)))
        if comp_rmse > 1.35 * tol:
            return None

        x_sub = x_train[mask]
        y_sub = y_train[mask]
        sub_obs = WorldObservation(
            evidence_id=f"{dom}_split_sub",
            step_index=len(self.public_history),
            domain=dom,
            feature_names=fnames,
            x_rows=tuple(tuple(float(v) for v in r) for r in x_sub),
            y_values=tuple(float(v) for v in y_sub),
            tolerance=tol,
        )
        prop_sub = propose(
            public_prefix=[sub_obs],
            neutral_state=self._build_neutral_proposer_state(dom, train_ev_ids),
            prior_ir=self.effective_prior_pkg,
            budget=self.budget,
            ledger=ev_ledger,
        )
        sub_exhausted = bool(prop_sub.budget_exhausted or prop_sub.truncated_by_budget)
        sub_truncated = bool(prop_sub.truncated_by_budget)
        sub_unvisited = int(prop_sub.unvisited_skeleton_count)
        if not prop_sub.candidates:
            if sub_exhausted:
                return {
                    "budget_exhausted": True,
                    "truncated_by_budget": sub_truncated,
                    "unvisited_skeleton_count": sub_unvisited,
                }
            return None
        best_sub = prop_sub.candidates[0]
        shared_id, local_residual = resolve_shared_residual(best_sub, best_sub.shared_id)
        if not candidate_evals_available(ev_ledger, self.budget, 2):
            return {
                "budget_exhausted": True,
                "truncated_by_budget": True,
                "unvisited_skeleton_count": sub_unvisited,
            }
        sub_br = {
            "local_residual_ast": local_residual,
            "feature_names": fnames,
            "role_map": best_sub.role_map,
            "fragment_ast": best_sub.fragment_ast,
            "expanded_ast": best_sub.expanded_ast,
            "expression": best_sub.expression,
            "expanded_expression": best_sub.expanded_expression,
            "shared_id": shared_id,
            "template_id": best_sub.template_id,
            "template_version": best_sub.template_version,
            "relation_id": best_sub.relation_id,
            "k_free": best_sub.total_fitted_dof,
            "local_param_names": best_sub.new_param_names,
            "expanded_param_names": best_sub.expanded_param_names,
            "params": best_sub.fitted_params,
            "param_bounds": best_sub.param_bounds,
            "rho_value": None,
            "scope_guard": guard_clause,
        }
        old_branches = list(incumbent_entry.get("branches") or [incumbent_entry])
        combined_entry = {
            "domain": dom,
            "feature_names": fnames,
            "branches": [*old_branches, sub_br],
        }
        j_base, _, _, _ = self._score_candidate_full_mdl(dom, incumbent_entry, x_train, y_train, s_o, ev_ledger)
        j_split, m_sp, d_sp, full_rmse = self._score_candidate_full_mdl(dom, combined_entry, x_train, y_train, s_o, ev_ledger)
        if j_split < j_base:
            return {
                "branch": combined_entry,
                "rmse": full_rmse,
                "total_bits": j_split,
                "model_bits": m_sp,
                "data_bits": d_sp,
                "used_symbolic_search": True,
                "k_free": len(best_sub.new_param_names),
                "shared_override": None,
                "sub_budget_exhausted": sub_exhausted,
                "sub_search_truncated": sub_truncated,
                "sub_unvisited_skeleton_count": sub_unvisited,
            }
        if sub_exhausted:
            return {
                "budget_exhausted": True,
                "truncated_by_budget": sub_truncated,
                "unvisited_skeleton_count": sub_unvisited,
            }
        return None

    def _build_neutral_proposer_state(self, domain: str, target_ids: frozenset[str] = frozenset()) -> dict[str, Any]:
        active = {}
        for sid, shared in sorted(self.shared_models.items()):
            if not donor_has_authority(
                self.prior_registry, shared.get("template_id"), shared.get("prior_key"),
                bool(shared.get("verified_non_prior")), shared.get("prior_receipt_sha256"),
                template_version=shared.get("template_version"),
            ):
                continue
            overlaps = bool(
                donor_provenance_ids(
                    self.prior_registry, shared.get("prior_key"),
                    shared.get("provenance_evidence_ids"), shared.get("prior_receipt_sha256"),
                ) & target_ids
            )
            if overlaps and shared.get("anchor_domain") != domain:
                continue
            active[sid] = {
                "input_roles": list(shared["input_roles"]), "body_ast": shared["body_ast"],
                "expression": shared["expression"], "param_names": list(shared["param_names"]),
                "params": dict(shared["params"]), "param_bounds": {k: list(v) for k, v in shared["param_bounds"].items()},
                "template_id": shared.get("template_id"), "template_version": shared.get("template_version"),
                "structure_only": overlaps,
                "mint_seq": int(shared.get("mint_seq", 0)),
            }
        return {
            "active_shared_models": active,
            "retired_template_keys": list(registry_retired_templates_for_domain(self.prior_registry, domain)),
            "discredited_template_keys": list(self.prior_registry.discredited_template_keys()),
            "revoked_relation_ids": list(registry_revoked_relations(self.prior_registry)),
        }

    def _materialize_proposer_candidate(
        self,
        dom: str,
        cand: CandidateProposalIR,
        x_train: np.ndarray,
        y_train: np.ndarray,
        s_o: float,
        train_ev_ids: frozenset[str],
        ev_ledger: U5ResourceLedger,
    ) -> dict[str, Any]:
        """Convert a fitted `CandidateProposalIR` into a scored flat entry (+ optional minted shared model)."""
        shared_override: tuple[str, dict[str, Any]] | None = None
        use_shared_id: str | None = cand.shared_id if (cand.shared_id in self.shared_models) else None
        donor = self.shared_models.get(cand.shared_id) or {}
        source_ids = (
            donor_provenance_ids(
                self.prior_registry, donor.get("prior_key"),
                donor.get("provenance_evidence_ids"), donor.get("prior_receipt_sha256"),
            )
            if donor else frozenset()
        )
        cross_domain_donor = bool(donor and donor.get("anchor_domain") != dom)
        if cross_domain_donor and (
            source_ids & train_ev_ids
            or not donor_has_authority(
                self.prior_registry, donor.get("template_id"), donor.get("prior_key"),
                bool(donor.get("verified_non_prior")), donor.get("prior_receipt_sha256"),
                template_version=donor.get("template_version"),
            )
            or (donor.get("template_id") is not None and cand.template_id is None)
        ):
            return {
                "branch": {"feature_names": cand.feature_names, "params": {}, "expanded_ast": cand.expanded_ast},
                "rmse": math.inf,
                "total_bits": math.inf,
                "model_bits": math.inf,
                "data_bits": math.inf,
                "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
                "k_free": cand.total_fitted_dof,
                "shared_override": None,
            }
        frag_ast = cand.fragment_ast
        loc_pnames = cand.new_param_names
        params_q = dict(cand.fitted_params)
        bounds_q = dict(cand.param_bounds)

        # A fitted extension can define a reusable concept as well as a standalone proposal.
        if (
            cand.proposed_concept_ast is not None
            and len(x_train) >= 10
            and len(cand.proposed_concept_params) > 0
        ):
            # Map standalone fitted parameters onto concept shape parameters + (loc_a, loc_c, loc_s=1)
            c_roles = cand.proposed_concept_roles
            c_pnames = cand.proposed_concept_params
            c_ast = cand.proposed_concept_ast
            mint_id = f"c_shared_{self._shared_mint_counter:02d}"
            c_params: dict[str, float] = {}
            c_bounds: dict[str, tuple[float, float]] = {}
            loc_a_val = float(params_q.get("loc_a", params_q.get("p0", 1.0)))
            if abs(loc_a_val) < 1e-4:
                loc_a_val = 1.0
            loc_c_val = float(params_q.get("loc_c", params_q.get(cand.expanded_param_names[-1], 0.0)))

            can_factor = True
            if all(cp in params_q for cp in c_pnames):
                for cp in c_pnames:
                    c_params[cp] = float(params_q[cp])
                    c_bounds[cp] = bounds_q.get(cp, PARAM_DEFAULT_BOX)
                if "loc_a" not in params_q:
                    loc_a_val = 1.0
                if "loc_c" not in params_q:
                    loc_c_val = 0.0
            elif c_pnames == ("k_b", "k_m") and all(p in params_q for p in ("p0", "p1", "p2", "p3")):
                c_bounds = {"k_b": (0.10, 6.0), "k_m": (-8.0, 8.0)}
                c_params = quantize_decoded_params(
                    {"k_b": params_q["p1"], "k_m": params_q["p2"] / loc_a_val},
                    c_bounds,
                )
                loc_c_val = float(params_q["p3"])
            elif c_pnames == ("k_b", "k_g", "k_nh", "k_m") and all(p in params_q for p in ("p0", "p1", "p2", "p3", "p4", "p5")):
                c_bounds = {"k_b": (0.10, 6.0), "k_g": (-8.0, 8.0), "k_nh": (-4.5, -0.5), "k_m": (-8.0, 8.0)}
                c_params = quantize_decoded_params(
                    {
                        "k_b": params_q["p1"],
                        "k_g": params_q["p2"] / loc_a_val,
                        "k_nh": params_q["p3"],
                        "k_m": params_q["p4"] / loc_a_val,
                    },
                    c_bounds,
                )
                loc_c_val = float(params_q["p5"])
            else:
                can_factor = False

            if can_factor:
                loc_q = quantize_decoded_params(
                    {"loc_s": float(params_q.get("loc_s", 1.0)), "loc_a": loc_a_val, "loc_c": loc_c_val},
                    {"loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)},
                )
                call_args = [
                    make_binary("mul", make_param("loc_s"), make_unary("pos_part", make_var(c_roles[0])))
                    if i == 0
                    else make_var(c_roles[i])
                    for i in range(len(c_roles))
                ]
                wrap_slot = make_binary(
                    "add",
                    make_binary("mul", make_param("loc_a"), make_macro_call(mint_id, *call_args)),
                    make_param("loc_c"),
                )
                dom_frag_m = substitute_ast_vars(wrap_slot, {slot: make_var(fn) for slot, fn in cand.role_map.items()})
                exp_ast_m = expand_macro_ast(dom_frag_m, {mint_id: (c_roles, c_ast)})
                merged_m = {**c_params, **loc_q}
                def _c_eval(x_in: np.ndarray, p_c: Mapping[str, float]) -> np.ndarray:
                    env_c = {fn: x_in[:, idx] for idx, fn in enumerate(cand.feature_names)}
                    return evaluate_grammar_ast(exp_ast_m, env_c, {**p_c, **loc_q}, n_rows=int(x_in.shape[0]))

                r_c, c_diag = estimate_conditional_robust_source_prec_sqrt(
                    _c_eval, x_train, y_train, c_params, c_pnames, c_bounds, s_o, ledger=ev_ledger,
                )
                c_fields = precision_metadata("conditional_robust_posterior", r_c, c_diag)
                shared_override = (
                    mint_id,
                    {
                        "concept_id": mint_id,
                        "template_id": cand.template_id,
                        "template_version": cand.template_version,
                        "anchor_domain": dom,
                        "input_roles": c_roles,
                        "body_ast": c_ast,
                        "expression": ast_to_expression(c_ast),
                        "param_names": c_pnames,
                        "params": c_params,
                        "param_bounds": c_bounds,
                        "prior_mean": dict(c_params),
                        "prior_precision_sqrt": r_c,
                        **c_fields,
                        "provenance_evidence_ids": set(source_ids | train_ev_ids),
                        "member_domains": [dom],
                        "mint_seq": max(
                            self._shared_mint_counter,
                            max((int(s.get("mint_seq", 0)) for s in self.shared_models.values()), default=-1) + 1,
                        ),
                        "version": 1,
                    },
                )
                mint_pnames = ("loc_s", "loc_a", "loc_c")
                mint_bounds = {**c_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)}
                br_m = {
                    "feature_names": cand.feature_names,
                    "role_map": cand.role_map,
                    "fragment_ast": dom_frag_m,
                    "expanded_ast": exp_ast_m,
                    "expression": ast_to_expression(dom_frag_m),
                    "expanded_expression": ast_to_expression(exp_ast_m),
                    "shared_id": mint_id,
                    "template_id": cand.template_id,
                    "template_version": cand.template_version,
                    "source_provenance_ids": source_ids,
                    "donor_provenance_ids": source_ids if cross_domain_donor else frozenset(),
                    "donor_prior_key": donor.get("prior_key") if cross_domain_donor else None,
                    "donor_receipt_sha256": donor.get("prior_receipt_sha256") if cross_domain_donor else None,
                    "posterior_mean": tuple(c_params[p] for p in c_pnames),
                    "posterior_prec_sqrt": r_c,
                    **c_fields,
                    "relation_id": cand.relation_id,
                    "local_param_names": mint_pnames,
                    "expanded_param_names": (*c_pnames, *mint_pnames),
                    "params": merged_m,
                    "param_bounds": mint_bounds,
                    "rho_value": None,
                    "scope_guard": cand.scope_guard,
                }
                j_tot, m_b, d_b, rmse_m = self._score_candidate_full_mdl(
                    dom, br_m, x_train, y_train, s_o, ev_ledger, shared_override=shared_override
                )
                if rmse_m <= cand.train_rmse * 1.05 + 1e-4:
                    return {
                        "branch": br_m,
                        "rmse": rmse_m,
                        "total_bits": j_tot,
                        "model_bits": m_b,
                        "data_bits": d_b,
                        "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
                        "k_free": cand.total_fitted_dof,
                        "shared_override": shared_override,
                    }

        use_shared_id, local_residual = resolve_shared_residual(cand, use_shared_id)
        br = {
            "local_residual_ast": local_residual,
            "feature_names": cand.feature_names,
            "role_map": cand.role_map,
            "fragment_ast": frag_ast,
            "expanded_ast": cand.expanded_ast,
            "expression": ast_to_expression(frag_ast),
            "expanded_expression": cand.expanded_expression,
            "shared_id": use_shared_id,
            "template_id": cand.template_id,
            "template_version": cand.template_version,
            "source_provenance_ids": source_ids,
            "donor_provenance_ids": source_ids if cross_domain_donor else frozenset(),
            "donor_prior_key": donor.get("prior_key") if cross_domain_donor else None,
            "donor_receipt_sha256": donor.get("prior_receipt_sha256") if cross_domain_donor else None,
            "relation_id": cand.relation_id,
            "local_param_names": loc_pnames,
            "expanded_param_names": cand.expanded_param_names,
            "params": params_q,
            "param_bounds": bounds_q,
            "rho_value": None,
            "scope_guard": cand.scope_guard,
        }
        j_tot, m_b, d_b, rmse = self._score_candidate_full_mdl(dom, br, x_train, y_train, s_o, ev_ledger)
        return {
            "branch": br,
            "rmse": rmse,
            "total_bits": j_tot,
            "model_bits": m_b,
            "data_bits": d_b,
            "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
            "k_free": cand.total_fitted_dof,
            "shared_override": None,
        }

    def _apply_step_deployment_state(self, dom: str, out: dict[str, Any]) -> dict[str, Any]:
        """Synchronize per-domain abstention readout state with the returned step action."""
        key = str(dom)
        if out.get("action") == "abstain":
            self.abstained_domains.add(key)
        else:
            self.abstained_domains.discard(key)
        return out

    def _step_single_observation(
        self,
        obs: WorldObservation,
        ev_ledger: U5ResourceLedger,
        *,
        common_bank: ProposerResult | None = None,
    ) -> dict[str, Any]:
        """Process one arriving public `WorldObservation` into `ev_ledger`."""
        out = self._step_single_observation_impl(obs, ev_ledger, common_bank=common_bank)
        return self._apply_step_deployment_state(obs.domain, out)

    def _step_single_observation_impl(
        self,
        obs: WorldObservation,
        ev_ledger: U5ResourceLedger,
        *,
        common_bank: ProposerResult | None = None,
    ) -> dict[str, Any]:
        """Core single-observation update implementation before deployment-state synchronization."""
        validate_public_prefix_zero_leakage([obs], None, self.effective_prior_pkg)
        if self.oracle is not None and hasattr(self.oracle, "reveal_observation"):
            self.oracle.reveal_observation(obs)

        dom = obs.domain
        fnames = obs.feature_names
        tol = float(obs.tolerance)
        s_o = max(NOISE_SCALE_TO_TOL_RATIO * max(tol, 1e-6), 1e-6)
        assessment_min = max(self.budget.assessment_min_batch_rows, DEFAULT_U5_BUDGET.assessment_min_batch_rows)
        train_obs, assess_x, assess_y = deterministic_assessment_split(
            obs, min_batch_rows=assessment_min,
            holdout_frac=self.budget.assessment_holdout_frac,
        )
        x_batch = np.asarray(train_obs.x_rows, dtype=float)
        y_batch = np.asarray(train_obs.y_values, dtype=float)
        evidence_ids = assessment_evidence_ids(
            obs, train_obs,
            min_batch_rows=assessment_min,
            holdout_frac=self.budget.assessment_holdout_frac,
        )

        if dom not in self.domain_first_seen_order:
            self.domain_first_seen_order[dom] = len(self.domain_first_seen_order)

        incumbent = self.domain_models.get(dom)
        inc_branches = list(incumbent.get("branches") or [incumbent]) if incumbent else []
        has_incumbent = bool(
            inc_branches and tuple(inc_branches[0]["feature_names"]) == fnames
            and all(prior_branch_has_authority(self.prior_registry, branch, dom) for branch in inc_branches)
        )

        self.public_history.append(obs)
        self.domain_observations.setdefault(dom, []).append(obs)
        previous_dom_observations = self.domain_observations[dom][:-1]
        self.train_history.append(train_obs)
        self.domain_train_observations.setdefault(dom, []).append(train_obs)

        if not candidate_evals_available(ev_ledger, self.budget):
            return budget_fallback(
                dom, ev_ledger, has_incumbent,
                invoked_proposer=(common_bank is not None),
                exhausted=True,
                search_truncated=(
                    bool(common_bank.truncated_by_budget) or bool(common_bank.candidates)
                    if common_bank is not None else True
                ),
                unvisited_skeleton_count=int(common_bank.unvisited_skeleton_count) if common_bank is not None else 0,
            )
        if has_incumbent and len(y_batch) and common_bank is None:
            ev_ledger.candidate_eval_count += 1
            pred_inc = self.predict_domain_detailed(dom, fnames, x_batch)
            if pred_inc["status"] == "valid":
                residuals = y_batch - pred_inc["predictions"]
                inc_rmse = float(np.sqrt(np.mean(residuals ** 2)))
                coherence = check_regional_coherence_equivariant(x_batch, y_batch, residuals, fnames, tol)
                has_untested_rel = bool(
                    self.effective_prior_pkg is not None
                    and len(y_batch) >= 12
                    and any(
                        rel.target_domain_hint == dom
                        and not self.prior_registry.is_relation_revoked(rel.relation_id)
                        and str(inc_branches[-1].get("template_id") or "") not in {
                            rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])
                        }
                        for rel in self.effective_prior_pkg.relations
                    )
                )
                if inc_rmse <= 0.85 * tol and not coherence.get("triggered") and not has_untested_rel:
                    certified = closure_authorized(
                        self.prior_registry, dom, inc_branches,
                        self.to_canonical_model_ir(), self.effective_prior_pkg,
                        self.domain_first_seen_order.get(dom, 0),
                        np.vstack((x_batch, assess_x)),
                        established_non_prior=True, ledger=ev_ledger,
                    )
                    incumbent["certified_closure"] = certified
                    for branch in inc_branches:
                        branch["certified_closure"] = certified
                    record_zero_work_reuse(ev_ledger)
                    return {"domain": dom, "action": "cache_reuse", "rmse": inc_rmse, "certified_closure": certified}
        if common_bank is None:
            archived = self._try_archived_domain_reuse(
                dom, fnames, x_batch, y_batch, tol, ev_ledger,
                x_support=np.vstack((x_batch, assess_x)),
            )
            if archived is not None:
                return archived

        dom_train_list = [o for o in self.domain_train_observations[dom] if o.feature_names == fnames]
        x_train = np.vstack([np.asarray(o.x_rows, dtype=float) for o in dom_train_list])
        y_train = np.concatenate([np.asarray(o.y_values, dtype=float) for o in dom_train_list])
        row_ev_ids: set[str] = set()
        for o in dom_train_list:
            row_ev_ids.add(o.evidence_id)
            for rid in (o.observable_context.get("row_evidence_ids") or ()):
                row_ev_ids.add(str(rid))
        train_ev_ids = frozenset(row_ev_ids)
        all_dom_ev_ids: set[str] = set(train_ev_ids)
        all_dom_ev_ids.add(obs.evidence_id)
        for rid in evidence_ids:
            all_dom_ev_ids.add(str(rid))
        for o in self.domain_observations[dom]:
            all_dom_ev_ids.add(o.evidence_id)
            for rid in (o.observable_context.get("row_evidence_ids") or ()):
                all_dom_ev_ids.add(str(rid))
        target_ev_ids = frozenset(all_dom_ev_ids)
        target_x = np.vstack((x_train, assess_x))

        scored_pool: list[dict[str, Any]] = []
        solve_capped: list[bool] = []
        inc_residuals_tr: np.ndarray | None = None
        rmse_inc_tr: float = float("inf")

        # Retain a valid incumbent as the only eligible exhaustion fallback.
        if has_incumbent and candidate_evals_available(ev_ledger, self.budget):
            j_inc, m_inc, d_inc, rmse_inc_tr = self._score_candidate_full_mdl(dom, incumbent, x_train, y_train, s_o, ev_ledger)
            if math.isfinite(j_inc):
                inc_residuals_tr = y_train - self._candidate_prediction(
                    dom, incumbent, x_train, ledger=ev_ledger, for_residuals=True,
                )
                scored_pool.append(
                    {
                        "branch": incumbent,
                        "shared_override": None,
                        "rmse": rmse_inc_tr,
                        "total_bits": j_inc,
                        "model_bits": m_inc,
                        "data_bits": d_inc,
                        "used_symbolic_search": False,
                        "k_free": max(int(branch.get("k_free", 0)) for branch in inc_branches),
                        "is_incumbent": True,
                    }
                )

        # 3. Shared & Archived Transfer + Empirical-Bayes Shrinkage
        transfer_cands = self._try_shared_and_archived_transfer(
            dom, fnames, x_train, y_train, tol, s_o, target_ev_ids, ev_ledger,
            exhaustion_flag=solve_capped,
        )
        scored_pool.extend(transfer_cands)

        can_assess_prior = len(assess_y) >= 2 and ev_ledger.verify_count < self.budget.max_verifies_per_event
        best_transfer_rmse = min(
            (c["rmse"] for c in scored_pool if can_assess_prior or all(
                prior_branch_has_authority(self.prior_registry, branch, dom)
                or (len(assess_y) < 2 and prior_trial_candidate_eligible(
                    self.prior_registry, branch, dom, target_ev_ids, len(target_x), int(c["k_free"]),
                ))
                for branch in (c["branch"].get("branches") or [c["branch"]])
            )),
            default=math.inf,
        )

        # 4. Shared Proposer (Mode A common bank or Mode B online search) when needed
        invoked_proposer = False
        proposer_exhausted = False
        proposer_truncated = False
        proposer_unvisited = 0
        prop_candidates: Sequence[CandidateProposalIR] = ()
        if common_bank is not None:
            invoked_proposer = True
            if common_bank.budget_exhausted or common_bank.truncated_by_budget:
                proposer_exhausted = True
                proposer_truncated = bool(common_bank.truncated_by_budget)
                proposer_unvisited = int(common_bank.unvisited_skeleton_count)
                if not common_bank.candidates or not candidate_evals_available(ev_ledger, self.budget):
                    if common_bank.candidates and not candidate_evals_available(ev_ledger, self.budget):
                        proposer_truncated = True
                    return budget_fallback(
                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
                        exhausted=True, search_truncated=proposer_truncated,
                        unvisited_skeleton_count=proposer_unvisited,
                    )
            prop_candidates = common_bank.candidates
        elif best_transfer_rmse > 0.72 * tol:
            if ev_ledger.solve_count >= self.budget.max_solves_per_event or not candidate_evals_available(ev_ledger, self.budget):
                return budget_fallback(dom, ev_ledger, has_incumbent, rmse_inc_tr, exhausted=True, search_truncated=True)
            invoked_proposer = True
            prop_res = propose(
                public_prefix=self.train_history,
                neutral_state=self._build_neutral_proposer_state(dom, target_ev_ids),
                prior_ir=self.effective_prior_pkg,
                budget=self.budget,
                ledger=ev_ledger,
            )
            if prop_res.budget_exhausted or prop_res.truncated_by_budget:
                proposer_exhausted = True
                proposer_truncated = bool(prop_res.truncated_by_budget)
                proposer_unvisited = int(prop_res.unvisited_skeleton_count)
                if not prop_res.candidates or not candidate_evals_available(ev_ledger, self.budget):
                    if prop_res.candidates and not candidate_evals_available(ev_ledger, self.budget):
                        proposer_truncated = True
                    return budget_fallback(
                        dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
                        exhausted=True, search_truncated=proposer_truncated,
                        unvisited_skeleton_count=proposer_unvisited,
                    )
            prop_candidates = prop_res.candidates

        for pc in prop_candidates:
            if not candidate_evals_available(ev_ledger, self.budget):
                proposer_exhausted = True
                proposer_truncated = True
                if scored_pool:
                    break
                return budget_fallback(
                    dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=invoked_proposer,
                    exhausted=True, search_truncated=True, unvisited_skeleton_count=proposer_unvisited,
                )
            mat_c = self._materialize_proposer_candidate(dom, pc, x_train, y_train, s_o, target_ev_ids, ev_ledger)
            scored_pool.append(mat_c)

        # 4b. Scoped Branch Carving when unified 1-branch models still leave a regional anomaly (`Event 5` / `Event 10`)
        best_unified_rmse = min((c["rmse"] for c in scored_pool), default=float("inf"))
        if (
            best_unified_rmse > 0.85 * tol and ev_ledger.solve_count < self.budget.max_solves_per_event
            and candidate_evals_available(ev_ledger, self.budget, 3)
        ):
            base_for_split: dict[str, Any] | None = None
            res_for_split: np.ndarray | None = None
            if incumbent is not None and inc_residuals_tr is not None:
                base_for_split = incumbent
                res_for_split = inc_residuals_tr
            elif transfer_cands:
                best_tc = min(transfer_cands, key=lambda c: c["total_bits"])
                base_for_split = best_tc["branch"]
                y_tc = self._candidate_prediction(dom, base_for_split, x_train, ledger=ev_ledger, for_residuals=True)
                res_for_split = y_train - y_tc
            if base_for_split is not None and res_for_split is not None:
                split_cand = self._try_regional_scoped_split(
                    dom, base_for_split, fnames, x_train, y_train, res_for_split, tol, s_o, ev_ledger, target_ev_ids
                )
                if split_cand is not None:
                    if split_cand.get("budget_exhausted"):
                        proposer_exhausted = True
                        if split_cand.get("truncated_by_budget"):
                            proposer_truncated = True
                        proposer_unvisited += int(split_cand.get("unvisited_skeleton_count", 0))
                        if not scored_pool:
                            return budget_fallback(
                                dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer=True,
                                exhausted=True, search_truncated=proposer_truncated,
                                unvisited_skeleton_count=proposer_unvisited,
                            )
                    else:
                        if split_cand.get("sub_budget_exhausted"):
                            proposer_exhausted = True
                        if split_cand.get("sub_search_truncated"):
                            proposer_truncated = True
                        proposer_unvisited += int(split_cand.get("sub_unvisited_skeleton_count", 0))
                        scored_pool.append(split_cand)

        # Optional Active Query Disambiguation on scarce underdetermined episodes
        used_active_query = False
        if (
            len(y_train) <= 4
            and self.oracle is not None
            and len(scored_pool) >= 2
            and ev_ledger.solve_count + 2 <= self.budget.max_solves_per_event
            and candidate_evals_available(ev_ledger, self.budget, 2 + len(scored_pool))
        ):
            rem_calls = (
                self.oracle.remaining_calls
                if hasattr(self.oracle, "remaining_calls")
                else (self.budget.max_active_queries_per_lineage - self.ledger.active_query_calls - ev_ledger.active_query_calls)
            )
            rem_rows = (
                self.oracle.remaining_rows
                if hasattr(self.oracle, "remaining_rows")
                else (self.budget.max_active_query_rows_per_lineage - self.ledger.active_query_rows - ev_ledger.active_query_rows)
            )
            if rem_calls >= 1 and rem_rows >= 2:
                top2 = sorted(scored_pool, key=lambda c: c["total_bits"])[:2]
                if top2[0]["rmse"] <= tol and top2[1]["rmse"] <= tol:
                    try:
                        n_q = min(2, int(self.budget.max_points_per_query_call), int(rem_rows))
                        x_min = np.min(x_train, axis=0)
                        x_max = np.max(x_train, axis=0)
                        cand_q = np.vstack([x_min + alpha * (x_max - x_min) for alpha in (0.10, 0.35, 0.65, 0.90, 1.05)])
                        p0_q, p1_q = (
                            self._candidate_prediction(dom, item["branch"], cand_q, item["shared_override"], ledger=ev_ledger)
                            for item in top2
                        )
                        diffs_q = np.abs(p0_q - p1_q)
                        diffs_q = np.where(np.isfinite(diffs_q), diffs_q, 0.0)
                        top_q_idx = sorted(range(len(diffs_q)), key=lambda idx_q: (-float(diffs_q[idx_q]), idx_q))[:n_q]
                        q_mat = cand_q[top_q_idx]
                        needs_scale_support = any(
                            int(item.get("k_free", 0)) > len(y_train) - 2
                            and item["branch"].get("shared_id") is not None
                            and abs(float((item["branch"].get("params") or {}).get("loc_s", 1.0)) - 1.0) > 0.05
                            for item in top2
                        )
                        if float(np.max(diffs_q)) > 1.5 * tol or needs_scale_support:
                            q_ids: tuple[str, ...] = ()
                            if hasattr(self.oracle, "query"):
                                pre_c = self.ledger.active_query_calls
                                y_q_arr, q_ids = self.oracle.query(dom, q_mat)
                                if self.ledger.active_query_calls == pre_c:
                                    ev_ledger.active_query_calls += 1
                                    ev_ledger.active_query_rows += n_q
                                y_q = [float(v) for v in y_q_arr]
                            else:
                                q_rows_t = [tuple(float(v) for v in r) for r in q_mat]
                                y_q = self.oracle(dom, fnames, q_rows_t, False, None)
                                ev_ledger.active_query_calls += 1
                                ev_ledger.active_query_rows += n_q
                            used_active_query = True
                            q_obs = WorldObservation(
                                evidence_id=f"{obs.evidence_id}_aq",
                                step_index=obs.step_index,
                                domain=dom,
                                feature_names=fnames,
                                x_rows=tuple(tuple(float(v) for v in r) for r in q_mat),
                                y_values=tuple(float(v) for v in y_q),
                                tolerance=tol,
                                observable_context={"row_evidence_ids": list(q_ids)} if q_ids else {},
                            )
                            self.domain_observations[dom].append(q_obs)
                            self.domain_train_observations[dom].append(q_obs)
                            x_train = np.vstack([x_train, q_mat])
                            y_train = np.concatenate([y_train, np.asarray(y_q, dtype=float)])
                            target_x = np.vstack((target_x, q_mat))
                            train_ev_ids |= observation_provenance_ids((q_obs,))
                            target_ev_ids |= observation_provenance_ids((q_obs,))
                            for item in scored_pool:
                                j_new, m_new, d_new, rmse_new = self._score_candidate_full_mdl(
                                    dom, item["branch"], x_train, y_train, s_o, ev_ledger, shared_override=item["shared_override"]
                                )
                                item["total_bits"], item["model_bits"], item["data_bits"], item["rmse"] = j_new, m_new, d_new, rmse_new
                    except Exception:  # noqa: BLE001
                        pass

        # Assess a frozen prior candidate strictly from its decoded wire representation before installing it.
        winner = None
        dom_idx = domain_wire_index(dom, self.domain_first_seen_order)
        for candidate in sorted(scored_pool, key=lambda c: (round(c["total_bits"], 6), round(c["rmse"], 8))):
            if not math.isfinite(candidate["total_bits"]):
                continue
            branches = candidate["branch"].get("branches") or [candidate["branch"]]
            cand_ir = self._candidate_model_ir(dom, candidate["branch"], candidate["shared_override"])
            if authorize_prior_candidate(
                self.prior_registry, dom, branches,
                cand_ir, self.effective_prior_pkg, dom_idx,
                assess_x, assess_y, target_x, evidence_ids, target_ev_ids, tol, ev_ledger,
                self.budget, int(candidate["k_free"]),
            ):
                winner = candidate
                break
        if winner is None:
            return budget_fallback(
                dom, ev_ledger, has_incumbent, rmse_inc_tr, invoked_proposer, used_active_query,
                exhausted=(
                    bool(proposer_exhausted)
                    or bool(proposer_truncated)
                    or bool(solve_capped)
                    or ev_ledger.solve_count >= self.budget.max_solves_per_event
                    or not candidate_evals_available(ev_ledger, self.budget)
                ),
                search_truncated=bool(proposer_truncated),
                unvisited_skeleton_count=proposer_unvisited,
            )

        top_leaf = branches[-1]
        win_tmpl = top_leaf.get("template_id")
        for branch in branches:
            if (
                (key := branch_prior_key(branch, dom, fnames)) is not None
                and prior_branch_has_authority(self.prior_registry, branch, dom)
            ):
                self.verified_template_domains.add((key.template_id, key.version, dom))
        established = bool(winner.get("is_incumbent"))
        win_ir = self._candidate_model_ir(dom, winner["branch"], winner["shared_override"])
        certified_closure = bool(
            not winner["used_symbolic_search"] and not invoked_proposer
            and winner["rmse"] <= tol and closure_authorized(
                self.prior_registry, dom, branches,
                win_ir, self.effective_prior_pkg, dom_idx,
                target_x, established_non_prior=established, k_free=int(winner["k_free"]), ledger=ev_ledger,
            )
        )
        winner_rob_err = winner["rmse"]
        if len(y_train) >= 12:
            y_win_tr = self._candidate_prediction(
                dom, winner["branch"], x_train, winner["shared_override"], ledger=ev_ledger, for_residuals=True,
            )
            if np.all(np.isfinite(y_win_tr)):
                winner_rob_err = robust_residual_scale(y_train - y_win_tr)

        if established:
            incumbent["certified_closure"] = certified_closure
            for branch in branches:
                branch["certified_closure"] = certified_closure
        else:
            # Commit shared model override if minted
            if winner["shared_override"] is not None:
                m_id, m_entry = winner["shared_override"]
                if m_id in self.shared_models:
                    self.archived_models = [*self.archived_models, {"kind": "shared", **deepcopy(self.shared_models[m_id])}][-_MAX_FLAT_ARCHIVE_LEN:]
                m_entry["prior_key"] = branch_prior_key(top_leaf, dom, fnames)
                m_entry["prior_receipt_sha256"] = top_leaf.get("prior_receipt_sha256")
                m_entry["permission_state"] = top_leaf["permission_state"]
                if m_entry["prior_key"] is not None:
                    m_entry["provenance_evidence_ids"].update(
                        self.prior_registry.get_instance(m_entry["prior_key"]).source_provenance_ids
                    )
                m_entry["verified_non_prior"] = m_entry["prior_key"] is None and winner_rob_err <= tol
                self.shared_models[m_id] = m_entry
                self._shared_mint_counter = max(self._shared_mint_counter, int(m_entry.get("mint_seq", 0))) + 1

            # Archive old domain model & commit winning domain model
            if dom in self.domain_models and winner["branch"] is not incumbent:
                self.archived_models = [*self.archived_models, {"kind": "domain", **deepcopy(self.domain_models[dom])}][-_MAX_FLAT_ARCHIVE_LEN:]

            win_br = deepcopy(winner["branch"])
            for branch in win_br.get("branches") or [win_br]:
                branch.setdefault("k_free", int(winner["k_free"]))
                branch["certified_closure"] = certified_closure
                branch["source_provenance_ids"] = train_ev_ids | frozenset(branch.get("source_provenance_ids") or ())
            if "branches" in win_br:
                dom_record = {
                    "domain": dom,
                    "feature_names": fnames,
                    "branches": win_br["branches"],
                    "certified_closure": certified_closure,
                    "version": int((incumbent or {}).get("version", 0)) + 1,
                }
            else:
                dom_record = {
                    "domain": dom,
                    "feature_names": fnames,
                    **win_br,
                    "branches": [win_br],
                    "certified_closure": certified_closure,
                    "version": int((incumbent or {}).get("version", 0)) + 1,
                }
            self.domain_models[dom] = dom_record
            self.version += 1

        # Equal prior rejection & false-relation revocation on abundant domain data (P0-02 fairness!)
        # All compared predictors (winner, incumbent, proposed priors, transfers) use aligned `(x_train, y_train)`
        # under the exact same `robust_residual_scale` statistic so identical predictors can never falsify each other.
        if self.effective_prior_pkg is not None and len(y_train) >= 12 and winner_rob_err <= 1.25 * tol:
            inc_rob_err_cache: float | None = None
            pc_rob_err_cache: dict[str, float] = {}
            tc_rob_err_cache: dict[int, float] = {}
            for rel in self.effective_prior_pkg.relations:
                if rel.target_domain_hint != dom or self.prior_registry.is_relation_revoked(rel.relation_id):
                    continue
                rel_tids = {rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])}
                if str(win_tmpl or "") not in rel_tids:
                    fail_cut = max(0.65 * tol, winner_rob_err + 0.35 * tol)
                    inc_leaves = incumbent.get("branches") or [incumbent] if incumbent is not None else []
                    inc_used_rel = False
                    if inc_leaves and (
                        inc_leaves[-1].get("relation_id") == rel.relation_id
                        or inc_leaves[-1].get("template_id") in rel_tids
                    ):
                        if inc_rob_err_cache is None:
                            y_inc_tr = self._candidate_prediction(dom, incumbent, x_train, None, ledger=ev_ledger, for_residuals=True)
                            inc_rob_err_cache = robust_residual_scale(y_train - y_inc_tr) if np.all(np.isfinite(y_inc_tr)) else float("inf")
                        inc_used_rel = inc_rob_err_cache > fail_cut

                    prop_rel_failed = False
                    for pc in prop_candidates:
                        if pc.template_id not in rel_tids:
                            continue
                        if pc.candidate_id not in pc_rob_err_cache:
                            pc_rob_err_cache[pc.candidate_id] = evaluate_candidate_robust_train_error(
                                x_train, y_train, pc.feature_names, pc.expanded_ast, pc.fitted_params, ledger=ev_ledger,
                            )
                        if pc_rob_err_cache[pc.candidate_id] > fail_cut:
                            prop_rel_failed = True
                            break

                    transfer_rel_failed = False
                    if not (inc_used_rel or prop_rel_failed):
                        for tc_idx, tc in enumerate(transfer_cands):
                            if tc["branch"].get("template_id") not in rel_tids:
                                continue
                            if tc_idx not in tc_rob_err_cache:
                                y_tc_tr = self._candidate_prediction(
                                    dom, tc["branch"], x_train, tc["shared_override"], ledger=ev_ledger, for_residuals=True,
                                )
                                tc_rob_err_cache[tc_idx] = (
                                    robust_residual_scale(y_train - y_tc_tr) if np.all(np.isfinite(y_tc_tr)) else float("inf")
                                )
                            if tc_rob_err_cache[tc_idx] > fail_cut:
                                transfer_rel_failed = True
                                break

                    if inc_used_rel or prop_rel_failed or transfer_rel_failed:
                        registry_revoke_relation(
                            self.prior_registry,
                            rel.relation_id,
                            train_ev_ids,
                            reason="falsified_candidate_analogy_on_abundant_batch",
                        )

            _retire_falsified_priors(
                self.prior_registry, prop_candidates, self.verified_template_domains,
                previous_dom_observations, obs, x_batch, train_ev_ids, "falsified_on_domain_scope",
                y_batch=y_batch, ledger=ev_ledger,
            )

        if not invoked_proposer:
            ev_ledger.no_external_proposal_events += 1
        if not winner["used_symbolic_search"]:
            ev_ledger.no_symbolic_search_events += 1
        if ev_ledger.solve_count == 0:
            ev_ledger.no_numerical_refit_events += 1
        if not used_active_query:
            ev_ledger.no_active_query_events += 1

        return {
            "domain": dom,
            "action": "incumbent_keep" if established else "updated",
            "rmse": winner["rmse"],
            "total_bits": winner["total_bits"],
            "certified_closure": certified_closure,
            "budget_exhausted": bool(proposer_exhausted or proposer_truncated),
            "search_truncated_by_budget": bool(proposer_truncated),
            "unvisited_skeleton_count": int(proposer_unvisited),
        }

    def step(
        self,
        obs_or_batch: Any,
        *,
        common_bank: ProposerResult | None = None,
        common_bank_ledger: U5ResourceLedger | None = None,
    ) -> dict[str, Any]:
        """Process one public observation or `U5PublicDomainBatch` under per-event resource invariants."""
        start = time.perf_counter()
        from .u5_tree_engine import coerce_to_world_observation

        obs = coerce_to_world_observation(obs_or_batch, len(self.public_history))
        ev_ledger = U5ResourceLedger()
        if common_bank_ledger is not None:
            ev_ledger.merge_from(common_bank_ledger)
        out = self._step_single_observation(obs, ev_ledger, common_bank=common_bank)
        ev_ledger.assert_invariants(self.budget, per_event=True)
        ev_ledger.wall_ms_total += (time.perf_counter() - start) * 1000.0
        self.event_ledgers.append(ev_ledger)
        self.ledger.merge_from(ev_ledger)
        return {**out, "ledger": ev_ledger.to_dict()}

    def process_event(
        self,
        event: Any,
        *,
        common_banks_by_batch: Sequence[ProposerResult] | None = None,
        common_bank_ledger: U5ResourceLedger | None = None,
    ) -> dict[str, Any]:
        """Process a complete `U5PublicEvent` sharing one per-event `U5ResourceLedger`."""
        start = time.perf_counter()
        from .u5_tree_engine import coerce_to_world_observation

        ev_ledger = U5ResourceLedger()
        if common_bank_ledger is not None:
            ev_ledger.merge_from(common_bank_ledger)
        batch_outputs: list[dict[str, Any]] = []
        for b_idx, batch in enumerate(event.batches):
            obs = coerce_to_world_observation(batch, len(self.public_history))
            cb = common_banks_by_batch[b_idx] if common_banks_by_batch is not None else None
            b_out = self._step_single_observation(obs, ev_ledger, common_bank=cb)
            batch_outputs.append(b_out)
        ev_ledger.assert_invariants(self.budget, per_event=True)
        ev_ledger.wall_ms_total += (time.perf_counter() - start) * 1000.0
        self.event_ledgers.append(ev_ledger)
        self.ledger.merge_from(ev_ledger)
        return {
            "event_idx": int(event.event_idx),
            "batches": batch_outputs,
            "ledger": ev_ledger.to_dict(),
        }
