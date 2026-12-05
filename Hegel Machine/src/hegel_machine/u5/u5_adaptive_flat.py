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

from collections.abc import Mapping, Sequence
from copy import deepcopy
import hashlib
import json
import math
from typing import Any

import numpy as np

from hegel_machine.cognition.m11_contracts import EvaluationProbe, WorldObservation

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
    RHO_GRID_CODE_BITS,
    U5BudgetConfig,
    U5ResourceLedger,
)
from .u5_shared_proposer import (
    CandidateProposalIR,
    ProposerResult,
    U5ProposerProtocolError,
    ast_to_expression,
    build_canonical_active_model_ir,
    collect_ast_params,
    combine_additive_terms,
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
) -> list[dict[str, Any]]:
    if not clauses:
        return []
    f_map = {str(fn): idx for idx, fn in enumerate(feature_names)}
    out: list[dict[str, Any]] = []
    for cl in clauses:
        fld = str(cl.get("field") or cl.get("col_slot") or "")
        f_idx = f_map.get(fld, int(cl.get("feature_idx", 0)))
        raw_op = str(cl.get("op", ">"))
        op_q = ">" if raw_op in {">", ">="} else "<="
        thr_q = quantize_guard_threshold(float(cl.get("value", cl.get("threshold", 0.0))))
        out.append({"feature_idx": int(f_idx), "op": op_q, "threshold": thr_q})
    return out


def registry_retired_templates_for_domain(
    registry: PriorHeritageRegistry | None,
    domain: str,
) -> tuple[str, ...]:
    if registry is None:
        return ()
    g_dig = compute_scope_guard_digest(None)
    retired: list[str] = []
    for tpl in registry.list_templates():
        key = PriorInstanceKey(
            template_id=tpl.template_id,
            version=int(tpl.version),
            scope_guard_digest=g_dig,
            domain_id=str(domain),
        )
        if registry.is_retired(key):
            retired.append(tpl.template_id)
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


def _template_version(registry: PriorHeritageRegistry, template_id: str) -> int:
    for tpl in registry.list_templates():
        if tpl.template_id == template_id:
            return int(tpl.version)
    return 1


def registry_record_trial(
    registry: PriorHeritageRegistry | None,
    *,
    template_id: str,
    guard_digest: str,
    domain: str,
    frozen_params: Mapping[str, float],
    provenance_ids: frozenset[str],
    posterior_mean: Sequence[float] | None = None,
    posterior_prec_sqrt: np.ndarray | None = None,
    rho_value: float = 0.0,
) -> PriorInstanceKey | None:
    if registry is None:
        return None
    ver = _template_version(registry, template_id)
    key = PriorInstanceKey(
        template_id=template_id,
        version=ver,
        scope_guard_digest=guard_digest,
        domain_id=domain,
    )
    if registry.is_retired(key):
        return None
    rho_use = float(rho_value) if float(rho_value) in RHO_GRID else 0.0
    registry.ground_trial(
        template_id=template_id,
        version=ver,
        scope_guard_digest=guard_digest,
        domain_id=domain,
        frozen_params_decoded={str(k): float(v) for k, v in frozen_params.items()},
        source_provenance_ids=provenance_ids,
        posterior_mean=posterior_mean,
        posterior_prec_sqrt=posterior_prec_sqrt,
        rho_c=rho_use,
    )
    return key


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
) -> None:
    if registry is None:
        return
    ver = _template_version(registry, template_id)
    key = PriorInstanceKey(
        template_id=template_id,
        version=ver,
        scope_guard_digest=guard_digest,
        domain_id=domain,
    )
    rec = registry.get_instance(key)
    if rec is None:
        registry_record_trial(
            registry,
            template_id=template_id,
            guard_digest=guard_digest,
            domain=domain,
            frozen_params=frozen_params,
            provenance_ids=frozenset(evidence_ids),
            rho_value=rho_value,
        )
    elif rec.s_c == "retired":
        return
    rcpt_sha = compute_evidence_receipt_sha256(
        evidence_ids,
        {str(k): float(v) for k, v in frozen_params.items()},
        {"assessed_n": int(assessed_n), "rmse": round(float(assessment_rmse), 8)},
    )
    receipt = AssessmentReceipt(
        template_id=template_id,
        version=ver,
        scope_guard_digest=guard_digest,
        evidence_receipt_sha256=rcpt_sha,
        domain_set=frozenset({domain}),
        assessed_n=int(assessed_n),
        assessment_rmse=float(assessment_rmse),
        tolerance=float(tolerance),
        passed=True,
    )
    rho_use = float(rho_value) if float(rho_value) in RHO_GRID else 0.0
    registry.promote_to_verified(key, receipt, rho_c=rho_use)


def registry_record_unsupported(
    registry: PriorHeritageRegistry | None,
    *,
    template_id: str,
    guard_digest: str,
    domain: str,
    reason: str = "insufficient_assessment_sample",
) -> None:
    if registry is None:
        return
    ver = _template_version(registry, template_id)
    key = PriorInstanceKey(
        template_id=template_id,
        version=ver,
        scope_guard_digest=guard_digest,
        domain_id=domain,
    )
    if not registry.is_retired(key):
        registry.mark_unsupported(key, reason)


def registry_record_retirement(
    registry: PriorHeritageRegistry | None,
    *,
    template_id: str,
    guard_digest: str,
    domain: str,
    evidence_ids: Sequence[str] | frozenset[str],
    params: Mapping[str, float],
    reason: str,
) -> None:
    if registry is None:
        return
    ver = _template_version(registry, template_id)
    key = PriorInstanceKey(
        template_id=template_id,
        version=ver,
        scope_guard_digest=guard_digest,
        domain_id=domain,
    )
    rcpt_sha = compute_evidence_receipt_sha256(
        evidence_ids,
        {str(k): float(v) for k, v in params.items()},
        {"retired_reason": reason},
    )
    registry.retire_instance(key, reason, rcpt_sha)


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


def run_eb_rho_selection(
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
) -> tuple[float, dict[str, float], str | None]:
    p_names = tuple(str(p) for p in param_names)
    if isinstance(prior_mean, Mapping):
        pm_seq: Sequence[float] | np.ndarray = [float(prior_mean[p]) for p in p_names]
    else:
        pm_seq = prior_mean
    eb_res = select_empirical_bayes_rho(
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
    return float(eb_res.selected_rho), dict(eb_res.params_decoded), eb_res.fallback_reason


def estimate_source_precision_sqrt(
    eval_fn: Any,
    x_mat: np.ndarray,
    params: Mapping[str, float],
    param_names: Sequence[str],
    s_o: float,
) -> np.ndarray:
    """Compute Gauss-Newton square-root precision `R_C` on grounded source domain observations."""
    d = len(param_names)
    n = int(x_mat.shape[0])
    if d == 0 or n == 0:
        return np.zeros((d, d), dtype=float)
    base_pred = eval_fn(x_mat, params)
    jac = np.zeros((n, d), dtype=float)
    eps = 1e-5
    for j, pname in enumerate(param_names):
        p_plus = dict(params)
        p_minus = dict(params)
        p_plus[pname] = float(params[pname]) + eps
        p_minus[pname] = float(params[pname]) - eps
        jac[:, j] = (eval_fn(x_mat, p_plus) - eval_fn(x_mat, p_minus)) / (2.0 * eps * max(s_o, 1e-6))
    if not np.all(np.isfinite(jac)) or not np.all(np.isfinite(base_pred)):
        return np.eye(d, dtype=float) * 0.2
    prec = jac.T @ jac + (1.0 / (BASELINE_PRIOR_SIGMA0_SQ := 25.0)) * np.eye(d, dtype=float)
    eigvals, eigvecs = np.linalg.eigh(0.5 * (prec + prec.T))
    safe_sqrt = np.sqrt(np.clip(eigvals, 1e-8, 1e6))
    return (np.diag(safe_sqrt) @ eigvecs.T).astype(float)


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
        self.verified_template_domains: set[tuple[str, str]] = set()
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
        det_ledger = {k: v for k, v in self.ledger.to_dict().items() if k != "cpu_ms"}
        payload = {
            "canonical_ir": self.to_canonical_model_ir(),
            "archived_count": len(self.archived_models),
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
                key=lambda item: (int(item[1].get("mint_seq", 0)), item[0]),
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
        if dom not in self.domain_models:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        f_names = tuple(str(f) for f in feature_names)
        entry = self.domain_models[dom]
        if tuple(entry["feature_names"]) != f_names:
            return {"status": "abstained", "predictions": None, "certified_closure": False, "error_message": ""}
        try:
            x_mat = np.asarray(x_rows, dtype=float)
            if x_mat.ndim == 1:
                x_mat = x_mat.reshape(-1, len(f_names))
            if x_mat.ndim != 2 or x_mat.shape[1] != len(f_names) or (x_mat.size > 0 and not np.all(np.isfinite(x_mat))):
                return {
                    "status": "engine_contract_error",
                    "predictions": None,
                    "certified_closure": False,
                    "error_message": "Invalid input coordinate matrix",
                }
            n_rows = int(x_mat.shape[0])
            if n_rows == 0:
                return {
                    "status": "valid",
                    "predictions": np.empty(0, dtype=float),
                    "certified_closure": bool(entry.get("certified_closure", False)),
                    "error_message": "",
                }
            branches = list(entry.get("branches") or [entry])
            y_pred = np.full(n_rows, np.nan, dtype=float)
            assigned = np.zeros(n_rows, dtype=bool)
            for br in reversed(branches):
                rem = np.flatnonzero(~assigned)
                if rem.size == 0:
                    break
                guards = br.get("scope_guard") or ()
                mask = evaluate_scope_guard_clauses(guards, f_names, x_mat[rem], br.get("role_map"))
                hit_rows = rem[mask]
                if hit_rows.size > 0:
                    f_env = {fname: x_mat[hit_rows, idx] for idx, fname in enumerate(f_names)}
                    vals = evaluate_grammar_ast(br["expanded_ast"], f_env, br["params"], n_rows=int(hit_rows.size))
                    y_pred[hit_rows] = vals
                    assigned[hit_rows] = True
            if not assigned.all():
                return {
                    "status": "abstained",
                    "predictions": None,
                    "certified_closure": False,
                    "error_message": "OUT_OF_SCOPE",
                }
            if not np.all(np.isfinite(y_pred)):
                return {
                    "status": "engine_contract_error",
                    "predictions": None,
                    "certified_closure": False,
                    "error_message": "Non-finite prediction",
                }
            return {
                "status": "valid",
                "predictions": y_pred,
                "certified_closure": bool(entry.get("certified_closure", False)),
                "error_message": "",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "engine_contract_error",
                "predictions": None,
                "certified_closure": False,
                "error_message": str(exc),
            }

    def predict_probe(self, probe: EvaluationProbe) -> dict[str, Any]:
        """Read-only prediction on a sealed `EvaluationProbe` (zero state mutation!)."""
        return self.predict_domain_detailed(probe.domain, probe.feature_names, probe.x_rows)

    def predict_sealed_probe(self, probe: Any) -> dict[str, Any]:
        fnames = ("x0", "x1", "x2")
        if str(probe.domain_id) in self.domain_models:
            fnames = tuple(self.domain_models[str(probe.domain_id)]["feature_names"])
        return self.predict_domain_detailed(probe.domain_id, fnames, probe.x_probe)

    def _score_candidate_full_mdl(
        self,
        dom: str,
        branch_dict: dict[str, Any],
        x_train: np.ndarray,
        y_train: np.ndarray,
        s_o: float,
        *,
        shared_override: tuple[str, dict[str, Any]] | None = None,
        extra_rho_bits: int = 0,
    ) -> tuple[float, float, float]:
        temp_shared = dict(self.shared_models)
        if shared_override is not None:
            temp_shared[shared_override[0]] = shared_override[1]
        temp_domains = dict(self.domain_models)
        temp_domains[dom] = {
            "domain": dom,
            "feature_names": branch_dict["feature_names"],
            "branches": branch_dict.get("branches") or [branch_dict],
        }
        c_ir = build_canonical_active_model_ir(
            temp_shared,
            temp_domains,
            domain_order_map=self.domain_first_seen_order,
            prior_pkg=self.effective_prior_pkg,
        )
        m_bits = compute_exact_model_bits(c_ir, self.effective_prior_pkg) + float(extra_rho_bits)

        f_names = branch_dict["feature_names"]
        branches = branch_dict.get("branches") or [branch_dict]
        n_rows = int(x_train.shape[0])
        y_pred = np.zeros(n_rows, dtype=float)
        assigned = np.zeros(n_rows, dtype=bool)
        for br in reversed(branches):
            rem = np.flatnonzero(~assigned)
            if rem.size == 0:
                break
            mask = evaluate_scope_guard_clauses(br.get("scope_guard"), f_names, x_train[rem], br.get("role_map"))
            hit = rem[mask]
            if hit.size > 0:
                f_env = {fname: x_train[hit, idx] for idx, fname in enumerate(f_names)}
                y_pred[hit] = evaluate_grammar_ast(br["expanded_ast"], f_env, br["params"], n_rows=int(hit.size))
                assigned[hit] = True
        if not assigned.all() or not np.all(np.isfinite(y_pred)):
            return float("inf"), float("inf"), float("inf")
        d_bits = compute_exact_data_nll_bits(y_train, y_pred, s_o)
        return m_bits + d_bits, m_bits, d_bits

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
    ) -> list[dict[str, Any]]:
        """Pool/transfer from active `shared_models` and flat `archived_models` using Laplace EB `rho_C`."""
        n_rows = int(y_train.shape[0])
        n_cols = len(fnames)
        ranked_cols = rank_domain_features_equivariant(x_train, y_train, fnames)
        results: list[dict[str, Any]] = []

        # 1. Active shared models (with EB shrinkage rho_C over RHO_GRID + affine gauge)
        for sid in self._ordered_shared_ids():
            if ev_ledger.solve_count >= self.budget.max_solves_per_event:
                break
            s_entry = self.shared_models[sid]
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
                if ev_ledger.solve_count >= self.budget.max_solves_per_event:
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
                    relation_id=None,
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
                        "local_param_names": loc_free,
                        "expanded_param_names": fitted_g.expanded_param_names,
                        "params": fitted_g.fitted_params,
                        "param_bounds": fitted_g.param_bounds,
                        "rho_value": 1.0,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b = self._score_candidate_full_mdl(dom, br_g, x_train, y_train, s_o)
                    results.append(
                        {
                            "branch": br_g,
                            "rmse": fitted_g.train_rmse,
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

                rho_sel, q_eb_params, _ = run_eb_rho_selection(
                    eval_fn=_eb_eval,
                    x_mat=x_train,
                    y_vec=y_train,
                    s_o=s_o,
                    param_names=eb_pnames,
                    bounds=eb_bounds,
                    init_params=eb_init,
                    prior_mean=p_mean_full,
                    prior_prec_sqrt=r_full,
                    source_provenance_ids=frozenset(s_entry.get("provenance_evidence_ids") or ()),
                    target_evidence_ids=target_ev_ids,
                    ledger=ev_ledger,
                    budget=self.budget,
                )
                q_eb_full = {
                    **q_eb_params,
                    "loc_s": quantize_decoded_params({"loc_s": 1.0}, {"loc_s": (0.35, 2.5)})["loc_s"],
                }
                ev_ledger.candidate_eval_count += 1
                f_env_tr = {fn: x_train[:, idx] for idx, fn in enumerate(fnames)}
                y_eb = evaluate_grammar_ast(exp_ast, f_env_tr, q_eb_full, n_rows=n_rows)
                if np.all(np.isfinite(y_eb)):
                    rmse_eb = float(np.sqrt(np.mean((y_eb - y_train) ** 2)))
                    br_eb = {
                        "feature_names": fnames,
                        "role_map": rmap,
                        "fragment_ast": dom_frag,
                        "expanded_ast": exp_ast,
                        "expression": ast_to_expression(dom_frag),
                        "expanded_expression": ast_to_expression(exp_ast),
                        "shared_id": None,  # domain carries its own shrunk parameter vector
                        "template_id": s_entry.get("template_id"),
                        "local_param_names": eb_pnames,
                        "expanded_param_names": (*eb_pnames, "loc_s"),
                        "params": q_eb_full,
                        "param_bounds": {**eb_bounds, "loc_s": (0.35, 2.5)},
                        "rho_value": rho_sel,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b = self._score_candidate_full_mdl(
                        dom, br_eb, x_train, y_train, s_o, extra_rho_bits=RHO_GRID_CODE_BITS
                    )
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
            if ev_ledger.solve_count >= self.budget.max_solves_per_event or arch_idx >= 4:
                break
            ev_ledger.retrieval_count += 1
            if arch.get("kind") == "shared":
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
                    relation_id=None,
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
                        "local_param_names": (*a_pnames, *loc_free_a),
                        "expanded_param_names": fitted_a.expanded_param_names,
                        "params": fitted_a.fitted_params,
                        "param_bounds": fitted_a.param_bounds,
                        "rho_value": None,
                        "scope_guard": (),
                    }
                    j_tot, m_b, d_b = self._score_candidate_full_mdl(dom, br_a, x_train, y_train, s_o)
                    results.append(
                        {
                            "branch": br_a,
                            "rmse": fitted_a.train_rmse,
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
            neutral_state=self._build_neutral_proposer_state(dom),
            prior_ir=self.effective_prior_pkg,
            budget=self.budget,
            ledger=ev_ledger,
        )
        if not prop_sub.candidates:
            return None
        best_sub = prop_sub.candidates[0]
        sub_br = {
            "feature_names": fnames,
            "role_map": best_sub.role_map,
            "fragment_ast": best_sub.fragment_ast,
            "expanded_ast": best_sub.expanded_ast,
            "expression": best_sub.expression,
            "expanded_expression": best_sub.expanded_expression,
            "shared_id": best_sub.shared_id if best_sub.shared_id in self.shared_models else None,
            "template_id": best_sub.template_id,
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
        j_base, _, _ = self._score_candidate_full_mdl(dom, incumbent_entry, x_train, y_train, s_o)
        j_split, m_sp, d_sp = self._score_candidate_full_mdl(dom, combined_entry, x_train, y_train, s_o)
        if j_split < j_base:
            full_sq_err = float(np.sum(residuals[~mask] ** 2)) + float((best_sub.train_rmse ** 2) * int(np.sum(mask)))
            full_rmse = float(np.sqrt(full_sq_err / max(1, len(y_train))))
            return {
                "branch": combined_entry,
                "rmse": full_rmse,
                "total_bits": j_split,
                "model_bits": m_sp,
                "data_bits": d_sp,
                "used_symbolic_search": True,
                "k_free": len(best_sub.new_param_names),
                "shared_override": None,
            }
        return None

    def _build_neutral_proposer_state(self, domain: str) -> dict[str, Any]:
        return {
            "active_shared_models": {
                sid: {
                    "input_roles": list(s["input_roles"]),
                    "body_ast": s["body_ast"],
                    "expression": s["expression"],
                    "param_names": list(s["param_names"]),
                    "params": dict(s["params"]),
                    "param_bounds": {k: list(v) for k, v in s["param_bounds"].items()},
                }
                for sid, s in sorted(self.shared_models.items())
            },
            "retired_template_ids": list(registry_retired_templates_for_domain(self.prior_registry, domain)),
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
    ) -> dict[str, Any]:
        """Convert a fitted `CandidateProposalIR` into a scored flat entry (+ optional minted shared model)."""
        shared_override: tuple[str, dict[str, Any]] | None = None
        use_shared_id: str | None = cand.shared_id if (cand.shared_id in self.shared_models) else None
        frag_ast = cand.fragment_ast
        loc_pnames = cand.new_param_names
        params_q = dict(cand.fitted_params)
        bounds_q = dict(cand.param_bounds)

        # If a standalone fresh/prior proposal defines a reusable concept and n_train >= 10, mint/update shared entry
        if (
            use_shared_id is None
            and cand.proposed_concept_ast is not None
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
                    {"loc_s": 1.0, "loc_a": loc_a_val, "loc_c": loc_c_val},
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
                f_env = {fn: x_train[:, idx] for idx, fn in enumerate(cand.feature_names)}
                merged_m = {**c_params, **loc_q}
                y_m = evaluate_grammar_ast(exp_ast_m, f_env, merged_m, n_rows=len(y_train))
                if np.all(np.isfinite(y_m)):
                    rmse_m = float(np.sqrt(np.mean((y_m - y_train) ** 2)))
                    if rmse_m <= cand.train_rmse * 1.05 + 1e-4:
                        def _c_eval(x_in: np.ndarray, p_c: Mapping[str, float]) -> np.ndarray:
                            env_c = {fn: x_in[:, idx] for idx, fn in enumerate(cand.feature_names)}
                            return evaluate_grammar_ast(exp_ast_m, env_c, {**p_c, **loc_q}, n_rows=int(x_in.shape[0]))

                        r_c = estimate_source_precision_sqrt(_c_eval, x_train, c_params, c_pnames, s_o)
                        shared_override = (
                            mint_id,
                            {
                                "concept_id": mint_id,
                                "template_id": cand.template_id,
                                "input_roles": c_roles,
                                "body_ast": c_ast,
                                "expression": ast_to_expression(c_ast),
                                "param_names": c_pnames,
                                "params": c_params,
                                "param_bounds": c_bounds,
                                "prior_mean": dict(c_params),
                                "prior_precision_sqrt": r_c,
                                "provenance_evidence_ids": set(train_ev_ids),
                                "member_domains": [dom],
                                "mint_seq": self._shared_mint_counter,
                                "version": 1,
                            },
                        )
                        use_shared_id = mint_id
                        frag_ast = dom_frag_m
                        exp_ast_use = exp_ast_m
                        params_q = merged_m
                        bounds_q = {**c_bounds, "loc_s": (0.35, 2.5), "loc_a": (-15.0, 15.0), "loc_c": (-10.0, 10.0)}
                        loc_pnames = ("loc_s", "loc_a", "loc_c")
                        br_m = {
                            "feature_names": cand.feature_names,
                            "role_map": cand.role_map,
                            "fragment_ast": frag_ast,
                            "expanded_ast": exp_ast_use,
                            "expression": ast_to_expression(frag_ast),
                            "expanded_expression": ast_to_expression(exp_ast_use),
                            "shared_id": use_shared_id,
                            "template_id": cand.template_id,
                            "relation_id": cand.relation_id,
                            "local_param_names": loc_pnames,
                            "expanded_param_names": (*c_pnames, *loc_pnames),
                            "params": params_q,
                            "param_bounds": bounds_q,
                            "rho_value": None,
                            "scope_guard": cand.scope_guard,
                        }
                        j_tot, m_b, d_b = self._score_candidate_full_mdl(
                            dom, br_m, x_train, y_train, s_o, shared_override=shared_override
                        )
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

        br = {
            "feature_names": cand.feature_names,
            "role_map": cand.role_map,
            "fragment_ast": frag_ast,
            "expanded_ast": cand.expanded_ast,
            "expression": ast_to_expression(frag_ast),
            "expanded_expression": cand.expanded_expression,
            "shared_id": use_shared_id,
            "template_id": cand.template_id,
            "relation_id": cand.relation_id,
            "local_param_names": loc_pnames,
            "expanded_param_names": cand.expanded_param_names,
            "params": params_q,
            "param_bounds": bounds_q,
            "rho_value": None,
            "scope_guard": cand.scope_guard,
        }
        j_tot, m_b, d_b = self._score_candidate_full_mdl(dom, br, x_train, y_train, s_o)
        return {
            "branch": br,
            "rmse": cand.train_rmse,
            "total_bits": j_tot,
            "model_bits": m_b,
            "data_bits": d_b,
            "used_symbolic_search": (cand.proposal_source == "grammar_fresh"),
            "k_free": cand.total_fitted_dof,
            "shared_override": None,
        }

    def _step_single_observation(
        self,
        obs: WorldObservation,
        ev_ledger: U5ResourceLedger,
        *,
        common_bank: ProposerResult | None = None,
    ) -> dict[str, Any]:
        """Process one arriving public `WorldObservation` into `ev_ledger`."""
        validate_public_prefix_zero_leakage([obs], None, self.effective_prior_pkg)
        if self.oracle is not None and hasattr(self.oracle, "reveal_observation"):
            self.oracle.reveal_observation(obs)

        dom = obs.domain
        fnames = obs.feature_names
        tol = float(obs.tolerance)
        s_o = max(NOISE_SCALE_TO_TOL_RATIO * max(tol, 1e-6), 1e-6)
        x_batch = np.asarray(obs.x_rows, dtype=float)
        y_batch = np.asarray(obs.y_values, dtype=float)

        if dom not in self.domain_first_seen_order:
            self.domain_first_seen_order[dom] = len(self.domain_first_seen_order)

        # 1. Post-freeze assessment & return-episode cache check BEFORE mutating predictor!
        incumbent = self.domain_models.get(dom)
        if incumbent is not None and tuple(incumbent["feature_names"]) == fnames and len(y_batch) > 0:
            ev_ledger.candidate_eval_count += 1
            pred_inc = self.predict_domain_detailed(dom, fnames, x_batch)
            if pred_inc["status"] == "valid" and pred_inc["predictions"] is not None:
                y_inc = np.asarray(pred_inc["predictions"], dtype=float)
                inc_rmse = float(np.sqrt(np.mean((y_inc - y_batch) ** 2)))
                inc_residuals = y_batch - y_inc
                # Post-freeze verification for previously trial_grounded template on this domain
                if incumbent.get("template_id") and ev_ledger.verify_count < self.budget.max_verifies_per_event:
                    ev_ledger.verify_count += 1
                    g_dig = compute_scope_guard_digest(
                        _clauses_to_quarantine_guards(incumbent.get("scope_guard"), fnames)
                    )
                    if inc_rmse <= 1.25 * tol:
                        registry_record_promotion(
                            self.prior_registry,
                            template_id=str(incumbent["template_id"]),
                            guard_digest=g_dig,
                            domain=dom,
                            evidence_ids=(obs.evidence_id,),
                            frozen_params=incumbent.get("params") or {},
                            assessed_n=len(y_batch),
                            assessment_rmse=inc_rmse,
                            tolerance=tol,
                        )
                        self.verified_template_domains.add((str(incumbent["template_id"]), dom))
                coh_batch = check_regional_coherence_equivariant(x_batch, y_batch, inc_residuals, fnames, tol)
                has_coh = bool(coh_batch.get("triggered"))
                if inc_rmse <= 0.85 * tol and not has_coh and common_bank is None:
                    self.public_history.append(obs)
                    self.domain_observations.setdefault(dom, []).append(obs)
                    train_part, _, _ = deterministic_assessment_split(obs, min_batch_rows=self.budget.assessment_min_batch_rows, holdout_frac=self.budget.assessment_holdout_frac)
                    self.train_history.append(train_part)
                    self.domain_train_observations.setdefault(dom, []).append(train_part)
                    ev_ledger.no_external_proposal_events += 1
                    ev_ledger.no_symbolic_search_events += 1
                    ev_ledger.no_numerical_refit_events += 1
                    ev_ledger.no_active_query_events += 1
                    return {"domain": dom, "action": "cache_reuse", "rmse": inc_rmse}

        # 2. Internal Train / Assessment Split (R2-P1-03: assessment strictly hidden from fitting/proposer!)
        train_obs, assess_x, assess_y = deterministic_assessment_split(
            obs,
            min_batch_rows=self.budget.assessment_min_batch_rows,
            holdout_frac=self.budget.assessment_holdout_frac,
        )
        self.public_history.append(obs)
        self.domain_observations.setdefault(dom, []).append(obs)
        self.train_history.append(train_obs)
        self.domain_train_observations.setdefault(dom, []).append(train_obs)

        dom_train_list = [o for o in self.domain_train_observations[dom] if o.feature_names == fnames]
        x_train = np.vstack([np.asarray(o.x_rows, dtype=float) for o in dom_train_list])
        y_train = np.concatenate([np.asarray(o.y_values, dtype=float) for o in dom_train_list])
        row_ev_ids: set[str] = set()
        for o in dom_train_list:
            row_ev_ids.add(o.evidence_id)
            for rid in (o.observable_context.get("row_evidence_ids") or ()):
                row_ev_ids.add(str(rid))
        train_ev_ids = frozenset(row_ev_ids)
        n_total_dom = sum(len(o.y_values) for o in self.domain_observations[dom] if o.feature_names == fnames)

        scored_pool: list[dict[str, Any]] = []
        inc_residuals_tr: np.ndarray | None = None
        rmse_inc_tr: float = float("inf")

        # Retain incumbent score as fallback anchor
        if incumbent is not None and tuple(incumbent["feature_names"]) == fnames:
            j_inc, m_inc, d_inc = self._score_candidate_full_mdl(dom, incumbent, x_train, y_train, s_o)
            pred_tr = self.predict_domain_detailed(dom, fnames, x_train)
            if pred_tr["status"] == "valid" and pred_tr["predictions"] is not None:
                y_tr_inc = np.asarray(pred_tr["predictions"], dtype=float)
                inc_residuals_tr = y_train - y_tr_inc
                rmse_inc_tr = float(np.sqrt(np.mean(inc_residuals_tr ** 2)))
                scored_pool.append(
                    {
                        "branch": incumbent,
                        "rmse": rmse_inc_tr,
                        "total_bits": j_inc,
                        "model_bits": m_inc,
                        "data_bits": d_inc,
                        "used_symbolic_search": False,
                        "k_free": 0,
                        "shared_override": None,
                    }
                )

        # 3. Shared & Archived Transfer + Empirical-Bayes Shrinkage
        transfer_cands = self._try_shared_and_archived_transfer(
            dom, fnames, x_train, y_train, tol, s_o, train_ev_ids, ev_ledger
        )
        scored_pool.extend(transfer_cands)

        best_transfer_rmse = min((c["rmse"] for c in scored_pool), default=float("inf"))

        # 4. Shared Proposer (Mode A common bank or Mode B online search) when needed
        invoked_proposer = False
        prop_candidates: Sequence[CandidateProposalIR] = ()
        if common_bank is not None:
            invoked_proposer = True
            prop_candidates = common_bank.candidates
        elif best_transfer_rmse > 0.72 * tol and ev_ledger.solve_count < self.budget.max_solves_per_event:
            invoked_proposer = True
            prop_res = propose(
                public_prefix=self.train_history,
                neutral_state=self._build_neutral_proposer_state(dom),
                prior_ir=self.effective_prior_pkg,
                budget=self.budget,
                ledger=ev_ledger,
            )
            prop_candidates = prop_res.candidates

        for pc in prop_candidates:
            mat_c = self._materialize_proposer_candidate(dom, pc, x_train, y_train, s_o, train_ev_ids)
            scored_pool.append(mat_c)

        # 4b. Scoped Branch Carving when unified 1-branch models still leave a regional anomaly (`Event 5` / `Event 10`)
        best_unified_rmse = min((c["rmse"] for c in scored_pool), default=float("inf"))
        if best_unified_rmse > 0.85 * tol and ev_ledger.solve_count < self.budget.max_solves_per_event:
            base_for_split: dict[str, Any] | None = None
            res_for_split: np.ndarray | None = None
            if incumbent is not None and inc_residuals_tr is not None:
                base_for_split = incumbent
                res_for_split = inc_residuals_tr
            elif transfer_cands:
                best_tc = min(transfer_cands, key=lambda c: c["total_bits"])
                base_for_split = best_tc["branch"]
                f_env_tc = {fn: x_train[:, idx] for idx, fn in enumerate(fnames)}
                y_tc = evaluate_grammar_ast(base_for_split["expanded_ast"], f_env_tc, base_for_split["params"], n_rows=len(y_train))
                res_for_split = y_train - y_tc
            if base_for_split is not None and res_for_split is not None:
                split_cand = self._try_regional_scoped_split(
                    dom, base_for_split, fnames, x_train, y_train, res_for_split, tol, s_o, ev_ledger
                )
                if split_cand is not None:
                    scored_pool.append(split_cand)

        # Optional Active Query Disambiguation on scarce underdetermined episodes
        used_active_query = False
        if (
            len(y_train) <= 4
            and self.oracle is not None
            and len(scored_pool) >= 2
            and ev_ledger.solve_count + 2 <= self.budget.max_solves_per_event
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
                        q_mat = np.vstack([x_min + (0.35 + 0.30 * qi) * (x_max - x_min) for qi in range(n_q)])
                        f_env_q = {fn: q_mat[:, idx] for idx, fn in enumerate(fnames)}
                        b0 = (top2[0]["branch"].get("branches") or [top2[0]["branch"]])[-1]
                        b1 = (top2[1]["branch"].get("branches") or [top2[1]["branch"]])[-1]
                        p0_q = evaluate_grammar_ast(b0["expanded_ast"], f_env_q, b0["params"], n_rows=n_q)
                        p1_q = evaluate_grammar_ast(b1["expanded_ast"], f_env_q, b1["params"], n_rows=n_q)
                        if float(np.max(np.abs(p0_q - p1_q))) > 1.5 * tol:
                            if hasattr(self.oracle, "query"):
                                pre_c = self.ledger.active_query_calls
                                y_q_arr, _ = self.oracle.query(dom, q_mat)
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
                            )
                            self.domain_observations[dom].append(q_obs)
                            self.domain_train_observations[dom].append(q_obs)
                            x_train = np.vstack([x_train, q_mat])
                            y_train = np.concatenate([y_train, np.asarray(y_q, dtype=float)])
                            n_total_dom += n_q
                            for item in scored_pool:
                                j_new, m_new, d_new = self._score_candidate_full_mdl(
                                    dom, item["branch"], x_train, y_train, s_o, shared_override=item["shared_override"]
                                )
                                item["total_bits"], item["model_bits"], item["data_bits"] = j_new, m_new, d_new
                    except Exception:  # noqa: BLE001
                        pass

        # 5. Select Winner Under Normalized Two-Part Prefix Score + Exhaustion Fallback
        valid_pool = [c for c in scored_pool if math.isfinite(c["total_bits"])]
        if not valid_pool:
            if not invoked_proposer:
                ev_ledger.no_external_proposal_events += 1
                ev_ledger.no_symbolic_search_events += 1
            if not used_active_query:
                ev_ledger.no_active_query_events += 1
            return {"domain": dom, "action": "abstain", "rmse": None}

        valid_pool.sort(key=lambda c: (round(c["total_bits"], 6), round(c["rmse"], 8)))
        winner = valid_pool[0]

        # Commit shared model override if minted
        if winner["shared_override"] is not None:
            m_id, m_entry = winner["shared_override"]
            if m_id in self.shared_models:
                self.archived_models = [*self.archived_models, {"kind": "shared", **deepcopy(self.shared_models[m_id])}][-_MAX_FLAT_ARCHIVE_LEN:]
            self.shared_models[m_id] = m_entry
            self._shared_mint_counter += 1

        # Archive old domain model & commit winning domain model
        if dom in self.domain_models and winner["branch"] is not incumbent:
            self.archived_models = [*self.archived_models, {"kind": "domain", **deepcopy(self.domain_models[dom])}][-_MAX_FLAT_ARCHIVE_LEN:]

        win_br = deepcopy(winner["branch"])
        k_free = int(winner["k_free"])
        certified_closure = bool(
            (not winner["used_symbolic_search"])
            and (not invoked_proposer)
            and n_total_dom >= max(k_free + 2, CERTIFIED_CLOSURE_MIN_BASE)
            and winner["rmse"] <= tol
        )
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

        # 6. Post-Freeze Internal Holdout Assessment & Prior Quarantine Lifecycle Updates (P0-06 & R2-P1-03)
        top_leaf = dom_record["branches"][-1]
        win_tmpl = top_leaf.get("template_id")
        win_g_dig = compute_scope_guard_digest(
            _clauses_to_quarantine_guards(top_leaf.get("scope_guard"), fnames)
        )
        if win_tmpl:
            sh_m = self.shared_models.get(str(top_leaf.get("shared_id") or ""))
            p_mean_seq = (
                [float(sh_m["prior_mean"][p]) for p in sh_m["param_names"]]
                if (sh_m and sh_m.get("prior_mean"))
                else None
            )
            p_prec_mat = sh_m.get("prior_precision_sqrt") if sh_m else None
            registry_record_trial(
                self.prior_registry,
                template_id=str(win_tmpl),
                guard_digest=win_g_dig,
                domain=dom,
                frozen_params=top_leaf.get("params") or {},
                provenance_ids=train_ev_ids,
                posterior_mean=p_mean_seq,
                posterior_prec_sqrt=p_prec_mat,
                rho_value=float(top_leaf.get("rho_value") or 0.0),
            )
            if assess_x.shape[0] >= 2 and ev_ledger.verify_count < self.budget.max_verifies_per_event:
                ev_ledger.verify_count += 1
                pred_ass = self.predict_domain_detailed(dom, fnames, assess_x)
                if pred_ass["status"] == "valid" and pred_ass["predictions"] is not None:
                    ass_rmse = float(np.sqrt(np.mean((np.asarray(pred_ass["predictions"], dtype=float) - assess_y) ** 2)))
                    if ass_rmse <= 1.35 * tol:
                        registry_record_promotion(
                            self.prior_registry,
                            template_id=str(win_tmpl),
                            guard_digest=win_g_dig,
                            domain=dom,
                            evidence_ids=(obs.evidence_id,),
                            frozen_params=top_leaf.get("params") or {},
                            assessed_n=int(assess_x.shape[0]),
                            assessment_rmse=ass_rmse,
                            tolerance=tol,
                            rho_value=float(top_leaf.get("rho_value") or 0.0),
                        )
                        self.verified_template_domains.add((str(win_tmpl), dom))
                    elif ass_rmse <= 2.2 * tol:
                        registry_record_unsupported(
                            self.prior_registry,
                            template_id=str(win_tmpl),
                            guard_digest=win_g_dig,
                            domain=dom,
                            reason="indistinguishable_on_holdout",
                        )
            elif n_total_dom < self.budget.assessment_min_batch_rows:
                registry_record_unsupported(
                    self.prior_registry,
                    template_id=str(win_tmpl),
                    guard_digest=win_g_dig,
                    domain=dom,
                    reason="scarce_sample_below_assessment_floor",
                )

        # Equal prior rejection & false-relation revocation on abundant domain data (P0-02 fairness!)
        if self.effective_prior_pkg is not None and len(y_train) >= 12 and winner["rmse"] <= 1.25 * tol:
            for rel in self.effective_prior_pkg.relations:
                if rel.target_domain_hint != dom or self.prior_registry.is_relation_revoked(rel.relation_id):
                    continue
                rel_tids = {rel.source_template_id, *([rel.target_template_id] if rel.target_template_id else [])}
                if str(win_tmpl or "") not in rel_tids:
                    fail_cut = max(1.45 * tol, winner["rmse"] + 0.45 * tol)
                    inc_leaves = incumbent.get("branches") or [incumbent] if incumbent is not None else []
                    inc_used_rel = bool(
                        inc_leaves
                        and (
                            inc_leaves[-1].get("relation_id") == rel.relation_id
                            or inc_leaves[-1].get("template_id") in rel_tids
                        )
                        and rmse_inc_tr > fail_cut
                    )
                    rel_failed = (
                        inc_used_rel
                        or any((pc.template_id in rel_tids and pc.train_rmse > fail_cut) for pc in prop_candidates)
                        or any(
                            (tc["branch"].get("template_id") in rel_tids and tc["rmse"] > fail_cut)
                            for tc in transfer_cands
                        )
                    )
                    if rel_failed:
                        registry_revoke_relation(
                            self.prior_registry,
                            rel.relation_id,
                            train_ev_ids,
                            reason="falsified_candidate_analogy_on_abundant_batch",
                        )

            for pc in prop_candidates:
                if pc.proposal_source == "prior_template" and pc.template_id and pc.train_rmse > 2.5 * tol:
                    if (pc.template_id, dom) in self.verified_template_domains:
                        high_u_guard = [{"feature_idx": 0, "op": ">", "threshold": float(np.median(x_train[:, 0]))}]
                        high_dig = compute_scope_guard_digest(high_u_guard)
                        registry_record_retirement(
                            self.prior_registry,
                            template_id=pc.template_id,
                            guard_digest=high_dig,
                            domain=dom,
                            evidence_ids=train_ev_ids,
                            params=pc.fitted_params,
                            reason="high_field_scope_exceeded_low_field_preserved",
                        )
                    elif not pc.relation_id:
                        pc_g_dig = compute_scope_guard_digest(
                            _clauses_to_quarantine_guards(pc.scope_guard, fnames)
                        )
                        registry_record_retirement(
                            self.prior_registry,
                            template_id=pc.template_id,
                            guard_digest=pc_g_dig,
                            domain=dom,
                            evidence_ids=train_ev_ids,
                            params=pc.fitted_params,
                            reason="falsified_on_domain_scope",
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
            "action": "updated",
            "rmse": winner["rmse"],
            "total_bits": winner["total_bits"],
            "certified_closure": certified_closure,
        }

    def step(
        self,
        obs_or_batch: Any,
        *,
        common_bank: ProposerResult | None = None,
        common_bank_ledger: U5ResourceLedger | None = None,
    ) -> dict[str, Any]:
        """Process one public observation or `U5PublicDomainBatch` under per-event resource invariants."""
        from .u5_tree_engine import coerce_to_world_observation

        obs = coerce_to_world_observation(obs_or_batch, len(self.public_history))
        ev_ledger = U5ResourceLedger()
        if common_bank_ledger is not None:
            ev_ledger.merge_from(common_bank_ledger)
        out = self._step_single_observation(obs, ev_ledger, common_bank=common_bank)
        ev_ledger.assert_invariants(self.budget, per_event=True)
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
        self.event_ledgers.append(ev_ledger)
        self.ledger.merge_from(ev_ledger)
        return {
            "event_idx": int(event.event_idx),
            "batches": batch_outputs,
            "ledger": ev_ledger.to_dict(),
        }
