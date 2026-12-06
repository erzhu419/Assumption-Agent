"""M11.2 — Unified Dialectical Revision Engine, GlobalConsistencyGate & 5-Arm Ablation Controller.

Implements the full dialectical theory evolution loop:
  `H_{t+1} = argmin_{H' in N(H_t)} [ L_history(H') + L_new(H') + lambda * L(H') + mu * C(H_t -> H') ]`
  subject to hard per-obligation historical retention `forall i in Omega_validated: ell_i(H') <= eps_i`.

Operators competing in one unified arena (gated cleanly across the 5 ablation arms):
  - `Reuse` / `NoChange` (zero-edit explanation reuse & anti-overfitting noise immunity)
  - `LocalRefit` / `AncestorReweight` (tolerance-weighted least-squares parameter updates)
  - `Specialize` (multi-feature quantile & 2-clause conjunctive regime branching)
  - `Generalize` (upward synthesis of polynomial transition laws, Michaelis-Menten rational saturation,
    and composite dimensionless invariants `(x0*x1)/x2` / `(x0*x1*x2)/x3`, gated by live data-driven
    `ConservativeExtensionCert` with anti-bloat MDL enforcement)
  - `Reground` (interventional causal premise replacement via `partial_corr_xy_given_z` + M6
    `verify_retroactive_projection_certificate`, demoting past spurious laws to `limiting_case`)
  - `Unify` (cross-domain AST skeleton anti-unification & `HorizontalWormholeEdge` transfer)
  - `Collapse` (structural compression retiring redundant branches once unified)
  - `Merge` / `Rewire` (M10-style sibling scope merge & additive residual composition)
  - `AcquireObservation` (active query disambiguation maximizing `|f_1(x) - f_2(x)|` when top theories tie)
"""

from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, permutations, product
import math
import time
from typing import Any, Callable, Sequence
import weakref

import numpy as np
from scipy.optimize import least_squares, lsq_linear, minimize_scalar

# Ephemeral per-step proposal-generator memo table keyed by `id(engine)` (never touches `engine.__dict__`).
_U4_STEP_PROPOSAL_CACHE: dict[int, dict[tuple[Any, ...], list[Any]]] = {}

DEFERRED_ADOPTION_POLICY_VERSIONS: frozenset[str] = frozenset(
    {"legacy_1d_v1", "u5_multi_arity_upgrade_v1"}
)
DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION: str = "legacy_1d_v1"
DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT: int = 8
MAX_DEFERRED_ADOPTION_CACHE_SIZE: int = 4096
DEFERRED_ADOPTION_STATS_KEYS: tuple[str, ...] = (
    "events",
    "attempts",
    "cache_hits",
    "proposals_emitted",
    "stale_concept_upgrades_emitted",
    "rejected_tangent",
    "rejected_stability",
    "rejected_no_gain",
)
# Per-engine telemetry and bounded attempt cache stored off `engine.__dict__` so M12 exact replay
# attribute whitelists (`m12_replay_kernel.py`) remain 100% clean.
_ENGINE_DEFERRED_ADOPTION_STATS: "weakref.WeakKeyDictionary[Any, dict[str, int]]" = (
    weakref.WeakKeyDictionary()
)
_ENGINE_DEFERRED_ADOPTION_CACHE: "weakref.WeakKeyDictionary[Any, dict[tuple[str, str, str, str, str], bool]]" = (
    weakref.WeakKeyDictionary()
)

from .m6_causal_wormhole_sandbox import (
    partial_corr_xy_given_z,
    verify_retroactive_projection_certificate,
)
from .m11_contracts import (
    ActiveQueryOracleFn,
    CONCEPT_PROPOSAL_MODES,
    ConceptContract,
    ConservativeExtensionCert,
    DEFAULT_PUBLIC_NOISE_SCALE_RATIO,
    ExplanationObligation,
    FORBIDDEN_OBSERVATION_KEYS,
    GeneralizedWormhole,
    M11_ABLATION_ARMS,
    M11_ACTION_SPACE,
    M11_LEGACY_ACTION_SPACE,
    M11_REQUIRED_PROMOTION_RELATIONS,
    M11StepReport,
    PARAMETER_GAUGE_VERSION,
    ParameterSupportSummary,
    PredictionResult,
    RevisionBlanketResult,
    RevisionDecisionView,
    SharedDependencyEvidence,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    U4_EPISTEMIC_TIERS,
    UNIFIED_NLL_MDL_MODE,
    WorldObservation,
    canonical_json_hash,
    is_certificate_currently_valid,
)
from .m11_revision_blanket import (
    ConflictDiagnosis,
    ContradictionEngine,
    DynamicRevisionBlanket,
    compute_selective_propagation_sets,
    _obligation_passes_retention,
)
from .m11_theory_state import (
    GlobalTheoryState,
    RevisionTransaction,
    measurement_component_representatives,
    unique_measurement_indices,
    _rewrite_ast_names,
    _unique_input_support,
    analyze_parameter_identifiability,
    build_feature_env,
    build_reference_gauge,
    canonical_node_source_roles,
    canonicalize_basis_skeleton,
    compute_observation_noise_scale,
    estimate_node_lipschitz_bound,
    _STRICT_DENOM_EPS,
    _compile_basis_term,
    evaluate_basis_matrix,
    evaluate_basis_term,
    evaluate_scope_guard_mask,
    extract_basis_variables,
    extract_called_concepts,
    extract_node_called_concepts,
    fit_joint_shared_mechanism,
    fit_symbolic_mechanism,
    fit_symbolic_regularized,
    pullback_scope_guard_affine,
    resolve_canonical_wormhole_bindings,
    select_canonical_reference_domain,
)


ARM_ALLOWED_ACTIONS: dict[str, tuple[str, ...]] = {
    "FlatArchive": ("NoChange", "Reuse", "LocalRefit"),
    "GrowingTree": ("NoChange", "Reuse", "LocalRefit", "Specialize"),
    "FixedGraph": ("NoChange", "Reuse", "LocalRefit", "AncestorReweight"),
    "WormholeDAG": ("NoChange", "Reuse", "LocalRefit", "AncestorReweight", "Specialize", "Unify", "Merge"),
    "EqualExprLocal": ("NoChange", "LocalRefit", "Specialize"),
    "FullHegel": M11_LEGACY_ACTION_SPACE,
}

INTRINSIC_ACTION_COSTS: dict[str, float] = {
    "Reuse": 0.0,
    "NoChange": 0.0,
    "Collapse": 0.15,
    "Unify": 0.20,
    "LocalRefit": 0.30,
    "AncestorReweight": 0.35,
    "Merge": 0.45,
    "Rewire": 0.55,
    "Reground": 0.75,
    "Specialize": 1.00,
    "Generalize": 1.40,
    "AcquireObservation": 1.50,
    "InventOperator": 1.55,
}

MAX_COMPACT_BASIS_TERMS: int = 5
MAX_COMPACT_NODE_MDL_BITS: float = 100.0


def _domain_pullback_envelope_probes(x_cat: np.ndarray) -> np.ndarray:
    """Build universal strictly-causal domain-of-definition pullback probes around observed covariates.

    Preserves positivity on strictly positive physical axes (`lo > 0 -> 0.25 * lo`), keeps zero-anchored
    axes at `0.0`, and expands signed axes symmetrically so singular primitives (`log1p`, `sqrt`, `/`
    under affine wormhole pullback) are caught before candidate admission.
    """
    arr = np.asarray(x_cat, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.zeros((0, arr.shape[1] if arr.ndim == 2 else 0), dtype=float)
    d = arr.shape[1]
    lo = np.min(arr, axis=0).astype(float, copy=True)
    hi = np.max(arr, axis=0).astype(float, copy=True)
    for j in range(d):
        span_j = max(float(hi[j] - lo[j]), abs(float(hi[j])), abs(float(lo[j])), 1e-6)
        if lo[j] < 0.0:
            lo[j] = min(float(lo[j]) - 0.15 * span_j, -1.25)
            hi[j] = max(float(hi[j]) + 0.15 * span_j, 1.25)
        else:
            if lo[j] > 0.0:
                lo[j] = 0.25 * float(lo[j])
            hi[j] = float(hi[j]) + 0.15 * span_j
    if d <= 4:
        corners = np.asarray(list(product(*((float(lo[j]), float(hi[j])) for j in range(d)))), dtype=float)
    else:
        corners = np.vstack([lo, hi])
    mid = 0.5 * (lo + hi)
    blocks: list[np.ndarray] = [corners]
    for j in range(d):
        if hi[j] > lo[j]:
            grid = np.repeat(mid.reshape(1, -1), 17, axis=0)
            grid[:, j] = np.linspace(float(lo[j]), float(hi[j]), 17)
            blocks.append(grid)
    return np.vstack(blocks)


@dataclass
class CandidateProposal:
    """One proposed revised `GlobalTheoryState` ready for `GlobalConsistencyGate` adjudication."""

    action: str
    candidate_theory: GlobalTheoryState
    primary_node_id: str
    parent_node_ids: list[str] = field(default_factory=list)
    certificate: ConservativeExtensionCert | None = None
    blanket: RevisionBlanketResult | None = None
    reverified_obligations: dict[str, ExplanationObligation] = field(default_factory=dict)
    gate_passed: bool = False
    gate_reason: str = ""
    new_rmse: float = float("inf")
    history_loss: float = float("inf")
    new_loss: float = float("inf")
    mdl_bits: float = float("inf")
    objective_score: float = float("inf")
    unresolved_loss: float = 0.0
    verification_results: dict[str, ExplanationObligation] = field(default_factory=dict)
    overfit_penalty: float = 0.0
    k_free_target: int = 0
    donor_support_rows: int = 0
    effective_mdl_bits: float = float("inf")
    requested_operation: str = ""
    effective_operation: str = ""

    @property
    def obligation_predictions(self) -> dict[str, PredictionResult]:
        return {
            eid: obligation.prediction_result for eid, obligation in self.verification_results.items()
            if obligation.prediction_result is not None
        }


def _observation_passed(obligation: ExplanationObligation) -> bool:
    return obligation.is_currently_validated


def _symbolic_input_roles(mechanism: SymbolicMechanism) -> list[str]:
    parameters = set(mechanism.linear_parameters) | set(mechanism.nonlinear_parameters)
    return [name for name in extract_basis_variables([mechanism.expression]) if name not in parameters]


def _is_shared_symbolic_node(node: TheoryNode) -> bool:
    return bool(node.metadata.get("symbolic_mechanism")) and (
        node.domain in {"*", "global"} or bool(node.child_node_ids or node.wormhole_peer_ids)
        or len(node.metadata.get("domain_role_maps") or {}) >= 2
    )


def _observation_columns(batch: WorldObservation, names: tuple[str, ...]) -> np.ndarray:
    columns = [batch.feature_names.index(name) for name in names]
    rows = np.asarray(batch.x_rows, dtype=float).reshape(len(batch.x_rows), len(batch.feature_names))
    return rows[:, columns]


def _promotion_declined(theory: GlobalTheoryState, obs: WorldObservation, cert: ConservativeExtensionCert) -> bool:
    if cert.approved:
        return False
    theory.verification_receipts.record(
        "rejected_candidate_work", evidence_id=obs.evidence_id, candidate_id=cert.candidate_node_id,
        stage="promotion_certificate", reason=cert.reason,
    )
    return True


# ============================================================================
# Numerical Fitting & Parsimonious Basis Discovery Primitives
# ============================================================================


def _weighted_ridge_solve(
    design: np.ndarray,
    y: np.ndarray,
    sample_weights: np.ndarray | None = None,
    ridge: float = 1e-8,
) -> np.ndarray:
    n, p = design.shape
    if n == 0 or p == 0:
        return np.zeros(p, dtype=float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if sample_weights is not None:
            sw = np.sqrt(np.maximum(sample_weights, 1e-12)).reshape(-1, 1)
            a_mat = design * sw
            b_vec = y * sw.ravel()
        else:
            a_mat = design
            b_vec = y
        if not (np.isfinite(a_mat).all() and np.isfinite(b_vec).all()):
            return np.full(p, np.nan, dtype=float)
        gram = a_mat.T @ a_mat + ridge * np.eye(p, dtype=float)
        rhs = a_mat.T @ b_vec
        if not (np.isfinite(gram).all() and np.isfinite(rhs).all()):
            return np.full(p, np.nan, dtype=float)
        try:
            w = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            w = np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]
    return np.asarray(w, dtype=float)


def _fit_basis_across_batches(
    basis_terms: list[str],
    batches: list[WorldObservation],
    feature_role_map: dict[str, str] | None = None,
    ridge: float = 1e-8,
    *,
    concept_registry: dict[str, ConceptContract] | None = None,
    concept_param_bindings: dict[str, dict[str, float]] | None = None,
) -> tuple[list[float], list[float], float]:
    """Fit `basis_terms` across multiple obligations via tolerance-normalized weighted least squares.

    Returns `(weights, per_batch_rmses, max_rmse_to_tol_ratio)`.
    """
    batches = [batch for batch in batches if batch.x_rows]
    if not batches or not basis_terms:
        return [0.0 for _ in basis_terms], [], float("inf")

    design_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    weight_blocks: list[np.ndarray] = []

    for b_obs in batches:
        x_b = np.asarray(b_obs.x_rows, dtype=float)
        if x_b.ndim == 1:
            x_b = x_b.reshape(1, -1)
        y_b = np.asarray(b_obs.y_values, dtype=float)
        try:
            phi_b = evaluate_basis_matrix(
                basis_terms,
                b_obs.feature_names,
                x_b,
                feature_role_map=feature_role_map,
                concept_registry=concept_registry,
                concept_param_bindings=concept_param_bindings,
            )
        except (FloatingPointError, KeyError, ValueError, SyntaxError):
            return [], [], float("inf")
        tol_b = max(float(b_obs.tolerance), 1e-5)
        # Weight each batch so normalized squared error `(RMSE_b / tol_b)^2` contributes equally
        w_row = 1.0 / ((tol_b**2) * float(max(1, x_b.shape[0])))
        design_blocks.append(phi_b)
        y_blocks.append(y_b)
        weight_blocks.append(np.full(x_b.shape[0], w_row, dtype=float))

    if not design_blocks:
        return [0.0 for _ in basis_terms], [], float("inf")

    phi_all = np.vstack(design_blocks)
    y_all = np.concatenate(y_blocks)
    sw_all = np.concatenate(weight_blocks)
    w_vec = _weighted_ridge_solve(phi_all, y_all, sample_weights=sw_all, ridge=ridge)
    if not np.isfinite(w_vec).all():
        return [0.0 for _ in basis_terms], [], float("inf")

    rmses: list[float] = []
    ratios: list[float] = []
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        for phi_b, y_b, b_obs in zip(design_blocks, y_blocks, batches):
            pred_b = phi_b @ w_vec
            if not np.isfinite(pred_b).all():
                return [0.0 for _ in basis_terms], [], float("inf")
            diff_b = y_b - pred_b
            if not np.isfinite(diff_b).all():
                return [0.0 for _ in basis_terms], [], float("inf")
            mse_b = float(np.mean(diff_b ** 2))
            if math.isfinite(mse_b):
                rmse_b = float(np.sqrt(mse_b))
            else:
                scale_b = float(np.max(np.abs(diff_b)))
                if not math.isfinite(scale_b):
                    return [0.0 for _ in basis_terms], [], float("inf")
                if scale_b == 0.0:
                    rmse_b = 0.0
                else:
                    scaled_b = diff_b / scale_b
                    rmse_b = scale_b * math.sqrt(float(np.mean(scaled_b * scaled_b)))
            tol_v = max(float(b_obs.tolerance), 1e-6)
            ratio_b = rmse_b / tol_v
            if not (math.isfinite(rmse_b) and math.isfinite(ratio_b)):
                return [0.0 for _ in basis_terms], [], float("inf")
            rmses.append(rmse_b)
            ratios.append(ratio_b)

    max_ratio = max(ratios) if ratios else float("inf")
    return [float(v) for v in w_vec], rmses, max_ratio


def _prune_redundant_intercept(
    basis_terms: list[str],
    batches: list[WorldObservation],
    feature_role_map: dict[str, str] | None = None,
) -> tuple[list[str], list[float], list[float], float]:
    """Drop `"1"` intercept if zero-intercept law maintains accuracy and reduces MDL."""
    w_full, rmses_full, max_r_full = _fit_basis_across_batches(basis_terms, batches, feature_role_map=feature_role_map)
    if "1" in basis_terms and len(basis_terms) > 1:
        no_one = [t for t in basis_terms if t != "1"]
        w_sub, rmses_sub, max_r_sub = _fit_basis_across_batches(no_one, batches, feature_role_map=feature_role_map)
        if max_r_sub <= min(0.92, max_r_full + 0.08):
            return no_one, w_sub, rmses_sub, max_r_sub
    return basis_terms, w_full, rmses_full, max_r_full


def _select_initial_linear_basis(obs: WorldObservation) -> tuple[list[str], list[float]]:
    """Select parsimonious linear initial hypothesis for a new domain (zero nonlinear invention)."""
    x_arr = np.asarray(obs.x_rows, dtype=float)
    if x_arr.ndim == 1:
        x_arr = x_arr.reshape(1, -1)
    y_arr = np.asarray(obs.y_values, dtype=float)
    fnames = list(obs.feature_names)
    d = len(fnames)
    if d == 0 or x_arr.shape[0] == 0:
        mean_y = float(np.mean(y_arr)) if y_arr.size > 0 else 0.0
        return ["1"], [mean_y]

    # Evaluate single-feature linear hypotheses `["1", f_j]`
    single_fits: list[tuple[int, str, list[str], list[float], float, float]] = []
    tot_var = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    for j, fj in enumerate(fnames):
        terms_j, w_j, rmses_j, _ = _prune_redundant_intercept(["1", fj], [obs])
        rmse_j = rmses_j[0] if rmses_j else float("inf")
        r2_j = 0.0 if tot_var < 1e-12 else max(0.0, 1.0 - (rmse_j**2 * y_arr.size) / tot_var)
        single_fits.append((j, fj, terms_j, w_j, rmse_j, r2_j))

    best_single = min(single_fits, key=lambda item: item[4])
    first_single = single_fits[0]

    # Parsimonious primary-coordinate rule under strong collinearity (`|corr(f_0, f_best)| >= 0.90`):
    # When surface coordinate `f_0` is strongly collinear with `f_best` and already explains `obs` well
    # within `0.80 * tolerance` (`R^2 >= 0.92`), adopt `f_0` until interventional/regime evidence refutes it.
    if best_single[0] != 0 and x_arr.shape[0] >= 5:
        x0 = x_arr[:, 0]
        xb = x_arr[:, best_single[0]]
        if float(np.std(x0)) > 1e-9 and float(np.std(xb)) > 1e-9:
            corr_0b = abs(float(np.corrcoef(x0, xb)[0, 1]))
        else:
            corr_0b = 0.0
        if (
            corr_0b >= 0.90
            and first_single[4] <= 0.82 * obs.tolerance
            and first_single[5] >= 0.92
            and best_single[4] >= 0.20 * first_single[4]
        ):
            return first_single[2], first_single[3]

    if best_single[4] <= 0.88 * obs.tolerance:
        return best_single[2], best_single[3]

    # Greedy multi-feature linear subset up to min(d, 4)
    chosen: list[str] = [best_single[1]]
    remaining = [f for f in fnames if f != best_single[1]]
    cur_terms, cur_w, cur_rmses, _ = _prune_redundant_intercept(["1", *chosen], [obs])
    cur_rmse = cur_rmses[0]

    while remaining and len(chosen) < min(d, 4) and cur_rmse > 0.70 * obs.tolerance:
        best_next: tuple[str, list[str], list[float], float] | None = None
        for cand_f in remaining:
            t_try, w_try, r_try, _ = _prune_redundant_intercept(["1", *chosen, cand_f], [obs])
            if best_next is None or r_try[0] < best_next[3]:
                best_next = (cand_f, t_try, w_try, r_try[0])
        if best_next is None or best_next[3] >= cur_rmse * 0.92:
            break
        chosen.append(best_next[0])
        remaining.remove(best_next[0])
        cur_terms, cur_w, cur_rmse = best_next[1], best_next[2], best_next[3]

    return cur_terms, cur_w


def _fit_saturation_basis(
    batches: list[WorldObservation],
    variable: str,
    *,
    use_abs: bool,
    leading_terms: tuple[str, ...] = (),
    trailing_terms: tuple[str, ...] = (),
    role_map: dict[str, str] | None = None,
) -> tuple[list[str], list[float], float]:
    """Profile out linear weights and refine the best geometric-grid rate."""
    rates = np.geomspace(0.02, 20.0, 65)
    denominator_var = f"abs({variable})" if use_abs else variable
    present = [batch for batch in batches if batch.x_rows]
    if not present:
        term = f"({variable} / (1.0 + {float(rates[0])} * {denominator_var}))"
        terms = [*leading_terms, term, *trailing_terms]
        return terms, [0.0 for _ in terms], float("inf")

    # Precompute constant columns (`variable`, `denominator_var`, leading/trailing terms, y, weights) ONCE
    # instead of re-parsing unique float-formatted AST strings ~85 times per call.
    x_var_blocks: list[np.ndarray] = []
    denom_blocks: list[np.ndarray] = []
    lead_blocks: list[np.ndarray] = []
    trail_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    weight_blocks: list[np.ndarray] = []
    tols: list[float] = []
    lengths: list[int] = []
    precompute_ok = True
    try:
        for b_obs in present:
            x_b = np.asarray(b_obs.x_rows, dtype=float)
            if x_b.ndim == 1:
                x_b = x_b.reshape(1, -1)
            y_b = np.asarray(b_obs.y_values, dtype=float)
            v_col = evaluate_basis_matrix([variable], b_obs.feature_names, x_b, feature_role_map=role_map)[:, 0]
            d_col = np.abs(v_col) if use_abs else v_col
            if leading_terms:
                lead_blocks.append(evaluate_basis_matrix(list(leading_terms), b_obs.feature_names, x_b, feature_role_map=role_map))
            if trailing_terms:
                trail_blocks.append(evaluate_basis_matrix(list(trailing_terms), b_obs.feature_names, x_b, feature_role_map=role_map))
            x_var_blocks.append(v_col)
            denom_blocks.append(d_col)
            y_blocks.append(y_b)
            tol_b = max(float(b_obs.tolerance), 1e-5)
            w_row = 1.0 / ((tol_b**2) * float(max(1, x_b.shape[0])))
            weight_blocks.append(np.full(x_b.shape[0], w_row, dtype=float))
            tols.append(max(float(b_obs.tolerance), 1e-6))
            lengths.append(int(x_b.shape[0]))
    except (FloatingPointError, KeyError, ValueError, SyntaxError):
        precompute_ok = False

    def fit_exact(rate: float) -> tuple[list[str], list[float], float]:
        term = f"({variable} / (1.0 + {float(rate)} * {denominator_var}))"
        terms = [*leading_terms, term, *trailing_terms]
        weights, _, ratio = _fit_basis_across_batches(terms, batches, feature_role_map=role_map)
        return terms, weights, ratio

    if not precompute_ok:
        grid_fits = [fit_exact(float(rate)) for rate in rates]
        best_index = min(range(len(rates)), key=lambda index: grid_fits[index][2])
        if not math.isfinite(grid_fits[best_index][2]):
            return grid_fits[best_index]
        lo, hi = rates[max(0, best_index - 1)], rates[min(len(rates) - 1, best_index + 1)]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            refined = minimize_scalar(lambda rate: fit_exact(float(rate))[2], bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
        return min(grid_fits[best_index], fit_exact(float(refined.x)), key=lambda result: result[2])

    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        x_var_all = np.concatenate(x_var_blocks)
        denom_all = np.concatenate(denom_blocks)
        y_all = np.concatenate(y_blocks)
        sw_all = np.concatenate(weight_blocks)
        sqrt_sw = np.sqrt(np.maximum(sw_all, 1e-12)).reshape(-1, 1)
        y_sw = y_all * sqrt_sw.ravel()
    if not (np.isfinite(sqrt_sw).all() and np.isfinite(y_sw).all()):
        grid_fits = [fit_exact(float(rate)) for rate in rates]
        best_index = min(range(len(rates)), key=lambda index: grid_fits[index][2])
        if not math.isfinite(grid_fits[best_index][2]):
            return grid_fits[best_index]
        lo, hi = rates[max(0, best_index - 1)], rates[min(len(rates) - 1, best_index + 1)]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            refined = minimize_scalar(lambda rate: fit_exact(float(rate))[2], bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
        return min(grid_fits[best_index], fit_exact(float(refined.x)), key=lambda result: result[2])
    lead_mat = np.vstack(lead_blocks) if leading_terms else None
    trail_mat = np.vstack(trail_blocks) if trailing_terms else None
    n_lead = len(leading_terms)
    n_trail = len(trailing_terms)
    p_dim = n_lead + 1 + n_trail
    phi_buf = np.empty((x_var_all.shape[0], p_dim), dtype=float)
    if lead_mat is not None:
        phi_buf[:, :n_lead] = lead_mat
    if trail_mat is not None:
        phi_buf[:, n_lead + 1 :] = trail_mat
    eye_ridge = 1e-8 * np.eye(p_dim, dtype=float)
    slices: list[tuple[int, int, np.ndarray, float]] = []
    pos = 0
    for ln, y_b, tol_v in zip(lengths, y_blocks, tols):
        slices.append((pos, pos + ln, y_b, tol_v))
        pos += ln

    def ratio_for_rate(rate: float) -> float:
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            denom = 1.0 + float(rate) * denom_all
            if (not np.isfinite(denom).all()) or (np.abs(denom) < _STRICT_DENOM_EPS).any():
                return float("inf")
            sat = np.divide(x_var_all, denom)
            if not np.isfinite(sat).all():
                return float("inf")
            phi_buf[:, n_lead] = sat
            a_mat = phi_buf * sqrt_sw
            if not np.isfinite(a_mat).all():
                return float("inf")
            gram = a_mat.T @ a_mat + eye_ridge
            rhs = a_mat.T @ y_sw
            if not (np.isfinite(gram).all() and np.isfinite(rhs).all()):
                return float("inf")
            try:
                w_vec = np.linalg.solve(gram, rhs)
            except np.linalg.LinAlgError:
                w_vec = np.linalg.lstsq(a_mat, y_sw, rcond=None)[0]
            pred_all = phi_buf @ w_vec
            if not np.isfinite(pred_all).all():
                return float("inf")
            max_r = 0.0
            for s_lo, s_hi, y_b, tol_v in slices:
                diff = y_b - pred_all[s_lo:s_hi]
                if not np.isfinite(diff).all():
                    return float("inf")
                mse = float(np.mean(diff * diff))
                if math.isfinite(mse):
                    rmse_v = math.sqrt(mse)
                else:
                    scale_v = float(np.max(np.abs(diff)))
                    if not math.isfinite(scale_v):
                        return float("inf")
                    rmse_v = 0.0 if scale_v == 0.0 else scale_v * math.sqrt(float(np.mean((diff / scale_v) ** 2)))
                r_val = rmse_v / tol_v
                if not math.isfinite(r_val):
                    return float("inf")
                if r_val > max_r:
                    max_r = r_val
            return max_r

    grid_ratios = [ratio_for_rate(float(rate)) for rate in rates]
    best_index = min(range(len(rates)), key=lambda index: grid_ratios[index])
    cand_grid = fit_exact(float(rates[best_index]))
    if not math.isfinite(grid_ratios[best_index]):
        return cand_grid
    lo, hi = rates[max(0, best_index - 1)], rates[min(len(rates) - 1, best_index + 1)]
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        refined = minimize_scalar(lambda rate: ratio_for_rate(float(rate)), bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    cand_ref = fit_exact(float(refined.x))
    return min(cand_grid, cand_ref, key=lambda result: result[2])


def _discover_generalized_basis_candidates(
    batches: list[WorldObservation],
    feature_names: tuple[str, ...],
) -> list[tuple[list[str], list[float], float]]:
    """Search compact unified mathematical law families across pooled domain obligations (zero fixtures).

    Covers:
      1. Polynomial transition laws (`a*x + b*x^2`, coupled `a*x + b*x^2 + c*z`)
      2. Bilinear interactions & composite dimensionless ratios (`x0*x1`, `(x0*x1)/x2`, `(x0*x1*x2)/x3`)
      3. Michaelis-Menten / Hill rational saturation (`a*x / (1 + b*x)`)
      4. Sparse Orthogonal Matching Pursuit (OMP) up to 4 terms
    """
    batches = [batch for batch in batches if batch.x_rows]
    if not batches or not feature_names:
        return []

    x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches])
    d = len(feature_names)
    fnames = list(feature_names)

    candidate_term_sets: list[list[str]] = []

    # 1. Single-variable & coupled quadratic transition families
    for i in range(d):
        fi = fnames[i]
        candidate_term_sets.append([fi, f"{fi}**2"])
        candidate_term_sets.append(["1", fi, f"{fi}**2"])
        for j in range(d):
            if j != i:
                fj = fnames[j]
                candidate_term_sets.append([fi, f"{fi}**2", fj])
                candidate_term_sets.append(["1", fi, f"{fi}**2", fj])
        if i + 1 < d:
            fj = fnames[i + 1]
            candidate_term_sets.append([fi, fj, f"{fi}**2", f"{fj}**2"])

    # 2. Bilinear interactions & composite dimensionless invariants (`Re = rho*v*L / mu`, `P = x0*x1/x2`)
    safe_denom_indices = [
        k for k in range(d) if x_all.shape[0] > 0 and float(np.min(np.abs(x_all[:, k]))) > 0.05
    ]
    for i, j in combinations(range(d), 2):
        prod_2 = f"({fnames[i]} * {fnames[j]})"
        candidate_term_sets.append([prod_2])
        candidate_term_sets.append(["1", prod_2])
        candidate_term_sets.append([fnames[i], fnames[j], prod_2])
        for k in safe_denom_indices:
            if k not in {i, j}:
                ratio_3 = f"(({fnames[i]} * {fnames[j]}) / {fnames[k]})"
                candidate_term_sets.append([ratio_3])
                candidate_term_sets.append(["1", ratio_3])
                candidate_term_sets.append([ratio_3, f"({ratio_3})**2"])

    if d >= 4:
        for i, j, m in combinations(range(d), 3):
            for k in safe_denom_indices:
                if k not in {i, j, m}:
                    ratio_4 = f"(({fnames[i]} * {fnames[j]} * {fnames[m]}) / {fnames[k]})"
                    candidate_term_sets.append([ratio_4])
                    candidate_term_sets.append(["1", ratio_4])
                    candidate_term_sets.append([ratio_4, f"({ratio_4})**2"])

    # Also test single-ratio `x_i / x_k` when safe
    for i in range(d):
        for k in safe_denom_indices:
            if i != k:
                r2 = f"({fnames[i]} / {fnames[k]})"
                candidate_term_sets.append(["1", r2])

    scored: list[tuple[list[str], list[float], float]] = []

    # 3. Rational saturation (`a * x / (1 + b * x)` and `c0 + a * x / (1 + b * x)`)
    for i, feature in enumerate(fnames):
        use_abs = float(np.min(x_all[:, i])) < -1e-6
        best = _fit_saturation_basis(batches, feature, use_abs=use_abs)
        with_intercept = _fit_saturation_basis(batches, feature, use_abs=use_abs, leading_terms=("1",))
        if with_intercept[2] < best[2] - 1e-4:
            best = with_intercept
        for j, other in enumerate(fnames[:3]):
            if j != i:
                coupled = _fit_saturation_basis(batches, feature, use_abs=use_abs, trailing_terms=(other,))
                if coupled[2] < best[2] - 0.08:
                    best = coupled
        scored.append(best)

    # Evaluate deterministic polynomial / invariant candidate sets
    seen_keys: set[tuple[str, ...]] = set()
    for t_set in candidate_term_sets:
        if len(t_set) > MAX_COMPACT_BASIS_TERMS:
            continue
        key = tuple(t_set)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        t_pruned, w_fit, _, max_ratio = _prune_redundant_intercept(t_set, batches)
        p_key = tuple(t_pruned)
        if p_key not in seen_keys or p_key == key:
            seen_keys.add(p_key)
            scored.append((t_pruned, w_fit, max_ratio))

    # 4. Sparse OMP fallback over compact pool (up to 4 terms)
    omp_pool: list[str] = [*fnames, *[f"{f}**2" for f in fnames]]
    for i, j in combinations(range(min(d, 4)), 2):
        omp_pool.append(f"({fnames[i]} * {fnames[j]})")
    for i, j in combinations(range(min(d, 4)), 2):
        for k in safe_denom_indices:
            if k not in {i, j}:
                omp_pool.append(f"(({fnames[i]} * {fnames[j]}) / {fnames[k]})")

    selected_omp: list[str] = []
    for _step in range(min(4, len(omp_pool))):
        best_omp_step: tuple[str, list[str], list[float], float] | None = None
        for term in omp_pool:
            if term in selected_omp:
                continue
            trial_terms = ["1", *selected_omp, term]
            if len(trial_terms) > MAX_COMPACT_BASIS_TERMS:
                trial_terms = [*selected_omp, term]
            t_p, w_p, _, mr_p = _prune_redundant_intercept(trial_terms, batches)
            if best_omp_step is None or mr_p < best_omp_step[3]:
                best_omp_step = (term, t_p, w_p, mr_p)
        if best_omp_step is None:
            break
        selected_omp.append(best_omp_step[0])
        if tuple(best_omp_step[1]) not in seen_keys:
            seen_keys.add(tuple(best_omp_step[1]))
            scored.append((best_omp_step[1], best_omp_step[2], best_omp_step[3]))
        if best_omp_step[3] <= 0.45:
            break

    # Rank by `(passes_all_tolerances, mdl_adjusted_score)`
    def _rank_key(item: tuple[list[str], list[float], float]) -> tuple[int, float]:
        terms, _, max_ratio = item
        temp_nd = TheoryNode(node_id="_tmp", domain="_", layer_role="abstract_principle", claim="", basis_terms=terms)
        passes = 0 if max_ratio <= 0.98 else 1
        return (passes, max_ratio + 0.04 * temp_nd.mdl_bits())

    scored.sort(key=_rank_key)
    return scored[:6]


def _is_rational_saturation_skeleton(basis_terms: list[str]) -> tuple[bool, bool]:
    """Detect `[x / (1 + b * x)]` or `["1", x / (1 + b * x)]` AST structure for cross-domain constant recalibration."""
    non_const = [t for t in basis_terms if t.strip() != "1"]
    has_intercept = len(non_const) < len(basis_terms)
    if len(non_const) != 1:
        return False, has_intercept
    try:
        parsed = ast.parse(non_const[0].strip(), mode="eval").body
    except SyntaxError:
        return False, has_intercept
    if isinstance(parsed, ast.BinOp) and isinstance(parsed.op, ast.Div):
        if isinstance(parsed.left, ast.Name) and isinstance(parsed.right, ast.BinOp) and isinstance(parsed.right.op, ast.Add):
            return True, has_intercept
    return False, has_intercept


# ============================================================================
# Live Data-Computed Conservative Extension Certificate (`assumption_os` Reborn)
# ============================================================================


def _boundary_extrapolation_stability(
    theory: GlobalTheoryState, node: TheoryNode, obs: WorldObservation,
    history: list[ExplanationObligation],
) -> float:
    """Check new face points just outside the measured feature bounds."""
    if not obs.x_rows:
        return 0.0
    measured = [
        obl.observation.x_rows for obl in history
        if obl.domain == obs.domain and obl.observation.x_rows
        and obl.observation.feature_names == obs.feature_names
        and (obl.observation.is_interventional, obl.observation.intervened_var)
        == (obs.is_interventional, obs.intervened_var)
    ]
    x = np.concatenate([np.asarray(rows, dtype=float) for rows in [*measured, obs.x_rows]])
    probes: list[np.ndarray] = []
    for index, span in enumerate(np.ptp(x, axis=0)):
        if span <= 0.0:
            continue
        low = x[np.argmin(x[:, index])].copy()
        high = x[np.argmax(x[:, index])].copy()
        high[index] += 0.10 * span
        probes.append(high)
        if low[index] < 0.0 or low[index] >= 0.10 * span:
            low[index] -= 0.10 * span
            probes.append(low)
    if not probes:
        return 0.0

    if any(
        not np.all(np.isfinite(theory.nodes[nid].weights))
        for nid in theory._ancestor_chain(node.node_id)
    ):
        return 0.0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            predicted = theory.evaluate_single_node(
                node, obs.domain, obs.feature_names, np.asarray(probes),
                is_interventional=obs.is_interventional, intervened_var=obs.intervened_var,
            )
    except (FloatingPointError, KeyError, ValueError):
        return 0.0
    envelope = 4.0 * max(np.max(np.abs(obs.y_values)), obs.tolerance, 1e-9)
    return float(np.mean(np.isfinite(predicted) & (np.abs(predicted) <= envelope)))


def _parent_scope_expanded(
    parent_history: list[ExplanationObligation], obs: WorldObservation
) -> bool:
    comparable = [
        obl.observation.x_rows for obl in parent_history
        if obl.domain == obs.domain and obl.observation.feature_names == obs.feature_names
        and (obl.observation.is_interventional, obl.observation.intervened_var)
        == (obs.is_interventional, obs.intervened_var)
    ]
    if not comparable:
        return bool(parent_history)
    history = np.concatenate(comparable, axis=0)
    rows = np.asarray(obs.x_rows, dtype=float)
    return bool(np.any(rows < np.min(history, axis=0)) or np.any(rows > np.max(history, axis=0)))


def _verify_regrounding_projection(
    prior_theory: GlobalTheoryState,
    candidate_theory: GlobalTheoryState,
    candidate_node: TheoryNode,
    history: list[ExplanationObligation],
    obs: WorldObservation,
) -> tuple[bool | None, dict[str, Any]]:
    """Compare the empirical conditional predictions of the old and new theories through M6."""
    var = obs.intervened_var
    observational = [
        obl for obl in history
        if obl.domain == obs.domain and obl.observation.x_rows
        and not obl.observation.is_interventional and var in obl.observation.feature_names
    ]
    if not observational:
        return None, {}

    x_blocks, old_predictions, new_predictions = [], [], []
    for obl in observational:
        batch = obl.observation
        rows = np.asarray(batch.x_rows, dtype=float)
        previous = prior_theory.explain_obligation(obl, update_ledger=False)
        if not _observation_passed(previous):
            continue
        try:
            if not np.all(candidate_theory._routing_guard_mask(candidate_node, batch.domain, batch.feature_names, rows)):
                continue
            revised = candidate_theory.evaluate_single_node(
                candidate_node, batch.domain, batch.feature_names, rows
            )
        except (FloatingPointError, KeyError, ValueError):
            continue
        x_blocks.append(rows[:, batch.feature_names.index(var)])
        old_predictions.append(np.asarray(previous.prediction_result.values))
        new_predictions.append(revised)
    if not x_blocks:
        return None, {}

    obs_x = np.concatenate(x_blocks)
    old_pred, new_pred = np.concatenate(old_predictions), np.concatenate(new_predictions)
    n_bins = max(2, min(8, len(obs_x) // 5))
    edges = np.quantile(obs_x, np.linspace(0.0, 1.0, n_bins + 1))
    old_by_bin_center = {}
    for index, (lo, hi) in enumerate(zip(edges, edges[1:])):
        in_bin = (obs_x >= lo) & (obs_x <= hi if index == n_bins - 1 else obs_x < hi)
        if np.count_nonzero(in_bin) >= 5:
            old_by_bin_center[float(np.mean(obs_x[in_bin]))] = float(np.mean(old_pred[in_bin]))

    projection = verify_retroactive_projection_certificate(
        obs_x=obs_x,
        obs_z=new_pred,
        old_associational_predict_fn=old_by_bin_center.__getitem__,
        new_causal_predict_fn=lambda _x, prediction: prediction,
        n_bins=n_bins,
        tolerance=max(0.12, 2.2 * max(item.tolerance for item in observational)),
    )
    return bool(projection.get("certified") and projection.get("evaluated_bins", 0) > 0), projection


def build_conservative_extension_certificate(
    *,
    action: str,
    prior_theory: GlobalTheoryState,
    candidate_theory: GlobalTheoryState,
    candidate_node: TheoryNode,
    parent_nodes: list[TheoryNode],
    domain_obligations: list[ExplanationObligation],
    new_obs: WorldObservation,
    initial_new_rmse: float = float("inf"),
    final_new_rmse: float = float("inf"),
    retroactive_projection_passed: bool | None = None,
) -> ConservativeExtensionCert:
    """Compute promotion relations from live evidence without trusting caller loss estimates."""
    candidate_node = candidate_theory.nodes.get(candidate_node.node_id, candidate_node)
    parent_ids = list(dict.fromkeys(parent.node_id for parent in parent_nodes))
    parent_nodes = [prior_theory.nodes[nid] for nid in parent_ids if nid in prior_theory.nodes]
    cert_id = f"cert:{action}:{candidate_node.node_id}:v{candidate_node.version}"
    try:
        candidate_theory.validate_graph_integrity()
        if candidate_node.node_id not in candidate_theory.nodes or candidate_node.epistemic_status != "active":
            raise ValueError("Certificate candidate is not an active theory node")
    except ValueError as exc:
        return ConservativeExtensionCert(
            cert_id, action, candidate_node.node_id, parent_ids, 0.0, 0.0, 0.0,
            candidate_theory.total_mdl_bits() - prior_theory.total_mdl_bits(), 0.0, 0.0, [],
            reason=f"graph_integrity:{exc}", candidate_node_version=candidate_node.version,
            candidate_guard_digest=candidate_node.guard_digest(),
        )

    checked_history = {
        obl.evidence_id: obl for obl in domain_obligations
        if obl.evidence_id != new_obs.evidence_id
    }
    checked_history.update(
        (eid, obl) for eid, obl in prior_theory.obligations.items() if eid != new_obs.evidence_id
    )
    validated_hist = [
        obl for obl in checked_history.values()
        if obl.ever_validated and obl.observation.x_rows
    ]
    # Recompute the public projection flag on the certificate's bound evidence.
    retroactive_projection_passed = None
    if action == "Reground":
        retroactive_projection_passed, projection = _verify_regrounding_projection(
            prior_theory, candidate_theory, candidate_node, list(checked_history.values()), new_obs
        )
        candidate_node.metadata["retroactive_projection_certificate"] = projection
    bound_nodes = {
        f"{side}:{nid}": canonical_json_hash(TheoryNode.from_dict(node.to_dict()).to_dict())
        for side, theory in (("prior", prior_theory), ("candidate", candidate_theory))
        for nid, node in theory.nodes.items()
    }
    bound_evidence = {
        obl.evidence_id: obl.observation.observation_digest() for obl in checked_history.values()
    }
    bound_evidence[new_obs.evidence_id] = new_obs.observation_digest()
    mdl_delta = candidate_theory.total_mdl_bits() - prior_theory.total_mdl_bits()
    bloat = (
        len(candidate_node.basis_terms) > MAX_COMPACT_BASIS_TERMS
        or candidate_node.mdl_bits() > MAX_COMPACT_NODE_MDL_BITS
    )

    preserved_count = 0
    max_reg = 0.0
    for obl in validated_hist:
        checked = candidate_theory.explain_obligation(obl, update_ledger=False)
        if _observation_passed(checked):
            preserved_count += 1
        excess = max(0.0, (checked.residual_rmse - obl.tolerance) / max(obl.tolerance, 1e-6))
        max_reg = max(max_reg, excess)
    old_preservation = preserved_count / len(validated_hist) if validated_hist else 0.0

    res_gain = 0.0
    final_new_ok = False
    new_uses_candidate = False
    prior_scope_failed = False
    if new_obs.x_rows:
        old = prior_theory.explain_obligation(new_obs, update_ledger=False)
        revised = candidate_theory.explain_obligation(new_obs, update_ledger=False)
        final_new_ok = _observation_passed(revised)
        prior_scope_failed = not _observation_passed(old)
        new_uses_candidate = candidate_node.node_id in revised.explanation_path
        prior_rmse = old.residual_rmse if old.execution_status == "VALID_IN_SCOPE" else float("inf")
        if prior_rmse > revised.residual_rmse:
            res_gain = (
                (prior_rmse - revised.residual_rmse) / prior_rmse if math.isfinite(prior_rmse) else 1.0
            )

    # Compare the promoted node itself against each applicable historical parent.
    # The old guard limits the comparison to the parent's supported regime.
    limiting_history: list[ExplanationObligation] = []
    parent_witnesses: dict[str, dict[str, Any]] = {}
    for parent in parent_nodes:
        scores: list[float] = []
        compared_rows = 0
        witness_ids = []
        for obl in validated_hist:
            if parent.node_id not in obl.explanation_path:
                continue
            batch = obl.observation
            if action == "Reground" and batch.is_interventional:
                continue
            if candidate_node.node_id not in {
                node.node_id for node in candidate_theory.routing_candidates_for_domain(obl.domain)
            }:
                continue
            rows = np.asarray(batch.x_rows, dtype=float)
            try:
                applicable = prior_theory._routing_guard_mask(parent, obl.domain, batch.feature_names, rows)
                applicable &= candidate_theory._routing_guard_mask(
                    candidate_node, obl.domain, batch.feature_names, rows,
                )
                if not np.any(applicable):
                    continue
                regime = {"is_interventional": batch.is_interventional, "intervened_var": batch.intervened_var}
                prior_theory.verification_receipts.record(
                    "limiting_reduction", evidence_id=batch.evidence_id,
                    candidate_id=candidate_node.node_id, parent_id=parent.node_id,
                    compared_rows=int(np.count_nonzero(applicable)),
                )
                parent_pred = prior_theory.evaluate_single_node(
                    parent, obl.domain, batch.feature_names, rows[applicable], **regime
                )
                candidate_pred = candidate_theory.evaluate_single_node(
                    candidate_node, obl.domain, batch.feature_names, rows[applicable], **regime
                )
            except (FloatingPointError, KeyError, ValueError):
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                defect = float(np.sqrt(np.mean((candidate_pred - parent_pred) ** 2)))
            if not math.isfinite(defect):
                continue
            scores.append(max(0.0, 1.0 - defect / (2.5 * obl.tolerance)))
            compared_rows += int(np.count_nonzero(applicable))
            witness_ids.append(obl.evidence_id)
            limiting_history.append(obl)
        if scores:
            parent_witnesses[parent.node_id] = {
                "fidelity": min(scores), "compared_rows": compared_rows, "evidence_ids": witness_ids,
            }

    limiting_fidelity = min((item["fidelity"] for item in parent_witnesses.values()), default=0.0)
    reduction_verified = bool(parent_ids) and set(parent_ids) == parent_witnesses.keys() and limiting_fidelity >= 0.60
    if action == "Reground":
        reduction_verified &= retroactive_projection_passed is True
    promoted_parents = [parent for parent in parent_nodes if parent.node_id in parent_witnesses]
    revised_guards = {canonical_json_hash(guard) for guard in candidate_node.scope_guard}
    guards_changed = any(
        {canonical_json_hash(guard) for guard in parent.scope_guard} != revised_guards
        for parent in promoted_parents
    )
    expanded = bool(
        final_new_ok and new_uses_candidate and prior_scope_failed
        and _parent_scope_expanded(limiting_history, new_obs)
    )
    if guards_changed and new_obs.x_rows and new_uses_candidate:
        rows = np.asarray(new_obs.x_rows, dtype=float)
        candidate_scope = candidate_theory._routing_guard_mask(
            candidate_node, new_obs.domain, new_obs.feature_names, rows
        )
        local_parent_ids = {
            node.node_id for node in prior_theory.routing_candidates_for_domain(new_obs.domain)
        }
        for parent in promoted_parents:
            if parent.node_id in local_parent_ids:
                candidate_scope &= ~prior_theory._routing_guard_mask(
                    parent, new_obs.domain, new_obs.feature_names, rows
                )
        expanded |= bool(np.any(candidate_scope))
    novel_readiness = (
        _boundary_extrapolation_stability(candidate_theory, candidate_node, new_obs, list(checked_history.values()))
        if final_new_ok and new_uses_candidate else 0.0
    )

    relations: list[str] = []
    if preserved_count and preserved_count == len(validated_hist):
        relations.append("PRESERVES_SUCCESS_CASES")
    if final_new_ok and res_gain > 0.0:
        relations.append("EXPLAINS_RESIDUAL")
    if reduction_verified:
        relations.append("REDUCES_TO_UNDER_SCOPE")
        if final_new_ok and new_uses_candidate and res_gain > 0.0 and (
            expanded or len(parent_witnesses) > 1
        ):
            relations.append("GENERALIZES")
    if guards_changed or expanded:
        relations.append("MODIFIES_BOUNDARY_OF")
    if novel_readiness == 1.0:
        relations.append("PREDICTION_READY")

    required = set(M11_REQUIRED_PROMOTION_RELATIONS)
    if action == "Collapse":
        required -= {"EXPLAINS_RESIDUAL", "GENERALIZES"}
    missing = sorted(required - set(relations))
    approved = (
        not bloat and not missing and final_new_ok and new_uses_candidate and old_preservation == 1.0
        and retroactive_projection_passed is not False
        and (action != "Collapse" or mdl_delta < 0.0)
    )
    if bloat:
        reason = f"mdl_bloat_rejected:terms={len(candidate_node.basis_terms)},mdl={candidate_node.mdl_bits():.2f}"
        relations = []
    else:
        reason = "approved_conservative_extension" if approved else f"missing_relations_or_gate:{missing}"

    return ConservativeExtensionCert(
        certificate_id=cert_id,
        action=action,
        candidate_node_id=candidate_node.node_id,
        parent_node_ids=parent_ids,
        old_success_preservation=round(old_preservation, 6),
        residual_explanation_gain=res_gain,
        limiting_case_reduction_fidelity=round(limiting_fidelity, 6),
        mdl_compression_delta=mdl_delta,
        novel_prediction_readiness=novel_readiness,
        max_historical_regression=max_reg,
        relation_types=relations,
        retroactive_projection_passed=retroactive_projection_passed,
        approved=approved,
        reason=reason,
        bound_node_digests=bound_nodes,
        bound_evidence_digests=bound_evidence,
        candidate_node_version=candidate_node.version,
        candidate_semantic_digest=candidate_theory.node_semantic_digest(candidate_node.node_id),
        candidate_guard_digest=candidate_node.guard_digest(),
        parent_reduction_witnesses=parent_witnesses,
    )


# ============================================================================
# Shared M11 / M12 Eligibility & Structural Competition Contract (`U24-G8`)
# ============================================================================


def eligible_revision_families(
    engine: "DialecticalRevisionEngine",
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    initial_rmse: float,
) -> tuple[str, ...]:
    """Authoritative operator-family eligibility shared identically by M11 exhaustive & M12 guided execution (`U24-G8`)."""
    allowed = engine.allowed_actions
    fams: list[str] = []

    if initial_rmse <= obs.tolerance and bool(diagnosis.explanation_path):
        if "Collapse" in allowed:
            fams.append("Collapse")
        is_sparse_unify = engine.arm in {"WormholeDAG", "FullHegel"} and len(obs.x_rows) <= len(obs.feature_names) + 2
        known_domains = {obl.domain for obl in theory.obligations.values()} | {obs.domain}
        has_retro_opportunity = (
            bool(getattr(engine, "concept_evolution_enabled", False))
            and bool(getattr(engine, "retrospective_relifting_enabled", False))
            and not obs.is_interventional
            and len(known_domains) >= 2
        )
        if (is_sparse_unify or has_retro_opportunity) and "Unify" in allowed:
            fams.append("Unify")
        if has_retro_opportunity and ("Generalize" in allowed or "InventOperator" in allowed):
            fams.append("Generalize")
        return tuple(fams)

    if diagnosis.conflict_kind == "noise_only" and bool(diagnosis.explanation_path):
        if "Collapse" in allowed:
            fams.append("Collapse")
        return tuple(fams)

    if engine.arm == "FlatArchive":
        return ("LocalRefit",) if "LocalRefit" in allowed else ()

    if "Collapse" in allowed:
        fams.append("Collapse")
    if "LocalRefit" in allowed:
        fams.append("LocalRefit")
    if "AncestorReweight" in allowed:
        fams.append("AncestorReweight")
    if "Specialize" in allowed:
        fams.append("Specialize")
    local_expr_disabled = bool(getattr(engine, "_m12_local_expressions_disabled", False))
    if engine.arm in {"EqualExprLocal", "FullHegel"} and not local_expr_disabled and "Specialize" in allowed:
        fams.append("LocalExpr")
    if "Generalize" in allowed or (getattr(engine, "concept_evolution_enabled", False) and "InventOperator" in allowed):
        fams.append("Generalize")
    if "Reground" in allowed:
        fams.append("Reground")
    if "Unify" in allowed:
        fams.append("Unify")
    if "Merge" in allowed or "Rewire" in allowed:
        fams.append("Merge")
    return tuple(fams)


def has_structural_competition_signal(
    engine: "DialecticalRevisionEngine",
    theory: GlobalTheoryState,
    obs: WorldObservation,
    diagnosis: ConflictDiagnosis,
    blanket: RevisionBlanketResult | None = None,
    evaluated_proposals: list["CandidateProposal"] | None = None,
    visited_families: list[str] | tuple[str, ...] = (),
) -> bool:
    """Return True when structural/cross-domain signals forbid premature local early-stopping (`U24-G8`)."""
    visited = set(visited_families)
    eligible = set(eligible_revision_families(engine, theory, obs, diagnosis, diagnosis.residual_rmse))
    unvisited_structural = ({"Generalize", "Unify"} & eligible) - visited
    if not unvisited_structural:
        return False

    if diagnosis.conflict_kind in {
        "shared_ancestor_failure",
        "multi_branch_generalization_opportunity",
        "cross_domain_unification_opportunity",
        "wormhole_morphism_mismatch",
        "interventional_causal_refutation",
    }:
        return True

    dom_active = theory.active_nodes(obs.domain)
    if any(nd.layer_role == "scoped_branch" for nd in dom_active) or bool(diagnosis.diagnostics.get("disjoint_regime")):
        if "Generalize" in unvisited_structural:
            return True

    for nid in diagnosis.explanation_path:
        nd = theory.nodes.get(nid)
        if nd is not None and (extract_node_called_concepts(nd) or nd.metadata.get("bound_wormhole_id")):
            return True

    if getattr(engine, "retrospective_relifting_enabled", False) and blanket is not None:
        if any(
            nid in theory.nodes and theory.nodes[nid].domain not in {obs.domain, "concept"}
            for nid in blanket.b_inspect_nodes
        ):
            return True

    if evaluated_proposals:
        passing = [p for p in evaluated_proposals if p.gate_passed]
        if passing:
            best_so_far = min(passing, key=lambda item: item.objective_score)
            if best_so_far.action == "Specialize" and "Generalize" in unvisited_structural:
                return True

    return False


# ============================================================================
# Unified Dialectical Revision Engine
# ============================================================================


class DialecticalRevisionEngine:
    """M11 theory revision and empirical verification across the supported ablation arms."""

    def __init__(
        self,
        arm: str = "FullHegel",
        lambda_mdl: float = 0.03,
        mu_cost: float = 0.005,
        use_blanket: bool = True,
        active_query_oracle: ActiveQueryOracleFn | None = None,
        external_proposer: Callable[..., TheoryPatch | dict | list[TheoryPatch | dict] | None] | None = None,
        tie_margin: float = 0.045,
        epistemic_scoring_mode: str = "legacy_mdl",
        dof_penalty_gamma: float = 0.25,
        active_disambiguation_mode: str = "score_tie",
        max_active_queries: int = 2,
        active_query_points_per_call: int = 3,
        disagreement_tol_multiplier: float = 3.0,
        active_query_selection_strategy: str = "max_disagreement",
        active_query_random_seed: int = 202701,
        concept_evolution_enabled: bool = False,
        concept_refutation_cascade_enabled: bool = True,
        concept_proposal_mode: str = "auto",
        retrospective_relifting_enabled: bool = False,
        public_noise_scale_ratio: float = DEFAULT_PUBLIC_NOISE_SCALE_RATIO,
        max_active_queries_per_step: int | None = None,
        max_active_queries_per_generation: int | None = None,
        max_active_queries_per_lineage: int | None = None,
        active_query_ledger_baseline_ids: tuple[str, ...] | frozenset[str] = (),
        concept_instantiation_enabled: bool | None = None,
        u4_empowered_mode: bool = False,
        u4_zero_call_closure_enabled: bool | None = None,
        u4_direct_full_theory_enabled: bool | None = None,
        u4_partial_pooling_enabled: bool | None = None,
        deferred_adoption_policy_version: str = DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION,
        max_deferred_adoption_targets_per_event: int = DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT,
    ) -> None:
        if arm not in M11_ABLATION_ARMS:
            raise ValueError(f"Unknown M11 ablation arm {arm!r}; expected one of {M11_ABLATION_ARMS}")
        if epistemic_scoring_mode not in {"legacy_mdl", "corroboration_aware", UNIFIED_NLL_MDL_MODE}:
            raise ValueError(f"Unsupported epistemic_scoring_mode: {epistemic_scoring_mode!r}")
        if active_disambiguation_mode not in {"score_tie", "predictive_underdetermination"}:
            raise ValueError(f"Unsupported active_disambiguation_mode: {active_disambiguation_mode!r}")
        if active_query_selection_strategy not in {"max_disagreement", "matched_random"}:
            raise ValueError(f"Unsupported active_query_selection_strategy: {active_query_selection_strategy!r}")
        if not math.isfinite(float(dof_penalty_gamma)) or float(dof_penalty_gamma) < 0.0:
            raise ValueError("dof_penalty_gamma must be finite and >= 0")
        if int(max_active_queries) < 0:
            raise ValueError("max_active_queries must be >= 0")
        for cap_name, cap_val in (
            ("max_active_queries_per_step", max_active_queries_per_step),
            ("max_active_queries_per_generation", max_active_queries_per_generation),
            ("max_active_queries_per_lineage", max_active_queries_per_lineage),
        ):
            if cap_val is not None and (isinstance(cap_val, bool) or not isinstance(cap_val, int) or int(cap_val) < 0):
                raise ValueError(f"{cap_name} must be None or an int >= 0")
        if int(active_query_points_per_call) < 1:
            raise ValueError("active_query_points_per_call must be >= 1")
        if not math.isfinite(float(disagreement_tol_multiplier)) or float(disagreement_tol_multiplier) <= 0.0:
            raise ValueError("disagreement_tol_multiplier must be finite and > 0")
        if not isinstance(concept_evolution_enabled, bool):
            raise ValueError("concept_evolution_enabled must be a bool")
        if concept_instantiation_enabled is not None and not isinstance(concept_instantiation_enabled, bool):
            raise ValueError("concept_instantiation_enabled must be None or a bool")
        if not isinstance(concept_refutation_cascade_enabled, bool):
            raise ValueError("concept_refutation_cascade_enabled must be a bool")
        if not isinstance(concept_proposal_mode, str) or concept_proposal_mode not in CONCEPT_PROPOSAL_MODES:
            raise ValueError(
                f"Unsupported concept_proposal_mode {concept_proposal_mode!r}; expected one of {sorted(CONCEPT_PROPOSAL_MODES)}"
            )
        if not isinstance(retrospective_relifting_enabled, bool):
            raise ValueError("retrospective_relifting_enabled must be a bool")
        if not isinstance(u4_empowered_mode, bool):
            raise ValueError("u4_empowered_mode must be a bool")
        for _u4_flag_name, _u4_flag_val in (
            ("u4_zero_call_closure_enabled", u4_zero_call_closure_enabled),
            ("u4_direct_full_theory_enabled", u4_direct_full_theory_enabled),
            ("u4_partial_pooling_enabled", u4_partial_pooling_enabled),
        ):
            if _u4_flag_val is not None and not isinstance(_u4_flag_val, bool):
                raise ValueError(f"{_u4_flag_name} must be None or a bool")
        if (
            isinstance(public_noise_scale_ratio, bool)
            or not isinstance(public_noise_scale_ratio, (int, float))
            or not math.isfinite(float(public_noise_scale_ratio))
            or float(public_noise_scale_ratio) <= 0.0
        ):
            raise ValueError("public_noise_scale_ratio must be a positive finite float")
        if (
            not isinstance(deferred_adoption_policy_version, str)
            or deferred_adoption_policy_version not in DEFERRED_ADOPTION_POLICY_VERSIONS
        ):
            raise ValueError(
                f"Unsupported deferred_adoption_policy_version {deferred_adoption_policy_version!r}; "
                f"expected one of {sorted(DEFERRED_ADOPTION_POLICY_VERSIONS)}"
            )
        if (
            isinstance(max_deferred_adoption_targets_per_event, bool)
            or not isinstance(max_deferred_adoption_targets_per_event, int)
            or int(max_deferred_adoption_targets_per_event) < 0
        ):
            raise ValueError("max_deferred_adoption_targets_per_event must be an int >= 0")

        self.arm = arm
        self.concept_evolution_enabled: bool = bool(concept_evolution_enabled)
        self.concept_refutation_cascade_enabled: bool = bool(concept_refutation_cascade_enabled)
        self.concept_proposal_mode: str = str(concept_proposal_mode)
        self.retrospective_relifting_enabled: bool = bool(retrospective_relifting_enabled)
        self.u4_empowered_mode: bool = bool(u4_empowered_mode)
        self.u4_zero_call_closure_enabled: bool = (
            self.u4_empowered_mode and u4_zero_call_closure_enabled is not False
        )
        self.u4_direct_full_theory_enabled: bool = (
            self.u4_empowered_mode and u4_direct_full_theory_enabled is not False
        )
        self.u4_partial_pooling_enabled: bool = (
            self.u4_empowered_mode and u4_partial_pooling_enabled is not False
        )
        self.public_noise_scale_ratio: float = float(public_noise_scale_ratio)
        base_actions = set(ARM_ALLOWED_ACTIONS[arm])
        if self.concept_evolution_enabled and arm == "FullHegel":
            base_actions.add("InventOperator")
        self.allowed_actions: frozenset[str] = frozenset(base_actions)
        self.lambda_mdl = float(lambda_mdl)
        self.mu_cost = float(mu_cost)
        self.use_blanket = bool(use_blanket)
        self.active_query_oracle = active_query_oracle
        self.external_proposer = external_proposer
        self.tie_margin = float(tie_margin)
        self.epistemic_scoring_mode = str(epistemic_scoring_mode)
        self.dof_penalty_gamma = float(dof_penalty_gamma)
        self.active_disambiguation_mode = str(active_disambiguation_mode)
        self.max_active_queries = int(max_active_queries)
        if active_query_ledger_baseline_ids:
            self.replay_extra_config = {"active_query_ledger_baseline_ids": sorted(set(active_query_ledger_baseline_ids))}
        if concept_instantiation_enabled is not None and concept_instantiation_enabled != concept_evolution_enabled:
            self.replay_extra_config = {
                **getattr(self, "replay_extra_config", {}),
                "concept_instantiation_enabled": concept_instantiation_enabled,
            }
        if deferred_adoption_policy_version != DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION:
            self.replay_extra_config = {
                **getattr(self, "replay_extra_config", {}),
                "deferred_adoption_policy_version": str(deferred_adoption_policy_version),
            }
        if int(max_deferred_adoption_targets_per_event) != DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT:
            self.replay_extra_config = {
                **getattr(self, "replay_extra_config", {}),
                "max_deferred_adoption_targets_per_event": int(max_deferred_adoption_targets_per_event),
            }
        _ENGINE_DEFERRED_ADOPTION_STATS[self] = {k: 0 for k in DEFERRED_ADOPTION_STATS_KEYS}
        _ENGINE_DEFERRED_ADOPTION_CACHE[self] = {}
        self.max_active_queries_per_step: int | None = (
            None if max_active_queries_per_step is None else int(max_active_queries_per_step)
        )
        self.max_active_queries_per_generation: int | None = (
            None if max_active_queries_per_generation is None else int(max_active_queries_per_generation)
        )
        self.max_active_queries_per_lineage: int | None = (
            None if max_active_queries_per_lineage is None else int(max_active_queries_per_lineage)
        )
        self.active_query_points_per_call = int(active_query_points_per_call)
        self.disagreement_tol_multiplier = float(disagreement_tol_multiplier)
        self.active_query_selection_strategy = str(active_query_selection_strategy)
        self.active_query_random_seed = int(active_query_random_seed)
        self._active_query_rng = np.random.default_rng(self.active_query_random_seed)
        self.active_queries_used: int = 0
        self.active_query_rows_used: int = 0
        self.engine_step_counter: int = 0

    def reset_active_query_budget(self) -> None:
        """Reset in-memory active query counters & RNG for a fresh episode (persistent `theory.active_query_ledger` remains authoritative)."""
        self.active_queries_used = 0
        self.active_query_rows_used = 0
        self.engine_step_counter = 0
        self._active_query_rng = np.random.default_rng(self.active_query_random_seed)

    @property
    def concept_instantiation_enabled(self) -> bool:
        """Inherit the legacy switch unless replay explicitly separates reuse from invention."""
        extra = getattr(self, "replay_extra_config", None)
        if isinstance(extra, dict):
            return extra.get("concept_instantiation_enabled", self.concept_evolution_enabled)
        return self.concept_evolution_enabled

    @property
    def active_query_ledger_baseline_ids(self) -> frozenset[str]:
        """The calibration budget origin is part of the canonical replay configuration."""
        extra = getattr(self, "replay_extra_config", None)
        return frozenset(extra.get("active_query_ledger_baseline_ids", ())) if isinstance(extra, dict) else frozenset()

    @property
    def deferred_adoption_policy_version(self) -> str:
        extra = getattr(self, "replay_extra_config", None)
        if isinstance(extra, dict):
            return str(extra.get("deferred_adoption_policy_version", DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION))
        return DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION

    @deferred_adoption_policy_version.setter
    def deferred_adoption_policy_version(self, value: str) -> None:
        if not isinstance(value, str) or value not in DEFERRED_ADOPTION_POLICY_VERSIONS:
            raise ValueError(
                f"Unsupported deferred_adoption_policy_version {value!r}; "
                f"expected one of {sorted(DEFERRED_ADOPTION_POLICY_VERSIONS)}"
            )
        extra = dict(getattr(self, "replay_extra_config", None) or {})
        if value == DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION:
            extra.pop("deferred_adoption_policy_version", None)
        else:
            extra["deferred_adoption_policy_version"] = str(value)
        if extra:
            self.replay_extra_config = extra
        elif "replay_extra_config" in self.__dict__:
            del self.__dict__["replay_extra_config"]

    @property
    def max_deferred_adoption_targets_per_event(self) -> int:
        extra = getattr(self, "replay_extra_config", None)
        if isinstance(extra, dict):
            return int(
                extra.get(
                    "max_deferred_adoption_targets_per_event",
                    DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT,
                )
            )
        return DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT

    @max_deferred_adoption_targets_per_event.setter
    def max_deferred_adoption_targets_per_event(self, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or int(value) < 0:
            raise ValueError("max_deferred_adoption_targets_per_event must be an int >= 0")
        extra = dict(getattr(self, "replay_extra_config", None) or {})
        if int(value) == DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT:
            extra.pop("max_deferred_adoption_targets_per_event", None)
        else:
            extra["max_deferred_adoption_targets_per_event"] = int(value)
        if extra:
            self.replay_extra_config = extra
        elif "replay_extra_config" in self.__dict__:
            del self.__dict__["replay_extra_config"]

    @property
    def deferred_adoption_stats(self) -> dict[str, int]:
        stats = _ENGINE_DEFERRED_ADOPTION_STATS.get(self)
        if stats is None:
            stats = {k: 0 for k in DEFERRED_ADOPTION_STATS_KEYS}
            _ENGINE_DEFERRED_ADOPTION_STATS[self] = stats
        return stats

    @deferred_adoption_stats.setter
    def deferred_adoption_stats(self, value: dict[str, int]) -> None:
        base = {k: 0 for k in DEFERRED_ADOPTION_STATS_KEYS}
        base.update({str(k): int(v) for k, v in value.items()})
        _ENGINE_DEFERRED_ADOPTION_STATS[self] = base

    @property
    def _deferred_adoption_attempt_cache(self) -> dict[tuple[str, str, str, str, str], bool]:
        cache = _ENGINE_DEFERRED_ADOPTION_CACHE.get(self)
        if cache is None:
            cache = {}
            _ENGINE_DEFERRED_ADOPTION_CACHE[self] = cache
        return cache

    @_deferred_adoption_attempt_cache.setter
    def _deferred_adoption_attempt_cache(self, value: dict[tuple[str, str, str, str, str], bool]) -> None:
        _ENGINE_DEFERRED_ADOPTION_CACHE[self] = dict(value)

    def effective_active_queries_used(self, theory: GlobalTheoryState) -> int:
        """Authoritative episode attempts used (`max` of engine counter and persistent `theory.active_query_ledger`)."""
        baseline_attempts = sum(req_id in theory.active_query_ledger for req_id in self.active_query_ledger_baseline_ids)
        return max(int(self.active_queries_used), theory.active_query_attempts_used() - baseline_attempts)

    def effective_active_query_rows_used(self, theory: GlobalTheoryState) -> int:
        """Authoritative episode requested rows (`max` of engine counter and persistent `theory.active_query_ledger`)."""
        baseline_ids = self.active_query_ledger_baseline_ids
        rows = sum(
            int(rec.get("requested_rows", 0))
            for req_id, rec in theory.active_query_ledger.items()
            if req_id not in baseline_ids
        )
        return max(int(self.active_query_rows_used), rows)

    def active_query_usage_by_scope(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation | None = None,
    ) -> dict[str, int]:
        """Count active-query attempts across `(step, generation, lineage)` scopes (`P1-08`)."""
        cur_gen = int(getattr(theory, "generation_index", 0))
        step_attempts = 0
        gen_attempts = 0
        baseline_ids = self.active_query_ledger_baseline_ids
        for req_id, rec in theory.active_query_ledger.items():
            if req_id in baseline_ids or not isinstance(rec, dict):
                continue
            rec_gen = int(rec.get("generation_index", 0))
            if rec_gen == cur_gen:
                gen_attempts += 1
                if obs is not None:
                    same_eid = str(rec.get("evidence_id", "")) == str(obs.evidence_id)
                    same_step = int(rec.get("step_index", -1)) == int(obs.step_index)
                    if same_eid or same_step:
                        step_attempts += 1
        lineage_attempts = self.effective_active_queries_used(theory)
        return {
            "step_attempts": step_attempts,
            "generation_attempts": gen_attempts,
            "lineage_attempts": lineage_attempts,
        }

    def remaining_active_query_budget(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation | None = None,
    ) -> int:
        """Compute `min(B_step_rem, B_gen_rem, B_lineage_rem)` over hierarchical query caps (`P1-08`)."""
        has_hierarchical = (
            self.max_active_queries_per_step is not None
            or self.max_active_queries_per_generation is not None
            or self.max_active_queries_per_lineage is not None
        )
        if not has_hierarchical:
            return max(0, int(self.max_active_queries) - int(self.effective_active_queries_used(theory)))
        usage = self.active_query_usage_by_scope(theory, obs)
        rem_caps: list[int] = []
        if self.max_active_queries_per_step is not None and obs is not None:
            rem_caps.append(max(0, int(self.max_active_queries_per_step) - usage["step_attempts"]))
        gen_cap = (
            int(self.max_active_queries_per_generation)
            if self.max_active_queries_per_generation is not None
            else int(self.max_active_queries)
        )
        rem_caps.append(max(0, gen_cap - usage["generation_attempts"]))
        if self.max_active_queries_per_lineage is not None:
            rem_caps.append(max(0, int(self.max_active_queries_per_lineage) - usage["lineage_attempts"]))
        return min(rem_caps) if rem_caps else 0

    @staticmethod
    def _callable_replay_identity(fn: Any) -> tuple[bool, str | None, bool]:
        if fn is None:
            return False, None, True
        for attr in (
            "replay_callback_id",
            "__replay_callback_id__",
            "replay_identity",
            "__replay_identity__",
            "config_identity",
        ):
            val = getattr(fn, attr, None)
            if isinstance(val, str) and val.strip():
                return True, val.strip(), True
        if callable(getattr(fn, "replay_config_identity", None)):
            val = fn.replay_config_identity()
            if isinstance(val, str) and val.strip():
                return True, val.strip(), True
        return True, None, False

    @property
    def resolved_concept_proposal_mode(self) -> str:
        """Resolve `'auto'` -> `'open_dialectical'` iff `external_proposer` + `unified_nll_mdl` are active (`U24-G4`)."""
        if self.concept_proposal_mode == "auto":
            if self.external_proposer is not None and self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE:
                return "open_dialectical"
            return "deterministic_grammar"
        return self.concept_proposal_mode

    def _deduplicate_batches(self, batches: list[WorldObservation]) -> list[WorldObservation]:
        return [batches[i] for i in unique_measurement_indices(batches)]

    def _batch_row_weights(self, present: list[WorldObservation]) -> np.ndarray:
        """Return per-row residual weights (`1 / sigma_o` in `unified_nll_mdl`, legacy `1 / (tol * sqrt(n))` otherwise)."""
        if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE:
            return np.concatenate([
                np.full(
                    len(b.x_rows),
                    1.0 / compute_observation_noise_scale(b, noise_scale_ratio=self.public_noise_scale_ratio),
                    dtype=float,
                )
                for b in present
            ])
        return np.concatenate([
            np.full(len(b.x_rows), 1.0 / (max(float(b.tolerance), 1e-5) * math.sqrt(max(1, len(b.x_rows)))), dtype=float)
            for b in present
        ])

    def export_replay_config(self) -> dict[str, Any]:
        """Export complete static engine configuration for exact replay verification (`G4` / `U2.4`)."""
        has_oracle, oracle_id, oracle_ok = self._callable_replay_identity(self.active_query_oracle)
        has_ext, ext_id, ext_ok = self._callable_replay_identity(self.external_proposer)
        reasons: list[str] = []
        if not oracle_ok:
            reasons.append("opaque_active_query_oracle")
        if not ext_ok:
            reasons.append("opaque_external_proposer")
        out_cfg: dict[str, Any] = {
            "arm": self.arm,
            "allowed_actions": sorted(self.allowed_actions),
            "use_blanket": bool(self.use_blanket),
            "lambda_mdl": float(self.lambda_mdl),
            "mu_cost": float(self.mu_cost),
            "tie_margin": float(self.tie_margin),
            "local_expressions_enabled": bool(self.arm in {"EqualExprLocal", "FullHegel"}),
            "has_active_query_oracle": has_oracle,
            "active_query_oracle_identity": oracle_id,
            "has_external_proposer": has_ext,
            "external_proposer_identity": ext_id,
            "epistemic_scoring_mode": self.epistemic_scoring_mode,
            "dof_penalty_gamma": float(self.dof_penalty_gamma),
            "active_disambiguation_mode": self.active_disambiguation_mode,
            "max_active_queries": int(self.max_active_queries),
            "active_query_points_per_call": int(self.active_query_points_per_call),
            "disagreement_tol_multiplier": float(self.disagreement_tol_multiplier),
            "active_query_selection_strategy": self.active_query_selection_strategy,
            "active_query_random_seed": int(self.active_query_random_seed),
            "concept_evolution_enabled": bool(self.concept_evolution_enabled),
            "concept_refutation_cascade_enabled": bool(self.concept_refutation_cascade_enabled),
            "config_supported_for_exact_replay": len(reasons) == 0,
            "unsupported_config_reason": ";".join(reasons),
        }
        resolved_cpm = self.resolved_concept_proposal_mode
        if self.concept_instantiation_enabled != self.concept_evolution_enabled:
            out_cfg["concept_instantiation_enabled"] = self.concept_instantiation_enabled
        if (
            resolved_cpm != "deterministic_grammar"
            or self.retrospective_relifting_enabled
            or abs(float(self.public_noise_scale_ratio) - DEFAULT_PUBLIC_NOISE_SCALE_RATIO) > 1e-12
        ):
            out_cfg["concept_proposal_mode"] = resolved_cpm
            out_cfg["retrospective_relifting_enabled"] = bool(self.retrospective_relifting_enabled)
            out_cfg["public_noise_scale_ratio"] = float(self.public_noise_scale_ratio)
        if self.max_active_queries_per_step is not None:
            out_cfg["max_active_queries_per_step"] = int(self.max_active_queries_per_step)
        if self.max_active_queries_per_generation is not None:
            out_cfg["max_active_queries_per_generation"] = int(self.max_active_queries_per_generation)
        if self.max_active_queries_per_lineage is not None:
            out_cfg["max_active_queries_per_lineage"] = int(self.max_active_queries_per_lineage)
        if self.active_query_ledger_baseline_ids:
            out_cfg["active_query_ledger_baseline_ids"] = sorted(self.active_query_ledger_baseline_ids)
        if self.u4_empowered_mode:
            out_cfg.update(
                u4_empowered_mode=True,
                u4_zero_call_closure_enabled=self.u4_zero_call_closure_enabled,
                u4_direct_full_theory_enabled=self.u4_direct_full_theory_enabled,
                u4_partial_pooling_enabled=self.u4_partial_pooling_enabled,
            )
        if self.deferred_adoption_policy_version != DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION:
            out_cfg["deferred_adoption_policy_version"] = self.deferred_adoption_policy_version
        if self.max_deferred_adoption_targets_per_event != DEFAULT_MAX_DEFERRED_ADOPTION_TARGETS_PER_EVENT:
            out_cfg["max_deferred_adoption_targets_per_event"] = int(self.max_deferred_adoption_targets_per_event)
        return out_cfg

    def export_decision_context(self, theory: GlobalTheoryState) -> dict[str, Any]:
        """Export complete dynamic engine + theory query-ledger + active concept index context (`G4` / `U2.0`)."""
        rng_state = deepcopy(self._active_query_rng.bit_generator.state)
        cdig = theory.active_concept_index_digest()
        return {
            "active_queries_used": self.effective_active_queries_used(theory),
            "active_query_rows_used": self.effective_active_query_rows_used(theory),
            "engine_step_counter": int(self.engine_step_counter),
            "engine_rng_state": rng_state if self.active_query_selection_strategy == "matched_random" else None,
            **({"active_concept_index_digest": cdig} if cdig else {}),
        }

    def restore_decision_context(self, theory: GlobalTheoryState, context: dict[str, Any]) -> None:
        """Atomically restore dynamic engine & theory query-ledger context on exact replay hit (`G4`)."""
        if "active_query_ledger" in context and isinstance(context["active_query_ledger"], dict):
            theory.active_query_ledger = deepcopy(context["active_query_ledger"])
        self.active_queries_used = int(context.get("active_queries_used", 0))
        self.active_query_rows_used = int(context.get("active_query_rows_used", 0))
        self.active_queries_used = self.effective_active_queries_used(theory)
        self.active_query_rows_used = self.effective_active_query_rows_used(theory)
        self.engine_step_counter = int(context.get("engine_step_counter", self.engine_step_counter))
        rng_state = context.get("engine_rng_state", context.get("active_query_rng_state"))
        if rng_state is not None and isinstance(rng_state, dict):
            self._active_query_rng.bit_generator.state = deepcopy(rng_state)

    def _build_decision_view_after_intake(
        self,
        post_intake_theory: GlobalTheoryState,
        obs_bound: WorldObservation,
        pre_transition_sha: str,
        pre_intake_count: int,
    ) -> RevisionDecisionView:
        post_intake_theory.validate_graph_integrity()
        init_obl = post_intake_theory.explain_obligation(
            obs_bound, update_ledger=False, step_index=obs_bound.step_index
        )
        initial_rmse = init_obl.residual_rmse if init_obl.execution_status == "VALID_IN_SCOPE" else float("inf")
        diagnosis = self._diagnose_observation(post_intake_theory, obs_bound, init_obl)
        pre_blanket = DynamicRevisionBlanket.discover_blanket(
            post_intake_theory,
            obs_bound,
            explanation_path=diagnosis.explanation_path,
            diagnosis=diagnosis,
        )
        is_contradiction = (
            (not math.isfinite(initial_rmse) or initial_rmse > obs_bound.tolerance)
            and not (diagnosis.conflict_kind == "noise_only" and bool(diagnosis.explanation_path))
        )
        return RevisionDecisionView(
            pre_transition_theory_sha256=pre_transition_sha,
            pre_intake_obligations_count=pre_intake_count,
            post_intake_theory=post_intake_theory,
            observation=obs_bound,
            initial_obligation=init_obl,
            initial_rmse=initial_rmse,
            diagnosis=diagnosis,
            blanket=pre_blanket,
            is_contradiction=is_contradiction,
        )

    def prepare_revision_context(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        *,
        mutate_in_place: bool = False,
    ) -> RevisionDecisionView:
        """Authoritative post-intake `RevisionDecisionView` shared identically by training & online execution (`G6`)."""
        pre_sha = theory.theory_sha256()
        pre_count = len(theory.obligations)
        work_theory = theory if mutate_in_place else theory.clone()
        obs_bound = work_theory.append_observation(obs).observation
        return self._build_decision_view_after_intake(work_theory, obs_bound, pre_sha, pre_count)

    def verify_new_case(
        self, theory: GlobalTheoryState, cert: ConservativeExtensionCert, obs: WorldObservation,
    ) -> ConservativeExtensionCert:
        """Test a frozen, installed certificate against later, independently measured rows."""
        theory.append_observation(obs)
        if (
            not cert.approved or "PREDICTION_READY" not in cert.relation_types
            or obs.evidence_id in cert.bound_evidence_digests or not obs.x_rows
            or not is_certificate_currently_valid(theory, cert)
        ):
            return cert
        matches = [index for index, entry in enumerate(theory.certificates)
                   if entry.certificate_hash == cert.certificate_hash]
        if not matches:
            return cert
        training = []
        for eid, digest in cert.bound_evidence_digests.items():
            obligation = theory.obligations.get(eid)
            if obligation is None or obligation.observation.observation_digest() != digest:
                return cert
            batch = obligation.observation
            if obs.step_index <= batch.step_index:
                return cert
            if (
                batch.x_rows and batch.domain == obs.domain and batch.feature_names == obs.feature_names
                and (batch.is_interventional, batch.intervened_var) == (obs.is_interventional, obs.intervened_var)
            ):
                training.extend(batch.x_rows)
        if not training:
            return cert
        rows = np.asarray(obs.x_rows, dtype=float)
        outside = np.any((rows < np.min(training, axis=0)) | (rows > np.max(training, axis=0)), axis=1)
        if not np.all(outside):
            return cert
        checked = theory.explain_obligation(obs, update_ledger=True)
        if not _observation_passed(checked) or cert.candidate_node_id not in checked.explanation_path:
            return cert
        relations = list(dict.fromkeys([*cert.relation_types, "PREDICTS_NEW_CASE"]))
        upgraded = replace(
            cert, relation_types=relations, certificate_hash="",
            novel_prediction_witness_ids=[*cert.novel_prediction_witness_ids, obs.evidence_id],
            bound_evidence_digests={**cert.bound_evidence_digests, obs.evidence_id: obs.observation_digest()},
        )
        theory.certificates[matches[0]] = upgraded
        return upgraded

    def _next_node_id(self, theory: GlobalTheoryState, prefix: str) -> str:
        while True:
            candidate_id = f"{prefix}_{theory.next_candidate_seq}"
            theory.next_candidate_seq += 1
            if candidate_id not in theory.nodes:
                return candidate_id

    # ------------------------------------------------------------------
    # Candidate Proposal Generators
    # ------------------------------------------------------------------

    def _propose_reuse_or_nochange(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        proposals: list[CandidateProposal] = []
        if initial_rmse <= obs.tolerance and bool(diagnosis.explanation_path):
            cand_th = theory.clone()
            proposals.append(
                CandidateProposal(
                    action="Reuse" if "Reuse" in self.allowed_actions else "NoChange",
                    candidate_theory=cand_th,
                    primary_node_id=diagnosis.explanation_path[-1],
                )
            )
        elif diagnosis.conflict_kind == "noise_only" and bool(diagnosis.explanation_path) and "NoChange" in self.allowed_actions:
            cand_th = theory.clone()
            proposals.append(
                CandidateProposal(
                    action="NoChange",
                    candidate_theory=cand_th,
                    primary_node_id=diagnosis.explanation_path[-1],
                )
            )
        return proposals

    def _propose_flat_archive(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
    ) -> list[CandidateProposal]:
        """Arm A (`FlatArchive`): independent per-step local memorization bounded to empirical batch box."""
        cand_th = theory.clone()
        x_arr = np.asarray(obs.x_rows, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1)
        terms, weights = _select_initial_linear_basis(obs)
        guards: list[dict[str, Any]] = []
        centroid: list[float] = []
        for j, fname in enumerate(obs.feature_names):
            lo = float(np.min(x_arr[:, j])) - 1e-5
            hi = float(np.max(x_arr[:, j])) + 1e-5
            guards.append({"field": fname, "op": ">=", "value": round(lo, 6)})
            guards.append({"field": fname, "op": "<=", "value": round(hi, 6)})
            centroid.append(float(np.mean(x_arr[:, j])))

        nid = self._next_node_id(theory, f"flat_{obs.domain}")
        node = TheoryNode(
            node_id=nid,
            domain=obs.domain,
            layer_role="scoped_branch",
            claim=f"Flat memorization archive for {obs.evidence_id}",
            basis_terms=terms,
            weights=weights,
            scope_guard=guards,
            causal_parents=extract_basis_variables(terms),
            version=1,
            epistemic_status="active",
            metadata={
                "tolerance": obs.tolerance,
                "created_step": obs.step_index,
                "box_centroid": centroid,
            },
        )
        node.lipschitz_bound = estimate_node_lipschitz_bound(node, x_arr, obs.feature_names)
        cand_th.upsert_node(node)
        return [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=nid)]

    def _propose_local_refit(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        explanation_path: list[str],
    ) -> list[CandidateProposal]:
        if "LocalRefit" not in self.allowed_actions:
            return []
        if self.arm == "FlatArchive":
            return self._propose_flat_archive(theory, obs)

        cand_th = theory.clone()
        active_dom = cand_th.active_nodes(obs.domain)

        # Case 1: Brand-new domain -> initialize compact linear mid_mechanism
        if not active_dom and not explanation_path:
            aq_obl = theory.obligations.get(f"{obs.evidence_id}_active_query")
            fit_batches = [obs]
            if aq_obl is not None and not aq_obl.observation.is_interventional and aq_obl.observation.x_rows:
                fit_batches.append(aq_obl.observation)
            terms, _ = _select_initial_linear_basis(obs)
            terms, weights, _, _ = _prune_redundant_intercept(terms, fit_batches)
            if self.u4_empowered_mode and len(obs.x_rows) <= 3 and len(terms) >= len(obs.x_rows):
                return []
            nid = self._next_node_id(theory, f"mid_{obs.domain}")
            x_arr = np.asarray(obs.x_rows, dtype=float)
            node = TheoryNode(
                node_id=nid,
                domain=obs.domain,
                layer_role="mid_mechanism",
                claim=f"Initial linear mechanism in {obs.domain}: {' + '.join(terms)}",
                basis_terms=terms,
                weights=weights,
                causal_parents=extract_basis_variables(terms),
                version=1,
                epistemic_status="active",
                metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
            )
            node.lipschitz_bound = estimate_node_lipschitz_bound(node, x_arr, obs.feature_names)
            cand_th.upsert_node(node)
            init_proposals = [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=nid)]

            # In predictive_underdetermination mode with active falsification enabled, also surface
            # competing single-feature linear coordinates when collinearity leaves passive data underdetermined.
            has_cached_aq = aq_obl is not None or any(
                rec.get("evidence_id") == obs.evidence_id and rec.get("status") == "succeeded"
                for rec in theory.active_query_ledger.values()
            )
            can_disambiguate = (
                self.active_disambiguation_mode == "predictive_underdetermination"
                and "AcquireObservation" in self.allowed_actions
                and (
                    (
                        self.active_query_oracle is not None
                        and self.remaining_active_query_budget(theory, obs) > 0
                    )
                    or has_cached_aq
                )
            )
            if can_disambiguate and x_arr.shape[0] >= 6 and len(obs.feature_names) >= 2:
                primary_vars = set(extract_basis_variables(terms))
                for fj in obs.feature_names:
                    if {fj} == primary_vars:
                        continue
                    alt_terms, alt_w, _, alt_mr = _prune_redundant_intercept(["1", fj], fit_batches)
                    if not math.isfinite(alt_mr) or alt_mr > 0.92:
                        continue
                    alt_th = theory.clone()
                    alt_id = self._next_node_id(theory, f"mid_{obs.domain}_{fj}")
                    alt_node = TheoryNode(
                        node_id=alt_id,
                        domain=obs.domain,
                        layer_role="mid_mechanism",
                        claim=f"Alternative coordinate linear mechanism in {obs.domain}: {' + '.join(alt_terms)}",
                        basis_terms=alt_terms,
                        weights=alt_w,
                        causal_parents=extract_basis_variables(alt_terms),
                        version=1,
                        epistemic_status="active",
                        metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
                    )
                    alt_node.lipschitz_bound = estimate_node_lipschitz_bound(alt_node, x_arr, obs.feature_names)
                    alt_th.upsert_node(alt_node)
                    init_proposals.append(
                        CandidateProposal(action="LocalRefit", candidate_theory=alt_th, primary_node_id=alt_id)
                    )
            return init_proposals

        # Case 2: Refit weights of active leaf node in `explanation_path` keeping `basis_terms` fixed!
        target_id = explanation_path[-1] if explanation_path else active_dom[0].node_id
        target_nd = cand_th.nodes.get(target_id)
        if target_nd is None or not (
            target_nd.basis_terms or target_nd.metadata.get("symbolic_mechanism") or target_nd.metadata.get("bound_wormhole_id")
        ):
            return []

        # If `target_nd` is bound by a `GeneralizedWormhole` that has broken down on `obs.domain`,
        # prepare clean wormhole revocation + standalone local recovery without mutating the valid donor!
        bound_wid = target_nd.metadata.get("bound_wormhole_id")
        wormhole_revoke_candidates: list[CandidateProposal] = []
        if bound_wid is not None and str(bound_wid) in theory.wormholes:
            wh_existing = theory.wormholes[str(bound_wid)]
            if wh_existing.epistemic_status != "revoked":
                dom_hist_for_rev = [
                    obl.observation
                    for obl in theory.obligations.values()
                    if obl.evidence_id != obs.evidence_id
                    and obl.domain == obs.domain
                    and obl.epistemic_status in {"explained", "reinterpreted"}
                ]
                rev_batches = [*dom_hist_for_rev, obs]
                rev_specs: list[tuple[list[str], list[float], float]] = []
                l_terms, _ = _select_initial_linear_basis(obs)
                l_w, _, l_mr = _fit_basis_across_batches(l_terms, rev_batches)
                rev_specs.append((l_terms, l_w, l_mr))
                if not (self.u4_empowered_mode and self.external_proposer is not None):
                    for g_terms, g_w, g_mr in _discover_generalized_basis_candidates(rev_batches, obs.feature_names)[:2]:
                        rev_specs.append((g_terms, g_w, g_mr))
                for r_terms, r_weights, r_mr in rev_specs:
                    if not math.isfinite(r_mr) or r_mr > 1.02:
                        continue
                    rev_th = theory.clone()
                    rev_local_id = self._next_node_id(theory, f"revoked_local_{obs.domain}")
                    old_tgt = rev_th.nodes[target_id]
                    old_tgt.epistemic_status = "limiting_case"
                    old_tgt.limiting_case_of = rev_local_id
                    old_tgt.version += 1
                    # `upsert_node` automatically transitions `rev_th.wormholes[bound_wid]` to `revoked`
                    # while leaving `wh_existing.source_node_id` 100% untouched!
                    rev_th.upsert_node(old_tgt)
                    rev_node = TheoryNode(
                        node_id=rev_local_id,
                        domain=obs.domain,
                        layer_role="mid_mechanism",
                        claim=f"Standalone mechanism in {obs.domain} after revoking wormhole {bound_wid}",
                        basis_terms=r_terms,
                        weights=r_weights,
                        scope_guard=list(target_nd.scope_guard),
                        causal_parents=extract_basis_variables(r_terms),
                        version=1,
                        epistemic_status="active",
                        metadata={"tolerance": obs.tolerance, "created_step": obs.step_index, "revoked_wormhole_id": str(bound_wid)},
                    )
                    rev_node.lipschitz_bound = estimate_node_lipschitz_bound(
                        rev_node, np.asarray(obs.x_rows, dtype=float), obs.feature_names
                    )
                    rev_th.upsert_node(rev_node)
                    wormhole_revoke_candidates.append(
                        CandidateProposal(
                            action="LocalRefit",
                            candidate_theory=rev_th,
                            primary_node_id=rev_local_id,
                            k_free_target=len(r_weights),
                        )
                    )
                    break

        if target_nd.metadata.get("symbolic_mechanism") and target_nd.domain == obs.domain and not target_nd.metadata.get("wormhole_sync_donor"):
            try:
                return [*wormhole_revoke_candidates, *self._refit_external_target(theory, obs, target_nd)]
            except (ArithmeticError, KeyError, ValueError, np.linalg.LinAlgError):
                return wormhole_revoke_candidates
        if target_nd.metadata.get("wormhole_sync_donor") and not target_nd.basis_terms:
            return wormhole_revoke_candidates

        # If `target_nd` is a cross-domain global node (`domain="*"`) serving >=2 domains,
        # fork a domain-local `mid_mechanism` for `obs.domain` so local parameter shift doesn't corrupt peer domains!
        if target_nd.domain in {"*", "global"} and len(target_nd.metadata.get("domain_role_maps") or {}) >= 2:
            dmaps = dict(target_nd.metadata.get("domain_role_maps") or {})
            local_rmap = cand_th._effective_role_map(target_nd, obs.domain)
            dmaps.pop(obs.domain, None)
            target_nd.metadata["domain_role_maps"] = dmaps
            target_nd.metadata["excluded_routing_domains"] = sorted(
                {*target_nd.metadata.get("excluded_routing_domains", ()), obs.domain}
            )
            target_nd.version += 1
            cand_th.upsert_node(target_nd)

            dom_hist = [
                obl.observation
                for obl in cand_th.obligations.values()
                if obl.evidence_id != obs.evidence_id
                and obl.domain == obs.domain
                and obl.epistemic_status in {"explained", "reinterpreted"}
            ]
            local_metadata = {"tolerance": obs.tolerance, "created_step": obs.step_index}
            fork_exec_ctx = cand_th.execution_context(domain=obs.domain, node_id=target_id)
            if target_nd.metadata.get("bound_concept_versions"):
                local_metadata["bound_concept_versions"] = deepcopy(target_nd.metadata["bound_concept_versions"])
            if target_nd.metadata.get("concept_param_bindings"):
                local_metadata["concept_param_bindings"] = deepcopy(target_nd.metadata["concept_param_bindings"])
            symbolic = target_nd.metadata.get("symbolic_mechanism")
            if symbolic:
                try:
                    forked = self._fit_symbolic_on_batches(
                        SymbolicMechanism.from_dict(symbolic),
                        [*dom_hist, obs],
                        local_rmap,
                        concept_registry=fork_exec_ctx["concept_registry"],
                        concept_param_bindings=fork_exec_ctx["parameter_bindings"],
                    )
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                    return []
                local_metadata["symbolic_mechanism"] = forked.to_dict()
                variables = _symbolic_input_roles(forked)
                local_w = []
            else:
                local_w, _, _ = _fit_basis_across_batches(
                    target_nd.basis_terms,
                    [*dom_hist, obs],
                    feature_role_map=local_rmap,
                    concept_registry=fork_exec_ctx["concept_registry"],
                    concept_param_bindings=fork_exec_ctx["parameter_bindings"],
                )
                variables = extract_basis_variables(target_nd.basis_terms)
            fork_id = self._next_node_id(theory, f"local_{obs.domain}")
            fork_nd = TheoryNode(
                node_id=fork_id,
                domain=obs.domain,
                layer_role="mid_mechanism",
                claim=f"Domain-calibrated specialization of {target_id} in {obs.domain}",
                basis_terms=list(target_nd.basis_terms),
                weights=local_w,
                feature_role_map=local_rmap,
                scope_guard=deepcopy(target_nd.scope_guard),
                causal_parents=[local_rmap.get(v, v) for v in variables],
                parent_node_ids=[target_id],
                version=1,
                epistemic_status="active",
                metadata=local_metadata,
            )
            fork_nd.lipschitz_bound = estimate_node_lipschitz_bound(
                fork_nd,
                np.asarray(obs.x_rows, dtype=float),
                obs.feature_names,
                role_map=local_rmap,
                concept_registry=fork_exec_ctx["concept_registry"],
                concept_param_bindings=fork_exec_ctx["parameter_bindings"],
            )
            cand_th.upsert_node(fork_nd)
            return [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=fork_id, parent_node_ids=[target_id])]

        hist_batches = [
            obl.observation
            for obl in cand_th.obligations.values()
            if obl.evidence_id != obs.evidence_id
            and obl.domain == obs.domain
            and obl.epistemic_status in {"explained", "reinterpreted"}
            and target_id in obl.explanation_path
        ]
        all_batches = [*hist_batches, obs]
        recovery: list[CandidateProposal] = list(wormhole_revoke_candidates)
        if obs.is_interventional and target_nd.metadata.get("wormhole_skeleton_digest"):
            # Refit an ordinary local basis when the intervention breaks a
            # transferred proxy. Keep the old wormhole as a historical link.
            local_terms, _ = _select_initial_linear_basis(obs)
            local_weights, _, local_ratio = _fit_basis_across_batches(local_terms, all_batches)
            if local_ratio <= 1.0:
                repaired = theory.clone()
                local_id = self._next_node_id(theory, f"local_{obs.domain}")
                transferred = repaired.nodes[target_id]
                transferred.epistemic_status = "limiting_case"
                transferred.limiting_case_of = local_id
                transferred.version += 1
                repaired.upsert_node(transferred)
                local_node = TheoryNode(
                    node_id=local_id,
                    domain=obs.domain,
                    layer_role="mid_mechanism",
                    claim=f"Local affine recovery after intervention on {obs.intervened_var}",
                    basis_terms=local_terms,
                    weights=local_weights,
                    scope_guard=list(target_nd.scope_guard),
                    causal_parents=extract_basis_variables(local_terms),
                    version=1,
                    metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
                )
                local_node.lipschitz_bound = estimate_node_lipschitz_bound(
                    local_node, np.asarray(obs.x_rows, dtype=float), obs.feature_names
                )
                repaired.upsert_node(local_node)
                recovery.append(CandidateProposal("LocalRefit", repaired, local_id))

        role_map = cand_th._effective_role_map(target_nd, obs.domain)
        refit_exec_ctx = cand_th.execution_context(domain=obs.domain, node_id=target_id)

        # Handle additive_residual child by subtracting active parent predictions before refitting leaf weights
        if target_nd.metadata.get("composition_mode") == "additive_residual" and target_nd.parent_node_ids:
            adj_batches: list[WorldObservation] = []
            for b in all_batches:
                xb = np.asarray(b.x_rows, dtype=float)
                yb = np.asarray(b.y_values, dtype=float).copy()
                for pid in target_nd.parent_node_ids:
                    p_nd = cand_th.nodes.get(pid)
                    if p_nd is not None and p_nd.epistemic_status == "active":
                        try:
                            yb = yb - cand_th.evaluate_single_node(
                                p_nd, b.domain, b.feature_names, xb,
                                is_interventional=b.is_interventional, intervened_var=b.intervened_var,
                            )
                        except (ArithmeticError, KeyError, ValueError, SyntaxError):
                            return recovery
                adj_batches.append(
                    WorldObservation(
                        evidence_id=b.evidence_id,
                        step_index=b.step_index,
                        domain=b.domain,
                        feature_names=b.feature_names,
                        x_rows=b.x_rows,
                        y_values=tuple(float(v) for v in yb),
                        tolerance=b.tolerance,
                        is_interventional=b.is_interventional,
                        intervened_var=b.intervened_var,
                    )
                )
            new_w, _, _ = _fit_basis_across_batches(
                target_nd.basis_terms,
                adj_batches,
                feature_role_map=role_map,
                concept_registry=refit_exec_ctx["concept_registry"],
                concept_param_bindings=refit_exec_ctx["parameter_bindings"],
            )
        else:
            new_w, _, _ = _fit_basis_across_batches(
                target_nd.basis_terms,
                all_batches,
                feature_role_map=role_map,
                concept_registry=refit_exec_ctx["concept_registry"],
                concept_param_bindings=refit_exec_ctx["parameter_bindings"],
            )

        if len(new_w) != len(target_nd.basis_terms):
            return recovery
        target_nd.weights = new_w
        target_nd.version += 1
        target_nd.lipschitz_bound = estimate_node_lipschitz_bound(
            target_nd,
            np.asarray(obs.x_rows, dtype=float),
            obs.feature_names,
            role_map=role_map,
            concept_registry=refit_exec_ctx["concept_registry"],
            concept_param_bindings=refit_exec_ctx["parameter_bindings"],
        )
        cand_th.upsert_node(target_nd)
        return [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=target_id), *recovery]

    def _propose_ancestor_reweight(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        explanation_path: list[str],
    ) -> list[CandidateProposal]:
        if "AncestorReweight" not in self.allowed_actions or not explanation_path:
            return []

        proposals: list[CandidateProposal] = []
        # Candidate ancestors: non-leaf nodes in `explanation_path`, OR any node with children/wormholes
        candidate_anc_ids: list[str] = list(explanation_path[:-1])
        leaf_nd = theory.nodes.get(explanation_path[-1])
        if leaf_nd is not None and (
            leaf_nd.child_node_ids or leaf_nd.wormhole_peer_ids or _is_shared_symbolic_node(leaf_nd)
        ):
            if leaf_nd.node_id not in candidate_anc_ids:
                candidate_anc_ids.append(leaf_nd.node_id)

        traces: dict[str, tuple[PredictionResult, list[str | None]]] = {}
        for anc_id in candidate_anc_ids:
            anc = theory.nodes.get(anc_id)
            if (
                anc is None or anc.epistemic_status != "active"
                or anc.metadata.get("structural_equations")
                or (self.arm == "WormholeDAG" and anc.domain in {"*", "global", "abstract"})
            ):
                continue
            symbolic = anc.metadata.get("symbolic_mechanism")
            if not symbolic and (not anc.basis_terms or len(anc.basis_terms) != len(anc.weights)):
                continue

            dep_obls = [
                obl.observation
                for obl in theory.obligations.values()
                if obl.evidence_id != obs.evidence_id
                and anc_id in obl.explanation_path
                and obl.epistemic_status in {"explained", "reinterpreted"}
            ]
            try:
                mechanism = SymbolicMechanism.from_dict(symbolic) if symbolic else None
                roles = tuple(_symbolic_input_roles(mechanism)) if mechanism else ()
            except (TypeError, ValueError, SyntaxError):
                continue

            counts: dict[str, int] = {}

            def execution_count(node_id: str) -> int:
                if node_id == anc_id:
                    return 1
                if node_id not in counts:
                    counts[node_id] = sum(
                        execution_count(parent_id)
                        for parent_id in theory._executable_parent_ids(theory.nodes[node_id])
                    )
                return counts[node_id]

            # The routed prediction contains every fixed term on the winning branch.
            # Remove the old ancestor term from it to isolate those fixed terms.
            design_blocks: list[np.ndarray] = []
            y_blocks: list[np.ndarray] = []
            w_blocks: list[np.ndarray] = []
            fit_ok = True
            for b in [obs, *dep_obls]:
                if b.evidence_id not in traces:
                    winners: list[str | None] = []
                    prediction = theory.predict_rows_detailed(
                        b.domain, b.feature_names, b.x_rows, b.is_interventional, b.intervened_var,
                        _executed_node_ids=winners,
                    )
                    traces[b.evidence_id] = prediction, winners
                prediction, winners = traces[b.evidence_id]
                multiplicities = np.asarray([
                    execution_count(node_id) if in_scope and node_id is not None else 0
                    for node_id, in_scope in zip(winners, prediction.in_scope_mask)
                ])
                affected = multiplicities > 0
                if not np.any(affected):
                    if b is obs:
                        break
                    continue

                xb = np.asarray(b.x_rows, dtype=float)[affected]
                rmap = theory._effective_role_map(anc, b.domain)
                scale = multiplicities[affected]
                try:
                    anc_exec_ctx = theory.execution_context(domain=b.domain, node_id=anc_id)
                    with np.errstate(over="raise", invalid="raise"):
                        if mechanism:
                            env = build_feature_env(b.feature_names, xb, rmap)
                            design = np.column_stack([env[role] for role in roles]) if roles else xb[:, :0]
                            old = evaluate_basis_term(
                                mechanism.expression,
                                {**env, **mechanism.parameter_values},
                                concept_registry=anc_exec_ctx["concept_registry"],
                                concept_param_bindings=anc_exec_ctx["parameter_bindings"],
                            )
                            old_contribution = scale * old
                        else:
                            design = evaluate_basis_matrix(
                                anc.basis_terms,
                                b.feature_names,
                                xb,
                                feature_role_map=rmap,
                                concept_registry=anc_exec_ctx["concept_registry"],
                                concept_param_bindings=anc_exec_ctx["parameter_bindings"],
                            ) * scale[:, None]
                            old_contribution = design @ np.asarray(anc.weights, dtype=float)
                        fixed = np.asarray(prediction.values)[affected] - old_contribution
                        target = np.asarray(b.y_values, dtype=float)[affected] - fixed
                except (ArithmeticError, KeyError, ValueError, SyntaxError):
                    fit_ok = False
                    break
                tol_b = max(float(b.tolerance), 1e-5)
                design_blocks.append(design)
                y_blocks.append(target / scale if mechanism else target)
                w_blocks.append(
                    scale if mechanism else np.full(xb.shape[0], 1.0 / (tol_b**2 * len(b.x_rows)), dtype=float)
                )

            if not fit_ok or not design_blocks:
                continue

            design_matrix = np.vstack(design_blocks)
            targets = np.concatenate(y_blocks)
            weights = np.concatenate(w_blocks)
            cand_th = theory.clone()
            anc = cand_th.nodes[anc_id]
            anc_fit_domain = obs.domain if anc.domain in {"*", "global", "abstract"} else anc.domain
            try:
                anc_fit_ctx = cand_th.execution_context(domain=anc_fit_domain, node_id=anc_id)
            except ValueError:
                continue
            if mechanism:
                try:
                    fitted = fit_symbolic_mechanism(
                        mechanism,
                        roles,
                        design_matrix,
                        targets,
                        residual_scale=weights,
                        concept_registry=anc_fit_ctx["concept_registry"],
                        concept_param_bindings=anc_fit_ctx["parameter_bindings"],
                    )
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                    continue
                anc.metadata["symbolic_mechanism"] = fitted.to_dict()
            else:
                anc.weights = list(map(float, _weighted_ridge_solve(design_matrix, targets, sample_weights=weights)))
                anc.lipschitz_bound = estimate_node_lipschitz_bound(
                    anc,
                    np.asarray(obs.x_rows, dtype=float),
                    obs.feature_names,
                    role_map=cand_th._effective_role_map(anc, anc_fit_domain),
                    concept_registry=anc_fit_ctx["concept_registry"],
                    concept_param_bindings=anc_fit_ctx["parameter_bindings"],
                )
            anc.version += 1
            cand_th.upsert_node(anc)
            proposals.append(
                CandidateProposal(
                    action="AncestorReweight",
                    candidate_theory=cand_th,
                    primary_node_id=anc_id,
                )
            )

        # Wormhole-cluster `H_shared` parametric revision (`G5` / `shared_04`):
        # When `obs` conflicts on a wormhole-synced target (or its donor), jointly refit the shared donor
        # across ALL validated cluster obligations `(d0, d1, d2, ...)` + `obs`, competing fairly against `H_local` & `H_map`!
        if leaf_nd is not None and self.arm != "WormholeDAG":
            root_donor_id: str | None = None
            b_wid = leaf_nd.metadata.get("bound_wormhole_id")
            if b_wid is not None and str(b_wid) in theory.wormholes:
                cur_wh = theory.wormholes[str(b_wid)]
                seen_wh: set[str] = set()
                while cur_wh is not None and cur_wh.wormhole_id not in seen_wh and theory._effective_wormhole_status(cur_wh) != "revoked":
                    seen_wh.add(cur_wh.wormhole_id)
                    root_donor_id = cur_wh.source_node_id
                    src_n = theory.nodes.get(root_donor_id)
                    up_wid = src_n.metadata.get("bound_wormhole_id") if src_n is not None else None
                    cur_wh = theory.wormholes.get(str(up_wid)) if up_wid is not None else None
            elif any(
                wh.source_node_id == leaf_nd.node_id and theory._effective_wormhole_status(wh) != "revoked"
                for wh in theory.wormholes.values()
            ):
                root_donor_id = leaf_nd.node_id

            if root_donor_id is not None and root_donor_id in theory.nodes:
                donor_nd = theory.nodes[root_donor_id]
                s_vars_d, canon_roles_d = canonical_node_source_roles(donor_nd)
                synced_targets: dict[str, GeneralizedWormhole] = {}
                for wh_c in theory.wormholes.values():
                    if wh_c.source_node_id == root_donor_id and theory._effective_wormhole_status(wh_c) != "revoked":
                        t_c = theory.nodes.get(wh_c.target_node_id)
                        if t_c is not None and t_c.epistemic_status == "active" and t_c.metadata.get("wormhole_sync_donor"):
                            synced_targets[t_c.node_id] = wh_c

                if s_vars_d and synced_targets and donor_nd.epistemic_status == "active":
                    cluster_node_ids = {root_donor_id, *synced_targets.keys()}
                    cluster_obls = [
                        obl
                        for obl in theory.obligations.values()
                        if obl.evidence_id != obs.evidence_id
                        and obl.epistemic_status in {"explained", "reinterpreted"}
                        and bool(set(obl.explanation_path) & cluster_node_ids)
                    ]
                    synth_batches: list[WorldObservation] = []
                    cluster_hist_rows = 0

                    def _to_donor_frame(batch_obs: WorldObservation, routed_nid: str) -> WorldObservation | None:
                        if not batch_obs.x_rows:
                            return None
                        xb = np.asarray(batch_obs.x_rows, dtype=float)
                        yb = np.asarray(batch_obs.y_values, dtype=float)
                        if routed_nid == root_donor_id:
                            d_rmap = theory._effective_role_map(donor_nd, batch_obs.domain)
                            try:
                                env_b = build_feature_env(batch_obs.feature_names, xb, d_rmap)
                                z_mat = np.column_stack([env_b[sv] for sv in s_vars_d])
                            except (KeyError, ValueError):
                                return None
                            return WorldObservation(
                                evidence_id=batch_obs.evidence_id,
                                step_index=batch_obs.step_index,
                                domain=donor_nd.domain,
                                feature_names=s_vars_d,
                                x_rows=tuple(tuple(float(v) for v in r) for r in z_mat),
                                y_values=tuple(float(v) for v in yb),
                                tolerance=batch_obs.tolerance,
                            )
                        wh_t = synced_targets.get(routed_nid)
                        if wh_t is None:
                            return None
                        try:
                            d_to_tgt, _, d_sc, d_sh = resolve_canonical_wormhole_bindings(
                                s_vars_d,
                                canon_roles_d,
                                wh_t.input_mapping,
                                source_feature_map=donor_nd.feature_role_map,
                                node_id=routed_nid,
                            )
                            sy = float(wh_t.output_mapping.get("scale", 1.0))
                            ty = float(wh_t.output_mapping.get("shift", 0.0))
                            if abs(sy) < 1e-9:
                                return None
                            cols_z = []
                            for sv in s_vars_d:
                                tf = d_to_tgt[sv]
                                if tf not in batch_obs.feature_names:
                                    return None
                                col_raw = xb[:, batch_obs.feature_names.index(tf)]
                                cols_z.append(float(d_sc[sv]) * col_raw + float(d_sh[sv]))
                            z_mat = np.column_stack(cols_z)
                            y_eq = (yb - ty) / sy
                            tol_eq = max(1e-6, float(batch_obs.tolerance) / abs(sy))
                            return WorldObservation(
                                evidence_id=batch_obs.evidence_id,
                                step_index=batch_obs.step_index,
                                domain=donor_nd.domain,
                                feature_names=s_vars_d,
                                x_rows=tuple(tuple(float(v) for v in r) for r in z_mat),
                                y_values=tuple(float(v) for v in y_eq),
                                tolerance=tol_eq,
                            )
                        except (KeyError, ValueError, TypeError):
                            return None

                    obs_frame = _to_donor_frame(obs, leaf_nd.node_id)
                    frames_ok = obs_frame is not None
                    if obs_frame is not None:
                        synth_batches.append(obs_frame)
                    if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE and cluster_obls:
                        all_obl_list = list(theory.obligations.values())
                        all_for_cluster = [obs, *(o.observation for o in all_obl_list)]
                        cl_reps = measurement_component_representatives(all_for_cluster)
                        obs_comp = cl_reps.get(0)
                        cl_comp_by_eid = {
                            str(o.evidence_id): cl_reps[idx + 1]
                            for idx, o in enumerate(all_obl_list)
                            if (idx + 1) in cl_reps
                        }
                        seen_cl_comps: set[int] = ({obs_comp} if obs_comp is not None else set())
                        dedup_cluster_obls = []
                        for c_obl in sorted(
                            cluster_obls,
                            key=lambda o: (
                                int(o.observation.step_index),
                                bool(
                                    (
                                        object.__getattribute__(o.observation, "observable_context")
                                        if type(o.observation) is WorldObservation
                                        else o.observation.observable_context
                                    ).get("replay_of_evidence_id")
                                ),
                                str(o.evidence_id),
                            ),
                        ):
                            ck = cl_comp_by_eid.get(str(c_obl.evidence_id))
                            if ck is not None:
                                if ck in seen_cl_comps:
                                    continue
                                seen_cl_comps.add(ck)
                            dedup_cluster_obls.append(c_obl)
                        cluster_obls = dedup_cluster_obls
                    for c_obl in cluster_obls:
                        hit_nid = next((nid for nid in reversed(c_obl.explanation_path) if nid in cluster_node_ids), None)
                        if hit_nid is None:
                            continue
                        fr = _to_donor_frame(c_obl.observation, hit_nid)
                        if fr is None:
                            frames_ok = False
                            break
                        synth_batches.append(fr)
                        cluster_hist_rows += len(c_obl.observation.x_rows)

                    if frames_ok and len(synth_batches) >= 2:
                        shared_th = theory.clone()
                        shared_donor = shared_th.nodes[root_donor_id]
                        sym_d = shared_donor.metadata.get("symbolic_mechanism")
                        shared_ok = False
                        if sym_d is not None:
                            try:
                                mech_d = sym_d if isinstance(sym_d, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_d)
                                x_cat_s = np.vstack([np.asarray(b.x_rows, dtype=float) for b in synth_batches])
                                y_cat_s = np.concatenate([np.asarray(b.y_values, dtype=float) for b in synth_batches])
                                w_cat_s = np.concatenate([
                                    np.full(len(b.x_rows), 1.0 / max(b.tolerance, 1e-5), dtype=float)
                                    for b in synth_batches
                                ])
                                fitted_shared = fit_symbolic_mechanism(
                                    mech_d, s_vars_d, x_cat_s, y_cat_s, residual_scale=w_cat_s
                                )
                                shared_donor.metadata["symbolic_mechanism"] = fitted_shared.to_dict()
                                shared_ok = True
                            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                                shared_ok = False
                        elif shared_donor.basis_terms:
                            w_sh, _, mr_sh = _fit_basis_across_batches(shared_donor.basis_terms, synth_batches)
                            if math.isfinite(mr_sh) and mr_sh <= 1.05:
                                shared_donor.weights = w_sh
                                shared_donor.lipschitz_bound = estimate_node_lipschitz_bound(
                                    shared_donor, np.asarray(synth_batches[0].x_rows, dtype=float), s_vars_d
                                )
                                shared_ok = True
                        if shared_ok:
                            shared_donor.version += 1
                            shared_th.upsert_node(shared_donor)
                            proposals.append(
                                CandidateProposal(
                                    action="AncestorReweight",
                                    candidate_theory=shared_th,
                                    primary_node_id=root_donor_id,
                                    donor_support_rows=cluster_hist_rows,
                                )
                            )
        if self.concept_evolution_enabled and self.concept_refutation_cascade_enabled:
            proposals.extend(
                self._propose_concept_refutation_cascade(
                    theory, obs, explanation_path, 0.0, mode="parametric"
                )
            )
        return proposals

    def _propose_specialize(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        explanation_path: list[str],
    ) -> list[CandidateProposal]:
        if "Specialize" not in self.allowed_actions:
            return []
        active_dom = theory.active_nodes(obs.domain)
        if not active_dom:
            return []

        parent_id = explanation_path[-1] if explanation_path else active_dom[0].node_id
        parent_orig = theory.nodes.get(parent_id)
        if parent_orig is None:
            return []

        # Collect pooled rows from historical domain obligations routed to `parent_id` + `obs`
        hist_obls = [
            obl.observation
            for obl in theory.obligations.values()
            if obl.evidence_id != obs.evidence_id
            and obl.domain == obs.domain
            and obl.epistemic_status in {"explained", "reinterpreted"}
            and parent_id in obl.explanation_path
        ]
        all_batches = [*hist_obls, obs]
        x_new = np.asarray(obs.x_rows, dtype=float)
        if x_new.ndim == 1:
            x_new = x_new.reshape(1, -1)
        x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in all_batches if len(b.x_rows) > 0])
        y_all = np.concatenate([np.asarray(b.y_values, dtype=float) for b in all_batches if len(b.x_rows) > 0])
        if x_all.shape[0] < 6:
            return []

        fnames = list(obs.feature_names)
        d = len(fnames)
        parent_guards = list(parent_orig.scope_guard)

        # Build candidate 1-clause and 2-clause conjunctive guards
        candidate_guards: list[list[dict[str, Any]]] = []
        for j in range(d):
            fj = fnames[j]
            col_all = x_all[:, j]
            if float(np.std(col_all)) < 1e-12:
                continue
            thresholds: set[float] = {
                round(float(np.quantile(col_all, q)), 6) for q in (0.20, 0.35, 0.50, 0.65, 0.80)
            }
            if hist_obls:
                x_hist = np.vstack([np.asarray(b.x_rows, dtype=float) for b in hist_obls])
                h_max, h_min = float(np.max(x_hist[:, j])), float(np.min(x_hist[:, j]))
                n_min, n_max = float(np.min(x_new[:, j])), float(np.max(x_new[:, j]))
                if n_min > h_max:
                    thresholds.add(round(0.5 * (h_max + n_min), 6))
                if n_max < h_min:
                    thresholds.add(round(0.5 * (n_max + h_min), 6))
            for thr in sorted(thresholds):
                candidate_guards.append([*parent_guards, {"field": fj, "op": ">=", "value": thr}])
                candidate_guards.append([*parent_guards, {"field": fj, "op": "<", "value": thr}])

        # Add 2-clause conjunctions across top feature pairs for localized multi-dimensional exceptions
        if d >= 2:
            for i, j in combinations(range(min(d, 3)), 2):
                fi, fj = fnames[i], fnames[j]
                ti = round(float(np.median(x_all[:, i])), 6)
                tj = round(float(np.median(x_all[:, j])), 6)
                for op_i in (">=", "<"):
                    for op_j in (">=", "<"):
                        candidate_guards.append(
                            [
                                *parent_guards,
                                {"field": fi, "op": op_i, "value": ti},
                                {"field": fj, "op": op_j, "value": tj},
                            ]
                        )

        best_split: tuple[float, list[dict[str, Any]], list[str], list[float], list[float] | None] | None = None
        lin_terms = ["1", *fnames[: min(d, 4)]]

        for guard in candidate_guards:
            mask_child = evaluate_scope_guard_mask(guard, fnames, x_all)
            mask_comp = ~mask_child
            n_child = int(np.sum(mask_child))
            n_comp = int(np.sum(mask_comp))
            if n_child < max(2, len(lin_terms) - 1) or n_comp < 2:
                continue
            # Ensure new batch actually intersects child guard!
            mask_new = evaluate_scope_guard_mask(guard, fnames, x_new)
            if not np.any(mask_new):
                continue

            sub_obs_child = WorldObservation(
                evidence_id="_child_fit",
                step_index=obs.step_index,
                domain=obs.domain,
                feature_names=obs.feature_names,
                x_rows=tuple(tuple(float(v) for v in r) for r in x_all[mask_child]),
                y_values=tuple(float(v) for v in y_all[mask_child]),
                tolerance=obs.tolerance,
            )
            c_terms, c_weights = _select_initial_linear_basis(sub_obs_child)
            phi_c = evaluate_basis_matrix(c_terms, fnames, x_all[mask_child])
            pred_c = phi_c @ np.asarray(c_weights, dtype=float)

            # Evaluate or refit parent on complement rows
            new_parent_weights: list[float] | None = None
            if parent_orig.metadata.get("symbolic_mechanism"):
                try:
                    pred_comp = theory.evaluate_single_node(parent_orig, obs.domain, fnames, x_all[mask_comp])
                except (ArithmeticError, KeyError, ValueError, SyntaxError):
                    continue
            elif parent_orig.basis_terms:
                try:
                    phi_p_comp = evaluate_basis_matrix(
                        parent_orig.basis_terms, fnames, x_all[mask_comp],
                        feature_role_map=theory._effective_role_map(parent_orig, obs.domain),
                    )
                except (ArithmeticError, KeyError, ValueError, SyntaxError):
                    continue
                pred_p_orig = phi_p_comp @ np.asarray(parent_orig.weights, dtype=float)
                rmse_comp_orig = float(np.sqrt(np.mean((y_all[mask_comp] - pred_p_orig) ** 2)))
                if rmse_comp_orig <= obs.tolerance * 0.85:
                    pred_comp = pred_p_orig
                else:
                    w_p_refit = _weighted_ridge_solve(phi_p_comp, y_all[mask_comp])
                    pred_comp = phi_p_comp @ w_p_refit
                    new_parent_weights = [float(v) for v in w_p_refit]
            else:
                pred_comp = np.zeros(n_comp, dtype=float)

            total_sq = float(np.sum((y_all[mask_child] - pred_c) ** 2) + np.sum((y_all[mask_comp] - pred_comp) ** 2))
            pooled_rmse = math.sqrt(total_sq / float(x_all.shape[0])) + 0.02 * len(guard)
            if best_split is None or pooled_rmse < best_split[0]:
                best_split = (pooled_rmse, guard, c_terms, c_weights, new_parent_weights)

        if best_split is None:
            return []

        _, win_guard, c_terms, c_weights, p_refit_w = best_split
        cand_th = theory.clone()
        root_parent_id = parent_id
        parent_nd = cand_th.nodes[parent_id]
        if parent_nd.layer_role == "scoped_branch" and parent_nd.parent_node_ids:
            root_parent_id = parent_nd.parent_node_ids[0]

        if p_refit_w is not None:
            parent_nd.weights = p_refit_w
            parent_nd.version += 1

        child_id = self._next_node_id(theory, f"branch_{obs.domain}")
        if child_id not in cand_th.nodes[root_parent_id].child_node_ids:
            cand_th.nodes[root_parent_id].child_node_ids.append(child_id)
        cand_th.upsert_node(cand_th.nodes[root_parent_id])
        if root_parent_id != parent_id:
            cand_th.upsert_node(parent_nd)

        child_nd = TheoryNode(
            node_id=child_id,
            domain=obs.domain,
            layer_role="scoped_branch",
            claim=f"Specialized regime branch in {obs.domain} under {win_guard}",
            basis_terms=c_terms,
            weights=c_weights,
            scope_guard=win_guard,
            causal_parents=extract_basis_variables(c_terms),
            parent_node_ids=[root_parent_id],
            version=1,
            epistemic_status="active",
            metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
        )
        child_nd.lipschitz_bound = estimate_node_lipschitz_bound(child_nd, x_new, obs.feature_names)
        cand_th.upsert_node(child_nd)
        return [
            CandidateProposal(
                action="Specialize",
                candidate_theory=cand_th,
                primary_node_id=child_id,
                parent_node_ids=[root_parent_id],
            )
        ]

    def _propose_generalize(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        if "Generalize" not in self.allowed_actions:
            return []
        # Skip pure observational-vs-interventional confounding unless causal filter runs in Reground
        if obs.is_interventional:
            return []

        domain_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and (obl.ever_validated or obl.epistemic_status in {"unresolved", "refuted"})
            and not obl.observation.is_interventional
        ]
        all_batches = [obl.observation for obl in domain_obls] + [obs]
        old_active = theory.active_nodes(obs.domain)

        proposals: list[CandidateProposal] = []
        if self.concept_evolution_enabled:
            proposals.extend(self._propose_concept_lift(theory, obs, initial_rmse, from_unify=False))
            if self.concept_refutation_cascade_enabled and old_active:
                proposals.extend(
                    self._propose_concept_refutation_cascade(
                        theory,
                        obs,
                        [nd.node_id for nd in old_active],
                        initial_rmse,
                        mode="structural",
                    )
                )

        if not old_active:
            return proposals
        if self.u4_empowered_mode and self.external_proposer is not None and any(
            nd.metadata.get("symbolic_mechanism") or extract_node_called_concepts(nd)
            for nd in old_active
        ):
            return proposals

        discovered = self._cached_generalized_basis_candidates(all_batches, obs.feature_names)
        x_ref = np.vstack([np.asarray(b.x_rows, dtype=float) for b in all_batches if len(b.x_rows) > 0])

        for terms, weights, max_ratio in discovered[:3]:
            if max_ratio > 1.05:
                continue
            # Avoid proposing an identical basis to a single existing active node (that's `LocalRefit`)
            if len(old_active) == 1 and old_active[0].basis_terms == terms and not old_active[0].scope_guard:
                continue

            cand_th = theory.clone()
            gen_id = self._next_node_id(theory, f"gen_{obs.domain}")
            demoted_parents: list[TheoryNode] = []
            for old_nd in cand_th.active_nodes(obs.domain):
                old_nd.epistemic_status = "limiting_case"
                old_nd.limiting_case_of = gen_id
                old_nd.version += 1
                cand_th.upsert_node(old_nd)
                demoted_parents.append(theory.nodes[old_nd.node_id])

            gen_node = TheoryNode(
                node_id=gen_id,
                domain=obs.domain,
                layer_role="abstract_principle",
                claim=f"Unified law in {obs.domain}: {' + '.join(terms)}",
                basis_terms=terms,
                weights=weights,
                scope_guard=[],
                causal_parents=extract_basis_variables(terms),
                child_node_ids=[p.node_id for p in demoted_parents],
                version=1,
                epistemic_status="active",
                metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
            )
            gen_node.lipschitz_bound = estimate_node_lipschitz_bound(gen_node, x_ref, obs.feature_names)
            cand_th.upsert_node(gen_node)

            cert = build_conservative_extension_certificate(
                action="Generalize",
                prior_theory=theory,
                candidate_theory=cand_th,
                candidate_node=gen_node,
                parent_nodes=demoted_parents,
                domain_obligations=list(theory.obligations.values()),
                new_obs=obs,
                initial_new_rmse=initial_rmse,
            )
            if _promotion_declined(theory, obs, cert):
                continue
            proposals.append(
                CandidateProposal(
                    action="Generalize",
                    candidate_theory=cand_th,
                    primary_node_id=gen_id,
                    parent_node_ids=[p.node_id for p in demoted_parents],
                    certificate=cert,
                )
            )
        return proposals

    def _propose_reground(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        if "Reground" not in self.allowed_actions or not obs.is_interventional or obs.intervened_var is None:
            return []
        if obs.intervened_var not in obs.feature_names or len(obs.feature_names) < 2:
            return []

        old_active = theory.active_nodes(obs.domain)
        if not old_active:
            return []

        x_int_batch = np.asarray(obs.x_rows, dtype=float)
        y_int_batch = np.asarray(obs.y_values, dtype=float)
        int_var = obs.intervened_var
        int_idx = obs.feature_names.index(int_var)

        obs_hist_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and not obl.observation.is_interventional
            and obl.epistemic_status in {"explained", "reinterpreted"}
            and obl.observation.x_rows
            and obl.observation.feature_names == obs.feature_names
        ]
        int_hist_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and obl.observation.is_interventional
            and obl.epistemic_status in {"explained", "reinterpreted"}
            and obl.observation.x_rows
            and obl.observation.feature_names == obs.feature_names
        ]
        all_domain_batches = [obl.observation for obl in [*obs_hist_obls, *int_hist_obls]] + [obs]

        # Identify invariant causal parent candidates `z != intervened_var` via M6 partial correlation
        non_int_features: list[tuple[float, str, int]] = []
        for j, fname in enumerate(obs.feature_names):
            if fname == int_var:
                continue
            score_j = abs(partial_corr_xy_given_z(x_int_batch[:, j], y_int_batch, x_int_batch[:, int_idx]))
            if obs_hist_obls:
                x_oh = np.vstack([np.asarray(o.observation.x_rows, dtype=float) for o in obs_hist_obls])
                y_oh = np.concatenate([np.asarray(o.observation.y_values, dtype=float) for o in obs_hist_obls])
                # True confounder screens off X from Y: `|r_{X,Y | Z}|` small while `|r_{Z,Y | X}|` large!
                p_zy_x = abs(partial_corr_xy_given_z(x_oh[:, j], y_oh, x_oh[:, int_idx]))
                p_xy_z = abs(partial_corr_xy_given_z(x_oh[:, int_idx], y_oh, x_oh[:, j]))
                score_j = max(score_j, p_zy_x + max(0.0, 0.5 - p_xy_z))
            non_int_features.append((score_j, fname, j))

        non_int_features.sort(reverse=True)
        if not non_int_features:
            return []

        top_causal_names = [item[1] for item in non_int_features if item[0] >= 0.20] or [non_int_features[0][1]]

        # Test whether `intervened_var` ALSO has any genuine direct causal effect under `do(intervened_var)`
        z_primary_idx = non_int_features[0][2]
        direct_effect_x = abs(
            partial_corr_xy_given_z(x_int_batch[:, int_idx], y_int_batch, x_int_batch[:, z_primary_idx])
        )
        candidate_feature_pool = (
            tuple([*top_causal_names, int_var]) if direct_effect_x >= 0.28 else tuple(top_causal_names)
        )

        # Search compact causal structural equations over `candidate_feature_pool`
        projected_batches: list[WorldObservation] = []
        col_indices = [obs.feature_names.index(fn) for fn in candidate_feature_pool]
        for b in all_domain_batches:
            xb = np.asarray(b.x_rows, dtype=float)[:, col_indices]
            projected_batches.append(
                WorldObservation(
                    evidence_id=b.evidence_id,
                    step_index=b.step_index,
                    domain=b.domain,
                    feature_names=candidate_feature_pool,
                    x_rows=tuple(tuple(float(v) for v in r) for r in xb),
                    y_values=b.y_values,
                    tolerance=b.tolerance,
                    is_interventional=b.is_interventional,
                    intervened_var=b.intervened_var if b.intervened_var in candidate_feature_pool else None,
                )
            )

        causal_candidates: list[tuple[list[str], list[float], float]] = []
        # Test linear causal laws first (Occam priority)
        for k_sub in range(1, min(len(candidate_feature_pool), 3) + 1):
            sub_f = list(candidate_feature_pool[:k_sub])
            t_lin, w_lin, _, mr_lin = _prune_redundant_intercept(["1", *sub_f], projected_batches)
            causal_candidates.append((t_lin, w_lin, mr_lin))

        # Also test nonlinear causal laws (quadratic / saturation / bilinear) over `candidate_feature_pool`
        causal_candidates.extend(_discover_generalized_basis_candidates(projected_batches, candidate_feature_pool)[:3])
        causal_candidates.sort(key=lambda item: (0 if item[2] <= 0.98 else 1, len(item[0]) * 0.08 + item[2]))

        best_causal = next((c for c in causal_candidates if c[2] <= 1.05), None)
        if best_causal is None:
            return []

        c_terms, c_weights, _ = best_causal
        c_vars = extract_basis_variables(c_terms)

        cand_th = theory.clone()
        reg_id = self._next_node_id(theory, f"reground_{obs.domain}")
        demoted_parents: list[TheoryNode] = []
        for old_nd in cand_th.active_nodes(obs.domain):
            old_nd.epistemic_status = "limiting_case"
            old_nd.limiting_case_of = reg_id
            old_nd.metadata["epistemic_demotion_target"] = "L1_ASSOCIATIONAL_SHADOW"
            old_nd.version += 1
            cand_th.upsert_node(old_nd)
            demoted_parents.append(theory.nodes[old_nd.node_id])

        reg_node = TheoryNode(
            node_id=reg_id,
            domain=obs.domain,
            layer_role="mid_mechanism",
            claim=f"Regrounded interventional invariant in {obs.domain}: {' + '.join(c_terms)}",
            basis_terms=c_terms,
            weights=c_weights,
            scope_guard=[],
            causal_parents=c_vars,
            child_node_ids=[p.node_id for p in demoted_parents],
            version=1,
            epistemic_status="active",
            epistemic_level="L2_interventional_invariant",
            metadata={
                "tolerance": obs.tolerance,
                "created_step": obs.step_index,
            },
        )
        reg_node.lipschitz_bound = estimate_node_lipschitz_bound(reg_node, x_int_batch, obs.feature_names)
        cand_th.upsert_node(reg_node)

        cert = build_conservative_extension_certificate(
            action="Reground",
            prior_theory=theory,
            candidate_theory=cand_th,
            candidate_node=reg_node,
            parent_nodes=demoted_parents,
            domain_obligations=list(cand_th.obligations.values()),
            new_obs=obs,
            initial_new_rmse=initial_rmse,
        )
        if _promotion_declined(theory, obs, cert):
            return []

        return [
            CandidateProposal(
                action="Reground",
                candidate_theory=cand_th,
                primary_node_id=reg_id,
                parent_node_ids=[p.node_id for p in demoted_parents],
                certificate=cert,
            )
        ]

    def _cached_generalized_basis_candidates(
        self,
        batches: list[WorldObservation],
        feature_names: tuple[str, ...],
    ) -> list[tuple[list[str], list[float], float]]:
        u4_cache = _U4_STEP_PROPOSAL_CACHE.get(id(self)) if self.u4_empowered_mode else None
        if u4_cache is None:
            return _discover_generalized_basis_candidates(batches, feature_names)
        key = ("gen_basis", tuple(b.evidence_id for b in batches), tuple(feature_names))
        if key not in u4_cache:
            u4_cache[key] = _discover_generalized_basis_candidates(batches, feature_names)
        return list(u4_cache[key])

    @staticmethod
    def _fit_symbolic_transfer(
        mechanism: SymbolicMechanism,
        role_map: dict[str, str],
        target_batches: list[WorldObservation],
        extend_shared: bool,
        *,
        u4_partial_pooling: bool = False,
    ) -> tuple[float, SymbolicMechanism, bool]:
        batches = [batch for batch in target_batches if batch.x_rows]
        features = tuple(role_map.values())
        parameters = set(mechanism.linear_parameters) | set(mechanism.nonlinear_parameters)
        if parameters != set(mechanism.parameter_values) or any(
            parameters.intersection(batch.feature_names) for batch in batches
        ):
            raise ValueError("Invalid symbolic transfer parameter bindings")
        x_target_all = np.vstack([_observation_columns(batch, features) for batch in batches])
        y_target_all = np.concatenate([batch.y_values for batch in batches])
        env = build_feature_env(features, x_target_all, role_map)
        offsets = np.cumsum([len(batch.x_rows) for batch in batches[:-1]])

        def max_ratio(fitted: SymbolicMechanism) -> float:
            with np.errstate(over="raise", invalid="raise"):
                prediction = evaluate_basis_term(fitted.expression, {**env, **fitted.parameter_values})
                residuals = np.split(y_target_all - prediction, offsets)
                return max(
                    float(np.sqrt(np.mean(residual**2))) / max(batch.tolerance, 1e-6)
                    for batch, residual in zip(batches, residuals)
                )

        def fit_and_score(spec: SymbolicMechanism) -> tuple[float, SymbolicMechanism]:
            try:
                fitted = fit_symbolic_mechanism(
                    spec, features, x_target_all, y_target_all, feature_role_map=role_map,
                )
                return max_ratio(fitted), fitted
            except (ArithmeticError, KeyError, ValueError, np.linalg.LinAlgError):
                return float("inf"), spec

        try:
            max_univ_ratio = max_ratio(mechanism)
        except (ArithmeticError, KeyError, ValueError):
            max_univ_ratio = float("inf")
        if (u4_partial_pooling and not parameters) or (extend_shared and not u4_partial_pooling):
            return max_univ_ratio, mechanism, True

        if u4_partial_pooling:
            # Stage U4 (`U4-B` / `G4`): remove rigid `n >= k + 4` nonlinear refit block and narrow sign-locked bounds;
            # compete frozen donor shape vs soft partial-pooling Ridge vs relaxed regularized refit using canonical
            # `fit_symbolic_regularized` shared equally with strong external baselines (`Z01`).
            all_p = tuple(dict.fromkeys([*mechanism.linear_parameters, *mechanism.nonlinear_parameters]))
            n_rows = int(y_target_all.size)
            mean_tol = max(float(np.mean([b.tolerance for b in batches])), 1e-6)
            relaxed_bounds: dict[str, tuple[float | None, float | None]] = {}
            for pn in all_p:
                lo, hi = mechanism.parameter_constraints.get(pn, (-30.0, 30.0))
                val = float(mechanism.parameter_values.get(pn, 0.0))
                if pn in mechanism.linear_parameters or (lo is not None and abs(float(lo)) < 1e-12 and hi is not None and float(hi) > 0.0 and pn in {"p0", "p1", "A", "c0"}):
                    span = max(abs(float(hi)) if hi is not None else 30.0, abs(val) * 2.0, 30.0)
                    relaxed_bounds[pn] = (-span, span)
                else:
                    r_lo = min(float(lo), val) if lo is not None else -30.0
                    r_hi = max(float(hi), val) if hi is not None else 30.0
                    relaxed_bounds[pn] = (r_lo, r_hi)

            candidates_u4: list[tuple[float, float, SymbolicMechanism, bool]] = []
            def free_params_identified(spec: SymbolicMechanism, free_p: Sequence[str], frozen_map: dict[str, float]) -> bool:
                if not free_p:
                    return True
                support = analyze_parameter_identifiability(
                    spec.expression, shared_params=all_p, param_values=spec.parameter_values,
                    x_rows=x_target_all, feature_names=features, feature_role_map=role_map,
                    y_values=y_target_all, residual_sigma=mean_tol, frozen_params=frozen_map,
                )
                return all(support.identifiability_status.get(p) == "identified" for p in free_p)

            # Candidate 0: Zero-parameter exact donor reuse (competes fairly; never short-circuits before local competition).
            if math.isfinite(max_univ_ratio):
                candidates_u4.append((max_univ_ratio**2, max_univ_ratio, mechanism, True))

            # Candidate 1: Frozen nonlinear shape (fitting ONLY linear params; verifies identifiability of free linear params).
            if mechanism.linear_parameters and mechanism.nonlinear_parameters:
                frozen_nl = {p: float(mechanism.parameter_values[p]) for p in mechanism.nonlinear_parameters}
                fit_fr = fit_symbolic_regularized(
                    mechanism.expression,
                    features,
                    x_target_all,
                    y_target_all,
                    all_p,
                    param_bounds=relaxed_bounds,
                    param_init=mechanism.parameter_values,
                    feature_role_map=role_map,
                    frozen_params=frozen_nl,
                    noise_sigma=mean_tol,
                    max_nfev=120,
                    compute_support_summary=False,
                )
                if fit_fr.get("ok"):
                    spec_fr = replace(
                        mechanism,
                        parameter_constraints=relaxed_bounds,
                        parameter_values={p: float(fit_fr["params"][p]) for p in all_p},
                    )
                    mr_fr = max_ratio(spec_fr)
                    k_fr = max(len(mechanism.linear_parameters), 1)
                    if free_params_identified(spec_fr, mechanism.linear_parameters, frozen_nl):
                        candidates_u4.append((mr_fr**2 + 0.02 * k_fr / max(n_rows, 1), mr_fr, spec_fr, False))

            # Candidate 2: Soft partial-pooling Ridge centered on donor nonlinear parameters (works even for n < k!)
            nl_prior_names = tuple(mechanism.nonlinear_parameters or all_p)
            prior_mean = {p: float(mechanism.parameter_values[p]) for p in nl_prior_names}
            prior_prec = {p: 0.35 for p in nl_prior_names}
            fit_pp = fit_symbolic_regularized(
                mechanism.expression,
                features,
                x_target_all,
                y_target_all,
                all_p,
                param_bounds=relaxed_bounds,
                param_init=mechanism.parameter_values,
                feature_role_map=role_map,
                prior_mean=prior_mean,
                prior_precision_sqrt=prior_prec,
                prior_param_names=nl_prior_names,
                noise_sigma=mean_tol,
                max_nfev=140,
                compute_support_summary=False,
            )
            if fit_pp.get("ok"):
                spec_pp = replace(
                    mechanism,
                    parameter_constraints=relaxed_bounds,
                    parameter_values={p: float(fit_pp["params"][p]) for p in all_p},
                )
                mr_pp = max_ratio(spec_pp)
                k_pp = max(int(fit_pp.get("effective_dof", len(all_p))), 1)
                candidates_u4.append((mr_pp**2 + 0.02 * k_pp / max(n_rows, 1), mr_pp, spec_pp, False))

            # Candidate 3: Weakly regularized independent target refit when donor prior doesn't tightly explain target
            best_so_far_mr = min((c[1] for c in candidates_u4), default=float("inf"))
            if best_so_far_mr > 0.65:
                fit_ind = fit_symbolic_regularized(
                    mechanism.expression,
                    features,
                    x_target_all,
                    y_target_all,
                    all_p,
                    param_bounds=relaxed_bounds,
                    param_init=mechanism.parameter_values,
                    feature_role_map=role_map,
                    prior_mean={p: float(mechanism.parameter_values[p]) for p in all_p},
                    prior_precision_sqrt={p: 0.02 for p in all_p},
                    prior_param_names=all_p,
                    noise_sigma=mean_tol,
                    max_nfev=140,
                    compute_support_summary=False,
                )
                if fit_ind.get("ok"):
                    spec_ind = replace(
                        mechanism,
                        parameter_constraints=relaxed_bounds,
                        parameter_values={p: float(fit_ind["params"][p]) for p in all_p},
                    )
                    mr_ind = max_ratio(spec_ind)
                    candidates_u4.append((mr_ind**2 + 0.02 * len(all_p) / max(n_rows, 1), mr_ind, spec_ind, False))

            if candidates_u4:
                _, win_mr, win_spec, win_univ = min(candidates_u4, key=lambda item: (item[0], item[1]))
                return win_mr, win_spec, win_univ
            return float("inf"), mechanism, False

        frozen_bounds = {
            name: (mechanism.parameter_values[name], mechanism.parameter_values[name])
            for name in mechanism.nonlinear_parameters
        }
        frozen_nonlinear = replace(
            mechanism, parameter_constraints={**mechanism.parameter_constraints, **frozen_bounds},
        )
        mr_cal, calibrated = fit_and_score(frozen_nonlinear)
        # A sufficiently accurate inherited nonlinear fit needs no additional free parameters.
        if mr_cal > 0.35 and x_target_all.shape[0] >= len(parameters) + 4:
            mr_full, full = fit_and_score(mechanism)
            if mr_full < mr_cal:
                mr_cal, calibrated = mr_full, full
        if max_univ_ratio <= 0.35 and max_univ_ratio <= 1.35 * max(mr_cal, 1e-4):
            return max_univ_ratio, mechanism, True
        return mr_cal, calibrated, False

    @staticmethod
    def _obligation_component_map(
        theory: GlobalTheoryState,
    ) -> tuple[dict[str, str], dict[str, tuple[int, bool, str]]]:
        """Resolve each obligation's `evidence_id` to its canonical acquisition/replay
        component key over ALL `theory.obligations` (order-independent, transitive).
        """
        obl_items = list(theory.obligations.items())
        all_obs = [obl.observation for _, obl in obl_items]
        reps = measurement_component_representatives(all_obs)
        comp_key_by_eid: dict[str, str] = {}
        acq_order_by_eid: dict[str, tuple[int, bool, str]] = {}
        for idx, (eid, obl) in enumerate(obl_items):
            obs = obl.observation
            ctx = (
                object.__getattribute__(obs, "observable_context")
                if type(obs) is WorldObservation
                else obs.observable_context
            )
            replay_flag = bool(isinstance(ctx.get("replay_of_evidence_id"), str) and ctx.get("replay_of_evidence_id"))
            acq_order_by_eid[eid] = (int(obs.step_index), replay_flag, str(eid))
            if idx in reps:
                comp_key_by_eid[eid] = str(all_obs[reps[idx]].evidence_id)
        return comp_key_by_eid, acq_order_by_eid

    @staticmethod
    def _dedup_source_evidence_ids(
        theory: GlobalTheoryState,
        source_evidence_ids: Sequence[str],
    ) -> list[str]:
        if not source_evidence_ids:
            return []
        raw_list = [str(raw_eid) for raw_eid in source_evidence_ids]
        if len(raw_list) == 1:
            return raw_list
        comp_key_by_eid, acq_order_by_eid = DialecticalRevisionEngine._obligation_component_map(theory)
        best_listed_by_comp: dict[str, str] = {}
        comp_order: list[str] = []
        for eid in raw_list:
            ck = comp_key_by_eid.get(eid, eid)
            if ck not in best_listed_by_comp:
                comp_order.append(ck)
                best_listed_by_comp[ck] = eid
            else:
                prev = best_listed_by_comp[ck]
                if acq_order_by_eid.get(eid, (0, False, eid)) < acq_order_by_eid.get(prev, (0, False, prev)):
                    best_listed_by_comp[ck] = eid
        return [best_listed_by_comp[ck] for ck in comp_order]

    @staticmethod
    def _donor_support_info(theory: GlobalTheoryState, src_nd: TheoryNode) -> tuple[int, list[str]]:
        """Count empirically validated rows whose bound `explanation_path`/`bound_node_versions`/`bound_concept_versions` used `src_nd` (`G5` / `P1-02` / `R2-P1-01`).

        Deduplicates exact replays and shared-acquisition components using the same
        provenance-component semantics as `unique_measurement_indices()` across ALL
        `theory.obligations`, while preserving independent repeated acquisitions and
        row-wise executed-node filtering for scoped node donors.
        """
        if src_nd.layer_role == "concept":
            raw_c = src_nd.metadata.get("concept_contract") or {}
            c_id = str(raw_c.get("concept_id", ""))
            if not c_id:
                return 0, []
            # Also count validated rows of transitively depended-upon lower-order concepts `c_sub`
            c_contracts = theory.all_concept_contracts()
            rel_c_vers: dict[str, int] = {c_id: src_nd.version}
            for sub_cid in theory._transitive_called_concepts((c_id,)):
                if sub_cid in c_contracts:
                    rel_c_vers[sub_cid] = c_contracts[sub_cid].version
            matched_c: list[tuple[str, int]] = []
            for eid, obl in theory.obligations.items():
                if not obl.ever_validated or obl.epistemic_status not in {"explained", "reinterpreted"}:
                    continue
                if not obl.observation.x_rows:
                    continue
                if any(obl.bound_concept_versions.get(rc) == rv for rc, rv in rel_c_vers.items()):
                    matched_c.append((eid, len(obl.observation.x_rows)))
            if not matched_c:
                return 0, []
            if len(matched_c) == 1:
                return matched_c[0][1], [matched_c[0][0]]
            comp_key_by_eid, acq_order_by_eid = DialecticalRevisionEngine._obligation_component_map(theory)
            unique_c_rows: set[tuple[str, int]] = set()
            best_c_eid_by_comp: dict[str, str] = {}
            for eid, n_rows in matched_c:
                comp_key = comp_key_by_eid.get(eid, eid)
                prev_eid = best_c_eid_by_comp.get(comp_key)
                if prev_eid is None or acq_order_by_eid.get(eid, (0, False, eid)) < acq_order_by_eid.get(prev_eid, (0, False, prev_eid)):
                    best_c_eid_by_comp[comp_key] = eid
                for r_idx in range(n_rows):
                    unique_c_rows.add((comp_key, int(r_idx)))
            c_ev_ids = sorted(
                best_c_eid_by_comp.values(),
                key=lambda e: acq_order_by_eid.get(e, (0, False, e)),
            )
            return len(unique_c_rows), c_ev_ids

        valid_node_versions: dict[str, int] = {src_nd.node_id: src_nd.version}
        cur_wid = src_nd.metadata.get("bound_wormhole_id")
        seen_wh: set[str] = set()
        while cur_wid is not None and str(cur_wid) in theory.wormholes and str(cur_wid) not in seen_wh:
            wid_str = str(cur_wid)
            seen_wh.add(wid_str)
            wh_up = theory.wormholes[wid_str]
            if theory._effective_wormhole_status(wh_up) != "validated" or wh_up.source_node_id not in theory.nodes:
                break
            up_nd = theory.nodes[wh_up.source_node_id]
            if up_nd.version != wh_up.source_node_version:
                break
            valid_node_versions[up_nd.node_id] = up_nd.version
            cur_wid = up_nd.metadata.get("bound_wormhole_id")

        def _executed_set(winner_nid: str | None) -> set[str]:
            if winner_nid is None or winner_nid not in theory.nodes:
                return set()
            out: set[str] = set()
            stack = [winner_nid]
            while stack:
                cur = stack.pop()
                if cur in out or cur not in theory.nodes:
                    continue
                out.add(cur)
                for pid in theory._executable_parent_ids(theory.nodes[cur]):
                    if pid in theory.nodes:
                        stack.append(pid)
            return out

        matched_target_set = set(valid_node_versions.keys())
        matched_hits: list[tuple[str, list[int]]] = []
        for eid, obl in theory.obligations.items():
            if not obl.ever_validated or obl.epistemic_status not in {"explained", "reinterpreted"}:
                continue
            matched_nids = [
                nid
                for nid in valid_node_versions
                if (nid in obl.explanation_path or nid in obl.bound_node_versions)
                and obl.bound_node_versions.get(nid, valid_node_versions[nid]) == valid_node_versions[nid]
            ]
            if not matched_nids or not obl.observation.x_rows:
                continue
            row_winners: list[str | None] = []
            pred_check = theory.predict_rows_detailed(
                obl.domain,
                obl.observation.feature_names,
                obl.observation.x_rows,
                obl.observation.is_interventional,
                obl.observation.intervened_var,
                _executed_node_ids=row_winners,
            )
            if not pred_check.is_valid_in_scope or len(row_winners) != len(obl.observation.x_rows):
                continue
            hit_indices = [
                r_idx
                for r_idx, w_nid in enumerate(row_winners)
                if pred_check.in_scope_mask[r_idx] and bool(_executed_set(w_nid) & matched_target_set)
            ]
            if hit_indices:
                matched_hits.append((eid, hit_indices))
        if not matched_hits:
            return 0, []
        if len(matched_hits) == 1:
            return len(matched_hits[0][1]), [matched_hits[0][0]]
        comp_key_by_eid, acq_order_by_eid = DialecticalRevisionEngine._obligation_component_map(theory)
        unique_row_keys: set[tuple[str, int]] = set()
        best_eid_by_comp: dict[str, str] = {}
        for eid, hit_indices in matched_hits:
            comp_key = comp_key_by_eid.get(eid, eid)
            prev_eid = best_eid_by_comp.get(comp_key)
            if prev_eid is None or acq_order_by_eid.get(eid, (0, False, eid)) < acq_order_by_eid.get(prev_eid, (0, False, prev_eid)):
                best_eid_by_comp[comp_key] = eid
            for r_idx in hit_indices:
                unique_row_keys.add((comp_key, int(r_idx)))
        ev_ids = sorted(
            best_eid_by_comp.values(),
            key=lambda e: acq_order_by_eid.get(e, (0, False, e)),
        )
        return len(unique_row_keys), ev_ids

    def _fit_l3_wormhole_morphism(
        self,
        theory: GlobalTheoryState,
        src_nd: TheoryNode,
        src_vars: list[str],
        role_names: list[str],
        perm: tuple[str, ...],
        fit_batches: list[WorldObservation],
    ) -> tuple[float, dict[str, Any], dict[str, Any], str, int, float] | None:
        """Fit compact L3 affine/scale morphism `y_B ~ s_y * f_A(s_x * x_B + t_x) + t_y` (`U1.2`).

        Searches in strict parsimony order (`k_free = 0 -> 1 -> 2 -> k+1 -> k+2 -> 2k+2`), capping
        `k_free <= total_rows - 1` on sparse batches so false commonalities cannot zero-DoF interpolate!
        Returns `(max_ratio, input_mapping, output_mapping, morphism_kind, k_free, max_rmse)` or `None`.
        """
        use_nll_fit = self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
        batches = self._deduplicate_batches(fit_batches) if use_nll_fit else [b for b in fit_batches if b.x_rows]
        if not batches:
            return None
        k = len(role_names)
        x_cat = np.vstack([_observation_columns(b, perm) for b in batches])
        y_cat = np.concatenate([np.asarray(b.y_values, dtype=float) for b in batches])
        n_rows = x_cat.shape[0]
        offsets = np.cumsum([len(b.x_rows) for b in batches[:-1]])
        tols = [max(float(b.tolerance), 1e-6) for b in batches]
        l3_row_w = self._batch_row_weights(batches) if use_nll_fit else np.ones(n_rows, dtype=float)
        role_map = dict(zip(role_names, perm))

        # Build exact frozen donor evaluator on `(N, k)` latent role matrix `z_mat`
        concept_reg = theory.all_concept_contracts()
        is_concept_src = src_nd.layer_role == "concept"
        concept_src_obj: ConceptContract | None = None
        if is_concept_src:
            raw_cc = src_nd.metadata.get("concept_contract")
            if not isinstance(raw_cc, dict):
                return None
            concept_src_obj = ConceptContract.from_dict(raw_cc)
            if not concept_src_obj.is_executable:
                return None
        b_wid = src_nd.metadata.get("bound_wormhole_id")
        has_bound_wh = (
            not is_concept_src
            and b_wid is not None
            and str(b_wid) in theory.wormholes
            and theory.wormholes[str(b_wid)].epistemic_status != "revoked"
        )
        sym_raw = src_nd.metadata.get("symbolic_mechanism")
        sym_mech = (
            (sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw))
            if sym_raw is not None
            else None
        )
        _, abs_terms, _ = canonicalize_basis_skeleton(src_nd.basis_terms) if src_nd.basis_terms else ([], [], "")
        w_donor = np.asarray(src_nd.weights, dtype=float) if src_nd.weights else np.zeros(0, dtype=float)
        c_call_str = (
            f"{concept_src_obj.concept_id}(" + ", ".join(concept_src_obj.input_roles) + ")"
            if concept_src_obj is not None
            else ""
        )
        compiled_c_call = _compile_basis_term(c_call_str) if c_call_str else None
        compiled_sym_expr = _compile_basis_term(sym_mech.expression.strip()) if sym_mech is not None else None
        compiled_abs_terms = tuple((t, _compile_basis_term(t.strip())) for t in abs_terms) if abs_terms else ()
        sym_pvals = dict(sym_mech.parameter_values) if sym_mech is not None else {}
        l3_y_w = y_cat * l3_row_w
        l3_rw_sq = float(np.dot(l3_row_w, l3_row_w))
        l3_rw_yw = float(np.dot(l3_row_w, l3_y_w))

        def eval_donor(z_mat: np.ndarray) -> np.ndarray:
            n_z = z_mat.shape[0]
            if concept_src_obj is not None and compiled_c_call is not None:
                z_c_env = {concept_src_obj.input_roles[idx_c]: z_mat[:, idx_c] for idx_c in range(k)}
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    raw_c = compiled_c_call(z_c_env, c_call_str, True, concept_reg, None, None, ())
                if isinstance(raw_c, np.ndarray) and raw_c.shape == (n_z,) and raw_c.dtype == np.float64:
                    return raw_c
                return np.asarray(np.broadcast_to(raw_c, (n_z,)), dtype=float)
            if has_bound_wh:
                # `src_nd` is itself a wormhole-mapped intermediate node (e.g. `B` in `A -> B -> C`):
                # evaluate `src_nd` on synthetic columns matching `src_vars`!
                return theory.evaluate_single_node(src_nd, src_nd.domain, tuple(src_vars), z_mat, strict=True)
            z_env: dict[str, Any] = {}
            for idx_c in range(k):
                col_c = z_mat[:, idx_c]
                z_env[src_vars[idx_c]] = col_c
                z_env[role_names[idx_c]] = col_c
            if sym_mech is not None and compiled_sym_expr is not None:
                z_env.update(sym_pvals)
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    raw_s = compiled_sym_expr(z_env, sym_mech.expression, True, concept_reg, None, None, ())
                if isinstance(raw_s, np.ndarray) and raw_s.shape == (n_z,) and raw_s.dtype == np.float64:
                    return raw_s
                return np.asarray(np.broadcast_to(raw_s, (n_z,)), dtype=float)
            cols = []
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                for t_src, t_fn in compiled_abs_terms:
                    raw_t = t_fn(z_env, t_src, True, concept_reg, None, None, ())
                    if isinstance(raw_t, np.ndarray) and raw_t.shape == (n_z,):
                        cols.append(raw_t)
                    else:
                        cols.append(np.broadcast_to(raw_t, (n_z,)))
            return np.column_stack(cols) @ w_donor

        def score_pred(y_hat: np.ndarray) -> tuple[float, float]:
            if not np.isfinite(y_hat).all():
                return float("inf"), float("inf")
            splits = np.split(y_cat - y_hat, offsets)
            rmses = [float(np.sqrt(np.mean(r**2))) for r in splits]
            ratios = [rm / tl for rm, tl in zip(rmses, tols)]
            return max(ratios), max(rmses)

        def solve_out_affine(g_vec: np.ndarray, allow_shift: bool) -> tuple[float, float] | None:
            if not np.isfinite(g_vec).all():
                return None
            gw = g_vec * l3_row_w
            s00 = float(np.dot(gw, gw))
            if not allow_shift:
                if s00 < 1e-12:
                    return None
                sy = float(np.dot(gw, l3_y_w) / s00)
                if abs(sy) < 1e-6 or not math.isfinite(sy):
                    return None
                return sy, 0.0
            if self.u4_empowered_mode:
                s01 = float(np.dot(gw, l3_row_w))
                det = s00 * l3_rw_sq - s01 * s01
                if det <= 1e-18 * max(1.0, s00 * l3_rw_sq):
                    return None
                g_y = float(np.dot(gw, l3_y_w))
                sy = (l3_rw_sq * g_y - s01 * l3_rw_yw) / det
                ty = (s00 * l3_rw_yw - s01 * g_y) / det
            else:
                if float(np.std(g_vec)) < 1e-10:
                    return None
                phi = np.column_stack([gw, l3_row_w])
                sol = np.linalg.lstsq(phi, l3_y_w, rcond=None)[0]
                sy, ty = float(sol[0]), float(sol[1])
            if abs(sy) < 1e-6 or not (math.isfinite(sy) and math.isfinite(ty)):
                return None
            return sy, ty

        candidates: list[tuple[float, dict[str, Any], dict[str, Any], str, int, float]] = []
        cand_nll_bits: list[float] = []
        x_pullback_probes = _domain_pullback_envelope_probes(x_cat)

        def try_record(
            sx: np.ndarray,
            tx: np.ndarray,
            sy: float,
            ty: float,
            m_kind: str,
            k_free: int,
            g_precomputed: np.ndarray | None = None,
        ) -> None:
            if any(abs(float(v)) < 1e-6 or not math.isfinite(float(v)) for v in sx):
                return
            if any(not math.isfinite(float(v)) for v in tx):
                return
            if abs(sy) < 1e-6 or not (math.isfinite(sy) and math.isfinite(ty)):
                return
            try:
                if g_precomputed is None:
                    g_precomputed = eval_donor(x_cat * sx[None, :] + tx[None, :])
                y_h = sy * g_precomputed + ty
                if x_pullback_probes.size > 0:
                    g_pb = eval_donor(x_pullback_probes * sx[None, :] + tx[None, :])
                    if not np.all(np.isfinite(g_pb)):
                        return
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                return
            mr, m_rmse = score_pred(y_h)
            if not math.isfinite(mr):
                return
            in_map = {
                "role_map": dict(role_map),
                "scales": {role_names[i]: float(sx[i]) for i in range(k) if abs(float(sx[i]) - 1.0) > 1e-9},
                "shifts": {role_names[i]: float(tx[i]) for i in range(k) if abs(float(tx[i])) > 1e-9},
            }
            out_map = {"scale": float(sy), "shift": float(ty)}
            candidates.append((mr, in_map, out_map, m_kind, k_free, m_rmse))
            cand_nll_bits.append((0.5 / math.log(2.0)) * float(np.sum(((y_h - y_cat) * l3_row_w) ** 2)))

        ones_k = np.ones(k, dtype=float)
        zeros_k = np.zeros(k, dtype=float)

        # Tier 0: Exact universal role permutation (`k_free = 0`)
        try_record(ones_k, zeros_k, 1.0, 0.0, "role_permutation", 0)

        # Tier 1: Output scale (`k_free = 1`) and output affine (`k_free = 2`)
        try:
            g0 = eval_donor(x_cat)
            if n_rows >= 2:
                out1 = solve_out_affine(g0, allow_shift=False)
                if out1 is not None:
                    try_record(ones_k, zeros_k, out1[0], 0.0, "affine_scale", 1)
            if n_rows >= 3:
                out2 = solve_out_affine(g0, allow_shift=True)
                if out2 is not None:
                    try_record(ones_k, zeros_k, out2[0], out2[1], "affine_scale", 2)
        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
            pass

        # Compute empirical donor column statistics if available for moment-aligned initialization
        sx_mom = ones_k.copy()
        tx_mom = zeros_k.copy()
        has_mom = False
        if is_concept_src:
            z_blocks: list[np.ndarray] = []
            for wh_ref in theory.wormholes.values():
                if wh_ref.source_node_id != src_nd.node_id or theory._effective_wormhole_status(wh_ref) == "revoked":
                    continue
                tgt_ref = theory.nodes.get(wh_ref.target_node_id)
                if tgt_ref is None or tgt_ref.epistemic_status != "active":
                    continue
                ref_obls = [
                    obl.observation
                    for obl in theory.obligations.values()
                    if obl.domain == tgt_ref.domain and obl.ever_validated and obl.observation.x_rows
                ]
                if not ref_obls:
                    continue
                try:
                    d_to_ref, _, sc_ref, sh_ref = resolve_canonical_wormhole_bindings(
                        tuple(src_vars),
                        tuple(role_names),
                        wh_ref.input_mapping,
                        node_id=tgt_ref.node_id,
                    )
                    x_ref_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in ref_obls])
                    ref_fnames = ref_obls[0].feature_names
                    cols_z_ref = [
                        float(sc_ref[sv]) * x_ref_cat[:, ref_fnames.index(d_to_ref[sv])] + float(sh_ref[sv])
                        for sv in src_vars
                    ]
                    z_blocks.append(np.column_stack(cols_z_ref))
                except (KeyError, ValueError, TypeError):
                    continue
            if z_blocks:
                z_d_all = np.vstack(z_blocks)
                for idx_v in range(k):
                    d_vals = z_d_all[:, idx_v]
                    t_vals = x_cat[:, idx_v]
                    std_d = float(np.std(d_vals))
                    std_t = float(np.std(t_vals))
                    if std_d > 1e-6 and std_t > 1e-6:
                        sx_mom[idx_v] = std_d / std_t
                        tx_mom[idx_v] = float(np.mean(d_vals)) - sx_mom[idx_v] * float(np.mean(t_vals))
                has_mom = True
        else:
            donor_obls = [
                obl.observation
                for obl in theory.obligations.values()
                if obl.domain == src_nd.domain and obl.ever_validated and obl.observation.x_rows
            ]
            if donor_obls:
                d_rmap = theory._effective_role_map(src_nd, src_nd.domain)
                x_d_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in donor_obls])
                d_fnames = donor_obls[0].feature_names
                ok_cols = True
                for idx_v, sv in enumerate(src_vars):
                    p_col = d_rmap.get(sv, sv)
                    if p_col not in d_fnames:
                        ok_cols = False
                        break
                    d_vals = x_d_all[:, d_fnames.index(p_col)]
                    t_vals = x_cat[:, idx_v]
                    std_d = float(np.std(d_vals))
                    std_t = float(np.std(t_vals))
                    if std_d > 1e-6 and std_t > 1e-6:
                        sx_mom[idx_v] = std_d / std_t
                        tx_mom[idx_v] = float(np.mean(d_vals)) - sx_mom[idx_v] * float(np.mean(t_vals))
                has_mom = ok_cols

        # Tier 2: Moment-aligned input affine + output scale/affine (`k_free = 1` or `2` target-y DoF!)
        # Under `u4_empowered_mode` on multi-input concepts, charge true affine complexity so covariate-shifted `tx_mom`
        # never undercuts clean Tier 2.5 (`sx_0`-only) while remaining available when genuine input shifts exist.
        check_sparse_concept = self.u4_empowered_mode and is_concept_src and k >= 2 and n_rows <= 5
        if has_mom and n_rows >= 3:
            for use_tx in (False, True):
                tx_use = tx_mom if use_tx else zeros_k
                k_t2_base = (2 * k if use_tx else k) if (self.u4_empowered_mode and is_concept_src and k >= 2) else 0
                try:
                    g_mom = eval_donor(x_cat * sx_mom[None, :] + tx_use[None, :])
                    out_m1 = solve_out_affine(g_mom, allow_shift=False)
                    if out_m1 is not None:
                        if not check_sparse_concept or score_pred(out_m1[0] * g_mom)[0] <= 0.65:
                            try_record(sx_mom, tx_use, out_m1[0], 0.0, "affine_scale", k_t2_base + 1, g_mom)
                    out_m2 = solve_out_affine(g_mom, allow_shift=True)
                    if out_m2 is not None:
                        if not check_sparse_concept or score_pred(out_m2[0] * g_mom + out_m2[1])[0] <= 0.65:
                            try_record(sx_mom, tx_use, out_m2[0], out_m2[1], "affine_scale", k_t2_base + 2, g_mom)
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                    pass

        min_abs_sx = (
            np.minimum(25.0, np.maximum(0.15, 0.20 * np.nan_to_num(np.abs(sx_mom), nan=0.15, posinf=25.0, neginf=25.0)))
            if has_mom
            else np.full(k, 0.15)
        )

        is_pure_linear_donor = (
            not is_concept_src
            and not has_bound_wh
            and sym_mech is None
            and bool(abs_terms)
            and set(abs_terms).issubset({"1", *src_vars, *role_names})
        )

        # Tier 2.5 (`U4` opt-in): Compact slot-0 scale `sx_0` (`sx[1:] = 1.0`), strictly keeping `k_free <= n_rows - 1`
        if self.u4_empowered_mode and is_concept_src and k >= 2 and n_rows >= 3:
            best_t25 = min((c[0] for c in candidates), default=float("inf"))
            if best_t25 > 0.15:
                t25_modes: tuple[bool, ...] = (False, True) if n_rows >= 4 else (False,)
                use_sparse_prior = bool(self.u4_partial_pooling_enabled and n_rows <= 4)
                for ashift_25 in t25_modes:
                    if min((c[0] for c in candidates), default=float("inf")) <= (0.08 if not ashift_25 else 0.18):
                        continue
                    k_f_25 = 3 if ashift_25 else 2

                    def _res_sx0(v_arr: np.ndarray, _as: bool = ashift_25) -> np.ndarray:
                        sx0_v = float(v_arr[0])
                        if abs(sx0_v) < float(min_abs_sx[0]):
                            return np.full(n_rows + (1 if use_sparse_prior else 0), 1e3, dtype=float)
                        sx_try = ones_k.copy()
                        sx_try[0] = sx0_v
                        try:
                            g_v = eval_donor(x_cat * sx_try[None, :])
                            out_st = solve_out_affine(g_v, allow_shift=_as)
                            if out_st is None:
                                return np.full(n_rows + (1 if use_sparse_prior else 0), 1e3, dtype=float)
                            r_data = ((out_st[0] * g_v + out_st[1]) - y_cat) * l3_row_w
                            if use_sparse_prior:
                                return np.concatenate([r_data, np.array([(sx0_v - 1.0) / 0.35], dtype=float)])
                            return r_data
                        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                            return np.full(n_rows + (1 if use_sparse_prior else 0), 1e3, dtype=float)

                    starts_25 = [1.0, 0.85, float(np.clip(sx_mom[0], 0.35, 6.0))] if has_mom else [1.0, 0.85, 1.2]
                    lo_25, hi_25 = (0.35, 3.5) if use_sparse_prior else (max(0.15, float(min_abs_sx[0])), 15.0)
                    if not (math.isfinite(lo_25) and math.isfinite(hi_25) and lo_25 + 2e-3 < hi_25):
                        continue
                    seen_25: set[float] = set()
                    for s0_v in starts_25:
                        s0_c = float(np.clip(s0_v, lo_25 + 1e-3, hi_25 - 1e-3))
                        if round(s0_c, 6) in seen_25:
                            continue
                        seen_25.add(round(s0_c, 6))
                        opt25 = least_squares(_res_sx0, np.array([s0_c], dtype=float), bounds=([lo_25], [hi_25]), max_nfev=24, ftol=1e-6, xtol=1e-6, gtol=1e-6)
                        sx_opt25 = ones_k.copy()
                        sx_opt25[0] = float(opt25.x[0])
                        try:
                            g_opt25 = eval_donor(x_cat * sx_opt25[None, :])
                            out_opt25 = solve_out_affine(g_opt25, allow_shift=ashift_25)
                            if out_opt25 is not None:
                                try_record(sx_opt25, zeros_k, out_opt25[0], out_opt25[1], "affine_scale", k_f_25)
                                if candidates and candidates[-1][0] <= 0.35:
                                    break
                        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                            pass

        # Tier 3: Variable-projected input scale `s_x` + output scale/affine (`k_free = k + 1` or `k + 2 <= n_rows - 1`)
        skip_linear_search = (
            self.u4_empowered_mode and is_pure_linear_donor
            and min((c[0] for c in candidates), default=float("inf")) <= 0.30
        )
        if n_rows >= k + 2 and not skip_linear_search:
            if is_concept_src:
                shift_modes: tuple[bool, ...] = (False, True) if n_rows >= k + 3 else (False,)
            else:
                shift_modes = (n_rows >= k + 3,)
            for allow_out_shift in shift_modes:
                best_so_far = min((c[0] for c in candidates), default=float("inf"))
                gate_thresh = 0.08 if (is_concept_src and not allow_out_shift) else 0.30
                if best_so_far <= gate_thresh:
                    continue
                k_f_scale = k + (2 if allow_out_shift else 1)

                def _res_scale(sx_vec: np.ndarray, _ashift: bool = allow_out_shift) -> np.ndarray:
                    if np.any(np.abs(sx_vec) < min_abs_sx):
                        return np.full(n_rows, 1e3, dtype=float)
                    try:
                        g_v = eval_donor(x_cat * sx_vec[None, :])
                        out_st = solve_out_affine(g_v, allow_shift=_ashift)
                        if out_st is None:
                            return np.full(n_rows, 1e3, dtype=float)
                        return ((out_st[0] * g_v + out_st[1]) - y_cat) * l3_row_w
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        return np.full(n_rows, 1e3, dtype=float)

                starts_sx = (
                    ([sx_mom, ones_k] if has_mom else [ones_k, np.full(k, 0.5)])
                    if self.u4_empowered_mode
                    else [ones_k, sx_mom if has_mom else np.full(k, 2.0), np.full(k, 0.5)]
                )
                l3_lsq_kw = (
                    {"max_nfev": 28, "ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12}
                    if self.u4_empowered_mode
                    else {"max_nfev": 45}
                )
                seen_sx: set[tuple[float, ...]] = set()
                for s0 in starts_sx:
                    s0_clean = np.nan_to_num(s0, nan=1.0, posinf=25.0, neginf=-25.0)
                    s0_clip = np.clip(np.where(np.abs(s0_clean) < min_abs_sx, np.maximum(1.0, min_abs_sx), s0_clean), -25.0, 25.0)
                    key_sx = tuple(float(v) for v in s0_clip.tolist())
                    if key_sx in seen_sx:
                        continue
                    seen_sx.add(key_sx)
                    opt = least_squares(_res_scale, s0_clip, bounds=(-30.0, 30.0), **l3_lsq_kw)
                    if np.all(np.abs(opt.x) >= min_abs_sx):
                        try:
                            g_opt = eval_donor(x_cat * opt.x[None, :])
                            out_opt = solve_out_affine(g_opt, allow_shift=allow_out_shift)
                            if out_opt is not None:
                                if not check_sparse_concept or score_pred(out_opt[0] * g_opt + out_opt[1])[0] <= 0.65:
                                    try_record(opt.x, zeros_k, out_opt[0], out_opt[1], "affine_scale", k_f_scale)
                                    if self.u4_empowered_mode and candidates and candidates[-1][0] <= 0.35:
                                        break
                        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                            pass

        # Tier 4: Full input affine `(s_x, t_x)` + output scale/affine when `n_rows` leaves >= 1 strict DoF!
        best_so_far = min((c[0] for c in candidates), default=float("inf"))
        if best_so_far > 0.30 and n_rows >= 2 * k + 2:
            allow_ty_full = n_rows >= 2 * k + 3
            k_f_full = 2 * k + (2 if allow_ty_full else 1)

            def _res_full(theta: np.ndarray) -> np.ndarray:
                sx_v = theta[:k]
                tx_v = theta[k:]
                if np.any(np.abs(sx_v) < min_abs_sx):
                    return np.full(n_rows, 1e3, dtype=float)
                try:
                    g_v = eval_donor(x_cat * sx_v[None, :] + tx_v[None, :])
                    out_st = solve_out_affine(g_v, allow_shift=allow_ty_full)
                    if out_st is None:
                        return np.full(n_rows, 1e3, dtype=float)
                    return ((out_st[0] * g_v + out_st[1]) - y_cat) * l3_row_w
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                    return np.full(n_rows, 1e3, dtype=float)

            init_thetas = (
                [np.concatenate([sx_mom if has_mom else ones_k, tx_mom if has_mom else zeros_k])]
                if self.u4_empowered_mode
                else [
                    np.concatenate([sx_mom if has_mom else ones_k, tx_mom if has_mom else zeros_k]),
                    np.concatenate([ones_k, zeros_k]),
                ]
            )
            l4_lsq_kw = (
                {"max_nfev": 32, "ftol": 1e-6, "xtol": 1e-6, "gtol": 1e-6}
                if self.u4_empowered_mode
                else {"max_nfev": 55}
            )
            lo_b = np.concatenate([np.full(k, -30.0), np.full(k, -50.0)])
            hi_b = np.concatenate([np.full(k, 30.0), np.full(k, 50.0)])
            seen_th: set[tuple[float, ...]] = set()
            for th0 in init_thetas:
                th0_clean = np.nan_to_num(th0, nan=0.0, posinf=25.0, neginf=-25.0)
                th0_c = np.clip(th0_clean, lo_b + 1e-3, hi_b - 1e-3)
                th0_c[:k] = np.where(np.abs(th0_c[:k]) < min_abs_sx, np.maximum(1.0, min_abs_sx), th0_c[:k])
                th0_c = np.clip(th0_c, lo_b + 1e-3, hi_b - 1e-3)
                key_th = tuple(float(v) for v in th0_c.tolist())
                if key_th in seen_th:
                    continue
                seen_th.add(key_th)
                opt_f = least_squares(_res_full, th0_c, bounds=(lo_b, hi_b), **l4_lsq_kw)
                sx_opt, tx_opt = opt_f.x[:k], opt_f.x[k:]
                if np.all(np.abs(sx_opt) >= min_abs_sx):
                    try:
                        g_opt = eval_donor(x_cat * sx_opt[None, :] + tx_opt[None, :])
                        out_opt = solve_out_affine(g_opt, allow_shift=allow_ty_full)
                        if out_opt is not None:
                            try_record(sx_opt, tx_opt, out_opt[0], out_opt[1], "conjugate_transform", k_f_full, g_opt)
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        pass

        valid_pairs = [(idx_c, c) for idx_c, c in enumerate(candidates) if c[0] <= 1.0]
        if not valid_pairs:
            return None
        if use_nll_fit:
            k_pen = (
                max(4.5, 1.5 * math.log2(max(n_rows, 2)))
                if (self.u4_empowered_mode and is_concept_src)
                else 2.25
            )
            best_idx, best_cand = min(
                valid_pairs,
                key=lambda pair: cand_nll_bits[pair[0]] + k_pen * float(pair[1][4]),
            )
            _ = best_idx
            return best_cand
        valid_cands = [c for _, c in valid_pairs]
        # Parsimony selection: prefer `k_free == 0` when already comfortably inside tolerance (`<= 0.70`),
        # else lowest `k_free` within `<= 0.35`, else min `ratio + 0.04 * k_free`.
        valid_cands.sort(key=lambda item: (item[4], item[0]))
        zero_param_ok = next((c for c in valid_cands if c[4] == 0 and c[0] <= 0.70), None)
        if zero_param_ok is not None:
            return zero_param_ok
        best_parsimonious = next((c for c in valid_cands if c[0] <= 0.35), None)
        best_overall = min(valid_cands, key=lambda item: item[0] + 0.04 * item[4])
        if best_parsimonious is not None and best_parsimonious[0] <= 1.35 * max(best_overall[0], 1e-4):
            return best_parsimonious
        return best_overall

    def _propose_unify(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
        *,
        symbolic_only: bool = False,
        source_node_ids: tuple[str, ...] = (),
    ) -> list[CandidateProposal]:
        if "Unify" not in self.allowed_actions or obs.is_interventional or not obs.x_rows:
            return []

        aq_eid = f"{obs.evidence_id}_active_query"
        domain_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and (
                obl.epistemic_status in {"explained", "reinterpreted"}
                or (self.u4_empowered_mode and obl.evidence_id == aq_eid)
            )
        ]
        target_batches = [obl.observation for obl in domain_obls] + [obs]
        total_target_rows = sum(len(b.x_rows) for b in target_batches)
        local_terms, _ = _select_initial_linear_basis(obs)
        _, _, local_ratio = _fit_basis_across_batches(local_terms, target_batches)
        local_adequate = local_ratio <= 1.0
        n_target_feats = len(obs.feature_names)
        proposals: list[CandidateProposal] = []

        # 0. Targeted Wormhole Morphism Repair (`U1.2`): if `obs.domain` already has an active node bound by a
        # `GeneralizedWormhole` whose donor remains active, try re-fitting the morphism `(input_mapping, output_mapping)`
        # WITHOUT mutating the valid donor!
        for dom_nd in theory.active_nodes(obs.domain):
            b_wid = dom_nd.metadata.get("bound_wormhole_id")
            if b_wid is None or str(b_wid) not in theory.wormholes or initial_rmse <= obs.tolerance:
                continue
            wh_old = theory.wormholes[str(b_wid)]
            if wh_old.epistemic_status == "revoked" or wh_old.source_node_id not in theory.nodes:
                continue
            donor_nd = theory.nodes[wh_old.source_node_id]
            if donor_nd.epistemic_status != "active":
                continue
            sym_d = donor_nd.metadata.get("symbolic_mechanism")
            if sym_d is not None:
                m_d = sym_d if isinstance(sym_d, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_d)
                d_vars = _symbolic_input_roles(m_d)
            else:
                d_vars, _, _ = canonicalize_basis_skeleton(donor_nd.basis_terms)
            if not (1 <= len(d_vars) <= n_target_feats):
                continue
            r_names = [f"__r{idx}" for idx in range(len(d_vars))]
            best_rep: tuple[float, dict[str, Any], dict[str, Any], str, int, float] | None = None
            for perm in permutations(obs.feature_names, len(d_vars)):
                l3_fit = self._fit_l3_wormhole_morphism(theory, donor_nd, d_vars, r_names, perm, target_batches)
                if l3_fit is not None and (best_rep is None or l3_fit[0] + 0.03 * l3_fit[4] < best_rep[0] + 0.03 * best_rep[4]):
                    best_rep = l3_fit
            if best_rep is not None:
                _, rep_in, rep_out, rep_kind, rep_k_free, rep_rmse = best_rep
                if not math.isfinite(float(rep_rmse)) or float(rep_rmse) < 0.0:
                    continue
                donor_rows, donor_eids = self._donor_support_info(theory, donor_nd)
                rep_th = theory.clone()
                live_tgt = rep_th.nodes[dom_nd.node_id]
                live_tgt.feature_role_map = dict(rep_in["role_map"])
                live_tgt.metadata["wormhole_input_mapping"] = deepcopy(rep_in)
                live_tgt.metadata["wormhole_output_mapping"] = deepcopy(rep_out)
                live_tgt.metadata["wormhole_sync_donor"] = True
                live_tgt.version += 1
                est_rep_lip = estimate_node_lipschitz_bound(
                    live_tgt, np.asarray(obs.x_rows, dtype=float), obs.feature_names,
                    concept_registry=theory.active_concept_index(),
                )
                live_tgt.lipschitz_bound = est_rep_lip if (math.isfinite(est_rep_lip) and est_rep_lip > 0.0) else 1.0
                rep_th.upsert_node(live_tgt)
                repaired_wh = replace(
                    wh_old,
                    version=wh_old.version + 1,
                    source_node_version=rep_th.nodes[donor_nd.node_id].version,
                    target_node_version=live_tgt.version,
                    morphism_kind=rep_kind,
                    input_mapping=rep_in,
                    output_mapping=rep_out,
                    preservation_contract={
                        **wh_old.preservation_contract,
                        "hop_error_budget": float(rep_rmse),
                        "lipschitz_factor": max(1.0, live_tgt.lipschitz_bound),
                        "donor_support_rows": donor_rows,
                        "commutativity_error_bound": float(rep_rmse),
                    },
                    epistemic_status="validated",
                    source_evidence_ids=donor_eids,
                )
                rep_th.register_wormhole(repaired_wh)
                proposals.append(
                    CandidateProposal(
                        action="Unify",
                        candidate_theory=rep_th,
                        primary_node_id=live_tgt.node_id,
                        parent_node_ids=[donor_nd.node_id],
                        k_free_target=rep_k_free,
                        donor_support_rows=donor_rows,
                    )
                )

        if self.concept_instantiation_enabled and not symbolic_only:
            proposals.extend(self._propose_concept_instantiate(theory, obs, initial_rmse, source_node_ids=source_node_ids))
        if self.concept_evolution_enabled and not symbolic_only and not source_node_ids:
            proposals.extend(self._propose_concept_lift(theory, obs, initial_rmse, from_unify=True))

        shared_domains = {"*", "global"}
        transfer_layers = {"abstract_principle", "mid_mechanism"}
        if self.u4_empowered_mode:
            # Stage U4 (`U4-B`): retrieve over the ENTIRE living tree (local verified laws, scoped branches,
            # wormhole peers, and archived/limiting-case historical laws for Regime 3 re-emergence),
            # capped and deduplicated by canonical structural key so per-episode cost stays O(1) as stream grows!
            retrieved_items = theory.retrieve_executable_hypotheses(
                obs, include_archived=True, max_candidates=32, include_node_ids=source_node_ids,
            )
            seen_u4_nids: set[str] = set()
            seen_u4_sigs: set[str] = set()
            other_nodes = []
            for item in retrieved_items:
                nid = str(item.get("node_id", ""))
                if not nid or nid in seen_u4_nids or nid not in theory.nodes:
                    continue
                nd = theory.nodes[nid]
                if nd.layer_role == "concept":
                    continue
                if source_node_ids and nd.node_id not in source_node_ids:
                    continue
                if nd.domain == obs.domain and nd.epistemic_status == "active":
                    continue
                if obs.domain in nd.metadata.get("excluded_routing_domains", ()):
                    continue
                if nd.domain in shared_domains and obs.domain in (nd.metadata.get("domain_role_maps") or {}):
                    continue
                if not (nd.metadata.get("symbolic_mechanism") or nd.basis_terms or nd.metadata.get("bound_wormhole_id")):
                    continue
                if symbolic_only and not nd.metadata.get("symbolic_mechanism"):
                    continue
                sig_key = str(item.get("canonical_key") or "")
                if sig_key and not source_node_ids and sig_key in seen_u4_sigs:
                    continue
                if sig_key:
                    seen_u4_sigs.add(sig_key)
                seen_u4_nids.add(nid)
                other_nodes.append(nd)
                if not source_node_ids and len(other_nodes) >= 12:
                    break
        else:
            other_nodes = [
                nd
                for nd in theory.active_nodes()
                if nd.domain != obs.domain
                and nd.layer_role != "concept"
                and (not source_node_ids or nd.node_id in source_node_ids)
                and (
                    nd.layer_role in transfer_layers
                    or nd.layer_role == "scoped_branch" and (nd.scope_guard or nd.metadata.get("symbolic_mechanism"))
                )
                and (not nd.scope_guard or not theory._executable_parent_ids(nd))
                and (
                    not theory._executable_parent_ids(nd)
                    if nd.metadata.get("symbolic_mechanism")
                    else not symbolic_only and (nd.basis_terms or nd.metadata.get("bound_wormhole_id"))
                )
                and obs.domain not in nd.metadata.get("excluded_routing_domains", ())
                and (
                    nd.domain not in shared_domains
                    or obs.domain not in (nd.metadata.get("domain_role_maps") or {})
                )
            ]
        if not other_nodes:
            return proposals

        seen_skeletons: set[str] = set()

        # Prioritize richer nonlinear / multi-term source laws & validated wormhole relay nodes first
        ranked_sources = sorted(
            other_nodes,
            key=lambda nd: (
                1 if nd.layer_role == "abstract_principle" else 0,
                sum(t.count("*") + t.count("/") for t in nd.basis_terms),
                len(nd.basis_terms),
            ),
            reverse=True,
        )

        for src_nd in ranked_sources:
            extend_shared = src_nd.domain in shared_domains and not src_nd.scope_guard
            incoming_wh_ab: GeneralizedWormhole | None = None
            src_b_wid = src_nd.metadata.get("bound_wormhole_id")
            if src_b_wid is not None and str(src_b_wid) in theory.wormholes:
                cand_w_ab = theory.wormholes[str(src_b_wid)]
                if (
                    cand_w_ab.target_node_id == src_nd.node_id
                    and theory._effective_wormhole_status(cand_w_ab) == "validated"
                    and cand_w_ab.source_node_id in theory.nodes
                    and theory.nodes[cand_w_ab.source_node_id].domain != obs.domain
                ):
                    incoming_wh_ab = cand_w_ab
            if incoming_wh_ab is None:
                for cand_w_ab in theory.wormholes.values():
                    if (
                        cand_w_ab.target_node_id == src_nd.node_id
                        and theory._effective_wormhole_status(cand_w_ab) == "validated"
                        and cand_w_ab.source_node_id in theory.nodes
                        and theory.nodes[cand_w_ab.source_node_id].domain != obs.domain
                    ):
                        incoming_wh_ab = cand_w_ab
                        break

            symbolic = src_nd.metadata.get("symbolic_mechanism")
            transfer_mechanism = None
            is_sat, sat_has_intercept = False, False
            if symbolic:
                try:
                    transfer_mechanism = SymbolicMechanism.from_dict(symbolic)
                    src_vars = _symbolic_input_roles(transfer_mechanism)
                except (TypeError, ValueError, SyntaxError):
                    continue
            elif src_nd.basis_terms:
                src_vars, abstract_terms, skel_digest = canonicalize_basis_skeleton(src_nd.basis_terms)
            elif incoming_wh_ab is not None:
                src_vars = list((incoming_wh_ab.input_mapping.get("role_map") or {}).values())
                abstract_terms = []
                skel_digest = f"relay:{src_nd.node_id}"
            else:
                continue
            k = len(src_vars)
            if k == 0 or k > n_target_feats or k > 4:
                continue

            role_names = src_vars if extend_shared else [f"__r{idx}" for idx in range(k)]
            if transfer_mechanism is not None:
                if not extend_shared:
                    parameters = set(transfer_mechanism.linear_parameters) | set(transfer_mechanism.nonlinear_parameters)
                    role_names = [
                        f"__r{idx}" for idx in range(k + len(parameters)) if f"__r{idx}" not in parameters
                    ][:k]
                    parsed = ast.parse(transfer_mechanism.expression, mode="eval")
                    rewritten = _rewrite_ast_names(parsed, dict(zip(src_vars, role_names)))
                    transfer_mechanism = replace(transfer_mechanism, expression=ast.unparse(rewritten))
                transfer_terms = [transfer_mechanism.expression]
                skel_digest = canonical_json_hash({
                    "symbolic_expression": transfer_mechanism.expression,
                    "linear_parameters": transfer_mechanism.linear_parameters,
                    "nonlinear_parameters": transfer_mechanism.nonlinear_parameters,
                })
            else:
                transfer_terms = src_nd.basis_terms if extend_shared else abstract_terms
                if abstract_terms:
                    is_sat, sat_has_intercept = _is_rational_saturation_skeleton(abstract_terms)
            if incoming_wh_ab is None and not extend_shared and not src_nd.scope_guard and skel_digest in seen_skeletons:
                continue
            if incoming_wh_ab is None and not extend_shared and not src_nd.scope_guard and transfer_mechanism is None:
                seen_skeletons.add(skel_digest)

            best_transfer: tuple[float, dict[str, str], list[str], list[float], bool] | None = None
            best_l3_morphism: tuple[float, dict[str, Any], dict[str, Any], str, int, float] | None = None
            win_symbolic = None
            win_guard: list[dict[str, Any]] = []
            win_l3_guard: list[dict[str, Any]] = []
            source_binding = theory._effective_role_map(src_nd, src_nd.domain)

            for perm in permutations(obs.feature_names, k):
                role_map = dict(zip(role_names, perm))

                # Probe L3 affine/scale morphism (`U1.2` + `L4` chain intermediate nodes) BEFORE unscaled s=1 guard filter,
                # pulling `src_nd.scope_guard` back EXACTLY through the fitted affine input morphism `u = s * q + t`!
                if not extend_shared and (
                    self.epistemic_scoring_mode == "corroboration_aware"
                    or self.u4_empowered_mode
                    or incoming_wh_ab is not None
                ):
                    l3_cand = self._fit_l3_wormhole_morphism(theory, src_nd, src_vars, role_names, perm, target_batches)
                    if l3_cand is not None:
                        _, cand_in, _, _, _, _ = l3_cand
                        l3_guard: list[dict[str, Any]] = []
                        l3_guard_ok = True
                        if src_nd.scope_guard:
                            sc_map = cand_in.get("scales") or {}
                            sh_map = cand_in.get("shifts") or {}
                            donor_to_aff: dict[str, tuple[str, float, float]] = {}
                            for sv, rn, tf in zip(src_vars, role_names, perm):
                                s_val = float(sc_map.get(rn, sc_map.get(tf, 1.0)))
                                t_val = float(sh_map.get(rn, sh_map.get(tf, 0.0)))
                                donor_to_aff[sv] = (tf, s_val, t_val)
                                donor_to_aff[source_binding.get(sv, sv)] = (tf, s_val, t_val)
                            flip_ops = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}
                            try:
                                for rule in src_nd.scope_guard:
                                    f_raw = str(rule["field"]).strip()
                                    r_op = str(rule.get("op", ""))
                                    r_val = rule.get("value")
                                    if (
                                        f_raw in donor_to_aff
                                        and r_op in {">=", ">", "<=", "<"}
                                        and isinstance(r_val, (int, float))
                                        and not isinstance(r_val, bool)
                                    ):
                                        tf, s_v, t_v = donor_to_aff[f_raw]
                                        pulled_val = (float(r_val) - t_v) / s_v
                                        pulled_op = flip_ops[r_op] if s_v < 0.0 else r_op
                                        l3_guard.append({**rule, "field": tf, "op": pulled_op, "value": round(pulled_val, 9)})
                                    else:
                                        vars_in_f = extract_basis_variables([f_raw])
                                        if not set(vars_in_f) <= donor_to_aff.keys():
                                            raise ValueError("Guard contains unmapped donor variable")
                                        expr_sub = f_raw
                                        for dv in sorted(vars_in_f, key=len, reverse=True):
                                            tf, s_v, t_v = donor_to_aff[dv]
                                            expr_sub = ast.unparse(
                                                _rewrite_ast_names(ast.parse(expr_sub, mode="eval"), {dv: f"__aff_{dv}"})
                                            )
                                            expr_sub = expr_sub.replace(f"__aff_{dv}", f"({s_v} * {tf} + {t_v})")
                                        l3_guard.append({**rule, "field": expr_sub})
                                obs_rows_arr = np.asarray(obs.x_rows, dtype=float).reshape(-1, len(obs.feature_names))
                                if not np.all(evaluate_scope_guard_mask(l3_guard, obs.feature_names, obs_rows_arr)):
                                    l3_guard_ok = False
                            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                l3_guard_ok = False
                        if l3_guard_ok and (
                            best_l3_morphism is None
                            or l3_cand[0] + 0.03 * l3_cand[4] < best_l3_morphism[0] + 0.03 * best_l3_morphism[4]
                        ):
                            best_l3_morphism = l3_cand
                            win_l3_guard = l3_guard

                guard = []
                fit_batches = target_batches
                if src_nd.scope_guard:
                    donor_to_target = dict(zip(src_vars, perm))
                    donor_to_target.update({source_binding.get(role, role): target for role, target in zip(src_vars, perm)})
                    try:
                        for rule in src_nd.scope_guard:
                            field = rule["field"]
                            variables = extract_basis_variables([field])
                            if not set(variables) <= donor_to_target.keys():
                                raise ValueError("Guard contains an unmapped donor variable")
                            mapped = ast.unparse(_rewrite_ast_names(ast.parse(field, mode="eval"), donor_to_target))
                            guard.append({**rule, "field": mapped})
                        fit_batches = []
                        for batch in target_batches:
                            rows = np.asarray(batch.x_rows, dtype=float).reshape(-1, len(batch.feature_names))
                            mask = evaluate_scope_guard_mask(guard, batch.feature_names, rows)
                            if batch is obs and not np.all(mask):
                                raise ValueError("Transported guard excludes incoming observations")
                            selected = np.flatnonzero(mask)
                            if selected.size:
                                fit_batches.append(replace(
                                    batch,
                                    x_rows=tuple(batch.x_rows[i] for i in selected),
                                    y_values=tuple(batch.y_values[i] for i in selected),
                                ))
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        continue

                if transfer_mechanism is not None:
                    try:
                        ratio, fitted, is_universal = self._fit_symbolic_transfer(
                            transfer_mechanism,
                            role_map,
                            fit_batches,
                            extend_shared,
                            u4_partial_pooling=self.u4_partial_pooling_enabled,
                        )
                    except (ArithmeticError, KeyError, ValueError, SyntaxError):
                        continue
                    if best_transfer is None or ratio < best_transfer[0]:
                        best_transfer = (ratio, role_map, transfer_terms, [], is_universal)
                        win_symbolic = fitted
                        win_guard = guard
                    continue

                if not transfer_terms:
                    continue

                total_fit_rows = sum(len(batch.x_rows) for batch in fit_batches)
                # Check if exact universal weights from `src_nd` already satisfy target domain!
                try:
                    univ_ratios = []
                    for tb in fit_batches:
                        phi_tb = evaluate_basis_matrix(
                            transfer_terms,
                            tb.feature_names,
                            tb.x_rows,
                            feature_role_map=role_map,
                        )
                        with np.errstate(over="raise", invalid="raise"):
                            pred_tb = phi_tb @ np.asarray(src_nd.weights, dtype=float)
                            rmse_tb = float(np.sqrt(np.mean((np.asarray(tb.y_values, dtype=float) - pred_tb) ** 2)))
                        univ_ratios.append(rmse_tb / max(tb.tolerance, 1e-6))
                    max_univ_ratio = max(univ_ratios) if univ_ratios else float("inf")
                except (ArithmeticError, KeyError, ValueError, SyntaxError):
                    continue

                if extend_shared:
                    if best_transfer is None or max_univ_ratio < best_transfer[0]:
                        best_transfer = (max_univ_ratio, role_map, transfer_terms, list(src_nd.weights), True)
                    continue

                # Scale-covariant / family isomorphism: fit calibrated parameters on target domain using transferred skeleton
                if is_sat and k == 1:
                    ridge_inh = 1e-3 if total_fit_rows <= len(abstract_terms) else 1e-8
                    w_inh, _, mr_inh = _fit_basis_across_batches(
                        abstract_terms,
                        fit_batches,
                        feature_role_map=role_map,
                        ridge=ridge_inh,
                    )
                    mapped_col = np.concatenate([_observation_columns(b, (perm[0],))[:, 0] for b in fit_batches])
                    t_grid, w_grid, mr_grid = _fit_saturation_basis(
                        fit_batches,
                        "__r0",
                        use_abs=float(np.min(mapped_col)) < -1e-6,
                        leading_terms=("1",) if sat_has_intercept else (),
                        role_map=role_map,
                    )
                    if mr_inh <= 0.35 and mr_inh <= 1.25 * max(mr_grid, 1e-4):
                        t_cal, w_cal, mr_cal = abstract_terms, w_inh, mr_inh
                    else:
                        t_cal, w_cal, mr_cal = t_grid, w_grid, mr_grid
                else:
                    ridge_reg = 1e-3 if total_fit_rows <= len(abstract_terms) else 1e-8
                    w_cal, _, mr_cal = _fit_basis_across_batches(
                        abstract_terms,
                        fit_batches,
                        feature_role_map=role_map,
                        ridge=ridge_reg,
                    )
                    t_cal = abstract_terms

                univ_tol_cap = 0.70 if self.epistemic_scoring_mode == "corroboration_aware" else 0.35
                if max_univ_ratio <= univ_tol_cap and (
                    self.epistemic_scoring_mode == "corroboration_aware"
                    or max_univ_ratio <= 1.35 * max(mr_cal, 1e-4)
                ):
                    cand_tuple = (max_univ_ratio, role_map, abstract_terms, list(src_nd.weights), True)
                else:
                    cand_tuple = (mr_cal, role_map, t_cal, w_cal, False)

                if best_transfer is None or cand_tuple[0] < best_transfer[0]:
                    best_transfer = cand_tuple
                    win_guard = guard

            donor_rows, donor_eids = self._donor_support_info(theory, src_nd)
            has_legacy_win = best_transfer is not None and best_transfer[0] <= 1.0
            legacy_k_free = (
                0
                if (best_transfer is not None and best_transfer[4])
                else len((best_transfer[3] if best_transfer is not None else ()) or role_names)
            )
            use_l3_wormhole = False
            if best_l3_morphism is not None and (
                not has_legacy_win
                or incoming_wh_ab is not None
                or (
                    self.epistemic_scoring_mode == "corroboration_aware"
                    and best_l3_morphism[4] < legacy_k_free
                    and best_l3_morphism[0] <= 1.15 * max(best_transfer[0], 0.15)
                )
            ):
                use_l3_wormhole = True

            if not has_legacy_win and not use_l3_wormhole:
                continue

            if use_l3_wormhole and best_l3_morphism is not None:
                l3_mr, l3_in, l3_out, l3_kind, l3_k_free, l3_rmse = best_l3_morphism
                cand_th = theory.clone()
                demoted_target_nodes: list[TheoryNode] = []
                for old_t in ([] if win_l3_guard else cand_th.active_nodes(obs.domain)):
                    old_t.epistemic_status = "limiting_case"
                    old_t.version += 1
                    cand_th.upsert_node(old_t)
                    demoted_target_nodes.append(theory.nodes[old_t.node_id])

                target_id = self._next_node_id(theory, f"unify_{obs.domain}")
                for dt in demoted_target_nodes:
                    cand_th.nodes[dt.node_id].limiting_case_of = target_id
                    cand_th.upsert_node(cand_th.nodes[dt.node_id])

                # Determine underlying donor node (`node_A` if 2-hop chain `A -> B -> C`, else `src_nd`).
                # Demoting active target-domain nodes above may transitively revoke an upstream wormhole leg.
                live_incoming_wh_ab = (
                    incoming_wh_ab
                    if (
                        incoming_wh_ab is not None
                        and incoming_wh_ab.wormhole_id in cand_th.wormholes
                        and cand_th._effective_wormhole_status(cand_th.wormholes[incoming_wh_ab.wormhole_id]) != "revoked"
                        and incoming_wh_ab.source_node_id in cand_th.nodes
                        and incoming_wh_ab.source_node_id != target_id
                    )
                    else None
                )
                root_donor = cand_th.nodes[live_incoming_wh_ab.source_node_id] if live_incoming_wh_ab is not None else cand_th.nodes[src_nd.node_id]
                root_sym = root_donor.metadata.get("symbolic_mechanism")
                root_terms: list[str] = []
                root_weights: list[float] = []
                if root_sym is None and root_donor.basis_terms:
                    _, root_terms, _ = canonicalize_basis_skeleton(root_donor.basis_terms)
                    root_weights = list(root_donor.weights)
                elif root_sym is not None:
                    m_rt = root_sym if isinstance(root_sym, SymbolicMechanism) else SymbolicMechanism.from_dict(root_sym)
                    rt_vars = _symbolic_input_roles(m_rt)
                    rt_roles = [f"__r{idx}" for idx in range(len(rt_vars))]
                    root_terms = [ast.unparse(_rewrite_ast_names(ast.parse(m_rt.expression, mode="eval"), dict(zip(rt_vars, rt_roles))))]

                wid_bc = f"wh:{src_nd.node_id}->{target_id}"
                target_node = TheoryNode(
                    node_id=target_id,
                    domain=obs.domain,
                    layer_role="scoped_branch" if win_l3_guard else "mid_mechanism",
                    claim=f"GeneralizedWormhole ({l3_kind}) from {src_nd.node_id} to {obs.domain}",
                    basis_terms=root_terms,
                    weights=root_weights,
                    feature_role_map=dict(l3_in["role_map"]),
                    scope_guard=win_l3_guard,
                    causal_parents=list(l3_in["role_map"].values()),
                    parent_node_ids=[],
                    wormhole_peer_ids=[src_nd.node_id],
                    version=1,
                    epistemic_status="active",
                    metadata={
                        "tolerance": obs.tolerance,
                        "created_step": obs.step_index,
                        "wormhole_skeleton_digest": skel_digest,
                        "wormhole_input_mapping": deepcopy(l3_in),
                        "wormhole_output_mapping": deepcopy(l3_out),
                        "bound_wormhole_id": wid_bc,
                        "wormhole_sync_donor": True,
                        **({"require_scope_match": True} if win_l3_guard else {}),
                    },
                )
                if root_sym is not None:
                    m_rt = root_sym if isinstance(root_sym, SymbolicMechanism) else SymbolicMechanism.from_dict(root_sym)
                    rt_vars = _symbolic_input_roles(m_rt)
                    rt_roles = [f"__r{idx}" for idx in range(len(rt_vars))]
                    rew_sym = replace(
                        m_rt,
                        expression=ast.unparse(_rewrite_ast_names(ast.parse(m_rt.expression, mode="eval"), dict(zip(rt_vars, rt_roles)))),
                    )
                    target_node.metadata["symbolic_mechanism"] = rew_sym.to_dict()

                cand_th.upsert_node(target_node)
                wh_bc = GeneralizedWormhole(
                    wormhole_id=wid_bc,
                    version=1,
                    source_node_id=src_nd.node_id,
                    source_node_version=cand_th.nodes[src_nd.node_id].version,
                    target_node_id=target_id,
                    target_node_version=target_node.version,
                    morphism_kind=l3_kind,
                    input_mapping=l3_in,
                    output_mapping=l3_out,
                    applicability_guard=win_l3_guard,
                    preservation_contract={
                        "hop_error_budget": float(l3_rmse),
                        "lipschitz_factor": 1.0,
                        "donor_support_rows": donor_rows,
                        "commutativity_error_bound": float(l3_rmse),
                    },
                    permission_tier="local_solver_guidance",
                    epistemic_status="validated",
                    source_evidence_ids=donor_eids,
                )
                cand_th.register_wormhole(wh_bc)

                can_compose_l3 = (
                    live_incoming_wh_ab is not None
                    and live_incoming_wh_ab.wormhole_id in cand_th.wormholes
                    and wid_bc in cand_th.wormholes
                    and cand_th._effective_wormhole_status(cand_th.wormholes[live_incoming_wh_ab.wormhole_id]) != "revoked"
                    and cand_th._effective_wormhole_status(cand_th.wormholes[wid_bc]) != "revoked"
                    and cand_th.wormholes[live_incoming_wh_ab.wormhole_id].target_node_id == cand_th.wormholes[wid_bc].source_node_id
                    and cand_th.wormholes[live_incoming_wh_ab.wormhole_id].source_node_id != cand_th.wormholes[wid_bc].target_node_id
                )
                if can_compose_l3:
                    assert live_incoming_wh_ab is not None
                    # L4 2-hop composition `A -> B -> C` with non-transitive Lipschitz error amplification!
                    lip_c = estimate_node_lipschitz_bound(target_node, np.asarray(obs.x_rows, dtype=float), obs.feature_names)
                    if not math.isfinite(lip_c) or lip_c <= 0.0:
                        lip_c = 1.0
                    wh_bc_updated = replace(
                        wh_bc,
                        preservation_contract={**wh_bc.preservation_contract, "lipschitz_factor": max(1.0, lip_c)},
                    )
                    cand_th.register_wormhole(wh_bc_updated)
                    if (
                        cand_th._effective_wormhole_status(cand_th.wormholes[live_incoming_wh_ab.wormhole_id]) != "revoked"
                        and cand_th._effective_wormhole_status(cand_th.wormholes[wid_bc]) != "revoked"
                    ):
                        wh_ac = cand_th.compose_wormhole_chain_edge(
                            live_incoming_wh_ab.wormhole_id,
                            wid_bc,
                            target_tolerance=obs.tolerance,
                            new_wormhole_id=f"wh_chain:{live_incoming_wh_ab.source_node_id}->{src_nd.node_id}->{target_id}",
                        )
                        target_node.feature_role_map = dict(wh_ac.input_mapping["role_map"])
                        target_node.metadata["wormhole_input_mapping"] = deepcopy(wh_ac.input_mapping)
                        target_node.metadata["wormhole_output_mapping"] = deepcopy(wh_ac.output_mapping)
                        target_node.metadata["bound_wormhole_id"] = wh_ac.wormhole_id
                        target_node.lipschitz_bound = max(1.0, float(wh_ac.preservation_contract["lipschitz_factor"]))
                        cand_th.upsert_node(target_node)
                else:
                    lip_t = estimate_node_lipschitz_bound(target_node, np.asarray(obs.x_rows, dtype=float), obs.feature_names)
                    if math.isfinite(lip_t) and lip_t > 0.0:
                        target_node.lipschitz_bound = lip_t
                        cand_th.upsert_node(target_node)
                        cand_th.register_wormhole(
                            replace(
                                cand_th.wormholes[wid_bc],
                                target_node_version=target_node.version,
                                preservation_contract={
                                    **wh_bc.preservation_contract,
                                    "lipschitz_factor": max(1.0, lip_t),
                                },
                            )
                        )

                proposals.append(
                    CandidateProposal(
                        action="Unify",
                        candidate_theory=cand_th,
                        primary_node_id=target_id,
                        parent_node_ids=[src_nd.node_id, *[d.node_id for d in demoted_target_nodes]],
                        k_free_target=l3_k_free,
                        donor_support_rows=donor_rows,
                    )
                )
                continue

            assert best_transfer is not None
            _, win_role_map, win_terms, win_weights, is_universal = best_transfer
            extend_shared = extend_shared and is_universal
            promote_shared = not extend_shared and not win_guard and is_universal and self.arm == "FullHegel"
            if (
                win_symbolic is None
                and not extend_shared
                and local_adequate
                and (self.epistemic_scoring_mode == "legacy_mdl" or total_target_rows > n_target_feats + 4)
                and set(win_role_map.values()) != set(extract_basis_variables(local_terms))
            ):
                continue
            cand_th = theory.clone()
            demoted_target_nodes = []
            for old_t in ([] if win_guard else cand_th.active_nodes(obs.domain)):
                old_t.epistemic_status = "limiting_case"
                old_t.version += 1
                cand_th.upsert_node(old_t)
                demoted_target_nodes.append(theory.nodes[old_t.node_id])

            unify_k_free = 0 if is_universal else (
                len([name for name, bounds in win_symbolic.parameter_constraints.items() if bounds[0] != bounds[1]])
                + len([name for name in (*win_symbolic.linear_parameters, *win_symbolic.nonlinear_parameters) if name not in win_symbolic.parameter_constraints])
                if win_symbolic is not None
                else len(win_weights)
            )

            if extend_shared:
                primary_node = cand_th.nodes[src_nd.node_id]
                primary_id = primary_node.node_id
                primary_node.metadata["domain_role_maps"] = {
                    **(primary_node.metadata.get("domain_role_maps") or {}),
                    obs.domain: win_role_map,
                }
                primary_node.version += 1
                for dt in demoted_target_nodes:
                    if dt.node_id not in primary_node.child_node_ids:
                        primary_node.child_node_ids.append(dt.node_id)
                    cand_th.nodes[dt.node_id].limiting_case_of = primary_id
                    cand_th.upsert_node(cand_th.nodes[dt.node_id])
                cand_th.upsert_node(primary_node)
                unify_k_free = 0
            elif promote_shared:
                src_role_map = {f"__r{idx}": src_nd.feature_role_map.get(vname, vname)
                                for idx, vname in enumerate(src_vars)}
                if win_symbolic is not None:
                    src_role_map = dict(zip(role_names, (source_binding.get(role, role) for role in src_vars)))
                abs_id = self._next_node_id(theory, "unified_principle")
                src_live = cand_th.nodes[src_nd.node_id]
                src_live.epistemic_status = "limiting_case"
                src_live.limiting_case_of = abs_id
                src_live.version += 1
                cand_th.upsert_node(src_live)
                for dt in demoted_target_nodes:
                    cand_th.nodes[dt.node_id].limiting_case_of = abs_id
                    cand_th.upsert_node(cand_th.nodes[dt.node_id])

                abs_node = TheoryNode(
                    node_id=abs_id,
                    domain="*",
                    layer_role="abstract_principle",
                    claim=f"Cross-domain unified principle ({src_nd.domain} <-> {obs.domain}): {' + '.join(win_terms)}",
                    basis_terms=win_terms,
                    weights=win_weights,
                    scope_guard=[],
                    causal_parents=list(win_role_map.keys()),
                    child_node_ids=[src_nd.node_id, *[d.node_id for d in demoted_target_nodes]],
                    version=1,
                    epistemic_status="active",
                    metadata={
                        "tolerance": obs.tolerance,
                        "created_step": obs.step_index,
                        "domain_role_maps": {
                            src_nd.domain: src_role_map,
                            obs.domain: win_role_map,
                        },
                    },
                )
                if win_symbolic is not None:
                    abs_node.metadata["symbolic_mechanism"] = win_symbolic.to_dict()
                est_abs_lip = estimate_node_lipschitz_bound(
                    abs_node,
                    np.asarray(obs.x_rows, dtype=float),
                    obs.feature_names,
                    role_map=win_role_map,
                    concept_registry=theory.active_concept_index(),
                )
                abs_node.lipschitz_bound = est_abs_lip if (math.isfinite(est_abs_lip) and est_abs_lip > 0.0) else 1.0
                cand_th.upsert_node(abs_node)
                cand_th.register_wormhole(
                    GeneralizedWormhole(
                        wormhole_id=f"wh:{src_nd.node_id}->{abs_id}:{obs.domain}",
                        version=1,
                        source_node_id=src_nd.node_id,
                        source_node_version=cand_th.nodes[src_nd.node_id].version,
                        target_node_id=abs_id,
                        target_node_version=abs_node.version,
                        morphism_kind="role_permutation",
                        input_mapping={"role_map": dict(win_role_map), "scales": {}, "shifts": {}},
                        output_mapping={"scale": 1.0, "shift": 0.0},
                        preservation_contract={
                            "hop_error_budget": float(best_transfer[0] * obs.tolerance),
                            "lipschitz_factor": max(1.0, abs_node.lipschitz_bound),
                            "donor_support_rows": donor_rows,
                            "commutativity_error_bound": float(best_transfer[0] * obs.tolerance),
                        },
                        permission_tier="local_solver_guidance",
                        epistemic_status="validated",
                        source_evidence_ids=donor_eids,
                    ),
                    sync_forest=False,
                    sync_peer_lists=False,
                )
                primary_id = abs_id
                primary_node = abs_node
                parents_for_cert = [theory.nodes[src_nd.node_id], *demoted_target_nodes]
                unify_k_free = 0
            else:
                target_id = self._next_node_id(theory, f"unify_{obs.domain}")
                for dt in demoted_target_nodes:
                    cand_th.nodes[dt.node_id].limiting_case_of = target_id
                    cand_th.upsert_node(cand_th.nodes[dt.node_id])

                wid_leg = f"wh:{src_nd.node_id}<->{target_id}"
                target_node = TheoryNode(
                    node_id=target_id,
                    domain=obs.domain,
                    layer_role="scoped_branch" if win_guard else "mid_mechanism",
                    claim=f"Wormhole-unified mechanism from {src_nd.node_id}: {' + '.join(win_terms)}",
                    basis_terms=win_terms,
                    weights=win_weights,
                    feature_role_map=win_role_map,
                    scope_guard=win_guard,
                    causal_parents=list(win_role_map.values()) if win_symbolic is not None else [
                        win_role_map.get(v, v) for v in extract_basis_variables(win_terms)
                    ],
                    parent_node_ids=[],
                    wormhole_peer_ids=[src_nd.node_id],
                    version=1,
                    epistemic_status="active",
                    metadata={
                        "tolerance": obs.tolerance,
                        "created_step": obs.step_index,
                        "wormhole_skeleton_digest": skel_digest,
                        "bound_wormhole_id": wid_leg,
                        **({"require_scope_match": True} if win_guard else {}),
                    },
                )
                if win_symbolic is not None:
                    target_node.metadata.update(
                        symbolic_mechanism=win_symbolic.to_dict(), transferred_from=src_nd.node_id,
                    )
                est_tgt_lip = estimate_node_lipschitz_bound(
                    target_node,
                    np.asarray(obs.x_rows, dtype=float),
                    obs.feature_names,
                    concept_registry=theory.active_concept_index(),
                )
                target_node.lipschitz_bound = est_tgt_lip if (math.isfinite(est_tgt_lip) and est_tgt_lip > 0.0) else 1.0
                cand_th.upsert_node(target_node)

                if src_nd.node_id in cand_th.nodes:
                    if target_id not in cand_th.nodes[src_nd.node_id].wormhole_peer_ids:
                        cand_th.nodes[src_nd.node_id].wormhole_peer_ids.append(target_id)
                        cand_th.upsert_node(cand_th.nodes[src_nd.node_id], sync_forest=False)
                    cand_th.add_wormhole_link(
                        src_nd.node_id,
                        target_id,
                        role_map=win_role_map,
                        hop_error_budget=obs.tolerance,
                        lipschitz_factor=max(1.0, target_node.lipschitz_bound),
                        wormhole_id=wid_leg,
                    )
                    cand_th.register_wormhole(
                        GeneralizedWormhole(
                            wormhole_id=wid_leg,
                            version=1,
                            source_node_id=src_nd.node_id,
                            source_node_version=cand_th.nodes[src_nd.node_id].version,
                            target_node_id=target_id,
                            target_node_version=target_node.version,
                            morphism_kind="role_permutation" if is_universal else "affine_scale",
                            input_mapping={"role_map": dict(win_role_map), "scales": {}, "shifts": {}},
                            output_mapping={"scale": 1.0, "shift": 0.0},
                            applicability_guard=win_guard,
                            preservation_contract={
                                "hop_error_budget": float(best_transfer[0] * obs.tolerance),
                                "lipschitz_factor": max(1.0, target_node.lipschitz_bound),
                                "donor_support_rows": donor_rows,
                                "commutativity_error_bound": float(best_transfer[0] * obs.tolerance),
                            },
                            permission_tier="local_solver_guidance",
                            epistemic_status="validated",
                            source_evidence_ids=donor_eids,
                        ),
                        sync_forest=False,
                    )
                    if (
                        incoming_wh_ab is not None
                        and incoming_wh_ab.wormhole_id in cand_th.wormholes
                        and wid_leg in cand_th.wormholes
                        and cand_th._effective_wormhole_status(cand_th.wormholes[incoming_wh_ab.wormhole_id]) != "revoked"
                        and cand_th._effective_wormhole_status(cand_th.wormholes[wid_leg]) != "revoked"
                        and cand_th.wormholes[incoming_wh_ab.wormhole_id].target_node_id == cand_th.wormholes[wid_leg].source_node_id
                        and cand_th.wormholes[incoming_wh_ab.wormhole_id].source_node_id != cand_th.wormholes[wid_leg].target_node_id
                    ):
                        cand_th.compose_wormhole_chain_edge(
                            incoming_wh_ab.wormhole_id,
                            wid_leg,
                            target_tolerance=obs.tolerance,
                            new_wormhole_id=f"wh_chain:{incoming_wh_ab.source_node_id}->{src_nd.node_id}->{target_id}",
                        )
                primary_id = target_id
                primary_node = target_node

            cert = None
            if promote_shared:
                cert = build_conservative_extension_certificate(
                    action="Unify",
                    prior_theory=theory,
                    candidate_theory=cand_th,
                    candidate_node=primary_node,
                    parent_nodes=parents_for_cert,
                    domain_obligations=list(theory.obligations.values()),
                    new_obs=obs,
                    initial_new_rmse=initial_rmse,
                )
                if _promotion_declined(theory, obs, cert):
                    continue

            if win_symbolic is not None and not extend_shared and not win_guard:
                seen_skeletons.add(skel_digest)
            proposals.append(
                CandidateProposal(
                    action="Unify",
                    candidate_theory=cand_th,
                    primary_node_id=primary_id,
                    parent_node_ids=[src_nd.node_id, *[d.node_id for d in demoted_target_nodes]],
                    certificate=cert,
                    k_free_target=unify_k_free,
                    donor_support_rows=donor_rows,
                )
            )
        return proposals

    # ------------------------------------------------------------------
    # Stage U2 (`U2.1` & `U2.2`): Wormhole <-> Concept Duality, Cascade & InventOperator
    # ------------------------------------------------------------------

    @staticmethod
    def _next_concept_id(theory: GlobalTheoryState) -> str:
        existing = set(theory.all_concept_contracts().keys())
        idx = 1
        while True:
            cid = f"c_{idx:02d}"
            if cid not in existing and f"concept:{cid}" not in theory.nodes:
                return cid
            idx += 1

    @staticmethod
    def _canonicalize_node_to_concept_spec(
        node: TheoryNode,
        *,
        allow_linear: bool = False,
    ) -> tuple[
        tuple[str, ...],
        tuple[str, ...],
        str,
        tuple[str, ...],
        dict[str, float],
        dict[str, tuple[float | None, float | None]],
        float,
        float,
    ] | None:
        """Factor a domain `TheoryNode` into `(src_vars, input_roles, body_ir, p_names, p_vals, p_bounds, out_scale, out_shift)`."""
        if node.layer_role == "concept" or extract_node_called_concepts(node):
            return None

        sym_raw = node.metadata.get("symbolic_mechanism")
        if sym_raw is not None:
            try:
                mech = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
                s_vars = tuple(_symbolic_input_roles(mech))
                if not s_vars or len(s_vars) > 4:
                    return None
                in_roles = tuple(f"__a{i}" for i in range(len(s_vars)))
                all_p = (*mech.linear_parameters, *mech.nonlinear_parameters)
                p_names = tuple(f"p{i}" for i in range(len(all_p)))
                rename_map = {**dict(zip(s_vars, in_roles)), **dict(zip(all_p, p_names))}
                rew_body = ast.unparse(_rewrite_ast_names(ast.parse(mech.expression, mode="eval"), rename_map))
                if not allow_linear and len(s_vars) == 1 and all(
                    not isinstance(sub, (ast.Div, ast.Pow, ast.Call))
                    for sub in ast.walk(ast.parse(rew_body, mode="eval"))
                ):
                    return None
                p_vals = {p_names[i]: float(mech.parameter_values[all_p[i]]) for i in range(len(all_p))}
                p_bounds: dict[str, tuple[float | None, float | None]] = {}
                for i in range(len(all_p)):
                    pn = p_names[i]
                    fv = p_vals[pn]
                    if not math.isfinite(fv):
                        return None
                    lo_b, hi_b = mech.parameter_constraints.get(all_p[i], (-200.0, 200.0))
                    if (lo_b is not None and fv < float(lo_b) - 1e-12) or (hi_b is not None and fv > float(hi_b) + 1e-12):
                        return None
                    p_bounds[pn] = (lo_b, hi_b)
                return s_vars, in_roles, rew_body, p_names, p_vals, p_bounds, 1.0, 0.0
            except (TypeError, ValueError, SyntaxError, KeyError):
                return None

        if not node.basis_terms or len(node.basis_terms) != len(node.weights):
            return None
        out_shift = 0.0
        non_const_terms: list[str] = []
        non_const_weights: list[float] = []
        for t, w in zip(node.basis_terms, node.weights):
            if t.strip() == "1":
                out_shift += float(w)
            else:
                non_const_terms.append(t.strip())
                non_const_weights.append(float(w))
        if not non_const_terms:
            return None

        s_vars_list = extract_basis_variables(non_const_terms)
        if not s_vars_list or len(s_vars_list) > 4:
            return None
        if not allow_linear and all(t in s_vars_list for t in non_const_terms):
            return None
        if allow_linear and len(non_const_terms) == 1 and non_const_terms[0] in s_vars_list:
            # Parameterized affine concept `p0 * __a0 + p1` (`U24-G5` B1 — never bare identity `C(x)=x`!)
            w_lin = float(non_const_weights[0])
            if not math.isfinite(w_lin) or abs(w_lin) < 1e-9 or abs(w_lin) > 200.0:
                return None
            if abs(out_shift) > 1e-9:
                if not math.isfinite(out_shift) or abs(out_shift) > 200.0:
                    return None
                return (
                    tuple(s_vars_list),
                    ("__a0",),
                    "(p0 * __a0 + p1)",
                    ("p0", "p1"),
                    {"p0": w_lin, "p1": float(out_shift)},
                    {"p0": (-200.0, 200.0), "p1": (-200.0, 200.0)},
                    1.0,
                    0.0,
                )
            return (
                tuple(s_vars_list),
                ("__a0",),
                "(p0 * __a0)",
                ("p0",),
                {"p0": w_lin},
                {"p0": (-200.0, 200.0)},
                1.0,
                0.0,
            )

        s_vars = tuple(s_vars_list)
        in_roles = tuple(f"__a{i}" for i in range(len(s_vars)))
        var_to_a = dict(zip(s_vars, in_roles))

        # Check rational saturation `[v / (1.0 + rate * v)]`
        is_sat, _ = _is_rational_saturation_skeleton(non_const_terms)
        if is_sat and len(non_const_terms) == 1 and len(s_vars) == 1:
            w0 = non_const_weights[0]
            if abs(w0) < 1e-9:
                return None
            parsed = ast.parse(non_const_terms[0], mode="eval").body
            if isinstance(parsed, ast.BinOp) and isinstance(parsed.op, ast.Div) and isinstance(parsed.right, ast.BinOp):
                # Extract `rate` from `1.0 + rate * v` or `1.0 + rate * abs(v)`
                rate_val: float | None = None
                uses_abs = "abs(" in non_const_terms[0]
                for add_part in (parsed.right.left, parsed.right.right):
                    if isinstance(add_part, ast.BinOp) and isinstance(add_part.op, ast.Mult):
                        if isinstance(add_part.left, ast.Constant) and isinstance(add_part.left.value, (int, float)):
                            rate_val = float(add_part.left.value)
                        elif isinstance(add_part.right, ast.Constant) and isinstance(add_part.right.value, (int, float)):
                            rate_val = float(add_part.right.value)
                if rate_val is not None and math.isfinite(rate_val) and 1e-4 <= rate_val <= 200.0:
                    denom_sym = "abs(__a0)" if uses_abs else "__a0"
                    body_ir = f"(__a0 / (1.0 + p0 * {denom_sym}))"
                    return (
                        s_vars,
                        in_roles,
                        body_ir,
                        ("p0",),
                        {"p0": float(rate_val)},
                        {"p0": (1e-4, 200.0)},
                        float(w0),
                        float(out_shift),
                    )

        abs_terms = [ast.unparse(_rewrite_ast_names(ast.parse(t, mode="eval"), var_to_a)) for t in non_const_terms]
        out_scale = float(non_const_weights[0])
        if abs(out_scale) < 1e-9:
            return None
        if len(abs_terms) == 1:
            return s_vars, in_roles, f"({abs_terms[0]})", (), {}, {}, out_scale, float(out_shift)

        p_names_list: list[str] = []
        p_vals_dict: dict[str, float] = {}
        p_bounds_dict: dict[str, tuple[float | None, float | None]] = {}
        tail_parts: list[str] = []
        for idx, (t_sub, w_sub) in enumerate(zip(abs_terms[1:], non_const_weights[1:])):
            pname = f"p{idx}"
            ratio_w = float(w_sub) / out_scale
            if not math.isfinite(ratio_w) or abs(ratio_w) > 190.0:
                return None
            p_names_list.append(pname)
            p_vals_dict[pname] = ratio_w
            p_bounds_dict[pname] = (-200.0, 200.0)
            tail_parts.append(f"{pname} * ({t_sub})")
        body_ir = f"({abs_terms[0]}) + " + " + ".join(tail_parts)
        return (
            s_vars,
            in_roles,
            body_ir,
            tuple(p_names_list),
            p_vals_dict,
            p_bounds_dict,
            out_scale,
            float(out_shift),
        )

    @staticmethod
    def _bind_domain_node_to_concept(
        cand_th: GlobalTheoryState,
        *,
        contract: ConceptContract,
        target_id: str,
        domain: str,
        in_map: dict[str, Any],
        out_map: dict[str, Any],
        morphism_kind: str,
        hop_rmse: float,
        tolerance: float,
        step_index: int,
        donor_rows: int,
        source_evidence_ids: list[str],
        scope_guard: list[dict[str, Any]] | None = None,
        wormhole_id: str | None = None,
        version: int = 1,
        x_ref: np.ndarray | None = None,
        feature_names: tuple[str, ...] = (),
        parent_node_ids: list[str] | None = None,
        child_node_ids: list[str] | None = None,
    ) -> tuple[TheoryNode, GeneralizedWormhole]:
        """Bind `target_id` in `domain` to `concept:{contract.concept_id}` via `GeneralizedWormhole`."""
        c_nid = cand_th.concept_node_id_map()[contract.concept_id]
        k = len(contract.input_roles)
        canon_roles = [f"__r{i}" for i in range(k)]
        call_term = f"{contract.concept_id}(" + ", ".join(canon_roles) + ")"
        wid = wormhole_id or f"wh:{c_nid}->{target_id}"
        trans_cids = cand_th._transitive_called_concepts((contract.concept_id,))
        live_c = cand_th.all_concept_contracts()
        bcv = {cid: live_c[cid].version for cid in trans_cids if cid in live_c}
        guard_list = list(scope_guard or [])
        rmap_raw = in_map.get("role_map") or {}
        canon_rmap = {
            canon_roles[i]: str(rmap_raw.get(canon_roles[i], rmap_raw.get(contract.input_roles[i], "")))
            for i in range(k)
        }
        norm_in_map = {
            "role_map": canon_rmap,
            "scales": {
                canon_roles[i]: float((in_map.get("scales") or {}).get(canon_roles[i], (in_map.get("scales") or {}).get(contract.input_roles[i], 1.0)))
                for i in range(k)
                if abs(float((in_map.get("scales") or {}).get(canon_roles[i], (in_map.get("scales") or {}).get(contract.input_roles[i], 1.0))) - 1.0) > 1e-9
            },
            "shifts": {
                canon_roles[i]: float((in_map.get("shifts") or {}).get(canon_roles[i], (in_map.get("shifts") or {}).get(contract.input_roles[i], 0.0)))
                for i in range(k)
                if abs(float((in_map.get("shifts") or {}).get(canon_roles[i], (in_map.get("shifts") or {}).get(contract.input_roles[i], 0.0)))) > 1e-9
            },
        }
        target_node = TheoryNode(
            node_id=target_id,
            domain=domain,
            layer_role="scoped_branch" if guard_list else "mid_mechanism",
            claim=f"Concept instantiation {contract.concept_id}@v{contract.version} in {domain} via {morphism_kind}",
            basis_terms=[call_term],
            weights=[1.0],
            feature_role_map=dict(canon_rmap),
            scope_guard=guard_list,
            causal_parents=list(canon_rmap.values()),
            parent_node_ids=list(parent_node_ids or []),
            child_node_ids=list(child_node_ids or []),
            wormhole_peer_ids=[c_nid],
            version=version,
            epistemic_status="active",
            metadata={
                "tolerance": float(tolerance),
                "created_step": int(step_index),
                "bound_wormhole_id": wid,
                "wormhole_sync_donor": True,
                "wormhole_input_mapping": deepcopy(norm_in_map),
                "wormhole_output_mapping": deepcopy(out_map),
                "bound_concept_versions": bcv,
                **({"require_scope_match": True} if guard_list else {}),
            },
        )
        cand_th.upsert_node(target_node)
        lip_val = 1.0
        if x_ref is not None and feature_names:
            est_lip = estimate_node_lipschitz_bound(
                target_node, x_ref, feature_names, concept_registry=live_c
            )
            if math.isfinite(est_lip) and est_lip > 0.0:
                lip_val = est_lip
                target_node.lipschitz_bound = lip_val
                cand_th.upsert_node(target_node)
        wh = GeneralizedWormhole(
            wormhole_id=wid,
            version=1,
            source_node_id=c_nid,
            source_node_version=cand_th.nodes[c_nid].version,
            target_node_id=target_id,
            target_node_version=target_node.version,
            morphism_kind=morphism_kind,
            input_mapping=norm_in_map,
            output_mapping=dict(out_map),
            applicability_guard=guard_list,
            preservation_contract={
                "hop_error_budget": float(hop_rmse),
                "lipschitz_factor": max(1.0, lip_val),
                "donor_support_rows": int(donor_rows),
                "commutativity_error_bound": float(hop_rmse),
            },
            permission_tier="local_solver_guidance",
            epistemic_status="validated",
            source_evidence_ids=list(source_evidence_ids),
        )
        wh_stored = cand_th.register_wormhole(wh)
        return cand_th.nodes[target_id], wh_stored

    @staticmethod
    def _verify_concept_roundtrip_and_stability(
        cand_th: GlobalTheoryState,
        target_node: TheoryNode,
        batches: list[WorldObservation],
        *,
        prior_theory: GlobalTheoryState | None = None,
        prior_node: TheoryNode | None = None,
    ) -> tuple[bool, float]:
        """Behavioral & commutative-diagram equivalence probe (`O(C(I(x))) == M(x)` + boundary stability)."""
        present = [b for b in batches if b.x_rows]
        if not present:
            return False, float("inf")
        max_rmse = 0.0
        x_blocks: list[np.ndarray] = []
        max_y_scale = 1.0
        for b in present:
            xb = np.asarray(b.x_rows, dtype=float).reshape(len(b.x_rows), len(b.feature_names))
            yb = np.asarray(b.y_values, dtype=float)
            x_blocks.append(xb)
            max_y_scale = max(max_y_scale, float(np.max(np.abs(yb))), float(b.tolerance))
            try:
                y_pred = cand_th.evaluate_single_node(
                    target_node, b.domain, b.feature_names, xb,
                    is_interventional=b.is_interventional, intervened_var=b.intervened_var, strict=True,
                )
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                return False, float("inf")
            if not np.all(np.isfinite(y_pred)):
                return False, float("inf")
            rmse_b = float(np.sqrt(np.mean((yb - y_pred) ** 2)))
            if rmse_b > float(b.tolerance):
                return False, rmse_b
            max_rmse = max(max_rmse, rmse_b)
            if prior_theory is not None and prior_node is not None:
                try:
                    y_old = prior_theory.evaluate_single_node(
                        prior_node, b.domain, b.feature_names, xb,
                        is_interventional=b.is_interventional, intervened_var=b.intervened_var, strict=True,
                    )
                    comm_defect = float(np.sqrt(np.mean((y_pred - y_old) ** 2)))
                    if comm_defect > 0.30 * float(b.tolerance) + 1e-6:
                        return False, comm_defect
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                    return False, float("inf")

        # Boundary face extrapolation probe (`±10%` span)
        fnames_ref = present[-1].feature_names
        same_cols = [xb for xb, b in zip(x_blocks, present) if b.feature_names == fnames_ref]
        if same_cols:
            x_cat = np.vstack(same_cols)
            probes: list[np.ndarray] = []
            for j, span in enumerate(np.ptp(x_cat, axis=0)):
                if span <= 0.0:
                    continue
                hi_pt = x_cat[int(np.argmax(x_cat[:, j]))].copy()
                hi_pt[j] += 0.10 * float(span)
                probes.append(hi_pt)
                lo_pt = x_cat[int(np.argmin(x_cat[:, j]))].copy()
                if lo_pt[j] < 0.0 or lo_pt[j] >= 0.10 * float(span):
                    lo_pt[j] -= 0.10 * float(span)
                    probes.append(lo_pt)
            if probes:
                try:
                    p_out = cand_th.evaluate_single_node(
                        target_node, present[-1].domain, fnames_ref, np.asarray(probes, dtype=float), strict=True
                    )
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                    return False, float("inf")
                if not np.all(np.isfinite(p_out)) or float(np.max(np.abs(p_out))) > 8.0 * max_y_scale:
                    return False, float("inf")
            pb_probes = _domain_pullback_envelope_probes(x_cat)
            if pb_probes.size > 0:
                try:
                    pb_out = cand_th.evaluate_single_node(
                        target_node, present[-1].domain, fnames_ref, pb_probes, strict=True
                    )
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                    return False, float("inf")
                if not np.all(np.isfinite(pb_out)):
                    return False, float("inf")
        return True, max_rmse

    def _fit_concept_template_on_batches(
        self,
        *,
        input_roles: tuple[str, ...],
        body_ir: str,
        param_names: tuple[str, ...],
        param_bounds: dict[str, tuple[float, float]],
        param_seeds: dict[str, float] | None,
        perm: tuple[str, ...],
        batches: list[WorldObservation],
        concept_registry: dict[str, ConceptContract] | None = None,
        allow_input_scale_slot0: bool = False,
        input_scale_bounds: tuple[float, float] = (0.10, 25.0),
        allow_output_shift: bool = False,
    ) -> tuple[float, float, dict[str, float], float, float, float] | None:
        """Fit `(param_values, sx0, sy, ty)` for a candidate `ConceptContract` template on `batches` (`U24-G2`)."""
        use_nll_fit = self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
        present = self._deduplicate_batches(batches) if use_nll_fit else [b for b in batches if b.x_rows]
        if not present:
            return None
        k = len(input_roles)
        x_cat = np.vstack([_observation_columns(b, perm) for b in present])
        y_cat = np.concatenate([np.asarray(b.y_values, dtype=float) for b in present])
        n_rows = x_cat.shape[0]
        offsets = np.cumsum([len(b.x_rows) for b in present[:-1]])
        tols = [max(float(b.tolerance), 1e-6) for b in present]
        row_w = self._batch_row_weights(present)

        pinned = {p: param_bounds[p][0] for p in param_names
                  if self.u4_empowered_mode and param_bounds[p][0] == param_bounds[p][1]}
        param_names = tuple(p for p in param_names if p not in pinned)
        n_nl = len(param_names) + (1 if allow_input_scale_slot0 else 0)
        n_lin = 2 if allow_output_shift else 1
        if n_rows < n_nl + n_lin + 1:
            return None

        lo_list = [float(param_bounds[p][0]) for p in param_names]
        hi_list = [float(param_bounds[p][1]) for p in param_names]
        seed_list = [
            float((param_seeds or {}).get(p, 0.5 * (lo_list[i] + min(hi_list[i], lo_list[i] + 2.0))))
            for i, p in enumerate(param_names)
        ]
        if allow_input_scale_slot0:
            lo_list.append(input_scale_bounds[0])
            hi_list.append(input_scale_bounds[1])
            seed_list.append(1.0)
        lo_arr = np.asarray(lo_list, dtype=float)
        hi_arr = np.asarray(hi_list, dtype=float)
        y_w = y_cat * row_w
        rw_sq = float(np.dot(row_w, row_w))
        rw_yw = float(np.dot(row_w, y_w))
        base_cols = [x_cat[:, idx_r] for idx_r in range(k)]
        n_params = len(param_names)
        compiled_body = _compile_basis_term(body_ir.strip())
        env_buf: dict[str, Any] = {input_roles[idx_r]: base_cols[idx_r] for idx_r in range(k)}

        env_buf.update(pinned)

        def _eval_and_project(theta: np.ndarray) -> tuple[np.ndarray, float, float] | None:
            if allow_input_scale_slot0:
                env_buf[input_roles[0]] = base_cols[0] * float(theta[-1])
            for i in range(n_params):
                env_buf[param_names[i]] = float(theta[i])
            try:
                with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                    raw_g = compiled_body(env_buf, body_ir, True, concept_registry, None, None, ())
                if isinstance(raw_g, np.ndarray):
                    g_vec = raw_g if (raw_g.shape == (n_rows,) and raw_g.dtype == np.float64) else np.asarray(np.broadcast_to(raw_g, (n_rows,)), dtype=float)
                else:
                    g_vec = np.full(n_rows, float(raw_g), dtype=float)
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                return None
            if not np.isfinite(g_vec).all():
                return None
            gw = g_vec * row_w
            a_val = float(np.dot(gw, gw))
            if not allow_output_shift:
                if a_val < 1e-12:
                    return None
                sy = float(np.dot(gw, y_w) / a_val)
                if abs(sy) < 1e-6 or not math.isfinite(sy):
                    return None
                return sy * g_vec, sy, 0.0
            if self.u4_empowered_mode:
                s01 = float(np.dot(gw, row_w))
                det = a_val * rw_sq - s01 * s01
                if det <= 1e-18 * max(1.0, a_val * rw_sq):
                    return None
                g_y = float(np.dot(gw, y_w))
                sy = (rw_sq * g_y - s01 * rw_yw) / det
                ty = (a_val * rw_yw - s01 * g_y) / det
            else:
                if float(np.std(g_vec)) < 1e-10:
                    return None
                phi = np.column_stack([gw, row_w])
                sol = np.linalg.lstsq(phi, y_w, rcond=None)[0]
                sy, ty = float(sol[0]), float(sol[1])
            if abs(sy) < 1e-6 or not (math.isfinite(sy) and math.isfinite(ty)):
                return None
            return sy * g_vec + ty, sy, ty

        if n_nl == 0:
            proj0 = _eval_and_project(np.empty(0, dtype=float))
            if proj0 is None:
                return None
            y_hat0, sy0, ty0 = proj0
            splits0 = np.split(y_cat - y_hat0, offsets)
            rmses0 = [float(np.sqrt(np.mean(r**2))) for r in splits0]
            mr0 = max(rm / tl for rm, tl in zip(rmses0, tols))
            return mr0, max(rmses0), pinned, 1.0, sy0, ty0

        def _res_fn(theta: np.ndarray) -> np.ndarray:
            proj = _eval_and_project(theta)
            if proj is None:
                return np.full(n_rows, 1e3, dtype=float)
            return (proj[0] - y_cat) * row_w

        if not (np.all(np.isfinite(lo_arr)) and np.all(np.isfinite(hi_arr)) and np.all(lo_arr < hi_arr)):
            return None
        seed_arr = np.asarray(seed_list, dtype=float)
        starts: list[np.ndarray] = []
        seen_starts: set[tuple[float, ...]] = set()
        for mult in (1.0, 0.35, 2.8):
            margin = np.minimum(1e-5, (hi_arr - lo_arr) * 0.25) if self.u4_empowered_mode else 1e-5
            cand_s = np.clip(seed_arr * mult, lo_arr + margin, hi_arr - margin)
            key_s = tuple(float(v) for v in cand_s.tolist())
            if key_s not in seen_starts:
                seen_starts.add(key_s)
                starts.append(cand_s)
        best_fit: tuple[float, float, dict[str, float], float, float, float] | None = None
        best_rank_key: tuple[int, float] | None = None
        tmpl_lsq_kw = (
            {"max_nfev": 35, "ftol": 1e-6, "xtol": 1e-6, "gtol": 1e-6}
            if self.u4_empowered_mode
            else {"max_nfev": 65}
        )
        for s_idx, s0 in enumerate(starts):
            opt = least_squares(_res_fn, s0, bounds=(lo_arr, hi_arr), **tmpl_lsq_kw)
            proj_opt = _eval_and_project(opt.x)
            if proj_opt is None:
                continue
            y_hat, sy_opt, ty_opt = proj_opt
            splits = np.split(y_cat - y_hat, offsets)
            rmses = [float(np.sqrt(np.mean(r**2))) for r in splits]
            mr = max(rm / tl for rm, tl in zip(rmses, tols))
            if not math.isfinite(mr):
                continue
            sx0_opt = float(opt.x[-1]) if allow_input_scale_slot0 else 1.0
            p_opt = {**pinned, **dict(zip(param_names, map(float, opt.x[:n_params])))}
            if use_nll_fit:
                std_sse = float(np.sum(((y_cat - y_hat) * row_w) ** 2))
                cur_key = (0 if mr <= 1.0 else 1, std_sse if mr <= 1.0 else mr)
            else:
                cur_key = (0, mr)
            if best_fit is None or best_rank_key is None or cur_key < best_rank_key:
                best_fit = (mr, max(rmses), p_opt, sx0_opt, sy_opt, ty_opt)
                best_rank_key = cur_key
            if self.u4_empowered_mode:
                if best_fit[0] <= 0.45:
                    break
                if s_idx == 1 and best_fit[0] > 2.5:
                    break
            elif not use_nll_fit and best_fit[0] <= 0.12:
                break
        return best_fit

    @staticmethod
    def _ast_is_nonlinear_in_roles(expr_str: str, input_roles: set[str]) -> bool:
        """Return True iff `expr_str` has genuine nonlinearity (`Div`, `Pow`, `Call`, or bilinear role product)."""
        try:
            tree = ast.parse(expr_str, mode="eval")
        except (SyntaxError, ValueError, RecursionError):
            return False

        def _depends_on_role(node: ast.AST) -> bool:
            return any(isinstance(sub, ast.Name) and sub.id in input_roles for sub in ast.walk(node))

        for sub_ast in ast.walk(tree):
            if isinstance(sub_ast, (ast.Div, ast.Pow, ast.Call)):
                return True
            if (
                isinstance(sub_ast, ast.BinOp)
                and isinstance(sub_ast.op, ast.Mult)
                and _depends_on_role(sub_ast.left)
                and _depends_on_role(sub_ast.right)
            ):
                return True
        return False

    def _is_origin_tangent_underdetermined(
        self,
        c_obj: ConceptContract,
        l3_in: dict[str, Any],
        l3_rmse: float,
        target_batches: list[WorldObservation],
        eff_tol: float,
    ) -> bool:
        """Detect sparse origin-tangent / locally flat target batches where nonlinear concept adoption is underdetermined."""
        present = self._deduplicate_batches(target_batches)
        k = len(c_obj.input_roles)
        if not present or not (1 <= k <= 4):
            return False
        n_rows = sum(len(b.x_rows) for b in present)
        if n_rows > max(8, 3 * k):
            return False
        if not self._ast_is_nonlinear_in_roles(c_obj.body_ir, set(c_obj.input_roles)):
            return False

        if n_rows <= k + 1:
            return True

        rmap = l3_in.get("role_map") or {}
        mapped_cols = [
            str(rmap.get(f"__r{idx}", rmap.get(c_obj.input_roles[idx], "")))
            for idx in range(k)
        ]
        if any(not col for col in mapped_cols) or len(set(mapped_cols)) != k:
            return False
        if not all(all(col in b.feature_names for b in present) for col in mapped_cols):
            return False

        if k == 1:
            _, _, lin_prop_mr = _fit_basis_across_batches([mapped_cols[0]], present)
            return bool(lin_prop_mr <= 0.12 and lin_prop_mr * eff_tol <= l3_rmse + 0.03 * eff_tol)

        if n_rows >= k + 2:
            _, _, lin_mr = _fit_basis_across_batches(mapped_cols, present)
            if lin_mr <= 0.12 and lin_mr * eff_tol <= l3_rmse + 0.03 * eff_tol:
                return True
        if n_rows >= k + 3:
            _, _, aff_mr = _fit_basis_across_batches(["1", *mapped_cols], present)
            if aff_mr <= 0.12 and aff_mr * eff_tol <= l3_rmse + 0.03 * eff_tol:
                return True
        return False

    def _propose_concept_instantiate(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
        *,
        source_node_ids: tuple[str, ...] = (),
        target_domain_override: str | None = None,
        target_batches_override: list[WorldObservation] | None = None,
        declared_features_override: tuple[str, ...] | None = None,
        allow_same_concept_rebind: bool = False,
        _out_rejection_counts: dict[str, int] | None = None,
    ) -> list[CandidateProposal]:
        """`U2.1` Concept -> Wormhole Instantiation (`L_t -> W_t`): instantiate active `C_1` / `C_2(C_1)` on target domain."""
        if "Unify" not in self.allowed_actions or obs.is_interventional or not obs.x_rows:
            return []
        active_concepts = theory.active_concept_index()
        if not active_concepts:
            return []
        eff_domain = target_domain_override if (target_domain_override and target_domain_override != "*") else obs.domain
        c_nid_map = theory.concept_node_id_map()
        if target_batches_override is not None:
            target_batches = [b for b in target_batches_override if b.x_rows]
        else:
            aq_eid_c = f"{obs.evidence_id}_active_query"
            domain_obls = [
                obl
                for obl in theory.obligations.values()
                if obl.domain == eff_domain
                and obl.evidence_id != obs.evidence_id
                and (
                    obl.epistemic_status in {"explained", "reinterpreted"}
                    or (self.u4_empowered_mode and obl.evidence_id == aq_eid_c)
                )
            ]
            target_batches = [obl.observation for obl in domain_obls] + ([obs] if eff_domain == obs.domain else [])
        target_batches = self._deduplicate_batches(target_batches)
        if not target_batches:
            return []
        eff_features = (
            tuple(declared_features_override)
            if declared_features_override
            else tuple(target_batches[-1].feature_names)
        )
        n_target_feats = len(eff_features)
        ref_batch = target_batches[-1]
        x_obs_arr = np.asarray(ref_batch.x_rows, dtype=float).reshape(len(ref_batch.x_rows), len(ref_batch.feature_names))

        # Prefer higher-order concepts `C_2(C_1)` and already transfer-validated concepts
        ordered_c = sorted(
            active_concepts.values(),
            key=lambda c: (len(c.dependency_concept_versions), 1 if c.epistemic_status in {"transfer_validated", "active"} else 0, len(c.input_roles)),
            reverse=True,
        )
        proposals: list[CandidateProposal] = []
        for c_obj in ordered_c:
            c_nid = c_nid_map.get(c_obj.concept_id)
            if c_nid is None or c_nid not in theory.nodes:
                continue
            if source_node_ids and c_nid not in source_node_ids:
                continue
            k = len(c_obj.input_roles)
            if k == 0 or k > n_target_feats or k > 4:
                continue
            # Skip if `eff_domain` already instantiates the SAME `c_obj` (refutations of an already-bound concept
            # must go through `AncestorReweight`/`Generalize` cascade or higher-order lifting, never private re-scaling),
            # while allowing `eff_domain` calling an older `c_old != c_obj.concept_id` to upgrade to `c_obj`.
            dom_active = theory.active_nodes(eff_domain)
            if not allow_same_concept_rebind and any(
                c_obj.concept_id in extract_node_called_concepts(nd) for nd in dom_active
            ):
                continue

            c_node = theory.nodes[c_nid]
            r_names = [f"__r{idx}" for idx in range(k)]
            best_l3: tuple[float, dict[str, Any], dict[str, Any], str, int, float] | None = None
            for perm in permutations(eff_features, k):
                l3_cand = self._fit_l3_wormhole_morphism(
                    theory, c_node, list(c_obj.input_roles), r_names, perm, target_batches
                )
                if l3_cand is not None and (
                    best_l3 is None or l3_cand[0] + 0.03 * l3_cand[4] < best_l3[0] + 0.03 * best_l3[4]
                ):
                    best_l3 = l3_cand
            if best_l3 is None:
                if _out_rejection_counts is not None:
                    _out_rejection_counts["no_fit"] = _out_rejection_counts.get("no_fit", 0) + 1
                continue

            _, l3_in, l3_out, l3_kind, l3_k_free, l3_rmse = best_l3
            eff_tol = float(ref_batch.tolerance)
            if (
                self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
                or bool(source_node_ids)
                or self.deferred_adoption_policy_version != DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION
            ) and self._is_origin_tangent_underdetermined(c_obj, l3_in, l3_rmse, target_batches, eff_tol):
                # Target snippet lies strictly inside the origin tangent regime (zero observable curvature);
                # deferring nonlinear concept commitment avoids false-commonality merge under underdetermination.
                if _out_rejection_counts is not None:
                    _out_rejection_counts["tangent"] = _out_rejection_counts.get("tangent", 0) + 1
                continue
            donor_rows, donor_eids = self._donor_support_info(theory, c_node)
            if donor_rows == 0 and c_obj.scope_tier == "global" and c_obj.source_evidence_ids:
                dedup_src = self._dedup_source_evidence_ids(theory, c_obj.source_evidence_ids)
                donor_rows = 8 * len(dedup_src)
                donor_eids = dedup_src
            cand_th = theory.clone()

            # Promote concept status as cross-domain instantiations accumulate (`semantically_verified -> transfer_validated -> active`)
            bound_domains = {
                cand_th.nodes[wh.target_node_id].domain
                for wh in cand_th.wormholes.values()
                if wh.source_node_id == c_nid
                and cand_th._effective_wormhole_status(wh) != "revoked"
                and wh.target_node_id in cand_th.nodes
                and cand_th.nodes[wh.target_node_id].epistemic_status == "active"
            } | {eff_domain}
            next_c_status = c_obj.epistemic_status
            if len(bound_domains) >= 3:
                next_c_status = "active"
            elif len(bound_domains) >= 2 and next_c_status == "semantically_verified":
                next_c_status = "transfer_validated"
            c_live = c_obj
            if self.concept_evolution_enabled and next_c_status != c_obj.epistemic_status:
                c_live = replace(c_obj, epistemic_status=next_c_status)
                cand_th.register_concept_node(c_live, node_id=c_nid)

            demoted_nodes: list[TheoryNode] = []
            for old_t in cand_th.active_nodes(eff_domain):
                old_t.epistemic_status = "limiting_case"
                old_t.version += 1
                cand_th.upsert_node(old_t)
                demoted_nodes.append(theory.nodes[old_t.node_id])

            target_id = self._next_node_id(theory, f"inst_{eff_domain}")
            for dt in demoted_nodes:
                cand_th.nodes[dt.node_id].limiting_case_of = target_id
                cand_th.upsert_node(cand_th.nodes[dt.node_id])

            tgt_node, _ = self._bind_domain_node_to_concept(
                cand_th,
                contract=c_live,
                target_id=target_id,
                domain=eff_domain,
                in_map=l3_in,
                out_map=l3_out,
                morphism_kind=l3_kind,
                hop_rmse=l3_rmse,
                tolerance=eff_tol,
                step_index=obs.step_index,
                donor_rows=donor_rows,
                source_evidence_ids=donor_eids,
                x_ref=x_obs_arr,
                feature_names=ref_batch.feature_names,
            )
            ok_rt, _ = self._verify_concept_roundtrip_and_stability(cand_th, tgt_node, target_batches)
            if not ok_rt:
                if _out_rejection_counts is not None:
                    _out_rejection_counts["stability"] = _out_rejection_counts.get("stability", 0) + 1
                continue
            cand_th.refresh_reverified_wormholes()
            proposals.append(
                CandidateProposal(
                    action="Unify",
                    candidate_theory=cand_th,
                    primary_node_id=target_id,
                    parent_node_ids=[c_nid, *[d.node_id for d in demoted_nodes]],
                    k_free_target=l3_k_free,
                    donor_support_rows=donor_rows,
                )
            )
        return proposals

    def _propose_concept_lift(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
        *,
        from_unify: bool = False,
    ) -> list[CandidateProposal]:
        """`U2.1` Wormhole -> Concept Lifting (`W_t -> L_t`): 1st-order cross-domain lifting & 2nd-order `C_2(C_1)` synthesis."""
        if not self.concept_evolution_enabled or obs.is_interventional or not obs.x_rows:
            return []

        u4_cache = _U4_STEP_PROPOSAL_CACHE.get(id(self)) if self.u4_empowered_mode else None
        u4_cache_key = (
            ("concept_lift", id(theory), int(theory.theory_version), obs.evidence_id, bool(from_unify))
            if u4_cache is not None
            else None
        )
        if u4_cache is not None and u4_cache_key in u4_cache:
            return list(u4_cache[u4_cache_key])

        domain_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and (obl.ever_validated or obl.epistemic_status in {"unresolved", "refuted"})
            and not obl.observation.is_interventional
        ]
        target_batches = [obl.observation for obl in domain_obls if obl.epistemic_status in {"explained", "reinterpreted"}] + [obs]
        all_dom_batches = [obl.observation for obl in domain_obls] + [obs]
        n_target_feats = len(obs.feature_names)
        x_obs_arr = np.asarray(obs.x_rows, dtype=float).reshape(len(obs.x_rows), n_target_feats)
        proposals: list[CandidateProposal] = []

        # Part A: 1st-Order Multi-Domain Lifting (`from_unify=True` when 2nd domain arrives matching 1st domain!)
        if from_unify and "Unify" in self.allowed_actions:
            frozen_concept_bodies = {
                c.body_ir
                for c in theory.all_concept_contracts().values()
                if c.metadata.get("withdrawn_frozen") is True
            }
            existing_concept_bodies = {c.body_ir for c in theory.active_concept_index().values()} | frozen_concept_bodies
            seen_lift_bodies: set[str] = set()
            lift_tested = 0
            lift_sources = (
                sorted(
                    theory.active_nodes(),
                    key=lambda nd: (
                        1 if nd.metadata.get("symbolic_mechanism") else 0,
                        sum(t.count("*") + t.count("/") for t in nd.basis_terms),
                        len(nd.basis_terms),
                    ),
                    reverse=True,
                )
                if self.u4_empowered_mode
                else theory.active_nodes()
            )
            for src_nd in lift_sources:
                if self.u4_empowered_mode and (lift_tested >= 6 or len(proposals) >= 2):
                    break
                if src_nd.domain == obs.domain or src_nd.domain in {"*", "global", "concept"}:
                    continue
                if src_nd.scope_guard and len(theory.active_nodes(src_nd.domain)) > 1:
                    continue
                if src_nd.metadata.get("bound_wormhole_id"):
                    continue
                spec = self._canonicalize_node_to_concept_spec(
                    src_nd, allow_linear=bool(self.retrospective_relifting_enabled)
                )
                if spec is None:
                    continue
                s_vars, in_roles, body_ir, p_names, p_vals, p_bounds, src_sy, src_ty = spec
                if body_ir in existing_concept_bodies or len(in_roles) > n_target_feats:
                    continue
                if self.u4_empowered_mode:
                    if body_ir in seen_lift_bodies:
                        continue
                    seen_lift_bodies.add(body_ir)
                    lift_tested += 1
                donor_obls = [
                    obl.observation
                    for obl in theory.obligations.values()
                    if obl.domain == src_nd.domain
                    and obl.ever_validated
                    and obl.epistemic_status in {"explained", "reinterpreted"}
                    and src_nd.node_id in obl.explanation_path
                    and obl.observation.x_rows
                ]
                if not donor_obls:
                    continue
                donor_rows, donor_eids = self._donor_support_info(theory, src_nd)
                cid = self._next_concept_id(theory)
                try:
                    c_cand = ConceptContract(
                        concept_id=cid,
                        version=1,
                        input_roles=in_roles,
                        output_role="y",
                        body_ir=body_ir,
                        parameter_names=p_names,
                        parameter_values=p_vals,
                        parameter_constraints=p_bounds,
                        epistemic_status="semantically_verified",
                        source_evidence_ids=donor_eids,
                        **(
                            {
                                "introduced_generation": int(theory.generation_index),
                                "minted_by": "host",
                                "metadata": {"generation_lineage_provenance": {"lifted_from_domain": src_nd.domain}},
                            }
                            if (theory.generation_index > 0 or bool(theory.lineage_id))
                            else {}
                        ),
                    )
                except ValueError:
                    continue

                # Test whether `obs.domain` (`target_batches`) instantiates `c_cand` via L3 wormhole morphism
                probe_th = theory.clone()
                probe_th.verification_receipts.record(
                    "host_concept_minted",
                    evidence_id=obs.evidence_id,
                    candidate_id=f"concept:{cid}",
                    concept_id=cid,
                    minted_by="host",
                )
                c_node_tmp = probe_th.register_concept_node(c_cand)
                src_eff_rmap = theory._effective_role_map(src_nd, src_nd.domain)
                src_in_map = {
                    "role_map": {f"__r{i}": src_eff_rmap.get(s_vars[i], s_vars[i]) for i in range(len(s_vars))},
                    "scales": {},
                    "shifts": {},
                }
                src_out_map = {"scale": src_sy, "shift": src_ty}
                src_rebound, wh_src = self._bind_domain_node_to_concept(
                    probe_th,
                    contract=c_cand,
                    target_id=src_nd.node_id,
                    domain=src_nd.domain,
                    in_map=src_in_map,
                    out_map=src_out_map,
                    morphism_kind="affine_scale" if (abs(src_sy - 1.0) > 1e-9 or abs(src_ty) > 1e-9) else "role_permutation",
                    hop_rmse=0.0,
                    tolerance=float(src_nd.metadata.get("tolerance", donor_obls[0].tolerance)),
                    step_index=int(src_nd.metadata.get("created_step", 0)),
                    donor_rows=donor_rows,
                    source_evidence_ids=donor_eids,
                    scope_guard=list(src_nd.scope_guard),
                    version=src_nd.version + 1,
                    x_ref=np.vstack([np.asarray(b.x_rows, dtype=float) for b in donor_obls]),
                    feature_names=donor_obls[0].feature_names,
                    parent_node_ids=list(src_nd.parent_node_ids),
                    child_node_ids=list(src_nd.child_node_ids),
                )
                ok_src_rt, _ = self._verify_concept_roundtrip_and_stability(
                    probe_th, src_rebound, donor_obls, prior_theory=theory, prior_node=src_nd
                )
                if not ok_src_rt:
                    continue

                r_names = [f"__r{i}" for i in range(len(in_roles))]
                best_tgt_l3: tuple[float, dict[str, Any], dict[str, Any], str, int, float] | None = None
                for perm in permutations(obs.feature_names, len(in_roles)):
                    l3_c = self._fit_l3_wormhole_morphism(
                        probe_th, c_node_tmp, list(in_roles), r_names, perm, target_batches
                    )
                    if l3_c is not None and (
                        best_tgt_l3 is None or l3_c[0] + 0.03 * l3_c[4] < best_tgt_l3[0] + 0.03 * best_tgt_l3[4]
                    ):
                        best_tgt_l3 = l3_c
                if best_tgt_l3 is None:
                    continue

                _, t_in, t_out, t_kind, t_k_free, t_rmse = best_tgt_l3
                demoted_tgt: list[TheoryNode] = []
                for old_t in probe_th.active_nodes(obs.domain):
                    old_t.epistemic_status = "limiting_case"
                    old_t.version += 1
                    probe_th.upsert_node(old_t)
                    demoted_tgt.append(theory.nodes[old_t.node_id])
                tgt_id = self._next_node_id(theory, f"lift_inst_{obs.domain}")
                for dt in demoted_tgt:
                    probe_th.nodes[dt.node_id].limiting_case_of = tgt_id
                    probe_th.upsert_node(probe_th.nodes[dt.node_id])

                c_promoted = replace(
                    c_cand,
                    epistemic_status="transfer_validated",
                    source_wormhole_ids=(wh_src.wormhole_id, f"wh:concept:{cid}->{tgt_id}"),
                )
                probe_th.register_concept_node(c_promoted)
                tgt_rebound, _ = self._bind_domain_node_to_concept(
                    probe_th,
                    contract=c_promoted,
                    target_id=tgt_id,
                    domain=obs.domain,
                    in_map=t_in,
                    out_map=t_out,
                    morphism_kind=t_kind,
                    hop_rmse=t_rmse,
                    tolerance=obs.tolerance,
                    step_index=obs.step_index,
                    donor_rows=donor_rows,
                    source_evidence_ids=donor_eids,
                    x_ref=x_obs_arr,
                    feature_names=obs.feature_names,
                )
                ok_tgt_rt, _ = self._verify_concept_roundtrip_and_stability(probe_th, tgt_rebound, target_batches)
                if not ok_tgt_rt:
                    continue
                probe_th.refresh_reverified_wormholes()
                proposals.append(
                    CandidateProposal(
                        action="Unify",
                        candidate_theory=probe_th,
                        primary_node_id=tgt_id,
                        parent_node_ids=[src_nd.node_id, *[d.node_id for d in demoted_tgt]],
                        k_free_target=t_k_free,
                        donor_support_rows=donor_rows,
                    )
                )

        # Part B: 2nd-Order Compositional Concept Lifting `C_2(C_1)` (`U2-B`, when `from_unify=False`)
        if not from_unify:
            active_c = theory.active_concept_index()
            old_active = theory.active_nodes(obs.domain)
            can_compose_empty_dom = bool(
                not old_active
                and "InventOperator" in self.allowed_actions
                and any(
                    c_item.scope_tier == "global" or int(theory.generation_index) > 0
                    for c_item in active_c.values()
                )
            )
            if active_c and ((old_active and "Generalize" in self.allowed_actions) or can_compose_empty_dom):
                x_all_dom = np.vstack([np.asarray(b.x_rows, dtype=float) for b in all_dom_batches if b.x_rows])
                for c1 in sorted(active_c.values(), key=lambda item: item.concept_id):
                    if c1.dependency_concept_versions:
                        continue
                    k1 = len(c1.input_roles)
                    call_c1 = f"{c1.concept_id}(" + ", ".join(f"__a{i}" for i in range(k1)) + ")"
                    templates_2nd: list[tuple[tuple[str, ...], str, tuple[str, ...], dict[str, tuple[float, float]]]] = []
                    if n_target_feats >= k1 + 1 and k1 + 1 <= 4:
                        roles_2 = tuple(f"__a{i}" for i in range(k1 + 1))
                        mod_v = f"__a{k1}"
                        templates_2nd.append(
                            (roles_2, f"(({call_c1}) * (1.0 + p0 * {mod_v}))", ("p0",), {"p0": (-25.0, 25.0)})
                        )
                        if self.resolved_concept_proposal_mode != "open_dialectical":
                            templates_2nd.extend([
                                (roles_2, f"(({call_c1}) / (1.0 + p0 * {mod_v}))", ("p0",), {"p0": (1e-3, 60.0)}),
                                (roles_2, f"(({call_c1}) * exp(-p0 * {mod_v}))", ("p0",), {"p0": (1e-3, 25.0)}),
                            ])
                    if n_target_feats >= k1 and not any(
                        c1.concept_id in extract_node_called_concepts(nd) and len(obs.feature_names) == k1
                        for nd in old_active
                    ):
                        roles_1 = tuple(f"__a{i}" for i in range(k1))
                        templates_2nd.append(
                            (roles_1, f"(({call_c1}) + p0 * (({call_c1}) ** 2))", ("p0",), {"p0": (-25.0, 25.0)})
                        )

                    frozen_bodies_2nd = {
                        c_f.body_ir
                        for c_f in theory.all_concept_contracts().values()
                        if c_f.metadata.get("withdrawn_frozen") is True
                    }
                    best_c2: tuple[float, float, tuple[str, ...], str, dict[str, float], dict[str, tuple[float, float]], tuple[str, ...], float, float, float, int] | None = None
                    for in_r2, body_2, p_n2, p_b2 in templates_2nd:
                        if body_2 in frozen_bodies_2nd or any(ex.body_ir == body_2 for ex in active_c.values()):
                            continue
                        for perm in permutations(obs.feature_names, len(in_r2)):
                            got_unit_sx0 = False
                            for use_sx0 in (False, True):
                                if use_sx0 and got_unit_sx0:
                                    break
                                fit_res = self._fit_concept_template_on_batches(
                                    input_roles=in_r2,
                                    body_ir=body_2,
                                    param_names=p_n2,
                                    param_bounds=p_b2,
                                    param_seeds={"p0": 0.5},
                                    perm=perm,
                                    batches=all_dom_batches,
                                    concept_registry=active_c,
                                    allow_input_scale_slot0=use_sx0,
                                    allow_output_shift=False,
                                )
                                if fit_res is None or fit_res[0] > 0.90:
                                    continue
                                mr2, rmse2, pvals2, sx0_2, sy2, ty2 = fit_res
                                if not use_sx0 and mr2 <= 0.45:
                                    got_unit_sx0 = True
                                kf2 = len(p_n2) + (1 if use_sx0 else 0) + 1
                                if best_c2 is None or mr2 + 0.03 * kf2 < best_c2[0] + 0.03 * best_c2[10]:
                                    best_c2 = (mr2, rmse2, in_r2, body_2, pvals2, p_b2, perm, sx0_2, sy2, ty2, kf2)
                    if best_c2 is None:
                        continue

                    _, rmse2, in_r2, body_2, pvals2, p_b2, perm2, sx0_2, sy2, ty2, kf2 = best_c2
                    c1_nid = theory.concept_node_id_map()[c1.concept_id]
                    donor_rows, donor_eids = self._donor_support_info(theory, theory.nodes[c1_nid])
                    cid2 = self._next_concept_id(theory)
                    c2_contract = ConceptContract(
                        concept_id=cid2,
                        version=1,
                        input_roles=in_r2,
                        output_role="y",
                        body_ir=body_2,
                        parameter_names=("p0",),
                        parameter_values=pvals2,
                        parameter_constraints={k_p: (v_p[0], v_p[1]) for k_p, v_p in p_b2.items()},
                        dependency_concept_versions={c1.concept_id: c1.version},
                        epistemic_status="semantically_verified",
                        source_evidence_ids=donor_eids,
                        **(
                            {
                                "introduced_generation": int(theory.generation_index),
                                "minted_by": "host",
                                "metadata": {
                                    "generation_lineage_provenance": {
                                        "composed_from_concepts": [c1.concept_id],
                                        "parent_generations": {c1.concept_id: int(c1.introduced_generation)},
                                    }
                                },
                            }
                            if (theory.generation_index > 0 or bool(theory.lineage_id))
                            else {}
                        ),
                    )
                    cand_th = theory.clone()
                    cand_th.verification_receipts.record(
                        "host_concept_minted",
                        evidence_id=obs.evidence_id,
                        candidate_id=f"concept:{cid2}",
                        concept_id=cid2,
                        minted_by="host",
                    )
                    cand_th.register_concept_node(c2_contract)
                    demoted_parents: list[TheoryNode] = []
                    gen_id = self._next_node_id(theory, f"gen_c2_{obs.domain}")
                    for old_nd in cand_th.active_nodes(obs.domain):
                        old_nd.epistemic_status = "limiting_case"
                        old_nd.limiting_case_of = gen_id
                        old_nd.version += 1
                        cand_th.upsert_node(old_nd)
                        demoted_parents.append(theory.nodes[old_nd.node_id])

                    in_map_2 = {
                        "role_map": {f"__r{i}": perm2[i] for i in range(len(in_r2))},
                        "scales": {"__r0": sx0_2} if abs(sx0_2 - 1.0) > 1e-9 else {},
                        "shifts": {},
                    }
                    gen_node, _ = self._bind_domain_node_to_concept(
                        cand_th,
                        contract=c2_contract,
                        target_id=gen_id,
                        domain=obs.domain,
                        in_map=in_map_2,
                        out_map={"scale": sy2, "shift": ty2},
                        morphism_kind="affine_scale",
                        hop_rmse=rmse2,
                        tolerance=obs.tolerance,
                        step_index=obs.step_index,
                        donor_rows=donor_rows,
                        source_evidence_ids=donor_eids,
                        x_ref=x_all_dom,
                        feature_names=obs.feature_names,
                        child_node_ids=[p.node_id for p in demoted_parents],
                    )
                    ok_rt2, _ = self._verify_concept_roundtrip_and_stability(cand_th, gen_node, all_dom_batches)
                    if not ok_rt2:
                        continue
                    cand_th.refresh_reverified_wormholes()
                    eff_donor_rows = (
                        donor_rows
                        if donor_rows > 0
                        else (
                            8 * len(self._dedup_source_evidence_ids(theory, c1.source_evidence_ids))
                            if c1.scope_tier == "global"
                            else 0
                        )
                    )
                    if not demoted_parents:
                        proposals.append(
                            CandidateProposal(
                                action="InventOperator",
                                candidate_theory=cand_th,
                                primary_node_id=gen_id,
                                parent_node_ids=[c1_nid],
                                certificate=None,
                                k_free_target=kf2,
                                donor_support_rows=eff_donor_rows,
                            )
                        )
                        continue
                    cert = build_conservative_extension_certificate(
                        action="Generalize",
                        prior_theory=theory,
                        candidate_theory=cand_th,
                        candidate_node=gen_node,
                        parent_nodes=demoted_parents,
                        domain_obligations=list(theory.obligations.values()),
                        new_obs=obs,
                        initial_new_rmse=initial_rmse,
                    )
                    if _promotion_declined(theory, obs, cert):
                        continue
                    proposals.append(
                        CandidateProposal(
                            action="Generalize",
                            candidate_theory=cand_th,
                            primary_node_id=gen_id,
                            parent_node_ids=[p.node_id for p in demoted_parents],
                            certificate=cert,
                            k_free_target=kf2,
                            donor_support_rows=eff_donor_rows,
                        )
                    )
        if u4_cache is not None and u4_cache_key is not None:
            u4_cache[u4_cache_key] = list(proposals)
        return proposals

    @staticmethod
    def _detect_free_multiplicative_scale_param(
        body_ir: str,
        input_roles: tuple[str, ...],
        p_names: tuple[str, ...],
        p_bounds: dict[str, tuple[float, float]],
        concept_registry: dict[str, ConceptContract],
    ) -> str | None:
        """Return the parameter name carrying a free multiplicative output scale symmetry, or `None` (`G3`/`P1-02`)."""
        if not p_names:
            return None
        probe_pts = np.asarray([0.37, 1.13, 2.41], dtype=float)
        base_env: dict[str, Any] = {
            in_r: probe_pts + 0.19 * float(idx)
            for idx, in_r in enumerate(input_roles)
        }
        mid_params: dict[str, float] = {}
        for pn in p_names:
            lo_p, hi_p = p_bounds.get(pn, (-100.0, 100.0))
            seed = 0.5 * (float(lo_p) + float(hi_p))
            if abs(seed) < 1e-4:
                seed = min(float(hi_p), max(float(lo_p), 0.73))
            mid_params[pn] = seed
        for pn in p_names:
            lo_p, hi_p = p_bounds.get(pn, (-100.0, 100.0))
            if float(hi_p) <= float(lo_p) + 1e-9:
                continue
            try:
                y0 = np.asarray(
                    np.broadcast_to(
                        evaluate_basis_term(body_ir, {**base_env, **mid_params, pn: 0.0}, strict=False, concept_registry=concept_registry),
                        probe_pts.shape,
                    ),
                    dtype=float,
                )
                y1 = np.asarray(
                    np.broadcast_to(
                        evaluate_basis_term(body_ir, {**base_env, **mid_params, pn: 1.0}, strict=False, concept_registry=concept_registry),
                        probe_pts.shape,
                    ),
                    dtype=float,
                )
                y2 = np.asarray(
                    np.broadcast_to(
                        evaluate_basis_term(body_ir, {**base_env, **mid_params, pn: 2.0}, strict=False, concept_registry=concept_registry),
                        probe_pts.shape,
                    ),
                    dtype=float,
                )
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                continue
            scale_y1 = float(np.max(np.abs(y1))) if np.all(np.isfinite(y1)) else 0.0
            if (
                np.all(np.isfinite(y0))
                and np.all(np.isfinite(y2))
                and scale_y1 > 1e-6
                and float(np.max(np.abs(y0))) <= 1e-9 * max(1.0, scale_y1)
                and float(np.max(np.abs(y2 - 2.0 * y1))) <= 1e-7 * max(1.0, scale_y1)
            ):
                return pn
        return None

    @classmethod
    def _concept_body_has_free_multiplicative_scale(
        cls,
        body_ir: str,
        input_roles: tuple[str, ...],
        p_names: tuple[str, ...],
        p_bounds: dict[str, tuple[float, float]],
        concept_registry: dict[str, ConceptContract],
    ) -> bool:
        """Detect whether `body_ir` carries a free multiplicative scale parameter (`G3` reference gauge)."""
        return (
            cls._detect_free_multiplicative_scale_param(
                body_ir, input_roles, p_names, p_bounds, concept_registry
            )
            is not None
        )

    def _joint_revise_shared_concept(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        *,
        target_cid: str,
        body_try: str,
        p_names_try: tuple[str, ...],
        p_bounds_try: dict[str, tuple[float, float]],
        p_seed_try: dict[str, float],
        requested_operation: str,
        effective_operation: str,
        initial_rmse: float,
        external_patch: TheoryPatch | None = None,
        target_domain_override: str | None = None,
        _casc_comp_cache: dict[str, Any] | None = None,
    ) -> CandidateProposal | None:
        """Unified Mixed-Caller Joint Revision Transaction (`G2` + `G3` + `P0-01B`).

        Simultaneously updates shared `target_cid` (`v -> v+1`), topologically upgrades all dependent higher-order
        concepts (including diamond DAGs `C3(C1, C2)`), and jointly adapts wormhole-bound callers AND plain
        `SymbolicMechanism` / `basis_terms` AST callers (including repeated & nested calls) under `u3_ref_gauge_v1`.
        """
        active_c = theory.active_concept_index()
        all_c = theory.all_concept_contracts()
        if target_cid not in all_c:
            return None
        c_orig = all_c[target_cid]
        c_nid_map = theory.concept_node_id_map()

        # 1. Compute topological closure of dependent higher-order concepts (`U24-G7` / `G2` diamond DAG safe)
        direct_deps: dict[str, set[str]] = {}
        rev_deps: dict[str, set[str]] = {}
        for cid_h, ch_obj in active_c.items():
            if cid_h == target_cid:
                continue
            deps = {
                str(d_k)
                for d_k in (*ch_obj.dependency_concept_versions.keys(), *extract_called_concepts([ch_obj.body_ir]))
                if str(d_k) in active_c
            }
            direct_deps[cid_h] = deps
            for d_k in deps:
                rev_deps.setdefault(d_k, set()).add(cid_h)

        affected_dep_cids: set[str] = set()
        bfs_c = sorted(rev_deps.get(target_cid, ()))
        while bfs_c:
            cur_c = bfs_c.pop(0)
            if cur_c in affected_dep_cids:
                continue
            affected_dep_cids.add(cur_c)
            for nxt_c in sorted(rev_deps.get(cur_c, ())):
                if nxt_c not in affected_dep_cids:
                    bfs_c.append(nxt_c)

        topo_sorter = TopologicalSorter()
        for cid_h in sorted(affected_dep_cids):
            topo_sorter.add(cid_h, *sorted(direct_deps.get(cid_h, set()) & affected_dep_cids))
        try:
            topo_dep_cids = list(topo_sorter.static_order())
        except CycleError:
            return None
        affected_concept_closure = {target_cid, *topo_dep_cids}

        # 2. Collect ALL active non-concept callers (wormhole-bound + plain SymbolicMechanism + basis_terms AST)
        eff_target_dom = (
            target_domain_override
            if (target_domain_override and target_domain_override != "*")
            else obs.domain
        )
        patch_targets_set = set(external_patch.target_node_ids) if external_patch is not None else set()
        has_patch_caller_expr = bool(
            external_patch is not None and (external_patch.proposed_expression or external_patch.basis_terms)
        )

        # Each entry in `caller_records`: dict with precomputed caller metadata & observation stacks
        caller_records: list[dict[str, Any]] = []
        total_hist_rows = 0
        primary_caller_nid: str | None = None
        any_non_wormhole_caller = False
        any_wormhole_caller = False
        caller_step_domains: list[tuple[int, str]] = []

        def _stack_batches(b_list: list[WorldObservation]) -> tuple[list[WorldObservation], np.ndarray, np.ndarray, list[int], list[float]] | None:
            b_use = (
                self._deduplicate_batches(b_list)
                if self.u4_empowered_mode or self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
                else [b for b in b_list if b.x_rows]
            )
            if not b_use:
                return None
            if self.u4_empowered_mode:
                # Use the same per-input sufficient statistics as fit_joint_shared_mechanism.
                # Keep batch boundaries for the production verifier and reference-domain selection.
                if any(b.feature_names != b_use[0].feature_names for b in b_use):
                    return None
                x = np.vstack([b.x_rows for b in b_use])
                y = np.concatenate([b.y_values for b in b_use])
                sigma = np.concatenate([np.full(len(b.x_rows), compute_observation_noise_scale(
                    b, noise_scale_ratio=self.public_noise_scale_ratio)) for b in b_use])
                first, means, scales = _unique_input_support(x, y, sigma)
                pooled = []
                offset = 0
                for batch in b_use:
                    end = offset + len(batch.x_rows)
                    mask = (first >= offset) & (first < end)
                    if np.any(mask):
                        pooled.append(replace(batch, x_rows=tuple(map(tuple, x[first[mask]])),
                                              y_values=tuple(means[mask])))
                    offset = end
                return pooled, means, 1.0 / scales, [len(b.x_rows) for b in pooled], [b.tolerance for b in pooled]
            y_list: list[np.ndarray] = []
            w_list: list[np.ndarray] = []
            lens: list[int] = []
            tols: list[float] = []
            for b_m in b_use:
                n_r = len(b_m.x_rows)
                y_list.append(np.asarray(b_m.y_values, dtype=float))
                tol_m = max(float(b_m.tolerance), 1e-5)
                if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE:
                    sig_m = compute_observation_noise_scale(b_m, noise_scale_ratio=self.public_noise_scale_ratio)
                    w_list.append(np.full(n_r, 1.0 / sig_m, dtype=float))
                else:
                    w_list.append(np.full(n_r, 1.0 / (tol_m * math.sqrt(max(1, n_r))), dtype=float))
                lens.append(n_r)
                tols.append(tol_m)
            return b_use, np.concatenate(y_list), np.concatenate(w_list), lens, tols

        # Optional proposed replacement caller on `eff_target_dom` from `external_patch`
        if has_patch_caller_expr and external_patch is not None:
            try:
                p_dom, p_fnames, p_batches_raw = self._resolve_patch_target_domain_and_batches(
                    theory, obs, external_patch, include_unresolved=True
                )
            except ValueError:
                return None
            p_guard = list(external_patch.proposed_guard or ())
            p_rmap = dict(external_patch.feature_role_map)
            if set(p_rmap.values()) - set(p_fnames):
                return None
            p_batches_filtered: list[WorldObservation] = []
            for b_p in p_batches_raw:
                rows_p = np.asarray(b_p.x_rows, dtype=float)
                mask_p = evaluate_scope_guard_mask(p_guard, b_p.feature_names, rows_p, feature_role_map=p_rmap)
                if np.any(mask_p):
                    p_batches_filtered.append(
                        replace(
                            b_p,
                            x_rows=tuple(map(tuple, rows_p[mask_p])),
                            y_values=tuple(np.asarray(b_p.y_values, dtype=float)[mask_p]),
                        )
                    )
            stacked_p = _stack_batches(p_batches_filtered)
            if stacked_p is None:
                return None
            b_use_p, y_vec_p, w_vec_p, b_lens_p, b_tols_p = stacked_p
            if any(b.feature_names != p_fnames for b in b_use_p):
                return None
            x_cat_p = np.vstack([np.asarray(b.x_rows, dtype=float).reshape(len(b.x_rows), len(p_fnames)) for b in b_use_p])
            exec_ctx_p = theory.execution_context(
                domain=p_dom,
                node_id=(external_patch.target_node_ids[0] if external_patch.target_node_ids else None),
            )
            any_non_wormhole_caller = True
            earliest_p = min((int(b.step_index) for b in b_use_p), default=0)
            caller_step_domains.append((earliest_p, p_dom))
            if external_patch.proposed_expression:
                try:
                    p_mech = SymbolicMechanism(
                        external_patch.proposed_expression,
                        external_patch.linear_parameters,
                        external_patch.nonlinear_parameters,
                        external_patch.parameter_constraints,
                        parameter_values={
                            **{lp: 0.0 for lp in external_patch.linear_parameters},
                            **{
                                np_k: float(
                                    0.5
                                    * (
                                        (-10.0 if external_patch.parameter_constraints.get(np_k, (None, None))[0] is None else float(external_patch.parameter_constraints[np_k][0]))  # type: ignore[index]
                                        + (10.0 if external_patch.parameter_constraints.get(np_k, (None, None))[1] is None else float(external_patch.parameter_constraints[np_k][1]))  # type: ignore[index]
                                    )
                                )
                                for np_k in external_patch.nonlinear_parameters
                            },
                        },
                    )
                except ValueError:
                    return None
                free_v = set(extract_basis_variables([p_mech.expression])) - (
                    set(p_mech.linear_parameters) | set(p_mech.nonlinear_parameters)
                )
                if free_v - (set(p_fnames) | set(p_rmap.keys())):
                    return None
                caller_records.append(
                    {
                        "kind": "symbolic_ast",
                        "is_proposed_replacement": True,
                        "node": None,
                        "domain": p_dom,
                        "feature_names": p_fnames,
                        "role_map": p_rmap,
                        "guard": p_guard,
                        "fit_batches": p_batches_filtered,
                        "mechanism": p_mech,
                        "x_env": build_feature_env(p_fnames, x_cat_p, p_rmap),
                        "x_cat": x_cat_p,
                        "param_bindings": exec_ctx_p["parameter_bindings"],
                        "y_vec": y_vec_p,
                        "w_vec": w_vec_p,
                        "b_lens": b_lens_p,
                        "b_tols": b_tols_p,
                    }
                )
            else:
                p_terms = list(external_patch.basis_terms)
                if set(extract_basis_variables(p_terms)) - (set(p_fnames) | set(p_rmap.keys())):
                    return None
                caller_records.append(
                    {
                        "kind": "basis_ast",
                        "is_proposed_replacement": True,
                        "node": None,
                        "domain": p_dom,
                        "feature_names": p_fnames,
                        "role_map": p_rmap,
                        "guard": p_guard,
                        "basis_terms": p_terms,
                        "x_cat": x_cat_p,
                        "param_bindings": exec_ctx_p["parameter_bindings"],
                        "y_vec": y_vec_p,
                        "w_vec": w_vec_p,
                        "b_lens": b_lens_p,
                        "b_tols": b_tols_p,
                    }
                )

        verify_callers = None
        if self.u4_empowered_mode and any(n.metadata.get("shared_dependency_evidence") for n in theory.nodes.values()):
            verify_callers = set(compute_selective_propagation_sets(theory, target_cid)["b_verify_node_ids"])
        # Track historical donor support components ONCE across all callers in the cascade (preventing
        # cross-caller double counting of exact replays or multi-node explanation paths).
        dedup_casc_hist = bool(self.u4_empowered_mode or self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE)
        comp_map_casc: dict[str, int] | None = None
        seen_casc_comps: set[int | str] = set()
        for nd in theory.active_nodes():
            if nd.layer_role == "concept":
                continue
            if has_patch_caller_expr and (nd.node_id in patch_targets_set or (not patch_targets_set and nd.domain == eff_target_dom)):
                continue
            trans_c = set(theory._transitive_called_concepts(extract_node_called_concepts(nd)))
            # A witnessed dependent without an executable concept call needs reverification
            # in evaluate_candidate. It contributes no shared parameter to the fit.
            if not (trans_c & affected_concept_closure) or (verify_callers is not None and nd.node_id not in verify_callers):
                continue

            dom_batches = [
                obl.observation
                for obl in theory.obligations.values()
                if obl.evidence_id != obs.evidence_id
                and obl.domain == nd.domain
                and (
                    (obl.ever_validated and obl.epistemic_status in {"explained", "reinterpreted"} and nd.node_id in obl.explanation_path)
                    or (external_patch is not None and nd.domain == eff_target_dom and obl.epistemic_status in {"unresolved", "refuted"})
                )
                and obl.observation.x_rows
            ]
            if nd.domain == obs.domain and not (has_patch_caller_expr and eff_target_dom == obs.domain):
                dom_batches = [*dom_batches, obs]
                primary_caller_nid = nd.node_id
            elif dom_batches:
                if dedup_casc_hist:
                    if comp_map_casc is None:
                        if _casc_comp_cache is not None and "comp_map" in _casc_comp_cache:
                            comp_map_casc = _casc_comp_cache["comp_map"]
                            obs_casc_comp = _casc_comp_cache.get("obs_comp")
                        else:
                            all_obl_list = list(theory.obligations.values())
                            casc_reps = measurement_component_representatives(
                                [obs, *(o.observation for o in all_obl_list)]
                            )
                            obs_casc_comp = casc_reps.get(0)
                            comp_map_casc = {
                                str(o.evidence_id): casc_reps[idx + 1]
                                for idx, o in enumerate(all_obl_list)
                                if (idx + 1) in casc_reps
                            }
                            if _casc_comp_cache is not None:
                                _casc_comp_cache["comp_map"] = comp_map_casc
                                _casc_comp_cache["obs_comp"] = obs_casc_comp
                        if obs_casc_comp is not None:
                            seen_casc_comps.add(obs_casc_comp)
                    for b in dom_batches:
                        ck: int | str = comp_map_casc.get(str(b.evidence_id), str(b.evidence_id))
                        if ck not in seen_casc_comps:
                            seen_casc_comps.add(ck)
                            total_hist_rows += len(b.x_rows)
                else:
                    total_hist_rows += sum(len(b.x_rows) for b in dom_batches)
            if not dom_batches:
                continue

            stacked = _stack_batches(dom_batches)
            if stacked is None:
                continue
            b_use, y_vec, w_vec, b_lens, b_tols = stacked
            earliest_s = min((int(b.step_index) for b in b_use), default=int(nd.metadata.get("created_step", 0)))
            caller_step_domains.append((earliest_s, nd.domain))
            exec_ctx_nd = theory.execution_context(domain=nd.domain, node_id=nd.node_id)

            b_wid = nd.metadata.get("bound_wormhole_id")
            wh = theory.wormholes.get(str(b_wid)) if b_wid is not None else None
            direct_called = extract_called_concepts(nd.basis_terms)
            if (
                wh is not None
                and theory._effective_wormhole_status(wh) != "revoked"
                and nd.metadata.get("symbolic_mechanism") is None
                and len(direct_called) == 1
                and direct_called[0] in active_c
            ):
                top_cid = direct_called[0]
                top_c = active_c[top_cid]
                k_top = len(top_c.input_roles)
                r_top = tuple(f"__r{i}" for i in range(k_top))
                try:
                    d_to_tf, _, sc_m, sh_m = resolve_canonical_wormhole_bindings(
                        top_c.input_roles, r_top, wh.input_mapping, node_id=nd.node_id
                    )
                    z_rows_list: list[np.ndarray] = []
                    for b_m in b_use:
                        xb_m = np.asarray(b_m.x_rows, dtype=float).reshape(len(b_m.x_rows), len(b_m.feature_names))
                        cols_z = [
                            float(sc_m[sv]) * xb_m[:, b_m.feature_names.index(d_to_tf[sv])] + float(sh_m[sv])
                            for sv in top_c.input_roles
                        ]
                        z_rows_list.append(np.column_stack(cols_z))
                except (KeyError, ValueError, TypeError):
                    return None
                any_wormhole_caller = True
                raw_x0_wh = (
                    np.concatenate([
                        np.asarray(b_m.x_rows, dtype=float).reshape(len(b_m.x_rows), len(b_m.feature_names))[:, b_m.feature_names.index(d_to_tf[top_c.input_roles[0]])]
                        for b_m in b_use
                    ])
                    if (self.u4_empowered_mode and top_c.input_roles)
                    else None
                )
                caller_records.append(
                    {
                        "kind": "wormhole",
                        "is_proposed_replacement": False,
                        "node": nd,
                        "wormhole": wh,
                        "domain": nd.domain,
                        "top_cid": top_cid,
                        "top_roles": top_c.input_roles,
                        "z_mat": np.vstack(z_rows_list),
                        "raw_x0": raw_x0_wh,
                        "sc0_init": float(sc_m[top_c.input_roles[0]]) if top_c.input_roles else 1.0,
                        "sh0_val": float(sh_m[top_c.input_roles[0]]) if top_c.input_roles else 0.0,
                        "has_shift": bool(abs(float(wh.output_mapping.get("shift", 0.0))) > 1e-9 or (self.u4_empowered_mode and len(y_vec) >= 4)),
                        "param_bindings": exec_ctx_nd["parameter_bindings"],
                        "y_vec": y_vec,
                        "w_vec": w_vec,
                        "b_lens": b_lens,
                        "b_tols": b_tols,
                    }
                )
            else:
                any_non_wormhole_caller = True
                fnames_nd = b_use[-1].feature_names
                if any(b.feature_names != fnames_nd for b in b_use):
                    return None
                x_cat_nd = np.vstack([np.asarray(b.x_rows, dtype=float).reshape(len(b.x_rows), len(fnames_nd)) for b in b_use])
                rmap_nd = theory._effective_role_map(nd, nd.domain)
                sym_raw = nd.metadata.get("symbolic_mechanism")
                if sym_raw is not None:
                    mech_nd = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
                    caller_records.append(
                        {
                            "kind": "symbolic_ast",
                            "is_proposed_replacement": False,
                            "node": nd,
                            "domain": nd.domain,
                            "feature_names": fnames_nd,
                            "role_map": rmap_nd,
                            "guard": list(nd.scope_guard),
                            "fit_batches": dom_batches,
                            "mechanism": mech_nd,
                            "x_env": build_feature_env(fnames_nd, x_cat_nd, rmap_nd),
                            "x_cat": x_cat_nd,
                            "param_bindings": exec_ctx_nd["parameter_bindings"],
                            "y_vec": y_vec,
                            "w_vec": w_vec,
                            "b_lens": b_lens,
                            "b_tols": b_tols,
                        }
                    )
                else:
                    caller_records.append(
                        {
                            "kind": "basis_ast",
                            "is_proposed_replacement": False,
                            "node": nd,
                            "domain": nd.domain,
                            "feature_names": fnames_nd,
                            "role_map": rmap_nd,
                            "guard": list(nd.scope_guard),
                            "basis_terms": list(nd.basis_terms),
                            "x_cat": x_cat_nd,
                            "param_bindings": exec_ctx_nd["parameter_bindings"],
                            "y_vec": y_vec,
                            "w_vec": w_vec,
                            "b_lens": b_lens,
                            "b_tols": b_tols,
                        }
                    )

        if not caller_records:
            return None
        if external_patch is None and primary_caller_nid is None:
            return None

        ref_domain = select_canonical_reference_domain(caller_step_domains)
        body_has_free_scale = self._concept_body_has_free_multiplicative_scale(
            body_try, c_orig.input_roles, p_names_try, p_bounds_try, active_c
        )

        total_rows_all = sum(int(rec["y_vec"].shape[0]) for rec in caller_records)

        # Stage U4 opt-in: jointly optimize caller nonlinear params (`loc_s`, etc.) and `obs.domain` wormhole `sx0`
        extra_theta_specs: list[tuple[int, str, str, float, float, float]] = []
        extra_by_rec: dict[int, list[tuple[int, str, str]]] = {}
        n_c_params = len(p_names_try)
        if self.u4_empowered_mode:
            for r_idx, rec in enumerate(caller_records):
                if rec["kind"] == "symbolic_ast" and (rec.get("is_proposed_replacement") or rec["domain"] == obs.domain):
                    mech_r: SymbolicMechanism = rec["mechanism"]
                    wh_sx0_seed: float | None = None
                    if rec.get("is_proposed_replacement"):
                        for nd_ex in theory.active_nodes(rec["domain"]):
                            b_wid_ex = nd_ex.metadata.get("bound_wormhole_id")
                            if b_wid_ex and str(b_wid_ex) in theory.wormholes:
                                sc_ex = (theory.wormholes[str(b_wid_ex)].input_mapping or {}).get("scales") or {}
                                if "__r0" in sc_ex:
                                    wh_sx0_seed = float(sc_ex["__r0"])
                                    break
                                wh_sx0_seed = 1.0
                                break
                    for np_k in mech_r.nonlinear_parameters:
                        lo_c, hi_c = mech_r.parameter_constraints.get(np_k, (None, None))
                        lo_v = -20.0 if lo_c is None else float(lo_c)
                        hi_v = 20.0 if hi_c is None else float(hi_c)
                        if wh_sx0_seed is not None and lo_v <= wh_sx0_seed <= hi_v:
                            seed_v = wh_sx0_seed
                        elif np_k in mech_r.parameter_values and not rec.get("is_proposed_replacement"):
                            seed_v = float(mech_r.parameter_values[np_k])
                        else:
                            seed_v = 1.0 if (lo_v <= 1.0 <= hi_v) else 0.5 * (lo_v + hi_v)
                        pos_t = n_c_params + len(extra_theta_specs)
                        extra_theta_specs.append((r_idx, "symbolic_nl", np_k, lo_v, hi_v, float(np.clip(seed_v, lo_v, hi_v))))
                        extra_by_rec.setdefault(r_idx, []).append((pos_t, "symbolic_nl", np_k))
                elif (
                    rec["kind"] == "wormhole"
                    and (rec["domain"] == obs.domain or (effective_operation == "Generalize" and len(rec["y_vec"]) <= 8))
                    and rec["domain"] != ref_domain
                    and rec.get("raw_x0") is not None
                    and len(extra_theta_specs) < 6
                ):
                    pos_t = n_c_params + len(extra_theta_specs)
                    extra_theta_specs.append((r_idx, "wormhole_sx0", "__r0", 0.25, 4.0, float(np.clip(rec["sc0_init"], 0.25, 4.0))))
                    extra_by_rec.setdefault(r_idx, []).append((pos_t, "wormhole_sx0", "__r0"))

        def _eval_joint_cascade(theta: np.ndarray) -> tuple[np.ndarray, float, list[dict[str, Any]]] | None:
            p_dict = {p_names_try[i]: float(theta[i]) for i in range(n_c_params)}
            try:
                c_trial = ConceptContract(
                    concept_id=target_cid,
                    version=c_orig.version + 1,
                    input_roles=c_orig.input_roles,
                    output_role=c_orig.output_role,
                    body_ir=body_try,
                    parameter_names=p_names_try,
                    parameter_values=p_dict,
                    parameter_constraints={k_p: (v_p[0], v_p[1]) for k_p, v_p in p_bounds_try.items()},
                    parameter_scopes=dict(c_orig.parameter_scopes),
                    dependency_concept_versions=dict(c_orig.dependency_concept_versions),
                    applicability_guard=c_orig.applicability_guard,
                    epistemic_status="active" if c_orig.epistemic_status not in {"semantically_verified", "transfer_validated"} else c_orig.epistemic_status,
                )
            except ValueError:
                return None

            reg_trial = dict(active_c)
            reg_trial[target_cid] = c_trial
            for cid_h in topo_dep_cids:
                ch_obj = reg_trial[cid_h]
                reg_trial[cid_h] = replace(
                    ch_obj,
                    version=ch_obj.version + 1,
                    dependency_concept_versions={
                        d_k: reg_trial[d_k].version for d_k in ch_obj.dependency_concept_versions
                    },
                )

            res_all: list[np.ndarray] = []
            max_r_all = 0.0
            updates_out: list[dict[str, Any]] = []

            for r_idx, rec in enumerate(caller_records):
                kind = rec["kind"]
                y_vec = rec["y_vec"]
                w_vec = rec["w_vec"]
                b_lens = rec["b_lens"]
                b_tols = rec["b_tols"]
                p_binds = rec["param_bindings"]
                rec_extras = extra_by_rec.get(r_idx, ())

                if kind == "wormhole":
                    top_cid = rec["top_cid"]
                    top_roles = rec["top_roles"]
                    z_mat = rec["z_mat"]
                    sx0_opt_v: float | None = None
                    for pos_t, ex_kind, _ in rec_extras:
                        if ex_kind == "wormhole_sx0":
                            sx0_opt_v = float(theta[pos_t])
                            z_mat = z_mat.copy()
                            z_mat[:, 0] = sx0_opt_v * rec["raw_x0"] + float(rec["sh0_val"])
                    call_s = f"{top_cid}(" + ", ".join(top_roles) + ")"
                    z_env = {top_roles[i]: z_mat[:, i] for i in range(len(top_roles))}
                    try:
                        g_m = np.asarray(
                            np.broadcast_to(
                                evaluate_basis_term(
                                    call_s,
                                    z_env,
                                    strict=True,
                                    concept_registry=reg_trial,
                                    concept_param_bindings=p_binds,
                                ),
                                (z_mat.shape[0],),
                            ),
                            dtype=float,
                        )
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        return None
                    if not np.all(np.isfinite(g_m)):
                        return None
                    if body_has_free_scale and rec["domain"] == ref_domain:
                        sy_m = 1.0
                        if rec["has_shift"]:
                            w_sq = w_vec ** 2
                            ty_m = float(np.sum((y_vec - g_m) * w_sq) / max(1e-12, float(np.sum(w_sq))))
                        else:
                            ty_m = 0.0
                    elif not rec["has_shift"]:
                        gw = g_m * w_vec
                        den = float(np.dot(gw, gw))
                        if den < 1e-12:
                            return None
                        sy_m = float(np.dot(gw, y_vec * w_vec) / den)
                        ty_m = 0.0
                    else:
                        if float(np.std(g_m)) < 1e-10:
                            return None
                        phi_m = np.column_stack([g_m * w_vec, w_vec])
                        sol_m = np.linalg.lstsq(phi_m, y_vec * w_vec, rcond=None)[0]
                        sy_m, ty_m = float(sol_m[0]), float(sol_m[1])
                    if abs(sy_m) < 1e-6 or not (math.isfinite(sy_m) and math.isfinite(ty_m)):
                        return None
                    pred_m = sy_m * g_m + ty_m
                    diff_m = pred_m - y_vec
                    res_all.append(diff_m * w_vec)
                    splits_m = np.split(diff_m, np.cumsum(b_lens[:-1]))
                    rmses_m = [float(np.sqrt(np.mean(s**2))) for s in splits_m]
                    max_r_all = max(max_r_all, max(rm / tl for rm, tl in zip(rmses_m, b_tols)))
                    upd_wh: dict[str, Any] = {"kind": "wormhole", "sy": sy_m, "ty": ty_m, "max_rmse": max(rmses_m)}
                    if sx0_opt_v is not None:
                        upd_wh["sx0"] = sx0_opt_v
                    updates_out.append(upd_wh)

                elif kind == "symbolic_ast":
                    mech: SymbolicMechanism = rec["mechanism"]
                    x_env = rec["x_env"]
                    nl_fixed = {np_k: float(mech.parameter_values.get(np_k, 1.0)) for np_k in mech.nonlinear_parameters}
                    for pos_t, ex_kind, np_k in rec_extras:
                        if ex_kind == "symbolic_nl":
                            nl_fixed[np_k] = float(theta[pos_t])
                    lin_names = mech.linear_parameters
                    base_env = {**x_env, **nl_fixed, **dict.fromkeys(lin_names, 0.0)}
                    try:
                        offset = np.asarray(
                            np.broadcast_to(
                                evaluate_basis_term(
                                    mech.expression,
                                    base_env,
                                    strict=True,
                                    concept_registry=reg_trial,
                                    concept_param_bindings=p_binds,
                                ),
                                y_vec.shape,
                            ),
                            dtype=float,
                        )
                        if lin_names:
                            cols = [
                                np.asarray(
                                    np.broadcast_to(
                                        evaluate_basis_term(
                                            mech.expression,
                                            {**base_env, lp_k: 1.0},
                                            strict=True,
                                            concept_registry=reg_trial,
                                            concept_param_bindings=p_binds,
                                        ),
                                        y_vec.shape,
                                    ),
                                    dtype=float,
                                )
                                - offset
                                for lp_k in lin_names
                            ]
                            design = np.column_stack(cols)
                            lin_lo = np.asarray(
                                [-np.inf if mech.parameter_constraints.get(lp_k, (None, None))[0] is None else float(mech.parameter_constraints[lp_k][0]) for lp_k in lin_names],  # type: ignore[index]
                                dtype=float,
                            )
                            lin_hi = np.asarray(
                                [np.inf if mech.parameter_constraints.get(lp_k, (None, None))[1] is None else float(mech.parameter_constraints[lp_k][1]) for lp_k in lin_names],  # type: ignore[index]
                                dtype=float,
                            )
                            lin_free = lin_lo < lin_hi
                            lin_vals = lin_lo.copy()
                            rhs_t = y_vec - offset - design[:, ~lin_free] @ lin_vals[~lin_free]
                            if np.any(lin_free):
                                d_free = design[:, lin_free] * w_vec[:, None]
                                t_free = rhs_t * w_vec
                                if np.any(np.isfinite(lin_lo[lin_free])) or np.any(np.isfinite(lin_hi[lin_free])):
                                    sol_l = lsq_linear(d_free, t_free, bounds=(lin_lo[lin_free], lin_hi[lin_free]), method="bvls")
                                    if not sol_l.success:
                                        return None
                                    lin_vals[lin_free] = sol_l.x
                                else:
                                    lin_vals[lin_free] = np.linalg.lstsq(d_free, t_free, rcond=None)[0]
                            fitted_pvals = {**nl_fixed, **dict(zip(lin_names, map(float, lin_vals)))}
                            pred_m = offset + design @ lin_vals
                        else:
                            fitted_pvals = dict(nl_fixed)
                            pred_m = offset
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                        return None
                    if not np.all(np.isfinite(pred_m)):
                        return None
                    diff_m = pred_m - y_vec
                    res_all.append(diff_m * w_vec)
                    splits_m = np.split(diff_m, np.cumsum(b_lens[:-1]))
                    rmses_m = [float(np.sqrt(np.mean(s**2))) for s in splits_m]
                    max_r_all = max(max_r_all, max(rm / tl for rm, tl in zip(rmses_m, b_tols)))
                    updates_out.append(
                        {"kind": "symbolic_ast", "parameter_values": fitted_pvals, "max_rmse": max(rmses_m)}
                    )

                else:
                    try:
                        phi_m = evaluate_basis_matrix(
                            rec["basis_terms"],
                            rec["feature_names"],
                            rec["x_cat"],
                            feature_role_map=rec["role_map"],
                            strict=True,
                            concept_registry=reg_trial,
                            concept_param_bindings=p_binds,
                        )
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        return None
                    if not np.all(np.isfinite(phi_m)):
                        return None
                    w_sol = _weighted_ridge_solve(phi_m, y_vec, sample_weights=w_vec**2)
                    pred_m = phi_m @ w_sol
                    diff_m = pred_m - y_vec
                    res_all.append(diff_m * w_vec)
                    splits_m = np.split(diff_m, np.cumsum(b_lens[:-1]))
                    rmses_m = [float(np.sqrt(np.mean(s**2))) for s in splits_m]
                    max_r_all = max(max_r_all, max(rm / tl for rm, tl in zip(rmses_m, b_tols)))
                    updates_out.append(
                        {"kind": "basis_ast", "weights": [float(v) for v in w_sol], "max_rmse": max(rmses_m)}
                    )

            return np.concatenate(res_all), max_r_all, updates_out

        max_accept_ratio = 1.0 if external_patch is not None else 0.96
        use_nll_casc = self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
        best_cascade: tuple[float, dict[str, float], list[dict[str, Any]]] | None = None
        best_casc_key: tuple[int, float] | None = None

        # Direct, parameter-free callers are exactly the shared fitter's task interface.
        # Mixed AST callers and projected wormhole parameters still require the cascade.
        direct_datasets = {}
        direct_role_maps = {}
        if self.u4_empowered_mode and p_names_try and self.public_noise_scale_ratio == DEFAULT_PUBLIC_NOISE_SCALE_RATIO:
            for rec in caller_records:
                mech = rec.get("mechanism")
                if (mech is None or mech.linear_parameters or mech.nonlinear_parameters or rec["param_bindings"]
                        or rec["domain"] in direct_datasets):
                    break
                wrapper = self._affine_concept_caller(mech, target_cid, rec["role_map"])
                if wrapper is None or len(wrapper[0]) != len(c_orig.input_roles) or wrapper[1:] != (1.0, 0.0):
                    break
                direct_datasets[rec["domain"]] = rec["fit_batches"]
                direct_role_maps[rec["domain"]] = dict(zip(c_orig.input_roles, wrapper[0], strict=True))

        all_direct = len(direct_datasets) == len(caller_records)
        min_rows = len(p_names_try) + (1 if all_direct else len(caller_records) + 2)
        if external_patch is None and total_rows_all < min_rows:
            return None
        if all_direct:
            fit = fit_joint_shared_mechanism(
                direct_datasets, body_try, p_names_try, param_bounds=p_bounds_try, param_init=p_seed_try,
                feature_role_maps=direct_role_maps, concept_registry=active_c,
            )
            if fit["ok"]:
                fitted = fit["shared_params"]
                ev = _eval_joint_cascade(np.asarray([fitted[p] for p in p_names_try]))
                if ev is not None and ev[1] <= max_accept_ratio:
                    best_cascade = (ev[1], fitted, ev[2])
        elif not p_names_try and not extra_theta_specs:
            ev0 = _eval_joint_cascade(np.empty(0, dtype=float))
            if ev0 is not None and math.isfinite(ev0[1]) and ev0[1] <= max_accept_ratio:
                best_cascade = (ev0[1], {}, ev0[2])
        else:
            lo_list = [p_bounds_try[p][0] for p in p_names_try] + [sp[3] for sp in extra_theta_specs]
            hi_list = [p_bounds_try[p][1] for p in p_names_try] + [sp[4] for sp in extra_theta_specs]
            lo_vec = np.asarray(lo_list, dtype=float)
            hi_vec = np.asarray(hi_list, dtype=float)
            lo_vec, hi_vec = np.minimum(lo_vec, hi_vec), np.maximum(lo_vec, hi_vec)
            hi_vec = np.where(hi_vec <= lo_vec + 1e-4, lo_vec + 1e-3, hi_vec)
            eps_b = np.minimum(1e-5, 0.25 * (hi_vec - lo_vec))
            seed_vals = [
                (
                    float(c_orig.parameter_values[p])
                    if (self.u4_empowered_mode and p in c_orig.parameter_values)
                    else (
                        0.5 * float(lo_vec[idx] + hi_vec[idx])
                        if self.u4_empowered_mode
                        else p_seed_try.get(p, 0.5 * float(lo_vec[idx] + hi_vec[idx]))
                    )
                )
                for idx, p in enumerate(p_names_try)
            ] + [sp[5] for sp in extra_theta_specs]
            if not (np.all(np.isfinite(lo_vec)) and np.all(np.isfinite(hi_vec)) and np.all(lo_vec < hi_vec)):
                return None
            seed_vec = np.clip(np.asarray(seed_vals, dtype=float), lo_vec + eps_b, hi_vec - eps_b)

            def _res_joint(theta: np.ndarray) -> np.ndarray:
                ev = _eval_joint_cascade(theta)
                if ev is None:
                    return np.full(total_rows_all, 1e3, dtype=float)
                return ev[0]

            start_candidates = [seed_vec, np.clip(seed_vec * 0.4, lo_vec + eps_b, hi_vec - eps_b), np.clip(seed_vec * 2.2, lo_vec + eps_b, hi_vec - eps_b)]
            if self.u4_empowered_mode:
                cont_vals = [
                    (
                        float(c_orig.parameter_values[p])
                        if p in c_orig.parameter_values
                        else (lo_vec[idx] + 0.08 * (hi_vec[idx] - lo_vec[idx]) if lo_vec[idx] >= 0.0 and lo_vec[idx] <= 1e-6 else 0.5 * float(lo_vec[idx] + hi_vec[idx]))
                    )
                    for idx, p in enumerate(p_names_try)
                ] + [1.0 if sp[1] == "wormhole_sx0" else sp[5] for sp in extra_theta_specs]
                start_candidates.insert(0, np.clip(np.asarray(cont_vals, dtype=float), lo_vec + eps_b, hi_vec - eps_b))
            if external_patch is not None:
                start_candidates.append(np.clip(0.5 * (lo_vec + hi_vec), lo_vec + eps_b, hi_vec - eps_b))
            joint_nfev = max(140, 40 * len(lo_vec)) if (self.u4_empowered_mode and external_patch is not None) else (140 if external_patch is not None else 75)
            for s_init in start_candidates:
                opt = least_squares(_res_joint, s_init, bounds=(lo_vec, hi_vec), max_nfev=joint_nfev)
                ev_opt = _eval_joint_cascade(opt.x)
                if ev_opt is None or not math.isfinite(ev_opt[1]) or ev_opt[1] > max_accept_ratio:
                    continue
                p_opt = {p_names_try[i]: float(opt.x[i]) for i in range(n_c_params)}
                c_key = (0, float(np.sum(ev_opt[0] ** 2))) if use_nll_casc else (0, ev_opt[1])
                if best_cascade is None or best_casc_key is None or c_key < best_casc_key:
                    best_cascade = (ev_opt[1], p_opt, ev_opt[2])
                    best_casc_key = c_key
                if (not use_nll_casc and best_cascade[0] <= 0.15) or (self.u4_empowered_mode and best_cascade[0] <= 0.18):
                    break

        if best_cascade is None:
            return None

        _, win_p_opt, win_updates = best_cascade
        cand_th = theory.clone()
        attach_u3_meta = bool(theory.generation_index > 0 or theory.lineage_id)
        ref_gauge = (
            build_reference_gauge(
                ref_domain,
                pin_input_scale=True,
                pin_output_scale=True,
            )
            if body_has_free_scale
            else {}
        )
        joint_rec = cand_th.verification_receipts.record(
            "external_concept_patch" if external_patch is not None else "host_concept_minted",
            evidence_id=obs.evidence_id,
            candidate_id=f"concept:{target_cid}",
            concept_id=target_cid,
            minted_by="external_proposer" if external_patch is not None else (c_orig.minted_by or "host"),
            requested_operation=requested_operation,
            effective_operation=effective_operation,
        )
        c_next = ConceptContract(
            concept_id=target_cid,
            version=c_orig.version + 1,
            input_roles=c_orig.input_roles,
            output_role=c_orig.output_role,
            body_ir=body_try,
            parameter_names=p_names_try,
            parameter_values=win_p_opt,
            parameter_constraints={k_p: (v_p[0], v_p[1]) for k_p, v_p in p_bounds_try.items()},
            parameter_scopes=dict(c_orig.parameter_scopes),
            dependency_concept_versions=dict(c_orig.dependency_concept_versions),
            applicability_guard=c_orig.applicability_guard,
            epistemic_status="active" if len(caller_records) >= 2 else "transfer_validated",
            source_evidence_ids=tuple(dict.fromkeys([*c_orig.source_evidence_ids, obs.evidence_id])),
            source_wormhole_ids=c_orig.source_wormhole_ids,
            reference_gauge=ref_gauge,
            introduced_generation=c_orig.introduced_generation,
            scope_tier=c_orig.scope_tier,
            lifecycle_state="active",
            minted_by=(c_orig.minted_by or ("external_proposer" if external_patch is not None else "host")) if attach_u3_meta else c_orig.minted_by,
            metadata=deepcopy(c_orig.metadata),
        )
        cand_th.revise_concept_version(target_cid, c_next, auto_upgrade_dependents=True)
        live_c_after = cand_th.all_concept_contracts()

        demoted_parent_ids: list[str] = []
        created_primary_nid: str | None = None

        for rec, upd in zip(caller_records, win_updates):
            kind = rec["kind"]
            if kind == "wormhole":
                nd_live = cand_th.nodes[rec["node"].node_id]
                b_wid = str(nd_live.metadata["bound_wormhole_id"])
                wh_live = cand_th.wormholes[b_wid]
                new_out = {"scale": float(upd["sy"]), "shift": float(upd["ty"])}
                new_in = deepcopy(wh_live.input_mapping)
                if "sx0" in upd:
                    sc_map = dict(new_in.get("scales") or {})
                    if abs(float(upd["sx0"]) - 1.0) > 1e-9:
                        sc_map["__r0"] = float(upd["sx0"])
                    else:
                        sc_map.pop("__r0", None)
                    new_in["scales"] = sc_map
                    nd_live.metadata["wormhole_input_mapping"] = deepcopy(new_in)
                nd_live.metadata["wormhole_output_mapping"] = deepcopy(new_out)
                cand_th.upsert_node(nd_live)
                src_live = cand_th.nodes[wh_live.source_node_id]
                cand_th.register_wormhole(
                    replace(
                        wh_live,
                        version=wh_live.version + 1,
                        source_node_version=src_live.version,
                        target_node_version=nd_live.version,
                        input_mapping=new_in,
                        output_mapping=new_out,
                        preservation_contract={
                            **wh_live.preservation_contract,
                            "guarantees_valid": True,
                            "requires_verification_receipt": True,
                            "hop_error_budget": float(upd["max_rmse"]),
                            "commutativity_error_bound": float(upd["max_rmse"]),
                            "empirical_transport_error": float(upd["max_rmse"]),
                            "certification_mode": "empirical_transport_only",
                            "commutativity_certified": False,
                            "certified_source_version": int(src_live.version),
                            "certified_target_version": int(nd_live.version),
                        },
                        verification_receipt_ids=[str(joint_rec)],
                        epistemic_status="validated",
                    )
                )
            elif rec.get("is_proposed_replacement") and external_patch is not None:
                p_dom = rec["domain"]
                demote_targets = (
                    [theory.nodes[t_id] for t_id in external_patch.target_node_ids if t_id in theory.nodes and theory.nodes[t_id].domain == p_dom]
                    if external_patch.target_node_ids
                    else list(theory.active_nodes(p_dom))
                )
                new_nid = self._next_node_id(theory, f"ext_{p_dom}")
                for old_t in demote_targets:
                    live_old = cand_th.nodes[old_t.node_id]
                    live_old.epistemic_status = "limiting_case"
                    live_old.limiting_case_of = new_nid
                    live_old.version += 1
                    cand_th.upsert_node(live_old)
                    demoted_parent_ids.append(old_t.node_id)
                meta_new: dict[str, Any] = {"tolerance": obs.tolerance, "created_step": obs.step_index}
                if kind == "symbolic_ast":
                    mech_fitted = replace(rec["mechanism"], parameter_values=dict(upd["parameter_values"]))
                    meta_new["symbolic_mechanism"] = mech_fitted.to_dict()
                    terms_new = [mech_fitted.expression]
                    weights_new: list[float] = []
                    param_names_set = set(mech_fitted.linear_parameters) | set(mech_fitted.nonlinear_parameters)
                else:
                    terms_new = list(rec["basis_terms"])
                    weights_new = list(upd["weights"])
                    param_names_set = set()
                called_new = cand_th._transitive_called_concepts(extract_called_concepts(terms_new))
                meta_new["bound_concept_versions"] = {
                    cid_u: live_c_after[cid_u].version for cid_u in called_new if cid_u in live_c_after
                }
                new_nd = TheoryNode(
                    node_id=new_nid,
                    domain=p_dom,
                    layer_role="abstract_principle" if effective_operation == "Generalize" else "mid_mechanism",
                    claim=external_patch.claim or f"{effective_operation} shared {target_cid} on {p_dom}",
                    basis_terms=terms_new,
                    weights=weights_new,
                    feature_role_map=dict(rec["role_map"]),
                    scope_guard=list(rec["guard"]),
                    causal_parents=[
                        rec["role_map"].get(v_n, v_n)
                        for v_n in extract_basis_variables(terms_new)
                        if v_n not in param_names_set
                    ],
                    child_node_ids=list(demoted_parent_ids),
                    version=1,
                    epistemic_status="active",
                    metadata=meta_new,
                )
                new_nd.lipschitz_bound = estimate_node_lipschitz_bound(
                    new_nd,
                    rec["x_cat"],
                    rec["feature_names"],
                    role_map=rec["role_map"],
                    concept_registry=live_c_after,
                    concept_param_bindings=rec["param_bindings"],
                )
                cand_th.upsert_node(new_nd)
                created_primary_nid = new_nid
            elif kind == "symbolic_ast":
                nd_live = cand_th.nodes[rec["node"].node_id]
                mech_fitted = replace(rec["mechanism"], parameter_values=dict(upd["parameter_values"]))
                nd_live.metadata["symbolic_mechanism"] = mech_fitted.to_dict()
                nd_live.lipschitz_bound = estimate_node_lipschitz_bound(
                    nd_live,
                    rec["x_cat"],
                    rec["feature_names"],
                    role_map=rec["role_map"],
                    concept_registry=live_c_after,
                    concept_param_bindings=rec["param_bindings"],
                )
                cand_th.upsert_node(nd_live)
            else:
                nd_live = cand_th.nodes[rec["node"].node_id]
                nd_live.weights = list(upd["weights"])
                nd_live.lipschitz_bound = estimate_node_lipschitz_bound(
                    nd_live,
                    rec["x_cat"],
                    rec["feature_names"],
                    role_map=rec["role_map"],
                    concept_registry=live_c_after,
                    concept_param_bindings=rec["param_bindings"],
                )
                cand_th.upsert_node(nd_live)

        cand_th.refresh_reverified_wormholes()
        cand_th.validate_graph_integrity()

        final_primary_nid = (
            created_primary_nid
            or primary_caller_nid
            or next((r["node"].node_id for r in caller_records if r.get("node") is not None), c_nid_map[target_cid])
        )
        if effective_operation == "AncestorReweight":
            return CandidateProposal(
                action="AncestorReweight",
                candidate_theory=cand_th,
                primary_node_id=final_primary_nid,
                parent_node_ids=[c_nid_map[target_cid]],
                k_free_target=len(p_names_try) + len(extra_theta_specs),
                donor_support_rows=total_hist_rows,
                requested_operation=requested_operation,
                effective_operation="AncestorReweight",
            )

        cert_parents = (
            [theory.nodes[d_id] for d_id in demoted_parent_ids]
            if demoted_parent_ids
            else ([theory.nodes[final_primary_nid]] if final_primary_nid in theory.nodes else [])
        )
        cert = build_conservative_extension_certificate(
            action="Generalize",
            prior_theory=theory,
            candidate_theory=cand_th,
            candidate_node=cand_th.nodes[final_primary_nid],
            parent_nodes=cert_parents,
            domain_obligations=list(theory.obligations.values()),
            new_obs=obs,
            initial_new_rmse=initial_rmse,
        )
        if _promotion_declined(theory, obs, cert):
            if external_patch is not None:
                raise ValueError(cert.reason)
            return None
        return CandidateProposal(
            action="Generalize",
            candidate_theory=cand_th,
            primary_node_id=final_primary_nid,
            parent_node_ids=([p.node_id for p in cert_parents] if cert_parents else [c_nid_map[target_cid]]),
            certificate=cert,
            k_free_target=len(p_names_try) + len(extra_theta_specs),
            donor_support_rows=total_hist_rows,
            requested_operation=requested_operation,
            effective_operation="Generalize",
        )

    def _propose_concept_refutation_cascade(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        explanation_path: list[str],
        initial_rmse: float,
        *,
        mode: str,
    ) -> list[CandidateProposal]:
        """`U2.2` / `G2` Dialectical Concept Refutation & Mixed-Caller Cascade (`U2-C` & `U2-D`)."""
        if not (self.concept_evolution_enabled and self.concept_refutation_cascade_enabled):
            return []
        if obs.is_interventional or not obs.x_rows or not explanation_path:
            return []
        active_c = theory.active_concept_index()
        if not active_c:
            return []

        seed_cids: list[str] = []
        for nid in explanation_path:
            nd = theory.nodes.get(nid)
            if nd is not None and nd.layer_role != "concept":
                for cid in theory._transitive_called_concepts(extract_node_called_concepts(nd)):
                    if cid in active_c and cid not in seed_cids:
                        seed_cids.append(cid)
        if not seed_cids:
            return []

        proposals: list[CandidateProposal] = []
        eff_op = "AncestorReweight" if mode == "parametric" else "Generalize"
        shared_casc_comp_cache: dict[str, Any] = {}

        for target_cid in seed_cids:
            c_orig = active_c[target_cid]
            if len(c_orig.input_roles) != 1 and (mode == "structural" or not c_orig.parameter_names):
                continue

            cand_templates: list[tuple[str, tuple[str, ...], dict[str, tuple[float, float]], dict[str, float]]] = []
            if mode == "parametric":
                if not c_orig.parameter_names:
                    continue
                b_map: dict[str, tuple[float, float]] = {}
                for pn in c_orig.parameter_names:
                    lo_p, hi_p = c_orig.parameter_constraints.get(pn, (-100.0, 100.0))
                    b_map[pn] = (-100.0 if lo_p is None else float(lo_p), 100.0 if hi_p is None else float(hi_p))
                cand_templates.append((c_orig.body_ir, c_orig.parameter_names, b_map, dict(c_orig.parameter_values)))
            else:
                if self.resolved_concept_proposal_mode == "open_dialectical":
                    continue
                p0_seed = float(c_orig.parameter_values.get("p0", 1.0))
                in0 = c_orig.input_roles[0]
                ext_candidates = [
                    (f"({in0} / (1.0 + p0 * {in0} + p1 * ({in0} ** 2)))", ("p0", "p1"), {"p0": (1e-3, 80.0), "p1": (1e-4, 80.0)}, {"p0": max(0.05, p0_seed), "p1": 0.15}),
                    (f"(({in0} / (1.0 + p0 * {in0})) + p1 * {in0})", ("p0", "p1"), {"p0": (1e-3, 80.0), "p1": (-25.0, 25.0)}, {"p0": max(0.05, p0_seed), "p1": -0.1}),
                    (f"(({in0} ** 2) / (1.0 + p0 * ({in0} ** 2)))", ("p0",), {"p0": (1e-3, 100.0)}, {"p0": max(0.05, p0_seed)}),
                    (f"({in0} * exp(-p0 * {in0}))", ("p0",), {"p0": (1e-3, 30.0)}, {"p0": 0.35}),
                    (f"({in0} / (1.0 + p0 * {in0}))", ("p0",), {"p0": (1e-3, 80.0)}, {"p0": 0.8}),
                ]
                if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE and self.external_proposer is None:
                    ext_candidates.extend([
                        (f"((1.0 - exp(-p0 * {in0})) * exp(-p1 * {in0}))", ("p0", "p1"), {"p0": (1e-3, 40.0), "p1": (1e-3, 30.0)}, {"p0": 1.2, "p1": 0.35}),
                        (f"(exp(-p0 * {in0}) - exp(-p1 * {in0}))", ("p0", "p1"), {"p0": (1e-3, 25.0), "p1": (1e-3, 40.0)}, {"p0": 0.25, "p1": 1.5}),
                        (f"(1.0 - exp(-p0 * {in0}))", ("p0",), {"p0": (1e-3, 40.0)}, {"p0": 1.0}),
                        (f"({in0} / sqrt(1.0 + p0 * ({in0} ** 2)))", ("p0",), {"p0": (1e-3, 80.0)}, {"p0": 1.0}),
                        (f"(1.0 - exp(-p0 * ({in0} ** 2)))", ("p0",), {"p0": (1e-3, 40.0)}, {"p0": 0.65}),
                    ])
                for b_ir, p_ns, p_bs, p_sd in ext_candidates:
                    if b_ir != c_orig.body_ir:
                        cand_templates.append((b_ir, p_ns, p_bs, p_sd))

            for body_try, p_names_try, p_bounds_try, p_seed_try in cand_templates:
                prop = self._joint_revise_shared_concept(
                    theory,
                    obs,
                    target_cid=target_cid,
                    body_try=body_try,
                    p_names_try=p_names_try,
                    p_bounds_try=p_bounds_try,
                    p_seed_try=p_seed_try,
                    requested_operation=eff_op,
                    effective_operation=eff_op,
                    initial_rmse=initial_rmse,
                    _casc_comp_cache=shared_casc_comp_cache,
                )
                if prop is not None:
                    proposals.append(prop)
        return proposals

    def _propose_invent_operator(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis | None = None,
        initial_rmse: float = float("inf"),
    ) -> list[CandidateProposal]:
        """`U2.2` Zero-token `InventOperator`: synthesize compact beyond-`L_0` `ConceptContract`s & `C_2(C_1)` compositions."""
        _ = diagnosis
        _ = initial_rmse
        if (
            not self.concept_evolution_enabled
            or "InventOperator" not in self.allowed_actions
            or self.resolved_concept_proposal_mode == "open_dialectical"
            or obs.is_interventional
            or not obs.x_rows
            or not obs.feature_names
        ):
            return []

        u4_cache = _U4_STEP_PROPOSAL_CACHE.get(id(self)) if self.u4_empowered_mode else None
        u4_cache_key = (
            ("invent_operator", id(theory), int(theory.theory_version), obs.evidence_id)
            if u4_cache is not None
            else None
        )
        if u4_cache is not None and u4_cache_key in u4_cache:
            return list(u4_cache[u4_cache_key])

        batches = self._patch_batches(theory, obs, include_unresolved=True)
        total_rows = sum(len(b.x_rows) for b in batches)
        if total_rows < 5:
            return []

        # Do not invent a nonlinear 1st-order concept when base `L_0` (linear or standard Generalize) already fits cleanly
        lin_terms, _ = _select_initial_linear_basis(obs)
        if _fit_basis_across_batches(lin_terms, batches)[2] <= 0.85:
            if u4_cache is not None and u4_cache_key is not None:
                u4_cache[u4_cache_key] = []
            return []
        l0_cands = self._cached_generalized_basis_candidates(batches, obs.feature_names)
        best_l0_ratio = min((c[2] for c in l0_cands), default=float("inf"))

        active_c = theory.active_concept_index()
        n_feats = len(obs.feature_names)
        x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches if b.x_rows])

        # Typed beyond-`L_0` concept grammar templates (only searched when base `L_0` fails `> 0.88`!) + 2nd-order `C_2(C_1)`
        templates: list[tuple[tuple[str, ...], str, tuple[str, ...], dict[str, tuple[float, float]], dict[str, float], dict[str, int]]] = []
        use_u24_det_grammar = self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE and self.external_proposer is None
        if best_l0_ratio > 0.88 or use_u24_det_grammar:
            if best_l0_ratio > 0.88:
                templates.extend([
                    (("__a0",), "((__a0 ** 2) / (1.0 + p0 * (__a0 ** 2)))", ("p0",), {"p0": (1e-3, 100.0)}, {"p0": 1.0}, {}),
                    (("__a0",), "(__a0 / (1.0 + p0 * __a0 + p1 * (__a0 ** 2)))", ("p0", "p1"), {"p0": (1e-3, 80.0), "p1": (1e-4, 80.0)}, {"p0": 0.8, "p1": 0.15}, {}),
                    (("__a0",), "(__a0 * exp(-p0 * __a0))", ("p0",), {"p0": (1e-3, 30.0)}, {"p0": 0.5}, {}),
                    (("__a0",), "tanh(p0 * __a0)", ("p0",), {"p0": (1e-2, 30.0)}, {"p0": 1.0}, {}),
                    (("__a0",), "log1p(p0 * maximum(__a0, 0.0))", ("p0",), {"p0": (1e-2, 60.0)}, {"p0": 1.0}, {}),
                ])
            if use_u24_det_grammar:
                if best_l0_ratio <= 0.88:
                    templates.extend([
                        (("__a0",), "((__a0 ** 2) / (1.0 + p0 * (__a0 ** 2)))", ("p0",), {"p0": (1e-3, 100.0)}, {"p0": 1.0}, {}),
                        (("__a0",), "(__a0 / (1.0 + p0 * __a0 + p1 * (__a0 ** 2)))", ("p0", "p1"), {"p0": (1e-3, 80.0), "p1": (1e-4, 80.0)}, {"p0": 0.8, "p1": 0.15}, {}),
                        (("__a0",), "(__a0 * exp(-p0 * __a0))", ("p0",), {"p0": (1e-3, 30.0)}, {"p0": 0.5}, {}),
                        (("__a0",), "tanh(p0 * __a0)", ("p0",), {"p0": (1e-2, 30.0)}, {"p0": 1.0}, {}),
                        (("__a0",), "log1p(p0 * maximum(__a0, 0.0))", ("p0",), {"p0": (1e-2, 60.0)}, {"p0": 1.0}, {}),
                    ])
                templates.extend([
                    (("__a0",), "(__a0 / (1.0 + p0 * __a0))", ("p0",), {"p0": (1e-3, 80.0)}, {"p0": 1.0}, {}),
                    (("__a0",), "(__a0 / sqrt(1.0 + p0 * (__a0 ** 2)))", ("p0",), {"p0": (1e-3, 80.0)}, {"p0": 1.0}, {}),
                    (("__a0",), "(1.0 - exp(-p0 * (__a0 ** 2)))", ("p0",), {"p0": (1e-3, 40.0)}, {"p0": 0.65}, {}),
                    (("__a0",), "((1.0 - exp(-p0 * __a0)) * exp(-p1 * __a0))", ("p0", "p1"), {"p0": (1e-3, 40.0), "p1": (1e-3, 30.0)}, {"p0": 1.2, "p1": 0.35}, {}),
                    (("__a0",), "(exp(-p0 * __a0) - exp(-p1 * __a0))", ("p0", "p1"), {"p0": (1e-3, 25.0), "p1": (1e-3, 40.0)}, {"p0": 0.25, "p1": 1.5}, {}),
                    (("__a0",), "(1.0 - exp(-p0 * __a0))", ("p0",), {"p0": (1e-3, 40.0)}, {"p0": 1.0}, {}),
                ])
        is_u3_gen = bool(theory.generation_index > 0 or theory.lineage_id)
        for c1 in sorted(active_c.values(), key=lambda item: item.concept_id):
            if c1.dependency_concept_versions:
                if not is_u3_gen or len(theory._transitive_called_concepts([c1.concept_id])) > 2:
                    continue
            k1 = len(c1.input_roles)
            call_c1 = f"{c1.concept_id}(" + ", ".join(f"__a{i}" for i in range(k1)) + ")"
            dep_map = {c1.concept_id: c1.version}
            if n_feats >= k1 + 1 and k1 + 1 <= 4:
                r2 = tuple(f"__a{i}" for i in range(k1 + 1))
                mv = f"__a{k1}"
                templates.extend([
                    (r2, f"(({call_c1}) / (1.0 + p0 * {mv}))", ("p0",), {"p0": (1e-3, 60.0)}, {"p0": 0.6}, dep_map),
                    (r2, f"(({call_c1}) * (1.0 + p0 * {mv}))", ("p0",), {"p0": (-25.0, 25.0)}, {"p0": 0.4}, dep_map),
                    (r2, f"(({call_c1}) * exp(-p0 * {mv}))", ("p0",), {"p0": (1e-3, 25.0)}, {"p0": 0.4}, dep_map),
                ])
                if is_u3_gen and k1 == 1:
                    templates.append(
                        (r2, f"({c1.concept_id}(__a0) + p0 * {c1.concept_id}(__a1))", ("p0",), {"p0": (-25.0, 25.0)}, {"p0": 0.5}, dep_map)
                    )
            if n_feats >= k1:
                r1 = tuple(f"__a{i}" for i in range(k1))
                templates.append(
                    (r1, f"(({call_c1}) + p0 * (({call_c1}) ** 2))", ("p0",), {"p0": (-25.0, 25.0)}, {"p0": 0.3}, dep_map)
                )

        frozen_concept_bodies = {
            c_f.body_ir
            for c_f in theory.all_concept_contracts().values()
            if c_f.metadata.get("withdrawn_frozen") is True
        }
        existing_bodies = {c.body_ir for c in active_c.values()} | frozen_concept_bodies
        scored_inventions: list[tuple[float, float, tuple[str, ...], str, tuple[str, ...], dict[str, float], dict[str, tuple[float, float]], dict[str, int], tuple[str, ...], float, float, float, int]] = []
        for in_r, body_ir, p_ns, p_bs, p_sd, dep_v in templates:
            if len(in_r) > n_feats or body_ir in existing_bodies:
                continue
            for perm in permutations(obs.feature_names, len(in_r)):
                sx0_modes = (False, True) if (bool(dep_v) and total_rows >= len(p_ns) + 4) else (False,)
                got_unit_sx0 = False
                for use_sx0 in sx0_modes:
                    if use_sx0 and got_unit_sx0:
                        break
                    fit_res = self._fit_concept_template_on_batches(
                        input_roles=in_r,
                        body_ir=body_ir,
                        param_names=p_ns,
                        param_bounds=p_bs,
                        param_seeds=p_sd,
                        perm=perm,
                        batches=batches,
                        concept_registry=active_c,
                        allow_input_scale_slot0=use_sx0,
                        allow_output_shift=False,
                    )
                    if fit_res is None or fit_res[0] > 0.90:
                        continue
                    mr, m_rmse, p_opt, sx0, sy, ty = fit_res
                    if not use_sx0 and mr <= 0.45:
                        got_unit_sx0 = True
                    k_free = len(p_ns) + (1 if abs(sx0 - 1.0) > 1e-9 else 0) + 1
                    scored_inventions.append((mr, m_rmse, in_r, body_ir, p_ns, p_opt, p_bs, dep_v, perm, sx0, sy, ty, k_free))
            if self.u4_empowered_mode and sum(1 for it in scored_inventions if it[0] <= 0.40) >= 2:
                break

        scored_inventions.sort(key=lambda item: item[0] + 0.04 * item[12])
        proposals: list[CandidateProposal] = []
        for _, m_rmse, in_r, body_ir, p_ns, p_opt, p_bs, dep_v, perm, sx0, sy, ty, k_free in scored_inventions[:2]:
            cid = self._next_concept_id(theory)
            donor_rows = 0
            donor_eids: list[str] = [obs.evidence_id]
            if dep_v:
                c1_id = next(iter(dep_v.keys()))
                c1_nid = theory.concept_node_id_map().get(c1_id)
                if c1_nid and c1_nid in theory.nodes:
                    donor_rows, donor_eids = self._donor_support_info(theory, theory.nodes[c1_nid])
                    if donor_rows == 0 and active_c[c1_id].scope_tier == "global" and active_c[c1_id].source_evidence_ids:
                        dedup_src = self._dedup_source_evidence_ids(theory, active_c[c1_id].source_evidence_ids)
                        donor_rows = 8 * len(dedup_src)
                        donor_eids = dedup_src
            c_new = ConceptContract(
                concept_id=cid,
                version=1,
                input_roles=in_r,
                output_role="y",
                body_ir=body_ir,
                parameter_names=p_ns,
                parameter_values=p_opt,
                parameter_constraints={k_p: (v_p[0], v_p[1]) for k_p, v_p in p_bs.items()},
                dependency_concept_versions=dict(dep_v),
                epistemic_status="semantically_verified",
                source_evidence_ids=donor_eids,
                **(
                    {
                        "introduced_generation": int(theory.generation_index),
                        "minted_by": "host",
                        "metadata": {
                            "generation_lineage_provenance": {
                                "composed_from_concepts": sorted(dep_v.keys()),
                                "parent_generations": {
                                    d_cid: int(active_c[d_cid].introduced_generation)
                                    for d_cid in dep_v
                                    if d_cid in active_c
                                },
                            }
                        },
                    }
                    if is_u3_gen
                    else {}
                ),
            )
            cand_th = theory.clone()
            cand_th.verification_receipts.record(
                "host_concept_minted",
                evidence_id=obs.evidence_id,
                candidate_id=f"concept:{cid}",
                concept_id=cid,
                minted_by="host",
            )
            cand_th.register_concept_node(c_new)
            demoted: list[TheoryNode] = []
            inv_id = self._next_node_id(theory, f"inv_{obs.domain}")
            for old_nd in cand_th.active_nodes(obs.domain):
                old_nd.epistemic_status = "limiting_case"
                old_nd.limiting_case_of = inv_id
                old_nd.version += 1
                cand_th.upsert_node(old_nd)
                demoted.append(theory.nodes[old_nd.node_id])
            in_map = {
                "role_map": {f"__r{i}": perm[i] for i in range(len(in_r))},
                "scales": {"__r0": sx0} if abs(sx0 - 1.0) > 1e-9 else {},
                "shifts": {},
            }
            inv_node, _ = self._bind_domain_node_to_concept(
                cand_th,
                contract=c_new,
                target_id=inv_id,
                domain=obs.domain,
                in_map=in_map,
                out_map={"scale": sy, "shift": ty},
                morphism_kind="affine_scale",
                hop_rmse=m_rmse,
                tolerance=obs.tolerance,
                step_index=obs.step_index,
                donor_rows=donor_rows,
                source_evidence_ids=donor_eids,
                x_ref=x_all,
                feature_names=obs.feature_names,
                child_node_ids=[d.node_id for d in demoted],
            )
            ok_rt, _ = self._verify_concept_roundtrip_and_stability(cand_th, inv_node, batches)
            if not ok_rt:
                continue
            cand_th.refresh_reverified_wormholes()
            proposals.append(
                CandidateProposal(
                    action="InventOperator",
                    candidate_theory=cand_th,
                    primary_node_id=inv_id,
                    parent_node_ids=[d.node_id for d in demoted],
                    k_free_target=k_free,
                    donor_support_rows=donor_rows,
                )
            )
        if u4_cache is not None and u4_cache_key is not None:
            u4_cache[u4_cache_key] = list(proposals)
        return proposals

    @staticmethod
    def _parse_affine_concept_wrapper(
        expression: str,
        concept_id: str,
        body_ir: str,
        input_roles: Sequence[str],
        role_map: dict[str, str],
        declared_features: Sequence[str],
        caller_param_names: Sequence[str],
        param_constraints: dict[str, tuple[float | None, float | None]],
    ) -> tuple[tuple[str, ...], str | None, str | None, str | None] | None:
        """Return the feature permutation and the free input scale, output scale and shift names."""
        try:
            body = ast.parse(expression.strip(), mode="eval").body
        except SyntaxError:
            return None
        p_set = set(caller_param_names)
        f_set = set(declared_features)

        def is_scalar(node: ast.AST, identity: float) -> bool:
            if isinstance(node, ast.Name) and node.id in p_set:
                lo, hi = param_constraints.get(node.id, (None, None))
                return lo is None or hi is None or lo < hi
            return isinstance(node, ast.Constant) and type(node.value) in (int, float) and node.value == identity

        def is_pos_scalar(node: ast.AST) -> bool:
            if not is_scalar(node, 1.0):
                return False
            if isinstance(node, ast.Name):
                lo = param_constraints.get(node.id, (None, None))[0]
                return lo is not None and float(lo) > 0.0
            return True

        scale = shift = input_scale = None
        if isinstance(body, ast.BinOp) and isinstance(body.op, (ast.Add, ast.Sub)):
            if is_scalar(body.right, 0.0):
                if isinstance(body.op, ast.Sub) and isinstance(body.right, ast.Name):
                    return None
                shift, body = getattr(body.right, "id", None), body.left
            elif isinstance(body.op, ast.Add) and is_scalar(body.left, 0.0):
                shift, body = getattr(body.left, "id", None), body.right
            else:
                return None
        if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Mult):
            if is_scalar(body.left, 1.0):
                scale, body = getattr(body.left, "id", None), body.right
            elif is_scalar(body.right, 1.0):
                scale, body = getattr(body.right, "id", None), body.left
            else:
                return None
        if not (isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == concept_id):
            return None
        if len(body.args) != len(input_roles) or body.keywords:
            return None

        # Precompute which concept input slots are already wrapped in `maximum(role, 0.0)` inside `body_ir`
        try:
            body_ast = ast.parse(body_ir.strip(), mode="eval").body
        except SyntaxError:
            body_ast = None

        def slot_is_nonneg_guarded(role_name: str) -> bool:
            if body_ast is None:
                return False
            parent_map: dict[int, ast.AST] = {}
            for par in ast.walk(body_ast):
                for ch in ast.iter_child_nodes(par):
                    parent_map[id(ch)] = par
            found = False
            for nd in ast.walk(body_ast):
                if isinstance(nd, ast.Name) and nd.id == role_name:
                    found = True
                    par = parent_map.get(id(nd))
                    if not (
                        isinstance(par, ast.Call)
                        and isinstance(par.func, ast.Name)
                        and par.func.id == "maximum"
                        and len(par.args) == 2
                        and any(isinstance(a, ast.Constant) and type(a.value) in (int, float) and float(a.value) == 0.0 for a in par.args)
                    ):
                        return False
            return found

        def resolve_feat(node: ast.AST) -> str | None:
            if isinstance(node, ast.Name) and node.id not in p_set:
                col = role_map.get(node.id, node.id)
                return col if col in f_set else None
            return None

        perm_out: list[str] = []
        for idx_a, arg in enumerate(body.args):
            # Strip optional positive/scalar multiplicative input scaling
            inner_a = arg
            scale_arg = None
            if isinstance(inner_a, ast.BinOp) and isinstance(inner_a.op, ast.Mult):
                if is_pos_scalar(inner_a.left):
                    scale_arg = getattr(inner_a.left, "id", None)
                    inner_a = inner_a.right
                elif is_pos_scalar(inner_a.right):
                    scale_arg = getattr(inner_a.right, "id", None)
                    inner_a = inner_a.left
                else:
                    return None
            if scale_arg is not None:
                if idx_a != 0:
                    return None
                input_scale = scale_arg
            col = resolve_feat(inner_a)
            if col is not None:
                perm_out.append(col)
                continue
            # Also accept `maximum(x, 0.0)` or `maximum(s * x, 0.0)` when concept body already guards `maximum(__a{i}, 0.0)`
            if (
                isinstance(inner_a, ast.Call)
                and isinstance(inner_a.func, ast.Name)
                and inner_a.func.id == "maximum"
                and len(inner_a.args) == 2
                and slot_is_nonneg_guarded(input_roles[idx_a])
            ):
                a0, a1 = inner_a.args
                zero_right = isinstance(a1, ast.Constant) and type(a1.value) in (int, float) and float(a1.value) == 0.0
                zero_left = isinstance(a0, ast.Constant) and type(a0.value) in (int, float) and float(a0.value) == 0.0
                cand_f = a0 if zero_right else (a1 if zero_left else None)
                if cand_f is not None:
                    if isinstance(cand_f, ast.BinOp) and isinstance(cand_f.op, ast.Mult):
                        if is_pos_scalar(cand_f.left):
                            inner_scale, cand_f = getattr(cand_f.left, "id", None), cand_f.right
                        elif is_pos_scalar(cand_f.right):
                            inner_scale, cand_f = getattr(cand_f.right, "id", None), cand_f.left
                        else:
                            return None
                        if inner_scale is not None:
                            if idx_a != 0 or input_scale is not None:
                                return None
                            input_scale = inner_scale
                    col_m = resolve_feat(cand_f)
                    if col_m is not None:
                        perm_out.append(col_m)
                        continue
            return None
        binding_names = [p for p in (scale, shift, input_scale) if p is not None]
        if len(set(binding_names)) != len(binding_names):
            return None
        return tuple(perm_out), input_scale, scale, shift

    @staticmethod
    def _affine_concept_caller(
        mechanism: SymbolicMechanism, concept_id: str, role_map: dict[str, str],
    ) -> tuple[tuple[str, ...], float, float] | None:
        """Recognize a direct feature call with optional scalar output scale and offset."""
        body = ast.parse(mechanism.expression.strip(), mode="eval").body

        def scalar(term: ast.AST) -> float | None:
            if isinstance(term, ast.Constant) and type(term.value) in (float, int):
                return float(term.value)
            if isinstance(term, ast.Name):
                return mechanism.parameter_values.get(term.id)
            return None

        scale, shift = 1.0, 0.0
        if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Add):
            if (offset := scalar(body.right)) is not None:
                shift, body = offset, body.left
            elif (offset := scalar(body.left)) is not None:
                shift, body = offset, body.right
        if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Mult):
            if (factor := scalar(body.left)) is not None:
                scale, body = factor, body.right
            elif (factor := scalar(body.right)) is not None:
                scale, body = factor, body.left
        if isinstance(body, ast.Call) and isinstance(body.func, ast.Name) and body.func.id == concept_id:
            if all(isinstance(arg, ast.Name) and arg.id not in mechanism.parameter_values for arg in body.args):
                return tuple(role_map.get(arg.id, arg.id) for arg in body.args), scale, shift
        return None

    def _apply_external_concept_patch(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        patch: TheoryPatch,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        """Fail-closed compiler & verifier for untrusted `TheoryPatch(..., concept_spec=..., wormhole_specs=...)` (`G1`/`G2`/`G3`)."""
        if not self.concept_evolution_enabled:
            raise ValueError("Concept evolution is disabled on this engine")
        action = patch.operation
        if action not in self.allowed_actions or action == "AcquireObservation":
            raise ValueError("Operation is outside the arm's capability matrix")
        targets = patch.target_node_ids
        if any(
            nid not in theory.nodes or theory.nodes[nid].epistemic_status != "active"
            for nid in (*targets, *patch.requested_dependencies)
        ):
            raise ValueError("Patch references an unavailable active node")

        target_domain, declared_features, batches = self._resolve_patch_target_domain_and_batches(
            theory, obs, patch, include_unresolved=True
        )
        if target_domain != "*" and any(
            theory.nodes[nid].domain != target_domain for nid in targets if theory.nodes[nid].layer_role != "concept"
        ):
            raise ValueError("External concept patch targets must belong to target domain or concept registry")

        active_c = theory.active_concept_index()
        all_c = theory.all_concept_contracts()

        if patch.concept_spec is not None:
            raw_cs = deepcopy(dict(patch.concept_spec))
            if raw_cs.get("epistemic_status") in {"deprecated", "refuted", "archived"} or raw_cs.get("lifecycle_state") in {"deprecated", "archived"}:
                raise ValueError("External patch cannot propose a deprecated, refuted, or archived ConceptContract")
            raw_cs["epistemic_status"] = "candidate"
            # Strip untrusted external `reference_gauge`; host computes canonical gauge iff scale symmetry exists (`P1-02`)
            raw_cs["reference_gauge"] = {}
            p_names = tuple(str(x) for x in (raw_cs.get("parameter_names") or ()))
            raw_pvals = dict(raw_cs.get("parameter_values") or {})
            raw_pbounds = dict(raw_cs.get("parameter_constraints") or {})
            for pn in p_names:
                if pn not in raw_pbounds or raw_pbounds[pn] == [None, None] or raw_pbounds[pn] == (None, None):
                    raw_pbounds[pn] = [-100.0, 100.0]
                lo_raw, hi_raw = raw_pbounds[pn]
                lo_f = -100.0 if lo_raw is None else float(lo_raw)
                hi_f = 100.0 if hi_raw is None else float(hi_raw)
                if pn in raw_pvals and raw_pvals[pn] is not None:
                    seed_f = float(raw_pvals[pn])
                else:
                    seed_f = 1.0 if (lo_f <= 1.0 <= hi_f) else (0.5 * (lo_f + hi_f))
                raw_pvals[pn] = float(min(hi_f, max(lo_f, seed_f)))
            raw_cs["parameter_values"] = raw_pvals
            raw_cs["parameter_constraints"] = raw_pbounds
            c_draft = ConceptContract.from_dict(raw_cs)

            for dep_cid, dep_ver in c_draft.dependency_concept_versions.items():
                if dep_cid not in active_c or active_c[dep_cid].version != dep_ver:
                    raise ValueError(f"Concept dependency {dep_cid!r}@v{dep_ver} is missing or stale")

            p_bounds_fit = {
                pn: (
                    -100.0 if c_draft.parameter_constraints.get(pn, (None, None))[0] is None else float(c_draft.parameter_constraints[pn][0]),  # type: ignore[index]
                    100.0 if c_draft.parameter_constraints.get(pn, (None, None))[1] is None else float(c_draft.parameter_constraints[pn][1]),  # type: ignore[index]
                )
                for pn in c_draft.parameter_names
            }

            frozen_bodies = {
                c_f.body_ir
                for c_f in all_c.values()
                if c_f.metadata.get("withdrawn_frozen") is True
            }
            if c_draft.body_ir in frozen_bodies:
                raise ValueError(
                    f"Concept body_ir {c_draft.body_ir!r} is mechanically frozen against rediscovery"
                )

            # `P0-01B` + `G2`: Existing `concept_id` -> normalize operation, enforce real shared-revision authority, & joint cascade!
            if c_draft.concept_id in all_c:
                c_orig = all_c[c_draft.concept_id]
                if c_orig.lifecycle_state == "archived" or c_orig.epistemic_status == "archived":
                    raise ValueError(
                        f"Concept {c_draft.concept_id!r} is archived and cannot be upgraded in place"
                    )
                if len(c_draft.input_roles) != len(c_orig.input_roles) or c_draft.output_role != c_orig.output_role:
                    raise ValueError(
                        f"Incompatible arity/signature for existing concept {c_draft.concept_id!r}; mint a new concept_id"
                    )
                if action not in {"InventOperator", "Generalize", "AncestorReweight", "Unify"}:
                    raise ValueError(
                        f"Action {action!r} lacks authority to revise existing shared concept {c_draft.concept_id!r}"
                    )
                effective_op = (
                    "AncestorReweight"
                    if (c_draft.body_ir == c_orig.body_ir and c_draft.parameter_names == c_orig.parameter_names)
                    else "Generalize"
                )
                if effective_op not in self.allowed_actions or not self.concept_refutation_cascade_enabled:
                    raise ValueError(
                        f"Effective operation {effective_op!r} on shared concept {c_draft.concept_id!r} exceeds arm/cascade authority"
                    )
                joint_prop = self._joint_revise_shared_concept(
                    theory,
                    obs,
                    target_cid=c_draft.concept_id,
                    body_try=c_draft.body_ir,
                    p_names_try=c_draft.parameter_names,
                    p_bounds_try=p_bounds_fit,
                    p_seed_try=c_draft.parameter_values,
                    requested_operation=action,
                    effective_operation=effective_op,
                    initial_rmse=initial_rmse,
                    external_patch=patch,
                    target_domain_override=target_domain,
                )
                if joint_prop is None:
                    raise ValueError(
                        f"Existing shared concept {c_draft.concept_id!r} upgrade failed joint caller verification"
                    )
                return [joint_prop]

            # Brand-new `concept_id`: validate authority, target domain, and declared features
            if action not in {"InventOperator", "Generalize", "Unify"}:
                raise ValueError(
                    f"Action {action!r} lacks authority to introduce new concept {c_draft.concept_id!r}"
                )
            if target_domain == "*":
                raise ValueError("Introducing a new ConceptContract requires a concrete target domain")

            guard_ext = list(patch.proposed_guard or ())
            if guard_ext:
                guard_vars = set(extract_basis_variables([str(r["field"]) for r in guard_ext]))
                if guard_vars - (set(declared_features) | set(patch.feature_role_map.keys())):
                    raise ValueError("External concept patch guard references undeclared domain features")
                filtered_b: list[WorldObservation] = []
                for b_item in batches:
                    r_arr = np.asarray(b_item.x_rows, dtype=float)
                    m_g = evaluate_scope_guard_mask(
                        guard_ext, b_item.feature_names, r_arr, feature_role_map=patch.feature_role_map
                    )
                    if np.any(m_g):
                        filtered_b.append(
                            replace(
                                b_item,
                                x_rows=tuple(map(tuple, r_arr[m_g])),
                                y_values=tuple(np.asarray(b_item.y_values, dtype=float)[m_g]),
                            )
                        )
                batches = filtered_b

            if not batches or not any(b.x_rows for b in batches):
                raise ValueError("Cannot fit external concept patch without observation rows")
            x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches if b.x_rows])

            k_c = len(c_draft.input_roles)
            if k_c > len(declared_features):
                raise ValueError("Concept arity exceeds target domain feature count")
            perm_use: tuple[str, ...] | None = None
            if patch.wormhole_specs:
                wh0_in = (patch.wormhole_specs[0].get("input_mapping") or {}).get("role_map") or {}
                mapped_cols = [
                    str(wh0_in.get(c_draft.input_roles[i], wh0_in.get(f"__r{i}", "")))
                    for i in range(k_c)
                ]
                if all(col in declared_features for col in mapped_cols):
                    perm_use = tuple(mapped_cols)
            if perm_use is None and patch.feature_role_map:
                mapped_cols = [
                    str(patch.feature_role_map.get(c_draft.input_roles[i], patch.feature_role_map.get(f"__r{i}", "")))
                    for i in range(k_c)
                ]
                if all(col in declared_features for col in mapped_cols):
                    perm_use = tuple(mapped_cols)
            if perm_use is None and patch.proposed_expression:
                # Validate that `proposed_expression` does not leak undeclared cross-domain features
                expr_params = set(patch.linear_parameters) | set(patch.nonlinear_parameters)
                free_expr_vars = set(extract_basis_variables([patch.proposed_expression])) - expr_params
                if free_expr_vars - (set(declared_features) | set(patch.feature_role_map.keys())):
                    raise ValueError("External concept patch proposed_expression references undeclared domain features")
                parsed_pe = ast.parse(patch.proposed_expression.strip(), mode="eval")
                for sub_n in ast.walk(parsed_pe):
                    if isinstance(sub_n, ast.Call) and isinstance(sub_n.func, ast.Name) and sub_n.func.id == c_draft.concept_id:
                        if len(sub_n.args) == k_c and all(isinstance(a, ast.Name) for a in sub_n.args):
                            arg_cols = tuple(
                                patch.feature_role_map.get(a.id, a.id)  # type: ignore[union-attr]
                                for a in sub_n.args
                            )
                            if all(col in declared_features for col in arg_cols):
                                perm_use = arg_cols
                                break

            symbolic_caller = None
            ref_gauge_ext: dict[str, Any] = {}
            caller_params = (*patch.linear_parameters, *patch.nonlinear_parameters)
            affine_wrapper = (
                self._parse_affine_concept_wrapper(
                    patch.proposed_expression,
                    c_draft.concept_id,
                    c_draft.body_ir,
                    c_draft.input_roles,
                    patch.feature_role_map,
                    declared_features,
                    caller_params,
                    patch.parameter_constraints,
                )
                if (self.u4_empowered_mode and patch.proposed_expression)
                else None
            )
            input_param = scale_param = shift_param = None
            if affine_wrapper is not None:
                perm_use, input_param, scale_param, shift_param = affine_wrapper

            def wrapper_bounds(name: str | None, identity: float) -> tuple[float, float]:
                if name is None:
                    return identity, identity
                lo, hi = patch.parameter_constraints.get(name, (None, None))
                return (-math.inf if lo is None else lo, math.inf if hi is None else hi)

            input_bounds = wrapper_bounds(input_param, 1.0)
            scale_bounds = wrapper_bounds(scale_param, 1.0)
            shift_bounds = wrapper_bounds(shift_param, 0.0)
            authored = self.u4_empowered_mode and bool(patch.proposed_expression)
            best_ext_fit = None
            if not authored or affine_wrapper is not None:
                cand_perms = [perm_use] if perm_use is not None else list(permutations(declared_features, k_c))
                for p_try in cand_perms:
                    for fit_input in (False, True) if input_param else (False,):
                        if fit_input and best_ext_fit is not None and best_ext_fit[0] <= 0.5:
                            break
                        if not fit_input and not input_bounds[0] <= 1.0 <= input_bounds[1]:
                            continue
                        for allow_sh in (False, True) if (affine_wrapper is None or shift_param) else (False,):
                            f_res = self._fit_concept_template_on_batches(
                                input_roles=c_draft.input_roles, body_ir=c_draft.body_ir,
                                param_names=c_draft.parameter_names, param_bounds=p_bounds_fit,
                                param_seeds=c_draft.parameter_values, perm=p_try, batches=batches,
                                concept_registry=active_c, allow_input_scale_slot0=fit_input,
                                input_scale_bounds=input_bounds, allow_output_shift=allow_sh,
                            )
                            if f_res is None:
                                continue
                            if affine_wrapper is not None and not (
                                scale_bounds[0] - 1e-9 <= f_res[4] <= scale_bounds[1] + 1e-9
                                and shift_bounds[0] - 1e-9 <= f_res[5] <= shift_bounds[1] + 1e-9
                            ):
                                continue
                            if best_ext_fit is None or f_res[0] < best_ext_fit[0]:
                                best_ext_fit = (*f_res, p_try)
            if authored and (best_ext_fit is None or best_ext_fit[0] > 0.5):
                expression = patch.proposed_expression
                if c_draft.concept_id not in extract_called_concepts([expression]):
                    raise ValueError("Authored concept caller must reference the new concept")
                # Qualify concept parameters so caller and concept coefficients are independently fitted.
                qualified = {pn: f"{c_draft.concept_id}.{pn}" for pn in c_draft.parameter_names}
                caller_bounds = {pn: patch.parameter_constraints.get(pn, (-200.0, 200.0)) for pn in caller_params}
                fit = fit_symbolic_regularized(
                    expression, declared_features, x_all,
                    np.concatenate([b.y_values for b in batches if b.x_rows]),
                    (*caller_params, *qualified.values()),
                    param_bounds={**caller_bounds, **{qualified[p]: v for p, v in p_bounds_fit.items()}},
                    param_init={qualified[p]: v for p, v in c_draft.parameter_values.items()},
                    feature_role_map=patch.feature_role_map, concept_registry={**active_c, c_draft.concept_id: c_draft},
                    compute_support_summary=False,
                )
                if not fit["ok"]:
                    raise ValueError("External concept caller could not be fitted on observation batches")
                p_fitted = {pn: fit["params"][key] for pn, key in qualified.items()}
                symbolic_caller = SymbolicMechanism(
                    expression, patch.linear_parameters, patch.nonlinear_parameters, caller_bounds,
                    parameter_values={pn: fit["params"][pn] for pn in caller_params},
                )
                fit_rmse = fit["rmse"]
            else:
                if best_ext_fit is None or not math.isfinite(best_ext_fit[0]):
                    raise ValueError("External ConceptContract could not be fitted on observation batches")
                _, fit_rmse, p_fitted, sx0_f, sy_f, ty_f, win_perm = best_ext_fit
                scale_param_ext = self._detect_free_multiplicative_scale_param(
                    c_draft.body_ir,
                    c_draft.input_roles,
                    c_draft.parameter_names,
                    p_bounds_fit,
                    active_c,
                )
                if scale_param_ext is not None:
                    absorbed_val = float(p_fitted[scale_param_ext]) * float(sy_f)
                    lo_sp, hi_sp = p_bounds_fit[scale_param_ext]
                    if lo_sp - 1e-9 <= absorbed_val <= hi_sp + 1e-9 and scale_bounds[0] <= 1.0 <= scale_bounds[1]:
                        p_fitted = {
                            **p_fitted,
                            scale_param_ext: float(np.clip(absorbed_val, lo_sp, hi_sp)),
                        }
                        sy_f = 1.0
                        ref_gauge_ext = build_reference_gauge(
                            target_domain,
                            pin_input_scale=abs(sx0_f - 1.0) <= 1e-9,
                            pin_output_scale=True,
                        )
            host_trusted_eids = tuple(dict.fromkeys(b.evidence_id for b in batches if b.x_rows))
            attach_u3_meta = bool(theory.generation_index > 0 or theory.lineage_id)
            c_verified = replace(
                c_draft,
                parameter_values=p_fitted,
                epistemic_status="semantically_verified",
                source_evidence_ids=host_trusted_eids,
                source_wormhole_ids=(),
                verification_receipt_ids=(),
                reference_gauge=ref_gauge_ext,
                introduced_generation=int(theory.generation_index) if attach_u3_meta else 0,
                minted_by="external_proposer" if attach_u3_meta else "",
            )
            cand_th = theory.clone()
            cand_th.verification_receipts.record(
                "external_concept_patch",
                evidence_id=obs.evidence_id,
                candidate_id=f"concept:{c_verified.concept_id}",
                concept_id=c_verified.concept_id,
                minted_by="external_proposer",
                requested_operation=action,
                effective_operation=action,
            )
            cand_th.register_concept_node(c_verified)
            chosen_contract = c_verified
            is_new_or_revised_concept = True
            if symbolic_caller is None:
                in_map_ext = {
                    "role_map": {f"__r{i}": win_perm[i] for i in range(k_c)},
                    "scales": {"__r0": sx0_f} if abs(sx0_f - 1.0) > 1e-9 else {},
                    "shifts": {},
                }
                out_map_ext = {"scale": sy_f, "shift": ty_f}
                k_free_ext = (
                    len(c_verified.parameter_names)
                    + int(abs(sx0_f - 1.0) > 1e-9)
                    + (0 if abs(sy_f - 1.0) <= 1e-9 else 1)
                    + (1 if abs(ty_f) > 1e-9 else 0)
                )
            else:
                k_free_ext = len(c_draft.parameter_names) + len(caller_params)
        elif patch.wormhole_specs:
            if not self.concept_instantiation_enabled:
                return []
            wh_s0 = patch.wormhole_specs[0]
            src_nid_s = str(wh_s0.get("source_node_id", ""))
            if src_nid_s not in theory.nodes or theory.nodes[src_nid_s].layer_role != "concept":
                raise ValueError(f"Wormhole spec source_node_id {src_nid_s!r} is not an active concept node")
            raw_c_s = theory.nodes[src_nid_s].metadata.get("concept_contract") or {}
            cid_s = str(raw_c_s.get("concept_id", ""))
            if cid_s not in active_c:
                raise ValueError(f"Concept {cid_s!r} is not active/executable")
            return self._propose_concept_instantiate(
                theory,
                obs,
                initial_rmse,
                source_node_ids=(src_nid_s,),
                target_domain_override=target_domain,
                target_batches_override=batches,
                declared_features_override=declared_features,
            )
        else:
            raise ValueError("External concept patch requires concept_spec or wormhole_specs")

        assert chosen_contract is not None
        local_targets = [theory.nodes[nid] for nid in targets if theory.nodes[nid].domain == target_domain]
        ext_nid = self._next_node_id(theory, f"ext_c_{target_domain}")
        demoted_ids: list[str] = []
        for old_nd in (local_targets if local_targets else cand_th.active_nodes(target_domain)):
            live_old = cand_th.nodes[old_nd.node_id]
            live_old.epistemic_status = "limiting_case"
            live_old.limiting_case_of = ext_nid
            live_old.version += 1
            cand_th.upsert_node(live_old)
            demoted_ids.append(old_nd.node_id)

        dom_tol = batches[-1].tolerance if batches else obs.tolerance
        if symbolic_caller is not None:
            calls = cand_th._transitive_called_concepts(extract_called_concepts([symbolic_caller.expression]))
            registry = cand_th.active_concept_index()
            bound_node = TheoryNode(
                ext_nid, target_domain, "scoped_branch" if guard_ext else "mid_mechanism",
                patch.claim or symbolic_caller.expression, basis_terms=[symbolic_caller.expression],
                feature_role_map=dict(patch.feature_role_map), scope_guard=guard_ext, child_node_ids=demoted_ids,
                causal_parents=[patch.feature_role_map.get(v, v) for v in extract_basis_variables([symbolic_caller.expression])
                                if v not in symbolic_caller.parameter_values],
                metadata={
                    "symbolic_mechanism": symbolic_caller.to_dict(), "created_step": obs.step_index,
                    "tolerance": dom_tol, "bound_concept_versions": {cid: registry[cid].version for cid in calls},
                    **({"require_scope_match": True} if guard_ext else {}),
                },
            )
            cand_th.upsert_node(bound_node)
        else:
            bound_node, _ = self._bind_domain_node_to_concept(
                cand_th,
                contract=chosen_contract,
                target_id=ext_nid,
                domain=target_domain,
                in_map=in_map_ext,
                out_map=out_map_ext,
                morphism_kind="affine_scale",
                hop_rmse=fit_rmse,
                tolerance=dom_tol,
                step_index=obs.step_index,
                donor_rows=0,
                source_evidence_ids=[b.evidence_id for b in batches if b.x_rows],
                scope_guard=guard_ext,
                x_ref=x_all,
                feature_names=declared_features,
                child_node_ids=demoted_ids,
            )
        ok_rt_ext, _ = self._verify_concept_roundtrip_and_stability(cand_th, bound_node, batches)
        if not ok_rt_ext:
            raise ValueError("External ConceptContract failed behavioral roundtrip or boundary stability verification")
        cand_th.refresh_reverified_wormholes()
        cand_th.validate_graph_integrity()

        proposal = CandidateProposal(
            action=action,
            candidate_theory=cand_th,
            primary_node_id=ext_nid,
            parent_node_ids=demoted_ids,
            k_free_target=k_free_ext if is_new_or_revised_concept else 1,
            requested_operation=action,
            effective_operation=action,
        )
        if action in {"Generalize", "Reground"} and demoted_ids:
            ref_obs_cert = obs if target_domain == obs.domain else batches[-1]
            proposal.certificate = build_conservative_extension_certificate(
                action=action,
                prior_theory=theory,
                candidate_theory=cand_th,
                candidate_node=bound_node,
                parent_nodes=[theory.nodes[d_id] for d_id in demoted_ids],
                domain_obligations=list(theory.obligations.values()),
                new_obs=ref_obs_cert,
                initial_new_rmse=initial_rmse,
            )
            if not proposal.certificate.approved:
                raise ValueError(proposal.certificate.reason)
        return [proposal]

    def _propose_collapse(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        if "Collapse" not in self.allowed_actions:
            return []

        active_dom = theory.active_nodes(obs.domain)
        scoped_branches = [nd for nd in active_dom if nd.layer_role == "scoped_branch"]
        if len(scoped_branches) < 2 and not (
            len(scoped_branches) >= 1 and len([nd for nd in active_dom if nd.layer_role in {"abstract_principle", "mid_mechanism"}]) >= 1
        ):
            return []

        domain_obls = [
            obl.observation
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and obl.epistemic_status in {"explained", "reinterpreted"}
        ]
        all_batches = [*domain_obls, obs]

        # Candidate unified keepers: existing `abstract_principle` or `mid_mechanism` in `obs.domain` or mapped `"*"`
        keepers = [
            nd
            for nd in theory.routing_candidates_for_domain(obs.domain)
            if nd.layer_role in {"abstract_principle", "mid_mechanism"} and not nd.scope_guard and nd.basis_terms
        ]
        proposals: list[CandidateProposal] = []

        for keeper in keepers:
            cand_th = theory.clone()
            k_live = cand_th.nodes[keeper.node_id]
            # Optionally refit keeper if domain-local
            if k_live.domain == obs.domain:
                rmap = cand_th._effective_role_map(k_live, obs.domain)
                w_fit, _, mr = _fit_basis_across_batches(k_live.basis_terms, all_batches, feature_role_map=rmap)
                if mr > 1.02:
                    continue
                if w_fit != k_live.weights:
                    k_live.weights = w_fit
                    k_live.version += 1
                    cand_th.upsert_node(k_live)

            collapsed_parents: list[TheoryNode] = []
            for br in scoped_branches:
                br_live = cand_th.nodes[br.node_id]
                br_live.epistemic_status = "collapsed"
                br_live.limiting_case_of = k_live.node_id
                br_live.version += 1
                cand_th.upsert_node(br_live)
                collapsed_parents.append(theory.nodes[br.node_id])

            if cand_th.total_mdl_bits() >= theory.total_mdl_bits() - 1e-6:
                continue

            cert = build_conservative_extension_certificate(
                action="Collapse",
                prior_theory=theory,
                candidate_theory=cand_th,
                candidate_node=k_live,
                parent_nodes=collapsed_parents,
                domain_obligations=list(theory.obligations.values()),
                new_obs=obs,
                initial_new_rmse=initial_rmse,
            )
            if _promotion_declined(theory, obs, cert):
                continue
            proposals.append(
                CandidateProposal(
                    action="Collapse",
                    candidate_theory=cand_th,
                    primary_node_id=k_live.node_id,
                    parent_node_ids=[p.node_id for p in collapsed_parents],
                    certificate=cert,
                )
            )

        # Also check if >=2 sibling `scoped_branch` nodes with identical basis can collapse into a single `mid_mechanism`
        if not proposals and len(scoped_branches) >= 2:
            shared_terms = scoped_branches[0].basis_terms
            if shared_terms and all(br.basis_terms == shared_terms for br in scoped_branches):
                w_fit, _, mr = _fit_basis_across_batches(shared_terms, all_batches)
                if mr <= 0.98:
                    cand_th = theory.clone()
                    col_id = self._next_node_id(theory, f"collapsed_mid_{obs.domain}")
                    for br in scoped_branches:
                        br_live = cand_th.nodes[br.node_id]
                        br_live.epistemic_status = "collapsed"
                        br_live.limiting_case_of = col_id
                        br_live.version += 1
                        cand_th.upsert_node(br_live)
                    col_nd = TheoryNode(
                        node_id=col_id,
                        domain=obs.domain,
                        layer_role="mid_mechanism",
                        claim=f"Collapsed unified mechanism in {obs.domain}: {' + '.join(shared_terms)}",
                        basis_terms=shared_terms,
                        weights=w_fit,
                        scope_guard=[],
                        causal_parents=extract_basis_variables(shared_terms),
                        child_node_ids=[br.node_id for br in scoped_branches],
                        version=1,
                        epistemic_status="active",
                        metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
                    )
                    cand_th.upsert_node(col_nd)
                    cert = build_conservative_extension_certificate(
                        action="Collapse",
                        prior_theory=theory,
                        candidate_theory=cand_th,
                        candidate_node=col_nd,
                        parent_nodes=scoped_branches,
                        domain_obligations=list(theory.obligations.values()),
                        new_obs=obs,
                        initial_new_rmse=initial_rmse,
                    )
                    if not _promotion_declined(theory, obs, cert):
                        proposals.append(
                            CandidateProposal(
                                action="Collapse",
                                candidate_theory=cand_th,
                                primary_node_id=col_id,
                                parent_node_ids=[br.node_id for br in scoped_branches],
                                certificate=cert,
                            )
                        )
        return proposals

    def _propose_merge_and_rewire(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        explanation_path: list[str],
    ) -> list[CandidateProposal]:
        proposals: list[CandidateProposal] = []
        active_dom = theory.active_nodes(obs.domain)

        # `Merge` (M10-style compatible linear sibling merge without inventing new higher-order bases)
        if "Merge" in self.allowed_actions and len(active_dom) >= 2:
            branches = [nd for nd in active_dom if nd.layer_role == "scoped_branch" and nd.basis_terms]
            for na, nb in combinations(branches, 2):
                if na.basis_terms != nb.basis_terms:
                    continue
                cand_th = theory.clone()
                ab_obls = [
                    obl.observation
                    for obl in cand_th.obligations.values()
                    if obl.domain == obs.domain
                    and obl.evidence_id != obs.evidence_id
                    and (na.node_id in obl.explanation_path or nb.node_id in obl.explanation_path)
                    and obl.epistemic_status in {"explained", "reinterpreted"}
                ]
                w_m, _, mr = _fit_basis_across_batches(na.basis_terms, [*ab_obls, obs])
                if mr <= 0.98:
                    # Intersect shared guards only
                    set_b = {canonical_json_hash(g): g for g in nb.scope_guard}
                    common_guard = [g for g in na.scope_guard if canonical_json_hash(g) in set_b]
                    na_live = cand_th.nodes[na.node_id]
                    nb_live = cand_th.nodes[nb.node_id]
                    na_live.weights = w_m
                    na_live.scope_guard = common_guard
                    na_live.version += 1
                    nb_live.epistemic_status = "deprecated"
                    nb_live.version += 1
                    cand_th.upsert_node(na_live)
                    cand_th.upsert_node(nb_live)
                    proposals.append(
                        CandidateProposal(
                            action="Merge",
                            candidate_theory=cand_th,
                            primary_node_id=na.node_id,
                            parent_node_ids=[na.node_id, nb.node_id],
                        )
                    )
                    break

        # `Rewire`: attach secondary feature residual node with `additive_residual` composition on top of base node
        if "Rewire" in self.allowed_actions and explanation_path and len(obs.feature_names) >= 2:
            base_id = explanation_path[-1]
            base_nd = theory.nodes.get(base_id)
            if base_nd is not None and base_nd.layer_role == "mid_mechanism":
                used_vars = set(extract_basis_variables(base_nd.basis_terms))
                unused_vars = [f for f in obs.feature_names if f not in used_vars]
                if unused_vars:
                    cand_th = theory.clone()
                    x_o = np.asarray(obs.x_rows, dtype=float)
                    y_o = np.asarray(obs.y_values, dtype=float)
                    base_pred = cand_th.evaluate_single_node(base_nd, obs.domain, obs.feature_names, x_o)
                    resid_obs = WorldObservation(
                        evidence_id="_rewire_res",
                        step_index=obs.step_index,
                        domain=obs.domain,
                        feature_names=tuple(unused_vars),
                        x_rows=tuple(
                            tuple(float(x_o[r, obs.feature_names.index(uf)]) for uf in unused_vars)
                            for r in range(x_o.shape[0])
                        ),
                        y_values=tuple(float(v) for v in (y_o - base_pred)),
                        tolerance=obs.tolerance,
                    )
                    r_terms, r_weights = _select_initial_linear_basis(resid_obs)
                    rw_id = self._next_node_id(theory, f"rewire_{obs.domain}")
                    cand_th.nodes[base_id].child_node_ids.append(rw_id)
                    cand_th.upsert_node(cand_th.nodes[base_id])
                    rw_node = TheoryNode(
                        node_id=rw_id,
                        domain=obs.domain,
                        layer_role="scoped_branch",
                        claim=f"Additive rewired residual mechanism over {unused_vars}",
                        basis_terms=r_terms,
                        weights=r_weights,
                        scope_guard=[],
                        causal_parents=extract_basis_variables(r_terms),
                        parent_node_ids=[base_id],
                        version=1,
                        epistemic_status="active",
                        metadata={
                            "tolerance": obs.tolerance,
                            "created_step": obs.step_index,
                            "composition_mode": "additive_residual",
                        },
                    )
                    rw_node.lipschitz_bound = estimate_node_lipschitz_bound(rw_node, x_o, obs.feature_names)
                    cand_th.upsert_node(rw_node)
                    proposals.append(
                        CandidateProposal(
                            action="Rewire",
                            candidate_theory=cand_th,
                            primary_node_id=rw_id,
                            parent_node_ids=[base_id],
                        )
                    )
        return proposals

    @staticmethod
    def _patch_batches(
        theory: GlobalTheoryState, obs: WorldObservation, *, include_unresolved: bool,
    ) -> list[WorldObservation]:
        return [
            obl.observation for obl in theory.obligations.values()
            if obl.evidence_id != obs.evidence_id and obl.domain == obs.domain
            and int(obl.observation.step_index) <= int(obs.step_index)
            and obl.observation.feature_names == obs.feature_names
            and obl.observation.x_rows
            and (obl.observation.is_interventional, obl.observation.intervened_var)
            == (obs.is_interventional, obs.intervened_var)
            and (obl.ever_validated or include_unresolved and obl.epistemic_status in {"unresolved", "refuted"})
        ] + [obs]

    def _resolve_patch_target_domain_and_batches(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        patch: TheoryPatch,
        *,
        include_unresolved: bool,
    ) -> tuple[str, tuple[str, ...], list[WorldObservation]]:
        """Resolve declared target domain, allowed feature schema, and host public obligations (`G1`).

        Allows `patch.domain == obs.domain`, `patch.domain == '*'` (for shared concepts), or any declared historical
        domain present in `theory.obligations`, strictly isolating per-domain feature schemas and batches.
        """
        raw_dom = patch.domain.strip() if isinstance(patch.domain, str) else ""
        if not raw_dom or raw_dom == obs.domain:
            return obs.domain, obs.feature_names, self._patch_batches(theory, obs, include_unresolved=include_unresolved)
        if raw_dom == "*":
            if patch.concept_spec is None:
                raise ValueError("Wildcard domain '*' is only permitted for shared ConceptContract patches")
            return "*", obs.feature_names, self._patch_batches(theory, obs, include_unresolved=True)
        dom_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == raw_dom and obl.observation.x_rows
            and int(obl.observation.step_index) <= int(obs.step_index)
        ]
        if not dom_obls:
            raise ValueError(f"Patch domain {raw_dom!r} is not a declared historical domain in theory.obligations")
        ref_obs_d = dom_obls[-1].observation
        declared_fnames = ref_obs_d.feature_names
        hist_batches = [
            obl.observation
            for obl in dom_obls
            if obl.observation.feature_names == declared_fnames
            and not obl.observation.is_interventional
            and (obl.ever_validated or (include_unresolved and obl.epistemic_status in {"unresolved", "refuted"}))
        ]
        if not hist_batches:
            raise ValueError(f"Historical domain {raw_dom!r} has no eligible public obligations for fitting")
        return raw_dom, declared_fnames, hist_batches

    def _propose_local_expressions(
        self, theory: GlobalTheoryState, obs: WorldObservation, diagnosis: ConflictDiagnosis,
    ) -> list[CandidateProposal]:
        """Give the local control and FullHegel the same domain-local expression search."""
        if self.arm not in {"EqualExprLocal", "FullHegel"} or obs.is_interventional or not obs.feature_names:
            return []
        if self.u4_empowered_mode and self.external_proposer is not None:
            return []
        batches = self._patch_batches(theory, obs, include_unresolved=True)
        active = theory.active_nodes(obs.domain)
        parent = theory.nodes.get(diagnosis.explanation_path[-1]) if diagnosis.explanation_path else None
        if parent is None or parent.domain != obs.domain:
            parent = active[0] if active else None
        rows = np.concatenate([np.asarray(batch.x_rows) for batch in batches])
        aq_present = f"{obs.evidence_id}_active_query" in theory.obligations or any(
            rec.get("evidence_id") == obs.evidence_id and rec.get("status") == "succeeded"
            for rec in theory.active_query_ledger.values()
        )
        allow_underdetermined_probe = (
            self.active_disambiguation_mode == "predictive_underdetermination"
            and "AcquireObservation" in self.allowed_actions
            and (
                (
                    self.active_query_oracle is not None
                    and self.remaining_active_query_budget(theory, obs) > 0
                )
                or aq_present
            )
            and rows.shape[0] >= 6
        )
        if parent is None:
            linear_terms, _ = _select_initial_linear_basis(obs)
            if _fit_basis_across_batches(linear_terms, batches)[2] <= 1.0 and not allow_underdetermined_probe:
                return []
        if parent is None and allow_underdetermined_probe:
            guard: list[dict[str, Any]] = []
            layer_role = "mid_mechanism"
            prop_action = "LocalRefit"
        else:
            guard = [
                {"field": obs.feature_names[0], "op": ">=", "value": float(np.min(rows[:, 0]))},
            ]
            if parent is not None:
                guard = [*parent.scope_guard, *guard]
            layer_role = "scoped_branch"
            prop_action = "Specialize"

        proposals = []
        for terms, weights, ratio in self._cached_generalized_basis_candidates(batches, obs.feature_names)[:3]:
            if (
                ratio > 1.0 or set(terms) <= {"1", *obs.feature_names}
                or (parent is not None and terms == parent.basis_terms)
            ):
                continue
            if self.epistemic_scoring_mode == "corroboration_aware" and rows.shape[0] < 6 and len(terms) + len(guard) >= rows.shape[0]:
                continue
            if parent is None and allow_underdetermined_probe and len(terms) > 3:
                continue
            candidate = theory.clone()
            nid = self._next_node_id(theory, f"expr_{obs.domain}")
            node = TheoryNode(
                nid, obs.domain, layer_role, f"Domain-local law: {' + '.join(terms)}",
                basis_terms=terms, weights=weights, scope_guard=guard,
                causal_parents=extract_basis_variables(terms), parent_node_ids=[parent.node_id] if parent else [],
                metadata={"created_step": obs.step_index, "tolerance": obs.tolerance},
            )
            node.lipschitz_bound = estimate_node_lipschitz_bound(node, rows, obs.feature_names)
            candidate.upsert_node(node)
            proposals.append(CandidateProposal(prop_action, candidate, nid, list(node.parent_node_ids)))
        return proposals

    def _apply_external_patch(
        self, theory: GlobalTheoryState, obs: WorldObservation, diagnosis: ConflictDiagnosis,
        patch: TheoryPatch, initial_rmse: float,
    ) -> list[CandidateProposal]:
        action = patch.operation
        targets = patch.target_node_ids
        if action not in self.allowed_actions or action == "AcquireObservation":
            raise ValueError("Operation is outside the arm's capability matrix")
        if action == "InventOperator" or patch.concept_spec is not None or patch.wormhole_specs:
            return self._apply_external_concept_patch(theory, obs, patch, initial_rmse)

        target_domain, declared_features, batches = self._resolve_patch_target_domain_and_batches(
            theory,
            obs,
            patch,
            include_unresolved=(
                action != "Specialize"
                or patch.domain not in {"", obs.domain}
                or (self.u4_empowered_mode and f"{obs.evidence_id}_active_query" in theory.obligations)
            ),
        )
        if any(nid not in theory.nodes or theory.nodes[nid].epistemic_status != "active"
               for nid in (*targets, *patch.requested_dependencies)):
            raise ValueError("Patch references an unavailable active node")
        has_expression = bool(patch.proposed_expression or patch.basis_terms)
        changes_structure = bool(
            has_expression or patch.proposed_guard is not None or patch.requested_dependencies
            or patch.feature_role_map or patch.linear_parameters or patch.nonlinear_parameters
            or patch.parameter_constraints
        )
        path = diagnosis.explanation_path
        if action in {"Reuse", "NoChange"}:
            if target_domain != obs.domain or changes_structure or targets and (not path or targets != (path[-1],)):
                raise ValueError(f"{action} cannot change theory semantics")
            return [CandidateProposal(action, theory.clone(), path[-1] if path else "", requested_operation=action, effective_operation=action)]

        if action in {"AncestorReweight", "Unify", "Collapse", "Merge", "Rewire"}:
            if target_domain != obs.domain or changes_structure or not targets:
                raise ValueError(f"{action} uses host-generated changes for explicit targets")
            if action == "AncestorReweight":
                proposals = self._propose_ancestor_reweight(theory, obs, path)
            elif action == "Unify":
                symbolic_sources = tuple(
                    nid for nid in targets
                    if theory.nodes[nid].domain != obs.domain and theory.nodes[nid].metadata.get("symbolic_mechanism")
                )
                proposals = self._propose_unify(theory, obs, initial_rmse, source_node_ids=symbolic_sources)
                if len(targets) == 1 and symbolic_sources:
                    return [proposal for proposal in proposals if proposal.parent_node_ids[0] == targets[0]]
            elif action == "Collapse":
                proposals = self._propose_collapse(theory, obs, initial_rmse)
            else:
                proposals = self._propose_merge_and_rewire(theory, obs, path)
            return [
                proposal for proposal in proposals if proposal.action == action
                and (set(proposal.parent_node_ids) or {proposal.primary_node_id}) == set(targets)
            ]

        local_targets = [theory.nodes[nid] for nid in targets]
        if any(node.domain != target_domain for node in local_targets):
            raise ValueError(f"{action} requires domain-local targets")
        if action == "LocalRefit":
            if changes_structure or len(targets) != 1:
                raise ValueError("LocalRefit may only refit one existing node")
            return self._refit_external_target(theory, obs, local_targets[0], target_domain=target_domain)

        if action == "Specialize":
            local_nodes = theory.active_nodes(target_domain)
            if len(targets) > 1 or (local_nodes and not targets) or not patch.proposed_guard:
                raise ValueError("Specialize requires a guarded child or a guarded first domain mechanism")
            if any(theory.nodes[nid].domain != target_domain for nid in patch.requested_dependencies):
                raise ValueError("Specialize cannot introduce cross-domain dependencies")
        elif action in {"Generalize", "Reground"}:
            if not targets or set(targets) & set(patch.requested_dependencies):
                raise ValueError("Promotion requires explicit parents distinct from active dependencies")
            if action == "Reground" and (target_domain != obs.domain or not obs.is_interventional or obs.intervened_var is None):
                raise ValueError("Reground requires declared interventional evidence")
        else:
            raise ValueError(f"Unsupported patch operation {action}")

        if not has_expression or (patch.proposed_expression and patch.basis_terms):
            raise ValueError("Provide one symbolic expression or a basis")
        role_map = dict(patch.feature_role_map)
        if set(role_map.values()) - set(declared_features):
            raise ValueError("Role map references unavailable features")
        if any(not role.isidentifier() or (role in declared_features and role != name)
               for role, name in role_map.items()):
            raise ValueError("Roles cannot overwrite observed features")
        if patch.basis_terms and (patch.linear_parameters or patch.nonlinear_parameters or patch.parameter_constraints):
            raise ValueError("Parameter declarations require a symbolic expression")
        if len(patch.basis_terms) > MAX_COMPACT_BASIS_TERMS:
            raise ValueError("Basis exceeds the compact promotion limit")

        guard = list(patch.proposed_guard or ())
        if action == "Specialize" and local_targets:
            parent = local_targets[0]
            inherited_roles = theory._effective_role_map(parent, target_domain)
            guard_variables = extract_basis_variables([str(rule["field"]) for rule in parent.scope_guard])
            if any(role in role_map and role_map[role] != inherited_roles.get(role, role)
                   for role in {*inherited_roles, *guard_variables}):
                raise ValueError("Specialize cannot rebind inherited scope or feature roles")
            role_map = {**inherited_roles, **role_map}
            guard = [*parent.scope_guard, *guard]
        if guard:
            guard_vars = set(extract_basis_variables([str(rule["field"]) for rule in guard]))
            if guard_vars - (set(declared_features) | set(role_map.keys())):
                raise ValueError("Guard references undeclared features outside target domain")

        fit_batches = []
        for batch in batches:
            rows = np.asarray(batch.x_rows)
            mask = evaluate_scope_guard_mask(
                guard, batch.feature_names, rows, feature_role_map=role_map,
            )
            if np.any(mask):
                fit_batches.append(replace(
                    batch, x_rows=tuple(map(tuple, rows[mask])),
                    y_values=tuple(np.asarray(batch.y_values)[mask]),
                ))
        if target_domain == obs.domain:
            if not fit_batches or fit_batches[-1].evidence_id != obs.evidence_id:
                raise ValueError("Patch has no scope overlap with the incoming observation")
        elif not fit_batches:
            raise ValueError(f"Patch has no scope overlap with historical domain {target_domain!r} obligations")

        exec_ctx = theory.execution_context(
            domain=target_domain,
            node_id=(targets[0] if targets else None),
        )
        c_reg = exec_ctx["concept_registry"]
        c_pbinds = exec_ctx["parameter_bindings"]

        dom_tol = fit_batches[-1].tolerance if fit_batches else obs.tolerance
        metadata: dict[str, Any] = {"tolerance": dom_tol, "created_step": obs.step_index}
        if patch.requested_dependencies:
            metadata["dependency_node_ids"] = list(patch.requested_dependencies)
        if exec_ctx.get("domain_parameter_bindings"):
            metadata["domain_param_bindings"] = deepcopy(exec_ctx["domain_parameter_bindings"])
        if exec_ctx.get("instance_parameter_bindings"):
            metadata["instance_param_bindings"] = deepcopy(exec_ctx["instance_parameter_bindings"])
        terms = list(patch.basis_terms)
        parameters: set[str] = set()
        if patch.proposed_expression:
            parameters = set(patch.linear_parameters + patch.nonlinear_parameters)
            free_vars = set(extract_basis_variables([patch.proposed_expression])) - parameters
            if free_vars - (set(declared_features) | set(role_map.keys())):
                raise ValueError("Symbolic expression references undeclared cross-domain features")
            symbolic = SymbolicMechanism(
                patch.proposed_expression, patch.linear_parameters, patch.nonlinear_parameters,
                patch.parameter_constraints,
            )
            fitted = self._fit_symbolic_on_batches(
                symbolic, fit_batches, role_map, concept_registry=c_reg, concept_param_bindings=c_pbinds,
            )
            metadata["symbolic_mechanism"] = fitted.to_dict()
            terms, weights = [patch.proposed_expression], []
        else:
            if set(extract_basis_variables(terms)) - (set(declared_features) | set(role_map.keys())):
                raise ValueError("Basis terms reference undeclared cross-domain features")
            weights, _, ratio = _fit_basis_across_batches(
                terms, fit_batches, role_map, concept_registry=c_reg, concept_param_bindings=c_pbinds,
            )
            if not math.isfinite(ratio):
                raise ValueError("Basis could not be fitted")

        called_cids = extract_called_concepts(terms)
        if called_cids:
            trans_called = theory._transitive_called_concepts(called_cids)
            metadata["bound_concept_versions"] = {
                cid: c_reg[cid].version for cid in trans_called if cid in c_reg
            }

        candidate = theory.clone()
        nid = self._next_node_id(theory, f"ext_{target_domain}")
        if action != "Specialize":
            for target in targets:
                archived = candidate.nodes[target]
                archived.epistemic_status = "limiting_case"
                archived.limiting_case_of = nid
                archived.version += 1
                candidate.upsert_node(archived)
        node = TheoryNode(
            nid, target_domain,
            "scoped_branch" if action == "Specialize" else "abstract_principle",
            patch.claim or f"{action}: {' + '.join(terms)}",
            basis_terms=terms, weights=weights, feature_role_map=role_map,
            scope_guard=guard, parent_node_ids=list(targets) if action == "Specialize" else [],
            child_node_ids=[] if action == "Specialize" else list(targets),
            causal_parents=[role_map.get(name, name) for name in extract_basis_variables(terms)
                            if name not in parameters],
            epistemic_level="L2_interventional_invariant" if action == "Reground" else "L1_observational",
            metadata=metadata,
        )
        if called_cids:
            x_fit_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in fit_batches if b.x_rows])
            node.lipschitz_bound = estimate_node_lipschitz_bound(
                node,
                x_fit_cat,
                declared_features,
                role_map=role_map,
                concept_registry=c_reg,
                concept_param_bindings=c_pbinds,
            )
        candidate.upsert_node(node)
        candidate.validate_graph_integrity()
        proposal = CandidateProposal(
            action, candidate, nid, list(targets), requested_operation=action, effective_operation=action,
        )
        if action in {"Generalize", "Reground"}:
            ref_new_obs = obs if target_domain == obs.domain else fit_batches[-1]
            proposal.certificate = build_conservative_extension_certificate(
                action=action, prior_theory=theory, candidate_theory=candidate, candidate_node=node,
                parent_nodes=local_targets, domain_obligations=list(theory.obligations.values()),
                new_obs=ref_new_obs, initial_new_rmse=initial_rmse,
            )
            if not proposal.certificate.approved:
                raise ValueError(proposal.certificate.reason)
        return [proposal]

    def _fit_symbolic_on_batches(
        self,
        mechanism: SymbolicMechanism,
        batches: list[WorldObservation],
        role_map: dict[str, str],
        *,
        concept_registry: dict[str, ConceptContract] | None = None,
        concept_param_bindings: dict[str, dict[str, float]] | None = None,
    ) -> SymbolicMechanism:
        roles = tuple(_symbolic_input_roles(mechanism))
        features = tuple(role_map.get(role, role) for role in roles)
        use_nll_fit = self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
        present = self._deduplicate_batches(batches) if use_nll_fit else [batch for batch in batches if batch.x_rows]
        res_kw: dict[str, Any] = {"residual_scale": self._batch_row_weights(present)} if use_nll_fit else {}
        if concept_param_bindings is not None:
            res_kw["concept_param_bindings"] = concept_param_bindings
        feature_names = present[-1].feature_names
        if all(batch.feature_names == feature_names for batch in present):
            return fit_symbolic_mechanism(
                mechanism,
                feature_names,
                np.concatenate([np.asarray(batch.x_rows) for batch in present]),
                np.concatenate([np.asarray(batch.y_values) for batch in present]),
                feature_role_map=role_map,
                concept_registry=concept_registry,
                **res_kw,
            )
        parameters = set(mechanism.linear_parameters) | set(mechanism.nonlinear_parameters)
        if any(
            parameters.intersection(batch.feature_names) for batch in present
        ):
            raise ValueError("Symbolic parameters cannot shadow observed features")
        return fit_symbolic_mechanism(
            mechanism,
            roles,
            np.vstack([_observation_columns(batch, features) for batch in present]),
            np.concatenate([np.asarray(batch.y_values) for batch in present]),
            concept_registry=concept_registry,
            **res_kw,
        )

    def _refit_external_target(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        target: TheoryNode,
        *,
        target_domain: str | None = None,
    ) -> list[CandidateProposal]:
        if target.metadata.get("composition_mode") or target.metadata.get("structural_equations"):
            raise ValueError("External refit requires an independently parameterized target")
        eff_dom = target_domain or obs.domain
        candidate = theory.clone()
        node = candidate.nodes[target.node_id]
        if eff_dom == obs.domain:
            batches = self._patch_batches(theory, obs, include_unresolved=False)
        else:
            batches = [
                obl.observation
                for obl in theory.obligations.values()
                if obl.domain == eff_dom and obl.observation.x_rows and obl.ever_validated
                and int(obl.observation.step_index) <= int(obs.step_index)
            ]
            if not batches:
                raise ValueError(f"Historical domain {eff_dom!r} has no validated batches to refit")
        role_map = candidate._effective_role_map(node, eff_dom)
        exec_ctx = candidate.execution_context(domain=eff_dom, node_id=node.node_id)
        if node.metadata.get("symbolic_mechanism"):
            fitted = self._fit_symbolic_on_batches(
                SymbolicMechanism.from_dict(node.metadata["symbolic_mechanism"]),
                batches,
                role_map,
                concept_registry=exec_ctx["concept_registry"],
                concept_param_bindings=exec_ctx["parameter_bindings"],
            )
            node.metadata["symbolic_mechanism"] = fitted.to_dict()
        else:
            weights, _, ratio = _fit_basis_across_batches(
                node.basis_terms,
                batches,
                role_map,
                concept_registry=exec_ctx["concept_registry"],
                concept_param_bindings=exec_ctx["parameter_bindings"],
            )
            if not math.isfinite(ratio):
                raise ValueError("Target parameters could not be refitted")
            node.weights = weights
        node.version += 1
        candidate.upsert_node(node)
        return [
            CandidateProposal(
                "LocalRefit",
                candidate,
                node.node_id,
                requested_operation="LocalRefit",
                effective_operation="LocalRefit",
            )
        ]

    @staticmethod
    def _validate_external_delta(
        theory: GlobalTheoryState, proposal: CandidateProposal, patch: TheoryPatch,
    ) -> None:
        candidate = proposal.candidate_theory
        candidate.validate_graph_integrity()
        previous, revised = theory.nodes, candidate.nodes
        added = revised.keys() - previous.keys()
        removed = previous.keys() - revised.keys()
        changed = {nid for nid in previous.keys() & revised.keys()
                   if previous[nid].to_dict() != revised[nid].to_dict()}
        action = patch.operation
        targets = set(patch.target_node_ids)
        if removed:
            raise ValueError("Patches cannot erase existing mechanisms")
        if action == "InventOperator" or patch.concept_spec is not None or patch.wormhole_specs:
            if proposal.primary_node_id not in revised or revised[proposal.primary_node_id].epistemic_status != "active":
                raise ValueError("External concept patch must produce an active primary predictor node")
            for add_nid in added:
                if add_nid != proposal.primary_node_id and revised[add_nid].layer_role != "concept":
                    raise ValueError(f"Unexpected added node {add_nid!r} in external concept patch")
            return
        if action in {"Reuse", "NoChange"} and (added or changed or candidate.theory_sha256() != theory.theory_sha256()):
            raise ValueError(f"{action} changed theory semantics")
        if action == "LocalRefit":
            if added or changed - targets:
                raise ValueError("LocalRefit changed the theory topology")
            for nid in changed:
                old, new = previous[nid].to_dict(), revised[nid].to_dict()
                for spec in (old, new):
                    for field_name in ("weights", "version", "lipschitz_bound"):
                        spec.pop(field_name)
                    symbolic = spec["metadata"].get("symbolic_mechanism")
                    if symbolic is not None:
                        symbolic.pop("parameter_values", None)
                if old != new:
                    raise ValueError("LocalRefit changed more than existing parameters")
        if action == "Specialize":
            if changed or added != {proposal.primary_node_id}:
                raise ValueError("Specialize must only add its guarded child")
            node = revised[proposal.primary_node_id]
            if not node.scope_guard or node.layer_role != "scoped_branch" or set(node.parent_node_ids) != targets:
                raise ValueError("Specialize attempted an ancestor lift")
        if action in {"Generalize", "Reground"}:
            if added != {proposal.primary_node_id} or changed != targets:
                raise ValueError("Promotion must add one ancestor and archive only its explicit parents")
            node = revised[proposal.primary_node_id]
            if node.layer_role != "abstract_principle" or set(node.child_node_ids) != targets or any(
                revised[nid].limiting_case_of != node.node_id or revised[nid].epistemic_status != "limiting_case"
                for nid in targets
            ):
                raise ValueError("Invalid promoted ancestor or archival bindings")

    def _propose_from_external_hook(
        self, theory: GlobalTheoryState, obs: WorldObservation, diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult, initial_rmse: float,
    ) -> list[CandidateProposal]:
        if self.external_proposer is None or (not self.u4_empowered_mode and self.concept_instantiation_enabled and not self.concept_evolution_enabled):
            return []
        public_state = theory.clone()
        public_state.verification_receipts = type(theory.verification_receipts)()
        public_state._u4_direct_full_theory_allowed = self.u4_direct_full_theory_enabled
        wrapper = getattr(self, "_m12_policy_wrapper_ref", None)
        if self.u4_empowered_mode and getattr(wrapper, "_pending_step_decisions", None):
            wrapper._pending_step_decisions[-1]["external_proposer_called"] = True
        raw = self.external_proposer(
            public_state, WorldObservation.from_dict(obs.to_dict()), deepcopy(diagnosis), deepcopy(blanket),
        )
        if raw is None:
            return []
        items = raw if isinstance(raw, list) else [raw]
        proposals: list[CandidateProposal] = []
        base = theory.theory_sha256()
        prefix_base = None

        # Parse items and preserve independent singletons (`compound_group_id is None`) while grouping
        # patches sharing a non-empty `compound_group_id` into atomic dependency-closed transactions (`G1`).
        ordered_units: list[tuple[str | None, list[TheoryPatch]]] = []
        group_index_map: dict[str, int] = {}
        failed_groups: set[str] = set()

        for item in items:
            raw_gid = item.get("compound_group_id") if isinstance(item, dict) else getattr(item, "compound_group_id", None)
            try:
                if type(item) is TheoryPatch:
                    patch = TheoryPatch.from_dict(asdict(item))
                elif isinstance(item, dict):
                    patch = TheoryPatch.from_dict(item)
                else:
                    raise ValueError("External proposers may only return TheoryPatch")
                if patch.base_theory_sha256 != base:
                    if self.u4_empowered_mode and prefix_base is None:
                        from .m11_live_llm_bridge import prefix_filtered_theory_sha256

                        prefix_base = prefix_filtered_theory_sha256(theory, obs.step_index)
                    if not self.u4_empowered_mode or patch.base_theory_sha256 != prefix_base:
                        raise ValueError("Patch base is stale")
                gid = patch.compound_group_id
                if gid is None:
                    ordered_units.append((None, [patch]))
                else:
                    if gid in group_index_map:
                        ordered_units[group_index_map[gid]][1].append(patch)
                    else:
                        group_index_map[gid] = len(ordered_units)
                        ordered_units.append((gid, [patch]))
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, RecursionError, np.linalg.LinAlgError) as exc:
                if isinstance(raw_gid, str) and raw_gid.strip():
                    failed_groups.add(raw_gid.strip())
                theory.verification_receipts.record(
                    "rejected_candidate_work", evidence_id=obs.evidence_id,
                    stage="patch_validation", reason=str(exc),
                )

        action_priority = {"InventOperator": 4, "Reground": 3, "Generalize": 3, "Unify": 2, "Specialize": 1, "LocalRefit": 0}
        for gid, unit_patches in ordered_units:
            if gid is not None and gid in failed_groups:
                continue
            try:
                if len(unit_patches) == 1:
                    patch = unit_patches[0]
                    for proposal in self._apply_external_patch(theory, obs, diagnosis, patch, initial_rmse):
                        self._validate_external_delta(theory, proposal, patch)
                        proposals.append(proposal)
                    continue

                # Multi-patch atomic `compound_group_id` transaction (`G1`)
                work_th = theory.clone()
                step_proposals: list[CandidateProposal] = []
                for s_idx, sub_patch in enumerate(unit_patches):
                    rebased = replace(sub_patch, base_theory_sha256=work_th.theory_sha256())
                    sub_diag = (
                        diagnosis
                        if s_idx == 0
                        else self._diagnose_observation(work_th, obs, work_th.explain_obligation(obs, update_ledger=False))
                    )
                    sub_out = self._apply_external_patch(work_th, obs, sub_diag, rebased, initial_rmse)
                    if not sub_out:
                        raise ValueError(f"Compound group {gid!r} step {s_idx} produced no candidate")
                    chosen_sub = sub_out[0]
                    self._validate_external_delta(work_th, chosen_sub, rebased)
                    step_proposals.append(chosen_sub)
                    work_th = chosen_sub.candidate_theory

                work_th.validate_graph_integrity()
                obs_dom_subs = [
                    sp for sp in step_proposals
                    if sp.primary_node_id in work_th.nodes and work_th.nodes[sp.primary_node_id].domain == obs.domain
                ]
                primary_sub = obs_dom_subs[-1] if obs_dom_subs else step_proposals[-1]
                best_act_sub = max(step_proposals, key=lambda sp: action_priority.get(sp.action, 0))
                combined_action = best_act_sub.action
                combined_cert: ConservativeExtensionCert | None = None
                if combined_action in {"Generalize", "Reground"}:
                    c_node = work_th.nodes[primary_sub.primary_node_id]
                    p_nodes = [theory.nodes[pid] for pid in primary_sub.parent_node_ids if pid in theory.nodes]
                    combined_cert = build_conservative_extension_certificate(
                        action=combined_action,
                        prior_theory=theory,
                        candidate_theory=work_th,
                        candidate_node=c_node,
                        parent_nodes=p_nodes,
                        domain_obligations=list(theory.obligations.values()),
                        new_obs=obs,
                        initial_new_rmse=initial_rmse,
                    )
                    if not combined_cert.approved:
                        raise ValueError(combined_cert.reason)
                proposals.append(
                    CandidateProposal(
                        action=combined_action,
                        candidate_theory=work_th,
                        primary_node_id=primary_sub.primary_node_id,
                        parent_node_ids=list(primary_sub.parent_node_ids),
                        certificate=combined_cert,
                        k_free_target=sum(int(sp.k_free_target) for sp in step_proposals),
                        donor_support_rows=max((int(sp.donor_support_rows) for sp in step_proposals), default=0),
                        requested_operation=unit_patches[0].operation,
                        effective_operation=combined_action,
                    )
                )
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, RecursionError, np.linalg.LinAlgError) as exc:
                theory.verification_receipts.record(
                    "rejected_candidate_work", evidence_id=obs.evidence_id,
                    stage="patch_validation", reason=str(exc),
                )
        return proposals

    # ------------------------------------------------------------------
    # GlobalConsistencyGate & Objective Scoring
    # ------------------------------------------------------------------

    @staticmethod
    def _diagnose_observation(
        theory: GlobalTheoryState, obs: WorldObservation, initial: ExplanationObligation,
    ) -> ConflictDiagnosis:
        return ContradictionEngine.diagnose(theory, obs, prediction=initial.prediction_result)

    def evaluate_candidate(
        self, theory: GlobalTheoryState, obs: WorldObservation, proposal: CandidateProposal,
        *, use_blanket: bool | None = None, diagnosis: ConflictDiagnosis | None = None,
    ) -> CandidateProposal:
        """Verify a candidate using exact calls and reusable, version-bound receipts."""
        cand_th = proposal.candidate_theory
        receipts = theory.verification_receipts
        receipts.record("candidate_eval", evidence_id=obs.evidence_id,
                        candidate_id=proposal.primary_node_id, action=proposal.action)
        proposal.gate_passed = False

        def reject(reason: str) -> CandidateProposal:
            proposal.gate_reason = reason
            receipts.record(
                "rejected_candidate_work", evidence_id=obs.evidence_id,
                candidate_id=proposal.primary_node_id, stage="candidate_eval", reason=reason,
            )
            return proposal

        try:
            cand_th.validate_graph_integrity()
        except ValueError as exc:
            return reject(f"graph_integrity:{exc}")
        if proposal.action not in self.allowed_actions:
            return reject("arm_capability")

        retained_certificate = proposal.certificate
        certificate_failure = ""
        if (proposal.action in {"Collapse", "Generalize", "Reground"} or retained_certificate is not None) and (
            retained_certificate is None or not retained_certificate.approved
            or not is_certificate_currently_valid(cand_th, retained_certificate)
        ):
            certificate_failure = "promotion_requires_current_certificate"
        if proposal.action == "Collapse" and (
            retained_certificate is None or retained_certificate.mdl_compression_delta >= 0.0
            or cand_th.total_mdl_bits() >= theory.total_mdl_bits()
        ):
            certificate_failure = "collapse_requires_certified_compression"

        incremental = self.use_blanket if use_blanket is None else use_blanket
        if incremental:
            blanket = DynamicRevisionBlanket.compute_candidate_blanket(
                theory, cand_th, conflict_evidence_id=obs.evidence_id,
                is_interventional=obs.is_interventional, intervened_var=obs.intervened_var,
            )
            # A witness belongs to the source version it validated. Check both sides of
            # the edit so advancing that version cannot turn an existing dependency into cache reuse.
            if self.u4_empowered_mode:
                for state in (theory, cand_th):
                    if not any(n.metadata.get("shared_dependency_evidence") for n in state.nodes.values()):
                        continue
                    for root in blanket.b_edit_nodes:
                        if root not in state.nodes:
                            continue
                        scope = compute_selective_propagation_sets(state, root, include_unlinked_candidates=False)
                        blanket.b_verify_nodes = sorted(set(blanket.b_verify_nodes).union(scope["b_verify_node_ids"]))
                        blanket.b_inspect_nodes = sorted(set(blanket.b_inspect_nodes).union(scope["b_inspect_node_ids"]))
                        blanket.expanded_to_global |= len(scope["affected_domains"]) > 1
                        recheck = set(blanket.obligations_to_reverify).union(scope["affected_obligation_ids"])
                        blanket.obligations_to_reverify = sorted(recheck)
                        blanket.obligations_certificate_reused = [eid for eid in blanket.obligations_certificate_reused
                                                                  if eid not in recheck]
        else:
            blanket = RevisionBlanketResult(
                conflict_evidence_id=obs.evidence_id,
                b_edit_nodes=sorted(cand_th.nodes),
                b_verify_nodes=sorted(cand_th.nodes),
                b_inspect_nodes=sorted(cand_th.nodes),
                b_boundary_nodes=[],
                obligations_to_reverify=list(dict.fromkeys([*theory.obligations, obs.evidence_id])),
                obligations_certificate_reused=[],
                expanded_to_global=True,
            )
        proposal.blanket = blanket
        reverified: dict[str, ExplanationObligation] = {}
        results: dict[str, ExplanationObligation] = {}
        hist_ratios = []
        unresolved_ratios = []
        retention_failure = ""
        reverify_set = set(blanket.obligations_to_reverify)
        for eid, old in theory.obligations.items():
            if eid == obs.evidence_id:
                continue
            if eid in reverify_set:
                checked = cand_th.explain_obligation(old, update_ledger=False, step_index=obs.step_index)
                reverified[eid] = checked
            else:
                checked = old
                receipts.record("cert_reuse", evidence_id=eid, candidate_id=proposal.primary_node_id,
                                certificate_hash=old.certificate_hash)
            results[eid] = checked
            if not _obligation_passes_retention(old, checked) and not retention_failure:
                retention_failure = f"historical_retention_violated:{eid}:{checked.execution_status}:{checked.residual_rmse:.6f}"
            if old.ever_validated:
                hist_ratios.append(self._normalized_obligation_loss(checked))
            elif old.epistemic_status in {"unresolved", "refuted"}:
                unresolved_ratios.append(self._normalized_obligation_loss(checked))

        new_ev = cand_th.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
        new_resolved = _observation_passed(new_ev)
        p_node_eval = cand_th.nodes.get(proposal.primary_node_id)
        resolves_historical_debt_only = bool(
            not new_resolved
            and p_node_eval is not None
            and p_node_eval.domain not in {obs.domain, "*", "global", "abstract", "concept"}
            and any(
                old.epistemic_status in {"unresolved", "refuted"} and _observation_passed(results[eid])
                for eid, old in theory.obligations.items()
                if eid != obs.evidence_id and eid in results
            )
        )
        if (proposal.action == "NoChange" or resolves_historical_debt_only) and not new_resolved:
            if diagnosis is None:
                initial = theory.explain_obligation(obs, update_ledger=False)
                diagnosis = self._diagnose_observation(theory, obs, initial)
            new_ev.epistemic_status = (
                "noise_compatible"
                if (proposal.action == "NoChange" and diagnosis.conflict_kind == "noise_only")
                else "unresolved"
            )
        reverified[obs.evidence_id] = results[obs.evidence_id] = new_ev
        proposal.reverified_obligations = reverified
        proposal.verification_results = results
        proposal.new_rmse = new_ev.residual_rmse
        proposal.history_loss = float(np.mean(hist_ratios)) if hist_ratios else 0.0
        proposal.unresolved_loss = float(np.mean(unresolved_ratios)) if unresolved_ratios else 0.0
        proposal.new_loss = self._normalized_obligation_loss(new_ev)
        proposal.mdl_bits = cand_th.total_mdl_bits()
        if self.epistemic_scoring_mode == "corroboration_aware":
            eff_mdl, overfit_pen, k_free_t, donor_rows_t = self._compute_corroboration_objective_terms(
                theory=theory,
                obs=obs,
                proposal=proposal,
                raw_mdl_bits=proposal.mdl_bits,
            )
            proposal.effective_mdl_bits = eff_mdl
            proposal.overfit_penalty = overfit_pen
            proposal.k_free_target = k_free_t
            proposal.donor_support_rows = donor_rows_t
            proposal.objective_score = (
                proposal.history_loss
                + 0.75 * proposal.unresolved_loss
                + proposal.new_loss
                + self.lambda_mdl * proposal.effective_mdl_bits
                + proposal.overfit_penalty
                + self.mu_cost * INTRINSIC_ACTION_COSTS[proposal.action]
            )
        elif self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE:
            # `U24-G1`: Pure bits objective `J_epistemic(H) = L_M(H) + L_D(H)` (epistemic score strictly separated from search cost!)
            l_m_bits = cand_th.canonical_graph_mdl_bits()
            all_public_obls: list[ExplanationObligation] = [
                results[eid] for eid in theory.obligations.keys() if eid in results
            ]
            if obs.evidence_id not in theory.obligations and obs.evidence_id in results:
                all_public_obls.append(results[obs.evidence_id])
            l_d_bits = cand_th.unique_evidence_nll_bits(
                all_public_obls,
                noise_scale_ratio=self.public_noise_scale_ratio,
                precomputed_results=results,
            )
            proposal.effective_mdl_bits = l_m_bits
            proposal.overfit_penalty = 0.0
            proposal.objective_score = float(l_m_bits + l_d_bits)
        else:
            proposal.effective_mdl_bits = proposal.mdl_bits
            proposal.overfit_penalty = 0.0
            proposal.objective_score = (
                proposal.history_loss + 0.75 * proposal.unresolved_loss + proposal.new_loss
                + self.lambda_mdl * proposal.mdl_bits + self.mu_cost * INTRINSIC_ACTION_COSTS[proposal.action]
            )

        if certificate_failure or retention_failure:
            return reject(certificate_failure or retention_failure)
        if not new_resolved and proposal.action != "NoChange" and not resolves_historical_debt_only:
            return reject(f"new_contradiction_unresolved:{new_ev.execution_status}:{new_ev.residual_rmse:.6f}")
        proposal.gate_passed = True
        proposal.gate_reason = "ok"
        return proposal

    @staticmethod
    def _effective_node_free_parameters(
        cand_th: GlobalTheoryState,
        node: TheoryNode,
        domain_batches: list[WorldObservation],
    ) -> int:
        """Compute representation-consistent free parameter proxy (`G5` / `P1-02`: linear design rank + free nonlinear params)."""
        b_wid = node.metadata.get("bound_wormhole_id")
        if (
            b_wid is not None
            and str(b_wid) in cand_th.wormholes
            and node.metadata.get("wormhole_sync_donor")
        ):
            wh = cand_th.wormholes[str(b_wid)]
            sc_in = sum(1 for v in (wh.input_mapping.get("scales") or {}).values() if abs(float(v) - 1.0) > 1e-9)
            sh_in = sum(1 for v in (wh.input_mapping.get("shifts") or {}).values() if abs(float(v)) > 1e-9)
            sc_out = 1 if abs(float(wh.output_mapping.get("scale", 1.0)) - 1.0) > 1e-9 else 0
            sh_out = 1 if abs(float(wh.output_mapping.get("shift", 0.0))) > 1e-9 else 0
            return sc_in + sh_in + sc_out + sh_out

        present = [b for b in domain_batches if b.x_rows]
        fnames = present[-1].feature_names if present else ()
        x_cat = (
            np.vstack([np.asarray(b.x_rows, dtype=float) for b in present if b.feature_names == fnames])
            if present
            else np.zeros((0, 0), dtype=float)
        )
        rmap = cand_th._effective_role_map(node, present[-1].domain if present else node.domain)

        concept_reg = cand_th.all_concept_contracts()
        sym_raw = node.metadata.get("symbolic_mechanism")
        if sym_raw is not None:
            m_obj = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
            constraints = m_obj.parameter_constraints or {}
            free_nl = sum(
                1
                for p_name in m_obj.nonlinear_parameters
                if constraints.get(p_name, (None, None))[0] != constraints.get(p_name, (0.0, 1.0))[1]
            )
            free_lin = [
                p_name
                for p_name in m_obj.linear_parameters
                if constraints.get(p_name, (None, None))[0] != constraints.get(p_name, (0.0, 1.0))[1]
            ]
            if x_cat.shape[0] >= 1 and free_lin:
                try:
                    env_base = build_feature_env(fnames, x_cat, rmap)
                    zero_lin = {lp: 0.0 for lp in m_obj.linear_parameters}
                    base_params = {**m_obj.parameter_values, **zero_lin}
                    y0 = np.broadcast_to(
                        evaluate_basis_term(
                            m_obj.expression, {**env_base, **base_params}, strict=False, concept_registry=concept_reg
                        ),
                        (x_cat.shape[0],),
                    )
                    cols = []
                    for lp in free_lin:
                        p_one = {**base_params, lp: 1.0}
                        yj = np.broadcast_to(
                            evaluate_basis_term(
                                m_obj.expression, {**env_base, **p_one}, strict=False, concept_registry=concept_reg
                            ),
                            (x_cat.shape[0],),
                        )
                        cols.append(np.asarray(yj, dtype=float) - np.asarray(y0, dtype=float))
                    j_mat = np.column_stack(cols)
                    if np.all(np.isfinite(j_mat)):
                        return int(np.linalg.matrix_rank(j_mat, tol=1e-9)) + free_nl
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                    pass
            return len(free_lin) + free_nl

        rank_lin = len(node.weights)
        if x_cat.shape[0] >= 1 and node.basis_terms:
            try:
                phi = evaluate_basis_matrix(
                    node.basis_terms, fnames, x_cat, feature_role_map=rmap, concept_registry=concept_reg
                )
                if np.all(np.isfinite(phi)):
                    rank_lin = int(np.linalg.matrix_rank(phi, tol=1e-9))
            except (ArithmeticError, KeyError, ValueError, SyntaxError, np.linalg.LinAlgError):
                pass
        nl_sat = sum(1 for t in node.basis_terms if _is_rational_saturation_skeleton([t])[0])
        return rank_lin + nl_sat

    def _compute_corroboration_objective_terms(
        self,
        *,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        proposal: CandidateProposal,
        raw_mdl_bits: float,
    ) -> tuple[float, float, int, int]:
        """Compute `(effective_mdl_bits, overfit_penalty, k_free_target, donor_support_rows)` (`U1.2` / `G5`)."""
        cand_th = proposal.candidate_theory
        p_node = cand_th.nodes.get(proposal.primary_node_id)

        target_dom_batches = [
            obl.observation
            for eid, obl in theory.obligations.items()
            if eid != obs.evidence_id and obl.domain == obs.domain and (obl.ever_validated or eid.endswith("_active_query"))
        ] + [obs]
        n_target = sum(len(b.x_rows) for b in target_dom_batches)

        if proposal.action in {"Reuse", "NoChange", "Collapse"}:
            k_free = 0
        elif p_node is None:
            k_free = max(0, int(proposal.k_free_target))
        elif proposal.action == "Unify" and (
            p_node.metadata.get("wormhole_sync_donor") or p_node.domain in {"*", "global"}
        ):
            k_free = max(0, int(proposal.k_free_target))
        else:
            base_k = self._effective_node_free_parameters(cand_th, p_node, target_dom_batches)
            if proposal.action == "Specialize":
                k_free = max(int(proposal.k_free_target), base_k + len(p_node.scope_guard))
            elif proposal.action == "Unify":
                k_free = max(int(proposal.k_free_target), base_k)
            else:
                k_free = base_k if proposal.k_free_target == 0 else max(int(proposal.k_free_target), base_k)

        donor_rows = max(0, int(proposal.donor_support_rows))
        if donor_rows == 0 and p_node is not None:
            b_wid = p_node.metadata.get("bound_wormhole_id")
            if b_wid is not None and str(b_wid) in cand_th.wormholes:
                wh_b = cand_th.wormholes[str(b_wid)]
                if wh_b.source_node_id in theory.nodes:
                    donor_rows, _ = self._donor_support_info(theory, theory.nodes[wh_b.source_node_id])
            elif proposal.action in {"Unify", "AncestorReweight", "Generalize", "Reground"}:
                ref_ids = {proposal.primary_node_id, *proposal.parent_node_ids}
                unique_hist_rows: set[tuple[str, int]] = set()
                for eid, obl in theory.obligations.items():
                    if obl.domain == obs.domain or not obl.ever_validated or obl.epistemic_status not in {"explained", "reinterpreted"}:
                        continue
                    if set(obl.explanation_path) & ref_ids:
                        for r_i in range(len(obl.observation.x_rows)):
                            unique_hist_rows.add((eid, r_i))
                donor_rows = len(unique_hist_rows)

        if k_free <= 0:
            overfit_penalty = 0.0
        else:
            ht_num = float(k_free) * (float(k_free) + 1.0)
            if proposal.action == "AncestorReweight":
                n_eff_fit = float(n_target + donor_rows)
                ht_den = max(1.0, n_eff_fit - float(k_free) - 1.0) + 0.5
                overfit_penalty = self.dof_penalty_gamma * (ht_num / ht_den)
            else:
                ht_den = max(1.0, float(n_target) - float(k_free) - 1.0) + 0.5
                corrob_factor = 1.0 + math.log1p(float(donor_rows) / max(1.0, float(n_target)))
                overfit_penalty = self.dof_penalty_gamma * (ht_num / ht_den) / corrob_factor

        # Action-invariant state-pure graph MDL (`G5` / `P1-02`): identical `cand_th` -> identical `eff_mdl`!
        _ = raw_mdl_bits
        eff_mdl = cand_th.effective_graph_mdl_bits()
        return eff_mdl, overfit_penalty, k_free, donor_rows

    @staticmethod
    def _normalized_obligation_loss(obligation: ExplanationObligation) -> float:
        if obligation.execution_status != "VALID_IN_SCOPE" or not obligation.explanation_path:
            return 4.0
        return min(4.0, obligation.residual_rmse / obligation.tolerance)

    # ------------------------------------------------------------------
    # Active Disambiguation (`AcquireObservation`)
    # ------------------------------------------------------------------

    @staticmethod
    def _node_used_variables(node: TheoryNode | None) -> tuple[str, ...]:
        if node is None:
            return ()
        vars_found: list[str] = []
        for raw_v in extract_basis_variables(node.basis_terms):
            mapped_v = node.feature_role_map.get(raw_v, raw_v)
            if mapped_v not in vars_found:
                vars_found.append(mapped_v)
        sym = node.metadata.get("symbolic_mechanism")
        if isinstance(sym, dict) and sym.get("expression"):
            try:
                mech = SymbolicMechanism.from_dict(sym)
                for r in _symbolic_input_roles(mech):
                    mapped = node.feature_role_map.get(r, r)
                    if mapped not in vars_found:
                        vars_found.append(mapped)
            except (TypeError, ValueError, SyntaxError):
                pass
        return tuple(vars_found)

    @staticmethod
    def _proposal_structure(proposal: CandidateProposal, *, normalize_guard_zeros: bool = False) -> tuple[Any, ...]:
        node = proposal.candidate_theory.nodes.get(proposal.primary_node_id)
        if node is None:
            return (proposal.action,)
        variables, _, skeleton = canonicalize_basis_skeleton(node.basis_terms)
        sym = node.metadata.get("symbolic_mechanism")
        sym_expr = (
            sym.expression
            if isinstance(sym, SymbolicMechanism)
            else (sym.get("expression", "") if isinstance(sym, dict) else "")
        )
        b_wid = node.metadata.get("bound_wormhole_id")
        wh_sig = ""
        if b_wid is not None and str(b_wid) in proposal.candidate_theory.wormholes:
            wh_obj = proposal.candidate_theory.wormholes[str(b_wid)]
            wh_sig = canonical_json_hash(
                (wh_obj.source_node_id, wh_obj.morphism_kind, wh_obj.input_mapping, wh_obj.output_mapping)
            )
        called_c = extract_node_called_concepts(node)
        if called_c:
            all_c = proposal.candidate_theory.all_concept_contracts()
            trans_c = proposal.candidate_theory._transitive_called_concepts(called_c)
            wh_sig = canonical_json_hash(
                (wh_sig, [(cid, all_c[cid].semantic_digest() if cid in all_c else "") for cid in trans_c])
            )
        guard = node.scope_guard
        if normalize_guard_zeros and guard:
            def guard_value(value: Any) -> Any:
                if isinstance(value, (tuple, list)):
                    return [guard_value(v) for v in value]
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    return float(value) or 0.0
                return value

            guard = [{**rule, "value": guard_value(rule["value"])} if "value" in rule else rule for rule in guard]
        return (
            proposal.action,
            node.domain,
            tuple(variables),
            skeleton,
            tuple(node.causal_parents),
            tuple(node.causal_edges),
            canonical_json_hash(node.to_dict()["metadata"].get("structural_equations")),
            canonical_json_hash(guard),
            canonical_json_hash(node.feature_role_map),
            canonical_json_hash(node.metadata.get("domain_role_maps", {})),
            sym_expr,
            wh_sig,
        )

    @staticmethod
    def _winner_key(proposal: CandidateProposal) -> tuple[float, float]:
        return proposal.objective_score, INTRINSIC_ACTION_COSTS.get(proposal.action, 1.0)

    def _closure_law_key(self, proposal: CandidateProposal) -> tuple[Any, ...]:
        key = self._proposal_structure(proposal, normalize_guard_zeros=self.u4_empowered_mode)[1:]
        node = proposal.candidate_theory.nodes.get(proposal.primary_node_id)
        if not self.u4_empowered_mode or node is None:
            return key
        symbolic = node.metadata.get("symbolic_mechanism") or {}
        params = symbolic.parameter_values if isinstance(symbolic, SymbolicMechanism) else symbolic.get("parameter_values", {})
        return (*key, tuple(node.basis_terms), tuple(float(w) or 0.0 for w in node.weights),
                tuple(sorted((k, float(v) or 0.0) for k, v in params.items())))

    @staticmethod
    def _unidentified_extrapolation(best: CandidateProposal, obs: WorldObservation | None) -> bool:
        node = best.candidate_theory.nodes.get(best.primary_node_id)
        meta = node.metadata if node is not None else {}
        support = meta.get("parameter_support_summary") or {}
        k_free = max(0, best.k_free_target)
        if (isinstance(support, dict) and "unidentified" in (support.get("identifiability_status") or {}).values()
                and int(support.get("unique_support_rows") or 0) <= max(1, k_free)):
            return True
        if meta.get("uncorroborated_extrapolation"):
            return True
        if best.action in {"Unify", "ConceptInstantiate"}:
            shifts = (meta.get("wormhole_input_mapping") or {}).get("shifts") or {}
            if k_free >= 5 or any(abs(float(v)) > 1e-6 for v in shifts.values()):
                return True
        if obs is None or len(obs.x_rows) < 3 or len(obs.feature_names) < 2:
            return False
        x = np.asarray(obs.x_rows, dtype=float)
        return bool(np.any(np.std(x, axis=0) < 1e-6) or np.linalg.matrix_rank(x - x.mean(axis=0)) < x.shape[1])

    def _closure_rivals(
        self, passing: list[CandidateProposal], obs: WorldObservation | None,
    ) -> tuple[int, list[tuple[CandidateProposal, CandidateProposal]]]:
        distinct = {}
        for candidate in sorted(passing, key=self._winner_key):
            distinct.setdefault(self._closure_law_key(candidate), candidate)
        best, *others = distinct.values()
        # A caller without the observation cannot rule out deficient input rank.
        extrapolating = obs is None or self._unidentified_extrapolation(best, obs)
        return len(distinct), [(best, other) for other in others
                               if extrapolating or other.objective_score <= best.objective_score + 12.0]

    def _underdetermined_competitors(
        self, valid_proposals: list[CandidateProposal], obs: WorldObservation | None = None
    ) -> list[tuple[CandidateProposal, CandidateProposal]]:
        if len(valid_proposals) < 2:
            return []
        if self.u4_empowered_mode:
            return self._closure_rivals(valid_proposals, obs)[1]
        ranked = sorted(valid_proposals, key=self._winner_key)
        winner = ranked[0]
        winner_structure = self._proposal_structure(winner)[1:]
        winner_loss = winner.history_loss + winner.new_loss

        if self.active_disambiguation_mode == "score_tie":
            for other in ranked[1:]:
                if self._proposal_structure(other)[1:] == winner_structure:
                    continue
                loss_gap = abs(winner_loss - (other.history_loss + other.new_loss))
                score_gap = abs(winner.objective_score - other.objective_score)
                if loss_gap < self.tie_margin and score_gap < self.tie_margin * 1.5:
                    return [(winner, other)]
                break
            return []

        # `predictive_underdetermination` mode (`G5` / `active_03`):
        # Evaluate ALL structurally distinct passing hypotheses (`gate_passed == True`, no arbitrary `0.45` loss-gap cutoff!),
        # skipping only uncorroborated local fits when `winner` already has strong external donor corroboration.
        pairs: list[tuple[CandidateProposal, CandidateProposal]] = []
        seen_structures = {winner_structure}
        for other in ranked[1:]:
            other_struct = self._proposal_structure(other)[1:]
            if other_struct in seen_structures:
                continue
            if (
                winner.donor_support_rows >= 12
                and other.donor_support_rows == 0
            ):
                continue
            seen_structures.add(other_struct)
            pairs.append((winner, other))
        return pairs

    def _tied_candidate_pair(
        self, valid_proposals: list[CandidateProposal], obs: WorldObservation | None = None
    ) -> tuple[CandidateProposal, CandidateProposal] | None:
        pairs = self._underdetermined_competitors(valid_proposals, obs)
        return pairs[0] if pairs else None

    def _u4_is_identifiability_deficient(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
    ) -> bool:
        """True when a brand-new U4 domain lacks statistical identifiability (sparse `n<=4` or constant axis)."""
        if (
            not self.u4_empowered_mode
            or not obs.x_rows
            or bool(theory.active_nodes(obs.domain))
            or f"{obs.evidence_id}_active_query" in theory.obligations
        ):
            return False
        if len(obs.x_rows) <= 4:
            return True
        if len(obs.feature_names) >= 2:
            x_arr = np.asarray(obs.x_rows, dtype=float)
            if bool(np.any(np.std(x_arr, axis=0) < 1e-6)):
                return True
        return False

    def evaluate_zero_call_closure_gate(
        self,
        evaluated_proposals: list[CandidateProposal],
        theory: GlobalTheoryState,
        obs: WorldObservation,
    ) -> dict[str, Any]:
        """Stage U4 zero-LLM closure gate `G_zero = G_integrity & G_fit & G_support & G_uncertainty` (`U4-C`, `Z07`).

        Explicitly prevents a 1-candidate pool from equating '0 pairwise disagreement' with reliability:
        when only 1 structurally distinct passing hypothesis exists, requires verified incumbent reuse OR
        corroborated in-scope donor/sample support with tight residual fit.
        """
        passing = [p for p in evaluated_proposals if p.gate_passed]
        if not passing:
            return {
                "passed": False,
                "unambiguous_fast_path": False,
                "reason": "no_passing_internal_candidate",
                "g_integrity": False,
                "g_fit": False,
                "g_support": False,
                "g_uncertainty": False,
                "distinct_passing_count": 0,
                "max_disagreement": 0.0,
            }

        eval_obs = obs
        aq_eid = f"{obs.evidence_id}_active_query"
        aq_obl = theory.obligations.get(aq_eid) if self.u4_empowered_mode else None
        orig_obl = theory.obligations.get(obs.evidence_id) if aq_obl is not None else None
        if (
            aq_obl is not None
            and aq_obl.observation.x_rows
            and (orig_obl is None or len(obs.x_rows) <= len(orig_obl.observation.x_rows))
        ):
            eval_obs = replace(
                obs,
                x_rows=(*obs.x_rows, *aq_obl.observation.x_rows),
                y_values=(*obs.y_values, *aq_obl.observation.y_values),
            )

        best = min(passing, key=self._winner_key)
        tol = max(float(eval_obs.tolerance), 1e-6)
        n_rows = len(eval_obs.x_rows)
        k_free = max(int(getattr(best, "k_free_target", 0) or 0), 0)
        donor_rows = int(getattr(best, "donor_support_rows", 0) or 0)
        best_rmse = float(best.new_rmse)
        if aq_obl is not None and aq_eid in best.verification_results:
            best_rmse = max(best_rmse, float(best.verification_results[aq_eid].residual_rmse))

        g_integrity = bool(
            best.gate_passed
            and best.gate_reason == "ok"
            and math.isfinite(float(best.history_loss))
            and float(best.history_loss) <= 1.0 + 1e-9
        )
        g_fit = bool(
            math.isfinite(best_rmse)
            and best_rmse <= tol + 1e-9
        )

        has_unidentified_extrap = self._unidentified_extrapolation(best, eval_obs)

        is_incumbent_reuse = bool(
            best.action in {"Reuse", "NoChange"}
            and bool(theory.active_nodes(obs.domain))
        )
        sparse_query_preferred = bool(
            self.u4_empowered_mode
            and not is_incumbent_reuse
            and aq_obl is None
            and self._u4_is_identifiability_deficient(theory, eval_obs)
            and "AcquireObservation" in self.allowed_actions
            and self.active_query_oracle is not None
            and self.remaining_active_query_budget(theory, obs) > 0
        )
        has_corroborated_donor = bool(
            best.action in {"Unify", "ConceptInstantiate", "AncestorReweight"}
            and donor_rows >= max(2, k_free)
            and ((not self.u4_empowered_mode and best.action != "AncestorReweight") or n_rows >= max(k_free + 2, 4))
            and not sparse_query_preferred
            and not has_unidentified_extrap
        )
        has_sufficient_local = bool(
            n_rows >= max(k_free + 2, 4)
            and not sparse_query_preferred
            and not has_unidentified_extrap
            and (self.external_proposer is None or bool(theory.active_nodes(obs.domain)))
        )
        g_support = bool(
            not has_unidentified_extrap
            and (is_incumbent_reuse or has_corroborated_donor or (has_sufficient_local and best.action != "AncestorReweight"))
        )

        n_distinct, rivals = self._closure_rivals(passing, eval_obs)
        max_disagreement = 0.0
        has_tied_disagreement = False
        disagree_limit = float(self.disagreement_tol_multiplier) * tol
        if rivals:
            compared_any = False
            comparison_error = False
            try:
                pool_rows = self._build_probe_pool(theory, eval_obs)
                if pool_rows is not None and len(pool_rows):
                    for _, alt in rivals:
                        distance, usable, *_ = self._pair_probe_disagreement(eval_obs, pool_rows, best, alt)
                        if not len(usable) or not math.isfinite(distance):
                            comparison_error = True
                            continue
                        compared_any = True
                        max_disagreement = max(max_disagreement, float(distance))
                        if float(distance) > disagree_limit:
                            has_tied_disagreement = True
            except (ArithmeticError, LookupError, RuntimeError, SyntaxError, TypeError, ValueError, np.linalg.LinAlgError):
                comparison_error = True
            g_uncertainty = compared_any and not comparison_error and max_disagreement <= disagree_limit
            if not compared_any or comparison_error:
                uncert_reason = "incomplete_predictive_comparison"
            else:
                uncert_reason = "ok_multi_candidate_consensus" if g_uncertainty else "predictive_disagreement_exceeds_limit"
        else:
            tight_fit = bool(math.isfinite(best_rmse) and best_rmse <= 0.72 * tol + 1e-9)
            g_uncertainty = bool(
                not has_unidentified_extrap
                and (
                    is_incumbent_reuse
                    or (has_corroborated_donor and tight_fit)
                    or (has_sufficient_local and tight_fit and best.action in {"LocalRefit", "Unify"})
                )
            )
            uncert_reason = (
                "ok_single_candidate_corroborated"
                if g_uncertainty
                else "single_candidate_uncorroborated_uncertainty"
            )

        passed = bool(g_integrity and g_fit and g_support and g_uncertainty)
        unambiguous_fast_path = bool(
            passed
            and (is_incumbent_reuse or (has_corroborated_donor and best_rmse <= 0.65 * tol + 1e-9))
        )
        reason = "ok" if passed else (
            "integrity_failed" if not g_integrity else
            "fit_failed" if not g_fit else
            "support_insufficient" if not g_support else
            uncert_reason
        )
        return {
            "passed": passed,
            "unambiguous_fast_path": unambiguous_fast_path,
            "reason": reason,
            "g_integrity": g_integrity,
            "g_fit": g_fit,
            "g_support": g_support,
            "g_uncertainty": g_uncertainty,
            "has_tied_disagreement": bool(has_tied_disagreement),
            "distinct_passing_count": n_distinct,
            "max_disagreement": max_disagreement if self.u4_empowered_mode else round(max_disagreement, 6),
            "best_action": str(best.action),
            "best_rmse": round(best_rmse, 6) if math.isfinite(best_rmse) else None,
        }

    def _build_probe_pool(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
    ) -> np.ndarray | None:
        dom_batches = [
            obl.observation
            for obl in theory.obligations.values()
            if obl.domain == obs.domain and obl.observation.x_rows
            and obl.observation.feature_names == obs.feature_names
        ]
        if self.u4_empowered_mode and obs.x_rows and all(b.evidence_id != obs.evidence_id for b in dom_batches):
            dom_batches.append(obs)
        if not dom_batches:
            return None
        x_obs_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in dom_batches])
        d = x_obs_cat.shape[1]
        lo = np.min(x_obs_cat, axis=0)
        hi = np.max(x_obs_cat, axis=0)
        span = np.maximum(hi - lo, 0.25)
        oracle_bnds: tuple[tuple[float, float], ...] | None = None
        if self.u4_empowered_mode and self.active_query_oracle is not None and hasattr(self.active_query_oracle, "allowed_bounds"):
            try:
                b_raw = self.active_query_oracle.allowed_bounds(obs.domain)
                if len(b_raw) == d:
                    oracle_bnds = tuple((float(a), float(b)) for a, b in b_raw)
            except (KeyError, TypeError, ValueError):
                oracle_bnds = None

        hi_alpha = 2.25 if self.active_disambiguation_mode == "predictive_underdetermination" else 1.75
        grid_t = np.linspace(-0.15, hi_alpha, 48)
        pool_rows = np.zeros((48, d), dtype=float)
        for j in range(d):
            primes = (2, 3, 5, 7, 11, 13)
            p_base = primes[j % len(primes)]
            is_degen_u4 = bool(self.u4_empowered_mode and oracle_bnds is not None and float(hi[j] - lo[j]) < 1e-4)
            vals_j = []
            for idx in range(48):
                f_rad = 0.0
                denom = float(p_base)
                n_tmp = idx + 1
                while n_tmp > 0:
                    f_rad += (n_tmp % p_base) / denom
                    n_tmp //= p_base
                    denom *= p_base
                if (
                    oracle_bnds is not None
                    and (
                        is_degen_u4
                        or (
                            self.u4_empowered_mode
                            and len(obs.x_rows) <= 4
                            and idx >= 24
                            and not (
                                d >= 3
                                and j == d - 1
                                and (float(hi[j]) - oracle_bnds[j][0]) < 0.25 * max(oracle_bnds[j][1] - oracle_bnds[j][0], 1e-9)
                            )
                        )
                    )
                ):
                    b_lo, b_hi = oracle_bnds[j]
                    pad = 0.04 * (b_hi - b_lo)
                    val_j = (b_lo + pad) + f_rad * max(0.0, (b_hi - b_lo) - 2.0 * pad)
                else:
                    rad_span = 1.45 if (self.u4_empowered_mode and oracle_bnds is not None) else (2.15 if self.active_disambiguation_mode == "predictive_underdetermination" else 1.70)
                    alpha = -0.10 + rad_span * f_rad if d > 1 else float(grid_t[idx])
                    val_j = max(0.02, lo[j] + alpha * span[j]) if lo[j] >= 0.0 else (lo[j] + alpha * span[j])
                    if oracle_bnds is not None:
                        val_j = float(np.clip(val_j, oracle_bnds[j][0], oracle_bnds[j][1]))
                vals_j.append(val_j)
            pool_rows[:, j] = np.asarray(vals_j, dtype=float)
        return pool_rows

    def _pair_probe_disagreement(
        self,
        obs: WorldObservation,
        pool_rows: np.ndarray,
        c1: CandidateProposal,
        c2: CandidateProposal,
    ) -> tuple[float, np.ndarray, np.ndarray, bool, str | None]:
        n1 = c1.candidate_theory.nodes.get(c1.primary_node_id)
        n2 = c2.candidate_theory.nodes.get(c2.primary_node_id)
        vars_1 = self._node_used_variables(n1)
        vars_2 = self._node_used_variables(n2)
        d = pool_rows.shape[1]

        # Build ordered candidate query regimes: observational + candidate single-variable interventions (`active_03`)
        candidate_regimes: list[tuple[bool, str | None]] = [(False, None)]
        if (
            not self.u4_empowered_mode
            and not obs.is_interventional
            and vars_1
            and vars_2
            and set(vars_1) != set(vars_2)
            and d >= 2
        ):
            # Prioritize variables in `vars_1` (incumbent winner) & symmetric difference so spurious winners are directly falsified!
            c1_only = [v for v in vars_1 if v not in set(vars_2) and v in obs.feature_names]
            sym_diff = [v for v in sorted(set(vars_1) ^ set(vars_2)) if v in obs.feature_names and v not in c1_only]
            c1_shared = [v for v in vars_1 if v in obs.feature_names and v not in c1_only and v not in sym_diff]
            ordered_int_vars = [*c1_only, *sym_diff, *c1_shared]
            if self.active_disambiguation_mode == "score_tie":
                diff_vars = sorted(set(vars_1) ^ set(vars_2))
                legacy_pick = c1_only if c1_only else [v for v in diff_vars if v in obs.feature_names]
                if legacy_pick:
                    candidate_regimes = [(True, legacy_pick[0])]
            else:
                candidate_regimes = [(True, v) for v in ordered_int_vars] + [(False, None)]

        best_regime: tuple[float, np.ndarray, np.ndarray, bool, str | None] | None = None
        for q_is_int, q_int_var in candidate_regimes:
            pred1 = c1.candidate_theory.predict_rows_detailed(
                obs.domain,
                obs.feature_names,
                pool_rows,
                is_interventional=q_is_int,
                intervened_var=q_int_var,
            )
            pred2 = c2.candidate_theory.predict_rows_detailed(
                obs.domain,
                obs.feature_names,
                pool_rows,
                is_interventional=q_is_int,
                intervened_var=q_int_var,
            )
            usable = np.flatnonzero(np.asarray(pred1.valid_mask) & np.asarray(pred2.valid_mask))
            if len(usable) == 0:
                continue
            with np.errstate(over="ignore", invalid="ignore"):
                disagreement = np.abs(np.asarray(pred1.values)[usable] - np.asarray(pred2.values)[usable])
            finite_mask = np.isfinite(disagreement)
            if not np.any(finite_mask):
                continue
            usable_f = usable[finite_mask]
            dis_f = disagreement[finite_mask]
            m_dis = float(np.max(dis_f))
            # Slight preference (+1e-6 tiebreak) for intervening on `c1`'s own causal variable when disagreements match
            rank_bonus = 1e-6 if (q_is_int and q_int_var in set(vars_1) - set(vars_2)) else 0.0
            if best_regime is None or (m_dis + rank_bonus) > (best_regime[0] + (1e-6 if (best_regime[3] and best_regime[4] in set(vars_1) - set(vars_2)) else 0.0)):
                best_regime = (m_dis, usable_f, dis_f, q_is_int, q_int_var)

        if best_regime is None:
            return 0.0, np.zeros(0, dtype=int), np.zeros(0, dtype=float), False, None
        return best_regime

    def _maybe_disambiguate_tied_candidates(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        valid_proposals: list[CandidateProposal],
        *,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
        candidate_evals: int,
        opportunity: dict[str, Any],
    ) -> tuple[WorldObservation, ExplanationObligation, float, np.ndarray, CandidateProposal | None, CandidateProposal | None] | None:
        """Query maximal disagreement (or matched-random / exploratory design) with pre-call ledger reservation (`G3` / `P0-03` / `P2-02`)."""
        if (
            "AcquireObservation" not in self.allowed_actions
            or self.active_query_oracle is None
            or (not self.u4_empowered_mode and self.active_disambiguation_mode == "predictive_underdetermination" and len(obs.x_rows) < 6)
            or (self.u4_empowered_mode and self.remaining_active_query_budget(theory, obs) <= 0)
        ):
            return None

        candidate_pairs = self._underdetermined_competitors(valid_proposals, obs)
        exploratory_design = False
        if not candidate_pairs:
            if not self._u4_is_identifiability_deficient(theory, obs):
                return None
            exploratory_design = True

        pool_rows = self._build_probe_pool(theory, obs)
        if pool_rows is None:
            return None

        any_interventional_eligible = False
        scale_s_o = max(float(obs.tolerance), 1e-6)
        thresh_mult = (
            self.disagreement_tol_multiplier
            if self.active_disambiguation_mode == "predictive_underdetermination"
            else 2.2
        )
        c1: CandidateProposal | None = None
        c2: CandidateProposal | None = None
        q_is_int: bool = False
        q_int_var: str | None = None

        if exploratory_design:
            usable = np.arange(len(pool_rows), dtype=int)
            disagreement = np.ones(len(pool_rows), dtype=float)
            norm_dis = max(4.0, float(thresh_mult) + 1.0)
            max_dis = norm_dis * scale_s_o
        else:
            best_choice: tuple[
                float, np.ndarray, np.ndarray, bool, str | None, CandidateProposal, CandidateProposal
            ] | None = None
            for c1_cand, c2_cand in candidate_pairs:
                v1_c = self._node_used_variables(c1_cand.candidate_theory.nodes.get(c1_cand.primary_node_id))
                v2_c = self._node_used_variables(c2_cand.candidate_theory.nodes.get(c2_cand.primary_node_id))
                if not obs.is_interventional and pool_rows.shape[1] >= 2 and v1_c and v2_c and set(v1_c) != set(v2_c):
                    any_interventional_eligible = True
                max_dis, usable, dis_vec, q_is_int, q_int_var = self._pair_probe_disagreement(
                    obs, pool_rows, c1_cand, c2_cand
                )
                if len(usable) == 0:
                    continue
                if best_choice is None or max_dis > best_choice[0]:
                    best_choice = (max_dis, usable, dis_vec, q_is_int, q_int_var, c1_cand, c2_cand)

            if best_choice is None:
                return None

            max_dis, usable, disagreement, q_is_int, q_int_var, c1, c2 = best_choice
            norm_dis = float(max_dis) / scale_s_o
        rem_q = self.remaining_active_query_budget(theory, obs)
        opportunity["discriminating_query_available"] = bool(rem_q > 0 and max_dis > 0)
        m12_wrapper = getattr(self, "_m12_policy_wrapper_ref", None)
        if getattr(m12_wrapper, "u3_subfamilies_active", False):
            opportunity["pre_disagreement"] = float(max_dis)
            final_decision = m12_wrapper.select_post_disagreement_action(
                theory, obs, diagnosis, blanket,
                normalized_disagreement=norm_dis, remaining_queries=rem_q, candidate_evals=candidate_evals,
            )
            opportunity["post_disagreement_meta_action"] = final_decision["selected_meta_action"]
            opportunity["post_disagreement_budgets"] = deepcopy(final_decision["remaining_budgets"])
        if m12_wrapper is not None and hasattr(m12_wrapper, "should_trigger_active_query"):
            threshold_passed = m12_wrapper.should_trigger_active_query(
                {
                    "theory": theory,
                    "obs": obs,
                    "pre_disagreement": float(max_dis),
                    "normalized_disagreement": norm_dis,
                    "scale_s_o": scale_s_o,
                    "remaining_budget": rem_q,
                    "default_threshold": float(thresh_mult * obs.tolerance),
                    "default_normalized_threshold": float(thresh_mult),
                },
                theory=theory,
                obs=obs,
                pre_disagreement=float(max_dis),
                remaining_budget=rem_q,
                default_threshold=float(thresh_mult * obs.tolerance),
            )
        else:
            threshold_passed = max_dis >= thresh_mult * obs.tolerance
        if rem_q <= 0 and m12_wrapper is not None:
            opportunity["query_rejection_reason"] = "budget_exhausted"
            return None
        if not threshold_passed:
            opportunity["query_rejection_reason"] = "below_learned_threshold"
            return None
        if opportunity.get("post_disagreement_meta_action", "AcquireObservation") != "AcquireObservation":
            opportunity["query_rejection_reason"] = "policy_declined_post_disagreement"
            return None
        opportunity.update(query_authorized=True, query_rejection_reason=None)

        # Enforce `active_query_points_per_call` across BOTH `predictive_underdetermination` AND `score_tie` (`P2-02`)!
        k_pts = max(1, min(int(self.active_query_points_per_call), len(usable)))

        if exploratory_design:
            # Greedy maximin space-filling design relative to existing observations in normalized box coordinates.
            col_scale = np.maximum(np.ptp(pool_rows, axis=0), 1e-6)
            norm_pool = pool_rows / col_scale
            ref_pts = list(np.asarray(obs.x_rows, dtype=float) / col_scale)
            chosen_idx: list[int] = []
            while len(chosen_idx) < k_pts:
                best_i, best_d = -1, -1.0
                for cand_i in range(len(pool_rows)):
                    if cand_i in chosen_idx:
                        continue
                    pt = norm_pool[cand_i]
                    min_d = min(float(np.linalg.norm(pt - prev)) for prev in ref_pts) if ref_pts else 1.0
                    if min_d > best_d:
                        best_d, best_i = min_d, cand_i
                if best_i < 0:
                    break
                chosen_idx.append(best_i)
                ref_pts.append(norm_pool[best_i])
            top_indices = np.asarray(chosen_idx, dtype=int)
        elif self.active_query_selection_strategy == "matched_random":
            # Neon Veto #2 Matched Random-Query Control: identical candidates, trigger, pool, intervention permissions, & row count!
            legal_actions: list[tuple[bool, str | None]] = [(False, None)]
            if any_interventional_eligible:
                legal_actions.extend((True, fn) for fn in obs.feature_names)
            act_idx = int(self._active_query_rng.integers(0, len(legal_actions)))
            q_is_int, q_int_var = legal_actions[act_idx]
            p1_r = c1.candidate_theory.predict_rows_detailed(
                obs.domain, obs.feature_names, pool_rows, is_interventional=q_is_int, intervened_var=q_int_var
            )
            p2_r = c2.candidate_theory.predict_rows_detailed(
                obs.domain, obs.feature_names, pool_rows, is_interventional=q_is_int, intervened_var=q_int_var
            )
            usable_r = np.flatnonzero(np.asarray(p1_r.valid_mask) & np.asarray(p2_r.valid_mask))
            pool_usable = usable_r if len(usable_r) > 0 else usable
            k_pick = max(1, min(int(self.active_query_points_per_call), len(pool_usable)))
            sampled_pos = self._active_query_rng.choice(len(pool_usable), size=k_pick, replace=False)
            top_indices = pool_usable[np.asarray(sampled_pos, dtype=int)]
        elif self.active_disambiguation_mode == "predictive_underdetermination":
            chosen_pos: list[int] = [int(np.argmax(disagreement))]
            col_scale = np.maximum(np.ptp(pool_rows[usable], axis=0), 1e-6)
            while len(chosen_pos) < k_pts:
                best_pos = -1
                best_val = -1.0
                for pos_idx in range(len(usable)):
                    if pos_idx in chosen_pos:
                        continue
                    pt = pool_rows[usable[pos_idx]] / col_scale
                    min_dist = min(
                        float(np.linalg.norm(pt - (pool_rows[usable[prev]] / col_scale)))
                        for prev in chosen_pos
                    )
                    score_pos = float(disagreement[pos_idx]) * (0.35 + min(min_dist, 1.0))
                    if score_pos > best_val:
                        best_val = score_pos
                        best_pos = pos_idx
                if best_pos < 0:
                    break
                chosen_pos.append(best_pos)
            top_indices = usable[np.asarray(chosen_pos, dtype=int)]
        else:
            top_indices = usable[np.argsort(disagreement)[::-1][:k_pts]]

        query_x = [tuple(float(v) for v in pool_rows[idx]) for idx in top_indices]
        req_id = f"aq_req:{obs.evidence_id}:{canonical_json_hash({'x': query_x, 'int': q_is_int, 'var': q_int_var}, length=24)}"

        # Idempotent recovery (`G3`): if `req_id` already succeeded earlier (e.g. before rollback/cold-restart),
        # reuse its persisted measurement without re-calling the external oracle or double-charging budget!
        existing_rec = theory.active_query_ledger.get(req_id)
        if existing_rec is not None and existing_rec.get("status") == "succeeded" and existing_rec.get("y_values") is not None:
            cached_y = [float(v) for v in existing_rec["y_values"]]
            self.active_queries_used = self.effective_active_queries_used(theory)
            self.active_query_rows_used = self.effective_active_query_rows_used(theory)
            q_obs = WorldObservation(
                evidence_id=f"{obs.evidence_id}_active_query",
                step_index=obs.step_index,
                domain=obs.domain,
                feature_names=obs.feature_names,
                x_rows=tuple(query_x),
                y_values=tuple(cached_y),
                tolerance=obs.tolerance,
                is_interventional=q_is_int,
                intervened_var=q_int_var,
            )
            q_obl = ExplanationObligation(
                evidence_id=q_obs.evidence_id,
                domain=q_obs.domain,
                observation_digest=q_obs.observation_digest(),
                observation=q_obs,
                tolerance=q_obs.tolerance,
            )
            return q_obs, q_obl, max_dis, pool_rows, c1, c2

        # Check authoritative remaining budget BEFORE invoking oracle (`G3` / `P0-03` / `P1-08`)!
        if self.remaining_active_query_budget(theory, obs) <= 0:
            opportunity.update(query_authorized=False, query_rejection_reason="budget_exhausted")
            return None

        # Reserve attempt & requested rows BEFORE calling `active_query_oracle`!
        opportunity.update(query_attempted=True, pre_disagreement=float(max_dis))
        attempt_seq = len(theory.active_query_ledger) + 1
        ledger_key = req_id if req_id not in theory.active_query_ledger else f"{req_id}:retry_{attempt_seq}"
        theory.active_query_ledger[ledger_key] = {
            "request_id": req_id,
            "ledger_key": ledger_key,
            "evidence_id": obs.evidence_id,
            "step_index": int(obs.step_index),
            "generation_index": int(getattr(theory, "generation_index", 0)),
            "domain": obs.domain,
            "feature_names": list(obs.feature_names),
            "query_x": [list(r) for r in query_x],
            "requested_rows": len(query_x),
            "is_interventional": bool(q_is_int),
            "intervened_var": q_int_var,
            "selection_strategy": self.active_query_selection_strategy,
            "status": "reserved",
            "y_values": None,
            "error": "",
        }
        self.active_queries_used = max(self.active_queries_used + 1, self.effective_active_queries_used(theory))
        self.active_query_rows_used = max(
            self.active_query_rows_used + len(query_x), self.effective_active_query_rows_used(theory)
        )
        theory.verification_receipts.record(
            "active_query", evidence_id=obs.evidence_id, compared_rows=len(query_x),
            candidate_id=(c1.primary_node_id if c1 is not None else "exploratory_design"),
            alternative_id=(c2.primary_node_id if c2 is not None else "identifiability_probe"),
            request_id=req_id, selection_strategy=("exploratory_maximin" if exploratory_design else self.active_query_selection_strategy),
        )

        try:
            y_oracle_raw = self.active_query_oracle(
                obs.domain,
                obs.feature_names,
                query_x,
                q_is_int,
                q_int_var,
            )
        except Exception as exc:
            theory.active_query_ledger[ledger_key]["status"] = "failed_exception"
            theory.active_query_ledger[ledger_key]["error"] = f"{type(exc).__name__}:{exc}"
            theory.verification_receipts.record(
                "active_query_failed", evidence_id=obs.evidence_id, request_id=req_id, reason="exception"
            )
            return None

        if y_oracle_raw is None or len(y_oracle_raw) != len(query_x):
            theory.active_query_ledger[ledger_key]["status"] = "failed_length_mismatch"
            theory.active_query_ledger[ledger_key]["error"] = (
                f"expected_{len(query_x)}_got_{0 if y_oracle_raw is None else len(y_oracle_raw)}"
            )
            theory.verification_receipts.record(
                "active_query_failed", evidence_id=obs.evidence_id, request_id=req_id, reason="length_mismatch"
            )
            return None

        try:
            y_oracle = [float(v) for v in y_oracle_raw]
        except (TypeError, ValueError) as exc:
            theory.active_query_ledger[ledger_key]["status"] = "failed_nonfinite"
            theory.active_query_ledger[ledger_key]["error"] = str(exc)
            theory.verification_receipts.record(
                "active_query_failed", evidence_id=obs.evidence_id, request_id=req_id, reason="nonnumeric"
            )
            return None

        if any(not math.isfinite(v) for v in y_oracle):
            theory.active_query_ledger[ledger_key]["status"] = "failed_nonfinite"
            theory.active_query_ledger[ledger_key]["error"] = "nonfinite_oracle_value"
            theory.verification_receipts.record(
                "active_query_failed", evidence_id=obs.evidence_id, request_id=req_id, reason="nonfinite"
            )
            return None

        theory.active_query_ledger[ledger_key]["status"] = "succeeded"
        theory.active_query_ledger[ledger_key]["y_values"] = list(y_oracle)
        q_obs = WorldObservation(
            evidence_id=f"{obs.evidence_id}_active_query",
            step_index=obs.step_index,
            domain=obs.domain,
            feature_names=obs.feature_names,
            x_rows=tuple(query_x),
            y_values=tuple(y_oracle),
            tolerance=obs.tolerance,
            is_interventional=q_is_int,
            intervened_var=q_int_var,
        )
        q_obl = ExplanationObligation(
            evidence_id=q_obs.evidence_id,
            domain=q_obs.domain,
            observation_digest=q_obs.observation_digest(),
            observation=q_obs,
            tolerance=q_obs.tolerance,
        )
        return q_obs, q_obl, max_dis, pool_rows, c1, c2

    # ------------------------------------------------------------------
    # Atomic `hegel_step` Evolution Loop
    # ------------------------------------------------------------------

    def _extract_retrospective_concept_seed(
        self,
        cand_th: GlobalTheoryState,
        primary_node: TheoryNode,
        obs_batches: list[WorldObservation],
    ) -> tuple[ConceptContract, dict[str, Any], dict[str, Any]] | None:
        """Extract or factor a 1st-order `ConceptContract` `(c_base, in_map, out_map)` from `primary_node` (`U24-G5`)."""
        if primary_node.scope_guard or primary_node.metadata.get("structural_equations"):
            return None

        active_c = cand_th.active_concept_index()
        direct_cids = extract_called_concepts(primary_node.basis_terms)
        if len(direct_cids) == 1 and direct_cids[0] in active_c:
            c1 = active_c[direct_cids[0]]
            if not c1.dependency_concept_versions and len(c1.input_roles) == 1:
                wh_in = deepcopy(primary_node.metadata.get("wormhole_input_mapping") or {})
                wh_out = deepcopy(primary_node.metadata.get("wormhole_output_mapping") or {"scale": 1.0, "shift": 0.0})
                if not wh_in:
                    rmap = cand_th._effective_role_map(primary_node, primary_node.domain)
                    wh_in = {"role_map": {"__r0": rmap.get("__r0", obs_batches[-1].feature_names[0])}, "scales": {}, "shifts": {}}
                return c1, wh_in, wh_out

        # Factor multiplicative linear scale out of `SymbolicMechanism` if present so shared `theta_c` is dimensionless
        sym_raw = primary_node.metadata.get("symbolic_mechanism")
        if sym_raw is not None and obs_batches:
            try:
                mech = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
                s_vars = tuple(_symbolic_input_roles(mech))
                if len(s_vars) == 1 and len(mech.linear_parameters) == 1 and mech.nonlinear_parameters:
                    lp0 = mech.linear_parameters[0]
                    amp = float(mech.parameter_values.get(lp0, 1.0))
                    if abs(amp) >= 1e-6:
                        b0 = obs_batches[-1]
                        rmap = cand_th._effective_role_map(primary_node, primary_node.domain)
                        xb = np.asarray(b0.x_rows, dtype=float)
                        env_t = build_feature_env(b0.feature_names, xb, rmap)
                        nl_vals = {k: float(mech.parameter_values[k]) for k in mech.nonlinear_parameters}
                        y_zero = np.broadcast_to(
                            evaluate_basis_term(mech.expression, {**env_t, **nl_vals, lp0: 0.0}),
                            (xb.shape[0],),
                        )
                        y_one = np.broadcast_to(
                            evaluate_basis_term(mech.expression, {**env_t, **nl_vals, lp0: 1.0}),
                            (xb.shape[0],),
                        )
                        y_amp = np.broadcast_to(
                            evaluate_basis_term(mech.expression, {**env_t, **nl_vals, lp0: amp}),
                            (xb.shape[0],),
                        )
                        if (
                            float(np.max(np.abs(y_zero))) <= 1e-9
                            and float(np.max(np.abs(amp * y_one - y_amp))) <= 1e-7 * max(1.0, float(np.max(np.abs(y_amp))))
                        ):
                            nl_p = tuple(mech.nonlinear_parameters)
                            p_names = tuple(f"p{i}" for i in range(len(nl_p)))
                            rename_map = {s_vars[0]: "__a0", **dict(zip(nl_p, p_names))}
                            parsed_e = ast.parse(mech.expression, mode="eval")
                            # Replace `lp0` AST Name with `1.0` and simplify
                            class _StripAmp(ast.NodeTransformer):
                                def visit_Name(self, node: ast.Name) -> ast.AST:
                                    if node.id == lp0:
                                        return ast.Constant(value=1.0)
                                    if node.id in rename_map:
                                        return ast.Name(id=rename_map[node.id], ctx=node.ctx)
                                    return node
                            stripped_ir = ast.unparse(_StripAmp().visit(deepcopy(parsed_e)))
                            p_vals = {p_names[i]: float(mech.parameter_values[nl_p[i]]) for i in range(len(nl_p))}
                            p_bounds = {
                                p_names[i]: mech.parameter_constraints.get(nl_p[i], (-200.0, 200.0))
                                for i in range(len(nl_p))
                            }
                            cid_new = self._next_concept_id(cand_th)
                            c_fact = ConceptContract(
                                concept_id=cid_new,
                                version=1,
                                input_roles=("__a0",),
                                output_role="y",
                                body_ir=stripped_ir,
                                parameter_names=p_names,
                                parameter_values=p_vals,
                                parameter_constraints=p_bounds,
                                parameter_scopes={pn: "shared" for pn in p_names},
                                epistemic_status="semantically_verified",
                                source_evidence_ids=tuple(b.evidence_id for b in obs_batches if b.x_rows),
                            )
                            feat_col = rmap.get(s_vars[0], s_vars[0])
                            return (
                                c_fact,
                                {"role_map": {"__r0": feat_col}, "scales": {}, "shifts": {}},
                                {"scale": amp, "shift": 0.0},
                            )
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                pass

        spec = self._canonicalize_node_to_concept_spec(primary_node, allow_linear=True)
        if spec is None:
            return None
        s_vars, in_roles, body_ir, p_names, p_vals, p_bounds, sy, ty = spec
        if len(in_roles) != 1:
            return None
        rmap = cand_th._effective_role_map(primary_node, primary_node.domain)
        cid_new = self._next_concept_id(cand_th)
        try:
            c_lifted = ConceptContract(
                concept_id=cid_new,
                version=1,
                input_roles=in_roles,
                output_role="y",
                body_ir=body_ir,
                parameter_names=p_names,
                parameter_values=p_vals,
                parameter_constraints=p_bounds,
                parameter_scopes={pn: "shared" for pn in p_names},
                epistemic_status="semantically_verified",
                source_evidence_ids=tuple(b.evidence_id for b in obs_batches if b.x_rows),
            )
        except ValueError:
            return None
        feat_col = rmap.get(s_vars[0], s_vars[0])
        return (
            c_lifted,
            {"role_map": {"__r0": feat_col}, "scales": {}, "shifts": {}},
            {"scale": sy, "shift": ty},
        )

    def _propose_retrospective_relifting(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        pre_blanket: RevisionBlanketResult,
        seed_proposals: list[CandidateProposal],
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        """`U24-G5` + `P1-02` Retrospective Dialectical Abstraction & Multi-Arity Deferred Concept Adoption."""
        relift_proposals = self._propose_legacy_1d_retrospective_relifting(
            theory, obs, pre_blanket, seed_proposals, initial_rmse
        )
        if self.deferred_adoption_policy_version == "u5_multi_arity_upgrade_v1":
            relift_proposals.extend(
                self._propose_multi_arity_deferred_concept_adoption(
                    theory,
                    obs,
                    pre_blanket,
                    [*seed_proposals, *relift_proposals],
                    initial_rmse,
                )
            )
        return relift_proposals

    def _propose_legacy_1d_retrospective_relifting(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        pre_blanket: RevisionBlanketResult,
        seed_proposals: list[CandidateProposal],
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        """`U24-G5` Legacy 1D Retrospective Dialectical Abstraction: re-express historical `b_inspect_nodes` domains via `C_new` + `C_2(C_new)`."""
        _ = initial_rmse
        if (
            not self.concept_evolution_enabled
            or not self.retrospective_relifting_enabled
            or obs.is_interventional
            or not obs.x_rows
        ):
            return []
        if "InventOperator" not in self.allowed_actions and "Unify" not in self.allowed_actions:
            return []

        # Identify inspectable historical single-mechanism domains (`d != obs.domain`) with clean validated batches
        inspect_set = set(pre_blanket.b_inspect_nodes)
        active_c_existing = theory.active_concept_index()
        concept_caller_domains: dict[str, set[str]] = {}
        for nd_all in theory.active_nodes():
            if nd_all.layer_role != "concept":
                for cid_u in theory._transitive_called_concepts(extract_node_called_concepts(nd_all)):
                    concept_caller_domains.setdefault(cid_u, set()).add(nd_all.domain)

        hist_domains: dict[str, tuple[TheoryNode, list[WorldObservation], float]] = {}
        for d_nid in sorted(inspect_set):
            d_nd = theory.nodes.get(d_nid)
            if (
                d_nd is None
                or d_nd.epistemic_status != "active"
                or d_nd.layer_role == "concept"
                or d_nd.domain in {obs.domain, "*", "global", "abstract", "concept"}
                or d_nd.metadata.get("structural_equations")
            ):
                continue
            # Never collapse genuine multi-branch regime splits (`>= 2` active nodes in `d_nd.domain`),
            # while allowing single-node domains even if `_propose_local_expressions` attached a box-min guard.
            if len(theory.active_nodes(d_nd.domain)) != 1:
                continue
            called_by_d = theory._transitive_called_concepts(extract_node_called_concepts(d_nd))
            if any(
                cid_d in active_c_existing
                and len(concept_caller_domains.get(cid_d, ())) >= 2
                and any(
                    isinstance(sub_n, (ast.Div, ast.Pow, ast.Call))
                    for sub_n in ast.walk(ast.parse(active_c_existing[cid_d].body_ir, mode="eval"))
                )
                for cid_d in called_by_d
            ):
                continue
            d_obls = [
                obl.observation
                for obl in theory.obligations.values()
                if obl.domain == d_nd.domain
                and obl.ever_validated
                and obl.epistemic_status in {"explained", "reinterpreted"}
                and not obl.observation.is_interventional
                and obl.observation.x_rows
            ]
            d_obls = self._deduplicate_batches(d_obls)
            if not d_obls or not (1 <= len(d_obls[0].feature_names) <= 5):
                continue
            if any(b.feature_names != d_obls[0].feature_names for b in d_obls):
                continue
            old_nll_d = theory.unique_evidence_nll_bits(d_obls, noise_scale_ratio=self.public_noise_scale_ratio)
            hist_domains[d_nd.domain] = (d_nd, d_obls, old_nll_d)

        if not hist_domains:
            return []

        obs_batches = self._deduplicate_batches(self._patch_batches(theory, obs, include_unresolved=True))
        if not obs_batches or not (1 <= len(obs.feature_names) <= 8):
            return []

        # Collect distinct 1D concept seeds from `Generalize` / `InventOperator` / `Unify` (or active `obs.domain` node)
        seed_sources: list[tuple[GlobalTheoryState, TheoryNode]] = []
        for sp in seed_proposals:
            if sp.action in {"Generalize", "InventOperator", "Unify"} and sp.primary_node_id in sp.candidate_theory.nodes:
                p_nd = sp.candidate_theory.nodes[sp.primary_node_id]
                if (
                    p_nd.domain == obs.domain
                    and p_nd.epistemic_status == "active"
                    and not p_nd.scope_guard
                    and len(sp.candidate_theory.active_nodes(obs.domain)) == 1
                ):
                    seed_sources.append((sp.candidate_theory, p_nd))
        if not seed_sources:
            dom_act_now = theory.active_nodes(obs.domain)
            if len(dom_act_now) == 1 and not dom_act_now[0].scope_guard:
                seed_sources.append((theory, dom_act_now[0]))

        seen_seed_keys: set[tuple[str, str]] = set()
        relift_proposals: list[CandidateProposal] = []
        inv_two_ln2 = 0.5 / math.log(2.0)

        for src_state, src_pnode in seed_sources[:6]:
            extracted = self._extract_retrospective_concept_seed(src_state, src_pnode, obs_batches)
            if extracted is None:
                continue
            c_seed, dom0_in_map, dom0_out_map = extracted
            if len(c_seed.input_roles) != 1:
                continue
            dom0_drv_col = str((dom0_in_map.get("role_map") or {}).get("__r0", ""))
            if dom0_drv_col not in obs.feature_names:
                continue
            seed_key = (c_seed.body_ir, dom0_drv_col)
            if seed_key in seen_seed_keys:
                continue
            seen_seed_keys.add(seed_key)
            dom0_drv_idx = obs.feature_names.index(dom0_drv_col)

            # Verify `c_seed` fits `obs_batches` cleanly first
            x0_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in obs_batches])
            y0_cat = np.concatenate([np.asarray(b.y_values, dtype=float) for b in obs_batches])
            w0_row = self._batch_row_weights(obs_batches)
            offsets0 = np.cumsum([len(b.x_rows) for b in obs_batches[:-1]])
            tols0 = [max(float(b.tolerance), 1e-6) for b in obs_batches]
            sc0_in = float((dom0_in_map.get("scales") or {}).get("__r0", 1.0))
            sh0_in = float((dom0_in_map.get("shifts") or {}).get("__r0", 0.0))
            has_ty0 = abs(float(dom0_out_map.get("shift", 0.0))) > 1e-9

            # Match compatible 1-role (`C_1`) & 2-role (`C_2(C_1)`) historical domains in `b_inspect_nodes`
            # 1D match entry: `dom -> (old_nd, d_obls, drv_f, sx_d, sy_d, ty_d)`
            matched_1d: dict[str, tuple[TheoryNode, list[WorldObservation], str, float, float, float]] = {}
            # 2D match entry: `dom -> (old_nd, d_obls, drv_f, mod_f, sx_d, w0_d, w1_d)`
            matched_2d: dict[str, tuple[TheoryNode, list[WorldObservation], str, str, float, float, float]] = {}

            reg_seed = {**src_state.active_concept_index(), c_seed.concept_id: c_seed}
            call_c1 = f"{c_seed.concept_id}(__a0)"

            for h_dom, (h_nd, h_obls, old_nll_h) in sorted(hist_domains.items()):
                if c_seed.concept_id in extract_node_called_concepts(h_nd) and c_seed.concept_id in theory.all_concept_contracts():
                    continue
                f_h = h_obls[0].feature_names
                xh_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in h_obls])
                yh_cat = np.concatenate([np.asarray(b.y_values, dtype=float) for b in h_obls])
                wh_row = self._batch_row_weights(h_obls)
                off_h = np.cumsum([len(b.x_rows) for b in h_obls[:-1]])
                tols_h = [max(float(b.tolerance), 1e-6) for b in h_obls]
                nh_rows = xh_cat.shape[0]

                # 1. Search 1-role instantiation `y ≈ sy * C_1(sx * x_drv)` across ALL observed columns `drv_f in f_h`
                best_1d: tuple[float, float, str, float, float, float] | None = None
                for drv_idx, drv_f in enumerate(f_h):
                    x_col_1d = xh_cat[:, drv_idx]
                    got_unit_1d = False
                    for use_sx in ((False, True) if nh_rows >= 5 else (False,)):
                        if use_sx and got_unit_1d:
                            break
                        if not use_sx:
                            sx_list_1d = [1.0]
                        else:
                            def _res_1d_sx(sx_arr: np.ndarray, _xc: np.ndarray = x_col_1d) -> np.ndarray:
                                sx_v = float(sx_arr[0])
                                if abs(sx_v) < 0.12:
                                    return np.full(nh_rows, 1e3, dtype=float)
                                try:
                                    g_v = np.asarray(
                                        np.broadcast_to(
                                            evaluate_basis_term(call_c1, {"__a0": sx_v * _xc}, strict=True, concept_registry=reg_seed),
                                            (nh_rows,),
                                        ),
                                        dtype=float,
                                    )
                                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                    return np.full(nh_rows, 1e3, dtype=float)
                                if not np.all(np.isfinite(g_v)):
                                    return np.full(nh_rows, 1e3, dtype=float)
                                gw_v = g_v * wh_row
                                den_v = float(np.dot(gw_v, gw_v))
                                if den_v < 1e-12:
                                    return np.full(nh_rows, 1e3, dtype=float)
                                sy_v = float(np.dot(gw_v, yh_cat * wh_row) / den_v)
                                return ((sy_v * g_v) - yh_cat) * wh_row

                            sx_list_1d = []
                            for s_init in (1.0, 0.5, 2.0):
                                opt_1d = least_squares(_res_1d_sx, np.asarray([s_init], dtype=float), bounds=(0.12, 15.0), max_nfev=35)
                                sx_list_1d.append(float(opt_1d.x[0]))

                        for sx_try_1 in sx_list_1d:
                            try:
                                g_h = np.asarray(
                                    np.broadcast_to(
                                        evaluate_basis_term(call_c1, {"__a0": sx_try_1 * x_col_1d}, strict=True, concept_registry=reg_seed),
                                        (nh_rows,),
                                    ),
                                    dtype=float,
                                )
                            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                continue
                            if not np.all(np.isfinite(g_h)):
                                continue
                            gw = g_h * wh_row
                            den = float(np.dot(gw, gw))
                            if den < 1e-12:
                                continue
                            sy_h = float(np.dot(gw, yh_cat * wh_row) / den)
                            if abs(sy_h) < 1e-6 or not math.isfinite(sy_h):
                                continue
                            yh_hat = sy_h * g_h
                            splits_h = np.split(yh_cat - yh_hat, off_h)
                            mr_h = max(float(np.sqrt(np.mean(s**2))) / tl for s, tl in zip(splits_h, tols_h))
                            nll_h = inv_two_ln2 * float(np.sum(((yh_cat - yh_hat) * wh_row) ** 2))
                            if mr_h <= 0.95 and nll_h <= old_nll_h + 4.0:
                                if not use_sx and mr_h <= 0.30:
                                    got_unit_1d = True
                                est_cost_1d = nll_h + 10.0 + (6.5 if abs(sx_try_1 - 1.0) > 1e-9 else 0.0)
                                if best_1d is None or est_cost_1d < best_1d[1]:
                                    best_1d = (mr_h, est_cost_1d, drv_f, sx_try_1, sy_h, 0.0)

                # 2. Search 2-role modulation `y ≈ w0 * C_1(sx * x_drv) * (1 + sz * x_mod)` across ALL ordered column pairs
                best_2d: tuple[float, float, str, str, float, float, float] | None = None
                if len(f_h) >= 2 and nh_rows >= 4:
                    for drv_idx, mod_idx in permutations(range(len(f_h)), 2):
                        drv_f, mod_f = f_h[drv_idx], f_h[mod_idx]
                        x_drv = xh_cat[:, drv_idx]
                        x_mod = xh_cat[:, mod_idx]
                        if float(np.std(x_mod)) < 1e-8:
                            continue
                        got_unit_2d = False
                        for use_sx in ((False, True) if nh_rows >= 6 else (False,)):
                            if use_sx and got_unit_2d:
                                break
                            if not use_sx:
                                sx_cands = [1.0]
                            else:
                                def _res_2d_sx(sx_arr: np.ndarray, _xd: np.ndarray = x_drv, _xm: np.ndarray = x_mod) -> np.ndarray:
                                    sx_v = float(sx_arr[0])
                                    if abs(sx_v) < 0.15:
                                        return np.full(nh_rows, 1e3, dtype=float)
                                    try:
                                        g_v = np.asarray(
                                            np.broadcast_to(
                                                evaluate_basis_term(call_c1, {"__a0": sx_v * _xd}, strict=True, concept_registry=reg_seed),
                                                (nh_rows,),
                                            ),
                                            dtype=float,
                                        )
                                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                        return np.full(nh_rows, 1e3, dtype=float)
                                    if not np.all(np.isfinite(g_v)):
                                        return np.full(nh_rows, 1e3, dtype=float)
                                    phi_v = np.column_stack([g_v * wh_row, (g_v * _xm) * wh_row])
                                    w_v = np.linalg.lstsq(phi_v, yh_cat * wh_row, rcond=None)[0]
                                    return (phi_v @ w_v) - (yh_cat * wh_row)

                                sx_cands = []
                                for s_init in (1.0, 0.6, 1.8):
                                    opt_2d = least_squares(_res_2d_sx, np.asarray([s_init], dtype=float), bounds=(0.15, 12.0), max_nfev=35)
                                    sx_cands.append(float(opt_2d.x[0]))

                            for sx_try in sx_cands:
                                try:
                                    g_2 = np.asarray(
                                        np.broadcast_to(
                                            evaluate_basis_term(call_c1, {"__a0": sx_try * x_drv}, strict=True, concept_registry=reg_seed),
                                            (nh_rows,),
                                        ),
                                        dtype=float,
                                    )
                                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                    continue
                                if not np.all(np.isfinite(g_2)):
                                    continue
                                phi_2 = np.column_stack([g_2 * wh_row, (g_2 * x_mod) * wh_row])
                                w_sol = np.linalg.lstsq(phi_2, yh_cat * wh_row, rcond=None)[0]
                                w0_d, w1_d = float(w_sol[0]), float(w_sol[1])
                                if abs(w0_d) < 1e-4 or abs(w1_d / w0_d) < 0.05 or not (math.isfinite(w0_d) and math.isfinite(w1_d)):
                                    continue
                                yh_2 = w0_d * g_2 + w1_d * g_2 * x_mod
                                splits_2 = np.split(yh_cat - yh_2, off_h)
                                mr_2 = max(float(np.sqrt(np.mean(s**2))) / tl for s, tl in zip(splits_2, tols_h))
                                nll_2 = inv_two_ln2 * float(np.sum(((yh_cat - yh_2) * wh_row) ** 2))
                                if mr_2 <= 0.95 and nll_2 <= old_nll_h + 4.0:
                                    if not use_sx and mr_2 <= 0.35:
                                        got_unit_2d = True
                                    est_cost_2d = nll_2 + 18.5 + (6.5 if abs(sx_try - 1.0) > 1e-9 else 0.0)
                                    if best_2d is None or est_cost_2d < best_2d[1]:
                                        best_2d = (mr_2, est_cost_2d, drv_f, mod_f, sx_try, w0_d, w1_d)

                if best_1d is not None and (best_2d is None or best_1d[1] <= best_2d[1]):
                    matched_1d[h_dom] = (h_nd, h_obls, best_1d[2], best_1d[3], best_1d[4], best_1d[5])
                elif best_2d is not None:
                    matched_2d[h_dom] = (h_nd, h_obls, best_2d[2], best_2d[3], best_2d[4], best_2d[5], best_2d[6])

            if not matched_1d and not matched_2d:
                continue

            # Joint optimization of shared `c_seed` parameters `theta_c` across `obs.domain` + all matched domains (`U24-G5`)
            c_final_pvals = dict(c_seed.parameter_values)
            dom0_sy_final = float(dom0_out_map.get("scale", 1.0))
            dom0_ty_final = float(dom0_out_map.get("shift", 0.0))

            if c_seed.parameter_names:
                p_ns = c_seed.parameter_names
                lo_p = np.asarray(
                    [-100.0 if c_seed.parameter_constraints.get(p, (None, None))[0] is None else float(c_seed.parameter_constraints[p][0]) for p in p_ns],  # type: ignore[index]
                    dtype=float,
                )
                hi_p = np.asarray(
                    [100.0 if c_seed.parameter_constraints.get(p, (None, None))[1] is None else float(c_seed.parameter_constraints[p][1]) for p in p_ns],  # type: ignore[index]
                    dtype=float,
                )
                free_mask = hi_p > lo_p + 1e-12
                if np.any(free_mask):
                    x0_z = sc0_in * x0_cat[:, dom0_drv_idx] + sh0_in
                    total_joint_rows = (
                        x0_cat.shape[0]
                        + sum(sum(len(b.x_rows) for b in v[1]) for v in matched_1d.values())
                        + sum(sum(len(b.x_rows) for b in v[1]) for v in matched_2d.values())
                    )

                    def _eval_joint_relift(
                        free_vec: np.ndarray,
                    ) -> tuple[
                        np.ndarray,
                        float,
                        tuple[float, float],
                        dict[str, tuple[float, float]],
                        dict[str, tuple[float, float]],
                        dict[str, float],
                    ] | None:
                        full_vec = np.asarray([c_seed.parameter_values[p] for p in p_ns], dtype=float)
                        full_vec[free_mask] = free_vec
                        p_try_map = {p_ns[i]: float(full_vec[i]) for i in range(len(p_ns))}
                        try:
                            c_try = replace(c_seed, parameter_values=p_try_map)
                        except ValueError:
                            return None
                        reg_try = {**reg_seed, c_seed.concept_id: c_try}
                        res_chunks: list[np.ndarray] = []
                        max_r = 0.0

                        # 0. `obs.domain`
                        try:
                            g0 = np.asarray(
                                np.broadcast_to(
                                    evaluate_basis_term(call_c1, {"__a0": x0_z}, strict=True, concept_registry=reg_try),
                                    (x0_z.shape[0],),
                                ),
                                dtype=float,
                            )
                        except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                            return None
                        if not np.all(np.isfinite(g0)):
                            return None
                        if not has_ty0:
                            gw0 = g0 * w0_row
                            d0 = float(np.dot(gw0, gw0))
                            if d0 < 1e-12:
                                return None
                            sy0_j, ty0_j = float(np.dot(gw0, y0_cat * w0_row) / d0), 0.0
                        else:
                            phi0 = np.column_stack([g0 * w0_row, w0_row])
                            s0_sol = np.linalg.lstsq(phi0, y0_cat * w0_row, rcond=None)[0]
                            sy0_j, ty0_j = float(s0_sol[0]), float(s0_sol[1])
                        if abs(sy0_j) < 1e-6 or not (math.isfinite(sy0_j) and math.isfinite(ty0_j)):
                            return None
                        d0_diff = (sy0_j * g0 + ty0_j) - y0_cat
                        res_chunks.append(d0_diff * w0_row)
                        sp0 = np.split(d0_diff, offsets0)
                        max_r = max(max_r, max(float(np.sqrt(np.mean(s**2))) / tl for s, tl in zip(sp0, tols0)))

                        out_1d_j: dict[str, tuple[float, float]] = {}
                        for d_k, (_, b_list, drv_f_k, sx_k, _, _) in matched_1d.items():
                            fn_1k = b_list[0].feature_names
                            xk = np.vstack([np.asarray(b.x_rows, dtype=float) for b in b_list])[:, fn_1k.index(drv_f_k)]
                            yk = np.concatenate([np.asarray(b.y_values, dtype=float) for b in b_list])
                            wk = self._batch_row_weights(b_list)
                            offk = np.cumsum([len(b.x_rows) for b in b_list[:-1]])
                            tolk = [max(float(b.tolerance), 1e-6) for b in b_list]
                            try:
                                gk = np.asarray(
                                    np.broadcast_to(
                                        evaluate_basis_term(call_c1, {"__a0": sx_k * xk}, strict=True, concept_registry=reg_try),
                                        (xk.shape[0],),
                                    ),
                                    dtype=float,
                                )
                            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                return None
                            if not np.all(np.isfinite(gk)):
                                return None
                            gwk = gk * wk
                            dk = float(np.dot(gwk, gwk))
                            if dk < 1e-12:
                                return None
                            syk = float(np.dot(gwk, yk * wk) / dk)
                            if abs(syk) < 1e-6 or not math.isfinite(syk):
                                return None
                            dk_diff = (syk * gk) - yk
                            res_chunks.append(dk_diff * wk)
                            spk = np.split(dk_diff, offk)
                            max_r = max(max_r, max(float(np.sqrt(np.mean(s**2))) / tl for s, tl in zip(spk, tolk)))
                            out_1d_j[d_k] = (syk, 0.0)

                        out_2d_j: dict[str, tuple[float, float]] = {}
                        for d_k, (_, b_list, drv_f, mod_f, sx_k, _, _) in matched_2d.items():
                            fn_k = b_list[0].feature_names
                            xk_mat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in b_list])
                            yk = np.concatenate([np.asarray(b.y_values, dtype=float) for b in b_list])
                            wk = self._batch_row_weights(b_list)
                            offk = np.cumsum([len(b.x_rows) for b in b_list[:-1]])
                            tolk = [max(float(b.tolerance), 1e-6) for b in b_list]
                            x_d_v = xk_mat[:, fn_k.index(drv_f)]
                            x_m_v = xk_mat[:, fn_k.index(mod_f)]
                            try:
                                gk = np.asarray(
                                    np.broadcast_to(
                                        evaluate_basis_term(call_c1, {"__a0": sx_k * x_d_v}, strict=True, concept_registry=reg_try),
                                        (x_d_v.shape[0],),
                                    ),
                                    dtype=float,
                                )
                            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                                return None
                            if not np.all(np.isfinite(gk)):
                                return None
                            phik = np.column_stack([gk * wk, (gk * x_m_v) * wk])
                            w_sol_k = np.linalg.lstsq(phik, yk * wk, rcond=None)[0]
                            w0k, w1k = float(w_sol_k[0]), float(w_sol_k[1])
                            if abs(w0k) < 1e-4 or abs(w1k / w0k) < 0.05 or not (math.isfinite(w0k) and math.isfinite(w1k)):
                                return None
                            dk_diff = (w0k * gk + w1k * gk * x_m_v) - yk
                            res_chunks.append(dk_diff * wk)
                            spk = np.split(dk_diff, offk)
                            max_r = max(max_r, max(float(np.sqrt(np.mean(s**2))) / tl for s, tl in zip(spk, tolk)))
                            out_2d_j[d_k] = (w0k, w1k)

                        return np.concatenate(res_chunks), max_r, (sy0_j, ty0_j), out_1d_j, out_2d_j, p_try_map

                    init_free = np.clip(
                        np.asarray([c_seed.parameter_values[p] for p in p_ns], dtype=float)[free_mask],
                        lo_p[free_mask] + 1e-5,
                        hi_p[free_mask] - 1e-5,
                    )
                    base_ev = _eval_joint_relift(init_free)
                    opt_j = least_squares(
                        lambda th_v: (_eval_joint_relift(th_v) or (np.full(total_joint_rows, 1e3, dtype=float),))[0],
                        init_free,
                        bounds=(lo_p[free_mask], hi_p[free_mask]),
                        max_nfev=55,
                    )
                    pol_ev = _eval_joint_relift(opt_j.x)
                    chosen_ev = (
                        pol_ev
                        if (
                            pol_ev is not None
                            and pol_ev[1] <= 0.98
                            and (base_ev is None or float(np.sum(pol_ev[0] ** 2)) <= float(np.sum(base_ev[0] ** 2)) + 1e-9)
                        )
                        else base_ev
                    )
                    if chosen_ev is not None and chosen_ev[1] <= 0.98:
                        c_final_pvals = chosen_ev[5]
                        dom0_sy_final, dom0_ty_final = chosen_ev[2]
                        for d_k, (syk, tyk) in chosen_ev[3].items():
                            nd_k, ob_k, df_1k, sx_k, _, _ = matched_1d[d_k]
                            matched_1d[d_k] = (nd_k, ob_k, df_1k, sx_k, syk, tyk)
                        for d_k, (w0k, w1k) in chosen_ev[4].items():
                            nd_k, ob_k, df_k, mf_k, sx_k, _, _ = matched_2d[d_k]
                            matched_2d[d_k] = (nd_k, ob_k, df_k, mf_k, sx_k, w0k, w1k)

            # Assemble atomic cross-domain candidate theory `relift_th`
            relift_th = theory.clone()
            all_participating_eids: list[str] = [b.evidence_id for b in obs_batches if b.x_rows]
            for _, b_list, _, _, _, _ in matched_1d.values():
                all_participating_eids.extend(b.evidence_id for b in b_list if b.x_rows)
            for _, b_list, _, _, _, _, _ in matched_2d.values():
                all_participating_eids.extend(b.evidence_id for b in b_list if b.x_rows)
            trusted_eids = tuple(dict.fromkeys(all_participating_eids))

            cid_1 = (
                c_seed.concept_id
                if c_seed.concept_id not in relift_th.all_concept_contracts()
                else self._next_concept_id(relift_th)
            )
            c1_contract = ConceptContract(
                concept_id=cid_1,
                version=1,
                input_roles=("__a0",),
                output_role="y",
                body_ir=c_seed.body_ir,
                parameter_names=c_seed.parameter_names,
                parameter_values=c_final_pvals,
                parameter_constraints=c_seed.parameter_constraints,
                parameter_scopes={pn: "shared" for pn in c_seed.parameter_names},
                epistemic_status="active",
                source_evidence_ids=trusted_eids,
                **(
                    {
                        "introduced_generation": int(theory.generation_index),
                        "minted_by": "host",
                    }
                    if (theory.generation_index > 0 or bool(theory.lineage_id))
                    else {}
                ),
            )
            relift_th.verification_receipts.record(
                "host_concept_minted",
                evidence_id=obs.evidence_id,
                candidate_id=f"concept:{cid_1}",
                concept_id=cid_1,
                minted_by="host",
            )
            relift_th.register_concept_node(c1_contract)

            # Bind `obs.domain`
            dom0_demoted: list[str] = []
            dom0_nid = self._next_node_id(theory, f"relift_{obs.domain}")
            for old0 in relift_th.active_nodes(obs.domain):
                old0.epistemic_status = "limiting_case"
                old0.limiting_case_of = dom0_nid
                old0.version += 1
                relift_th.upsert_node(old0)
                dom0_demoted.append(old0.node_id)

            nd0_bound, _ = self._bind_domain_node_to_concept(
                relift_th,
                contract=c1_contract,
                target_id=dom0_nid,
                domain=obs.domain,
                in_map=dom0_in_map,
                out_map={"scale": dom0_sy_final, "shift": dom0_ty_final},
                morphism_kind="affine_scale",
                hop_rmse=0.0,
                tolerance=obs.tolerance,
                step_index=obs.step_index,
                donor_rows=len(trusted_eids),
                source_evidence_ids=list(trusted_eids),
                x_ref=x0_cat,
                feature_names=obs.feature_names,
                child_node_ids=dom0_demoted,
            )
            ok0, _ = self._verify_concept_roundtrip_and_stability(relift_th, nd0_bound, obs_batches)
            if not ok0:
                continue

            all_domains_ok = True
            # Bind 1-role historical domains (supports arbitrary distractor columns via `drv_f_k`)
            for d_k, (old_nd_k, b_list_k, drv_f_k, sx_k, sy_k, ty_k) in sorted(matched_1d.items()):
                nid_k = self._next_node_id(theory, f"relift_{d_k}")
                live_old_k = relift_th.nodes[old_nd_k.node_id]
                live_old_k.epistemic_status = "limiting_case"
                live_old_k.limiting_case_of = nid_k
                live_old_k.version += 1
                relift_th.upsert_node(live_old_k)

                xk_ref = np.vstack([np.asarray(b.x_rows, dtype=float) for b in b_list_k])
                fn_k = b_list_k[0].feature_names
                nd_k_bound, _ = self._bind_domain_node_to_concept(
                    relift_th,
                    contract=c1_contract,
                    target_id=nid_k,
                    domain=d_k,
                    in_map={
                        "role_map": {"__r0": drv_f_k},
                        "scales": {"__r0": sx_k} if abs(sx_k - 1.0) > 1e-9 else {},
                        "shifts": {},
                    },
                    out_map={"scale": sy_k, "shift": ty_k},
                    morphism_kind="affine_scale",
                    hop_rmse=0.0,
                    tolerance=b_list_k[-1].tolerance,
                    step_index=obs.step_index,
                    donor_rows=x0_cat.shape[0],
                    source_evidence_ids=list(trusted_eids),
                    x_ref=xk_ref,
                    feature_names=fn_k,
                    child_node_ids=[old_nd_k.node_id],
                )
                ok_k, _ = self._verify_concept_roundtrip_and_stability(relift_th, nd_k_bound, b_list_k)
                if not ok_k:
                    all_domains_ok = False
                    break
            if not all_domains_ok:
                continue

            # Bind 2-role modulated historical domains via shared 2nd-order `C_2(C_1)` (supports arbitrary distractors!)
            if matched_2d:
                cid_2 = self._next_concept_id(relift_th)
                c2_contract = ConceptContract(
                    concept_id=cid_2,
                    version=1,
                    input_roles=("__a0", "__a1"),
                    output_role="y",
                    body_ir=f"({cid_1}(__a0) * (1.0 + __a1))",
                    dependency_concept_versions={cid_1: c1_contract.version},
                    epistemic_status="active",
                    source_evidence_ids=trusted_eids,
                    **(
                        {
                            "introduced_generation": int(theory.generation_index),
                            "minted_by": "host",
                            "metadata": {
                                "generation_lineage_provenance": {
                                    "composed_from_concepts": [cid_1],
                                    "parent_generations": {cid_1: int(c1_contract.introduced_generation)},
                                }
                            },
                        }
                        if (theory.generation_index > 0 or bool(theory.lineage_id))
                        else {}
                    ),
                )
                relift_th.verification_receipts.record(
                    "host_concept_minted",
                    evidence_id=obs.evidence_id,
                    candidate_id=f"concept:{cid_2}",
                    concept_id=cid_2,
                    minted_by="host",
                )
                relift_th.register_concept_node(c2_contract)

                for d_k, (old_nd_k, b_list_k, drv_f, mod_f, sx_k, w0_k, w1_k) in sorted(matched_2d.items()):
                    nid_k = self._next_node_id(theory, f"relift2_{d_k}")
                    live_old_k = relift_th.nodes[old_nd_k.node_id]
                    live_old_k.epistemic_status = "limiting_case"
                    live_old_k.limiting_case_of = nid_k
                    live_old_k.version += 1
                    relift_th.upsert_node(live_old_k)

                    xk_ref = np.vstack([np.asarray(b.x_rows, dtype=float) for b in b_list_k])
                    fn_k = b_list_k[0].feature_names
                    sz_k = w1_k / w0_k
                    scales_2d: dict[str, float] = {}
                    if abs(sx_k - 1.0) > 1e-9:
                        scales_2d["__r0"] = sx_k
                    if abs(sz_k - 1.0) > 1e-9:
                        scales_2d["__r1"] = sz_k
                    nd_k_bound, _ = self._bind_domain_node_to_concept(
                        relift_th,
                        contract=c2_contract,
                        target_id=nid_k,
                        domain=d_k,
                        in_map={
                            "role_map": {"__r0": drv_f, "__r1": mod_f},
                            "scales": scales_2d,
                            "shifts": {},
                        },
                        out_map={"scale": w0_k, "shift": 0.0},
                        morphism_kind="affine_scale",
                        hop_rmse=0.0,
                        tolerance=b_list_k[-1].tolerance,
                        step_index=obs.step_index,
                        donor_rows=x0_cat.shape[0],
                        source_evidence_ids=list(trusted_eids),
                        x_ref=xk_ref,
                        feature_names=fn_k,
                        child_node_ids=[old_nd_k.node_id],
                    )
                    ok_k2, _ = self._verify_concept_roundtrip_and_stability(relift_th, nd_k_bound, b_list_k)
                    if not ok_k2:
                        all_domains_ok = False
                        break
            if not all_domains_ok:
                continue

            # The legacy route can compete with U5 in the same step. Charge
            # and retire only concepts displaced from historical callers here too.
            displaced_cids = {
                cid
                for nd, *_ in (*matched_1d.values(), *matched_2d.values())
                for cid in theory._transitive_called_concepts(extract_node_called_concepts(nd))
            }
            self._deprecate_unreferenced_concepts(relift_th, displaced_cids=displaced_cids, protected_cids=set())

            relift_th.refresh_reverified_wormholes()
            try:
                relift_th.validate_graph_integrity()
            except ValueError:
                continue

            relift_action = "InventOperator" if "InventOperator" in self.allowed_actions else "Unify"
            relift_proposals.append(
                CandidateProposal(
                    action=relift_action,
                    candidate_theory=relift_th,
                    primary_node_id=dom0_nid,
                    parent_node_ids=dom0_demoted,
                    k_free_target=len(c1_contract.parameter_names) + 1,
                    donor_support_rows=sum(sum(len(b.x_rows) for b in v[1]) for v in matched_1d.values())
                    + sum(sum(len(b.x_rows) for b in v[1]) for v in matched_2d.values()),
                )
            )
        return relift_proposals

    @staticmethod
    def _rename_concept_calls(tree: ast.AST, aliases: dict[str, str]) -> str:
        """Normalize call targets in a freshly parsed expression, not variable names."""
        for expr in ast.walk(tree):
            if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
                expr.func.id = aliases.get(expr.func.id, expr.func.id)
        return ast.unparse(tree)

    @staticmethod
    def _concept_body_id_free_digest(
        c_obj: ConceptContract,
        concept_reg: dict[str, ConceptContract],
        _memo: dict[str, str] | None = None,
    ) -> str:
        """Compute concept-ID-invariant semantic body digest for deterministic multi-arity event ordering."""
        memo = {} if _memo is None else _memo
        if c_obj.concept_id in memo:
            return memo[c_obj.concept_id]
        body = ast.parse(c_obj.body_ir, mode="eval")
        dep_ids = c_obj.dependency_concept_versions
        # Equal dependency bodies are distinguished by first syntactic use,
        # which preserves the sharing pattern without comparing names.
        first_use: dict[str, int] = {}
        for i, sub in enumerate(ast.walk(body)):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in dep_ids:
                first_use.setdefault(sub.func.id, i)
        memo[c_obj.concept_id] = "recursive_dependency"
        ordered_deps = sorted(
            (
                (
                    DialecticalRevisionEngine._concept_body_id_free_digest(concept_reg[cid], concept_reg, memo)
                    if cid in concept_reg else "missing_dependency",
                    dep_ids[cid],
                    first_use.get(cid, -1),
                    cid,
                )
                for cid in dep_ids
            ),
            key=lambda dep: dep[:3],
        )
        dep_map = {cid: f"dep_{i}" for i, (_, _, _, cid) in enumerate(ordered_deps)}
        dep_digests = [(digest, version) for digest, version, _, _ in ordered_deps]
        norm_ir = DialecticalRevisionEngine._rename_concept_calls(body, dep_map)
        dig = canonical_json_hash(
            [
                list(c_obj.input_roles),
                c_obj.output_role,
                norm_ir,
                list(c_obj.parameter_names),
                [[k_p, float(v_p)] for k_p, v_p in sorted(c_obj.parameter_values.items())],
                [list(c_obj.parameter_constraints.get(k_p, (None, None))) for k_p in c_obj.parameter_names],
                c_obj.parameter_scopes,
                dep_digests,
                list(c_obj.applicability_guard),
            ],
            length=64,
        )
        memo[c_obj.concept_id] = dig
        return dig

    @staticmethod
    def _id_free_target_evidence_digest(batches: list[WorldObservation]) -> str:
        """Domain/evidence-ID-invariant content hash over deduplicated historical obligations."""
        return canonical_json_hash(
            [
                [
                    int(b.step_index),
                    list(b.feature_names),
                    [list(r) for r in b.x_rows],
                    list(b.y_values),
                    float(b.tolerance),
                    bool(b.is_interventional),
                    b.intervened_var,
                ]
                for b in batches
            ],
            length=64,
        )

    @classmethod
    def _id_free_target_model_digest(cls, theory: GlobalTheoryState, node: TheoryNode) -> str:
        """Domain/node-ID-invariant semantic model digest for target ranking and rejection caching."""
        all_c = theory.all_concept_contracts()
        memo: dict[str, str] = {}
        called_cids = sorted(
            extract_node_called_concepts(node),
            key=lambda cid: cls._concept_body_id_free_digest(all_c[cid], all_c, memo) if cid in all_c else "",
        )
        c_rename = {cid: f"__c{i}" for i, cid in enumerate(called_cids)}
        c_sigs = [
            [
                memo.get(cid, ""),
                (node.metadata.get("bound_concept_versions") or {}).get(cid),
                (node.metadata.get("domain_param_bindings") or {}).get(cid),
                (node.metadata.get("instance_param_bindings") or {}).get(cid),
            ]
            for cid in called_cids
        ]

        def _norm_expr(expr: str) -> str:
            if not c_rename:
                return expr
            try:
                return cls._rename_concept_calls(ast.parse(expr, mode="eval"), c_rename)
            except (SyntaxError, ValueError):
                return expr

        sym = node.metadata.get("symbolic_mechanism")
        sym_dict = sym.to_dict() if isinstance(sym, SymbolicMechanism) else (deepcopy(sym) if isinstance(sym, dict) else None)
        if isinstance(sym_dict, dict) and isinstance(sym_dict.get("expression"), str):
            sym_dict["expression"] = _norm_expr(sym_dict["expression"])
        b_wid = node.metadata.get("bound_wormhole_id")
        wh = theory.wormholes.get(str(b_wid)) if b_wid is not None else None
        wh_payload = (
            [wh.morphism_kind, wh.input_mapping, wh.output_mapping, wh.applicability_guard]
            if wh is not None
            else None
        )
        return canonical_json_hash(
            [
                node.layer_role,
                [_norm_expr(t) for t in node.basis_terms],
                [float(w) for w in node.weights],
                theory._effective_role_map(node, node.domain),
                sorted(node.scope_guard, key=canonical_json_hash),
                sym_dict,
                wh_payload,
                c_sigs,
            ],
            length=64,
        )

    def _extract_multi_arity_seed_concept_proposal(
        self,
        root_theory: GlobalTheoryState,
        sp: CandidateProposal,
        obs: WorldObservation,
        obs_batches: list[WorldObservation],
    ) -> tuple[GlobalTheoryState, CandidateProposal, ConceptContract] | None:
        """Factor an un-lifted `1..4`-arity `Generalize`/`InventOperator` node on `obs.domain` into an active `ConceptContract`."""
        cand_th = sp.candidate_theory
        if sp.primary_node_id not in cand_th.nodes:
            return None
        p_nd = cand_th.nodes[sp.primary_node_id]
        if (
            p_nd.domain != obs.domain
            or p_nd.epistemic_status != "active"
            or p_nd.scope_guard
            or p_nd.metadata.get("structural_equations")
            or len(cand_th.active_nodes(obs.domain)) != 1
            or extract_node_called_concepts(p_nd)
        ):
            return None

        rmap = cand_th._effective_role_map(p_nd, obs.domain)
        c_lifted: ConceptContract | None = None
        in_map: dict[str, Any] = {}
        out_map: dict[str, Any] = {"scale": 1.0, "shift": 0.0}

        sym_raw = p_nd.metadata.get("symbolic_mechanism")
        if sym_raw is not None and obs_batches:
            try:
                mech = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
                s_vars = tuple(_symbolic_input_roles(mech))
                if 1 <= len(s_vars) <= 4 and len(mech.linear_parameters) == 1:
                    lp0 = mech.linear_parameters[0]
                    amp = float(mech.parameter_values.get(lp0, 1.0))
                    if abs(amp) >= 1e-6:
                        b0 = obs_batches[-1]
                        xb = np.asarray(b0.x_rows, dtype=float).reshape(len(b0.x_rows), len(b0.feature_names))
                        env_t = build_feature_env(b0.feature_names, xb, rmap)
                        nl_vals = {k_p: float(mech.parameter_values[k_p]) for k_p in mech.nonlinear_parameters}
                        y_zero = np.broadcast_to(
                            evaluate_basis_term(mech.expression, {**env_t, **nl_vals, lp0: 0.0}),
                            (xb.shape[0],),
                        )
                        y_one = np.broadcast_to(
                            evaluate_basis_term(mech.expression, {**env_t, **nl_vals, lp0: 1.0}),
                            (xb.shape[0],),
                        )
                        y_amp = np.broadcast_to(
                            evaluate_basis_term(mech.expression, {**env_t, **nl_vals, lp0: amp}),
                            (xb.shape[0],),
                        )
                        if (
                            float(np.max(np.abs(y_zero))) <= 1e-9
                            and float(np.max(np.abs(amp * y_one - y_amp))) <= 1e-7 * max(1.0, float(np.max(np.abs(y_amp))))
                        ):
                            in_roles = tuple(f"__a{i}" for i in range(len(s_vars)))
                            nl_p = tuple(mech.nonlinear_parameters)
                            p_names = tuple(f"p{i}" for i in range(len(nl_p)))
                            rename_map = {**dict(zip(s_vars, in_roles)), **dict(zip(nl_p, p_names))}
                            parsed_e = ast.parse(mech.expression, mode="eval")

                            class _StripMultiAmp(ast.NodeTransformer):
                                def visit_Name(self, node: ast.Name) -> ast.AST:
                                    if node.id == lp0:
                                        return ast.Constant(value=1.0)
                                    if node.id in rename_map:
                                        return ast.Name(id=rename_map[node.id], ctx=node.ctx)
                                    return node

                            stripped_ir = ast.unparse(_StripMultiAmp().visit(deepcopy(parsed_e)))
                            if self._ast_is_nonlinear_in_roles(stripped_ir, set(in_roles)):
                                p_vals = {p_names[i]: float(mech.parameter_values[nl_p[i]]) for i in range(len(nl_p))}
                                p_bounds = {
                                    p_names[i]: mech.parameter_constraints.get(nl_p[i], (-200.0, 200.0))
                                    for i in range(len(nl_p))
                                }
                                cid_new = self._next_concept_id(cand_th)
                                c_lifted = ConceptContract(
                                    concept_id=cid_new,
                                    version=1,
                                    input_roles=in_roles,
                                    output_role="y",
                                    body_ir=stripped_ir,
                                    parameter_names=p_names,
                                    parameter_values=p_vals,
                                    parameter_constraints=p_bounds,
                                    parameter_scopes={pn: "shared" for pn in p_names},
                                    epistemic_status="active",
                                    source_evidence_ids=tuple(b.evidence_id for b in obs_batches if b.x_rows),
                                )
                                in_map = {
                                    "role_map": {f"__r{i}": str(rmap.get(s_vars[i], s_vars[i])) for i in range(len(s_vars))},
                                    "scales": {},
                                    "shifts": {},
                                }
                                out_map = {"scale": amp, "shift": 0.0}
            except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                c_lifted = None

        if c_lifted is None:
            spec = self._canonicalize_node_to_concept_spec(p_nd, allow_linear=False)
            if spec is None:
                return None
            s_vars, in_roles, body_ir, p_names, p_vals, p_bounds, sy, ty = spec
            if not (1 <= len(in_roles) <= 4) or not self._ast_is_nonlinear_in_roles(body_ir, set(in_roles)):
                return None
            cid_new = self._next_concept_id(cand_th)
            try:
                c_lifted = ConceptContract(
                    concept_id=cid_new,
                    version=1,
                    input_roles=in_roles,
                    output_role="y",
                    body_ir=body_ir,
                    parameter_names=p_names,
                    parameter_values=p_vals,
                    parameter_constraints=p_bounds,
                    parameter_scopes={pn: "shared" for pn in p_names},
                    epistemic_status="active",
                    source_evidence_ids=tuple(b.evidence_id for b in obs_batches if b.x_rows),
                )
            except ValueError:
                return None
            in_map = {
                "role_map": {f"__r{i}": str(rmap.get(s_vars[i], s_vars[i])) for i in range(len(s_vars))},
                "scales": {},
                "shifts": {},
            }
            out_map = {"scale": float(sy), "shift": float(ty)}

        lifted_th = cand_th.clone()
        lifted_th.next_candidate_seq = max(lifted_th.next_candidate_seq, root_theory.next_candidate_seq)
        if root_theory.generation_index > 0 or bool(root_theory.lineage_id):
            c_lifted = replace(
                c_lifted,
                introduced_generation=int(root_theory.generation_index),
                minted_by="host",
            )
        lifted_th.verification_receipts.record(
            "host_concept_minted",
            evidence_id=obs.evidence_id,
            candidate_id=f"concept:{c_lifted.concept_id}",
            concept_id=c_lifted.concept_id,
            minted_by="host",
        )
        lifted_th.register_concept_node(c_lifted)

        dom0_nid = self._next_node_id(lifted_th, f"lift_adopt_{obs.domain}")
        root_theory.next_candidate_seq = max(root_theory.next_candidate_seq, lifted_th.next_candidate_seq)
        # Preserve `sp.parent_node_ids` cleanly and remove the un-lifted intermediate `sp.primary_node_id`
        # if it was created specifically in `sp`, or demote it if it existed in `root_theory`.
        if sp.primary_node_id in root_theory.nodes:
            old_p = lifted_th.nodes[sp.primary_node_id]
            old_p.epistemic_status = "limiting_case"
            old_p.limiting_case_of = dom0_nid
            old_p.version += 1
            lifted_th.upsert_node(old_p)
            demoted_dom0 = [sp.primary_node_id]
        else:
            lifted_th.nodes.pop(sp.primary_node_id, None)
            if sp.primary_node_id in lifted_th.forest.nodes:
                lifted_th.forest.nodes.pop(sp.primary_node_id, None)
            demoted_dom0 = [pid for pid in sp.parent_node_ids if pid in root_theory.nodes]
            for pid in demoted_dom0:
                if pid in lifted_th.nodes:
                    lifted_th.nodes[pid].epistemic_status = "limiting_case"
                    lifted_th.nodes[pid].limiting_case_of = dom0_nid
                    lifted_th.upsert_node(lifted_th.nodes[pid])

        x0_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in obs_batches if b.x_rows])
        nd0_bound, _ = self._bind_domain_node_to_concept(
            lifted_th,
            contract=c_lifted,
            target_id=dom0_nid,
            domain=obs.domain,
            in_map=in_map,
            out_map=out_map,
            morphism_kind="affine_scale",
            hop_rmse=0.0,
            tolerance=obs.tolerance,
            step_index=obs.step_index,
            donor_rows=x0_cat.shape[0],
            source_evidence_ids=[b.evidence_id for b in obs_batches if b.x_rows],
            x_ref=x0_cat,
            feature_names=obs.feature_names,
            child_node_ids=demoted_dom0,
        )
        ok0, _ = self._verify_concept_roundtrip_and_stability(lifted_th, nd0_bound, obs_batches)
        if not ok0:
            return None
        lifted_th.refresh_reverified_wormholes()
        lifted_act = "InventOperator" if "InventOperator" in self.allowed_actions else "Unify"
        lifted_sp = CandidateProposal(
            action=lifted_act,
            candidate_theory=lifted_th,
            primary_node_id=dom0_nid,
            parent_node_ids=demoted_dom0,
            k_free_target=len(c_lifted.parameter_names) + 1,
            donor_support_rows=0,
            requested_operation=sp.requested_operation or sp.action,
            effective_operation=lifted_act,
        )
        return lifted_th, lifted_sp, c_lifted

    @staticmethod
    def _deprecate_unreferenced_concepts(cand_th: GlobalTheoryState, *, displaced_cids: set[str], protected_cids: set[str]) -> None:
        """Deprecate displaced `ConceptContract`s that have neither active domain callers nor active concept dependents."""
        if not displaced_cids:
            return
        still_called: set[str] = set(protected_cids)
        for nd_chk in cand_th.nodes.values():
            if nd_chk.layer_role != "concept" and nd_chk.epistemic_status == "active":
                for used_cid in cand_th._transitive_called_concepts(extract_node_called_concepts(nd_chk)):
                    still_called.add(used_cid)
        contracts = cand_th.all_concept_contracts()
        for cid_k, cc in contracts.items():
            if cc.is_executable and cid_k not in displaced_cids:
                for dep_cid in cand_th._transitive_called_concepts(tuple(cc.dependency_concept_versions.keys())):
                    still_called.add(dep_cid)
        for old_cid in sorted(displaced_cids - still_called):
            old_cc = contracts.get(old_cid)
            if old_cc is not None and old_cc.is_executable:
                cand_th.register_concept_node(replace(old_cc, epistemic_status="deprecated"))

    def _store_deferred_adoption_cache_entry(
        self,
        key: tuple[str, str, str, str, str],
    ) -> None:
        cache = self._deferred_adoption_attempt_cache
        if key in cache:
            cache.pop(key, None)
        elif len(cache) >= MAX_DEFERRED_ADOPTION_CACHE_SIZE:
            oldest_key = next(iter(cache))
            cache.pop(oldest_key, None)
        cache[key] = False

    def _propose_multi_arity_deferred_concept_adoption(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        pre_blanket: RevisionBlanketResult,
        seed_proposals: list[CandidateProposal],
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        """`P1-02` Bounded Event-Driven Multi-Arity (`1 <= k <= 4`) Deferred Concept Adoption & Stale-Concept Upgrade."""
        _ = pre_blanket
        if (
            self.deferred_adoption_policy_version != "u5_multi_arity_upgrade_v1"
            or not self.concept_evolution_enabled
            or not self.retrospective_relifting_enabled
            or "Unify" not in self.allowed_actions
            or obs.is_interventional
            or not obs.x_rows
            or self.max_deferred_adoption_targets_per_event <= 0
        ):
            return []

        base_active_c = theory.active_concept_index()
        obs_batches = self._deduplicate_batches(self._patch_batches(theory, obs, include_unresolved=True))
        trigger_actions = {"InventOperator", "Generalize", "Unify", "Merge", "Rewire", "MergeAndRewire"}

        raw_events: list[tuple[tuple[int, int, int, str], GlobalTheoryState, CandidateProposal | None, ConceptContract]] = []
        seen_event_sigs: set[tuple[str, str]] = set()

        for sp in seed_proposals:
            if sp.action not in trigger_actions:
                continue
            sp_th = sp.candidate_theory
            sp_active_c = sp_th.active_concept_index()
            found_explicit_event = False
            for cid, c_obj in sp_active_c.items():
                k_c = len(c_obj.input_roles)
                if not (1 <= k_c <= 4):
                    continue
                is_new_or_bumped = cid not in base_active_c or int(c_obj.version) > int(base_active_c[cid].version)
                if not is_new_or_bumped:
                    continue
                found_explicit_event = True
                body_dig = self._concept_body_id_free_digest(c_obj, sp_active_c)
                ev_sig = (sp_th.theory_sha256(), cid)
                if ev_sig in seen_event_sigs:
                    continue
                seen_event_sigs.add(ev_sig)
                sort_k = (-len(c_obj.dependency_concept_versions), -k_c, 0, body_dig)
                raw_events.append((sort_k, sp_th, sp, c_obj))

            if (
                not found_explicit_event
                and sp.action in {"Generalize", "InventOperator"}
                and obs_batches
            ):
                lifted_ev = self._extract_multi_arity_seed_concept_proposal(theory, sp, obs, obs_batches)
                if lifted_ev is not None:
                    l_th, l_sp, l_c = lifted_ev
                    body_dig = self._concept_body_id_free_digest(l_c, l_th.active_concept_index())
                    ev_sig = ("lifted_seed", body_dig)
                    if ev_sig not in seen_event_sigs:
                        seen_event_sigs.add(ev_sig)
                        sort_k = (-len(l_c.dependency_concept_versions), -len(l_c.input_roles), 1, body_dig)
                        raw_events.append((sort_k, l_th, l_sp, l_c))

        dom_act_cur = theory.active_nodes(obs.domain)
        if len(dom_act_cur) == 1:
            cur_dom_nd = dom_act_cur[0]
            for cid_cur in theory._transitive_called_concepts(extract_node_called_concepts(cur_dom_nd)):
                c_cur = base_active_c.get(cid_cur)
                if c_cur is None or not (1 <= len(c_cur.input_roles) <= 4):
                    continue
                body_dig = self._concept_body_id_free_digest(c_cur, base_active_c)
                ev_sig = (theory.theory_sha256(), cid_cur)
                if ev_sig in seen_event_sigs:
                    continue
                seen_event_sigs.add(ev_sig)
                sort_k = (-len(c_cur.dependency_concept_versions), -len(c_cur.input_roles), 2, body_dig)
                raw_events.append((sort_k, theory, None, c_cur))

        if not raw_events:
            return []

        raw_events.sort(key=lambda item: item[0])
        selected_events = raw_events[:4]
        out_proposals: list[CandidateProposal] = []
        stats = self.deferred_adoption_stats

        obs_context_digest = obs.observation_digest()
        for _, cand_base_th, sp_ref, c_obj in selected_events:
            k = len(c_obj.input_roles)
            c_nid = cand_base_th.concept_node_id_map().get(c_obj.concept_id)
            if c_nid is None or c_nid not in cand_base_th.nodes:
                continue
            protected_cids = set(cand_base_th._transitive_called_concepts((c_obj.concept_id,))) | {c_obj.concept_id}
            concept_sem_dig = c_obj.semantic_digest()

            # Collect eligible historical single-mechanism non-interventional domains in `cand_base_th`
            hist_domains = dict.fromkeys(
                nd.domain
                for nd in cand_base_th.nodes.values()
                if nd.epistemic_status == "active"
                and nd.layer_role != "concept"
                and nd.domain not in {obs.domain, "*", "global", "abstract", "concept"}
            )
            ranked_targets: list[
                tuple[
                    tuple[int, float, int, int, str, str],
                    str,
                    TheoryNode,
                    list[WorldObservation],
                    tuple[str, ...],
                    set[str],
                    str,
                    str,
                    float,
                ]
            ] = []

            for h_dom in hist_domains:
                h_active = cand_base_th.active_nodes(h_dom)
                if len(h_active) != 1:
                    continue
                h_nd = h_active[0]
                if h_nd.layer_role == "concept" or h_nd.metadata.get("structural_equations"):
                    continue
                if any(
                    obl.domain == h_dom and obl.observation.is_interventional
                    for obl in cand_base_th.obligations.values()
                ):
                    continue
                called_cids = cand_base_th._transitive_called_concepts(extract_node_called_concepts(h_nd))
                if c_obj.concept_id in called_cids or c_obj.concept_id in extract_node_called_concepts(h_nd):
                    continue
                is_stale_upgrade = bool(called_cids)

                indexed_obls = [
                    (int(obl.observation.step_index), self._id_free_target_evidence_digest([obl.observation]), obl.observation)
                    for obl in cand_base_th.obligations.values()
                    if obl.domain == h_dom
                    and obl.ever_validated
                    and obl.epistemic_status in {"explained", "reinterpreted"}
                    and not obl.observation.is_interventional
                    and obl.observation.x_rows
                ]
                if not indexed_obls:
                    continue
                indexed_obls.sort(key=lambda item: (item[0], item[1]))
                h_obls = self._deduplicate_batches([item[2] for item in indexed_obls])
                if not h_obls:
                    continue
                h_features = tuple(h_obls[0].feature_names)
                if len(h_features) < k or any(b.feature_names != h_features for b in h_obls):
                    continue

                total_h_rows = max(1, sum(len(b.x_rows) for b in h_obls))
                old_nll_h = cand_base_th.unique_evidence_nll_bits(
                    h_obls, noise_scale_ratio=self.public_noise_scale_ratio
                )
                old_nll_per_row = round(float(old_nll_h) / float(total_h_rows), 10)
                earliest_step = min(int(b.step_index) for b in h_obls)
                tgt_ev_dig = self._id_free_target_evidence_digest(h_obls)
                tgt_mod_dig = self._id_free_target_model_digest(cand_base_th, h_nd)
                sort_tuple = (
                    0 if not is_stale_upgrade else 1,
                    -old_nll_per_row,
                    -len(h_obls),
                    earliest_step,
                    tgt_ev_dig,
                    tgt_mod_dig,
                )
                ranked_targets.append(
                    (
                        sort_tuple,
                        h_dom,
                        h_nd,
                        h_obls,
                        h_features,
                        set(called_cids),
                        tgt_ev_dig,
                        tgt_mod_dig,
                        float(old_nll_h),
                    )
                )

            if not ranked_targets:
                continue

            stats["events"] = int(stats.get("events", 0)) + 1
            ranked_targets.sort(key=lambda item: item[0])
            bounded_targets = ranked_targets[: self.max_deferred_adoption_targets_per_event]

            base_mdl_bits = (
                cand_base_th.canonical_graph_mdl_bits()
                if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
                else cand_base_th.effective_graph_mdl_bits()
            )
            base_obs_ev = cand_base_th.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
            base_obs_passed = _observation_passed(base_obs_ev)

            def _verify_zero_sibling_and_obs_regression(cand_check_th: GlobalTheoryState, touched_doms: set[str]) -> bool:
                chk_obs_ev = cand_check_th.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
                if base_obs_passed:
                    if not _observation_passed(chk_obs_ev):
                        return False
                    if chk_obs_ev.residual_rmse > base_obs_ev.residual_rmse + 1e-7:
                        return False
                for eid_s, obl_s in cand_base_th.obligations.items():
                    if eid_s == obs.evidence_id or obl_s.domain in touched_doms or not obl_s.ever_validated:
                        continue
                    chk_s = cand_check_th.explain_obligation(obl_s, update_ledger=False, step_index=obs.step_index)
                    if not _obligation_passes_retention(obl_s, chk_s):
                        return False
                return True

            def _wrap_adoption_proposal(
                adopted_th: GlobalTheoryState,
                inst_primary_nid: str,
                inst_parent_nids: list[str],
                k_free_val: int,
                donor_rows_val: int,
            ) -> CandidateProposal | None:
                try:
                    adopted_th.validate_graph_integrity()
                except ValueError:
                    return None
                if sp_ref is None:
                    return CandidateProposal(
                        action="Unify",
                        candidate_theory=adopted_th,
                        primary_node_id=inst_primary_nid,
                        parent_node_ids=list(inst_parent_nids),
                        k_free_target=k_free_val,
                        donor_support_rows=donor_rows_val,
                    )
                act_use = sp_ref.action if sp_ref.action in {"InventOperator", "Generalize", "Unify"} else "Unify"
                prim_nid = (
                    sp_ref.primary_node_id
                    if (sp_ref.primary_node_id and sp_ref.primary_node_id in adopted_th.nodes)
                    else inst_primary_nid
                )
                merged_parents = list(dict.fromkeys([*sp_ref.parent_node_ids, *inst_parent_nids]))
                cert_use: ConservativeExtensionCert | None = None
                if act_use == "Generalize" or sp_ref.certificate is not None:
                    p_nodes_cert = [theory.nodes[pid] for pid in sp_ref.parent_node_ids if pid in theory.nodes]
                    cert_use = build_conservative_extension_certificate(
                        action=act_use,
                        prior_theory=theory,
                        candidate_theory=adopted_th,
                        candidate_node=adopted_th.nodes[prim_nid],
                        parent_nodes=p_nodes_cert,
                        domain_obligations=list(theory.obligations.values()),
                        new_obs=obs,
                        initial_new_rmse=initial_rmse,
                    )
                    if not cert_use.approved or not is_certificate_currently_valid(adopted_th, cert_use):
                        return None
                return CandidateProposal(
                    action=act_use,
                    candidate_theory=adopted_th,
                    primary_node_id=prim_nid,
                    parent_node_ids=merged_parents,
                    certificate=cert_use,
                    k_free_target=max(int(sp_ref.k_free_target), int(k_free_val)),
                    donor_support_rows=max(int(sp_ref.donor_support_rows), int(donor_rows_val)),
                    requested_operation=sp_ref.requested_operation or act_use,
                    effective_operation=sp_ref.effective_operation or act_use,
                )

            # Validated individual fits eligible for single-target and/or cumulative multi-target adoption
            stability_verified_fits: list[dict[str, Any]] = []

            # Only cache rejection before allocating a candidate ID. Checks
            # after construction can affect cumulative fits and later IDs.
            fit_context_digest = canonical_json_hash([
                cand_base_th.theory_sha256(),
                cand_base_th._concept_version_history,
                [
                    (eid, obl.observation.observation_digest(), obl.epistemic_status, bool(obl.ever_validated))
                    for eid, obl in sorted(cand_base_th.obligations.items())
                ],
                self.epistemic_scoring_mode,
                self.public_noise_scale_ratio,
                self.u4_empowered_mode,
            ], length=64)
            for (
                _,
                h_dom,
                h_nd,
                h_obls,
                h_features,
                displaced_cids,
                tgt_ev_dig,
                tgt_mod_dig,
                old_nll_h,
            ) in bounded_targets:
                is_stale_upgrade = bool(displaced_cids)
                cache_key = (
                    concept_sem_dig,
                    canonical_json_hash([tgt_ev_dig, [b.observation_digest() for b in h_obls]], length=64),
                    tgt_mod_dig,
                    canonical_json_hash([obs_context_digest, fit_context_digest, h_dom], length=64),
                    self.deferred_adoption_policy_version,
                )
                cand_base_th.next_candidate_seq = max(cand_base_th.next_candidate_seq, theory.next_candidate_seq)
                if self._deferred_adoption_attempt_cache.get(cache_key) is False:
                    stats["cache_hits"] = int(stats.get("cache_hits", 0)) + 1
                    continue

                stats["attempts"] = int(stats.get("attempts", 0)) + 1
                pre_fit_seq = cand_base_th.next_candidate_seq
                rej_counts: dict[str, int] = {}
                inst_cands = self._propose_concept_instantiate(
                    cand_base_th,
                    obs,
                    initial_rmse,
                    source_node_ids=(c_nid,),
                    target_domain_override=h_dom,
                    target_batches_override=h_obls,
                    declared_features_override=h_features,
                    _out_rejection_counts=rej_counts,
                )
                theory.next_candidate_seq = max(theory.next_candidate_seq, cand_base_th.next_candidate_seq)

                if not inst_cands:
                    if rej_counts.get("tangent", 0) > 0:
                        stats["rejected_tangent"] = int(stats.get("rejected_tangent", 0)) + 1
                    elif rej_counts.get("stability", 0) > 0:
                        stats["rejected_stability"] = int(stats.get("rejected_stability", 0)) + 1
                    else:
                        stats["rejected_no_gain"] = int(stats.get("rejected_no_gain", 0)) + 1
                    if cand_base_th.next_candidate_seq == pre_fit_seq:
                        self._store_deferred_adoption_cache_entry(cache_key)
                    continue

                inst_p = inst_cands[0]
                inst_th = inst_p.candidate_theory
                new_h_nd = inst_th.nodes.get(inst_p.primary_node_id)
                if new_h_nd is None:
                    stats["rejected_no_gain"] = int(stats.get("rejected_no_gain", 0)) + 1
                    continue

                # Guard 1: Must pass ALL historical obligations of `h_dom` (`max_ratio <= 1.0`, valid in scope)
                xh_blocks: list[np.ndarray] = []
                yh_blocks: list[np.ndarray] = []
                old_sq_err = 0.0
                new_sq_err = 0.0
                all_h_passed = True
                for b_h in h_obls:
                    ev_new_b = inst_th.explain_obligation(b_h, update_ledger=False, step_index=obs.step_index)
                    if not _observation_passed(ev_new_b) or ev_new_b.residual_rmse > float(b_h.tolerance) + 1e-12:
                        all_h_passed = False
                        break
                    ev_old_b = cand_base_th.explain_obligation(b_h, update_ledger=False, step_index=obs.step_index)
                    xb_h = np.asarray(b_h.x_rows, dtype=float).reshape(len(b_h.x_rows), len(h_features))
                    yb_h = np.asarray(b_h.y_values, dtype=float)
                    xh_blocks.append(xb_h)
                    yh_blocks.append(yb_h)
                    n_b = len(yb_h)
                    old_sq_err += float(n_b) * (float(ev_old_b.residual_rmse) ** 2)
                    new_sq_err += float(n_b) * (float(ev_new_b.residual_rmse) ** 2)

                if not all_h_passed or not xh_blocks:
                    stats["rejected_no_gain"] = int(stats.get("rejected_no_gain", 0)) + 1
                    continue

                xh_cat = np.vstack(xh_blocks)
                yh_cat = np.concatenate(yh_blocks)
                n_h_tot = max(1, yh_cat.shape[0])
                old_rmse_h = math.sqrt(old_sq_err / float(n_h_tot))
                new_rmse_h = math.sqrt(new_sq_err / float(n_h_tot))
                y_scale_obs = float(np.max(np.abs(yh_cat))) if yh_cat.size > 0 else 1.0
                tol_max_h = max(float(b.tolerance) for b in h_obls)
                env_cap = max(50.0 * max(y_scale_obs, tol_max_h), 100.0)

                # Guard 2: Pullback envelope magnitude stability guard
                pb_probes = _domain_pullback_envelope_probes(xh_cat)
                cand_max_abs_env = 0.0
                inc_max_abs_env = 0.0
                if pb_probes.size > 0:
                    try:
                        cand_pb_out = inst_th.evaluate_single_node(
                            new_h_nd, h_dom, h_features, pb_probes, is_interventional=False, strict=True
                        )
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        stats["rejected_stability"] = int(stats.get("rejected_stability", 0)) + 1
                        continue
                    if not np.all(np.isfinite(cand_pb_out)):
                        stats["rejected_stability"] = int(stats.get("rejected_stability", 0)) + 1
                        continue
                    cand_max_abs_env = float(np.max(np.abs(cand_pb_out)))

                    try:
                        inc_pb_out = cand_base_th.evaluate_single_node(
                            h_nd, h_dom, h_features, pb_probes, is_interventional=False, strict=True
                        )
                        inc_max_abs_env = (
                            float(np.max(np.abs(inc_pb_out))) if np.all(np.isfinite(inc_pb_out)) else float("inf")
                        )
                    except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError):
                        inc_max_abs_env = float("inf")

                    if inc_max_abs_env <= env_cap:
                        if cand_max_abs_env > env_cap:
                            stats["rejected_stability"] = int(stats.get("rejected_stability", 0)) + 1
                            continue
                    else:
                        if cand_max_abs_env >= inc_max_abs_env:
                            stats["rejected_stability"] = int(stats.get("rejected_stability", 0)) + 1
                            continue

                # Deprecate any older concept contracts that now have zero active callers in `inst_th`
                self._deprecate_unreferenced_concepts(
                    inst_th, displaced_cids=displaced_cids, protected_cids=protected_cids
                )
                inst_th.refresh_reverified_wormholes()

                new_mdl_bits = (
                    inst_th.canonical_graph_mdl_bits()
                    if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
                    else inst_th.effective_graph_mdl_bits()
                )
                new_nll_h = inst_th.unique_evidence_nll_bits(
                    h_obls, noise_scale_ratio=self.public_noise_scale_ratio
                )
                delta_mdl_bits = float(new_mdl_bits - base_mdl_bits)
                delta_nll_bits = float(new_nll_h - old_nll_h)
                delta_total_bits = delta_mdl_bits + delta_nll_bits
                sigma_ref_h = compute_observation_noise_scale(
                    h_obls[-1], noise_scale_ratio=self.public_noise_scale_ratio
                )

                # Guard 3 (single-target): Unified NLL + MDL gain & zero regression
                single_gain_ok = False
                if not is_stale_upgrade:
                    fit_non_worse = new_rmse_h <= max(old_rmse_h * 1.35, old_rmse_h + float(sigma_ref_h))
                    if fit_non_worse and delta_total_bits <= 1e-6:
                        single_gain_ok = True
                else:
                    replaces_explosive_incumbent = (
                        inc_max_abs_env > env_cap
                        and cand_max_abs_env <= env_cap
                        and new_rmse_h <= old_rmse_h + 0.25 * float(sigma_ref_h)
                        and delta_mdl_bits <= 4.0
                    )
                    if (
                        delta_total_bits < -0.25
                        or (new_rmse_h <= 0.90 * old_rmse_h and delta_mdl_bits <= 2.0)
                        or replaces_explosive_incumbent
                    ):
                        single_gain_ok = True

                single_emitted = False
                if single_gain_ok and _verify_zero_sibling_and_obs_regression(inst_th, {h_dom}):
                    wrapped_single = _wrap_adoption_proposal(
                        inst_th,
                        inst_p.primary_node_id,
                        inst_p.parent_node_ids,
                        inst_p.k_free_target,
                        inst_p.donor_support_rows,
                    )
                    if wrapped_single is not None:
                        out_proposals.append(wrapped_single)
                        single_emitted = True
                        stats["proposals_emitted"] = int(stats.get("proposals_emitted", 0)) + 1
                        if is_stale_upgrade:
                            stats["stale_concept_upgrades_emitted"] = (
                                int(stats.get("stale_concept_upgrades_emitted", 0)) + 1
                            )

                # Also eligible for cumulative multi-target batch adoption if per-domain fit is non-degrading
                eligible_for_cumulative = (
                    new_rmse_h <= max(old_rmse_h * 1.35, old_rmse_h + float(sigma_ref_h))
                    if not is_stale_upgrade
                    else (
                        delta_nll_bits <= 0.35
                        and new_rmse_h <= old_rmse_h + 0.15 * float(sigma_ref_h) + 1e-9
                    )
                )
                stability_verified_fits.append(
                    {
                        "domain": h_dom,
                        "h_obls": h_obls,
                        "h_features": h_features,
                        "is_stale_upgrade": is_stale_upgrade,
                        "displaced_cids": displaced_cids,
                        "single_emitted": single_emitted,
                        "eligible_for_cumulative": eligible_for_cumulative,
                        "old_nll_h": old_nll_h,
                    }
                )

            # Cumulative multi-target adoption/upgrade when >= 2 targets match `c_obj` (crucial when >= 2 early
            # domains share an incomplete stale concept `c_old`, so upgrading all callers retires `c_old` cleanly!)
            cum_candidates = [item for item in stability_verified_fits if item["eligible_for_cumulative"]]
            cum_emitted_domains: set[str] = set()
            if len(cum_candidates) >= 2:
                cum_th = cand_base_th.clone()
                cum_th.next_candidate_seq = max(cum_th.next_candidate_seq, theory.next_candidate_seq)
                cum_parents: list[str] = []
                cum_last_nid = ""
                cum_max_k_free = 0
                cum_max_donor_rows = 0
                cum_old_nll_sum = 0.0
                cum_new_nll_sum = 0.0
                cum_doms: set[str] = set()
                cum_any_stale = False
                cum_all_ok = True

                for item_c in cum_candidates:
                    sub_cands = self._propose_concept_instantiate(
                        cum_th,
                        obs,
                        initial_rmse,
                        source_node_ids=(c_nid,),
                        target_domain_override=item_c["domain"],
                        target_batches_override=item_c["h_obls"],
                        declared_features_override=item_c["h_features"],
                    )
                    theory.next_candidate_seq = max(theory.next_candidate_seq, cum_th.next_candidate_seq)
                    if not sub_cands:
                        cum_all_ok = False
                        break
                    sub_p = sub_cands[0]
                    cum_th = sub_p.candidate_theory
                    cum_last_nid = sub_p.primary_node_id
                    cum_parents.extend(sub_p.parent_node_ids)
                    cum_max_k_free = max(cum_max_k_free, int(sub_p.k_free_target))
                    cum_max_donor_rows = max(cum_max_donor_rows, int(sub_p.donor_support_rows))
                    cum_doms.add(item_c["domain"])
                    cum_any_stale = cum_any_stale or bool(item_c["is_stale_upgrade"])
                    cum_old_nll_sum += float(item_c["old_nll_h"])
                    cum_new_nll_sum += cum_th.unique_evidence_nll_bits(
                        item_c["h_obls"], noise_scale_ratio=self.public_noise_scale_ratio
                    )

                if cum_all_ok and len(cum_doms) >= 2:
                    self._deprecate_unreferenced_concepts(
                        cum_th,
                        displaced_cids=set().union(*(item["displaced_cids"] for item in cum_candidates)),
                        protected_cids=protected_cids,
                    )
                    cum_th.refresh_reverified_wormholes()
                    cum_mdl_bits = (
                        cum_th.canonical_graph_mdl_bits()
                        if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE
                        else cum_th.effective_graph_mdl_bits()
                    )
                    cum_delta_total = float(cum_mdl_bits - base_mdl_bits) + float(cum_new_nll_sum - cum_old_nll_sum)
                    cum_gain_ok = (cum_delta_total < -0.25) if cum_any_stale else (cum_delta_total <= 1e-6)
                    if cum_gain_ok and _verify_zero_sibling_and_obs_regression(cum_th, cum_doms):
                        wrapped_cum = _wrap_adoption_proposal(
                            cum_th,
                            cum_last_nid,
                            cum_parents,
                            cum_max_k_free,
                            cum_max_donor_rows,
                        )
                        if wrapped_cum is not None:
                            out_proposals.append(wrapped_cum)
                            cum_emitted_domains = set(cum_doms)
                            stats["proposals_emitted"] = int(stats.get("proposals_emitted", 0)) + 1
                            if cum_any_stale:
                                stats["stale_concept_upgrades_emitted"] = (
                                    int(stats.get("stale_concept_upgrades_emitted", 0)) + 1
                                )

            for item_f in stability_verified_fits:
                was_emitted = bool(item_f["single_emitted"] or item_f["domain"] in cum_emitted_domains)
                if not was_emitted:
                    stats["rejected_no_gain"] = int(stats.get("rejected_no_gain", 0)) + 1

        return out_proposals

    def _collect_all_proposals(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        pre_blanket: RevisionBlanketResult,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        proposals: list[CandidateProposal] = []
        proposals.extend(self._propose_reuse_or_nochange(theory, obs, diagnosis, initial_rmse))

        # Always check `Collapse` even when `initial_rmse <= tolerance` (e.g. confirmatory broad-range batch!)
        if "Collapse" in self.allowed_actions:
            proposals.extend(self._propose_collapse(theory, obs, initial_rmse))

        if initial_rmse <= obs.tolerance and diagnosis.explanation_path:
            # Already within tolerance; `Reuse`, optional `Collapse`, sparse `Unify`, and `U24-G5` abstraction opportunities compete
            if self.arm in {"WormholeDAG", "FullHegel"} and len(obs.x_rows) <= len(obs.feature_names) + 2:
                proposals.extend(
                    self._propose_unify(
                        theory,
                        obs,
                        initial_rmse,
                        symbolic_only=(self.arm == "FullHegel" and self.epistemic_scoring_mode == "legacy_mdl"),
                    )
                )
                if (
                    self.deferred_adoption_policy_version == "u5_multi_arity_upgrade_v1"
                    and self.concept_evolution_enabled
                    and self.retrospective_relifting_enabled
                    and not obs.is_interventional
                ):
                    known_doms = {obl.domain for obl in theory.obligations.values()} | {obs.domain}
                    if len(known_doms) >= 2:
                        proposals.extend(
                            self._propose_multi_arity_deferred_concept_adoption(
                                theory, obs, pre_blanket, proposals, initial_rmse
                            )
                        )
            elif self.concept_evolution_enabled and self.retrospective_relifting_enabled and not obs.is_interventional:
                known_doms = {obl.domain for obl in theory.obligations.values()} | {obs.domain}
                if len(known_doms) >= 2:
                    proposals.extend(self._propose_concept_lift(theory, obs, initial_rmse, from_unify=True))
                    proposals.extend(
                        self._propose_retrospective_relifting(theory, obs, pre_blanket, proposals, initial_rmse)
                    )
            return proposals

        if diagnosis.conflict_kind == "noise_only" and diagnosis.explanation_path:
            # Unstructured pure noise: do NOT overfit or split!
            return proposals

        if self.arm == "FlatArchive":
            proposals.extend(self._propose_flat_archive(theory, obs))
            return proposals

        proposals.extend(self._propose_local_refit(theory, obs, diagnosis.explanation_path))
        proposals.extend(self._propose_ancestor_reweight(theory, obs, diagnosis.explanation_path))
        proposals.extend(self._propose_specialize(theory, obs, diagnosis.explanation_path))
        proposals.extend(self._propose_local_expressions(theory, obs, diagnosis))
        proposals.extend(self._propose_generalize(theory, obs, initial_rmse))
        if self.concept_evolution_enabled and "InventOperator" in self.allowed_actions:
            proposals.extend(self._propose_invent_operator(theory, obs, diagnosis, initial_rmse))
        proposals.extend(self._propose_reground(theory, obs, initial_rmse))
        proposals.extend(self._propose_unify(theory, obs, initial_rmse))
        proposals.extend(self._propose_merge_and_rewire(theory, obs, diagnosis.explanation_path))
        if not (self.u4_empowered_mode and self.u4_zero_call_closure_enabled):
            proposals.extend(self._propose_from_external_hook(theory, obs, diagnosis, pre_blanket, initial_rmse))
        if self.concept_evolution_enabled and self.retrospective_relifting_enabled:
            proposals.extend(self._propose_retrospective_relifting(theory, obs, pre_blanket, proposals, initial_rmse))
        return proposals

    def _attach_deferred_adoption_report_telemetry(self, report: M11StepReport) -> M11StepReport:
        stats = self.deferred_adoption_stats
        if any(int(v) > 0 for v in stats.values()):
            snap = {k: int(stats.get(k, 0)) for k in DEFERRED_ADOPTION_STATS_KEYS}
            report.deferred_adoption_stats = snap  # type: ignore[attr-defined]
            existing_diag = getattr(report, "diagnostics", None)
            diag_out = dict(existing_diag) if isinstance(existing_diag, dict) else {}
            diag_out["deferred_adoption_stats"] = dict(snap)
            report.diagnostics = diag_out  # type: ignore[attr-defined]
        return report

    def hegel_step(self, theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
        """Execute one full atomic dialectical theory revision step on `(theory, obs)`."""
        t_start = time.perf_counter()
        pre_sha = theory.theory_sha256()
        pre_count = len(theory.obligations)
        pre_da_cache = (
            dict(self._deferred_adoption_attempt_cache)
            if self.deferred_adoption_policy_version != DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION
            else None
        )
        pre_da_stats = (
            dict(self.deferred_adoption_stats)
            if self.deferred_adoption_policy_version != DEFAULT_DEFERRED_ADOPTION_POLICY_VERSION
            else None
        )
        obs = theory.append_observation(obs).observation
        tx = RevisionTransaction(theory)
        try:
            with tx:
                report = self._revise_in_transaction(theory, obs, tx, t_start, pre_sha=pre_sha, pre_count=pre_count)
        finally:
            if not tx.structure_committed:
                if pre_da_cache is not None:
                    self._deferred_adoption_attempt_cache = pre_da_cache
                if pre_da_stats is not None:
                    self.deferred_adoption_stats = pre_da_stats
        return self._attach_deferred_adoption_report_telemetry(report)

    @staticmethod
    def _evaluate_wormhole_edge_transport(
        theory: GlobalTheoryState,
        edge: GeneralizedWormhole,
        feature_names: tuple[str, ...],
        x_arr: np.ndarray,
    ) -> np.ndarray:
        """Compute direct transported prediction `O_W(f_A(I_W(x)))` across `edge` (`P0-02` / `P1-06`)."""
        s_nd = theory.nodes[edge.source_node_id]
        t_nd = theory.nodes[edge.target_node_id]
        n_rows = x_arr.shape[0]
        if n_rows == 0:
            return np.zeros(0, dtype=float)
        env_t = build_feature_env(feature_names, x_arr, theory._effective_role_map(t_nd, t_nd.domain))
        exec_ctx = theory.execution_context(domain=t_nd.domain, node_id=t_nd.node_id)

        if s_nd.layer_role == "concept":
            raw_c = s_nd.metadata.get("concept_contract")
            if not isinstance(raw_c, dict):
                raise ValueError(f"Concept node {s_nd.node_id!r} missing concept_contract")
            c_obj = ConceptContract.from_dict(raw_c)
            if not c_obj.is_executable:
                raise ValueError(f"Concept {c_obj.concept_id!r} is not executable")
            canon_roles = tuple(f"__r{i}" for i in range(len(c_obj.input_roles)))
            d_to_tgt, _, d_sc, d_sh = resolve_canonical_wormhole_bindings(
                c_obj.input_roles,
                canon_roles,
                edge.input_mapping,
                source_feature_map=s_nd.feature_role_map,
                node_id=t_nd.node_id,
            )
            c_env: dict[str, Any] = {}
            for role_name in c_obj.input_roles:
                tgt_col = d_to_tgt[role_name]
                if tgt_col not in env_t:
                    raise KeyError(f"Missing target feature {tgt_col!r} for concept wormhole {edge.wormhole_id!r}")
                c_env[role_name] = float(d_sc[role_name]) * np.asarray(env_t[tgt_col], dtype=float) + float(d_sh[role_name])
            if c_obj.applicability_guard or s_nd.scope_guard:
                z_c_cols = tuple(c_obj.input_roles)
                z_c_mat = (
                    np.column_stack([np.broadcast_to(np.asarray(c_env[r], dtype=float), (n_rows,)) for r in z_c_cols])
                    if z_c_cols
                    else np.zeros((n_rows, 0), dtype=float)
                )
                if c_obj.applicability_guard:
                    c_mask = evaluate_scope_guard_mask(list(c_obj.applicability_guard), z_c_cols, z_c_mat)
                    if not np.all(c_mask):
                        raise ValueError(
                            f"Transported inputs on {edge.wormhole_id!r} fall outside concept applicability_guard of {c_obj.concept_id!r}"
                        )
                if s_nd.scope_guard:
                    s_mask = evaluate_scope_guard_mask(
                        list(s_nd.scope_guard), z_c_cols, z_c_mat, feature_role_map=s_nd.feature_role_map
                    )
                    if not np.all(s_mask):
                        raise ValueError(
                            f"Transported inputs on {edge.wormhole_id!r} fall outside donor scope_guard on {s_nd.node_id!r}"
                        )
            call_expr = f"{c_obj.concept_id}(" + ", ".join(c_obj.input_roles) + ")"
            raw_pred = np.asarray(
                np.broadcast_to(
                    evaluate_basis_term(
                        call_expr,
                        c_env,
                        strict=True,
                        concept_registry=exec_ctx["concept_registry"],
                        concept_param_bindings=exec_ctx["parameter_bindings"],
                    ),
                    (n_rows,),
                ),
                dtype=float,
            )
        else:
            s_vars, canon_roles = theory._infer_wormhole_source_roles(s_nd, edge.input_mapping)
            if not s_vars:
                raise ValueError(f"Cannot infer source variable roles on {s_nd.node_id!r} for {edge.wormhole_id!r}")
            d_to_tgt, _, d_sc, d_sh = resolve_canonical_wormhole_bindings(
                s_vars,
                canon_roles,
                edge.input_mapping,
                source_feature_map=s_nd.feature_role_map,
                node_id=t_nd.node_id,
            )
            src_col_names: list[str] = []
            src_cols: list[np.ndarray] = []
            for sv in s_vars:
                tgt_col = d_to_tgt[sv]
                if tgt_col not in env_t:
                    raise KeyError(f"Missing target feature {tgt_col!r} for wormhole {edge.wormhole_id!r}")
                z_col = float(d_sc[sv]) * np.asarray(env_t[tgt_col], dtype=float) + float(d_sh[sv])
                src_col_names.append(str(s_nd.feature_role_map.get(sv, sv)))
                src_cols.append(z_col)
            z_mat = np.column_stack(src_cols) if src_cols else np.zeros((n_rows, 0), dtype=float)
            if s_nd.scope_guard:
                d_in_scope, d_invalid = theory._routing_guard_assessment(
                    s_nd, s_nd.domain, tuple(src_col_names), z_mat
                )
                if np.any(d_invalid) or not np.all(d_in_scope):
                    raise ValueError(
                        f"Transported inputs on {edge.wormhole_id!r} fall outside donor scope_guard on {s_nd.node_id!r}"
                    )
            raw_pred = theory.evaluate_single_node(
                s_nd,
                s_nd.domain,
                tuple(src_col_names),
                z_mat,
                is_interventional=False,
                strict=True,
            )

        sy = float(edge.output_mapping.get("scale", 1.0))
        ty = float(edge.output_mapping.get("shift", 0.0))
        out = sy * np.asarray(raw_pred, dtype=float) + ty
        if not np.all(np.isfinite(out)):
            raise ValueError(f"Non-finite wormhole transport output on {edge.wormhole_id!r}")
        return out

    def _recertify_stale_wormholes_with_independent_witnesses(
        self,
        win_th: GlobalTheoryState,
        *,
        evidence_id: str,
    ) -> None:
        """Re-certify stale/rebound wormholes ONLY via direct transport on independent target witnesses (`P0-02` / `P1-06`)."""
        stale_items = sorted(
            win_th.wormholes.items(),
            key=lambda item: (1 if item[1].composed_from_ids else 0, item[0]),
        )
        for wid, _ in stale_items:
            live_edge = win_th.wormholes[wid]
            is_rebound_cand = (
                live_edge.epistemic_status == "candidate"
                and bool((live_edge.structure_mapping or {}).get("stale_rebound_unverified", False))
            )
            if live_edge.epistemic_status != "stale_requires_reverify" and not is_rebound_cand:
                continue

            s_nd = win_th.nodes.get(live_edge.source_node_id)
            t_nd = win_th.nodes.get(live_edge.target_node_id)
            comps_ok = all(
                cid in win_th.wormholes and win_th.wormholes[cid].has_certified_cross_domain_transport
                for cid in live_edge.composed_from_ids
            )
            if (
                not comps_ok
                or bool((live_edge.structure_mapping or {}).get("unresolved_upstream_guard", False))
                or s_nd is None
                or t_nd is None
                or s_nd.epistemic_status != "active"
                or t_nd.epistemic_status != "active"
            ):
                win_th.wormholes[wid] = replace(
                    live_edge,
                    preservation_contract={
                        **deepcopy(live_edge.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    },
                    verification_receipt_ids=[],
                )
                continue

            # Check role compatibility safely (`P1-06`: never raise unhandled exception on donor signature change!)
            role_ok = True
            try:
                if s_nd.layer_role == "concept":
                    raw_c_chk = s_nd.metadata.get("concept_contract") or {}
                    c_chk = ConceptContract.from_dict(raw_c_chk)
                    resolve_canonical_wormhole_bindings(
                        c_chk.input_roles,
                        tuple(f"__r{i}" for i in range(len(c_chk.input_roles))),
                        live_edge.input_mapping,
                        source_feature_map=s_nd.feature_role_map,
                        node_id=t_nd.node_id,
                    )
                else:
                    sv_chk, cr_chk = win_th._infer_wormhole_source_roles(s_nd, live_edge.input_mapping)
                    if not sv_chk:
                        role_ok = False
                    else:
                        resolve_canonical_wormhole_bindings(
                            sv_chk,
                            cr_chk,
                            live_edge.input_mapping,
                            source_feature_map=s_nd.feature_role_map,
                            node_id=t_nd.node_id,
                        )
            except (KeyError, ValueError, TypeError, SyntaxError):
                role_ok = False

            if not role_ok:
                win_th.wormholes[wid] = replace(
                    live_edge,
                    structure_mapping={
                        **deepcopy(live_edge.structure_mapping or {}),
                        "role_binding_incompatible": True,
                    },
                    preservation_contract={
                        **deepcopy(live_edge.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    },
                    verification_receipt_ids=[],
                )
                continue

            # Gather independent public observations on `t_nd.domain` (`len > 0` mandatory — `all([])` forbidden!)
            dom_obls = [
                obl
                for obl in win_th.obligations.values()
                if obl.domain == t_nd.domain
                and obl.observation.x_rows
                and not obl.observation.is_interventional
            ]
            combined_guard = [*list(t_nd.scope_guard), *list(live_edge.applicability_guard)]
            rmap_t = win_th._effective_role_map(t_nd, t_nd.domain)
            is_synced_proxy = bool(
                t_nd.metadata.get("wormhole_sync_donor")
                and str(t_nd.metadata.get("bound_wormhole_id", "")) == wid
            )

            witness_eids: list[str] = []
            max_trans_rmse = 0.0
            max_comm_rmse = 0.0
            all_witnesses_passed = True

            for obl_t in dom_obls:
                b_obs = obl_t.observation
                xb_full = np.asarray(b_obs.x_rows, dtype=float).reshape(len(b_obs.x_rows), len(b_obs.feature_names))
                yb_full = np.asarray(b_obs.y_values, dtype=float)
                if combined_guard:
                    try:
                        g_mask = evaluate_scope_guard_mask(combined_guard, b_obs.feature_names, xb_full, feature_role_map=rmap_t)
                    except (KeyError, ValueError, TypeError, ArithmeticError):
                        all_witnesses_passed = False
                        break
                    if not np.any(g_mask):
                        continue
                    xb = xb_full[g_mask]
                    yb = yb_full[g_mask]
                else:
                    xb = xb_full
                    yb = yb_full
                try:
                    y_trans = self._evaluate_wormhole_edge_transport(win_th, live_edge, b_obs.feature_names, xb)
                except (ArithmeticError, KeyError, ValueError, TypeError, SyntaxError):
                    all_witnesses_passed = False
                    break
                trans_rmse = float(np.sqrt(np.mean((y_trans - yb) ** 2)))
                if not math.isfinite(trans_rmse) or trans_rmse > float(b_obs.tolerance) + 1e-12:
                    all_witnesses_passed = False
                    break
                max_trans_rmse = max(max_trans_rmse, trans_rmse)

                if not is_synced_proxy:
                    try:
                        y_indep = win_th.evaluate_single_node(
                            t_nd, b_obs.domain, b_obs.feature_names, xb, is_interventional=False, strict=True
                        )
                    except (ArithmeticError, KeyError, ValueError, TypeError, SyntaxError):
                        all_witnesses_passed = False
                        break
                    comm_rmse = float(np.sqrt(np.mean((y_indep - y_trans) ** 2)))
                    if not math.isfinite(comm_rmse) or comm_rmse > float(b_obs.tolerance) + 1e-12:
                        all_witnesses_passed = False
                        break
                    max_comm_rmse = max(max_comm_rmse, comm_rmse)
                witness_eids.append(obl_t.evidence_id)

            if not witness_eids or not all_witnesses_passed:
                win_th.wormholes[wid] = replace(
                    live_edge,
                    preservation_contract={
                        **deepcopy(live_edge.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    },
                    verification_receipt_ids=[],
                )
                continue

            cert_mode = "empirical_transport_only" if is_synced_proxy else "independent_commutativity"
            eff_comm_bound = max_trans_rmse if is_synced_proxy else max_comm_rmse
            rec_ev = win_th.verification_receipts.record(
                "wormhole_edge_reverified",
                evidence_id=evidence_id,
                wormhole_id=wid,
                source_node_id=s_nd.node_id,
                source_node_version=s_nd.version,
                target_node_id=t_nd.node_id,
                target_node_version=t_nd.version,
                witness_evidence_ids=witness_eids,
                certification_mode=cert_mode,
                empirical_transport_error=round(max_trans_rmse, 8),
            )
            new_struct_map = {
                k_s: v_s
                for k_s, v_s in deepcopy(live_edge.structure_mapping).items()
                if k_s not in {"stale_rebound_unverified", "role_binding_incompatible"}
            }
            if live_edge.composed_from_ids:
                new_struct_map["component_digests"] = {
                    cid: win_th.wormholes[cid].semantic_digest()
                    for cid in live_edge.composed_from_ids
                }
            new_pres = {
                **deepcopy(live_edge.preservation_contract),
                "guarantees_valid": True,
                "requires_verification_receipt": True,
                "hop_error_budget": float(max_trans_rmse),
                "commutativity_error_bound": float(eff_comm_bound),
                "empirical_transport_error": float(max_trans_rmse),
                "certification_mode": cert_mode,
                "commutativity_certified": bool(not is_synced_proxy),
                "certified_source_version": int(s_nd.version),
                "certified_target_version": int(t_nd.version),
            }
            try:
                win_th.register_wormhole(
                    replace(
                        live_edge,
                        source_node_version=s_nd.version,
                        target_node_version=t_nd.version,
                        structure_mapping=new_struct_map,
                        preservation_contract=new_pres,
                        epistemic_status="validated",
                        source_evidence_ids=list(dict.fromkeys([*live_edge.source_evidence_ids, *witness_eids])),
                        verification_receipt_ids=[str(rec_ev)],
                        version=live_edge.version + 1,
                    ),
                    sync_forest=True,
                    sync_peer_lists=False,
                )
            except (KeyError, ValueError, TypeError):
                win_th.wormholes[wid] = replace(
                    live_edge,
                    preservation_contract={
                        **deepcopy(live_edge.preservation_contract),
                        "guarantees_valid": False,
                        "requires_verification_receipt": True,
                    },
                    verification_receipt_ids=[],
                )
        win_th._cascade_wormhole_dependencies()

    def _finalize_step_decision_transitions(
        self,
        *,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        post_intake_sha: str,
        post_query_pre_state_sha: str,
        query_opportunity: dict[str, Any],
        unwrapped_decisions: list[dict[str, Any]],
        post_query_gate: dict[str, Any] | None,
        post_query_receipt_idx: int,
        pre_query_candidate_ids: list[str],
        pre_query_elapsed_ms: float,
        pre_concepts: dict[str, int],
        pre_receipt_idx: int,
        evaluated: list[CandidateProposal],
        reported_action: str,
        eff_op_out: str,
        primary_node_id: str,
        query_obs: WorldObservation | None,
        active_query_attempts: int,
        active_queries_issued: int,
        pre_query_remaining_budget: int,
        pre_disagreement_val: float,
        post_disagreement_val: float,
        elapsed_ms: float,
    ) -> list[dict[str, Any]]:
        """Assemble post-intake 37-D `decision_transitions` records for U3 / policy-guided runs (`P1-05`)."""
        m12_wrapper = getattr(self, "_m12_policy_wrapper_ref", None)
        u3_active = bool(
            (m12_wrapper is not None and getattr(m12_wrapper, "_pending_step_decision", None) is not None)
            or self.u4_empowered_mode
            or theory.generation_index > 0
            or bool(theory.lineage_id)
        )
        if not u3_active:
            return []

        decisions: list[dict[str, Any]] = []
        if m12_wrapper is not None:
            raw_pend = getattr(m12_wrapper, "_pending_step_decision", None)
            records = getattr(m12_wrapper, "_pending_step_decisions", ()) or [raw_pend]
            decisions = [rec for rec in records if isinstance(rec, dict) and rec.get("evidence_id") == obs.evidence_id]
            m12_wrapper._pending_step_decisions = []
            m12_wrapper._pending_step_decision = None

        final_obl = theory.obligations.get(obs.evidence_id)
        exec_c_vers = dict(final_obl.bound_concept_versions) if final_obl is not None else {}
        post_concepts = {cid: c.version for cid, c in theory.active_concept_index().items()}
        minted_c_vers = {
            cid: int(ver)
            for cid, ver in sorted(post_concepts.items())
            if cid not in pre_concepts or int(ver) > int(pre_concepts[cid])
        }
        scale_s_o = max(float(obs.tolerance), 1e-6)
        passed = bool(final_obl is not None and _observation_passed(final_obl))
        final_rmse = float(final_obl.residual_rmse) if final_obl is not None and math.isfinite(final_obl.residual_rmse) else None
        fallback_meta = (
            "ExploreStructure"
            if eff_op_out in {"InventOperator", "ConceptLift", "RetrospectiveRelift", "ConceptCompose", "Generalize", "Unify"}
            else "VerifyOrReuse"
        )
        final_sha = theory.theory_sha256()
        receipt_events = theory.verification_receipts.events
        if not decisions:
            decisions = list(unwrapped_decisions) or [{}]
            if self.u4_empowered_mode or not active_queries_issued:
                decisions[0]["budget_before"] = {"remaining_active_queries": pre_query_remaining_budget}
            if active_queries_issued and len(decisions) == 1:
                decisions.append({})
        if active_query_attempts and not active_queries_issued:
            # Without new evidence the engine executes a previously evaluated candidate.
            # Its public features are unchanged and the failed reservation consumed budget.
            first = decisions[0]
            decisions.append({
                **first,
                "budget_before": {
                    **first.get("budget_before", {}),
                    "remaining_active_queries": self.remaining_active_query_budget(theory, obs),
                },
                "selected_meta_action": fallback_meta,
                "policy_selected_meta_action": None,
                **({
                    "policy_selected_action": None,
                    "authorized_action": "Reuse" if eff_op_out in {"Reuse", "NoChange"} else "ExploreStructure",
                    "override_reason": "commit_after_failed_query",
                    "zero_call_gate": first.get("zero_call_gate"),
                    "external_proposer_called": False,
                } if self.u4_empowered_mode else {}),
            })
            decisions[-1].pop("telemetry_index", None)
        transitions = []
        for phase_index, pending in enumerate(decisions):
            post_query = phase_index > 0
            attempts = active_query_attempts if not post_query else 0
            acquired = bool(active_queries_issued and not post_query)
            failed_query = bool(attempts and not acquired)
            phase = "post_query" if post_query else "pre_query"
            start = post_query_receipt_idx if post_query else pre_receipt_idx
            end = post_query_receipt_idx if attempts else len(receipt_events)
            events = receipt_events[start:end]
            duration_ms = elapsed_ms
            selected_target = str(primary_node_id)
            if attempts:
                duration_ms = pre_query_elapsed_ms
                selected_target = str(query_obs.evidence_id) if query_obs is not None else obs.domain
            elif post_query:
                duration_ms -= pre_query_elapsed_ms
            policy_selected = pending.get("policy_selected_meta_action", pending.get("selected_meta_action", fallback_meta))
            outcome_status = "validated" if passed else "unresolved"
            if failed_query:
                outcome_status = "query_failed"
            routing = {}
            if self.u4_empowered_mode:
                if attempts:
                    executed_action = "AcquireObservation"
                elif post_query and eff_op_out in {"NoChange", "Reuse"}:
                    executed_action = eff_op_out
                elif pending.get("external_proposer_called") or (not attempts and eff_op_out not in {"Reuse", "NoChange"}):
                    executed_action = "ExploreStructure"
                elif primary_node_id and not attempts:
                    executed_action = "Reuse"
                elif any(e["kind"] == "candidate_eval" and e["details"]["action"] not in {"Reuse", "NoChange"} for e in events):
                    executed_action = "ExploreStructure"
                else:
                    executed_action = "NoChange"
                routing = {key: deepcopy(pending.get(key)) for key in (
                    "policy_selected_action", "authorized_action", "override_reason", "zero_call_gate", "eligible_meta_actions",
                )}
                if post_query and post_query_gate is not None:
                    routing["zero_call_gate"] = post_query_gate
                routing["executed_action"] = executed_action
                routing["post_theory_sha256"] = post_query_pre_state_sha if attempts else final_sha
                if "telemetry_index" in pending:
                    m12_wrapper.telemetry_log[pending["telemetry_index"]]["executed_action"] = executed_action
            transitions.append({
                **routing,
                "decision_id": f"dec:{obs.evidence_id}:{int(obs.step_index)}" + (":post_query" if post_query else ""),
                "decision_phase": phase,
                "presearch_intent": policy_selected,
                "query_authorized": False,
                "query_attempted": False,
                "query_rejection_reason": None,
                "post_disagreement_meta_action": None,
                **(query_opportunity if not post_query else {}),
                "step_index": int(obs.step_index),
                "evidence_id": str(obs.evidence_id),
                "domain": str(obs.domain),
                "pre_state_digest": post_query_pre_state_sha if post_query else post_intake_sha,
                "policy_digest": str(pending.get("policy_digest", "")),
                "executed_feature_vector": list(pending.get("executed_feature_vector", ())),
                "eligible_actions": list(pending.get("eligible_meta_actions") or pending.get("eligible_actions", sorted(self.allowed_actions))),
                "policy_selected_meta_action": policy_selected,
                "selected_meta_action": "AcquireObservation" if attempts else pending.get("selected_meta_action", fallback_meta),
                "selected_action": "AcquireObservation" if attempts else str(eff_op_out or reported_action),
                "reported_action": str(reported_action),
                "selected_target": selected_target,
                "budget_before": deepcopy(pending.get("budget_before") or {
                    "remaining_active_queries": self.remaining_active_query_budget(theory, obs),
                }),
                "actual_action_cost": {
                    "explain_obligation_calls": sum(e.get("kind") == "explain_obligation" for e in events),
                    "candidate_eval_calls": sum(e.get("kind") == "candidate_eval" for e in events),
                    "active_query_attempts": attempts,
                    "active_queries_issued": int(acquired),
                    "elapsed_ms": round(float(duration_ms), 4),
                },
                "acquired_evidence_ids": (
                    [str(query_obs.evidence_id)] if (acquired and query_obs is not None) else []
                ),
                "generated_candidate_ids": pre_query_candidate_ids if attempts else [str(p.primary_node_id) for p in evaluated],
                "executed_concept_versions": {} if attempts else exec_c_vers,
                "minted_concept_versions": {} if attempts else minted_c_vers,
                "accepted_structure_changes": not attempts and eff_op_out not in {"Reuse", "NoChange"},
                "post_state_digest": post_query_pre_state_sha if attempts else final_sha,
                "outcome_status": outcome_status,
                **({"query_helpful": False} if failed_query else {}),
                "final_rmse": None if failed_query else final_rmse,
                "tolerance": float(obs.tolerance),
                "pre_disagreement": round(float(pre_disagreement_val), 6),
                "normalized_pre_disagreement": round(float(pre_disagreement_val) / scale_s_o, 6),
                "post_disagreement": round(float(post_disagreement_val), 6),
            })
        return transitions

    def _revise_in_transaction(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        tx: RevisionTransaction,
        t_start: float,
        *,
        pre_sha: str = "",
        pre_count: int = 0,
    ) -> M11StepReport:
        m12_wrapper = getattr(self, "_m12_policy_wrapper_ref", None)
        if m12_wrapper is not None:
            m12_wrapper._pending_step_decisions = []
            m12_wrapper._pending_step_decision = None
        pre_receipt_idx = len(theory.verification_receipts.events)
        pre_concepts_map = {cid: c.version for cid, c in theory.active_concept_index().items()}
        d_view = self._build_decision_view_after_intake(
            theory, obs, pre_sha or theory.theory_sha256(), pre_count
        )
        post_intake_sha = theory.theory_sha256()
        init_obl = d_view.initial_obligation
        initial_rmse = d_view.initial_rmse
        diagnosis = d_view.diagnosis
        pre_blanket = d_view.blanket

        unwrapped_decisions: list[dict[str, Any]] = []
        post_query_gate = None

        def collect_and_evaluate(remaining_cap: int | None = None) -> list[CandidateProposal]:
            kwargs = {"remaining_cap": remaining_cap} if remaining_cap is not None else {}
            candidates = self._collect_all_proposals(theory, obs, diagnosis, pre_blanket, initial_rmse, **kwargs) if obs.x_rows else []
            evaluated = [self.evaluate_candidate(theory, obs, p, diagnosis=diagnosis) for p in candidates]
            if self.u4_empowered_mode and self.u4_zero_call_closure_enabled and (m12_wrapper is None or not obs.x_rows):
                gate = self.evaluate_zero_call_closure_gate(evaluated, theory, obs)
                defer_for_aq = (
                    not gate["passed"]
                    and self._u4_is_identifiability_deficient(theory, obs)
                    and "AcquireObservation" in self.allowed_actions
                    and self.active_query_oracle is not None
                    and self.remaining_active_query_budget(theory, obs) > 0
                    and not any(rec.get("evidence_id") == obs.evidence_id for rec in theory.active_query_ledger.values())
                )
                explore = not gate["passed"] and not defer_for_aq and self.external_proposer is not None and bool(obs.x_rows)
                unwrapped_decisions.append({
                    "zero_call_gate": gate, "external_proposer_called": explore,
                    "authorized_action": "Reuse" if gate["passed"] else ("AcquireObservation" if defer_for_aq else "ExploreStructure"),
                })
                if explore:
                    external = self._propose_from_external_hook(theory, obs, diagnosis, pre_blanket, initial_rmse)
                    if self.concept_evolution_enabled and self.retrospective_relifting_enabled and external:
                        external.extend(self._propose_retrospective_relifting(theory, obs, pre_blanket, external, initial_rmse))
                    evaluated.extend(self.evaluate_candidate(theory, obs, p, diagnosis=diagnosis) for p in external)
            return evaluated

        evaluated = collect_and_evaluate()
        valid = [proposal for proposal in evaluated if proposal.gate_passed]
        pre_query_tie = self._tied_candidate_pair(valid, obs)
        previous_winner = min(valid, key=self._winner_key) if valid else None
        existing_query = theory.obligations.get(f"{obs.evidence_id}_active_query")
        query_obs = existing_query.observation if existing_query is not None else None
        active_queries_issued = 0
        active_query_attempts = 0
        pre_query_remaining_budget = self.remaining_active_query_budget(theory, obs)
        post_query_pre_state_sha = ""
        post_query_receipt_idx = pre_receipt_idx
        survival_truncated = False
        pre_query_candidate_ids: list[str] = []
        pre_query_elapsed_ms = 0.0
        pre_disagreement_val = 0.0
        post_disagreement_val = 0.0
        probe_pool_used: np.ndarray | None = None
        query_opportunity: dict[str, Any] = {
            "discriminating_query_available": False,
            "query_rejection_reason": "budget_exhausted" if pre_query_remaining_budget <= 0 else "no_query_opportunity",
        }
        if query_obs is None:
            pre_aq_ledger_len = len(theory.active_query_ledger)
            query_bundle = self._maybe_disambiguate_tied_candidates(
                theory, obs, valid, diagnosis=diagnosis, blanket=pre_blanket,
                candidate_evals=len(evaluated), opportunity=query_opportunity,
            )
            pre_disagreement_val = float(query_opportunity.pop("pre_disagreement", 0.0))
            if query_bundle is not None:
                query_obs, _, pre_disagreement_val, probe_pool_used, q_c1, q_c2 = query_bundle
                pre_query_tie = (q_c1, q_c2) if (q_c1 is not None and q_c2 is not None) else None
                theory.append_observation(query_obs)
                active_queries_issued = 1
            active_query_attempts = max(active_queries_issued, len(theory.active_query_ledger) - pre_aq_ledger_len)
            if active_query_attempts:
                post_query_pre_state_sha = theory.theory_sha256()
                post_query_receipt_idx = len(theory.verification_receipts.events)
                pre_query_candidate_ids = [str(p.primary_node_id) for p in evaluated]
                pre_query_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            if active_queries_issued:
                pre_valid_u4 = list(valid) if self.u4_empowered_mode else []
                reused_post_aq: list[CandidateProposal] = []
                remaining_cap = (max(0, m12_wrapper.max_candidate_evals_per_step - len(evaluated))
                                 if self.u4_empowered_mode and m12_wrapper is not None else None)
                if self.u4_empowered_mode and query_obs is not None:
                    post_fast_cands: list[CandidateProposal] = list(pre_valid_u4)
                    if self.concept_instantiation_enabled:
                        post_fast_cands.extend(self._propose_concept_instantiate(theory, obs, initial_rmse))
                    for p_fast in sorted(post_fast_cands, key=self._winner_key):
                        if remaining_cap == 0:
                            survival_truncated = True
                            break
                        if remaining_cap is not None:
                            remaining_cap -= 1
                        ev_f = self.evaluate_candidate(theory, obs, p_fast, diagnosis=diagnosis)
                        if ev_f.gate_passed and query_obs.evidence_id in ev_f.verification_results and _observation_passed(ev_f.verification_results[query_obs.evidence_id]):
                            reused_post_aq.append(ev_f)
                if reused_post_aq:
                    evaluated = reused_post_aq
                    if m12_wrapper is not None:
                        m12_wrapper.record_post_query_verification(theory, obs, diagnosis, pre_blanket, evaluated)
                else:
                    for proposed in valid:
                        theory.verification_receipts.record(
                            "rejected_candidate_work", evidence_id=obs.evidence_id,
                            candidate_id=proposed.primary_node_id, stage="superseded_after_query",
                        )
                    evaluated = collect_and_evaluate(remaining_cap)
            elif active_query_attempts and not valid and self.u4_empowered_mode and self.external_proposer is not None:
                # If a pre-LLM active query failed (e.g. oracle exception), fall back cleanly to external proposal.
                remaining_cap = (max(0, m12_wrapper.max_candidate_evals_per_step - len(evaluated))
                                 if m12_wrapper is not None else None)
                evaluated = collect_and_evaluate(remaining_cap)

        if query_obs is not None:
            checked = []
            for proposal in evaluated:
                if not proposal.gate_passed:
                    continue
                query_check = proposal.verification_results[query_obs.evidence_id]
                if _observation_passed(query_check):
                    checked.append(proposal)
                else:
                    theory.verification_receipts.record(
                        "rejected_candidate_work", evidence_id=query_obs.evidence_id,
                        candidate_id=proposal.primary_node_id, stage="active_query_verification",
                    )
            evaluated = checked
        valid = [proposal for proposal in evaluated if proposal.gate_passed]
        if active_queries_issued and self.u4_empowered_mode and self.u4_zero_call_closure_enabled:
            # A discriminating measurement can resolve the first gate's uncertainty. Recheck
            # it on the actual measured support and independently validated survivors.
            assert query_obs is not None
            combined = replace(obs, x_rows=(*obs.x_rows, *query_obs.x_rows),
                               y_values=(*obs.y_values, *query_obs.y_values))
            survivors = [replace(p, new_rmse=max(p.new_rmse, p.verification_results[query_obs.evidence_id].residual_rmse))
                         for p in valid]
            post_query_gate = self.evaluate_zero_call_closure_gate(survivors, theory, combined)
            if survival_truncated:
                post_query_gate.update(passed=False, unambiguous_fast_path=False, g_uncertainty=False,
                                       reason="post_query_candidate_budget_exhausted")
        if active_queries_issued and probe_pool_used is not None and len(valid) >= 2:
            post_pairs = self._underdetermined_competitors(valid, obs)
            for p1, p2 in post_pairs:
                m_dis, _, _, _, _ = self._pair_probe_disagreement(obs, probe_pool_used, p1, p2)
                if m_dis > post_disagreement_val:
                    post_disagreement_val = m_dis
        query_changed_winner = False
        incumbent_confirmed_alt_refuted = False

        candidate_scores: dict[str, float] = {}
        for p in evaluated:
            if p.gate_passed:
                prev = candidate_scores.get(p.action)
                if prev is None or p.objective_score < prev:
                    candidate_scores[p.action] = round(p.objective_score, 6)

        if not valid:
            tx.rollback()
            theory.obligations[obs.evidence_id] = init_obl
            reverified_cnt = 1
            if query_obs is not None:
                theory.explain_obligation(query_obs, update_ledger=True)
                reverified_cnt += 1
            tx.commit()
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            nochange_transitions = self._finalize_step_decision_transitions(
                theory=theory,
                obs=obs,
                post_intake_sha=post_intake_sha,
                post_query_pre_state_sha=post_query_pre_state_sha,
                query_opportunity=query_opportunity,
                unwrapped_decisions=unwrapped_decisions, post_query_gate=post_query_gate,
                post_query_receipt_idx=post_query_receipt_idx,
                pre_query_candidate_ids=pre_query_candidate_ids,
                pre_query_elapsed_ms=pre_query_elapsed_ms,
                pre_concepts=pre_concepts_map,
                pre_receipt_idx=pre_receipt_idx,
                evaluated=evaluated,
                reported_action="NoChange",
                eff_op_out="NoChange",
                primary_node_id="",
                query_obs=query_obs,
                active_query_attempts=active_query_attempts,
                active_queries_issued=active_queries_issued,
                pre_query_remaining_budget=pre_query_remaining_budget,
                pre_disagreement_val=pre_disagreement_val,
                post_disagreement_val=post_disagreement_val,
                elapsed_ms=elapsed_ms,
            )
            return M11StepReport(
                step_index=obs.step_index,
                evidence_id=obs.evidence_id,
                domain=obs.domain,
                initial_rmse=initial_rmse,
                final_rmse=init_obl.residual_rmse,
                chosen_action="NoChange",
                candidate_scores=candidate_scores,
                blanket_reverified_count=reverified_cnt,
                blanket_reused_cert_count=0,
                total_obligations=len(theory.obligations),
                active_node_count=theory.active_node_count(),
                total_mdl_bits=theory.total_mdl_bits(),
                historical_retention_rate=theory.historical_retention_rate(),
                contradiction_resolved=_observation_passed(init_obl),
                certificate=None,
                active_queries_issued=active_queries_issued,
                elapsed_ms=elapsed_ms,
                active_query_triggered=bool(active_queries_issued > 0),
                winner_changed=False,
                queries_used=active_queries_issued,
                pre_disagreement=round(pre_disagreement_val, 6),
                post_disagreement=round(post_disagreement_val, 6),
                incumbent_confirmed_alternative_refuted=False,
                requested_operation="NoChange",
                effective_operation="NoChange",
                decision_transitions=nochange_transitions,
            )

        winner = min(valid, key=self._winner_key)
        if active_queries_issued and query_obs is not None and previous_winner is not None:
            # `P2-01`: `winner_changed` is True ONLY when the winning hypothesis structure genuinely changed!
            query_changed_winner = self._closure_law_key(winner) != self._closure_law_key(previous_winner)
            if not query_changed_winner and pre_query_tie is not None:
                old_winner, old_alternative = pre_query_tie
                winning_check = winner.candidate_theory.explain_obligation(query_obs, update_ledger=False)
                alternative_check = old_alternative.candidate_theory.explain_obligation(query_obs, update_ledger=False)
                incumbent_confirmed_alt_refuted = bool(
                    _observation_passed(winning_check) and not _observation_passed(alternative_check)
                )
        win_th = winner.candidate_theory
        win_blanket = winner.blanket
        assert win_blanket is not None
        retroactively_resolved = [
            eid for eid, checked in winner.reverified_obligations.items()
            if eid != obs.evidence_id and (query_obs is None or eid != query_obs.evidence_id)
            and theory.obligations[eid].epistemic_status in {"unresolved", "refuted"}
            and _observation_passed(checked)
        ]
        for proposal in valid:
            if proposal is not winner:
                theory.verification_receipts.record(
                    "rejected_candidate_work", evidence_id=obs.evidence_id,
                    candidate_id=proposal.primary_node_id, stage="selection",
                )

        # The authoritative ledger supplies every input, including acquired
        # observations. Only exact rechecks replace their verification records.
        win_th.obligations = dict(theory.obligations)
        win_th.obligations.update(winner.reverified_obligations)
        win_th.certificates = list(theory.certificates)
        win_th.revision_history = list(theory.revision_history)
        win_th.theory_version = theory.theory_version
        win_th.active_query_ledger = deepcopy(theory.active_query_ledger)

        # Refresh verified GeneralizedWormholes in topological order via direct independent witness transport (`P0-02` / `P1-06`)
        self._recertify_stale_wormholes_with_independent_witnesses(
            win_th,
            evidence_id=obs.evidence_id,
        )

        # Stage U4 (`U4-A`): tag newly created/revised accepted node with explicit 3-tier epistemic lifecycle
        # (`local_verified`, `transfer_supported`, `active_shared`). Never mutate metadata in place on `Reuse`/`NoChange`
        # so existing node certificates remain strictly immutable across subsequent reuse steps.
        if (
            self.u4_empowered_mode
            and winner.primary_node_id in win_th.nodes
            and (winner.action not in {"Reuse", "NoChange"} or winner.certificate is not None)
        ):
            p_win_nd = win_th.nodes[winner.primary_node_id]
            has_out_validated_wh = any(
                w.source_node_id == p_win_nd.node_id and w.epistemic_status == "validated"
                for w in win_th.wormholes.values()
            )
            if p_win_nd.domain in {"*", "global"} or p_win_nd.layer_role == "concept" or has_out_validated_wh:
                u4_tier = "active_shared"
            elif (
                p_win_nd.metadata.get("bound_wormhole_id")
                or winner.action == "Unify"
                or int(getattr(winner, "donor_support_rows", 0) or 0) >= 2
            ):
                u4_tier = "transfer_supported"
            else:
                u4_tier = "local_verified"
            p_win_nd.metadata["epistemic_tier"] = u4_tier
            p_win_nd.metadata["u4_last_validated_step"] = int(obs.step_index)

        # Record lightweight `candidate` wormholes between newly fitted domain predictor & compatible historical predictors (`U24-G5`)
        if self.retrospective_relifting_enabled and not obs.is_interventional:
            win_dom_active = win_th.active_nodes(obs.domain)
            if len(win_dom_active) == 1 and not win_dom_active[0].metadata.get("bound_wormhole_id"):
                w_cur = win_dom_active[0]
                sv_cur, _ = canonical_node_source_roles(w_cur)
                if 1 <= len(sv_cur) <= 3:
                    for other_nd in win_th.active_nodes():
                        if (
                            other_nd.domain in {obs.domain, "*", "global", "abstract", "concept"}
                            or other_nd.layer_role == "concept"
                            or len(win_th.active_nodes(other_nd.domain)) != 1
                            or other_nd.metadata.get("bound_wormhole_id")
                        ):
                            continue
                        sv_oth, _ = canonical_node_source_roles(other_nd)
                        if not (1 <= len(sv_oth) <= 3):
                            continue
                        if len(sv_oth) <= len(sv_cur):
                            src_cand, sv_src = other_nd, sv_oth
                            tgt_cand, sv_tgt = w_cur, sv_cur
                        else:
                            src_cand, sv_src = w_cur, sv_cur
                            tgt_cand, sv_tgt = other_nd, sv_oth
                        cand_wid = f"wh_cand:{src_cand.node_id}->{tgt_cand.node_id}"
                        rev_wid = f"wh_cand:{tgt_cand.node_id}->{src_cand.node_id}"
                        if cand_wid in win_th.wormholes or rev_wid in win_th.wormholes:
                            continue
                        rmap_cand = {f"__r{i}": sv_tgt[i] for i in range(len(sv_src))}
                        win_th.register_wormhole(
                            GeneralizedWormhole(
                                wormhole_id=cand_wid,
                                version=1,
                                source_node_id=src_cand.node_id,
                                source_node_version=src_cand.version,
                                target_node_id=tgt_cand.node_id,
                                target_node_version=tgt_cand.version,
                                morphism_kind="role_permutation",
                                input_mapping={"role_map": rmap_cand, "scales": {}, "shifts": {}},
                                output_mapping={"scale": 1.0, "shift": 0.0},
                                structure_mapping={"potential_commonality": True, "arity_pair": [len(sv_oth), len(sv_cur)]},
                                permission_tier="bounded_trial",
                                epistemic_status="candidate",
                                source_evidence_ids=[obs.evidence_id],
                            ),
                            sync_forest=False,
                            sync_peer_lists=False,
                        )

        cert_dict: dict[str, Any] | None = None
        if winner.certificate is not None:
            if self.u4_empowered_mode:
                cert = winner.certificate
                bound_nodes = dict(cert.bound_node_digests)
                for nid, node in win_th.nodes.items():
                    bound_nodes[f"candidate:{nid}"] = canonical_json_hash(TheoryNode.from_dict(node.to_dict()).to_dict())
                winner.certificate = replace(
                    cert, verifier_version="m11_v3", bound_node_digests=bound_nodes,
                    candidate_semantic_digest=win_th.node_semantic_digest(cert.candidate_node_id, ignore_backlinks=True),
                    certificate_hash="",
                )
                if not cert.approved or not is_certificate_currently_valid(win_th, winner.certificate):
                    raise ValueError("Winner certificate failed final commit validation")
            winner.certificate = replace(
                winner.certificate,
                certificate_id=self._next_node_id(theory, f"cert:{winner.action}:{winner.primary_node_id}"),
                certificate_hash="",
            )
            win_th.certificates.append(winner.certificate)
            cert_dict = {
                "certificate_id": winner.certificate.certificate_id,
                "action": winner.certificate.action,
                "resolved_with_action": winner.action,
                "candidate_node_id": winner.certificate.candidate_node_id,
                "relation_types": list(winner.certificate.relation_types),
                "mdl_compression_delta": winner.certificate.mdl_compression_delta,
                "limiting_case_reduction_fidelity": winner.certificate.limiting_case_reduction_fidelity,
                "retroactive_projection_passed": winner.certificate.retroactive_projection_passed,
                "approved": winner.certificate.approved,
                "certificate_hash": winner.certificate.certificate_hash,
            }
        elif query_changed_winner:
            cert_dict = {"action": "AcquireObservation", "resolved_with_action": winner.action}

        reported_action = "AcquireObservation" if query_changed_winner else winner.action
        # A query can change the winner. Its second decision still executes the winning revision.
        revision_action = winner.action if getattr(m12_wrapper, "_pending_step_decisions", ()) else reported_action
        req_op_out = winner.requested_operation or revision_action
        eff_op_out = winner.effective_operation or revision_action
        if cert_dict is not None and req_op_out != eff_op_out:
            cert_dict["requested_operation"] = req_op_out
            cert_dict["effective_operation"] = eff_op_out
        if winner.action not in {"Reuse", "NoChange"} or active_queries_issued > 0:
            win_th.theory_version = theory.theory_version + 1
            hist_entry: dict[str, Any] = {
                "theory_version": win_th.theory_version,
                "step_index": obs.step_index,
                "evidence_id": obs.evidence_id,
                "domain": obs.domain,
                "diagnosis": diagnosis.conflict_kind,
                "chosen_action": reported_action,
                "structural_action": winner.action,
                "primary_node_id": winner.primary_node_id,
                "objective_score": round(winner.objective_score, 6),
                "active_queries_issued": active_queries_issued,
                "episode_queries_used": self.effective_active_queries_used(win_th),
                "query_changed_winner": query_changed_winner,
                "incumbent_confirmed_alternative_refuted": incumbent_confirmed_alt_refuted,
                "pre_disagreement": round(pre_disagreement_val, 6),
                "post_disagreement": round(post_disagreement_val, 6),
            }
            if req_op_out != eff_op_out:
                hist_entry["requested_operation"] = req_op_out
                hist_entry["effective_operation"] = eff_op_out
            win_th.revision_history.append(hist_entry)

        win_th.next_candidate_seq = theory.next_candidate_seq
        win_th.validate_graph_integrity()
        theory.restore(win_th._snapshot_for_revision())
        for cert in list(theory.certificates):
            if cert.candidate_node_id in theory.obligations[obs.evidence_id].explanation_path:
                self.verify_new_case(theory, cert, obs)

        step_debt: list[dict[str, Any]] = []
        if self.epistemic_scoring_mode == UNIFIED_NLL_MDL_MODE or self.concept_evolution_enabled or self.retrospective_relifting_enabled:
            for eid_d, obl_d in sorted(theory.obligations.items()):
                if obl_d.epistemic_status in {"unresolved", "refuted"}:
                    step_debt.append(
                        {
                            "kind": "explanation_debt",
                            "evidence_id": eid_d,
                            "domain": obl_d.domain,
                            "residual_rmse": round(float(obl_d.residual_rmse), 6) if math.isfinite(obl_d.residual_rmse) else None,
                        }
                    )
            cand_wh_ids = sorted(
                wid_d for wid_d, wh_d in theory.wormholes.items() if wh_d.epistemic_status == "candidate"
            )
            if cand_wh_ids:
                step_debt.append({"kind": "abstraction_debt", "candidate_wormhole_ids": cand_wh_ids})
            if post_disagreement_val >= obs.tolerance:
                step_debt.append(
                    {
                        "kind": "identification_debt",
                        "domain": obs.domain,
                        "post_disagreement": round(float(post_disagreement_val), 6),
                    }
                )
            m12_wrapper = getattr(self, "_m12_policy_wrapper_ref", None)
            if m12_wrapper is not None and getattr(m12_wrapper, "telemetry_log", None):
                last_tel = m12_wrapper.telemetry_log[-1]
                if last_tel.get("evidence_id") == obs.evidence_id and last_tel.get("unvisited_structural_families"):
                    step_debt.append(
                        {
                            "kind": "search_debt",
                            "evidence_id": obs.evidence_id,
                            "unvisited_families": list(last_tel["unvisited_structural_families"]),
                        }
                    )
            if theory.generation_index > 0 or bool(theory.lineage_id) or bool(theory.persistent_epistemic_debt):
                self._sync_persistent_epistemic_debt(theory, step_debt, int(obs.step_index))

        tx.commit()

        final_obl = theory.obligations[obs.evidence_id]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        step_transitions = self._finalize_step_decision_transitions(
            theory=theory,
            obs=obs,
            post_intake_sha=post_intake_sha,
            post_query_pre_state_sha=post_query_pre_state_sha,
            query_opportunity=query_opportunity,
            unwrapped_decisions=unwrapped_decisions, post_query_gate=post_query_gate,
            post_query_receipt_idx=post_query_receipt_idx,
            pre_query_candidate_ids=pre_query_candidate_ids,
            pre_query_elapsed_ms=pre_query_elapsed_ms,
            pre_concepts=pre_concepts_map,
            pre_receipt_idx=pre_receipt_idx,
            evaluated=evaluated,
            reported_action=reported_action,
            eff_op_out=eff_op_out,
            primary_node_id=winner.primary_node_id,
            query_obs=query_obs,
            active_query_attempts=active_query_attempts,
            active_queries_issued=active_queries_issued,
            pre_query_remaining_budget=pre_query_remaining_budget,
            pre_disagreement_val=pre_disagreement_val,
            post_disagreement_val=post_disagreement_val,
            elapsed_ms=elapsed_ms,
        )

        return M11StepReport(
            step_index=obs.step_index,
            evidence_id=obs.evidence_id,
            domain=obs.domain,
            initial_rmse=initial_rmse,
            final_rmse=final_obl.residual_rmse,
            chosen_action=reported_action,
            candidate_scores=candidate_scores,
            blanket_reverified_count=len(winner.reverified_obligations),
            blanket_reused_cert_count=len(win_blanket.obligations_certificate_reused),
            total_obligations=len(theory.obligations),
            active_node_count=theory.active_node_count(),
            total_mdl_bits=theory.total_mdl_bits(),
            historical_retention_rate=theory.historical_retention_rate(),
            contradiction_resolved=_observation_passed(final_obl),
            certificate=cert_dict,
            active_queries_issued=active_queries_issued,
            elapsed_ms=elapsed_ms,
            query_changed_winner=query_changed_winner,
            retroactively_resolved_ids=retroactively_resolved,
            active_query_triggered=bool(active_queries_issued > 0),
            winner_changed=query_changed_winner,
            queries_used=active_queries_issued,
            pre_disagreement=round(pre_disagreement_val, 6),
            post_disagreement=round(post_disagreement_val, 6),
            incumbent_confirmed_alternative_refuted=incumbent_confirmed_alt_refuted,
            epistemic_debt=step_debt,
            requested_operation=req_op_out,
            effective_operation=eff_op_out,
            decision_transitions=step_transitions,
        )

    @staticmethod
    def _sync_persistent_epistemic_debt(
        theory: GlobalTheoryState,
        step_debt: list[dict[str, Any]],
        step_index: int,
    ) -> None:
        """Synchronize persistent `theory.persistent_epistemic_debt` across steps (`G4`/`G5`)."""
        by_id: dict[str, dict[str, Any]] = {
            str(d.get("debt_id", f"debt_{i}")): deepcopy(d)
            for i, d in enumerate(theory.persistent_epistemic_debt)
            if isinstance(d, dict)
        }
        # Close explanation debts whose obligations are now validated
        for did, d_rec in by_id.items():
            if d_rec.get("status") != "open":
                continue
            kind = str(d_rec.get("kind", ""))
            if kind == "explanation_debt":
                refs = [str(x) for x in (d_rec.get("evidence_refs") or ([d_rec["evidence_id"]] if d_rec.get("evidence_id") else ()))]
                if refs and all(
                    eid in theory.obligations and theory.obligations[eid].is_currently_validated
                    for eid in refs
                ):
                    d_rec["status"] = "resolved"
                    d_rec["resolved_at_step"] = step_index
            elif kind == "abstraction_debt":
                wh_refs = [str(x) for x in (d_rec.get("candidate_wormhole_ids") or ())]
                if wh_refs and all(
                    wid not in theory.wormholes or theory.wormholes[wid].epistemic_status != "candidate"
                    for wid in wh_refs
                ):
                    d_rec["status"] = "resolved"
                    d_rec["resolved_at_step"] = step_index

        for s_d in step_debt:
            kind = str(s_d.get("kind", "explanation_debt"))
            if kind == "explanation_debt":
                eid = str(s_d.get("evidence_id", ""))
                dom = str(s_d.get("domain", ""))
                did = f"debt:{dom}:{eid}"
                entry = by_id.get(did, {"debt_id": did, "kind": kind, "domain": dom, "evidence_refs": [eid]})
                entry["residual_rmse"] = s_d.get("residual_rmse")
                entry["status"] = "open"
                by_id[did] = entry
            elif kind == "abstraction_debt":
                c_wids = list(s_d.get("candidate_wormhole_ids") or ())
                did = f"debt:abstraction:{canonical_json_hash(c_wids, length=12)}"
                by_id[did] = {
                    "debt_id": did,
                    "kind": "abstraction_debt",
                    "candidate_wormhole_ids": c_wids,
                    "status": "open",
                }
            elif kind == "identification_debt":
                dom = str(s_d.get("domain", ""))
                did = f"debt:identification:{dom}"
                by_id[did] = {
                    "debt_id": did,
                    "kind": "identification_debt",
                    "domain": dom,
                    "post_disagreement": s_d.get("post_disagreement"),
                    "status": "open",
                }
            elif kind == "search_debt":
                eid = str(s_d.get("evidence_id", ""))
                did = f"debt:search:{eid}"
                by_id[did] = {
                    "debt_id": did,
                    "kind": "search_debt",
                    "evidence_id": eid,
                    "unvisited_families": list(s_d.get("unvisited_families") or ()),
                    "status": "open",
                }
        theory.persistent_epistemic_debt = [by_id[k] for k in sorted(by_id.keys())]


def select_generation_exploration_targets(
    theory: GlobalTheoryState,
    candidate_tasks: list[dict[str, Any]],
    policy: Any = None,
    *,
    max_targets: int = 1,
) -> list[dict[str, Any]]:
    """Select public exploration tasks guided by `persistent_epistemic_debt`, active concepts, and `policy` (`G5`).

    Strictly enforces zero private/holdout leakage (`ValueError` on forbidden or sealed-holdout keys).
    """
    if not candidate_tasks or max_targets <= 0:
        return []
    open_debts = [
        d for d in (theory.persistent_epistemic_debt or ())
        if isinstance(d, dict) and d.get("status", "open") == "open"
    ]
    debt_domains_exp = {str(d.get("domain", "")) for d in open_debts if d.get("kind") == "explanation_debt"}
    debt_domains_id = {str(d.get("domain", "")) for d in open_debts if d.get("kind") == "identification_debt"}
    has_abs_debt = any(d.get("kind") == "abstraction_debt" for d in open_debts)
    active_c = theory.active_concept_index()
    concept_arities = {len(c.input_roles) for c in active_c.values()}
    abs_bias = float(getattr(policy, "abstraction_priority_bias", 0.0)) if policy is not None else 0.0

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for idx, task in enumerate(candidate_tasks):
        if not isinstance(task, dict):
            raise ValueError("Candidate exploration task must be a dict")
        bad = set(task.keys()) & FORBIDDEN_OBSERVATION_KEYS
        if bad or str(task.get("split", "")).lower() in {"sealed_holdout", "holdout", "terminal_holdout"}:
            raise ValueError(f"Zero-leakage violation in exploration candidate: {sorted(bad) or task.get('split')!r}")
        tid = str(task.get("task_id", f"task_{idx:03d}"))
        dom = str(task.get("domain", ""))
        fnames = tuple(str(x) for x in (task.get("feature_names") or ()))
        n_f = len(fnames)
        score = 0.0
        if dom and dom in debt_domains_exp:
            score += 2.0
        if dom and dom in debt_domains_id:
            score += 1.75
        if n_f in concept_arities:
            score += 0.75 + max(0.0, abs_bias)
        if any(n_f == k_a + 1 for k_a in concept_arities):
            score += 1.10 + (0.5 if has_abs_debt else 0.0) + max(0.0, abs_bias)
        if dom and dom not in {obl.domain for obl in theory.obligations.values()}:
            score += 0.35
        scored.append((-score, tid, deepcopy(task)))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored[:max_targets]]
