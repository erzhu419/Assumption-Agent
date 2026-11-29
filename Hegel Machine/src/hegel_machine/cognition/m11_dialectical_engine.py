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
from dataclasses import dataclass, field
from itertools import combinations, permutations
import math
import time
from typing import Any, Callable

import numpy as np

from .m6_causal_wormhole_sandbox import (
    partial_corr_xy_given_z,
    verify_retroactive_projection_certificate,
)
from .m11_contracts import (
    ActiveQueryOracleFn,
    ConservativeExtensionCert,
    ExplanationObligation,
    M11_ABLATION_ARMS,
    M11_ACTION_SPACE,
    M11_REQUIRED_PROMOTION_RELATIONS,
    M11StepReport,
    RevisionBlanketResult,
    TheoryNode,
    WorldObservation,
    canonical_json_hash,
)
from .m11_revision_blanket import (
    ConflictDiagnosis,
    ContradictionEngine,
    DynamicRevisionBlanket,
    _obligation_passes_retention,
)
from .m11_theory_state import (
    GlobalTheoryState,
    RevisionTransaction,
    canonicalize_basis_skeleton,
    estimate_node_lipschitz_bound,
    evaluate_basis_matrix,
    evaluate_scope_guard_mask,
    extract_basis_variables,
)


ARM_ALLOWED_ACTIONS: dict[str, tuple[str, ...]] = {
    "FlatArchive": ("NoChange", "Reuse", "LocalRefit"),
    "GrowingTree": ("NoChange", "Reuse", "LocalRefit", "Specialize"),
    "FixedGraph": ("NoChange", "Reuse", "LocalRefit", "AncestorReweight"),
    "WormholeDAG": ("NoChange", "Reuse", "LocalRefit", "AncestorReweight", "Specialize", "Unify", "Merge"),
    "FullHegel": M11_ACTION_SPACE,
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
}

MAX_COMPACT_BASIS_TERMS: int = 5
MAX_COMPACT_NODE_MDL_BITS: float = 16.5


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
    if sample_weights is not None:
        sw = np.sqrt(np.maximum(sample_weights, 1e-12)).reshape(-1, 1)
        a_mat = design * sw
        b_vec = y * sw.ravel()
    else:
        a_mat = design
        b_vec = y
    gram = a_mat.T @ a_mat + ridge * np.eye(p, dtype=float)
    rhs = a_mat.T @ b_vec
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
) -> tuple[list[float], list[float], float]:
    """Fit `basis_terms` across multiple obligations via tolerance-normalized weighted least squares.

    Returns `(weights, per_batch_rmses, max_rmse_to_tol_ratio)`.
    """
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
        if x_b.shape[0] == 0:
            continue
        phi_b = evaluate_basis_matrix(basis_terms, b_obs.feature_names, x_b, feature_role_map=feature_role_map)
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

    rmses: list[float] = []
    ratios: list[float] = []
    for phi_b, y_b, b_obs in zip(design_blocks, y_blocks, batches):
        pred_b = phi_b @ w_vec
        rmse_b = float(np.sqrt(np.mean((y_b - pred_b) ** 2)))
        rmses.append(rmse_b)
        ratios.append(rmse_b / max(float(b_obs.tolerance), 1e-6))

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
    if not batches or not feature_names:
        return []

    x_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in batches if len(b.x_rows) > 0])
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
    b_grid = sorted({1.0, *(round(float(v), 6) for v in np.geomspace(0.02, 20.0, 65))})
    for i in range(d):
        fi = fnames[i]
        xi = x_all[:, i]
        use_abs = float(np.min(xi)) < -1e-6
        best_sat_for_feature: tuple[list[str], list[float], float] | None = None
        for b_val in b_grid:
            b_lit = round(float(b_val), 6)
            denom_expr = f"(1.0 + {b_lit} * abs({fi}))" if use_abs else f"(1.0 + {b_lit} * {fi})"
            sat_term = f"({fi} / {denom_expr})"
            for t_list in ([sat_term], ["1", sat_term]):
                w_fit, _, max_ratio = _fit_basis_across_batches(t_list, batches)
                if best_sat_for_feature is None or max_ratio < best_sat_for_feature[2] - 1e-4:
                    best_sat_for_feature = (t_list, w_fit, max_ratio)
            # Coupled saturation + secondary linear factor if d >= 2
            for j in range(min(d, 3)):
                if j != i:
                    t_coupled = [sat_term, fnames[j]]
                    w_c, _, mr_c = _fit_basis_across_batches(t_coupled, batches)
                    if best_sat_for_feature is None or mr_c < best_sat_for_feature[2] - 0.08:
                        best_sat_for_feature = (t_coupled, w_c, mr_c)
        if best_sat_for_feature is not None:
            scored.append(best_sat_for_feature)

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


def build_conservative_extension_certificate(
    *,
    action: str,
    prior_theory: GlobalTheoryState,
    candidate_theory: GlobalTheoryState,
    candidate_node: TheoryNode,
    parent_nodes: list[TheoryNode],
    domain_obligations: list[ExplanationObligation],
    new_obs: WorldObservation,
    initial_new_rmse: float,
    final_new_rmse: float,
    retroactive_projection_passed: bool | None = None,
) -> ConservativeExtensionCert:
    """Compute live, zero-fixture `ConservativeExtensionCert` across all 6 promotion relations."""
    cert_id = f"cert:{action}:{candidate_node.node_id}:v{candidate_node.version}"

    # Anti-bloat structural complexity check (blocks 10-term polynomial memorization!)
    if len(candidate_node.basis_terms) > MAX_COMPACT_BASIS_TERMS or candidate_node.mdl_bits() > MAX_COMPACT_NODE_MDL_BITS:
        return ConservativeExtensionCert(
            certificate_id=cert_id,
            action=action,
            candidate_node_id=candidate_node.node_id,
            parent_node_ids=[p.node_id for p in parent_nodes],
            old_success_preservation=0.0,
            residual_explanation_gain=0.0,
            limiting_case_reduction_fidelity=0.0,
            mdl_compression_delta=candidate_theory.total_mdl_bits() - prior_theory.total_mdl_bits(),
            novel_prediction_readiness=0.0,
            max_historical_regression=float("inf"),
            relation_types=[],
            retroactive_projection_passed=retroactive_projection_passed,
            approved=False,
            reason=f"mdl_bloat_rejected:terms={len(candidate_node.basis_terms)},mdl={candidate_node.mdl_bits():.2f}",
        )

    # 1. Old success preservation & max historical regression
    validated_hist = [
        obl
        for obl in domain_obligations
        if obl.evidence_id != new_obs.evidence_id and obl.epistemic_status in {"explained", "reinterpreted"}
    ]
    preserved_count = 0
    max_reg = 0.0
    for obl in validated_hist:
        ev = candidate_theory.explain_obligation(obl, update_ledger=False)
        if ev.residual_rmse <= obl.tolerance + 1e-12:
            preserved_count += 1
        excess = max(0.0, (ev.residual_rmse - obl.tolerance) / max(obl.tolerance, 1e-6))
        max_reg = max(max_reg, excess)
    old_preservation = 1.0 if not validated_hist else float(preserved_count) / float(len(validated_hist))

    # 2. Residual explanation gain on `new_obs`
    denom_init = max(initial_new_rmse, new_obs.tolerance, 1e-6)
    res_gain = max(0.0, 1.0 - final_new_rmse / denom_init) if math.isfinite(initial_new_rmse) else (
        1.0 if final_new_rmse <= new_obs.tolerance else 0.0
    )

    # 3. Limiting-case reduction fidelity (`REDUCES_TO_UNDER_SCOPE`)
    reduction_scores: list[float] = []
    for p_nd in parent_nodes:
        p_obls = [
            obl
            for obl in validated_hist
            if p_nd.node_id in obl.explanation_path and not obl.observation.is_interventional
        ]
        if not p_obls:
            continue
        for obl in p_obls:
            x_o = np.asarray(obl.observation.x_rows, dtype=float)
            if x_o.shape[0] == 0:
                continue
            y_old_branch = prior_theory.evaluate_single_node(
                p_nd,
                obl.domain,
                obl.observation.feature_names,
                x_o,
                is_interventional=obl.observation.is_interventional,
                intervened_var=obl.observation.intervened_var,
            )
            y_new_unified, _, _ = candidate_theory.predict_observation(obl.observation)
            diff_rmse = float(np.sqrt(np.mean((y_new_unified - y_old_branch) ** 2)))
            fid = max(0.0, 1.0 - diff_rmse / max(2.5 * obl.tolerance, 1e-6))
            reduction_scores.append(fid)

    if action == "Reground" and retroactive_projection_passed is True:
        limiting_fidelity = max(0.85, float(np.mean(reduction_scores)) if reduction_scores else 0.90)
    elif reduction_scores:
        limiting_fidelity = float(np.mean(reduction_scores))
    else:
        limiting_fidelity = 1.0 if old_preservation >= 1.0 else 0.0

    # 4. MDL compression delta
    mdl_delta = candidate_theory.total_mdl_bits() - prior_theory.total_mdl_bits()

    # 5. Novel prediction readiness (interpolation boundedness across convex hull of same-domain features)
    same_domain_hist = [
        obl
        for obl in validated_hist
        if obl.domain == new_obs.domain
        and obl.observation.feature_names == new_obs.feature_names
        and obl.observation.x_rows
    ]
    all_x_blocks = [np.asarray(obl.observation.x_rows, dtype=float) for obl in same_domain_hist]
    if new_obs.x_rows:
        all_x_blocks.append(np.asarray(new_obs.x_rows, dtype=float))
    novel_readiness = 0.85
    if all_x_blocks:
        x_cat = np.vstack(all_x_blocks)
        y_cat = np.concatenate(
            [np.asarray(obl.observation.y_values, dtype=float) for obl in same_domain_hist]
            + ([np.asarray(new_obs.y_values, dtype=float)] if new_obs.x_rows else [])
        )
        lo = np.min(x_cat, axis=0)
        hi = np.max(x_cat, axis=0)
        grid_alphas = np.linspace(0.1, 0.9, 12)[:, None]
        x_mid_grid = lo[None, :] + grid_alphas * (hi - lo)[None, :]
        y_grid_pred, _, _ = candidate_theory.predict_rows(
            new_obs.domain,
            new_obs.feature_names,
            x_mid_grid,
            is_interventional=new_obs.is_interventional,
            intervened_var=new_obs.intervened_var,
        )
        y_span = max(float(np.max(np.abs(y_cat))) * 4.0 + 10.0, 1.0)
        if np.all(np.isfinite(y_grid_pred)) and float(np.max(np.abs(y_grid_pred))) <= y_span:
            novel_readiness = 0.92
        else:
            novel_readiness = 0.15

    relations: list[str] = []
    if old_preservation >= 1.0 - 1e-9 and max_reg <= 1e-9:
        relations.append("PRESERVES_SUCCESS_CASES")
    if final_new_rmse <= new_obs.tolerance + 1e-12 and res_gain > 0.0:
        relations.append("EXPLAINS_RESIDUAL")
    if limiting_fidelity >= 0.60:
        relations.append("REDUCES_TO_UNDER_SCOPE")
    if parent_nodes or len(validated_hist) >= 1 or action in {"Generalize", "Unify", "Reground", "Collapse"}:
        relations.append("GENERALIZES")
        relations.append("MODIFIES_BOUNDARY_OF")
    if novel_readiness >= 0.50:
        relations.append("PREDICTS_NEW_CASE")

    retro_ok = (retroactive_projection_passed is not False)
    approved = (
        set(relations) == set(M11_REQUIRED_PROMOTION_RELATIONS)
        and retro_ok
        and final_new_rmse <= new_obs.tolerance + 1e-12
    )
    reason = "approved_conservative_extension" if approved else f"missing_relations_or_gate:{sorted(set(M11_REQUIRED_PROMOTION_RELATIONS) - set(relations))}"

    return ConservativeExtensionCert(
        certificate_id=cert_id,
        action=action,
        candidate_node_id=candidate_node.node_id,
        parent_node_ids=[p.node_id for p in parent_nodes],
        old_success_preservation=round(old_preservation, 6),
        residual_explanation_gain=round(res_gain, 6),
        limiting_case_reduction_fidelity=round(limiting_fidelity, 6),
        mdl_compression_delta=round(mdl_delta, 6),
        novel_prediction_readiness=round(novel_readiness, 6),
        max_historical_regression=round(max_reg, 6),
        relation_types=relations,
        retroactive_projection_passed=retroactive_projection_passed,
        approved=approved,
        reason=reason,
    )


# ============================================================================
# Unified Dialectical Revision Engine
# ============================================================================


class DialecticalRevisionEngine:
    """Authoritative M11 Dialectical Theory Evolution Engine supporting all 5 ablation arms."""

    def __init__(
        self,
        arm: str = "FullHegel",
        lambda_mdl: float = 0.03,
        mu_cost: float = 0.005,
        use_blanket: bool = True,
        active_query_oracle: ActiveQueryOracleFn | None = None,
        external_proposer: Callable[..., list[Any]] | None = None,
        tie_margin: float = 0.045,
    ) -> None:
        if arm not in M11_ABLATION_ARMS:
            raise ValueError(f"Unknown M11 ablation arm {arm!r}; expected one of {M11_ABLATION_ARMS}")
        self.arm = arm
        self.allowed_actions: frozenset[str] = frozenset(ARM_ALLOWED_ACTIONS[arm])
        self.lambda_mdl = float(lambda_mdl)
        self.mu_cost = float(mu_cost)
        self.use_blanket = bool(use_blanket)
        self.active_query_oracle = active_query_oracle
        self.external_proposer = external_proposer
        self.tie_margin = float(tie_margin)
        self._node_seq: int = 0

    def _next_node_id(self, theory: GlobalTheoryState, prefix: str) -> str:
        self._node_seq += 1
        idx = len(theory.nodes) + self._node_seq
        cand = f"{prefix}_{idx}"
        while cand in theory.nodes:
            self._node_seq += 1
            cand = f"{prefix}_{len(theory.nodes) + self._node_seq}"
        return cand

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
        if initial_rmse <= obs.tolerance + 1e-12 and bool(diagnosis.explanation_path) and "Reuse" in self.allowed_actions:
            cand_th = theory.clone()
            proposals.append(
                CandidateProposal(
                    action="Reuse",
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
        # If linear fit misses within batch, allow local quadratic on batch features only
        _, rmses, _ = _fit_basis_across_batches(terms, [obs])
        if rmses and rmses[0] > obs.tolerance and len(obs.feature_names) >= 1:
            f0 = obs.feature_names[0]
            q_terms = ["1", f0, f"{f0}**2"]
            q_w, q_r, _ = _fit_basis_across_batches(q_terms, [obs])
            if q_r and q_r[0] < rmses[0]:
                terms, weights = q_terms, q_w

        guards: list[dict[str, Any]] = []
        centroid: list[float] = []
        for j, fname in enumerate(obs.feature_names):
            lo = float(np.min(x_arr[:, j])) - 1e-5
            hi = float(np.max(x_arr[:, j])) + 1e-5
            guards.append({"field": fname, "op": ">=", "value": round(lo, 6)})
            guards.append({"field": fname, "op": "<=", "value": round(hi, 6)})
            centroid.append(float(np.mean(x_arr[:, j])))

        nid = self._next_node_id(cand_th, f"flat_{obs.domain}")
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
            terms, weights = _select_initial_linear_basis(obs)
            nid = self._next_node_id(cand_th, f"mid_{obs.domain}")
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
            return [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=nid)]

        # Case 2: Refit weights of active leaf node in `explanation_path` keeping `basis_terms` fixed!
        target_id = explanation_path[-1] if explanation_path else active_dom[0].node_id
        target_nd = cand_th.nodes.get(target_id)
        if target_nd is None or not target_nd.basis_terms:
            return []

        # If `target_nd` is a cross-domain global node (`domain="*"`) serving >=2 domains,
        # fork a domain-local `mid_mechanism` for `obs.domain` so local parameter shift doesn't corrupt peer domains!
        if target_nd.domain in {"*", "global"} and len(target_nd.metadata.get("domain_role_maps") or {}) >= 2:
            dmaps = dict(target_nd.metadata.get("domain_role_maps") or {})
            local_rmap = dict(dmaps.pop(obs.domain, {}))
            target_nd.metadata["domain_role_maps"] = dmaps
            target_nd.version += 1
            cand_th.upsert_node(target_nd)

            dom_hist = [
                obl.observation
                for obl in cand_th.obligations.values()
                if obl.evidence_id != obs.evidence_id
                and obl.domain == obs.domain
                and obl.epistemic_status in {"explained", "reinterpreted"}
            ]
            local_w, _, _ = _fit_basis_across_batches(target_nd.basis_terms, [*dom_hist, obs], feature_role_map=local_rmap)
            fork_id = self._next_node_id(cand_th, f"local_{obs.domain}")
            fork_nd = TheoryNode(
                node_id=fork_id,
                domain=obs.domain,
                layer_role="mid_mechanism",
                claim=f"Domain-calibrated specialization of {target_id} in {obs.domain}",
                basis_terms=list(target_nd.basis_terms),
                weights=local_w,
                feature_role_map=local_rmap,
                causal_parents=[local_rmap.get(v, v) for v in extract_basis_variables(target_nd.basis_terms)],
                parent_node_ids=[target_id],
                version=1,
                epistemic_status="active",
                metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
            )
            fork_nd.lipschitz_bound = estimate_node_lipschitz_bound(
                fork_nd, np.asarray(obs.x_rows, dtype=float), obs.feature_names, role_map=local_rmap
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
        role_map = cand_th._effective_role_map(target_nd, obs.domain)

        # Handle additive_residual child by subtracting active parent predictions before refitting leaf weights
        if target_nd.metadata.get("composition_mode") == "additive_residual" and target_nd.parent_node_ids:
            adj_batches: list[WorldObservation] = []
            for b in all_batches:
                xb = np.asarray(b.x_rows, dtype=float)
                yb = np.asarray(b.y_values, dtype=float).copy()
                for pid in target_nd.parent_node_ids:
                    p_nd = cand_th.nodes.get(pid)
                    if p_nd is not None and p_nd.epistemic_status == "active":
                        yb = yb - cand_th.evaluate_single_node(
                            p_nd,
                            b.domain,
                            b.feature_names,
                            xb,
                            is_interventional=b.is_interventional,
                            intervened_var=b.intervened_var,
                        )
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
            new_w, _, _ = _fit_basis_across_batches(target_nd.basis_terms, adj_batches, feature_role_map=role_map)
        else:
            new_w, _, _ = _fit_basis_across_batches(target_nd.basis_terms, all_batches, feature_role_map=role_map)

        target_nd.weights = new_w
        target_nd.version += 1
        target_nd.lipschitz_bound = estimate_node_lipschitz_bound(
            target_nd,
            np.asarray(obs.x_rows, dtype=float),
            obs.feature_names,
        )
        cand_th.upsert_node(target_nd)
        return [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=target_id)]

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
        if leaf_nd is not None and (leaf_nd.child_node_ids or leaf_nd.wormhole_peer_ids):
            if leaf_nd.node_id not in candidate_anc_ids:
                candidate_anc_ids.append(leaf_nd.node_id)

        for anc_id in candidate_anc_ids:
            cand_th = theory.clone()
            anc = cand_th.nodes.get(anc_id)
            if anc is None or not anc.basis_terms or anc.epistemic_status != "active":
                continue

            dep_obls = [
                obl.observation
                for obl in cand_th.obligations.values()
                if obl.evidence_id != obs.evidence_id
                and anc_id in obl.explanation_path
                and obl.epistemic_status in {"explained", "reinterpreted"}
            ]
            all_batches = [*dep_obls, obs]

            # Subtract any additive_residual child contributions on each batch
            adj_batches: list[WorldObservation] = []
            for b in all_batches:
                xb = np.asarray(b.x_rows, dtype=float)
                yb = np.asarray(b.y_values, dtype=float).copy()
                # Check if a child of `anc` with `additive_residual` covers rows of `b`
                for cid in anc.child_node_ids:
                    ch = cand_th.nodes.get(cid)
                    if (
                        ch is not None
                        and ch.epistemic_status == "active"
                        and ch.metadata.get("composition_mode") == "additive_residual"
                        and ch.domain in {b.domain, "*", "global"}
                    ):
                        rmap_c = cand_th._effective_role_map(ch, b.domain)
                        mask_c = evaluate_scope_guard_mask(ch.scope_guard, b.feature_names, xb, feature_role_map=rmap_c)
                        if np.any(mask_c) and ch.basis_terms:
                            phi_c = evaluate_basis_matrix(
                                ch.basis_terms,
                                b.feature_names,
                                xb[mask_c],
                                feature_role_map=rmap_c,
                            )
                            yb[mask_c] = yb[mask_c] - phi_c @ np.asarray(ch.weights, dtype=float)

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

            # Fit per-batch design matrices accounting for domain-specific `feature_role_map`
            design_blocks: list[np.ndarray] = []
            y_blocks: list[np.ndarray] = []
            w_blocks: list[np.ndarray] = []
            fit_ok = True
            for b in adj_batches:
                xb = np.asarray(b.x_rows, dtype=float)
                yb = np.asarray(b.y_values, dtype=float)
                rmap = cand_th._effective_role_map(anc, b.domain)
                try:
                    phi_b = evaluate_basis_matrix(anc.basis_terms, b.feature_names, xb, feature_role_map=rmap)
                except (KeyError, ValueError):
                    fit_ok = False
                    break
                tol_b = max(float(b.tolerance), 1e-5)
                design_blocks.append(phi_b)
                y_blocks.append(yb)
                w_blocks.append(np.full(xb.shape[0], 1.0 / ((tol_b**2) * max(1, xb.shape[0])), dtype=float))

            if not fit_ok or not design_blocks:
                continue

            new_w = _weighted_ridge_solve(
                np.vstack(design_blocks),
                np.concatenate(y_blocks),
                sample_weights=np.concatenate(w_blocks),
            )
            anc.weights = [float(v) for v in new_w]
            anc.version += 1
            anc.lipschitz_bound = estimate_node_lipschitz_bound(
                anc,
                np.asarray(obs.x_rows, dtype=float),
                obs.feature_names,
            )
            cand_th.upsert_node(anc)
            proposals.append(
                CandidateProposal(
                    action="AncestorReweight",
                    candidate_theory=cand_th,
                    primary_node_id=anc_id,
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
            if parent_orig.basis_terms:
                phi_p_comp = evaluate_basis_matrix(
                    parent_orig.basis_terms,
                    fnames,
                    x_all[mask_comp],
                    feature_role_map=theory._effective_role_map(parent_orig, obs.domain),
                )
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

        child_id = self._next_node_id(cand_th, f"branch_{obs.domain}")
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
            and obl.epistemic_status in {"explained", "reinterpreted", "unresolved"}
            and not obl.observation.is_interventional
        ]
        all_batches = [obl.observation for obl in domain_obls] + [obs]
        old_active = theory.active_nodes(obs.domain)

        # Require either prior domain structure (`>=1` existing node) or failure of simple linear hypothesis on `obs`
        if not old_active:
            lin_t, _ = _select_initial_linear_basis(obs)
            _, lin_r, _ = _fit_basis_across_batches(lin_t, [obs])
            if lin_r and lin_r[0] <= obs.tolerance * 0.90:
                return []

        discovered = _discover_generalized_basis_candidates(all_batches, obs.feature_names)
        proposals: list[CandidateProposal] = []
        x_ref = np.vstack([np.asarray(b.x_rows, dtype=float) for b in all_batches if len(b.x_rows) > 0])

        for terms, weights, max_ratio in discovered[:3]:
            if max_ratio > 1.05:
                continue
            # Avoid proposing an identical basis to a single existing active node (that's `LocalRefit`)
            if len(old_active) == 1 and old_active[0].basis_terms == terms and not old_active[0].scope_guard:
                continue

            cand_th = theory.clone()
            gen_id = self._next_node_id(cand_th, f"gen_{obs.domain}")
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

            new_eval = cand_th.explain_obligation(obs, update_ledger=False)
            cert = build_conservative_extension_certificate(
                action="Generalize",
                prior_theory=theory,
                candidate_theory=cand_th,
                candidate_node=gen_node,
                parent_nodes=demoted_parents,
                domain_obligations=list(theory.obligations.values()),
                new_obs=obs,
                initial_new_rmse=initial_rmse,
                final_new_rmse=new_eval.residual_rmse,
            )
            if not cert.approved:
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
        ]
        int_hist_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and obl.observation.is_interventional
            and obl.epistemic_status in {"explained", "reinterpreted"}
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
                    intervened_var=b.intervened_var,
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

        # Verify M6 Hegelian Retroactive Projection Certificate (`E_obs[f_causal | X] == f_old(X)`)
        retro_passed = True
        retro_meta: dict[str, Any] = {}
        primary_old = old_active[0]
        if obs_hist_obls:
            x_oh = np.vstack([np.asarray(o.observation.x_rows, dtype=float) for o in obs_hist_obls])
            obs_x_vec = x_oh[:, int_idx]
            # Evaluate old associational prediction as 1D function of `x_mid` along historical regression line
            old_preds_oh = theory.evaluate_single_node(
                primary_old,
                obs.domain,
                obs.feature_names,
                x_oh,
                is_interventional=False,
                intervened_var=None,
            )
            slope_old, intercept_old = np.polyfit(obs_x_vec, old_preds_oh, 1) if obs_x_vec.size >= 3 else (0.0, 0.0)
            old_fn = lambda xv: float(slope_old * xv + intercept_old)

            # Evaluate new causal prediction row-by-row on `x_oh`
            phi_new_oh = evaluate_basis_matrix(c_terms, obs.feature_names, x_oh)
            new_preds_oh = phi_new_oh @ np.asarray(c_weights, dtype=float)
            # Pass `new_preds_oh` as `obs_z` when `int_var` is excluded (`f_causal` depends purely on `Z`),
            # or primary `Z` column when `f_causal` is univariate in `Z`!
            if len(c_vars) == 1 and c_vars[0] != int_var:
                z_col_idx = obs.feature_names.index(c_vars[0])
                obs_z_vec = x_oh[:, z_col_idx]

                def new_causal_fn(_xv: float, zv: float) -> float:
                    row_d = {c_vars[0]: np.asarray([zv], dtype=float), int_var: np.asarray([_xv], dtype=float)}
                    cols = [
                        float(np.asarray(evaluate_basis_matrix([t], [c_vars[0], int_var], [[zv, _xv]])).item())
                        for t in c_terms
                    ]
                    return float(np.dot(cols, c_weights))
            else:
                obs_z_vec = new_preds_oh
                new_causal_fn = lambda _xv, zv: float(zv)

            n_bins = max(2, min(8, int(obs_x_vec.size // 5)))
            max_hist_tol = max(o.tolerance for o in obs_hist_obls)
            proj_tol = max(0.12, 2.2 * max_hist_tol)
            retro_meta = verify_retroactive_projection_certificate(
                obs_x=obs_x_vec,
                obs_z=obs_z_vec,
                old_associational_predict_fn=old_fn,
                new_causal_predict_fn=new_causal_fn,
                n_bins=n_bins,
                tolerance=proj_tol,
            )
            retro_passed = bool(retro_meta.get("certified", False))

        if not retro_passed:
            return []

        cand_th = theory.clone()
        reg_id = self._next_node_id(cand_th, f"reground_{obs.domain}")
        demoted_parents: list[TheoryNode] = []
        for old_nd in cand_th.active_nodes(obs.domain):
            old_nd.epistemic_status = "limiting_case"
            old_nd.limiting_case_of = reg_id
            old_nd.metadata["epistemic_demotion_target"] = "L1_ASSOCIATIONAL_SHADOW"
            old_nd.version += 1
            cand_th.upsert_node(old_nd)
            demoted_parents.append(theory.nodes[old_nd.node_id])

        causal_edges = [(zv, "Y") for zv in c_vars] + [
            (zv, int_var) for zv in c_vars if zv != int_var
        ]
        reg_node = TheoryNode(
            node_id=reg_id,
            domain=obs.domain,
            layer_role="mid_mechanism",
            claim=f"Regrounded invariant causal mechanism in {obs.domain}: {' + '.join(c_terms)}",
            basis_terms=c_terms,
            weights=c_weights,
            scope_guard=[],
            causal_parents=c_vars,
            causal_edges=causal_edges,
            child_node_ids=[p.node_id for p in demoted_parents],
            version=1,
            epistemic_status="active",
            metadata={
                "tolerance": obs.tolerance,
                "created_step": obs.step_index,
                "retroactive_projection_certificate": retro_meta,
            },
        )
        reg_node.lipschitz_bound = estimate_node_lipschitz_bound(reg_node, x_int_batch, obs.feature_names)
        cand_th.upsert_node(reg_node)

        # Mark historical observational obligations in `obs.domain` as `"reinterpreted"`
        for obl_h in obs_hist_obls:
            if obl_h.evidence_id in cand_th.obligations:
                cand_th.obligations[obl_h.evidence_id].epistemic_status = "reinterpreted"

        new_eval = cand_th.explain_obligation(obs, update_ledger=False)
        cert = build_conservative_extension_certificate(
            action="Reground",
            prior_theory=theory,
            candidate_theory=cand_th,
            candidate_node=reg_node,
            parent_nodes=demoted_parents,
            domain_obligations=list(cand_th.obligations.values()),
            new_obs=obs,
            initial_new_rmse=initial_rmse,
            final_new_rmse=new_eval.residual_rmse,
            retroactive_projection_passed=True,
        )
        if not cert.approved:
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

    def _propose_unify(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        if "Unify" not in self.allowed_actions or obs.is_interventional:
            return []

        other_nodes = [
            nd
            for nd in theory.active_nodes()
            if nd.domain not in {obs.domain, "*", "global"}
            and nd.layer_role in {"abstract_principle", "mid_mechanism"}
            and len(nd.basis_terms) > 0
            and not nd.scope_guard
        ]
        if not other_nodes:
            return []

        domain_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and obl.epistemic_status in {"explained", "reinterpreted"}
        ]
        target_batches = [obl.observation for obl in domain_obls] + [obs]
        x_target_all = np.vstack([np.asarray(b.x_rows, dtype=float) for b in target_batches if len(b.x_rows) > 0])
        n_target_feats = len(obs.feature_names)

        proposals: list[CandidateProposal] = []
        seen_skeletons: set[str] = set()

        # Prioritize richer nonlinear / multi-term source laws first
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
            src_vars, abstract_terms, skel_digest = canonicalize_basis_skeleton(src_nd.basis_terms)
            k = len(src_vars)
            if k == 0 or k > n_target_feats or k > 4 or skel_digest in seen_skeletons:
                continue
            seen_skeletons.add(skel_digest)

            is_sat, sat_has_intercept = _is_rational_saturation_skeleton(abstract_terms)
            best_transfer: tuple[float, dict[str, str], list[str], list[float], bool] | None = None

            for perm in permutations(obs.feature_names, k):
                role_map = {f"__r{idx}": fname for idx, fname in enumerate(perm)}
                # Check if exact universal weights from `src_nd` already satisfy target domain!
                try:
                    univ_ratios = []
                    for tb in target_batches:
                        phi_tb = evaluate_basis_matrix(
                            abstract_terms,
                            tb.feature_names,
                            tb.x_rows,
                            feature_role_map=role_map,
                        )
                        pred_tb = phi_tb @ np.asarray(src_nd.weights, dtype=float)
                        rmse_tb = float(np.sqrt(np.mean((np.asarray(tb.y_values, dtype=float) - pred_tb) ** 2)))
                        univ_ratios.append(rmse_tb / max(tb.tolerance, 1e-6))
                    max_univ_ratio = max(univ_ratios) if univ_ratios else float("inf")
                except (KeyError, ValueError):
                    continue

                # Scale-covariant / family isomorphism: fit calibrated parameters on target domain using transferred skeleton
                if is_sat and k == 1:
                    # First evaluate inherited saturation denominator scale (`abstract_terms`) with refitted linear amplitude
                    ridge_inh = 1e-3 if x_target_all.shape[0] <= len(abstract_terms) else 1e-8
                    w_inh, _, mr_inh = _fit_basis_across_batches(
                        abstract_terms,
                        target_batches,
                        feature_role_map=role_map,
                        ridge=ridge_inh,
                    )
                    # Also search finer 65-point rate grid for recalibrated Michaelis-Menten constant `b`
                    mapped_col = x_target_all[:, obs.feature_names.index(perm[0])]
                    use_abs = float(np.min(mapped_col)) < -1e-6
                    sat_grid = sorted({1.0, *(round(float(v), 6) for v in np.geomspace(0.02, 20.0, 65))})
                    best_grid_sat: tuple[float, list[str], list[float]] | None = None
                    for b_lit in sat_grid:
                        denom_s = "(1.0 + " + f"{b_lit}" + (" * abs(__r0))" if use_abs else " * __r0)")
                        s_term = f"(__r0 / {denom_s})"
                        t_try = ["1", s_term] if sat_has_intercept else [s_term]
                        w_try, _, mr_try = _fit_basis_across_batches(t_try, target_batches, feature_role_map=role_map)
                        if best_grid_sat is None or mr_try < best_grid_sat[0]:
                            best_grid_sat = (mr_try, t_try, w_try)

                    assert best_grid_sat is not None
                    mr_grid, t_grid, w_grid = best_grid_sat
                    # Parsimony shrinkage: retain inherited denominator scale unless free nonlinear `b` gives substantial gain
                    if mr_inh <= 0.35 and mr_inh <= 1.25 * max(mr_grid, 1e-4):
                        t_cal, w_cal, mr_cal = abstract_terms, w_inh, mr_inh
                    else:
                        t_cal, w_cal, mr_cal = t_grid, w_grid, mr_grid
                else:
                    # Regularize weakly when target samples are ultra-sparse (`n <= len(abstract_terms)`)
                    ridge_reg = 1e-3 if x_target_all.shape[0] <= len(abstract_terms) else 1e-8
                    w_cal, _, mr_cal = _fit_basis_across_batches(
                        abstract_terms,
                        target_batches,
                        feature_role_map=role_map,
                        ridge=ridge_reg,
                    )
                    t_cal = abstract_terms

                # Only prefer uncalibrated universal weights when they match within noise AND near calibrated fit!
                if max_univ_ratio <= 0.35 and max_univ_ratio <= 1.35 * max(mr_cal, 1e-4):
                    cand_tuple = (max_univ_ratio, role_map, abstract_terms, list(src_nd.weights), True)
                else:
                    cand_tuple = (mr_cal, role_map, t_cal, w_cal, False)

                if best_transfer is None or cand_tuple[0] < best_transfer[0]:
                    best_transfer = cand_tuple

            if best_transfer is None or best_transfer[0] > 1.02:
                continue

            _, win_role_map, win_terms, win_weights, is_universal = best_transfer
            cand_th = theory.clone()
            demoted_target_nodes: list[TheoryNode] = []
            for old_t in cand_th.active_nodes(obs.domain):
                old_t.epistemic_status = "limiting_case"
                old_t.version += 1
                cand_th.upsert_node(old_t)
                demoted_target_nodes.append(theory.nodes[old_t.node_id])

            src_role_map = {f"__r{idx}": vname for idx, vname in enumerate(src_vars)}
            if src_nd.feature_role_map:
                src_role_map = {
                    role_k: src_nd.feature_role_map.get(vname, vname)
                    for role_k, vname in src_role_map.items()
                }

            if is_universal and self.arm == "FullHegel":
                # Universal dimensionless law with identical weights: promote 1 shared `abstract_principle` (`domain="*"`)!
                abs_id = self._next_node_id(cand_th, "unified_principle")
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
                abs_node.lipschitz_bound = estimate_node_lipschitz_bound(
                    abs_node,
                    x_target_all,
                    obs.feature_names,
                    role_map=win_role_map,
                )
                cand_th.upsert_node(abs_node)
                primary_id = abs_id
                primary_node = abs_node
                parents_for_cert = [theory.nodes[src_nd.node_id], *demoted_target_nodes]
            else:
                # Scale-covariant wormhole lift: calibrated target `mid_mechanism` linked via `HorizontalWormholeEdge`
                target_id = self._next_node_id(cand_th, f"unify_{obs.domain}")
                for dt in demoted_target_nodes:
                    cand_th.nodes[dt.node_id].limiting_case_of = target_id
                    cand_th.upsert_node(cand_th.nodes[dt.node_id])

                target_node = TheoryNode(
                    node_id=target_id,
                    domain=obs.domain,
                    layer_role="mid_mechanism",
                    claim=f"Wormhole-unified mechanism from {src_nd.node_id}: {' + '.join(win_terms)}",
                    basis_terms=win_terms,
                    weights=win_weights,
                    feature_role_map=win_role_map,
                    scope_guard=[],
                    causal_parents=[win_role_map.get(v, v) for v in extract_basis_variables(win_terms)],
                    parent_node_ids=[],
                    wormhole_peer_ids=[src_nd.node_id],
                    version=1,
                    epistemic_status="active",
                    metadata={
                        "tolerance": obs.tolerance,
                        "created_step": obs.step_index,
                        "wormhole_skeleton_digest": skel_digest,
                    },
                )
                target_node.lipschitz_bound = estimate_node_lipschitz_bound(
                    target_node,
                    x_target_all,
                    obs.feature_names,
                )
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
                    )
                primary_id = target_id
                primary_node = target_node
                parents_for_cert = demoted_target_nodes

            new_eval = cand_th.explain_obligation(obs, update_ledger=False)
            cert = build_conservative_extension_certificate(
                action="Unify",
                prior_theory=theory,
                candidate_theory=cand_th,
                candidate_node=primary_node,
                parent_nodes=parents_for_cert,
                domain_obligations=list(theory.obligations.values()),
                new_obs=obs,
                initial_new_rmse=initial_rmse,
                final_new_rmse=new_eval.residual_rmse,
            )
            if not cert.approved:
                continue

            proposals.append(
                CandidateProposal(
                    action="Unify",
                    candidate_theory=cand_th,
                    primary_node_id=primary_id,
                    parent_node_ids=[src_nd.node_id, *[d.node_id for d in demoted_target_nodes]],
                    certificate=cert,
                )
            )
        return proposals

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

            new_eval = cand_th.explain_obligation(obs, update_ledger=False)
            if new_eval.residual_rmse > obs.tolerance + 1e-12:
                continue

            cert = build_conservative_extension_certificate(
                action="Collapse",
                prior_theory=theory,
                candidate_theory=cand_th,
                candidate_node=k_live,
                parent_nodes=collapsed_parents,
                domain_obligations=list(theory.obligations.values()),
                new_obs=obs,
                initial_new_rmse=max(initial_rmse, obs.tolerance),
                final_new_rmse=new_eval.residual_rmse,
            )
            proposals.append(
                CandidateProposal(
                    action="Collapse",
                    candidate_theory=cand_th,
                    primary_node_id=k_live.node_id,
                    parent_node_ids=[p.node_id for p in collapsed_parents],
                    certificate=cert if cert.approved else None,
                )
            )

        # Also check if >=2 sibling `scoped_branch` nodes with identical basis can collapse into a single `mid_mechanism`
        if not proposals and len(scoped_branches) >= 2:
            shared_terms = scoped_branches[0].basis_terms
            if shared_terms and all(br.basis_terms == shared_terms for br in scoped_branches):
                w_fit, _, mr = _fit_basis_across_batches(shared_terms, all_batches)
                if mr <= 0.98:
                    cand_th = theory.clone()
                    col_id = self._next_node_id(cand_th, f"collapsed_mid_{obs.domain}")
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
                    if cand_th.total_mdl_bits() < theory.total_mdl_bits() - 1e-6:
                        proposals.append(
                            CandidateProposal(
                                action="Collapse",
                                candidate_theory=cand_th,
                                primary_node_id=col_id,
                                parent_node_ids=[br.node_id for br in scoped_branches],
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
                    rw_id = self._next_node_id(cand_th, f"rewire_{obs.domain}")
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

    def _propose_from_external_hook(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        diagnosis: ConflictDiagnosis,
        blanket: RevisionBlanketResult,
        initial_rmse: float,
    ) -> list[CandidateProposal]:
        if self.external_proposer is None:
            return []
        raw_items = self.external_proposer(theory, obs, diagnosis, blanket) or []
        proposals: list[CandidateProposal] = []
        domain_obls = [
            obl.observation
            for obl in theory.obligations.values()
            if obl.domain == obs.domain
            and obl.evidence_id != obs.evidence_id
            and obl.epistemic_status in {"explained", "reinterpreted"}
            and not obl.observation.is_interventional
        ]
        all_batches = [*domain_obls, obs]

        for item in raw_items:
            if isinstance(item, CandidateProposal):
                if item.action in self.allowed_actions:
                    proposals.append(item)
                continue
            if not isinstance(item, dict):
                continue
            act = str(item.get("action", "Generalize"))
            if act not in self.allowed_actions:
                continue
            terms = [str(t) for t in (item.get("basis_terms") or [])]
            if not terms:
                continue
            try:
                weights = (
                    [float(w) for w in item["weights"]]
                    if "weights" in item and item["weights"] is not None
                    else _fit_basis_across_batches(terms, all_batches)[0]
                )
            except (KeyError, ValueError, SyntaxError):
                continue

            cand_th = theory.clone()
            nid = str(item.get("node_id") or self._next_node_id(cand_th, f"ext_{obs.domain}"))
            demoted: list[TheoryNode] = []
            if act in {"Generalize", "Reground", "Unify"}:
                for old_nd in cand_th.active_nodes(obs.domain):
                    old_nd.epistemic_status = "limiting_case"
                    old_nd.limiting_case_of = nid
                    old_nd.version += 1
                    cand_th.upsert_node(old_nd)
                    demoted.append(theory.nodes[old_nd.node_id])

            ext_node = TheoryNode(
                node_id=nid,
                domain=obs.domain,
                layer_role=str(item.get("layer_role", "abstract_principle" if act == "Generalize" else "mid_mechanism")),
                claim=str(item.get("claim", f"External {act} candidate: {' + '.join(terms)}")),
                basis_terms=terms,
                weights=weights,
                scope_guard=list(item.get("scope_guard") or []),
                causal_parents=extract_basis_variables(terms),
                child_node_ids=[p.node_id for p in demoted],
                version=1,
                epistemic_status="active",
                metadata={"tolerance": obs.tolerance, "created_step": obs.step_index},
            )
            cand_th.upsert_node(ext_node)
            new_ev = cand_th.explain_obligation(obs, update_ledger=False)
            cert: ConservativeExtensionCert | None = None
            if act in {"Generalize", "Reground", "Unify"}:
                cert = build_conservative_extension_certificate(
                    action=act,
                    prior_theory=theory,
                    candidate_theory=cand_th,
                    candidate_node=ext_node,
                    parent_nodes=demoted,
                    domain_obligations=list(theory.obligations.values()),
                    new_obs=obs,
                    initial_new_rmse=initial_rmse,
                    final_new_rmse=new_ev.residual_rmse,
                )
                if not cert.approved:
                    continue
            proposals.append(
                CandidateProposal(
                    action=act,
                    candidate_theory=cand_th,
                    primary_node_id=nid,
                    parent_node_ids=[p.node_id for p in demoted],
                    certificate=cert,
                )
            )
        return proposals

    # ------------------------------------------------------------------
    # GlobalConsistencyGate & Objective Scoring
    # ------------------------------------------------------------------

    def evaluate_candidate(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        proposal: CandidateProposal,
    ) -> CandidateProposal:
        """Adjudicate `proposal` through `DynamicRevisionBlanket` + `GlobalConsistencyGate` + MDL objective."""
        cand_th = proposal.candidate_theory
        if self.use_blanket:
            blanket = DynamicRevisionBlanket.compute_candidate_blanket(
                theory,
                cand_th,
                conflict_evidence_id=obs.evidence_id,
                is_interventional=obs.is_interventional,
                intervened_var=obs.intervened_var,
            )
        else:
            all_eids = list(theory.obligations.keys())
            if obs.evidence_id not in theory.obligations:
                all_eids.append(obs.evidence_id)
            blanket = RevisionBlanketResult(
                conflict_evidence_id=obs.evidence_id,
                b_edit_nodes=sorted(cand_th.nodes.keys()),
                b_verify_nodes=sorted(cand_th.nodes.keys()),
                b_inspect_nodes=sorted(cand_th.nodes.keys()),
                b_boundary_nodes=[],
                obligations_to_reverify=all_eids,
                obligations_certificate_reused=[],
                expanded_to_global=True,
            )
        proposal.blanket = blanket

        # 1. Verify historical obligations in `obligations_to_reverify`
        reverified_map: dict[str, ExplanationObligation] = {}
        hist_ratios: list[float] = []
        retention_ok = True
        fail_reason = ""

        reverify_set = set(blanket.obligations_to_reverify)
        for eid, old_obl in theory.obligations.items():
            if eid == obs.evidence_id:
                continue
            if eid in reverify_set:
                ev_obl = cand_th.explain_obligation(old_obl, update_ledger=False)
                reverified_map[eid] = ev_obl
                cur_rmse = ev_obl.residual_rmse
            else:
                cur_rmse = old_obl.residual_rmse

            if self.arm != "FlatArchive" and not _obligation_passes_retention(old_obl, cur_rmse):
                retention_ok = False
                fail_reason = f"historical_retention_violated:{eid}:{cur_rmse:.6f}>{old_obl.tolerance:.6f}"
                break

            if old_obl.epistemic_status in {"explained", "reinterpreted"}:
                hist_ratios.append(cur_rmse / max(old_obl.tolerance, 1e-6))

        if not retention_ok:
            proposal.gate_passed = False
            proposal.gate_reason = fail_reason
            return proposal

        # 2. Evaluate new obligation `obs`
        new_ev = cand_th.explain_obligation(obs, update_ledger=False)
        if proposal.action == "NoChange" and new_ev.residual_rmse > obs.tolerance + 1e-12:
            new_ev.epistemic_status = "noisy_accepted"
        reverified_map[obs.evidence_id] = new_ev
        proposal.reverified_obligations = reverified_map
        proposal.new_rmse = new_ev.residual_rmse

        new_resolved = (
            new_ev.residual_rmse <= obs.tolerance + 1e-12
            or proposal.action == "NoChange"
        )
        if not new_resolved:
            proposal.gate_passed = False
            proposal.gate_reason = f"new_contradiction_unresolved:{new_ev.residual_rmse:.6f}>{obs.tolerance:.6f}"
            return proposal

        # 3. Unified objective `J(H') = L_history(H') + L_new(H') + lambda * L(H') + mu * C(action)`
        hist_loss = float(np.mean(hist_ratios)) if hist_ratios else 0.0
        new_loss = new_ev.residual_rmse / max(obs.tolerance, 1e-6)
        mdl_bits = cand_th.total_mdl_bits()
        op_cost = INTRINSIC_ACTION_COSTS.get(proposal.action, 1.0)

        proposal.history_loss = hist_loss
        proposal.new_loss = new_loss
        proposal.mdl_bits = mdl_bits
        proposal.objective_score = (
            hist_loss + new_loss + self.lambda_mdl * mdl_bits + self.mu_cost * op_cost
        )
        proposal.gate_passed = True
        proposal.gate_reason = "ok"
        return proposal

    # ------------------------------------------------------------------
    # Active Disambiguation (`AcquireObservation`)
    # ------------------------------------------------------------------

    def _maybe_disambiguate_tied_candidates(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        valid_proposals: list[CandidateProposal],
    ) -> tuple[WorldObservation, ExplanationObligation] | None:
        """If top-2 structurally distinct candidates tie closely on existing data, query maximal disagreement."""
        if (
            "AcquireObservation" not in self.allowed_actions
            or self.active_query_oracle is None
            or len(valid_proposals) < 2
        ):
            return None

        ranked = sorted(valid_proposals, key=lambda p: p.objective_score)
        c1 = ranked[0]
        # Find best structurally distinct runner-up
        c2: CandidateProposal | None = None
        n1 = c1.candidate_theory.nodes.get(c1.primary_node_id)
        skel_1 = canonicalize_basis_skeleton(n1.basis_terms)[2] if n1 and n1.basis_terms else c1.action
        vars_1 = tuple(extract_basis_variables(n1.basis_terms)) if n1 else ()

        for alt in ranked[1:]:
            na = alt.candidate_theory.nodes.get(alt.primary_node_id)
            skel_a = canonicalize_basis_skeleton(na.basis_terms)[2] if na and na.basis_terms else alt.action
            vars_a = tuple(extract_basis_variables(na.basis_terms)) if na else ()
            if (skel_a, vars_a) != (skel_1, vars_1):
                c2 = alt
                break

        if c2 is None:
            return None

        loss_gap = abs((c1.history_loss + c1.new_loss) - (c2.history_loss + c2.new_loss))
        score_gap = abs(c1.objective_score - c2.objective_score)
        if loss_gap >= self.tie_margin or score_gap >= self.tie_margin * 1.5:
            return None

        # Construct deterministic query pool spanning and moderately extending observed domain range
        dom_batches = [
            obl.observation
            for obl in theory.obligations.values()
            if obl.domain == obs.domain and len(obl.observation.x_rows) > 0
        ] + ([obs] if len(obs.x_rows) > 0 else [])
        if not dom_batches:
            return None

        x_obs_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in dom_batches])
        d = x_obs_cat.shape[1]
        lo = np.min(x_obs_cat, axis=0)
        hi = np.max(x_obs_cat, axis=0)
        span = np.maximum(hi - lo, 0.25)

        n2 = c2.candidate_theory.nodes.get(c2.primary_node_id)
        vars_2 = tuple(extract_basis_variables(n2.basis_terms)) if n2 else ()
        q_is_int = False
        q_int_var: str | None = None

        # If candidates use distinct collinear variables on observational data, design an interventional query!
        if (
            not obs.is_interventional
            and vars_1
            and vars_2
            and set(vars_1) != set(vars_2)
            and d >= 2
        ):
            diff_vars = sorted(set(vars_1) ^ set(vars_2))
            if diff_vars and diff_vars[0] in obs.feature_names:
                q_is_int = True
                q_int_var = diff_vars[0]

        # Generate 48 deterministic probe candidates across interpolation & mild extrapolation `[lo - 0.2*span, hi + 0.8*span]`
        grid_t = np.linspace(-0.15, 1.75, 48)
        pool_rows = np.zeros((48, d), dtype=float)
        for j in range(d):
            # Halton-like deterministic phase shift per dimension so features are decoupled!
            primes = (2, 3, 5, 7, 11, 13)
            p_base = primes[j % len(primes)]
            vals_j = []
            for idx in range(48):
                # Radical inverse in base `p_base`
                f_rad = 0.0
                denom = float(p_base)
                n_tmp = idx + 1
                while n_tmp > 0:
                    f_rad += (n_tmp % p_base) / denom
                    n_tmp //= p_base
                    denom *= p_base
                alpha = -0.10 + 1.70 * f_rad if d > 1 else float(grid_t[idx])
                vals_j.append(max(0.02, lo[j] + alpha * span[j]) if lo[j] >= 0.0 else (lo[j] + alpha * span[j]))
            pool_rows[:, j] = np.asarray(vals_j, dtype=float)

        y1, _, _ = c1.candidate_theory.predict_rows(
            obs.domain,
            obs.feature_names,
            pool_rows,
            is_interventional=q_is_int,
            intervened_var=q_int_var,
        )
        y2, _, _ = c2.candidate_theory.predict_rows(
            obs.domain,
            obs.feature_names,
            pool_rows,
            is_interventional=q_is_int,
            intervened_var=q_int_var,
        )
        disagreement = np.abs(y1 - y2)
        if float(np.max(disagreement)) < 2.2 * obs.tolerance:
            return None

        top_indices = np.argsort(disagreement)[::-1][:6]
        query_x = [tuple(float(v) for v in pool_rows[idx]) for idx in top_indices]
        y_oracle = self.active_query_oracle(
            obs.domain,
            obs.feature_names,
            query_x,
            q_is_int,
            q_int_var,
        )
        if len(y_oracle) != len(query_x):
            return None

        q_obs = WorldObservation(
            evidence_id=f"{obs.evidence_id}_active_query",
            step_index=obs.step_index,
            domain=obs.domain,
            feature_names=obs.feature_names,
            x_rows=tuple(query_x),
            y_values=tuple(float(v) for v in y_oracle),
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
            epistemic_status="explained",
        )
        return q_obs, q_obl

    # ------------------------------------------------------------------
    # Atomic `hegel_step` Evolution Loop
    # ------------------------------------------------------------------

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

        if initial_rmse <= obs.tolerance + 1e-12 and diagnosis.explanation_path:
            # Already within tolerance; only `Reuse` and optional `Collapse` compete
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
        proposals.extend(self._propose_generalize(theory, obs, initial_rmse))
        proposals.extend(self._propose_reground(theory, obs, initial_rmse))
        proposals.extend(self._propose_unify(theory, obs, initial_rmse))
        proposals.extend(self._propose_merge_and_rewire(theory, obs, diagnosis.explanation_path))
        proposals.extend(self._propose_from_external_hook(theory, obs, diagnosis, pre_blanket, initial_rmse))
        return proposals

    def hegel_step(self, theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
        """Execute one full atomic dialectical theory revision step on `(theory, obs)`."""
        t_start = time.perf_counter()

        # Append immutable historical obligation FIRST, then enter RevisionTransaction for candidate edits
        theory.append_obligation(obs)
        init_obl = theory.explain_obligation(obs, update_ledger=True)
        initial_rmse = init_obl.residual_rmse if init_obl.explanation_path else float("inf")

        y_pred_init, exp_path_init, _ = theory.predict_observation(obs)
        diagnosis = ContradictionEngine.diagnose(theory, obs, y_pred=y_pred_init, explanation_path=exp_path_init)
        pre_blanket = DynamicRevisionBlanket.discover_blanket(
            theory,
            obs,
            explanation_path=exp_path_init,
            diagnosis=diagnosis,
        )

        active_queries_issued = 0
        chosen_action_override: str | None = None

        with RevisionTransaction(theory) as tx:
            raw_proposals = self._collect_all_proposals(theory, obs, diagnosis, pre_blanket, init_obl.residual_rmse)
            evaluated = [self.evaluate_candidate(theory, obs, p) for p in raw_proposals]
            valid = [p for p in evaluated if p.gate_passed]

            # Optional `AcquireObservation` active tie-breaking when top-2 distinct theories tie
            query_bundle = self._maybe_disambiguate_tied_candidates(theory, obs, valid)
            if query_bundle is not None:
                q_obs, _ = query_bundle
                active_queries_issued += 1
                theory.append_obligation(q_obs)
                # Re-propose & re-evaluate with the newly acquired disambiguating observation in `theory.obligations`
                q_init = theory.explain_obligation(q_obs, update_ledger=True)
                q_init.epistemic_status = "explained" if q_init.residual_rmse <= q_obs.tolerance else "unresolved"
                raw_proposals_q = self._collect_all_proposals(theory, obs, diagnosis, pre_blanket, init_obl.residual_rmse)
                # Ensure all proposals also explain `q_obs` within tolerance!
                valid_after_q: list[CandidateProposal] = []
                for pq in raw_proposals_q:
                    pq.candidate_theory.append_obligation(q_obs)
                    ev_q_cand = pq.candidate_theory.explain_obligation(q_obs, update_ledger=True)
                    if ev_q_cand.residual_rmse > q_obs.tolerance + 1e-12:
                        continue
                    ev_pq = self.evaluate_candidate(theory, obs, pq)
                    if ev_pq.gate_passed:
                        ev_pq.reverified_obligations[q_obs.evidence_id] = ev_q_cand
                        valid_after_q.append(ev_pq)
                if valid_after_q:
                    valid = valid_after_q
                    evaluated = valid_after_q
                    chosen_action_override = "AcquireObservation"

            candidate_scores: dict[str, float] = {}
            for p in evaluated:
                if p.gate_passed:
                    prev = candidate_scores.get(p.action)
                    if prev is None or p.objective_score < prev:
                        candidate_scores[p.action] = round(p.objective_score, 6)

            if not valid:
                # Honest unresolved retention: rollback any partial mutations, keep obligation unresolved
                tx.rollback()
                theory.append_obligation(obs)
                unres_obl = theory.explain_obligation(obs, update_ledger=True)
                unres_obl.epistemic_status = "unresolved"
                reverified_cnt = len(pre_blanket.obligations_to_reverify) if self.use_blanket else len(theory.obligations)
                reused_cnt = len(pre_blanket.obligations_certificate_reused) if self.use_blanket else 0
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                return M11StepReport(
                    step_index=obs.step_index,
                    evidence_id=obs.evidence_id,
                    domain=obs.domain,
                    initial_rmse=initial_rmse,
                    final_rmse=unres_obl.residual_rmse,
                    chosen_action="NoChange",
                    candidate_scores=candidate_scores,
                    blanket_reverified_count=reverified_cnt,
                    blanket_reused_cert_count=reused_cnt,
                    total_obligations=len(theory.obligations),
                    active_node_count=theory.active_node_count(),
                    total_mdl_bits=theory.total_mdl_bits(),
                    historical_retention_rate=theory.historical_retention_rate(),
                    contradiction_resolved=False,
                    certificate=None,
                    active_queries_issued=active_queries_issued,
                    elapsed_ms=elapsed_ms,
                )

            winner = min(valid, key=lambda p: (p.objective_score, INTRINSIC_ACTION_COSTS.get(p.action, 1.0)))
            win_th = winner.candidate_theory
            win_blanket = winner.blanket
            assert win_blanket is not None

            # Synchronize obligations: update ONLY re-verified obligations, preserving reused certificates untouched!
            for eid, upd_obl in winner.reverified_obligations.items():
                win_th.obligations[eid] = upd_obl
            for eid in win_blanket.obligations_certificate_reused:
                if eid in theory.obligations:
                    win_th.obligations[eid] = theory.obligations[eid]

            cert_dict: dict[str, Any] | None = None
            if winner.certificate is not None:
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
            elif chosen_action_override == "AcquireObservation":
                cert_dict = {"action": "AcquireObservation", "resolved_with_action": winner.action}

            reported_action = chosen_action_override or winner.action
            if winner.action not in {"Reuse", "NoChange"} or active_queries_issued > 0:
                win_th.theory_version = theory.theory_version + 1
                win_th.revision_history.append(
                    {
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
                    }
                )

            theory.restore(win_th.snapshot())
            tx.commit()

        final_obl = theory.obligations[obs.evidence_id]
        resolved = bool(
            final_obl.residual_rmse <= obs.tolerance + 1e-12
            or final_obl.epistemic_status == "noisy_accepted"
        )
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        return M11StepReport(
            step_index=obs.step_index,
            evidence_id=obs.evidence_id,
            domain=obs.domain,
            initial_rmse=initial_rmse,
            final_rmse=final_obl.residual_rmse,
            chosen_action=reported_action,
            candidate_scores=candidate_scores,
            blanket_reverified_count=len(win_blanket.obligations_to_reverify),
            blanket_reused_cert_count=len(win_blanket.obligations_certificate_reused),
            total_obligations=len(theory.obligations),
            active_node_count=theory.active_node_count(),
            total_mdl_bits=theory.total_mdl_bits(),
            historical_retention_rate=theory.historical_retention_rate(),
            contradiction_resolved=resolved,
            certificate=cert_dict,
            active_queries_issued=active_queries_issued,
            elapsed_ms=elapsed_ms,
        )
