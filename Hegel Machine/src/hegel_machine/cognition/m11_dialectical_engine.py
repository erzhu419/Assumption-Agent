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
from itertools import combinations, permutations
import math
import time
from typing import Any, Callable

import numpy as np
from scipy.optimize import minimize_scalar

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
    PredictionResult,
    RevisionBlanketResult,
    SymbolicMechanism,
    TheoryNode,
    TheoryPatch,
    WorldObservation,
    canonical_json_hash,
    is_certificate_currently_valid,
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
    _rewrite_ast_names,
    build_feature_env,
    canonicalize_basis_skeleton,
    estimate_node_lipschitz_bound,
    evaluate_basis_matrix,
    evaluate_basis_term,
    evaluate_scope_guard_mask,
    extract_basis_variables,
    fit_symbolic_mechanism,
)


ARM_ALLOWED_ACTIONS: dict[str, tuple[str, ...]] = {
    "FlatArchive": ("NoChange", "Reuse", "LocalRefit"),
    "GrowingTree": ("NoChange", "Reuse", "LocalRefit", "Specialize"),
    "FixedGraph": ("NoChange", "Reuse", "LocalRefit", "AncestorReweight"),
    "WormholeDAG": ("NoChange", "Reuse", "LocalRefit", "AncestorReweight", "Specialize", "Unify", "Merge"),
    "EqualExprLocal": ("NoChange", "LocalRefit", "Specialize"),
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
MAX_COMPACT_NODE_MDL_BITS: float = 100.0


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
            phi_b = evaluate_basis_matrix(basis_terms, b_obs.feature_names, x_b, feature_role_map=feature_role_map)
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

    def fit(rate: float) -> tuple[list[str], list[float], float]:
        term = f"({variable} / (1.0 + {float(rate)} * {denominator_var}))"
        terms = [*leading_terms, term, *trailing_terms]
        weights, _, ratio = _fit_basis_across_batches(terms, batches, feature_role_map=role_map)
        return terms, weights, ratio

    grid_fits = [fit(rate) for rate in rates]
    best_index = min(range(len(rates)), key=lambda index: grid_fits[index][2])
    lo, hi = rates[max(0, best_index - 1)], rates[min(len(rates) - 1, best_index + 1)]
    refined = minimize_scalar(lambda rate: fit(rate)[2], bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    return min(grid_fits[best_index], fit(refined.x), key=lambda result: result[2])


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
            terms, weights = _select_initial_linear_basis(obs)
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
            return [CandidateProposal(action="LocalRefit", candidate_theory=cand_th, primary_node_id=nid)]

        # Case 2: Refit weights of active leaf node in `explanation_path` keeping `basis_terms` fixed!
        target_id = explanation_path[-1] if explanation_path else active_dom[0].node_id
        target_nd = cand_th.nodes.get(target_id)
        if target_nd is None or not (target_nd.basis_terms or target_nd.metadata.get("symbolic_mechanism")):
            return []
        if target_nd.metadata.get("symbolic_mechanism") and target_nd.domain == obs.domain:
            try:
                return self._refit_external_target(theory, obs, target_nd)
            except (ArithmeticError, KeyError, ValueError, np.linalg.LinAlgError):
                return []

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
            symbolic = target_nd.metadata.get("symbolic_mechanism")
            if symbolic:
                try:
                    forked = self._fit_symbolic_on_batches(
                        SymbolicMechanism.from_dict(symbolic), [*dom_hist, obs], local_rmap,
                    )
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                    return []
                local_metadata["symbolic_mechanism"] = forked.to_dict()
                variables = _symbolic_input_roles(forked)
                local_w = []
            else:
                local_w, _, _ = _fit_basis_across_batches(
                    target_nd.basis_terms, [*dom_hist, obs], feature_role_map=local_rmap,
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
        recovery: list[CandidateProposal] = []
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
            new_w, _, _ = _fit_basis_across_batches(target_nd.basis_terms, adj_batches, feature_role_map=role_map)
        else:
            new_w, _, _ = _fit_basis_across_batches(target_nd.basis_terms, all_batches, feature_role_map=role_map)

        if len(new_w) != len(target_nd.basis_terms):
            return recovery
        target_nd.weights = new_w
        target_nd.version += 1
        target_nd.lipschitz_bound = estimate_node_lipschitz_bound(
            target_nd,
            np.asarray(obs.x_rows, dtype=float),
            obs.feature_names,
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
                    with np.errstate(over="raise", invalid="raise"):
                        if mechanism:
                            env = build_feature_env(b.feature_names, xb, rmap)
                            design = np.column_stack([env[role] for role in roles]) if roles else xb[:, :0]
                            old = evaluate_basis_term(mechanism.expression, {**env, **mechanism.parameter_values})
                            old_contribution = scale * old
                        else:
                            design = evaluate_basis_matrix(
                                anc.basis_terms, b.feature_names, xb, feature_role_map=rmap,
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
            if mechanism:
                try:
                    fitted = fit_symbolic_mechanism(mechanism, roles, design_matrix, targets, residual_scale=weights)
                except (ArithmeticError, KeyError, TypeError, ValueError, SyntaxError, np.linalg.LinAlgError):
                    continue
                anc.metadata["symbolic_mechanism"] = fitted.to_dict()
            else:
                anc.weights = list(map(float, _weighted_ridge_solve(design_matrix, targets, sample_weights=weights)))
                anc.lipschitz_bound = estimate_node_lipschitz_bound(
                    anc, np.asarray(obs.x_rows, dtype=float), obs.feature_names,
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

        if not old_active:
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

    @staticmethod
    def _fit_symbolic_transfer(
        mechanism: SymbolicMechanism,
        role_map: dict[str, str],
        target_batches: list[WorldObservation],
        extend_shared: bool,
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
        if extend_shared:
            return max_univ_ratio, mechanism, True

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

        shared_domains = {"*", "global"}
        transfer_layers = {"abstract_principle", "mid_mechanism"}
        other_nodes = [
            nd
            for nd in theory.active_nodes()
            if nd.domain != obs.domain
            and (not source_node_ids or nd.node_id in source_node_ids)
            and (
                nd.layer_role in transfer_layers
                or nd.layer_role == "scoped_branch" and (nd.scope_guard or nd.metadata.get("symbolic_mechanism"))
            )
            and (not nd.scope_guard or not theory._executable_parent_ids(nd))
            and (
                not theory._executable_parent_ids(nd)
                if nd.metadata.get("symbolic_mechanism")
                else not symbolic_only and nd.basis_terms
            )
            and obs.domain not in nd.metadata.get("excluded_routing_domains", ())
            and (
                nd.domain not in shared_domains
                or obs.domain not in (nd.metadata.get("domain_role_maps") or {})
            )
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
        local_terms, _ = _select_initial_linear_basis(obs)
        _, _, local_ratio = _fit_basis_across_batches(local_terms, target_batches)
        local_adequate = local_ratio <= 1.0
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
            extend_shared = src_nd.domain in shared_domains and not src_nd.scope_guard
            symbolic = src_nd.metadata.get("symbolic_mechanism")
            transfer_mechanism = None
            if symbolic:
                try:
                    transfer_mechanism = SymbolicMechanism.from_dict(symbolic)
                    src_vars = _symbolic_input_roles(transfer_mechanism)
                except (TypeError, ValueError, SyntaxError):
                    continue
            else:
                src_vars, abstract_terms, skel_digest = canonicalize_basis_skeleton(src_nd.basis_terms)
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
                is_sat, sat_has_intercept = _is_rational_saturation_skeleton(abstract_terms)
            if not extend_shared and not src_nd.scope_guard and skel_digest in seen_skeletons:
                continue
            if not extend_shared and not src_nd.scope_guard and transfer_mechanism is None:
                seen_skeletons.add(skel_digest)

            best_transfer: tuple[float, dict[str, str], list[str], list[float], bool] | None = None
            win_symbolic = None
            win_guard: list[dict[str, Any]] = []
            source_binding = theory._effective_role_map(src_nd, src_nd.domain)

            for perm in permutations(obs.feature_names, k):
                role_map = dict(zip(role_names, perm))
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
                            transfer_mechanism, role_map, fit_batches, extend_shared,
                        )
                    except (ArithmeticError, KeyError, ValueError, SyntaxError):
                        continue
                    if best_transfer is None or ratio < best_transfer[0]:
                        best_transfer = (ratio, role_map, transfer_terms, [], is_universal)
                        win_symbolic = fitted
                        win_guard = guard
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
                    # First evaluate inherited saturation denominator scale (`abstract_terms`) with refitted linear amplitude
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
                    # Parsimony shrinkage: retain inherited denominator scale unless free nonlinear `b` gives substantial gain
                    if mr_inh <= 0.35 and mr_inh <= 1.25 * max(mr_grid, 1e-4):
                        t_cal, w_cal, mr_cal = abstract_terms, w_inh, mr_inh
                    else:
                        t_cal, w_cal, mr_cal = t_grid, w_grid, mr_grid
                else:
                    # Regularize weakly when target samples are ultra-sparse (`n <= len(abstract_terms)`)
                    ridge_reg = 1e-3 if total_fit_rows <= len(abstract_terms) else 1e-8
                    w_cal, _, mr_cal = _fit_basis_across_batches(
                        abstract_terms,
                        fit_batches,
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
                    win_guard = guard

            if best_transfer is None or best_transfer[0] > 1.0:
                continue

            _, win_role_map, win_terms, win_weights, is_universal = best_transfer
            promote_shared = not extend_shared and not win_guard and is_universal and self.arm == "FullHegel"
            if (
                win_symbolic is None and not extend_shared and local_adequate
                and set(win_role_map.values()) != set(extract_basis_variables(local_terms))
            ):
                continue
            cand_th = theory.clone()
            demoted_target_nodes: list[TheoryNode] = []
            for old_t in ([] if win_guard else cand_th.active_nodes(obs.domain)):
                old_t.epistemic_status = "limiting_case"
                old_t.version += 1
                cand_th.upsert_node(old_t)
                demoted_target_nodes.append(theory.nodes[old_t.node_id])

            if extend_shared:
                # Extending a binding keeps the installed law and lets the candidate gate recheck its domains.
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
            elif promote_shared:
                # Universal dimensionless law with identical weights: promote 1 shared `abstract_principle` (`domain="*"`)!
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
                abs_node.lipschitz_bound = estimate_node_lipschitz_bound(
                    abs_node,
                    np.asarray(obs.x_rows, dtype=float),
                    obs.feature_names,
                    role_map=win_role_map,
                )
                cand_th.upsert_node(abs_node)
                primary_id = abs_id
                primary_node = abs_node
                parents_for_cert = [theory.nodes[src_nd.node_id], *demoted_target_nodes]
            else:
                # Scale-covariant wormhole lift: calibrated target `mid_mechanism` linked via `HorizontalWormholeEdge`
                target_id = self._next_node_id(theory, f"unify_{obs.domain}")
                for dt in demoted_target_nodes:
                    cand_th.nodes[dt.node_id].limiting_case_of = target_id
                    cand_th.upsert_node(cand_th.nodes[dt.node_id])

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
                        **({"require_scope_match": True} if win_guard else {}),
                    },
                )
                if win_symbolic is not None:
                    target_node.metadata.update(
                        symbolic_mechanism=win_symbolic.to_dict(), transferred_from=src_nd.node_id,
                    )
                target_node.lipschitz_bound = estimate_node_lipschitz_bound(
                    target_node,
                    np.asarray(obs.x_rows, dtype=float),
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
            and obl.observation.feature_names == obs.feature_names
            and obl.observation.x_rows
            and (obl.observation.is_interventional, obl.observation.intervened_var)
            == (obs.is_interventional, obs.intervened_var)
            and (obl.ever_validated or include_unresolved and obl.epistemic_status in {"unresolved", "refuted"})
        ] + [obs]

    def _propose_local_expressions(
        self, theory: GlobalTheoryState, obs: WorldObservation, diagnosis: ConflictDiagnosis,
    ) -> list[CandidateProposal]:
        """Give the local control and FullHegel the same domain-local expression search."""
        if self.arm not in {"EqualExprLocal", "FullHegel"} or obs.is_interventional or not obs.feature_names:
            return []
        batches = self._patch_batches(theory, obs, include_unresolved=True)
        active = theory.active_nodes(obs.domain)
        parent = theory.nodes.get(diagnosis.explanation_path[-1]) if diagnosis.explanation_path else None
        if parent is None or parent.domain != obs.domain:
            parent = active[0] if active else None
        if parent is None:
            linear_terms, _ = _select_initial_linear_basis(obs)
            if _fit_basis_across_batches(linear_terms, batches)[2] <= 1.0:
                return []
        rows = np.concatenate([np.asarray(batch.x_rows) for batch in batches])
        guard = [
            {"field": obs.feature_names[0], "op": ">=", "value": float(np.min(rows[:, 0]))},
        ]
        if parent is not None:
            guard = [*parent.scope_guard, *guard]

        proposals = []
        for terms, weights, ratio in _discover_generalized_basis_candidates(batches, obs.feature_names)[:3]:
            if (
                ratio > 1.0 or set(terms) <= {"1", *obs.feature_names}
                or (parent is not None and terms == parent.basis_terms)
            ):
                continue
            candidate = theory.clone()
            nid = self._next_node_id(theory, f"expr_{obs.domain}")
            node = TheoryNode(
                nid, obs.domain, "scoped_branch", f"Domain-local law: {' + '.join(terms)}",
                basis_terms=terms, weights=weights, scope_guard=guard,
                causal_parents=extract_basis_variables(terms), parent_node_ids=[parent.node_id] if parent else [],
                metadata={"created_step": obs.step_index, "tolerance": obs.tolerance},
            )
            candidate.upsert_node(node)
            proposals.append(CandidateProposal("Specialize", candidate, nid, list(node.parent_node_ids)))
        return proposals

    def _apply_external_patch(
        self, theory: GlobalTheoryState, obs: WorldObservation, diagnosis: ConflictDiagnosis,
        patch: TheoryPatch, initial_rmse: float,
    ) -> list[CandidateProposal]:
        action = patch.operation
        targets = patch.target_node_ids
        if action not in self.allowed_actions or action == "AcquireObservation":
            raise ValueError("Operation is outside the arm's capability matrix")
        if patch.domain and patch.domain != obs.domain:
            raise ValueError("Patch domain differs from the observation")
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
            if changes_structure or targets and (not path or targets != (path[-1],)):
                raise ValueError(f"{action} cannot change theory semantics")
            return [CandidateProposal(action, theory.clone(), path[-1] if path else "")]

        if action in {"AncestorReweight", "Unify", "Collapse", "Merge", "Rewire"}:
            if changes_structure or not targets:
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
        if any(node.domain != obs.domain for node in local_targets):
            raise ValueError(f"{action} requires domain-local targets")
        if action == "LocalRefit":
            if changes_structure or len(targets) != 1:
                raise ValueError("LocalRefit may only refit one existing node")
            return self._refit_external_target(theory, obs, local_targets[0])

        if action == "Specialize":
            local_nodes = theory.active_nodes(obs.domain)
            if len(targets) > 1 or (local_nodes and not targets) or not patch.proposed_guard:
                raise ValueError("Specialize requires a guarded child or a guarded first domain mechanism")
            if any(theory.nodes[nid].domain != obs.domain for nid in patch.requested_dependencies):
                raise ValueError("Specialize cannot introduce cross-domain dependencies")
        elif action in {"Generalize", "Reground"}:
            if not targets or set(targets) & set(patch.requested_dependencies):
                raise ValueError("Promotion requires explicit parents distinct from active dependencies")
            if action == "Reground" and (not obs.is_interventional or obs.intervened_var is None):
                raise ValueError("Reground requires declared interventional evidence")
        else:
            raise ValueError(f"Unsupported patch operation {action}")

        if not has_expression or (patch.proposed_expression and patch.basis_terms):
            raise ValueError("Provide one symbolic expression or a basis")
        role_map = dict(patch.feature_role_map)
        if set(role_map.values()) - set(obs.feature_names):
            raise ValueError("Role map references unavailable features")
        if any(not role.isidentifier() or (role in obs.feature_names and role != name)
               for role, name in role_map.items()):
            raise ValueError("Roles cannot overwrite observed features")
        if patch.basis_terms and (patch.linear_parameters or patch.nonlinear_parameters or patch.parameter_constraints):
            raise ValueError("Parameter declarations require a symbolic expression")
        if len(patch.basis_terms) > MAX_COMPACT_BASIS_TERMS:
            raise ValueError("Basis exceeds the compact promotion limit")

        batches = self._patch_batches(theory, obs, include_unresolved=action != "Specialize")
        guard = list(patch.proposed_guard or ())
        if action == "Specialize" and local_targets:
            parent = local_targets[0]
            inherited_roles = theory._effective_role_map(parent, obs.domain)
            guard_variables = extract_basis_variables([str(rule["field"]) for rule in parent.scope_guard])
            if any(role in role_map and role_map[role] != inherited_roles.get(role, role)
                   for role in {*inherited_roles, *guard_variables}):
                raise ValueError("Specialize cannot rebind inherited scope or feature roles")
            role_map = {**inherited_roles, **role_map}
            guard = [*parent.scope_guard, *guard]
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
        if not fit_batches or fit_batches[-1].evidence_id != obs.evidence_id:
            raise ValueError("Patch has no scope overlap with the incoming observation")

        metadata = {"tolerance": obs.tolerance, "created_step": obs.step_index}
        if patch.requested_dependencies:
            metadata["dependency_node_ids"] = list(patch.requested_dependencies)
        terms = list(patch.basis_terms)
        parameters: set[str] = set()
        if patch.proposed_expression:
            symbolic = SymbolicMechanism(
                patch.proposed_expression, patch.linear_parameters, patch.nonlinear_parameters,
                patch.parameter_constraints,
            )
            fitted = self._fit_symbolic_on_batches(symbolic, fit_batches, role_map)
            metadata["symbolic_mechanism"] = fitted.to_dict()
            terms, weights = [patch.proposed_expression], []
            parameters = set(patch.linear_parameters + patch.nonlinear_parameters)
        else:
            weights, _, ratio = _fit_basis_across_batches(terms, fit_batches, role_map)
            if not math.isfinite(ratio):
                raise ValueError("Basis could not be fitted")

        candidate = theory.clone()
        nid = self._next_node_id(theory, f"ext_{obs.domain}")
        if action != "Specialize":
            for target in targets:
                archived = candidate.nodes[target]
                archived.epistemic_status = "limiting_case"
                archived.limiting_case_of = nid
                archived.version += 1
                candidate.upsert_node(archived)
        node = TheoryNode(
            nid, obs.domain,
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
        candidate.upsert_node(node)
        candidate.validate_graph_integrity()
        proposal = CandidateProposal(action, candidate, nid, list(targets))
        if action in {"Generalize", "Reground"}:
            proposal.certificate = build_conservative_extension_certificate(
                action=action, prior_theory=theory, candidate_theory=candidate, candidate_node=node,
                parent_nodes=local_targets, domain_obligations=list(theory.obligations.values()),
                new_obs=obs, initial_new_rmse=initial_rmse,
            )
            if not proposal.certificate.approved:
                raise ValueError(proposal.certificate.reason)
        return [proposal]

    @staticmethod
    def _fit_symbolic_on_batches(
        mechanism: SymbolicMechanism, batches: list[WorldObservation], role_map: dict[str, str],
    ) -> SymbolicMechanism:
        roles = tuple(_symbolic_input_roles(mechanism))
        features = tuple(role_map.get(role, role) for role in roles)
        present = [batch for batch in batches if batch.x_rows]
        feature_names = batches[-1].feature_names
        if all(batch.feature_names == feature_names for batch in present):
            return fit_symbolic_mechanism(
                mechanism, feature_names,
                np.concatenate([np.asarray(batch.x_rows) for batch in present]),
                np.concatenate([np.asarray(batch.y_values) for batch in present]),
                feature_role_map=role_map,
            )
        parameters = set(mechanism.linear_parameters) | set(mechanism.nonlinear_parameters)
        if any(
            parameters.intersection(batch.feature_names) for batch in present
        ):
            raise ValueError("Symbolic parameters cannot shadow observed features")
        return fit_symbolic_mechanism(
            mechanism, roles,
            np.vstack([_observation_columns(batch, features) for batch in present]),
            np.concatenate([np.asarray(batch.y_values) for batch in present]),
        )

    def _refit_external_target(
        self, theory: GlobalTheoryState, obs: WorldObservation, target: TheoryNode,
    ) -> list[CandidateProposal]:
        if target.metadata.get("composition_mode") or target.metadata.get("structural_equations"):
            raise ValueError("External refit requires an independently parameterized target")
        candidate = theory.clone()
        node = candidate.nodes[target.node_id]
        batches = self._patch_batches(theory, obs, include_unresolved=False)
        role_map = candidate._effective_role_map(node, obs.domain)
        if node.metadata.get("symbolic_mechanism"):
            fitted = self._fit_symbolic_on_batches(
                SymbolicMechanism.from_dict(node.metadata["symbolic_mechanism"]), batches, role_map,
            )
            node.metadata["symbolic_mechanism"] = fitted.to_dict()
        else:
            weights, _, ratio = _fit_basis_across_batches(node.basis_terms, batches, role_map)
            if not math.isfinite(ratio):
                raise ValueError("Target parameters could not be refitted")
            node.weights = weights
        node.version += 1
        candidate.upsert_node(node)
        return [CandidateProposal("LocalRefit", candidate, node.node_id)]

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
        if self.external_proposer is None:
            return []
        public_state = theory.clone()
        public_state.verification_receipts = type(theory.verification_receipts)()
        raw = self.external_proposer(
            public_state, WorldObservation.from_dict(obs.to_dict()), deepcopy(diagnosis), deepcopy(blanket),
        )
        if raw is None:
            return []
        items = raw if isinstance(raw, list) else [raw]
        proposals: list[CandidateProposal] = []
        base = theory.theory_sha256()
        for item in items:
            try:
                if type(item) is TheoryPatch:
                    patch = TheoryPatch.from_dict(asdict(item))
                elif isinstance(item, dict):
                    patch = TheoryPatch.from_dict(item)
                else:
                    raise ValueError("External proposers may only return TheoryPatch")
                if patch.base_theory_sha256 != base:
                    raise ValueError("Patch base is stale")
                for proposal in self._apply_external_patch(theory, obs, diagnosis, patch, initial_rmse):
                    self._validate_external_delta(theory, proposal, patch)
                    proposals.append(proposal)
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
        if proposal.action == "NoChange" and not new_resolved:
            if diagnosis is None:
                initial = theory.explain_obligation(obs, update_ledger=False)
                diagnosis = self._diagnose_observation(theory, obs, initial)
            new_ev.epistemic_status = "noise_compatible" if diagnosis.conflict_kind == "noise_only" else "unresolved"
        reverified[obs.evidence_id] = results[obs.evidence_id] = new_ev
        proposal.reverified_obligations = reverified
        proposal.verification_results = results
        proposal.new_rmse = new_ev.residual_rmse
        proposal.history_loss = float(np.mean(hist_ratios)) if hist_ratios else 0.0
        proposal.unresolved_loss = float(np.mean(unresolved_ratios)) if unresolved_ratios else 0.0
        proposal.new_loss = self._normalized_obligation_loss(new_ev)
        proposal.mdl_bits = cand_th.total_mdl_bits()
        proposal.objective_score = (
            proposal.history_loss + 0.75 * proposal.unresolved_loss + proposal.new_loss
            + self.lambda_mdl * proposal.mdl_bits + self.mu_cost * INTRINSIC_ACTION_COSTS[proposal.action]
        )

        if certificate_failure or retention_failure:
            return reject(certificate_failure or retention_failure)
        if not new_resolved and proposal.action != "NoChange":
            return reject(f"new_contradiction_unresolved:{new_ev.execution_status}:{new_ev.residual_rmse:.6f}")
        proposal.gate_passed = True
        proposal.gate_reason = "ok"
        return proposal

    @staticmethod
    def _normalized_obligation_loss(obligation: ExplanationObligation) -> float:
        if obligation.execution_status != "VALID_IN_SCOPE" or not obligation.explanation_path:
            return 4.0
        return min(4.0, obligation.residual_rmse / obligation.tolerance)

    # ------------------------------------------------------------------
    # Active Disambiguation (`AcquireObservation`)
    # ------------------------------------------------------------------

    @staticmethod
    def _proposal_structure(proposal: CandidateProposal) -> tuple[Any, ...]:
        node = proposal.candidate_theory.nodes.get(proposal.primary_node_id)
        if node is None:
            return (proposal.action,)
        variables, _, skeleton = canonicalize_basis_skeleton(node.basis_terms)
        return (
            proposal.action,
            node.domain,
            tuple(variables),
            skeleton,
            tuple(node.causal_parents),
            tuple(node.causal_edges),
            canonical_json_hash(node.to_dict()["metadata"].get("structural_equations")),
            node.guard_digest(),
            canonical_json_hash(node.feature_role_map),
            canonical_json_hash(node.metadata.get("domain_role_maps", {})),
        )

    @staticmethod
    def _winner_key(proposal: CandidateProposal) -> tuple[float, float]:
        return proposal.objective_score, INTRINSIC_ACTION_COSTS.get(proposal.action, 1.0)

    def _tied_candidate_pair(
        self, valid_proposals: list[CandidateProposal]
    ) -> tuple[CandidateProposal, CandidateProposal] | None:
        if len(valid_proposals) < 2:
            return None
        ranked = sorted(valid_proposals, key=self._winner_key)
        winner = ranked[0]
        winner_structure = self._proposal_structure(winner)[1:]
        for other in ranked[1:]:
            if self._proposal_structure(other)[1:] == winner_structure:
                continue
            loss_gap = abs((winner.history_loss + winner.new_loss) - (other.history_loss + other.new_loss))
            score_gap = abs(winner.objective_score - other.objective_score)
            if loss_gap < self.tie_margin and score_gap < self.tie_margin * 1.5:
                return winner, other
            break
        return None

    def _maybe_disambiguate_tied_candidates(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        valid_proposals: list[CandidateProposal],
    ) -> tuple[WorldObservation, ExplanationObligation] | None:
        """Query maximal disagreement between the two leading distinct explanations."""
        if "AcquireObservation" not in self.allowed_actions or self.active_query_oracle is None:
            return None
        tied = self._tied_candidate_pair(valid_proposals)
        if tied is None:
            return None
        c1, c2 = tied
        n1 = c1.candidate_theory.nodes.get(c1.primary_node_id)
        vars_1 = tuple(extract_basis_variables(n1.basis_terms)) if n1 else ()

        # Construct deterministic query pool spanning and moderately extending observed domain range
        dom_batches = [
            obl.observation
            for obl in theory.obligations.values()
            if obl.domain == obs.domain and obl.observation.x_rows
            and obl.observation.feature_names == obs.feature_names
        ]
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
            return None
        with np.errstate(over="ignore", invalid="ignore"):
            disagreement = np.abs(np.asarray(pred1.values)[usable] - np.asarray(pred2.values)[usable])
        if float(np.max(disagreement)) < 2.2 * obs.tolerance:
            return None

        top_indices = usable[np.argsort(disagreement)[::-1][:6]]
        query_x = [tuple(float(v) for v in pool_rows[idx]) for idx in top_indices]
        theory.verification_receipts.record(
            "active_query", evidence_id=obs.evidence_id, compared_rows=len(query_x),
            candidate_id=c1.primary_node_id, alternative_id=c2.primary_node_id,
        )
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

        if initial_rmse <= obs.tolerance and diagnosis.explanation_path:
            # Already within tolerance; only `Reuse` and optional `Collapse` compete
            if self.arm in {"WormholeDAG", "FullHegel"} and len(obs.x_rows) <= len(obs.feature_names) + 2:
                proposals.extend(
                    self._propose_unify(theory, obs, initial_rmse, symbolic_only=self.arm == "FullHegel")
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
        proposals.extend(self._propose_reground(theory, obs, initial_rmse))
        proposals.extend(self._propose_unify(theory, obs, initial_rmse))
        proposals.extend(self._propose_merge_and_rewire(theory, obs, diagnosis.explanation_path))
        proposals.extend(self._propose_from_external_hook(theory, obs, diagnosis, pre_blanket, initial_rmse))
        return proposals

    def hegel_step(self, theory: GlobalTheoryState, obs: WorldObservation) -> M11StepReport:
        """Execute one full atomic dialectical theory revision step on `(theory, obs)`."""
        t_start = time.perf_counter()
        obs = theory.append_observation(obs).observation
        with RevisionTransaction(theory) as tx:
            return self._revise_in_transaction(theory, obs, tx, t_start)

    def _revise_in_transaction(
        self,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        tx: RevisionTransaction,
        t_start: float,
    ) -> M11StepReport:
        theory.validate_graph_integrity()
        init_obl = theory.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
        initial_rmse = (init_obl.residual_rmse if init_obl.execution_status == "VALID_IN_SCOPE" else float("inf"))

        diagnosis = self._diagnose_observation(theory, obs, init_obl)
        pre_blanket = DynamicRevisionBlanket.discover_blanket(
            theory, obs, explanation_path=diagnosis.explanation_path, diagnosis=diagnosis,
        )

        evaluated = [
            self.evaluate_candidate(theory, obs, proposal, diagnosis=diagnosis)
            for proposal in self._collect_all_proposals(theory, obs, diagnosis, pre_blanket, initial_rmse)
        ] if obs.x_rows else []
        valid = [proposal for proposal in evaluated if proposal.gate_passed]
        pre_query_tie = self._tied_candidate_pair(valid)
        previous_winner = min(valid, key=self._winner_key) if valid else None
        existing_query = theory.obligations.get(f"{obs.evidence_id}_active_query")
        query_obs = existing_query.observation if existing_query is not None else None
        active_queries_issued = 0
        if query_obs is None:
            query_bundle = self._maybe_disambiguate_tied_candidates(theory, obs, valid)
            if query_bundle is not None:
                query_obs, _ = query_bundle
                theory.append_observation(query_obs)
                active_queries_issued = 1
                for proposed in valid:
                    theory.verification_receipts.record(
                        "rejected_candidate_work", evidence_id=obs.evidence_id,
                        candidate_id=proposed.primary_node_id, stage="superseded_after_query",
                    )
                evaluated = [
                    self.evaluate_candidate(theory, obs, proposal, diagnosis=diagnosis)
                    for proposal in self._collect_all_proposals(
                        theory, obs, diagnosis, pre_blanket, initial_rmse
                    )
                ]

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
        query_changed_winner = False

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
            )

        winner = min(valid, key=self._winner_key)
        if active_queries_issued and query_obs is not None and previous_winner is not None:
            query_changed_winner = self._proposal_structure(winner)[1:] != self._proposal_structure(previous_winner)[1:]
            if not query_changed_winner and pre_query_tie is not None:
                old_winner, old_alternative = pre_query_tie
                winning_check = old_winner.candidate_theory.explain_obligation(query_obs, update_ledger=False)
                alternative_check = old_alternative.candidate_theory.explain_obligation(query_obs, update_ledger=False)
                query_changed_winner = (
                    _observation_passed(winning_check) and (
                        not _observation_passed(alternative_check)
                        or alternative_check.residual_rmse - winning_check.residual_rmse > self.tie_margin * query_obs.tolerance
                    )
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

        cert_dict: dict[str, Any] | None = None
        if winner.certificate is not None:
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
                    "query_changed_winner": query_changed_winner,
                }
            )

        win_th.next_candidate_seq = theory.next_candidate_seq
        win_th.validate_graph_integrity()
        theory.restore(win_th._snapshot_for_revision())
        for cert in list(theory.certificates):
            if cert.candidate_node_id in theory.obligations[obs.evidence_id].explanation_path:
                self.verify_new_case(theory, cert, obs)
        tx.commit()

        final_obl = theory.obligations[obs.evidence_id]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0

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
        )
