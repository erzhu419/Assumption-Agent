"""M11.1 — Contradiction Engine & Dynamic Revision Blanket (`B_edit <= B_verify <= B_inspect`).

Implements:
  1. `ContradictionEngine.diagnose`: Zero-leakage conflict attribution purely from observables,
     residuals, feature statistics, and active theory graph structure (`noise_only`,
     `parametric_shift`, `localized_regime_exception`, `shared_ancestor_failure`,
     `interventional_causal_refutation`, `cross_domain_unification_opportunity`,
     `multi_branch_generalization_opportunity`).
  2. `DynamicRevisionBlanket`: Multi-directional conflict propagation (upward ancestors,
     downward dependents, lateral wormholes) integrating M6 `is_d_separated_dag` with Pearl
     graph mutilation, Triangle-Inequality Lipschitz boundary certificates, and O(1) incremental
     obligation certificate reuse with 0% false negatives vs full brute-force re-verification.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import permutations
import math
from typing import Any

import numpy as np

from .m6_causal_wormhole_sandbox import is_d_separated_dag, partial_corr_xy_given_z
from .m11_contracts import (
    ExplanationObligation,
    RevisionBlanketResult,
    TheoryNode,
    WorldObservation,
)
from .m11_theory_state import (
    GlobalTheoryState,
    canonicalize_basis_skeleton,
    evaluate_basis_matrix,
    evaluate_scope_guard_mask,
    extract_basis_variables,
)


M11_CONFLICT_CAUSES: tuple[str, ...] = (
    "noise_only",
    "parametric_shift",
    "localized_regime_exception",
    "shared_ancestor_failure",
    "interventional_causal_refutation",
    "cross_domain_unification_opportunity",
    "multi_branch_generalization_opportunity",
)


@dataclass
class ConflictDiagnosis:
    """Zero-oracle attribution of an empirical residual contradiction."""

    conflict_kind: str
    residual_rmse: float
    tolerance: float
    explanation_path: list[str]
    recommended_actions: list[str] = field(default_factory=list)
    candidate_causes: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _ols_fit_rmse_and_r2(design: np.ndarray, y: np.ndarray, ridge: float = 1e-8) -> tuple[np.ndarray, float, float]:
    n, p = design.shape
    if n == 0 or p == 0:
        rmse = float(np.sqrt(np.mean(y**2))) if n > 0 else 0.0
        return np.zeros(p, dtype=float), rmse, 0.0
    gram = design.T @ design + ridge * np.eye(p, dtype=float)
    rhs = design.T @ y
    try:
        w = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(design, y, rcond=None)[0]
    pred = design @ w
    resid = y - pred
    rmse = float(np.sqrt(np.mean(resid**2)))
    tot_var = float(np.sum((y - float(np.mean(y))) ** 2))
    res_var = float(np.sum(resid**2))
    r2 = 0.0 if tot_var < 1e-12 else max(0.0, 1.0 - res_var / tot_var)
    return w, rmse, r2


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return 0.0
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


class ContradictionEngine:
    """Classifies empirical contradictions strictly from observables, residuals, and active theory graph."""

    @staticmethod
    def _is_unstructured_noise(
        x_arr: np.ndarray,
        resid: np.ndarray,
        rmse: float,
        obs: WorldObservation,
        has_active_model: bool,
    ) -> tuple[bool, dict[str, float]]:
        n = resid.size
        if rmse <= obs.tolerance + 1e-12:
            return True, {"mean_t_stat": 0.0, "max_quad_f_stat": 0.0, "max_split_t_stat": 0.0}
        if not has_active_model or n < 8:
            return False, {}

        # 1. Plausible noise magnitude ceiling
        if obs.noise_std_hint is not None:
            if rmse > max(obs.tolerance, 2.35 * float(obs.noise_std_hint)):
                return False, {"reason_code": 1.0}
        elif rmse > 2.60 * obs.tolerance:
            return False, {"reason_code": 1.0}

        # 2. Zero-mean bias t-statistic
        std_r = float(np.std(resid, ddof=1)) if n > 1 else 0.0
        mean_t = abs(float(np.mean(resid))) / (std_r / math.sqrt(n) + 1e-9)
        if mean_t > 2.75:
            return False, {"mean_t_stat": mean_t}

        # 3. Smooth polynomial explainability (`[1, x_j, x_j^2]`) & regime-split Welch t-test
        max_f_stat = 0.0
        max_split_t = 0.0
        n_cols = x_arr.shape[1] if x_arr.ndim == 2 else 0
        for j in range(n_cols):
            xj = x_arr[:, j]
            if float(np.std(xj)) < 1e-12:
                continue
            xj_norm = (xj - float(np.mean(xj))) / (float(np.std(xj)) + 1e-9)
            phi = np.column_stack([np.ones(n), xj_norm, xj_norm**2])
            _, _, r2 = _ols_fit_rmse_and_r2(phi, resid)
            df2 = max(1, n - 3)
            f_stat = (r2 / 2.0) / max((1.0 - r2) / df2, 1e-9)
            max_f_stat = max(max_f_stat, f_stat)

            order = np.argsort(xj)
            r_sorted = resid[order]
            for frac in (0.25, 0.50, 0.75):
                cut = int(round(frac * n))
                if cut < 4 or (n - cut) < 4:
                    continue
                left, right = r_sorted[:cut], r_sorted[cut:]
                se = math.sqrt(
                    float(np.var(left, ddof=1)) / left.size + float(np.var(right, ddof=1)) / right.size + 1e-12
                )
                split_t = abs(float(np.mean(left) - np.mean(right))) / se
                max_split_t = max(max_split_t, split_t)

        # 4. Pairwise bilinear interaction correlation check
        max_inter_t = 0.0
        if n_cols >= 2:
            for i in range(min(n_cols, 4)):
                for j in range(i + 1, min(n_cols, 4)):
                    prod = x_arr[:, i] * x_arr[:, j]
                    c = abs(_safe_corr(resid, prod))
                    inter_t = c * math.sqrt(max(1, n - 2)) / math.sqrt(max(1e-9, 1.0 - c**2))
                    max_inter_t = max(max_inter_t, inter_t)

        f_crit = 5.4 if n >= 20 else 6.8
        is_noise = (max_f_stat < f_crit) and (max_split_t < 3.15) and (max_inter_t < 3.0)
        return is_noise, {
            "mean_t_stat": round(mean_t, 4),
            "max_quad_f_stat": round(max_f_stat, 4),
            "max_split_t_stat": round(max_split_t, 4),
            "max_interaction_t_stat": round(max_inter_t, 4),
        }

    @staticmethod
    def _find_cross_domain_matches(
        theory: GlobalTheoryState,
        obs: WorldObservation,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
    ) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        n_feats = len(obs.feature_names)
        if n_feats == 0 or x_arr.shape[0] == 0:
            return matches

        seen_digests: set[str] = set()
        for nd in theory.active_nodes():
            if nd.domain == obs.domain or not nd.basis_terms:
                continue
            src_vars, abstract_terms, skel_digest = canonicalize_basis_skeleton(nd.basis_terms)
            k = len(src_vars)
            if k == 0 or k > n_feats or k > 4 or skel_digest in seen_digests:
                continue
            seen_digests.add(skel_digest)
            best_perm_rmse = float("inf")
            best_role_map: dict[str, str] = {}
            for perm in permutations(obs.feature_names, k):
                role_map = {f"__r{idx}": fname for idx, fname in enumerate(perm)}
                try:
                    design = evaluate_basis_matrix(abstract_terms, obs.feature_names, x_arr, feature_role_map=role_map)
                    _, fit_rmse, _ = _ols_fit_rmse_and_r2(design, y_arr)
                except (KeyError, ValueError):
                    continue
                if fit_rmse < best_perm_rmse:
                    best_perm_rmse = fit_rmse
                    best_role_map = role_map
            if best_perm_rmse <= obs.tolerance * 1.10:
                matches.append(
                    {
                        "source_node_id": nd.node_id,
                        "source_domain": nd.domain,
                        "skeleton_digest": skel_digest,
                        "best_rmse": round(best_perm_rmse, 6),
                        "role_map": best_role_map,
                    }
                )
        matches.sort(key=lambda item: float(item["best_rmse"]))
        return matches

    @classmethod
    def diagnose(
        cls,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        y_pred: np.ndarray | None = None,
        explanation_path: list[str] | None = None,
    ) -> ConflictDiagnosis:
        """Diagnose why `obs` conflicts with `theory` without accessing any hidden world metadata."""
        if y_pred is None or explanation_path is None:
            y_pred_calc, path_calc, _ = theory.predict_observation(obs)
            if y_pred is None:
                y_pred = y_pred_calc
            if explanation_path is None:
                explanation_path = path_calc

        x_arr = np.asarray(obs.x_rows, dtype=float)
        if x_arr.ndim == 1:
            x_arr = x_arr.reshape(1, -1) if len(obs.feature_names) > 0 else x_arr.reshape(-1, 1)
        y_arr = np.asarray(obs.y_values, dtype=float)
        resid = y_arr - y_pred
        rmse = float(np.sqrt(np.mean(resid**2))) if resid.size > 0 else 0.0

        # 1. Pure noise / already within tolerance
        is_noise, noise_stats = cls._is_unstructured_noise(
            x_arr=x_arr,
            resid=resid,
            rmse=rmse,
            obs=obs,
            has_active_model=bool(explanation_path),
        )
        if is_noise:
            action = "Reuse" if rmse <= obs.tolerance + 1e-12 else "NoChange"
            return ConflictDiagnosis(
                conflict_kind="noise_only",
                residual_rmse=rmse,
                tolerance=obs.tolerance,
                explanation_path=list(explanation_path),
                recommended_actions=[action],
                candidate_causes=["noise_only"],
                diagnostics=noise_stats,
            )

        # 2. Interventional causal refutation (`do(X)` breaks observational correlation)
        if obs.is_interventional and obs.intervened_var is not None and obs.intervened_var in obs.feature_names:
            int_idx = obs.feature_names.index(obs.intervened_var)
            x_int = x_arr[:, int_idx]
            active_uses_intervened = False
            for nid in explanation_path:
                nd = theory.nodes.get(nid)
                if nd is None:
                    continue
                used_vars = set(nd.causal_parents) | set(extract_basis_variables(nd.basis_terms))
                scm_vars = set((nd.metadata.get("structural_equations") or {}).keys())
                if obs.intervened_var in used_vars or obs.intervened_var in scm_vars:
                    active_uses_intervened = True
                    break

            pcorr_by_z: dict[str, float] = {}
            corr_by_z: dict[str, float] = {}
            for j, fname in enumerate(obs.feature_names):
                if fname == obs.intervened_var:
                    continue
                zj = x_arr[:, j]
                corr_by_z[fname] = round(_safe_corr(zj, y_arr), 4)
                if x_arr.shape[0] >= 5:
                    pcorr_by_z[fname] = round(partial_corr_xy_given_z(zj, y_arr, x_int), 4)

            strong_alt = [
                z_name
                for z_name in corr_by_z
                if abs(corr_by_z[z_name]) >= 0.30 or abs(pcorr_by_z.get(z_name, 0.0)) >= 0.30
            ]
            if active_uses_intervened and (strong_alt or abs(_safe_corr(x_int, y_arr)) < 0.25):
                return ConflictDiagnosis(
                    conflict_kind="interventional_causal_refutation",
                    residual_rmse=rmse,
                    tolerance=obs.tolerance,
                    explanation_path=list(explanation_path),
                    recommended_actions=["Reground", "Generalize", "LocalRefit"],
                    candidate_causes=["interventional_causal_refutation"],
                    diagnostics={
                        "intervened_var": obs.intervened_var,
                        "candidate_causal_parents": strong_alt,
                        "corr_with_y": corr_by_z,
                        "partial_corr_z_y_given_intervened": pcorr_by_z,
                    },
                )

        # 3. Cross-domain unification opportunity (especially when current domain is new or lacks nonlinear law)
        cross_matches = cls._find_cross_domain_matches(theory, obs, x_arr, y_arr)
        domain_active = theory.active_nodes(obs.domain)
        if cross_matches and (
            not domain_active
            or len(cross_matches[0].get("role_map", {})) >= 1
            and any("*" in t or "/" in t for t in theory.nodes[cross_matches[0]["source_node_id"]].basis_terms)
        ):
            return ConflictDiagnosis(
                conflict_kind="cross_domain_unification_opportunity",
                residual_rmse=rmse,
                tolerance=obs.tolerance,
                explanation_path=list(explanation_path),
                recommended_actions=["Unify", "Generalize", "LocalRefit"],
                candidate_causes=["cross_domain_unification_opportunity"],
                diagnostics={"cross_domain_matches": cross_matches[:3]},
            )

        # 4. Shared ancestor failure across multiple branches / multi-layer path
        if explanation_path:
            for anc_id in explanation_path[:-1]:
                anc = theory.nodes.get(anc_id)
                if anc is None or not anc.basis_terms:
                    continue
                role_map = theory._effective_role_map(anc, obs.domain)
                try:
                    phi_anc = evaluate_basis_matrix(anc.basis_terms, obs.feature_names, x_arr, feature_role_map=role_map)
                    _, _, r2_anc = _ols_fit_rmse_and_r2(phi_anc, resid)
                except (KeyError, ValueError):
                    r2_anc = 0.0
                if r2_anc >= 0.65 and (len(anc.child_node_ids) >= 2 or len(anc.wormhole_peer_ids) >= 1 or len(explanation_path) >= 2):
                    return ConflictDiagnosis(
                        conflict_kind="shared_ancestor_failure",
                        residual_rmse=rmse,
                        tolerance=obs.tolerance,
                        explanation_path=list(explanation_path),
                        recommended_actions=["AncestorReweight", "Generalize", "LocalRefit"],
                        candidate_causes=["shared_ancestor_failure"],
                        diagnostics={"ancestor_node_id": anc_id, "residual_r2_on_ancestor_basis": round(r2_anc, 4)},
                    )

        # 5. Parametric shift: existing active node's basis spans historical + new obligations jointly
        if explanation_path:
            leaf = theory.nodes.get(explanation_path[-1])
            if leaf is not None and leaf.basis_terms:
                role_map = theory._effective_role_map(leaf, obs.domain)
                hist_obls = [
                    obl
                    for obl in theory.obligations.values()
                    if obl.evidence_id != obs.evidence_id
                    and obl.domain == obs.domain
                    and obl.epistemic_status in {"explained", "reinterpreted"}
                    and leaf.node_id in obl.explanation_path
                ]
                try:
                    x_blocks = [np.asarray(obl.observation.x_rows, dtype=float) for obl in hist_obls] + [x_arr]
                    y_blocks = [np.asarray(obl.observation.y_values, dtype=float) for obl in hist_obls] + [y_arr]
                    x_joint = np.vstack(x_blocks)
                    y_joint = np.concatenate(y_blocks)
                    phi_joint = evaluate_basis_matrix(
                        leaf.basis_terms,
                        obs.feature_names,
                        x_joint,
                        feature_role_map=role_map,
                    )
                    w_joint, _, r2_joint = _ols_fit_rmse_and_r2(phi_joint, y_joint)
                    obs_fit_rmse = float(
                        np.sqrt(
                            np.mean(
                                (
                                    y_arr
                                    - evaluate_basis_matrix(
                                        leaf.basis_terms, obs.feature_names, x_arr, feature_role_map=role_map
                                    )
                                    @ w_joint
                                )
                                ** 2
                            )
                        )
                    )
                    hist_ok = all(
                        float(
                            np.sqrt(
                                np.mean(
                                    (
                                        np.asarray(obl.observation.y_values, dtype=float)
                                        - evaluate_basis_matrix(
                                            leaf.basis_terms,
                                            obl.observation.feature_names,
                                            obl.observation.x_rows,
                                            feature_role_map=role_map,
                                        )
                                        @ w_joint
                                    )
                                    ** 2
                                )
                            )
                        )
                        <= obl.tolerance * 1.05
                        for obl in hist_obls
                    )
                except (KeyError, ValueError):
                    obs_fit_rmse = float("inf")
                    hist_ok = False
                    r2_joint = 0.0

                if hist_ok and obs_fit_rmse <= obs.tolerance * 1.05:
                    return ConflictDiagnosis(
                        conflict_kind="parametric_shift",
                        residual_rmse=rmse,
                        tolerance=obs.tolerance,
                        explanation_path=list(explanation_path),
                        recommended_actions=["LocalRefit", "AncestorReweight"],
                        candidate_causes=["parametric_shift"],
                        diagnostics={"joint_refit_obs_rmse": round(obs_fit_rmse, 6), "joint_r2": round(r2_joint, 4)},
                    )

        # 6. Multi-branch generalization opportunity vs localized regime exception
        scoped_branches = [nd for nd in domain_active if nd.layer_role == "scoped_branch"]
        if len(scoped_branches) >= 2:
            return ConflictDiagnosis(
                conflict_kind="multi_branch_generalization_opportunity",
                residual_rmse=rmse,
                tolerance=obs.tolerance,
                explanation_path=list(explanation_path),
                recommended_actions=["Generalize", "Collapse", "Specialize"],
                candidate_causes=["multi_branch_generalization_opportunity", "localized_regime_exception"],
                diagnostics={"active_scoped_branches": len(scoped_branches)},
            )

        # Check within-batch or pooled-domain regime concentration of residual
        max_var_reduction = 0.0
        best_split_feature = ""
        sq_err = resid**2
        total_sq_var = float(np.var(sq_err)) if sq_err.size > 1 else 0.0
        for j, fname in enumerate(obs.feature_names):
            xj = x_arr[:, j]
            if xj.size < 4 or float(np.std(xj)) < 1e-12:
                continue
            for q in (0.25, 0.50, 0.75):
                thr = float(np.quantile(xj, q))
                left_m = xj <= thr
                right_m = ~left_m
                if int(np.sum(left_m)) < 2 or int(np.sum(right_m)) < 2 or total_sq_var < 1e-12:
                    continue
                weighted_var = (
                    float(np.sum(left_m)) * float(np.var(sq_err[left_m]))
                    + float(np.sum(right_m)) * float(np.var(sq_err[right_m]))
                ) / float(xj.size)
                red = max(0.0, 1.0 - weighted_var / total_sq_var)
                if red > max_var_reduction:
                    max_var_reduction = red
                    best_split_feature = fname

        # Also check whether new batch occupies a shifted coordinate interval relative to historical domain obligations
        disjoint_regime = False
        hist_domain_obls = [
            obl
            for obl in theory.obligations.values()
            if obl.domain == obs.domain and obl.evidence_id != obs.evidence_id and obl.observation.x_rows
        ]
        if hist_domain_obls and x_arr.shape[0] > 0:
            x_hist = np.vstack([np.asarray(obl.observation.x_rows, dtype=float) for obl in hist_domain_obls])
            if x_hist.shape[1] == x_arr.shape[1]:
                for j in range(x_arr.shape[1]):
                    h_min, h_max = float(np.min(x_hist[:, j])), float(np.max(x_hist[:, j]))
                    n_min, n_max = float(np.min(x_arr[:, j])), float(np.max(x_arr[:, j]))
                    if n_min > h_max or n_max < h_min:
                        disjoint_regime = True
                        if not best_split_feature:
                            best_split_feature = obs.feature_names[j]
                        break

        if explanation_path and (max_var_reduction >= 0.35 or disjoint_regime):
            return ConflictDiagnosis(
                conflict_kind="localized_regime_exception",
                residual_rmse=rmse,
                tolerance=obs.tolerance,
                explanation_path=list(explanation_path),
                recommended_actions=["Specialize", "Generalize", "LocalRefit"],
                candidate_causes=["localized_regime_exception", "multi_branch_generalization_opportunity"],
                diagnostics={
                    "max_split_var_reduction": round(max_var_reduction, 4),
                    "disjoint_regime": disjoint_regime,
                    "split_feature": best_split_feature,
                },
            )

        if not explanation_path:
            # Brand-new domain with no active mechanism yet: test whether linear basis suffices
            phi_lin = np.column_stack([np.ones(x_arr.shape[0]), x_arr]) if x_arr.size > 0 else np.ones((y_arr.size, 1))
            _, lin_rmse, _ = _ols_fit_rmse_and_r2(phi_lin, y_arr)
            if lin_rmse <= obs.tolerance * 1.05:
                return ConflictDiagnosis(
                    conflict_kind="parametric_shift",
                    residual_rmse=rmse,
                    tolerance=obs.tolerance,
                    explanation_path=[],
                    recommended_actions=["LocalRefit", "Unify"],
                    candidate_causes=["parametric_shift"],
                    diagnostics={"initial_linear_fit_rmse": round(lin_rmse, 6)},
                )

        return ConflictDiagnosis(
            conflict_kind="multi_branch_generalization_opportunity",
            residual_rmse=rmse,
            tolerance=obs.tolerance,
            explanation_path=list(explanation_path),
            recommended_actions=["Generalize", "Specialize", "LocalRefit"],
            candidate_causes=["multi_branch_generalization_opportunity"],
            diagnostics={"max_split_var_reduction": round(max_var_reduction, 4)},
        )


class DynamicRevisionBlanket:
    """Computes `B_edit <= B_verify <= B_inspect` with M6 d-separation, Lipschitz boundaries & cert reuse."""

    @staticmethod
    def _extract_wormhole_interface_vars(
        theory: GlobalTheoryState,
        u: TheoryNode,
        v: TheoryNode,
    ) -> tuple[set[str], float]:
        # Check explicit metadata first
        pair_meta = (u.metadata.get("wormhole_interfaces") or {}).get(v.node_id)
        if isinstance(pair_meta, dict):
            vars_u = {str(x) for x in pair_meta.get("interface_vars", ())}
            lip = float(pair_meta.get("lipschitz_factor", 1.0))
            return vars_u, lip

        if "wormhole_interface_vars" in v.metadata:
            return {str(x) for x in v.metadata["wormhole_interface_vars"]}, float(v.lipschitz_bound)

        # Check PhilosophicalForest HorizontalWormholeEdge registry
        for wh in theory.forest.horizontal_wormhole_edges.values():
            a_id, b_id = wh.get("node_a_id"), wh.get("node_b_id")
            if {a_id, b_id} == {u.node_id, v.node_id}:
                rmap = (wh.get("role_and_observation_map") or {}).get("feature_role_map") or {}
                lip = float(wh.get("lipschitz_factor", 1.0))
                if a_id == u.node_id:
                    return {str(k) for k in rmap.keys()}, lip
                return {str(val) for val in rmap.values()}, lip

        return set(), float(v.lipschitz_bound)

    @classmethod
    def _is_stopped_by_d_separation(
        cls,
        theory: GlobalTheoryState,
        u: TheoryNode,
        v: TheoryNode,
        *,
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> bool:
        if not u.causal_edges:
            return False
        interface_vars, _ = cls._extract_wormhole_interface_vars(theory, u, v)
        if not interface_vars:
            return False

        perturbed_vars = {str(x) for x in u.metadata.get("perturbed_vars", ())}
        if not perturbed_vars:
            if is_interventional and intervened_var:
                perturbed_vars = {intervened_var}
            else:
                perturbed_vars = set(u.causal_parents) or set(extract_basis_variables(u.basis_terms))
        if not perturbed_vars:
            return False

        conditioned_vars = {str(x) for x in u.metadata.get("conditioned_vars", ())}
        edges = [
            (src, dst)
            for src, dst in u.causal_edges
            if not (is_interventional and intervened_var is not None and dst == intervened_var)
        ]
        return is_d_separated_dag(
            edges=edges,
            source_vars=perturbed_vars,
            target_vars=interface_vars,
            conditioned_vars=conditioned_vars,
        )

    @staticmethod
    def _validated_slack_for_node(theory: GlobalTheoryState, node_id: str) -> float:
        obls = [
            obl
            for obl in theory.obligations.values()
            if node_id in obl.bound_node_versions and obl.epistemic_status in {"explained", "reinterpreted"}
        ]
        if not obls:
            nd = theory.nodes.get(node_id)
            return float(nd.metadata.get("tolerance", 0.10)) if nd is not None else 0.10
        return float(min(max(0.0, obl.tolerance - obl.residual_rmse) for obl in obls))

    @classmethod
    def discover_blanket(
        cls,
        theory: GlobalTheoryState,
        obs: WorldObservation,
        explanation_path: list[str] | None = None,
        diagnosis: ConflictDiagnosis | None = None,
        perturbation_bound: float | None = None,
    ) -> RevisionBlanketResult:
        """Discover pre-revision structural blanket around conflicted `explanation_path`."""
        if explanation_path is None:
            _, explanation_path, _ = theory.predict_observation(obs)

        seed_nodes = [nid for nid in explanation_path if nid in theory.nodes]
        if not seed_nodes:
            seed_nodes = [nd.node_id for nd in theory.active_nodes(obs.domain)]

        if diagnosis is not None and diagnosis.conflict_kind == "shared_ancestor_failure" and len(seed_nodes) >= 2:
            b_edit_set: set[str] = {seed_nodes[0]}
        elif diagnosis is not None and diagnosis.conflict_kind == "multi_branch_generalization_opportunity":
            b_edit_set = {nd.node_id for nd in theory.active_nodes(obs.domain)} | set(seed_nodes)
        else:
            b_edit_set = set(seed_nodes)

        b_verify_set: set[str] = set(b_edit_set)
        b_inspect_set: set[str] = set(b_edit_set)
        b_boundary_set: set[str] = set()
        d_sep_stopped: set[str] = set()
        boundary_certs: dict[str, dict[str, Any]] = {}

        # ATMS-memoized directional BFS across parents, children, and lateral wormhole peers
        visited: set[str] = set(b_edit_set)
        queue: deque[tuple[str, float | None]] = deque((nid, perturbation_bound) for nid in sorted(b_edit_set))

        while queue:
            cur_id, cur_eps = queue.popleft()
            cur_nd = theory.nodes.get(cur_id)
            if cur_nd is None:
                continue

            # Inspect parents (upward premise tracing)
            for pid in cur_nd.parent_node_ids:
                if pid not in theory.nodes:
                    continue
                b_inspect_set.add(pid)
                if pid not in visited and diagnosis is not None and diagnosis.conflict_kind in {
                    "shared_ancestor_failure",
                    "multi_branch_generalization_opportunity",
                    "interventional_causal_refutation",
                }:
                    visited.add(pid)
                    b_verify_set.add(pid)
                    queue.append((pid, cur_eps))

            # Inspect children (downward consequence tracing) and wormhole peers (lateral tracing)
            neighbors: list[tuple[str, bool]] = [(cid, False) for cid in cur_nd.child_node_ids] + [
                (wid, True) for wid in cur_nd.wormhole_peer_ids
            ]
            for nbr_id, is_wormhole in neighbors:
                if nbr_id not in theory.nodes:
                    continue
                nbr_nd = theory.nodes[nbr_id]
                b_inspect_set.add(nbr_id)
                if nbr_id in visited:
                    continue

                if is_wormhole and cls._is_stopped_by_d_separation(
                    theory,
                    cur_nd,
                    nbr_nd,
                    is_interventional=obs.is_interventional,
                    intervened_var=obs.intervened_var,
                ):
                    d_sep_stopped.add(nbr_id)
                    visited.add(nbr_id)
                    continue

                eff_eps = cur_eps
                if eff_eps is None and "interface_eps_bound" in cur_nd.metadata:
                    eff_eps = float(cur_nd.metadata["interface_eps_bound"])

                _, wh_lip = (
                    cls._extract_wormhole_interface_vars(theory, cur_nd, nbr_nd)
                    if is_wormhole
                    else (set(), 1.0)
                )
                lip_eff = max(0.0, float(nbr_nd.lipschitz_bound)) * max(0.0, wh_lip if is_wormhole else 1.0)
                slack = cls._validated_slack_for_node(theory, nbr_id)

                if eff_eps is not None and lip_eff * eff_eps <= slack + 1e-12:
                    b_boundary_set.add(nbr_id)
                    boundary_certs[nbr_id] = {
                        "from_node": cur_id,
                        "eps_boundary": round(float(eff_eps), 8),
                        "lipschitz_bound": round(float(lip_eff), 8),
                        "propagated_error_bound": round(float(lip_eff * eff_eps), 8),
                        "available_slack": round(float(slack), 8),
                        "certified": True,
                    }
                    visited.add(nbr_id)
                    continue

                visited.add(nbr_id)
                b_verify_set.add(nbr_id)
                next_eps = (lip_eff * eff_eps) if eff_eps is not None else None
                queue.append((nbr_id, next_eps))

        b_verify_set |= b_edit_set
        b_inspect_set |= b_verify_set | b_boundary_set | d_sep_stopped

        affected_domains: set[str] = {obs.domain}
        expanded_to_global = False
        for nid in b_verify_set:
            nd = theory.nodes.get(nid)
            if nd is None:
                continue
            if nd.domain in {"*", "global", "abstract"}:
                expanded_to_global = True
                dmaps = nd.metadata.get("domain_role_maps") or {}
                affected_domains.update(str(d) for d in dmaps.keys())
            else:
                affected_domains.add(nd.domain)
        if len(affected_domains) > 1:
            expanded_to_global = True

        to_reverify: list[str] = []
        reused: list[str] = []
        for eid, obl in theory.obligations.items():
            if eid == obs.evidence_id or not obl.certificate_hash:
                to_reverify.append(eid)
            elif (
                obl.domain not in affected_domains
                and not (set(obl.bound_node_versions.keys()) & b_verify_set)
            ):
                reused.append(eid)
            else:
                to_reverify.append(eid)

        return RevisionBlanketResult(
            conflict_evidence_id=obs.evidence_id,
            b_edit_nodes=sorted(b_edit_set),
            b_verify_nodes=sorted(b_verify_set),
            b_inspect_nodes=sorted(b_inspect_set),
            b_boundary_nodes=sorted(b_boundary_set),
            obligations_to_reverify=to_reverify,
            obligations_certificate_reused=reused,
            expanded_to_global=expanded_to_global,
            boundary_certificates=boundary_certs,
            d_separated_stopped_nodes=sorted(d_sep_stopped),
        )

    @classmethod
    def compute_candidate_blanket(
        cls,
        theory: GlobalTheoryState,
        candidate_theory: GlobalTheoryState,
        conflict_evidence_id: str = "",
        *,
        is_interventional: bool = False,
        intervened_var: str | None = None,
    ) -> RevisionBlanketResult:
        """Compute exact candidate-specific `RevisionBlanketResult` with zero-false-negative certificate reuse."""
        old_ids = set(theory.nodes.keys())
        new_ids = set(candidate_theory.nodes.keys())
        added_ids = new_ids - old_ids
        removed_ids = old_ids - new_ids

        # Functional change check (weights, basis, guard, status, role_map, composition)
        modified_ids: set[str] = set()
        for nid in old_ids & new_ids:
            n_old = theory.nodes[nid]
            n_new = candidate_theory.nodes[nid]
            if (
                n_old.version != n_new.version
                or n_old.basis_terms != n_new.basis_terms
                or n_old.weights != n_new.weights
                or n_old.scope_guard != n_new.scope_guard
                or n_old.epistemic_status != n_new.epistemic_status
                or n_old.layer_role != n_new.layer_role
                or n_old.feature_role_map != n_new.feature_role_map
                or n_old.parent_node_ids != n_new.parent_node_ids
                or n_old.metadata.get("domain_role_maps") != n_new.metadata.get("domain_role_maps")
                or n_old.metadata.get("composition_mode") != n_new.metadata.get("composition_mode")
                or n_old.metadata.get("structural_equations") != n_new.metadata.get("structural_equations")
            ):
                modified_ids.add(nid)

        changed_ids = added_ids | removed_ids | modified_ids
        b_edit_set = set(changed_ids)
        b_verify_set = set(b_edit_set)
        b_inspect_set = set(b_edit_set)
        b_boundary_set: set[str] = set()
        d_sep_stopped: set[str] = set()
        boundary_certs: dict[str, dict[str, Any]] = {}

        # Propagate from changed nodes across child & wormhole edges
        queue: deque[str] = deque(sorted(b_edit_set))
        visited: set[str] = set(b_edit_set)

        while queue:
            cur_id = queue.popleft()
            cur_old = theory.nodes.get(cur_id)
            cur_new = candidate_theory.nodes.get(cur_id)
            ref_nd = cur_new if cur_new is not None else cur_old
            if ref_nd is None:
                continue

            for pid in ref_nd.parent_node_ids:
                if pid in candidate_theory.nodes or pid in theory.nodes:
                    b_inspect_set.add(pid)

            # Check lateral wormhole peers for d-separation cutoff when peer itself was NOT edited
            for wid in ref_nd.wormhole_peer_ids:
                peer_nd = candidate_theory.nodes.get(wid) or theory.nodes.get(wid)
                if peer_nd is None:
                    continue
                b_inspect_set.add(wid)
                if wid in changed_ids or wid in visited:
                    continue
                if cls._is_stopped_by_d_separation(
                    candidate_theory if cur_new is not None else theory,
                    ref_nd,
                    peer_nd,
                    is_interventional=is_interventional,
                    intervened_var=intervened_var,
                ):
                    d_sep_stopped.add(wid)
                    visited.add(wid)
                else:
                    # Notice: if peer_nd itself is NOT in `changed_ids` and does not dynamically call `ref_nd`,
                    # peer_nd's predictions did not change unless it composes with `ref_nd`.
                    visited.add(wid)

            # Check downstream children `cid` that were NOT directly edited
            for cid in ref_nd.child_node_ids:
                child_new = candidate_theory.nodes.get(cid)
                child_old = theory.nodes.get(cid)
                if child_new is None and child_old is None:
                    continue
                b_inspect_set.add(cid)
                if cid in changed_ids or cid in visited:
                    continue

                # Does `child_new` dynamically depend on `cur_id` at prediction time (e.g. additive_residual)?
                dynamically_coupled = (
                    child_new is not None
                    and child_new.epistemic_status == "active"
                    and child_new.metadata.get("composition_mode") == "additive_residual"
                    and cur_id in child_new.parent_node_ids
                )
                if not dynamically_coupled:
                    visited.add(cid)
                    continue

                # Compute exact interface perturbation `eps_boundary = sup_x |f'_cur(x) - f_cur(x)|` on child's obligations
                if (
                    cur_old is not None
                    and cur_new is not None
                    and cur_old.epistemic_status == "active"
                    and cur_new.epistemic_status == "active"
                    and child_new is not None
                ):
                    child_obls = [
                        obl
                        for obl in theory.obligations.values()
                        if cid in obl.bound_node_versions and obl.epistemic_status in {"explained", "reinterpreted"}
                    ]
                    if child_obls:
                        max_delta = 0.0
                        min_slack = float("inf")
                        cert_ok = True
                        lip_c = max(1.0, float(child_new.lipschitz_bound))
                        for obl in child_obls:
                            x_obl = np.asarray(obl.observation.x_rows, dtype=float)
                            p_old = theory.evaluate_single_node(
                                cur_old,
                                obl.domain,
                                obl.observation.feature_names,
                                x_obl,
                                is_interventional=obl.observation.is_interventional,
                                intervened_var=obl.observation.intervened_var,
                            )
                            p_new = candidate_theory.evaluate_single_node(
                                cur_new,
                                obl.domain,
                                obl.observation.feature_names,
                                x_obl,
                                is_interventional=obl.observation.is_interventional,
                                intervened_var=obl.observation.intervened_var,
                            )
                            # Exact L2 perturbation on `cur` (`additive_residual` has exact sensitivity 1.0, bounded by lip_c)
                            eps_obl = float(np.max(np.abs(p_new - p_old))) if x_obl.shape[0] > 0 else 0.0
                            max_delta = max(max_delta, eps_obl)
                            slack_obl = obl.tolerance - obl.residual_rmse
                            min_slack = min(min_slack, slack_obl)
                            if obl.residual_rmse + lip_c * eps_obl > obl.tolerance + 1e-12:
                                cert_ok = False
                                break
                        if cert_ok:
                            b_boundary_set.add(cid)
                            boundary_certs[cid] = {
                                "from_node": cur_id,
                                "eps_boundary": round(max_delta, 8),
                                "lipschitz_bound": round(lip_c, 8),
                                "propagated_error_bound": round(lip_c * max_delta, 8),
                                "available_slack": round(min_slack, 8),
                                "certified": True,
                            }
                            visited.add(cid)
                            continue

                visited.add(cid)
                b_verify_set.add(cid)
                queue.append(cid)

        b_verify_set |= b_edit_set
        b_inspect_set |= b_verify_set | b_boundary_set | d_sep_stopped

        # Identify domains touched by `b_verify_set`
        affected_domains: set[str] = set()
        expanded_to_global = False
        for nid in b_verify_set:
            for st in (theory, candidate_theory):
                nd = st.nodes.get(nid)
                if nd is None:
                    continue
                if nd.domain in {"*", "global", "abstract"}:
                    expanded_to_global = True
                    dmaps = nd.metadata.get("domain_role_maps") or {}
                    affected_domains.update(str(d) for d in dmaps.keys())
                else:
                    affected_domains.add(nd.domain)
        # Also if a shared ancestor has active children in multiple domains
        for obl in theory.obligations.values():
            if set(obl.bound_node_versions.keys()) & b_verify_set:
                affected_domains.add(obl.domain)
        if len(affected_domains) > 1:
            expanded_to_global = True

        # Precompute changed active routing nodes per affected domain for guard-capture checks
        changed_active_by_domain: dict[str, list[TheoryNode]] = {}
        for dom in affected_domains:
            changed_active_by_domain[dom] = [
                nd
                for nd in candidate_theory.routing_candidates_for_domain(dom)
                if nd.node_id in changed_ids and not nd.metadata.get("is_router_only", False)
            ]

        to_reverify: list[str] = []
        reused: list[str] = []

        for eid, obl in theory.obligations.items():
            if eid == conflict_evidence_id or not obl.certificate_hash or not obl.explanation_path:
                to_reverify.append(eid)
                continue

            # Path 1: Completely untouched domain (O(1) digest & version check -> 0 array evaluations!)
            new_dom_digest = candidate_theory.domain_guard_digest(obl.domain)
            bound_unchanged = all(
                (
                    nid not in changed_ids
                    and nid in candidate_theory.nodes
                    and candidate_theory.nodes[nid].version == ver
                    and candidate_theory.nodes[nid].epistemic_status == "active"
                )
                for nid, ver in obl.bound_node_versions.items()
            )
            if obl.domain not in affected_domains and bound_unchanged and new_dom_digest == obl.bound_guard_digest:
                reused.append(eid)
                continue

            # Path 2: Same domain, bound nodes unchanged, verify no newly added/modified guard captures any row of `obl`
            if bound_unchanged:
                captured_by_changed_guard = False
                x_obl = np.asarray(obl.observation.x_rows, dtype=float)
                if x_obl.ndim == 1:
                    x_obl = x_obl.reshape(1, -1)
                leaf_old = candidate_theory.nodes.get(obl.explanation_path[-1])
                leaf_key = candidate_theory._node_routing_key(leaf_old) if leaf_old is not None else (-1, -1, -1, -1, "")

                for cand_nd in changed_active_by_domain.get(obl.domain, ()):
                    if candidate_theory._node_routing_key(cand_nd) < leaf_key:
                        continue
                    role_map = candidate_theory._effective_role_map(cand_nd, obl.domain)
                    try:
                        mask = evaluate_scope_guard_mask(
                            cand_nd.scope_guard,
                            obl.observation.feature_names,
                            x_obl,
                            feature_role_map=role_map,
                        )
                        if bool(np.any(mask)):
                            captured_by_changed_guard = True
                            break
                    except (KeyError, ValueError):
                        captured_by_changed_guard = True
                        break

                if not captured_by_changed_guard:
                    reused.append(eid)
                    continue

            # Path 3: Certified Lipschitz boundary on downstream child with unchanged domain routing guards
            leaf_id = obl.explanation_path[-1]
            if (
                leaf_id in b_boundary_set
                and leaf_id not in changed_ids
                and obl.epistemic_status in {"explained", "reinterpreted"}
                and boundary_certs.get(leaf_id, {}).get("certified") is True
                and not changed_active_by_domain.get(obl.domain)
            ):
                reused.append(eid)
                continue

            to_reverify.append(eid)

        return RevisionBlanketResult(
            conflict_evidence_id=conflict_evidence_id,
            b_edit_nodes=sorted(b_edit_set),
            b_verify_nodes=sorted(b_verify_set),
            b_inspect_nodes=sorted(b_inspect_set),
            b_boundary_nodes=sorted(b_boundary_set),
            obligations_to_reverify=to_reverify,
            obligations_certificate_reused=reused,
            expanded_to_global=expanded_to_global,
            boundary_certificates=boundary_certs,
            d_separated_stopped_nodes=sorted(d_sep_stopped),
        )


def _obligation_passes_retention(old_obl: ExplanationObligation, new_rmse: float) -> bool:
    if old_obl.epistemic_status in {"explained", "reinterpreted"}:
        return bool(new_rmse <= old_obl.tolerance + 1e-12)
    if old_obl.epistemic_status == "noisy_accepted":
        ceil_tol = max(old_obl.tolerance, old_obl.residual_rmse * 1.05 + 1e-6)
        return bool(new_rmse <= ceil_tol + 1e-12)
    return True


def verify_blanket_equivalence_with_full_reverify(
    theory: GlobalTheoryState,
    candidate_theory: GlobalTheoryState,
    blanket: RevisionBlanketResult | None = None,
) -> dict[str, Any]:
    """Compare `DynamicRevisionBlanket` incremental verification against brute-force full-ledger re-verification.

    Used in M11.1 tests and scaling benchmarks to verify 100.0% decision & per-obligation parity (0% false negatives).
    """
    if blanket is None:
        blanket = DynamicRevisionBlanket.compute_candidate_blanket(theory, candidate_theory)

    reverify_set = set(blanket.obligations_to_reverify)
    reused_set = set(blanket.obligations_certificate_reused)

    blanket_verdicts: dict[str, bool] = {}
    full_verdicts: dict[str, bool] = {}
    mismatched_ids: list[str] = []

    for eid, old_obl in theory.obligations.items():
        # 1. Blanket incremental path: zero evaluation for reused certificates!
        if eid in reused_set and eid not in reverify_set:
            b_ok = _obligation_passes_retention(old_obl, old_obl.residual_rmse)
        else:
            eval_obl = candidate_theory.explain_obligation(old_obl, update_ledger=False)
            b_ok = _obligation_passes_retention(old_obl, eval_obl.residual_rmse)
        blanket_verdicts[eid] = b_ok

        # 2. Brute-force full re-verification path: always evaluates every obligation
        full_obl = candidate_theory.explain_obligation(old_obl, update_ledger=False)
        f_ok = _obligation_passes_retention(old_obl, full_obl.residual_rmse)
        full_verdicts[eid] = f_ok

        if b_ok != f_ok:
            mismatched_ids.append(eid)

    blanket_passed = all(blanket_verdicts.values())
    full_passed = all(full_verdicts.values())
    n_total = len(theory.obligations)
    n_reverified = len(blanket.obligations_to_reverify)
    n_reused = len(blanket.obligations_certificate_reused)

    return {
        "equivalent": (blanket_passed == full_passed) and (len(mismatched_ids) == 0),
        "blanket_passed": blanket_passed,
        "full_reverify_passed": full_passed,
        "mismatched_obligation_ids": mismatched_ids,
        "per_obligation_match_rate": 1.0 if n_total == 0 else float(n_total - len(mismatched_ids)) / float(n_total),
        "blanket_reverified_count": n_reverified,
        "blanket_reused_count": n_reused,
        "full_reverify_count": n_total,
        "verification_cost_fraction": 0.0 if n_total == 0 else round(float(n_reverified) / float(n_total), 6),
        "expanded_to_global": blanket.expanded_to_global,
    }
