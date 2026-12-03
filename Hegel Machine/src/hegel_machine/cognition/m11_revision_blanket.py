"""M11.1 — Contradiction Engine & Dynamic Revision Blanket (`B_edit <= B_verify <= B_inspect`).

Implements:
  1. `ContradictionEngine.diagnose`: Zero-leakage conflict attribution purely from observables,
     residuals, feature statistics, and active theory graph structure (`noise_only`,
     `parametric_shift`, `localized_regime_exception`, `shared_ancestor_failure`,
     `interventional_causal_refutation`, `cross_domain_unification_opportunity`,
     `multi_branch_generalization_opportunity`).
  2. `DynamicRevisionBlanket`: Multi-directional conflict propagation (upward ancestors,
     downward dependents, lateral wormholes) integrating M6 `is_d_separated_dag` with Pearl
     graph mutilation, aggregate Lipschitz boundary diagnostics, and exact re-verification of
     obligations affected by changes to their routing or dependencies.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from itertools import permutations
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial import cKDTree

from .m6_causal_wormhole_sandbox import is_d_separated_dag, partial_corr_xy_given_z
from .m11_contracts import (
    ConservativeExtensionCert,
    ExplanationObligation,
    PredictionResult,
    RevisionBlanketResult,
    SharedDependencyEvidence,
    SymbolicMechanism,
    TheoryNode,
    VALID_IN_SCOPE,
    WorldObservation,
    canonical_json_hash,
    is_certificate_currently_valid,
)
from .m11_theory_state import (
    GlobalTheoryState,
    build_feature_env,
    canonical_node_source_roles,
    canonicalize_basis_skeleton,
    evaluate_basis_matrix,
    evaluate_basis_term,
    extract_basis_variables,
    extract_called_concepts,
    extract_node_called_concepts,
)

if TYPE_CHECKING:
    from .m11_dialectical_engine import DialecticalRevisionEngine


LEGACY_M11_CONFLICT_CAUSES: tuple[str, ...] = (
    "noise_only",
    "parametric_shift",
    "localized_regime_exception",
    "shared_ancestor_failure",
    "interventional_causal_refutation",
    "cross_domain_unification_opportunity",
    "multi_branch_generalization_opportunity",
)

M11_CONFLICT_CAUSES: tuple[str, ...] = (
    *LEGACY_M11_CONFLICT_CAUSES,
    "wormhole_morphism_mismatch",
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
    epistemic_debt: list[dict[str, Any]] = field(default_factory=list)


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
        if has_active_model and rmse <= obs.tolerance:
            return True, {"mean_t_stat": 0.0, "max_quad_f_stat": 0.0, "max_split_t_stat": 0.0}
        if not has_active_model or n < 8:
            return False, {}

        # 1. Plausible noise magnitude from local residual variation and fixed tolerance.
        std_r = float(np.std(resid, ddof=1)) if n > 1 else 0.0
        local_noise = std_r
        if x_arr.shape[1] and np.all(np.isfinite(x_arr)):
            scale = np.std(x_arr, axis=0)
            scaled_x = (x_arr - np.mean(x_arr, axis=0)) / np.where(scale > 1e-12, scale, 1.0)
            _, neighbors = cKDTree(scaled_x).query(scaled_x, k=min(n, max(5, math.isqrt(n))))
            local_noise = float(np.median(np.std(resid[neighbors], axis=1, ddof=1)))
        noise_ceiling = min(2.60 * obs.tolerance, max(obs.tolerance, 2.35 * local_noise))
        if rmse > noise_ceiling:
            return False, {"reason_code": 1.0, "local_noise_std": local_noise}

        # 2. Zero-mean bias t-statistic.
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
            "local_noise_std": round(local_noise, 4),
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
        concept_reg = theory.all_concept_contracts()
        for nd in theory.active_nodes():
            if nd.domain == obs.domain or nd.layer_role == "concept" or (not nd.basis_terms and not nd.metadata.get("symbolic_mechanism")):
                continue
            sym_raw = nd.metadata.get("symbolic_mechanism")
            sym_mech: SymbolicMechanism | None = None
            if sym_raw is not None:
                try:
                    sym_mech = sym_raw if isinstance(sym_raw, SymbolicMechanism) else SymbolicMechanism.from_dict(sym_raw)
                    p_set = set(sym_mech.linear_parameters) | set(sym_mech.nonlinear_parameters)
                    src_vars = [v for v in extract_basis_variables([sym_mech.expression]) if v not in p_set]
                    abstract_terms = [sym_mech.expression]
                    skel_digest = f"sym:{sym_mech.expression}"
                except (TypeError, ValueError, SyntaxError):
                    continue
            else:
                src_vars, abstract_terms, skel_digest = canonicalize_basis_skeleton(nd.basis_terms)
            k = len(src_vars)
            if k == 0 or k > n_feats or k > 4 or skel_digest in seen_digests:
                continue
            seen_digests.add(skel_digest)

            # Gather donor feature statistics if available for L3 affine/scale match probing
            donor_obls = [
                obl.observation
                for obl in theory.obligations.values()
                if obl.domain == nd.domain and obl.ever_validated and obl.observation.x_rows
            ]
            donor_stats: list[tuple[float, float]] = []
            if donor_obls:
                d_role_map = theory._effective_role_map(nd, nd.domain)
                x_d_cat = np.vstack([np.asarray(b.x_rows, dtype=float) for b in donor_obls])
                d_fnames = donor_obls[0].feature_names
                for sv in src_vars:
                    phys_col = d_role_map.get(sv, sv)
                    if phys_col in d_fnames:
                        col_vals = x_d_cat[:, d_fnames.index(phys_col)]
                        donor_stats.append((float(np.mean(col_vals)), max(float(np.std(col_vals)), 1e-6)))
                    else:
                        donor_stats.append((0.0, 1.0))

            best_perm_rmse = float("inf")
            best_role_map: dict[str, str] = {}
            best_kind = "role_permutation"
            for perm in permutations(obs.feature_names, k):
                role_map = {f"__r{idx}": fname for idx, fname in enumerate(perm)}
                if sym_mech is not None:
                    pass
                else:
                    try:
                        design = evaluate_basis_matrix(
                            abstract_terms,
                            obs.feature_names,
                            x_arr,
                            feature_role_map=role_map,
                            concept_registry=concept_reg,
                        )
                        _, fit_rmse, _ = _ols_fit_rmse_and_r2(design, y_arr)
                        if fit_rmse < best_perm_rmse:
                            best_perm_rmse = fit_rmse
                            best_role_map = role_map
                            best_kind = "role_permutation"
                    except (KeyError, ValueError):
                        pass

                # Also probe moment-standardized L3 affine/scale morphism `y_B ~ s_y * f_A(s_x * x_B + t_x) + t_y`
                if len(donor_stats) == k and x_arr.shape[0] >= 3:
                    try:
                        z_env: dict[str, np.ndarray] = {}
                        for idx_v, (sv, tgt_f) in enumerate(zip(src_vars, perm)):
                            col_t = x_arr[:, obs.feature_names.index(tgt_f)]
                            std_t = float(np.std(col_t))
                            mu_d, std_d = donor_stats[idx_v]
                            if std_t > 1e-6:
                                z_col = (std_d / std_t) * (col_t - float(np.mean(col_t))) + mu_d
                            else:
                                z_col = col_t
                            z_env[sv] = z_col
                            z_env[f"__r{idx_v}"] = z_col
                        if sym_mech is not None:
                            g_pred = np.broadcast_to(
                                evaluate_basis_term(
                                    sym_mech.expression,
                                    {**z_env, **sym_mech.parameter_values},
                                    strict=False,
                                    concept_registry=concept_reg,
                                ),
                                (x_arr.shape[0],),
                            )
                        else:
                            cols_g = [
                                np.broadcast_to(
                                    evaluate_basis_term(t, z_env, strict=False, concept_registry=concept_reg),
                                    (x_arr.shape[0],),
                                )
                                for t in abstract_terms
                            ]
                            g_pred = np.column_stack(cols_g) @ np.asarray(nd.weights, dtype=float)
                        if np.all(np.isfinite(g_pred)) and float(np.std(g_pred)) > 1e-9:
                            phi_aff = np.column_stack([g_pred, np.ones(x_arr.shape[0], dtype=float)])
                            _, aff_rmse, _ = _ols_fit_rmse_and_r2(phi_aff, y_arr)
                            if aff_rmse < best_perm_rmse:
                                best_perm_rmse = aff_rmse
                                best_role_map = role_map
                                best_kind = "affine_scale"
                    except (KeyError, ValueError, SyntaxError, ArithmeticError):
                        pass
            if best_perm_rmse <= obs.tolerance * 1.15:
                matches.append(
                    {
                        "source_node_id": nd.node_id,
                        "source_domain": nd.domain,
                        "skeleton_digest": skel_digest,
                        "best_rmse": round(best_perm_rmse, 6),
                        "role_map": best_role_map,
                        "morphism_kind": best_kind,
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
        *,
        prediction: PredictionResult | None = None,
    ) -> ConflictDiagnosis:
        """Diagnose why `obs` conflicts with `theory` without accessing any hidden world metadata."""
        if prediction is None and (y_pred is None or explanation_path is None):
            prediction = theory.predict_observation_detailed(obs)
        if prediction is not None:
            if y_pred is None:
                y_pred = np.asarray(prediction.values, dtype=float)
            if explanation_path is None:
                explanation_path = prediction.explanation_path

        assert y_pred is not None and explanation_path is not None
        x_arr = np.asarray(obs.x_rows, dtype=float).reshape(len(obs.x_rows), len(obs.feature_names))
        y_arr = np.asarray(obs.y_values, dtype=float)
        finite_predictions = bool(np.all(np.isfinite(y_pred)))
        verified_scope = prediction.is_valid_in_scope if prediction is not None else bool(explanation_path)
        with np.errstate(over="ignore", invalid="ignore"):
            resid = y_arr - y_pred if finite_predictions else np.zeros_like(y_arr)
            rmse = float(np.sqrt(np.mean(resid**2))) if resid.size and verified_scope else float("inf")
        if not np.all(np.isfinite(resid)):
            resid = np.zeros_like(y_arr)

        # 1. Pure noise / already within tolerance
        is_noise, noise_stats = cls._is_unstructured_noise(
            x_arr=x_arr,
            resid=resid,
            rmse=rmse,
            obs=obs,
            has_active_model=verified_scope and math.isfinite(rmse),
        )
        if is_noise:
            action = "Reuse" if rmse <= obs.tolerance else "NoChange"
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

        # 2b. Wormhole morphism mismatch (`U1.1`): target node bound by a `GeneralizedWormhole` fails while its
        # source donor remains active and empirically validated on the donor domain!
        if explanation_path and theory.wormholes:
            for nid in reversed(explanation_path):
                nd = theory.nodes.get(nid)
                if nd is None or nd.domain != obs.domain:
                    continue
                bound_wh = None
                b_wid = nd.metadata.get("bound_wormhole_id")
                if b_wid is not None and str(b_wid) in theory.wormholes:
                    cand_wh = theory.wormholes[str(b_wid)]
                    if cand_wh.epistemic_status != "revoked":
                        bound_wh = cand_wh
                if bound_wh is None:
                    for cand_wh in theory.wormholes.values():
                        if cand_wh.target_node_id == nid and cand_wh.epistemic_status != "revoked":
                            bound_wh = cand_wh
                            break
                if bound_wh is None:
                    continue
                donor_nd = theory.nodes.get(bound_wh.source_node_id)
                if donor_nd is None or donor_nd.epistemic_status != "active":
                    continue
                if donor_nd.layer_role == "concept":
                    raw_c = donor_nd.metadata.get("concept_contract") or {}
                    c_id_src = str(raw_c.get("concept_id", ""))
                    donor_obls = [
                        obl
                        for obl in theory.obligations.values()
                        if obl.ever_validated
                        and obl.domain != obs.domain
                        and bool(c_id_src and c_id_src in obl.bound_concept_versions)
                    ]
                    rec_wh_actions = ["Generalize", "AncestorReweight", "Unify", "Specialize", "LocalRefit"]
                else:
                    donor_obls = [
                        obl
                        for obl in theory.obligations.values()
                        if obl.ever_validated
                        and (obl.domain == donor_nd.domain or donor_nd.node_id in obl.explanation_path)
                    ]
                    rec_wh_actions = ["Unify", "Specialize", "LocalRefit"]
                if donor_obls and all(obl.is_currently_validated for obl in donor_obls):
                    return ConflictDiagnosis(
                        conflict_kind="wormhole_morphism_mismatch",
                        residual_rmse=rmse,
                        tolerance=obs.tolerance,
                        explanation_path=list(explanation_path),
                        recommended_actions=rec_wh_actions,
                        candidate_causes=["wormhole_morphism_mismatch", "localized_regime_exception"],
                        diagnostics={
                            "wormhole_id": bound_wh.wormhole_id,
                            "source_node_id": donor_nd.node_id,
                            "source_domain": donor_nd.domain,
                            "target_node_id": nid,
                            "donor_validated_obligations": len(donor_obls),
                        },
                    )

        # 3. Cross-domain unification opportunity (especially when current domain is new or lacks nonlinear law)
        cross_matches = cls._find_cross_domain_matches(theory, obs, x_arr, y_arr)
        domain_active = theory.active_nodes(obs.domain)
        if cross_matches and (
            not domain_active
            or cross_matches[0].get("morphism_kind") == "affine_scale"
            or len(cross_matches[0].get("role_map", {})) >= 1
            and (
                bool(theory.nodes[cross_matches[0]["source_node_id"]].metadata.get("symbolic_mechanism"))
                or any("*" in t or "/" in t for t in theory.nodes[cross_matches[0]["source_node_id"]].basis_terms)
            )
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
        concept_reg = theory.all_concept_contracts()
        if explanation_path:
            for anc_id in explanation_path[:-1]:
                anc = theory.nodes.get(anc_id)
                if anc is None or not anc.basis_terms:
                    continue
                role_map = theory._effective_role_map(anc, obs.domain)
                try:
                    phi_anc = evaluate_basis_matrix(
                        anc.basis_terms,
                        obs.feature_names,
                        x_arr,
                        feature_role_map=role_map,
                        concept_registry=concept_reg,
                    )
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
                    and obl.observation.feature_names == obs.feature_names
                    and obl.ever_validated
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
                        concept_registry=concept_reg,
                    )
                    w_joint, _, r2_joint = _ols_fit_rmse_and_r2(phi_joint, y_joint)
                    obs_fit_rmse = float(
                        np.sqrt(
                            np.mean(
                                (
                                    y_arr
                                    - evaluate_basis_matrix(
                                        leaf.basis_terms,
                                        obs.feature_names,
                                        x_arr,
                                        feature_role_map=role_map,
                                        concept_registry=concept_reg,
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
                                            concept_registry=concept_reg,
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
            and obl.observation.feature_names == obs.feature_names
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

        # Check first-class `GeneralizedWormhole` registry (`U1.1`)
        for wh in theory.wormholes.values():
            if wh.epistemic_status == "revoked":
                continue
            if {wh.source_node_id, wh.target_node_id} == {u.node_id, v.node_id}:
                rmap = wh.input_mapping.get("role_map") or {}
                lip = float(wh.preservation_contract.get("lipschitz_factor", 1.0))
                if wh.source_node_id == u.node_id:
                    return {str(k) for k in rmap.keys()}, lip
                return {str(val) for val in rmap.values()}, lip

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
            if node_id in obl.bound_node_versions and _currently_explained(obl)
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
        """Find possible revision paths around a conflict before candidate-specific verification."""
        if explanation_path is None:
            explanation_path = theory.predict_observation_detailed(obs).explanation_path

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

        # ATMS-memoized directional BFS across parents, children, concepts, and lateral wormhole peers
        c_nid_map = theory.concept_node_id_map()
        visited: set[str] = set(b_edit_set)
        queue: deque[tuple[str, float | None]] = deque((nid, perturbation_bound) for nid in sorted(b_edit_set))

        while queue:
            cur_id, cur_eps = queue.popleft()
            cur_nd = theory.nodes.get(cur_id)
            if cur_nd is None:
                continue

            # Inspect upstream ConceptContracts called by `cur_nd` (or higher-order concept dependencies)
            upstream_c_nids: list[str] = []
            if cur_nd.layer_role == "concept":
                raw_c = cur_nd.metadata.get("concept_contract") or {}
                for dep_cid in (*(raw_c.get("dependency_concept_versions") or {}).keys(), *extract_called_concepts([str(raw_c.get("body_ir", ""))])):
                    if str(dep_cid) in c_nid_map:
                        upstream_c_nids.append(c_nid_map[str(dep_cid)])
            else:
                for cid in (*extract_node_called_concepts(cur_nd), *(cur_nd.metadata.get("bound_concept_versions") or {}).keys()):
                    if str(cid) in c_nid_map:
                        upstream_c_nids.append(c_nid_map[str(cid)])
            for up_cnid in upstream_c_nids:
                b_inspect_set.add(up_cnid)
                if up_cnid not in visited and diagnosis is not None and diagnosis.conflict_kind in {
                    "shared_ancestor_failure",
                    "multi_branch_generalization_opportunity",
                    "interventional_causal_refutation",
                    "wormhole_morphism_mismatch",
                }:
                    visited.add(up_cnid)
                    b_verify_set.add(up_cnid)
                    queue.append((up_cnid, cur_eps))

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

            # Inspect children (downward consequence tracing), wormhole peers, active GeneralizedWormholes,
            # and ALL mixed AST / higher-order concept callers (`G2` / `U24-G5`)
            downstream_concept_callers: list[str] = []
            if cur_nd.layer_role == "concept":
                raw_cur_cc = cur_nd.metadata.get("concept_contract") or {}
                cur_cid = str(raw_cur_cc.get("concept_id", ""))
                if cur_cid:
                    for cand_id_d, cand_nd_d in theory.nodes.items():
                        if cand_id_d == cur_id or cand_nd_d.epistemic_status != "active":
                            continue
                        if cand_nd_d.layer_role == "concept":
                            raw_d_cc = cand_nd_d.metadata.get("concept_contract") or {}
                            deps_d = {
                                *(str(k) for k in (raw_d_cc.get("dependency_concept_versions") or {}).keys()),
                                *extract_called_concepts([str(raw_d_cc.get("body_ir", ""))]),
                            }
                            if cur_cid in deps_d:
                                downstream_concept_callers.append(cand_id_d)
                        else:
                            trans_d = theory._transitive_called_concepts(extract_node_called_concepts(cand_nd_d))
                            if cur_cid in trans_d or cur_cid in (cand_nd_d.metadata.get("bound_concept_versions") or {}):
                                downstream_concept_callers.append(cand_id_d)

            wh_linked_peers: list[str] = list(cur_nd.wormhole_peer_ids)
            for wh_edge in theory.wormholes.values():
                eff_wh_st = theory._effective_wormhole_status(wh_edge)
                if eff_wh_st == "revoked":
                    continue
                tgt_nd_wh = theory.nodes.get(wh_edge.target_node_id)
                is_exec_bound = (
                    eff_wh_st == "validated"
                    or (tgt_nd_wh is not None and tgt_nd_wh.metadata.get("bound_wormhole_id") == wh_edge.wormhole_id)
                )
                if wh_edge.source_node_id == cur_id:
                    if wh_edge.target_node_id in theory.nodes:
                        b_inspect_set.add(wh_edge.target_node_id)
                    if is_exec_bound and wh_edge.target_node_id not in wh_linked_peers:
                        wh_linked_peers.append(wh_edge.target_node_id)
                elif wh_edge.target_node_id == cur_id:
                    if wh_edge.source_node_id in theory.nodes:
                        b_inspect_set.add(wh_edge.source_node_id)
                    if is_exec_bound and wh_edge.source_node_id not in wh_linked_peers:
                        wh_linked_peers.append(wh_edge.source_node_id)
            neighbors: list[tuple[str, bool]] = (
                [(cid, False) for cid in cur_nd.child_node_ids]
                + [(dc_id, False) for dc_id in downstream_concept_callers if dc_id not in cur_nd.child_node_ids]
                + [(wid, True) for wid in wh_linked_peers]
            )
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

        # Broad epistemic inspection expansion (`U24-G5`): include role/arity-compatible active historical domains
        # and executable concepts in `b_inspect_set` ONLY (never polluting `b_verify_set` or cert reuse!)
        k_obs = len(obs.feature_names)
        if 1 <= k_obs <= 8 and not obs.is_interventional:
            for cand_nid, cand_nd in theory.nodes.items():
                if cand_nd.epistemic_status != "active":
                    continue
                if cand_nd.layer_role == "concept":
                    raw_cc = cand_nd.metadata.get("concept_contract") or {}
                    k_cc = len(raw_cc.get("input_roles") or ())
                    if 1 <= k_cc <= 4:
                        b_inspect_set.add(cand_nid)
                    continue
                if cand_nd.domain == obs.domain or cand_nd.metadata.get("structural_equations"):
                    continue
                s_vars_c, _ = canonical_node_source_roles(cand_nd)
                k_nd = len(s_vars_c)
                if 1 <= k_nd <= 4:
                    b_inspect_set.add(cand_nid)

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
            if eid == obs.evidence_id or not _has_reusable_prediction(obl):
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

    @staticmethod
    def _additive_boundary_certificate(
        theory: GlobalTheoryState,
        candidate_theory: GlobalTheoryState,
        child: TheoryNode,
        parent_ids: list[str],
        obligations: list[ExplanationObligation],
    ) -> dict[str, Any] | None:
        """Measure the combined parent perturbation on the child's validated rows."""
        lipschitz = max(1.0, float(child.lipschitz_bound))
        max_delta = 0.0
        min_slack = float("inf")
        for obl in obligations:
            obs = obl.observation
            x_arr = np.asarray(obs.x_rows, dtype=float)
            delta = 0.0
            for parent_id in parent_ids:
                predictions: list[np.ndarray] = []
                for state in (theory, candidate_theory):
                    parent = state.nodes.get(parent_id)
                    if parent is None or parent.epistemic_status != "active":
                        predictions.append(np.zeros(len(obs.x_rows)))
                        continue
                    theory.verification_receipts.record(
                        "additive_boundary", evidence_id=obl.evidence_id, candidate_id=child.node_id,
                        parent_node_id=parent_id, side="prior" if state is theory else "candidate",
                    )
                    try:
                        predictions.append(
                            state.evaluate_single_node(
                                parent,
                                obl.domain,
                                obs.feature_names,
                                x_arr,
                                is_interventional=obs.is_interventional,
                                intervened_var=obs.intervened_var,
                            )
                        )
                    except (KeyError, ValueError):
                        return None
                delta += float(np.max(np.abs(predictions[1] - predictions[0]), initial=0.0))

            slack = obl.tolerance - obl.residual_rmse
            if not (math.isfinite(delta) and lipschitz * delta < slack):
                return None
            max_delta = max(max_delta, delta)
            min_slack = min(min_slack, slack)

        if lipschitz * max_delta >= min_slack:
            return None
        return {
            "from_node": parent_ids[0],
            "from_nodes": list(parent_ids),
            "eps_boundary": round(max_delta, 8),
            "lipschitz_bound": round(lipschitz, 8),
            "propagated_error_bound": round(lipschitz * max_delta, 8),
            "available_slack": round(min_slack, 8),
            "certified": True,
        }

    @staticmethod
    def _routing_rows_need_recheck(
        obl: ExplanationObligation,
        theory: GlobalTheoryState,
        old_predictors: list[TheoryNode],
        changed_routes: list[tuple[GlobalTheoryState, TheoryNode]],
    ) -> bool:
        """Detect changed guard matches and rows currently using fallback routing."""
        obs = obl.observation
        x_arr = np.asarray(obs.x_rows, dtype=float).reshape(len(obs.x_rows), len(obs.feature_names))
        for state, node in changed_routes:
            if np.any(state._routing_guard_mask(node, obl.domain, obs.feature_names, x_arr)):
                return True

        covered = np.zeros(len(obs.x_rows), dtype=bool)
        for node in old_predictors:
            covered |= theory._routing_guard_mask(node, obl.domain, obs.feature_names, x_arr)
            if np.all(covered):
                return False
        return not bool(np.all(covered))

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
        """Reuse evidence certificates only when their predictions and provenance are unchanged."""
        old_ids = set(theory.nodes)
        new_ids = set(candidate_theory.nodes)
        changed_ids = old_ids ^ new_ids
        for nid in old_ids & new_ids:
            if theory.nodes[nid].to_dict() != candidate_theory.nodes[nid].to_dict():
                changed_ids.add(nid)

        states = (theory, candidate_theory)
        children: dict[str, set[str]] = {}
        wormhole_targets: dict[str, set[str]] = {}
        for state in states:
            c_map = state.concept_node_id_map()
            for node in state.nodes.values():
                for pid in node.parent_node_ids:
                    children.setdefault(pid, set()).add(node.node_id)
                if node.layer_role == "concept":
                    raw_c = node.metadata.get("concept_contract") or {}
                    dep_cids = (
                        *(raw_c.get("dependency_concept_versions") or {}).keys(),
                        *extract_called_concepts([str(raw_c.get("body_ir", ""))]),
                    )
                    for dep_cid in dep_cids:
                        if str(dep_cid) in c_map:
                            children.setdefault(c_map[str(dep_cid)], set()).add(node.node_id)
                else:
                    called_cids = list(extract_node_called_concepts(node))
                    called_cids.extend(str(k) for k in (node.metadata.get("bound_concept_versions") or {}).keys())
                    b_wid_n = node.metadata.get("bound_wormhole_id")
                    if b_wid_n is not None and node.metadata.get("wormhole_sync_donor") and str(b_wid_n) in state.wormholes:
                        src_d = state.nodes.get(state.wormholes[str(b_wid_n)].source_node_id)
                        if src_d is not None and src_d.layer_role != "concept":
                            called_cids.extend(extract_node_called_concepts(src_d))
                    for cid in state._transitive_called_concepts(called_cids):
                        if str(cid) in c_map:
                            children.setdefault(c_map[str(cid)], set()).add(node.node_id)
            for wh in state.wormholes.values():
                if wh.epistemic_status != "revoked":
                    tgt_nd_st = state.nodes.get(wh.target_node_id)
                    if wh.epistemic_status == "validated" or (
                        tgt_nd_st is not None and tgt_nd_st.metadata.get("bound_wormhole_id") == wh.wormhole_id
                    ):
                        wormhole_targets.setdefault(wh.source_node_id, set()).add(wh.target_node_id)

        old_wh_ids = set(theory.wormholes)
        new_wh_ids = set(candidate_theory.wormholes)
        changed_wh_ids = old_wh_ids ^ new_wh_ids
        for wid in old_wh_ids & new_wh_ids:
            if (
                theory.wormholes[wid].to_dict() != candidate_theory.wormholes[wid].to_dict()
                or theory._effective_wormhole_status(theory.wormholes[wid])
                != candidate_theory._effective_wormhole_status(candidate_theory.wormholes[wid])
            ):
                changed_wh_ids.add(wid)

        # Transitive cascade along `composed_from_ids` (`G2`: revoking/updating `wh_ab` affects composed `wh_ac`)
        wh_cascade_progress = True
        while wh_cascade_progress:
            wh_cascade_progress = False
            for state in states:
                for wid, wh_obj in state.wormholes.items():
                    if wid in changed_wh_ids:
                        continue
                    if any(comp_id in changed_wh_ids for comp_id in wh_obj.composed_from_ids):
                        changed_wh_ids.add(wid)
                        wh_cascade_progress = True

        wormhole_affected_targets: set[str] = set()
        candidate_only_inspect: set[str] = set()
        for wid in changed_wh_ids:
            for state in states:
                wh_obj = state.wormholes.get(wid)
                if wh_obj is not None:
                    tgt_nd_w = state.nodes.get(wh_obj.target_node_id)
                    if wh_obj.epistemic_status == "validated" or (
                        tgt_nd_w is not None and tgt_nd_w.metadata.get("bound_wormhole_id") == wid
                    ):
                        wormhole_affected_targets.add(wh_obj.target_node_id)
                    else:
                        if wh_obj.source_node_id in candidate_theory.nodes:
                            candidate_only_inspect.add(wh_obj.source_node_id)
                        if wh_obj.target_node_id in candidate_theory.nodes:
                            candidate_only_inspect.add(wh_obj.target_node_id)

        b_verify_set = set(changed_ids) | wormhole_affected_targets
        b_inspect_set = set(b_verify_set) | candidate_only_inspect
        d_sep_stopped: set[str] = set()
        queue: deque[str] = deque(sorted(b_verify_set))
        while queue:
            nid = queue.popleft()
            for cid in sorted(children.get(nid, ())):
                if cid not in b_verify_set:
                    b_verify_set.add(cid)
                    queue.append(cid)
            for wt_id in sorted(wormhole_targets.get(nid, ())):
                if wt_id not in b_verify_set:
                    b_verify_set.add(wt_id)
                    queue.append(wt_id)

            # Parent lists & active GeneralizedWormholes govern prediction; peer links guide inspection.
            for state in states:
                node = state.nodes.get(nid)
                if node is None:
                    continue
                b_inspect_set.update(pid for pid in node.parent_node_ids if pid in state.nodes)
                b_inspect_set.update(cid for cid in node.child_node_ids if cid in state.nodes)
                for wid in node.wormhole_peer_ids:
                    peer = state.nodes.get(wid)
                    if peer is None:
                        continue
                    b_inspect_set.add(wid)
                    if cls._is_stopped_by_d_separation(
                        state, node, peer, is_interventional=is_interventional, intervened_var=intervened_var
                    ):
                        d_sep_stopped.add(wid)
                for wh in state.wormholes.values():
                    if wh.source_node_id == nid and wh.target_node_id in state.nodes:
                        b_inspect_set.add(wh.target_node_id)
                    elif wh.target_node_id == nid and wh.source_node_id in state.nodes:
                        b_inspect_set.add(wh.source_node_id)

        d_sep_stopped -= b_verify_set
        b_inspect_set |= b_verify_set

        # Report small, combined additive perturbations while exactly rechecking affected obligations.
        # This prevents earlier revisions from spending the same residual slack again.
        boundary_certs: dict[str, dict[str, Any]] = {}
        for cid in sorted(b_verify_set - changed_ids):
            child = candidate_theory.nodes.get(cid)
            if child is None or child.epistemic_status != "active":
                continue
            if child.metadata.get("composition_mode") != "additive_residual":
                continue
            parent_ids = [pid for pid in child.parent_node_ids if pid in b_verify_set]
            child_obligations = [
                obl
                for obl in theory.obligations.values()
                if cid in obl.bound_node_versions and _currently_explained(obl)
            ]
            if parent_ids and child_obligations:
                cert = cls._additive_boundary_certificate(theory, candidate_theory, child, parent_ids, child_obligations)
                if cert is not None:
                    boundary_certs[cid] = cert

        affected_domains: set[str] = set()
        global_domains = {"*", "global", "abstract"}
        expanded_to_global = False
        for nid in b_verify_set:
            for state in states:
                node = state.nodes.get(nid)
                if node is None:
                    continue
                if node.domain in global_domains:
                    expanded_to_global = True
                    affected_domains.update(str(dom) for dom in (node.metadata.get("domain_role_maps") or {}))
                elif node.layer_role != "concept":
                    affected_domains.add(node.domain)

        old_all_concepts = theory.all_concept_contracts()
        new_all_concepts = candidate_theory.all_concept_contracts()
        changed_concept_ids: set[str] = set(old_all_concepts) ^ set(new_all_concepts)
        for cid in set(old_all_concepts) & set(new_all_concepts):
            if old_all_concepts[cid].to_dict() != new_all_concepts[cid].to_dict():
                changed_concept_ids.add(cid)
        c_cascade_progress = True
        while c_cascade_progress:
            c_cascade_progress = False
            for c_dict in (old_all_concepts, new_all_concepts):
                for cid, c_obj in c_dict.items():
                    if cid in changed_concept_ids:
                        continue
                    refs = set(c_obj.dependency_concept_versions.keys()) | set(extract_called_concepts([c_obj.body_ir]))
                    if refs & changed_concept_ids:
                        changed_concept_ids.add(cid)
                        c_cascade_progress = True

        old_digests: dict[str, str] = {}
        new_digests: dict[str, str] = {}
        old_predictors: dict[str, list[TheoryNode]] = {}
        changed_routes: dict[str, list[tuple[GlobalTheoryState, TheoryNode]]] = {}
        route_check_ids = changed_ids | wormhole_affected_targets
        wormhole_changed_domains = {
            state.nodes[tid].domain
            for tid in b_verify_set | wormhole_affected_targets
            for state in states
            if tid in state.nodes and state.nodes[tid].layer_role != "concept"
        }
        for domain in {obl.domain for obl in theory.obligations.values()}:
            old_digests[domain] = theory.domain_guard_digest(domain)
            if domain in wormhole_changed_domains or changed_concept_ids:
                new_digests[domain] = candidate_theory.domain_guard_digest(domain)
            old_predictors[domain] = theory._predictive_routing_candidates(domain)
            routes: list[tuple[GlobalTheoryState, TheoryNode]] = []
            for state, other in ((theory, candidate_theory), (candidate_theory, theory)):
                eligible_ids = {node.node_id for node in state.routing_candidates_for_domain(domain)}
                for nid in sorted(route_check_ids):
                    node = state.nodes.get(nid)
                    if node is None:
                        continue
                    other_node = other.nodes.get(nid)
                    old_guard = other_node.scope_guard if other_node is not None else []
                    if nid in eligible_ids or (node.domain == domain and node.scope_guard != old_guard):
                        routes.append((state, node))
            changed_routes[domain] = routes

        to_reverify: list[str] = []
        reused: list[str] = []
        for eid, obl in theory.obligations.items():
            domain = obl.domain
            bound_changed = bool(set(obl.bound_node_versions) & b_verify_set) or bool(
                set(obl.bound_concept_versions) & changed_concept_ids
            )
            if bound_changed:
                affected_domains.add(domain)
            versions_match = all(
                nid in theory.nodes and theory.nodes[nid].version == version
                for nid, version in obl.bound_node_versions.items()
            ) and all(
                cid in new_all_concepts
                and new_all_concepts[cid].is_executable
                and new_all_concepts[cid].version == c_ver
                for cid, c_ver in obl.bound_concept_versions.items()
            )
            wh_domain_changed = (
                (domain in wormhole_changed_domains or bool(changed_concept_ids))
                and new_digests.get(domain) != old_digests[domain]
            )
            if (
                eid == conflict_evidence_id
                or not _has_reusable_prediction(obl)
                or bound_changed
                or not versions_match
                or old_digests[domain] != obl.bound_guard_digest
                or wh_domain_changed
                or (
                    changed_routes[domain]
                    and cls._routing_rows_need_recheck(obl, theory, old_predictors[domain], changed_routes[domain])
                )
            ):
                to_reverify.append(eid)
            else:
                reused.append(eid)

        return RevisionBlanketResult(
            conflict_evidence_id=conflict_evidence_id,
            b_edit_nodes=sorted(changed_ids | wormhole_affected_targets),
            b_verify_nodes=sorted(b_verify_set),
            b_inspect_nodes=sorted(b_inspect_set),
            b_boundary_nodes=sorted(boundary_certs),
            obligations_to_reverify=to_reverify,
            obligations_certificate_reused=reused,
            expanded_to_global=expanded_to_global or len(affected_domains) > 1,
            boundary_certificates=boundary_certs,
            d_separated_stopped_nodes=sorted(d_sep_stopped),
        )


def _has_reusable_prediction(obl: ExplanationObligation) -> bool:
    return bool(
        obl.certificate_hash
        and obl.execution_status == VALID_IN_SCOPE
        and obl.prediction_result is not None
        and obl.prediction_result.is_valid_in_scope
        and obl.explanation_path
    )


def _currently_explained(obl: ExplanationObligation) -> bool:
    return obl.ever_validated and _obligation_passes_retention(obl, obl)


def _obligation_passes_retention(
    old_obl: ExplanationObligation,
    new_result: ExplanationObligation | PredictionResult,
    residual_rmse: float | None = None,
) -> bool:
    if not old_obl.ever_validated:
        return True
    if isinstance(new_result, ExplanationObligation):
        if new_result.execution_status != VALID_IN_SCOPE or not new_result.explanation_path:
            return False
        residual_rmse = new_result.residual_rmse
        new_result = new_result.prediction_result
    return bool(
        new_result is not None
        and new_result.is_valid_in_scope
        and residual_rmse is not None
        and math.isfinite(residual_rmse)
        and residual_rmse <= old_obl.tolerance
    )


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
    n_reverified = 0
    n_reused = 0

    for eid, old_obl in theory.obligations.items():
        if eid in reused_set and eid not in reverify_set:
            candidate_theory.verification_receipts.record("cert_reuse", evidence_id=eid, stage="blanket_parity")
            incremental_obl = old_obl
            n_reused += 1
        else:
            incremental_obl = candidate_theory.explain_obligation(old_obl, update_ledger=False)
            n_reverified += 1
        b_ok = _obligation_passes_retention(old_obl, incremental_obl)
        blanket_verdicts[eid] = b_ok

        full_obl = candidate_theory.explain_obligation(old_obl, update_ledger=False)
        f_ok = _obligation_passes_retention(old_obl, full_obl)
        full_verdicts[eid] = f_ok

        if b_ok != f_ok:
            mismatched_ids.append(eid)

    blanket_passed = all(blanket_verdicts.values())
    full_passed = all(full_verdicts.values())
    n_total = len(theory.obligations)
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


def _predictions_equal(first: PredictionResult | None, second: PredictionResult | None) -> bool:
    if first is None or second is None:
        return first is second
    return bool(
        first.execution_status == second.execution_status
        and first.failure_reason == second.failure_reason
        and first.valid_mask == second.valid_mask
        and first.in_scope_mask == second.in_scope_mask
        and first.explanation_path == second.explanation_path
        and first.bound_node_versions == second.bound_node_versions
        and first.executed_concept_versions == second.executed_concept_versions
        and np.array_equal(first.values, second.values, equal_nan=True)
    )


def verify_per_candidate_blanket_parity(
    engine: DialecticalRevisionEngine,
    theory: GlobalTheoryState,
    obs: WorldObservation,
) -> dict[str, Any]:
    """Replay a single candidate pool with incremental and full historical verification."""
    source = theory.clone()
    obs = source.append_obligation(obs).observation
    source.validate_graph_integrity()
    initial = source.explain_obligation(obs, update_ledger=False, step_index=obs.step_index)
    initial_rmse = initial.residual_rmse if initial.execution_status == VALID_IN_SCOPE else float("inf")
    diagnosis = engine._diagnose_observation(source, obs, initial)
    pre_blanket = DynamicRevisionBlanket.discover_blanket(
        source, obs, explanation_path=diagnosis.explanation_path, diagnosis=diagnosis,
    )
    proposals = engine._collect_all_proposals(
        source, obs, diagnosis, pre_blanket, initial_rmse,
    ) if obs.x_rows else []
    candidates: list[dict[str, Any]] = []
    for index, proposal in enumerate(proposals):
        incremental = engine.evaluate_candidate(
            source, obs, replace(proposal), use_blanket=True, diagnosis=diagnosis,
        )
        brute_force = engine.evaluate_candidate(
            source, obs, replace(proposal), use_blanket=False, diagnosis=diagnosis,
        )
        incremental_predictions = incremental.obligation_predictions
        full_predictions = brute_force.obligation_predictions
        mismatch_ids = sorted(
            eid for eid in incremental_predictions.keys() | full_predictions.keys()
            if eid not in incremental_predictions or eid not in full_predictions
            or not _predictions_equal(incremental_predictions[eid], full_predictions[eid])
        )
        objective_match = incremental.objective_score == brute_force.objective_score
        verdict_match = (
            incremental.gate_passed == brute_force.gate_passed
            and incremental.gate_reason == brute_force.gate_reason
        )
        candidates.append({
            "index": index,
            "action": proposal.action,
            "primary_node_id": proposal.primary_node_id,
            "mismatched_prediction_ids": mismatch_ids,
            "objective_match": objective_match,
            "verdict_match": verdict_match,
            "equivalent": not mismatch_ids and objective_match and verdict_match,
        })
    checked = len(candidates)
    matched = sum(entry["equivalent"] for entry in candidates)
    return {
        "equivalent": matched == checked,
        "candidate_count": checked,
        "matched_candidate_count": matched,
        "per_candidate_match_rate": matched / checked if checked else 1.0,
        "candidates": candidates,
    }


_SUPPORTED_FAULT_MODES: frozenset[str] = frozenset(
    {"none", "drop_dependency_edge", "missing_dependency", "stale_certificate", "skip_cache_invalidation", "cache_poison"}
)


def _iter_node_shared_dependency_records(node: TheoryNode) -> list[SharedDependencyEvidence]:
    raw = node.metadata.get("shared_dependency_evidence")
    if raw is None:
        return []
    items = [raw] if isinstance(raw, (dict, SharedDependencyEvidence)) else (list(raw) if isinstance(raw, (list, tuple)) else [])
    out: list[SharedDependencyEvidence] = []
    for item in items:
        if isinstance(item, SharedDependencyEvidence):
            out.append(item)
        elif isinstance(item, dict):
            try:
                out.append(SharedDependencyEvidence.from_dict(item))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def _source_parameter_directions(node: TheoryNode) -> set[str]:
    """Names a dependency witness may use for coefficients of this source law."""
    if node.layer_role == "concept":
        contract = node.metadata.get("concept_contract") or {}
        return set(contract.get("parameter_names", ()))
    mechanism = node.metadata.get("symbolic_mechanism")
    if mechanism is not None:
        if isinstance(mechanism, SymbolicMechanism):
            mechanism = mechanism.to_dict()
        return set(mechanism.get("linear_parameters", ())).union(
            mechanism.get("nonlinear_parameters", ()), mechanism.get("parameter_values", ()),
        )
    if len(node.basis_terms) != len(node.weights):
        return set()
    return set(node.basis_terms).union(f"w{i}" for i in range(len(node.weights)))


def compute_selective_propagation_sets(
    theory: GlobalTheoryState,
    target_concept_or_node_id: str,
    *,
    include_unlinked_candidates: bool = True,
) -> dict[str, Any]:
    """Separate `b_inspect_node_ids` (`RelatedHypotheses`) from `b_verify_node_ids` (`ActualDependencyClosure`) (`U4-A` / `G3`).

    Explicitly identifies `unrelated_protected_domains` outside `b_verify` that MUST remain untouched
    during selective shared-premise revision unless independently justified by public evidence.
    """
    target_key = str(target_concept_or_node_id).strip()
    if not target_key:
        raise ValueError("target_concept_or_node_id must be a non-empty string")

    c_nid_map = theory.concept_node_id_map()
    if target_key in theory.nodes:
        root_nid = target_key
    elif target_key in c_nid_map:
        root_nid = c_nid_map[target_key]
    elif f"concept:{target_key}" in theory.nodes:
        root_nid = f"concept:{target_key}"
    else:
        raise KeyError(f"Unknown target concept or node ID: {target_concept_or_node_id!r}")

    # Build directed actual-dependency adjacency across child links, concept callers, bound wormholes, & active shared deps
    actual_children: dict[str, set[str]] = {}
    bound_wids_by_src: dict[str, set[str]] = {}
    cand_wids_by_node: dict[str, set[str]] = {}
    ambiguous_dep_targets: dict[str, set[str]] = {}

    for nd in theory.nodes.values():
        for cid in nd.child_node_ids:
            if cid in theory.nodes:
                actual_children.setdefault(nd.node_id, set()).add(cid)
        for pid in (
            *nd.parent_node_ids,
            *nd.metadata.get("dependency_node_ids", ()),
            *nd.metadata.get("requested_dependencies", ()),
            *theory._executable_parent_ids(nd),
        ):
            if pid in theory.nodes and (nd.epistemic_status == "active" or pid in nd.parent_node_ids):
                actual_children.setdefault(str(pid), set()).add(nd.node_id)

        if nd.layer_role == "concept":
            raw_c = nd.metadata.get("concept_contract") or {}
            dep_cids = (
                *(str(k) for k in (raw_c.get("dependency_concept_versions") or {}).keys()),
                *extract_called_concepts([str(raw_c.get("body_ir", ""))]),
            )
            for d_cid in dep_cids:
                if d_cid in c_nid_map and nd.epistemic_status == "active":
                    actual_children.setdefault(c_nid_map[d_cid], set()).add(nd.node_id)
        elif nd.epistemic_status == "active":
            called_cids = list(extract_node_called_concepts(nd))
            called_cids.extend(str(k) for k in (nd.metadata.get("bound_concept_versions") or {}).keys())
            for cid_ref in theory._transitive_called_concepts(called_cids):
                if cid_ref in c_nid_map:
                    actual_children.setdefault(c_nid_map[cid_ref], set()).add(nd.node_id)

        for dep_ev in _iter_node_shared_dependency_records(nd):
            dep_ref = dep_ev.dependency_id
            src_nid = dep_ref if dep_ref in theory.nodes else c_nid_map.get(dep_ref, "")
            if not src_nid:
                continue
            src_node = theory.nodes[src_nid]
            if (
                nd.epistemic_status == "active"
                and dep_ev.epistemic_tier in {"transfer_supported", "active_shared"}
                and dep_ev.remaining_ambiguity == "none"
                and dep_ev.source_model_version == src_node.version
                and (nd.domain == "*" or dep_ev.target_domain == nd.domain)
                and dep_ev.supporting_observation_ids
                and all(
                    (obl := theory.obligations.get(eid)) is not None
                    and (obl.observation.domain in (src_node.domain, nd.domain)
                         or src_nid in obl.bound_node_versions or nd.node_id in obl.bound_node_versions)
                    for eid in dep_ev.supporting_observation_ids
                )
                and (
                    dep_ref in extract_node_called_concepts(nd, include_bindings=False)
                    or (dep_ev.identified_parameter_directions
                        and _source_parameter_directions(src_node).issuperset(dep_ev.identified_parameter_directions))
                )
            ):
                actual_children.setdefault(src_nid, set()).add(nd.node_id)
            else:
                ambiguous_dep_targets.setdefault(src_nid, set()).add(nd.node_id)

    for wid, wh in theory.wormholes.items():
        eff_st = theory._effective_wormhole_status(wh)
        if eff_st == "revoked":
            continue
        src_nd = theory.nodes.get(wh.source_node_id)
        tgt_nd = theory.nodes.get(wh.target_node_id)
        if src_nd is None or tgt_nd is None:
            continue
        is_bound = eff_st == "validated" or tgt_nd.metadata.get("bound_wormhole_id") == wid
        if is_bound and tgt_nd.epistemic_status == "active":
            if not DynamicRevisionBlanket._is_stopped_by_d_separation(theory, src_nd, tgt_nd):
                actual_children.setdefault(wh.source_node_id, set()).add(wh.target_node_id)
                bound_wids_by_src.setdefault(wh.source_node_id, set()).add(wid)
            else:
                cand_wids_by_node.setdefault(wh.source_node_id, set()).add(wid)
        else:
            cand_wids_by_node.setdefault(wh.source_node_id, set()).add(wid)
            cand_wids_by_node.setdefault(wh.target_node_id, set()).add(wid)

    # BFS for `b_verify` (`ActualDependencyClosure`)
    b_verify: set[str] = {root_nid}
    bound_wids: set[str] = set()
    bfs_q: deque[str] = deque([root_nid])
    while bfs_q:
        cur_id = bfs_q.popleft()
        bound_wids.update(bound_wids_by_src.get(cur_id, ()))
        for nxt_id in sorted(actual_children.get(cur_id, ())):
            if nxt_id not in b_verify:
                b_verify.add(nxt_id)
                bfs_q.append(nxt_id)

    verified_concept_ids: set[str] = set()
    for nid in b_verify:
        nd = theory.nodes.get(nid)
        if nd is not None and nd.layer_role == "concept":
            raw_cc = nd.metadata.get("concept_contract") or {}
            if raw_cc.get("concept_id"):
                verified_concept_ids.add(str(raw_cc["concept_id"]))

    # Construct `b_inspect` (`RelatedHypotheses >= ActualDependencyClosure`)
    b_inspect: set[str] = set(b_verify)
    cand_wids: set[str] = set()
    for nid in sorted(b_verify):
        nd = theory.nodes.get(nid)
        if nd is None:
            continue
        b_inspect.update(pid for pid in nd.parent_node_ids if pid in theory.nodes)
        b_inspect.update(cid for cid in nd.child_node_ids if cid in theory.nodes)
        b_inspect.update(wid_p for wid_p in nd.wormhole_peer_ids if wid_p in theory.nodes)
        b_inspect.update(ambiguous_dep_targets.get(nid, ()))
        cand_wids.update(cand_wids_by_node.get(nid, ()))
        if nd.layer_role == "concept":
            raw_c = nd.metadata.get("concept_contract") or {}
            for up_cid in (*(raw_c.get("dependency_concept_versions") or {}).keys(), *extract_called_concepts([str(raw_c.get("body_ir", ""))])):
                if str(up_cid) in c_nid_map:
                    b_inspect.add(c_nid_map[str(up_cid)])
        else:
            for up_cid in extract_node_called_concepts(nd):
                if up_cid in c_nid_map:
                    b_inspect.add(c_nid_map[up_cid])
        for wid, wh in theory.wormholes.items():
            if theory._effective_wormhole_status(wh) == "revoked":
                continue
            if wh.source_node_id == nid and wh.target_node_id in theory.nodes:
                b_inspect.add(wh.target_node_id)
                if wid not in bound_wids:
                    cand_wids.add(wid)
            elif wh.target_node_id == nid and wh.source_node_id in theory.nodes:
                b_inspect.add(wh.source_node_id)
                if wid not in bound_wids:
                    cand_wids.add(wid)

    unlinked_candidates: set[str] = set()
    if include_unlinked_candidates:
        root_nd = theory.nodes[root_nid]
        root_svars, _ = canonical_node_source_roles(root_nd)
        ref_arity = len(root_svars)
        for cand_nid in sorted(theory.nodes.keys()):
            if cand_nid in b_verify:
                continue
            cand_nd = theory.nodes[cand_nid]
            if cand_nd.epistemic_status != "active" or cand_nd.layer_role == "concept":
                continue
            if not (cand_nd.basis_terms or cand_nd.metadata.get("symbolic_mechanism")):
                continue
            c_svars, _ = canonical_node_source_roles(cand_nd)
            k_c = len(c_svars)
            if 1 <= k_c <= 4 and (ref_arity == 0 or k_c >= ref_arity):
                unlinked_candidates.add(cand_nid)
                b_inspect.add(cand_nid)

    global_tags = {"*", "global", "abstract", "concept"}
    affected_domains: set[str] = set()
    for nid in b_verify:
        nd = theory.nodes.get(nid)
        if nd is None:
            continue
        if nd.domain in {"*", "global", "abstract"}:
            affected_domains.update(str(d) for d in (nd.metadata.get("domain_role_maps") or {}).keys())
        elif nd.domain not in global_tags:
            affected_domains.add(nd.domain)

    affected_obligation_ids: list[str] = []
    for eid in sorted(theory.obligations.keys()):
        obl = theory.obligations[eid]
        if (
            obl.domain in affected_domains
            or bool(set(obl.bound_node_versions.keys()) & b_verify)
            or bool(set(obl.bound_concept_versions.keys()) & verified_concept_ids)
        ):
            affected_obligation_ids.append(eid)
            if obl.domain not in global_tags:
                affected_domains.add(obl.domain)

    all_concrete_domains: set[str] = {
        nd.domain for nd in theory.nodes.values() if nd.domain not in global_tags
    } | {
        obl.domain for obl in theory.obligations.values() if obl.domain not in global_tags
    }
    unrelated_protected_domains = sorted(all_concrete_domains - affected_domains)

    return {
        "target_id": target_key,
        "resolved_root_node_id": root_nid,
        "b_verify_node_ids": sorted(b_verify),
        "b_inspect_node_ids": sorted(b_inspect),
        "actual_dependency_closure": sorted(b_verify),
        "related_hypotheses": sorted(b_inspect - b_verify),
        "unlinked_relift_candidate_ids": sorted(unlinked_candidates),
        "bound_wormhole_ids": sorted(bound_wids),
        "candidate_wormhole_ids": sorted(cand_wids),
        "affected_obligation_ids": affected_obligation_ids,
        "protected_obligation_ids": sorted(set(theory.obligations.keys()) - set(affected_obligation_ids)),
        "affected_domains": sorted(affected_domains),
        "unrelated_protected_domains": unrelated_protected_domains,
    }


def audit_blanket_with_fault_injection(
    theory: GlobalTheoryState,
    candidate_theory: GlobalTheoryState,
    *,
    fault_mode: str = "none",
) -> dict[str, Any]:
    """Audit `DynamicRevisionBlanket` against full re-verification with controlled fault injection (`Z05`).

    Supported `fault_mode` values:
      - `"none"`: clean audit; reports `v_blanket_over_v_full` ONLY when verdicts & certificates match 100%;
      - `"drop_dependency_edge"` / `"missing_dependency"`: omits downstream dependent edge(s) from `b_verify`;
      - `"stale_certificate"`: injects stale extension/obligation certificate metadata;
      - `"skip_cache_invalidation"` / `"cache_poison"`: skips invalidating cached obligation predictions on changed guards/versions.
    """
    mode = str(fault_mode).strip()
    if mode not in _SUPPORTED_FAULT_MODES:
        raise ValueError(f"Unsupported fault_mode {fault_mode!r}; expected one of {sorted(_SUPPORTED_FAULT_MODES)}")

    prior_clone = theory.clone(purpose="isolated_evaluation")
    cand_clone = candidate_theory.clone(purpose="isolated_evaluation")

    true_blanket = DynamicRevisionBlanket.compute_candidate_blanket(prior_clone, cand_clone)
    audited_blanket = RevisionBlanketResult(
        conflict_evidence_id=true_blanket.conflict_evidence_id,
        b_edit_nodes=list(true_blanket.b_edit_nodes),
        b_verify_nodes=list(true_blanket.b_verify_nodes),
        b_inspect_nodes=list(true_blanket.b_inspect_nodes),
        b_boundary_nodes=list(true_blanket.b_boundary_nodes),
        obligations_to_reverify=list(true_blanket.obligations_to_reverify),
        obligations_certificate_reused=list(true_blanket.obligations_certificate_reused),
        expanded_to_global=true_blanket.expanded_to_global,
        boundary_certificates=dict(true_blanket.boundary_certificates),
        d_separated_stopped_nodes=list(true_blanket.d_separated_stopped_nodes),
    )

    if mode in {"drop_dependency_edge", "missing_dependency"}:
        old_nids = set(prior_clone.nodes.keys())
        new_nids = set(cand_clone.nodes.keys())
        direct_changed = old_nids ^ new_nids
        for nid in old_nids & new_nids:
            if prior_clone.nodes[nid].to_dict() != cand_clone.nodes[nid].to_dict():
                direct_changed.add(nid)
        transitive_deps = set(true_blanket.b_verify_nodes) - direct_changed
        if transitive_deps:
            reduced_b_verify = sorted(set(true_blanket.b_verify_nodes) - transitive_deps)
            audited_blanket.b_verify_nodes = reduced_b_verify
            moved_eids = [
                eid
                for eid in audited_blanket.obligations_to_reverify
                if eid in prior_clone.obligations
                and _has_reusable_prediction(prior_clone.obligations[eid])
                and not (set(prior_clone.obligations[eid].bound_node_versions.keys()) & set(reduced_b_verify))
            ]
            if not moved_eids:
                moved_eids = [
                    eid
                    for eid in audited_blanket.obligations_to_reverify
                    if eid in prior_clone.obligations and _has_reusable_prediction(prior_clone.obligations[eid])
                ][:1]
        else:
            audited_blanket.b_verify_nodes = []
            moved_eids = [
                eid
                for eid in audited_blanket.obligations_to_reverify
                if eid in prior_clone.obligations and _has_reusable_prediction(prior_clone.obligations[eid])
            ]
        if moved_eids:
            audited_blanket.obligations_to_reverify = [
                eid for eid in audited_blanket.obligations_to_reverify if eid not in set(moved_eids)
            ]
            audited_blanket.obligations_certificate_reused = sorted(
                set(audited_blanket.obligations_certificate_reused) | set(moved_eids)
            )

    elif mode == "stale_certificate":
        target_active = next(
            (nd for nd in cand_clone.nodes.values() if nd.epistemic_status == "active"),
            None,
        )
        if target_active is not None:
            stale_cert = ConservativeExtensionCert(
                certificate_id="fault_injected_stale_cert",
                action="Generalize",
                candidate_node_id=target_active.node_id,
                parent_node_ids=list(target_active.parent_node_ids),
                old_success_preservation=1.0,
                residual_explanation_gain=0.1,
                limiting_case_reduction_fidelity=1.0,
                mdl_compression_delta=-1.0,
                novel_prediction_readiness=1.0,
                max_historical_regression=0.0,
                relation_types=["GENERALIZES", "PRESERVES_SUCCESS_CASES"],
                approved=True,
                reason="injected_stale_certificate",
                candidate_node_version=target_active.version,
                candidate_semantic_digest="0" * 64,
                candidate_guard_digest=target_active.guard_digest(),
            )
            cand_clone.certificates.append(stale_cert)
        for eid in audited_blanket.obligations_certificate_reused[:1]:
            if eid in prior_clone.obligations:
                prior_clone.obligations[eid].certificate_hash = canonical_json_hash({"stale_fault": eid})

    elif mode in {"skip_cache_invalidation", "cache_poison"}:
        stale_cached_eids = [
            eid
            for eid in audited_blanket.obligations_to_reverify
            if eid in prior_clone.obligations and _has_reusable_prediction(prior_clone.obligations[eid])
        ]
        if stale_cached_eids:
            audited_blanket.obligations_to_reverify = [
                eid for eid in audited_blanket.obligations_to_reverify if eid not in set(stale_cached_eids)
            ]
            audited_blanket.obligations_certificate_reused = sorted(
                set(audited_blanket.obligations_certificate_reused) | set(stale_cached_eids)
            )
        if audited_blanket.obligations_certificate_reused and (mode == "cache_poison" or not stale_cached_eids):
            eid0 = audited_blanket.obligations_certificate_reused[0]
            prior_clone.obligations[eid0].bound_guard_digest = "uninvalidated_stale_guard_digest"

    parity = verify_blanket_equivalence_with_full_reverify(prior_clone, cand_clone, blanket=audited_blanket)

    reverify_set = set(audited_blanket.obligations_to_reverify)
    reused_only = [eid for eid in audited_blanket.obligations_certificate_reused if eid not in reverify_set]

    mismatched_prediction_ids: list[str] = []
    uninvalidated_cache_ids: list[str] = []
    stale_certificate_ids: list[str] = []

    fresh_ledger: dict[str, bool] = {}

    def _obligation_is_fresh(eid: str) -> bool:
        if eid not in fresh_ledger:
            saved = cand_clone.obligations.get(eid)
            if saved is None:
                fresh_ledger[eid] = False
            elif not saved.is_currently_validated:
                prior_obl = prior_clone.obligations.get(eid)
                current = cand_clone.explain_obligation(saved, update_ledger=False)
                fresh_ledger[eid] = (
                    prior_obl is not None
                    and not prior_obl.is_currently_validated
                    and not current.is_currently_validated
                    and saved.certificate_hash == current.certificate_hash
                    and saved.bound_guard_digest == current.bound_guard_digest
                    and saved.bound_node_versions == current.bound_node_versions
                    and saved.bound_concept_versions == current.bound_concept_versions
                    and _predictions_equal(saved.prediction_result, current.prediction_result)
                )
            else:
                current = cand_clone.explain_obligation(saved, update_ledger=False)
                fresh_ledger[eid] = (
                    current.is_currently_validated
                    and saved.certificate_hash == current.certificate_hash
                    and saved.bound_guard_digest == current.bound_guard_digest
                    and saved.bound_node_versions == current.bound_node_versions
                    and saved.bound_concept_versions == current.bound_concept_versions
                    and _predictions_equal(saved.prediction_result, current.prediction_result)
                )
        return fresh_ledger[eid]

    for cert in cand_clone.certificates:
        if not cert.approved or is_certificate_currently_valid(cand_clone, cert):
            continue
        node = cand_clone.nodes.get(cert.candidate_node_id)
        if node is None or node.epistemic_status != "active":
            continue
        if (
            0 < cert.candidate_node_version < node.version
            and cert.verifier_version in ("m11_v2", "m11_v3")
            and cert.certificate_hash == cert.compute_certificate_hash()
        ):
            # Some earlier certificates lack evidence IDs. Recover their scope
            # from the recorded execution bindings, never from domain alone.
            bound_ids = set(cert.bound_evidence_digests)
            if not bound_ids:
                bound_ids = {
                    eid for state in (prior_clone, cand_clone) for eid, obl in state.obligations.items()
                    if node.node_id in obl.bound_node_versions
                }
            if (
                any(cand_clone.obligations[eid].bound_node_versions.get(node.node_id) == node.version
                    for eid in bound_ids if eid in cand_clone.obligations)
                and all(_obligation_is_fresh(eid) for eid in bound_ids)
                and all(cand_clone.obligations[eid].observation_digest == digest
                        for eid, digest in cert.bound_evidence_digests.items())
            ):
                continue
        stale_certificate_ids.append(cert.certificate_id)

    for eid in reused_only:
        old_obl = prior_clone.obligations.get(eid)
        if old_obl is None:
            uninvalidated_cache_ids.append(eid)
            continue
        full_obl = cand_clone.explain_obligation(old_obl, update_ledger=False)
        if not _predictions_equal(old_obl.prediction_result, full_obl.prediction_result):
            mismatched_prediction_ids.append(eid)
        expected_guard_dig = cand_clone.domain_guard_digest(old_obl.domain)
        if (
            old_obl.bound_guard_digest != expected_guard_dig
            or old_obl.bound_node_versions != full_obl.bound_node_versions
            or old_obl.bound_concept_versions != full_obl.bound_concept_versions
        ):
            uninvalidated_cache_ids.append(eid)
        if not old_obl.certificate_hash or old_obl.certificate_hash != full_obl.certificate_hash:
            stale_certificate_ids.append(f"obl_cert:{eid}")

    dropped_b_verify_ids = sorted(set(true_blanket.b_verify_nodes) - set(audited_blanket.b_verify_nodes))

    defect_reasons: list[str] = []
    if not parity["equivalent"]:
        defect_reasons.append(f"verdict_mismatch:{parity['mismatched_obligation_ids']}")
    if dropped_b_verify_ids:
        defect_reasons.append(f"dropped_dependency_nodes:{dropped_b_verify_ids}")
    if mismatched_prediction_ids:
        defect_reasons.append(f"reused_prediction_drift:{sorted(mismatched_prediction_ids)}")
    if stale_certificate_ids:
        defect_reasons.append(f"stale_certificates:{sorted(stale_certificate_ids)}")
    if uninvalidated_cache_ids:
        defect_reasons.append(f"uninvalidated_cache:{sorted(uninvalidated_cache_ids)}")

    defect_detected = bool(defect_reasons)
    verdict_equivalent = bool(parity["equivalent"])
    if mode != "none" and not defect_detected:
        # No demonstrable injected defect (e.g. no eligible nodes). Such a
        # control cannot validate the blanket or support a verification ratio.
        defect_reasons.append("injected_fault_not_observed")
    full_equivalent = verdict_equivalent and not defect_reasons

    v_blanket = int(parity["blanket_reverified_count"])
    v_full = int(parity["full_reverify_count"])
    v_ratio: float | None = (
        (0.0 if v_full == 0 else round(float(v_blanket) / float(v_full), 6))
        if full_equivalent
        else None
    )

    return {
        "fault_mode": mode,
        "audit_passed": full_equivalent,
        "equivalent": full_equivalent,
        "verdict_equivalent": verdict_equivalent,
        "defect_detected": defect_detected,
        "defect_reasons": defect_reasons,
        "blanket_passed": bool(parity["blanket_passed"]),
        "full_reverify_passed": bool(parity["full_reverify_passed"]),
        "mismatched_obligation_ids": list(parity["mismatched_obligation_ids"]),
        "mismatched_prediction_ids": sorted(mismatched_prediction_ids),
        "stale_certificate_ids": sorted(stale_certificate_ids),
        "uninvalidated_cache_obligation_ids": sorted(uninvalidated_cache_ids),
        "dropped_b_verify_node_ids": dropped_b_verify_ids,
        "v_blanket": v_blanket,
        "v_full": v_full,
        "v_blanket_over_v_full": v_ratio,
    }
