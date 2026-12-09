"""
Hegel v2 SciGym — Exact Machine-Checkable T- Universal Anti-Tree Certificates.

Implements THREE mathematically sound, trajectory-conditioned T- certificates over SBML ODE models:
1. `StoichiometricConservationCliff` (Exact Stoichiometric Support Min-Cut):
   - Let F be pure-reaction-governed floating species (excluding boundary, constant, rule/event targets).
   - For any left-nullspace vector `c` with `c^T S_A == 0`, EVERY kinetic law `v(x)` inside
     stoichiometry `S_A` preserves `c^T n(t) == c^T n(0)` in physical species amounts!
   - Violation `max_t |c^T (n(t) - n(0))| > tol` provably refutes ALL kinetic laws inside `S_A`
     AND outwardly refutes EVERY reaction extension `r` orthogonal to `c` (`c^T S_r == 0`),
     emitting the exact minimal stoichiometric rescue cut (leaking species subset & flux direction)!
   - Cleanly distinguishes `zero_row_isolation` (`|supp(c)| == 1`) vs `multi_species_conservation` (`|supp(c)| >= 2`).
2. `PerturbationCausalConeCliff` (Active Perturbation Reachability Min-Cut):
   - Let `G_A` be the complete directed species-dependency graph of model `A` (including reactants,
     reversible products, modifiers, and ALL transitive `<ci>` symbols in kinetic laws, rules, and events).
   - If active perturbation `change_initial_concentration(u)` shifts observed species `v` beyond tolerance,
     then EVERY model where `v` is NOT reachable from `u` in `G_A` satisfies `dx_v(t)/dx_u(0) == 0`
     identically for ALL kinetics & ALL parameters!
   - Outwardly refutes all disconnected topology extensions and emits exact missing causal bridges `(u, v)`.
3. `ObservabilityAmbiguityCliff` (Hegel v6 §6.0 Representation-Insufficiency Lower Bound):
   - Given a proposed kinetic-regulator variable subset `T` for predicting derivative `dn_i/dt`,
     checks colliding state pairs `(t1, t2)` where `||x_T(t1) - x_T(t2)|| <= delta` yet
     `|dn_i/dt(t1) - dn_i/dt(t2)| > eps`, certifying that view `T` is missing a causal regulator/modifier!
"""

from typing import Any
import networkx as nx
import numpy as np

from hegel_v2_scigym.sbml_oracle import parse_sbml_structure


def certify_stoichiometric_conservation_cliff(
    sbml_xml: str,
    observed_trajs: list[dict[str, Any]],
    abs_tol: float = 1e-4,
    rel_tol: float = 2e-3,
) -> dict[str, Any]:
    """
    T- Certificate 1 (Stoichiometric Conservation-Law Reachability Cliff):
    Checks left-nullspace conservation invariants `c^T S_A == 0` in physical species amounts `n(t)`
    across all observed trajectories (`observe()` + any active perturbations).
    """
    info = parse_sbml_structure(sbml_xml)
    F = info["pure_reaction_species"]
    S = info["stoichiometry_matrix"]  # shape [|F|, |R|]

    if len(F) == 0:
        return {
            "certificate_type": "stoichiometric_conservation_cliff",
            "applicable": False,
            "refuted": False,
            "num_pure_species": 0,
            "nullspace_dim": 0,
            "zero_row_violations": [],
            "multi_species_violations": [],
            "violated_invariants": [],
        }

    # Compute exact orthonormal basis of left nullspace ker(S^T) via SVD!
    if S.shape[1] == 0:
        C_basis = np.eye(len(F), dtype=np.float64)
    else:
        U, sv, _ = np.linalg.svd(S, full_matrices=True)
        rank = int(np.sum(sv > 1e-10 * max(1.0, float(sv[0])))) if sv.size > 0 else 0
        C_basis = U[:, rank:].T  # shape [null_dim, |F|]

    # Prefer interpretable sparse canonical vectors: explicitly isolate zero-rows first, then remaining multi-species invariants!
    zero_row_mask = (np.sum(np.abs(S), axis=1) < 1e-12) if S.shape[1] > 0 else np.ones(len(F), dtype=bool)
    active_idx = [i for i in range(len(F)) if not zero_row_mask[i]]

    invariant_vectors: list[tuple[str, np.ndarray]] = []
    for i in range(len(F)):
        if zero_row_mask[i]:
            e = np.zeros(len(F), dtype=np.float64)
            e[i] = 1.0
            invariant_vectors.append(("zero_row_isolation", e))

    if len(active_idx) > 0 and S.shape[1] > 0:
        S_sub = S[active_idx, :]
        U_sub, sv_sub, _ = np.linalg.svd(S_sub, full_matrices=True)
        r_sub = int(np.sum(sv_sub > 1e-10 * max(1.0, float(sv_sub[0])))) if sv_sub.size > 0 else 0
        for col in range(r_sub, U_sub.shape[1]):
            c_full = np.zeros(len(F), dtype=np.float64)
            c_full[active_idx] = U_sub[:, col]
            # Normalize L2 = 1 and deterministic sign (largest-magnitude entry positive)
            k_max = int(np.argmax(np.abs(c_full)))
            if c_full[k_max] < 0:
                c_full = -c_full
            invariant_vectors.append(("multi_species_conservation", c_full))

    zero_row_viols = []
    multi_viols = []

    for inv_kind, c in invariant_vectors:
        supp_idx = [i for i in range(len(F)) if abs(c[i]) > 1e-6]
        supp_species = [F[i] for i in supp_idx]
        worst_dev = 0.0
        worst_tol = 0.0
        worst_signed = 0.0
        worst_traj_idx = -1

        for t_idx, tr in enumerate(observed_trajs):
            amt_map = tr.get("amount", {})
            if not all(sp in amt_map for sp in supp_species):
                continue
            mat = np.stack([amt_map[sp] for sp in supp_species], axis=1)  # [T, |supp|]
            c_sub = c[supp_idx]
            proj = mat @ c_sub
            diffs = proj - proj[0]
            k_w = int(np.argmax(np.abs(diffs)))
            dev = float(abs(diffs[k_w]))
            scale = float(np.max(np.abs(mat) @ np.abs(c_sub)))
            tol = abs_tol + rel_tol * scale
            if dev > tol and dev > worst_dev:
                worst_dev = dev
                worst_tol = tol
                worst_signed = float(diffs[k_w])
                worst_traj_idx = t_idx

        if worst_traj_idx >= 0:
            entry = {
                "kind": inv_kind,
                "support_species": supp_species,
                "weights": [round(float(c[i]), 6) for i in supp_idx],
                "max_abs_violation": round(worst_dev, 8),
                "tolerance": round(worst_tol, 8),
                "signed_delta": round(worst_signed, 8),
                "witness_traj_idx": worst_traj_idx,
                "vetoed_family_rule": "all_reactions_orthogonal_to_c (c^T S_r == 0)",
            }
            if inv_kind == "zero_row_isolation":
                zero_row_viols.append(entry)
            else:
                multi_viols.append(entry)

    all_viols = zero_row_viols + multi_viols
    return {
        "certificate_type": "stoichiometric_conservation_cliff",
        "applicable": True,
        "refuted": len(all_viols) > 0,
        "num_pure_species": len(F),
        "nullspace_dim": int(C_basis.shape[0]),
        "num_zero_row_violations": len(zero_row_viols),
        "num_multi_species_violations": len(multi_viols),
        "zero_row_violations": zero_row_viols,
        "multi_species_violations": multi_viols,
        "violated_invariants": all_viols,
    }


def certify_perturbation_causal_cone_cliff(
    sbml_xml: str,
    base_traj: dict[str, Any],
    single_species_perts: list[tuple[str, dict[str, Any]]],
    abs_tol: float = 1e-4,
    rel_tol: float = 2e-3,
    species_numerical_jitter: dict[str, float] | None = None,
    separatrix_rel_cutoff: float = 1e-3,
) -> dict[str, Any]:
    """
    T- Certificate 2 (Active Perturbation Causal-Cone Reachability Min-Cut):
    For each active single-species perturbation `(perturbed_u, pert_traj)`, checks every observed
    species `v` whose trajectory shifted significantly relative to `base_traj`.
    If `v` is NOT reachable from `u` in the complete SBML dependency graph `G_A`, EVERY model
    lacking a directed causal path `u ~> v` has `dx_v(t)/dx_u(0) == 0` identically -> REFUTED!

    Soundness Guard for Separatrix/Bistable ODEs:
    When `species_numerical_jitter` (from a black-box dual-tolerance replicate check on the
    unperturbed trajectory) shows `jitter(v) > abs_tol + separatrix_rel_cutoff * scale(v)`,
    trajectory `v` sits on a numerically unstable separatrix/bifurcation and is excluded from
    deterministic causal-cone refutation to preserve 0% false vetoes.
    """
    info = parse_sbml_structure(sbml_xml)
    G = info["dependency_graph"]
    if info["has_algebraic_rule"]:
        return {
            "certificate_type": "perturbation_causal_cone_cliff",
            "applicable": False,
            "refuted": False,
            "missing_causal_paths": [],
            "abstained_unstable_species": [],
            "num_perturbations_checked": len(single_species_perts),
        }

    base_conc = base_traj["conc"]
    unstable_species = set()
    if species_numerical_jitter:
        for v, y_base in base_conc.items():
            jv = float(species_numerical_jitter.get(v, 0.0))
            v_scale = float(np.max(np.abs(y_base)))
            if (not np.isfinite(jv)) or jv > (abs_tol + separatrix_rel_cutoff * v_scale):
                unstable_species.add(v)

    missing_paths = []
    for u, pert_traj in single_species_perts:
        if u not in G:
            continue
        reachable = nx.descendants(G, u) | {u}
        pert_conc = pert_traj["conc"]
        for v, y_base in base_conc.items():
            if v == u or v in unstable_species or v not in pert_conc:
                continue
            y_pert = pert_conc[v]
            if y_pert.shape != y_base.shape:
                continue
            diff = float(np.max(np.abs(y_pert - y_base)))
            scale = float(max(np.max(np.abs(y_base)), np.max(np.abs(y_pert))))
            jit = float(species_numerical_jitter.get(v, 0.0)) if species_numerical_jitter else 0.0
            tol = abs_tol + rel_tol * scale + 20.0 * jit
            if diff > tol and v not in reachable:
                missing_paths.append({
                    "perturbed_source": u,
                    "affected_target": v,
                    "max_abs_shift": round(diff, 8),
                    "tolerance": round(tol, 8),
                    "vetoed_family_rule": f"all_topologies_without_directed_path({u} ~> {v})",
                })

    return {
        "certificate_type": "perturbation_causal_cone_cliff",
        "applicable": True,
        "refuted": len(missing_paths) > 0,
        "num_missing_causal_paths": len(missing_paths),
        "missing_causal_paths": missing_paths,
        "abstained_unstable_species": sorted(unstable_species),
        "num_perturbations_checked": len(single_species_perts),
    }


def diagnose_observability_ambiguity(
    observed_trajs: list[dict[str, Any]],
    target_species: str,
    view_species: list[str],
    state_rel_radius: float = 0.02,
    deriv_rel_gap: float = 0.25,
) -> dict[str, Any]:
    """
    Soft Diagnostic (Hegel v6 §6.0 State-Ambiguity Regulator Hint — NOT a hard zero-false-veto certificate!):
    Because stiff/ultrasensitive Hill kinetics (e.g. y^4/(1e-4 + y^4)) can legitimately exhibit large
    derivative jumps inside a finite `state_rel_radius` ball, this function is strictly a soft ranking
    diagnostic (`is_hard_veto=False`) for suggesting missing modifiers, NEVER an unconditional hard veto.
    """
    states = []
    derivs = []
    meta = []

    for tr_idx, tr in enumerate(observed_trajs):
        t = tr["time"]
        amt = tr["amount"]
        if target_species not in amt or not all(v in amt for v in view_species) or len(t) < 5:
            continue
        dt_arr = np.gradient(amt[target_species], t)
        X_view = np.stack([amt[v][2:-2] for v in view_species], axis=1)
        d_sub = dt_arr[2:-2]
        states.append(X_view)
        derivs.append(d_sub)
        for k in range(len(d_sub)):
            meta.append((tr_idx, float(t[k + 2])))

    if not states:
        return {
            "certificate_type": "soft_observability_ambiguity_diagnostic",
            "is_hard_veto": False,
            "applicable": False,
            "flagged": False,
            "target_species": target_species,
            "view_species": view_species,
        }

    X = np.vstack(states)
    D = np.concatenate(derivs)
    if len(D) > 300:
        idx = np.linspace(0, len(D) - 1, 300, dtype=int)
        X, D = X[idx], D[idx]
        meta = [meta[i] for i in idx]

    x_scale = np.maximum(np.ptp(X, axis=0), 1e-9)
    X_norm = X / x_scale
    d_scale = float(np.max(np.abs(D)))
    if d_scale < 1e-7:
        return {
            "certificate_type": "soft_observability_ambiguity_diagnostic",
            "is_hard_veto": False,
            "applicable": True,
            "flagged": False,
            "target_species": target_species,
            "view_species": view_species,
            "max_collision_deriv_gap": 0.0,
        }

    diff_x = np.max(np.abs(X_norm[:, None, :] - X_norm[None, :, :]), axis=2)
    diff_d = np.abs(D[:, None] - D[None, :])
    close_mask = (diff_x <= state_rel_radius) & (np.triu(np.ones((len(D), len(D)), dtype=bool), k=1))
    if not np.any(close_mask):
        return {
            "certificate_type": "soft_observability_ambiguity_diagnostic",
            "is_hard_veto": False,
            "applicable": True,
            "flagged": False,
            "target_species": target_species,
            "view_species": view_species,
            "max_collision_deriv_gap": 0.0,
        }

    masked_d = np.where(close_mask, diff_d, -1.0)
    flat_k = int(np.argmax(masked_d))
    i_w, j_w = divmod(flat_k, len(D))
    gap = float(diff_d[i_w, j_w])
    rel_gap = gap / d_scale
    flagged = rel_gap > deriv_rel_gap

    return {
        "certificate_type": "soft_observability_ambiguity_diagnostic",
        "is_hard_veto": False,
        "applicable": True,
        "flagged": flagged,
        "target_species": target_species,
        "view_species": view_species,
        "max_collision_deriv_gap": round(gap, 8),
        "relative_deriv_gap": round(rel_gap, 4),
        "witness_pair": {
            "point_1": {"traj_idx": meta[i_w][0], "time": round(meta[i_w][1], 5), "deriv": round(float(D[i_w]), 6)},
            "point_2": {"traj_idx": meta[j_w][0], "time": round(meta[j_w][1], 5), "deriv": round(float(D[j_w]), 6)},
            "norm_state_dist": round(float(diff_x[i_w, j_w]), 6),
        } if flagged else None,
    }
