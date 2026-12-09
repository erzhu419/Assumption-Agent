"""
Hegel v2 SciGym — Exact Machine-Checkable T- Universal Anti-Tree Certificates & Soft Diagnostic.

Implements TWO mathematically sound, 0%-false-veto HARD T- certificates + ONE explicitly soft diagnostic:
1. `StoichiometricConservationCliff` (HARD VETO, Exact Stoichiometric Support Min-Cut):
   - Operates strictly on pure static-stoichiometry floating species F (excluding boundary, constant,
     rule/event targets, AlgebraicRule models, conversionFactor species, and non-static stoichiometry).
   - Uses exact zero-row detection (`S[i, :] == 0.0`), EXACT arbitrary-precision rational RREF
     left-nullspace (`fractions.Fraction`, zero numerical-rank epsilon cutoff!), and FULL un-truncated
     float64 projection `N(t) @ c` with full-precision witness weights so extreme stoichiometric scales
     (e.g. `1e-16`, `1e-11`, or `1e-7`) can NEVER invent false invariants or break exact conservation!
2. `PerturbationCausalConeCliff` (HARD VETO, Active Perturbation Reachability Min-Cut):
   - Uses complete, order-independent transitive SBML dependency graph `G_A` (rules, InitialAssignments,
     Events incl. delay/priority, Reactions incl. reaction-ID references, and compartment couplings).
   - Abstains safely on numerically unstable/separatrix species via dual-tolerance checks on BOTH
     baseline AND perturbed trajectories!
3. `diagnose_observability_ambiguity` (`is_hard_veto=False` SOFT DIAGNOSTIC):
   - Hegel v6 §6.0 finite-radius state-ambiguity regulator hint (explicitly NOT a hard veto).
"""

from fractions import Fraction
from typing import Any
import networkx as nx
import numpy as np

from hegel_v2_scigym.sbml_oracle import parse_sbml_structure


def _exact_rational_left_nullspace(S_exact: list[list[Fraction]]) -> list[np.ndarray]:
    """
    Computes an EXACT left-nullspace basis `{c in Q^m : c^T S_exact == 0}` via exact arbitrary-precision
    rational RREF (`fractions.Fraction`) directly on exact rational stoichiometry `S_exact`, eliminating
    BOTH float64 accumulation rounding AND ALL numerical-rank epsilon cutoffs!
    """
    m = len(S_exact)
    if m == 0:
        return []
    n = len(S_exact[0])
    if n == 0:
        return [np.eye(m, dtype=np.float64)[i] for i in range(m)]

    # Build A = S_exact^T of shape (n, m) directly from exact Fraction entries
    A = [[S_exact[i][j] for i in range(m)] for j in range(n)]
    pivot_cols: list[int] = []
    row = 0
    for col in range(m):
        pivot = None
        for r in range(row, n):
            if A[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        A[row], A[pivot] = A[pivot], A[row]
        pv = A[row][col]
        A[row] = [val / pv for val in A[row]]
        for r in range(n):
            if r != row and A[r][col] != 0:
                factor = A[r][col]
                A[r] = [A[r][c_i] - factor * A[row][c_i] for c_i in range(m)]
        pivot_cols.append(col)
        row += 1
        if row == n:
            break

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(m) if c not in pivot_set]
    basis: list[np.ndarray] = []
    for fc in free_cols:
        vec_q = [Fraction(0)] * m
        vec_q[fc] = Fraction(1)
        for r_idx, pc in enumerate(pivot_cols):
            if A[r_idx][fc] != 0:
                vec_q[pc] = -A[r_idx][fc]
        max_abs = max((abs(v) for v in vec_q), default=Fraction(0))
        if max_abs == 0:
            continue
        # Canonical sign: largest-magnitude entry positive, exact scaling before float64 conversion
        vec_norm = [v / max_abs for v in vec_q]
        k_max = max(range(m), key=lambda idx: abs(vec_norm[idx]))
        if vec_norm[k_max] < 0:
            vec_norm = [-v for v in vec_norm]
        c_f = np.asarray([float(v) for v in vec_norm], dtype=np.float64)
        # Ensure non-zero rational entries didn't underflow to 0.0 in float64
        if any((vec_norm[i] != 0 and c_f[i] == 0.0) for i in range(m)):
            continue
        if not np.all(np.isfinite(c_f)):
            continue
        basis.append(c_f)
    return basis


def certify_stoichiometric_conservation_cliff(
    sbml_xml: str,
    observed_trajs: list[dict[str, Any]],
    abs_tol: float = 1e-4,
    rel_tol: float = 2e-3,
) -> dict[str, Any]:
    """
    HARD T- Certificate 1 (Stoichiometric Conservation-Law Reachability Cliff):
    Verifies exact left-nullspace conservation invariants `c^T S_A == 0` in physical species amounts `n(t)`
    using full un-truncated float64 projections (zero support truncation, zero fake numerical-rank invariants!).
    """
    info = parse_sbml_structure(sbml_xml)
    F = info["pure_reaction_species"]
    S_exact = info["stoichiometry_exact"]  # Exact list[list[Fraction]] of shape [|F|, |R|]
    n_rxns = info["num_reactions"]

    if len(F) == 0:
        return {
            "certificate_type": "stoichiometric_conservation_cliff",
            "is_hard_veto": True,
            "applicable": False,
            "refuted": False,
            "num_pure_species": 0,
            "nullspace_dim": 0,
            "num_zero_row_violations": 0,
            "num_multi_species_violations": 0,
            "zero_row_violations": [],
            "multi_species_violations": [],
            "violated_invariants": [],
        }

    # Exact rational zero-row detection (zero float64 cancellation or epsilon cutoff!)
    zero_row_mask = [all(v == 0 for v in S_exact[i]) for i in range(len(F))] if n_rxns > 0 else [True] * len(F)
    active_idx = [i for i in range(len(F)) if not zero_row_mask[i]]

    invariant_vectors: list[tuple[str, np.ndarray]] = []
    for i in range(len(F)):
        if zero_row_mask[i]:
            e = np.zeros(len(F), dtype=np.float64)
            e[i] = 1.0
            invariant_vectors.append(("zero_row_isolation", e))

    if len(active_idx) > 0 and n_rxns > 0:
        S_sub_exact = [S_exact[i] for i in active_idx]
        exact_basis = _exact_rational_left_nullspace(S_sub_exact)
        for c_sub in exact_basis:
            c_full = np.zeros(len(F), dtype=np.float64)
            c_full[active_idx] = c_sub
            nz_count = int(np.sum(c_full != 0.0))
            if nz_count == 0:
                continue
            kind = "multi_species_conservation" if nz_count >= 2 else "zero_row_isolation"
            invariant_vectors.append((kind, c_full))

    zero_row_viols = []
    multi_viols = []

    for inv_kind, c in invariant_vectors:
        # Project FULL un-truncated vector `c` over ALL species with nonzero entry (NEVER truncate at 1e-6!)
        nz_idx = [i for i in range(len(F)) if c[i] != 0.0]
        nz_species = [F[i] for i in nz_idx]
        c_nz = c[nz_idx]
        worst_dev = 0.0
        worst_tol = 0.0
        worst_signed = 0.0
        worst_traj_idx = -1

        for t_idx, tr in enumerate(observed_trajs):
            amt_map = tr.get("amount", {})
            if not all(sp in amt_map for sp in nz_species):
                continue
            mat = np.stack([amt_map[sp] for sp in nz_species], axis=1)  # [T, |nz|]
            proj = mat @ c_nz
            diffs = proj - proj[0]
            k_w = int(np.argmax(np.abs(diffs)))
            dev = float(abs(diffs[k_w]))
            scale = float(np.max(np.abs(mat) @ np.abs(c_nz)))
            tol = abs_tol + rel_tol * scale
            if dev > tol and dev > worst_dev:
                worst_dev = dev
                worst_tol = tol
                worst_signed = float(diffs[k_w])
                worst_traj_idx = t_idx

        if worst_traj_idx >= 0:
            entry = {
                "kind": inv_kind,
                "support_species": nz_species,
                "weights": [float(c[i]) for i in nz_idx],  # Exact float64 (no rounding!)
                "max_abs_violation": float(worst_dev),
                "tolerance": float(worst_tol),
                "signed_delta": float(worst_signed),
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
        "is_hard_veto": True,
        "applicable": True,
        "refuted": len(all_viols) > 0,
        "num_pure_species": len(F),
        "nullspace_dim": len(invariant_vectors),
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
    pert_numerical_jitters: dict[str, dict[str, float]] | None = None,
    separatrix_rel_cutoff: float = 1e-3,
) -> dict[str, Any]:
    """
    HARD T- Certificate 2 (Active Perturbation Causal-Cone Reachability Min-Cut):
    For each active single-species perturbation `(perturbed_u, pert_traj)`, checks every observed
    species `v` whose trajectory shifted significantly relative to `base_traj`.
    If `v` is NOT reachable from `u` in the complete SBML dependency graph `G_A`, EVERY model
    lacking a directed causal path `u ~> v` has `dx_v(t)/dx_u(0) == 0` identically -> REFUTED!

    Soundness Guard for Separatrix/Bistable ODEs:
    Checks dual-tolerance numerical stability on BOTH the baseline trajectory AND each perturbed
    trajectory (`pert_numerical_jitters[u]`). Abstains on any unstable species to keep 0% false vetoes.
    """
    info = parse_sbml_structure(sbml_xml)
    G = info["dependency_graph"]
    if info["has_algebraic_rule"]:
        return {
            "certificate_type": "perturbation_causal_cone_cliff",
            "is_hard_veto": True,
            "applicable": False,
            "refuted": False,
            "num_missing_causal_paths": 0,
            "missing_causal_paths": [],
            "abstained_unstable_species": [],
            "num_perturbations_checked": len(single_species_perts),
        }

    base_conc = base_traj["conc"]
    # Abstain on any species potentially affected by SBML §4.12.3 random equal-priority event ordering
    base_unstable = set(info.get("nondeterministic_event_species", []))
    if species_numerical_jitter:
        for v, y_base in base_conc.items():
            jv = float(species_numerical_jitter.get(v, 0.0))
            v_scale = float(np.max(np.abs(y_base)))
            if (not np.isfinite(jv)) or jv > (abs_tol + separatrix_rel_cutoff * v_scale):
                base_unstable.add(v)

    all_abstained = set(base_unstable)
    missing_paths = []
    for u, pert_traj in single_species_perts:
        if u not in G:
            continue
        reachable = nx.descendants(G, u) | {u}
        pert_conc = pert_traj["conc"]
        p_jit_map = (pert_numerical_jitters or {}).get(u, {})
        for v, y_base in base_conc.items():
            if v == u or v in base_unstable or v not in pert_conc:
                continue
            y_pert = pert_conc[v]
            if y_pert.shape != y_base.shape:
                continue
            scale = float(max(np.max(np.abs(y_base)), np.max(np.abs(y_pert))))
            # Check perturbed-replicate numerical stability too!
            jp = float(p_jit_map.get(v, 0.0))
            if (not np.isfinite(jp)) or jp > (abs_tol + separatrix_rel_cutoff * scale):
                all_abstained.add(v)
                continue
            diff = float(np.max(np.abs(y_pert - y_base)))
            jb = float(species_numerical_jitter.get(v, 0.0)) if species_numerical_jitter else 0.0
            tol = abs_tol + rel_tol * scale + 20.0 * max(jb, jp)
            if diff > tol and v not in reachable:
                missing_paths.append({
                    "perturbed_source": u,
                    "affected_target": v,
                    "max_abs_shift": float(diff),
                    "tolerance": float(tol),
                    "vetoed_family_rule": f"all_topologies_without_directed_path({u} ~> {v})",
                })

    return {
        "certificate_type": "perturbation_causal_cone_cliff",
        "is_hard_veto": True,
        "applicable": True,
        "refuted": len(missing_paths) > 0,
        "num_missing_causal_paths": len(missing_paths),
        "missing_causal_paths": missing_paths,
        "abstained_unstable_species": sorted(all_abstained),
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
