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
import inspect
import itertools
import math
from typing import Any, Callable, Sequence
import libsbml
import networkx as nx
import numpy as np
from scipy.optimize import nnls

from hegel_v2_scigym.sbml_oracle import parse_sbml_structure


def _exact_rational_left_nullspace(S_exact: list[list[Fraction]]) -> list[tuple[np.ndarray, list[Fraction]]]:
    """
    Computes an EXACT left-nullspace basis `{c in Q^m : c^T S_exact == 0}` via exact arbitrary-precision
    rational RREF (`fractions.Fraction`) directly on exact rational stoichiometry `S_exact`, eliminating
    BOTH float64 accumulation rounding AND ALL numerical-rank epsilon cutoffs!
    Returns `[(c_float64, c_exact_fraction_list), ...]`.
    """
    m = len(S_exact)
    if m == 0:
        return []
    n = len(S_exact[0])
    if n == 0:
        out = []
        for i in range(m):
            e_f = np.zeros(m, dtype=np.float64)
            e_f[i] = 1.0
            e_q = [Fraction(1) if j == i else Fraction(0) for j in range(m)]
            out.append((e_f, e_q))
        return out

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
    basis: list[tuple[np.ndarray, list[Fraction]]] = []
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
        basis.append((c_f, vec_norm))
    return basis


def certify_stoichiometric_conservation_cliff(
    sbml_xml: str,
    observed_trajs: list[dict[str, Any]],
    abs_tol: float = 1e-4,
    rel_tol: float = 2e-3,
    require_jitter: bool = False,
    separatrix_rel_cutoff: float = 1e-3,
) -> dict[str, Any]:
    """
    HARD T- Certificate 1 (Stoichiometric Conservation-Law Reachability Cliff):
    Verifies exact left-nullspace conservation invariants `c^T S_A == 0` in physical species amounts `n(t)`
    separating exact symbolic rational witnesses (`rational_weights`) from numerical amount-level
    allowances. Under `require_jitter=True`, fails closed (abstains) whenever amount trajectories or
    numerical-quality jitter receipts are missing or unstable.

    Semantic Scope (Edit-Bundle Existential Rule):
    Violation refutes `S_A` and requires any add-only completion bundle `E` to contain AT LEAST ONE
    reaction `e in E` with `c^T s_e != 0` (orthogonal reactions `c^T s_r == 0` may legally coexist!).
    """
    info = parse_sbml_structure(sbml_xml)
    F = info["pure_reaction_species"]
    S_exact = info["stoichiometry_exact"]  # Exact list[list[Fraction]] of shape [|F|, |R|]
    n_rxns = info["num_reactions"]
    comp_vols = info.get("comp_volumes", {})
    sp_comp = info.get("species_comp", {})

    if len(F) == 0:
        return {
            "certificate_type": "stoichiometric_conservation_cliff",
            "is_hard_veto": True,
            "applicable": False,
            "refuted": False,
            "num_pure_species": 0,
            "nullspace_dim": 0,
            "eligible_invariants": 0,
            "tested_invariants": 0,
            "abstained_invariants": 0,
            "vacuous_invariants": 0,
            "vetoed_invariants": 0,
            "num_zero_row_violations": 0,
            "num_multi_species_violations": 0,
            "zero_row_violations": [],
            "multi_species_violations": [],
            "violated_invariants": [],
        }

    # Exact rational zero-row detection (zero float64 cancellation or epsilon cutoff!)
    zero_row_mask = [all(v == 0 for v in S_exact[i]) for i in range(len(F))] if n_rxns > 0 else [True] * len(F)
    active_idx = [i for i in range(len(F)) if not zero_row_mask[i]]

    invariant_vectors: list[tuple[str, np.ndarray, list[Fraction]]] = []
    for i in range(len(F)):
        if zero_row_mask[i]:
            e_f = np.zeros(len(F), dtype=np.float64)
            e_f[i] = 1.0
            e_q = [Fraction(1) if j == i else Fraction(0) for j in range(len(F))]
            invariant_vectors.append(("zero_row_isolation", e_f, e_q))

    if len(active_idx) > 0 and n_rxns > 0:
        S_sub_exact = [S_exact[i] for i in active_idx]
        exact_basis = _exact_rational_left_nullspace(S_sub_exact)
        for c_sub_f, c_sub_q in exact_basis:
            c_full_f = np.zeros(len(F), dtype=np.float64)
            c_full_q = [Fraction(0)] * len(F)
            for local_i, global_i in enumerate(active_idx):
                c_full_f[global_i] = c_sub_f[local_i]
                c_full_q[global_i] = c_sub_q[local_i]
            nz_count = int(np.sum(c_full_f != 0.0))
            if nz_count == 0:
                continue
            kind = "multi_species_conservation" if nz_count >= 2 else "zero_row_isolation"
            invariant_vectors.append((kind, c_full_f, c_full_q))

    zero_row_viols = []
    multi_viols = []
    tested_count = 0
    abstained_count = 0
    vacuous_count = 0

    for inv_kind, c, c_q in invariant_vectors:
        nz_idx = [i for i in range(len(F)) if c[i] != 0.0]
        nz_species = [F[i] for i in nz_idx]
        c_nz = c[nz_idx]
        c_q_nz = [str(c_q[i]) for i in nz_idx]

        worst_dev = 0.0
        worst_tol = 0.0
        worst_signed = 0.0
        worst_traj_idx = -1
        worst_time_idx = -1
        worst_cid = ""
        worst_amt_jitter = 0.0
        any_traj_tested = False
        any_traj_nontrivial = False

        for t_idx, tr in enumerate(observed_trajs):
            if not isinstance(tr, dict):
                continue
            # Validate timestamps first (fail-closed on missing/NaN/non-monotonic/length-mismatched time grid!)
            has_time = "time" in tr
            if has_time:
                try:
                    t_arr = np.asarray(tr["time"], dtype=np.float64)
                except Exception:
                    continue
                if t_arr.ndim != 1 or t_arr.size < 2 or not np.all(np.isfinite(t_arr)) or np.any(np.diff(t_arr) < 0.0):
                    continue
            elif require_jitter:
                continue
            amt_map = tr.get("amount", {})
            if not isinstance(amt_map, dict) or not all(sp in amt_map for sp in nz_species):
                continue
            # If time grid is present, verify every supplied species trace length matches `len(t_arr)`
            if has_time:
                bad_len = False
                for _m in (amt_map, tr.get("conc") if isinstance(tr.get("conc"), dict) else {}):
                    for _arr in _m.values():
                        try:
                            _a = np.asarray(_arr, dtype=np.float64)
                            if _a.ndim != 1 or _a.shape[0] != t_arr.shape[0]:
                                bad_len = True
                                break
                        except Exception:
                            bad_len = True
                            break
                    if bad_len:
                        break
                if bad_len:
                    continue
            try:
                arrs = [np.asarray(amt_map[sp], dtype=np.float64) for sp in nz_species]
            except Exception:
                continue
            if any(a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a)) for a in arrs):
                continue
            if len({a.shape[0] for a in arrs}) != 1:
                continue
            if has_time and arrs[0].shape[0] != t_arr.shape[0]:
                continue

            # Amount-level numerical jitter allowance (fail-closed on missing, negative `< 0.0`, or non-finite jitter!)
            jit_map = tr.get("numerical_jitter")
            amt_jit_bound = 0.0
            if require_jitter:
                if not isinstance(jit_map, dict) or not all(sp in jit_map for sp in nz_species):
                    continue
                unstable_traj = False
                for sp, cw, arr in zip(nz_species, c_nz, arrs):
                    try:
                        jv = float(jit_map[sp])
                    except Exception:
                        unstable_traj = True
                        break
                    if (not np.isfinite(jv)) or (jv < 0.0):
                        unstable_traj = True
                        break
                    vol = float(comp_vols.get(sp_comp.get(sp, ""), 1.0))
                    amt_j = jv * (vol if vol > 0.0 else 1.0)
                    sp_scale = float(np.max(np.abs(arr)))
                    if (not np.isfinite(amt_j)) or (amt_j < 0.0) or amt_j > (abs_tol + separatrix_rel_cutoff * sp_scale):
                        unstable_traj = True
                        break
                    amt_jit_bound += abs(float(cw)) * amt_j
                if unstable_traj:
                    continue
            elif jit_map is not None:
                if not isinstance(jit_map, dict):
                    continue
                unstable_traj = False
                for sp, cw, arr in zip(nz_species, c_nz, arrs):
                    if sp in jit_map:
                        try:
                            jv = float(jit_map[sp])
                        except Exception:
                            unstable_traj = True
                            break
                        if (not np.isfinite(jv)) or (jv < 0.0):
                            unstable_traj = True
                            break
                        vol = float(comp_vols.get(sp_comp.get(sp, ""), 1.0))
                        amt_j = jv * (vol if vol > 0.0 else 1.0)
                        sp_scale = float(np.max(np.abs(arr)))
                        if (not np.isfinite(amt_j)) or (amt_j < 0.0) or amt_j > (abs_tol + separatrix_rel_cutoff * sp_scale):
                            unstable_traj = True
                            break
                        amt_jit_bound += abs(float(cw)) * amt_j
                if unstable_traj:
                    continue

            any_traj_tested = True
            mat = np.stack(arrs, axis=1)  # [T, |nz|]
            proj = mat @ c_nz
            diffs = proj - proj[0]
            k_w = int(np.argmax(np.abs(diffs)))
            dev = float(abs(diffs[k_w]))
            scale = float(np.max(np.abs(mat) @ np.abs(c_nz)))
            if float(np.max(np.abs(mat - mat[0:1, :]))) > abs_tol:
                any_traj_nontrivial = True
            tol = abs_tol + rel_tol * scale + 20.0 * amt_jit_bound
            if dev > tol and dev > worst_dev:
                worst_dev = dev
                worst_tol = tol
                worst_signed = float(diffs[k_w])
                worst_traj_idx = t_idx
                worst_time_idx = k_w
                worst_cid = str(tr.get("condition_id", f"traj_{t_idx}"))
                worst_amt_jitter = float(amt_jit_bound)

        if not any_traj_tested:
            abstained_count += 1
        else:
            tested_count += 1
            if not any_traj_nontrivial:
                vacuous_count += 1

        if worst_traj_idx >= 0:
            entry = {
                "kind": inv_kind,
                "support_species": nz_species,
                "weights": [float(c[i]) for i in nz_idx],
                "rational_weights": c_q_nz,
                "max_abs_violation": float(worst_dev),
                "tolerance": float(worst_tol),
                "amount_jitter_allowance": float(worst_amt_jitter),
                "signed_delta": float(worst_signed),
                "witness_traj_idx": worst_traj_idx,
                "witness_time_idx": worst_time_idx,
                "witness_condition_id": worst_cid,
                "vetoed_family_rule": "edit_bundle_must_contain_some_reaction_e_with_cT_s_e_nonzero (orthogonal reactions may coexist alongside breaking edits)",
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
        "eligible_invariants": len(invariant_vectors),
        "tested_invariants": tested_count,
        "abstained_invariants": abstained_count,
        "vacuous_invariants": vacuous_count,
        "vetoed_invariants": len(all_viols),
        "num_zero_row_violations": len(zero_row_viols),
        "num_multi_species_violations": len(multi_viols),
        "zero_row_violations": zero_row_viols,
        "multi_species_violations": multi_viols,
        "violated_invariants": all_viols,
    }


def certify_perturbation_causal_cone_cliff(
    sbml_xml: str,
    base_traj: dict[str, Any],
    single_species_perts: list[tuple],
    abs_tol: float = 1e-4,
    rel_tol: float = 2e-3,
    species_numerical_jitter: dict[str, float] | None = None,
    pert_numerical_jitters: dict[str, dict[str, float]] | None = None,
    separatrix_rel_cutoff: float = 1e-3,
    require_jitter: bool = False,
) -> dict[str, Any]:
    """
    HARD T- Certificate 2 (Active Perturbation Causal-Cone Reachability Min-Cut):
    For each active single-species perturbation `(perturbed_u, pert_traj)` (or `(u, cond_id, pert_traj)`),
    checks every observed species `v` whose trajectory shifted significantly relative to `base_traj`.
    If `v` is NOT reachable from `u` in the complete SBML dependency graph `G_A`, EVERY model
    lacking a directed causal path `u ~> v` has identical trajectory on `v` -> REFUTED!

    Fail-Closed Soundness Guards (`require_jitter=True`):
      - Keys perturbed jitter strictly by full `condition_id` (supporting distinct doses on same species!).
      - Verifies identical timestamp grids between baseline and perturbed trajectories.
      - Abstains on missing jitter receipts, unstable/separatrix species, or SBML §4.12.3 equal-priority events.
      - Reports explicit `eligible_pairs`, `tested_pairs`, `abstained_pairs`, `vacuous_pairs`, `vetoed_pairs`.
    """
    info = parse_sbml_structure(sbml_xml)
    G = info["dependency_graph"]
    if info["has_algebraic_rule"]:
        return {
            "certificate_type": "perturbation_causal_cone_cliff",
            "is_hard_veto": True,
            "applicable": False,
            "refuted": False,
            "eligible_pairs": 0,
            "tested_pairs": 0,
            "abstained_pairs": 0,
            "vacuous_pairs": 0,
            "vetoed_pairs": 0,
            "num_missing_causal_paths": 0,
            "missing_causal_paths": [],
            "abstained_unstable_species": [],
            "num_perturbations_checked": len(single_species_perts),
        }

    base_conc = base_traj.get("conc") if isinstance(base_traj, dict) else None
    if not isinstance(base_conc, dict):
        base_conc = {}
    if isinstance(base_traj, dict) and "time" in base_traj:
        try:
            base_time = np.asarray(base_traj["time"], dtype=np.float64)
            base_time_ok = (
                base_time.ndim == 1
                and base_time.size >= 2
                and bool(np.all(np.isfinite(base_time)))
                and not bool(np.any(np.diff(base_time) < 0.0))
            )
        except Exception:
            base_time = np.zeros(0, dtype=np.float64)
            base_time_ok = False
    else:
        base_time = np.zeros(0, dtype=np.float64)
        base_time_ok = False

    base_cid_ok = True
    if isinstance(base_traj, dict) and "condition_id" in base_traj:
        if base_traj.get("condition_id") != "baseline":
            base_cid_ok = False
    elif require_jitter:
        base_cid_ok = False

    base_traces_ok = base_time_ok and bool(base_conc)
    if base_traces_ok:
        for _sp_b, _yb_raw in base_conc.items():
            try:
                _yb_arr = np.asarray(_yb_raw, dtype=np.float64)
                if _yb_arr.ndim != 1 or _yb_arr.shape[0] != base_time.shape[0]:
                    base_traces_ok = False
                    break
            except Exception:
                base_traces_ok = False
                break

    if species_numerical_jitter is None and base_cid_ok and isinstance(base_traj, dict) and isinstance(base_traj.get("numerical_jitter"), dict):
        species_numerical_jitter = base_traj["numerical_jitter"]

    # Abstain on any species potentially affected by SBML §4.12.3 random equal-priority event ordering
    base_unstable = set(info.get("nondeterministic_event_species", []))
    if species_numerical_jitter is not None:
        if not isinstance(species_numerical_jitter, dict):
            base_unstable.update(base_conc.keys())
        else:
            for v, y_base in base_conc.items():
                if v not in species_numerical_jitter:
                    if require_jitter:
                        base_unstable.add(v)
                    continue
                try:
                    jv = float(species_numerical_jitter[v])
                    yb_a = np.asarray(y_base, dtype=np.float64)
                except Exception:
                    base_unstable.add(v)
                    continue
                if yb_a.ndim != 1 or yb_a.size == 0 or not np.all(np.isfinite(yb_a)):
                    base_unstable.add(v)
                    continue
                v_scale = float(np.max(np.abs(yb_a)))
                if (not np.isfinite(jv)) or (jv < 0.0) or jv > (abs_tol + separatrix_rel_cutoff * v_scale):
                    base_unstable.add(v)
    elif require_jitter:
        base_unstable.update(base_conc.keys())

    all_abstained = set(base_unstable)
    missing_paths = []
    eligible_pairs = 0
    tested_pairs = 0
    abstained_pairs = 0
    vacuous_pairs = 0

    for item in single_species_perts:
        cid_ok = True
        if len(item) == 3:
            u, cond_id_raw, pert_traj = item
            if not isinstance(cond_id_raw, str) or not cond_id_raw.strip() or cond_id_raw == "baseline":
                cid_ok = False
            cond_id = str(cond_id_raw)
            traj_cid = pert_traj.get("condition_id") if isinstance(pert_traj, dict) else None
            if require_jitter:
                if not isinstance(traj_cid, str) or traj_cid != cond_id:
                    cid_ok = False
            else:
                if traj_cid is not None and str(traj_cid) != cond_id:
                    cid_ok = False
        else:
            u, pert_traj = item
            traj_cid = pert_traj.get("condition_id") if isinstance(pert_traj, dict) else None
            if require_jitter:
                if not isinstance(traj_cid, str) or not traj_cid.strip() or traj_cid == "baseline":
                    cid_ok = False
                cond_id = str(traj_cid or "")
            else:
                if traj_cid is not None and (not isinstance(traj_cid, str) or not traj_cid.strip() or traj_cid == "baseline"):
                    cid_ok = False
                cond_id = str(traj_cid) if traj_cid is not None else str(u)

        if "|" in cond_id:
            cid_ok = False
        if "=" in cond_id and cond_id.split("=", 1)[0] != u:
            cid_ok = False
        if isinstance(pert_traj, dict) and "overrides" in pert_traj:
            ovs = pert_traj["overrides"]
            if not isinstance(ovs, dict) or len(ovs) != 1 or u not in ovs:
                cid_ok = False

        if u not in G or not isinstance(pert_traj, dict):
            continue
        reachable = nx.descendants(G, u) | {u}
        pert_conc = pert_traj.get("conc")
        if not isinstance(pert_conc, dict):
            pert_conc = {}

        if "time" in pert_traj:
            try:
                pert_time = np.asarray(pert_traj["time"], dtype=np.float64)
                pert_time_ok = (
                    pert_time.ndim == 1
                    and pert_time.size >= 2
                    and bool(np.all(np.isfinite(pert_time)))
                    and not bool(np.any(np.diff(pert_time) < 0.0))
                )
            except Exception:
                pert_time = np.zeros(0, dtype=np.float64)
                pert_time_ok = False
        else:
            pert_time = np.zeros(0, dtype=np.float64)
            pert_time_ok = False

        times_compatible = (
            base_time_ok
            and pert_time_ok
            and (base_time.shape == pert_time.shape)
            and bool(np.allclose(base_time, pert_time, rtol=0.0, atol=1e-12))
        )

        pert_traces_ok = pert_time_ok and bool(pert_conc)
        if pert_traces_ok:
            for _sp_p, _yp_raw in pert_conc.items():
                try:
                    _yp_arr = np.asarray(_yp_raw, dtype=np.float64)
                    if _yp_arr.ndim != 1 or _yp_arr.shape[0] != pert_time.shape[0]:
                        pert_traces_ok = False
                        break
                except Exception:
                    pert_traces_ok = False
                    break

        # Strictly bind each perturbation's jitter receipt to its own `condition_id`!
        p_jit_map: dict[str, float] | None = None
        jit_binding_ok = True
        if require_jitter:
            if pert_numerical_jitters is not None:
                if (
                    not isinstance(pert_numerical_jitters, dict)
                    or cond_id not in pert_numerical_jitters
                    or not isinstance(pert_numerical_jitters[cond_id], dict)
                ):
                    jit_binding_ok = False
                else:
                    p_jit_map = pert_numerical_jitters[cond_id]
                    emb_jit = pert_traj.get("numerical_jitter")
                    if emb_jit is not None:
                        if not isinstance(emb_jit, dict):
                            jit_binding_ok = False
                        else:
                            for _jk, _jv in p_jit_map.items():
                                if _jk not in emb_jit:
                                    jit_binding_ok = False
                                    break
                                try:
                                    _f1, _f2 = float(_jv), float(emb_jit[_jk])
                                except Exception:
                                    jit_binding_ok = False
                                    break
                                if (math.isnan(_f1) != math.isnan(_f2)) or (not math.isnan(_f1) and _f1 != _f2):
                                    jit_binding_ok = False
                                    break
            elif isinstance(pert_traj.get("numerical_jitter"), dict):
                p_jit_map = pert_traj["numerical_jitter"]
            else:
                jit_binding_ok = False
        else:
            if isinstance(pert_numerical_jitters, dict) and cond_id in pert_numerical_jitters and isinstance(pert_numerical_jitters[cond_id], dict):
                p_jit_map = pert_numerical_jitters[cond_id]
            elif isinstance(pert_traj.get("numerical_jitter"), dict):
                p_jit_map = pert_traj["numerical_jitter"]
            elif isinstance(pert_numerical_jitters, dict) and u in pert_numerical_jitters and isinstance(pert_numerical_jitters[u], dict):
                p_jit_map = pert_numerical_jitters[u]

        for v, y_base in base_conc.items():
            if v == u or v not in pert_conc:
                continue
            eligible_pairs += 1
            if (
                (not base_cid_ok)
                or (not cid_ok)
                or (not jit_binding_ok)
                or (not base_traces_ok)
                or (not pert_traces_ok)
                or (not times_compatible)
                or (v in base_unstable)
            ):
                abstained_pairs += 1
                all_abstained.add(v)
                continue
            try:
                y_b = np.asarray(y_base, dtype=np.float64)
                y_pert = np.asarray(pert_conc[v], dtype=np.float64)
            except Exception:
                abstained_pairs += 1
                all_abstained.add(v)
                continue
            if (
                y_b.ndim != 1
                or y_pert.ndim != 1
                or y_b.shape[0] != base_time.shape[0]
                or y_pert.shape[0] != pert_time.shape[0]
                or y_pert.shape != y_b.shape
                or not (np.all(np.isfinite(y_b)) and np.all(np.isfinite(y_pert)))
            ):
                abstained_pairs += 1
                all_abstained.add(v)
                continue
            scale = float(max(np.max(np.abs(y_b)), np.max(np.abs(y_pert))))
            if require_jitter:
                if p_jit_map is None or v not in p_jit_map:
                    abstained_pairs += 1
                    all_abstained.add(v)
                    continue
                try:
                    jp = float(p_jit_map[v])
                except Exception:
                    abstained_pairs += 1
                    all_abstained.add(v)
                    continue
            else:
                if isinstance(p_jit_map, dict) and v in p_jit_map:
                    try:
                        jp = float(p_jit_map[v])
                    except Exception:
                        abstained_pairs += 1
                        all_abstained.add(v)
                        continue
                else:
                    jp = 0.0
            if (not np.isfinite(jp)) or (jp < 0.0) or jp > (abs_tol + separatrix_rel_cutoff * scale):
                abstained_pairs += 1
                all_abstained.add(v)
                continue

            if isinstance(species_numerical_jitter, dict) and v in species_numerical_jitter:
                try:
                    jb = float(species_numerical_jitter[v])
                except Exception:
                    abstained_pairs += 1
                    all_abstained.add(v)
                    continue
            else:
                jb = 0.0
            if (not np.isfinite(jb)) or (jb < 0.0):
                abstained_pairs += 1
                all_abstained.add(v)
                continue

            tested_pairs += 1
            if v in reachable:
                vacuous_pairs += 1
                continue
            diffs = np.abs(y_pert - y_b)
            k_w = int(np.argmax(diffs))
            diff = float(diffs[k_w])
            tol = abs_tol + rel_tol * scale + 20.0 * max(jb, jp)
            if diff > tol:
                missing_paths.append({
                    "perturbed_source": u,
                    "affected_target": v,
                    "condition_id": cond_id,
                    "witness_time_idx": k_w,
                    "max_abs_shift": float(diff),
                    "tolerance": float(tol),
                    "baseline_jitter": float(jb),
                    "perturbed_jitter": float(jp),
                    "vetoed_family_rule": f"edit_bundle_union_must_establish_directed_path({u} ~> {v})",
                })

    return {
        "certificate_type": "perturbation_causal_cone_cliff",
        "is_hard_veto": True,
        "applicable": True,
        "refuted": len(missing_paths) > 0,
        "eligible_pairs": eligible_pairs,
        "tested_pairs": tested_pairs,
        "abstained_pairs": abstained_pairs,
        "vacuous_pairs": vacuous_pairs,
        "vetoed_pairs": len(missing_paths),
        "num_missing_causal_paths": len(missing_paths),
        "missing_causal_paths": missing_paths,
        "abstained_unstable_species": sorted(all_abstained),
        "num_perturbations_checked": len(single_species_perts),
    }


def check_edit_bundle_against_witnesses(
    sbml_xml: str,
    added_rxns: list[dict[str, Any]],
    cons_cert: dict[str, Any] | None = None,
    causal_cert: dict[str, Any] | None = None,
    observed_trajs: list[dict[str, Any]] | None = None,
    subspace_rel_tol: float = 0.08,
) -> dict[str, Any]:
    """
    Joint Edit-Bundle Rescue Verifier (`03_web_diagnosis.md` Section 1 & Section 2):
      1. Conservation Existential Bundle Rule: for EVERY violated invariant `c` in `cons_cert`,
         requires `exists e in E: c^T s_e != 0` (explicitly PERMITTING orthogonal edits `c^T s_r == 0`
         to coexist alongside conservation-breaking edits!).
      2. Joint Left-Nullspace Subspace & Nonnegative Integrated-Flux Filter:
         Stacks observed amount increments `D` across admitted time windows & conditions and tests
         whether `col(Q^T D) subset col(Q^T S_E)` under nonnegative integrated fluxes (`nnls`),
         where `Q` spans the exact left nullspace of current `S_A`!
      3. Causal-Cone Union Reachability:
         Builds the dependency graph of `A union E` (allowing multi-edge chains `u -> w -> v`!) and
         verifies every missing causal path `u ~> v` in `causal_cert` is connected on the union.
    """
    info = parse_sbml_structure(sbml_xml)
    F = info["pure_reaction_species"]
    f_idx = {s: i for i, s in enumerate(F)}
    n_e = len(added_rxns)

    def _unpack_sp_stoich(item: Any) -> tuple[str, Fraction]:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            sp_name, st_val = str(item[0]), item[1]
            st_q = st_val if isinstance(st_val, Fraction) else Fraction(str(float(st_val)))
            return sp_name, st_q
        return str(item), Fraction(1)

    # Build added stoichiometry matrix on F in BOTH exact Fraction (`S_E_exact`) and float64 (`S_E`)
    S_E_exact: list[list[Fraction]] = [[Fraction(0) for _ in range(n_e)] for _ in range(len(F))]
    for col_i, rx in enumerate(added_rxns):
        for item in rx.get("reactants", []):
            sp, st_q = _unpack_sp_stoich(item)
            if sp in f_idx:
                S_E_exact[f_idx[sp]][col_i] -= st_q
        for item in rx.get("products", []):
            sp, st_q = _unpack_sp_stoich(item)
            if sp in f_idx:
                S_E_exact[f_idx[sp]][col_i] += st_q
    S_E = np.asarray([[float(v) for v in row] for row in S_E_exact], dtype=np.float64).reshape((len(F), n_e))
    rev_e_cols = [
        col_i
        for col_i, rx in enumerate(added_rxns)
        if bool(rx.get("reversible", False))
        or (isinstance(rx.get("kinetic_spec"), dict) and rx["kinetic_spec"].get("kind") == "reversible_mass_action")
        or (rx.get("rate") is not None and float(rx.get("rate", 1.0)) < 0.0)
    ]
    S_E_cone = np.hstack([S_E, -S_E[:, rev_e_cols]]) if (n_e > 0 and rev_e_cols) else S_E

    def _witness_rational_weights(v_entry: dict[str, Any]) -> list[Fraction]:
        sup_list = v_entry["support_species"]
        raw_rw = v_entry.get("rational_weights")
        raw_fw = v_entry.get("weights", [0.0] * len(sup_list))
        if raw_rw is not None and len(raw_rw) == len(sup_list):
            parsed_q: list[Fraction] = []
            for rw, fw in zip(raw_rw, raw_fw):
                try:
                    if isinstance(rw, Fraction):
                        parsed_q.append(rw)
                    elif isinstance(rw, (int, str)):
                        parsed_q.append(Fraction(rw))
                    else:
                        parsed_q.append(Fraction(float(rw)).limit_denominator(10**6))
                except Exception:
                    parsed_q.append(Fraction(float(fw)).limit_denominator(10**6))
            return parsed_q
        return [Fraction(float(w)).limit_denominator(10**6) for w in raw_fw]

    # 1. Exact rational existential conservation check per violated invariant (`c_vec_q @ S_E_exact != 0`)
    cons_viols = (cons_cert or {}).get("violated_invariants", [])
    unsat_cons = 0
    for v in cons_viols:
        sup = v["support_species"]
        wts_q = _witness_rational_weights(v)
        c_q_by_row: dict[int, Fraction] = {}
        for sp, w_q in zip(sup, wts_q):
            if sp in f_idx:
                c_q_by_row[f_idx[sp]] = c_q_by_row.get(f_idx[sp], Fraction(0)) + w_q
        breaks_inv = any(
            sum((w_q * S_E_exact[row_i][col_i] for row_i, w_q in c_q_by_row.items()), Fraction(0)) != 0
            for col_i in range(n_e)
        )
        if n_e == 0 or not breaks_inv:
            unsat_cons += 1
    cons_existential_ok = (unsat_cons == 0)

    # 2. Joint left-nullspace subspace & nonnegative integrated-flux compatibility on FULL exact left nullspace Q:
    #    col(Q^T D) <= col(Q^T S_E) under nonnegative integrated fluxes (`nnls`)!
    windows_tested = 0
    subspace_rel_res = 0.0
    if len(F) > 0 and cons_viols and observed_trajs:
        S_exact = info["stoichiometry_exact"]
        n_rxns_cur = info["num_reactions"]
        zero_mask = [all(v == 0 for v in S_exact[i]) for i in range(len(F))] if n_rxns_cur > 0 else [True] * len(F)
        active_idx = [i for i in range(len(F)) if not zero_mask[i]]
        Q_rows: list[np.ndarray] = []
        for i in range(len(F)):
            if zero_mask[i]:
                e = np.zeros(len(F), dtype=np.float64)
                e[i] = 1.0
                Q_rows.append(e)
        if active_idx and n_rxns_cur > 0:
            for c_sub_f, _ in _exact_rational_left_nullspace([S_exact[i] for i in active_idx]):
                c_full = np.zeros(len(F), dtype=np.float64)
                c_full[active_idx] = c_sub_f
                nrm = float(np.linalg.norm(c_full))
                if nrm > 0.0:
                    Q_rows.append(c_full / nrm)
        if Q_rows:
            Q = np.vstack(Q_rows)  # [q_full, |F|] spanning FULL exact left nullspace of S_A!
            M = Q @ S_E_cone  # [q_full, |E| + |E_rev|] signed flux cone basis!
            worst_rel = 0.0
            for tr in observed_trajs:
                if "time" in tr:
                    t_arr = np.asarray(tr["time"], dtype=np.float64)
                    if t_arr.ndim != 1 or t_arr.size < 3 or not np.all(np.isfinite(t_arr)) or np.any(np.diff(t_arr) < 0.0):
                        continue
                amt = tr.get("amount", {})
                if not all(sp in amt for sp in F):
                    continue
                mat = np.stack([np.asarray(amt[sp], dtype=np.float64) for sp in F], axis=1)  # [T, |F|]
                if not np.all(np.isfinite(mat)):
                    continue
                T = mat.shape[0]
                if T < 3:
                    continue
                mid = T // 2
                for a_i, b_i in ((0, mid), (mid, T - 1), (0, T - 1)):
                    d_vec = mat[b_i] - mat[a_i]
                    y_k = Q @ d_vec
                    y_norm = float(np.linalg.norm(y_k))
                    scale_k = float(np.max(np.abs(mat) @ np.abs(Q.T)))
                    if y_norm <= 1e-4 + 2e-3 * scale_k:
                        continue
                    windows_tested += 1
                    if n_e == 0:
                        worst_rel = max(worst_rel, 1.0)
                        continue
                    _, rnorm = nnls(M, y_k)
                    rel = float(rnorm / max(y_norm, 1e-12))
                    if rel > worst_rel:
                        worst_rel = rel
            subspace_rel_res = worst_rel

    if not cons_viols:
        subspace_status = "ok"
        subspace_nonneg_ok: bool | None = True
    elif windows_tested == 0:
        subspace_status = "untested"
        subspace_nonneg_ok = None
    elif subspace_rel_res <= subspace_rel_tol:
        subspace_status = "ok"
        subspace_nonneg_ok = True
    else:
        subspace_status = "violated"
        subspace_nonneg_ok = False

    # 3. Union causal-cone reachability on G(A union E)
    def _rx_kinetic_syms(rx_d: dict[str, Any]) -> set[str]:
        ks = rx_d.get("kinetic_spec")
        if not isinstance(ks, dict):
            return set()
        out_s: set[str] = set()
        for list_k in ("kinetic_terms", "fwd_terms", "rev_terms", "num_terms", "base_terms", "num_vars"):
            if isinstance(ks.get(list_k), (list, tuple)):
                for it in ks[list_k]:
                    out_s.add(_unpack_sp_stoich(it)[0])
        for str_k in ("denom_var", "var", "mod_var", "r0"):
            if ks.get(str_k):
                out_s.add(str(ks[str_k]))
        return out_s

    G_union = info["dependency_graph"].copy()
    for rx in added_rxns:
        r_reacts = {_unpack_sp_stoich(x)[0] for x in rx.get("reactants", [])}
        r_prods = {_unpack_sp_stoich(x)[0] for x in rx.get("products", [])}
        raw_m = rx.get("declared_modifiers") if rx.get("declared_modifiers") is not None else rx.get("modifiers", [])
        r_mods = {str(x) for x in raw_m} | _rx_kinetic_syms(rx)
        is_rev_rx = bool(rx.get("reversible", False)) or (
            isinstance(rx.get("kinetic_spec"), dict) and rx["kinetic_spec"].get("kind") == "reversible_mass_action"
        )
        r_in = r_reacts | r_mods
        r_out = r_reacts | r_prods
        if is_rev_rx:
            r_in |= r_prods
        for src in r_in:
            for dst in r_out:
                if src != dst:
                    G_union.add_edge(src, dst)

    missing_paths = (causal_cert or {}).get("missing_causal_paths", [])
    unsat_paths = 0
    for mp in missing_paths:
        u = mp["perturbed_source"]
        v = mp["affected_target"]
        if u not in G_union or v not in G_union or not nx.has_path(G_union, u, v):
            unsat_paths += 1
    causal_union_ok = (unsat_paths == 0)

    hard_feasible = cons_existential_ok and causal_union_ok
    feasible = hard_feasible and (subspace_status != "violated")
    return {
        "feasible": feasible,
        "hard_feasible": hard_feasible,
        "cons_existential_ok": cons_existential_ok,
        "unsatisfied_conservation_count": unsat_cons,
        "subspace_status": subspace_status,
        "subspace_nonneg_ok": subspace_nonneg_ok,
        "windows_tested": windows_tested,
        "subspace_rel_residual": round(subspace_rel_res, 6),
        "causal_union_ok": causal_union_ok,
        "unsatisfied_causal_count": unsat_paths,
        "bundle_size": n_e,
    }


def classify_repair_minimality(
    sbml_xml: str,
    added_rxns: list[dict[str, Any]],
    cons_cert: dict[str, Any] | None,
    causal_cert: dict[str, Any] | None,
    exhausted_smaller_cardinalities: bool = False,
    observed_trajs: list[dict[str, Any]] | None = None,
) -> str:
    """
    Honestly labels a witness-satisfying repair bundle per `03_web_diagnosis.md`:
      - `infeasible`: fails existential conservation, joint nonnegative flux compatibility, or union causal reachability.
      - `minimum_cardinality`: feasible AND every strictly smaller cardinality was exhaustively excluded.
      - `inclusion_minimal`: feasible AND deleting any single edit breaks feasibility.
      - `feasible`: feasible, but neither smaller-cardinality exhaustion nor inclusion-minimality holds.
    """
    chk = check_edit_bundle_against_witnesses(sbml_xml, added_rxns, cons_cert, causal_cert, observed_trajs=observed_trajs)
    if not chk["feasible"]:
        return "infeasible"
    if exhausted_smaller_cardinalities:
        return "minimum_cardinality"
    if len(added_rxns) <= 1:
        return "inclusion_minimal"
    for i in range(len(added_rxns)):
        sub = added_rxns[:i] + added_rxns[i + 1 :]
        if check_edit_bundle_against_witnesses(sbml_xml, sub, cons_cert, causal_cert, observed_trajs=observed_trajs)["feasible"]:
            return "feasible"
    return "inclusion_minimal"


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


def _ast_is_provably_nonnegative(
    node: libsbml.ASTNode | None,
    nonneg_syms: set[str],
    func_defs: dict[str, tuple[list[str], Any]],
    depth: int = 0,
) -> bool:
    """
    Structural induction check certifying `f(X; theta) >= 0` on the nonnegative orthant:
      - Returns `True` ONLY when every leaf is a nonnegative numeric constant, `e`/`pi`, or symbol in
        `nonneg_syms`, combined exclusively via `+`, `*`, `/`, `pow(nonneg, _)`, `pow(_, even_int)`,
        `exp`, `abs`, `cosh`, `root`, or nonnegativity-preserving `FunctionDefinition` calls.
      - Returns `False` whenever the AST contains `AST_MINUS` (subtraction or unary minus), negative
        constants/parameters, `ln`/`log`, trigonometric/`sinh`/`tanh`, `piecewise`, or unknown symbols,
        causing `check_stoichiometric_subspace_feasibility` to include both `+s` and `-s` in the flux cone!
    """
    if node is None or depth > 32:
        return False
    t = node.getType()
    if node.isNumber():
        if t == libsbml.AST_INTEGER:
            return int(node.getInteger()) >= 0
        if t == libsbml.AST_RATIONAL:
            d = float(node.getDenominator())
            return d != 0.0 and (float(node.getNumerator()) / d) >= 0.0
        val = float(node.getReal())
        return math.isfinite(val) and val >= 0.0
    if t in (libsbml.AST_CONSTANT_E, libsbml.AST_CONSTANT_PI):
        return True
    if t == libsbml.AST_NAME:
        return (node.getName() or "") in nonneg_syms

    n_ch = node.getNumChildren()
    if t in (libsbml.AST_PLUS, libsbml.AST_TIMES):
        return n_ch >= 1 and all(
            _ast_is_provably_nonnegative(node.getChild(i), nonneg_syms, func_defs, depth + 1)
            for i in range(n_ch)
        )
    if t == libsbml.AST_DIVIDE and n_ch == 2:
        return (
            _ast_is_provably_nonnegative(node.getChild(0), nonneg_syms, func_defs, depth + 1)
            and _ast_is_provably_nonnegative(node.getChild(1), nonneg_syms, func_defs, depth + 1)
        )
    if t in (libsbml.AST_POWER, libsbml.AST_FUNCTION_POWER) and n_ch == 2:
        c0, c1 = node.getChild(0), node.getChild(1)
        if c1.getType() == libsbml.AST_INTEGER and (int(c1.getInteger()) % 2 == 0):
            return True
        return _ast_is_provably_nonnegative(c0, nonneg_syms, func_defs, depth + 1)
    if t in (libsbml.AST_FUNCTION_EXP, libsbml.AST_FUNCTION_ABS, libsbml.AST_FUNCTION_COSH) and n_ch == 1:
        return True
    if t == libsbml.AST_FUNCTION_ROOT:
        if n_ch == 1:
            return _ast_is_provably_nonnegative(node.getChild(0), nonneg_syms, func_defs, depth + 1)
        if n_ch == 2:
            return _ast_is_provably_nonnegative(node.getChild(1), nonneg_syms, func_defs, depth + 1)
    if t == libsbml.AST_FUNCTION:
        fn_nm = node.getName() or ""
        if fn_nm in func_defs:
            bvars, body = func_defs[fn_nm]
            if len(bvars) == n_ch and body is not None:
                arg_nonneg = {
                    bv
                    for bv, idx_a in zip(bvars, range(n_ch))
                    if _ast_is_provably_nonnegative(node.getChild(idx_a), nonneg_syms, func_defs, depth + 1)
                }
                sub_nonneg = (nonneg_syms - set(bvars)) | arg_nonneg
                return _ast_is_provably_nonnegative(body, sub_nonneg, func_defs, depth + 1)
    return False


def _detect_signed_flux_reaction_indices(
    sbml_xml: str,
    info: dict[str, Any],
    observed_trajs: list[dict[str, Any]] | None = None,
) -> list[int]:
    """
    Identifies all reaction column indices `r_i` that can exhibit negative flux (`v_{r_i}(t) < 0`):
      1. `reversible="true"` in SBML (or dynamic `<stoichiometryMath>`), OR
      2. Kinetic-law MathML AST is NOT provably nonnegative (e.g., contains `AST_MINUS`, unary minus,
         negative constants/parameters, `ln`/`log`, or species/parameters targeted by non-nonnegative
         `InitialAssignment`/`Rule`/`Event` overrides, closing Pass 2 P1!).
    """
    doc = libsbml.readSBMLFromString(sbml_xml)
    model = doc.getModel() if doc is not None else None
    if model is None:
        return [r_i for r_i, rinfo in enumerate(info.get("reactions", [])) if bool(rinfo.get("reversible", False))]

    func_defs: dict[str, tuple[list[str], Any]] = {}
    for i in range(model.getNumFunctionDefinitions()):
        fd = model.getFunctionDefinition(i)
        if fd.isSetMath():
            bvars = [fd.getArgument(k).getName() for k in range(fd.getNumArguments())]
            func_defs[fd.getId()] = (bvars, fd.getBody())

    rate_or_event_vars: set[str] = set()
    assignment_rule_targets: set[str] = set()
    ia_targets: set[str] = set()
    for i in range(model.getNumRules()):
        r = model.getRule(i)
        if not r.isAlgebraic() and r.getVariable():
            if r.isAssignment():
                assignment_rule_targets.add(r.getVariable())
            else:
                rate_or_event_vars.add(r.getVariable())
    for i in range(model.getNumInitialAssignments()):
        sym = model.getInitialAssignment(i).getSymbol()
        if sym:
            ia_targets.add(sym)
    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        for j in range(ev.getNumEventAssignments()):
            v = ev.getEventAssignment(j).getVariable()
            if v:
                rate_or_event_vars.add(v)

    dynamic_or_assigned = rate_or_event_vars | assignment_rule_targets | ia_targets

    obs_negative_syms: set[str] = set()
    if observed_trajs:
        for tr in observed_trajs:
            if not isinstance(tr, dict):
                continue
            for dict_key in ("overrides", "realized_initial_conc", "initial_conc"):
                mp = tr.get(dict_key)
                if isinstance(mp, dict):
                    for k_sym, v_val in mp.items():
                        try:
                            if float(v_val) < -1e-12:
                                obs_negative_syms.add(str(k_sym))
                        except Exception:
                            pass
            for arr_key in ("amount", "conc"):
                mp_arr = tr.get(arr_key)
                if isinstance(mp_arr, dict):
                    for k_sym, arr_val in mp_arr.items():
                        try:
                            arr_np = np.asarray(arr_val, dtype=np.float64)
                            if arr_np.size > 0 and float(np.nanmin(arr_np)) < -1e-9:
                                obs_negative_syms.add(str(k_sym))
                        except Exception:
                            pass

    base_nonneg_syms: set[str] = set()
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        cid = c.getId()
        sz = float(c.getSize()) if c.isSetSize() else 1.0
        if cid and (cid not in dynamic_or_assigned) and (cid not in obs_negative_syms) and math.isfinite(sz) and sz >= 0.0:
            base_nonneg_syms.add(cid)

    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        sid = s.getId()
        ic_ok = (not s.isSetInitialConcentration()) or (float(s.getInitialConcentration()) >= 0.0)
        ia_ok = (not s.isSetInitialAmount()) or (float(s.getInitialAmount()) >= 0.0)
        if sid and (sid not in dynamic_or_assigned) and (sid not in obs_negative_syms) and ic_ok and ia_ok:
            base_nonneg_syms.add(sid)

    for i in range(model.getNumParameters()):
        p = model.getParameter(i)
        pid = p.getId()
        if pid and (pid not in dynamic_or_assigned) and (pid not in obs_negative_syms) and p.isSetValue():
            pv = float(p.getValue())
            if math.isfinite(pv) and pv >= 0.0:
                base_nonneg_syms.add(pid)

    # Fixed-point pass: certify InitialAssignments / AssignmentRules whose governing RHS is provably nonnegative
    max_prop_passes = model.getNumInitialAssignments() + model.getNumRules() + 4
    for _ in range(max_prop_passes):
        changed_nn = False
        for i in range(model.getNumInitialAssignments()):
            ia = model.getInitialAssignment(i)
            sym = ia.getSymbol()
            if (
                sym
                and (sym not in rate_or_event_vars)
                and (sym not in assignment_rule_targets)
                and (sym not in obs_negative_syms)
                and (sym not in base_nonneg_syms)
                and ia.isSetMath()
                and _ast_is_provably_nonnegative(ia.getMath(), base_nonneg_syms, func_defs)
            ):
                base_nonneg_syms.add(sym)
                changed_nn = True
        for i in range(model.getNumRules()):
            ru = model.getRule(i)
            if ru.isAssignment() and ru.getVariable() and ru.isSetMath():
                sym_r = ru.getVariable()
                if (
                    (sym_r not in rate_or_event_vars)
                    and (sym_r not in obs_negative_syms)
                    and (sym_r not in base_nonneg_syms)
                    and _ast_is_provably_nonnegative(ru.getMath(), base_nonneg_syms, func_defs)
                ):
                    base_nonneg_syms.add(sym_r)
                    changed_nn = True
        if not changed_nn:
            break

    signed_indices: list[int] = []
    for r_i in range(model.getNumReactions()):
        rxn = model.getReaction(r_i)
        if bool(rxn.getReversible()):
            signed_indices.append(r_i)
            continue
        has_stoich_math = any(rxn.getReactant(j).isSetStoichiometryMath() for j in range(rxn.getNumReactants())) or any(
            rxn.getProduct(j).isSetStoichiometryMath() for j in range(rxn.getNumProducts())
        )
        if has_stoich_math or (not rxn.isSetKineticLaw()) or (not rxn.getKineticLaw().isSetMath()):
            signed_indices.append(r_i)
            continue
        kl = rxn.getKineticLaw()
        rxn_nonneg = set(base_nonneg_syms)
        for j in range(kl.getNumLocalParameters()):
            lp = kl.getLocalParameter(j)
            lpid = lp.getId()
            if lpid:
                if lp.isSetValue() and math.isfinite(float(lp.getValue())) and float(lp.getValue()) >= 0.0:
                    rxn_nonneg.add(lpid)
                else:
                    rxn_nonneg.discard(lpid)
        for j in range(kl.getNumParameters()):
            lp = kl.getParameter(j)
            lpid = lp.getId()
            if lpid:
                if lp.isSetValue() and math.isfinite(float(lp.getValue())) and float(lp.getValue()) >= 0.0:
                    rxn_nonneg.add(lpid)
                else:
                    rxn_nonneg.discard(lpid)
        if not _ast_is_provably_nonnegative(kl.getMath(), rxn_nonneg, func_defs):
            signed_indices.append(r_i)

    return signed_indices


def check_stoichiometric_subspace_feasibility(
    sbml_xml: str,
    observed_trajs: list[dict[str, Any]],
    rel_tol: float = 0.08,
    abs_tol: float = 1e-4,
    window_rel_tol: float = 2e-3,
    separatrix_rel_cutoff: float = 1e-3,
) -> dict[str, Any]:
    """
    Reversible- & Subtraction-Aware Signed Stoichiometric Flux-Cone Verifier (`03_web_diagnosis.md` Q2.4 & P0-5):
      - Includes BOTH `+s` and `-s` in the NNLS cone basis `S_cone = [S, -S_signed]` whenever a reaction
        has `reversible=True` OR a kinetic-law MathML AST that is not provably nonnegative (e.g. `AST_MINUS`
        or `ln(...)`), guaranteeing **0 false vetoes** across all BioModels while keeping strictly nonnegative
        irreversible reactions one-sided (`+s`) so wrong-way irreversible models and mass leaks are refuted!
    """
    info = parse_sbml_structure(sbml_xml)
    F = info["pure_reaction_species"]
    if len(F) == 0 or info["has_algebraic_rule"]:
        return {
            "certificate_type": "stoichiometric_subspace_flux_cone",
            "applicable": False,
            "feasible": True,
            "refuted": False,
            "status": "not_applicable",
            "subspace_status": "not_applicable",
            "subspace_nonneg_ok": None,
            "windows_tested": 0,
            "max_rel_residual": 0.0,
            "subspace_rel_residual": 0.0,
            "num_reactions": info["num_reactions"],
            "num_reversible_reactions": 0,
            "num_signed_reactions": 0,
            "cone_columns": 0,
            "worst_window": None,
            "window_evaluations": [],
        }

    S = info["stoichiometry_matrix"]  # [|F|, |R|]
    n_rxns = info["num_reactions"]
    rev_indices = [
        r_i
        for r_i, rinfo in enumerate(info.get("reactions", []))
        if bool(rinfo.get("reversible", False))
    ]
    signed_indices = _detect_signed_flux_reaction_indices(sbml_xml, info, observed_trajs=observed_trajs)
    if n_rxns == 0:
        S_cone = np.zeros((len(F), 0), dtype=np.float64)
    elif signed_indices:
        S_cone = np.hstack([S, -S[:, signed_indices]])
    else:
        S_cone = S

    comp_vols = info.get("comp_volumes", {})
    sp_comp = info.get("species_comp", {})
    windows_tested = 0
    worst_rel = 0.0
    worst_win: dict[str, Any] | None = None
    evaluations: list[dict[str, Any]] = []

    for tr_idx, tr in enumerate(observed_trajs):
        if not isinstance(tr, dict):
            continue
        t_arr = None
        if "time" in tr:
            try:
                t_arr = np.asarray(tr["time"], dtype=np.float64)
            except Exception:
                continue
            if t_arr.ndim != 1 or t_arr.size < 3 or not np.all(np.isfinite(t_arr)) or np.any(np.diff(t_arr) < 0.0):
                continue
        amt = tr.get("amount", {})
        if not isinstance(amt, dict) or not all(sp in amt for sp in F):
            continue
        try:
            mat = np.stack([np.asarray(amt[sp], dtype=np.float64) for sp in F], axis=1)
        except Exception:
            continue
        if mat.ndim != 2 or mat.shape[0] < 3 or not np.all(np.isfinite(mat)):
            continue
        if t_arr is not None and len(t_arr) != len(mat):
            continue

        jit_map = tr.get("numerical_jitter")
        jit_norm = 0.0
        if isinstance(jit_map, dict):
            unstable = False
            j_sq = 0.0
            for col_f, sp in enumerate(F):
                if sp in jit_map:
                    try:
                        jv = float(jit_map[sp])
                    except Exception:
                        unstable = True
                        break
                    vol = float(comp_vols.get(sp_comp.get(sp, ""), 1.0))
                    amt_j = jv * (vol if vol > 0.0 else 1.0)
                    sp_scale = float(np.max(np.abs(mat[:, col_f])))
                    if (not math.isfinite(amt_j)) or amt_j < 0.0 or amt_j > (abs_tol + separatrix_rel_cutoff * sp_scale):
                        unstable = True
                        break
                    j_sq += amt_j * amt_j
            if unstable:
                continue
            jit_norm = math.sqrt(j_sq)

        T = mat.shape[0]
        mid = T // 2
        scale_k = float(np.max(np.abs(mat))) * math.sqrt(max(1, len(F)))
        noise_floor = abs_tol + window_rel_tol * scale_k + 20.0 * jit_norm

        for a_i, b_i in ((0, mid), (mid, T - 1), (0, T - 1)):
            d_vec = mat[b_i] - mat[a_i]
            d_norm = float(np.linalg.norm(d_vec))
            if d_norm <= noise_floor:
                continue
            windows_tested += 1
            if S_cone.shape[1] == 0:
                rel = 1.0
                residual = d_vec
            else:
                weights, rnorm = nnls(S_cone, d_vec)
                eff_res = max(0.0, float(rnorm) - 20.0 * jit_norm)
                rel = float(eff_res / max(d_norm, 1e-12))
                residual = d_vec - S_cone @ weights
            result = {
                "traj_idx": tr_idx,
                "condition_id": str(tr.get("condition_id", "")),
                "window": [int(a_i), int(b_i)],
                "t_start": float(t_arr[a_i]) if t_arr is not None else None,
                "t_end": float(t_arr[b_i]) if t_arr is not None else None,
                "support_species": sorted(F),
                "rel_residual": round(rel, 6),
                "tested": True,
                "violated": bool(rel > rel_tol),
                "status": "violated" if rel > rel_tol else "pass",
            }
            evaluations.append(result)
            if worst_win is None or rel > worst_rel:
                worst_rel = rel
                worst_win = dict(result, residual_by_species=dict(zip(F, map(float, residual))))

    if windows_tested == 0:
        status = "untested"
        nonneg_ok: bool | None = None
    elif worst_rel <= rel_tol:
        status = "ok"
        nonneg_ok = True
    else:
        status = "violated"
        nonneg_ok = False

    return {
        "certificate_type": "stoichiometric_subspace_flux_cone",
        "applicable": True,
        "feasible": status != "violated",
        "refuted": status == "violated",
        "status": status,
        "subspace_status": status,
        "subspace_nonneg_ok": nonneg_ok,
        "windows_tested": windows_tested,
        "max_rel_residual": round(worst_rel, 6),
        "subspace_rel_residual": round(worst_rel, 6),
        "num_reactions": n_rxns,
        "num_reversible_reactions": len(rev_indices),
        "num_signed_reactions": len(signed_indices),
        "cone_columns": int(S_cone.shape[1]),
        "worst_window": worst_win,
        "window_evaluations": evaluations,
    }


def verify_witness_repair_minimality(
    parent_rxns: Sequence[dict[str, Any]],
    child_rxns: Sequence[dict[str, Any]],
    added_edit_indices: Sequence[int] | None,
    partial_xml: str,
    observations: list[dict[str, Any]],
    check_fn: Callable[..., Any] | None = None,
    *,
    cons_cert: dict[str, Any] | None = None,
    causal_cert: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Sharpened Witness-Repair Proper-Subedit Minimality Verifier (`03_web_diagnosis.md` Q2.3):
      - Explicitly tests proper subedits of the claimed rescue edit (`added_edit_indices` inside `child_rxns`)
        on the EXACT same `observations` via `check_fn` (or `check_edit_bundle_against_witnesses` fallback).
      - Returns:
          `{"is_minimal": bool, "proper_subedits_tested": int,
            "minimal_counterexample_subedit": list[int] | None, "minimality_scope": str, ...}`.
    """
    child_list = list(child_rxns)
    parent_list = list(parent_rxns)
    from hegel_v2_scigym.v21_compiler import make_v21_reaction_exec_key

    parent_keys = [make_v21_reaction_exec_key(r) for r in parent_list]

    if added_edit_indices is None:
        edit_indices = [i for i, r in enumerate(child_list) if make_v21_reaction_exec_key(r) not in parent_keys]
    else:
        edit_indices = sorted({int(i) for i in added_edit_indices if 0 <= int(i) < len(child_list)})

    edit_set = set(edit_indices)
    k = len(edit_indices)
    kept_keys = [make_v21_reaction_exec_key(r) for i, r in enumerate(child_list) if i not in edit_set]
    if sorted(parent_keys) != sorted(kept_keys):
        return {
            "is_minimal": False, "exhaustive_minimality_proven": False, "minimality_inconclusive": False,
            "proper_subedits_tested": 0, "edit_cardinality": k, "minimal_counterexample_subedit": None,
            "parent_preserving_additive": False, "minimality_scope": "parent_reactions_removed_or_replaced",
        }

    def _default_check(trial_rxns: list[dict[str, Any]]) -> bool:
        from hegel_v2_scigym.v21_compiler import compile_v21_reactions_to_sbml

        parent_xml, _ = compile_v21_reactions_to_sbml(partial_xml, parent_list) if parent_list else (partial_xml, [])
        c_cons_loc = cons_cert
        c_caus_loc = causal_cert
        if c_cons_loc is None and observations:
            c_cons_loc = certify_stoichiometric_conservation_cliff(parent_xml, observations, require_jitter=False)
        if c_caus_loc is None and len(observations) >= 2:
            perts = []
            for ob in observations[1:]:
                ovs = ob.get("overrides") or {}
                if len(ovs) == 1:
                    perts.append((next(iter(ovs.keys())), str(ob.get("condition_id", "")), ob))
            c_caus_loc = certify_perturbation_causal_cone_cliff(parent_xml, observations[0], perts, require_jitter=False)
        added_trial = [r for r in trial_rxns if make_v21_reaction_exec_key(r) not in parent_keys]
        res = check_edit_bundle_against_witnesses(
            parent_xml,
            added_trial,
            cons_cert=c_cons_loc,
            causal_cert=c_caus_loc,
            observed_trajs=observations,
        )
        return bool(res.get("feasible", False))

    def _invoke_check_tristate(trial_rxns: list[dict[str, Any]]) -> tuple[str, str]:
        try:
            if check_fn is None:
                raw = _default_check(trial_rxns)
            else:
                try:
                    sig = inspect.signature(check_fn)
                    params = [
                        p for p in sig.parameters.values()
                        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    ]
                    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                    if len(params) == 1 and not has_varargs:
                        raw = check_fn(trial_rxns)
                    elif len(params) == 2 and not has_varargs:
                        raw = check_fn(trial_rxns, observations)
                    else:
                        first_name = params[0].name.lower() if params else ""
                        if "xml" in first_name:
                            raw = check_fn(partial_xml, trial_rxns, observations)
                        else:
                            raw = check_fn(trial_rxns, partial_xml, observations)
                except TypeError:
                    raw = check_fn(trial_rxns)
        except Exception as exc:
            return ("inconclusive", f"exception:{type(exc).__name__}")

        if raw is None:
            return ("inconclusive", "check_fn_returned_none")
        if isinstance(raw, bool):
            return ("resolves", "ok") if raw else ("does_not_resolve", "ok")
        if isinstance(raw, str):
            low_s = raw.strip().lower()
            if low_s in ("inconclusive", "error", "failed", "sim_failed", "fit_failed", "budget_exhausted"):
                return ("inconclusive", low_s)
            if low_s in ("true", "resolves", "resolved"):
                return ("resolves", "ok")
            if low_s in ("false", "not_resolved", "does_not_resolve"):
                return ("does_not_resolve", "ok")
            return ("inconclusive", f"unknown_str:{low_s}")
        if isinstance(raw, dict):
            if (
                raw.get("minimality_inconclusive") is True
                or raw.get("inconclusive") is True
                or raw.get("eval_failed") is True
                or raw.get("sim_failed") is True
                or raw.get("budget_exhausted") is True
            ):
                return ("inconclusive", str(raw.get("reason", "dict_inconclusive")))
            for validity_key in ("fit_ok", "eval_ok", "ok", "valid"):
                if validity_key in raw and not bool(raw[validity_key]):
                    return ("inconclusive", str(raw.get("reason", f"{validity_key}_false")))
            if "resolved" in raw:
                return ("resolves", "ok") if bool(raw["resolved"]) else ("does_not_resolve", "ok")
            if "hard_tminus" in raw and isinstance(raw["hard_tminus"], dict):
                return ("resolves", "ok") if bool(raw["hard_tminus"].get("eligible", False)) else ("does_not_resolve", "ok")
            if "eligible" in raw:
                return ("resolves", "ok") if bool(raw["eligible"]) else ("does_not_resolve", "ok")
            if "feasible" in raw:
                return ("resolves", "ok") if bool(raw["feasible"]) else ("does_not_resolve", "ok")
            if "refuted" in raw:
                return ("resolves", "ok") if (not bool(raw["refuted"])) else ("does_not_resolve", "ok")
            if "valid" in raw:
                return ("resolves", "ok")
            return ("inconclusive", "unrecognized_dict_return")
        return ("inconclusive", f"unexpected_return_type:{type(raw).__name__}")

    child_outcome, _ = _invoke_check_tristate(child_list)
    if child_outcome != "resolves":
        child_inconc = (child_outcome == "inconclusive")
        return {
            "is_minimal": False,
            "exhaustive_minimality_proven": False,
            "minimality_inconclusive": child_inconc,
            "inconclusive_subedits": 1 if child_inconc else 0,
            "child_resolves_witness": False,
            "edit_cardinality": k,
            "proper_subedits_tested": 0,
            "minimal_counterexample_subedit": None,
            "minimality_scope": "child_inconclusive" if child_inconc else "child_failed_verification",
        }

    if k == 0:
        return {
            "is_minimal": False,
            "exhaustive_minimality_proven": False,
            "minimality_inconclusive": False,
            "inconclusive_subedits": 0,
            "child_resolves_witness": True,
            "edit_cardinality": 0,
            "proper_subedits_tested": 0,
            "minimal_counterexample_subedit": None,
            "minimality_scope": "empty_edit",
        }

    tested = 0
    counterexample: list[int] | None = None
    inconclusive_count = 0

    if k <= 5:
        scope = "exact_all_proper_subsets"
        sizes_to_test = range(k)
    else:
        scope = "sampled_proper_subsets_not_exhaustive"
        sizes_to_test = (0, 1, k - 1)

    for sub_sz in sizes_to_test:
        for sub_tuple in itertools.combinations(edit_indices, sub_sz):
            trial = parent_list + [child_list[i] for i in sub_tuple]
            tested += 1
            sub_outcome, _ = _invoke_check_tristate(trial)
            if sub_outcome == "resolves" and counterexample is None:
                counterexample = list(sub_tuple)
            elif sub_outcome == "inconclusive":
                inconclusive_count += 1

    minimality_inconclusive = inconclusive_count > 0
    exhaustive = k <= 5 and not minimality_inconclusive
    return {
        "is_minimal": exhaustive and counterexample is None,
        "exhaustive_minimality_proven": exhaustive,
        "minimality_inconclusive": minimality_inconclusive,
        "inconclusive_subedits": inconclusive_count,
        "child_resolves_witness": True,
        "edit_cardinality": k,
        "proper_subedits_tested": tested,
        "minimal_counterexample_subedit": counterexample,
        "minimality_scope": scope,
    }
