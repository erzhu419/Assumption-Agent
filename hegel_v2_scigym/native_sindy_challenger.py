"""
Hegel v2 SciGym — Strong Classical Non-LLM Native Challenger (`SINDy-NNLS Mass-Action Discovery`).
ZERO LLM calls!

Purpose: Ruthless Kill-Screen saturation test. Before spending a single dollar on LLM-guided
Hegel v2, test whether a strong textbook sparse ODE / mass-action reaction-identification algorithm
using the EXACT same baseline + perturbation trajectories ALREADY saturates `SciGym-small` Source!

Algorithm:
1. For every observed trajectory (`observe()` + up to 4 single-species perturbations), compute:
   - Numerical target amount derivatives `dn_true/dt` via central finite differences (`np.gradient`),
   - Exact current partial-model amount rates `dn_partial/dt` evaluated at the observed states via RoadRunner,
   - Residual missing derivative `R(t) = dn_true/dt - dn_partial/dt`.
2. Enumerate candidate elementary reactions over the active floating species:
   - Synthesis `-> X_i`, Degradation `X_i ->`, Unimolecular `X_i -> X_j`,
   - Catalytic `X_i -> X_j (modifier E)` with rate `k * X_i * E`,
   - Bimolecular association `X_i + X_j -> X_k`, Dissociation `X_i -> X_j + X_k`.
3. Select sparse nonnegative reaction set via Greedy Forward NNLS (up to `max_new_rxns = 8`,
   stopping when relative residual reduction < 1%).
4. Emit valid SBML via `libsbml` (reusing the exact SBML level/version of `partial.xml`), verify
   it simulates cleanly on `libroadrunner` (falling back to best prefix subset if stiff/explosive).
"""

import time
from typing import Any

import libsbml
import numpy as np
import roadrunner
from scipy.optimize import least_squares, nnls

from hegel_v2_scigym.sbml_oracle import SedmlSpec, parse_sbml_structure, simulate_sbml


def _eval_partial_rates_at_states(partial_xml: str, floating_ids: list[str], trajs: list[dict[str, Any]]) -> np.ndarray:
    """Evaluates exact partial-model `dn_i/dt` at every interior observed state across all trajectories."""
    rr = roadrunner.RoadRunner(partial_xml)
    rr_fids = list(rr.model.getFloatingSpeciesIds())
    fid_to_rr = {s: idx for idx, s in enumerate(rr_fids)}
    rows = []
    for tr in trajs:
        T = len(tr["time"])
        if T < 5:
            continue
        amt = tr["amount"]
        # Subsample up to 40 interior points per trajectory for fast exact derivative alignment
        idxs = np.linspace(2, T - 3, min(40, T - 4), dtype=int)
        for ti in idxs:
            for sid in floating_ids:
                if sid in fid_to_rr:
                    rr.model[sid] = float(amt[sid][ti])
            rates = rr.model.getFloatingSpeciesAmountRates()
            r_vec = [float(rates[fid_to_rr[sid]]) if sid in fid_to_rr else 0.0 for sid in floating_ids]
            rows.append(r_vec)
    return np.asarray(rows, dtype=np.float64)


def _extract_observed_states_and_derivs(floating_ids: list[str], trajs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Extracts aligned (amount_states [M, S], amount_derivs [M, S]) across interior timepoints."""
    state_rows = []
    deriv_rows = []
    for tr in trajs:
        t = tr["time"]
        T = len(t)
        if T < 5:
            continue
        amt = tr["amount"]
        d_map = {sid: np.gradient(amt[sid], t) for sid in floating_ids}
        idxs = np.linspace(2, T - 3, min(40, T - 4), dtype=int)
        for ti in idxs:
            state_rows.append([float(amt[sid][ti]) for sid in floating_ids])
            deriv_rows.append([float(d_map[sid][ti]) for sid in floating_ids])
    return np.asarray(state_rows, dtype=np.float64), np.asarray(deriv_rows, dtype=np.float64)


def _build_sbml_with_added_reactions(
    partial_xml: str,
    reactions: list[dict[str, Any]],
) -> str:
    """Adds discovered elementary mass-action reactions to `partial_xml` cleanly via libsbml."""
    doc = libsbml.readSBMLFromString(partial_xml)
    model = doc.getModel()
    level = int(doc.getLevel())

    existing_pids = {model.getParameter(i).getId() for i in range(model.getNumParameters())}
    existing_rids = {model.getReaction(i).getId() for i in range(model.getNumReactions())}

    for idx, rx in enumerate(reactions):
        rid = f"sindy_rxn_{idx}"
        while rid in existing_rids:
            rid += "_x"
        existing_rids.add(rid)

        pid = f"k_sindy_{idx}"
        while pid in existing_pids:
            pid += "_x"
        existing_pids.add(pid)

        param = model.createParameter()
        param.setId(pid)
        param.setValue(float(rx["rate"]))
        param.setConstant(True)

        r = model.createReaction()
        r.setId(rid)
        r.setReversible(False)
        if level >= 3:
            r.setFast(False)

        for sp in rx["reactants"]:
            sr = r.createReactant()
            sr.setSpecies(sp)
            sr.setStoichiometry(1.0)
            if level >= 3:
                sr.setConstant(True)
        for sp in rx["products"]:
            sp_ref = r.createProduct()
            sp_ref.setSpecies(sp)
            sp_ref.setStoichiometry(1.0)
            if level >= 3:
                sp_ref.setConstant(True)
        for sp in rx["modifiers"]:
            mr = r.createModifier()
            mr.setSpecies(sp)

        terms = [pid] + list(rx["reactants"]) + list(rx["modifiers"])
        formula = rx.get("formula_template", " * ".join(terms)).replace("{k}", pid)
        kl = r.createKineticLaw()
        ast = libsbml.parseL3Formula(formula)
        if ast is None:
            raise ValueError(f"Failed to parse formula: {formula}")
        kl.setMath(ast)

    return libsbml.writeSBMLToString(doc)


def polish_sindy_rates_ode(
    sbml_xml: str,
    sedml: SedmlSpec,
    observed_trajs: list[dict[str, Any]],
    pert_overrides: list[dict[str, float]],
    max_nfev: int = 30,
) -> tuple[str, float]:
    """
    Trajectory-space nonlinear ODE parameter polishing (`scipy.optimize.least_squares` on `libroadrunner`)
    for all added `k_sindy_*` rate constants, fitting strictly to observed training trajectories!
    """
    t0 = time.perf_counter()
    doc = libsbml.readSBMLFromString(sbml_xml)
    model = doc.getModel()
    k_ids = []
    k_init = []
    for i in range(model.getNumParameters()):
        p = model.getParameter(i)
        if p.getId().startswith("k_sindy_"):
            k_ids.append(p.getId())
            k_init.append(max(float(p.getValue()), 1e-8))
    if not k_ids or not observed_trajs:
        return sbml_xml, 0.0

    # Fit against baseline + up to 2 observed perturbations on a 51-point time grid
    fit_trajs = observed_trajs[: min(3, len(observed_trajs))]
    fit_ovs = [{}] + list(pert_overrides[: max(0, len(fit_trajs) - 1)])
    fids = fit_trajs[0]["floating_species"]
    n_pts = min(sedml.number_of_steps + 1, 51)
    # Downsample observed trajectories to match n_pts
    obs_vecs = []
    scales = []
    for tr in fit_trajs:
        T_full = len(tr["time"])
        idxs = np.linspace(0, T_full - 1, n_pts, dtype=int)
        mat = np.column_stack([tr["conc"][s][idxs] for s in fids])
        obs_vecs.append(mat)
        scales.append(np.maximum(np.max(np.abs(mat), axis=0), 1e-4))
    global_scale = np.maximum.reduce(scales)
    n_res_total = len(fit_trajs) * n_pts * len(fids)

    rr = roadrunner.RoadRunner(sbml_xml)
    rr.integrator.setValue("relative_tolerance", 1e-6)
    rr.integrator.setValue("absolute_tolerance", 1e-10)
    rr.integrator.setValue("maximum_num_steps", 20000)
    selections = ["time"] + [f"[{s}]" for s in fids]
    base_init_c = {s: float(rr.model[f"init([{s}])"]) for s in fids}

    def _residual(log_k: np.ndarray) -> np.ndarray:
        ks = np.exp(np.clip(log_k, -18.0, 12.0))
        chunks = []
        for mat_obs, ov in zip(obs_vecs, fit_ovs):
            try:
                for s, v0 in base_init_c.items():
                    rr.model[f"init([{s}])"] = float(ov.get(s, v0))
                rr.reset()
                for pid, kv in zip(k_ids, ks):
                    rr.model[pid] = float(kv)
                sim = np.asarray(rr.simulate(sedml.output_start_time, sedml.output_end_time, n_pts, selections=selections), dtype=np.float64)[:, 1:]
                if sim.shape != mat_obs.shape or not np.all(np.isfinite(sim)):
                    return np.full(n_res_total, 10.0, dtype=np.float64)
                chunks.append(((sim - mat_obs) / global_scale[None, :]).ravel())
            except Exception:
                return np.full(n_res_total, 10.0, dtype=np.float64)
        return np.concatenate(chunks)

    x0 = np.log(np.asarray(k_init, dtype=np.float64))
    init_cost = float(np.sum(_residual(x0) ** 2))
    try:
        opt = least_squares(_residual, x0, bounds=(x0 - 6.0, x0 + 6.0), max_nfev=max_nfev, method="trf")
        if float(np.sum(opt.fun ** 2)) < init_cost:
            best_ks = np.exp(np.clip(opt.x, -18.0, 12.0))
            for pid, kv in zip(k_ids, best_ks):
                model.getParameter(pid).setValue(float(kv))
            cand_xml = libsbml.writeSBMLToString(doc)
            # Verify polished SBML simulates cleanly on full grid
            simulate_sbml(cand_xml, sedml, max_points=51)
            return cand_xml, round(time.perf_counter() - t0, 4)
    except Exception:
        pass
    return sbml_xml, round(time.perf_counter() - t0, 4)


def run_classical_sindy_challenger(
    partial_xml: str,
    sedml: SedmlSpec,
    observed_trajs: list[dict[str, Any]],
    max_new_rxns: int = 8,
    max_active_species: int = 10,
    pert_overrides: list[dict[str, float]] | None = None,
    polish_ode: bool = False,
) -> dict[str, Any]:
    """
    Runs classical non-LLM Greedy-NNLS Mass-Action Discovery on `partial_xml` + `observed_trajs`.
    Returns candidate `pred_xml` and diagnostic telemetry.
    """
    t0 = time.perf_counter()
    info = parse_sbml_structure(partial_xml)
    F = info["pure_reaction_species"]
    if len(F) == 0 or not observed_trajs:
        return {"pred_xml": partial_xml, "num_added": 0, "wall_sec": round(time.perf_counter() - t0, 4)}

    # Keep only pure-reaction species present in observed trajectories
    F_obs = [s for s in F if all(s in tr["amount"] for tr in observed_trajs)]
    if not F_obs:
        return {"pred_xml": partial_xml, "num_added": 0, "wall_sec": round(time.perf_counter() - t0, 4)}

    X_amt, D_true = _extract_observed_states_and_derivs(F_obs, observed_trajs)
    if X_amt.shape[0] < 5:
        return {"pred_xml": partial_xml, "num_added": 0, "wall_sec": round(time.perf_counter() - t0, 4)}

    try:
        D_partial = _eval_partial_rates_at_states(partial_xml, F_obs, observed_trajs)
    except Exception:
        D_partial = np.zeros_like(D_true)

    R_mat = D_true - D_partial  # [M, S] residual missing amount derivative!
    M, S_n = R_mat.shape

    # Normalize each species equation by its derivative RMS scale so small-concentration species aren't ignored!
    sp_scales = np.sqrt(np.mean(D_true ** 2, axis=0)) + 1e-6
    R_norm = R_mat / sp_scales[None, :]
    res_energy = np.sqrt(np.mean(R_norm ** 2, axis=0))

    # Focus candidate enumeration on top `max_active_species` species with non-trivial residual!
    active_order = [i for i in np.argsort(-res_energy) if res_energy[i] > 1e-3][:max_active_species]
    if not active_order:
        return {"pred_xml": partial_xml, "num_added": 0, "wall_sec": round(time.perf_counter() - t0, 4)}

    existing_rpm = info["rpm_set"]

    # Build elementary mass-action candidate library (normalized column vectors stacked over [M * S_n])
    cand_defs: list[dict[str, Any]] = []
    cand_cols: list[np.ndarray] = []

    def _add_cand(
        reactants: list[str],
        products: list[str],
        modifiers: list[str],
        stoich_pairs: list[tuple[int, float]],
        flux_vec: np.ndarray,
        formula_template: str | None = None,
    ) -> None:
        key = (tuple(sorted(set(reactants))), tuple(sorted(set(products))), tuple(sorted(set(modifiers))))
        if key in existing_rpm:
            return
        if not np.all(np.isfinite(flux_vec)) or np.max(np.abs(flux_vec)) < 1e-12:
            return
        # Column in flattened [M, S_n] normalized residual space
        col = np.zeros((M, S_n), dtype=np.float64)
        for sp_idx, coeff in stoich_pairs:
            col[:, sp_idx] += coeff * flux_vec / sp_scales[sp_idx]
        flat = col.ravel()
        norm = float(np.linalg.norm(flat))
        if norm < 1e-12:
            return
        default_terms = ["{k}"] + list(reactants) + list(modifiers)
        cand_defs.append({
            "reactants": reactants,
            "products": products,
            "modifiers": modifiers,
            "col_norm": norm,
            "formula_template": formula_template or " * ".join(default_terms),
        })
        cand_cols.append(flat / norm)

    ones = np.ones(M, dtype=np.float64)
    # 1. Synthesis (-> i), Degradation (i ->), and Michaelis-Menten Saturating Degradation (i ->)
    sp_meds = {i: max(float(np.median(np.maximum(X_amt[:, i], 0.0))), 1e-3) for i in active_order}
    for i in active_order:
        si = F_obs[i]
        xi = np.maximum(X_amt[:, i], 0.0)
        _add_cand([], [si], [], [(i, 1.0)], ones)
        _add_cand([si], [], [], [(i, -1.0)], xi)
        for km_mult in (0.25, 1.0):
            km = sp_meds[i] * km_mult
            _add_cand([si], [], [], [(i, -1.0)], xi / (km + xi), f"({{k}} * {si}) / ({km:.6g} + {si})")

    # 2. Unimolecular conversions (i -> j) + Michaelis-Menten conversion + Hill-repressed synthesis (-> j, mod i)
    for i in active_order:
        si = F_obs[i]
        xi = np.maximum(X_amt[:, i], 0.0)
        km_i = sp_meds[i]
        for j in active_order:
            if i == j:
                continue
            sj = F_obs[j]
            _add_cand([si], [sj], [], [(i, -1.0), (j, 1.0)], xi)
            _add_cand([si], [sj], [], [(i, -1.0), (j, 1.0)], xi / (km_i + xi), f"({{k}} * {si}) / ({km_i:.6g} + {si})")
            # Hill repression/activation synthesis: -> j modified by i
            _add_cand([], [sj], [si], [(j, 1.0)], 1.0 / (km_i ** 2 + xi ** 2), f"{{k}} / ({km_i ** 2:.6g} + {si}^2)")
            _add_cand([], [sj], [si], [(j, 1.0)], (xi ** 2) / (km_i ** 2 + xi ** 2), f"({{k}} * {si}^2) / ({km_i ** 2:.6g} + {si}^2)")

    # 3. Catalytic conversions (i -> j, modifier e) [Mass-Action & MM], Bimolecular (i + j -> k), Dissociation (k -> i + j) on top 6
    top6 = active_order[:6]
    for i in top6:
        si = F_obs[i]
        xi = np.maximum(X_amt[:, i], 0.0)
        km_i = sp_meds[i]
        for j in top6:
            if j == i:
                continue
            sj = F_obs[j]
            xj = np.maximum(X_amt[:, j], 0.0)
            for k in top6:
                if k == i or k == j:
                    continue
                sk = F_obs[k]
                xk = np.maximum(X_amt[:, k], 0.0)
                _add_cand([si], [sj], [sk], [(i, -1.0), (j, 1.0)], xi * xk)
                _add_cand([si], [sj], [sk], [(i, -1.0), (j, 1.0)], (xi * xk) / (km_i + xi), f"({{k}} * {si} * {sk}) / ({km_i:.6g} + {si})")
                if i < j:
                    _add_cand([si, sj], [sk], [], [(i, -1.0), (j, -1.0), (k, 1.0)], xi * xj)
                    _add_cand([sk], [si, sj], [], [(k, -1.0), (i, 1.0), (j, 1.0)], xk)

    if not cand_cols:
        return {"pred_xml": partial_xml, "num_added": 0, "wall_sec": round(time.perf_counter() - t0, 4)}

    A_mat = np.column_stack(cand_cols)  # [M*S_n, N_cand]
    y_vec = R_norm.ravel()
    y_norm2 = float(np.dot(y_vec, y_vec))
    if y_norm2 < 1e-12:
        return {"pred_xml": partial_xml, "num_added": 0, "wall_sec": round(time.perf_counter() - t0, 4)}

    # Greedy Forward Nonnegative Orthogonal Matching Pursuit + exact NNLS refit!
    selected: list[int] = []
    cur_res = y_vec.copy()
    cur_err2 = y_norm2
    cur_weights = np.zeros(0, dtype=np.float64)

    for _ in range(max_new_rxns):
        corrs = A_mat.T @ cur_res
        for s_idx in selected:
            corrs[s_idx] = -1.0
        best_j = int(np.argmax(corrs))
        if corrs[best_j] <= 1e-9:
            break
        trial_sel = selected + [best_j]
        w_trial, res_norm = nnls(A_mat[:, trial_sel], y_vec)
        new_err2 = float(res_norm ** 2)
        rel_impr = (cur_err2 - new_err2) / max(y_norm2, 1e-12)
        if rel_impr < 0.015:
            break
        selected = trial_sel
        cur_weights = w_trial
        cur_err2 = new_err2
        cur_res = y_vec - A_mat[:, selected] @ cur_weights

    # Filter out near-zero weights & convert back to unnormalized physical rate constants!
    chosen_rxns = []
    for s_idx, w_val in zip(selected, cur_weights):
        if w_val <= 1e-9:
            continue
        cdef = cand_defs[s_idx]
        phys_rate = float(w_val / cdef["col_norm"])
        if phys_rate > 1e-12 and np.isfinite(phys_rate):
            chosen_rxns.append({
                "reactants": cdef["reactants"],
                "products": cdef["products"],
                "modifiers": cdef["modifiers"],
                "rate": phys_rate,
                "formula_template": cdef["formula_template"],
            })

    # Verify the assembled SBML simulates cleanly without stiff blow-up (shrink prefix if needed)
    pred_xml = partial_xml
    final_added = 0
    for k in range(len(chosen_rxns), 0, -1):
        try:
            cand_xml = _build_sbml_with_added_reactions(partial_xml, chosen_rxns[:k])
            simulate_sbml(cand_xml, sedml, max_points=51)
            pred_xml = cand_xml
            final_added = k
            break
        except Exception:
            continue

    polish_sec = 0.0
    if polish_ode and final_added > 0:
        pred_xml, polish_sec = polish_sindy_rates_ode(
            pred_xml, sedml, observed_trajs, pert_overrides or [], max_nfev=30
        )

    return {
        "pred_xml": pred_xml,
        "num_added": final_added,
        "num_candidates_searched": len(cand_defs),
        "deriv_r2": round(max(0.0, 1.0 - cur_err2 / max(y_norm2, 1e-12)), 4),
        "polish_sec": polish_sec,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
