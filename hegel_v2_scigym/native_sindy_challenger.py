"""
Hegel v2 SciGym — Strong Classical Non-LLM Native Challenger (`SINDy-NNLS Mass-Action + MM + Hill`).
ZERO LLM calls!

Fixes all unit, API, reset, and time-grid subtleties:
1. Uses exact RoadRunner 2.12 singular `getFloatingSpeciesAmountRate()` for retained-reaction residuals.
2. Uses concentration `[S]` for concentration-valued species (`not hasOnlySubstanceUnits`) and amount `S`
   for substance-unit species when constructing kinetic-law features, matching SBML `<ci>S</ci>` semantics
   exactly even on non-unit-volume multi-compartment models!
3. Uses `rr.resetToOrigin()` and `np.interp` onto the exact simulation time grid during ODE polishing.
4. Checks ID collisions across ALL SBML symbols, skips reserved symbol `"time"`, prevents duplicate
   parallel reaction signatures, and reports `deriv_r2` on the final kept reaction prefix.
"""

import time
from typing import Any

import libsbml
import numpy as np
import roadrunner
from scipy.optimize import least_squares, nnls

from hegel_v2_scigym.sbml_oracle import SedmlSpec, parse_sbml_structure, simulate_sbml


def _eval_partial_rates_at_states(partial_xml: str, floating_ids: list[str], trajs: list[dict[str, Any]]) -> np.ndarray:
    """Evaluates exact partial-model `dn_i/dt` at interior observed states using singular RoadRunner API."""
    rr = roadrunner.RoadRunner(partial_xml)
    rr_fids = list(rr.model.getFloatingSpeciesIds())
    fid_to_rr = {s: idx for idx, s in enumerate(rr_fids)}
    rate_fn = (
        rr.model.getFloatingSpeciesAmountRate
        if hasattr(rr.model, "getFloatingSpeciesAmountRate")
        else rr.model.getFloatingSpeciesAmountRates
    )
    rows = []
    for tr in trajs:
        T = len(tr["time"])
        if T < 5:
            continue
        amt = tr["amount"]
        idxs = np.linspace(2, T - 3, min(40, T - 4), dtype=int)
        for ti in idxs:
            for sid in floating_ids:
                if sid in fid_to_rr:
                    rr.model[sid] = float(amt[sid][ti])
            rates = rate_fn()
            r_vec = [float(rates[fid_to_rr[sid]]) if sid in fid_to_rr else 0.0 for sid in floating_ids]
            rows.append(r_vec)
    return np.asarray(rows, dtype=np.float64)


def _extract_observed_kinetic_states_and_derivs(
    floating_ids: list[str],
    species_has_only_sub: dict[str, bool],
    trajs: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extracts aligned `(X_kinetic [M, S], D_amount [M, S])` across interior timepoints:
      - `X_kinetic[:, i]` matches the exact value SBML `<ci>S_i</ci>` evaluates to inside a kinetic law
        (`amount` if `hasOnlySubstanceUnits=True`, else `concentration` `[S_i]`)!
      - `D_amount[:, i]` is `dn_i/dt` in physical species amounts!
    """
    state_rows = []
    deriv_rows = []
    for tr in trajs:
        t = tr["time"]
        T = len(t)
        if T < 5:
            continue
        amt = tr["amount"]
        conc = tr["conc"]
        d_map = {sid: np.gradient(amt[sid], t) for sid in floating_ids}
        idxs = np.linspace(2, T - 3, min(40, T - 4), dtype=int)
        for ti in idxs:
            state_rows.append([
                float(amt[sid][ti]) if species_has_only_sub.get(sid, False) else float(conc[sid][ti])
                for sid in floating_ids
            ])
            deriv_rows.append([float(d_map[sid][ti]) for sid in floating_ids])
    return np.asarray(state_rows, dtype=np.float64), np.asarray(deriv_rows, dtype=np.float64)


def _collect_all_model_ids(model: libsbml.Model) -> set[str]:
    """Collects ALL existing SBML IDs across compartments, species, parameters, reactions, rules, events."""
    ids = {"time", "avogadro"}
    if model.getId():
        ids.add(model.getId())
    for i in range(model.getNumCompartments()):
        ids.add(model.getCompartment(i).getId())
    for i in range(model.getNumSpecies()):
        ids.add(model.getSpecies(i).getId())
    for i in range(model.getNumParameters()):
        ids.add(model.getParameter(i).getId())
    for i in range(model.getNumReactions()):
        rx = model.getReaction(i)
        ids.add(rx.getId())
        for j in range(rx.getNumReactants()):
            if rx.getReactant(j).getId():
                ids.add(rx.getReactant(j).getId())
        for j in range(rx.getNumProducts()):
            if rx.getProduct(j).getId():
                ids.add(rx.getProduct(j).getId())
    for i in range(model.getNumFunctionDefinitions()):
        ids.add(model.getFunctionDefinition(i).getId())
    for i in range(model.getNumEvents()):
        if model.getEvent(i).getId():
            ids.add(model.getEvent(i).getId())
    return ids


def _build_sbml_with_added_reactions(
    partial_xml: str,
    reactions: list[dict[str, Any]],
) -> str:
    """Adds discovered elementary/nonlinear reactions to `partial_xml` cleanly via libsbml."""
    doc = libsbml.readSBMLFromString(partial_xml)
    if doc is None or doc.getModel() is None:
        raise ValueError("Invalid partial_xml")
    model = doc.getModel()
    level = int(doc.getLevel())
    used_ids = _collect_all_model_ids(model)

    def _fresh_id(prefix: str, idx: int) -> str:
        cand = f"{prefix}_{idx}"
        while cand in used_ids:
            cand += "_x"
        used_ids.add(cand)
        return cand

    for idx, rx in enumerate(reactions):
        rid = _fresh_id("sindy_rxn", idx)
        pid = _fresh_id("k_sindy", idx)

        param = model.createParameter()
        if param.setId(pid) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError(f"Failed to set parameter ID {pid}")
        param.setValue(float(rx["rate"]))
        param.setConstant(True)

        r = model.createReaction()
        if r.setId(rid) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError(f"Failed to set reaction ID {rid}")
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
        if kl.setMath(ast) != libsbml.LIBSBML_OPERATION_SUCCESS:
            raise ValueError(f"Failed to attach MathML for formula: {formula}")

    return libsbml.writeSBMLToString(doc)


def polish_sindy_rates_ode(
    sbml_xml: str,
    sedml: SedmlSpec,
    observed_trajs: list[dict[str, Any]],
    pert_overrides: list[dict[str, float]],
    max_nfev: int = 30,
) -> tuple[str, float, str]:
    """
    Trajectory-space nonlinear ODE parameter polishing (`scipy.optimize.least_squares` on `libroadrunner`)
    using `rr.resetToOrigin()` (zero cross-run state carry) and exact `np.interp` time-grid alignment!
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
        return sbml_xml, 0.0, "skipped_no_params"
    if len(pert_overrides) != max(0, len(observed_trajs) - 1):
        raise ValueError(f"pert_overrides length ({len(pert_overrides)}) must match observed_trajs - 1 ({len(observed_trajs) - 1})")

    n_fit = min(3, len(observed_trajs))
    fit_trajs = observed_trajs[:n_fit]
    fit_ovs = [{}] + list(pert_overrides[: max(0, n_fit - 1)])
    fids = fit_trajs[0]["floating_species"]
    n_pts = min(sedml.number_of_steps + 1, 51)
    target_t = np.linspace(sedml.output_start_time, sedml.output_end_time, n_pts, dtype=np.float64)

    # Interpolate observed trajectories onto the EXACT target simulation time grid `target_t`!
    obs_vecs = []
    scales = []
    for tr in fit_trajs:
        t_obs = tr["time"]
        mat = np.column_stack([np.interp(target_t, t_obs, tr["conc"][s]) for s in fids])
        obs_vecs.append(mat)
        scales.append(np.maximum(np.max(np.abs(mat), axis=0), 1e-4))
    global_scale = np.maximum.reduce(scales)
    n_res_total = len(fit_trajs) * n_pts * len(fids)

    rr = roadrunner.RoadRunner(sbml_xml)
    selections = ["time"] + [f"[{s}]" for s in fids]
    base_init_c = {s: float(rr.model[f"init([{s}])"]) for s in fids}

    def _residual(log_k: np.ndarray) -> np.ndarray:
        ks = np.exp(np.clip(log_k, -18.0, 12.0))
        chunks = []
        for mat_obs, ov in zip(obs_vecs, fit_ovs):
            try:
                rr.resetToOrigin()
                rr.integrator.setValue("relative_tolerance", 1e-6)
                rr.integrator.setValue("absolute_tolerance", 1e-10)
                rr.integrator.setValue("maximum_num_steps", 20000)
                for s, v0 in base_init_c.items():
                    rr.model[f"init([{s}])"] = float(ov.get(s, v0))
                rr.reset()
                for pid, kv in zip(k_ids, ks):
                    rr.model[pid] = float(kv)
                if sedml.output_start_time > sedml.initial_time:
                    rr.simulate(sedml.initial_time, sedml.output_start_time, 2)
                sim = np.asarray(
                    rr.simulate(sedml.output_start_time, sedml.output_end_time, n_pts, selections=selections),
                    dtype=np.float64,
                )[:, 1:]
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
            simulate_sbml(cand_xml, sedml, max_points=51)
            return cand_xml, round(time.perf_counter() - t0, 4), "improved"
        return sbml_xml, round(time.perf_counter() - t0, 4), "no_improvement"
    except Exception as exc:
        return sbml_xml, round(time.perf_counter() - t0, 4), f"opt_error:{type(exc).__name__}"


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
    Runs classical non-LLM Greedy-NNLS Mass-Action + MM + Hill Discovery on `partial_xml` + `observed_trajs`.
    """
    t0 = time.perf_counter()
    info = parse_sbml_structure(partial_xml)
    F = info["pure_reaction_species"]
    has_only_sub = info["species_has_only_sub"]
    if len(F) == 0 or not observed_trajs:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    # Keep only pure-reaction species present in observed trajectories AND avoid reserved SBML symbol `"time"`!
    F_obs = [s for s in F if s != "time" and all(s in tr["amount"] and s in tr["conc"] for tr in observed_trajs)]
    if not F_obs:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    X_kin, D_true = _extract_observed_kinetic_states_and_derivs(F_obs, has_only_sub, observed_trajs)
    if X_kin.shape[0] < 5:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    if info["num_reactions"] > 0:
        D_partial = _eval_partial_rates_at_states(partial_xml, F_obs, observed_trajs)
    else:
        D_partial = np.zeros_like(D_true)

    R_mat = D_true - D_partial
    M, S_n = R_mat.shape

    sp_scales = np.sqrt(np.mean(D_true ** 2, axis=0)) + 1e-6
    R_norm = R_mat / sp_scales[None, :]
    res_energy = np.sqrt(np.mean(R_norm ** 2, axis=0))

    active_order = [i for i in np.argsort(-res_energy) if res_energy[i] > 1e-3][:max_active_species]
    if not active_order:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    existing_rpm = info["rpm_set"]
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
            "rpm_key": key,
            "col_norm": norm,
            "formula_template": formula_template or " * ".join(default_terms),
        })
        cand_cols.append(flat / norm)

    ones = np.ones(M, dtype=np.float64)
    sp_meds = {i: max(float(np.median(np.maximum(X_kin[:, i], 0.0))), 1e-3) for i in active_order}
    for i in active_order:
        si = F_obs[i]
        xi = np.maximum(X_kin[:, i], 0.0)
        _add_cand([], [si], [], [(i, 1.0)], ones)
        _add_cand([si], [], [], [(i, -1.0)], xi)
        for km_mult in (0.25, 1.0):
            km = sp_meds[i] * km_mult
            _add_cand([si], [], [], [(i, -1.0)], xi / (km + xi), f"({{k}} * {si}) / ({km:.6g} + {si})")

    for i in active_order:
        si = F_obs[i]
        xi = np.maximum(X_kin[:, i], 0.0)
        km_i = sp_meds[i]
        for j in active_order:
            if i == j:
                continue
            sj = F_obs[j]
            _add_cand([si], [sj], [], [(i, -1.0), (j, 1.0)], xi)
            _add_cand([si], [sj], [], [(i, -1.0), (j, 1.0)], xi / (km_i + xi), f"({{k}} * {si}) / ({km_i:.6g} + {si})")
            _add_cand([], [sj], [si], [(j, 1.0)], 1.0 / (km_i ** 2 + xi ** 2), f"{{k}} / ({km_i ** 2:.6g} + {si}^2)")
            _add_cand([], [sj], [si], [(j, 1.0)], (xi ** 2) / (km_i ** 2 + xi ** 2), f"({{k}} * {si}^2) / ({km_i ** 2:.6g} + {si}^2)")

    top6 = active_order[:6]
    for i in top6:
        si = F_obs[i]
        xi = np.maximum(X_kin[:, i], 0.0)
        km_i = sp_meds[i]
        for j in top6:
            if j == i:
                continue
            sj = F_obs[j]
            xj = np.maximum(X_kin[:, j], 0.0)
            for k in top6:
                if k == i or k == j:
                    continue
                sk = F_obs[k]
                xk = np.maximum(X_kin[:, k], 0.0)
                _add_cand([si], [sj], [sk], [(i, -1.0), (j, 1.0)], xi * xk)
                _add_cand([si], [sj], [sk], [(i, -1.0), (j, 1.0)], (xi * xk) / (km_i + xi), f"({{k}} * {si} * {sk}) / ({km_i:.6g} + {si})")
                if i < j:
                    _add_cand([si, sj], [sk], [], [(i, -1.0), (j, -1.0), (k, 1.0)], xi * xj)
                    _add_cand([sk], [si, sj], [], [(k, -1.0), (i, 1.0), (j, 1.0)], xk)

    if not cand_cols:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    A_mat = np.column_stack(cand_cols)
    y_vec = R_norm.ravel()
    y_norm2 = float(np.dot(y_vec, y_vec))
    if y_norm2 < 1e-12:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    # Greedy Forward Nonnegative OMP preventing duplicate parallel reactions with identical RMS signature!
    selected: list[int] = []
    selected_rpm_keys: set = set()
    cur_res = y_vec.copy()
    cur_err2 = y_norm2
    cur_weights = np.zeros(0, dtype=np.float64)

    for _ in range(max_new_rxns):
        corrs = A_mat.T @ cur_res
        for j_idx, cdef in enumerate(cand_defs):
            if (j_idx in selected) or (cdef["rpm_key"] in selected_rpm_keys):
                corrs[j_idx] = -1.0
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
        selected_rpm_keys.add(cand_defs[best_j]["rpm_key"])
        cur_weights = w_trial
        cur_err2 = new_err2
        cur_res = y_vec - A_mat[:, selected] @ cur_weights

    chosen_rxns = []
    chosen_sel_idxs = []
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
            chosen_sel_idxs.append(s_idx)

    # Verify assembled SBML simulates cleanly without stiff blow-up and compute exact `deriv_r2` on KEPT prefix!
    pred_xml = partial_xml
    final_added = 0
    final_r2 = 0.0
    for k in range(len(chosen_rxns), 0, -1):
        try:
            cand_xml = _build_sbml_with_added_reactions(partial_xml, chosen_rxns[:k])
            simulate_sbml(cand_xml, sedml, max_points=51)
            pred_xml = cand_xml
            final_added = k
            _, kept_res = nnls(A_mat[:, chosen_sel_idxs[:k]], y_vec)
            final_r2 = round(max(0.0, 1.0 - float(kept_res ** 2) / max(y_norm2, 1e-12)), 4)
            break
        except Exception:
            continue

    polish_sec = 0.0
    polish_status = "disabled"
    if polish_ode and final_added > 0:
        pred_xml, polish_sec, polish_status = polish_sindy_rates_ode(
            pred_xml, sedml, observed_trajs, pert_overrides if pert_overrides is not None else [], max_nfev=30
        )

    return {
        "pred_xml": pred_xml,
        "num_added": final_added,
        "num_candidates_searched": len(cand_defs),
        "deriv_r2": final_r2,
        "polish_sec": polish_sec,
        "polish_status": polish_status,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
