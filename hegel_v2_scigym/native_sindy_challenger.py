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

import math
import time
from typing import Any

import libsbml
import numpy as np
import roadrunner
from scipy.optimize import least_squares, nnls

from hegel_v2_scigym.sbml_oracle import SedmlSpec, build_windowed_sim_times, parse_sbml_structure, simulate_sbml


def _eval_partial_rates_at_states(partial_xml: str, floating_ids: list[str], trajs: list[dict[str, Any]]) -> np.ndarray:
    """Evaluates exact partial-model `dn_i/dt` at interior observed states via RoadRunner `sid'` amount-rate access."""
    rr = roadrunner.RoadRunner(partial_xml)
    rr_fids = set(rr.model.getFloatingSpeciesIds())
    rows = []
    for tr in trajs:
        t = tr["time"]
        T = len(t)
        if T < 5:
            continue
        amt = tr["amount"]
        idxs = np.linspace(2, T - 3, min(40, T - 4), dtype=int)
        for ti in idxs:
            rr.model.setTime(float(t[ti]))
            for sid in floating_ids:
                if sid in rr_fids:
                    rr.model[sid] = float(amt[sid][ti])
            r_vec = [float(rr.model[f"{sid}'"]) if sid in rr_fids else 0.0 for sid in floating_ids]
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
        for j in range(rx.getNumModifiers()):
            if rx.getModifier(j).getId():
                ids.add(rx.getModifier(j).getId())
    for i in range(model.getNumFunctionDefinitions()):
        ids.add(model.getFunctionDefinition(i).getId())
    for i in range(model.getNumEvents()):
        if model.getEvent(i).getId():
            ids.add(model.getEvent(i).getId())
    return ids


def _check_sbml_ok(rc: int, label: str) -> None:
    if rc != libsbml.LIBSBML_OPERATION_SUCCESS:
        raise ValueError(f"libSBML setter failed ({label}, rc={rc})")


def _ast_name(sym: str) -> libsbml.ASTNode:
    n = libsbml.ASTNode(libsbml.AST_NAME)
    _check_sbml_ok(n.setName(sym), f"AST.setName({sym})")
    return n


def _ast_num(val: float) -> libsbml.ASTNode:
    n = libsbml.ASTNode(libsbml.AST_REAL)
    _check_sbml_ok(n.setValue(float(val)), f"AST.setValue({val})")
    return n


def _ast_prod(nodes: list[libsbml.ASTNode]) -> libsbml.ASTNode:
    if len(nodes) == 1:
        return nodes[0]
    acc = nodes[0]
    for nxt in nodes[1:]:
        mul = libsbml.ASTNode(libsbml.AST_TIMES)
        _check_sbml_ok(mul.addChild(acc), "AST.times.addChild(0)")
        _check_sbml_ok(mul.addChild(nxt), "AST.times.addChild(1)")
        acc = mul
    return acc


def _ast_pow2(sym: str) -> libsbml.ASTNode:
    pw = libsbml.ASTNode(libsbml.AST_POWER)
    _check_sbml_ok(pw.addChild(_ast_name(sym)), "AST.pow.addChild(0)")
    n2 = libsbml.ASTNode(libsbml.AST_INTEGER)
    _check_sbml_ok(n2.setValue(2), "AST.int.setValue(2)")
    _check_sbml_ok(pw.addChild(n2), "AST.pow.addChild(1)")
    return pw


def _build_kinetic_ast(pid: str, rx: dict[str, Any]) -> libsbml.ASTNode:
    """
    Constructs exact SBML MathML AST directly via `AST_NAME` nodes (never `parseL3Formula`), so valid
    species IDs like `"avogadro"`, `"time"`, `"pi"`, or `"inf"` are NEVER mangled into built-in csymbols!
    """
    spec = rx.get("kinetic_spec") or {"kind": "mass_action"}
    kind = spec["kind"]
    if kind == "mass_action":
        syms = [pid] + list(rx["reactants"]) + list(rx["modifiers"])
        return _ast_prod([_ast_name(s) for s in syms])
    if kind == "mm":
        num_syms = [pid] + list(spec["num_vars"])
        num = _ast_prod([_ast_name(s) for s in num_syms])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km"]))), "AST.mm.den.addChild(0)")
        _check_sbml_ok(den.addChild(_ast_name(spec["denom_var"])), "AST.mm.den.addChild(1)")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.mm.div.addChild(0)")
        _check_sbml_ok(div.addChild(den), "AST.mm.div.addChild(1)")
        return div
    if kind == "hill_rep":
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km2"]))), "AST.hrep.den.addChild(0)")
        _check_sbml_ok(den.addChild(_ast_pow2(spec["var"])), "AST.hrep.den.addChild(1)")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(_ast_name(pid)), "AST.hrep.div.addChild(0)")
        _check_sbml_ok(div.addChild(den), "AST.hrep.div.addChild(1)")
        return div
    if kind == "hill_act":
        num = _ast_prod([_ast_name(pid), _ast_pow2(spec["var"])])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km2"]))), "AST.hact.den.addChild(0)")
        _check_sbml_ok(den.addChild(_ast_pow2(spec["var"])), "AST.hact.den.addChild(1)")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.hact.div.addChild(0)")
        _check_sbml_ok(div.addChild(den), "AST.hact.div.addChild(1)")
        return div
    raise ValueError(f"Unknown kinetic_spec kind: {kind}")


def _build_sbml_with_added_reactions(
    partial_xml: str,
    reactions: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """Adds discovered elementary/nonlinear reactions cleanly via libsbml, returning `(xml, added_param_ids)`."""
    doc = libsbml.readSBMLFromString(partial_xml)
    if doc is None or doc.getModel() is None:
        raise ValueError("Invalid partial_xml")
    model = doc.getModel()
    level = int(doc.getLevel())
    version = int(doc.getVersion())
    used_ids = _collect_all_model_ids(model)
    added_param_ids: list[str] = []

    def _fresh_id(prefix: str, idx: int) -> str:
        cand = f"{prefix}_{idx}"
        while cand in used_ids:
            cand += "_x"
        used_ids.add(cand)
        return cand

    for idx, rx in enumerate(reactions):
        rid = _fresh_id("sindy_rxn", idx)
        pid = _fresh_id("k_sindy", idx)
        added_param_ids.append(pid)

        param = model.createParameter()
        _check_sbml_ok(param.setId(pid), f"param.setId({pid})")
        _check_sbml_ok(param.setValue(float(rx["rate"])), f"param.setValue({pid})")
        _check_sbml_ok(param.setConstant(True), f"param.setConstant({pid})")

        r = model.createReaction()
        _check_sbml_ok(r.setId(rid), f"rxn.setId({rid})")
        _check_sbml_ok(r.setReversible(False), f"rxn.setReversible({rid})")
        # `fast` attribute exists in SBML L3V1 (removed in L3V2 where setFast returns rc=-2)
        if level == 3 and version == 1:
            _check_sbml_ok(r.setFast(False), f"rxn.setFast({rid})")

        for sp in rx["reactants"]:
            sr = r.createReactant()
            _check_sbml_ok(sr.setSpecies(sp), f"reactant.setSpecies({sp})")
            _check_sbml_ok(sr.setStoichiometry(1.0), f"reactant.setStoichiometry({sp})")
            if level >= 3:
                _check_sbml_ok(sr.setConstant(True), f"reactant.setConstant({sp})")
        for sp in rx["products"]:
            sp_ref = r.createProduct()
            _check_sbml_ok(sp_ref.setSpecies(sp), f"product.setSpecies({sp})")
            _check_sbml_ok(sp_ref.setStoichiometry(1.0), f"product.setStoichiometry({sp})")
            if level >= 3:
                _check_sbml_ok(sp_ref.setConstant(True), f"product.setConstant({sp})")
        for sp in rx["modifiers"]:
            mr = r.createModifier()
            _check_sbml_ok(mr.setSpecies(sp), f"modifier.setSpecies({sp})")

        kl = r.createKineticLaw()
        ast = _build_kinetic_ast(pid, rx)
        _check_sbml_ok(kl.setMath(ast), f"kl.setMath({rid})")

    return libsbml.writeSBMLToString(doc), added_param_ids


def polish_sindy_rates_ode(
    sbml_xml: str,
    sedml: SedmlSpec,
    observed_trajs: list[dict[str, Any]],
    pert_overrides: list[dict[str, float]],
    max_nfev: int = 30,
    param_ids: list[str] | None = None,
) -> tuple[str, float, str]:
    """
    Trajectory-space nonlinear ODE parameter polishing (`scipy.optimize.least_squares` on `libroadrunner`)
    optimizing ONLY explicitly provided `param_ids` (never touching pre-existing model parameters!),
    using `rr.resetToOrigin()`, single-call continuous event-safe integration, and exact `np.interp`.
    """
    t0 = time.perf_counter()
    doc = libsbml.readSBMLFromString(sbml_xml)
    model = doc.getModel()
    k_ids = []
    k_init = []
    if param_ids is not None:
        for pid in param_ids:
            p = model.getParameter(pid)
            if p is not None:
                k_ids.append(pid)
                k_init.append(max(float(p.getValue()), 1e-8))
    else:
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
    has_events = model.getNumEvents() > 0
    needs_win_grid = (sedml.output_start_time > sedml.initial_time) or has_events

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
                win_grid = build_windowed_sim_times(sbml_xml, sedml, n_pts, rr=rr) if needs_win_grid else None
                if win_grid is not None:
                    full_times, out_indices = win_grid
                    sim = np.asarray(rr.simulate(times=full_times, selections=selections), dtype=np.float64)[out_indices, 1:]
                else:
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
                _check_sbml_ok(model.getParameter(pid).setValue(float(kv)), f"polish.setValue({pid})")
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
    budget: Any | None = None,
    struct_hash_fn: Any | None = None,
) -> dict[str, Any]:
    """
    Runs classical non-LLM Greedy-NNLS Mass-Action + MM + Hill Discovery on `partial_xml` + `observed_trajs`.
    When `budget` is provided, strictly charges EVERY support evaluation, structural compile, forward
    simulation, and retry attempt BEFORE executing it, failing closed if the budget is exhausted.
    """
    t0 = time.perf_counter()
    if budget is not None and budget.exhausted():
        return {"pred_xml": None, "num_added": 0, "num_candidates_searched": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "budget_exhausted", "budget_exhausted": True, "wall_sec": round(time.perf_counter() - t0, 4)}
    info = parse_sbml_structure(partial_xml)
    F = info["pure_reaction_species"]
    has_only_sub = info["species_has_only_sub"]
    if len(F) == 0 or not observed_trajs:
        return {"pred_xml": partial_xml, "num_added": 0, "deriv_r2": 0.0, "polish_sec": 0.0, "polish_status": "skipped", "wall_sec": round(time.perf_counter() - t0, 4)}

    # Keep all pure-reaction species present in observed trajectories (direct AST_NAME handles any valid SBML ID!)
    F_obs = [s for s in F if all(s in tr["amount"] and s in tr["conc"] for tr in observed_trajs)]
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
        kinetic_spec: dict[str, Any] | None = None,
    ) -> None:
        key = (tuple(sorted(set(reactants))), tuple(sorted(set(products))), tuple(sorted(set(modifiers))))
        if key in existing_rpm:
            return
        if budget is not None and not budget.charge_support_eval(1):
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
        cand_defs.append({
            "reactants": reactants,
            "products": products,
            "modifiers": modifiers,
            "rpm_key": key,
            "col_norm": norm,
            "kinetic_spec": kinetic_spec or {"kind": "mass_action"},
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
            _add_cand([si], [], [], [(i, -1.0)], xi / (km + xi), {"kind": "mm", "num_vars": [si], "km": km, "denom_var": si})

    for i in active_order:
        si = F_obs[i]
        xi = np.maximum(X_kin[:, i], 0.0)
        km_i = sp_meds[i]
        for j in active_order:
            if i == j:
                continue
            sj = F_obs[j]
            _add_cand([si], [sj], [], [(i, -1.0), (j, 1.0)], xi)
            _add_cand([si], [sj], [], [(i, -1.0), (j, 1.0)], xi / (km_i + xi), {"kind": "mm", "num_vars": [si], "km": km_i, "denom_var": si})
            _add_cand([], [sj], [si], [(j, 1.0)], 1.0 / (km_i ** 2 + xi ** 2), {"kind": "hill_rep", "km2": km_i ** 2, "var": si})
            _add_cand([], [sj], [si], [(j, 1.0)], (xi ** 2) / (km_i ** 2 + xi ** 2), {"kind": "hill_act", "km2": km_i ** 2, "var": si})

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
                _add_cand([si], [sj], [sk], [(i, -1.0), (j, 1.0)], (xi * xk) / (km_i + xi), {"kind": "mm", "num_vars": [si, sk], "km": km_i, "denom_var": si})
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

    chosen_sel_idxs = []
    for s_idx, w_val in zip(selected, cur_weights):
        if w_val <= 1e-9:
            continue
        cdef = cand_defs[s_idx]
        phys_rate = float(w_val / cdef["col_norm"])
        if phys_rate > 1e-12 and np.isfinite(phys_rate):
            chosen_sel_idxs.append(s_idx)

    # Verify assembled SBML simulates cleanly without stiff blow-up; refit NNLS on kept prefix so emitted XML
    # rates and reported `deriv_r2` match identically!
    pred_xml = partial_xml
    final_added = 0
    final_r2 = 0.0
    final_added_pids: list[str] = []
    final_kept_idxs: list[int] = []
    budget_hit = False
    for k in range(len(chosen_sel_idxs), 0, -1):
        try:
            sub_idxs = chosen_sel_idxs[:k]
            if budget is not None and not budget.charge_support_eval(len(sub_idxs)):
                budget_hit = True
                break
            w_sub, _ = nnls(A_mat[:, sub_idxs], y_vec)
            kept_rxns = []
            kept_idxs = []
            kept_w = []
            for s_idx, w_val in zip(sub_idxs, w_sub):
                if w_val <= 1e-9:
                    continue
                cdef = cand_defs[s_idx]
                phys_rate = float(w_val / cdef["col_norm"])
                if phys_rate > 1e-12 and np.isfinite(phys_rate):
                    kept_rxns.append({
                        "reactants": cdef["reactants"],
                        "products": cdef["products"],
                        "modifiers": cdef["modifiers"],
                        "rate": phys_rate,
                        "kinetic_spec": cdef["kinetic_spec"],
                    })
                    kept_idxs.append(s_idx)
                    kept_w.append(float(w_val))
            if not kept_rxns:
                continue
            cand_xml, added_pids = _build_sbml_with_added_reactions(partial_xml, kept_rxns)
            if budget is not None:
                sh = struct_hash_fn(cand_xml) if struct_hash_fn is not None else str(hash(cand_xml))
                admit_fn = getattr(budget, "admit_and_charge_forward_sim", budget.charge_forward_sim)
                if not budget.charge_compile(sh) or not admit_fn(1):
                    budget_hit = True
                    break
                charged_attempts = 1
                attempts_log: list[int] = []

                def _pre_attempt(attempt_num: int) -> bool:
                    nonlocal charged_attempts
                    if attempt_num <= 1:
                        return True
                    if admit_fn(1):
                        charged_attempts += 1
                        return True
                    return False

                try:
                    sim_res = simulate_sbml(
                        cand_xml,
                        sedml,
                        max_points=51,
                        allow_stiff_fallback=True,
                        attempts_out=attempts_log,
                        pre_attempt_cb=_pre_attempt,
                    )
                    extra_att = max(0, max(len(attempts_log), int(sim_res.get("sim_attempts", 1))) - charged_attempts)
                    if extra_att > 0 and not admit_fn(extra_att):
                        budget_hit = True
                        break
                except Exception:
                    extra_failed = max(0, len(attempts_log) - charged_attempts)
                    if extra_failed > 0:
                        admit_fn(extra_failed)
                    raise
            else:
                simulate_sbml(cand_xml, sedml, max_points=51)
            pred_xml = cand_xml
            final_added = len(kept_rxns)
            final_added_pids = added_pids
            final_kept_idxs = kept_idxs
            emitted_res = y_vec - A_mat[:, kept_idxs] @ np.asarray(kept_w, dtype=np.float64)
            final_r2 = round(max(0.0, 1.0 - float(np.dot(emitted_res, emitted_res)) / max(y_norm2, 1e-12)), 4)
            break
        except Exception:
            continue

    if budget is not None and budget_hit and final_added == 0:
        return {
            "pred_xml": None,
            "num_added": 0,
            "num_candidates_searched": len(cand_defs),
            "deriv_r2": 0.0,
            "polish_sec": 0.0,
            "polish_status": "budget_exhausted",
            "budget_exhausted": True,
            "wall_sec": round(time.perf_counter() - t0, 4),
        }

    polish_sec = 0.0
    polish_status = "disabled"
    if polish_ode and final_added > 0:
        pred_xml, polish_sec, polish_status = polish_sindy_rates_ode(
            pred_xml,
            sedml,
            observed_trajs,
            pert_overrides if pert_overrides is not None else [],
            max_nfev=30,
            param_ids=final_added_pids,
        )
        # Recompute `deriv_r2` directly from the returned XML's exact parameter values!
        if polish_status == "improved" and final_kept_idxs:
            pdoc = libsbml.readSBMLFromString(pred_xml)
            pmod = pdoc.getModel()
            pol_w = np.asarray(
                [float(pmod.getParameter(pid).getValue()) * cand_defs[s_idx]["col_norm"] for pid, s_idx in zip(final_added_pids, final_kept_idxs)],
                dtype=np.float64,
            )
            pol_res = y_vec - A_mat[:, final_kept_idxs] @ pol_w
            final_r2 = round(max(0.0, 1.0 - float(np.dot(pol_res, pol_res)) / max(y_norm2, 1e-12)), 4)

    return {
        "pred_xml": pred_xml,
        "num_added": final_added,
        "num_candidates_searched": len(cand_defs),
        "deriv_r2": final_r2,
        "polish_sec": polish_sec,
        "polish_status": polish_status,
        "wall_sec": round(time.perf_counter() - t0, 4),
    }
