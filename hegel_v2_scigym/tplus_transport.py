"""
Hegel v2 SciGym — Leak-Free Executable T+ Structural Morphism Bank & Target Instantiator.

Strictly honors `03_web_diagnosis.md` Section 3 ("A leak-free T+ treatment"):
  1. Donors are constructed purely from 0-LLM predictions using ONLY `(baseline, probe_1, probe_2)`
     (at most 2 donor-only perturbations per donor; ZERO truth XML, ZERO official RMS, ZERO hidden-panel
     scores, ZERO drop-1/modifier-stripped drafts!).
  2. An edit is admitted to the bank ONLY if it compiles cleanly, passes anti-gaming scaffold validation,
     and improves `probe_2` SMAPE by >= 0.02 relative to the REFITTED donor draft with that edit removed.
  3. Stored objects are strictly stripped typed executable morphisms (roles, compartment/unit compatibility,
     stoichiometric pattern, kinetic AST template, fresh parameter slots) — ZERO donor IDs, species names,
     fitted coefficients, trajectories, or numerical fingerprints.
  4. Retrieval enforces strict out-of-family exclusion (`donor_family != recipient_family`) and compiles
     instantiated edits with fresh parameters fitted strictly on admitted recipient observations!
"""

import hashlib
import json
from typing import Any

import libsbml
import numpy as np
from scipy.optimize import nnls

from hegel_v2_scigym.native_sindy_challenger import (
    _ast_name,
    _ast_num,
    _ast_pow2,
    _ast_prod,
    _check_sbml_ok,
    _collect_all_model_ids,
    _eval_partial_rates_at_states,
    _extract_observed_kinetic_states_and_derivs,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    compute_trajectory_smape,
    parse_sbml_structure,
    simulate_sbml,
)


# ---------------------------------------------------------------------------
# 1. Unified Typed Executable Compiler (Direct AST_NAME — zero symbol mangling!)
# ---------------------------------------------------------------------------

def build_typed_kinetic_ast(pid: str, rx: dict[str, Any]) -> libsbml.ASTNode:
    """
    Constructs exact SBML MathML AST directly via `AST_NAME` nodes (never `parseL3Formula`).
    Supported kinetic kinds:
      - `mass_action`: `k * prod(reactants + modifiers)`
      - `mm`: `(k * prod(num_vars)) / (km + denom_var)`
      - `hill_act`: `(k * var^2) / (km2 + var^2)`
      - `hill_rep`: `k / (km2 + var^2)`
      - `inhib_conv`: `(k * r0) / (km + mod_var)` (modifier inhibition of reaction on r0)
      - `hill_mod_conv`: `(k * r0 * mod_var^2) / (km2 + mod_var^2)` (cooperative modifier catalysis)
      - `saturating_auto`: `(k * var) / (km + var)` (saturating synthesis catalyzed by modifier `var`)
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
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km"]))), "AST.mm.den0")
        _check_sbml_ok(den.addChild(_ast_name(spec["denom_var"])), "AST.mm.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.mm.div0")
        _check_sbml_ok(div.addChild(den), "AST.mm.div1")
        return div
    if kind == "hill_rep":
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km2"]))), "AST.hrep.den0")
        _check_sbml_ok(den.addChild(_ast_pow2(spec["var"])), "AST.hrep.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(_ast_name(pid)), "AST.hrep.div0")
        _check_sbml_ok(div.addChild(den), "AST.hrep.div1")
        return div
    if kind == "hill_act":
        num = _ast_prod([_ast_name(pid), _ast_pow2(spec["var"])])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km2"]))), "AST.hact.den0")
        _check_sbml_ok(den.addChild(_ast_pow2(spec["var"])), "AST.hact.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.hact.div0")
        _check_sbml_ok(div.addChild(den), "AST.hact.div1")
        return div
    if kind == "inhib_conv":
        num = _ast_prod([_ast_name(pid), _ast_name(spec["r0"])])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km"]))), "AST.ic.den0")
        _check_sbml_ok(den.addChild(_ast_name(spec["mod_var"])), "AST.ic.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.ic.div0")
        _check_sbml_ok(div.addChild(den), "AST.ic.div1")
        return div
    if kind == "hill_mod_conv":
        num = _ast_prod([_ast_name(pid), _ast_name(spec["r0"]), _ast_pow2(spec["mod_var"])])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km2"]))), "AST.hmc.den0")
        _check_sbml_ok(den.addChild(_ast_pow2(spec["mod_var"])), "AST.hmc.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.hmc.div0")
        _check_sbml_ok(div.addChild(den), "AST.hmc.div1")
        return div
    if kind == "saturating_auto":
        num = _ast_prod([_ast_name(pid), _ast_name(spec["var"])])
        den = libsbml.ASTNode(libsbml.AST_PLUS)
        _check_sbml_ok(den.addChild(_ast_num(float(spec["km"]))), "AST.sa.den0")
        _check_sbml_ok(den.addChild(_ast_name(spec["var"])), "AST.sa.den1")
        div = libsbml.ASTNode(libsbml.AST_DIVIDE)
        _check_sbml_ok(div.addChild(num), "AST.sa.div0")
        _check_sbml_ok(div.addChild(den), "AST.sa.div1")
        return div
    raise ValueError(f"Unknown typed kinetic_spec kind: {kind}")


def compile_typed_reactions_to_sbml(
    partial_xml: str,
    reactions: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """
    Compiles a list of typed reaction dicts onto `partial_xml`, deduplicating by RPM key,
    checking all libSBML setter return codes, and returning `(sbml_xml, added_param_ids)`.
    """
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

    seen_rpm: set[tuple] = set()
    for idx, rx in enumerate(reactions):
        r_key = (
            tuple(sorted(set(rx["reactants"]))),
            tuple(sorted(set(rx["products"]))),
            tuple(sorted(set(rx["modifiers"]))),
        )
        if r_key in seen_rpm:
            continue
        seen_rpm.add(r_key)

        rate_val = float(rx["rate"])
        if not np.isfinite(rate_val) or rate_val <= 1e-12:
            continue

        rid = _fresh_id("hv2_rxn", idx)
        pid = _fresh_id("k_hv2", idx)
        added_param_ids.append(pid)

        param = model.createParameter()
        _check_sbml_ok(param.setId(pid), f"param.setId({pid})")
        _check_sbml_ok(param.setValue(rate_val), f"param.setValue({pid})")
        _check_sbml_ok(param.setConstant(True), f"param.setConstant({pid})")

        r = model.createReaction()
        _check_sbml_ok(r.setId(rid), f"rxn.setId({rid})")
        _check_sbml_ok(r.setReversible(False), f"rxn.setReversible({rid})")
        if level == 3 and version == 1:
            _check_sbml_ok(r.setFast(False), f"rxn.setFast({rid})")

        for sp in rx["reactants"]:
            sr = r.createReactant()
            _check_sbml_ok(sr.setSpecies(sp), f"reactant.setSpecies({sp})")
            _check_sbml_ok(sr.setStoichiometry(1.0), f"reactant.setStoichiometry({sp})")
            if level >= 3:
                _check_sbml_ok(sr.setConstant(True), f"reactant.setConstant({sp})")
        for sp in rx["products"]:
            pr = r.createProduct()
            _check_sbml_ok(pr.setSpecies(sp), f"product.setSpecies({sp})")
            _check_sbml_ok(pr.setStoichiometry(1.0), f"product.setStoichiometry({sp})")
            if level >= 3:
                _check_sbml_ok(pr.setConstant(True), f"product.setConstant({sp})")
        for sp in rx["modifiers"]:
            mr = r.createModifier()
            _check_sbml_ok(mr.setSpecies(sp), f"modifier.setSpecies({sp})")

        kl = r.createKineticLaw()
        ast = build_typed_kinetic_ast(pid, rx)
        _check_sbml_ok(kl.setMath(ast), f"kl.setMath({rid})")

    return libsbml.writeSBMLToString(doc), added_param_ids


def evaluate_typed_flux_vector(
    rx: dict[str, Any],
    X_kin: np.ndarray,
    sp_to_idx: dict[str, int],
) -> np.ndarray | None:
    """Evaluates unit-rate flux vector `v_0(X_kin)` for a typed reaction dict over observed kinetic states."""
    M = X_kin.shape[0]
    spec = rx.get("kinetic_spec") or {"kind": "mass_action"}
    kind = spec["kind"]
    try:
        if kind == "mass_action":
            v = np.ones(M, dtype=np.float64)
            for s in list(rx["reactants"]) + list(rx["modifiers"]):
                v = v * np.maximum(X_kin[:, sp_to_idx[s]], 0.0)
            return v
        if kind == "mm":
            v = np.ones(M, dtype=np.float64)
            for s in spec["num_vars"]:
                v = v * np.maximum(X_kin[:, sp_to_idx[s]], 0.0)
            xd = np.maximum(X_kin[:, sp_to_idx[spec["denom_var"]]], 0.0)
            return v / (float(spec["km"]) + xd)
        if kind == "hill_rep":
            xv = np.maximum(X_kin[:, sp_to_idx[spec["var"]]], 0.0)
            return 1.0 / (float(spec["km2"]) + xv ** 2)
        if kind == "hill_act":
            xv = np.maximum(X_kin[:, sp_to_idx[spec["var"]]], 0.0)
            return (xv ** 2) / (float(spec["km2"]) + xv ** 2)
        if kind == "inhib_conv":
            xr = np.maximum(X_kin[:, sp_to_idx[spec["r0"]]], 0.0)
            xm = np.maximum(X_kin[:, sp_to_idx[spec["mod_var"]]], 0.0)
            return xr / (float(spec["km"]) + xm)
        if kind == "hill_mod_conv":
            xr = np.maximum(X_kin[:, sp_to_idx[spec["r0"]]], 0.0)
            xm = np.maximum(X_kin[:, sp_to_idx[spec["mod_var"]]], 0.0)
            return (xr * (xm ** 2)) / (float(spec["km2"]) + xm ** 2)
        if kind == "saturating_auto":
            xv = np.maximum(X_kin[:, sp_to_idx[spec["var"]]], 0.0)
            return xv / (float(spec["km"]) + xv)
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# 2. Weak/Integral + Derivative Candidate Feature Matrix Builder
# ---------------------------------------------------------------------------

def build_weak_integral_and_deriv_targets(
    partial_xml: str,
    F_obs: list[str],
    has_only_sub: dict[str, bool],
    observed_trajs: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Constructs BOTH:
      1. Pointwise interior kinetic states `X_kin` & residual derivatives `R_deriv`, AND
      2. Multi-window exact integral targets `dn_i(t_a, t_b) = n_i(t_b) - n_i(t_a)` together with
         quadrature weights (`trapezoidal` integration of candidate fluxes over `[t_a, t_b]`)!
    Integral weak-form fitting eliminates finite-difference noise on stiff/sharp ODE transitions!
    """
    X_kin, D_true = _extract_observed_kinetic_states_and_derivs(F_obs, has_only_sub, observed_trajs)
    info = parse_sbml_structure(partial_xml)
    if info["num_reactions"] > 0 and X_kin.shape[0] > 0:
        D_part = _eval_partial_rates_at_states(partial_xml, F_obs, observed_trajs)
    else:
        D_part = np.zeros_like(D_true)
    R_deriv = D_true - D_part
    sp_scales_d = np.sqrt(np.mean(D_true ** 2, axis=0)) + 1e-6 if D_true.shape[0] > 0 else np.ones(len(F_obs))

    # Build exact weak-integral windows per trajectory: 6 overlapping sub-intervals per traj
    win_specs: list[dict[str, Any]] = []
    win_targets: list[np.ndarray] = []
    for tr in observed_trajs:
        t = np.asarray(tr["time"], dtype=np.float64)
        T = t.size
        if T < 6:
            continue
        amt = tr.get("amount", {})
        conc = tr.get("conc", {})
        if not all((s in amt and s in conc) for s in F_obs):
            continue
        X_full = np.column_stack([
            np.asarray(amt[s], dtype=np.float64) if has_only_sub.get(s, False) else np.asarray(conc[s], dtype=np.float64)
            for s in F_obs
        ])  # [T, S]
        N_full = np.column_stack([np.asarray(amt[s], dtype=np.float64) for s in F_obs])  # [T, S]
        q1, q2, q3 = T // 4, T // 2, (3 * T) // 4
        intervals = [(0, q1), (q1, q2), (q2, q3), (q3, T - 1), (0, q2), (q2, T - 1), (0, T - 1)]
        for a_i, b_i in intervals:
            if b_i <= a_i + 1:
                continue
            dn = N_full[b_i] - N_full[a_i]
            win_specs.append({"t_seg": t[a_i : b_i + 1], "X_seg": X_full[a_i : b_i + 1]})
            win_targets.append(dn)

    if win_targets:
        Y_int = np.vstack(win_targets)  # [W, S]
        sp_scales_i = np.sqrt(np.mean(Y_int ** 2, axis=0)) + 1e-6
    else:
        Y_int = np.zeros((0, len(F_obs)), dtype=np.float64)
        sp_scales_i = np.ones(len(F_obs), dtype=np.float64)

    return {
        "X_kin": X_kin,
        "R_deriv": R_deriv,
        "sp_scales_d": sp_scales_d,
        "win_specs": win_specs,
        "Y_int": Y_int,
        "sp_scales_i": sp_scales_i,
        "y_joint": np.concatenate([
            (R_deriv / sp_scales_d[None, :]).ravel(),
            (Y_int / sp_scales_i[None, :]).ravel(),
        ]) if (R_deriv.size > 0 or Y_int.size > 0) else np.zeros(0, dtype=np.float64),
    }


def reaction_to_joint_column(
    rx: dict[str, Any],
    F_obs: list[str],
    sp_to_idx: dict[str, int],
    target_pack: dict[str, Any],
) -> tuple[np.ndarray, float] | None:
    """Computes normalized combined `[derivative; integral]` design column for `rx` (unit-rate!)."""
    X_kin = target_pack["X_kin"]
    sp_scales_d = target_pack["sp_scales_d"]
    win_specs = target_pack["win_specs"]
    sp_scales_i = target_pack["sp_scales_i"]
    S_n = len(F_obs)

    stoich = np.zeros(S_n, dtype=np.float64)
    for sp in rx["reactants"]:
        if sp in sp_to_idx:
            stoich[sp_to_idx[sp]] -= 1.0
    for sp in rx["products"]:
        if sp in sp_to_idx:
            stoich[sp_to_idx[sp]] += 1.0
    if np.all(stoich == 0.0):
        return None

    # Derivative chunk
    if X_kin.shape[0] > 0:
        v_d = evaluate_typed_flux_vector(rx, X_kin, sp_to_idx)
        if v_d is None or not np.all(np.isfinite(v_d)) or np.max(np.abs(v_d)) < 1e-14:
            return None
        col_d = (v_d[:, None] * stoich[None, :]) / sp_scales_d[None, :]
        flat_d = col_d.ravel()
    else:
        flat_d = np.zeros(0, dtype=np.float64)

    # Weak integral chunk (trapezoidal quadrature of v_0(X(t)) over each window!)
    if win_specs:
        W = len(win_specs)
        int_flux = np.zeros(W, dtype=np.float64)
        for w_i, ws in enumerate(win_specs):
            v_seg = evaluate_typed_flux_vector(rx, ws["X_seg"], sp_to_idx)
            if v_seg is None or not np.all(np.isfinite(v_seg)):
                return None
            int_flux[w_i] = float(np.trapezoid(v_seg, ws["t_seg"]) if hasattr(np, "trapezoid") else np.trapz(v_seg, ws["t_seg"]))
        col_i = (int_flux[:, None] * stoich[None, :]) / sp_scales_i[None, :]
        flat_i = col_i.ravel()
    else:
        flat_i = np.zeros(0, dtype=np.float64)

    flat = np.concatenate([flat_d, flat_i])
    norm = float(np.linalg.norm(flat))
    if not np.isfinite(norm) or norm < 1e-12:
        return None
    return flat / norm, norm


# ---------------------------------------------------------------------------
# 3. Typed Structural Morphism Lifting & Out-of-Family Target Instantiation
# ---------------------------------------------------------------------------

def lift_reaction_to_typed_morphism(
    rx: dict[str, Any],
    donor_info: dict[str, Any],
    donor_family: str,
    probe2_gain: float,
) -> dict[str, Any]:
    """
    Lifts a validated concrete donor reaction edit into a STRIPPED, leak-free typed executable morphism:
      - Zero donor IDs, species names, fitted coefficients, trajectories, or numerical fingerprints!
      - Preserves abstract roles, stoichiometric pattern, compartment-equality constraints,
        `hasOnlySubstanceUnits` types, and kinetic AST family + relative Km-scale multiplier!
    """
    ordered_sp: list[str] = []
    for sp in list(rx["reactants"]) + list(rx["products"]) + list(rx["modifiers"]):
        if sp not in ordered_sp:
            ordered_sp.append(sp)
    sp_to_role = {sp: f"R{i}" for i, sp in enumerate(ordered_sp)}

    r_roles = [sp_to_role[s] for s in rx["reactants"]]
    p_roles = [sp_to_role[s] for s in rx["products"]]
    m_roles = [sp_to_role[s] for s in rx["modifiers"]]

    sp_comp = donor_info.get("species_comp", {})
    sp_sub = donor_info.get("species_has_only_sub", {})
    same_comp_pairs = []
    for i in range(len(ordered_sp)):
        for j in range(i + 1, len(ordered_sp)):
            if sp_comp.get(ordered_sp[i]) == sp_comp.get(ordered_sp[j]):
                same_comp_pairs.append([f"R{i}", f"R{j}"])
    role_sub = {f"R{i}": bool(sp_sub.get(s, False)) for i, s in enumerate(ordered_sp)}

    spec = rx.get("kinetic_spec") or {"kind": "mass_action"}
    kind = spec["kind"]
    abstract_spec: dict[str, Any] = {"kind": kind}
    if "km_mult" in spec:
        abstract_spec["km_mult"] = float(spec["km_mult"])
    if kind == "mm":
        abstract_spec["num_roles"] = [sp_to_role[s] for s in spec["num_vars"]]
        abstract_spec["denom_role"] = sp_to_role[spec["denom_var"]]
    elif kind in ("hill_rep", "hill_act", "saturating_auto"):
        abstract_spec["var_role"] = sp_to_role[spec["var"]]
    elif kind in ("inhib_conv", "hill_mod_conv"):
        abstract_spec["r0_role"] = sp_to_role[spec["r0"]]
        abstract_spec["mod_role"] = sp_to_role[spec["mod_var"]]

    # Structural context tag (strictly observable properties, zero donor fingerprints)
    ctx = {
        "n_reactants": len(r_roles),
        "n_products": len(p_roles),
        "n_modifiers": len(m_roles),
        "n_roles": len(ordered_sp),
        "kinetic_kind": kind,
        "breaks_total_mass": len(r_roles) != len(p_roles),
        "has_modifier": len(m_roles) > 0,
        "cross_species_transfer": (len(r_roles) >= 1 and len(p_roles) >= 1 and len(set(r_roles) & set(p_roles)) == 0),
    }

    canonical_obj = {
        "n_roles": len(ordered_sp),
        "reactant_roles": r_roles,
        "product_roles": p_roles,
        "modifier_roles": m_roles,
        "same_comp_pairs": same_comp_pairs,
        "role_has_only_sub": role_sub,
        "abstract_kinetic_spec": abstract_spec,
        "context": ctx,
    }
    template_hash = hashlib.sha256(json.dumps(canonical_obj, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return {
        "template_hash": template_hash,
        "donor_family": donor_family,
        **canonical_obj,
    }


def _build_donor_candidate_library(
    F_obs: list[str],
    X_kin: np.ndarray,
    existing_rpm: set,
) -> list[dict[str, Any]]:
    """Builds the rich typed biochemical candidate library for donor extraction & classical solvers."""
    cands: list[dict[str, Any]] = []
    S_n = len(F_obs)
    sp_meds = {i: max(float(np.median(np.maximum(X_kin[:, i], 0.0))), 1e-3) for i in range(S_n)}

    def _emit(r: list[str], p: list[str], m: list[str], kspec: dict[str, Any]) -> None:
        key = (tuple(sorted(set(r))), tuple(sorted(set(p))), tuple(sorted(set(m))))
        if key in existing_rpm:
            return
        cands.append({"reactants": r, "products": p, "modifiers": m, "rpm_key": key, "kinetic_spec": kspec})

    for i in range(S_n):
        si = F_obs[i]
        km = sp_meds[i]
        _emit([], [si], [], {"kind": "mass_action"})
        _emit([si], [], [], {"kind": "mass_action"})
        for mult in (0.25, 1.0):
            _emit([si], [], [], {"kind": "mm", "num_vars": [si], "km": km * mult, "km_mult": mult, "denom_var": si})
        _emit([], [si], [si], {"kind": "saturating_auto", "var": si, "km": km, "km_mult": 1.0})

    for i in range(S_n):
        si = F_obs[i]
        km_i = sp_meds[i]
        for j in range(S_n):
            if i == j:
                continue
            sj = F_obs[j]
            _emit([si], [sj], [], {"kind": "mass_action"})
            _emit([si], [sj], [], {"kind": "mm", "num_vars": [si], "km": km_i, "km_mult": 1.0, "denom_var": si})
            _emit([], [sj], [si], {"kind": "mass_action"})
            _emit([], [sj], [si], {"kind": "saturating_auto", "var": si, "km": km_i, "km_mult": 1.0})
            _emit([], [sj], [si], {"kind": "hill_rep", "km2": km_i ** 2, "km_mult": 1.0, "var": si})
            _emit([], [sj], [si], {"kind": "hill_act", "km2": km_i ** 2, "km_mult": 1.0, "var": si})
            _emit([sj], [], [si], {"kind": "mass_action"})
            _emit([sj], [], [si], {"kind": "inhib_conv", "r0": sj, "km": km_i, "km_mult": 1.0, "mod_var": si})
            _emit([sj], [], [si], {"kind": "hill_mod_conv", "r0": sj, "km2": km_i ** 2, "km_mult": 1.0, "mod_var": si})

    # 3-species interactions on up to 6 highest-variation species
    if S_n >= 3:
        var_scores = np.std(X_kin, axis=0) / (np.mean(np.abs(X_kin), axis=0) + 1e-6)
        top6 = [int(idx) for idx in np.argsort(-var_scores)[:6]]
        for i in top6:
            si = F_obs[i]
            km_i = sp_meds[i]
            for j in top6:
                if j == i:
                    continue
                sj = F_obs[j]
                for k in top6:
                    if k == i or k == j:
                        continue
                    sk = F_obs[k]
                    km_k = sp_meds[k]
                    _emit([si], [sj], [sk], {"kind": "mass_action"})
                    _emit([si], [sj], [sk], {"kind": "mm", "num_vars": [si, sk], "km": km_i, "km_mult": 1.0, "denom_var": si})
                    _emit([si], [sj], [sk], {"kind": "inhib_conv", "r0": si, "km": km_k, "km_mult": 1.0, "mod_var": sk})
                    if i < j:
                        _emit([si, sj], [sk], [], {"kind": "mass_action"})
                        _emit([sk], [si, sj], [], {"kind": "mass_action"})
    return cands


def _fit_rxn_subset_joint(
    rxn_defs: list[dict[str, Any]],
    F_obs: list[str],
    sp_to_idx: dict[str, int],
    target_pack: dict[str, Any],
    budget: Any | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Fits nonnegative rates jointly on `[deriv; integral]` targets via NNLS; charges `budget` when supplied."""
    if not rxn_defs:
        return [], 0.0
    if budget is not None and not budget.charge_support_eval(len(rxn_defs)):
        return [], 0.0
    cols = []
    norms = []
    valid_defs = []
    for rd in rxn_defs:
        res = reaction_to_joint_column(rd, F_obs, sp_to_idx, target_pack)
        if res is not None:
            cols.append(res[0])
            norms.append(res[1])
            valid_defs.append(rd)
    if not cols:
        return [], 0.0
    A = np.column_stack(cols)
    y = target_pack["y_joint"]
    y2 = float(np.dot(y, y))
    if y2 < 1e-12:
        return [], 0.0
    w, res_norm = nnls(A, y)
    fitted = []
    kept_cols = []
    kept_w = []
    for c_i, (rd, wv, nrm) in enumerate(zip(valid_defs, w, norms)):
        if wv <= 1e-9:
            continue
        phys = float(wv / nrm)
        if phys > 1e-12 and np.isfinite(phys):
            fitted.append({
                "reactants": rd["reactants"],
                "products": rd["products"],
                "modifiers": rd["modifiers"],
                "rpm_key": rd["rpm_key"],
                "kinetic_spec": rd["kinetic_spec"],
                "rate": phys,
            })
            kept_cols.append(c_i)
            kept_w.append(float(wv))
    if not fitted:
        return [], 0.0
    rem = y - A[:, kept_cols] @ np.asarray(kept_w, dtype=np.float64)
    r2 = max(0.0, 1.0 - float(np.dot(rem, rem)) / y2)
    return fitted, r2


def extract_donor_bank_zero_llm(
    donor_instances: list[dict[str, Any]],
    model_to_family: dict[str, str],
    min_probe2_smape_gain: float = 0.02,
    max_donor_rxns: int = 8,
) -> dict[str, Any]:
    """
    Builds a frozen, leak-free executable T+ typed donor bank from `donor_instances` using ZERO LLM calls:
      - Each donor gets ONLY `baseline + 2 donor-only probes` (`probe_1`, `probe_2`).
      - Fits candidate edits ONLY on `(baseline, probe_1)`.
      - Admits an edit ONLY IF it compiles, passes anti-gaming validation, AND improves `probe_2` SMAPE
        by `>= min_probe2_smape_gain` (0.02) relative to the REFITTED donor draft with that edit removed!
    """
    morphisms_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    total_donor_perts = 0
    donor_summaries: list[dict[str, Any]] = []

    for inst in donor_instances:
        mid = inst["model_id"]
        fam = model_to_family[mid]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sed = parse_sbml_structure(p_xml)
        from hegel_v2_scigym.sbml_oracle import parse_sedml_uniform_timecourse
        sed_spec = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))

        broker = ExperimentBroker(t_xml, p_xml, sed_spec, budget=NumericalBudget(max_perts=2))
        base = broker.get_baseline()
        # Pick 2 distinct probes spanning different species when available (deterministic, zero truth access)
        chosen_acts = []
        seen_sp = set()
        for act in broker.action_menu:
            if act["species"] not in seen_sp:
                chosen_acts.append(act)
                seen_sp.add(act["species"])
                if len(chosen_acts) == 2:
                    break
        for act in broker.action_menu:
            if len(chosen_acts) >= 2:
                break
            if act not in chosen_acts:
                chosen_acts.append(act)

        p1 = broker.request_perturbation(chosen_acts[0]["condition_id"]) if len(chosen_acts) >= 1 else None
        p2 = broker.request_perturbation(chosen_acts[1]["condition_id"]) if len(chosen_acts) >= 2 else None
        total_donor_perts += broker.budget.perts_used

        if p1 is None or p2 is None:
            donor_summaries.append({"donor_family": fam, "admitted_count": 0, "status": "missing_probe"})
            continue

        train_trajs = [base, p1]
        F_obs = [s for s in sed["pure_reaction_species"] if all(s in tr["amount"] and s in tr["conc"] for tr in train_trajs)]
        if not F_obs:
            donor_summaries.append({"donor_family": fam, "admitted_count": 0, "status": "no_pure_species"})
            continue
        sp_to_idx = {s: i for i, s in enumerate(F_obs)}
        tpack = build_weak_integral_and_deriv_targets(p_xml, F_obs, sed["species_has_only_sub"], train_trajs)
        cand_lib = _build_donor_candidate_library(F_obs, tpack["X_kin"], sed["rpm_set"])

        # Precompute joint columns on `(baseline, probe_1)`
        col_list = []
        valid_cands = []
        for cd in cand_lib:
            res = reaction_to_joint_column(cd, F_obs, sp_to_idx, tpack)
            if res is not None:
                col_list.append(res[0])
                valid_cands.append(cd)
        if not col_list:
            donor_summaries.append({"donor_family": fam, "admitted_count": 0, "status": "empty_lib"})
            continue

        A = np.column_stack(col_list)
        y = tpack["y_joint"]
        y2 = float(np.dot(y, y))
        selected: list[int] = []
        used_rpm: set = set()
        cur_res = y.copy()
        cur_err2 = y2
        for _ in range(max_donor_rxns):
            corrs = A.T @ cur_res
            for j, cd in enumerate(valid_cands):
                if j in selected or cd["rpm_key"] in used_rpm:
                    corrs[j] = -1.0
            bj = int(np.argmax(corrs))
            if corrs[bj] <= 1e-9:
                break
            trial = selected + [bj]
            w_t, rn = nnls(A[:, trial], y)
            ne2 = float(rn ** 2)
            if (cur_err2 - ne2) / max(y2, 1e-12) < 0.015:
                break
            selected = trial
            used_rpm.add(valid_cands[bj]["rpm_key"])
            cur_err2 = ne2
            cur_res = y - A[:, selected] @ w_t

        nominated_defs = [valid_cands[j] for j in selected]
        fitted_full, _ = _fit_rxn_subset_joint(nominated_defs, F_obs, sp_to_idx, tpack)
        if not fitted_full:
            donor_summaries.append({"donor_family": fam, "admitted_count": 0, "status": "no_fit"})
            continue

        # Compile full draft and evaluate strictly on held-out donor `probe_2`!
        try:
            full_xml, _ = compile_typed_reactions_to_sbml(p_xml, fitted_full)
            ok_v, _ = validate_candidate_against_scaffold(p_xml, full_xml)
            if not ok_v:
                raise ValueError("invalid full donor draft")
            sim_full_p2 = simulate_sbml(full_xml, sed_spec, initial_conc_overrides=p2["overrides"], max_points=len(p2["time"]))
            smape_full_p2 = compute_trajectory_smape(p2["conc"], sim_full_p2["conc"])
        except Exception:
            donor_summaries.append({"donor_family": fam, "admitted_count": 0, "status": "full_sim_failed"})
            continue

        admitted_here = 0
        for idx_e, rx_e in enumerate(fitted_full):
            ablated_defs = [r for k, r in enumerate(fitted_full) if k != idx_e]
            if ablated_defs:
                fitted_abl, _ = _fit_rxn_subset_joint(ablated_defs, F_obs, sp_to_idx, tpack)
                try:
                    abl_xml, _ = compile_typed_reactions_to_sbml(p_xml, fitted_abl)
                    ok_a, _ = validate_candidate_against_scaffold(p_xml, abl_xml)
                    if not ok_a:
                        continue
                    sim_abl_p2 = simulate_sbml(abl_xml, sed_spec, initial_conc_overrides=p2["overrides"], max_points=len(p2["time"]))
                    smape_abl_p2 = compute_trajectory_smape(p2["conc"], sim_abl_p2["conc"])
                except Exception:
                    continue
            else:
                try:
                    sim_abl_p2 = simulate_sbml(p_xml, sed_spec, initial_conc_overrides=p2["overrides"], max_points=len(p2["time"]))
                    smape_abl_p2 = compute_trajectory_smape(p2["conc"], sim_abl_p2["conc"])
                except Exception:
                    continue

            gain = float(smape_abl_p2 - smape_full_p2)
            if gain >= min_probe2_smape_gain:
                morph = lift_reaction_to_typed_morphism(rx_e, sed, fam, gain)
                mkey = (morph["template_hash"], fam)
                if mkey not in morphisms_by_key:
                    morphisms_by_key[mkey] = morph
                    admitted_here += 1

        donor_summaries.append({"donor_family": fam, "admitted_count": admitted_here, "status": "ok"})

    morphisms = sorted(morphisms_by_key.values(), key=lambda x: (x["template_hash"], x["donor_family"]))
    bank_hash = hashlib.sha256(json.dumps(morphisms, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "bank_sha256": bank_hash,
        "num_donors": len(donor_instances),
        "total_donor_perturbations": total_donor_perts,
        "num_morphisms": len(morphisms),
        "morphisms": morphisms,
        "donor_summaries": donor_summaries,
    }


def export_recipient_bank(
    bank: dict[str, Any],
    recipient_family: str,
) -> dict[str, Any]:
    """
    Curation boundary between donor bank extraction and recipient inference:
      - Excludes all morphisms whose internal `donor_family == recipient_family`.
      - Deduplicates identical structural templates (`template_hash`) across donors.
      - Strips ALL donor/family identifiers (`donor_family`, `donor_summaries`, etc.) so ZERO
        donor identity can survive across the transport boundary!
    """
    seen: dict[str, dict[str, Any]] = {}
    for m in bank.get("morphisms", []):
        if m.get("donor_family") == recipient_family:
            continue
        th = m["template_hash"]
        if th not in seen:
            seen[th] = {k: v for k, v in m.items() if k != "donor_family"}
    anon_morphs = [seen[th] for th in sorted(seen.keys())]
    exp_hash = hashlib.sha256(json.dumps(anon_morphs, sort_keys=True).encode("utf-8")).hexdigest()
    return {
        "bank_sha256": exp_hash,
        "num_morphisms": len(anon_morphs),
        "same_family_excluded": True,
        "donor_identities_stripped": True,
        "morphisms": anon_morphs,
    }


def instantiate_morphisms_for_recipient(
    bank: dict[str, Any],
    recipient_family: str,
    recipient_info: dict[str, Any],
    F_obs: list[str],
    X_kin: np.ndarray,
    existing_rpm: set,
    max_instantiations: int = 160,
) -> list[dict[str, Any]]:
    """
    Matches eligible out-of-family typed morphisms onto recipient species respecting compartment-equality
    and `hasOnlySubstanceUnits` types, instantiating FRESH parameters from recipient's own `X_kin` scales
    (NEVER copying donor coefficients!). Supports pre-anonymized banks from `export_recipient_bank` as well
    as raw curated banks (filtering `donor_family != recipient_family` if present).
    """
    if bank.get("donor_identities_stripped"):
        eligible = list(bank.get("morphisms", []))
    else:
        eligible = [m for m in bank.get("morphisms", []) if m.get("donor_family") != recipient_family]
    if not eligible or not F_obs:
        return []

    sp_comp = recipient_info.get("species_comp", {})
    sp_sub = recipient_info.get("species_has_only_sub", {})
    sp_meds = {F_obs[i]: max(float(np.median(np.maximum(X_kin[:, i], 0.0))), 1e-3) for i in range(len(F_obs))}
    # Prioritize highest-variation recipient species so 3-role mappings stay bounded
    var_scores = np.std(X_kin, axis=0) / (np.mean(np.abs(X_kin), axis=0) + 1e-6)
    ranked_sp = [F_obs[int(idx)] for idx in np.argsort(-var_scores)[:6]]

    # Deduplicate templates across different out-of-family donors (keep deterministic sorted donor record)
    unique_templates: dict[str, dict[str, Any]] = {}
    for m in eligible:
        th = m["template_hash"]
        if th not in unique_templates:
            unique_templates[th] = m

    instantiated: list[dict[str, Any]] = []
    seen_inst_keys: set[tuple] = set()

    for th in sorted(unique_templates.keys()):
        m = unique_templates[th]
        n_roles = int(m["n_roles"])
        if n_roles > len(ranked_sp):
            continue
        role_sub = m["role_has_only_sub"]
        same_comp_pairs = [tuple(p) for p in m["same_comp_pairs"]]

        # Enumerate distinct-species role assignments satisfying type & compartment constraints
        def _enum_assignments(idx_r: int, cur: dict[str, str], used: set[str]):
            if len(instantiated) >= max_instantiations:
                return
            if idx_r == n_roles:
                for ra, rb in same_comp_pairs:
                    if sp_comp.get(cur[ra]) != sp_comp.get(cur[rb]):
                        return
                r_sp = [cur[r] for r in m["reactant_roles"]]
                p_sp = [cur[r] for r in m["product_roles"]]
                mod_sp = [cur[r] for r in m["modifier_roles"]]
                rpm_key = (tuple(sorted(set(r_sp))), tuple(sorted(set(p_sp))), tuple(sorted(set(mod_sp))))
                if rpm_key in existing_rpm:
                    return

                aspec = m["abstract_kinetic_spec"]
                kind = aspec["kind"]
                mult = float(aspec.get("km_mult", 1.0))
                if kind == "mass_action":
                    kspec = {"kind": "mass_action"}
                elif kind == "mm":
                    dv = cur[aspec["denom_role"]]
                    kspec = {"kind": "mm", "num_vars": [cur[r] for r in aspec["num_roles"]], "km": sp_meds[dv] * mult, "km_mult": mult, "denom_var": dv}
                elif kind in ("hill_rep", "hill_act"):
                    vv = cur[aspec["var_role"]]
                    kspec = {"kind": kind, "km2": (sp_meds[vv] * mult) ** 2, "km_mult": mult, "var": vv}
                elif kind == "saturating_auto":
                    vv = cur[aspec["var_role"]]
                    kspec = {"kind": "saturating_auto", "km": sp_meds[vv] * mult, "km_mult": mult, "var": vv}
                elif kind == "inhib_conv":
                    r0v = cur[aspec["r0_role"]]
                    mv = cur[aspec["mod_role"]]
                    kspec = {"kind": "inhib_conv", "r0": r0v, "km": sp_meds[mv] * mult, "km_mult": mult, "mod_var": mv}
                elif kind == "hill_mod_conv":
                    r0v = cur[aspec["r0_role"]]
                    mv = cur[aspec["mod_role"]]
                    kspec = {"kind": "hill_mod_conv", "r0": r0v, "km2": (sp_meds[mv] * mult) ** 2, "km_mult": mult, "mod_var": mv}
                else:
                    return

                inst_key = (rpm_key, kind, round(mult, 4))
                if inst_key in seen_inst_keys:
                    return
                seen_inst_keys.add(inst_key)
                instantiated.append({
                    "reactants": r_sp,
                    "products": p_sp,
                    "modifiers": mod_sp,
                    "rpm_key": rpm_key,
                    "kinetic_spec": kspec,
                    "transport_provenance": {
                        "template_hash": th,
                        "same_family_excluded": True,
                        "role_mapping": dict(cur),
                        "kinetic_kind": kind,
                    },
                })
                return

            rname = f"R{idx_r}"
            req_sub = bool(role_sub.get(rname, False))
            for sp in ranked_sp:
                if sp in used:
                    continue
                if bool(sp_sub.get(sp, False)) != req_sub:
                    continue
                cur[rname] = sp
                used.add(sp)
                _enum_assignments(idx_r + 1, cur, used)
                used.remove(sp)
                del cur[rname]

        _enum_assignments(0, {}, set())

    return instantiated
