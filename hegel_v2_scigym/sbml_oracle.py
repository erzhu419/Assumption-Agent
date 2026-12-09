"""
Hegel v2 SciGym — Deterministic SBML Oracle, Fixed Perturbation Evaluator & Structural Parser.

Fixes upstream SciGym's `evaluate_smape_noise` bug (upstream compared `pred_traj` against
unperturbed `self.true_traj` instead of perturbed `true_traj`!).
Always verifies exact reaction-matching F1 (with and without modifiers) and held-out
perturbed-truth SMAPE using deterministic `libroadrunner` simulation.
"""

import math
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any

import libsbml
import networkx as nx
import numpy as np
import roadrunner


# Suppress noisy libroadrunner stderr warnings during batch evaluation
roadrunner.Logger.setLevel(roadrunner.Logger.LOG_CRITICAL)


@dataclass(frozen=True)
class SedmlSpec:
    initial_time: float
    output_start_time: float
    output_end_time: float
    number_of_steps: int


def parse_sedml_uniform_timecourse(sedml_xml: str) -> SedmlSpec:
    """Extracts standard SED-ML uniformTimeCourse parameters cleanly."""
    root = ET.fromstring(sedml_xml)
    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag == "uniformTimeCourse":
            t0 = float(elem.attrib.get("initialTime", "0"))
            ts = float(elem.attrib.get("outputStartTime", str(t0)))
            te = float(elem.attrib.get("outputEndTime", "10"))
            steps = int(float(elem.attrib.get("numberOfSteps", elem.attrib.get("numberOfPoints", "100"))))
            steps = max(10, min(steps, 2000))
            if te <= ts:
                te = ts + 10.0
            return SedmlSpec(t0, ts, te, steps)
    return SedmlSpec(0.0, 0.0, 10.0, 100)


def parse_sbml_structure(sbml_xml: str) -> dict[str, Any]:
    """
    Parses an SBML document via libsbml into exact structural components:
      - floating_species: non-boundary, non-constant species
      - pure_reaction_species: floating species NOT modified by AssignmentRule, RateRule, or EventAssignment
      - stoichiometry matrix S on pure_reaction_species (exact float64, shape [|F|, |R|])
      - directed dependency graph G over ALL species (reactants, products, modifiers, ALL kinetic/rule/event <ci> AST symbols!)
      - canonical deterministic reaction signatures (rp_set, rpm_set)
    """
    doc = libsbml.readSBMLFromString(sbml_xml)
    if doc is None or doc.getModel() is None:
        raise ValueError("Invalid SBML XML: failed to parse model")
    model = doc.getModel()

    all_species_ids = []
    boundary_species = set()
    constant_species = set()
    species_comp = {}
    species_has_only_sub = {}
    comp_volumes = {}
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        vol = float(c.getSize()) if c.isSetSize() else 1.0
        comp_volumes[c.getId()] = vol

    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        sid = s.getId()
        all_species_ids.append(sid)
        if s.getBoundaryCondition():
            boundary_species.add(sid)
        if s.getConstant():
            constant_species.add(sid)
        species_comp[sid] = s.getCompartment()
        species_has_only_sub[sid] = bool(s.getHasOnlySubstanceUnits())

    all_species_set = set(all_species_ids)

    # Collect symbols referenced in any ASTNode recursively
    def _collect_ast_names(node) -> set[str]:
        names = set()
        if node is None:
            return names
        if node.getType() == libsbml.AST_NAME:
            nm = node.getName()
            if nm:
                names.add(nm)
        for ch_i in range(node.getNumChildren()):
            names.update(_collect_ast_names(node.getChild(ch_i)))
        return names

    # Parse Rules (AssignmentRule, RateRule, AlgebraicRule) and Events
    rule_modified_species = set()
    has_algebraic_rule = False
    param_deps: dict[str, set[str]] = {}
    rule_species_deps: dict[str, set[str]] = {}
    for i in range(model.getNumRules()):
        rule = model.getRule(i)
        if rule.isAlgebraic():
            has_algebraic_rule = True
            continue
        var = rule.getVariable()
        deps = _collect_ast_names(rule.getMath()) if rule.isSetMath() else set()
        if var in all_species_set:
            rule_modified_species.add(var)
            rule_species_deps.setdefault(var, set()).update(deps)
        else:
            param_deps.setdefault(var, set()).update(deps)

    # Parse InitialAssignments so initial-value coupling (e.g. x_v(0) = f(x_u(0))) is included in G!
    init_assign_deps: dict[str, set[str]] = {}
    for i in range(model.getNumInitialAssignments()):
        ia = model.getInitialAssignment(i)
        var = ia.getSymbol()
        deps = _collect_ast_names(ia.getMath()) if ia.isSetMath() else set()
        if var in all_species_set:
            init_assign_deps.setdefault(var, set()).update(deps)
        else:
            param_deps.setdefault(var, set()).update(deps)

    # Transitive closure of parameter/variable dependencies (handles param1 = f(param2), param2 = g(species_u)!)
    def _expand_to_species(symbols: set[str]) -> set[str]:
        seen = set(symbols)
        stack = list(symbols)
        found_species = set()
        while stack:
            sym = stack.pop()
            if sym in all_species_set:
                found_species.add(sym)
            for nxt in param_deps.get(sym, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        return found_species

    event_modified_species = set()
    event_deps: dict[str, set[str]] = {}
    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        trig_syms = _collect_ast_names(ev.getTrigger().getMath()) if (ev.isSetTrigger() and ev.getTrigger().isSetMath()) else set()
        for j in range(ev.getNumEventAssignments()):
            ea = ev.getEventAssignment(j)
            var = ea.getVariable()
            rhs_syms = _collect_ast_names(ea.getMath()) if ea.isSetMath() else set()
            all_ev_sp = _expand_to_species(trig_syms | rhs_syms)
            if var in all_species_set:
                event_modified_species.add(var)
                event_deps.setdefault(var, set()).update(all_ev_sp)
            else:
                param_deps.setdefault(var, set()).update(trig_syms | rhs_syms)

    # Check if any compartment is non-constant (volume changes via rule/event)
    non_const_comps = set()
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        if not c.getConstant():
            cid = c.getId()
            if cid in param_deps or any(
                model.getRule(r).getVariable() == cid for r in range(model.getNumRules()) if not model.getRule(r).isAlgebraic()
            ):
                non_const_comps.add(cid)

    # Floating species eligible for perturbation and pure-reaction conservation checks
    floating_species = [s for s in all_species_ids if s not in boundary_species and s not in constant_species]
    pure_reaction_species = [
        s for s in floating_species
        if (s not in rule_modified_species)
        and (s not in event_modified_species)
        and (not has_algebraic_rule)
    ]
    pure_idx = {s: idx for idx, s in enumerate(pure_reaction_species)}

    # Build exact stoichiometry matrix S on pure_reaction_species + directed species dependency graph G!
    n_rxns = model.getNumReactions()
    S = np.zeros((len(pure_reaction_species), n_rxns), dtype=np.float64)
    G = nx.DiGraph()
    G.add_nodes_from(all_species_ids)

    # Add rule, initial-assignment, & event dependencies into G
    for tgt, raw_deps in rule_species_deps.items():
        for src in _expand_to_species(raw_deps):
            G.add_edge(src, tgt)
    for tgt, raw_deps in init_assign_deps.items():
        for src in _expand_to_species(raw_deps):
            G.add_edge(src, tgt)
    for tgt, src_set in event_deps.items():
        for src in src_set:
            G.add_edge(src, tgt)

    # Also add compartment-rule coupling if any non-constant compartment depends on a species
    for i in range(model.getNumRules()):
        rule = model.getRule(i)
        if not rule.isAlgebraic() and rule.getVariable() in non_const_comps:
            c_deps = _expand_to_species(_collect_ast_names(rule.getMath()) if rule.isSetMath() else set())
            for sp, comp in species_comp.items():
                if comp == rule.getVariable():
                    for src in c_deps:
                        G.add_edge(src, sp)

    rp_set: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    rpm_set: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = set()
    reactions_info = []

    for r_i in range(n_rxns):
        rxn = model.getReaction(r_i)
        r_reactants = []
        r_products = []
        r_modifiers = []
        affected_species = set()

        for j in range(rxn.getNumReactants()):
            ref = rxn.getReactant(j)
            sp = ref.getSpecies()
            stoich = float(ref.getStoichiometry()) if ref.isSetStoichiometry() else 1.0
            r_reactants.append((sp, stoich))
            affected_species.add(sp)
            if sp in pure_idx:
                S[pure_idx[sp], r_i] -= stoich

        for j in range(rxn.getNumProducts()):
            ref = rxn.getProduct(j)
            sp = ref.getSpecies()
            stoich = float(ref.getStoichiometry()) if ref.isSetStoichiometry() else 1.0
            r_products.append((sp, stoich))
            affected_species.add(sp)
            if sp in pure_idx:
                S[pure_idx[sp], r_i] += stoich

        for j in range(rxn.getNumModifiers()):
            sp = rxn.getModifier(j).getSpecies()
            r_modifiers.append(sp)

        klaw_syms = set()
        if rxn.isSetKineticLaw() and rxn.getKineticLaw().isSetMath():
            klaw_syms = _collect_ast_names(rxn.getKineticLaw().getMath())
        influencer_species = _expand_to_species(
            klaw_syms
            | {sp for sp, _ in r_reactants}
            | set(r_modifiers)
            | ({sp for sp, _ in r_products} if rxn.getReversible() else set())
        )
        for src in influencer_species:
            for tgt in affected_species:
                if tgt not in boundary_species and tgt not in constant_species:
                    G.add_edge(src, tgt)

        r_key = tuple(sorted({sp for sp, _ in r_reactants}))
        p_key = tuple(sorted({sp for sp, _ in r_products}))
        m_key = tuple(sorted(set(r_modifiers)))
        rp_set.add((r_key, p_key))
        rpm_set.add((r_key, p_key, m_key))
        reactions_info.append({
            "id": rxn.getId(),
            "reversible": bool(rxn.getReversible()),
            "reactants": r_reactants,
            "products": r_products,
            "modifiers": r_modifiers,
        })

    return {
        "all_species": all_species_ids,
        "floating_species": floating_species,
        "pure_reaction_species": pure_reaction_species,
        "boundary_species": sorted(boundary_species),
        "constant_species": sorted(constant_species),
        "rule_modified_species": sorted(rule_modified_species),
        "event_modified_species": sorted(event_modified_species),
        "has_algebraic_rule": has_algebraic_rule,
        "num_reactions": n_rxns,
        "num_rules": model.getNumRules(),
        "num_events": model.getNumEvents(),
        "stoichiometry_matrix": S,
        "dependency_graph": G,
        "rp_set": rp_set,
        "rpm_set": rpm_set,
        "reactions": reactions_info,
        "species_comp": species_comp,
        "comp_volumes": comp_volumes,
    }


def simulate_sbml(
    sbml_xml: str,
    sedml: SedmlSpec,
    initial_conc_overrides: dict[str, float] | None = None,
    max_points: int = 201,
    rtol: float = 1e-8,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """
    Runs deterministic `libroadrunner` CVODE ODE simulation and returns BOTH:
      - `time`: np.ndarray [T]
      - `conc`: dict[species_id, np.ndarray [T]]  (species concentrations `[S]`)
      - `amount`: dict[species_id, np.ndarray [T]] (physical species amounts `S`, exact for conservation!)
      - `initial_conc`: dict[species_id, float]
    """
    t0_wall = time.perf_counter()
    rr = roadrunner.RoadRunner(sbml_xml)
    rr.integrator.setValue("relative_tolerance", float(rtol))
    rr.integrator.setValue("absolute_tolerance", float(atol))
    rr.integrator.setValue("maximum_num_steps", 100000)

    floating_ids = list(rr.model.getFloatingSpeciesIds())
    boundary_ids = list(rr.model.getBoundarySpeciesIds())
    all_sids = floating_ids + boundary_ids

    if initial_conc_overrides:
        for sid, val in initial_conc_overrides.items():
            if sid in floating_ids:
                rr.model[f"init([{sid}])"] = float(val)
        rr.reset()

    init_conc = {sid: float(rr.model[f"[{sid}]"]) for sid in all_sids}

    # Select BOTH concentration `[S]` and physical amount `S` for every floating species!
    selections = ["time"] + [f"[{s}]" for s in floating_ids] + list(floating_ids)
    n_pts = min(sedml.number_of_steps + 1, max_points)
    try:
        res = rr.simulate(sedml.output_start_time, sedml.output_end_time, n_pts, selections=selections)
    except Exception:
        # Stiff fallback with slightly relaxed absolute tolerance & larger step cap
        rr.reset()
        rr.integrator.setValue("stiff", True)
        rr.integrator.setValue("relative_tolerance", max(1e-6, float(rtol)))
        rr.integrator.setValue("absolute_tolerance", max(1e-10, float(atol)))
        rr.integrator.setValue("maximum_num_steps", 200000)
        res = rr.simulate(sedml.output_start_time, sedml.output_end_time, n_pts, selections=selections)

    arr = np.asarray(res, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Non-finite values in RoadRunner simulation trajectory")

    time_vec = arr[:, 0]
    n_f = len(floating_ids)
    conc = {sid: arr[:, 1 + i].copy() for i, sid in enumerate(floating_ids)}
    amount = {sid: arr[:, 1 + n_f + i].copy() for i, sid in enumerate(floating_ids)}

    return {
        "time": time_vec,
        "floating_species": floating_ids,
        "conc": conc,
        "amount": amount,
        "initial_conc": init_conc,
        "wall_sec": round(time.perf_counter() - t0_wall, 4),
    }


def estimate_trajectory_numerical_jitter(sbml_xml: str, sedml: SedmlSpec, base_traj: dict[str, Any]) -> dict[str, float]:
    """
    Reproducibility / separatrix stability check (purely black-box observation check, zero truth structure):
    Simulates the SAME unperturbed experiment at tighter tolerance (`rtol=1e-10, atol=1e-14`) and measures
    per-species max deviation `|x_v(1e-8) - x_v(1e-10)|`. Unstable separatrix/bistable trajectories show
    macroscopic jitter (`>> 1e-4`), allowing causal-cone certificates to abstain soundly!
    """
    try:
        tight = simulate_sbml(sbml_xml, sedml, rtol=1e-10, atol=1e-14)
    except Exception:
        return {s: float("inf") for s in base_traj["floating_species"]}
    jitter = {}
    for sid, y0 in base_traj["conc"].items():
        y1 = tight["conc"].get(sid)
        if y1 is None or y1.shape != y0.shape:
            jitter[sid] = float("inf")
        else:
            jitter[sid] = float(np.max(np.abs(y1 - y0)))
    return jitter


def compute_trajectory_smape(true_conc: dict[str, np.ndarray], pred_conc: dict[str, np.ndarray]) -> float:
    """
    Computes exact mean SMAPE across all shared floating species in [0.0, 2.0] (SciGym standard:
    |pred - true| / ((|pred| + |true|) / 2) with 0/0 -> 0).
    Missing true species in pred incur maximal penalty 2.0!
    """
    if not true_conc:
        return 0.0
    smapes = []
    for sid, y_true in true_conc.items():
        if sid not in pred_conc:
            smapes.append(2.0)
            continue
        y_pred = pred_conc[sid]
        if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
            smapes.append(2.0)
            continue
        num = np.abs(y_pred - y_true)
        den = 0.5 * (np.abs(y_pred) + np.abs(y_true))
        ratio = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.where(num > 1e-12, 2.0, 0.0))
        smapes.append(float(np.mean(ratio)))
    return float(np.mean(smapes))


def evaluate_reaction_recovery(true_xml: str, partial_xml: str, pred_xml: str) -> dict[str, Any]:
    """
    Exact SciGym Reaction Matching Score (RMS) on MISSING reactions (`true - partial` vs `pred - partial`),
    both WITH modifiers (`rpm`) and WITHOUT modifiers (`rp`).
    """
    t_info = parse_sbml_structure(true_xml)
    p_info = parse_sbml_structure(partial_xml)
    q_info = parse_sbml_structure(pred_xml)

    def _prf(target: set, predicted: set) -> dict[str, Any]:
        tp = len(target & predicted)
        fp = len(predicted - target)
        fn = len(target - predicted)
        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(target) == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    missing_rpm = t_info["rpm_set"] - p_info["rpm_set"]
    pred_new_rpm = q_info["rpm_set"] - p_info["rpm_set"]
    missing_rp = t_info["rp_set"] - p_info["rp_set"]
    pred_new_rp = q_info["rp_set"] - p_info["rp_set"]

    return {
        "num_missing_rpm": len(missing_rpm),
        "num_missing_rp": len(missing_rp),
        "rms_with_modifiers": _prf(missing_rpm, pred_new_rpm),
        "rms_without_modifiers": _prf(missing_rp, pred_new_rp),
    }


def generate_heldout_perturbations(
    base_init_conc: dict[str, float],
    floating_species: list[str],
    seed: int = 20261209,
    n_perts: int = 5,
) -> list[dict[str, float]]:
    """
    Deterministically generates `n_perts` held-out multi-species initial-concentration perturbations
    (multipliers in [0.5, 1.5], or +0.5 when initial concentration is 0.0) strictly for evaluation!
    """
    rng = np.random.default_rng(seed)
    perts = []
    for _ in range(n_perts):
        ov = {}
        for sid in floating_species:
            v0 = float(base_init_conc.get(sid, 0.0))
            scale = float(rng.uniform(0.5, 1.5))
            if abs(v0) > 1e-12:
                ov[sid] = max(0.0, v0 * scale)
            else:
                ov[sid] = float(rng.uniform(0.1, 1.0))
        perts.append(ov)
    return perts


def evaluate_candidate_sbml(
    true_xml: str,
    partial_xml: str,
    pred_xml: str,
    sedml: SedmlSpec,
    n_heldout_perts: int = 5,
    pert_seed: int = 20261209,
) -> dict[str, Any]:
    """
    Complete, bug-free machine verification of `pred_xml`:
      1. Exact missing-reaction recovery (RMS with & without modifiers),
      2. Baseline observe SMAPE (`true_base` vs `pred_base`),
      3. Held-out perturbation SMAPE (`true_pert_k` vs `pred_pert_k` — FIXED upstream bug!).
    """
    rms = evaluate_reaction_recovery(true_xml, partial_xml, pred_xml)
    true_base = simulate_sbml(true_xml, sedml)
    try:
        pred_base = simulate_sbml(pred_xml, sedml)
        obs_smape = compute_trajectory_smape(true_base["conc"], pred_base["conc"])
        pred_runnable = True
    except Exception as exc:
        return {
            "pred_runnable": False,
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
            **rms,
            "observe_smape": 2.0,
            "heldout_perturb_smape": 2.0,
            "valid_heldout_perts": 0,
        }

    perts = generate_heldout_perturbations(
        true_base["initial_conc"],
        true_base["floating_species"],
        seed=pert_seed,
        n_perts=n_heldout_perts,
    )
    pert_smapes = []
    for ov in perts:
        try:
            t_p = simulate_sbml(true_xml, sedml, initial_conc_overrides=ov)
        except Exception:
            continue
        try:
            p_p = simulate_sbml(pred_xml, sedml, initial_conc_overrides=ov)
            pert_smapes.append(compute_trajectory_smape(t_p["conc"], p_p["conc"]))
        except Exception:
            pert_smapes.append(2.0)

    mean_pert = float(np.mean(pert_smapes)) if pert_smapes else 2.0
    return {
        "pred_runnable": pred_runnable,
        **rms,
        "observe_smape": round(obs_smape, 6),
        "heldout_perturb_smape": round(mean_pert, 6),
        "valid_heldout_perts": len(pert_smapes),
    }
