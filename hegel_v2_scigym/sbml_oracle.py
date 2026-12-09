"""
Hegel v2 SciGym — Deterministic SBML Oracle, Fixed Perturbation Evaluator & Complete Structural Parser.

Fixes upstream SciGym's `evaluate_smape_noise` bug (comparing `pred_traj` against the ACTUAL perturbed
`true_traj`, NOT unperturbed `self.true_traj`), matches upstream SciGym's exact `[0.0, 1.0]` SMAPE scale
and empty-target RMS convention, handles SED-ML `initialTime < outputStartTime` advancement, and builds
a complete order-independent SBML symbol dependency graph for 0%-false-veto soundness!
"""

from fractions import Fraction
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Callable

import libsbml
import networkx as nx
import numpy as np
import roadrunner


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


def _validate_sbml_doc(doc: libsbml.SBMLDocument) -> None:
    """Rejects malformed or schema/structurally invalid SBML documents while permitting harmless unit/SBO warnings."""
    if doc is None or doc.getModel() is None:
        raise ValueError("Invalid SBML XML: failed to parse model")
    if (
        doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) > 0
        or doc.getNumErrors(libsbml.LIBSBML_SEV_FATAL) > 0
    ):
        err = doc.getError(0).getMessage().strip() if doc.getNumErrors() > 0 else "parse error"
        raise ValueError(f"Invalid SBML XML parse error: {err[:160]}")
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_UNITS_CONSISTENCY, False)
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_MODELING_PRACTICE, False)
    doc.setConsistencyChecks(libsbml.LIBSBML_CAT_SBO_CONSISTENCY, False)
    doc.checkConsistency()
    n_err = doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) + doc.getNumErrors(libsbml.LIBSBML_SEV_FATAL)
    if n_err > 0:
        for i in range(doc.getNumErrors()):
            e = doc.getError(i)
            if e.getSeverity() >= libsbml.LIBSBML_SEV_ERROR:
                raise ValueError(f"Invalid SBML document (err {e.getErrorId()}): {e.getMessage().strip()[:160]}")
        raise ValueError("Invalid SBML document")


def parse_sbml_structure(sbml_xml: str) -> dict[str, Any]:
    """
    Parses and validates an SBML document via libsbml into exact, sound structural components:
      - floating_species: non-boundary, non-constant species
      - pure_reaction_species: floating species governed purely by static reaction stoichiometry
        (excludes boundary, constant, rule/event targets, AlgebraicRule models, species/model
        conversionFactor, L2 StoichiometryMath, and rule/event/IA/non-constant SpeciesReference stoichiometry!)
      - stoichiometry_exact: EXACT rational (`fractions.Fraction`) matrix on pure_reaction_species
        (honors SBML Level 1 stoichiometric denominators and eliminates float64 accumulation rounding!)
      - stoichiometry_matrix: float64 view of `stoichiometry_exact` (shape [|F|, |R|])
      - complete order-independent directed species dependency graph G via unified symbol graph `sym_G`
        (covers rules, InitialAssignments, Events incl. delay/priority, Reactions incl. reaction-ID
        references in kinetic laws, compartment-size couplings, and conversionFactor couplings!)
      - nondeterministic_event_species: species potentially affected by SBML §4.12.3 random tie-breaking
        when `num_events >= 2`
      - canonical deterministic reaction signatures (`rp_set`, `rpm_set`)
    """
    doc = libsbml.readSBMLFromString(sbml_xml)
    _validate_sbml_doc(doc)
    model = doc.getModel()
    sbml_level = int(doc.getLevel())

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

    model_has_conv_factor = bool(model.isSetConversionFactor())
    model_conv_factor = model.getConversionFactor() if model_has_conv_factor else ""
    all_species_ids = []
    boundary_species = set()
    constant_species = set()
    conv_factor_species = set()
    species_conv_factor = {}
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
        if s.isSetConversionFactor():
            conv_factor_species.add(sid)
            species_conv_factor[sid] = s.getConversionFactor()
        elif model_has_conv_factor:
            conv_factor_species.add(sid)
            species_conv_factor[sid] = model_conv_factor
        species_comp[sid] = s.getCompartment()
        species_has_only_sub[sid] = bool(s.getHasOnlySubstanceUnits())

    all_species_set = set(all_species_ids)

    # 1. Build UNIFIED, ORDER-INDEPENDENT symbol dependency graph `sym_G` across ALL SBML IDs!
    sym_G = nx.DiGraph()
    sym_G.add_nodes_from(all_species_ids)

    rule_modified_vars = set()
    init_assign_modified_vars = set()
    event_modified_vars = set()
    has_algebraic_rule = False

    for i in range(model.getNumRules()):
        rule = model.getRule(i)
        if rule.isAlgebraic():
            has_algebraic_rule = True
            continue
        var = rule.getVariable()
        rule_modified_vars.add(var)
        deps = _collect_ast_names(rule.getMath()) if rule.isSetMath() else set()
        for src in deps:
            sym_G.add_edge(src, var)

    for i in range(model.getNumInitialAssignments()):
        ia = model.getInitialAssignment(i)
        var = ia.getSymbol()
        init_assign_modified_vars.add(var)
        deps = _collect_ast_names(ia.getMath()) if ia.isSetMath() else set()
        for src in deps:
            sym_G.add_edge(src, var)

    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        ev_ctrl_syms = set()
        if ev.isSetTrigger() and ev.getTrigger().isSetMath():
            ev_ctrl_syms |= _collect_ast_names(ev.getTrigger().getMath())
        if ev.isSetDelay() and ev.getDelay().isSetMath():
            ev_ctrl_syms |= _collect_ast_names(ev.getDelay().getMath())
        if ev.isSetPriority() and ev.getPriority().isSetMath():
            ev_ctrl_syms |= _collect_ast_names(ev.getPriority().getMath())
        for j in range(ev.getNumEventAssignments()):
            ea = ev.getEventAssignment(j)
            var = ea.getVariable()
            event_modified_vars.add(var)
            rhs_syms = _collect_ast_names(ea.getMath()) if ea.isSetMath() else set()
            for src in (ev_ctrl_syms | rhs_syms):
                sym_G.add_edge(src, var)

    # Compartment-mediated concentration coupling & conversionFactor coupling:
    dynamic_or_assigned_vars = rule_modified_vars | init_assign_modified_vars | event_modified_vars
    for sp, cid in species_comp.items():
        if cid in dynamic_or_assigned_vars:
            sym_G.add_edge(cid, sp)
    for sp, cf_id in species_conv_factor.items():
        if cf_id:
            sym_G.add_edge(cf_id, sp)

    # Scan reactions for non-static stoichiometry (L2 StoichiometryMath, dynamic/IA/rule/event SpeciesReference IDs)
    non_static_stoich_species = set()
    n_rxns = model.getNumReactions()
    rp_set: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
    rpm_set: set[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]] = set()
    reactions_info = []

    def _ref_has_nonstatic_stoich(ref) -> bool:
        if ref.isSetStoichiometryMath():
            return True
        ref_id = ref.getId()
        if ref_id and (ref_id in dynamic_or_assigned_vars):
            return True
        if sbml_level >= 3 and ref.isSetConstant() and (not ref.getConstant()):
            return True
        if not ref.isSetStoichiometry():
            # In SBML L3, unset stoichiometry can be assigned by InitialAssignment/Rule; treat as non-static if L3!
            if sbml_level >= 3:
                return True
        return False

    def _exact_ref_stoich(ref) -> Fraction | None:
        """Returns exact rational stoichiometry (honoring SBML Level 1 denominator!), or None if invalid."""
        num = Fraction(str(float(ref.getStoichiometry()))) if ref.isSetStoichiometry() else Fraction(1)
        if sbml_level == 1:
            denom = int(ref.getDenominator())
            if denom <= 0:
                return None
            return num / Fraction(denom)
        return num

    for r_i in range(n_rxns):
        rxn = model.getReaction(r_i)
        rid = rxn.getId() or f"__rxn_{r_i}"
        r_reactants: list[tuple[str, Fraction]] = []
        r_products: list[tuple[str, Fraction]] = []
        r_modifiers = []
        affected_species = set()
        rxn_stoich_syms = set()

        for j in range(rxn.getNumReactants()):
            ref = rxn.getReactant(j)
            sp = ref.getSpecies()
            stoich_q = _exact_ref_stoich(ref)
            if stoich_q is None:
                non_static_stoich_species.add(sp)
                stoich_q = Fraction(1)
            r_reactants.append((sp, stoich_q))
            affected_species.add(sp)
            if _ref_has_nonstatic_stoich(ref):
                non_static_stoich_species.add(sp)
            if ref.isSetStoichiometryMath() and ref.getStoichiometryMath().isSetMath():
                rxn_stoich_syms |= _collect_ast_names(ref.getStoichiometryMath().getMath())
            if ref.getId():
                rxn_stoich_syms.add(ref.getId())

        for j in range(rxn.getNumProducts()):
            ref = rxn.getProduct(j)
            sp = ref.getSpecies()
            stoich_q = _exact_ref_stoich(ref)
            if stoich_q is None:
                non_static_stoich_species.add(sp)
                stoich_q = Fraction(1)
            r_products.append((sp, stoich_q))
            affected_species.add(sp)
            if _ref_has_nonstatic_stoich(ref):
                non_static_stoich_species.add(sp)
            if ref.isSetStoichiometryMath() and ref.getStoichiometryMath().isSetMath():
                rxn_stoich_syms |= _collect_ast_names(ref.getStoichiometryMath().getMath())
            if ref.getId():
                rxn_stoich_syms.add(ref.getId())

        for j in range(rxn.getNumModifiers()):
            sp = rxn.getModifier(j).getSpecies()
            r_modifiers.append(sp)

        klaw_syms = set()
        if rxn.isSetKineticLaw() and rxn.getKineticLaw().isSetMath():
            klaw_syms = _collect_ast_names(rxn.getKineticLaw().getMath())

        # Route dependencies THROUGH reaction node `rid` so another kinetic law reading `rid` gets full transitive edges!
        rxn_inputs = (
            klaw_syms
            | rxn_stoich_syms
            | {sp for sp, _ in r_reactants}
            | set(r_modifiers)
            | ({sp for sp, _ in r_products} if rxn.getReversible() else set())
        )
        for src in rxn_inputs:
            sym_G.add_edge(src, rid)
        for tgt in affected_species:
            if tgt not in boundary_species and tgt not in constant_species:
                sym_G.add_edge(rid, tgt)

        r_key = tuple(sorted({sp for sp, _ in r_reactants}))
        p_key = tuple(sorted({sp for sp, _ in r_products}))
        m_key = tuple(sorted(set(r_modifiers)))
        rp_set.add((r_key, p_key))
        rpm_set.add((r_key, p_key, m_key))
        reactions_info.append({
            "id": rid,
            "reversible": bool(rxn.getReversible()),
            "reactants": r_reactants,
            "products": r_products,
            "modifiers": r_modifiers,
        })

        # Universal float64 summation exactness guard for multi-reference species inside one reaction:
        # In IEEE-754 float64, a multi-term sum is guaranteed exact & invariant to C++/LLVM compiler
        # summation order ONLY if (a) it is a 2-term exact opposite pair `{x, -x}`, OR (b) every term
        # is an exact integer with total magnitude <= 10^12 (< 2^53). Any other multi-term combination
        # (e.g. `(2^-53, 2^-53, 1)` vs `(1, 2^-53, 2^-53)`) can lose precision in RoadRunner -> exclude!
        per_sp_terms: dict[str, list[Fraction]] = {}
        for sp, stoich_q in r_reactants:
            per_sp_terms.setdefault(sp, []).append(-stoich_q)
        for sp, stoich_q in r_products:
            per_sp_terms.setdefault(sp, []).append(stoich_q)
        for sp, terms in per_sp_terms.items():
            if len(terms) > 1:
                is_exact_opp_pair = (len(terms) == 2 and (terms[0] + terms[1] == 0))
                is_safe_int_sum = (
                    all(t.denominator == 1 for t in terms)
                    and sum((abs(t) for t in terms), Fraction(0)) <= 10**12
                )
                if not (is_exact_opp_pair or is_safe_int_sum):
                    non_static_stoich_species.add(sp)

    # Project exact transitive reachability of `sym_G` onto species-level `dependency_graph` G!
    G = nx.DiGraph()
    G.add_nodes_from(all_species_ids)
    for src in all_species_ids:
        if src in sym_G:
            for dst in nx.descendants(sym_G, src):
                if dst in all_species_set and dst != src:
                    G.add_edge(src, dst)

    # SBML L3 Core §4.12.3: When >= 2 events exist, simultaneous equal-priority events execute in random order.
    # Mark all event-modified variables and their downstream species in `sym_G` as potentially nondeterministic!
    nondet_event_species: set[str] = set()
    if model.getNumEvents() >= 2:
        for ev_var in event_modified_vars:
            if ev_var in all_species_set:
                nondet_event_species.add(ev_var)
            if ev_var in sym_G:
                for dst in nx.descendants(sym_G, ev_var):
                    if dst in all_species_set:
                        nondet_event_species.add(dst)

    rule_modified_species = rule_modified_vars & all_species_set
    event_modified_species = event_modified_vars & all_species_set
    floating_species = [s for s in all_species_ids if s not in boundary_species and s not in constant_species]
    pure_reaction_species = [
        s for s in floating_species
        if (s not in rule_modified_species)
        and (s not in event_modified_species)
        and (s not in conv_factor_species)
        and (s not in non_static_stoich_species)
        and (not has_algebraic_rule)
    ]
    pure_idx = {s: idx for idx, s in enumerate(pure_reaction_species)}

    # Build EXACT rational stoichiometry matrix `S_exact` directly in `Fraction` (zero float64 cancellation!)
    S_exact: list[list[Fraction]] = [[Fraction(0) for _ in range(n_rxns)] for _ in range(len(pure_reaction_species))]
    for r_i, rinfo in enumerate(reactions_info):
        for sp, stoich_q in rinfo["reactants"]:
            if sp in pure_idx:
                S_exact[pure_idx[sp]][r_i] -= stoich_q
        for sp, stoich_q in rinfo["products"]:
            if sp in pure_idx:
                S_exact[pure_idx[sp]][r_i] += stoich_q
    S = np.asarray([[float(v) for v in row] for row in S_exact], dtype=np.float64).reshape((len(pure_reaction_species), n_rxns))

    return {
        "all_species": all_species_ids,
        "floating_species": floating_species,
        "pure_reaction_species": pure_reaction_species,
        "boundary_species": sorted(boundary_species),
        "constant_species": sorted(constant_species),
        "rule_modified_species": sorted(rule_modified_species),
        "event_modified_species": sorted(event_modified_species),
        "nondeterministic_event_species": sorted(nondet_event_species),
        "conv_factor_species": sorted(conv_factor_species),
        "non_static_stoich_species": sorted(non_static_stoich_species),
        "has_algebraic_rule": has_algebraic_rule,
        "num_reactions": n_rxns,
        "num_rules": model.getNumRules(),
        "num_events": model.getNumEvents(),
        "stoichiometry_exact": S_exact,
        "stoichiometry_matrix": S,
        "dependency_graph": G,
        "symbol_dependency_graph": sym_G,
        "rp_set": rp_set,
        "rpm_set": rpm_set,
        "reactions": reactions_info,
        "species_comp": species_comp,
        "species_has_only_sub": species_has_only_sub,
        "comp_volumes": comp_volumes,
    }


def _extract_event_time_breakpoints(
    sbml_xml: str,
    t_min: float,
    t_max: float,
    rr: roadrunner.RoadRunner | None = None,
) -> list[float]:
    """
    Extracts any constant numeric or post-initialization parameter time thresholds inside SBML event
    triggers strictly in `(t_min, t_max)`. When `rr` is supplied, reads evaluated post-InitialAssignment
    parameter values directly from `rr.model` rather than pre-initialization XML defaults!
    """
    doc = libsbml.readSBMLFromString(sbml_xml)
    if doc is None or doc.getModel() is None:
        return []
    model = doc.getModel()
    if model.getNumEvents() == 0:
        return []
    dynamic_vars: set[str] = set()
    for i in range(model.getNumRules()):
        r = model.getRule(i)
        if not r.isAlgebraic() and r.getVariable():
            dynamic_vars.add(r.getVariable())
    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        for j in range(ev.getNumEventAssignments()):
            v = ev.getEventAssignment(j).getVariable()
            if v:
                dynamic_vars.add(v)

    param_vals: dict[str, float] = {}
    for i in range(model.getNumParameters()):
        p = model.getParameter(i)
        pid = p.getId()
        if not pid or pid in dynamic_vars:
            continue
        if rr is not None:
            try:
                val = float(rr.model[pid])
                if math.isfinite(val):
                    param_vals[pid] = val
                    continue
            except Exception:
                pass
        if p.isSetValue():
            param_vals[pid] = float(p.getValue())
    pts: set[float] = set()

    def _node_const_val(node) -> float | None:
        if node.isNumber():
            return float(node.getReal() if node.isReal() else node.getInteger())
        if node.getType() == libsbml.AST_NAME and node.getName() in param_vals:
            return param_vals[node.getName()]
        return None

    def _walk(node) -> None:
        if node is None:
            return
        if node.getNumChildren() == 2:
            c0, c1 = node.getChild(0), node.getChild(1)
            if c0.getType() == libsbml.AST_NAME_TIME:
                v = _node_const_val(c1)
                if v is not None and t_min < v < t_max:
                    pts.add(v)
            elif c1.getType() == libsbml.AST_NAME_TIME:
                v = _node_const_val(c0)
                if v is not None and t_min < v < t_max:
                    pts.add(v)
        for ch_i in range(node.getNumChildren()):
            _walk(node.getChild(ch_i))

    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        if ev.isSetTrigger() and ev.getTrigger().isSetMath():
            _walk(ev.getTrigger().getMath())
    return sorted(pts)


def build_windowed_sim_times(
    sbml_xml: str,
    sedml: SedmlSpec,
    n_pts: int,
    rr: roadrunner.RoadRunner | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Constructs ONE continuous simulation time grid `(full_times, out_indices)` whenever either
    `output_start_time > initial_time` OR the model has explicit event trigger time breakpoints
    anywhere inside `(initial_time, output_end_time)`. Preserves exact uniform output step `dt`
    during warm-up even on non-integral intervals, NEVER fuzzy-drops explicit event breakpoints
    (deduplicating event breakpoints by exact float64 equality via `np.unique`), and returns exact
    indices for the requested `n_pts` output grid `[output_start_time, output_end_time]`.
    """
    ev_pts = _extract_event_time_breakpoints(sbml_xml, sedml.initial_time, sedml.output_end_time, rr=rr)
    if sedml.output_start_time <= sedml.initial_time and not ev_pts:
        return None

    out_times = np.linspace(sedml.output_start_time, sedml.output_end_time, n_pts, dtype=np.float64)
    tol_pre = 1e-12 * max(1.0, abs(sedml.output_end_time), abs(sedml.initial_time))
    pre_pts: list[float] = []

    if sedml.output_start_time > sedml.initial_time:
        dt = (sedml.output_end_time - sedml.output_start_time) / max(1, n_pts - 1)
        span = sedml.output_start_time - sedml.initial_time
        if dt > 0.0 and span / dt <= 2000.0:
            k = 0
            while True:
                tk = sedml.initial_time + k * dt
                if tk >= sedml.output_start_time - tol_pre:
                    break
                pre_pts.append(float(tk))
                k += 1
        else:
            pre_pts.extend(np.linspace(sedml.initial_time, sedml.output_start_time, 2001, dtype=np.float64)[:-1].tolist())

    # Exact float64 union of out_times, pre_pts, and ALL explicit ev_pts (never fuzzy-drop ev_pts!)
    parts = [out_times]
    if pre_pts:
        parts.append(np.asarray(pre_pts, dtype=np.float64))
    if ev_pts:
        parts.append(np.asarray(ev_pts, dtype=np.float64))
    full_times = np.unique(np.concatenate(parts))
    if full_times.size == out_times.size and np.array_equal(full_times, out_times):
        return None
    out_indices = np.searchsorted(full_times, out_times)
    return full_times, out_indices


def simulate_sbml(
    sbml_xml: str,
    sedml: SedmlSpec,
    initial_conc_overrides: dict[str, float] | None = None,
    max_points: int = 201,
    rtol: float = 1e-8,
    atol: float = 1e-12,
    allow_stiff_fallback: bool = True,
    attempts_out: list[int] | None = None,
    pre_attempt_cb: Callable[[int], bool] | None = None,
) -> dict[str, Any]:
    """
    Runs deterministic `libroadrunner` CVODE ODE simulation honoring SED-ML `initialTime`,
    `outputStartTime`, and `outputEndTime`, and returning BOTH species concentrations `[S]`
    and physical species amounts `S`!
    - If `pre_attempt_cb` is provided, calls `pre_attempt_cb(1)` BEFORE attempt 1 and `pre_attempt_cb(2)`
      BEFORE attempt 2; if `pre_attempt_cb(2)` returns `False`, skips stiff fallback and re-raises attempt 1's error!
    - If `attempts_out` is provided, appends `1` BEFORE each integration attempt.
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
    selections = ["time"] + [f"[{s}]" for s in floating_ids] + list(floating_ids)
    n_pts = min(sedml.number_of_steps + 1, max_points)

    win_grid = build_windowed_sim_times(sbml_xml, sedml, n_pts, rr=rr)

    def _run_window() -> np.ndarray:
        if win_grid is not None:
            full_times, out_indices = win_grid
            arr_full = np.asarray(rr.simulate(times=full_times, selections=selections), dtype=np.float64)
            return arr_full[out_indices]
        return np.asarray(
            rr.simulate(sedml.output_start_time, sedml.output_end_time, n_pts, selections=selections),
            dtype=np.float64,
        )

    used_stiff_fallback = False
    if pre_attempt_cb is not None and not pre_attempt_cb(1):
        raise RuntimeError("Simulation attempt 1 not admitted by pre_attempt_cb")
    try:
        if attempts_out is not None:
            attempts_out.append(1)
        arr = _run_window()
    except Exception:
        if not allow_stiff_fallback:
            raise
        if pre_attempt_cb is not None and not pre_attempt_cb(2):
            raise
        used_stiff_fallback = True
        rr.resetToOrigin()
        if initial_conc_overrides:
            for sid, val in initial_conc_overrides.items():
                if sid in floating_ids:
                    rr.model[f"init([{sid}])"] = float(val)
            rr.reset()
        rr.integrator.setValue("stiff", True)
        rr.integrator.setValue("relative_tolerance", max(1e-6, float(rtol)))
        rr.integrator.setValue("absolute_tolerance", max(1e-10, float(atol)))
        rr.integrator.setValue("maximum_num_steps", 200000)
        if attempts_out is not None:
            attempts_out.append(1)
        arr = _run_window()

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
        "used_stiff_fallback": used_stiff_fallback,
        "sim_attempts": 2 if used_stiff_fallback else 1,
        "wall_sec": round(time.perf_counter() - t0_wall, 4),
    }


def estimate_trajectory_numerical_jitter(
    sbml_xml: str,
    sedml: SedmlSpec,
    ref_traj: dict[str, Any],
    initial_conc_overrides: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Black-box dual-tolerance numerical stability check (with `allow_stiff_fallback=False` so tight
    tolerance never silently degrades to looser settings!). Returns `inf` for any species if tight
    integration fails, causing causal-cone certificates to abstain safely.
    """
    try:
        tight = simulate_sbml(
            sbml_xml,
            sedml,
            initial_conc_overrides=initial_conc_overrides,
            rtol=1e-10,
            atol=1e-14,
            allow_stiff_fallback=False,
        )
    except Exception:
        return {s: float("inf") for s in ref_traj["floating_species"]}
    jitter = {}
    for sid, y0 in ref_traj["conc"].items():
        y1 = tight["conc"].get(sid)
        if y1 is None or y1.shape != y0.shape:
            jitter[sid] = float("inf")
        else:
            jitter[sid] = float(np.max(np.abs(y1 - y0)))
    return jitter


def compute_trajectory_smape(true_conc: dict[str, np.ndarray], pred_conc: dict[str, np.ndarray]) -> float:
    """
    Computes exact SciGym-scale SMAPE in `[0.0, 1.0]` (matching upstream `scigym/eval/utils.py:464-498`):
        mean( |pred - true| / (|pred| + |true|) )   with exact `0 / 0 -> 0.0`.
    Missing or non-finite species incur maximal penalty `1.0`.
    """
    if not true_conc:
        return 0.0
    smapes = []
    for sid, y_true in true_conc.items():
        if sid not in pred_conc:
            smapes.append(1.0)
            continue
        y_pred = pred_conc[sid]
        if y_pred.shape != y_true.shape or not np.all(np.isfinite(y_pred)):
            smapes.append(1.0)
            continue
        # Overflow- and underflow-safe scaling by m = max(|p|, |t|) into [-1, 1]
        m = np.maximum(np.abs(y_pred), np.abs(y_true))
        safe_m = np.where(m > 0.0, m, 1.0)
        p_s = y_pred / safe_m
        t_s = y_true / safe_m
        den = np.abs(p_s) + np.abs(t_s)
        ratio = np.where(m > 0.0, np.abs(p_s - t_s) / np.where(m > 0.0, den, 1.0), 0.0)
        smapes.append(float(np.mean(ratio)))
    return float(np.mean(smapes))


def evaluate_reaction_recovery(true_xml: str, partial_xml: str, pred_xml: str) -> dict[str, Any]:
    """
    Exact SciGym Reaction Matching Score (RMS) on MISSING reactions (`true - partial` vs `pred - partial`),
    both WITH modifiers (`rpm`) and WITHOUT modifiers (`rp`), matching upstream SciGym's 0.0 empty-target
    convention cleanly.
    """
    t_info = parse_sbml_structure(true_xml)
    p_info = parse_sbml_structure(partial_xml)
    q_info = parse_sbml_structure(pred_xml)

    def _prf(target: set, predicted: set) -> dict[str, Any]:
        tp = len(target & predicted)
        fp = len(predicted - target)
        fn = len(target - predicted)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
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
    """Deterministically generates `n_perts` held-out multi-species initial-concentration perturbations."""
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
    Complete, guarded, bug-free machine verification of `pred_xml` (on exact SciGym `[0.0, 1.0]` SMAPE scale):
      1. Exact missing-reaction recovery (RMS with & without modifiers),
      2. Baseline observe SMAPE (`true_base` vs `pred_base`),
      3. Held-out perturbation SMAPE (`true_pert_k` vs `pred_pert_k`).
    Unparseable or unrunnable predictions cleanly return `pred_runnable=False` and max SMAPE `1.0`.
    """
    empty_prf = {"tp": 0, "fp": 0, "fn": 0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    try:
        rms = evaluate_reaction_recovery(true_xml, partial_xml, pred_xml)
    except Exception as exc:
        t_info = parse_sbml_structure(true_xml)
        p_info = parse_sbml_structure(partial_xml)
        n_m_rpm = len(t_info["rpm_set"] - p_info["rpm_set"])
        n_m_rp = len(t_info["rp_set"] - p_info["rp_set"])
        return {
            "pred_runnable": False,
            "error": f"SBMLParseError({type(exc).__name__}): {str(exc)[:120]}",
            "num_missing_rpm": n_m_rpm,
            "num_missing_rp": n_m_rp,
            "rms_with_modifiers": {**empty_prf, "fn": n_m_rpm},
            "rms_without_modifiers": {**empty_prf, "fn": n_m_rp},
            "observe_smape": 1.0,
            "heldout_perturb_smape": 1.0,
            "valid_heldout_perts": 0,
        }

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
            "observe_smape": 1.0,
            "heldout_perturb_smape": 1.0,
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
            pert_smapes.append(1.0)

    mean_pert = float(np.mean(pert_smapes)) if pert_smapes else 1.0
    return {
        "pred_runnable": pred_runnable,
        **rms,
        "observe_smape": round(obs_smape, 6),
        "heldout_perturb_smape": round(mean_pert, 6),
        "valid_heldout_perts": len(pert_smapes),
    }
