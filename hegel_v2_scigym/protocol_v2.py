"""
Hegel v2 SciGym — Stage 0.5 Hardened Protocol v2:
  1. Public-Only Observation Access (`reconstruct_public_amounts` — never leaks hidden dynamic volumes!)
  2. Consistent Symbol Scrubbing & Renaming (`scrub_and_relabel_sbml` for invariance verification)
  3. Source-Only Public Family Grouping & Frozen Stratified `6/2/2` Two-Fold Pilot Split (zero truth leakage!)
  4. Legal Action Menu (`{0.5*x0, 1.5*x0}` or `{0.5, 1.0}`, condition-ID keyed `(species, dose)`)
  5. Budgeted Fail-Closed `ExperimentBroker` (`4096` support evals / `128` compiled / `2048` sims / `180s` / `B_pert=2`)
  6. Anti-Gaming Candidate Validator (scaffold preservation, no inert reactions, no unused modifiers, no cheat rules/events)
  7. Fresh Private 8-Intervention Hidden Panel & Strict Single-Submission Scorer (`F1=0, SMAPE=1` on failure)
"""

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
import time
from typing import Any

import libsbml
import numpy as np

from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    _validate_sbml_doc,
    compute_trajectory_smape,
    estimate_trajectory_numerical_jitter,
    evaluate_reaction_recovery,
    parse_sbml_structure,
    parse_sedml_uniform_timecourse,
    simulate_sbml,
)

# Separate domain salts so Stage 0.5 admission screen and later paired evaluation NEVER share hidden draws!
STAGE05_ADMISSION_PANEL_SALT = "hegel_v2_scigym_stage05_admission_panel_v1"
PAIRED_EVAL_PANEL_SALT = "hegel_v2_scigym_paired_eval_panel_v1"
PILOT_ASSIGNMENT_SALT = "hegel_v2_scigym_pilot_6_2_2_split_v1"


# ---------------------------------------------------------------------------
# 1. Public-Only Amount Reconstruction (Never leaks hidden dynamic volumes!)
# ---------------------------------------------------------------------------

def reconstruct_public_amounts(
    partial_xml: str,
    conc_map: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], list[str]]:
    """
    Reconstructs physical species amounts `n_i(t)` STRICTLY from observed concentrations `[S_i](t)`
    and PUBLIC static scaffold information in `partial_xml`:
      - If `hasOnlySubstanceUnits=True`, `n_i(t)` is observed directly in substance units (or via `conc_map[sid]`
        when the compartment has known constant size `V_c`: RoadRunner `[S]` returns `amount / V_c`, so `amount = [S] * V_c`).
      - If the species' compartment in `partial_xml` is constant, has a finite positive `size`, and is NOT
        targeted by any Rule, InitialAssignment, or Event in `partial_xml`, returns `conc_map[sid] * V_c`.
      - Otherwise OMITS that species from `amounts` and lists it in `abstained_species` so conservation
        certificates abstain cleanly instead of leaking hidden dynamic compartment volumes!
    """
    doc = libsbml.readSBMLFromString(partial_xml)
    _validate_sbml_doc(doc)
    model = doc.getModel()

    dynamic_or_ia_vars: set[str] = set()
    for i in range(model.getNumRules()):
        r = model.getRule(i)
        if not r.isAlgebraic() and r.getVariable():
            dynamic_or_ia_vars.add(r.getVariable())
    for i in range(model.getNumInitialAssignments()):
        sym = model.getInitialAssignment(i).getSymbol()
        if sym:
            dynamic_or_ia_vars.add(sym)
    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        for j in range(ev.getNumEventAssignments()):
            v = ev.getEventAssignment(j).getVariable()
            if v:
                dynamic_or_ia_vars.add(v)

    static_comp_sizes: dict[str, float] = {}
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        cid = c.getId()
        if c.getConstant() and c.isSetSize() and (cid not in dynamic_or_ia_vars):
            sz = float(c.getSize())
            if math.isfinite(sz) and sz > 0.0:
                static_comp_sizes[cid] = sz

    amounts: dict[str, np.ndarray] = {}
    abstained: list[str] = []
    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        sid = s.getId()
        if sid not in conc_map:
            continue
        cid = s.getCompartment()
        if cid in static_comp_sizes:
            amounts[sid] = np.asarray(conc_map[sid], dtype=np.float64) * static_comp_sizes[cid]
        else:
            abstained.append(sid)
    return amounts, sorted(abstained)


# ---------------------------------------------------------------------------
# 2. Consistent Symbol Scrubbing & Renaming (Invariance & De-Identification)
# ---------------------------------------------------------------------------

def scrub_and_relabel_sbml(sbml_xml: str, salt: str) -> tuple[str, dict[str, str]]:
    """
    Scrubs model/species/compartment/parameter names, notes, and annotations, and consistently renames
    all species, compartment, parameter, and reaction IDs deterministically using `salt`.
    Returns `(relabeled_xml, old_to_new_map)`.
    """
    doc = libsbml.readSBMLFromString(sbml_xml)
    _validate_sbml_doc(doc)
    model = doc.getModel()
    doc.unsetNotes()
    doc.unsetAnnotation()
    model.unsetNotes()
    model.unsetAnnotation()
    model.unsetName()
    model.setId("m_scrub")

    old_to_new: dict[str, str] = {}

    def _hash_id(prefix: str, old_id: str) -> str:
        h = hashlib.sha256(f"{salt}|{prefix}|{old_id}".encode("utf-8")).hexdigest()[:8]
        return f"{prefix}_{h}"

    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        old = c.getId()
        new = _hash_id("c", old)
        old_to_new[old] = new
        c.unsetName()
        c.unsetNotes()
        c.unsetAnnotation()
        c.setId(new)
    # Second pass for SBML L2 compartment `outside` references!
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        if c.isSetOutside() and c.getOutside() in old_to_new:
            c.setOutside(old_to_new[c.getOutside()])

    for i in range(model.getNumParameters()):
        p = model.getParameter(i)
        old = p.getId()
        new = _hash_id("p", old)
        old_to_new[old] = new
        p.unsetName()
        p.unsetNotes()
        p.unsetAnnotation()
        p.setId(new)
    if model.isSetConversionFactor() and model.getConversionFactor() in old_to_new:
        model.setConversionFactor(old_to_new[model.getConversionFactor()])

    for i in range(model.getNumSpecies()):
        s = model.getSpecies(i)
        old = s.getId()
        new = _hash_id("s", old)
        old_to_new[old] = new
        s.unsetName()
        s.unsetNotes()
        s.unsetAnnotation()
        s.setId(new)
        if s.getCompartment() in old_to_new:
            s.setCompartment(old_to_new[s.getCompartment()])
        if s.isSetConversionFactor() and s.getConversionFactor() in old_to_new:
            s.setConversionFactor(old_to_new[s.getConversionFactor()])

    def _rename_ast(node) -> None:
        if node is None:
            return
        if node.getType() == libsbml.AST_NAME and node.getName() in old_to_new:
            node.setName(old_to_new[node.getName()])
        for ch_i in range(node.getNumChildren()):
            _rename_ast(node.getChild(ch_i))

    for i in range(model.getNumReactions()):
        r = model.getReaction(i)
        old = r.getId()
        if old:
            new = _hash_id("r", old)
            old_to_new[old] = new
            r.setId(new)
        r.unsetName()
        r.unsetNotes()
        r.unsetAnnotation()
        for j in range(r.getNumReactants()):
            sr = r.getReactant(j)
            if sr.getSpecies() in old_to_new:
                sr.setSpecies(old_to_new[sr.getSpecies()])
        for j in range(r.getNumProducts()):
            sr = r.getProduct(j)
            if sr.getSpecies() in old_to_new:
                sr.setSpecies(old_to_new[sr.getSpecies()])
        for j in range(r.getNumModifiers()):
            mr = r.getModifier(j)
            if mr.getSpecies() in old_to_new:
                mr.setSpecies(old_to_new[mr.getSpecies()])
        if r.isSetKineticLaw() and r.getKineticLaw().isSetMath():
            math_copy = r.getKineticLaw().getMath().deepCopy()
            _rename_ast(math_copy)
            r.getKineticLaw().setMath(math_copy)

    for i in range(model.getNumRules()):
        ru = model.getRule(i)
        if not ru.isAlgebraic() and ru.getVariable() in old_to_new:
            ru.setVariable(old_to_new[ru.getVariable()])
        if ru.isSetMath():
            mc = ru.getMath().deepCopy()
            _rename_ast(mc)
            ru.setMath(mc)

    for i in range(model.getNumInitialAssignments()):
        ia = model.getInitialAssignment(i)
        if ia.getSymbol() in old_to_new:
            ia.setSymbol(old_to_new[ia.getSymbol()])
        if ia.isSetMath():
            mc = ia.getMath().deepCopy()
            _rename_ast(mc)
            ia.setMath(mc)

    for i in range(model.getNumEvents()):
        ev = model.getEvent(i)
        if ev.isSetTrigger() and ev.getTrigger().isSetMath():
            mc = ev.getTrigger().getMath().deepCopy()
            _rename_ast(mc)
            ev.getTrigger().setMath(mc)
        if ev.isSetDelay() and ev.getDelay().isSetMath():
            mc = ev.getDelay().getMath().deepCopy()
            _rename_ast(mc)
            ev.getDelay().setMath(mc)
        if ev.isSetPriority() and ev.getPriority().isSetMath():
            mc = ev.getPriority().getMath().deepCopy()
            _rename_ast(mc)
            ev.getPriority().setMath(mc)
        for j in range(ev.getNumEventAssignments()):
            ea = ev.getEventAssignment(j)
            if ea.getVariable() in old_to_new:
                ea.setVariable(old_to_new[ea.getVariable()])
            if ea.isSetMath():
                mc = ea.getMath().deepCopy()
                _rename_ast(mc)
                ea.setMath(mc)

    return libsbml.writeSBMLToString(doc), old_to_new


# ---------------------------------------------------------------------------
# 3. Source-Only Public Family Grouping & Frozen Stratified 6/2/2 Pilot Split
# ---------------------------------------------------------------------------

def _biomd_numeric_id(model_id: str) -> int:
    m = re.search(r"(\d+)$", model_id)
    return int(m.group(1)) if m else -1


def _species_stratum(n_floating: int) -> str:
    if n_floating <= 3:
        return "1-3"
    if n_floating <= 5:
        return "4-5"
    return ">=6"


def build_public_family_groups(instances: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Groups Source BioModels into near-duplicate families using STRICTLY PUBLIC scaffold inputs
    (`model_id` numeric proximity <= 3 OR shared >= 3 non-trivial initial concentrations in `partial.xml`).
    NEVER inspects `truth.xml`, prior scores, modifier flags, or certificate outcomes!
    """
    meta: dict[str, dict[str, Any]] = {}
    for inst in sorted(instances, key=lambda x: x["model_id"]):
        mid = inst["model_id"]
        pxml = inst["partial_xml_path"].read_text(encoding="utf-8")
        info = parse_sbml_structure(pxml)
        doc = libsbml.readSBMLFromString(pxml)
        m = doc.getModel()
        nontriv_ic = []
        for i in range(m.getNumSpecies()):
            s = m.getSpecies(i)
            val = float(s.getInitialConcentration() if s.isSetInitialConcentration() else (s.getInitialAmount() if s.isSetInitialAmount() else 0.0))
            if abs(val) > 1e-9 and abs(val - 1.0) > 1e-9:
                nontriv_ic.append(round(val, 2))
        meta[mid] = {
            "model_id": mid,
            "num_id": _biomd_numeric_id(mid),
            "n_floating": len(info["floating_species"]),
            "stratum": _species_stratum(len(info["floating_species"])),
            "nontriv_ic": sorted(nontriv_ic),
        }

    mids = sorted(meta.keys())
    parent = {m: m for m in mids}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i in range(len(mids)):
        for j in range(i + 1, len(mids)):
            a, b = mids[i], mids[j]
            na, nb = meta[a]["num_id"], meta[b]["num_id"]
            if na >= 0 and nb >= 0 and abs(na - nb) <= 3:
                _union(a, b)
                continue
            va, vb = meta[a]["nontriv_ic"], meta[b]["nontriv_ic"]
            if len(va) >= 3 and len(vb) >= 3:
                # Count matched non-trivial initial values within 1e-2 relative tolerance
                used_b = set()
                matches = 0
                for xa in va:
                    for idx_b, xb in enumerate(vb):
                        if idx_b not in used_b and abs(xa - xb) <= 1e-2 * max(abs(xa), abs(xb), 1.0):
                            used_b.add(idx_b)
                            matches += 1
                            break
                if matches >= 3:
                    _union(a, b)

    groups_map: dict[str, list[str]] = {}
    for m in mids:
        r = _find(m)
        groups_map.setdefault(r, []).append(m)

    families: list[dict[str, Any]] = []
    model_to_family: dict[str, str] = {}
    for root in sorted(groups_map.keys()):
        members = sorted(groups_map[root])
        fid = f"fam_{'_'.join(m[-4:] for m in members)}"
        scounts = {"1-3": 0, "4-5": 0, ">=6": 0}
        for m in members:
            scounts[meta[m]["stratum"]] += 1
            model_to_family[m] = fid
        families.append({
            "family_id": fid,
            "members": members,
            "size": len(members),
            "strata_counts": scounts,
        })

    return {
        "families": families,
        "model_to_family": model_to_family,
        "model_meta": meta,
    }


def build_frozen_pilot_split_v1(instances: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Deterministically selects a size-10 union of intact public family groups matching exact `6/2/2`
    quotas across floating-species strata (`1-3`, `4-5`, `>=6`), breaking ties by domain-separated
    SHA-256 hash, and partitions the selected families into two family-disjoint donor folds
    (`fold_a` = 5 models, `fold_b` = 5 models, targeting `3/1/1` per fold).
    """
    fg = build_public_family_groups(instances)
    families = fg["families"]

    def _dom_hash(key: str) -> str:
        return hashlib.sha256(f"{PILOT_ASSIGNMENT_SALT}|{key}".encode("utf-8")).hexdigest()

    # Order families deterministically by domain-separated hash
    ordered_fams = sorted(families, key=lambda f: (_dom_hash(f["family_id"]), f["family_id"]))

    # Find exact 2-fold family-disjoint subsets (fold_a: 3/1/1, fold_b: 3/1/1 => total 6/2/2)
    # Using exact DFS over intact families ordered by domain-separated hash!
    def _find_exact_fold(
        avail: list[dict[str, Any]],
        target: tuple[int, int, int],
    ) -> list[dict[str, Any]] | None:
        t0, t1, t2 = target
        n = len(avail)
        # Try subsets in deterministic hash order (favoring smaller index tuples first)
        best: list[dict[str, Any]] | None = None

        def _dfs(idx: int, c0: int, c1: int, c2: int, chosen: list[dict[str, Any]]) -> bool:
            nonlocal best
            if (c0, c1, c2) == (t0, t1, t2):
                best = list(chosen)
                return True
            if idx == n or c0 > t0 or c1 > t1 or c2 > t2:
                return False
            f = avail[idx]
            sc = f["strata_counts"]
            chosen.append(f)
            if _dfs(idx + 1, c0 + sc["1-3"], c1 + sc["4-5"], c2 + sc[">=6"], chosen):
                return True
            chosen.pop()
            return _dfs(idx + 1, c0, c1, c2, chosen)

        _dfs(0, 0, 0, 0, [])
        return best

    fold_a_fams = _find_exact_fold(ordered_fams, (3, 1, 1))
    if fold_a_fams is None:
        raise RuntimeError("Unable to construct exact 3/1/1 family-intact Fold A")
    fold_a_ids = {f["family_id"] for f in fold_a_fams}
    rem_fams = [f for f in ordered_fams if f["family_id"] not in fold_a_ids]
    fold_b_fams = _find_exact_fold(rem_fams, (3, 1, 1))
    if fold_b_fams is None:
        raise RuntimeError("Unable to construct exact 3/1/1 family-intact Fold B")

    fold_a_models = sorted(m for f in fold_a_fams for m in f["members"])
    fold_b_models = sorted(m for f in fold_b_fams for m in f["members"])
    pilot_models = sorted(fold_a_models + fold_b_models)
    pilot_set = set(pilot_models)
    remaining_25 = sorted(m for m in fg["model_meta"].keys() if m not in pilot_set)

    # Verify zero family leakage between Fold A, Fold B, and Remaining 25
    fam_a = {fg["model_to_family"][m] for m in fold_a_models}
    fam_b = {fg["model_to_family"][m] for m in fold_b_models}
    fam_r = {fg["model_to_family"][m] for m in remaining_25}
    assert len(fam_a & fam_b) == 0 and len(fam_a & fam_r) == 0 and len(fam_b & fam_r) == 0
    assert len(fold_a_models) == 5 and len(fold_b_models) == 5 and len(remaining_25) == 25

    payload = {
        "salt": PILOT_ASSIGNMENT_SALT,
        "pilot_10": pilot_models,
        "fold_a_5": fold_a_models,
        "fold_b_5": fold_b_models,
        "remaining_25": remaining_25,
        "fold_a_families": sorted(fam_a),
        "fold_b_families": sorted(fam_b),
        "remaining_families": sorted(fam_r),
        "model_to_family": fg["model_to_family"],
        "strata_counts_pilot": {
            s: sum(1 for m in pilot_models if fg["model_meta"][m]["stratum"] == s)
            for s in ("1-3", "4-5", ">=6")
        },
        "strata_counts_fold_a": {
            s: sum(1 for m in fold_a_models if fg["model_meta"][m]["stratum"] == s)
            for s in ("1-3", "4-5", ">=6")
        },
        "strata_counts_fold_b": {
            s: sum(1 for m in fold_b_models if fg["model_meta"][m]["stratum"] == s)
            for s in ("1-3", "4-5", ">=6")
        },
    }
    canonical = json.dumps(payload, sort_keys=True)
    payload["assignment_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


# ---------------------------------------------------------------------------
# 4. Legal Action Menu & Condition-ID Helpers (`B_pert = 2`)
# ---------------------------------------------------------------------------

def make_condition_id(overrides: dict[str, float] | None) -> str:
    if not overrides:
        return "baseline"
    parts = [f"{k}={float(v):.12g}" for k, v in sorted(overrides.items())]
    return "|".join(parts)


def build_legal_action_menu(partial_xml: str, sedml: SedmlSpec) -> list[dict[str, Any]]:
    """
    Builds the exact legal single-coordinate intervention menu from public `partial.xml`:
      - Positive initial concentration `x0 > 0`: `{0.5 * x0, 1.5 * x0}`
      - Zero initial concentration `x0 == 0`: `{0.5, 1.0}`
    Allows two distinct doses on the same species (supports 1-floating-species models cleanly!).
    """
    sim_p = simulate_sbml(partial_xml, sedml, max_points=11)
    fids = sim_p["floating_species"]
    init_c = sim_p["initial_conc"]
    menu: list[dict[str, Any]] = []
    for sid in fids:
        x0 = float(init_c.get(sid, 0.0))
        doses = [0.5 * x0, 1.5 * x0] if x0 > 1e-12 else [0.5, 1.0]
        for dose in doses:
            ov = {sid: float(dose)}
            menu.append({
                "condition_id": make_condition_id(ov),
                "species": sid,
                "dose": float(dose),
                "overrides": ov,
            })
    return menu


# ---------------------------------------------------------------------------
# 5. Budgeted Fail-Closed ExperimentBroker
# ---------------------------------------------------------------------------

@dataclass
class NumericalBudget:
    max_support_evals: int = 4096
    max_compiled_structures: int = 128
    max_forward_sims: int = 2048
    max_cpu_sec: float = 180.0
    max_perts: int = 2

    support_evals: int = 0
    compiled_structures: int = 0
    forward_sims: int = 0
    cache_hits: int = 0
    perts_used: int = 0
    start_wall: float = field(default_factory=time.perf_counter)
    _compiled_hashes: set[str] = field(default_factory=set)
    _sim_cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    def elapsed_sec(self) -> float:
        return time.perf_counter() - self.start_wall

    def exhausted(self) -> bool:
        return (
            self.support_evals >= self.max_support_evals
            or self.compiled_structures >= self.max_compiled_structures
            or self.forward_sims >= self.max_forward_sims
            or self.elapsed_sec() >= self.max_cpu_sec
        )

    def charge_support_eval(self, n: int = 1) -> bool:
        if self.elapsed_sec() >= self.max_cpu_sec or self.support_evals + n > self.max_support_evals:
            return False
        self.support_evals += n
        return True

    def charge_compile(self, xml_hash: str) -> bool:
        if xml_hash in self._compiled_hashes:
            self.cache_hits += 1
            return True
        if self.elapsed_sec() >= self.max_cpu_sec or self.compiled_structures + 1 > self.max_compiled_structures:
            return False
        self._compiled_hashes.add(xml_hash)
        self.compiled_structures += 1
        return True

    def charge_forward_sim(self, n: int = 1) -> bool:
        if self.elapsed_sec() >= self.max_cpu_sec or self.forward_sims + n > self.max_forward_sims:
            return False
        self.forward_sims += n
        return True

    def receipt(self) -> dict[str, Any]:
        return {
            "support_evals": self.support_evals,
            "max_support_evals": self.max_support_evals,
            "compiled_structures": self.compiled_structures,
            "max_compiled_structures": self.max_compiled_structures,
            "forward_sims": self.forward_sims,
            "max_forward_sims": self.max_forward_sims,
            "cache_hits": self.cache_hits,
            "perts_used": self.perts_used,
            "max_perts": self.max_perts,
            "wall_sec": round(self.elapsed_sec(), 4),
            "max_cpu_sec": self.max_cpu_sec,
        }


class ExperimentBroker:
    """
    Strict information-boundary oracle broker for one `(model, arm)` episode:
      - Owns `truth_xml` privately; exposes ONLY concentrations `[S](t)` + public-reconstructed amounts
        (omitting dynamic/unknown compartment volumes!) + broker-validated dual-tolerance numerical
        jitter receipts keyed by full `condition_id`!
      - Enforces exact `B_pert` slot cap (duplicates, illegal actions, or failed simulations still
        consume a slot!).
      - Tracks explicit `locked_submission_xml` (never auto-falling back to `partial.xml`!).
    """

    def __init__(
        self,
        truth_xml: str,
        partial_xml: str,
        sedml: SedmlSpec,
        budget: NumericalBudget | None = None,
    ) -> None:
        self._truth_xml = truth_xml
        self.partial_xml = partial_xml
        self.sedml = sedml
        self.budget = budget if budget is not None else NumericalBudget()
        self.action_menu = build_legal_action_menu(partial_xml, sedml)
        self._menu_by_cid = {a["condition_id"]: a for a in self.action_menu}
        self._purchased_cids: set[str] = set()
        self.observations: list[dict[str, Any]] = []
        self.jitter_by_cid: dict[str, dict[str, float]] = {}
        self.locked_submission_xml: str | None = None
        self.probe_log: list[dict[str, Any]] = []
        self._baseline_loaded = False

    def _package_observation(
        self,
        cond_id: str,
        overrides: dict[str, float],
        sim_out: dict[str, Any],
        jitter: dict[str, float],
    ) -> dict[str, Any]:
        pub_amt, abstained_amt = reconstruct_public_amounts(self.partial_xml, sim_out["conc"])
        realized_ic = {sid: float(sim_out["conc"][sid][0]) for sid in sim_out["floating_species"]}
        return {
            "condition_id": cond_id,
            "overrides": dict(overrides),
            "time": sim_out["time"].copy(),
            "floating_species": list(sim_out["floating_species"]),
            "conc": {k: v.copy() for k, v in sim_out["conc"].items()},
            "amount": pub_amt,  # Strictly publicly reconstructed; NEVER hidden ground-truth dynamic volumes!
            "abstained_amount_species": abstained_amt,
            "realized_initial_conc": realized_ic,
            "numerical_jitter": dict(jitter),
            "used_stiff_fallback": bool(sim_out.get("used_stiff_fallback", False)),
        }

    def get_baseline(self) -> dict[str, Any]:
        if self._baseline_loaded:
            return self.observations[0]
        sim_b = simulate_sbml(self._truth_xml, self.sedml)
        jit_b = estimate_trajectory_numerical_jitter(self._truth_xml, self.sedml, sim_b)
        obs = self._package_observation("baseline", {}, sim_b, jit_b)
        self.observations.append(obs)
        self.jitter_by_cid["baseline"] = dict(jit_b)
        self._baseline_loaded = True
        return obs

    def request_perturbation(
        self,
        condition_id: str,
        prospective_note: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """
        Purchases ONE active perturbation from `action_menu`.
        Duplicate, illegal, or failing requests STILL consume one slot (fail-closed!).
        """
        if not self._baseline_loaded:
            self.get_baseline()
        if self.budget.perts_used >= self.budget.max_perts:
            return None
        self.budget.perts_used += 1
        rec = {
            "slot": self.budget.perts_used,
            "condition_id": condition_id,
            "prospective": prospective_note or {},
        }
        if condition_id not in self._menu_by_cid:
            rec["status"] = "illegal_action"
            self.probe_log.append(rec)
            return None
        if condition_id in self._purchased_cids:
            rec["status"] = "duplicate_action"
            self.probe_log.append(rec)
            return None
        act = self._menu_by_cid[condition_id]
        try:
            sim_p = simulate_sbml(self._truth_xml, self.sedml, initial_conc_overrides=act["overrides"])
            jit_p = estimate_trajectory_numerical_jitter(
                self._truth_xml, self.sedml, sim_p, initial_conc_overrides=act["overrides"]
            )
            obs = self._package_observation(condition_id, act["overrides"], sim_p, jit_p)
            self._purchased_cids.add(condition_id)
            self.observations.append(obs)
            self.jitter_by_cid[condition_id] = dict(jit_p)
            rec["status"] = "ok"
            self.probe_log.append(rec)
            return obs
        except Exception as exc:
            rec["status"] = f"sim_error:{type(exc).__name__}"
            self.probe_log.append(rec)
            return None

    def simulate_candidate(
        self,
        cand_xml: str,
        overrides: dict[str, float] | None = None,
        max_points: int = 51,
        rtol: float = 1e-6,
        atol: float = 1e-10,
    ) -> dict[str, Any] | None:
        """Budget-charged candidate-side forward simulation (counts compiles, sims, and failures!)."""
        xml_hash = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()[:16]
        if not self.budget.charge_compile(xml_hash):
            return None
        cid = make_condition_id(overrides)
        cache_key = f"{xml_hash}|{cid}|{max_points}|{rtol}"
        if cache_key in self.budget._sim_cache:
            self.budget.cache_hits += 1
            return self.budget._sim_cache[cache_key]
        if not self.budget.charge_forward_sim(1):
            return None
        try:
            sim = simulate_sbml(
                cand_xml,
                self.sedml,
                initial_conc_overrides=overrides,
                max_points=max_points,
                rtol=rtol,
                atol=atol,
            )
            self.budget._sim_cache[cache_key] = sim
            return sim
        except Exception:
            return None

    def lock_submission(self, cand_xml: str) -> None:
        self.locked_submission_xml = cand_xml


# ---------------------------------------------------------------------------
# 6. Anti-Gaming Candidate Validator (Scaffold Preservation & Inert/Unused Ban)
# ---------------------------------------------------------------------------

def _collect_ast_names_local(node) -> set[str]:
    out = set()
    if node is None:
        return out
    if node.getType() == libsbml.AST_NAME and node.getName():
        out.add(node.getName())
    for ch_i in range(node.getNumChildren()):
        out.update(_collect_ast_names_local(node.getChild(ch_i)))
    return out


def _ast_uses_time_or_piecewise(node) -> bool:
    """Detects time-indexed lookup tables (`csymbol time` or `piecewise`) in candidate kinetic laws."""
    if node is None:
        return False
    if node.getType() in (libsbml.AST_NAME_TIME, libsbml.AST_FUNCTION_PIECEWISE):
        return True
    return any(_ast_uses_time_or_piecewise(node.getChild(i)) for i in range(node.getNumChildren()))


def _ast_is_identically_zero(node, param_vals: dict[str, float]) -> bool:
    """Detects inert zero-rate kinetic laws (literal 0, zero parameter, or product with a zero factor)."""
    if node is None:
        return True
    if node.isNumber():
        val = float(node.getReal() if node.isReal() else node.getInteger())
        return abs(val) <= 1e-30
    if node.getType() == libsbml.AST_NAME:
        nm = node.getName()
        if nm in param_vals and abs(param_vals[nm]) <= 1e-30:
            return True
        return False
    if node.getType() == libsbml.AST_TIMES:
        return any(_ast_is_identically_zero(node.getChild(i), param_vals) for i in range(node.getNumChildren()))
    if node.getType() == libsbml.AST_DIVIDE and node.getNumChildren() >= 1:
        return _ast_is_identically_zero(node.getChild(0), param_vals)
    return False


def validate_candidate_against_scaffold(
    partial_xml: str,
    cand_xml: str,
    reject_inert: bool = True,
) -> tuple[bool, str]:
    """
    Strict uniform candidate validator applied identically to ALL arms:
      1. Passes full libSBML structural + overdetermination validation (`_validate_sbml_doc`).
      2. Preserves ALL public scaffold compartments, sizes, species IDs, boundary/constant flags,
         initial amounts/concentrations, rules, initialAssignments, and events identically (blocks
         cheat trajectories encoded in rules/events or initial-condition tampering!).
      3. Bans inert scoring-only reactions (missing/zero kinetic law or zero rate factor) and
         bans unused declared modifiers (every declared modifier MUST appear in the reaction's kinetic law AST!).
    """
    try:
        p_doc = libsbml.readSBMLFromString(partial_xml)
        _validate_sbml_doc(p_doc)
        c_doc = libsbml.readSBMLFromString(cand_xml)
        _validate_sbml_doc(c_doc)
    except Exception as exc:
        return False, f"invalid_sbml:{str(exc)[:120]}"

    pm = p_doc.getModel()
    cm = c_doc.getModel()

    # Check compartments preserved
    p_comps = {
        pm.getCompartment(i).getId(): (
            float(pm.getCompartment(i).getSize()) if pm.getCompartment(i).isSetSize() else None,
            bool(pm.getCompartment(i).getConstant()),
        )
        for i in range(pm.getNumCompartments())
    }
    c_comps = {
        cm.getCompartment(i).getId(): (
            float(cm.getCompartment(i).getSize()) if cm.getCompartment(i).isSetSize() else None,
            bool(cm.getCompartment(i).getConstant()),
        )
        for i in range(cm.getNumCompartments())
    }
    if p_comps != c_comps:
        return False, "scaffold_compartments_modified"

    # Check species & initial values preserved
    def _sp_sig(model: libsbml.Model) -> dict[str, tuple]:
        sig = {}
        for i in range(model.getNumSpecies()):
            s = model.getSpecies(i)
            ic = round(float(s.getInitialConcentration()), 10) if s.isSetInitialConcentration() else None
            ia = round(float(s.getInitialAmount()), 10) if s.isSetInitialAmount() else None
            sig[s.getId()] = (
                s.getCompartment(),
                bool(s.getBoundaryCondition()),
                bool(s.getConstant()),
                bool(s.getHasOnlySubstanceUnits()),
                ic,
                ia,
            )
        return sig

    if _sp_sig(pm) != _sp_sig(cm):
        return False, "scaffold_species_or_ics_modified"

    # Check rules, initialAssignments, and events are preserved identically (prevents rule/event trajectory cheating!)
    def _rules_sig(m: libsbml.Model) -> list[tuple]:
        return [
            (
                int(m.getRule(i).getTypeCode()),
                "" if m.getRule(i).isAlgebraic() else m.getRule(i).getVariable(),
                libsbml.formulaToL3String(m.getRule(i).getMath()) if m.getRule(i).isSetMath() else "",
            )
            for i in range(m.getNumRules())
        ]

    def _ia_sig(m: libsbml.Model) -> list[tuple]:
        return [
            (
                m.getInitialAssignment(i).getSymbol(),
                libsbml.formulaToL3String(m.getInitialAssignment(i).getMath()) if m.getInitialAssignment(i).isSetMath() else "",
            )
            for i in range(m.getNumInitialAssignments())
        ]

    def _ev_sig(m: libsbml.Model) -> list[tuple]:
        out = []
        for i in range(m.getNumEvents()):
            ev = m.getEvent(i)
            trig = libsbml.formulaToL3String(ev.getTrigger().getMath()) if (ev.isSetTrigger() and ev.getTrigger().isSetMath()) else ""
            dly = libsbml.formulaToL3String(ev.getDelay().getMath()) if (ev.isSetDelay() and ev.getDelay().isSetMath()) else ""
            pri = libsbml.formulaToL3String(ev.getPriority().getMath()) if (ev.isSetPriority() and ev.getPriority().isSetMath()) else ""
            asgns = tuple(
                (ev.getEventAssignment(j).getVariable(), libsbml.formulaToL3String(ev.getEventAssignment(j).getMath()) if ev.getEventAssignment(j).isSetMath() else "")
                for j in range(ev.getNumEventAssignments())
            )
            out.append((trig, dly, pri, asgns))
        return out

    if _rules_sig(cm) != _rules_sig(pm):
        return False, "scaffold_rules_modified"
    if _ev_sig(cm) != _ev_sig(pm):
        return False, "scaffold_events_modified"
    if _ia_sig(cm) != _ia_sig(pm):
        return False, "scaffold_ia_modified"
    if cm.getNumFunctionDefinitions() != pm.getNumFunctionDefinitions():
        return False, "scaffold_function_defs_modified"

    # Gather parameter values (preserve existing partial parameters & ensure newly added parameters are finite constants)
    p_param_sigs = {
        pm.getParameter(i).getId(): (
            round(float(pm.getParameter(i).getValue()), 10) if pm.getParameter(i).isSetValue() else None,
            bool(pm.getParameter(i).getConstant()),
        )
        for i in range(pm.getNumParameters())
    }
    p_param_ids = set(p_param_sigs.keys())
    param_vals: dict[str, float] = {}
    for i in range(cm.getNumParameters()):
        p = cm.getParameter(i)
        pid = p.getId()
        if p.isSetValue():
            v = float(p.getValue())
            if not math.isfinite(v):
                return False, f"nonfinite_parameter:{pid}"
            param_vals[pid] = v
        if pid in p_param_ids:
            csig = (round(float(p.getValue()), 10) if p.isSetValue() else None, bool(p.getConstant()))
            if csig != p_param_sigs[pid]:
                return False, f"scaffold_parameter_modified:{pid}"
        elif not p.getConstant():
            return False, f"nonconstant_added_parameter:{pid}"
    for pid in p_param_ids:
        if cm.getParameter(pid) is None:
            return False, f"scaffold_parameter_deleted:{pid}"

    # Check every reaction for non-inert kinetic law, no time-indexed cheat table, and used modifiers
    p_rxn_ids = {pm.getReaction(i).getId() for i in range(pm.getNumReactions())}
    for i in range(cm.getNumReactions()):
        rxn = cm.getReaction(i)
        if not rxn.isSetKineticLaw() or not rxn.getKineticLaw().isSetMath():
            return False, f"missing_kinetic_law:{rxn.getId()}"
        kl = rxn.getKineticLaw()
        local_p = dict(param_vals)
        for j in range(kl.getNumLocalParameters()):
            lp = kl.getLocalParameter(j)
            if lp.isSetValue():
                local_p[lp.getId()] = float(lp.getValue())
        for j in range(kl.getNumParameters()):
            lp = kl.getParameter(j)
            if lp.isSetValue():
                local_p[lp.getId()] = float(lp.getValue())
        ast = kl.getMath()
        if reject_inert and _ast_is_identically_zero(ast, local_p):
            return False, f"inert_zero_reaction:{rxn.getId()}"
        if reject_inert and (rxn.getId() not in p_rxn_ids) and _ast_uses_time_or_piecewise(ast):
            return False, f"time_indexed_cheat_kinetic_law:{rxn.getId()}"
        used_syms = _collect_ast_names_local(ast)
        for j in range(rxn.getNumModifiers()):
            mod_sp = rxn.getModifier(j).getSpecies()
            if mod_sp not in used_syms:
                return False, f"unused_declared_modifier:{rxn.getId()}:{mod_sp}"

    return True, "ok"


# ---------------------------------------------------------------------------
# 7. Fresh Private 8-Intervention Hidden Panel & Strict Single-Submission Scorer
# ---------------------------------------------------------------------------

def generate_fresh_hidden_panel(
    truth_xml: str,
    partial_xml: str,
    sedml: SedmlSpec,
    model_id: str,
    salt: str = STAGE05_ADMISSION_PANEL_SALT,
    n_target: int = 8,
    n_draws: int = 32,
) -> dict[str, Any]:
    """
    Draws up to `n_draws` committed joint initial-condition interventions using an independent
    domain-separated per-model seed, EXCLUDING exact collisions with the public training action menu
    (including on the 1-floating-species model!), and keeps the first `n_target` truth-valid panels.
    Fails closed (`RuntimeError`) if fewer than `n_target` truth-valid interventions succeed!
    """
    t_base = simulate_sbml(truth_xml, sedml)
    fids = list(t_base["floating_species"])
    base_ic = dict(t_base["initial_conc"])

    # Collect exact training-menu override dicts to forbid collisions!
    menu = build_legal_action_menu(partial_xml, sedml)
    forbidden_vecs: list[dict[str, float]] = [dict(base_ic)]
    for act in menu:
        vec = dict(base_ic)
        vec.update(act["overrides"])
        forbidden_vecs.append(vec)

    def _collides_with_menu(ov: dict[str, float]) -> bool:
        for fv in forbidden_vecs:
            if all(abs(ov[s] - fv.get(s, 0.0)) <= 1e-9 * max(1.0, abs(ov[s]), abs(fv.get(s, 0.0))) for s in fids):
                return True
        return False

    seed_int = int.from_bytes(
        hashlib.sha256(f"{salt}|{model_id}".encode("utf-8")).digest()[:8],
        byteorder="big",
        signed=False,
    )
    rng = np.random.default_rng(seed_int)

    valid_mask: list[bool] = []
    panel_overrides: list[dict[str, float]] = []
    panel_truth_concs: list[dict[str, np.ndarray]] = []

    for draw_idx in range(n_draws):
        ov: dict[str, float] = {}
        for sid in fids:
            v0 = float(base_ic.get(sid, 0.0))
            scale = float(rng.uniform(0.35, 1.75))
            if abs(v0) > 1e-12:
                ov[sid] = max(0.0, v0 * scale)
            else:
                ov[sid] = float(rng.uniform(0.15, 1.35))
        if _collides_with_menu(ov):
            valid_mask.append(False)
            continue
        try:
            sim_t = simulate_sbml(truth_xml, sedml, initial_conc_overrides=ov)
            valid_mask.append(True)
            panel_overrides.append(ov)
            panel_truth_concs.append(sim_t["conc"])
            if len(panel_overrides) == n_target:
                break
        except Exception:
            valid_mask.append(False)

    if len(panel_overrides) < n_target:
        raise RuntimeError(
            f"Hidden panel admission failed on {model_id}: only {len(panel_overrides)}/{n_target} valid in {n_draws} draws"
        )

    panel_hash = hashlib.sha256(
        json.dumps({"salt": salt, "model_id": model_id, "overrides": panel_overrides}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    return {
        "model_id": model_id,
        "salt": salt,
        "n_target": n_target,
        "draws_attempted": len(valid_mask),
        "valid_mask": valid_mask,
        "panel_sha256": panel_hash,
        "truth_base_conc": t_base["conc"],
        "overrides": panel_overrides,
        "truth_concs": panel_truth_concs,
    }


def score_locked_submission(
    truth_xml: str,
    partial_xml: str,
    pred_xml: str | None,
    sedml: SedmlSpec,
    hidden_panel: dict[str, Any],
    reject_inert: bool = True,
) -> dict[str, Any]:
    """
    Strict single-submission scorer implementing exact `03_web_diagnosis.md` rules:
      - Missing / un-locked / validator-failing / baseline-unrunnable submission receives
        PRIMARY `F1 = 0.0`, `observe_smape = 1.0`, `heldout_smape = 1.0`!
      - Raw RMS and unrounded confusion-count F1 are preserved separately.
      - Every failed hidden-panel simulation incurs exact `1.0` for that item; all 8 item scores are preserved.
    """
    t_info = parse_sbml_structure(truth_xml)
    p_info = parse_sbml_structure(partial_xml)
    n_m_rpm = len(t_info["rpm_set"] - p_info["rpm_set"])
    n_m_rp = len(t_info["rp_set"] - p_info["rp_set"])
    n_items = len(hidden_panel["overrides"])

    def _fail_result(reason: str, raw_rms: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "locked": pred_xml is not None,
            "valid_scaffold": False if "invalid" in reason or "scaffold" in reason or "inert" in reason or "unused" in reason else True,
            "baseline_runnable": False,
            "execution_ok": False,
            "failure_reason": reason,
            "primary_f1_with_mod": 0.0,
            "primary_f1_without_mod": 0.0,
            "primary_observe_smape": 1.0,
            "primary_heldout_smape": 1.0,
            "item_smapes": [1.0] * n_items,
            "valid_hidden_items": 0,
            "raw_rms": raw_rms or {
                "num_missing_rpm": n_m_rpm,
                "num_missing_rp": n_m_rp,
                "rms_with_modifiers": {"tp": 0, "fp": 0, "fn": n_m_rpm, "precision": 0.0, "recall": 0.0, "f1": 0.0},
                "rms_without_modifiers": {"tp": 0, "fp": 0, "fn": n_m_rp, "precision": 0.0, "recall": 0.0, "f1": 0.0},
            },
        }

    if pred_xml is None:
        return _fail_result("no_locked_submission")

    ok_val, val_reason = validate_candidate_against_scaffold(partial_xml, pred_xml, reject_inert=reject_inert)
    if not ok_val:
        return _fail_result(val_reason)

    rms = evaluate_reaction_recovery(truth_xml, partial_xml, pred_xml)

    # Exact unrounded F1 directly from confusion counts (per 03_web_diagnosis.md Section 4!)
    def _exact_f1(prf: dict[str, Any]) -> float:
        tp, fp, fn = int(prf["tp"]), int(prf["fp"]), int(prf["fn"])
        denom = 2 * tp + fp + fn
        return (2.0 * tp / denom) if denom > 0 else 0.0

    raw_f1_m = _exact_f1(rms["rms_with_modifiers"])
    raw_f1_nm = _exact_f1(rms["rms_without_modifiers"])

    try:
        pred_base = simulate_sbml(pred_xml, sedml)
        obs_smape = compute_trajectory_smape(hidden_panel["truth_base_conc"], pred_base["conc"])
    except Exception as exc:
        return _fail_result(f"baseline_sim_error:{type(exc).__name__}", raw_rms=rms)

    item_smapes: list[float] = []
    valid_items = 0
    for ov, t_conc in zip(hidden_panel["overrides"], hidden_panel["truth_concs"]):
        try:
            p_sim = simulate_sbml(pred_xml, sedml, initial_conc_overrides=ov)
            item_smapes.append(float(compute_trajectory_smape(t_conc, p_sim["conc"])))
            valid_items += 1
        except Exception:
            item_smapes.append(1.0)

    mean_heldout = float(np.mean(item_smapes)) if item_smapes else 1.0
    return {
        "locked": True,
        "valid_scaffold": True,
        "baseline_runnable": True,
        "execution_ok": True,
        "failure_reason": "ok",
        "primary_f1_with_mod": raw_f1_m,
        "primary_f1_without_mod": raw_f1_nm,
        "primary_observe_smape": float(obs_smape),
        "primary_heldout_smape": mean_heldout,
        "item_smapes": item_smapes,
        "valid_hidden_items": valid_items,
        "raw_rms": rms,
    }
