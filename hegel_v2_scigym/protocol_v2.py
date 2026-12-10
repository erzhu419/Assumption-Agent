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
import itertools
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Sequence

import libsbml
import numpy as np
import roadrunner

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

# Public domain salt ONLY for deterministic Source-only pilot/fold stratification (never used for hidden panels!).
PILOT_ASSIGNMENT_SALT = "hegel_v2_scigym_pilot_6_2_2_split_v1"
V21_SPLIT_SALT = "hegel_v2_scigym_v21_10b_final15_v1"

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
PRIVATE_ORACLE_SECRET_DIR = WORKTREE_ROOT / "workflow" / "00_private_oracle_secrets"


def load_or_create_private_panel_secret(secret_name: str = "stage05_admission_panel_secret.json") -> tuple[str, str]:
    """
    Loads or generates a 256-bit CSPRNG private oracle secret stored strictly outside tracked Git
    (`workflow/00_private_oracle_secrets/`, ignored by `.git/info/exclude`) so hidden evaluation
    panels can NEVER be derived from committed repository code or public scaffolds!
    Returns `(secret_hex, secret_commitment_sha256)`.
    """
    path = PRIVATE_ORACLE_SECRET_DIR / secret_name
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        sec = str(data["secret_hex"])
    else:
        PRIVATE_ORACLE_SECRET_DIR.mkdir(parents=True, exist_ok=True)
        sec = os.urandom(32).hex()
        payload = {"secret_hex": sec, "commitment_sha256": hashlib.sha256(sec.encode("utf-8")).hexdigest()}
        with path.open("x", encoding="utf-8") as f:
            f.write(json.dumps(payload, indent=2))
        try:
            os.chmod(path, 0o600)
        except Exception:
            pass
    commit_sha = hashlib.sha256(sec.encode("utf-8")).hexdigest()
    return sec, commit_sha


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
        # Opaque non-reversible hashed family token (NEVER embeds BioModels numeric IDs!)
        fam_digest = hashlib.sha256(f"{PILOT_ASSIGNMENT_SALT}|family|{','.join(members)}".encode("utf-8")).hexdigest()[:10]
        fid = f"fam_{fam_digest}"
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

def canonical_structure_hash(sbml_xml: str) -> str:
    """
    Hashes the canonical reaction-network STRUCTURE (reactants, products, modifiers, and parameter-value-
    normalized kinetic AST structure) so `compiled_structures` counts distinct compiled topologies
    independently of numeric parameter values!
    """
    try:
        doc = libsbml.readSBMLFromString(sbml_xml)
        m = doc.getModel() if doc is not None else None
        if m is None:
            return hashlib.sha256(sbml_xml.encode("utf-8")).hexdigest()[:16]
        param_ids = {m.getParameter(i).getId() for i in range(m.getNumParameters())}

        def _norm_ast(node) -> str:
            if node is None:
                return ""
            t = node.getType()
            if t == libsbml.AST_NAME:
                nm = node.getName() or ""
                return "<P>" if nm in param_ids else f"V:{nm}"
            if node.isNumber():
                return "<NUM>"
            ch = ",".join(_norm_ast(node.getChild(i)) for i in range(node.getNumChildren()))
            return f"T{int(t)}({ch})"

        rx_sigs = []
        for i in range(m.getNumReactions()):
            r = m.getReaction(i)
            rs = tuple(sorted((r.getReactant(j).getSpecies(), float(r.getReactant(j).getStoichiometry())) for j in range(r.getNumReactants())))
            ps = tuple(sorted((r.getProduct(j).getSpecies(), float(r.getProduct(j).getStoichiometry())) for j in range(r.getNumProducts())))
            ms = tuple(sorted(r.getModifier(j).getSpecies() for j in range(r.getNumModifiers())))
            ast_s = _norm_ast(r.getKineticLaw().getMath()) if (r.isSetKineticLaw() and r.getKineticLaw().isSetMath()) else ""
            rx_sigs.append((rs, ps, ms, bool(r.getReversible()), ast_s))
        rx_sigs.sort()
        return hashlib.sha256(json.dumps(rx_sigs, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    except Exception:
        return hashlib.sha256(sbml_xml.encode("utf-8")).hexdigest()[:16]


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
    start_cpu: float = field(default_factory=time.process_time)
    _compiled_hashes: set[str] = field(default_factory=set)
    _sim_cache: dict[str, dict[str, Any]] = field(default_factory=dict)

    def elapsed_sec(self) -> float:
        return time.perf_counter() - self.start_wall

    def cpu_sec(self) -> float:
        return time.process_time() - self.start_cpu

    def exhausted(self) -> bool:
        return (
            self.support_evals >= self.max_support_evals
            or self.compiled_structures >= self.max_compiled_structures
            or self.forward_sims >= self.max_forward_sims
            or self.cpu_sec() >= self.max_cpu_sec
        )

    def charge_support_eval(self, n: int = 1) -> bool:
        if self.cpu_sec() >= self.max_cpu_sec or self.support_evals + n > self.max_support_evals:
            return False
        self.support_evals += n
        return True

    def charge_compile(self, struct_hash: str) -> bool:
        if struct_hash in self._compiled_hashes:
            self.cache_hits += 1
            return True
        if self.cpu_sec() >= self.max_cpu_sec or self.compiled_structures + 1 > self.max_compiled_structures:
            return False
        self._compiled_hashes.add(struct_hash)
        self.compiled_structures += 1
        return True

    def admit_and_charge_forward_sim(self, n: int = 1) -> bool:
        if n < 0:
            raise ValueError("n must be non-negative")
        if self.cpu_sec() >= self.max_cpu_sec or self.forward_sims + n > self.max_forward_sims:
            return False
        self.forward_sims += n
        return True

    def charge_forward_sim(self, n: int = 1) -> bool:
        return self.admit_and_charge_forward_sim(n)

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
            "cpu_sec": round(self.cpu_sec(), 4),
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
        self.locked: bool = False
        self.abstained: bool = False
        self.locked_submission_xml: str | None = None
        self.locked_submission_sha256: str | None = None
        self.locked_budget_receipt: dict[str, Any] | None = None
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
        """Budget-charged candidate-side forward simulation (counts structural compiles, sims, retries, and failures!)."""
        struct_hash = canonical_structure_hash(cand_xml)
        if not self.budget.charge_compile(struct_hash):
            return None
        xml_hash = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()[:16]
        cid = make_condition_id(overrides)
        cache_key = f"{xml_hash}|{cid}|{max_points}|{rtol}|{atol}"
        if cache_key in self.budget._sim_cache:
            self.budget.cache_hits += 1
            return self.budget._sim_cache[cache_key]
        if not self.budget.admit_and_charge_forward_sim(1):
            return None
        charged_attempts = 1
        attempts_log: list[int] = []

        def _pre_attempt(attempt_num: int) -> bool:
            nonlocal charged_attempts
            if attempt_num <= 1:
                return True
            if self.budget.admit_and_charge_forward_sim(1):
                charged_attempts += 1
                return True
            return False

        try:
            sim = simulate_sbml(
                cand_xml,
                self.sedml,
                initial_conc_overrides=overrides,
                max_points=max_points,
                rtol=rtol,
                atol=atol,
                allow_stiff_fallback=True,
                attempts_out=attempts_log,
                pre_attempt_cb=_pre_attempt,
            )
            extra_attempts = max(0, max(len(attempts_log), int(sim.get("sim_attempts", 1))) - charged_attempts)
            if extra_attempts > 0 and not self.budget.admit_and_charge_forward_sim(extra_attempts):
                return None
            self.budget._sim_cache[cache_key] = sim
            return sim
        except Exception:
            extra_failed = max(0, len(attempts_log) - charged_attempts)
            if extra_failed > 0:
                self.budget.admit_and_charge_forward_sim(extra_failed)
            return None

    def lock_submission(self, cand_xml: str | None) -> dict[str, Any]:
        """
        Strictly write-once terminal submission lock:
          - Calling `lock_submission` a second time raises `RuntimeError("Submission already locked")`.
          - `cand_xml=None` records explicit abstention (`locked=True`, `abstained=True`).
          - `cand_xml: str` freezes `locked_submission_xml`, `locked_submission_sha256`, and `locked_budget_receipt`.
        """
        if self.locked:
            raise RuntimeError("Submission already locked")
        if cand_xml is None:
            self.locked = True
            self.abstained = True
            self.locked_submission_xml = None
            self.locked_submission_sha256 = None
            self.locked_budget_receipt = self.budget.receipt()
        else:
            if not isinstance(cand_xml, str):
                raise TypeError(f"cand_xml must be str or None, got {type(cand_xml).__name__}")
            self.locked = True
            self.abstained = False
            self.locked_submission_xml = cand_xml
            self.locked_submission_sha256 = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()
            self.locked_budget_receipt = self.budget.receipt()
        return {
            "locked": self.locked,
            "abstained": self.abstained,
            "locked_submission_sha256": self.locked_submission_sha256,
            "locked_budget_receipt": dict(self.locked_budget_receipt),
        }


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


def _eval_sbml_ast_numeric(
    node,
    env: dict[str, float],
    func_defs: dict[str, tuple[list[str], Any]],
    depth: int = 0,
) -> float | None:
    """Evaluates an SBML MathML AST at a strictly-positive numeric probe state (catches `U-U`, `0*V`, etc.)."""
    if node is None or depth > 32:
        return None
    t = node.getType()
    if node.isNumber():
        if t == libsbml.AST_INTEGER:
            return float(node.getInteger())
        if t == libsbml.AST_RATIONAL:
            d = float(node.getDenominator())
            return (float(node.getNumerator()) / d) if d != 0.0 else None
        return float(node.getReal())
    if t == libsbml.AST_CONSTANT_E:
        return math.e
    if t == libsbml.AST_CONSTANT_PI:
        return math.pi
    if t == libsbml.AST_NAME:
        nm = node.getName()
        return float(env[nm]) if nm in env else None
    n_ch = node.getNumChildren()
    if t == libsbml.AST_FUNCTION:
        fn_name = node.getName()
        if fn_name not in func_defs:
            return None
        bvars, body = func_defs[fn_name]
        if len(bvars) != n_ch:
            return None
        args = [_eval_sbml_ast_numeric(node.getChild(i), env, func_defs, depth + 1) for i in range(n_ch)]
        if any(a is None or not math.isfinite(a) for a in args):
            return None
        sub_env = dict(env)
        for bv, av in zip(bvars, args):
            sub_env[bv] = av
        return _eval_sbml_ast_numeric(body, sub_env, func_defs, depth + 1)

    vals = [_eval_sbml_ast_numeric(node.getChild(i), env, func_defs, depth + 1) for i in range(n_ch)]
    if any(v is None or not math.isfinite(v) for v in vals):
        return None
    try:
        if t == libsbml.AST_PLUS:
            return float(sum(vals))
        if t == libsbml.AST_MINUS:
            return float(-vals[0]) if n_ch == 1 else float(vals[0] - vals[1])
        if t == libsbml.AST_TIMES:
            acc = 1.0
            for v in vals:
                acc *= v
            return float(acc)
        if t == libsbml.AST_DIVIDE and n_ch == 2:
            return float(vals[0] / vals[1]) if abs(vals[1]) > 1e-300 else None
        if t in (libsbml.AST_POWER, libsbml.AST_FUNCTION_POWER) and n_ch == 2:
            return float(vals[0] ** vals[1])
        if t == libsbml.AST_FUNCTION_EXP and n_ch == 1:
            return float(math.exp(min(vals[0], 300.0)))
        if t == libsbml.AST_FUNCTION_LN and n_ch == 1 and vals[0] > 0.0:
            return float(math.log(vals[0]))
        if t == libsbml.AST_FUNCTION_LOG:
            if n_ch == 1 and vals[0] > 0.0:
                return float(math.log10(vals[0]))
            if n_ch == 2 and vals[0] > 0.0 and vals[1] > 0.0 and vals[0] != 1.0:
                return float(math.log(vals[1], vals[0]))
        if t == libsbml.AST_FUNCTION_ABS and n_ch == 1:
            return float(abs(vals[0]))
        if t == libsbml.AST_FUNCTION_ROOT:
            if n_ch == 1 and vals[0] >= 0.0:
                return float(math.sqrt(vals[0]))
            if n_ch == 2 and vals[0] != 0.0 and vals[1] >= 0.0:
                return float(vals[1] ** (1.0 / vals[0]))
        if t == libsbml.AST_FUNCTION_SIN and n_ch == 1:
            return float(math.sin(vals[0]))
        if t == libsbml.AST_FUNCTION_COS and n_ch == 1:
            return float(math.cos(vals[0]))
        if t == libsbml.AST_FUNCTION_TAN and n_ch == 1:
            return float(math.tan(vals[0]))
        if t == libsbml.AST_FUNCTION_SINH and n_ch == 1:
            return float(math.sinh(min(vals[0], 300.0)))
        if t == libsbml.AST_FUNCTION_COSH and n_ch == 1:
            return float(math.cosh(min(vals[0], 300.0)))
        if t == libsbml.AST_FUNCTION_TANH and n_ch == 1:
            return float(math.tanh(vals[0]))
        if t == libsbml.AST_FUNCTION_MAX and n_ch >= 1:
            return float(max(vals))
        if t == libsbml.AST_FUNCTION_MIN and n_ch >= 1:
            return float(min(vals))
    except Exception:
        return None
    return None


def _probe_reaction_nontrivial_and_modifier_sensitive(
    ast,
    used_syms: set[str],
    declared_modifiers: list[str],
    local_p: dict[str, float],
    comp_vals: dict[str, float],
    fixed_species_vals: dict[str, float],
    func_defs: dict[str, tuple[list[str], Any]],
    cand_xml: str,
    rxn_idx: int,
    rxn_id: str,
    dyn_assignment_rules: Sequence[tuple[str, Any]] = (),
) -> tuple[bool, str]:
    """
    Numerically probes the reaction's kinetic law at 8 strictly-positive irrational-ratio floating-species states
    while holding constant/boundary scaffold species fixed at their ACTUAL scaffold values:
      - Rejects ANY identically zero expression (including `0`, `0*U`, `U-U`, AND `0.5*A*Q` when scaffold `Q == 0`)!
      - Rejects ANY declared modifier whose perturbation leaves the kinetic law invariant on the actual scaffold!
    """
    for mod_sp in declared_modifiers:
        if mod_sp not in used_syms:
            return False, f"unused_declared_modifier:{rxn_id}:{mod_sp}"

    rng = np.random.default_rng(1337000 + rxn_idx)
    dyn_ar_targets = {sym for sym, _ in dyn_assignment_rules}
    fixed_keys = set(local_p.keys()) | set(comp_vals.keys()) | set(fixed_species_vals.keys()) | dyn_ar_targets
    rule_inputs = set().union(*(_collect_ast_names_local(expr) for _, expr in dyn_assignment_rules))
    var_syms = sorted((used_syms | set(declared_modifiers) | rule_inputs) - fixed_keys)
    base_envs: list[dict[str, float]] = []
    base_vals: list[float] = []
    ast_eval_ok = True
    for _ in range(8):
        env = dict(comp_vals)
        env.update(fixed_species_vals)
        env.update(local_p)
        for vs in var_syms:
            env[vs] = float(rng.uniform(0.37, 4.91))
        if dyn_assignment_rules:
            ar_ok = True
            for _ar_pass in range(len(dyn_assignment_rules) + 1):
                ar_changed = False
                for ar_sym, ar_math in dyn_assignment_rules:
                    ar_v = _eval_sbml_ast_numeric(ar_math, env, func_defs)
                    if ar_v is None or not math.isfinite(ar_v):
                        ar_ok = False
                        break
                    if ar_sym not in env or abs(ar_v - env[ar_sym]) > 1e-18:
                        ar_changed = True
                    env[ar_sym] = ar_v
                if (not ar_ok) or (not ar_changed):
                    break
            if not ar_ok or any(s not in env for s in dyn_ar_targets):
                ast_eval_ok = False
                break
        val = _eval_sbml_ast_numeric(ast, env, func_defs)
        if val is None or not math.isfinite(val):
            ast_eval_ok = False
            break
        base_envs.append(env)
        base_vals.append(val)

    if ast_eval_ok:
        max_base = max((abs(v) for v in base_vals), default=0.0)
        if max_base <= 1e-15:
            return False, f"inert_zero_reaction:{rxn_id}"
        for mod_sp in declared_modifiers:
            max_delta = 0.0
            for env, bv in zip(base_envs, base_vals):
                p_env = dict(env)
                p_env[mod_sp] = env[mod_sp] * 2.718281828
                pv = _eval_sbml_ast_numeric(ast, p_env, func_defs)
                if pv is not None and math.isfinite(pv):
                    max_delta = max(max_delta, abs(pv - bv))
            if max_delta <= 1e-14 * max(1.0, max_base):
                return False, f"unused_or_inert_modifier:{rxn_id}:{mod_sp}"
        return True, "ok"

    # Fallback via RoadRunner compiled reaction rate evaluation (randomizing ONLY floating species;
    # keeping constant/boundary species at their actual scaffold values!)
    try:
        rr = roadrunner.RoadRunner(cand_xml)
        fids = list(rr.model.getFloatingSpeciesIds())
        bids = list(rr.model.getBoundarySpeciesIds())
        init_bids = {b: float(rr.model[b]) for b in bids}
        rr_base_vals = []
        rr_states = []
        for _ in range(6):
            st = {s: float(rng.uniform(0.37, 4.91)) for s in fids if s not in fixed_species_vals}
            for b, bv0 in init_bids.items():
                rr.model[b] = bv0
            for s, v in st.items():
                rr.model[s] = v
            rr_states.append(st)
            rr_base_vals.append(float(rr.model.getReactionRates()[rxn_idx]))
        max_base = max((abs(v) for v in rr_base_vals), default=0.0)
        if max_base <= 1e-15:
            return False, f"inert_zero_reaction:{rxn_id}"
        all_sids_set = set(fids) | set(bids)
        for mod_sp in declared_modifiers:
            if mod_sp not in all_sids_set:
                continue
            max_delta = 0.0
            for st, bv in zip(rr_states, rr_base_vals):
                for b, bv0 in init_bids.items():
                    rr.model[b] = bv0 * 2.718281828 if b == mod_sp else bv0
                for s, v in st.items():
                    rr.model[s] = v * 2.718281828 if s == mod_sp else v
                pv = float(rr.model.getReactionRates()[rxn_idx])
                max_delta = max(max_delta, abs(pv - bv))
            if max_delta <= 1e-14 * max(1.0, max_base):
                return False, f"unused_or_inert_modifier:{rxn_id}:{mod_sp}"
        return True, "ok"
    except Exception:
        return False, f"unverifiable_kinetic_law:{rxn_id}"


def validate_candidate_against_scaffold(
    partial_xml: str,
    cand_xml: str,
    reject_inert: bool = True,
) -> tuple[bool, str]:
    """
    Strict uniform candidate validator applied identically to ALL arms:
      1. Passes full libSBML structural + overdetermination validation (`_validate_sbml_doc`).
      2. Preserves ALL public scaffold compartments, sizes, species IDs, boundary/constant flags,
         EXACT unrounded initial amounts/concentrations, exact existing parameters, rules,
         initialAssignments, events, FunctionDefinition bodies, and retained partial reactions!
      3. Bans inert scoring-only reactions (including algebraic cancellations like `U - U`),
         time-indexed/piecewise cheat kinetic laws, and unused or inert declared modifiers (like `0 * V`)!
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

    # Exact float equality on compartments (no rounding!)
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
    comp_vals = {cid: sz for cid, (sz, _) in c_comps.items() if sz is not None}

    if (pm.getConversionFactor() or "") != (cm.getConversionFactor() or ""):
        return False, "scaffold_model_conversion_factor_modified"

    # Exact unrounded species, conversionFactor, & initial values preserved (no round(..., 10) loophole!)
    def _sp_sig(model: libsbml.Model) -> dict[str, tuple]:
        sig = {}
        for i in range(model.getNumSpecies()):
            s = model.getSpecies(i)
            ic = float(s.getInitialConcentration()) if s.isSetInitialConcentration() else None
            ia = float(s.getInitialAmount()) if s.isSetInitialAmount() else None
            sig[s.getId()] = (
                s.getCompartment(),
                bool(s.getBoundaryCondition()),
                bool(s.getConstant()),
                bool(s.getHasOnlySubstanceUnits()),
                s.getConversionFactor() or "",
                ic,
                ia,
            )
        return sig

    if _sp_sig(pm) != _sp_sig(cm):
        return False, "scaffold_species_or_ics_modified"

    # Check rules, initialAssignments, events, and FunctionDefinition bodies preserved identically!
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
            has_tr = bool(ev.isSetTrigger())
            trig = libsbml.formulaToL3String(ev.getTrigger().getMath()) if (has_tr and ev.getTrigger().isSetMath()) else ""
            tr_init = bool(ev.getTrigger().getInitialValue()) if has_tr else None
            tr_pers = bool(ev.getTrigger().getPersistent()) if has_tr else None
            dly = libsbml.formulaToL3String(ev.getDelay().getMath()) if (ev.isSetDelay() and ev.getDelay().isSetMath()) else ""
            pri = libsbml.formulaToL3String(ev.getPriority().getMath()) if (ev.isSetPriority() and ev.getPriority().isSetMath()) else ""
            asgns = tuple(
                (ev.getEventAssignment(j).getVariable(), libsbml.formulaToL3String(ev.getEventAssignment(j).getMath()) if ev.getEventAssignment(j).isSetMath() else "")
                for j in range(ev.getNumEventAssignments())
            )
            out.append((ev.getId(), bool(ev.getUseValuesFromTriggerTime()), trig, tr_init, tr_pers, dly, pri, asgns))
        return out

    def _fd_sig(m: libsbml.Model) -> list[tuple]:
        return [
            (
                m.getFunctionDefinition(i).getId(),
                libsbml.formulaToL3String(m.getFunctionDefinition(i).getMath()) if m.getFunctionDefinition(i).isSetMath() else "",
            )
            for i in range(m.getNumFunctionDefinitions())
        ]

    if _rules_sig(cm) != _rules_sig(pm):
        return False, "scaffold_rules_modified"
    if _ev_sig(cm) != _ev_sig(pm):
        return False, "scaffold_events_modified"
    if _ia_sig(cm) != _ia_sig(pm):
        return False, "scaffold_ia_modified"
    if _fd_sig(cm) != _fd_sig(pm):
        return False, "scaffold_function_defs_modified"

    # Extract parsed FunctionDefinitions for AST numeric probing
    func_defs: dict[str, tuple[list[str], Any]] = {}
    for i in range(cm.getNumFunctionDefinitions()):
        fd = cm.getFunctionDefinition(i)
        if fd.isSetMath():
            bvars = [fd.getArgument(k).getName() for k in range(fd.getNumArguments())]
            func_defs[fd.getId()] = (bvars, fd.getBody())

    # Exact unrounded parameter preservation (no round(..., 10) loophole!)
    p_param_sigs = {
        pm.getParameter(i).getId(): (
            float(pm.getParameter(i).getValue()) if pm.getParameter(i).isSetValue() else None,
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
            csig = (float(p.getValue()) if p.isSetValue() else None, bool(p.getConstant()))
            if csig != p_param_sigs[pid]:
                return False, f"scaffold_parameter_modified:{pid}"
        elif not p.getConstant():
            return False, f"nonconstant_added_parameter:{pid}"
    for pid in p_param_ids:
        if cm.getParameter(pid) is None:
            return False, f"scaffold_parameter_deleted:{pid}"

    # Verify ALL retained partial.xml reactions are preserved verbatim (blocks rewriting retained reactions or local params!)
    def _rxn_exact_sig(r: libsbml.Reaction) -> tuple:
        rs = tuple((r.getReactant(j).getSpecies(), float(r.getReactant(j).getStoichiometry())) for j in range(r.getNumReactants()))
        ps = tuple((r.getProduct(j).getSpecies(), float(r.getProduct(j).getStoichiometry())) for j in range(r.getNumProducts()))
        ms = tuple(r.getModifier(j).getSpecies() for j in range(r.getNumModifiers()))
        if r.isSetKineticLaw():
            kl_r = r.getKineticLaw()
            f_str = libsbml.formulaToL3String(kl_r.getMath()) if kl_r.isSetMath() else ""
            lps = tuple(
                (kl_r.getLocalParameter(j).getId(), float(kl_r.getLocalParameter(j).getValue()) if kl_r.getLocalParameter(j).isSetValue() else None)
                for j in range(kl_r.getNumLocalParameters())
            )
            klps = tuple(
                (kl_r.getParameter(j).getId(), float(kl_r.getParameter(j).getValue()) if kl_r.getParameter(j).isSetValue() else None)
                for j in range(kl_r.getNumParameters())
            )
        else:
            f_str, lps, klps = "", (), ()
        return (rs, ps, ms, bool(r.getReversible()), f_str, lps, klps)

    p_rxn_sigs = {pm.getReaction(i).getId(): _rxn_exact_sig(pm.getReaction(i)) for i in range(pm.getNumReactions())}
    for prid, psig in p_rxn_sigs.items():
        crxn = cm.getReaction(prid)
        if crxn is None or _rxn_exact_sig(crxn) != psig:
            return False, f"scaffold_retained_reaction_modified:{prid}"

    floating_sp_set = {
        cm.getSpecies(i).getId()
        for i in range(cm.getNumSpecies())
        if (not cm.getSpecies(i).getBoundaryCondition()) and (not cm.getSpecies(i).getConstant())
    }
    floating_sp_list = sorted(floating_sp_set)

    # Resolve the initial state before deciding which rule-governed symbols can vary.
    initial = {**comp_vals, **param_vals}
    for species in cm.getListOfSpecies():
        sid = species.getId()
        volume = comp_vals.get(species.getCompartment(), 1.0) or 1.0
        if species.isSetInitialConcentration():
            concentration = float(species.getInitialConcentration())
            initial[sid] = concentration * volume if species.getHasOnlySubstanceUnits() else concentration
        elif species.isSetInitialAmount():
            amount = float(species.getInitialAmount())
            initial[sid] = amount if species.getHasOnlySubstanceUnits() else amount / volume
        else:
            initial[sid] = 0.0

    assignment_rules = {
        rule.getVariable(): rule.getMath() for rule in cm.getListOfRules() if rule.isAssignment()
    }
    rate_rules = {
        rule.getVariable(): rule.getMath() for rule in cm.getListOfRules() if rule.isRate()
    }
    initial_exprs = {ia.getSymbol(): ia.getMath() for ia in cm.getListOfInitialAssignments()}
    initial_exprs.update(assignment_rules)
    for _ in range(len(initial_exprs) + 1):
        changed = False
        for sym, expr in initial_exprs.items():
            val = _eval_sbml_ast_numeric(expr, initial, func_defs)
            if val is not None and math.isfinite(val) and val != initial.get(sym):
                initial[sym] = val
                changed = True
        if not changed:
            break

    if initial_exprs or rate_rules:
        try:
            rr_static = roadrunner.RoadRunner(cand_xml)
            for sym in initial:
                species = cm.getSpecies(sym)
                selection = f"[{sym}]" if species is not None and not species.getHasOnlySubstanceUnits() else sym
                val = float(rr_static[selection])
                if math.isfinite(val):
                    initial[sym] = val
        except Exception:
            pass  # Use the MathML-resolved initial values if the simulator cannot evaluate them.

    event_targets = {
        assignment.getVariable()
        for event in cm.getListOfEvents()
        for assignment in event.getListOfEventAssignments()
    }
    # Keep event targets dynamic even when their continuous derivative is zero.
    independent_vars = (floating_sp_set - assignment_rules.keys() - rate_rules.keys()) | event_targets
    varying_rates = set(rate_rules)
    while True:
        dynamic_scaffold_vars = independent_vars | varying_rates
        for _ in range(len(assignment_rules)):
            dynamic_assignments = {
                sym for sym, expr in assignment_rules.items()
                if _ast_uses_time_or_piecewise(expr) or _collect_ast_names_local(expr) & dynamic_scaffold_vars
            }
            if dynamic_assignments <= dynamic_scaffold_vars:
                break
            dynamic_scaffold_vars.update(dynamic_assignments)

        # Remove constant rate-rule targets and re-evaluate their dependents.
        fixed_targets = set()
        for sym in sorted(varying_rates - event_targets):
            expr = rate_rules[sym]
            variable_inputs = sorted(_collect_ast_names_local(expr) & dynamic_scaffold_vars)
            rng_rule = np.random.default_rng(1337000)
            for _ in range(8):
                env = dict(initial)
                for name in variable_inputs:
                    env[name] = float(rng_rule.uniform(0.37, 4.91))
                if _eval_sbml_ast_numeric(expr, env, func_defs) != 0.0:
                    break
            else:
                fixed_targets.add(sym)
        if not fixed_targets:
            break
        varying_rates.difference_update(fixed_targets)

    fixed_species_vals = {
        sp.getId(): initial[sp.getId()] for sp in cm.getListOfSpecies()
        if sp.getId() not in dynamic_scaffold_vars
    }
    comp_vals = {
        c.getId(): initial[c.getId()] for c in cm.getListOfCompartments()
        if c.getId() in initial and c.getId() not in dynamic_scaffold_vars
    }
    param_vals = {
        p.getId(): initial[p.getId()] for p in cm.getListOfParameters()
        if p.getId() in initial and p.getId() not in dynamic_scaffold_vars
    }

    dyn_assignment_rules: list[tuple[str, Any]] = []
    for i in range(cm.getNumRules()):
        ru = cm.getRule(i)
        sym_ar = "" if ru.isAlgebraic() else ru.getVariable()
        if ru.isAssignment() and sym_ar and (sym_ar in dynamic_scaffold_vars) and ru.isSetMath():
            if not _ast_uses_time_or_piecewise(ru.getMath()):
                dyn_assignment_rules.append((sym_ar, ru.getMath()))

    added_rxn_records: list[tuple[str, int, Any, dict[str, float], dict[str, float]]] = []

    # Check every reaction for non-inert kinetic law (`U-U` & `0.5*A*Q_zero` caught!), no time/piecewise cheat, and active modifiers (`0*V` caught!)
    for i in range(cm.getNumReactions()):
        rxn = cm.getReaction(i)
        rid = rxn.getId()
        if not rxn.isSetKineticLaw() or not rxn.getKineticLaw().isSetMath():
            return False, f"missing_kinetic_law:{rid}"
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
        is_retained = rid in p_rxn_sigs
        if reject_inert and (not is_retained) and _ast_uses_time_or_piecewise(ast):
            return False, f"time_indexed_cheat_kinetic_law:{rid}"
        used_syms = _collect_ast_names_local(ast)
        declared_mods = [rxn.getModifier(j).getSpecies() for j in range(rxn.getNumModifiers())]
        if reject_inert and (not is_retained):
            ok_p, p_reason = _probe_reaction_nontrivial_and_modifier_sensitive(
                ast,
                used_syms,
                declared_mods,
                local_p,
                comp_vals,
                fixed_species_vals,
                func_defs,
                cand_xml,
                i,
                rid,
                dyn_assignment_rules=dyn_assignment_rules,
            )
            if not ok_p:
                return False, p_reason
            floating_net: dict[str, float] = {}
            for j in range(rxn.getNumReactants()):
                sr = rxn.getReactant(j)
                sp = sr.getSpecies()
                if sp in floating_sp_set:
                    st = float(sr.getStoichiometry()) if sr.isSetStoichiometry() else 1.0
                    floating_net[sp] = floating_net.get(sp, 0.0) - st
            for j in range(rxn.getNumProducts()):
                pr = rxn.getProduct(j)
                sp = pr.getSpecies()
                if sp in floating_sp_set:
                    st = float(pr.getStoichiometry()) if pr.isSetStoichiometry() else 1.0
                    floating_net[sp] = floating_net.get(sp, 0.0) + st
            if not any(abs(v) > 1e-15 for v in floating_net.values()):
                return False, f"inert_zero_floating_stoichiometry:{rid}"
            added_rxn_records.append((rid, i, ast, local_p, floating_net))
        else:
            for mod_sp in declared_mods:
                if mod_sp not in used_syms:
                    return False, f"unused_declared_modifier:{rid}:{mod_sp}"

    # P0-4b: Net ODE cancellation check across subsets of newly added reactions
    # (catches opposite conversions with equal rates like `A -> B` and `B -> A` both at `0.5*A`!)
    if reject_inert and len(added_rxn_records) >= 2 and floating_sp_list:
        K_net = 8
        rng_net = np.random.default_rng(20261210)
        dyn_ar_net_targets = {sym for sym, _ in dyn_assignment_rules}
        shared_float_draws = [
            {
                sp: float(rng_net.uniform(0.37, 4.91))
                for sp in sorted(dynamic_scaffold_vars - dyn_ar_net_targets)
            }
            for _ in range(K_net)
        ]
        f_sp_idx = {sp: idx for idx, sp in enumerate(floating_sp_list)}
        F_mats: list[np.ndarray] = []
        rr_net: Any = None
        eval_all_ok = True

        for rid_a, r_idx_a, ast_a, lp_a, f_net_a in added_rxn_records:
            stoich_vec = np.zeros(len(floating_sp_list), dtype=np.float64)
            for sp_k, st_v in f_net_a.items():
                if sp_k in f_sp_idx:
                    stoich_vec[f_sp_idx[sp_k]] = float(st_v)
            rates_k = np.zeros(K_net, dtype=np.float64)
            for k_i, f_draw in enumerate(shared_float_draws):
                env_k = dict(comp_vals)
                env_k.update(fixed_species_vals)
                env_k.update(f_draw)
                env_k.update(lp_a)
                ar_net_ok = True
                if dyn_assignment_rules:
                    for _ar_p in range(len(dyn_assignment_rules) + 1):
                        ar_ch = False
                        for ar_sym, ar_math in dyn_assignment_rules:
                            ar_v = _eval_sbml_ast_numeric(ar_math, env_k, func_defs)
                            if ar_v is None or not math.isfinite(ar_v):
                                ar_net_ok = False
                                break
                            if ar_sym not in env_k or abs(ar_v - env_k[ar_sym]) > 1e-18:
                                ar_ch = True
                            env_k[ar_sym] = ar_v
                        if (not ar_net_ok) or (not ar_ch):
                            break
                vk = _eval_sbml_ast_numeric(ast_a, env_k, func_defs) if ar_net_ok else None
                if vk is None or not math.isfinite(vk):
                    if rr_net is None:
                        try:
                            rr_net = roadrunner.RoadRunner(cand_xml)
                        except Exception:
                            eval_all_ok = False
                            break
                    try:
                        for sp_d, val_d in f_draw.items():
                            rr_net.model[sp_d] = val_d
                        vk = float(rr_net.model.getReactionRates()[r_idx_a])
                    except Exception:
                        eval_all_ok = False
                        break
                rates_k[k_i] = float(vk)
            if not eval_all_ok:
                break
            F_mats.append(rates_k[:, None] * stoich_vec[None, :])

        if eval_all_ok and len(F_mats) == len(added_rxn_records):
            m_add = len(F_mats)
            subset_sizes = list(range(2, m_add + 1)) if m_add <= 10 else sorted({2, 3, m_add})
            for sub_sz in subset_sizes:
                for sub_idxs in itertools.combinations(range(m_add), sub_sz):
                    max_indiv = max(float(np.max(np.abs(F_mats[a]))) for a in sub_idxs)
                    net_mat = F_mats[sub_idxs[0]].copy()
                    for a in sub_idxs[1:]:
                        net_mat = net_mat + F_mats[a]
                    if float(np.max(np.abs(net_mat))) <= 1e-12 * max(1.0, max_indiv):
                        canc_ids = ",".join(added_rxn_records[a][0] for a in sub_idxs)
                        return False, f"inert_net_cancelling_reactions:{canc_ids}"

    return True, "ok"


# ---------------------------------------------------------------------------
# 7. Fresh Private 8-Intervention Hidden Panel & Strict Single-Submission Scorer
# ---------------------------------------------------------------------------

def generate_fresh_hidden_panel(
    truth_xml: str,
    partial_xml: str,
    sedml: SedmlSpec,
    model_id: str,
    secret_salt: str,
    n_target: int = 8,
    n_draws: int = 32,
    enforce_effective_disjointness: bool = False,
) -> dict[str, Any]:
    """
    Draws up to `n_draws` committed joint initial-condition interventions using a PRIVATE caller-supplied
    256-bit `secret_salt` (NEVER hardcoded in committed code!), EXCLUDING exact collisions with the public
    training action menu (including on the 1-floating-species model!), and keeps the first `n_target`
    truth-valid panels. When `enforce_effective_disjointness=True`, also verifies realized post-reset
    floating-species initial concentration tuples rounded to `1e-12` against baseline + all legal menu
    interventions and across accepted panel items. Fails closed (`RuntimeError`) if `< n_target` succeed!
    """
    if not secret_salt or len(secret_salt) < 16:
        raise ValueError("A non-empty private `secret_salt` (>=16 chars) is required for hidden panel generation")

    t_base = simulate_sbml(truth_xml, sedml)
    fids = list(t_base["floating_species"])
    base_ic = dict(t_base["initial_conc"])

    def _realized_ic_tuple(sim_res: dict[str, Any]) -> tuple[float, ...]:
        return tuple(round(float(sim_res["initial_conc"][s]), 12) for s in fids)

    # Collect exact training-menu override dicts to forbid collisions!
    menu = build_legal_action_menu(partial_xml, sedml)
    forbidden_vecs: list[dict[str, float]] = [dict(base_ic)]
    for act in menu:
        vec = dict(base_ic)
        vec.update(act["overrides"])
        forbidden_vecs.append(vec)

    training_realized_tuples: set[tuple[float, ...]] = set()
    if enforce_effective_disjointness:
        training_realized_tuples.add(_realized_ic_tuple(t_base))
        for act in menu:
            sim_act = simulate_sbml(truth_xml, sedml, initial_conc_overrides=act["overrides"])
            training_realized_tuples.add(_realized_ic_tuple(sim_act))

    def _collides_with_menu(ov: dict[str, float]) -> bool:
        for fv in forbidden_vecs:
            if all(abs(ov[s] - fv.get(s, 0.0)) <= 1e-9 * max(1.0, abs(ov[s]), abs(fv.get(s, 0.0))) for s in fids):
                return True
        return False

    seed_int = int.from_bytes(
        hashlib.sha256(f"{secret_salt}|{model_id}".encode("utf-8")).digest()[:8],
        byteorder="big",
        signed=False,
    )
    rng = np.random.default_rng(seed_int)

    valid_mask: list[bool] = []
    panel_overrides: list[dict[str, float]] = []
    panel_truth_concs: list[dict[str, np.ndarray]] = []
    seen_panel_tuples: set[tuple[float, ...]] = set()
    effective_disjoint_count = 0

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
            rtup = _realized_ic_tuple(sim_t)
            if enforce_effective_disjointness and (rtup in training_realized_tuples or rtup in seen_panel_tuples):
                valid_mask.append(False)
                continue
            valid_mask.append(True)
            panel_overrides.append(ov)
            panel_truth_concs.append(sim_t["conc"])
            seen_panel_tuples.add(rtup)
            if (not enforce_effective_disjointness) or (rtup not in training_realized_tuples):
                effective_disjoint_count += 1
            if len(panel_overrides) == n_target:
                break
        except Exception:
            valid_mask.append(False)

    if len(panel_overrides) < n_target:
        raise RuntimeError(
            f"Hidden panel admission failed on {model_id}: only {len(panel_overrides)}/{n_target} valid in {n_draws} draws"
        )

    secret_commit = hashlib.sha256(secret_salt.encode("utf-8")).hexdigest()
    panel_hash = hashlib.sha256(
        json.dumps({"secret_commitment": secret_commit, "model_id": model_id, "overrides": panel_overrides}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    item_condition_ids = [
        f"hidden_item_{k}_{hashlib.sha256(json.dumps(ov, sort_keys=True).encode('utf-8')).hexdigest()[:10]}"
        for k, ov in enumerate(panel_overrides)
    ]

    out_panel: dict[str, Any] = {
        "model_id": model_id,
        "secret_commitment_sha256": secret_commit,
        "n_target": n_target,
        "draws_attempted": len(valid_mask),
        "valid_mask": valid_mask,
        "panel_sha256": panel_hash,
        "truth_base_conc": t_base["conc"],
        "overrides": panel_overrides,
        "item_condition_ids": item_condition_ids,
        "truth_concs": panel_truth_concs,
    }
    if enforce_effective_disjointness:
        out_panel["training_menu_size"] = len(menu)
        out_panel["effective_disjoint_count"] = effective_disjoint_count
        out_panel["unique_realized_items"] = len(seen_panel_tuples)
    return out_panel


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
      - Explicitly records `valid_scaffold` directly from validator status (never inferred from substrings!).
      - Raw RMS and unrounded confusion-count F1 are preserved separately.
      - Every failed hidden-panel simulation incurs exact `1.0` for that item; all 8 item scores are preserved.
    """
    t_info = parse_sbml_structure(truth_xml)
    p_info = parse_sbml_structure(partial_xml)
    n_m_rpm = len(t_info["rpm_set"] - p_info["rpm_set"])
    n_m_rp = len(t_info["rp_set"] - p_info["rp_set"])
    n_items = len(hidden_panel["overrides"])

    def _hidden_item_cid(k: int, ov: dict[str, float]) -> str:
        if "items" in hidden_panel and k < len(hidden_panel["items"]) and isinstance(hidden_panel["items"][k], dict):
            if "condition_id" in hidden_panel["items"][k]:
                return str(hidden_panel["items"][k]["condition_id"])
        if "item_condition_ids" in hidden_panel and k < len(hidden_panel["item_condition_ids"]):
            return str(hidden_panel["item_condition_ids"][k])
        ov_digest = hashlib.sha256(json.dumps(ov, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        return f"hidden_item_{k}_{ov_digest}"

    def _fail_result(
        reason: str,
        valid_scaffold: bool,
        raw_rms: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "locked": pred_xml is not None,
            "valid_scaffold": bool(valid_scaffold),
            "baseline_runnable": False,
            "execution_ok": False,
            "failure_reason": reason,
            "primary_f1_with_mod": 0.0,
            "primary_f1_without_mod": 0.0,
            "primary_observe_smape": 1.0,
            "primary_heldout_smape": 1.0,
            "item_smapes": [1.0] * n_items,
            "hidden_item_statuses": [
                {
                    "item_idx": k,
                    "condition_id": _hidden_item_cid(k, ov),
                    "status": "baseline_or_scaffold_failed",
                    "smape": 1.0,
                }
                for k, ov in enumerate(hidden_panel["overrides"])
            ],
            "valid_hidden_items": 0,
            "failed_hidden_items": n_items,
            "raw_rms": raw_rms or {
                "num_missing_rpm": n_m_rpm,
                "num_missing_rp": n_m_rp,
                "rms_with_modifiers": {"tp": 0, "fp": 0, "fn": n_m_rpm, "precision": 0.0, "recall": 0.0, "f1": 0.0},
                "rms_without_modifiers": {"tp": 0, "fp": 0, "fn": n_m_rp, "precision": 0.0, "recall": 0.0, "f1": 0.0},
            },
        }

    if pred_xml is None:
        return _fail_result("no_locked_submission", valid_scaffold=False)

    ok_val, val_reason = validate_candidate_against_scaffold(partial_xml, pred_xml, reject_inert=reject_inert)
    if not ok_val:
        return _fail_result(val_reason, valid_scaffold=False)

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
        return _fail_result(f"baseline_sim_error:{type(exc).__name__}", valid_scaffold=True, raw_rms=rms)

    item_smapes: list[float] = []
    hidden_item_statuses: list[dict[str, Any]] = []
    valid_items = 0
    failed_items = 0
    for k, (ov, t_conc) in enumerate(zip(hidden_panel["overrides"], hidden_panel["truth_concs"])):
        item_cid = _hidden_item_cid(k, ov)
        try:
            p_sim = simulate_sbml(pred_xml, sedml, initial_conc_overrides=ov)
            smape_k = float(compute_trajectory_smape(t_conc, p_sim["conc"]))
            item_smapes.append(smape_k)
            valid_items += 1
            hidden_item_statuses.append({
                "item_idx": k,
                "condition_id": item_cid,
                "status": "ok",
                "smape": smape_k,
            })
        except Exception:
            item_smapes.append(1.0)
            failed_items += 1
            hidden_item_statuses.append({
                "item_idx": k,
                "condition_id": item_cid,
                "status": "sim_failed",
                "smape": 1.0,
            })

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
        "hidden_item_statuses": hidden_item_statuses,
        "valid_hidden_items": valid_items,
        "failed_hidden_items": failed_items,
        "raw_rms": rms,
    }


# ---------------------------------------------------------------------------
# 8. Clock 5-12 Independent Frozen Pilot-10 Evaluator & Full-Menu Shadow Audit
# ---------------------------------------------------------------------------

def _valid_sha256_hex(val: Any) -> str | None:
    """Returns canonical lowercase 64-char hex SHA-256 string or None if missing/malformed."""
    if not isinstance(val, str):
        return None
    s = val.strip().lower()
    if len(s) != 64 or any(ch not in "0123456789abcdef" for ch in s):
        return None
    return s


def _commitment_from_secret_file(secret_path: Path) -> tuple[bool, str | None]:
    """
    Loads & cross-verifies a private 256-bit secret JSON file.
    Returns `(file_present, verified_commitment_or_None)`:
      - Strict 64-char hex validation on BOTH `secret_hex` and `commitment_sha256`.
      - When `secret_hex` is present, recomputes `sha256(secret_hex)` and fails closed (`None`)
        if `commitment_sha256` is also present and disagrees (stale cached digest!).
    """
    if not secret_path.exists():
        return False, None
    try:
        data = json.loads(secret_path.read_text(encoding="utf-8"))
    except Exception:
        return True, None
    if not isinstance(data, dict):
        return True, None
    has_sec = "secret_hex" in data
    has_com = "commitment_sha256" in data
    sec_hex = _valid_sha256_hex(data.get("secret_hex")) if has_sec else None
    com_hex = _valid_sha256_hex(data.get("commitment_sha256")) if has_com else None
    if has_sec:
        if sec_hex is None:
            return True, None
        computed = hashlib.sha256(sec_hex.encode("utf-8")).hexdigest()
        if has_com and (com_hex is None or com_hex != computed):
            return True, None
        return True, computed
    if has_com:
        return True, com_hex
    return True, None


def _load_stage05_commitment_if_present() -> str | None:
    """Reads and cross-verifies the historical Stage 0.5 secret commitment SHA-256 if present on disk."""
    stage05_secret_path = PRIVATE_ORACLE_SECRET_DIR / "stage05_admission_panel_secret.json"
    sec_present, sec_com = _commitment_from_secret_file(stage05_secret_path)

    stage05_ev_path = (
        WORKTREE_ROOT
        / "workflow"
        / "03_diagnosis"
        / "batch_002_stage05_0llm_controls"
        / "evidence"
        / "scigym_stage05_0llm_controls.json"
    )
    pub_present = stage05_ev_path.exists()
    pub_com: str | None = None
    if pub_present:
        try:
            ev = json.loads(stage05_ev_path.read_text(encoding="utf-8"))
            if isinstance(ev, dict) and "hidden_panel_secret_commitment_sha256" in ev:
                pub_com = _valid_sha256_hex(ev.get("hidden_panel_secret_commitment_sha256"))
        except Exception:
            pub_com = None

    if sec_present:
        if sec_com is None:
            return None
        if pub_present and pub_com is not None and pub_com != sec_com:
            return None
        return sec_com
    return pub_com


def build_clock5_12_frozen_pilot_panels(
    instances: list[dict[str, Any]],
    split: dict[str, Any],
    manifest_path: Path | str | None = None,
) -> dict[str, Any]:
    """
    Builds the independent Clock 5-12 frozen Pilot-10 (10 x 8) evaluation panels:
      - Loads/creates fresh 256-bit secret `clock5_12_paired_eval_secret.json` outside Git.
      - Verifies `clock5_12_commitment != stage05_commitment` when Stage 0.5 commitment is present.
      - Enforces effective intervention disjointness against baseline + all legal menu actions
        by comparing realized post-reset floating-species initial concentration tuples rounded to `1e-12`.
      - Writes strictly PUBLIC manifest (commitment hash + 10 panel hashes + disjointness counts;
        NEVER secret hex or panel overrides!) to `manifest_path` if supplied.
    """
    secret_hex, clock5_12_commitment = load_or_create_private_panel_secret("clock5_12_paired_eval_secret.json")
    stage05_commitment = _load_stage05_commitment_if_present()
    if stage05_commitment is not None:
        assert clock5_12_commitment != stage05_commitment, (
            "Clock 5-12 paired evaluation secret commitment MUST differ from Stage 0.5 commitment!"
        )

    by_id = {x["model_id"]: x for x in instances}
    pilot_models = sorted(split["pilot_10"])
    panels_by_model: dict[str, dict[str, Any]] = {}

    for mid in pilot_models:
        inst = by_id[mid]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sedml = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
        panel = generate_fresh_hidden_panel(
            t_xml,
            p_xml,
            sedml,
            mid,
            secret_salt=secret_hex,
            n_target=8,
            n_draws=32,
            enforce_effective_disjointness=True,
        )
        if panel["effective_disjoint_count"] != 8 or panel["unique_realized_items"] != 8:
            raise RuntimeError(
                f"Effective intervention disjointness failed on {mid}: "
                f"disjoint={panel['effective_disjoint_count']}, unique={panel['unique_realized_items']}"
            )
        panels_by_model[mid] = panel

    manifest: dict[str, Any] = {
        "stage": "clock5_12_pilot10_frozen_panels",
        "secret_name": "clock5_12_paired_eval_secret.json",
        "secret_commitment_sha256": clock5_12_commitment,
        "stage05_commitment_checked": stage05_commitment is not None,
        "distinct_from_stage05_commitment": (
            (clock5_12_commitment != stage05_commitment) if stage05_commitment is not None else True
        ),
        "pilot_assignment_sha256": split["assignment_sha256"],
        "num_models": len(pilot_models),
        "n_target_per_model": 8,
        "total_hidden_items": sum(p["n_target"] for p in panels_by_model.values()),
        "total_effective_disjoint_items": sum(p["effective_disjoint_count"] for p in panels_by_model.values()),
        "panels": {
            mid: {
                "panel_sha256": panels_by_model[mid]["panel_sha256"],
                "n_target": panels_by_model[mid]["n_target"],
                "draws_attempted": panels_by_model[mid]["draws_attempted"],
                "training_menu_size": panels_by_model[mid]["training_menu_size"],
                "effective_disjoint_count": panels_by_model[mid]["effective_disjoint_count"],
                "unique_realized_items": panels_by_model[mid]["unique_realized_items"],
            }
            for mid in pilot_models
        },
    }
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()

    if manifest_path is not None:
        mpath = Path(manifest_path)
        if mpath.is_symlink():
            raise RuntimeError(f"Symlinked panel manifest path is forbidden: {mpath}")
        if mpath.exists():
            try:
                existing = json.loads(mpath.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Failed to parse existing frozen panel manifest {mpath}: {exc}") from exc
            if not isinstance(existing, dict):
                raise RuntimeError(f"Existing frozen panel manifest is not a JSON object: {mpath}")
            if existing.get("secret_commitment_sha256") != clock5_12_commitment:
                raise RuntimeError(
                    f"Frozen panel manifest secret_commitment_sha256 mismatch at {mpath}: "
                    f"existing={existing.get('secret_commitment_sha256')!r} != recomputed={clock5_12_commitment!r}"
                )
            if existing.get("pilot_assignment_sha256") != split["assignment_sha256"]:
                raise RuntimeError(f"Frozen panel manifest pilot_assignment_sha256 mismatch at {mpath}")
            ex_panels = existing.get("panels")
            if not isinstance(ex_panels, dict) or sorted(ex_panels.keys()) != pilot_models:
                raise RuntimeError(f"Frozen panel manifest model list mismatch at {mpath}")
            for mid in pilot_models:
                ex_entry = ex_panels.get(mid)
                if not isinstance(ex_entry, dict) or ex_entry.get("panel_sha256") != panels_by_model[mid]["panel_sha256"]:
                    raise RuntimeError(
                        f"Frozen panel manifest panel_sha256 mismatch on {mid} at {mpath}: "
                        f"existing={ex_entry.get('panel_sha256') if isinstance(ex_entry, dict) else None!r} != "
                        f"recomputed={panels_by_model[mid]['panel_sha256']!r}"
                    )
            if "manifest_sha256" not in existing or not isinstance(existing.get("manifest_sha256"), str):
                raise RuntimeError(f"Frozen panel manifest missing manifest_sha256 at {mpath}")
            ex_body = {k: v for k, v in existing.items() if k != "manifest_sha256"}
            rehashed_existing = hashlib.sha256(json.dumps(ex_body, sort_keys=True).encode("utf-8")).hexdigest()
            if existing["manifest_sha256"] != rehashed_existing:
                raise RuntimeError(
                    f"Frozen panel manifest internal digest mismatch at {mpath}: "
                    f"declared={existing['manifest_sha256']!r} != actual={rehashed_existing!r}"
                )
            if existing["manifest_sha256"] != manifest["manifest_sha256"] or existing != manifest:
                raise RuntimeError(
                    f"Frozen panel manifest content mismatch at {mpath}: "
                    f"existing_sha={existing['manifest_sha256']!r} != recomputed_sha={manifest['manifest_sha256']!r}"
                )
        else:
            mpath.parent.mkdir(parents=True, exist_ok=True)
            with mpath.open("x", encoding="utf-8") as mf:
                mf.write(json.dumps(manifest, indent=2, sort_keys=True))

    return {
        "secret_commitment_sha256": clock5_12_commitment,
        "panels_by_model": panels_by_model,
        "manifest": manifest,
    }


def shadow_check_pilot_action_menu_against_truth(
    instances: list[dict[str, Any]],
    split: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluator-only preflight soundness audit: privately simulates ALL legal menu actions for every
    target model against `truth.xml` (with `require_jitter=True`) and runs ALL THREE hard T- checks
    (`StoichiometricConservationCliff` + `PerturbationCausalConeCliff` + `check_stoichiometric_subspace_feasibility`),
    verifying `0` false vetoes across conservation, causal cone, and signed flux cone!
    """
    from hegel_v2_scigym.tminus_certificates import (
        certify_perturbation_causal_cone_cliff,
        certify_stoichiometric_conservation_cliff,
        check_stoichiometric_subspace_feasibility,
    )

    by_id = {x["model_id"]: x for x in instances}
    pilot_models = sorted(split["pilot_10"])

    total_actions_checked = 0
    cons_false_vetoes = 0
    causal_false_vetoes = 0
    cone_false_vetoes = 0
    cons_denominators = {
        "eligible": 0,
        "tested": 0,
        "abstained": 0,
        "vacuous": 0,
        "nonvacuous_tested": 0,
        "vetoed": 0,
    }
    causal_denominators = {
        "eligible": 0,
        "tested": 0,
        "abstained": 0,
        "vacuous": 0,
        "nonvacuous_tested": 0,
        "vetoed": 0,
    }
    cone_denominators = {
        "eligible": 0,
        "tested": 0,
        "untested": 0,
        "windows_tested": 0,
        "vetoed": 0,
    }
    per_model: list[dict[str, Any]] = []

    for mid in pilot_models:
        inst = by_id[mid]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sedml = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))

        b_truth = ExperimentBroker(
            t_xml,
            p_xml,
            sedml,
            budget=NumericalBudget(max_perts=max(1, len(build_legal_action_menu(p_xml, sedml)))),
        )
        base_t = b_truth.get_baseline()
        t_perts = []
        actions_here = 0
        for act in b_truth.action_menu:
            ob = b_truth.request_perturbation(act["condition_id"])
            if ob is not None:
                actions_here += 1
                t_perts.append((act["species"], act["condition_id"], ob))
        total_actions_checked += actions_here

        tc_cons = certify_stoichiometric_conservation_cliff(t_xml, b_truth.observations, require_jitter=True)
        tc_caus = certify_perturbation_causal_cone_cliff(
            t_xml,
            base_t,
            t_perts,
            species_numerical_jitter=b_truth.jitter_by_cid["baseline"],
            pert_numerical_jitters=b_truth.jitter_by_cid,
            require_jitter=True,
        )
        tc_cone = check_stoichiometric_subspace_feasibility(t_xml, b_truth.observations)

        if tc_cons["refuted"] or tc_cons["vetoed_invariants"] > 0:
            cons_false_vetoes += max(1, int(tc_cons["vetoed_invariants"]))
        if tc_caus["refuted"] or tc_caus["vetoed_pairs"] > 0:
            causal_false_vetoes += max(1, int(tc_caus["vetoed_pairs"]))
        if tc_cone["refuted"]:
            cone_false_vetoes += 1

        cons_nonvac = max(0, int(tc_cons["tested_invariants"]) - int(tc_cons["vacuous_invariants"]))
        caus_nonvac = max(0, int(tc_caus["tested_pairs"]) - int(tc_caus["vacuous_pairs"]))

        cons_denominators["eligible"] += int(tc_cons["eligible_invariants"])
        cons_denominators["tested"] += int(tc_cons["tested_invariants"])
        cons_denominators["abstained"] += int(tc_cons["abstained_invariants"])
        cons_denominators["vacuous"] += int(tc_cons["vacuous_invariants"])
        cons_denominators["nonvacuous_tested"] += cons_nonvac
        cons_denominators["vetoed"] += int(tc_cons["vetoed_invariants"])

        causal_denominators["eligible"] += int(tc_caus["eligible_pairs"])
        causal_denominators["tested"] += int(tc_caus["tested_pairs"])
        causal_denominators["abstained"] += int(tc_caus["abstained_pairs"])
        causal_denominators["vacuous"] += int(tc_caus["vacuous_pairs"])
        causal_denominators["nonvacuous_tested"] += caus_nonvac
        causal_denominators["vetoed"] += int(tc_caus["vetoed_pairs"])

        if tc_cone["applicable"]:
            cone_denominators["eligible"] += 1
            if tc_cone["status"] == "untested":
                cone_denominators["untested"] += 1
            else:
                cone_denominators["tested"] += 1
                cone_denominators["windows_tested"] += int(tc_cone["windows_tested"])
            if tc_cone["refuted"]:
                cone_denominators["vetoed"] += 1

        per_model.append({
            "model_id": mid,
            "menu_actions_total": len(b_truth.action_menu),
            "menu_actions_checked": actions_here,
            "cons_refuted": bool(tc_cons["refuted"]),
            "causal_refuted": bool(tc_caus["refuted"]),
            "cone_refuted": bool(tc_cone["refuted"]),
            "cons_tested": int(tc_cons["tested_invariants"]),
            "cons_nonvacuous": cons_nonvac,
            "causal_tested": int(tc_caus["tested_pairs"]),
            "causal_nonvacuous": caus_nonvac,
            "causal_abstained": int(tc_caus["abstained_pairs"]),
            "cone_windows_tested": int(tc_cone["windows_tested"]),
        })

    if cons_false_vetoes != 0 or causal_false_vetoes != 0 or cone_false_vetoes != 0:
        raise AssertionError(
            f"Full-menu truth shadow check detected false vetoes: "
            f"cons={cons_false_vetoes}, causal={causal_false_vetoes}, cone={cone_false_vetoes}"
        )

    return {
        "models_checked": len(pilot_models),
        "total_actions_checked": total_actions_checked,
        "cons_false_vetoes": cons_false_vetoes,
        "causal_false_vetoes": causal_false_vetoes,
        "cone_false_vetoes": cone_false_vetoes,
        "flux_cone_false_vetoes": cone_false_vetoes,
        "cons_denominators": cons_denominators,
        "causal_denominators": causal_denominators,
        "cone_denominators": cone_denominators,
        "flux_cone_denominators": cone_denominators,
        "per_model": per_model,
    }


# ---------------------------------------------------------------------------
# 9. Hegel v2.1 Frozen Whole-Family `10A / 10B / Final-15` Source Split & Eval Panels
# ---------------------------------------------------------------------------

def build_frozen_v21_source_split(
    instances: list[dict[str, Any]],
    target_10b_size: int = 10,
) -> dict[str, Any]:
    """
    Outcome-independent whole-family v2.1 Source split (`03_web_diagnosis.md` Q3):
      - Keeps `pilot_10a` (`build_frozen_pilot_split_v1(instances)["pilot_10"]`, 10 models) fixed.
      - Partitions `remaining_25` into intact public family groups `pilot_10b` (10 models) and
        `final_15` (15 models) using domain-separated SHA-256 hash order (`V21_SPLIT_SALT`)
        balanced across public floating-species strata (`1-3`, `4-5`, `>=6`).
      - Asserts ZERO family overlap and ZERO model overlap across `pilot_10a`, `pilot_10b`, and `final_15`.
    """
    fg = build_public_family_groups(instances)
    sp_10a = build_frozen_pilot_split_v1(instances)
    pilot_10a = list(sp_10a["pilot_10"])
    rem_25 = list(sp_10a["remaining_25"])
    rem_fam_set = set(sp_10a["remaining_families"])

    rem_fams = [f for f in fg["families"] if f["family_id"] in rem_fam_set]
    total_rem_models = sum(int(f["size"]) for f in rem_fams)
    if total_rem_models < target_10b_size:
        raise ValueError(f"Insufficient remaining models ({total_rem_models}) for target_10b_size={target_10b_size}")

    def _v21_fam_hash(fid: str) -> str:
        return hashlib.sha256(f"{V21_SPLIT_SALT}|{fid}".encode("utf-8")).hexdigest()

    ordered_rem_fams = sorted(rem_fams, key=lambda f: (_v21_fam_hash(f["family_id"]), f["family_id"]))

    # Compute largest-remainder proportional stratum targets for `pilot_10b`
    strata_keys = ("1-3", "4-5", ">=6")
    rem_strata_totals = {
        s: sum(int(f["strata_counts"][s]) for f in ordered_rem_fams)
        for s in strata_keys
    }
    raw_quotas = {s: (rem_strata_totals[s] * target_10b_size) / max(1, total_rem_models) for s in strata_keys}
    floor_quotas = {s: int(math.floor(raw_quotas[s])) for s in strata_keys}
    shortfall = target_10b_size - sum(floor_quotas.values())
    rem_order = sorted(strata_keys, key=lambda s: (-(raw_quotas[s] - floor_quotas[s]), s))
    for k_i in range(shortfall):
        floor_quotas[rem_order[k_i]] += 1
    target_vec = (floor_quotas["1-3"], floor_quotas["4-5"], floor_quotas[">=6"])

    # Exact whole-family DFS in deterministic SHA-256 hash order (minimizing L1 stratum deviation, 0 on Source-35!)
    n_f = len(ordered_rem_fams)
    best_l1: int | None = None
    best_indices: tuple[int, ...] | None = None

    def _dfs_10b(idx: int, cur_n: int, c0: int, c1: int, c2: int, picked: list[int]) -> None:
        nonlocal best_l1, best_indices
        if best_l1 == 0:
            return
        if cur_n == target_10b_size:
            l1 = abs(c0 - target_vec[0]) + abs(c1 - target_vec[1]) + abs(c2 - target_vec[2])
            cand_tup = tuple(picked)
            if best_l1 is None or l1 < best_l1 or (l1 == best_l1 and (best_indices is None or cand_tup < best_indices)):
                best_l1 = l1
                best_indices = cand_tup
            return
        if idx == n_f or cur_n > target_10b_size:
            return
        # Prune if remaining families cannot reach target_10b_size
        max_avail = sum(int(ordered_rem_fams[j]["size"]) for j in range(idx, n_f))
        if cur_n + max_avail < target_10b_size:
            return
        f = ordered_rem_fams[idx]
        sc = f["strata_counts"]
        picked.append(idx)
        _dfs_10b(idx + 1, cur_n + int(f["size"]), c0 + int(sc["1-3"]), c1 + int(sc["4-5"]), c2 + int(sc[">=6"]), picked)
        picked.pop()
        _dfs_10b(idx + 1, cur_n, c0, c1, c2, picked)

    _dfs_10b(0, 0, 0, 0, 0, [])
    if best_indices is None:
        raise RuntimeError(f"Unable to partition remaining families into whole-family subset of size {target_10b_size}")

    picked_set = set(best_indices)
    fams_10b = [ordered_rem_fams[i] for i in range(n_f) if i in picked_set]
    fams_15 = [ordered_rem_fams[i] for i in range(n_f) if i not in picked_set]

    pilot_10b = sorted(m for f in fams_10b for m in f["members"])
    final_15 = sorted(m for f in fams_15 for m in f["members"])

    fam_10a = {fg["model_to_family"][m] for m in pilot_10a}
    fam_10b = {fg["model_to_family"][m] for m in pilot_10b}
    fam_15 = {fg["model_to_family"][m] for m in final_15}

    assert len(fam_10a & fam_10b) == 0, "Family overlap between pilot_10a and pilot_10b!"
    assert len(fam_10a & fam_15) == 0, "Family overlap between pilot_10a and final_15!"
    assert len(fam_10b & fam_15) == 0, "Family overlap between pilot_10b and final_15!"
    assert len(set(pilot_10a) & set(pilot_10b)) == 0
    assert len(set(pilot_10a) & set(final_15)) == 0
    assert len(set(pilot_10b) & set(final_15)) == 0
    assert sorted(pilot_10b + final_15) == rem_25
    assert len(pilot_10b) == target_10b_size
    assert len(final_15) == total_rem_models - target_10b_size

    # Verify every public family is assigned in whole to a single partition
    for fam in fg["families"]:
        f_members = set(fam["members"])
        in_a = bool(f_members & set(pilot_10a))
        in_b = bool(f_members & set(pilot_10b))
        in_f = bool(f_members & set(final_15))
        assert (int(in_a) + int(in_b) + int(in_f)) == 1, f"Family {fam['family_id']} split across partitions!"

    payload: dict[str, Any] = {
        "salt": V21_SPLIT_SALT,
        "pilot_10a_salt": PILOT_ASSIGNMENT_SALT,
        "pilot_10a_assignment_sha256": sp_10a["assignment_sha256"],
        "pilot_10a": pilot_10a,
        "pilot_10": pilot_10a,
        "fold_a_5": list(sp_10a["fold_a_5"]),
        "fold_b_5": list(sp_10a["fold_b_5"]),
        "pilot_10b": pilot_10b,
        "final_15": final_15,
        "remaining_25": rem_25,
        "pilot_10a_families": sorted(fam_10a),
        "pilot_10b_families": sorted(fam_10b),
        "final_15_families": sorted(fam_15),
        "model_to_family": dict(fg["model_to_family"]),
        "strata_counts_pilot_10a": dict(sp_10a["strata_counts_pilot"]),
        "strata_counts_pilot_10b": {
            s: sum(1 for m in pilot_10b if fg["model_meta"][m]["stratum"] == s)
            for s in strata_keys
        },
        "strata_counts_final_15": {
            s: sum(1 for m in final_15 if fg["model_meta"][m]["stratum"] == s)
            for s in strata_keys
        },
        "target_strata_pilot_10b": {s: target_vec[idx] for idx, s in enumerate(strata_keys)},
        "strata_l1_deviation_10b": int(best_l1 or 0),
        "zero_family_overlap": True,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    payload["assignment_sha256"] = digest
    payload["v21_split_sha256"] = digest
    return payload


def _load_clock5_12_v20_commitment_if_present() -> str | None:
    """Reads and cross-verifies the historical Clock 5-12 v2.0 Pilot-10A secret commitment SHA-256 if present on disk."""
    v20_secret_path = PRIVATE_ORACLE_SECRET_DIR / "clock5_12_paired_eval_secret.json"
    sec_present, sec_com = _commitment_from_secret_file(v20_secret_path)

    v20_manifest_path = (
        WORKTREE_ROOT
        / "workflow"
        / "04_execution"
        / "clock5_12_pilot10"
        / "frozen_pilot10_panel_manifest.json"
    )
    pub_present = v20_manifest_path.exists()
    pub_com: str | None = None
    if pub_present:
        try:
            mf = json.loads(v20_manifest_path.read_text(encoding="utf-8"))
            if isinstance(mf, dict) and "secret_commitment_sha256" in mf:
                pub_com = _valid_sha256_hex(mf.get("secret_commitment_sha256"))
        except Exception:
            pub_com = None

    if sec_present:
        if sec_com is None:
            return None
        if pub_present and pub_com is not None and pub_com != sec_com:
            return None
        return sec_com
    return pub_com


def build_v21_frozen_eval_panels(
    instances: list[dict[str, Any]],
    split_manifest: dict[str, Any],
    secret_name: str = "clock5_12_v21_paired_eval_secret.json",
    manifest_path: Path | str | None = None,
    splits_to_build: tuple[str, ...] = ("pilot_10b", "final_15"),
    n_target: int = 8,
    n_draws: int = 32,
) -> dict[str, Any]:
    """
    Generates fresh 256-bit independent paired hidden evaluation panels for `pilot_10b` and `final_15`:
      - Loads/creates CSPRNG 256-bit secret `secret_name` strictly outside tracked Git.
      - Verifies secret commitment is distinct from BOTH Stage 0.5 AND Clock 5-12 v2.0 secrets!
      - Enforces effective intervention disjointness (`enforce_effective_disjointness=True`) against
        baseline + all legal public action-menu interventions on every model.
      - Writes/verifies strictly PUBLIC commitment manifest (zero secret hex, zero panel overrides!)
        at `manifest_path` when supplied.
    """
    secret_hex, v21_commitment = load_or_create_private_panel_secret(secret_name)
    stage05_commitment = _load_stage05_commitment_if_present()
    v20_commitment = _load_clock5_12_v20_commitment_if_present()

    if stage05_commitment is not None:
        assert v21_commitment != stage05_commitment, (
            "v2.1 paired evaluation secret commitment MUST differ from Stage 0.5 commitment!"
        )
    if v20_commitment is not None:
        assert v21_commitment != v20_commitment, (
            "v2.1 paired evaluation secret commitment MUST differ from Clock 5-12 v2.0 commitment!"
        )

    by_id = {x["model_id"]: x for x in instances}
    target_models: list[str] = []
    split_membership: dict[str, str] = {}
    for sp_key in splits_to_build:
        for mid in sorted(split_manifest.get(sp_key, [])):
            if mid not in split_membership:
                target_models.append(mid)
                split_membership[mid] = sp_key
    target_models.sort()

    panels_by_model: dict[str, dict[str, Any]] = {}
    for mid in target_models:
        inst = by_id[mid]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sedml = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
        panel = generate_fresh_hidden_panel(
            t_xml,
            p_xml,
            sedml,
            mid,
            secret_salt=secret_hex,
            n_target=n_target,
            n_draws=n_draws,
            enforce_effective_disjointness=True,
        )
        if panel["effective_disjoint_count"] != n_target or panel["unique_realized_items"] != n_target:
            raise RuntimeError(
                f"v2.1 effective intervention disjointness failed on {mid}: "
                f"disjoint={panel['effective_disjoint_count']}, unique={panel['unique_realized_items']}"
            )
        panels_by_model[mid] = panel

    split_sha = str(split_manifest.get("v21_split_sha256", split_manifest.get("assignment_sha256", "")))
    manifest: dict[str, Any] = {
        "stage": "clock5_12_v21_frozen_panels",
        "secret_name": secret_name,
        "secret_commitment_sha256": v21_commitment,
        "stage05_commitment_checked": stage05_commitment is not None,
        "distinct_from_stage05_commitment": (
            (v21_commitment != stage05_commitment) if stage05_commitment is not None else False
        ),
        "clock5_12_v20_commitment_checked": v20_commitment is not None,
        "distinct_from_clock5_12_v20_commitment": (
            (v21_commitment != v20_commitment) if v20_commitment is not None else False
        ),
        "v21_split_sha256": split_sha,
        "splits_included": list(splits_to_build),
        "num_models": len(target_models),
        "n_target_per_model": n_target,
        "total_hidden_items": sum(p["n_target"] for p in panels_by_model.values()),
        "total_effective_disjoint_items": sum(p["effective_disjoint_count"] for p in panels_by_model.values()),
        "panels": {
            mid: {
                "split": split_membership[mid],
                "panel_sha256": panels_by_model[mid]["panel_sha256"],
                "n_target": panels_by_model[mid]["n_target"],
                "draws_attempted": panels_by_model[mid]["draws_attempted"],
                "training_menu_size": panels_by_model[mid]["training_menu_size"],
                "effective_disjoint_count": panels_by_model[mid]["effective_disjoint_count"],
                "unique_realized_items": panels_by_model[mid]["unique_realized_items"],
            }
            for mid in target_models
        },
    }
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()

    if manifest_path is not None:
        mpath = Path(manifest_path)
        if mpath.is_symlink():
            raise RuntimeError(f"Symlinked v2.1 panel manifest path is forbidden: {mpath}")
        if mpath.exists():
            existing = json.loads(mpath.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                raise RuntimeError(f"Existing v2.1 panel manifest is not a JSON object: {mpath}")
            ex_body = {k: v for k, v in existing.items() if k != "manifest_sha256"}
            rehashed = hashlib.sha256(json.dumps(ex_body, sort_keys=True).encode("utf-8")).hexdigest()
            if existing.get("manifest_sha256") != rehashed or existing != manifest:
                raise RuntimeError(
                    f"Frozen v2.1 panel manifest mismatch at {mpath}: "
                    f"existing={existing.get('manifest_sha256')!r} != recomputed={manifest['manifest_sha256']!r}"
                )
        else:
            mpath.parent.mkdir(parents=True, exist_ok=True)
            with mpath.open("x", encoding="utf-8") as mf:
                mf.write(json.dumps(manifest, indent=2, sort_keys=True))

    return {
        "secret_commitment_sha256": v21_commitment,
        "panels_by_model": panels_by_model,
        "pilot_10b_panels": {
            mid: panels_by_model[mid]
            for mid in sorted(split_manifest.get("pilot_10b", []))
            if mid in panels_by_model
        },
        "final_15_panels": {
            mid: panels_by_model[mid]
            for mid in sorted(split_manifest.get("final_15", []))
            if mid in panels_by_model
        },
        "manifest": manifest,
    }
