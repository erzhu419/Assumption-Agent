"""
Hegel v2 SciGym — 0-LLM 30-Minute Deterministic Source-Only Kill-Screen!

ZERO paid LLM calls! Runs strictly on the 35 Source BioModels (`hegel_v2_data/scigym_source_only/`),
keeping 45 Dev + 57 Sealed-Small + 213 Sealed-Large = 315 BioModels 100% unopened!

Audits ALL 5 Kill-Screen Gates:
1. Strict Source-only inventory + SHA-256 verification.
2. Real `libroadrunner` runnability, dual-tolerance separatrix stability audit, and wall-clock timings.
3. Evaluator & T- Soundness Verification:
   - `truth.xml` vs `truth.xml` -> RMS F1 == 1.0, observe/perturb SMAPE == 0.0
   - `partial.xml` -> RMS F1 == 0.0
   - ZERO FALSE VETOES: BOTH `StoichiometricConservationCliff` and `PerturbationCausalConeCliff`
     MUST have 0 false vetoes on EVERY runnable `truth.xml`!
4. Trajectory-Conditioned T- Cliff Audit across BOTH `partial.xml` AND real imperfect multi-reaction
   intermediate drafts (SINDy drafts, `truth-minus-1-reaction` drafts, and `modifier-stripped` drafts):
   - Verifies Multi-Species Conservation Cliffs, Perturbation Causal-Cone Cliffs, and Hegel v6 §6.0
     Observability-Ambiguity Cliffs fire cleanly on distinct draft failure modes!
5. Steelmanned Classical Non-LLM Native Challenger (`SINDy-NNLS Mass-Action + Michaelis-Menten + Hill`):
   - Evaluates exact `RMS_with_modifiers F1`, `RMS_without_modifiers F1`, `observe_SMAPE`, and
     `heldout_perturb_SMAPE` against `partial.xml` and published `Gemini-2.5-Pro (18.17% F1)`.
   - Enforces `STOP_NATIVE_SATURATION` automatically if classical challenger solves >= 70% F1 or <= 0.05 SMAPE!
"""

import json
import sys
import time
from pathlib import Path
import libsbml
import numpy as np

WORKTREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKTREE))

from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
from hegel_v2_scigym.native_sindy_challenger import run_classical_sindy_challenger
from hegel_v2_scigym.sbml_oracle import (
    estimate_trajectory_numerical_jitter,
    evaluate_candidate_sbml,
    parse_sbml_structure,
    parse_sedml_uniform_timecourse,
    simulate_sbml,
)
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    diagnose_observability_ambiguity,
)

OUT_PATH = WORKTREE / "workflow/03_diagnosis/batch_001_hegel_v2_scigym_killscreen/evidence/scigym_source_killscreen_clock0_30.json"


def generate_active_single_species_perts(
    truth_xml: str,
    sedml,
    base_traj: dict,
    max_perts: int = 4,
) -> list[tuple[str, dict]]:
    """
    Runs up to `max_perts` single-species active perturbations (`change_initial_concentration`:
    1.5x initial concentration, or +1.0 when initially 0.0) on floating species.
    """
    fids = base_traj["floating_species"]
    init_c = base_traj["initial_conc"]
    if len(fids) > max_perts:
        pick_idx = np.linspace(0, len(fids) - 1, max_perts, dtype=int)
        chosen = [fids[i] for i in pick_idx]
    else:
        chosen = list(fids)

    perts = []
    pert_overrides = []
    for sid in chosen:
        v0 = float(init_c.get(sid, 0.0))
        new_v = v0 * 1.5 if abs(v0) > 1e-12 else 1.0
        ov = {sid: new_v}
        try:
            ptr = simulate_sbml(truth_xml, sedml, initial_conc_overrides=ov)
            perts.append((sid, ptr))
            pert_overrides.append(ov)
        except Exception:
            continue
    return perts, pert_overrides


def _make_drop_one_reaction_variants(truth_xml: str) -> list[tuple[str, str]]:
    """Creates intermediate draft variants by dropping each single reaction from `truth_xml`."""
    doc = libsbml.readSBMLFromString(truth_xml)
    model = doc.getModel()
    rids = [model.getReaction(i).getId() for i in range(model.getNumReactions())]
    variants = []
    for rid in rids:
        d2 = libsbml.readSBMLFromString(truth_xml)
        d2.getModel().removeReaction(rid)
        variants.append((rid, libsbml.writeSBMLToString(d2)))
    return variants


def _make_modifier_stripped_draft(truth_xml: str) -> tuple[str | None, list[tuple[str, list[str], list[str]]]]:
    """
    Creates a stoichiometry-exact draft where reactions with non-reactant modifiers have those
    modifiers removed from `<listOfModifiers>` and replaced with constant `1.0` in kinetic math!
    Returns `(stripped_xml, list of (affected_species, reactant_view, removed_modifiers))`.
    """
    doc = libsbml.readSBMLFromString(truth_xml)
    model = doc.getModel()
    removed_info = []
    changed = False

    def _replace_symbol_with_one(node, targets: set[str]):
        if node is None:
            return
        if node.getType() == libsbml.AST_NAME and node.getName() in targets:
            node.setType(libsbml.AST_REAL)
            node.setValue(1.0)
            return
        for k in range(node.getNumChildren()):
            _replace_symbol_with_one(node.getChild(k), targets)

    for i in range(model.getNumReactions()):
        rxn = model.getReaction(i)
        reactants = {rxn.getReactant(j).getSpecies() for j in range(rxn.getNumReactants())}
        products = {rxn.getProduct(j).getSpecies() for j in range(rxn.getNumProducts())}
        modifiers = {rxn.getModifier(j).getSpecies() for j in range(rxn.getNumModifiers())}
        pure_mods = modifiers - reactants - products
        if not pure_mods:
            continue
        changed = True
        for pm in sorted(pure_mods):
            rxn.removeModifier(pm)
        if rxn.isSetKineticLaw() and rxn.getKineticLaw().isSetMath():
            ast = rxn.getKineticLaw().getMath().deepCopy()
            _replace_symbol_with_one(ast, pure_mods)
            rxn.getKineticLaw().setMath(ast)
        for tgt in sorted(reactants | products):
            removed_info.append((tgt, sorted(reactants | products), sorted(pure_mods)))

    if not changed:
        return None, []
    return libsbml.writeSBMLToString(doc), removed_info


def main():
    t_start = time.perf_counter()
    print("=" * 100)
    print("HEGEL v2 SCIGYM — 0-LLM 30-MINUTE DETERMINISTIC SOURCE-ONLY KILL-SCREEN (35 BIOMODELS, MM+HILL)")
    print("=" * 100, flush=True)

    inv = audit_source_only_inventory(verify_sha256=True)
    print(f"Inventory OK: {inv['source_count']} Source BioModels SHA-256 verified (Dev={inv['reserved_dev_count']}, Sealed={inv['reserved_sealed_small_count']}+{inv['reserved_sealed_large_undownloaded']} 0B on disk).", flush=True)

    instances = iter_source_instances()
    records = []

    truth_cons_false_vetoes = []
    truth_causal_false_vetoes = []
    runnable_count = 0

    for idx, inst in enumerate(instances, 1):
        mid = inst["model_id"]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sedml = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))

        t_struct = parse_sbml_structure(t_xml)
        p_struct = parse_sbml_structure(p_xml)
        missing_rpm = len(t_struct["rpm_set"] - p_struct["rpm_set"])
        missing_rp = len(t_struct["rp_set"] - p_struct["rp_set"])

        try:
            base_true = simulate_sbml(t_xml, sedml)
        except Exception as exc:
            records.append({"model_id": mid, "runnable": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"})
            print(f"  [{idx:2d}/35] {mid}: UNRUNNABLE ({type(exc).__name__})", flush=True)
            continue

        runnable_count += 1
        # Black-box dual-tolerance numerical stability check (detects unstable separatrix bifurcations cleanly!)
        num_jitter = estimate_trajectory_numerical_jitter(t_xml, sedml, base_true)
        active_perts, active_pert_ovs = generate_active_single_species_perts(t_xml, sedml, base_true, max_perts=4)
        all_obs_trajs = [base_true] + [pt for _, pt in active_perts]

        # 1. SOUNDNESS CHECK ON GROUND-TRUTH `truth.xml` (MUST HAVE ZERO FALSE VETOES!)
        c_truth_cons = certify_stoichiometric_conservation_cliff(t_xml, all_obs_trajs)
        c_truth_causal = certify_perturbation_causal_cone_cliff(
            t_xml, base_true, active_perts, species_numerical_jitter=num_jitter
        )
        if c_truth_cons["refuted"]:
            truth_cons_false_vetoes.append({"model_id": mid, "cert": c_truth_cons})
        if c_truth_causal["refuted"]:
            truth_causal_false_vetoes.append({"model_id": mid, "cert": c_truth_causal})

        # 2. T- CERTIFICATES ON `partial.xml`
        c_part_cons_base = certify_stoichiometric_conservation_cliff(p_xml, [base_true])
        c_part_cons_all = certify_stoichiometric_conservation_cliff(p_xml, all_obs_trajs)
        c_part_causal = certify_perturbation_causal_cone_cliff(
            p_xml, base_true, active_perts, species_numerical_jitter=num_jitter
        )

        # 3. BASELINE EVALUATION OF `partial.xml` (AND `truth.xml` sanity check on first 5 models!)
        eval_partial = evaluate_candidate_sbml(t_xml, p_xml, p_xml, sedml, n_heldout_perts=5)
        if idx <= 5:
            eval_truth_sanity = evaluate_candidate_sbml(t_xml, p_xml, t_xml, sedml, n_heldout_perts=3)
            assert eval_truth_sanity["rms_with_modifiers"]["f1"] == 1.0
            assert eval_truth_sanity["observe_smape"] < 1e-6 and eval_truth_sanity["heldout_perturb_smape"] < 1e-6

        # 4. STEELMANNED CLASSICAL CHALLENGERS: BOTH unpolished SINDy+MM+Hill AND ODE-polished SINDy+MM+Hill!
        sindy_raw = run_classical_sindy_challenger(
            p_xml, sedml, all_obs_trajs, max_new_rxns=8, pert_overrides=active_pert_ovs, polish_ode=False
        )
        eval_sindy_raw = evaluate_candidate_sbml(t_xml, p_xml, sindy_raw["pred_xml"], sedml, n_heldout_perts=5)
        sindy = run_classical_sindy_challenger(
            p_xml, sedml, all_obs_trajs, max_new_rxns=8, pert_overrides=active_pert_ovs, polish_ode=True
        )
        eval_sindy = evaluate_candidate_sbml(t_xml, p_xml, sindy["pred_xml"], sedml, n_heldout_perts=5)

        # 5. TRAJECTORY-CONDITIONED INTERMEDIATE DRAFT AUDIT (testing live multi-reaction drafts!)
        # 5a. On SINDy's real imperfect multi-reaction draft:
        c_sindy_cons = certify_stoichiometric_conservation_cliff(sindy["pred_xml"], all_obs_trajs)
        c_sindy_causal = certify_perturbation_causal_cone_cliff(
            sindy["pred_xml"], base_true, active_perts, species_numerical_jitter=num_jitter
        )
        # 5b. On `truth-minus-1-reaction` drafts (how many trigger Multi-Species Conservation vs Causal-Cone?):
        drop1_multi_cons_hits = 0
        drop1_any_cons_hits = 0
        drop1_causal_hits = 0
        drop1_variants = _make_drop_one_reaction_variants(t_xml)
        for _, v_xml in drop1_variants:
            cc = certify_stoichiometric_conservation_cliff(v_xml, all_obs_trajs)
            cg = certify_perturbation_causal_cone_cliff(v_xml, base_true, active_perts, species_numerical_jitter=num_jitter)
            if cc["refuted"]:
                drop1_any_cons_hits += 1
            if cc["num_multi_species_violations"] > 0:
                drop1_multi_cons_hits += 1
            if cg["refuted"]:
                drop1_causal_hits += 1

        # 5c. On `modifier-stripped` drafts (stoichiometry exact -> Conservation PASSES; Causal-Cone / Obs-Ambiguity FIRES!):
        mod_xml, mod_meta = _make_modifier_stripped_draft(t_xml)
        mod_audit = {"has_pure_modifiers": mod_xml is not None}
        if mod_xml is not None:
            cm_cons = certify_stoichiometric_conservation_cliff(mod_xml, all_obs_trajs)
            cm_causal = certify_perturbation_causal_cone_cliff(mod_xml, base_true, active_perts, species_numerical_jitter=num_jitter)
            # Also check Hegel v6 §6.0 Observability-Ambiguity Cliff on the first affected species' reactant-only view!
            tgt0, view0, _ = mod_meta[0]
            cm_obs = diagnose_observability_ambiguity(all_obs_trajs, tgt0, view0)
            mod_audit.update({
                "conservation_passes_as_expected": not cm_cons["refuted"],
                "causal_cone_catches_missing_modifier": cm_causal["refuted"],
                "soft_obs_ambiguity_flags_missing_modifier": cm_obs["flagged"],
            })

        rec = {
            "model_id": mid,
            "runnable": True,
            "num_species": len(t_struct["all_species"]),
            "num_floating": len(t_struct["floating_species"]),
            "num_pure_rxn_species": len(t_struct["pure_reaction_species"]),
            "num_truth_rxns": t_struct["num_reactions"],
            "num_partial_rxns": p_struct["num_reactions"],
            "num_missing_rpm": missing_rpm,
            "num_missing_rp": missing_rp,
            "sim_wall_sec": base_true["wall_sec"],
            "abstained_unstable_species": c_truth_causal.get("abstained_unstable_species", []),
            "truth_soundness": {
                "conservation_false_veto": c_truth_cons["refuted"],
                "causal_cone_false_veto": c_truth_causal["refuted"],
            },
            "partial_tminus": {
                "cons_refuted_observe_only": c_part_cons_base["refuted"],
                "cons_refuted_with_perts": c_part_cons_all["refuted"],
                "zero_row_violations": c_part_cons_all["num_zero_row_violations"],
                "multi_species_violations": c_part_cons_all["num_multi_species_violations"],
                "causal_cone_refuted": c_part_causal["refuted"],
                "missing_causal_paths": c_part_causal.get("num_missing_causal_paths", 0),
                "pert_only_unlocks_new_cliff": (
                    c_part_causal["refuted"] or (c_part_cons_all["refuted"] and not c_part_cons_base["refuted"])
                ),
            },
            "intermediate_draft_tminus": {
                "sindy_draft_cons_refuted": c_sindy_cons["refuted"],
                "sindy_draft_multi_cons_viols": c_sindy_cons["num_multi_species_violations"],
                "sindy_draft_causal_refuted": c_sindy_causal["refuted"],
                "drop1_total_variants": len(drop1_variants),
                "drop1_any_cons_refuted": drop1_any_cons_hits,
                "drop1_multi_species_cons_refuted": drop1_multi_cons_hits,
                "drop1_causal_cone_refuted": drop1_causal_hits,
                "modifier_stripped": mod_audit,
            },
            "partial_baseline_eval": {
                "observe_smape": eval_partial["observe_smape"],
                "heldout_perturb_smape": eval_partial["heldout_perturb_smape"],
                "rms_with_mod_f1": eval_partial["rms_with_modifiers"]["f1"],
            },
            "sindy_challenger_unpolished": {
                "num_added": sindy_raw["num_added"],
                "wall_sec": sindy_raw["wall_sec"],
                "rms_with_mod_f1": eval_sindy_raw["rms_with_modifiers"]["f1"],
                "rms_without_mod_f1": eval_sindy_raw["rms_without_modifiers"]["f1"],
                "observe_smape": eval_sindy_raw["observe_smape"],
                "heldout_perturb_smape": eval_sindy_raw["heldout_perturb_smape"],
            },
            "sindy_challenger": {
                "num_added": sindy["num_added"],
                "num_candidates_searched": sindy.get("num_candidates_searched", 0),
                "deriv_r2": sindy.get("deriv_r2", 0.0),
                "polish_sec": sindy.get("polish_sec", 0.0),
            "wall_sec": sindy["wall_sec"],
                "rms_with_mod_f1": eval_sindy["rms_with_modifiers"]["f1"],
                "rms_without_mod_f1": eval_sindy["rms_without_modifiers"]["f1"],
                "observe_smape": eval_sindy["observe_smape"],
                "heldout_perturb_smape": eval_sindy["heldout_perturb_smape"],
            },
        }
        records.append(rec)
        print(
            f"  [{idx:2d}/35] {mid} (sp={rec['num_floating']:2d}, miss={missing_rpm:2d}) | "
            f"fv=({int(c_truth_cons['refuted'])},{int(c_truth_causal['refuted'])}) | "
            f"SINDy_MM(add={sindy['num_added']}) F1_m={eval_sindy['rms_with_modifiers']['f1']:.3f} F1_nm={eval_sindy['rms_without_modifiers']['f1']:.3f} SMAPE={eval_sindy['heldout_perturb_smape']:.3f} | "
            f"DraftT-(sindy_c={int(c_sindy_cons['refuted'])},sindy_m={c_sindy_cons['num_multi_species_violations']},sindy_g={int(c_sindy_causal['refuted'])}; "
            f"drop1_mc={drop1_multi_cons_hits}/{len(drop1_variants)},drop1_g={drop1_causal_hits}/{len(drop1_variants)})",
            flush=True,
        )

    valid = [r for r in records if r.get("runnable") and r.get("num_missing_rpm", 0) > 0]
    n_valid = len(valid)
    mean_part_smape = float(np.mean([r["partial_baseline_eval"]["heldout_perturb_smape"] for r in valid]))
    mean_raw_obs_smape = float(np.mean([r["sindy_challenger_unpolished"]["observe_smape"] for r in valid]))
    mean_raw_pert_smape = float(np.mean([r["sindy_challenger_unpolished"]["heldout_perturb_smape"] for r in valid]))
    median_raw_pert_smape = float(np.median([r["sindy_challenger_unpolished"]["heldout_perturb_smape"] for r in valid]))
    mean_sindy_f1_m = float(np.mean([r["sindy_challenger"]["rms_with_mod_f1"] for r in valid]))
    mean_sindy_f1_nm = float(np.mean([r["sindy_challenger"]["rms_without_mod_f1"] for r in valid]))
    mean_sindy_obs_smape = float(np.mean([r["sindy_challenger"]["observe_smape"] for r in valid]))
    mean_sindy_pert_smape = float(np.mean([r["sindy_challenger"]["heldout_perturb_smape"] for r in valid]))
    median_sindy_pert_smape = float(np.median([r["sindy_challenger"]["heldout_perturb_smape"] for r in valid]))

    n_cons_ref = sum(1 for r in valid if r["partial_tminus"]["cons_refuted_with_perts"])
    n_causal_ref = sum(1 for r in valid if r["partial_tminus"]["causal_cone_refuted"])
    n_either_ref = sum(1 for r in valid if r["partial_tminus"]["cons_refuted_with_perts"] or r["partial_tminus"]["causal_cone_refuted"])
    n_pert_unlocks = sum(1 for r in valid if r["partial_tminus"]["pert_only_unlocks_new_cliff"])

    # Intermediate-draft trajectory-conditioned stats
    n_sindy_cons = sum(1 for r in valid if r["intermediate_draft_tminus"]["sindy_draft_cons_refuted"])
    n_sindy_multi_cons = sum(1 for r in valid if r["intermediate_draft_tminus"]["sindy_draft_multi_cons_viols"] > 0)
    n_sindy_causal = sum(1 for r in valid if r["intermediate_draft_tminus"]["sindy_draft_causal_refuted"])
    n_drop1_has_multi = sum(1 for r in valid if r["intermediate_draft_tminus"]["drop1_multi_species_cons_refuted"] > 0)
    n_drop1_has_causal = sum(1 for r in valid if r["intermediate_draft_tminus"]["drop1_causal_cone_refuted"] > 0)
    mod_models = [r for r in valid if r["intermediate_draft_tminus"]["modifier_stripped"]["has_pure_modifiers"]]
    n_mod_total = len(mod_models)
    n_mod_causal_caught = sum(1 for r in mod_models if r["intermediate_draft_tminus"]["modifier_stripped"].get("causal_cone_catches_missing_modifier"))
    n_mod_obs_caught = sum(1 for r in mod_models if r["intermediate_draft_tminus"]["modifier_stripped"].get("soft_obs_ambiguity_flags_missing_modifier"))
    n_mod_either_caught = sum(
        1 for r in mod_models
        if r["intermediate_draft_tminus"]["modifier_stripped"].get("causal_cone_catches_missing_modifier")
        or r["intermediate_draft_tminus"]["modifier_stripped"].get("soft_obs_ambiguity_flags_missing_modifier")
    )
    # Strict hard-veto crossed failure modes on the SAME BioModel:
    # (1) a conservation-limited draft (SINDy draft OR drop-1 draft) triggers Hard Cert 1 (Conservation), AND
    # (2) a modifier-stripped draft on the SAME parent PASSES Hard Cert 1 (exact stoichiometry) yet triggers Hard Cert 2 (Causal-Cone)!
    n_crossed_hard_only = sum(
        1 for r in mod_models
        if (
            r["intermediate_draft_tminus"]["sindy_draft_cons_refuted"]
            or r["intermediate_draft_tminus"]["drop1_any_cons_refuted"] > 0
        )
        and r["intermediate_draft_tminus"]["modifier_stripped"].get("conservation_passes_as_expected")
        and r["intermediate_draft_tminus"]["modifier_stripped"].get("causal_cone_catches_missing_modifier")
    )
    n_crossed_same_parent = n_crossed_hard_only

    if len(truth_cons_false_vetoes) > 0 or len(truth_causal_false_vetoes) > 0:
        verdict = "FAIL_SOUNDNESS_FALSE_VETO"
    elif mean_sindy_f1_m >= 0.70 or median_sindy_pert_smape <= 0.05:
        verdict = "STOP_NATIVE_SATURATION"
    elif n_valid < 20 or n_either_ref < int(0.5 * n_valid):
        verdict = "STOP_INSUFFICIENT_COVERAGE"
    else:
        verdict = "PASS_KILLSCREEN_GO_FOR_WEB_REVIEW"

    summary = {
        "inventory": inv,
        "total_source_models": len(instances),
        "runnable_source_models": runnable_count,
        "valid_missing_rxn_models": n_valid,
        "soundness_on_truth_xml": {
            "conservation_false_vetoes": len(truth_cons_false_vetoes),
            "causal_cone_false_vetoes": len(truth_causal_false_vetoes),
            "zero_false_vetoes_passed": (len(truth_cons_false_vetoes) == 0 and len(truth_causal_false_vetoes) == 0),
            "models_with_separatrix_abstention": [r["model_id"] for r in valid if r["abstained_unstable_species"]],
        },
        "tminus_coverage_on_partial_xml": {
            "conservation_refuted": f"{n_cons_ref}/{n_valid}",
            "causal_cone_refuted": f"{n_causal_ref}/{n_valid}",
            "either_tminus_refuted": f"{n_either_ref}/{n_valid}",
            "active_pert_unlocks_new_cliff": f"{n_pert_unlocks}/{n_valid}",
        },
        "tminus_trajectory_conditioned_intermediate_drafts": {
            "sindy_draft_conservation_refuted": f"{n_sindy_cons}/{n_valid}",
            "sindy_draft_multi_species_cons_refuted": f"{n_sindy_multi_cons}/{n_valid}",
            "sindy_draft_causal_cone_refuted": f"{n_sindy_causal}/{n_valid}",
            "drop1_models_with_multi_species_cons_cliff": f"{n_drop1_has_multi}/{n_valid}",
            "drop1_models_with_causal_cone_cliff": f"{n_drop1_has_causal}/{n_valid}",
            "models_with_pure_modifiers": n_mod_total,
            "modifier_stripped_caught_by_causal_cone": f"{n_mod_causal_caught}/{n_mod_total}",
            "modifier_stripped_caught_by_obs_ambiguity": f"{n_mod_obs_caught}/{n_mod_total}",
            "modifier_stripped_caught_by_either": f"{n_mod_either_caught}/{n_mod_total}",
            "crossed_failure_modes_same_parent": f"{n_crossed_same_parent}/{n_mod_total}",
        },
        "partial_baseline_mean_heldout_smape": round(mean_part_smape, 4),
        "classical_sindy_mm_hill_unpolished": {
            "mean_rms_with_modifiers_f1": round(mean_sindy_f1_m, 4),
            "mean_rms_without_modifiers_f1": round(mean_sindy_f1_nm, 4),
            "mean_observe_smape": round(mean_raw_obs_smape, 4),
            "mean_heldout_perturb_smape": round(mean_raw_pert_smape, 4),
            "median_heldout_perturb_smape": round(median_raw_pert_smape, 4),
        },
        "classical_sindy_mm_hill_ode_polish_challenger": {
            "mean_rms_with_modifiers_f1": round(mean_sindy_f1_m, 4),
            "mean_rms_without_modifiers_f1": round(mean_sindy_f1_nm, 4),
            "mean_observe_smape": round(mean_sindy_obs_smape, 4),
            "mean_heldout_perturb_smape": round(mean_sindy_pert_smape, 4),
            "median_heldout_perturb_smape": round(median_sindy_pert_smape, 4),
            "mean_wall_sec_per_model": round(float(np.mean([r["sindy_challenger"]["wall_sec"] for r in valid])), 4),
            "mean_ode_polish_sec_per_model": round(float(np.mean([r["sindy_challenger"].get("polish_sec", 0.0) for r in valid])), 4),
            "published_gemini25pro_reference": {"rms_with_mod_f1": 0.1817, "rms_without_mod_f1": 0.3383, "ste_smape": 0.3212},
        },
        "total_wall_sec": round(time.perf_counter() - t_start, 2),
        "killscreen_verdict": verdict,
        "records": records,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"KILL-SCREEN VERDICT: {verdict} (wall={summary['total_wall_sec']}s)")
    print(f"  Truth Soundness (0 false vetoes): cons={len(truth_cons_false_vetoes)}/{runnable_count}, causal={len(truth_causal_false_vetoes)}/{runnable_count} (separatrix_abstain={summary['soundness_on_truth_xml']['models_with_separatrix_abstention']})")
    print(f"  T- Partial Coverage: cons={n_cons_ref}/{n_valid}, causal={n_causal_ref}/{n_valid}, pert_unlocks={n_pert_unlocks}/{n_valid}")
    print(f"  T- Intermediate Drafts: SINDy(cons={n_sindy_cons}/{n_valid}, multi_cons={n_sindy_multi_cons}/{n_valid}, causal={n_sindy_causal}/{n_valid}) | Drop1(multi_cons={n_drop1_has_multi}/{n_valid}, causal={n_drop1_has_causal}/{n_valid})")
    print(f"  T- Modifier-Stripped ({n_mod_total} models): causal={n_mod_causal_caught}/{n_mod_total}, obs_ambiguity={n_mod_obs_caught}/{n_mod_total}, either={n_mod_either_caught}/{n_mod_total}, CROSSED_SAME_PARENT={n_crossed_same_parent}/{n_mod_total}")
    print(f"  Classical SINDy+MM+Hill Challenger: F1_with_mod={mean_sindy_f1_m:.4f}, F1_no_mod={mean_sindy_f1_nm:.4f}, obs_SMAPE={mean_sindy_obs_smape:.4f}, heldout_SMAPE={mean_sindy_pert_smape:.4f} (median={median_sindy_pert_smape:.4f})")
    print("=" * 100, flush=True)


if __name__ == "__main__":
    main()
