"""
Hegel v2.1 SciGym — Zero-Paid Architectural-Leverage Synthetic Admission Suite.

Implements `03_web_diagnosis.md` Q3 Admission Criterion #2 (100% synthetic, zero-BioModels,
zero-paid-LLM verification that connected 2-reaction T+ + incumbent-challenger active control
genuinely earn their keep before spending a single paid LLM call):

  1. Synthetic Family 1 (`coupled_bimolecular_sequestration_cycle`):
     - 3-species Donor (`D_sub + D_cat -> D_cplx`, `D_cplx -> D_cat` MM) & out-of-family
       4-species Recipient (`U_feed -> Sub_x` scaffold + missing `Sub_x + Cat_e -> Cplx_es`,
       `Cplx_es -> Cat_e` MM) with distinct species names, compartment volume, initial
       concentrations, parameter scales, time horizon, and prospectively withheld `holdout_probe`.
  2. Synthetic Family 2 (`allosteric_feedback_feedforward_relay`):
     - Completely independent regulatory mechanism: 3-species Donor (`P2 -> []` scaffold + missing
       `P0 -> P1` product-inhibited by `P2` + `P1 -> P2` cooperatively feedforward-gated by `P0`) &
       out-of-family 4-species Recipient (`Src_w -> A_pre`, `B_end -> []` scaffold + missing
       `A_pre -> M_reg -> B_end` cross-regulated pair) with prospectively withheld `holdout_probe`.
  3. Negative Control 1 (`neg_control_incumbent_correct`):
     - Recipient's native incumbent ALREADY reproduces the ground-truth ODE -> verifies the
       incumbent-challenger replacement rule retains the incumbent (`challenger_displaced_incumbent == False`)
       without bloating with a spurious transferred edit.
  4. Negative Control 2 (`neg_control_indistinguishable`):
     - Structurally distinct SBML declarations producing identical kinetic trajectories across ALL
       legal interventions (both participant-modifier overlap `declared_modifiers=[]` vs `["A"]` AND
       constant boundary species confounded with rate constant) -> verifies active probing detects
       zero separation surviving parameter/numerical uncertainty and triggers predeclared fallback
       (`active_probe_status == "indistinguishable_fallback"`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import libsbml
import numpy as np

from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    reconstruct_public_amounts,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    compute_trajectory_smape,
    estimate_trajectory_numerical_jitter,
    evaluate_reaction_recovery,
    simulate_sbml,
)
from hegel_v2_scigym.v21_compiler import (
    compile_v21_reactions_to_sbml,
    fit_v21_reaction_bundle,
    make_v21_bundle_exec_key,
    normalize_v21_reaction_spec,
    v21_bundle_exec_hash,
)
from hegel_v2_scigym.v21_tplus_motifs import (
    DEFAULT_MOTIF_ADMISSION_MARGIN,
    audit_motif_bank_zero_leak,
    build_shuffled_bank_control,
    build_v21_single_reaction_library,
    evaluate_motif_vs_subedits_and_native,
    export_v21_recipient_motif_bank,
    extract_and_admit_v21_motifs_from_donor,
    extract_public_species_context,
    retrieve_v21_recipient_motifs,
    select_v21_incumbent_challenger_probe,
    should_challenger_displace_incumbent,
)


# ---------------------------------------------------------------------------
# 1. Pure-SBML L3V1 Synthetic Fixture Builder (Real libSBML + RoadRunner ODEs)
# ---------------------------------------------------------------------------

def _build_synthetic_sbml_l3v1(
    model_id: str,
    comp_id: str,
    comp_size: float,
    species_specs: Sequence[tuple[str, float, bool]],
    param_specs: Sequence[tuple[str, float]],
    reaction_specs: Sequence[tuple[str, Sequence[tuple[str, int]], Sequence[tuple[str, int]], Sequence[str], str, bool]],
) -> str:
    """Constructs a schema-valid SBML Level 3 Version 1 document directly via libSBML."""
    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId(model_id)

    comp = model.createCompartment()
    comp.setId(comp_id)
    comp.setSize(float(comp_size))
    comp.setConstant(True)
    comp.setSpatialDimensions(3)

    for sid, init_conc, is_boundary in species_specs:
        sp = model.createSpecies()
        sp.setId(sid)
        sp.setCompartment(comp_id)
        sp.setInitialConcentration(float(init_conc))
        sp.setBoundaryCondition(bool(is_boundary))
        sp.setConstant(bool(is_boundary))
        sp.setHasOnlySubstanceUnits(False)

    for pid, pval in param_specs:
        par = model.createParameter()
        par.setId(pid)
        par.setValue(float(pval))
        par.setConstant(True)

    for rid, reacts, prods, mods, formula_l3, is_rev in reaction_specs:
        rxn = model.createReaction()
        rxn.setId(rid)
        rxn.setReversible(bool(is_rev))
        rxn.setFast(False)
        for sp_id, stoich in reacts:
            sr = rxn.createReactant()
            sr.setSpecies(sp_id)
            sr.setStoichiometry(float(stoich))
            sr.setConstant(True)
        for sp_id, stoich in prods:
            pr = rxn.createProduct()
            pr.setSpecies(sp_id)
            pr.setStoichiometry(float(stoich))
            pr.setConstant(True)
        for mod_id in mods:
            mr = rxn.createModifier()
            mr.setSpecies(mod_id)
        kl = rxn.createKineticLaw()
        ast = libsbml.parseL3Formula(formula_l3)
        if ast is None:
            raise ValueError(f"Failed to parse L3 kinetic formula for {rid}: {formula_l3}")
        kl.setMath(ast)

    return libsbml.writeSBMLToString(doc)


def _package_withheld_observation(
    truth_xml: str,
    partial_xml: str,
    sedml: SedmlSpec,
    condition_id: str,
    overrides: dict[str, float],
) -> dict[str, Any]:
    """Generates a prospectively withheld test observation strictly outside the controller's broker."""
    sim = simulate_sbml(truth_xml, sedml, initial_conc_overrides=overrides)
    jit = estimate_trajectory_numerical_jitter(truth_xml, sedml, sim, initial_conc_overrides=overrides)
    pub_amt, abstained = reconstruct_public_amounts(partial_xml, sim["conc"])
    return {
        "condition_id": condition_id,
        "overrides": dict(overrides),
        "time": sim["time"].copy(),
        "floating_species": list(sim["floating_species"]),
        "conc": {k: v.copy() for k, v in sim["conc"].items()},
        "amount": pub_amt,
        "abstained_amount_species": abstained,
        "realized_initial_conc": {s: float(sim["conc"][s][0]) for s in sim["floating_species"]},
        "numerical_jitter": dict(jit),
        "used_stiff_fallback": bool(sim.get("used_stiff_fallback", False)),
    }


# ---------------------------------------------------------------------------
# 2. Synthetic Family 1 & Family 2 Fixture Specifications
# ---------------------------------------------------------------------------

def get_synthetic_family1_fixtures() -> dict[str, Any]:
    """
    Synthetic Family 1 — Coupled Bimolecular Catalyst Sequestration & MM Regeneration Cycle:
      - Donor (`syn_family_1_donor`, 3 species: `D_sub, D_cat, D_cplx`):
        `D_sub + D_cat -> D_cplx` (mass_action) + `D_cplx -> D_cat` (MM).
      - Out-of-family Recipient (`syn_family_1_recipient`, 4 species: `U_feed, Sub_x, Cat_e, Cplx_es`):
        Scaffold has `U_feed -> Sub_x`; missing connected pair is `Sub_x + Cat_e -> Cplx_es` + `Cplx_es -> Cat_e`.
    """
    donor_sp = [("D_sub", 2.4, False), ("D_cat", 0.8, False), ("D_cplx", 0.15, False)]
    donor_partial = _build_synthetic_sbml_l3v1("syn_f1_donor", "comp_d1", 1.0, donor_sp, [], [])
    donor_truth = _build_synthetic_sbml_l3v1(
        "syn_f1_donor",
        "comp_d1",
        1.0,
        donor_sp,
        [("k_bind_d", 2.2), ("k_rel_d", 1.6), ("km_rel_d", 0.45)],
        [
            ("rx_bind_d", [("D_sub", 1), ("D_cat", 1)], [("D_cplx", 1)], [], "k_bind_d * D_sub * D_cat", False),
            ("rx_rel_d", [("D_cplx", 1)], [("D_cat", 1)], [], "(k_rel_d * D_cplx) / (km_rel_d + D_cplx)", False),
        ],
    )
    donor_sedml = SedmlSpec(0.0, 0.0, 5.0, 100)

    rec_sp = [
        ("U_feed", 1.8, False),
        ("Sub_x", 2.2, False),
        ("Cat_e", 1.1, False),
        ("Cplx_es", 0.18, False),
    ]
    rec_partial = _build_synthetic_sbml_l3v1(
        "syn_f1_recipient",
        "comp_r1",
        1.5,
        rec_sp,
        [("k_feed_r", 0.45)],
        [("rx_feed_r", [("U_feed", 1)], [("Sub_x", 1)], [], "k_feed_r * U_feed", False)],
    )
    rec_truth = _build_synthetic_sbml_l3v1(
        "syn_f1_recipient",
        "comp_r1",
        1.5,
        rec_sp,
        [("k_feed_r", 0.45), ("k_on_r", 1.75), ("k_cat_r", 2.4), ("km_es_r", 0.45)],
        [
            ("rx_feed_r", [("U_feed", 1)], [("Sub_x", 1)], [], "k_feed_r * U_feed", False),
            ("rx_on_r", [("Sub_x", 1), ("Cat_e", 1)], [("Cplx_es", 1)], [], "k_on_r * Sub_x * Cat_e", False),
            ("rx_cat_r", [("Cplx_es", 1)], [("Cat_e", 1)], [], "(k_cat_r * Cplx_es) / (km_es_r + Cplx_es)", False),
        ],
    )
    rec_sedml = SedmlSpec(0.0, 0.0, 7.0, 120)
    holdout_overrides = {"U_feed": 2.8, "Sub_x": 0.9, "Cat_e": 1.5, "Cplx_es": 0.75}

    return {
        "family_label": "coupled_bimolecular_sequestration_cycle",
        "donor_family": "syn_family_1_donor",
        "recipient_family": "syn_family_1_recipient",
        "donor_partial_xml": donor_partial,
        "donor_truth_xml": donor_truth,
        "donor_sedml": donor_sedml,
        "donor_forbidden_tokens": ["syn_f1_donor", "comp_d1", "D_sub", "D_cat", "D_cplx", "syn_family_1_donor"],
        "recipient_partial_xml": rec_partial,
        "recipient_truth_xml": rec_truth,
        "recipient_sedml": rec_sedml,
        "holdout_overrides": holdout_overrides,
    }


def get_synthetic_family2_fixtures() -> dict[str, Any]:
    """
    Synthetic Family 2 — Allosteric Product-Inhibited + Feedforward-Cooperative Metabolic Relay:
      - Donor (`syn_family_2_donor`, 3 species: `P0, P1, P2`):
        Scaffold has `P2 -> []`; missing connected pair is `P0 -> P1` (`inhib_conv` by `P2`) +
        `P1 -> P2` (`hill_mod_conv` cooperatively activated by `P0`).
      - Out-of-family Recipient (`syn_family_2_recipient`, 4 species: `Src_w, A_pre, M_reg, B_end`):
        Scaffold has `Src_w -> A_pre` and `B_end -> []`; missing connected pair is
        `A_pre -> M_reg` (`inhib_conv` by `B_end`) + `M_reg -> B_end` (`hill_mod_conv` by `A_pre`).
    """
    donor_sp = [("P0", 2.4, False), ("P1", 0.45, False), ("P2", 0.20, False)]
    donor_partial = _build_synthetic_sbml_l3v1(
        "syn_f2_donor",
        "comp_d2",
        1.0,
        donor_sp,
        [("k_sink_d", 0.22)],
        [("rx_sink_d", [("P2", 1)], [], [], "k_sink_d * P2", False)],
    )
    donor_truth = _build_synthetic_sbml_l3v1(
        "syn_f2_donor",
        "comp_d2",
        1.0,
        donor_sp,
        [("k_sink_d", 0.22), ("k_s1_d", 1.35), ("km_p2_d", 1.35), ("k_s2_d", 4.8), ("km2_p0_d", 0.55)],
        [
            ("rx_sink_d", [("P2", 1)], [], [], "k_sink_d * P2", False),
            ("rx_s1_d", [("P0", 1)], [("P1", 1)], ["P2"], "(k_s1_d * P0) / (km_p2_d + P2)", False),
            ("rx_s2_d", [("P1", 1)], [("P2", 1)], ["P0"], "(k_s2_d * P1 * (P0 ^ 2)) / (km2_p0_d + (P0 ^ 2))", False),
        ],
    )
    donor_sedml = SedmlSpec(0.0, 0.0, 5.0, 100)

    rec_sp = [
        ("Src_w", 1.4, False),
        ("A_pre", 2.2, False),
        ("M_reg", 0.15, False),
        ("B_end", 0.25, False),
    ]
    rec_partial = _build_synthetic_sbml_l3v1(
        "syn_f2_recipient",
        "comp_r2",
        1.2,
        rec_sp,
        [("k_src_r", 0.38), ("k_out_r", 0.28)],
        [
            ("rx_src_r", [("Src_w", 1)], [("A_pre", 1)], [], "k_src_r * Src_w", False),
            ("rx_out_r", [("B_end", 1)], [], [], "k_out_r * B_end", False),
        ],
    )
    rec_truth = _build_synthetic_sbml_l3v1(
        "syn_f2_recipient",
        "comp_r2",
        1.2,
        rec_sp,
        [
            ("k_src_r", 0.38),
            ("k_out_r", 0.28),
            ("k_s1_r", 1.45),
            ("km_b_r", 1.10),
            ("k_s2_r", 5.8),
            ("km2_a_r", 0.45),
        ],
        [
            ("rx_src_r", [("Src_w", 1)], [("A_pre", 1)], [], "k_src_r * Src_w", False),
            ("rx_out_r", [("B_end", 1)], [], [], "k_out_r * B_end", False),
            ("rx_s1_r", [("A_pre", 1)], [("M_reg", 1)], ["B_end"], "(k_s1_r * A_pre) / (km_b_r + B_end)", False),
            ("rx_s2_r", [("M_reg", 1)], [("B_end", 1)], ["A_pre"], "(k_s2_r * M_reg * (A_pre ^ 2)) / (km2_a_r + (A_pre ^ 2))", False),
        ],
    )
    rec_sedml = SedmlSpec(0.0, 0.0, 7.0, 120)
    holdout_overrides = {"Src_w": 0.5, "A_pre": 1.1, "M_reg": 0.85, "B_end": 0.40}

    return {
        "family_label": "allosteric_feedback_feedforward_relay",
        "donor_family": "syn_family_2_donor",
        "recipient_family": "syn_family_2_recipient",
        "donor_partial_xml": donor_partial,
        "donor_truth_xml": donor_truth,
        "donor_sedml": donor_sedml,
        "donor_forbidden_tokens": ["syn_f2_donor", "comp_d2", "syn_family_2_donor"],
        "recipient_partial_xml": rec_partial,
        "recipient_truth_xml": rec_truth,
        "recipient_sedml": rec_sedml,
        "holdout_overrides": holdout_overrides,
    }


def _collect_public_donor_bundle(fixture: dict[str, Any]) -> dict[str, Any]:
    """
    Runs a strict `max_perts=2` `ExperimentBroker` on a synthetic donor to emit ONLY public
    `(partial_xml, baseline_obs, probe1_obs, probe2_obs, sedml)` — ZERO `truth_xml` in output!
    """
    broker = ExperimentBroker(
        fixture["donor_truth_xml"],
        fixture["donor_partial_xml"],
        fixture["donor_sedml"],
        budget=NumericalBudget(max_perts=2),
    )
    base_obs = broker.get_baseline()
    # Select 2 distinct-species legal probes (perturb species 0 for probe_1, species 2/1 for probe_2)
    by_sp: list[dict[str, Any]] = []
    seen: set[str] = set()
    for act in broker.action_menu:
        if act["species"] not in seen:
            # Prefer upward 1.5x excitation probe when available for clear dynamics
            up_acts = [a for a in broker.action_menu if a["species"] == act["species"]]
            by_sp.append(up_acts[-1])
            seen.add(act["species"])
    p1_obs = broker.request_perturbation(by_sp[0]["condition_id"])
    p2_obs = broker.request_perturbation(by_sp[min(1, len(by_sp) - 1)]["condition_id"])
    if p1_obs is None or p2_obs is None:
        raise RuntimeError("Failed to generate 2 public donor probes")
    return {
        "partial_xml": fixture["donor_partial_xml"],
        "baseline_obs": base_obs,
        "probe1_obs": p1_obs,
        "probe2_obs": p2_obs,
        "sedml": fixture["donor_sedml"],
        "donor_family": fixture["donor_family"],
        "donor_origin": "synthetic_fixture",
    }


def build_synthetic_donor_trajectory_bundles() -> list[dict[str, Any]]:
    """Returns public-only `(baseline, probe_1, probe_2)` donor bundles for both synthetic families."""
    return [
        _collect_public_donor_bundle(get_synthetic_family1_fixtures()),
        _collect_public_donor_bundle(get_synthetic_family2_fixtures()),
    ]


# ---------------------------------------------------------------------------
# 3. End-to-End Family Transfer & Prospective Holdout Evaluator
# ---------------------------------------------------------------------------

def _fit_best_1rxn_native_incumbent(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    sedml: SedmlSpec,
    beam_k: int = 8,
) -> dict[str, Any]:
    """Fits the strongest 1-reaction native incumbent on `observations`."""
    ctx = extract_public_species_context(partial_xml, observations)
    F_obs = ctx["F_obs"]
    allowed = ctx["allowed_species"]
    bnd = ctx["boundary_species"]
    sp_meds = ctx["sp_meds"]
    existing_rpm = ctx["existing_rpm"]

    single_lib = build_v21_single_reaction_library(
        allowed_species=allowed,
        pure_species=F_obs,
        boundary_species=bnd,
        sp_meds=sp_meds,
        existing_rpm=existing_rpm,
    )
    # Use `fit_matched_budget_native_2rxn_rival` logic restricted to 1 reaction: evaluate top single candidates
    from hegel_v2_scigym.v21_tplus_motifs import _build_v21_linear_screen_pack, _reaction_screen_columns, _unpack_v21_fit
    from scipy.optimize import nnls

    spack = _build_v21_linear_screen_pack(partial_xml, ctx, observations)
    y = spack["y_joint"]
    y2 = float(np.dot(y, y))
    scored: list[tuple[float, dict[str, Any]]] = []
    for rx in single_lib:
        cols = _reaction_screen_columns(rx, spack)
        if cols is None or y2 < 1e-12:
            continue
        if len(cols) == 1:
            p = max(0.0, float(np.dot(cols[0], y)))
            r2 = (p * p) / y2
        else:
            _, rn = nnls(np.column_stack(cols), y)
            r2 = max(0.0, 1.0 - float(rn * rn) / y2)
        if r2 > 1e-6:
            scored.append((r2, rx))
    scored.sort(key=lambda t: -t[0])

    best: dict[str, Any] | None = None
    for _, rx in scored[:beam_k]:
        raw = fit_v21_reaction_bundle(
            partial_xml,
            [rx],
            list(observations),
            F_obs,
            allowed,
            bnd,
            sp_meds,
            existing_rpm,
            sedml=sedml,
        )
        fu = _unpack_v21_fit(raw, partial_xml)
        if fu["valid"] and (best is None or fu["train_smape"] < best["train_smape"] - 1e-9):
            best = fu

    if best is not None:
        pol_inc = fit_v21_reaction_bundle(
            partial_xml,
            best["reactions"],
            list(observations),
            F_obs,
            allowed,
            bnd,
            sp_meds,
            existing_rpm,
            sedml=sedml,
            polish=True,
        )
        pol_inc_u = _unpack_v21_fit(pol_inc, partial_xml)
        if pol_inc_u["valid"] and pol_inc_u["train_smape"] <= best["train_smape"]:
            best = pol_inc_u
        return best
    return {
        "valid": True,
        "reactions": [],
        "sbml_xml": partial_xml,
        "train_smape": 1.0,
        "exec_key": make_v21_bundle_exec_key([]),
        "exec_hash": v21_bundle_exec_hash([]),
        "hard_tminus_ok": True,
    }


def _evaluate_synthetic_family_end_to_end(
    fixture: dict[str, Any],
    donor_adm_report: dict[str, Any],
    combined_raw_bank: dict[str, Any],
    all_donor_forbidden_tokens: Sequence[str],
    margin_tol: float = DEFAULT_MOTIF_ADMISSION_MARGIN,
) -> dict[str, Any]:
    """
    Executes the REAL end-to-end zero-paid architectural leverage test on one synthetic family:
      1. Verifies prospective Donor `probe_2` admission (`num_admitted >= 1`).
      2. Exports anonymized out-of-family recipient bank (`donor_family != recipient_family`) and
         verifies `audit_motif_bank_zero_leak` + same-family exclusion.
      3. Runs closed-loop Recipient (`B_pert = 2`):
         - Fits 1-reaction native incumbent on `(baseline, probe_1)`.
         - Retrieves `max_motifs=1` connected 2-reaction challenger from `anon_bank`.
         - Selects active `probe_2` via `select_v21_incumbent_challenger_probe`
           (`active_probe_status == "active_discriminating_probe"`).
         - Refits on `(baseline, probe_1, probe_2)` and verifies challenger earns incumbent replacement.
         - Evaluates prospectively on withheld `holdout_probe` against ALL refitted proper subedits,
           matched-budget 2-reaction native rival, AND shuffled-bank control!
    """
    donor_passed = bool(donor_adm_report["num_admitted"] >= 1)
    admitted_ids = [e["motif"]["motif_id"] for e in donor_adm_report["admitted_motifs"]]

    # Verify same-family exclusion strips this donor family's exclusive motifs
    same_fam_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=fixture["donor_family"])
    same_fam_ids = {m["motif_id"] for m in same_fam_bank["motifs"]}
    same_family_excluded_ok = all(mid not in same_fam_ids for mid in admitted_ids)

    # Export anonymized bank for out-of-family recipient & run strict zero-leak audit
    anon_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=fixture["recipient_family"])
    leak_audit = audit_motif_bank_zero_leak(anon_bank, forbidden_tokens=all_donor_forbidden_tokens)

    # Closed-loop Recipient broker (strictly B_pert = 2; NEVER sees holdout_probe!)
    rec_partial = fixture["recipient_partial_xml"]
    rec_truth = fixture["recipient_truth_xml"]
    rec_sedml = fixture["recipient_sedml"]
    rec_broker = ExperimentBroker(rec_truth, rec_partial, rec_sedml, budget=NumericalBudget(max_perts=2))

    rec_base = rec_broker.get_baseline()
    # Slot 0 -> buy Probe 1 (deterministic first distinct floating-species perturbation)
    p1_act = rec_broker.action_menu[0]
    rec_p1 = rec_broker.request_perturbation(p1_act["condition_id"])
    if rec_p1 is None:
        raise RuntimeError("Recipient Probe 1 failed")

    obs_slot1 = [rec_base, rec_p1]
    incumbent_slot1 = _fit_best_1rxn_native_incumbent(rec_partial, obs_slot1, rec_sedml)

    # Retrieve at most `max_motifs=1` connected 2-reaction motif challenger from anonymized bank
    retrieved_slot1 = retrieve_v21_recipient_motifs(
        anon_bank,
        rec_partial,
        obs_slot1,
        sedml=rec_sedml,
        max_motifs=1,
        require_hard_tminus=True,
    )
    if not retrieved_slot1:
        return {
            "family_label": fixture["family_label"],
            "passed": False,
            "failure_stage": "no_motif_retrieved_at_slot1",
            "donor_admission": donor_adm_report,
        }

    chal_slot1 = {
        "valid": True,
        "reactions": retrieved_slot1[0]["full_reactions"],
        "sbml_xml": retrieved_slot1[0]["sbml_xml"],
        "train_smape": retrieved_slot1[0]["train_smape"],
        "exec_key": retrieved_slot1[0]["exec_key"],
        "exec_hash": retrieved_slot1[0]["exec_hash"],
        "hard_tminus_ok": True,
    }

    # Active probing between 1-rxn native incumbent and 2-rxn transferred challenger to select Probe 2
    probe_sel = select_v21_incumbent_challenger_probe(
        rec_partial,
        rec_sedml,
        obs_slot1,
        rec_broker.action_menu,
        incumbent_slot1,
        chal_slot1,
        broker=rec_broker,
        abs_fit_tol=0.50,  # Allow challenger when challenger ALREADY fits much better than incumbent!
    )
    rec_p2 = rec_broker.request_perturbation(probe_sel["selected_action"]["condition_id"])
    if rec_p2 is None:
        raise RuntimeError("Recipient Probe 2 failed")

    # Prospective prediction error on newly purchased Probe 2 BEFORE refitting!
    sim_inc_p2_pre = simulate_sbml(incumbent_slot1["sbml_xml"], rec_sedml, initial_conc_overrides=rec_p2["overrides"], max_points=len(rec_p2["time"]))
    sim_chal_p2_pre = simulate_sbml(chal_slot1["sbml_xml"], rec_sedml, initial_conc_overrides=rec_p2["overrides"], max_points=len(rec_p2["time"]))
    prospective_p2_err_inc = float(compute_trajectory_smape(rec_p2["conc"], sim_inc_p2_pre["conc"]))
    prospective_p2_err_chal = float(compute_trajectory_smape(rec_p2["conc"], sim_chal_p2_pre["conc"]))

    # Refit on all admitted observations `(baseline, probe_1, probe_2)`
    admitted_obs = [rec_base, rec_p1, rec_p2]
    incumbent_final = _fit_best_1rxn_native_incumbent(rec_partial, admitted_obs, rec_sedml)
    retrieved_final = retrieve_v21_recipient_motifs(
        anon_bank,
        rec_partial,
        admitted_obs,
        sedml=rec_sedml,
        max_motifs=1,
        require_hard_tminus=True,
    )
    if not retrieved_final:
        return {
            "family_label": fixture["family_label"],
            "passed": False,
            "failure_stage": "no_motif_retrieved_post_probe2",
        }

    top_motif = retrieved_final[0]
    chal_final = {
        "valid": True,
        "reactions": top_motif["full_reactions"],
        "sbml_xml": top_motif["sbml_xml"],
        "train_smape": top_motif["train_smape"],
        "exec_key": top_motif["exec_key"],
        "exec_hash": top_motif["exec_hash"],
        "hard_tminus_ok": True,
    }
    displacement = should_challenger_displace_incumbent(incumbent_final, chal_final)
    rec_broker.lock_submission(chal_final["sbml_xml"] if displacement["challenger_displaced_incumbent"] else incumbent_final["sbml_xml"])

    # Now build the prospectively withheld `holdout_probe` observation & evaluate counterfactuals!
    holdout_obs = _package_withheld_observation(
        rec_truth,
        rec_partial,
        rec_sedml,
        "holdout_probe",
        fixture["holdout_overrides"],
    )
    counterfactual = evaluate_motif_vs_subedits_and_native(
        rec_partial,
        top_motif["motif_reactions"],
        admitted_obs,
        rec_sedml,
        withheld_observations=[holdout_obs],
        margin_tol=margin_tol,
    )

    # Shuffled-bank negative comparison on the exact same admitted observations & withheld condition
    shuffled_bank = build_shuffled_bank_control(anon_bank, seed=20261210)
    shuf_retrieved = retrieve_v21_recipient_motifs(
        shuffled_bank,
        rec_partial,
        admitted_obs,
        sedml=rec_sedml,
        max_motifs=1,
        require_hard_tminus=False,
    )
    if shuf_retrieved:
        sim_shuf_h = simulate_sbml(
            shuf_retrieved[0]["sbml_xml"],
            rec_sedml,
            initial_conc_overrides=holdout_obs["overrides"],
            max_points=len(holdout_obs["time"]),
        )
        withheld_smape_shuffled = float(compute_trajectory_smape(holdout_obs["conc"], sim_shuf_h["conc"]))
    else:
        withheld_smape_shuffled = float(counterfactual["withheld_smape_subedits"]["base_only"])

    margin_vs_shuffled = float(withheld_smape_shuffled - counterfactual["withheld_smape_whole"])
    beats_shuffled = bool(margin_vs_shuffled >= margin_tol)

    rms_whole = evaluate_reaction_recovery(rec_truth, rec_partial, counterfactual["whole_sbml_xml"])
    rms_native = evaluate_reaction_recovery(rec_truth, rec_partial, counterfactual["native_rival_sbml_xml"])

    passed = bool(
        donor_passed
        and same_family_excluded_ok
        and leak_audit["zero_leak_ok"]
        and probe_sel["active_probe_status"] == "active_discriminating_probe"
        and displacement["challenger_displaced_incumbent"]
        and counterfactual["beats_all_subedits"]
        and counterfactual["beats_native_rival"]
        and beats_shuffled
    )

    return {
        "family_label": fixture["family_label"],
        "passed": passed,
        "donor_prospective_admission_passed": donor_passed,
        "donor_num_admitted": donor_adm_report["num_admitted"],
        "donor_admission_receipts": donor_adm_report["admission_receipts"],
        "same_family_excluded_ok": same_family_excluded_ok,
        "zero_leak_audit": leak_audit,
        "retrieved_motif_id": top_motif["motif_id"],
        "retrieved_role_binding": top_motif["role_binding"],
        "active_probe_status": probe_sel["active_probe_status"],
        "active_probe_commitment": probe_sel["commitment"],
        "prospective_probe2_error": {
            "incumbent_err": round(prospective_p2_err_inc, 6),
            "challenger_err": round(prospective_p2_err_chal, 6),
        },
        "incumbent_displacement": displacement,
        "recipient_counterfactual": {
            k: v for k, v in counterfactual.items() if not k.endswith("_sbml_xml")
        },
        "withheld_smape_shuffled_bank": round(withheld_smape_shuffled, 6),
        "margin_vs_shuffled_bank": round(margin_vs_shuffled, 6),
        "beats_shuffled_bank": beats_shuffled,
        "structural_recovery_f1_with_modifiers": {
            "transferred_whole_2rxn": rms_whole["rms_with_modifiers"]["f1"],
            "matched_budget_native_rival": rms_native["rms_with_modifiers"]["f1"],
        },
        "budget_receipt": rec_broker.locked_budget_receipt,
    }


# ---------------------------------------------------------------------------
# 4. Two Explicit Negative Controls (`incumbent_already_correct` & `indistinguishable`)
# ---------------------------------------------------------------------------

def run_negative_control_incumbent_already_correct(anon_bank: dict[str, Any]) -> dict[str, Any]:
    """
    Negative Control 1 (`incumbent_already_correct`):
      - Recipient ground-truth missing mechanism IS a single simple native conversion (`NC1_A -> NC1_B`
        mass_action on a 3-species chain `NC1_A -> NC1_B -> NC1_C` where `NC1_B -> NC1_C` is in `partial.xml`).
      - Verifies that the native 1-reaction incumbent reproduces the ground-truth ODE and that the
        incumbent-challenger replacement rule RETAINS the incumbent (`challenger_displaced_incumbent == False`)
        without bloating with a spurious transferred 2-reaction edit.
    """
    sp_specs = [("NC1_A", 2.0, False), ("NC1_B", 0.3, False), ("NC1_C", 0.1, False)]
    partial_xml = _build_synthetic_sbml_l3v1(
        "neg1_rec",
        "comp_nc1",
        1.0,
        sp_specs,
        [("k_bc", 0.9)],
        [("rx_bc", [("NC1_B", 1)], [("NC1_C", 1)], [], "k_bc * NC1_B", False)],
    )
    truth_xml = _build_synthetic_sbml_l3v1(
        "neg1_rec",
        "comp_nc1",
        1.0,
        sp_specs,
        [("k_ab", 1.1), ("k_bc", 0.9)],
        [
            ("rx_ab", [("NC1_A", 1)], [("NC1_B", 1)], [], "k_ab * NC1_A", False),
            ("rx_bc", [("NC1_B", 1)], [("NC1_C", 1)], [], "k_bc * NC1_B", False),
        ],
    )
    sedml = SedmlSpec(0.0, 0.0, 5.0, 100)
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    base_obs = broker.get_baseline()
    p1_obs = broker.request_perturbation(broker.action_menu[0]["condition_id"])
    obs_list = [base_obs, p1_obs]

    incumbent_fit = _fit_best_1rxn_native_incumbent(partial_xml, obs_list, sedml)

    # Attempt to retrieve a transferred 2-reaction challenger on top of (or against) the correct incumbent
    retrieved_on_inc = retrieve_v21_recipient_motifs(
        anon_bank,
        partial_xml,
        obs_list,
        incumbent_rxns=incumbent_fit["reactions"],
        sedml=sedml,
        max_motifs=1,
        require_hard_tminus=False,
    )
    retrieved_standalone = retrieve_v21_recipient_motifs(
        anon_bank,
        partial_xml,
        obs_list,
        incumbent_rxns=None,
        sedml=sedml,
        max_motifs=1,
        require_hard_tminus=False,
    )

    cand_source = retrieved_on_inc[0] if retrieved_on_inc else (retrieved_standalone[0] if retrieved_standalone else None)
    if cand_source is not None:
        challenger_fit = {
            "valid": True,
            "reactions": cand_source["full_reactions"],
            "sbml_xml": cand_source["sbml_xml"],
            "train_smape": cand_source["train_smape"],
            "exec_key": cand_source["exec_key"],
            "exec_hash": cand_source["exec_hash"],
            "hard_tminus_ok": True,
        }
    else:
        # Even if zero-weight pruning drops all spurious motif terms completely, challenger collapses to invalid/empty
        challenger_fit = {
            "valid": False,
            "reactions": [],
            "sbml_xml": partial_xml,
            "train_smape": 1.0,
            "exec_key": (),
            "exec_hash": "",
            "hard_tminus_ok": False,
        }

    decision = should_challenger_displace_incumbent(incumbent_fit, challenger_fit)
    selected_xml = challenger_fit["sbml_xml"] if decision["challenger_displaced_incumbent"] else incumbent_fit["sbml_xml"]
    selected_rxns = challenger_fit["reactions"] if decision["challenger_displaced_incumbent"] else incumbent_fit["reactions"]

    holdout_obs = _package_withheld_observation(
        truth_xml,
        partial_xml,
        sedml,
        "neg1_holdout",
        {"NC1_A": 3.2, "NC1_B": 0.05, "NC1_C": 0.4},
    )
    sim_sel_h = simulate_sbml(selected_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    holdout_smape = float(compute_trajectory_smape(holdout_obs["conc"], sim_sel_h["conc"]))
    rms = evaluate_reaction_recovery(truth_xml, partial_xml, selected_xml)
    spurious_transferred = sum(1 for r in selected_rxns if "transport_provenance" in r)

    passed = bool(
        (not decision["challenger_displaced_incumbent"])
        and spurious_transferred == 0
        and holdout_smape < 0.01
        and rms["rms_with_modifiers"]["f1"] == 1.0
    )
    return {
        "passed": passed,
        "challenger_displaced_incumbent": decision["challenger_displaced_incumbent"],
        "decision_reason": decision["reason"],
        "incumbent_train_smape": round(float(incumbent_fit["train_smape"]), 6),
        "challenger_train_smape": round(float(challenger_fit["train_smape"]), 6),
        "retained_holdout_smape": round(holdout_smape, 6),
        "retained_f1_with_modifiers": rms["rms_with_modifiers"]["f1"],
        "spurious_transferred_reactions_locked": spurious_transferred,
    }


def run_negative_control_observationally_indistinguishable() -> dict[str, Any]:
    """
    Negative Control 2 (`observationally_indistinguishable`):
      Tests TWO distinct observational equivalence classes across ALL legal interventions:
        1. `participant_modifier_overlap`: `[A] -> [B]` with `kinetic_terms=[("A", 1)]` and
           `declared_modifiers=[]` vs `declared_modifiers=["A"]` (`exporter_policy="preserve"`).
        2. `constant_boundary_confounding`: `[A] -> [B]` (`rate * A`) vs `[A] -> [B]`
           (`rate' * A * Bnd_const`, `declared_modifiers=["Bnd_const"]`) where `Bnd_const` is a
           publicly declared constant boundary species (`[Bnd_const] === 2.0`).
      Verifies both pairs have distinct `exec_key`s, pass scaffold validation, produce identical
      trajectories across every legal action, and trigger `active_probe_status == "indistinguishable_fallback"`.
    """
    sp_specs = [
        ("A_sp", 1.8, False),
        ("B_sp", 0.4, False),
        ("Bnd_const", 2.0, True),  # Constant boundary species (`boundaryCondition=True, constant=True`)
    ]
    partial_xml = _build_synthetic_sbml_l3v1("neg2_indist", "comp_nc2", 1.0, sp_specs, [], [])
    truth_xml = _build_synthetic_sbml_l3v1(
        "neg2_indist",
        "comp_nc2",
        1.0,
        sp_specs,
        [("k_true", 1.2)],
        [("rx_true", [("A_sp", 1)], [("B_sp", 1)], [], "k_true * A_sp", False)],
    )
    sedml = SedmlSpec(0.0, 0.0, 4.0, 80)
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    base_obs = broker.get_baseline()
    ctx = extract_public_species_context(partial_xml, [base_obs])

    # --- Subcase A: Participant-Modifier Overlap (`declared_modifiers=[]` vs `["A_sp"]`) ---
    rx_no_mod, st1 = normalize_v21_reaction_spec(
        {
            "reactants": [("A_sp", 1)],
            "products": [("B_sp", 1)],
            "declared_modifiers": [],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sp", 1)]},
        },
        ctx["allowed_species"],
        ctx["pure_species"],
        ctx["boundary_species"],
        ctx["sp_meds"],
        ctx["existing_rpm"],
        exporter_policy="preserve",
    )
    rx_with_self_mod, st2 = normalize_v21_reaction_spec(
        {
            "reactants": [("A_sp", 1)],
            "products": [("B_sp", 1)],
            "declared_modifiers": ["A_sp"],
            "modifiers": ["A_sp"],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sp", 1)]},
        },
        ctx["allowed_species"],
        ctx["pure_species"],
        ctx["boundary_species"],
        ctx["sp_meds"],
        ctx["existing_rpm"],
        exporter_policy="preserve",
    )
    if rx_no_mod is None or rx_with_self_mod is None or st1 != "ok" or st2 != "ok":
        raise RuntimeError(f"Failed to normalize Subcase A reactions: {st1}, {st2}")

    from hegel_v2_scigym.v21_tplus_motifs import _unpack_v21_fit
    fit_a_inc = _unpack_v21_fit(
        fit_v21_reaction_bundle(
            partial_xml,
            [rx_no_mod],
            [base_obs],
            ctx["F_obs"],
            ctx["allowed_species"],
            ctx["boundary_species"],
            ctx["sp_meds"],
            ctx["existing_rpm"],
            sedml=sedml,
        ),
        partial_xml,
    )
    fit_a_chal = _unpack_v21_fit(
        fit_v21_reaction_bundle(
            partial_xml,
            [rx_with_self_mod],
            [base_obs],
            ctx["F_obs"],
            ctx["allowed_species"],
            ctx["boundary_species"],
            ctx["sp_meds"],
            ctx["existing_rpm"],
            sedml=sedml,
        ),
        partial_xml,
    )

    scaf_a1, _ = validate_candidate_against_scaffold(partial_xml, fit_a_inc["sbml_xml"])
    scaf_a2, _ = validate_candidate_against_scaffold(partial_xml, fit_a_chal["sbml_xml"])
    max_diff_a = 0.0
    for act in broker.action_menu:
        s1 = simulate_sbml(fit_a_inc["sbml_xml"], sedml, initial_conc_overrides=act["overrides"])
        s2 = simulate_sbml(fit_a_chal["sbml_xml"], sedml, initial_conc_overrides=act["overrides"])
        for sp in s1["floating_species"]:
            max_diff_a = max(max_diff_a, float(np.max(np.abs(s1["conc"][sp] - s2["conc"][sp]))))

    probe_a = select_v21_incumbent_challenger_probe(
        partial_xml,
        sedml,
        [base_obs],
        broker.action_menu,
        fit_a_inc,
        fit_a_chal,
    )

    # --- Subcase B: Constant Boundary Species Confounded with Rate Constant ---
    rx_bnd_conf, st3 = normalize_v21_reaction_spec(
        {
            "reactants": [("A_sp", 1)],
            "products": [("B_sp", 1)],
            "declared_modifiers": ["Bnd_const"],
            "modifiers": ["Bnd_const"],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sp", 1), ("Bnd_const", 1)]},
        },
        ctx["allowed_species"],
        ctx["pure_species"],
        ctx["boundary_species"],
        ctx["sp_meds"],
        ctx["existing_rpm"],
        exporter_policy="preserve",
    )
    if rx_bnd_conf is None or st3 != "ok":
        raise RuntimeError(f"Failed to normalize Subcase B boundary-confounded reaction: {st3}")

    fit_b_chal = _unpack_v21_fit(
        fit_v21_reaction_bundle(
            partial_xml,
            [rx_bnd_conf],
            [base_obs],
            ctx["F_obs"],
            ctx["allowed_species"],
            ctx["boundary_species"],
            ctx["sp_meds"],
            ctx["existing_rpm"],
            sedml=sedml,
        ),
        partial_xml,
    )
    scaf_b2, _ = validate_candidate_against_scaffold(partial_xml, fit_b_chal["sbml_xml"])
    max_diff_b = 0.0
    for act in broker.action_menu:
        s1 = simulate_sbml(fit_a_inc["sbml_xml"], sedml, initial_conc_overrides=act["overrides"])
        s2 = simulate_sbml(fit_b_chal["sbml_xml"], sedml, initial_conc_overrides=act["overrides"])
        for sp in s1["floating_species"]:
            max_diff_b = max(max_diff_b, float(np.max(np.abs(s1["conc"][sp] - s2["conc"][sp]))))

    probe_b = select_v21_incumbent_challenger_probe(
        partial_xml,
        sedml,
        [base_obs],
        broker.action_menu,
        fit_a_inc,
        fit_b_chal,
    )

    sub_a_ok = bool(
        scaf_a1
        and scaf_a2
        and (fit_a_inc["exec_key"] != fit_a_chal["exec_key"])
        and max_diff_a < 1e-10
        and probe_a["active_probe_status"] == "indistinguishable_fallback"
        and (not probe_a["separation_above_allowance"])
    )
    sub_b_ok = bool(
        scaf_b2
        and (fit_a_inc["exec_key"] != fit_b_chal["exec_key"])
        and max_diff_b < 1e-8
        and probe_b["active_probe_status"] == "indistinguishable_fallback"
        and (not probe_b["separation_above_allowance"])
    )

    return {
        "passed": bool(sub_a_ok and sub_b_ok),
        "active_probe_status": (
            "indistinguishable_fallback"
            if (
                probe_a["active_probe_status"] == "indistinguishable_fallback"
                and probe_b["active_probe_status"] == "indistinguishable_fallback"
            )
            else f"mismatch({probe_a['active_probe_status']},{probe_b['active_probe_status']})"
        ),
        "subcase_participant_modifier_overlap": {
            "passed": sub_a_ok,
            "distinct_exec_keys": bool(fit_a_inc["exec_key"] != fit_a_chal["exec_key"]),
            "max_trajectory_diff_across_all_legal_actions": float(max_diff_a),
            "active_probe_status": probe_a["active_probe_status"],
            "separation_above_allowance": probe_a["separation_above_allowance"],
        },
        "subcase_constant_boundary_confounding": {
            "passed": sub_b_ok,
            "distinct_exec_keys": bool(fit_a_inc["exec_key"] != fit_b_chal["exec_key"]),
            "max_trajectory_diff_across_all_legal_actions": float(max_diff_b),
            "active_probe_status": probe_b["active_probe_status"],
            "separation_above_allowance": probe_b["separation_above_allowance"],
        },
    }


# ---------------------------------------------------------------------------
# 5. Master Zero-Paid Synthetic Admission Runner
# ---------------------------------------------------------------------------

def run_v21_synthetic_admission_suite(
    output_path: str | Path | None = None,
    margin_tol: float = DEFAULT_MOTIF_ADMISSION_MARGIN,
) -> dict[str, Any]:
    """
    Runs the complete zero-paid, zero-BioModels synthetic architectural-leverage admission suite:
      - Family 1 Donor prospective `probe_2` admission + out-of-family 4-species Recipient transfer
      - Family 2 Donor prospective `probe_2` admission + out-of-family 4-species Recipient transfer
      - Negative Control 1 (`incumbent_already_correct` -> retains incumbent)
      - Negative Control 2 (`observationally_indistinguishable` -> triggers `indistinguishable_fallback`)
    """
    fix1 = get_synthetic_family1_fixtures()
    fix2 = get_synthetic_family2_fixtures()

    bnd1 = _collect_public_donor_bundle(fix1)
    bnd2 = _collect_public_donor_bundle(fix2)

    adm1 = extract_and_admit_v21_motifs_from_donor(
        partial_xml=bnd1["partial_xml"],
        baseline_obs=bnd1["baseline_obs"],
        probe1_obs=bnd1["probe1_obs"],
        probe2_obs=bnd1["probe2_obs"],
        sedml=bnd1["sedml"],
        donor_family=bnd1["donor_family"],
        donor_origin=bnd1["donor_origin"],
        margin_tol=margin_tol,
    )
    adm2 = extract_and_admit_v21_motifs_from_donor(
        partial_xml=bnd2["partial_xml"],
        baseline_obs=bnd2["baseline_obs"],
        probe1_obs=bnd2["probe1_obs"],
        probe2_obs=bnd2["probe2_obs"],
        sedml=bnd2["sedml"],
        donor_family=bnd2["donor_family"],
        donor_origin=bnd2["donor_origin"],
        margin_tol=margin_tol,
    )

    combined_raw_bank = {
        "entries": adm1["admitted_motifs"] + adm2["admitted_motifs"],
    }
    all_forbidden_tokens = list(fix1["donor_forbidden_tokens"]) + list(fix2["donor_forbidden_tokens"])

    fam1_res = _evaluate_synthetic_family_end_to_end(
        fix1,
        adm1,
        combined_raw_bank,
        all_forbidden_tokens,
        margin_tol=margin_tol,
    )
    fam2_res = _evaluate_synthetic_family_end_to_end(
        fix2,
        adm2,
        combined_raw_bank,
        all_forbidden_tokens,
        margin_tol=margin_tol,
    )

    global_anon_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=None)
    neg1_res = run_negative_control_incumbent_already_correct(global_anon_bank)
    neg2_res = run_negative_control_observationally_indistinguishable()

    all_passed = bool(
        fam1_res["passed"]
        and fam2_res["passed"]
        and neg1_res["passed"]
        and neg2_res["passed"]
    )

    report = {
        "suite": "hegel_v21_zero_paid_synthetic_admission_v1",
        "paid_llm_calls": 0,
        "biomodels_bytes_accessed": 0,
        "margin_tol": float(margin_tol),
        "combined_anonymized_bank_sha256": global_anon_bank["bank_sha256"],
        "combined_anonymized_bank_num_motifs": global_anon_bank["num_motifs"],
        "all_passed": all_passed,
        "family_1": fam1_res,
        "family_2": fam2_res,
        "neg_control_incumbent_correct": neg1_res,
        "neg_control_indistinguishable": neg2_res,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def _main() -> int:
    parser = argparse.ArgumentParser(description="Run Hegel v2.1 Zero-Paid Synthetic Admission Suite")
    parser.add_argument(
        "--output",
        type=str,
        default="workflow/04_execution/clock5_12_v21_zero_paid_admission/v21_synthetic_admission_report.json",
        help="Output path for machine-readable JSON admission report",
    )
    args = parser.parse_args()
    report = run_v21_synthetic_admission_suite(output_path=args.output)
    print(json.dumps({
        "all_passed": report["all_passed"],
        "bank_sha256": report["combined_anonymized_bank_sha256"],
        "num_motifs": report["combined_anonymized_bank_num_motifs"],
        "family_1_passed": report["family_1"]["passed"],
        "family_1_holdout_whole_vs_sub_vs_native": [
            report["family_1"].get("recipient_counterfactual", {}).get("withheld_smape_whole"),
            report["family_1"].get("recipient_counterfactual", {}).get("withheld_smape_best_subedit"),
            report["family_1"].get("recipient_counterfactual", {}).get("withheld_smape_native_rival"),
        ],
        "family_2_passed": report["family_2"]["passed"],
        "family_2_holdout_whole_vs_sub_vs_native": [
            report["family_2"].get("recipient_counterfactual", {}).get("withheld_smape_whole"),
            report["family_2"].get("recipient_counterfactual", {}).get("withheld_smape_best_subedit"),
            report["family_2"].get("recipient_counterfactual", {}).get("withheld_smape_native_rival"),
        ],
        "neg_control_incumbent_correct_passed": report["neg_control_incumbent_correct"]["passed"],
        "neg_control_indistinguishable_passed": report["neg_control_indistinguishable"]["passed"],
    }, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(_main())
