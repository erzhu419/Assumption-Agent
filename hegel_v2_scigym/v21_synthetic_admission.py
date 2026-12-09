"""
Hegel v2.1 SciGym — Zero-Paid Architectural-Leverage Synthetic Admission Suite.

Implements `03_web_diagnosis.md` Q3 Admission Criterion #2 & closes Codex Audit `P0-6`, `P0-7`,
`P0-8`, `P0-12`, and `P1-3` (100% synthetic, zero-BioModels, zero-paid-LLM verification that
connected 2-reaction T+ + incumbent-challenger active control genuinely earn their keep under
100% paid-controller policy parity and a fair joint-pair native rival before spending a single
paid LLM call):

  1. Synthetic Family 1 (`coupled_bimolecular_sequestration_cycle` — Haldane Substrate-Inhibited
     Catalysis Transferred from Purified 3-Species Donor to 7-Species Cellular Recipient with
     Downstream Reporters):
     - 3-species purified Donor (`D_sub + D_cat -> D_cplx` mass_action + `D_cplx -> D_cat`
       uncompetitively substrate-inhibited by `D_sub`) admitted strictly via two-phase lazy
       post-commit `probe_2` evaluation (`committed_before_probe2 == True`).
     - Out-of-family 7-species Recipient (`Sub_x, Cat_e, Cplx_es` + 4 known downstream
       transcriptional/signaling reporters `W1_rep..W4_rep` driven by `Sub_x` in `partial_xml`)
       with distinct species names, compartment volume, parameter scales, time horizon, and
       prospectively withheld reporter-decoupling `holdout_probe`.
  2. Synthetic Family 2 (`allosteric_feedback_feedforward_relay` — Allosteric Product-Inhibited +
     Feedforward-Cooperative Relay Transferred from Purified 3-Species Donor to 7-Species Cellular
     Recipient with Downstream Signaling Reporters):
     - 3-species purified Donor (`P2 -> []` scaffold + missing `P0 -> P1` product-inhibited by `P2` +
       `P1 -> P2` cooperatively feedforward-gated by `P0`) admitted via lazy post-commit `probe_2`.
     - Out-of-family 7-species Recipient (`A_pre, M_reg, B_end` + 4 known downstream signaling
       reporters `W1_sig..W4_sig` driven by `A_pre` and `B_end` in `partial_xml`) with prospectively
       withheld `holdout_probe`.
  3. Negative Control 1 (`neg_control_incumbent_correct`):
     - Recipient's native incumbent ALREADY reproduces the ground-truth ODE -> verifies the
       incumbent-challenger replacement rule retains and locks the incumbent via `broker.lock_submission`
       (`challenger_displaced_incumbent == False`) without bloating with a spurious transferred edit.
  4. Negative Control 2 (`neg_control_indistinguishable`):
     - Structurally distinct SBML declarations producing identical kinetic trajectories across ALL
       legal interventions (both participant-modifier overlap `declared_modifiers=[]` vs `["A_sp"]` AND
       constant boundary species confounded with rate constant) -> verifies active probing with
       independent per-parameter uncertainty detects zero surviving separation and triggers predeclared
       fallback (`active_probe_status == "indistinguishable_fallback"`).
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import libsbml
import numpy as np
from scipy.optimize import nnls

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
    fit_v21_reaction_bundle,
    make_v21_bundle_exec_key,
    make_v21_reaction_exec_key,
    normalize_v21_reaction_spec,
    v21_bundle_exec_hash,
)
from hegel_v2_scigym.v21_tplus_motifs import (
    DEFAULT_MOTIF_ADMISSION_MARGIN,
    _build_v21_linear_screen_pack,
    _reaction_screen_columns,
    _unpack_v21_fit,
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
# 2. Synthetic Family 1 & Family 2 Fixture Specifications (7-Species Recipients)
# ---------------------------------------------------------------------------

def get_synthetic_family1_fixtures() -> dict[str, Any]:
    """
    Synthetic Family 1 — Coupled Haldane Substrate-Inhibited Catalysis + Downstream Reporters:
      - Purified 3-species Donor (`syn_family_1_donor`: `D_sub, D_cat, D_cplx`):
        `D_sub + D_cat -> D_cplx` (mass_action) + `D_cplx -> D_cat` (`inhib_conv` inhibited by `D_sub`).
      - Out-of-family 7-species Cellular Recipient (`syn_family_1_recipient`: `Sub_x, Cat_e, Cplx_es`
        + 4 known downstream transcriptional/signaling reporters `W1_rep..W4_rep` driven by `Sub_x`
        in `partial_xml`):
        Across single-species excitations (`baseline, probe_1, probe_2`), `W1_rep..W4_rep` co-move
        with `Sub_x`, creating a causal-reversal overfitting trap for unconstrained joint-pair native
        search (1,262 primitives), whereas the 3-role Donor motif restricts regulator roles inside the
        3 stoichiometry-changing participants (`Sub_x, Cat_e, Cplx_es`).
    """
    donor_sp = [("D_sub", 2.4, False), ("D_cat", 0.85, False), ("D_cplx", 0.15, False)]
    donor_partial = _build_synthetic_sbml_l3v1("syn_f1_donor", "comp_d1", 1.0, donor_sp, [], [])
    donor_truth = _build_synthetic_sbml_l3v1(
        "syn_f1_donor",
        "comp_d1",
        1.0,
        donor_sp,
        [("k_bind_d", 2.0), ("k_rel_d", 2.6), ("kis_d", 0.70)],
        [
            ("rx_bind_d", [("D_sub", 1), ("D_cat", 1)], [("D_cplx", 1)], [], "k_bind_d * D_sub * D_cat", False),
            ("rx_rel_d", [("D_cplx", 1)], [("D_cat", 1)], ["D_sub"], "(k_rel_d * D_cplx) / (kis_d + D_sub)", False),
        ],
    )
    donor_sedml = SedmlSpec(0.0, 0.0, 5.0, 100)

    rec_sp = [
        ("Sub_x", 2.4, False),
        ("Cat_e", 0.90, False),
        ("Cplx_es", 0.15, False),
        ("W1_rep", 2.2, False),
        ("W2_rep", 0.30, False),
        ("W3_rep", 2.0, False),
        ("W4_rep", 0.25, False),
    ]
    rec_scaf_params = [
        ("k_w1_r", 4.2),
        ("k_w2_r", 4.5),
        ("k_d2_r", 0.8),
        ("k_w3_r", 3.6),
        ("k_w4_r", 4.0),
        ("k_d4_r", 0.7),
    ]
    rec_scaf_rxns = [
        ("rx_w1_r", [], [("W1_rep", 1)], ["Sub_x"], "k_w1_r * Sub_x", False),
        ("rx_w2_r", [("W1_rep", 1)], [("W2_rep", 1)], [], "k_w2_r * W1_rep", False),
        ("rx_d2_r", [("W2_rep", 1)], [], [], "k_d2_r * W2_rep", False),
        ("rx_w3_r", [], [("W3_rep", 1)], ["Sub_x"], "k_w3_r * Sub_x", False),
        ("rx_w4_r", [("W3_rep", 1)], [("W4_rep", 1)], [], "k_w4_r * W3_rep", False),
        ("rx_d4_r", [("W4_rep", 1)], [], [], "k_d4_r * W4_rep", False),
    ]
    rec_partial = _build_synthetic_sbml_l3v1(
        "syn_f1_recipient",
        "comp_r1",
        1.5,
        rec_sp,
        rec_scaf_params,
        rec_scaf_rxns,
    )
    rec_truth = _build_synthetic_sbml_l3v1(
        "syn_f1_recipient",
        "comp_r1",
        1.5,
        rec_sp,
        rec_scaf_params + [("k_on_r", 1.85), ("k_cat_r", 2.8), ("kis_es_r", 0.75)],
        rec_scaf_rxns
        + [
            ("rx_on_r", [("Sub_x", 1), ("Cat_e", 1)], [("Cplx_es", 1)], [], "k_on_r * Sub_x * Cat_e", False),
            ("rx_cat_r", [("Cplx_es", 1)], [("Cat_e", 1)], ["Sub_x"], "(k_cat_r * Cplx_es) / (kis_es_r + Sub_x)", False),
        ],
    )
    rec_sedml = SedmlSpec(0.0, 0.0, 6.0, 100)
    holdout_overrides = {
        "Sub_x": 0.25,
        "Cat_e": 0.30,
        "Cplx_es": 1.80,
        "W1_rep": 8.0,
        "W2_rep": 8.0,
        "W3_rep": 8.0,
        "W4_rep": 8.0,
    }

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
    Synthetic Family 2 — Allosteric Product-Inhibited + Feedforward-Cooperative Relay + Reporters:
      - Purified 3-species Donor (`syn_family_2_donor`: `P0, P1, P2`):
        Scaffold has `P2 -> []`; missing connected pair is `P0 -> P1` (`inhib_conv` by `P2`) +
        `P1 -> P2` (`hill_mod_conv` cooperatively activated by `P0`).
      - Out-of-family 7-species Cellular Recipient (`syn_family_2_recipient`: `A_pre, M_reg, B_end`
        + 4 known downstream signaling reporters `W1_sig..W4_sig` driven by `A_pre` and `B_end`
        in `partial_xml`):
        Missing connected pair is `A_pre -> M_reg` (`inhib_conv` by `B_end`) + `M_reg -> B_end`
        (`hill_mod_conv` cooperatively activated by `A_pre`).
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
        ("A_pre", 2.4, False),
        ("M_reg", 0.42, False),
        ("B_end", 0.22, False),
        ("W1_sig", 2.2, False),
        ("W2_sig", 0.25, False),
        ("W3_sig", 0.30, False),
        ("W4_sig", 0.15, False),
    ]
    rec_scaf_params = [
        ("k_out_r", 0.24),
        ("k_w1_s", 4.0),
        ("k_w2_s", 4.3),
        ("k_d2_s", 0.75),
        ("k_w3_s", 4.5),
        ("k_w4_s", 4.0),
        ("k_d4_s", 0.65),
    ]
    rec_scaf_rxns = [
        ("rx_out_r", [("B_end", 1)], [], [], "k_out_r * B_end", False),
        ("rx_w1_s", [], [("W1_sig", 1)], ["A_pre"], "k_w1_s * A_pre", False),
        ("rx_w2_s", [("W1_sig", 1)], [("W2_sig", 1)], [], "k_w2_s * W1_sig", False),
        ("rx_d2_s", [("W2_sig", 1)], [], [], "k_d2_s * W2_sig", False),
        ("rx_w3_s", [], [("W3_sig", 1)], ["B_end"], "k_w3_s * B_end", False),
        ("rx_w4_s", [("W3_sig", 1)], [("W4_sig", 1)], [], "k_w4_s * W3_sig", False),
        ("rx_d4_s", [("W4_sig", 1)], [], [], "k_d4_s * W4_sig", False),
    ]
    rec_partial = _build_synthetic_sbml_l3v1(
        "syn_f2_recipient",
        "comp_r2",
        1.2,
        rec_sp,
        rec_scaf_params,
        rec_scaf_rxns,
    )
    rec_truth = _build_synthetic_sbml_l3v1(
        "syn_f2_recipient",
        "comp_r2",
        1.2,
        rec_sp,
        rec_scaf_params + [("k_s1_r", 1.40), ("km_b_r", 1.30), ("k_s2_r", 4.9), ("km2_a_r", 0.58)],
        rec_scaf_rxns
        + [
            ("rx_s1_r", [("A_pre", 1)], [("M_reg", 1)], ["B_end"], "(k_s1_r * A_pre) / (km_b_r + B_end)", False),
            ("rx_s2_r", [("M_reg", 1)], [("B_end", 1)], ["A_pre"], "(k_s2_r * M_reg * (A_pre ^ 2)) / (km2_a_r + (A_pre ^ 2))", False),
        ],
    )
    rec_sedml = SedmlSpec(0.0, 0.0, 6.0, 100)
    holdout_overrides = {
        "A_pre": 0.25,
        "M_reg": 1.90,
        "B_end": 0.15,
        "W1_sig": 8.0,
        "W2_sig": 8.0,
        "W3_sig": 8.0,
        "W4_sig": 8.0,
    }

    return {
        "family_label": "allosteric_feedback_feedforward_relay",
        "donor_family": "syn_family_2_donor",
        "recipient_family": "syn_family_2_recipient",
        "donor_partial_xml": donor_partial,
        "donor_truth_xml": donor_truth,
        "donor_sedml": donor_sedml,
        "donor_forbidden_tokens": ["syn_f2_donor", "comp_d2", "rx_s1_d", "rx_s2_d", "syn_family_2_donor"],
        "recipient_partial_xml": rec_partial,
        "recipient_truth_xml": rec_truth,
        "recipient_sedml": rec_sedml,
        "holdout_overrides": holdout_overrides,
    }


def _collect_public_donor_bundle(fixture: dict[str, Any]) -> dict[str, Any]:
    """
    Runs a strict `max_perts=2` `ExperimentBroker` on a synthetic donor that purchases ONLY
    `probe1_obs` upfront (`perts_used == 1`) and returns a lazy `purchase_probe2_fn` closure so
    `probe2_obs` literally does not exist in memory until AFTER Phase-1 commit (`Codex P0-6`)!
    """
    broker = ExperimentBroker(
        fixture["donor_truth_xml"],
        fixture["donor_partial_xml"],
        fixture["donor_sedml"],
        budget=NumericalBudget(max_perts=2),
    )
    base_obs = broker.get_baseline()
    by_sp: list[dict[str, Any]] = []
    seen: set[str] = set()
    for act in broker.action_menu:
        if act["species"] not in seen:
            up_acts = [a for a in broker.action_menu if a["species"] == act["species"]]
            by_sp.append(up_acts[-1])
            seen.add(act["species"])
    if len(by_sp) < 2:
        raise RuntimeError("Failed to find 2 distinct-species public donor actions")
    p1_obs = broker.request_perturbation(by_sp[0]["condition_id"])
    if p1_obs is None or broker.budget.perts_used != 1:
        raise RuntimeError("Failed to generate public donor Probe 1 cleanly before commit")
    p2_cid = by_sp[1]["condition_id"]
    return {
        "partial_xml": fixture["donor_partial_xml"],
        "baseline_obs": base_obs,
        "probe1_obs": p1_obs,
        "purchase_probe2_fn": (lambda: broker.request_perturbation(p2_cid)),
        "sedml": fixture["donor_sedml"],
        "donor_family": fixture["donor_family"],
        "donor_origin": "synthetic_fixture",
    }


def build_synthetic_donor_trajectory_bundles() -> list[dict[str, Any]]:
    """Returns public-only `(baseline, probe_1, lazy purchase_probe2_fn)` donor bundles for both families."""
    return [
        _collect_public_donor_bundle(get_synthetic_family1_fixtures()),
        _collect_public_donor_bundle(get_synthetic_family2_fixtures()),
    ]


# ---------------------------------------------------------------------------
# 3. End-to-End Family Transfer & Prospective Holdout Evaluator (Policy Parity)
# ---------------------------------------------------------------------------

def _fit_best_1rxn_native_incumbent(
    partial_xml: str,
    observations: Sequence[dict[str, Any]],
    sedml: SedmlSpec,
    *,
    broker: ExperimentBroker | None = None,
    beam_k: int = 6,
) -> dict[str, Any]:
    """
    Fits the strongest 1-reaction native incumbent on `observations`, charging ALL support evals,
    compiles, and Nelder-Mead polish forward simulations through `broker.budget` when supplied.
    """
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
        max_species_for_3way=max(5, len(F_obs)),
    )
    if broker is not None and not broker.budget.charge_support_eval(min(len(single_lib), 64)):
        return {
            "valid": False,
            "reactions": [],
            "sbml_xml": partial_xml,
            "train_smape": 1.0,
            "exec_key": make_v21_bundle_exec_key([]),
            "exec_hash": v21_bundle_exec_hash([]),
            "hard_tminus_ok": False,
        }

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

    fit_target: Any = broker if broker is not None else partial_xml
    best_eligible: dict[str, Any] | None = None
    best_any: dict[str, Any] | None = None
    for _, rx in scored[:beam_k]:
        if broker is not None and broker.budget.exhausted():
            break
        raw = fit_v21_reaction_bundle(
            fit_target,
            [rx],
            list(observations),
            F_obs,
            allowed,
            bnd,
            sp_meds,
            existing_rpm,
            sedml=sedml,
            hard_tminus_check=True,
            polish=True,
        )
        fu = _unpack_v21_fit(raw, partial_xml)
        if not fu["valid"]:
            continue
        if best_any is None or fu["train_smape"] < best_any["train_smape"] - 1e-9:
            best_any = fu
        if fu["hard_tminus_ok"] and (best_eligible is None or fu["train_smape"] < best_eligible["train_smape"] - 1e-9):
            best_eligible = fu

    if best_eligible is not None:
        return best_eligible
    if best_any is not None:
        return best_any
    base_raw = fit_v21_reaction_bundle(
        fit_target,
        [],
        list(observations),
        F_obs,
        allowed,
        bnd,
        sp_meds,
        existing_rpm,
        sedml=sedml,
        hard_tminus_check=True,
        polish=False,
    )
    return _unpack_v21_fit(base_raw, partial_xml)


def _refit_existing_candidate_on_admitted(
    broker: ExperimentBroker,
    partial_xml: str,
    reactions: Sequence[dict[str, Any]],
    admitted_obs: Sequence[dict[str, Any]],
    sedml: SedmlSpec,
    *,
    hard_tminus_check: bool = True,
) -> dict[str, Any]:
    """Refits an existing candidate structure on `admitted_obs` strictly through `broker` (`polish=True`)."""
    ctx = extract_public_species_context(partial_xml, admitted_obs)
    raw = fit_v21_reaction_bundle(
        broker,
        [dict(r) for r in reactions],
        list(admitted_obs),
        ctx["F_obs"],
        ctx["allowed_species"],
        ctx["boundary_species"],
        ctx["sp_meds"],
        ctx["existing_rpm"],
        sedml=sedml,
        hard_tminus_check=hard_tminus_check,
        polish=bool(reactions),
    )
    fu = _unpack_v21_fit(raw, partial_xml)
    orig_by_key = {make_v21_reaction_exec_key(r): r for r in reactions}
    preserved_rxns: list[dict[str, Any]] = []
    for fr in fu["reactions"]:
        ek = make_v21_reaction_exec_key(fr)
        fr_c = dict(fr)
        if ek in orig_by_key and "transport_provenance" in orig_by_key[ek]:
            fr_c["transport_provenance"] = dict(orig_by_key[ek]["transport_provenance"])
        preserved_rxns.append(fr_c)
    fu["reactions"] = preserved_rxns
    return fu


def _run_recipient_policy_parity_episode(
    rec_truth: str,
    rec_partial: str,
    rec_sedml: SedmlSpec,
    anon_bank: dict[str, Any],
) -> dict[str, Any]:
    """
    Executes one closed-loop Recipient episode (`B_pert = 2`) with 100% paid-controller policy parity
    (`Codex P0-8` & `P1-3`):
      - Single `ExperimentBroker` (`NumericalBudget(128 / 4096 / 2048 / 180s, max_perts=2)`) charging
        EVERY incumbent fit, motif retrieval fit, active-probe ensemble simulation, and post-Probe-2 refit.
      - Slot 1: fits 1-rxn native incumbent + retrieves `max_motifs=1` (`max_ode_fits_per_motif=3`)
        connected 2-reaction challenger with `require_hard_tminus=True`.
      - Active Probe 2 selection using the EXACT frozen tolerances (`abs_fit_tol=0.03, rel_fit_tol=0.35`).
      - Post-Probe-2: refits ONLY the existing Slot-1 incumbent and Slot-1 challenger structures on
        `(baseline, probe_1, probe_2)` (ZERO second bank retrieval!), applies prospective-loss check +
        `should_challenger_displace_incumbent`, and locks write-once via `broker.lock_submission(...)`.
    """
    rec_broker = ExperimentBroker(rec_truth, rec_partial, rec_sedml, budget=NumericalBudget(max_perts=2))
    rec_base = rec_broker.get_baseline()
    p1_act = rec_broker.action_menu[0]
    rec_p1 = rec_broker.request_perturbation(p1_act["condition_id"])
    if rec_p1 is None:
        raise RuntimeError("Recipient Probe 1 failed")

    obs_slot1 = [rec_base, rec_p1]
    incumbent_slot1 = _fit_best_1rxn_native_incumbent(
        rec_partial,
        obs_slot1,
        rec_sedml,
        broker=rec_broker,
        beam_k=6,
    )

    retrieved_slot1 = retrieve_v21_recipient_motifs(
        anon_bank,
        rec_partial,
        obs_slot1,
        sedml=rec_sedml,
        broker=rec_broker,
        max_motifs=1,
        max_ode_fits_per_motif=3,
        require_hard_tminus=True,
        polish=True,
    )
    if not retrieved_slot1:
        # Spend Probe 2 via ordinary species-balanced fallback & enforce mandatory hard-T- abstention if still refuted
        purchased_cids = {str(o.get("condition_id", "")) for o in obs_slot1}
        avail_fb = [a for a in rec_broker.action_menu if str(a["condition_id"]) not in purchased_cids]
        admitted_fb = list(obs_slot1)
        if avail_fb:
            p2_fb = rec_broker.request_perturbation(avail_fb[0]["condition_id"])
            if p2_fb is not None:
                admitted_fb.append(p2_fb)
        inc_fb = _refit_existing_candidate_on_admitted(
            rec_broker,
            rec_partial,
            incumbent_slot1["reactions"],
            admitted_fb,
            rec_sedml,
            hard_tminus_check=True,
        )
        fb_xml = inc_fb["sbml_xml"] if (inc_fb["valid"] and inc_fb["hard_tminus_ok"]) else rec_partial
        rec_broker.lock_submission(fb_xml)
        return {
            "status": "no_motif_retrieved_at_slot1",
            "broker": rec_broker,
            "admitted_obs": admitted_fb,
            "locked_xml": rec_broker.locked_submission_xml,
            "locked_sha256": rec_broker.locked_submission_sha256,
        }

    slot1_motif = retrieved_slot1[0]
    chal_slot1 = {
        "valid": True,
        "reactions": slot1_motif["full_reactions"],
        "sbml_xml": slot1_motif["sbml_xml"],
        "train_smape": slot1_motif["train_smape"],
        "exec_key": slot1_motif["exec_key"],
        "exec_hash": slot1_motif["exec_hash"],
        "hard_tminus_ok": True,
    }

    # Exact frozen paid-controller active-probe tolerances: `abs_fit_tol=0.03, rel_fit_tol=0.35`!
    probe_sel = select_v21_incumbent_challenger_probe(
        rec_partial,
        rec_sedml,
        obs_slot1,
        rec_broker.action_menu,
        incumbent_slot1,
        chal_slot1,
        broker=rec_broker,
        abs_fit_tol=0.03,
        rel_fit_tol=0.35,
    )
    rec_p2 = rec_broker.request_perturbation(probe_sel["selected_action"]["condition_id"])
    if rec_p2 is None:
        raise RuntimeError("Recipient Probe 2 failed")

    # Prospective prediction error on newly purchased Probe 2 BEFORE refitting (charged to `rec_broker`)!
    sim_inc_p2_pre = rec_broker.simulate_candidate(
        incumbent_slot1["sbml_xml"],
        overrides=rec_p2["overrides"],
        max_points=len(rec_p2["time"]),
    )
    sim_chal_p2_pre = rec_broker.simulate_candidate(
        chal_slot1["sbml_xml"],
        overrides=rec_p2["overrides"],
        max_points=len(rec_p2["time"]),
    )
    if sim_inc_p2_pre is None or sim_chal_p2_pre is None:
        raise RuntimeError("Recipient prospective Probe-2 evaluation ran out of budget or failed")
    prospective_p2_err_inc = float(compute_trajectory_smape(rec_p2["conc"], sim_inc_p2_pre["conc"]))
    prospective_p2_err_chal = float(compute_trajectory_smape(rec_p2["conc"], sim_chal_p2_pre["conc"]))

    # Post-Probe-2: refit ONLY existing Slot-1 incumbent & existing Slot-1 challenger (NO second retrieval!)
    admitted_obs = [rec_base, rec_p1, rec_p2]
    incumbent_final = _refit_existing_candidate_on_admitted(
        rec_broker,
        rec_partial,
        incumbent_slot1["reactions"],
        admitted_obs,
        rec_sedml,
        hard_tminus_check=True,
    )
    chal_final = _refit_existing_candidate_on_admitted(
        rec_broker,
        rec_partial,
        chal_slot1["reactions"],
        admitted_obs,
        rec_sedml,
        hard_tminus_check=True,
    )

    slot1_motif_keys = {make_v21_reaction_exec_key(r) for r in slot1_motif["motif_reactions"]}
    retained_motif_rxns = [
        r for r in chal_final["reactions"] if make_v21_reaction_exec_key(r) in slot1_motif_keys
    ]
    if len(retained_motif_rxns) != 2:
        chal_final["valid"] = False

    displacement = should_challenger_displace_incumbent(incumbent_final, chal_final)
    # Enforce prospective committed-probe veto parity (`P0-12` / `P1-3`): challenger cannot displace if it
    # lost prospectively on committed Probe 2 by > 0.05 SMAPE!
    prospective_loss_veto = bool(
        probe_sel["active_probe_status"] == "active_discriminating_probe"
        and (prospective_p2_err_chal > prospective_p2_err_inc + 0.05)
    )
    if prospective_loss_veto and displacement["challenger_displaced_incumbent"]:
        displacement = {
            **displacement,
            "challenger_displaced_incumbent": False,
            "reason": "vetoed_by_prospective_probe2_prediction_loss",
        }

    selected_xml = (
        chal_final["sbml_xml"] if displacement["challenger_displaced_incumbent"] else incumbent_final["sbml_xml"]
    )
    rec_broker.lock_submission(selected_xml)

    return {
        "status": "ok",
        "broker": rec_broker,
        "admitted_obs": admitted_obs,
        "slot1_motif": slot1_motif,
        "retained_motif_rxns": retained_motif_rxns,
        "probe_sel": probe_sel,
        "prospective_p2_err_inc": prospective_p2_err_inc,
        "prospective_p2_err_chal": prospective_p2_err_chal,
        "prospective_loss_veto": prospective_loss_veto,
        "incumbent_final": incumbent_final,
        "chal_final": chal_final,
        "displacement": displacement,
        "locked_xml": rec_broker.locked_submission_xml,
        "locked_sha256": rec_broker.locked_submission_sha256,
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
      1. Verifies strict two-phase prospective Donor `probe_2` admission (`num_admitted >= 1`,
         `committed_before_probe2 == True`, `all_comparators_succeeded == True`).
      2. Verifies `P0-7` out-of-family curation both directly AND against global-bank re-export bypass!
      3. Runs closed-loop 7-species Recipient (`B_pert = 2`) under 100% paid-controller policy parity
         (`abs_fit_tol=0.03, rel_fit_tol=0.35`, single pre-Probe-2 retrieval, all fits charged to
         `rec_broker`, write-once `rec_broker.lock_submission` digest verified!).
      4. Evaluates exact `locked_submission_xml` prospectively on withheld `holdout_probe` against:
         - ALL refitted proper subedits,
         - Fair matched-budget JOINT-PAIR 2-reaction native rival (`polish_all=True`, `step_beam_k=6`), AND
         - Kinetics-preserving `shuffled_bank` control run under identical `require_hard_tminus=True` policy!
    """
    admitted_receipts = [r for r in donor_adm_report.get("admission_receipts", []) if r.get("admitted")]
    donor_passed = bool(
        donor_adm_report["num_admitted"] >= 1
        and donor_adm_report.get("committed_before_probe2") is True
        and all(r.get("committed_before_probe2") is True and r.get("all_comparators_succeeded") is True for r in admitted_receipts)
    )
    admitted_ids = [e["motif"]["motif_id"] for e in donor_adm_report["admitted_motifs"]]

    # 1. Verify direct same-family exclusion AND fail-closed block against global-bank re-export (`P0-7`)
    same_fam_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=fixture["donor_family"])
    same_fam_ids = {m["motif_id"] for m in same_fam_bank["motifs"]}
    global_stripped = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=None)
    reexport_blocked_ok = False
    if global_stripped["same_family_excluded"] is False:
        try:
            export_v21_recipient_motif_bank(global_stripped, recipient_family=fixture["donor_family"])
        except ValueError:
            reexport_blocked_ok = True
    same_family_excluded_ok = bool(
        all(mid not in same_fam_ids for mid in admitted_ids) and reexport_blocked_ok
    )

    # 2. Export anonymized bank for out-of-family recipient & run strict zero-leak audit
    anon_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=fixture["recipient_family"])
    leak_audit = audit_motif_bank_zero_leak(
        anon_bank,
        forbidden_tokens=all_donor_forbidden_tokens,
        require_same_family_excluded=True,
    )

    # 3. Closed-loop Recipient episode (`B_pert = 2`, 100% paid-controller policy parity)
    rec_partial = fixture["recipient_partial_xml"]
    rec_truth = fixture["recipient_truth_xml"]
    rec_sedml = fixture["recipient_sedml"]
    ep = _run_recipient_policy_parity_episode(rec_truth, rec_partial, rec_sedml, anon_bank)
    if ep["status"] != "ok":
        return {
            "family_label": fixture["family_label"],
            "passed": False,
            "failure_stage": ep["status"],
            "donor_admission": donor_adm_report,
        }

    rec_broker: ExperimentBroker = ep["broker"]
    locked_xml = str(ep["locked_xml"])
    locked_sha = str(ep["locked_sha256"])
    lock_verified_ok = bool(
        rec_broker.locked
        and (not rec_broker.budget.exhausted())
        and len(locked_sha) == 64
        and hashlib.sha256(locked_xml.encode("utf-8")).hexdigest() == locked_sha
    )

    # 4. Prospectively withheld `holdout_probe` counterfactuals against joint-pair native rival (`P0-8`)
    holdout_obs = _package_withheld_observation(
        rec_truth,
        rec_partial,
        rec_sedml,
        "holdout_probe",
        fixture["holdout_overrides"],
    )
    native_budget = NumericalBudget(max_perts=2)
    counterfactual = evaluate_motif_vs_subedits_and_native(
        rec_partial,
        ep["retained_motif_rxns"],
        ep["admitted_obs"],
        rec_sedml,
        withheld_observations=[holdout_obs],
        native_step_beam_k=6,
        margin_tol=margin_tol,
        hard_tminus_check=True,
        locked_whole_xml=locked_xml,
        native_budget=native_budget,
    )
    locked_digest_matches_scored_ok = bool(counterfactual["whole_xml_sha256"] == locked_sha)

    # 5. Kinetics-preserving shuffled-bank negative comparison under IDENTICAL `require_hard_tminus=True` policy (`P1-3`)
    shuffled_bank = build_shuffled_bank_control(anon_bank, seed=20261210)
    orig_kinds = Counter(
        r["abstract_kinetic_spec"]["kind"]
        for m in anon_bank["motifs"]
        for r in m["reactions"]
    )
    shuf_kinds = Counter(
        r["abstract_kinetic_spec"]["kind"]
        for m in shuffled_bank["motifs"]
        for r in m["reactions"]
    )
    shuffled_kinetics_preserved_ok = bool(orig_kinds == shuf_kinds and len(orig_kinds) > 0)

    ep_shuf = _run_recipient_policy_parity_episode(rec_truth, rec_partial, rec_sedml, shuffled_bank)
    shuf_locked_xml = str(ep_shuf["locked_xml"])
    sim_shuf_h = simulate_sbml(
        shuf_locked_xml,
        rec_sedml,
        initial_conc_overrides=holdout_obs["overrides"],
        max_points=len(holdout_obs["time"]),
    )
    withheld_smape_shuffled = float(compute_trajectory_smape(holdout_obs["conc"], sim_shuf_h["conc"]))
    withheld_whole = counterfactual["withheld_smape_whole"]
    margin_vs_shuffled = (
        float(withheld_smape_shuffled - withheld_whole) if withheld_whole is not None else -1.0
    )
    beats_shuffled = bool(withheld_whole is not None and margin_vs_shuffled >= margin_tol)

    rms_whole = evaluate_reaction_recovery(rec_truth, rec_partial, locked_xml)
    rms_native = evaluate_reaction_recovery(rec_truth, rec_partial, counterfactual["native_rival_sbml_xml"])

    probe_sel = ep["probe_sel"]
    displacement = ep["displacement"]
    passed = bool(
        donor_passed
        and same_family_excluded_ok
        and leak_audit["zero_leak_ok"]
        and lock_verified_ok
        and locked_digest_matches_scored_ok
        and probe_sel["active_probe_status"] == "active_discriminating_probe"
        and displacement["challenger_displaced_incumbent"]
        and counterfactual["beats_all_subedits"]
        and counterfactual["beats_native_rival"]
        and shuffled_kinetics_preserved_ok
        and beats_shuffled
    )

    return {
        "family_label": fixture["family_label"],
        "passed": passed,
        "donor_prospective_admission_passed": donor_passed,
        "donor_committed_before_probe2": donor_adm_report.get("committed_before_probe2"),
        "donor_num_admitted": donor_adm_report["num_admitted"],
        "donor_admission_receipts": donor_adm_report["admission_receipts"],
        "same_family_excluded_ok": same_family_excluded_ok,
        "stripped_global_reexport_blocked_ok": reexport_blocked_ok,
        "zero_leak_audit": leak_audit,
        "lock_verified_ok": lock_verified_ok,
        "locked_submission_sha256": locked_sha,
        "locked_digest_matches_scored_ok": locked_digest_matches_scored_ok,
        "retrieved_motif_id": ep["slot1_motif"]["motif_id"],
        "retrieved_role_binding": ep["slot1_motif"]["role_binding"],
        "active_probe_status": probe_sel["active_probe_status"],
        "active_probe_commitment": probe_sel["commitment"],
        "prospective_probe2_error": {
            "incumbent_err": round(ep["prospective_p2_err_inc"], 6),
            "challenger_err": round(ep["prospective_p2_err_chal"], 6),
            "prospective_loss_veto_triggered": ep["prospective_loss_veto"],
        },
        "incumbent_displacement": displacement,
        "recipient_counterfactual": {
            k: v for k, v in counterfactual.items() if not k.endswith("_sbml_xml")
        },
        "shuffled_kinetics_preserved_ok": shuffled_kinetics_preserved_ok,
        "withheld_smape_shuffled_bank": round(withheld_smape_shuffled, 6),
        "margin_vs_shuffled_bank": round(margin_vs_shuffled, 6),
        "beats_shuffled_bank": beats_shuffled,
        "structural_recovery_f1_with_modifiers": {
            "transferred_whole_2rxn": rms_whole["rms_with_modifiers"]["f1"],
            "matched_budget_native_rival": rms_native["rms_with_modifiers"]["f1"],
        },
        "recipient_budget_receipt": rec_broker.locked_budget_receipt,
        "native_rival_budget_receipt": native_budget.receipt(),
    }


# ---------------------------------------------------------------------------
# 4. Two Explicit Negative Controls (`incumbent_already_correct` & `indistinguishable`)
# ---------------------------------------------------------------------------

def run_negative_control_incumbent_already_correct(anon_bank: dict[str, Any]) -> dict[str, Any]:
    """
    Negative Control 1 (`incumbent_already_correct`):
      - Recipient ground-truth missing mechanism IS a single simple native conversion (`NC1_A -> NC1_B`
        mass_action on a 3-species chain `NC1_A -> NC1_B -> NC1_C` where `NC1_B -> NC1_C` is in `partial.xml`).
      - Verifies that the native 1-reaction incumbent reproduces the ground-truth ODE, that the
        incumbent-challenger replacement rule RETAINS the incumbent (`challenger_displaced_incumbent == False`)
        without bloating with a spurious transferred 2-reaction edit, and that `broker.lock_submission`
        commits the exact scored XML write-once (`Codex P1-3`).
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
    if p1_obs is None:
        raise RuntimeError("Negative Control 1 Probe 1 failed")
    obs_list = [base_obs, p1_obs]

    incumbent_fit = _fit_best_1rxn_native_incumbent(partial_xml, obs_list, sedml, broker=broker, beam_k=6)

    # Attempt to retrieve a transferred 2-reaction challenger under identical paid policy (`require_hard_tminus=True`)
    retrieved_on_inc = retrieve_v21_recipient_motifs(
        anon_bank,
        partial_xml,
        obs_list,
        incumbent_rxns=incumbent_fit["reactions"],
        sedml=sedml,
        broker=broker,
        max_motifs=1,
        max_ode_fits_per_motif=3,
        require_hard_tminus=True,
        polish=True,
    )
    retrieved_standalone = retrieve_v21_recipient_motifs(
        anon_bank,
        partial_xml,
        obs_list,
        incumbent_rxns=None,
        sedml=sedml,
        broker=broker,
        max_motifs=1,
        max_ode_fits_per_motif=3,
        require_hard_tminus=True,
        polish=True,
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

    # Commit write-once via `broker.lock_submission` and score ONLY `broker.locked_submission_xml` (`P1-3`)!
    broker.lock_submission(selected_xml)
    locked_xml = str(broker.locked_submission_xml)
    locked_sha = str(broker.locked_submission_sha256)
    lock_verified_ok = bool(
        broker.locked
        and (not broker.budget.exhausted())
        and hashlib.sha256(locked_xml.encode("utf-8")).hexdigest() == locked_sha
    )

    holdout_obs = _package_withheld_observation(
        truth_xml,
        partial_xml,
        sedml,
        "neg1_holdout",
        {"NC1_A": 3.2, "NC1_B": 0.05, "NC1_C": 0.4},
    )
    sim_sel_h = simulate_sbml(locked_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    holdout_smape = float(compute_trajectory_smape(holdout_obs["conc"], sim_sel_h["conc"]))
    rms = evaluate_reaction_recovery(truth_xml, partial_xml, locked_xml)
    spurious_transferred = sum(1 for r in selected_rxns if "transport_provenance" in r)

    passed = bool(
        lock_verified_ok
        and (not decision["challenger_displaced_incumbent"])
        and spurious_transferred == 0
        and holdout_smape < 0.01
        and rms["rms_with_modifiers"]["f1"] == 1.0
    )
    return {
        "passed": passed,
        "lock_verified_ok": lock_verified_ok,
        "locked_submission_sha256": locked_sha,
        "challenger_displaced_incumbent": decision["challenger_displaced_incumbent"],
        "decision_reason": decision["reason"],
        "incumbent_train_smape": round(float(incumbent_fit["train_smape"]), 6),
        "challenger_train_smape": round(float(challenger_fit["train_smape"]), 6),
        "retained_holdout_smape": round(holdout_smape, 6),
        "retained_f1_with_modifiers": rms["rms_with_modifiers"]["f1"],
        "spurious_transferred_reactions_locked": spurious_transferred,
        "budget_receipt": broker.locked_budget_receipt,
    }


def run_negative_control_observationally_indistinguishable() -> dict[str, Any]:
    """
    Negative Control 2 (`observationally_indistinguishable`):
      Tests THREE observational equivalence / parameter-uncertainty cases across ALL legal interventions:
        1. `participant_modifier_overlap`: `[A_sp] -> [B_sp]` with `kinetic_terms=[("A_sp", 1)]` and
           `declared_modifiers=[]` vs `declared_modifiers=["A_sp"]` (`exporter_policy="preserve"`).
        2. `constant_boundary_confounding`: `[A_sp] -> [B_sp]` (`rate * A_sp`) vs `[A_sp] -> [B_sp]`
           (`rate' * A_sp * Bnd_const`, `declared_modifiers=["Bnd_const"]`) where `Bnd_const === 2.0`.
        3. `independent_rate_uncertainty_overlap` (`Codex P0-12`): unit source `[] -> [Eq_sp]` + unit sink
           `[Eq_sp] -> []` at equilibrium `[Eq_sp] === 1.0` vs challenger with +5% stronger source (`1.05`),
           which lies strictly inside independent `{0.85, 1.0, 1.15}` per-parameter uncertainty!
      Verifies every case triggers `active_probe_status == "indistinguishable_fallback"`.
    """
    sp_specs = [
        ("A_sp", 1.8, False),
        ("B_sp", 0.4, False),
        ("Bnd_const", 2.0, True),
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

    fit_a_inc = _unpack_v21_fit(
        fit_v21_reaction_bundle(
            broker,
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
            broker,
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
        broker=broker,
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
            broker,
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
        broker=broker,
    )

    # --- Subcase C (Codex P0-12): Independent Per-Parameter Uncertainty Overlap at Equilibrium ---
    eq_sp = [("Eq_sp", 1.0, False)]
    eq_partial = _build_synthetic_sbml_l3v1("neg2_eq", "comp_eq", 1.0, eq_sp, [], [])
    eq_inc_xml = _build_synthetic_sbml_l3v1(
        "neg2_eq",
        "comp_eq",
        1.0,
        eq_sp,
        [("k_src", 1.0), ("k_snk", 1.0)],
        [
            ("rx_src", [], [("Eq_sp", 1)], [], "k_src", False),
            ("rx_snk", [("Eq_sp", 1)], [], [], "k_snk * Eq_sp", False),
        ],
    )
    eq_chal_xml = _build_synthetic_sbml_l3v1(
        "neg2_eq",
        "comp_eq",
        1.0,
        eq_sp,
        [("k_src", 1.05), ("k_snk", 1.0)],
        [
            ("rx_src", [], [("Eq_sp", 1)], [], "k_src", False),
            ("rx_snk", [("Eq_sp", 1)], [], [], "k_snk * Eq_sp", False),
        ],
    )
    eq_broker = ExperimentBroker(eq_inc_xml, eq_partial, sedml, budget=NumericalBudget(max_perts=2))
    eq_base = eq_broker.get_baseline()
    probe_c = select_v21_incumbent_challenger_probe(
        eq_partial,
        sedml,
        [eq_base],
        eq_broker.action_menu,
        {"valid": True, "sbml_xml": eq_inc_xml, "train_smape": 0.0, "exec_key": ("inc_eq",), "exec_hash": "inc_eq_hash"},
        {"valid": True, "sbml_xml": eq_chal_xml, "train_smape": 0.02, "exec_key": ("chal_eq",), "exec_hash": "chal_eq_hash"},
        broker=eq_broker,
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
    sub_c_ok = bool(
        probe_c["active_probe_status"] == "indistinguishable_fallback"
        and (not probe_c["separation_above_allowance"])
    )

    all_fb = bool(
        probe_a["active_probe_status"] == "indistinguishable_fallback"
        and probe_b["active_probe_status"] == "indistinguishable_fallback"
        and probe_c["active_probe_status"] == "indistinguishable_fallback"
    )
    return {
        "passed": bool(sub_a_ok and sub_b_ok and sub_c_ok),
        "active_probe_status": (
            "indistinguishable_fallback"
            if all_fb
            else f"mismatch({probe_a['active_probe_status']},{probe_b['active_probe_status']},{probe_c['active_probe_status']})"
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
        "subcase_independent_rate_uncertainty_overlap": {
            "passed": sub_c_ok,
            "active_probe_status": probe_c["active_probe_status"],
            "separation_above_allowance": probe_c["separation_above_allowance"],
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
      - Family 1 Donor lazy post-commit `probe_2` admission + out-of-family 7-species Recipient transfer
      - Family 2 Donor lazy post-commit `probe_2` admission + out-of-family 7-species Recipient transfer
      - Negative Control 1 (`incumbent_already_correct` -> retains & locks incumbent)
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
        probe2_obs=bnd1["purchase_probe2_fn"],
        sedml=bnd1["sedml"],
        donor_family=bnd1["donor_family"],
        donor_origin=bnd1["donor_origin"],
        margin_tol=margin_tol,
        budget=NumericalBudget(max_perts=2),
    )
    adm2 = extract_and_admit_v21_motifs_from_donor(
        partial_xml=bnd2["partial_xml"],
        baseline_obs=bnd2["baseline_obs"],
        probe1_obs=bnd2["probe1_obs"],
        probe2_obs=bnd2["purchase_probe2_fn"],
        sedml=bnd2["sedml"],
        donor_family=bnd2["donor_family"],
        donor_origin=bnd2["donor_origin"],
        margin_tol=margin_tol,
        budget=NumericalBudget(max_perts=2),
    )

    combined_raw_bank = {
        "entries": adm1["admitted_motifs"] + adm2["admitted_motifs"],
        "all_donor_families": [fix1["donor_family"], fix2["donor_family"]],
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

    # Export clean out-of-family bank for Negative Control 1 recipient family `"neg1_recipient_family"`
    nc1_anon_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family="neg1_recipient_family")
    global_anon_bank = export_v21_recipient_motif_bank(combined_raw_bank, recipient_family=None)
    neg1_res = run_negative_control_incumbent_already_correct(nc1_anon_bank)
    neg2_res = run_negative_control_observationally_indistinguishable()

    all_passed = bool(
        fam1_res["passed"]
        and fam2_res["passed"]
        and neg1_res["passed"]
        and neg2_res["passed"]
    )

    report = {
        "suite": "hegel_v21_zero_paid_synthetic_admission_v2_policy_parity",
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
        "family_1_holdout_whole_vs_sub_vs_native_vs_shuffled": [
            report["family_1"].get("recipient_counterfactual", {}).get("withheld_smape_whole"),
            report["family_1"].get("recipient_counterfactual", {}).get("withheld_smape_best_subedit"),
            report["family_1"].get("recipient_counterfactual", {}).get("withheld_smape_native_rival"),
            report["family_1"].get("withheld_smape_shuffled_bank"),
        ],
        "family_2_passed": report["family_2"]["passed"],
        "family_2_holdout_whole_vs_sub_vs_native_vs_shuffled": [
            report["family_2"].get("recipient_counterfactual", {}).get("withheld_smape_whole"),
            report["family_2"].get("recipient_counterfactual", {}).get("withheld_smape_best_subedit"),
            report["family_2"].get("recipient_counterfactual", {}).get("withheld_smape_native_rival"),
            report["family_2"].get("withheld_smape_shuffled_bank"),
        ],
        "neg_control_incumbent_correct_passed": report["neg_control_incumbent_correct"]["passed"],
        "neg_control_indistinguishable_passed": report["neg_control_indistinguishable"]["passed"],
    }, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(_main())
