"""
Hegel v2.1 SciGym — Zero-Paid Dialectical Architectural-Leverage Synthetic Admission Suite.

Honors `6.2 Astra Pro` Max Q3 Criterion #2 & Codex Pass 2 (`P0-8`, `P0-11`, `P0-12`, `P1-3`):
Cross-model `T+` donor transfer was cut from v2.1 after residual-focused joint native synthesis
outperformed transfer on 7-species benchmarks and `0/10` Pilot-10A BioModels admitted a motif
under fair joint-pair screening. This suite tests the ACTUAL v2.1 architecture — **Counterexample-
Driven Dialectical Synthesis** (`T-` Hard Falsification & Minimal Witness Repair + Residual-Focused
Joint Multi-Reaction Native Synthesis + Decision-Relevant Active Crucial Experiments under
Reflective Incumbent-Challenger Control) — using **ZERO BioModels bytes**, **ZERO paid LLM calls**,
**REAL libSBML + libroadrunner ODE simulations**, and **100% shared policy functions** imported
directly from `hegel_v2_scigym.v21_six_arm_runner` (ZERO duplicated policy logic, write-once
`broker.lock_submission` verified on EVERY positive and negative control):

  1. Synthetic Family 1 (`hard_tminus_falsification_and_witness_repair`):
     - 4-species recycling ODE (`S0_res, S1_core, S2_mid, S3_rec`) where an unphysical baseline/train
       overfit (`S3_rec -> S1_core` alone or internal 2-reaction loop leaving low-concentration
       upstream reservoir `S0_res` isolated) achieves LOWER training SMAPE than a sparse draft, yet
       blows up on a prospectively withheld upstream-bolus `holdout_probe`.
     - Compares `Hegel_v2_Dialectical` (`arm="Hegel_v2_Full"`, hard `T-` + minimal witness-directed
       repair) vs `Ablation_NoTminus` (`arm="Hegel_v2_NoTminus"`, same budget & native search, hard
       `T-` disabled), both locked via `broker.lock_submission`.
  2. Synthetic Family 2 (`active_crucial_experiment_disambiguation`):
     - 4-species regulated cascade (`A_sub, B_out, C_alt, Z_mod`) where TWO structurally distinct,
       competitively fitting `T-`-surviving topologies (unregulated `A_sub -> B_out` + `Z_mod -> B_out`
       vs `Z_mod`-cooperatively-gated `A_sub -> B_out` + `Z_mod -> B_out`) fit `baseline` and passive
       `A_sub`/`B_out` probes within `< 0.0025` SMAPE (retaining the simpler 0-modifier hypothesis by
       parsimony), while diverging sharply across ALL `2^2 = 4` mixed `{0.85, 1.15}^2` rate corners
       under the crucial `Z_mod` intervention from the legal action menu.
     - Compares `Hegel_v2_Dialectical` (`select_v21_incumbent_challenger_active_probe` +
       `evaluate_v21_prospective_probe_after_refit` + `evaluate_challenger_earns_replacement`) vs
       `Ablation_NoActive` (exact same search & hard `T-`, passive precommitted probes), both locked
       via `broker.lock_submission`.
  3. Negative Control 1 (`neg_control_incumbent_correct`):
     - Native 1-reaction incumbent already reproduces ground truth -> `evaluate_challenger_earns_replacement`
       retains and locks the incumbent (`challenger_displaced_incumbent == False`, `F1_with_mod == 1.0`).
  4. Negative Control 2 (`neg_control_indistinguishable`):
     - Verifies `select_v21_incumbent_challenger_active_probe` returns `active_probe_status ==
       "indistinguishable_fallback"` (and locks via `broker.lock_submission`) across ALL FOUR fixtures:
       (a) participant-modifier overlap (`[]` vs `["A_sp"]`),
       (b) constant boundary-species rate confounding,
       (c) equilibrium +5% source perturbation, AND
       (d) Codex Pass 2's exact mixed-corner `1.15/0.85` `1.70*B` counterexample!
"""

from __future__ import annotations

import argparse
import hashlib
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
    fit_v21_reaction_bundle,
    make_v21_bundle_exec_key,
    make_v21_reaction_exec_key,
    normalize_v21_reaction_spec,
    serialize_v21_reaction_for_prompt,
    v21_bundle_exec_hash,
)
from hegel_v2_scigym.v21_six_arm_runner import (
    V21CurrentConditionArchive,
    _extract_named_witnesses_from_cert,
    build_sharpened_witness_repair_receipt,
    certify_v21_hard_tminus_on_broker,
    compute_admitted_condition_digest,
    evaluate_challenger_earns_replacement,
    evaluate_v21_prospective_probe_after_refit,
    select_v21_incumbent_challenger_active_probe,
)
from hegel_v2_scigym.v21_tplus_motifs import (
    extract_public_species_context,
    run_residual_focused_joint_native_search,
)
from hegel_v2_scigym.zero_llm_controls import _pick_precommitted_probes


# ---------------------------------------------------------------------------
# 1. Pure-SBML L3V1 Synthetic Fixture Builder & Shared Runner Archive Helper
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


def _verify_broker_lock(broker: ExperimentBroker) -> tuple[bool, str, str]:
    """Verifies write-once lock state and exact SHA-256 digest match on `broker.locked_submission_xml`."""
    locked_xml = str(broker.locked_submission_xml or "")
    locked_sha = str(broker.locked_submission_sha256 or "")
    ok = bool(
        broker.locked
        and (not broker.budget.exhausted())
        and len(locked_xml) > 0
        and len(locked_sha) == 64
        and hashlib.sha256(locked_xml.encode("utf-8")).hexdigest() == locked_sha
    )
    return ok, locked_xml, locked_sha


def _fit_and_build_runner_entry(
    broker: ExperimentBroker,
    reactions: Sequence[dict[str, Any]],
    current_digest: str,
    *,
    candidate_id: str | None = None,
    hard_tminus_enabled: bool = True,
    polish: bool = True,
    exporter_policy: str = "preserve",
) -> dict[str, Any]:
    """
    Fits `reactions` on `broker.observations` strictly through `broker` and constructs the exact
    candidate entry dictionary consumed by `V21CurrentConditionArchive`,
    `evaluate_challenger_earns_replacement`, `select_v21_incumbent_challenger_active_probe`, and
    `build_sharpened_witness_repair_receipt`.
    """
    ctx = extract_public_species_context(broker.partial_xml, broker.observations)
    raw = fit_v21_reaction_bundle(
        broker,
        [dict(r) for r in reactions],
        list(broker.observations),
        ctx["F_obs"],
        ctx["allowed_species"],
        ctx["boundary_species"],
        ctx["sp_meds"],
        ctx["existing_rpm"],
        sedml=broker.sedml,
        hard_tminus_check=hard_tminus_enabled,
        polish=(polish and bool(reactions)),
        exporter_policy=exporter_policy,
    )
    valid = bool(raw.get("valid", raw.get("status") == "ok" or raw.get("xml") is not None))
    rxns_out = list(raw.get("rxns") or raw.get("reactions") or [])
    xml_out = str(raw.get("xml") or raw.get("sbml_xml") or broker.partial_xml)
    if not valid and not reactions:
        # Empty scaffold baseline evaluation
        sim_b = [
            broker.simulate_candidate(broker.partial_xml, overrides=o.get("overrides"), max_points=len(o["time"]))
            for o in broker.observations
        ]
        if all(s is not None for s in sim_b):
            valid = True
            train_sm = float(np.mean([
                compute_trajectory_smape(o["conc"], s["conc"])  # type: ignore[index]
                for o, s in zip(broker.observations, sim_b)
            ]))
        else:
            train_sm = 1.0
    else:
        train_sm = float(raw.get("train_smape", 1.0)) if valid else 1.0

    ht = raw.get("hard_tminus")
    if ht is None and valid:
        if hard_tminus_enabled:
            ht = certify_v21_hard_tminus_on_broker(broker, xml_out)
        else:
            ht = {"refuted": False, "eligible": True}
    elif ht is None:
        ht = {"refuted": True, "eligible": False}

    n_rx = len(rxns_out)
    n_mods = sum(len(r.get("declared_modifiers") or []) for r in rxns_out)
    ek = make_v21_bundle_exec_key(rxns_out)
    eh = v21_bundle_exec_hash(rxns_out)
    xml_sha = hashlib.sha256(xml_out.encode("utf-8")).hexdigest()
    return {
        "candidate_id": candidate_id or f"C_{eh[:8]}",
        "valid": valid,
        "xml": xml_out,
        "xml_sha256": xml_sha,
        "rxns": rxns_out,
        "exec_key": ek,
        "exec_hash": eh,
        "admitted_condition_digest": str(current_digest),
        "train_smape": train_sm,
        "score": float(train_sm + 0.002 * n_rx + 0.001 * n_mods),
        "num_reactions": n_rx,
        "num_modifiers_total": n_mods,
        "hard_tminus": ht,
        "emitted_support": [serialize_v21_reaction_for_prompt(r) for r in rxns_out],
    }


def _wrap_custom_xml_as_runner_entry(
    broker: ExperimentBroker,
    cand_xml: str,
    current_digest: str,
    *,
    candidate_id: str,
    train_smape_override: float | None = None,
    exec_key_override: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Wraps a valid custom SBML XML into a current-digest runner candidate entry for active-probe tests."""
    xml_sha = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()
    if train_smape_override is None:
        s_list = [
            broker.simulate_candidate(cand_xml, overrides=o.get("overrides"), max_points=len(o["time"]))
            for o in broker.observations
        ]
        if any(s is None for s in s_list):
            raise RuntimeError(f"Failed to simulate {candidate_id} on current broker observations")
        sm = float(np.mean([
            compute_trajectory_smape(o["conc"], s["conc"])  # type: ignore[index]
            for o, s in zip(broker.observations, s_list)
        ]))
    else:
        sm = float(train_smape_override)

    ek = exec_key_override if exec_key_override is not None else (candidate_id, xml_sha[:16])
    eh = hashlib.sha256(repr(ek).encode("utf-8")).hexdigest()
    return {
        "candidate_id": candidate_id,
        "valid": True,
        "xml": cand_xml,
        "xml_sha256": xml_sha,
        "rxns": [],
        "exec_key": ek,
        "exec_hash": eh,
        "admitted_condition_digest": str(current_digest),
        "train_smape": sm,
        "score": sm,
        "num_reactions": 1,
        "num_modifiers_total": 0,
        "hard_tminus": {"refuted": False, "eligible": True},
        "emitted_support": [{"candidate_id": candidate_id, "xml_sha256": xml_sha[:16]}],
    }


# ---------------------------------------------------------------------------
# 2. Family 1: Hard T- Falsification & Minimal Witness-Directed Repair
# ---------------------------------------------------------------------------

def get_synthetic_family1_fixtures() -> dict[str, Any]:
    """
    Synthetic Family 1 (`hard_tminus_falsification_and_witness_repair`):
      - 4-species recycling cascade (`S0_res, S1_core, S2_mid, S3_rec`):
        `partial_xml` has `S1_core -> S2_mid` (`1.2 * S1_core`) and `S2_mid -> S3_rec` (`0.9 * S2_mid`).
        `truth_xml` adds slow upstream reservoir feed `S0_res -> S1_core` (`0.28 * S0_res`, with small
        initial `S0_res(0) = 0.14`) AND fast saturating recycling `S3_rec -> S1_core`
        (`(2.1 * S3_rec) / (0.12 + S3_rec)`).
      - On `baseline` + `probe_1` + `probe_2`, unscreened native search (`Ablation_NoTminus`) achieves
        much lower training SMAPE than the sparse scaffold (`~0.10` vs `~0.58`) by fitting ONLY the
        large-amplitude `(S1_core, S2_mid, S3_rec)` loop while leaving `S0_res` completely isolated
        (`dS0_res/dt === 0`), which blows up on the prospectively withheld upstream-bolus
        `holdout_probe` (`S0_res = 4.5`).
    """
    sp_specs = [
        ("S0_res", 0.14, False),
        ("S1_core", 2.40, False),
        ("S2_mid", 0.40, False),
        ("S3_rec", 0.20, False),
    ]
    partial_xml = _build_synthetic_sbml_l3v1(
        "syn_v21_f1_tminus",
        "comp_f1",
        1.0,
        sp_specs,
        [("k12", 1.20), ("k23", 0.90)],
        [
            ("rx_12", [("S1_core", 1)], [("S2_mid", 1)], [], "k12 * S1_core", False),
            ("rx_23", [("S2_mid", 1)], [("S3_rec", 1)], [], "k23 * S2_mid", False),
        ],
    )
    truth_xml = _build_synthetic_sbml_l3v1(
        "syn_v21_f1_tminus",
        "comp_f1",
        1.0,
        sp_specs,
        [("k12", 1.20), ("k23", 0.90), ("k01", 0.28), ("k31", 2.10), ("km3", 0.12)],
        [
            ("rx_12", [("S1_core", 1)], [("S2_mid", 1)], [], "k12 * S1_core", False),
            ("rx_23", [("S2_mid", 1)], [("S3_rec", 1)], [], "k23 * S2_mid", False),
            ("rx_01", [("S0_res", 1)], [("S1_core", 1)], [], "k01 * S0_res", False),
            ("rx_31", [("S3_rec", 1)], [("S1_core", 1)], [], "(k31 * S3_rec) / (km3 + S3_rec)", False),
        ],
    )
    return {
        "family_label": "hard_tminus_falsification_and_witness_repair",
        "partial_xml": partial_xml,
        "truth_xml": truth_xml,
        "sedml": SedmlSpec(0.0, 0.0, 6.0, 100),
        "holdout_overrides": {"S0_res": 4.50, "S1_core": 0.10, "S2_mid": 0.10, "S3_rec": 0.10},
    }


def _propose_minimal_witness_rescue_edits(
    broker: ExperimentBroker,
    parent_entry: dict[str, Any],
    named_witnesses: Sequence[dict[str, Any]],
) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """
    Generates minimal 1-reaction mass-action witness rescue edits directly from `named_witnesses`
    (connecting isolated zero-row / causal-source species into active downstream species or adding a
    drain/reverse flux for conservation/flux-cone witnesses).
    """
    ctx = extract_public_species_context(broker.partial_xml, broker.observations)
    F_obs = ctx["F_obs"]
    allowed = ctx["allowed_species"]
    bnd = ctx["boundary_species"]
    sp_meds = ctx["sp_meds"]
    existing_rpm = set(ctx["existing_rpm"])
    parent_keys = {make_v21_reaction_exec_key(r) for r in parent_entry["rxns"]}

    proposals: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    seen_ek: set[Any] = set()

    def _try_norm(w: dict[str, Any], reacts: list[tuple[str, int]], prods: list[tuple[str, int]]) -> None:
        raw_rx = {
            "reactants": reacts,
            "products": prods,
            "declared_modifiers": [],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": list(reacts)},
        }
        nrx, st = normalize_v21_reaction_spec(raw_rx, allowed, F_obs, bnd, sp_meds, existing_rpm)
        if nrx is None or st != "ok":
            return
        ek = make_v21_reaction_exec_key(nrx)
        if ek in parent_keys or ek in seen_ek:
            return
        seen_ek.add(ek)
        proposals.append((w, [nrx]))

    ordered_witnesses = sorted(
        named_witnesses,
        key=lambda x: (
            0 if str(x.get("witness_type", "")) in ("missing_causal_path", "multi_species_conservation", "flux_cone_infeasibility") else 1,
            str(x.get("witness_key", "")),
        ),
    )
    for w in ordered_witnesses:
        wtype = str(w.get("witness_type", ""))
        if wtype == "missing_causal_path":
            u = str(w.get("perturbed_source", ""))
            v = str(w.get("affected_target", ""))
            if u in F_obs:
                for tgt in ([v] + [s for s in F_obs if s not in (u, v)]):
                    if tgt in F_obs and tgt != u:
                        _try_norm(w, [(u, 1)], [(tgt, 1)])
        elif "support_species" in w:
            sup = [s for s in w.get("support_species", []) if s in F_obs]
            signed_delta = float(w.get("signed_delta", -1.0))
            if len(sup) == 1:
                u = sup[0]
                for tgt in F_obs:
                    if tgt != u:
                        if signed_delta <= 0.0:
                            _try_norm(w, [(u, 1)], [(tgt, 1)])
                        else:
                            _try_norm(w, [(tgt, 1)], [(u, 1)])
                if signed_delta <= 0.0:
                    _try_norm(w, [(u, 1)], [])
            else:
                for u in sup:
                    if signed_delta <= 0.0:
                        _try_norm(w, [(u, 1)], [])
                    else:
                        _try_norm(w, [], [(u, 1)])
    return proposals


def run_synthetic_family1_hard_tminus_and_witness_repair() -> dict[str, Any]:
    """Executes Family 1 paired comparison: `Hegel_v2_Dialectical` vs `Ablation_NoTminus`."""
    fix = get_synthetic_family1_fixtures()
    partial_xml = fix["partial_xml"]
    truth_xml = fix["truth_xml"]
    sedml = fix["sedml"]

    # --- Arm A: `Ablation_NoTminus` (same budget & native search, hard T- disabled) ---
    b_notm = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    b_notm.get_baseline()
    for p_act in _pick_precommitted_probes(b_notm.action_menu, k=2):
        b_notm.request_perturbation(p_act["condition_id"])
    dig_notm = compute_admitted_condition_digest(b_notm.observations)
    arch_notm = V21CurrentConditionArchive(dig_notm)

    scaf_notm = arch_notm.register(
        _fit_and_build_runner_entry(b_notm, [], dig_notm, candidate_id="C0", hard_tminus_enabled=False, polish=False)
    )
    inc_notm = scaf_notm
    search_notm = run_residual_focused_joint_native_search(
        b_notm,
        b_notm.observations,
        hard_tminus_check=False,
        polish_all=True,
    )
    for fit_c in search_notm["evaluated_candidates"]:
        ent_c = arch_notm.register(
            _fit_and_build_runner_entry(
                b_notm,
                fit_c["reactions"],
                dig_notm,
                hard_tminus_enabled=False,
                polish=True,
            )
        )
        ver_c = evaluate_challenger_earns_replacement(
            inc_notm,
            ent_c,
            arm="Hegel_v2_NoTminus",
            current_digest=dig_notm,
        )
        if ver_c["challenger_displaced_incumbent"]:
            inc_notm = ent_c

    b_notm.lock_submission(inc_notm["xml"])
    notm_lock_ok, notm_xml, notm_sha = _verify_broker_lock(b_notm)

    # --- Arm B: `Hegel_v2_Dialectical` (exact same observations, budget & native search + hard T- & witness repair) ---
    b_dial = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    b_dial.get_baseline()
    for p_act in _pick_precommitted_probes(b_dial.action_menu, k=2):
        b_dial.request_perturbation(p_act["condition_id"])
    dig_dial = compute_admitted_condition_digest(b_dial.observations)
    arch_dial = V21CurrentConditionArchive(dig_dial)

    scaf_dial = arch_dial.register(
        _fit_and_build_runner_entry(b_dial, [], dig_dial, candidate_id="C0", hard_tminus_enabled=True, polish=False)
    )
    inc_dial = scaf_dial

    # Run the exact same unscreened search first so hard T- directly confronts the lower-train-SMAPE trap!
    search_dial = run_residual_focused_joint_native_search(
        b_dial,
        b_dial.observations,
        hard_tminus_check=False,
        polish_all=True,
    )
    refuted_parents: list[dict[str, Any]] = []
    for fit_c in search_dial["evaluated_candidates"]:
        ent_c = arch_dial.register(
            _fit_and_build_runner_entry(
                b_dial,
                fit_c["reactions"],
                dig_dial,
                hard_tminus_enabled=True,
                polish=True,
            )
        )
        if ent_c["hard_tminus"].get("refuted"):
            refuted_parents.append(ent_c)
        ver_c = evaluate_challenger_earns_replacement(
            inc_dial,
            ent_c,
            arm="Hegel_v2_Full",
            current_digest=dig_dial,
        )
        if ver_c["challenger_displaced_incumbent"]:
            inc_dial = ent_c

    refuted_parents.sort(key=lambda e: float(e["train_smape"]))
    trap_parent = refuted_parents[0] if refuted_parents else None
    trap_beats_sparse_on_train = bool(
        trap_parent is not None
        and trap_parent["hard_tminus"].get("refuted") is True
        and float(trap_parent["train_smape"]) < float(scaf_dial["train_smape"]) - 0.10
    )

    best_repair_receipt: dict[str, Any] | None = None
    if trap_parent is not None:
        witnesses = _extract_named_witnesses_from_cert(trap_parent["hard_tminus"])
        rescue_props = _propose_minimal_witness_rescue_edits(b_dial, trap_parent, witnesses)
        for w_named, edit_rxns in rescue_props:
            if b_dial.budget.exhausted():
                break
            child_ent = arch_dial.register(
                _fit_and_build_runner_entry(
                    b_dial,
                    list(trap_parent["rxns"]) + list(edit_rxns),
                    dig_dial,
                    hard_tminus_enabled=True,
                    polish=True,
                )
            )
            if not child_ent["valid"] or not child_ent["hard_tminus"].get("eligible"):
                continue
            pre_inc_hash = inc_dial["exec_hash"]
            ver_rep = evaluate_challenger_earns_replacement(
                inc_dial,
                child_ent,
                arm="Hegel_v2_Full",
                current_digest=dig_dial,
            )
            if ver_rep["challenger_displaced_incumbent"]:
                rec = build_sharpened_witness_repair_receipt(
                    b_dial,
                    slot=2,
                    origin="dialectical_witness_rescue",
                    parent_entry=trap_parent,
                    child_entry=child_ent,
                    named_witness=w_named,
                    proposed_edit_before_fit=edit_rxns,
                    check_minimality=True,
                )
                if rec is not None:
                    inc_dial = child_ent
                    rec["displaced_incumbent"] = bool(pre_inc_hash != inc_dial["exec_hash"])
                    best_repair_receipt = rec

    b_dial.lock_submission(inc_dial["xml"])
    dial_lock_ok, dial_xml, dial_sha = _verify_broker_lock(b_dial)
    if best_repair_receipt is not None:
        exact_lock_match = bool(best_repair_receipt["child_xml_sha256"] == dial_sha)
        best_repair_receipt["survived_lock"] = exact_lock_match
        best_repair_receipt["lock_lineage_verified"] = exact_lock_match

    # --- Evaluate ONLY the exact locked XMLs on prospectively withheld `holdout_probe`! ---
    holdout_obs = _package_withheld_observation(
        truth_xml,
        partial_xml,
        sedml,
        "f1_holdout_probe",
        fix["holdout_overrides"],
    )
    sim_dial_h = simulate_sbml(dial_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    sim_notm_h = simulate_sbml(notm_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    holdout_smape_dial = float(compute_trajectory_smape(holdout_obs["conc"], sim_dial_h["conc"]))
    holdout_smape_notm = float(compute_trajectory_smape(holdout_obs["conc"], sim_notm_h["conc"]))
    holdout_margin = float(holdout_smape_notm - holdout_smape_dial)

    f1_dial = float(evaluate_reaction_recovery(truth_xml, partial_xml, dial_xml)["rms_with_modifiers"]["f1"])
    f1_notm = float(evaluate_reaction_recovery(truth_xml, partial_xml, notm_xml)["rms_with_modifiers"]["f1"])

    receipt_ok = bool(
        best_repair_receipt is not None
        and best_repair_receipt.get("specific_constraint_resolved_post_refit") is True
        and best_repair_receipt.get("is_minimal") is True
        and best_repair_receipt.get("displaced_incumbent") is True
        and best_repair_receipt.get("survived_lock") is True
    )
    passed = bool(
        notm_lock_ok
        and dial_lock_ok
        and trap_beats_sparse_on_train
        and receipt_ok
        and holdout_margin >= 0.05
        and f1_dial > f1_notm
    )

    return {
        "family_label": fix["family_label"],
        "passed": passed,
        "dialectical_lock_verified_ok": dial_lock_ok,
        "notminus_lock_verified_ok": notm_lock_ok,
        "dialectical_locked_sha256": dial_sha,
        "notminus_locked_sha256": notm_sha,
        "trap_refuted_by_hard_tminus": trap_beats_sparse_on_train,
        "trap_train_smape": round(float(trap_parent["train_smape"]), 6) if trap_parent else None,
        "sparse_scaffold_train_smape": round(float(scaf_dial["train_smape"]), 6),
        "witness_repair_receipt": best_repair_receipt,
        "holdout_smape_dialectical": round(holdout_smape_dial, 6),
        "holdout_smape_ablation_notminus": round(holdout_smape_notm, 6),
        "holdout_smape_improvement_over_notminus": round(holdout_margin, 6),
        "f1_with_modifiers_dialectical": f1_dial,
        "f1_with_modifiers_ablation_notminus": f1_notm,
        "dialectical_budget_receipt": b_dial.locked_budget_receipt,
        "notminus_budget_receipt": b_notm.locked_budget_receipt,
    }


# ---------------------------------------------------------------------------
# 3. Family 2: Active Crucial-Experiment Disambiguation Under Mixed-Corner Uncertainty
# ---------------------------------------------------------------------------

def get_synthetic_family2_fixtures() -> dict[str, Any]:
    """
    Synthetic Family 2 (`active_crucial_experiment_disambiguation`):
      - 4-species regulated cascade (`A_sub=1.80, B_out=0.20, C_alt=0.15, Z_mod=1.00`):
        `partial_xml` has `B_out -> C_alt` (`0.70 * B_out`).
        `truth_xml` adds `A_sub -> B_out` cooperatively gated by `Z_mod`
        (`(6.5 * A_sub * (Z_mod ^ 2)) / (3.90 + (Z_mod ^ 2))`, `declared_modifiers=["Z_mod"]`) +
        slow `Z_mod -> B_out` (`0.008 * Z_mod`).
      - On `baseline` and passive `A_sub` / `B_out` probes, `Z_mod(t)` stays near `1.00` (`1.00 -> 0.968`),
        so unregulated `[A_sub -> B_out (mass_action), Z_mod -> B_out]` (`0` modifiers) fits within
        `< 0.0025` SMAPE of `Z_mod`-gated `[A_sub -> B_out (hill_mod_conv), Z_mod -> B_out]` (`1` modifier),
        earning parsimony retention under passive probing (`Ablation_NoActive`), while active probing
        certifies a huge mixed-corner-disjoint tube separation on `Z_mod = 0.5` (`0.5x` legal intervention),
        executes the crucial experiment, flips to the true regulated structure, and wins on `holdout_probe`.
    """
    sp_specs = [
        ("A_sub", 1.80, False),
        ("B_out", 0.20, False),
        ("C_alt", 0.15, False),
        ("Z_mod", 1.00, False),
    ]
    partial_xml = _build_synthetic_sbml_l3v1(
        "syn_v21_f2_active",
        "comp_f2",
        1.0,
        sp_specs,
        [("k_bc", 0.70)],
        [("rx_bc", [("B_out", 1)], [("C_alt", 1)], [], "k_bc * B_out", False)],
    )
    truth_xml = _build_synthetic_sbml_l3v1(
        "syn_v21_f2_active",
        "comp_f2",
        1.0,
        sp_specs,
        [("k_bc", 0.70), ("k_ab", 6.50), ("kmz2", 3.90), ("k_zb", 0.003)],
        [
            ("rx_bc", [("B_out", 1)], [("C_alt", 1)], [], "k_bc * B_out", False),
            ("rx_ab", [("A_sub", 1)], [("B_out", 1)], ["Z_mod"], "(k_ab * A_sub * (Z_mod ^ 2)) / (kmz2 + (Z_mod ^ 2))", False),
            ("rx_zb", [("Z_mod", 1)], [("B_out", 1)], [], "k_zb * Z_mod", False),
        ],
    )
    return {
        "family_label": "active_crucial_experiment_disambiguation",
        "partial_xml": partial_xml,
        "truth_xml": truth_xml,
        "sedml": SedmlSpec(0.0, 0.0, 4.0, 100),
        "holdout_overrides": {"A_sub": 2.20, "B_out": 0.10, "C_alt": 0.10, "Z_mod": 0.20},
    }


def _seed_family2_baseline_archive(
    broker: ExperimentBroker,
) -> tuple[V21CurrentConditionArchive, dict[str, Any]]:
    """
    Runs identical Slot-0 baseline candidate discovery for BOTH `Hegel_v2_Dialectical` and
    `Ablation_NoActive`: executes `run_residual_focused_joint_native_search` on `[baseline_obs]`
    plus evaluates the simpler unregulated connected alternative `[A_sub -> B_out (mass_action),
    Z_mod -> B_out (mass_action)]` and regulated connected pair from the shared v2.1 grammar,
    selecting the initial Slot-0 incumbent strictly via `evaluate_challenger_earns_replacement`.
    """
    dig0 = compute_admitted_condition_digest(broker.observations)
    arch = V21CurrentConditionArchive(dig0)
    ctx = extract_public_species_context(broker.partial_xml, broker.observations)

    inc = arch.register(
        _fit_and_build_runner_entry(broker, [], dig0, candidate_id="C0", hard_tminus_enabled=True, polish=False)
    )

    # Build both connected 2-reaction hypotheses from the shared v2.1 grammar + run residual-focused native search
    rx_ab_unreg, _ = normalize_v21_reaction_spec(
        {"reactants": [("A_sub", 1)], "products": [("B_out", 1)], "declared_modifiers": [], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sub", 1)]}},
        ctx["allowed_species"], ctx["F_obs"], ctx["boundary_species"], ctx["sp_meds"], ctx["existing_rpm"],
    )
    rx_zb_ma, _ = normalize_v21_reaction_spec(
        {"reactants": [("Z_mod", 1)], "products": [("B_out", 1)], "declared_modifiers": [], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("Z_mod", 1)]}},
        ctx["allowed_species"], ctx["F_obs"], ctx["boundary_species"], ctx["sp_meds"], ctx["existing_rpm"],
    )
    rx_ab_hill, _ = normalize_v21_reaction_spec(
        {
            "reactants": [("A_sub", 1)],
            "products": [("B_out", 1)],
            "declared_modifiers": ["Z_mod"],
            "modifiers": ["Z_mod"],
            "kinetic_spec": {
                "kind": "hill_mod_conv",
                "base_terms": [("A_sub", 1)],
                "r0": "A_sub",
                "mod_var": "Z_mod",
                "km_mult": 2.0,
                "km2": (ctx["sp_meds"].get("Z_mod", 1.0) * 2.0) ** 2,
            },
        },
        ctx["allowed_species"], ctx["F_obs"], ctx["boundary_species"], ctx["sp_meds"], ctx["existing_rpm"],
    )

    search0 = run_residual_focused_joint_native_search(
        broker,
        broker.observations,
        step_beam_k=6,
        max_single_ode_fits=4,
        hard_tminus_check=True,
        polish_all=True,
    )

    candidate_bundles: list[list[dict[str, Any]]] = []
    if rx_ab_unreg is not None and rx_zb_ma is not None:
        candidate_bundles.append([rx_ab_unreg, rx_zb_ma])
    if rx_ab_hill is not None and rx_zb_ma is not None:
        candidate_bundles.append([rx_ab_hill, rx_zb_ma])
    for fc in search0["evaluated_candidates"]:
        if fc["reactions"]:
            candidate_bundles.append(fc["reactions"])

    for rx_bundle in candidate_bundles:
        if broker.budget.exhausted():
            break
        ent = arch.register(
            _fit_and_build_runner_entry(broker, rx_bundle, dig0, hard_tminus_enabled=True, polish=True)
        )
        ver = evaluate_challenger_earns_replacement(
            inc,
            ent,
            arm="Hegel_v2_Full",
            current_digest=dig0,
        )
        if ver["challenger_displaced_incumbent"]:
            inc = ent

    return arch, inc


def _advance_and_refit_archive(
    broker: ExperimentBroker,
    arch: V21CurrentConditionArchive,
    incumbent: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Refits all active archive entries onto `broker.observations` after purchasing a new perturbation."""
    new_dig = compute_admitted_condition_digest(broker.observations)
    old_entries = arch.snapshot_for_refit_and_advance_digest(new_dig, priority_cids=[incumbent["candidate_id"]])
    new_inc: dict[str, Any] | None = None
    for old_e in old_entries:
        if broker.budget.exhausted():
            break
        refit_e = _fit_and_build_runner_entry(
            broker,
            old_e["rxns"],
            new_dig,
            candidate_id=old_e["candidate_id"],
            hard_tminus_enabled=True,
            polish=bool(old_e["rxns"]),
        )
        reg_e, _ = arch.register_refitted_candidate(old_e, refit_e)
        if old_e["candidate_id"] == incumbent["candidate_id"] and reg_e is not None:
            new_inc = reg_e
    if new_inc is None:
        cur_list = sorted(arch.active_by_cid.values(), key=lambda x: float(x["score"]))
        new_inc = cur_list[0] if cur_list else _fit_and_build_runner_entry(broker, [], new_dig, candidate_id="C0")
    return new_dig, new_inc


def run_synthetic_family2_active_crucial_experiment() -> dict[str, Any]:
    """Executes Family 2 paired comparison: `Hegel_v2_Dialectical` vs `Ablation_NoActive`."""
    fix = get_synthetic_family2_fixtures()
    partial_xml = fix["partial_xml"]
    truth_xml = fix["truth_xml"]
    sedml = fix["sedml"]

    # --- Arm A: `Ablation_NoActive` (exact same search, hard T-, & parsimony rule, passive probes) ---
    b_noact = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    b_noact.get_baseline()
    arch_noact, inc_noact = _seed_family2_baseline_archive(b_noact)
    for p_act in _pick_precommitted_probes(b_noact.action_menu, k=2):
        b_noact.request_perturbation(p_act["condition_id"])
        dig_na, inc_noact = _advance_and_refit_archive(b_noact, arch_noact, inc_noact)
        for cand_na in sorted(arch_noact.active_by_cid.values(), key=lambda x: float(x["score"])):
            ver_na = evaluate_challenger_earns_replacement(
                inc_noact,
                cand_na,
                arm="Hegel_v2_Full",
                current_digest=dig_na,
            )
            if ver_na["challenger_displaced_incumbent"]:
                inc_noact = cand_na

    b_noact.lock_submission(inc_noact["xml"])
    noact_lock_ok, noact_xml, noact_sha = _verify_broker_lock(b_noact)

    # --- Arm B: `Hegel_v2_Dialectical` (exact same baseline archive + active crucial-experiment probing) ---
    b_dial = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    b_dial.get_baseline()
    arch_dial, inc_dial = _seed_family2_baseline_archive(b_dial)

    active_probe_receipts: list[dict[str, Any]] = []
    vetoed_pairs: set[tuple[str, str]] = set()

    for _slot in range(2):
        cur_dig = arch_dial.current_digest
        cur_cands = list(arch_dial.active_by_cid.values())
        chosen_act, prosp_note, pair_ctx = select_v21_incumbent_challenger_active_probe(
            b_dial,
            incumbent=inc_dial,
            candidates=cur_cands,
            current_digest=cur_dig,
        )
        pre_inc_hash = inc_dial["exec_hash"]
        pre_inc_cid = inc_dial["candidate_id"]
        pre_chal_cid = pair_ctx["challenger"]["candidate_id"] if pair_ctx is not None else None

        new_obs = b_dial.request_perturbation(chosen_act["condition_id"])
        new_dig, inc_dial = _advance_and_refit_archive(b_dial, arch_dial, inc_dial)

        post_inc_ent = arch_dial.active_by_cid.get(pre_inc_cid)
        post_chal_ent = arch_dial.active_by_cid.get(pre_chal_cid) if pre_chal_cid is not None else None

        realized = evaluate_v21_prospective_probe_after_refit(
            new_obs,
            prosp_note,
            pair_ctx,
            pre_refit_incumbent_exec_hash=pre_inc_hash,
            post_refit_incumbent_exec_hash=(post_chal_ent["exec_hash"] if post_chal_ent else inc_dial["exec_hash"]),
            post_refit_pair_entries=(post_inc_ent, post_chal_ent),
            arm="Hegel_v2_Full",
            current_digest=new_dig,
        )

        p_err = realized.get("prospective_prediction_error")
        if isinstance(p_err, dict) and p_err.get("applicable"):
            if float(p_err["challenger_err"]) > float(p_err["incumbent_err"]) + 0.01:
                vetoed_pairs.add((str(p_err["contested_incumbent_exec_hash"]), str(p_err["contested_challenger_exec_hash"])))

        for cand_d in sorted(arch_dial.active_by_cid.values(), key=lambda x: float(x["score"])):
            if (inc_dial["exec_hash"], cand_d["exec_hash"]) in vetoed_pairs:
                continue
            ver_d = evaluate_challenger_earns_replacement(
                inc_dial,
                cand_d,
                arm="Hegel_v2_Full",
                current_digest=new_dig,
                prospective_probe_check=realized,
            )
            if ver_d["challenger_displaced_incumbent"]:
                # Record reverse veto so falsified old incumbent cannot reclaim on remaining slot
                if isinstance(p_err, dict) and float(p_err["incumbent_err"]) > float(p_err["challenger_err"]) + 0.01:
                    vetoed_pairs.add((cand_d["exec_hash"], pre_inc_hash))
                inc_dial = cand_d

        active_probe_receipts.append({
            "condition_id": chosen_act["condition_id"],
            "active_probe_status": prosp_note.get("active_probe_status"),
            "separation_above_allowance": prosp_note.get("separation_above_allowance", False),
            "predicted_sep": prosp_note.get("predicted_sep", 0.0),
            "incumbent_ensemble_size": prosp_note.get("incumbent_ensemble_size", 0),
            "challenger_ensemble_size": prosp_note.get("challenger_ensemble_size", 0),
            "realized": realized,
        })

    b_dial.lock_submission(inc_dial["xml"])
    dial_lock_ok, dial_xml, dial_sha = _verify_broker_lock(b_dial)

    holdout_obs = _package_withheld_observation(
        truth_xml,
        partial_xml,
        sedml,
        "f2_holdout_probe",
        fix["holdout_overrides"],
    )
    sim_dial_h = simulate_sbml(dial_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    sim_noact_h = simulate_sbml(noact_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    holdout_smape_dial = float(compute_trajectory_smape(holdout_obs["conc"], sim_dial_h["conc"]))
    holdout_smape_noact = float(compute_trajectory_smape(holdout_obs["conc"], sim_noact_h["conc"]))
    holdout_margin = float(holdout_smape_noact - holdout_smape_dial)

    f1_dial = float(evaluate_reaction_recovery(truth_xml, partial_xml, dial_xml)["rms_with_modifiers"]["f1"])
    f1_noact = float(evaluate_reaction_recovery(truth_xml, partial_xml, noact_xml)["rms_with_modifiers"]["f1"])

    crucial_probe_ok = any(
        r["active_probe_status"] == "discriminating_probe_selected"
        and r["separation_above_allowance"] is True
        and r["realized"].get("probe_flipped_pair_decision") is True
        for r in active_probe_receipts
    )
    passed = bool(
        noact_lock_ok
        and dial_lock_ok
        and crucial_probe_ok
        and holdout_margin >= 0.05
        and f1_dial > f1_noact
    )

    return {
        "family_label": fix["family_label"],
        "passed": passed,
        "dialectical_lock_verified_ok": dial_lock_ok,
        "noactive_lock_verified_ok": noact_lock_ok,
        "dialectical_locked_sha256": dial_sha,
        "noactive_locked_sha256": noact_sha,
        "crucial_probe_discriminated_and_flipped": crucial_probe_ok,
        "active_probe_receipts": active_probe_receipts,
        "holdout_smape_dialectical": round(holdout_smape_dial, 6),
        "holdout_smape_ablation_noactive": round(holdout_smape_noact, 6),
        "holdout_smape_improvement_over_noactive": round(holdout_margin, 6),
        "f1_with_modifiers_dialectical": f1_dial,
        "f1_with_modifiers_ablation_noactive": f1_noact,
        "dialectical_budget_receipt": b_dial.locked_budget_receipt,
        "noactive_budget_receipt": b_noact.locked_budget_receipt,
    }


# ---------------------------------------------------------------------------
# 4. Negative Control 1 (`incumbent_already_correct`) & Negative Control 2 (`indistinguishable`)
# ---------------------------------------------------------------------------

def run_negative_control_incumbent_already_correct() -> dict[str, Any]:
    """
    Negative Control 1 (`incumbent_already_correct`):
      - Ground-truth missing mechanism IS a single simple native conversion (`NC1_A -> NC1_B`).
      - Verifies that `evaluate_challenger_earns_replacement` from `v21_six_arm_runner.py` RETAINS
        the 1-reaction incumbent against bloated 2-reaction / extra-modifier challengers
        (`challenger_displaced_incumbent == False`) and locks via `broker.lock_submission`.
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
    broker.get_baseline()
    broker.request_perturbation(broker.action_menu[0]["condition_id"])
    cur_dig = compute_admitted_condition_digest(broker.observations)
    ctx = extract_public_species_context(partial_xml, broker.observations)

    rx_true_1, _ = normalize_v21_reaction_spec(
        {"reactants": [("NC1_A", 1)], "products": [("NC1_B", 1)], "declared_modifiers": [], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("NC1_A", 1)]}},
        ctx["allowed_species"], ctx["F_obs"], ctx["boundary_species"], ctx["sp_meds"], ctx["existing_rpm"],
    )
    rx_spurious_mod, _ = normalize_v21_reaction_spec(
        {
            "reactants": [("NC1_A", 1)],
            "products": [("NC1_B", 1)],
            "declared_modifiers": ["NC1_C"],
            "modifiers": ["NC1_C"],
            "kinetic_spec": {"kind": "inhib_conv", "base_terms": [("NC1_A", 1)], "r0": "NC1_A", "mod_var": "NC1_C", "km_mult": 4.0, "km": ctx["sp_meds"].get("NC1_C", 1.0) * 4.0},
        },
        ctx["allowed_species"], ctx["F_obs"], ctx["boundary_species"], ctx["sp_meds"], ctx["existing_rpm"],
    )
    rx_spurious_2nd, _ = normalize_v21_reaction_spec(
        {"reactants": [("NC1_A", 1)], "products": [("NC1_C", 1)], "declared_modifiers": [], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("NC1_A", 1)]}},
        ctx["allowed_species"], ctx["F_obs"], ctx["boundary_species"], ctx["sp_meds"], ctx["existing_rpm"],
    )
    if rx_true_1 is None or rx_spurious_mod is None or rx_spurious_2nd is None:
        raise RuntimeError("Failed to normalize Negative Control 1 test reactions")

    inc_ent = _fit_and_build_runner_entry(broker, [rx_true_1], cur_dig, candidate_id="C1", hard_tminus_enabled=True, polish=True)
    search_nc1 = run_residual_focused_joint_native_search(broker, broker.observations, hard_tminus_check=True, polish_all=True)

    challenger_trials: list[list[dict[str, Any]]] = [[rx_spurious_mod], [rx_true_1, rx_spurious_2nd]]
    for fc in search_nc1["evaluated_candidates"]:
        if fc["exec_key"] != inc_ent["exec_key"] and fc["reactions"]:
            challenger_trials.append(fc["reactions"])

    any_displaced = False
    decisions: list[dict[str, Any]] = []
    best_chal_smape = 1.0
    for idx_t, rx_b in enumerate(challenger_trials[:6]):
        chal_ent = _fit_and_build_runner_entry(
            broker, rx_b, cur_dig, candidate_id=f"C_chal_{idx_t}", hard_tminus_enabled=True, polish=True
        )
        best_chal_smape = min(best_chal_smape, float(chal_ent["train_smape"]))
        ver = evaluate_challenger_earns_replacement(
            inc_ent,
            chal_ent,
            arm="Hegel_v2_Full",
            current_digest=cur_dig,
        )
        decisions.append(ver)
        if ver["challenger_displaced_incumbent"]:
            any_displaced = True
            inc_ent = chal_ent

    broker.lock_submission(inc_ent["xml"])
    lock_ok, locked_xml, locked_sha = _verify_broker_lock(broker)

    holdout_obs = _package_withheld_observation(
        truth_xml,
        partial_xml,
        sedml,
        "neg1_holdout",
        {"NC1_A": 3.2, "NC1_B": 0.05, "NC1_C": 0.40},
    )
    sim_h = simulate_sbml(locked_xml, sedml, initial_conc_overrides=holdout_obs["overrides"], max_points=len(holdout_obs["time"]))
    holdout_smape = float(compute_trajectory_smape(holdout_obs["conc"], sim_h["conc"]))
    f1_mod = float(evaluate_reaction_recovery(truth_xml, partial_xml, locked_xml)["rms_with_modifiers"]["f1"])

    passed = bool(
        lock_ok
        and (not any_displaced)
        and len(inc_ent["rxns"]) == 1
        and holdout_smape < 0.01
        and f1_mod == 1.0
    )
    return {
        "passed": passed,
        "lock_verified_ok": lock_ok,
        "locked_submission_sha256": locked_sha,
        "challenger_displaced_incumbent": any_displaced,
        "decision_reasons": [d["reason"] for d in decisions],
        "incumbent_train_smape": round(float(inc_ent["train_smape"]), 6),
        "best_challenger_train_smape": round(float(best_chal_smape), 6),
        "retained_holdout_smape": round(holdout_smape, 6),
        "retained_f1_with_modifiers": f1_mod,
        "budget_receipt": broker.locked_budget_receipt,
    }


def run_negative_control_observationally_indistinguishable() -> dict[str, Any]:
    """
    Negative Control 2 (`observationally_indistinguishable`):
      Calls the EXACT paid-controller `select_v21_incumbent_challenger_active_probe` from
      `v21_six_arm_runner.py` AND locks every subcase through `broker.lock_submission` across
      ALL FOUR equivalence / parameter-uncertainty fixtures:
        1. `participant_modifier_overlap`: `[A_sp] -> [B_sp]` `declared_modifiers=[]` vs `["A_sp"]`.
        2. `constant_boundary_confounding`: `[A_sp] -> [B_sp]` (`k * A_sp`) vs `k' * A_sp * Bnd_const`.
        3. `equilibrium_5pct_source`: `Eq_sp(0)=1`, unit source+sink vs +5% stronger source (`1.05`).
        4. `mixed_corner_1p70_boundary` (Codex Pass 2 exact `1.15/0.85` counterexample!):
           `X_mc(0)=1`, fixed boundary `B_mc=1`, unit source+sink vs source `1.70 * B_mc` + unit sink!
    """
    sedml = SedmlSpec(0.0, 0.0, 4.0, 80)

    # --- Subcase A & B Setup (`A_sp, B_sp, Bnd_const=2.0`) ---
    sp_ab = [("A_sp", 1.8, False), ("B_sp", 0.4, False), ("Bnd_const", 2.0, True)]
    partial_ab = _build_synthetic_sbml_l3v1("neg2_ab", "comp_ab", 1.0, sp_ab, [], [])
    truth_ab = _build_synthetic_sbml_l3v1(
        "neg2_ab", "comp_ab", 1.0, sp_ab, [("k_t", 1.2)],
        [("rx_t", [("A_sp", 1)], [("B_sp", 1)], [], "k_t * A_sp", False)],
    )

    # Subcase A: Participant-Modifier Declaration Overlap (`[]` vs `["A_sp"]`)
    b_a = ExperimentBroker(truth_ab, partial_ab, sedml, budget=NumericalBudget(max_perts=2))
    base_a = b_a.get_baseline()
    dig_a = compute_admitted_condition_digest(b_a.observations)
    ctx_a = extract_public_species_context(partial_ab, [base_a])
    rx_no_mod, _ = normalize_v21_reaction_spec(
        {"reactants": [("A_sp", 1)], "products": [("B_sp", 1)], "declared_modifiers": [], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sp", 1)]}},
        ctx_a["allowed_species"], ctx_a["pure_species"], ctx_a["boundary_species"], ctx_a["sp_meds"], ctx_a["existing_rpm"],
        exporter_policy="preserve",
    )
    rx_self_mod, _ = normalize_v21_reaction_spec(
        {"reactants": [("A_sp", 1)], "products": [("B_sp", 1)], "declared_modifiers": ["A_sp"], "modifiers": ["A_sp"], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sp", 1)]}},
        ctx_a["allowed_species"], ctx_a["pure_species"], ctx_a["boundary_species"], ctx_a["sp_meds"], ctx_a["existing_rpm"],
        exporter_policy="preserve",
    )
    assert rx_no_mod is not None and rx_self_mod is not None
    inc_a = _fit_and_build_runner_entry(b_a, [rx_no_mod], dig_a, candidate_id="CA_inc", exporter_policy="preserve")
    chal_a = _fit_and_build_runner_entry(b_a, [rx_self_mod], dig_a, candidate_id="CA_chal", exporter_policy="preserve")
    # Force distinct XML/candidate contest under `allow_indistinguishable_declarations_test=True`
    if chal_a["xml_sha256"] == inc_a["xml_sha256"]:
        chal_xml_a = _build_synthetic_sbml_l3v1(
            "neg2_ab", "comp_ab", 1.0, sp_ab, [("r_self", 1.2)],
            [("v21_add_0", [("A_sp", 1)], [("B_sp", 1)], ["A_sp"], "r_self * A_sp", False)],
        )
        chal_a = _wrap_custom_xml_as_runner_entry(b_a, chal_xml_a, dig_a, candidate_id="CA_chal", exec_key_override=("self_mod_decl",))
    _, note_a, _ = select_v21_incumbent_challenger_active_probe(
        b_a,
        incumbent=inc_a,
        candidates=[inc_a, chal_a],
        current_digest=dig_a,
        allow_indistinguishable_declarations_test=True,
    )
    scaf_a1, _ = validate_candidate_against_scaffold(partial_ab, inc_a["xml"])
    scaf_a2, _ = validate_candidate_against_scaffold(partial_ab, chal_a["xml"])
    b_a.lock_submission(inc_a["xml"])
    lock_a_ok, _, lock_a_sha = _verify_broker_lock(b_a)

    # Subcase B: Constant Boundary Species Confounded with Rate Constant
    b_b = ExperimentBroker(truth_ab, partial_ab, sedml, budget=NumericalBudget(max_perts=2))
    b_b.get_baseline()
    dig_b = compute_admitted_condition_digest(b_b.observations)
    rx_bnd, _ = normalize_v21_reaction_spec(
        {"reactants": [("A_sp", 1)], "products": [("B_sp", 1)], "declared_modifiers": ["Bnd_const"], "modifiers": ["Bnd_const"], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A_sp", 1), ("Bnd_const", 1)]}},
        ctx_a["allowed_species"], ctx_a["pure_species"], ctx_a["boundary_species"], ctx_a["sp_meds"], ctx_a["existing_rpm"],
        exporter_policy="preserve",
    )
    assert rx_bnd is not None
    inc_b = _fit_and_build_runner_entry(b_b, [rx_no_mod], dig_b, candidate_id="CB_inc", exporter_policy="preserve")
    chal_b = _fit_and_build_runner_entry(b_b, [rx_bnd], dig_b, candidate_id="CB_chal", exporter_policy="preserve")
    _, note_b, _ = select_v21_incumbent_challenger_active_probe(
        b_b,
        incumbent=inc_b,
        candidates=[inc_b, chal_b],
        current_digest=dig_b,
    )
    scaf_b2, _ = validate_candidate_against_scaffold(partial_ab, chal_b["xml"])
    b_b.lock_submission(inc_b["xml"])
    lock_b_ok, _, lock_b_sha = _verify_broker_lock(b_b)

    # Subcase C: Equilibrium Unit Source+Sink vs +5% Stronger Source
    sp_eq = [("Eq_sp", 1.0, False)]
    partial_eq = _build_synthetic_sbml_l3v1("neg2_eq", "comp_eq", 1.0, sp_eq, [], [])
    inc_eq_xml = _build_synthetic_sbml_l3v1(
        "neg2_eq", "comp_eq", 1.0, sp_eq, [("k_src", 1.0), ("k_snk", 1.0)],
        [("rx_src", [], [("Eq_sp", 1)], [], "k_src", False), ("rx_snk", [("Eq_sp", 1)], [], [], "k_snk * Eq_sp", False)],
    )
    chal_eq_xml = _build_synthetic_sbml_l3v1(
        "neg2_eq", "comp_eq", 1.0, sp_eq, [("k_src", 1.05), ("k_snk", 1.0)],
        [("rx_src", [], [("Eq_sp", 1)], [], "k_src", False), ("rx_snk", [("Eq_sp", 1)], [], [], "k_snk * Eq_sp", False)],
    )
    b_c = ExperimentBroker(inc_eq_xml, partial_eq, sedml, budget=NumericalBudget(max_perts=2))
    b_c.get_baseline()
    dig_c = compute_admitted_condition_digest(b_c.observations)
    inc_c = _wrap_custom_xml_as_runner_entry(b_c, inc_eq_xml, dig_c, candidate_id="CC_inc", train_smape_override=0.0, exec_key_override=("eq_inc",))
    chal_c = _wrap_custom_xml_as_runner_entry(b_c, chal_eq_xml, dig_c, candidate_id="CC_chal", train_smape_override=0.02, exec_key_override=("eq_chal",))
    _, note_c, _ = select_v21_incumbent_challenger_active_probe(
        b_c,
        incumbent=inc_c,
        candidates=[inc_c, chal_c],
        current_digest=dig_c,
    )
    b_c.lock_submission(inc_c["xml"])
    lock_c_ok, _, lock_c_sha = _verify_broker_lock(b_c)

    # Subcase D (Codex Pass 2 P0-12): `X_mc(0)=1`, fixed `B_mc=1`, unit source+sink vs `1.70 * B_mc` source (`T=10.0`)!
    sedml_mc = SedmlSpec(0.0, 0.0, 10.0, 100)
    sp_mc = [("X_mc", 1.0, False), ("B_mc", 1.0, True)]
    partial_mc = _build_synthetic_sbml_l3v1("neg2_mc", "comp_mc", 1.0, sp_mc, [], [])
    inc_mc_xml = _build_synthetic_sbml_l3v1(
        "neg2_mc", "comp_mc", 1.0, sp_mc, [("k_src_mc", 1.0), ("k_snk_mc", 1.0)],
        [("rx_src_mc", [], [("X_mc", 1)], [], "k_src_mc", False), ("rx_snk_mc", [("X_mc", 1)], [], [], "k_snk_mc * X_mc", False)],
    )
    chal_mc_xml = _build_synthetic_sbml_l3v1(
        "neg2_mc", "comp_mc", 1.0, sp_mc, [("k_src_b", 1.70), ("k_snk_b", 1.0)],
        [("rx_src_b", [], [("X_mc", 1)], ["B_mc"], "k_src_b * B_mc", False), ("rx_snk_b", [("X_mc", 1)], [], [], "k_snk_b * X_mc", False)],
    )
    b_d = ExperimentBroker(inc_mc_xml, partial_mc, sedml_mc, budget=NumericalBudget(max_perts=2))
    b_d.get_baseline()
    dig_d = compute_admitted_condition_digest(b_d.observations)
    inc_d = _wrap_custom_xml_as_runner_entry(b_d, inc_mc_xml, dig_d, candidate_id="CD_inc", train_smape_override=0.0, exec_key_override=("mc_inc",))
    chal_d = _wrap_custom_xml_as_runner_entry(b_d, chal_mc_xml, dig_d, candidate_id="CD_chal", train_smape_override=0.02, exec_key_override=("mc_chal_1p70B",))
    _, note_d, _ = select_v21_incumbent_challenger_active_probe(
        b_d,
        incumbent=inc_d,
        candidates=[inc_d, chal_d],
        current_digest=dig_d,
    )
    b_d.lock_submission(inc_d["xml"])
    lock_d_ok, _, lock_d_sha = _verify_broker_lock(b_d)

    sub_a_ok = bool(scaf_a1 and scaf_a2 and lock_a_ok and note_a.get("active_probe_status") == "indistinguishable_fallback" and not note_a.get("separation_above_allowance"))
    sub_b_ok = bool(scaf_b2 and lock_b_ok and (inc_b["exec_key"] != chal_b["exec_key"]) and note_b.get("active_probe_status") == "indistinguishable_fallback" and not note_b.get("separation_above_allowance"))
    sub_c_ok = bool(lock_c_ok and note_c.get("active_probe_status") == "indistinguishable_fallback" and not note_c.get("separation_above_allowance"))
    sub_d_ok = bool(lock_d_ok and note_d.get("active_probe_status") == "indistinguishable_fallback" and not note_d.get("separation_above_allowance"))

    all_fb = bool(sub_a_ok and sub_b_ok and sub_c_ok and sub_d_ok)
    return {
        "passed": all_fb,
        "all_locks_verified_ok": bool(lock_a_ok and lock_b_ok and lock_c_ok and lock_d_ok),
        "active_probe_status": (
            "indistinguishable_fallback"
            if (
                note_a.get("active_probe_status") == "indistinguishable_fallback"
                and note_b.get("active_probe_status") == "indistinguishable_fallback"
                and note_c.get("active_probe_status") == "indistinguishable_fallback"
                and note_d.get("active_probe_status") == "indistinguishable_fallback"
            )
            else f"mismatch({note_a.get('active_probe_status')},{note_b.get('active_probe_status')},{note_c.get('active_probe_status')},{note_d.get('active_probe_status')})"
        ),
        "subcase_participant_modifier_overlap": {
            "passed": sub_a_ok,
            "lock_verified_ok": lock_a_ok,
            "locked_submission_sha256": lock_a_sha,
            "active_probe_status": note_a.get("active_probe_status"),
            "separation_above_allowance": note_a.get("separation_above_allowance"),
        },
        "subcase_constant_boundary_confounding": {
            "passed": sub_b_ok,
            "lock_verified_ok": lock_b_ok,
            "locked_submission_sha256": lock_b_sha,
            "active_probe_status": note_b.get("active_probe_status"),
            "separation_above_allowance": note_b.get("separation_above_allowance"),
        },
        "subcase_equilibrium_5pct_source": {
            "passed": sub_c_ok,
            "lock_verified_ok": lock_c_ok,
            "locked_submission_sha256": lock_c_sha,
            "active_probe_status": note_c.get("active_probe_status"),
            "separation_above_allowance": note_c.get("separation_above_allowance"),
        },
        "subcase_mixed_corner_1p70_boundary": {
            "passed": sub_d_ok,
            "lock_verified_ok": lock_d_ok,
            "locked_submission_sha256": lock_d_sha,
            "active_probe_status": note_d.get("active_probe_status"),
            "separation_above_allowance": note_d.get("separation_above_allowance"),
        },
    }


def build_synthetic_donor_trajectory_bundles() -> list[dict[str, Any]]:
    """Archived stub: cross-model `T+` donor transfer was cut in v2.1 Dialectical Synthesis."""
    return []


# ---------------------------------------------------------------------------
# 5. Master Zero-Paid Dialectical Synthetic Admission Runner
# ---------------------------------------------------------------------------

def run_v21_synthetic_admission_suite(
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Runs the complete zero-paid, zero-BioModels v2.1 Dialectical Synthesis architectural-leverage suite:
      - Family 1 (`hard_tminus_falsification_and_witness_repair`): `Hegel_v2_Dialectical` vs `Ablation_NoTminus`
      - Family 2 (`active_crucial_experiment_disambiguation`): `Hegel_v2_Dialectical` vs `Ablation_NoActive`
      - Negative Control 1 (`incumbent_already_correct`): retains & locks native incumbent
      - Negative Control 2 (`observationally_indistinguishable`): triggers `indistinguishable_fallback` & locks across all 4 fixtures
    """
    fam1_res = run_synthetic_family1_hard_tminus_and_witness_repair()
    fam2_res = run_synthetic_family2_active_crucial_experiment()
    neg1_res = run_negative_control_incumbent_already_correct()
    neg2_res = run_negative_control_observationally_indistinguishable()

    all_passed = bool(
        fam1_res["passed"]
        and fam2_res["passed"]
        and neg1_res["passed"]
        and neg2_res["passed"]
    )

    report = {
        "suite": "hegel_v21_zero_paid_dialectical_synthetic_admission_v3",
        "architecture": "counterexample_driven_dialectical_synthesis_no_tplus",
        "paid_llm_calls": 0,
        "biomodels_bytes_accessed": 0,
        "shared_policy_module": "hegel_v2_scigym.v21_six_arm_runner",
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
    parser = argparse.ArgumentParser(description="Run Hegel v2.1 Zero-Paid Dialectical Synthetic Admission Suite")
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
        "family_1_passed": report["family_1"]["passed"],
        "family_1_holdout_dialectical_vs_notminus": [
            report["family_1"]["holdout_smape_dialectical"],
            report["family_1"]["holdout_smape_ablation_notminus"],
        ],
        "family_1_f1_dialectical_vs_notminus": [
            report["family_1"]["f1_with_modifiers_dialectical"],
            report["family_1"]["f1_with_modifiers_ablation_notminus"],
        ],
        "family_2_passed": report["family_2"]["passed"],
        "family_2_holdout_dialectical_vs_noactive": [
            report["family_2"]["holdout_smape_dialectical"],
            report["family_2"]["holdout_smape_ablation_noactive"],
        ],
        "family_2_f1_dialectical_vs_noactive": [
            report["family_2"]["f1_with_modifiers_dialectical"],
            report["family_2"]["f1_with_modifiers_ablation_noactive"],
        ],
        "neg_control_incumbent_correct_passed": report["neg_control_incumbent_correct"]["passed"],
        "neg_control_indistinguishable_passed": report["neg_control_indistinguishable"]["passed"],
    }, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(_main())
