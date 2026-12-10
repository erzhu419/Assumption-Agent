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
     - Runs `Hegel_v2_Full` and `Hegel_v2_NoTminus` through the production four-slot episode with
       the common zero-paid parity responder. Scores the original-space XML from each broker lock.
  2. Synthetic Family 2 (`active_crucial_experiment_disambiguation`):
     - On the four-species cascade baseline, the runtime residual search discovers both a simple
       conversion and a regulator-dependent conversion, each paired with slow regulator depletion.
       The passive arm retains the simpler model. The active arm commits both predictions, purchases
       the legal `Z_mod=0.5` intervention and runs the replacement tournament immediately after refit.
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

from hegel_v2_scigym import v21_six_arm_runner as runner
from hegel_v2_scigym.llm_interface import ScriptedMockLLMClient
from hegel_v2_scigym.paid_six_arm_runner import ControllerSafeBrokerProxy
from hegel_v2_scigym.run_clock5_12_v21 import _v21_deterministic_parity_responder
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
    normalize_v21_reaction_spec,
    serialize_v21_reaction_for_prompt,
    v21_bundle_exec_hash,
)
from hegel_v2_scigym.v21_six_arm_runner import (
    V21CurrentConditionArchive,
    certify_v21_hard_tminus_on_broker,
    compute_admitted_condition_digest,
    evaluate_challenger_earns_replacement,
    evaluate_v21_prospective_probe_after_refit,
    select_v21_incumbent_challenger_active_probe,
)
from hegel_v2_scigym.v21_tplus_motifs import extract_public_species_context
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
    exec_key_override: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Wraps a valid custom SBML XML into a current-digest runner candidate entry for active-probe tests."""
    xml_sha = hashlib.sha256(cand_xml.encode("utf-8")).hexdigest()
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

    ek = exec_key_override if exec_key_override is not None else (candidate_id, xml_sha[:16])
    eh = hashlib.sha256(repr(ek).encode("utf-8")).hexdigest()
    return {
        "candidate_id": candidate_id,
        "valid": validate_candidate_against_scaffold(broker.partial_xml, cand_xml)[0],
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
        "hard_tminus": certify_v21_hard_tminus_on_broker(broker, cand_xml),
        "emitted_support": [{"candidate_id": candidate_id, "xml_sha256": xml_sha[:16]}],
    }


# ---------------------------------------------------------------------------
# 2. Family 1: Hard T- Falsification & Minimal Witness-Directed Repair
# ---------------------------------------------------------------------------

def get_synthetic_family1_fixtures() -> dict[str, Any]:
    """
    Synthetic Family 1 (`hard_tminus_falsification_and_witness_repair`):
      - 5-species buffered recycling cascade (`S0_buf, S0_res, S1_core, S2_mid, S3_rec`):
        `partial_xml` retains upstream buffer transfer `S0_buf -> S0_res` (`0.60 * S0_buf`) and core chain
        `S1_core -> S2_mid` (`1.20 * S1_core`), `S2_mid -> S3_rec` (`0.90 * S2_mid`).
        `truth_xml` adds slow upstream feed `S0_res -> S1_core` (`0.007 * S0_res`) AND saturating recycling
        `S3_rec -> S1_core` (`(2.10 * S3_rec) / (0.75 + S3_rec)`).
      - Because `S0_res -> S1_core` has low baseline amplitude, `NoTminus` prefers the parsimonious 1-reaction
        recycling fit (`S3_rec -> S1_core` only) and fails badly on the withheld upstream bolus (`S0_res = 25.0`).
      - Hard T- proves exact `multi_species_conservation` infeasibility (`S1_core + S2_mid + S3_rec` / `S0_buf + S0_res`)
        on the nonempty 1-reaction parent, and the production witness-closure engine synthesizes the exact
        parent-preserving +1 minimal repair, displaces the refuted incumbent, and survives lock.
    """
    sp_specs = [
        ("S0_buf", 0.15, False),
        ("S0_res", 0.25, False),
        ("S1_core", 2.40, False),
        ("S2_mid", 0.40, False),
        ("S3_rec", 0.20, False),
    ]
    partial_xml = _build_synthetic_sbml_l3v1(
        "syn_v21_f1_tminus",
        "comp_f1",
        1.0,
        sp_specs,
        [("k_b0", 0.60), ("k12", 1.20), ("k23", 0.90)],
        [
            ("rx_b0", [("S0_buf", 1)], [("S0_res", 1)], [], "k_b0 * S0_buf", False),
            ("rx_12", [("S1_core", 1)], [("S2_mid", 1)], [], "k12 * S1_core", False),
            ("rx_23", [("S2_mid", 1)], [("S3_rec", 1)], [], "k23 * S2_mid", False),
        ],
    )
    truth_xml = _build_synthetic_sbml_l3v1(
        "syn_v21_f1_tminus",
        "comp_f1",
        1.0,
        sp_specs,
        [("k_b0", 0.60), ("k12", 1.20), ("k23", 0.90), ("k01", 0.007), ("k31", 2.10), ("km3", 0.75)],
        [
            ("rx_b0", [("S0_buf", 1)], [("S0_res", 1)], [], "k_b0 * S0_buf", False),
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
        "holdout_overrides": {"S0_buf": 0.10, "S0_res": 25.0, "S1_core": 0.05, "S2_mid": 0.05, "S3_rec": 0.05},
    }


def _discover_native_bundles(broker: ExperimentBroker) -> list[tuple[str, list[dict[str, Any]]]]:
    ctx = extract_public_species_context(broker.partial_xml, broker.observations)
    return runner._build_v21_residual_focused_joint_native_seeds(
        broker, F_obs=ctx["F_obs"], allowed_species=ctx["allowed_species"],
        boundary_species=ctx["boundary_species"], sp_meds=ctx["sp_meds"],
        existing_rpm=ctx["existing_rpm"], incumbent_entry=None, screen_pack=None,
    )


def run_synthetic_family1_hard_tminus_and_witness_repair() -> dict[str, Any]:
    """Run both production episodes before scoring their broker-locked XML on the withheld bolus."""
    fix = get_synthetic_family1_fixtures()
    truth, partial, sedml = fix["truth_xml"], fix["partial_xml"], fix["sedml"]
    arms = ("Hegel_v2_Full", "Hegel_v2_NoTminus")
    episodes = {}
    brokers = {}
    for arm in arms:
        broker = ExperimentBroker(truth, partial, sedml, budget=NumericalBudget(max_perts=2))
        client = ScriptedMockLLMClient(
            _v21_deterministic_parity_responder,
            effort="medium",
            max_input_tokens=runner.V21_HARD_MAX_INPUT_TOKENS,
            max_output_tokens=runner.V21_MAX_OUTPUT_TOKENS,
        )
        episodes[arm] = runner.run_v21_paid_six_arm_episode(
            arm, ControllerSafeBrokerProxy(broker), client, episode_handle="EPISODE_01"
        )
        brokers[arm] = broker

    # Ground truth and the withheld condition are evaluator-only inputs. Score only verified locks.
    holdout = _package_withheld_observation(truth, partial, sedml, "f1_holdout_probe", fix["holdout_overrides"])
    results = {}
    for arm, episode in episodes.items():
        diag = episode["diagnostics"]
        lock_ok, locked_xml, locked_sha = _verify_broker_lock(brokers[arm])
        smape = f1 = None
        if lock_ok:
            pred = simulate_sbml(locked_xml, sedml, initial_conc_overrides=holdout["overrides"],
                                 max_points=len(holdout["time"]))
            smape = float(compute_trajectory_smape(holdout["conc"], pred["conc"]))
            f1 = float(evaluate_reaction_recovery(truth, partial, locked_xml)["rms_with_modifiers"]["f1"])
        results[arm] = {
            "lock_verified": lock_ok,
            "locked_xml_sha256": locked_sha,
            "relabeled_locked_xml_sha256": episode["relabeled_locked_xml_sha256"],
            "actual_slots": len(episode["llm_slot_logs"]),
            "mock_slot_calls": episode["mock_slot_calls"],
            "live_cli_launches": episode["live_cli_launches"],
            "prompt_caps_pass": (
                diag["all_inputs_under_7000_tokens"] and diag["all_outputs_within_2000_tokens"]
                and diag["mid_object_truncation_count"] == 0 and not diag["malformed_json_slots"]
                and diag["zero_identifier_leak_audit"]["passed"]
            ),
            "selected_candidate_id": diag["selected_candidate_id"],
            "incumbent_candidate_id_at_lock": diag["incumbent_candidate_id_at_lock"],
            "holdout_smape": smape,
            "f1_with_modifiers": f1,
            "budget_receipt": brokers[arm].locked_budget_receipt,
        }
    full, ablated = (results[arm] for arm in arms)
    receipts = episodes["Hegel_v2_Full"]["diagnostics"]["witness_repair_receipts"]
    proof_fields = (
        "parent_preserving_additive", "predeclared_parent_and_witness_bound",
        "specific_constraint_resolved_post_refit", "is_minimal", "exhaustive_minimality_proven",
        "displaced_incumbent", "survived_lock", "lock_lineage_verified", "witness_repair_gate_qualified",
    )
    qualified = next((
        receipt for receipt in receipts
        if all(receipt.get(field) is True for field in proof_fields)
        and receipt.get("minimality_scope") == "exact_all_proper_subsets"
        and receipt.get("locked_winner_xml_sha256") == full["relabeled_locked_xml_sha256"]
    ), None)
    margin = None
    if full["lock_verified"] and ablated["lock_verified"]:
        margin = ablated["holdout_smape"] - full["holdout_smape"]
    passed = bool(
        all(result["actual_slots"] == result["mock_slot_calls"] == 4 and result["live_cli_launches"] == 0
            and result["prompt_caps_pass"] for result in results.values())
        and qualified is not None and margin is not None and margin >= 0.10
        and full["f1_with_modifiers"] == 1.0 and ablated["f1_with_modifiers"] < 1.0
    )
    return {
        "family_label": fix["family_label"],
        "episode_runner": "run_v21_paid_six_arm_episode",
        "scripted_responder": "_v21_deterministic_parity_responder",
        "passed": passed,
        "episodes": results,
        "dialectical_lock_verified_ok": full["lock_verified"],
        "notminus_lock_verified_ok": ablated["lock_verified"],
        "dialectical_locked_sha256": full["locked_xml_sha256"],
        "notminus_locked_sha256": ablated["locked_xml_sha256"],
        "witness_repair_receipt": qualified,
        "witness_repair_receipt_count": len(receipts),
        "witness_repair_counts": {
            field: sum(receipt.get(field) is True for receipt in receipts) for field in proof_fields
        },
        "holdout_smape_dialectical": full["holdout_smape"],
        "holdout_smape_ablation_notminus": ablated["holdout_smape"],
        "holdout_smape_improvement_over_notminus": margin,
        "f1_with_modifiers_dialectical": full["f1_with_modifiers"],
        "f1_with_modifiers_ablation_notminus": ablated["f1_with_modifiers"],
        "dialectical_budget_receipt": full["budget_receipt"],
        "notminus_budget_receipt": ablated["budget_receipt"],
    }


# ---------------------------------------------------------------------------
# 3. Family 2: Active Crucial-Experiment Disambiguation Under Mixed-Corner Uncertainty
# ---------------------------------------------------------------------------

def get_synthetic_family2_fixtures() -> dict[str, Any]:
    """Slow regulator depletion leaves the gated and unregulated conversions nearly tied at baseline."""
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
        [("k_bc", 0.70), ("k_ab", 1.33), ("k_zb", 0.003)],
        [
            ("rx_bc", [("B_out", 1)], [("C_alt", 1)], [], "k_bc * B_out", False),
            ("rx_ab", [("A_sub", 1)], [("B_out", 1)], ["Z_mod"], "k_ab * A_sub * Z_mod", False),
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


def _discover_family2_baseline_archive(
    broker: ExperimentBroker,
) -> tuple[V21CurrentConditionArchive, dict[str, Any]]:
    """Fit only hypotheses proposed by the runtime residual screen on admitted baseline data."""
    dig0 = compute_admitted_condition_digest(broker.observations)
    arch = V21CurrentConditionArchive(dig0)
    inc = arch.register(
        _fit_and_build_runner_entry(broker, [], dig0, candidate_id="C0", hard_tminus_enabled=True, polish=False)
    )
    for source_tag, bundle in _discover_native_bundles(broker):
        if broker.budget.exhausted():
            break
        entry = _fit_and_build_runner_entry(broker, bundle, dig0)
        entry["source_tag"] = source_tag
        candidate = arch.register(entry)
        if evaluate_challenger_earns_replacement(
            inc, candidate, arm="Hegel_v2_Full", current_digest=dig0,
        )["challenger_displaced_incumbent"]:
            inc = candidate
    return arch, inc


def _advance_and_refit_archive(
    broker: ExperimentBroker,
    arch: V21CurrentConditionArchive,
    incumbent: dict[str, Any],
    *,
    vetoed_pairs: set[tuple[str, str]] | None = None,
) -> tuple[str, dict[str, Any], dict[str, dict[str, Any]]]:
    """Refits all active archive entries onto `broker.observations` after purchasing a new perturbation."""
    new_dig = compute_admitted_condition_digest(broker.observations)
    old_entries = arch.snapshot_for_refit_and_advance_digest(new_dig, priority_cids=[incumbent["candidate_id"]])
    refits_by_prior_cid: dict[str, dict[str, Any]] = {}
    id_remap: dict[str, str] = {}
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
        if reg_e is not None:
            refits_by_prior_cid[old_e["candidate_id"]] = reg_e
            id_remap[old_e["candidate_id"]] = reg_e["candidate_id"]
        if old_e["candidate_id"] == incumbent["candidate_id"] and reg_e is not None:
            new_inc = reg_e
    arch.rebuild_exec_key_index()
    id_remap = {old_c: new_c for old_c, new_c in id_remap.items() if new_c in arch.active_by_cid}
    if vetoed_pairs is not None:
        runner._carry_prospective_vetoes_across_refits(vetoed_pairs, old_entries, id_remap, arch)
    if new_inc is None:
        new_inc = arch.register(_fit_and_build_runner_entry(broker, [], new_dig, candidate_id="C0"))
    return new_dig, new_inc, refits_by_prior_cid


def run_synthetic_family2_active_crucial_experiment() -> dict[str, Any]:
    """Executes Family 2 paired comparison: `Hegel_v2_Dialectical` vs `Ablation_NoActive`."""
    fix = get_synthetic_family2_fixtures()
    partial_xml = fix["partial_xml"]
    truth_xml = fix["truth_xml"]
    sedml = fix["sedml"]

    # --- Arm A: `Ablation_NoActive` (exact same search, hard T-, & parsimony rule, passive probes) ---
    b_noact = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    b_noact.get_baseline()
    arch_noact, inc_noact = _discover_family2_baseline_archive(b_noact)
    for p_act in _pick_precommitted_probes(b_noact.action_menu, k=2):
        b_noact.request_perturbation(p_act["condition_id"])
        dig_na, inc_noact, _ = _advance_and_refit_archive(b_noact, arch_noact, inc_noact)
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
    arch_dial, inc_dial = _discover_family2_baseline_archive(b_dial)

    baseline_discoveries = [
        {
            "exec_hash": entry["exec_hash"], "source": entry["source_tag"],
            "train_smape": entry["train_smape"], "hard_tminus_eligible": entry["hard_tminus"]["eligible"],
            "support": entry["emitted_support"],
        }
        for entry in arch_dial.get_current_candidates() if entry.get("source_tag")
    ]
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

        new_obs = b_dial.request_perturbation(chosen_act["condition_id"], prospective_note=prosp_note)
        new_dig, inc_dial, refits = _advance_and_refit_archive(
            b_dial, arch_dial, inc_dial, vetoed_pairs=vetoed_pairs,
        )
        refitted_pair = (refits.get(pre_inc_cid), refits.get(pre_chal_cid))
        prediction_error = runner.score_v21_committed_probe_predictions(
            new_obs, prosp_note, pair_ctx, post_refit_pair_entries=refitted_pair,
            current_digest=new_dig, vetoed_challenger_pairs=vetoed_pairs,
        )
        for candidate in sorted(arch_dial.get_current_candidates(), key=lambda e: float(e["score"])):
            verdict = evaluate_challenger_earns_replacement(
                inc_dial, candidate, arm="Hegel_v2_Full", current_digest=new_dig,
                prospective_probe_check=prediction_error, vetoed_challenger_pairs=vetoed_pairs,
            )
            if verdict["challenger_displaced_incumbent"]:
                inc_dial = candidate

        realized = evaluate_v21_prospective_probe_after_refit(
            new_obs, prosp_note, pair_ctx, pre_refit_incumbent_exec_hash=pre_inc_hash,
            post_refit_incumbent_exec_hash=inc_dial["exec_hash"], post_refit_pair_entries=refitted_pair,
            arm="Hegel_v2_Full", current_digest=new_dig, vetoed_challenger_pairs=vetoed_pairs,
        )
        active_probe_receipts.append({
            "condition_id": chosen_act["condition_id"],
            "overrides": dict(chosen_act["overrides"]),
            "committed_pair_exec_hashes": b_dial.probe_log[-1]["prospective"].get("implicated_pair_exec_hashes"),
            "pre_probe_incumbent_exec_hash": pre_inc_hash,
            "tournament_winner_exec_hash": inc_dial["exec_hash"],
            "active_probe_status": prosp_note.get("active_probe_status"),
            "separation_above_allowance": prosp_note.get("separation_above_allowance", False),
            "predicted_sep": prosp_note.get("predicted_sep", 0.0),
            "incumbent_ensemble_size": prosp_note.get("incumbent_ensemble_size", 0),
            "challenger_ensemble_size": prosp_note.get("challenger_ensemble_size", 0),
            "prospective": prosp_note,
            "active_discrimination_qualified": realized["active_discrimination_qualified"],
            "active_outcome_kind": realized["active_outcome_kind"],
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

    first_probe = active_probe_receipts[0]
    crucial_probe_ok = bool(
        first_probe["overrides"] == {"Z_mod": 0.5}
        and first_probe["active_probe_status"] == "discriminating_probe_selected"
        and first_probe["separation_above_allowance"] is True
        and first_probe["realized"].get("probe_flipped_pair_decision") is True
        and first_probe["active_discrimination_qualified"] is True
        and first_probe["active_outcome_kind"] == "qualified_challenger_flip"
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
        "baseline_native_discoveries": baseline_discoveries,
        "locked_exec_hash": inc_dial["exec_hash"],
        "noactive_locked_exec_hash": inc_noact["exec_hash"],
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

    challenger_trials: list[list[dict[str, Any]]] = [[rx_spurious_mod], [rx_true_1, rx_spurious_2nd]]
    challenger_trials.extend(
        bundle for _, bundle in _discover_native_bundles(broker)
        if make_v21_bundle_exec_key(bundle) != inc_ent["exec_key"]
    )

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
    inc_c = _wrap_custom_xml_as_runner_entry(b_c, inc_eq_xml, dig_c, candidate_id="CC_inc", exec_key_override=("eq_inc",))
    chal_c = _wrap_custom_xml_as_runner_entry(b_c, chal_eq_xml, dig_c, candidate_id="CC_chal", exec_key_override=("eq_chal",))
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
    # An intermediate true source rate makes both candidate trajectories equally plausible
    # on baseline. The two tested XMLs retain the original mixed-corner counterexample.
    truth_mc = _build_synthetic_sbml_l3v1(
        "neg2_mc", "comp_mc", 1.0, sp_mc, [("k_source", 1.70 ** 0.5), ("k_sink", 1.0)],
        [("source", [], [("X_mc", 1)], [], "k_source", False),
         ("sink", [("X_mc", 1)], [], [], "k_sink * X_mc", False)],
    )
    b_d = ExperimentBroker(truth_mc, partial_mc, sedml_mc, budget=NumericalBudget(max_perts=2))
    b_d.get_baseline()
    dig_d = compute_admitted_condition_digest(b_d.observations)
    inc_d = _wrap_custom_xml_as_runner_entry(b_d, inc_mc_xml, dig_d, candidate_id="CD_inc", exec_key_override=("mc_inc",))
    chal_d = _wrap_custom_xml_as_runner_entry(b_d, chal_mc_xml, dig_d, candidate_id="CD_chal", exec_key_override=("mc_chal_1p70B",))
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
    sub_d_ok = bool(
        inc_d["valid"] and chal_d["valid"]
        and inc_d["hard_tminus"]["eligible"] and chal_d["hard_tminus"]["eligible"]
        and runner.is_challenger_competitively_fitting(inc_d["train_smape"], chal_d["train_smape"])
        and note_d.get("challenger_id") == chal_d["candidate_id"]
        and note_d.get("incumbent_ensemble_size") == note_d.get("challenger_ensemble_size") == 5
        and note_d.get("complete_ensemble_actions", 0) == note_d["shortlist_size"] > 0
        and lock_d_ok and note_d.get("active_probe_status") == "indistinguishable_fallback"
        and note_d.get("separation_above_allowance") is False
    )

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
            "baseline_incumbent_smape": inc_d["train_smape"],
            "baseline_challenger_smape": chal_d["train_smape"],
            "contested_challenger_id": note_d.get("challenger_id"),
            "incumbent_ensemble_size": note_d.get("incumbent_ensemble_size"),
            "challenger_ensemble_size": note_d.get("challenger_ensemble_size"),
            "complete_ensemble_actions": note_d.get("complete_ensemble_actions"),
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
