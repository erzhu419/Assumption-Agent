"""
Hegel v2.1 SciGym — Comprehensive Zero-Paid Correctness & Architectural-Leverage Admission Test Suite.

Covers EVERY SINGLE admission requirement specified by `6.2 Astra Pro` (`03_web_diagnosis.md` Q3 Criterion #1 & #2):
  1. Current-condition archive ranking (stale older-condition fit with lower score NEVER beats current-condition fit
     or enters prompt ranking, incumbent/challenger comparison, active probe design, or terminal lock).
  2. Executable-key invalidation when a refit drops zero-weight terms or alters reaction support.
  3. Equivalent exporter conventions & declaration-only round-trip rate/trajectory invariance
     (decoupled `kinetic_spec` vs `declared_modifiers`, legal participant-modifier overlap preserved!).
  4. Publicly declared boundary species legally accepted as reaction participants across all applicable arms (`0076`-like fixture).
  5. Reversible-flux signed cone certification (`0` false vetoes on lawful reversible forward/reverse trajectories,
     genuine refutation on unlawful mass leak).
  6. Opaque episode relabeling invariance AND automated zero-identifier-leak audit (prompts, action names, receipts,
     and tie-breaking order contain ZERO `BIOMD`, original species, compartment, parameter, or reaction IDs).
  7. Maximal-size schema-aware prompt rendering (`< 7,000` estimated input tokens, `0` mid-object truncations,
     `TRUNCATION_MARKER not in prompt`, section sizes & omitted entries & prompt hash logged).
  8. Sharpened T- witness attribution + proper-subedit minimality test (`verify_witness_repair_minimality`)
     and mandatory abstention when all candidates are refuted.
  9. Decision-relevant active probing: incumbent-vs-challenger with calibrated abs+rel tolerance,
     species-balanced 12-action shortlist, AND negative control (indistinguishable declarations -> ordinary fallback).
  10. Full `v21_synthetic_admission.py` zero-paid architectural-leverage test (Family 1 & Family 2 connected 2-reaction
      motif beats subedits + native rival on withheld condition; Neg-1 retains correct incumbent; Neg-2 triggers fallback).
  11. Frozen whole-family `10B / Final-15` split (`10 + 10 + 15 = 35` models, ZERO family overlap across `10A / 10B / Final-15`,
      outcome-independent SHA-256 commitment, fresh panel secret commitment, `0` Dev/Sealed bytes).
  12. Full 6-arm mock parity smoke test & spend-gate check through `run_clock5_12_v21.py` (`0` paid calls, write-once lock,
      idempotent bound checkpoints, deferred scoring).

Designed to pass 100% both on writable host filesystems AND inside read-only audit sandboxes (`EROFS`, zero `tmp_path` fixture dependency).
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from copy import deepcopy
from typing import Any
from unittest.mock import Mock, patch

import libsbml
import numpy as np
import pytest
import roadrunner

from hegel_v2_scigym import protocol_v2 as pv2
from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
from hegel_v2_scigym.llm_interface import (
    PINNED_CODEX_ACCOUNT,
    TRUNCATION_MARKER,
    ScriptedMockLLMClient,
    estimate_tokens,
)
from hegel_v2_scigym.paid_six_arm_runner import (
    MODIFIER_PARSIMONY_INSTRUCTION,
    PipeOracleBrokerClient,
)
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_frozen_pilot_split_v1,
    build_frozen_v21_source_split,
    build_v21_frozen_eval_panels,
    generate_fresh_hidden_panel,
    score_locked_submission,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.run_clock5_12_v21 import (
    V21_FROZEN_RELEASE_MANIFEST_PATH,
    _check_worker_path_allowed_or_raise,
    _compute_v21_checkpoint_hmac,
    _load_valid_v21_checkpoint,
    _v21_deterministic_parity_responder,
    build_salted_episode_handle_map,
    build_v21_frozen_release_manifest_payload,
    ensure_or_verify_v21_frozen_release_manifest,
    reconcile_v21_live_launch_ledger,
    run_v21_pipeline,
    verify_v21_frozen_release_manifest_or_raise,
)
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    parse_sbml_structure,
    simulate_sbml,
)
from hegel_v2_scigym.tminus_certificates import (
    certify_stoichiometric_conservation_cliff,
    check_stoichiometric_subspace_feasibility,
    verify_witness_repair_minimality,
)
from hegel_v2_scigym.v21_compiler import (
    OpaqueEpisodeRelabeler,
    V21_SUPPORTED_KINETIC_KINDS,
    compile_v21_reactions_to_sbml,
    fit_v21_reaction_bundle,
    make_v21_bundle_exec_key,
    make_v21_reaction_exec_key,
    normalize_v21_reaction_spec,
    v21_bundle_exec_hash,
)
from hegel_v2_scigym.v21_six_arm_runner import (
    DONOR_ENABLED_ARMS,
    REFLECTIVE_INCUMBENT_ARMS,
    REQUIRED_V21_COMPARATORS,
    V21_HARD_MAX_INPUT_TOKENS,
    V21_ALL_CONTROL_ARMS,
    V21_PAID_SIX_ARMS,
    V21_PANEL_CHECK_FIELDS,
    V21CurrentConditionArchive,
    _compute_all_species_medians,
    _construct_relabeler,
    _prefit_edit_commitment,
    serialize_v21_reaction_for_prompt,
    _extract_named_witnesses_from_cert,
    _predeclared_llm_repair,
    _witness_resolved_by_child,
    build_sharpened_witness_repair_receipt,
    build_species_balanced_action_shortlist,
    build_v21_native_primitive_library,
    certify_v21_hard_tminus_on_broker,
    compute_admitted_condition_digest,
    evaluate_challenger_earns_replacement,
    evaluate_v21_pilot10b_gates,
    evaluate_v21_prospective_probe_after_refit,
    fit_and_evaluate_v21_candidate_bundle,
    is_challenger_competitively_fitting,
    render_v21_schema_aware_prompt,
    run_classical_sindy_tminus_v21_hard,
    run_v21_paid_six_arm_episode,
    run_zero_identifier_leak_audit_or_raise,
    select_v21_incumbent_challenger_active_probe,
    verify_specific_witness_resolved_post_refit,
)
from hegel_v2_scigym.v21_synthetic_admission import run_v21_synthetic_admission_suite


def _host_tempdir_is_writable() -> bool:
    try:
        d = tempfile.mkdtemp(prefix="hegel_v21_probe_rw_")
        os.rmdir(d)
        return True
    except OSError:
        return False


def _make_v21_scaffold_sbml(
    species_defs: list[tuple[str, float, bool]],
    *,
    model_id: str = "syn_v21_model",
    comp_id: str = "comp_main",
    comp_vol: float = 1.0,
) -> str:
    """Builds a clean SBML L3V1 scaffold supporting floating and boundary species."""
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId(model_id)
    c = m.createCompartment()
    c.setId(comp_id)
    c.setConstant(True)
    c.setSize(float(comp_vol))
    for sid, ic, is_boundary in species_defs:
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment(comp_id)
        sp.setInitialConcentration(float(ic))
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(bool(is_boundary))
        sp.setConstant(False)
    return libsbml.writeSBMLToString(doc)


# ---------------------------------------------------------------------------
# 1. Current-Condition Archive Ranking (Closing P1-2a)
# ---------------------------------------------------------------------------

def test_parent_deleting_repair_has_no_minimality_or_gate_credit():
    species = ["u", "v", "w", "z"]
    scaffold = _make_v21_scaffold_sbml([(s, 1.0, False) for s in species])
    def edge(a, b):
        r, _ = normalize_v21_reaction_spec(
            {"reactants": [a], "products": [b]}, species, species, [], {}, set(),
        )
        assert r is not None
        return dict(r, rate=1.0)
    parent, additions = [edge("w", "v")], [edge("u", "w"), edge("w", "z"), edge("z", "v")]
    parent_ht = {"refuted": True, "causal_cert": {"missing_causal_paths": [
        {"condition_id": "perturb-u", "perturbed_source": "u", "affected_target": "v"}
    ]}}
    witness, = _extract_named_witnesses_from_cert(parent_ht)
    child_xml, _ = compile_v21_reactions_to_sbml(scaffold, additions)
    receipt = build_sharpened_witness_repair_receipt(
        None, slot=0, origin="llm_proposal",
        parent_entry={"candidate_id": "C0", "rxns": parent, "exec_hash": "parent", "hard_tminus": parent_ht},
        child_entry={"candidate_id": "C1", "rxns": additions, "exec_hash": "child", "xml": child_xml,
                     "hard_tminus": {"refuted": False, "eligible": True}},
        named_witness=witness, predeclared_parent_cid="C0", predeclared_witness_id=witness["witness_key"],
        proposed_edit_before_fit=additions,
    )
    assert receipt["specific_constraint_resolved_post_refit"] and receipt["predeclared_parent_and_witness_bound"]
    assert receipt["parent_preserving_additive"] is False
    assert receipt["is_minimal"] is False and receipt["witness_repair_gate_qualified"] is False
    result = verify_witness_repair_minimality(parent, additions, [0, 1, 2], scaffold, [], lambda trial: True)
    assert result["is_minimal"] is False and result["proper_subedits_tested"] == 0

    # Refit changes rates. Every subset must start from the actual original parent.
    refitted = [dict(parent[0], rate=10.0)] + additions
    trials = []
    def evaluate(trial):
        trials.append(trial)
        return len(trial) == 4
    proof = verify_witness_repair_minimality(parent, refitted, [1, 2, 3], scaffold, [], evaluate)
    assert proof["is_minimal"] and proof["proper_subedits_tested"] == 7
    assert all(trial[0] is parent[0] for trial in trials[1:])


@pytest.mark.parametrize("missing_field", ["predeclared_parent_and_witness_bound", "parent_preserving_additive"])
def test_gate_rejects_unbound_or_replacement_witness_receipts(missing_field):
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records:
        for receipt in record["arms"]["Hegel_v2_Full"]["diagnostics"]["witness_repair_receipts"]:
            receipt[missing_field] = False
    result = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, scope="pilot_10b", integrity_flags=flags)
    assert result["gates"]["mechanism_receipts"]["qualified_witness_repair_count"] == 0
    assert result["gates"]["mechanism_receipts"]["pass"] is False


def test_gate_rehashes_the_actual_prefit_reaction_cards():
    records, mids, flags = _passing_v21_gate_inputs()
    args = dict(expected_model_ids=mids, scope="pilot_10b", integrity_flags=flags)
    before = evaluate_v21_pilot10b_gates(records, **args)
    assert before["gates"]["mechanism_receipts"]["qualified_witness_repair_count"] == 7
    for record in records:
        for receipt in record["arms"]["Hegel_v2_Full"]["diagnostics"]["witness_repair_receipts"]:
            original, = receipt["proposed_edit_before_fit"]
            receipt["proposed_edit_before_fit"] = [dict(original, declared_modifiers=["S1"])]
    after = evaluate_v21_pilot10b_gates(records, **args)
    assert after["gates"]["mechanism_receipts"]["qualified_witness_repair_count"] == 0
    assert after["gates"]["mechanism_receipts"]["pass"] is False


def test_paid_proposal_witness_binding_requires_explicit_refuted_parent_and_own_witness():
    archive = V21CurrentConditionArchive("current")
    parent = {"candidate_id": "refuted", "valid": True, "admitted_condition_digest": "current", "hard_tminus": {
        "refuted": True, "causal_cert": {"missing_causal_paths": [
            {"condition_id": "dose", "perturbed_source": "u", "affected_target": "v"},
        ]},
    }}
    archive.active_by_cid = {"refuted": parent, "eligible": {
        "candidate_id": "eligible", "valid": True, "admitted_condition_digest": "current", "hard_tminus": {"eligible": True},
    }}
    witness, = _extract_named_witnesses_from_cert(parent["hard_tminus"])
    bindings = {"parent_candidate_id": "refuted", "witness_id": witness["witness_key"]}
    assert _predeclared_llm_repair(bindings, archive) == (parent, witness)
    for invalid in ({}, {"witness_id": witness["witness_key"]}, dict(bindings, parent_candidate_id="missing"),
                    dict(bindings, parent_candidate_id="eligible"), dict(bindings, witness_id="other")):
        assert _predeclared_llm_repair(invalid, archive) is None


def test_flux_witness_resolution_requires_passing_same_condition_window_and_species():
    scaffold = _make_v21_scaffold_sbml([("u", 2.0, False), ("v", 1.0, False)])
    species = ["u", "v"]
    rx, _ = normalize_v21_reaction_spec({"reactants": ["v"], "products": ["u"]}, species, species, [], {}, set())
    parent_xml, _ = compile_v21_reactions_to_sbml(scaffold, [dict(rx, rate=1.0)])
    obs = {"condition_id": "dose", "time": [1., 2., 4.], "amount": {"u": [2., 1., 0.], "v": [1., 2., 3.]}}
    cone = check_stoichiometric_subspace_feasibility(parent_xml, [obs])
    witness, = _extract_named_witnesses_from_cert({"refuted": True, "flux_cone_refuted": True, "flux_cone_cert": cone})
    assert witness["condition_id"] == "dose" and witness["t_start"] < witness["t_end"]
    correct_rx, _ = normalize_v21_reaction_spec({"reactants": ["u"], "products": ["v"]}, species, species, [], {}, set())
    child_xml, _ = compile_v21_reactions_to_sbml(scaffold, [dict(correct_rx, rate=1.0)])
    child = check_stoichiometric_subspace_feasibility(child_xml, [obs])
    assert _witness_resolved_by_child(witness, {"flux_cone_cert": child})
    assert not _witness_resolved_by_child(witness, {"flux_cone_cert": dict(child, status="untested")})
    assert not _witness_resolved_by_child(witness, {"flux_cone_cert": dict(child, window_evaluations=[])})
    for change in ({"condition_id": "different"}, {"t_end": 9.}, {"support_species": ["u"]}):
        assert not _witness_resolved_by_child(dict(witness, **change), {"flux_cone_cert": child})


def test_01_current_condition_archive_ranking_quarantines_stale_fits() -> None:
    """
    Verifies P1-2 current-condition archive ranking:
      - A stale older-condition fit (`digest_0`) with artificially lower `train_smape = 0.0001`
        NEVER beats a current-condition fit (`digest_1`, `train_smape = 0.045`) and NEVER enters
        prompt ranking, incumbent/challenger comparison, active probe design, or terminal lock!
    """
    partial_xml = _make_v21_scaffold_sbml([("S0", 3.0, False), ("S1", 0.2, False), ("S2", 0.1, False)])
    sedml = SedmlSpec(0.0, 0.0, 6.0, 40)
    sp_meds = {"S0": 1.0, "S1": 1.0, "S2": 1.0}
    rx_true, st = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["S0", "S1", "S2"], ["S0", "S1", "S2"], [], sp_meds, set(),
    )
    assert st == "ok" and rx_true is not None
    rx_true["rate"] = 0.45
    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rx_true])

    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    digest_0 = compute_admitted_condition_digest(broker.observations)
    archive = V21CurrentConditionArchive(digest_0)

    # Stale candidate A on baseline-only `digest_0` with an unbeatable low score `0.0001`
    rx_stale, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["S0", "S1", "S2"], ["S0", "S1", "S2"], [], sp_meds, set(),
    )
    assert rx_stale is not None
    rx_stale["rate"] = 0.2
    stale_xml, stale_pids = compile_v21_reactions_to_sbml(partial_xml, [rx_stale])
    stale_entry = {
        "candidate_id": archive.next_cid(),
        "valid": True,
        "source_tag": "baseline_only_fit",
        "admitted_condition_digest": digest_0,
        "rxns": [rx_stale],
        "emitted_support": [{"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"}],
        "xml": stale_xml,
        "xml_sha256": hashlib.sha256(stale_xml.encode("utf-8")).hexdigest(),
        "added_pids": stale_pids,
        "exec_key": make_v21_bundle_exec_key([rx_stale]),
        "exec_hash": v21_bundle_exec_hash([rx_stale]),
        "train_smape": 0.0001,
        "per_condition_smape": {"baseline": 0.0001},
        "per_species_smape": {"S0": 0.0001, "S1": 0.0001, "S2": 0.0001},
        "num_reactions": 1,
        "num_modifiers_total": 0,
        "score": 0.0041,
    }
    reg_stale = archive.register(stale_entry)

    # Purchase Probe 1 -> advance digest to `digest_1`
    broker.request_perturbation(broker.action_menu[0]["condition_id"])
    digest_1 = compute_admitted_condition_digest(broker.observations)
    assert digest_1 != digest_0

    snapped = archive.snapshot_for_refit_and_advance_digest(digest_1, priority_cids=[reg_stale["candidate_id"]])
    assert len(snapped) == 1
    assert archive.get_current_candidates(current_digest=digest_1) == []

    # Attempting to sneak the un-refitted `digest_0` entry back into `digest_1` MUST raise ValueError!
    with pytest.raises(ValueError, match="Stale candidate rejected"):
        archive.register(stale_entry)

    # Register a genuine `digest_1` candidate with higher score `0.049 > 0.0041`
    cur_entry = dict(stale_entry)
    cur_entry["candidate_id"] = archive.next_cid()
    cur_entry["admitted_condition_digest"] = digest_1
    cur_entry["rxns"] = [rx_true]
    cur_entry["exec_key"] = make_v21_bundle_exec_key([rx_true])
    cur_entry["exec_hash"] = v21_bundle_exec_hash([rx_true])
    cur_entry["train_smape"] = 0.045
    cur_entry["score"] = 0.049
    reg_cur = archive.register(cur_entry)

    ranked = archive.get_current_candidates(current_digest=digest_1)
    assert [c["candidate_id"] for c in ranked] == [reg_cur["candidate_id"]]
    assert all(c["admitted_condition_digest"] == digest_1 for c in ranked)

    # Prompt renderer MUST also reject any stale incumbent/challenger if passed directly
    with pytest.raises(RuntimeError, match="Stale incumbent"):
        render_v21_schema_aware_prompt(
            arm="Hegel_v2_Full",
            slot=1,
            episode_handle="EPISODE_01",
            current_digest=digest_1,
            scaffold_summary={"pure_reaction_species": ["S0", "S1", "S2"], "boundary_species": []},
            observations=broker.observations,
            action_menu=broker.action_menu,
            budget_receipt=broker.budget.receipt(),
            incumbent_entry=stale_entry,
            challenger_entries=[],
            challenger_notes={},
            archive_candidates=ranked,
            top_primitives=[],
            purchased_probe_outcomes=[],
            call_feedback_history=[],
        )


# ---------------------------------------------------------------------------
# 2. Executable-Key Invalidation on Refit Support Drop (Closing P1-2b)
# ---------------------------------------------------------------------------

def test_02_executable_key_invalidation_on_refit_zero_weight_drop() -> None:
    """
    Verifies P1-2 executable-key invalidation:
      - When a candidate initially has 2 reactions `[S0 -> S1, S1 -> S2]` (`old_exec_key`),
        and refitting on `(baseline, probe_1)` drops zero-weight `S1 -> S2` leaving ONLY `[S0 -> S1]`
        (`new_exec_key != old_exec_key`), `old_exec_key` AND `old_cid` are cleanly invalidated so no
        stale alias survives in `exec_key_to_cid` or `active_by_cid`!
    """
    partial_xml = _make_v21_scaffold_sbml([("S0", 4.0, False), ("S1", 0.0, False), ("S2", 0.0, False)])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 40)
    sp_meds = {"S0": 2.0, "S1": 1.0, "S2": 1.0}
    f_all = ["S0", "S1", "S2"]

    rx_real, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    rx_spurious, _ = normalize_v21_reaction_spec(
        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    assert rx_real is not None and rx_spurious is not None
    rx_real["rate"] = 0.5
    rx_spurious["rate"] = 0.01

    # Ground truth ONLY has `S0 -> S1` (`S2` stays identically 0.0 across all trajectories!)
    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rx_real])
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    d0 = compute_admitted_condition_digest(broker.observations)
    archive = V21CurrentConditionArchive(d0)

    two_xml, two_pids = compile_v21_reactions_to_sbml(partial_xml, [rx_real, rx_spurious])
    old_ek = make_v21_bundle_exec_key([rx_real, rx_spurious])
    old_eh = v21_bundle_exec_hash([rx_real, rx_spurious])
    old_ent = {
        "candidate_id": "C0",
        "valid": True,
        "source_tag": "initial_2rxn",
        "admitted_condition_digest": d0,
        "rxns": [rx_real, rx_spurious],
        "emitted_support": [],
        "xml": two_xml,
        "xml_sha256": hashlib.sha256(two_xml.encode("utf-8")).hexdigest(),
        "added_pids": two_pids,
        "exec_key": old_ek,
        "exec_hash": old_eh,
        "train_smape": 0.02,
        "per_condition_smape": {"baseline": 0.02},
        "per_species_smape": {"S0": 0.01, "S1": 0.01, "S2": 0.04},
        "num_reactions": 2,
        "num_modifiers_total": 0,
        "score": 0.028,
    }
    archive.register(old_ent)
    assert old_ek in archive.exec_key_to_cid

    # Purchase Probe 1 and refit `[rx_real, rx_spurious]` via real `fit_and_evaluate_v21_candidate_bundle`
    broker.request_perturbation(broker.action_menu[0]["condition_id"])
    d1 = compute_admitted_condition_digest(broker.observations)
    to_refit = archive.snapshot_for_refit_and_advance_digest(d1, priority_cids=["C0"])
    meds_1 = _compute_all_species_medians(f_all, broker.observations, partial_xml)

    refitted = fit_and_evaluate_v21_candidate_bundle(
        broker,
        to_refit[0]["rxns"],
        F_obs=f_all,
        allowed_species=f_all,
        boundary_species=[],
        sp_meds=meds_1,
        existing_rpm=set(),
        current_digest=d1,
        arm="Hegel_v2_Full",
        candidate_id="C0",
        source_tag="refit",
        allow_use_reserved_budget=True,
    )
    assert refitted["valid"] is True
    # Since S2(t) == 0 everywhere in truth, NNLS drops `S1 -> S2` to zero weight!
    assert len(refitted["rxns"]) == 1
    assert refitted["exec_key"] != old_ek

    reg_new, altered = archive.register_refitted_candidate(to_refit[0], refitted)
    assert altered is True
    assert reg_new is not None
    assert reg_new["lineage_xml_sha256s"] == [old_ent["xml_sha256"], refitted["xml_sha256"]]
    assert old_ek not in archive.exec_key_to_cid, "Old 2-reaction exec_key MUST be invalidated!"
    assert "C0" not in archive.active_by_cid, "Old candidate_id alias C0 MUST NOT survive support drop!"
    assert reg_new["exec_key"] in archive.exec_key_to_cid
    assert len(archive.invalidated_exec_keys) == 1
    assert archive.invalidated_exec_keys[0]["old_exec_hash"] == old_eh
    assert archive.invalidated_exec_keys[0]["new_exec_hash"] == reg_new["exec_hash"]


# ---------------------------------------------------------------------------
# 3. Equivalent Exporter Conventions & Declaration Round-Trip Invariance (P1-3a)
# ---------------------------------------------------------------------------

def test_03_equivalent_exporter_conventions_and_declaration_round_trip_invariance() -> None:
    """
    Verifies P1-3 decoupled `kinetic_spec` vs `declared_modifiers`:
      - Legal participant-modifier overlap (`[A] -> [B]` with `declared_modifiers=["A"]` and `kinetic_terms=[("A", 1)]`)
        is preserved under `exporter_policy="preserve"`, stripped of participant overlap under `"minimal_external"`,
        and added under `"include_kinetic_participants"`, with EXACT `1e-12` rate and trajectory invariance!
      - Also verifies `[] -> [A]` with `kinetic_terms=[("A", 1)]` and `[A] -> []` with `kinetic_terms=[("A", 2)]`
        and `declared_modifiers=[]` compile and pass `validate_candidate_against_scaffold`.
    """
    partial_xml = _make_v21_scaffold_sbml([("A", 2.5, False), ("B", 0.3, False), ("M", 1.2, False)])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 50)
    sp_list = ["A", "B", "M"]
    meds = {"A": 2.5, "B": 0.5, "M": 1.2}

    raw_overlap = {
        "reactants": ["A"],
        "products": ["B"],
        "declared_modifiers": ["A", "M"],
        "modifiers": ["A", "M"],
        "kinetic_kind": "mass_action",
        "kinetic_terms": [("A", 1), ("M", 1)],
        "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A", 1), ("M", 1)]},
    }

    xmls_by_policy: dict[str, str] = {}
    trajs_by_policy: dict[str, dict[str, np.ndarray]] = {}
    rates_by_policy: dict[str, float] = {}

    for pol in ("preserve", "minimal_external", "include_kinetic_participants"):
        norm_rx, st = normalize_v21_reaction_spec(
            raw_overlap, sp_list, sp_list, [], meds, set(), exporter_policy=pol
        )
        assert st == "ok" and norm_rx is not None, f"Failed under policy {pol}: {st}"
        norm_rx["rate"] = 0.35
        c_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [norm_rx])
        ok_v, v_msg = validate_candidate_against_scaffold(partial_xml, c_xml, reject_inert=True)
        assert ok_v, f"Scaffold validator rejected valid {pol} export: {v_msg}"

        p_info = parse_sbml_structure(c_xml)
        mods = set(p_info["reactions"][0]["modifiers"])
        assert "M" in mods, "External kinetic dependency M MUST always be declared in listOfModifiers!"
        if pol in ("preserve", "include_kinetic_participants"):
            assert "A" in mods, f"Policy {pol} MUST preserve/include participant-modifier overlap on A!"
        else:
            assert "A" not in mods, "Policy minimal_external MUST omit reactant A from listOfModifiers!"

        rr = roadrunner.RoadRunner(c_xml)
        rates_by_policy[pol] = float(rr.model.getReactionRates()[0])
        sim = simulate_sbml(c_xml, sedml, initial_conc_overrides={"A": 3.2, "M": 1.8}, max_points=51)
        xmls_by_policy[pol] = c_xml
        trajs_by_policy[pol] = sim["conc"]

    # Exact rate and trajectory invariance across all 3 declaration conventions!
    assert abs(rates_by_policy["preserve"] - rates_by_policy["minimal_external"]) <= 1e-12
    assert abs(rates_by_policy["preserve"] - rates_by_policy["include_kinetic_participants"]) <= 1e-12
    for sp in sp_list:
        np.testing.assert_allclose(trajs_by_policy["preserve"][sp], trajs_by_policy["minimal_external"][sp], rtol=0.0, atol=1e-11)
        np.testing.assert_allclose(trajs_by_policy["preserve"][sp], trajs_by_policy["include_kinetic_participants"][sp], rtol=0.0, atol=1e-11)

    # Decoupled autocatalytic birth `[] -> [A]` (`k * A`) and quadratic sink `[A] -> []` (`k * A^2`) with `declared_modifiers=[]`
    rx_auto, st_a = normalize_v21_reaction_spec(
        {
            "reactants": [],
            "products": ["A"],
            "declared_modifiers": [],
            "kinetic_kind": "mass_action",
            "kinetic_terms": [("A", 1)],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A", 1)]},
        },
        sp_list, sp_list, [], meds, set(),
    )
    rx_quad, st_q = normalize_v21_reaction_spec(
        {
            "reactants": ["A"],
            "products": [],
            "declared_modifiers": [],
            "kinetic_kind": "mass_action",
            "kinetic_terms": [("A", 2)],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("A", 2)]},
        },
        sp_list, sp_list, [], meds, set(),
    )
    assert st_a == "ok" and rx_auto is not None
    assert st_q == "ok" and rx_quad is not None
    rx_auto["rate"] = 0.25
    rx_quad["rate"] = 0.15
    aq_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rx_auto, rx_quad])
    ok_aq, msg_aq = validate_candidate_against_scaffold(partial_xml, aq_xml, reject_inert=True)
    assert ok_aq, f"Decoupled birth/quadratic sink failed validation: {msg_aq}"


# ---------------------------------------------------------------------------
# 4. Publicly Declared Boundary Species Participants (`0076`-like Fixture, P1-3b)
# ---------------------------------------------------------------------------

def test_04_public_boundary_species_accepted_across_all_applicable_arms() -> None:
    """
    Verifies P1-3 boundary species support (`0076`-like synthetic fixture):
      - Publicly declared `boundaryCondition="true"` species (`B_src`, `B_sink`) are legally accepted
        as reaction participants in `v21_compiler`, `validate_candidate_against_scaffold`,
        `build_v21_native_primitive_library`, and all applicable arms (`< 0.05` fitted SMAPE),
        while inert boundary-only reactions (`B_src -> B_sink`) are strictly rejected!
    """
    partial_xml = _make_v21_scaffold_sbml([
        ("B_src", 3.0, True),
        ("X1", 0.4, False),
        ("X2", 0.1, False),
        ("B_sink", 0.5, True),
    ])
    sedml = SedmlSpec(0.0, 0.0, 6.0, 45)
    pure_sp = ["X1", "X2"]
    bound_sp = ["B_src", "B_sink"]
    allowed_sp = pure_sp + bound_sp
    meds = {"B_src": 3.0, "X1": 1.0, "X2": 1.0, "B_sink": 0.5}

    # Inert boundary-only reaction `B_src -> B_sink` MUST be rejected (`0` net floating stoichiometry)!
    bad_bnd, bad_reason = normalize_v21_reaction_spec(
        {"reactants": ["B_src"], "products": ["B_sink"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, pure_sp, bound_sp, meds, set(),
    )
    assert bad_bnd is None, f"Boundary-only reaction must be rejected, got {bad_reason}"

    # Lawful boundary-coupled chain `B_src -> X1 -> X2 -> B_sink`
    r1, _ = normalize_v21_reaction_spec(
        {"reactants": ["B_src"], "products": ["X1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, pure_sp, bound_sp, meds, set(),
    )
    r2, _ = normalize_v21_reaction_spec(
        {"reactants": ["X1"], "products": ["X2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, pure_sp, bound_sp, meds, set(),
    )
    r3, _ = normalize_v21_reaction_spec(
        {"reactants": ["X2"], "products": ["B_sink"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, pure_sp, bound_sp, meds, set(),
    )
    assert r1 is not None and r2 is not None and r3 is not None
    r1["rate"], r2["rate"], r3["rate"] = 0.25, 0.6, 0.5
    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [r1, r2, r3])
    ok_t, msg_t = validate_candidate_against_scaffold(partial_xml, truth_xml, reject_inert=True)
    assert ok_t, f"Boundary-participant SBML rejected by validator: {msg_t}"

    # Verify uniform native library contains boundary-participant primitives & engine-matched control recovers `< 0.05` SMAPE
    prim_lib = build_v21_native_primitive_library(pure_sp, bound_sp, meds, set())
    has_b_in = any(
        any(sp == "B_src" for sp, _ in rx["reactants"]) and any(sp == "X1" for sp, _ in rx["products"])
        for rx in prim_lib
    )
    has_b_out = any(
        any(sp == "X2" for sp, _ in rx["reactants"]) and any(sp == "B_sink" for sp, _ in rx["products"])
        for rx in prim_lib
    )
    assert has_b_in and has_b_out

    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    ctrl_out = run_classical_sindy_tminus_v21_hard(broker)
    assert ctrl_out["abstained"] is False
    assert ctrl_out["train_smape"] < 0.05


# ---------------------------------------------------------------------------
# 5. Reversible-Flux Signed Cone Certification (`0` False Vetoes + Power, P1-3c)
# ---------------------------------------------------------------------------

def test_05_reversible_flux_signed_cone_certification_soundness_and_power() -> None:
    """
    Verifies P1-3 reversible signed flux cone `[S, -S_rev]`:
      - Single exported `<reaction reversible="true">` (`A <-> B`) has `0` false vetoes on BOTH
        net-forward (`A(0)=4, B(0)=0.2`) AND net-reverse (`A(0)=0.2, B(0)=4`) lawful trajectories!
      - Genuine unlawful mass leak (`A + B` decaying via unmodeled `B -> []`) IS refuted!
    """
    partial_xml = _make_v21_scaffold_sbml([("A", 4.0, False), ("B", 0.2, False)])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 40)
    sp = ["A", "B"]
    meds = {"A": 2.0, "B": 2.0}

    rev_rx, st = normalize_v21_reaction_spec(
        {"reactants": ["A"], "products": ["B"], "declared_modifiers": [], "kinetic_kind": "reversible_mass_action"},
        sp, sp, [], meds, set(),
    )
    assert st == "ok" and rev_rx is not None
    rev_rx["rate"] = 0.5
    rev_rx["rate_rev"] = 0.4
    rev_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rev_rx])

    rev_info = parse_sbml_structure(rev_xml)
    assert rev_info["num_reactions"] == 1
    assert rev_info["reactions"][0]["reversible"] is True

    # Simulate lawful reversible model under BOTH forward-net baseline AND reverse-net perturbation `B=5.0`
    broker_lawful = ExperimentBroker(rev_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    obs_fwd = broker_lawful.get_baseline()
    # Add explicit reverse-direction trajectory (`A=0.2, B=5.0` -> net flux flows `B -> A`!)
    sim_rev = simulate_sbml(rev_xml, sedml, initial_conc_overrides={"A": 0.2, "B": 5.0})
    obs_rev = {
        "condition_id": "A=0.2|B=5",
        "overrides": {"A": 0.2, "B": 5.0},
        "time": sim_rev["time"],
        "floating_species": ["A", "B"],
        "conc": sim_rev["conc"],
        "amount": {k: v.copy() for k, v in sim_rev["conc"].items()},
        "numerical_jitter": {"A": 1e-9, "B": 1e-9},
    }

    cons_lawful = certify_stoichiometric_conservation_cliff(rev_xml, [obs_fwd, obs_rev], require_jitter=True)
    assert cons_lawful["refuted"] is False, f"False conservation veto on lawful reversible exchange: {cons_lawful}"

    cone_fwd = check_stoichiometric_subspace_feasibility(rev_xml, [obs_fwd])
    cone_rev = check_stoichiometric_subspace_feasibility(rev_xml, [obs_rev])
    assert cone_fwd.get("status", "") != "violated" and cone_fwd.get("feasible", True) is not False
    assert cone_rev.get("status", "") != "violated" and cone_rev.get("feasible", True) is not False, (
        f"False subspace cone veto on reverse-flux trajectory: {cone_rev}"
    )

    # Unlawful mass leak truth: `A <-> B` PLUS `B -> []` (`k_leak = 0.6`) -> `A + B` is NOT conserved!
    leak_rx, _ = normalize_v21_reaction_spec(
        {"reactants": ["B"], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    assert leak_rx is not None
    leak_rx["rate"] = 0.6
    leak_truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rev_rx, leak_rx])
    broker_leak = ExperimentBroker(leak_truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    obs_leak = broker_leak.get_baseline()

    cons_refuted = certify_stoichiometric_conservation_cliff(rev_xml, [obs_leak], require_jitter=True)
    assert cons_refuted["refuted"] is True, "Closed reversible model A <-> B MUST be refuted under genuine mass leak!"


# ---------------------------------------------------------------------------
# 6. Opaque Episode Relabeling Invariance & Zero-Identifier-Leak Audit (P1-1)
# ---------------------------------------------------------------------------

def test_06_opaque_episode_relabeling_invariance_and_zero_identifier_leak_audit() -> None:
    """
    Verifies P1-1 opaque episode relabeling & zero-leak audit:
      - Distinctive BioModels accession (`BIOMD0000000892`), compartment (`cytoplasm_comp`),
        species (`MAPK_active`, `MEK_phos`, `RAF_kinase`), parameter (`k_cat_raf`), and reaction
        (`R_raf_activation`) NEVER appear anywhere in rendered prompts, action names, or receipts!
      - Tie-breaking order of relabeled action menu is invariant to renaming original species IDs.
      - Injecting any leaked identifier triggers `RuntimeError` immediately.
      - Unmapping locked `pred_xml` strictly in the scorer restores original IDs cleanly.
    """
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    m.setId("BIOMD0000000892_model")
    c = m.createCompartment()
    c.setId("cytoplasm_comp")
    c.setConstant(True)
    c.setSize(1.0)
    c.setSpatialDimensions(3)
    for sid, ic in (("RAF_kinase", 2.0), ("MEK_phos", 0.4), ("MAPK_active", 0.1)):
        sp = m.createSpecies()
        sp.setId(sid)
        sp.setCompartment("cytoplasm_comp")
        sp.setInitialConcentration(ic)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    p = m.createParameter()
    p.setId("k_cat_raf")
    p.setConstant(True)
    p.setValue(0.3)
    rx = m.createReaction()
    rx.setId("R_raf_activation")
    rx.setReversible(False)
    rx.setFast(False)
    sr = rx.createReactant()
    sr.setSpecies("RAF_kinase")
    sr.setStoichiometry(1.0)
    sr.setConstant(True)
    sp_ref = rx.createProduct()
    sp_ref.setSpecies("MEK_phos")
    sp_ref.setStoichiometry(1.0)
    sp_ref.setConstant(True)
    kl = rx.createKineticLaw()
    kl.setMath(libsbml.parseL3Formula("cytoplasm_comp * k_cat_raf * RAF_kinase"))
    partial_xml = libsbml.writeSBMLToString(doc)

    # Truth adds `MEK_phos -> MAPK_active`
    meds = {"RAF_kinase": 2.0, "MEK_phos": 0.4, "MAPK_active": 0.1}
    f_orig = ["RAF_kinase", "MEK_phos", "MAPK_active"]
    existing_rpm_orig = parse_sbml_structure(partial_xml)["rpm_set"]
    add_rx, _ = normalize_v21_reaction_spec(
        {"reactants": ["MEK_phos"], "products": ["MAPK_active"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_orig, f_orig, [], meds, existing_rpm_orig,
    )
    assert add_rx is not None
    add_rx["rate"] = 0.55
    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [add_rx])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 35)

    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    relabeler = _construct_relabeler(
        partial_xml,
        original_model_id="BIOMD0000000892",
        episode_handle="EPISODE_07",
        action_menu=broker.action_menu,
    )
    mock_client = ScriptedMockLLMClient(
        _v21_deterministic_parity_responder,
        max_input_tokens=V21_HARD_MAX_INPUT_TOKENS,
        max_output_tokens=2000,
    )
    ep_out = run_v21_paid_six_arm_episode(
        "Hegel_v2_Full",
        broker,
        mock_client,
        episode_handle="EPISODE_07",
        original_model_id="BIOMD0000000892",
        relabeler=relabeler,
    )

    assert ep_out["diagnostics"]["zero_identifier_leak_audit"]["passed"] is True
    assert ep_out["diagnostics"]["zero_identifier_leak_audit"]["leak_count"] == 0
    assert len(ep_out["rendered_prompts"]) == 4

    forbidden_tokens = (
        "BIOMD",
        "000892",
        "cytoplasm_comp",
        "RAF_kinase",
        "MEK_phos",
        "MAPK_active",
        "k_cat_raf",
        "R_raf_activation",
    )
    combined_blob = "\n".join(ep_out["rendered_prompts"]) + "\n" + json.dumps(
        {"probe_log": ep_out["probe_log"], "slots": ep_out["llm_slot_logs"], "diag": ep_out["diagnostics"]},
        sort_keys=True,
    )
    for tok in forbidden_tokens:
        assert tok not in combined_blob, f"Forbidden original token {tok!r} leaked into prompts or receipts!"

    # Intentional leak injection MUST raise RuntimeError immediately!
    with pytest.raises(RuntimeError):
        run_zero_identifier_leak_audit_or_raise(
            relabeler,
            rendered_prompts=["Prompt mentioning RAF_kinase"],
            action_menu=[],
            receipts={},
        )
    with pytest.raises(RuntimeError):
        run_zero_identifier_leak_audit_or_raise(
            relabeler,
            rendered_prompts=["Prompt mentioning BIOMD0000000892"],
            action_menu=[],
            receipts={},
        )

    # Verify parent-side unmapped XML on `broker.locked_submission_xml` scores cleanly in original space!
    assert broker.locked_submission_xml is not None
    panel = generate_fresh_hidden_panel(truth_xml, partial_xml, sedml, "BIOMD0000000892", secret_salt="ab" * 32)
    sc = score_locked_submission(truth_xml, partial_xml, broker.locked_submission_xml, sedml, panel, reject_inert=True)
    assert sc["valid_scaffold"] is True and sc["execution_ok"] is True

    # Relabeling invariance check: permuting original XML species declaration order produces IDENTICAL opaque XML & action menu,
    # and distinct original species names produce purely opaque S0, S1 keys!
    p_order_1 = _make_v21_scaffold_sbml([("ZZZ_sp", 2.0, False), ("AAA_sp", 1.0, False)], model_id="M_orig")
    p_order_2 = _make_v21_scaffold_sbml([("AAA_sp", 1.0, False), ("ZZZ_sp", 2.0, False)], model_id="M_orig")
    b1 = ExperimentBroker(p_order_1, p_order_1, sedml)
    b2 = ExperimentBroker(p_order_2, p_order_2, sedml)
    rel1 = _construct_relabeler(p_order_1, original_model_id="BIOMD0000000123", episode_handle="EPISODE_99", action_menu=b1.action_menu)
    rel2 = _construct_relabeler(p_order_2, original_model_id="BIOMD0000000123", episode_handle="EPISODE_99", action_menu=b2.action_menu)
    from hegel_v2_scigym.v21_six_arm_runner import _get_relabeled_partial_xml, _map_action_menu_opaque
    assert _get_relabeled_partial_xml(rel1) == _get_relabeled_partial_xml(rel2)
    menu_opaque_1 = _map_action_menu_opaque(rel1, b1.action_menu)
    menu_opaque_2 = _map_action_menu_opaque(rel2, b2.action_menu)
    assert menu_opaque_1 == menu_opaque_2
    assert [a["species"] for a in menu_opaque_1] == ["S0", "S0", "S1", "S1"]


# ---------------------------------------------------------------------------
# 7. Maximal-Size Schema-Aware Prompt Rendering (< 7,000 Tokens, 0 Truncations)
# ---------------------------------------------------------------------------

def test_07_maximal_size_schema_aware_prompt_rendering_under_7k_zero_truncation() -> None:
    """
    Verifies uniform schema-aware prompt compression across ALL 6 paid arms under maximal stress:
      - `< 7,000` estimated input tokens (`<= 6,800` target).
      - `0` mid-object truncations (`TRUNCATION_MARKER not in prompt`, strict `json.loads` succeeds).
      - Logs `prompt_section_tokens`, `omitted_entries`, and `effective_prompt_sha256`.
      - Gives `Flat_Reflexion`, `Hegel_v2_NoTminus`, `Hegel_v2_NoTplus_NoActive`, and `Hegel_v2_Full`
        the exact same `structured_reflection_ledger`, and caps donor motif cards at `<= 2`.
    """
    digest = "f" * 64
    f_species = [f"S{i}" for i in range(14)]
    t_grid = np.linspace(0.0, 10.0, 51)
    stress_obs = [
        {
            "condition_id": "baseline" if k == 0 else f"S{k}=1.5",
            "overrides": {} if k == 0 else {f"S{k}": 1.5},
            "time": t_grid,
            "floating_species": f_species,
            "conc": {s: np.linspace(1.0, 0.2 + 0.01 * i, 51) for i, s in enumerate(f_species)},
            "amount": {s: np.linspace(1.0, 0.2 + 0.01 * i, 51) for i, s in enumerate(f_species)},
        }
        for k in range(3)
    ]
    stress_menu = [
        {"condition_id": f"{s}={d}", "species": s, "dose": d, "overrides": {s: d}}
        for s in f_species
        for d in (0.5, 1.5)
    ]
    scaffold_summary = {
        "floating_species": f_species,
        "pure_reaction_species": f_species,
        "boundary_species": ["B0", "B1"],
        "retained_reactions": [
            {"id": f"R{i}", "reversible": False, "reactants": [f"S{i % 14}"], "products": [f"S{(i + 1) % 14}"], "modifiers": [f"S{(i + 2) % 14}"]}
            for i in range(32)
        ],
    }

    def _fake_cand(idx: int, refuted: bool = False) -> dict[str, Any]:
        return {
            "candidate_id": f"C{idx}",
            "valid": True,
            "exec_hash": hashlib.sha256(f"cand_{idx}".encode("utf-8")).hexdigest()[:16],
            "admitted_condition_digest": digest,
            "source_tag": f"stress_source_{idx}",
            "emitted_support": [
                {
                    "reactants": [f"S{j % 14}"],
                    "products": [f"S{(j + 1) % 14}"],
                    "declared_modifiers": [f"S{(j + 2) % 14}"],
                    "kinetic_kind": "hill_mod_conv",
                    "km_mult": 1.0,
                    "fitted_rate": 0.42,
                }
                for j in range(idx, idx + 4)
            ],
            "dropped_zero_weight_reactions": [{"reactants": ["S0"], "products": ["S1"], "kinetic_kind": "mass_action"}],
            "train_smape": 0.02 + 0.005 * idx,
            "per_condition_smape": {"baseline": 0.02, "S1=1.5": 0.03, "S2=1.5": 0.025},
            "per_species_smape": {s: 0.02 + 0.001 * i for i, s in enumerate(f_species)},
            "score": 0.03 + 0.005 * idx,
            "polished": idx < 2,
            "hard_tminus": {
                "eligible": not refuted,
                "refuted": refuted,
                "num_violated_invariants": 1 if refuted else 0,
                "num_multi_species_violations": 1 if refuted else 0,
                "num_missing_causal_paths": 1 if refuted else 0,
            },
        }

    inc = _fake_cand(0)
    chals = [_fake_cand(1), _fake_cand(2)]
    archive_all = [inc] + chals + [_fake_cand(i) for i in range(3, 35)]
    refuted_all = [_fake_cand(100 + i, refuted=True) for i in range(12)]
    stress_prims = [
        {"reactants": [f"S{i % 14}"], "products": [f"S{(i + 3) % 14}"], "declared_modifiers": [], "kinetic_kind": "mm", "residual_corr": 0.9 - 0.01 * i}
        for i in range(36)
    ]
    stress_refl = [
        {
            "slot": i % 4,
            "incumbent_id": "C0",
            "incumbent_prediction_check": "x" * 180,
            "conflicting_observation": "y" * 180,
            "challenger_justification": "z" * 180,
            "revision_decision": "test_challenger",
        }
        for i in range(18)
    ]
    stress_motifs = [
        {
            "motif_id": f"motif_{i:02d}",
            "role_mapping": {"R0": "S0", "R1": "S1", "R2": "S2"},
            "proposed_two_reaction_edit": [
                {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "reversible_mass_action"},
                {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mm", "km_mult": 1.0},
            ],
        }
        for i in range(8)
    ]
    stress_wclauses = [
        {"witness_type": "missing_causal_path", "perturbed_source": f"S{i % 14}", "affected_target": f"S{(i + 5) % 14}", "repair_requirement": "add_directed_path" * 4}
        for i in range(16)
    ]
    stress_abl = [{"candidate_id": f"C{i}", "reaction_idx": 0, "mean_smape_diff": 0.04} for i in range(12)]
    stress_hist = [{"slot": i, "parse_ok": True, "evaluated_bundles": [{"candidate_id": f"C{j}"} for j in range(6)]} for i in range(4)]

    for arm in V21_PAID_SIX_ARMS:
        prompt, telem = render_v21_schema_aware_prompt(
            arm=arm,
            slot=2,
            episode_handle="EPISODE_12",
            current_digest=digest,
            scaffold_summary=scaffold_summary,
            observations=stress_obs,
            action_menu=stress_menu,
            budget_receipt={"forward_sims": 500, "max_forward_sims": 2048},
            incumbent_entry=inc,
            challenger_entries=chals,
            challenger_notes={"C1": {"role": "challenger"}, "C2": {"role": "challenger"}},
            archive_candidates=archive_all,
            top_primitives=stress_prims,
            purchased_probe_outcomes=[{"slot": 0, "condition_id": "S1=1.5"}, {"slot": 1, "condition_id": "S2=1.5"}],
            call_feedback_history=stress_hist,
            reflection_ledger=stress_refl,
            static_index_meta={"frozen": True, "static_index_sha256": "a" * 64} if arm == "Static_PreProbe1_Union" else None,
            refuted_repair_candidates=refuted_all,
            witness_repair_clauses=stress_wclauses,
            ablation_history=stress_abl,
        )
        assert TRUNCATION_MARKER not in prompt
        assert MODIFIER_PARSIMONY_INSTRUCTION in prompt
        tok_cnt = estimate_tokens(prompt)
        assert tok_cnt < V21_HARD_MAX_INPUT_TOKENS and tok_cnt <= 6800
        assert telem["estimated_input_tokens"] == tok_cnt
        assert telem["zero_mid_object_truncation"] is True
        assert telem["effective_prompt_sha256"] == hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        assert len(telem["omitted_entries"]) >= 1
        assert "incumbent_candidate" in telem["prompt_section_tokens"]

        body_line = prompt.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]
        ctx_parsed = json.loads(body_line)
        assert ctx_parsed["incumbent_candidate"]["candidate_id"] == "C0"
        assert len(ctx_parsed["challenger_candidates"]) == 2
        if arm in REFLECTIVE_INCUMBENT_ARMS:
            assert "structured_reflection_ledger" in ctx_parsed and len(ctx_parsed["structured_reflection_ledger"]) >= 2
        else:
            assert "structured_reflection_ledger" not in ctx_parsed
        assert "retrieved_donor_motif_cards" not in ctx_parsed


# ---------------------------------------------------------------------------
# 8. Sharpened T- Witness Attribution & Proper-Subedit Minimality (P1-4b)
# ---------------------------------------------------------------------------

def test_08_sharpened_tminus_witness_attribution_and_proper_subedit_minimality() -> None:
    """
    Verifies P1-4b sharpened T- witness attribution:
      - Records immutable `parent_exec_hash`, `child_exec_hash`, `named_witness`,
        `proposed_edit_before_fit`, `specific_constraint_resolved_post_refit == True`,
        and tests proper subedits via `verify_witness_repair_minimality`!
      - Distinguishes minimal 1-reaction repair (`is_minimal == True`) from bloated 2-reaction
        repair (`is_minimal == False` with `minimal_counterexample_subedit`).
      - Verifies a refuted candidate CANNOT lock (`abstained == True`, `F1=0.0, SMAPE=1.0`).
    """
    partial_xml = _make_v21_scaffold_sbml([("S0", 4.0, False), ("S1", 0.2, False), ("S2", 0.0, False)])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 40)
    sp = ["S0", "S1", "S2"]
    meds = {"S0": 2.0, "S1": 1.0, "S2": 1.0}

    r01, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    r12, _ = normalize_v21_reaction_spec(
        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    r0_sink, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    assert r01 is not None and r12 is not None and r0_sink is not None
    r01["rate"], r12["rate"], r0_sink["rate"] = 0.6, 0.45, 0.05

    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [r01, r12])
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    d0 = compute_admitted_condition_digest(broker.observations)

    # Parent candidate has ONLY `S0 -> S1`, so `S0 + S1` is conserved & `S2` is zero-row isolated -> REFUTED!
    parent_ent = fit_and_evaluate_v21_candidate_bundle(
        broker, [r01], F_obs=sp, allowed_species=sp, boundary_species=[], sp_meds=meds,
        existing_rpm=set(), current_digest=d0, arm="Hegel_v2_Full", candidate_id="C_parent", source_tag="refuted_parent",
    )
    assert parent_ent["valid"] is True
    assert parent_ent["hard_tminus"]["refuted"] is True
    named_ws = _extract_named_witnesses_from_cert(parent_ent["hard_tminus"])
    assert len(named_ws) >= 1
    target_w = named_ws[0]

    # 1. Minimal 1-reaction rescue `[r12]` resolves the specific conservation witness!
    child_min = fit_and_evaluate_v21_candidate_bundle(
        broker, [r01, r12], F_obs=sp, allowed_species=sp, boundary_species=[], sp_meds=meds,
        existing_rpm=set(), current_digest=d0, arm="Hegel_v2_Full", candidate_id="C_min", source_tag="minimal_child",
    )
    assert child_min["valid"] is True and child_min["hard_tminus"]["eligible"] is True
    rec_min = build_sharpened_witness_repair_receipt(
        broker,
        slot=1,
        origin="test_minimal",
        parent_entry=parent_ent,
        child_entry=child_min,
        named_witness=target_w,
        predeclared_parent_cid=parent_ent["candidate_id"], predeclared_witness_id=target_w["witness_key"],
        proposed_edit_before_fit=[r12],
        check_minimality=True,
    )
    assert rec_min is not None
    assert rec_min["parent_exec_hash"] == parent_ent["exec_hash"]
    assert rec_min["child_exec_hash"] == child_min["exec_hash"]
    assert rec_min["specific_constraint_resolved_post_refit"] is True
    assert rec_min["is_minimal"] is True
    assert rec_min["exhaustive_minimality_proven"] is True
    assert rec_min["minimality_scope"] == "exact_all_proper_subsets"
    assert rec_min["proper_subedits_tested"] >= 1

    # 2. Non-minimal 2-reaction edit `[r12, r0_sink]` -> proper subedit `[r12]` already resolves `target_w`!
    bloated_xml, bloated_pids = compile_v21_reactions_to_sbml(partial_xml, [r01, r12, r0_sink])
    bloated_child = dict(child_min)
    bloated_child["candidate_id"] = "C_bloated"
    bloated_child["rxns"] = [r01, r12, r0_sink]
    bloated_child["xml"] = bloated_xml
    bloated_child["added_pids"] = bloated_pids
    bloated_child["exec_key"] = make_v21_bundle_exec_key([r01, r12, r0_sink])
    bloated_child["exec_hash"] = v21_bundle_exec_hash([r01, r12, r0_sink])
    rec_bloated = build_sharpened_witness_repair_receipt(
        broker,
        slot=1,
        origin="test_nonminimal",
        parent_entry=parent_ent,
        child_entry=bloated_child,
        named_witness=target_w,
        predeclared_parent_cid=parent_ent["candidate_id"], predeclared_witness_id=target_w["witness_key"],
        proposed_edit_before_fit=[r12, r0_sink],
        check_minimality=True,
    )
    assert rec_bloated is not None
    assert rec_bloated["is_minimal"] is False
    assert rec_bloated["proper_subedits_tested"] >= 2
    assert rec_bloated["minimal_counterexample_subedit"] is not None


# ---------------------------------------------------------------------------
# 9. Decision-Relevant Active Probing & Indistinguishable Fallback (P1-4c)
# ---------------------------------------------------------------------------

def test_09_decision_relevant_active_probing_shortlist_and_indistinguishable_fallback() -> None:
    """
    Verifies P1-4c decision-relevant active probing:
      1. Calibrated abs+rel fit tolerance (`inc + 0.03 + 0.35 * inc`, NOT pure 1.5x).
      2. Deterministic species-balanced shortlist of 12 actions across an 8-species (`16`-action) menu.
      3. Positive discrimination (`S0 -> S1` vs `S0 -> S2`) commits `disputed_dependency`,
         `target_observable`, `time_window`, `incumbent_pred`, `challenger_pred` and logs
         `prospective_prediction_error` + `structural_decision_changed_after_refit`.
      4. Negative control (two distinct declarations `declared_modifiers=[]` vs `declared_modifiers=["S0"]`
         with identical kinetic rates across all 16 actions) triggers `active_probe_status == "indistinguishable_fallback"`!
    """
    # 1. Near-zero calibrated abs+rel tolerance check (pure 1.5x would falsely reject 0.025 vs 0.005!)
    assert is_challenger_competitively_fitting(0.005, 0.025) is True
    assert is_challenger_competitively_fitting(0.005, 0.10) is False

    # 2. 8-species (`16`-action) menu -> species-balanced shortlist of 12 covering ALL 8 species!
    sp8 = [(f"S{i}", 1.0 + 0.2 * i, False) for i in range(8)]
    partial8 = _make_v21_scaffold_sbml(sp8)
    sedml = SedmlSpec(0.0, 0.0, 5.0, 35)
    sp_names = [s for s, _, _ in sp8]
    meds8 = {s: 1.0 for s in sp_names}

    rx_inc, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp_names, sp_names, [], meds8, set(),
    )
    rx_chal, _ = normalize_v21_reaction_spec(
        {
            "reactants": ["S0"],
            "products": ["S2"],
            "declared_modifiers": ["S3"],
            "kinetic_kind": "mass_action",
            "kinetic_terms": [("S0", 1), ("S3", 1)],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("S0", 1), ("S3", 1)]},
        },
        sp_names, sp_names, [], meds8, set(),
    )
    assert rx_inc is not None and rx_chal is not None
    rx_inc["rate"] = 0.45
    rx_chal["rate"] = 0.38
    truth8, _ = compile_v21_reactions_to_sbml(partial8, [rx_chal])

    broker = ExperimentBroker(truth8, partial8, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    assert len(broker.action_menu) == 16
    shortlist = build_species_balanced_action_shortlist(broker.action_menu, max_actions=12)
    assert len(shortlist) == 12
    assert {a["species"] for a in shortlist} == set(sp_names), "Shortlist of 12 across 8 species MUST cover all 8 species!"

    # 3. Positive active probe test
    d0 = compute_admitted_condition_digest(broker.observations)
    inc_xml, inc_pids = compile_v21_reactions_to_sbml(partial8, [rx_inc])
    chal_xml, chal_pids = compile_v21_reactions_to_sbml(partial8, [rx_chal])

    inc_ent = {
        "candidate_id": "C_inc",
        "valid": True,
        "admitted_condition_digest": d0,
        "rxns": [rx_inc],
        "emitted_support": [{"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"}],
        "xml": inc_xml,
        "xml_sha256": hashlib.sha256(inc_xml.encode("utf-8")).hexdigest(),
        "added_pids": inc_pids,
        "exec_key": make_v21_bundle_exec_key([rx_inc]),
        "exec_hash": v21_bundle_exec_hash([rx_inc]),
        "train_smape": 0.05,
        "score": 0.054,
    }
    chal_ent = {
        "candidate_id": "C_chal",
        "valid": True,
        "admitted_condition_digest": d0,
        "rxns": [rx_chal],
        "emitted_support": [{"reactants": ["S0"], "products": ["S2"], "declared_modifiers": ["S3"], "kinetic_kind": "mass_action"}],
        "xml": chal_xml,
        "xml_sha256": hashlib.sha256(chal_xml.encode("utf-8")).hexdigest(),
        "added_pids": chal_pids,
        "exec_key": make_v21_bundle_exec_key([rx_chal]),
        "exec_hash": v21_bundle_exec_hash([rx_chal]),
        "train_smape": 0.04,
        "score": 0.044,
    }

    act_pos, note_pos, ctx_pos = select_v21_incumbent_challenger_active_probe(
        broker, incumbent=inc_ent, candidates=[inc_ent, chal_ent], current_digest=d0
    )
    assert note_pos["active_probe_status"] == "discriminating_probe_selected"
    assert note_pos["separation_above_allowance"] is True
    assert note_pos["shortlist_size"] == 12
    for req_field in ("disputed_dependency", "target_observable", "time_window", "incumbent_pred", "challenger_pred"):
        assert req_field in note_pos and note_pos[req_field] is not None

    new_obs = broker.request_perturbation(act_pos["condition_id"], prospective_note=note_pos)
    d1 = compute_admitted_condition_digest(broker.observations)
    inc_d1_fit = fit_and_evaluate_v21_candidate_bundle(
        broker, [rx_inc], F_obs=sp_names, allowed_species=sp_names, boundary_species=[], sp_meds=meds8,
        existing_rpm=set(), current_digest=d1, arm="Hegel_v2_Full", candidate_id="C_inc", source_tag="refit",
    )
    chal_d1_fit = fit_and_evaluate_v21_candidate_bundle(
        broker, [rx_chal], F_obs=sp_names, allowed_species=sp_names, boundary_species=[], sp_meds=meds8,
        existing_rpm=set(), current_digest=d1, arm="Hegel_v2_Full", candidate_id="C_chal", source_tag="refit",
    )
    upd_pos = evaluate_v21_prospective_probe_after_refit(
        new_obs,
        note_pos,
        ctx_pos,
        pre_refit_incumbent_exec_hash=inc_ent["exec_hash"],
        post_refit_incumbent_exec_hash=chal_d1_fit["exec_hash"],
        post_refit_pair_entries=(inc_d1_fit, chal_d1_fit),
        arm="Hegel_v2_Full",
        current_digest=d1,
    )
    assert upd_pos["applicable"] is True
    assert upd_pos["probe_flipped_pair_decision"] is True
    assert upd_pos["structural_decision_changed_after_refit"] is True
    assert upd_pos["prospective_prediction_error"]["challenger_err"] < upd_pos["prospective_prediction_error"]["incumbent_err"]

    # 4. Negative control: observationally indistinguishable SBML declarations (`declared_modifiers=[]` vs `["S0"]`)
    rx_decl_b, _ = normalize_v21_reaction_spec(
        {
            "reactants": ["S0"],
            "products": ["S1"],
            "declared_modifiers": ["S0"],
            "modifiers": ["S0"],
            "kinetic_kind": "mass_action",
            "kinetic_terms": [("S0", 1)],
            "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [("S0", 1)]},
        },
        sp_names, sp_names, [], meds8, set(), exporter_policy="preserve",
    )
    assert rx_decl_b is not None
    rx_decl_b["rate"] = 0.45
    decl_b_xml, decl_b_pids = compile_v21_reactions_to_sbml(partial8, [rx_decl_b])
    inc_d1 = dict(inc_ent, admitted_condition_digest=d1)
    indist_ent = {
        **inc_d1,
        "candidate_id": "C_indist_decl",
        "rxns": [rx_decl_b],
        "xml": decl_b_xml,
        "xml_sha256": hashlib.sha256(decl_b_xml.encode("utf-8")).hexdigest(),
        "added_pids": decl_b_pids,
        "exec_key": make_v21_bundle_exec_key([rx_decl_b]),
        "exec_hash": v21_bundle_exec_hash([rx_decl_b]),
    }
    _, note_neg, ctx_neg = select_v21_incumbent_challenger_active_probe(
        broker,
        incumbent=inc_d1,
        candidates=[inc_d1, indist_ent],
        current_digest=d1,
        allow_indistinguishable_declarations_test=True,
    )
    assert note_neg["active_probe_status"] == "indistinguishable_fallback"
    assert note_neg["separation_above_allowance"] is False
    assert ctx_neg is None


# ---------------------------------------------------------------------------
# 10. Full Zero-Paid Synthetic Architectural-Leverage Suite (Criterion #2)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def synthetic_suite_and_episodes():
    """Capture the unmodified production episodes while the synthetic acceptance suite runs."""
    from hegel_v2_scigym import v21_six_arm_runner as runner
    from hegel_v2_scigym.llm_interface import ScriptedMockLLMClient

    production_episodes = {}
    run_episode = runner.run_v21_paid_six_arm_episode

    def observe_episode(arm, broker, client, **kwargs):
        assert isinstance(client, ScriptedMockLLMClient)
        assert client.effort == "medium"
        assert client.max_input_tokens == runner.V21_HARD_MAX_INPUT_TOKENS
        assert client.max_output_tokens == runner.V21_MAX_OUTPUT_TOKENS
        episode = run_episode(arm, broker, client, **kwargs)
        production_episodes[arm] = episode
        return episode

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(runner, "run_v21_paid_six_arm_episode", observe_episode)
        report = run_v21_synthetic_admission_suite(output_path=None)
    return report, production_episodes


def test_10_family1_production_witness_repair_and_ablation_margin(synthetic_suite_and_episodes) -> None:
    report, production_episodes = synthetic_suite_and_episodes
    assert report["architecture"] == "counterexample_driven_dialectical_synthesis_no_tplus"
    family1 = report["family_1"]
    assert set(production_episodes) == {"Hegel_v2_Full", "Hegel_v2_NoTminus"}
    for arm, episode in production_episodes.items():
        result = family1["episodes"][arm]
        assert result["lock_verified"] and result["prompt_caps_pass"]
        assert result["relabeled_locked_xml_sha256"] == episode["relabeled_locked_xml_sha256"]
        assert result["actual_slots"] == result["mock_slot_calls"] == 4
        assert result["live_cli_launches"] == 0
        budget = result["budget_receipt"]
        assert (budget["max_support_evals"], budget["max_compiled_structures"],
                budget["max_forward_sims"], budget["max_cpu_sec"]) == (4096, 128, 2048, 180.0)
    assert family1["f1_with_modifiers_dialectical"] == 1.0
    assert family1["f1_with_modifiers_ablation_notminus"] < 1.0
    assert family1["holdout_smape_improvement_over_notminus"] >= 0.10
    receipt = family1["witness_repair_receipt"]
    assert receipt in production_episodes["Hegel_v2_Full"]["diagnostics"]["witness_repair_receipts"]
    chain = receipt["lock_xml_lineage_chain"]
    assert receipt["child_xml_sha256"] in chain
    assert chain[-1] == production_episodes["Hegel_v2_Full"]["relabeled_locked_xml_sha256"]
    assert receipt["minimality_scope"] == "exact_all_proper_subsets"
    assert all(receipt[field] is True for field in (
        "parent_preserving_additive", "predeclared_parent_and_witness_bound",
        "is_minimal", "exhaustive_minimality_proven", "witness_repair_gate_qualified",
        "displaced_incumbent", "survived_lock", "lock_lineage_verified",
    ))
    assert family1["passed"] and report["all_passed"]


def test_10_family2_and_negative_synthetic_controls(synthetic_suite_and_episodes) -> None:
    report, _ = synthetic_suite_and_episodes
    assert report["family_2"]["passed"] is True
    assert report["family_2"]["holdout_smape_dialectical"] + 0.05 < report["family_2"]["holdout_smape_ablation_noactive"]

    family2 = report["family_2"]
    first, second = family2["active_probe_receipts"]
    assert first["condition_id"] == "Z_mod=0.5"
    assert first["realized"]["probe_flipped_pair_decision"] is True
    assert first["active_discrimination_qualified"] is True
    assert first["active_outcome_kind"] == "qualified_challenger_flip"
    prediction = first["realized"]["prospective_prediction_error"]
    assert first["tournament_winner_exec_hash"] == prediction["post_refit_challenger_exec_hash"]
    assert first["tournament_winner_exec_hash"] == second["pre_probe_incumbent_exec_hash"] == family2["locked_exec_hash"]
    by_hash = {c["exec_hash"]: c for c in family2["baseline_native_discoveries"]}
    inc = by_hash[prediction["contested_incumbent_exec_hash"]]
    chal = by_hash[prediction["contested_challenger_exec_hash"]]
    for candidate in (inc, chal):
        assert candidate["source"].startswith("residual_focused_joint_pair_")
        assert candidate["hard_tminus_eligible"] is True
    assert is_challenger_competitively_fitting(inc["train_smape"], chal["train_smape"])
    assert first["committed_pair_exec_hashes"] == [inc["exec_hash"], chal["exec_hash"]]
    assert inc["exec_hash"] == family2["noactive_locked_exec_hash"]
    assert inc["support"] != chal["support"]
    assert family2["dialectical_lock_verified_ok"] and family2["noactive_lock_verified_ok"]
    assert family2["f1_with_modifiers_dialectical"] > family2["f1_with_modifiers_ablation_noactive"]

    neg1 = report["neg_control_incumbent_correct"]
    assert neg1["passed"] is True
    assert neg1["challenger_displaced_incumbent"] is False

    neg2 = report["neg_control_indistinguishable"]
    assert neg2["passed"] is True
    assert neg2["active_probe_status"] == "indistinguishable_fallback"
    mixed = neg2["subcase_mixed_corner_1p70_boundary"]
    assert mixed["passed"] and mixed["contested_challenger_id"] == "CD_chal"
    assert mixed["complete_ensemble_actions"] > 0
    assert mixed["incumbent_ensemble_size"] == mixed["challenger_ensemble_size"] == 5
    assert mixed["baseline_incumbent_smape"] > 0
    assert abs(mixed["baseline_incumbent_smape"] - mixed["baseline_challenger_smape"]) < 0.03
    assert is_challenger_competitively_fitting(mixed["baseline_incumbent_smape"], mixed["baseline_challenger_smape"])


def test_family2_baseline_discovery_requires_runtime_native_screen(monkeypatch) -> None:
    from hegel_v2_scigym import v21_six_arm_runner as runner, v21_synthetic_admission as synth

    fix = synth.get_synthetic_family2_fixtures()
    broker = ExperimentBroker(fix["truth_xml"], fix["partial_xml"], fix["sedml"])
    broker.get_baseline()
    monkeypatch.setattr(runner, "_build_v21_residual_focused_joint_native_seeds", lambda *a, **kw: [])
    archive, incumbent = synth._discover_family2_baseline_archive(broker)
    assert [e["candidate_id"] for e in archive.get_current_candidates()] == [incumbent["candidate_id"]]
    assert incumbent["rxns"] == []


def test_family2_denied_tournament_replacement_cannot_earn_flip(monkeypatch) -> None:
    from hegel_v2_scigym import v21_synthetic_admission as synth

    # Leave the real pair scorer intact but withhold replacement in the global
    # tournament when a prediction is applicable. A pre-supplied winning hash
    # would incorrectly give the first probe credit here.
    tournament = synth.evaluate_challenger_earns_replacement
    def keep_incumbent_on_contest(inc, chal, **kwargs):
        if kwargs.get("prospective_probe_check"):
            return {"challenger_displaced_incumbent": False}
        return tournament(inc, chal, **kwargs)

    monkeypatch.setattr(synth, "evaluate_challenger_earns_replacement", keep_incumbent_on_contest)
    result = synth.run_synthetic_family2_active_crucial_experiment()
    first = result["active_probe_receipts"][0]
    assert first["condition_id"] == "Z_mod=0.5"
    assert first["realized"]["applicable"] is True
    assert first["tournament_winner_exec_hash"] == first["pre_probe_incumbent_exec_hash"]
    assert not first["realized"]["probe_flipped_pair_decision"]
    assert not result["passed"]


def test_incumbent_residual_is_zero_on_unequal_species_scales() -> None:
    from hegel_v2_scigym import v21_six_arm_runner as runner
    from hegel_v2_scigym.v21_compiler import build_v21_weak_integral_and_deriv_targets
    from hegel_v2_scigym.v21_synthetic_admission import _build_synthetic_sbml_l3v1

    # The retained source and a missing constant conversion give A'=-1, B'=10.
    species = [("A", 10.0, False), ("B", 1.0, False)]
    source = ("src", [], [("B", 1)], [], "9", False)
    conversion = ("conv", [("A", 1)], [("B", 1)], [], "1", False)
    partial = _build_synthetic_sbml_l3v1("two_species", "v", 1.0, species, [], [source])
    truth = _build_synthetic_sbml_l3v1("two_species", "v", 1.0, species, [], [source, conversion])
    broker = ExperimentBroker(truth, partial, SedmlSpec(0.0, 0.0, 2.0, 40))
    broker.get_baseline()
    pack = build_v21_weak_integral_and_deriv_targets(partial, ["A", "B"], [], broker.observations)
    assert pack["sp_scales_d"][1] > 9 * pack["sp_scales_d"][0]
    incumbent = {"reactants": [("A", 1)], "products": [("B", 1)],
                 "kinetic_spec": {"kind": "mass_action", "kinetic_terms": []}}
    physical, joint = runner._residual_after_incumbent_fit(pack, [incumbent])
    np.testing.assert_allclose(physical, 0.0, atol=1e-9)
    np.testing.assert_allclose(joint, 0.0, atol=1e-9)
    assert runner._build_v21_residual_focused_joint_native_seeds(
        broker, F_obs=["A", "B"], allowed_species=["A", "B"], boundary_species=[],
        sp_meds={"A": 9.0, "B": 11.0}, existing_rpm=set(),
        incumbent_entry={"rxns": [incumbent]}, screen_pack={"tpack": pack},
    ) == []


# ---------------------------------------------------------------------------
# 11. Frozen Whole-Family `10B / Final-15` Split & Fresh Panel Commitment
# ---------------------------------------------------------------------------

def test_11_frozen_whole_family_10b_final15_split_and_fresh_panel_commitment() -> None:
    """
    Verifies `03_web_diagnosis.md` Q3 Criterion #3 split & blind-seal invariants:
      - `0` Dev/Sealed bytes extracted on disk (`audit_source_only_inventory`).
      - `pilot_10a` (10) + `pilot_10b` (10) + `final_15` (15) = 35 Source models.
      - ZERO public family overlap across `pilot_10a`, `pilot_10b`, and `final_15`.
      - Deterministic outcome-independent SHA-256 commitment and distinct v2.1 hidden-panel secret commitment.
    """
    inv = audit_source_only_inventory(verify_sha256=True)
    assert inv["dev_and_sealed_zero_bytes_on_disk"] is True
    assert inv["exact_source_inventory_match"] is True
    assert inv["source_count"] == 35

    instances = iter_source_instances()
    s1 = build_frozen_pilot_split_v1(instances)
    v21_a = build_frozen_v21_source_split(instances)
    v21_b = build_frozen_v21_source_split(instances)

    sha_a = v21_a.get("split_sha256") or v21_a.get("assignment_sha256")
    sha_b = v21_b.get("split_sha256") or v21_b.get("assignment_sha256")
    assert isinstance(sha_a, str) and len(sha_a) == 64 and sha_a == sha_b

    p10a = sorted(v21_a.get("pilot_10a") or v21_a.get("pilot_10"))
    p10b = sorted(v21_a["pilot_10b"])
    f15 = sorted(v21_a["final_15"])
    assert p10a == sorted(s1["pilot_10"])
    assert len(p10a) == 10 and len(p10b) == 10 and len(f15) == 15
    assert len(set(p10a) | set(p10b) | set(f15)) == 35

    m2f = v21_a["model_to_family"]
    fam_a = {m2f[m] for m in p10a}
    fam_b = {m2f[m] for m in p10b}
    fam_15 = {m2f[m] for m in f15}
    assert len(fam_a & fam_b) == 0
    assert len(fam_a & fam_15) == 0
    assert len(fam_b & fam_15) == 0

    if _host_tempdir_is_writable():
        with tempfile.TemporaryDirectory(prefix="hegel_v21_panels_") as td:
            m_path = Path(td) / "v21_manifest.json"
            pack = build_v21_frozen_eval_panels(instances, v21_a, manifest_path=m_path)
            manifest = pack.get("manifest", pack)
            assert len(str(manifest["manifest_sha256"])) == 64
            assert len(str(manifest["secret_commitment_sha256"])) == 64


# ---------------------------------------------------------------------------
# 12. Full 6-Arm Mock Parity, Spend Gate & Gate Evaluator Smoke Test
# ---------------------------------------------------------------------------

def _test_probe_commitment(ctx, condition_id):
    note = {
        "active_probe_status": "discriminating_probe_selected",
        "action": condition_id,
        "pre_probe_condition_digest": ctx["incumbent"]["admitted_condition_digest"],
        "target_observable": ctx["target_observable"],
        "target_window": ctx["time_window"], "time_window": ctx["time_window"],
        "implicated_pair_exec_hashes": [ctx[r]["exec_hash"] for r in ("incumbent", "challenger")],
        "separation_above_allowance": True,
        "predicted_sep": 0.2, "predicted_separation": 0.2, "allowance": 0.01,
        "disputed_dependency": {"observable": ctx["target_observable"]},
    }
    for role, sim in zip(("incumbent", "challenger"), ctx["nominal_sims"]):
        key = ctx[role]["exec_hash"]
        note[f"{role}_exec_key"] = key
        trace = np.asarray(sim["conc"][ctx["target_observable"]], dtype=np.float64)
        note[f"{role}_pred"] = {"exec_hash": key, "target_observable": ctx["target_observable"],
                                "predicted_trace_sha256": hashlib.sha256(np.round(trace, 10).tobytes()).hexdigest()}
    return note


def _test_active_receipt(favored="challenger", *, winner=None, failed_refits=False):
    # The target-window winner loses on Y and the remainder of X's trajectory.
    grid = np.arange(4, dtype=float)
    obs = {"condition_id": "P1", "time": grid, "floating_species": ["X", "Y"],
           "conc": {"X": np.ones(4), "Y": np.ones(4)}}
    hits_window = {"time": grid, "conc": {"X": np.array([1., 1., 10., 10.]), "Y": np.full(4, 10.)}}
    misses_window = {"time": grid, "conc": {"X": np.array([2., 2., 1., 1.]), "Y": np.ones(4)}}
    sims = (misses_window, hits_window) if favored == "challenger" else (hits_window, misses_window)
    if favored == "tie":
        sims = (hits_window, hits_window)
    entries = [{"exec_hash": role, "exec_key": (role,), "candidate_id": role,
                "admitted_condition_digest": "baseline"} for role in ("incumbent", "challenger")]
    ctx = {"incumbent": entries[0], "challenger": entries[1], "nominal_sims": sims,
           "target_observable": "X", "time_window": [0., 1.]}
    note = _test_probe_commitment(ctx, "P1")
    refits = tuple(dict(e, valid=not failed_refits, exec_hash=None if failed_refits else e["exec_hash"] + "-refit",
                        admitted_condition_digest="after-P1", hard_tminus={"eligible": True},
                        train_smape=smape, num_reactions=1, num_modifiers_total=0)
                   for e, smape in zip(entries, (.11, .08)))
    update = evaluate_v21_prospective_probe_after_refit(
        obs, note, ctx, pre_refit_incumbent_exec_hash="incumbent",
        post_refit_incumbent_exec_hash=winner or (favored + "-refit"), post_refit_pair_entries=refits,
        current_digest="after-P1",
    )
    return {"active_probe_status": note["active_probe_status"], "condition_id": "P1",
            "prospective": note, "realized_update": update,
            "post_probe_winner_exec_key": winner or (favored + "-refit"),
            "active_outcome_kind": update["active_outcome_kind"],
            "active_discrimination_qualified": update["active_discrimination_qualified"]}


def _passing_v21_gate_inputs(n_models=10, *, active_favored="challenger"):
    edit, edit_sha = _prefit_edit_commitment([{
        "reactants": ["S0"], "products": ["S1"], "kinetic_spec": {"kind": "mass_action", "kinetic_terms": [["S0", 1]]}
    }])
    mids_10b = [f"M_{i:02d}" for i in range(n_models)]
    fake_records = []
    for idx, mid in enumerate(mids_10b):
        arms_d: dict[str, Any] = {}
        for comp in REQUIRED_V21_COMPARATORS:
            arms_d[comp] = {
                "score": {"locked": True, "valid_scaffold": True, "baseline_runnable": True, "execution_ok": True, "official_f1_with_modifiers": 0.20, "official_hidden_smape": 0.25},
                "diagnostics": {"auto_scaffold_fallback": False},
            }
        act_rec = _test_active_receipt(active_favored) if idx < 5 else None
        arms_d["Hegel_v2_Full"] = {
            "relabeled_locked_xml_sha256": "2" * 64,
            "locked_xml_sha256": "2" * 64,
            "score": {"locked": True, "valid_scaffold": True, "baseline_runnable": True, "execution_ok": True, "official_f1_with_modifiers": 0.32, "official_hidden_smape": 0.14},
            "probe_log": [
                {
                    "slot": 1,
                    "condition_id": act_rec["condition_id"],
                    "status": "ok",
                    "prospective": act_rec["prospective"],
                    "realized_update": act_rec["realized_update"],
                    "post_probe_winner_exec_key": act_rec["post_probe_winner_exec_key"],
                    "current_condition_digest": act_rec["realized_update"]["current_condition_digest"],
                }
            ] if act_rec is not None else [],
            "diagnostics": {
                "auto_scaffold_fallback": False,
                "incumbent_displacement_log": [
                    {
                        "digest": act_rec["realized_update"]["current_condition_digest"],
                        "phase": "post_probe_tournament",
                        "condition_id": act_rec["condition_id"],
                        "old_incumbent_exec_hash": "incumbent-refit",
                        "new_incumbent_exec_hash": act_rec["post_probe_winner_exec_key"],
                        "reason": "earned_current_condition_fit_improvement",
                    }
                ] if act_rec is not None and act_rec["active_outcome_kind"] == "qualified_challenger_flip" else [],
                "witness_repair_receipts": [
                    {
                        "predeclared_parent_and_witness_bound": True,
                        "predeclared_parent_cid": "C0", "parent_candidate_id": "C0",
                        "predeclared_witness_id": "causal|probe|S0->S1",
                        "parent_preserving_additive": True, "added_reaction_count": 1,
                        "witness_repair_gate_qualified": True,
                        "parent_exec_hash": "p_hash",
                        "child_exec_hash": "c_hash",
                        "parent_xml_sha256": "1" * 64,
                        "child_xml_sha256": "2" * 64,
                        "named_witness": {"witness_type": "missing_causal_path", "witness_key": "causal|probe|S0->S1"},
                        "proposed_edit_before_fit": edit,
                        "proposed_edit_prefit_sha256": edit_sha,
                        "specific_constraint_resolved_post_refit": True,
                        "is_minimal": True,
                        "exhaustive_minimality_proven": True,
                        "minimality_scope": "exact_all_proper_subsets",
                        "minimality_inconclusive": False,
                        "nontrivial_on_nonempty_parent": True,
                        "proper_subedits_tested": 1,
                        "displaced_incumbent": True,
                        "survived_lock": True,
                        "lock_lineage_verified": True,
                        "locked_winner_xml_sha256": "2" * 64,
                        "lock_xml_lineage_chain": ["2" * 64],
                    }
                ] if idx < 7 else [],
                "active_probe_receipts": [act_rec] if act_rec is not None else [],
            },
            "modifier_mismatch_audit": {"num_missing_truth_rpm": 2, "exact_match": 1, "details": []},
        }
        fake_records.append({"model_id": mid, "family_id": f"fam_{idx // 2}", "arms": arms_d})

    int_ok = {
        "truth_false_vetoes": 0,
        "uncharged_calls": 0,
        "identifier_leak_count": 0,
        "stale_finalist_count": 0,
        "mid_object_truncation_count": 0,
        "deferred_scoring_enforced": True,
        "distinct_secret_commitment": True,
        "account_enforced": PINNED_CODEX_ACCOUNT,
        "launch_ledger_reconciled": True,
        "effort": "medium",
        "hidden_score_feedback_before_lock": False,
        "cross_arm_state_leakage": False,
        "post_result_substitutions": 0,
        **dict.fromkeys(V21_PANEL_CHECK_FIELDS, True),
    }
    return fake_records, mids_10b, int_ok


@pytest.mark.parametrize("changed_identity", [{}, {"slot": 9}, {"condition_id": "other-probe"}],
                         ids=["matching-purchase", "different-slot", "different-condition"])
def test_pipe_probe_sync_after_fallback_reconciles_first_active_purchase(changed_identity):
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records[:5]:
        full = record["arms"]["Hegel_v2_Full"]
        first, = full["probe_log"]
        parent_fields = ("slot", "condition_id", "prospective", "status")
        parent_first = {key: first[key] for key in parent_fields}
        fallback_note = {"active_probe_status": "indistinguishable_fallback"}
        parent_second = {"slot": 2, "condition_id": "P2", "prospective": fallback_note, "status": "ok"}
        observations = [{"condition_id": row["condition_id"]} for row in (parent_first, parent_second)]
        conn = Mock()
        conn.recv.side_effect = [
            {"ok": True, "obs": observations[i - 1], "observations": observations[:i],
             "jitter_by_cid": {}, "perts_used": i, "probe_log": deepcopy([parent_first, parent_second][:i])}
            for i in (1, 2)
        ]
        client = PipeOracleBrokerClient(conn, partial_xml="", sedml=SedmlSpec(0., 0., 1., 4),
                                        action_menu=[], budget=NumericalBudget())
        client.request_perturbation(first["condition_id"], first["prospective"])
        client.probe_log[0].update(deepcopy(first))
        # Only the three worker outcome fields may survive a parent refresh on the same purchase.
        client.probe_log[0].update(status="worker-copy", prospective={}, **changed_identity)
        obs = client.request_perturbation("P2", fallback_note)
        assert client.probe_log == [parent_first if changed_identity else first, parent_second]

        winner = first["post_probe_winner_exec_key"]
        fallback = evaluate_v21_prospective_probe_after_refit(
            obs, fallback_note, None, pre_refit_incumbent_exec_hash=winner,
            post_refit_incumbent_exec_hash=winner, current_digest="after-P2",
        )
        client.probe_log[1].update(realized_update=fallback, post_probe_winner_exec_key=winner,
                                   current_condition_digest=fallback["current_condition_digest"])
        full["probe_log"] = client.probe_log
        full["diagnostics"]["active_probe_receipts"].append({
            "slot": 1, "condition_id": "P2", "prospective": fallback_note, "realized_update": fallback,
            "active_probe_status": fallback_note["active_probe_status"], "post_probe_winner_exec_key": winner,
            "active_discrimination_qualified": False, "active_outcome_kind": fallback["active_outcome_kind"],
        })
    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert report["p2_reporting_diagnostics"]["active_probe_breakdown_full"]["fallbacks"] == 5
    assert report["gates"]["mechanism_receipts"]["qualified_active_models"] == ([] if changed_identity else mids[:5])
    assert report["verdict"] == ("HOLD_CLOSE_V21_AT_PILOT10B" if changed_identity else "GO_FINAL_15_360_CALLS")


def test_pipe_probe_episode_returns_both_worker_annotated_rows():
    from hegel_v2_scigym.v21_synthetic_admission import get_synthetic_family2_fixtures

    fixture = get_synthetic_family2_fixtures()
    parent = ExperimentBroker(fixture["truth_xml"], fixture["partial_xml"], fixture["sedml"])
    conn = Mock()

    def receive_parent_reply():
        op, *args = conn.send.call_args.args[0]
        if op == "lock_submission":
            return {"ok": True, "receipt": parent.lock_submission(args[0])}
        if op == "get_baseline":
            obs = parent.get_baseline()
        else:
            assert op == "request_perturbation"
            obs = parent.request_perturbation(*args)
        return deepcopy({"ok": True, "obs": obs, "observations": parent.observations,
                         "perts_used": parent.budget.perts_used, "jitter_by_cid": parent.jitter_by_cid,
                         "probe_log": parent.probe_log})

    conn.recv.side_effect = receive_parent_reply
    worker = PipeOracleBrokerClient(conn, partial_xml=parent.partial_xml, sedml=parent.sedml,
                                    action_menu=parent.action_menu, budget=NumericalBudget())
    llm = ScriptedMockLLMClient(_v21_deterministic_parity_responder, effort="medium",
                                max_input_tokens=V21_HARD_MAX_INPUT_TOKENS, max_output_tokens=2000)
    episode = run_v21_paid_six_arm_episode("Hegel_v2_Full", worker, llm)
    assert parent.locked and episode["live_cli_launches"] == 0 and episode["mock_slot_calls"] == 4
    receipts = episode["diagnostics"]["active_probe_receipts"]
    assert len(receipts) == len(episode["probe_log"]) == len(parent.probe_log) == 2
    for i, (row, receipt, purchase) in enumerate(zip(episode["probe_log"], receipts, parent.probe_log), 1):
        assert row["slot"] == i and row["status"] == "ok"
        assert row["condition_id"] == receipt["condition_id"] == purchase["condition_id"]
        assert row["prospective"] == receipt["prospective"] == purchase["prospective"]
        assert "realized_update" not in purchase
        assert row["realized_update"] == receipt["realized_update"]
        assert row["post_probe_winner_exec_key"] == receipt["post_probe_winner_exec_key"]
        assert row["current_condition_digest"] == receipt["realized_update"]["current_condition_digest"]


def test_12_full_six_arm_mock_parity_and_spend_gate_through_run_clock5_12_v21(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Verifies `run_clock5_12_v21.py` end-to-end:
      1. `--mode pilot10b_live` WITHOUT `authorize_pilot10b_spend=True` raises `PermissionError` immediately!
      2. `--mode pilot10b_live` WITH `authorize_pilot10b_spend=True` but wrong account raises `RuntimeError`!
      3. `evaluate_v21_pilot10b_gates` enforces all 6 gates + scaled `final_15` specs + stronger receipts.
      4. Full 6-arm + 6-control mock parity smoke test (`0` paid calls, `0` leaks, `0` stale finalists,
         `0` mid-object truncations, `< 7,000` input tokens, write-once lock, idempotent checkpoint reuse,
         deferred scoring).
    """
    # 1 & 2. Spend-gate & account-gate fail-closed checks
    with pytest.raises(PermissionError, match="authorize-pilot10b-spend"):
        run_v21_pipeline(mode="pilot10b_live", authorize_pilot10b_spend=False)

    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", "wrong_account")
    with pytest.raises(RuntimeError, match=PINNED_CODEX_ACCOUNT):
        run_v21_pipeline(mode="pilot10b_live", authorize_pilot10b_spend=True)
    monkeypatch.setenv("CODEX_ROUTER_ACCOUNT", PINNED_CODEX_ACCOUNT)

    # 3. Verify `evaluate_v21_pilot10b_gates` fail-closed behavior & scaled Final-15 spec presence
    fake_records, mids_10b, int_ok = _passing_v21_gate_inputs()
    g_pass = evaluate_v21_pilot10b_gates(fake_records, expected_model_ids=mids_10b, scope="pilot_10b", integrity_flags=int_ok)
    assert g_pass["all_gates_pass"] is True and g_pass["verdict"] == "GO_FINAL_15_360_CALLS"
    assert g_pass["frozen_final15_gate_spec"]["required_execution_per_arm"] == 14
    assert g_pass["frozen_final15_gate_spec"]["required_strict_wins_vs_twin"] == 9

    int_leak = dict(int_ok, identifier_leak_count=1)
    g_fail = evaluate_v21_pilot10b_gates(fake_records, expected_model_ids=mids_10b, scope="pilot_10b", integrity_flags=int_leak)
    assert g_fail["all_gates_pass"] is False and g_fail["verdict"] == "HOLD_CLOSE_V21_AT_PILOT10B"

    # 4. Out-of-process `run_v21_pipeline` 6-arm + 6-control mock parity smoke test
    if not _host_tempdir_is_writable():
        # Read-only audit mount fallback: validate HMAC-bound + SBML-validated v2.1 checkpoint rejection matrix via virtual Path
        v_txt = {"data": ""}
        v_p = Path("/virtual_ro_v21/ckpt.json")
        scaf_ro = _make_v21_scaffold_sbml([("S0", 2.0, False), ("S1", 0.5, False)])
        rx_ro, _ = normalize_v21_reaction_spec(
            {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
            ["S0", "S1"], ["S0", "S1"], [], {"S0": 1.0, "S1": 1.0}, set(),
        )
        assert rx_ro is not None
        rx_ro["rate"] = 0.4
        valid_xml_ro, _ = compile_v21_reactions_to_sbml(scaf_ro, [rx_ro])
        hmac_sec_ro = "ab" * 32
        orig_ex, orig_rd = Path.exists, Path.read_text
        with (
            patch.object(Path, "exists", lambda self: True if self == v_p else orig_ex(self)),
            patch.object(Path, "read_text", lambda self, *a, **kw: v_txt["data"] if self == v_p else orig_rd(self, *a, **kw)),
        ):
            ckpt_ro: dict[str, Any] = {
                "version": "v2.1",
                "status": "locked_complete",
                "mode": "zero_paid_admission",
                "model_id": "BIOMD0000000459",
                "episode_handle": "EPISODE_01",
                "arm": "Hegel_v2_Full",
                "effort": "medium",
                "release_manifest_sha256": "c" * 64,
                "executable_code_sha256": "e" * 64,
                "panel_manifest_sha256": "a" * 64,
                "expected_slots": 4,
                "actual_slots": 4,
                "total_cli_launches": 0,
                "live_cli_launches": 0,
                "mock_slot_calls": 4,
                "pred_xml": valid_xml_ro,
                "locked_xml_sha256": hashlib.sha256(valid_xml_ro.encode("utf-8")).hexdigest(),
                "relabeled_locked_xml_sha256": hashlib.sha256(valid_xml_ro.encode("utf-8")).hexdigest(),
                "abstained": False,
                "parent_lock_confirmed": True,
                "parent_predispatch_prompt_audits": 4,
                "parent_zero_identifier_leak_audit": {"passed": True, "leak_count": 0, "audited_prompts": 4},
                "llm_slot_logs": [
                    {
                        "slot": i,
                        "cli_launches": 0,
                        "live_cli_launches": 0,
                        "mock_slot_calls": 1,
                        "is_mock_backend": True,
                        "estimated_input_tokens": 2200,
                        "zero_mid_object_truncation": True,
                    }
                    for i in range(4)
                ],
                "diagnostics": {"stale_finalist_count": 0, "mid_object_truncation_count": 0},
            }
            ckpt_ro["parent_checkpoint_hmac_sha256"] = _compute_v21_checkpoint_hmac(ckpt_ro, hmac_sec_ro)
            v_txt["data"] = json.dumps(ckpt_ro)
            assert _load_valid_v21_checkpoint(
                v_p,
                expected_mode="zero_paid_admission",
                expected_model_id="BIOMD0000000459",
                expected_episode_handle="EPISODE_01",
                expected_arm="Hegel_v2_Full",
                expected_effort="medium",
                expected_manifest_sha256="a" * 64,
                expected_release_manifest_sha256="c" * 64,
                expected_executable_code_sha256="e" * 64,
                expected_partial_xml=scaf_ro,
                hmac_secret_hex=hmac_sec_ro,
                expected_slots=4,
            ) is not None
        return

    with tempfile.TemporaryDirectory(prefix="hegel_v21_smoke_") as td:
        tmp_dir = Path(td)
        ckpt_dir = tmp_dir / "ckpts"
        out_1 = tmp_dir / "v21_adm_1.json"
        s1 = run_v21_pipeline(
            mode="zero_paid_admission",
            workers=1,
            effort="medium",
            checkpoint_dir=ckpt_dir,
            output_json=out_1,
            max_models=1,
            skip_synthetic_in_smoke=True,
        )
        assert s1["paid_llm_calls_spent"] == 0
        assert s1["total_live_cli_launches"] == 0
        assert s1["total_mock_slot_calls"] == 6 * 4
        assert s1["uncharged_calls"] == 0
        assert s1["deferred_scoring_enforced"] is True
        assert s1["hygiene_verification"]["identifier_leak_count"] == 0
        assert s1["hygiene_verification"]["stale_finalist_count"] == 0
        assert s1["hygiene_verification"]["mid_object_truncation_count"] == 0
        assert s1["hygiene_verification"]["max_slot_estimated_input_tokens"] < V21_HARD_MAX_INPUT_TOKENS
        assert s1["hygiene_verification"]["truth_false_vetoes"] == 0

        rec1 = s1["records"][0]
        for arm in V21_PAID_SIX_ARMS:
            cell = rec1["arms"][arm]
            assert cell["reused_from_checkpoint"] is False
            assert cell["actual_slots"] == 4
            assert cell["total_cli_launches"] == 0
            assert cell["live_cli_launches"] == 0
            assert cell["mock_slot_calls"] == 4
            assert cell["parent_predispatch_prompt_audits"] == 4
            assert cell["parent_zero_identifier_leak_audit"]["passed"] is True
            assert cell["parent_zero_identifier_leak_audit"]["leak_count"] == 0

        # Second run MUST reuse bound disk checkpoints idempotently!
        out_2 = tmp_dir / "v21_adm_2.json"
        s2 = run_v21_pipeline(
            mode="zero_paid_admission",
            workers=1,
            effort="medium",
            checkpoint_dir=ckpt_dir,
            output_json=out_2,
            max_models=1,
            skip_synthetic_in_smoke=True,
        )
        rec2 = s2["records"][0]
        for arm in V21_PAID_SIX_ARMS:
            assert rec2["arms"][arm]["reused_from_checkpoint"] is True
            assert rec2["arms"][arm]["locked_xml_sha256"] == rec1["arms"][arm]["locked_xml_sha256"]



@pytest.mark.parametrize("scope,n,minimum", [("pilot_10b", 10, 9), ("final_15", 15, 14), ("pooled_25", 25, 23)])
@pytest.mark.parametrize("arm", V21_ALL_CONTROL_ARMS)
def test_execution_floor_for_every_zero_token_arm(scope, n, minimum, arm):
    records, mids, flags = _passing_v21_gate_inputs(n)
    for rec in records[minimum:]:
        rec["arms"][arm]["score"].update(execution_ok=False, official_f1_with_modifiers=0.0, official_hidden_smape=1.0)
    at_floor = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, scope=scope, integrity_flags=flags)
    assert at_floor["all_gates_pass"]
    records[minimum - 1]["arms"][arm]["score"].update(
        execution_ok=False, official_f1_with_modifiers=0.0, official_hidden_smape=1.0
    )
    below = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, scope=scope, integrity_flags=flags)
    assert below["gates"]["execution"]["by_arm"][arm]["executable_count"] == minimum - 1
    assert below["completeness_checks"]["missing_or_malformed_scores"] == {}
    assert below["gates"]["execution"]["pass"] is False and "HOLD" in below["verdict"]


@pytest.mark.parametrize("bad_score", [
    None, {}, [], {"execution_ok": True},
    {"execution_ok": True, "primary_f1_with_mod": 0.5, "primary_heldout_smape": 0.2},
    {"execution_ok": True, "f1_with_mod": 0.5, "hidden_smape": 0.2, "primary_heldout_smape": 0.5},
    {"execution_ok": True, "f1_with_mod": float("nan"), "hidden_smape": 0.5},
    {"execution_ok": True, "f1_with_mod": 0.5, "hidden_smape": float("inf")},
    {"execution_ok": True, "f1_with_mod": True, "hidden_smape": 0.5},
    {"execution_ok": True, "f1_with_mod": 0.5, "hidden_smape": "0.5"},
    {"execution_ok": 1, "f1_with_mod": 0.5, "hidden_smape": 0.5},
    {"f1_with_mod": 0.5, "hidden_smape": 0.5},
    {"execution_ok": False, "f1_with_mod": 0.5, "hidden_smape": 1.0},
    {"execution_ok": True, "f1_with_mod": 0.5, "official_f1_with_modifiers": 0.1, "hidden_smape": 0.5},
])
@pytest.mark.parametrize("arm", ["Hegel_v2_Full", "Zero_Token_Full_Twin_v21_Hard"])
def test_missing_or_malformed_scores_hold(bad_score, arm):
    records, mids, flags = _passing_v21_gate_inputs()
    cell = records[0]["arms"][arm]
    if bad_score is None:
        del cell["score"]
    else:
        cell["score"] = bad_score
    result = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert result["completeness_checks"]["missing_or_malformed_scores"] == {arm: [mids[0]]}
    assert result["gates"]["execution"]["pass"] is False
    assert result["gates"]["integrity"]["pass"] is False and "HOLD" in result["verdict"]


@pytest.mark.parametrize("field", [*V21_PANEL_CHECK_FIELDS, "launch_ledger_reconciled"])
@pytest.mark.parametrize("value", [None, False, 1])
def test_gate_requires_individual_affirmative_integrity_receipts(field, value):
    records, mids, flags = _passing_v21_gate_inputs()
    if value is None:
        del flags[field]
    else:
        flags[field] = value
    result = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert result["gates"]["integrity"]["pass"] is False and "HOLD" in result["verdict"]
    if field in V21_PANEL_CHECK_FIELDS:
        panel = {k: flags[k] for k in V21_PANEL_CHECK_FIELDS if k in flags}
        panel.update(manifest_sha256="m", secret_commitment_sha256="s", distinct_from_prior_commitments=True)
        built = build_v21_frozen_release_manifest_payload(
            v21_split={"model_to_family": {}, "pilot_10b": [], "final_15": []},
            v21_panel_manifest=panel,
        )["v21_eval_panel_commitment"]
        assert built[field] is False and built["distinct_from_prior_commitments"] is False


def test_effort_is_frozen_before_launch_and_in_gate():
    with pytest.raises(ValueError, match="frozen effort"):
        run_v21_pipeline(mode="pilot10b_live", effort="high", authorize_pilot10b_spend=True)
    records, mids, flags = _passing_v21_gate_inputs()
    for effort in (None, "high"):
        flags["effort"] = effort
        result = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
        assert result["gates"]["integrity"]["pass"] is False and "HOLD" in result["verdict"]


def test_gate_reports_five_paired_leave_one_family_out_contrasts():
    records, mids, flags = _passing_v21_gate_inputs()
    twin = "Zero_Token_Full_Twin_v21_Hard"
    for r in records[:2]:
        r["arms"][twin]["score"]["official_f1_with_modifiers"] = 0.3
        r["arms"]["Flat_ReAct"]["score"]["official_hidden_smape"] = 0.2
    for r in records:
        sc = r["arms"]["Hegel_v2_Full"]["score"]
        sc["f1_with_mod"] = sc.pop("official_f1_with_modifiers")
        sc["hidden_smape"] = sc.pop("official_hidden_smape")
    result = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert result["all_gates_pass"]
    folds = result["leave_one_family_out_diagnostics"]
    assert set(folds) == {r["family_id"] for r in records}
    for family, fold in folds.items():
        assert fold["n_remaining_models"] == 8
        assert fold["mean_delta_f1_vs_hard_twin"] == pytest.approx(0.12 if family == "fam_0" else 0.095)
        assert fold["mean_delta_smape_vs_hard_twin"] == pytest.approx(0.11)
        assert fold["min_delta_smape"] == pytest.approx(0.11 if family == "fam_0" else 0.0975)
        if family != "fam_0":
            assert fold["worst_f1_comparator"] == twin and fold["worst_smape_comparator"] == "Flat_ReAct"


@pytest.mark.parametrize("arm", V21_PAID_SIX_ARMS)
def test_rendered_prompt_contract_has_no_inert_ablation_action(arm):
    for slot in range(4):
        prompt, _ = render_v21_schema_aware_prompt(
            arm=arm, slot=slot, episode_handle="EPISODE_01", current_digest="digest",
            scaffold_summary={"pure_reaction_species": ["S0"]}, observations=[], action_menu=[],
            budget_receipt={}, incumbent_entry=None, challenger_entries=[], challenger_notes={},
            archive_candidates=[], top_primitives=[], purchased_probe_outcomes=[], call_feedback_history=[],
        )
        assert "ablate_modifiers" not in prompt


@pytest.mark.parametrize("kind", V21_SUPPORTED_KINETIC_KINDS)
def test_lossless_runner_reaction_cards_and_prefit_commitments(kind):
    cards, hashes, exec_keys = [], [], []
    for exponent in (1, 2):
        terms = [["B", exponent]]
        if kind == "mass_action":
            fields = {"kinetic_terms": terms}
        elif kind == "reversible_mass_action":
            fields = {"fwd_terms": terms, "rev_terms": [["P", 2]]}
        elif kind == "mm":
            fields = {"num_terms": terms, "denom_var": "B"}
        elif kind in ("inhib_conv", "hill_mod_conv"):
            fields = {"base_terms": terms, "mod_var": "B"}
        else:
            fields = {"base_terms": terms, "var": "B"}
        raw = {
            "reactants": [["B", 2]], "products": ["P"], "declared_modifiers": ["B"],
            "kinetic_spec": {"kind": kind, "km_mult": 1.23456789, **fields},
            "shared_param_group": "coupled", "rate": 0.123456789123,
            "rate_rev": 0.321987654321,
        }
        args = (["B", "P"], ["P"], ["B"], {"B": 2.0}, set())
        rx, reason = normalize_v21_reaction_spec(raw, *args)
        assert rx is not None, reason
        card = serialize_v21_reaction_for_prompt(rx)
        rendered, digest = _prefit_edit_commitment([rx])
        assert rendered == [card]
        assert digest == hashlib.sha256(json.dumps(rendered, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        rebuilt, reason = normalize_v21_reaction_spec(json.loads(json.dumps(card)), *args)
        assert rebuilt == rx, reason
        assert make_v21_reaction_exec_key(rebuilt) == make_v21_reaction_exec_key(rx)
        cards.append(card)
        hashes.append(digest)
        exec_keys.append(make_v21_reaction_exec_key(rx))
    assert exec_keys[0] != exec_keys[1] and cards[0] != cards[1] and hashes[0] != hashes[1]


# ---------------------------------------------------------------------------
# 13. Frozen Non-Secret Release Manifest Commitment & Tamper Rejection
# ---------------------------------------------------------------------------

def test_13_frozen_release_manifest_commitment_zero_secret_and_tamper_rejection() -> None:
    """
    Verifies `hegel_v2_scigym/v21_frozen_release_manifest.json` commitment & fail-closed verification:
      1. Commits `frozen_v21_source_split` (`10A/10B/Final-15` + `split_sha256`),
         `v21_eval_panel_commitment` (`manifest_sha256` + `secret_commitment_sha256` ONLY — zero secrets/overrides),
         `v21_paid_six_arms` (`V21_PAID_SIX_ARMS`), `tplus_cross_model_transfer_enabled: False` (ZERO donor bank!),
         and exact frozen v2.1 thresholds/stopping rules (`0.03`, `0.35`, mixed-corner `2^k`, `NumericalBudget`, gate rules).
      2. Fails closed (`RuntimeError`) if any SHA-256 commitment is tampered with or if any secret/override/donor key is injected.
      3. Verifies against committed `V21_FROZEN_RELEASE_MANIFEST_PATH` on disk without mutating it.
    """
    instances = iter_source_instances()
    v21_split = build_frozen_v21_source_split(instances)

    if V21_FROZEN_RELEASE_MANIFEST_PATH.exists():
        disk_manifest = json.loads(V21_FROZEN_RELEASE_MANIFEST_PATH.read_text(encoding="utf-8"))
        panel_commit = disk_manifest["v21_eval_panel_commitment"]
    else:
        assert _host_tempdir_is_writable()
        with tempfile.TemporaryDirectory(prefix="hegel_v21_rel_m_") as td:
            pack = build_v21_frozen_eval_panels(instances, v21_split, manifest_path=Path(td) / "pm.json")
            panel_commit = pack.get("manifest", pack)
        disk_manifest = None

    expected = build_v21_frozen_release_manifest_payload(
        v21_split=v21_split,
        v21_panel_manifest=panel_commit,
    )
    assert len(expected["release_manifest_sha256"]) == 64
    assert expected["architecture"] == "counterexample_driven_dialectical_synthesis_no_tplus"
    assert expected["tplus_cross_model_transfer_enabled"] is False
    assert expected["v21_paid_six_arms"] == list(V21_PAID_SIX_ARMS)
    assert "frozen_v21_motif_bank" not in expected
    rules = expected["frozen_v21_thresholds_and_stopping_rules"]
    assert rules["frozen_effort"] == "medium"
    assert set(rules["execution_floor_arms"]) == set(V21_PAID_SIX_ARMS + V21_ALL_CONTROL_ARMS)
    assert rules["active_probing_and_challenger_rules"]["active_comparison_governing_metric"] == "target_window_observable_smape"
    assert rules["active_probing_and_challenger_rules"]["active_comparison_tie_tol"] == 1e-4
    assert rules["active_probing_and_challenger_rules"]["challenger_abs_tol"] == 0.03
    assert rules["active_probing_and_challenger_rules"]["challenger_rel_tol"] == 0.35
    assert rules["active_probing_and_challenger_rules"]["mixed_corner_full_2_pow_k_up_to"] == 4
    assert rules["residual_focused_joint_native_rules"]["residual_rms_rel_threshold"] == 0.10

    # Ensure ZERO raw secrets, hidden panel conditions, or T+ donor bank keys appear
    blob = json.dumps(expected, sort_keys=True)
    for forbidden_key in (
        '"secret_hex"',
        '"secret_salt"',
        '"overrides"',
        '"truth_xml"',
        '"donor_model_id"',
        '"recipient_family_bank_sha256"',
        '"frozen_v21_motif_bank"',
    ):
        assert forbidden_key not in blob

    if disk_manifest is not None:
        ver = verify_v21_frozen_release_manifest_or_raise(disk_manifest, expected)
        assert ver["verified"] is True
        assert ver["release_manifest_sha256"] == expected["release_manifest_sha256"]

    # Tampering with `split_sha256` or injecting `"secret_hex"` or `"frozen_v21_motif_bank"` MUST fail closed!
    tampered_sha = json.loads(blob)
    tampered_sha["frozen_v21_source_split"]["split_sha256"] = "0" * 64
    with pytest.raises(RuntimeError):
        verify_v21_frozen_release_manifest_or_raise(tampered_sha, expected)

    tampered_secret = json.loads(blob)
    tampered_secret["v21_eval_panel_commitment"]["secret_hex"] = "deadbeef"
    with pytest.raises(RuntimeError, match="Forbidden secret"):
        verify_v21_frozen_release_manifest_or_raise(tampered_secret, expected)

    tampered_donor = json.loads(blob)
    tampered_donor["frozen_v21_motif_bank"] = {"motifs": []}
    with pytest.raises(RuntimeError, match="Forbidden secret"):
        verify_v21_frozen_release_manifest_or_raise(tampered_donor, expected)

    if _host_tempdir_is_writable():
        with tempfile.TemporaryDirectory(prefix="hegel_v21_rel_missing_") as td:
            missing_p = Path(td) / "nonexistent_release_manifest.json"
            with pytest.raises(FileNotFoundError, match="Frozen v2.1 release manifest missing"):
                ensure_or_verify_v21_frozen_release_manifest(
                    v21_split=v21_split,
                    v21_panel_manifest=panel_commit,
                    manifest_path=missing_p,
                    require_existing=True,
                )


def test_executable_code_edit_invalidates_manifest_and_signed_checkpoint(monkeypatch):
    from hegel_v2_scigym import run_clock5_12_v21 as pipeline

    # Pure in-memory virtual package & checkpoint store (zero disk writes, read-only sandbox safe).
    class _VirtualFile:
        def __init__(self, name: str, store: dict[str, bytes]) -> None:
            self.name = name
            self._store = store

        def __lt__(self, other: "_VirtualFile") -> bool:
            return self.name < other.name

        def read_bytes(self) -> bytes:
            return self._store[self.name]

        def read_text(self, encoding: str = "utf-8") -> str:
            return self._store[self.name].decode(encoding)

        def exists(self) -> bool:
            return self.name in self._store

        def is_symlink(self) -> bool:
            return False

    class _VirtualDir:
        def __init__(self, store: dict[str, bytes]) -> None:
            self._store = store

        def glob(self, pattern: str):
            assert pattern == "*.py"
            return [
                _VirtualFile(k, self._store)
                for k in sorted(self._store)
                if "/" not in k and k.endswith(".py")
            ]

    class _VirtualScriptPath:
        def __init__(self, store: dict[str, bytes]) -> None:
            self._store = store

        def resolve(self) -> "_VirtualScriptPath":
            return self

        @property
        def parent(self) -> _VirtualDir:
            return _VirtualDir(self._store)

    vstore: dict[str, bytes] = {
        "runner.py": b"RATE = 1\n",
        "__init__.py": b"",
    }
    real_path_cls = pipeline.Path

    def _patched_path(arg: Any) -> Any:
        if str(arg) == "__virtual_pkg__/runner.py":
            return _VirtualScriptPath(vstore)
        return real_path_cls(arg)

    monkeypatch.setattr(pipeline, "__file__", "__virtual_pkg__/runner.py")
    monkeypatch.setattr(pipeline, "Path", _patched_path)
    manifest_inputs = {
        "v21_split": {"pilot_10a": [], "pilot_10b": [], "final_15": [], "model_to_family": {}},
        "v21_panel_manifest": {"manifest_sha256": "a" * 64, "secret_commitment_sha256": "b" * 64},
    }
    before = build_v21_frozen_release_manifest_payload(**manifest_inputs)
    vstore["tests/ignored.py"] = b"ignored"
    vstore["__pycache__/ignored.py"] = b"ignored"
    assert build_v21_frozen_release_manifest_payload(**manifest_inputs) == before

    vstore["runner.py"] = b"RATE = 2\n"
    after = build_v21_frozen_release_manifest_payload(**manifest_inputs)
    assert before["executable_code_sha256"] != after["executable_code_sha256"]
    assert before["release_manifest_sha256"] != after["release_manifest_sha256"]
    with pytest.raises(RuntimeError, match="executable_code_sha256"):
        verify_v21_frozen_release_manifest_or_raise(before, after)

    key = "12" * 32
    checkpoint = {
        "version": "v2.1", "status": "locked_complete", "parent_lock_confirmed": True,
        "mode": "zero_paid_admission", "model_id": "M", "episode_handle": "EPISODE_01",
        "arm": "Scaffold_Only_Shortcut", "effort": "medium", "panel_manifest_sha256": "a" * 64,
        "release_manifest_sha256": before["release_manifest_sha256"],
        "executable_code_sha256": before["executable_code_sha256"],
        "llm_slot_logs": [], "expected_slots": 0, "actual_slots": 0,
        "total_cli_launches": 0, "live_cli_launches": 0, "mock_slot_calls": 0,
        "abstained": True, "pred_xml": None, "locked_xml_sha256": None,
        "parent_zero_identifier_leak_audit": {"passed": True, "leak_count": 0},
    }
    checkpoint["parent_checkpoint_hmac_sha256"] = _compute_v21_checkpoint_hmac(checkpoint, key)
    vstore["checkpoint.json"] = json.dumps(checkpoint).encode("utf-8")
    vckpt = _VirtualFile("checkpoint.json", vstore)
    verify = {
        "expected_mode": checkpoint["mode"], "expected_model_id": "M",
        "expected_episode_handle": "EPISODE_01", "expected_arm": checkpoint["arm"],
        "expected_effort": "medium", "expected_manifest_sha256": checkpoint["panel_manifest_sha256"],
        "expected_release_manifest_sha256": before["release_manifest_sha256"],
        "expected_executable_code_sha256": before["executable_code_sha256"],
        "expected_partial_xml": _make_v21_scaffold_sbml([("A", 1.0, False)]),
        "expected_slots": 0, "hmac_secret_hex": key,
    }
    assert _load_valid_v21_checkpoint(vckpt, **verify) == checkpoint  # type: ignore[arg-type]
    verify["expected_executable_code_sha256"] = after["executable_code_sha256"]
    assert _load_valid_v21_checkpoint(vckpt, **verify) is None  # type: ignore[arg-type]
    verify["expected_release_manifest_sha256"] = after["release_manifest_sha256"]
    assert _load_valid_v21_checkpoint(vckpt, **verify) is None  # type: ignore[arg-type]


def test_parent_reservation_rejects_duplicate_before_launch_across_resume(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import io
    import threading
    from hegel_v2_scigym import llm_interface as llm_mod
    from hegel_v2_scigym.llm_interface import CodexCLIZl701465Client
    from hegel_v2_scigym.run_clock5_12_v21 import _parent_reserve_global_launch_slot

    # Pure in-memory file-like ledger + threading lock (read-only sandbox safe, tests real reserve_persistent_launch_slot).
    buf_lock = threading.Lock()
    ledger_state = {"text": ""}

    class _VirtualHandle:
        def __init__(self) -> None:
            self._sio = io.StringIO(ledger_state["text"])
            self._locked = False

        def __enter__(self) -> "_VirtualHandle":
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            if self._locked:
                ledger_state["text"] = self._sio.getvalue()
                buf_lock.release()
                self._locked = False

        def fileno(self) -> int:
            return id(self)

        def seek(self, offset: int, whence: int = 0) -> int:
            if offset == 0 and whence == 0:
                self._sio = io.StringIO(ledger_state["text"])
                return self._sio.seek(0)
            return self._sio.seek(offset, whence)

        def __iter__(self):
            return iter(self._sio)

        def write(self, data: str) -> int:
            return self._sio.write(data)

        def flush(self) -> None:
            ledger_state["text"] = self._sio.getvalue()

    handles: dict[int, _VirtualHandle] = {}

    class _VirtualParent:
        def mkdir(self, parents: bool = False, exist_ok: bool = False) -> None:
            return None

    class _VirtualLedgerPath:
        parent = _VirtualParent()

        def open(self, mode: str = "a+", encoding: str = "utf-8") -> _VirtualHandle:
            h = _VirtualHandle()
            handles[id(h)] = h
            return h

        def read_bytes(self) -> bytes:
            return ledger_state["text"].encode("utf-8")

        def read_text(self, encoding: str = "utf-8") -> str:
            return ledger_state["text"]

    def _fake_flock(fd: int, op: int) -> None:
        h = handles[fd]
        buf_lock.acquire()
        h._locked = True
        h._sio = io.StringIO(ledger_state["text"])

    monkeypatch.setattr(llm_mod.fcntl, "flock", _fake_flock)
    monkeypatch.setattr(llm_mod.os, "fsync", lambda _fd: None)

    ledger = _VirtualLedgerPath()
    kwargs = {
        "launch_ledger_path": ledger, "max_global_launches": 4,
        "episode_handle": "EPISODE_01", "arm": "Hegel_v2_Full",
        "slot": 0, "model": "mock", "effort": "medium",
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_parent_reserve_global_launch_slot, **kwargs) for _ in range(4)]
        receipts = [f.result() for f in futures]
    denied = {"admitted": False, "reason": "duplicate_slot_already_reserved", "count": 1}
    assert sum(r["admitted"] for r in receipts) == 1
    assert receipts.count(denied) == 3

    # The first worker died without a checkpoint. A new reservation only sees the durable ledger.
    first_row = ledger.read_bytes()
    assert _parent_reserve_global_launch_slot(**kwargs) == denied
    assert ledger.read_bytes() == first_row
    for changes in ({"slot": 1}, {"arm": "Direct_Trajectory"}, {"episode_handle": "EPISODE_02"}):
        assert _parent_reserve_global_launch_slot(**(kwargs | changes))["admitted"] is True
    assert _parent_reserve_global_launch_slot(**kwargs)["reason"] == "duplicate_slot_already_reserved"
    assert _parent_reserve_global_launch_slot(**(kwargs | {"slot": 2}))["reason"] == "global_launch_ceiling_reached"
    assert len(ledger.read_text().splitlines()) == 4

    client = CodexCLIZl701465Client()
    meta = {"episode_handle": "EPISODE_01", "arm": "Hegel_v2_Full", "slot": 0}
    assert client._reserve_global_launch_slot(meta) == (True, 1)
    assert client._reserve_global_launch_slot(dict(meta, slot="0")) == (False, 1)
    assert client._reserve_global_launch_slot(dict(meta, slot=1)) == (True, 2)


# ---------------------------------------------------------------------------
# 14. Codex Audit Regressions: P0-1 & P0-2 (Pre-Dispatch Leak RPC, Permuted Handles, Worker Hook)
# ---------------------------------------------------------------------------

def test_14_predispatch_zero_leak_rpc_permuted_handles_and_worker_audit_hook() -> None:
    """
    Verifies P0-1 & P0-2:
      1. `build_salted_episode_handle_map` permutes `EPISODE_01..EPISODE_N` via private HMAC-SHA256
         so `EPISODE_01` does NOT deterministically correspond to sorted `BIOMD` accession index 0.
      2. Pre-dispatch `verify_prompt_zero_leak` audits EVERY prompt strictly BEFORE `llm_client.call()`
         fires: if a leak is injected into prompt rendering, `llm_client.call()` is NEVER invoked (`calls == 0`)!
      3. Worker runtime audit path guard (`_check_worker_path_allowed_or_raise`) raises `PermissionError`
         on `truth.xml`, `00_private_oracle_secrets`, `scigym_source`, and `v21_frozen_release_manifest.json`.
    """
    sample_mids = [f"BIOMD0000000{450 + i:03d}" for i in range(10)]
    hmap = build_salted_episode_handle_map(sample_mids, mode="pilot10b_live", hmac_secret_hex="cd" * 32)
    assert set(hmap.keys()) == set(sample_mids)
    assert set(hmap.values()) == {f"EPISODE_{i + 1:02d}" for i in range(10)}
    ordered_by_handle = [mid for mid, _ in sorted(hmap.items(), key=lambda kv: kv[1])]
    assert ordered_by_handle != sorted(sample_mids)

    # Worker runtime path guard blocks truth.xml, secrets, corpus dirs, frozen manifests, AND parent launch ledger!
    for blocked in (
        "/workspace/workflow/00_private_oracle_secrets/v21_checkpoint_hmac_secret.json",
        "/workspace/data/scigym_source/BIOMD0000000459/truth.xml",
        "/workspace/data/scigym_dev/model_01.xml",
        "/workspace/hegel_v2_scigym/v21_frozen_release_manifest.json",
        "/workspace/workflow/04_execution/clock5_12_v21_pilot10b/pilot10b_live_global_cli_launch_ledger.jsonl",
    ):
        with pytest.raises(PermissionError, match="blocked"):
            _check_worker_path_allowed_or_raise(blocked, "open")
    # Normal temporary / library paths are allowed
    _check_worker_path_allowed_or_raise("/tmp/roadrunner_cache_01.tmp", "open")

    # P0-1 Pass 2: When `tempfile.mkdtemp` raises `OSError` (read-only `/tmp`), `_execute_v21_cell_over_pipe` MUST `os.chdir("/")`!
    import hegel_v2_scigym.run_clock5_12_v21 as r21_mod
    chdir_calls: list[str] = []
    with (
        patch.object(r21_mod.tempfile, "mkdtemp", side_effect=OSError("EROFS: Read-only file system")),
        patch.object(r21_mod.os, "chdir", side_effect=lambda p: chdir_calls.append(str(p))),
        patch.object(r21_mod.Path, "cwd", return_value=Path("/")),
        patch.object(r21_mod, "install_v21_worker_filesystem_audit_hook", lambda: None),
        patch.object(r21_mod, "_run_v21_worker_cell_with_broker", return_value={"done": True}),
    ):
        class _DummyConn:
            def send(self, _m: Any) -> None:
                pass
            def close(self) -> None:
                pass
        r21_mod._execute_v21_cell_over_pipe(
            {"arm": "Scaffold_Only_Shortcut", "partial_xml": "<sbml/>", "sedml": None, "action_menu": []},
            _DummyConn(),
        )
    assert chdir_calls == ["/"], f"Read-only /tmp worker MUST fallback to os.chdir('/'), got {chdir_calls}"

    # P0-2 Pass 2: `CodexCLIZl701465Client` with `launch_ledger_path=None` delegates slot reservation strictly to `reserve_slot_fn`!
    from hegel_v2_scigym.llm_interface import CodexCLIZl701465Client
    rpc_seen: list[dict[str, Any]] = []
    cli_rpc = CodexCLIZl701465Client(
        launch_ledger_path=None,
        max_global_launches=240,
        reserve_slot_fn=lambda meta: (rpc_seen.append(dict(meta)) or True, 17),
    )
    assert cli_rpc.launch_ledger_path is None
    allowed_r, cnt_r = cli_rpc._reserve_global_launch_slot({"episode_handle": "EPISODE_04", "arm": "Hegel_v2_Full", "slot": 2})
    assert allowed_r is True and cnt_r == 17
    assert len(rpc_seen) == 1 and rpc_seen[0]["episode_handle"] == "EPISODE_04" and rpc_seen[0]["slot"] == 2

    # Pre-dispatch leak gate blocks BEFORE `llm_client.call()` is ever invoked!
    partial_xml = _make_v21_scaffold_sbml(
        [("AlphaSecretSp", 2.5, False), ("BetaSecretSp", 0.5, False)],
        model_id="BIOMD0000009876",
        comp_id="CytosolSecretComp",
    )
    sedml = SedmlSpec(0.0, 0.0, 5.0, 30)
    rx_t, _ = normalize_v21_reaction_spec(
        {"reactants": ["AlphaSecretSp"], "products": ["BetaSecretSp"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["AlphaSecretSp", "BetaSecretSp"], ["AlphaSecretSp", "BetaSecretSp"], [],
        {"AlphaSecretSp": 1.0, "BetaSecretSp": 1.0}, set(),
    )
    assert rx_t is not None
    rx_t["rate"] = 0.4
    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rx_t])
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))

    call_counter = {"n": 0}

    def _counting_responder(p: str, meta: dict[str, Any]) -> dict[str, Any]:
        call_counter["n"] += 1
        return _v21_deterministic_parity_responder(p, meta)

    mock_client = ScriptedMockLLMClient(_counting_responder)

    import hegel_v2_scigym.v21_six_arm_runner as runner_mod
    orig_render = runner_mod.render_v21_schema_aware_prompt

    def _leaking_render(*args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
        p_str, p_tel = orig_render(*args, **kwargs)
        return p_str + "\nLEAKED_ID: AlphaSecretSp BIOMD0000009876", p_tel

    with patch.object(runner_mod, "render_v21_schema_aware_prompt", _leaking_render):
        with pytest.raises(RuntimeError, match="Identifier leak detected"):
            run_v21_paid_six_arm_episode("Hegel_v2_Full", broker, mock_client, episode_handle="EPISODE_07")
    assert call_counter["n"] == 0, "Pre-dispatch leak audit MUST block BEFORE llm_client.call() fires!"


# ---------------------------------------------------------------------------
# 15. Codex Audit Regression: P0-5 (Signed Flux Cone Refutes Wrong-Way Irreversible Fit in Hard T-)
# ---------------------------------------------------------------------------

def test_15_signed_flux_cone_refutes_wrong_way_irreversible_fit_in_hard_tminus() -> None:
    """
    Verifies P0-5 (Codex's exact counterexample):
      - True reversible `A <-> B` (`fwd=0.5*A, rev=0.4*B`), baseline `A(0)=8.0, B(0)=3.0` (`net A -> B`),
        purchased probe `A(0)=0.2, B(0)=3.0` (`net B -> A`, so `dA/dt > 0, dB/dt < 0`).
      - An irreversible 1-way `A -> B` candidate satisfies rank/conservation (`S = [[-1], [1]]`) and
        perturbation reachability (`A ~> B`), yet CANNOT produce `dA/dt > 0` under nonnegative flux `v >= 0`!
      - Both `fit_v21_reaction_bundle` AND `certify_v21_hard_tminus_on_broker` MUST mark
        `flux_cone_refuted = True`, `refuted = True`, `eligible = False`!
      - Meanwhile, the true `reversible_mass_action` `A <-> B` candidate passes with `eligible = True`!
    """
    partial_xml = _make_v21_scaffold_sbml([("A", 4.0, False), ("B", 4.5, False)])
    sedml = SedmlSpec(0.0, 0.0, 4.0, 40)
    sp_meds = {"A": 4.0, "B": 4.5}
    f_all = ["A", "B"]

    rx_rev, st_r = normalize_v21_reaction_spec(
        {"reactants": ["A"], "products": ["B"], "declared_modifiers": [], "kinetic_kind": "reversible_mass_action", "reversible": True},
        f_all, f_all, [], sp_meds, set(),
    )
    assert st_r == "ok" and rx_rev is not None
    rx_rev["rate"] = 0.5
    rx_rev["rate_rev"] = 0.4
    truth_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rx_rev])

    # Baseline `A=4.0, B=4.5` -> `0.5*4.0 - 0.4*4.5 = +0.2` (net `A -> B`);
    # Standard legal `0.5x` probe `A=2.0` -> `0.5*2.0 - 0.4*4.5 = -0.8` (reversing net flux to `B -> A`, `dA/dt > 0`!)
    broker = ExperimentBroker(truth_xml, partial_xml, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    low_a_actions = sorted(
        [a for a in broker.action_menu if a.get("species") == "A"],
        key=lambda a: float(a["overrides"].get("A", 999.0)),
    )
    assert low_a_actions and float(low_a_actions[0]["overrides"]["A"]) == 2.0
    broker.request_perturbation(str(low_a_actions[0]["condition_id"]))

    rx_one_way, st_1 = normalize_v21_reaction_spec(
        {"reactants": ["A"], "products": ["B"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    assert st_1 == "ok" and rx_one_way is not None
    rx_one_way["rate"] = 0.25
    one_way_xml, _ = compile_v21_reactions_to_sbml(partial_xml, [rx_one_way])

    ht_one_way = certify_v21_hard_tminus_on_broker(broker, one_way_xml)
    assert ht_one_way["flux_cone_refuted"] is True
    assert ht_one_way["refuted"] is True
    assert ht_one_way["eligible"] is False

    ht_rev = certify_v21_hard_tminus_on_broker(broker, truth_xml)
    assert ht_rev["flux_cone_refuted"] is False
    assert ht_rev["refuted"] is False
    assert ht_rev["eligible"] is True


# ---------------------------------------------------------------------------
# 16. Codex Audit Regression: P0-9 & P1-1 (Static_Indexed_Union Post-Fit Index Enforcement & Collision Map)
# ---------------------------------------------------------------------------

def test_16_static_indexed_union_rejects_post_fit_pruned_out_of_index_replay() -> None:
    """
    Verifies P0-9 & P1-1:
      1. P0-9 (Codex's exact counterexample): In `Static_Indexed_Union`, if `[S0 -> S1, S1 -> S2]` is
         frozen in `static_index_specs` before Probe 1 (WHILE single-reaction `[S0 -> S1]` is NOT in
         `static_index_specs`), and on `(baseline, probe_1)` refitting `[S0 -> S1, S1 -> S2]` drops
         zero-weight `S1 -> S2` to produce `[S0 -> S1]`, the post-fit `ent["exec_key"] in static_index_specs`
         gate MUST discard `[S0 -> S1]` so an out-of-index pruned structure NEVER enters the archive
         or wins lock!
      2. P1-1 (Codex's exact collision sequence): When old candidate `C0` (`K_A`) refits onto `C1`'s old
         support `K_B`, old `C1` (`K_B`) fails refit (`None`), and a new proposal re-submits `K_B`,
         `archive.rebuild_exec_key_index()` maintains an exact 1-to-1 bijection
         `len(archive.active_by_cid) == len(archive.exec_key_to_cid)` with ZERO orphaned CIDs!
    """
    # Part A: P1-1 collision sequence on `V21CurrentConditionArchive`
    scaf = _make_v21_scaffold_sbml([("S0", 4.0, False), ("S1", 0.0, False), ("S2", 0.0, False)])
    sp_meds = {"S0": 2.0, "S1": 1.0, "S2": 1.0}
    f_all = ["S0", "S1", "S2"]
    rx1, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    rx2, _ = normalize_v21_reaction_spec(
        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    assert rx1 is not None and rx2 is not None
    rx1["rate"] = 0.5
    rx2["rate"] = 0.2
    xml_ab, pids_ab = compile_v21_reactions_to_sbml(scaf, [rx1, rx2])
    xml_b, pids_b = compile_v21_reactions_to_sbml(scaf, [rx1])
    k_a = make_v21_bundle_exec_key([rx1, rx2])
    k_b = make_v21_bundle_exec_key([rx1])

    arch = V21CurrentConditionArchive("d0")
    ent_a = {
        "candidate_id": arch.next_cid(), "valid": True, "source_tag": "a", "admitted_condition_digest": "d0",
        "rxns": [rx1, rx2], "xml": xml_ab, "xml_sha256": "1" * 64, "added_pids": pids_ab,
        "exec_key": k_a, "exec_hash": v21_bundle_exec_hash([rx1, rx2]), "train_smape": 0.05, "score": 0.058,
    }
    ent_b = {
        "candidate_id": arch.next_cid(), "valid": True, "source_tag": "b", "admitted_condition_digest": "d0",
        "rxns": [rx1], "xml": xml_b, "xml_sha256": "2" * 64, "added_pids": pids_b,
        "exec_key": k_b, "exec_hash": v21_bundle_exec_hash([rx1]), "train_smape": 0.04, "score": 0.044,
    }
    reg_a = arch.register(ent_a)
    reg_b = arch.register(ent_b)
    arch.snapshot_for_refit_and_advance_digest("d1")

    # `reg_a` refits and drops `rx2` -> lands on `k_b` with score `0.06`; `reg_b` fails refit (`None`);
    # then a fresh proposal re-submits `k_b` with better score `0.03`!
    refit_a_onto_kb = dict(ent_b, candidate_id=reg_a["candidate_id"], admitted_condition_digest="d1", score=0.06, train_smape=0.056)
    arch.register_refitted_candidate(reg_a, refit_a_onto_kb)
    arch.register_refitted_candidate(reg_b, None)
    arch.rebuild_exec_key_index()
    assert len(arch.active_by_cid) == len(arch.exec_key_to_cid) == 1

    better_kb = dict(ent_b, candidate_id=arch.next_cid(), admitted_condition_digest="d1", score=0.03, train_smape=0.026)
    arch.register(better_kb)
    arch.rebuild_exec_key_index()
    assert len(arch.active_by_cid) == len(arch.exec_key_to_cid) == 1
    only_cid = next(iter(arch.active_by_cid.keys()))
    assert arch.exec_key_to_cid[k_b] == only_cid
    assert float(arch.active_by_cid[only_cid]["score"]) == 0.03

    # Part B: P0-9 `Static_Indexed_Union` post-fit frozen-index check
    # Truth moves `S0 -> S1` (0.5) and `S0 -> S2` (0.2), so `[S0 -> S2]` gets positive rate on baseline!
    rx_02, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    assert rx_02 is not None
    rx_02["rate"] = 0.2
    truth_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx1, rx_02])
    sedml = SedmlSpec(0.0, 0.0, 4.0, 35)
    broker = ExperimentBroker(truth_xml, scaf, sedml, budget=NumericalBudget(max_perts=2))

    # Force Slot 0 to ONLY construct `[S0 -> S2]` (so `[S0 -> S1]` is NEVER in `static_index_specs`!)
    # and in Slots 1..3 attempt to smuggle `[S0 -> S1]`; any out-of-index structure is blocked!
    def _static_probe_responder(p: str, meta: dict[str, Any]) -> dict[str, Any]:
        slot_i = int(meta.get("slot", 0))
        if slot_i == 0:
            return {
                "candidate_bundles": [
                    {
                        "label": "only_s0_to_s2",
                        "reactions": [{"reactants": ["S0"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"}],
                    }
                ],
                "ablate_modifiers": [],
            }
        if slot_i in (1, 2):
            return {
                "candidate_bundles": [
                    {
                        "label": "smuggle_out_of_index_s0_s1",
                        "reactions": [{"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"}],
                    }
                ],
                "prioritize_candidate_ids": ["C0"],
                "ablate_modifiers": [],
            }
        return {"selected_candidate_id": "C0", "ablate_modifiers": []}

    import hegel_v2_scigym.v21_six_arm_runner as runner_mod
    with patch.object(runner_mod, "_screen_and_build_v21_native_seeds", lambda *a, **kw: ([], [], {"valid_prims": [], "col_vecs": [], "col_norms": [], "tpack": None})):
        ep_static = run_v21_paid_six_arm_episode(
            "Static_PreProbe1_Union",
            broker,
            ScriptedMockLLMClient(_static_probe_responder),
            episode_handle="EPISODE_01",
        )
    assert ep_static["arm"] == "Static_PreProbe1_Union"
    frozen_count = int(ep_static["diagnostics"]["static_index_size"])
    # Every candidate evaluated/locked in Slots 1..3 MUST belong strictly to the pre-Probe-1 frozen index!
    assert frozen_count >= 1
    assert broker.locked_submission_xml is not None
    p_struct = parse_sbml_structure(broker.locked_submission_xml)
    added_rp = [(sorted(r["reactants"]), sorted(r["products"])) for r in p_struct["reactions"]]
    assert (["S0"], ["S1"]) not in added_rp


# ---------------------------------------------------------------------------
# 17. Codex Audit Regression: P0-10 & No-T+ Sanitization (Forged LLM Provenance Stripped Everywhere)
# ---------------------------------------------------------------------------

def test_17_forged_llm_transport_provenance_stripped_and_rejected() -> None:
    """
    Verifies P0-10 & complete T+ removal (`DONOR_ENABLED_ARMS == frozenset()`):
      1. `DONOR_ENABLED_ARMS` is empty across all 6 paid arms in `V21_PAID_SIX_ARMS`.
      2. Even if an LLM response injects `transport_provenance={"motif_id": "forged_m99", ...}` and
         `donor_motif_id="forged_m99"` on reactions `[S0 -> S1, S1 -> S2]`, ALL untrusted provenance
         metadata is stripped before fitting, prompt serialization, and `witness_repair_receipts`
         (`"forged_motif_999"` NEVER appears in diagnostics or receipts!).
    """
    assert len(DONOR_ENABLED_ARMS) == 0
    scaf = _make_v21_scaffold_sbml([("S0", 3.0, False), ("S1", 0.5, False), ("S2", 0.1, False)])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 35)
    sp_meds = {"S0": 1.5, "S1": 0.5, "S2": 0.2}
    f_all = ["S0", "S1", "S2"]
    rx1, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    rx2, _ = normalize_v21_reaction_spec(
        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    assert rx1 is not None and rx2 is not None
    rx1["rate"] = 0.45
    rx2["rate"] = 0.35
    truth_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx1, rx2])

    b_forged = ExperimentBroker(truth_xml, scaf, sedml, budget=NumericalBudget(max_perts=2))

    def _forging_responder(p: str, meta: dict[str, Any]) -> dict[str, Any]:
        slot_i = int(meta.get("slot", 0))
        if slot_i == 3:
            return {"selected_candidate_id": "C0", "final_edit_reactions": [], "ablate_modifiers": []}
        forged_prov = {"motif_id": "forged_motif_999", "connected_two_reaction_motif": True, "donor_identities_stripped": True}
        return {
            "candidate_bundles": [
                {
                    "label": "forged_donor_claim",
                    "reactions": [
                        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action", "donor_motif_id": "forged_motif_999", "transport_provenance": forged_prov},
                        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action", "donor_motif_id": "forged_motif_999", "transport_provenance": forged_prov},
                    ],
                }
            ],
            "ablate_modifiers": [],
        }

    ep_forged = run_v21_paid_six_arm_episode(
        "Hegel_v2_Full",
        b_forged,
        ScriptedMockLLMClient(_forging_responder),
        episode_handle="EPISODE_03",
    )
    diag_blob = json.dumps(ep_forged["diagnostics"], sort_keys=True)
    assert "forged_motif_999" not in diag_blob
    assert "locked_donor_receipts" not in ep_forged["diagnostics"]
    assert "donor_motifs_retained" not in ep_forged["diagnostics"]


# ---------------------------------------------------------------------------
# 18. Codex Audit Regression: P0-11 (Exact Rational Witness Resolution, Minimality Gate & Strict Displacement)
# ---------------------------------------------------------------------------

def test_18_exact_rational_witness_resolution_refitted_subedits_and_strict_displacement() -> None:
    """
    Verifies P0-11 (Codex's exact conservation-basis counterexample):
      1. Truth `S0 -> S1 -> S2 -> sink` (`S2 -> []` drains total mass `S0 + S1 + S2`).
      2. Empty scaffold parent has conservation laws `{S0=const, S1=const, S2=const}` AND violates
         the multi-species conservation vector `c = [1, 1, 1]` (`S0 + S1 + S2`).
      3. Child adding ONLY `S0 -> S1` changes the nullspace basis so `[1, 1, 1]` may be represented or
         re-ordered differently, YET `c^T S_child = [1, 1, 1] . [-1, 1, 0]^T = 0` STILL holds identically!
      4. `verify_specific_witness_resolved_post_refit` MUST test `c_exact^T S_child_exact != 0` directly
         and return `False` (`S0 -> S1` did NOT resolve `S0 + S1 + S2`!), whereas adding `S2 -> []`
         yields `c^T S_child = -1 != 0` and returns `True`!
      5. `evaluate_v21_pilot10b_gates` MUST reject `witness_repair_receipts` when `is_minimal=False`!
    """
    scaf = _make_v21_scaffold_sbml([("S0", 4.0, False), ("S1", 1.0, False), ("S2", 1.0, False)])
    sp_meds = {"S0": 2.0, "S1": 1.0, "S2": 1.0}
    f_all = ["S0", "S1", "S2"]

    rx_01, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    rx_12, _ = normalize_v21_reaction_spec(
        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    rx_2sink, _ = normalize_v21_reaction_spec(
        {"reactants": ["S2"], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        f_all, f_all, [], sp_meds, set(),
    )
    assert rx_01 is not None and rx_12 is not None and rx_2sink is not None
    rx_01["rate"], rx_12["rate"], rx_2sink["rate"] = 0.5, 0.4, 0.45

    # Parent `[S0 -> S1, S1 -> S2]` conserves `c = S0 + S1 + S2` (`coeffs_exact = {"S0": "1", "S1": "1", "S2": "1"}`)
    parent_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx_01, rx_12])
    # Child 1 (`[S0 -> S1]` only) changes nullspace basis to `{S0+S1, S2}` — `[1,1,1]` is NOT a basis row,
    # YET `S0 + S1 + S2` is STILL algebraically conserved (`c^T S_child == 0`)!
    child_still_conserved_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx_01])
    # Child 2 (`[S0 -> S1, S1 -> S2, S2 -> []]`) genuinely breaks `S0 + S1 + S2` (`c^T S_child == [0, 0, -1] != 0`)!
    child_broken_conservation_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx_01, rx_12, rx_2sink])

    named_total_mass_witness = {
        "witness_type": "multi_species_conservation",
        "support_species": ["S0", "S1", "S2"],
        "rational_weights": ["1", "1", "1"],
    }
    empty_ht: dict[str, Any] = {"cons_cert": {"violated_invariants": []}, "causal_cert": {"missing_causal_paths": []}}
    assert verify_specific_witness_resolved_post_refit(
        named_total_mass_witness, empty_ht, child_xml=child_still_conserved_xml
    ) is False
    assert verify_specific_witness_resolved_post_refit(
        named_total_mass_witness, empty_ht, child_xml=child_broken_conservation_xml
    ) is True

    # Non-minimal witness receipts (`is_minimal=False`) MUST NOT count toward Gate 5 (`mechanism_receipts`)!
    mids = [f"M_{i:02d}" for i in range(10)]
    recs_nonmin = []
    for idx, mid in enumerate(mids):
        arms_d: dict[str, Any] = {
            c: {
                "score": {"locked": True, "valid_scaffold": True, "baseline_runnable": True, "execution_ok": True, "official_f1_with_modifiers": 0.2, "official_hidden_smape": 0.25},
                "diagnostics": {"auto_scaffold_fallback": False},
            }
            for c in REQUIRED_V21_COMPARATORS
        }
        arms_d["Hegel_v2_Full"] = {
            "relabeled_locked_xml_sha256": "2" * 64,
            "locked_xml_sha256": "2" * 64,
            "score": {"locked": True, "valid_scaffold": True, "baseline_runnable": True, "execution_ok": True, "official_f1_with_modifiers": 0.35, "official_hidden_smape": 0.12},
            "diagnostics": {
                "auto_scaffold_fallback": False,
                "witness_repair_receipts": [{
                    "parent_exec_hash": "p", "child_exec_hash": "c", "child_xml_sha256": "2" * 64,
                    "named_witness": named_total_mass_witness,
                    "proposed_edit_before_fit": [{"reactants": ["S2"], "products": []}],
                    "proposed_edit_prefit_sha256": "3" * 64,
                    "specific_constraint_resolved_post_refit": True,
                    "is_minimal": False,  # <-- Non-minimal!
                    "minimality_inconclusive": False,
                    "nontrivial_on_nonempty_parent": True,
                    "proper_subedits_tested": 2,
                    "displaced_incumbent": True,
                    "survived_lock": True,
                    "lock_lineage_verified": True,
                    "locked_winner_xml_sha256": "2" * 64,
                }],
                "active_probe_receipts": [{
                    "active_probe_status": "discriminating_probe_selected",
                    "prospective": {"disputed_dependency": {"id": 1}, "target_observable": "S0", "time_window": [0.0, 2.0], "incumbent_pred": {"m": 1.0}, "challenger_pred": {"m": 2.0}},
                    "realized_update": {"prospective_prediction_error": {"incumbent_err": 0.2, "challenger_err": 0.02}, "probe_flipped_pair_decision": True},
                }],
            },
            "modifier_mismatch_audit": {"num_missing_truth_rpm": 2, "exact_match": 1, "details": []},
        }
        recs_nonmin.append({"model_id": mid, "family_id": f"f_{idx}", "arms": arms_d})

    int_ok = {
        "truth_false_vetoes": 0, "uncharged_calls": 0, "identifier_leak_count": 0,
        "stale_finalist_count": 0, "mid_object_truncation_count": 0,
        "deferred_scoring_enforced": True, "distinct_secret_commitment": True,
        "account_enforced": PINNED_CODEX_ACCOUNT,
    }
    g_out = evaluate_v21_pilot10b_gates(recs_nonmin, expected_model_ids=mids, scope="pilot_10b", integrity_flags=int_ok)
    assert g_out["gates"]["mechanism_receipts"]["qualified_witness_repair_count"] == 0
    assert g_out["gates"]["mechanism_receipts"]["pass"] is False


# ---------------------------------------------------------------------------
# 19. Codex Audit Regression: P0-12 (Independent Per-Rate Uncertainty, Prospective Veto & Pair Flip)
# ---------------------------------------------------------------------------

def test_19_independent_per_rate_uncertainty_prospective_veto_and_pair_flip() -> None:
    """
    Verifies P0-12:
      1. Codex's exact equilibrium counterexample:
         - Incumbent `[] -> X (k_in=1.0)` + `X -> [] (k_out=1.0)` (`X* = 1.0`).
         - Challenger `[] -> X (k_in=1.05)` + `X -> [] (k_out=1.0)` + modifier/alt structure (`X* = 1.05`).
         - Under OLD uniform joint scaling `(f*k_in)/(f*k_out) = k_in/k_out`, steady state looked
           artificially invariant (`1.0` vs `1.05` -> false separation `0.05`)!
         - Under independent per-rate `{0.85, 1.15}` perturbation (`0.85/1.0 = 0.85 .. 1.15/1.0 = 1.15`),
           their uncertainty tubes overlap completely -> MUST trigger `indistinguishable_fallback`!
      2. Prospective loss veto: incumbent `train_smape=0.11`, challenger `train_smape=0.08`, with
         `prospective_prediction_error` (`incumbent_err=0.01, challenger_err=0.333333`) ->
         `evaluate_challenger_earns_replacement` MUST veto replacement (`earned == False`,
         `reason == "challenger_lost_committed_prospective_prediction"`)!
      3. Pair-specific flip: if an unrelated 3rd candidate wins after refit while incumbent still beats
         the contested challenger on the pair, `probe_flipped_pair_decision` MUST be `False`!
    """
    # 1. Independent per-rate uncertainty on `[] -> X` + `X -> []` equilibrium (with boundary `B=1.0`)
    scaf = _make_v21_scaffold_sbml([("X", 1.0, False), ("B", 1.0, True)])
    sedml = SedmlSpec(0.0, 0.0, 8.0, 40)
    sp_meds = {"X": 1.0, "B": 1.0}
    f_obs = ["X"]
    allowed_sp = ["X", "B"]

    rx_in, _ = normalize_v21_reaction_spec(
        {"reactants": [], "products": ["X"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, f_obs, ["B"], sp_meds, set(),
    )
    rx_in_b, _ = normalize_v21_reaction_spec(
        {"reactants": ["B"], "products": ["X"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, f_obs, ["B"], sp_meds, set(),
    )
    rx_out, _ = normalize_v21_reaction_spec(
        {"reactants": ["X"], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        allowed_sp, f_obs, ["B"], sp_meds, set(),
    )
    assert rx_in is not None and rx_in_b is not None and rx_out is not None

    inc_rxns = [dict(rx_in, rate=1.0), dict(rx_out, rate=1.0)]
    chal_rxns = [dict(rx_in_b, rate=1.05), dict(rx_out, rate=1.0)]
    inc_xml, inc_pids = compile_v21_reactions_to_sbml(scaf, inc_rxns)
    chal_xml, chal_pids = compile_v21_reactions_to_sbml(scaf, chal_rxns)

    broker = ExperimentBroker(inc_xml, scaf, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    d0 = compute_admitted_condition_digest(broker.observations)

    inc_ent = {
        "candidate_id": "C0", "valid": True, "admitted_condition_digest": d0,
        "rxns": inc_rxns, "xml": inc_xml, "xml_sha256": "1" * 64, "added_pids": inc_pids,
        "exec_key": make_v21_bundle_exec_key(inc_rxns), "exec_hash": v21_bundle_exec_hash(inc_rxns),
        "train_smape": 0.02, "score": 0.028, "num_reactions": 2, "num_modifiers_total": 0,
    }
    chal_ent = {
        "candidate_id": "C1", "valid": True, "admitted_condition_digest": d0,
        "rxns": chal_rxns, "xml": chal_xml, "xml_sha256": "2" * 64, "added_pids": chal_pids,
        "exec_key": make_v21_bundle_exec_key(chal_rxns), "exec_hash": v21_bundle_exec_hash(chal_rxns),
        "train_smape": 0.025, "score": 0.037, "num_reactions": 3, "num_modifiers_total": 0,
    }
    _, diag_p, pros_p = select_v21_incumbent_challenger_active_probe(
        broker, incumbent=inc_ent, candidates=[inc_ent, chal_ent], current_digest=d0
    )
    assert diag_p["active_probe_status"] == "indistinguishable_fallback"
    assert pros_p is None

    # 2. Prospective prediction error returned by `evaluate_v21_prospective_probe_after_refit` triggers veto!
    t_grid = np.linspace(0.0, 4.0, 20)
    fake_obs = {
        "condition_id": "p1",
        "floating_species": ["X", "Y"],
        "time": t_grid,
        "conc": {"X": np.ones(20) * 1.0, "Y": np.ones(20) * 0.5},
    }
    sim_inc_nom = {"time": t_grid, "conc": {"X": np.ones(20) * 1.0, "Y": np.ones(20) * 0.5}}
    sim_chal_nom = {"time": t_grid, "conc": {"X": np.ones(20) * 2.0, "Y": np.ones(20) * 0.5}}
    fake_pair_ctx = {
        "incumbent": inc_ent,
        "challenger": chal_ent,
        "nominal_sims": (sim_inc_nom, sim_chal_nom),
        "target_observable": "X",
        "time_window": [0.0, 4.0],
    }
    # After refit on `d1`, suppose `chal` has lower train_smape (`0.08` vs `0.11`), while an unrelated 3rd candidate `C2` took global lead!
    elig_ht = {"eligible": True, "refuted": False}
    inc_d1 = dict(inc_ent, admitted_condition_digest="d1", train_smape=0.11, score=0.118, hard_tminus=elig_ht)
    chal_d1 = dict(chal_ent, admitted_condition_digest="d1", train_smape=0.08, score=0.092, hard_tminus=elig_ht)
    realized = evaluate_v21_prospective_probe_after_refit(
        fake_obs,
        _test_probe_commitment(fake_pair_ctx, fake_obs["condition_id"]),
        fake_pair_ctx,
        pre_refit_incumbent_exec_hash=inc_ent["exec_hash"],
        post_refit_incumbent_exec_hash="unrelated_third_candidate_hash",
        post_refit_pair_entries=(inc_d1, chal_d1),
        arm="Hegel_v2_Full",
        current_digest="d1",
    )
    p_err = realized["prospective_prediction_error"]
    assert p_err["applicable"] is True
    assert p_err["incumbent_err"] < 1e-9 and p_err["challenger_err"] > 0.15

    rep = evaluate_challenger_earns_replacement(
        inc_d1, chal_d1, arm="Hegel_v2_Full", current_digest="d1", prospective_probe_check=p_err
    )
    assert rep["challenger_displaced_incumbent"] is False
    assert rep["reason"] == "challenger_failed_prospective_probe_prediction"
    assert realized["probe_flipped_pair_decision"] is False
    assert realized["any_incumbent_hash_changed_after_refit"] is True


def test_prospective_loss_survives_both_rekeyed_refits() -> None:
    grid = np.array([0., 1., 2.])
    obs = {"condition_id": "probe", "time": grid, "floating_species": ["X", "Y"],
           "conc": {"X": np.ones(3), "Y": np.ones(3)}}
    miss = {"time": grid, "conc": {"X": np.full(3, 2.), "Y": np.full(3, 2.)}}

    def entry(name, support, digest, smape):
        return {"candidate_id": name, "valid": True, "exec_key": (support,), "exec_hash": support,
                "admitted_condition_digest": digest, "train_smape": smape,
                "hard_tminus": {"eligible": True}, "num_reactions": 1, "num_modifiers_total": 0}

    inc0 = entry("C0", "inc-old", "baseline", .01)
    chal0 = entry("C1", "chal-old", "baseline", .02)
    inc1 = entry("C2", "inc-new", "p1", .11)
    chal1 = entry("C3", "chal-new", "p1", .08)
    vetoes = set()
    ctx = {"incumbent": inc0, "challenger": chal0, "nominal_sims": (obs, miss),
           "time_window": [0., 2.], "target_observable": "X"}
    note = _test_probe_commitment(ctx, obs["condition_id"])
    receipt = evaluate_v21_prospective_probe_after_refit(
        obs, note, ctx,
        pre_refit_incumbent_exec_hash=inc0["exec_hash"], post_refit_incumbent_exec_hash=chal1["exec_hash"],
        post_refit_pair_entries=(inc1, chal1), current_digest="p1", vetoed_challenger_pairs=vetoes,
    )
    error = receipt["prospective_prediction_error"]
    assert error["incumbent_err"] == 0.0 and error["challenger_err"] == pytest.approx(1/3, abs=1e-6)
    assert not receipt["probe_flipped_pair_decision"]
    expected = {(inc["exec_hash"], chal["exec_hash"]) for inc in (inc0, inc1) for chal in (chal0, chal1)}
    assert vetoes == expected
    from_check = set()
    assert not evaluate_challenger_earns_replacement(
        inc1, chal1, arm="Hegel_v2_Full", current_digest="p1",
        prospective_probe_check=receipt, vetoed_challenger_pairs=from_check,
    )["challenger_displaced_incumbent"]
    assert from_check == expected
    for inc_hash, chal_hash in expected:
        assert not evaluate_challenger_earns_replacement(
            dict(inc1, exec_hash=inc_hash), dict(chal1, exec_hash=chal_hash),
            arm="Hegel_v2_Full", current_digest="p1", vetoed_challenger_pairs=vetoes,
        )["challenger_displaced_incumbent"]
    stale_vetoes = set()
    stale = evaluate_v21_prospective_probe_after_refit(
        obs, note, ctx,
        pre_refit_incumbent_exec_hash=inc0["exec_hash"], post_refit_incumbent_exec_hash=None,
        post_refit_pair_entries=(dict(inc1, admitted_condition_digest="baseline"), None),
        current_digest="p1", vetoed_challenger_pairs=stale_vetoes,
    )
    assert not stale["probe_flipped_pair_decision"]
    assert stale_vetoes == {(inc0["exec_hash"], chal0["exec_hash"])}


@pytest.mark.parametrize("true_challenger", [True, False])
def test_hard_twin_credits_actual_replacement_and_locks_retained_incumbent(monkeypatch, true_challenger):
    from hegel_v2_scigym import v21_six_arm_runner as runner

    # Isolate the tournament from library search. The refitted challenger has the better
    # archive score in both cases; real committed trajectories decide whether it is vetoed.
    scaf = _make_v21_scaffold_sbml([("A", 2., False), ("B", .5, False), ("Q", 2., True)])
    seeds = []
    xmls = {}
    for tag, mods, rate in (("incumbent", [], .1), ("challenger", ["Q"], .6)):
        rx, _ = normalize_v21_reaction_spec(
            {"reactants": ["A"], "products": ["B"], "declared_modifiers": mods, "kinetic_kind": "mass_action"},
            ["A", "B", "Q"], ["A", "B"], ["Q"], {"A": 2., "B": .5, "Q": 2.}, set(),
        )
        bundle = [dict(rx, rate=rate)]
        seeds.append((tag, bundle))
        xmls[tag] = compile_v21_reactions_to_sbml(scaf, bundle)

    truth = xmls["challenger" if true_challenger else "incumbent"][0]
    broker = ExperimentBroker(truth, scaf, SedmlSpec(0., 0., 4., 40), budget=NumericalBudget(max_perts=1))

    def fit(broker, rxns, *, current_digest, source_tag, candidate_id, **kwargs):
        smapes = (.01, .02) if len(broker.observations) == 1 else (.11, .05)
        score = smapes[int(source_tag == "challenger")]
        xml, pids = xmls[source_tag]
        return {"candidate_id": candidate_id, "valid": True, "source_tag": source_tag,
                "exec_key": make_v21_bundle_exec_key(rxns), "exec_hash": v21_bundle_exec_hash(rxns),
                "admitted_condition_digest": current_digest, "train_smape": score, "score": score,
                "hard_tminus": {"eligible": True}, "num_reactions": 1,
                "num_modifiers_total": int(source_tag == "challenger"), "rxns": rxns,
                "xml": xml, "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(), "added_pids": pids}

    monkeypatch.setattr(runner, "_screen_and_build_v21_native_seeds", lambda *a, **kw: (None, seeds, {}))
    monkeypatch.setattr(runner, "_build_v21_residual_focused_joint_native_seeds", lambda *a, **kw: [])
    monkeypatch.setattr(runner, "_run_v21_witness_closure_on_refuted_parents", lambda *a, **kw: ([], []))
    monkeypatch.setattr(runner, "fit_and_evaluate_v21_candidate_bundle", fit)
    with patch.object(runner, "polish_v21_candidate_training_admitted", side_effect=lambda b, e, **kw: (e, False)) as polisher:
        result = runner.run_zero_token_full_twin_v21_hard(broker)
    update = result["diagnostics"]["active_probe_receipts"][0]["realized_update"]
    assert update["applicable"]
    assert update["probe_flipped_pair_decision"] is true_challenger
    assert polisher.call_count == 1 and polisher.call_args.args[1]["xml"] == truth
    assert result["pred_xml"] == truth
    assert result["lock_receipt"]["locked_submission_sha256"] == hashlib.sha256(truth.encode()).hexdigest()


# ---------------------------------------------------------------------------
# 20. Codex Audit Regression: P0-13, P1-2, P2 (Checkpoint HMAC & SBML Check, Ledger Reconciliation, Extreme Prompt Trim)
# ---------------------------------------------------------------------------

def test_20_checkpoint_hmac_sbml_validation_ledger_reconciliation_and_extreme_prompt_compression() -> None:
    """
    Verifies P0-13, P1-2, & P2:
      1. P0-13a: `_load_valid_v21_checkpoint` strictly rejects `<sbml/>` dummy XML AND rejects any
         checkpoint with missing/tampered `parent_checkpoint_hmac_sha256` or missing `parent_zero_identifier_leak_audit`.
      2. P0-13b: `reconcile_v21_live_launch_ledger` flags missing ledger files AND flags global/per-cell
         shortfalls (`ledger_lines < reported_paid_launches`) with `reconciled_ok=False` and `uncharged_calls > 0`!
      3. P1-2: Oversized `1,800`-char CJK strings in prompt cards, archive history, and probe feedback
         compress cleanly to `< 7,000` estimated input tokens with valid JSON and `0` mid-object truncations
         across ALL 6 paid arms without aborting!
      4. P2: `ScriptedMockLLMClient` reports `live_cli_launches == 0`, `mock_slot_calls == 1`, `is_mock_backend is True`.
    """
    # 1. P2: Mock client distinguishes live CLI launches (`0`) from mock slot calls (`1`)
    mc = ScriptedMockLLMClient(lambda p, m: {"ok": True})
    res_mc = mc.call("{}", slot_meta={"slot": 0})
    assert res_mc["live_cli_launches"] == 0
    assert res_mc["mock_slot_calls"] == 1
    assert res_mc["is_mock_backend"] is True

    # 2. P0-13a: Checkpoint HMAC + full SBML scaffold validation rejects `<sbml/>` and tampered HMACs
    scaf = _make_v21_scaffold_sbml([("S0", 2.0, False), ("S1", 0.5, False)])
    rx_ok, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["S0", "S1"], ["S0", "S1"], [], {"S0": 1.0, "S1": 1.0}, set(),
    )
    assert rx_ok is not None
    rx_ok["rate"] = 0.35
    valid_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx_ok])
    hmac_key = "ef" * 32

    v_store = {"txt": ""}
    v_path = Path("/virtual_p013/ckpt.json")
    orig_ex, orig_rd = Path.exists, Path.read_text
    base_ckpt: dict[str, Any] = {
        "version": "v2.1",
        "status": "locked_complete",
        "mode": "zero_paid_admission",
        "model_id": "BIOMD0000000459",
        "episode_handle": "EPISODE_01",
        "arm": "Hegel_v2_Full",
        "effort": "medium",
        "release_manifest_sha256": "1" * 64,
        "executable_code_sha256": "e" * 64,
        "panel_manifest_sha256": "3" * 64,
        "expected_slots": 4,
        "actual_slots": 4,
        "total_cli_launches": 0,
        "live_cli_launches": 0,
        "mock_slot_calls": 4,
        "pred_xml": valid_xml,
        "locked_xml_sha256": hashlib.sha256(valid_xml.encode("utf-8")).hexdigest(),
        "relabeled_locked_xml_sha256": hashlib.sha256(valid_xml.encode("utf-8")).hexdigest(),
        "abstained": False,
        "parent_lock_confirmed": True,
        "parent_predispatch_prompt_audits": 4,
        "parent_zero_identifier_leak_audit": {"passed": True, "leak_count": 0, "audited_prompts": 4},
        "llm_slot_logs": [
            {
                "slot": i, "cli_launches": 0, "live_cli_launches": 0, "mock_slot_calls": 1,
                "is_mock_backend": True, "estimated_input_tokens": 1900, "zero_mid_object_truncation": True,
            }
            for i in range(4)
        ],
        "diagnostics": {"stale_finalist_count": 0, "mid_object_truncation_count": 0},
    }
    base_ckpt["parent_checkpoint_hmac_sha256"] = _compute_v21_checkpoint_hmac(base_ckpt, hmac_key)

    with (
        patch.object(Path, "exists", lambda self: True if self == v_path else orig_ex(self)),
        patch.object(Path, "read_text", lambda self, *a, **kw: v_store["txt"] if self == v_path else orig_rd(self, *a, **kw)),
    ):
        v_store["txt"] = json.dumps(base_ckpt)
        assert _load_valid_v21_checkpoint(
            v_path, expected_mode="zero_paid_admission", expected_model_id="BIOMD0000000459",
            expected_episode_handle="EPISODE_01",
            expected_arm="Hegel_v2_Full", expected_effort="medium",
            expected_manifest_sha256="3" * 64, expected_release_manifest_sha256="1" * 64,
            expected_executable_code_sha256="e" * 64,
            expected_partial_xml=scaf,
            hmac_secret_hex=hmac_key, expected_slots=4,
        ) is not None

        # Reject `<sbml/>` even if signed with valid HMAC!
        bad_sbml = dict(base_ckpt, pred_xml="<sbml/>", locked_xml_sha256=hashlib.sha256(b"<sbml/>").hexdigest())
        bad_sbml["parent_checkpoint_hmac_sha256"] = _compute_v21_checkpoint_hmac(bad_sbml, hmac_key)
        v_store["txt"] = json.dumps(bad_sbml)
        assert _load_valid_v21_checkpoint(
            v_path, expected_mode="zero_paid_admission", expected_model_id="BIOMD0000000459",
            expected_episode_handle="EPISODE_01",
            expected_arm="Hegel_v2_Full", expected_effort="medium",
            expected_manifest_sha256="3" * 64, expected_release_manifest_sha256="1" * 64,
            expected_executable_code_sha256="e" * 64,
            expected_partial_xml=scaf,
            hmac_secret_hex=hmac_key, expected_slots=4,
        ) is None

        # Reject forged HMAC (`wrong_key`)!
        forged_hmac = dict(base_ckpt, parent_checkpoint_hmac_sha256="0" * 64)
        v_store["txt"] = json.dumps(forged_hmac)
        assert _load_valid_v21_checkpoint(
            v_path, expected_mode="zero_paid_admission", expected_model_id="BIOMD0000000459",
            expected_episode_handle="EPISODE_01",
            expected_arm="Hegel_v2_Full", expected_effort="medium",
            expected_manifest_sha256="3" * 64, expected_release_manifest_sha256="1" * 64,
            expected_executable_code_sha256="e" * 64,
            expected_partial_xml=scaf,
            hmac_secret_hex=hmac_key, expected_slots=4,
        ) is None

    # 3. P0-13b: Live launch ledger reconciliation detects missing file AND shortfall!
    fake_paid_cells = [
        {
            "cell_kind": "paid", "episode_handle": "EPISODE_01", "arm": "Hegel_v2_Full",
            "live_cli_launches": 4, "total_cli_launches": 4,
            "llm_slot_logs": [{"slot": i, "cli_launches": 1, "live_cli_launches": 1} for i in range(4)],
        },
        {
            "cell_kind": "paid", "episode_handle": "EPISODE_01", "arm": "Flat_ReAct",
            "live_cli_launches": 4, "total_cli_launches": 4,
            "llm_slot_logs": [{"slot": i, "cli_launches": 1, "live_cli_launches": 1} for i in range(4)],
        },
    ]
    rec_missing = reconcile_v21_live_launch_ledger(fake_paid_cells, Path("/nonexistent_v21_ledger/missing.jsonl"))
    assert rec_missing["reconciled_ok"] is False
    assert rec_missing["uncharged_calls"] >= 8

    v_ledger = Path("/virtual_p013/ledger.jsonl")
    # Shortfall: only 5 ledger lines (`slots 0..3` for Full + `slot 0` for ReAct) for 8 reported launches!
    shortfall_lines = "\n".join(
        json.dumps({"account": PINNED_CODEX_ACCOUNT, "episode_handle": "EPISODE_01", "arm": "Hegel_v2_Full", "slot": s})
        for s in range(4)
    ) + "\n" + json.dumps({"account": PINNED_CODEX_ACCOUNT, "episode_handle": "EPISODE_01", "arm": "Flat_ReAct", "slot": 0})
    with (
        patch.object(Path, "exists", lambda self: True if self == v_ledger else orig_ex(self)),
        patch.object(Path, "read_text", lambda self, *a, **kw: shortfall_lines if self == v_ledger else orig_rd(self, *a, **kw)),
    ):
        rec_short = reconcile_v21_live_launch_ledger(fake_paid_cells, v_ledger)
        assert rec_short["reconciled_ok"] is False
        assert rec_short["global_shortfall"] == 3
        assert rec_short["slot_shortfall"] == 3
        assert rec_short["uncharged_calls"] >= 3

    # 4. P1-2: Oversized 1,800-char CJK strings in cards compress cleanly `< 7,000` tokens across ALL 6 arms!
    cjk_blob = "动力学假设残差修正验证" * 200  # 2,000 CJK chars (`estimate_tokens` >= 2,000 per field!)
    sedml = SedmlSpec(0.0, 0.0, 5.0, 30)
    broker_p = ExperimentBroker(valid_xml, scaf, sedml, budget=NumericalBudget(max_perts=2))
    broker_p.get_baseline()
    dig_p = compute_admitted_condition_digest(broker_p.observations)
    big_rx = dict(rx_ok, shared_param_group=cjk_blob, transport_provenance={"motif_id": cjk_blob})
    big_ent = {
        "candidate_id": "C0", "valid": True, "source_tag": cjk_blob,
        "admitted_condition_digest": dig_p, "rxns": [big_rx] * 8,
        "xml": valid_xml, "exec_key": make_v21_bundle_exec_key([rx_ok]),
        "exec_hash": v21_bundle_exec_hash([rx_ok]),
        "train_smape": 0.03, "per_condition_smape": {"baseline": 0.03},
        "per_species_smape": {f"S{k}": 0.03 for k in range(30)},
        "num_reactions": 8, "num_modifiers_total": 0, "score": 0.062,
        "hard_tminus": {"eligible": False, "refuted": True, "cons_cert": {"violated_invariants": [{"species_support": ["S0"], "coeffs_exact": {"S0": "1"}, "max_violation_ratio": 12.0}] * 10}, "causal_cert": {"missing_causal_paths": [{"source": "S0", "target": "S1", "ratio": 9.0}] * 10}},
    }
    chal_1 = dict(big_ent, candidate_id="C1", score=0.07)
    chal_2 = dict(big_ent, candidate_id="C2", score=0.08)
    huge_refl = [{"slot": s, "hypothesis_role": cjk_blob, "reflection_note": cjk_blob} for s in range(4)]

    for arm_name in V21_PAID_SIX_ARMS:
        p_txt, p_tel = render_v21_schema_aware_prompt(
            arm=arm_name,
            slot=2,
            episode_handle="EPISODE_01",
            current_digest=dig_p,
            scaffold_summary={"pure_reaction_species": ["S0", "S1"], "boundary_species": [], "retained_reactions": [{"id": "R0", "note": cjk_blob}] * 25},
            observations=broker_p.observations,
            action_menu=broker_p.action_menu * 8,
            budget_receipt=broker_p.budget.receipt(),
            incumbent_entry=big_ent,
            challenger_entries=[chal_1, chal_2],
            challenger_notes={"C1": {"note": cjk_blob}, "C2": {"note": cjk_blob}},
            archive_candidates=[dict(big_ent, candidate_id=f"C{k}") for k in range(10)],
            top_primitives=[{"primitive": cjk_blob, "corr": 0.9}] * 20,
            purchased_probe_outcomes=[{"condition_id": "p1", "summary": cjk_blob}] * 4,
            call_feedback_history=[{"slot": 0, "feedback": cjk_blob}] * 4,
            reflection_ledger=huge_refl,
        )
        assert TRUNCATION_MARKER not in p_txt
        assert int(p_tel["estimated_input_tokens"]) < V21_HARD_MAX_INPUT_TOKENS
        ctx_json = p_txt.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n\nRETURN ONLY ONE JSON OBJECT", 1)[0]
        parsed_obj = json.loads(ctx_json)
        assert parsed_obj["episode_handle"] == "EPISODE_01"


# ---------------------------------------------------------------------------
# 21. Codex Pass 2 Regressions (Pillar 1): Notes Stripping, 4-Hop InitialAssignment, Negative Boundary Sign & 5-Edit Minimality
# ---------------------------------------------------------------------------

def test_layout_preserves_required_extension_id_on_metadata_scrub() -> None:
    from hegel_v2_scigym.v21_compiler import _strip_all_doc_metadata

    namespaces = libsbml.SBMLNamespaces(3, 1)
    namespaces.addPkgNamespace("layout", 1)
    doc = libsbml.SBMLDocument(namespaces)
    doc.setPackageRequired("layout", False)
    layout = doc.createModel().getPlugin("layout").createLayout()
    layout.setId("requiredLayout")
    layout.setName("original layout name")
    dims = libsbml.Dimensions(3, 1, 1)
    dims.setWidth(1.0)
    dims.setHeight(1.0)
    layout.setDimensions(dims)
    _strip_all_doc_metadata(doc)
    replay = libsbml.readSBMLFromString(libsbml.writeSBMLToString(doc))
    assert replay.getModel().getPlugin("layout").getLayout(0).getId() == "requiredLayout"
    assert "original layout name" not in libsbml.writeSBMLToString(replay)
    assert replay.checkConsistency() == 0


@pytest.mark.parametrize("target", ["boundary_species", "parameter"])
@pytest.mark.parametrize("initial,derivative,active", [
    (0.0, "0", False), (0.0, "A - A", False), (1.0, "0", True), (0.0, "A", True),
])
def test_rate_rule_inertness_uses_resolved_initial_value(target, initial, derivative, active) -> None:
    species = [("A", 2.0, False), ("B", 0.2, False)]
    if target == "boundary_species":
        species.append(("Q", 3.0, True))
    doc = libsbml.readSBMLFromString(_make_v21_scaffold_sbml(species))
    model = doc.getModel()
    if target == "parameter":
        param = model.createParameter()
        param.setId("Q")
        param.setValue(3.0)
        param.setConstant(False)
    ia = model.createInitialAssignment()
    ia.setSymbol("Q")
    ia.setMath(libsbml.parseL3Formula(str(initial)))
    rule = model.createRateRule()
    rule.setVariable("Q")
    rule.setMath(libsbml.parseL3Formula(derivative))
    scaffold = libsbml.writeSBMLToString(doc)
    reaction = model.createReaction()
    reaction.setId("conversion")
    reaction.setReversible(False)
    reaction.setFast(False)
    for ref, sid in ((reaction.createReactant(), "A"), (reaction.createProduct(), "B")):
        ref.setSpecies(sid)
        ref.setConstant(True)
        ref.setStoichiometry(1)
    if target == "boundary_species":
        reaction.createModifier().setSpecies("Q")
    reaction.createKineticLaw().setMath(libsbml.parseL3Formula("0.5 * A * Q"))
    ok, reason = validate_candidate_against_scaffold(scaffold, libsbml.writeSBMLToString(doc))
    assert (ok, reason) == (active, "ok" if active else "inert_zero_reaction:conversion")


def test_21_codex_pass2_pillar1_notes_stripping_initial_assignment_chains_and_5edit_minimality() -> None:
    """
    Verifies Codex Pass 2 Pillar-1 fixes (`P0-2`, `P0-4`, `P0-5`, `P0-11`):
      1. `<notes>` containing `OriginalAlphaSpecies` on `<listOfSpecies>` is completely stripped by
         `OpaqueEpisodeRelabeler` (`"OriginalAlphaSpecies" not in rel.relabeled_partial_xml`).
      2. 4-hop `InitialAssignment` chain (`Q = p1, p1 = p2, p2 = p3, p3 = 0.0`, while `Q` is declared `1.0`)
         causes `validate_candidate_against_scaffold(..., reject_inert=True)` to reject `A -> B` at `0.5 * A * Q`.
      3. Boundary species `Q` declared `1.0` with `InitialAssignment Q = -1.0` on `A -> B` at `0.5 * A * Q`
         has flipped effective rate sign so `check_stoichiometric_subspace_feasibility` incurs `0` false vetoes!
      4. An exhaustive five-edit check finds a resolving pair even when every drop-one subset fails.
    """
    # 1. Container `<listOfSpecies>` `<notes>` stripping
    doc_n = libsbml.SBMLDocument(3, 1)
    m_n = doc_n.createModel()
    m_n.setId("BIOMD0000000777")
    c_n = m_n.createCompartment()
    c_n.setId("comp_secret")
    c_n.setConstant(True)
    c_n.setSize(1.0)
    for sid, ic in (("OriginalAlphaSpecies", 2.0), ("OriginalBetaSpecies", 0.5)):
        sp = m_n.createSpecies()
        sp.setId(sid)
        sp.setCompartment("comp_secret")
        sp.setInitialConcentration(ic)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    los = m_n.getListOfSpecies()
    los.setNotes("<body xmlns='http://www.w3.org/1999/xhtml'><p>Secret container note about OriginalAlphaSpecies</p></body>")
    xml_with_container_note = libsbml.writeSBMLToString(doc_n)
    assert "OriginalAlphaSpecies" in xml_with_container_note

    from hegel_v2_scigym.v21_six_arm_runner import _get_relabeled_partial_xml
    rel = _construct_relabeler(
        xml_with_container_note,
        original_model_id="BIOMD0000000777",
        episode_handle="EPISODE_05",
        action_menu=[],
    )
    rel_xml = _get_relabeled_partial_xml(rel)
    assert "OriginalAlphaSpecies" not in rel_xml
    assert "OriginalBetaSpecies" not in rel_xml
    assert "BIOMD" not in rel_xml.upper()

    # 2. 4-hop `InitialAssignment` chain (`Q = p1 = p2 = p3 = 0.0` despite declared `1.0`) -> inert `0.5 * A * Q` rejected!
    doc_ia = libsbml.SBMLDocument(3, 1)
    m_ia = doc_ia.createModel()
    m_ia.setId("ia_4hop")
    c_ia = m_ia.createCompartment()
    c_ia.setId("c0")
    c_ia.setConstant(True)
    c_ia.setSize(1.0)
    for sid, ic, is_b in (("A", 2.0, False), ("B", 0.2, False), ("Q", 1.0, True)):
        sp = m_ia.createSpecies()
        sp.setId(sid)
        sp.setCompartment("c0")
        sp.setInitialConcentration(ic)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(is_b)
        sp.setConstant(False)
    for pid, pval in (("p1", 1.0), ("p2", 1.0), ("p3", 0.0)):
        par = m_ia.createParameter()
        par.setId(pid)
        par.setConstant(True)
        par.setValue(pval)
    for sym, expr in (("Q", "p1"), ("p1", "p2"), ("p2", "p3")):
        ia = m_ia.createInitialAssignment()
        ia.setSymbol(sym)
        ia.setMath(libsbml.parseL3Formula(expr))
    scaf_4hop = libsbml.writeSBMLToString(doc_ia)

    doc_cand_4hop = libsbml.readSBMLFromString(scaf_4hop)
    m_c4 = doc_cand_4hop.getModel()
    rx_c4 = m_c4.createReaction()
    rx_c4.setId("rx_inert_q")
    rx_c4.setReversible(False)
    rx_c4.setFast(False)
    sr4 = rx_c4.createReactant()
    sr4.setSpecies("A")
    sr4.setStoichiometry(1.0)
    sr4.setConstant(True)
    pr4 = rx_c4.createProduct()
    pr4.setSpecies("B")
    pr4.setStoichiometry(1.0)
    pr4.setConstant(True)
    mr4 = rx_c4.createModifier()
    mr4.setSpecies("Q")
    kl4 = rx_c4.createKineticLaw()
    kl4.setMath(libsbml.parseL3Formula("0.5 * A * Q"))
    cand_4hop_xml = libsbml.writeSBMLToString(doc_cand_4hop)

    ok_4hop, msg_4hop = validate_candidate_against_scaffold(scaf_4hop, cand_4hop_xml, reject_inert=True)
    assert ok_4hop is False, f"4-hop zero InitialAssignment Q=0 reaction MUST be rejected as inert, got: {msg_4hop}"

    # 3. Boundary species `Q` declared `+1.0` with `InitialAssignment Q = -1.0` on `A -> B` (`0.5 * A * Q` < 0 -> `dA/dt > 0`)!
    doc_neg_q = libsbml.SBMLDocument(3, 1)
    m_nq = doc_neg_q.createModel()
    m_nq.setId("ia_neg_q")
    c_nq = m_nq.createCompartment()
    c_nq.setId("c0")
    c_nq.setConstant(True)
    c_nq.setSize(1.0)
    for sid, ic, is_b in (("A", 1.5, False), ("B", 3.0, False), ("Q", 1.0, True)):
        sp = m_nq.createSpecies()
        sp.setId(sid)
        sp.setCompartment("c0")
        sp.setInitialConcentration(ic)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(is_b)
        sp.setConstant(False)
    ia_nq = m_nq.createInitialAssignment()
    ia_nq.setSymbol("Q")
    ia_nq.setMath(libsbml.parseL3Formula("-1.0"))
    rx_nq = m_nq.createReaction()
    rx_nq.setId("rx_neg_q")
    rx_nq.setReversible(False)
    rx_nq.setFast(False)
    sr_nq = rx_nq.createReactant()
    sr_nq.setSpecies("A")
    sr_nq.setStoichiometry(1.0)
    sr_nq.setConstant(True)
    pr_nq = rx_nq.createProduct()
    pr_nq.setSpecies("B")
    pr_nq.setStoichiometry(1.0)
    pr_nq.setConstant(True)
    mr_nq = rx_nq.createModifier()
    mr_nq.setSpecies("Q")
    kl_nq = rx_nq.createKineticLaw()
    kl_nq.setMath(libsbml.parseL3Formula("0.5 * A * Q"))
    neg_q_xml = libsbml.writeSBMLToString(doc_neg_q)

    sedml_nq = SedmlSpec(0.0, 0.0, 1.5, 25)
    sim_nq = simulate_sbml(neg_q_xml, sedml_nq)
    obs_nq = {
        "condition_id": "baseline",
        "overrides": {},
        "time": sim_nq["time"],
        "floating_species": ["A", "B"],
        "conc": sim_nq["conc"],
        "amount": {k: v.copy() for k, v in sim_nq["conc"].items()},
        "numerical_jitter": {"A": 1e-9, "B": 1e-9},
    }
    cone_nq = check_stoichiometric_subspace_feasibility(neg_q_xml, [obs_nq])
    assert cone_nq.get("refuted", False) is False and cone_nq.get("status") != "violated", (
        f"InitialAssignment Q=-1 lawful trajectory incurred false flux-cone veto: {cone_nq}"
    )

    # A nonmonotone refit resolves only the full bundle and one two-edit subset.
    five_edits = [{"id": f"e{i}"} for i in range(5)]
    min_5 = verify_witness_repair_minimality(
        [],
        five_edits,
        list(range(5)),
        neg_q_xml,
        [obs_nq],
        check_fn=lambda sub: len(sub) == 5 or [x["id"] for x in sub] == ["e1", "e3"],
    )
    assert min_5["is_minimal"] is False
    assert min_5["minimality_scope"] == "exact_all_proper_subsets"
    assert min_5["exhaustive_minimality_proven"] is True
    assert min_5["proper_subedits_tested"] == 31
    assert min_5["minimal_counterexample_subedit"] == [1, 3]

    six_edits = five_edits + [{"id": "e5"}]
    sampled = verify_witness_repair_minimality(
        [], six_edits, list(range(6)), neg_q_xml, [obs_nq], check_fn=lambda sub: len(sub) == 6
    )
    assert sampled["minimality_scope"] == "sampled_proper_subsets_not_exhaustive"
    assert sampled["exhaustive_minimality_proven"] is False
    assert sampled["is_minimal"] is False


# ---------------------------------------------------------------------------
# 22. Codex Pass 2 Regressions (Pillar 2): Archived T+ Fail-Closed Guards
# ---------------------------------------------------------------------------

def test_22_codex_pass2_archived_tplus_fail_closed_guards() -> None:
    """
    Verifies Codex Pass 2 archived `v21_tplus_motifs.py` fail-closed security guards (`P0-6` & `P0-7`):
      1. `extract_and_admit_v21_motifs_from_donor` strictly rejects a pre-purchased non-callable
         `probe2_obs={...}` dict (`status == "rejected_non_lazy_probe2"`, `num_admitted == 0`).
      2. `export_v21_recipient_motif_bank` rejects bogus non-64-hex `bank_level_donor_family_commitments=["bogus"]`
         AND rejects unauthenticated 64-hex commitments with `ValueError`.
    """
    from hegel_v2_scigym.v21_tplus_motifs import (
        export_v21_recipient_motif_bank,
        extract_and_admit_v21_motifs_from_donor,
    )

    scaf = _make_v21_scaffold_sbml([("S0", 3.0, False), ("S1", 0.5, False), ("S2", 0.1, False)])
    sedml = SedmlSpec(0.0, 0.0, 4.0, 25)
    sp = ["S0", "S1", "S2"]
    meds = {"S0": 1.5, "S1": 0.5, "S2": 0.2}
    r1, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    r2, _ = normalize_v21_reaction_spec(
        {"reactants": ["S1"], "products": ["S2"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    assert r1 is not None and r2 is not None
    r1["rate"], r2["rate"] = 0.5, 0.4
    truth_xml, _ = compile_v21_reactions_to_sbml(scaf, [r1, r2])

    broker = ExperimentBroker(truth_xml, scaf, sedml, budget=NumericalBudget(max_perts=2))
    b_obs = broker.get_baseline()
    p1_obs = broker.request_perturbation(broker.action_menu[0]["condition_id"])
    p2_obs_dict = broker.request_perturbation(broker.action_menu[1]["condition_id"])
    assert p1_obs is not None and p2_obs_dict is not None

    out_nonlazy = extract_and_admit_v21_motifs_from_donor(
        scaf,
        b_obs,
        p1_obs,
        p2_obs_dict,  # <-- Pre-purchased dict instead of post-commit callable!
        sedml,
        donor_family="fam_test",
    )
    assert out_nonlazy["status"] == "rejected_non_lazy_probe2"
    assert out_nonlazy["committed_before_probe2"] is False
    assert out_nonlazy["num_admitted"] == 0
    assert out_nonlazy["admitted_motifs"] == []

    with pytest.raises(ValueError, match="Malformed commitment entry"):
        export_v21_recipient_motif_bank(
            {
                "donor_identities_stripped": True,
                "motifs": [],
                "bank_level_donor_family_commitments": ["bogus"],
            },
            recipient_family="fam_recipient",
        )

    with pytest.raises(ValueError, match="missing or unauthenticated donor family commitments"):
        export_v21_recipient_motif_bank(
            {
                "donor_identities_stripped": True,
                "motifs": [],
                "bank_level_donor_family_commitments": ["0" * 64],
            },
            recipient_family="fam_recipient",
        )


# ---------------------------------------------------------------------------
# 23. Codex Pass 2 Regressions (Pillar 3): P0-11 & P0-12 (Subedit Failure, Lineage, Mixed Corner 1.70*B, Persistent Veto)
# ---------------------------------------------------------------------------

def test_23_codex_pass2_p011_and_p012_minimality_lineage_mixed_corners_and_persistent_veto() -> None:
    """
    Verifies Codex Pass 2 `P0-11` & `P0-12`:
      1. Failed proper-subedit simulation (`simulate_candidate` returning `None` during subedit refit)
         fails closed with `is_minimal is False` and `minimality_inconclusive is True`!
      2. `evaluate_v21_pilot10b_gates` strictly rejects witness receipts when `displaced_incumbent is False`
         OR when `child_xml_sha256` mismatches `locked_winner_xml_sha256` without a verified `lock_xml_lineage_chain`!
      3. Codex's exact mixed-corner `1.15 / 0.85` counterexample (`X(0)=1`, fixed boundary `B=1`,
         unit source+sink vs `1.70 * B` source) returns `active_probe_status == "indistinguishable_fallback"`!
      4. Persistent prospective veto: once challenger `C1` loses a prospective probe check against `C0`,
         `(C0_hash, C1_hash)` in `vetoed_challenger_pairs` permanently blocks `C1` from displacing `C0`!
      5. Passing a failed incumbent refit `(None, chal_d1)` to `evaluate_v21_prospective_probe_after_refit`
         returns `probe_flipped_pair_decision is False`!
    """
    # 1. P0-11a: Proper-subedit simulation failure fails closed (`is_minimal=False, minimality_inconclusive=True`)
    scaf = _make_v21_scaffold_sbml([("A", 4.0, False), ("B", 0.2, False), ("C", 0.0, False)])
    sedml = SedmlSpec(0.0, 0.0, 5.0, 35)
    sp = ["A", "B", "C"]
    meds = {"A": 2.0, "B": 1.0, "C": 1.0}
    r_ab, _ = normalize_v21_reaction_spec(
        {"reactants": ["A"], "products": ["B"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    r_bc, _ = normalize_v21_reaction_spec(
        {"reactants": ["B"], "products": ["C"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    r_bsink, _ = normalize_v21_reaction_spec(
        {"reactants": ["B"], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        sp, sp, [], meds, set(),
    )
    assert r_ab is not None and r_bc is not None and r_bsink is not None
    r_ab["rate"], r_bc["rate"], r_bsink["rate"] = 0.5, 0.4, 0.3

    truth_xml, _ = compile_v21_reactions_to_sbml(scaf, [r_ab, r_bc, r_bsink])
    broker = ExperimentBroker(truth_xml, scaf, sedml, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    d0 = compute_admitted_condition_digest(broker.observations)

    parent_ent = fit_and_evaluate_v21_candidate_bundle(
        broker, [r_ab], F_obs=sp, allowed_species=sp, boundary_species=[], sp_meds=meds,
        existing_rpm=set(), current_digest=d0, arm="Hegel_v2_Full", candidate_id="C_p", source_tag="p",
    )
    child_ent = fit_and_evaluate_v21_candidate_bundle(
        broker, [r_ab, r_bc, r_bsink], F_obs=sp, allowed_species=sp, boundary_species=[], sp_meds=meds,
        existing_rpm=set(), current_digest=d0, arm="Hegel_v2_Full", candidate_id="C_c", source_tag="c",
    )
    ws = _extract_named_witnesses_from_cert(parent_ent["hard_tminus"])
    assert ws

    with patch.object(broker, "simulate_candidate", lambda *a, **kw: None):
        rec_inconc = build_sharpened_witness_repair_receipt(
            broker,
            slot=1,
            origin="test_subedit_fail_closed",
            parent_entry=parent_ent,
            child_entry=child_ent,
            named_witness=ws[0],
            predeclared_parent_cid=parent_ent["candidate_id"], predeclared_witness_id=ws[0]["witness_key"],
            proposed_edit_before_fit=[
                dict(r_bc, donor_motif_id="made_up_motif", transport_provenance={"motif_id": "made_up_motif"}),
                dict(r_bsink, transport_provenance={"motif_id": "made_up_motif"}),
            ],
            check_minimality=True,
        )
    assert rec_inconc is not None
    assert rec_inconc["is_minimal"] is False
    assert rec_inconc["minimality_inconclusive"] is True
    prefit_blob = json.dumps(rec_inconc["proposed_edit_before_fit"], sort_keys=True)
    assert "made_up_motif" not in prefit_blob
    assert "donor_motif_id" not in prefit_blob
    assert "transport_provenance" not in prefit_blob

    # 2. P0-11b: Gate 5 requires BOTH `displaced_incumbent=True` AND verified XML lock lineage!
    mids = [f"M_{i:02d}" for i in range(10)]
    int_ok = {
        "truth_false_vetoes": 0, "uncharged_calls": 0, "identifier_leak_count": 0,
        "stale_finalist_count": 0, "mid_object_truncation_count": 0,
        "deferred_scoring_enforced": True, "distinct_secret_commitment": True,
        "account_enforced": PINNED_CODEX_ACCOUNT,
    }
    edit, edit_sha = _prefit_edit_commitment([r_bc])
    for bad_case in ("not_displaced", "unverified_xml_lineage", "sampled", "missing_exhaustive_proof"):
        recs_case = []
        for idx, mid in enumerate(mids):
            arms_c: dict[str, Any] = {
                c: {
                    "score": {"locked": True, "valid_scaffold": True, "baseline_runnable": True, "execution_ok": True, "official_f1_with_modifiers": 0.2, "official_hidden_smape": 0.25},
                    "diagnostics": {"auto_scaffold_fallback": False},
                }
                for c in REQUIRED_V21_COMPARATORS
            }
            arms_c["Hegel_v2_Full"] = {
                "relabeled_locked_xml_sha256": "9" * 64,
                "locked_xml_sha256": "9" * 64,
                "score": {"locked": True, "valid_scaffold": True, "baseline_runnable": True, "execution_ok": True, "official_f1_with_modifiers": 0.35, "official_hidden_smape": 0.12},
                "diagnostics": {
                    "auto_scaffold_fallback": False,
                    "witness_repair_receipts": [{
                        "predeclared_parent_and_witness_bound": True,
                        "predeclared_parent_cid": "C0", "parent_candidate_id": "C0",
                        "predeclared_witness_id": ws[0]["witness_key"],
                        "parent_preserving_additive": True, "added_reaction_count": 1,
                        "witness_repair_gate_qualified": True,
                        "parent_exec_hash": "p", "child_exec_hash": "c", "child_xml_sha256": "2" * 64,
                        "named_witness": ws[0],
                        "proposed_edit_before_fit": edit,
                        "proposed_edit_prefit_sha256": edit_sha,
                        "specific_constraint_resolved_post_refit": True,
                        "is_minimal": True,
                        "minimality_inconclusive": False,
                        "exhaustive_minimality_proven": bad_case != "missing_exhaustive_proof",
                        "minimality_scope": "sampled_proper_subsets_not_exhaustive" if bad_case == "sampled" else "exact_all_proper_subsets",
                        "nontrivial_on_nonempty_parent": True,
                        "proper_subedits_tested": 1,
                        "displaced_incumbent": (bad_case != "not_displaced"),
                        "survived_lock": True,
                        "lock_lineage_verified": True,
                        "locked_winner_xml_sha256": "9" * 64,
                        "lock_xml_lineage_chain": ["8" * 64, "9" * 64] if bad_case == "unverified_xml_lineage" else ["2" * 64, "9" * 64],
                    }],
                    "active_probe_receipts": [{
                        "active_probe_status": "discriminating_probe_selected",
                        "prospective": {"disputed_dependency": {"id": 1}, "target_observable": "A", "time_window": [0.0, 2.0], "incumbent_pred": {"m": 1.0}, "challenger_pred": {"m": 2.0}},
                        "realized_update": {"prospective_prediction_error": {"incumbent_err": 0.2, "challenger_err": 0.02}, "probe_flipped_pair_decision": True},
                    }],
                },
                "modifier_mismatch_audit": {"num_missing_truth_rpm": 2, "exact_match": 1, "details": []},
            }
            recs_case.append({"model_id": mid, "family_id": f"f_{idx}", "arms": arms_c})
        g_bad = evaluate_v21_pilot10b_gates(recs_case, expected_model_ids=mids, scope="pilot_10b", integrity_flags=int_ok)
        assert g_bad["gates"]["mechanism_receipts"]["qualified_witness_repair_count"] == 0, f"Failed on {bad_case}"

    # 3. P0-12a: Codex's exact `1.15/0.85 = 1.3529` vs `0.85/1.15 * 1.70 = 1.2565` mixed-corner counterexample!
    scaf_mc = _make_v21_scaffold_sbml([("X", 1.0, False), ("B", 1.0, True)])
    sedml_mc = SedmlSpec(0.0, 0.0, 10.0, 80)
    meds_mc = {"X": 1.0, "B": 1.0}
    rx_in_u, _ = normalize_v21_reaction_spec(
        {"reactants": [], "products": ["X"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["X", "B"], ["X"], ["B"], meds_mc, set(),
    )
    rx_in_b, _ = normalize_v21_reaction_spec(
        {"reactants": ["B"], "products": ["X"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["X", "B"], ["X"], ["B"], meds_mc, set(),
    )
    rx_out_x, _ = normalize_v21_reaction_spec(
        {"reactants": ["X"], "products": [], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["X", "B"], ["X"], ["B"], meds_mc, set(),
    )
    assert rx_in_u is not None and rx_in_b is not None and rx_out_x is not None
    inc_mc_rxns = [dict(rx_in_u, rate=1.0), dict(rx_out_x, rate=1.0)]
    chal_mc_rxns = [dict(rx_in_b, rate=1.70), dict(rx_out_x, rate=1.0)]
    inc_mc_xml, inc_mc_pids = compile_v21_reactions_to_sbml(scaf_mc, inc_mc_rxns)
    chal_mc_xml, chal_mc_pids = compile_v21_reactions_to_sbml(scaf_mc, chal_mc_rxns)

    b_mc = ExperimentBroker(inc_mc_xml, scaf_mc, sedml_mc, budget=NumericalBudget(max_perts=2))
    b_mc.get_baseline()
    d_mc = compute_admitted_condition_digest(b_mc.observations)
    inc_mc_ent = {
        "candidate_id": "C0", "valid": True, "admitted_condition_digest": d_mc,
        "rxns": inc_mc_rxns, "xml": inc_mc_xml, "xml_sha256": "a" * 64, "added_pids": inc_mc_pids,
        "exec_key": make_v21_bundle_exec_key(inc_mc_rxns), "exec_hash": v21_bundle_exec_hash(inc_mc_rxns),
        "train_smape": 0.0, "score": 0.004, "num_reactions": 2, "num_modifiers_total": 0,
        "hard_tminus": {"eligible": True, "refuted": False},
    }
    chal_mc_ent = {
        "candidate_id": "C1", "valid": True, "admitted_condition_digest": d_mc,
        "rxns": chal_mc_rxns, "xml": chal_mc_xml, "xml_sha256": "b" * 64, "added_pids": chal_mc_pids,
        "exec_key": make_v21_bundle_exec_key(chal_mc_rxns), "exec_hash": v21_bundle_exec_hash(chal_mc_rxns),
        "train_smape": 0.02, "score": 0.024, "num_reactions": 2, "num_modifiers_total": 0,
        "hard_tminus": {"eligible": True, "refuted": False},
    }
    _, note_mc, ctx_mc = select_v21_incumbent_challenger_active_probe(
        b_mc, incumbent=inc_mc_ent, candidates=[inc_mc_ent, chal_mc_ent], current_digest=d_mc
    )
    assert note_mc["active_probe_status"] == "indistinguishable_fallback"
    assert ctx_mc is None

    # 4. P0-12b: Persistent prospective veto blocks displacement on later slots even without a fresh probe check!
    inc_s2 = dict(inc_mc_ent, admitted_condition_digest="d2", train_smape=0.09, score=0.094)
    chal_s2 = dict(chal_mc_ent, admitted_condition_digest="d2", train_smape=0.05, score=0.054)
    vetoed_set = {(inc_s2["exec_hash"], chal_s2["exec_hash"])}
    rep_vetoed = evaluate_challenger_earns_replacement(
        inc_s2,
        chal_s2,
        arm="Hegel_v2_Full",
        current_digest="d2",
        prospective_probe_check=None,
        vetoed_challenger_pairs=vetoed_set,
    )
    assert rep_vetoed["challenger_displaced_incumbent"] is False
    assert rep_vetoed["reason"] == "challenger_persistently_vetoed_by_prior_prospective_probe"

    # 5. P0-12c: Failed incumbent refit `(None, chal_s2)` MUST return `probe_flipped_pair_decision is False`!
    t_g = np.linspace(0.0, 5.0, 20)
    fake_obs_f = {"condition_id": "p1", "floating_species": ["X"], "time": t_g, "conc": {"X": np.ones(20) * 1.5}}
    sim_i_f = {"time": t_g, "conc": {"X": np.ones(20) * 1.0}}
    sim_c_f = {"time": t_g, "conc": {"X": np.ones(20) * 1.5}}
    upd_failed_inc = evaluate_v21_prospective_probe_after_refit(
        fake_obs_f,
        {"active_probe_status": "discriminating_probe_selected", "separation_above_allowance": True},
        {"incumbent": inc_mc_ent, "challenger": chal_mc_ent, "nominal_sims": (sim_i_f, sim_c_f), "target_observable": "X", "time_window": [0.0, 5.0]},
        pre_refit_incumbent_exec_hash=inc_mc_ent["exec_hash"],
        post_refit_incumbent_exec_hash=chal_s2["exec_hash"],
        post_refit_pair_entries=(None, chal_s2),
        arm="Hegel_v2_Full",
        current_digest="d2",
    )
    assert upd_failed_inc["probe_flipped_pair_decision"] is False
    assert upd_failed_inc["incumbent_refit_valid"] is False


# ---------------------------------------------------------------------------
# 24. Codex Pass 2 Regressions (Pillar 3): Full-Payload HMAC, Episode-Handle Binding, Per-Slot Ledger & 400-Species Prompt
# ---------------------------------------------------------------------------

def test_24_codex_pass2_full_hmac_episode_handle_slot_ledger_and_400sp_prompt() -> None:
    """
    Verifies Codex Pass 2 `P0-13` & `P1-2`:
      1. Full-payload checkpoint HMAC rejects mutating `diagnostics` or `llm_slot_logs` token counts
         while reusing the old `parent_checkpoint_hmac_sha256`!
      2. `_load_valid_v21_checkpoint` rejects a valid signed `EPISODE_01` smoke checkpoint when
         resuming a full cohort where `expected_episode_handle="EPISODE_10"`!
      3. `reconcile_v21_live_launch_ledger` rejects two duplicate `slot: 0` rows against a checkpoint
         reporting `slots 0 and 1` (`reconciled_ok is False`, `uncharged_calls >= 2`), and passes when
         exact `(episode_handle, arm, slot)` rows match!
      4. Valid `400`-floating-species scaffold (`S0..S399`) with baseline observation renders cleanly
         `< 7,000` estimated input tokens with valid JSON and `0` mid-object truncations across ALL 6 arms!
    """
    scaf = _make_v21_scaffold_sbml([("S0", 2.0, False), ("S1", 0.5, False)])
    rx_ok, _ = normalize_v21_reaction_spec(
        {"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"},
        ["S0", "S1"], ["S0", "S1"], [], {"S0": 1.0, "S1": 1.0}, set(),
    )
    assert rx_ok is not None
    rx_ok["rate"] = 0.35
    valid_xml, _ = compile_v21_reactions_to_sbml(scaf, [rx_ok])
    hmac_key = "12" * 32

    ckpt_ok: dict[str, Any] = {
        "version": "v2.1",
        "status": "locked_complete",
        "mode": "zero_paid_admission",
        "model_id": "BIOMD0000000459",
        "episode_handle": "EPISODE_01",
        "arm": "Hegel_v2_Full",
        "effort": "medium",
        "release_manifest_sha256": "1" * 64,
        "executable_code_sha256": "e" * 64,
        "panel_manifest_sha256": "3" * 64,
        "expected_slots": 4,
        "actual_slots": 4,
        "total_cli_launches": 0,
        "live_cli_launches": 0,
        "mock_slot_calls": 4,
        "pred_xml": valid_xml,
        "locked_xml_sha256": hashlib.sha256(valid_xml.encode("utf-8")).hexdigest(),
        "relabeled_locked_xml_sha256": hashlib.sha256(valid_xml.encode("utf-8")).hexdigest(),
        "abstained": False,
        "parent_lock_confirmed": True,
        "parent_predispatch_prompt_audits": 4,
        "parent_zero_identifier_leak_audit": {"passed": True, "leak_count": 0, "audited_prompts": 4},
        "llm_slot_logs": [
            {
                "slot": i, "cli_launches": 0, "live_cli_launches": 0, "mock_slot_calls": 1,
                "is_mock_backend": True, "estimated_input_tokens": 1900, "zero_mid_object_truncation": True,
            }
            for i in range(4)
        ],
        "diagnostics": {"stale_finalist_count": 0, "mid_object_truncation_count": 0, "witness_repair_receipts": []},
    }
    ckpt_ok["parent_checkpoint_hmac_sha256"] = _compute_v21_checkpoint_hmac(ckpt_ok, hmac_key)

    v_store = {"txt": ""}
    v_path = Path("/virtual_pass2_p013/ckpt.json")
    orig_ex, orig_rd = Path.exists, Path.read_text
    with (
        patch.object(Path, "exists", lambda self: True if self == v_path else orig_ex(self)),
        patch.object(Path, "read_text", lambda self, *a, **kw: v_store["txt"] if self == v_path else orig_rd(self, *a, **kw)),
    ):
        # 2. Valid signed `EPISODE_01` checkpoint MUST be rejected when `expected_episode_handle="EPISODE_10"`!
        v_store["txt"] = json.dumps(ckpt_ok)
        assert _load_valid_v21_checkpoint(
            v_path, expected_mode="zero_paid_admission", expected_model_id="BIOMD0000000459",
            expected_episode_handle="EPISODE_10",
            expected_arm="Hegel_v2_Full", expected_effort="medium",
            expected_manifest_sha256="3" * 64, expected_release_manifest_sha256="1" * 64,
            expected_executable_code_sha256="e" * 64,
            expected_partial_xml=scaf, hmac_secret_hex=hmac_key, expected_slots=4,
        ) is None

        # 1a. Mutating `diagnostics` without re-signing with private HMAC MUST fail!
        tampered_diag = json.loads(json.dumps(ckpt_ok))
        tampered_diag["diagnostics"]["witness_repair_receipts"] = [{"forged": True}]
        v_store["txt"] = json.dumps(tampered_diag)
        assert _load_valid_v21_checkpoint(
            v_path, expected_mode="zero_paid_admission", expected_model_id="BIOMD0000000459",
            expected_episode_handle="EPISODE_01",
            expected_arm="Hegel_v2_Full", expected_effort="medium",
            expected_manifest_sha256="3" * 64, expected_release_manifest_sha256="1" * 64,
            expected_executable_code_sha256="e" * 64,
            expected_partial_xml=scaf, hmac_secret_hex=hmac_key, expected_slots=4,
        ) is None

        # 1b. Mutating `llm_slot_logs[0]["estimated_input_tokens"]` without re-signing MUST fail!
        tampered_slots = json.loads(json.dumps(ckpt_ok))
        tampered_slots["llm_slot_logs"][0]["estimated_input_tokens"] = 1234
        v_store["txt"] = json.dumps(tampered_slots)
        assert _load_valid_v21_checkpoint(
            v_path, expected_mode="zero_paid_admission", expected_model_id="BIOMD0000000459",
            expected_episode_handle="EPISODE_01",
            expected_arm="Hegel_v2_Full", expected_effort="medium",
            expected_manifest_sha256="3" * 64, expected_release_manifest_sha256="1" * 64,
            expected_executable_code_sha256="e" * 64,
            expected_partial_xml=scaf, hmac_secret_hex=hmac_key, expected_slots=4,
        ) is None

    # 3. Per-slot launch ledger reconciliation: two duplicate `slot: 0` rows vs `slots 0 and 1` MUST fail!
    cell_two_slots = [{
        "cell_kind": "paid",
        "episode_handle": "EPISODE_02",
        "arm": "Hegel_v2_Full",
        "live_cli_launches": 2,
        "total_cli_launches": 2,
        "llm_slot_logs": [
            {"slot": 0, "cli_launches": 1, "live_cli_launches": 1},
            {"slot": 1, "cli_launches": 1, "live_cli_launches": 1},
            {"slot": 2, "cli_launches": 0, "live_cli_launches": 0},
            {"slot": 3, "cli_launches": 0, "live_cli_launches": 0},
        ],
    }]
    v_led = Path("/virtual_pass2_p013/ledger.jsonl")
    dup_slot0_txt = "\n".join([
        json.dumps({"account": PINNED_CODEX_ACCOUNT, "episode_handle": "EPISODE_02", "arm": "Hegel_v2_Full", "slot": 0}),
        json.dumps({"account": PINNED_CODEX_ACCOUNT, "episode_handle": "EPISODE_02", "arm": "Hegel_v2_Full", "slot": 0}),
    ])
    exact_slots_txt = "\n".join([
        json.dumps({"account": PINNED_CODEX_ACCOUNT, "episode_handle": "EPISODE_02", "arm": "Hegel_v2_Full", "slot": 0}),
        json.dumps({"account": PINNED_CODEX_ACCOUNT, "episode_handle": "EPISODE_02", "arm": "Hegel_v2_Full", "slot": 1}),
    ])
    led_store = {"txt": dup_slot0_txt}
    with (
        patch.object(Path, "exists", lambda self: True if self == v_led else orig_ex(self)),
        patch.object(Path, "read_text", lambda self, *a, **kw: led_store["txt"] if self == v_led else orig_rd(self, *a, **kw)),
    ):
        rec_dup = reconcile_v21_live_launch_ledger(cell_two_slots, v_led)
        assert rec_dup["reconciled_ok"] is False
        assert rec_dup["slot_excess"] == 1 and rec_dup["slot_shortfall"] == 1
        assert rec_dup["uncharged_calls"] >= 2

        led_store["txt"] = exact_slots_txt
        rec_exact = reconcile_v21_live_launch_ledger(cell_two_slots, v_led)
        assert rec_exact["reconciled_ok"] is True
        assert rec_exact["uncharged_calls"] == 0

    # 4. P1-2: 400-floating-species scaffold (`S0..S399`) renders `< 7,000` tokens with valid JSON across all 6 arms!
    sp400 = [f"S{i}" for i in range(400)]
    t400 = np.linspace(0.0, 5.0, 21)
    obs400 = [{
        "condition_id": "baseline",
        "overrides": {},
        "time": t400,
        "floating_species": sp400,
        "conc": {s: np.linspace(1.0 + 0.01 * (i % 10), 0.2, 21) for i, s in enumerate(sp400)},
        "amount": {s: np.linspace(1.0 + 0.01 * (i % 10), 0.2, 21) for i, s in enumerate(sp400)},
    }]
    dig400 = compute_admitted_condition_digest(obs400)
    scaf_summ_400 = {
        "floating_species": sp400,
        "pure_reaction_species": sp400,
        "boundary_species": [f"B{i}" for i in range(40)],
        "constant_species": [],
        "species_comp": {s: "C0" for s in sp400},
        "species_has_only_sub": {s: False for s in sp400},
        "comp_volumes": {"C0": 1.0},
        "initial_values": {s: 1.0 for s in sp400},
        "num_retained_reactions": 0,
        "retained_reactions": [],
    }
    menu400 = [{"condition_id": f"{s}=0.5", "species": s, "dose": 0.5, "overrides": {s: 0.5}} for s in sp400[:60]]
    inc400 = {
        "candidate_id": "C0",
        "valid": True,
        "admitted_condition_digest": dig400,
        "exec_hash": "a" * 16,
        "source_tag": "native_400sp",
        "emitted_support": [{"reactants": ["S0"], "products": ["S1"], "declared_modifiers": [], "kinetic_kind": "mass_action"}],
        "train_smape": 0.05,
        "per_condition_smape": {"baseline": 0.05},
        "per_species_smape": {s: 0.05 for s in sp400},
        "score": 0.054,
        "hard_tminus": {"eligible": True, "refuted": False},
    }
    for arm_400 in V21_PAID_SIX_ARMS:
        p400, tel400 = render_v21_schema_aware_prompt(
            arm=arm_400,
            slot=0,
            episode_handle="EPISODE_01",
            current_digest=dig400,
            scaffold_summary=scaf_summ_400,
            observations=obs400,
            action_menu=menu400,
            budget_receipt={"forward_sims": 10, "max_forward_sims": 2048},
            incumbent_entry=inc400,
            challenger_entries=[],
            challenger_notes={},
            archive_candidates=[inc400],
            top_primitives=[],
            purchased_probe_outcomes=[],
            call_feedback_history=[],
        )
        assert TRUNCATION_MARKER not in p400
        assert int(tel400["estimated_input_tokens"]) < V21_HARD_MAX_INPUT_TOKENS
        body400 = p400.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]
        parsed400 = json.loads(body400)
        assert parsed400["public_scaffold"]["total_floating_species_count"] == 400

    # 5. Also verify mixed small-floating + huge boundary/compartment scaffolds `(2, 398, 1)` & `(8, 392, 400)`!
    for n_flt, n_bnd, n_comp in ((2, 398, 1), (8, 392, 400)):
        flts = [f"S{i}" for i in range(n_flt)]
        bnds = [f"B{i}" for i in range(n_bnd)]
        all_s = flts + bnds
        comps = [f"C{i}" for i in range(n_comp)]
        obs_m = [{
            "condition_id": "baseline",
            "overrides": {},
            "time": t400,
            "floating_species": flts,
            "conc": {s: np.linspace(1.0, 0.2, 21) for s in flts},
            "amount": {s: np.linspace(1.0, 0.2, 21) for s in flts},
        }]
        dig_m = compute_admitted_condition_digest(obs_m)
        scaf_m = {
            "floating_species": flts,
            "pure_reaction_species": flts,
            "boundary_species": bnds,
            "constant_species": bnds[:50],
            "species_comp": {s: comps[i % n_comp] for i, s in enumerate(all_s)},
            "species_has_only_sub": {s: False for s in all_s},
            "comp_volumes": {c: 1.0 for c in comps},
            "initial_values": {s: 1.0 for s in all_s},
            "num_retained_reactions": 1,
            "retained_reactions": [
                {
                    "id": "R_ret_0",
                    "reactants": [flts[0]],
                    "products": [flts[1]],
                    "modifiers": [bnds[-1]],
                }
            ],
        }
        inc_m = dict(inc400, admitted_condition_digest=dig_m, per_species_smape={s: 0.05 for s in flts})
        for arm_m in V21_PAID_SIX_ARMS:
            pm, telm = render_v21_schema_aware_prompt(
                arm=arm_m,
                slot=0,
                episode_handle="EPISODE_01",
                current_digest=dig_m,
                scaffold_summary=scaf_m,
                observations=obs_m,
                action_menu=[{"condition_id": f"{flts[0]}=0.5", "species": flts[0], "dose": 0.5, "overrides": {flts[0]: 0.5}}],
                budget_receipt={"forward_sims": 10, "max_forward_sims": 2048},
                incumbent_entry=inc_m,
                challenger_entries=[],
                challenger_notes={},
                archive_candidates=[inc_m],
                top_primitives=[],
                purchased_probe_outcomes=[],
                call_feedback_history=[],
            )
            assert TRUNCATION_MARKER not in pm
            assert int(telm["estimated_input_tokens"]) < V21_HARD_MAX_INPUT_TOKENS
            bodym = pm.split("EPISODE_CONTEXT_JSON:\n", 1)[1].split("\n", 1)[0]
            displayed = json.loads(bodym)["public_scaffold"]
            assert displayed["retained_reactions"] == scaf_m["retained_reactions"]
            displayed_map = displayed["species_comp"]
            assert set(displayed_map.values()) <= set(displayed["comp_volumes"])
            for species_key in ("floating_species", "pure_reaction_species", "boundary_species", "constant_species"):
                for species in displayed[species_key]:
                    comp = scaf_m["species_comp"][species]
                    assert displayed_map[species] == comp
                    assert displayed["comp_volumes"][comp] == scaf_m["comp_volumes"][comp]
            for ret_rx in displayed.get("retained_reactions", []):
                for role_k in ("reactants", "products", "modifiers"):
                    for sp_item in ret_rx.get(role_k, []):
                        sp_name = sp_item[0] if isinstance(sp_item, (list, tuple)) else sp_item
                        comp = scaf_m["species_comp"][sp_name]
                        assert displayed_map[sp_name] == comp
                        assert displayed["comp_volumes"][comp] == scaf_m["comp_volumes"][comp]


def test_25_synthetic_refit_carries_prospective_vetoes_across_support_changes(monkeypatch) -> None:
    """Verifies P0-2 closure in `v21_synthetic_admission._advance_and_refit_archive`: support-changing refits preserve vetoes."""
    from hegel_v2_scigym import v21_synthetic_admission as synth

    fix = synth.get_synthetic_family2_fixtures()
    broker = ExperimentBroker(
        fix["truth_xml"], fix["partial_xml"], fix["sedml"], budget=NumericalBudget(max_perts=2)
    )
    broker.get_baseline()
    dig0 = compute_admitted_condition_digest(broker.observations)
    arch = V21CurrentConditionArchive(dig0)

    e_inc_old = {
        "candidate_id": "C0", "valid": True, "admitted_condition_digest": dig0,
        "exec_key": ("inc_old",), "exec_hash": "1" * 16, "rxns": [{"id": "r_inc"}],
        "xml": fix["partial_xml"], "xml_sha256": "a" * 64, "train_smape": 0.10, "score": 0.10,
        "hard_tminus": {"eligible": True, "refuted": False}, "emitted_support": [], "source_tag": "inc",
    }
    e_chal_old = {
        "candidate_id": "C1", "valid": True, "admitted_condition_digest": dig0,
        "exec_key": ("chal_old",), "exec_hash": "2" * 16, "rxns": [{"id": "r_chal"}],
        "xml": fix["partial_xml"], "xml_sha256": "b" * 64, "train_smape": 0.08, "score": 0.08,
        "hard_tminus": {"eligible": True, "refuted": False}, "emitted_support": [], "source_tag": "chal",
    }
    arch.register(e_inc_old)
    arch.register(e_chal_old)

    vetoed_pairs: set[tuple[str, str]] = {("1" * 16, "2" * 16)}
    broker.request_perturbation(broker.action_menu[0]["condition_id"])

    def _fake_refit(b, rxns, new_dig, *, candidate_id, hard_tminus_enabled=True, polish=False):
        if candidate_id == "C0":
            return dict(
                e_inc_old, admitted_condition_digest=new_dig,
                exec_key=("inc_new",), exec_hash="3" * 16, train_smape=0.11, score=0.11,
            )
        return dict(
            e_chal_old, admitted_condition_digest=new_dig,
            exec_key=("chal_new",), exec_hash="4" * 16, train_smape=0.05, score=0.05,
        )

    monkeypatch.setattr(synth, "_fit_and_build_runner_entry", _fake_refit)
    new_dig, new_inc, refits = synth._advance_and_refit_archive(
        broker, arch, e_inc_old, vetoed_pairs=vetoed_pairs,
    )
    assert new_inc["exec_hash"] == "3" * 16
    assert refits["C1"]["exec_hash"] == "4" * 16
    assert ("3" * 16, "4" * 16) in vetoed_pairs

    verdict = evaluate_challenger_earns_replacement(
        new_inc, refits["C1"], arm="Hegel_v2_Full", current_digest=new_dig,
        vetoed_challenger_pairs=vetoed_pairs,
    )
    assert verdict["challenger_displaced_incumbent"] is False
    assert "veto" in verdict["reason"]






@pytest.mark.parametrize(("favored", "winner", "failed_refits", "outcome"), [
    ("incumbent", "incumbent-refit", False, "qualified_incumbent_confirmation"),
    ("challenger", "challenger-refit", False, "qualified_challenger_flip"),
    ("tie", "incumbent-refit", True, "inconclusive_refit_failed"),
    ("tie", "incumbent-refit", False, "inconclusive_tie"),
    ("incumbent", "unrelated-third", False, "inconclusive_tournament_mismatch"),
    ("challenger", "incumbent-refit", False, "inconclusive_tournament_mismatch"),
])
def test_active_gate_rechecks_realized_comparison_and_tournament(favored, winner, failed_refits, outcome):
    receipt = _test_active_receipt(favored, winner=winner, failed_refits=failed_refits)
    update = receipt["realized_update"]
    assert update["active_outcome_kind"] == outcome
    qualified = outcome.startswith("qualified_")
    assert update["active_discrimination_qualified"] is qualified
    error = update["prospective_prediction_error"]
    if failed_refits:
        assert error is None and not update["applicable"] and not update["probe_flipped_pair_decision"]
        # Inject the review's tied error payload into a failed-refit receipt.
        update["prospective_prediction_error"] = _test_active_receipt("tie")["realized_update"]["prospective_prediction_error"]
    elif favored != "tie":
        assert error["favored_hypothesis"] == favored
        assert error["window_vs_whole_discordant"] is True
        assert error["target_window_observable_smape"][favored] == 0
        assert error["whole_trajectory_smape"][favored] > .5
    if not qualified:
        # An affirmative producer claim must never override the underlying receipt.
        for layer in (receipt, update):
            layer.update(active_discrimination_qualified=True, active_outcome_kind="qualified_incumbent_confirmation")
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records:
        full_cell = record["arms"]["Hegel_v2_Full"]
        full_cell["diagnostics"]["active_probe_receipts"] = [receipt]
        full_cell["probe_log"] = [
            {
                "slot": 1,
                "condition_id": receipt["condition_id"],
                "status": "ok",
                "prospective": receipt["prospective"],
                "realized_update": receipt["realized_update"],
                "post_probe_winner_exec_key": receipt["post_probe_winner_exec_key"],
                "current_condition_digest": receipt["realized_update"]["current_condition_digest"],
            }
        ]
        full_cell["diagnostics"]["incumbent_displacement_log"] = (
            [
                {
                    "digest": receipt["realized_update"]["current_condition_digest"],
                    "phase": "post_probe_tournament",
                    "condition_id": receipt["condition_id"],
                    "old_incumbent_exec_hash": "incumbent-refit",
                    "new_incumbent_exec_hash": receipt["post_probe_winner_exec_key"],
                    "reason": "earned_current_condition_fit_improvement",
                }
            ]
            if outcome == "qualified_challenger_flip"
            else []
        )
    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    gate = report["gates"]["mechanism_receipts"]
    assert gate["qualified_active_models"] == (mids if qualified else [])
    assert gate["qualified_active_challenger_flip_models"] == (mids if qualified and favored == "challenger" else [])
    assert gate["qualified_active_incumbent_confirmation_models"] == (mids if qualified and favored == "incumbent" else [])
    assert gate["inconclusive_active_probe_count"] == (0 if qualified else len(mids))
    assert report["all_gates_pass"] is qualified
    if not qualified:
        assert report["verdict"].startswith("HOLD")


@pytest.mark.parametrize(("path", "replacement"), [
    pytest.param(("prospective",), ..., id="missing-commitment"),
    pytest.param(("prospective",), None, id="null-commitment"),
    pytest.param(("prospective",), {}, id="empty-commitment"),
    pytest.param(("prospective", "target_window"), [2.0, 3.0], id="target-window"),
    pytest.param(("prospective", "time_window"), [2.0, 3.0], id="time-window"),
    pytest.param(("prospective", "time_window"), [False, True], id="non-numeric-window-alias"),
    pytest.param(("prospective", "target_observable"), "Y", id="target-observable"),
    pytest.param(("prospective", "allowance"), 0.02, id="allowance"),
    pytest.param(("prospective", "pre_probe_condition_digest"), "other-baseline", id="pre-probe-digest"),
    pytest.param(("prospective", "challenger_pred", "predicted_trace_sha256"), "a" * 64, id="prediction"),
    pytest.param(("realized_update", "pre_probe_incumbent_exec_key"), "other-incumbent", id="pre-probe-incumbent"),
    pytest.param(("realized_update", "prospective_prediction_error", "challenger_err"), 0.1, id="error"),
    pytest.param(("realized_update", "refits", "incumbent", "post_refit_exec_key"), "other-refit", id="refit"),
    pytest.param(("realized_update", "refits", "incumbent", "refit_ok"), 1, id="nonboolean-refit"),
    pytest.param(("current_condition_digest",), "other-condition", id="contradictory-row-digest"),
])
def test_active_gate_requires_exact_broker_commitment_and_realized_update(path, replacement):
    records, mids, flags = _passing_v21_gate_inputs()
    baseline = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert baseline["gates"]["mechanism_receipts"]["qualified_active_models"] == mids[:5]
    assert baseline["verdict"] == "GO_FINAL_15_360_CALLS"

    for record in records[:5]:
        full = record["arms"]["Hegel_v2_Full"]
        # Isolate the broker copy so the diagnostic receipt stays valid.
        row = deepcopy(full["probe_log"][0])
        full["probe_log"][0] = row
        parent = row
        for key in path[:-1]:
            parent = parent[key]
        if replacement is ...:
            del parent[path[-1]]
        else:
            parent[path[-1]] = replacement

    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    mechanism = report["gates"]["mechanism_receipts"]
    assert mechanism["qualified_active_models"] == []
    assert mechanism["inconclusive_active_probe_count"] == 5
    assert report["verdict"] == "HOLD_CLOSE_V21_AT_PILOT10B"


@pytest.mark.parametrize("field", [
    "target_window", "time_window", "target_observable", "action", "incumbent_exec_key", "challenger_exec_key",
    "pre_probe_condition_digest", "predicted_separation", "predicted_sep", "allowance", "incumbent_pred",
    "challenger_pred",
])
def test_active_gate_rejects_required_commitment_missing_from_both_records(field):
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records[:5]:
        full = record["arms"]["Hegel_v2_Full"]
        note = full["diagnostics"]["active_probe_receipts"][0]["prospective"]
        del note[field]
        full["probe_log"][0]["prospective"] = dict(note)
    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    mechanism = report["gates"]["mechanism_receipts"]
    assert mechanism["qualified_active_models"] == []
    assert mechanism["inconclusive_active_probe_count"] == 5
    assert report["verdict"] == "HOLD_CLOSE_V21_AT_PILOT10B"


@pytest.mark.parametrize("defect", ["action", "pair", "window", "allowance", "within_tolerance", "stale_refit",
                                    "missing_post_refit_key", "nonfinite_target_error", "wrong_winner", "unqualified_flag"])
def test_spoofed_active_receipt_cannot_bypass_evidence_checks(defect):
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records:
        for receipt in record["arms"]["Hegel_v2_Full"]["diagnostics"]["active_probe_receipts"]:
            note, update = receipt["prospective"], receipt["realized_update"]
            error = update["prospective_prediction_error"]
            if defect == "action":
                del note["action"]
            elif defect == "pair":
                note["incumbent_exec_key"] = note["challenger_exec_key"]
            elif defect == "window":
                note["target_window"] = [2.0, 1.0]
            elif defect == "allowance":
                note["allowance"] = note["predicted_separation"]
            elif defect == "within_tolerance":
                error["target_window_observable_smape"] = {"incumbent": 0.0001, "challenger": 0.}
            elif defect == "stale_refit":
                update["refits"]["incumbent"]["admitted_condition_digest"] = note["pre_probe_condition_digest"]
            elif defect == "missing_post_refit_key":
                update["refits"]["challenger"]["post_refit_exec_key"] = ""
            elif defect == "nonfinite_target_error":
                error["target_window_observable_smape"]["challenger"] = float("nan")
            elif defect == "wrong_winner":
                update["post_probe_winner_exec_key"] = "unrelated-third"
            else:
                update["active_discrimination_qualified"] = False
    result = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert result["gates"]["mechanism_receipts"]["qualified_active_models"] == []
    assert result["verdict"].startswith("HOLD")


def test_archive_register_preserves_refit_xml_lineage_on_reregistration() -> None:
    """Only collisions on identical realized XML can combine separate derivations."""
    arch = V21CurrentConditionArchive("d0")
    ek = (("S0",), ("S1",), (), "mass_action")
    eh = "a" * 64
    e0 = {
        "candidate_id": "C0", "valid": True, "admitted_condition_digest": "d0",
        "exec_key": ek, "exec_hash": eh, "xml_sha256": "1" * 64, "score": 0.05,
    }
    reg0 = arch.register(e0)
    arch.snapshot_for_refit_and_advance_digest("d1")
    e1 = {
        "candidate_id": "C0", "valid": True, "admitted_condition_digest": "d1",
        "exec_key": ek, "exec_hash": eh, "xml_sha256": "2" * 64, "score": 0.04,
    }
    reg1, altered = arch.register_refitted_candidate(reg0, e1)
    assert not altered and reg1 is not None
    assert reg1["lineage_xml_sha256s"] == ["1" * 64, "2" * 64]

    # Equal-score re-registration keeps existing entry and lineage intact.
    dup_eq = {
        "candidate_id": "C9", "valid": True, "admitted_condition_digest": "d1",
        "exec_key": ek, "exec_hash": eh, "xml_sha256": "3" * 64, "score": 0.04,
    }
    kept = arch.register(dup_eq)
    assert kept["xml_sha256"] == "2" * 64
    assert kept["lineage_xml_sha256s"] == ["1" * 64, "2" * 64]

    # A better independent fit of the same structure has its own realized XML.
    dup_better = {
        "candidate_id": "C10", "valid": True, "admitted_condition_digest": "d1",
        "exec_key": ek, "exec_hash": eh, "xml_sha256": "4" * 64, "score": 0.02,
    }
    updated = arch.register(dup_better)
    assert updated["xml_sha256"] == "4" * 64
    assert updated["lineage_xml_sha256s"] == ["4" * 64]
    assert "1" * 64 not in updated["lineage_xml_sha256s"]
    assert "2" * 64 not in updated["lineage_xml_sha256s"]

    # Codex R5 P1-2: Equal-score incoming refit collision merges repair's Slot-0 SHA BEFORE early return!
    arch2 = V21CurrentConditionArchive("d1")
    pruned_first = {
        "candidate_id": "C2", "valid": True, "admitted_condition_digest": "d1",
        "exec_key": ek, "exec_hash": eh, "xml_sha256": "8" * 64, "score": 0.04,
    }
    arch2.register(pruned_first)
    repair_refit_same_score = {
        "candidate_id": "C5", "valid": True, "admitted_condition_digest": "d1",
        "exec_key": ek, "exec_hash": eh, "xml_sha256": "8" * 64, "score": 0.04,
        "lineage_xml_sha256s": ["7" * 64, "8" * 64],
    }
    kept2 = arch2.register(repair_refit_same_score)
    assert kept2["candidate_id"] == "C2"
    # Active/locked SHA MUST stay at the end of the merged lineage chain for gate verification (Codex R5 Pass 2 P1-2)!
    assert kept2["lineage_xml_sha256s"] == ["7" * 64, "8" * 64]
    better_same_xml = dict(pruned_first, score=0.02, lineage_xml_sha256s=["6" * 64, "8" * 64])
    replacement = arch2.register(better_same_xml)
    assert replacement["score"] == 0.02
    assert replacement["lineage_xml_sha256s"] == ["7" * 64, "6" * 64, "8" * 64]


def test_archive_better_refit_preserves_own_lineage_through_collision() -> None:
    arch = V21CurrentConditionArchive("d0")
    context = {"exec_key": ("S0->S1",), "exec_hash": "a" * 64, "valid": True}
    first, second, independent = ("1" * 64, "2" * 64, "3" * 64)
    old = arch.register(dict(
        context, candidate_id="C1", admitted_condition_digest="d0", xml_sha256=second,
        lineage_xml_sha256s=[first, second], score=0.04,
    ))
    arch.snapshot_for_refit_and_advance_digest("d1")
    arch.register(dict(context, candidate_id="C2", admitted_condition_digest="d1", xml_sha256=independent, score=0.04))

    # This refit of C1 returns to an earlier exact XML on the new condition.
    refitted = dict(context, admitted_condition_digest="d1", xml_sha256=first, score=0.02)
    winner, support_changed = arch.register_refitted_candidate(old, refitted)
    assert winner is not None and not support_changed
    assert winner["lineage_xml_sha256s"] == [first, second, first]


def test_archive_independent_winner_lineage_cannot_satisfy_third_gate_witness() -> None:
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records[3:]:
        record["arms"]["Hegel_v2_Full"]["diagnostics"]["witness_repair_receipts"] = []
    baseline = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert baseline["gates"]["mechanism_receipts"]["qualified_witness_repair_models"] == mids[:3]
    assert baseline["verdict"] == "GO_FINAL_15_360_CALLS"

    cell = records[2]["arms"]["Hegel_v2_Full"]
    receipt, = cell["diagnostics"]["witness_repair_receipts"]
    arch = V21CurrentConditionArchive("d1")
    fit_context = {
        "exec_key": ("S0->S1",), "exec_hash": receipt["child_exec_hash"],
        "valid": True, "admitted_condition_digest": "d1",
    }
    arch.register(dict(fit_context, candidate_id="C1", xml_sha256=receipt["child_xml_sha256"], score=0.04))
    winner = arch.register(dict(fit_context, candidate_id="C2", xml_sha256="4" * 64, score=0.02))
    assert winner["xml_sha256"] == "4" * 64
    cell["locked_xml_sha256"] = cell["relabeled_locked_xml_sha256"] = winner["xml_sha256"]
    receipt["locked_winner_xml_sha256"] = winner["xml_sha256"]
    receipt["lock_xml_lineage_chain"] = winner["lineage_xml_sha256s"]

    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    mechanism = report["gates"]["mechanism_receipts"]
    assert mechanism["qualified_witness_repair_models"] == mids[:2]
    assert mechanism["qualified_witness_repair_count"] == 2
    assert mechanism["qualified_active_models"] == mids[:5]
    assert report["verdict"] == "HOLD_CLOSE_V21_AT_PILOT10B"


@pytest.mark.parametrize("contradiction", [
    "displacement_third_winner",
    "displacement_missing_for_flip",
    "displacement_different_condition_for_flip",
    "displacement_slot_sync_same_condition_third_winner",
    "probe_log_third_winner",
    "probe_log_missing",
    "confirmation_contradicted_by_displacement",
    "confirmation_contradicted_by_slot_sync_same_condition",
])
def test_r5_p0_active_receipt_contradicting_tournament_logs_returns_hold(contradiction: str) -> None:
    """Codex R5 P0 regression: internally consistent active receipts contradicted by probe/displacement logs MUST HOLD."""
    records, mids, flags = _passing_v21_gate_inputs()
    for record in records:
        full = record["arms"]["Hegel_v2_Full"]
        if not full["diagnostics"]["active_probe_receipts"]:
            continue
        if contradiction == "displacement_third_winner":
            full["diagnostics"]["incumbent_displacement_log"][0]["new_incumbent_exec_hash"] = "unrelated-third-winner"
        elif contradiction == "displacement_missing_for_flip":
            full["diagnostics"]["incumbent_displacement_log"] = []
        elif contradiction == "displacement_different_condition_for_flip":
            full["diagnostics"]["incumbent_displacement_log"][0]["condition_id"] = "DIFFERENT_PROBE"
        elif contradiction == "displacement_slot_sync_same_condition_third_winner":
            full["diagnostics"]["incumbent_displacement_log"].append({
                "digest": full["diagnostics"]["incumbent_displacement_log"][0]["digest"],
                "phase": "slot_sync",
                "condition_id": full["diagnostics"]["active_probe_receipts"][0]["condition_id"],
                "old_incumbent_exec_hash": "incumbent-refit",
                "new_incumbent_exec_hash": "unrelated-third-winner",
                "reason": "earned_current_condition_fit_improvement",
            })
        elif contradiction == "probe_log_third_winner":
            full["probe_log"][0]["post_probe_winner_exec_key"] = "unrelated-third-winner"
            full["probe_log"][0]["realized_update"] = dict(
                full["probe_log"][0]["realized_update"], post_probe_winner_exec_key="unrelated-third-winner"
            )
        elif contradiction == "probe_log_missing":
            full["probe_log"] = []
        elif contradiction in ("confirmation_contradicted_by_displacement", "confirmation_contradicted_by_slot_sync_same_condition"):
            conf = _test_active_receipt("incumbent")
            full["diagnostics"]["active_probe_receipts"] = [conf]
            full["probe_log"] = [{
                "slot": 1, "condition_id": conf["condition_id"], "status": "ok",
                "prospective": conf["prospective"], "realized_update": conf["realized_update"],
                "post_probe_winner_exec_key": conf["post_probe_winner_exec_key"],
            }]
            disp_item = {
                "digest": conf["realized_update"]["current_condition_digest"],
                "old_incumbent_exec_hash": "incumbent-refit",
                "new_incumbent_exec_hash": "unrelated-third-winner",
                "reason": "earned_current_condition_fit_improvement",
            }
            if contradiction == "confirmation_contradicted_by_slot_sync_same_condition":
                disp_item["phase"] = "slot_sync"
                disp_item["condition_id"] = conf["condition_id"]
            full["diagnostics"]["incumbent_displacement_log"] = [disp_item]
    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert report["gates"]["mechanism_receipts"]["qualified_active_models"] == []
    assert report["all_gates_pass"] is False
    assert report["verdict"].startswith("HOLD")


@pytest.mark.parametrize(("favored", "foreign_winner"), [
    pytest.param("challenger", "unrelated-third-winner", id="flip-extra-tournament-third-winner"),
    pytest.param("incumbent", "unrelated-third-winner", id="confirmation-sole-tournament-third-winner"),
    pytest.param("incumbent", "incumbent-refit", id="confirmation-sole-tournament-matching-winner"),
])
def test_r5_p0_other_condition_tournament_on_receipt_digest_forces_hold(favored, foreign_winner) -> None:
    records, mids, flags = _passing_v21_gate_inputs(active_favored=favored)
    baseline = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    assert baseline["gates"]["mechanism_receipts"]["qualified_active_models"] == mids[:5]
    assert baseline["verdict"] == "GO_FINAL_15_360_CALLS"

    for record in records:
        diag = record["arms"]["Hegel_v2_Full"]["diagnostics"]
        for receipt in diag["active_probe_receipts"]:
            diag["incumbent_displacement_log"].append({
                "digest": receipt["realized_update"]["current_condition_digest"],
                "phase": "post_probe_tournament",
                "condition_id": "DIFFERENT_PROBE",
                "old_incumbent_exec_hash": "incumbent-refit",
                "new_incumbent_exec_hash": foreign_winner,
            })
    report = evaluate_v21_pilot10b_gates(records, expected_model_ids=mids, integrity_flags=flags)
    mechanism = report["gates"]["mechanism_receipts"]
    assert mechanism["qualified_active_models"] == []
    assert mechanism["inconclusive_active_probe_count"] == 5
    assert report["verdict"] == "HOLD_CLOSE_V21_AT_PILOT10B"


def test_r5_p1_reversible_six_external_kinetic_species_rejected_and_four_roundtrips() -> None:
    """Codex R5 P1-1 regression: reversible reactions exceeding the 4-modifier cap fail pass 1 rather than round-trip."""
    all_sp = ["S0", "S1", "E1", "E2", "E3", "E4", "E5", "E6"]
    meds = {s: 1.0 for s in all_sp}
    rx_six = {
        "reactants": ["S0"],
        "products": ["S1"],
        "reversible": True,
        "kinetic_spec": {
            "kind": "reversible_mass_action",
            "fwd_terms": [["E1", 1], ["E2", 1], ["E3", 1]],
            "rev_terms": [["E4", 1], ["E5", 1], ["E6", 1]],
        },
        "declared_modifiers": [],
    }
    norm6, status6 = normalize_v21_reaction_spec(rx_six, all_sp, all_sp, [], meds, set())
    assert norm6 is None and status6 == "modifier_arity_exceeds_cap"

    # A legal 4-modifier reversible reaction (2 external forward + 2 external reverse) normalizes and round-trips cleanly.
    rx_four = {
        "reactants": ["S0"],
        "products": ["S1"],
        "reversible": True,
        "kinetic_spec": {
            "kind": "reversible_mass_action",
            "fwd_terms": [["E1", 1], ["E2", 1]],
            "rev_terms": [["E3", 1], ["E4", 1]],
        },
        "declared_modifiers": [],
    }
    norm4, status4 = normalize_v21_reaction_spec(rx_four, all_sp, all_sp, [], meds, set())
    assert norm4 is not None and status4 == "ok" and len(norm4["declared_modifiers"]) == 4
    card4 = serialize_v21_reaction_for_prompt(norm4)
    rt4, status_rt4 = normalize_v21_reaction_spec(card4, all_sp, all_sp, [], meds, set())
    assert rt4 is not None and status_rt4 == "ok"
    assert make_v21_reaction_exec_key(rt4) == make_v21_reaction_exec_key(norm4)


def test_r5_p1_malformed_or_null_historical_commitments_rejected(monkeypatch) -> None:
    """Codex R5 P1-3 regression: JSON null / 'None' / malformed historical commitments MUST return None (not checked)."""
    assert pv2._valid_sha256_hex(None) is None
    assert pv2._valid_sha256_hex("None") is None
    assert pv2._valid_sha256_hex("abc123") is None
    assert pv2._valid_sha256_hex("z" * 64) is None
    assert pv2._valid_sha256_hex("a" * 64) == "a" * 64

    bad_payloads = [
        json.dumps({"commitment_sha256": None}),
        json.dumps({"commitment_sha256": "None"}),
        json.dumps({"secret_hex": None}),
        json.dumps({"secret_hex": "not-valid-hex-secret-of-length-greater-than-32-chars!!"}),
        json.dumps({"secret_hex": "a" * 64, "commitment_sha256": "b" * 64}),  # Stale cached digest mismatch!
        json.dumps({"hidden_panel_secret_commitment_sha256": None}),
        json.dumps({"secret_commitment_sha256": None}),
        "{malformed-json",
    ]
    for raw_bad in bad_payloads:
        monkeypatch.setattr(Path, "exists", lambda self: True)
        monkeypatch.setattr(Path, "read_text", lambda self, encoding="utf-8", _p=raw_bad: _p)
        assert pv2._load_stage05_commitment_if_present() is None
        assert pv2._load_clock5_12_v20_commitment_if_present() is None


_V20_PUBLIC_MANIFEST = (
    pv2.WORKTREE_ROOT / "workflow/04_execution/clock5_12_pilot10/clock5_12_pilot10_frozen_panel_manifest.json"
)
_STAGE05_PUBLIC_EVIDENCE = (
    pv2.WORKTREE_ROOT / "workflow/03_diagnosis/batch_002_stage05_0llm_controls/evidence/scigym_stage05_0llm_controls.json"
)


@pytest.fixture
def historical_json_files(monkeypatch):
    files = {}
    monkeypatch.setattr(Path, "exists", lambda path: path in files)
    monkeypatch.setattr(Path, "read_text", lambda path, encoding="utf-8": json.dumps(files[path]))
    return files


@pytest.mark.parametrize(("secret", "hashed_text", "valid"), [
    pytest.param("AB" * 32, "ab" * 32, False, id="uppercase-secret-lowercase-digest"),
    pytest.param("AB" * 32, "AB" * 32, True, id="uppercase-secret-literal-digest"),
    pytest.param(" " + "ab" * 32, "ab" * 32, False, id="leading-space"),
])
def test_r5_p1_secret_commitment_hashes_exact_hex_text(historical_json_files, secret, hashed_text, valid) -> None:
    digest = hashlib.sha256(hashed_text.encode("utf-8")).hexdigest()
    path = pv2.PRIVATE_ORACLE_SECRET_DIR / "clock5_12_paired_eval_secret.json"
    historical_json_files[path] = {"secret_hex": secret, "commitment_sha256": digest}
    assert pv2._load_clock5_12_v20_commitment_if_present() == (digest if valid else None)


@pytest.mark.parametrize(("loader", "secret_name", "public_path", "field"), [
    pytest.param(pv2._load_clock5_12_v20_commitment_if_present, "clock5_12_paired_eval_secret.json",
                 _V20_PUBLIC_MANIFEST, "secret_commitment_sha256", id="v20-production-manifest"),
    pytest.param(pv2._load_stage05_commitment_if_present, "stage05_admission_panel_secret.json",
                 _STAGE05_PUBLIC_EVIDENCE, "hidden_panel_secret_commitment_sha256", id="stage05-evidence"),
])
@pytest.mark.parametrize("public_value", ["f" * 64, None], ids=["disagrees", "malformed"])
def test_r5_p1_private_secret_checked_against_public_evidence(
    historical_json_files, loader, secret_name, public_path, field, public_value,
) -> None:
    secret = "ab" * 32
    historical_json_files[pv2.PRIVATE_ORACLE_SECRET_DIR / secret_name] = {"secret_hex": secret}
    assert loader() == hashlib.sha256(secret.encode("utf-8")).hexdigest()
    historical_json_files[public_path] = {field: public_value}
    assert loader() is None


def test_r5_p1_v20_public_manifests_must_agree_without_private_secret(historical_json_files) -> None:
    legacy_path = _V20_PUBLIC_MANIFEST.with_name("frozen_pilot10_panel_manifest.json")
    historical_json_files[legacy_path] = {"secret_commitment_sha256": "a" * 64}
    assert pv2._load_clock5_12_v20_commitment_if_present() == "a" * 64
    historical_json_files[_V20_PUBLIC_MANIFEST] = {"secret_commitment_sha256": "a" * 64}
    assert pv2._load_clock5_12_v20_commitment_if_present() == "a" * 64
    historical_json_files[legacy_path] = {"secret_commitment_sha256": "b" * 64}
    assert pv2._load_clock5_12_v20_commitment_if_present() is None


def test_r5_p1_checkout_historical_commitments_verified_and_distinct_from_v21() -> None:
    v21_manifest = json.loads(V21_FROZEN_RELEASE_MANIFEST_PATH.read_text(encoding="utf-8"))
    v21_commitment = v21_manifest["v21_eval_panel_commitment"]["secret_commitment_sha256"]
    for commitment, path, field in (
        (pv2._load_stage05_commitment_if_present(), _STAGE05_PUBLIC_EVIDENCE, "hidden_panel_secret_commitment_sha256"),
        (pv2._load_clock5_12_v20_commitment_if_present(), _V20_PUBLIC_MANIFEST, "secret_commitment_sha256"),
    ):
        assert isinstance(commitment, str) and len(commitment) == 64
        assert all(ch in "0123456789abcdef" for ch in commitment)
        assert commitment == json.loads(path.read_text(encoding="utf-8"))[field]
        assert commitment != v21_commitment
