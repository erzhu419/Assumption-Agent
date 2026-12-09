"""
Hegel v2 SciGym — Stage 0.5 Protocol v2, Fail-Closed Certificates, Anti-Gaming, & T+ Transport Tests.
Verifies EVERY admission invariant required by `6.2 Astra Pro` Max's `03_web_diagnosis.md`:
  1. Public-only amount reconstruction (omits dynamic/non-constant compartments cleanly; never leaks hidden volumes!).
  2. Fail-closed hard certificates (`require_jitter=True`): missing jitter, repeated distinct doses on same species
     keyed by `condition_id`, mismatched timestamp grids, and unavailable amounts all abstain cleanly!
  3. Known positive AND known abstention for BOTH hard certificates + exact nonvacuous denominators.
  4. Edit-bundle semantics: orthogonal edits coexisting alongside conservation-breaking edits pass; 2-edge chained
     causal paths `U -> W -> V` pass union reachability & classify honestly (`inclusion_minimal` / `feasible`);
     joint left-nullspace subspace compatibility rejects wrong-direction flux bundles.
  5. Anti-gaming validator & strict single-submission scorer (`F1=0, SMAPE=1` on invalid/un-locked/unrunnable/inert/unused-modifier/rule-cheat).
  6. Frozen `6/2/2` family-disjoint pilot split (`Fold A` 3/1/1, `Fold B` 3/1/1, zero family overlap), relabeling invariance
     of `Scaffold_Only_Shortcut`, budget slot accounting (duplicate/illegal probes consume slots), & non-empty T+ donor banks!
"""

import libsbml
import numpy as np

from hegel_v2_scigym.datasets import iter_source_instances
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    build_frozen_pilot_split_v1,
    canonical_structure_hash,
    generate_fresh_hidden_panel,
    reconstruct_public_amounts,
    score_locked_submission,
    scrub_and_relabel_sbml,
    validate_candidate_against_scaffold,
)
from hegel_v2_scigym.sbml_oracle import SedmlSpec, evaluate_reaction_recovery, parse_sedml_uniform_timecourse, simulate_sbml
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    check_edit_bundle_against_witnesses,
    classify_repair_minimality,
)
from hegel_v2_scigym.tplus_transport import export_recipient_bank, extract_donor_bank_zero_llm, instantiate_morphisms_for_recipient
from hegel_v2_scigym.zero_llm_controls import run_classical_sindy_tminus, run_native_sindy_b2_anchor, run_scaffold_only_shortcut

TEST_PRIVATE_SECRET = "unit_test_private_panel_secret_0123456789abcdef"


def test_public_amount_reconstruction_abstains_on_dynamic_volume():
    """Public-only amount reconstruction MUST omit species in dynamic/non-constant compartments (no hidden volume leak!)."""
    dyn_partial = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="dyn_comp">
    <listOfCompartments>
      <compartment id="C_static" size="5.0" constant="true"/>
      <compartment id="C_dyn" size="2.0" constant="false"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C_static" initialConcentration="3.0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C_dyn" initialConcentration="4.0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
  </model>
</sbml>"""
    conc = {"A": np.array([3.0, 2.0]), "B": np.array([4.0, 5.0])}
    amt, abstained = reconstruct_public_amounts(dyn_partial, conc)
    assert "A" in amt and np.allclose(amt["A"], [15.0, 10.0])
    assert "B" not in amt and "B" in abstained


def test_fail_closed_certificates_condition_id_timestamps_jitter_and_amounts():
    """Verifies fail-closed abstention on missing jitter, repeated doses on same species, bad timestamps, & missing amounts."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="fc_test">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialConcentration="1"/>
      <species id="V" compartment="C" initialConcentration="1"/>
    </listOfSpecies>
  </model>
</sbml>"""
    t = np.linspace(0.0, 5.0, 11)
    t_bad = np.linspace(0.0, 6.0, 11)
    base = {"condition_id": "baseline", "time": t, "conc": {"U": np.ones_like(t), "V": np.ones_like(t)}, "amount": {"U": np.ones_like(t), "V": np.ones_like(t)}}
    p_low = {"condition_id": "U=0.5", "time": t, "conc": {"U": 0.5 * np.ones_like(t), "V": np.ones_like(t) + 0.5 * t}, "amount": {"U": 0.5 * np.ones_like(t), "V": np.ones_like(t) + 0.5 * t}}
    p_high = {"condition_id": "U=1.5", "time": t, "conc": {"U": 1.5 * np.ones_like(t), "V": np.ones_like(t) + 1.5 * t}, "amount": {"U": 1.5 * np.ones_like(t), "V": np.ones_like(t) + 1.5 * t}}
    p_badt = {"condition_id": "U=2.0", "time": t_bad, "conc": {"U": 2.0 * np.ones_like(t), "V": np.ones_like(t) + 2.0 * t}}

    # 1. Missing jitter with require_jitter=True MUST abstain cleanly (refuted=False, abstained>0)!
    c_no_jit = certify_perturbation_causal_cone_cliff(xml, base, [("U", "U=0.5", p_low)], require_jitter=True)
    assert c_no_jit["refuted"] is False and c_no_jit["abstained_pairs"] == 1
    c_cons_nojit = certify_stoichiometric_conservation_cliff(xml, [p_low], require_jitter=True)
    assert c_cons_nojit["refuted"] is False and c_cons_nojit["abstained_invariants"] == 2

    # 2. Repeated doses on SAME species `U` keyed strictly by condition_id: U=0.5 unstable (abstains), U=1.5 stable (vetoes)!
    jits = {
        "baseline": {"U": 0.0, "V": 0.0},
        "U=0.5": {"U": 0.0, "V": float("inf")},
        "U=1.5": {"U": 0.0, "V": 1e-9},
        "U=2.0": {"U": 0.0, "V": 1e-9},
    }
    c_two_doses = certify_perturbation_causal_cone_cliff(
        xml,
        base,
        [("U", "U=0.5", p_low), ("U", "U=1.5", p_high), ("U", "U=2.0", p_badt)],
        species_numerical_jitter=jits["baseline"],
        pert_numerical_jitters=jits,
        require_jitter=True,
    )
    assert c_two_doses["refuted"] is True
    assert c_two_doses["eligible_pairs"] == 3
    assert c_two_doses["abstained_pairs"] == 2  # U=0.5 unstable + U=2.0 mismatched timestamps!
    assert c_two_doses["tested_pairs"] == 1
    assert c_two_doses["missing_causal_paths"][0]["condition_id"] == "U=1.5"

    # 3. Missing public amount coordinate causes clean abstention for that invariant!
    tr_miss_amt = {"condition_id": "U=1.5", "time": t, "amount": {"U": np.ones_like(t)}, "numerical_jitter": {"U": 0.0, "V": 0.0}}
    c_miss = certify_stoichiometric_conservation_cliff(xml, [tr_miss_amt], require_jitter=True)
    assert c_miss["refuted"] is False and c_miss["abstained_invariants"] == 1 and c_miss["tested_invariants"] == 1

    # 4. P0-3: NaN / non-monotonic timestamp MUST abstain cleanly in conservation certificate (zero false veto!)
    t_nan = t.copy()
    t_nan[3] = float("nan")
    tr_nan_t = {"condition_id": "bad_t", "time": t_nan, "amount": {"U": np.ones_like(t) + t, "V": np.ones_like(t)}, "numerical_jitter": {"U": 0.0, "V": 0.0}}
    c_nan = certify_stoichiometric_conservation_cliff(xml, [tr_nan_t], require_jitter=True)
    assert c_nan["refuted"] is False and c_nan["abstained_invariants"] == 2 and c_nan["tested_invariants"] == 0


def test_edit_bundle_orthogonal_preservation_2edge_causal_path_and_subspace_filter():
    """
    Proves:
      (a) Orthogonal reactions (`c^T s_r == 0`) MAY coexist alongside a conservation-breaking edit in a valid bundle!
      (b) Two-edge causal chains (`U -> W` + `W -> V`) satisfy union reachability and classify as `inclusion_minimal`!
      (c) Joint left-nullspace subspace compatibility rejects wrong-direction flux bundles!
    """
    draft_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="bundle_test">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialConcentration="5"/>
      <species id="W" compartment="C" initialConcentration="0"/>
      <species id="V" compartment="C" initialConcentration="0"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="r_uw" reversible="false">
        <listOfReactants><speciesReference species="U" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="W" stoichiometry="1"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>0.2</cn><ci>U</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    # Draft conserves U+W and isolates V; suppose observed trajectory leaks U+W downward (-2) and moves V (+2), and U ~> V!
    t = np.linspace(0.0, 5.0, 21)
    obs = {
        "condition_id": "baseline",
        "time": t,
        "amount": {"U": 5.0 - 0.5 * t, "W": 0.1 * t, "V": 0.4 * t},
        "conc": {"U": 5.0 - 0.5 * t, "W": 0.1 * t, "V": 0.4 * t},
        "numerical_jitter": {"U": 0.0, "W": 0.0, "V": 0.0},
    }
    cons_cert = certify_stoichiometric_conservation_cliff(draft_xml, [obs], require_jitter=True)
    assert cons_cert["refuted"] is True and cons_cert["num_multi_species_violations"] == 1
    fake_causal = {
        "refuted": True,
        "missing_causal_paths": [{"perturbed_source": "U", "affected_target": "V"}],
    }

    # (a) Bundle with BOTH an orthogonal edit (`W -> U`, c^T s = 0!) AND a breaking edit (`W -> V`)!
    orth_plus_break = [
        {"reactants": ["W"], "products": ["U"], "modifiers": []},  # orthogonal to U+W!
        {"reactants": ["W"], "products": ["V"], "modifiers": []},  # breaks U+W AND connects U->W->V!
    ]
    chk_ok = check_edit_bundle_against_witnesses(draft_xml, orth_plus_break, cons_cert, fake_causal, observed_trajs=[obs])
    assert chk_ok["feasible"] is True
    assert chk_ok["cons_existential_ok"] is True
    assert chk_ok["causal_union_ok"] is True
    assert chk_ok["subspace_nonneg_ok"] is True  # W -> V produces d(U+W)<0, dV>0 matching obs!
    assert classify_repair_minimality(draft_xml, orth_plus_break, cons_cert, fake_causal) == "feasible"  # deleting W->U still feasible!

    # (b) Pure 2-edge causal chain on empty partial: neither U->W nor W->V alone connects U~>V, union DOES!
    empty_doc = libsbml.readSBMLFromString(draft_xml)
    empty_doc.getModel().removeReaction("r_uw")
    empty_xml = libsbml.writeSBMLToString(empty_doc)
    two_edge = [
        {"reactants": ["U"], "products": ["W"], "modifiers": []},
        {"reactants": ["W"], "products": ["V"], "modifiers": []},
    ]
    assert check_edit_bundle_against_witnesses(empty_xml, [two_edge[0]], None, fake_causal)["causal_union_ok"] is False
    assert check_edit_bundle_against_witnesses(empty_xml, [two_edge[1]], None, fake_causal)["causal_union_ok"] is False
    assert check_edit_bundle_against_witnesses(empty_xml, two_edge, None, fake_causal)["causal_union_ok"] is True
    assert classify_repair_minimality(empty_xml, two_edge, None, fake_causal) == "inclusion_minimal"

    # (c) P0-4: Wrong-direction conservation breaker (`V -> W` gives d(U+W)>0, dV<0) FAILS subspace AND feasible & classifies as `infeasible`!
    wrong_dir = [{"reactants": ["V"], "products": ["W"], "modifiers": []}]
    chk_bad = check_edit_bundle_against_witnesses(draft_xml, wrong_dir, cons_cert, None, observed_trajs=[obs])
    assert chk_bad["cons_existential_ok"] is True
    assert chk_bad["subspace_nonneg_ok"] is False
    assert chk_bad["feasible"] is False
    assert classify_repair_minimality(draft_xml, wrong_dir, cons_cert, None, observed_trajs=[obs]) == "infeasible"


def test_anti_gaming_validator_strict_scorer_and_broker_slots():
    """Verifies anti-gaming bans (inert zero rxn, unused modifier, rule cheat), strict failure scoring, and slot caps."""
    inst = iter_source_instances()[0]
    t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
    p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
    sed = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
    panel = generate_fresh_hidden_panel(t_xml, p_xml, sed, inst["model_id"], secret_salt=TEST_PRIVATE_SECRET)

    # Un-locked submission -> primary F1=0, SMAPE=1, valid_scaffold=False
    sc_none = score_locked_submission(t_xml, p_xml, None, sed, panel)
    assert sc_none["execution_ok"] is False and sc_none["valid_scaffold"] is False
    assert sc_none["primary_f1_with_mod"] == 0.0 and sc_none["primary_heldout_smape"] == 1.0

    # Inert zero reaction rejected (both literal 0.0 AND algebraic cancellation `sp0 - sp0`!)
    doc = libsbml.readSBMLFromString(p_xml)
    m = doc.getModel()
    sp0 = m.getSpecies(0).getId()
    sp1 = m.getSpecies(1).getId()
    r = m.createReaction(); r.setId("r_inert"); r.setReversible(False)
    sr = r.createReactant(); sr.setSpecies(sp0); sr.setStoichiometry(1.0)
    kl = r.createKineticLaw(); kl.setMath(libsbml.parseL3Formula("0.0"))
    ok_in, rsn_in = validate_candidate_against_scaffold(p_xml, libsbml.writeSBMLToString(doc), reject_inert=True)
    assert ok_in is False and "inert_zero_reaction" in rsn_in

    kl.setMath(libsbml.parseL3Formula(f"{sp0} - {sp0}"))
    ok_uu, rsn_uu = validate_candidate_against_scaffold(p_xml, libsbml.writeSBMLToString(doc), reject_inert=True)
    assert ok_uu is False and "inert_zero_reaction" in rsn_uu

    # Unused declared modifier AND fake `0 * sp1` modifier rejected!
    kl.setMath(libsbml.parseL3Formula(f"0.5 * {sp0}"))
    mr = r.createModifier(); mr.setSpecies(sp1)
    ok_um, rsn_um = validate_candidate_against_scaffold(p_xml, libsbml.writeSBMLToString(doc), reject_inert=True)
    assert ok_um is False and "unused_declared_modifier" in rsn_um

    kl.setMath(libsbml.parseL3Formula(f"0.5 * {sp0} + 0 * {sp1}"))
    ok_0v, rsn_0v = validate_candidate_against_scaffold(p_xml, libsbml.writeSBMLToString(doc), reject_inert=True)
    assert ok_0v is False and "unused_or_inert_modifier" in rsn_0v

    # Added cheat rule rejected
    kl.setMath(libsbml.parseL3Formula(f"0.5 * {sp0}"))
    r.removeModifier(sp1)
    ar = m.createAssignmentRule(); ar.setVariable(sp1); ar.setMath(libsbml.parseL3Formula("1.0"))
    ok_rl, rsn_rl = validate_candidate_against_scaffold(p_xml, libsbml.writeSBMLToString(doc), reject_inert=True)
    assert ok_rl is False and "scaffold_rules_modified" in rsn_rl

    # Time-indexed cheat kinetic law (`piecewise` / `csymbol time`) rejected AND scorer sets valid_scaffold=False (P1)!
    m.removeRule(m.getNumRules() - 1)
    kl.setMath(libsbml.parseL3Formula(f"piecewise(1.0, time < 2, 0.1) * {sp0}"))
    tw_xml = libsbml.writeSBMLToString(doc)
    ok_tw, rsn_tw = validate_candidate_against_scaffold(p_xml, tw_xml, reject_inert=True)
    assert ok_tw is False and "time_indexed_cheat_kinetic_law" in rsn_tw
    sc_tw = score_locked_submission(t_xml, p_xml, tw_xml, sed, panel)
    assert sc_tw["valid_scaffold"] is False and sc_tw["primary_f1_with_mod"] == 0.0 and sc_tw["primary_heldout_smape"] == 1.0

    # P0-5: Sub-rounding 1e-12 IC change, FunctionDefinition body change, and retained-reaction piecewise rewrite rejected!
    doc_ic = libsbml.readSBMLFromString(p_xml)
    s0_ic = doc_ic.getModel().getSpecies(0)
    s0_ic.setInitialConcentration(s0_ic.getInitialConcentration() + 1e-12)
    assert validate_candidate_against_scaffold(p_xml, libsbml.writeSBMLToString(doc_ic))[0] is False

    base_with_fd_rxn = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="fd_rx">
    <listOfFunctionDefinitions>
      <functionDefinition id="f1"><math xmlns="http://www.w3.org/1998/Math/MathML"><lambda><bvar><ci>x</ci></bvar><apply><times/><cn>2</cn><ci>x</ci></apply></lambda></math></functionDefinition>
    </listOfFunctionDefinitions>
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="C" initialConcentration="2"/></listOfSpecies>
    <listOfParameters><parameter id="k0" value="1.0" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="r_ret" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k0</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    # Same-count FunctionDefinition body change rejected
    fd_mod = base_with_fd_rxn.replace("<cn>2</cn>", "<cn>3</cn>")
    assert validate_candidate_against_scaffold(base_with_fd_rxn, fd_mod)[0] is False
    # Sub-rounding parameter change rejected
    p_mod = base_with_fd_rxn.replace('value="1.0"', 'value="1.000000000001"')
    assert validate_candidate_against_scaffold(base_with_fd_rxn, p_mod)[0] is False
    # Retained reaction rewritten to piecewise rejected
    r_mod = base_with_fd_rxn.replace("<apply><times/><ci>k0</ci><ci>A</ci></apply>", "<piecewise><piece><cn>5</cn><apply><lt/><csymbol encoding=\"text\" definitionURL=\"http://www.sbml.org/sbml/symbols/time\">time</csymbol><cn>1</cn></apply></piece><otherwise><cn>1</cn></otherwise></piecewise>")
    assert validate_candidate_against_scaffold(base_with_fd_rxn, r_mod)[0] is False

    # SBML L3 model/species conversionFactor modification rejected
    l3_base = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="cf_base">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="C" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfParameters><parameter id="k0" value="1.0" constant="true"/></listOfParameters>
  </model>
</sbml>"""
    doc_cf = libsbml.readSBMLFromString(l3_base)
    p_cf = doc_cf.getModel().createParameter()
    p_cf.setId("cf0"); p_cf.setValue(0.0); p_cf.setConstant(True)
    doc_cf.getModel().setConversionFactor("cf0")
    assert validate_candidate_against_scaffold(l3_base, libsbml.writeSBMLToString(doc_cf))[0] is False
    doc_cf2 = libsbml.readSBMLFromString(l3_base)
    p_cf2 = doc_cf2.getModel().createParameter()
    p_cf2.setId("cf1"); p_cf2.setValue(2.0); p_cf2.setConstant(True)
    doc_cf2.getModel().getSpecies("A").setConversionFactor("cf1")
    assert validate_candidate_against_scaffold(l3_base, libsbml.writeSBMLToString(doc_cf2))[0] is False

    # P1-2: Event trigger semantics (`initialValue`, `persistent`) preserved strictly!
    ev_base = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="ev_base">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="C" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfEvents>
      <event id="e1" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true">
          <math xmlns="http://www.w3.org/1998/Math/MathML"><apply><gt/><ci>A</ci><cn>1</cn></apply></math>
        </trigger>
        <listOfEventAssignments>
          <eventAssignment variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>9</cn></math></eventAssignment>
        </listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    ev_mod = ev_base.replace('initialValue="true"', 'initialValue="false"')
    assert validate_candidate_against_scaffold(ev_base, ev_mod)[0] is False

    # P1-1: Failed stiff retry MUST charge 2 forward simulations (not 1)!
    from unittest.mock import patch
    b_retry = ExperimentBroker(t_xml, p_xml, sed, budget=NumericalBudget(max_perts=2))
    def _fail_both(*args, **kwargs):
        ao = kwargs.get("attempts_out")
        if ao is not None:
            ao.extend([1, 1])
        raise RuntimeError("forced double failure")
    with patch("hegel_v2_scigym.protocol_v2.simulate_sbml", side_effect=_fail_both):
        res_f = b_retry.simulate_candidate(p_xml)
    assert res_f is None and b_retry.budget.forward_sims == 2

    # P0-6: Zero numerical budget caps MUST stop Native_SINDy_B2 AND Classical_SINDy_Tminus with 0 sims and NO locked submission!
    b_zero = ExperimentBroker(t_xml, p_xml, sed, budget=NumericalBudget(max_support_evals=0, max_compiled_structures=0, max_forward_sims=0, max_perts=2))
    out_z = run_native_sindy_b2_anchor(b_zero)
    assert out_z["pred_xml"] is None and b_zero.locked_submission_xml is None
    assert b_zero.budget.forward_sims == 0 and b_zero.budget.compiled_structures == 0
    b_zero2 = ExperimentBroker(t_xml, p_xml, sed, budget=NumericalBudget(max_support_evals=0, max_compiled_structures=0, max_forward_sims=0, max_perts=2))
    out_z2 = run_classical_sindy_tminus(b_zero2)
    assert out_z2["pred_xml"] is None and b_zero2.locked_submission_xml is None
    assert b_zero2.budget.forward_sims == 0 and b_zero2.budget.compiled_structures == 0
    # Rate-rule-only model (no pure-reaction species) under zero budget MUST also fail closed with no locked submission!
    rr_only = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="rr_only">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="U" compartment="C" initialConcentration="2" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/></listOfSpecies>
    <listOfRules><rateRule variable="U"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>0</cn></math></rateRule></listOfRules>
  </model>
</sbml>"""
    b_rr = ExperimentBroker(rr_only, rr_only, SedmlSpec(0.0, 0.0, 1.0, 10), budget=NumericalBudget(max_support_evals=0, max_compiled_structures=0, max_forward_sims=0, max_perts=2))
    out_rr = run_classical_sindy_tminus(b_rr)
    assert out_rr["pred_xml"] is None and b_rr.locked_submission_xml is None and b_rr.budget.compiled_structures == 0

    # Broker fail-closed slot cap: duplicate & illegal probes still consume slots!
    broker = ExperimentBroker(t_xml, p_xml, sed, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    cid0 = broker.action_menu[0]["condition_id"]
    assert broker.request_perturbation("ILLEGAL=999") is None
    assert broker.budget.perts_used == 1
    assert broker.request_perturbation(cid0) is not None
    assert broker.budget.perts_used == 2
    assert broker.request_perturbation(broker.action_menu[1]["condition_id"]) is None  # budget exhausted!


def test_frozen_pilot_split_relabel_invariance_and_two_fold_tplus_banks():
    """Verifies exact 6/2/2 family-disjoint split, Scaffold relabeling invariance, and non-empty T+ banks in BOTH folds."""
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)
    assert split["strata_counts_pilot"] == {"1-3": 6, "4-5": 2, ">=6": 2}
    assert split["strata_counts_fold_a"] == {"1-3": 3, "4-5": 1, ">=6": 1}
    assert split["strata_counts_fold_b"] == {"1-3": 3, "4-5": 1, ">=6": 1}
    assert len(set(split["fold_a_families"]) & set(split["fold_b_families"])) == 0
    assert len(set(split["fold_a_families"]) & set(split["remaining_families"])) == 0

    # Scaffold relabeling invariance on a representative sample
    for mid in split["fold_a_5"][:3]:
        inst = by_id[mid]
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        sed = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
        out_o = run_scaffold_only_shortcut(p_xml, sed)
        p_r, _ = scrub_and_relabel_sbml(p_xml, salt="test_inv")
        t_r, _ = scrub_and_relabel_sbml(t_xml, salt="test_inv")
        out_r = run_scaffold_only_shortcut(p_r, sed)
        f1_o = evaluate_reaction_recovery(t_xml, p_xml, out_o["pred_xml"])["rms_with_modifiers"]["f1"]
        f1_r = evaluate_reaction_recovery(t_r, p_r, out_r["pred_xml"])["rms_with_modifiers"]["f1"]
        assert abs(f1_o - f1_r) < 1e-12

    # Both pilot folds produce non-empty leak-free donor banks; `export_recipient_bank` strips ALL donor/family identities!
    bank_a = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_a_5"]], split["model_to_family"])
    bank_b = extract_donor_bank_zero_llm([by_id[m] for m in split["fold_b_5"]], split["model_to_family"])
    assert bank_a["num_morphisms"] >= 1 and bank_b["num_morphisms"] >= 1
    assert bank_a["total_donor_perturbations"] <= 10 and bank_b["total_donor_perturbations"] <= 10
    for m in bank_a["morphisms"] + bank_b["morphisms"]:
        assert "gain_bucket" not in m
        # Opaque family token MUST NOT contain any 4-digit BioModels ID suffix!
        for mid in by_id.keys():
            assert mid[-4:] not in m["donor_family"]
    exp_for_b = export_recipient_bank(bank_a, recipient_family=split["model_to_family"][split["fold_b_5"][0]])
    assert exp_for_b["donor_identities_stripped"] is True and exp_for_b["num_morphisms"] >= 1
    for m in exp_for_b["morphisms"]:
        assert "donor_family" not in m and "gain_bucket" not in m and "donor_id" not in m
        assert "BIOMD" not in str(m) and "fam_" not in str(m)
