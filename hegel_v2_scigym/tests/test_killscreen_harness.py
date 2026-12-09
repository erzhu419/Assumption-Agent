"""Offline unit, mutant soundness, and Codex P0/P1 regression tests for Hegel v2 SciGym Kill-Screen."""

import libsbml
import numpy as np
import pytest

from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
from hegel_v2_scigym.native_sindy_challenger import run_classical_sindy_challenger
from hegel_v2_scigym.sbml_oracle import (
    SedmlSpec,
    compute_trajectory_smape,
    estimate_trajectory_numerical_jitter,
    evaluate_candidate_sbml,
    evaluate_reaction_recovery,
    parse_sbml_structure,
    parse_sedml_uniform_timecourse,
    simulate_sbml,
)
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    diagnose_observability_ambiguity,
)


def _make_two_compartment_conservation_sbml(include_leak: bool = False) -> str:
    leak_xml = """
      <reaction id="r_leak" reversible="false">
        <listOfReactants><speciesReference species="B" stoichiometry="1"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k2</ci><ci>B</ci></apply>
        </math></kineticLaw>
      </reaction>
    """ if include_leak else ""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="two_comp_test">
    <listOfCompartments>
      <compartment id="C1" size="1.0" constant="true"/>
      <compartment id="C2" size="5.0" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C1" initialConcentration="10.0"/>
      <species id="B" compartment="C2" initialConcentration="0.0"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="0.5" constant="true"/>
      <parameter id="k2" value="0.4" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r_ab" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k1</ci><ci>A</ci></apply>
        </math></kineticLaw>
      </reaction>
      {leak_xml}
    </listOfReactions>
  </model>
</sbml>"""


def _make_modifier_chain_sbml(include_mod_edge: bool = True) -> str:
    mod_block = "<listOfModifiers><modifierSpeciesReference species=\"E\"/></listOfModifiers>" if include_mod_edge else ""
    kl_math = (
        "<apply><times/><ci>k1</ci><ci>A</ci><ci>E</ci></apply>"
        if include_mod_edge
        else "<apply><times/><ci>k1</ci><ci>A</ci></apply>"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="mod_chain_test">
    <listOfCompartments><compartment id="C" size="1.0" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialConcentration="5.0"/>
      <species id="B" compartment="C" initialConcentration="0.0"/>
      <species id="E" compartment="C" initialConcentration="1.0"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k1" value="0.3" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1"/></listOfProducts>
        {mod_block}
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">{kl_math}</math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""


def test_source_only_inventory_and_blind_seals():
    inv = audit_source_only_inventory(verify_sha256=True)
    assert inv["exact_source_inventory_match"] is True
    assert inv["dev_and_sealed_zero_bytes_on_disk"] is True
    assert inv["source_count"] == 35
    assert inv["reserved_dev_count"] == 45
    assert inv["reserved_sealed_small_count"] == 57
    assert inv["reserved_sealed_large_undownloaded"] == 213


def test_multicompartment_amount_conservation_exactness_and_refutation():
    sed = SedmlSpec(0.0, 0.0, 10.0, 100)
    closed_xml = _make_two_compartment_conservation_sbml(include_leak=False)
    leaking_xml = _make_two_compartment_conservation_sbml(include_leak=True)

    tr_closed = simulate_sbml(closed_xml, sed)
    c_sound = certify_stoichiometric_conservation_cliff(closed_xml, [tr_closed])
    assert c_sound["applicable"] is True and c_sound["refuted"] is False and c_sound["nullspace_dim"] == 1

    tr_leak = simulate_sbml(leaking_xml, sed)
    c_ref = certify_stoichiometric_conservation_cliff(closed_xml, [tr_leak])
    assert c_ref["refuted"] is True and c_ref["num_multi_species_violations"] == 1
    assert set(c_ref["multi_species_violations"][0]["support_species"]) == {"A", "B"}
    assert certify_stoichiometric_conservation_cliff(leaking_xml, [tr_leak])["refuted"] is False


def test_causal_cone_catches_missing_modifier_and_respects_truth():
    sed = SedmlSpec(0.0, 0.0, 10.0, 100)
    true_xml = _make_modifier_chain_sbml(include_mod_edge=True)
    wrong_xml = _make_modifier_chain_sbml(include_mod_edge=False)

    base = simulate_sbml(true_xml, sed)
    pert_E = simulate_sbml(true_xml, sed, initial_conc_overrides={"E": 3.0})

    assert certify_perturbation_causal_cone_cliff(true_xml, base, [("E", pert_E)])["refuted"] is False
    assert certify_stoichiometric_conservation_cliff(wrong_xml, [base, pert_E])["refuted"] is False
    c_wrong = certify_perturbation_causal_cone_cliff(wrong_xml, base, [("E", pert_E)])
    assert c_wrong["refuted"] is True
    missing_pairs = {(p["perturbed_source"], p["affected_target"]) for p in c_wrong["missing_causal_paths"]}
    assert ("E", "A") in missing_pairs and ("E", "B") in missing_pairs

    diag = diagnose_observability_ambiguity([base, pert_E], target_species="A", view_species=["A"])
    assert diag["is_hard_veto"] is False and diag["flagged"] is True


def test_fixed_perturbation_evaluator_and_smape_rms_p0_regressions():
    """Regressions for P0-7 (initialTime<outputStartTime), P0-8 ([0,1] SMAPE), P0-9 (empty RMS=0), P0-10 (bad XML)."""
    # P0-8: exact [0, 1] SMAPE including 0 vs 1e-13 -> 1.0, and 0 vs 0 -> 0.0
    assert compute_trajectory_smape({"A": np.array([0.0])}, {"A": np.array([1e-13])}) == 1.0
    assert compute_trajectory_smape({"A": np.array([0.0])}, {"A": np.array([0.0])}) == 0.0
    assert abs(compute_trajectory_smape({"A": np.array([1.0])}, {"A": np.array([3.0])}) - 0.5) < 1e-12

    # P0-9: empty target returns precision=recall=f1=0.0 matching upstream SciGym
    true_xml = _make_modifier_chain_sbml(include_mod_edge=True)
    rms_empty = evaluate_reaction_recovery(true_xml, true_xml, true_xml)
    assert rms_empty["rms_with_modifiers"]["f1"] == 0.0
    assert rms_empty["rms_without_modifiers"]["f1"] == 0.0

    # P0-10: unparseable XML returns pred_runnable=False, SMAPE=1.0 cleanly without raising!
    sed = SedmlSpec(0.0, 0.0, 10.0, 100)
    bad_ev = evaluate_candidate_sbml(true_xml, _make_modifier_chain_sbml(False), "<not valid xml", sed, n_heldout_perts=2)
    assert bad_ev["pred_runnable"] is False
    assert bad_ev["observe_smape"] == 1.0 and bad_ev["heldout_perturb_smape"] == 1.0

    # Fixed perturbed-truth evaluator catches baseline-matching fake model
    fake_xml = _make_modifier_chain_sbml(include_mod_edge=False)
    ev = evaluate_candidate_sbml(true_xml, fake_xml, fake_xml, sed, n_heldout_perts=4)
    assert ev["observe_smape"] < 1e-6 and ev["heldout_perturb_smape"] > 0.02

    # P0-7: SED-ML initialTime=0 < outputStartTime=5 advances state before t=5!
    decay_xml = _make_two_compartment_conservation_sbml(include_leak=False)
    sed_delay = SedmlSpec(0.0, 5.0, 10.0, 50)
    tr_d = simulate_sbml(decay_xml, sed_delay)
    assert abs(tr_d["time"][0] - 5.0) < 1e-9
    # A(t) = 10 * exp(-0.5 * 5) ≈ 0.82085 (NOT untouched 10.0!)
    assert abs(tr_d["amount"]["A"][0] - 10.0 * np.exp(-2.5)) < 1e-3


def test_codex_p0_1_to_6_soundness_regressions():
    """Regressions for P0-1 (conversionFactor/IA stoich), P0-2 (1e-11 stoich), P0-3 (1e-7 stoich), P0-4/5/6 (causal graph)."""
    sed = SedmlSpec(0.0, 0.0, 5.0, 50)

    # P0-1: L3 conversionFactor excludes species cleanly -> 0 false vetoes!
    cf_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="cf_test">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialAmount="10" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false" conversionFactor="cfB"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="cfB" value="2" constant="true"/>
      <parameter id="k1" value="0.5" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false" fast="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k1</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    tr_cf = simulate_sbml(cf_xml, sed)
    assert certify_stoichiometric_conservation_cliff(cf_xml, [tr_cf])["refuted"] is False

    # P0-2: Tiny nonzero stoichiometry 1e-11 with large flux 1e11 MUST NOT invent a false invariant!
    tiny_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="tiny_stoich">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true"/></listOfSpecies>
    <listOfParameters><parameter id="v" value="1e11" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfProducts><speciesReference species="A" stoichiometry="1e-11"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>v</ci></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    tr_tiny = simulate_sbml(tiny_xml, sed)
    assert certify_stoichiometric_conservation_cliff(tiny_xml, [tr_tiny])["refuted"] is False

    # P0-2b: Even 1e-16 stoichiometry with 1e16 flux MUST NOT invent a nullspace invariant (exact rational RREF!)
    tiny16_xml = tiny_xml.replace('stoichiometry="1e-11"', 'stoichiometry="1e-16"').replace('value="1e11"', 'value="1e16"')
    tr_tiny16 = simulate_sbml(tiny16_xml, sed)
    assert certify_stoichiometric_conservation_cliff(tiny16_xml, [tr_tiny16])["refuted"] is False

    # P0-3: A -> 1e-7 B with A(0)=1e7 MUST NOT truncate weight A and falsely veto!
    scale_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="scale_stoich">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialAmount="1e7" hasOnlySubstanceUnits="true"/>
      <species id="B" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k" value="1.0" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1e-7"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    tr_scale = simulate_sbml(scale_xml, sed)
    assert certify_stoichiometric_conservation_cliff(scale_xml, [tr_scale])["refuted"] is False

    # P0-4: Reaction-ID dependency (r2 reads r1 rate) MUST create U -> B edge!
    rid_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="rxn_id_dep">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialConcentration="1"/>
      <species id="X" compartment="C" initialConcentration="0"/>
      <species id="B" compartment="C" initialConcentration="0"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfProducts><speciesReference species="X" stoichiometry="1"/></listOfProducts>
        <listOfModifiers><modifierSpeciesReference species="U"/></listOfModifiers>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>U</ci></math></kineticLaw>
      </reaction>
      <reaction id="r2" reversible="false">
        <listOfProducts><speciesReference species="B" stoichiometry="1"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>r1</ci></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    assert parse_sbml_structure(rid_xml)["dependency_graph"].has_edge("U", "B")

    # P0-5 & P0-6: Order-independent events, delay/priority, AND compartment event coupling -> U -> B edge!
    ev_comp_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="ev_comp_dep">
    <listOfCompartments><compartment id="C1" size="1" constant="true"/><compartment id="C2" size="1" constant="false"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C1" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C2" initialConcentration="1" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="p_late" value="1" constant="false"/></listOfParameters>
    <listOfEvents>
      <event id="e_early" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><gt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><cn>1</cn></apply></math></trigger>
        <listOfEventAssignments><eventAssignment variable="C2"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>p_late</ci></math></eventAssignment></listOfEventAssignments>
      </event>
      <event id="e_late" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><gt/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><cn>0.5</cn></apply></math></trigger>
        <delay><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>U</ci></math></delay>
        <listOfEventAssignments><eventAssignment variable="p_late"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>2</cn></math></eventAssignment></listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    assert parse_sbml_structure(ev_comp_xml)["dependency_graph"].has_edge("U", "B")

    # InitialAssignment-driven conversionFactor controlled by U MUST create U -> B edge in causal graph!
    cf_causal_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="cf_causal">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false" conversionFactor="cf_b"/>
    </listOfSpecies>
    <listOfParameters><parameter id="cf_b" value="1" constant="true"/></listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="cf_b"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci>U</ci></math></initialAssignment>
    </listOfInitialAssignments>
    <listOfReactions>
      <reaction id="r1" reversible="false" fast="false">
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    assert parse_sbml_structure(cf_causal_xml)["dependency_graph"].has_edge("U", "B")


def test_sindy_nonunit_compartment_volume_alignment_and_separatrix_0435():
    """Verifies P1-2 (V=5 conversion recovers exact rate ~0.5, SMAPE < 0.05) & BIOMD0000000435 abstention."""
    # P1-2: V=5 compartment conversion A -> B with rate 0.5 * [A]
    v5_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="v5_test">
    <listOfCompartments><compartment id="C" size="5.0" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialConcentration="4.0"/>
      <species id="B" compartment="C" initialConcentration="0.0"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k1" value="0.5" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="r_ab" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k1</ci><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    sed = SedmlSpec(0.0, 0.0, 10.0, 100)
    doc = libsbml.readSBMLFromString(v5_xml)
    doc.getModel().removeReaction("r_ab")
    partial_xml = libsbml.writeSBMLToString(doc)
    base = simulate_sbml(v5_xml, sed)
    p1 = simulate_sbml(v5_xml, sed, initial_conc_overrides={"A": 6.0})
    out = run_classical_sindy_challenger(partial_xml, sed, [base, p1], max_new_rxns=4, pert_overrides=[{"A": 6.0}], polish_ode=True)
    ev = evaluate_candidate_sbml(v5_xml, partial_xml, out["pred_xml"], sed, n_heldout_perts=3)
    assert ev["pred_runnable"] is True
    assert ev["observe_smape"] < 0.05 and ev["heldout_perturb_smape"] < 0.05

    # BIOMD0000000435 symmetric toggle-switch separatrix abstains cleanly
    inst = next(x for x in iter_source_instances() if x["model_id"] == "BIOMD0000000435")
    t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
    sed435 = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
    b435 = simulate_sbml(t_xml, sed435)
    jit = estimate_trajectory_numerical_jitter(t_xml, sed435, b435)
    pert = simulate_sbml(t_xml, sed435, initial_conc_overrides={"id_9z5o": 1.0})
    pjit = {"id_9z5o": estimate_trajectory_numerical_jitter(t_xml, sed435, pert, initial_conc_overrides={"id_9z5o": 1.0})}
    c_causal = certify_perturbation_causal_cone_cliff(t_xml, b435, [("id_9z5o", pert)], species_numerical_jitter=jit, pert_numerical_jitters=pjit)
    assert c_causal["refuted"] is False and len(c_causal["abstained_unstable_species"]) >= 2


def test_codex_r2_p0_and_p1_regressions():
    """Verifies all 6 R2 P0s (L1 denom, exact Fraction accum, tied events, windowed event, SMAPE overflow, invalid XML) & P1s."""
    # R2 P0-1: SBML Level 1 stoichiometric denominator (A -> 1/2 B) MUST NOT falsely veto!
    l1_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level1" level="1" version="2">
  <model name="l1_denom">
    <listOfCompartments><compartment name="C" volume="1"/></listOfCompartments>
    <listOfSpecies>
      <species name="A" compartment="C" initialAmount="10"/>
      <species name="B" compartment="C" initialAmount="0"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction name="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" denominator="2"/></listOfProducts>
        <kineticLaw formula="2"/>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    sed1 = SedmlSpec(0.0, 0.0, 1.0, 20)
    tr_l1 = simulate_sbml(l1_xml, sed1)
    assert certify_stoichiometric_conservation_cliff(l1_xml, [tr_l1])["refuted"] is False

    # R2 P0-2: Exact Fraction accumulation on A -> 1e-16 A + A + 1e-16 B at flux 1e16 (zero float64 cancellation!)
    cancel_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="cancel_stoich">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts>
          <speciesReference species="A" stoichiometry="1e-16" constant="true"/>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
          <speciesReference species="B" stoichiometry="1e-16" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1e16</cn></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    t_arr = np.linspace(0.0, 1.0, 21)
    analytic_traj = {"time": t_arr, "floating_species": ["A", "B"], "amount": {"A": t_arr.copy(), "B": t_arr.copy()}, "conc": {"A": t_arr.copy(), "B": t_arr.copy()}}
    rr_cancel_traj = simulate_sbml(cancel_xml, sed1)
    assert certify_stoichiometric_conservation_cliff(cancel_xml, [analytic_traj])["refuted"] is False
    assert certify_stoichiometric_conservation_cliff(cancel_xml, [rr_cancel_traj])["refuted"] is False

    # R4 P0-2: (eps, eps, 1) vs (1, eps, eps) at eps=2^-53, flux=1e16 -> excluded by universal float64 guard -> 0 false vetoes!
    eps = repr(2.0 ** -53)
    eps_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="eps_cancel">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialAmount="4" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants>
          <speciesReference species="A" stoichiometry="{eps}" constant="true"/>
          <speciesReference species="A" stoichiometry="{eps}" constant="true"/>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="A" stoichiometry="1" constant="true"/>
          <speciesReference species="A" stoichiometry="{eps}" constant="true"/>
          <speciesReference species="A" stoichiometry="{eps}" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1e16</cn></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    tr_eps = simulate_sbml(eps_xml, sed1)
    assert certify_stoichiometric_conservation_cliff(eps_xml, [tr_eps])["refuted"] is False

    # R2 P0-3: Simultaneous equal-priority events MUST abstain cleanly (0% false causal veto!)
    tie_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="tie_ev">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfEvents>
      <event id="e1" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><cn>0.5</cn></apply></math></trigger>
        <listOfEventAssignments><eventAssignment variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>2</cn></math></eventAssignment></listOfEventAssignments>
      </event>
      <event id="e2" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><geq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><cn>0.5</cn></apply></math></trigger>
        <listOfEventAssignments><eventAssignment variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>4</cn></math></eventAssignment></listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    b_tie = {"time": t_arr, "floating_species": ["U", "B"], "conc": {"U": np.ones_like(t_arr), "B": np.where(t_arr >= 0.5, 2.0, 0.0)}}
    p_tie = {"time": t_arr, "floating_species": ["U", "B"], "conc": {"U": 2.0 * np.ones_like(t_arr), "B": np.where(t_arr >= 0.5, 4.0, 0.0)}}
    c_tie = certify_perturbation_causal_cone_cliff(tie_xml, b_tie, [("U", p_tie)])
    assert c_tie["refuted"] is False and "B" in c_tie["abstained_unstable_species"]

    # R2 P0-4: Windowed integration [1.5, 3.0] with initialTime=0 MUST catch time==1 event!
    ev_win_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="ev_win">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="B" compartment="C" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfEvents>
      <event id="e1" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><cn>1</cn></apply></math></trigger>
        <listOfEventAssignments><eventAssignment variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>3</cn></math></eventAssignment></listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    sed_win = SedmlSpec(0.0, 1.5, 3.0, 15)
    tr_win = simulate_sbml(ev_win_xml, sed_win)
    assert np.allclose(tr_win["conc"]["B"], 3.0, atol=1e-6)
    no_ev_doc = libsbml.readSBMLFromString(ev_win_xml)
    no_ev_doc.getModel().removeEvent("e1")
    ev_no_ev = evaluate_candidate_sbml(ev_win_xml, ev_win_xml, libsbml.writeSBMLToString(no_ev_doc), sed_win, n_heldout_perts=1)
    assert abs(ev_no_ev["observe_smape"] - 0.5) < 1e-5

    # R2 P0-4b: Off-grid interior event `time == 1.53125` inside `[1.5, 3.0]` MUST be caught too!
    ev_in_xml = ev_win_xml.replace("<cn>1</cn>", "<cn>1.53125</cn>")
    tr_in = simulate_sbml(ev_in_xml, sed_win)
    assert tr_in["conc"]["B"][0] == 1.0 and np.allclose(tr_in["conc"]["B"][1:], 3.0, atol=1e-6)
    ev_in_miss = evaluate_candidate_sbml(ev_in_xml, ev_in_xml, libsbml.writeSBMLToString(no_ev_doc), sed_win, n_heldout_perts=1)
    assert abs(ev_in_miss["observe_smape"] - (15.0 / 16.0) * 0.5) < 1e-5 and ev_in_miss["heldout_perturb_smape"] > 0.2

    # R4 P0-4a: Distinct equality breakpoint `1.625000000001` near grid point `1.625` MUST NOT be fuzzy-dropped!
    sed_12 = SedmlSpec(1.5, 1.5, 3.0, 12)  # dt = 0.125 -> grid includes 1.625
    ev_near_xml = ev_win_xml.replace("<cn>1</cn>", "<cn>1.625000000001</cn>")
    tr_near = simulate_sbml(ev_near_xml, sed_12)
    assert tr_near["conc"]["B"][0] == 1.0 and tr_near["conc"]["B"][1] == 1.0 and np.allclose(tr_near["conc"]["B"][2:], 3.0, atol=1e-6)
    ev_near_miss = evaluate_candidate_sbml(ev_near_xml, ev_near_xml, libsbml.writeSBMLToString(no_ev_doc), sed_12, n_heldout_perts=1)
    assert ev_near_miss["observe_smape"] > 0.35 and ev_near_miss["heldout_perturb_smape"] > 0.2

    # R4 P0-4b: Constant parameter `when` overwritten by InitialAssignment (2.03125 -> 1.53125) MUST fire at 1.53125!
    ev_ia_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="ev_ia">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="B" compartment="C" initialAmount="1" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="when" value="2.03125" constant="true"/></listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="when"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1.53125</cn></math></initialAssignment>
    </listOfInitialAssignments>
    <listOfEvents>
      <event id="e1" useValuesFromTriggerTime="true">
        <trigger initialValue="true" persistent="true"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><eq/><csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol><ci>when</ci></apply></math></trigger>
        <listOfEventAssignments><eventAssignment variable="B"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>3</cn></math></eventAssignment></listOfEventAssignments>
      </event>
    </listOfEvents>
  </model>
</sbml>"""
    tr_ia_ev = simulate_sbml(ev_ia_xml, sed_win)
    assert tr_ia_ev["conc"]["B"][0] == 1.0 and np.allclose(tr_ia_ev["conc"]["B"][1:], 3.0, atol=1e-6)
    ev_ia_miss = evaluate_candidate_sbml(ev_ia_xml, ev_ia_xml, libsbml.writeSBMLToString(no_ev_doc), sed_win, n_heldout_perts=1)
    assert abs(ev_ia_miss["observe_smape"] - (15.0 / 16.0) * 0.5) < 1e-5 and ev_ia_miss["heldout_perturb_smape"] > 0.2

    # R2 P0-5: Overflow-safe SMAPE at 1e308 / +/-9e307 (no 0.0 underflow, no NaN!)
    s_pos = compute_trajectory_smape({"x": np.array([1e308])}, {"x": np.array([9e307])})
    s_neg = compute_trajectory_smape({"x": np.array([1e308])}, {"x": np.array([-9e307])})
    assert abs(s_pos - (0.1 / 1.9)) < 1e-6
    assert np.isfinite(s_neg) and abs(s_neg - 1.0) < 1e-6

    # R2 P0-6: Invalid SBML attribute `reversible="banana"` MUST return pred_runnable=False, F1=0, SMAPE=1!
    good_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="good_m">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="C" initialConcentration="2"/></listOfSpecies>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>0.5</cn><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    bad_attr_xml = good_xml.replace('reversible="false"', 'reversible="banana"')
    ev_bad = evaluate_candidate_sbml(good_xml, good_xml, bad_attr_xml, sed1, n_heldout_perts=1)
    assert ev_bad["pred_runnable"] is False
    assert ev_bad["rms_with_modifiers"]["f1"] == 0.0
    assert ev_bad["observe_smape"] == 1.0 and ev_bad["heldout_perturb_smape"] == 1.0

    # R2 P0-6b: Overdetermined SBML (error 10601: assignmentRule + algebraicRule on same variable) MUST return F1=0, runnable=False!
    overdet_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="overdet_m">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies><species id="A" compartment="C" initialConcentration="2"/></listOfSpecies>
    <listOfRules>
      <assignmentRule variable="A"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>2</cn></math></assignmentRule>
      <algebraicRule><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><ci>A</ci><cn>2</cn></apply></math></algebraicRule>
    </listOfRules>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>0.5</cn><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    good_partial_doc = libsbml.readSBMLFromString(good_xml)
    good_partial_doc.getModel().removeReaction("r1")
    ev_overdet = evaluate_candidate_sbml(good_xml, libsbml.writeSBMLToString(good_partial_doc), overdet_xml, sed1, n_heldout_perts=1)
    assert ev_overdet["pred_runnable"] is False
    assert ev_overdet["rms_with_modifiers"]["f1"] == 0.0 and ev_overdet["rms_without_modifiers"]["f1"] == 0.0
    assert ev_overdet["observe_smape"] == 1.0 and ev_overdet["heldout_perturb_smape"] == 1.0

    # R2 P1-4b: L3V2 SINDy build succeeds cleanly without `setFast` rc=-2!
    l3v2_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="l3v2_m">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="C" initialConcentration="4" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>0.5</cn><ci>A</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    l3v2_doc = libsbml.readSBMLFromString(l3v2_xml)
    l3v2_doc.getModel().removeReaction("r1")
    l3v2_partial = libsbml.writeSBMLToString(l3v2_doc)
    b_l3v2 = simulate_sbml(l3v2_xml, sed1)
    out_l3v2 = run_classical_sindy_challenger(l3v2_partial, sed1, [b_l3v2], max_new_rxns=2, pert_overrides=[], polish_ode=True)
    assert out_l3v2["num_added"] >= 1
    assert evaluate_candidate_sbml(l3v2_xml, l3v2_partial, out_l3v2["pred_xml"], sed1, n_heldout_perts=1)["observe_smape"] < 0.05

    # R2 P1-1, P1-3, P1-4: Retained reactions + pre-existing `k_sindy_0` untouched + species named `avogadro`!
    avo_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="avo_m">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="avogadro" compartment="C" initialConcentration="4" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="C" initialConcentration="0" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters><parameter id="k_sindy_0" value="0.2" constant="true"/></listOfParameters>
    <listOfReactions>
      <reaction id="r_keep" reversible="false" fast="false">
        <listOfReactants><speciesReference species="avogadro" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>k_sindy_0</ci><ci>avogadro</ci></apply></math></kineticLaw>
      </reaction>
      <reaction id="r_miss" reversible="false" fast="false">
        <listOfReactants><speciesReference species="avogadro" stoichiometry="1" constant="true"/></listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>0.8</cn><ci>avogadro</ci></apply></math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""
    avo_doc = libsbml.readSBMLFromString(avo_xml)
    avo_doc.getModel().removeReaction("r_miss")
    avo_partial = libsbml.writeSBMLToString(avo_doc)
    sed_avo = SedmlSpec(0.0, 0.0, 5.0, 50)
    b_avo = simulate_sbml(avo_xml, sed_avo)
    out_avo = run_classical_sindy_challenger(avo_partial, sed_avo, [b_avo], max_new_rxns=4, pert_overrides=[], polish_ode=True)
    res_doc = libsbml.readSBMLFromString(out_avo["pred_xml"])
    assert abs(res_doc.getModel().getParameter("k_sindy_0").getValue() - 0.2) < 1e-12
    ev_avo = evaluate_candidate_sbml(avo_xml, avo_partial, out_avo["pred_xml"], sed_avo, n_heldout_perts=2)
    assert ev_avo["pred_runnable"] is True and ev_avo["observe_smape"] < 0.05
