"""Offline unit & mutant soundness tests for Hegel v2 SciGym Kill-Screen harness."""

import libsbml
import numpy as np
import pytest

from hegel_v2_scigym.datasets import audit_source_only_inventory, iter_source_instances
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
    """
    Constructs a 2-compartment SBML model with UNEQUAL volumes (V1=1.0, V2=5.0):
      A (in V1) -> B (in V2) with rate k1 * A
      Optionally adds leak B -> (degradation) with rate k2 * B.
    Physical AMOUNT n_A + n_B = V1*[A] + V2*[B] is EXACTLY conserved when include_leak=False,
    even though concentration [A] + [B] is NOT conserved!
    """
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
    """
    3-species model: E catalyzes A -> B via rate k1 * A * E (when include_mod_edge=True).
    When include_mod_edge=False, rate is k1 * A (stoichiometry A -> B unchanged, E disconnected!).
    """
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

    # 1. On true closed 2-compartment data (V1=1, V2=5): amount conservation MUST NOT falsely veto!
    tr_closed = simulate_sbml(closed_xml, sed)
    c_sound = certify_stoichiometric_conservation_cliff(closed_xml, [tr_closed])
    assert c_sound["applicable"] is True
    assert c_sound["refuted"] is False
    assert c_sound["nullspace_dim"] == 1

    # 2. On leaking ground-truth data: closed hypothesis MUST be refuted by multi-species conservation cliff!
    tr_leak = simulate_sbml(leaking_xml, sed)
    c_ref = certify_stoichiometric_conservation_cliff(closed_xml, [tr_leak])
    assert c_ref["refuted"] is True
    assert c_ref["num_multi_species_violations"] == 1
    assert set(c_ref["multi_species_violations"][0]["support_species"]) == {"A", "B"}

    # 3. Ground truth leaking model MUST pass conservation check cleanly (0 false vetoes!)
    c_leak_sound = certify_stoichiometric_conservation_cliff(leaking_xml, [tr_leak])
    assert c_leak_sound["refuted"] is False


def test_causal_cone_catches_missing_modifier_and_respects_truth():
    sed = SedmlSpec(0.0, 0.0, 10.0, 100)
    true_xml = _make_modifier_chain_sbml(include_mod_edge=True)
    wrong_xml = _make_modifier_chain_sbml(include_mod_edge=False)

    base = simulate_sbml(true_xml, sed)
    pert_E = simulate_sbml(true_xml, sed, initial_conc_overrides={"E": 3.0})

    # Ground truth MUST NOT be vetoed!
    c_true = certify_perturbation_causal_cone_cliff(true_xml, base, [("E", pert_E)])
    assert c_true["refuted"] is False

    # Wrong model (missing modifier E) has exact stoichiometry -> Conservation PASSES, Causal-Cone REFUTES!
    assert certify_stoichiometric_conservation_cliff(wrong_xml, [base, pert_E])["refuted"] is False
    c_wrong = certify_perturbation_causal_cone_cliff(wrong_xml, base, [("E", pert_E)])
    assert c_wrong["refuted"] is True
    missing_pairs = {(p["perturbed_source"], p["affected_target"]) for p in c_wrong["missing_causal_paths"]}
    assert ("E", "A") in missing_pairs and ("E", "B") in missing_pairs

    # Soft observability ambiguity diagnostic also flags missing modifier E on view=["A"]!
    diag = diagnose_observability_ambiguity([base, pert_E], target_species="A", view_species=["A"])
    assert diag["is_hard_veto"] is False
    assert diag["flagged"] is True


def test_fixed_perturbation_evaluator_catches_wrong_perturbed_dynamics():
    """Regression test against upstream SciGym's `self.true_traj` bug!"""
    sed = SedmlSpec(0.0, 0.0, 10.0, 100)
    true_xml = _make_modifier_chain_sbml(include_mod_edge=True)
    # Construct a model matching baseline (where E=1.0 -> k1*A*1 == k1*A!) PERFECTLY, yet failing when E is perturbed!
    fake_base_match_xml = _make_modifier_chain_sbml(include_mod_edge=False)

    ev = evaluate_candidate_sbml(true_xml, fake_base_match_xml, fake_base_match_xml, sed, n_heldout_perts=4)
    # Baseline observe matches identically (SMAPE == 0.0), YET held-out perturbations MUST catch the error (> 0.05)!
    assert ev["observe_smape"] < 1e-6
    assert ev["heldout_perturb_smape"] > 0.05


def test_separatrix_bistable_biomodel_0435_abstains_soundly():
    """Verifies BIOMD0000000435 symmetric toggle-switch separatrix abstains cleanly with 0 false vetoes."""
    inst = next(x for x in iter_source_instances() if x["model_id"] == "BIOMD0000000435")
    t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
    sed = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
    base = simulate_sbml(t_xml, sed)
    jit = estimate_trajectory_numerical_jitter(t_xml, sed, base)
    pert = simulate_sbml(t_xml, sed, initial_conc_overrides={"id_9z5o": 1.0})
    c_causal = certify_perturbation_causal_cone_cliff(t_xml, base, [("id_9z5o", pert)], species_numerical_jitter=jit)
    assert c_causal["refuted"] is False
    assert len(c_causal["abstained_unstable_species"]) >= 2


def test_initial_assignment_causal_dependency_and_sindy_smoke():
    """Verifies InitialAssignment dependencies appear in dependency graph G and SINDy challenger runs cleanly."""
    from hegel_v2_scigym.native_sindy_challenger import run_classical_sindy_challenger

    ia_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="ia_test">
    <listOfCompartments><compartment id="C" size="1.0" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialConcentration="2.0"/>
      <species id="V" compartment="C" initialConcentration="0.0"/>
    </listOfSpecies>
    <listOfInitialAssignments>
      <initialAssignment symbol="V">
        <math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><cn>3.0</cn><ci>U</ci></apply></math>
      </initialAssignment>
    </listOfInitialAssignments>
  </model>
</sbml>"""
    st = parse_sbml_structure(ia_xml)
    assert st["dependency_graph"].has_edge("U", "V")

    # Smoke test SINDy challenger + ODE polish on simple 2-species A -> B decay!
    sed = SedmlSpec(0.0, 0.0, 5.0, 50)
    truth_xml = _make_two_compartment_conservation_sbml(include_leak=False)
    doc = libsbml.readSBMLFromString(truth_xml)
    doc.getModel().removeReaction("r_ab")
    partial_xml = libsbml.writeSBMLToString(doc)
    base = simulate_sbml(truth_xml, sed)
    p1 = simulate_sbml(truth_xml, sed, initial_conc_overrides={"A": 15.0})
    out = run_classical_sindy_challenger(partial_xml, sed, [base, p1], max_new_rxns=4, pert_overrides=[{"A": 15.0}], polish_ode=True)
    assert out["num_added"] >= 1
    ev = evaluate_candidate_sbml(truth_xml, partial_xml, out["pred_xml"], sed, n_heldout_perts=2)
    assert ev["pred_runnable"] is True
    assert ev["observe_smape"] < 0.2

