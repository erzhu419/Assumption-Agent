"""
Hegel v2 SciGym — Clock 5-12 Pre-Pilot-10 Engineering Closure Unit Tests.

Verifies ALL 5 mandatory release closures from `03_web_diagnosis.md` Section 5:
  1. True Hard T- Gate: ZERO finite witness ranking penalty; a better-fitting refuted candidate
     loses to a worse-fitting eligible candidate EVEN AFTER polishing; post-polish violations are
     rejected; and when all candidates are refuted, hard-T- arms explicitly abstain (`pred_xml=None`,
     `abstained=True`, scoring `F1=0.0, SMAPE=1.0`).
  2. Retry P1 & Cache Isolation: failed stiff retry crossing `max_cpu_sec` mid-retry STILL records
     `forward_sims == 2` in BOTH `ExperimentBroker.simulate_candidate` and `run_classical_sindy_challenger`;
     1-slot-left guard blocks stiff retry before attempt 2 runs; `atol` is part of `_sim_cache` key.
  3. Write-Once Lock, Exact Rational Orthogonality, & `subspace_status`: second `lock_submission`
     raises `RuntimeError("Submission already locked")`; `Fraction` orthogonality avoids `1e-12`
     float64 truncation; `subspace_status == "untested"` (`subspace_nonneg_ok is None`) when all
     NNLS cone windows are skipped or `observed_trajs` is absent.
  4. Independent Clock 5-12 Frozen Evaluator: `build_clock5_12_frozen_pilot_panels` uses a fresh
     256-bit secret distinct from Stage 0.5, verifies 10 x 8 effective intervention disjointness
     (realized initial concentrations rounded to `1e-12`), and writes a leak-free public manifest.
  5. Full-Menu Pilot-10 Truth Shadow Audit & Engine-Matched `v2_hard` Controls: `0` conservation and
     `0` causal false vetoes across ALL legal menu actions on Pilot-10, plus prospective active-probe
     pair logging and sharpened donor transport receipts (`also_in_native_dictionary`, `role_mapping`,
     `fitted_executable_hash`, `donor_boost_changed_selection`).
"""

import errno
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import libsbml
import numpy as np
import pytest
import roadrunner

from hegel_v2_scigym.datasets import iter_source_instances
from hegel_v2_scigym.native_sindy_challenger import run_classical_sindy_challenger
from hegel_v2_scigym.protocol_v2 import (
    ExperimentBroker,
    NumericalBudget,
    _load_stage05_commitment_if_present,
    build_clock5_12_frozen_pilot_panels,
    build_frozen_pilot_split_v1,
    canonical_structure_hash,
    generate_fresh_hidden_panel,
    parse_sedml_uniform_timecourse,
    score_locked_submission,
    shadow_check_pilot_action_menu_against_truth,
)
from hegel_v2_scigym.sbml_oracle import SedmlSpec, simulate_sbml
from hegel_v2_scigym.tminus_certificates import (
    certify_perturbation_causal_cone_cliff,
    certify_stoichiometric_conservation_cliff,
    check_edit_bundle_against_witnesses,
)
from hegel_v2_scigym.tplus_transport import (
    compile_typed_reactions_to_sbml,
    export_recipient_bank,
    extract_donor_bank_zero_llm,
)
from hegel_v2_scigym.zero_llm_controls import (
    _evaluate_candidate_on_admitted,
    _polish_candidate_hard_admitted,
    certify_candidate_hard_live,
    polish_and_select_hard_eligible_winner,
    run_classical_sindy_tminus_v2_hard,
    run_zero_token_full_twin_v2_hard,
    select_active_probe_prospective,
)


def _make_three_species_leak_truth_and_partial() -> tuple[str, str, SedmlSpec]:
    """
    Synthetic 3-species system (`U`, `W`, `V` in unit compartment `C`):
      - `partial_xml` has NO reactions (`U(0)=6.0, W(0)=0.0, V(0)=0.0`).
      - `truth_xml` has fast conversion `U -> W` (`k1=0.6`) AND slow leak `W ->` (`k2=0.12`)
        plus regulator-driven synthesis `-> V` catalyzed by `U` (`k3=0.05 * U`).
      - Any candidate with ONLY `U -> W` fits the dominant `(U, W)` dynamics closely,
        EVEN AFTER polishing, yet conserves `U + W` (and isolates `V`), so it is REFUTED
        by `StoichiometricConservationCliff` (`U + W` decays and `V` grows in truth)!
      - An eligible candidate with `U -> W`, `W ->`, and `-> V (mod U)` initialized at poor rates
        has WORSE pre-polish SMAPE (and if `max_nfev=1` or constrained, can even have worse
        post-polish SMAPE on noisy/short grids if under-polished), or we test both `max_nfev` regimes!
    """
    partial_xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="hard_gate_partial">
    <listOfCompartments><compartment id="C" size="1.0" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialConcentration="6.0"/>
      <species id="W" compartment="C" initialConcentration="0.0"/>
      <species id="V" compartment="C" initialConcentration="0.0"/>
    </listOfSpecies>
  </model>
</sbml>"""
    truth_rxns = [
        {"reactants": ["U"], "products": ["W"], "modifiers": [], "rate": 0.6, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["W"], "products": [], "modifiers": [], "rate": 0.08, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": [], "products": ["V"], "modifiers": ["U"], "rate": 0.04, "kinetic_spec": {"kind": "mass_action"}},
    ]
    truth_xml, _ = compile_typed_reactions_to_sbml(partial_xml, truth_rxns)
    sed = SedmlSpec(0.0, 0.0, 6.0, 60)
    return truth_xml, partial_xml, sed


def test_hard_tminus_refuted_loses_even_after_polishing_and_all_refuted_abstains():
    """
    Closure 1 & 4:
      (a) A better-fitting refuted candidate MUST lose to a worse-fitting eligible candidate
          EVEN AFTER polishing (and even when its `train_smape + 0.015 * unsat` would beat the
          eligible candidate under Stage 0.5's old finite penalty!).
      (b) Post-polish re-certification rejects a polish that violates hard T- certificates.
      (c) When all candidates are refuted, hard-T- arms explicitly abstain (`pred_xml=None`,
          `abstained=True`, write-once locked, scoring `F1=0.0, SMAPE=1.0`).
    """
    truth_xml, partial_xml, sed = _make_three_species_leak_truth_and_partial()
    broker = ExperimentBroker(truth_xml, partial_xml, sed, budget=NumericalBudget(max_perts=2))
    broker.get_baseline()
    # Purchase a perturbation on U so causal cone `U ~> V` AND conservation are both active!
    u_act = next(a for a in broker.action_menu if a["species"] == "U")
    broker.request_perturbation(u_act["condition_id"])

    # Build a BETTER-FITTING REFUTED candidate: fits U -> W and -> V (mod U) very accurately,
    # missing ONLY the modest `W ->` leak so `U + W` is conserved in candidate while decaying in truth!
    refuted_rxns = [
        {"reactants": ["U"], "products": ["W"], "modifiers": [], "rate": 0.55, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": [], "products": ["V"], "modifiers": ["U"], "rate": 0.039, "kinetic_spec": {"kind": "mass_action"}},
    ]
    cand_refuted = _evaluate_candidate_on_admitted(broker, refuted_rxns)
    assert cand_refuted is not None
    cert_ref = certify_candidate_hard_live(broker, cand_refuted["xml"])
    assert cert_ref["eligible"] is False and cert_ref["unresolved_cons"] >= 1

    # Build a WORSE-FITTING ELIGIBLE candidate: full-rank stoichiometry `det(S) != 0` (`nullspace_dim == 0`,
    # breaking ALL conservation invariants) and complete causal paths (`U -> W` and `U -> V`),
    # but using wrong-sign `hill_rep` regulation on `-> V` so EVEN AFTER FULL (`max_nfev=16`) POLISHING,
    # its train_smape remains substantially worse than `cand_refuted`!
    eligible_rxns = [
        {"reactants": ["U"], "products": ["W"], "modifiers": [], "rate": 0.25, "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["W"], "products": [], "modifiers": [], "rate": 0.05, "kinetic_spec": {"kind": "mass_action"}},
        {
            "reactants": [],
            "products": ["V"],
            "modifiers": ["U"],
            "rate": 0.2,
            "kinetic_spec": {"kind": "hill_rep", "km2": 1.0, "km_mult": 1.0, "var": "U"},
        },
    ]
    cand_eligible = _evaluate_candidate_on_admitted(broker, eligible_rxns)
    assert cand_eligible is not None
    cert_elig = certify_candidate_hard_live(broker, cand_eligible["xml"])
    assert cert_elig["eligible"] is True

    # Verify pre-polish: refuted candidate fits substantially better (even with old +0.015 soft penalty!)
    assert cand_refuted["train_smape"] + 0.05 < cand_eligible["train_smape"]

    # Run `polish_and_select_hard_eligible_winner` with `polish_refuted_too=True` and full `max_nfev=16`
    # so BOTH candidates get full ODE polishing, refuted STILL has much lower train_smape post-polish,
    # yet eligible WINS!
    sel = polish_and_select_hard_eligible_winner(
        broker,
        [cand_refuted, cand_eligible],
        max_polish=2,
        max_nfev=16,
        polish_refuted_too=True,
    )
    assert sel["winner"] is not None
    assert len(sel["refuted_candidates"]) == 1
    pol_refuted = sel["refuted_candidates"][0]
    winner = sel["winner"]
    assert pol_refuted["eligible"] is False
    assert winner["eligible"] is True
    # Even AFTER polishing, the refuted candidate STILL had strictly better fit (lower train_smape & score),
    # and STILL lost to the eligible candidate!
    assert pol_refuted["train_smape"] + 0.03 < winner["train_smape"]
    assert pol_refuted["score"] + 0.015 < winner["score"]
    assert winner["exec_struct_hash"] == canonical_structure_hash(cand_eligible["xml"])

    # (b) Verify `_polish_candidate_hard_admitted` rejects a post-polish XML that fails hard re-certification
    def _fake_bad_polish(_b, _ent, max_nfev=16):
        spoiled = dict(cand_refuted)
        spoiled["train_smape"] = 0.001
        return spoiled, True

    with patch("hegel_v2_scigym.zero_llm_controls._polish_candidate_training_admitted", side_effect=_fake_bad_polish):
        kept_ent, admitted = _polish_candidate_hard_admitted(broker, cand_eligible, max_nfev=4)
    assert admitted is False
    assert kept_ent["xml"] == cand_eligible["xml"]

    # (c) End-to-end abstention when ALL candidates are refuted in BOTH `v2_hard` comparators!
    panel = generate_fresh_hidden_panel(
        truth_xml, partial_xml, sed, "synth_hard_abstain", secret_salt="synth_test_secret_0123456789abcdef"
    )
    only_refuted_lib = [
        {"reactants": ["U"], "products": ["W"], "modifiers": [], "rpm_key": (("U",), ("W",), ()), "kinetic_spec": {"kind": "mass_action"}},
        {"reactants": ["W"], "products": ["U"], "modifiers": [], "rpm_key": (("W",), ("U",), ()), "kinetic_spec": {"kind": "mass_action"}},
    ]
    with patch("hegel_v2_scigym.zero_llm_controls._build_donor_candidate_library", return_value=only_refuted_lib):
        b_cls = ExperimentBroker(truth_xml, partial_xml, sed, budget=NumericalBudget(max_perts=2))
        out_cls = run_classical_sindy_tminus_v2_hard(b_cls)
        assert out_cls["pred_xml"] is None
        assert out_cls["abstained"] is True
        assert b_cls.locked is True and b_cls.abstained is True and b_cls.locked_submission_xml is None
        sc_cls = score_locked_submission(truth_xml, partial_xml, b_cls.locked_submission_xml, sed, panel)
        assert sc_cls["primary_f1_with_mod"] == 0.0 and sc_cls["primary_heldout_smape"] == 1.0

        empty_bank = {"bank_sha256": "0" * 64, "donor_identities_stripped": True, "morphisms": []}
        b_twin = ExperimentBroker(truth_xml, partial_xml, sed, budget=NumericalBudget(max_perts=2))
        out_twin = run_zero_token_full_twin_v2_hard(b_twin, empty_bank, recipient_family="fam_synth")
        assert out_twin["pred_xml"] is None
        assert out_twin["abstained"] is True
        assert b_twin.locked is True and b_twin.abstained is True and b_twin.locked_submission_xml is None
        sc_twin = score_locked_submission(truth_xml, partial_xml, b_twin.locked_submission_xml, sed, panel)
        assert sc_twin["primary_f1_with_mod"] == 0.0 and sc_twin["primary_heldout_smape"] == 1.0


def test_retry_p1_cpu_crossing_and_one_slot_left_and_atol_cache_key():
    """
    Closure 3:
      (a) Failed stiff retry crossing `max_cpu_sec` mid-retry STILL records `forward_sims == 2`
          in BOTH `ExperimentBroker.simulate_candidate` AND `run_classical_sindy_challenger`.
      (b) With 1 simulation slot left, attempt 1 failure does NOT run stiff retry (`call_count == 1`).
      (c) `atol` is included in `ExperimentBroker.simulate_candidate` cache key.
    """
    truth_xml, partial_xml, sed = _make_three_species_leak_truth_and_partial()
    base_obs = simulate_sbml(truth_xml, sed)

    # (a1) Broker path: attempt 1 raises below CPU cap; attempt 2 crosses CPU cap mid-retry and raises -> forward_sims == 2!
    b_cpu = ExperimentBroker(truth_xml, partial_xml, sed, budget=NumericalBudget(max_forward_sims=10, max_cpu_sec=180.0))
    rr_calls_broker = []

    def _rr_fail_crossing_broker(self_rr, *args, **kwargs):
        rr_calls_broker.append(1)
        if len(rr_calls_broker) == 2:
            # Simulate CPU clock crossing 180s limit DURING attempt 2!
            b_cpu.budget.start_cpu -= 250.0
        raise RuntimeError(f"forced cvode failure on attempt {len(rr_calls_broker)}")

    with patch.object(roadrunner.RoadRunner, "simulate", _rr_fail_crossing_broker):
        res_b = b_cpu.simulate_candidate(truth_xml)
    assert res_b is None
    assert len(rr_calls_broker) == 2
    assert b_cpu.budget.cpu_sec() >= b_cpu.budget.max_cpu_sec
    assert b_cpu.budget.forward_sims == 2

    # (a2) Native SINDy path: attempt 1 raises below CPU cap; attempt 2 crosses CPU cap mid-retry and raises -> forward_sims == 2!
    nat_budget = NumericalBudget(max_forward_sims=10, max_cpu_sec=180.0)
    rr_calls_native = []

    def _rr_fail_crossing_native(self_rr, *args, **kwargs):
        rr_calls_native.append(1)
        if len(rr_calls_native) == 2:
            nat_budget.start_cpu -= 250.0
        raise RuntimeError(f"forced native cvode failure on attempt {len(rr_calls_native)}")

    with patch.object(roadrunner.RoadRunner, "simulate", _rr_fail_crossing_native):
        out_nat = run_classical_sindy_challenger(
            partial_xml,
            sed,
            [base_obs],
            max_new_rxns=2,
            budget=nat_budget,
            struct_hash_fn=canonical_structure_hash,
        )
    assert len(rr_calls_native) == 2
    assert nat_budget.cpu_sec() >= nat_budget.max_cpu_sec
    assert nat_budget.forward_sims == 2
    assert out_nat["pred_xml"] is None and out_nat.get("budget_exhausted") is True

    # (b1) Broker path with ONE simulation slot left: stiff retry MUST NOT run!
    b_1slot = ExperimentBroker(truth_xml, partial_xml, sed, budget=NumericalBudget(max_forward_sims=1, max_cpu_sec=180.0))
    calls_1slot_b = []

    def _rr_always_fail_b(self_rr, *args, **kwargs):
        calls_1slot_b.append(1)
        raise RuntimeError("attempt 1 failure with 1 slot left")

    with patch.object(roadrunner.RoadRunner, "simulate", _rr_always_fail_b):
        assert b_1slot.simulate_candidate(truth_xml) is None
    assert len(calls_1slot_b) == 1
    assert b_1slot.budget.forward_sims == 1

    # (b2) Native SINDy path with ONE simulation slot left: stiff retry MUST NOT run!
    nat_1slot = NumericalBudget(max_forward_sims=1, max_cpu_sec=180.0)
    calls_1slot_n = []

    def _rr_always_fail_n(self_rr, *args, **kwargs):
        calls_1slot_n.append(1)
        raise RuntimeError("native attempt 1 failure with 1 slot left")

    with patch.object(roadrunner.RoadRunner, "simulate", _rr_always_fail_n):
        out_n1 = run_classical_sindy_challenger(
            partial_xml,
            sed,
            [base_obs],
            max_new_rxns=2,
            budget=nat_1slot,
            struct_hash_fn=canonical_structure_hash,
        )
    assert len(calls_1slot_n) == 1
    assert nat_1slot.forward_sims == 1
    assert out_n1["pred_xml"] is None

    # (c) `atol` is part of `ExperimentBroker.simulate_candidate` cache key!
    b_cache = ExperimentBroker(truth_xml, partial_xml, sed, budget=NumericalBudget(max_forward_sims=10))
    s1 = b_cache.simulate_candidate(truth_xml, max_points=31, rtol=1e-6, atol=1e-10)
    assert s1 is not None and b_cache.budget.forward_sims == 1
    s2 = b_cache.simulate_candidate(truth_xml, max_points=31, rtol=1e-6, atol=1e-10)
    assert s2 is s1 and b_cache.budget.forward_sims == 1
    s3 = b_cache.simulate_candidate(truth_xml, max_points=31, rtol=1e-6, atol=1e-12)
    assert s3 is not None and b_cache.budget.forward_sims == 2


def test_write_once_lock_exact_rational_orthogonality_and_untested_subspace():
    """
    Closures 2, 3, & 4:
      (a) `ExperimentBroker.lock_submission` is strictly write-once for both XML and `None` abstention.
      (b) `check_edit_bundle_against_witnesses` uses exact `Fraction` weights (catching `10^-13` breaks
          that float64 `1e-12` missed, while preserving exact `3:2` rational orthogonality).
      (c) `subspace_status == "untested"` and `subspace_nonneg_ok is None` when all windows are skipped
          or `observed_trajs` is absent.
    """
    truth_xml, partial_xml, sed = _make_three_species_leak_truth_and_partial()

    # (a) Write-once lock with XML string
    b1 = ExperimentBroker(truth_xml, partial_xml, sed)
    rec1 = b1.lock_submission(partial_xml)
    assert b1.locked is True and b1.abstained is False
    assert b1.locked_submission_sha256 is not None and len(b1.locked_submission_sha256) == 64
    assert rec1["locked_submission_sha256"] == b1.locked_submission_sha256
    assert isinstance(b1.locked_budget_receipt, dict)
    with pytest.raises(RuntimeError, match="Submission already locked"):
        b1.lock_submission(truth_xml)
    with pytest.raises(RuntimeError, match="Submission already locked"):
        b1.lock_submission(None)

    # Write-once lock with explicit abstention (`None`)
    b2 = ExperimentBroker(truth_xml, partial_xml, sed)
    rec2 = b2.lock_submission(None)
    assert b2.locked is True and b2.abstained is True
    assert b2.locked_submission_xml is None and b2.locked_submission_sha256 is None
    assert rec2["abstained"] is True
    with pytest.raises(RuntimeError, match="Submission already locked"):
        b2.lock_submission(partial_xml)

    # (b) Exact rational orthogonality vs `1e-12` float64 threshold
    tiny_cons_cert = {
        "refuted": True,
        "violated_invariants": [
            {
                "kind": "multi_species_conservation",
                "support_species": ["U", "W"],
                "weights": [1.0, 1e-13],
                "rational_weights": ["1", "1/10000000000000"],
            }
        ],
    }
    # Edit `W ->` changes `W` by -1 -> exact inner product is `-1/10^13 != 0` (float64 `<= 1e-12` would miss this!)
    chk_tiny_break = check_edit_bundle_against_witnesses(
        partial_xml,
        [{"reactants": ["W"], "products": [], "modifiers": []}],
        cons_cert=tiny_cons_cert,
        causal_cert=None,
        observed_trajs=None,
    )
    assert chk_tiny_break["cons_existential_ok"] is True
    assert chk_tiny_break["hard_feasible"] is True

    # Exact rational orthogonality: invariant `(1/3)*U + (1/2)*W`, edit `3 U -> 2 W` has `-3*(1/3) + 2*(1/2) == 0`!
    rat_cons_cert = {
        "refuted": True,
        "violated_invariants": [
            {
                "kind": "multi_species_conservation",
                "support_species": ["U", "W"],
                "weights": [1.0 / 3.0, 0.5],
                "rational_weights": ["1/3", "1/2"],
            }
        ],
    }
    chk_exact_orth = check_edit_bundle_against_witnesses(
        partial_xml,
        [{"reactants": [("U", 3)], "products": [("W", 2)], "modifiers": []}],
        cons_cert=rat_cons_cert,
        causal_cert=None,
        observed_trajs=None,
    )
    assert chk_exact_orth["cons_existential_ok"] is False
    assert chk_exact_orth["hard_feasible"] is False

    # (c) `subspace_status == "untested"` when `observed_trajs` absent OR all 3 windows `(0, mid), (mid, T-1), (0, T-1)` skipped!
    assert chk_tiny_break["subspace_status"] == "untested"
    assert chk_tiny_break["subspace_nonneg_ok"] is None
    assert chk_tiny_break["windows_tested"] == 0
    assert chk_tiny_break["feasible"] is True

    # Construct trajectory that violates conservation at interior index `k=2` (out of T=9 -> mid=4, T-1=8)
    # while returning to exact initial amounts at `0`, `mid=4`, and `T-1=8` so all 3 NNLS windows skip!
    t9 = np.linspace(0.0, 4.0, 9)
    u_arr = np.array([6.0, 6.0, 4.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0])
    w_arr = np.zeros(9)
    v_arr = np.zeros(9)
    tr_pulse = {
        "condition_id": "baseline",
        "time": t9,
        "amount": {"U": u_arr, "W": w_arr, "V": v_arr},
        "conc": {"U": u_arr, "W": w_arr, "V": v_arr},
        "numerical_jitter": {"U": 0.0, "W": 0.0, "V": 0.0},
    }
    pulse_cert = certify_stoichiometric_conservation_cliff(partial_xml, [tr_pulse], require_jitter=True)
    assert pulse_cert["refuted"] is True
    chk_skipped_wins = check_edit_bundle_against_witnesses(
        partial_xml,
        [{"reactants": ["U"], "products": [], "modifiers": []}],
        cons_cert=pulse_cert,
        causal_cert=None,
        observed_trajs=[tr_pulse],
    )
    assert chk_skipped_wins["windows_tested"] == 0
    assert chk_skipped_wins["subspace_status"] == "untested"
    assert chk_skipped_wins["subspace_nonneg_ok"] is None
    assert chk_skipped_wins["hard_feasible"] is True
    assert chk_skipped_wins["feasible"] is True


def test_clock5_12_frozen_pilot_panels_distinct_commitment_and_effective_disjointness():
    """
    Closure 4 & Codex P1-2a:
      - `build_clock5_12_frozen_pilot_panels` loads/creates `clock5_12_paired_eval_secret.json`
        with commitment strictly distinct from Stage 0.5.
      - Generates 10 x 8 truth-valid hidden panels with 80/80 effective intervention disjointness
        (comparing realized floating-species initial concentration tuples rounded to `1e-12`).
      - Public manifest contains zero secrets or panel overrides.
      - Existing matching manifest on disk is preserved verbatim (never overwritten); mismatched
        `secret_commitment_sha256` or `panel_sha256` raises `RuntimeError`!
    """
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)

    built = build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=None)
    c512_commit = built["secret_commitment_sha256"]
    assert isinstance(c512_commit, str) and len(c512_commit) == 64

    s05_commit = _load_stage05_commitment_if_present()
    if s05_commit is not None:
        assert c512_commit != s05_commit

    panels = built["panels_by_model"]
    assert sorted(panels.keys()) == sorted(split["pilot_10"])
    assert built["manifest"]["total_hidden_items"] == 80
    assert built["manifest"]["total_effective_disjoint_items"] == 80

    # Independently verify realized initial-concentration tuple disjointness (rounded to 1e-12) on all 10 models!
    for mid, pan in panels.items():
        assert len(pan["overrides"]) == 8 and len(pan["truth_concs"]) == 8
        inst = by_id[mid]
        t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
        p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
        sed = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))
        b_tmp = ExperimentBroker(t_xml, p_xml, sed)
        tb = simulate_sbml(t_xml, sed)
        fids = list(tb["floating_species"])
        menu_tuples = {tuple(round(float(tb["initial_conc"][s]), 12) for s in fids)}
        for act in b_tmp.action_menu:
            sm = simulate_sbml(t_xml, sed, initial_conc_overrides=act["overrides"])
            menu_tuples.add(tuple(round(float(sm["initial_conc"][s]), 12) for s in fids))
        panel_tuples = []
        for ov in pan["overrides"]:
            sh = simulate_sbml(t_xml, sed, initial_conc_overrides=ov)
            rt = tuple(round(float(sh["initial_conc"][s]), 12) for s in fids)
            assert rt not in menu_tuples
            panel_tuples.append(rt)
        assert len(set(panel_tuples)) == 8

    # Verify public manifest payload has ZERO secret or override leakage
    raw_manifest_text = json.dumps(built["manifest"], indent=2, sort_keys=True)
    assert built["manifest"]["secret_commitment_sha256"] == c512_commit
    assert "secret_hex" not in raw_manifest_text
    assert "overrides" not in raw_manifest_text
    assert "truth_concs" not in raw_manifest_text

    # Test manifest write-once / verify-existing / reject-mismatch in an in-memory virtual FS
    # (runs cleanly even inside `codex exec -s read-only` read-only mounts!) AND on real `/tmp` when writable!
    virtual_files: dict[str, str] = {}
    virt_path = Path("/virtual_ro_safe/clock5_12_panel_manifest.json")

    orig_exists = Path.exists
    orig_is_symlink = Path.is_symlink
    orig_read_text = Path.read_text

    def _mock_exists(self_p: Path) -> bool:
        if str(self_p) == str(virt_path):
            return str(self_p) in virtual_files
        return orig_exists(self_p)

    def _mock_is_symlink(self_p: Path) -> bool:
        if str(self_p) == str(virt_path):
            return False
        return orig_is_symlink(self_p)

    def _mock_read_text(self_p: Path, *args, **kwargs) -> str:
        if str(self_p) == str(virt_path):
            return virtual_files[str(self_p)]
        return orig_read_text(self_p, *args, **kwargs)

    # Pre-populate matching frozen manifest with custom formatting sentinel to prove it is NEVER overwritten
    matching_with_whitespace = json.dumps(built["manifest"], indent=4, sort_keys=False) + "\n"
    virtual_files[str(virt_path)] = matching_with_whitespace
    with (
        patch.object(Path, "exists", _mock_exists),
        patch.object(Path, "is_symlink", _mock_is_symlink),
        patch.object(Path, "read_text", _mock_read_text),
    ):
        rechecked = build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=virt_path)
        assert rechecked["secret_commitment_sha256"] == c512_commit
        # Exact file bytes/formatting preserved untouched!
        assert virtual_files[str(virt_path)] == matching_with_whitespace

        # Mismatched `secret_commitment_sha256` MUST raise RuntimeError without overwriting
        bad_commit_manifest = dict(built["manifest"], secret_commitment_sha256="f" * 64)
        virtual_files[str(virt_path)] = json.dumps(bad_commit_manifest)
        with pytest.raises(RuntimeError, match="secret_commitment_sha256 mismatch"):
            build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=virt_path)
        assert virtual_files[str(virt_path)] == json.dumps(bad_commit_manifest)

        # Mismatched `panel_sha256` on one model MUST raise RuntimeError without overwriting
        tampered_panels = {k: dict(v) for k, v in built["manifest"]["panels"].items()}
        first_mid = sorted(tampered_panels.keys())[0]
        tampered_panels[first_mid]["panel_sha256"] = "0" * 64
        bad_panel_manifest = dict(built["manifest"], panels=tampered_panels)
        virtual_files[str(virt_path)] = json.dumps(bad_panel_manifest)
        with pytest.raises(RuntimeError, match="panel_sha256 mismatch"):
            build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=virt_path)
        assert virtual_files[str(virt_path)] == json.dumps(bad_panel_manifest)

    # Also test real disk file creation + write-once preservation + mismatch rejection whenever `/tmp` is writable
    try:
        td_ctx = tempfile.TemporaryDirectory(prefix="hegel_c512_manifest_test_")
    except OSError as exc:
        if exc.errno not in (errno.EROFS, errno.EACCES, errno.EPERM, errno.ENOENT):
            raise
        td_ctx = None

    if td_ctx is not None:
        with td_ctx as td:
            mfile = Path(td) / "clock5_12_pilot10_panel_manifest.json"
            b_disk = build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=mfile)
            disk_text_1 = mfile.read_text(encoding="utf-8")
            assert json.loads(disk_text_1)["secret_commitment_sha256"] == b_disk["secret_commitment_sha256"]
            assert "secret_hex" not in disk_text_1 and "overrides" not in disk_text_1

            # Second call with matching manifest leaves file untouched (even if write_text/open('x') were forbidden)
            with patch.object(Path, "write_text", side_effect=AssertionError("must not overwrite existing manifest")):
                b_disk_2 = build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=mfile)
            assert b_disk_2["manifest"]["manifest_sha256"] == b_disk["manifest"]["manifest_sha256"]
            assert mfile.read_text(encoding="utf-8") == disk_text_1

            # Tamper panel hash on disk -> raises RuntimeError and leaves file untouched
            bad_obj = json.loads(disk_text_1)
            m0 = sorted(bad_obj["panels"].keys())[0]
            bad_obj["panels"][m0]["panel_sha256"] = "a" * 64
            bad_raw = json.dumps(bad_obj, indent=2)
            mfile.write_text(bad_raw, encoding="utf-8")
            with pytest.raises(RuntimeError, match="panel_sha256 mismatch"):
                build_clock5_12_frozen_pilot_panels(instances, split, manifest_path=mfile)
            assert mfile.read_text(encoding="utf-8") == bad_raw


def test_pilot10_full_menu_truth_shadow_audit_and_v2_hard_sharpened_receipts():
    """
    Closures 2, 4, & 5:
      - `shadow_check_pilot_action_menu_against_truth` checks ALL legal Pilot-10 menu actions
        against `truth.xml` (`require_jitter=True`) and verifies `0` conservation and `0` causal false vetoes!
      - `run_zero_token_full_twin_v2_hard` & `select_active_probe_prospective` enforce live hard
        eligibility, log prospective `implicated_pair` separation before purchase, and emit sharpened
        transport receipts (`also_in_native_dictionary`, `role_mapping`, `fitted_executable_hash`,
        `donor_boost_changed_selection`).
    """
    instances = iter_source_instances()
    by_id = {x["model_id"]: x for x in instances}
    split = build_frozen_pilot_split_v1(instances)

    shadow = shadow_check_pilot_action_menu_against_truth(instances, split)
    assert shadow["models_checked"] == 10
    assert shadow["total_actions_checked"] >= 80
    assert shadow["cons_false_vetoes"] == 0
    assert shadow["causal_false_vetoes"] == 0
    assert shadow["causal_denominators"]["nonvacuous_tested"] >= 100

    # Exercise `Zero_Token_Full_Twin_v2_hard` on BIOMD0000000793 (a Pilot-10 model retaining out-of-family donor edits)
    target_mid = "BIOMD0000000793" if "BIOMD0000000793" in split["pilot_10"] else split["fold_a_5"][0]
    if target_mid in split["fold_a_5"]:
        donor_mids = split["fold_b_5"]
    else:
        donor_mids = split["fold_a_5"]
    raw_bank = extract_donor_bank_zero_llm([by_id[m] for m in donor_mids], split["model_to_family"])
    rec_fam = split["model_to_family"][target_mid]
    exp_bank = export_recipient_bank(raw_bank, recipient_family=rec_fam)

    inst = by_id[target_mid]
    t_xml = inst["truth_xml_path"].read_text(encoding="utf-8")
    p_xml = inst["partial_xml_path"].read_text(encoding="utf-8")
    sed = parse_sedml_uniform_timecourse(inst["sedml_path"].read_text(encoding="utf-8"))

    b_v2 = ExperimentBroker(t_xml, p_xml, sed, budget=NumericalBudget(max_perts=2))
    out_v2 = run_zero_token_full_twin_v2_hard(b_v2, donor_bank=exp_bank, recipient_family=rec_fam)

    assert b_v2.locked is True
    assert isinstance(out_v2["diagnostics"]["donor_boost_changed_selection"], bool)
    assert "retained_donor_receipts" in out_v2["diagnostics"]
    if not out_v2["abstained"]:
        assert out_v2["pred_xml"] is not None
        assert certify_candidate_hard_live(b_v2, out_v2["pred_xml"])["eligible"] is True
        for dr in out_v2["diagnostics"]["retained_donor_receipts"]:
            assert isinstance(dr["also_in_native_dictionary"], bool)
            assert isinstance(dr["role_mapping"], dict) and len(dr["role_mapping"]) >= 1
            assert isinstance(dr["fitted_executable_hash"], str) and len(dr["fitted_executable_hash"]) == 16

    # Verify prospective active probe log schema on purchased probes
    assert len(out_v2["probe_log"]) == 2
    for pl in out_v2["probe_log"]:
        pnote = pl["prospective"]
        assert "policy" in pnote and "predicted_sep" in pnote and "allowance" in pnote and "n_finalists" in pnote
        assert "implicated_pair" in pnote
        if pnote["policy"] == "robust_lower_quantile_disagreement":
            assert isinstance(pnote["implicated_pair"], list) and len(pnote["implicated_pair"]) == 2
            assert pnote["predicted_sep"] > pnote["allowance"]


def test_codex_p1_certificate_receipt_guards_and_hidden_item_statuses():
    """
    Codex Batch-004 P1-1 & P1-4a Regressions:
      (a) Negative (`< 0.0`) or non-finite jitter receipts abstain cleanly with `0` vetoes in BOTH
          `certify_stoichiometric_conservation_cliff` and `certify_perturbation_causal_cone_cliff`.
      (b) Mismatched `condition_id`, non-identical time grids (`rtol=0.0, atol=1e-12`), non-monotonic
          time grids, and concentration trace length != `len(time)` all abstain with `0` vetoes in
          `certify_perturbation_causal_cone_cliff`.
      (c) `score_locked_submission` emits explicit `hidden_item_statuses` distinguishing `"sim_failed"`
          from `"ok"` (even when `"ok"` scores `SMAPE == 1.0`) and `"baseline_or_scaffold_failed"`.
    """
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
  <model id="p1_receipt_guards">
    <listOfCompartments><compartment id="C" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="U" compartment="C" initialConcentration="2.0"/>
      <species id="V" compartment="C" initialConcentration="1.0"/>
    </listOfSpecies>
  </model>
</sbml>"""
    t_grid = np.linspace(0.0, 5.0, 11)
    base_tr = {
        "condition_id": "baseline",
        "time": t_grid,
        "conc": {"U": 2.0 * np.ones_like(t_grid), "V": np.ones_like(t_grid)},
        "amount": {"U": 2.0 * np.ones_like(t_grid), "V": np.ones_like(t_grid)},
        "numerical_jitter": {"U": 0.0, "V": 0.0},
    }
    viol_tr = {
        "condition_id": "U=3",
        "time": t_grid,
        "conc": {"U": 3.0 * np.ones_like(t_grid), "V": np.ones_like(t_grid) + 2.5 * t_grid},
        "amount": {"U": 3.0 * np.ones_like(t_grid), "V": np.ones_like(t_grid) + 2.5 * t_grid},
        "numerical_jitter": {"U": 0.0, "V": 1e-10},
    }

    # Sanity check: well-formed nonnegative receipts DO veto this empty-graph model
    assert certify_stoichiometric_conservation_cliff(xml, [viol_tr], require_jitter=True)["refuted"] is True
    assert (
        certify_perturbation_causal_cone_cliff(
            xml,
            base_tr,
            [("U", "U=3", viol_tr)],
            species_numerical_jitter={"U": 0.0, "V": 0.0},
            pert_numerical_jitters={"U=3": {"U": 0.0, "V": 1e-10}},
            require_jitter=True,
        )["refuted"]
        is True
    )

    # (a) Negative jitter MUST abstain with 0 vetoes in BOTH conservation and causal certificates!
    neg_jit_tr = dict(viol_tr, numerical_jitter={"U": 0.0, "V": -1e-4})
    neg_both_tr = dict(viol_tr, numerical_jitter={"U": -1e-4, "V": -1e-4})
    for req_j in (True, False):
        c_cons_neg = certify_stoichiometric_conservation_cliff(xml, [neg_jit_tr], require_jitter=req_j)
        assert c_cons_neg["refuted"] is False and c_cons_neg["vetoed_invariants"] == 0
        assert c_cons_neg["abstained_invariants"] == 1
        c_cons_neg2 = certify_stoichiometric_conservation_cliff(xml, [neg_both_tr], require_jitter=req_j)
        assert c_cons_neg2["refuted"] is False and c_cons_neg2["vetoed_invariants"] == 0
        assert c_cons_neg2["abstained_invariants"] == 2

        c_caus_neg_p = certify_perturbation_causal_cone_cliff(
            xml,
            base_tr,
            [("U", "U=3", neg_jit_tr)],
            species_numerical_jitter={"U": 0.0, "V": 0.0},
            pert_numerical_jitters={"U=3": {"U": 0.0, "V": -1e-4}},
            require_jitter=req_j,
        )
        assert c_caus_neg_p["refuted"] is False and c_caus_neg_p["vetoed_pairs"] == 0
        assert c_caus_neg_p["abstained_pairs"] == 1

        c_caus_neg_b = certify_perturbation_causal_cone_cliff(
            xml,
            dict(base_tr, numerical_jitter={"U": 0.0, "V": -1e-4}),
            [("U", "U=3", viol_tr)],
            species_numerical_jitter={"U": 0.0, "V": -1e-4},
            pert_numerical_jitters={"U=3": {"U": 0.0, "V": 1e-10}},
            require_jitter=req_j,
        )
        assert c_caus_neg_b["refuted"] is False and c_caus_neg_b["vetoed_pairs"] == 0
        assert c_caus_neg_b["abstained_pairs"] == 1

    # (b1) Mismatched `condition_id` (tuple vs traj, wrong species prefix, or missing key in `pert_numerical_jitters`)
    wrong_cid_traj = dict(viol_tr, condition_id="U=1")
    c_cid_mismatch = certify_perturbation_causal_cone_cliff(
        xml,
        base_tr,
        [("U", "U=3", wrong_cid_traj)],
        species_numerical_jitter={"U": 0.0, "V": 0.0},
        pert_numerical_jitters={"U=3": {"U": 0.0, "V": 1e-10}, "U=1": {"U": 0.0, "V": 1e-10}},
        require_jitter=True,
    )
    assert c_cid_mismatch["refuted"] is False and c_cid_mismatch["vetoed_pairs"] == 0 and c_cid_mismatch["abstained_pairs"] == 1

    wrong_sp_cid_traj = dict(viol_tr, condition_id="V=3")
    c_sp_mismatch = certify_perturbation_causal_cone_cliff(
        xml,
        base_tr,
        [("U", "V=3", wrong_sp_cid_traj)],
        species_numerical_jitter={"U": 0.0, "V": 0.0},
        pert_numerical_jitters={"V=3": {"U": 0.0, "V": 1e-10}},
        require_jitter=True,
    )
    assert c_sp_mismatch["refuted"] is False and c_sp_mismatch["vetoed_pairs"] == 0 and c_sp_mismatch["abstained_pairs"] == 1

    c_missing_jit_key = certify_perturbation_causal_cone_cliff(
        xml,
        base_tr,
        [("U", "U=3", viol_tr)],
        species_numerical_jitter={"U": 0.0, "V": 0.0},
        pert_numerical_jitters={"U=1": {"U": 0.0, "V": 1e-10}},  # missing "U=3" even though `viol_tr` embeds jitter!
        require_jitter=True,
    )
    assert c_missing_jit_key["refuted"] is False and c_missing_jit_key["vetoed_pairs"] == 0 and c_missing_jit_key["abstained_pairs"] == 1

    # (b2) Non-identical time grids (including large-t relative shift `1e-7` at `t=1000` rejected by `rtol=0.0, atol=1e-12`!)
    t_large = np.linspace(0.0, 1000.0, 11)
    t_shifted = t_large.copy()
    t_shifted[-1] += 1e-7  # within old rtol=1e-9 (1000 * 1e-9 = 1e-6), outside exact atol=1e-12!
    c_t_drift = certify_perturbation_causal_cone_cliff(
        xml,
        dict(base_tr, time=t_large),
        [("U", "U=3", dict(viol_tr, time=t_shifted))],
        species_numerical_jitter={"U": 0.0, "V": 0.0},
        pert_numerical_jitters={"U=3": {"U": 0.0, "V": 1e-10}},
        require_jitter=True,
    )
    assert c_t_drift["refuted"] is False and c_t_drift["vetoed_pairs"] == 0 and c_t_drift["abstained_pairs"] == 1

    # (b3) Concentration trace length != `len(time)` (even when baseline and pert trace shapes equal each other!)
    short_conc_base = {"U": np.ones(5), "V": np.ones(5)}
    short_conc_pert = {"U": 3.0 * np.ones(5), "V": np.linspace(1.0, 10.0, 5)}
    c_len_mismatch = certify_perturbation_causal_cone_cliff(
        xml,
        dict(base_tr, conc=short_conc_base),
        [("U", "U=3", dict(viol_tr, conc=short_conc_pert))],
        species_numerical_jitter={"U": 0.0, "V": 0.0},
        pert_numerical_jitters={"U=3": {"U": 0.0, "V": 1e-10}},
        require_jitter=True,
    )
    assert c_len_mismatch["refuted"] is False and c_len_mismatch["vetoed_pairs"] == 0 and c_len_mismatch["abstained_pairs"] == 1

    # Also test when ONLY source species `U` has wrong trace length while `V` matches `len(t_grid)`
    bad_u_pert = {"U": 3.0 * np.ones(5), "V": viol_tr["conc"]["V"]}
    c_bad_u_len = certify_perturbation_causal_cone_cliff(
        xml,
        base_tr,
        [("U", "U=3", dict(viol_tr, conc=bad_u_pert))],
        species_numerical_jitter={"U": 0.0, "V": 0.0},
        pert_numerical_jitters={"U=3": {"U": 0.0, "V": 1e-10}},
        require_jitter=True,
    )
    assert c_bad_u_len["refuted"] is False and c_bad_u_len["vetoed_pairs"] == 0 and c_bad_u_len["abstained_pairs"] == 1

    # (c) `score_locked_submission` `hidden_item_statuses` distinguishes `"ok"` (even at SMAPE=1.0) vs `"sim_failed"`
    truth_xml, partial_xml, sed = _make_three_species_leak_truth_and_partial()
    panel = generate_fresh_hidden_panel(
        truth_xml, partial_xml, sed, "status_distinction_test", secret_salt="status_test_secret_0123456789abcdef"
    )
    # `partial_xml` has 0 reactions -> `W(t)=0, V(t)=0` on item 0 if `ov["W"]==0` (or let's force item 0 truth > 0 & pred == 0
    # by constructing a custom panel item 0 with `W=0, V=0, U=6` so `partial_xml` keeps `W(t)==0, V(t)==0` -> SMAPE on W,V is 1.0,
    # and force item 1 simulation to raise!)
    cand_valid, _ = compile_typed_reactions_to_sbml(
        partial_xml,
        [{"reactants": ["U"], "products": [], "modifiers": [], "rate": 0.5, "kinetic_spec": {"kind": "mass_action"}}],
    )
    # Synthetic panel where item 0 has truth strictly positive and pred identically 0 on all species -> valid sim with SMAPE == 1.0!
    custom_panel = dict(panel)
    custom_panel["truth_concs"] = list(panel["truth_concs"])
    custom_panel["truth_concs"][0] = {s: np.full_like(arr, 5.0) for s, arr in panel["truth_concs"][0].items()}

    orig_sim = simulate_sbml
    call_counter = {"item_calls": 0}

    def _sim_with_one_item_failure(xml_arg, sed_arg, initial_conc_overrides=None, **kwargs):
        if initial_conc_overrides is not None:
            call_counter["item_calls"] += 1
            if call_counter["item_calls"] == 1:
                # Item 0: valid integration returning exact zeros -> SMAPE == 1.0 against positive truth!
                res0 = orig_sim(xml_arg, sed_arg, initial_conc_overrides=initial_conc_overrides, **kwargs)
                res0["conc"] = {s: np.zeros_like(v) for s, v in res0["conc"].items()}
                return res0
            if call_counter["item_calls"] == 2:
                # Item 1: integration crash -> status == "sim_failed", SMAPE == 1.0!
                raise RuntimeError("forced hidden item 1 integration failure")
        return orig_sim(xml_arg, sed_arg, initial_conc_overrides=initial_conc_overrides, **kwargs)

    with patch("hegel_v2_scigym.protocol_v2.simulate_sbml", side_effect=_sim_with_one_item_failure):
        sc_mixed = score_locked_submission(truth_xml, partial_xml, cand_valid, sed, custom_panel)

    assert sc_mixed["execution_ok"] is True
    assert sc_mixed["valid_hidden_items"] == 7
    assert sc_mixed["failed_hidden_items"] == 1
    statuses = sc_mixed["hidden_item_statuses"]
    assert len(statuses) == 8
    # Both item 0 and item 1 have SMAPE == 1.0, yet item 0 is "ok" and item 1 is "sim_failed"!
    assert statuses[0]["item_idx"] == 0 and statuses[0]["status"] == "ok" and statuses[0]["smape"] == 1.0
    assert statuses[1]["item_idx"] == 1 and statuses[1]["status"] == "sim_failed" and statuses[1]["smape"] == 1.0
    assert all(st["status"] == "ok" for st in statuses[2:])
    assert all(isinstance(st["condition_id"], str) and st["condition_id"].startswith("hidden_item_") for st in statuses)

    # Abstention / validation failure marks all 8 items `"baseline_or_scaffold_failed"`
    sc_abstain = score_locked_submission(truth_xml, partial_xml, None, sed, custom_panel)
    assert sc_abstain["valid_hidden_items"] == 0 and sc_abstain["failed_hidden_items"] == 8
    assert all(st["status"] == "baseline_or_scaffold_failed" and st["smape"] == 1.0 for st in sc_abstain["hidden_item_statuses"])
