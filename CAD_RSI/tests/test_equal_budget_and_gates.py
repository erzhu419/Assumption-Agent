"""Integration tests for Round 2 hardened fit accounting, fairness, anti-memorization gates, and Kill-Gate evaluator."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from cad_rsi.baselines import run_arm
from cad_rsi.data_matrix import get_info_quality_specs
from cad_rsi.metrics_and_gates import evaluate_kill_gates, holm_bonferroni, paired_bootstrap_stats
from cad_rsi.priors_and_experts import (
    build_expert_grammar,
    build_prior_contracts,
    build_rag_corpus,
    retrieve_from_rag_corpus,
    score_candidate_with_grammar,
)
from cad_rsi.runner import run_experiment_matrix
from cad_rsi.types import ArmName, BudgetExceededError, BudgetLedger, GateMode, PriorQuality
from cad_rsi.worlds import get_world, list_worlds


def test_budget_ledger_carves_b0_out_of_total_and_enforces_hard_caps() -> None:
    ledger = BudgetLedger(
        max_obs_budget=20,
        max_candidate_evals=40,
        max_verification_calls=6,
        b0_reserved_obs=5,
        b0_reserved_evals=10,
    )
    assert ledger.main_obs_cap == 15
    assert ledger.main_eval_cap == 30
    assert ledger.main_obs_cap + ledger.b0_reserved_obs == 20
    assert ledger.main_eval_cap + ledger.b0_reserved_evals == 40

    ledger.charge_obs(15, branch="main")
    with pytest.raises(BudgetExceededError):
        ledger.charge_obs(1, branch="main")

    ledger.charge_obs(5, branch="b0")
    with pytest.raises(BudgetExceededError):
        ledger.charge_obs(1, branch="b0")

    assert ledger.used_obs == 20
    assert ledger.b0_used_obs == 5
    assert ledger.main_used_obs == 15


def test_strict_fit_accounting_all_seven_arms_zero_uncharged_fits() -> None:
    """P0-1: Verify world.fit_call_count == ledger.used_evals <= max_candidate_evals across ALL 7 arms!"""
    world = get_world("world_a_dynamics")
    info_spec = get_info_quality_specs("full")["HH"]

    results = []
    for arm in ArmName:
        world.reset_fit_counter()
        res = run_arm(
            world=world,
            arm=arm,
            prior_quality=PriorQuality.CORRECT_OUT_OF_SCOPE,
            gate_mode=GateMode.STANDARD,
            info_spec=info_spec,
            seed=7,
            max_obs_budget=28,
            max_candidate_evals=64,
            max_verification_calls=10,
            b0_share=0.25,
            q_id_level="full",
        )
        results.append(res)
        # STRICT P0-1 ASSERTIONS: ZERO uncharged fit_mechanism calls!
        assert world.fit_call_count <= res.budget["max_candidate_evals"], (
            f"{arm.value}: fit_call_count={world.fit_call_count} > cap={res.budget['max_candidate_evals']}"
        )
        assert world.fit_call_count == res.budget["used_evals"], (
            f"{arm.value}: fit_call_count={world.fit_call_count} != used_evals={res.budget['used_evals']}"
        )
        assert res.metrics.provenance_violations == 0
        assert res.budget["used_obs"] <= 28
        assert res.budget["used_verifications"] <= 10
        assert sum(res.scope_query_counts.values()) == res.budget["used_obs"]
        assert res.q_id_level == "full"

        if arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY):
            assert res.budget["b0_reserved_obs"] > 0
            assert res.budget["b0_used_obs"] <= res.budget["b0_reserved_obs"]
            assert res.budget["b0_used_evals"] <= res.budget["b0_reserved_evals"]
            assert res.metrics.active_info_gain_total >= 0.0
            assert res.metrics.active_info_gain_M >= 0.0
            assert res.metrics.active_info_gain_z >= 0.0
            assert res.metrics.active_info_gain_total >= res.metrics.active_info_gain_z - 1e-6
        else:
            assert res.budget["b0_reserved_obs"] == 0

    verdict = evaluate_kill_gates(results, n_bootstrap=200, seed=42)
    assert verdict["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "PASS"
    # Incomplete cell coverage (only STANDARD + CORRECT_OUT_OF_SCOPE) must NEVER emit GO!
    assert verdict["overall_verdict"] == "INCOMPLETE_SMOKE"


def test_gate_a_zero_leakage_rag_corpus_and_shared_exogenous_streams() -> None:
    """P0-4: Learner PriorContracts carry zero truth fields; Gate A strips formulas & RAG returns [];
    Standard and Gate A share identical exogenous RNG streams!"""
    for wid in list_worlds():
        world = get_world(wid)
        priors_std = build_prior_contracts(world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)
        priors_ga = build_prior_contracts(world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_A_FORMULA_STRIPPED)
        for p in priors_std + priors_ga:
            assert p.quality is None
            assert p.true_valid_scopes == ()
            assert p.mapping_corrupted is False

        assert any(bool(p.formula_name.strip()) for p in priors_std)
        assert all(p.formula_name == "" and p.formula_text == "" for p in priors_ga)

        corpus = build_rag_corpus(world)
        base_specs = world.base_candidate_library(GateMode.GATE_A_FORMULA_STRIPPED)
        assert retrieve_from_rag_corpus("", corpus, base_specs) == []

        g_std = build_expert_grammar(world, GateMode.STANDARD)
        g_ga = build_expert_grammar(world, GateMode.GATE_A_FORMULA_STRIPPED)
        assert g_ga.stripped_of_formulas is True
        cands = world.base_candidate_library(GateMode.STANDARD)
        assert np.allclose(
            [score_candidate_with_grammar(c, g_std) for c in cands],
            [score_candidate_with_grammar(c, g_ga) for c in cands],
            rtol=1e-9,
            atol=1e-9,
        )

    # Identical exogenous stream check: Arm A (formula-blind) produces identical metrics under Standard vs Gate A!
    world_b = get_world("world_b_eos")
    info_hh = get_info_quality_specs("full")["HH"]
    r_std = run_arm(world_b, ArmName.A_PURE_DATA, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD, info_hh, seed=3, max_obs_budget=26, max_candidate_evals=60)
    r_ga = run_arm(world_b, ArmName.A_PURE_DATA, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_A_FORMULA_STRIPPED, info_hh, seed=3, max_obs_budget=26, max_candidate_evals=60)
    assert r_std.metrics.heldout_mse_all == pytest.approx(r_ga.metrics.heldout_mse_all, rel=1e-9)
    assert r_std.scope_query_counts == r_ga.scope_query_counts


def test_exact_small_n_sign_flip_holm_and_duplicate_cell_rejection() -> None:
    """P0-11 & P1-1: Exact 2^n sign-flip p-value (3 equal positive diffs -> exact 0.25),
    Holm-Bonferroni monotonicity, duplicate cell rejection, and tamper detection."""
    st3 = paired_bootstrap_stats(np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0]), n_bootstrap=200)
    assert st3["p_method"] == "exact_sign_flip"
    assert np.isclose(st3["p_value"], 0.25)  # 2 / 2^3 = 0.25 exact!

    raw_p = [0.005, 0.04, 0.02, 0.5]
    adj_p = holm_bonferroni(raw_p)
    assert np.allclose(adj_p, [0.02, 0.08, 0.06, 0.5])

    world = get_world("world_b_eos")
    info_spec = get_info_quality_specs("full")["HH"]
    r_ok = run_arm(
        world, ArmName.F_FULL_BIDIRECTIONAL, PriorQuality.WRONG_PLAUSIBLE, GateMode.STANDARD,
        info_spec, seed=1, max_obs_budget=26, max_candidate_evals=60,
    )
    # Duplicate cell MUST raise ValueError (never silently overwrite!)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_kill_gates([r_ok, r_ok], n_bootstrap=100)

    # Tampered provenance -> FAIL -> overall KILL
    r_tampered = dataclasses.replace(
        r_ok, metrics=dataclasses.replace(r_ok.metrics, provenance_violations=1)
    )
    verdict = evaluate_kill_gates([r_tampered], n_bootstrap=100)
    assert verdict["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "FAIL"
    assert verdict["overall_verdict"] == "KILL"


def test_runner_emits_all_five_artifacts_with_valid_sha256_and_smoke_banner(tmp_path: Path) -> None:
    out = run_experiment_matrix(
        output_dir=tmp_path,
        worlds=("world_c_growth",),
        arms=tuple(ArmName),
        gates=(
            GateMode.STANDARD,
            GateMode.GATE_A_FORMULA_STRIPPED,
            GateMode.GATE_B_COUNTERFACTUAL_HISTORY,
            GateMode.GATE_C_UNSEEN_COMPOSITION,
        ),
        priors=(PriorQuality.CORRECT_OUT_OF_SCOPE,),
        info_conditions=("HH",),
        q_id_levels=("full",),
        seeds=(0,),
        max_obs_budget=26,
        max_candidate_evals=60,
        max_verification_calls=10,
        n_bootstrap=200,
        is_smoke=True,
    )
    assert out["verdict"]["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "PASS"
    assert out["verdict"]["overall_verdict"] == "INCOMPLETE_SMOKE"

    report_text = (tmp_path / "kill_gate_report.md").read_text(encoding="utf-8")
    assert "[SMOKE CHECK — NOT FULL KILL-GATE MATRIX]" in report_text
    assert "Gate C (`D vs A` Prim F1)" in report_text
    assert "`F vs F_minus` CF Adapt" in report_text

    manifest = json.loads((tmp_path / "manifest_sha256.json").read_text(encoding="utf-8"))
    for fname, recorded_sha in manifest["files_sha256"].items():
        actual_sha = hashlib.sha256((tmp_path / fname).read_bytes()).hexdigest()
        assert actual_sha == recorded_sha
