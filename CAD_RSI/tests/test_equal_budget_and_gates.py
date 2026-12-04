"""Integration tests for equal-budget accounting, anti-memorization gates, and Kill-Gate evaluator."""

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
from cad_rsi.priors_and_experts import build_expert_grammar, build_prior_contracts, score_candidate_with_grammar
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


def test_all_seven_arms_strictly_equal_budget_and_zero_provenance_violations() -> None:
    world = get_world("world_a_dynamics")
    info_spec = get_info_quality_specs("full")["HH"]

    results = []
    for arm in ArmName:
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
        )
        results.append(res)
        assert res.metrics.provenance_violations == 0
        assert res.budget["max_obs_budget"] == 28
        assert res.budget["max_candidate_evals"] == 64
        assert res.budget["max_verification_calls"] == 10
        assert res.budget["used_obs"] <= 28
        assert res.budget["used_evals"] <= 64
        assert res.budget["used_verifications"] <= 10
        if arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY):
            assert res.budget["b0_reserved_obs"] > 0
            assert res.budget["b0_used_obs"] <= res.budget["b0_reserved_obs"]
            assert res.budget["b0_used_evals"] <= res.budget["b0_reserved_evals"]
            # Joint MI logs must be non-negative and never double-count
            assert res.metrics.active_info_gain_total >= 0.0
            assert res.metrics.active_info_gain_M >= 0.0
            assert res.metrics.active_info_gain_z >= 0.0
            assert res.metrics.active_info_gain_total >= res.metrics.active_info_gain_z - 1e-6
        else:
            assert res.budget["b0_reserved_obs"] == 0

    verdict = evaluate_kill_gates(results, n_bootstrap=200, seed=42)
    assert verdict["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "PASS"


def test_gate_a_strips_formulas_while_grammar_ranking_is_invariant() -> None:
    for wid in list_worlds():
        world = get_world(wid)
        priors_std = build_prior_contracts(world, PriorQuality.CORRECT_IN_SCOPE, GateMode.STANDARD)
        priors_ga = build_prior_contracts(world, PriorQuality.CORRECT_IN_SCOPE, GateMode.GATE_A_FORMULA_STRIPPED)
        assert any(bool(p.formula_name.strip()) for p in priors_std)
        assert all(p.formula_name == "" and p.formula_text == "" for p in priors_ga)

        g_std = build_expert_grammar(world, GateMode.STANDARD)
        g_ga = build_expert_grammar(world, GateMode.GATE_A_FORMULA_STRIPPED)
        assert g_ga.stripped_of_formulas is True
        cands = world.candidate_library(include_unseen_composites=True)
        scores_std = [score_candidate_with_grammar(c, g_std) for c in cands]
        scores_ga = [score_candidate_with_grammar(c, g_ga) for c in cands]
        assert np.allclose(scores_std, scores_ga, rtol=1e-9, atol=1e-9)


def test_holm_bonferroni_and_integrity_tamper_detection() -> None:
    raw_p = [0.005, 0.04, 0.02, 0.5]
    adj_p = holm_bonferroni(raw_p)
    assert len(adj_p) == len(raw_p)
    for r, a in zip(raw_p, adj_p):
        assert a >= r - 1e-12
        assert a <= 1.0 + 1e-12
    assert np.isclose(adj_p[0], 0.02)
    assert np.isclose(adj_p[2], 0.06)
    assert np.isclose(adj_p[1], 0.08)
    assert np.isclose(adj_p[3], 0.5)

    st = paired_bootstrap_stats(np.array([1.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, 0.0]), n_bootstrap=300)
    assert st["mean_diff"] == 1.0
    assert st["ci_low"] > 0.0

    # Tampering budget or provenance must fail GLOBAL_INTEGRITY_GATE -> overall KILL
    world = get_world("world_b_eos")
    info_spec = get_info_quality_specs("full")["HH"]
    r_ok = run_arm(
        world, ArmName.F_FULL_BIDIRECTIONAL, PriorQuality.WRONG_PLAUSIBLE, GateMode.STANDARD, info_spec, seed=1,
        max_obs_budget=24, max_candidate_evals=56,
    )
    bad_metrics = dataclasses.replace(r_ok.metrics, provenance_violations=1)
    r_tampered = dataclasses.replace(r_ok, metrics=bad_metrics)
    verdict = evaluate_kill_gates([r_tampered], n_bootstrap=100)
    assert verdict["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "FAIL"
    assert verdict["overall_verdict"] == "KILL"


def test_runner_emits_all_five_artifacts_with_valid_sha256(tmp_path: Path) -> None:
    out = run_experiment_matrix(
        output_dir=tmp_path,
        worlds=("world_c_growth",),
        arms=(
            ArmName.A_PURE_DATA,
            ArmName.B_FORMULA_RAG,
            ArmName.C_STATIC_CONSTRAINTS,
            ArmName.D_EXPERT_GRAMMAR,
            ArmName.E_EXPERT_TRAJECTORY,
            ArmName.F_FULL_BIDIRECTIONAL,
            ArmName.F_MINUS_TRAJECTORY,
        ),
        gates=(GateMode.STANDARD, GateMode.GATE_A_FORMULA_STRIPPED, GateMode.GATE_B_COUNTERFACTUAL_HISTORY),
        priors=(PriorQuality.CORRECT_OUT_OF_SCOPE, PriorQuality.WRONG_PLAUSIBLE),
        info_conditions=("HH",),
        q_id_levels=("full",),
        seeds=(0,),
        max_obs_budget=24,
        max_candidate_evals=56,
        max_verification_calls=10,
        n_bootstrap=200,
    )
    assert out["verdict"]["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "PASS"

    expected_files = [
        "results.jsonl",
        "summary_by_cell.csv",
        "kill_gate_verdict.json",
        "kill_gate_report.md",
        "manifest_sha256.json",
    ]
    for fname in expected_files:
        assert (tmp_path / fname).exists(), f"Missing artifact {fname}"

    manifest = json.loads((tmp_path / "manifest_sha256.json").read_text(encoding="utf-8"))
    for fname, recorded_sha in manifest["files_sha256"].items():
        actual_sha = hashlib.sha256((tmp_path / fname).read_bytes()).hexdigest()
        assert actual_sha == recorded_sha
