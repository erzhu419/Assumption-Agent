"""Integration tests for Round 2 hardened fit accounting, fairness, anti-memorization gates, and Kill-Gate evaluator."""

from __future__ import annotations

import dataclasses
import copy
import hashlib
import itertools
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from cad_rsi import baselines
from cad_rsi.baselines import run_arm
from cad_rsi.data_matrix import get_info_quality_specs
from cad_rsi.metrics_and_gates import (
    compute_fair_coverage_contrast,
    compute_nested_cluster_regime_summary,
    evaluate_kill_gates,
    evaluate_phase26_confirmation_gate,
    evaluate_run_metrics,
    holm_bonferroni,
    paired_bootstrap_stats,
)
from cad_rsi.priors_and_experts import (
    build_expert_grammar,
    build_prior_contracts,
    build_rag_corpus,
    retrieve_from_rag_corpus,
    score_candidate_with_grammar,
)
from cad_rsi.runner import _build_markdown_report, run_experiment_matrix
from cad_rsi.types import (
    AccountMetrics,
    ArmName,
    BudgetExceededError,
    BudgetLedger,
    FittedHypothesis,
    GateMode,
    PriorQuality,
    RevisionOperator,
    RunResult,
)
from cad_rsi.worlds import Microworld, get_world, list_worlds


@pytest.mark.parametrize("gate", tuple(GateMode))
@pytest.mark.parametrize("world_id", list_worlds())
def test_independent_fit_spy_reconciles_all_arms_and_comparator_samples(monkeypatch, gate, world_id):
    original_fit = Microworld.fit_mechanism
    calls = []

    def counted_fit(self, mech_id, X, y, rng=None, **kwargs):
        calls.append((self, mech_id, np.array(X, copy=True), np.array(y, copy=True)))
        return original_fit(self, mech_id, X, y, rng=rng, **kwargs)

    monkeypatch.setattr(Microworld, "fit_mechanism", counted_fit)
    info = get_info_quality_specs("full")["HH"]
    for arm in ArmName:
        calls.clear()
        learner = get_world(world_id)
        heldout, _ = learner.heldout_grid()
        heldout_rows = set(map(tuple, heldout))
        run = run_arm(
            learner, arm, PriorQuality.CORRECT_OUT_OF_SCOPE, gate, info, seed=7,
            max_obs_budget=26, max_candidate_evals=60,
        )
        assert sum(call[0] is learner for call in calls) == run.budget["used_evals"]
        assert learner.fit_call_count == run.budget["used_evals"]
        comparator_fits = [call for call in calls if call[0] is not learner]
        diag = run.selected_hypothesis["_eval_diagnostics"]
        assert len(comparator_fits) == diag["gate_b_comparator_fits"] == diag["gate_b_changed_tiles"]
        if gate == GateMode.GATE_B_COUNTERFACTUAL_HISTORY:
            assert comparator_fits
            assert len({call[0] for call in comparator_fits}) == 1
            quality = PriorQuality.CORRECT_OUT_OF_SCOPE
            for evaluator, mech, X_train, y_train in comparator_fits:
                assert heldout_rows.isdisjoint(map(tuple, X_train))
                assert any(
                    evaluator.get_textbook_revision_mech(scope.scope_id, quality) == mech
                    and np.allclose(y_train, evaluator.eval_ground_truth(
                        X_train, [scope.scope_id] * len(X_train), quality, gate
                    ))
                    for scope in evaluator.scopes
                )
        else:
            assert not comparator_fits


@pytest.mark.parametrize("world_id", list_worlds())
def test_formula_rag_arm_skips_corpus_and_retrieval_under_gate_a(monkeypatch, world_id):
    build = Mock(wraps=build_rag_corpus)
    retrieve = Mock(wraps=retrieve_from_rag_corpus)
    monkeypatch.setattr(baselines, "build_rag_corpus", build)
    monkeypatch.setattr(baselines, "retrieve_from_rag_corpus", retrieve)

    world = get_world(world_id)
    info = get_info_quality_specs()["HH"]
    run_arm(world, ArmName.B_FORMULA_RAG, PriorQuality.OUTDATED, GateMode.GATE_A_FORMULA_STRIPPED,
            info, seed=3, max_obs_budget=26, max_candidate_evals=60)
    build.assert_not_called()
    retrieve.assert_not_called()

    run_arm(world, ArmName.B_FORMULA_RAG, PriorQuality.OUTDATED, GateMode.STANDARD,
            info, seed=3, max_obs_budget=26, max_candidate_evals=60)
    build.assert_called_once_with(world)
    retrieve.assert_called_once()
    query, corpus, _ = retrieve.call_args.args
    assert query and corpus


@pytest.mark.parametrize(("world_id", "quality", "origin", "op", "changed_tiles", "adapted"), [
    ("world_a_dynamics", PriorQuality.WRONG_PLAUSIBLE, "trajectory", RevisionOperator.MECHANISM_REPLACEMENT, 3, 1.0),
    ("world_c_growth", PriorQuality.OUTDATED, "b0_explore", None, 2, 0.0),
    ("world_c_growth", PriorQuality.OUTDATED, "b0_explore", RevisionOperator.MECHANISM_REPLACEMENT, 2, 1.0),
])
def test_gate_b_exact_counterfactual_winner(world_id, quality, origin, op, changed_tiles, adapted):
    world = get_world(world_id)
    gate = GateMode.GATE_B_COUNTERFACTUAL_HISTORY
    mechs, params, _ = world.ground_truth_spec(quality, gate)
    if world_id == "world_a_dynamics":
        std_mechs, std_params, _ = world.ground_truth_spec(quality, GateMode.STANDARD)
        assert mechs["omega_0"] == std_mechs["omega_0"]
        assert (std_params["omega_0"][-1], params["omega_0"][-1]) == (3.2, 3.5)

    winner = FittedHypothesis(
        mech_id=mechs["omega_0"], primitives=world.get_mechanism_spec(mechs["omega_0"]).primitives,
        params=params["omega_0"], scope_mechanisms=mechs, scope_params=params,
        train_mse=0.0, bic_score=0.0, origin=origin, revision_op=op,
    )
    metrics, diagnostics = evaluate_run_metrics(
        world, winner, [], {}, {}, build_prior_contracts(world, quality, gate), quality, gate, {}, {},
    )
    assert diagnostics["gate_b_changed_tiles"] == changed_tiles
    assert diagnostics["gate_b_replayed_textbook_rate"] == 0.0
    assert metrics.counterfactual_adapted == adapted
    assert metrics.recovery_under_bad_prior == 1.0


def test_adversarial_missing_cell_bad_prior_collapse_and_gate_b_evidence():
    """Start from four GO gates and exercise each failure independently and together."""
    world = get_world("world_a_dynamics")
    qualities = (PriorQuality.OUTDATED, PriorQuality.WRONG_PLAUSIBLE, PriorQuality.CORRECT_OUT_OF_SCOPE)
    prototype = run_arm(
        world, ArmName.A_PURE_DATA, qualities[0], GateMode.STANDARD, get_info_quality_specs()["HH"],
        seed=0, max_obs_budget=26, max_candidate_evals=60,
    )
    cells = list(itertools.product(range(7), GateMode, qualities))
    expected = {(s, world.world_id, g.value, q.value, "HH", "full") for s, g, q in cells}
    full = ArmName.F_FULL_BIDIRECTIONAL
    plus_b0 = {full, ArmName.F_MINUS_TRAJECTORY, ArmName.A_FAIR_COVERAGE}

    def fixture(*defects):
        records = []
        for seed, gate, quality in cells:
            if "missing_cell" in defects and (seed, gate, quality) == cells[0]:
                continue
            for arm in ArmName:
                outdated_f = quality == PriorQuality.OUTDATED and arm == full
                retention = float(not (outdated_f and "retention" in defects))
                recovery = float(arm == full and not (outdated_f and "recovery" in defects))
                replay = 0.0
                if arm == ArmName.E_EXPERT_TRAJECTORY and "e_replay" in defects:
                    replay = 1.0
                if arm == full and "missing_f_replay" in defects:
                    replay = None
                false_rev = None if "no_valid_pairs" in defects else float(arm == full and "false_rev" in defects)
                diag = {"gate_b_replayed_textbook_rate": replay, "false_revision_rate_valid": false_rev,
                        "gate_c_prim_f1": float(arm == ArmName.D_EXPERT_GRAMMAR)}
                gain = 0.3 if arm == full else 0.2 if arm == ArmName.D_EXPERT_GRAMMAR else 0.1
                records.append(dataclasses.replace(
                    prototype, seed=seed, gate_mode=gate, prior_quality=quality, arm=arm,
                    budget={
                        **prototype.budget,
                        "b0_reserved_obs": 3 if arm in plus_b0 else 0,
                        "b0_reserved_evals": 10 if arm in plus_b0 else 0,
                    },
                    selected_hypothesis={"_eval_diagnostics": diag},
                    metrics=dataclasses.replace(
                        prototype.metrics, prior_rejection_recall=float(arm == full),
                        recovery_under_bad_prior=recovery, retention_good_theory=retention,
                        discovery_per_unit_cost=gain, counterfactual_adapted=float(arm == full),
                    ),
                ))
        return records

    def evaluate(*defects, is_smoke=False):
        return evaluate_kill_gates(
            fixture(*defects), n_bootstrap=200, expected_cell_keys=expected, is_smoke=is_smoke,
        )

    assert evaluate()["overall_verdict"] == "GO"
    assert evaluate(is_smoke=True)["overall_verdict"] == "INCOMPLETE_SMOKE"
    kg2 = "KG2_bad_prior_rejection_and_recovery"
    kg4 = "KG4_counterfactual_trajectory_gate_b"
    for defect in ("retention", "recovery"):
        assert evaluate(defect)["gates"][kg2]["status"] == "KILL"
    for defect in ("missing_f_replay", "no_valid_pairs"):
        assert evaluate(defect)["gates"][kg4]["status"] == "INCOMPLETE"
    for defect in ("e_replay", "false_rev"):
        assert evaluate(defect)["gates"][kg4]["status"] != "GO"
    combined = ("recovery", "e_replay", "missing_f_replay", "no_valid_pairs")
    assert evaluate(*combined)["overall_verdict"] != "GO"
    with pytest.raises(ValueError, match="missing="):
        evaluate("missing_cell", *combined)


@pytest.mark.parametrize("scale", [1e-13, 1e-17])
def test_small_sign_flip_is_scale_relative(scale):
    stats = paired_bootstrap_stats(np.full(3, scale), np.zeros(3))
    assert stats["p_method"] == "exact_sign_flip"
    assert stats["p_value"] == 0.25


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

        if arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY, ArmName.A_FAIR_COVERAGE):
            assert res.budget["b0_reserved_obs"] > 0
            assert res.budget["b0_used_obs"] <= res.budget["b0_reserved_obs"]
            assert res.budget["b0_used_evals"] <= res.budget["b0_reserved_evals"]
            if arm in (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY):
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


@pytest.mark.parametrize("arm", [
    ArmName.A_PURE_DATA, ArmName.B_FORMULA_RAG, ArmName.D_EXPERT_GRAMMAR, ArmName.E_EXPERT_TRAJECTORY,
])
def test_live_data_only_queries_maximize_unweighted_variance_per_cost(monkeypatch, arm):
    select = baselines._select_cost_aware_disagreement
    calls = []

    def check(world, models, rng):
        pool_rng = copy.deepcopy(rng)
        candidates = []
        for scope in world.scopes:
            X = world.sample_points_in_scope(scope.scope_id, 4, pool_rng)
            predictions = [baselines.predict_hypothesis(world, h, X, [scope.scope_id] * len(X)) for h in models]
            candidates.extend(zip(np.var(predictions, axis=0) / scope.exp_cost, X))
        _, expected = max(candidates, key=lambda pair: pair[0])
        x, scope = select(world, models, rng)
        np.testing.assert_array_equal(x, expected)
        calls.append(scope.scope_id)
        return x, scope

    monkeypatch.setattr(baselines, "_select_cost_aware_disagreement", check)
    run_arm(
        get_world("world_b_eos"), arm, PriorQuality.OUTDATED, GateMode.STANDARD,
        get_info_quality_specs()["HH"], seed=1, max_obs_budget=26, max_candidate_evals=60,
    )
    assert len(calls) == 15


@pytest.mark.parametrize("arm", [ArmName.C_STATIC_CONSTRAINTS, ArmName.E_EXPERT_TRAJECTORY])
def test_live_gate_c_screen_fits_shared_compositions(monkeypatch, arm):
    world = get_world("world_a_dynamics")
    compose = world.compose_mechanism_from_primitives
    fit = world.fit_mechanism
    composed_ids = set()
    fitted_ids = set()
    base_ids = {sp.mech_id for sp in world.base_candidate_library()}

    def record_compose(primitives, gate_mode):
        assert gate_mode == GateMode.GATE_C_UNSEEN_COMPOSITION
        spec = compose(primitives, gate_mode)
        if spec is not None and spec.mech_id not in base_ids:
            composed_ids.add(spec.mech_id)
        return spec

    def record_fit(mech_id, X, y, rng=None):
        fitted_ids.add(mech_id)
        return fit(mech_id, X, y, rng)

    monkeypatch.setattr(world, "compose_mechanism_from_primitives", record_compose)
    monkeypatch.setattr(world, "fit_mechanism", record_fit)
    result = run_arm(
        world, arm, PriorQuality.OUTDATED, GateMode.GATE_C_UNSEEN_COMPOSITION,
        get_info_quality_specs()["HH"], seed=1, max_obs_budget=26, max_candidate_evals=60,
    )
    assert composed_ids & fitted_ids
    assert world.fit_call_count == result.budget["used_evals"] <= 60
    if arm == ArmName.C_STATIC_CONSTRAINTS:
        assert all(v > 0.5 for states in result.final_z_posteriors.values() for v in states.values())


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


def test_f_active_search_is_independent_of_certification_at_34_evals(monkeypatch) -> None:
    from cad_rsi import baselines

    original_query = baselines.query_real_experiment
    original_fit = baselines._fit_global_hypothesis
    original_gains = baselines._scheduler_gains
    fitted_on = {}
    active_points = []
    change_validation = False

    def query(*args, **kwargs):
        pt = original_query(*args, **kwargs)
        if pt.source_tag == "reserved_val" and change_validation:
            return dataclasses.replace(pt, y=pt.y * -1000 + 1e4)
        if pt.source_tag in ("joint_mi", "b0_isolated"):
            active_points.append((pt.source_tag, pt.x))
        return pt

    def traced_fit(world, spec, obs, *args, **kwargs):
        hyp = original_fit(world, spec, obs, *args, **kwargs)
        if hyp is not None:
            fitted_on[id(hyp)] = {pt.x for pt in obs}
        return hyp

    def checked_gains(world, hyps, train, fold, *args):
        assert fold and all(pt.source_tag == "init" for pt in fold)
        fold_x = {pt.x for pt in fold}
        assert fold_x.isdisjoint(pt.x for pt in train)
        assert all(fold_x.isdisjoint(fitted_on[id(h)]) for h in hyps)
        assert all(pt.source_tag != "reserved_val" for pt in train)
        gains = original_gains(world, hyps, train, fold, *args)
        # Doubling the price of just the last query changes only the two actions using it.
        latest = train[-1]
        repriced = [*train[:-1], dataclasses.replace(latest, cost=2 * latest.cost)]
        scaled = original_gains(world, hyps, repriced, fold, *args)
        assert scaled[0] == pytest.approx(gains[0])
        assert scaled[1] == pytest.approx(gains[1] / 2)
        assert scaled[2] * (1 + 2 * latest.cost) == pytest.approx(gains[2] * (1 + latest.cost))
        return gains

    monkeypatch.setattr(baselines, "query_real_experiment", query)
    monkeypatch.setattr(baselines, "_fit_global_hypothesis", traced_fit)
    monkeypatch.setattr(baselines, "_scheduler_gains", checked_gains)
    runs = []
    for change_validation in (False, True):
        active_points.clear()
        result = run_arm(
            get_world("world_a_dynamics"), ArmName.F_FULL_BIDIRECTIONAL,
            PriorQuality.OUTDATED, GateMode.STANDARD, get_info_quality_specs()["HH"],
            seed=17, max_obs_budget=26, max_candidate_evals=34,
        )
        assert active_points and result.scheduler_trace
        assert 0 < result.budget["used_evals"] <= 34
        runs.append((active_points.copy(), result.scheduler_trace))
    assert runs[0] == runs[1]


def test_f_stage2_checks_live_and_final_frozen_predictions(monkeypatch) -> None:
    from cad_rsi import baselines
    from cad_rsi.types import DiagnosisCause

    original_query = baselines.query_real_experiment
    original_predict = baselines.predict_hypothesis
    original_gain = baselines._compute_mapping_perm_gain
    original_fit = baselines._fit_global_hypothesis
    fitted_on = {}
    bad_points = set()
    mapped = []

    def query(*args, **kwargs):
        pt = original_query(*args, **kwargs)
        if pt.source_tag == "joint_mi" and not bad_points:
            bad_points.add(pt.x)
        return pt

    def predict(world, hyp, X, sids):
        if len(X) == 1 and tuple(X[0]) in bad_points:
            return np.array([np.nan])
        return original_predict(world, hyp, X, sids)

    def fit(world, spec, obs, *args, **kwargs):
        hyp = original_fit(world, spec, obs, *args, **kwargs)
        if hyp is not None:
            fitted_on[id(hyp)] = tuple(obs)
        return hyp

    def check_map(world, refs, points, residuals):
        for ref, point, residual in zip(refs, points, residuals, strict=True):
            training = fitted_on[id(ref)]
            assert training and all(pt.scope_id == point.scope_id for pt in training)
            assert point.x not in {pt.x for pt in training}
            pred = original_predict(world, ref, np.array([point.x]), [point.scope_id])
            assert point.y - pred[0] == pytest.approx(residual)
        if len(points) >= 3:
            mapped.append(points[0].scope_id)
        return original_gain(world, refs, points, residuals)

    monkeypatch.setattr(baselines, "query_real_experiment", query)
    monkeypatch.setattr(baselines, "predict_hypothesis", predict)
    monkeypatch.setattr(baselines, "_compute_mapping_perm_gain", check_map)
    monkeypatch.setattr(baselines, "_fit_global_hypothesis", fit)
    monkeypatch.setattr(baselines.SequentialValidityTracker, "has_crossed", lambda self, pid, sid: True)
    res = run_arm(
        get_world("world_a_dynamics"), ArmName.F_FULL_BIDIRECTIONAL, PriorQuality.OUTDATED,
        GateMode.STANDARD, get_info_quality_specs()["HH"], seed=3,
        max_obs_budget=36, max_candidate_evals=64,
    )
    assert mapped
    failures = [d for d in res.diagnosis_trace if d["stage2_cause"] == DiagnosisCause.IMPLEMENTATION_ERROR.value]
    assert {d["phase"] for d in failures} == {"live", "final"}
    assert all(not d["stage3_authorize_aufhebung"] for d in failures)


@pytest.mark.parametrize("proposal_wins", [False, True])
def test_f_revision_attribution_requires_executed_winning_proposal(monkeypatch, proposal_wins) -> None:
    from cad_rsi import baselines
    from cad_rsi.types import RevisionOperator, ValidityState

    # Isolate Stage 3: one released tile and one history-proposed operator.
    released = "omega_0"
    operator = RevisionOperator.LATENT_VAR_INTRO
    generic_mid = None
    proposed_mid = None
    fit_costs = []
    original_fit = baselines._fit_scope_wise_piecewise
    original_loss = baselines._score_hyp_empirical

    def state(self, pid, sid):
        return ValidityState.INAPPLICABLE if sid == released else ValidityState.UNKNOWN

    def propose(base, anomaly, pattern, trajectories, specs):
        nonlocal proposed_mid
        spec = next(sp for sp in specs if sp.mech_id not in (generic_mid, base.mech_id))
        proposed_mid = spec.mech_id
        return [(spec, operator, 1.0)]

    def scoped_fit(world, choices, fitted, obs, ledger, branch, origin, rng, scale, fallback, **kwargs):
        nonlocal generic_mid
        if origin == "aufhebung" and kwargs.get("revision_op") is None:
            generic_mid = fallback.scope_mechanisms[released]
        before = ledger.used_evals
        hyp = original_fit(world, choices, fitted, obs, ledger, branch, origin, rng, scale, fallback, **kwargs)
        if kwargs.get("revision_op") == operator:
            assert {sid: [s.mech_id for s in specs] for sid, specs in choices.items()} == {released: [proposed_mid]}
            fit_costs.append(ledger.used_evals - before)
            assert hyp.scope_mechanisms[released] == proposed_mid
            assert all(hyp.scope_params[s] == fallback.scope_params[s] for s in hyp.scope_params if s != released)
        return hyp

    def loss(world, hyp, obs, scale):
        if hyp.origin == "aufhebung":
            if hyp.revision_op is None:
                return -1.0
            return -2.0 if proposal_wins else -0.5
        return original_loss(world, hyp, obs, scale)

    monkeypatch.setattr(baselines.SequentialValidityTracker, "get_state", state)
    monkeypatch.setattr(baselines, "propose_trajectory_revisions", propose)
    monkeypatch.setattr(baselines, "_fit_scope_wise_piecewise", scoped_fit)
    monkeypatch.setattr(baselines, "_score_hyp_empirical", loss)
    monkeypatch.setattr(baselines, "_validation_nmse", lambda world, hyp, obs: 0.0 if hyp.is_elevated else 1.0)
    res = run_arm(
        get_world("world_a_dynamics"), ArmName.F_FULL_BIDIRECTIONAL, PriorQuality.OUTDATED,
        GateMode.GATE_B_COUNTERFACTUAL_HISTORY, get_info_quality_specs()["HH"], seed=3,
        max_obs_budget=28, max_candidate_evals=64,
    )
    assert fit_costs == [1]
    assert res.selected_hypothesis["is_elevated"]
    assert res.selected_hypothesis["revision_op"] == (operator.value if proposal_wins else None)


# ===========================================================================
# Round 6 Tests: 3-Layer Certification, Split Gate B, Nested Cluster Bootstrap
# ===========================================================================


def _make_synthetic_run(
    *,
    seed: int,
    world_id: str,
    arm: ArmName,
    gate_mode: GateMode = GateMode.STANDARD,
    prior_quality: PriorQuality = PriorQuality.CORRECT_OUT_OF_SCOPE,
    info_condition: str = "HH",
    q_id_level: str = "full",
    disc_val: float = 1.0,
    disc_cost: float = 0.02,
    retention: float = 1.0,
    is_certified: bool = True,
    eval_diag: dict | None = None,
) -> RunResult:
    b0_arms = (ArmName.F_FULL_BIDIRECTIONAL, ArmName.F_MINUS_TRAJECTORY, ArmName.A_FAIR_COVERAGE)
    b0_obs = 4 if arm in b0_arms else 0
    b0_evals = 10 if arm in b0_arms else 0
    diag = dict(eval_diag or {})
    far_global = float(diag.get("far_global", 1.0 if (is_certified and disc_val < 0.5) else 0.0))
    metrics = AccountMetrics(
        retention_good_theory=retention,
        discovery_validated=disc_val,
        discovery_per_unit_cost=disc_cost,
        certification_false_accept_rate=far_global,
        recovery_under_bad_prior=disc_val if prior_quality != PriorQuality.CORRECT_IN_SCOPE else float("nan"),
        prior_rejection_recall=1.0 if arm == ArmName.F_FULL_BIDIRECTIONAL else 0.0,
        prior_adoption_precision=1.0,
        scope_id_accuracy=1.0,
        historical_preservation=1.0,
        active_info_gain_total=0.1,
        active_info_gain_M=0.05,
        active_info_gain_z=0.05,
        heldout_mse_all=0.01 if disc_val >= 0.5 else 5.0,
        heldout_mse_in_scope=0.01,
        heldout_mse_out_scope=0.01 if disc_val >= 0.5 else 5.0,
        counterfactual_adapted=float(diag.get("dialectical_revision_adaptation", float("nan")))
        if gate_mode == GateMode.GATE_B_COUNTERFACTUAL_HISTORY
        else float("nan"),
        provenance_violations=0,
    )
    return RunResult(
        seed=seed,
        world_id=world_id,
        arm=arm,
        gate_mode=gate_mode,
        prior_quality=prior_quality,
        info_condition=info_condition,
        metrics=metrics,
        budget={
            "max_obs_budget": 36,
            "max_candidate_evals": 80,
            "max_verification_calls": 12,
            "b0_reserved_obs": b0_obs,
            "b0_reserved_evals": b0_evals,
            "used_obs": 30,
            "used_evals": 40,
            "used_verifications": 2,
            "b0_used_obs": b0_obs,
            "b0_used_evals": b0_evals,
            "total_exp_cost": 45.0,
        },
        selected_hypothesis={"mech_id": "synthetic", "_eval_diagnostics": diag},
        final_z_posteriors={},
        scheduler_trace=[],
        diagnosis_trace=[],
        q_id_level=q_id_level,
        is_certified=is_certified,
        scope_query_counts={"omega_0": 10, "omega_1": 10, "omega_2": 10},
    )


def test_three_layer_certification_diagnostics() -> None:
    """V1-P0-3: Verify local/scope/global certification FAR, uncertifiable state, and arm_summary aggregation."""
    world = get_world("world_a_dynamics")
    pq = PriorQuality.CORRECT_OUT_OF_SCOPE
    gm = GateMode.STANDARD
    priors = build_prior_contracts(world, pq, gm)
    mechs, params, _ = world.ground_truth_spec(pq, gm)

    # 1. Accurate ground-truth hypothesis with all 3 layers certified -> 0 FAR across all layers
    hyp_good = FittedHypothesis(
        mech_id=mechs["omega_0"],
        primitives=world.get_mechanism_spec(mechs["omega_0"]).primitives,
        params=params["omega_0"],
        scope_mechanisms=mechs,
        scope_params=params,
        train_mse=0.0,
        bic_score=0.0,
        origin="aufhebung",
    )
    m_good, d_good = evaluate_run_metrics(
        world, hyp_good, [], {}, {}, priors, pq, gm, {"total_exp_cost": 40.0}, {},
        is_certified=True,
        cert_details={
            "local_certified": True,
            "scope_certified": True,
            "global_certified": True,
            "val_global_nmse": 0.002,
            "val_global_ucb": 0.004,
            "val_scope_nmses": {"omega_0": 0.001, "omega_1": 0.002, "omega_2": 0.003},
            "val_scope_counts": {"omega_0": 4, "omega_1": 4, "omega_2": 4},
            "uncertifiable_reason": None,
        },
    )
    assert m_good.discovery_validated == 1.0
    assert m_good.certification_false_accept_rate == 0.0
    assert d_good["cert_local_certified"] is True
    assert d_good["cert_scope_certified"] is True
    assert d_good["cert_global_certified"] is True
    assert d_good["far_local"] == 0.0
    assert d_good["far_scope"] == 0.0
    assert d_good["far_global"] == 0.0
    assert d_good["uncertifiable"] == 0.0
    assert d_good["uncertifiable_reason"] is None

    # 2. Bad hypothesis with local & scope certified, but global honestly uncertifiable
    wrong_spec = world.get_mechanism_spec("a_wrong_positive_spring")
    hyp_bad = FittedHypothesis(
        mech_id=wrong_spec.mech_id,
        primitives=wrong_spec.primitives,
        params=(5.0, 0.2),
        scope_mechanisms={"omega_0": wrong_spec.mech_id, "omega_1": wrong_spec.mech_id, "omega_2": wrong_spec.mech_id},
        scope_params={"omega_0": (5.0, 0.2), "omega_1": (5.0, 0.2), "omega_2": (5.0, 0.2)},
        train_mse=10.0,
        bic_score=100.0,
        origin="data",
    )
    m_uncert, d_uncert = evaluate_run_metrics(
        world, hyp_bad, [], {}, {}, priors, pq, gm, {"total_exp_cost": 40.0}, {},
        is_certified=False,
        cert_details={
            "local_certified": True,
            "scope_certified": True,
            "global_certified": False,
            "val_global_nmse": 0.10,
            "val_global_ucb": 0.16,
            "val_scope_nmses": {"omega_0": 0.05},
            "val_scope_counts": {"omega_0": 4},
            "uncertifiable_reason": "incomplete_scope_coverage",
        },
    )
    assert m_uncert.discovery_validated == 0.0
    assert m_uncert.certification_false_accept_rate == 0.0
    assert d_uncert["far_local"] == 1.0
    assert d_uncert["far_scope"] == 1.0
    assert d_uncert["far_global"] == 0.0
    assert d_uncert["uncertifiable"] == 1.0
    assert d_uncert["uncertifiable_reason"] == "incomplete_scope_coverage"

    # 3. Single-scope-wrong hypothesis (exact on omega_0 & omega_1, bad on omega_2) with scope_certified=True
    bad_o2_mechs = {**mechs, "omega_2": wrong_spec.mech_id}
    bad_o2_params = {**params, "omega_2": (5.0, 0.2)}
    hyp_one_bad = FittedHypothesis(
        mech_id=mechs["omega_0"],
        primitives=world.get_mechanism_spec(mechs["omega_0"]).primitives,
        params=params["omega_0"],
        scope_mechanisms=bad_o2_mechs,
        scope_params=bad_o2_params,
        train_mse=2.0,
        bic_score=20.0,
        origin="data",
    )
    _, d_one_bad = evaluate_run_metrics(
        world, hyp_one_bad, [], {}, {}, priors, pq, gm, {"total_exp_cost": 40.0}, {},
        is_certified=False,
        cert_details={
            "local_certified": False,
            "scope_certified": True,
            "global_certified": False,
            "uncertifiable_reason": "ucb_exceeded",
        },
    )
    assert d_one_bad["far_local"] == 0.0
    assert d_one_bad["far_scope"] == 1.0
    assert d_one_bad["far_global"] == 0.0
    assert d_one_bad["uncertifiable"] == 1.0

    # 4. Backward compatibility when cert_details=None
    m_leg, d_leg = evaluate_run_metrics(
        world, hyp_bad, [], {}, {}, priors, pq, gm, {"total_exp_cost": 40.0}, {},
        is_certified=True,
        cert_details=None,
    )
    assert m_leg.certification_false_accept_rate == 1.0
    assert d_leg["far_local"] == 1.0
    assert d_leg["far_scope"] == 1.0
    assert d_leg["far_global"] == 1.0
    assert d_leg["uncertifiable"] == 0.0

    # 5. arm_summary aggregation for far_local, far_scope, far_global, uncertifiable_rate, cert_precision
    r1 = _make_synthetic_run(
        seed=0, world_id="world_a_dynamics", arm=ArmName.F_FULL_BIDIRECTIONAL,
        disc_val=1.0, is_certified=True, eval_diag=d_good,
    )
    r2 = _make_synthetic_run(
        seed=1, world_id="world_a_dynamics", arm=ArmName.F_FULL_BIDIRECTIONAL,
        disc_val=0.0, is_certified=False, eval_diag=d_uncert,
    )
    r3 = _make_synthetic_run(
        seed=2, world_id="world_a_dynamics", arm=ArmName.F_FULL_BIDIRECTIONAL,
        disc_val=0.0, is_certified=True, eval_diag=d_leg,
    )
    verdict = evaluate_kill_gates([r1, r2, r3], n_bootstrap=100, seed=42)
    f_row = verdict["arm_summary"][ArmName.F_FULL_BIDIRECTIONAL.value]
    assert f_row["far_local"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert f_row["far_scope"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert f_row["far_global"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    assert f_row["uncertifiable_rate"] == pytest.approx(1.0 / 3.0, abs=1e-3)
    # 2 globally certified runs (r1 true positive, r3 false positive) -> precision = 0.5
    assert f_row["cert_precision"] == pytest.approx(0.5, abs=1e-4)


def test_split_gate_b_counterfactual_metrics() -> None:
    """V1-P1-6: Separate counterfactual_model_adaptation from dialectical_revision_adaptation."""
    world = get_world("world_c_growth")
    pq = PriorQuality.OUTDATED
    gm = GateMode.GATE_B_COUNTERFACTUAL_HISTORY
    priors = build_prior_contracts(world, pq, gm)
    mechs, params, _ = world.ground_truth_spec(pq, gm)

    # b0_explore with revision_op=None -> model adapted (1.0), dialectical revision NOT credited (0.0)
    hyp_b0_no_op = FittedHypothesis(
        mech_id=mechs["omega_0"],
        primitives=world.get_mechanism_spec(mechs["omega_0"]).primitives,
        params=params["omega_0"],
        scope_mechanisms=mechs,
        scope_params=params,
        train_mse=0.0,
        bic_score=0.0,
        origin="b0_explore",
        revision_op=None,
    )
    m_b0, d_b0 = evaluate_run_metrics(world, hyp_b0_no_op, [], {}, {}, priors, pq, gm, {}, {})
    assert d_b0["counterfactual_model_adaptation"] == 1.0
    assert d_b0["dialectical_revision_adaptation"] == 0.0
    assert m_b0.counterfactual_adapted == 0.0

    # b0_explore WITH explicit revision_op -> BOTH 1.0
    hyp_b0_op = dataclasses.replace(hyp_b0_no_op, revision_op=RevisionOperator.MECHANISM_REPLACEMENT)
    m_b0_op, d_b0_op = evaluate_run_metrics(world, hyp_b0_op, [], {}, {}, priors, pq, gm, {}, {})
    assert d_b0_op["counterfactual_model_adaptation"] == 1.0
    assert d_b0_op["dialectical_revision_adaptation"] == 1.0
    assert m_b0_op.counterfactual_adapted == 1.0

    # Verify arm_summary aggregates both fields
    r_b0 = _make_synthetic_run(
        seed=0, world_id="world_c_growth", arm=ArmName.F_FULL_BIDIRECTIONAL,
        gate_mode=gm, prior_quality=pq, eval_diag=d_b0,
    )
    r_op = _make_synthetic_run(
        seed=1, world_id="world_c_growth", arm=ArmName.F_FULL_BIDIRECTIONAL,
        gate_mode=gm, prior_quality=pq, eval_diag=d_b0_op,
    )
    verdict = evaluate_kill_gates([r_b0, r_op], n_bootstrap=100, seed=42)
    f_row = verdict["arm_summary"][ArmName.F_FULL_BIDIRECTIONAL.value]
    assert f_row["counterfactual_model_adaptation"] == pytest.approx(1.0, abs=1e-4)
    assert f_row["dialectical_revision_adaptation"] == pytest.approx(0.5, abs=1e-4)
    assert f_row["counterfactual_adapted"] == pytest.approx(0.5, abs=1e-4)


def test_nested_cluster_regime_summary_and_markdown_rendering() -> None:
    """V1-P0-2: Deterministic nested-best-single cluster bootstrap, exact 2^9 sign-flip, per-world & MD report."""
    worlds = list_worlds()
    best_arm_by_world = {
        "world_a_dynamics": ArmName.A_PURE_DATA,
        "world_b_eos": ArmName.B_FORMULA_RAG,
        "world_c_growth": ArmName.D_EXPERT_GRAMMAR,
    }
    records: list[RunResult] = []
    for wid in worlds:
        for seed in (0, 1, 2):
            for cond, qid in (("LH", "low"), ("HH", "full")):
                for arm in ArmName:
                    is_low_fid = cond == "LH"
                    if arm == ArmName.F_FULL_BIDIRECTIONAL:
                        dc = 0.030 + 0.001 * seed if is_low_fid else 0.015
                    elif arm == best_arm_by_world[wid]:
                        dc = 0.020 + 0.001 * seed if is_low_fid else 0.025
                    else:
                        dc = 0.012 if is_low_fid else 0.018
                    records.append(
                        _make_synthetic_run(
                            seed=seed,
                            world_id=wid,
                            arm=arm,
                            gate_mode=GateMode.STANDARD,
                            prior_quality=PriorQuality.CORRECT_OUT_OF_SCOPE,
                            info_condition=cond,
                            q_id_level=qid,
                            disc_val=1.0 if dc >= 0.020 else 0.0,
                            disc_cost=dc,
                            retention=1.0 if arm == ArmName.F_FULL_BIDIRECTIONAL else 0.5,
                            is_certified=True,
                            eval_diag={
                                "cert_local_certified": True,
                                "cert_scope_certified": True,
                                "cert_global_certified": True,
                                "far_local": 0.0,
                                "far_scope": 0.0,
                                "far_global": 0.0,
                                "uncertifiable": 0.0,
                            },
                        )
                    )

    v1 = evaluate_kill_gates(records, n_bootstrap=400, seed=123)
    v2 = evaluate_kill_gates(records, n_bootstrap=400, seed=123)
    assert v1["cluster_regime_summary"] == v2["cluster_regime_summary"]

    crs = v1["cluster_regime_summary"]
    assert "LOW_q_fid (LH+LL)" in crs
    assert "HIGH_q_fid (HH+HL)" in crs
    assert "LOW_q_id (low)" in crs
    assert "FULL_q_id (full)" in crs

    # LOW_q_fid: 9 (world, seed) clusters, F strictly beats every single arm by +0.010..+0.019 in all 9 clusters
    low_fid = crs["LOW_q_fid (LH+LL)"]
    assert low_fid["n_cells"] == 9
    ws_low = low_fid["nested_cluster_world_seed"]
    assert ws_low["n_clusters"] == 9
    assert ws_low["p_method"] == "exact_sign_flip"
    # All 9 cluster differences are strictly positive -> exact two-sided p = 2 / 2^9 = 1/256
    assert ws_low["intersection_union_max_p"] == pytest.approx(2.0 / 512.0, abs=1e-9)
    assert all(p == pytest.approx(2.0 / 512.0, abs=1e-9) for p in ws_low["exact_sign_flip_p_by_arm"].values())
    assert ws_low["ci_low"] > 0.0
    assert ws_low["obs_diff"] > 0.0

    # Per-world heterogeneity identifies each world's distinct best single-sided arm
    for wid, expected_best in best_arm_by_world.items():
        w_info = low_fid["per_world"][wid]
        assert w_info["n_cells"] == 3
        assert w_info["best_single_arm"] == expected_best.value
        assert w_info["rel_gain_dc"] > 0.40

    # HIGH_q_fid: F loses to best single arm across all 9 clusters -> CI strictly < 0
    high_fid = crs["HIGH_q_fid (HH+HL)"]
    ws_high = high_fid["nested_cluster_world_seed"]
    assert ws_high["ci_high"] < 0.0
    assert ws_high["obs_diff"] < 0.0

    # Markdown report serializer renders Sections 3b & 4b cleanly
    md = _build_markdown_report(
        v1,
        run_meta={
            "timestamp_utc": "2026-12-05T00:00:00Z",
            "n_results": len(records),
            "elapsed_sec": 1.23,
            "seeds": [0, 1, 2],
            "priors": [PriorQuality.CORRECT_OUT_OF_SCOPE.value],
            "info_conditions": ["LH", "HH"],
            "q_id_levels": ["low", "full"],
            "max_obs_budget": 36,
            "max_candidate_evals": 80,
            "max_verification_calls": 12,
            "b0_share": 0.25,
        },
        is_smoke=False,
    )
    assert "## 3b. Three-Layer Certification & Split Gate B Summary" in md
    assert "FAR_local" in md and "FAR_scope" in md and "FAR_global" in md
    assert "CF Model Adapt" in md and "CF Dialectical Adapt" in md
    assert "## 4b. Pre-Registered Orthogonal Phase Summary" in md
    assert "`LOW_q_fid (LH+LL)`" in md and "`HIGH_q_fid (HH+HL)`" in md
    assert "### Per-World Heterogeneity" in md


def test_codex_round6_regressions_admissibility_dialectical_and_local_truth_domain() -> None:
    """Verify Codex Round 6 P0-1, P0-2, and P1-A regressions directly."""
    world = get_world("world_a_dynamics")

    # P0-1: World A / F / LL / CORRECT_IN_SCOPE / seed=0 / N=48 / evals=60 must not bypass retained constraints
    res = run_arm(
        world, ArmName.F_FULL_BIDIRECTIONAL, PriorQuality.CORRECT_IN_SCOPE, GateMode.STANDARD,
        get_info_quality_specs("full")["LL"], seed=0,
        max_obs_budget=48, max_candidate_evals=60, b0_share=0.25,
    )
    assert res.metrics.provenance_violations == 0

    # P0-2: Arm E winner with revision_op=None & is_elevated=False gets model_adapt=1.0 but dialectical=0.0
    gm_b = GateMode.GATE_B_COUNTERFACTUAL_HISTORY
    pq_w = PriorQuality.WRONG_PLAUSIBLE
    mechs_b, params_b, _ = world.ground_truth_spec(pq_w, gm_b)
    hyp_e_unrevised = FittedHypothesis(
        mech_id=mechs_b["omega_0"],
        primitives=world.get_mechanism_spec(mechs_b["omega_0"]).primitives,
        params=params_b["omega_0"],
        scope_mechanisms=mechs_b,
        scope_params=params_b,
        train_mse=0.0, bic_score=0.0, origin="trajectory", revision_op=None, is_elevated=False,
    )
    m_e, d_e = evaluate_run_metrics(
        world, hyp_e_unrevised, [], {}, {}, build_prior_contracts(world, pq_w, gm_b),
        pq_w, gm_b, {"total_exp_cost": 40.0}, {},
    )
    assert d_e["counterfactual_model_adaptation"] == 1.0
    assert d_e["dialectical_revision_adaptation"] == 0.0
    assert m_e.counterfactual_adapted == 0.0

    # P1-A: Exact on tested tile omega_0 (wrong on untested omega_2) -> far_local=0, far_scope=0, uncertifiable=1
    pq_o = PriorQuality.CORRECT_OUT_OF_SCOPE
    gm_s = GateMode.STANDARD
    mechs_s, params_s, _ = world.ground_truth_spec(pq_o, gm_s)
    wrong_spec = world.get_mechanism_spec("a_wrong_positive_spring")
    hyp_local_ok = FittedHypothesis(
        mech_id="piecewise:local_ok",
        primitives=world.get_mechanism_spec(mechs_s["omega_0"]).primitives,
        params=params_s["omega_0"],
        scope_mechanisms={**mechs_s, "omega_2": wrong_spec.mech_id},
        scope_params={**params_s, "omega_2": (5.0, 0.2)},
        train_mse=0.0, bic_score=0.0, origin="grammar",
    )
    _, d_loc = evaluate_run_metrics(
        world, hyp_local_ok, [], {}, {}, build_prior_contracts(world, pq_o, gm_s),
        pq_o, gm_s, {"total_exp_cost": 40.0}, {},
        is_certified=False,
        cert_details={
            "local_certified": True,
            "scope_certified": True,
            "global_certified": False,
            "val_global_nmse": 0.001,
            "val_global_ucb": 0.002,
            "val_scope_nmses": {"omega_0": 0.001},
            "val_scope_counts": {"omega_0": 4},
            "uncertifiable_reason": "incomplete_scope_coverage",
        },
    )
    assert d_loc["far_local"] == 0.0
    assert d_loc["far_scope"] == 0.0
    assert d_loc["far_global"] == 0.0
    assert d_loc["uncertifiable"] == 1.0


# ===========================================================================
# Round 9 Tests: R8-P1-1 Holm, R8-P1-3 Param-Class, Top-K Val Invariance, A_FAIR_COVERAGE
# ===========================================================================


def test_r8_p1_1_forty_regime_holm_multiplicity_prevents_false_regime_conditional() -> None:
    """R8-P1-1: Across 40 regimes where 5/40 have p_raw=1/128 (0.0078125) and 35/40 have p_raw=1.0,
    Holm-Bonferroni across all 40 regimes yields p_holm_all_regimes = 40/128 = 0.3125 >= 0.05,
    blocking any false winning regime and preventing KG1 from emitting REGIME_CONDITIONAL."""
    conds = ("HH", "HL", "LH", "LL")
    priors = tuple(PriorQuality)
    qids = ("low", "full")
    assert len(conds) * len(priors) * len(qids) == 40

    positive_regimes = {
        "HH|outdated|full",
        "HH|correct_out_of_scope|full",
        "HH|incomplete|full",
        "HL|outdated|full",
        "HL|correct_out_of_scope|full",
    }
    records: list[RunResult] = []
    for cond in conds:
        for pq in priors:
            for qid in qids:
                reg_name = f"{cond}|{pq.value}|{qid}"
                is_pos = reg_name in positive_regimes
                for seed in range(8):
                    for arm in ArmName:
                        if arm == ArmName.F_FULL_BIDIRECTIONAL:
                            dc = 0.030 if is_pos else 0.020
                        else:
                            dc = 0.020
                        records.append(
                            _make_synthetic_run(
                                seed=seed,
                                world_id="world_a_dynamics",
                                arm=arm,
                                gate_mode=GateMode.STANDARD,
                                prior_quality=pq,
                                info_condition=cond,
                                q_id_level=qid,
                                disc_val=1.0,
                                disc_cost=dc,
                            )
                        )

    verdict = evaluate_kill_gates(records, n_bootstrap=200, seed=42)
    rb = verdict["regime_breakdown"]
    assert len(rb) == 40
    for reg_name in positive_regimes:
        entry = rb[reg_name]
        assert entry["p_raw"] == pytest.approx(1.0 / 128.0, abs=1e-9)
        assert entry["p_holm_all_regimes"] == pytest.approx(40.0 / 128.0, abs=1e-9)
        assert entry["meets_10pct_ci_gt_0_and_p"] is False
    kg1 = verdict["gates"]["KG1_bidirectional_vs_best_single"]
    assert kg1["winning_complementary_regimes"] == []
    assert kg1["status"] == "KILL"


def test_r8_p1_3_option_b_preserves_scope_wise_parameter_class(monkeypatch) -> None:
    """R8-P1-3: A scope-wise B0 winner using the SAME mech_id across all scopes with different
    per-scope parameters MUST be refit via _fit_scope_wise_piecewise, NEVER collapsed into
    _fit_global_hypothesis; and global vs scope-wise share distinct structure keys."""
    world = get_world("world_a_dynamics")
    info = get_info_quality_specs("full")["HH"]
    rng = np.random.default_rng(11)
    obs = baselines.generate_initial_observations(
        world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD, info, n_obs=12, rng=rng
    )
    base_specs = world.base_candidate_library(GateMode.STANDARD)
    spec_registry = {sp.mech_id: sp for sp in base_specs}
    target_spec = base_specs[0]
    scope_ids = [sc.scope_id for sc in world.scopes]

    # Scope-wise hypothesis with IDENTICAL mech_id across all scopes, distinct params per scope!
    b0_scope_wise = FittedHypothesis(
        mech_id=target_spec.mech_id,
        primitives=target_spec.primitives,
        params=(1.0,) * len(target_spec.param_names),
        scope_mechanisms={sid: target_spec.mech_id for sid in scope_ids},
        scope_params={
            sid: tuple(1.0 + 0.5 * idx for _ in target_spec.param_names)
            for idx, sid in enumerate(scope_ids)
        },
        train_mse=0.1,
        bic_score=1.0,
        origin="b0_explore",
        is_scope_wise=True,
    )
    b0_global_same_id = FittedHypothesis(
        mech_id=target_spec.mech_id,
        primitives=target_spec.primitives,
        params=(1.0,) * len(target_spec.param_names),
        scope_mechanisms={sid: target_spec.mech_id for sid in scope_ids},
        scope_params={sid: (1.0,) * len(target_spec.param_names) for sid in scope_ids},
        train_mse=0.2,
        bic_score=2.0,
        origin="b0_explore",
        is_scope_wise=False,
    )
    assert baselines._hypothesis_structure_key(b0_scope_wise) != baselines._hypothesis_structure_key(
        b0_global_same_id
    )
    assert baselines._hypothesis_structure_key(b0_scope_wise)[0] is True
    assert baselines._hypothesis_structure_key(b0_global_same_id)[0] is False

    global_calls: list[str] = []
    piecewise_calls: list[dict[str, list[str]]] = []
    orig_global = baselines._fit_global_hypothesis
    orig_pw = baselines._fit_scope_wise_piecewise

    def spy_global(w, sp, *args, **kwargs):
        global_calls.append(sp.mech_id)
        return orig_global(w, sp, *args, **kwargs)

    def spy_pw(w, choices, *args, **kwargs):
        piecewise_calls.append({sid: [s.mech_id for s in sps] for sid, sps in choices.items()})
        return orig_pw(w, choices, *args, **kwargs)

    monkeypatch.setattr(baselines, "_fit_global_hypothesis", spy_global)
    monkeypatch.setattr(baselines, "_fit_scope_wise_piecewise", spy_pw)

    # K=1: scope-wise b0_winner MUST ONLY invoke _fit_scope_wise_piecewise!
    ledger1 = BudgetLedger(max_obs_budget=30, max_candidate_evals=20, max_verification_calls=6)
    refits_k1 = baselines._refit_b0_top_k_candidates(
        world=world,
        b0_winner=b0_scope_wise,
        b0_hyps=[b0_scope_wise, b0_global_same_id],
        spec_registry=spec_registry,
        fitted_fallback={},
        all_train_obs=obs,
        ledger=ledger1,
        arm_rng=np.random.default_rng(7),
        emp_scale_all=0.15,
        b0_refit_top_k=1,
    )
    assert len(refits_k1) == 1
    assert refits_k1[0].is_scope_wise is True
    assert len(piecewise_calls) == 1
    assert global_calls == []

    # K=2: slot #1 refits scope-wise via piecewise; slot #2 sees global class as distinct & calls global!
    global_calls.clear()
    piecewise_calls.clear()
    ledger2 = BudgetLedger(max_obs_budget=30, max_candidate_evals=20, max_verification_calls=6)
    refits_k2 = baselines._refit_b0_top_k_candidates(
        world=world,
        b0_winner=b0_scope_wise,
        b0_hyps=[b0_scope_wise, b0_global_same_id],
        spec_registry=spec_registry,
        fitted_fallback={},
        all_train_obs=obs,
        ledger=ledger2,
        arm_rng=np.random.default_rng(7),
        emp_scale_all=0.15,
        b0_refit_top_k=2,
    )
    assert len(refits_k2) == 2
    assert refits_k2[0].is_scope_wise is True
    assert refits_k2[1].is_scope_wise is False
    assert len(piecewise_calls) == 1
    assert global_calls == [target_spec.mech_id]


@pytest.mark.parametrize("arm", [ArmName.F_FULL_BIDIRECTIONAL, ArmName.A_FAIR_COVERAGE])
def test_b0_refit_top_k_3_budget_accounting_and_val_obs_invariance(monkeypatch, arm) -> None:
    """P0 Guardrails #2 & #3 + P2-3: b0_refit_top_k=3 + fit_loss='huber' reconciles fit_call_count == used_evals
    and mutating val_obs NEVER alters selected hypothesis identity or exact IEEE-754 scope_params bytes."""
    original_query = baselines.query_real_experiment
    original_certify = baselines._certify_frozen_finalists
    corrupt_val = False
    captured_winners: list[FittedHypothesis] = []

    def hooked_query(*args, **kwargs):
        pt = original_query(*args, **kwargs)
        if pt.source_tag == "reserved_val" and corrupt_val:
            return dataclasses.replace(pt, y=pt.y * -1000.0 + 1e4)
        return pt

    def hooked_certify(*args, **kwargs):
        winner, cert, details = original_certify(*args, **kwargs)
        captured_winners.append(winner)
        return winner, cert, details

    monkeypatch.setattr(baselines, "query_real_experiment", hooked_query)
    monkeypatch.setattr(baselines, "_certify_frozen_finalists", hooked_certify)
    info = get_info_quality_specs("full")["LH"]

    snapshots = []
    for corrupt_val in (False, True):
        captured_winners.clear()
        world = get_world("world_a_dynamics", fit_loss="huber")
        res = run_arm(
            world=world,
            arm=arm,
            prior_quality=PriorQuality.CORRECT_OUT_OF_SCOPE,
            gate_mode=GateMode.STANDARD,
            info_spec=info,
            seed=5,
            max_obs_budget=36,
            max_candidate_evals=80,
            max_verification_calls=12,
            b0_share=0.25,
            fit_loss="huber",
            b0_refit_top_k=3,
        )
        assert world.fit_call_count == res.budget["used_evals"] <= 80
        assert res.budget["world_fit_call_count"] == res.budget["used_evals"]
        assert sum(res.scope_query_counts.values()) == res.budget["used_obs"] <= 36
        assert len(captured_winners) == 1
        win = captured_winners[0]
        params_bytes = tuple(np.float64(v).tobytes() for v in win.params)
        scope_params_bytes = {
            sid: tuple(np.float64(v).tobytes() for v in pvec)
            for sid, pvec in sorted(win.scope_params.items())
        }
        sh = res.selected_hypothesis
        snapshots.append(
            (
                sh["mech_id"],
                sh["scope_mechanisms"],
                sh["origin"],
                sh["parent_id"],
                sh["train_mse"],
                sh["bic_score"],
                res.budget["used_evals"],
                params_bytes,
                scope_params_bytes,
            )
        )
    assert snapshots[0] == snapshots[1]


def test_a_fair_coverage_integrity_and_fair_coverage_contrast(monkeypatch, tmp_path: Path) -> None:
    """Verify A_FAIR_COVERAGE performs literal zero-prior search (P2-1), passes GLOBAL_INTEGRITY_GATE,
    populates fair_coverage_contrast cleanly, and threads fit_loss + b0_refit_top_k through runner (P2-4)."""
    grammar_spy = Mock(wraps=build_expert_grammar)
    rag_spy = Mock(wraps=build_rag_corpus)
    traj_spy = Mock(wraps=baselines.build_history_trajectories)
    priors_spy = Mock(wraps=build_prior_contracts)
    orig_certify = baselines._certify_frozen_finalists
    priors_calls_during_search: list[int] = []

    def spy_certify(*args, **kwargs):
        priors_calls_during_search.append(priors_spy.call_count)
        return orig_certify(*args, **kwargs)

    monkeypatch.setattr(baselines, "build_expert_grammar", grammar_spy)
    monkeypatch.setattr(baselines, "build_rag_corpus", rag_spy)
    monkeypatch.setattr(baselines, "build_history_trajectories", traj_spy)
    monkeypatch.setattr(baselines, "build_prior_contracts", priors_spy)
    monkeypatch.setattr(baselines, "_certify_frozen_finalists", spy_certify)

    world = get_world("world_b_eos", fit_loss="huber")
    info = get_info_quality_specs("full")["LH"]
    res_cov = run_arm(
        world=world,
        arm=ArmName.A_FAIR_COVERAGE,
        prior_quality=PriorQuality.WRONG_PLAUSIBLE,
        gate_mode=GateMode.STANDARD,
        info_spec=info,
        seed=2,
        max_obs_budget=30,
        max_candidate_evals=64,
        max_verification_calls=10,
        b0_share=0.25,
        fit_loss="huber",
        b0_refit_top_k=3,
    )
    grammar_spy.assert_not_called()
    rag_spy.assert_not_called()
    traj_spy.assert_not_called()
    # P2-1: ZERO build_prior_contracts calls during search/certification; called once strictly post-search for eval!
    assert priors_calls_during_search == [0]
    assert priors_spy.call_count == 1
    assert world.fit_call_count == res_cov.budget["used_evals"] <= 64
    assert res_cov.budget["world_fit_call_count"] == res_cov.budget["used_evals"]
    assert res_cov.budget["b0_reserved_obs"] > 0
    assert res_cov.budget["b0_reserved_evals"] > 0
    assert res_cov.budget["b0_used_obs"] <= res_cov.budget["b0_reserved_obs"]
    assert res_cov.budget["b0_used_evals"] <= res_cov.budget["b0_reserved_evals"]
    assert sum(res_cov.scope_query_counts.values()) == res_cov.budget["used_obs"]
    assert all(
        v == pytest.approx(0.5)
        for scope_map in res_cov.final_z_posteriors.values()
        for v in scope_map.values()
    )

    # Full 8-arm runner integration with fit_loss="huber" and b0_refit_top_k=3
    out = run_experiment_matrix(
        output_dir=tmp_path,
        worlds=("world_a_dynamics",),
        arms=tuple(ArmName),
        gates=(GateMode.STANDARD,),
        priors=(PriorQuality.CORRECT_OUT_OF_SCOPE,),
        info_conditions=("LH", "HH"),
        q_id_levels=("full",),
        seeds=(0, 1),
        max_obs_budget=26,
        max_candidate_evals=60,
        max_verification_calls=10,
        b0_share=0.25,
        n_bootstrap=200,
        is_smoke=True,
        fit_loss="huber",
        b0_refit_top_k=3,
    )
    verdict = out["verdict"]
    assert verdict["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "PASS"
    fcc = verdict["fair_coverage_contrast"]
    assert "overall" in fcc
    assert "LOW_q_fid (LH+LL)" in fcc
    assert "HIGH_q_fid (HH+HL)" in fcc
    for slice_name in ("overall", "LOW_q_fid (LH+LL)", "HIGH_q_fid (HH+HL)"):
        entry = fcc[slice_name]
        fc = entry["F_vs_A_fair_coverage"]
        fae = entry["F_vs_best_A_to_E"]
        assert fc["n_clusters"] == 2
        assert fc["p_method"] in ("exact_sign_flip", "exact_zero")
        assert np.isfinite(fc["dc_diff"]) and np.isfinite(fc["disc_diff"])
        assert fae is not None and fae["n_clusters"] == 2
        assert fae["obs_best_single"] in {
            a.value
            for a in (
                ArmName.A_PURE_DATA,
                ArmName.B_FORMULA_RAG,
                ArmName.C_STATIC_CONSTRAINTS,
                ArmName.D_EXPERT_GRAMMAR,
                ArmName.E_EXPERT_TRAJECTORY,
            )
        }

    manifest = json.loads((tmp_path / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert manifest["run_metadata"]["fit_loss"] == "huber"
    assert manifest["run_metadata"]["b0_refit_top_k"] == 3
    report_md = (tmp_path / "kill_gate_report.md").read_text(encoding="utf-8")
    assert "## 3. All-Arm Summary Across Four Separate Guarantee Accounts" in report_md
    assert "Seven-Arm Summary" not in report_md
    assert "`LH\\|correct_out_of_scope\\|full`" in report_md
    assert "## 4c. Fair Coverage Contrast" in report_md
    assert "Holm p (All)" in report_md
    assert "`fit_loss=huber`" in report_md
    assert "`b0_refit_top_k=3`" in report_md


# ===========================================================================
# Round 10 Pre-Confirmation Closure Tests: R9-P1-1, R9-P1-2, R9-P1-3, P2-2
# ===========================================================================


def test_r9_p1_1_within_regime_iu_max_p_blocks_false_regime_conditional_vs_a_fair_coverage() -> None:
    """R9-P1-1: Across 40 regimes where F beats A..E cleanly in 5 complementary regimes
    but loses to A_fair_coverage (and in another regime alternates wins across arms so
    within-regime IU max-p >= 0.05), KG1 MUST NOT emit REGIME_CONDITIONAL."""
    conds = ("HH", "HL", "LH", "LL")
    priors = tuple(PriorQuality)
    qids = ("low", "full")

    lose_to_acov_regimes = {
        "HH|outdated|full",
        "HH|correct_out_of_scope|full",
        "HH|incomplete|full",
        "HL|outdated|full",
        "HL|correct_out_of_scope|full",
    }
    split_win_regime = "LH|outdated|full"

    records: list[RunResult] = []
    for cond in conds:
        for pq in priors:
            for qid in qids:
                reg_name = f"{cond}|{pq.value}|{qid}"
                for seed in range(8):
                    for arm in ArmName:
                        if reg_name in lose_to_acov_regimes:
                            if arm == ArmName.F_FULL_BIDIRECTIONAL:
                                dc = 0.030
                            elif arm == ArmName.A_FAIR_COVERAGE:
                                dc = 0.035  # F beats A..E (0.020) but LOSES to A_fair_coverage!
                            else:
                                dc = 0.020
                        elif reg_name == split_win_regime:
                            # F beats A on seeds 0..3 and B on seeds 4..7, tying on the other half -> high IU max-p
                            if arm == ArmName.F_FULL_BIDIRECTIONAL:
                                dc = 0.030
                            elif arm == ArmName.A_PURE_DATA:
                                dc = 0.020 if seed < 4 else 0.030
                            elif arm == ArmName.B_FORMULA_RAG:
                                dc = 0.030 if seed < 4 else 0.020
                            else:
                                dc = 0.020
                        else:
                            dc = 0.020
                        records.append(
                            _make_synthetic_run(
                                seed=seed,
                                world_id="world_a_dynamics",
                                arm=arm,
                                gate_mode=GateMode.STANDARD,
                                prior_quality=pq,
                                info_condition=cond,
                                q_id_level=qid,
                                disc_val=1.0,
                                disc_cost=dc,
                            )
                        )

    verdict = evaluate_kill_gates(records, n_bootstrap=300, seed=42)
    rb = verdict["regime_breakdown"]
    assert len(rb) == 40
    for reg_name in lose_to_acov_regimes:
        entry = rb[reg_name]
        assert entry["best_single_arm"] == ArmName.A_FAIR_COVERAGE.value
        assert entry["stats_cost_adjusted"]["ci_low"] < 0.0
        assert entry["p_raw"] == pytest.approx(1.0)
        assert entry["meets_10pct_ci_gt_0_and_p"] is False
    split_entry = rb[split_win_regime]
    assert split_entry["p_raw"] >= 0.125  # 4 non-zero diffs -> >= 2/16 = 0.125 before 40-regime Holm
    assert split_entry["p_holm_all_regimes"] >= 0.5
    assert split_entry["meets_10pct_ci_gt_0_and_p"] is False
    kg1 = verdict["gates"]["KG1_bidirectional_vs_best_single"]
    assert kg1["winning_complementary_regimes"] == []
    assert kg1["status"] == "KILL"


def test_r9_p1_2_integrity_gate_fit_count_and_b0_reserve_parity() -> None:
    """R9-P1-2: GLOBAL_INTEGRITY_GATE MUST FAIL on fit-count mismatch, zero b0_reserved_evals,
    or mismatched (b0_reserved_obs, b0_reserved_evals) across B0 arms within any cell."""
    base_records = [
        _make_synthetic_run(
            seed=0,
            world_id="world_a_dynamics",
            arm=arm,
            gate_mode=GateMode.STANDARD,
            prior_quality=PriorQuality.CORRECT_OUT_OF_SCOPE,
        )
        for arm in ArmName
    ]
    for r in base_records:
        r.budget["world_fit_call_count"] = r.budget["used_evals"]

    ok_verdict = evaluate_kill_gates(base_records, n_bootstrap=100, seed=42)
    assert ok_verdict["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "PASS"

    # 1. Inject world_fit_call_count != used_evals
    bad_fit = [dataclasses.replace(r, budget=dict(r.budget)) for r in base_records]
    bad_fit[0].budget["world_fit_call_count"] = bad_fit[0].budget["used_evals"] + 1
    v_fit = evaluate_kill_gates(bad_fit, n_bootstrap=100, seed=42)
    assert v_fit["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "FAIL"
    assert v_fit["overall_verdict"] == "KILL"
    assert any("Fit-count mismatch" in e for e in v_fit["gates"]["GLOBAL_INTEGRITY_GATE"]["errors"])

    # 2. Inject b0_reserved_evals == 0 on A_FAIR_COVERAGE
    bad_b0_eval = [dataclasses.replace(r, budget=dict(r.budget)) for r in base_records]
    for r in bad_b0_eval:
        if r.arm == ArmName.A_FAIR_COVERAGE:
            r.budget["b0_reserved_evals"] = 0
            r.budget["b0_used_evals"] = 0
    v_b0e = evaluate_kill_gates(bad_b0_eval, n_bootstrap=100, seed=42)
    assert v_b0e["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "FAIL"
    assert v_b0e["overall_verdict"] == "KILL"
    assert any("B0 eval isolation disabled" in e for e in v_b0e["gates"]["GLOBAL_INTEGRITY_GATE"]["errors"])

    # 3. Inject mismatched (b0_reserved_obs, b0_reserved_evals) between F and A_FAIR_COVERAGE in same cell
    bad_parity = [dataclasses.replace(r, budget=dict(r.budget)) for r in base_records]
    for r in bad_parity:
        if r.arm == ArmName.A_FAIR_COVERAGE:
            r.budget["b0_reserved_obs"] = 6
            r.budget["b0_used_obs"] = 6
    v_par = evaluate_kill_gates(bad_parity, n_bootstrap=100, seed=42)
    assert v_par["gates"]["GLOBAL_INTEGRITY_GATE"]["status"] == "FAIL"
    assert v_par["overall_verdict"] == "KILL"
    assert any("Mismatched B0 reserves" in e for e in v_par["gates"]["GLOBAL_INTEGRITY_GATE"]["errors"])


def test_r9_p1_3_evaluate_phase26_confirmation_gate_pass_and_fail_modes() -> None:
    """R9-P1-3: Verify frozen 5-criterion Phase 2.6 confirmation evaluator across strict pass,
    charter+residual pass (<10% over A_fair_coverage), and single-criterion failures."""
    worlds = list_worlds()
    seeds = (100, 101, 102, 103, 104)
    conds = ("HH", "HL", "LH", "LL")
    qids = ("low", "full")
    priors = tuple(PriorQuality)

    def build_dataset(
        *,
        obs_cap: int = 72,
        f_dc: float = 0.0080,
        acov_dc: float = 0.0070,
        ae_dc: float = 0.0055,
        f_disc: float = 0.85,
        a_disc: float = 0.80,
        f_frev: float = 0.01,
        f_far: float = 0.01,
    ) -> list[RunResult]:
        recs: list[RunResult] = []
        for wid in worlds:
            for s in seeds:
                for cond in conds:
                    for qid in qids:
                        for pq in priors:
                            for arm in ArmName:
                                is_f = arm == ArmName.F_FULL_BIDIRECTIONAL
                                if is_f:
                                    dc = f_dc + 0.0001 * (s - 100)
                                    disc = f_disc
                                    far_g = f_far
                                    frev = float("nan") if pq == PriorQuality.WRONG_PLAUSIBLE else f_frev
                                    ret = 0.90
                                elif arm == ArmName.A_FAIR_COVERAGE:
                                    dc = acov_dc + 0.0001 * (s - 100)
                                    disc = a_disc + 0.02
                                    far_g = 0.01
                                    frev = 0.0
                                    ret = 0.70
                                elif arm == ArmName.C_STATIC_CONSTRAINTS:
                                    dc = ae_dc
                                    disc = 0.40 if pq != PriorQuality.CORRECT_IN_SCOPE else a_disc
                                    far_g = 0.01
                                    frev = 0.0
                                    ret = 0.65
                                else:
                                    dc = ae_dc
                                    disc = a_disc
                                    far_g = 0.01
                                    frev = 0.0
                                    ret = 0.65
                                r = _make_synthetic_run(
                                    seed=s,
                                    world_id=wid,
                                    arm=arm,
                                    gate_mode=GateMode.STANDARD,
                                    prior_quality=pq,
                                    info_condition=cond,
                                    q_id_level=qid,
                                    disc_val=disc,
                                    disc_cost=dc,
                                    retention=ret,
                                    is_certified=True,
                                    eval_diag={
                                        "cert_global_certified": True,
                                        "far_global": far_g,
                                        "false_revision_rate_valid": frev,
                                    },
                                )
                                r.budget["max_obs_budget"] = obs_cap
                                r.budget["world_fit_call_count"] = r.budget["used_evals"]
                                recs.append(r)
        return recs

    # 1. Strict pass: F beats A_fair_coverage by +14.3% (>10%) AND A..E by +45.5%
    n72_strict = build_dataset(obs_cap=72, f_dc=0.0080, acov_dc=0.0070, ae_dc=0.0055)
    n48_ok = build_dataset(obs_cap=48, f_dc=0.0075, acov_dc=0.0070, ae_dc=0.0055)
    gate_strict = evaluate_phase26_confirmation_gate(n72_strict, n48_ok, n_bootstrap=400, seed=42)
    assert gate_strict["all_5_strict_passed"] is True
    assert gate_strict["all_5_charter_plus_residual_passed"] is True
    assert gate_strict["criterion_1_primary_dc_n72"]["pass_vs_all_single_10pct_ci_gt_0"] is True
    assert gate_strict["criterion_1_primary_dc_n72"]["pass_vs_charter_AE_10pct_ci_gt_0"] is True
    assert gate_strict["criterion_2_discovery_non_inferiority"]["passed"] is True
    assert gate_strict["criterion_3_kg2_bad_prior_floors_n72"]["passed"] is True
    assert gate_strict["criterion_4_residual_over_fair_coverage_n72"]["passed"] is True
    assert gate_strict["criterion_5_integrity_and_cert"]["passed"] is True
    assert "LOW_q_fid (LH+LL)" in gate_strict["criterion_4_residual_over_fair_coverage_n72"]["by_orthogonal_slice"]
    assert "outdated" in gate_strict["criterion_4_residual_over_fair_coverage_n72"]["by_prior_quality"]

    # 2. Charter + residual pass: F beats A..E by +34.5% (>10%) and beats A_fair_coverage by +4.2% (CI>0, <10%)
    n72_charter = build_dataset(obs_cap=72, f_dc=0.0074, acov_dc=0.0071, ae_dc=0.0055)
    gate_charter = evaluate_phase26_confirmation_gate(n72_charter, n48_ok, n_bootstrap=400, seed=42)
    assert gate_charter["all_5_strict_passed"] is False
    assert gate_charter["all_5_charter_plus_residual_passed"] is True
    assert gate_charter["criterion_1_primary_dc_n72"]["pass_vs_all_single_10pct_ci_gt_0"] is False
    assert gate_charter["criterion_1_primary_dc_n72"]["pass_vs_charter_AE_10pct_ci_gt_0"] is True
    assert gate_charter["criterion_4_residual_over_fair_coverage_n72"]["passed"] is True

    # 3. Exact boundary tolerance (+10% D/C and -0.05 Discovery) MUST PASS (no float ULP false rejection!)
    n72_exact_10 = [
        dataclasses.replace(
            r,
            metrics=dataclasses.replace(
                r.metrics,
                discovery_per_unit_cost=0.0110 if r.arm == ArmName.F_FULL_BIDIRECTIONAL else 0.0100,
            ),
        )
        for r in build_dataset(obs_cap=72, f_dc=0.0110, acov_dc=0.0100, ae_dc=0.0100, f_disc=0.75, a_disc=0.80)
    ]
    n48_exact_ni = build_dataset(obs_cap=48, f_disc=0.75, a_disc=0.80)
    g_exact = evaluate_phase26_confirmation_gate(n72_exact_10, n48_exact_ni, n_bootstrap=200, seed=42)
    assert g_exact["criterion_1_primary_dc_n72"]["pass_vs_all_single_10pct_ci_gt_0"] is True
    assert g_exact["criterion_1_primary_dc_n72"]["pass_vs_charter_AE_10pct_ci_gt_0"] is True
    assert g_exact["criterion_2_discovery_non_inferiority"]["passed"] is True

    # 4. Invalid inputs MUST FAIL Criterion 5 (aliased N=48 slots, missing fit_count, deleted cell, missing arm)
    assert evaluate_phase26_confirmation_gate(n48_ok, n48_ok, n_bootstrap=200, seed=42)["all_5_strict_passed"] is False
    n72_no_fit = [dataclasses.replace(r, budget=dict(r.budget)) for r in n72_strict]
    del n72_no_fit[0].budget["world_fit_call_count"]
    assert evaluate_phase26_confirmation_gate(n72_no_fit, n48_ok, n_bootstrap=200, seed=42)["all_5_strict_passed"] is False
    assert evaluate_phase26_confirmation_gate(n72_strict[:-len(ArmName)], n48_ok, n_bootstrap=200, seed=42)["all_5_strict_passed"] is False

    # 5. Single-criterion failure checks (Criteria 2, 3, 4, 5)
    g_c2_fail = evaluate_phase26_confirmation_gate(
        n72_strict, build_dataset(obs_cap=48, f_disc=0.60, a_disc=0.80), n_bootstrap=400, seed=42
    )
    assert g_c2_fail["criterion_2_discovery_non_inferiority"]["passed"] is False
    assert g_c2_fail["all_5_charter_plus_residual_passed"] is False

    g_c3_fail = evaluate_phase26_confirmation_gate(
        build_dataset(obs_cap=72, f_frev=0.08), n48_ok, n_bootstrap=400, seed=42
    )
    assert g_c3_fail["criterion_3_kg2_bad_prior_floors_n72"]["passed"] is False
    assert g_c3_fail["all_5_charter_plus_residual_passed"] is False

    g_c4_fail = evaluate_phase26_confirmation_gate(
        build_dataset(obs_cap=72, f_dc=0.0070, acov_dc=0.0070, ae_dc=0.0055), n48_ok, n_bootstrap=400, seed=42
    )
    assert g_c4_fail["criterion_4_residual_over_fair_coverage_n72"]["passed"] is False
    assert g_c4_fail["all_5_charter_plus_residual_passed"] is False

    g_c5_fail = evaluate_phase26_confirmation_gate(
        build_dataset(obs_cap=72, f_far=0.05), n48_ok, n_bootstrap=400, seed=42
    )
    assert g_c5_fail["criterion_5_integrity_and_cert"]["passed"] is False
    assert g_c5_fail["all_5_charter_plus_residual_passed"] is False


def test_p2_2_fair_coverage_contrast_nextafter_sign_flip_nonzero_p() -> None:
    """P2-2: Ensure 1-ULP nextafter rounding between mean(a)-mean(b) and mean(a-b)
    NEVER produces a spurious p_value == 0.0 in compute_fair_coverage_contrast."""
    base = 0.1
    f_vals = [float(np.nextafter(base, 1.0)), base, float(np.nextafter(base, 1.0))]
    a_vals = [base, base, base]
    by_cell = {}
    for s, (fv, av) in enumerate(zip(f_vals, a_vals, strict=True)):
        ck = (s, "world_a_dynamics", GateMode.STANDARD.value, PriorQuality.OUTDATED.value, "HH", "full")
        by_cell[ck] = {
            ArmName.F_FULL_BIDIRECTIONAL: _make_synthetic_run(
                seed=s, world_id="world_a_dynamics", arm=ArmName.F_FULL_BIDIRECTIONAL, disc_cost=fv
            ),
            ArmName.A_FAIR_COVERAGE: _make_synthetic_run(
                seed=s, world_id="world_a_dynamics", arm=ArmName.A_FAIR_COVERAGE, disc_cost=av
            ),
        }
    fcc = compute_fair_coverage_contrast(by_cell, n_bootstrap=200, seed=42)
    fc = fcc["overall"]["F_vs_A_fair_coverage"]
    assert fc["p_method"] == "exact_sign_flip"
    # 2 equal positive 1-ULP diffs and 1 zero -> 4 of 8 sign-flips achieve >= |obs_diff| -> exact p = 0.5
    assert fc["p_value"] == pytest.approx(0.5, abs=1e-9)
    assert fc["p_value"] > 0.0
