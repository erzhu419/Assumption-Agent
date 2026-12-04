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
from cad_rsi.metrics_and_gates import evaluate_kill_gates, evaluate_run_metrics, holm_bonferroni, paired_bootstrap_stats
from cad_rsi.priors_and_experts import (
    build_expert_grammar,
    build_prior_contracts,
    build_rag_corpus,
    retrieve_from_rag_corpus,
    score_candidate_with_grammar,
)
from cad_rsi.runner import run_experiment_matrix
from cad_rsi.types import ArmName, BudgetExceededError, BudgetLedger, FittedHypothesis, GateMode, PriorQuality, RevisionOperator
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
    cells = list(itertools.product(range(4), GateMode, qualities))
    expected = {(s, world.world_id, g.value, q.value, "HH", "full") for s, g, q in cells}
    full = ArmName.F_FULL_BIDIRECTIONAL
    plus_b0 = {full, ArmName.F_MINUS_TRAJECTORY}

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
                    budget={**prototype.budget, "b0_reserved_obs": 3 if arm in plus_b0 else 0},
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
