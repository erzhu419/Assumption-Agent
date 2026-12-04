"""Comprehensive unit tests for worlds.py, data_matrix.py, and priors_and_experts.py."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest

from cad_rsi.data_matrix import (
    generate_initial_observations,
    get_info_quality_specs,
    query_real_experiment,
    simulate_theory_predictions,
)
from cad_rsi.priors_and_experts import (
    build_expert_grammar,
    build_history_trajectories,
    build_prior_contracts,
    propose_trajectory_revisions,
    score_candidate_with_grammar,
)
from cad_rsi.types import (
    DataProvenance,
    FittedHypothesis,
    GateMode,
    PriorQuality,
    ProvenanceViolationError,
    RevisionOperator,
    assert_real_provenance,
)
from cad_rsi.worlds import get_world, list_worlds


def test_list_and_get_worlds() -> None:
    worlds = list_worlds()
    assert worlds == ("world_a_dynamics", "world_b_eos", "world_c_growth")
    for wid in worlds:
        w = get_world(wid)
        assert w.world_id == wid
        assert len(w.scopes) == 3
        assert tuple(s.scope_id for s in w.scopes) == ("omega_0", "omega_1", "omega_2")
        assert all(s.is_safe for s in w.scopes)
        assert all(s.exp_cost > 0.0 for s in w.scopes)
    with pytest.raises(KeyError):
        get_world("nonexistent_world")


@pytest.mark.parametrize("world_id", list_worlds())
def test_non_overlapping_scopes_and_heldout_grid(world_id: str) -> None:
    world = get_world(world_id)
    # Check pairwise non-overlapping hyperrectangle bounds
    for s1, s2 in combinations(world.scopes, 2):
        disjoint_on_some_dim = any(
            (hi1 < lo2) or (hi2 < lo1)
            for (lo1, hi1), (lo2, hi2) in zip(s1.bounds, s2.bounds)
        )
        assert disjoint_on_some_dim, f"Scopes {s1.scope_id} and {s2.scope_id} overlap in {world_id}"

    rng = np.random.default_rng(42)
    for scope in world.scopes:
        pts = world.sample_points_in_scope(scope.scope_id, 35, rng)
        assert pts.shape == (35, len(world.feature_names))
        classified = world.classify_scope(pts)
        assert classified == [scope.scope_id] * 35

    X1, s1 = world.heldout_grid(n_per_scope=20, seed=999)
    X2, s2 = world.heldout_grid(n_per_scope=20, seed=999)
    assert X1.shape == (60, len(world.feature_names))
    assert np.array_equal(X1, X2)
    assert s1 == s2
    assert world.classify_scope(X1) == s1


@pytest.mark.parametrize("world_id", list_worlds())
def test_candidate_library_and_fitting_accuracy_and_small_n(world_id: str) -> None:
    world = get_world(world_id)
    lib_all = world.candidate_library(include_unseen_composites=True)
    lib_seen = world.candidate_library(include_unseen_composites=False)
    assert 10 <= len(lib_all) <= 14
    assert len(lib_seen) < len(lib_all)
    assert all(not spec.is_composite_unseen for spec in lib_seen)

    unseen = [spec for spec in lib_all if spec.is_composite_unseen]
    assert len(unseen) >= 1
    for spec in unseen:
        assert len(spec.primitives) == 3

    # Verify every primitive referenced exists in all_primitives()
    prim_set = set(world.all_primitives())
    for spec in lib_all:
        assert set(spec.primitives).issubset(prim_set)

    # Test noiseless parameter recovery & small-sample safety for every mechanism
    X_grid, _ = world.heldout_grid(n_per_scope=25, seed=77)
    rng = np.random.default_rng(123)
    for spec in lib_all:
        mid_params = tuple(0.5 * (lo + hi) for lo, hi in spec.param_bounds)
        y_clean = world.eval_mechanism(spec.mech_id, mid_params, X_grid)
        assert y_clean.shape == (len(X_grid),)
        assert np.all(np.isfinite(y_clean))

        fitted_p, mse, bic = world.fit_mechanism(spec.mech_id, X_grid, y_clean, rng=rng)
        assert len(fitted_p) == len(spec.param_names)
        assert mse < 1e-4, f"Poor fit for {spec.mech_id} in {world_id}: mse={mse}"
        assert np.isfinite(bic)
        for val, (lo, hi) in zip(fitted_p, spec.param_bounds):
            assert lo - 1e-7 <= val <= hi + 1e-7

        # Small sample n = 1 < n_params must NOT crash or emit NaN
        p_small, mse_small, bic_small = world.fit_mechanism(
            spec.mech_id, X_grid[:1], y_clean[:1], rng=rng
        )
        assert len(p_small) == len(spec.param_names)
        assert np.all(np.isfinite(p_small))
        assert np.isfinite(mse_small) and mse_small >= 0.0
        assert np.isfinite(bic_small)


@pytest.mark.parametrize("world_id", list_worlds())
def test_ground_truth_matrix_and_gates_b_c(world_id: str) -> None:
    world = get_world(world_id)
    unseen_ids = {s.mech_id for s in world.candidate_library(True) if s.is_composite_unseen}

    for gate in GateMode:
        _, _, valid_in = world.ground_truth_spec(PriorQuality.CORRECT_IN_SCOPE, gate)
        assert valid_in == ("omega_0", "omega_1", "omega_2")

        _, _, valid_oos = world.ground_truth_spec(PriorQuality.CORRECT_OUT_OF_SCOPE, gate)
        assert valid_oos == ("omega_0",)

        _, _, valid_out = world.ground_truth_spec(PriorQuality.OUTDATED, gate)
        assert valid_out == ("omega_0",)

        _, _, valid_wrong = world.ground_truth_spec(PriorQuality.WRONG_PLAUSIBLE, gate)
        assert valid_wrong == ()

        _, _, valid_inc = world.ground_truth_spec(PriorQuality.INCOMPLETE, gate)
        assert valid_inc == ("omega_0", "omega_1")

    # Gate B counterfactual: high-regime true mechanisms differ from STANDARD textbook anomalies
    std_m, _, _ = world.ground_truth_spec(PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)
    gb_m, _, _ = world.ground_truth_spec(
        PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_B_COUNTERFACTUAL_HISTORY
    )
    assert gb_m["omega_1"] != std_m["omega_1"]
    assert gb_m["omega_2"] != std_m["omega_2"]

    # Verify textbook model fails badly on Gate B counterfactual high-regime data
    X_o2 = world.sample_points_in_scope("omega_2", 60, np.random.default_rng(7))
    y_gb = world.eval_ground_truth(
        X_o2,
        ["omega_2"] * len(X_o2),
        PriorQuality.CORRECT_OUT_OF_SCOPE,
        GateMode.GATE_B_COUNTERFACTUAL_HISTORY,
    )
    _, mse_textbook, _ = world.fit_mechanism(std_m["omega_2"], X_o2, y_gb)
    _, mse_true, _ = world.fit_mechanism(gb_m["omega_2"], X_o2, y_gb)
    assert mse_true < 1e-4
    assert mse_textbook > 0.25, f"Textbook model fit Gate B too closely in {world_id}: {mse_textbook}"

    # Gate C unseen composition: omega_1 and omega_2 use unseen 3-primitive composites
    gc_m, _, _ = world.ground_truth_spec(
        PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_C_UNSEEN_COMPOSITION
    )
    assert gc_m["omega_1"] in unseen_ids
    assert gc_m["omega_2"] in unseen_ids


@pytest.mark.parametrize("world_id", list_worlds())
def test_constraint_violation_non_negative_and_mapping_corrupted(world_id: str) -> None:
    world = get_world(world_id)
    priors = build_prior_contracts(world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)
    prior = priors[0]

    X_o0 = world.sample_points_in_scope("omega_0", 40, np.random.default_rng(11))
    X_o2 = world.sample_points_in_scope("omega_2", 40, np.random.default_rng(12))

    # Exact base hypothesis has 0.0 violation when uncorrupted
    gt_m, gt_p, _ = world.ground_truth_spec(PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)
    base_spec = world.get_mechanism_spec(prior.base_mech_id)
    hyp_base = FittedHypothesis(
        mech_id=prior.base_mech_id,
        primitives=base_spec.primitives,
        params=gt_p["omega_0"],
        scope_mechanisms={"omega_0": prior.base_mech_id, "omega_2": prior.base_mech_id},
        scope_params={"omega_0": gt_p["omega_0"], "omega_2": gt_p["omega_0"]},
        train_mse=0.0,
        bic_score=0.0,
        origin="rag",
    )
    v_clean = world.eval_constraint_violation(prior, hyp_base, "omega_0", X_o0)
    assert v_clean == 0.0

    # Mapping-corrupted prior yields strictly positive violation even for the exact base mechanism!
    corrupted_prior = replace(prior, mapping_corrupted=True)
    v_corrupt = world.eval_constraint_violation(corrupted_prior, hyp_base, "omega_0", X_o0)
    assert v_corrupt > 0.05

    # Out-of-scope true mechanism on omega_2 violates base linear prior strictly (> 0)
    oos_mech = gt_m["omega_2"]
    oos_spec = world.get_mechanism_spec(oos_mech)
    hyp_oos = FittedHypothesis(
        mech_id=oos_mech,
        primitives=oos_spec.primitives,
        params=gt_p["omega_2"],
        scope_mechanisms={"omega_2": oos_mech},
        scope_params={"omega_2": gt_p["omega_2"]},
        train_mse=0.0,
        bic_score=0.0,
        origin="data",
    )
    v_oos = world.eval_constraint_violation(prior, hyp_oos, "omega_2", X_o2)
    assert v_oos > 0.15


@pytest.mark.parametrize("world_id", list_worlds())
def test_full_scope_prior_separation_across_all_priors_and_gates(world_id: str) -> None:
    """Every valid scope has ~0 violation; every invalid scope cleanly exceeds tolerance."""
    world = get_world(world_id)
    rng = np.random.default_rng(314)
    for pq in PriorQuality:
        for gm in GateMode:
            gt_m, gt_p, valid_scopes = world.ground_truth_spec(pq, gm)
            prior = build_prior_contracts(world, pq, gm)[0]
            assert prior.true_valid_scopes == valid_scopes
            for scope in world.scopes:
                X = world.sample_points_in_scope(scope.scope_id, 40, rng)
                spec_t = world.get_mechanism_spec(gt_m[scope.scope_id])
                hyp_t = FittedHypothesis(
                    mech_id=spec_t.mech_id,
                    primitives=spec_t.primitives,
                    params=gt_p[scope.scope_id],
                    scope_mechanisms={scope.scope_id: spec_t.mech_id},
                    scope_params={scope.scope_id: gt_p[scope.scope_id]},
                    train_mse=0.0,
                    bic_score=0.0,
                    origin="gt",
                )
                v = world.eval_constraint_violation(prior, hyp_t, scope.scope_id, X)
                if scope.scope_id in valid_scopes:
                    assert v <= 1e-6, (world_id, pq, gm, scope.scope_id, v)
                else:
                    assert v > prior.tolerance, (world_id, pq, gm, scope.scope_id, v)


def test_info_quality_orthogonality_and_provenance() -> None:
    specs_full = get_info_quality_specs("full")
    specs_mid = get_info_quality_specs("mid")
    specs_low = get_info_quality_specs("low")
    assert set(specs_full.keys()) == {"HH", "HL", "LH", "LL"}

    # Strict fidelity x selectivity orthogonality
    assert specs_full["HH"].q_fid == specs_full["HL"].q_fid
    assert specs_full["HH"].noise_std == specs_full["HL"].noise_std
    assert specs_full["HH"].outlier_rate == specs_full["HL"].outlier_rate
    assert specs_full["HH"].measurement_bias == specs_full["HL"].measurement_bias
    assert specs_full["HH"].q_sel > specs_full["HL"].q_sel

    assert specs_full["HH"].q_sel == specs_full["LH"].q_sel
    assert specs_full["HH"].expert_fraction == specs_full["LH"].expert_fraction
    assert specs_full["HH"].q_fid > specs_full["LH"].q_fid

    # Strict q_id orthogonality
    assert specs_low["HH"].q_id < specs_mid["HH"].q_id < specs_full["HH"].q_id
    assert specs_low["HH"].covered_scope_indices == (0,)
    assert specs_mid["HH"].covered_scope_indices == (0, 1)
    assert specs_full["HH"].covered_scope_indices == (0, 1, 2)
    assert specs_low["HH"].q_fid == specs_full["HH"].q_fid
    assert specs_low["HH"].q_sel == specs_full["HH"].q_sel

    with pytest.raises(ValueError):
        get_info_quality_specs("invalid_level")

    # Observations provenance & determinism
    world = get_world("world_a_dynamics")
    obs1 = generate_initial_observations(
        world,
        PriorQuality.CORRECT_OUT_OF_SCOPE,
        GateMode.STANDARD,
        specs_full["HH"],
        n_obs=15,
        rng=np.random.default_rng(2026),
    )
    obs2 = generate_initial_observations(
        world,
        PriorQuality.CORRECT_OUT_OF_SCOPE,
        GateMode.STANDARD,
        specs_full["HH"],
        n_obs=15,
        rng=np.random.default_rng(2026),
    )
    assert len(obs1) == 15
    assert obs1 == obs2
    assert_real_provenance(obs1)

    # Low q_id only covers omega_0
    obs_low = generate_initial_observations(
        world,
        PriorQuality.CORRECT_OUT_OF_SCOPE,
        GateMode.STANDARD,
        specs_low["HH"],
        n_obs=9,
        rng=np.random.default_rng(1),
    )
    assert all(pt.scope_id == "omega_0" for pt in obs_low)

    # Single active query
    pt = query_real_experiment(
        world,
        (1.8, 0.2, 1.0),
        PriorQuality.CORRECT_OUT_OF_SCOPE,
        GateMode.STANDARD,
        specs_full["HH"],
        rng=np.random.default_rng(5),
        source_tag="active_mi",
    )
    assert pt.scope_id == "omega_2"
    assert pt.provenance == DataProvenance.REAL_OBSERVATION
    assert pt.source_tag == "active_mi"
    assert_real_provenance([pt])

    # Theory simulation strictly tagged THEORY_SIMULATION and blocked by assert_real_provenance
    spec = world.get_mechanism_spec("a_base_harmonic")
    hyp = FittedHypothesis(
        mech_id=spec.mech_id,
        primitives=spec.primitives,
        params=(3.0, 0.8),
        scope_mechanisms={"omega_0": spec.mech_id},
        scope_params={"omega_0": (3.0, 0.8)},
        train_mse=0.0,
        bic_score=0.0,
        origin="rag",
    )
    X_sim = world.sample_points_in_scope("omega_0", 5, np.random.default_rng(3))
    sim_pts = simulate_theory_predictions(world, hyp, X_sim, ["omega_0"] * 5)
    assert len(sim_pts) == 5
    assert all(p.provenance == DataProvenance.THEORY_SIMULATION for p in sim_pts)
    with pytest.raises(ProvenanceViolationError):
        assert_real_provenance(sim_pts)


@pytest.mark.parametrize("world_id", list_worlds())
def test_priors_grammar_and_trajectories_anti_memorization_gates(world_id: str) -> None:
    world = get_world(world_id)

    # Gate A: formula stripping on PriorContract & ExpertGrammar invariance
    priors_std = build_prior_contracts(world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)
    priors_ga = build_prior_contracts(
        world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_A_FORMULA_STRIPPED
    )
    assert priors_std[0].formula_name != ""
    assert priors_std[0].formula_text != ""
    assert priors_ga[0].formula_name == ""
    assert priors_ga[0].formula_text == ""

    gram_std = build_expert_grammar(world, GateMode.STANDARD)
    gram_ga = build_expert_grammar(world, GateMode.GATE_A_FORMULA_STRIPPED)
    assert not gram_std.stripped_of_formulas
    assert gram_ga.stripped_of_formulas

    cands = world.candidate_library(include_unseen_composites=True)
    for spec in cands:
        s_std = score_candidate_with_grammar(spec, gram_std)
        s_ga = score_candidate_with_grammar(spec, gram_ga)
        assert s_std > 0.0
        assert s_std == s_ga  # Bitwise Gate A invariance

    # Gate C: unseen 3-primitive composites never have all pairs embedded in pair_cooccurrence,
    # yet still receive higher compositional grammar scores than wrong-plausible specs.
    unseen_specs = [s for s in cands if s.is_composite_unseen]
    wrong_specs = [s for s in cands if "wrong" in s.mech_id]
    assert len(wrong_specs) >= 1
    max_wrong = max(score_candidate_with_grammar(s, gram_ga) for s in wrong_specs)
    for us in unseen_specs:
        pairs = list(combinations(us.primitives, 2))
        present_pairs = [
            p for p in pairs
            if (p in gram_std.pair_cooccurrence) or ((p[1], p[0]) in gram_std.pair_cooccurrence)
        ]
        assert len(present_pairs) < len(pairs), (
            f"Gate C unseen spec {us.mech_id} has full pair clique in grammar!"
        )
        assert score_candidate_with_grammar(us, gram_ga) > max_wrong

    # Gate B: textbook history stays textbook under GATE_B_COUNTERFACTUAL_HISTORY
    traj_std = build_history_trajectories(world, GateMode.STANDARD)
    traj_gb = build_history_trajectories(world, GateMode.GATE_B_COUNTERFACTUAL_HISTORY)
    assert traj_std == traj_gb
    assert any(t.is_survivorship_biased for t in traj_std)
    assert all(not t.is_counterfactual for t in traj_gb)

    # Trajectory revision proposals work and return positive ranked tuples
    base_prior = priors_std[0]
    base_spec = world.get_mechanism_spec(base_prior.base_mech_id)
    dummy_hyp = FittedHypothesis(
        mech_id=base_spec.mech_id,
        primitives=base_spec.primitives,
        params=tuple(0.5 * (lo + hi) for lo, hi in base_spec.param_bounds),
        scope_mechanisms={"omega_0": base_spec.mech_id},
        scope_params={"omega_0": tuple(0.5 * (lo + hi) for lo, hi in base_spec.param_bounds)},
        train_mse=0.5,
        bic_score=10.0,
        origin="rag",
    )
    proposals = propose_trajectory_revisions(
        dummy_hyp,
        anomaly_signature="high_scope_residual",
        scope_pattern="high_regime_only",
        trajectories=traj_std,
        candidates=cands,
    )
    assert len(proposals) >= 1
    assert all(isinstance(op, RevisionOperator) and sc > 0.0 for _, op, sc in proposals)
    scores = [sc for _, _, sc in proposals]
    assert scores == sorted(scores, reverse=True)
