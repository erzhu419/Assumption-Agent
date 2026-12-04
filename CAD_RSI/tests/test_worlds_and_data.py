"""Comprehensive unit tests for worlds.py, data_matrix.py, and priors_and_experts.py.

Round 2 Forensic Remediation coverage:
  - [P0-1] Strict Microworld.fit_call_count accounting + ZERO fit_mechanism calls
    inside eval_constraint_violation (both ref_y and pure-analytic paths).
  - [P0-4] Zero-leakage learner PriorContract (quality is None, true_valid_scopes == (),
    mapping_corrupted is False), evaluator-only PriorGroundTruth, Gate A anonymous
    descriptions + real frozen RAG corpus returning [] under empty Gate A query.
  - [P0-6] base_candidate_library excludes Gate C 3-primitive targets; label-blind
    compose_mechanism_from_primitives dynamically constructs & fits arbitrary valid
    2- and 3-primitive combinations (including Gate C targets) with is_composite_unseen=False.
  - [P1-4] World C scope regime roles unambiguously identified by bounds (omega_1 is low_regime);
    100% of declared HistoryTransition anomaly signatures & scope patterns + ("no_anomaly", "none")
    are reachable via classify_observable_anomaly.
"""

from __future__ import annotations

import re
from dataclasses import asdict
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
    build_prior_ground_truth,
    build_rag_corpus,
    classify_observable_anomaly,
    propose_trajectory_revisions,
    retrieve_from_rag_corpus,
    score_candidate_with_grammar,
)
from cad_rsi.types import (
    DataProvenance,
    FittedHypothesis,
    GateMode,
    PriorGroundTruth,
    PriorQuality,
    ProvenanceViolationError,
    RevisionOperator,
    assert_real_provenance,
)
from cad_rsi.worlds import get_world, list_worlds

_FORBIDDEN_GATE_A_TERMS = (
    "duffing",
    "van der waals",
    "verhulst",
    "malthusian",
    "ideal gas",
    "logistic",
    "harmonic",
    "allee",
    "coulomb",
    "holling",
    "=",
)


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
        assert world.classify_scope(pts) == [scope.scope_id] * 35

    X1, s1 = world.heldout_grid(n_per_scope=20, seed=999)
    X2, s2 = world.heldout_grid(n_per_scope=20, seed=999)
    assert X1.shape == (60, len(world.feature_names))
    assert np.array_equal(X1, X2)
    assert s1 == s2
    assert world.classify_scope(X1) == s1


@pytest.mark.parametrize("world_id", list_worlds())
def test_candidate_library_fit_counter_and_small_n(world_id: str) -> None:
    world = get_world(world_id)
    lib_all = world.candidate_library(include_unseen_composites=True)
    lib_default = world.candidate_library()
    lib_base = world.base_candidate_library(GateMode.STANDARD)
    unseen = world.unseen_composite_specs()

    assert 10 <= len(lib_all) <= 14
    assert len(lib_default) == len(lib_base) < len(lib_all)
    assert all(not spec.is_composite_unseen for spec in lib_base)
    assert len(unseen) >= 1
    assert all(spec.is_composite_unseen and len(spec.primitives) == 3 for spec in unseen)

    # Gate C unseen target IDs are strictly excluded from base_candidate_library
    base_ids = {s.mech_id for s in lib_base}
    for us in unseen:
        assert us.mech_id not in base_ids
        assert world.is_unseen_composite(us.mech_id)

    prim_set = set(world.all_primitives())
    for spec in lib_all:
        assert set(spec.primitives).issubset(prim_set)

    # Test fit_call_count, noiseless recovery, and n=1 small-sample safety
    X_grid, _ = world.heldout_grid(n_per_scope=25, seed=77)
    rng = np.random.default_rng(123)
    world.reset_fit_counter()
    assert world.fit_call_count == 0
    expected_fits = 0
    for spec in lib_all:
        mid_params = tuple(0.5 * (lo + hi) for lo, hi in spec.param_bounds)
        y_clean = world.eval_mechanism(spec.mech_id, mid_params, X_grid)
        assert y_clean.shape == (len(X_grid),) and np.all(np.isfinite(y_clean))

        fitted_p, mse, bic = world.fit_mechanism(spec.mech_id, X_grid, y_clean, rng=rng)
        expected_fits += 1
        assert world.fit_call_count == expected_fits
        assert mse < 1e-4, f"Poor fit for {spec.mech_id} in {world_id}: mse={mse}"
        assert np.isfinite(bic)
        for val, (lo, hi) in zip(fitted_p, spec.param_bounds):
            assert lo - 1e-7 <= val <= hi + 1e-7

        p_small, mse_small, bic_small = world.fit_mechanism(
            spec.mech_id, X_grid[:1], y_clean[:1], rng=rng
        )
        expected_fits += 1
        assert world.fit_call_count == expected_fits
        assert len(p_small) == len(spec.param_names)
        assert np.all(np.isfinite(p_small)) and np.isfinite(mse_small) and np.isfinite(bic_small)


@pytest.mark.parametrize("world_id", list_worlds())
def test_p0_1_zero_fit_calls_in_eval_constraint_violation(world_id: str) -> None:
    """[P0-1] eval_constraint_violation MUST make ZERO fit_mechanism calls on all paths."""
    world = get_world(world_id)
    rng = np.random.default_rng(314)
    for pq in PriorQuality:
        for gm in GateMode:
            gt_m, gt_p, valid_scopes = world.ground_truth_spec(pq, gm)
            prior = build_prior_contracts(world, pq, gm)[0]
            gt_map = build_prior_ground_truth(world, pq, gm)
            assert isinstance(gt_map[prior.prior_id], PriorGroundTruth)
            assert gt_map[prior.prior_id].true_valid_scopes == valid_scopes

            for scope in world.scopes:
                X = world.sample_points_in_scope(scope.scope_id, 40, rng)
                y = world.eval_ground_truth(X, [scope.scope_id] * len(X), pq, gm)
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
                # Caller-charged fit for ref_y path
                base_p, _, _ = world.fit_mechanism(prior.base_mech_id, X, y)
                ref_y = world.eval_mechanism(prior.base_mech_id, base_p, X)

                world.reset_fit_counter()
                v_an = world.eval_constraint_violation(prior, hyp_t, scope.scope_id, X)
                v_ref = world.eval_constraint_violation(prior, hyp_t, scope.scope_id, X, ref_y=ref_y)
                assert world.fit_call_count == 0, "eval_constraint_violation called fit_mechanism!"
                assert np.isfinite(v_an) and v_an >= 0.0
                assert np.isfinite(v_ref) and v_ref >= 0.0

                if scope.scope_id in valid_scopes:
                    assert v_an <= 1e-6, (world_id, pq, gm, scope.scope_id, v_an)
                    assert v_ref <= 1e-4, (world_id, pq, gm, scope.scope_id, v_ref)
                else:
                    assert v_an > prior.tolerance, (world_id, pq, gm, scope.scope_id, v_an)
                    assert v_ref > prior.tolerance, (world_id, pq, gm, scope.scope_id, v_ref)

    # Verify explicit feature_permutation triggers strictly positive violation even on base hyp
    prior = build_prior_contracts(world, PriorQuality.CORRECT_IN_SCOPE, GateMode.STANDARD)[0]
    gt_p = world.ground_truth_spec(PriorQuality.CORRECT_IN_SCOPE, GateMode.STANDARD)[1]["omega_0"]
    base_spec = world.get_mechanism_spec(prior.base_mech_id)
    hyp_base = FittedHypothesis(
        mech_id=prior.base_mech_id,
        primitives=base_spec.primitives,
        params=gt_p,
        scope_mechanisms={"omega_0": prior.base_mech_id},
        scope_params={"omega_0": gt_p},
        train_mse=0.0,
        bic_score=0.0,
        origin="rag",
    )
    X0 = world.sample_points_in_scope("omega_0", 40, rng)
    ref0 = world.eval_mechanism(prior.base_mech_id, gt_p, X0)
    d = len(world.feature_names)
    perm = tuple((i + 1) % d for i in range(d))
    world.reset_fit_counter()
    assert world.eval_constraint_violation(prior, hyp_base, "omega_0", X0) == 0.0
    assert world.eval_constraint_violation(prior, hyp_base, "omega_0", X0, feature_permutation=perm) > 0.1
    assert world.eval_constraint_violation(
        prior, hyp_base, "omega_0", X0, ref_y=ref0, feature_permutation=perm
    ) > 0.1
    assert world.fit_call_count == 0


@pytest.mark.parametrize("world_id", list_worlds())
def test_p0_4_zero_leakage_gate_a_and_rag_corpus(world_id: str) -> None:
    """[P0-4] Learner contracts carry zero oracle truth; Gate A strips names/descriptions & RAG."""
    world = get_world(world_id)
    for pq in PriorQuality:
        for gm in GateMode:
            priors = build_prior_contracts(world, pq, gm)
            assert len(priors) == 1
            p = priors[0]
            assert p.quality is None
            assert p.true_valid_scopes == ()
            assert p.mapping_corrupted is False

            gt = build_prior_ground_truth(world, pq, gm, inject_mapping_corruption=True)[p.prior_id]
            assert gt.quality == pq
            assert gt.mapping_corrupted is True
            assert len(gt.feature_permutation) == len(world.feature_names)

            if gm == GateMode.GATE_A_FORMULA_STRIPPED:
                assert p.formula_name == ""
                assert p.formula_text == ""
                sig_str = str(p.abstract_signature).lower()
                for forbidden in _FORBIDDEN_GATE_A_TERMS:
                    assert forbidden not in sig_str, f"Leak '{forbidden}' in Gate A signature: {sig_str}"
            else:
                assert p.formula_name != ""
                assert p.formula_text != ""

    # Gate A learner-facing base library has anonymous structural descriptions & is_composite_unseen=False
    ga_specs = world.base_candidate_library(GateMode.GATE_A_FORMULA_STRIPPED)
    for spec in ga_specs:
        assert spec.is_composite_unseen is False
        desc_l = spec.description.lower()
        for forbidden in _FORBIDDEN_GATE_A_TERMS:
            assert forbidden not in desc_l, f"Leak '{forbidden}' in Gate A description: {spec.description}"

    # Frozen RAG corpus retrieval works under STANDARD and returns [] under empty Gate A query
    corpus = build_rag_corpus(world)
    assert len(corpus) >= 4
    unseen_ids = {s.mech_id for s in world.unseen_composite_specs()}
    assert all(doc["mech_id"] not in unseen_ids for doc in corpus)

    std_prior = build_prior_contracts(world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)[0]
    ga_prior = build_prior_contracts(
        world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_A_FORMULA_STRIPPED
    )[0]
    base_std = world.base_candidate_library(GateMode.STANDARD)
    hits_std = retrieve_from_rag_corpus(
        f"{std_prior.formula_name} {std_prior.formula_text}", corpus, base_std
    )
    hits_ga = retrieve_from_rag_corpus(
        f"{ga_prior.formula_name} {ga_prior.formula_text}", corpus, ga_specs
    )
    assert len(hits_std) >= 1
    assert std_prior.base_mech_id in hits_std
    assert hits_ga == []


@pytest.mark.parametrize("world_id", list_worlds())
def test_gate_a_every_string_and_executable_alias(world_id: str) -> None:
    world = get_world(world_id)
    gate = GateMode.GATE_A_FORMULA_STRIPPED
    forbidden = re.compile(
        r"ideal[ _-]*(gas|pv)|duffing|vdw|van[ _-]*der[ _-]*waals|logistic|allee|virial|harmonic|"
        r"coulomb|holling|verhulst|malthus|oscillator|pressure|harvest|spring|volume|therm|seasonal|=",
        re.IGNORECASE,
    )
    for scope in world.scopes:
        assert not forbidden.search(scope.description), scope.description
    priors = [build_prior_contracts(world, pq, gate)[0] for pq in PriorQuality]
    evaluator = get_world(priors[0].world_id)
    assert evaluator is not world and evaluator.world_id == world_id
    base = world.base_candidate_library(gate)
    assert all(p.base_mech_id in {sp.mech_id for sp in base} for p in priors)
    paired = list(zip(world.base_candidate_library(), base))
    for size in (2, 3):
        for prims in combinations(world.all_primitives(gate), size):
            alias = world.compose_mechanism_from_primitives(prims, gate)
            if alias is not None:
                paired.append((world.compose_mechanism_from_primitives(prims), alias))
    X = world.sample_points_in_scope("omega_0", 8, np.random.default_rng(9))
    for canonical, alias in paired:
        assert re.fullmatch(r"m_[0-9]+", alias.mech_id)
        assert evaluator.get_mechanism_spec(alias.mech_id) == alias
        params = tuple((lo + hi) / 2 for lo, hi in canonical.param_bounds)
        y = world.eval_mechanism(canonical.mech_id, params, X)
        np.testing.assert_array_equal(evaluator.eval_mechanism(alias.mech_id, params, X), y)
    for item in [*priors, *(sp for _, sp in paired), build_expert_grammar(world, gate),
                 *build_history_trajectories(world, gate)]:
        assert not forbidden.search(repr(asdict(item)))

    # Exercise the public fit entry point using the anonymous prior handle.
    alias = world.get_mechanism_spec(priors[0].base_mech_id)
    params = tuple((lo + hi) / 2 for lo, hi in alias.param_bounds)
    y = world.eval_mechanism(alias.mech_id, params, X)
    assert evaluator.fit_mechanism(alias.mech_id, X, y)[1] < 1e-5


@pytest.mark.parametrize("world_id", list_worlds())
def test_p0_6_label_blind_dynamic_composition_gate_c(world_id: str) -> None:
    """[P0-6] Dynamic label-blind composer constructs & accurately fits Gate C unseen 3-prim targets."""
    world = get_world(world_id)
    rng = np.random.default_rng(707)
    X_grid, _ = world.heldout_grid(n_per_scope=25, seed=55)

    # Compose arbitrary non-target 3-primitive combinations too (proving label-blind generality)
    all_prims = world.all_primitives()
    composed_count = 0
    for triple in combinations(all_prims, 3):
        spec = world.compose_mechanism_from_primitives(triple, GateMode.GATE_A_FORMULA_STRIPPED)
        if spec is None:
            continue
        composed_count += 1
        assert spec.is_composite_unseen is False
        for forbidden in _FORBIDDEN_GATE_A_TERMS:
            assert forbidden not in spec.description.lower()
    assert composed_count >= 10, f"Too few composable triples in {world_id}: {composed_count}"

    # Verify Gate C unseen targets are faithfully recoverable via dynamic composition
    gt_m, gt_p, _ = world.ground_truth_spec(
        PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_C_UNSEEN_COMPOSITION
    )
    for sid in ("omega_1", "omega_2"):
        true_spec = world.get_mechanism_spec(gt_m[sid])
        assert true_spec.is_composite_unseen is True

        # Compose purely from primitives (learner never sees true_spec or unseen flag!)
        dyn_spec = world.compose_mechanism_from_primitives(
            true_spec.primitives, GateMode.GATE_C_UNSEEN_COMPOSITION
        )
        assert dyn_spec is not None
        assert dyn_spec.is_composite_unseen is False
        assert world.is_unseen_composite(dyn_spec.mech_id, dyn_spec.primitives) is True

        y_true = world.eval_mechanism(true_spec.mech_id, gt_p[sid], X_grid)
        _, fit_mse, _ = world.fit_mechanism(dyn_spec.mech_id, X_grid, y_true, rng=rng)
        assert fit_mse < 1e-4, f"Dynamic composition failed to match Gate C target {sid}: {fit_mse}"


@pytest.mark.parametrize("world_id", list_worlds())
def test_ground_truth_matrix_gate_b_and_textbook_comparator(world_id: str) -> None:
    world = get_world(world_id)
    std_m, _, _ = world.ground_truth_spec(PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)
    gb_m, _, _ = world.ground_truth_spec(
        PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.GATE_B_COUNTERFACTUAL_HISTORY
    )
    assert world.get_textbook_revision_mech("omega_0", PriorQuality.CORRECT_OUT_OF_SCOPE) == std_m["omega_0"]
    assert world.get_textbook_revision_mech("omega_1", PriorQuality.CORRECT_OUT_OF_SCOPE) == std_m["omega_1"]
    assert world.get_textbook_revision_mech("omega_2", PriorQuality.CORRECT_OUT_OF_SCOPE) == std_m["omega_2"]
    assert gb_m["omega_1"] != std_m["omega_1"]
    assert gb_m["omega_2"] != std_m["omega_2"]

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
    assert mse_textbook > 0.25


def test_p1_4_world_c_low_density_and_full_anomaly_reachability() -> None:
    """[P1-4] World C low-density tile is omega_1; ALL declared history signatures are reachable."""
    world_c = get_world("world_c_growth")
    assert world_c.scope_regime_role("omega_1") == "low_regime"
    assert world_c.scope_regime_role("omega_0") == "mid_regime"
    assert world_c.scope_regime_role("omega_2") == "high_regime"

    world_a = get_world("world_a_dynamics")
    world_b = get_world("world_b_eos")
    assert world_b.scope_regime_role("omega_0") == "low_regime"
    assert world_b.scope_regime_role("omega_2") == "high_regime"

    rng = np.random.default_rng(101)
    Xc = {s.scope_id: world_c.sample_points_in_scope(s.scope_id, 30, rng) for s in world_c.scopes}
    Xa = {s.scope_id: world_a.sample_points_in_scope(s.scope_id, 30, rng) for s in world_a.scopes}

    # 1. no_anomaly / none
    sig, pat = classify_observable_anomaly(
        world_c,
        {sid: np.zeros(30) for sid in Xc},
        Xc,
        noise_floor=0.05,
    )
    assert (sig, pat) == ("no_anomaly", "none")

    # 2. low_scope_residual / low_regime_only (World C omega_1 fails!)
    sig, pat = classify_observable_anomaly(
        world_c,
        {"omega_0": np.zeros(30), "omega_1": np.full(30, -0.8), "omega_2": np.zeros(30)},
        Xc,
        noise_floor=0.05,
    )
    assert (sig, pat) == ("low_scope_residual", "low_regime_only")

    # 3. periodic_residual / boundary_only
    t_a1 = Xa["omega_1"][:, 2]
    sig, pat = classify_observable_anomaly(
        world_a,
        {"omega_0": np.zeros(30), "omega_1": 3.5 * np.cos(2.0 * t_a1), "omega_2": np.zeros(30)},
        Xa,
        noise_floor=0.05,
    )
    assert sig == "periodic_residual" and pat == "boundary_only"

    # 4. sign_flip / global
    sig, pat = classify_observable_anomaly(
        world_a,
        {sid: -4.0 * Xa[sid][:, 0] for sid in Xa},
        Xa,
        noise_floor=0.05,
    )
    assert (sig, pat) == ("sign_flip", "global")

    # 5. saturation_mismatch / high_regime_only
    x_c2 = Xc["omega_2"][:, 0]
    sig, pat = classify_observable_anomaly(
        world_c,
        {"omega_0": np.zeros(30), "omega_1": np.zeros(30), "omega_2": -3.0 * (x_c2 ** 3)},
        Xc,
        noise_floor=0.05,
    )
    assert (sig, pat) == ("saturation_mismatch", "high_regime_only")

    # 6. nonlinear_growth / boundary_only
    sig, pat = classify_observable_anomaly(
        world_a,
        {
            "omega_0": np.zeros(30),
            "omega_1": 1.5 * (Xa["omega_1"][:, 0] ** 3) + 0.5,
            "omega_2": 2.0 * (Xa["omega_2"][:, 0] ** 3),
        },
        Xa,
        noise_floor=0.05,
    )
    assert (sig, pat) == ("nonlinear_growth", "boundary_only")

    # 7. high_scope_residual / high_regime_only (non-x-dependent high-regime velocity drag residual)
    v_a2 = Xa["omega_2"][:, 1]
    sig, pat = classify_observable_anomaly(
        world_a,
        {
            "omega_0": np.zeros(30),
            "omega_1": np.zeros(30),
            "omega_2": -2.5 * v_a2 * np.abs(v_a2),
        },
        Xa,
        noise_floor=0.05,
    )
    assert (sig, pat) == ("high_scope_residual", "high_regime_only")

    # Retention check: propose_trajectory_revisions returns [] on ("no_anomaly", "none")
    trajs = build_history_trajectories(world_c, GateMode.STANDARD)
    base_spec = world_c.get_mechanism_spec("c_base_logistic")
    hyp = FittedHypothesis(
        mech_id=base_spec.mech_id,
        primitives=base_spec.primitives,
        params=(4.0, 3.6),
        scope_mechanisms={"omega_0": base_spec.mech_id},
        scope_params={"omega_0": (4.0, 3.6)},
        train_mse=0.0,
        bic_score=0.0,
        origin="rag",
    )
    assert (
        propose_trajectory_revisions(
            hyp, "no_anomaly", "none", trajs, world_c.base_candidate_library()
        )
        == []
    )


def test_info_quality_orthogonality_and_provenance() -> None:
    specs_full = get_info_quality_specs("full")
    specs_mid = get_info_quality_specs("mid")
    specs_low = get_info_quality_specs("low")
    assert set(specs_full.keys()) == {"HH", "HL", "LH", "LL"}

    assert specs_full["HH"].q_fid == specs_full["HL"].q_fid
    assert specs_full["HH"].noise_std == specs_full["HL"].noise_std
    assert specs_full["HH"].outlier_rate == specs_full["HL"].outlier_rate
    assert specs_full["HH"].measurement_bias == specs_full["HL"].measurement_bias
    assert specs_full["HH"].q_sel > specs_full["HL"].q_sel

    assert specs_full["HH"].q_sel == specs_full["LH"].q_sel
    assert specs_full["HH"].expert_fraction == specs_full["LH"].expert_fraction
    assert specs_full["HH"].q_fid > specs_full["LH"].q_fid

    assert specs_low["HH"].q_id < specs_mid["HH"].q_id < specs_full["HH"].q_id
    assert specs_low["HH"].covered_scope_indices == (0,)
    assert specs_mid["HH"].covered_scope_indices == (0, 1)
    assert specs_full["HH"].covered_scope_indices == (0, 1, 2)

    with pytest.raises(ValueError):
        get_info_quality_specs("invalid_level")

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
    assert len(obs1) == 15 and obs1 == obs2
    assert_real_provenance(obs1)

    pt = query_real_experiment(
        world,
        (1.8, 0.2, 1.0),
        PriorQuality.CORRECT_OUT_OF_SCOPE,
        GateMode.STANDARD,
        specs_full["HH"],
        rng=np.random.default_rng(5),
        source_tag="active_mi",
    )
    assert pt.scope_id == "omega_2" and pt.provenance == DataProvenance.REAL_OBSERVATION
    assert_real_provenance([pt])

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
    assert all(p.provenance == DataProvenance.THEORY_SIMULATION for p in sim_pts)
    with pytest.raises(ProvenanceViolationError):
        assert_real_provenance(sim_pts)


@pytest.mark.parametrize("world_id", list_worlds())
def test_grammar_invariance_and_gate_b_history_stability(world_id: str) -> None:
    world = get_world(world_id)
    gram_std = build_expert_grammar(world, GateMode.STANDARD)
    gram_ga = build_expert_grammar(world, GateMode.GATE_A_FORMULA_STRIPPED)
    assert not gram_std.stripped_of_formulas and gram_ga.stripped_of_formulas

    cands = world.candidate_library(include_unseen_composites=True)
    for spec in cands:
        s_std = score_candidate_with_grammar(spec, gram_std)
        s_ga = score_candidate_with_grammar(spec, gram_ga)
        assert s_std > 0.0 and s_std == s_ga

    unseen_specs = world.unseen_composite_specs()
    wrong_specs = [s for s in cands if "wrong" in s.mech_id]
    max_wrong = max(score_candidate_with_grammar(s, gram_ga) for s in wrong_specs)
    for us in unseen_specs:
        pairs = list(combinations(us.primitives, 2))
        present = [
            p for p in pairs
            if (p in gram_std.pair_cooccurrence) or ((p[1], p[0]) in gram_std.pair_cooccurrence)
        ]
        assert len(present) < len(pairs)
        assert score_candidate_with_grammar(us, gram_ga) > max_wrong

    traj_std = build_history_trajectories(world, GateMode.STANDARD)
    traj_gb = build_history_trajectories(world, GateMode.GATE_B_COUNTERFACTUAL_HISTORY)
    assert traj_std == traj_gb
    assert any(t.is_survivorship_biased for t in traj_std)
    assert all(not t.is_counterfactual for t in traj_gb)

    base_prior = build_prior_contracts(world, PriorQuality.CORRECT_OUT_OF_SCOPE, GateMode.STANDARD)[0]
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
        candidates=world.base_candidate_library(),
    )
    assert len(proposals) >= 1
    assert all(isinstance(op, RevisionOperator) and sc > 0.0 for _, op, sc in proposals)
    scores = [sc for _, _, sc in proposals]
    assert scores == sorted(scores, reverse=True)
