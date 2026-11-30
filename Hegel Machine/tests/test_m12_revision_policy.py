"""Pytest suite for M12.2 Round 3 Hardened Revision Policy (`R3-08c`, `P1-07`, `P1-08`, `P2-03`)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import numpy as np
import pytest

from hegel_machine.cognition.m11_benchmark_worlds import (
    assert_world_zero_leakage,
    build_blind_multiworld_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_revision_blanket import ContradictionEngine, DynamicRevisionBlanket
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m12_revision_policy import (
    POLICY_OPERATOR_FAMILIES,
    PUBLIC_BASE_FEATURE_NAMES,
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    build_m12_confirmation_n24_suite,
    collect_policy_training_dataset,
    compute_file_bytes_sha256,
    evaluate_logged_support_transition_consistency,
    extract_policy_state_features,
    retag_world_split_id,
)


def test_m12_2_cost_aware_features_and_canonical_vs_file_bytes_sha256(tmp_path: Path) -> None:
    train_worlds = [retag_world_split_id(w, "m12_unit_train") for w in build_blind_multiworld_suite(n_worlds=3, base_seed=7100)]
    w0 = train_worlds[0]
    th = GlobalTheoryState()
    obs0 = w0.observations[0]
    init_obl = th.explain_obligation(obs0, update_ledger=False)
    diag = ContradictionEngine.diagnose(th, obs0, prediction=init_obl.prediction_result)
    blanket = DynamicRevisionBlanket.discover_blanket(th, obs0, diag.explanation_path, diagnosis=diag)

    phi = extract_policy_state_features(th, obs0, diag, blanket)
    assert len(PUBLIC_BASE_FEATURE_NAMES) == 24
    assert phi.shape == (24,)
    assert np.all(np.isfinite(phi))

    snapshots, _, kernel = collect_policy_training_dataset(train_worlds[:2], max_snapshots_per_world=12)
    assert kernel.conflict_count == 0
    policy = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="unit_7100_r3")
    assert len(policy.weights_sha256) == 64
    assert set(policy.train_only_static_order) == set(POLICY_OPERATOR_FAMILIES)

    json_path = tmp_path / "policy_weights.json"
    policy.save_json(json_path)
    file_sha = compute_file_bytes_sha256(json_path)
    assert len(file_sha) == 64
    # `P2-03`: canonical parameter hash and raw JSON file-byte hash are explicitly distinct concepts!
    assert file_sha != policy.weights_sha256

    reloaded = LearnedRevisionPolicy.load_json(json_path)
    assert reloaded.weights_sha256 == policy.weights_sha256
    assert reloaded.rank_families(th, obs0, diag, blanket) == policy.rank_families(th, obs0, diag, blanket)

    # Tampering with serialized weights MUST raise ValueError on load!
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    raw["pass_weights"]["Generalize"][0] += 0.5
    json_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="weights_sha256"):
        LearnedRevisionPolicy.load_json(json_path)


def test_p1_07_non_peeking_logged_support_check_reports_not_evaluated_on_zero_hits() -> None:
    train_worlds = [retag_world_split_id(w, "m12_tr") for w in build_blind_multiworld_suite(n_worlds=2, base_seed=7200)]
    unseen_worlds = [retag_world_split_id(w, "m12_te") for w in build_blind_multiworld_suite(n_worlds=2, base_seed=9200)]

    snapshots, _, kernel = collect_policy_training_dataset(train_worlds, max_snapshots_per_world=20)
    policy = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="lsc_7200")

    # 1. On recorded training branching trees: exact hits verified with 0 SHA & 0 decision-state mismatches!
    lsc_recorded = evaluate_logged_support_transition_consistency(policy, train_worlds, kernel)
    assert lsc_recorded["exact_cache_hits"] >= 1
    assert lsc_recorded["drift_status"] == "verified_zero_drift"
    assert lsc_recorded["zero_drift_verified"] is True
    assert lsc_recorded["sha256_mismatches_on_hits"] == 0
    assert lsc_recorded["decision_state_mismatches_on_hits"] == 0
    assert lsc_recorded["total_actual_replay_explain_calls"] >= lsc_recorded["exact_cache_hits"]
    assert lsc_recorded["total_replayed_historical_explain_calls"] > lsc_recorded["total_actual_replay_explain_calls"]

    # 2. `P1-07` Closure: On unseen worlds with `exact_cache_hits == 0`, NEVER claim `zero_drift_verified = True`!
    lsc_unseen = evaluate_logged_support_transition_consistency(policy, unseen_worlds, kernel)
    assert lsc_unseen["exact_cache_hits"] == 0
    assert lsc_unseen["unknown_unrecorded_branches"] == len(unseen_worlds)
    assert lsc_unseen["drift_status"] == "not_evaluated"
    assert lsc_unseen["zero_drift_verified"] is None
    assert lsc_unseen["max_final_rmse_drift_on_hits"] is None


def test_m12_2_safety_gate_invariance_under_adversarial_policy_and_static_train_prior() -> None:
    """Adversarial ranking and `static_train_prior` both preserve 100% Historical Retention via M11 gates!"""
    worlds = build_blind_multiworld_suite(n_worlds=2, base_seed=7300)
    snapshots, _, _ = collect_policy_training_dataset(worlds[:1], max_snapshots_per_world=12)
    good_policy = LearnedRevisionPolicy.fit(snapshots)

    adv_policy = LearnedRevisionPolicy(
        operator_families=POLICY_OPERATOR_FAMILIES,
        feature_names=PUBLIC_BASE_FEATURE_NAMES,
        feature_mean=list(good_policy.feature_mean),
        feature_std=list(good_policy.feature_std),
        pass_weights={k: [-v for v in vals] for k, vals in good_policy.pass_weights.items()},
        advantage_weights={k: [-v for v in vals] for k, vals in good_policy.advantage_weights.items()},
        cost_weights={k: [v for v in vals] for k, vals in good_policy.cost_weights.items()},
        empirical_pass_prior=dict(good_policy.empirical_pass_prior),
        empirical_utility_over_cost_prior=dict(good_policy.empirical_utility_over_cost_prior),
        train_only_static_order=good_policy.train_only_static_order,
        train_snapshot_count=good_policy.train_snapshot_count,
    )
    adv_policy.weights_sha256 = adv_policy.compute_weights_sha256()

    target_world = worlds[1]
    for mode, pol, budget in (("learned", adv_policy, 1), ("static_train_prior", good_policy, 2)):
        th = GlobalTheoryState()
        guided = PolicyGuidedRevisionEngine(
            DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=target_world.active_query_oracle),
            mode=mode,
            learned_policy=pol,
            guided_family_budget=budget,
            max_candidate_evals_per_step=24,
        )
        step_theories = {}
        reports = []
        for obs in target_world.observations:
            rep = guided.hegel_step(th, obs)
            reports.append(rep)
            step_theories[obs.step_index] = th.clone()

        eval_out = evaluate_theory_on_world(
            th,
            target_world,
            reports,
            step_theories=step_theories,
            require_activation_snapshots=True,
        )
        assert eval_out["historical_explanation_retention"] == 1.0
        th.validate_graph_integrity()
        if mode == "learned":
            assert any(entry["fallback_triggered"] for entry in guided.telemetry_log)


def test_r3_08c_confirmation_n24_builder_strata_disjointness_and_zero_fake_nodes() -> None:
    """Verify `build_m12_confirmation_n24_suite` structure & 2-world `Exhaustive_FullHegel` solvability (`0` policy exposure!)."""
    train_worlds = [retag_world_split_id(w, "m12_train") for w in build_blind_multiworld_suite(n_worlds=4, base_seed=7026)]
    dev_worlds = [retag_world_split_id(w, "m12_dev") for w in build_blind_multiworld_suite(n_worlds=4, base_seed=9026)]
    n24 = build_m12_confirmation_n24_suite(base_seed=20261224)
    assert len(n24) == 24

    for w in n24:
        assert_world_zero_leakage(w)

    strata = Counter(str(w.oracle_audit_metadata.get("stratum")) for w in n24)
    assert strata == {
        "same_family_medium": 6,
        "same_family_deep_coupled": 6,
        "structural_and_mechanism_holdout_medium": 6,
        "structural_and_mechanism_holdout_deep_coupled": 6,
    }

    other_ids = {w.world_id for w in [*train_worlds, *dev_worlds]}
    n24_ids = {w.world_id for w in n24}
    assert len(n24_ids) == 24
    assert other_ids.isdisjoint(n24_ids)

    other_digests = {ob.observation_digest() for w in [*train_worlds, *dev_worlds] for ob in w.observations}
    n24_digests = {ob.observation_digest() for w in n24 for ob in w.observations}
    assert other_digests.isdisjoint(n24_digests)

    # Check 2 sample confirmation worlds (`idx=6` deep same-family & `idx=18` deep holdout) with `Exhaustive_FullHegel` ONLY!
    for sample_idx in (6, 18):
        sw = n24[sample_idx]
        obs_domains = {ob.domain for ob in sw.observations}
        assert len(obs_domains) == 8
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=sw.active_query_oracle)
        snaps = {}
        reps = []
        for ob in sw.observations:
            reps.append(eng.hegel_step(th, ob))
            snaps[ob.step_index] = th.clone()
        ev = evaluate_theory_on_world(th, sw, reps, step_theories=snaps, require_activation_snapshots=True)
        assert ev["historical_explanation_retention"] == 1.0
        assert ev["evaluation_complete"] is True
        # Zero fake unexecuted nodes!
        for nd in th.nodes.values():
            if nd.epistemic_status == "active" and nd.domain != "*":
                assert nd.domain in obs_domains
