"""Pytest suite for M12.2 Learned Dialectical Revision Policy (`LearnedRevisionPolicy` & `PolicyGuidedRevisionEngine`)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from hegel_machine.cognition.m11_benchmark_worlds import (
    build_blind_multiworld_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import WorldObservation
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
from hegel_machine.cognition.m11_revision_blanket import ContradictionEngine, DynamicRevisionBlanket
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState
from hegel_machine.cognition.m12_revision_policy import (
     POLICY_OPERATOR_FAMILIES,
    PUBLIC_BASE_FEATURE_NAMES,
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    collect_policy_training_dataset,
    evaluate_policy_offline_via_replay,
    extract_policy_state_features,
)


def test_m12_2_public_feature_extraction_and_tamper_evident_serialization(tmp_path: Path) -> None:
    train_worlds = build_blind_multiworld_suite(n_worlds=3, base_seed=7100)
    w0 = train_worlds[0]
    th = GlobalTheoryState()
    obs0 = w0.observations[0]
    init_obl = th.explain_obligation(obs0, update_ledger=False)
    diag = ContradictionEngine.diagnose(th, obs0, prediction=init_obl.prediction_result)
    blanket = DynamicRevisionBlanket.discover_blanket(th, obs0, diag.explanation_path, diagnosis=diag)

    phi = extract_policy_state_features(th, obs0, diag, blanket)
    assert phi.shape == (len(PUBLIC_BASE_FEATURE_NAMES),)
    assert np.all(np.isfinite(phi))

    snapshots, _, _ = collect_policy_training_dataset(train_worlds[:2], max_snapshots_per_world=12)
    policy = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="unit_7100")
    assert len(policy.weights_sha256) == 64

    json_path = tmp_path / "policy_weights.json"
    policy.save_json(json_path)
    reloaded = LearnedRevisionPolicy.load_json(json_path)
    assert reloaded.weights_sha256 == policy.weights_sha256
    assert reloaded.rank_families(th, obs0, diag, blanket) == policy.rank_families(th, obs0, diag, blanket)

    # Tampering with serialized weights MUST raise ValueError on load!
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    raw["pass_weights"]["Generalize"][0] += 0.5
    json_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="weights_sha256"):
        LearnedRevisionPolicy.load_json(json_path)


def test_m12_2_offline_replay_evaluation_zero_drift_and_unseen_rejection() -> None:
    train_worlds = build_blind_multiworld_suite(n_worlds=2, base_seed=7200)
    unseen_worlds = build_blind_multiworld_suite(n_worlds=2, base_seed=9200)

    snapshots, _, kernel = collect_policy_training_dataset(train_worlds, max_snapshots_per_world=20)
    policy = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="ope_7200")

    # 1. On recorded training branching trees: exact cache hits must exhibit 0.0 SHA-256 & RMSE drift!
    ope_recorded = evaluate_policy_offline_via_replay(policy, train_worlds, kernel)
    assert ope_recorded["exact_cache_hits"] >= 1
    assert ope_recorded["zero_drift_verified"] is True
    assert ope_recorded["sha256_mismatches_on_hits"] == 0

    # 2. On strictly unseen `9200` worlds: 0 cache hits, 100% honest `unknown_unrecorded` flagging!
    ope_unseen = evaluate_policy_offline_via_replay(policy, unseen_worlds, kernel)
    assert ope_unseen["exact_cache_hits"] == 0
    assert ope_unseen["unknown_unrecorded_branches"] == len(unseen_worlds)


def test_m12_2_safety_gate_invariance_under_adversarial_policy_ranking() -> None:
    """Even if a bad/inverted policy ranks invalid families first, safety gates NEVER break!"""
    worlds = build_blind_multiworld_suite(n_worlds=2, base_seed=7300)
    snapshots, _, _ = collect_policy_training_dataset(worlds[:1], max_snapshots_per_world=12)
    good_policy = LearnedRevisionPolicy.fit(snapshots)

    # Invert all weights to create a deliberately worst-first adversarial ranking policy
    adv_policy = LearnedRevisionPolicy(
        operator_families=POLICY_OPERATOR_FAMILIES,
        feature_mean=list(good_policy.feature_mean),
        feature_std=list(good_policy.feature_std),
        pass_weights={k: [-v for v in vals] for k, vals in good_policy.pass_weights.items()},
        advantage_weights={k: [-v for v in vals] for k, vals in good_policy.advantage_weights.items()},
        empirical_pass_prior=dict(good_policy.empirical_pass_prior),
        train_snapshot_count=good_policy.train_snapshot_count,
    )
    adv_policy.weights_sha256 = adv_policy.compute_weights_sha256()

    target_world = worlds[1]
    th = GlobalTheoryState()
    guided = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=target_world.active_query_oracle),
        mode="learned",
        learned_policy=adv_policy,
        top_k_families=1,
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
    # Non-negotiable invariant: Historical Retention stays 1.000 & graph integrity passes!
    assert eval_out["historical_explanation_retention"] == 1.0
    th.validate_graph_integrity()
    assert any(entry["fallback_triggered"] for entry in guided.telemetry_log)


def test_m12_2_disjoint_heldout_efficiency_gain_without_quality_loss() -> None:
    train_worlds = build_blind_multiworld_suite(n_worlds=4, base_seed=7400)
    test_worlds = build_blind_multiworld_suite(n_worlds=3, base_seed=9400)

    train_digests = {o.observation_digest() for w in train_worlds for o in w.observations}
    test_digests = {o.observation_digest() for w in test_worlds for o in w.observations}
    assert train_digests.isdisjoint(test_digests)

    snapshots, _, _ = collect_policy_training_dataset(train_worlds, max_snapshots_per_world=20)
    policy = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="train_7400")

    ex_ver_calls = 0
    lp_ver_calls = 0
    ex_rej_calls = 0
    lp_rej_calls = 0

    for w in test_worlds:
        th_ex = GlobalTheoryState()
        eng_ex = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=w.active_query_oracle)
        st_ex = {}
        rep_ex = []
        for o in w.observations:
            rep_ex.append(eng_ex.hegel_step(th_ex, o))
            st_ex[o.step_index] = th_ex.clone()
        m_ex = evaluate_theory_on_world(th_ex, w, rep_ex, step_theories=st_ex, require_activation_snapshots=True)

        th_lp = GlobalTheoryState()
        eng_lp = PolicyGuidedRevisionEngine(
            DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=w.active_query_oracle),
            mode="learned",
            learned_policy=policy,
            top_k_families=2,
        )
        st_lp = {}
        rep_lp = []
        for o in w.observations:
            rep_lp.append(eng_lp.hegel_step(th_lp, o))
            st_lp[o.step_index] = th_lp.clone()
        m_lp = evaluate_theory_on_world(th_lp, w, rep_lp, step_theories=st_lp, require_activation_snapshots=True)

        assert m_lp["historical_explanation_retention"] == 1.0
        assert m_lp["novel_prediction_pass_rate"] >= m_ex["novel_prediction_pass_rate"] - 1e-9

        ex_ver_calls += th_ex.verification_receipts.counts().get("explain_obligation", 0)
        lp_ver_calls += th_lp.verification_receipts.counts().get("explain_obligation", 0)
        ex_rej_calls += th_ex.verification_receipts.counts().get("rejected_candidate_work", 0)
        lp_rej_calls += th_lp.verification_receipts.counts().get("rejected_candidate_work", 0)

    assert lp_ver_calls < ex_ver_calls
    assert lp_rej_calls < ex_rej_calls
