"""Contract & benchmark unit tests for Stage U1.4 (`m12_replay_config_v4`, `cost_normalized_roi` policy, & U1 suites)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from hegel_machine.cognition.m11_benchmark_worlds import (  # noqa: E402
    assert_world_zero_leakage,
    build_blind_multiworld_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import GeneralizedWormhole, TheoryNode  # noqa: E402
from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine  # noqa: E402
from hegel_machine.cognition.m11_revision_blanket import (  # noqa: E402
    ConflictDiagnosis,
    ContradictionEngine,
    DynamicRevisionBlanket,
)
from hegel_machine.cognition.m11_theory_state import GlobalTheoryState  # noqa: E402
from hegel_machine.cognition.m12_replay_kernel import (  # noqa: E402
    REPLAY_CONFIG_SCHEMA_VERSION,
    REPLAY_CONFIG_SCHEMA_VERSION_V4,
    ExactCounterfactualReplayKernel,
    TrajectoryRecorder,
    compute_decision_state_digest,
    compute_replay_config_digest,
    extract_engine_replay_config,
    is_complete_v3_replay_config,
    is_complete_v4_replay_config,
    normalize_replay_execution_config,
)
from hegel_machine.cognition.m12_revision_policy import (  # noqa: E402
    LEGACY_POLICY_SCHEMA_V2,
    PUBLIC_BASE_FEATURE_NAMES,
    U1_POLICY_FEATURE_NAMES,
    U1_POLICY_SCHEMA_V3,
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    collect_policy_training_dataset,
    extract_policy_state_features,
    retag_world_split_id,
)
import run_u1_unified_kernel_validation as u1_val  # noqa: E402


def test_u1_4_replay_config_v3_legacy_parity_and_v4_u1_binding(tmp_path: Path) -> None:
    """Default engines emit `m12_replay_config_v3`; non-default U1 fields bind into `m12_replay_config_v4` (fail-closed)."""
    world = build_blind_multiworld_suite(n_worlds=1, base_seed=7401)[0]
    obs0 = world.observations[0]

    # 1. Legacy default engine -> exact `m12_replay_config_v3`
    eng_default = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=world.active_query_oracle)
    cfg_v3 = extract_engine_replay_config(eng_default)
    assert cfg_v3["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION
    assert is_complete_v3_replay_config(cfg_v3) is True
    assert is_complete_v4_replay_config(cfg_v3) is False

    # 2. Non-default U1 fields -> `m12_replay_config_v4` with distinct digest
    eng_u1_a = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        dof_penalty_gamma=0.30,
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=1,
        active_query_points_per_call=3,
        disagreement_tol_multiplier=2.8,
        active_query_oracle=world.active_query_oracle,
    )
    eng_u1_b = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        dof_penalty_gamma=0.55,
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=1,
        active_query_points_per_call=3,
        disagreement_tol_multiplier=2.8,
        active_query_oracle=world.active_query_oracle,
    )
    cfg_v4_a = extract_engine_replay_config(eng_u1_a)
    cfg_v4_b = extract_engine_replay_config(eng_u1_b)
    assert cfg_v4_a["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION_V4
    assert is_complete_v4_replay_config(cfg_v4_a) is True
    assert compute_replay_config_digest(execution_config=cfg_v4_a) != compute_replay_config_digest(execution_config=cfg_v3)
    assert compute_replay_config_digest(execution_config=cfg_v4_a) != compute_replay_config_digest(execution_config=cfg_v4_b)

    # Record v4 transition, reload JSONL, verify exact hit on matching v4 and miss on default v3 / mismatched v4!
    jsonl_path = tmp_path / "u1_v4_trace.jsonl"
    rec = TrajectoryRecorder(jsonl_path=jsonl_path, store_post_snapshots=True)
    th_rec = GlobalTheoryState()
    rep = rec.run_step(eng_u1_a, th_rec, obs0)

    kernel = ExactCounterfactualReplayKernel.from_jsonl(jsonl_path)
    assert kernel.recorded_transition_count() == 1

    th_q = GlobalTheoryState()
    miss_default = kernel.replay_step(th_q, obs0, rep.chosen_action, execution_config=None, mutate_theory=False)
    assert miss_default.source == "unknown_unrecorded"
    assert miss_default.executed is False

    miss_other_v4 = kernel.replay_step(th_q, obs0, rep.chosen_action, execution_config=cfg_v4_b, mutate_theory=False)
    assert miss_other_v4.source == "unknown_unrecorded"
    assert miss_other_v4.executed is False

    hit_v4 = kernel.replay_step(th_q, obs0, rep.chosen_action, execution_config=cfg_v4_a, mutate_theory=True)
    assert hit_v4.source == "verified_exact_transition"
    assert hit_v4.executed is True
    assert th_q.theory_sha256() == th_rec.theory_sha256()

    # 3. Fail-closed on invalid U1 config dict
    bad_cfg = {**cfg_v4_a, "epistemic_scoring_mode": "unknown_mode"}
    norm_bad = normalize_replay_execution_config(bad_cfg)
    assert norm_bad["config_supported_for_exact_replay"] is False
    out_bad = kernel.replay_step(GlobalTheoryState(), obs0, rep.chosen_action, execution_config=bad_cfg, mutate_theory=False)
    assert out_bad.source == "unsupported_exact_replay_config"
    assert out_bad.executed is False

    # 4. `compute_decision_state_digest` binds `GeneralizedWormhole` state when non-empty
    th_w = GlobalTheoryState()
    n1 = TheoryNode(node_id="n_src", domain="d_a", layer_role="mid_mechanism", claim="src", basis_terms=["x"], weights=[1.0])
    n2 = TheoryNode(node_id="n_tgt", domain="d_b", layer_role="mid_mechanism", claim="tgt", basis_terms=["y"], weights=[1.0])
    th_w.upsert_node(n1)
    th_w.upsert_node(n2)
    dig_before_wh = compute_decision_state_digest(th_w)
    th_w.register_wormhole(
        GeneralizedWormhole(
            wormhole_id="wh_test_1",
            version=1,
            source_node_id="n_src",
            source_node_version=1,
            target_node_id="n_tgt",
            target_node_version=1,
            morphism_kind="affine_scale",
            input_mapping={"role_map": {"x": "y"}, "scales": {"x": 2.0}, "shifts": {}},
            output_mapping={"scale": 1.0, "shift": 0.0},
            epistemic_status="validated",
        )
    )
    dig_after_wh = compute_decision_state_digest(th_w)
    assert dig_before_wh != dig_after_wh


def test_u1_4_feature_name_gating_v2_compatibility_and_v3_roi_policy(tmp_path: Path) -> None:
    """Verify v2 24-D feature invariance under `wormhole_morphism_mismatch` and v3 ROI policy + inner CV + stop-loss."""
    worlds = [retag_world_split_id(w, "u1_pol_unit") for w in build_blind_multiworld_suite(n_worlds=3, base_seed=7420)]
    w0 = worlds[0]
    th = GlobalTheoryState()
    obs0 = w0.observations[0]
    init_obl = th.explain_obligation(obs0, update_ledger=False)
    diag = ContradictionEngine.diagnose(th, obs0, prediction=init_obl.prediction_result)
    blanket = DynamicRevisionBlanket.discover_blanket(th, obs0, diag.explanation_path, diagnosis=diag)

    # Simulate U1 `wormhole_morphism_mismatch` diagnosis: v2 features MUST stay 24-D, U1 features 30-D!
    wh_diag = ConflictDiagnosis(
        conflict_kind="wormhole_morphism_mismatch",
        residual_rmse=diag.residual_rmse,
        tolerance=diag.tolerance,
        explanation_path=list(diag.explanation_path),
        recommended_actions=["Unify", "Specialize"],
    )
    phi_v2 = extract_policy_state_features(th, obs0, wh_diag, blanket)
    phi_u1 = extract_policy_state_features(th, obs0, wh_diag, blanket, feature_names=U1_POLICY_FEATURE_NAMES)
    assert phi_v2.shape == (24,)
    assert phi_u1.shape == (30,)
    assert phi_u1[U1_POLICY_FEATURE_NAMES.index("conflict_is_wormhole_morphism_mismatch")] == 1.0
    assert np.all(np.isfinite(phi_u1))

    snapshots, _, _ = collect_policy_training_dataset(worlds[:2], max_snapshots_per_world=14)
    pol_v2 = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="u1_v2_check", policy_objective_mode="legacy_log_cost")
    pol_v3 = LearnedRevisionPolicy.fit(snapshots, training_seed_tag="u1_v3_check", policy_objective_mode="cost_normalized_roi")

    assert pol_v2.schema_version == LEGACY_POLICY_SCHEMA_V2
    assert pol_v2.feature_names == PUBLIC_BASE_FEATURE_NAMES
    assert pol_v3.schema_version == U1_POLICY_SCHEMA_V3
    assert pol_v3.feature_names == U1_POLICY_FEATURE_NAMES
    assert pol_v3.inner_cv_summary["cv_folds"] >= 2

    # Save & reload both v2 and v3 JSON policies cleanly
    p2_file = tmp_path / "pol_v2.json"
    p3_file = tmp_path / "pol_v3.json"
    pol_v2.save_json(p2_file)
    pol_v3.save_json(p3_file)
    rel_v2 = LearnedRevisionPolicy.load_json(p2_file)
    rel_v3 = LearnedRevisionPolicy.load_json(p3_file)
    assert rel_v2.weights_sha256 == pol_v2.weights_sha256
    assert rel_v3.weights_sha256 == pol_v3.weights_sha256
    assert rel_v3.rank_families(th, obs0, diag, blanket) == pol_v3.rank_families(th, obs0, diag, blanket)

    # Verify `PolicyGuidedRevisionEngine` auto-enables `selective_stop_loss` for v3 and preserves 100% retention
    target_w = worlds[2]
    th_run = GlobalTheoryState()
    guided_u1 = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=target_w.active_query_oracle),
        mode="learned",
        learned_policy=rel_v3,
        guided_family_budget=2,
        max_candidate_evals_per_step=24,
    )
    assert guided_u1.selective_stop_loss is True
    assert extract_engine_replay_config(guided_u1.engine)["config_schema_version"] == REPLAY_CONFIG_SCHEMA_VERSION_V4

    reps = []
    snaps_map = {}
    for ob in target_w.observations:
        reps.append(guided_u1.hegel_step(th_run, ob))
        snaps_map[ob.step_index] = th_run.clone()
    ev = evaluate_theory_on_world(th_run, target_w, reps, step_theories=snaps_map, require_activation_snapshots=True)
    assert ev["historical_explanation_retention"] == 1.0
    assert th_run.verification_receipts.counts().get("explain_obligation", 0) >= len(target_w.observations)


def test_u1_validation_suites_zero_leakage_determinism_and_split_disjointness() -> None:
    """Verify U1-A (40 worlds) and U1-B (train + N=24 held-out) zero leakage, determinism, and 0 digest overlap."""
    u1a_1 = u1_val.build_u1a_40_world_suite()
    u1a_2 = u1_val.build_u1a_40_world_suite()
    assert len(u1a_1) == 40
    assert Counter(str(w.oracle_audit_metadata.get("stratum")) for w in u1a_1) == {
        st: 8 for st in u1_val.U1A_STRATA
    }
    for w1, w2 in zip(u1a_1, u1a_2):
        assert_world_zero_leakage(w1)
        assert [ob.observation_digest() for ob in w1.observations] == [ob.observation_digest() for ob in w2.observations]

    u1b_tr = u1_val.build_u1b_training_suite()
    u1b_te = u1_val.build_u1b_heldout_n24_suite()
    assert len(u1b_te) == 24
    disj = u1_val.assert_strict_split_disjointness(u1b_tr, u1b_te)
    assert disj["overlapping_world_ids"] == 0
    assert disj["overlapping_observation_digests"] == 0


def test_u1a_representative_strata_end_to_end_smoke() -> None:
    """Smoke-test 1 world from each of the 5 U1-A strata across `Unified_Hegel_U1_Active` vs baselines."""
    u1a = u1_val.build_u1a_40_world_suite()
    by_st = {}
    for w in u1a:
        st = str(w.oracle_audit_metadata["stratum"])
        if st not in by_st:
            by_st[st] = w

    # 1. Sparse transfer: U1_Active passes OOD while Legacy_M11_FullHegel overfits 4 points
    r_sp_u1 = u1_val.run_u1a_episode("Unified_Hegel_U1_Active", by_st["sparse_transfer"])
    r_sp_leg = u1_val.run_u1a_episode("Legacy_M11_FullHegel", by_st["sparse_transfer"])
    assert r_sp_u1["historical_retention"] == 1.0
    assert r_sp_u1["novel_ood_pass_rate"] == 1.0
    assert r_sp_u1["validated_wormhole_count"] >= 1
    assert r_sp_u1["novel_ood_pass_rate"] > r_sp_leg["novel_ood_pass_rate"]

    # 2. Shared premise revision: U1_Active beats Strong_WormholeDAG via unseen d3 propagation
    r_sh_u1 = u1_val.run_u1a_episode("Unified_Hegel_U1_Active", by_st["shared_premise_revision"])
    r_sh_wh = u1_val.run_u1a_episode("Strong_WormholeDAG", by_st["shared_premise_revision"])
    assert r_sh_u1["historical_retention"] == 1.0
    assert r_sh_u1["novel_ood_pass_rate"] == 1.0
    assert r_sh_u1["novel_ood_pass_rate"] > r_sh_wh["novel_ood_pass_rate"]

    # 3. Chained 2-stage wormhole transfer: U1_Active binds both B and C via GeneralizedWormhole and beats Legacy
    r_ch_u1 = u1_val.run_u1a_episode("Unified_Hegel_U1_Active", by_st["chained_wormhole_transfer"])
    r_ch_leg = u1_val.run_u1a_episode("Legacy_M11_FullHegel", by_st["chained_wormhole_transfer"])
    assert r_ch_u1["historical_retention"] == 1.0
    assert r_ch_u1["novel_ood_pass_rate"] == 1.0
    assert r_ch_u1["validated_wormhole_count"] >= 2
    assert r_ch_u1["novel_ood_pass_rate"] > r_ch_leg["novel_ood_pass_rate"]

    # 4. Underdetermined active falsification: U1_Active triggers `AcquireObservation` (`max_active_queries=1`) and beats Passive!
    r_ac_act = u1_val.run_u1a_episode("Unified_Hegel_U1_Active", by_st["underdetermined_active_falsification"])
    r_ac_pas = u1_val.run_u1a_episode("Unified_Hegel_U1_Passive", by_st["underdetermined_active_falsification"])
    assert r_ac_act["historical_retention"] == 1.0
    assert r_ac_act["active_queries_used"] == 1
    assert r_ac_act["novel_ood_pass_rate"] == 1.0
    assert r_ac_act["novel_ood_pass_rate"] > r_ac_pas["novel_ood_pass_rate"]

    # 5. Negative control: 100% retention & OOD pass, zero false queries
    r_neg = u1_val.run_u1a_episode("Unified_Hegel_U1_Active", by_st["negative_controls"])
    assert r_neg["historical_retention"] == 1.0
    assert r_neg["novel_ood_pass_rate"] == 1.0
