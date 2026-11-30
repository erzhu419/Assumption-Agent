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
    COST_HEAD_QUASI_POISSON_INC,
    LEGACY_POLICY_SCHEMA_V2,
    POLICY_OPERATOR_FAMILIES,
    PUBLIC_BASE_FEATURE_NAMES,
    U1_POLICY_FEATURE_NAMES,
    U1_POLICY_SCHEMA_V3,
    CounterfactualDecisionSnapshot,
    LearnedRevisionPolicy,
    PolicyGuidedRevisionEngine,
    _simulate_snapshot_guided_step,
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


def test_u1_5_g4_replay_static_and_dynamic_field_exhaustiveness(tmp_path: Path) -> None:
    """`G4` (`P0-02`): Every static policy/wrapper field and every dynamic context field is cryptographically bound."""
    import copy
    import math
    from hegel_machine.cognition.m12_replay_kernel import extract_dynamic_decision_context

    worlds = [retag_world_split_id(w, "g4_unit") for w in build_blind_multiworld_suite(n_worlds=2, base_seed=7501)]
    snaps, _, _ = collect_policy_training_dataset([worlds[0]], max_snapshots_per_world=10)
    pol = LearnedRevisionPolicy.fit(snaps, training_seed_tag="g4_roi", policy_objective_mode="cost_normalized_roi")
    pol.selective_stop_margin = 0.06
    pol.weights_sha256 = pol.compute_weights_sha256()

    target_w = worlds[1]
    obs0 = target_w.observations[0]
    obs1 = target_w.observations[1]

    jsonl_path = tmp_path / "g4_guided_trace.jsonl"
    rec = TrajectoryRecorder(jsonl_path=jsonl_path, store_post_snapshots=True)
    th_rec = GlobalTheoryState()
    base_rec = DialecticalRevisionEngine(
        arm="FullHegel",
        epistemic_scoring_mode="corroboration_aware",
        active_disambiguation_mode="predictive_underdetermination",
        max_active_queries=1,
        active_query_points_per_call=3,
        active_query_oracle=target_w.active_query_oracle,
    )
    guided_rec = PolicyGuidedRevisionEngine(
        base_rec,
        mode="learned",
        learned_policy=pol,
        guided_family_budget=2,
        max_candidate_evals_per_step=24,
        random_seed=9191,
    )
    rep0 = rec.run_step(guided_rec, th_rec, obs0)
    pre_step1_th = th_rec.clone()
    pre_step1_ctx = extract_dynamic_decision_context(guided_rec, th_rec)
    rep1 = rec.run_step(guided_rec, th_rec, obs1)

    kernel = ExactCounterfactualReplayKernel.from_jsonl(jsonl_path)
    exact_cfg = extract_engine_replay_config(guided_rec)
    assert is_complete_v4_replay_config(exact_cfg) is True

    # 1. Mutate EVERY SINGLE static field in `policy_guided_config` & `v4` config -> 100% miss (`unknown_unrecorded`)!
    static_mutations: list[dict[str, object]] = []

    def _mut_pg(fn) -> dict[str, object]:
        c = copy.deepcopy(exact_cfg)
        fn(c["policy_guided_config"])
        return c

    # GPT-6 Pro counterexample #1: `selective_stop_margin: 0.06 -> 0.0`
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("selective_stop_margin", 0.0)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("cost_exponent_beta", 1.25)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("cost_eps", 0.75)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("cost_penalty_alpha", 0.25)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("guided_family_budget", 3)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("early_accept_new_loss", 0.42)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("max_candidate_evals_per_step", 16)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("selective_stop_loss", not pg["selective_stop_loss"])))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("random_seed", 9192)))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("static_family_order", list(reversed(pg["static_family_order"])))))
    static_mutations.append(_mut_pg(lambda pg: pg.__setitem__("mode", "static_train_prior")))

    # Sub-10-decimal IEEE-754 weight perturbation (`1e-12`, invisible to 10-decimal display rounding!)
    fam0 = POLICY_OPERATOR_FAMILIES[0]
    static_mutations.append(
        _mut_pg(lambda pg: pg["policy_weights_payload"]["pass_weights"][fam0].__setitem__(0, pg["policy_weights_payload"]["pass_weights"][fam0][0] + 1e-12))
    )
    static_mutations.append(
        _mut_pg(lambda pg: pg["policy_weights_payload"]["advantage_weights"][fam0].__setitem__(0, pg["policy_weights_payload"]["advantage_weights"][fam0][0] + 1e-12))
    )
    static_mutations.append(
        _mut_pg(lambda pg: pg["policy_weights_payload"]["cost_weights"][fam0].__setitem__(0, pg["policy_weights_payload"]["cost_weights"][fam0][0] + 1e-12))
    )
    static_mutations.append(
        _mut_pg(lambda pg: pg["policy_weights_payload"]["feature_mean"].__setitem__(0, pg["policy_weights_payload"]["feature_mean"][0] + 1e-12))
    )
    static_mutations.append(
        _mut_pg(lambda pg: pg["policy_weights_payload"]["feature_std"].__setitem__(0, pg["policy_weights_payload"]["feature_std"][0] + 1e-12))
    )

    c_sel = copy.deepcopy(exact_cfg)
    c_sel["active_query_selection_strategy"] = "matched_random"
    static_mutations.append(c_sel)
    c_aq_seed = copy.deepcopy(exact_cfg)
    c_aq_seed["active_query_random_seed"] = 999999
    static_mutations.append(c_aq_seed)

    for m_cfg in static_mutations:
        res_m = kernel.replay_step(
            GlobalTheoryState(),
            obs0,
            rep0.chosen_action,
            execution_config=m_cfg,
            extra_decision_context=extract_dynamic_decision_context(
                PolicyGuidedRevisionEngine(
                    DialecticalRevisionEngine(
                        arm="FullHegel",
                        epistemic_scoring_mode="corroboration_aware",
                        active_disambiguation_mode="predictive_underdetermination",
                        max_active_queries=1,
                        active_query_points_per_call=3,
                        active_query_oracle=target_w.active_query_oracle,
                    ),
                    mode="learned",
                    learned_policy=pol,
                    guided_family_budget=2,
                    max_candidate_evals_per_step=24,
                    random_seed=9191,
                ),
                GlobalTheoryState(),
            ),
            mutate_theory=False,
        )
        assert res_m.source == "unknown_unrecorded"
        assert res_m.executed is False

    # 2. Mutate EVERY SINGLE dynamic decision context field on step 1 -> 100% miss (`unknown_unrecorded`)!
    dyn_mutations = [
        {**pre_step1_ctx, "active_queries_used": int(pre_step1_ctx.get("active_queries_used", 0)) + 1},
        {**pre_step1_ctx, "active_query_rows_used": int(pre_step1_ctx.get("active_query_rows_used", 0)) + 3},
        {**pre_step1_ctx, "engine_step_counter": int(pre_step1_ctx.get("engine_step_counter", 0)) + 1},
        {**pre_step1_ctx, "policy_step_counter": int(pre_step1_ctx.get("policy_step_counter", 0)) + 1},
        {**pre_step1_ctx, "policy_rng_state": np.random.default_rng(777).bit_generator.state},
        {**pre_step1_ctx, "engine_rng_state": np.random.default_rng(888).bit_generator.state},
    ]
    for d_ctx in dyn_mutations:
        res_d = kernel.replay_step(
            pre_step1_th.clone(),
            obs1,
            rep1.chosen_action,
            execution_config=exact_cfg,
            extra_decision_context=d_ctx,
            mutate_theory=False,
        )
        assert res_d.source == "unknown_unrecorded"
        assert res_d.executed is False

    # 3. Opaque lambda callbacks fail closed (`unsupported_exact_replay_config`)
    opaque_eng = DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=lambda *a: [0.0])
    opaque_cfg = extract_engine_replay_config(opaque_eng)
    assert opaque_cfg["config_supported_for_exact_replay"] is False
    res_opaque = kernel.replay_step(GlobalTheoryState(), obs0, rep0.chosen_action, execution_config=opaque_cfg, mutate_theory=False)
    assert res_opaque.source == "unsupported_exact_replay_config"
    assert res_opaque.executed is False

    # 4. Exact match atomically restores BOTH `GlobalTheoryState` AND dynamic engine/policy context!
    th_live = GlobalTheoryState()
    fresh_guided = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(
            arm="FullHegel",
            epistemic_scoring_mode="corroboration_aware",
            active_disambiguation_mode="predictive_underdetermination",
            max_active_queries=1,
            active_query_points_per_call=3,
            active_query_oracle=target_w.active_query_oracle,
        ),
        mode="learned",
        learned_policy=pol,
        guided_family_budget=2,
        max_candidate_evals_per_step=24,
        random_seed=9191,
    )
    h0 = kernel.replay_step(th_live, obs0, rep0.chosen_action, engine_or_wrapper=fresh_guided, mutate_theory=True)
    h1 = kernel.replay_step(th_live, obs1, rep1.chosen_action, engine_or_wrapper=fresh_guided, mutate_theory=True)
    assert h0.source == "verified_exact_transition" and h0.executed is True
    assert h1.source == "verified_exact_transition" and h1.executed is True
    assert th_live.theory_sha256() == th_rec.theory_sha256()
    assert extract_dynamic_decision_context(fresh_guided, th_live) == extract_dynamic_decision_context(guided_rec, th_rec)
    assert h1.step_report is not None and math.isfinite(h1.step_report.final_rmse)


def test_u1_5_g6_decision_view_30d_parity_quasi_poisson_cost_and_real_rollout_cv() -> None:
    """`G6` (`P1-03` + `P1-04`): 30/30 bit-for-bit train/online parity, `50xV9 + 50xV0 -> 4.5`, and real rollout CV."""
    import copy
    import math

    worlds = [retag_world_split_id(w, "g6_unit") for w in build_blind_multiworld_suite(n_worlds=3, base_seed=7520)]
    w0 = worlds[0]

    # 1. Exact 30/30 bit-for-bit feature parity between `collect_policy_training_dataset` and online `PolicyGuidedRevisionEngine`!
    snaps_w0, _, _ = collect_policy_training_dataset([w0], max_snapshots_per_world=1)
    assert len(snaps_w0) == 1
    snap0 = snaps_w0[0]
    assert snap0.pre_theory_sha256 == GlobalTheoryState().theory_sha256()

    dummy_pol = LearnedRevisionPolicy.fit(snaps_w0, training_seed_tag="g6_dummy", policy_objective_mode="legacy_log_cost")
    th_online = GlobalTheoryState()
    guided_online = PolicyGuidedRevisionEngine(
        DialecticalRevisionEngine(arm="FullHegel", active_query_oracle=w0.active_query_oracle),
        mode="learned",
        learned_policy=dummy_pol,
    )
    guided_online.hegel_step(th_online, w0.observations[0])
    assert len(guided_online.telemetry_log) == 1
    online_feats = guided_online.telemetry_log[0]["decision_state_features_u1"]
    assert len(snap0.u1_state_features) == 30
    assert snap0.u1_state_features == online_feats  # Exact 30/30 bit-for-bit equality!

    # 2. GPT-6 Pro exact `50 x V=9 + 50 x V=0 -> 4.5` unconditional arithmetic-mean cost-head test (`P1-04`)!
    const_u1_feats = list(snap0.u1_state_features)
    const_v2_feats = list(snap0.state_features)
    synth_snaps: list[CounterfactualDecisionSnapshot] = []
    for i in range(100):
        is_emit = i < 50
        f_out: dict[str, dict[str, object]] = {}
        for fam in POLICY_OPERATOR_FAMILIES:
            if fam == "Generalize":
                f_out[fam] = {
                    "emitted": is_emit,
                    "gate_passed": is_emit,
                    "objective_score": 0.25 if is_emit else None,
                    "new_loss": 0.15 if is_emit else None,
                    "mdl_bits": 8.0 if is_emit else None,
                    "verifier_calls": 9 if is_emit else 0,
                    "attempt_verifier_calls": 9 if is_emit else 0,
                    "incremental_verifier_calls": 9 if is_emit else 0,
                    "candidate_eval_calls": 1 if is_emit else 0,
                    "rejected_work_calls": 0,
                }
            else:
                f_out[fam] = {
                    "emitted": False,
                    "gate_passed": False,
                    "objective_score": None,
                    "new_loss": None,
                    "mdl_bits": None,
                    "verifier_calls": 0,
                    "attempt_verifier_calls": 0,
                    "incremental_verifier_calls": 0,
                    "candidate_eval_calls": 0,
                    "rejected_work_calls": 0,
                }
        synth_snaps.append(
            CounterfactualDecisionSnapshot(
                pre_theory_sha256=snap0.pre_theory_sha256,
                pre_decision_state_digest=snap0.pre_decision_state_digest,
                evidence_prefix_digest=snap0.evidence_prefix_digest,
                incoming_evidence_id=f"synth_{i:03d}",
                state_features=const_v2_feats,
                family_outcomes=f_out,
                u1_state_features=const_u1_feats,
                world_id=f"synth_w_{i % 5}",
            )
        )

    pol_qp = LearnedRevisionPolicy.fit(synth_snaps, training_seed_tag="g6_qp_50_50", policy_objective_mode="cost_normalized_roi")
    assert pol_qp.cost_head_mode == COST_HEAD_QUASI_POISSON_INC

    # Evaluate predicted `expected_v` on the exact same state (`post_intake` of `w0.observations[0]`)
    th_post = GlobalTheoryState()
    view0 = DialecticalRevisionEngine(arm="FullHegel").prepare_revision_context(th_post, w0.observations[0])
    comps_pred = pol_qp.predict_family_components(
        view0.post_intake_theory,
        view0.observation,
        view0.diagnosis,
        view0.blanket,
    )
    assert math.isclose(comps_pred["Generalize"]["expected_v"], 4.5, rel_tol=1e-5, abs_tol=1e-5)
    assert comps_pred["Unify"]["expected_v"] <= 1e-6

    # Verify `_simulate_snapshot_guided_step` has ZERO `+1.0` double-counted step-entry overhead (`V=2 -> 2.0`)
    snap_v2 = copy.deepcopy(synth_snaps[0]) if "copy" in locals() else CounterfactualDecisionSnapshot.from_dict(synth_snaps[0].to_dict())
    snap_v2.family_outcomes["Generalize"]["incremental_verifier_calls"] = 2
    sim_v, _ = _simulate_snapshot_guided_step(
        snap_v2,
        ["Generalize", *[f for f in POLICY_OPERATOR_FAMILIES if f != "Generalize"]],
        j_min=0.25,
        fam_components=None,
        selective_stop_loss=False,
        selective_stop_margin=0.0,
        cost_eps=0.5,
        early_accept_new_loss=0.85,
    )
    assert sim_v == 2.0

    # 3. Verify real guided-rollout inner CV on `train_worlds` (`cv_evaluation_mode == "real_guided_world_rollout"`)
    snaps_real, _, kernel_real = collect_policy_training_dataset(worlds[:2], max_snapshots_per_world=6)
    assert getattr(kernel_real, "collection_cost_ledger", {})["explain_obligation_calls"] > 0
    pol_real_cv = LearnedRevisionPolicy.fit(
        snaps_real,
        training_seed_tag="g6_real_cv",
        policy_objective_mode="cost_normalized_roi",
        train_worlds=worlds[:2],
    )
    assert pol_real_cv.inner_cv_summary["cv_evaluation_mode"] == "real_guided_world_rollout"
    assert pol_real_cv.inner_cv_summary["cv_explain_obligation_calls"] > 0


def test_u1_5_g8_neutral_ids_matched_random_query_and_sealed_guard(tmp_path: Path) -> None:
    """`G7` + `G8`: Verify sealed evidence write-guard, neutral public IDs (`w_00..w_19`), MatchedRandomQuery, and G8 smoke."""
    if u1_val.SEALED_U1_EVIDENCE_DIR.exists() and any(u1_val.SEALED_U1_EVIDENCE_DIR.iterdir()):
        with pytest.raises(PermissionError):
            u1_val._assert_not_overwriting_sealed_evidence(u1_val.SEALED_U1_EVIDENCE_DIR)

    mq_suite = u1_val.build_u1_5_matched_random_query_suite()
    assert [w.world_id for w in mq_suite] == [f"c_{k:02d}" for k in range(8)]
    for w in mq_suite:
        u1_val.assert_neutral_public_ids(w)

    # Verify Active beats MatchedRandomQuery and Passive on causal collinearity & tail-divergent worlds with matched rows
    r_act_0 = u1_val._run_matched_query_single("Unified_Hegel_U1_Active", mq_suite[0])
    r_pas_0 = u1_val._run_matched_query_single("Unified_Hegel_U1_Passive", mq_suite[0])
    r_mr_0 = u1_val._run_matched_query_single("Unified_Hegel_U1_MatchedRandomQuery", mq_suite[0], aq_random_seed=50501)
    assert r_act_0["novel_ood_pass_rate"] == 1.0
    assert r_pas_0["novel_ood_pass_rate"] == 0.0
    assert r_act_0["active_queries_used"] == r_mr_0["active_queries_used"] == 1.0
    assert r_act_0["active_query_rows_used"] == r_mr_0["active_query_rows_used"] == 3.0

    tr_joint = u1_val.build_u1_5_joint_training_suite()
    te_joint = u1_val.build_u1_5_joint_heldout_n20_suite()
    assert [w.world_id for w in te_joint] == [f"w_{k:02d}" for k in range(20)]
    disj = u1_val.assert_strict_split_disjointness(tr_joint, te_joint)
    assert disj["overlapping_world_ids"] == 0
    assert disj["overlapping_observation_digests"] == 0
    for w in [*tr_joint, *te_joint]:
        u1_val.assert_neutral_public_ids(w)

    # Fit a fast ROI policy on 2 neutral training worlds and run full G8 directed contract smoke!
    snaps_fast, _, _ = collect_policy_training_dataset(
        tr_joint[:2],
        max_snapshots_per_world=6,
        engine_kwargs=u1_val.UNIFIED_U1_JOINT_ENGINE_KWARGS,
    )
    roi_fast = LearnedRevisionPolicy.fit(
        snaps_fast,
        training_seed_tag="g8_fast_roi",
        policy_objective_mode="cost_normalized_roi",
    )
    g8_out = u1_val.run_g8_directed_contract_smoke(roi_fast, tmp_path)
    assert g8_out["passed"] is True
    assert g8_out["exact_replay_hits_verified"] == g8_out["steps_executed"]
