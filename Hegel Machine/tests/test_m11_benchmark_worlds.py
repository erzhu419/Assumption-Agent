"""Zero-leakage, N04/N05 integrity, S1-S5 mechanism, 6-arm E2E, and blanket receipt tests for M11."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re

import numpy as np
import pytest

from hegel_machine.cognition.m11_benchmark_worlds import (
    HiddenWorldEpisode,
    assert_world_zero_leakage,
    build_blanket_scaling_world,
    build_blind_multiworld_suite,
    build_canonical_dialectical_world,
    build_out_of_template_suite,
    build_s3_donor_control_episodes,
    build_topological_s1_to_s5_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import (
    FORBIDDEN_OBSERVATION_KEYS,
    M11_ABLATION_ARMS,
    ConservativeExtensionCert,
    M11StepReport,
    TheoryNode,
    WorldObservation,
)


def test_benchmark_module_strictly_decoupled_from_engine() -> None:
    """`m11_benchmark_worlds.py` must import ONLY `.m11_contracts`, stdlib, and numpy."""
    bench_file = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "hegel_machine"
        / "cognition"
        / "m11_benchmark_worlds.py"
    )
    tree = ast.parse(bench_file.read_text(encoding="utf-8"))
    forbidden_modules = {
        "m11_theory_state",
        "m11_revision_blanket",
        "m11_dialectical_engine",
        "hegel_machine.cognition.m11_theory_state",
        "hegel_machine.cognition.m11_revision_blanket",
        "hegel_machine.cognition.m11_dialectical_engine",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in forbidden_modules
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in forbidden_modules


def test_zero_leakage_no_noise_hint_and_non_unit_saturation_rates() -> None:
    """Verify NO WorldObservation leaks forbidden keys, formulas, or `noise_std_hint` across ALL suites."""
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        WorldObservation(
            evidence_id="bad_obs",
            step_index=0,
            domain="domain_1",
            feature_names=("v",),
            x_rows=((1.0,),),
            y_values=(2.0,),
            tolerance=0.1,
            observable_context={"ground_truth_expr": "2.0 * v"},
        )

    canonical = build_canonical_dialectical_world(seed=42)
    blind_worlds = build_blind_multiworld_suite(n_worlds=12, base_seed=2026)
    oot_worlds = build_out_of_template_suite(n_worlds=4, base_seed=3026)
    s1_s5_worlds = build_topological_s1_to_s5_suite(base_seed=4026)
    s3_controls = list(build_s3_donor_control_episodes(base_seed=4026).values())
    scaling_worlds = [
        build_blanket_scaling_world(n_domains=n, obligations_per_domain=4, seed=7)
        for n in (2, 3, 4, 8, 12)
    ]

    all_worlds: list[HiddenWorldEpisode] = [
        canonical,
        *blind_worlds,
        *oot_worlds,
        *s1_s5_worlds,
        *s3_controls,
        *scaling_worlds,
    ]
    banned_tokens = set(FORBIDDEN_OBSERVATION_KEYS) | {
        "poly_transition",
        "dimensionless_product",
        "rational_saturation",
        "coupled_quad_interaction",
        "damped_oscillator_drift",
        "saturating_exponential_drift",
        "Specialize",
        "Generalize",
        "Reground",
        "Unify",
        "Collapse",
        "**2",
        "sin(",
        "exp(",
    }

    for world in all_worlds:
        assert_world_zero_leakage(world)
        for obs in world.observations:
            assert obs.noise_std_hint is None, f"Simulator noise_std_hint leaked in {obs.evidence_id}"
            assert obs.observable_context == {}
            blob = json.dumps(obs.to_dict(), sort_keys=True)
            for tok in banned_tokens:
                assert tok not in blob, f"Leaked banned token {tok!r} in {obs.evidence_id}"

    sat_rates_seen: list[float] = []
    for bw in blind_worlds:
        if bw.oracle_audit_metadata["law_family"] == "rational_saturation":
            for dom_k, formula in bw.oracle_audit_metadata["ground_truth_formulas"].items():
                if dom_k.endswith(("_da", "_dc")):
                    m = re.search(r"/ \(1\.0 \+ ([0-9.]+) \*", formula)
                    assert m is not None, f"Unexpected saturation formula format: {formula}"
                    rate_val = float(m.group(1))
                    assert 0.35 <= rate_val <= 3.50
                    assert abs(rate_val - 1.0) >= 0.14
                    sat_rates_seen.append(rate_val)
    assert len(sat_rates_seen) >= 6


def test_determinism_oot_s1_s5_and_scaling_role_disjointness() -> None:
    """Identical seeds produce bit-exact digests across Canonical, Blind, OOT, S1-S5, and Scaling."""
    c_a = build_canonical_dialectical_world(seed=42)
    c_b = build_canonical_dialectical_world(seed=42)
    c_diff = build_canonical_dialectical_world(seed=99)

    assert len(c_a.observations) == 9
    assert [o.observation_digest() for o in c_a.observations] == [
        o.observation_digest() for o in c_b.observations
    ]
    assert [o.observation_digest() for o in c_a.observations] != [
        o.observation_digest() for o in c_diff.observations
    ]

    s_a = build_topological_s1_to_s5_suite(base_seed=4026)
    s_b = build_topological_s1_to_s5_suite(base_seed=4026)
    assert [w.world_id for w in s_a] == [
        "S1_param_drift",
        "S2_disjoint_regimes",
        "S3_sparse_cross_domain_transfer",
        "S4_upward_unification_and_retroactive",
        "S5_negative_control_false_commonality",
    ]
    for wa, wb in zip(s_a, s_b):
        assert [o.observation_digest() for o in wa.observations] == [
            o.observation_digest() for o in wb.observations
        ]

    for n_dom in (2, 3, 4, 8, 12):
        sw_1 = build_blanket_scaling_world(n_domains=n_dom, obligations_per_domain=4, seed=7)
        sw_2 = build_blanket_scaling_world(n_domains=n_dom, obligations_per_domain=4, seed=7)
        assert [o.observation_digest() for o in sw_1.observations] == [
            o.observation_digest() for o in sw_2.observations
        ]
        for obs in sw_1.observations:
            sample_q = [tuple(float(v) for v in obs.x_rows[0])]
            res = sw_1.active_query_oracle(
                obs.domain, obs.feature_names, sample_q, obs.is_interventional, obs.intervened_var
            )
            assert len(res) == 1 and np.isfinite(res[0])


def test_n04_exact_truncated_normal_scm_oracle_consistency() -> None:
    """`N04`: Out-of-support `Z_obs` under `do(X)` uses exact truncated-normal posterior inside `[z_low, z_high]`."""
    world = build_canonical_dialectical_world(seed=42)
    # In canonical `domain_2`, latent `Z_true ~ Uniform[0.50, 3.50]` and `Y = 2.20 * Z_true + eps_y`.
    # Even if an agent queries extreme `Z_obs = -20.0` or `Z_obs = +40.0` under `do(x)`,
    # `E[Y | do(x), Z_obs]` MUST remain strictly bounded inside `[2.20 * 0.50, 2.20 * 3.50] = [1.10, 7.70]`!
    extreme_queries = [(1.5, -20.0), (1.5, 40.0), (4.5, 1.0), (0.5, 3.2)]
    y_int = world.active_query_oracle("domain_2", ("x", "z"), extreme_queries, True, "x")
    y_obs = world.active_query_oracle("domain_2", ("x", "z"), extreme_queries, False, None)

    assert 1.02 <= y_int[0] <= 1.25, f"Low out-of-support Z_obs leaked linear extrapolation: {y_int[0]}"
    assert 7.55 <= y_int[1] <= 7.78, f"High out-of-support Z_obs leaked linear extrapolation: {y_int[1]}"
    assert abs(y_int[2] - 2.20 * 1.0) < 0.08
    assert abs(y_int[3] - 2.20 * 3.2) < 0.08
    # Observational query at `(x=4.5, z=1.0)` pulls posterior toward `x / 0.90 = 5.0` (clamped inside `[0.50, 3.50]`)
    assert y_obs[2] - y_int[2] > 4.0


def test_n05_missing_activation_snapshot_fails_closed_and_stale_cert_rejected() -> None:
    """`N05` + `P0-03C`: Missing `active_after_step` snapshots fail closed; mutated node version invalidates cert."""
    from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    world = build_canonical_dialectical_world(seed=42)
    theory = GlobalTheoryState()
    engine = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    full_snapshots = {}
    reports = []
    for obs in world.observations:
        reports.append(engine.hegel_step(theory, obs))
        full_snapshots[obs.step_index] = theory.clone()

    # 1. Complete snapshots -> `evaluation_complete == True`
    ev_complete = evaluate_theory_on_world(
        theory, world, reports, step_theories=full_snapshots, require_activation_snapshots=True
    )
    assert ev_complete["evaluation_complete"] is True
    assert ev_complete["evaluation_status"] == "complete"
    assert ev_complete["missing_activation_snapshot_probes"] == []
    assert ev_complete["novel_prediction_accuracy"]["at_active_after_step"]["complete"] is True
    assert ev_complete["novel_prediction_accuracy"]["pass_rate"] == 1.0

    # 2. Omit `step_index == 4` from `step_theories` -> MUST fail closed, NEVER backfill with final step!
    incomplete_snapshots = {k: v for k, v in full_snapshots.items() if k != 4}
    ev_incomplete = evaluate_theory_on_world(
        theory, world, reports, step_theories=incomplete_snapshots, require_activation_snapshots=True
    )
    assert ev_incomplete["evaluation_complete"] is False
    assert ev_incomplete["evaluation_status"] == "incomplete_missing_activation_snapshot"
    assert len(ev_incomplete["missing_activation_snapshot_probes"]) >= 3
    assert ev_incomplete["novel_prediction_accuracy"]["at_active_after_step"]["complete"] is False
    assert (
        ev_incomplete["novel_prediction_accuracy"]["at_active_after_step"]["pass_rate"]
        < ev_complete["novel_prediction_accuracy"]["pass_rate"]
    )

    # 3. `P0-03C`: Mutating an active certified node's version/weights invalidates `certificate_coverage`!
    cov_before = ev_complete["limiting_case_recovery"]["certificate_coverage"]
    assert cov_before > 0.0
    mutated = theory.clone()
    for nd in mutated.active_nodes():
        nd.version += 1
        mutated.upsert_node(nd)
    ev_stale = evaluate_theory_on_world(mutated, world, reports)
    assert ev_stale["limiting_case_recovery"]["certificate_coverage"] == 0.0


def test_s1_to_s5_six_arm_attribution_controls_and_blanket_receipts() -> None:
    """Verify 6-arm separation across Canonical, S1-S5, S3 donor controls, S4 4th-instance propagation, & Blanket receipts."""
    from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
    from hegel_machine.cognition.m11_revision_blanket import verify_per_candidate_blanket_parity
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    assert len(M11_ABLATION_ARMS) == 6
    assert "EqualExprLocal" in M11_ABLATION_ARMS

    # 1. Canonical 6-arm ordering (`FullHegel > EqualExprLocal & WormholeDAG & GrowingTree`)
    canon = build_canonical_dialectical_world(seed=42)
    canon_eval = {}
    for arm in M11_ABLATION_ARMS:
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm=arm, use_blanket=True)
        snaps = {}
        reps = []
        for obs in canon.observations:
            reps.append(eng.hegel_step(th, obs))
            snaps[obs.step_index] = th.clone()
        canon_eval[arm] = evaluate_theory_on_world(th, canon, reps, step_theories=snaps, require_activation_snapshots=True)

    assert canon_eval["FullHegel"]["novel_prediction_pass_rate"] == 1.0
    assert canon_eval["FullHegel"]["novel_prediction_pass_rate"] > canon_eval["EqualExprLocal"]["novel_prediction_pass_rate"]
    assert canon_eval["FullHegel"]["novel_prediction_pass_rate"] > canon_eval["WormholeDAG"]["novel_prediction_pass_rate"]
    assert canon_eval["FullHegel"]["novel_prediction_pass_rate"] > canon_eval["GrowingTree"]["novel_prediction_pass_rate"]

    # 2. S1-S5 Topological Mechanism Suite
    s_suite = {w.world_id: w for w in build_topological_s1_to_s5_suite(base_seed=4026)}

    # S2: GrowingTree > FixedGraph
    s2 = s_suite["S2_disjoint_regimes"]
    s2_res = {}
    for arm in ("FixedGraph", "GrowingTree", "FullHegel"):
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm=arm)
        reps = [eng.hegel_step(th, o) for o in s2.observations]
        s2_res[arm] = evaluate_theory_on_world(th, s2, reps)
    assert s2_res["GrowingTree"]["novel_prediction_pass_rate"] > s2_res["FixedGraph"]["novel_prediction_pass_rate"]

    # S3: WormholeDAG & FullHegel beat BOTH GrowingTree AND EqualExprLocal + drop under Donor Controls!
    s3 = s_suite["S3_sparse_cross_domain_transfer"]
    s3_res = {}
    for arm in ("GrowingTree", "EqualExprLocal", "WormholeDAG", "FullHegel"):
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm=arm)
        reps = [eng.hegel_step(th, o) for o in s3.observations]
        s3_res[arm] = evaluate_theory_on_world(th, s3, reps)
    assert s3_res["WormholeDAG"]["novel_prediction_pass_rate"] == 1.0
    assert s3_res["FullHegel"]["novel_prediction_pass_rate"] == 1.0
    assert s3_res["GrowingTree"]["novel_prediction_pass_rate"] == 0.0
    assert s3_res["EqualExprLocal"]["novel_prediction_pass_rate"] == 0.0

    s3_ctrls = build_s3_donor_control_episodes(base_seed=4026)
    for ctrl_ep in s3_ctrls.values():
        for arm in ("WormholeDAG", "FullHegel"):
            th_c = GlobalTheoryState()
            eng_c = DialecticalRevisionEngine(arm=arm)
            reps_c = [eng_c.hegel_step(th_c, o) for o in ctrl_ep.observations]
            ev_c = evaluate_theory_on_world(th_c, ctrl_ep, reps_c)
            assert ev_c["novel_prediction_pass_rate"] == 0.0
            assert ev_c["action_counts"].get("Unify", 0) == 0

    # S4: Delayed Retroactive Recovery (`retro == 1.0`) + 4th-Instance Shared-Ancestor Propagation!
    s4 = s_suite["S4_upward_unification_and_retroactive"]
    inst4_probe = [p for p in s4.heldout_probes if p.domain == "s4_inst_4"][0]
    y_i4 = np.asarray(inst4_probe.y_values, dtype=float)
    s4_res = {}
    s4_inst4_post_rmse = {}
    s4_inst4_pre_rmse = {}
    for arm in ("WormholeDAG", "EqualExprLocal", "FullHegel"):
        th = GlobalTheoryState()
        eng = DialecticalRevisionEngine(arm=arm)
        reps = []
        for o in s4.observations:
            reps.append(eng.hegel_step(th, o))
            if o.step_index == 5:
                pr5 = th.predict_rows_detailed(inst4_probe.domain, inst4_probe.feature_names, list(inst4_probe.x_rows))
                s4_inst4_pre_rmse[arm] = (
                    float(np.sqrt(np.mean((pr5.values - y_i4) ** 2)))
                    if pr5.valid_mask and all(pr5.valid_mask)
                    else 50.0
                )
            if o.step_index == 7:
                pr7 = th.predict_rows_detailed(inst4_probe.domain, inst4_probe.feature_names, list(inst4_probe.x_rows))
                s4_inst4_post_rmse[arm] = (
                    float(np.sqrt(np.mean((pr7.values - y_i4) ** 2)))
                    if pr7.valid_mask and all(pr7.valid_mask)
                    else 50.0
                )
        s4_res[arm] = evaluate_theory_on_world(th, s4, reps)

    assert s4_res["FullHegel"]["retroactive_resolution_rate"] == 1.0
    assert s4_res["EqualExprLocal"]["retroactive_resolution_rate"] == 0.0
    assert s4_res["WormholeDAG"]["retroactive_resolution_rate"] == 0.0
    assert s4_inst4_pre_rmse["FullHegel"] > 0.80
    assert s4_inst4_post_rmse["FullHegel"] < 0.08
    assert s4_inst4_post_rmse["EqualExprLocal"] > 0.80
    assert s4_inst4_post_rmse["WormholeDAG"] > 0.80

    # S5: Negative Control — zero false `domain="*"` unifications
    s5 = s_suite["S5_negative_control_false_commonality"]
    th_s5 = GlobalTheoryState()
    eng_s5 = DialecticalRevisionEngine(arm="FullHegel")
    reps_s5 = [eng_s5.hegel_step(th_s5, o) for o in s5.observations]
    ev_s5 = evaluate_theory_on_world(th_s5, s5, reps_s5)
    assert ev_s5["theory_compression"]["active_global_shared_nodes"] == 0
    assert ev_s5["action_counts"].get("Unify", 0) == 0
    assert ev_s5["novel_prediction_pass_rate"] == 1.0

    # 3. Blanket Scaling: Real `VerificationReceiptStore` conservation & 100% per-candidate parity
    scale_w = build_blanket_scaling_world(n_domains=6, obligations_per_domain=5, seed=13)
    tb = GlobalTheoryState()
    eb = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    for obs in scale_w.observations:
        eb.hegel_step(tb, obs)

    tf = GlobalTheoryState()
    ef = DialecticalRevisionEngine(arm="FullHegel", use_blanket=False)
    for obs in scale_w.observations:
        ef.hegel_step(tf, obs)

    cb = tb.verification_receipts.counts()
    cf = tf.verification_receipts.counts()
    assert cb["explain_obligation"] < cf["explain_obligation"]
    assert cb["explain_obligation"] + cb["cert_reuse"] == cf["explain_obligation"]

    tp = GlobalTheoryState()
    ep = DialecticalRevisionEngine(arm="FullHegel", use_blanket=True)
    for obs in scale_w.observations[:8]:
        if len(tp.obligations) > 0:
            par = verify_per_candidate_blanket_parity(ep, tp, obs)
            assert par["equivalent"] is True
        ep.hegel_step(tp, obs)
