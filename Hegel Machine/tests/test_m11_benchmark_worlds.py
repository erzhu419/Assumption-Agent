"""Zero-leakage, determinism, active-oracle, and end-to-end tests for M11 benchmark worlds."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest

from hegel_machine.cognition.m11_benchmark_worlds import (
    HiddenWorldEpisode,
    assert_world_zero_leakage,
    build_blanket_scaling_world,
    build_canonical_dialectical_world,
    build_blind_multiworld_suite,
    evaluate_theory_on_world,
)
from hegel_machine.cognition.m11_contracts import (
    FORBIDDEN_OBSERVATION_KEYS,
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


def test_zero_leakage_across_canonical_blind_and_scaling_suites() -> None:
    """Verify NO WorldObservation leaks forbidden keys, formulas, family names, or stage hints."""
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
    scaling = build_blanket_scaling_world(n_domains=10, obligations_per_domain=6, seed=7)

    all_worlds: list[HiddenWorldEpisode] = [canonical, *blind_worlds, scaling]
    banned_tokens = set(FORBIDDEN_OBSERVATION_KEYS) | {
        "poly_transition",
        "dimensionless_product",
        "rational_saturation",
        "coupled_quad_interaction",
        "Specialize",
        "Generalize",
        "Reground",
        "Unify",
        "Collapse",
        "**2",
    }

    for world in all_worlds:
        assert_world_zero_leakage(world)
        for obs in world.observations:
            assert obs.observable_context == {}
            blob = json.dumps(obs.to_dict(), sort_keys=True)
            for tok in banned_tokens:
                assert tok not in blob, f"Leaked banned token {tok!r} in {obs.evidence_id}"


def test_determinism_and_blind_suite_diversity() -> None:
    """Identical seeds produce bit-exact observation digests; blind worlds cover 12-18 steps & all probe kinds."""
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

    suite_a = build_blind_multiworld_suite(n_worlds=12, base_seed=2026)
    suite_b = build_blind_multiworld_suite(n_worlds=12, base_seed=2026)
    assert len(suite_a) == 12

    seen_families: set[str] = set()
    seen_primary_features: set[tuple[str, ...]] = set()
    required_probe_kinds = {"transition_ood", "interventional_ood", "limiting_case", "cross_domain_transfer"}

    for wa, wb in zip(suite_a, suite_b):
        assert 12 <= len(wa.observations) <= 18
        assert [o.observation_digest() for o in wa.observations] == [
            o.observation_digest() for o in wb.observations
        ]
        seen_families.add(wa.oracle_audit_metadata["law_family"])
        seen_primary_features.add(wa.observations[0].feature_names)
        probe_kinds = {p.probe_kind for p in wa.heldout_probes}
        assert required_probe_kinds.issubset(probe_kinds)

    assert seen_families == {
        "poly_transition",
        "dimensionless_product",
        "rational_saturation",
        "coupled_quad_interaction",
    }
    # Randomized feature pools prevent hardcoded variable names
    assert len(seen_primary_features) >= 6

    scale_a = build_blanket_scaling_world(n_domains=10, obligations_per_domain=6, seed=7)
    scale_b = build_blanket_scaling_world(n_domains=10, obligations_per_domain=6, seed=7)
    assert len(scale_a.observations) == 64  # 60 historical + 4 targeted local/coupled contradictions
    assert [o.observation_digest() for o in scale_a.observations] == [
        o.observation_digest() for o in scale_b.observations
    ]


def test_active_query_oracle_arbitrary_points_and_do_intervention() -> None:
    """Verify `active_query_oracle` evaluates unseen points reproducibly and honors `do(X)` graph surgery."""
    world = build_canonical_dialectical_world(seed=42)

    # 1. Domain 1 unseen mid-transition velocity v=1.5 -> 1.80*1.5 + 0.85*2.25 = 4.6125
    q_d1 = [(1.5, 0.2), (3.0, -0.3)]
    y_d1_first = world.active_query_oracle("domain_1", ("v", "s"), q_d1, False, None)
    y_d1_second = world.active_query_oracle("domain_1", ("v", "s"), q_d1, False, None)
    assert y_d1_first == y_d1_second
    assert abs(y_d1_first[0] - (1.80 * 1.5 + 0.85 * 2.25)) < 0.08
    assert abs(y_d1_first[1] - (1.80 * 3.0 + 0.85 * 9.0)) < 0.08

    # 2. Domain 2 off-manifold query (x=4.5, z=1.0):
    #    - Under do(x=4.5) (`is_interventional=True, intervened_var="x"`), Z -> X is severed, so E[Y] = 2.20 * 1.0 = 2.20!
    #    - Under observational sampling (`is_interventional=False`), sharp proxy X = 0.9*Z implies Z ~ 5.0, so E[Y] ~ 10.3+!
    off_manifold = [(4.5, 1.0), (0.5, 3.2)]
    y_int = world.active_query_oracle("domain_2", ("x", "z"), off_manifold, True, "x")
    y_obs = world.active_query_oracle("domain_2", ("x", "z"), off_manifold, False, None)

    assert abs(y_int[0] - 2.20 * 1.0) < 0.08
    assert abs(y_int[1] - 2.20 * 3.2) < 0.08
    assert abs(y_obs[0] - y_int[0]) > 5.0  # stark causal vs observational divergence off-manifold!

    # Also verify blind worlds' active_query_oracle respects is_interventional=True on Domain B
    blind_w0 = build_blind_multiworld_suite(n_worlds=2, base_seed=2026)[0]
    int_obs = next(o for o in blind_w0.observations if o.is_interventional)
    test_row = [tuple(float(v) for v in int_obs.x_rows[0])]
    res_int = blind_w0.active_query_oracle(
        int_obs.domain, int_obs.feature_names, test_row, True, int_obs.intervened_var
    )
    assert len(res_int) == 1 and np.isfinite(res_int[0])


def test_offline_evaluator_six_metrics_contract() -> None:
    """Verify `evaluate_theory_on_world` computes all 6 Section 10 metrics cleanly via duck-typing."""
    world = build_canonical_dialectical_world(seed=42)

    class _OracleMockTheory:
        def __init__(self) -> None:
            self.nodes = {
                "n_d1": TheoryNode(node_id="n_d1", domain="domain_1", layer_role="abstract_principle", claim="drag", basis_terms=["v", "v**2"], weights=[1.8, 0.85]),
                "n_d2": TheoryNode(node_id="n_d2", domain="domain_2", layer_role="mid_mechanism", claim="causal", basis_terms=["z"], weights=[2.2]),
                "n_d2_old": TheoryNode(node_id="n_d2_old", domain="domain_2", layer_role="scoped_branch", claim="obs", basis_terms=["x"], weights=[2.44], epistemic_status="limiting_case", limiting_case_of="n_d2"),
            }
            self.obligations = {}
            self.certificates = []

        def predict_rows(self, domain, feature_names, x_rows, is_interventional=False, intervened_var=None):
            preds = []
            for row in x_rows:
                f = {k: float(row[i]) for i, k in enumerate(feature_names)}
                if domain == "domain_1":
                    preds.append(1.80 * f["v"] + 0.85 * (f["v"] ** 2))
                elif domain == "domain_2":
                    preds.append(2.20 * f["z"])
                else:
                    preds.append(1.40 * f["q"] + 0.65 * (f["q"] ** 2))
            return np.asarray(preds, dtype=float), ["n_d1"], {"n_d1": 1}

    reports = [
        M11StepReport(
            step_index=obs.step_index,
            evidence_id=obs.evidence_id,
            domain=obs.domain,
            initial_rmse=0.5,
            final_rmse=0.02,
            chosen_action="Generalize",
            candidate_scores={"Generalize": 0.05},
            blanket_reverified_count=2,
            blanket_reused_cert_count=max(obs.step_index - 2, 0),
            total_obligations=obs.step_index + 1,
            active_node_count=2,
            total_mdl_bits=12.0,
            historical_retention_rate=1.0,
            contradiction_resolved=True,
            elapsed_ms=1.5,
        )
        for obs in world.observations
    ]

    metrics = evaluate_theory_on_world(_OracleMockTheory(), world, reports)
    assert metrics["historical_explanation_retention"] == 1.0
    assert metrics["contradiction_resolution_rate"] == 1.0
    assert metrics["novel_prediction_accuracy"]["pass_rate"] == 1.0
    assert metrics["limiting_case_recovery"]["pass_rate"] == 1.0
    assert metrics["theory_compression"]["final_active_nodes"] == 2
    assert metrics["revision_cost"]["blanket_speedup_ratio"] > 1.0


def test_end_to_end_canonical_5arm_and_blanket_parity() -> None:
    """End-to-end smoke test verifying FullHegel beats GrowingTree & WormholeDAG + 100% blanket parity."""
    from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    world = build_canonical_dialectical_world(seed=42)
    arm_metrics = {}
    for arm in ("GrowingTree", "WormholeDAG", "FullHegel"):
        theory = GlobalTheoryState()
        engine = DialecticalRevisionEngine(
            arm=arm,
            use_blanket=True,
            active_query_oracle=world.active_query_oracle,
        )
        reports = [engine.hegel_step(theory, obs) for obs in world.observations]
        arm_metrics[arm] = evaluate_theory_on_world(theory, world, reports)

    full_m = arm_metrics["FullHegel"]
    tree_m = arm_metrics["GrowingTree"]
    dag_m = arm_metrics["WormholeDAG"]

    assert full_m["historical_explanation_retention"] >= 0.99
    assert full_m["novel_prediction_accuracy"]["pass_rate"] > tree_m["novel_prediction_accuracy"]["pass_rate"]
    assert full_m["novel_prediction_accuracy"]["pass_rate"] > dag_m["novel_prediction_accuracy"]["pass_rate"]
    assert full_m["novel_prediction_accuracy"]["mean_rmse"] < tree_m["novel_prediction_accuracy"]["mean_rmse"]
    assert full_m["novel_prediction_accuracy"]["mean_rmse"] < dag_m["novel_prediction_accuracy"]["mean_rmse"]
    assert full_m["limiting_case_recovery"]["pass_rate"] >= dag_m["limiting_case_recovery"]["pass_rate"]
    assert full_m["theory_compression"]["final_total_mdl_bits"] <= tree_m["theory_compression"]["final_total_mdl_bits"]

    # Blanket vs Full-Reverification parity on scaling world
    scale_world = build_blanket_scaling_world(n_domains=6, obligations_per_domain=5, seed=7)
    theory_blanket = GlobalTheoryState()
    engine_blanket = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=True,
        active_query_oracle=scale_world.active_query_oracle,
    )
    reports_blanket = [engine_blanket.hegel_step(theory_blanket, obs) for obs in scale_world.observations]
    eval_blanket = evaluate_theory_on_world(theory_blanket, scale_world, reports_blanket)

    theory_full = GlobalTheoryState()
    engine_full = DialecticalRevisionEngine(
        arm="FullHegel",
        use_blanket=False,
        active_query_oracle=scale_world.active_query_oracle,
    )
    reports_full = [engine_full.hegel_step(theory_full, obs) for obs in scale_world.observations]
    eval_full = evaluate_theory_on_world(theory_full, scale_world, reports_full)

    assert [r.chosen_action for r in reports_blanket] == [r.chosen_action for r in reports_full]
    assert eval_blanket["historical_explanation_retention"] == eval_full["historical_explanation_retention"]
    assert (
        eval_blanket["revision_cost"]["total_reverified_obligations"]
        < eval_full["revision_cost"]["total_reverified_obligations"]
    )
