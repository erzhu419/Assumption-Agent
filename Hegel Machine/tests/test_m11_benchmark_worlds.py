"""Zero-leakage, determinism, OOT, active-oracle, evaluator, and 5-arm E2E tests for M11 benchmarks."""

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
    """Verify NO WorldObservation leaks forbidden keys, formulas, or `noise_std_hint`, and saturation rates != 1.0."""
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
    scaling_worlds = [
        build_blanket_scaling_world(n_domains=n, obligations_per_domain=4, seed=7)
        for n in (2, 3, 4, 8, 12)
    ]

    all_worlds: list[HiddenWorldEpisode] = [canonical, *blind_worlds, *oot_worlds, *scaling_worlds]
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

    # Check continuous non-1.0 saturation rates across all rational_saturation blind worlds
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


def test_determinism_oot_and_scaling_role_disjointness() -> None:
    """Identical seeds produce bit-exact digests; OOT & n in [2,3,4,8,12] scaling build cleanly without collisions."""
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
        assert required_probe_kinds.issubset({p.probe_kind for p in wa.heldout_probes})

    assert seen_families == {
        "poly_transition",
        "dimensionless_product",
        "rational_saturation",
        "coupled_quad_interaction",
    }
    assert len(seen_primary_features) >= 6

    # Out-of-Template (OOT) N=4 suite determinism & structure
    oot_a = build_out_of_template_suite(n_worlds=4, base_seed=3026)
    oot_b = build_out_of_template_suite(n_worlds=4, base_seed=3026)
    assert len(oot_a) == 4
    assert {w.oracle_audit_metadata["law_family"] for w in oot_a} == {
        "damped_oscillator_drift",
        "saturating_exponential_drift",
    }
    for oa, ob in zip(oot_a, oot_b):
        assert len(oa.observations) == 12
        assert [o.observation_digest() for o in oa.observations] == [
            o.observation_digest() for o in ob.observations
        ]
        assert required_probe_kinds.issubset({p.probe_kind for p in oa.heldout_probes})

    # Blanket scaling worlds across n in [2, 3, 4, 8, 10, 12] (regression-testing n=2 overlap & n=3 KeyError('beta'))
    for n_dom in (2, 3, 4, 8, 10, 12):
        sw_1 = build_blanket_scaling_world(n_domains=n_dom, obligations_per_domain=5, seed=7)
        sw_2 = build_blanket_scaling_world(n_domains=n_dom, obligations_per_domain=5, seed=7)
        assert [o.observation_digest() for o in sw_1.observations] == [
            o.observation_digest() for o in sw_2.observations
        ]
        # Query every domain's active_query_oracle to guarantee zero missing spec keys
        for obs in sw_1.observations:
            sample_q = [tuple(float(v) for v in obs.x_rows[0])]
            res = sw_1.active_query_oracle(
                obs.domain, obs.feature_names, sample_q, obs.is_interventional, obs.intervened_var
            )
            assert len(res) == 1 and np.isfinite(res[0])


def test_active_query_oracle_arbitrary_points_and_do_intervention() -> None:
    """Verify `active_query_oracle` evaluates unseen points reproducibly and honors `do(X)` graph surgery."""
    world = build_canonical_dialectical_world(seed=42)

    q_d1 = [(1.5, 0.2), (3.0, -0.3)]
    y_d1_first = world.active_query_oracle("domain_1", ("v", "s"), q_d1, False, None)
    y_d1_second = world.active_query_oracle("domain_1", ("v", "s"), q_d1, False, None)
    assert y_d1_first == y_d1_second
    assert abs(y_d1_first[0] - (1.80 * 1.5 + 0.85 * 2.25)) < 0.08
    assert abs(y_d1_first[1] - (1.80 * 3.0 + 0.85 * 9.0)) < 0.08

    off_manifold = [(4.5, 1.0), (0.5, 3.2)]
    y_int = world.active_query_oracle("domain_2", ("x", "z"), off_manifold, True, "x")
    y_obs = world.active_query_oracle("domain_2", ("x", "z"), off_manifold, False, None)

    assert abs(y_int[0] - 2.20 * 1.0) < 0.08
    assert abs(y_int[1] - 2.20 * 3.2) < 0.08
    assert abs(y_obs[0] - y_int[0]) > 5.0


def test_offline_evaluator_active_after_step_and_per_probe_cert_binding() -> None:
    """Verify `evaluate_theory_on_world` honors `active_after_step` and computes per-probe certificate coverage."""
    world = build_canonical_dialectical_world(seed=42)

    class _PartialCertMockTheory:
        def __init__(self) -> None:
            self.nodes = {
                "n_d1": TheoryNode(
                    node_id="n_d1",
                    domain="domain_1",
                    layer_role="abstract_principle",
                    claim="drag",
                    basis_terms=["v", "v**2"],
                    weights=[1.8, 0.85],
                ),
                "n_d1_low": TheoryNode(
                    node_id="n_d1_low",
                    domain="domain_1",
                    layer_role="scoped_branch",
                    claim="low_v",
                    basis_terms=["v"],
                    weights=[2.0],
                    epistemic_status="limiting_case",
                    limiting_case_of="n_d1",
                ),
                "n_d2": TheoryNode(
                    node_id="n_d2",
                    domain="domain_2",
                    layer_role="mid_mechanism",
                    claim="causal",
                    basis_terms=["z"],
                    weights=[2.2],
                ),
                "n_d3": TheoryNode(
                    node_id="n_d3",
                    domain="domain_3",
                    layer_role="mid_mechanism",
                    claim="d3",
                    basis_terms=["q", "q**2"],
                    weights=[1.4, 0.65],
                ),
            }
            self.obligations = {}
            # Certificate ONLY for domain_1 (NOT domain_2!) -> coverage must be 2/3, NOT 1.0!
            self.certificates = [
                ConservativeExtensionCert(
                    certificate_id="cert_d1",
                    action="Generalize",
                    candidate_node_id="n_d1",
                    parent_node_ids=["n_d1_low"],
                    old_success_preservation=1.0,
                    residual_explanation_gain=0.9,
                    limiting_case_reduction_fidelity=0.98,
                    mdl_compression_delta=-2.0,
                    novel_prediction_readiness=0.9,
                    max_historical_regression=0.0,
                    relation_types=["GENERALIZES", "REDUCES_TO_UNDER_SCOPE", "PRESERVES_SUCCESS_CASES"],
                    approved=True,
                )
            ]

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
            path_node = {"domain_1": "n_d1", "domain_2": "n_d2", "domain_3": "n_d3"}[domain]
            return np.asarray(preds, dtype=float), [path_node], {path_node: 1}

    full_reports = [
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
            active_node_count=3,
            total_mdl_bits=16.5,
            historical_retention_rate=1.0,
            contradiction_resolved=True,
            elapsed_ms=1.5,
        )
        for obs in world.observations
    ]

    # 1. Partial prefix up to step 3 (`active_after_step` >= 4 probes must be skipped!)
    prefix_metrics = evaluate_theory_on_world(_PartialCertMockTheory(), world, full_reports[:4])
    assert prefix_metrics["n_steps"] == 4
    assert len(prefix_metrics["skipped_inactive_probes"]) == len(world.heldout_probes)
    assert prefix_metrics["novel_prediction_accuracy"]["n_probes"] == 0

    # 2. Full episode -> 2/3 limiting probes bound to `domain_1` cert, `domain_2` limiting probe unbound!
    metrics = evaluate_theory_on_world(_PartialCertMockTheory(), world, full_reports)
    assert metrics["historical_explanation_retention"] == 1.0
    assert metrics["contradiction_resolution_rate"] == 1.0
    assert metrics["novel_prediction_accuracy"]["pass_rate"] == 1.0
    assert metrics["limiting_case_recovery"]["pass_rate"] == 1.0
    assert abs(metrics["limiting_case_recovery"]["certificate_coverage"] - (2.0 / 3.0)) < 1e-5
    assert "heuristic_mdl_bits" in metrics["theory_compression"]
    assert "mean_rmse_capped_50" in metrics["novel_prediction_accuracy"]


def test_end_to_end_canonical_5arm_and_blanket_parity() -> None:
    """End-to-end verification across ALL 5 ablation arms + n=3 and n=6 coupled blanket scaling."""
    from hegel_machine.cognition.m11_dialectical_engine import DialecticalRevisionEngine
    from hegel_machine.cognition.m11_theory_state import GlobalTheoryState

    world = build_canonical_dialectical_world(seed=42)
    arm_metrics = {}
    for arm in M11_ABLATION_ARMS:
        theory = GlobalTheoryState()
        engine = DialecticalRevisionEngine(
            arm=arm,
            use_blanket=True,
            active_query_oracle=world.active_query_oracle,
        )
        step_theories = {}
        reports = []
        for obs in world.observations:
            reports.append(engine.hegel_step(theory, obs))
            step_theories[obs.step_index] = theory.clone()
        arm_metrics[arm] = evaluate_theory_on_world(theory, world, reports, step_theories=step_theories)

    assert set(arm_metrics.keys()) == set(M11_ABLATION_ARMS)
    full_m = arm_metrics["FullHegel"]
    tree_m = arm_metrics["GrowingTree"]
    dag_m = arm_metrics["WormholeDAG"]
    flat_m = arm_metrics["FlatArchive"]
    fixed_m = arm_metrics["FixedGraph"]

    assert full_m["historical_explanation_retention"] >= 0.99
    assert full_m["novel_prediction_accuracy"]["pass_rate"] > tree_m["novel_prediction_accuracy"]["pass_rate"]
    assert full_m["novel_prediction_accuracy"]["pass_rate"] > dag_m["novel_prediction_accuracy"]["pass_rate"]
    assert full_m["novel_prediction_accuracy"]["pass_rate"] > fixed_m["novel_prediction_accuracy"]["pass_rate"]
    assert full_m["novel_prediction_accuracy"]["pass_rate"] > flat_m["novel_prediction_accuracy"]["pass_rate"]
    assert full_m["theory_compression"]["heuristic_mdl_bits"] < flat_m["theory_compression"]["heuristic_mdl_bits"]
    assert full_m["theory_compression"]["heuristic_mdl_bits"] <= tree_m["theory_compression"]["heuristic_mdl_bits"]

    # Blanket vs Full-Reverification parity on BOTH n=3 (KeyError('beta') regression!) and n=6
    for n_dom in (3, 6):
        scale_world = build_blanket_scaling_world(n_domains=n_dom, obligations_per_domain=5, seed=7 + n_dom)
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
        # Shared-ancestor challenge step must re-verify coupled obligations across BOTH scale_dom_00 & scale_dom_01!
        shared_step = scale_world.oracle_audit_metadata["shared_ancestor_challenge_step"]
        assert reports_blanket[shared_step].blanket_reverified_count >= 2 * 5
