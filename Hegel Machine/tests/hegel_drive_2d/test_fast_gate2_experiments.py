"""End-to-end contracts for the Layer 1 controlled experiment."""

import json
from importlib.util import find_spec
from math import inf, isfinite

import pytest

from hegel_drive_2d.adapters.scene import PUBLIC_FIELDS, Scene
from hegel_drive_2d.arena.rollout import step
from hegel_drive_2d.arena.world import RuleDeviation, public_scene
from hegel_drive_2d.experiments.arms import (
    SHIELD, Arm, VerticalOnlyM10Arm, rescore, simulate, verify_prefix,
)
from hegel_drive_2d.experiments.phase import FACETS, LINES
from hegel_drive_2d.experiments.scenarios import CHARTS, SPLITS, bottleneck, classify_visibility, make_bank
from hegel_drive_2d.experiments.stats import Outcome, behavior_metrics, clopper_pearson_upper, evaluate
from hegel_drive_2d.experiments.suite import ARM_TYPES, BASE, FULL, GENERIC
from hegel_drive_2d.predicate_dsl import DrivingPredicate
from run_fast_gate2_layer1 import main


def _load(path):
    def reject(value):
        raise ValueError(f"Nonfinite JSON value {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    outputs = []
    for workers in (1, 2):
        path = tmp_path_factory.mktemp(f"smoke{workers}")
        main(["--mode", "smoke", "--workers", str(workers), "--out-dir", str(path)])
        summary = _load(path / "fast_gate2_summary.json")
        assert set(summary["regimes"]) == {"A1", "A2"}
        assert "Kill-2 verdict" in (path / "fast_gate2_report.md").read_text()
        grids = {}
        for regime, row in summary["regimes"].items():
            files = row["phase_diagrams"]
            grids[regime] = _load(path / files["grid"])
            if find_spec("matplotlib"):
                assert (path / files["png"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        outputs.append((summary, grids))
    assert outputs[0] == outputs[1]
    return outputs[0]


def test_paired_prefixes_and_hidden_tracks():
    banks = {split: make_bank(split, 42, 1) for split in SPLITS}
    assert banks["discovery"] == make_bank("discovery", 42, 1)
    ids = [c.root.world_id for bank in banks.values() for c in bank]
    assert len(ids) == len(set(ids))
    cases = {(c.root.mechanism, c.variant): c.root for c in banks["heldout_eval"]}
    for m in CHARTS:
        first, second = cases[m, "Positive"], cases[m, "Hard Negative"]
        s, t = [public_scene(step(root, 0.)) for root in (first, second)]
        assert bottleneck(s) == bottleneck(t)
        if m == "lateral_cut_in":
            assert s == t and isfinite(s.merge_gap)
            assert public_scene(first).lateral_clearance > s.lateral_clearance
            assert public_scene(second).lateral_clearance == s.lateral_clearance
        if m.startswith("occluded"):
            hidden, empty = cases[m, "Ambiguous"], cases[m, "Empty"]
            for _ in range(2):
                scene = public_scene(hidden)
                assert scene == public_scene(empty)
                view = scene.public_view()
                assert view.keys() <= PUBLIC_FIELDS
                assert (scene.cross_visible, scene.cross_gap, scene.cross_lateral,
                        scene.cross_speed) == (0., inf, inf, 0.)
                assert scene.occluder_gap < scene.conflict_zone_gap < inf
                hidden, empty = step(hidden, 0.), step(empty, 0.)
    crossing = cases["occluded_crossing", "Positive"]
    assert classify_visibility(crossing) == "VISIBILITY-LIMITED"
    assert crossing.delta_rule == RuleDeviation()
    assert Scene.from_raw({"speed": 5., "cross_gap": 1., "cross_speed": 3.}) == Scene(5.)


def test_prefix_verified_discovery_and_real_runtime_expansion():
    samples = [[rescore(c.root, "A2") for c in make_bank(split, 42, 1)]
               for split in ("discovery", "verification")]
    arm = VerticalOnlyM10Arm("A2")
    predicates = arm.discover(*samples)
    assert predicates and all(isinstance(p, DrivingPredicate) for p in predicates)
    for sample in samples[1]:
        root = sample.reference.run.states[0]
        trial = simulate(root, arm)
        assert verify_prefix(arm, predicates, trial)
        assert all(not d.authorized or SHIELD.allows(d.action, scene)
                   for d, scene in zip(trial.decisions, trial.scenes))
    root = samples[0][0].reference.run.states[0]
    assert simulate(root, Arm("A2", choice="short")).decisions[1].reason == "EXPAND"
    with pytest.raises(ValueError, match="shared library"):
        simulate(root, Arm("A1", choice="short"))


@pytest.mark.parametrize("regime", ["A1", "A2"])
def test_matched_experiments(smoke, regime):
    summary, grids = smoke
    r = summary["regimes"][regime]
    assert set(r["E4"]["arms"]) == {cls.name for cls in ARM_TYPES}
    e2, e3, e4 = r["E2"], r["E3"], r["E4"]
    for name, probes in r["discovery"].items():
        assert probes and e2["prefix_checks"][name] == e4["arms"][name]["n"]
        assert all(p["prefix_invariant"] and p["prefix_checks"] and p["separated"] > 0
                   and p["cell_information_gain"] > 0 for p in probes)
    assert e4["transplanted"] == [p["name"] for p in r["discovery"][FULL]]
    assert all(p["aliased"] and p["disjoint"] and p["separated_by"] for p in e2["recoverable"])
    assert e2["hidden_twins"]["comparisons"] > 0 and e2["hidden_twins"]["divergences"] == 0
    assert min(e2["unrecoverable"]["error_rate"].values()) >= .5 - 1e-12
    assert all(a == b for pair in e2["unrecoverable"]["pairs"] for a, b in pair["actions"].values())
    negatives = e2["slices"]["harmless_occluder"]
    assert negatives[GENERIC]["progress_loss"] > negatives[FULL]["progress_loss"]
    assert e2["slices"]["visibility_limited"][BASE]["collision"] > 0
    for bridge in r["bridges"].values():
        assert 0 < bridge["paired_queries"] <= bridge["query_budget"]
        assert bridge["registered"] == len(bridge["authorized"]) > 0
        assert bridge["witnesses"] >= bridge["registered"]
        assert bridge["amortization"]["pairs"] > 0
        for proposal in bridge["proposals"]:
            if proposal["released"]:
                assert all(proposal["anchors"].values()) and not proposal["veto"]
                assert proposal["reason"] == "PASS_WITHIN_DECLARED_SCOPE"
                assert proposal["cells"] == 5 * proposal["roots"]
    a, b, c, d = (e3["J"][name] for name in LINES)
    assert e3["I_VH"] == pytest.approx(d - b - c + a)
    assert e3["attribution"]["U"]["interaction"] == pytest.approx(e3["I_VH"])
    assert e3["J_11_best"] == (d > max(a, b, c))
    assert set(e3["charts"]) == set(CHARTS)
    assert e3["coupling"]["hard_brake_vetoes"] > 0 and e3["coupling"]["censored"] > 0
    assert any(t["N_triggered"] > 0 for t in e3["B2_H"].values())
    assert all(t["N_eligible"] >= t["N_triggered"] for t in e3["B2_H"].values())
    assert all(e4["dense_strata"][k] for k in ("avoidable", "near_miss", "nominal"))
    assert len({s["J"] for s in e4["arms"].values()}) > 3
    for arm in e4["arms"].values():
        assert 0 <= arm["R_coop"] <= arm["R_dep"] <= 1
        assert 0 <= arm["R_robust_safe"] <= arm["clear"]
    assert r["E7"]["sequence"] == ["A", "B", "C", "A'"]
    assert set(r["E7"]["stages"]) == {"A", "B", "C"}
    for revisit in r["E7"]["revisit"].values():
        assert revisit["delta_J"] == pytest.approx(revisit["after"]["J"] - revisit["before"]["J"])
    for stats in r["non_degradation"].values():
        assert {"L1", "L2", "L3", "L4", "L5"} <= stats.keys()
        for anchor in ("pi_previous", "pi_0"):
            assert len(stats["L2"][anchor]["UCB_95"]) == 5
            assert len(stats["L4"][anchor]["CVaR_0.95"]) == 3
            counts = stats["L5"][anchor]
            assert sum(counts[k] for k in ("Win", "Tie", "Loss", "Trade-off")) == stats["n"]
    for chart in grids[regime]["charts"].values():
        assert len(chart["x"]) > 1 and set(chart["facets"]) == set(FACETS)
        for arm in LINES:
            joint = chart["facets"]["Joint Robust"][arm]
            rows = [chart["facets"][key][arm]["safe"] for key in FACETS[:-1]]
            assert joint["safe"] == list(map(all, zip(*rows, chart["B0-Log"][arm]["safe"])))
            assert joint["SafeVol_physical"] == pytest.approx(sum(joint["safe"]) / len(chart["x"]))
            assert joint["SafeVol_ref"] == pytest.approx(
                sum(mass for mass, safe in zip(chart["reference_mass"], joint["safe"]) if safe))


def test_fault_diagnosis_completion_and_kill_decision(smoke):
    summary, _ = smoke
    for row in summary["regimes"].values():
        faults, completion = row["E5a"], row["E5b"]
        assert faults["clean_released"] and len(faults["faults"]) == 7
        assert faults["false_release_rate"] == 0 and faults["attribution_accuracy"] == 1
        assert all(k == v["attribution"] for k, v in faults["faults"].items())
        assert len(completion["regimes"]) == 9
        assert set(completion["modes"]) == {f"M{i}" for i in range(5)}
        assert completion["modes"]["M4"]["SUSPENDED_PRIOR_SENSITIVE"] > 0
        assert completion["regimes"]["horizon_censored"]["M0"]["releases"] == 0
        assert completion["fallback"] == (not all(completion["checks"].values()))
        for stats in completion["modes"].values():
            assert all(0 <= stats[k] <= 1 for k in ("R_cover", "R_effect_cover", "R_FA_release"))
        verdict = row["kill_2"]
        assert verdict["passed"] == all(verdict["checks"].values())
        assert set(verdict["failed"]) == {k for k, v in verdict["checks"].items() if not v}
    assert summary["kill_2"]["passed"] == all(r["kill_2"]["passed"] for r in summary["regimes"].values())


def test_paired_harm_direction_tail_and_exact_upper_bound():
    clear = Outcome("CLEAR", 0., 0., 2., 0., False)
    fail = Outcome("COLLISION", .5, 6., 0., .5, True, ((("ego", "rear"), 5.),))
    base = {"a": clear, "b": fail}
    current = {"a": fail, "b": clear}
    result = evaluate(current, base, current, sentinel=current, sentinel_base=base,
                      sentinel_previous=current)
    assert not result["L1"]["zero_new_severe_violations"]
    joint = result["L3"]["pi_0"]
    assert joint["R_rescue"] == joint["R_harm"] == .5 and joint["net_delta_R"] == 0.
    assert result["L4"]["current"]["CVaR_0.95"]["min_margin"] == 0.
    assert result["L5"]["pi_previous"]["p_U"] == pytest.approx(1 - .05**.5)
    assert clopper_pearson_upper(1, 2) == pytest.approx(.95**.5)
    rows = {"a": dict(C1=fail, C2=fail, C3=clear, C4=clear, C5=clear),
            "b": dict(C1=clear, C2=clear, C3=fail, C4=fail, C5=clear)}
    assert behavior_metrics(rows) == dict(n=2, R_dep=1., R_coop=.5, R_robust_safe=0.)
