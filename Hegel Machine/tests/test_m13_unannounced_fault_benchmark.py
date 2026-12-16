"""Offline contract checks for unannounced M2a faults, matched arms and control streams."""
from dataclasses import fields
from itertools import product
import json
import math

import pytest

import run_m13_unannounced_fault_benchmark as bench


@pytest.fixture(scope="module")
def data():
    result = bench.run_benchmark()
    assert result["safety"] == {"llm_calls": 0, "budget_violations": 0}
    assert len(result["paired_streams"]) == 192
    return result


def test_unannounced_faults_expose_zero_notice_and_nonzero_detection_lag(data):
    assert [f.name for f in fields(bench.PublicRoundView)] == ["t", "cell", "schedule_remaining"]
    worlds = {spec.key: bench.World(spec) for spec in bench.streams()}
    assert len({w.fingerprint for w in worlds.values()}) == len(worlds) == 96
    for matching, horizon, sigma in product(range(6), (24, 48), (.06, .12)):
        clean = worlds[bench.Stream(matching, horizon, sigma, bench.CONTROL).key]
        assert clean.onset is clean.target is None
        assert set(clean.cells[:horizon // 2]) == set(clean.spec.design.observed)
        assert set(clean.cells[horizon // 2:]) == set(clean.spec.design.targets)
        for regime in bench.REGIMES:
            world = worlds[bench.Stream(matching, horizon, sigma, regime).key]
            assert horizon // 3 <= world.onset <= 2 * horizon // 3
            assert all(world.view(t) == clean.view(t) for t in range(horizon))
            for i, g in world.gains.items():
                assert world.gain(world.onset - 1, i) == g
                if i != world.target:
                    assert world.gain(horizon - 1, i) == g
                elif regime == "abrupt_cal_reversal":
                    assert world.gain(world.onset, i) == -g
                else:
                    for k in range(bench.DRIFT_ROUNDS):
                        expected = g - 2 * g * (k + 1) / bench.DRIFT_ROUNDS
                        assert world.gain(world.onset + k, i) == pytest.approx(expected)

    # Extra reads cannot perturb the physical reset, process shocks or other reference addresses.
    world = next(iter(worlds.values()))
    for t, cell in enumerate(world.cells):
        read, act = world.episode(t)
        other_read, other_act = world.episode(t)
        reference = world.reference(t, cell, 1)
        reference(0.)
        reference(1.)
        assert read(0) == other_read(0)
        read(1)
        assert act(t % 3) == other_act(t % 3)
        with pytest.raises(RuntimeError):
            act(0)

    for row in data["paired_streams"]:
        w = worlds[row["stream"]]
        assert row["world"] == w.fingerprint
        for a in row["arms"].values():
            lag = a["time_to_detect_fault"]
            if lag is not None:
                assert lag > 0 and w.onset + lag == a["repairs"][0]["boundary"]
            stop = w.onset + lag if lag else w.spec.T
            assert a["downstream_affected_before_detect"] == sum(
                w.affected(t, w.cells[t]) for t in range(stop))
    for group in data["primary"].values():
        for regime in bench.REGIMES:
            a = group["by_regime"][regime]["arms"]["G_11"]
            assert a["detection_rate"] > .75 and 0 < a["mean_detection_lag"] < 10


def test_online_detector_distinguishes_calibration_fault_from_policy_shift(data):
    for row in data["paired_streams"]:
        for arm, a in row["arms"].items():
            assert a["incorrect_repairs"] == 0
            for check in a["diagnostics"]:
                assert check["t"] - check["alarm_t"] in (0, 1)
                if check["decision"]:
                    assert check["decision"] == row["kind"] and row["target"] in check["cell"]
                    mean, v = check["old"]
                    fresh, variance = check["fresh"]
                    z = abs(mean - fresh) / math.sqrt(v + variance)
                    assert z == pytest.approx(check["slope_z"])
                    assert (z > bench.REFERENCE_Z) == (row["kind"] == "calibration")
            if arm != "G_11_full_wipe":
                assert all(tuple(key[:2]) == (row["kind"], row["target"])
                           for repair in a["repairs"] for key in repair["removed"])

    # Inspect real blanket eligibility and independent paid receipts on an example of each cause.
    for regime in bench.REGIMES:
        row = next(r for r in data["paired_streams"] if r["regime"] == regime
                   and r["arms"]["G_11"]["detections"])
        spec = bench.Stream(row["matching"], row["T"], row["sigma"], regime)
        agent = bench.execute(bench.World(spec), bench.Controller(spec.design, "G_11", "restricted"))
        graph = agent.graph
        assert graph.incremental and graph.blanket is not None
        for i, version in graph.epochs.items():
            node = graph.instrument_node(i, 1)
            assert graph.blanket.is_eligible(node, {node: True}) == (i != row["target"])
            assert (version > 1) == (i == row["target"])
        assert {f for f, flipped in agent.polarity.items() if flipped} == (
            {row["target"]} if row["kind"] == "policy" else set())
        assert all(obs.version == graph.epochs[i] for (i, _), obs in graph.live.items())
        events = {e.event_id: e for e in agent.meter.credit.events}
        for check in agent.diagnostics:
            receipts = [r for r in agent.meter.trials.independent_trials if r.trial_id == check["unit"]]
            assert len(receipts) == 2
            assert all(r.protocol_id == "reference" and events[r.receipt_id].c_probe == .03
                       for r in receipts)
            assert check["fresh"][0] == pytest.approx(
                receipts[1].raw_telemetry["reference"] - receipts[0].raw_telemetry["reference"])


def test_selective_quarantine_beats_no_quarantine_and_full_wipe(data):
    for group in data["primary"].values():
        arms = group["arms"]
        full, stale, wipe = (arms[k] for k in ("G_11", "G_11_no_quarantine", "G_11_full_wipe"))
        assert stale["alarms"] == stale["detections"] == stale["repair_cost"] == 0
        assert stale["mean_detection_lag"] is stale["post_repair_recovery_utility"] is None
        for key in ("downstream_affected_before_detect", "cumulative_stale_belief_regret"):
            assert 0 < full[key] == wipe[key] < stale[key]
        assert full["collateral_invalidation_rate"] == 0 < wipe["collateral_invalidation_rate"]
        assert 0 < full["repair_cost"] < wipe["repair_cost"]
        assert full["recovery_rounds"] == wipe["recovery_rounds"] > 0
        assert full["post_repair_recovery_utility"] > wipe["post_repair_recovery_utility"]
        for arm in ("G_11_no_quarantine", "G_11_full_wipe"):
            effect = group["paired"][arm]["G"]
            assert effect["t_ci95"][0] > 0 and effect["sign_p_two"] < .05


def test_unannounced_generous_parity_and_restricted_budget_dominance(data):
    scan = "F_01_scan_laplacian"
    for row in data["paired_streams"]:
        arms = row["arms"]
        assert set(arms) == set(bench.ARMS)
        for a in arms.values():
            assert a["G"] == a["U"] - a["C"]
            assert a["C"] == pytest.approx(.03 * a["N_read"] + .06 * a["syntheses"])
            assert a["repair_cost"] <= a["C"]
            if row["budget"] == "restricted":
                assert a["max_ops"] <= 9 + math.ceil(math.sqrt(row["T"]))
        if row["budget"] == "generous":
            for metric in ("U", "C", "G", "repairs", "time_to_detect_fault"):
                assert arms["G_11"][metric] == arms[scan][metric]
    generous = data["primary"]["generous"]
    assert generous["paired"][scan]["G"]["ties"] == 72
    for k in ("verification_ops", "matrix_rebuilds"):
        assert generous["arms"]["G_11"][k] < generous["arms"][scan][k]
    restricted = data["primary"]["restricted"]
    assert restricted["arms"]["G_11"]["fail_closed"] == 0 < restricted["arms"][scan]["fail_closed"]
    for arm in ("F_01_bundle", "F_01_scan", scan):
        effects = restricted["paired"][arm]
        assert effects["G"]["bootstrap_ci95"][0] > 0 and effects["C"]["mean"] < 0
        for k, effect in effects.items():
            deltas = [(r["arms"]["G_11"][k] - r["arms"][arm][k]) / r["T"]
                      for r in data["paired_streams"]
                      if r["budget"] == "restricted" and r["regime"] != bench.CONTROL]
            assert effect["mean"] == pytest.approx(math.fsum(deltas) / 72)
            assert effect["wins"] + effect["ties"] + effect["losses"] == 72

    # A paid repair can exhaust the last check after action. Admit it on the next budget.
    spec = bench.Stream(2, 24, .06, "abrupt_cal_reversal")
    world = bench.World(spec)
    agent = bench.execute(world, bench.Controller(spec.design, "F_01_scan", "restricted"))
    assert agent.work["deferred_installs"] == 1 and agent.pending_install is None
    unit = agent.diagnostics[0]["unit"]
    assert sum(unit in obs.measurement_unit_ids for obs in agent.graph._archive) == 1
    assert sum(r.trial_id == unit for r in agent.meter.trials.receipts) == 2
    for cell, step in zip(world.cells, agent.log, strict=True):
        if step["failed"]:
            assert step["ops"] == agent.cap
            assert not step["raw"] or (step["edge"] == cell and step["reads"] >= 3)


def test_unannounced_benchmark_determinism_and_low_false_alarm_rate(data):
    payload = bench.serialize(data)
    assert payload == bench.serialize(json.loads(payload))
    for budget, controls in data["controls"].items():
        assert controls["streams"] == 24 and controls["opportunities"] == 864
        assert data["primary"][budget]["streams"] == 72
        for a in controls["arms"].values():
            assert a["false_alarm_rate"] == a["alarms"] / 864 < .05
            assert a["false_alarms_per_stream"] == a["alarms"] / 24
            assert a["repairs"] == 0
            assert a["unnecessary_repair_cost"] == pytest.approx(.06 * a["diagnostic_pairs"])
        spec = bench.Stream(1, 24, .06, "gradual_cal_drift")
        original = next(r for r in data["paired_streams"] if r["stream"] == spec.key
                        and r["budget"] == budget)
        assert bench.serialize(bench.run_stream(spec, budget)) == bench.serialize(original)
