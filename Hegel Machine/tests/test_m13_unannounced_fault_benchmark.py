"""Offline contracts for coupled M2c worlds, public decisions and private scoring."""
from collections import Counter
from dataclasses import fields, replace
import inspect
import json
import math

import numpy as np
import pytest
from scipy.stats import binom, t as student

import run_m13_unannounced_fault_benchmark as bench


@pytest.fixture(scope="module")
def data():
    result = bench.run_benchmark()
    assert result["safety"] == {"llm_calls": 0, "budget_violations": 0, "lost_receipts": 0}
    return result


def run(spec, arm=bench.M4, budget="restricted", cap="default"):
    agent = bench.Controller(spec.design, arm, budget)
    if cap != "default":
        agent.cap = cap
    return bench.execute(bench.World(spec), agent)


def test_public_view_and_three_way_coupling():
    assert [f.name for f in fields(bench.PublicRoundView)] == ["t", "cell", "schedule_remaining"]
    assert len(bench.streams()) == 72
    for spec in bench.streams():
        assert spec.root_key == f"unannounced/{spec.matching}/{spec.T}/{spec.sigma}"
        clean, hidden, announced = worlds = [
            bench.World(replace(spec, variant=v)) for v in bench.FORKS]
        for key in ("cells", "gains", "install", "onset", "target", "physics_seeds",
                    "channel_seeds", "reference_seeds", "fingerprint"):
            assert getattr(clean, key) == getattr(hidden, key) == getattr(announced, key)
        assert spec.T // 3 <= hidden.onset <= 2 * spec.T // 3
        assert set(hidden.cells[:spec.T // 2]) == set(spec.design.observed)
        assert set(hidden.cells[spec.T // 2:]) == set(spec.design.targets)
        for t, cell in enumerate(hidden.cells):
            assert clean.view(t) == hidden.view(t) == announced.view(t)
            assert clean.notice(t) is hidden.notice(t) is None
            expected = bench.ValidityNotice(hidden.kind, hidden.target) if t == hidden.onset else None
            assert announced.notice(t) == expected
            assert not clean.affected(t, cell)
            for i, gain in clean.gains.items():
                assert clean.gain(t, i) == gain
                factor = 1.
                if t >= hidden.onset and i == hidden.target:
                    drift = min(1., (t + 1 - hidden.onset) / bench.DRIFT_ROUNDS)
                    factor = 1 - 2 * drift if spec.regime == "gradual_cal_drift" else -1.
                assert hidden.gain(t, i) == announced.gain(t, i) == pytest.approx(gain * factor)

        # Compare realized randomness as well as addresses, including an extra reference.
        for t in (hidden.onset - 1, hidden.onset, spec.T - 1):
            cell = hidden.cells[t]
            draws = []
            for w in worlds:
                read, act = w.episode(t)
                ref = w.reference(t, cell)
                if w is hidden:
                    w.reference(t, cell, 1)(0.)
                draws.append((read(0), read(1), ref(0.), ref(1.), act(0)))
                with pytest.raises(RuntimeError):
                    act(0)
            assert draws[1] == draws[2]
            if not hidden.affected(t, cell):
                assert draws[0] == draws[1]
            else:
                assert draws[1][3] - draws[0][3] == pytest.approx(
                    hidden.gain(t, cell[0]) - clean.gain(t, cell[0]))


def test_local_forward_planning_and_independent_flat_index(monkeypatch):
    calls = []
    original = bench.Controller.plan

    def plan(self, t, cell, estimate, *, fallback=False):
        calls.append((self.arm, t, fallback))
        return original(self, t, cell, estimate, fallback=fallback)

    monkeypatch.setattr(bench.Controller, "plan", plan)
    spec = bench.Stream(0, 48, .12, bench.REGIMES[0], "clean")
    for arm in ("F_01_scan", bench.LOCAL):
        a = run(spec, arm, "generous")
        assert not a.laplacian
        assert all(r["edge"] in (None, c) for c, r in zip(a.cells, a.log))
        assert (arm, 0, False) in calls and not any(fallback for _, _, fallback in calls)
    for arm in (bench.LOCAL, bench.LAP):
        a = run(spec, arm)
        assert a.keyed and a.index and a.graph.incremental and a.graph.blanket is None
        assert a.laplacian == (arm == bench.LAP)
        assert 0 < len(a.graph.live) <= 9
        assert all(obs.version == a.graph.epochs[i] for (i, _), obs in a.graph.live.items())
        assert a.finish()["archive_scans"] == 0


@pytest.mark.parametrize("cap", [0, 1, 2, 4, 8, 12, 16, None])
def test_cap_grid_preserves_every_paid_scalar(cap):
    spec = bench.Stream(0, 24, .06, "abrupt_cal_reversal")
    for arm in bench.ARMS:
        a = run(spec, arm, cap=cap)
        result = a.finish()
        assert len(a.log) == spec.T and result["lost_receipts"] == result["budget_violations"] == 0
        assert all(r["reads"] <= 4 and (cap is None or r["ops"] <= cap) for r in a.log)
        receipts = a.meter.trials.independent_trials
        paid = {e.event_id for e in a.meter.credit.events if e.exploratory}
        assert {r.receipt_id for r in receipts} == paid
        assert len(receipts) == len(paid) == sum(r["reads"] for r in a.log)
        assert result["C"] == pytest.approx(len(paid) * a.price + result["syntheses"] * bench.m2a.SYNTHESIS)
        assert result["G"] == result["U"] - result["C"]
        for check in a.diagnostics:
            pair = [r for r in receipts if r.trial_id == check["unit"]]
            assert len(pair) == 2 and all(r.protocol_id == "reference" for r in pair)
            assert check["fresh"][0] == pytest.approx(
                pair[1].raw_telemetry["reference"] - pair[0].raw_telemetry["reference"])


def test_cap_two_revokes_before_any_deferred_install():
    spec = bench.Stream(0, 24, .06, "abrupt_cal_reversal")
    world = bench.World(spec)
    a = bench.Controller(spec.design, bench.M4, "restricted")
    a.cap = 2
    graph = a.graph
    for t in range(spec.T):
        read, act = world.episode(t)
        a.run_round(world.view(t), read, lambda cell: world.reference(t, cell), act)
        if a.pending_install:
            obs, event, version = a.pending_install[0]
            assert version == graph.epochs[world.target] == 2
            node = graph.instrument_node(world.target, 1)
            assert not graph.blanket.is_eligible(node, {node: True})
            assert all(i != world.target for i, _ in graph.live)
            assert event["theta_installed"] is event["t_installed"] is None
            assert event["t_diagnosed"] == t
            assert obs.measurement_unit_ids == (a.diagnostics[0]["unit"],)
            assert len([r for r in a.meter.trials.receipts if r.trial_id == obs.measurement_unit_ids[0]]) == 2
    assert a.finish()["deferred_installs"] == 1
    assert not (a.pending_install or a.pending_checks or a.pending_revocations)
    assert a.repairs[0]["theta_installed"] == a.diagnostics[0]["fresh"][0]
    assert sum(a.diagnostics[0]["unit"] in r.measurement_unit_ids for r in graph._archive) == 1
    assert all(obs.version == graph.epochs[i] for (i, _), obs in graph.live.items())


def test_mechanism_pays_only_for_positive_evsi(monkeypatch):
    spec = bench.Stream(0, 24, .06, "abrupt_cal_reversal")
    a = run(spec, bench.EVSI)
    monitor = a.monitor
    assert tuple(bench.MECHANISM_HYPOTHESES) == (
        "stable", "measurement_change", "decision_change", "structural_discrepancy")
    assert all(isinstance(f, bench.MechanismUncertaintyFilter) for f in monitor.filters.values())
    assert set(monitor.filters) <= set(a.cells)
    assert a.finish()["diagnostic_evsi_triggers"] > 0 and a.diagnostics
    for d in a.diagnostics:
        assert d["evsi"] > 0
        assert sum(d["pi"].values()) == pytest.approx(1.)
        if d["decision"]:
            cause = "measurement_change" if d["decision"] == "calibration" else "decision_change"
            assert d["pi"][cause] > .5
    monitor_source = inspect.getsource(bench.MechanismMonitor)
    assert not any(key in monitor_source for key in (
        "World", "world.", "spec.", "onset", "regime", ".gains", ".target", "DRIFT_ROUNDS"))
    offers = []

    def prohibit(self, distributions, losses, cost, *, state_update=None):
        offers.append((self.pi, cost))
        return -cost

    monkeypatch.setattr(bench.MechanismUncertaintyFilter, "diagnostic_evsi", prohibit)
    blocked = run(spec, bench.EVSI)
    assert offers and all(cost == 2 * blocked.price for _, cost in offers)
    assert not blocked.diagnostics and not blocked.repairs
    assert blocked.finish()["diagnostic_evsi_triggers"] == 0


@pytest.mark.parametrize("seed, target, immediate, deferred", [
    (43, 5, .00127097650108, -.00132525131676),
    (197, 4, .00001527172272, -.00253639799338),
    (259, 4, .00072404572529, -.00798453292712),
])
def test_deferred_evsi_excludes_the_next_action(monkeypatch, seed, target, immediate, deferred):
    spec = bench.clean_streams()[seed]
    world = bench.World(spec)
    agent = bench.Controller(spec.design, bench.EVSI, "restricted")
    values = []
    diagnostic_evsi = bench.MechanismUncertaintyFilter.diagnostic_evsi

    def record(self, *args, **kwargs):
        value = diagnostic_evsi(self, *args, **kwargs)
        values.append(value)
        return value

    monkeypatch.setattr(bench.MechanismUncertaintyFilter, "diagnostic_evsi", record)
    offer = agent.monitor.offer

    def compare(alarm, remaining):
        if alarm.t == target:
            # Compare the same alarm and belief with one more usable action.
            future = world.view(target).schedule_remaining
            assert remaining == future[1:]
            offer(alarm, future)
        return offer(alarm, remaining)

    monkeypatch.setattr(agent.monitor, "offer", compare)
    for t in range(target + 1):
        values.clear()
        view = world.view(t)
        read, act = world.episode(t)
        agent.run_round(view, read, lambda cell: world.reference(t, cell), act)
    assert agent.log[target]["edge"] == view.cell
    assert values == pytest.approx([immediate, deferred])
    assert values[0] > 0 > values[1]
    assert agent.trace[target].alarm is agent.pending is None


def test_evsi_only_values_recalibration_after_failed_reference():
    agent = run(bench.Stream(1, 48, .12, "gradual_cal_drift"), bench.EVSI)
    alarm = agent.trace[36].request
    assert alarm.t == 36 and alarm.reason == "pre_action_envelope"
    assert alarm.policy_evidence is None
    # Four visits at 0.615 loss each. An agreeing reference cannot unlock a repair,
    # even when measurement change remains more likely than all other causes.
    prior = (.1517158557768642, .8360620235764464, .002072390560768199, .010149730085921165)
    fails = [p * agent.monitor.outcomes[k][1] for k, p in zip(bench.MECHANISM_HYPOTHESES, prior)]
    expected = 4 * .615 * (2 * fails[1] - sum(fails)) - 2 * agent.price
    assert expected == pytest.approx(1.582697212756199)
    assert alarm.evsi == pytest.approx(expected)


def test_ablation_and_exact_matched_replay(data):
    assert len(set(bench.ARMS)) == 11
    for budget in bench.BUDGETS:
        group = data["primary"][budget]
        assert (group["streams"], group["opportunities"]) == (72, 2592)
        arms = group["arms"]
        m0, m1, m2, m3, m4 = [arms[k] for k in bench.ABLATIONS]
        assert m0["alarms"] == m0["diagnostic_pairs"] == m0["installations"] == 0
        assert m1["diagnostic_pairs"] > 0 and m1["detections"] > 0
        assert m1["repair_cost"] == pytest.approx(.06 * m1["diagnostic_pairs"])
        assert m1["invalidations"] == m1["installations"] == 0
        assert m2["invalidations"] > 0 and m2["installations"] == 0
        assert m3["installations"] and m4["installations"]
        assert m3["unaffected_capability_retention"] < m4["unaffected_capability_retention"]
        assert m3["collateral_invalidation_rate"] > m4["collateral_invalidation_rate"]
        assert m4["full_window_stale_regret"] < m0["full_window_stale_regret"]
        replay = data["matched_replay"][budget]["arms"]
        assert replay[bench.M4] == m4
        for k in ("alarms", "diagnostic_pairs", "diagnoses", "detections", "conditional_detection_lag"):
            assert all(a[k] == m4[k] for a in replay.values())
        for a in arms.values():
            assert a["full_window_stale_regret"] >= a["pre_detection_stale_regret"]
            assert a["G"] == pytest.approx(a["U"] - a["C"])
        for arm in (bench.M4, bench.EVSI):
            assert arms[arm]["detection_rate"] >= .90
            assert arms[arm]["successful_installation_rate"] <= arms[arm]["detection_rate"]
        assert all(x["arms"][bench.EVSI]["diagnostic_evsi_triggers"] > 0
                   for x in group["by_regime"].values())
    for regime in bench.REGIMES:
        spec = bench.Stream(1, 48, .12, regime)
        reference = run(spec)
        for arm in bench.REPLAY:
            a = bench.execute(bench.World(spec), bench.Controller(spec.design, arm, "restricted"),
                              reference.trace)
            assert a.trace == reference.trace and a.diagnostics == reference.diagnostics
            assert a.finish()["lost_receipts"] == 0


def test_private_scoring_rejects_flip_back_counts_late_regret_and_censors_misses():
    spec = next(s for s in bench.streams() if s.regime == "hidden_policy_shift" and s.T == 48)
    w = bench.World(spec)
    agent = run(spec, bench.M0)
    missed = bench.score(w, agent)
    assert missed["detections"] == 0 and missed["time_to_detect_fault"] is None
    assert missed["restricted_mean_detection_time"] == spec.T - w.onset
    visits = [t for t, cell in enumerate(w.cells) if w.affected(t, cell)]
    assert len(visits) >= 3
    assert missed["affected_visits"] == len(visits)
    for t in visits:
        # Use the wrong command for this posterior, even after a putative detection.
        q = bench.m2a.control(w.cells[t][1])[1][:, ::-1]
        agent.log[t]["action"] = int(np.argmin(agent.log[t]["posterior"] @ q))
    for t, installed in zip(visits[:2], (True, False)):
        agent.work["alarms"] += 1
        agent.diagnostics.append(dict(t=t, boundary=t + 1, decision=w.kind, cell=w.cells[t]))
        agent.repairs.append(dict(theta_before=not installed, theta_proposed=installed,
                                  theta_installed=installed, t_diagnosed=t, t_installed=t + 1,
                                  kind=w.kind, target=w.target, boundary=t + 1, cell=w.cells[t],
                                  removed=[], available=[], retained=[]))
        result = bench.score(w, agent)
        assert result["successful_installations"] == int(installed)
    assert result["recurrences"] == result["incorrect_repairs"] == 1
    assert result["time_to_detect_fault"] == visits[0] + 1 - w.onset
    assert result["full_window_stale_regret"] > result["pre_detection_stale_regret"]
    assert result["full_window_stale_regret"] == pytest.approx(
        math.fsum(bench.stale_regret(w, t, agent.log[t]) for t in visits))

    spec = bench.streams()[0]
    w = bench.World(spec)
    e = run(spec).repairs[0]
    assert bench.valid_install(w, e)
    for bad in (-e["theta_installed"], 10 * e["theta_installed"], None):
        assert not bench.valid_install(w, dict(e, theta_installed=bad))


def test_coupled_did_with_root_level_inference_and_generous_parity(data):
    for budget, group in data["primary"].items():
        rows = data["paired_streams"][budget]
        assert len(rows) == 72 and len({r["root"] for r in rows}) == 24
        assert len(group["fault_did"]) == 5
        for row in rows:
            arms = row["arms"]
            if budget == "generous":
                for arm in (bench.LAP, "F_01_scan_laplacian"):
                    for k in ("G", "clean_G", "announced_G", "lag", "success"):
                        assert arms[bench.M4][k] == arms[arm][k]
                    assert row["repairs"][bench.M4] == row["repairs"][arm]
                assert arms["F_01_scan"]["G"] == arms[bench.LOCAL]["G"]
            else:
                assert all(a["max_ops"] <= 9 + math.ceil(math.sqrt(row["T"])) for a in arms.values())
            assert row["replay_G"][bench.M4] == arms[bench.M4]["G"]
            assert all(t in row["alarm_times"] and diagnosed - t in (0, 1)
                       for t, diagnosed, _, _ in row["diagnoses"])
        for a, b in bench.CONTRASTS:
            effect = group["fault_did"][f"{a} - {b}"]["G"]
            ds = [(r["arms"][a]["G"] - r["arms"][b]["G"])
                  - (r["arms"][a]["clean_G"] - r["arms"][b]["clean_G"]) for r in rows]
            assert effect["mean"] == pytest.approx(math.fsum(ds) / 72)
            assert effect["wins"] == sum(d > 1e-12 for d in ds)
            assert effect["losses"] == sum(d < -1e-12 for d in ds)
            assert effect["wins"] + effect["losses"] + effect["ties"] == 72
            clusters = np.array(ds).reshape(24, 3).mean(axis=1)
            width = student.ppf(.975, 23) * clusters.std(ddof=1) / math.sqrt(24)
            assert effect["t_ci95"] == pytest.approx([clusters.mean() - width, clusters.mean() + width])
            assert effect["bootstrap_ci95"][0] <= effect["bootstrap_ci95"][1]
            assert 0 <= effect["sign_p_one"] <= 1
        for arm, effect in group["cost_of_hiddenness"].items():
            assert effect["G"]["mean"] == pytest.approx(math.fsum(
                r["arms"][arm]["announced_G"] - r["arms"][arm]["G"] for r in rows) / 72)
    assert data["primary"]["generous"]["arms"]["F_01_scan"]["verification_ops"] > (
        data["primary"]["generous"]["arms"][bench.LOCAL]["verification_ops"])
    assert data["primary"]["restricted"]["arms"]["F_01_scan"]["fail_closed"] > 0


def test_threshold_selection_uses_disjoint_clean_development_roots(data):
    specs = bench.clean_streams("clean_dev", 60)
    roots = {s.root_key for s in specs}
    assert roots == {f"clean_dev/{j}" for j in range(60)}
    assert roots.isdisjoint(s.root_key for s in bench.clean_streams() + bench.streams())
    assert all(s.variant == "clean" and s.T == 36 for s in specs)
    assert set(Counter((s.matching, s.sigma) for s in specs).values()) == {5}
    dev = data["clean_development"]
    assert dev["worlds_sha256"] == bench.m2a.digest([bench.World(s).fingerprint for s in specs])
    assert dev["streams"] == 60 and dev["limit"] == .02
    assert [c["policy_odds"] for c in dev["candidates"]] == [100, 300]
    eligible = []
    for candidate in dev["candidates"]:
        arms = candidate["arms"]
        assert set(arms) == {bench.M4, bench.EVSI}
        for arm, stats in arms.items():
            expected = ["clean_dev/6"]
            if arm == bench.M4 and candidate["policy_odds"] == 100:
                expected.append("clean_dev/38")
            assert stats["false_repair_worlds"] == expected
            assert stats["false_repair_streams"] == len(expected)
            assert stats["stream_false_repair_rate"] == len(expected) / len(specs)
        if max(a["stream_false_repair_rate"] for a in arms.values()) <= dev["limit"]:
            eligible.append(candidate["policy_odds"])
    assert min(eligible) == dev["selected_policy_odds"] == data["detector"]["policy_odds"] == 300


def test_clean_calibration_streams_and_exact_upper_bound(data):
    specs = bench.clean_streams()
    assert [s.root_key for s in specs] == [f"clean_cal/{j}" for j in range(300)]
    strata = Counter((s.matching, s.sigma) for s in specs)
    assert len(strata) == 12 and set(strata.values()) == {25}
    assert all(s.T == 36 and s.variant == "clean" for s in specs)
    calibration = data["clean_calibration"]
    assert (calibration["streams"], calibration["opportunities"]) == (300, 10800)
    assert set(calibration["arms"]) == {bench.M4, bench.EVSI}
    for group in [*data["controls"].values(), calibration]:
        n, rounds = group["streams"], group["opportunities"]
        assert (n, rounds) in ((24, 864), (300, 10800))
        for a in group["arms"].values():
            k = a["false_repair_streams"]
            assert a["stream_false_repair_rate"] == k / n
            assert a["round_false_repair_rate"] == a["installations"] / rounds
            assert a["stream_false_alarm_rate"] == a["false_alarm_streams"] / n
            assert a["round_false_alarm_rate"] == a["alarms"] / rounds
            assert binom.cdf(k, n, a["false_repair_upper95"]) == pytest.approx(.05)
            if group is calibration:
                assert k / n <= .02


def _assert_json_equivalent(actual, expected, path="$"):
    # Permit cross-platform rounding only at floating-point leaves.
    assert type(actual) is type(expected), path
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), path
        for key in expected:
            _assert_json_equivalent(actual[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), path
        for i, item in enumerate(expected):
            _assert_json_equivalent(actual[i], item, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12), path
    else:
        assert actual == expected, path


def test_fresh_runs_are_byte_identical_and_match_committed_evidence(data):
    # The fixture and the repeat each include all 300 stress worlds.
    payload = bench.serialize(data).encode()
    assert payload == bench.serialize(bench.run_benchmark()).encode()
    actual = json.loads(payload)
    assert len(payload) < 2_000_000 and payload == bench.serialize(actual).encode()
    directory = bench.DEFAULT_DIR
    expected = json.loads((directory / f"{bench.STEM}_summary.json").read_bytes())
    _assert_json_equivalent(actual, expected)
    assert bench.report(data) == (directory / f"{bench.STEM}_report.md").read_text(encoding="utf-8")


def test_policy_revocation_survives_multi_round_wipe():
    spec = bench.Stream(0, 48, .06, "hidden_policy_shift")
    w = bench.World(spec)
    a = bench.Controller(spec.design, bench.M3, "restricted")
    a.cap = 2
    suspended = []
    for t in range(spec.T):
        old = [r for r in a.index.values() if r.cell[1] == w.target]
        read, act = w.episode(t)
        a.run_round(w.view(t), read, lambda cell: w.reference(t, cell), act)
        if a.pending_install:
            if not suspended:
                key = f"policy/{old[0].policy.built}"
            assert not a.graph.blanket.is_eligible(key, {key: True})
            assert a.polarity[w.target] is None
            assert all(r.cell[1] != w.target for r in a.index.values())
            if suspended and w.target in w.cells[t]:
                assert a.log[t]["action"] == 1
            suspended.append(t)
    assert len(suspended) > 1 and a.polarity[w.target] is True
    assert a.repairs[0]["t_installed"] == suspended[-1] + 1
    assert a.finish()["deferred_installs"] == 1
    assert not (a.pending_checks or a.pending_revocations or a.pending_install)
