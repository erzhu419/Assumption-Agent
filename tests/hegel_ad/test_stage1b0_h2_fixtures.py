"""Matched installed evidence and autonomous stream protocol regressions."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json

import pytest

from hegel_ad import h2_pilot as pilot
from hegel_ad.baselines import (
    FLAT_ORIGINAL, FLAT_GROUPED, FLAT_REBUILD, H2_METHODS, HEGEL_FULL, HEGEL_NO_GUARD,
    Calibration, Controller, nominal_policy,
)
from hegel_ad.bicycle2d import (
    DEV_REGIMES, HORIZON, NOISE_BOUNDS, Environment, Model, State, candidates, factorial_models,
)
from hegel_ad.contracts import ObservationPacket
from hegel_ad.hegel_symbolic import GRID
from hegel_ad.inheritance import mixture_martingale_lcb
from hegel_ad.seeding import episode_seeds
from hegel_ad.shield import certify, shield_envelope


def test_common_shields_cache_both_model_and_traffic_axes():
    assert shield_envelope("s0_fixed") == ((Model(),), (0., -2.))
    assert shield_envelope("s1_full") == (factorial_models(), (0., -2., -5.))
    packet = ObservationPacket(0, *State().measurements(), ((33., 0., -8., 0.),))
    actions = candidates(packet)
    full = certify(packet, actions)
    fixed = certify(packet, actions, shield_regime="s0_fixed")
    mixed = certify(packet, actions, models=factorial_models(), traffic_accel=(0., -2.))
    assert full.infeasible_flag and fixed.certified_actions == actions
    assert 0 < len(mixed.certified_actions) < len(actions)
    assert certify(packet, actions, shield_regime="s1_full") == full
    assert certify(packet, actions, models=(Model(),), traffic_accel=(0., -2.)) == fixed
    calibration = Calibration(NOISE_BOUNDS, dict.fromkeys(GRID, 4.))
    for regime, cert in (("s0_fixed", fixed), ("s1_full", full)):
        ctrl = Controller(HEGEL_FULL, calibration, shield_regime=regime)
        decision = ctrl.decide(packet)
        assert decision.certificate == cert
        assert decision.action == nominal_policy(packet, shield_regime=regime)
    with pytest.raises(ValueError, match="shield regime"):
        Controller(HEGEL_FULL, calibration, shield_regime="unknown")


@pytest.mark.parametrize("regime", ["s0_fixed", "s1_full"])
def test_frozen_validation_preserves_warm_actions_and_innovations(regime):
    # Controlled calibration for an equivalence test only.
    calibration = Calibration(NOISE_BOUNDS + (.05,), dict.fromkeys(GRID, 4.))
    live = Controller(HEGEL_FULL, calibration, shield_regime=regime)
    frozen = Controller(HEGEL_FULL, calibration, shield_regime=regime, frozen_validation=True)
    sensor, traffic = episode_seeds("fixture", 1, 1)
    env = Environment(DEV_REGIMES["delay"], seed=sensor, traffic_seed=traffic)
    p = env.observe()
    while not env.done:
        d = live.decide(p)
        p = env.step(d.action, d.requested)
        live.observe(p)
    proposal = live.finish_support("obs")
    assert proposal is not None
    frozen.library = live.library
    live.begin_episode()
    frozen.begin_episode()
    sensor, traffic = episode_seeds("fixture", 1, 2)
    env = Environment(DEV_REGIMES["delay"], seed=sensor, traffic_seed=traffic)
    p = env.observe()
    while not env.done:
        a, b = live.decide(p), frozen.decide(p)
        assert (a.requested, a.action, a.path, a.probed) == (b.requested, b.action, b.path, b.probed)
        assert a.certificate == b.certificate
        assert {x.model_id for x in b.predictions} == set(frozen.library.active())
        assert set(b.predictions) <= set(a.predictions)
        p = env.step(a.action, a.requested)
        live.observe(p)
        frozen.observe(p)
        assert live.audit.scores == frozen.audit.scores
    frozen.begin_episode()
    assert frozen.library.gate.provisional == proposal
    with pytest.raises(ValueError, match="frozen validation"):
        frozen.finish_support("new")
    with pytest.raises(ValueError, match="frozen validation"):
        frozen.notify_invalid("obs")


@pytest.fixture(scope="module")
def mechanism_rows():
    rows = pilot.run_fixtures()
    table = {(r["shifts"], r["max_replays"], r["method"]): r for r in rows}
    assert len(rows) == len(table) == 4 * 3 * len(H2_METHODS)
    return table


@pytest.mark.parametrize("n", (1, 3, 4, 5))
@pytest.mark.parametrize("budget", (None, 30, 60))
def test_matched_independent_source_withdrawal(mechanism_rows, n, budget):
    rows = {m: mechanism_rows[n, budget, m] for m in H2_METHODS}
    assert len({r["active_before"] for r in rows.values()}) == 1
    clean = [f"obs-{i}" for i in range(1, n)]
    for method, r in rows.items():
        assert r["revoked_source"] == "obs-0"
        assert r["latency_ms"] >= 0 and r["synthetic_gate_fixture"]
        assert r["unaffected_raw_traces_retained"] and r["retained_sources"] == clean
        assert r["policy_qualification"] == "qualified"  # unchanged witness obligation
        restricted = method in (FLAT_ORIGINAL, FLAT_GROUPED)
        assert r["stale_certs"] == int(restricted)
        assert r["corrupted_source_eliminated"] is (not restricted)
        if restricted:
            assert r["active_before"] == r["active_after"]
            assert r["revoked_count"] == r["replay_work"] == 0
            assert not r["deadline_exceeded"] and not r["rebuilt_exact_or_compatible"]
        elif method in (HEGEL_NO_GUARD, HEGEL_FULL):
            assert r["surviving_certificates"] == [f"cert:{s}" for s in clean]
            assert r["revoked_count"] == 4  # observation, law, memo, certificate
            assert r["replay_work"] == 0 and not r["deadline_exceeded"]
            assert r["rebuilt_exact_or_compatible"] and r["rebuilt_status"] is None
            assert len(r["groups_after"]) == len(clean)
    flat = rows[FLAT_REBUILD]
    work = HORIZON * len(clean)
    missed = budget is not None and work > budget
    assert flat["replay_work"] == (budget if missed else work)
    assert flat["deadline_exceeded"] is missed
    assert flat["rebuilt_exact_or_compatible"] is (not missed)
    assert flat["surviving_certificates"] == []
    if missed or not clean:
        assert flat["active_after"] == ("nominal",) and flat["rebuilt_status"] is None
    else:
        assert flat["rebuilt_status"] == "provisional"
        assert flat["active_after"] == rows[HEGEL_FULL]["active_after"]
        assert flat["groups_after"] == rows[HEGEL_FULL]["groups_after"]


def test_registered_power_and_separation(monkeypatch):
    power = pilot.power_check()
    assert power["minimum_zero_delta_n"] == 333
    assert power["previous_lcb"] < -.02 <= power["nominal_zero_lcb"]
    assert power["constant_gain_lcb"]["80"] < .01 < power["constant_gain_lcb"]["160"]
    assert (pilot.N_NOM, pilot.N_TARGET, pilot.MAX_ATTEMPTS) == (360, 160, 4)
    plans = [pilot.schedule(i) for i in range(32)]
    assert Counter(p["stratum"] for p in plans) == dict.fromkeys(pilot.STRATA, 8)
    for p in plans:
        assert all(2 <= n <= 5 for n in p["dwell"])
        assert p["source"] % 2 == 0 and p["source"] not in p["scored"]
        assert 1 <= p["notice"] - p["source"] - 1 <= 3
        assert p["post"] == [t for t in p["scored"] if t >= p["notice"]][:2]
        assert len(p["post"]) == 2
        assert all(p["episodes"][t] == "nominal" for t in p["returns"])
    for a, b in zip(plans[8:16:2], plans[9:16:2]):
        assert a["blocks"][1:3] == b["blocks"][1:3][::-1]
    assert all(set(p["episodes"]) == {"nominal"} for p in plans[24:28])
    assert all(set(p["episodes"]) == {"nominal", "sensor_bias"} for p in plans[28:])
    assert {pilot.DYNAMICS[x] for x in ("box_cutin", "circle_delay")} <= set(factorial_models())
    audit = pilot.verify_seeds(plans)
    assert audit["collisions"] == 0
    assert audit["unique_channel_seeds"] == 2 * sum(audit["episodes_by_split"].values())
    monkeypatch.setattr(pilot, "episode_seeds", lambda *args: (10, 11))
    with pytest.raises(AssertionError, match="collision"):
        pilot.verify_seeds(plans)


def test_corruption_is_telemetry_only_and_signature_is_frozen():
    cal = Calibration(NOISE_BOUNDS + (.05,), dict.fromkeys(GRID, 4.))
    c = Controller(HEGEL_FULL, cal)
    clean = Controller(HEGEL_FULL, cal)
    pilot._run(c, Environment(seed=20), corrupt=True)
    pilot._run(clean, Environment(seed=20))
    before = clean.trace[0].packet
    assert c.trace[0].packet == replace(before, a_meas=before.a_meas + .10)
    assert all(x.arrived == y.packet for x, y in zip(c.trace, c.trace[1:]))
    pilot._run(c, Environment(DEV_REGIMES["delay"], seed=0))
    assert c.finish_support("example") is not None
    pending = pilot.signature(c.library, "s1_full")
    initial = pilot.signature(c.library, "s1_full", committed_only=True)
    assert initial.active_hypotheses == ("nominal",)
    assert pending != initial and c.library.gate.provisional
    assert pilot.signature(c.library, "s0_fixed") != pending
    trial = pilot._controller(pending, cal, validation=True)
    left, right = [], []
    for ctrl, log in ((c, left), (trial, right)):
        pilot._run(ctrl, Environment(DEV_REGIMES["delay"], seed=5), log=log)
    assert [(d.path, d.requested, d.action) for d in left] == [
        (d.path, d.requested, d.action) for d in right]


def test_autonomous_smoke_independent_gate_and_matched_tapes(monkeypatch):
    # Small power-negative test only. Run real closed-loop episodes for every
    # validation unit. The separate pilot runner uses the full locked counts.
    monkeypatch.setattr(pilot, "N_NOM", 2)
    monkeypatch.setattr(pilot, "N_TARGET", 3)
    monkeypatch.setattr(pilot, "N_WITNESS", 2)
    cal = Calibration(NOISE_BOUNDS + (.05,), dict.fromkeys(GRID, 4.))
    plan = pilot.schedule(0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        stream = pilot.run_stream(plan, pool=pool, cal=cal, shield="s0_fixed")
    assert stream["validation"]["batches"]
    for batch in stream["validation"]["batches"].values():
        assert all(len(column) == 5 for column in batch["utilities"].values())
        assert batch["paired_policy_requests"] > len(batch["utilities"])
    for arms in stream["results"].values():
        assert arms["sham_clean"]["notice"] is None
        assert arms["irrelevant_delete"]["notice"]["revoked_count"] == 0
        assert arms["timely"]["notice"]["episode"] == plan["notice"]
        assert arms["delayed"]["notice"]["episode"] == len(plan["episodes"])
        assert arms["timely"]["notice"]["source"] == arms["delayed"]["notice"]["source"]
        for row in arms.values():
            assert not row["formal_commits_accepted"] and not row["final_certificates"]
            assert set(row["policies"].values()) == {"P0"}
            for attempt in row["attempts"]:
                u = stream["validation"]["batches"][attempt["slot"]]["utilities"]
                diffs = [y-x for x, y in zip(u[attempt["current"]], u[attempt["provisional"]])]
                assert attempt["nominal_lcb"] == mixture_martingale_lcb(diffs[:2], .00625)
                assert attempt["target_lcb"] == mixture_martingale_lcb(diffs[2:], .00625)
    summary = pilot.summarize_streams([stream])
    assert summary["stop_rule_triggered"] and summary["n"] == 1
    assert summary["withdrawal"][FLAT_REBUILD]["post_utility"]["delta_withdraw"] == {
        "estimate": 0., "ci95": [0., 0.]}
    json.dumps((stream, summary), allow_nan=False)
    with pytest.raises(ValueError):
        pilot.summarize_streams([stream, stream])


def test_cached_group_routing_uses_the_live_guard():
    # The two guards can share cold evaluations but must separate as soon
    # as the live library exposes distinct groups.
    active = ("nominal", "h8", "h10", "h6")
    guarded = pilot.Signature(active, (("h8", "h10"), ("h6",)), True, "s1_full")
    unguarded = replace(guarded, use_guard=False)
    mass = {"h8": .6, "h10": .31, "h6": .09}
    assert len({guarded, unguarded}) == 2
    assert pilot._PolicyView(guarded).context(mass, mass) == {"h8": .6, "h10": .31}
    assert pilot._PolicyView(unguarded).context(mass, mass) == mass
    assert pilot._PolicyView(guarded).active() == active


def test_withdrawal_sign_units_and_both_stop_conditions():
    def observation(u):
        return dict(dict.fromkeys(pilot._COUNTS, 0), utility=u, post_utility=u,
                    return_utility=None, newly_lost_predicates={}, source_present=None,
                    min_clearance_m=None, min_ttc_s=None,
                    action_differences=dict.fromkeys(pilot.FLATS, 0),
                    post_action_differences=dict.fromkeys(pilot.FLATS, 0))

    samples = []
    for i in range(2):
        results = {m: {c: observation(.25) for c in pilot.CLONES} for m in pilot.METHODS}
        samples.append(dict(stream_id=i, stratum="test", results=results))
    # One positive stream and one zero. No cherry picking or clone inflation.
    r = samples[0]["results"][HEGEL_FULL]
    r["timely"].update(post_utility=1., formal_commit_attempts=1, formal_commits_accepted=1)
    r["delayed"]["post_utility"] = .5
    summary = pilot.summarize_streams(samples)
    contrast = summary["withdrawal"][FLAT_REBUILD]["post_utility"]
    assert summary["n"] == 2 and summary["stop_rule_triggered"]
    assert contrast["delayed"]["estimate"] == .125
    assert contrast["delta_withdraw"] == {"estimate": .25, "ci95": [0., .5]}
    r["timely"]["different_executed_actions_vs_flat"] = 1
    assert not pilot.summarize_streams(samples)["stop_rule_triggered"]
    r["timely"]["formal_commits_accepted"] = 0
    assert pilot.summarize_streams(samples)["stop_rule_triggered"]

